//! Bit-parallel board geometry on the raw bits of a board of at most 64
//! points (one 64-bit word, `BitBoard<1>`): neighbours and dilation, floods and
//! 4-connected components, and the single-point eyes of a colour. These are the
//! kernels of every flood-fill in the engine (captures and liberties, area
//! scoring, the pure-eye analysis): straight-line shift-and-mask sequences of a
//! handful of word operations, no table lookups.

use crate::bitboard::BitBoard;

/// The on-board points of a board of `NPOINTS` (at most 64) points.
#[inline]
#[must_use]
pub const fn board_mask<const NPOINTS: usize>() -> u64 {
    if NPOINTS >= 64 { u64::MAX } else { (1u64 << NPOINTS) - 1 }
}

/// `b ∪ {orthogonal neighbors of every bit of b}` under 4-connectivity,
/// respecting board bounds.
#[inline]
#[must_use]
pub(crate) fn dilate<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    b: &BitBoard<LANES>,
) -> BitBoard<LANES> {
    const { assert!(LANES == 1, "boards of at most 64 points") };
    BitBoard::from_bits(b.bits() | neighbors_bits::<COLS, NPOINTS>(b.bits()))
}

/// Orthogonal neighbours of a ≤64-point board's bits (without the bits
/// themselves, unless one is adjacent to another), within the board.
#[inline]
#[must_use]
pub(crate) const fn neighbors_bits<const COLS: usize, const NPOINTS: usize>(v: u64) -> u64 {
    let north = v << COLS;
    let south = v >> COLS;
    let east = (v & not_col_mask::<COLS>(COLS - 1)) << 1;
    let west = (v & not_col_mask::<COLS>(0)) >> 1;
    (north | south | east | west) & board_mask::<NPOINTS>()
}

/// The points of `within` connected to `seed ∩ within` (raw bits): the
/// 4-connected components of `within` that `seed` touches.
#[inline]
#[must_use]
pub(crate) const fn flood_bits<const COLS: usize, const NPOINTS: usize>(seed: u64, within: u64) -> u64 {
    let mut comp = seed & within;
    loop {
        let grown = (comp | neighbors_bits::<COLS, NPOINTS>(comp)) & within;
        if grown == comp {
            return comp;
        }
        comp = grown;
    }
}

/// [`flood_bits`] on bitboards.
#[inline]
#[must_use]
pub(crate) fn flood<const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    seed: BitBoard<LANES>,
    within: &BitBoard<LANES>,
) -> BitBoard<LANES> {
    const { assert!(LANES == 1, "boards of at most 64 points") };
    BitBoard::from_bits(flood_bits::<COLS, NPOINTS>(seed.bits(), within.bits()))
}

/// The 4-connected components of `set` (raw bits of a board of at most 64
/// points), written to `out[..n]` in no particular order. `n` is returned.
/// The points with no neighbour in `set` are its one-point components, all
/// found at once; the others are flooded one after the other.
#[must_use]
pub(crate) fn components_bits<const COLS: usize, const NPOINTS: usize>(set: u64, out: &mut [u64; 64]) -> usize {
    let lone = set & !neighbors_bits::<COLS, NPOINTS>(set);
    let mut rest = set & !lone;
    let mut n = 0usize;
    while rest != 0 {
        let c = flood_bits::<COLS, NPOINTS>(rest & rest.wrapping_neg(), rest);
        out[n] = c;
        n += 1;
        rest &= !c;
    }
    let mut x = lone;
    while x != 0 {
        out[n] = x & x.wrapping_neg();
        n += 1;
        x &= x - 1;
    }
    n
}

/// Points on the board's border (some diagonal neighbour off the board).
const fn edge_mask<const ROWS: usize, const COLS: usize, const NPOINTS: usize>() -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    while i < NPOINTS && i < 64 {
        let (r, c) = (i / COLS, i % COLS);
        if r == 0 || r + 1 == ROWS || c == 0 || c + 1 == COLS {
            m |= 1u64 << i;
        }
        i += 1;
    }
    m
}

/// The single-point eyes of a colour, on every point at once (raw bits of a
/// board of at most 64 points): empty points all of whose on-board orthogonal
/// neighbours are `own` stones and whose on-board diagonal neighbours hold at
/// most one `opp` stone, or none on the border (where a diagonal is off the
/// board). The diagonal counts are bit-sliced: the opponent's stones moved
/// along each of the four diagonals give four boards, and a half adder over
/// each pair plus their carries tells "at least one" and "at least two" for all
/// points in a handful of word operations.
#[inline]
#[must_use]
pub(crate) const fn own_eye_bits<const ROWS: usize, const COLS: usize, const NPOINTS: usize>(
    own: u64,
    opp: u64,
) -> u64 {
    let board = board_mask::<NPOINTS>();
    let empt = board & !(own | opp);
    // No orthogonal neighbour empty or hostile: every on-board neighbour is ours.
    let closed = empt & !neighbors_bits::<COLS, NPOINTS>(empt | opp);
    // Each opponent stone marks the point it is diagonal to, one board per diagonal.
    let east = (opp & not_col_mask::<COLS>(COLS - 1)) << 1;
    let west = (opp & not_col_mask::<COLS>(0)) >> 1;
    let a = (east << COLS) & board;
    let b = east >> COLS;
    let c = (west << COLS) & board;
    let d = west >> COLS;
    // Half adders (a, b) and (c, d): two or more hostile diagonals if either
    // pair carries, or both pairs have a sum bit.
    let two = (a & b) | (c & d) | ((a ^ b) & (c ^ d));
    let any = a | b | c | d;
    let edge = const { edge_mask::<ROWS, COLS, NPOINTS>() };
    closed & ((edge & !any) | (!edge & !two))
}

#[inline]
const fn not_col_mask<const COLS: usize>(col: usize) -> u64 {
    let mut m: u64 = 0;
    let mut r = 0usize;
    while r * COLS + col < 64 {
        m |= 1u64 << (r * COLS + col);
        r += 1;
    }
    !m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dilation point by point through the neighbour table.
    fn reference_dilate<const ROWS: usize, const COLS: usize, const LANES: usize>(
        b: &BitBoard<LANES>,
    ) -> BitBoard<LANES> {
        let mut out = *b;
        for idx in b {
            let pt = crate::Point::<ROWS, COLS>::from_index_unchecked(idx);
            for nb in pt.neighbors().into_iter().flatten() {
                out.set(nb.index());
            }
        }
        out
    }

    /// The per-point eye test the search used before `own_eye_bits`.
    fn reference_eye<const R: usize, const C: usize>(own: u64, opp: u64, p: usize) -> bool {
        let at = |i: usize| (own >> i) & 1 != 0;
        let hostile = |i: usize| (opp >> i) & 1 != 0;
        if at(p) || hostile(p) {
            return false;
        }
        let pt = crate::Point::<R, C>::from_index_unchecked(p);
        for n in pt.neighbors().into_iter().flatten() {
            if !at(n.index()) {
                return false;
            }
        }
        let (r, c) = (pt.row() as isize, pt.col() as isize);
        let (mut bad, mut edge) = (0, false);
        for (dr, dc) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
            let (rr, cc) = (r + dr, c + dc);
            if rr < 0 || cc < 0 || rr >= R as isize || cc >= C as isize {
                edge = true;
                continue;
            }
            bad += i32::from(hostile(rr as usize * C + cc as usize));
        }
        if edge { bad == 0 } else { bad <= 1 }
    }

    fn eyes_agree<const R: usize, const C: usize, const N: usize>(seed: u64) {
        let mut rng = crate::Rng::new(seed);
        let mut eyes = 0;
        for _ in 0..4000 {
            let (mut own, mut opp) = (0u64, 0u64);
            for i in 0..N {
                match rng.next_below(10) {
                    0..=5 => own |= 1 << i,
                    6 | 7 => opp |= 1 << i,
                    _ => {}
                }
            }
            let got = own_eye_bits::<R, C, N>(own, opp);
            for p in 0..N {
                let want = reference_eye::<R, C>(own, opp, p);
                assert_eq!((got >> p) & 1 != 0, want, "{R}x{C} own={own:#x} opp={opp:#x} p={p}");
                eyes += i32::from(want);
            }
            assert_eq!(got >> N, 0, "bits off the board");
        }
        assert!(eyes > 100, "{R}x{C}: only {eyes} eyes");
    }

    #[test]
    fn own_eye_bits_matches_the_per_point_test() {
        eyes_agree::<1, 9, 9>(1);
        eyes_agree::<2, 5, 10>(2);
        eyes_agree::<3, 3, 9>(3);
        eyes_agree::<4, 7, 28>(4);
        eyes_agree::<5, 5, 25>(5);
        eyes_agree::<5, 7, 35>(6);
        eyes_agree::<6, 6, 36>(7);
        eyes_agree::<7, 7, 49>(8);
        eyes_agree::<3, 11, 33>(9);
    }

    /// Components one by one from the lowest remaining point (the reference).
    fn sequential<const COLS: usize, const N: usize>(set: u64) -> Vec<u64> {
        let mut rest = set;
        let mut v = Vec::new();
        while rest != 0 {
            let mut c = rest & rest.wrapping_neg();
            loop {
                let g = (c | neighbors_bits::<COLS, N>(c)) & set;
                if g == c {
                    break;
                }
                c = g;
            }
            v.push(c);
            rest &= !c;
        }
        v
    }

    fn components_agree<const COLS: usize, const N: usize>(seed: u64) {
        let mut rng = crate::Rng::new(seed);
        let full = board_mask::<N>();
        let mut out = [0u64; 64];
        for t in 0..3000u32 {
            let mut set = 0u64;
            let density = 2 + t % 8;
            for i in 0..N {
                if rng.next_below(10) < density {
                    set |= 1 << i;
                }
            }
            set &= full;
            let n = components_bits::<COLS, N>(set, &mut out);
            let mut got = out[..n].to_vec();
            got.sort_by_key(|c| c.trailing_zeros());
            assert_eq!(got, sequential::<COLS, N>(set), "set {set:#x}");
        }
    }

    #[test]
    fn components_match_sequential_floods() {
        components_agree::<6, 36>(1);
        components_agree::<5, 25>(2);
        components_agree::<7, 35>(3);
        components_agree::<7, 49>(4);
        components_agree::<12, 12>(5);
        components_agree::<11, 33>(6);
        components_agree::<8, 32>(7);
    }

    #[test]
    fn dilate_empty_is_empty() {
        let b: BitBoard<1> = BitBoard::EMPTY;
        let d = dilate::<5, 5, 1, 25>(&b);
        assert!(d.is_empty());
    }

    #[test]
    fn dilate_single_center_5x5() {
        let mut b: BitBoard<1> = BitBoard::EMPTY;
        b.set(12);
        let d = dilate::<5, 5, 1, 25>(&b);
        let r = reference_dilate::<5, 5, 1>(&b);
        assert_eq!(d, r);
        let expected: u64 = (1 << 7) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 17);
        assert_eq!(d.bits(), expected);
    }

    #[test]
    fn dilate_corner_no_wrap_5x5() {
        let mut b: BitBoard<1> = BitBoard::EMPTY;
        b.set(0);
        let d = dilate::<5, 5, 1, 25>(&b);
        let r = reference_dilate::<5, 5, 1>(&b);
        assert_eq!(d, r);
        let expected: u64 = 1 | (1 << 1) | (1 << 5);
        assert_eq!(d.bits(), expected);
    }

    #[test]
    fn dilate_right_edge_does_not_wrap_5x5() {
        let mut b: BitBoard<1> = BitBoard::EMPTY;
        b.set(4);
        let d = dilate::<5, 5, 1, 25>(&b);
        let r = reference_dilate::<5, 5, 1>(&b);
        assert_eq!(d, r);
        let expected: u64 = (1 << 3) | (1 << 4) | (1 << 9);
        assert_eq!(d.bits(), expected);
    }

    #[test]
    fn dilate_left_edge_does_not_wrap_5x5() {
        let mut b: BitBoard<1> = BitBoard::EMPTY;
        b.set(5);
        let d = dilate::<5, 5, 1, 25>(&b);
        let r = reference_dilate::<5, 5, 1>(&b);
        assert_eq!(d, r);
        let expected: u64 = 1 | (1 << 5) | (1 << 6) | (1 << 10);
        assert_eq!(d.bits(), expected);
    }

    #[test]
    fn dilate_bottom_row_no_overflow_7x7() {
        let mut b: BitBoard<1> = BitBoard::EMPTY;
        b.set(48);
        let d = dilate::<7, 7, 1, 49>(&b);
        let r = reference_dilate::<7, 7, 1>(&b);
        assert_eq!(d, r);
        assert_eq!(d.bits() & !((1u64 << 49) - 1), 0);
    }
}
