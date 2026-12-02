//! Legality and captures of every stone move of a position at once (raw bits
//! of a board of at most 64 points), from one analysis of its chains instead
//! of a flood per move.
//!
//! A stone at an empty point `p` captures exactly the opponent chains whose
//! only liberty is `p` (an adjacent opponent chain loses the liberty `p` and
//! nothing else). The new stone's chain, `p` and our chains next to it, keeps a
//! liberty iff `p` has an empty neighbour, or the move captures (a captured
//! stone next to `p` becomes a liberty), or one of those chains has a liberty
//! besides `p`, that is, `p` is a liberty of one of our chains with at least
//! two. So the chains in atari and the chains with two or more liberties, found
//! once per position, give the suicide test and the captures of every move.
//!
//! The same chains give the chain statistics of every child that captures
//! nothing (atari chains, two-liberty chains and liberties of each side, which
//! the learned prior reads): the mover's chains next to `p` merge with it into
//! one chain whose liberties are the union of theirs and `p`'s empty
//! neighbours, without `p`, and each opponent chain next to `p` loses the
//! liberty `p`. Nothing else changes.

use crate::topology::{board_mask, components_bits, neighbors_bits};

/// Chain statistics of one side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChainStats {
    /// Chains in atari (one liberty).
    pub atari: u32,
    /// Chains with two liberties.
    pub two: u32,
    /// The liberties of all chains added up.
    pub libs: u32,
}

impl ChainStats {
    /// The statistics of the chains of `stones` (raw bits of a board of at
    /// most 64 points) with liberties among `empties`, counted afresh.
    #[must_use]
    pub fn of<const COLS: usize, const NPOINTS: usize>(stones: u64, empties: u64) -> Self {
        let mut chains = [0u64; 64];
        let n = components_bits::<COLS, NPOINTS>(stones, &mut chains);
        chains[..n].iter().fold(Self::default(), |s, &c| s.add((neighbors_bits::<COLS, NPOINTS>(c) & empties).count_ones()))
    }

    /// With one more chain of `l` liberties.
    #[inline]
    const fn add(self, l: u32) -> Self {
        Self { atari: self.atari + (l == 1) as u32, two: self.two + (l == 2) as u32, libs: self.libs + l }
    }

    /// Without a chain of `l` liberties.
    #[inline]
    const fn sub(self, l: u32) -> Self {
        Self { atari: self.atari - (l == 1) as u32, two: self.two - (l == 2) as u32, libs: self.libs - l }
    }
}

/// The stone moves of the side to move: which are not suicide, and what each captures.
#[derive(Clone, Debug)]
pub struct MoveMap {
    /// Empty points where a stone is not suicide (positional superko not checked).
    pub legal: u64,
    /// Points where a stone captures.
    pub capturing: u64,
    caps: [u64; 64],
    own: u64,
    opp: u64,
    empt: u64,
    /// Liberties of each chain: our chains first, then the opponent's.
    libs: [u64; 64],
    /// The chain index of each stone.
    chain_of: [u8; 64],
    /// Chain statistics of our side and of the opponent.
    own_stats: ChainStats,
    opp_stats: ChainStats,
}

impl MoveMap {
    /// The moves of the side owning `own` against `opp`.
    #[must_use]
    pub fn new<const COLS: usize, const NPOINTS: usize>(own: u64, opp: u64) -> Self {
        let empt = board_mask::<NPOINTS>() & !(own | opp);
        let mut chains = [0u64; 64];
        let mut caps = [0u64; 64];
        let mut libs_of = [0u64; 64];
        let mut chain_of = [0u8; 64];
        let mut safe = 0u64;
        let mut own_stats = ChainStats::default();
        let m = components_bits::<COLS, NPOINTS>(own, &mut chains);
        for (i, &c) in chains[..m].iter().enumerate() {
            let libs = neighbors_bits::<COLS, NPOINTS>(c) & empt;
            libs_of[i] = libs;
            own_stats = own_stats.add(libs.count_ones());
            if libs & libs.wrapping_sub(1) != 0 {
                safe |= libs;
            }
            let mut x = c;
            while x != 0 {
                chain_of[x.trailing_zeros() as usize] = i as u8;
                x &= x - 1;
            }
        }
        let mut capturing = 0u64;
        let mut opp_stats = ChainStats::default();
        let n = components_bits::<COLS, NPOINTS>(opp, &mut chains);
        for (j, &c) in chains[..n].iter().enumerate() {
            let libs = neighbors_bits::<COLS, NPOINTS>(c) & empt;
            libs_of[m + j] = libs;
            opp_stats = opp_stats.add(libs.count_ones());
            if libs.is_power_of_two() {
                caps[libs.trailing_zeros() as usize] |= c;
                capturing |= libs;
            }
            let mut x = c;
            while x != 0 {
                chain_of[x.trailing_zeros() as usize] = (m + j) as u8;
                x &= x - 1;
            }
        }
        let legal = empt & (neighbors_bits::<COLS, NPOINTS>(empt) | capturing | safe);
        Self { legal, capturing, caps, own, opp, empt, libs: libs_of, chain_of, own_stats, opp_stats }
    }

    /// The chain statistics `(ours, the opponent's)` after our stone at `p`,
    /// when it captures nothing (`None` when it does: the caller counts afresh).
    #[must_use]
    pub fn child_stats<const COLS: usize, const NPOINTS: usize>(&self, p: usize) -> Option<(ChainStats, ChainStats)> {
        if (self.capturing >> p) & 1 != 0 {
            return None;
        }
        let bit = 1u64 << p;
        let around = neighbors_bits::<COLS, NPOINTS>(bit);
        let mut own_stats = self.own_stats;
        let mut merged = around & self.empt;
        let mut seen = 0u64;
        let mut x = around & self.own;
        while x != 0 {
            let c = usize::from(self.chain_of[x.trailing_zeros() as usize]);
            x &= x - 1;
            if seen & (1 << c) == 0 {
                seen |= 1 << c;
                own_stats = own_stats.sub(self.libs[c].count_ones());
                merged |= self.libs[c];
            }
        }
        own_stats = own_stats.add((merged & !bit).count_ones());
        let mut opp_stats = self.opp_stats;
        let mut x = around & self.opp;
        while x != 0 {
            let c = usize::from(self.chain_of[x.trailing_zeros() as usize]);
            x &= x - 1;
            if seen & (1 << c) == 0 {
                seen |= 1 << c;
                let l = self.libs[c].count_ones();
                opp_stats = opp_stats.sub(l).add(l - 1);
            }
        }
        Some((own_stats, opp_stats))
    }

    /// The stones a stone at `p` captures (0 when it captures nothing).
    #[inline]
    #[must_use]
    pub const fn captures(&self, p: usize) -> u64 {
        if (self.capturing >> p) & 1 != 0 { self.caps[p] } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HashHistory, Move, Point, Position, Rng};

    fn agree<const R: usize, const C: usize, const L: usize, const N: usize>(seed: u64) {
        let mut rng = Rng::new(seed);
        let (mut legal_moves, mut captures) = (0, 0);
        for game in 0..300 {
            let mut pos = Position::<R, C, L, N>::new();
            let mut hist = HashHistory::new();
            for _ in 0..(10 + game % 60) {
                let b = pos.board();
                let stm = pos.to_move();
                let mm = MoveMap::new::<C, N>(b.stones(stm).bits(), b.stones(stm.opponent()).bits());
                for idx in 0..N {
                    let p = Point::<R, C>::from_index_unchecked(idx);
                    let want = pos.preview_stone(p);
                    let got_legal = (mm.legal >> idx) & 1 != 0;
                    assert_eq!(got_legal, want.is_some(), "{pos:?} idx {idx}");
                    if let Some((caps, _)) = want {
                        assert_eq!(mm.captures(idx), caps.bits(), "{pos:?} idx {idx}");
                        legal_moves += 1;
                        captures += u32::from(caps.bits() != 0);
                    }
                }
                let at = rng.next_below(N as u32 + 1) as usize;
                let mv = if at == N { Move::Pass } else { Move::Stone(Point::<R, C>::from_index_unchecked(at)) };
                let _ = pos.play(mv, &mut hist);
            }
        }
        assert!(legal_moves > 1000 && captures > 50, "{R}x{C}: {legal_moves} legal, {captures} capturing");
    }

    fn stats_agree<const R: usize, const C: usize, const L: usize, const N: usize>(seed: u64) {
        let mut rng = Rng::new(seed);
        let mut checked = 0;
        for game in 0..300 {
            let mut pos = Position::<R, C, L, N>::new();
            let mut hist = HashHistory::new();
            for _ in 0..(10 + game % 60) {
                let b = pos.board();
                let stm = pos.to_move();
                let mm = MoveMap::new::<C, N>(b.stones(stm).bits(), b.stones(stm.opponent()).bits());
                for idx in 0..N {
                    if (mm.legal >> idx) & 1 == 0 {
                        continue;
                    }
                    let mut child = pos.clone();
                    let mut h = HashHistory::new();
                    child.play(Move::Stone(Point::<R, C>::from_index_unchecked(idx)), &mut h).unwrap();
                    let cb = child.board();
                    let empt = cb.empties().bits();
                    let want = (
                        ChainStats::of::<C, N>(cb.stones(stm).bits(), empt),
                        ChainStats::of::<C, N>(cb.stones(stm.opponent()).bits(), empt),
                    );
                    match mm.child_stats::<C, N>(idx) {
                        Some(got) => {
                            assert_eq!(got, want, "{pos:?} move {idx}");
                            checked += 1;
                        }
                        None => assert_ne!(mm.captures(idx), 0),
                    }
                }
                let at = rng.next_below(N as u32 + 1) as usize;
                let mv = if at == N { Move::Pass } else { Move::Stone(Point::<R, C>::from_index_unchecked(at)) };
                let _ = pos.play(mv, &mut hist);
            }
        }
        assert!(checked > 5000, "{R}x{C}: {checked}");
    }

    #[test]
    fn child_stats_match_counting_afresh() {
        stats_agree::<1, 9, 1, 9>(11);
        stats_agree::<4, 4, 1, 16>(12);
        stats_agree::<5, 5, 1, 25>(13);
        stats_agree::<6, 6, 1, 36>(14);
        stats_agree::<5, 7, 1, 35>(15);
        stats_agree::<7, 7, 1, 49>(16);
    }

    #[test]
    fn move_map_matches_playing_each_move() {
        agree::<1, 9, 1, 9>(1);
        agree::<3, 3, 1, 9>(2);
        agree::<4, 4, 1, 16>(3);
        agree::<5, 5, 1, 25>(4);
        agree::<5, 7, 1, 35>(5);
        agree::<6, 6, 1, 36>(6);
        agree::<7, 7, 1, 49>(7);
    }
}
