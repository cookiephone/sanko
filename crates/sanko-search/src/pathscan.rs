//! The path's boards as the transfer test reads them, in structure-of-arrays
//! form: black stones, white stones, stone count and the two Bloom words of
//! each board, in separate arrays, so that one 512-bit compare tests eight
//! ancestors at once.
//!
//! A stored proof transfers to the current path unless some earlier board on
//! it could be a board its winner produced: one that holds every stone common
//! to those boards, has at least their least stone count, and hits their Bloom
//! filter (see `Searcher::transfers`). With AVX-512 the four tests run as
//! masked lane compares over eight ancestors per step, the Bloom test picking
//! per lane the word that holds the board's two bits. The answer is exactly
//! that of testing the boards one by one.

/// The path's boards for the transfer test (see the module docs).
#[derive(Debug, Default)]
pub(crate) struct PathScan {
    black: Vec<u64>,
    white: Vec<u64>,
    stones: Vec<u64>,
    /// The board's Bloom bits: in the first word (`b1 != 0`) or the second.
    b1: Vec<u64>,
    b2: Vec<u64>,
}

impl PathScan {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            black: Vec::with_capacity(n),
            white: Vec::with_capacity(n),
            stones: Vec::with_capacity(n),
            b1: Vec::with_capacity(n),
            b2: Vec::with_capacity(n),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, black: u64, white: u64, stones: u8, bloom: (u64, u64)) {
        self.black.push(black);
        self.white.push(white);
        self.stones.push(u64::from(stones));
        self.b1.push(bloom.0);
        self.b2.push(bloom.1);
    }

    #[inline]
    pub(crate) fn pop(&mut self) {
        self.black.pop();
        self.white.pop();
        self.stones.pop();
        self.b1.pop();
        self.b2.pop();
    }

    /// The number of boards (debug checks).
    pub(crate) const fn len(&self) -> usize {
        self.black.len()
    }

    /// The Bloom words of the latest board.
    #[inline]
    pub(crate) fn top_bloom(&self) -> (u64, u64) {
        let n = self.b1.len() - 1;
        (self.b1[n], self.b2[n])
    }

    /// Whether one of the first `n` boards holds every stone of `cb` (black)
    /// and `cw` (white), has at least `min_stones` stones, and hits the Bloom
    /// filter (`bloom` for boards whose bits are in the first word, `sig` for
    /// the others).
    #[inline]
    pub(crate) fn any_match(&self, n: usize, cb: u64, cw: u64, min_stones: u8, bloom: u64, sig: u64) -> bool {
        // The vector loads below rely on it (one compare per call).
        assert!(n <= self.black.len(), "path scan of {n} boards past its {} boards", self.black.len());
        imp::any_match(self, n, cb, cw, u64::from(min_stones), bloom, sig)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[allow(unsafe_code, unused_unsafe)]
mod imp {
    use core::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_mask_cmpeq_epi64_mask, _mm512_mask_cmpge_epu64_mask,
        _mm512_mask_test_epi64_mask, _mm512_maskz_loadu_epi64, _mm512_set1_epi64,
    };

    pub(super) fn any_match(scan: &super::PathScan, count: usize, cb: u64, cw: u64, min: u64, bloom: u64, sig: u64) -> bool {
        debug_assert!(count <= scan.black.len());
        // SAFETY: AVX-512F is enabled at compile time (the cfg above). Every
        // load is masked to the lanes below `count`, which index the five
        // arrays (all of length at least `count`), and masked-off lanes are
        // not read.
        unsafe {
            let vab = _mm512_set1_epi64(cb as i64);
            let vaw = _mm512_set1_epi64(cw as i64);
            let vmin = _mm512_set1_epi64(min as i64);
            let vbloom = _mm512_set1_epi64(bloom as i64);
            let vsig = _mm512_set1_epi64(sig as i64);
            let load = |v: &Vec<u64>, i: usize, k: u8| -> __m512i { _mm512_maskz_loadu_epi64(k, v.as_ptr().add(i).cast()) };
            let mut at = 0;
            while at < count {
                let lanes: u8 = if count - at >= 8 { 0xFF } else { ((1u16 << (count - at)) - 1) as u8 };
                let mut hit = _mm512_mask_cmpeq_epi64_mask(lanes, _mm512_and_si512(load(&scan.black, at, lanes), vab), vab);
                hit = _mm512_mask_cmpeq_epi64_mask(hit, _mm512_and_si512(load(&scan.white, at, lanes), vaw), vaw);
                hit = _mm512_mask_cmpge_epu64_mask(hit, load(&scan.stones, at, lanes), vmin);
                if hit != 0 {
                    let b1 = load(&scan.b1, at, hit);
                    let b2 = load(&scan.b2, at, hit);
                    let first = _mm512_mask_test_epi64_mask(hit, b1, b1);
                    let hit1 = _mm512_mask_cmpeq_epi64_mask(first, _mm512_and_si512(vbloom, b1), b1);
                    let hit2 = _mm512_mask_cmpeq_epi64_mask(hit & !first, _mm512_and_si512(vsig, b2), b2);
                    if hit1 | hit2 != 0 {
                        return true;
                    }
                }
                at += 8;
            }
            false
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
use portable as imp;

/// The plain implementation: used without AVX-512, and compared with the
/// AVX-512 one in the tests of builds that have both.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f", not(test)), allow(dead_code))]
mod portable {
    pub(super) fn any_match(s: &super::PathScan, n: usize, cb: u64, cw: u64, min: u64, bloom: u64, sig: u64) -> bool {
        (0..n).any(|i| {
            s.black[i] & cb == cb
                && s.white[i] & cw == cw
                && s.stones[i] >= min
                && if s.b1[i] == 0 { sig & s.b2[i] == s.b2[i] } else { bloom & s.b1[i] == s.b1[i] }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_match_agrees_with_testing_boards_one_by_one() {
        let mut x = sanko_core::GOLDEN_GAMMA;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut hits = 0;
        for round in 0..20_000 {
            let mut s = PathScan::default();
            let len = 1 + (next() % 40) as usize;
            let mut boards = Vec::new();
            for _ in 0..len {
                let (black, white) = (next() & next(), next() & next());
                let stones = (next() % 30) as u8;
                let m = next();
                let bits = (1u64 << (m >> 58)) | (1u64 << ((m >> 52) & 63));
                let bloom = if m & 1 == 0 { (bits, 0) } else { (0, bits) };
                s.push(black, white, stones, bloom);
                boards.push((black, white, stones, bloom));
            }
            let n = (next() % (len as u64 + 1)) as usize;
            let (cb, cw) = if round % 3 == 0 { (0, 0) } else { (next() & next() & next(), next() & next() & next()) };
            let min = (next() % 20) as u8;
            let (bloom, sig) = (next() | next(), next() | next());
            let want = boards[..n].iter().any(|&(b, w, st, (b1, b2))| {
                b & cb == cb && w & cw == cw && st >= min && if b1 == 0 { sig & b2 == b2 } else { bloom & b1 == b1 }
            });
            assert_eq!(s.any_match(n, cb, cw, min, bloom, sig), want, "round {round}");
            assert_eq!(portable::any_match(&s, n, cb, cw, u64::from(min), bloom, sig), want, "round {round} (portable)");
            hits += usize::from(want);
            s.pop();
        }
        assert!(hits > 1000 && hits < 19_000, "{hits}");
    }
}
