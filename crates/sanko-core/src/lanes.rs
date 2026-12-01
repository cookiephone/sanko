//! Eight 64-bit lanes in one 64-byte block, one AVX-512 register: the board's
//! hashes under the eight symmetries, which the search updates, minimizes and
//! compares together. With AVX-512 the reductions are single instructions,
//! elsewhere plain loops (that the compiler may vectorize) give the same results.

/// Eight 64-bit lanes, 64-byte aligned (one cache line, one AVX-512 register).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
#[repr(C, align(64))]
pub struct Lanes8(pub [u64; 8]);

impl Lanes8 {
    pub const ZERO: Self = Self([0; 8]);

    /// Lane-wise XOR.
    #[inline]
    #[must_use]
    pub fn xor(self, o: Self) -> Self {
        let mut r = self.0;
        for (a, b) in r.iter_mut().zip(o.0) {
            *a ^= b;
        }
        Self(r)
    }

    /// The least value among the lanes selected by `mask` (which must include
    /// lane 0) and the first such lane holding it.
    #[inline]
    #[must_use]
    pub fn min_first(&self, mask: u8) -> (u64, u8) {
        debug_assert!(mask & 1 != 0, "the mask must include lane 0");
        imp::min_first(&self.0, mask)
    }

    /// Bit `s` set iff lane `s` is selected by `mask` and equals `x`.
    #[inline]
    #[must_use]
    pub fn eq_mask(&self, x: u64, mask: u8) -> u8 {
        imp::eq_mask(&self.0, x, mask)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[allow(unsafe_code, unused_unsafe)]
mod imp {
    use core::arch::x86_64::{
        _mm512_loadu_si512, _mm512_mask_cmpeq_epu64_mask, _mm512_mask_reduce_min_epu64, _mm512_set1_epi64,
    };

    #[inline]
    pub(super) fn min_first(v: &[u64; 8], mask: u8) -> (u64, u8) {
        // SAFETY: AVX-512F is enabled at compile time (the cfg above), and `v` is
        // 64 readable bytes. The load needs no alignment (a `Lanes8` is aligned,
        // a plain array need not be).
        unsafe {
            let x = _mm512_loadu_si512(v.as_ptr().cast());
            let m = _mm512_mask_reduce_min_epu64(mask, x);
            let eq = _mm512_mask_cmpeq_epu64_mask(mask, x, _mm512_set1_epi64(m as i64));
            (m, eq.trailing_zeros() as u8)
        }
    }

    #[inline]
    pub(super) fn eq_mask(v: &[u64; 8], x: u64, mask: u8) -> u8 {
        // SAFETY: as in `min_first`.
        unsafe {
            let a = _mm512_loadu_si512(v.as_ptr().cast());
            _mm512_mask_cmpeq_epu64_mask(mask, a, _mm512_set1_epi64(x as i64))
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
use portable as imp;

/// The plain implementation: used without AVX-512, and compared with the
/// AVX-512 one in the tests of builds that have both.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f", not(test)), allow(dead_code))]
mod portable {
    #[inline]
    pub(super) fn min_first(v: &[u64; 8], mask: u8) -> (u64, u8) {
        let mut best = v[0];
        let mut s_best = 0u8;
        for (s, &h) in v.iter().enumerate().skip(1) {
            if mask & (1 << s) != 0 && h < best {
                best = h;
                s_best = s as u8;
            }
        }
        (best, s_best)
    }

    #[inline]
    pub(super) fn eq_mask(v: &[u64; 8], x: u64, mask: u8) -> u8 {
        let mut m = 0u8;
        for (s, &h) in v.iter().enumerate() {
            m |= u8::from(h == x) << s;
        }
        m & mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_first_takes_the_first_least_lane_of_the_mask() {
        let v = Lanes8([7, 3, 9, 3, 1, 1, 8, 0]);
        assert_eq!(v.min_first(0b1111), (3, 1));
        assert_eq!(v.min_first(0xFF), (0, 7));
        assert_eq!(v.min_first(0b0111_1111), (1, 4));
        assert_eq!(v.min_first(1), (7, 0));
        let w = Lanes8([5, 5, 5, 5, 5, 5, 5, 5]);
        assert_eq!(w.min_first(0xFF), (5, 0));
    }

    #[test]
    fn the_built_implementation_agrees_with_the_portable_one() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for t in 0..100_000u32 {
            // Few distinct values, so ties and equal lanes are common.
            let mut v = [0u64; 8];
            for a in &mut v {
                *a = if t % 2 == 0 { next() % 5 } else { next() };
            }
            let mask = (next() as u8) | 1;
            assert_eq!(imp::min_first(&v, mask), portable::min_first(&v, mask), "{v:?} {mask:#b}");
            let probe = if t % 3 == 0 { v[(next() % 8) as usize] } else { next() % 5 };
            assert_eq!(imp::eq_mask(&v, probe, mask), portable::eq_mask(&v, probe, mask), "{v:?} {probe} {mask:#b}");
        }
    }

    #[test]
    fn eq_mask_and_xor() {
        let v = Lanes8([7, 3, 9, 3, 1, 1, 8, 3]);
        assert_eq!(v.eq_mask(3, 0xFF), 0b1000_1010);
        assert_eq!(v.eq_mask(3, 0x0F), 0b0000_1010);
        let x = v.xor(Lanes8([1, 1, 1, 1, 0, 0, 0, 0]));
        assert_eq!(x.0, [6, 2, 8, 2, 1, 1, 8, 3]);
    }
}
