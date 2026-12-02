//! The GHI bookkeeping of proofs under positional superko (see the module
//! docs of [`super`]): the attributes a proof carries, the Bloom filter and
//! set hashes they are made of, and the keys of alternate and twin entries.

use crate::pntt::PnEntry;

/// A bijective non-linear mix (the splitmix64 finalizer of `x` with a
/// constant XOR'd in), so XOR-ing mixed board hashes is a set hash with no
/// exploitable linear structure.
#[inline]
pub(super) const fn mix(x: u64) -> u64 {
    sanko_core::mix64(x ^ 0x5851_F42D_4C95_7F2D)
}

/// A second bijective non-linear mix, independent of `mix` (murmur3 finalizer
/// constants): the XOR of `mix2` over the path's boards is a second set hash.
#[inline]
pub(super) const fn mix2(x: u64) -> u64 {
    let mut z = x ^ 0xD6E8_FEB8_6659_FD93;
    z = (z ^ (z >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z = (z ^ (z >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^ (z >> 33)
}

/// The two words of the blocked 128-bit Bloom filter of a board with canonical
/// hash `canon`: two bits in the first or the second word. They are taken from
/// the mixed hash, since the canonical hash is the least of the symmetric
/// images' hashes and its top bits lean towards zero.
#[inline]
pub(super) const fn bloom_pair(canon: u64) -> (u64, u64) {
    let m = mix(canon);
    let b = (1u64 << (m >> 58)) | (1u64 << ((m >> 52) & 63));
    if (m >> 40) & 1 == 0 { (b, 0) } else { (0, b) }
}

/// Superko exclusion targets of a proof (raw-frame board hashes of ancestors
/// whose presence removed a loser move).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum Target {
    #[default]
    None,
    One(u64),
    /// Two or more targets, or a symmetry-merge dependency: path-specific. The
    /// bits record why (statistics only): `MANY_OVERFLOW`, `MANY_MERGE`, `MANY_TABLE`.
    Many(u8),
}

/// Two different exclusion targets met.
pub(super) const MANY_OVERFLOW: u8 = 1;
/// A loss whose proof relied on a symmetry merge of sibling moves.
pub(super) const MANY_MERGE: u8 = 2;
/// Inherited from a path-specific table entry (the table keeps no targets).
pub(super) const MANY_TABLE: u8 = 4;

/// Alternate base keys (`key ^ ALT_KEYS[i]`): a target-free proof whose base slot
/// already holds another path's proof is stored under one of them, so that other
/// paths can still find it. An alternate is a full proof of the same position
/// with its own attributes, accepted only through the 128-bit identity and the
/// transfer test, exactly like a base proof.
/// Its key can collide with another position's key, as a twin key can, and the
/// second hash rejects such a hit.
pub(super) const ALT_KEYS: [u64; 2] = [0x8F3C_6A1E_5B27_D94B, 0x3B9D_1F05_E6A4_C877];

/// Second-hash keys (`Searcher::key2`): side to move and the pass state.
pub(super) const K2_STM_BLACK: u64 = 0x6A09_E667_F3BC_C908;
pub(super) const K2_STM_WHITE: u64 = 0xBB67_AE85_84CA_A73B;
pub(super) const K2_PASS: u64 = 0x3C6E_F372_FE94_F82B;

/// Second-hash key of a stone of colour index `c` (0 Black, 1 White) on point `i`.
pub(super) const fn k2_point(i: usize, c: usize) -> u64 {
    mix(0xA076_1D64_78BD_642F ^ ((i * 2 + c) as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB))
}

/// Whether a path-specific proof found under this path's twin key (its second
/// hash already checked) is a proof of the identical superko game: the same
/// canonical key, path signature `sig` and frame `sym`, so the same raw board
/// with the same set of earlier boards. A mirror image of the board with the
/// same board set is another game. A path whose signature equals an
/// `ALT_KEYS` constant has an alternate slot as its twin key: the entry there
/// is not path-specific, and `many` rejects it.
pub(super) const fn same_game(t: &PnEntry, sym: u8, sig: u64) -> bool {
    t.many && t.sym == sym && t.sig == sig
}

impl Target {
    pub(super) const fn union(self, o: Self) -> Self {
        match (self, o) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::One(a), Self::One(b)) if a == b => Self::One(a),
            (Self::One(_), Self::One(_)) => Self::Many(MANY_OVERFLOW),
            (Self::Many(a), Self::Many(b)) => Self::Many(a | b),
            (Self::Many(a), Self::One(_)) | (Self::One(_), Self::Many(a)) => Self::Many(a),
        }
    }

    /// Cause bits of a `Many` (0 otherwise).
    pub(super) const fn many_causes(self) -> u8 {
        match self {
            Self::Many(c) => c,
            _ => 0,
        }
    }

    pub(super) const fn without(self, h: u64) -> Self {
        match self {
            Self::One(a) if a == h => Self::None,
            x => x,
        }
    }
}

/// GHI attributes of a proof (see module docs), over the boards produced by
/// the proof's *winner*, since only those can make a transferred proof invalid (a
/// repeated loser-produced board merely removes a loser option). `cb`/`cw` are
/// the black and white stones present on every such board, in the current frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Attrs {
    pub(super) bloom: u64,
    /// Second word of the blocked 128-bit Bloom filter (see `bloom_pair`).
    pub(super) bloom2: u64,
    pub(super) target: Target,
    pub(super) min_stones: u8,
    pub(super) cb: u64,
    pub(super) cw: u64,
    /// Union of the winner's territory over the proof's static leaves.
    pub(super) terr: u64,
}

impl Attrs {
    /// The attributes of a node that is not proven, paired only with nonzero
    /// numbers (an abort, a threshold, a child's initial value). On a proof they
    /// would be unsound: the all-zero Bloom filter claims "no winner boards" and
    /// never rejects a transfer. No proof carries them: with no winner boards
    /// the common-stone sets are full, and every winner board sets Bloom bits.
    pub(super) const UNPROVEN: Self = Self { bloom: 0, bloom2: 0, target: Target::None, min_stones: 0, cb: 0, cw: 0, terr: 0 };

    /// No boards (identity of `join`).
    pub(super) const fn empty<const NPOINTS: usize>() -> Self {
        let full = sanko_core::board_mask::<NPOINTS>();
        Self {
            bloom: 0,
            bloom2: 0,
            target: Target::None,
            min_stones: u8::MAX,
            cb: full,
            cw: full,
            terr: 0,
        }
    }

    pub(super) const fn join(self, o: Self) -> Self {
        Self {
            bloom: self.bloom | o.bloom,
            bloom2: self.bloom2 | o.bloom2,
            target: self.target.union(o.target),
            min_stones: if self.min_stones < o.min_stones { self.min_stones } else { o.min_stones },
            cb: self.cb & o.cb,
            cw: self.cw & o.cw,
            terr: self.terr | o.terr,
        }
    }
}
