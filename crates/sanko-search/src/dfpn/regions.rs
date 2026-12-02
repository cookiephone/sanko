//! The closed-region solver: a static win for Black when every region left on
//! the board is enclosed by unconditionally alive Black chains and Black wins
//! the local game of each (see [`RegionSolver::won`]).

use std::collections::HashMap;

use sanko_core::GOLDEN_GAMMA;

use super::{DfpnStats, RegionConfig};

/// Closed-region local game state (see [`RegionSolver::local_black_wins`]):
/// full bitboards, so the key is exact on any board size.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct RegionKey {
    region: u64,
    a0: u64,
    white: u64,
    fills: u64,
    white_to_move: bool,
}

/// Multiply-rotate hasher for the region memo (std's `SipHash` showed up as
/// ~12% of a 5×5 profile). Not DoS-resistant: the keys are our own bitboards.
#[derive(Default, Debug)]
struct RegionHash(u64);

impl std::hash::Hasher for RegionHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(23) ^ i).wrapping_mul(GOLDEN_GAMMA);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
}

type RegionHasher = std::hash::BuildHasherDefault<RegionHash>;

/// Most entries of a worker's memo before it is cleared.
const MEMO_MAX: usize = 1 << 20;

/// A worker's closed-region solver: its limits and its memo of local games.
#[derive(Debug)]
pub(super) struct RegionSolver<const COLS: usize, const NPOINTS: usize> {
    cfg: RegionConfig,
    /// The local games' results (the games are acyclic, so the results are
    /// path-free).
    memo: HashMap<RegionKey, bool, RegionHasher>,
}

impl<const COLS: usize, const NPOINTS: usize> RegionSolver<COLS, NPOINTS> {
    pub(super) fn new(cfg: RegionConfig) -> Self {
        Self { cfg, memo: HashMap::default() }
    }

    /// Closed-region analysis for Black (the side that must own everything),
    /// on a board with Black stones `black`, White stones `white` and
    /// unconditionally alive Black stones `alive` (pure-eye analysis).
    /// Applies when every region (component of non-Black points) is enclosed
    /// by alive Black chains, each of which has two *eyes* (below). Each other
    /// region is then a local game in which White moves first (and may pass)
    /// and Black may only make *permanent* moves: empty points adjacent to the
    /// walls or to earlier fills, which join an unconditionally alive chain.
    /// Black wins a region on reaching a state with no White stones and every
    /// empty point adjacent to Black: the pure-eye analysis then certifies the
    /// whole board once every region is there (eyes keep every chain alive,
    /// and each region is territory of its alive borders).
    ///
    /// Soundness: (i) Composition: Black answers each White move in the region
    /// it was played in and, after a White pass, moves in an unfinished region.
    /// A White move into a region already won (no White stone, every point a
    /// Black stone or adjacent to one) is answered there by the pure-eye
    /// strategy, whose argument is local to the region (the walls are
    /// permanent): White can neither make an eye nor capture there.
    /// (ii) Termination: every Black move adds a permanent stone. (iii)
    /// Positional superko: each Black move adds a permanent stone, so it never
    /// repeats a board of the continuation, and it cannot repeat an earlier
    /// board unless a Black stone was once captured inside a region (the caller
    /// checks the returned territory against the path's captures, exactly as
    /// for pure-eye leaves). (iv) Superko only ever removes White options. The
    /// restriction to permanent moves makes each local game acyclic, hence
    /// history-free and cacheable. It is conservative: kills that need an
    /// interior (vital-point) move are missed.
    ///
    /// Returns the union of the regions (the leaf's territory) if Black wins
    /// all. Failures are counted in `stats`.
    pub(super) fn won(&mut self, black: u64, white: u64, alive: u64, stats: &mut DfpnStats) -> Option<u64> {
        let mut rest = sanko_core::board_mask::<NPOINTS>() & !black;
        let mut terr = 0u64;
        let mut regions: Vec<u64> = Vec::new();
        while rest != 0 {
            let region = Self::flood(rest & rest.wrapping_neg(), rest);
            rest &= !region;
            // Every Black stone bordering the region must be unconditionally alive.
            if Self::dil(region) & black & !alive != 0 {
                return None;
            }
            if region.count_ones() > self.cfg.max {
                stats.region_too_big += 1;
                return None;
            }
            regions.push(region);
            terr |= region;
        }
        // Every Black chain keeps two *eyes* (regions all of whose points, White
        // stones included, are adjacent to it), vital throughout the
        // continuation: Black only plays there to capture, freeing points that
        // are again adjacent to the chain, and White can never fill an eye's last
        // empty point (no suicide, and the chain cannot be captured while its
        // other eye stands). So each chain stays unconditionally alive while the
        // other regions are fought over (fills merge into it). Implied by the
        // check above (every chain borders a region, so every chain is in X*,
        // which needs two pure eyes among these regions) and kept as a defensive
        // check: its failure counter is 0 in every record run.
        let mut chains = black;
        while chains != 0 {
            let c = Self::flood(chains & chains.wrapping_neg(), black);
            chains &= !c;
            let near = Self::dil(c);
            if regions.iter().filter(|&&r| r & !near == 0).count() < 2 {
                stats.region_no_eyes += 1;
                return None;
            }
        }
        let anchors = Self::dil(black);
        for &region in &regions {
            let a0 = anchors & region;
            if white & region == 0 && region & !a0 == 0 {
                continue; // already won: no White stone, every point anchored
            }
            if !self.local_black_wins(region, a0, white & region, 0, true) {
                stats.region_lost += 1;
                return None;
            }
        }
        Some(terr)
    }

    #[inline]
    const fn dil(b: u64) -> u64 {
        sanko_core::dilate_bits::<COLS, NPOINTS>(b)
    }

    /// The points of `within` connected to `seed ∩ within`.
    #[inline]
    const fn flood(seed: u64, within: u64) -> u64 {
        sanko_core::flood_bits::<COLS, NPOINTS>(seed, within)
    }

    /// The chains of `stones` next to `p` that have no liberty among `empty`
    /// (a stone at `p` captures them, `empty` being the empty points after it).
    const fn captured(p: u64, stones: u64, empty: u64) -> u64 {
        let mut out = 0;
        let mut adj = Self::dil(p) & stones;
        while adj != 0 {
            let chain = Self::flood(adj & adj.wrapping_neg(), stones);
            adj &= !chain;
            if Self::dil(chain) & empty == 0 {
                out |= chain;
            }
        }
        out
    }

    /// Record a local game's result. The memo is per worker and bounded:
    /// clearing it loses only memoized results.
    fn memoize(&mut self, key: RegionKey, result: bool) -> bool {
        if self.memo.len() > MEMO_MAX {
            self.memo.clear();
        }
        self.memo.insert(key, result);
        result
    }

    /// The local game of [`Self::won`]: `a0` = region points adjacent to the
    /// wall, `white`/`fills` = White stones and Black's permanent fills in the
    /// region. Memoized (the game is acyclic, so results are path-free).
    fn local_black_wins(&mut self, region: u64, a0: u64, white: u64, fills: u64, white_to_move: bool) -> bool {
        if region.count_ones() <= self.cfg.interior {
            return self.local_black_wins_interior(region, a0, white, fills, white_to_move);
        }
        let empty = region & !white & !fills;
        let anchored = a0 | Self::dil(fills);
        if white == 0 && empty & !anchored == 0 {
            return true;
        }
        let key = RegionKey { region, a0, white, fills, white_to_move };
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        let result = if white_to_move {
            // Pass, or any point where the White chain keeps a liberty (White
            // can never capture: every Black stone here is alive).
            let mut ok = self.local_black_wins(region, a0, white, fills, false);
            let mut cand = empty;
            while ok && cand != 0 {
                let p = cand & cand.wrapping_neg();
                cand &= cand - 1;
                let w2 = white | p;
                if Self::dil(Self::flood(p, w2)) & empty & !p == 0 {
                    continue; // suicide
                }
                ok = self.local_black_wins(region, a0, w2, fills, false);
            }
            ok
        } else {
            let mut cand = empty & anchored;
            let mut win = false;
            while !win && cand != 0 {
                let p = cand & cand.wrapping_neg();
                cand &= cand - 1;
                let w2 = white & !Self::captured(p, white, empty & !p);
                win = self.local_black_wins(region, a0, w2, fills | p, true);
            }
            win
        };
        self.memoize(key, result)
    }

    /// [`Self::local_black_wins`] with interior moves (`RegionConfig::interior`).
    /// Black may play any empty point of the region (not suicide). Black stones
    /// connected to the walls (through fills on wall-adjacent points `a0`) are
    /// alive. The others are *interior* and vulnerable: if a White move would
    /// capture any of them, that White move wins the local game for White
    /// (conservative). So in every line Black wins, no Black stone is ever
    /// captured: Black's stones only accumulate, the game stays acyclic and
    /// history-free (memoized on the full state), and each Black move adds a
    /// permanent stone (superko as in [`Self::won`]). A region is won when it
    /// holds no White stone, all its Black stones are connected to the walls,
    /// and every empty point touches them (or the walls): the same won state as
    /// without interior moves, so the composition argument is unchanged.
    fn local_black_wins_interior(&mut self, region: u64, a0: u64, white: u64, fills: u64, white_to_move: bool) -> bool {
        let empty = region & !white & !fills;
        let connected = Self::flood(fills & a0, fills);
        let anchored = a0 | Self::dil(connected);
        if white == 0 && fills & !connected == 0 && empty & !anchored == 0 {
            return true;
        }
        let key = RegionKey { region, a0, white, fills, white_to_move };
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        let interior = fills & !connected;
        let result = if white_to_move {
            // White passes or plays any empty point. A White move that takes the
            // last liberty of an interior Black chain wins for White. Otherwise
            // White's own chain needs a liberty (no suicide).
            let mut ok = self.local_black_wins_interior(region, a0, white, fills, false);
            let mut cand = empty;
            while ok && cand != 0 {
                let p = cand & cand.wrapping_neg();
                cand &= cand - 1;
                let empty2 = empty & !p;
                if Self::captured(p, interior, empty2) != 0 {
                    ok = false;
                    break;
                }
                let w2 = white | p;
                if Self::dil(Self::flood(p, w2)) & empty2 == 0 {
                    continue; // suicide
                }
                ok = self.local_black_wins_interior(region, a0, w2, fills, false);
            }
            ok
        } else {
            let mut cand = empty;
            let mut win = false;
            while !win && cand != 0 {
                let p = cand & cand.wrapping_neg();
                cand &= cand - 1;
                let f2 = fills | p;
                let w2 = white & !Self::captured(p, white, empty & !p);
                // An interior Black chain must keep a liberty (no suicide),
                // while a chain reaching the walls is alive.
                let chain = Self::flood(p, f2);
                if chain & a0 == 0 && Self::dil(chain) & (region & !w2 & !f2) == 0 {
                    continue;
                }
                win = self.local_black_wins_interior(region, a0, w2, f2, true);
            }
            win
        };
        self.memoize(key, result)
    }
}
