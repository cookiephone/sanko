//! Depth-first proof-number search (df-pn) over the transposition DAG, with a
//! sound, cheap treatment of the GHI problem under positional superko.
//!
//! ## Why df-pn
//!
//! A best-first search tree keeps every explored-but-unsolved node live. On
//! 4×4 that is a multi-GB frontier and on 4×5 it exhausts memory. df-pn
//! (Nagai 2002) keeps only the current root→leaf path on the stack and *all*
//! other search state (proof/disproof numbers of unproven nodes and the
//! proofs themselves) in a fixed-size transposition table, so memory is
//! bounded by the table, and transpositions are shared rather than
//! re-expanded.
//!
//! ## Negamax formulation
//!
//! Every node stores `(phi, delta)` from the side to move's view: `phi` is the
//! proof number of "side to move wins", `delta` that of "side to move loses".
//! `phi(n) = min_c delta(c)`, `delta(n) = Σ_c phi(c)`. Solved: win = `(0, ∞)`,
//! loss = `(∞, 0)`. The descent is standard df-pn (`mid`), optionally with the
//! 1+ε trick on the selected child's threshold.
//!
//! ## GHI under positional superko
//!
//! A position's TT key ignores history, but superko legality does not. A proof
//! `T` of node `N` computed with path history `H` transfers to another path `H'`
//! iff
//!
//! 1. no *winner* move of `T` becomes illegal under `H'` (i.e. no board of `T`
//!    is an ancestor on `H'`), and
//! 2. no *loser* move that was excluded under `H` (because it repeated an
//!    ancestor of `N`) becomes legal under `H'` (i.e. every such *exclusion
//!    target* board is still on `H'`).
//!
//! (Within `T` the internal path is identical on both histories, and terminal
//! and pure-eye static leaves are history-independent.) Each proof therefore carries
//! attributes (see [`crate::pntt`]): a Bloom filter over the canonical hashes of
//! its boards (checks 1 conservatively, since a Bloom miss is a proof of absence),
//! whether it has an exclusion target (any surviving target makes the proof
//! path-specific: it is stored under the twin key only), the fewest stones on any proof board (an
//! ancestor with fewer stones cannot be a proof board), and, for a path-specific
//! proof, the set-signature of the path it was proved on. Attributes compose bottom-up exactly:
//! a won node's proof is its winning child's plus itself, and a lost node's is the
//! union of all children's plus itself, plus its own superko exclusions.
//!
//! A target-free proof (base or alternate slot) is reused only through the
//! transfer test, which uses exact data only (exact board hashes in the Bloom
//! filter, exact stone sets and captures), on its own path as on any other: no
//! step relies on a hash being collision-free.
//!
//! Proofs whose exclusions are path-specific are stored under a **twin** key
//! (`position key ^ path signature`). This is Kishimoto & Müller's base/twin split,
//! with two independent non-linear set hashes of the path's boards (`mix` and
//! `mix2` of each board, XOR'd over the path). The twin key carries the first,
//! and the entry's second hash is sealed with the second, so a twin proof is
//! reused only on a path whose board set agrees with its own in both 64-bit
//! signatures (the identical superko game up to a 2^-128 accident). When a base
//! proof fails to transfer, the node is searched under its twin key on that path.
//!
//! Base slots are write-once. A target-free proof that finds its base slot
//! taken by another path's proof, or that was proved for a child searched under
//! its twin key, is stored under one of two **alternate** base keys
//! (`key ^ ALT_KEYS[i]`, chosen by the path signature) rather than the twin key.
//! Any path can reuse it there through the same 128-bit identity and transfer
//! test as a base proof, while a twin-key proof serves only the identical game.
//!
//! Symmetry: sibling moves are merged only under symmetries that fix *every*
//! board on the path (then the superko games are isomorphic too). A lost node
//! whose proof relied on such a merge is marked path-specific.
//!
//! ## Initial numbers
//!
//! A new child's proof and disproof numbers come from the learned prior (a
//! logistic model of the probability p that the side to move wins, over cheap
//! board features, see [`crate::prior`]: `1 + S·(−ln p)` and `1 + S·(−ln(1−p))`)
//! or from the eye-space prior (White's black-free area). Either only orders the
//! search: an unsolved child's numbers are always in `[1, 2^40]`, and a child is
//! solved only by a terminal, static, table or searched proof.
//!
//! ## Pruning the conjectured winner's moves
//!
//! With `prune_for = Some(c)`, side `c` never fills its own single-point eyes
//! and never plays inside its own certified territory (unless a `c` stone was
//! captured there on the path). `keep_tempo` keeps one such move per node.
//! Dropping a *winner's* option can never make a proof of `c` winning invalid,
//! but it makes disproofs of `c` unsound, so a root result against `c` is then
//! reported as unknown.

mod drivers;
mod ghi;
mod regions;
mod report;
mod simulate;
#[cfg(test)]
mod tests;
mod types;

use std::sync::atomic::Ordering;
use std::time::Instant;

use sanko_core::{
    BitBoard, Board, ChainStats, Color, DecideMap, GOLDEN_GAMMA, HashHistory, Lanes8, Move, MoveMap, PASS_KEY, PlayError, Point,
    Position, STM_BLACK, STM_WHITE, Symmetry, UndoInfo, terminal_winner,
};

pub use drivers::{root_children, solve_dfpn, solve_dfpn_resumable};
pub use types::{DfpnConfig, DfpnResult, DfpnStats, Progress, RegionConfig, ResumableResult};

use crate::pathscan::PathScan;
use crate::pntt::{INF as TT_INF, PnEntry, PnStatus, PnTable};
use crate::prior::{InitialNumbers, PRIOR_FEATURES, PriorCounts};
use crate::static_cache::StaticCache;
use drivers::Shared;
use ghi::{ALT_KEYS, Attrs, K2_PASS, K2_STM_BLACK, K2_STM_WHITE, MANY_MERGE, MANY_OVERFLOW, MANY_TABLE, Target, bloom_pair, k2_point};
use ghi::{mix, mix2, same_game};
use regions::RegionSolver;

/// Solved proof/disproof number. Proof numbers are 64-bit inside the search:
/// transposition double counting compounds through the DAG and overflows 32
/// bits on 3×5-sized problems, and a *saturated* sum can then never exceed the
/// root threshold (a livelock). The TT keeps 15-bit floating-point copies
/// (rounded down, never 0 or INF for an unsolved node).
const INF: u64 = u64::MAX;
/// Largest unsolved proof number.
const MAX_UNSOLVED: u64 = 1 << 62;

/// A proof number as the table stores it: unsolved numbers capped at
/// [`MAX_UNSOLVED`].
#[inline]
const fn to_tt(v: u64) -> u64 {
    if v == INF { TT_INF } else if v < MAX_UNSOLVED { v } else { MAX_UNSOLVED }
}
/// The winner of a finished game (two passes): a draw (integer komi) counts as
/// a White win.
fn winner_at_end<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    pos: &Position<ROWS, COLS, LANES, NPOINTS>,
    komi_times_two: i32,
) -> Color {
    terminal_winner(pos, komi_times_two).unwrap_or(Color::White)
}

const MAX_PLY: usize = 1000;

/// Stack of each search thread: the recursion depth follows the game length.
const STACK_BYTES: usize = 1 << 30;

/// Expansions a worker counts before it adds them to the shared count and
/// checks for a stop, a pause or a progress report.
const NODE_BATCH: u64 = 4096;

/// Expansions between progress lines, and before the first one.
const REPORT_EVERY: u64 = 1 << 23;
const FIRST_REPORT: u64 = 1 << 22;
/// Expansions between progress snapshots (see [`DfpnConfig::on_progress`]).
const SNAPSHOT_EVERY: u64 = 1 << 18;
/// The progress lines show the root's children every this many lines.
const ROOT_LINES_EVERY: u64 = 16;


/// log2 of the slots of the per-worker memo of the learned prior.
const PRIOR_MEMO_BITS: u32 = 12;

#[derive(Copy, Clone, Debug)]
struct Child {
    /// `Move::encode` of the move.
    mv: u8,
    phi: u64,
    delta: u64,
    /// Effective TT key (base or twin).
    key: u64,
    /// Canonical position key.
    base_key: u64,
    twin: bool,
    attrs: Attrs,
    /// No TT entry existed when the child was generated.
    fresh: bool,
}

#[derive(Copy, Clone, Debug, Default)]
struct PathEntry {
    stones: u8,
    black: u64,
    white: u64,
    /// Points where a stone of each color (`Color as usize`) was captured
    /// somewhere on the path up to this board.
    cap: [u64; 2],
}

struct Searcher<'a, const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize> {
    pos: Position<ROWS, COLS, LANES, NPOINTS>,
    hist: HashHistory,
    /// One entry per board on the path (parallel to `hist`'s stack).
    path: Vec<PathEntry>,
    /// The path's boards for the transfer test, in arrays (parallel to `path`).
    scan: PathScan,
    /// The raw board hashes `(hash, hash2)` of the path's boards (parallel to
    /// `path`), from which the path signatures are made.
    sig_src: Vec<(u64, u64)>,
    /// Prefix XORs of [`Self::sig_terms`] over `sig_src`: entry `i` is the pair
    /// of set-signatures of the first `i + 1` boards. Filled lazily by
    /// [`Self::sig`]: most generated children never read their signatures.
    sig_prefix: Vec<(u64, u64)>,
    /// The current board's hash under each symmetry (index 0 = raw).
    sym_hashes: Lanes8,
    /// The same under the board's second table (boards above 30 points, zero
    /// below). With `sym_hashes` it forms the exact 128-bit board key of each
    /// symmetric image, which the stabilizer and the path signatures need there.
    sym_hashes2: Lanes8,
    /// Bit `s` set ⇔ symmetry `s` fixes every board on the path.
    path_sym_mask: u8,
    tt: &'a PnTable,
    sc: &'a StaticCache,
    cfg: DfpnConfig,
    stats: DfpnStats,
    /// Move-generation order (point indices, centre first).
    order: Vec<usize>,
    /// `rank[idx]` = position of `idx` in `order`.
    rank: Vec<usize>,
    /// `sym_map[s][idx]` = index of `idx` under symmetry `s`.
    sym_map: Vec<Vec<usize>>,
    nsym: usize,
    /// Reusable child buffers, one per recursion depth.
    bufs: Vec<Vec<Child>>,
    /// Simulation: the shadow position on the proven sibling's line, its own
    /// history (from the simulation's start only), and child buffers per depth.
    shadow_pos: Position<ROWS, COLS, LANES, NPOINTS>,
    shadow_hist: HashHistory,
    sim_bufs: Vec<Vec<Child>>,
    started: Instant,
    next_report: u64,
    aborted: bool,
    sh: &'a Shared,
    tid: usize,
    par: bool,
    /// Nodes not yet added to `sh.nodes`.
    pending_nodes: u64,
    /// Latest root (phi, delta), for progress lines.
    root_pd: (u64, u64),
    /// Root children `(move code, phi, delta, TT key)` (worker 0, with
    /// progress). Reports refresh the numbers from the shared TT.
    root_kids: Vec<(u8, u64, u64, u64)>,
    /// The symmetry mask of the root (recorded with `root_kids`).
    root_sym_mask: u8,
    /// Seconds into the search before which no progress snapshot is built.
    next_progress: f64,
    /// `(selected move, phi, delta)` of the nodes at depths 0..4 on the current path.
    path_pd: [(u8, u64, u64); 4],
    /// `generate` lists every child, also after a winning one (see
    /// `children_numbers`). Never set during search.
    list_all: bool,
    /// The closed-region solver (see [`RegionSolver::won`]), if it is on.
    regions: Option<RegionSolver<COLS, NPOINTS>>,
    /// Memo of the learned prior's numbers by feature counts (see `learned_prior`).
    prior_memo: Vec<(u64, u64, u64, u64)>,
    /// Second Zobrist table, per symmetry: `zob2[s][i][c]` keys a `c` stone at
    /// `i` as seen under symmetry `s` (see [`Self::key2`]).
    zob2: Vec<[[u64; 2]; 64]>,
}

/// What [`Searcher::undo`] needs to take back a move: the position's undo
/// record and the path state the move changed.
#[derive(Clone, Copy)]
struct MoveUndo<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize> {
    undo: UndoInfo<ROWS, COLS, LANES, NPOINTS>,
    sym_hashes: Lanes8,
    sym_hashes2: Lanes8,
    path_sym_mask: u8,
}

/// Index of the inverse of symmetry `s` (in `Symmetry::ALL` order).
const fn sym_inverse(s: usize) -> usize {
    Symmetry::ALL[s].inverse() as usize
}

impl<'a, const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>
    Searcher<'a, ROWS, COLS, LANES, NPOINTS>
{
    /// A searcher at the position reached by `prefix` from the empty board
    /// (the prefix's boards form the superko history above the root).
    fn new(
        prefix: &[Move<ROWS, COLS>],
        tt: &'a PnTable,
        sc: &'a StaticCache,
        cfg: DfpnConfig,
        sh: &'a Shared,
        tid: usize,
    ) -> Self {
        let pos = Position::new();
        let nsym = Symmetry::all_for(ROWS, COLS).len();
        let mut order: Vec<usize> = (0..NPOINTS).collect();
        // Centre first: sort by squared distance from the board centre, ties by
        // index (deterministic).
        let dist = |i: usize| {
            let r = (i / COLS) as i64 * 2 - (ROWS as i64 - 1);
            let c = (i % COLS) as i64 * 2 - (COLS as i64 - 1);
            r * r + c * c
        };
        order.sort_by_key(|&i| (dist(i), i));
        let mut rank = vec![0; NPOINTS];
        for (k, &i) in order.iter().enumerate() {
            rank[i] = k;
        }
        let sym_map = Symmetry::ALL[..nsym]
            .iter()
            .map(|s| (0..NPOINTS).map(|i| s.apply_index(i, ROWS, COLS)).collect())
            .collect();
        let board = *pos.board();
        let mut sym_hashes = Lanes8::ZERO;
        for (h, &s) in sym_hashes.0.iter_mut().zip(&Symmetry::ALL[..nsym]) {
            *h = board.hash_under_symmetry(s);
        }
        let mut sym_hashes2 = Lanes8::ZERO;
        if Board::<ROWS, COLS, LANES, NPOINTS>::WIDE {
            for (h, &s) in sym_hashes2.0.iter_mut().zip(&Symmetry::ALL[..nsym]) {
                *h = board.hash2_under_symmetry(s);
            }
        }
        let mut hist = HashHistory::with_capacity(256);
        hist.push(board.key());
        let shadow_pos = pos.clone();
        let mut me = Self {
            pos,
            shadow_pos,
            shadow_hist: HashHistory::with_capacity(256),
            sim_bufs: Vec::new(),
            hist,
            path: Vec::with_capacity(256),
            scan: PathScan::with_capacity(256),
            sig_src: vec![(board.hash(), board.hash2())],
            sig_prefix: vec![Self::sig_terms(board.hash(), board.hash2())],
            sym_hashes,
            sym_hashes2,
            path_sym_mask: 0,
            tt,
            sc,
            cfg,
            stats: DfpnStats::default(),
            order,
            rank,
            sym_map,
            nsym,
            bufs: Vec::new(),
            started: Instant::now(),
            next_report: if cfg.on_progress.is_some() { SNAPSHOT_EVERY } else { FIRST_REPORT },
            aborted: false,
            sh,
            tid,
            par: cfg.threads > 1,
            pending_nodes: 0,
            root_pd: (0, 0),
            root_kids: Vec::new(),
            root_sym_mask: 1,
            next_progress: 0.0,
            path_pd: [(0, 0, 0); 4],
            list_all: false,
            zob2: Vec::new(),
            regions: cfg.regions.map(RegionSolver::new),
            prior_memo: vec![(u64::MAX, 0, 0, 0); 1 << PRIOR_MEMO_BITS],
        };
        me.zob2 = (0..nsym)
            .map(|s| {
                let mut t = [[0u64; 2]; 64];
                for (i, row) in t.iter_mut().enumerate().take(NPOINTS) {
                    let j = me.sym_map[s][i];
                    *row = [k2_point(j, 0), k2_point(j, 1)];
                }
                t
            })
            .collect();
        me.push_path([0, 0]);
        me.path_sym_mask = me.stabilizer();
        for &mv in prefix {
            me.do_move(mv).expect("illegal move in prefix");
        }
        me
    }

    /// The path entry of the current board.
    #[inline]
    fn top(&self) -> &PathEntry {
        self.path.last().expect("the path holds the root")
    }

    /// Put the current board on the path (its entry and its row of the path
    /// scan), with `cap` the points where stones were captured up to it.
    /// Inlined: a call in `after_play`, which runs for every generated child,
    /// cost 2% on the AVX2 build.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn push_path(&mut self, cap: [u64; 2]) {
        let (canon, _) = self.canon();
        let b = self.pos.board();
        let (black, white, stones) = (b.stones(Color::Black).bits(), b.stones(Color::White).bits(), b.stone_count() as u8);
        self.path.push(PathEntry { stones, black, white, cap });
        self.scan.push(black, white, stones, bloom_pair(canon));
    }

    /// The lanes of `sym_hashes` that hold a symmetry of this board.
    #[inline]
    const fn lane_mask(&self) -> u8 {
        ((1u16 << self.nsym) - 1) as u8
    }

    /// `(canonical board hash, index of the first symmetry attaining it)`.
    #[inline]
    fn canon(&self) -> (u64, u8) {
        self.sym_hashes.min_first(self.lane_mask())
    }

    /// Bitmask of symmetries fixing the current board.
    #[inline]
    fn stabilizer(&self) -> u8 {
        // Exact: the 64-bit hash up to 30 points, the 128-bit key above.
        let mask = self.lane_mask();
        let mut m = self.sym_hashes.eq_mask(self.sym_hashes.0[0], mask);
        if Board::<ROWS, COLS, LANES, NPOINTS>::WIDE {
            m &= self.sym_hashes2.eq_mask(self.sym_hashes2.0[0], mask);
        }
        m | 1
    }

    /// The two path signatures of the current path (XOR of [`Self::sig_terms`]
    /// over its boards), completing the lazy prefix first.
    #[inline]
    fn sig(&mut self) -> (u64, u64) {
        while self.sig_prefix.len() < self.sig_src.len() {
            let (h, h2) = self.sig_src[self.sig_prefix.len()];
            let (t1, t2) = Self::sig_terms(h, h2);
            let (p1, p2) = self.sig_prefix[self.sig_prefix.len() - 1];
            self.sig_prefix.push((p1 ^ t1, p2 ^ t2));
        }
        self.sig_prefix[self.sig_prefix.len() - 1]
    }

    /// The two per-board terms of the path signatures. Up to 30 points the
    /// 64-bit board hash is exact and is mixed alone. Above, both halves of the
    /// exact 128-bit board key go in, so that distinct boards give unrelated terms.
    #[inline]
    const fn sig_terms(h: u64, h2: u64) -> (u64, u64) {
        if Board::<ROWS, COLS, LANES, NPOINTS>::WIDE {
            (mix(h ^ mix2(h2 ^ 0x2545_F491_4F6C_DD1D)), mix2(h2 ^ mix(h ^ 0x9FB2_1C65_1E98_DF25)))
        } else {
            (mix(h), mix2(h))
        }
    }

    #[inline]
    const fn key_of(&self, canon: u64) -> u64 {
        let stm = match self.pos.to_move() {
            Color::Black => STM_BLACK,
            Color::White => STM_WHITE,
        };
        let passes = if self.pos.consecutive_passes() > 0 { PASS_KEY } else { 0 };
        canon ^ stm ^ passes
    }

    /// Play `mv` (already known legal or not) updating path bookkeeping.
    /// Returns the saved state for [`Self::undo`], or the play error.
    fn do_move(&mut self, mv: Move<ROWS, COLS>) -> Result<MoveUndo<ROWS, COLS, LANES, NPOINTS>, PlayError> {
        let mover = self.pos.to_move();
        let undo = self.pos.play(mv, &mut self.hist)?;
        Ok(self.after_play(mover, mv, undo))
    }

    /// [`Self::do_move`] of a stone at `p` with known captures `caps`, known not
    /// to be suicide (from the node's [`MoveMap`]).
    fn do_move_known(&mut self, p: Point<ROWS, COLS>, caps: u64) -> Result<MoveUndo<ROWS, COLS, LANES, NPOINTS>, PlayError> {
        let mover = self.pos.to_move();
        let undo = self.pos.play_known(p, BitBoard::from_bits(caps), &mut self.hist)?;
        Ok(self.after_play(mover, Move::Stone(p), undo))
    }

    /// The path bookkeeping after a played move (see [`Self::do_move`]).
    #[inline]
    fn after_play(
        &mut self,
        mover: Color,
        mv: Move<ROWS, COLS>,
        undo: UndoInfo<ROWS, COLS, LANES, NPOINTS>,
    ) -> MoveUndo<ROWS, COLS, LANES, NPOINTS> {
        // The record is assembled at the end: built first, it stays live through
        // the updates below (measurably slower on the AVX2 build).
        let saved = (self.sym_hashes, self.sym_hashes2, self.path_sym_mask);
        if let Move::Stone(p) = mv {
            let opp = mover.opponent();
            let pi = p.index();
            // All eight symmetric hashes at once: one 512-bit XOR per stone.
            let mut h = self.sym_hashes.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes(pi, mover));
            for q in &undo.captures {
                h = h.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes(q, opp));
            }
            self.sym_hashes = h;
            debug_assert_eq!(self.sym_hashes.0[0], self.pos.board().hash());
            if Board::<ROWS, COLS, LANES, NPOINTS>::WIDE {
                let mut h = self.sym_hashes2.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes2(pi, mover));
                for q in &undo.captures {
                    h = h.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes2(q, opp));
                }
                self.sym_hashes2 = h;
                debug_assert_eq!(self.sym_hashes2.0[0], self.pos.board().hash2());
            }
            // The path signatures follow lazily (see `sig`).
            self.sig_src.push((self.sym_hashes.0[0], self.sym_hashes2.0[0]));
            let mut cap = self.top().cap;
            cap[opp as usize] |= undo.captures.bits();
            self.push_path(cap);
            self.path_sym_mask &= self.stabilizer();
            let ply = self.hist.len() as u64;
            if ply > self.stats.max_ply {
                self.stats.max_ply = ply;
            }
        }
        MoveUndo { undo, sym_hashes: saved.0, sym_hashes2: saved.1, path_sym_mask: saved.2 }
    }

    /// Take back the move that returned `st`.
    fn undo(&mut self, st: &MoveUndo<ROWS, COLS, LANES, NPOINTS>) {
        self.pos.unmake(&st.undo, &mut self.hist);
        self.sym_hashes = st.sym_hashes;
        self.sym_hashes2 = st.sym_hashes2;
        self.path_sym_mask = st.path_sym_mask;
        if st.undo.was_stone() {
            self.path.pop();
            self.scan.pop();
            self.sig_src.pop();
            self.sig_prefix.truncate(self.sig_src.len());
        }
    }

    /// Independent second 64-bit hash of the canonical position (canonicalizing
    /// symmetry `sym`), used to verify proof entries on 128 bits.
    fn key2(&self, sym: u8) -> u64 {
        let b = self.pos.board();
        let t = &self.zob2[sym as usize];
        let mut h = match self.pos.to_move() {
            Color::Black => K2_STM_BLACK,
            Color::White => K2_STM_WHITE,
        };
        if self.pos.consecutive_passes() > 0 {
            h ^= K2_PASS;
        }
        for i in &b.stones(Color::Black) {
            h ^= t[i][0];
        }
        for i in &b.stones(Color::White) {
            h ^= t[i][1];
        }
        h
    }

    /// Map a ≤64-point bitboard through symmetry `s`.
    #[inline]
    fn xform(&self, v: u64, s: usize) -> u64 {
        if s == 0 {
            return v;
        }
        let map = &self.sym_map[s];
        let mut out = 0u64;
        let mut x = v;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            x &= x - 1;
            out |= 1u64 << map[i];
        }
        out
    }

    /// The entry's common-stone sets in the current frame (`sym` = current
    /// canonicalizing symmetry).
    fn common_of(&self, e: &PnEntry, sym: u8) -> (u64, u64) {
        if e.cb == 0 && e.cw == 0 {
            return (0, 0);
        }
        let inv = sym_inverse(sym as usize);
        (self.xform(e.cb, inv), self.xform(e.cw, inv))
    }

    /// May a proven entry `e` for the *current* position (just reached, so its
    /// board is the top of the path) be reused on the current path?
    /// Exact data only: no hash has to be collision-free (see module docs). A
    /// proof proved on this very path takes the same test.
    fn transfers(&mut self, e: &PnEntry, sym: u8) -> bool {
        if self.cfg.exact_only || e.many {
            self.stats.reject_target += 1;
            return false;
        }
        if e.terr != 0 {
            // The proof's static leaves certify the winner's mop-up only on paths
            // where no winner stone was ever captured inside that territory.
            let stm = self.pos.to_move();
            let winner = if e.status == PnStatus::Win { stm } else { stm.opponent() };
            let terr = self.xform(e.terr, sym_inverse(sym as usize));
            if self.top().cap[winner as usize] & terr != 0 {
                self.stats.reject_terr += 1;
                return false;
            }
        }
        let (cb, cw) = self.common_of(e, sym);
        let n = self.path.len() - 1;
        debug_assert_eq!(self.scan.len(), self.path.len(), "the path scan follows the path");
        // An ancestor can coincide with a proof board only if it holds every
        // stone common to all proof boards, has enough stones, and hits the
        // Bloom filter. The entry is not path-specific, so `sig` holds the
        // second Bloom word. Eight ancestors per step (see `PathScan`).
        if self.scan.any_match(n, cb, cw, e.min_stones, e.bloom, e.sig) {
            self.stats.reject_bloom += 1;
            return false;
        }
        self.stats.reuse_checked += 1;
        true
    }

    fn attrs_of(&self, e: &PnEntry, sym: u8) -> Attrs {
        let (cb, cw) = self.common_of(e, sym);
        Attrs {
            bloom: e.bloom,
            bloom2: if e.many { 0 } else { e.sig },
            target: if e.many { Target::Many(MANY_TABLE) } else { Target::None },
            min_stones: e.min_stones,
            cb,
            cw,
            terr: self.xform(e.terr, sym_inverse(sym as usize)),
        }
    }

    /// Static evaluation of the current position (canonical `key`): `None` if
    /// undecided, else `(winner, Some(territory))` when the pure-eye certificate is
    /// superko-safe on this path (see [`Self::static_leaf_terr`]) or
    /// `(winner, None)` when it is not. Only undecided verdicts are cached.
    fn static_eval(&mut self, key: u64, mbd: Option<bool>) -> Option<(Color, Option<u64>)> {
        if self.cfg.no_static {
            return None;
        }
        let komi2 = self.cfg.komi_times_two;
        // `mbd`: `may_be_decided` of this position, when the parent's `DecideMap` gave it.
        if !mbd.unwrap_or_else(|| sanko_core::may_be_decided(&self.pos, komi2))
            || self.sc.is_undecided(key)
        {
            return None;
        }
        let (w, life) = sanko_core::statically_decided_life(&self.pos, komi2);
        if w.is_none()
            && !life.black_alive.is_empty()
            && let Some(solver) = self.regions.as_mut()
            && let Some(terr) = solver.won(
                self.pos.board().stones(Color::Black).bits(),
                self.pos.board().stones(Color::White).bits(),
                life.black_alive.bits(),
                &mut self.stats,
            )
        {
            let n = NPOINTS as i32;
            if 4 * n > 2 * n + komi2 {
                self.stats.region_leaves += 1;
                return Some((Color::Black, self.safe_territory(Color::Black, terr)));
            }
        }
        let Some(w) = w else {
            // Also after a failed region attempt: `RegionSolver::won` depends only on
            // the board and the configuration (its memo holds path-free results),
            // so a later visit would fail again. A region win is not cached.
            self.sc.mark_undecided(key);
            return None;
        };
        Some((w, self.safe_territory(w, territory(&life, w))))
    }

    /// Pure-eye certificate check under positional superko. The static verdict
    /// says `w` wins by mopping up inside its unconditional territory: each of
    /// those moves adds a permanent `w` stone there, so it can repeat an earlier
    /// board only if some earlier board had a `w` stone inside the territory,
    /// i.e. one was captured there on this path. Returns the territory (the
    /// leaf's `terr` attribute) if the certificate is safe on this path.
    fn static_leaf_terr(&self, w: Color) -> Option<u64> {
        self.safe_territory(w, territory(&sanko_core::pure_eye_analysis(self.pos.board()), w))
    }

    /// `terr`, the territory of a static win for `w`, if the win is safe under
    /// superko on this path (see [`Self::static_leaf_terr`]).
    fn safe_territory(&self, w: Color, terr: u64) -> Option<u64> {
        (self.top().cap[w as usize] & terr == 0 && self.game_continues_for(w)).then_some(terr)
    }

    /// Whether a static (mop-up) win for `w` can be realized from here: not if
    /// `w` just passed and the opponent is to move. The opponent may pass too,
    /// ending the game on the *current* area count (with `w`'s territory still
    /// holding opponent stones). Found by the no-static oracle (3×3 selftest).
    fn game_continues_for(&self, w: Color) -> bool {
        !(self.pos.consecutive_passes() == 1 && self.pos.to_move() != w)
    }

    /// Classify the current position (a freshly generated child): terminal,
    /// static, TT proof, or unproven with stored/initial numbers.
    fn classify(&mut self, mv_code: u8, mbd: Option<bool>, chains: Option<(ChainStats, ChainStats)>) -> Child {
        self.stats.children += 1;
        let (canon, sym) = self.canon();
        let key = self.key_of(canon);
        // A leaf contributes its own board only when it is a loss for its side
        // to move reached by a stone move: then that board was produced by the
        // proof's *winner* (see `Attrs`).
        let produced = if self.pos.consecutive_passes() == 0 {
            self.board_attrs()
        } else {
            Attrs::empty::<NPOINTS>()
        };
        let stm = self.pos.to_move();
        // The learned prior's numbers are set at the end, only for a child that
        // keeps its initial numbers.
        let (phi0, delta0) = match self.cfg.initial {
            InitialNumbers::EyeSpace(e) if e.threshold > 0 => e.numbers(self.pos.board(), stm, self.cfg.komi_times_two),
            _ => (1, 1),
        };
        let mut c = Child {
            mv: mv_code,
            phi: phi0,
            delta: delta0,
            key,
            base_key: key,
            twin: false,
            attrs: Attrs::UNPROVEN,
            fresh: false,
        };
        let solved = |c: &mut Child, stm_wins: bool, attrs: Attrs| {
            debug_assert!(attrs != Attrs::UNPROVEN, "a solved node needs real proof attributes");
            if stm_wins {
                c.phi = 0;
                c.delta = INF;
            } else {
                c.phi = INF;
                c.delta = 0;
            }
            c.attrs = attrs;
        };
        if self.pos.is_terminal() {
            self.stats.terminal_leaves += 1;
            let w = winner_at_end(&self.pos, self.cfg.komi_times_two);
            solved(&mut c, w == stm, Attrs::empty::<NPOINTS>());
            return c;
        }
        if let Some((w, terr)) = self.static_eval(key, mbd) {
            if let Some(terr) = terr {
                self.stats.static_leaves += 1;
                let mut a = if w == stm { Attrs::empty::<NPOINTS>() } else { produced };
                a.terr = terr;
                solved(&mut c, w == stm, a);
                return c;
            }
            self.stats.static_rejects += 1;
        }
        if self.pos.consecutive_passes() == 1
            && winner_at_end(&self.pos, self.cfg.komi_times_two) == stm
        {
            // The opponent just passed: the side to move wins by passing back
            // (always legal, and it ends the game on this very board).
            self.stats.terminal_leaves += 1;
            solved(&mut c, true, Attrs::empty::<NPOINTS>());
            return c;
        }
        self.stats.tt_probes += 1;
        match self.tt.probe(key) {
            Some(e) if e.status != PnStatus::Unproven => {
                self.stats.tt_hits += 1;
                let k2 = self.key2(sym);
                if e.check != k2 {
                    self.stats.check_mismatch += 1;
                }
                if e.check == k2 && self.transfers(&e, sym) {
                    let a = self.attrs_of(&e, sym);
                    solved(&mut c, e.status == PnStatus::Win, a);
                    return c;
                }
                for alt in ALT_KEYS {
                    self.stats.tt_probes += 1;
                    if let Some(t) = self.tt.probe(key ^ alt)
                        && t.status != PnStatus::Unproven
                        && t.check == k2
                        && self.transfers(&t, sym)
                    {
                        self.stats.alt_hits += 1;
                        let a = self.attrs_of(&t, sym);
                        solved(&mut c, t.status == PnStatus::Win, a);
                        return c;
                    }
                }
                let (sig, sig2) = self.sig();
                let tkey = key ^ sig;
                c.key = tkey;
                c.twin = true;
                self.stats.tt_probes += 1;
                if let Some(t) = self.tt.probe(tkey) {
                    self.stats.tt_hits += 1;
                    if t.status == PnStatus::Unproven {
                        c.phi = t.phi;
                        c.delta = t.delta;
                        return c;
                    } else if t.check != k2 ^ sig2 {
                        self.stats.check_mismatch += 1;
                    } else if same_game(&t, sym, sig) {
                        self.stats.twin_hits += 1;
                        let a = self.attrs_of(&t, sym);
                        solved(&mut c, t.status == PnStatus::Win, a);
                    } else {
                        self.stats.twin_frame_rejects += 1;
                    }
                }
            }
            Some(e) => {
                self.stats.tt_hits += 1;
                c.phi = e.phi;
                c.delta = e.delta;
                if e.twinned {
                    self.stats.tt_probes += 1;
                    let (sig, sig2) = self.sig();
                    if let Some(t) = self.tt.probe(key ^ sig)
                        && t.status != PnStatus::Unproven
                        && t.check == self.key2(sym) ^ sig2
                    {
                        if same_game(&t, sym, sig) {
                            self.stats.twin_hits += 1;
                            let a = self.attrs_of(&t, sym);
                            solved(&mut c, t.status == PnStatus::Win, a);
                        } else {
                            self.stats.twin_frame_rejects += 1;
                        }
                    }
                }
                // Table numbers, not the prior.
                return c;
            }
            None => c.fresh = true,
        }
        if let InitialNumbers::Learned { weights, scale } = self.cfg.initial
            && c.phi != 0
            && c.delta != 0
        {
            (c.phi, c.delta) = self.learned_prior(&weights, scale, stm, chains);
        }
        c
    }

    /// Initial numbers from the learned prior: `1 + scale · (−ln p)` for the
    /// proof number, with `p` the model's probability that `stm` wins, and the
    /// same with `1 − p` for the disproof number. Always in `[1, 2^40]`, whatever
    /// the weights and scale (NaN casts to 0): an unsolved child must never get
    /// 0 or the solved value.
    ///
    /// The numbers depend only on the integer counts behind the features (the
    /// weights, scale and komi are fixed for a run), so they are memoized per
    /// worker by those counts: a hit skips the dot product, `exp` and both `ln`
    /// and returns exactly what the computation would.
    fn learned_prior(
        &mut self,
        weights: &[f32; PRIOR_FEATURES],
        scale: f32,
        stm: Color,
        chains: Option<(ChainStats, ChainStats)>,
    ) -> (u64, u64) {
        let k = self.prior_counts(chains);
        let (lo, hi, fits) = k.memo_key();
        let slot = ((lo ^ hi.rotate_left(29)).wrapping_mul(GOLDEN_GAMMA) >> (64 - PRIOR_MEMO_BITS)) as usize;
        let e = self.prior_memo[slot];
        if fits && e.0 == lo && e.1 == hi {
            return (e.2, e.3);
        }
        let features = k.features::<NPOINTS>(self.cfg.komi_times_two);
        let logit: f32 = weights.iter().zip(features.iter()).map(|(a, b)| a * b).sum();
        let p_black = 1.0 / (1.0 + (-logit).exp());
        let win = if stm == Color::Black { p_black } else { 1.0 - p_black }.clamp(1e-4, 1.0 - 1e-4);
        let number = |x: f32| (x.round() as u64).clamp(1, 1 << 40);
        let r = (number(scale.mul_add(-win.ln(), 1.0)), number(scale.mul_add(-(1.0 - win).ln(), 1.0)));
        if fits {
            self.prior_memo[slot] = (lo, hi, r.0, r.1);
        }
        r
    }

    /// The features of the current position for the learned prior (see
    /// [`PriorCounts::features`]).
    fn prior_features(&self) -> [f32; PRIOR_FEATURES] {
        self.prior_counts(None).features::<NPOINTS>(self.cfg.komi_times_two)
    }

    /// The counts behind the prior's features at the current position.
    /// `chains`: the chain statistics `(Black's, White's)` when the parent's
    /// [`MoveMap`] gave them.
    fn prior_counts(&self, chains: Option<(ChainStats, ChainStats)>) -> PriorCounts {
        let b = self.pos.board();
        let black = b.stones(Color::Black).bits();
        let white = b.stones(Color::White).bits();
        let empt = b.empties().bits();
        let (bs, ws) = chains
            .unwrap_or_else(|| (ChainStats::of::<COLS, NPOINTS>(black, empt), ChainStats::of::<COLS, NPOINTS>(white, empt)));
        let near_black = sanko_core::dilate_bits::<COLS, NPOINTS>(black);
        let space = (empt | white) & !near_black;
        let white_eyes = empt & !sanko_core::neighbors_bits::<COLS, NPOINTS>(empt | black);
        let black_eyes = empt & !sanko_core::neighbors_bits::<COLS, NPOINTS>(empt | white);
        PriorCounts {
            black_to_move: self.pos.to_move() == Color::Black,
            black_stones: black.count_ones(),
            white_stones: white.count_ones(),
            white_space: space.count_ones(),
            white_eyes: white_eyes.count_ones(),
            black_eyes: black_eyes.count_ones(),
            black: bs,
            white: ws,
        }
    }

    /// Generate and classify all children of the current node into `kids`.
    /// Returns `(winning child index if one is already proven to lose for the
    /// opponent, superko exclusion targets, whether a symmetry merge occurred)`.
    fn generate(&mut self, kids: &mut Vec<Child>) -> (Option<usize>, Target, bool) {
        kids.clear();
        let stm = self.pos.to_move();
        let empties = self.pos.board().empties();
        // Legality and captures of every stone move, from one analysis of the chains.
        let mm = {
            let b = self.pos.board();
            MoveMap::new::<COLS, NPOINTS>(b.stones(stm).bits(), b.stones(stm.opponent()).bits())
        };
        if self.cfg.prefetch {
            self.prefetch_children(stm, &mm);
        }
        // `may_be_decided` of every child at once (see `DecideMap`).
        let dm = (!self.cfg.no_static).then(|| DecideMap::new(&self.pos, self.cfg.komi_times_two));
        let mut excl = Target::None;
        let mut merged = false;
        let prune_eyes = self.cfg.prune_for == Some(stm);
        // The pruned side also never plays inside its own certified territory: the
        // position becomes a static leaf once every region is secure, so such
        // moves are never needed, except where the static rule refuses (a stone
        // of ours was captured there on this path), in which case they are kept.
        let own_terr = if prune_eyes && !self.cfg.no_static {
            // Only the side to move's analysis is needed.
            let t = sanko_core::pure_eye_analysis_of(self.pos.board(), stm).1.bits();
            if self.top().cap[stm as usize] & t == 0 { t } else { 0 }
        } else {
            0
        };
        // The pruned side's own single-point eyes, for every point at once.
        let prunable = if prune_eyes {
            let b = self.pos.board();
            own_terr | sanko_core::own_eye_bits::<ROWS, COLS, NPOINTS>(b.stones(stm).bits(), b.stones(stm.opponent()).bits())
        } else {
            0
        };
        let mask = self.path_sym_mask & !1;
        let learned = matches!(self.cfg.initial, InitialNumbers::Learned { .. });
        let mut tempo_kept = false;
        for k in 0..=NPOINTS {
            let mut is_tempo = false;
            // The move, `may_be_decided` of the child, its chain statistics
            // (Black's, White's) when the prior needs them, and the move played.
            let (mv, mbd, chains, played) = if k == NPOINTS {
                (Move::Pass, dm.map(|d| d.pass()), None, self.do_move(Move::Pass))
            } else {
                let idx = self.order[k];
                if !empties.get(idx) {
                    continue;
                }
                if mask != 0 && (1..self.nsym).any(|s| mask & (1 << s) != 0 && self.rank[self.sym_map[s][idx]] < k) {
                    merged = true;
                    self.stats.sym_merged += 1;
                    continue;
                }
                if (prunable >> idx) & 1 != 0 {
                    if self.cfg.keep_tempo && !tempo_kept {
                        tempo_kept = true;
                        is_tempo = true;
                    } else {
                        self.stats.terr_pruned += 1;
                        continue;
                    }
                }
                if (mm.legal >> idx) & 1 == 0 {
                    // Suicide: an illegal move does not use up the kept tempo move.
                    tempo_kept &= !is_tempo;
                    continue;
                }
                let caps = mm.captures(idx);
                let chains = if learned {
                    mm.child_stats::<COLS, NPOINTS>(idx).map(|(own, opp)| if stm == Color::Black { (own, opp) } else { (opp, own) })
                } else {
                    None
                };
                let p = Point::<ROWS, COLS>::from_index_unchecked(idx);
                (Move::Stone(p), dm.map(|d| d.stone::<COLS, NPOINTS>(idx, caps)), chains, self.do_move_known(p, caps))
            };
            let st = match played {
                Ok(st) => st,
                Err(e) => {
                    // An illegal move does not use up the kept tempo move.
                    tempo_kept &= !is_tempo;
                    if e == PlayError::PositionalSuperko {
                        self.stats.psk_exclusions += 1;
                        if let Move::Stone(p) = mv
                            && let Some(h) = self.pos.board_hash_after(p)
                        {
                            excl = excl.union(Target::One(h));
                        }
                    }
                    continue;
                }
            };
            let c = self.classify(mv.encode() as u8, mbd, chains);
            self.undo(&st);
            kids.push(c);
            if c.delta == 0 && !self.list_all {
                return (Some(kids.len() - 1), excl, merged);
            }
        }
        (None, excl, merged)
    }

    /// Every child of the current node as the search generates it (moves
    /// merged under the symmetries of the whole game so far, the pruned side's
    /// skipped moves left out), with its numbers `(move code, phi, delta)` seen
    /// from the position after the move: delta 0 marks a winning move, phi 0 a
    /// refuted one. A stored proof counts only where it transfers to this path.
    fn children_numbers(&mut self) -> Vec<(usize, u64, u64)> {
        self.list_all = true;
        let mut kids = Vec::new();
        self.generate(&mut kids);
        self.list_all = false;
        kids.iter().map(|k| (usize::from(k.mv), k.phi, k.delta)).collect()
    }

    /// Load the TT bucket and static-cache slot of every stone child (computed
    /// without playing the move) so the later probes hit warm lines. The
    /// independent loads overlap instead of missing one after another.
    fn prefetch_children(&self, stm: Color, mm: &MoveMap) {
        let opp = stm.opponent();
        let child_stm = match opp {
            Color::Black => STM_BLACK,
            Color::White => STM_WHITE,
        };
        let mut cand = mm.legal;
        while cand != 0 {
            let idx = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let mut h = self.sym_hashes.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes(idx, stm));
            let mut caps = mm.captures(idx);
            while caps != 0 {
                h = h.xor(Board::<ROWS, COLS, LANES, NPOINTS>::sym_lanes(caps.trailing_zeros() as usize, opp));
                caps &= caps - 1;
            }
            let key = h.min_first(self.lane_mask()).0 ^ child_stm;
            self.tt.touch(key);
            self.sc.touch(key);
        }
    }

    /// The current board as a one-board attribute set.
    fn board_attrs(&self) -> Attrs {
        let top = self.top();
        let (bloom, bloom2) = self.scan.top_bloom();
        Attrs {
            bloom,
            bloom2,
            target: Target::None,
            min_stones: top.stones,
            cb: top.black,
            cw: top.white,
            terr: 0,
        }
    }

    /// Attributes of a node won through a child with attributes `a`: the move
    /// into this node was the loser's, so only the internal-exclusion
    /// bookkeeping changes.
    const fn win_attrs(&self, a: Attrs) -> Attrs {
        Attrs {
            target: a.target.without(self.sym_hashes.0[0]),
            ..a
        }
    }

    /// Attributes of a lost node: the union of its children's (`kids`), its own
    /// superko exclusion targets `excl`, a symmetry-merge dependency if sibling
    /// moves were `merged`, and its own board, which the winner's move into it
    /// produced (unless that was a pass).
    fn loss_attrs(&self, kids: &[Child], excl: Target, merged: bool) -> Attrs {
        let mut a = kids.iter().fold(Attrs { target: excl, ..Attrs::empty::<NPOINTS>() }, |a, c| a.join(c.attrs));
        if merged {
            a.target = Target::Many(MANY_MERGE | a.target.many_causes());
        }
        let a = if self.pos.consecutive_passes() == 0 { a.join(self.board_attrs()) } else { a };
        Attrs {
            target: a.target.without(self.sym_hashes.0[0]),
            ..a
        }
    }

    fn store_proof(&mut self, c: &Child, win: bool, attrs: Attrs, pv_code: u8, work: u64) {
        debug_assert!(attrs != Attrs::UNPROVEN, "a proof needs real attributes");
        let (_, sym) = self.canon();
        // PV in the canonical frame: apply this node's canonicalizing symmetry.
        let pv = if win && (pv_code as usize) < NPOINTS {
            self.sym_map[sym as usize][pv_code as usize] as u8
        } else {
            pv_code
        };
        let mut e = PnEntry::unproven(c.key, 0, 0, work);
        e.status = if win { PnStatus::Win } else { PnStatus::Loss };
        e.phi = if win { 0 } else { TT_INF };
        e.delta = if win { TT_INF } else { 0 };
        e.bloom = attrs.bloom;
        e.sig = self.sig().0;
        e.sym = sym;
        e.pv = pv;
        e.min_stones = attrs.min_stones;
        e.cb = self.xform(attrs.cb, sym as usize);
        e.cw = self.xform(attrs.cw, sym as usize);
        e.terr = self.xform(attrs.terr, sym as usize);
        e.check = self.key2(sym);
        e.black_to_move = self.pos.to_move() == Color::Black;
        self.stats.proofs_stored += 1;
        if crate::prior::dump_samples(c.base_key) {
            let black_wins = win == (self.pos.to_move() == Color::Black);
            crate::prior::dump_proof(&self.prior_features(), black_wins, work);
        }
        // The table stores neither exclusion targets nor (narrow layout)
        // territory beyond 32 points: such proofs are path-specific (exact-path
        // reuse only), as are proofs depending on several targets or a
        // symmetry merge.
        if matches!(attrs.target, Target::One(_)) {
            self.stats.proofs_with_target += 1;
        }
        let causes = attrs.target.many_causes();
        for (i, bit) in [MANY_OVERFLOW, MANY_MERGE, MANY_TABLE].into_iter().enumerate() {
            if causes & bit != 0 {
                self.stats.path_specific[i] += 1;
            }
        }
        // The exact-only oracle keeps every proof under its twin key (it reuses
        // proofs only on the identical game, which only the twin key identifies).
        if matches!(attrs.target, Target::One(_) | Target::Many(_))
            || (!self.tt.wide() && e.terr >> 32 != 0)
            || self.cfg.exact_only
        {
            let (sig, sig2) = self.sig();
            e.key = c.base_key ^ sig;
            e.check ^= sig2;
            e.many = true;
            self.tt.store(&e);
            if !c.twin {
                self.tt.mark_twinned(c.base_key);
            }
            self.stats.twin_stores += 1;
        } else {
            // A transferable proof always takes the full transfer test, so it
            // needs no path signature: `sig` holds the second Bloom word.
            e.sig = attrs.bloom2;
            if c.twin {
                // A target-free proof of a child searched under its twin key (the
                // base slot holds another path's proof): an alternate base proof.
                self.stats.alt_twin_child += 1;
                self.store_alternate(&mut e, c.base_key);
            } else if !self.tt.store_base_proof(&e) {
                // Another path's proof already holds the base slot.
                self.stats.alt_base_taken += 1;
                self.store_alternate(&mut e, c.base_key);
            }
        }
    }

    /// Store a target-free proof under an alternate base key (see `ALT_KEYS`),
    /// chosen by the path signature so that different paths spread over them.
    /// A later proof from another path may replace it, which costs only time.
    fn store_alternate(&mut self, e: &mut PnEntry, base_key: u64) {
        // The slot is chosen by the path signature (`e.sig` holds the second Bloom word).
        e.key = base_key ^ ALT_KEYS[(self.sig().0 >> 7) as usize % ALT_KEYS.len()];
        e.many = false;
        self.tt.store(e);
        self.stats.alt_stores += 1;
    }

    /// The df-pn MID procedure for the current position (whose TT identity is
    /// `me`). Returns the node's `(phi, delta, attrs)`. With several workers the
    /// node is marked busy for the duration (virtual loss for the others).
    fn mid(&mut self, me: Child, th_phi: u64, th_delta: u64, depth: usize) -> (u64, u64, Attrs) {
        if !self.par {
            return self.mid_inner(me, th_phi, th_delta, depth);
        }
        let slot = self.sh.slot(me.key);
        slot.fetch_add(1, Ordering::Relaxed);
        let r = self.mid_inner(me, th_phi, th_delta, depth);
        slot.fetch_sub(1, Ordering::Relaxed);
        r
    }

    fn mid_inner(&mut self, me: Child, th_phi: u64, th_delta: u64, depth: usize) -> (u64, u64, Attrs) {
        self.stats.nodes += 1;
        if me.fresh {
            self.stats.fresh += 1;
        }
        let work_start = self.stats.nodes;
        self.pending_nodes += 1;
        if self.pending_nodes >= NODE_BATCH {
            let total = self.sh.nodes.fetch_add(self.pending_nodes, Ordering::Relaxed) + self.pending_nodes;
            self.pending_nodes = 0;
            if self.sh.pause.load(Ordering::Relaxed) {
                self.sh.park();
            }
            if self.cfg.node_limit != 0 && total >= self.cfg.node_limit {
                self.sh.stop.store(true, Ordering::Relaxed);
            }
            if self.sh.stop.load(Ordering::Relaxed) {
                self.aborted = true;
            }
            if self.tid == 0 && total >= self.next_report {
                self.report(depth, total);
            }
        }
        if self.par && !self.aborted && self.sh.stop.load(Ordering::Relaxed) {
            self.aborted = true;
        }
        if self.aborted || self.hist.len() >= MAX_PLY {
            // Give up on this subtree for now: report "threshold reached". At
            // MAX_PLY the search is not marked aborted, so a line deeper than
            // that can never be proven and the root would keep searching (no
            // wrong result, but no result either). Searches stay far below it:
            // the deepest seen was 200 plies (1×15), about 80 on wider boards.
            return (th_phi.max(1), th_delta.max(1), Attrs::UNPROVEN);
        }
        if self.bufs.len() <= depth {
            self.bufs.push(Vec::with_capacity(NPOINTS + 1));
        }
        let mut kids = std::mem::take(&mut self.bufs[depth]);
        let (win_now, excl, merged) = self.generate(&mut kids);

        let result = if let Some(i) = win_now {
            let attrs = self.win_attrs(kids[i].attrs);
            self.store_proof(&me, true, attrs, kids[i].mv, 1);
            (0, INF, attrs)
        } else {
            // Simulation: the last child proven a win for the opponent (its
            // stored proof is the source), and the children already tried.
            let mut sim_last = usize::MAX;
            let mut sim_tried = 0u64;
            // `sim_tried` has a bit per child (at most NPOINTS + 1 <= 50).
            let sim_on = self.cfg.simulate > 0 && kids.len() <= 64;
            // Free workers for the virtual loss at the conjectured winner's nodes.
            let vl_free = if self.cfg.prune_for == Some(self.pos.to_move()) { self.cfg.vl_free_workers() } else { 0 };
            loop {
                if self.par {
                    // See the other workers' progress on unsolved siblings. Only
                    // their unproven entries are read (a stored proof is not used
                    // here), and their buckets and the busy counters the selection
                    // below reads are prefetched first, so the misses overlap.
                    let vl = self.cfg.virtual_loss;
                    for c in &kids {
                        if c.phi != 0 && c.delta != 0 {
                            self.tt.touch_unproven(c.key);
                            if vl {
                                crate::pntt::prefetch(self.sh.slot(c.key));
                            }
                        }
                    }
                    for c in &mut kids {
                        if c.phi != 0
                            && c.delta != 0
                            && let Some((p, d)) = self.tt.probe_numbers(c.key)
                        {
                            // Only ever raise: TT numbers are rounded down
                            // (15-bit floats), and lowering a value a child
                            // just returned above its threshold would make
                            // the loop re-select it forever.
                            c.phi = c.phi.max(p);
                            c.delta = c.delta.max(d);
                        }
                    }
                }
                // phi = min delta(c), and delta = Σ phi(c). Selection uses delta
                // inflated by the number of other workers inside the child
                // (beyond the free ones at the conjectured winner's nodes).
                let mut phi = INF;
                let mut best = usize::MAX;
                let mut best_eff = u64::MAX;
                let mut delta2_eff = u64::MAX;
                let mut sum: u64 = 0;
                for (i, c) in kids.iter().enumerate() {
                    phi = phi.min(c.delta);
                    let eff = if self.par && self.cfg.virtual_loss && c.delta != 0 {
                        let b = u64::from(self.sh.slot(c.key).load(Ordering::Relaxed)).saturating_sub(vl_free);
                        if b == 0 {
                            c.delta
                        } else {
                            c.delta.saturating_add(c.delta.saturating_mul(b))
                        }
                    } else {
                        c.delta
                    };
                    // An unproven child must stay selectable however saturated
                    // its virtual-loss inflation (else `best` could stay unset).
                    let eff = if c.delta < INF { eff.min(INF - 1) } else { eff };
                    if eff < best_eff {
                        delta2_eff = best_eff;
                        best_eff = eff;
                        best = i;
                    } else if eff < delta2_eff {
                        delta2_eff = eff;
                    }
                    sum = sum.saturating_add(c.phi);
                }
                if phi == 0 {
                    // Won through the first proven-losing child (the selection
                    // above may have picked another).
                    let i = kids.iter().position(|c| c.delta == 0).expect("phi == 0");
                    let attrs = self.win_attrs(kids[i].attrs);
                    let work = self.stats.nodes - work_start + 1;
                    self.store_proof(&me, true, attrs, kids[i].mv, work);
                    break (0, INF, attrs);
                }
                if sum == 0 {
                    // Every child is a win for the opponent: a loss.
                    let attrs = self.loss_attrs(&kids, excl, merged);
                    let work = self.stats.nodes - work_start + 1;
                    self.store_proof(&me, false, attrs, NPOINTS as u8, work);
                    break (INF, 0, attrs);
                }
                let delta = sum.min(MAX_UNSOLVED);
                if depth < 4 {
                    self.path_pd[depth] = (kids[best].mv, phi, delta);
                }
                if depth == 0 {
                    self.root_pd = (phi, delta);
                    if self.cfg.progress && self.tid == 0 {
                        self.root_kids = kids.iter().map(|k| (k.mv, k.phi, k.delta, k.key)).collect();
                        self.root_sym_mask = self.path_sym_mask;
                    }
                }
                if phi >= th_phi || delta >= th_delta || self.aborted {
                    let work = self.stats.nodes - work_start + 1;
                    // The store keeps an existing slot's twinned flag, so this
                    // never clears a flag set by a path-specific proof.
                    let e = PnEntry::unproven(me.key, to_tt(phi), to_tt(delta), work);
                    self.tt.store(&e);
                    break (phi, delta, Attrs::UNPROVEN);
                }
                // Child thresholds (standard df-pn with the 1+ε trick).
                let eps = self.cfg.eps;
                let thresholds = |c: &Child, delta2: u64| -> (u64, u64) {
                    let others = sum.saturating_sub(c.phi);
                    // Normally `others + c.phi = delta < th_delta`, so the child
                    // gets room above its phi. When the sum has saturated (DAG
                    // double counting makes proof numbers count paths, which can
                    // exceed 2^62), that room vanishes and the child would return
                    // at once, forever: then drive progress by the delta threshold
                    // alone.
                    let c_th_phi = if others.saturating_add(c.phi) >= th_delta {
                        INF - 1
                    } else {
                        th_delta - others
                    };
                    let d2p1 = delta2.saturating_add(1);
                    let d2eps = if eps > 0.0 && delta2 < MAX_UNSOLVED {
                        ((delta2 as f64 * (1.0 + eps)).ceil() as u64).min(INF - 1)
                    } else {
                        d2p1
                    };
                    (c_th_phi, th_phi.min(d2p1.max(d2eps)))
                };
                let mut c = kids[best];
                let (mut c_th_phi, mut c_th_delta) = thresholds(&c, delta2_eff);
                if c_th_delta <= c.delta || c_th_phi <= c.phi {
                    // The virtual-loss pick cannot make progress within the
                    // parent's thresholds: fall back to the true most-proving child.
                    // Only reachable with virtual loss (parallel runs). In a serial
                    // run the pick is already the most-proving child, whose
                    // thresholds always exceed its numbers.
                    let (mut d1, mut d2) = (u64::MAX, u64::MAX);
                    for (i, k) in kids.iter().enumerate() {
                        if k.delta < d1 {
                            d2 = d1;
                            d1 = k.delta;
                            best = i;
                        } else if k.delta < d2 {
                            d2 = k.delta;
                        }
                    }
                    c = kids[best];
                    (c_th_phi, c_th_delta) = thresholds(&c, d2);
                }
                if sim_on && sim_last != usize::MAX && !self.aborted && sim_tried & (1u64 << best) == 0 {
                    sim_tried |= 1u64 << best;
                    if let Some(a) = self.simulate(kids[sim_last].mv, &c) {
                        let k = &mut kids[best];
                        k.phi = 0;
                        k.delta = INF;
                        k.attrs = a;
                        continue;
                    }
                }
                let mv = Move::<ROWS, COLS>::decode(c.mv as usize).expect("valid move code");
                let st = self.do_move(mv).expect("child move was legal at generation");
                let (cphi, cdelta, cattrs) = self.mid(c, c_th_phi, c_th_delta, depth + 1);
                self.undo(&st);
                let k = &mut kids[best];
                k.phi = cphi;
                k.delta = cdelta;
                k.attrs = cattrs;
                if cphi == 0 {
                    // A new source: try every unsolved sibling not tried yet.
                    sim_last = best;
                    if sim_on && !self.aborted {
                        let src = kids[best].mv;
                        for (j, k) in kids.iter_mut().enumerate() {
                            if k.phi != 0 && k.delta != 0 && sim_tried & (1u64 << j) == 0 {
                                sim_tried |= 1u64 << j;
                                if let Some(a) = self.simulate(src, k) {
                                    k.phi = 0;
                                    k.delta = INF;
                                    k.attrs = a;
                                }
                            }
                        }
                    }
                }
            }
        };
        self.bufs[depth] = kids;
        result
    }
}

/// The territory of `w` in a pure-eye analysis.
const fn territory<const LANES: usize>(life: &sanko_core::PureEyeAnalysis<LANES>, w: Color) -> u64 {
    match w {
        Color::Black => life.black_territory.bits(),
        Color::White => life.white_territory.bits(),
    }
}
