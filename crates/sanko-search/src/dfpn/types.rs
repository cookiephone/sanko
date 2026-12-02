//! The solver's configuration, statistics and results.

use sanko_core::Color;

use crate::pntt::TableFill;
use crate::prior::InitialNumbers;

/// Configuration for [`super::solve_dfpn`].
#[derive(Copy, Clone, Debug)]
pub struct DfpnConfig {
    /// Doubled komi (e.g. 3 for 1.5). A draw (integer komi) counts as a White win.
    pub komi_times_two: i32,
    /// Where the initial proof and disproof numbers of new nodes come from.
    pub initial: InitialNumbers,
    /// log₂ of the number of unproven-entry TT buckets (8 × 8 B each).
    pub tt_log_buckets: u32,
    /// Number of proof-table buckets (4 entries of 48 B, or 64 B on boards
    /// above 32 points), any value from 1 to 2^34.
    pub proof_buckets: u64,
    /// log₂ of the static-safety cache slots (0 = off).
    pub static_cache_log_slots: u32,
    /// 1+ε trick: the selected child's delta threshold is
    /// `max(δ₂+1, ⌈δ₂·(1+ε)⌉)`. `0.0` = plain df-pn.
    pub eps: f64,
    /// Stop after this many node expansions (0 = unlimited) → unknown result.
    pub node_limit: u64,
    /// Conjectured winner whose own eye-filling moves, and moves inside its own
    /// certified territory, are pruned (sound only for proofs that this side wins).
    pub prune_for: Option<Color>,
    /// Print periodic progress lines to stderr.
    pub progress: bool,
    /// Worker threads sharing the transposition table (1 = serial).
    pub threads: usize,
    /// Reuse a stored proof only on the identical superko game (same position,
    /// same set of path boards), which is GHI-safe by construction. A differential
    /// oracle for the transfer filters (much slower).
    pub exact_only: bool,
    /// The closed-region local solver for Black (see `RegionSolver::won`), or
    /// `None` for none.
    pub regions: Option<RegionConfig>,
    /// Disable all static knowledge (pure-eye leaves, territory pruning, region
    /// solver): leaves are game ends, plus the pass-back shortcut (the side to
    /// move after an opponent's pass ends the game by passing). An oracle for
    /// the static rules (for testing, very slow).
    pub no_static: bool,
    /// With `prune_for`: keep the first pruned own-eye / own-territory move of
    /// each node (a board-changing tempo move, which under PSK is not
    /// equivalent to a pass). Still sound for the pruned side's proofs.
    pub keep_tempo: bool,
    /// Kawano's simulation, with this node budget per attempt (0 = off). Once a
    /// child is proven a win for the opponent, its siblings are tried the same
    /// way: the opponent's stored winning moves of that proof are replayed
    /// against every reply (see `simulate`). Each sibling is tried at most once
    /// per visit of the node: when a sibling is proven, or when it is selected
    /// for search while untried, from the latest proven sibling.
    pub simulate: u64,
    /// Prefetch the TT and static-cache lines of all stone children before
    /// classifying them, so their cache misses overlap (speed only).
    pub prefetch: bool,
    /// Virtual loss: a child with `b` other workers inside is selected by
    /// `delta · (1 + b)`. Off only for the ablation (selection by `delta`).
    pub virtual_loss: bool,
    /// At the nodes of the `prune_for` side, the conjectured winner, who needs
    /// only one winning child: this many other workers inside a child do not
    /// count for its virtual loss, so the workers stay together on the most
    /// proving child instead of spreading over alternatives the proof may not
    /// need. `None`: an eighth of the threads (see
    /// [`DfpnConfig::vl_free_workers`]).
    pub vl_free: Option<u64>,
    /// With `progress`: called with a snapshot instead of printing progress
    /// lines, and more often: every 2^18 expansions (at most 4 times a second)
    /// instead of every 2^23 (the first line after 2^22). Reporting only, the
    /// search is unaffected.
    pub on_progress: Option<fn(&Progress)>,
    /// Called with each message line of a solve (progress lines, checkpoint
    /// notes) instead of printing it to stderr, so that a live display can
    /// place it.
    pub on_message: Option<fn(&str)>,
}

/// Limits of the closed-region solver (any limits are sound).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RegionConfig {
    /// Largest region (points) it analyses.
    pub max: u32,
    /// In regions of at most this many points, Black may also play interior
    /// (non-anchored) points in the local game. Any White capture of a Black
    /// stone counts as a local loss, and a region is won only once all its
    /// Black stones are connected to the walls (see
    /// `local_black_wins_interior`). 0 = off.
    pub interior: u32,
}

impl Default for RegionConfig {
    fn default() -> Self {
        Self { max: 14, interior: 0 }
    }
}

/// A progress snapshot of a running solve (see [`DfpnConfig::on_progress`]).
#[derive(Clone, Debug)]
pub struct Progress {
    /// Seconds since the search started.
    pub elapsed: f64,
    /// Node expansions so far, all threads.
    pub nodes: u64,
    /// The root's proof and disproof numbers (side to move's view).
    pub root_phi: u64,
    pub root_delta: u64,
    /// Deepest ply reached by the reporting thread.
    pub max_ply: u64,
    /// The root's moves as `(move code, phi, delta)`, each seen from the
    /// position after the move: delta 0 marks a winning move, phi 0 a refuted
    /// one. A move code is a point index (row-major, row 0 at the top) or the
    /// number of points for a pass. Empty until the root was expanded once.
    pub root_moves: Vec<(usize, u64, u64)>,
    /// Point maps of the symmetries that fix every board of the game so far.
    /// A root move that a listed map sends onto a listed move was merged with
    /// it and has the same value.
    pub root_symmetries: Vec<Vec<usize>>,
    /// Sampled occupancy of the transposition table.
    pub table_fill: TableFill,
    /// Sampled fraction of the static-cache slots in use.
    pub static_fill: f64,
}

impl Default for DfpnConfig {
    fn default() -> Self {
        Self {
            komi_times_two: 3,
            initial: InitialNumbers::Flat,
            tt_log_buckets: 20,
            proof_buckets: 1 << 18,
            static_cache_log_slots: 22,
            eps: 0.15,
            node_limit: 0,
            prune_for: None,
            progress: false,
            threads: 1,
            exact_only: false,
            regions: None,
            virtual_loss: true,
            vl_free: None,
            prefetch: true,
            keep_tempo: false,
            simulate: 100,
            no_static: false,
            on_progress: None,
            on_message: None,
        }
    }
}

impl DfpnConfig {
    /// The workers inside a child of a `prune_for` node that do not count for
    /// its virtual loss: `vl_free`, or an eighth of the threads.
    #[must_use]
    pub const fn vl_free_workers(&self) -> u64 {
        match self.vl_free {
            Some(k) => k,
            None => self.threads as u64 / 8,
        }
    }

    /// The exact-only oracle of this configuration for differential tests: it
    /// reuses a proof only on the identical superko game, and runs serially
    /// without the closed-region solver, pruning or simulation. The other
    /// static rules stay as configured (`no_static` turns them off too).
    #[must_use]
    pub const fn oracle(self) -> Self {
        Self { exact_only: true, threads: 1, regions: None, prune_for: None, simulate: 0, ..self }
    }

    /// Hand a message line to `on_message`, or print it to stderr.
    pub(crate) fn message(&self, line: std::fmt::Arguments<'_>) {
        match self.on_message {
            Some(f) => f(&line.to_string()),
            None => eprintln!("{line}"),
        }
    }
}

/// Declares [`DfpnStats`] with its counters listed once: each is a `u64`
/// added up over the workers by `merge`.
macro_rules! dfpn_stats {
    ($($(#[$doc:meta])* $name:ident,)*) => {
        /// Search statistics.
        #[derive(Copy, Clone, Debug, Default)]
        pub struct DfpnStats {
            $($(#[$doc])* pub $name: u64,)*
            /// Deepest ply reached.
            pub max_ply: u64,
            /// Proofs stored under a twin key (path-specific), by cause: [two
            /// different targets, symmetry merge, inherited from a
            /// path-specific entry] (these can overlap).
            pub path_specific: [u64; 3],
        }

        impl DfpnStats {
            /// Add up the statistics of another worker.
            pub(super) fn merge(&mut self, o: &Self) {
                $(self.$name += o.$name;)*
                self.max_ply = self.max_ply.max(o.max_ply);
                for (a, b) in self.path_specific.iter_mut().zip(o.path_specific) {
                    *a += b;
                }
            }
        }
    };
}

dfpn_stats! {
    /// `mid` invocations (node expansions, counting revisits).
    nodes,
    /// Children generated and classified.
    children,
    terminal_leaves,
    static_leaves,
    tt_probes,
    tt_hits,
    /// Proven base or alternate entries that passed the transfer test.
    reuse_checked,
    /// Proven base entries rejected as path-specific (`many`) or by `--exact-only`.
    reject_target,
    /// Proven base entries rejected by the Bloom ancestor check.
    reject_bloom,
    /// Proven twin entries reused.
    twin_hits,
    /// Proofs stored under a twin key.
    twin_stores,
    /// Twin entries rejected because they belong to a mirror image of the
    /// current board with the same set of earlier boards (another game).
    twin_frame_rejects,
    /// Superko-illegal moves encountered during generation.
    psk_exclusions,
    /// Sibling moves merged by path symmetry.
    sym_merged,
    proofs_stored,
    /// Proofs stored with exactly one superko exclusion target.
    proofs_with_target,
    /// Static verdicts not used as leaves (superko-unsafe on this path).
    static_rejects,
    /// Proof transfers rejected by the static-territory condition.
    reject_terr,
    /// Pruned-side moves skipped (own eye fills and moves inside its own territory).
    terr_pruned,
    /// Proof entries whose 64-bit key matched but second hash did not: twin-key
    /// collisions or slots mixed by concurrent writes, which this count cannot
    /// tell apart (base and alternate keys cannot collide, see `PnEntry::check`).
    /// In a parallel run it is an upper bound on true collisions.
    check_mismatch,
    /// Expansions of nodes that had no TT entry (first visits, modulo eviction).
    fresh,
    /// Static Black wins certified by the closed-region solver.
    region_leaves,
    /// Closed-region failures: a region too big.
    region_too_big,
    /// Closed-region failures: a chain without two pure eyes.
    region_no_eyes,
    /// Closed-region failures: a local game lost.
    region_lost,
    /// Target-free proofs stored under an alternate key (reusable by any
    /// path) because the node was searched under its twin key.
    alt_twin_child,
    /// Target-free proofs stored under an alternate key because another
    /// path's proof held the base slot.
    alt_base_taken,
    /// Proofs stored under an alternate base key.
    alt_stores,
    /// Alternate entries reused.
    alt_hits,
    /// Simulation attempts.
    sim_attempts,
    /// Successful simulations.
    sim_successes,
    /// Nodes spent in simulations.
    sim_nodes,
}

/// Outcome of [`super::solve_dfpn`].
#[derive(Clone, Debug)]
pub struct DfpnResult {
    /// Proven winner from the root, or `None` (node limit hit, or a disproof of
    /// the pruned side that cannot be trusted).
    pub winner: Option<Color>,
    pub stats: DfpnStats,
    /// When the side to move at the root wins: the stored winning move's code
    /// (point index, or `NPOINTS` for pass), if its proof is still in the table.
    pub root_move: Option<usize>,
    /// A principal variation of the proof (move codes from the root): the
    /// winner's stored moves and the loser's most resistant replies.
    pub pv: Vec<usize>,
}

impl DfpnResult {
    /// A result without a root move or principal variation (yet).
    pub(super) const fn new(winner: Option<Color>, stats: &DfpnStats) -> Self {
        Self { winner, stats: *stats, root_move: None, pv: Vec::new() }
    }
}

/// Outcome of [`super::solve_dfpn_resumable`].
#[derive(Clone, Debug)]
pub struct ResumableResult {
    /// This segment's result. Its statistics cover this segment only.
    pub result: DfpnResult,
    /// The search stopped at `stop_after` before the root was decided.
    pub stopped: bool,
    /// The segment's number: 1 for a fresh run, else one more than the
    /// resumed checkpoint's.
    pub segment: u64,
    /// Expansions and seconds of the earlier segments (0 for a fresh run).
    pub earlier_nodes: u64,
    pub earlier_seconds: f64,
    /// Snapshots written by this segment.
    pub snapshots: u64,
    /// The error of the last snapshot, if it failed.
    pub snapshot_error: Option<String>,
    /// The checkpoint of an earlier position of the game that seeded this run.
    pub seeded_from: Option<std::path::PathBuf>,
    /// The root's children with their final numbers (see `root_children`),
    /// empty at a terminal root.
    pub root_moves: Vec<(usize, u64, u64)>,
    /// Seeded at another komi: the proofs kept and cleared (see
    /// [`crate::checkpoint`]).
    pub komi_seed: Option<(u64, u64)>,
}
