//! Running a solve: worker threads on shared tables, the root verdict,
//! reading the result back from the table, and checkpointed runs.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sanko_core::{Color, Move};

use super::{
    Attrs, Child, DfpnConfig, DfpnResult, DfpnStats, INF, ResumableResult, STACK_BYTES, Searcher, winner_at_end,
};
use crate::checkpoint::{self, CheckpointError, CheckpointHeader, CheckpointOptions};
use crate::pntt::{Layout, PnTable};
use crate::static_cache::StaticCache;

/// log2 of the busy counters of the virtual loss (several workers only).
const BUSY_LOG: u32 = 20;
/// The busy counter of a key is taken from the key's bits from this one up.
/// Any choice is sound: keys that share a counter only see each other's
/// virtual loss.
const BUSY_SHIFT: u32 = 17;

/// Root iterations without any change of the root's numbers before a worker
/// gives up (a livelock guard; never seen to trigger).
const STUCK_LIMIT: u32 = 1000;

/// Longest principal variation reported.
const PV_MAX_PLIES: usize = 300;

/// Checkpoint gate state (see `Shared::park`).
#[derive(Debug, Default)]
struct Gate {
    /// A snapshot is being taken.
    paused: bool,
    /// Workers waiting in `Shared::park`.
    parked: usize,
    /// Workers that have not returned yet.
    active: usize,
}

/// State shared by all worker threads besides the TT and static cache.
#[derive(Debug)]
pub(super) struct Shared {
    /// Per-key count of workers currently inside a node (virtual-loss table).
    busy: Vec<AtomicU16>,
    busy_mask: u64,
    /// Set once the root is solved (or the node limit is hit): all unwind.
    pub(super) stop: AtomicBool,
    /// Node expansions across all workers (updated in batches).
    pub(super) nodes: AtomicU64,
    /// The first root verdict found: the winner.
    result: Mutex<Option<Color>>,
    /// Set while a checkpoint is taken: workers park at their next batch check
    /// (a fast copy of `gate.paused`, see `Shared::park`).
    pub(super) pause: AtomicBool,
    gate: Mutex<Gate>,
    gate_cv: Condvar,
}

impl Shared {
    pub(super) fn new(threads: usize) -> Self {
        let log = if threads > 1 { BUSY_LOG } else { 0 };
        let n = 1usize << log;
        Self {
            busy: (0..n).map(|_| AtomicU16::new(0)).collect(),
            busy_mask: (n as u64) - 1,
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            result: Mutex::new(None),
            pause: AtomicBool::new(false),
            gate: Mutex::new(Gate::default()),
            gate_cv: Condvar::new(),
        }
    }

    /// Wait while a checkpoint is taken (workers call this at their batch check
    /// once `pause` is set). The worker keeps its stack and continues after.
    pub(super) fn park(&self) {
        let mut g = self.gate.lock().expect("gate lock");
        g.parked += 1;
        self.gate_cv.notify_all();
        while g.paused {
            g = self.gate_cv.wait(g).expect("gate lock");
        }
        g.parked -= 1;
    }

    /// A worker has returned (see `Leaving`).
    fn leave(&self) {
        self.gate.lock().expect("gate lock").active -= 1;
        self.gate_cv.notify_all();
    }

    /// Ask every worker to park and wait until all running workers have, so
    /// that the table stays unchanged. Returns whether any worker still runs.
    fn pause_all(&self) -> bool {
        let mut g = self.gate.lock().expect("gate lock");
        g.paused = true;
        self.pause.store(true, Ordering::Relaxed);
        while g.parked < g.active {
            g = self.gate_cv.wait(g).expect("gate lock");
        }
        g.active > 0
    }

    /// Let the parked workers continue.
    fn resume_all(&self) {
        let mut g = self.gate.lock().expect("gate lock");
        g.paused = false;
        self.pause.store(false, Ordering::Relaxed);
        drop(g);
        self.gate_cv.notify_all();
    }

    /// Wait until every worker has returned, at most `timeout`. Returns
    /// whether all have.
    fn wait_done(&self, timeout: Duration) -> bool {
        let g = self.gate.lock().expect("gate lock");
        self.gate_cv.wait_timeout_while(g, timeout, |g| g.active > 0).expect("gate lock").0.active == 0
    }

    /// Record a root verdict: the first one any worker finds is the run's.
    fn decided(&self, winner: Color) {
        self.result.lock().expect("result lock").get_or_insert(winner);
    }

    #[inline]
    pub(super) fn slot(&self, key: u64) -> &AtomicU16 {
        &self.busy[((key >> BUSY_SHIFT) & self.busy_mask) as usize]
    }
}

/// Run `f` on a thread with a stack of [`STACK_BYTES`] (the search's
/// recursion depth follows the game length).
fn on_solver_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(f)
        .expect("spawn solver thread")
        .join()
        .expect("solver thread panicked")
}

/// At most 49 points: the 128-bit board key and the 128-bit position key
/// (base key and second hash) are then exact, because their generators are
/// linearly independent (tested in `sanko-core`'s `zobrist.rs` and in this
/// module's tests). So the superko check, the stabilizer, the path signatures'
/// per-board inputs and the identity of proof entries are exact. Up to 30
/// points the 64-bit halves alone are exact, and the second board table is
/// not kept.
const fn assert_supported<const NPOINTS: usize>() {
    assert!(NPOINTS <= 49, "boards above 49 points need wider keys");
}

/// The transposition table of a run, written by `threads` threads.
fn new_table<const NPOINTS: usize>(cfg: &DfpnConfig, threads: usize) -> PnTable {
    PnTable::new(cfg.tt_log_buckets, cfg.proof_buckets as usize, Layout::for_points(NPOINTS), threads)
}

/// Solve the position reached by `prefix` from the empty board (whose boards
/// form the superko history) by df-pn. Runs on a dedicated thread
/// with a large stack (the recursion depth follows the game length).
#[must_use]
pub fn solve_dfpn<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
) -> DfpnResult {
    let prefix = prefix.to_vec();
    on_solver_thread(move || solve_inner::<ROWS, COLS, LANES, NPOINTS>(&prefix, cfg))
}

fn solve_inner<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
) -> DfpnResult {
    assert_supported::<NPOINTS>();
    let tt = new_table::<NPOINTS>(&cfg, cfg.threads);
    let sc = StaticCache::new(cfg.static_cache_log_slots, cfg.threads);
    let mut res = search::<ROWS, COLS, LANES, NPOINTS>(prefix, &tt, &sc, cfg, &Shared::new(cfg.threads), None);
    read_back::<ROWS, COLS, LANES, NPOINTS>(&mut res, prefix, &tt, &sc, cfg, false);
    res
}

/// Fill in the root move and the principal variation of a finished search
/// from its table, and return the root's children with their final numbers
/// when `children` is set (empty at a terminal root).
fn read_back<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    res: &mut DfpnResult,
    prefix: &[Move<ROWS, COLS>],
    tt: &PnTable,
    sc: &StaticCache,
    cfg: DfpnConfig,
    children: bool,
) -> Vec<(usize, u64, u64)> {
    let quiet = Shared::new(1);
    let mut s = Searcher::<ROWS, COLS, LANES, NPOINTS>::new(prefix, tt, sc, cfg, &quiet, 1);
    if let Some(w) = res.winner {
        if w == s.pos.to_move() {
            res.root_move = s.stored_win_move();
        }
        res.pv = s.principal_variation(w, PV_MAX_PLIES);
    }
    if children && !s.pos.is_terminal() { s.children_numbers() } else { Vec::new() }
}

/// Search with `cfg.threads` workers until the root is decided, the node
/// limit is hit or the run is stopped. A serial search without checkpoints
/// runs on the calling thread. Otherwise every worker has a thread of its own,
/// and `snaps`, if given, takes checkpoints from the calling thread.
pub(super) fn search<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    tt: &PnTable,
    sc: &StaticCache,
    cfg: DfpnConfig,
    sh: &Shared,
    snaps: Option<&mut Snapshots<'_>>,
) -> DfpnResult {
    if cfg.threads <= 1 && snaps.is_none() {
        return run_worker::<ROWS, COLS, LANES, NPOINTS>(prefix, tt, sc, cfg, sh, 0);
    }
    let workers = cfg.threads.max(1);
    sh.gate.lock().expect("gate lock").active = workers;
    let results: Vec<DfpnResult> = std::thread::scope(|scope| {
        // Collect first: spawning lazily inside the join loop would serialize workers.
        #[allow(clippy::needless_collect)]
        let handles: Vec<_> = (0..workers)
            .map(|tid| {
                std::thread::Builder::new()
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        let _leaving = Leaving(sh);
                        run_worker::<ROWS, COLS, LANES, NPOINTS>(prefix, tt, sc, cfg, sh, tid)
                    })
                    .expect("spawn worker")
            })
            .collect();
        if let Some(snaps) = snaps {
            snaps.coordinate(tt, sh, &cfg);
        }
        handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut stats = DfpnStats::default();
    for r in &results {
        stats.merge(&r.stats);
    }
    let winner = sh.result.lock().expect("result lock").and_then(|w| reported(cfg, w));
    DfpnResult::new(winner, &stats)
}

/// The reported winner for a root verdict `w`: pruning side `c`'s moves makes
/// every disproof of `c` unsound, so a verdict against the pruned side is
/// reported as unknown (in every mode, including a root that is already
/// terminal or statically decided, to keep one rule).
fn reported(cfg: DfpnConfig, w: Color) -> Option<Color> {
    match cfg.prune_for {
        Some(c) if c != w => None,
        _ => Some(w),
    }
}

fn run_worker<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    tt: &PnTable,
    sc: &StaticCache,
    cfg: DfpnConfig,
    sh: &Shared,
    tid: usize,
) -> DfpnResult {
    let mut s = Searcher::<ROWS, COLS, LANES, NPOINTS>::new(prefix, tt, sc, cfg, sh, tid);
    let root_stm = s.pos.to_move();

    // The root itself may already be decided.
    let (canon, _) = s.canon();
    let key = s.key_of(canon);
    if s.pos.is_terminal() {
        let w = winner_at_end(&s.pos, cfg.komi_times_two);
        sh.decided(w);
        return DfpnResult::new(reported(cfg, w), &s.stats);
    }
    if let Some(w) = sc
        .verdict::<ROWS, COLS, LANES, NPOINTS>(key, &s.pos, cfg.komi_times_two)
        .filter(|&w| !cfg.no_static && s.static_leaf_terr(w).is_some())
    {
        sh.decided(w);
        return DfpnResult::new(reported(cfg, w), &s.stats);
    }
    let root = Child { mv: 0, phi: 1, delta: 1, key, base_key: key, twin: false, attrs: Attrs::UNPROVEN, fresh: false };
    let mut last = (u64::MAX, u64::MAX);
    let mut stuck = 0;
    loop {
        let (phi, delta, _) = s.mid(root, INF - 1, INF - 1, 0);
        if phi == 0 || delta == 0 {
            let w = if phi == 0 { root_stm } else { root_stm.opponent() };
            sh.decided(w);
            sh.stop.store(true, Ordering::Relaxed);
            return DfpnResult::new(reported(cfg, w), &s.stats);
        }
        if s.aborted {
            return DfpnResult::new(None, &s.stats);
        }
        if (phi, delta) == last {
            stuck += 1;
            if stuck > STUCK_LIMIT {
                cfg.message(format_args!("[dfpn] no progress at root (phi={phi}, delta={delta}); giving up"));
                return DfpnResult::new(None, &s.stats);
            }
        } else {
            stuck = 0;
            last = (phi, delta);
        }
    }
}

/// The root's children as the search generates them: `(move code, phi,
/// delta)`, seen from the position after the move (delta 0 marks a winning
/// move, phi 0 a refuted one). Symmetric moves are merged under the symmetries
/// that fix every board of the game so far, and the pruned side's skipped moves
/// are left out, exactly as in the search. With a fresh table the numbers come
/// from static knowledge and the prior.
#[must_use]
pub fn root_children<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
) -> Vec<(usize, u64, u64)> {
    let tt = new_table::<NPOINTS>(&cfg, 1);
    let sc = StaticCache::new(cfg.static_cache_log_slots, 1);
    let sh = Shared::new(1);
    let mut s = Searcher::<ROWS, COLS, LANES, NPOINTS>::new(prefix, &tt, &sc, cfg, &sh, 1);
    if s.pos.is_terminal() { Vec::new() } else { s.children_numbers() }
}

/// Marks a worker as returned when dropped, also when it unwinds, so that a
/// snapshot never waits for a worker that is gone.
struct Leaving<'a>(&'a Shared);

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// The checkpoint side of a resumable solve: periodic snapshots and the stop.
pub(super) struct Snapshots<'a> {
    opts: &'a CheckpointOptions,
    header: CheckpointHeader,
    started: Instant,
    segment: u64,
    earlier_nodes: u64,
    earlier_seconds: f64,
    io_threads: usize,
    written: u64,
    error: Option<String>,
    stopped: bool,
}

impl Snapshots<'_> {
    /// Write a snapshot of `tt` while the workers are parked, if the run
    /// writes any.
    fn snapshot(&mut self, tt: &PnTable, sh: &Shared, cfg: &DfpnConfig) {
        let Some(path) = &self.opts.write else { return };
        let mut h = self.header.clone();
        h.set("segments", self.segment);
        h.set("nodes", self.earlier_nodes + sh.nodes.load(Ordering::Relaxed));
        h.set("seconds", format!("{:.1}", self.earlier_seconds + self.started.elapsed().as_secs_f64()));
        h.set("written_unix", SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()));
        let t = Instant::now();
        match checkpoint::write_snapshot(tt, &h, path, self.io_threads, self.opts.part_bytes) {
            Ok(()) => {
                self.written += 1;
                self.error = None;
                cfg.message(format_args!(
                    "[checkpoint] wrote {} ({:.1} GiB in {:.1} s)",
                    path.display(),
                    tt.bytes() as f64 / f64::from(1u32 << 30),
                    t.elapsed().as_secs_f64()
                ));
            }
            Err(e) => {
                cfg.message(format_args!("[checkpoint] snapshot failed: {e}"));
                self.error = Some(e.to_string());
            }
        }
    }

    /// Run until every worker has returned: a snapshot every `every` (with
    /// `write`), and at `stop_after` a last snapshot and the stop.
    fn coordinate(&mut self, tt: &PnTable, sh: &Shared, cfg: &DfpnConfig) {
        let every = self.opts.write.as_ref().and(self.opts.every);
        let mut next = every.map(|d| Instant::now() + d);
        let mut stop_at = self.opts.stop_after.map(|d| self.started + d);
        loop {
            let now = Instant::now();
            let step = [next, stop_at]
                .into_iter()
                .flatten()
                .map(|t| t.saturating_duration_since(now))
                .fold(Duration::from_millis(500), Duration::min)
                .max(Duration::from_millis(1));
            if sh.wait_done(step) {
                if self.opts.at_end && !self.stopped {
                    // Every worker has returned, so the table no longer changes.
                    self.snapshot(tt, sh, cfg);
                }
                return;
            }
            let now = Instant::now();
            if stop_at.is_some_and(|t| now >= t) {
                if sh.pause_all() && !sh.stop.load(Ordering::Relaxed) {
                    self.snapshot(tt, sh, cfg);
                    self.stopped = true;
                }
                sh.stop.store(true, Ordering::Relaxed);
                sh.resume_all();
                (stop_at, next) = (None, None);
            } else if next.is_some_and(|t| now >= t) {
                if sh.pause_all() && !sh.stop.load(Ordering::Relaxed) {
                    self.snapshot(tt, sh, cfg);
                }
                sh.resume_all();
                next = every.map(|d| Instant::now() + d);
            }
        }
    }
}

/// The settings that a checkpoint of this run records. Those of
/// `checkpoint::MUST_MATCH` must agree for a resume. The rest steer the search
/// without changing what a proof means and are recorded for reference.
fn run_header<const ROWS: usize, const COLS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
    build: &str,
    layout: Layout,
) -> CheckpointHeader {
    let regions = cfg.regions.unwrap_or_default();
    let mut h = CheckpointHeader::default();
    h.set("build", build);
    h.set("board", format!("{ROWS}x{COLS}"));
    h.set("komi_times_two", cfg.komi_times_two);
    h.set("moves", prefix.iter().map(|m| m.encode().to_string()).collect::<Vec<_>>().join(","));
    h.set(
        "prune_for",
        match cfg.prune_for {
            Some(Color::Black) => "black",
            Some(Color::White) => "white",
            None => "none",
        },
    );
    h.set("keep_tempo", cfg.keep_tempo);
    h.set("exact_only", cfg.exact_only);
    h.set("no_static", cfg.no_static);
    h.set("region_solver", cfg.regions.is_some());
    h.set("region_max", regions.max);
    h.set("region_interior", regions.interior);
    h.set("atari_dead", sanko_core::atari_dead());
    h.set("layout", layout.name());
    h.set("unproven_buckets", 1u64 << cfg.tt_log_buckets);
    h.set("proof_buckets", cfg.proof_buckets);
    h.set("eps", cfg.eps);
    h.set("simulate", cfg.simulate);
    h.set("threads", cfg.threads);
    h.set("vl_free", cfg.vl_free_workers());
    h
}

/// [`solve_dfpn`] with checkpoints (see [`crate::checkpoint`]). It continues
/// from `opts.resume` when given (the same build, problem and table sizes, or
/// an error), writes a snapshot to `opts.write` every `opts.every`, and after
/// `opts.stop_after` writes a last one and stops. A snapshot pauses the search
/// without changing it, so serial runs stay deterministic between resumes.
pub fn solve_dfpn_resumable<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
    opts: &CheckpointOptions,
) -> Result<ResumableResult, CheckpointError> {
    let prefix = prefix.to_vec();
    let opts = opts.clone();
    on_solver_thread(move || resumable_inner::<ROWS, COLS, LANES, NPOINTS>(&prefix, cfg, &opts))
}

/// A checkpoint to continue from or to seed the run with (see `check_resume`).
struct Resume<'p> {
    path: &'p Path,
    header: CheckpointHeader,
    /// The checkpoint seeds this run (another position or komi) instead of
    /// continuing it.
    seeded: bool,
    /// At another komi: whether Black's and White's wins are kept.
    keep: Option<(bool, bool)>,
}

/// The checkpoint `opts.resume`, if any, checked against this run's `header`
/// (which records a seed).
fn check_resume<'p>(opts: &'p CheckpointOptions, header: &mut CheckpointHeader) -> Result<Option<Resume<'p>>, CheckpointError> {
    let Some(path) = &opts.resume else { return Ok(None) };
    let h = checkpoint::read_checkpoint_header(path)?;
    let mut diff = h.mismatches(header);
    let moves = |h: &CheckpointHeader| -> Vec<String> {
        h.get("moves").unwrap_or("").split(',').filter(|m| !m.is_empty()).map(str::to_string).collect()
    };
    // Another position of the same game (a later one, or a sibling's):
    // every proof of the snapshot is reused only through the transfer test
    // on this run's own paths, which start at the empty board, as a proof
    // found below one move is reused below another within one run.
    let position_seed = moves(&h) != moves(header);
    // Another komi keeps the proofs that stay valid at it: Black's wins
    // below the checkpoint's komi, White's above, each only if the
    // checkpoint's run was not pruned for the other side.
    let komi = |h: &CheckpointHeader| h.get("komi_times_two").and_then(|v| v.parse::<i32>().ok());
    let (p_old, p_new) = (h.get("prune_for").unwrap_or("-"), header.get("prune_for").unwrap_or("-"));
    let mut keep = None;
    match (komi(&h), komi(header)) {
        (Some(a), Some(b)) if a != b => keep = Some((b < a && p_old != "white", b > a && p_old != "black")),
        (Some(_), Some(_)) if p_old != p_new => {
            diff.push(format!("prune_for: {p_old} in the checkpoint, {p_new} in this run (only another komi may change it)"));
        }
        (Some(_), Some(_)) => {}
        _ => diff.push("komi_times_two: missing".to_string()),
    }
    let seeded = position_seed || keep.is_some();
    if seeded {
        header.set(
            "seed",
            format!(
                "{} at moves {} komi_times_two {}",
                path.display(),
                h.get("moves").unwrap_or(""),
                h.get("komi_times_two").unwrap_or("")
            ),
        );
    } else if let Some(seed) = h.get("seed") {
        header.set("seed", seed);
    }
    if !diff.is_empty() {
        return Err(CheckpointError::Refused(format!("{} belongs to a different run:\n  {}", path.display(), diff.join("\n  "))));
    }
    Ok(Some(Resume { path, header: h, seeded, keep }))
}

fn resumable_inner<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
    prefix: &[Move<ROWS, COLS>],
    cfg: DfpnConfig,
    opts: &CheckpointOptions,
) -> Result<ResumableResult, CheckpointError> {
    assert_supported::<NPOINTS>();
    let started = Instant::now();
    let mut header = run_header(prefix, cfg, &opts.build, Layout::for_points(NPOINTS));
    if let Some(w) = &opts.write
        && w.exists()
        && !opts.resume.as_deref().is_some_and(|r| checkpoint::same_file(r, w))
    {
        return Err(CheckpointError::Refused(format!(
            "{} exists and is not the checkpoint being resumed: resume from it or remove it",
            w.display()
        )));
    }
    let resume = check_resume(opts, &mut header)?;
    let io_threads = cfg.threads.clamp(1, 32);
    let tt = new_table::<NPOINTS>(&cfg, cfg.threads);
    let seeded_from = resume.as_ref().filter(|r| r.seeded).map(|r| r.path.to_path_buf());
    let mut kept_cleared = None;
    let (segment, earlier_nodes, earlier_seconds) = match &resume {
        Some(r) => {
            let t = Instant::now();
            checkpoint::load_snapshot(&tt, &r.header, r.path, io_threads)?;
            if let Some((keep_black, keep_white)) = r.keep {
                let (kept, cleared) =
                    tt.retain_proofs(|black_wins| if black_wins { keep_black } else { keep_white }, io_threads);
                let which = match (keep_black, keep_white) {
                    (true, _) => "Black's wins",
                    (_, true) => "White's wins",
                    _ => "no proofs",
                };
                cfg.message(format_args!("[checkpoint] another komi: kept {kept} proofs ({which}), cleared {cleared}"));
                kept_cleared = Some((kept, cleared));
            }
            cfg.message(format_args!(
                "[checkpoint] resumed {} ({:.1} GiB in {:.1} s)",
                r.path.display(),
                tt.bytes() as f64 / f64::from(1u32 << 30),
                t.elapsed().as_secs_f64()
            ));
            if r.seeded {
                (1, 0, 0.0)
            } else {
                let h = &r.header;
                (h.number("segments") + 1, h.number("nodes"), h.get("seconds").and_then(|v| v.parse().ok()).unwrap_or(0.0))
            }
        }
        None => (1, 0, 0.0),
    };
    let sc = StaticCache::new(cfg.static_cache_log_slots, cfg.threads);
    let sh = Shared::new(cfg.threads);
    let mut snaps = Snapshots {
        opts,
        header,
        started,
        segment,
        earlier_nodes,
        earlier_seconds,
        io_threads,
        written: 0,
        error: None,
        stopped: false,
    };
    let mut res = search::<ROWS, COLS, LANES, NPOINTS>(prefix, &tt, &sc, cfg, &sh, Some(&mut snaps));
    let root_moves = read_back::<ROWS, COLS, LANES, NPOINTS>(&mut res, prefix, &tt, &sc, cfg, true);
    Ok(ResumableResult {
        result: res,
        stopped: snaps.stopped,
        segment,
        earlier_nodes,
        earlier_seconds,
        snapshots: snaps.written,
        snapshot_error: snaps.error,
        seeded_from,
        root_moves,
        komi_seed: kept_cleared,
    })
}
