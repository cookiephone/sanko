//! Command-line interface of the Sanko Go solver.
//!
//! `sanko --rows R --cols C --komi K` solves a position, and subcommands run the
//! validation and benchmark modes. On a terminal the output is formatted for
//! reading (see [`ui`]). Otherwise, or with `--plain`, it is plain text in a
//! stable format for logs and scripts.

/// Run `f::<R, C, 1, R·C>(args…)` for a compiled board size, `None` otherwise.
macro_rules! with_board {
    ($rows:expr, $cols:expr, $f:ident $args:tt) => {
        with_board!(@sizes ($rows, $cols) $f $args;
            (1,4) (1,5) (1,6) (1,7) (1,8) (1,9) (1,10) (1,11) (1,12) (1,13) (1,14) (1,15) (1,16)
            (1,17) (1,18) (1,19) (1,20) (1,21) (1,22) (1,23) (1,24)
            (2,2) (2,3) (2,4) (2,5) (2,6) (2,7) (2,8) (2,9) (2,10) (2,11) (2,12) (2,13) (2,14) (2,15)
            (2,16) (2,17)
            (3,3) (3,4) (3,5) (3,6) (3,7) (3,8) (3,9) (3,10) (3,11) (3,12)
            (4,4) (4,5) (4,6) (4,7) (4,8) (4,9) (5,5) (5,6) (5,7) (6,6))
    };
    (@sizes ($rows:expr, $cols:expr) $f:ident $args:tt; $(($r:literal, $c:literal))*) => {
        match ($rows, $cols) {
            $( ($r, $c) => Some($f::<$r, $c, 1, { $r * $c }> $args), )*
            _ => None,
        }
    };
}

mod args;
mod checks;
mod panel;
mod solve;
mod train;
mod ui;

use std::process::ExitCode;

use clap::{CommandFactory, Parser};
use clap::error::ErrorKind;
use sanko_core::{Color, HashHistory, Move, PlayError, Point, Position};
use sanko_search::pntt::{Layout, UNPROVEN_BUCKET_BYTES};
use sanko_search::prior::DEFAULT_PRIOR_WEIGHTS;
use sanko_search::{DfpnConfig, EyePrior, InitialNumbers, RegionConfig, StaticCache};

use args::{BoardArgs, Cli, Command, MovesArgs, PriorKind, Side, SolverArgs, TableArgs};
use checks::{bench_cmd, pskcheck_cmd, selftest_cmd, staticcheck_cmd};
use solve::{checkpoint_cmd, solve_cmd};
use train::train_cmd;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const SOURCE: &str = env!("SANKO_SOURCE");
const LONG_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (source ", env!("SANKO_SOURCE"), ")");

/// Proof-table buckets on a board of `npoints` points: from `--proof-gib`, else
/// 2^`--proof-log` (by default one less than `--pn-tt-log`).
fn proof_buckets(t: &TableArgs, npoints: usize) -> Result<u64, String> {
    let Some(gib) = t.proof_gib else {
        return Ok(1u64 << t.proof_log.unwrap_or_else(|| t.pn_tt_log.saturating_sub(1)));
    };
    let bucket = Layout::for_points(npoints).proof_bucket_bytes() as f64;
    let n = (gib * f64::from(1u32 << 30) / bucket).floor();
    if (1.0..=(1u64 << 34) as f64).contains(&n) {
        Ok(n as u64)
    } else {
        Err(format!("--proof-gib {gib}: {n} buckets, outside 1 to 2^34"))
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        None => match (cli.board.rows, cli.board.cols) {
            (Some(rows), Some(cols)) => solve_cmd(BoardArgs { rows, cols }, &cli.solve),
            _ => Cli::command()
                .error(ErrorKind::MissingRequiredArgument, "--rows and --cols are required to solve a position")
                .exit(),
        },
        Some(Command::Solve(a)) => solve_cmd(a.board, &a.options),
        Some(Command::Selftest(a)) => selftest_cmd(&a),
        Some(Command::Staticcheck(a)) => staticcheck_cmd(&a),
        Some(Command::Pskcheck(a)) => pskcheck_cmd(&a),
        Some(Command::Bench(a)) => bench_cmd(&a),
        Some(Command::Moves(a)) => moves_cmd(&a),
        Some(Command::Checkpoint(c)) => checkpoint_cmd(&c),
        Some(Command::Train(a)) => train_cmd(&a),
    }
}

/// `root moves: <rc>:<phi>:<delta> ...` (numbers seen from the position after
/// the move, `inf` for a solved infinity).
fn root_moves_line<const R: usize, const C: usize>(kids: &[(usize, u64, u64)]) -> String {
    let num = |v: u64| if v == u64::MAX { "inf".to_string() } else { v.to_string() };
    let parts: Vec<String> = kids
        .iter()
        .filter_map(|&(code, p, d)| Move::<R, C>::decode(code).map(|m| format!("{}:{}:{}", rc(m), num(p), num(d))))
        .collect();
    format!("root moves: {}", parts.join(" "))
}

const SIZES: &str = "1x4 to 1x24, 2x2 to 2x17, 3x3 to 3x12, 4x4 to 4x9, 5x5 to 5x7 and 6x6";

/// Exit code of a run that failed (a checkpoint not written, a test failed).
const EXIT_FAILED: u8 = 1;
/// Exit code of a usage error (bad arguments, an unreadable file).
const EXIT_USAGE: u8 = 2;
/// Exit code of a solve stopped by `--stop-after` with a snapshot written
/// (`EX_TEMPFAIL`: run it again to continue).
const EXIT_STOPPED: u8 = 75;

/// Table sizes `(log2 of the unproven buckets, of the proof buckets, of the
/// static-cache slots)` of the small searches: the root's children, the
/// selftest's solves and the staticcheck's solves.
const MOVES_TABLES: (u32, u32, u32) = (12, 12, 12);
const SELFTEST_TABLES: (u32, u32, u32) = (14, 13, 16);
const STATICCHECK_TABLES: (u32, u32, u32) = (16, 15, 16);

fn fail(msg: &str) -> ExitCode {
    ui::error(msg);
    ExitCode::from(EXIT_USAGE)
}

/// The exit code of a command run on a compiled board size: its own, `fail`
/// for an error, or `unsupported` (`None`).
fn finish(board: BoardArgs, run: Option<Result<ExitCode, String>>) -> ExitCode {
    match run {
        Some(Ok(code)) => code,
        Some(Err(e)) => fail(&e),
        None => unsupported(board),
    }
}

fn unsupported(b: BoardArgs) -> ExitCode {
    fail(&format!("board size {}x{} is not compiled in (supported: {SIZES})", b.rows, b.cols))
}

/// First line of every plain log: the exact build and command line.
fn banner() {
    println!("sanko {VERSION} (source {SOURCE}): {}", std::env::args().skip(1).collect::<Vec<_>>().join(" "));
}

fn komi_times_two(komi: f64) -> i32 {
    (komi * 2.0).round() as i32
}

/// The 1+ε growth factor without `--eps`: 0.15, but 2.0 on boards of one row,
/// whose long games with near-equal siblings make a small factor re-descend
/// the same lines hundreds of times (1x17 White at 0.5: 2.6 h against 17.4 h,
/// while multi-row boards run 2.8 times slower with 1.0).
const fn default_eps(rows: usize) -> f64 {
    if rows == 1 { 2.0 } else { 0.15 }
}

fn solver_config(s: &SolverArgs, rows: usize) -> DfpnConfig {
    if s.prior == PriorKind::Learned && (s.eye_init > 0 || s.eye_area || s.eye_weight > 0 || s.eye_komi) {
        eprintln!("note: --eye-init/--eye-area/--eye-weight/--eye-komi apply only with --prior eye (ignored)");
    }
    DfpnConfig {
        eps: s.eps.unwrap_or_else(|| default_eps(rows)),
        prune_for: s.prune_for.and_then(Side::color),
        threads: s.threads,
        exact_only: s.exact_only,
        initial: match s.prior {
            PriorKind::Learned => InitialNumbers::Learned {
                weights: s.prior_weights.map_or(DEFAULT_PRIOR_WEIGHTS, |w| w.0),
                scale: s.prior_scale,
            },
            PriorKind::Eye => InitialNumbers::EyeSpace(EyePrior {
                threshold: s.eye_init,
                area: s.eye_area,
                weight: s.eye_weight,
                komi: s.eye_komi,
            }),
        },
        regions: (s.regions && !s.no_regions).then_some(RegionConfig { interior: s.region_interior, ..RegionConfig::default() }),
        virtual_loss: !s.no_virtual_loss,
        vl_free: s.vl_free,
        prefetch: !s.no_prefetch,
        keep_tempo: s.keep_tempo,
        simulate: s.simulate,
        ..DfpnConfig::default()
    }
}

/// `cfg` with the table sizes of `t` on a board of `npoints` points.
fn with_tables(cfg: DfpnConfig, t: &TableArgs, npoints: usize) -> Result<DfpnConfig, String> {
    Ok(DfpnConfig {
        tt_log_buckets: t.pn_tt_log,
        proof_buckets: proof_buckets(t, npoints)?,
        static_cache_log_slots: t.sc_log,
        ..cfg
    })
}

/// `cfg` with the table sizes `(unproven, proofs, static cache)` given as logs.
const fn with_table_logs(cfg: DfpnConfig, (unproven, proofs, sc): (u32, u32, u32)) -> DfpnConfig {
    DfpnConfig { tt_log_buckets: unproven, proof_buckets: 1 << proofs, static_cache_log_slots: sc, ..cfg }
}

/// Bytes of the tables of a solve with `cfg` on a board of `NPOINTS` points.
#[derive(Clone, Copy, Debug)]
struct TableBytes {
    unproven: u64,
    proofs: u64,
    static_cache: u64,
}

impl TableBytes {
    const fn of<const NPOINTS: usize>(cfg: &DfpnConfig) -> Self {
        Self {
            unproven: (UNPROVEN_BUCKET_BYTES as u64) << cfg.tt_log_buckets,
            proofs: Layout::for_points(NPOINTS).proof_bucket_bytes() as u64 * cfg.proof_buckets,
            static_cache: (StaticCache::SLOT_BYTES as u64) << cfg.static_cache_log_slots,
        }
    }
}

/// Parse a comma-separated move list (Go coordinates, row-column digits, pass).
fn parse_moves<const R: usize, const C: usize>(s: &str) -> Result<Vec<Move<R, C>>, String> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            if t.eq_ignore_ascii_case("pass") || t == "p" {
                return Ok(Move::Pass);
            }
            let b = t.as_bytes();
            if b.len() == 2 && b[0].is_ascii_digit() && b[1].is_ascii_digit() {
                return Point::new((b[0] - b'0') as usize, (b[1] - b'0') as usize)
                    .map(Move::Stone)
                    .ok_or_else(|| format!("move '{t}' is off the {R}x{C} board"));
            }
            ui::parse_coord::<R, C>(t)
                .map(Move::Stone)
                .ok_or_else(|| format!("cannot read move '{t}' on a {R}x{C} board (use C3, 22 or pass)"))
        })
        .collect()
}

/// The moves of a `--moves` list and the position they reach (see `replay`).
#[allow(clippy::type_complexity)]
fn position<const R: usize, const C: usize, const L: usize, const N: usize>(
    moves: &str,
) -> Result<(Vec<Move<R, C>>, Position<R, C, L, N>, HashHistory), String> {
    let moves = parse_moves::<R, C>(moves)?;
    let (pos, hist) = replay::<R, C, L, N>(&moves)?;
    Ok((moves, pos, hist))
}

/// The stone moves legal at `pos` after `hist`.
fn legal_stones<const R: usize, const C: usize, const L: usize, const N: usize>(
    pos: &Position<R, C, L, N>,
    hist: &HashHistory,
) -> Vec<Move<R, C>> {
    (0..N).map(|k| Move::Stone(Point::<R, C>::from_index_unchecked(k))).filter(|&m| pos.legal(m, hist)).collect()
}

/// Moves in the plain format, comma-separated.
fn rc_list<const R: usize, const C: usize>(moves: &[Move<R, C>]) -> String {
    moves.iter().map(|&m| rc(m)).collect::<Vec<_>>().join(",")
}

/// Play `moves` from the empty board, checking every move.
fn replay<const R: usize, const C: usize, const L: usize, const N: usize>(
    moves: &[Move<R, C>],
) -> Result<(Position<R, C, L, N>, HashHistory), String> {
    let mut pos: Position<R, C, L, N> = Position::new();
    let mut hist = HashHistory::new();
    hist.push(pos.board().key());
    for (i, &m) in moves.iter().enumerate() {
        if pos.is_terminal() {
            return Err(format!("move {} ({}) comes after the game has ended", i + 1, ui::move_name(m)));
        }
        pos.play(m, &mut hist).map_err(|e| {
            let why = match e {
                PlayError::Occupied => "the point is occupied",
                PlayError::Suicide => "it is suicide",
                PlayError::PositionalSuperko => "it repeats an earlier board (positional superko)",
            };
            format!("move {} ({}) is illegal: {why}", i + 1, ui::move_name(m))
        })?;
    }
    Ok((pos, hist))
}

/// Row-column digits of a move (the plain format).
fn rc<const R: usize, const C: usize>(m: Move<R, C>) -> String {
    match m {
        Move::Pass => "pass".to_string(),
        Move::Stone(p) => format!("{}{}", p.row(), p.col()),
    }
}

const fn color_name(c: Color) -> &'static str {
    match c {
        Color::Black => "Black",
        Color::White => "White",
    }
}

/// `sanko moves`: the root's children as the search generates them.
fn moves_cmd(a: &MovesArgs) -> ExitCode {
    sanko_core::set_atari_dead(a.solver.atari_dead);
    finish(a.board, with_board!(a.board.rows, a.board.cols, moves_on(a)))
}

fn moves_on<const R: usize, const C: usize, const L: usize, const N: usize>(a: &MovesArgs) -> Result<ExitCode, String> {
    let (moves, root, _) = position::<R, C, L, N>(&a.position.moves)?;
    let mut cfg = with_table_logs(solver_config(&a.solver, R), MOVES_TABLES);
    cfg.komi_times_two = komi_times_two(a.position.komi);
    let kids = sanko_search::root_children::<R, C, L, N>(&moves, cfg);
    println!(
        "position: {R}x{C} komi={} moves={} to_move={}",
        a.position.komi,
        rc_list(&moves),
        color_name(root.to_move())
    );
    println!("{}", root_moves_line::<R, C>(&kids));
    println!("{root:?}");
    Ok(ExitCode::SUCCESS)
}
