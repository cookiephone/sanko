//! The command line: clap types and the parsers of their values.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Args, Parser, Subcommand, ValueEnum};
use sanko_core::Color;

use crate::LONG_VERSION;

pub(crate) const LONG_ABOUT: &str = "\
Sanko proves who wins a Go position under the Chinese rules as written: area scoring, no
suicide, no move may recreate an earlier whole-board position (positional superko), two
passes end the game, and komi is added to White. The game is played out instead of agreeing
on dead stones. It runs depth-first proof-number search with sound proof transfer between
paths and static life-and-death knowledge.

Without a subcommand, sanko solves the position given by --rows, --cols, --komi and --moves.";

pub(crate) const EXAMPLES: &str = "\
Examples:
  sanko --rows 3 --cols 3 --komi 8.5
  sanko --rows 4 --cols 4 --komi 1.5 --prune-for black --regions --prior eye --eye-init 8 \\
        --eye-area --eye-weight 4 --eye-komi --region-interior 8 --eps 0.15 --keep-tempo
  sanko --rows 5 --cols 5 --komi 24.5 --moves C3,B4 --threads 8 --pn-tt-log 26
  sanko selftest --rows 3 --cols 4 --positions 400 --regions --oracle-no-static
  sanko pskcheck --rows 4 --cols 7 --moves D3,C2,C3,E2";

#[derive(Parser, Debug)]
#[command(
    name = "sanko",
    bin_name = "sanko",
    version = LONG_VERSION,
    about = "Solve small-board Go under the Chinese rules (positional superko).",
    long_about = LONG_ABOUT,
    after_help = EXAMPLES,
    override_usage = "sanko --rows <R> --cols <C> [OPTIONS]
       sanko <COMMAND> [OPTIONS]",
    max_term_width = 100,
    args_override_self = true,
    args_conflicts_with_subcommands = true
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
    #[command(flatten)]
    pub(crate) board: TopBoardArgs,
    #[command(flatten)]
    pub(crate) solve: SolveOptions,
}

/// The board of the default command (solve), required unless a subcommand is given.
#[derive(Args, Debug, Clone, Copy)]
#[command(next_help_heading = "Board")]
pub(crate) struct TopBoardArgs {
    /// Number of rows.
    #[arg(long, value_name = "R")]
    pub(crate) rows: Option<usize>,
    /// Number of columns (the board may have at most 49 points).
    #[arg(long, value_name = "C")]
    pub(crate) cols: Option<usize>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum Command {
    /// Solve a position (the default when no subcommand is given).
    Solve(SolveArgs),
    /// Soundness test: random positions solved by the full solver and by an exact oracle.
    #[command(long_about = "\
Differential soundness test. Each random position (random legal moves from the empty board,
so with a real superko history, and a random komi) is solved twice: by the solver with the
given options, and by an oracle that reuses proofs only on the identical superko game (and,
with --oracle-no-static, uses no static knowledge). Any disagreement is reported.")]
    Selftest(SelftestArgs),
    /// Stress test of the static rules at the exact komi where they decide.
    #[command(long_about = "\
Stress test of the static rules. For random positions where a side has secure points,
the komi is set so that the static rule barely declares that side the winner, and the solver
(with the closed-region solver on) is compared with an oracle that has no static knowledge.
A third probe sets the kill-all komi for Black. Any disagreement is a counterexample.")]
    Staticcheck(StaticcheckArgs),
    /// Replay moves and show where superko forbids a move that basic ko would allow.
    Pskcheck(PskcheckArgs),
    /// Benchmark: solve random positions near a prefix (compare solver options).
    #[command(long_about = "\
Benchmark suite: --bench-n positions reached from --moves by --bench-plies random legal
stone moves (seeded by --rng-seed), each solved with the given options and a node limit.
Serial runs are deterministic, so two configurations can be compared problem by problem.")]
    Bench(BenchArgs),
    /// List a position's moves as the search generates them, with their numbers.
    #[command(long_about = "\
List the moves of the position after --moves as the search generates them: symmetric moves
merged under the symmetries that fix every board of the game so far, and with --prune-for the
pruned side's skipped moves left out. Each move comes with the proof and disproof numbers of the
position after it (static knowledge and the prior), then the position is shown.")]
    Moves(MovesArgs),
    /// Inspect a checkpoint written by --checkpoint.
    Checkpoint(CheckpointCmd),
    /// Fit the learned prior to proof dumps (from --dump-proofs) and print its weights.
    #[command(long_about = "\
Fit the learned prior to proof dumps written by solves with --dump-proofs. The model is a
logistic regression of the winner on the prior's board features, fitted by Newton's method
with every dump weighted equally. The weights are printed as a --prior-weights argument.
With --validate, each dump is also predicted by a model fitted to the other dumps.")]
    Train(TrainArgs),
}

#[derive(Args, Debug, Clone)]
pub(crate) struct MovesArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    #[command(flatten)]
    pub(crate) position: PositionArgs,
    #[command(flatten)]
    pub(crate) solver: SolverArgs,
}

#[derive(Args, Debug)]
pub(crate) struct CheckpointCmd {
    #[command(subcommand)]
    pub(crate) action: CheckpointAction,
}

#[derive(Subcommand, Debug)]
pub(crate) enum CheckpointAction {
    /// Print a checkpoint's header: build, problem, table sizes, segments, expansions and time so far.
    Info {
        /// The checkpoint file.
        path: PathBuf,
    },
}

#[derive(Args, Debug)]
pub(crate) struct TrainArgs {
    /// Proof dumps written by --dump-proofs.
    #[arg(required = true, value_name = "DUMP")]
    pub(crate) dumps: Vec<PathBuf>,
    /// Also predict each dump with a model fitted to the others.
    #[arg(long)]
    pub(crate) validate: bool,
    /// L2 regularisation strength (> 0).
    #[arg(long, value_name = "L", default_value_t = 1e-4, value_parser = parse_l2)]
    pub(crate) l2: f64,
}

#[derive(Args, Debug, Clone, Copy)]
#[command(next_help_heading = "Board")]
pub(crate) struct BoardArgs {
    /// Number of rows.
    #[arg(long, value_name = "R")]
    pub(crate) rows: usize,
    /// Number of columns (the board may have at most 49 points).
    #[arg(long, value_name = "C")]
    pub(crate) cols: usize,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Position")]
pub(crate) struct PositionArgs {
    /// Komi added to White's area. A half-integer avoids draws. A draw counts as a White win.
    #[arg(long, value_name = "K", default_value_t = 0.5, allow_negative_numbers = true, value_parser = parse_komi)]
    pub(crate) komi: f64,
    /// Moves played from the empty board first, comma-separated: Go coordinates (C3, with A1
    /// bottom left and no column I), 0-based row-column digits counted from the top (22), or pass.
    #[arg(long, value_name = "MOVES", default_value = "", hide_default_value = true)]
    pub(crate) moves: String,
}

/// Solver options shared by every mode that searches.
#[derive(Args, Debug, Clone, Copy)]
pub(crate) struct SolverArgs {
    /// Prove a win for this side only: its own eye fills and moves inside its own territory
    /// are skipped, so a win for the other side is reported as unknown.
    #[arg(long, value_enum, value_name = "SIDE", help_heading = "Pruning")]
    pub(crate) prune_for: Option<Side>,
    /// With --prune-for: keep one skipped move per node (a tempo move that changes the board).
    #[arg(long, help_heading = "Pruning")]
    pub(crate) keep_tempo: bool,
    /// Simulation: prove siblings by replaying a proven sibling's winning moves, at most N nodes per attempt (0 = off).
    #[arg(long, value_name = "N", default_value_t = 100, help_heading = "Search")]
    pub(crate) simulate: u64,
    /// Use the closed-region solver (Black kills everything inside enclosed regions).
    #[arg(long, overrides_with = "no_regions", help_heading = "Knowledge")]
    pub(crate) regions: bool,
    /// Turn the closed-region solver off (overrides an earlier --regions).
    #[arg(long, overrides_with = "regions", help_heading = "Knowledge")]
    pub(crate) no_regions: bool,
    /// Closed-region solver: Black may also play interior points in regions of at most N points.
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Knowledge")]
    pub(crate) region_interior: u32,
    /// Kill-all prior: initial proof numbers from White's eye space, threshold T (0 = off).
    #[arg(long, value_name = "T", default_value_t = 0, help_heading = "Knowledge")]
    pub(crate) eye_init: u32,
    /// Eye prior: White stones without a Black neighbour count as eye space too.
    #[arg(long, help_heading = "Knowledge")]
    pub(crate) eye_area: bool,
    /// Eye prior: extra weight per existing White eye point.
    #[arg(long, value_name = "W", default_value_t = 0, help_heading = "Knowledge")]
    pub(crate) eye_weight: u32,
    /// Eye prior: count only the area White needs beyond what Black can concede at this komi.
    #[arg(long, help_heading = "Knowledge")]
    pub(crate) eye_komi: bool,
    /// Growth factor of the 1+ε rule for child thresholds (0 = plain df-pn) [default: 0.15, 2.0 on boards of one row].
    #[arg(long, value_name = "E", help_heading = "Search")]
    pub(crate) eps: Option<f64>,
    /// Worker threads sharing one table.
    #[arg(long, value_name = "N", default_value_t = 1, help_heading = "Search")]
    pub(crate) threads: usize,
    /// Ablation: reuse proofs only on the identical superko game (no proof transfer).
    #[arg(long, help_heading = "Search")]
    pub(crate) exact_only: bool,
    /// Ablation: parallel search without virtual loss.
    #[arg(long, help_heading = "Search")]
    pub(crate) no_virtual_loss: bool,
    /// At the nodes of the --prune-for side, the first K other workers inside a child do not count for its
    /// virtual loss (default: an eighth of the threads).
    #[arg(long, value_name = "K", help_heading = "Search")]
    pub(crate) vl_free: Option<u64>,
    /// Initial proof and disproof numbers of new nodes: the learned prior or the eye-space prior.
    #[arg(long, value_enum, default_value_t = PriorKind::Learned, help_heading = "Knowledge")]
    pub(crate) prior: PriorKind,
    /// Learned prior: comma-separated weights replacing the built-in ones (as printed by `sanko train`).
    #[arg(long, value_name = "W", value_parser = parse_prior_weights, help_heading = "Knowledge")]
    pub(crate) prior_weights: Option<PriorWeights>,
    /// Learned prior: scale of the initial numbers, 1 + S·(−ln p) for win probability p.
    #[arg(long, value_name = "S", default_value_t = sanko_search::prior::DEFAULT_PRIOR_SCALE, value_parser = parse_scale, help_heading = "Knowledge")]
    pub(crate) prior_scale: f32,
    /// Ablation: classify children without prefetching their table lines first.
    #[arg(long, help_heading = "Search")]
    pub(crate) no_prefetch: bool,
    /// Not our rules: MIGOS's end-of-game convention (one-liberty chains are dead if the
    /// opponent has none), for rule comparisons only.
    #[arg(long, help_heading = "Rules")]
    pub(crate) atari_dead: bool,
}

#[derive(Args, Debug, Clone, Copy)]
#[command(next_help_heading = "Tables")]
#[allow(clippy::struct_field_names)] // the fields mirror the flag names
pub(crate) struct TableArgs {
    /// Unproven-entry table: 2^L buckets of 64 bytes (L at most 34).
    #[arg(long, value_name = "L", default_value_t = 22, value_parser = clap::value_parser!(u32).range(0..=34))]
    pub(crate) pn_tt_log: u32,
    /// Proof table: 2^P buckets of 192 bytes (256 above 32 points, P at most 34). Default: L - 1.
    #[arg(long, value_name = "P", value_parser = clap::value_parser!(u32).range(0..=34))]
    pub(crate) proof_log: Option<u32>,
    /// Proof table size in GiB, in place of --proof-log (any size, not only a power of two).
    #[arg(long, value_name = "G", conflicts_with = "proof_log", value_parser = parse_gib)]
    pub(crate) proof_gib: Option<f64>,
    /// Static-safety cache: 2^S slots of 8 bytes.
    #[arg(long, value_name = "S", default_value_t = 22)]
    pub(crate) sc_log: u32,
}

#[derive(Args, Debug, Clone, Copy)]
#[command(next_help_heading = "Output")]
pub(crate) struct OutputArgs {
    /// Plain text with a stable format (the default when output is not a terminal).
    #[arg(long)]
    pub(crate) plain: bool,
    /// When to use colours.
    #[arg(long, value_enum, value_name = "WHEN", default_value_t = ColorWhen::Auto)]
    pub(crate) color: ColorWhen,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct SolveArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    #[command(flatten)]
    pub(crate) options: SolveOptions,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct SolveOptions {
    #[command(flatten)]
    pub(crate) position: PositionArgs,
    #[command(flatten)]
    pub(crate) solver: SolverArgs,
    #[command(flatten)]
    pub(crate) tables: TableArgs,
    /// Stop after N expansions and report the result as unknown (0 = no limit).
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Search")]
    pub(crate) node_limit: u64,
    /// Progress lines on stderr (on a terminal a live panel is shown instead).
    #[arg(long, help_heading = "Output")]
    pub(crate) progress: bool,
    /// Write a sample of proofs (features, winner, work) to FILE, for training the learned prior.
    #[arg(long, value_name = "FILE", help_heading = "Output")]
    pub(crate) dump_proofs: Option<PathBuf>,
    /// With --dump-proofs: keep about one proof in N.
    #[arg(long, value_name = "N", default_value_t = 100, help_heading = "Output")]
    pub(crate) dump_rate: u64,
    #[command(flatten)]
    pub(crate) checkpoints: CheckpointArgs,
    #[command(flatten)]
    pub(crate) output: OutputArgs,
}

/// Snapshots of the search state, to continue a long solve in a later run.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Checkpoints")]
pub(crate) struct CheckpointArgs {
    /// Write snapshots of the search to PATH, every --checkpoint-every and at --stop-after. An
    /// existing PATH is refused unless it is also the --resume file.
    #[arg(long, value_name = "PATH")]
    pub(crate) checkpoint: Option<PathBuf>,
    /// Continue the search from the snapshot at PATH (same build, problem and table sizes), or
    /// seed a search with it: of another position of the same game (other --moves, such as a later
    /// position or a sibling), or at another komi (keeping the proofs that stay valid there).
    #[arg(long, value_name = "PATH")]
    pub(crate) resume: Option<PathBuf>,
    /// With --checkpoint: time between snapshots, such as 90m, 6h or 1d12h.
    #[arg(long, value_name = "DURATION", default_value = "6h", value_parser = parse_duration)]
    pub(crate) checkpoint_every: Duration,
    /// Stop after this much wall time, with a last snapshot if --checkpoint is given (exit code 75
    /// when one was written, the result is then unknown).
    #[arg(long, value_name = "DURATION", value_parser = parse_duration)]
    pub(crate) stop_after: Option<Duration>,
    /// With --checkpoint: also write a snapshot when the search ends with a result, to seed runs at
    /// other komi or of later positions with it (as a value search does).
    #[arg(long)]
    pub(crate) snapshot_at_end: bool,
    /// With --checkpoint: write each snapshot as files of at most G GiB (PATH, PATH.1, PATH.2, ...), for file
    /// systems that refuse larger files. A resume finds the files from the snapshot's header.
    #[arg(long, value_name = "G", value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) snapshot_file_gib: Option<u64>,
}

/// A duration such as `90m`, `6h`, `1d12h` or `3600s` (units d, h, m and s).
pub(crate) fn parse_duration(s: &str) -> Result<Duration, String> {
    let bad = || format!("not a duration: {s} (use e.g. 90m, 6h or 1d12h)");
    let (mut total, mut num, mut units) = (0u64, String::new(), 0);
    for ch in s.trim().chars() {
        if ch.is_ascii_digit() {
            num.push(ch);
            continue;
        }
        let unit = match ch {
            'd' => 86_400,
            'h' => 3_600,
            'm' => 60,
            's' => 1,
            _ => return Err(bad()),
        };
        let n: u64 = num.parse().map_err(|_| bad())?;
        total = n.checked_mul(unit).and_then(|v| total.checked_add(v)).ok_or_else(bad)?;
        num.clear();
        units += 1;
    }
    if !num.is_empty() || units == 0 || total == 0 {
        return Err(bad());
    }
    Ok(Duration::from_secs(total))
}

/// Where the initial proof and disproof numbers of new nodes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum PriorKind {
    /// A logistic model over cheap board features (built-in weights, or --prior-weights).
    Learned,
    /// White's black-free area (--eye-init, --eye-area, --eye-weight, --eye-komi).
    Eye,
}

/// Weights of the learned prior (see `--prior-weights`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PriorWeights(pub(crate) [f32; sanko_search::PRIOR_FEATURES]);

/// `s` as a finite number above 0 (or 0 too with `zero`), else an error
/// saying that it is not `what`.
pub(crate) fn parse_positive<T: std::str::FromStr + Into<f64> + Copy>(s: &str, zero: bool, what: &str) -> Result<T, String> {
    match s.parse::<T>() {
        Ok(v) if v.into().is_finite() && (v.into() > 0.0 || (zero && v.into() == 0.0)) => Ok(v),
        _ => Err(format!("not {what}: {s}")),
    }
}

pub(crate) fn parse_scale(s: &str) -> Result<f32, String> {
    parse_positive(s, true, "a finite number >= 0")
}

pub(crate) fn parse_l2(s: &str) -> Result<f64, String> {
    parse_positive(s, false, "a number > 0")
}

pub(crate) fn parse_gib(s: &str) -> Result<f64, String> {
    parse_positive(s, false, "a size > 0")
}

pub(crate) fn parse_prior_weights(s: &str) -> Result<PriorWeights, String> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>().ok().filter(|w| w.is_finite()).ok_or_else(|| format!("not a finite number: {x}")))
        .collect::<Result<_, _>>()?;
    // Fewer weights than features: the rest are 0 (models trained on fewer features).
    if v.len() > sanko_search::PRIOR_FEATURES {
        return Err(format!("at most {} weights, got {}", sanko_search::PRIOR_FEATURES, v.len()));
    }
    let mut w = [0.0; sanko_search::PRIOR_FEATURES];
    w[..v.len()].copy_from_slice(&v);
    Ok(PriorWeights(w))
}

#[derive(Args, Debug, Clone)]
pub(crate) struct SelftestArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    /// Number of random positions.
    #[arg(long, value_name = "N", default_value_t = 200, help_heading = "Test")]
    pub(crate) positions: u64,
    /// Seed of the random positions.
    #[arg(long, value_name = "SEED", default_value_t = 0x00C0_FFEE, help_heading = "Test")]
    pub(crate) rng_seed: u64,
    /// Minimum length of the random move sequences (long ones keep big boards in reach).
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Test")]
    pub(crate) min_plies: u32,
    /// The oracle also uses no static knowledge (no pure-eye leaves, no region solver).
    #[arg(long, help_heading = "Test")]
    pub(crate) oracle_no_static: bool,
    #[command(flatten)]
    pub(crate) solver: SolverArgs,
    #[command(flatten)]
    pub(crate) output: OutputArgs,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct StaticcheckArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    /// Number of random positions.
    #[arg(long, value_name = "N", default_value_t = 200, help_heading = "Test")]
    pub(crate) positions: u64,
    /// Seed of the random positions.
    #[arg(long, value_name = "SEED", default_value_t = 0x00C0_FFEE, help_heading = "Test")]
    pub(crate) rng_seed: u64,
    #[command(flatten)]
    pub(crate) solver: SolverArgs,
    #[command(flatten)]
    pub(crate) output: OutputArgs,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct PskcheckArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    /// The moves to replay, comma-separated (Go coordinates, row-column digits or pass).
    #[arg(long, value_name = "MOVES", help_heading = "Position")]
    pub(crate) moves: String,
    #[command(flatten)]
    pub(crate) output: OutputArgs,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct BenchArgs {
    #[command(flatten)]
    pub(crate) board: BoardArgs,
    #[command(flatten)]
    pub(crate) position: PositionArgs,
    #[command(flatten)]
    pub(crate) solver: SolverArgs,
    #[command(flatten)]
    pub(crate) tables: TableArgs,
    /// Number of benchmark positions.
    #[arg(long, value_name = "N", default_value_t = 20, help_heading = "Benchmark")]
    pub(crate) bench_n: u64,
    /// Random legal stone moves played after --moves for each position.
    #[arg(long, value_name = "N", default_value_t = 6, help_heading = "Benchmark")]
    pub(crate) bench_plies: u32,
    /// Seed of the random moves.
    #[arg(long, value_name = "SEED", default_value_t = 0x00C0_FFEE, help_heading = "Benchmark")]
    pub(crate) rng_seed: u64,
    /// Node limit per position (0 = none).
    #[arg(long, value_name = "N", default_value_t = 20_000_000, help_heading = "Benchmark")]
    pub(crate) node_limit: u64,
    #[command(flatten)]
    pub(crate) output: OutputArgs,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    #[value(alias = "b")]
    Black,
    #[value(alias = "w")]
    White,
    None,
}

impl Side {
    pub(crate) const fn color(self) -> Option<Color> {
        match self {
            Self::Black => Some(Color::Black),
            Self::White => Some(Color::White),
            Self::None => None,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorWhen {
    Auto,
    Always,
    Never,
}

impl OutputArgs {
    /// Apply the colour choice and return whether to format for reading.
    pub(crate) fn pretty(self) -> bool {
        let choice = match self.color {
            ColorWhen::Auto => anstream::ColorChoice::Auto,
            ColorWhen::Always => anstream::ColorChoice::Always,
            ColorWhen::Never => anstream::ColorChoice::Never,
        };
        choice.write_global();
        !self.plain && std::io::stdout().is_terminal()
    }
}

/// Komi is a multiple of 0.5 (it is solved as twice its value, an integer).
pub(crate) fn parse_komi(s: &str) -> Result<f64, String> {
    let k: f64 = s.parse().map_err(|_| format!("not a number: {s}"))?;
    if !k.is_finite() || k.abs() > 1000.0 || (k * 2.0).fract() != 0.0 {
        return Err(format!("komi must be a multiple of 0.5, got {s}"));
    }
    Ok(k)
}
