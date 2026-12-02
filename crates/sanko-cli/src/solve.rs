//! Solving a position: the solve command, its reports and checkpoints.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::process::ExitCode;
use std::time::Instant;

use sanko_core::{HashHistory, Move, Point, Position};
use sanko_search::prior::DEFAULT_PRIOR_WEIGHTS;
use sanko_search::{CheckpointOptions, DfpnConfig, DfpnResult, InitialNumbers, ResumableResult, solve_dfpn};

use crate::args::{BoardArgs, CheckpointAction, CheckpointCmd, SolveOptions};
use crate::{
    EXIT_FAILED, EXIT_STOPPED, LONG_VERSION, SOURCE, TableBytes, VERSION, banner, color_name, fail, finish, komi_times_two, panel,
    position, rc, root_moves_line, solver_config, ui, with_tables,
};

pub(crate) fn solve_cmd(board: BoardArgs, a: &SolveOptions) -> ExitCode {
    let pretty = a.output.pretty();
    sanko_core::set_atari_dead(a.solver.atari_dead);
    finish(board, with_board!(board.rows, board.cols, solve_on(a, pretty)))
}

pub(crate) fn solve_on<const R: usize, const C: usize, const L: usize, const N: usize>(
    a: &SolveOptions,
    pretty: bool,
) -> Result<ExitCode, String> {
    let (moves, root, hist) = position::<R, C, L, N>(&a.position.moves)?;
    let mut cfg = with_tables(solver_config(&a.solver, R), &a.tables, N)?;
    cfg.komi_times_two = komi_times_two(a.position.komi);
    cfg.node_limit = a.node_limit;
    cfg.progress = a.progress;
    let live = pretty && std::io::stderr().is_terminal();
    let bytes = TableBytes::of::<N>(&cfg);
    if live {
        cfg.progress = true;
        cfg.on_progress = Some(panel::progress);
        cfg.on_message = Some(panel::message);
        panel::start(panel::Context {
            rows: R,
            cols: C,
            cells: (0..N).map(|i| root.board().at(Point::<R, C>::from_index_unchecked(i))).collect(),
            bytes,
        });
    }
    let table_bytes = bytes.unproven + bytes.proofs;
    if pretty {
        solve_header::<R, C, L, N>(a, &cfg, &root, &moves, table_bytes + bytes.static_cache);
    } else {
        banner();
        println!(
            "solving {R}x{C} komi={} (tt 2^{} buckets = {} MB, eps={}, prune_for={:?}, threads={}, vl_free={}, prior={}) ...",
            a.position.komi,
            cfg.tt_log_buckets,
            table_bytes >> 20,
            cfg.eps,
            cfg.prune_for,
            cfg.threads,
            cfg.vl_free_workers(),
            prior_label(&cfg),
        );
    }
    if let Some(path) = &a.dump_proofs {
        sanko_search::enable_proof_dump(path, a.dump_rate).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    let report = |r: &DfpnResult, el: f64| {
        if pretty {
            solve_report::<R, C, L, N>(a, &cfg, &root, &hist, r, el);
        } else {
            solve_plain::<R, C, L, N>(&root, &hist, r, el);
        }
    };
    // The seconds of the search, once its dump is flushed and its panel gone.
    let finished = |started: Instant| {
        sanko_search::flush_proof_dump();
        let el = started.elapsed().as_secs_f64();
        if live {
            panel::clear();
        }
        el
    };
    let ck = &a.checkpoints;
    let started = Instant::now();
    if ck.checkpoint.is_none() && ck.resume.is_none() && ck.stop_after.is_none() {
        let r = solve_dfpn::<R, C, L, N>(&moves, cfg);
        report(&r, finished(started));
        return Ok(ExitCode::SUCCESS);
    }
    // With checkpoints (see `CheckpointArgs`): the report, then the checkpoint lines.
    let opts = CheckpointOptions {
        write: ck.checkpoint.clone(),
        resume: ck.resume.clone(),
        every: Some(ck.checkpoint_every),
        stop_after: ck.stop_after,
        at_end: ck.snapshot_at_end,
        build: LONG_VERSION.to_string(),
        part_bytes: ck.snapshot_file_gib.map_or(0, |g| g << 30),
    };
    let rr = sanko_search::solve_dfpn_resumable::<R, C, L, N>(&moves, cfg, &opts);
    let el = finished(started);
    let rr = rr.map_err(|e| e.to_string())?;
    report(&rr.result, el);
    println!("{}", root_moves_line::<R, C>(&rr.root_moves));
    checkpoint_report(&opts, &rr, el);
    Ok(if rr.stopped && rr.snapshot_error.is_some() {
        ExitCode::from(EXIT_FAILED)
    } else if rr.stopped && opts.write.is_some() {
        ExitCode::from(EXIT_STOPPED)
    } else {
        ExitCode::SUCCESS
    })
}

/// The checkpoint lines after a solve's report (plain format in both modes).
pub(crate) fn checkpoint_report(opts: &CheckpointOptions, rr: &ResumableResult, el: f64) {
    if let (Some(p), Some((kept, cleared))) = (&rr.seeded_from, rr.komi_seed) {
        println!("checkpoint: seeded from {} at another komi ({kept} proofs kept, {cleared} cleared)", p.display());
    } else if let Some(p) = &rr.seeded_from {
        println!("checkpoint: seeded from {} (an earlier position of this game)", p.display());
    } else if let Some(p) = &opts.resume {
        println!(
            "checkpoint: resumed {} as segment {} (earlier segments: {} expansions, {:.1}s)",
            p.display(),
            rr.segment,
            rr.earlier_nodes,
            rr.earlier_seconds
        );
    }
    if let Some(p) = &opts.write {
        println!("checkpoint: {} snapshots written to {}", rr.snapshots, p.display());
    }
    if let Some(e) = &rr.snapshot_error {
        println!("checkpoint: the last snapshot failed: {e}");
    }
    if rr.stopped {
        println!("stopped: --stop-after reached before a result");
    }
    if rr.segment > 1 {
        println!(
            "total: {} expansions, {:.1}s over {} segments",
            rr.earlier_nodes + rr.result.stats.nodes,
            rr.earlier_seconds + el,
            rr.segment
        );
    }
}

/// A line of moves replayed from a position (see `follow`).
pub(crate) struct Line<const R: usize, const C: usize, const L: usize, const N: usize> {
    /// The position at the end.
    end: Position<R, C, L, N>,
    /// The last stone move.
    last: Option<Point<R, C>>,
    /// The moves played.
    moves: Vec<Move<R, C>>,
    /// Every move code was legal.
    legal: bool,
}

/// Replay move codes from `root`, up to the first illegal one.
pub(crate) fn follow<const R: usize, const C: usize, const L: usize, const N: usize>(
    root: &Position<R, C, L, N>,
    hist: &HashHistory,
    codes: &[usize],
) -> Line<R, C, L, N> {
    let mut line = Line { end: root.clone(), last: None, moves: Vec::new(), legal: true };
    let mut hist = hist.clone();
    for &code in codes {
        let Some(m) = Move::<R, C>::decode(code) else { break };
        if line.end.play(m, &mut hist).is_err() {
            line.legal = false;
            break;
        }
        if let Move::Stone(p) = m {
            line.last = Some(p);
        }
        line.moves.push(m);
    }
    line
}

pub(crate) fn solve_plain<const R: usize, const C: usize, const L: usize, const N: usize>(
    root: &Position<R, C, L, N>,
    hist: &HashHistory,
    r: &DfpnResult,
    el: f64,
) {
    if !r.pv.is_empty() {
        let Line { end, moves, legal, .. } = follow(root, hist, &r.pv);
        let mut text: Vec<String> = moves.iter().map(|&m| rc(m)).collect();
        if !legal {
            text.push("(illegal!)".to_string());
        }
        println!("pv ({} plies): {}", text.len(), text.join(" "));
        println!("pv end: {end:?}");
    }
    if let Some(m) = r.root_move.and_then(Move::<R, C>::decode) {
        println!("root winning move: {}", rc(m));
    }
    let s = &r.stats;
    println!(
        "winner: {:?}   nodes: {}   children: {}   elapsed: {:.3}s   nodes/s: {:.0}",
        r.winner,
        s.nodes,
        s.children,
        el,
        s.nodes as f64 / el.max(1e-9)
    );
    println!(
        "leaves: terminal={} static={}   tt: probes={} hits={}   max_ply={}   sym_merged={}",
        s.terminal_leaves, s.static_leaves, s.tt_probes, s.tt_hits, s.max_ply, s.sym_merged
    );
    println!(
        "ghi: proofs_stored={} reused={}  reject target={} bloom={}  twin hits={} stores={} frame-rejects={}  psk_exclusions={}",
        s.proofs_stored,
        s.reuse_checked,
        s.reject_target,
        s.reject_bloom,
        s.twin_hits,
        s.twin_stores,
        s.twin_frame_rejects,
        s.psk_exclusions
    );
    println!(
        "static: rejected (superko-unsafe on path)={}  transfers rejected by territory={}  territory-pruned moves={}",
        s.static_rejects, s.reject_terr, s.terr_pruned
    );
    println!("128-bit proof check: mismatches={}  proofs with one target: {}", s.check_mismatch, s.proofs_with_target);
    let p = s.path_specific;
    println!(
        "path-specific proofs: two-targets={}  symmetry-merge={}  from-table={}  alternates: twin-child={}  base-taken={}  stored={} reused={}",
        p[0], p[1], p[2], s.alt_twin_child, s.alt_base_taken, s.alt_stores, s.alt_hits
    );
    println!("simulation: attempts={} successes={} nodes={}", s.sim_attempts, s.sim_successes, s.sim_nodes);
    println!(
        "closed-region solver leaves: {}  failures [unused, too big, <2 pure eyes, local loss]: [0, {}, {}, {}]",
        s.region_leaves, s.region_too_big, s.region_no_eyes, s.region_lost
    );
    println!(
        "first-visit expansions: {} of {} ({:.2}x revisit factor)",
        s.fresh,
        s.nodes,
        s.nodes as f64 / s.fresh.max(1) as f64
    );
}

// One-line summaries of the solver options, for the pretty headers.

/// The static and local knowledge in use, one entry per component.
pub(crate) fn knowledge_parts(cfg: &DfpnConfig) -> Vec<String> {
    let mut parts = vec!["pure-eye life and territory".to_string()];
    if let Some(r) = cfg.regions {
        parts.push(if r.interior > 0 {
            format!("closed regions, interior moves up to {} points", r.interior)
        } else {
            "closed regions".to_string()
        });
    }
    match cfg.initial {
        InitialNumbers::Learned { weights, scale } => {
            let which = if weights == DEFAULT_PRIOR_WEIGHTS { "built-in" } else { "custom" };
            parts.push(format!("learned prior ({which} weights, scale {scale})"));
        }
        InitialNumbers::EyeSpace(e) if e.threshold > 0 => {
            let mut prior = format!("eye prior T={}", e.threshold);
            if e.area {
                prior.push_str(", area");
            }
            if e.weight > 0 {
                let _ = write!(prior, ", weight {}", e.weight);
            }
            if e.komi {
                prior.push_str(", komi-aware");
            }
            parts.push(prior);
        }
        InitialNumbers::EyeSpace(_) | InitialNumbers::Flat => {}
    }
    parts
}

/// The source of the initial numbers, for the plain banner.
pub(crate) fn prior_label(cfg: &DfpnConfig) -> String {
    match cfg.initial {
        InitialNumbers::Learned { weights, scale } if weights == DEFAULT_PRIOR_WEIGHTS => format!("learned(scale {scale})"),
        InitialNumbers::Learned { scale, .. } => format!("learned(custom weights, scale {scale})"),
        InitialNumbers::EyeSpace(_) | InitialNumbers::Flat => "eye".to_string(),
    }
}

/// The knowledge in use on one line, for the solver summaries.
pub(crate) fn knowledge_text(cfg: &DfpnConfig) -> String {
    knowledge_parts(cfg).join(" · ")
}

pub(crate) fn pruning_text(cfg: &DfpnConfig) -> String {
    match cfg.prune_for {
        None => "none (both sides searched in full)".to_string(),
        Some(c) => {
            let mut t = format!("{}: no own eye fills or moves in own territory", color_name(c));
            if cfg.keep_tempo {
                t.push_str(", one tempo move kept");
            }
            t
        }
    }
}

/// Pruning in a few words, for the one-line solver summaries.
pub(crate) fn pruning_short(cfg: &DfpnConfig) -> String {
    match cfg.prune_for {
        None => "no pruning".to_string(),
        Some(c) => format!("pruned for {}{}", color_name(c), if cfg.keep_tempo { " (tempo kept)" } else { "" }),
    }
}

pub(crate) fn search_text(cfg: &DfpnConfig, bytes: u64) -> String {
    let mut t = format!(
        "df-pn · ε {} · {} thread{} · tables {}",
        cfg.eps,
        cfg.threads,
        if cfg.threads == 1 { "" } else { "s" },
        ui::bytes(bytes)
    );
    if cfg.exact_only {
        t.push_str(" · no proof transfer (exact only)");
    }
    if !cfg.virtual_loss && cfg.threads > 1 {
        t.push_str(" · no virtual loss");
    }
    t
}

pub(crate) fn solve_header<const R: usize, const C: usize, const L: usize, const N: usize>(
    a: &SolveOptions,
    cfg: &DfpnConfig,
    root: &Position<R, C, L, N>,
    moves: &[Move<R, C>],
    bytes: u64,
) {
    ui::header("solve", VERSION, SOURCE);
    ui::row("Command", ui::paint(ui::DIM, std::env::args().skip(1).collect::<Vec<_>>().join(" ")));
    ui::row(
        "Position",
        format!("{R}×{C} · {} to move · komi {}", color_name(root.to_move()), a.position.komi),
    );
    ui::row(
        "Moves",
        if moves.is_empty() {
            ui::paint(ui::DIM, "none (empty board)")
        } else {
            format!("{}  {}", ui::move_list(moves, 18), ui::paint(ui::DIM, format!("({} moves)", moves.len())))
        },
    );
    ui::row("Search", search_text(cfg, bytes));
    ui::row_lines("Knowledge", &knowledge_parts(cfg));
    ui::row("Pruning", pruning_text(cfg));
    if a.solver.atari_dead {
        ui::row("Rules", ui::paint(ui::WARN, "MIGOS one-liberty convention (not positional-superko Go)"));
    }
    anstream::println!();
}

pub(crate) fn solve_report<const R: usize, const C: usize, const L: usize, const N: usize>(
    a: &SolveOptions,
    cfg: &DfpnConfig,
    root: &Position<R, C, L, N>,
    hist: &HashHistory,
    r: &DfpnResult,
    el: f64,
) {
    let s = &r.stats;
    if let Some(w) = r.winner {
        anstream::println!(
            "  {}  {}   {}",
            ui::paint(ui::GOOD, ui::stone(w)),
            ui::paint(ui::GOOD, format!("{} wins", color_name(w))),
            ui::paint(ui::DIM, format!("at komi {} · proved in {}", a.position.komi, ui::duration(el)))
        );
        if cfg.prune_for.is_some() {
            anstream::println!(
                "     {}",
                ui::paint(ui::DIM, "valid under pruning: only the winner's own moves were skipped")
            );
        }
    } else {
        let why = if cfg.node_limit > 0 && s.nodes >= cfg.node_limit {
            format!("stopped at the node limit of {} expansions", ui::grouped(cfg.node_limit))
        } else if let Some(c) = cfg.prune_for {
            format!(
                "no proof that {} wins; with --prune-for {} only a win for {} is reported",
                color_name(c),
                color_name(c).to_lowercase(),
                color_name(c)
            )
        } else {
            "the search gave up without a result".to_string()
        };
        anstream::println!("  {}  {}   {}", ui::paint(ui::WARN, "?"), ui::paint(ui::WARN, "Unknown"), ui::paint(ui::DIM, why));
    }
    anstream::println!();
    if s.nodes == 0 {
        anstream::println!(
            "  {}",
            ui::paint(ui::DIM, "decided at the root by the rules or static knowledge, without search")
        );
        anstream::println!();
        ui::board(root, None, &[]);
        anstream::println!();
        return;
    }
    if let Some(m) = r.root_move.and_then(Move::<R, C>::decode) {
        ui::row("First move", ui::paint(ui::LABEL, ui::move_name(m)));
    }
    let Line { end, last, moves: line, legal } = follow(root, hist, &r.pv);
    if !legal {
        ui::row("Proof line", ui::paint(ui::WARN, "illegal move in the proof line"));
    }
    if line.is_empty() {
        ui::board(root, None, &[]);
    } else {
        ui::row(
            "Proof line",
            format!("{}  {}", ui::move_list(&line, 24), ui::paint(ui::DIM, format!("({} plies)", line.len()))),
        );
        anstream::println!();
        anstream::println!("  {}", ui::paint(ui::DIM, "after the proof line:"));
        ui::board(&end, last, &[]);
    }
    anstream::println!();
    ui::row(
        "Effort",
        format!(
            "{} expansions · {}/s · revisit ×{:.2} · depth {}",
            ui::grouped(s.nodes),
            ui::compact(s.nodes as f64 / el.max(1e-9)),
            s.nodes as f64 / s.fresh.max(1) as f64,
            s.max_ply
        ),
    );
    ui::row(
        "Proofs",
        format!(
            "{} stored · {} transferred, {} path-specific",
            ui::grouped(s.proofs_stored),
            ui::grouped(s.reuse_checked),
            ui::grouped(s.twin_hits)
        ),
    );
    ui::row(
        "Rejected",
        format!(
            "{} by target · {} by Bloom · {} by territory · {} mirror frame",
            ui::grouped(s.reject_target),
            ui::grouped(s.reject_bloom),
            ui::grouped(s.reject_terr),
            ui::grouped(s.twin_frame_rejects)
        ),
    );
    ui::row(
        "Leaves",
        format!(
            "{} terminal · {} static · {} closed-region · {} superko exclusions",
            ui::grouped(s.terminal_leaves),
            ui::grouped(s.static_leaves),
            ui::grouped(s.region_leaves),
            ui::grouped(s.psk_exclusions)
        ),
    );
    ui::row(
        "Integrity",
        format!("{} proof entries rejected by the second hash", ui::grouped(s.check_mismatch)),
    );
    anstream::println!();
}

/// `sanko checkpoint`: inspect a checkpoint.
pub(crate) fn checkpoint_cmd(c: &CheckpointCmd) -> ExitCode {
    match &c.action {
        CheckpointAction::Info { path } => match sanko_search::read_checkpoint_header(path) {
            Ok(h) => {
                print!("{h}");
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e.to_string()),
        },
    }
}
