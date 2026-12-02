//! The validation and benchmark commands: selftest, staticcheck, pskcheck
//! and bench.

use std::io::IsTerminal;
use std::process::ExitCode;
use std::time::Instant;

use sanko_core::{Color, HashHistory, Move, Point, Position, Rng};
use sanko_search::{DfpnConfig, RegionConfig, solve_dfpn};

use crate::args::{BenchArgs, PskcheckArgs, SelftestArgs, StaticcheckArgs};
use crate::solve::{knowledge_text, pruning_short};
use crate::{
    EXIT_FAILED, SELFTEST_TABLES, SOURCE, STATICCHECK_TABLES, VERSION, banner, color_name, finish, komi_times_two, legal_stones,
    position, rc, rc_list, solver_config, ui, unsupported, with_table_logs, with_tables,
};

/// Print a pass/fail summary line.
pub(crate) fn verdict(ok: bool, summary: &str) {
    if ok {
        anstream::println!("  {}  {summary}", ui::paint(ui::GOOD, "✔ passed"));
    } else {
        anstream::println!("  {}  {summary}", ui::paint(ui::BAD, "✘ failed"));
    }
    anstream::println!();
}

// ---------------------------------------------------------------------------
// selftest

pub(crate) fn selftest_cmd(a: &SelftestArgs) -> ExitCode {
    let pretty = a.output.pretty();
    sanko_core::set_atari_dead(a.solver.atari_dead);
    if !pretty {
        banner();
    }
    match with_board!(a.board.rows, a.board.cols, selftest_on(a, pretty)) {
        Some(true) => ExitCode::SUCCESS,
        Some(false) => ExitCode::from(EXIT_FAILED),
        None => unsupported(a.board),
    }
}

pub(crate) fn selftest_on<const R: usize, const C: usize, const L: usize, const N: usize>(a: &SelftestArgs, pretty: bool) -> bool {
    let n = a.positions;
    let base0 = with_table_logs(solver_config(&a.solver, R), SELFTEST_TABLES);
    if pretty {
        ui::header("selftest", VERSION, SOURCE);
        ui::row(
            "Positions",
            format!("{n} random positions on {R}×{C} · seed {} · at least {} plies", a.rng_seed, a.min_plies),
        );
        ui::row("Solver", format!("{} · {}", knowledge_text(&base0), pruning_short(&base0)));
        ui::row(
            "Oracle",
            if a.oracle_no_static { "exact-path reuse only, no static knowledge" } else { "exact-path reuse only" },
        );
        anstream::println!();
    }
    let live = pretty && std::io::stderr().is_terminal();
    let mut rng = Rng::new(a.rng_seed);
    let mut mismatches = 0u64;
    let mut solved = 0u64;
    let started = Instant::now();
    for i in 0..n {
        // Random legal prefix (stones mostly, an occasional pass). Long
        // prefixes keep big-board positions within the oracle's reach.
        let mut pos: Position<R, C, L, N> = Position::new();
        let mut hist = HashHistory::new();
        hist.push(pos.board().key());
        let min = a.min_plies.min(N as u32);
        let len = min + rng.next_below((N as u32) + 4 - min);
        let mut moves: Vec<Move<R, C>> = Vec::new();
        for _ in 0..len {
            let mut legal = legal_stones(&pos, &hist);
            if legal.is_empty() || (rng.next_below(10) == 0 && moves.len() as u32 >= min) {
                legal.push(Move::Pass);
            }
            let mv = legal[rng.next_below(legal.len() as u32) as usize];
            if pos.play(mv, &mut hist).is_err() {
                break;
            }
            moves.push(mv);
            if pos.is_terminal() || pos.consecutive_passes() > 0 {
                break;
            }
        }
        if pos.is_terminal() {
            continue;
        }
        let k2 = 2 * (rng.next_below(N as u32 + 1) as i32 - (N as i32) / 2) + 1;
        let base = DfpnConfig { komi_times_two: k2, node_limit: 20_000_000, progress: false, ..base0 };
        let full = solve_dfpn::<R, C, L, N>(&moves, base);
        let oracle = solve_dfpn::<R, C, L, N>(&moves, DfpnConfig { no_static: a.oracle_no_static, ..base.oracle() });
        if let (Some(x), Some(y)) = (full.winner, oracle.winner) {
            solved += 1;
            if x != y {
                mismatches += 1;
                if pretty {
                    ui::clear_status();
                    anstream::println!(
                        "  {}  position #{i}: komi {}, moves {}: solver says {}, oracle says {}",
                        ui::paint(ui::BAD, "✘ mismatch"),
                        f64::from(k2) / 2.0,
                        ui::move_list(&moves, 60),
                        color_name(x),
                        color_name(y)
                    );
                } else {
                    println!("MISMATCH #{i}: komi2={k2} moves={} full={:?} exact={:?}", rc_list(&moves), full.winner, oracle.winner);
                }
            }
        }
        if live {
            ui::status(&format!(
                "{}/{n} positions · {solved} compared · {mismatches} mismatches · {}",
                i + 1,
                ui::duration(started.elapsed().as_secs_f64())
            ));
        } else if !pretty && (i + 1) % 25 == 0 {
            println!(
                "[selftest {R}x{C}] {}/{n} positions, {solved} compared, {mismatches} mismatches, {:.1}s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }
    if pretty {
        ui::clear_status();
        verdict(
            mismatches == 0,
            &format!(
                "{n} positions · {solved} compared · {mismatches} mismatches · {}",
                ui::duration(started.elapsed().as_secs_f64())
            ),
        );
    } else {
        println!("[selftest {R}x{C}] done: {solved} compared, {mismatches} mismatches");
    }
    mismatches == 0
}

// ---------------------------------------------------------------------------
// staticcheck

pub(crate) fn staticcheck_cmd(a: &StaticcheckArgs) -> ExitCode {
    let pretty = a.output.pretty();
    sanko_core::set_atari_dead(a.solver.atari_dead);
    if !pretty {
        banner();
    }
    match with_board!(a.board.rows, a.board.cols, staticcheck_on(a, pretty)) {
        Some(true) => ExitCode::SUCCESS,
        Some(false) => ExitCode::from(EXIT_FAILED),
        None => unsupported(a.board),
    }
}

pub(crate) fn staticcheck_on<const R: usize, const C: usize, const L: usize, const N: usize>(
    a: &StaticcheckArgs,
    pretty: bool,
) -> bool {
    let n = a.positions;
    let base0 = DfpnConfig { node_limit: 30_000_000, ..with_table_logs(solver_config(&a.solver, R), STATICCHECK_TABLES) };
    // The solver always uses the closed-region solver here (the oracle never does).
    let with_regions =
        DfpnConfig { regions: Some(RegionConfig { interior: a.solver.region_interior, ..RegionConfig::default() }), ..base0 };
    if pretty {
        ui::header("staticcheck", VERSION, SOURCE);
        ui::row("Positions", format!("{n} random positions on {R}×{C} · seed {}", a.rng_seed));
        ui::row(
            "Solver",
            format!("{} · {}", knowledge_text(&with_regions), pruning_short(&base0)),
        );
        ui::row("Oracle", "exact-path reuse only, no static knowledge");
        anstream::println!();
    }
    let live = pretty && std::io::stderr().is_terminal();
    let mut rng = Rng::new(a.rng_seed);
    let (mut probes, mut agreed, mut unknown, mut bad) = (0u64, 0u64, 0u64, 0u64);
    let started = Instant::now();
    for i in 0..n {
        let mut pos: Position<R, C, L, N> = Position::new();
        let mut hist = HashHistory::new();
        hist.push(pos.board().key());
        let len = rng.next_below(2 * N as u32 + 2);
        let mut moves: Vec<Move<R, C>> = Vec::new();
        let mut cap = [0u64; 2];
        for _ in 0..len {
            let mut legal = legal_stones(&pos, &hist);
            if legal.is_empty() || rng.next_below(12) == 0 {
                legal.push(Move::Pass);
            }
            let mv = legal[rng.next_below(legal.len() as u32) as usize];
            let player = pos.to_move();
            let Ok(undo) = pos.play(mv, &mut hist) else { break };
            cap[player.opponent() as usize] |= undo.captures.bits();
            moves.push(mv);
            if pos.consecutive_passes() > 0 {
                break;
            }
        }
        if pos.is_terminal() {
            continue;
        }
        let analysis = sanko_core::pure_eye_analysis(pos.board());
        let points = N as i32;
        let mut cases: Vec<(Color, i32, &str)> = Vec::new();
        for color in [Color::Black, Color::White] {
            let (alive, terr) = match color {
                Color::Black => (analysis.black_alive, analysis.black_territory),
                Color::White => (analysis.white_alive, analysis.white_territory),
            };
            let s = (alive.count() + terr.count()) as i32;
            if s == 0 || cap[color as usize] & terr.bits() != 0 {
                continue;
            }
            let k2 = match color {
                Color::Black => 4 * s - 2 * points - 1,
                Color::White => 2 * points - 4 * s + 1,
            };
            cases.push((color, k2, "static"));
        }
        if !analysis.black_alive.is_empty() {
            cases.push((Color::Black, 2 * points - 1, "kill-all"));
        }
        for (color, k2, kind) in cases {
            let full = solve_dfpn::<R, C, L, N>(&moves, DfpnConfig { komi_times_two: k2, ..with_regions });
            let oracle =
                solve_dfpn::<R, C, L, N>(&moves, DfpnConfig { komi_times_two: k2, no_static: true, ..base0.oracle() });
            probes += 1;
            match (full.winner, oracle.winner) {
                (_, None) | (None, _) => unknown += 1,
                (Some(x), Some(y)) if x == y => agreed += 1,
                (Some(x), Some(y)) => {
                    bad += 1;
                    if pretty {
                        ui::clear_status();
                        anstream::println!(
                            "  {}  position #{i} ({kind} probe for {}): komi {}, moves {}: solver says {}, oracle says {}",
                            ui::paint(ui::BAD, "✘ counterexample"),
                            color_name(color),
                            f64::from(k2) / 2.0,
                            ui::move_list(&moves, 60),
                            color_name(x),
                            color_name(y)
                        );
                        ui::board(&pos, None, &[]);
                    } else {
                        println!(
                            "COUNTEREXAMPLE #{i} ({kind}, claimed {color:?}): komi2={k2} full={x:?} oracle={y:?} moves={}\n{pos:?}",
                            rc_list(&moves)
                        );
                    }
                }
            }
            if kind == "static" && full.winner.is_some() && full.winner != Some(color) {
                if pretty {
                    ui::clear_status();
                    anstream::println!(
                        "  {}  position #{i}: the static rule said {} but the solver says {}",
                        ui::paint(ui::WARN, "note"),
                        color_name(color),
                        color_name(full.winner.unwrap_or(Color::White))
                    );
                } else {
                    println!("NOTE #{i}: static said {color:?} but full solver says {:?}", full.winner);
                }
            }
        }
        if live {
            ui::status(&format!(
                "{}/{n} positions · {probes} probes · {agreed} agreed · {unknown} unknown · {bad} counterexamples · {}",
                i + 1,
                ui::duration(started.elapsed().as_secs_f64())
            ));
        } else if !pretty && (i + 1) % 50 == 0 {
            println!(
                "[staticcheck {R}x{C}] {}/{n} positions, {probes} probes, {agreed} agreed, {unknown} unknown, {bad} counterexamples, {:.1}s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }
    if pretty {
        ui::clear_status();
        verdict(
            bad == 0,
            &format!(
                "{probes} probes · {agreed} agreed · {unknown} unknown · {bad} counterexamples · {}",
                ui::duration(started.elapsed().as_secs_f64())
            ),
        );
    } else {
        println!("[staticcheck {R}x{C}] done: {probes} probes, {agreed} agreed, {unknown} unknown, {bad} counterexamples");
    }
    bad == 0
}

// ---------------------------------------------------------------------------
// pskcheck

pub(crate) fn pskcheck_cmd(a: &PskcheckArgs) -> ExitCode {
    let pretty = a.output.pretty();
    if !pretty {
        banner();
    }
    finish(a.board, with_board!(a.board.rows, a.board.cols, pskcheck_on(a, pretty)))
}

/// Replay the moves. At every position, list the stone moves that positional
/// superko forbids but basic ko would allow (they do not recreate the board
/// from just before the opponent's last move).
pub(crate) fn pskcheck_on<const R: usize, const C: usize, const L: usize, const N: usize>(
    a: &PskcheckArgs,
    pretty: bool,
) -> Result<ExitCode, String> {
    let (moves, _, _) = position::<R, C, L, N>(&a.moves)?;
    if pretty {
        ui::header("pskcheck", VERSION, SOURCE);
        ui::row(
            "Moves",
            format!("{}  {}", ui::move_list(&moves, 40), ui::paint(ui::DIM, format!("({} moves)", moves.len()))),
        );
        anstream::println!();
    }
    let mut pos: Position<R, C, L, N> = Position::new();
    let mut hist = HashHistory::new();
    hist.push(pos.board().key());
    let mut boards: Vec<u128> = vec![pos.board().key()];
    let mut last = None;
    let mut found = 0;
    for (ply, &m) in moves.iter().enumerate() {
        let before_opp = if boards.len() >= 2 { Some(boards[boards.len() - 2]) } else { None };
        let mut only_psk = Vec::new();
        for k in 0..N {
            let p = Point::<R, C>::from_index_unchecked(k);
            if let Some(h) = pos.board_key_after(p)
                && hist.contains(h)
                && Some(h) != before_opp
            {
                only_psk.push(p);
            }
        }
        if !only_psk.is_empty() {
            found += 1;
            if pretty {
                let names: Vec<String> = only_psk.iter().map(|&p| ui::coord(p)).collect();
                anstream::println!(
                    "  {}  {} to move · superko forbids {} {}",
                    ui::paint(ui::LABEL, format!("Move {:>3}", ply + 1)),
                    color_name(pos.to_move()),
                    ui::paint(ui::BAD, names.join(" ")),
                    ui::paint(ui::DIM, "(basic ko would allow it)")
                );
                ui::board(&pos, last, &only_psk);
                anstream::println!();
            } else {
                let names: Vec<String> = only_psk.iter().map(|&p| rc(Move::Stone(p))).collect();
                println!("ply {ply} ({:?} to move): superko-only exclusions: {}", pos.to_move(), names.join(" "));
                println!("{pos:?}");
            }
        }
        pos.play(m, &mut hist).expect("checked by replay");
        if let Move::Stone(p) = m {
            boards.push(pos.board().key());
            last = Some(p);
        }
    }
    if pretty {
        if found == 0 {
            anstream::println!("  {}", ui::paint(ui::GOOD, "No move along the line is forbidden by superko alone."));
            anstream::println!();
        }
        anstream::println!("  {}", ui::paint(ui::DIM, "final position:"));
        ui::board(&pos, last, &[]);
        anstream::println!();
    } else {
        println!("final: {pos:?}");
    }
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// bench

pub(crate) fn bench_cmd(a: &BenchArgs) -> ExitCode {
    let pretty = a.output.pretty();
    sanko_core::set_atari_dead(a.solver.atari_dead);
    if !pretty {
        banner();
    }
    finish(a.board, with_board!(a.board.rows, a.board.cols, bench_on(a, pretty)))
}

pub(crate) fn bench_on<const R: usize, const C: usize, const L: usize, const N: usize>(a: &BenchArgs, pretty: bool) -> Result<ExitCode, String> {
    let (prefix, root, root_hist) = position::<R, C, L, N>(&a.position.moves)?;
    let cfg = DfpnConfig {
        komi_times_two: komi_times_two(a.position.komi),
        node_limit: a.node_limit,
        progress: false,
        ..with_tables(solver_config(&a.solver, R), &a.tables, N)?
    };
    if pretty {
        ui::header("bench", VERSION, SOURCE);
        ui::row(
            "Suite",
            format!(
                "{} positions on {R}×{C} · {} random plies after {} · seed {} · komi {}",
                a.bench_n,
                a.bench_plies,
                if prefix.is_empty() { "the empty board".to_string() } else { ui::move_list(&prefix, 12) },
                a.rng_seed,
                a.position.komi
            ),
        );
        ui::row("Solver", format!("{} · {}", knowledge_text(&cfg), pruning_short(&cfg)));
        anstream::println!();
        anstream::println!(
            "  {}",
            ui::paint(ui::LABEL, format!("{:>4}  {:<8} {:>14} {:>12}   moves", "#", "winner", "expansions", "time"))
        );
    }
    let live = pretty && std::io::stderr().is_terminal();
    let mut rng = Rng::new(a.rng_seed);
    let (mut solved, mut total_nodes, mut total_secs) = (0u64, 0u64, 0.0f64);
    for i in 0..a.bench_n {
        let mut pos = root.clone();
        let mut hist = root_hist.clone();
        let mut moves = prefix.clone();
        for _ in 0..a.bench_plies {
            let legal = legal_stones(&pos, &hist);
            if legal.is_empty() {
                break;
            }
            let mv = legal[rng.next_below(legal.len() as u32) as usize];
            pos.play(mv, &mut hist).expect("legal");
            moves.push(mv);
        }
        if live {
            ui::status(&format!("solving position {} of {} …", i + 1, a.bench_n));
        }
        let started = Instant::now();
        let r = solve_dfpn::<R, C, L, N>(&moves, cfg);
        let secs = started.elapsed().as_secs_f64();
        // Finished below the cap (a win against the pruned side is reported
        // as `None` but is still a finished search).
        let ok = r.winner.is_some() || cfg.node_limit == 0 || r.stats.nodes < cfg.node_limit;
        if ok {
            solved += 1;
            total_nodes += r.stats.nodes;
            total_secs += secs;
        }
        if pretty {
            ui::clear_status();
            let winner = match r.winner {
                Some(w) => ui::paint(ui::GOOD, format!("{:<8}", color_name(w))),
                None if ok => ui::paint(ui::DIM, format!("{:<8}", "unknown")),
                None => ui::paint(ui::WARN, format!("{:<8}", "limit")),
            };
            anstream::println!(
                "  {i:>4}  {winner} {:>14} {:>12}   {}",
                ui::grouped(r.stats.nodes),
                ui::duration(secs),
                ui::paint(ui::DIM, ui::move_list(&moves[prefix.len()..], 12))
            );
        } else {
            println!(
                "bench #{i}: winner={:?} nodes={} secs={secs:.2} moves={}",
                r.winner,
                r.stats.nodes,
                rc_list(&moves)
            );
        }
    }
    if pretty {
        anstream::println!();
        ui::row(
            "Total",
            format!("{solved}/{} finished · {} expansions · {}", a.bench_n, ui::grouped(total_nodes), ui::duration(total_secs)),
        );
        anstream::println!();
    } else {
        println!("bench total: solved={solved}/{} nodes={total_nodes} secs={total_secs:.1}", a.bench_n);
    }
    Ok(ExitCode::SUCCESS)
}
