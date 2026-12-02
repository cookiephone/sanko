use super::drivers::search;
use super::*;
use crate::pntt::Layout;

/// The 1×5 mirror pair of `tests/dfpn.rs` (komi -2.5) on ONE table: after
/// one game is solved, every prefix of the other game is solved on the same
/// table and must agree with a fresh exact-only solve. The second search
/// meets the first game's path-specific proofs under the same twin keys
/// (mirror-image boards, the same board set) and must reject them by frame.
/// Separate solves cannot exercise this.
#[test]
fn mirror_endpoints_on_a_shared_table() {
    let line = |s: &str| -> Vec<Move<1, 5>> {
        s.split_whitespace()
            .map(|t| if t == "P" { Move::Pass } else { Move::Stone(Point::<1, 5>::new(0, t.parse().unwrap()).unwrap()) })
            .collect()
    };
    let a = line("1 P 0 2 0 1 P 0 3 2 P 4 P 3");
    let b = line("3 2 P 4 P 3 1 P 0 2 0 1 P 0");
    let cfg = DfpnConfig {
        komi_times_two: -5,
        tt_log_buckets: 16,
        proof_buckets: 1 << 15,
        static_cache_log_slots: 16,
        ..DfpnConfig::default()
    };
    let oracle = DfpnConfig { no_static: true, ..cfg.oracle() };
    let mut frame_rejects = 0;
    for (first, second) in [(&a, &b), (&b, &a)] {
        for k in 1..=second.len() {
            let tt = PnTable::new(cfg.tt_log_buckets, cfg.proof_buckets as usize, Layout::Narrow, 1);
            let sc = StaticCache::new(cfg.static_cache_log_slots, 1);
            search::<1, 5, 1, 5>(first, &tt, &sc, cfg, &Shared::new(1), None);
            let r = search::<1, 5, 1, 5>(&second[..k], &tt, &sc, cfg, &Shared::new(1), None);
            let want = solve_dfpn::<1, 5, 1, 5>(&second[..k], oracle).winner;
            assert_eq!(r.winner, want, "shared table, prefix of length {k}");
            frame_rejects += r.stats.twin_frame_rejects;
        }
    }
    assert!(frame_rejects > 0, "the second game should meet mirrored twin proofs");
}

/// A random game of up to `plies` moves (single passes allowed, never two in a row).
fn random_line<const R: usize, const C: usize, const L: usize, const N: usize>(
    rng: &mut sanko_core::Rng,
    plies: u32,
) -> Vec<Move<R, C>> {
    let mut pos: Position<R, C, L, N> = Position::new();
    let mut hist = HashHistory::new();
    hist.push(pos.board().key());
    let mut moves = Vec::new();
    for _ in 0..plies {
        let mut legal: Vec<Move<R, C>> = (0..N)
            .map(|k| Move::Stone(Point::<R, C>::from_index_unchecked(k)))
            .filter(|&m| pos.legal(m, &hist))
            .collect();
        if pos.consecutive_passes() == 0 && (legal.is_empty() || rng.next_below(4) == 0) {
            legal.push(Move::Pass);
        }
        if legal.is_empty() {
            break;
        }
        let mv = legal[rng.next_below(legal.len() as u32) as usize];
        pos.play(mv, &mut hist).unwrap();
        moves.push(mv);
    }
    moves
}

/// Every prefix of random games, solved one after another on ONE table (so
/// proofs stored under one history meet the others, mirror images included),
/// agrees with a fresh exact-only solve without static knowledge.
fn shared_table_check<const R: usize, const C: usize, const L: usize, const N: usize>(
    seed: u64,
    games: usize,
    plies: u32,
    komis: &[i32],
) -> (u64, u64) {
    let mut rng = sanko_core::Rng::new(seed);
    let (mut compared, mut rejects) = (0, 0);
    for &k2 in komis {
        let cfg = DfpnConfig {
            komi_times_two: k2,
            tt_log_buckets: 16,
            proof_buckets: 1 << 15,
            static_cache_log_slots: 16,
            regions: Some(RegionConfig::default()),
            node_limit: 2_000_000,
            ..DfpnConfig::default()
        };
        let oracle = DfpnConfig { no_static: true, ..cfg.oracle() };
        let tt = PnTable::new(cfg.tt_log_buckets, cfg.proof_buckets as usize, Layout::Narrow, 1);
        let sc = StaticCache::new(cfg.static_cache_log_slots, 1);
        for _ in 0..games {
            let line = random_line::<R, C, L, N>(&mut rng, plies);
            for n in 0..=line.len() {
                let r = search::<R, C, L, N>(&line[..n], &tt, &sc, cfg, &Shared::new(1), None);
                rejects += r.stats.twin_frame_rejects;
                let want = solve_dfpn::<R, C, L, N>(&line[..n], oracle).winner;
                if let (Some(x), Some(y)) = (r.winner, want) {
                    assert_eq!(x, y, "{R}x{C} komi2={k2} prefix {n} of {line:?}");
                    compared += 1;
                }
            }
        }
    }
    (compared, rejects)
}

/// Minimax under positional superko with an exact memo. A game state is the raw
/// board, the side to move, the pass count and the set of earlier boards (board
/// hashes are exact on these boards), so the memo needs no canonical frame, no
/// twin keys and no transfer test. It shares only the rules engine and the
/// scoring with the solver, so it cannot share a bug in the table logic (unlike
/// the exact-only oracle, which reuses path-specific proofs through the same probe).
struct BruteForce {
    memo: std::collections::HashMap<(u64, Color, u8, Vec<u64>), bool>,
    /// Boards of the game so far (the current one last).
    boards: Vec<u64>,
    budget: u64,
}

impl BruteForce {
    /// Does the side to move win? `None` once the budget of expansions is used up.
    fn wins<const R: usize, const C: usize, const L: usize, const N: usize>(
        &mut self,
        pos: &mut Position<R, C, L, N>,
        hist: &mut HashHistory,
        komi_times_two: i32,
    ) -> Option<bool> {
        if pos.is_terminal() {
            let w = winner_at_end(pos, komi_times_two);
            return Some(w == pos.to_move());
        }
        let mut set = self.boards.clone();
        set.sort_unstable();
        let key = (pos.board().hash(), pos.to_move(), pos.consecutive_passes(), set);
        if let Some(&win) = self.memo.get(&key) {
            return Some(win);
        }
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        let mut unknown = false;
        let mut win = false;
        let moves = (0..N).map(|k| Move::Stone(Point::<R, C>::from_index_unchecked(k))).chain([Move::Pass]);
        for mv in moves {
            let Ok(undo) = pos.play(mv, hist) else { continue };
            let stone = matches!(mv, Move::Stone(_));
            if stone {
                self.boards.push(pos.board().hash());
            }
            let child = self.wins(pos, hist, komi_times_two);
            if stone {
                self.boards.pop();
            }
            pos.unmake(&undo, hist);
            match child {
                Some(false) => {
                    win = true;
                    break;
                }
                Some(true) => {}
                None => unknown = true,
            }
        }
        if !win && unknown {
            return None;
        }
        self.memo.insert(key, win);
        Some(win)
    }
}

/// The winner after `line` by brute force, or `None` if it needs more than `budget` expansions.
fn brute_force_winner<const R: usize, const C: usize, const L: usize, const N: usize>(
    line: &[Move<R, C>],
    komi_times_two: i32,
    budget: u64,
) -> Option<Color> {
    let mut pos: Position<R, C, L, N> = Position::new();
    let mut hist = HashHistory::new();
    hist.push(pos.board().key());
    let mut bf = BruteForce { memo: std::collections::HashMap::new(), boards: vec![pos.board().hash()], budget };
    for &mv in line {
        pos.play(mv, &mut hist).unwrap();
        if matches!(mv, Move::Stone(_)) {
            bf.boards.push(pos.board().hash());
        }
    }
    let stm = pos.to_move();
    bf.wins(&mut pos, &mut hist, komi_times_two).map(|win| if win { stm } else { stm.opponent() })
}

/// Every prefix of random games, solved one after another on ONE table (full
/// knowledge, so proofs of one history meet the others, mirror images
/// included), agrees with brute-force minimax wherever that finishes. The
/// brute force runs from the longest prefix down and stops at the first one over
/// budget, since shorter prefixes have larger game trees.
#[allow(clippy::too_many_arguments)]
fn brute_force_check<const R: usize, const C: usize, const L: usize, const N: usize>(
    seed: u64,
    games: usize,
    plies: u32,
    komis: &[i32],
    budget: u64,
    prior: Option<[f32; PRIOR_FEATURES]>,
    scale: f32,
    mid: bool,
) -> u64 {
    let sim = DfpnConfig::default().simulate;
    brute_force_check_with::<R, C, L, N>(seed, games, plies, komis, budget, prior, scale, mid, sim).0
}

/// `brute_force_check` with simulation budget `simulate`; also returns the
/// number of successful simulations.
#[allow(clippy::too_many_arguments)]
fn brute_force_check_with<const R: usize, const C: usize, const L: usize, const N: usize>(
    seed: u64,
    games: usize,
    plies: u32,
    komis: &[i32],
    budget: u64,
    prior: Option<[f32; PRIOR_FEATURES]>,
    scale: f32,
    mid: bool,
    simulate: u64,
) -> (u64, u64) {
    let mut rng = sanko_core::Rng::new(seed);
    let (mut compared, mut sims) = (0, 0);
    for &k2 in komis {
        let cfg = DfpnConfig {
            komi_times_two: k2,
            tt_log_buckets: 16,
            proof_buckets: 1 << 15,
            static_cache_log_slots: 16,
            regions: Some(RegionConfig::default()),
            node_limit: 2_000_000,
            initial: prior.map_or(InitialNumbers::Flat, |weights| InitialNumbers::Learned { weights, scale }),
            simulate,
            ..DfpnConfig::default()
        };
        // The mid layout (any board up to 32 points) in a table whose size
        // is not a power of two, or the narrow layout of these boards.
        let tt = if mid {
            PnTable::new(cfg.tt_log_buckets, 3 << 13, Layout::Mid, 1)
        } else {
            PnTable::new(cfg.tt_log_buckets, cfg.proof_buckets as usize, Layout::Narrow, 1)
        };
        let sc = StaticCache::new(cfg.static_cache_log_slots, 1);
        for _ in 0..games {
            let line = random_line::<R, C, L, N>(&mut rng, plies);
            let mut truth = vec![None; line.len() + 1];
            for n in (0..=line.len()).rev() {
                truth[n] = brute_force_winner::<R, C, L, N>(&line[..n], k2, budget);
                if truth[n].is_none() {
                    break;
                }
            }
            for (n, want) in truth.iter().enumerate() {
                let r = search::<R, C, L, N>(&line[..n], &tt, &sc, cfg, &Shared::new(1), None);
                sims += r.stats.sim_successes;
                if let (Some(x), Some(y)) = (r.winner, *want) {
                    assert_eq!(x, y, "{R}x{C} komi2={k2} prefix {n} of {line:?}");
                    compared += 1;
                }
            }
        }
    }
    (compared, sims)
}

#[test]
fn simulation_keeps_brute_force_results() {
    // A budget of one node (almost every attempt fails half-way) and an
    // unlimited one (attempts run to the end of the replayed line), and the
    // simulation must actually prove nodes.
    let mut compared = 0;
    for sim in [1, 1_000_000] {
        let (a, s1) = brute_force_check_with::<1, 5, 1, 5>(31, 20, 24, &[-5, -3, -1, 1], 200_000, None, 0.0, false, sim);
        let (b, s2) = brute_force_check_with::<2, 3, 1, 6>(33, 12, 16, &[-1, 1, 3], 200_000, None, 0.0, true, sim);
        let (c, s3) = brute_force_check_with::<3, 3, 1, 9>(35, 6, 14, &[5, 13, 17], 200_000, None, 0.0, false, sim);
        assert!(sim == 1 || s1 + s2 + s3 > 0, "no successful simulation");
        compared += a + b + c;
    }
    assert!(compared > 400, "only {compared} positions compared");
    eprintln!("simulation brute-force check: {compared} positions compared");
}

#[test]
fn shared_table_agrees_with_brute_force_minimax() {
    let compared = brute_force_check::<1, 4, 1, 4>(11, 30, 20, &[-3, -1, 1, 3, 7], 200_000, None, 0.0, false)
        + brute_force_check::<1, 5, 1, 5>(12, 20, 24, &[-5, -3, -1, 1], 200_000, None, 0.0, false)
        + brute_force_check::<2, 3, 1, 6>(13, 12, 16, &[-1, 1, 3], 200_000, None, 0.0, false);
    assert!(compared > 500, "only {compared} positions compared");
    eprintln!("brute-force check: {compared} positions compared");
}

#[test]
fn learned_prior_keeps_brute_force_results() {
    // The prior only orders the search: with the built-in model, an
    // arbitrary one and an inverted one the result must be the minimax value.
    let w = [0.5, 1.0, -3.0, 4.0, -4.0, -2.0, -1.0, 1.0, -0.5, 0.5, -0.2, 0.2, 1.0, -1.0];
    let inv = w.map(|x: f32| -x);
    let mut compared = 0;
    for e in [crate::prior::DEFAULT_PRIOR_WEIGHTS, w, inv] {
        compared += brute_force_check::<1, 4, 1, 4>(21, 20, 20, &[-3, -1, 1, 3], 200_000, Some(e), 6.0, false)
            + brute_force_check::<2, 3, 1, 6>(23, 10, 16, &[-1, 1, 3], 200_000, Some(e), 6.0, false);
    }
    assert!(compared > 300, "only {compared} positions compared");
    eprintln!("learned-prior brute-force check: {compared} positions compared");
}

#[test]
fn mid_layout_and_odd_table_size_keep_brute_force_results() {
    // The search on the mid layout in a table of 3·2^13 buckets, with the
    // built-in prior at the default scale, and with no prior.
    let w = Some(crate::prior::DEFAULT_PRIOR_WEIGHTS);
    let s = crate::prior::DEFAULT_PRIOR_SCALE;
    let compared = brute_force_check::<1, 4, 1, 4>(41, 20, 20, &[-3, -1, 1, 3], 200_000, w, s, true)
        + brute_force_check::<2, 3, 1, 6>(43, 10, 16, &[-1, 1, 3], 200_000, w, s, true)
        + brute_force_check::<1, 5, 1, 5>(42, 12, 24, &[-5, -1, 1], 200_000, None, 0.0, true);
    assert!(compared > 300, "only {compared} positions compared");
    eprintln!("mid-layout brute-force check: {compared} positions compared");
}

#[test]
fn alternate_keys_lie_outside_the_key_span() {
    // A base or alternate key can equal another position's base or
    // alternate key only if an alternate constant (or their XOR) is a sum of
    // point, side-to-move and pass keys. Over GF(2) they are not: every
    // collision involving an alternate slot is then a 64-bit accident, and
    // the second hash still rejects it.
    let mut gens: Vec<u64> = (0..30)
        .flat_map(|i| {
            [Color::Black, Color::White].map(|c| Board::<5, 6, 1, 30>::sym_lanes(i, c).0[0])
        })
        .collect();
    gens.extend([STM_BLACK ^ STM_WHITE, PASS_KEY]);
    let rank = |vs: &[u64]| {
        let mut basis = [0u64; 64];
        let mut r = 0;
        for &v0 in vs {
            let mut v = v0;
            for bit in (0..64).rev() {
                if (v >> bit) & 1 == 0 {
                    continue;
                }
                if basis[bit] == 0 {
                    basis[bit] = v;
                    r += 1;
                    break;
                }
                v ^= basis[bit];
            }
        }
        r
    };
    assert_eq!(rank(&gens), 62);
    for extra in [ALT_KEYS[0], ALT_KEYS[1], ALT_KEYS[0] ^ ALT_KEYS[1]] {
        let mut with = gens.clone();
        with.push(extra);
        assert_eq!(rank(&with), 63, "{extra:#x} is in the key span");
    }
}

#[test]
fn position_keys_are_exact_to_49_points() {
    // Above 30 points the base key alone is not exact. A proof entry is
    // identified by its base key and its second hash together, a 128-bit
    // linear key. It is exact when the 2N point generators (base and second
    // key of each point and colour), the side-to-move generator and the pass
    // generator are linearly independent as 128-bit vectors. Alternate slots
    // change only the base key, so their constants (and their XOR) must lie
    // outside that span too. Keys depend only on the point index: 49 points
    // (7x7, the largest supported board) cover every board.
    let pair = |a: u64, b: u64| u128::from(a) | (u128::from(b) << 64);
    let mut gens: Vec<u128> = (0..49)
        .flat_map(|i| {
            [(Color::Black, 0), (Color::White, 1)]
                .map(|(c, ci)| pair(Board::<7, 7, 1, 49>::sym_lanes(i, c).0[0], k2_point(i, ci)))
        })
        .collect();
    gens.push(pair(STM_BLACK ^ STM_WHITE, K2_STM_BLACK ^ K2_STM_WHITE));
    gens.push(pair(PASS_KEY, K2_PASS));
    let rank = |vs: &[u128]| {
        let mut basis = [0u128; 128];
        let mut r = 0;
        for &v0 in vs {
            let mut v = v0;
            for bit in (0..128).rev() {
                if (v >> bit) & 1 == 0 {
                    continue;
                }
                if basis[bit] == 0 {
                    basis[bit] = v;
                    r += 1;
                    break;
                }
                v ^= basis[bit];
            }
        }
        r
    };
    assert_eq!(rank(&gens), 100);
    for extra in [ALT_KEYS[0], ALT_KEYS[1], ALT_KEYS[0] ^ ALT_KEYS[1]] {
        let mut with = gens.clone();
        with.push(u128::from(extra));
        assert_eq!(rank(&with), 101, "{extra:#x} is in the 128-bit key span");
    }
}

#[test]
fn shared_table_agrees_with_fresh_oracle_on_random_games() {
    let runs = [
        shared_table_check::<1, 5, 1, 5>(1, 40, 24, &[-5, -3, -1, 1]),
        shared_table_check::<1, 6, 1, 6>(2, 20, 24, &[-1, 1, 3]),
        shared_table_check::<2, 3, 1, 6>(3, 20, 16, &[-1, 1, 3]),
        shared_table_check::<3, 3, 1, 9>(4, 8, 14, &[5, 13, 17]),
    ];
    let compared: u64 = runs.iter().map(|r| r.0).sum();
    let rejects: u64 = runs.iter().map(|r| r.1).sum();
    assert!(compared > 1000, "only {compared} positions compared");
    eprintln!("shared-table check: {compared} positions compared, {rejects} frame rejects");
}
