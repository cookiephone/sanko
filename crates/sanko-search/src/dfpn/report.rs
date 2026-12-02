//! What a solve reports: progress lines and snapshots, and the stored
//! winning move and principal variation of a solved position.

use sanko_core::{Color, Move};

use super::{ALT_KEYS, INF, Progress, REPORT_EVERY, ROOT_LINES_EVERY, SNAPSHOT_EVERY, Searcher, same_game, sym_inverse};
use crate::pntt::{PnEntry, PnStatus};

impl<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize> Searcher<'_, ROWS, COLS, LANES, NPOINTS> {
    /// A stored proof that the side to move wins the current position *on this
    /// path*, under the same test as `classify`: the base entry or an alternate
    /// if it transfers, else this path's twin in the same frame. (Another history's proof of the
    /// same canonical position may name a move that does not win here.)
    fn stored_win(&mut self) -> Option<PnEntry> {
        let (canon, sym) = self.canon();
        let key = self.key_of(canon);
        let k2 = self.key2(sym);
        for k in [key, key ^ ALT_KEYS[0], key ^ ALT_KEYS[1]] {
            if let Some(e) = self.tt.probe(k).filter(|e| e.status == PnStatus::Win && e.check == k2)
                && self.transfers(&e, sym)
            {
                return Some(e);
            }
        }
        let (sig, sig2) = self.sig();
        self.tt
            .probe(key ^ sig)
            .filter(|e| e.status == PnStatus::Win && e.check == k2 ^ sig2 && same_game(e, sym, sig))
    }

    /// The winning move of `stored_win`, mapped back to the current frame.
    pub(super) fn stored_win_move(&mut self) -> Option<usize> {
        let e = self.stored_win()?;
        let sym = self.canon().1;
        Some(self.current_frame_move(e.pv as usize, sym as usize))
    }

    /// A move code of the canonical frame of symmetry `sym` in the current
    /// board's frame.
    pub(super) fn current_frame_move(&self, code: usize, sym: usize) -> usize {
        if code < NPOINTS { self.sym_map[sym_inverse(sym)][code] } else { code }
    }

    /// A principal variation of the stored proof that `winner` wins from the
    /// current position: the winner's stored moves and, at the loser's turns,
    /// the reply whose stored proof took the most work (the most resistant).
    /// Stops at a terminal position, where no stored move exists (static or
    /// evicted), or after `max` plies. Leaves the searcher at the start.
    pub(super) fn principal_variation(&mut self, winner: Color, max: usize) -> Vec<usize> {
        let mut line = Vec::new();
        let mut stack = Vec::new();
        while line.len() < max && !self.pos.is_terminal() {
            let code = if self.pos.to_move() == winner {
                match self.stored_win_move() {
                    Some(c) => c,
                    None => break,
                }
            } else {
                let mut best: Option<(u64, usize)> = None;
                for k in 0..=NPOINTS {
                    let Some(mv) = Move::<ROWS, COLS>::decode(k) else { continue };
                    let Ok(st) = self.do_move(mv) else { continue };
                    let work = self.stored_win().map(|e| e.work);
                    self.undo(&st);
                    if let Some(w) = work
                        && best.is_none_or(|(bw, _)| w > bw)
                    {
                        best = Some((w, k));
                    }
                }
                match best {
                    Some((_, k)) => k,
                    None => break,
                }
            };
            let Some(mv) = Move::<ROWS, COLS>::decode(code) else { break };
            let Ok(st) = self.do_move(mv) else { break };
            line.push(code);
            stack.push(st);
        }
        while let Some(st) = stack.pop() {
            self.undo(&st);
        }
        line
    }

    /// A root child's numbers with the other workers' progress on open moves,
    /// from the shared table (unproven entries only: a stored proof may not
    /// hold on this path).
    fn refreshed(&self, key: u64, p: u64, d: u64) -> (u64, u64) {
        if p == 0 || d == 0 {
            return (p, d);
        }
        self.tt.probe(key).filter(|e| e.status == PnStatus::Unproven).map_or((p, d), |e| (e.phi, e.delta))
    }

    pub(super) fn report(&mut self, depth: usize, total: u64) {
        self.next_report = total + if self.cfg.on_progress.is_some() { SNAPSHOT_EVERY } else { REPORT_EVERY };
        if !self.cfg.progress {
            return;
        }
        if let Some(f) = self.cfg.on_progress {
            // A snapshot samples the tables: build one at most 4 times a second.
            let elapsed = self.started.elapsed().as_secs_f64();
            if elapsed < self.next_progress {
                return;
            }
            self.next_progress = elapsed + 0.25;
            // Other workers' progress on open moves, from the shared table
            // (unproven entries only: a stored proof may not hold on this path).
            let root_moves = self
                .root_kids
                .iter()
                .map(|&(mv, p, d, key)| {
                    let (p, d) = self.refreshed(key, p, d);
                    (usize::from(mv), p, d)
                })
                .collect();
            let root_symmetries =
                (1..self.nsym).filter(|&s| self.root_sym_mask & (1 << s) != 0).map(|s| self.sym_map[s].clone()).collect();
            f(&Progress {
                elapsed,
                nodes: total,
                root_phi: self.root_pd.0,
                root_delta: self.root_pd.1,
                max_ply: self.stats.max_ply,
                root_moves,
                root_symmetries,
                table_fill: self.tt.fill(4096),
                static_fill: self.sc.fill(4096),
            });
            return;
        }
        if (total / REPORT_EVERY).is_multiple_of(ROOT_LINES_EVERY) && !self.root_kids.is_empty() {
            let show = |v: u64| match v {
                0 => "0".to_string(),
                INF => "inf".to_string(),
                x => x.to_string(),
            };
            let parts: Vec<String> = self
                .root_kids
                .iter()
                .map(|&(mv, p, d, key)| {
                    let (p, d) = self.refreshed(key, p, d);
                    format!("{}:({},{})", move_name::<ROWS, COLS>(mv), show(p), show(d))
                })
                .collect();
            self.cfg.message(format_args!("[root] {}", parts.join(" ")));
            let path: Vec<String> = self
                .path_pd
                .iter()
                .map(|&(mv, p, d)| format!("({},{})->{}", show(p), show(d), move_name::<ROWS, COLS>(mv)))
                .collect();
            self.cfg.message(format_args!("[path] {}", path.join(" ")));
        }
        let s = &self.stats;
        let el = self.started.elapsed().as_secs_f64();
        self.cfg.message(format_args!(
            "[dfpn] {:>8.1}s nodes={} ({:.0}/s) root={:?} kids(t0)={} depth={} maxply={} tt_hit={:.1}% reused={} rej tgt/bloom={}/{} twin hit/store={}/{} psk={}",
            el,
            total,
            total as f64 / el.max(1e-9),
            self.root_pd,
            s.children,
            depth,
            s.max_ply,
            100.0 * s.tt_hits as f64 / (s.tt_probes.max(1)) as f64,
            s.reuse_checked,
            s.reject_target,
            s.reject_bloom,
            s.twin_hits,
            s.twin_stores,
            s.psk_exclusions,
        ));
    }
}

/// A move code as the progress lines name it: `pass`, or the row and column digits.
fn move_name<const ROWS: usize, const COLS: usize>(code: u8) -> String {
    match Move::<ROWS, COLS>::decode(usize::from(code)) {
        None => "?".to_string(),
        Some(Move::Pass) => "pass".to_string(),
        Some(Move::Stone(pt)) => format!("{}{}", pt.row(), pt.col()),
    }
}
