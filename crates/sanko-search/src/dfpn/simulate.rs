//! Kawano's simulation: proving a node by replaying a proven sibling's
//! winning moves.

use sanko_core::{Color, Move, PASS_KEY, STM_BLACK, STM_WHITE, Symmetry};

use super::{ALT_KEYS, Attrs, Child, INF, MAX_PLY, Searcher};
use crate::pntt::PnStatus;

impl<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize> Searcher<'_, ROWS, COLS, LANES, NPOINTS> {
    /// Kawano's simulation: try to prove that the opponent wins after the side
    /// to move plays `target`, given that the opponent wins after `src` (its
    /// proof is stored). The shadow position follows `src`'s line: at the
    /// opponent's turns the stored winning move of the shadow position is
    /// played on both boards, and at ours every legal reply is answered on both.
    /// Everything is verified on the real position with the search's own
    /// classification and proof attributes (the shadow only suggests moves), and
    /// every node proven on the way is stored. `None` when a suggestion is
    /// missing or fails, a reply is illegal on the shadow, or the budget runs out.
    pub(super) fn simulate(&mut self, src: u8, target: &Child) -> Option<Attrs> {
        self.stats.sim_attempts += 1;
        let smv = Move::<ROWS, COLS>::decode(src as usize)?;
        self.shadow_pos.clone_from(&self.pos);
        let su = self.shadow_pos.play(smv, &mut self.shadow_hist).ok()?;
        let path_sig = self.sig().0;
        let ssig = self.shadow_sig(path_sig, smv);
        let mv = Move::<ROWS, COLS>::decode(target.mv as usize).expect("valid move code");
        let st = self.do_move(mv).expect("child move was legal at generation");
        let mut budget = self.cfg.simulate;
        let r = self.sim_win(target, ssig, &mut budget, 0);
        self.undo(&st);
        self.shadow_pos.unmake(&su, &mut self.shadow_hist);
        // Simulated nodes are not expansions (`stats.nodes`), but they count
        // towards the node limit and the progress of the stop polling.
        let used = self.cfg.simulate - budget;
        self.stats.sim_nodes += used;
        self.pending_nodes += used;
        if r.is_some() {
            self.stats.sim_successes += 1;
        }
        r
    }

    /// Simulation at a node where the opponent of the original side is to move
    /// (`me`, the current position): play the shadow's suggestion.
    fn sim_win(&mut self, me: &Child, ssig: u64, budget: &mut u64, d: usize) -> Option<Attrs> {
        if *budget == 0 || self.hist.len() >= MAX_PLY {
            return None;
        }
        let start = *budget;
        *budget -= 1;
        let hint = self.shadow_hint(ssig)?;
        let mv = Move::<ROWS, COLS>::decode(hint)?;
        let st = self.do_move(mv).ok()?;
        let r = if let Ok(su) = self.shadow_pos.play(mv, &mut self.shadow_hist) {
            let s2 = self.shadow_sig(ssig, mv);
            let c = self.classify(hint as u8, None, None);
            let r = if c.delta == 0 {
                // A leaf or stored proof: the side to move there loses.
                Some(c.attrs)
            } else if c.phi == 0 {
                None
            } else {
                self.sim_loss(&c, s2, budget, d)
            };
            self.shadow_pos.unmake(&su, &mut self.shadow_hist);
            r
        } else {
            None
        };
        self.undo(&st);
        let attrs = self.win_attrs(r?);
        self.store_proof(me, true, attrs, hint as u8, start - *budget);
        Some(attrs)
    }

    /// Simulation at a node where the original side is to move (`me`, the
    /// current position): every legal move must lose, as in `mid_inner`.
    fn sim_loss(&mut self, me: &Child, ssig: u64, budget: &mut u64, d: usize) -> Option<Attrs> {
        if *budget == 0 || self.hist.len() >= MAX_PLY {
            return None;
        }
        let start = *budget;
        *budget -= 1;
        while self.sim_bufs.len() <= d {
            self.sim_bufs.push(Vec::with_capacity(NPOINTS + 1));
        }
        let mut kids = std::mem::take(&mut self.sim_bufs[d]);
        let (win_now, excl, merged) = self.generate(&mut kids);
        let mut ok = win_now.is_none();
        if ok {
            for k in &mut kids {
                if k.phi == 0 {
                    continue;
                }
                let c = *k;
                let mv = Move::<ROWS, COLS>::decode(c.mv as usize).expect("valid move code");
                let st = self.do_move(mv).expect("child move was legal at generation");
                let r = if let Ok(su) = self.shadow_pos.play(mv, &mut self.shadow_hist) {
                    let s2 = self.shadow_sig(ssig, mv);
                    let r = self.sim_win(&c, s2, budget, d + 1);
                    self.shadow_pos.unmake(&su, &mut self.shadow_hist);
                    r
                } else {
                    None
                };
                self.undo(&st);
                if let Some(a) = r {
                    k.phi = 0;
                    k.delta = INF;
                    k.attrs = a;
                } else {
                    ok = false;
                    break;
                }
            }
        }
        let res = if ok {
            let attrs = self.loss_attrs(&kids, excl, merged);
            self.store_proof(me, false, attrs, NPOINTS as u8, start - *budget);
            Some(attrs)
        } else {
            None
        };
        self.sim_bufs[d] = kids;
        res
    }

    /// The winning move stored for the shadow position, in its raw frame, from
    /// any proven entry of it: base, alternate or this line's twin. A hint only:
    /// the simulation verifies whatever it plays.
    fn shadow_hint(&self, ssig: u64) -> Option<usize> {
        let b = self.shadow_pos.board();
        let mut canon = u64::MAX;
        let mut sym = 0;
        for (s, &symmetry) in Symmetry::ALL[..self.nsym].iter().enumerate() {
            let h = b.hash_under_symmetry(symmetry);
            if h < canon {
                canon = h;
                sym = s;
            }
        }
        let stm = match self.shadow_pos.to_move() {
            Color::Black => STM_BLACK,
            Color::White => STM_WHITE,
        };
        let passes = if self.shadow_pos.consecutive_passes() > 0 { PASS_KEY } else { 0 };
        let key = canon ^ stm ^ passes;
        for k in [key, key ^ ALT_KEYS[0], key ^ ALT_KEYS[1], key ^ ssig] {
            if let Some(e) = self.tt.probe(k)
                && e.status == PnStatus::Win
            {
                return Some(self.current_frame_move(e.pv as usize, sym));
            }
        }
        None
    }

    /// The shadow line's path signature after the shadow played `mv`, from
    /// `ssig` before it (see [`Self::simulate`]).
    const fn shadow_sig(&self, ssig: u64, mv: Move<ROWS, COLS>) -> u64 {
        if matches!(mv, Move::Stone(_)) {
            let b = self.shadow_pos.board();
            ssig ^ Self::sig_terms(b.hash(), b.hash2()).0
        } else {
            ssig
        }
    }
}
