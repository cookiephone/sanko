//! The initial proof and disproof numbers of new nodes (see
//! [`InitialNumbers`]), above all the learned prior: a logistic model over
//! cheap board features giving the probability that Black wins. Initial
//! numbers only order the search and never decide a node: any weights give the
//! same results, good weights give them faster.
//!
//! Training data comes from the solver itself: with `--dump-proofs`, a sample
//! of the proofs it stores is written as records of [`RECORD_FLOATS`]
//! little-endian `f32`s (the features, then 1 if Black wins and 0 otherwise,
//! then log2 of the proof's work). Stored proofs are labelled positions: the
//! labels are exact except for the pruned side's losses under `--prune-for`
//! and for path-specific proofs, whose value depends on history the features
//! do not see (noise for training, nothing more). [`fit`] fits the weights by
//! Newton's method.

use std::fs::File;
use std::io::BufWriter;
use std::sync::{Mutex, OnceLock};

use sanko_core::{Board, ChainStats, Color, GOLDEN_GAMMA};

/// Number of features of the learned prior: bias, Black to move, komi, stones
/// of each colour, White's black-free area, eye points of each colour, chains
/// in atari and with two liberties of each colour, and liberties of each colour.
pub const PRIOR_FEATURES: usize = 14;

/// Where the initial proof and disproof numbers of a new node come from. They
/// only order the search: an unsolved node's numbers are always in
/// `[1, 2^40]`, and a node is solved only by a terminal, static, table or
/// searched proof.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum InitialNumbers {
    /// 1 and 1.
    Flat,
    /// The learned prior (see [`crate::prior`]): `1 + scale · (−ln p)` for the
    /// proof number, with `p` the model's probability that the side to move
    /// wins, and the same with `1 − p` for the disproof number.
    Learned {
        /// Weights of a logistic model over the prior's features giving the
        /// probability that Black wins.
        weights: [f32; PRIOR_FEATURES],
        /// The scale of the numbers.
        scale: f32,
    },
    /// The eye-space prior (see [`EyePrior`]).
    EyeSpace(EyePrior),
}

/// The eye-space prior, for maximal-komi problems in which Black must kill
/// everything: with `E` White's potential eye space (empty points with no
/// Black neighbour), killing costs about `1 + E` and living `1 + (T − E)`.
/// Off at `T = 0`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EyePrior {
    /// The threshold `T`.
    pub threshold: u32,
    /// White stones with no Black neighbour count as eye space too.
    pub area: bool,
    /// Extra area credited per existing White eye point.
    pub weight: u32,
    /// Measure White's area above the most it may own while Black still wins
    /// at this komi (0 for kill-all problems), instead of above 0.
    pub komi: bool,
}

impl EyePrior {
    /// The initial `(phi, delta)` of a node with `stm` to move on `board`.
    pub(crate) fn numbers<const ROWS: usize, const COLS: usize, const LANES: usize, const NPOINTS: usize>(
        &self,
        board: &Board<ROWS, COLS, LANES, NPOINTS>,
        stm: Color,
        komi_times_two: i32,
    ) -> (u64, u64) {
        let near_black = sanko_core::dilate4::<ROWS, COLS, LANES, NPOINTS>(&board.stones(Color::Black));
        let space = if self.area {
            // Empties and White stones alike: White's black-free area.
            board.empties().union(&board.stones(Color::White))
        } else {
            board.empties()
        };
        let mut e = u64::from(space.difference(&near_black).count());
        if self.weight > 0 {
            // White's eye points: empty, and no neighbour is empty or Black.
            let empt = board.empties().bits();
            let open = empt | board.stones(Color::Black).bits();
            let eyes = empt & !sanko_core::neighbors_bits::<COLS, NPOINTS>(open);
            e += u64::from(eyes.count_ones()) * u64::from(self.weight);
        }
        if self.komi {
            // White's area counts only beyond what Black can concede: Black wins
            // iff White's area w (no dame) has NPOINTS - 2w > komi, i.e.
            // w <= ceil((2N - komi2) / 4) - 1.
            let allowed = (2 * NPOINTS as i64 - i64::from(komi_times_two)).max(0) as u64;
            e = e.saturating_sub(allowed.div_ceil(4).saturating_sub(1));
        }
        let kill = 1 + e;
        let live = 1 + u64::from(self.threshold).saturating_sub(e);
        if stm == Color::Black { (kill, live) } else { (live, kill) }
    }
}

/// The integer counts behind the learned prior's features at a position.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PriorCounts {
    pub(crate) black_to_move: bool,
    pub(crate) black_stones: u32,
    pub(crate) white_stones: u32,
    /// White's black-free area (empties and White stones with no Black
    /// neighbour, the eye-space prior's measure).
    pub(crate) white_space: u32,
    /// Single-point eyes of each colour.
    pub(crate) white_eyes: u32,
    pub(crate) black_eyes: u32,
    pub(crate) black: ChainStats,
    pub(crate) white: ChainStats,
}

impl PriorCounts {
    /// The counts packed into two words (independent shifts, no serial
    /// chain), for a memo keyed by them: Black to move (1 bit), five point
    /// counts (7 bits each), four chain counts (6 bits each), and the two
    /// liberty sums. The flag says whether every field fit (always on boards of
    /// at most 64 points), so that the key is exact.
    pub(crate) fn memo_key(&self) -> (u64, u64, bool) {
        let (b, w) = (self.black, self.white);
        let lo = u64::from(self.black_to_move)
            | u64::from(self.black_stones) << 1
            | u64::from(self.white_stones) << 8
            | u64::from(self.white_space) << 15
            | u64::from(self.white_eyes) << 22
            | u64::from(self.black_eyes) << 29
            | u64::from(b.atari) << 36
            | u64::from(w.atari) << 42
            | u64::from(b.two) << 48
            | u64::from(w.two) << 54;
        let hi = u64::from(b.libs) | u64::from(w.libs) << 32;
        let fits = (self.black_stones | self.white_stones | self.white_space | self.white_eyes | self.black_eyes) < 128
            && (b.atari | w.atari | b.two | w.two) < 64;
        (lo, hi, fits)
    }

    /// The prior's features, from Black's side: bias, Black to move, komi,
    /// stones of each colour, White's black-free area, eye points of each
    /// colour, chains in atari and with two liberties of each colour, and
    /// liberties of each colour. Counts are scaled by the number of points (or
    /// by 4 for chain counts).
    pub(crate) fn features<const NPOINTS: usize>(&self, komi_times_two: i32) -> [f32; PRIOR_FEATURES] {
        let n = NPOINTS as f32;
        let c = |x: u32| x as f32 / n;
        let (b, w) = (self.black, self.white);
        [
            1.0,
            f32::from(u8::from(self.black_to_move)),
            komi_times_two as f32 / (2.0 * n),
            c(self.black_stones),
            c(self.white_stones),
            c(self.white_space),
            c(self.white_eyes),
            c(self.black_eyes),
            b.atari as f32 / 4.0,
            w.atari as f32 / 4.0,
            b.two as f32 / 4.0,
            w.two as f32 / 4.0,
            c(b.libs),
            c(w.libs),
        ]
    }
}

/// Sampled proofs for training the prior: one record per sampled proof (see
/// [`RECORD_FLOATS`]), and the sampling rate.
static PROOF_DUMP: OnceLock<(u64, Mutex<BufWriter<File>>)> = OnceLock::new();

/// Write about one proof in `rate` (chosen by its key, every proof for 0 or
/// 1) to `path` (see [`RECORD_FLOATS`]). Once per process.
///
/// # Errors
/// If a dump is already enabled (the file is then left alone), or the file
/// cannot be created.
pub fn enable_proof_dump(path: &std::path::Path, rate: u64) -> std::io::Result<()> {
    if PROOF_DUMP.get().is_some() {
        return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "a proof dump is already enabled"));
    }
    let f = BufWriter::new(File::create(path)?);
    PROOF_DUMP
        .set((rate.max(1), Mutex::new(f)))
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::AlreadyExists, "a proof dump is already enabled"))
}

/// Flush the proof dump, if any.
pub fn flush_proof_dump() {
    if let Some((_, w)) = PROOF_DUMP.get()
        && let Ok(mut w) = w.lock()
    {
        let _ = std::io::Write::flush(&mut *w);
    }
}

/// Whether the proof of the position with key `key` is in the dump's sample
/// (never without a dump).
pub(crate) fn dump_samples(key: u64) -> bool {
    PROOF_DUMP.get().is_some_and(|(rate, _)| key.wrapping_mul(GOLDEN_GAMMA) >> 40 < (1u64 << 24) / rate)
}

/// Append a proof's record to the dump: its position's features, whether
/// Black wins, and its work.
pub(crate) fn dump_proof(features: &[f32; PRIOR_FEATURES], black_wins: bool, work: u64) {
    let Some((_, w)) = PROOF_DUMP.get() else { return };
    let mut rec = Vec::with_capacity(4 * RECORD_FLOATS);
    for x in features.iter().chain([&f32::from(u8::from(black_wins)), &((work as f32) + 1.0).log2()]) {
        rec.extend_from_slice(&x.to_le_bytes());
    }
    if let Ok(mut w) = w.lock() {
        let _ = std::io::Write::write_all(&mut *w, &rec);
    }
}

/// Floats per dump record: the features, the winner (1 = Black), log2 of the proof's work.
pub const RECORD_FLOATS: usize = PRIOR_FEATURES + 2;

/// The built-in weights: fitted to proof dumps of 3×3, 4×4, 3×7, 3×8, 4×5,
/// 1×10, 1×11, 2×10 and 2×11 solves near each board's value (none of the
/// boards it was then tested on). A second round with four more features and
/// data collected with this model switched on searched no better.
pub const DEFAULT_PRIOR_WEIGHTS: [f32; PRIOR_FEATURES] = [
    2.5991, 3.6981, -1.9082, 1.6500, -6.6835, -5.9863, -6.6522, 10.9024, -10.1402, 7.4062, -3.4231, 2.2141, 4.7098,
    -7.3238,
];

/// The default scale of the initial numbers (`1 + scale · (−ln p)`).
pub const DEFAULT_PRIOR_SCALE: f32 = 64.0;

const F: usize = PRIOR_FEATURES;

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

fn dot(weights: &[f64; F], features: &[f32]) -> f64 {
    weights.iter().zip(features).map(|(a, &b)| a * f64::from(b)).sum()
}

/// Solve `m · x = rhs` for a symmetric positive definite `m` (Cholesky).
#[allow(clippy::needless_range_loop)]
fn solve_spd(mut m: [[f64; F]; F], rhs: [f64; F]) -> [f64; F] {
    for col in 0..F {
        let diag = (m[col][col] - (0..col).map(|k| m[col][k] * m[col][k]).sum::<f64>()).max(1e-300).sqrt();
        m[col][col] = diag;
        for row in col + 1..F {
            m[row][col] = (m[row][col] - (0..col).map(|k| m[row][k] * m[col][k]).sum::<f64>()) / diag;
        }
    }
    let mut fwd = [0.0; F];
    for row in 0..F {
        fwd[row] = (rhs[row] - (0..row).map(|k| m[row][k] * fwd[k]).sum::<f64>()) / m[row][row];
    }
    let mut out = [0.0; F];
    for row in (0..F).rev() {
        out[row] = (fwd[row] - (row + 1..F).map(|k| m[k][row] * out[k]).sum::<f64>()) / m[row][row];
    }
    out
}

/// Fit the weights to `datasets` (each a slice of whole records) by Newton's
/// method on the L2-regularised log loss, every dataset weighted equally (so
/// that one long solve does not drown the others).
///
/// # Panics
/// If a dataset is not a whole number of records.
#[must_use]
#[allow(clippy::needless_range_loop)]
pub fn fit(datasets: &[&[f32]], l2: f64) -> [f32; PRIOR_FEATURES] {
    for set in datasets {
        assert!(set.len() % RECORD_FLOATS == 0, "a dump must hold whole records");
    }
    let sets: Vec<(&[f32], f64)> = datasets
        .iter()
        .filter(|set| !set.is_empty())
        .map(|set| (*set, (RECORD_FLOATS as f64) / set.len() as f64))
        .collect();
    let reg = l2 * sets.len() as f64;
    let mut weights = [0.0f64; F];
    for _ in 0..50 {
        let mut grad = [0.0; F];
        let mut hess = [[0.0; F]; F];
        for &(set, share) in &sets {
            for rec in set.as_chunks::<RECORD_FLOATS>().0 {
                let prob = sigmoid(dot(&weights, &rec[..F]));
                let err = share * (prob - f64::from(rec[F]));
                let curv = share * prob * (1.0 - prob);
                for row in 0..F {
                    let xr = f64::from(rec[row]);
                    grad[row] = err.mul_add(xr, grad[row]);
                    for col in 0..=row {
                        hess[row][col] = (curv * xr).mul_add(f64::from(rec[col]), hess[row][col]);
                    }
                }
            }
        }
        for row in 0..F {
            grad[row] = reg.mul_add(weights[row], grad[row]);
            hess[row][row] += reg;
            for col in 0..row {
                hess[col][row] = hess[row][col];
            }
        }
        let step = solve_spd(hess, grad);
        for (w, st) in weights.iter_mut().zip(step) {
            *w -= st;
        }
        if step.iter().all(|st| st.abs() < 1e-7) {
            break;
        }
    }
    weights.map(|x| x as f32)
}

/// Mean log loss and accuracy of `weights` on `data` (whole records).
#[must_use]
pub fn evaluate(weights: &[f32; PRIOR_FEATURES], data: &[f32]) -> (f64, f64) {
    let wide = weights.map(f64::from);
    let (mut loss, mut right, mut count) = (0.0, 0usize, 0usize);
    for rec in data.as_chunks::<RECORD_FLOATS>().0 {
        let prob = sigmoid(dot(&wide, &rec[..F])).clamp(1e-6, 1.0 - 1e-6);
        let black = rec[F] > 0.5;
        loss -= if black { prob.ln() } else { (1.0 - prob).ln() };
        right += usize::from((prob > 0.5) == black);
        count += 1;
    }
    (loss / count.max(1) as f64, right as f64 / count.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_a_separating_direction() {
        // Labels from a known linear rule on feature 3 (plus the bias): the
        // fitted weight on it must be large and positive, the others small.
        let mut rng = sanko_core::Rng::new(7);
        let mut data = Vec::new();
        for _ in 0..4000 {
            let mut rec = [0.0f32; RECORD_FLOATS];
            rec[0] = 1.0;
            for x in rec.iter_mut().take(F).skip(1) {
                *x = (rng.next_below(1000) as f32) / 1000.0;
            }
            rec[F] = f32::from(u8::from(rec[3] > 0.5));
            data.extend_from_slice(&rec);
        }
        let weights = fit(&[&data], 1e-4);
        assert!(weights[3] > 5.0, "{weights:?}");
        assert!((1..F).filter(|&i| i != 3).all(|i| weights[i].abs() < 1.0), "{weights:?}");
        let (loss, acc) = evaluate(&weights, &data);
        assert!(acc > 0.95 && loss < 0.2, "{loss} {acc}");
    }
}
