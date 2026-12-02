//! Fitting the learned prior to proof dumps (`sanko train`).

use std::process::ExitCode;

use crate::args::TrainArgs;
use crate::fail;

/// Fit the learned prior to proof dumps (see `TrainArgs`).
pub(crate) fn train_cmd(a: &TrainArgs) -> ExitCode {
    use sanko_search::prior::{RECORD_FLOATS, evaluate, fit};
    let label = RECORD_FLOATS - 2;
    let black_share = |d: &[f32]| {
        let n = d.len() / RECORD_FLOATS;
        d.as_chunks::<RECORD_FLOATS>().0.iter().filter(|r| r[label] > 0.5).count() as f64 / n.max(1) as f64
    };
    let mut sets = Vec::new();
    for path in &a.dumps {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return fail(&format!("cannot read {}: {e}", path.display())),
        };
        // A run killed while writing leaves a partial last record: drop it.
        let whole = bytes.len() - bytes.len() % (4 * RECORD_FLOATS);
        if whole < bytes.len() {
            eprintln!("note: {}: ignoring a partial last record ({} bytes)", path.display(), bytes.len() - whole);
        }
        let data: Vec<f32> =
            bytes[..whole].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        println!(
            "{}: {} records, Black wins {:.3}",
            path.display(),
            data.len() / RECORD_FLOATS,
            black_share(&data)
        );
        sets.push(data);
    }
    let mean_quality = |w: &[f32; sanko_search::PRIOR_FEATURES], parts: &[&[f32]]| {
        let n = parts.len().max(1) as f64;
        parts.iter().map(|d| evaluate(w, d)).fold((0.0, 0.0), |(l, c), (x, y)| (l + x / n, c + y / n))
    };
    if a.validate && sets.len() > 1 {
        println!("leave one dump out (log loss and accuracy, then the same for the training dumps' base rate):");
        let mut total = (0.0, 0.0);
        for (i, held) in sets.iter().enumerate() {
            let rest: Vec<&[f32]> = sets.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, d)| d.as_slice()).collect();
            let w = fit(&rest, a.l2);
            let (loss, acc) = evaluate(&w, held);
            let base = (rest.iter().map(|d| black_share(d)).sum::<f64>() / rest.len() as f64).clamp(1e-6, 1.0 - 1e-6);
            let mut constant = [0.0f32; sanko_search::PRIOR_FEATURES];
            constant[0] = (base / (1.0 - base)).ln() as f32;
            let (closs, cacc) = evaluate(&constant, held);
            println!("  {}: {loss:.3}, {acc:.3}   (constant {closs:.3}, {cacc:.3})", a.dumps[i].display());
            total = (total.0 + loss, total.1 + closs);
        }
        let n = sets.len() as f64;
        println!("  mean log loss {:.3} (constant {:.3})", total.0 / n, total.1 / n);
    }
    let all: Vec<&[f32]> = sets.iter().map(Vec::as_slice).collect();
    let w = fit(&all, a.l2);
    let (loss, acc) = mean_quality(&w, &all);
    println!("fitted to all dumps: log loss {loss:.3}, accuracy {acc:.3}");
    println!("--prior-weights {}", w.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","));
    ExitCode::SUCCESS
}
