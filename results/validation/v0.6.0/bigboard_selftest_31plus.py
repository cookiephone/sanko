"""Selftests on the large boards of the reported results (long random prefixes so
the oracle can finish), against the no-static exact-only oracle, in several
solver modes. Prints every mismatch.

Usage: python scripts/bigboard_selftest.py EXE "FLAGS" [P] [N] [SEEDS] [DELTA]
  SEEDS: comma-separated rng seeds (default 41,42). DELTA: plies subtracted from each
  board's minimum prefix length (harder, more open positions).
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

EXE, FLAGS = sys.argv[1], sys.argv[2].split()
P = int(sys.argv[3]) if len(sys.argv) > 3 else 32
N = sys.argv[4] if len(sys.argv) > 4 else "100"
SEEDS = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [41, 42]
DELTA = int(sys.argv[6]) if len(sys.argv) > 6 else 0
BOARDS = [(4, 8, 26), (3, 11, 27), (2, 16, 26), (2, 17, 28), (5, 7, 29), (6, 6, 30), (3, 12, 30), (4, 9, 30)]
MODES = [[], ["--prune-for", "black"], ["--prune-for", "white"]]
jobs = []
for rows, cols, minp in BOARDS:
    for mode in MODES:
        for seed in SEEDS:
            jobs.append(["selftest", "--regions", "--oracle-no-static", "--rows", str(rows), "--cols", str(cols),
                         "--positions", N, "--min-plies", str(max(minp - DELTA, 0)), "--rng-seed", str(seed), *mode, *FLAGS])


def run(args):
    p = subprocess.run([EXE, *args], capture_output=True, text=True)
    out = p.stdout
    bad = [l for l in out.splitlines() if "MISMATCH" in l]
    done = [l for l in out.splitlines() if "done" in l]
    if not done or p.returncode not in (0, 1):
        # a run that produced no result is a problem too (bad flags, crash, ...)
        bad.append(f"NO RESULT (exit {p.returncode}): {p.stderr.strip()[-160:]}")
    return " ".join(args[4:8] + args[12:14]), done[-1] if done else "NO RESULT", bad


total_bad, total = 0, 0
with ThreadPoolExecutor(P) as ex:
    for name, done, bad in ex.map(run, jobs):
        total_bad += len(bad)
        try:
            total += int(done.split("done: ")[1].split()[0])
        except (IndexError, ValueError):
            pass
        print(f"{name:60} {done}", flush=True)
        for b in bad[:3]:
            print("   !!", b[:300], flush=True)
print("TOTAL compared:", total, "mismatches:", total_bad)
