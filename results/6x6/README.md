# 6×6 Lower Bound

Black wins 6×6 at komi 3.5 after Black's first move C3, so the value of 6×6 under PSK is at least 4. This directory holds the logs of the split proof, the plans that organize them, and the output of the check that verifies the claim from the logs alone.

## The Proof

One proof is split into parts, each an ordinary Sanko solve pruned for Black that runs in segments of 6 hours with a snapshot every 3 hours. A controller keeps the parts as a tree. Where Black moves, one proven child suffices, and where White moves, every child must be proven. A part that has run 6 hours splits into its children, which start from its snapshot as seeded runs of a later position, in which every reused proof still passes the transfer test on the new path.

- `d3/`: the plan after C3 D4 D3, Black's answer to White's D4. 136 parts on 128 threads with 800 GiB proof tables ran from 2026-10-26 to 2026-10-29. Its root resumed the snapshot of a two-hour calibration run after C3 D4 (`calibration.out`).
- `c3/`: the plan after C3. 13,135 parts on 96 threads with 400 GiB proof tables ran from 2026-10-30 to 2026-12-03. The root split into White's 21 symmetry-unique replies. Its own run proved the pass, the d3 plan proves D4 (grafted into this plan), and the other 19 replies needed parts down to six moves below C3.

| White | Black | Parts | Expansions | Part-hours |
| --- | --- | ---: | ---: | ---: |
| A2 | C2 | 1,552 | 8.12 × 10^13 | 3,387 |
| F6 | D5 | 1,730 | 7.88 × 10^13 | 3,282 |
| E6 | F3 | 1,362 | 7.00 × 10^13 | 2,995 |
| A5 | D6 | 1,341 | 6.63 × 10^13 | 2,823 |
| A3 | C5 | 1,131 | 5.72 × 10^13 | 2,358 |
| A1 | C5 | 1,005 | 4.69 × 10^13 | 1,981 |
| A6 | C5 | 898 | 4.52 × 10^13 | 1,911 |
| B4 | D5 | 960 | 3.49 × 10^13 | 1,570 |
| B5 | F5 | 308 | 2.27 × 10^13 | 1,263 |
| D6 | C5 | 627 | 2.16 × 10^13 | 944 |
| C4 | D4 | 421 | 1.88 × 10^13 | 882 |
| B3 | E5 | 202 | 1.37 × 10^13 | 815 |
| B6 | C1 | 427 | 1.81 × 10^13 | 788 |
| D5 | F2 | 228 | 1.19 × 10^13 | 677 |
| A4 | C5 | 288 | 1.34 × 10^13 | 646 |
| E5 | C5 | 159 | 1.01 × 10^13 | 589 |
| D4 | D3 (plan d3) | 136 | 1.07 × 10^13 | 581 |
| B2 | D5 | 81 | 9.5 × 10^12 | 581 |
| C6 | C5 | 299 | 1.33 × 10^13 | 553 |
| C5 | E3 | 115 | 9.4 × 10^12 | 534 |
| pass | (root's run) | 0 | 0 | 0 |
| all, with the root | | 13,271 | 6.54 × 10^14 | 29,167 |

Each row counts all parts below the White reply, including alternatives that the controller tried in parallel and that the proof did not need (19% of the expansions). Black's answer is the one the proof uses. The root ran 6.1 hours.

In all, 13,271 parts ran for 29,167 hours on machines with Intel Xeon Gold 6338, Intel Xeon Gold 6342, AMD EPYC 9475F and AMD EPYC 7542 CPUs, with 6.54 × 10^14 expansions.

## Build

Every part and the calibration run used Sanko 0.5.5 with 48-byte proof entries on boards of 33 to 36 points, source fingerprint `6190f1550aede4b6`. It is the released 0.5.5 with the compact entry layout of boards up to 32 points extended to 36 points, so the same memory holds 4/3 as many proofs. The search and the soundness tests are those of 0.5.5. Its source is the tag [`build-6x6`](https://github.com/cookiephone/sanko/tree/build-6x6) of this repository, and a build of it prints the same fingerprint (`sanko --version`).

## The Check

`c3/check.txt` is the output of the check, run on these files. It re-derives the claim from the logs alone. A node counts as proven only if its own log's first line names exactly its position, komi and pruning and the log reports a Black win, or its parent's log lists it with numbers that prove it for Black, or Black moves there and one child is proven, or White moves there, every child is proven, and the children are exactly the moves that the parent's log lists. The d3 plan is grafted as the proof of D4 and checked in the same way from its own logs. The check accepts the claim from 8,529 logs, all of one build. A part that ends without a Black win counts as failed, never as a White win.

## Files

- `c3/logs.tar.gz`, `d3/logs.tar.gz`: the output of every segment of every part, named `r.<path>-<segment>.out`, where the path lists the child indices from the root. The first line of each log names the build and the full command line. In `d3/logs/r-1.out` the path of the calibration snapshot is shortened to a relative path.
- `c3/plan.json.gz`, `d3/plan.json.gz`: the controller's plans, with the tree, every segment's expansions and times, and how each node was decided. Host names and cluster paths are removed.
- `c3/config.toml`, `d3/config.toml`: the controller's settings (solver flags, table sizes, threads, segment length, split rules), without the site's scheduler arguments.
- `c3/check.txt`: the check output.
- `calibration.out`: the two-hour calibration run after C3 D4 whose snapshot seeded the root of the d3 plan.

The check reads only these files: each plan names every part's position and how its node was decided, and each log gives the part's command line, its result and the moves its run lists. Unpack `logs.tar.gz` and gunzip `plan.json.gz` in both `c3/` and `d3/` to follow it. The grafted d3 plan is referenced as `../d3`.
