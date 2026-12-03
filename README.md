# Nonogram Solver

A fast, deterministic nonogram solver in a single TypeScript file (plain JS, stdlib only), built for the make.fun bounty "Build the best nonogram solver, 2 December 2026".

[![bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/banakaba619-pecut/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/banakaba619-pecut/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

- One fused line DP: feasibility, forced cells and per-cell fill counts in a single O(L·k) forward–backward pass, allocation-free in the hot loop.
- Propagation with a dirty-line queue on a single Int8Array grid, with an undo trail (no grid copies) and reason tracking per cell.
- Targeted probing: full probing when few cells are unknown, top-10 most-skewed cells on big puzzles; both values tried, contradictions and agreements harvested.
- Count-guided DFS: branch on the most skewed cell, majority value first; line-guided cell choice on big puzzles.
- Nogood learning from probe trials (1-UIP-style clauses over the reason graph), kept alive across the whole search by watched literals — cuts big-puzzle node count ~3×.
- Soundness: every completed line is always re-verified against its clue, so the solver can never return a full grid that violates a clue.
- Work-based budgets (never the wall clock), so the output is fully deterministic and byte-identical on re-runs.

## Results (practice set, grade-local)

- Score **600,000 / 1,000,000** — solves i001–i006 (22×17 up to 49×40); i007–i010 (60–70 per side) are propagation-dead at the root and left partial.
- Wall 16.9 s of the 60 s budget (28%); deterministic, all 10 instances answered.
- Soundness fuzzing: 50/50 random planted puzzles solved and verified against the kit oracle. This version also fixes a soundness bug in the earlier entry: completed lines were sometimes trusted without re-checking their clue, which could return a full grid that violates a clue.
- House baseline line-guess 1.0.0 scores 200,000 on the same set.

## Run

The grader runs `node /bot/main.ts`. The program reads `/input/<id>/puzzle.txt` for each instance and writes `/output/<id>/solution.txt` (`#` filled, `.` empty).
