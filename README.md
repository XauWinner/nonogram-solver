[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/XauWinner/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/XauWinner/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

An exact nonogram (paint-by-numbers) solver for the make.fun bounty
"Build the best nonogram solver, 2 December 2026". One program answers all
10 puzzles of a set in a single run.

## How it works

- **Exact line solving** — dynamic programming over block placements, run to
  a fixed point over dirty rows and columns.
- **Root probing** — every unknown cell tried both ways, pass after pass;
  a value that contradicts is ruled out and cells both trials agree on are
  set. This is what cracks the mid-size puzzles line solving leaves stuck.
- **Depth-first search** — trail-based undo with a most-constrained-cell
  branching heuristic (placement counts from the counting DP), used when
  probing stalls.
- **Fully deterministic** — no clock, no randomness, no environment input.
  All budgets are counted in work (search nodes / probe trials / line
  solves), never time, so two runs on the same input produce byte-identical
  output. One set-wide work budget keeps the whole run well inside the
  60 s wall.

## Practice results (kit practice set, grade-local --driver process)

| Puzzle | Size | Result |
| --- | --- | --- |
| i001–i004 | 22×17 – 30×24 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60–70 a side | answered in valid format (search budget) |

Practice score: **600,000 / 1,000,000** (6 of 10 solved; answered 10, passed 1).
Wall: ~15 s per execution of the 60 s budget (25%, inside a third) in clean
runs; slowest observed across all audit runs 23 s on a hard fresh set under
parallel CPU load. Determinism: L1 regrade reproduced byte for byte. The
house baseline (line-guess 1.0.0) scores 200,000 on the same set.

Fresh sets drawn with the kit generator (overfit check): set 1 scored
500,000 (5/10, 12.8 s), set 2 scored 600,000 (6/10, 9.8 s) — both
answered 10, passed 1, inside the wall.

## Run

```
node main.ts
```

Reads `/input/i001..i010/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one line per row,
`#` filled, `.` empty. Node 22+ (TypeScript types stripped natively).
