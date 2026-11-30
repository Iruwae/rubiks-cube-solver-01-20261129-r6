# Rubiks Cube Solver — R6

Two-phase Rubik's cube solver for [rubiks-cube-solver-01-run-20261129](https://make.fun/competitions/rubiks-cube-solver-01-run-20261129) on make.fun.

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/competitions/rubiks-cube-solver-01-run-20261129)
[![Rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/Iruwae/rubiks-cube-solver-01-20261129-r6/rank.svg)](https://make.fun/competitions/rubiks-cube-solver-01-run-20261129)
[![Reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/Iruwae/rubiks-cube-solver-01-20261129-r6/reward.svg)](https://make.fun/competitions/rubiks-cube-solver-01-run-20261129)

## Design

- **Base: the broad 48-view sweep.** A two-phase solver (Kociemba-style phase 1
  over twist/flip/slice with pruning tables, exact G1 table to depth 7, DFS
  beyond) is run from all 48 cube symmetries, keeping the shortest solution
  per cube. No targeted passes on fixed cube indices, no trimming of the sweep.
- **Adaptive keep-best passes.** After the sweep, at most 2 extra targeted
  passes retry the currently-worst cubes with a deeper search (phase-1 depth
  13, larger caps) in their three best views, keeping a result only when it
  strictly improves that cube. The passes run only when the deterministic
  work spent so far leaves margin (a node-count gate, never the clock), so
  two grading executions write byte-identical outputs.
- **Deterministic by construction.** All budgets are fixed work counts; the
  program never reads the wall clock.

## Layout

- `main.ts` — the whole solver (stdlib only, Node 22). Reads
  `/input/<id>/cube.txt`, writes `/output/<id>/solution.txt`.
- `node main.ts --selftest` — structural checks: move identities, coordinate
  round-trips, pruning tables, the exact G1 table, parser round-trip,
  symmetry conjugation over all 48 views, and an end-to-end solve.

## License

MIT
