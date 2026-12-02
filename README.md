# Nonogram Solver

Exact nonogram solver for the `nonogram-solver-01-run-20261202` competition
(program/v1, Node 22, `main.ts` at the repo root).

## How it works

1. **Exact DFA line solver.** Each row/column clue is compiled into a small
   deterministic automaton (states = how many blocks are done and how long
   the current run is). A forward pass marks every state reachable from the
   start; a backward pass marks every state that can still reach an accept
   state. A cell is forced when every surviving completion agrees on it.
   This is exact for a single line: it finds every cell the line alone
   determines.
2. **Propagation.** Lines are solved in a work queue; when a line changes a
   cell, only the crossing line is re-queued (incremental, no full rescan).
   Runs to a fixpoint.
3. **Probing.** For a bounded set of unknown cells, each value is tried with
   a full propagation; a contradiction forces the opposite value. Cheap and
   finds cells plain propagation misses.
4. **Backtracking search.** If propagation + probing stall, a DFS branches
   on the most constrained line (fewest completions, enumerated from the
   DFA) or, failing that, on the single most constrained cell, trying the
   likelier value first (completion fractions from the DFA). Propagation
   runs at every node.

## Determinism and budget

- No clock, no randomness, no `Date.now()` anywhere. All budgets are
  counted work units (line solves, DFS nodes, probes), so two runs of the
  same input produce byte-identical output.
- Global work budget plus a per-puzzle cap, so one very hard puzzle cannot
  starve the rest of the set. The whole 10-puzzle practice set runs in
  about 15 seconds, well inside the 60-second wall.

## Practice results (grade-local, `--driver process`)

- Score **500,000** (5 of 10 grids solved: i001, i002, i003, i004, i006).
- House baseline (line-guess 1.0.0) scores 200,000 on the same set.
- All 10 instances answered in the required format; output verified
  cell-by-cell against the puzzle clues.
- Two consecutive runs produce byte-identical `solution.txt` files.

## Input / output

- Reads puzzles from `$MAKEFUN_INPUT_DIR` (else `/input`): one directory
  per instance (`<id>/puzzle.txt`). First line `W H`, then `H` row clues,
  then `W` column clues; an empty clue is `0`.
- Writes `$MAKEFUN_OUTPUT_DIR` (else `/output`): `<id>/solution.txt`,
  one line per row, `#` for filled and `.` for empty.

## Run

```sh
node main.ts
```

No dependencies, no network. Node 22.18+.
