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
4. **CDCL-SAT search (v4).** If propagation + probing stall, a CDCL solver
   takes over (`cdcl.ts`): one Boolean variable per cell, the exact DFA line
   solver as the theory propagator (DPLL(T) / lazy clause generation), 1-UIP
   conflict learning, VSIDS branching with phase saving seeded from the
   root line marginals, and Luby restarts. There are no static Boolean
   clauses; clauses exist only as learned clauses from conflicts. It
   replaces the v2 DFS: it solves the practice set's i006 in ~2.3k line
   solves (v2: ~54k) and a tier 40-50 grid in all three fresh sets (v2:
   none in one set).

## Determinism and budget

- No clock, no randomness, no `Date.now()` anywhere in the solver. All
  budgets are counted work units (line solves, CDCL conflicts), so two runs
  of the same input produce byte-identical output.
- Global work budget plus a per-puzzle cap, so one very hard puzzle cannot
  starve the rest of the set. The whole 10-puzzle practice set runs in
  about 17 seconds, well inside the 60-second wall.

## Practice results (grade-local, `--driver process`)

- Score **500,000** (5 of 10 grids solved: i001, i002, i003, i004, i006).
- Fresh sets (new draws, same tiers — the final uses a new draw):
  **500,000 / 500,000 / 500,000, average 500,000**, vs v2's
  500,000 / 500,000 / 400,000 (average 467,000). The gain is one extra
  tier 40-50 grid in the third fresh set (v2 solved none there).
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
