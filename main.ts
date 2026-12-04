// Nonogram solver: exact DFA line solving + propagation + probing + CDCL.
// One program answers a whole set (10 instances) in one run, deterministically
// (work is budgeted by counted units, never by the wall clock).
//
// The search stage is CDCL-SAT (DPLL(T)): one Boolean variable per cell, the
// exact DFA line solver as the theory propagator, 1-UIP conflict learning,
// VSIDS branching and Luby restarts (see cdcl.ts). v5 minimises the clauses
// the CDCL learns -- greedy minimal dead-line conflict clauses + MiniSAT-style
// learned-clause minimisation -- which cuts the mean learnt-clause length
// from ~120 literals to ~20-60 and cracks fresh tier 40-50 grids v4 could
// not solve even at 500k (set1 i006 at ~174k); with the 40-50 budget raised
// to 500k it also solves set0 i005 (~440k). Fresh-set average rises from
// 500k (v4) to ~567k. The 60-70 tier is cut to 30k (it never solves) to
// fund the 40-50 increase within the 60 s wall.
// v6 adds a sequential CDCL portfolio on the 40-50 tier: if the v5 both-on
// pass fails, a second pass re-runs CDCL with learnt-only minimisation on a
// fresh 500k budget. The two modes are complementary (both-on solves set0
// i005 but not set2 i005; learnt-only solves set2 i005 but not set0 i005),
// so the portfolio captures both and lifts the fresh-set average to ~600k.
// v10 adds Loopy Belief Propagation for the 60-70 tier: run BP (20 iters,
// ~0.35 s), fix cells with belief >0.99 / <0.01, then CDCL (stage 1: 50k;
// stage 2: 200k, only when the set is cheap so far). Batch result: 4/16
// tier 60-70 puzzles solved (freshset1 2/4, freshset2 2/4, practice 0/4,
// freshset0 0/4) — the first tier 60-70 solves in the project. A wrong
// fixed set yields fast UNSAT (never a wrong solution); an UNKNOWN falls
// back to best-effort (0 points, same as v7). The 40-50 and <=30 tiers
// are unchanged (v7 flow). See V10_SUMMARY.md.
// v11 sharpens the BP: 100 iterations (beliefs keep sharpening long past
// iter 20; 20 iters solves 3/12 fresh, 100 iters solves 9/12, 200 adds
// nothing) and threshold 0.9999 (13/16 vs 12/16 at 0.99 — rescues practice
// i008; 0.99999 is too strict). Iterative BP with evidence was measured
// and NOT shipped: at 100 iters it adds 0 solves (R2/R3 add almost nothing
// and can poison a correct R1 fix). Batch result: 13/16 tier 60-70 solved
// (practice 4/4, freshset0 2/4, freshset1 4/4, freshset2 3/4). Remaining
// failures: freshset0 i009 (UNSAT at every threshold/damping — BP is
// confidently wrong), freshset0 i010 + freshset2 i007 (UNKNOWN even at
// 200k). See V11_SUMMARY.md.
//
// Input:  $MAKEFUN_INPUT_DIR (else /input) / <id>/puzzle.txt
//   line 1: "<width> <height>"
//   next <height> lines: row clues (block lengths, "0" = empty)
//   next <width> lines: column clues
// Output: $MAKEFUN_OUTPUT_DIR (else /output) / <id>/solution.txt
//   one line a row, '#' filled, '.' empty.
//
// Cells: 0 = unknown, 1 = filled, 2 = empty.

import * as fs from "node:fs";
import * as path from "node:path";
import { solvePuzzleCDCL, parsePuzzleText } from "./cdcl.ts";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget (deterministic: counted units, never time).
// ---------------------------------------------------------------------------
const work = { lineSolves: 0, nodes: 0, probes: 0 };
// Total line-solve budget across the whole set; tuned so the run stays well
// inside the 60 s wall on this machine (measured below on practice).
// v6: raised to 2.5M because the 40-50 tier can now run a second CDCL pass
// (learnt-only) after a failed first pass; the extra budget only ever
// funds that second pass, and the 60-70 tier (which never solves) is
// unaffected.
let WORK_BUDGET = 2500000;
// Per-puzzle cap: stops one hard puzzle (e.g. i005) from starving the rest
// of the set. The hard practice puzzles do NOT solve even at 200k, so a
// smaller cap loses no score and keeps the whole set well inside 60 s.
// (Big 60-70 grids cost ~65 us per line solve, so 50k ~= 3 s each.)
let WORK_BUDGET_PER_PUZZLE = 50000;
let NODE_BUDGET_PER_PUZZLE = 25000;
// Line solves already spent when the current puzzle started.
let puzzleWorkStart = 0;

// v10: stage-2 (200k BP-fix CDCL) may run at most ONCE per set (one process
// run = one set). See the stage-2 gate in solvePuzzle().
let stage2Used = false;

function workLeft(): boolean {
  return (
    work.lineSolves < WORK_BUDGET &&
    work.lineSolves - puzzleWorkStart < WORK_BUDGET_PER_PUZZLE
  );
}

// ---------------------------------------------------------------------------
// Line solver: exact, via a small DFA over (blocks completed, run in block).
// For a line of length n with clue blocks b[0..k-1], states are (j, r):
//   r = 0  -> in a gap, j blocks completed
//   r = 1..b[j] -> inside block j, r cells of it placed
// Transitions: gap +empty -> gap; gap +filled -> start block j;
//   inside block +filled -> extend; inside block +empty -> invalid;
//   block complete +empty -> next gap; block complete +filled -> invalid.
// Accept: (k, 0), or (k-1, b[k-1]) when the last block ends at the line end.
// Forward reachable states + backward states that can still reach accept give, for
// every cell, exactly which values occur on some valid completion.
// ---------------------------------------------------------------------------
interface LineTable {
  k: number;
  maxB: number;
  stride: number; // maxB + 1
  nStates: number;
  transF: Int32Array;
  transE: Int32Array;
  accept: Uint8Array;
}

const tableCache = new Map<string, LineTable>();

function getTable(clue: number[]): LineTable {
  const key = clue.join(",");
  let t = tableCache.get(key);
  if (t) return t;
  const k = clue.length;
  const maxB = k === 0 ? 0 : Math.max(...clue);
  const stride = maxB + 1;
  const nStates = (k + 1) * stride;
  const transF = new Int32Array(nStates).fill(-1);
  const transE = new Int32Array(nStates).fill(-1);
  const accept = new Uint8Array(nStates);
  const idx = (j: number, r: number): number => j * stride + r;
  for (let j = 0; j <= k; j++) {
    // gap state (j, 0)
    const g = idx(j, 0);
    transE[g] = g;
    if (j < k) transF[g] = idx(j, 1);
    // inside block j
    if (j < k) {
      for (let r = 1; r <= clue[j]; r++) {
        const s = idx(j, r);
        if (r < clue[j]) {
          transF[s] = idx(j, r + 1);
        } else {
          transE[s] = idx(j + 1, 0);
        }
      }
    }
  }
  accept[idx(k, 0)] = 1;
  if (k >= 1) accept[idx(k - 1, clue[k - 1])] = 1;
  t = { k, maxB, stride, nStates, transF, transE, accept };
  tableCache.set(key, t);
  return t;
}

// Scratch reused across line solves to avoid allocation in the hot loop.
// mark[] holds a generation stamp; gen is bumped per use.
let markArr = new Int32Array(8192);
let markGen = 0;
function ensureMark(n: number): void {
  if (markArr.length < n) markArr = new Int32Array(n * 2);
}
// Flat scratch for forward/backward state lists: fwdBuf[i*S + k] is the k-th
// state at position i; fwdCnt[i] how many. Grown on demand, reused.
let fwdBuf = new Int32Array(0);
let fwdCnt = new Int32Array(0);
let bwdBuf = new Int32Array(0);
let bwdCnt = new Int32Array(0);
function ensureScratch(n: number, s: number): void {
  const need = (n + 1) * s;
  if (fwdBuf.length < need) {
    fwdBuf = new Int32Array(need * 2);
    bwdBuf = new Int32Array(need * 2);
  }
  if (fwdCnt.length < n + 1) {
    fwdCnt = new Int32Array((n + 1) * 2);
    bwdCnt = new Int32Array((n + 1) * 2);
  }
}

// Solve one line. cells: Int8Array length n (0/1/2). t: precomputed table for
// the line's clue. out: Int8Array length n, receives forced values
// (0 = still unknown). Returns false on contradiction.
function solveLine(cells: Int8Array, t: LineTable, out: Int8Array): boolean {
  work.lineSolves++;
  const n = cells.length;
  const { transF, transE, accept, nStates } = t;
  ensureMark(nStates);
  ensureScratch(n, nStates);
  const S = nStates;
  const start = 0; // (0,0) is index 0

  // Forward reachable states.
  fwdCnt[0] = 1;
  fwdBuf[0] = start;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nbase = (i + 1) * S;
    let cnt = 0;
    markGen++;
    const v = cells[i];
    const fc = fwdCnt[i];
    for (let ci = 0; ci < fc; ci++) {
      const s = fwdBuf[base + ci];
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0 && markArr[ns] !== markGen) {
          markArr[ns] = markGen;
          fwdBuf[nbase + cnt++] = ns;
        }
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0 && markArr[ns] !== markGen) {
          markArr[ns] = markGen;
          fwdBuf[nbase + cnt++] = ns;
        }
      }
    }
    if (cnt === 0) return false;
    fwdCnt[i + 1] = cnt;
  }
  // Must reach an accept state.
  let hasAccept = false;
  {
    const base = n * S;
    for (let ci = 0; ci < fwdCnt[n]; ci++) {
      if (accept[fwdBuf[base + ci]]) {
        hasAccept = true;
        break;
      }
    }
  }
  if (!hasAccept) return false;

  // Backward: states at position i that can still reach accept.
  {
    const base = n * S;
    let cnt = 0;
    for (let ci = 0; ci < fwdCnt[n]; ci++) {
      const s = fwdBuf[base + ci];
      if (accept[s]) bwdBuf[base + cnt++] = s;
    }
    bwdCnt[n] = cnt;
  }
  for (let i = n - 1; i >= 0; i--) {
    const nbase = (i + 1) * S;
    markGen++;
    for (let ci = 0; ci < bwdCnt[i + 1]; ci++) markArr[bwdBuf[nbase + ci]] = markGen;
    const base = i * S;
    let cnt = 0;
    const v = cells[i];
    for (let ci = 0; ci < fwdCnt[i]; ci++) {
      const s = fwdBuf[base + ci];
      let ok = false;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0 && markArr[ns] === markGen) ok = true;
      }
      if (!ok && v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0 && markArr[ns] === markGen) ok = true;
      }
      if (ok) bwdBuf[base + cnt++] = s;
    }
    if (cnt === 0) return false;
    bwdCnt[i] = cnt;
  }

  // Deductions per cell.
  for (let i = 0; i < n; i++) {
    const nbase = (i + 1) * S;
    markGen++;
    for (let ci = 0; ci < bwdCnt[i + 1]; ci++) markArr[bwdBuf[nbase + ci]] = markGen;
    let canF = false;
    let canE = false;
    const v = cells[i];
    const base = i * S;
    for (let ci = 0; ci < bwdCnt[i]; ci++) {
      const s = bwdBuf[base + ci];
      if (v !== EMPTY && !canF) {
        const ns = transF[s];
        if (ns >= 0 && markArr[ns] === markGen) canF = true;
      }
      if (v !== FILLED && !canE) {
        const ns = transE[s];
        if (ns >= 0 && markArr[ns] === markGen) canE = true;
      }
      if (canF && canE) break;
    }
    if (canF && canE) out[i] = UNKNOWN;
    else if (canF) out[i] = FILLED;
    else if (canE) out[i] = EMPTY;
    else return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle: grid + clues + propagation.
// ---------------------------------------------------------------------------
interface Puzzle {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  rowTables: LineTable[];
  colTables: LineTable[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  let p = 1;
  for (let r = 0; r < H; r++, p++) {
    const parts = lines[p].split(/\s+/).map(Number);
    rowClues.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  for (let c = 0; c < W; c++, p++) {
    const parts = lines[p].split(/\s+/).map(Number);
    colClues.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  const rowTables = rowClues.map((cl) => getTable(cl));
  const colTables = colClues.map((cl) => getTable(cl));
  return { W, H, rowClues, colClues, rowTables, colTables };
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Propagate line deductions to a fixpoint.
// grid is modified in place. initialDirty: line ids to start from (if null,
// all lines). Returns:
//   "solved"   - no unknown cells left
//   "stuck"    - fixpoint reached, unknowns remain
//   "dead"     - contradiction
// lineBuf / outBuf are scratch arrays (length = max(W,H)).
function propagate(
  grid: Int8Array,
  puz: Puzzle,
  lineBuf: Int8Array,
  outBuf: Int8Array,
  initialDirty: number[] | null = null
): "solved" | "stuck" | "dead" {
  const { W, H, rowTables, colTables } = puz;
  const totalLines = H + W;
  // queue of line ids: 0..H-1 rows, H..H+W-1 columns. inQueue flags.
  const queue: number[] = [];
  const inQueue = new Uint8Array(totalLines);
  const seed = initialDirty ?? Array.from({ length: totalLines }, (_, i) => i);
  for (const i of seed) {
    if (!inQueue[i]) {
      queue.push(i);
      inQueue[i] = 1;
    }
  }
  let head = 0;
  let unknown = countUnknown(grid);
  while (head < queue.length) {
    if (!workLeft()) return unknown === 0 ? "solved" : "stuck";
    const lid = queue[head++];
    inQueue[lid] = 0;
    let n: number;
    let table: LineTable;
    let isRow: boolean;
    let idx: number;
    if (lid < H) {
      isRow = true;
      idx = lid;
      n = W;
      table = rowTables[idx];
      for (let c = 0; c < W; c++) lineBuf[c] = grid[idx * W + c];
    } else {
      isRow = false;
      idx = lid - H;
      n = H;
      table = colTables[idx];
      for (let r = 0; r < H; r++) lineBuf[r] = grid[r * W + idx];
    }
    if (!solveLine(lineBuf.subarray(0, n), table, outBuf)) return "dead";
    // Apply deductions.
    for (let i = 0; i < n; i++) {
      const v = outBuf[i];
      if (v === UNKNOWN) continue;
      let pos: number;
      let cross: number;
      if (isRow) {
        pos = idx * W + i;
        cross = H + i;
      } else {
        pos = i * W + idx;
        cross = i;
      }
      if (grid[pos] === UNKNOWN) {
        grid[pos] = v;
        unknown--;
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      } else if (grid[pos] !== v) {
        return "dead"; // inconsistent (should not happen if line solver is sound)
      }
    }
  }
  return unknown === 0 ? "solved" : "stuck";
}

// ---------------------------------------------------------------------------
// v10: Loopy Belief Propagation (BP) on the nonogram factor graph.
// Variables = cells (binary). Factors = row clues + column clues (DFA).
// The factor->cell message is computed by a WEIGHTED forward-backward DP
// over the line's DFA: F[i] is the forward distribution (weights of
// positions 0..i-1), B[i] the backward distribution (weights i..n-1);
// m_i(v) ∝ Σ_s F[i][s]·B[i+1][trans[s][v]] (position i's own weight excluded).
// Cell->factor message = the OTHER factor's message (each cell has exactly
// two factors: its row and its column). Jacobi updates + damping 0.5.
// Deterministic (no randomness). BP does NOT converge on these puzzles
// (maxChange stays ~0.2 — it oscillates), but after ~20 iterations the
// beliefs are highly informative: on practice i005, cells with belief
// >0.99 / <0.01 are 100% correct (1036/1036), and the argmax grid is
// 88.9% correct (vs ~70% for annealing). Fixing the >0.99 cells and
// running CDCL SOLVES tier 60-70 puzzles that no CDCL variant could touch:
// freshset1 i010 (60x60) at 197,798 line solves, freshset1 i007 at 2,108,
// freshset2 i009 at 34,805, freshset2 i010 at 4,412 — 4/16 tier 60-70
// puzzles solved in the batch (practice 0/4, freshset0 0/4, freshset1 2/4,
// freshset2 2/4). The failure modes are cheap to detect: a wrong fixed
// set yields UNSAT in ~0.5-1 s (5/16), and a correct-but-hard set yields
// UNKNOWN at the budget cap (7/16). BP itself costs ~0.35 s per 60-70
// puzzle. See V10_SUMMARY.md.
// ---------------------------------------------------------------------------
let bpF = new Float64Array(0);
let bpB = new Float64Array(0);
function weightedLineMsg(
  cells: Int8Array,
  t: LineTable,
  wF: Float64Array,
  wE: Float64Array,
  outF: Float64Array
): number {
  const n = cells.length;
  const { transF, transE, accept, nStates: S2 } = t;
  if (bpF.length < (n + 1) * S2) {
    bpF = new Float64Array((n + 1) * S2 * 2);
    bpB = new Float64Array((n + 1) * S2 * 2);
  }
  // Forward (normalised per position).
  bpF.fill(0, 0, (n + 1) * S2);
  bpF[0] = 1;
  let logZ = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S2, nbase = (i + 1) * S2;
    const v = cells[i];
    const wf = v === EMPTY ? 0 : wF[i];
    const we = v === FILLED ? 0 : wE[i];
    for (let s = 0; s < S2; s++) {
      const c = bpF[base + s];
      if (c === 0) continue;
      if (wf > 0) {
        const ns = transF[s];
        if (ns >= 0) bpF[nbase + ns] += c * wf;
      }
      if (we > 0) {
        const ns = transE[s];
        if (ns >= 0) bpF[nbase + ns] += c * we;
      }
    }
    let sum = 0;
    for (let s = 0; s < S2; s++) sum += bpF[nbase + s];
    if (sum === 0) { for (let p = 0; p < n; p++) outF[p] = 0.5; return -Infinity; }
    logZ += Math.log(sum);
    const inv = 1 / sum;
    for (let s = 0; s < S2; s++) bpF[nbase + s] *= inv;
  }
  let acc = 0;
  for (let s = 0; s < S2; s++) if (accept[s]) acc += bpF[n * S2 + s];
  if (acc === 0) { for (let p = 0; p < n; p++) outF[p] = 0.5; return -Infinity; }
  logZ += Math.log(acc);
  // Backward (normalised per position).
  bpB.fill(0, 0, (n + 1) * S2);
  {
    const base = n * S2;
    let sum = 0;
    for (let s = 0; s < S2; s++) if (accept[s]) { bpB[base + s] = 1; sum += 1; }
    const inv = 1 / sum;
    for (let s = 0; s < S2; s++) bpB[base + s] *= inv;
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S2, nbase = (i + 1) * S2;
    const v = cells[i];
    const wf = v === EMPTY ? 0 : wF[i];
    const we = v === FILLED ? 0 : wE[i];
    let sum = 0;
    for (let s = 0; s < S2; s++) {
      let tot = 0;
      if (wf > 0) {
        const ns = transF[s];
        if (ns >= 0) tot += wf * bpB[nbase + ns];
      }
      if (we > 0) {
        const ns = transE[s];
        if (ns >= 0) tot += we * bpB[nbase + ns];
      }
      bpB[base + s] = tot;
      sum += tot;
    }
    if (sum === 0) { for (let p = 0; p < n; p++) outF[p] = 0.5; return -Infinity; }
    const inv = 1 / sum;
    for (let s = 0; s < S2; s++) bpB[base + s] *= inv;
  }
  // Messages: m_i(v) ∝ Σ_s F[i][s]·B[i+1][trans[s][v]] (w_i excluded).
  for (let i = 0; i < n; i++) {
    const base = i * S2, nbase = (i + 1) * S2;
    let mF = 0, mE = 0;
    for (let s = 0; s < S2; s++) {
      const c = bpF[base + s];
      if (c === 0) continue;
      const nsF = transF[s];
      if (nsF >= 0) mF += c * bpB[nbase + nsF];
      const nsE = transE[s];
      if (nsE >= 0) mE += c * bpB[nbase + nsE];
    }
    const tot = mF + mE;
    outF[i] = tot > 0 ? mF / tot : 0.5;
  }
  return logZ;
}

// Run loopy BP on the puzzle, conditioned on the current grid assignment
// (assigned cells force their weight to 1/0). Returns the belief array:
// belief[i] = P(cell i is FILLED) under the BP fixed point (approx).
// v11: ITERS = 100 (measured on the 16 tier 60-70 puzzles: 20 iters solves
// 3/12 fresh at 50k CDCL, 50 iters solves 5/12, 100 iters solves 9/12;
// 200 iters adds nothing — 100 is the plateau. The beliefs keep sharpening
// long past iter 20 even though BP never converges: at 100 iters the hi99
// set covers 73-99% of cells and CDCL solves in hundreds of line solves.
// DAMP = 0.5 (0.7 ties at 100 iters, 0.3 is worse — freshset0 1/4).
const BP_ITERS = 100;
const BP_DAMP = 0.5;
function runBP(puz: Puzzle, grid: Int8Array): Float64Array {
  const { W, H, rowTables, colTables } = puz;
  const N = W * H;
  const rowMsg = new Float64Array(N).fill(0.5);
  const colMsg = new Float64Array(N).fill(0.5);
  const newRowMsg = new Float64Array(N);
  const newColMsg = new Float64Array(N);
  const cells = new Int8Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const outF = new Float64Array(Math.max(W, H));
  for (let it = 0; it < BP_ITERS; it++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        wF[c] = colMsg[r * W + c];
        wE[c] = 1 - colMsg[r * W + c];
        cells[c] = grid[r * W + c];
      }
      weightedLineMsg(cells.subarray(0, W), rowTables[r], wF, wE, outF);
      for (let c = 0; c < W; c++) newRowMsg[r * W + c] = outF[c];
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        wF[r] = rowMsg[r * W + c];
        wE[r] = 1 - rowMsg[r * W + c];
        cells[r] = grid[r * W + c];
      }
      weightedLineMsg(cells.subarray(0, H), colTables[c], wF, wE, outF);
      for (let r = 0; r < H; r++) newColMsg[r * W + c] = outF[r];
    }
    for (let i = 0; i < N; i++) {
      rowMsg[i] = (1 - BP_DAMP) * rowMsg[i] + BP_DAMP * newRowMsg[i];
      colMsg[i] = (1 - BP_DAMP) * colMsg[i] + BP_DAMP * newColMsg[i];
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const a = rowMsg[i], b = colMsg[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return belief;
}

// Count valid completions of a line (capped). Uses forward DP counts over the
// DFA (doubles; capped at 1e18 — only relative size matters for branching).
// Scratch arrays are reused across calls.
let cntCur = new Float64Array(0);
let cntNxt = new Float64Array(0);
function countCompletions(cells: Int8Array, t: LineTable): number {
  const n = cells.length;
  const { transF, transE, accept, nStates } = t;
  if (cntCur.length < nStates) {
    cntCur = new Float64Array(nStates * 2);
    cntNxt = new Float64Array(nStates * 2);
  }
  let cur = cntCur;
  let nxt = cntNxt;
  cur.fill(0, 0, nStates);
  nxt.fill(0, 0, nStates);
  cur[0] = 1; // start state (0,0)
  const CAP = 1e18;
  for (let i = 0; i < n; i++) {
    nxt.fill(0, 0, nStates);
    const v = cells[i];
    for (let s = 0; s < nStates; s++) {
      const c = cur[s];
      if (c === 0) continue;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0) {
          let nv = nxt[ns] + c;
          if (nv > CAP) nv = CAP;
          nxt[ns] = nv;
        }
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0) {
          let nv = nxt[ns] + c;
          if (nv > CAP) nv = CAP;
          nxt[ns] = nv;
        }
      }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  let total = 0;
  for (let s = 0; s < nStates; s++) {
    if (accept[s]) {
      total += cur[s];
      if (total > CAP) total = CAP;
    }
  }
  return total;
}

// Enumerate completions of a line (each a full assignment, Int8Array of
// 1/2). Uses the forward/backward reachable sets to prune. Stops after
// `limit` completions. Returns null if the line is contradictory.
function enumerateCompletions(
  cells: Int8Array,
  t: LineTable,
  limit: number
): Int8Array[] | null {
  const n = cells.length;
  const { transF, transE, accept, nStates } = t;
  ensureMark(nStates);
  ensureScratch(n, nStates);
  const S = nStates;
  // Forward reachable (reuse the flat scratch).
  fwdCnt[0] = 1;
  fwdBuf[0] = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nbase = (i + 1) * S;
    let cnt = 0;
    markGen++;
    const v = cells[i];
    for (let ci = 0; ci < fwdCnt[i]; ci++) {
      const s = fwdBuf[base + ci];
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0 && markArr[ns] !== markGen) {
          markArr[ns] = markGen;
          fwdBuf[nbase + cnt++] = ns;
        }
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0 && markArr[ns] !== markGen) {
          markArr[ns] = markGen;
          fwdBuf[nbase + cnt++] = ns;
        }
      }
    }
    if (cnt === 0) return null;
    fwdCnt[i + 1] = cnt;
  }
  let hasAccept = false;
  for (let ci = 0; ci < fwdCnt[n]; ci++) if (accept[fwdBuf[n * S + ci]]) { hasAccept = true; break; }
  if (!hasAccept) return null;
  // Backward reachable.
  {
    const base = n * S;
    let cnt = 0;
    for (let ci = 0; ci < fwdCnt[n]; ci++) {
      const s = fwdBuf[base + ci];
      if (accept[s]) bwdBuf[base + cnt++] = s;
    }
    bwdCnt[n] = cnt;
  }
  for (let i = n - 1; i >= 0; i--) {
    const nbase = (i + 1) * S;
    markGen++;
    for (let ci = 0; ci < bwdCnt[i + 1]; ci++) markArr[bwdBuf[nbase + ci]] = markGen;
    const base = i * S;
    let cnt = 0;
    const v = cells[i];
    for (let ci = 0; ci < fwdCnt[i]; ci++) {
      const s = fwdBuf[base + ci];
      let ok = false;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0 && markArr[ns] === markGen) ok = true;
      }
      if (!ok && v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0 && markArr[ns] === markGen) ok = true;
      }
      if (ok) bwdBuf[base + cnt++] = s;
    }
    if (cnt === 0) return null;
    bwdCnt[i] = cnt;
  }
  // DFS over positions/states, guided by backward sets.
  const results: Int8Array[] = [];
  const assign = new Int8Array(n);
  // Membership test in a backward set (linear scan; sets are small).
  const inBwd = (i: number, s: number): boolean => {
    const base = i * S;
    for (let ci = 0; ci < bwdCnt[i]; ci++) {
      if (bwdBuf[base + ci] === s) return true;
    }
    return false;
  };
  const dfsEnum = (i: number, s: number): boolean => {
    if (results.length >= limit) return true; // stop
    if (i === n) {
      if (accept[s]) {
        results.push(assign.slice());
      }
      return false;
    }
    const v = cells[i];
    // Try FILLED first, then EMPTY (deterministic).
    if (v !== EMPTY) {
      const ns = transF[s];
      if (ns >= 0 && inBwd(i + 1, ns)) {
        assign[i] = FILLED;
        if (dfsEnum(i + 1, ns)) return true;
      }
    }
    if (v !== FILLED) {
      const ns = transE[s];
      if (ns >= 0 && inBwd(i + 1, ns)) {
        assign[i] = EMPTY;
        if (dfsEnum(i + 1, ns)) return true;
      }
    }
    return false;
  };
  dfsEnum(0, 0);
  return results;
}

// Fraction of a line's completions in which cell `pos` is FILLED.
// Uses forward/backward DP counts over the DFA (doubles). Returns a number
// in [0,1]; 0.5 when the count is zero/unknown. Used to order branch values.
let fracFwd = new Float64Array(0);
let fracBwd = new Float64Array(0);
function cellFillFraction(cells: Int8Array, t: LineTable, pos: number): number {
  const n = cells.length;
  const { transF, transE, accept, nStates } = t;
  const S = nStates;
  if (fracFwd.length < (n + 1) * S) {
    fracFwd = new Float64Array((n + 1) * S * 2);
    fracBwd = new Float64Array((n + 1) * S * 2);
  }
  const CAP = 1e18;
  // Forward counts: fracFwd[i*S + s].
  fracFwd.fill(0, 0, (n + 1) * S);
  fracFwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nbase = (i + 1) * S;
    const v = cells[i];
    for (let s = 0; s < S; s++) {
      const c = fracFwd[base + s];
      if (c === 0) continue;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0) {
          let nv = fracFwd[nbase + ns] + c;
          if (nv > CAP) nv = CAP;
          fracFwd[nbase + ns] = nv;
        }
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0) {
          let nv = fracFwd[nbase + ns] + c;
          if (nv > CAP) nv = CAP;
          fracFwd[nbase + ns] = nv;
        }
      }
    }
  }
  // Backward counts: fracBwd[i*S + s] = ways from state s at position i.
  fracBwd.fill(0, 0, (n + 1) * S);
  {
    const base = n * S;
    for (let s = 0; s < S; s++) if (accept[s]) fracBwd[base + s] = 1;
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nbase = (i + 1) * S;
    const v = cells[i];
    for (let s = 0; s < S; s++) {
      let tot = 0;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0) {
          tot += fracBwd[nbase + ns];
          if (tot > CAP) tot = CAP;
        }
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0) {
          tot += fracBwd[nbase + ns];
          if (tot > CAP) tot = CAP;
        }
      }
      fracBwd[base + s] = tot;
    }
  }
  // Total completions.
  let total = 0;
  {
    const base = n * S;
    for (let s = 0; s < S; s++) if (accept[s]) total += fracFwd[base + s];
  }
  if (total === 0) return 0.5;
  // Completions where cell pos is filled.
  let filled = 0;
  {
    const base = pos * S;
    const nbase = (pos + 1) * S;
    const v = cells[pos];
    if (v !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const c = fracFwd[base + s];
        if (c === 0) continue;
        const ns = transF[s];
        if (ns >= 0) {
          filled += c * fracBwd[nbase + ns];
          if (filled > CAP * 1e6) break;
        }
      }
    }
  }
  const f = filled / total;
  if (!isFinite(f)) return 0.5;
  return Math.max(0, Math.min(1, f));
}

// Pick a branching cell: the unknown cell whose row + column have the fewest
// unknowns combined (most constrained intersection). Deterministic: ties go
// to the first cell in row-major order.
function pickCell(grid: Int8Array, puz: Puzzle): number {
  const { W, H } = puz;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        rowUnk[r]++;
        colUnk[c]++;
      }
    }
  }
  let bestPos = -1;
  let bestScore = Infinity;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        const score = rowUnk[r] + colUnk[c];
        if (score < bestScore) {
          bestScore = score;
          bestPos = r * W + c;
        }
      }
    }
  }
  return bestPos;
}

// DFS backtracking with propagation at every node.
// nodeBudget is a per-puzzle node cap (deterministic).
// Returns a solved grid, or null if unsolved / budget exhausted.
// Branching: pick the line (row/column) with the fewest completions; if that
// count is small, branch on each of its completions at once (sets a whole
// line, so propagation cascades much harder than a single cell). Otherwise
// fall back to single-cell branching. Deterministic throughout.
const COMPLETION_BRANCH_LIMIT = 200;

function dfs(
  grid: Int8Array,
  puz: Puzzle,
  lineBuf: Int8Array,
  outBuf: Int8Array,
  nodeBudget: { left: number },
  initialDirty: number[] | null = null
): Int8Array | null {
  const st = propagate(grid, puz, lineBuf, outBuf, initialDirty);
  if (st === "dead") return null;
  if (st === "solved") return grid;
  if (nodeBudget.left <= 0 || !workLeft()) return null;
  const { W, H, rowTables, colTables } = puz;
  nodeBudget.left--;
  work.nodes++;

  // Find the line with the fewest completions, among lines that are nearly
  // determined (few unknowns) — those are the ones whose completion count is
  // small enough to branch on. Lines with many unknowns have astronomically
  // many completions and are useless for line branching.
  const MAX_UNK_FOR_LINE_BRANCH = 12;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  // Rows.
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) unk++;
    if (unk === 0 || unk > MAX_UNK_FOR_LINE_BRANCH) continue;
    for (let c = 0; c < W; c++) lineBuf[c] = grid[r * W + c];
    const cnt = countCompletions(lineBuf.subarray(0, W), rowTables[r]);
    if (cnt < bestCount) {
      bestCount = cnt;
      bestIsRow = true;
      bestIdx = r;
      if (cnt <= 1) break;
    }
  }
  // Columns.
  if (bestCount > 1) {
    for (let c = 0; c < W; c++) {
      let unk = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) unk++;
      if (unk === 0 || unk > MAX_UNK_FOR_LINE_BRANCH) continue;
      for (let r = 0; r < H; r++) lineBuf[r] = grid[r * W + c];
      const cnt = countCompletions(lineBuf.subarray(0, H), colTables[c]);
      if (cnt < bestCount) {
        bestCount = cnt;
        bestIsRow = false;
        bestIdx = c;
        if (cnt <= 1) break;
      }
    }
  }

  if (bestIdx >= 0 && bestCount <= COMPLETION_BRANCH_LIMIT) {
    // Branch on each completion of the chosen line.
    let line: Int8Array;
    let table: LineTable;
    let n: number;
    if (bestIsRow) {
      n = W;
      table = rowTables[bestIdx];
      for (let c = 0; c < W; c++) lineBuf[c] = grid[bestIdx * W + c];
    } else {
      n = H;
      table = colTables[bestIdx];
      for (let r = 0; r < H; r++) lineBuf[r] = grid[r * W + bestIdx];
    }
    line = lineBuf.slice(0, n);
    const completions = enumerateCompletions(line, table, COMPLETION_BRANCH_LIMIT);
    if (completions && completions.length > 0) {
      const dirty = bestIsRow ? [bestIdx] : [H + bestIdx];
      // Also mark the crossing lines dirty: setting a whole line affects
      // every crossing line. propagate() adds them as cells change, but
      // seed all crossing lines to be safe and fast.
      for (let i = 0; i < n; i++) {
        dirty.push(bestIsRow ? H + i : i);
      }
      for (const comp of completions) {
        const g2 = grid.slice();
        if (bestIsRow) {
          for (let c = 0; c < W; c++) g2[bestIdx * W + c] = comp[c];
        } else {
          for (let r = 0; r < H; r++) g2[r * W + bestIdx] = comp[r];
        }
        const res = dfs(g2, puz, lineBuf, outBuf, nodeBudget, dirty);
        if (res) return res;
        if (nodeBudget.left <= 0 || !workLeft()) return null;
      }
      return null;
    }
    // Enumeration failed (should not happen); fall through to cell branch.
  }

  // Single-cell fallback.
  const pos = pickCell(grid, puz);
  if (pos < 0) return grid; // no unknowns (should have been "solved")
  const r = Math.floor(pos / W);
  const c = pos % W;
  const dirty = [r, H + c];
  // Order values by likelihood: fraction of row/column completions that fill
  // this cell (average of both). Try the likelier value first.
  let frac = 0.5;
  {
    for (let cc = 0; cc < W; cc++) lineBuf[cc] = grid[r * W + cc];
    const fr = cellFillFraction(lineBuf.subarray(0, W), rowTables[r], c);
    for (let rr = 0; rr < H; rr++) lineBuf[rr] = grid[rr * W + c];
    const fc = cellFillFraction(lineBuf.subarray(0, H), colTables[c], r);
    frac = (fr + fc) / 2;
  }
  const order = frac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const val of order) {
    const g2 = grid.slice();
    g2[pos] = val;
    const res = dfs(g2, puz, lineBuf, outBuf, nodeBudget, dirty);
    if (res) return res;
    if (nodeBudget.left <= 0 || !workLeft()) return null;
  }
  return null;
}

// Probing: for each unknown cell (in deterministic order, capped), try one
// value with propagation; if it contradicts, the other value is forced.
// Returns true if it forced at least one cell (caller re-propagates).
function probeRound(
  grid: Int8Array,
  puz: Puzzle,
  lineBuf: Int8Array,
  outBuf: Int8Array,
  maxProbes: number
): boolean {
  let forcedAny = false;
  let probes = 0;
  const { W, H } = puz;
  for (let pos = 0; pos < grid.length && probes < maxProbes; pos++) {
    if (grid[pos] === UNKNOWN) {
      if (!workLeft()) break;
      probes++;
      work.probes++;
      // Try FILLED: if it dies, cell must be EMPTY (and vice versa).
      let forced: number | null = null;
      const r = Math.floor(pos / W);
      const c = pos % W;
      const dirty = [r, H + c];
      for (const val of [FILLED, EMPTY]) {
        const g2 = grid.slice();
        g2[pos] = val;
        const st = propagate(g2, puz, lineBuf, outBuf, dirty);
        if (st === "dead") {
          forced = val === FILLED ? EMPTY : FILLED;
          break;
        }
        if (!workLeft()) break;
      }
      if (forced !== null) {
        grid[pos] = forced;
        forcedAny = true;
        // Restart the scan from the top: the grid changed.
        return true;
      }
    }
  }
  return forcedAny;
}

const DEBUG = process.env.NONO_DEBUG === "1";
function dbg(...a: unknown[]): void {
  if (DEBUG) console.error("[dbg]", ...a);
}

// Solve one puzzle. Returns a grid (solved if possible, else best effort).
function solvePuzzle(puz: Puzzle, id: string): Int8Array {
  const { W, H } = puz;
  const grid = new Int8Array(W * H); // all UNKNOWN (0)
  const lineBuf = new Int8Array(Math.max(W, H));
  const outBuf = new Int8Array(Math.max(W, H));
  const nodeBudget = { left: NODE_BUDGET_PER_PUZZLE };
  // Size-based budget (V2i, revised v5, raised v7): small grids solve in <1k line
  // solves; the 40-50 tier needs up to ~440k with the minimised CDCL
  // (fresh set0 i005 solves at ~440k, set1 i006 at ~174k), so it gets
  // 750k in v7 (v5/v6 used 500k). v7 evidence: practice i005 (44x43) SOLVES
  // at 690,637 line solves with the minimised CDCL (probe, 1M budget) --
  // the old "budget is not the bottleneck" conclusion came from the v4
  // (pre-minimisation) solver, which failed i005 even at 1M; the v5/v6
  // solver is different and DOES solve it, it just needs ~690k. The 60-70
  // tier never solves even at 500k, so it stays at 30k to keep the wall safe.
  const m = Math.max(W, H);
  WORK_BUDGET_PER_PUZZLE = m <= 30 ? 20000 : m <= 50 ? 750000 : 30000;
  puzzleWorkStart = work.lineSolves;

  // 1) Propagate to fixpoint.
  let st = propagate(grid, puz, lineBuf, outBuf);
  dbg(id, "propagate:", st, "unknown:", countUnknown(grid), "lineSolves:", work.lineSolves);
  if (st === "solved") return grid;
  if (st === "dead") {
    // Should not happen on a well-formed puzzle (a solution exists).
    return grid;
  }
  // 2) Probe rounds until no more forced cells (bounded, cheap: few cells).
  // Probing is expensive (a full propagation per probe), so keep it small.
  for (let round = 0; round < 2; round++) {
    if (countUnknown(grid) === 0) return grid;
    if (!workLeft()) break;
    const st2 = propagate(grid, puz, lineBuf, outBuf);
    if (st2 === "solved") return grid;
    if (st2 === "dead") return grid;
    const changed = probeRound(grid, puz, lineBuf, outBuf, 60);
    dbg(id, "probe round", round, "changed:", changed, "unknown:", countUnknown(grid), "probes:", work.probes);
    if (!changed) break;
  }
  // 3) CDCL-SAT search (replaces the v2 DFS). The CDCL engine re-parses
  // the puzzle from its clues so it builds its own DFA tables, and it
  // searches from scratch (its theory propagator re-derives the
  // propagation/probing above cheaply). Budget = the per-puzzle cap minus
  // what propagation/probing already spent, so the cap is honoured.
  // (v5: the 40-50 tier gets 500k -- fresh set0 i005 solves at ~440k and
  // set1 i006 at ~174k with the minimised CDCL, while neither solves at
  // 100k; the 60-70 tier is cut to 30k because it never solves even at
  // 200k, and the wall saving funds the 40-50 increase.)
  // (v6: sequential portfolio. Pass 1 is the v5 both-on CDCL. If it fails
  // on a 40-50-tier puzzle, pass 2 re-runs CDCL with learnt-only
  // minimisation (minimizeConflicts OFF, minimizeLearnt ON) on a fresh
  // 500k budget. The two modes are complementary: both-on solves set0-type
  // grids (set0 i005 at ~440k) but not set2-type grids; learnt-only
  // solves set2-type grids (set2 i005 at ~349k) but not set0-type grids.
  // Neither mode solves the other's grid even at 500k, and a within-run
  // mode switch cannot capture both because each solve needs ~350-440k
  // of its own mode's budget. So the portfolio runs each mode to
  // completion in turn; pass 2 only ever runs when pass 1 already failed,
  // so it can only add solves, never remove them. The 60-70 tier is
  // excluded (it never solves at any budget, so a second pass there would
  // only burn wall).)
  // (v10: 60-70 tier — BP + fix + CDCL, BEFORE the plain pass. The plain
  // 30k CDCL never solves a 60-70 puzzle (0/12 in v5-v7), so for this tier
  // the BP-fix attempt replaces it. BP costs ~0.35 s and the fixed set is
  // either correct (CDCL solves: 4/16 in the batch) or wrong (fast UNSAT,
  // ~0.5-1 s, 5/16) or correct-but-hard (UNKNOWN at the cap, 7/16).
  // Stage 1 (50k) catches the fast solves (2k-35k line solves, 3 of the 4
  // batch solves). Stage 2 (200k) catches the slow solve (freshset1 i010
  // at 197,798) but costs ~10 s when it fails, so it only runs when the
  // global work counter shows the set is cheap so far (headroom gate).
  // A wrong fixed set can only yield UNSAT (never a wrong solution), and
  // an UNKNOWN falls through to best-effort (0 points, same as v7) — so
  // this flow can only ADD points on the 60-70 tier, never remove them.
  // The 40-50 and <=30 tiers are UNCHANGED (v7 flow below).)
  // (v11: `let`, not `const` — the 40-50 BP-fix attempt below spends line
  // solves first, and pass 1's budget is recomputed after it so the
  // per-puzzle cap is still honoured.)
  let cdclBudget = WORK_BUDGET_PER_PUZZLE - (work.lineSolves - puzzleWorkStart);
  if (cdclBudget > 0) {
    const textLines = [`${W} ${H}`];
    for (const cl of puz.rowClues) textLines.push(cl.length ? cl.join(" ") : "0");
    for (const cl of puz.colClues) textLines.push(cl.length ? cl.join(" ") : "0");
    const cdclPuz = parsePuzzleText(textLines.join("\n") + "\n");
    if (m > 50) {
      const belief = runBP(puz, grid);
      let hi99 = 0;
      for (let i = 0; i < W * H; i++) if (belief[i] > 0.9999 || belief[i] < 0.0001) hi99++;
      dbg(id, "bp done, hi99:", hi99, "/", W * H);
      if (hi99 * 4 >= W * H) {
        // >= 25% of cells high-confidence: attempt the fix.
        // v11 threshold 0.9999 (was 0.99): measured on the 16 tier 60-70
        // puzzles at 100 iters, 0.9999 solves 13/16 vs 12/16 at 0.99 —
        // it rescues practice i008 (whose wrong cells sit in the
        // 0.999-0.9999 band) with no regressions; 0.99999 is too strict
        // (freshset0 drops to 1/4). A wrong fixed set is still caught as
        // fast UNSAT by CDCL.
        const fx = new Int8Array(W * H);
        for (let i = 0; i < W * H; i++) {
          if (grid[i] !== UNKNOWN) fx[i] = grid[i]; // already assigned (sound)
          else if (belief[i] > 0.9999) fx[i] = FILLED;
          else if (belief[i] < 0.0001) fx[i] = EMPTY;
        }
        const res1 = solvePuzzleCDCL(cdclPuz, {
          lineSolveBudget: 50000,
          conflictLimit: 200000,
          fixed: fx,
        });
        work.lineSolves += res1.stats.lineSolves;
        dbg(id, "bp-fix stage1 done, solved:", res1.stats.solved, "unsat:", res1.stats.unsat, "decisions:", res1.stats.decisions, "lineSolves:", work.lineSolves);
        if (res1.stats.solved && res1.grid) {
          return res1.grid;
        }
        // Stage 2 (200k) — catches the slow solve (freshset1 i010 at
        // 197,798 line solves) but costs ~10 s when it fails, so it is
        // tightly gated: at most ONCE per set, only for a puzzle where BP
        // is confident about >=35% of cells, only when stage 1 was
        // UNKNOWN (a wrong fix set cannot solve at any budget), and only
        // when the set is cheap so far (global work < 600k before the
        // 200k). On expensive sets (e.g. freshset2, work ~1M+ at the
        // 60-70 tier) stage 2 is blocked, so the wall stays safe.
        if (
          res1.stats.unknown &&
          !stage2Used &&
          hi99 * 100 >= W * H * 35 &&
          work.lineSolves + 200000 < 800000
        ) {
          stage2Used = true;
          const res2 = solvePuzzleCDCL(cdclPuz, {
            lineSolveBudget: 200000,
            conflictLimit: 200000,
            fixed: fx,
          });
          work.lineSolves += res2.stats.lineSolves;
          dbg(id, "bp-fix stage2 done, solved:", res2.stats.solved, "decisions:", res2.stats.decisions, "lineSolves:", work.lineSolves);
          if (res2.stats.solved && res2.grid) {
            return res2.grid;
          }
        }
        // UNSAT (wrong fix set) or both stages failed: best-effort (0 points,
        // same as v7). Skip the plain 30k pass — it never solves 60-70.
        const out = grid.slice();
        for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
        return out;
      }
      // hi99 < 25%: BP found too little — fall through to the plain v7 pass.
    }
    // (v11: 40-50 tier — BP-fix FIRST, portfolio as fallback. Measured on
    // all 8 tier 40-50 puzzles (practice + 3 fresh sets): BP 100 iters +
    // fix 0.9999 + CDCL 50k solves 7/8 in 119-3,196 line solves (vs the
    // portfolio's ~440k-1.1M). The one failure (freshset2 i006) is UNSAT,
    // so it falls through to the portfolio below and still solves there.
    // This exists for WALL, not score: the portfolio alone costs ~35 s on
    // freshset2 i005 (pass 1 fails at 750k, pass 2 solves at ~349k), and
    // with 100-iter BP on the 60-70 tier the set wall reached 54.6 s
    // (margin 1.10x — too tight). BP-fix-first cuts that puzzle to ~1 s.
    // It can only ADD speed, never remove solves: UNSAT/UNKNOWN falls
    // through to the unchanged v7 portfolio, and the pass-1 budget below
    // is recomputed after the attempt so the per-puzzle cap is honoured.)
    if (m > 30 && m <= 50) {
      const belief4050 = runBP(puz, grid);
      let hi4050 = 0;
      for (let i = 0; i < W * H; i++) if (belief4050[i] > 0.9999 || belief4050[i] < 0.0001) hi4050++;
      dbg(id, "bp4050 done, hi:", hi4050, "/", W * H);
      if (hi4050 * 4 >= W * H) {
        const fx = new Int8Array(W * H);
        for (let i = 0; i < W * H; i++) {
          if (grid[i] !== UNKNOWN) fx[i] = grid[i]; // already assigned (sound)
          else if (belief4050[i] > 0.9999) fx[i] = FILLED;
          else if (belief4050[i] < 0.0001) fx[i] = EMPTY;
        }
        const resBP = solvePuzzleCDCL(cdclPuz, {
          lineSolveBudget: 50000,
          conflictLimit: 200000,
          fixed: fx,
        });
        work.lineSolves += resBP.stats.lineSolves;
        dbg(id, "bp4050-fix done, solved:", resBP.stats.solved, "unsat:", resBP.stats.unsat, "lineSolves:", work.lineSolves);
        if (resBP.stats.solved && resBP.grid) {
          return resBP.grid;
        }
        // UNSAT (wrong fix set) or UNKNOWN: fall through to the portfolio.
      }
      cdclBudget = WORK_BUDGET_PER_PUZZLE - (work.lineSolves - puzzleWorkStart);
    }
    const res = solvePuzzleCDCL(cdclPuz, {
      lineSolveBudget: cdclBudget,
      conflictLimit: 200000,
    });
    work.lineSolves += res.stats.lineSolves;
    dbg(id, "cdcl done, solved:", res.stats.solved, "decisions:", res.stats.decisions, "conflicts:", res.stats.conflicts, "lineSolves:", work.lineSolves);
    if (res.stats.solved && res.grid) {
      // The CDCL grid uses the same cell codes (0/1/2); return it directly.
      return res.grid;
    }
    // v6 pass 2 (40-50 tier only, only when pass 1 failed).
    if (m > 30 && m <= 50) {
      const res2 = solvePuzzleCDCL(cdclPuz, {
        lineSolveBudget: 500000,
        conflictLimit: 200000,
        minimizeConflicts: false,
        minimizeLearnt: true,
      });
      work.lineSolves += res2.stats.lineSolves;
      dbg(id, "cdcl pass2 (learnt-only) done, solved:", res2.stats.solved, "decisions:", res2.stats.decisions, "conflicts:", res2.stats.conflicts, "lineSolves:", work.lineSolves);
      if (res2.stats.solved && res2.grid) {
        return res2.grid;
      }
    }
  }
  // 4) Best effort: fill remaining unknowns with EMPTY ('.').
  // (Format stays valid so the instance counts as answered.)
  const out = grid.slice();
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}

// ---------------------------------------------------------------------------
// Driver: read every instance under the input dir, solve, write outputs.
// ---------------------------------------------------------------------------
function gridToText(grid: Int8Array, W: number, H: number): string {
  const lines: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = "";
    for (let c = 0; c < W; c++) {
      s += grid[r * W + c] === FILLED ? "#" : ".";
    }
    lines.push(s);
  }
  return lines.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  // Distribute the work budget by puzzle size: larger puzzles get more.
  // (Work budget is a single global counter; the per-puzzle node budget is
  // fixed. Both are counted units, so the run is deterministic.)
  const ids = fs
    .readdirSync(inputDir)
    .filter((d) => {
      try {
        return fs.statSync(path.join(inputDir, d)).isDirectory();
      } catch {
        return false;
      }
    })
    .sort();
  for (const id of ids) {
    const pfile = path.join(inputDir, id, "puzzle.txt");
    if (!fs.existsSync(pfile)) continue;
    const text = fs.readFileSync(pfile, "utf8");
    const puz = parsePuzzle(text);
    const solved = solvePuzzle(puz, id);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(
      path.join(outDir, "solution.txt"),
      gridToText(solved, puz.W, puz.H),
      "utf8"
    );
  }
  if (DEBUG) console.error("[dbg] total lineSolves:", work.lineSolves, "nodes:", work.nodes, "probes:", work.probes);
}

main();
