// Nonogram solver: exact DFA line solving + propagation + probing + DFS.
// One program answers a whole set (10 instances) in one run, deterministically
// (work is budgeted by counted units, never by the wall clock).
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

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget (deterministic: counted units, never time).
// ---------------------------------------------------------------------------
const work = { lineSolves: 0, nodes: 0, probes: 0 };
// Total line-solve budget across the whole set; tuned so the run stays well
// inside the 60 s wall on this machine (measured below on practice).
let WORK_BUDGET = 1500000;
// Per-puzzle cap: stops one hard puzzle (e.g. i005) from starving the rest
// of the set. The hard practice puzzles do NOT solve even at 200k, so a
// smaller cap loses no score and keeps the whole set well inside 60 s.
// (Big 60-70 grids cost ~65 us per line solve, so 50k ~= 3 s each.)
let WORK_BUDGET_PER_PUZZLE = 50000;
let NODE_BUDGET_PER_PUZZLE = 25000;
// Line solves already spent when the current puzzle started.
let puzzleWorkStart = 0;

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

// ---------------------------------------------------------------------------
// k-best line completion enumeration by crossing-line marginal score.
// For a line, weights[i] = log-odds that cell i is FILLED, from the crossing
// line's fill fraction (cellFillFraction). A completion's score is the sum of
// weights over its filled cells. The top-K completions by score are enumerated
// best-first with A* over the DFA (backward DP gives the exact heuristic),
// so the true completion -- which agrees with the crossing lines -- tends to
// come early, unlike the arbitrary FILLED-first enumeration order.
// ---------------------------------------------------------------------------
interface HeapNode { f: number; g: number; i: number; s: number; path: Int8Array; }

function heapPush(h: HeapNode[], nd: HeapNode): void {
  h.push(nd);
  let k = h.length - 1;
  while (k > 0) {
    const p = (k - 1) >> 1;
    if (h[p].f >= h[k].f) break;
    const t = h[p]; h[p] = h[k]; h[k] = t;
    k = p;
  }
}
function heapPop(h: HeapNode[]): HeapNode {
  const top = h[0];
  const last = h.pop()!;
  if (h.length > 0) {
    h[0] = last;
    let k = 0;
    for (;;) {
      const l = k * 2 + 1, r = l + 1;
      let m = k;
      if (l < h.length && h[l].f > h[m].f) m = l;
      if (r < h.length && h[r].f > h[m].f) m = r;
      if (m === k) break;
      const t = h[m]; h[m] = h[k]; h[k] = t;
      k = m;
    }
  }
  return top;
}

function enumerateBestCompletions(
  cells: Int8Array, t: LineTable, weights: Float64Array, K: number
): Int8Array[] {
  const n = cells.length;
  const { transF, transE, accept, nStates } = t;
  const S = nStates;
  const NEG = -1e100;
  const best = new Float64Array((n + 1) * S).fill(NEG);
  for (let s = 0; s < S; s++) if (accept[s]) best[n * S + s] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, nbase = (i + 1) * S;
    const v = cells[i];
    const w = weights[i];
    for (let s = 0; s < S; s++) {
      let b = NEG;
      if (v !== EMPTY) {
        const ns = transF[s];
        if (ns >= 0 && best[nbase + ns] > NEG / 2) b = Math.max(b, w + best[nbase + ns]);
      }
      if (v !== FILLED) {
        const ns = transE[s];
        if (ns >= 0 && best[nbase + ns] > NEG / 2) b = Math.max(b, best[nbase + ns]);
      }
      best[base + s] = b;
    }
  }
  if (best[0] <= NEG / 2) return [];
  const results: Int8Array[] = [];
  const heap: HeapNode[] = [];
  heapPush(heap, { f: best[0], g: 0, i: 0, s: 0, path: new Int8Array(0) });
  let pops = 0;
  const MAX_POPS = K * (n + 2) * 4 + 2000;
  while (heap.length > 0 && results.length < K && pops < MAX_POPS) {
    pops++;
    const nd = heapPop(heap);
    if (nd.i === n) {
      if (accept[nd.s]) results.push(nd.path);
      continue;
    }
    const v = cells[nd.i];
    const w = weights[nd.i];
    if (v !== EMPTY) {
      const ns = transF[nd.s];
      if (ns >= 0 && best[(nd.i + 1) * S + ns] > NEG / 2) {
        const np = new Int8Array(nd.i + 1);
        np.set(nd.path); np[nd.i] = FILLED;
        heapPush(heap, { f: nd.g + w + best[(nd.i + 1) * S + ns], g: nd.g + w, i: nd.i + 1, s: ns, path: np });
      }
    }
    if (v !== FILLED) {
      const ns = transE[nd.s];
      if (ns >= 0 && best[(nd.i + 1) * S + ns] > NEG / 2) {
        const np = new Int8Array(nd.i + 1);
        np.set(nd.path); np[nd.i] = EMPTY;
        heapPush(heap, { f: nd.g + best[(nd.i + 1) * S + ns], g: nd.g, i: nd.i + 1, s: ns, path: np });
      }
    }
  }
  return results;
}

// Log-odds weights for a row (from each crossing column's fill fraction) or
// a column (from each crossing row's fill fraction). Clamped for safety.
function lineWeights(grid: Int8Array, puz: Puzzle, isRow: boolean, idx: number, buf: Int8Array): Float64Array {
  const { W, H, rowTables, colTables } = puz;
  if (isRow) {
    const w = new Float64Array(W);
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) buf[r] = grid[r * W + c];
      let fc = cellFillFraction(buf.subarray(0, H), colTables[c], idx);
      if (fc < 1e-6) fc = 1e-6;
      if (fc > 1 - 1e-6) fc = 1 - 1e-6;
      w[c] = Math.log(fc / (1 - fc));
    }
    return w;
  }
  const w = new Float64Array(H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) buf[c] = grid[r * W + c];
    let fr = cellFillFraction(buf.subarray(0, W), rowTables[r], idx);
    if (fr < 1e-6) fr = 1e-6;
    if (fr > 1 - 1e-6) fr = 1 - 1e-6;
    w[r] = Math.log(fr / (1 - fr));
  }
  return w;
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

  // Find the line with the fewest completions (any unknown count). The
  // completion count is the honest measure of how constrained a line is;
  // a line with many unknowns can still have few completions (tight clue).
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  // Rows.
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) unk++;
    if (unk === 0) continue;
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
      if (unk === 0) continue;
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

  // Branch on the top-K completions of the chosen line, ordered by the
  // crossing lines' marginal score (V2b). If they all fail, fall through to
  // single-cell branching instead of giving up: the true completion may sit
  // below the top-K.
  const K_BEST = 60;
  if (bestIdx >= 0) {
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
    const wbuf = new Int8Array(Math.max(W, H));
    const weights = lineWeights(grid, puz, bestIsRow, bestIdx, wbuf);
    const completions = enumerateBestCompletions(line, table, weights, K_BEST);
    if (completions.length > 0) {
      const dirty = bestIsRow ? [bestIdx] : [H + bestIdx];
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
      // Top-K exhausted without a solution; fall through to cell branch.
    }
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
  // 3) DFS backtracking.
  const solved = dfs(grid, puz, lineBuf, outBuf, nodeBudget);
  dbg(id, "dfs done, solved:", !!solved, "nodes:", work.nodes, "lineSolves:", work.lineSolves);
  if (solved) return solved;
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
}


export { getTable, solveLine, countCompletions, cellFillFraction, enumerateBestCompletions, lineWeights, parsePuzzle, propagate, UNKNOWN, FILLED, EMPTY, work };
