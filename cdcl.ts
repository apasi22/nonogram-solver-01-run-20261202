// CDCL-SAT solver for Nonogram, with the exact DFA line solver as the theory
// propagator (DPLL(T) / lazy clause generation style).
//
// Variables: one Boolean per cell (true = FILLED). There are NO static
// Boolean clauses: every line constraint is enforced by the theory
// propagator (exact DFA solveLine). Boolean clauses exist only as LEARNED
// clauses from 1-UIP conflict analysis. Decisions use VSIDS activity
// (MiniSAT style: varInc grows, no decay) + phase saving seeded from the
// root line marginals. Restarts follow the Luby sequence.
//
// Theory reasons: when solveLine forces a cell, the reason clause is the
// negation of the line's currently-assigned literals plus the forced
// literal. Sound by construction (the deduction follows from the clue +
// exactly those assignments), possibly large. Conflict analysis (1-UIP)
// resolves these reasons exactly like clause reasons.
//
// Determinism: no randomness, no wall clock in the solver. Work is budgeted
// by counted line solves (same unit as v2/v3) plus a conflict cap.

import {
  parsePuzzle,
  solveLine,
  cellFillFraction,
  UNKNOWN,
  FILLED,
  EMPTY,
  work,
} from "./nono-lib.ts";

// Literal: signed int, |lit| = var+1; lit > 0 means var is TRUE (FILLED).
function varOf(l: number): number {
  return Math.abs(l) - 1;
}
function litFor(v: number, isTrue: boolean): number {
  return isTrue ? v + 1 : -(v + 1);
}

interface TheoryReason {
  line: number;
  clause: Int32Array; // reason clause: (neg assigned lits) + forced lit
}
type Reason = number | TheoryReason | null; // number = learned-clause index

export interface CDCLStats {
  solved: boolean;
  unsat: boolean;
  unknown: boolean;
  lineSolves: number;
  decisions: number;
  conflicts: number;
  restarts: number;
  learnedClauses: number;
  learntLenTotal: number;
  learntLenMax: number;
  learntLenMin: number;
  noUipFallbacks: number;
  wallMs: number;
  minConflicts: number; // conflicts whose clause was greedily minimised
  minConflictSaved: number; // literals removed from conflict clauses
  minLearntRemoved: number; // literals removed by learnt minimisation
}

export interface CDCLResult {
  grid: Int8Array | null; // solved grid (FILLED/EMPTY), or null
  stats: CDCLStats;
}

export interface CDCLOptions {
  lineSolveBudget: number; // per-puzzle counted line solves
  conflictLimit: number; // safety cap on conflicts
  clauseCap: number; // max learned clauses before deletion at restart
  verbose?: boolean;
  logEvery?: number; // log every N conflicts when verbose
  // Minimise dead-line conflict clauses greedily (sound; costs extra line
  // solves, counted against the budget). Default true.
  minimizeConflicts?: boolean;
  // Only minimise conflict clauses with at least this many literals.
  minConflictSize?: number;
  // MiniSAT-style learned-clause minimisation (no extra line solves).
  // Default true.
  minimizeLearnt?: boolean;
  // v9: phase hint from a local-search grid (e.g. simulated annealing).
  // When set, overrides the marginal-seeded phase: phase[v] = +1 if the
  // hint grid has FILLED at v, -1 if EMPTY. A hint only changes the VALUE
  // tried first at each decision; it cannot make the solver unsound (every
  // assignment is still verified by propagation / conflict analysis, and a
  // wrong phase just costs a conflict + backtrack like any wrong decision).
  // Cells with hint 0 (UNKNOWN) keep the marginal-seeded phase.
  initialPhase?: Int8Array;
  // v9: LNS fixed cells (Large Neighborhood Search). When set, cells with
  // fixed[v] = FILLED(1) / EMPTY(2) are assigned at level 0 before solving
  // and PRESERVED across restarts (backtrack(0) keeps them). Cells with
  // fixed[v] = 0 are free. If the fixed assignment contradicts the puzzle,
  // the initial propagation returns a conflict and solve() reports UNSAT
  // (correct: the fixed set is wrong, so LNS must try another free set).
  // A fixed cell is never re-decided; its phase is irrelevant. Soundness:
  // fixed cells are level-0 facts verified by the same propagation that
  // verifies every other assignment; a wrong fixed set can only yield
  // UNSAT (never a wrong solution), because the final grid is still fully
  // verified by solveLine on every line.
  fixed?: Int8Array;
  // DEBUG ONLY: planted solution grid (FILLED/EMPTY). When set, every
  // learned clause is verified against it; an invalid clause throws.
  debugPlanted?: Int8Array;
  // DEBUG ONLY: record a trace of the last analyze() call.
  traceAnalyze?: boolean;
}

const DEFAULT_OPTS: CDCLOptions = {
  lineSolveBudget: 100000,
  conflictLimit: 200000,
  clauseCap: 10000,
  verbose: false,
  logEvery: 1000,
  minimizeConflicts: true,
  minConflictSize: 10,
  minimizeLearnt: true,
};

export class CDCLSolver {
  readonly W: number;
  readonly H: number;
  readonly nVars: number;
  readonly totalLines: number;
  private puz: ReturnType<typeof parsePuzzle>;
  private opts: CDCLOptions;

  // Assignment state.
  private assign: Int8Array; // 0 unassigned, 1 true (FILLED), -1 false (EMPTY)
  private grid: Int8Array; // 0/1/2 mirror for solveLine
  private level: Int32Array;
  private reason: Reason[];
  private phase: Int8Array; // 1/-1 preferred value (phase saving)
  private activity: Float64Array;
  private actVer: Int32Array;
  private varInc = 1;
  private trail: number[] = [];
  private trailLim: number[] = [0];
  private qhead = 0;
  private curLevel = 0;
  // v9 LNS: number of level-0 fixed cells (preserved across restarts).
  private numFixed = 0;

  // Learned clauses (Boolean only). occ lists indexed by literal.
  private clauses: Int32Array[] = [];
  private deleted: Uint8Array = new Uint8Array(0);
  private occ: number[][] = [];

  // Theory propagator state.
  private dirty: number[] = [];
  private dirtyHead = 0;
  private inDirty: Uint8Array;
  private lineBuf: Int8Array;
  private outBuf: Int8Array;

  // VSIDS heap (lazy): entries [activity, version, var]. Max-heap.
  private heap: number[][] = []; // each entry: [activity, version, var]

  // Counters.
  private decisions = 0;
  private conflicts = 0;
  private restarts = 0;
  private conflictsSinceRestart = 0;
  private restartIdx = 1;
  private restartThreshold = 100;
  private learntLenTotal = 0;
  private learntLenMax = 0;
  private learntLenMin = Infinity;
  private noUipFallbacks = 0;
  private startLineSolves = 0;
  private t0 = 0;

  // Conflict-analysis scratch.
  private seen: Uint8Array;
  private seenList: number[] = [];
  private lastAnalyzeTrace = "";
  // Learned-clause minimisation scratch.
  private seenLit: Uint8Array; // literal (occIdx) present in the learnt clause
  private redCache: Int8Array; // per-var redundancy memo: 0 unknown, 1 yes, -1 no
  private minConflicts = 0; // conflicts whose clause was minimised
  private minConflictSaved = 0; // literals removed from conflict clauses
  private minLearntRemoved = 0; // literals removed by learnt minimisation
  // Conflict-minimisation scratch buffers.
  private minTestBuf: Int8Array;
  private minOutBuf: Int8Array;

  constructor(puz: ReturnType<typeof parsePuzzle>, opts?: Partial<CDCLOptions>) {
    this.puz = puz;
    this.opts = { ...DEFAULT_OPTS, ...opts };
    this.W = puz.W;
    this.H = puz.H;
    this.nVars = puz.W * puz.H;
    this.totalLines = puz.H + puz.W;
    this.assign = new Int8Array(this.nVars);
    this.grid = new Int8Array(this.nVars);
    this.level = new Int32Array(this.nVars);
    this.reason = new Array<Reason>(this.nVars).fill(null);
    this.phase = new Int8Array(this.nVars);
    this.activity = new Float64Array(this.nVars);
    this.actVer = new Int32Array(this.nVars);
    this.inDirty = new Uint8Array(this.totalLines);
    this.lineBuf = new Int8Array(Math.max(this.W, this.H));
    this.outBuf = new Int8Array(Math.max(this.W, this.H));
    this.seen = new Uint8Array(this.nVars);
    this.seenLit = new Uint8Array(2 * this.nVars);
    this.redCache = new Int8Array(this.nVars);
    this.minTestBuf = new Int8Array(Math.max(this.W, this.H));
    this.minOutBuf = new Int8Array(Math.max(this.W, this.H));
    this.occ = Array.from({ length: 2 * this.nVars }, () => []);
    // Seed phase + activity from root line marginals (deterministic).
    this.seedMarginals();
    // v9: override the seeded phase with a local-search hint grid when
    // provided (hint uses cell codes FILLED=1 / EMPTY=2; 0 keeps the seed).
    // This is only a decision-value preference; soundness is unaffected.
    if (this.opts.initialPhase) {
      const hint = this.opts.initialPhase;
      for (let v = 0; v < this.nVars; v++) {
        if (hint[v] === FILLED) this.phase[v] = 1;
        else if (hint[v] === EMPTY) this.phase[v] = -1;
      }
    }
    // v9 LNS: assign fixed cells at level 0 (before any decision). They
    // sit at the BOTTOM of the trail (positions 0..numFixed-1) and are
    // preserved by backtrack(0) (see backtrack). Their lines are marked
    // dirty by assignVar, so the initial propagation verifies them: a
    // contradictory fixed set yields a level-0 conflict -> UNSAT (correct).
    if (this.opts.fixed) {
      const fx = this.opts.fixed;
      for (let v = 0; v < this.nVars; v++) {
        if (fx[v] === FILLED) {
          this.assignVar(v, 1, 0, null);
          this.numFixed++;
        } else if (fx[v] === EMPTY) {
          this.assignVar(v, -1, 0, null);
          this.numFixed++;
        }
      }
    }
    // All lines dirty initially.
    for (let l = 0; l < this.totalLines; l++) this.markDirty(l);
  }

  private occIdx(lit: number): number {
    return lit > 0 ? lit - 1 : this.nVars + (-lit - 1);
  }

  private seedMarginals(): void {
    const { W, H, rowTables, colTables } = this.puz;
    const lb = new Int8Array(Math.max(W, H));
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) lb[c] = UNKNOWN;
      for (let c = 0; c < W; c++) {
        const fr = cellFillFraction(lb.subarray(0, W), rowTables[r], c);
        for (let rr = 0; rr < H; rr++) lb[rr] = UNKNOWN;
        const fc = cellFillFraction(lb.subarray(0, H), colTables[c], r);
        const frac = (fr + fc) / 2;
        const v = r * W + c;
        this.phase[v] = frac >= 0.5 ? 1 : -1;
        this.activity[v] = Math.abs(frac - 0.5);
        this.pushHeap(v);
      }
    }
  }

  // --- VSIDS heap (lazy, versioned) ---------------------------------------
  private pushHeap(v: number): void {
    this.heap.push([this.activity[v], this.actVer[v], v]);
    let i = this.heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.heap[p][0] >= this.heap[i][0]) break;
      const tmp = this.heap[p];
      this.heap[p] = this.heap[i];
      this.heap[i] = tmp;
      i = p;
    }
  }
  private popHeap(): number[] | null {
    if (this.heap.length === 0) return null;
    const top = this.heap[0];
    const last = this.heap.pop()!;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < this.heap.length && this.heap[l][0] > this.heap[m][0]) m = l;
        if (r < this.heap.length && this.heap[r][0] > this.heap[m][0]) m = r;
        if (m === i) break;
        const tmp = this.heap[m];
        this.heap[m] = this.heap[i];
        this.heap[i] = tmp;
        i = m;
      }
    }
    return top;
  }
  private bumpActivity(v: number): void {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      // Rescale all activities + varInc (MiniSAT style).
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    this.actVer[v]++;
    this.pushHeap(v);
  }
  private pickVar(): number {
    for (;;) {
      const e = this.popHeap();
      if (!e) {
        // Heap exhausted: fall back to a linear scan so a lost var can never
        // make us declare SOLVED with a partial assignment.
        for (let i = 0; i < this.nVars; i++) if (this.assign[i] === 0) return i;
        return -1;
      }
      const [act, ver, v] = e;
      if (this.assign[v] !== 0) continue; // already assigned
      if (ver !== this.actVer[v] || act !== this.activity[v]) continue; // stale
      return v;
    }
  }

  // --- assignment ------------------------------------------------------------
  private markDirty(line: number): void {
    if (!this.inDirty[line]) {
      this.inDirty[line] = 1;
      this.dirty.push(line);
    }
  }
  private assignVar(v: number, val: 1 | -1, lvl: number, rsn: Reason): void {
    if (this.opts.debugPlanted && typeof rsn === "number") {
      // Invariant: a Boolean-clause reason must be unit for v right now:
      // v's literal unassigned, every other literal FALSE.
      const clause = this.clauses[rsn];
      const myLit = litFor(v, val === 1);
      let unassigned = 0;
      let notFalse = "";
      for (const q of clause) {
        if (q === myLit) {
          if (this.assign[v] !== 0) notFalse += ` SELF-ASSIGNED`;
          continue;
        }
        const qv = varOf(q);
        const qa = this.assign[qv];
        if (qa === 0) {
          unassigned++;
          notFalse += ` ${q}@unassigned`;
        } else if (!((qa === 1 && q < 0) || (qa === -1 && q > 0))) {
          notFalse += ` ${q}@${qa}(not-false)`;
        }
      }
      if (unassigned > 0 || notFalse !== "") {
        console.error(
          `[cdcl-DEBUG] ASSIGNVAR NON-UNIT REASON v=${v} val=${val} lvl=${lvl} ci=${rsn} clauseLen=${clause.length} unassignedOthers=${unassigned} bad=${notFalse} conflicts=${this.conflicts} trail=${this.trail.length}`
        );
        console.error(`[cdcl-DEBUG] clause: ${Array.from(clause).join(" ")}`);
        throw new Error("ASSIGNVAR NON-UNIT REASON");
      }
    }
    this.assign[v] = val;
    this.level[v] = lvl;
    this.reason[v] = rsn;
    this.grid[v] = val === 1 ? FILLED : EMPTY;
    this.phase[v] = val; // phase saving
    this.trail.push(v);
    const r = Math.floor(v / this.W);
    const c = v % this.W;
    this.markDirty(r);
    this.markDirty(this.H + c);
  }
  private unassignVar(v: number): void {
    this.assign[v] = 0;
    this.level[v] = 0;
    this.reason[v] = null;
    this.grid[v] = UNKNOWN;
    // Re-insert into the VSIDS heap (MiniSAT: backtracked vars become
    // pickable again). Without this, a var assigned then backtracked is
    // lost from the heap and pickVar can return -1 while vars remain
    // unassigned, falsely declaring SOLVED with a partial grid.
    this.pushHeap(v);
  }
  private backtrack(toLevel: number): void {
    // Unassign everything above toLevel. Theory-propagated literals get
    // their reason line re-queued (their deductions may still be derivable
    // and must be re-derived); decision/BCP literals need nothing.
    // trailLim[L] is the trail length at the START of level L, so vars at
    // level L occupy [trailLim[L], trailLim[L+1]); keeping levels <= toLevel
    // means stopping at trailLim[toLevel+1]. (The old code stopped at
    // trailLim[toLevel], deleting one level too many -- level-toLevel vars
    // that a learned clause still needs, making it non-unit.)
    // toLevel==0 clears the whole trail (restart: level-0 facts re-derived).
    // v9 LNS: when fixed cells exist, they sit at the BOTTOM of the trail
    // (positions 0..numFixed-1, level 0) and must SURVIVE a restart, so
    // target is numFixed instead of 0. All other trail vars are popped as
    // before. qhead is reset to 0 so BCP re-processes the fixed vars and
    // re-derives their Boolean consequences (which were popped with the
    // restart); without this, unit consequences of fixed vars would be lost
    // until the vars are re-decided. With numFixed==0 this is a no-op
    // (target 0, qhead 0 == trail.length 0).
    let target: number;
    if (toLevel === 0) {
      target = this.numFixed;
    } else if (toLevel >= this.curLevel) {
      target = this.trail.length;
    } else {
      target = this.trailLim[toLevel + 1];
    }
    while (this.trail.length > target) {
      const v = this.trail.pop()!;
      const rsn = this.reason[v];
      if (rsn !== null && typeof rsn !== "number") {
        this.markDirty(rsn.line);
      }
      this.unassignVar(v);
    }
    this.trailLim.length = toLevel + 1;
    this.curLevel = toLevel;
    this.qhead = toLevel === 0 && this.numFixed > 0 ? 0 : this.trail.length;
  }

  // --- Boolean propagation (occurrence lists) ---------------------------------
  // Returns the falsified clause, or null.
  private bcp(): Int32Array | null {
    while (this.qhead < this.trail.length) {
      const v = this.trail[this.qhead++];
      const falsified = litFor(v, this.assign[v] === -1);
      const list = this.occ[this.occIdx(falsified)];
      for (let i = 0; i < list.length; i++) {
        const ci = list[i];
        if (this.deleted[ci]) continue;
        const clause = this.clauses[ci];
        let unassignedLit = 0;
        let unassignedCount = 0;
        let satisfied = false;
        for (let j = 0; j < clause.length; j++) {
          const l = clause[j];
          const a = this.assign[varOf(l)];
          if (a === 0) {
            unassignedCount++;
            unassignedLit = l;
          } else if ((a === 1) === (l > 0)) {
            satisfied = true;
            break;
          }
        }
        if (satisfied) continue;
        if (unassignedCount === 0) return clause;
        if (unassignedCount === 1) {
          const uv = varOf(unassignedLit);
          this.assignVar(uv, unassignedLit > 0 ? 1 : -1, this.curLevel, ci);
        }
      }
    }
    return null;
  }

  // --- theory propagation -------------------------------------------------------
  // Processes dirty lines with solveLine. Returns {conflict, assignedAny,
  // budgetOut}. A conflict clause is the negation of the line's assigned
  // literals. Deductions get a theory reason = the line's pre-call assigned
  // literals (shared prefix) + the forced literal.
  private theoryPropagate(): {
    conflict: Int32Array | null;
    assignedAny: boolean;
    budgetOut: boolean;
  } {
    let assignedAny = false;
    const { W, H, rowTables, colTables } = this.puz;
    while (this.dirtyHead < this.dirty.length) {
      const line = this.dirty[this.dirtyHead++];
      this.inDirty[line] = 0;
      if (work.lineSolves - this.startLineSolves >= this.opts.lineSolveBudget) {
        return { conflict: null, assignedAny, budgetOut: true };
      }
      const isRow = line < H;
      const idx = isRow ? line : line - H;
      const n = isRow ? W : H;
      const table = isRow ? rowTables[idx] : colTables[idx];
      // Snapshot the line's current cells + assigned literals (reason prefix).
      let assignedCount = 0;
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * W + i : i * W + idx;
        this.lineBuf[i] = this.grid[pos];
        if (this.lineBuf[i] !== UNKNOWN) assignedCount++;
      }
      const reasonPrefix = new Int32Array(assignedCount);
      const assignedPos = new Int32Array(assignedCount);
      {
        let k = 0;
        for (let i = 0; i < n; i++) {
          if (this.lineBuf[i] === UNKNOWN) continue;
          const pos = isRow ? idx * W + i : i * W + idx;
          assignedPos[k] = i;
          reasonPrefix[k++] = litFor(pos, this.lineBuf[i] === FILLED);
        }
      }
      if (!solveLine(this.lineBuf.subarray(0, n), table, this.outBuf)) {
        // Conflict: negate the assigned literals in the line. Greedily
        // minimise the clause first when it is large (sound: the line
        // stays dead under the kept subset).
        let confl: Int32Array;
        if (this.opts.minimizeConflicts && assignedCount >= (this.opts.minConflictSize ?? 10)) {
          const assigned: { pos: number; lit: number; level: number }[] = [];
          for (let k = 0; k < assignedCount; k++) {
            const pos = isRow ? idx * W + assignedPos[k] : assignedPos[k] * W + idx;
            assigned.push({ pos: assignedPos[k], lit: reasonPrefix[k], level: this.level[pos] });
          }
          confl = this.minimizeConflict(this.lineBuf.subarray(0, n), n, table, assigned);
        } else {
          confl = new Int32Array(assignedCount);
          for (let k = 0; k < assignedCount; k++) confl[k] = -reasonPrefix[k];
        }
        return { conflict: confl, assignedAny, budgetOut: false };
      }
      // Apply deductions.
      for (let i = 0; i < n; i++) {
        const val = this.outBuf[i];
        if (val === UNKNOWN) continue;
        const pos = isRow ? idx * W + i : i * W + idx;
        if (this.grid[pos] !== UNKNOWN) continue;
        const lit = litFor(pos, val === FILLED);
        const clause = new Int32Array(assignedCount + 1);
        for (let k = 0; k < assignedCount; k++) clause[k] = -reasonPrefix[k];
        clause[assignedCount] = lit;
        this.assignVar(pos, val === FILLED ? 1 : -1, this.curLevel, {
          line,
          clause,
        });
        assignedAny = true;
      }
    }
    return { conflict: null, assignedAny, budgetOut: false };
  }

  // Alternate BCP and theory propagation until fixpoint or conflict.
  // Returns a conflict clause, "budget", or null (fixpoint, no conflict).
  private propagateAll(): Int32Array | "budget" | null {
    for (;;) {
      const c = this.bcp();
      if (c) return c;
      const t = this.theoryPropagate();
      if (t.conflict) return t.conflict;
      if (t.budgetOut) return "budget";
      if (!t.assignedAny) return null;
    }
  }

  // --- conflict analysis (1-UIP, MiniSAT style) -------------------------------
  private reasonClause(v: number): Int32Array | null {
    const rsn = this.reason[v];
    if (rsn === null) return null;
    if (typeof rsn === "number") return this.clauses[rsn];
    return rsn.clause;
  }
  // --- learned-clause minimisation (MiniSAT style) -------------------------
  // A literal p in the learnt clause C (p != asserting) is redundant if
  // every antecedent of reason(var(p)) is already in C or is itself
  // redundant. Then C \ {p} is still a valid consequence (any model
  // falsifying C \ {p} satisfies all antecedents, hence by the reason
  // clause satisfies p too, so it falsifies C -- contradiction with C
  // being a consequence), and C \ {p} stays falsified + unit after
  // backjumping, so p can be dropped. The reason graph is a DAG in trail
  // order (antecedents precede the implied var), so the recursion
  // terminates; the depth cap + memo make it conservative and bounded.
  // `lit` must be FALSE under the current assignment (all literals in C
  // and in reason clauses, except the implied one, are).
  private litRedundant(lit: number, depth: number): boolean {
    const v = varOf(lit);
    const cached = this.redCache[v];
    if (cached !== 0) return cached === 1;
    if (depth > 12) {
      this.redCache[v] = -1;
      return false;
    }
    const rsn = this.reason[v];
    if (rsn === null) {
      this.redCache[v] = -1;
      return false; // decision var: no reason
    }
    const clause = typeof rsn === "number" ? this.clauses[rsn] : rsn.clause;
    const implied = -lit; // the true literal for v
    for (let j = 0; j < clause.length; j++) {
      const q = clause[j];
      if (q === implied) continue;
      if (this.seenLit[this.occIdx(q)]) continue;
      if (this.litRedundant(q, depth + 1)) continue;
      this.redCache[v] = -1;
      return false;
    }
    this.redCache[v] = 1;
    return true;
  }

  // Minimise a learnt clause in place (returns a possibly shorter clause)
  // and recompute the backjump level. The asserting literal (index 0) is
  // never removed. The max-level literal is kept second (convention).
  private minimizeLearnt(out: Int32Array, backLevel: number): { clause: Int32Array; backLevel: number } {
    if (!this.opts.minimizeLearnt || out.length <= 2) return { clause: out, backLevel };
    for (let j = 0; j < out.length; j++) this.seenLit[this.occIdx(out[j])] = 1;
    this.redCache.fill(0);
    const keep: number[] = [out[0]];
    for (let j = 1; j < out.length; j++) {
      if (!this.litRedundant(out[j], 0)) keep.push(out[j]);
    }
    for (let j = 0; j < out.length; j++) this.seenLit[this.occIdx(out[j])] = 0;
    this.minLearntRemoved += out.length - keep.length;
    const clause = new Int32Array(keep);
    let bl = 0;
    let maxI = -1;
    for (let j = 1; j < clause.length; j++) {
      const lv = this.level[varOf(clause[j])];
      if (lv > bl) {
        bl = lv;
        maxI = j;
      }
    }
    if (maxI > 1) {
      const tmp = clause[1];
      clause[1] = clause[maxI];
      clause[maxI] = tmp;
    }
    return { clause, backLevel: bl };
  }

  // --- conflict-clause minimisation (greedy deletion) -----------------------
  // The line is dead under its current assignment. Find a small subset S of
  // the assigned literals under which it is still dead; the negation of S
  // is then a valid (shorter) conflict clause. Greedy single pass, trying
  // to drop literals in descending level order (keeps low-level literals,
  // which backjump better). Each drop attempt is one line solve, counted
  // against the budget; if the budget runs out mid-pass, the current subset
  // is still valid (the line stays dead under it throughout).
  private minimizeConflict(
    lineCells: Int8Array,
    n: number,
    table: Parameters<typeof solveLine>[1],
    assigned: { pos: number; lit: number; level: number }[]
  ): Int32Array {
    const minTest = this.minTestBuf;
    const minOut = this.minOutBuf;
    for (let i = 0; i < n; i++) minTest[i] = lineCells[i];
    const order = assigned
      .map((a, i) => ({ ...a, idx: i }))
      .sort((a, b) => b.level - a.level || b.pos - a.pos);
    const kept = new Uint8Array(assigned.length).fill(1);
    for (const a of order) {
      if (work.lineSolves - this.startLineSolves >= this.opts.lineSolveBudget) break;
      const saved = minTest[a.pos];
      minTest[a.pos] = UNKNOWN;
      const stillDead = !solveLine(minTest.subarray(0, n), table, minOut);
      if (stillDead) {
        kept[a.idx] = 0; // dropped; minTest stays dead
      } else {
        minTest[a.pos] = saved; // restore
      }
    }
    let cnt = 0;
    for (let i = 0; i < assigned.length; i++) if (kept[i]) cnt++;
    const clause = new Int32Array(cnt);
    let j = 0;
    for (let i = 0; i < assigned.length; i++) {
      if (kept[i]) clause[j++] = -assigned[i].lit;
    }
    this.minConflicts++;
    this.minConflictSaved += assigned.length - cnt;
    return clause;
  }

  // Analyze a falsified clause. Returns the learned clause (first literal =
  // asserting literal), the backjump level, or {unsat:true} for a level-0
  // conflict. Falls back to chronological backtrack if (defensively) the
  // conflict has no current-level literal.
  private analyze(
    confl: Int32Array
  ): { learnt: Int32Array; backLevel: number; asserting: number } | { unsat: true } | { fallback: true } {
    const learnt: number[] = [];
    let pathC = 0;
    let p = 0; // literal (true for its var) currently being resolved; 0 = none
    let idx = this.trail.length - 1;
    // Current clause to resolve: starts as confl; then reason clauses.
    let cur: Int32Array | null = confl;
    const trace: string[] = [];
    if (this.opts.traceAnalyze) {
      trace.push(
        `ANALYZE curLevel=${this.curLevel} trail=${this.trail.length} confl=[${Array.from(confl)
          .map((l) => `${l}@${this.level[varOf(l)]}`)
          .join(" ")}]`
      );
    }
    for (;;) {
      // Process literals of cur (skip p itself in reason clauses).
      for (let j = 0; j < cur!.length; j++) {
        const q = cur![j];
        if (q === p) continue; // the resolved literal (implied lit of reason)
        const v = varOf(q);
        if (this.seen[v]) continue;
        if (this.level[v] === 0) continue; // level-0 lits are facts: dropped (sound)
        this.seen[v] = 1;
        this.seenList.push(v);
        this.bumpActivity(v);
        if (this.level[v] === this.curLevel) {
          pathC++;
        } else {
          learnt.push(q);
        }
      }
      if (this.opts.traceAnalyze) {
        trace.push(
          `  after clause (len=${cur!.length}): pathC=${pathC} learntSoFar=${learnt.length}`
        );
      }
      if (pathC === 0) break;
      // Walk back along the trail to the most recent seen var at curLevel.
      let v = -1;
      while (idx >= 0) {
        const cand = this.trail[idx--];
        if (this.seen[cand]) {
          v = cand;
          break;
        }
      }
      if (v < 0) break; // should not happen
      p = litFor(v, this.assign[v] === 1);
      this.seen[v] = 0;
      // remove v from seenList (it stays in the list; cleared at end anyway)
      pathC--;
      if (this.opts.traceAnalyze && this.level[v] !== this.curLevel && pathC >= 0) {
        // Diagnostic: picked a non-current-level var while pathC>0 (before
        // decrement) -- this indicates idx passed a current-level seen var.
        const curLvlSeen: string[] = [];
        for (let t = 0; t < this.trail.length; t++) {
          const tv = this.trail[t];
          if (this.seen[tv] && this.level[tv] === this.curLevel) {
            curLvlSeen.push(`var${tv}@trailpos${t}`);
          }
        }
        trace.push(
          `  !! PICKED v=${v} level=${this.level[v]} (curLevel=${this.curLevel}) pathC(after dec)=${pathC} idx=${idx} trailLen=${this.trail.length} curLevelSeenVars=[${curLvlSeen.join(" ")}]`
        );
      }
      if (this.opts.traceAnalyze) {
        trace.push(
          `  resolve v=${v} (lit ${p}) level=${this.level[v]} reason=${this.reason[v] === null ? "decision" : typeof this.reason[v] === "number" ? "clause#" + this.reason[v] : "theory-line" + (this.reason[v] as TheoryReason).line} pathC=${pathC}`
        );
      }
      if (pathC === 0) break; // v is the UIP; its reason clause must NOT be resolved.
      cur = this.reasonClause(v);
      if (cur === null) {
        // v is a decision var with no reason: cannot resolve further.
        // Treat p itself as the UIP.
        break;
      }
    }
    // Clear seen flags.
    for (const v of this.seenList) this.seen[v] = 0;
    this.seenList.length = 0;
    if (this.opts.traceAnalyze) {
      trace.push(
        `  END p=${p} (var ${p === 0 ? 0 : varOf(p)} level=${p === 0 ? 0 : this.level[varOf(p)]}) learntLen=${learnt.length}`
      );
      this.lastAnalyzeTrace = trace.join("\n");
    }
    if (p === 0) {
      // No current-level literal was found: defensive fallback.
      // (Should not happen when theory propagation is complete: the conflict
      // clause always contains a current-level literal.)
      this.noUipFallbacks++;
      return { fallback: true };
    }
    // p is the UIP literal (true for its var). Learned clause = [~p] + learnt.
    const raw = new Int32Array(learnt.length + 1);
    raw[0] = -p;
    for (let i = 0; i < learnt.length; i++) raw[i + 1] = learnt[i];
    // Backjump level = max level among learnt[0..] (the non-UIP literals).
    let backLevel = 0;
    let maxI = -1;
    for (let i = 0; i < learnt.length; i++) {
      const lv = this.level[varOf(learnt[i])];
      if (lv > backLevel) {
        backLevel = lv;
        maxI = i;
      }
    }
    // Keep the max-level literal second (convention; helps BCP locality).
    if (maxI >= 0 && maxI !== 0) {
      const tmp = raw[1];
      raw[1] = raw[maxI + 1];
      raw[maxI + 1] = tmp;
    }
    // Minimise the learnt clause (MiniSAT style) and recompute the
    // backjump level from the minimised clause.
    const min = this.minimizeLearnt(raw, backLevel);
    const out = min.clause;
    backLevel = min.backLevel;
    if (this.opts.debugPlanted) {
      // Verify: every non-asserting literal's var must be assigned at a level
      // <= backLevel (so the clause is unit after backtracking).
      let bad = "";
      let curLvlCount = 0;
      for (let i = 1; i < out.length; i++) {
        const lv = this.level[varOf(out[i])];
        if (lv === 0) bad += ` ${out[i]}@level0`;
        else if (lv > backLevel) bad += ` ${out[i]}@level${lv}>back${backLevel}`;
        if (lv === this.curLevel) curLvlCount++;
      }
      if (bad !== "" || curLvlCount > 0) {
        console.error(
          `[cdcl-DEBUG] ANALYZE BAD LEARNT len=${out.length} backLevel=${backLevel} curLevel=${this.curLevel} conflicts=${this.conflicts} bad=${bad} curLvlCount=${curLvlCount}`
        );
        console.error(`[cdcl-DEBUG] learnt: ${Array.from(out).join(" ")}`);
        console.error(
          `[cdcl-DEBUG] learnt levels: ${Array.from(out)
            .map((l) => `${l}@${this.level[varOf(l)]}`)
            .join(" ")}`
        );
        if (this.lastAnalyzeTrace) console.error(this.lastAnalyzeTrace);
        throw new Error("ANALYZE BAD LEARNT");
      }
    }
    this.learntLenTotal += out.length;
    if (out.length > this.learntLenMax) this.learntLenMax = out.length;
    if (out.length < this.learntLenMin) this.learntLenMin = out.length;
    if (this.opts.debugPlanted && this.conflicts <= 2) {
      console.error(
        `[cdcl-DEBUG] ANALYZE RETURN conflicts=${this.conflicts} backLevel=${backLevel} curLevel=${this.curLevel} learntLen=${out.length} (raw ${raw.length}) maxLearntLvl=${Math.max(-1, ...learnt.map((l) => this.level[varOf(l)]))} asserting=${-p} trailLimLen=${this.trailLim.length} trailLen=${this.trail.length}`
      );
    }
    return { learnt: out, backLevel, asserting: -p };
  }

  private addClause(clause: Int32Array): number {
    if (this.opts.debugPlanted) {
      // DEBUG: a valid learned clause must be satisfied by the planted
      // solution. If not, the clause is invalid (analysis/reason bug).
      const planted = this.opts.debugPlanted;
      let sat = false;
      for (let j = 0; j < clause.length; j++) {
        const l = clause[j];
        const v = varOf(l);
        if ((planted[v] === FILLED) === (l > 0)) {
          sat = true;
          break;
        }
      }
      if (!sat) {
        console.error(
          `[cdcl-DEBUG] INVALID LEARNED CLAUSE (len=${clause.length}) conflicts=${this.conflicts} decisions=${this.decisions} level=${this.curLevel} trail=${this.trail.length}`
        );
        console.error(`[cdcl-DEBUG] clause lits: ${Array.from(clause).join(" ")}`);
        console.error(
          `[cdcl-DEBUG] clause levels: ${Array.from(clause)
            .map((l) => `${l}@${this.level[varOf(l)]}`)
            .join(" ")}`
        );
        // Trail monotonicity check + positions of suspicious vars.
        let nonMono = -1;
        for (let t = 1; t < this.trail.length; t++) {
          if (this.level[this.trail[t]] < this.level[this.trail[t - 1]]) {
            nonMono = t;
            break;
          }
        }
        console.error(`[cdcl-DEBUG] trail non-monotonic at pos=${nonMono} (levels must be non-decreasing)`);
        const posOf = (v: number): number => this.trail.indexOf(v);
        console.error(
          `[cdcl-DEBUG] v471 pos=${posOf(471)} level=${this.level[471]} reason=${this.reason[471] === null ? "decision" : typeof this.reason[471] === "number" ? "clause#" + this.reason[471] : "theory-line" + (this.reason[471] as TheoryReason).line} | v501 pos=${posOf(501)} level=${this.level[501]} | v531 pos=${posOf(531)} level=${this.level[531]} | v504 pos=${posOf(504)} level=${this.level[504]}`
        );
        // Dump trail segment 500..553: var@level(reason-type)
        const seg: string[] = [];
        for (let t = 500; t < Math.min(553, this.trail.length); t++) {
          const tv = this.trail[t];
          const rs = this.reason[tv];
          seg.push(`${tv}@${this.level[tv]}${rs === null ? "D" : typeof rs === "number" ? "C" + rs : "T" + rs.line}`);
        }
        console.error(`[cdcl-DEBUG] trail[500..553]: ${seg.join(" ")}`);
        if (this.lastAnalyzeTrace) console.error(this.lastAnalyzeTrace);
        throw new Error("INVALID LEARNED CLAUSE");
      }
    }
    const ci = this.clauses.length;
    this.clauses.push(clause);
    if (this.deleted.length < this.clauses.length) {
      const nd = new Uint8Array(this.clauses.length * 2);
      nd.set(this.deleted);
      this.deleted = nd;
    }
    for (let j = 0; j < clause.length; j++) {
      this.occ[this.occIdx(clause[j])].push(ci);
    }
    return ci;
  }

  private allAssigned(): boolean {
    return this.trail.length === this.nVars;
  }

  private static luby(i: number): number {
    // Luby sequence: 1,1,2,1,1,2,4,1,1,2,1,1,2,4,8,...
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return CDCLSolver.luby(i - (1 << (k - 1)) + 1);
  }

  private maybeDeleteClauses(): void {
    if (this.clauses.length <= this.opts.clauseCap) return;
    // Delete the longest half of learned clauses (keep len<=2 and the
    // shortest). Only called at a restart (trail empty), so no clause is a
    // reason for any trail literal.
    const order = this.clauses
      .map((c, i) => i)
      .filter((i) => !this.deleted[i] && this.clauses[i].length > 2)
      .sort((a, b) => this.clauses[b].length - this.clauses[a].length);
    const toDelete = Math.floor(order.length / 2);
    for (let k = 0; k < toDelete; k++) this.deleted[order[k]] = 1;
    // Compact occ lists lazily: bcp skips deleted clauses, so stale indices
    // are harmless (bounded by the number of deletions).
  }

  private log(...a: unknown[]): void {
    if (this.opts.verbose) console.error("[cdcl]", ...a);
  }

  solve(): CDCLResult {
    this.t0 = Date.now();
    this.startLineSolves = work.lineSolves;
    const stats = (): CDCLStats => ({
      solved: false,
      unsat: false,
      unknown: false,
      lineSolves: work.lineSolves - this.startLineSolves,
      decisions: this.decisions,
      conflicts: this.conflicts,
      restarts: this.restarts,
      learnedClauses: this.clauses.filter((_, i) => !this.deleted[i]).length,
      learntLenTotal: this.learntLenTotal,
      learntLenMax: this.learntLenMax,
      learntLenMin: this.learntLenMin === Infinity ? 0 : this.learntLenMin,
      noUipFallbacks: this.noUipFallbacks,
      wallMs: Date.now() - this.t0,
      minConflicts: this.minConflicts,
      minConflictSaved: this.minConflictSaved,
      minLearntRemoved: this.minLearntRemoved,
    });

    // Initial propagation at level 0.
    let confl = this.propagateAll();
    if (confl === "budget") {
      const s = stats();
      s.unknown = true;
      return { grid: null, stats: s };
    }
    if (confl) {
      const s = stats();
      s.unsat = true; // level-0 conflict: puzzle unsatisfiable
      return { grid: null, stats: s };
    }
    if (this.allAssigned()) {
      const s = stats();
      s.solved = true;
      return { grid: this.grid.slice(), stats: s };
    }

    for (;;) {
      // Budget checks.
      if (work.lineSolves - this.startLineSolves >= this.opts.lineSolveBudget) {
        const s = stats();
        s.unknown = true;
        return { grid: null, stats: s };
      }
      if (this.conflicts >= this.opts.conflictLimit) {
        const s = stats();
        s.unknown = true;
        return { grid: null, stats: s };
      }
      // Restart (Luby).
      if (this.conflictsSinceRestart >= this.restartThreshold) {
        this.backtrack(0);
        this.restarts++;
        this.conflictsSinceRestart = 0;
        this.restartIdx++;
        this.restartThreshold = CDCLSolver.luby(this.restartIdx) * 100;
        this.maybeDeleteClauses();
        this.log(
          `restart #${this.restarts} conflicts=${this.conflicts} learnt=${this.clauses.length} lineSolves=${work.lineSolves - this.startLineSolves}`
        );
      }
      // Decision.
      const v = this.pickVar();
      if (v < 0) {
        const s = stats();
        s.solved = true;
        return { grid: this.grid.slice(), stats: s };
      }
      this.curLevel++;
      this.trailLim.push(this.trail.length);
      this.decisions++;
      this.assignVar(v, this.phase[v], this.curLevel, null);
      // Propagate; on conflict, analyze + learn + backjump, repeat.
      confl = this.propagateAll();
      while (confl) {
        if (confl === "budget") {
          const s = stats();
          s.unknown = true;
          return { grid: null, stats: s };
        }
        if (this.curLevel === 0) {
          const s = stats();
          s.unsat = true;
          return { grid: null, stats: s };
        }
        this.conflicts++;
        this.conflictsSinceRestart++;
        // VSIDS bump growth (MiniSAT: varInc grows after each conflict).
        this.varInc /= 0.95;
        if (this.opts.verbose && this.conflicts % (this.opts.logEvery ?? 1000) === 0) {
          this.log(
            `conflict ${this.conflicts} decisions=${this.decisions} level=${this.curLevel} trail=${this.trail.length} learnt=${this.clauses.length} lineSolves=${work.lineSolves - this.startLineSolves} learntAvg=${(this.learntLenTotal / Math.max(1, this.conflicts)).toFixed(1)} learntMax=${this.learntLenMax}`
          );
        }
        const a = this.analyze(confl);
        if ("unsat" in a) {
          const s = stats();
          s.unsat = true;
          return { grid: null, stats: s };
        }
        if ("fallback" in a) {
          // Defensive: chronological backtrack one level, no learning.
          this.backtrack(this.curLevel - 1);
          confl = this.propagateAll();
          continue;
        }
        const ci = this.addClause(a.learnt);
        this.backtrack(a.backLevel);
        // Enqueue the asserting literal directly (the learnt clause is unit).
        const al = a.asserting;
        this.assignVar(varOf(al), al > 0 ? 1 : -1, a.backLevel, ci);
        confl = this.propagateAll();
      }
      if (this.allAssigned()) {
        const s = stats();
        s.solved = true;
        return { grid: this.grid.slice(), stats: s };
      }
    }
  }
}

// --- driver helpers ----------------------------------------------------------

// Verify a solved grid against the puzzle clues. Returns true iff valid.
export function verifyGrid(grid: Int8Array, puz: ReturnType<typeof parsePuzzle>): boolean {
  const { W, H, rowClues, colClues } = puz;
  const cluesOf = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const eq = (a: number[], b: number[]) =>
    a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < H; r++) {
    if (!eq(cluesOf(grid.subarray(r * W, (r + 1) * W)), rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    const col = new Int8Array(H);
    for (let r = 0; r < H; r++) col[r] = grid[r * W + c];
    if (!eq(cluesOf(col), colClues[c])) return false;
  }
  return true;
}

export function solvePuzzleCDCL(
  puz: ReturnType<typeof parsePuzzle>,
  opts?: Partial<CDCLOptions>
): CDCLResult {
  const solver = new CDCLSolver(puz, opts);
  return solver.solve();
}

export function parsePuzzleText(text: string): ReturnType<typeof parsePuzzle> {
  return parsePuzzle(text);
}
