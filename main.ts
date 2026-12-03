// Nonogram solver v1 — fused line DP + propagation + targeted probing + count-guided DFS.
// Original implementation written for nonogram-solver-01-run-20261202.
// Runs as `node /bot/main.ts` on Node 22/24 (erasable TS: plain JS in a .ts file).
// Stdlib only (node:fs, node:path, node:url). No clock, no randomness, no network.
// Budgets are by WORK (line solves / DFS nodes), never by the wall clock, so two
// executions write byte-identical output. Reads only /input (or MAKEFUN_INPUT_DIR),
// writes only /output (or MAKEFUN_OUTPUT_DIR).
//
// Architecture:
// - One fused line DP (forward-backward, O(L*k)) gives, in a single pass,
//   feasibility + forced cells + per-cell fill counts. Scratch buffers are reused
//   across calls; nothing is allocated in the hot loop. Fill counts are built with
//   a difference array (range-add per block placement), not a per-cell inner loop.
// - Propagation: dirty-line queue to a fixed point on one Int8Array grid, with an
//   undo trail (no grid copies in the DFS). Every forced cell records its forcing
//   line in `reason[]` so nogood learning can be added later without a rewrite.
// - Targeted probing: at a stuck node, probe the top-10 most skewed cells (by the
//   DP fill ratios, row+column mean), both values; harvest contradictions and
//   agreements. Probing runs on grid copies (the DFS itself uses the trail).
// - Search: DFS on the most skewed cell, majority value first.
// - Budgeting: small puzzles first, per-puzzle node/work caps, one global work cap,
//   then a revisit pass over unsolved puzzles (largest progress first) from their
//   partial grids. Every puzzle always gets a well-formed answer file.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

// ---- budgets (tunable; calibrated against measured speed in validation) ----
// Measured speed ~33k line solves/sec on this machine, so a 20 s practice
// wall is ~660k line solves. The 6 small/mid puzzles need only ~82k; the
// big-4 make no progress even at 1.5M each, so their caps are kept small and
// the global cap binds the total wall.
// Tier by max side: 0 = <=30, 1 = 40-50, 2 = 60-70.
const NODE_CAP1 = [2000, 5000, 15000]; // pass 1 node cap, by tier
const NODE_CAP2 = [8000, 20000, 60000]; // pass 2 (revisit) node cap, by tier
const WORK_CAP1 = [60000, 250000, 100000]; // pass 1 work cap (line solves), by tier
const WORK_SLICE2 = 50000; // max work spent on one puzzle in one revisit round
const GLOBAL_WORK_CAP = 600000; // total line solves for the whole set (~18 s)
const MAX_CLAUSES = 20000; // v3-test: raised cap (was 3000)
const MAX_CLAUSE_LEN = 300; // discard longer (weaker) conflict clauses
const PROBE_TOP = 10;
const FULL_PROBE_MAX = 2500; // probe every unknown cell while unknowns <= this
// (full probing is far more effective than top-10 on the 40-50 tier and
// affordable there; on the 60-70 tier it is unaffordable, so use top-10).
const CAP_GUARD = 1099511627776; // 2^40: above this, float64 counts may lose integer
// precision, so forced-FILLED is skipped (forced-EMPTY stays exact).

// ---- v3 A/B flags (Phase 1 levers; set to the adopted set at the end) ----
const F_PROBE_GUIDED = false; // #1 probing-guided variable selection — DISCARDED (1,08x i007, worse on avg)
const F_LINE_GUIDED = true; // #2 most-constrained-line-guided cell choice
const F_CLAUSE_CAP64 = false; // #5 cap clause length 300 -> 64 — DISCARDED (see log)
const F_CLAUSE_REDUCE = false; // #3 periodic clause DB reduction
const F_BINARY_IMPL = false; // #4 binary implication clauses — DISCARDED (see log)
const F_SPRINT = false; // #6 plod & sprint adaptive — DISCARDED (see log)
const SPRINT_PERIOD = 10; // lever #6: probe (plod) every Nth node, sprint the rest
const F_PROBE_GROUP = false; // #7 grouping per line — DISCARDED (see log)

// Lever #5: effective clause-length cap (64 when the flag is on, else 300).
const EFFECTIVE_CLAUSE_LEN = F_CLAUSE_CAP64 ? 64 : MAX_CLAUSE_LEN;

// Propagation outcomes.
const PROP_OK = 0;
const PROP_SOLVED = 1;
const PROP_CONTRADICTION = -1;
const PROP_WORKCAP = 2;

// Reason codes for a set cell (kept for future nogood learning).
const REASON_UNSET = -3; // cell is unknown
const REASON_DECISION = -1; // set by a DFS branch (an assumption)
const REASON_PROBE = -2; // set by probing (contradiction / agreement)
const REASON_CARRIED = -4; // carried in from a previous pass (reason unknown)
const REASON_CLAUSE = -5; // set by a learned nogood (unit propagation)

// ---------------------------------------------------------------------------
// Fused line DP
// ---------------------------------------------------------------------------

// Scratch buffers for the line DP, sized for the largest line / longest clue.
// Defaults cover the bounty's max side (70) and max block count (35).
export function makeLineScratch(lmax = 70, kmax = 35) {
  const FS = lmax + 1;
  const BS = lmax + 2;
  return {
    LMAX: lmax,
    KMAX: kmax,
    FS,
    BS,
    fwd: new Float64Array((kmax + 1) * FS),
    bwd: new Float64Array((kmax + 2) * BS),
    diff: new Float64Array(lmax + 1),
    cnt: new Float64Array(lmax),
    frc: new Int8Array(lmax),
    prefE: new Int32Array(lmax + 1),
    prefF: new Int32Array(lmax + 1),
    line: new Int8Array(lmax),
  };
}

// Solve one line: cells (Int8Array, length L, values UNKNOWN/FILLED/EMPTY),
// clue (array of block lengths, length k). Writes sc.cnt (fill counts per cell)
// and sc.frc (0 = not forced, FILLED, EMPTY). Returns the number of feasible
// arrangements (0 = infeasible). One O(L*k) forward-backward pass.
export function lineDP(cells, L, clue, k, sc) {
  const { fwd, bwd, diff, cnt, frc, prefE, prefF, FS, BS } = sc;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = cells[i];
    prefE[i + 1] = prefE[i] + (c === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (c === FILLED ? 1 : 0);
  }
  // Forward: fwd[j][i] = ways to place blocks 0..j-1 within cells [0,i).
  // Boundary cells fwd[j][0] (j>=1) are read by the recurrence but never
  // written by it; the scratch is reused across calls, so set them here.
  fwd[0] = 1;
  for (let j = 1; j <= k; j++) fwd[j * FS] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  let maxF = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * FS;
    const pbase = (j - 1) * FS;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (cells[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && prefE[i] - prefE[s] === 0) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) v += fwd[pbase + s - 1];
      }
      fwd[base + i] = v;
      if (v > maxF) maxF = v;
    }
  }
  const total = fwd[k * FS + L];
  if (total === 0) return 0;
  // Backward: bwd[j][i] = ways to place blocks j..k-1 within cells [i,L).
  // Boundary cells bwd[j][L] (j<k) are read but never written by the
  // recurrence; set them here (0 blocks fit in an empty range only for j==k).
  const kb = k * BS;
  for (let i = 0; i <= L; i++) bwd[kb + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * BS + L] = 0;
  let maxB = 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * BS;
    const nbase = (j + 1) * BS;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== FILLED) v = bwd[base + i + 1];
      const e = i + len;
      if (e <= L && prefE[e] - prefE[i] === 0) {
        if (j === k - 1) v += bwd[kb + e];
        else if (e < L && cells[e] !== FILLED) v += bwd[nbase + e + 1];
      }
      bwd[base + i] = v;
      if (v > maxB) maxB = v;
    }
  }
  // Fill counts: for each block and each valid start, range-add
  // before*after to the cells the block covers (difference array).
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const e = s + len;
      let before;
      if (j === 0) before = fwd[s];
      else {
        if (s < 1 || cells[s - 1] === FILLED) continue;
        before = fwd[j * FS + s - 1];
      }
      if (before === 0) continue;
      let after;
      if (j === k - 1) after = bwd[kb + e];
      else {
        if (e >= L || cells[e] === FILLED) continue;
        after = bwd[(j + 1) * BS + e + 1];
      }
      if (after === 0) continue;
      const ways = before * after;
      diff[s] += ways;
      diff[e] -= ways;
    }
  }
  // A forced-FILLED verdict needs exact integer counts; above the guard the
  // float64 values may have lost integer precision, so only forced-EMPTY
  // (count == 0, exact under any rounding) is reported then.
  const exact = total <= CAP_GUARD && maxF <= CAP_GUARD && maxB <= CAP_GUARD;
  let run = 0;
  for (let x = 0; x < L; x++) {
    run += diff[x];
    cnt[x] = run;
    if (run === 0) frc[x] = EMPTY;
    else if (exact && run === total) frc[x] = FILLED;
    else frc[x] = 0;
  }
  return total;
}

// ---------------------------------------------------------------------------
// Solver workspace (one per puzzle)
// ---------------------------------------------------------------------------

function tierOf(W, H) {
  const m = W > H ? W : H;
  if (m <= 30) return 0;
  if (m <= 50) return 1;
  return 2;
}

function makeWorkspace(puzzle, work, startClauses) {
  const { W, H } = puzzle;
  const N = W * H;
  const ws = {
    puzzle,
    W,
    H,
    N,
    grid: new Int8Array(N),
    reason: new Int32Array(N).fill(REASON_UNSET),
    reasonAux: new Int32Array(N),
    // Undo trail (parallel arrays; at most N entries alive at once, since a
    // cell is set at most once along any search path before it is undone).
    tCell: new Int32Array(N),
    tPrev: new Int8Array(N),
    tReason: new Int32Array(N),
    tAux: new Int32Array(N),
    tLen: 0,
    // Cached fill counts from the last DP of each line (exact at any fixed
    // point: a line is re-run whenever one of its cells changes).
    rowCnt: new Float64Array(N).fill(-1),
    rowTot: new Float64Array(H).fill(-1),
    colCnt: new Float64Array(N).fill(-1),
    colTot: new Float64Array(W).fill(-1),
    // Dirty-line queue (line ids 0..H-1 rows, H..H+W-1 columns).
    q: [],
    qHead: 0,
    inQ: new Uint8Array(H + W),
    unknown: N,
    nodes: 0,
    out: false, // set when a budget is exhausted: unwind the whole search
    work, // shared global counter { n }
    workLimit: 0, // absolute work cap for this puzzle-pass
    // Candidate shortlist (top-PROBE_TOP skewed cells), reused, no allocation.
    candI: new Int32Array(PROBE_TOP),
    candP: new Float64Array(PROBE_TOP),
    candC: new Float64Array(PROBE_TOP),
    probeTrials: 0, // diagnostics: probe trial calls in this workspace
    // Probe trial state (two grids, one shared queue; trials run in sequence).
    trial: {
      q: [],
      qHead: 0,
      inQ: new Uint8Array(H + W),
      unknown: 0,
      gridA: new Int8Array(N),
      gridB: new Int8Array(N),
      // Nogood learning (v2): reason tracking inside a probe trial, so a
      // trial contradiction can be resolved to main-grid antecedents.
      reason: new Int32Array(N).fill(REASON_UNSET),
      time: new Int32Array(N).fill(-1),
      setList: [],
      step: 0,
      assumeCell: -1,
      assumeVal: 0,
      conflictLine: -1,
    },
    // Nogood learning (v2 + v3 watched literals): learned conflict clauses.
    // A clause is an Int32Array of encoded literals (cell*4 + value); it
    // says those assignments cannot all hold (they made one line infeasible).
    // As a disjunction, a literal (cell,v) is TRUE iff cell != v, FALSE iff
    // cell == v. Each clause watches two literals (clauseW1/W2 positions);
    // watchList[lit] lists the clauses watching that literal. When a cell is
    // set to v, the literal (cell,v) becomes FALSE and its watchers are
    // re-examined (queued in falseLits). This replaces v2's check-once
    // pending queue: clauses now stay live for the whole search (fixing
    // v2's defect #2, verified in code).
    conflictLine: -1,
    clauses: [],
    clauseHash: new Set(),
    clauseW1: [], // watch position 1 per clause (parallel to clauses)
    clauseW2: [], // watch position 2 per clause
    watchList: new Array(4 * N), // per literal: array of clause indices (or undefined)
    falseLits: [], // literals (cell*4+v) whose cell was set to v (watch false)
    falseLitQueued: new Uint8Array(4 * N),
    learnWork: 0,
    clausesLearned: 0, // diagnostics: clauses learned in this workspace
    conflicts: 0, // diagnostics: main-propagate contradictions
    probeContra: 0, // diagnostics: probe-found contradictions (both values)
    learnSkipLen: 0, // diagnostics: learn rejected (clause too long)
    learnSkipDup: 0, // diagnostics: learn rejected (duplicate clause)
    learnSkipEmpty: 0, // diagnostics: learn rejected (no literals)
    learnSkipCap: 0, // diagnostics: learn rejected (clause cap reached)
    clauseLenHist: new Int32Array(MAX_CLAUSE_LEN + 1), // learned clauses by length
    clauseUnitFire: new Int32Array(MAX_CLAUSE_LEN + 1), // unit-forcing events by clause length
    probeCells: 0, // diagnostics: probeCell invocations (both values tried)
    branchCell: -1, // lever #1: probed cell whose trial forced the most cells
    branchScore: -1, // lever #1: that trial's forced-cell count (incl. assumption)
    depth: 0, // lever #4: current DFS depth (binary implications: root only)
  };
  // Carry learned clauses across passes: reuse the shared array and rebuild
  // the dedup set here; the watch structures are rebuilt by carryClauses()
  // in solvePuzzle, AFTER the resumed partial grid is in place (watch
  // placement depends on the grid).
  if (startClauses && startClauses.length > 0) {
    ws.clauses = startClauses;
    for (let ci = 0; ci < startClauses.length; ci++) {
      ws.clauseHash.add(clauseHashOf(startClauses[ci]));
    }
  }
  return ws;
}

// Rebuild watch structures for clauses carried across passes, after the
// resumed partial grid is in place. Queues each clause's watched literals so
// a carried clause that is already unit/conflicting against the resumed grid
// is caught by the first checkLearned. Watches are the first two non-false
// literals (else positions 0,1 for a violated clause).
function carryClauses(ws, startClauses) {
  for (let ci = 0; ci < startClauses.length; ci++) {
    const cl = startClauses[ci];
    let w1 = -1, w2 = -1;
    for (let k = 0; k < cl.length; k++) {
      const lit = cl[k];
      const g = ws.grid[lit >> 2];
      if (g === UNKNOWN || g !== (lit & 3)) {
        if (w1 < 0) w1 = k;
        else if (w2 < 0) { w2 = k; break; }
      }
    }
    if (w1 < 0) { w1 = 0; w2 = cl.length > 1 ? 1 : 0; }
    else if (w2 < 0) w2 = w1 === 0 ? (cl.length > 1 ? 1 : 0) : 0;
    ws.clauseW1.push(w1);
    ws.clauseW2.push(w2);
    addWatch(ws, ci, cl[w1]);
    if (w1 !== w2) addWatch(ws, ci, cl[w2]);
    queueFalseLit(ws, cl[w1]);
    if (w1 !== w2) queueFalseLit(ws, cl[w2]);
  }
}

function markDirty(ws, id) {
  if (!ws.inQ[id]) {
    ws.inQ[id] = 1;
    ws.q.push(id);
  }
}

function markCellDirty(ws, i) {
  markDirty(ws, (i / ws.W) | 0);
  markDirty(ws, ws.H + (i % ws.W));
}

// Set a cell, recording the change on the undo trail with its reason.
// aux carries extra reason info (clause index when reason is REASON_CLAUSE).
function setCell(ws, i, v, reason, aux = 0) {
  ws.tCell[ws.tLen] = i;
  ws.tPrev[ws.tLen] = ws.grid[i];
  ws.tReason[ws.tLen] = ws.reason[i];
  ws.tAux[ws.tLen] = ws.reasonAux[i];
  ws.tLen++;
  ws.grid[i] = v;
  ws.reason[i] = reason;
  ws.reasonAux[i] = aux;
  ws.unknown--;
  markCellDirty(ws, i);
  // A changed cell can make a watched nogood unit/conflicting: queue the
  // literal (cell set to this value) for watched-literal examination.
  queueFalseLit(ws, i * 4 + v);
}

function undoTo(ws, mark) {
  while (ws.tLen > mark) {
    ws.tLen--;
    const i = ws.tCell[ws.tLen];
    ws.grid[i] = ws.tPrev[ws.tLen];
    ws.reason[i] = ws.tReason[ws.tLen];
    ws.reasonAux[i] = ws.tAux[ws.tLen];
    ws.unknown++;
  }
}

// ---------------------------------------------------------------------------
// Propagation (dirty-line queue to a fixed point, on the main workspace)
// ---------------------------------------------------------------------------

// Drain the dirty queue. Returns PROP_OK / PROP_SOLVED / PROP_CONTRADICTION /
// PROP_WORKCAP. Applies forced cells (recording trail + reason + count cache).
function propagate(ws, sc) {
  const { W, H, grid, puzzle } = ws;
  const { rows, cols } = puzzle;
  ws.conflictLine = -1;
  while (ws.qHead < ws.q.length) {
    const id = ws.q[ws.qHead++];
    ws.inQ[id] = 0;
    if (id < H) {
      const y = id;
      const clue = rows[y];
      const base = y * W;
      for (let x = 0; x < W; x++) {
        sc.line[x] = grid[base + x];
      }
      // v3 FIX (fuzz soundness, 2026-12-03): a fully assigned line used to
      // be SKIPPED here (`if (!hasUnknown) continue`), so a line completed
      // by a direct set (branch decision / clause / probe adoption) was never
      // verified against its clue. A wrong set that completed a line went
      // undetected, and the solver could return a fully assigned grid that
      // does not satisfy the clues (fuzz: 10x10 seed 1101, v1/v2/v3 all
      // failed). Always run the DP: on a complete line it returns total=1
      // when consistent, 0 (contradiction) when not. Cost is one line solve
      // per line when it becomes complete — negligible against the budget.
      ws.work.n++;
      if (ws.work.n > ws.workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, W, clue, clue.length, sc);
      if (total === 0) {
        ws.conflictLine = id;
        return PROP_CONTRADICTION;
      }
      for (let x = 0; x < W; x++) ws.rowCnt[base + x] = sc.cnt[x];
      ws.rowTot[y] = total;
      for (let x = 0; x < W; x++) {
        const f = sc.frc[x];
        if (f !== 0 && grid[base + x] === UNKNOWN) setCell(ws, base + x, f, y);
      }
    } else {
      const x = id - H;
      const clue = cols[x];
      for (let y = 0; y < H; y++) {
        sc.line[y] = grid[y * W + x];
      }
      // v3 FIX: same as above (verify a complete column).
      ws.work.n++;
      if (ws.work.n > ws.workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, H, clue, clue.length, sc);
      if (total === 0) {
        ws.conflictLine = id;
        return PROP_CONTRADICTION;
      }
      for (let y = 0; y < H; y++) ws.colCnt[y * W + x] = sc.cnt[y];
      ws.colTot[x] = total;
      for (let y = 0; y < H; y++) {
        const f = sc.frc[y];
        if (f !== 0 && grid[y * W + x] === UNKNOWN) setCell(ws, y * W + x, f, H + x);
      }
    }
    if (ws.unknown === 0) return PROP_SOLVED;
  }
  ws.q.length = 0;
  ws.qHead = 0;
  return ws.unknown === 0 ? PROP_SOLVED : PROP_OK;
}

// ---------------------------------------------------------------------------
// Probe trials (on grid copies; no trail, no reason, no count cache)
// ---------------------------------------------------------------------------

function markDirtyT(t, id) {
  if (!t.inQ[id]) {
    t.inQ[id] = 1;
    t.q.push(id);
  }
}

// Propagate a trial grid to a fixed point. t.unknown is updated in place.
// Returns PROP_OK / PROP_SOLVED / PROP_CONTRADICTION / PROP_WORKCAP.
function propagateTrial(t, grid, W, H, rows, cols, work, workLimit, sc) {
  while (t.qHead < t.q.length) {
    const id = t.q[t.qHead++];
    t.inQ[id] = 0;
    if (id < H) {
      const y = id;
      const clue = rows[y];
      const base = y * W;
      for (let x = 0; x < W; x++) {
        sc.line[x] = grid[base + x];
      }
      // v3 FIX (fuzz soundness, 2026-12-03): verify a complete line too —
      // the probe assumption can complete a row, and skipping it let a
      // contradictory trial return PROP_SOLVED with a wrong grid, which
      // probeCell then copied wholesale. See propagate() for the full note.
      work.n++;
      if (work.n > workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, W, clue, clue.length, sc);
      if (total === 0) {
        t.conflictLine = id;
        return PROP_CONTRADICTION;
      }
      for (let x = 0; x < W; x++) {
        const f = sc.frc[x];
        if (f !== 0 && grid[base + x] === UNKNOWN) {
          const ci = base + x;
          grid[ci] = f;
          t.reason[ci] = id;
          t.time[ci] = t.step++;
          t.setList.push(ci);
          t.unknown--;
          markDirtyT(t, H + x); // crossing column
        }
      }
    } else {
      const x = id - H;
      const clue = cols[x];
      for (let y = 0; y < H; y++) {
        sc.line[y] = grid[y * W + x];
      }
      // v3 FIX: same as above (verify a complete column).
      work.n++;
      if (work.n > workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, H, clue, clue.length, sc);
      if (total === 0) {
        t.conflictLine = id;
        return PROP_CONTRADICTION;
      }
      for (let y = 0; y < H; y++) {
        const f = sc.frc[y];
        if (f !== 0 && grid[y * W + x] === UNKNOWN) {
          const ci = y * W + x;
          grid[ci] = f;
          t.reason[ci] = id;
          t.time[ci] = t.step++;
          t.setList.push(ci);
          t.unknown--;
          markDirtyT(t, y); // crossing row
        }
      }
    }
    if (t.unknown === 0) return PROP_SOLVED;
  }
  t.q.length = 0;
  t.qHead = 0;
  return t.unknown === 0 ? PROP_SOLVED : PROP_OK;
}

// One probe trial: copy the base grid, set cell to value, propagate from that
// cell's row and column only. Returns PROP_*; the trial grid is outGrid.
// Records the trial's reason graph (forcing line + set order per cell) so a
// contradiction can be resolved to main-grid antecedents.
function probeTrial(ws, sc, cell, value, outGrid) {
  ws.probeTrials++;
  const t = ws.trial;
  // Reset the previous trial's reason/time records (only the cells it set).
  for (let k = 0; k < t.setList.length; k++) {
    const ci = t.setList[k];
    t.reason[ci] = REASON_UNSET;
    t.time[ci] = -1;
  }
  t.setList.length = 0;
  t.step = 0;
  t.conflictLine = -1;
  t.assumeCell = cell;
  t.assumeVal = value;
  outGrid.set(ws.grid);
  outGrid[cell] = value;
  t.reason[cell] = REASON_DECISION;
  t.time[cell] = t.step++;
  t.setList.push(cell);
  t.unknown = ws.unknown - 1;
  t.q.length = 0;
  t.qHead = 0;
  t.inQ.fill(0);
  const y = (cell / ws.W) | 0;
  const x = cell % ws.W;
  markDirtyT(t, y);
  markDirtyT(t, ws.H + x);
  return propagateTrial(
    t, outGrid, ws.W, ws.H, ws.puzzle.rows, ws.puzzle.cols, ws.work, ws.workLimit, sc
  );
}

// ---------------------------------------------------------------------------
// Nogood learning (v2): line-conflict clauses + unit propagation
// ---------------------------------------------------------------------------
// Soundness: a line's feasibility depends ONLY on the cells of that line, so
// when a line is infeasible, the set of its current assignments is a valid
// nogood — no matter how those assignments were derived (propagation, probe
// or decision). The learned clause (the negation of those assignments) is
// unit-propagated at every fixed point: if all but one of its literals hold,
// the last cell is forced to the opposite value.

// Hash of a clause's encoded literals (dedup; a rare collision only skips
// learning one clause, never affects soundness).
function clauseHashOf(lits) {
  let h = 0;
  for (let k = 0; k < lits.length; k++) h = (h * 31 + lits[k]) | 0;
  return h;
}

// Queue a literal for watched-literal examination (deduped): the literal
// (cell*4+v) is queued when the cell is set to v, making the disjunctive
// literal (cell != v) FALSE. Stale entries (cell no longer has this value,
// e.g. after backtracking) are skipped when processed.
function queueFalseLit(ws, lit) {
  if (!ws.falseLitQueued[lit]) {
    ws.falseLitQueued[lit] = 1;
    ws.falseLits.push(lit);
  }
}

function addWatch(ws, ci, lit) {
  let wl = ws.watchList[lit];
  if (!wl) ws.watchList[lit] = wl = [];
  wl.push(ci);
}

// Register a learned clause (Int32Array of encoded literals) with watched
// literals. Evaluates it against the current grid to place the watches:
// the first two non-false literals (a unit clause watches its single
// unassigned literal + one false literal; a violated clause watches 0,1).
// If the clause is already unit, forces the cell immediately (the probe
// case: the assumption's value is proven impossible). Returns true if the
// clause was registered (false on duplicate / cap / empty / too long; the
// skip is counted by the caller-facing counters).
function addClause(ws, arr) {
  if (arr.length === 0) {
    ws.learnSkipEmpty++;
    return false;
  }
  if (arr.length > EFFECTIVE_CLAUSE_LEN) {
    ws.learnSkipLen++;
    return false;
  }
  const h = clauseHashOf(arr);
  if (ws.clauseHash.has(h)) {
    ws.learnSkipDup++;
    return false;
  }
  if (ws.clauses.length >= MAX_CLAUSES) {
    ws.learnSkipCap++;
    return false;
  }
  ws.clauseHash.add(h);
  const ci = ws.clauses.length;
  ws.clauses.push(arr);
  ws.clausesLearned++;
  ws.clauseLenHist[arr.length]++;
  ws.work.n += 1;
  let w1 = -1, w2 = -1, unitPos = -1;
  for (let k = 0; k < arr.length; k++) {
    const lit = arr[k];
    const g = ws.grid[lit >> 2];
    if (g === UNKNOWN || g !== (lit & 3)) {
      if (w1 < 0) w1 = k;
      else if (w2 < 0) { w2 = k; break; }
    }
  }
  if (w1 < 0) {
    w1 = 0;
    w2 = arr.length > 1 ? 1 : 0;
  } else if (w2 < 0) {
    const lit = arr[w1];
    if (ws.grid[lit >> 2] === UNKNOWN) unitPos = w1;
    w2 = w1 === 0 ? (arr.length > 1 ? 1 : 0) : 0;
  }
  ws.clauseW1.push(w1);
  ws.clauseW2.push(w2);
  addWatch(ws, ci, arr[w1]);
  if (w1 !== w2) addWatch(ws, ci, arr[w2]);
  if (unitPos >= 0) {
    const lit = arr[unitPos];
    const opp = (lit & 3) === FILLED ? EMPTY : FILLED;
    ws.clauseUnitFire[arr.length]++;
    setCell(ws, lit >> 2, opp, REASON_CLAUSE, ci);
  }
  return true;
}

// Learn a clause from the conflicting line recorded by propagate().
// Returns true if a clause was learned.
function learnFromConflict(ws) {
  const id = ws.conflictLine;
  if (id < 0) return false;
  if (ws.clauses.length >= MAX_CLAUSES) {
    ws.learnSkipCap++;
    return false;
  }
  const { W, H, grid } = ws;
  const lits = [];
  if (id < H) {
    const base = id * W;
    for (let x = 0; x < W; x++) {
      const v = grid[base + x];
      if (v !== UNKNOWN) lits.push((base + x) * 4 + v);
    }
  } else {
    const x = id - H;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      const v = grid[i];
      if (v !== UNKNOWN) lits.push(i * 4 + v);
    }
  }
  return addClause(ws, new Int32Array(lits));
}

// Resolve a probe trial's contradiction to a learned clause over main-grid
// cells + the probe assumption. The trial's conflicting line is infeasible
// given (main-grid cells in it + trial-forced cells + assumption). Walk the
// trial reason graph: a trial-forced cell is replaced by the set cells of its
// forcing line that were set before it (its true antecedents); main-grid
// cells and the assumption are kept as literals. The result (antecedents +
// assumption) cannot all hold, so it is a valid nogood. Returns true if a
// clause was learned. Must be called BEFORE the next probeTrial runs, because
// that overwrites the trial reason graph.
function learnFromProbeTrial(ws, trialGrid) {
  const t = ws.trial;
  const id = t.conflictLine;
  if (id < 0) return false;
  if (ws.clauses.length >= MAX_CLAUSES) {
    ws.learnSkipCap++;
    return false;
  }
  const { W, H } = ws;
  const stack = [];
  const seen = new Uint8Array(ws.N);
  const antecedents = new Map();
  const seed = (ci) => {
    if (seen[ci]) return;
    seen[ci] = 1;
    stack.push(ci);
  };
  if (id < H) {
    const base = id * W;
    for (let x = 0; x < W; x++) {
      if (trialGrid[base + x] !== UNKNOWN) seed(base + x);
    }
  } else {
    const x = id - H;
    for (let y = 0; y < H; y++) {
      if (trialGrid[y * W + x] !== UNKNOWN) seed(y * W + x);
    }
  }
  let visited = 0;
  while (stack.length > 0) {
    if (++visited > 500) return false; // walk too big: skip learning
    ws.learnWork++;
    const ci = stack.pop();
    if (ci === t.assumeCell) {
      antecedents.set(ci, trialGrid[ci]);
      continue;
    }
    const r = t.reason[ci];
    if (r >= 0) {
      const tCi = t.time[ci];
      if (r < H) {
        const base = r * W;
        for (let x = 0; x < W; x++) {
          const cj = base + x;
          if (trialGrid[cj] !== UNKNOWN && t.time[cj] < tCi) seed(cj);
        }
      } else {
        const x = r - H;
        for (let y = 0; y < H; y++) {
          const cj = y * W + x;
          if (trialGrid[cj] !== UNKNOWN && t.time[cj] < tCi) seed(cj);
        }
      }
    } else {
      antecedents.set(ci, trialGrid[ci]);
    }
  }
  const lits = [];
  for (const [ci, v] of antecedents) lits.push(ci * 4 + v);
  return addClause(ws, new Int32Array(lits));
}

// Lever #4 (binary implication clauses, FP2-style) — SOUND version.
// A probe trial's forced cells follow from (base grid + assumption). A
// binary clause [assumption, opposite(forced)] is therefore only globally
// valid when the base grid holds no branch decisions — i.e. at DFS depth 0
// (the root of a pass, whose base grid is the sound partial grid from the
// previous pass). At depth > 0 the same implication would omit the decision
// antecedents and could prune the true solution, so it is NOT learned.
// (This is why v2's learnFromProbeTrial is sound: it resolves the trial's
// reason graph and keeps the base-grid antecedents in the clause.)
// At most 64 implications per trial (earliest forced first — the most
// directly implied); the shared MAX_CLAUSES cap still applies, duplicates
// are skipped via clauseHash. Must be called before the next probeTrial
// runs (it resets the trial's setList).
function learnBinaryImplications(ws, trialGrid) {
  if (ws.depth !== 0) return;
  const t = ws.trial;
  if (t.setList.length <= 1) return;
  const aCell = t.assumeCell;
  const aVal = t.assumeVal;
  const lim = Math.min(t.setList.length, 65); // assumption + 64 forced
  for (let k = 1; k < lim; k++) {
    const ci = t.setList[k];
    const fv = trialGrid[ci];
    if (fv === UNKNOWN) continue;
    if (ws.clauses.length >= MAX_CLAUSES) {
      ws.learnSkipCap++;
      return;
    }
    const opp = fv === FILLED ? EMPTY : FILLED;
    addClause(ws, new Int32Array([aCell * 4 + aVal, ci * 4 + opp]));
  }
}

// Watched-literal unit propagation (v3, Fase 2 step 1). Processes the
// false-literal queue: each queued literal (cell*4+v) means the cell was set
// to v, so the disjunctive literal (cell != v) became FALSE, and the clauses
// watching it must be re-examined. A clause is re-examined only when a
// watched literal becomes false — unlike v2's check-once pending queue,
// clauses stay live for the whole search (this fixes v2's defect #2,
// verified in code). Stale queue entries (cell no longer has this value,
// e.g. after backtracking) are skipped.
// Returns 0 = nothing forced, 1 = forced a cell (re-propagate),
// -1 = contradiction (a nogood is violated), 3 = work cap hit.
function checkLearned(ws) {
  let inspected = 0;
  let forced = false;
  const account = () => {
    ws.learnWork += inspected;
    inspected = 0;
    if (ws.learnWork >= 100) {
      ws.work.n += (ws.learnWork / 100) | 0;
      ws.learnWork %= 100;
    }
  };
  while (ws.falseLits.length > 0) {
    const lit = ws.falseLits.pop();
    ws.falseLitQueued[lit] = 0;
    const cell = lit >> 2;
    const v = lit & 3;
    if (ws.grid[cell] !== v) continue; // stale: cell no longer has this value
    const wl = ws.watchList[lit];
    if (!wl || wl.length === 0) continue;
    let i = 0;
    while (i < wl.length) {
      const ci = wl[i];
      const cl = ws.clauses[ci];
      if (!cl) {
        wl[i] = wl[wl.length - 1];
        wl.pop();
        continue;
      }
      const w1 = ws.clauseW1[ci];
      const w2 = ws.clauseW2[ci];
      let fpos = -1;
      if (cl[w1] === lit) fpos = w1;
      else if (cl[w2] === lit) fpos = w2;
      else {
        i++; // stale watch entry (watch moved already); skip
        continue;
      }
      inspected += cl.length;
      const opos = fpos === w1 ? w2 : w1;
      const olit = cl[opos];
      const ocell = olit >> 2;
      const oval = olit & 3;
      const og = ws.grid[ocell];
      if (og !== UNKNOWN && og !== oval) {
        // Other watch is TRUE: clause satisfied. Leave watches.
        i++;
        continue;
      }
      // Look for a replacement watch (a non-false literal, not the watches).
      let repl = -1;
      for (let k = 0; k < cl.length; k++) {
        if (k === w1 || k === w2) continue;
        const l2 = cl[k];
        const g2 = ws.grid[l2 >> 2];
        if (g2 === UNKNOWN || g2 !== (l2 & 3)) { repl = k; break; }
      }
      if (repl >= 0) {
        // Move the false watch to repl: remove ci from this watch list
        // (swap-remove) and add it to the new literal's list.
        wl[i] = wl[wl.length - 1];
        wl.pop();
        if (fpos === w1) ws.clauseW1[ci] = repl;
        else ws.clauseW2[ci] = repl;
        addWatch(ws, ci, cl[repl]);
        continue; // re-examine position i (swapped-in clause)
      }
      // No replacement: the other watch decides.
      if (og === UNKNOWN) {
        // Unit: force the other cell to the opposite of its literal value.
        const opp = oval === FILLED ? EMPTY : FILLED;
        ws.clauseUnitFire[cl.length]++;
        setCell(ws, ocell, opp, REASON_CLAUSE, ci);
        forced = true;
        account();
        if (ws.work.n > ws.workLimit) return 3;
        i++;
        continue;
      }
      // Other watch is FALSE too: every literal false -> contradiction.
      account();
      if (ws.work.n > ws.workLimit) return 3;
      return -1;
    }
  }
  account();
  if (ws.work.n > ws.workLimit) return 3;
  return forced ? 1 : 0;
}

// Propagate to a fixed point, then unit-propagate learned clauses, looping
// until neither forces anything. Learns a clause on a line contradiction.
function propagateFull(ws, sc) {
  for (;;) {
    const pr = propagate(ws, sc);
    if (pr === PROP_CONTRADICTION) {
      ws.conflicts++;
      learnFromConflict(ws);
      return PROP_CONTRADICTION;
    }
    if (pr === PROP_WORKCAP) return PROP_WORKCAP;
    if (pr === PROP_SOLVED) return PROP_SOLVED;
    const lr = checkLearned(ws);
    if (lr === -1) return PROP_CONTRADICTION;
    if (lr === 3) return PROP_WORKCAP;
    if (lr === 0) return PROP_OK;
    // lr === 1: a learned clause forced cells; loop to propagate again.
  }
}

// ---------------------------------------------------------------------------
// Candidate selection (top-PROBE_TOP most skewed unknown cells)
// ---------------------------------------------------------------------------

// Fill ws.candI/candP with the top skewed cells (|p-0.5| desc, ties by lowest
// index first). Returns the number of candidates. No allocation.
function selectCandidates(ws) {
  const { W, grid, rowCnt, rowTot, colCnt, colTot } = ws;
  const candI = ws.candI;
  const candP = ws.candP;
  const candC = ws.candC;
  let n = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const rc = rowCnt[i];
    const cc = colCnt[i];
    if (rc < 0 || cc < 0) continue;
    const y = (i / W) | 0;
    const x = i % W;
    const rt = rowTot[y];
    const ct = colTot[x];
    if (rt <= 0 || ct <= 0) continue;
    const p = (rc / rt + cc / ct) / 2;
    const conf = p >= 0.5 ? p - 0.5 : 0.5 - p;
    if (n < PROBE_TOP || conf > candC[n - 1]) {
      let pos = n;
      while (pos > 0 && conf > candC[pos - 1]) pos--;
      const lim = n < PROBE_TOP ? n : PROBE_TOP - 1;
      for (let k = lim; k > pos; k--) {
        candI[k] = candI[k - 1];
        candP[k] = candP[k - 1];
        candC[k] = candC[k - 1];
      }
      candI[pos] = i;
      candP[pos] = p;
      candC[pos] = conf;
      if (n < PROBE_TOP) n++;
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// DFS: propagate + targeted probing + count-guided branching
// ---------------------------------------------------------------------------

// Adopt a trial grid wholesale into the base grid: every cell the trial set
// (the probed cell plus everything its propagation forced) is logically
// implied once the other value is known to contradict, so all of it is sound.
// This is the harvest that makes probing productive; setting only the probed
// cell throws away most of what the trial proved.
function adoptTrialGrid(ws, trialGrid) {
  for (let i = 0; i < ws.grid.length; i++) {
    if (ws.grid[i] === UNKNOWN && trialGrid[i] !== UNKNOWN) {
      setCell(ws, i, trialGrid[i], REASON_PROBE);
    }
  }
}

// Fill probability of one cell from the cached counts (0.5 when unknown).
function cellP(ws, i) {
  const rc = ws.rowCnt[i];
  const cc = ws.colCnt[i];
  if (rc < 0 || cc < 0) return 0.5;
  const y = (i / ws.W) | 0;
  const x = i % ws.W;
  const rt = ws.rowTot[y];
  const ct = ws.colTot[x];
  if (rt <= 0 || ct <= 0) return 0.5;
  return (rc / rt + cc / ct) / 2;
}

// Probe one cell (both values, minority first). Returns:
//   2 = a trial solved the puzzle (solution copied into ws.grid),
//   3 = work cap hit, -1 = both values contradict (node contradiction),
//   1 = the probe forced cells, 0 = nothing forced.
// Lever #1 (probing-guided variable selection): record how many cells a
// probe trial forced internally (trial setList, including the assumption).
// The most "consequential" probed cell becomes the branch candidate. The
// signal is free: the trials already ran. Only the max over both trials and
// over the whole probing pass is kept.
function noteProbeScore(ws, cell) {
  const n = ws.trial.setList.length;
  if (n > ws.branchScore) {
    ws.branchScore = n;
    ws.branchCell = cell;
  }
}

function probeCell(ws, sc, cell, p) {
  ws.probeCells++;
  const minority = p >= 0.5 ? EMPTY : FILLED;
  const majority = p >= 0.5 ? FILLED : EMPTY;
  const r1 = probeTrial(ws, sc, cell, minority, ws.trial.gridA);
  if (F_PROBE_GUIDED) noteProbeScore(ws, cell);
  if (r1 === PROP_SOLVED) {
    ws.grid.set(ws.trial.gridA);
    ws.unknown = 0;
    return 2;
  }
  if (r1 === PROP_WORKCAP) return 3;
  if (F_BINARY_IMPL) learnBinaryImplications(ws, ws.trial.gridA);
  if (r1 === PROP_CONTRADICTION) {
    // Learn from trial 1's contradiction BEFORE trial 2 overwrites the
    // trial reason graph.
    learnFromProbeTrial(ws, ws.trial.gridA);
    const r1b = probeTrial(ws, sc, cell, majority, ws.trial.gridB);
    if (F_PROBE_GUIDED) noteProbeScore(ws, cell);
    if (r1b === PROP_SOLVED) {
      ws.grid.set(ws.trial.gridB);
      ws.unknown = 0;
      return 2;
    }
    if (r1b === PROP_WORKCAP) return 3;
    if (F_BINARY_IMPL) learnBinaryImplications(ws, ws.trial.gridB);
    if (r1b === PROP_CONTRADICTION) {
      learnFromProbeTrial(ws, ws.trial.gridB);
      ws.probeContra++;
      return -1; // both contradict
    }
    adoptTrialGrid(ws, ws.trial.gridB);
    return 1;
  }
  const r2 = probeTrial(ws, sc, cell, majority, ws.trial.gridB);
  if (F_PROBE_GUIDED) noteProbeScore(ws, cell);
  if (r2 === PROP_SOLVED) {
    ws.grid.set(ws.trial.gridB);
    ws.unknown = 0;
    return 2;
  }
  if (r2 === PROP_WORKCAP) return 3;
  if (F_BINARY_IMPL) learnBinaryImplications(ws, ws.trial.gridB);
  if (r2 === PROP_CONTRADICTION) {
    learnFromProbeTrial(ws, ws.trial.gridB);
    adoptTrialGrid(ws, ws.trial.gridA);
    return 1;
  }
  // Agreement harvesting: cells both trials agree on are forced.
  const a = ws.trial.gridA;
  const b = ws.trial.gridB;
  let changed = false;
  for (let i = 0; i < ws.grid.length; i++) {
    if (ws.grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
      setCell(ws, i, a[i], REASON_PROBE);
      changed = true;
    }
  }
  return changed ? 1 : 0;
}

// Lever #2 (most-constrained-line-guided cell choice): pick the line with
// the fewest arrangements (rowTot/colTot, current at a fixed point) among
// lines that still have unknown cells, then the most skewed unknown cell in
// it. MRV / fail-first. Returns -1 if no line qualifies.
function selectLineGuided(ws) {
  const { W, H, grid, rowTot, colTot } = ws;
  let bestLine = -1; // <H: row id; >=H: column id-H
  let bestTot = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowTot[y] <= 0 || rowTot[y] >= bestTot) continue;
    let hasU = false;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === UNKNOWN) { hasU = true; break; }
    }
    if (!hasU) continue;
    bestTot = rowTot[y];
    bestLine = y;
  }
  for (let x = 0; x < W; x++) {
    if (colTot[x] <= 0 || colTot[x] >= bestTot) continue;
    let hasU = false;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { hasU = true; break; }
    }
    if (!hasU) continue;
    bestTot = colTot[x];
    bestLine = H + x;
  }
  if (bestLine < 0) return -1;
  let best = -1;
  let bestConf = -1;
  if (bestLine < H) {
    const base = bestLine * W;
    for (let x = 0; x < W; x++) {
      const i = base + x;
      if (grid[i] !== UNKNOWN) continue;
      const p = cellP(ws, i);
      const conf = p >= 0.5 ? p - 0.5 : 0.5 - p;
      if (conf > bestConf) { bestConf = conf; best = i; }
    }
  } else {
    const x = bestLine - H;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      const p = cellP(ws, i);
      const conf = p >= 0.5 ? p - 0.5 : 0.5 - p;
      if (conf > bestConf) { bestConf = conf; best = i; }
    }
  }
  return best;
}

function visit(ws, sc, nodeCap) {
  ws.nodes++;
  if (ws.nodes > nodeCap) {
    ws.out = true;
    return null;
  }
  if (ws.work.n > ws.workLimit) {
    ws.out = true;
    return null;
  }
  let pr = propagateFull(ws, sc);
  if (pr === PROP_CONTRADICTION) return null;
  if (pr === PROP_WORKCAP) {
    ws.out = true;
    return null;
  }
  if (pr === PROP_SOLVED) return ws.grid;
  for (;;) {
    // Reset the probing-guided branch candidate for this pass (lever #1).
    ws.branchCell = -1;
    ws.branchScore = -1;
    // Lever #6 (plod & sprint): probing is expensive and on big-4 it forces
    // ~0 cells (probe contradiction rate ~1% << Wolter's 88% threshold), so
    // most nodes sprint straight to DFS branching; every SPRINT_PERIOD-th
    // node plods (full probing) to keep learning clauses. ws.nodes counts
    // visit() calls; the root is node 1.
    const doProbe = !F_SPRINT || ws.nodes % SPRINT_PERIOD === 1;
    // Choose probing scope for this pass: full probing while the grid is
    // small enough for it to be affordable, top-10 skewed cells otherwise.
    const full = doProbe && ws.unknown <= FULL_PROBE_MAX;
    let passChanged = false;
    if (full) {
      for (let i = 0; i < ws.grid.length; i++) {
        if (ws.grid[i] !== UNKNOWN) continue;
        const r = probeCell(ws, sc, i, cellP(ws, i));
        if (r === 2) return ws.grid;
        if (r === 3) {
          ws.out = true;
          return null;
        }
        if (r === -1) return null;
        if (r === 1) passChanged = true;
        if (ws.work.n > ws.workLimit) {
          ws.out = true;
          return null;
        }
      }
    } else if (doProbe) {
      const nCand = selectCandidates(ws);
      if (nCand === 0) return null;
      const top = nCand < PROBE_TOP ? nCand : PROBE_TOP;
      // Lever #7: group the top-10 candidates by row (rows with the most
      // candidates first) so consecutive trials share a line and reinforce
      // each other (Huang et al. 2019: probing order matters up to 2x).
      // candI/candP/candC are reordered together.
      if (F_PROBE_GROUP) {
        const rowCount = new Map();
        for (let ci = 0; ci < top; ci++) {
          const r = (ws.candI[ci] / ws.W) | 0;
          rowCount.set(r, (rowCount.get(r) ?? 0) + 1);
        }
        for (let a = 1; a < top; a++) {
          const ci_ = ws.candI[a], cp = ws.candP[a], cc = ws.candC[a];
          const ra = (ci_ / ws.W) | 0;
          let b = a - 1;
          while (b >= 0) {
            const rb = (ws.candI[b] / ws.W) | 0;
            const cb = ws.candC[b];
            if ((rowCount.get(rb) ?? 0) > (rowCount.get(ra) ?? 0)) break;
            if ((rowCount.get(rb) ?? 0) === (rowCount.get(ra) ?? 0) && cb >= cc) break;
            ws.candI[b + 1] = ws.candI[b];
            ws.candP[b + 1] = ws.candP[b];
            ws.candC[b + 1] = ws.candC[b];
            b--;
          }
          ws.candI[b + 1] = ci_;
          ws.candP[b + 1] = cp;
          ws.candC[b + 1] = cc;
        }
      }
      for (let ci = 0; ci < top; ci++) {
        const cell = ws.candI[ci];
        if (ws.grid[cell] !== UNKNOWN) continue; // set by an earlier probe this pass
        const r = probeCell(ws, sc, cell, ws.candP[ci]);
        if (r === 2) return ws.grid;
        if (r === 3) {
          ws.out = true;
          return null;
        }
        if (r === -1) return null;
        if (r === 1) passChanged = true;
        if (ws.work.n > ws.workLimit) {
          ws.out = true;
          return null;
        }
      }
    }
    if (passChanged) {
      pr = propagateFull(ws, sc);
      if (pr === PROP_CONTRADICTION) return null;
      if (pr === PROP_WORKCAP) {
        ws.out = true;
        return null;
      }
      if (pr === PROP_SOLVED) return ws.grid;
      continue; // another probing pass with fresh candidates
    }
    // No probe in the pass forced anything: branch. Lever #2 (line-guided)
    // picks the most constrained line (min arrangement count among lines
    // with unknown cells) and the most skewed cell in it; otherwise fall
    // back to the most skewed cell, majority value first.
    const nCand = selectCandidates(ws);
    let best = -1;
    let bp = 0.5;
    if (F_LINE_GUIDED) {
      best = selectLineGuided(ws);
      if (best >= 0) bp = cellP(ws, best);
    }
    if (best < 0 && nCand > 0) {
      best = ws.candI[0];
      bp = ws.candP[0];
    } else if (best < 0) {
      for (let i = 0; i < ws.grid.length; i++) {
        if (ws.grid[i] === UNKNOWN) {
          best = i;
          break;
        }
      }
      if (best < 0) return null; // no unknown cells left
    }
    const order = bp >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (let oi = 0; oi < 2; oi++) {
      const mark = ws.tLen;
      setCell(ws, best, order[oi], REASON_DECISION);
      ws.depth++;
      const sol = visit(ws, sc, nodeCap);
      ws.depth--;
      if (sol) return sol;
      // Always undo before checking `out`: if the budget was exhausted deep
      // in the tree, the unwinding must restore the grid to the pre-branch
      // state. Returning early here would leave branch decisions (unproven
      // assumptions) in the grid, making the partial grid contradictory and
      // any later resume from it unsound.
      undoTo(ws, mark);
      if (ws.out) return null;
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Per-puzzle solve + output
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const first = (lines[0] || '0 0').trim().split(/\s+/).map(Number);
  const W = first[0] | 0;
  const H = first[1] | 0;
  const rows = [];
  const cols = [];
  const clueOf = (s) => {
    const t = (s || '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  for (let y = 0; y < H; y++) rows.push(clueOf(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clueOf(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function verifyGrid(grid, puzzle) {
  const { W, H, rows, cols } = puzzle;
  const runs = (cells, L) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) cells.push(grid[y * W + x]);
    if (!same(runs(cells, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) cells.push(grid[y * W + x]);
    if (!same(runs(cells, H), cols[x])) return false;
  }
  return true;
}

function gridToText(grid, puzzle) {
  const { W, H } = puzzle;
  const out = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

// Solve one puzzle. startGrid/startReason (optional) resume from a partial
// grid produced by an earlier pass. Returns { solved, grid, reason, nodes }.
// work is the shared global counter; workLimit is the absolute cap for this call.
function solvePuzzle(puzzle, sc, work, nodeCap, workLimit, startGrid, startReason, startClauses) {
  const ws = makeWorkspace(puzzle, work, startClauses);
  ws.workLimit = workLimit;
  const workStart = work.n;
  const { W, H } = puzzle;
  if (startGrid) {
    ws.grid.set(startGrid);
    if (startReason) ws.reason.set(startReason);
    else {
      for (let i = 0; i < ws.N; i++) {
        if (ws.grid[i] !== UNKNOWN) ws.reason[i] = REASON_CARRIED;
      }
    }
    let unk = 0;
    for (let i = 0; i < ws.N; i++) if (ws.grid[i] === UNKNOWN) unk++;
    ws.unknown = unk;
  }
  // Rebuild the clause watch structures now that the resumed grid is in place.
  if (startClauses && startClauses.length > 0) carryClauses(ws, startClauses);
  for (let y = 0; y < H; y++) markDirty(ws, y);
  for (let x = 0; x < W; x++) markDirty(ws, H + x);
  const sol = visit(ws, sc, nodeCap);
  const solved = !!sol && ws.unknown === 0 && verifyGrid(ws.grid, puzzle);
  return {
    solved, grid: ws.grid, reason: ws.reason, nodes: ws.nodes,
    workUsed: work.n - workStart, probeTrials: ws.probeTrials,
    clauses: ws.clauses, clausesLearned: ws.clausesLearned,
    conflicts: ws.conflicts, probeContra: ws.probeContra,
    learnSkipLen: ws.learnSkipLen, learnSkipDup: ws.learnSkipDup,
    learnSkipEmpty: ws.learnSkipEmpty, learnSkipCap: ws.learnSkipCap,
    clauseLenHist: Array.from(ws.clauseLenHist),
    clauseUnitFire: Array.from(ws.clauseUnitFire),
    probeCells: ws.probeCells,
  };
}

// Quick triage: propagate from a blank grid, return the partial grid and the
// number of unknowns left. Cheap (a few hundred line solves).
function triage(puzzle, sc, work) {
  const ws = makeWorkspace(puzzle, work);
  ws.workLimit = work.n + 100000;
  const { W, H } = puzzle;
  for (let y = 0; y < H; y++) markDirty(ws, y);
  for (let x = 0; x < W; x++) markDirty(ws, H + x);
  propagate(ws, sc);
  return { grid: ws.grid, reason: ws.reason, unknown: ws.unknown };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = [];
  let lmax = 0;
  let kmax = 0;
  for (const id of ids) {
    let puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = { W: 0, H: 0, rows: [], cols: [] };
    }
    puzzles.push({ id, puzzle });
    if (puzzle.W > lmax) lmax = puzzle.W;
    if (puzzle.H > lmax) lmax = puzzle.H;
    for (const c of puzzle.rows) if (c.length > kmax) kmax = c.length;
    for (const c of puzzle.cols) if (c.length > kmax) kmax = c.length;
  }
  if (lmax < 1) lmax = 1;
  if (kmax < 1) kmax = 1;
  const sc = makeLineScratch(lmax, kmax);
  const work = { n: 0 };
  const results = new Map(); // id -> { solved, grid, reason, nodes, unknown }

  // Triage every puzzle, then work smallest first.
  const order = [];
  for (const { id, puzzle } of puzzles) {
    if (puzzle.W <= 0 || puzzle.H <= 0) {
      results.set(id, { solved: false, grid: new Int8Array(0), reason: null, nodes: 0, unknown: 0 });
      continue;
    }
    const t = triage(puzzle, sc, work);
    results.set(id, {
      solved: false, grid: t.grid, reason: t.reason, nodes: 0, unknown: t.unknown,
      workUsed: 0, probeTrials: 0, clauses: [], clausesLearned: 0,
    });
    order.push({ id, puzzle, cells: puzzle.W * puzzle.H, unknown: t.unknown });
  }
  order.sort((a, b) => a.cells - b.cells || a.unknown - b.unknown);

  // Pass 1: solve in order, per-puzzle caps.
  for (const { id, puzzle } of order) {
    if (work.n >= GLOBAL_WORK_CAP) break;
    const tier = tierOf(puzzle.W, puzzle.H);
    const cur = results.get(id);
    const r = solvePuzzle(
      puzzle, sc, work, NODE_CAP1[tier], Math.min(GLOBAL_WORK_CAP, work.n + WORK_CAP1[tier]),
      cur.grid, cur.reason, cur.clauses
    );
    results.set(id, {
      solved: r.solved, grid: r.grid, reason: r.reason, nodes: r.nodes,
      unknown: r.solved ? 0 : countUnknown(r.grid),
      workUsed: r.workUsed, probeTrials: r.probeTrials,
      clauses: r.clauses, clausesLearned: r.clausesLearned,
    });
  }

  // Pass 2: revisit unsolved puzzles, most progress first, with larger caps.
  // Each revisit resumes from the partial grid, so a larger node cap explores
  // strictly further than the first pass did.
  let guard = 0;
  for (;;) {
    if (work.n >= GLOBAL_WORK_CAP) break;
    if (++guard > 4) break;
    const unsolved = order
      .filter(({ id }) => !results.get(id).solved)
      .sort((a, b) => results.get(a.id).unknown - results.get(b.id).unknown
        || b.cells - a.cells);
    if (unsolved.length === 0) break;
    let progressed = false;
    for (const { id, puzzle } of unsolved) {
      if (work.n >= GLOBAL_WORK_CAP) break;
      const tier = tierOf(puzzle.W, puzzle.H);
      const cur = results.get(id);
      const slice = Math.min(WORK_SLICE2, GLOBAL_WORK_CAP - work.n);
      if (slice <= 0) break;
      const r = solvePuzzle(
        puzzle, sc, work, NODE_CAP2[tier], work.n + slice, cur.grid, cur.reason, cur.clauses
      );
      results.set(id, {
        solved: r.solved, grid: r.grid, reason: r.reason, nodes: r.nodes,
        unknown: r.solved ? 0 : countUnknown(r.grid),
        workUsed: r.workUsed, probeTrials: r.probeTrials,
        clauses: r.clauses, clausesLearned: r.clausesLearned,
      });
      if (r.solved) progressed = true;
    }
    if (!progressed && guard >= 2) break;
  }

  // Write every answer (solved grids verified; partial grids as '.' unknowns).
  const summary = [];
  for (const { id, puzzle } of puzzles) {
    const r = results.get(id);
    let text;
    if (puzzle.W <= 0 || puzzle.H <= 0) {
      text = '';
    } else if (r.solved) {
      text = gridToText(r.grid, puzzle);
    } else {
      text = gridToText(r.grid, puzzle);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), text);
    summary.push(`${id} ${r.solved ? 'solved' : 'partial'} nodes=${r.nodes} work=${r.workUsed} probes=${r.probeTrials} unknown=${r.unknown} clauses=${r.clausesLearned}`);
  }
  console.log(`nonogram v1: work=${work.n} line-solves`);
  for (const s of summary) console.log('  ' + s);
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Exported for unit/integration testing (the entry point is main() below;
// importing this module does not run the solver).
export { parsePuzzle, triage, solvePuzzle, verifyGrid, makeWorkspace, countUnknown };

const isMain = process.argv[1] !== undefined
  && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();
