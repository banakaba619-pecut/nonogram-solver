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
const PROBE_TOP = 10;
const FULL_PROBE_MAX = 2500; // probe every unknown cell while unknowns <= this
// (full probing is far more effective than top-10 on the 40-50 tier and
// affordable there; on the 60-70 tier it is unaffordable, so use top-10).
const CAP_GUARD = 1099511627776; // 2^40: above this, float64 counts may lose integer
// precision, so forced-FILLED is skipped (forced-EMPTY stays exact).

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

function makeWorkspace(puzzle, work) {
  const { W, H } = puzzle;
  const N = W * H;
  return {
    puzzle,
    W,
    H,
    N,
    grid: new Int8Array(N),
    reason: new Int32Array(N).fill(REASON_UNSET),
    // Undo trail (parallel arrays; at most N entries alive at once, since a
    // cell is set at most once along any search path before it is undone).
    tCell: new Int32Array(N),
    tPrev: new Int8Array(N),
    tReason: new Int32Array(N),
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
    },
  };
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
function setCell(ws, i, v, reason) {
  ws.tCell[ws.tLen] = i;
  ws.tPrev[ws.tLen] = ws.grid[i];
  ws.tReason[ws.tLen] = ws.reason[i];
  ws.tLen++;
  ws.grid[i] = v;
  ws.reason[i] = reason;
  ws.unknown--;
  markCellDirty(ws, i);
}

function undoTo(ws, mark) {
  while (ws.tLen > mark) {
    ws.tLen--;
    const i = ws.tCell[ws.tLen];
    ws.grid[i] = ws.tPrev[ws.tLen];
    ws.reason[i] = ws.tReason[ws.tLen];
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
  while (ws.qHead < ws.q.length) {
    const id = ws.q[ws.qHead++];
    ws.inQ[id] = 0;
    if (id < H) {
      const y = id;
      const clue = rows[y];
      const base = y * W;
      let hasUnknown = false;
      for (let x = 0; x < W; x++) {
        sc.line[x] = grid[base + x];
        if (grid[base + x] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      ws.work.n++;
      if (ws.work.n > ws.workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, W, clue, clue.length, sc);
      if (total === 0) return PROP_CONTRADICTION;
      for (let x = 0; x < W; x++) ws.rowCnt[base + x] = sc.cnt[x];
      ws.rowTot[y] = total;
      for (let x = 0; x < W; x++) {
        const f = sc.frc[x];
        if (f !== 0 && grid[base + x] === UNKNOWN) setCell(ws, base + x, f, y);
      }
    } else {
      const x = id - H;
      const clue = cols[x];
      let hasUnknown = false;
      for (let y = 0; y < H; y++) {
        sc.line[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      ws.work.n++;
      if (ws.work.n > ws.workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, H, clue, clue.length, sc);
      if (total === 0) return PROP_CONTRADICTION;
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
      let hasUnknown = false;
      for (let x = 0; x < W; x++) {
        sc.line[x] = grid[base + x];
        if (grid[base + x] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      work.n++;
      if (work.n > workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, W, clue, clue.length, sc);
      if (total === 0) return PROP_CONTRADICTION;
      for (let x = 0; x < W; x++) {
        const f = sc.frc[x];
        if (f !== 0 && grid[base + x] === UNKNOWN) {
          grid[base + x] = f;
          t.unknown--;
          markDirtyT(t, H + x); // crossing column
        }
      }
    } else {
      const x = id - H;
      const clue = cols[x];
      let hasUnknown = false;
      for (let y = 0; y < H; y++) {
        sc.line[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      work.n++;
      if (work.n > workLimit) return PROP_WORKCAP;
      const total = lineDP(sc.line, H, clue, clue.length, sc);
      if (total === 0) return PROP_CONTRADICTION;
      for (let y = 0; y < H; y++) {
        const f = sc.frc[y];
        if (f !== 0 && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = f;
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
function probeTrial(ws, sc, cell, value, outGrid) {
  ws.probeTrials++;
  const t = ws.trial;
  outGrid.set(ws.grid);
  outGrid[cell] = value;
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
function probeCell(ws, sc, cell, p) {
  const minority = p >= 0.5 ? EMPTY : FILLED;
  const majority = p >= 0.5 ? FILLED : EMPTY;
  const r1 = probeTrial(ws, sc, cell, minority, ws.trial.gridA);
  if (r1 === PROP_SOLVED) {
    ws.grid.set(ws.trial.gridA);
    ws.unknown = 0;
    return 2;
  }
  if (r1 === PROP_WORKCAP) return 3;
  if (r1 === PROP_CONTRADICTION) {
    const r1b = probeTrial(ws, sc, cell, majority, ws.trial.gridB);
    if (r1b === PROP_SOLVED) {
      ws.grid.set(ws.trial.gridB);
      ws.unknown = 0;
      return 2;
    }
    if (r1b === PROP_WORKCAP) return 3;
    if (r1b === PROP_CONTRADICTION) return -1; // both contradict
    adoptTrialGrid(ws, ws.trial.gridB);
    return 1;
  }
  const r2 = probeTrial(ws, sc, cell, majority, ws.trial.gridB);
  if (r2 === PROP_SOLVED) {
    ws.grid.set(ws.trial.gridB);
    ws.unknown = 0;
    return 2;
  }
  if (r2 === PROP_WORKCAP) return 3;
  if (r2 === PROP_CONTRADICTION) {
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
  let pr = propagate(ws, sc);
  if (pr === PROP_CONTRADICTION) return null;
  if (pr === PROP_WORKCAP) {
    ws.out = true;
    return null;
  }
  if (pr === PROP_SOLVED) return ws.grid;
  for (;;) {
    // Choose probing scope for this pass: full probing while the grid is
    // small enough for it to be affordable, top-10 skewed cells otherwise.
    const full = ws.unknown <= FULL_PROBE_MAX;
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
    } else {
      const nCand = selectCandidates(ws);
      if (nCand === 0) return null;
      const top = nCand < PROBE_TOP ? nCand : PROBE_TOP;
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
      pr = propagate(ws, sc);
      if (pr === PROP_CONTRADICTION) return null;
      if (pr === PROP_WORKCAP) {
        ws.out = true;
        return null;
      }
      if (pr === PROP_SOLVED) return ws.grid;
      continue; // another probing pass with fresh candidates
    }
    // No probe in the pass forced anything: branch on the most skewed cell,
    // majority value first.
    const nCand = selectCandidates(ws);
    let best = -1;
    let bp = 0.5;
    if (nCand > 0) {
      best = ws.candI[0];
      bp = ws.candP[0];
    } else {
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
      const sol = visit(ws, sc, nodeCap);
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
function solvePuzzle(puzzle, sc, work, nodeCap, workLimit, startGrid, startReason) {
  const ws = makeWorkspace(puzzle, work);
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
  for (let y = 0; y < H; y++) markDirty(ws, y);
  for (let x = 0; x < W; x++) markDirty(ws, H + x);
  const sol = visit(ws, sc, nodeCap);
  const solved = !!sol && ws.unknown === 0 && verifyGrid(ws.grid, puzzle);
  return {
    solved, grid: ws.grid, reason: ws.reason, nodes: ws.nodes,
    workUsed: work.n - workStart, probeTrials: ws.probeTrials,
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
      workUsed: 0, probeTrials: 0,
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
      cur.grid, cur.reason
    );
    results.set(id, {
      solved: r.solved, grid: r.grid, reason: r.reason, nodes: r.nodes,
      unknown: r.solved ? 0 : countUnknown(r.grid),
      workUsed: r.workUsed, probeTrials: r.probeTrials,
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
        puzzle, sc, work, NODE_CAP2[tier], work.n + slice, cur.grid, cur.reason
      );
      results.set(id, {
        solved: r.solved, grid: r.grid, reason: r.reason, nodes: r.nodes,
        unknown: r.solved ? 0 : countUnknown(r.grid),
        workUsed: r.workUsed, probeTrials: r.probeTrials,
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
    summary.push(`${id} ${r.solved ? 'solved' : 'partial'} nodes=${r.nodes} work=${r.workUsed} probes=${r.probeTrials} unknown=${r.unknown}`);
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
