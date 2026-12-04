'use strict';
/* Nonogram solver: exact DP line solving + propagation fixpoint +
   failed-literal / consensus probing over every unknown cell + DFS.
   Work is budgeted in solver steps (never wall clock), so output is
   byte-identical across runs. Plain JS, Node 22, no dependencies. */
const fs = require('node:fs');
const path = require('node:path');

function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const wh = lines[0].trim().split(/\s+/).map(Number);
  const W = wh[0];
  const H = wh[1];
  const rows = [];
  const cols = [];
  let idx = 1;
  for (let r = 0; r < H; r++) {
    const p = lines[idx++].trim().split(/\s+/).filter(Boolean).map(Number);
    rows.push(p.length === 1 && p[0] === 0 ? [] : p);
  }
  for (let c = 0; c < W; c++) {
    const p = lines[idx++].trim().split(/\s+/).filter(Boolean).map(Number);
    cols.push(p.length === 1 && p[0] === 0 ? [] : p);
  }
  return { W, H, rows, cols };
}

/* Reused scratch buffers for the line DP (solveLine is never re-entrant). */
let scratchP = null;
let scratchS = null;
let scratchEmp = null;
let scratchDiff = null;
let scratchSize = 0;
let scratchN = 0;
function ensureScratch(k, n) {
  const need = (k + 1) * (n + 1);
  if (need > scratchSize) {
    scratchSize = need;
    scratchP = new Uint8Array(need);
    scratchS = new Uint8Array(need);
  }
  if (n + 1 > scratchN) {
    scratchN = n + 1;
    scratchEmp = new Int32Array(scratchN);
    scratchDiff = new Int32Array(scratchN);
  }
}

/* Exact line solver.
   clue: block lengths. known: Int8Array length n, -1 unknown / 0 empty / 1 filled.
   Returns Int8Array forced (-1 unknown, 0, 1) or null on contradiction.
   work: {n} step counter, incremented by DP size. */
function solveLine(clue, known, n, work) {
  const k = clue.length;
  const stride = n + 1;
  work.n += (k + 1) * stride * 2 + k * n * 2 + n;
  ensureScratch(k, n);
  const P = scratchP;
  const S = scratchS;
  const empPref = scratchEmp;
  const diff = scratchDiff;
  empPref[0] = 0;
  for (let i = 0; i < n; i++) empPref[i + 1] = empPref[i] + (known[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => empPref[b] - empPref[a] === 0;
  // P[i][s]: first i blocks fit inside cells [0, s).
  P[0] = 1;
  for (let s = 1; s <= n; s++) P[s] = (known[s - 1] !== 1 && P[s - 1]) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const base = i * stride;
    const prev = (i - 1) * stride;
    P[base] = 0;
    for (let s = 1; s <= n; s++) {
      let v = 0;
      if (known[s - 1] !== 1 && P[base + s - 1]) v = 1;
      else if (s >= b && noEmpty(s - b, s) && (s - b === 0 || known[s - b - 1] !== 1) &&
        P[prev + (s - b === 0 ? 0 : s - b - 1)]) v = 1;
      P[base + s] = v;
    }
  }
  // S[i][s]: blocks i..k-1 fit inside cells [s, n).
  const kbase = k * stride;
  S[kbase + n] = 1;
  for (let s = n - 1; s >= 0; s--) S[kbase + s] = (known[s] !== 1 && S[kbase + s + 1]) ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * stride;
    const next = (i + 1) * stride;
    S[base + n] = 0;
    for (let s = n - 1; s >= 0; s--) {
      let v = 0;
      if (known[s] !== 1 && S[base + s + 1]) v = 1;
      else if (s + b <= n && noEmpty(s, s + b) && (s + b >= n || known[s + b] !== 1) &&
        S[next + (s + b >= n ? n : s + b + 1)]) v = 1;
      S[base + s] = v;
    }
  }
  if (!P[k * stride + n]) return null;
  // Cells that can be filled: sweep valid placements of each block.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const pbase = i * stride;
    const sbase = (i + 1) * stride;
    for (let s = 0; s + b <= n; s++) {
      if (!noEmpty(s, s + b)) continue;
      const preOk = s === 0 ? i === 0 : (known[s - 1] !== 1 && P[pbase + s - 1]);
      if (!preOk) continue;
      const e = s + b - 1;
      const sufOk = e + 1 >= n ? i + 1 === k : (known[e + 1] !== 1 && S[sbase + e + 2]);
      if (!sufOk) continue;
      diff[s]++;
      diff[s + b]--;
    }
  }
  const forced = new Int8Array(n).fill(-1);
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    const pf = run > 0;
    let pe = false;
    for (let i = 0; i <= k; i++) {
      if (P[i * stride + c] && S[i * stride + c + 1]) { pe = true; break; }
    }
    if (known[c] === -1) {
      if (pf && !pe) forced[c] = 1;
      else if (pe && !pf) forced[c] = 0;
      else if (!pf && !pe) return null;
    } else if (known[c] === 1 && !pf) return null;
    else if (known[c] === 0 && !pe) return null;
  }
  return forced;
}

/* Propagate rows+cols to a fixpoint.
   seeds: null (all lines dirty) or array of cell indices whose row/col start dirty.
   Returns true (consistent), false (contradiction), or 'over' (work cap hit). */
function propagate(grid, W, H, rows, cols, work, cap, seeds) {
  const total = H + W;
  const queue = [];
  const inQ = new Uint8Array(total);
  const enqueue = (id) => { if (!inQ[id]) { inQ[id] = 1; queue.push(id); } };
  if (seeds === null || seeds === undefined) {
    for (let r = 0; r < H; r++) enqueue(r);
    for (let c = 0; c < W; c++) enqueue(H + c);
  } else {
    for (const cell of seeds) {
      enqueue(Math.floor(cell / W));
      enqueue(H + (cell % W));
    }
  }
  const lineBuf = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    if (work.n > cap) return 'over';
    const id = queue[head++];
    inQ[id] = 0;
    let clue;
    let n;
    let isRow;
    let idx;
    if (id < H) { clue = rows[id]; n = W; isRow = true; idx = id; }
    else { clue = cols[id - H]; n = H; isRow = false; idx = id - H; }
    for (let i = 0; i < n; i++) lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    const forced = solveLine(clue, lineBuf, n, work);
    if (forced === null) return false;
    for (let i = 0; i < n; i++) {
      if (forced[i] !== -1 && lineBuf[i] === -1) {
        if (isRow) {
          grid[idx * W + i] = forced[i];
          enqueue(H + i);
        } else {
          grid[i * W + idx] = forced[i];
          enqueue(i);
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let t = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) t++;
  return t;
}

/* One probing round over every unknown cell (most-constrained first):
   try both values; force a value when one side contradicts, adopt cells
   both sides agree on (consensus). Returns the number of cells adopted,
   0 if nothing to do / nothing adopted, -1 on the impossible
   both-sides-contradict. */
function probeRound(grid, W, H, rows, cols, work, cap) {
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === -1) { rowUnk[r]++; colUnk[c]++; }
    }
  }
  const cells = [];
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === -1) cells.push([rowUnk[r] + colUnk[c], r, c]);
    }
  }
  if (cells.length === 0) return 0;
  cells.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const TRIAL_CAP = 600000;
  let adopted = 0;
  for (let i = 0; i < cells.length; i++) {
    if (work.n >= cap) return adopted;
    const r = cells[i][1];
    const c = cells[i][2];
    const idx = r * W + c;
    if (grid[idx] !== -1) continue;
    const g1 = grid.slice();
    g1[idx] = 1;
    const r1 = propagate(g1, W, H, rows, cols, work, work.n + TRIAL_CAP, [idx]);
    const g0 = grid.slice();
    g0[idx] = 0;
    const r0 = propagate(g0, W, H, rows, cols, work, work.n + TRIAL_CAP, [idx]);
    if (r1 === false && r0 === false) return -1; // cannot happen; bail safely
    if (r1 === false) {
      grid[idx] = 0;
      propagate(grid, W, H, rows, cols, work, cap, [idx]);
      adopted++;
      continue;
    }
    if (r0 === false) {
      grid[idx] = 1;
      propagate(grid, W, H, rows, cols, work, cap, [idx]);
      adopted++;
      continue;
    }
    if (r1 === 'over' || r0 === 'over') continue; // inconclusive trial
    const fresh = [];
    for (let j = 0; j < grid.length; j++) {
      if (grid[j] === -1 && g1[j] !== -1 && g1[j] === g0[j]) {
        grid[j] = g1[j];
        fresh.push(j);
      }
    }
    if (fresh.length > 0) {
      adopted += fresh.length;
      propagate(grid, W, H, rows, cols, work, cap, fresh);
    }
  }
  return adopted;
}

/* Deterministic DFS. grid is already propagated on entry.
   Returns {solved} | {partial} | null (exhausted, no solution under budget). */
function dfs(grid, W, H, rows, cols, work, cap) {
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === -1) { rowUnk[r]++; colUnk[c]++; }
    }
  }
  let bestCell = -1;
  let bestScore = Infinity;
  for (let r = 0; r < H; r++) {
    if (rowUnk[r] === 0) continue;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === -1) {
        const s = rowUnk[r] + colUnk[c];
        if (s < bestScore) { bestScore = s; bestCell = r * W + c; }
      }
    }
  }
  if (bestCell === -1) return { solved: grid };
  for (const v of [1, 0]) {
    if (work.n >= cap) return { partial: grid };
    const g = grid.slice();
    g[bestCell] = v;
    const pr = propagate(g, W, H, rows, cols, work, cap, [bestCell]);
    if (pr === false) continue;
    if (pr === 'over') return { partial: g };
    const res = dfs(g, W, H, rows, cols, work, cap);
    if (res !== null) return res;
  }
  return null;
}

function solvePuzzle(W, H, rows, cols) {
  const area = W * H;
  const cap = Math.max(2000000, area * 100000);
  const work = { n: 0 };
  const grid = new Int8Array(area).fill(-1);
  const pr = propagate(grid, W, H, rows, cols, work, cap, null);
  if (pr === true) {
    let rounds = 0;
    while (rounds < 40 && work.n < cap) {
      const adopted = probeRound(grid, W, H, rows, cols, work, cap);
      if (adopted <= 0) break;
      rounds++;
      // A round that adopts almost nothing on a still-large puzzle is
      // stalling: probing cannot bootstrap it, so stop burning rounds.
      if (adopted < 8 && countUnknown(grid) > 500) break;
      const pr2 = propagate(grid, W, H, rows, cols, work, cap, null);
      if (pr2 !== true) break;
    }
  }
  if (countUnknown(grid) > 0) {
    // DFS is blind on the big puzzles, so size its sub-budget by how
    // close the puzzle is to solved: generous when few cells are left
    // (it can finish then), tiny when thousands remain (it cannot).
    const left = countUnknown(grid);
    const perCell = left < 100 ? 40000 : left < 300 ? 20000 : 5000;
    const dfsCap = Math.min(cap, work.n + area * perCell);
    const res = dfs(grid, W, H, rows, cols, work, dfsCap);
    if (res && res.solved) return res.solved;
    if (res && res.partial) return res.partial;
  }
  return grid;
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = fs.readdirSync(inputDir).filter((d) => /^i\d+$/.test(d)).sort();
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, 'puzzle.txt'), 'utf8');
    const { W, H, rows, cols } = parsePuzzle(text);
    const grid = solvePuzzle(W, H, rows, cols);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    let out = '';
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) out += grid[r * W + c] === 1 ? '#' : '.';
      out += '\n';
    }
    fs.writeFileSync(path.join(outDir, 'solution.txt'), out);
  }
}

main();
