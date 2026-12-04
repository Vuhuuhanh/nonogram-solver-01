// Nonogram solver.
// Plain JavaScript in a .ts file (erasable TypeScript only). Node built-ins only.
// Reads  <input>/<id>/puzzle.txt  for every instance directory and writes
//        <output>/<id>/solution.txt  (one line per row of '#' / '.').
// Input/output dirs: $MAKEFUN_INPUT_DIR / $INPUT_DIR (default /input),
//                     $MAKEFUN_OUTPUT_DIR / $OUTPUT_DIR (default /output).
//
// puzzle.txt format: first line "W H", then H lines of row clues
// (space-separated run lengths), then W lines of column clues.
// A clue line of "0" or empty means no filled cells in that line.
//
// Algorithm: exact DP line solving (forward/backward tables give, for every
// cell, whether it can be filled / empty in some placement consistent with
// the known cells; cells forced in all placements are fixed), iterated to a
// fixpoint over rows and columns with a worklist; then probing (singleton
// consistency: try each undecided cell both ways, fix it when one value
// contradicts) repeated to a fixpoint, which is what cracks the loose
// puzzles where line solving alone fixes almost nothing; then DFS when
// still stuck: branch on the most constrained undecided line's placements
// (enumerated only when few), else on a single cell. Any clue-satisfying
// grid counts, so the first complete grid found is returned.
//
// Determinism: search is budgeted by WORK (line solves, placement counts,
// DFS nodes), never by wall clock. No Date/clock is read anywhere, no
// randomness, fixed iteration orders. Two runs on the same input therefore
// produce byte-identical outputs.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? process.env.INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? process.env.OUTPUT_DIR ?? '/output';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

// Work budgets per puzzle (deterministic; see header). A line solve is 1
// unit, a placement count is 50 units, a DFS node is 1 unit. These caps only
// bound pathological cases; ordinary puzzles use a tiny fraction.
const WORK_LIMIT = 150000;
const NODE_LIMIT = 50000;
const COUNT_CAP = 100000; // saturating cap when counting placements
// Placements tried per branching line. Enumerating only the first few is
// cheap even when a line has hundreds of thousands of placements, and the
// first (leftmost) placement is usually the right one once probing runs
// after each branch.
const PLACEMENT_TRY_LIMIT = 20;

export function parsePuzzle(text) {
  const raw = text.split('\n');
  while (raw.length > 0 && raw[raw.length - 1].trim() === '') raw.pop();
  const dims = raw[0].trim().split(/\s+/).map(Number);
  const width = dims[0];
  const height = dims[1];
  const clues = [];
  for (let i = 1; i < raw.length; i++) {
    const t = raw[i].trim();
    if (t === '' || t === '0') clues.push([]);
    else clues.push(t.split(/\s+/).map(Number));
  }
  while (clues.length < height + width) clues.push([]);
  return {
    width,
    height,
    rowClues: clues.slice(0, height),
    colClues: clues.slice(height, height + width),
  };
}

export function makeScratch(maxN, maxK) {
  return {
    A: new Int8Array((maxN + 1) * (maxK + 1)),
    B: new Int8Array((maxN + 1) * (maxK + 1)),
    memo: new Int32Array((maxK + 1) * (maxN + 1)),
    preE: new Int32Array(maxN + 1),
    preF: new Int32Array(maxN + 1),
    fillable: new Uint8Array(maxN),
    emptyable: new Uint8Array(maxN),
    line: new Int8Array(maxN),
    before: new Int8Array(maxN),
  };
}

export function computePrefix(cells, n, S) {
  S.preE[0] = 0;
  S.preF[0] = 0;
  for (let i = 0; i < n; i++) {
    S.preE[i + 1] = S.preE[i] + (cells[i] === EMPTY ? 1 : 0);
    S.preF[i + 1] = S.preF[i] + (cells[i] === FILLED ? 1 : 0);
  }
}

// Exact line solver. `cells` (length n, values UNKNOWN/FILLED/EMPTY) is
// mutated in place with every cell forced by this line alone.
// Returns -1 (contradiction), 0 (no change), 1 (changed).
// A[i][j]: first j runs placeable in prefix [0, i).
// B[i][j]: runs j..k-1 placeable in suffix [i, n).
export function solveLine(cells, n, clues, S) {
  const k = clues.length;
  const W = k + 1;
  const { A, B, preE, preF, fillable, emptyable } = S;
  computePrefix(cells, n, S);
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;

  A[0] = 1;
  for (let j = 1; j <= k; j++) A[j] = 0;
  for (let i = 1; i <= n; i++) {
    A[i * W + 0] = cells[i - 1] !== FILLED && A[(i - 1) * W + 0] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (cells[i - 1] !== FILLED && A[(i - 1) * W + j]) {
        ok = 1;
      } else {
        const r = clues[j - 1];
        const s = i - r;
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) {
            if (j === 1) ok = 1;
          } else if (cells[s - 1] !== FILLED && A[(s - 1) * W + j - 1]) {
            ok = 1;
          }
        }
      }
      A[i * W + j] = ok;
    }
  }
  if (!A[n * W + k]) return -1;

  B[n * W + k] = 1;
  for (let j = 0; j < k; j++) B[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    B[i * W + k] = cells[i] !== FILLED && B[(i + 1) * W + k] ? 1 : 0;
    for (let j = 0; j < k; j++) {
      let ok = 0;
      if (cells[i] !== FILLED && B[(i + 1) * W + j]) {
        ok = 1;
      } else {
        const r = clues[j];
        const e = i + r;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) {
            if (j === k - 1) ok = 1;
          } else if (cells[e] !== FILLED && B[(e + 1) * W + j + 1]) {
            ok = 1;
          }
        }
      }
      B[i * W + j] = ok;
    }
  }

  // fillable[p]: some consistent placement covers p with run j starting at s.
  fillable.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const r = clues[j];
    for (let s = 0; s + r <= n; s++) {
      if (!noEmpty(s, s + r)) continue;
      if (s === 0) {
        if (j !== 0) continue;
      } else if (cells[s - 1] === FILLED || !A[(s - 1) * W + j]) {
        continue;
      }
      const e = s + r;
      if (e === n) {
        if (j !== k - 1) continue;
      } else if (cells[e] === FILLED || !B[(e + 1) * W + j + 1]) {
        continue;
      }
      for (let p = s; p < e; p++) fillable[p] = 1;
    }
  }
  // emptyable[p]: some consistent placement leaves p empty.
  for (let p = 0; p < n; p++) {
    let ok = 0;
    for (let j = 0; j <= k; j++) {
      if (A[p * W + j] && B[(p + 1) * W + j]) {
        ok = 1;
        break;
      }
    }
    emptyable[p] = ok;
  }

  let changed = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] === UNKNOWN) {
      if (fillable[p] && !emptyable[p]) {
        cells[p] = FILLED;
        changed = 1;
      } else if (!fillable[p] && emptyable[p]) {
        cells[p] = EMPTY;
        changed = 1;
      } else if (!fillable[p] && !emptyable[p]) {
        return -1;
      }
    } else if (cells[p] === FILLED) {
      if (!fillable[p]) return -1;
    } else if (!emptyable[p]) {
      return -1;
    }
  }
  return changed;
}

// Count consistent placements of a line, capped at cap+1 (saturating).
// Requires computePrefix(cells, n, S) already run for this line, and S.memo
// reset for the (k+1)*(n+1) region. Pure function of (run index, position),
// so memoised; deterministic.
export function countPlacements(cells, n, clues, cap, S) {
  const k = clues.length;
  const stride = n + 1;
  const { memo, preE, preF } = S;
  const f = (j, pos) => {
    const idx = j * stride + pos;
    const m = memo[idx];
    if (m !== -1) return m;
    let total = 0;
    if (j === k) {
      total = preF[n] - preF[pos] === 0 ? 1 : 0;
    } else {
      const r = clues[j];
      for (let s = pos; s + r <= n; s++) {
        if (preE[s + r] - preE[s] !== 0) continue; // run cells must not be EMPTY
        if (preF[s] - preF[pos] !== 0) continue; // gap before run: no FILLED
        const e = s + r;
        if (e < n && cells[e] === FILLED) continue; // separator must not be FILLED
        total += f(j + 1, e + 1 > n ? n : e + 1);
        if (total > cap) {
          total = cap + 1;
          break;
        }
      }
    }
    memo[idx] = total;
    return total;
  };
  return f(0, 0);
}

// Enumerate consistent placements (as arrays of run start positions), at
// most `limit` of them. Same validity rules as countPlacements.
export function enumeratePlacements(cells, n, clues, limit, S, out) {
  const k = clues.length;
  const { preE, preF } = S;
  const starts = new Array(k);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      if (preF[n] - preF[pos] === 0) out.push(starts.slice());
      return;
    }
    const r = clues[j];
    for (let s = pos; s + r <= n; s++) {
      if (out.length >= limit) return;
      if (preE[s + r] - preE[s] !== 0) continue;
      if (preF[s] - preF[pos] !== 0) continue;
      const e = s + r;
      if (e < n && cells[e] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, e + 1 > n ? n : e + 1);
    }
  };
  rec(0, 0);
  return out;
}

// Propagate lines to a fixpoint using a worklist. `initial` is the set of
// line indices to start from (null = all lines, used at the root); after a
// branch only the lines crossing changed cells need re-solving, which makes
// each search node cheap. Returns -1 on contradiction, -2 if the work
// budget is exhausted, 0 otherwise.
export function propagate(grid, W, H, rowClues, colClues, S, state, initial = null) {
  const total = W + H;
  const inQ = new Uint8Array(total);
  const queue = [];
  if (initial === null) {
    for (let i = 0; i < total; i++) {
      queue.push(i);
      inQ[i] = 1;
    }
  } else {
    for (const i of initial) {
      if (!inQ[i]) {
        queue.push(i);
        inQ[i] = 1;
      }
    }
  }
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQ[li] = 0;
    const isRow = li < H;
    const idx = isRow ? li : li - H;
    const clues = isRow ? rowClues[idx] : colClues[idx];
    const n = isRow ? W : H;
    if (isRow) {
      for (let c = 0; c < W; c++) S.line[c] = grid[idx * W + c];
    } else {
      for (let r = 0; r < H; r++) S.line[r] = grid[r * W + idx];
    }
    S.before.set(S.line.subarray(0, n));
    state.work += 1;
    if (state.work > WORK_LIMIT) return -2;
    const res = solveLine(S.line, n, clues, S);
    if (res === -1) return -1;
    if (res === 1) {
      for (let p = 0; p < n; p++) {
        if (S.line[p] !== S.before[p]) {
          if (isRow) {
            grid[idx * W + p] = S.line[p];
            const cj = H + p;
            if (!inQ[cj]) {
              queue.push(cj);
              inQ[cj] = 1;
            }
          } else {
            grid[p * W + idx] = S.line[p];
            if (!inQ[p]) {
              queue.push(p);
              inQ[p] = 1;
            }
          }
        }
      }
    }
  }
  return 0;
}

export function applyPlacement(grid, W, H, isRow, idx, starts, clues) {
  const n = isRow ? W : H;
  for (let p = 0; p < n; p++) {
    const v = EMPTY;
    if (isRow) grid[idx * W + p] = v;
    else grid[p * W + idx] = v;
  }
  for (let j = 0; j < clues.length; j++) {
    const s = starts[j];
    const r = clues[j];
    for (let p = s; p < s + r; p++) {
      if (isRow) grid[idx * W + p] = FILLED;
      else grid[p * W + idx] = FILLED;
    }
  }
}

// DFS with propagation. On success `grid` holds a complete valid solution.
// `initial` is the worklist seed for the propagation at this node
// (null = all lines, used at the root). `depth` is the search depth; the
// root (depth 0) was already probed to a fixpoint by solvePuzzle, but every
// deeper node probes again after its branch: a branch fixes a whole line,
// which gives probing the traction it lacks at the root, and probing to a
// fixpoint after each branch is what cracks the loose puzzles.
function dfs(grid, W, H, rowClues, colClues, S, state, initial = null, depth = 0) {
  state.nodes += 1;
  if (state.nodes > NODE_LIMIT || state.work > WORK_LIMIT) return false;
  const pr = propagate(grid, W, H, rowClues, colClues, S, state, initial);
  if (pr !== 0) return false;

  if (allDecided(grid)) return true;

  if (depth >= 1) {
    while (true) {
      const res = probeSweep(grid, W, H, rowClues, colClues, S, state);
      if (res === -3) return true;
      if (res === -1 || res === -2) return false;
      if (res === 0) break;
      if (allDecided(grid)) return true;
    }
  }

  let solved = true;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === UNKNOWN) {
      solved = false;
      break;
    }
  }
  if (solved) return true;

  // Branching line: among the lines with the fewest unknown cells (cheap
  // proxy for "most constrained"), count placements and pick the one with
  // the fewest. Branching on a whole line's placements fixes dozens of
  // cells at once, which is what makes search effective here: at the root
  // no line has few placements, but a placement still heavily constrains
  // every crossing line.
  let minU = Infinity;
  const unknowns = new Int32Array(W + H);
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) u++;
    unknowns[r] = u;
    if (u > 0 && u < minU) minU = u;
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) u++;
    unknowns[H + c] = u;
    if (u > 0 && u < minU) minU = u;
  }
  let best = null; // { isRow, idx, count }
  let tried = 0;
  for (let li = 0; li < W + H && tried < 2; li++) {
    if (unknowns[li] === 0 || unknowns[li] > minU + 3) continue;
    tried++;
    const isRow = li < H;
    const idx = isRow ? li : li - H;
    const n = isRow ? W : H;
    const clues = isRow ? rowClues[idx] : colClues[idx];
    for (let p = 0; p < n; p++) {
      S.line[p] = isRow ? grid[idx * W + p] : grid[p * W + idx];
    }
    computePrefix(S.line, n, S);
    S.memo.fill(-1, 0, (clues.length + 1) * (n + 1));
    state.work += 50;
    if (state.work > WORK_LIMIT) return false;
    const cnt = countPlacements(S.line, n, clues, COUNT_CAP, S);
    if (cnt === 0) return false;
    if (!best || cnt < best.count) best = { isRow, idx, count: cnt };
    if (cnt <= 2) break;
  }
  if (!best) return false;

  const n = best.isRow ? W : H;
  const clues = best.isRow ? rowClues[best.idx] : colClues[best.idx];
  for (let p = 0; p < n; p++) {
    S.line[p] = best.isRow ? grid[best.idx * W + p] : grid[p * W + best.idx];
  }
  computePrefix(S.line, n, S);

  // Branch on the line's placements (first few, in DFS order). A whole
  // line's placement fixes dozens of cells at once, which gives the probing
  // in the child node the traction it lacks at the root. Enumerating only
  // the first few is cheap even for very loose lines with hundreds of
  // thousands of placements.
  if (best.count >= 2) {
    S.memo.fill(-1, 0, (clues.length + 1) * (n + 1));
    const placements = enumeratePlacements(S.line, n, clues, PLACEMENT_TRY_LIMIT, S, []);
    for (const starts of placements) {
      const g2 = grid.slice();
      applyPlacement(g2, W, H, best.isRow, best.idx, starts, clues);
      // Child worklist: perpendicular lines crossing cells this placement changed.
      const childInit = [];
      for (let p = 0; p < n; p++) {
        const after = best.isRow ? g2[best.idx * W + p] : g2[p * W + best.idx];
        if (after !== S.line[p]) {
          childInit.push(best.isRow ? H + p : p);
        }
      }
      if (dfs(g2, W, H, rowClues, colClues, S, state, childInit, depth + 1)) {
        grid.set(g2);
        return true;
      }
      if (state.work > WORK_LIMIT || state.nodes > NODE_LIMIT) return false;
    }
    // None of the first few placements worked; fall through to the weaker
    // single-cell branch below.
  }

  // Too many placements to enumerate: branch on a single cell of this line.
  let cell = -1;
  if (best.isRow) {
    for (let c = 0; c < W; c++) {
      if (grid[best.idx * W + c] === UNKNOWN) {
        cell = best.idx * W + c;
        break;
      }
    }
  } else {
    for (let r = 0; r < H; r++) {
      if (grid[r * W + best.idx] === UNKNOWN) {
        cell = r * W + best.idx;
        break;
      }
    }
  }
  const cr = Math.floor(cell / W);
  const cc = cell % W;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[cell] = v;
    if (dfs(g2, W, H, rowClues, colClues, S, state, [cr, H + cc], depth + 1)) {
      grid.set(g2);
      return true;
    }
    if (state.work > WORK_LIMIT || state.nodes > NODE_LIMIT) return false;
  }
  return false;
}

// One probing sweep (singleton consistency). Scans undecided cells in
// row-major order; for each, tries both values with propagation (worklist
// seeded by the cell's row+column). If one value contradicts, the cell is
// fixed to the other value (and propagated). Return codes (a sweep can fix
// any number of cells, so "solved" needs its own code, distinct from a
// fix count): -3 solved (grid set to the solution), -1 contradiction,
// -2 work exhaustion, >= 0 number of cells fixed in this sweep.
export function probeSweep(grid, W, H, rowClues, colClues, S, state) {
  let fixed = 0;
  for (let cell = 0; cell < W * H; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const r = Math.floor(cell / W);
    const c = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[cell] = v;
      state.work += 1;
      if (state.work > WORK_LIMIT) return -2;
      const pr = propagate(g2, W, H, rowClues, colClues, S, state, [r, H + c]);
      if (pr === -2) return -2;
      if (pr === -1) {
        const other = v === FILLED ? EMPTY : FILLED;
        grid[cell] = other;
        fixed++;
        const pr2 = propagate(grid, W, H, rowClues, colClues, S, state, [r, H + c]);
        if (pr2 === -1) return -1;
        if (pr2 === -2) return -2;
        break;
      }
      let allSet = true;
      for (let i = 0; i < W * H; i++) {
        if (g2[i] === UNKNOWN) {
          allSet = false;
          break;
        }
      }
      if (allSet) {
        grid.set(g2);
        return -3;
      }
    }
  }
  return fixed;
}

export function allDecided(grid) {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return false;
  }
  return true;
}

// Returns { grid, solved, work, nodes }.
export function solvePuzzle(p) {
  const { width: W, height: H, rowClues, colClues } = p;
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const S = makeScratch(Math.max(W, H), maxK);
  const state = { work: 0, nodes: 0 };
  const grid = new Int8Array(W * H);
  // Root: propagate, then probe to a fixpoint. Probing is what cracks the
  // loose puzzles: a single cell trial can cascade through both dimensions
  // where line solving alone fixes almost nothing.
  const pr = propagate(grid, W, H, rowClues, colClues, S, state, null);
  if (pr !== 0) return { grid, solved: false, work: state.work, nodes: state.nodes };
  if (allDecided(grid)) return { grid, solved: true, work: state.work, nodes: state.nodes };
  while (true) {
    const res = probeSweep(grid, W, H, rowClues, colClues, S, state);
    if (res === -3) return { grid, solved: true, work: state.work, nodes: state.nodes };
    if (res === -1 || res === -2) {
      return { grid, solved: false, work: state.work, nodes: state.nodes };
    }
    if (res === 0) break;
    if (allDecided(grid)) return { grid, solved: true, work: state.work, nodes: state.nodes };
  }
  const solved = dfs(grid, W, H, rowClues, colClues, S, state);
  return { grid, solved, work: state.work, nodes: state.nodes };
}

function main() {
  const ids = readdirSync(INPUT_DIR)
    .sort()
    .filter((id) => {
      try {
        return statSync(join(INPUT_DIR, id)).isDirectory();
      } catch {
        return false;
      }
    });
  for (const id of ids) {
    const ppath = join(INPUT_DIR, id, 'puzzle.txt');
    if (!existsSync(ppath)) continue;
    const p = parsePuzzle(readFileSync(ppath, 'utf8'));
    const { grid } = solvePuzzle(p);
    const rows = [];
    for (let r = 0; r < p.height; r++) {
      let line = '';
      for (let c = 0; c < p.width; c++) {
        line += grid[r * p.width + c] === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}

