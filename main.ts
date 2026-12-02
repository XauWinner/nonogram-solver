// Nonogram solver: exact line solving (DP over placements), dirty-line
// propagation, full root probing, and depth-first search with trail-based undo
// and a most-constrained-cell branching heuristic. Fully deterministic: no
// clock, no randomness, no environment input; all budgets are counted in work
// (search nodes / probe trials), never time.
//
// Input:  /input/i001..i010/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is "0").
// Output: /output/<id>/solution.txt, one line per row, '#' filled '.' empty.
//
// A set holds 10 puzzles; one wall budget of 60 s covers the whole set, so the
// solver budgets work per puzzle by size and always writes a valid-format grid
// (unsolved cells written '.') even if a puzzle's search budget runs out.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const STUCK = 0;
const SOLVED = 1;
const CONTRADICTION = -1;

// Placement counts are capped: only zero vs non-zero and relative order matter.
const CAP = 1e12;

// Global work budget across the whole set (line solves), so one run never
// blows the 60 s wall: the small puzzles solve in ~84k line solves (~1.6 s),
// the four big ones share the rest. Work-counted, never a clock, so two runs
// on the same input take the same path.
let globalLineSolves = 0;
const GLOBAL_LINE_BUDGET = 650000;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue => {
    const t = l.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One nonogram puzzle's solver. All scratch is allocated once per puzzle and
 * reused, so the hot loop allocates nothing.
 */
export class Solver {
  W: number;
  H: number;
  N: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array;
  trail: Int32Array;
  trailLen: number;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  maxL: number;
  maxK: number;
  // Boolean DP scratch (propagation): fwd rows stride maxL+1, bwd maxL+2.
  fwdB: Uint8Array;
  bwdB: Uint8Array;
  // Count DP scratch (branch picking): same strides, Float64.
  fwdF: Float64Array;
  bwdF: Float64Array;
  prefF: Int32Array;
  prefE: Int32Array;
  countF: Float64Array;
  countE: Float64Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  nodes: number;
  maxNodes: number;
  aborted: boolean;
  propagations: number;
  probeTrials: number;
  maxProbeTrials: number;
  lineSolves: number;
  maxLineSolves: number;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.N = p.width * p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.N);
    this.trail = new Int32Array(this.N);
    this.trailLen = 0;
    this.rowDirty = new Uint8Array(this.H).fill(1);
    this.colDirty = new Uint8Array(this.W).fill(1);
    this.rowUnknown = new Int32Array(this.H).fill(p.width);
    this.colUnknown = new Int32Array(this.W).fill(p.height);
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of p.rows) this.maxK = Math.max(this.maxK, c.length);
    for (const c of p.cols) this.maxK = Math.max(this.maxK, c.length);
    this.fwdB = new Uint8Array((this.maxK + 1) * (this.maxL + 1));
    this.bwdB = new Uint8Array((this.maxK + 1) * (this.maxL + 2));
    this.fwdF = new Float64Array((this.maxK + 1) * (this.maxL + 1));
    this.bwdF = new Float64Array((this.maxK + 1) * (this.maxL + 2));
    this.prefF = new Int32Array(this.maxL + 1);
    this.prefE = new Int32Array(this.maxL + 1);
    this.countF = new Float64Array(this.maxL);
    this.countE = new Float64Array(this.maxL);
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.lineBuf = new Int8Array(this.maxL);
    this.outBuf = new Int8Array(this.maxL);
    this.nodes = 0;
    this.propagations = 0;
    this.probeTrials = 0;
    this.lineSolves = 0;
    // Work budgets, scaled by puzzle size. Never a clock: two runs on the
    // same input take the same path.
    // Large puzzles (60-70 a side, N > 2500) resist line solving and probing
    // almost entirely (root probing moves ~1 cell in ~1.7M line solves), so
    // they get no root probing and a modest DFS cap: they answer in valid
    // format either way, and the set must fit the wall. Small puzzles keep
    // the budgets that solve them (probing is what cracks i005/i006).
    // Per-puzzle line-solve cap: a single hard puzzle must not eat the whole
    // set-wide budget and starve the rest (a fresh 50x50 did exactly that).
    this.maxLineSolves = 25000 + Math.floor(this.N * 35);
    if (this.N > 2500) {
      this.maxNodes = 2000;
      this.maxProbeTrials = 0;
    } else {
      this.maxNodes = 1500 + Math.floor(this.N * 12);
      this.maxProbeTrials = 200 + Math.floor(this.N * 8);
    }
    this.aborted = false;
  }

  assign(cell: number, v: number): void {
    this.grid[cell] = v;
    this.trail[this.trailLen++] = cell;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    this.rowDirty[y] = 1;
    this.colDirty[x] = 1;
    this.rowUnknown[y]!--;
    this.colUnknown[x]!--;
  }

  undoTo(mark: number): void {
    // Every mark this solver takes is at a fixed point (propagation has run
    // to STUCK first), so after reverting the trail the grid is exactly that
    // fixed-point state again: the affected lines need no re-solve, their
    // dirty flags are cleared rather than set.
    while (this.trailLen > mark) {
      const cell = this.trail[--this.trailLen]!;
      this.grid[cell] = UNKNOWN;
      const y = (cell / this.W) | 0;
      const x = cell % this.W;
      this.rowDirty[y] = 0;
      this.colDirty[x] = 0;
      this.rowUnknown[y]!++;
      this.colUnknown[x]!++;
    }
  }

  /** Prefix counts of FILLED / EMPTY cells in `line` (length L). */
  prefixes(line: ArrayLike<number>, L: number): void {
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i]! + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i]! + (line[i] === EMPTY ? 1 : 0);
    }
  }

  /**
   * Fast exact line solve (boolean DP): writes the forced value of every cell
   * into `out` (UNKNOWN where both values stay possible). Returns false on
   * contradiction. Used by propagation; no placement counts.
   */
  solveLineB(line: ArrayLike<number>, L: number, blocks: Clue, out: Int8Array): boolean {
    this.lineSolves++;
    globalLineSolves++;
    const k = blocks.length;
    const fwd = this.fwdB;
    const bwd = this.bwdB;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefixes(line, L);
    const prefF = this.prefF;
    const prefE = this.prefE;
    const noFilled = (a: number, b: number): boolean => prefF[b]! - prefF[a]! === 0;
    const noEmpty = (a: number, b: number): boolean => prefE[b]! - prefE[a]! === 0;
    // Boundaries the recurrences read but never write (scratch is reused).
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) {
      bwd[j * W2 + L] = 0;
      bwd[j * W2 + L + 1] = 0;
    }
    bwd[k * W2 + L + 1] = 0;
    // fwd[j][i]: the first j blocks fit in the first i cells.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = blocks[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1] === 1) ok = 1;
        if (ok === 0) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s]!;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in cells [i, L).
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = blocks[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        if (ok === 0) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[kBase + e]!;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      fillMark[c] = 0;
    }
    fillMark[L] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = blocks[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[kBase + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * Exact line solve with placement counts: like solveLineB, but also fills
   * countF/countE with the number of consistent placements (capped at CAP)
   * with the cell filled / empty. Used only to pick the branch cell.
   */
  solveLineC(line: ArrayLike<number>, L: number, blocks: Clue, out: Int8Array): boolean {
    this.lineSolves++;
    globalLineSolves++;
    const k = blocks.length;
    const fwd = this.fwdF;
    const bwd = this.bwdF;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefixes(line, L);
    const prefF = this.prefF;
    const prefE = this.prefE;
    const noFilled = (a: number, b: number): boolean => prefF[b]! - prefF[a]! === 0;
    const noEmpty = (a: number, b: number): boolean => prefE[b]! - prefE[a]! === 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) {
      bwd[j * W2 + L] = 0;
      bwd[j * W2 + L + 1] = 0;
    }
    bwd[k * W2 + L + 1] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = blocks[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += fwd[base + i - 1]!;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1]!;
        }
        fwd[base + i] = v > CAP ? CAP : v;
      }
    }
    if (fwd[k * W1 + L] === 0) return false;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = blocks[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v += bwd[base + i + 1]!;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[kBase + e]!;
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1]!;
        }
        bwd[base + i] = v > CAP ? CAP : v;
      }
    }
    const countF = this.countF;
    const countE = this.countE;
    for (let c = 0; c < L; c++) {
      countF[c] = 0;
      countE[c] = 0;
    }
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      let v = 0;
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * W1 + c]!;
        if (a !== 0) {
          v += a * bwd[j * W2 + c + 1]!;
          if (v > CAP) {
            v = CAP;
            break;
          }
        }
      }
      countE[c] = v;
    }
    for (let j = 0; j < k; j++) {
      const len = blocks[j]!;
      const jBase = j * W1;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left: number;
        if (j === 0) left = fwd[s]!;
        else {
          if (s < 1 || line[s - 1] === FILLED) continue;
          left = fwd[jBase + s - 1]!;
        }
        if (left === 0) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = bwd[kBase + e]!;
        else {
          if (e >= L || line[e] === FILLED) continue;
          right = bwd[(j + 1) * W2 + e + 1]!;
        }
        if (right === 0) continue;
        const add = left * right;
        for (let c = s; c < e; c++) {
          const nv = countF[c]! + add;
          countF[c] = nv > CAP ? CAP : nv;
        }
      }
    }
    for (let c = 0; c < L; c++) {
      const f = countF[c]!;
      const e = countE[c]!;
      const cur = line[c]!;
      if (cur === FILLED) {
        if (f === 0) return false;
        out[c] = FILLED;
      } else if (cur === EMPTY) {
        if (e === 0) return false;
        out[c] = EMPTY;
      } else {
        if (f === 0 && e === 0) return false;
        out[c] = f === 0 ? EMPTY : e === 0 ? FILLED : UNKNOWN;
      }
    }
    return true;
  }

  /** Solve row y; returns -1 contradiction, 0 no change, 1 changed cells. */
  solveRow(y: number): number {
    if (this.rowUnknown[y] === 0) return 0;
    const W = this.W;
    const off = y * W;
    const line = this.grid.subarray(off, off + W);
    const out = this.outBuf;
    if (!this.solveLineB(line, W, this.rows[y]!, out)) return -1;
    let changed = 0;
    for (let x = 0; x < W; x++) {
      const v = out[x]!;
      if (v !== UNKNOWN && v !== line[x]) {
        const cell = off + x;
        this.grid[cell] = v;
        this.trail[this.trailLen++] = cell;
        this.colDirty[x] = 1;
        this.rowUnknown[y]!--;
        this.colUnknown[x]!--;
        changed = 1;
      }
    }
    return changed;
  }

  /** Solve column x; returns -1 contradiction, 0 no change, 1 changed cells. */
  solveCol(x: number): number {
    if (this.colUnknown[x] === 0) return 0;
    const W = this.W;
    const H = this.H;
    const buf = this.lineBuf;
    for (let y = 0; y < H; y++) buf[y] = this.grid[y * W + x]!;
    const out = this.outBuf;
    if (!this.solveLineB(buf, H, this.cols[x]!, out)) return -1;
    let changed = 0;
    for (let y = 0; y < H; y++) {
      const v = out[y]!;
      if (v !== UNKNOWN && v !== buf[y]) {
        const cell = y * W + x;
        this.grid[cell] = v;
        this.trail[this.trailLen++] = cell;
        this.rowDirty[y] = 1;
        this.rowUnknown[y]!--;
        this.colUnknown[x]!--;
        changed = 1;
      }
    }
    return changed;
  }

  /** Propagate to a fixed point. STUCK / SOLVED / CONTRADICTION. */
  propagate(): number {
    this.propagations++;
    for (;;) {
      let changed = false;
      for (let y = 0; y < this.H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        const r = this.solveRow(y);
        if (r < 0) return CONTRADICTION;
        if (r > 0) changed = true;
      }
      for (let x = 0; x < this.W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        const r = this.solveCol(x);
        if (r < 0) return CONTRADICTION;
        if (r > 0) changed = true;
      }
      if (!changed) break;
    }
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNKNOWN) return STUCK;
    return this.verify() ? SOLVED : CONTRADICTION;
  }

  verify(): boolean {
    const W = this.W;
    const H = this.H;
    const same = (a: Clue, b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: ArrayLike<number>, n: number): Clue => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < n; i++) {
        if (cells[i] === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(this.grid.subarray(y * W, (y + 1) * W), W), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.lineBuf[y] = this.grid[y * W + x]!;
      if (!same(clueOf(this.lineBuf, H), this.cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Pick the branch cell: the line (row or column) with the fewest unknown
   * cells, and inside it the unknown cell with the smallest min(countF,
   * countE) — the most constrained cell. Returns [cell, firstValue].
   */
  pickBranch(): [number, number] | null {
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    for (let y = 0; y < this.H; y++) {
      const n = this.rowUnknown[y]!;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIdx = y;
      }
    }
    for (let x = 0; x < this.W; x++) {
      const n = this.colUnknown[x]!;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIdx = x;
      }
    }
    if (bestIdx < 0) return null;
    const L = bestIsRow ? this.W : this.H;
    const buf = this.lineBuf;
    if (bestIsRow) {
      const off = bestIdx * this.W;
      for (let i = 0; i < L; i++) buf[i] = this.grid[off + i]!;
    } else {
      for (let i = 0; i < L; i++) buf[i] = this.grid[i * this.W + bestIdx]!;
    }
    const blocks = bestIsRow ? this.rows[bestIdx]! : this.cols[bestIdx]!;
    if (!this.solveLineC(buf, L, blocks, this.outBuf)) return null; // cannot happen: line is consistent
    let cell = -1;
    let cellFirst = FILLED;
    let bestScore = Infinity;
    for (let i = 0; i < L; i++) {
      if (buf[i] !== UNKNOWN) continue;
      const f = this.countF[i]!;
      const e = this.countE[i]!;
      const score = Math.min(f, e);
      if (score < bestScore) {
        bestScore = score;
        cell = bestIsRow ? bestIdx * this.W + i : i * this.W + bestIdx;
        cellFirst = f >= e ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    return [cell, cellFirst];
  }

  /**
   * Probe one unknown cell both ways. Returns SOLVED / STUCK / CONTRADICTION.
   * A value that contradicts is ruled out; cells both trials agree on are set.
   */
  probeCell(cell: number): number {
    this.probeTrials++;
    const mark = this.trailLen;
    const g0 = this.grid.slice();
    this.assign(cell, FILLED);
    const stA = this.propagate();
    if (stA === SOLVED) return SOLVED;
    if (stA === CONTRADICTION) {
      this.undoTo(mark);
      this.assign(cell, EMPTY);
      return this.propagate();
    }
    const gA = this.grid.slice();
    this.undoTo(mark);
    this.assign(cell, EMPTY);
    const stB = this.propagate();
    if (stB === SOLVED) return SOLVED;
    if (stB === CONTRADICTION) {
      this.undoTo(mark);
      this.assign(cell, FILLED);
      return this.propagate();
    }
    const gB = this.grid.slice();
    this.undoTo(mark);
    let any = false;
    for (let i = 0; i < this.N; i++) {
      if (g0[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
        this.assign(i, gA[i]!);
        any = true;
      }
    }
    if (!any) return STUCK;
    return this.propagate();
  }

  /**
   * Root probing: probe every unknown cell, both ways, pass after pass, until
   * a full pass moves nothing or the trial budget runs out. This is the
   * workhorse that cracks the puzzles line solving leaves stuck: passes
   * compound, each one unlocking the next.
   */
  probeRoot(): number {
    for (;;) {
      let moved = false;
      let probed = 0;
      for (let cell = 0; cell < this.N; cell++) {
        if (this.probeTrials >= this.maxProbeTrials) return STUCK;
        if (this.lineSolves > this.maxLineSolves) return STUCK;
        if (globalLineSolves > GLOBAL_LINE_BUDGET) return STUCK;
        if (this.grid[cell] !== UNKNOWN) continue;
        probed++;
        const before = this.trailLen;
        const st = this.probeCell(cell);
        if (st === SOLVED) return SOLVED;
        if (st === CONTRADICTION) return CONTRADICTION;
        if (this.trailLen > before) moved = true;
      }
      if (probed === 0) return this.verify() ? SOLVED : STUCK;
      if (!moved) return STUCK;
    }
  }

  dfs(): boolean {
    if (this.aborted) return false;
    if (globalLineSolves > GLOBAL_LINE_BUDGET || this.lineSolves > this.maxLineSolves) {
      this.aborted = true;
      return false;
    }
    if (++this.nodes > this.maxNodes) {
      this.aborted = true;
      return false;
    }
    const pick = this.pickBranch();
    if (pick === null) return this.verify();
    const [cell, first] = pick;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const mark = this.trailLen;
      this.assign(cell, v);
      const st = this.propagate();
      if (st === SOLVED) return true;
      if (st === STUCK && this.dfs()) return true;
      if (this.aborted) return false;
      this.undoTo(mark);
    }
    return false;
  }

  solve(): { solved: boolean; nodes: number; propagations: number; probeTrials: number; aborted: boolean; lineSolves: number } {
    let st = this.propagate();
    if (st === SOLVED) return { solved: true, nodes: 0, propagations: this.propagations, probeTrials: 0, aborted: false, lineSolves: this.lineSolves };
    if (st === CONTRADICTION) return { solved: false, nodes: 0, propagations: this.propagations, probeTrials: 0, aborted: false, lineSolves: this.lineSolves };
    // Once the set-wide work budget is spent, later puzzles only propagate
    // and answer in valid format; searching them would blow the wall.
    if (globalLineSolves > GLOBAL_LINE_BUDGET) {
      return { solved: false, nodes: 0, propagations: this.propagations, probeTrials: 0, aborted: true, lineSolves: this.lineSolves };
    }
    st = this.probeRoot();
    if (st === SOLVED) return { solved: true, nodes: 0, propagations: this.propagations, probeTrials: this.probeTrials, aborted: false, lineSolves: this.lineSolves };
    if (st === CONTRADICTION) return { solved: false, nodes: 0, propagations: this.propagations, probeTrials: this.probeTrials, aborted: false, lineSolves: this.lineSolves };
    const ok = this.dfs();
    return { solved: ok, nodes: this.nodes, propagations: this.propagations, probeTrials: this.probeTrials, aborted: this.aborted, lineSolves: this.lineSolves };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) {
for (const id of readdirSync(I).sort()) {
  // One bad entry must not kill the whole set: skip non-directories and
  // unreadable puzzles, and never let one puzzle's failure abort the rest.
  try {
    if (!statSync(join(I, id)).isDirectory()) continue;
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const solver = new Solver(puzzle);
    solver.solve();
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, solver.grid));
  } catch { continue; }
}
}
