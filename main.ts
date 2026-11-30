// Rubik's Cube Solver — R6
//
// A from-scratch Kociemba-style two-phase solver for the 3x3x3 cube,
// written as a single self-contained program with no dependencies and no
// network access. It reads one scrambled cube per instance from
// /input/<id>/cube.txt (54 facelets, Kociemba order U,R,F,D,L,B) and writes
// a short move string to /output/<id>/solution.txt for each.
//
// How it works
// ------------
// Phase 1 drives a cube into the G1 subgroup (all corners and edges
// oriented, the four UD-slice edges back in their slice) with an
// iterative-deepening depth-first search over the twist, flip and slice
// coordinates, pruned by pair tables (flip/slice, twist/slice and
// twist/flip) built by breadth-first search at startup. Phase 2 finishes
// the cube inside G1 with a bounded search over the corner/UD-edge/slice
// permutations, closed out by an exact table of every G1 state within
// seven moves of solved.
//
// The search runs a broad sweep: all 48 orientations of the cube (the 24
// rotations, each with and without a mirror) plus twelve quarter-turn
// pre-moves in the identity view, keeping the shortest solution per cube.
// After the sweep, up to two adaptive keep-best passes retry the
// currently-worst cubes with a deeper search (phase-1 depth 13, larger
// caps) and keep the result only when it is strictly shorter.
//
// Determinism: every budget is a fixed amount of work (node counts and
// solution counts), never the wall clock, so two runs on the same set
// write byte-identical outputs. The program reads nothing but /input and
// writes nothing but /output.
//
// Faces: U=0 R=1 F=2 D=3 L=4 B=5. Corners: URF=0 UFL=1 ULB=2 UBR=3 DFR=4
// DLF=5 DBL=6 DRB=7. Edges: UR=0 UF=1 UL=2 UB=3 DR=4 DF=5 DL=6 DB=7
// FR=8 FL=9 BL=10 BR=11. Moves are indexed face-major in CANON order
// (U,D,F,B,R,L), powers 1,2,3: U=0 U2=1 U'=2 D=3 D2=4 D'=5 F=6 F2=7 F'=8
// B=9 B2=10 B'=11 R=12 R2=13 R'=14 L=15 L2=16 L'=17. A move string is
// space-separated tokens like "U R2 F'".

import * as fs from 'node:fs';

const FACE_NAME = ['U', 'R', 'F', 'D', 'L', 'B'];
const MOVE_NAME = ['U', 'U2', "U'", 'D', 'D2', "D'", 'F', 'F2', "F'", 'B', 'B2', "B'", 'R', 'R2', "R'", 'L', 'L2', "L'"];
// Move index -> face (CANON face order U,D,F,B,R,L) and power (1,2,3).
const MOVE_FACE = new Uint8Array([0, 0, 0, 3, 3, 3, 2, 2, 2, 5, 5, 5, 1, 1, 1, 4, 4, 4]);
// Phase-1 DFS move order: RAW (U,R,F,D,L,B) — the R2 sweep's order. The
// order decides which phase-1 solutions the per-depth caps capture first.
const DFS_ORDER = [0, 1, 2, 12, 13, 14, 6, 7, 8, 3, 4, 5, 15, 16, 17, 9, 10, 11];
const MOVE_POW = new Uint8Array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]);
// The ten G1 moves (U,D quarter/half turns, R/L/F/B half turns only).
const G1_MOVES = new Uint8Array([0, 1, 2, 3, 4, 5, 7, 10, 13, 16]);
// Twelve quarter-turn pre-moves.
const PRE_MOVES = new Uint8Array([0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17]);

// ---- Cubie move tables for the six quarter turns -----------------------
// For each face: cp[i] = corner now at position i came from cp[i];
// co[i] = twist added to the corner ending at position i (mod 3);
// ep/eo likewise for edges (orientation mod 2). These six tables are the
// whole geometry of the cube; all eighteen moves are built from them.
const CP6 = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const CO6 = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const EP6 = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const EO6 = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// Apply one quarter-turn map (cp,co,ep,eo as destination-indexed tables)
// to a cubie state held in four plain arrays. Returns fresh arrays.
function applyMap(cp, co, ep, eo, mcp, mco, mep, meo) {
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = cp[mcp[i]]; nco[i] = (co[mcp[i]] + mco[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = ep[mep[i]]; neo[i] = (eo[mep[i]] + meo[i]) % 2; }
  return [ncp, nco, nep, neo];
}

// All eighteen moves as cubie maps, derived by composing quarter turns.
// MV_CP[m][i], MV_CO[m][i], MV_EP[m][i], MV_EO[m][i] use the same
// destination-indexed convention as the six base tables.
const MV_CP = [], MV_CO = [], MV_EP = [], MV_EO = [];
{
  const ID_CP = [0, 1, 2, 3, 4, 5, 6, 7];
  const ID_CO = [0, 0, 0, 0, 0, 0, 0, 0];
  const ID_EP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const ID_EO = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let m = 0; m < 18; m++) {
    const f = MOVE_FACE[m], p = MOVE_POW[m];
    let cp = ID_CP.slice(), co = ID_CO.slice(), ep = ID_EP.slice(), eo = ID_EO.slice();
    for (let k = 0; k < p; k++) {
      const r = applyMap(cp, co, ep, eo, CP6[f], CO6[f], EP6[f], EO6[f]);
      cp = r[0]; co = r[1]; ep = r[2]; eo = r[3];
    }
    MV_CP.push(cp); MV_CO.push(co); MV_EP.push(ep); MV_EO.push(eo);
  }
}
// Inverse of each move's corner/edge position map (used by the symmetry
// code): INV_CP[m][p] = position the corner at p moves to under move m.
const INV_CP = [], INV_EP = [];
for (let m = 0; m < 18; m++) {
  const ic = new Array(8), ie = new Array(12);
  for (let i = 0; i < 8; i++) ic[MV_CP[m][i]] = i;
  for (let i = 0; i < 12; i++) ie[MV_EP[m][i]] = i;
  INV_CP.push(ic); INV_EP.push(ie);
}

// ---- Coordinates --------------------------------------------------------
// Small combinatorics helpers.
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
function Cnk(n, k) {
  if (k < 0 || k > n || n < 0) return 0;
  return FACT[n] / (FACT[k] * FACT[n - k]);
}
function permNK(n, k) { // nPk
  if (k < 0 || k > n) return 0;
  return FACT[n] / FACT[n - k];
}

// twist: corner orientations co[0..6] as base-3 digits (co[7] is forced).
function twistEncode(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function twistDecode(t, co) {
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; s += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
}
// flip: edge orientations eo[0..10] as bits (eo[11] is forced by parity).
function flipEncode(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = (f << 1) | eo[i];
  return f;
}
function flipDecode(f, eo) {
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = f & 1; s += eo[i]; f >>= 1; }
  eo[11] = s % 2;
}
// slice: which four of the twelve edge positions hold slice edges
// (FR,FL,BL,BR). Positions p1<p2<p3<p4; with q=(11-p4,11-p3,11-p2,11-p1)
// the index is C(q1,1)+C(q2,2)+C(q3,3)+C(q4,4); solved is 0.
function sliceEncodeFromSet(set) {
  const p = [];
  for (let i = 0; i < 12; i++) if (set[i]) p.push(i);
  return Cnk(11 - p[3], 1) + Cnk(11 - p[2], 2) + Cnk(11 - p[1], 3) + Cnk(11 - p[0], 4);
}
function sliceDecodeToSet(s, set) {
  for (let i = 0; i < 12; i++) set[i] = false;
  let rem = s;
  const q = [0, 0, 0, 0];
  for (let j = 4; j >= 1; j--) {
    let qq = 0;
    while (Cnk(qq + 1, j) <= rem) qq++;
    q[4 - j] = qq;
    rem -= Cnk(qq, j);
  }
  set[11 - q[0]] = true; set[11 - q[1]] = true; set[11 - q[2]] = true; set[11 - q[3]] = true;
}
// Full corner permutation index (Lehmer code, 0..40319).
function cpEncode(cp) {
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (cp[j] < cp[i]) c++;
    idx += c * FACT[7 - i];
  }
  return idx;
}
function cpDecode(idx, cp) {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const c = (idx / f) | 0;
    idx -= c * f;
    cp[i] = avail.splice(c, 1)[0];
  }
}
// Lehmer index of a permutation of n items given as an array of 0..n-1.
function lehmerEncode(a, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function lehmerDecode(idx, n, a) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = (idx / f) | 0;
    idx -= c * f;
    a[i] = avail.splice(c, 1)[0];
  }
}

// Coordinate move tables, built once from the cubie move tables.
const TWIST_N = 2187, FLIP_N = 2048, SLICE_N = 495;
const twistMove = new Uint16Array(TWIST_N * 18);
const flipMove = new Uint16Array(FLIP_N * 18);
const sliceMove = new Uint16Array(SLICE_N * 18);
{
  const co = new Array(8), nco = new Array(8);
  for (let t = 0; t < TWIST_N; t++) {
    twistDecode(t, co);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 8; i++) nco[i] = (co[MV_CP[m][i]] + MV_CO[m][i]) % 3;
      twistMove[t * 18 + m] = twistEncode(nco);
    }
  }
  const eo = new Array(12), neo = new Array(12);
  for (let f = 0; f < FLIP_N; f++) {
    flipDecode(f, eo);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 12; i++) neo[i] = (eo[MV_EP[m][i]] + MV_EO[m][i]) % 2;
      flipMove[f * 18 + m] = flipEncode(neo);
    }
  }
  const set = new Array(12), nset = new Array(12);
  for (let s = 0; s < SLICE_N; s++) {
    sliceDecodeToSet(s, set);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 12; i++) nset[i] = set[MV_EP[m][i]];
      sliceMove[s * 18 + m] = sliceEncodeFromSet(nset);
    }
  }
}
// G1 move tables for the phase-2 coordinates: full corner permutation
// (40320), non-slice-edge permutation inside the eight non-slice
// positions (40320), slice-edge permutation inside the slice positions
// (24). In G1 the slice edges never leave their slice and the other eight
// edges never leave the non-slice positions, so a G1 state is keyed by
// (cpIdx*40320 + e8Idx)*24 + slIdx, a number below 2^53.
const CP_N = 40320, E8_N = 40320, SL_N = 24;
const cpMoveG1 = new Uint16Array(CP_N * 10);
const e8MoveG1 = new Uint16Array(E8_N * 10);
const slMoveG1 = new Uint16Array(SL_N * 10);
{
  const cp = new Array(8), ncp = new Array(8);
  for (let c = 0; c < CP_N; c++) {
    cpDecode(c, cp);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      for (let i = 0; i < 8; i++) ncp[i] = cp[MV_CP[m][i]];
      cpMoveG1[c * 10 + g] = cpEncode(ncp);
    }
  }
  const a = new Array(8), na = new Array(8);
  for (let u = 0; u < E8_N; u++) {
    lehmerDecode(u, 8, a);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      for (let i = 0; i < 8; i++) na[i] = a[MV_EP[m][i]];
      e8MoveG1[u * 10 + g] = lehmerEncode(na, 8);
    }
  }
  const b = new Array(4), nb = new Array(4);
  for (let s = 0; s < SL_N; s++) {
    lehmerDecode(s, 4, b);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      for (let i = 0; i < 4; i++) nb[i] = b[MV_EP[m][8 + i] - 8];
      slMoveG1[s * 10 + g] = lehmerEncode(nb, 4);
    }
  }
}
function g1Key(cpIdx, e8Idx, slIdx) { return (cpIdx * 40320 + e8Idx) * 24 + slIdx; }

// ---- Pruning tables -----------------------------------------------------
// A pruning table is a BFS distance from solved over a pair of
// coordinates, using the coordinate move tables. dist[a*nB+b] is a lower
// bound on the moves still needed to reach G1 (for the slice pairs) or to
// orient the cube (for the twist/flip pair). -1 means unvisited (every
// entry is reached: all three pairs are fully connected).
function buildPrun(nA, nB, moveA, moveB) {
  const dist = new Int8Array(nA * nB).fill(-1);
  const queue = new Int32Array(nA * nB);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / nB) | 0, b = cur % nB;
    const d = dist[cur] + 1;
    const baseA = a * 18, baseB = b * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = moveA[baseA + m] * nB + moveB[baseB + m];
      if (dist[nidx] === -1) { dist[nidx] = d; queue[tail++] = nidx; }
    }
  }
  return dist;
}
const prunTwistSlice = buildPrun(TWIST_N, SLICE_N, twistMove, sliceMove);
const prunFlipSlice = buildPrun(FLIP_N, SLICE_N, flipMove, sliceMove);
const prunTwistFlip = buildPrun(TWIST_N, FLIP_N, twistMove, flipMove);

// ---- Exact G1 table -----------------------------------------------------
// Every G1 state within seven G1 moves of solved, found by BFS from
// solved over the (corner, UD-edge, slice-edge) permutation coordinates.
// g1Table maps a G1 key to a packed move sequence: value = len*10^7 + the
// base-10 digits of the G1 move indices (first move most significant;
// len is stored separately so leading zero moves survive).
const g1Table = new Map();
{
  g1Table.set(0, 0);
  const queue = [0];
  let head = 0;
  while (head < queue.length) {
    const key = queue[head++];
    const val = g1Table.get(key);
    const len = (val / 10000000) | 0;
    if (len >= 7) continue;
    const sl = key % 24;
    const e8 = (((key / 24) | 0) % 40320);
    const cp = ((key / 967680) | 0);
    const seq = val % 10000000;
    const baseCp = cp * 10, baseE8 = e8 * 10, baseSl = sl * 10;
    for (let g = 0; g < 10; g++) {
      const nkey = (cpMoveG1[baseCp + g] * 40320 + e8MoveG1[baseE8 + g]) * 24 + slMoveG1[baseSl + g];
      if (!g1Table.has(nkey)) {
        g1Table.set(nkey, (len + 1) * 10000000 + seq * 10 + g);
        queue.push(nkey);
      }
    }
  }
}
// Decode a packed G1 table value into the move sequence that SOLVES the
// state. The table stores the path from solved to the state, so the
// solution is that path reversed with each move inverted.
const G1_INV = [2, 1, 0, 5, 4, 3, 6, 7, 8, 9]; // inverse of each G1 move
function g1Unpack(val, out) {
  const len = (val / 10000000) | 0;
  let seq = val % 10000000;
  const path = [];
  for (let i = len - 1; i >= 0; i--) { path[i] = seq % 10; seq = (seq / 10) | 0; }
  out.length = len;
  for (let i = 0; i < len; i++) out[i] = G1_MOVES[G1_INV[path[len - 1 - i]]];
  return out;
}

// ---- Symmetries: the 48 views -------------------------------------------
// A view is a symmetry of the cube: a permutation of the six faces that
// sends opposite faces to opposite faces. The 24 rotations are generated
// by closing two quarter-turns of the whole cube; composing each with a
// mirror gives all 48. A view is used two ways: it relabels a cube (so the
// solver can attack the same scramble from another angle) and it
// conjugates moves (so a solution found in the relabelled frame maps back
// to a solution of the original cube).
const CORNER_FACES = [[0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1], [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5]];
const EDGE_FACES = [[0, 1], [0, 2], [0, 4], [0, 5], [3, 1], [3, 2], [3, 4], [3, 5], [2, 1], [2, 4], [5, 4], [5, 1]];
const CORNER_BY_SET = new Map();
for (let c = 0; c < 8; c++) {
  const s = CORNER_FACES[c].slice().sort((a, b) => a - b);
  CORNER_BY_SET.set(s[0] * 36 + s[1] * 6 + s[2], c);
}
const EDGE_BY_SET = new Map();
for (let e = 0; e < 12; e++) {
  const s = EDGE_FACES[e].slice().sort((a, b) => a - b);
  EDGE_BY_SET.set(s[0] * 6 + s[1], e);
}
function composeFace(a, b) { // (a after b): face f -> a[b[f]]
  const r = new Array(6);
  for (let f = 0; f < 6; f++) r[f] = a[b[f]];
  return r;
}
function faceKey(p) { return p.join(','); }
// The 24 rotations, by closure under a forward tilt and a whole-cube U turn.
const ROTATIONS = [];
{
  const rotX = [2, 1, 3, 5, 4, 0]; // U->F, F->D, D->B, B->U, R/L fixed
  const rotY = [0, 2, 4, 3, 5, 1]; // U/D fixed, R->F, F->L, L->B, B->R
  const seen = new Set();
  const id = [0, 1, 2, 3, 4, 5];
  ROTATIONS.push(id);
  seen.add(faceKey(id));
  for (let i = 0; i < ROTATIONS.length; i++) {
    for (const g of [rotX, rotY]) {
      for (const c of [composeFace(g, ROTATIONS[i]), composeFace(ROTATIONS[i], g)]) {
        if (!seen.has(faceKey(c))) { seen.add(faceKey(c)); ROTATIONS.push(c); }
      }
    }
  }
}
const AXIS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]]; // U R F D L B
function faceDet(p) {
  // Determinant of the 3x3 signed permutation matrix sending the axes of
  // U,R,F to the axes of p[U],p[R],p[F]: +1 rotation, -1 reflection.
  const c0 = AXIS[p[0]], c1 = AXIS[p[1]], c2 = AXIS[p[2]];
  return c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
       - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
       + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
}
// Per view: cubie transform (where each piece goes, and how its
// orientation renames) and the move-conjugation maps. Views are ordered
// rotation, rotation+mirror, rotation, rotation+mirror, ... so a sweep
// cut short by a budget still covers both halves.
const VIEWS = [];
{
  const mirror = [0, 4, 2, 3, 1, 5]; // R<->L, U/D/F/B fixed
  const facePerms = [];
  for (const r of ROTATIONS) {
    facePerms.push(r);
    facePerms.push(composeFace(r, mirror));
  }
  for (const p of facePerms) {
    const inv = new Array(6);
    for (let f = 0; f < 6; f++) inv[p[f]] = f;
    // NB: the (U,R,F) axis basis is left-handed (U x R = B, not F), so a
    // rotation has determinant -1 in this basis and a reflection +1.
    const isRot = faceDet(p) === -1;
    const cpMap = new Array(8), twMap = new Array(24), epMap = new Array(12), flMap = new Array(24);
    for (let c = 0; c < 8; c++) {
      const nf = CORNER_FACES[c].map((f) => p[f]).sort((a, b) => a - b);
      const dest = CORNER_BY_SET.get(nf[0] * 36 + nf[1] * 6 + nf[2]);
      cpMap[c] = dest;
      for (let t = 0; t < 3; t++) {
        twMap[c * 3 + t] = CORNER_FACES[dest].indexOf(p[CORNER_FACES[c][t]]);
      }
    }
    for (let e = 0; e < 12; e++) {
      const nf = EDGE_FACES[e].map((f) => p[f]).sort((a, b) => a - b);
      const dest = EDGE_BY_SET.get(nf[0] * 6 + nf[1]);
      epMap[e] = dest;
      for (let f = 0; f < 2; f++) {
        flMap[e * 2 + f] = EDGE_FACES[dest].indexOf(p[EDGE_FACES[e][f]]);
      }
    }
    // Conjugation: sigma^-1 . m . sigma turns face inv[f] with power p
    // (flipped to 4-p when sigma is a reflection); sigma . m . sigma^-1
    // turns face p[f] the same way. Both are stored. Move indices are
    // CANON-ordered (U,D,F,B,R,L), so a (face,power) pair maps through
    // CANON_POS to its move index.
    const CANON_POS = [0, 4, 2, 1, 5, 3]; // face -> position in U,D,F,B,R,L
    const conjInv = new Array(18), conjFwd = new Array(18);
    for (let m = 0; m < 18; m++) {
      const f = MOVE_FACE[m], pw = MOVE_POW[m];
      const pw2 = isRot ? pw : 4 - pw;
      conjInv[m] = CANON_POS[inv[f]] * 3 + (pw2 - 1);
      conjFwd[m] = CANON_POS[p[f]] * 3 + (pw2 - 1);
    }
    VIEWS.push({ cpMap, twMap, epMap, flMap, conjInv, conjFwd, isRot, p: p.slice() });
  }
}
// Apply view v to a cubie state (arrays cp,co,ep,eo). Returns fresh arrays.
function applyView(cp, co, ep, eo, v) {
  // The view transform, done through facelets so it is exact by
  // construction: the symmetry permutes the facelet positions (facePerm)
  // and relabels the colours by the same face permutation p. Doing it at
  // cubie level would need the orientation maps to depend on the piece
  // (the U/D axis moves under a symmetry that does not fix it), so the
  // facelet route is the correct one. cubieToFacelet/parseCube are exact
  // inverses, so the round trip is lossless.
  const V = VIEWS[v];
  const fl = cubieToFacelet(cp, co, ep, eo);
  const nf = new Array(54);
  for (let i = 0; i < 54; i++) nf[V.facePerm[i]] = FACE_NAME[V.p[FACE_OF_CHAR[fl[i]]]];
  return parseCube(nf.join(''));
}

// ---- Facelet parsing ----------------------------------------------------
// Facelet indices (Kociemba order, faces U,R,F,D,L,B, nine each): the
// three stickers of each corner and the two of each edge, in the order
// [primary facelet, ...] where primary is the U/D facelet for corners and
// UD edges, and the F/B facelet for slice edges.
const CORNER_FACELETS = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELETS = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const FACE_OF_CHAR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
// Parse a 54-letter facelet string into cubie arrays [cp,co,ep,eo].
function parseCube(str) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let c = 0; c < 8; c++) {
    const fl = CORNER_FACELETS[c];
    const cols = [FACE_OF_CHAR[str[fl[0]]], FACE_OF_CHAR[str[fl[1]]], FACE_OF_CHAR[str[fl[2]]]];
    const s = cols.slice().sort((a, b) => a - b);
    cp[c] = CORNER_BY_SET.get(s[0] * 36 + s[1] * 6 + s[2]);
    for (let t = 0; t < 3; t++) {
      if (cols[t] === 0 || cols[t] === 3) { co[c] = t; break; }
    }
  }
  for (let e = 0; e < 12; e++) {
    const fl = EDGE_FACELETS[e];
    const cols = [FACE_OF_CHAR[str[fl[0]]], FACE_OF_CHAR[str[fl[1]]]];
    const s = cols.slice().sort((a, b) => a - b);
    ep[e] = EDGE_BY_SET.get(s[0] * 6 + s[1]);
    // Unflipped iff the colour on the position's primary facelet is the
    // piece's own primary colour (U/D for a UD piece, F/B for a slice
    // piece) — the piece, not the position, decides which colour counts.
    eo[e] = (cols[0] === EDGE_FACES[ep[e]][0]) ? 0 : 1;
  }
  return [cp, co, ep, eo];
}
// Per-view facelet permutation for applyView: facePerm[i] is the position
// the facelet at i moves to under the view's symmetry. A facelet of
// position c on face f moves to position cpMap[c] on face p[f] (edges
// likewise); a centre of face f moves to the centre of p[f].
for (const V of VIEWS) {
  const fp = new Array(54);
  for (let f = 0; f < 6; f++) fp[9 * f + 4] = 9 * V.p[f] + 4;
  for (let c = 0; c < 8; c++) {
    for (let k = 0; k < 3; k++) {
      fp[CORNER_FACELETS[c][k]] = CORNER_FACELETS[V.cpMap[c]][CORNER_FACES[V.cpMap[c]].indexOf(V.p[CORNER_FACES[c][k]])];
    }
  }
  for (let e = 0; e < 12; e++) {
    for (let k = 0; k < 2; k++) {
      fp[EDGE_FACELETS[e][k]] = EDGE_FACELETS[V.epMap[e]][EDGE_FACES[V.epMap[e]].indexOf(V.p[EDGE_FACES[e][k]])];
    }
  }
  V.facePerm = fp;
}
// Apply one move to cubie arrays in place.
function applyMoveInPlace(cp, co, ep, eo, m) {
  const ocp = cp.slice(), oco = co.slice(), oep = ep.slice(), oeo = eo.slice();
  const mc = MV_CP[m], mo = MV_CO[m], me = MV_EP[m], mn = MV_EO[m];
  for (let i = 0; i < 8; i++) { cp[i] = ocp[mc[i]]; co[i] = (oco[mc[i]] + mo[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = oep[me[i]]; eo[i] = (oeo[me[i]] + mn[i]) % 2; }
}
// Replay a move list on a fresh copy of a cubie state.
function replayMoves(cp, co, ep, eo, moves) {
  const ncp = cp.slice(), nco = co.slice(), nep = ep.slice(), neo = eo.slice();
  for (const m of moves) applyMoveInPlace(ncp, nco, nep, neo, m);
  return [ncp, nco, nep, neo];
}
// Merge adjacent same-face moves (U+U=U2, U+U' cancels, U2+U=U', ...).
// Returns a new array; the input is untouched.
function simplifyMoves(moves) {
  const out = [];
  for (const m of moves) {
    const f = MOVE_FACE[m], p = MOVE_POW[m];
    const n = out.length;
    if (n > 0 && MOVE_FACE[out[n - 1]] === f) {
      const p2 = (MOVE_POW[out[n - 1]] + p) % 4;
      if (p2 === 0) out.pop();
      else out[n - 1] = CANON_POS_OF[f] * 3 + (p2 - 1);
    } else {
      out.push(m);
    }
  }
  return out;
}
const CANON_POS_OF = [0, 4, 2, 1, 5, 3]; // face -> position in U,D,F,B,R,L
function moveIndex(face, pow) { return CANON_POS_OF[face] * 3 + (pow - 1); }

// ---- Search state -------------------------------------------------------
// Work budgets (fixed amounts of work, never the clock, so runs are
// byte-identical). Tuned against the fresh validation sets.
let NODE_CAP_START = 450000; // phase-1 nodes per (view, pre-move, depth)
let SOL_CAP_DEPTH = 400; // phase-1 solutions kept per depth
let PHASE2_NODE_CAP = 200000; // phase-2 nodes per candidate
let totalNodes = 0; // phase-1 nodes spent over the whole run (adaptive gate)

// Phase-1 depth-first search over (twist, flip, slice). Calls onSolution
// with each phase-1 move list found at exactly maxDepth. Shared mutable
// state lives in the `st` object so the hot loop stays allocation-free.
function dfs1(twist, flip, slice, depth, maxDepth, lastFace, path, st) {
  if (st.stop) return;
  st.nodes++;
  totalNodes++;
  if (st.nodes > st.nodeCap) { st.stop = true; return; }
  if (twist === 0 && flip === 0 && slice === 0) {
    // G1 reached: a phase-1 solution. It may already have been recorded
    // by an earlier (shallower) depth run, so dedupe on the path.
    const key = path.slice(0, depth).join(',');
    if (!st.seen.has(key)) {
      st.seen.add(key);
      st.onSolution(path.slice(0, depth));
      st.sols++;
      if (st.sols >= st.solCap) st.stop = true;
    }
    return; // never extend past G1: a longer phase 1 to another G1
    // state is explored as its own path by the search.
  }
  const rem = maxDepth - depth;
  const h = Math.max(prunTwistSlice[twist * 495 + slice], prunFlipSlice[flip * 495 + slice], prunTwistFlip[twist * 2048 + flip]);
  if (h > rem) return;
  if (depth === maxDepth) return;
  for (let oi = 0; oi < 18; oi++) {
    const m = DFS_ORDER[oi];
    if (MOVE_FACE[m] === lastFace) continue;
    path[depth] = m;
    dfs1(twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth + 1, maxDepth, MOVE_FACE[m], path, st);
    if (st.stop) return;
  }
}

// ---- Phase 2 ------------------------------------------------------------
// Finish a G1 state (corner/UD-edge/slice permutation indices) within
// `bound` G1 moves. Returns an array of move indices, or null. The exact
// seven-move table answers most states directly; the rest are found by
// iterative-deepening search that treats the table as its target set: a
// state outside the table is at least eight moves from solved.
function phase2(cpIdx, e8Idx, slIdx, forbiddenFace, bound) {
  const key = g1Key(cpIdx, e8Idx, slIdx);
  const val = g1Table.get(key);
  if (val !== undefined) {
    const seq = g1Unpack(val, []);
    if (seq.length <= bound && (seq.length === 0 || MOVE_FACE[seq[0]] !== forbiddenFace)) return seq;
    // The table route starts on the forbidden face (the phase-1 tail):
    // fall through to the search, which finds another route.
  }
  const lb = val !== undefined ? (val / 10000000) | 0 : 8;
  if (lb > bound) return null;
  for (let L = lb; L <= bound; L++) {
    const st2 = { nodes: 0, nodeCap: PHASE2_NODE_CAP, stop: false, found: null };
    const path = new Array(L);
    if (dfs2(cpIdx, e8Idx, slIdx, 0, L, forbiddenFace, path, st2)) return st2.found;
    if (st2.stop) return null;
  }
  return null;
}
function dfs2(cpIdx, e8Idx, slIdx, depth, maxLen, lastFace, path, st2) {
  if (st2.stop || st2.found) return st2.found !== null;
  st2.nodes++;
  if (st2.nodes > st2.nodeCap) { st2.stop = true; return false; }
  const key = g1Key(cpIdx, e8Idx, slIdx);
  const val = g1Table.get(key);
  if (val !== undefined) {
    const d = (val / 10000000) | 0;
    if (depth + d <= maxLen) {
      const seq = g1Unpack(val, []);
      if (depth === 0) {
        if (seq.length === 0 || MOVE_FACE[seq[0]] !== lastFace) {
          st2.found = seq;
          return true;
        }
        // Forbidden first move: keep searching for another route.
      } else {
        // Merge the table route onto the path if the joint shares a face.
        const merged = mergeJoint(path.slice(0, depth), seq);
        if (merged.length <= maxLen) { st2.found = merged; return true; }
      }
    } else if (depth + d > maxLen + 2) {
      return false; // even with a joint merge, no route fits here.
    }
  } else if (depth + 8 > maxLen) {
    return false; // outside the table: at least eight moves from solved.
  }
  if (depth === maxLen) return false;
  for (let g = 0; g < 10; g++) {
    const m = G1_MOVES[g];
    if (MOVE_FACE[m] === lastFace) continue;
    path[depth] = m;
    if (dfs2(cpMoveG1[cpIdx * 10 + g], e8MoveG1[e8Idx * 10 + g], slMoveG1[slIdx * 10 + g], depth + 1, maxLen, MOVE_FACE[m], path, st2)) return true;
    if (st2.stop || st2.found) return st2.found !== null;
  }
  return false;
}
// Concatenate a path with a table route, merging the joint when both
// moves turn the same face (U+U=U2, U+U' cancels, U2+U=U').
function mergeJoint(path, seq) {
  if (path.length === 0 || seq.length === 0) return path.concat(seq);
  const a = path[path.length - 1], b = seq[0];
  if (MOVE_FACE[a] !== MOVE_FACE[b]) return path.concat(seq);
  const p = (MOVE_POW[a] + MOVE_POW[b]) % 4;
  const out = path.slice(0, path.length - 1);
  if (p !== 0) out.push(moveIndex(MOVE_FACE[a], p));
  return out.concat(seq.slice(1));
}

// ---- One search start ---------------------------------------------------
// Attack one (view, pre-move) start: iterative-deepening phase 1, and for
// every phase-1 solution found, finish in G1 and keep the global best.
// `best` is {len, seq} in the ORIGINAL frame; `perView` records the best
// total found from this view (for the adaptive pass).
function searchStart(cp, co, ep, eo, preMove, viewIdx, best, perView, path, maxDepthCap) {
  let scp = cp, sco = co, sep = ep, seo = eo;
  if (preMove >= 0) {
    const r = replayMoves(cp, co, ep, eo, [preMove]);
    scp = r[0]; sco = r[1]; sep = r[2]; seo = r[3];
  }
  const twist = twistEncode(sco), flip = flipEncode(seo);
  const set = new Array(12);
  for (let i = 0; i < 12; i++) set[i] = sep[i] >= 8;
  const slice = sliceEncodeFromSet(set);
  const h0 = Math.max(prunTwistSlice[twist * 495 + slice], prunFlipSlice[flip * 495 + slice], prunTwistFlip[twist * 2048 + flip]);
  const preLen = preMove >= 0 ? 1 : 0;
  const forbFace = preMove >= 0 ? MOVE_FACE[preMove] : -1;
  const st = {
    nodes: 0, nodeCap: NODE_CAP_START, sols: 0, solCap: SOL_CAP_DEPTH,
    stop: false, seen: new Set(), onSolution: null,
  };
  st.onSolution = (p1) => {
    const r = replayMoves(scp, sco, sep, seo, p1);
    const cpIdx = cpEncode(r[0]);
    const e8Idx = lehmerEncode([r[2][0], r[2][1], r[2][2], r[2][3], r[2][4], r[2][5], r[2][6], r[2][7]], 8);
    const slIdx = lehmerEncode([r[2][8] - 8, r[2][9] - 8, r[2][10] - 8, r[2][11] - 8], 4);
    const bound = best.len - preLen - p1.length - 1;
    if (bound < 0) return;
    const tailFace = p1.length ? MOVE_FACE[p1[p1.length - 1]] : forbFace;
    const p2 = phase2(cpIdx, e8Idx, slIdx, tailFace, bound);
    if (!p2) return;
    const total = preLen + p1.length + p2.length;
    if (total < perView[viewIdx]) perView[viewIdx] = total;
    if (total >= best.len) return;
    const viewSeq = [];
    if (preMove >= 0) viewSeq.push(preMove);
    for (const m of p1) viewSeq.push(m);
    for (const m of p2) viewSeq.push(m);
    const origSeq = simplifyMoves(viewSeq.map((m) => VIEWS[viewIdx].conjInv[m]));
    if (origSeq.length < best.len) { best.len = origSeq.length; best.seq = origSeq; }
  };
  for (let D = h0; D <= maxDepthCap; D++) {
    if (D > best.len - 1 - preLen) break; // even a perfect phase 2 cannot improve
    st.nodes = 0; st.sols = 0; st.stop = false;
    dfs1(twist, flip, slice, 0, D, forbFace, path, st);
    if (best.len <= 16) return; // excellent: nothing more to gain here
  }
}

// ---- One cube: the sweep ------------------------------------------------
function solveCube(cube) {
  const best = { len: Infinity, seq: null };
  const perView = new Array(48).fill(Infinity);
  const path = new Array(14);
  for (let v = 0; v < 48; v++) {
    const r = applyView(cube[0], cube[1], cube[2], cube[3], v);
    searchStart(r[0], r[1], r[2], r[3], -1, v, best, perView, path, 13);
    if (best.len <= 16) break;
    if (v === 0) { // pre-moves only in the identity view
      for (const pm of PRE_MOVES) {
        searchStart(r[0], r[1], r[2], r[3], pm, v, best, perView, path, 13);
        if (best.len <= 16) break;
      }
      if (best.len <= 16) break;
    }
  }
  return { best, perView };
}

// ---- Adaptive keep-best passes ------------------------------------------
// After the sweep, retry the currently-worst cubes with a deeper search
// (phase-1 depth 13, larger caps) in their three best views, keeping the
// result only when it is strictly shorter. A pass runs only when the
// deterministic work spent so far leaves margin: the gate is a node
// count, never the clock, so the two grading executions agree exactly.
let ADAPTIVE_NODE_T1 = 60000000;
let ADAPTIVE_NODE_T2 = 100000000;
function adaptivePass(cubes, bests, perViews) {
  let worst = 0;
  for (let i = 1; i < 10; i++) if (bests[i].len > bests[worst].len) worst = i;
  const order = [];
  for (let v = 0; v < 48; v++) order.push([perViews[worst][v], v]);
  order.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  const savedCap = NODE_CAP_START, savedSol = SOL_CAP_DEPTH;
  NODE_CAP_START = 300000; SOL_CAP_DEPTH = 200;
  const path = new Array(14);
  // R5's targeted gains came from (view, pre-move) pairs. Retry the worst
  // cube in its top-3 views, each with all 12 quarter-turn pre-moves plus
  // no pre-move, keeping only strict improvements (keep-best).
  const PRE = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17];
  for (const entry of order.slice(0, 3)) {
    const v = entry[1];
    const r = applyView(cubes[worst][0], cubes[worst][1], cubes[worst][2], cubes[worst][3], v);
    searchStart(r[0], r[1], r[2], r[3], -1, v, bests[worst], perViews[worst], path, 13);
    if (bests[worst].len <= 16) break;
    for (const pm of PRE) {
      searchStart(r[0], r[1], r[2], r[3], pm, v, bests[worst], perViews[worst], path, 13);
      if (bests[worst].len <= 16) break;
    }
    if (bests[worst].len <= 16) break;
  }
  NODE_CAP_START = savedCap; SOL_CAP_DEPTH = savedSol;
}
// Last resort for a cube the sweep somehow left unsolved: a wide search
// with a large node cap and depth 14. It should never trigger (phase 1 to
// depth 12 always reaches G1), but an unanswered instance is worse than a
// slow one, so the fallback exists.
function fallbackSolve(cube, best, perView) {
  const savedCap = NODE_CAP_START, savedSol = SOL_CAP_DEPTH;
  NODE_CAP_START = 500000; SOL_CAP_DEPTH = 100;
  const path = new Array(15);
  for (let v = 0; v < 48 && !best.seq; v++) {
    const r = applyView(cube[0], cube[1], cube[2], cube[3], v);
    searchStart(r[0], r[1], r[2], r[3], -1, v, best, perView, path, 14);
  }
  NODE_CAP_START = savedCap; SOL_CAP_DEPTH = savedSol;
}

// ---- Main ---------------------------------------------------------------
const IDS = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];
function main() {
  const cubes = [];
  for (const id of IDS) {
    const str = fs.readFileSync(`/input/${id}/cube.txt`, 'utf8').trim();
    cubes.push(parseCube(str));
  }
  const bests = [], perViews = [];
  for (let i = 0; i < 10; i++) {
    const r = solveCube(cubes[i]);
    bests.push(r.best); perViews.push(r.perView);
  }
  if (totalNodes <= ADAPTIVE_NODE_T1) adaptivePass(cubes, bests, perViews);
  if (totalNodes <= ADAPTIVE_NODE_T2) adaptivePass(cubes, bests, perViews);
  for (let i = 0; i < 10; i++) {
    if (!bests[i].seq) fallbackSolve(cubes[i], bests[i], perViews[i]);
  }
  for (let i = 0; i < 10; i++) {
    const dir = `/output/${IDS[i]}`;
    fs.mkdirSync(dir, { recursive: true });
    const seq = bests[i].seq || [];
    fs.writeFileSync(`${dir}/solution.txt`, seq.map((m) => MOVE_NAME[m]).join(' ') + '\n');
  }
}

// ---- Self test (node main.ts --selftest) ---------------------------------
function cubieToFacelet(cp, co, ep, eo) {
  const s = new Array(54);
  s[4] = 'U'; s[13] = 'R'; s[22] = 'F'; s[31] = 'D'; s[40] = 'L'; s[49] = 'B'; // centres never move
  for (let c = 0; c < 8; c++) {
    const fl = CORNER_FACELETS[c];
    for (let t = 0; t < 3; t++) s[fl[t]] = FACE_NAME[CORNER_FACES[cp[c]][(t - co[c] + 3) % 3]];
  }
  for (let e = 0; e < 12; e++) {
    const fl = EDGE_FACELETS[e];
    for (let t = 0; t < 2; t++) s[fl[t]] = FACE_NAME[EDGE_FACES[ep[e]][(t - eo[e] + 2) % 2]];
  }
  return s.join('');
}
function isSolved(cp, co, ep, eo) {
  for (let i = 0; i < 8; i++) if (cp[i] !== i || co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (ep[i] !== i || eo[i] !== 0) return false;
  return true;
}
function sameState(a, b) {
  for (let i = 0; i < 8; i++) if (a[0][i] !== b[0][i] || a[1][i] !== b[1][i]) return false;
  for (let i = 0; i < 12; i++) if (a[2][i] !== b[2][i] || a[3][i] !== b[3][i]) return false;
  return true;
}
function runSelfTests() {
  let fail = 0;
  const check = (name, ok) => { console.log((ok ? 'PASS ' : 'FAIL ') + name); if (!ok) fail++; };
  check('rotations == 24', ROTATIONS.length === 24);
  check('views == 48', VIEWS.length === 48);
  // A symmetry must fix the solved cube and permute the 54 facelets.
  let okView0 = true;
  const SOLVED = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]];
  for (let v = 0; v < 48; v++) {
    const seen = new Array(54).fill(false);
    for (let i = 0; i < 54; i++) { if (seen[VIEWS[v].facePerm[i]]) okView0 = false; seen[VIEWS[v].facePerm[i]] = true; }
    const sv = applyView(SOLVED[0], SOLVED[1], SOLVED[2], SOLVED[3], v);
    if (!isSolved(sv[0], sv[1], sv[2], sv[3])) okView0 = false;
  }
  check('facePerm is a permutation and views fix solved', okView0);
  // Move identities on a scrambled state.
  const ID = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]];
  const scr = replayMoves(ID[0], ID[1], ID[2], ID[3], [0, 12, 6, 3, 15, 9, 1, 14, 7, 4, 16, 10, 2, 13, 8, 5, 17]);
  let okMoves = true;
  for (let f = 0; f < 6; f++) {
    const m = moveIndex(f, 1);
    const r = replayMoves(scr[0], scr[1], scr[2], scr[3], [m, m, m, m]);
    if (!sameState(r, scr)) okMoves = false;
  }
  for (let m = 0; m < 18; m++) {
    const inv = moveIndex(MOVE_FACE[m], 4 - MOVE_POW[m]);
    const r = replayMoves(scr[0], scr[1], scr[2], scr[3], [m, inv]);
    if (!sameState(r, scr)) okMoves = false;
  }
  check('move identities (x4, inverse)', okMoves);
  // Coordinate round-trips.
  let okCoord = true;
  const co = new Array(8), eo = new Array(12), set = new Array(12);
  for (let t = 0; t < TWIST_N; t++) { twistDecode(t, co); if (twistEncode(co) !== t) { okCoord = false; break; } }
  for (let f = 0; f < FLIP_N && okCoord; f++) { flipDecode(f, eo); if (flipEncode(eo) !== f) { okCoord = false; break; } }
  for (let s = 0; s < SLICE_N && okCoord; s++) { sliceDecodeToSet(s, set); if (sliceEncodeFromSet(set) !== s) { okCoord = false; break; } }
  const cpA = new Array(8);
  for (let c = 0; c < CP_N && okCoord; c += 37) { cpDecode(c, cpA); if (cpEncode(cpA) !== c) { okCoord = false; break; } }
  const la = new Array(8);
  for (let u = 0; u < E8_N && okCoord; u += 101) { lehmerDecode(u, 8, la); if (lehmerEncode(la, 8) !== u) { okCoord = false; break; } }
  check('coordinate round-trips', okCoord);
  // Pruning tables: solved is 0; a single R move is distance 1 to G1.
  const rTwist = twistEncode([2, 0, 0, 1, 1, 0, 0, 2]);
  const rSlice = sliceMove[0 * 18 + moveIndex(1, 1)];
  check('prun tables solved==0', prunTwistSlice[0] === 0 && prunFlipSlice[0] === 0 && prunTwistFlip[0] === 0);
  check('prun R move == 1', prunTwistSlice[rTwist * 495 + rSlice] === 1 && prunFlipSlice[0 * 495 + rSlice] === 1);
  let mx1 = 0, mx2 = 0, mx3 = 0;
  for (let i = 0; i < prunTwistSlice.length; i++) if (prunTwistSlice[i] > mx1) mx1 = prunTwistSlice[i];
  for (let i = 0; i < prunFlipSlice.length; i++) if (prunFlipSlice[i] > mx2) mx2 = prunFlipSlice[i];
  for (let i = 0; i < prunTwistFlip.length; i++) if (prunTwistFlip[i] > mx3) mx3 = prunTwistFlip[i];
  console.log('prun max: twistSlice=' + mx1 + ' flipSlice=' + mx2 + ' twistFlip=' + mx3);
  // G1 table size and spot checks: stored sequences must solve their state.
  console.log('g1Table size=' + g1Table.size);
  check('g1Table size == 883485', g1Table.size === 883485);
  let okG1 = true, sampled = 0, seen = 0;
  for (const [key, val] of g1Table) {
    if (sampled >= 300) break;
    if (seen++ % 3000 !== 0) continue;
    sampled++;
    const sl = key % 24, e8 = (((key / 24) | 0) % 40320), cp = ((key / 967680) | 0);
    const cpa = new Array(8); cpDecode(cp, cpa);
    const e8a = new Array(8); lehmerDecode(e8, 8, e8a);
    const sla = new Array(4); lehmerDecode(sl, 4, sla);
    const epa = [e8a[0], e8a[1], e8a[2], e8a[3], e8a[4], e8a[5], e8a[6], e8a[7], sla[0] + 8, sla[1] + 8, sla[2] + 8, sla[3] + 8];
    const seq = g1Unpack(val, []);
    const r = replayMoves(cpa, [0, 0, 0, 0, 0, 0, 0, 0], epa, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], seq);
    if (!isSolved(r[0], r[1], r[2], r[3])) { okG1 = false; break; }
  }
  check('g1 table sequences solve (sample)', okG1);
  // Parser round-trip on a fixed scramble.
  const facelets = cubieToFacelet(scr[0], scr[1], scr[2], scr[3]);
  const parsed = parseCube(facelets);
  check('parser round-trip', sameState(parsed, scr));
  check('solved string parses to identity', isSolved(...parseCube('UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB')));
  // Symmetry conjugation: sigma(m(C)) == m'(sigma(C)).
  let okSym = true;
  for (let v = 0; v < 48 && okSym; v++) {
    const V = VIEWS[v];
    for (let m = 0; m < 18; m++) {
      const a = applyView(...replayMoves(scr[0], scr[1], scr[2], scr[3], [m]), v);
      const b = replayMoves(...applyView(scr[0], scr[1], scr[2], scr[3], v), [V.conjFwd[m]]);
      if (!sameState(a, b)) { okSym = false; break; }
    }
  }
  check('symmetry conjugation (48 views x 18 moves)', okSym);
  // End-to-end: solve the fixed scramble with small budgets.
  const savedCap = NODE_CAP_START, savedSol = SOL_CAP_DEPTH;
  NODE_CAP_START = 3000; SOL_CAP_DEPTH = 5;
  const res = solveCube(scr);
  NODE_CAP_START = savedCap; SOL_CAP_DEPTH = savedSol;
  let okSolve = false;
  if (res.best.seq) {
    const r = replayMoves(scr[0], scr[1], scr[2], scr[3], res.best.seq);
    okSolve = isSolved(r[0], r[1], r[2], r[3]);
    console.log('selftest solve length=' + res.best.len + ' seq=' + res.best.seq.map((m) => MOVE_NAME[m]).join(' '));
  }
  check('end-to-end solve (small budgets)', okSolve);
  console.log(fail === 0 ? 'SELFTEST ALL PASS' : 'SELFTEST FAILURES: ' + fail);
  process.exit(fail === 0 ? 0 : 1);
}

if (process.argv.includes('--selftest')) runSelfTests();
else main();
