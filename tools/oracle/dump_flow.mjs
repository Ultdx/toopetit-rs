// Golden dump for Session 33 Part 1: FlowLayer (volume & source models, src/engine/physics/flow.ts)
// and ShallowWater fountain (--scenes=fontaine from tests/water-bench.mjs).
//
// Run from repo root (twice, verify byte-identical SHA-256):
//   node tools/oracle/dump_flow.mjs
//
// Writes: crates/tp-physics/tests/data/flow-golden.json.gz

import { writeFileSync, mkdirSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ORACLE = 'C:\\Development\\Projects\\test-voxel-engine';
const { FlowLayer } = await import(pathToFileURL(path.join(ORACLE, 'src/engine/physics/flow.js')).href);
const { ShallowWater } = await import(pathToFileURL(path.join(ORACLE, 'src/engine/physics/shallow.js')).href);

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(__dirname, '../../crates/tp-physics/tests/data/flow-golden.json.gz');

const f64Buf = new ArrayBuffer(8);
const f64View = new DataView(f64Buf);
function f64Bits(v) {
  f64View.setFloat64(0, v, true);
  const lo = f64View.getUint32(0, true);
  const hi = f64View.getUint32(4, true);
  return ((BigInt(hi) << 32n) | BigInt(lo)).toString(16).padStart(16, '0');
}

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK64 = 0xffffffffffffffffn;
function fnvUpdateI32(h, v) {
  let u = v >>> 0;
  for (let b = 0; b < 4; b++) {
    h ^= BigInt((u >>> (b * 8)) & 0xff);
    h = (h * FNV_PRIME) & MASK64;
  }
  return h;
}
function fnvUpdateF64(h, v) {
  f64View.setFloat64(0, v, true);
  h = fnvUpdateI32(h, f64View.getUint32(0, true));
  h = fnvUpdateI32(h, f64View.getUint32(4, true));
  return h;
}

function hashFlowCells(layer) {
  const cells = [...layer.cells()];
  cells.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  let h = FNV_OFFSET;
  let minY = Infinity, maxY = -Infinity;
  let minX = Infinity, maxX = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const [x, y, z, a] of cells) {
    h = fnvUpdateI32(h, x);
    h = fnvUpdateI32(h, y);
    h = fnvUpdateI32(h, z);
    h = fnvUpdateF64(h, a);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  return {
    wetCount: cells.length,
    blocks: layer.blocks.size,
    hash: h.toString(16).padStart(16, '0'),
    bounds: cells.length ? [minX, minY, minZ, maxX, maxY, maxZ] : null,
  };
}

function snapFlow(layer) {
  return {
    active: layer.active.size,
    amountBits: f64Bits(layer.stats.amount),
    lostBits: f64Bits(layer.stats.lost),
    rounds: layer.stats.rounds,
    updated: layer.stats.updated,
    changed: layer.stats.changed,
    ...hashFlowCells(layer),
  };
}

function runFlow(layer, most = 2000, budget = Infinity) {
  let r = 0;
  for (; r < most && layer.active.size; r++) layer.step(budget);
  return r;
}

// ---------------------------------------------------------------------------
// 1. Unit cases from tests/flow.test.mjs + forget + finite budget checks
// ---------------------------------------------------------------------------
const flowTests = {};

// 1a. Volume basin pour to rest
{
  const basin = (x, y, z) => y < 0 || ((x < 0 || x >= 20 || z < 0 || z >= 20) && y < 10);
  const layer = new FlowLayer(basin, { mode: 'volume' });
  for (let y = 0; y < 8; y++) for (let z = 8; z < 12; z++) for (let x = 8; x < 12; x++) layer.set(x, y, z, 1);
  const beforeBits = f64Bits(layer.stats.amount);
  const rounds = runFlow(layer, 2000);
  flowTests.volumeBasinPour = { beforeBits, rounds, ...snapFlow(layer) };
}

// 1b. Volume lake laid at rest with FlowLayer.rest(depth)
{
  const basin = (x, y, z) => y < 0 || ((x < 0 || x >= 20 || z < 0 || z >= 20) && y < 10);
  const layer = new FlowLayer(basin, { mode: 'volume' });
  for (let y = 0; y < 6; y++) for (let z = 0; z < 20; z++) for (let x = 0; x < 20; x++) layer.place(x, y, z, FlowLayer.rest(5 - y));
  for (let z = 0; z < 20; z++) for (let x = 0; x < 20; x++) layer.wake(x, 5, z);
  const rounds = runFlow(layer, 2000);
  flowTests.volumeLakeRest = { rounds, ...snapFlow(layer) };
}

// 1c. Source model flat spread + dry + waterfall ledge (FALLING)
{
  const solid = (x, y) => y < 0 || (x < 0 && y < 5);
  const layer = new FlowLayer(solid, { mode: 'source' });
  layer.set(10, 0, 10, 1, true);
  const spreadRounds = runFlow(layer, 2000);
  const spreadSnap = snapFlow(layer);
  layer.set(10, 0, 10, 0);
  const dryRounds = runFlow(layer, 2000);
  const drySnap = snapFlow(layer);
  layer.set(-1, 5, 0, 1, true);
  const fallRounds = runFlow(layer, 2000);
  const fallSnap = snapFlow(layer);
  flowTests.sourceFlatDryAndLedge = {
    spreadRounds,
    spread: spreadSnap,
    dryRounds,
    dry: drySnap,
    fallRounds,
    fall: fallSnap,
  };
}

// 1d. Forget wall breach (both volume and source)
{
  const out = {};
  for (const mode of ['volume', 'source']) {
    let breached = false;
    const solid = (x, y, z) => {
      if (y < 0) return true;
      if (x < 0 || x >= 16 || z < 0 || z >= 8) return y < 6;
      if (x === 6 && y < 6 && !(breached && z >= 3 && z < 5 && y < 2)) return true;
      return false;
    };
    const layer = new FlowLayer(solid, { mode });
    for (let y = 0; y < 3; y++)
      for (let z = 0; z < 8; z++)
        for (let x = 0; x < 6; x++)
          layer.place(x, y, z, mode === 'source' ? 1 : FlowLayer.rest(2 - y), mode === 'source');
    for (let y = 0; y < 3; y++) for (let z = 0; z < 8; z++) layer.wake(5, y, z);
    runFlow(layer, 20);
    const beforeBreach = snapFlow(layer);
    breached = true;
    for (let y = 0; y < 2; y++) for (let z = 3; z < 5; z++) layer.forget(6, y, z);
    runFlow(layer, 80);
    const afterBreach = snapFlow(layer);
    out[mode] = { beforeBreach, afterBreach };
  }
  flowTests.forgetWallBreach = out;
}

// 1e. Finite cell budget determinism (volume + source)
{
  const basin = (x, y, z) => y < 0 || ((x < 0 || x >= 12 || z < 0 || z >= 12) && y < 8);
  const vLayer = new FlowLayer(basin, { mode: 'volume' });
  for (let y = 0; y < 4; y++) for (let z = 4; z < 8; z++) for (let x = 4; x < 8; x++) vLayer.set(x, y, z, 1);
  const vCheckpoints = [];
  for (let r = 1; r <= 40; r++) {
    vLayer.step(37);
    if (r === 1 || r === 5 || r === 15 || r === 40) vCheckpoints.push({ round: r, ...snapFlow(vLayer) });
  }

  const ledge = (x, y) => y < 0 || (x < 0 && y < 5);
  const sLayer = new FlowLayer(ledge, { mode: 'source' });
  sLayer.set(-1, 5, 0, 1, true);
  const sCheckpoints = [];
  for (let r = 1; r <= 40; r++) {
    sLayer.step(29);
    if (r === 1 || r === 5 || r === 15 || r === 40) sCheckpoints.push({ round: r, ...snapFlow(sLayer) });
  }
  flowTests.budgeted = { volume: vCheckpoints, source: sCheckpoints };
}

// ---------------------------------------------------------------------------
// 2. All 5 scenes from tests/water-bench.mjs (lake, breach, river, crater, spring)
// ---------------------------------------------------------------------------
const cell = 0.08;
const c = (m) => Math.round(m / cell);

const BENCH_SCENES = {
  lake: {
    rounds: 20,
    build: () => {
      const W = c(50), D = c(1);
      return {
        solid: (x, y, z) => y < 0 || ((x < 0 || x >= W || z < 0 || z >= W) && y < D + 4),
        lake: [[0, 0, 0], [W, D, W]],
        wake: (layer) => {
          for (let z = 0; z < W; z++) for (let x = 0; x < W; x++) layer.wake(x, D - 1, z);
        },
      };
    },
  },
  breach: {
    rounds: 40,
    build: () => {
      const W = c(20), D = c(1), out = c(20), b0 = (W >> 1) - (c(1) >> 1), b1 = b0 + c(1);
      return {
        solid: (x, y, z) => {
          if (z < -c(10) || z >= W + c(10) || x < 0 || x >= W + 1 + out) return y < D + 4;
          if (x < W) return y < 0 || ((z < 0 || z >= W) && y < D + 4);
          if (x === W) return y < 0 || (y < D + 4 && !(z >= b0 && z < b1));
          return y < -D;
        },
        lake: [[0, 0, 0], [W, D, W]],
        breach: [W, -D, b0, b1],
        far: (x) => (x - W) * cell,
      };
    },
  },
  river: {
    rounds: 80,
    build: () => {
      const L = c(20), half = c(1), top = (x) => Math.floor((L - x) * 0.1);
      return {
        solid: (x, y, z) =>
          x < 0 || x >= L + c(2)
            ? y < top(0) + 8
            : y < (x >= L ? 0 : top(x)) || (Math.abs(z) > half && y < top(Math.min(x, L)) + 8),
        sources: [...Array(4).keys()].flatMap((x) =>
          [...Array(2 * half + 1).keys()].map((k) => [x, top(x), k - half])
        ),
        far: (x) => x * cell,
        goal: L - 4,
      };
    },
  },
  crater: {
    rounds: 40,
    build: () => {
      const W = c(8), D = c(1), R = c(2), C = [c(12), 0, c(4)];
      return {
        solid: (x, y, z) => {
          if (x < 0 || z < -c(6) || x >= c(18) || z >= c(14)) return y < D + 4;
          if (x < W && z >= 0 && z < W) return y < 0;
          if (x === W && z >= 0 && z < W) return y < 0;
          if (x < W && (z === -1 || z === W)) return y < D + 4;
          const d = (x - C[0]) ** 2 + y * y + (z - C[2]) ** 2;
          return y < 0 && d > R * R;
        },
        lake: [[0, 0, 0], [W, D, W]],
        opened: true,
        crater: (x, y, z) => y < 0 && (x - C[0]) ** 2 + y * y + (z - C[2]) ** 2 <= R * R,
      };
    },
  },
  spring: {
    rounds: 80,
    build: () => {
      const H = c(30), step = 3, wide = 5, R = Math.ceil(H / step) * wide;
      const top = (x, z) => H - step * Math.floor(Math.hypot(x, z) / wide);
      return {
        solid: (x, y, z) => (Math.abs(x) > R + 4 || Math.abs(z) > R + 4 ? y < H + 8 : y < Math.max(0, top(x, z))),
        sources: [[0, H, 0]],
        far: (x, y, z) => Math.hypot(x, z) * cell,
        goal: R - wide,
      };
    },
  },
};

const benchScenes = [];
for (const [name, entry] of Object.entries(BENCH_SCENES)) {
  for (const mode of ['volume', 'source']) {
    const s = entry.build();
    const layer = new FlowLayer(s.solid, { mode, cell });
    if (s.lake) {
      const [[x0, y0, z0], [x1, y1, z1]] = s.lake;
      for (let y = y0; y < y1; y++)
        for (let z = z0; z < z1; z++)
          for (let x = x0; x < x1; x++)
            layer.place(x, y, z, mode === 'source' ? 1 : FlowLayer.rest(y1 - 1 - y), mode === 'source');
    }
    if (s.breach || s.opened) {
      for (const [x, y, z] of layer.cells()) if (x >= s.lake[1][0] - 2) layer.wake(x, y, z);
    }
    s.wake?.(layer);
    for (const p of s.sources ?? []) {
      if (mode === 'source') layer.set(p[0], p[1], p[2], 1, true);
      else layer.set(p[0], p[1], p[2], 1);
    }
    const beforeBits = f64Bits(layer.stats.amount);
    let activeMost = 0;
    let rest = null;
    let reached = null;
    let far = 0;
    let poured = 0;
    let r = 0;
    for (; r < entry.rounds; r++) {
      if (mode === 'volume') {
        for (const p of s.sources ?? []) {
          if (layer.get(p[0], p[1], p[2]) < 1) {
            poured += 1 - layer.get(p[0], p[1], p[2]);
            layer.set(p[0], p[1], p[2], 1);
          }
        }
      }
      if (layer.active.size > activeMost) activeMost = layer.active.size;
      layer.step(Infinity);
      if (!layer.active.size && rest === null) rest = r + 1;
      if (s.far && (r % 20 === 19 || !layer.active.size)) {
        for (const [x, y, z] of layer.cells()) {
          const d = s.far(x, y, z);
          if (d > far) far = d;
        }
        if (s.goal !== undefined && reached === null && far >= s.goal * cell) reached = r + 1;
      }
      if (rest !== null) break;
    }
    let swinging = 0;
    if (rest !== null) {
      for (const [x, y, z] of layer.cells()) layer.wake(x, y, z);
      const changed0 = layer.stats.changed;
      for (let k = 0; k < 10 && layer.active.size; k++) layer.step(Infinity);
      swinging = layer.stats.changed - changed0;
    }
    let craterInsideBits = null;
    if (s.crater) {
      let inside = 0;
      for (const [x, y, z, a] of layer.cells()) if (s.crater(x, y, z)) inside += a;
      craterInsideBits = f64Bits(inside);
    }
    benchScenes.push({
      scene: name,
      mode,
      maxRounds: entry.rounds,
      roundsRun: r,
      rest,
      beforeBits,
      pouredBits: f64Bits(poured),
      activeMost,
      reached,
      farBits: s.far ? f64Bits(far) : null,
      craterInsideBits,
      swinging,
      snap: snapFlow(layer),
    });
  }
}

// Also finite-budget breach in volume mode (deterministic cell budget, never ms)
let breachBudgeted;
{
  const s = BENCH_SCENES.breach.build();
  const layer = new FlowLayer(s.solid, { mode: 'volume', cell });
  const [[x0, y0, z0], [x1, y1, z1]] = s.lake;
  for (let y = y0; y < y1; y++)
    for (let z = z0; z < z1; z++)
      for (let x = x0; x < x1; x++)
        layer.place(x, y, z, FlowLayer.rest(y1 - 1 - y), false);
  for (const [x, y, z] of layer.cells()) if (x >= s.lake[1][0] - 2) layer.wake(x, y, z);
  for (let r = 0; r < 25; r++) layer.step(4000);
  breachBudgeted = { rounds: 25, budget: 4000, snap: snapFlow(layer) };
}

// ---------------------------------------------------------------------------
// 3. Fountain (--scenes=fontaine from tests/water-bench.mjs, ShallowWater.flow)
// ---------------------------------------------------------------------------
function hashShallowColumns(w) {
  const cols = [...w.columns()];
  cols.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let h = FNV_OFFSET;
  for (const [x, z, , d] of cols) {
    h = fnvUpdateI32(h, x);
    h = fnvUpdateI32(h, z);
    h = fnvUpdateF64(h, d);
  }
  return { count: cols.length, hash: h.toString(16).padStart(16, '0') };
}

const fountain = (() => {
  const P = c(1), D = c(0.24);
  const ground = (x, z) => (x >= 0 && x < P && z >= 0 && z < P ? 0 : D);
  const w = new ShallowWater(ground, { cell, damping: 0.8 });
  const perL = 1 / 1000 / cell ** 3;
  w.flow(P >> 1, P >> 1, 4 * perL);
  w.flow(0, 0, -1 * perL);
  let tilesMost = 0;
  for (let steps = 0; steps < 3600; steps++) {
    w.step(1 / 60);
    if (w.active.size > tilesMost) tilesMost = w.active.size;
  }
  let poolCells = 0;
  for (let z = 0; z < P; z++) for (let x = 0; x < P; x++) poolCells += w.depth(x, z);
  const activePhase = {
    tilesMost,
    awakeTiles: w.active.size,
    amountBits: f64Bits(w.stats.amount),
    pouredBits: f64Bits(w.stats.poured),
    drainedBits: f64Bits(w.stats.drained),
    poolCellsBits: f64Bits(poolCells),
    ...hashShallowColumns(w),
  };
  w.flow(P >> 1, P >> 1, null);
  w.flow(0, 0, null);
  let restStep = null;
  for (let s = 0; s < 3600 && restStep === null; s++) {
    w.step(1 / 60);
    if (!w.active.size) restStep = s + 1;
  }
  const restPhase = {
    restStep,
    awakeTiles: w.active.size,
    amountBits: f64Bits(w.stats.amount),
    pouredBits: f64Bits(w.stats.poured),
    drainedBits: f64Bits(w.stats.drained),
    ...hashShallowColumns(w),
  };
  return { cell, P, D, activePhase, restPhase };
})();

const payload = {
  format: 'flow-golden/1',
  cell,
  flowTests,
  benchScenes,
  breachBudgeted,
  fountain,
};

mkdirSync(path.dirname(OUT), { recursive: true });
const raw = Buffer.from(JSON.stringify(payload, null, 2) + '\n', 'utf8');
const gz = gzipSync(raw, { level: 9, mtime: 0 });
writeFileSync(OUT, gz);
console.log(`Wrote ${OUT} (${raw.length} B raw, ${gz.length} B gz)`);
console.log(`  benchScenes: ${benchScenes.length}, fountain restStep=${fountain.restPhase.restStep}`);
