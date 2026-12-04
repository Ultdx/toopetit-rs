// The oracle's granular matter on its streamed terrain (`granular.ts`'s `TerrainSpace`: columns, bedrock under the floor, static objects
// read as matter, `collapse`), without physics, as JSON for `crates/tp-world/tests/granular_oracle.rs`. Each case builds a world from its
// scene (`buildWorld`, a flat relief of 60 voxels, columns streamed `all` within 1 m of its focus), digs its boxes cell by cell
// through the columns' `setVoxel` (y outermost, then z, then x, in terrain voxels; a cell already air is no edit), then steps the sand
// alone, `Granular.step(1/60, { killY: -2 })` and `world.tick++` (no Rapier: no body), until nothing is queued nor flies. Dumped: the
// scene, the columns loaded (key, base, dims, bricks at step 0: FNV-1a 64 of their cells, `u<m>` uniform), at checkpoints and at rest
// the bricks changed since step 0 (`'0'` gone) and the counts by matter over all loaded columns, the static objects' counts and bricks,
// the grains in flight, the stats, and each step's queues (urgent, active), grains in flight, moved, deposited, lost, spawns, grains waiting
// for a plan (`due`: MARCHES spent).
// Cases: the oracle's own sand pit (`granular.test.mjs`, a 24 x 24 pit 30 deep across four columns), the same pit around a steel post
// standing in the sand (static matter the sand slides against, never into), a grass roof 1.4 m wide over a cavity (this relief's columns are grass through, `surface`; what crumbles lands as soil) (wider than
// `span`, 120: it comes down at once, `collapse`, pieces of `pieceSide`). The clock (`performance.now`) is frozen during the granular
// steps: only the counted budgets bind. Run twice: the same bytes.
//   node tools/oracle/dump_granular_terrain.mjs [out.json]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/granular/granular-terrain-golden.json', import.meta.url));
const { buildWorld } = await imp('src/engine/world/scene.js');
const { materials } = await imp('src/engine/voxel/materials.js');

const realNow = performance.now.bind(performance);
const frozen = (fn) => {
  performance.now = () => 0;
  try {
    if (performance.now() !== 0) throw Error('the clock is not frozen');
    return fn();
  } finally {
    performance.now = realNow;
  }
};
const FNV0 = 0xcbf29ce484222325n;
const fnv = (cells) => {
  let h = FNV0;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bricksOf = (o) => {
  const v = o.materialize(),
    keys = [...v.bricks.keys(), ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k)].sort((a, b) => a - b);
  return keys.map((k) => [k, v.uniformAt(k) ? 'u' + v.uniformAt(k) : fnv(v.cellsToRead(k))]);
};

// (a flat relief: `surface` on top of `material`; a steel marker far away, as the oracle's test scene)
const scene = (material, surface, objects = []) => ({
  format: 'voxel-scene/1',
  seed: 5,
  objects: [{ id: 'marker', generator: { type: 'solid' }, material: 'steel', dims: [2, 2, 2], position: [30, 0, 30], mode: 'STATIC' }, ...objects],
  terrain: { id: 'ground', material, generator: { type: 'terrain', params: { base: 60, amplitude: 0, roughness: 0, surface } }, origin: [0, 0, 0], height: 96, stream: { radius: 1, margin: 0.5 } },
});
const POST = { id: 'post', generator: { type: 'solid' }, material: 'steel', dims: [8, 90, 8], position: [0.6, -0.2, 0.6], mode: 'STATIC' };
const CASES = [
  { name: 'sand-pit', scene: scene('sand', 'sand'), focus: [0.3, 0, 0.3], edits: [[52, 30, 52, 76, 60, 76]] },
  { name: 'sand-pit-post', scene: scene('sand', 'sand', [POST]), focus: [0.3, 0, 0.3], edits: [[52, 30, 52, 76, 60, 76]] },
  { name: 'grass-roof-collapse', scene: scene('soil', 'grass'), focus: [0.7, 0, 0.7], edits: [[40, 30, 40, 180, 54, 180]] },
];
const CHECKPOINTS = new Set([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]);
const MAX_STEPS = 3000;
const results = [];
for (const c of CASES) {
  const w = buildWorld(structuredClone(c.scene));
  w.stream([c.focus], { all: true });
  const columns = w.objects.filter((o) => o.column).sort((a, b) => a.column[0] - b.column[0] || a.column[1] - b.column[1]),
    // (the world's own order, nearest the focus first: the edits are collected column by column in it)
    order = w.objects.filter((o) => o.column).map((o) => o.column),
    statics = w.objects.filter((o) => !o.column && o.mode === 'STATIC'),
    byKey = new Map(columns.map((o) => [o.column[0] + ':' + o.column[1], o])),
    g = w.granular;
  const first = new Map(columns.map((o) => [o.id, new Map(bricksOf(o))]));
  const start = columns.map((o) => ({ key: o.column, yBase: o.yBase ?? 0, dims: o.dims, bricks: bricksOf(o) }));
  let edited = 0;
  for (const [x0, y0, z0, x1, y1, z1] of c.edits)
    for (let y = y0; y < y1; y++)
      for (let z = z0; z < z1; z++)
        for (let x = x0; x < x1; x++) {
          const o = byKey.get((x >> 6) + ':' + (z >> 6));
          if (!o) throw Error('an edit out of the loaded columns');
          edited += o.setVoxel(x & 63, y - (o.yBase ?? 0), z & 63, 0) ? 1 : 0;
        }
  let spawns = 0;
  const spawn0 = g.spawn.bind(g);
  g.spawn = (...a) => (spawns++, spawn0(...a));
  const counts = () => {
    const h = new Float64Array(256);
    for (const o of w.objects.filter((o) => o.column)) o.materialize().histogram().forEach((n, m) => (h[m] += n));
    const out = {};
    h.forEach((n, m) => n && m && (out[materials[m].id] = n));
    return out;
  };
  const inside = (s) => {
    let n = 0;
    const x0 = Math.round(s.position[0] * 100),
      y0 = Math.max(0, Math.round(s.position[1] * 100)),
      z0 = Math.round(s.position[2] * 100);
    for (let x = x0; x < x0 + s.dims[0]; x++)
      for (let z = z0; z < z0 + s.dims[2]; z++) {
        const o = byKey.get((x >> 6) + ':' + (z >> 6));
        if (o) for (let y = y0; y < Math.round(s.position[1] * 100) + s.dims[1]; y++) n += y - (o.yBase ?? 0) < o.dims[1] && o.getVoxel(x & 63, y - (o.yBase ?? 0), z & 63) ? 1 : 0;
      }
    return n;
  };
  const state = (step) => {
    const changed = [];
    for (const o of w.objects.filter((o) => o.column)) {
      const was = first.get(o.id) ?? new Map(),
        now = new Map(bricksOf(o));
      for (const k of [...new Set([...was.keys(), ...now.keys()])].sort((a, b) => a - b)) if (was.get(k) !== now.get(k)) changed.push([o.column, k, now.get(k) ?? '0']);
    }
    return {
      step,
      tick: w.tick,
      counts: counts(),
      changed,
      // (and the terrain's own cells with matter inside each one's block, from y = 0: the sand stays out of a static object's cells)
      statics: statics.map((o) => ({ id: o.id, dims: o.dims, position: o.position, count: o.materialize().count, bricks: bricksOf(o), terrainInside: inside(o) })),
      grains: g.grains.length,
      grainCells: g.grains.reduce((a, x) => a + x.n, 0),
      stats: { ...g.stats },
      spawns,
      columns: w.objects.filter((o) => o.column).length,
    };
  };
  const size = (q) => [...q.values()].reduce((a, s) => a + s.size, 0);
  const states = [state(0)],
    series = [];
  let rest = null;
  for (let i = 1; i <= MAX_STEPS; i++) {
    frozen(() => g.step(1 / 60, { killY: -2 }));
    w.tick++;
    series.push([size(g.urgent), size(g.active), g.grains.length, g.stats.moved, g.stats.deposited, g.stats.lost, spawns, g.grains.filter((x) => x.due !== undefined).length]);
    if (CHECKPOINTS.has(i)) states.push(state(i));
    if (i >= 4 && !g.busy) {
      rest = i;
      break;
    }
  }
  states.push(state(rest ?? MAX_STEPS));
  results.push({ name: c.name, scene: c.scene, focus: c.focus, order, edits: c.edits, edited, start, rest, states, series });
  console.log(c.name, 'columns', columns.length, 'edited', edited, 'rest', rest, JSON.stringify(g.stats), 'spawns', spawns, JSON.stringify(counts()));
}
mkdirSync(dirname(out), { recursive: true });
const text = JSON.stringify({ materials: materials.map((m) => m.id), cases: results });
writeFileSync(out, text);
console.log('wrote', out, text.length, 'bytes');
