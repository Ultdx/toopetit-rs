// The oracle's fracture into blocks (`physics/fracture.ts`, phase 33.3 and session 87), no physics, no world stepped, no clock: the
// golden of `crates/tp-physics/tests/fracture_oracle.rs`.
//   - `draw` (the integer hash of a lattice cell and a seed; not exported: its five lines are copied from `fracture.js` here and
//     checked against the two exports that give it exactly, `subSeeds` (2d - 1) × 4 and `seedReach` d + 1/2), `edgeFactor`,
//     `nearestSeed` (the first of equals), `subSeeds` and `pieceOf` over grids of inputs, to the bit;
//   - `FractureJob` on volumes built here from closed-form recipes (the port's test rebuilds them and checks their bricks first): the
//     warm-up wall of `VoxelWorld.warmJobs` (voxel-world.ts ~6958), the slab with a hole and a rib of `tests/fracture.test.mjs` with
//     its five plans (whole, a reach, a mask, rough, two levels), a concrete wall, a running-bond brick wall with and without its
//     construction bricks (`FractureJob.unit`), a glass pane and a wooden block (no `fracture` matter in the oracle: glass shatters,
//     wood splinters; there for the job's whole and coarse paths), a narrow pier cut across (its island seeds in full). Each job is
//     stepped by count (`step(7)` until done, then again with `step(1e9)`: the same output, else the script throws). Dumped: its seeds
//     (`fractureSeeds`), second-level seeds, each seed's rough reach, `planBox`, every piece (key, count, mass, its bricks by key with
//     FNV-1a 64 of their cells or `u<m>` for 4 096 cells of one matter, `pieceVolume`'s corner and size), its writes (key, cells that
//     leave and that stay, the brick after), its island seeds (their count as given, `faceAt`, the count of distinct cells and FNV-1a
//     of their sorted list), `coreParts` of its CORE;
//   - the plans `VoxelWorld.fractureBody` builds (voxel-world.ts ~5993) for a blast in concrete and in brick, a body broken whole (and
//     a large one, by whole bricks) and a structure's mask: captured from a world without physics as it queues the job, never stepped
//     (its seed formula, its numbers from the matter's `fracture`); their jobs are then run here on the same recipes;
//   - the 26 feet of a piece that flies (`VoxelWorld.takeOff`, called on a stub: no world) for three volumes.
// Infinite numbers are written "Infinity". Plan seeds are int32 (the port's are their u32 bits).
//   node tools/oracle/dump_fracture.mjs [out.json]
import { writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/fracture/fracture-golden.json', import.meta.url));
const F = await imp('src/engine/physics/fracture.js');
const { SparseVolume, brickKey } = await imp('src/engine/voxel/volume.js');
const { materials } = await imp('src/engine/voxel/materials.js');
const { VoxelWorld, VoxelObject } = await imp('src/engine/world/voxel-world.js');

const index = (id) => materials.findIndex((m) => m?.id === id);
const CONCRETE = index('concrete'),
  BRICK = index('brick'),
  GLASS = index('glass'),
  WOOD = index('wood');
const DENSITY = new Float64Array(256);
materials.forEach((m, i) => (DENSITY[i] = m?.density ?? 0));

// (`draw`, fracture.ts:117, copied from the compiled module and checked below)
const src = readFileSync(oracle + 'src/engine/physics/fracture.js', 'utf8'),
  body = src.match(/function draw\(i, j, k, seed\) \{([\s\S]*?)\n\}/);
if (!body) throw Error('draw not found in fracture.js');
const draw = new Function('i', 'j', 'k', 'seed', body[1]);

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
// (a brick's signature: `u<m>` for 4 096 cells of one matter, whichever way it is kept; else FNV-1a 64 of its cells)
const sig = (cells) => {
  if (typeof cells === 'number') return 'u' + cells;
  const m = cells[0];
  if (m && cells.every((c) => c === m)) return 'u' + m;
  return fnv(cells);
};
const keyed = (list) => list.sort((a, b) => a[0] - b[0]);

// The volumes: [dims, cell(x, y, z) → matter]. A brick of 4 096 cells of one matter is uniform, any other with matter detailed (cells
// out of the dims are air); the port's test builds them the same way.
const RECIPES = {
  // (VoxelWorld.warmJobs: 6 × 6 × 2 bricks, a checkerboard of uniform brick and of brick with two rows of mortar)
  'warm-wall': [[96, 96, 32], (x, y, z) => (((x >> 4) + (y >> 4) + (z >> 4)) & 1 ? ((y & 15) % 8 < 1 ? CONCRETE : BRICK) : BRICK)],
  // (fracture.test.mjs: a slab with a hole and a rib, two matters, dims not whole bricks)
  slab: [[330, 80, 200], (x, y, z) => (y < 16 ? ((x - 150) ** 2 + (z - 90) ** 2 < 900 ? 0 : CONCRETE) : x >= 100 && x < 118 && y < 70 ? BRICK : 0)],
  'concrete-wall': [[320, 240, 24], () => CONCRETE],
  // (bricks of 23 × 7 cells, joints of mortar one cell wide, each course shifted by 12)
  'brick-wall': [[288, 192, 16], (x, y) => (y % 8 === 7 || (x + ((y >> 3) & 1) * 12) % 24 === 23 ? CONCRETE : BRICK)],
  'glass-pane': [[160, 128, 2], () => GLASS],
  'wood-block': [[64, 64, 64], () => WOOD],
  'concrete-slab': [[160, 16, 160], () => CONCRETE],
  'concrete-slab-large': [[640, 16, 640], () => CONCRETE],
  pier: [[16, 64, 16], () => BRICK],
  // (the pieces that fly: their feet)
  'block-uniform': [[32, 16, 48], () => CONCRETE],
  ball: [[48, 48, 48], (x, y, z) => ((x + 0.5 - 24) ** 2 + (y + 0.5 - 24) ** 2 + (z + 0.5 - 24) ** 2 <= 400 ? CONCRETE : 0)],
  wedge: [[48, 32, 32], (x, y) => (y <= x * 0.5 + 4 ? BRICK : 0)],
};
// (the construction brick of a cell of the brick wall: its centre and an id, `FractureJob.unit`; mortar is read cell by cell)
const runningBond = (x, y, z, m, o) => {
  if (m !== BRICK) return false;
  const c = y >> 3,
    off = (c & 1) * 12,
    u = Math.floor((x + off) / 24);
  (o[0] = u * 24 - off + 11.5), (o[1] = c * 8 + 3.5), (o[2] = 8), (o[3] = c * 4096 + u + 1);
  return true;
};
const build = (name) => {
  const [dims, cell] = RECIPES[name],
    nb = dims.map((d) => Math.ceil(d / 16)),
    bricks = [],
    uniform = [];
  let count = 0;
  for (let bz = 0; bz < nb[2]; bz++)
    for (let by = 0; by < nb[1]; by++)
      for (let bx = 0; bx < nb[0]; bx++) {
        const c = new Uint8Array(4096);
        let n = 0;
        for (let i = 0; i < 4096; i++) {
          const x = bx * 16 + (i & 15),
            y = by * 16 + ((i >> 4) & 15),
            z = bz * 16 + (i >> 8);
          if (x >= dims[0] || y >= dims[1] || z >= dims[2]) continue;
          const m = cell(x, y, z);
          if (m) (c[i] = m), n++;
        }
        if (!n) continue;
        count += n;
        if (n === 4096 && c.every((v) => v === c[0])) uniform.push([brickKey(bx, by, bz), c[0]]);
        else bricks.push([brickKey(bx, by, bz), c]);
      }
  return SparseVolume.fromBricks(dims, bricks, count, uniform);
};
const bricksOf = (v) => keyed([...[...v.bricks].map(([k, c]) => [k, sig(c)]), ...[...v.uniform].filter(([, m]) => m).map(([k, m]) => [k, 'u' + m])]);
const planOut = (p) => {
  const o = { ...p };
  delete o.density;
  if (o.mask) o.mask = { n: [...o.mask.n], cells: [...o.mask.cells] };
  return o;
};

// The job of a plan on a volume, stepped by count: its canonical output.
const run = (name, plan, most, unit) => {
  const v = build(name),
    job = new F.FractureJob(v, { ...plan, density: DENSITY });
  if (unit) job.unit = unit;
  let steps = 0;
  while (!job.done) {
    job.step(most);
    if (++steps > 1e6) throw Error('job never done');
  }
  if (job.failed) throw Error(name + ': job failed');
  const pieces = [...job.pieces].map(([key, p]) => {
    const pv = F.pieceVolume(p);
    return { key, count: p.count, mass: p.mass, lo: pv.lo, dims: pv.dims, bricks: keyed([...p.bricks.map(([k, c]) => [k, sig(c)]), ...p.uniform.map(([k, m]) => [k, 'u' + m])]) };
  });
  const writes = keyed(job.writes.map((w) => [w[0], w[3], w[5], w[5] ? sig(w[1]) : null]));
  const trip = [];
  for (let i = 0; i < job.islandSeeds.length; i += 3) trip.push([job.islandSeeds[i], job.islandSeeds[i + 1], job.islandSeeds[i + 2]]);
  trip.sort((a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0]);
  // (a cell on a brick's edge may be given once a face: the list as given, and its distinct cells)
  const uniq = trip.filter((t, i) => i === 0 || t[0] !== trip[i - 1][0] || t[1] !== trip[i - 1][1] || t[2] !== trip[i - 1][2]);
  const core = job.pieces.get(F.CORE);
  return {
    seeds: [...job.seeds],
    pieceOrder: [...job.pieces.keys()],
    pieces: pieces.sort((a, b) => a.key - b.key),
    cells: job.cells,
    writes,
    mass: job.writes.reduce((t, w) => t + w[4], 0),
    islands: { count: trip.length, faceAt: job.faceAt / 3, hash: fnv(new Uint8Array(new Int32Array(trip.flat()).buffer)), unique: uniq.length, uniqueHash: fnv(new Uint8Array(new Int32Array(uniq.flat()).buffer)), ...(name === 'pier' ? { list: uniq } : {}) },
    coreParts: core
      ? F.coreParts(core, DENSITY)
          .map((q) => ({ count: q.count, mass: q.mass, bricks: keyed([...q.bricks.map(([k, c]) => [k, sig(c)]), ...q.uniform.map(([k, m]) => [k, 'u' + m])]) }))
          .sort((a, b) => a.bricks[0][0] - b.bricks[0][0])
      : null,
  };
};
const cases = [];
const job = (name, volume, plan, unit = null) => {
  const a = run(volume, plan, 7, unit),
    b = run(volume, plan, 1e9, unit);
  if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(name + ': the job depends on its budget');
  const seeds = F.fractureSeeds(build(volume), plan),
    subs = F.subSeeds(plan, seeds);
  if (JSON.stringify([...seeds]) !== JSON.stringify(a.seeds)) throw Error(name + ': seeds');
  const reach1 = [];
  for (let s = 0; s < seeds.length / 3; s++) reach1.push(F.seedReach(plan, s));
  cases.push({ name, volume, plan: planOut(plan), unit: unit ? 'running-bond' : null, subs: subs && subs.map((s) => s && [...s]), seedReach: reach1, box: F.planBox(plan), ...a });
  console.log(name, (a.seeds.length / 3) + ' seeds', a.pieces.length + ' pieces', a.cells + ' cells', a.islands.count + ' island seeds');
};

// --- draw, to the bit (checked against subSeeds and seedReach) ---
const SEEDS = [0, 1, 5, 77, -1, -5, 2147483647, -2147483648, 0x632be5ab];
const IJK = [-1000, -17, -1, 0, 1, 2, 7, 13, 63, 1023, 65535];
const drawList = [];
for (const seed of SEEDS)
  for (const i of IJK)
    for (const j of [-1, 0, 2, 7, 1023])
      for (const k of [0, 1, 2, 13, -3]) drawList.push([i, j, k, seed, draw(i, j, k, seed)]);
for (const seed of SEEDS) {
  // (subSeeds: no seed moved, spacing 4: (2 d - 1) × 4 = 8 d - 4, exact)
  const subs = F.subSeeds({ point: [0, 0, 0], reach: 1, spacing: 4, split: 3, seed: seed - 23 }, new Float64Array(3 * 4));
  for (let s = 0; s < 4; s++) for (let t = 0; t < 3; t++) for (let a = 0; a < 3; a++) if ((subs[s][3 * t + a] + 4) / 8 !== draw(s, t, a, seed)) throw Error('draw differs from subSeeds');
  for (let s = 0; s < 40; s++) if (F.seedReach({ reach: 1, rough: 1, seed: seed - 5 }, s) - 0.5 !== draw(s, 7, 13, seed)) throw Error('draw differs from seedReach');
}
// --- edgeFactor ---
const edgeList = [];
for (const seed of [0, 77, -5, 2147483647])
  for (const x of [-5.5, 0.5, 3.5, 13.5, 27.5, 28.5, 55.5, 100.5, 333.5])
    for (const y of [0.5, 14.5, 27.5, 41.5, 160.5])
      for (const z of [0.5, 2.5, 29.5, 57.5]) edgeList.push([x, y, z, seed, F.edgeFactor(x, y, z, seed)]);
// --- nearestSeed: ties to the first ---
const tieSeeds = [0, 0, 0, 10, 0, 0, 0, 0, 0, 5, 0, 0, 5, 5, 5, 20, 3, -4, 5, 0, 0];
const nearestList = [];
for (let x = -2; x <= 22; x += 0.5) for (const y of [-1, 0, 2.5, 5]) for (const z of [-4, 0, 5]) nearestList.push([x, y, z, F.nearestSeed(new Float64Array(tieSeeds), x, y, z)]);
// --- subSeeds and pieceOf ---
const subPlan = { point: [40, 40, 8], reach: 60, fine: 60, spacing: 20, most: 12, seed: -77, split: 3, splitReach: 30 },
  subVolume = build('warm-wall'),
  subSeedList = F.fractureSeeds(subVolume, subPlan),
  subList = F.subSeeds(subPlan, subSeedList),
  pieceList = [];
for (let x = 0.5; x < 96; x += 7) for (let y = 0.5; y < 96; y += 9) for (const z of [0.5, 8.5, 31.5]) {
  const j = F.nearestSeed(subSeedList, x, y, z);
  pieceList.push([j, x, y, z, F.pieceOf(subList, j, x, y, z)]);
}

// --- jobs on the recipes ---
const warm = { point: [48, 48, 16], reach: 36, fine: 36, spacing: 20, most: 16, rough: 0.3, core: 20 };
job('warm-wall-seed-1', 'warm-wall', { ...warm, seed: 1 });
job('warm-wall-seed-2', 'warm-wall', { ...warm, seed: 2 });
job('warm-wall-split', 'warm-wall', { ...warm, seed: 3, split: 3, splitReach: 18 });
// (the seed's wrap: `seed + n` as int32 in the oracle, u32 bits in the port)
job('warm-wall-seed-max', 'warm-wall', { ...warm, seed: 2147483647, split: 3, splitReach: 18 });
job('warm-wall-seed-minus-1', 'warm-wall', { ...warm, seed: -1, split: 3, splitReach: 18 });
// (the five plans of fracture.test.mjs)
const lattice = [11, 3, 7],
  drawn = new Uint8Array(11 * 3 * 7).map((_, i) => ((Math.imul(i + 3, 2654435761) >>> 0) % 3 === 0 ? 1 : 0));
for (const [reach, rough, split] of [[Infinity, 0], [95, 0], [180, 0], [95, 0.4], [95, 0.4, 3]]) {
  const plan = { point: [160, 8, 100], reach, fine: 60, spacing: 35, most: 24, seed: 77, ...(reach === 180 ? { mask: { n: lattice, cells: drawn } } : {}), ...(rough ? { rough } : {}), ...(split ? { split, splitReach: 60 } : {}) };
  job(`slab-${reach}${reach === 180 ? '-mask' : ''}${rough ? '-rough' : ''}${split ? '-split' : ''}`, 'slab', plan);
}
job('pier', 'pier', { point: [8, 32, 8], reach: 14, fine: 14, spacing: 16, most: 4, seed: 3 });
job('glass-pane-whole', 'glass-pane', { point: [80, 64, 1], reach: Infinity, fine: 30, spacing: 20, most: 48, seed: 9 });
job('wood-block-coarse', 'wood-block', { point: [32, 32, 32], reach: Infinity, fine: 50, spacing: 30, most: 12, seed: 5, coarse: true });

// --- the plans the world makes (fractureBody), captured as it queues them; their jobs run above's way ---
const worldPlans = [];
const capture = (name, volume, mode, local, blast, energy) => {
  const [dims] = RECIPES[volume],
    m = RECIPES[volume][1](0, 0, 0),
    o = new VoxelObject(name, name, dims, [0, 0, 0], () => m, mode, m),
    w = new VoxelWorld([o]);
  o.materialize();
  const ok = w.fractureBody(o, local, energy, blast && { center: o.toWorld(local), force: blast.force, reach: blast.reach, ...(blast.core ? { core: blast.core } : {}), ...(blast.mask ? { mask: blast.mask } : {}) });
  if (!ok) throw Error(name + ': not broken');
  const plan = w.fractures.at(-1).job.plan;
  worldPlans.push({ name, volume, mode, local, blast: blast && { reach: blast.reach, core: blast.core ?? null, force: blast.force, mask: !!blast.mask }, energy, worldSeed: w.seed, tick: w.tick, plan: planOut(plan) });
  job('world-' + name, volume, { ...planOut(plan), ...(plan.mask ? { mask: plan.mask } : {}) });
  return plan;
};
// (a blast of radius r in a matter with `fracture`: reach r × its reach, core r × its core, as `explode` asks, voxel-world.ts ~3500)
const fr = (id) => materials[index(id)].fracture;
capture('blast-concrete', 'concrete-wall', 'STATIC', [1.6, 1.2, 0.0], { force: 15, reach: 0.5 * fr('concrete').reach, core: 0.5 * fr('concrete').core });
{
  const plan = capture('blast-brick', 'brick-wall', 'STATIC', [1.44, 0.96, 0.08], { force: 15, reach: 0.4 * fr('brick').reach, core: 0.4 * fr('brick').core });
  // (the same blast, the wall's construction bricks given: each goes whole with its centre's piece, `FractureJob.unit`)
  job('world-blast-brick-units', 'brick-wall', planOut(plan), runningBond);
}
capture('whole-concrete', 'concrete-slab', 'RIGID', [0.4, 0.08, 0.5], null, 4e5);
capture('whole-concrete-coarse', 'concrete-slab-large', 'RIGID', [3.2, 0.08, 2.5], null, 4e6);
// (a structure's wave: the cells of a lattice of 32 voxels that give way, `STRUCT_PUSH` 0.5, its reach the wave's radius and 0.87 of a cell)
{
  const n = [9, 6, 1],
    cells = new Uint8Array(9 * 6).map((_, i) => (i % 9 >= 3 && i % 9 < 6 && Math.floor(i / 9) < 3 ? 1 : 0));
  capture('mask-brick', 'brick-wall', 'STATIC', [1.44, 0.48, 0.08], { force: 0.5, reach: (64 + 32 * 0.87) * 0.01, mask: { n, cells } });
  // (the port's plan of a structure's wave (world.rs ~2027): `coarse` with a mask, which the oracle's job never honours (coarse needs an
  // infinite reach and no mask): read cell by cell here)
  job('mask-brick-coarse', 'brick-wall', { point: [144, 48, 8], reach: 64 + 32, fine: 32, spacing: 32, most: 16, seed: 11, coarse: true, mask: { n, cells }, rough: 0.2 });
}

// --- the feet of a piece that flies (takeOff on a stub) ---
const feet = [];
for (const name of ['block-uniform', 'ball', 'wedge']) {
  const v = build(name),
    o = { volume: v, dims: RECIPES[name][0], angularVelocity: [0, 0, 0] },
    stub = { tick: 0, seed: 0, nextId: 1, flying: [], stats: {} };
  VoxelWorld.prototype.takeOff.call(stub, o, { mode: 'STATIC' });
  feet.push({ name, volume: name, centre: o.dims.map((d) => d * 0.005), feet: [...o.ballistic.feet] });
}

const volumes = {};
for (const name of Object.keys(RECIPES)) volumes[name] = { dims: RECIPES[name][0], bricks: bricksOf(build(name)) };
const golden = {
  oracle: '5accab5',
  matters: Object.fromEntries(['concrete', 'brick', 'glass', 'wood'].map((id) => [id, { index: index(id), density: DENSITY[index(id)], fracture: materials[index(id)].fracture ?? null }])),
  draw: drawList,
  edgeFactor: edgeList,
  nearest: { seeds: tieSeeds, points: nearestList },
  subSeeds: { plan: subPlan, volume: 'warm-wall', seeds: [...subSeedList], subs: subList.map((s) => s && [...s]), pieceOf: pieceList },
  volumes,
  cases,
  worldPlans,
  feet,
};
const text = JSON.stringify(golden, (k, v) => (v === Infinity ? 'Infinity' : v === -Infinity ? '-Infinity' : v));
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, text);
console.log('wrote', out, (text.length / 1024).toFixed(0) + ' KB');
