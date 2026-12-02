// The oracle's structural integrity lattice (`physics/structure.ts`: `StructureNet.readChunks`, `seats`, `solve`, `needs`, `frees`,
// `wave`), pure: no world stepped, no physics, no clock. Three parts:
//  - `lattices`: lattices set by hand and solved (the generator of the oracle's own `tests/structure.test.mjs:28-60`, seeds 1..30, made
//    before any scene is loaded so its palette has its 37 built-in entries): fill, halves, matter, mass, seats, needs, frees and rules
//    drawn; out: the cells that give way, each cell's state and load, the layer that tipped;
//  - `objects`: the volumes read, as their bricks (`[key, count × 256 + first matter]`, keys ascending: what the lattice reads of a
//    brick): `test-city`'s `wall`, `slab`, `chimney` and `building-a` as the oracle generates them, and `storey`, a small storey made here
//    by boxes (a raised floor of 16 cm, two walls, a floor wider than brick's span, a block on it) whose calibration is not empty;
//  - `cases`: an object cut by boxes of voxels (`set(x, y, z, 0)`; most from `tests/collapse-scenarios.mjs`, its one-pillar,
//    three-pillar, all-pillars, chimney-notch and ground-floor scenarios, in the object's voxels), its lattice read as the world reads
//    it (`readChunks` over all its chunks: each cell's bricks summed in ascending key order), calibrated or not (`calibrations`, sparse: `seats`, then `solve`, `needs`, `frees`
//    on each object intact; the oracle calibrates a regional object only, on its design, the port every object it gives a lattice:
//    `test-city`'s calibrated too, to tell what that changes), solved with `test-city`'s rules (`rulesOfStructure`: strength × 0.17,
//    margin 1.5), its wave (`wave`, 512 cells at most); some go on wave by wave: the bricks of the wave's cells emptied (what
//    `fractureBody` does with a mask: its bricks whole in it), read and solved again, 12 waves at most.
// Typed arrays as base64 of their bytes (little-endian), hashes FNV-1a 64 of their bytes. The golden of `structure_oracle.rs`.
//   node tools/oracle/dump_structure.mjs [out.json]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/structure/structure-golden.json', import.meta.url));
const { SparseVolume } = await imp('src/engine/voxel/volume.js');
const { StructureNet, STRUCT } = await imp('src/engine/physics/structure.js');
const { materials } = await imp('src/engine/voxel/materials.js');

const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
const fnv = (a) => {
  const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let h = 0xcbf29ce484222325n;
  for (const x of bytes) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
// (rules as JSON: the finite strengths and spans only, the others Infinity)
const finite = (a) => [...a].flatMap((v, i) => (v === Infinity ? [] : [[i, v]]));
const rulesJson = (r) => ({ strength: finite(r.strength), span: finite(r.span), density: [...r.density], margin: r.margin ?? 1, rests: !!r.rests, noTip: !!r.noTip });

// ---- 1. Lattices set by hand (tests/structure.test.mjs:28-60, the same draws) ----
const random = (seed) => () => ((seed = (Math.imul(seed, 1664525) + 1013904223) | 0), (seed >>> 0) / 4294967296);
const concrete = materials.findIndex((m) => m.id === 'concrete'),
  brick = materials.findIndex((m) => m.id === 'brick'),
  steel = materials.findIndex((m) => m.id === 'steel'),
  density37 = materials.map((m) => m?.density ?? 0);
const lattices = [];
for (let seed = 1; seed <= 30; seed++) {
  const r = random(seed),
    n = [3 + Math.floor(r() * 6), 2 + Math.floor(r() * 6), 3 + Math.floor(r() * 6)],
    net = new StructureNet(n.map((v) => v * STRUCT)),
    matters = [concrete, brick, steel],
    share = 0.35 + r() * 0.6;
  for (let c = 0; c < net.fill.length; c++) {
    if (r() > share) continue;
    net.fill[c] = r() < 0.2 ? r() * 0.03 : 0.05 + r() * 0.95;
    const lo = r() < 0.15 ? r() * 0.08 : Math.min(1, net.fill[c] * (0.5 + r()));
    (net.half[2 * c] = lo), (net.half[2 * c + 1] = Math.max(0, Math.min(1, 2 * net.fill[c] - lo)));
    for (const h of [net.halfX, net.halfZ]) {
      const a = r() < 0.15 ? r() * 0.03 : Math.min(1, net.fill[c] * (0.5 + r()));
      (h[2 * c] = a), (h[2 * c + 1] = Math.max(0, Math.min(1, 2 * net.fill[c] - a)));
    }
    net.matter[c] = matters[Math.floor(r() * 3)];
    net.mass[c] = net.fill[c] * 32768 * density37[net.matter[c]] * 1e-6 * (1 + 40 * r());
  }
  if (seed % 2) {
    (net.seat = new Uint8Array(net.fill.length)), (net.need = new Float32Array(net.fill.length)), (net.free = new Uint8Array(net.fill.length));
    for (let c = 0; c < net.fill.length; c++) {
      if (r() < 0.15) net.seat[c] = 1;
      if (r() < 0.25) net.free[c] = 1;
      if (r() < 0.2) net.need[c] = r() * 4e5;
    }
  }
  const rules = { strength: materials.map((m) => (m?.fracture ? m.strength * 0.002 * (0.2 + r()) : Infinity)), span: materials.map((m) => (m?.fracture ? 1 + Math.floor(r() * 4) : Infinity)), density: density37, margin: 1 + r(), rests: seed % 3 === 0, budget: seed % 4 ? 0 : 777 };
  const input = { fill: b64(net.fill), half: b64(net.half), halfX: b64(net.halfX), halfZ: b64(net.halfZ), matter: b64(net.matter), mass: b64(net.mass), seat: net.seat ? b64(net.seat) : null, need: net.need ? b64(net.need) : null, free: net.free ? b64(net.free) : null };
  const gives = net.solve(rules);
  lattices.push({ seed, n: net.n, ...input, rules: rulesJson(rules), gives, tipped: net.tipped, state: b64(net.state), load: b64(net.load) });
}
console.log('lattices', lattices.length, 'gave', lattices.reduce((s, l) => s + l.gives.length, 0));

// ---- 2. The objects ----
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const scene = await loadScene('test-city', pathToFileURL(oracle + 'scenes/'));
const world = buildWorld(scene);
const rules = world.rulesOfStructure(),
  density = rules.density;
// (a brick as the lattice reads it: its count × 256 + its first matter; keys ascending)
const tableOf = (v) => {
  const m = new Map();
  for (const [k, u] of v.uniform) if (u) m.set(k, 4096 * 256 + u);
  for (const [k, cells] of v.bricks) {
    const n = v.brickCount(k);
    if (!n) continue;
    let f = 0;
    for (let i = 0; i < 4096 && !f; i++) f = cells[i];
    m.set(k, n * 256 + f);
  }
  return new Map([...m].sort((a, b) => a[0] - b[0]));
};
const pairs = (map) => Int32Array.from([...map].flat());
const copy = (v) => {
  const c = new SparseVolume(v.dims);
  for (const [k, b] of v.bricks) c.bricks.set(k, b.slice());
  for (const [k, u] of v.uniform) c.uniform.set(k, u);
  for (const [k, n] of v.counts) c.counts.set(k, n);
  c.count = v.count;
  return c;
};
// (the storey: boxes [x0, y0, z0, x1, y1, z1, matter], set voxel by voxel, z then y then x)
const STOREY = {
  dims: [640, 192, 64],
  boxes: [
    [0, 16, 0, 640, 32, 64, concrete], // a raised floor of 16 cm: its cells' lower halves empty, nothing stands on them uncalibrated
    [0, 32, 0, 32, 144, 64, brick], // the walls
    [608, 32, 0, 640, 144, 64, brick],
    [0, 144, 0, 640, 160, 64, brick], // the floor, 20 cells: its middle beyond brick's 7 cells of span from either wall
    [288, 160, 0, 352, 192, 64, brick], // a block on its middle
  ],
};
const objects = {};
const volumes = {};
for (const id of ['wall', 'slab', 'chimney', 'building-a']) {
  const o = world.object(id),
    v = o.materialize();
  volumes[id] = v;
  objects[id] = { dims: [...o.dims], position: [...o.position], densityScale: o.densityScale, count: v.count, bricks: b64(pairs(tableOf(v))) };
}
{
  const v = new SparseVolume(STOREY.dims);
  for (const [x0, y0, z0, x1, y1, z1, m] of STOREY.boxes) for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v.set(x, y, z, m);
  volumes.storey = v;
  objects.storey = { dims: [...v.dims], position: [0, 0, 0], densityScale: 1, count: v.count, boxes: STOREY.boxes, bricks: b64(pairs(tableOf(v))) };
}
for (const [id, o] of Object.entries(objects)) console.log('object', id, o.dims, 'count', o.count, 'bricks', tableOf(volumes[id]).size);

// ---- 3. Cases ----
// The lattice as the world reads it: all its chunks of 64 voxels (x, then y, then z), each chunk's bricks z, then y, then x.
const chunksOf = (dims) => {
  const s = new Set();
  for (let z = 0; z < Math.ceil(dims[2] / 64); z++) for (let y = 0; y < Math.ceil(dims[1] / 64); y++) for (let x = 0; x < Math.ceil(dims[0] / 64); x++) s.add(x | (y << 10) | (z << 20));
  return s;
};
const readNet = (v, scale) => {
  const net = new StructureNet(v.dims);
  net.readChunks(v, density, scale, chunksOf(v.dims), Infinity, null);
  return net;
};
// (the same lattice read whole, `read`: its bricks in their maps' order; the cells whose mass differs in its bits)
const wholeDiffers = (v, scale, net) => {
  const w = new StructureNet(v.dims);
  w.read(v, density, scale);
  let n = 0;
  for (let c = 0; c < net.mass.length; c++) if (!Object.is(w.mass[c], net.mass[c])) n++;
  for (const k of ['fill', 'half', 'halfX', 'halfZ', 'matter']) if (fnv(w[k]) !== fnv(net[k])) throw Error(k + ' differs between read and readChunks');
  return n;
};
const latticeJson = (net, full) => {
  const keys = ['fill', 'half', 'halfX', 'halfZ', 'matter', 'mass'],
    o = { hash: Object.fromEntries(keys.map((k) => [k, fnv(net[k])])) };
  if (full) o.full = Object.fromEntries(keys.map((k) => [k, b64(net[k])]));
  return o;
};
const waveJson = (net, gives, most = 512) => {
  const w = net.wave(gives, most);
  return { most, count: w.count, mask: fnv(w.mask.cells), cells: w.mask.cells.reduce((s, x) => s + x, 0), centre: w.centre, radius: w.radius };
};
const states = (net) => {
  const s = [0, 0, 0, 0];
  for (const x of net.state) s[x]++;
  return s;
};
const calibrations = {};
const calibrate = (name, id, scale) => {
  const v = volumes[id],
    net = readNet(v, scale);
  net.seat = net.seats();
  const gives = net.solve({ ...rules, budget: 0 }),
    need = net.needs(gives),
    free = net.frees(gives);
  const seats = net.seat.reduce((s, x) => s + x, 0),
    needs = need.reduce((s, x) => s + (x > 0 ? 1 : 0), 0),
    frees = free.reduce((s, x) => s + x, 0);
  // (sparse: the cells seated, kept free, and each need)
  const list = (a) => [...a].flatMap((x, c) => (x ? [c] : []));
  calibrations[name] = { object: id, scale, seat: list(net.seat), need: [...need].flatMap((x, c) => (x ? [[c, x]] : [])), free: list(free), gives, counts: { seats, needs, frees, gives: gives.length } };
  console.log('calibration', name, calibrations[name].counts);
  return { seat: net.seat, need, free };
};
// (the oracle calibrates a regional object only, on its design; the port calibrates every object it gives a lattice, on its volume as
// loaded: `test-city`'s objects calibrated too, to tell what that changes)
const cal = {
  storey: calibrate('storey', 'storey', 100),
  wall: calibrate('wall', 'wall', 1),
  slab: calibrate('slab', 'slab', 1),
  chimney: calibrate('chimney', 'chimney', 1),
  'building-a': calibrate('building-a', 'building-a', 1),
};
const SLAB_PILLARS = [[16, 16], [384, 16], [16, 384], [384, 384]].map(([x, z]) => [x - 20, 106, z - 20, x + 20, 126, z + 20]);
// (building A's ground floor, the ground-floor scenario: its four walls cut from 0.66 to 2.66 m, a box a wall, then its centre pillar)
const REZ = [[0, 66, 0, 960, 266, 35], [0, 66, 925, 960, 266, 960], [0, 66, 0, 35, 266, 960], [925, 66, 0, 960, 266, 960], [460, 66, 460, 500, 266, 500]];
const CASES = [
  // [name, object, density scale, calibration, boxes of voxels cut, waves (0: the first only)]
  ['wall-intact', 'wall', 1, null, [], 0],
  ['wall-holed', 'wall', 1, null, [[168, 0, 0, 232, 64, 16]], 0],
  ['wall-notched', 'wall', 1, null, [[0, 96, 0, 304, 112, 16]], 12],
  ['wall-cut', 'wall', 1, null, [[0, 96, 0, 400, 112, 16]], 12],
  ['slab-intact', 'slab', 1, null, [], 0],
  ['slab-pillar', 'slab', 1, null, SLAB_PILLARS.slice(0, 1), 0],
  ['slab-pillars-3', 'slab', 1, null, SLAB_PILLARS.slice(1), 12],
  ['slab-pillars-4', 'slab', 1, null, SLAB_PILLARS, 12],
  ['slab-heavy', 'slab', 40, null, [], 12],
  ['chimney-intact', 'chimney', 1, null, [], 0],
  ['chimney-notched', 'chimney', 1, null, [[70, 76, 27, 194, 116, 197]], 12],
  ['chimney-cut', 'chimney', 1, null, [[0, 96, 0, 224, 112, 224]], 12],
  ['storey-intact', 'storey', 100, null, [], 0],
  ['storey-calibrated', 'storey', 100, 'storey', [], 0],
  ['storey-sapped', 'storey', 100, 'storey', [[0, 32, 0, 32, 96, 64]], 12],
  ['storey-notched', 'storey', 100, 'storey', [[608, 32, 0, 640, 64, 32]], 12],
  ['storey-sapped-uncalibrated', 'storey', 100, null, [[0, 32, 0, 32, 96, 64]], 0],
  ['building-intact', 'building-a', 1, null, [], 0],
  ['building-calibrated', 'building-a', 1, 'building-a', [], 0],
  ['building-wall-cut', 'building-a', 1, null, REZ.slice(0, 1), 0],
  ['building-corner-cut', 'building-a', 1, null, [REZ[0], REZ[2]], 12],
  ['building-ground-floor-cut', 'building-a', 1, null, REZ, 12],
  ['building-ground-floor-cut-calibrated', 'building-a', 1, 'building-a', REZ, 0],
  ['wall-notched-calibrated', 'wall', 1, 'wall', [[0, 96, 0, 304, 112, 16]], 0],
  ['wall-cut-calibrated', 'wall', 1, 'wall', [[0, 96, 0, 400, 112, 16]], 0],
  ['slab-pillars-3-calibrated', 'slab', 1, 'slab', SLAB_PILLARS.slice(1), 0],
  ['chimney-notched-calibrated', 'chimney', 1, 'chimney', [[70, 76, 27, 194, 116, 197]], 0],
  ['building-wall-cut-calibrated', 'building-a', 1, 'building-a', REZ.slice(0, 1), 0],
  ['building-corner-cut-calibrated', 'building-a', 1, 'building-a', [REZ[0], REZ[2]], 12],
];
const cases = [];
for (const [name, id, scale, calName, cuts, waves] of CASES) {
  const v = copy(volumes[id]),
    before = tableOf(volumes[id]);
  let removed = 0;
  for (const [x0, y0, z0, x1, y1, z1] of cuts) for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (v.get(x, y, z)) v.set(x, y, z, 0), removed++;
  const after = tableOf(v),
    changed = new Map();
  for (const [k, x] of before) if (after.get(k) !== x) changed.set(k, after.get(k) ?? 0);
  for (const [k, x] of after) if (!before.has(k)) changed.set(k, x);
  const net = readNet(v, scale),
    differs = wholeDiffers(v, scale, net),
    c = calName ? cal[calName] : null;
  if (c) (net.seat = c.seat), (net.need = c.need), (net.free = c.free);
  // (whole arrays for the small lattices and each object intact; hashes for the others)
  const small = net.fill.length <= 2048,
    lattice = latticeJson(net, net.fill.length <= 512 || (small && !cuts.length && !calName && scale === 1));
  const gives = net.solve({ ...rules, budget: 0 });
  const solve = { gives: b64(Int32Array.from(gives)), count: gives.length, tipped: net.tipped, states: states(net), state: small ? b64(net.state) : null, stateHash: fnv(net.state), load: small ? b64(net.load) : null, loadHash: fnv(net.load) };
  const wave = gives.length ? waveJson(net, gives) : null;
  const record = { name, object: id, scale, calibration: calName, cuts, removed, changed: b64(pairs(new Map([...changed].sort((a, b) => a[0] - b[0])))), cells: net.fill.length, n: net.n, wholeReadMassDiffers: differs, lattice, solve, wave };
  // (wave by wave: the bricks of each wave's cells emptied, the lattice read and solved again)
  if (waves && gives.length) {
    const seq = [];
    let g = gives,
      cur = net;
    for (let w = 0; w < waves && g.length; w++) {
      const wv = cur.wave(g, 512),
        [nx, ny, nz] = cur.n;
      for (let j = 0; j < ny; j++)
        for (let k = 0; k < nz; k++)
          for (let i = 0; i < nx; i++) {
            if (!wv.mask.cells[i + nx * (k + nz * j)]) continue;
            for (let q = 0; q < 8; q++) {
              const bx = 2 * i + (q & 1),
                by = 2 * j + ((q >> 1) & 1),
                bz = 2 * k + (q >> 2);
              if (bx * 16 >= v.dims[0] || by * 16 >= v.dims[1] || bz * 16 >= v.dims[2]) continue;
              const key = bx | (by << 10) | (bz << 20);
              if (v.hasBrick(key)) v.replaceBrick(key, 0);
            }
          }
      cur = readNet(v, scale);
      if (c) (cur.seat = c.seat), (cur.need = c.need), (cur.free = c.free);
      g = cur.solve({ ...rules, budget: 0 });
      seq.push({ count: v.count, gives: g.length, givesHash: fnv(Int32Array.from(g)), tipped: cur.tipped, states: states(cur), loadHash: fnv(cur.load), wave: g.length ? waveJson(cur, g) : null });
    }
    record.sequence = seq;
  }
  cases.push(record);
  console.log(name.padEnd(38), 'removed', String(removed).padStart(8), 'changed', String(changed.size).padStart(5), 'gives', String(gives.length).padStart(5), 'tipped', net.tipped, 'states', states(net).join('/'), 'massDiff', differs, record.sequence ? 'waves ' + record.sequence.map((s) => s.gives).join(',') : '');
}

const golden = {
  oracle: 'C:/Development/Projects/test-voxel-engine (5accab5)',
  constants: { STRUCT, SOLID: 1 / 64, BEARS: 0.1, CELL_AREA: (STRUCT * 0.01) ** 2, G: 9.81, wave: world.structure.wave, regionalWave: world.structure.regionalWave },
  scene: 'test-city',
  structure: world.structure,
  palette: materials.map((m) => m?.id ?? null),
  rules: { scale: rules.scale, ...rulesJson(rules) },
  lattices,
  objects,
  calibrations,
  cases,
};
mkdirSync(dirname(out), { recursive: true });
const text = JSON.stringify(golden);
writeFileSync(out, text);
console.log('wrote', out, (text.length / 1024).toFixed(0), 'KB');
