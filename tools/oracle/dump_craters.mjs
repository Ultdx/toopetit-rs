// Worker-thread crater carving (Session 32): golden for `tp-scene` / `tp-world` (`craters_oracle.rs`).
// Dumps from the oracle (deterministic, single process on clean flat scene):
// 1. `brickSum`: 8 test bricks (empty, uniform, detailed).
// 2. `carveBricks`: direct worker-batch calls (spherical, upright shaped, oriented, floor-clipped).
// 3. `blastPoolVsHere`: spherical and shaped blasts comparing worker pool (`craterStepPool`)
//    vs local (`craterHere`), asserting exact equality of cells, count, editedBricks, mass, and surface seeds.
// 4. `retryModified`: checksum mismatch after sending batch forces local re-carve and matches untouched result.
// 5. `generatorAndColumn`: fresh `job.generate` with craters and `carveColumn` on pre-crater column equal carved column.
//
// Run from anywhere:
//   node tools/oracle/dump_craters.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../..');
const outDir = resolve(repoRoot, 'crates/tp-world/tests/data/columns');

const { buildWorld } = await imp('src/engine/world/scene.js');
const { materialIndex } = await imp('src/engine/voxel/materials.js');
const { brickKey } = await imp('src/engine/voxel/volume.js');
const { Craters, carveBricks, reachOf } = await imp('src/engine/chunk/craters.js');

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < cells.length; i++) h = BigInt.asUintN(64, (h ^ BigInt(cells[i])) * 0x100000001b3n);
  return h.toString(16);
};

// Exact copy of voxel-world.ts brickSum (exported locally to verify bit-exact match in Rust).
function brickSum(b, u) {
  if (!b) return -1 - u;
  let h = 0;
  if (b.byteOffset % 4 === 0) {
    const w = new Uint32Array(b.buffer, b.byteOffset, 1024);
    for (let i = 0; i < 1024; i++) h = (h + w[i] * (i + 1)) | 0;
  } else for (let i = 0; i < 4096; i++) h = (h + b[i] * (i + 1)) | 0;
  return h >>> 0;
}

const volumeBricks = (v) => {
  const keys = [
    ...v.bricks.keys(),
    ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k),
  ].sort((a, b) => a - b);
  return keys.map((k) => {
    const u = v.uniformAt(k);
    return [k, u ? 'u' + u : fnv(v.cellsToRead(k))];
  });
};

const flatScene = () => ({
  format: 'voxel-scene/1',
  seed: 3,
  objects: [
    {
      id: 'marker',
      generator: { type: 'solid' },
      material: 'steel',
      dims: [2, 2, 2],
      position: [30, 0, 30],
      mode: 'STATIC',
    },
  ],
  terrain: {
    id: 'ground',
    material: 'stone',
    generator: {
      type: 'terrain',
      params: {
        base: 30,
        amplitude: 0,
        roughness: 0,
        surface: 'grass',
        under: 'stone',
        soil: 'soil',
        surfaceDepth: 3,
        soilDepth: 12,
      },
    },
    origin: [0, 0, 0],
    height: 64,
    stream: { radius: 1, margin: 0.5 },
  },
});

// Initialize default palette via buildWorld once so materialIndex is populated.
buildWorld(flatScene());
const grass = materialIndex('grass');
const soil = materialIndex('soil');
const stone = materialIndex('stone');
const steel = materialIndex('steel');

// 1. brickSum cases
const makePatternBrick = (kind) => {
  const b = new Uint8Array(4096);
  if (kind === 'ramp') {
    for (let i = 0; i < 4096; i++) b[i] = i & 255;
  } else if (kind === 'layers') {
    for (let z = 0; z < 16; z++)
      for (let y = 0; y < 16; y++)
        for (let x = 0; x < 16; x++) b[x + 16 * y + 256 * z] = y < 6 ? stone : y < 12 ? soil : y < 14 ? grass : 0;
  } else if (kind === 'single') {
    b[0] = steel;
    b[4095] = grass;
  } else if (kind === 'highbit') {
    b.fill(255);
    b[13] = 128;
    b[2049] = 7;
  } else if (kind === 'checker') {
    for (let i = 0; i < 4096; i++) b[i] = (i ^ (i >> 4) ^ (i >> 8)) & 1 ? soil : stone;
  }
  return b;
};

const brickSumCases = [
  { kind: 'uniform0', u: 0, sum: brickSum(null, 0) },
  { kind: 'uniform3', u: 3, sum: brickSum(null, 3) },
  { kind: 'uniform255', u: 255, sum: brickSum(null, 255) },
  ...['ramp', 'layers', 'single', 'highbit', 'checker'].map((kind) => ({
    kind,
    u: 0,
    sum: brickSum(makePatternBrick(kind), 0),
  })),
];

// 2. Direct carveBricks cases
const runCarveCase = (name, crater, floorY, base, keys, brickKinds) => {
  const cells = new Uint8Array(keys.length * 4096);
  brickKinds.forEach((kind, idx) => {
    cells.set(makePatternBrick(kind), idx * 4096);
  });
  const res = carveBricks({
    crater,
    floorY,
    base,
    keys: Int32Array.from(keys),
    cells,
  });
  const outHashes = keys.map((_, idx) => fnv(res.cells.subarray(idx * 4096, (idx + 1) * 4096)));
  return {
    name,
    crater,
    reach: reachOf(crater),
    floorY,
    base,
    keys,
    brickKinds,
    n: [...res.n],
    mass: [...res.mass],
    solid: [...res.solid],
    listed: [...res.listed],
    seeds: [...res.seeds],
    faces: [...res.faces],
    at: [...res.at],
    outHashes,
  };
};

const k010 = brickKey(0, 1, 0);
const k110 = brickKey(1, 1, 0);
const k000 = brickKey(0, 0, 0);
const carveBrickCases = [
  runCarveCase(
    'sphere',
    Craters.of([16, 26, 8], 14, 2.0),
    0,
    [0, 0, 0],
    [k010, k110],
    ['layers', 'layers'],
  ),
  runCarveCase(
    'shaped-upright',
    Craters.of([12, 24, 8], 16, 2.4, { along: [1, 0, 1], stretch: 1.8, flat: 0.6, rough: 12 }),
    0,
    [0, 0, 0],
    [k010, k110],
    ['layers', 'checker'],
  ),
  runCarveCase(
    'shaped-oriented',
    Craters.of([8, 22, 8], 15, 2.2, { normal: [0, 0, 1], along: [1, 0, 0], stretch: 1.6, flat: 0.7, rough: 8 }),
    0,
    [0, 0, 0],
    [k010, k000],
    ['layers', 'checker'],
  ),
  runCarveCase(
    'floor-clipped',
    Craters.of([8, 12, 8], 18, 3.0),
    8,
    [0, 0, 0],
    [k000],
    ['layers'],
  ),
];

// 3. Full blast comparison: pool vs here (spherical and shaped)
const runBlast = async (cmd, usePool, mutateBeforeArrive = false) => {
  const w = buildWorld(flatScene());
  const t = w.terrain;
  w.stream([[0.64, 0.3, 0.64]], { all: true });
  w.object('ground:0:0').setVoxel(60, 25, 60, steel);
  let asked = 0;
  let mutated = false;
  const pool = usePool
    ? {
        failed: null,
        size: 2,
        craters: () => {},
        carve: (task) => {
          asked++;
          const res = carveBricks(task);
          if (mutateBeforeArrive && !mutated) {
            mutated = true;
            // Mutate a wall brick cell outside the crater in ground:0:0 while batch is in flight!
            const c00 = w.object('ground:0:0');
            c00.setVoxel(48, 20, 48, steel);
          }
          return Promise.resolve(res);
        },
      }
    : null;
  t.pool = pool;
  let count = null;
  w.applyCommand(cmd, { spread: true, done: (n) => (count = n) });
  for (let i = 0; i < 200 && count === null; i++) {
    w.stepBlasts(100);
    await new Promise((r) => setTimeout(r, 0));
  }
  t.pool = null;
  const surface = [];
  const columns = [];
  const keys = [...t.loaded.keys()].sort();
  for (const key of keys) {
    const o = t.loaded.get(key).object;
    for (let i = 0; i < 3 * o.removed.length; i += 3) {
      surface.push(`${o.id}:${o.removed.data[i]},${o.removed.data[i + 1]},${o.removed.data[i + 2]}`);
    }
    columns.push({
      key,
      cx: o.column[0],
      cz: o.column[1],
      yBase: o.yBase,
      height: o.dims[1],
      count: o.volume.count,
      mass: o.mass,
      editedBricks: [...o.editedBricks].sort((a, b) => a - b),
      bricks: volumeBricks(o.volume),
    });
  }
  surface.sort();
  return {
    asked,
    count,
    crater: t.craters.list[0],
    surface,
    columns,
    world: w,
  };
};

const sphereCmd = {
  type: 'explode',
  object: 'ground:0:0',
  point: [0.64, 0.3, 0.64],
  radius: 0.2,
  force: 10,
};
const shapedCmd = {
  type: 'explode',
  object: 'ground:0:0',
  point: [0.64, 0.3, 0.64],
  radius: 0.22,
  force: 12,
  crater: { along: [1, 0, 0.5], stretch: 1.6, flat: 0.65, rough: 10 },
};

const sphereHere = await runBlast(sphereCmd, false);
const spherePool = await runBlast(sphereCmd, true);
if (
  spherePool.asked <= 0 ||
  spherePool.count !== sphereHere.count ||
  JSON.stringify(spherePool.surface) !== JSON.stringify(sphereHere.surface) ||
  JSON.stringify(spherePool.columns) !== JSON.stringify(sphereHere.columns)
) {
  throw new Error('sphere pool vs here mismatch in oracle!');
}

const shapedHere = await runBlast(shapedCmd, false);
const shapedPool = await runBlast(shapedCmd, true);
if (
  shapedPool.asked <= 0 ||
  shapedPool.count !== shapedHere.count ||
  JSON.stringify(shapedPool.surface) !== JSON.stringify(shapedHere.surface) ||
  JSON.stringify(shapedPool.columns) !== JSON.stringify(shapedHere.columns)
) {
  throw new Error('shaped pool vs here mismatch in oracle!');
}

// 4. Retry modified brick during pool carve
const retryPool = await runBlast(sphereCmd, true, true);
// Compare against mutating the same voxel before a local carve
const retryRef = (() => {
  const w = buildWorld(flatScene());
  w.stream([[0.64, 0.3, 0.64]], { all: true });
  w.object('ground:0:0').setVoxel(60, 25, 60, steel);
  w.object('ground:0:0').setVoxel(48, 20, 48, steel);
  const count = w.applyCommand(sphereCmd);
  const c00 = w.object('ground:0:0');
  return { count, c00Bricks: volumeBricks(c00.volume), c00Edited: [...c00.editedBricks].sort((a, b) => a - b) };
})();
const retryPoolC00 = retryPool.columns.find((c) => c.key === '0:0');
if (JSON.stringify(retryPoolC00.bricks) !== JSON.stringify(retryRef.c00Bricks)) {
  throw new Error('retry modified brick mismatch in oracle!');
}

// 5. Generator and carveColumn parity
const genWorld = sphereHere.world;
const genChecks = [];
for (const key of ['0:0', '1:0', '0:1', '1:1']) {
  const e = genWorld.terrain.loaded.get(key);
  const gVol = genWorld.terrain.job.generate(e.cx, e.cz).volume;
  // Also make a crater-free column and call carveColumn(col, 0):
  const cleanW = buildWorld(flatScene());
  const [freshCol] = cleanW.terrain.integrate(cleanW.terrain.job.generate(e.cx, e.cz));
  cleanW.terrain.addMade(sphereHere.crater);
  cleanW.terrain.carveColumn(freshCol, 0);
  const gBricks = volumeBricks(gVol);
  const cBricks = volumeBricks(freshCol.volume);
  if (JSON.stringify(gBricks) !== JSON.stringify(cBricks)) {
    throw new Error(`generator vs carveColumn mismatch on ${key}`);
  }
  genChecks.push({ key, cx: e.cx, cz: e.cz, count: gVol.count, bricks: gBricks });
}

mkdirSync(outDir, { recursive: true });
const out = {
  materials: { grass, soil, stone, steel },
  brickSumCases,
  carveBrickCases,
  sphereBlast: {
    cmd: sphereCmd,
    crater: spherePool.crater,
    count: spherePool.count,
    surface: spherePool.surface,
    columns: spherePool.columns,
  },
  shapedBlast: {
    cmd: shapedCmd,
    crater: shapedPool.crater,
    count: shapedPool.count,
    surface: shapedPool.surface,
    columns: shapedPool.columns,
  },
  retryCase: {
    count: retryPool.count,
    c00Bricks: retryPoolC00.bricks,
    c00Edited: retryPoolC00.editedBricks,
  },
  genChecks,
};
const outPath = resolve(outDir, 'craters-golden.json');
const text = JSON.stringify(out);
writeFileSync(outPath, text);
console.error(`wrote ${outPath} (${text.length} B)`);
