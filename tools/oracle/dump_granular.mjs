// The oracle's granular matter (`granular.ts`) with neither physics nor terrain, as JSON for `crates/tp-physics/tests/granular_oracle.rs`:
// - its tables by palette entry (`fillTables`: REPOSE as its Float32Array holds it, OVERHANG, SPAN, LOOSE, PIECE, KEPT, SOFT; MOVES =
//   REPOSE > 0 || OVERHANG > 0, `isGranular`, `fallsWhole`) and `pieceSide` over a grid of bases and counts;
// - single checks (`Granular.check` called once at a cell, its `pass` given): one grain or one cohesive cell on a steel landscape inside
//   a STATIC object (its real `ObjectSpace`, the object alone in a `VoxelWorld`): what it returns, the cells it changed (before, after),
//   the grains it spawned (`p0`, `v0`, matter, count, matters, piece);
// - relaxations: matter written or dug by `setVoxel` in a STATIC object (an edit from outside, as a command's), then
//   `Granular.step(1/60, { killY: -1 })` and `world.tick++` step after step (no Rapier: `GrainPhysics` with no `bodyAt`), the grains it
//   spawns either dropped where they start (`flight: false`, the relaxation alone) or flown and laid again (`flight: true`, `fly`,
//   `march` with no terrain, `deposit`, `place` into the object); after each step `series` [urgent, active, grains in flight, moved,
//   deposited, lost, spawns, grains waiting for a plan (`due`: MARCHES spent)]; before each pass `passes` [tick, cells queued, FNV-1a 64
//   of their x, y, z as little-endian i32, urgent then active, in their order: the marks' order apart from `check`]; at checkpoints the
//   object's bricks (FNV-1a 64 of their cells, `u<m>` a uniform brick), its counts by matter, the grains in flight; the spawn log (its
//   first 64 entries and an FNV-1a 64 of all: each entry's tick, p, v, matter, count, piece, falls and matters as little-endian f64);
// - `scatter`, `clods`, `rubble` (and `launch`, `throwGrain` under them) on stubs recording what they spawn (as dump_loose_throw.mjs).
// The clock (`performance.now`) is frozen during the granular calls only: `collect`'s 3 ms and `relax`'s 4 ms never bind; the counted
// budgets may (CHECKS 6000 cells a pass, DEPOSIT_CELLS 1000 a step, MARCHES 6000 points a step, MAX_GRAINS 6000: the floating slab binds
// the first and the last). Run twice: the same bytes.
// Edits and boxes: [x0, y0, z0, x1, y1, z1, matter id or 'air'), written y outermost, then z, then x (a cell already that matter is no
// edit); a design's later boxes over its earlier ones, air elsewhere.
//   node tools/oracle/dump_granular.mjs [out.json]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/granular/granular-golden.json', import.meta.url));
const { VoxelObject, VoxelWorld } = await imp('src/engine/world/voxel-world.js');
const { materials, materialIndex } = await imp('src/engine/voxel/materials.js');
const G = await imp('src/engine/physics/granular.js');
const P = G.Granular.prototype;

// (the clock frozen around a granular call, and checked frozen)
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
const fnvBytes = (h, bytes) => {
  for (const x of bytes) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h;
};
const fnv = (cells) => fnvBytes(FNV0, cells).toString(16);
const f64Bytes = (nums) => new Uint8Array(Float64Array.from(nums).buffer);
const bricksOf = (o) => {
  const v = o.materialize(),
    keys = [...v.bricks.keys(), ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k)].sort((a, b) => a - b);
  return keys.map((k) => [k, v.uniformAt(k) ? 'u' + v.uniformAt(k) : fnv(v.cellsToRead(k))]);
};
// (a list of bricks as one hash: FNV-1a 64 of the ASCII of `key:signature;` in key order)
const bricksHash = (bricks) => fnv(Buffer.from(bricks.map(([k, b]) => k + ':' + b + ';').join(''), 'latin1'));
const idx = (id) => (id === 'air' ? 0 : materialIndex(id));
const counts = (o) => {
  const h = o.materialize().histogram(),
    c = {};
  h.forEach((n, m) => n && m && (c[materials[m].id] = n));
  return c;
};

// ---- tables
const tables = materials.map((m, i) => ({
  i,
  id: m.id,
  repose: G.REPOSE[i],
  overhang: G.OVERHANG[i],
  span: G.SPAN[i],
  loose: G.LOOSE[i],
  piece: G.PIECE[i],
  kept: G.KEPT[i],
  soft: G.SOFT[i],
  moves: Number(G.REPOSE[i] > 0 || G.OVERHANG[i] > 0),
  granular: G.isGranular(i),
  fallsWhole: G.fallsWhole(i),
}));
const pieceSides = [];
for (const base of [0, 1, 3, 4, 8])
  for (const n of [1, 10, 100, 299, 300, 1000, 4000, 8100, 8101, 20000, 37500, 102899, 102900, 153600, 1e6]) pieceSides.push([base, n, G.pieceSide(base, n)]);

// ---- a STATIC object of the design `base` alone in a world, at the origin, unrotated (its cell x at world (x + 0.5) 0.01)
const objectOf = (dims, base) => {
  const mats = base.map((b) => idx(b[6])),
    gen = (x, y, z) => {
      let m = 0;
      for (let i = 0; i < base.length; i++) {
        const b = base[i];
        if (x >= b[0] && y >= b[1] && z >= b[2] && x < b[3] && y < b[4] && z < b[5]) m = mats[i];
      }
      return m;
    };
  const o = new VoxelObject('bed', 'bed', dims, [0, 0, 0], gen, 'STATIC', idx('steel'));
  const w = new VoxelWorld([o]);
  o.materialize();
  return { o, w, gen };
};
const writeBoxes = (o, boxes) => {
  let n = 0;
  for (const [x0, y0, z0, x1, y1, z1, id] of boxes) {
    const m = idx(id);
    for (let y = y0; y < y1; y++) for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) n += o.setVoxel(x, y, z, m) ? 1 : 0;
  }
  return n;
};
const grainOf = (g) => ({ p: [...g.p0], v: [...g.v0], m: g.m, n: g.n, ms: g.ms ? [...g.ms] : null, piece: g.piece ?? 0, fell: g.fell ?? 0 });

// ---- single checks: steel floor under y = 8 over 64 x 48 x 64 (cells), the matter at (32, *, 32) unless said
const FLOOR = [0, 0, 0, 64, 8, 64, 'steel'];
const SINGLE = [];
// (`calm`: a settling deadline [centre, radius, from step] set first, `Granular.calm`)
const single = (name, base, at, pass = 0, dims = [64, 48, 64], calm = null) => SINGLE.push({ name, dims, base, at, pass, calm });
const col = (x, y0, y1, z, m) => [x, y0, z, x + 1, y1, z + 1, m];
// (a landscape falling along +x from x = 32: the support's top at x = 32 + k is `top - drop[k - 1]`, past them the last; flat before)
const ramp = (top, drop) => {
  const b = [FLOOR];
  for (let x = 0; x < 64; x++) {
    const k = x - 32,
      t = k <= 0 ? top : top - drop[Math.min(k, drop.length) - 1];
    if (t >= 8) b.push([x, 8, 0, x + 1, t + 1, 64, 'steel']);
  }
  return b;
};
single('flat', [FLOOR, col(32, 8, 9, 32, 'sand')], [32, 8, 32]);
for (const pass of [0, 1, 2, 3]) single('step1-pass' + pass, [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'sand')], [32, 9, 32], pass);
single('step2', [FLOOR, col(32, 8, 10, 32, 'steel'), col(32, 10, 11, 32, 'sand')], [32, 10, 32]);
single('gravel-step1', [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'gravel')], [32, 9, 32]);
single('cliff7-pour', [FLOOR, [0, 8, 0, 33, 14, 64, 'steel'], col(32, 14, 15, 32, 'sand')], [32, 14, 32]);
// (D_k = 1 + drop: D_8 = 5 under 8 tan 34° = 5.396; D_8 = 6 over it; gravel's 8 tan 38° = 6.25)
single('ramp-d8-5', [...ramp(19, [0, 1, 1, 2, 3, 3, 4, 4]), col(32, 20, 21, 32, 'sand')], [32, 20, 32]);
single('ramp-d8-6', [...ramp(19, [0, 1, 1, 2, 3, 3, 4, 5]), col(32, 20, 21, 32, 'sand')], [32, 20, 32]);
single('ramp-d8-6-gravel', [...ramp(19, [0, 1, 1, 2, 3, 3, 4, 5]), col(32, 20, 21, 32, 'gravel')], [32, 20, 32]);
single('ramp-d8-7-gravel', [...ramp(19, [0, 1, 1, 2, 3, 4, 5, 6]), col(32, 20, 21, 32, 'gravel')], [32, 20, 32]);
single('floating', [FLOOR, col(32, 20, 21, 32, 'sand')], [32, 20, 32]);
single('floating-column-mixed', [FLOOR, col(32, 20, 23, 32, 'sand'), col(32, 23, 25, 32, 'gravel'), col(32, 26, 27, 32, 'steel')], [32, 20, 32]);
single('floating-column-capped', [FLOOR, col(32, 20, 23, 32, 'sand'), col(32, 23, 24, 32, 'steel')], [32, 20, 32]);
single('floating-column-30', [FLOOR, col(32, 10, 40, 32, 'sand')], [32, 10, 32]);
single('buried-free', [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'sand'), col(32, 10, 11, 32, 'steel')], [32, 9, 32]);
single('buried-walled', [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'sand'), col(32, 10, 11, 32, 'steel'), col(31, 9, 10, 32, 'steel'), col(33, 9, 10, 32, 'steel')], [32, 9, 32]);
// (steps 2 high and 1 wide down along +x from a plateau at `top`: the grain follows them within the one check)
const stairs = (x0, top, n, w = 64) => {
  const b = [[0, 0, 0, w, 8, 64, 'steel'], [0, 8, 0, x0, top + 1, 64, 'steel']];
  for (let j = 0; j <= n; j++) b.push([x0 + j, 8, 0, x0 + j + 1, Math.max(8, top - 2 * j + 1), 64, 'steel']);
  return b.filter((x) => x[4] > x[1]);
};
single('cascade', [...stairs(32, 29, 12), col(32, 30, 31, 32, 'sand')], [32, 30, 32]);
single('cascade-past-32-hops', [...stairs(20, 97, 46, 128), col(20, 98, 99, 32, 'sand')], [20, 98, 32], 0, [128, 112, 64]);
// (walled on two sides: past a settling deadline it stays, before it slides; free on three sides, a deadline does not hold it)
const walled = [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'sand'), col(32, 9, 10, 31, 'steel'), col(32, 9, 10, 33, 'steel')];
single('step1-walled', walled, [32, 9, 32]);
single('step1-walled-calmed', walled, [32, 9, 32], 0, [64, 48, 64], [[0.325, 0.095, 0.325], 0.2, 0]);
single('step1-calmed', [FLOOR, col(32, 8, 9, 32, 'steel'), col(32, 9, 10, 32, 'sand')], [32, 9, 32], 0, [64, 48, 64], [[0.325, 0.095, 0.325], 0.2, 0]);
single('pour-after-hop', [FLOOR, [0, 8, 0, 35, 20, 64, 'steel'], [35, 8, 0, 64, 15, 64, 'steel'], col(32, 20, 21, 32, 'sand')], [32, 20, 32]);
// (a slot 4 deep beside the grain along +x, a long fall of 9 over 8 along -x: the deepest first hop wins)
const twoWays = [FLOOR];
for (let x = 0; x < 64; x++) {
  const t = x === 33 ? 16 : x >= 32 ? 19 : 32 - x <= 8 ? 19 - (32 - x) : 11;
  twoWays.push([x, 8, 0, x + 1, t + 1, 64, 'steel']);
}
single('two-ways', [...twoWays, col(32, 20, 21, 32, 'sand')], [32, 20, 32]);
single('object-edge', [FLOOR, col(63, 8, 9, 32, 'steel'), col(63, 9, 10, 32, 'sand')], [63, 9, 32]);
// cohesive
single('soil-needle', [FLOOR, col(32, 8, 13, 32, 'soil')], [32, 12, 32]);
single('soil-needle-beside', [FLOOR, col(32, 8, 13, 32, 'soil'), col(33, 8, 13, 32, 'soil')], [32, 12, 32]);
single('soil-ledge6', [FLOOR, [20, 8, 20, 30, 30, 44, 'soil'], [30, 24, 30, 36, 25, 34, 'soil']], [35, 24, 31]);
single('soil-ledge6-calmed', [FLOOR, [20, 8, 20, 30, 30, 44, 'soil'], [30, 24, 30, 36, 25, 34, 'soil']], [35, 24, 31], 0, [64, 48, 64], [[0.355, 0.245, 0.315], 0.2, 0]);
single('soil-ledge6-root', [FLOOR, [20, 8, 20, 30, 30, 44, 'soil'], [30, 24, 30, 36, 25, 34, 'soil']], [31, 24, 31]);
single('grass-ledge6', [FLOOR, [20, 8, 20, 30, 30, 44, 'soil'], [30, 24, 30, 36, 25, 34, 'grass']], [35, 24, 31]);
single('stone-ledge6', [FLOOR, [20, 8, 20, 30, 30, 44, 'stone'], [30, 24, 30, 36, 25, 34, 'stone']], [35, 24, 31]);
single('soil-roof-held', [FLOOR, [20, 8, 20, 24, 30, 44, 'soil'], [44, 8, 20, 48, 30, 44, 'soil'], [24, 29, 20, 44, 30, 44, 'soil']], [34, 29, 32]);
single('soil-floating-slab', [FLOOR, [26, 20, 26, 38, 22, 38, 'soil']], [32, 20, 32]);
single('stone-floating-slab', [FLOOR, [26, 20, 26, 38, 22, 38, 'stone']], [32, 20, 32]);
single('grass-floating-slab', [FLOOR, [26, 20, 26, 38, 21, 38, 'grass'], [26, 21, 26, 38, 22, 38, 'soil']], [32, 20, 32]);

const singles = SINGLE.map((c) => {
  const { o, w, gen } = objectOf(c.dims, c.base),
    g = w.granular,
    space = g.spaceOf(o);
  g.pass = c.pass;
  if (c.calm) g.calm(...c.calm);
  const [x, y, z] = c.at,
    matter = o.volume.get(x, y, z),
    moved = frozen(() => g.check(space, x, y, z)),
    e = o.edited ?? [],
    seen = new Set(),
    changed = [];
  for (let i = 0; i < e.length; i += 3) {
    const k = e[i] + ',' + e[i + 1] + ',' + e[i + 2];
    if (seen.has(k)) continue;
    seen.add(k);
    const before = gen(e[i], e[i + 1], e[i + 2]),
      after = o.volume.get(e[i], e[i + 1], e[i + 2]);
    if (before !== after) changed.push([e[i], e[i + 1], e[i + 2], before, after]);
  }
  return { ...c, matter, moved, changed, spawned: g.grains.map(grainOf) };
});

// ---- relaxations: a steel floor under y = 8 over 96 x 64 x 96 cells
const RFLOOR = [0, 0, 0, 96, 8, 96, 'steel'];
const RELAX = [
  { name: 'sand-pillar', base: [RFLOOR], edits: [[46, 8, 46, 50, 18, 50, 'sand']] },
  { name: 'gravel-block', base: [RFLOOR], edits: [[44, 8, 44, 52, 24, 52, 'gravel']] },
  { name: 'sand-cliff', base: [RFLOOR, [24, 8, 24, 72, 24, 72, 'sand']], edits: [[48, 8, 24, 72, 24, 72, 'air']] },
  { name: 'sand-pit', base: [RFLOOR, [16, 8, 16, 80, 32, 80, 'sand']], edits: [[40, 16, 40, 56, 32, 56, 'air']] },
  {
    name: 'soil-parasol',
    base: [RFLOOR, [16, 8, 16, 80, 28, 80, 'soil']],
    // (around a stem of 4 x 4 cells under a cap of 32 x 4 x 32, a ring 12 wide dug down to the floor)
    edits: [
      [20, 8, 20, 46, 24, 76, 'air'],
      [50, 8, 20, 76, 24, 76, 'air'],
      [46, 8, 20, 50, 24, 46, 'air'],
      [46, 8, 50, 50, 24, 76, 'air'],
      [20, 24, 20, 32, 28, 76, 'air'],
      [64, 24, 20, 76, 28, 76, 'air'],
      [32, 24, 20, 64, 28, 32, 'air'],
      [32, 24, 64, 64, 28, 76, 'air'],
    ],
  },
  { name: 'soil-tunnel', base: [RFLOOR, [16, 8, 16, 80, 40, 80, 'soil']], edits: [[20, 16, 40, 76, 30, 56, 'air']] },
  // (the bottom 6 layers of a strip 8 cells deep under one side dug out: what stood on them hangs)
  { name: 'sand-undercut', base: [RFLOOR, [24, 8, 30, 72, 24, 72, 'sand']], edits: [[24, 8, 30, 72, 14, 38, 'air']] },
  { name: 'soil-undercut', base: [RFLOOR, [24, 8, 30, 72, 24, 72, 'soil']], edits: [[24, 8, 30, 72, 14, 38, 'air']] },
  // (in a wider object, a slab 80 x 2 x 80 written in the air: 6 400 cells with nothing under them, more than a pass checks (CHECKS
  // 6000), and with flight more grains than may fly (MAX_GRAINS 6000): the backlog kept from pass to pass, the cap's grains laid at once)
  { name: 'sand-slab-floating', dims: [128, 64, 128], base: [[0, 0, 0, 128, 8, 128, 'steel']], edits: [[24, 30, 24, 104, 32, 104, 'sand']] },
];
const CHECKPOINTS = new Set([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]);
const MAX_STEPS = 3000;
const relaxations = [];
for (const c of RELAX)
  for (const flight of [false, true]) {
    const dims = c.dims ?? [96, 64, 96],
      { o, w } = objectOf(dims, c.base),
      g = w.granular,
      edited = writeBoxes(o, c.edits),
      physics = { killY: -1 },
      spawns = [];
    let hash = FNV0,
      count = 0;
    const spawn0 = g.spawn.bind(g);
    g.spawn = (p, v, m, n, ms = null, piece = 0, fell = 0) => {
      const e = [w.tick, p[0], p[1], p[2], v[0], v[1], v[2], m, n, piece, fell, ...(ms ?? [])];
      hash = fnvBytes(hash, f64Bytes(e));
      if (count++ < 64) spawns.push(e);
      if (flight) spawn0(p, v, m, n, ms, piece, fell);
    };
    const size = (q) => [...q.values()].reduce((a, s) => a + s.size, 0);
    // (before each pass the queues as it will read them: urgent then active, each cell's x, y, z as little-endian i32, FNV-1a 64;
    // the order of the marks and flushes, apart from what `check` does)
    const passes = [],
      relax0 = g.relax.bind(g);
    g.relax = () => {
      const cells = [];
      for (const q of [g.urgent, g.active]) for (const [space, set] of q) for (const k of set) cells.push(...space.decode(k));
      passes.push([w.tick, cells.length / 3, fnv(new Uint8Array(Int32Array.from(cells).buffer))]);
      relax0();
    };
    // (the bricks whole at step 0, then those that differ from step 0: their signature, '0' a brick gone)
    let first = null;
    const state = (step) => {
      const bricks = bricksOf(o),
        sig = new Map(bricks),
        st = { step, tick: w.tick, pass: g.pass, counts: counts(o), bricksHash: bricksHash(bricks) };
      if (!first) (first = sig), (st.bricks = bricks);
      else st.changed = [...new Set([...first.keys(), ...sig.keys()])].sort((a, b) => a - b).filter((k) => first.get(k) !== sig.get(k)).map((k) => [k, sig.get(k) ?? '0']);
      return Object.assign(st, flying());
    };
    const flying = () => ({
      grains: g.grains.length,
      grainCells: g.grains.reduce((a, x) => a + x.n, 0),
      stats: { ...g.stats },
      spawns: count,
      spawnHash: hash.toString(16),
    });
    const states = [state(0)],
      series = [];
    let rest = null;
    for (let i = 1; i <= MAX_STEPS; i++) {
      frozen(() => g.step(1 / 60, physics));
      w.tick++;
      series.push([size(g.urgent), size(g.active), g.grains.length, g.stats.moved, g.stats.deposited, g.stats.lost, count, g.grains.filter((x) => x.due !== undefined).length]);
      if (CHECKPOINTS.has(i)) states.push(state(i));
      if (i >= 4 && !g.busy) {
        rest = i;
        break;
      }
    }
    states.push(state(rest ?? MAX_STEPS));
    relaxations.push({ name: c.name, flight, dims, base: c.base, edits: c.edits, edited, rest, states, series, passes, spawns, spawnCount: count, spawnHash: hash.toString(16) });
    console.log(c.name, flight ? 'flight' : 'relaxation alone', 'edited', edited, 'rest', rest, JSON.stringify(g.stats), 'spawns', count, JSON.stringify(counts(o)));
  }

// ---- scatter, clods, rubble on stubs (their `launch`, `throwGrain` the oracle's), recording what they spawn
let s = 17;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const stubOf = (grains, enabled = true) => {
  const spawned = [];
  return {
    enabled,
    grains: { length: grains },
    stats: {},
    spawned,
    launch: P.launch,
    throwGrain: P.throwGrain,
    spawn: (p, v, m, n, ms = null, piece = 0) => spawned.push({ p: [...p], v: [...v], m, n, ms: ms ? [...ms] : null, piece }),
  };
};
const entriesOf = (n, pool) => {
  const x0 = Math.floor(rnd() * 64),
    y0 = Math.floor(rnd() * 64),
    z0 = Math.floor(rnd() * 64),
    e = [];
  for (let i = 0; i < n; i++) e.push([x0 + Math.floor(rnd() * 20), y0 + Math.floor(rnd() * 20), z0 + Math.floor(rnd() * 20), idx(pool[Math.floor(rnd() * pool.length)])]);
  return e;
};
const blastOf = (k) =>
  k % 3 === 0
    ? {}
    : { center: [(rnd() - 0.5) * 2, (rnd() - 0.5) * 2, (rnd() - 0.5) * 2], force: [30, 160, 1600][k % 3], free: k % 2 ? null : [rnd() - 0.5, rnd(), rnd() - 0.5], noise: [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5] };
const parentOf = (off, velocity) => ({ toWorld: (l) => [l[0] + off[0], l[1] + off[1], l[2] + off[2]], velocity });
const stubCases = [];
const ROOMS = [0, 3000, 5990, 5999, 6000];
for (let k = 0; k < 60; k++) {
  const kind = ['scatter', 'clods', 'rubble'][k % 3],
    pool = kind === 'scatter' ? ['sand', 'gravel', 'snow', 'stone', 'steel'] : kind === 'clods' ? ['soil', 'grass', 'stone', 'sand'] : ['stone', 'soil', 'wood', 'sand'],
    n = kind === 'rubble' ? 1 + Math.floor(rnd() * 64) : [1, 3, 5, 40, 120, 300][Math.floor(rnd() * 6)],
    entries = entriesOf(n, pool),
    blast = blastOf(k),
    grains = ROOMS[Math.floor(k / 3) % ROOMS.length],
    enabled = k !== 4,
    off = [(rnd() - 0.5) * 20, rnd() * 4, (rnd() - 0.5) * 20],
    velocity = k % 4 === 0 ? [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5] : [0, 0, 0],
    stub = stubOf(grains, enabled),
    input = entries.map((e) => [...e]),
    result = P[kind].call(stub, parentOf(off, velocity), entries, blast);
  stubCases.push({ kind, entries: input, blast, grains, enabled, off, velocity, result: typeof result === 'boolean' ? result : result.map((e) => [...e]), spawned: stub.spawned });
}

const golden = { materials: materials.map((m) => m.id), tables, pieceSides, singles, relaxations, stubs: stubCases };
mkdirSync(dirname(out), { recursive: true });
const text = JSON.stringify(golden);
writeFileSync(out, text);
console.log('wrote', out, text.length, 'bytes:', singles.length, 'single checks,', relaxations.length, 'relaxations,', stubCases.length, 'stub calls');
