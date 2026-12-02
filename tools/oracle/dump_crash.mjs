// The oracle's vehicle crash deformation (phase 31: `dent.ts`, `plastic.ts`, `tear.ts`, `plough.ts`, `berm.ts`) on bodies and a ground
// built in the script, no physics: no Rapier, no `stepBlasts` (its `room()` is wall-clock), no `world.dent`. Each job is made directly and
// stepped by a count budget to its end, its writes applied between calls as `stepBlasts` does (`writeBricks(…, holds)`, then
// `plastic.refresh`), and run again at a second budget: the script fails if the result differs, so the golden holds the end state only
// (the port's budgets stay its own), plus a trace at the oracle's own budget. Dumped:
//   scalars    `dentSize` over energies × masses, `breakReach`, `crashMarks`, `crashRestitution`; samples of `Math.pow(x, 1.5)`, `** 2`,
//              `Math.atan2`, `Math.cbrt`, `Math.exp`, `Math.hypot` (invariant 14 names none of them: which ones Rust's f64 matches);
//   planeAt    `planeAt` of tilted planes;
//   bodies     three bodies by recipe (`block`: solid steel 96³; `box`: a steel shell 2 cells thick, 128 × 64 × 160; `cab`: a shell with a
//              floor, an engine block, a glass pane and an aluminium roof, 96 × 64 × 128), their bricks (the port rebuilds them first);
//   nets       `PlasticNet.fill` of each body, `PlasticNet.plane` depths;
//   dents      `DentJob` (straight, oblique, on a side);
//   crushes    `CrushJob` (a post's footprint on the shell, a solid block's fallback, an oblique blow from the ground, a shaped crush on
//              an obstacle, a rotated body);
//   tears      `TearJob` (along z, a near-vertical blow);
//   flattens   `FlattenJob` (brick columns pressed to the track, to a belly), `flatAt`;
//   ploughs    `ploughGround` on a stub ground of 4 × 4 columns of 64 × 96 × 64 (snow over soil over stone, one column of stone to its
//              top, negative voxels), its budget `PLOUGH_CELLS` (2 000) a call, 10 calls of 1/60 s, the boxes moved on by their velocity
//              (a straight fall, a box along z at 8 and 20 m/s, a turned and tilted box across a column's seam, two boxes in a call);
//   berms      `BermJob` of a sphere crater and of a shaped one with its way, one leaving the ground (cells lost).
// Bricks as felling's: FNV-1a 64 of each brick's 4 096 cells, `u<m>` for a uniform brick. Read by `crates/tp-physics/tests/crash_oracle.rs`.
//   node tools/oracle/dump_crash.mjs [out.json]        (from the worktree's root; the oracle is only read)
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { execSync } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/crash/crash-golden.json', import.meta.url));
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { buildWorld } = await imp('src/engine/world/scene.js');
const { DentJob, dentSize, breakReach, CRUSH_STIFFNESS } = await imp('src/engine/physics/dent.js');
const { PlasticNet, CrushJob, FlattenJob, planeAt, LATTICE } = await imp('src/engine/physics/plastic.js');
const { TearJob, TEAR_LEAST } = await imp('src/engine/physics/tear.js');
const { ploughGround } = await imp('src/engine/physics/plough.js');
const { BermJob } = await imp('src/engine/physics/berm.js');
const { Craters, shapeWords } = await imp('src/engine/chunk/craters.js');
const { crashMarks, crashRestitution } = await imp('src/engine/physics/vehicles.js');
const { materialIndex } = await imp('src/engine/voxel/materials.js');
const { brickKey } = await imp('src/engine/voxel/volume.js');
const { legacy } = await imp('src/engine/legacy.js');
if (legacy.size) throw Error('legacy paths on: ' + [...legacy].join(','));

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bricksOf = (v) => {
  const keys = [...v.bricks.keys(), ...[...v.uniform].filter(([, m]) => m).map(([k]) => k)].sort((a, b) => a - b);
  return keys.map((k) => [k, v.uniformAt(k) ? 'u' + v.uniformAt(k) : fnv(v.cellsToRead(k))]);
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// The face along 9 × 3 lines across the blow's axis a (its largest component; u along (a + 1) % 3 at floor((i + 0.5) n / 9), v along
// (a + 2) % 3 at floor((j + 0.5) n / 3)): the first cell with matter counted from the side the blow comes from (the k-th cell at a:
// s > 0 ? k : n - 1 - k, as `planeAt`), -1 none. Readable probes of a body after a job: [u, v, k].
const probe = (o, push) => {
  const p = push.map(Math.abs),
    a = p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2,
    s = push[a] >= 0 ? 1 : -1,
    b = (a + 1) % 3,
    c = (a + 2) % 3,
    n = o.dims[a],
    v = o.volume,
    q = [0, 0, 0],
    lines = [];
  for (let i = 0; i < 9; i++)
    for (let j = 0; j < 3; j++) {
      (q[b] = Math.floor(((i + 0.5) * o.dims[b]) / 9)), (q[c] = Math.floor(((j + 0.5) * o.dims[c]) / 3));
      let k = 0;
      for (; k < n; k++) {
        q[a] = s > 0 ? k : n - 1 - k;
        if (v.get(q[0], q[1], q[2])) break;
      }
      lines.push([q[b], q[c], k < n ? k : -1]);
    }
  return lines;
};
// (a deterministic LCG, as dump_loose_throw's)
let seed = 7;
const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;

const M = {};
for (const n of ['steel', 'glass', 'aluminium', 'concrete', 'snow', 'packed-snow', 'soil', 'stone']) M[n] = materialIndex(n);

// ---- scalars
const energies = [0, 1, 25, 50, 400, 1e3, 2e3, 1e4, 3.2e4, 4e4, 6.5e4, 1e5, 146250, 2.6e5, 4.06e5, 5.5e5, 1e6, 3e6, 1e7];
const masses = [1, 50, 260, 650, 1300, 2000, 13000, 30000];
const speeds = [0, 1, 4, 7, 8, 10, 12, 14, 15, 20, 25, 35, 50, 80];
const scalars = {
  crushStiffness: CRUSH_STIFFNESS,
  tearLeast: TEAR_LEAST,
  energies,
  masses,
  speeds,
  dentSize: energies.map((e) => masses.map((m) => { const s = dentSize(e, m); return [s.depth, s.radius, s.zone]; })),
  breakReach: energies.map((e) => breakReach(e)),
  crashMarks: energies.map((e) => { const c = crashMarks(e); return [c.ground, c.dent]; }),
  crashRestitution: speeds.map((s) => crashRestitution(s)),
};
const math = { pow15: [], pow2: [], atan2: [], cbrt: [], exp: [], hypot2: [], hypot3: [] };
for (let i = 0; i < 300; i++) {
  const f = Math.fround(i < 100 ? i / 99 : rnd());
  math.pow15.push([f, Math.pow(f, 1.5)]);
  const x = (rnd() - 0.5) * 300;
  math.pow2.push([x, x ** 2]);
  const ay = i % 50 === 0 ? 0 : (rnd() - 0.5) * 80,
    ax = i % 37 === 0 ? 0 : (rnd() - 0.5) * 80;
  math.atan2.push([ay, ax, Math.atan2(ay, ax)]);
  const c = rnd() * 1e4;
  math.cbrt.push([c, Math.cbrt(c)]);
  const s = -rnd() * 8;
  math.exp.push([s, Math.exp(s)]);
  const h = [(rnd() - 0.5) * 30, (rnd() - 0.5) * 30, (rnd() - 0.5) * 30];
  math.hypot2.push([h[0], h[2], Math.hypot(h[0], h[2])]);
  math.hypot3.push([...h, Math.hypot(h[0], h[1], h[2])]);
}

// ---- planeAt
const planes = [];
for (let i = 0; i < 64; i++) {
  const n = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
    l = Math.hypot(n[0], n[1], n[2]),
    nrm = n.map((x) => x / l),
    a = Math.abs(nrm[0]) >= Math.abs(nrm[1]) && Math.abs(nrm[0]) >= Math.abs(nrm[2]) ? 0 : Math.abs(nrm[1]) >= Math.abs(nrm[2]) ? 1 : 2,
    P = [rnd() * 160, rnd() * 64, rnd() * 160],
    len = [128, 64, 160][a],
    u = Math.floor(rnd() * 160) + 0.5,
    v = Math.floor(rnd() * 64) + 0.5,
    d = rnd() * 80;
  planes.push([nrm, P, a, len, u, v, d, planeAt(nrm, P, a, len, u, v, d)]);
}

// ---- bodies (in the object's voxels; the Rust test has the same recipes)
const shell = (d, x, y, z) => x < 2 || y < 2 || z < 2 || x >= d[0] - 2 || y >= d[1] - 2 || z >= d[2] - 2;
const RECIPES = {
  block: { dims: [96, 96, 96], cell: () => M.steel },
  box: { dims: [128, 64, 160], cell: (x, y, z) => (shell([128, 64, 160], x, y, z) ? M.steel : 0) },
  cab: {
    dims: [96, 64, 128],
    cell: (x, y, z) => {
      if (y >= 62) return M.aluminium;
      if (shell([96, 64, 128], x, y, z)) return M.steel;
      if (y < 5) return M.steel;
      if (x >= 32 && x < 64 && y < 29 && z >= 92 && z < 120) return M.steel;
      if (z >= 84 && z < 86 && y >= 34) return M.glass;
      return 0;
    },
  },
};
const fill = (o, recipe) => {
  const v = o.materialize(),
    d = o.dims;
  for (let bz = 0; bz < d[2] / 16; bz++)
    for (let by = 0; by < d[1] / 16; by++)
      for (let bx = 0; bx < d[0] / 16; bx++) {
        const cells = new Uint8Array(4096);
        for (let i = 0; i < 4096; i++) cells[i] = recipe(bx * 16 + (i & 15), by * 16 + ((i >> 4) & 15), bz * 16 + (i >> 8));
        v.replaceBrick(brickKey(bx, by, bz), cells);
      }
  return o;
};
// A world of these objects ([id, recipe or null for solid concrete of dims, position, rotation]), each filled by its recipe.
const world = (list) => {
  const w = buildWorld({
    format: 'voxel-scene/1',
    name: 'crash-bodies',
    seed: 1,
    objects: list.map(([id, r, position, rotation, dims]) => ({ id, name: id, mode: 'STATIC', generator: { type: 'solid' }, material: r ? 'steel' : 'concrete', dims: r ? RECIPES[r].dims : dims, position, ...(rotation ? { rotation } : {}) })),
  });
  for (const [id, r] of list) if (r) fill(w.object(id), RECIPES[r].cell);
  return w;
};
const bodies = {};
for (const name of Object.keys(RECIPES)) {
  const o = world([[name, name, [0, 0, 0]]]).object(name);
  bodies[name] = { dims: o.dims, count: o.volume.count, bricks: bricksOf(o.volume) };
}

// ---- plastic nets
const nets = { fill: {}, planes: [] };
for (const name of Object.keys(RECIPES)) {
  const o = world([[name, name, [0, 0, 0]]]).object(name),
    net = new PlasticNet(o.volume, o.dims);
  nets.fill[name] = { n: net.n, fill: [...net.fill] };
  for (const [a, P, nrm] of [
    [2, [64, 32, o.dims[2]], [0, 0, -1]],
    [2, [37.5, 21.25, o.dims[2] - 0.5], [0.2, -0.1, -0.97467943448089638]],
    [0, [0, 30, 60], [1, 0, 0]],
    [1, [40, o.dims[1], 50], [0.1, -0.99, 0.0994987]],
  ])
    for (const energy of [2e3, 1e4, 4e4, 1.5e5])
      for (const foot of [null, 'post']) {
        const nu = net.n[(a + 1) % 3],
          nv = net.n[(a + 2) % 3],
          mask = foot ? new Uint8Array(nu * nv).map((_, i) => ((i % nu) >= 1 && (i % nu) <= 2 ? 1 : 0)) : null;
        nets.planes.push({ body: name, a, P, nrm, energy, foot: mask ? [...mask] : null, depth: net.plane(a, P, nrm, energy, mask) });
      }
}

// ---- jobs
const SIZE_TEST = { depth: 0.2, radius: 0.4, zone: 0.5 };
// A dent or crush stepped to its end at `budget`, its writes applied between calls (stepBlasts): its trace and its end.
const run = (o, job, budget) => {
  const trace = [];
  for (let calls = 0; !job.done; calls++) {
    if (calls > 100000) throw Error('a job that never ends');
    const writes = job.step(budget);
    if (writes.length) {
      o.writeBricks(writes, null, null, true);
      if (o.plastic) o.plastic.refresh(o.volume, writes.map((w) => w[0]));
    }
    trace.push([writes.length, job.changed, job.travel ? job.travel() : 0]);
  }
  return trace;
};
const dents = [];
// (`energy`: the blow's, ½ m v²; the size dentSize's of it for 1 300 kg, but the straight one's dent.test's (0.2 m deep: Campbell's for
// 20 kJ, its radius and zone its own))
for (const [name, body, point, push, energy, size] of [
  ['straight', 'block', [0.48, 0.48, 0.96], [0, 0, -1], 20000, SIZE_TEST],
  ['oblique', 'block', [0.413, 0.527, 0.96], [0.3, -0.25, -1], 146250, dentSize(146250, 1300)],
  ['side', 'box', [0, 0.3, 0.8], [1, 0.1, 0.05], 4e4, dentSize(4e4, 1300)],
]) {
  const end = [];
  let trace = null;
  for (const budget of [32000, 4096]) {
    const o = world([[body, body, [0, 0, 0]]]).object(body),
      job = new DentJob(o, point, push, size),
      t = run(o, job, budget);
    trace ??= t;
    end.push({ changed: job.changed, count: o.volume.count, faces: probe(o, push), bricks: bricksOf(o.volume) });
  }
  if (!same(end[0], end[1])) throw Error('dent ' + name + ': the budget changes it');
  dents.push({ name, body, point, push, energy, size, budget: 32000, trace, ...end[0] });
  console.log('dent', name, 'changed', end[0].changed, 'count', bodies[body].count, '->', end[0].count);
}

const crushes = [];
const post = [[0.32, -1, -1], [0.96, 2, 3]];
for (const c of [
  { name: 'post', body: 'box', point: [0.64, 0.32, 1.6], push: [0, 0, -1], energy: 40000, foot: post, size: SIZE_TEST },
  { name: 'solid', body: 'block', point: [0.48, 0.48, 0.96], push: [0, 0, -1], energy: 40000, foot: null, size: SIZE_TEST },
  { name: 'ground', body: 'box', point: [0.517, 0.29, 1.6], push: [0.25, -0.15, -1], energy: 25000, foot: null, size: dentSize(25000, 1300) },
  { name: 'from-under', body: 'cab', point: [0.47, 0, 0.62], push: [0.05, 1, -0.1], energy: 30000, foot: null, size: dentSize(30000, 1300) },
  { name: 'obstacle', body: 'cab', point: [0.49, 0.3, 1.28], push: [0, 0, -1], energy: 60000, obstacle: { at: [0.331, -0.05, 1.2734], dims: [32, 64, 32] }, size: dentSize(60000, 1300) },
  { name: 'rotated', body: 'cab', at: [1.0, 0.2, -0.5], rotation: [0, Math.sin(0.15), 0, Math.cos(0.15)], point: null, push: null, energy: 80000, footLocal: [[0.18, -0.2, 1.1], [0.71, 0.9, 1.6]], local: [0.453, 0.317, 1.28], localPush: [0.07, -0.02, -1], size: dentSize(80000, 1300) },
]) {
  const end = [];
  let trace = null,
    given = null;
  for (const budget of [32000, 9000]) {
    const list = [[c.body, c.body, c.at ?? [0, 0, 0], c.rotation ?? null]];
    if (c.obstacle) list.push(['obstacle', null, c.obstacle.at, null, c.obstacle.dims]);
    const w = world(list),
      o = w.object(c.body),
      obstacle = c.obstacle ? w.object('obstacle') : null;
    if (obstacle) obstacle.materialize();
    o.plastic = new PlasticNet(o.volume, o.dims);
    // (the point and push of the blow in the body's frame, as `world.dent` gives them; the footprint in the world)
    let point = c.point,
      push = c.push,
      foot = c.foot;
    if (c.local) {
      point = c.local;
      push = c.localPush;
      const corners = [];
      for (let k = 0; k < 8; k++) corners.push(o.toWorld([c.footLocal[k & 1][0], c.footLocal[(k >> 1) & 1][1], c.footLocal[k >> 2][2]]));
      foot = [[0, 1, 2].map((e) => Math.min(...corners.map((q) => q[e]))), [0, 1, 2].map((e) => Math.max(...corners.map((q) => q[e])))];
    }
    if (obstacle) foot = obstacle.bounds().map((p) => [...p]);
    given ??= { point, push, foot, position: o.position, rotation: o.rotation, obstacle: obstacle ? { position: obstacle.position, dims: obstacle.dims, bricks: bricksOf(obstacle.volume) } : null };
    const job = new CrushJob(o, point, push, c.energy, foot, c.size, obstacle),
      t = run(o, job, budget);
    trace ??= t;
    end.push({ solid: job.solid, changed: job.changed, lost: job.lost, folded: job.folded, depth: job.depth, a: job.a, cols: job.cols.length, range: job.range, travel: job.travel(), lines: job.lines, count: o.volume.count, faces: probe(o, push), bricks: bricksOf(o.volume), fill: [...o.plastic.fill] });
  }
  if (!same(end[0], end[1])) {
    const diff = Object.keys(end[0]).filter((k) => !same(end[0][k], end[1][k]));
    throw Error('crush ' + c.name + ': the budget changes ' + diff.join(', '));
  }
  crushes.push({ name: c.name, body: c.body, energy: c.energy, size: c.size, ...given, budget: 32000, trace, ...end[0] });
  console.log('crush', c.name, 'solid', end[0].solid, 'depth', end[0].depth.toFixed(2), 'changed', end[0].changed, 'folded', end[0].folded, 'lost', end[0].lost, 'travel', end[0].travel.toFixed(3), 'count', bodies[c.body].count, '->', end[0].count);
}

const tears = [];
for (const c of [
  { name: 'front', body: 'box', point: [0.64, 0.32, 1.6], push: [0, 0, -1], speed: 20 },
  { name: 'roof', body: 'cab', point: [0.41, 0.64, 0.73], push: [0.1, -1, 0.05], speed: 16 },
  { name: 'oblique', body: 'cab', point: [0.96, 0.27, 0.35], push: [-1, -0.2, 0.3], speed: 30 },
]) {
  const size = dentSize(0.5 * 1300 * c.speed * c.speed, 1300),
    radius = 0.35 * size.radius,
    depth = size.depth + 0.25,
    end = [];
  for (const most of [8, 1]) {
    const o = world([[c.body, c.body, [0, 0, 0]]]).object(c.body),
      job = new TearJob(o, c.point, c.push, radius, depth);
    for (let calls = 0; !job.done; calls++) {
      if (calls > 100000) throw Error('a tear that never ends');
      const writes = job.step(most);
      if (writes.length) o.writeBricks(writes, null, null, true);
    }
    end.push({ cut: job.cut, pieceCells: job.pieceCells, seed: job.seed, shards: job.shards, piece: job.pieceBricks.map(([k, b]) => [k, fnv(b)]).sort((a, b) => a[0] - b[0]), count: o.volume.count, faces: probe(o, c.push), bricks: bricksOf(o.volume) });
  }
  if (!same(end[0], end[1])) throw Error('tear ' + c.name + ': the budget changes it');
  tears.push({ name: c.name, body: c.body, point: c.point, push: c.push, speed: c.speed, radius, depth, most: 8, ...end[0] });
  console.log('tear', c.name, 'cut', end[0].cut, 'piece', end[0].pieceCells, 'count', bodies[c.body].count, '->', end[0].count);
}

const flattens = [];
for (const c of [
  { name: 'tracks', body: 'cab', press: [[0, 2, 0], [1, 2, 0], [0, 3, 0], [1, 3, 0], [4, 2, 0], [5, 2, 0], [2, 4, 20], [3, 4, 20], [2, 5, 33.5], [3, 2, 9]] },
  { name: 'belly', body: 'box', press: [[2, 3, 12], [3, 3, 12], [4, 3, 12], [2, 4, 0], [3, 4, 0], [4, 4, 0], [2, 4, 30], [7, 9, 0]] },
]) {
  const end = [];
  let flat = null;
  for (const budget of [32000, 2000]) {
    const o = world([[c.body, c.body, [0, 0, 0]]]).object(c.body);
    o.plastic = new PlasticNet(o.volume, o.dims);
    const job = new FlattenJob(o),
      pressed = c.press.map(([bx, bz, limit]) => job.press(bx, bz, limit));
    for (let calls = 0; !job.done; calls++) {
      if (calls > 100000) throw Error('a flattening that never ends');
      const writes = job.step(budget);
      if (writes.length) o.writeBricks(writes, null, null, true), o.plastic.refresh(o.volume, writes.map((w) => w[0]));
    }
    flat ??= [];
    if (!flat.length) for (let z = 0; z <= o.dims[2]; z += 7) for (let x = 0; x <= o.dims[0]; x += 5) flat.push([x + 0.5, z + 0.5, job.flatAt(x + 0.5, z + 0.5)]);
    end.push({ pressed, changed: job.changed, count: o.volume.count, faces: probe(o, [0, -1, 0]), bricks: bricksOf(o.volume) });
  }
  if (!same(end[0], end[1])) throw Error('flatten ' + c.name + ': the budget changes it');
  flattens.push({ name: c.name, body: c.body, press: c.press, budget: 32000, flatAt: flat, ...end[0] });
  console.log('flatten', c.name, 'changed', end[0].changed, 'count', bodies[c.body].count, '->', end[0].count);
}

// ---- the stub ground: columns of 64 × 96 × 64 at x and z in [-64, 192) ground voxels, snow over soil over stone
const G = { origin: [-0.64, -0.4, -0.64], columns: [-1, 0, 1, 2], dims: [64, 96, 64], stone: [2, -1] };
const groundCell = (i, j, x, y, z) => {
  const gx = i * 64 + x,
    gz = j * 64 + z,
    top = 50 + ((gx >> 4) & 3) + (((gz + 8) >> 5) & 1);
  if (i === G.stone[0] && j === G.stone[1]) return y <= top ? M.stone : 0;
  return y < 16 ? M.stone : y < 40 ? M.soil : y <= top ? M.snow : 0;
};
const ground = () => {
  const list = [];
  for (const j of G.columns) for (const i of G.columns) list.push([`col_${i}_${j}`, i, j]);
  const w = buildWorld({
    format: 'voxel-scene/1',
    name: 'crash-ground',
    seed: 1,
    objects: list.map(([id, i, j]) => ({ id, name: id, mode: 'STATIC', generator: { type: 'solid' }, material: 'stone', dims: G.dims, position: [G.origin[0] + i * 0.64, G.origin[1], G.origin[2] + j * 0.64] })),
  });
  const cols = new Map();
  for (const [id, i, j] of list) {
    const o = w.object(id);
    fill(o, (x, y, z) => groundCell(i, j, x, y, z));
    cols.set(i + ',' + j, o);
  }
  const stub = {
    origin: G.origin,
    columnAt: (p) => cols.get(Math.floor((p[0] - G.origin[0]) / 0.64) + ',' + Math.floor((p[2] - G.origin[2]) / 0.64)) ?? null,
  };
  return { stub, cols };
};
const groundBricks = (cols) => {
  const outCols = {};
  for (const [k, o] of cols) outCols[k] = bricksOf(o.volume);
  return outCols;
};
const g0 = ground();
const groundBefore = groundBricks(g0.cols);
// (the bricks of each column changed from the ground before: [column, key, hash or 0 when emptied])
const changedBricks = (cols) => {
  const outList = [];
  for (const [k, o] of cols) {
    const was = new Map(groundBefore[k]),
      now = new Map(bricksOf(o.volume));
    for (const key of new Set([...was.keys(), ...now.keys()])) if (was.get(key) !== now.get(key)) outList.push([k, key, now.get(key) ?? 0]);
  }
  return outList.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]));
};
const yaw = (deg) => [0, Math.sin((deg * Math.PI) / 360), 0, Math.cos((deg * Math.PI) / 360)];
const mulQ = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const roll = (deg) => [0, 0, Math.sin((deg * Math.PI) / 360), Math.cos((deg * Math.PI) / 360)];
const PLOUGH_CELLS = 2000;
const ploughs = [];
for (const c of [
  { name: 'along', boxes: [{ center: [0.3, 0.17, 0.2], q: [0, 0, 0, 1], half: [0.4, 0.15, 0.6], v: [0, 0, 8] }] },
  { name: 'fast', boxes: [{ center: [0.3, 0.17, 0.2], q: [0, 0, 0, 1], half: [0.4, 0.15, 0.6], v: [0, 0, 20] }] },
  { name: 'fall', boxes: [{ center: [-0.2, 0.15, -0.1], q: [0, 0, 0, 1], half: [0.5, 0.15, 0.5], v: [0.05, -3, 0.1] }] },
  { name: 'turned', boxes: [{ center: [0.9, 0.16, 0.9], q: mulQ(yaw(30), roll(10)), half: [0.3, 0.12, 0.7], v: [5, -0.5, 4] }] },
  {
    name: 'two',
    boxes: [
      { center: [-0.25, 0.16, 0.6], q: [0, 0, 0, 1], half: [0.6, 0.1, 0.25], v: [0, 0, 12] },
      { center: [1.0, 0.16, -0.95], q: [0, 0, 0, 1], half: [0.2, 0.12, 0.2], v: [0, 0, 12] },
    ],
  },
]) {
  const { stub, cols } = ground(),
    calls = [];
  // (a step of 1/60 s a call: each box moved on by its velocity, its centres given in the golden; the particles thrown in a call as
  // [throws, cells, FNV-1a 64 over the bytes of each throw in order: its column's i and j and its entries as Int32, its centre as Float64])
  for (let i = 0; i < 10; i++) {
    const boxes = c.boxes.map((b) => ({ ...b, center: b.center.map((x, k) => x + (b.v[k] * i) / 60) })),
      bytes = [];
    let throws = 0,
      cells = 0;
    const r = ploughGround(stub, boxes, PLOUGH_CELLS, (o, entries, center) => {
      throws++;
      cells += entries.length;
      const [, ci, cj] = o.id.split('_').map(Number);
      bytes.push(...new Uint8Array(new Int32Array([ci, cj, ...entries.flat()]).buffer), ...new Uint8Array(new Float64Array(center).buffer));
    });
    calls.push({ centers: boxes.map((b) => b.center), carved: r.carved, laid: r.laid, thrown: r.thrown, bricks: r.bricks, packed: r.packed, kg: r.kg, boxes: r.boxes, throws: [throws, cells, fnv(bytes)] });
    if (r.laid + r.thrown !== r.carved) throw Error('plough ' + c.name + ': matter lost');
  }
  ploughs.push({ name: c.name, boxes: c.boxes, budget: PLOUGH_CELLS, step: 1 / 60, calls, changed: changedBricks(cols) });
  console.log('plough', c.name, 'calls', calls.length, 'carved', calls.reduce((s, x) => s + x.carved, 0), 'laid', calls.reduce((s, x) => s + x.laid, 0), 'packed', calls.reduce((s, x) => s + x.packed, 0));
}

const berms = [];
for (const c of [
  { name: 'sphere', crater: [40, 54, 60, 30, 2], cells: 6000, way: null },
  { name: 'shaped', crater: [150, 54, 100, 45, 2, ...shapeWords(45, { along: [1, 0, 0.5], stretch: 1.6, flat: 0.6, rough: 8 })], cells: 15000, way: [0.6 * (1 / Math.hypot(1, 0.5)), 0.6 * (0.5 / Math.hypot(1, 0.5))] },
  { name: 'edge', crater: [-40, 54, 170, 36, 2], cells: 9000, way: null },
]) {
  const end = [];
  let trace = null;
  for (const budget of [6000, 1e9]) {
    const { stub, cols } = ground(),
      craters = new Craters(0);
    craters.add(c.crater);
    const job = new BermJob(stub, { craters, index: 0, reachOf: M.snow, matter: M.snow, cells: c.cells, way: c.way }),
      t = [];
    for (let calls = 0; !job.done; calls++) {
      if (calls > 100000) throw Error('a berm that never ends');
      t.push([job.step(budget), job.laid, job.lost]);
    }
    trace ??= t;
    end.push({ laid: job.laid, lost: job.lost, box: job.box(), most: job.most, changed: changedBricks(cols) });
  }
  if (!same(end[0], end[1])) throw Error('berm ' + c.name + ': the budget changes it');
  berms.push({ name: c.name, crater: c.crater, reachOf: M.snow, matter: M.snow, cells: c.cells, way: c.way, budget: 6000, trace, ...end[0] });
  console.log('berm', c.name, 'laid', end[0].laid, 'lost', end[0].lost, 'bricks', end[0].changed.length);
}

const rev = execSync('git -C ' + oracle + ' rev-parse --short HEAD').toString().trim();
const golden = { oracle: rev, lattice: LATTICE, materials: M, scalars, math, planeAt: planes, bodies, nets, dents, crushes, tears, flattens, ground: { ...G, bricks: groundBefore }, ploughs, berms };
mkdirSync(dirname(out), { recursive: true });
const text = JSON.stringify(golden);
writeFileSync(out, text);
console.log('wrote', out, (text.length / 1024).toFixed(0), 'KB');
