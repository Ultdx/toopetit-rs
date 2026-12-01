// The oracle's footprints, ruts and vehicles' pure parts (`imprint.ts`, `vehicles.ts`), the goldens of the port's `imprint.rs` and
// `vehicles.rs`. In the scene `test-vehicles` (Rapier, no GPU), as `tests/vehicle-bench.mjs` drives it:
// - `tables`: each matter's imprint as the stamps read it, `sinkage`, `compaction` and `wheelContact` over grids;
// - `gait`: a character walking then running across the crest's snow, each step's feet before and after, grounded, and the footfalls
//   `Gait.step` gave;
// - `tasks`: press calls, each as the self-contained task a generation worker gets (`gatherPrints`: the bricks its stamps may read,
//   copied) and its reply (`pressTask`: each stamp's result, the boxes, every cell changed with its matter before and after): the
//   walker's footfalls (and the parked vehicles' settling), then a car and a tank driven by the bench's scripts (ruts: first and swept
//   wheel stamps, a track's);
// - `probes`: `GroundProbe.height` and `smooth` over some of those columns after their stamps, and over a column not loaded (a stub
//   relief);
// - `pilots`: `pilotControls` (a car, a tank, a plane on an autopilot's path, each step's inputs and the controls and point it gave)
//   and `resample` through `Vehicles.command`, plus cases drawn at random.
// Writes `crates/tp-physics/tests/data/prints.json.gz`.
//   node tools/oracle/dump_prints.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { initializePhysics } = await imp('src/adapters/rapier/physics-world.js');
const { materials } = await imp('src/engine/voxel/materials.js');
const { sinkage, compaction, wheelContact, gatherPrints, pressTask, pressGround, GroundProbe, Gait } = await imp('src/engine/physics/imprint.js');
const { pilotControls, Vehicles, trackSpeeds, trackDrive, aero, groundGrip } = await imp('src/engine/physics/vehicles.js');
const { SparseVolume } = await imp('src/engine/voxel/volume.js');

const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/prints.json.gz', import.meta.url));
const base = pathToFileURL(oracle + 'scenes/');
const b64 = (u8) => Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');

// ---- tables
const imprinting = [];
for (let m = 0; m < 256; m++) {
  const e = materials[m];
  if (!e?.imprint) continue;
  imprinting.push({ m, id: e.id, density: e.density, imprint: e.imprint });
}
const tables = { matters: imprinting, sinkage: [], compaction: [], wheel: [] };
for (const { m } of imprinting) {
  for (let k = 0; k <= 60; k++) {
    const p = 500 * 1.17 ** k;
    tables.sinkage.push([m, p, sinkage(m, p)]);
  }
  for (const z of [0, 0.004, 0.01, 0.023, 0.05, 0.11, 0.2, 0.3])
    for (const width of [0.105, 0.22, 0.5]) tables.compaction.push([m, z, width, compaction(m, z, width)]);
  for (const load of [300, 1500, 3200, 6000, 24000, 60000])
    for (const [radius, width, least] of [[0.33, 0.22, 0.0825], [0.4, 0.5, 0.1], [0.25, 0.18, 0.0625], [0.33, 0.22, 0.05]]) {
      const c = wheelContact(m, load, radius, width, least);
      tables.wheel.push([m, load, radius, width, least, c.z, c.p, c.length]);
    }
}

// ---- press tasks: each `w.press` call as a task and its reply (then pressed as the world does, its results checked against the reply's)
const tasks = [];
function watch(w, label, keep) {
  const t = w.terrain,
    press = w.press.bind(w);
  let calls = 0;
  w.press = (list, results) => {
    const k = calls++;
    if (keep(k, list)) {
      const g = gatherPrints(t, list, null);
      if (g) {
        const reply = pressTask(g.task);
        const mine = [];
        const n = press(list, mine);
        const same = JSON.stringify(mine.map((r) => [r.sink, r.resist, r.ground, r.cells, r.stamped, r.length, r.ahead])) === JSON.stringify(reply.results.map((r) => [r.sink, r.resist, r.ground, r.cells, r.stamped, r.length, r.ahead]));
        if (!same || n !== reply.cells) throw Error(`${label} call ${k}: the task's reply is not the world's press`);
        if (results) results.push(...mine);
        const task = g.task,
          again = pressLogged(task),
          rep = (r) => JSON.stringify([r.results, r.boxes, r.cells, r.changes.map((c) => [c.id, c.key, Array.from(c.idx), Array.from(c.before), Array.from(c.after)])]);
        if (rep(again) !== rep(reply)) throw Error(`${label} call ${k}: pressed again over the logged bricks, not the task's reply`);
        tasks.push({
          label,
          call: k,
          tick: w.tick,
          read: again.read,
          raw: task,
          reply: {
            results: reply.results,
            boxes: reply.boxes,
            cells: reply.cells,
            changes: reply.changes.map((c) => ({ id: c.id, key: c.key, idx: Array.from(c.idx), before: Array.from(c.before), after: Array.from(c.after) })),
          },
        });
        return n;
      }
    }
    return press(list, results);
  };
}


// A task's columns as `pressTask` makes them, each volume's bricks read logged (`read`: column index → brick keys): what a stamp reads,
// the only bricks kept in the golden (a track's first stamp copies some 2 MB of bricks it never reads).
function taskColumns(task) {
  const [gx0, , gz0] = task.origin,
    byColumn = new Map(),
    keyOf = (cx, cz) => cx * 65536 + cz,
    read = task.columns.map(() => new Set());
  const columns = task.columns.map((c, i) => {
    const v = new SparseVolume(c.dims),
      seen = read[i],
      bricks = v.bricks,
      get = bricks.get.bind(bricks);
    bricks.get = (k) => (seen.add(k), get(k));
    const o = { id: c.id, position: c.position, dims: c.dims, floor: c.floor, volume: v };
    byColumn.set(keyOf(Math.round(((c.position[0] - gx0) * 100) / 64), Math.round(((c.position[2] - gz0) * 100) / 64)), o);
    return o;
  });
  for (let i = 0, d = 0; i < task.bricks.length; i += 3) {
    const v = columns[task.bricks[i]].volume,
      key = task.bricks[i + 1],
      m = task.bricks[i + 2];
    if (m) v.uniform.set(key, m);
    else v.bricks.set(key, task.data.slice(d * 4096, ++d * 4096));
  }
  return { columns, read, columnAt: (p) => byColumn.get(keyOf(Math.floor(((p[0] - gx0) * 100) / 64), Math.floor(((p[2] - gz0) * 100) / 64))) ?? null };
}
function pressLogged(task) {
  const c = taskColumns(task),
    results = [],
    r = pressGround({ origin: task.origin, columnAt: c.columnAt }, task.stamps, results, 'record');
  return { results, boxes: r.boxes, cells: r.cells, changes: r.changes, read: c.read };
}

// ---- the walker (and the gait)
const w0 = buildWorld(await loadScene('test-vehicles', base)),
  start = [40, 6.5, -10];
w0.stream([start], { all: true });
await initializePhysics(w0);
const p0 = w0.physics;
watch(w0, 'walk', (k, list) => list.some((s) => s.foot) || k < 6);
const c = p0.spawnCharacter(start);
// (the gait's inputs at each step: the character's feet before and after it and whether it stands, as `footfalls` reads them)
const gaitSteps = [];
const shadow = new Gait();
let last = [...c.position];
const step0 = async () => {
  await p0.step(1 / 60);
  const outs = [];
  shadow.step(last, c.position, c.grounded, 1 / 60, outs);
  gaitSteps.push({ before: last, after: [...c.position], grounded: c.grounded, stamps: outs });
  last = [...c.position];
  if (w0.tick % 3 === 0) w0.stream([c.position], { budget: 4 });
};
for (let i = 0; i < 30; i++) await step0();
for (const [speed, seconds] of [[1.6, 8], [4.2, 4]]) {
  c.input = { move: [0, 1], speed, jump: false };
  for (let i = 0; i < seconds * 60; i++) await step0();
}
c.input = { move: [0, 0], speed: 0, jump: true };
for (let i = 0; i < 3; i++) await step0();
c.input = { move: [0, 0], speed: 0, jump: false };
for (let i = 0; i < 60; i++) await step0();
// (the shadow gait's footfalls are the character's own: checked)
{
  const own = gaitSteps.flatMap((s) => s.stamps),
    pressed = tasks.filter((t) => t.label === 'walk').flatMap((t) => t.raw.stamps).filter((s) => s.foot);
  if (JSON.stringify(own) !== JSON.stringify(pressed)) throw Error(`the shadow gait's ${own.length} footfalls are not the character's ${pressed.length}`);
  console.log('walk:', gaitSteps.length, 'steps,', own.length, 'footfalls;', tasks.length, 'tasks');
}

// ---- the probes: over the walk's last footfall tasks' columns, their stamps pressed (the reply's changes), at points around each stamp
function groundOf(t, relief) {
  const c = taskColumns(t.raw);
  for (const ch of t.reply.changes) {
    const o = c.columns.find((x) => x.id === ch.id),
      b = o.volume.brickData(ch.key);
    for (let j = 0; j < ch.idx.length; j++) b[ch.idx[j]] = ch.after[j];
    o.volume.bricks.set(ch.key, b);
    o.volume.uniform.delete(ch.key);
  }
  for (const r of c.read) r.clear();
  return { read: c.read, ground: { origin: t.raw.origin, columnAt: c.columnAt, surfaceAt: relief } };
}
// (the stub relief where no column is loaded: a plane tilted along x)
const relief = (x, z) => (z > 1000 ? null : 5 + 0.13 * x - 0.02 * z);
const probes = [];
function probeTask(t) {
  const { read, ground } = groundOf(t, relief),
    probe = new GroundProbe(ground),
    s = t.raw.stamps[0],
    rows = [];
  let r = 1;
  for (let k = 0; k < 160; k++) {
    // (a spiral of points around the stamp, over its columns and past them, at heights from just above the ground to deep in it)
    r = (r * 1103515245 + 12345) >>> 0;
    const a = (k / 160) * 37.7,
      d = 0.02 + (k / 160) * 0.9,
      x = s.at[0] + Math.cos(a) * d,
      z = s.at[2] + Math.sin(a) * d,
      y = s.at[1] + 0.3 - (r % 50) * 0.01,
      reach = [0.6, 1.2, 0.05, 2][k % 4],
      h = probe.height(x, y, z, reach),
      hm = probe.matter,
      sm = probe.smooth(x, y, z, reach),
      smm = probe.matter;
    rows.push([x, y, z, reach, h, hm, sm, smm]);
  }
  // (and where no column is: the relief's height under the start of the reach, or none)
  for (const [x, y, z, reach] of [[s.at[0] + 100, 30, s.at[2], 60], [s.at[0] + 100, 30, s.at[2], 1], [s.at[0] - 100, -10, s.at[2] + 50, 20], [5, 5.7, 2000, 3]])
    rows.push([x, y, z, reach, probe.height(x, y, z, reach), probe.matter, probe.smooth(x, y, z, reach), probe.matter]);
  probes.push({ label: t.label, call: t.call, rows });
  read.forEach((keys, i) => keys.forEach((k) => t.read[i].add(k)));
}

// ---- the vehicles driven by the bench's scripts, each in a world of its own (ruts)
const SCRIPTS = {
  car: (t) => ({ throttle: t < 7 ? 1 : 0, steer: t > 4 && t < 6 ? 0.5 : 0, brake: t >= 8 ? 1 : 0 }),
  tank: (t) => ({ throttle: t < 6 ? 1 : 0, steer: t >= 6 && t < 9 ? 1 : 0, brake: t >= 9 ? 1 : 0 }),
};
async function vehicleWorld(id) {
  const w = buildWorld(await loadScene('test-vehicles', base));
  w.stream([w.object(id).position], { all: true, radius: 8 });
  await initializePhysics(w);
  const o = w.object(id);
  for (let k = 0; k <= 10; k++) w.stream([[o.position[0], o.position[1], o.position[2] + k * 10]], { all: true, radius: 8 });
  return { w, o, v: w.vehicles.byId.get(id) };
}
for (const id of ['car', 'tank']) {
  const { w, o } = await vehicleWorld(id);
  // (its first press calls, then one in 10: 24 for the car, 14 for the tank)
  let kept = 0;
  const most = id === 'car' ? 24 : 14;
  watch(w, id, (k) => (k < 8 || k % 10 === 0) && kept++ < most);
  for (let i = 0; i < 10 * 60; i++) {
    w.applyCommand({ type: 'vehicle/v1', vehicle: id, throttle: 0, steer: 0, brake: 0, pitch: 0, ...SCRIPTS[id](i / 60) });
    if (i % 3 === 0) w.stream([o.toWorld(o.dims.map((n) => n * 0.005))], { budget: 30 });
    await w.physics.step(1 / 60);
    w.stepBlasts(8);
    w.splitDisconnected(8);
    w.flushFragments();
  }
  console.log(id, 'at', o.position.map((x) => +x.toFixed(2)).join(','), 'ploughed', JSON.stringify(w.ploughed), 'tasks', tasks.filter((t) => t.label === id).length);
}
// (the probes: a few footfalls, a few wheel and track stamps)
for (const label of ['walk', 'car', 'tank']) {
  const mine = tasks.filter((t) => t.label === label && t.reply.cells > 0);
  for (const t of [mine[2], mine[Math.floor(mine.length / 2)], mine[mine.length - 1]]) if (t) probeTask(t);
}

// ---- autopilots: a car, a tank and a plane on looped paths; at each step the inputs `before` gives pilotControls and what it set
const pilots = [];
const PATHS = {
  car: { path: [[35.1, -2], [35.1, 30], [48, 40], [55, 20], [50, -4]], pace: 9 },
  tank: { path: [[43.3, -9], [43.3, 20], [30, 26], [28, 0]], pace: 6 },
  airplane: { path: [[35, 7, -330], [35, 40, -150], [80, 70, 0], [150, 70, -200], [60, 50, -380]], pace: 45 },
};
const clone = (v) => ({ spec: v.spec, controls: { ...v.controls }, pilot: v.pilot && { path: v.pilot.path, next: v.pilot.next, pace: v.pilot.pace } });
const resampled = {};
for (const id of ['car', 'tank', 'airplane']) {
  const { w, o, v } = await vehicleWorld(id);
  if (id === 'airplane') for (let k = 0; k <= 30; k++) w.stream([[o.position[0], o.position[1], o.position[2] + k * 10]], { all: true, radius: 8 });
  w.applyCommand({ type: 'vehicle/v1', vehicle: id, path: PATHS[id].path, pace: PATHS[id].pace });
  resampled[id] = { path: PATHS[id].path, pace: PATHS[id].pace, resampled: v.pilot.path };
  const seconds = id === 'airplane' ? 40 : 20;
  for (let i = 0; i < seconds * 60; i++) {
    if (i % 3 === 0) w.stream([o.toWorld(o.dims.map((n) => n * 0.005))], { budget: 30 });
    const body = o.body;
    if (body?.isDynamic()) {
      const centre = o.toWorld(o.dims.map((n) => n * 0.005)),
        q = [...o.rotation],
        lv = body.linvel(),
        av = body.angvel(),
        velocity = [lv.x, lv.y, lv.z],
        spin = [av.x, av.y, av.z],
        grounded = v.wheels.some((s) => s.contact),
        x = clone(v);
      const next = x.pilot.next;
      pilotControls(x, centre, q, velocity, spin, grounded);
      if (i % 2 === 0) pilots.push({ id, next, centre, q, velocity, spin, grounded, out: { ...x.controls, next: x.pilot.next } });
    }
    await w.physics.step(1 / 60);
    w.stepBlasts(8);
    w.splitDisconnected(8);
    w.flushFragments();
  }
  console.log('pilot', id, 'at', o.position.map((x) => +x.toFixed(1)).join(','), 'speed', +v.speed.toFixed(1));
}
// (cases at random: any rotation, velocity and spin, on the ground or not, near and far from the path)
let seed = 7;
const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
const specs = { car: null, tank: null, airplane: null };
{
  const scene = await loadScene('test-vehicles', base);
  for (const id of Object.keys(specs)) specs[id] = scene.objects.find((d) => d.id === id).vehicle;
}
const randomPilots = [];
for (let k = 0; k < 600; k++) {
  const id = ['car', 'tank', 'airplane'][k % 3],
    plane = id === 'airplane',
    path = resampled[id].resampled,
    a = rnd() * 2 * Math.PI,
    ax = [rnd() - 0.5, rnd() * 2 - 0.4, rnd() - 0.5],
    l = Math.hypot(...ax),
    tilt = rnd() * (plane ? 1.2 : 0.4),
    s = Math.sin(tilt / 2),
    yaw = [0, Math.sin(a / 2), 0, Math.cos(a / 2)],
    roll = [(ax[0] / l) * s, (ax[1] / l) * s, (ax[2] / l) * s, Math.cos(tilt / 2)],
    q = [
      yaw[3] * roll[0] + yaw[0] * roll[3] + yaw[1] * roll[2] - yaw[2] * roll[1],
      yaw[3] * roll[1] - yaw[0] * roll[2] + yaw[1] * roll[3] + yaw[2] * roll[0],
      yaw[3] * roll[2] + yaw[0] * roll[1] - yaw[1] * roll[0] + yaw[2] * roll[3],
      yaw[3] * roll[3] - yaw[0] * roll[0] - yaw[1] * roll[1] - yaw[2] * roll[2],
    ],
    pt = path[Math.floor(rnd() * path.length)],
    centre = [pt[0] + (rnd() - 0.5) * (plane ? 300 : 30), plane ? pt[1] + (rnd() - 0.5) * 80 : 5 + rnd(), pt[pt.length - 1] + (rnd() - 0.5) * (plane ? 300 : 30)],
    sp = plane ? rnd() * 70 : rnd() * 16 - 3,
    velocity = [(rnd() - 0.5) * sp, (rnd() - 0.5) * (plane ? 10 : 1), (rnd() - 0.5) * sp],
    spin = [(rnd() - 0.5) * 2, (rnd() - 0.5) * 2, (rnd() - 0.5) * 2],
    grounded = rnd() < 0.5,
    next = rnd() < 0.3 ? -1 : Math.floor(rnd() * path.length),
    pace = resampled[id].pace * (0.5 + rnd()),
    v = { spec: specs[id], controls: { throttle: 0, brake: 0, steer: 0, pitch: 0, roll: 0, yaw: 0 }, pilot: { path, next, pace } };
  pilotControls(v, centre, q, velocity, spin, grounded);
  randomPilots.push({ id, next, pace, centre, q, velocity, spin, grounded, out: { ...v.controls, next: v.pilot.next } });
}

// ---- the small pure parts of vehicles.ts: a tracked vehicle's drive and held speeds, a plane's air, a tyre's grip
const small = { trackDrive: [], trackSpeeds: [], aero: [], grip: [] };
for (let k = 0; k < 200; k++) {
  const ctl = { throttle: rnd() * 2 - 1, steer: rnd() * 2 - 1, brake: 0, pitch: rnd() * 2 - 1, roll: rnd() * 2 - 1, yaw: rnd() * 2 - 1 };
  if (k % 7 === 0) ctl.throttle = 0;
  if (k % 5 === 0) ctl.steer = 0;
  small.trackDrive.push([ctl.throttle, ctl.steer, ...trackDrive(ctl)]);
  const speed = rnd() * 16 - 4,
    top = 12,
    half = 1.45;
  small.trackSpeeds.push([ctl.throttle, ctl.steer, top, half, speed, ...trackSpeeds(ctl, top, half, speed)]);
  const v = [(rnd() - 0.5) * 20, (rnd() - 0.5) * 20, rnd() * 80 - 10],
    wv = [(rnd() - 0.5) * 2, (rnd() - 0.5) * 2, (rnd() - 0.5) * 2],
    a = aero(specs.airplane, v, wv, ctl);
  small.aero.push({ v, w: wv, c: ctl, force: a.force, torque: a.torque, alpha: a.alpha });
}
for (let m = 0; m < 64; m++) small.grip.push([m, groundGrip(m)]);

// (each task's bricks: those its stamps and probes read)
for (const t of tasks) {
  const triples = [],
    parts = [],
    task = t.raw;
  for (let i = 0, d = 0; i < task.bricks.length; i += 3) {
    const ci = task.bricks[i],
      key = task.bricks[i + 1],
      m = task.bricks[i + 2],
      data = m ? null : task.data.subarray(d * 4096, ++d * 4096);
    if (!t.read[ci].has(key)) continue;
    triples.push(ci, key, m);
    if (data) parts.push(data);
  }
  const data = new Uint8Array(parts.length * 4096);
  parts.forEach((p, i) => data.set(p, i * 4096));
  t.task = { origin: task.origin, stamps: task.stamps, columns: task.columns, bricks: triples, data: b64(data) };
  delete t.raw;
  delete t.read;
}
const golden = { scene: 'test-vehicles', specs, tables, gait: gaitSteps, tasks, probes, pilots, randomPilots, resampled, small };
mkdirSync(fileURLToPath(new URL('.', pathToFileURL(out))), { recursive: true });
const raw = Buffer.from(JSON.stringify(golden));
writeFileSync(out, gzipSync(raw, { level: 9 }));
console.log('wrote', out, (raw.length / 1e6).toFixed(1), 'MB raw;', tasks.length, 'tasks,', probes.length, 'probe sets,', pilots.length, 'pilot steps');
for (const label of ['walk', 'car', 'tank']) {
  const mine = tasks.filter((t) => t.label === label);
  console.log(label, mine.length, 'tasks,', mine.reduce((n, t) => n + t.task.stamps.length, 0), 'stamps,', mine.reduce((n, t) => n + t.reply.cells, 0), 'cells,', mine.reduce((n, t) => n + t.task.data.length, 0) / 1e6, 'MB of bricks (base64)');
}
