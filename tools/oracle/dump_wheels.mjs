// The oracle's vehicles' wheels before a step (`adapters/rapier/vehicles.ts:RapierVehicles.before`), teacher-forced: in the scene
// `test-vehicles`, a car and a tank driven by `tests/vehicle-bench.mjs`'s scripts, a car on an autopilot and a plane taking off on
// one; at some steps, the vehicle's state and its body's (pose, velocities, mass, centre of mass, inverse inertia) are copied and the
// adapter's own `before` is run on the copy over a mock body (an impulse changes its velocities at once, as Rapier's: by its mass and
// its world inverse inertia) and a mock world (no other body under a wheel, no static object; the terrain the real one, every brick
// its ground probe reads logged). Each capture keeps those bricks, the forces and impulses `before` gave in their order, and the
// state it left (each wheel's steering, spin, length, contact, load, point, eased load and matter; the vehicle's speed, spin and
// velocity; its controls, its autopilot's point).
// Writes `crates/tp-physics/tests/data/wheels.json.gz`, read by `crates/tp-physics/tests/wheels_oracle.rs`.
//   node tools/oracle/dump_wheels.mjs
import { writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { initializePhysics } = await imp('src/adapters/rapier/physics-world.js');
const { RapierVehicles } = await imp('src/adapters/rapier/vehicles.js');
const { wheelPose, partPose } = await imp('src/engine/physics/vehicles.js');
const { rotate, add } = await imp('src/engine/math.js');

const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/wheels.json.gz', import.meta.url));
const base = pathToFileURL(oracle + 'scenes/');
const b64 = (u8) => Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');

// The terrain as the probe reads it, each column a proxy whose bricks' reads are logged (`read`: column → keys), its relief's
// heights asked logged too.
function loggedGround(t) {
  const proxies = new Map(),
    read = new Map(),
    reliefs = [];
  const proxy = (o) => {
    let p = proxies.get(o);
    if (p) return p;
    const v = o.volume,
      keys = new Set();
    read.set(o, keys);
    p = {
      id: o.id,
      position: o.position,
      dims: o.dims,
      get unloaded() {
        return o.unloaded;
      },
      volume: {
        get revision() {
          return v.revision;
        },
        bricks: { get: (k) => (keys.add(k), v.bricks.get(k)) },
        uniformAt: (k) => (keys.add(k), v.uniformAt(k)),
      },
    };
    proxies.set(o, p);
    return p;
  };
  return {
    read,
    reliefs,
    ground: {
      origin: t.origin,
      arrivals: t.arrivals,
      columnAt: (q) => {
        const o = t.columnAt(q);
        return o?.volume ? proxy(o) : null;
      },
      surfaceAt: (x, z) => {
        const h = t.surfaceAt(x, z);
        reliefs.push([x, z, h]);
        return h;
      },
    },
  };
}

// A body as Rapier's: its velocities changed at once by an impulse (by 1/M and its world inverse inertia A), forces kept apart; the
// calls given, in their order.
function mockBody(state, calls) {
  let [lx, ly, lz] = state.linvel,
    [ax, ay, az] = state.angvel;
  const [cx, cy, cz] = state.com,
    A = state.invInertia,
    im = 1 / state.mass,
    turn = (t) => [A[0] * t[0] + A[1] * t[1] + A[2] * t[2], A[1] * t[0] + A[3] * t[1] + A[4] * t[2], A[2] * t[0] + A[4] * t[1] + A[5] * t[2]];
  const v3 = (p) => [p.x, p.y, p.z];
  return {
    handle: 1,
    isDynamic: () => true,
    isEnabled: () => true,
    isSleeping: () => false,
    wakeUp() {},
    mass: () => state.mass,
    worldCom: () => ({ x: cx, y: cy, z: cz }),
    linvel: () => ({ x: lx, y: ly, z: lz }),
    angvel: () => ({ x: ax, y: ay, z: az }),
    translation: () => ({ x: state.position[0], y: state.position[1], z: state.position[2] }),
    rotation: () => ({ x: state.rotation[0], y: state.rotation[1], z: state.rotation[2], w: state.rotation[3] }),
    velocityAtPoint: (p) => {
      const rx = p.x - cx,
        ry = p.y - cy,
        rz = p.z - cz;
      return { x: lx + (ay * rz - az * ry), y: ly + (az * rx - ax * rz), z: lz + (ax * ry - ay * rx) };
    },
    resetForces() {
      calls.push(['reset']);
    },
    resetTorques() {},
    addForceAtPoint(f, p) {
      calls.push(['force', v3(f), v3(p)]);
    },
    applyImpulseAtPoint(j, p) {
      calls.push(['impulse', v3(j), v3(p)]);
      const rx = p.x - cx,
        ry = p.y - cy,
        rz = p.z - cz,
        d = turn([ry * j.z - rz * j.y, rz * j.x - rx * j.z, rx * j.y - ry * j.x]);
      (lx += j.x * im), (ly += j.y * im), (lz += j.z * im);
      (ax += d[0]), (ay += d[1]), (az += d[2]);
    },
    applyImpulse(j) {
      calls.push(['linear', v3(j)]);
      (lx += j.x * im), (ly += j.y * im), (lz += j.z * im);
    },
    applyTorqueImpulse(t) {
      calls.push(['torque', v3(t)]);
      const d = turn([t.x, t.y, t.z]);
      (ax += d[0]), (ay += d[1]), (az += d[2]);
    },
  };
}

const copyWheel = (s) => ({ ...s, point: s.point && [...s.point], from: s.from && [...s.from], pushed: s.pushed && [...s.pushed] });
const captures = [];
function capture(w, id, label) {
  const o = w.object(id),
    v = w.vehicles.byId.get(id),
    rb = o.body;
  if (!rb?.isDynamic() || rb.isSleeping()) return;
  const S = rb.effectiveWorldInvInertiaSqrt(),
    // (the inverse inertia in the world: S², as hullContacts reads it; m11 m12 m13 m22 m23 m33)
    A = [
      S.m11 * S.m11 + S.m12 * S.m12 + S.m13 * S.m13,
      S.m11 * S.m12 + S.m12 * S.m22 + S.m13 * S.m23,
      S.m11 * S.m13 + S.m12 * S.m23 + S.m13 * S.m33,
      S.m12 * S.m12 + S.m22 * S.m22 + S.m23 * S.m23,
      S.m12 * S.m13 + S.m22 * S.m23 + S.m23 * S.m33,
      S.m13 * S.m13 + S.m23 * S.m23 + S.m33 * S.m33,
    ],
    c = rb.worldCom(),
    lv = rb.linvel(),
    av = rb.angvel(),
    body = { position: [...o.position], rotation: [...o.rotation], dims: [...o.dims], mass: rb.mass(), com: [c.x, c.y, c.z], linvel: [lv.x, lv.y, lv.z], angvel: [av.x, av.y, av.z], invInertia: A },
    copy = {
      id,
      spec: v.spec,
      controls: { ...v.controls },
      wheels: v.wheels.map(copyWheel),
      tracks: v.tracks.map((t) => ({ ...t, from: t.from && [...t.from] })),
      spin: v.spin,
      speed: v.speed,
      hull: [],
      plough: v.plough,
      ploughs: [],
      rests: v.rests,
      heard: [],
      before: null,
      crash: null,
      crashed: -Infinity,
      pilot: v.pilot && { path: v.pilot.path, next: v.pilot.next, pace: v.pilot.pace },
    },
    before = { controls: { ...copy.controls }, wheels: copy.wheels.map(copyWheel), tracks: copy.tracks.map((t) => ({ ...t, from: t.from && [...t.from] })), plough: copy.plough, spin: copy.spin, pilot: copy.pilot && { path: copy.pilot.path, next: copy.pilot.next, pace: copy.pilot.pace } };
  const calls = [],
    mock = mockBody(body, calls),
    obj = {
      id,
      position: body.position,
      rotation: body.rotation,
      dims: body.dims,
      mass: o.mass,
      body: mock,
      toWorld: (p) => add(body.position, rotate(p, body.rotation)),
      bounds: () => [
        [0, 0, 0],
        [0, 0, 0],
      ],
    },
    logged = loggedGround(w.terrain),
    physics = {
      world: { terrain: w.terrain, tick: w.tick, object: () => undefined, reliefTop: () => 0, stats: {}, indexBrittle() {} },
      sim: { castRay: () => null },
      colliders: new Map(),
      contacts: null,
      groups: new Map(),
      objectsById: () => new Map([[id, obj]]),
    },
    rv = new RapierVehicles(physics, { list: [copy], byId: new Map([[id, copy]]), parts: new Set() });
  rv.probe = new (rv.probe.constructor)(logged.ground);
  rv.before(1 / 60);
  // (then its stamps after a step, `after` and `pressed`, at three successive ticks (a wheel presses every third, staggered), each from
  // the state `before` left, the object's velocity and mass as they are, fixed results given back)
  const afters = [];
  for (let j = 0; j < 3; j++) {
    const v2 = { ...copy, wheels: copy.wheels.map(copyWheel), tracks: copy.tracks.map((t) => ({ ...t, from: t.from && [...t.from] })), hull: [], ploughs: [] },
      o2 = { ...obj, velocity: [...o.velocity] },
      pressedStamps = [],
      results = [],
      p2 = {
        ...physics,
        world: {
          ...physics.world,
          tick: w.tick + j,
          plough: () => 0,
          pressLater: (stamps, done) => {
            stamps.forEach((st, k) => (pressedStamps.push(st), results.push({ sink: 0.011 * (k + 1), resist: 50 + 7 * k, ground: 5, cells: 10, matter: 20, stamped: k % 4 !== 3, length: 0.2 + 0.013 * k, ahead: 0.01 })));
            done?.(results);
          },
        },
        objectsById: () => new Map([[id, o2]]),
      },
      rv2 = new RapierVehicles(p2, { list: [v2], byId: new Map([[id, v2]]), parts: new Set() });
    rv2.after(1 / 60);
    afters.push({
      tick: w.tick + j,
      stamps: pressedStamps,
      results,
      wheels: v2.wheels.map((s) => ({ from: s.from, fromLength: s.fromLength, rolled: s.rolled, resist: s.resist })),
      tracks: v2.tracks.map((t) => ({ from: t.from, fromLength: t.fromLength, rolled: t.rolled, resist: t.resist })),
      plough: v2.plough,
    });
  }
  // (the bricks its probe read, by column)
  const columns = [],
    triples = [],
    parts = [];
  for (const [col, keys] of logged.read) {
    const ci = columns.length;
    columns.push({ id: col.id, position: [...col.position], dims: [...col.dims] });
    for (const k of [...keys].sort((a, b) => a - b)) {
      const b = col.volume.bricks.get(k),
        u = b ? 0 : col.volume.uniformAt(k);
      if (!b && !u) continue;
      triples.push(ci, k, u);
      if (b) parts.push(b);
    }
  }
  const data = new Uint8Array(parts.length * 4096);
  parts.forEach((p, i) => data.set(p, i * 4096));
  captures.push({
    label,
    tick: w.tick,
    origin: [...w.terrain.origin],
    floor: 16,
    body,
    vehicle: before,
    ground: { columns, bricks: triples, data: b64(data), reliefs: logged.reliefs },
    calls,
    object: { velocity: [...o.velocity], mass: o.mass },
    afters,
    after: {
      wheels: copy.wheels.map((s) => ({ steer: s.steer, spin: s.spin, length: s.length, contact: s.contact, load: s.load, point: s.point, ground: s.ground, matter: s.matter })),
      speed: copy.speed,
      spin: copy.spin,
      before: copy.before,
      controls: copy.controls,
      next: copy.pilot?.next ?? null,
    },
  });
}

const SCRIPTS = {
  car: (t) => ({ throttle: t < 7 ? 1 : 0, steer: t > 4 && t < 6 ? 0.5 : 0, brake: t >= 8 ? 1 : 0 }),
  tank: (t) => ({ throttle: t < 6 ? 1 : 0, steer: t >= 6 && t < 9 ? 1 : 0, brake: t >= 9 ? 1 : 0 }),
};
const PILOTS = {
  car: { path: [[35.1, -2], [35.1, 30], [48, 40], [55, 20], [50, -4]], pace: 9 },
  airplane: { path: [[35, 7, -330], [35, 40, -150], [80, 70, 0], [150, 70, -200], [60, 50, -380]], pace: 45 },
};
const RUNS = [
  { id: 'car', label: 'car', seconds: 10, every: 12 },
  { id: 'tank', label: 'tank', seconds: 10, every: 12 },
  { id: 'car', label: 'car-pilot', seconds: 12, every: 24, pilot: true },
  { id: 'airplane', label: 'airplane', seconds: 24, every: 24, pilot: true },
];
const rests = [],
  specs = {};
for (const run of RUNS) {
  const w = buildWorld(await loadScene('test-vehicles', base));
  // (its carried parts' rests on their chassis as the Vehicles constructor made them, from both poses as built)
  for (const v of w.vehicles.list) {
    specs[v.id] = v.spec;
    if (run !== RUNS[0]) continue;
    const ch = w.object(v.id);
    for (const { id } of v.spec.parts ?? []) {
      const part = w.object(id),
        r = v.rests.get(id);
      if (part && r) rests.push({ vehicle: v.id, part: id, position: [...ch.position], rotation: [...ch.rotation], partPosition: [...part.position], partRotation: [...part.rotation], dims: [...part.dims], offset: r.offset, rest: r.rotation });
    }
  }
  w.stream([w.object(run.id).position], { all: true, radius: 8 });
  await initializePhysics(w);
  const o = w.object(run.id);
  for (let k = 0; k <= (run.id === 'airplane' ? 30 : 10); k++) w.stream([[o.position[0], o.position[1], o.position[2] + k * 10]], { all: true, radius: 8 });
  if (run.pilot) w.applyCommand({ type: 'vehicle/v1', vehicle: run.id, path: PILOTS[run.id].path, pace: PILOTS[run.id].pace });
  for (let i = 0; i < run.seconds * 60; i++) {
    if (!run.pilot) w.applyCommand({ type: 'vehicle/v1', vehicle: run.id, throttle: 0, steer: 0, brake: 0, pitch: 0, ...SCRIPTS[run.id](i / 60) });
    if (i % 3 === 0) w.stream([o.toWorld(o.dims.map((n) => n * 0.005))], { budget: 30 });
    if (i % run.every === run.every - 1) capture(w, run.id, run.label);
    await w.physics.step(1 / 60);
    w.stepBlasts(8);
    w.splitDisconnected(8);
    w.flushFragments();
  }
  console.log(run.label, 'at', o.position.map((x) => +x.toFixed(1)).join(','), captures.filter((c) => c.label === run.label).length, 'captures');
}
// (wheelPose and partPose over random poses and states)
let seed = 11;
const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
const unitQ = () => {
  const q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
    l = Math.hypot(...q);
  return q.map((x) => x / l);
};
const poses = [];
for (let k = 0; k < 200; k++) {
  const chassis = { position: [rnd() * 100 - 50, rnd() * 10, rnd() * 100 - 50], rotation: unitQ() },
    w = { at: [rnd() * 3, rnd(), rnd() * 5], radius: 0.3, width: 0.2 },
    s = { steer: rnd() - 0.5, spin: rnd() * 40 - 20, length: rnd() * 0.5, ...(k % 3 === 0 ? { camber: rnd() * 0.3 } : {}), ...(k % 5 === 0 ? { pushed: [rnd() * 0.2, rnd() * 0.1, -rnd() * 0.3] } : {}) },
    dims = [22 + (k % 7), 66, 66 - (k % 5)],
    a = wheelPose(chassis, w, s, dims),
    rest = { offset: [rnd() * 3, rnd(), rnd() * 6], rotation: unitQ() },
    angle = rnd() * 100,
    b = partPose(chassis, rest, angle, dims);
  poses.push({ chassis, w, s, dims, wheel: [a.p, a.q], rest, angle, part: [b.p, b.q] });
}
const raw = Buffer.from(JSON.stringify({ scene: 'test-vehicles', dt: 1 / 60, specs, rests, poses, captures }));
writeFileSync(out, gzipSync(raw, { level: 9 }));
console.log('wrote', out, (raw.length / 1e6).toFixed(1), 'MB raw,', captures.length, 'captures,', captures.reduce((n, c) => n + c.calls.length, 0), 'calls');
