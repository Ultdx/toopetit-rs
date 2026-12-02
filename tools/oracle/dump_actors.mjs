// The oracle's model actors under actor/v1 (`actors.ts`), in test-models built without physics (`buildWorld` without Rapier: no walking
// body, a path or a move walked straight at its pace), each step `machines.advance` and the drives' poses and velocities given to their
// parts as the world's step gives them (`physics-world.ts:drive`, then the bodies' poses read back). Four goldens of the port's
// (`crates/tp-world/tests/actors_oracle.rs`), into `crates/tp-world/tests/data/actors/`:
// - commands.json: commands at given steps (clips faded, `then`, `speed`, `face`, `heading`, `move`, `path`, `aim`), the focus far from all
//   of them for a while (`FAR`, posed one step in `FAR_EVERY`); each actor's state and parts' poses every few steps, every step while far.
// - limp.json: the instant an actor goes limp (`ragdoll` with an impulse, from a clip's `pose`, `sever` of an animated actor, a ragdoll
//   with a sever and a tone, a ragdoll spec's stops, tone and hinge), its parts (mode, pose, velocity, spin, mass, glued), its joints
//   (pivot, stops, tone, zero, hinge, their objects' rest poses), and a `tone` with `follow` and `upright`: each joint's target over three
//   steps. The model's joints in its parts' cells (`heads`, `pivots`, `reach`) once.
// - cuts.json: cells taken from an actor's parts (boxes of cells, `setVoxel`), then `splitDisconnected` (the piece nearest the bone's head
//   stays, the others fall) and a step (`checkCuts`: a joint without matter around its pivot cut, its subtree limp, a stump joint): the
//   parts and the pieces made, the limbs severed, the joints.
// - picks.json: rays through the actors' parts at a step (`pick`, the parts only): the part hit, its point, distance, cell.
// - runtime.json: actor-spawn/v1 & actor-remove/v1 (valid/invalid, events takeChanges(false/true), part hashes/poses),
//   capsule validation & updates, hit events (push/dig/shoot/explode, hit:false, 256-cap & hitsDropped),
//   and aimed commands at an earlier step (poseSeen, reach, dig/shoot/explode at past integer & fractional ticks, including while far).
//   node tools/oracle/dump_actors.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { pick } = await imp('src/engine/world/voxel-world.js');
const dir = fileURLToPath(new URL('../../crates/tp-world/tests/data/actors/', import.meta.url));
mkdirSync(dir, { recursive: true });
const scene = await loadScene('test-models', pathToFileURL(oracle + 'scenes/'));

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
// (a volume's cells sorted by z, then y, then x: x, y, z, matter each, FNV-1a 64 of their bytes as Int32)
const cellsHash = (o) => {
  const v = o.materialize(),
    cells = [];
  v.each((x, y, z, m) => void cells.push([x, y, z, m]));
  cells.sort((a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0]);
  return { count: v.count, hash: fnv(new Uint8Array(new Int32Array(cells.flat()).buffer)) };
};
// (its actors' parts made at once, as a world with physics makes them: without, a part's volume and its mass wait for a first read, and a
// part never read has no mass when it goes limp)
const world = (edit) => {
  const d = structuredClone(scene);
  edit?.(d);
  const w = buildWorld(d);
  for (const a of w.actors.list) for (const o of a.parts) o.materialize();
  return w;
};
// One step as the world takes it: the machines (the actors first), the drives' poses and velocities on their parts.
const step = (w) => {
  w.machines.advance(1 / 60);
  for (const d of w.machines.drives) {
    const o = w.object(d.id);
    if (!o) continue;
    o.position = [...d.pose.p];
    o.rotation = [...d.pose.q];
    o.velocity = [...d.velocity];
    o.angularVelocity = [...d.spin];
  }
  w.tick++;
};
const num = (v) => (Number.isFinite(v) ? v : null);
const actorState = (a) => ({
  id: a.id,
  p: [...a.p],
  yaw: a.yaw,
  clip: a.clip,
  time: a.time,
  speed: a.speed,
  from: a.from,
  fromTime: a.fromTime,
  fade: a.fade,
  fadeLeft: a.fadeLeft,
  then: a.then,
  thenFade: a.thenFade,
  face: num(a.face),
  heading: num(a.heading),
  move: a.move,
  movePace: a.movePace,
  leg: a.leg,
  aim: a.aim,
  ragdoll: a.ragdoll,
  poses: a.poses.map((x) => [...x.p, ...x.q]),
});

// ---- commands.json
{
  const w = world();
  const SCHEDULE = {
    20: [{ id: 'immobile', clip: 'walk', fade: 0.5 }],
    45: [{ id: 'immobile', clip: 'idle' }],
    60: [{ id: 'immobile', face: 120 }],
    80: [{ id: 'walker', heading: 45 }],
    100: [{ id: 'immobile', clip: 'run', then: 'idle', fade: 0.2 }],
    120: [{ id: 'runner', move: [1, 0.5], pace: 2 }],
    140: [{ id: 'immobile', aim: { yaw: 40, pitch: -20 } }],
    160: [{ id: 'immobile', speed: 0.5 }],
    175: [{ id: 'runner', move: [0.3, -0.2] }],
    190: [{ id: 'runner', move: null }],
    200: [{ id: 'walker', heading: null }],
    210: [{ id: 'walker', path: [[0, 0], [2, 0]], pace: 1 }],
    230: [{ id: 'immobile', aim: { yaw: -30, pitch: 10, bones: ['upperArmL', 'neck1', 'spine2'] } }],
    250: [{ id: 'walker', path: null }],
    260: [{ id: 'immobile', aim: null }],
    270: [{ id: 'runner', face: 300 }],
    300: [{ id: 'immobile', clip: 'walk', fade: 0.4 }, { id: 'walker', clip: 'run', speed: 1.5, face: 90 }],
    315: [{ id: 'runner', move: [-1, 0], pace: 1.2 }],
  };
  const FAR_FROM = 280,
    FAR_TO = 330,
    END = 360;
  const commands = [],
    frames = [];
  for (let i = 1; i <= END; i++) {
    if (i === FAR_FROM) w.focus = [[100, 0, 100]];
    if (i === FAR_TO) w.focus = [];
    step(w);
    for (const c of SCHEDULE[i] ?? []) {
      const n = w.actors.command({ type: 'actor/v1', ...c });
      commands.push({ after: i, command: { type: 'actor/v1', ...c }, result: n });
    }
    if (i % 5 === 0 || (i >= FAR_FROM - 2 && i <= FAR_TO + 2)) frames.push(structuredClone({ step: i, actors: w.actors.list.map(actorState) }));
  }
  writeFileSync(dir + 'commands.json', JSON.stringify({ far: [FAR_FROM, FAR_TO, [100, 0, 100]], commands, frames }));
  console.log('commands:', commands.length, 'commands,', frames.length, 'frames');
}

// ---- limp.json
const partState = (w, o) => ({
  id: o.id,
  mode: o.mode,
  carried: !!o.carried,
  p: [...o.position],
  q: [...o.rotation],
  v: [...o.velocity],
  w: [...o.angularVelocity],
  mass: o.mass,
  glued: o.actorGlued ? [...o.actorGlued].sort() : [],
  apart: !!o.actorApart,
  damping: o.actorDamping ?? null,
  drive: !!w.machines.byId.get(o.id),
});
const jointState = (j) => ({
  id: j.spec.id,
  type: j.spec.type,
  a: j.spec.a ?? null,
  b: j.spec.b,
  pivot: j.spec.pivot ?? null,
  collide: j.spec.collide ?? null,
  stops: j.spec.stops ?? null,
  tone: j.spec.tone ?? null,
  zero: j.spec.zero ?? null,
  hinge: j.spec.hinge ?? null,
  restA: [...j.restA.p, ...j.restA.q],
  restB: [...j.restB.p, ...j.restB.q],
  toneNow: j.tone ?? null,
  aim: j.aim ?? null,
  toneRevision: j.toneRevision ?? null,
});
const limpState = (w, a) => ({
  actor: actorState(a),
  limp: [...a.limp].sort((x, y) => x - y),
  cut: [...a.cut].sort((x, y) => x - y),
  severed: a.severed,
  upright: a.upright,
  follow: a.follow,
  limpSpec: a.limpSpec,
  aligned: a.aligned,
  parts: a.parts.map((o) => partState(w, o)),
  joints: w.machines.joints.filter((j) => j.spec.id.startsWith(a.id + ':')).map(jointState),
});
const SPEC = { stops: 60, stiffness: 30, damping: 3, bones: { foreArmL: { hinge: [1, 0, 0], stops: [-5, 140] }, head: { stops: [-40, 40, -70, 70, -30, 30], stiffness: 80 } } };
const withSpec = (d) => (d.actors.find((x) => x.id === 'immobile').ragdoll = SPEC);
const LIMP = [
  { name: 'walker-impulse', steps: 40, then: [[{ id: 'walker', ragdoll: true, impulse: [0, 50, 80] }]] },
  { name: 'immobile-pose-spec', edit: withSpec, steps: 10, then: [[{ id: 'immobile', ragdoll: true, pose: { clip: 'run', time: 0.3 } }]] },
  { name: 'runner-sever-arm', steps: 30, then: [[{ id: 'runner', sever: 'upperArmL' }], 5, [{ id: 'runner', ragdoll: true, impulse: [10, 0, 0] }]] },
  { name: 'runner-sever-spine', steps: 30, then: [[{ id: 'runner', sever: 'spine1' }]] },
  { name: 'walker-ragdoll-sever-tone', steps: 25, then: [[{ id: 'walker', ragdoll: true, sever: ['upLegL', 'head'], tone: { stiffness: 40, damping: 4 } }]] },
  {
    name: 'immobile-follow-spec',
    edit: withSpec,
    steps: 15,
    then: [[{ id: 'immobile', ragdoll: true }], [{ id: 'immobile', tone: { follow: 'walk', stiffness: 200, damping: 20, bones: { head: { angles: [20, 0, 0] }, foreArmL: { angle: 30 } }, upright: { part: 'hips', stiffness: 30 } } }], 1, 1, 1, [{ id: 'immobile', tone: { follow: null, bones: { upperArmR: { rotation: [0, 0, 0.3826834323650898, 0.9238795325112867] } } } }]],
  },
];
{
  const out = { cases: [] };
  for (const c of LIMP) {
    const w = world(c.edit);
    for (let i = 0; i < c.steps; i++) step(w);
    const a0 = w.actors.list[0];
    const model = { heads: [...a0.heads].map(num), pivots: [...a0.pivots].map(num), reach: [...a0.reach] };
    const moments = [];
    for (const t of c.then) {
      if (typeof t === 'number') {
        for (let i = 0; i < t; i++) step(w);
      } else for (const cmd of t) w.actors.command({ type: 'actor/v1', ...cmd });
      const ids = [...new Set(c.then.flatMap((x) => (Array.isArray(x) ? x.map((y) => y.id) : [])))];
      // (copied now: the oracle changes some of these in place later, a joint's tone, the limbs severed)
      moments.push(structuredClone({ after: typeof t === 'number' ? { steps: t } : t, tick: w.tick, actors: ids.map((id) => limpState(w, w.actors.byId.get(id))) }));
    }
    out.cases.push({ name: c.name, spec: c.edit ? SPEC : null, steps: c.steps, model, moments });
    console.log('limp:', c.name, moments.map((m) => m.actors.map((s) => `${s.actor.id} limp ${s.limp.length} joints ${s.joints.length}`).join('; ')).join(' | '));
  }
  writeFileSync(dir + 'limp.json', JSON.stringify(out));
}

// ---- cuts.json
// [name, actor, steps before, [part, box [x0, y0, z0, x1, y1, z1) in the part's cells, or 'pivot' k r: a cube of side 2r + 1 about the
// pivot of part k's joint, in the part and its parent]]
const CUTS = [
  ['arm-slab', 'immobile', 12, [['upperArmL', [0, 14, 0, 99, 18, 99]]]],
  ['elbow-hole', 'immobile', 12, [['pivot', 10, 5]]],
  ['waist-hole', 'walker', 20, [['pivot', 3, 7]]],
  ['head-slab', 'runner', 8, [['head', [0, 3, 0, 99, 6, 99]]]],
  // (limp first: the joint whose pivot lost its matter dropped, `checkJoints`, `dropTorn`)
  ['limp-elbow-hole', 'immobile', 12, [['pivot', 10, 5]], [{ id: 'immobile', ragdoll: true }]],
];
{
  const out = { cases: [] };
  for (const [name, id, steps, boxes, pre = []] of CUTS) {
    const w = world();
    for (let i = 0; i < steps; i++) step(w);
    for (const c of pre) w.actors.command({ type: 'actor/v1', ...c });
    const a = w.actors.byId.get(id),
      before = new Set(w.objects.map((o) => o.id)),
      removed = [];
    const cut = (k, x0, y0, z0, x1, y1, z1) => {
      const o = a.parts[k],
        v = o.materialize();
      let n = 0;
      for (let z = Math.max(0, z0); z < Math.min(o.dims[2], z1); z++)
        for (let y = Math.max(0, y0); y < Math.min(o.dims[1], y1); y++)
          for (let x = Math.max(0, x0); x < Math.min(o.dims[0], x1); x++) if (v.get(x, y, z) && o.setVoxel(x, y, z, 0)) n++;
      removed.push({ part: o.id, box: [x0, y0, z0, x1, y1, z1], cells: n });
    };
    for (const b of boxes) {
      if (b[0] === 'pivot') {
        const [, k, r] = b,
          up = a.parents[k],
          h = [0, 1, 2].map((i) => Math.floor(a.heads[3 * k + i])),
          p = [0, 1, 2].map((i) => Math.floor(a.pivots[3 * k + i]));
        cut(k, h[0] - r, h[1] - r, h[2] - r, h[0] + r + 1, h[1] + r + 1, h[2] + r + 1);
        cut(up, p[0] - r, p[1] - r, p[2] - r, p[0] + r + 1, p[1] + r + 1, p[2] + r + 1);
      } else {
        const k = a.data.parts.findIndex((p) => p.name === b[0]);
        cut(k, ...b[1]);
      }
    }
    w.splitDisconnected();
    const made = () =>
      w.objects
        .filter((o) => !before.has(o.id))
        .map((o) => ({ id: o.id, mode: o.mode, parentId: o.parentId ?? null, cutAt: o.cutAt ?? null, p: [...o.position], q: [...o.rotation], v: [...o.velocity], w: [...o.angularVelocity], dims: [...o.dims], mass: o.mass, ...cellsHash(o) }));
    const split = { parts: a.parts.map((o) => ({ id: o.id, dims: [...o.dims], mode: o.mode, ...cellsHash(o) })), made: made(), grains: w.granular?.grains?.length ?? null };
    step(w);
    const after = structuredClone({ ...limpState(w, a), made: made() });
    out.cases.push({ name, actor: id, steps, before: pre, removed, split, after });
    console.log('cut:', name, removed.map((r) => `${r.part} ${r.cells}`).join(', '), '| made', split.made.map((m) => `${m.id} ${m.count}`).join(', '), '| limp', after.limp.join(','), '| joints', after.joints.map((j) => j.id).join(','), '| severed', after.severed.map((s) => s.part).join(','));
  }
  writeFileSync(dir + 'cuts.json', JSON.stringify(out));
}

// ---- picks.json
{
  const w = world();
  for (let i = 0; i < 33; i++) step(w);
  const rays = [];
  for (const a of w.actors.list)
    for (let k = 0; k < a.parts.length; k++) {
      const o = a.parts[k],
        c = o.toWorld(o.dims.map((d) => d * 0.005));
      // (from 3 m away on two sides and from above, toward the part's centre)
      for (const from of [[3, 0.4, 1.7], [-2.2, 1.1, -2.6], [0.3, 4, 0.2]]) {
        const ro = [c[0] + from[0], c[1] + from[1], c[2] + from[2]],
          d = [c[0] - ro[0], c[1] - ro[1], c[2] - ro[2]],
          l = Math.hypot(...d),
          rd = d.map((x) => x / l);
        const hit = pick(w, ro, rd, 30, (x) => x.actor !== undefined);
        rays.push({ ro, rd, hit: hit ? { object: hit.object.id, t: hit.t, point: hit.point, local: hit.local, voxel: hit.voxel, material: hit.material } : null });
      }
    }
  writeFileSync(dir + 'picks.json', JSON.stringify({ steps: 33, rays }));
  console.log('picks:', rays.length, 'rays,', rays.filter((r) => r.hit).length, 'hits');
}

// ---- runtime.json (spawn/remove, events, capsule, hits, poseSeen & aimed commands)
{
  const tryCmd = (fn) => {
    try {
      return { ok: true, result: fn() };
    } catch (e) {
      return { ok: false, error: String(e?.message ?? e) };
    }
  };
  const partHashes = (a) => a.parts.map((o) => ({ id: o.id, dims: [...o.dims], mass: o.mass, ...cellsHash(o) }));

  // 1. Spawn & remove + takeChanges(false / true) + validation
  const spawnRemove = (() => {
    // Run rejected spawn commands on their own world (oracle's `spawn` pushes parts before `add` validates `capsule`).
    const wBad = world();
    for (let i = 0; i < 10; i++) step(wBad);
    const bad = [
      { type: 'actor-spawn/v1', id: 'bad id', model: 'human', position: [0, 0, 0] },
      { type: 'actor-spawn/v1', id: '-dash', model: 'human', position: [0, 0, 0] },
      { type: 'actor-spawn/v1', id: 'nanpos', model: 'human', position: [0, NaN, 0] },
      { type: 'actor-spawn/v1', id: 'unknown', model: 'ghost', position: [0, 0, 0] },
      { type: 'actor-spawn/v1', id: 'rigid', model: 'statue', position: [0, 0, 0] },
      { type: 'actor-spawn/v1', id: 'badrag1', model: 'human', position: [0, 0, 0], ragdoll: { selfCollide: 'yes' } },
      { type: 'actor-spawn/v1', id: 'badrag2', model: 'human', position: [0, 0, 0], ragdoll: { hinge: [1, 0, 0] } },
      { type: 'actor-spawn/v1', id: 'badrag3', model: 'human', position: [0, 0, 0], ragdoll: { bones: { head: { stops: [-200, 200] } } } },
      { type: 'actor-spawn/v1', id: 'badcap', model: 'human', position: [0, 0, 0], capsule: { height: 0.3, radius: 0.22 } },
    ].map((c) => ({ command: c, ...tryCmd(() => wBad.applyCommand(c)) }));

    const w = world();
    for (let i = 0; i < 10; i++) step(w);

    const dup = w.applyCommand({ type: 'actor-spawn/v1', id: 'walker', model: 'human', position: [0, 0, 0] });
    const spec1 = {
      type: 'actor-spawn/v1',
      id: 'guest',
      model: 'human',
      position: [1.5, 0, -1.5],
      yaw: 45,
      clip: 'walk',
      speed: 1.2,
      ragdoll: { stops: 50, stiffness: 25, damping: 2.5, selfCollide: false },
      capsule: { height: 1.5, radius: 0.2 },
    };
    const r1 = w.applyCommand(spec1);
    const guest = w.actors.byId.get('guest');
    const guestInit = {
      actor: actorState(guest),
      capsule: guest.capsule,
      parts: partHashes(guest),
      changes1: w.actors.takeChanges(false),
      changes1Empty: w.actors.takeChanges(false),
    };
    for (let i = 0; i < 15; i++) step(w);
    const spec2 = {
      type: 'actor-spawn/v1',
      id: 'guest2',
      model: 'human',
      position: [2.0, 0, -1.0],
      clip: 'walk',
      path: [[2.0, -1.0], [2.0, 1.0]],
      pace: 1.4,
    };
    const r2 = w.applyCommand(spec2);
    for (let i = 0; i < 10; i++) step(w);
    const beforeRemove = {
      tick: w.tick,
      guest: actorState(w.actors.byId.get('guest')),
      guest2: actorState(w.actors.byId.get('guest2')),
      actorIds: w.actors.list.map((a) => a.id),
      objectCount: w.objects.length,
    };
    // Make guest limp (creates 10 joints) before removing it
    w.applyCommand({ type: 'actor/v1', id: 'guest', ragdoll: true });
    const guestJointsBefore = w.machines.joints.filter((j) => j.spec.id.startsWith('guest:')).length;
    const remScene = w.applyCommand({ type: 'actor-remove/v1', id: 'immobile' });
    const remSceneAgain = w.applyCommand({ type: 'actor-remove/v1', id: 'immobile' });
    const remSpawned = w.applyCommand({ type: 'actor-remove/v1', id: 'guest' });
    const changesInc = w.actors.takeChanges(false);
    const changesFull = w.actors.takeChanges(true);
    for (let i = 0; i < 5; i++) step(w);
    const afterRemove = {
      tick: w.tick,
      guestJointsBefore,
      remScene,
      remSceneAgain,
      remSpawned,
      changesInc,
      changesFull,
      actorIds: w.actors.list.map((a) => a.id),
      objectCount: w.objects.length,
      jointCount: w.machines.joints.length,
      actors: w.actors.list.map(actorState),
    };
    return { bad, dup, r1, r2, spec1, spec2, guestInit, beforeRemove, afterRemove };
  })();

  // 2. Capsule validation & updates via actor/v1
  const capsule = (() => {
    const w = world();
    const steps = [
      { id: 'immobile', capsule: { height: 1.1 } },
      { id: 'immobile', capsule: { height: 1.3, radius: 0.25 } },
      { id: 'immobile', capsule: { height: 1.0 } },
      { id: 'immobile', capsule: null },
      { id: 'immobile', capsule: { height: 1.2 } },
      { id: 'immobile', capsule: { height: 0.45, radius: 0.22 } },
      { id: 'immobile', capsule: { height: 4.5 } },
      { id: 'immobile', capsule: { height: 1.5, radius: 0.01 } },
    ].map((c) => {
      const res = tryCmd(() => w.applyCommand({ type: 'actor/v1', ...c }));
      const a = w.actors.byId.get('immobile');
      return { command: { type: 'actor/v1', ...c }, ...res, capsule: a.capsule ? { ...a.capsule } : null, madeCapsule: a.made.capsule ? { ...a.made.capsule } : null };
    });
    return { steps };
  })();

  // 3. Hit events (push, dig, shoot, explode, hit:false, limp push, 256 cap & hitsDropped)
  const hits = (() => {
    const w = world();
    for (let i = 0; i < 20; i++) step(w);
    const im = w.actors.byId.get('immobile');
    const wk = w.actors.byId.get('walker');
    const rn = w.actors.byId.get('runner');

    const head = im.parts[im.data.parts.findIndex((p) => p.name === 'head')];
    const headPt = head.toWorld(head.dims.map((d) => d * 0.005));
    w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [1, 0, 0] });
    w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [1, 0, 0], hit: false });

    const fk = im.data.parts.findIndex((p) => p.name === 'foreArmL');
    const fore = im.parts[fk];
    const elbowLocal = [im.heads[3 * fk] * im.data.cell, im.heads[3 * fk + 1] * im.data.cell, im.heads[3 * fk + 2] * im.data.cell];
    const elbowPt = fore.toWorld(elbowLocal);
    const digCells = w.applyCommand({ type: 'dig', object: fore.id, local: elbowLocal, point: elbowPt, radius: 0.07, energy: 3 });

    const sp = wk.parts[wk.data.parts.findIndex((p) => p.name === 'spine1')];
    const spLocal = sp.dims.map((d) => d * 0.005);
    const spPt = sp.toWorld(spLocal);
    const shootCells = w.applyCommand({ type: 'shoot', object: sp.id, local: spLocal, point: spPt, direction: [0, 0, -1], radius: 0.05, energy: 3.4, impulse: 0.5 });

    const hips = rn.parts[rn.data.parts.findIndex((p) => p.name === 'hips')];
    const hipsPt = hips.toWorld(hips.dims.map((d) => d * 0.005));
    const explodeCells = w.applyCommand({ type: 'explode', object: hips.id, point: hipsPt, radius: 0.3, force: 300 });

    w.applyCommand({ type: 'actor/v1', id: 'immobile', ragdoll: true });
    w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [2, 0, 0] });

    const recorded = structuredClone(w.actorHits);
    const stepRecorded = structuredClone(w.stepHits);
    const dropped0 = w.hitsDropped;

    // 256 cap check
    w.actorHits.length = 0;
    w.stepHits.length = 0;
    w.hitsDropped = 0;
    for (let i = 0; i < 260; i++) w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [0.1, 0, 0] });
    return {
      tick: w.tick,
      headPt,
      elbowLocal,
      elbowPt,
      digCells,
      spLocal,
      spPt,
      shootCells,
      hipsPt,
      explodeCells,
      recorded,
      stepRecorded,
      dropped0,
      capLen: w.actorHits.length,
      capStepLen: w.stepHits.length,
      capDropped: w.hitsDropped,
    };
  })();

  // 4. Aimed commands at an earlier step (poseSeen, reach, dig/shoot/explode at integer & fractional past ticks, including far)
  const aimed = (() => {
    const w = world();
    w.applyCommand({ type: 'actor/v1', id: 'runner', move: [1, 0], pace: 3.0 });
    w.applyCommand({ type: 'actor/v1', id: 'walker', clip: 'run' });
    for (let i = 1; i <= 25; i++) {
      if (i === 10) w.focus = [[100, 0, 100]];
      step(w);
    }
    const rn = w.actors.byId.get('runner');
    const wk = w.actors.byId.get('walker');
    const fk = rn.data.parts.findIndex((p) => p.name === 'foreArmL');
    const fore = rn.parts[fk];
    const wkHead = wk.parts[wk.data.parts.findIndex((p) => p.name === 'head')];
    const hips = rn.parts[rn.data.parts.findIndex((p) => p.name === 'hips')];

    const pose = (o, t) => {
      const p = w.poseSeen(o, t);
      return p ? [...p.p, ...p.q] : null;
    };
    const seenProbes = [
      { object: fore.id, tick: 12, pose: pose(fore, 12) },
      { object: fore.id, tick: 12.5, pose: pose(fore, 12.5) },
      { object: fore.id, tick: 18.25, pose: pose(fore, 18.25) },
      { object: wkHead.id, tick: 15.25, pose: pose(wkHead, 15.25) },
      { object: fore.id, tick: 0, pose: pose(fore, 0) },
    ];
    // Compute runner's elbow world point at tick 12.5
    const p125 = w.poseSeen(fore, 12.5);
    const rotate = (v, q) => {
      const [qx, qy, qz, qw] = q;
      const tx = 2 * (qy * v[2] - qz * v[1]), ty = 2 * (qz * v[0] - qx * v[2]), tz = 2 * (qx * v[1] - qy * v[0]);
      return [v[0] + qw * tx + qy * tz - qz * ty, v[1] + qw * ty + qz * tx - qx * tz, v[2] + qw * tz + qx * ty - qy * tx];
    };
    const elbowLocal125 = [rn.heads[3 * fk] * rn.data.cell, rn.heads[3 * fk + 1] * rn.data.cell, rn.heads[3 * fk + 2] * rn.data.cell];
    const elbowRot = rotate(elbowLocal125, p125.q);
    const elbowWorld125 = [p125.p[0] + elbowRot[0], p125.p[1] + elbowRot[1], p125.p[2] + elbowRot[2]];
    const reach125 = w.reach(fore, elbowLocal125, 0.1, elbowWorld125, 12.5).map(([o, l]) => ({ object: o.id, local: l }));

    // Aimed dig at tick 12.5 (runner moved far away by tick 25!)
    w.actorHits.length = 0;
    const digCells = w.applyCommand({ type: 'dig', object: fore.id, local: elbowLocal125, point: elbowWorld125, radius: 0.1, energy: 3, tick: 12.5 });
    const digHits = structuredClone(w.actorHits);
    const digParts = reach125.map((r) => ({ id: r.object, ...cellsHash(w.object(r.object)) }));

    // Aimed shoot at tick 15.25 on walker's head (while far!)
    w.actorHits.length = 0;
    const ph1525 = w.poseSeen(wkHead, 15.25);
    const hLocal = wkHead.dims.map((d) => d * 0.005);
    const hRot = rotate(hLocal, ph1525.q);
    const hWorld = [ph1525.p[0] + hRot[0], ph1525.p[1] + hRot[1], ph1525.p[2] + hRot[2]];
    const shootCells = w.applyCommand({ type: 'shoot', object: wkHead.id, local: hLocal, point: hWorld, direction: [0, 0, -1], radius: 0.06, energy: 3.4, impulse: 0.4, tick: 15.25 });
    const shootHits = structuredClone(w.actorHits);
    const shootPart = { id: wkHead.id, ...cellsHash(wkHead) };

    // Aimed explode at tick 14.0 on runner's hips (must hit runner at tick 14, NOT tick 25!)
    w.actorHits.length = 0;
    const ph14 = w.poseSeen(hips, 14.0);
    const hipsLocal = hips.dims.map((d) => d * 0.005);
    const hipsRot = rotate(hipsLocal, ph14.q);
    const hipsWorld14 = [ph14.p[0] + hipsRot[0], ph14.p[1] + hipsRot[1], ph14.p[2] + hipsRot[2]];
    const explodeCells = w.applyCommand({ type: 'explode', object: hips.id, point: hipsWorld14, radius: 0.35, force: 300, tick: 14.0 });
    const explodeHits = structuredClone(w.actorHits);
    const explodeParts = rn.parts.map((o) => ({ id: o.id, ...cellsHash(o) }));

    // Step past 32 steps so tick 12 drops out of PAST ring, and test limp poseSeen === null
    for (let i = 0; i < 25; i++) step(w);
    const oldPose = pose(fore, 12);
    w.applyCommand({ type: 'actor/v1', id: 'runner', ragdoll: true });
    const limpPose = pose(fore, 45);

    return {
      seenProbes,
      elbowLocal125,
      elbowWorld125,
      reach125,
      digCells,
      digHits,
      digParts,
      hLocal,
      hWorld,
      shootCells,
      shootHits,
      shootPart,
      hipsWorld14,
      explodeCells,
      explodeHits,
      explodeParts,
      oldPose,
      limpPose,
    };
  })();

  writeFileSync(dir + 'runtime.json', JSON.stringify({ spawnRemove, capsule, hits, aimed }));
  console.log(
    'runtime: spawn',
    spawnRemove.guestInit.parts.length,
    'parts, hits',
    hits.recorded.length,
    '(cap',
    hits.capLen,
    'dropped',
    hits.capDropped + '), aimed reach',
    aimed.reach125.length,
    'dig',
    aimed.digCells,
    'shoot',
    aimed.shootCells,
    'explode',
    aimed.explodeCells,
  );
}

// ---- local/actors-erika.json (Mixamo's Erika in test-mixamo, on this computer only: git-ignored, as her files)
{
  const { existsSync } = await import('node:fs');
  if (existsSync(oracle + 'scenes/models/local/erika-archer.fbx')) {
    const local = fileURLToPath(new URL('../../crates/tp-world/tests/data/local/', import.meta.url));
    mkdirSync(local, { recursive: true });
    const mixamo = await loadScene('test-mixamo', pathToFileURL(oracle + 'scenes/'));
    const w = buildWorld(structuredClone(mixamo));
    for (const a of w.actors.list) for (const o of a.parts) o.materialize();
    const names = w.actors.list[0].data.parts.map((p) => p.name);
    const arm = names.find((n) => /forearm/i.test(n) && /left/i.test(n)) ?? names[names.length - 1];
    const SCHEDULE = {
      10: [{ id: 'rest', aim: { yaw: 35, pitch: 20 } }, { id: 'struck', clip: 'course', fade: 0.3 }],
      40: [{ id: 'in-place', clip: 'rest', then: 'struck', fade: 0.25 }, { id: 'runner-woman', heading: 200 }],
      70: [{ id: 'rest', sever: arm }],
      90: [{ id: 'in-place', ragdoll: true, impulse: [30, 20, 0] }],
    };
    const frames = [],
      limp = [];
    for (let i = 1; i <= 120; i++) {
      step(w);
      for (const c of SCHEDULE[i] ?? []) {
        w.actors.command({ type: 'actor/v1', ...c });
        if (c.sever || c.ragdoll) limp.push(structuredClone({ after: i, command: c, state: limpState(w, w.actors.byId.get(c.id)) }));
      }
      if (i % 10 === 0) frames.push(structuredClone({ step: i, actors: w.actors.list.map(actorState) }));
    }
    writeFileSync(local + 'actors-erika.json', JSON.stringify({ schedule: SCHEDULE, frames, limp }));
    console.log('erika:', frames.length, 'frames,', limp.map((l) => `${l.command.id} limp ${l.state.limp.length} joints ${l.state.joints.length}`).join('; '), '| severed part', arm);
  }
}
