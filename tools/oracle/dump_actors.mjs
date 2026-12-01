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
