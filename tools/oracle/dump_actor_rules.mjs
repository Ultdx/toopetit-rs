// The oracle's model actors as a game's rules and queries read them (`actors.ts`, `queries.ts`, `step-rules.ts`), in test-models built
// without physics as `dump_actors.mjs` builds it. One golden of the port's (`crates/tp-world/tests/actors_oracle.rs`), into
// `crates/tp-world/tests/data/actors/rules.json`:
// - queries: rays toward the actors' parts (animated, and a limp actor's: bodies where they are) with each filter of phase 38 (`actors`
//   true or some, `ignoreActors` true or some, an object ignored, bodies off), a hit's actor, part and point in the part; free boxes about
//   a limp part and an animated one, an actor's parts ignored.
// - carried: actors carried by two players' walking characters (`player`, `world.playerBody` given here as the simulation worker gives
//   it: a character's feet and whether it is on the ground), turned to their way or to a heading, let go, a carried actor gone limp; who
//   may bind an actor (`world.commandPlayer`); `touching` of an animated actor (its feet when its carrier is on the ground; the physics'
//   own `touching` stubbed to nothing: none of its parts has a body).
// - hits: the rules' `ctx.hits()` at each step (`RulesRunner`), the hits of the commands given between the steps (push, push with
//   `hit: false`, dig, shoot, explode on parts), the rules' own push at a step (gone before they read again); the hits of a step cleared
//   after the rules' turn as the simulation worker clears them (`world.stepHits.length = 0`).
// - seats: a vehicle with three seats added to test-models (`CART`, turned 30°), `vehicle/v1` `seat` commands taken, refused, exchanged
//   (`swap`), left; by actors (carried by their seat: their roots and headings at the next steps; set down at the exit) and by a player that
//   is no actor; each answer, the riders after, the actors' riding, roots and headings.
//   node tools/oracle/dump_actor_rules.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { WorldQueries, isPending } = await imp('src/engine/simulation/queries.js');
const { RulesRunner } = await imp('src/engine/simulation/step-rules.js');
const dir = fileURLToPath(new URL('../../crates/tp-world/tests/data/actors/', import.meta.url));
mkdirSync(dir, { recursive: true });
const scene = await loadScene('test-models', pathToFileURL(oracle + 'scenes/'));

// (as dump_actors.mjs: its actors' parts made at once, as a world with physics makes them)
// (a cart: a rigid box of wood turned 30° about y, a vehicle on wheels with three seats, one with its own exit; its rotation exact)
const half = (15 * Math.PI) / 180;
export const CART = {
  id: 'cart',
  mode: 'RIGID',
  generator: { type: 'solid' },
  material: 'wood',
  dims: [160, 60, 260],
  position: [2.6, 0, 0.4],
  rotation: [0, Math.sin(half), 0, Math.cos(half)],
  vehicle: {
    type: 'wheels',
    mass: 400,
    engine: { force: 2000, speed: 10 },
    brake: 3000,
    steer: 30,
    grip: 1,
    suspension: { rest: 0.3, travel: 0.2, stiffness: 30, damping: 0.5 },
    wheels: [{ at: [0.1, 0.3, 0.4], radius: 0.3, width: 0.2, steer: false }, { at: [1.5, 0.3, 0.4], radius: 0.3, width: 0.2, steer: false }],
    seats: [{ id: 'driver', at: [0.4, 0.9, 1.2] }, { id: 'back', at: [1.2, 0.9, 0.5], exit: [2.4, 0, 0.5] }, { id: 'roof', at: [0.8, 1.6, 2.0] }],
  },
};
const world = (edit) => {
  const d = structuredClone(scene);
  edit?.(d);
  const w = buildWorld(d);
  for (const a of w.actors.list) for (const o of a.parts) o.materialize();
  return w;
};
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
const centre = (o) => o.toWorld(o.dims.map((d) => d * 0.005));
const partOf = (w, actor, name) => {
  const a = w.actors.byId.get(actor);
  return a.parts[a.data.parts.findIndex((p) => p.name === name)];
};
const enc = (v) => (isPending(v) ? 'pending' : v);
// (an answer refused: its error)
const tryApply = (w, c) => {
  try {
    return { ok: w.applyCommand(c) };
  } catch (e) {
    return { refused: String(e.message ?? e) };
  }
};

// ---- queries
const queries = (() => {
  const w = world();
  const STEPS = 40;
  for (let i = 1; i <= STEPS; i++) step(w);
  // (the runner limp where it stands: its parts bodies where they are, read before any step moves them)
  w.applyCommand({ type: 'actor/v1', id: 'runner', ragdoll: true });
  const q = new WorldQueries(w, { mirror: false });
  const list = [];
  const add = (kind, args, answer) => list.push({ kind, args, answer: enc(answer) });
  const FILTERS = [
    {},
    { actors: true },
    { actors: ['walker'] },
    { actors: ['immobile', 'runner'] },
    { actors: true, ignoreActors: ['walker'] },
    { actors: true, ignoreActors: true },
    { ignoreActors: ['runner'] },
    { ignoreActors: true },
    { actors: [] },
    { actors: true, bodies: false },
    { actors: true, statics: false, terrain: false },
  ];
  const TARGETS = [
    ['walker', 'head'],
    ['walker', 'hips'],
    ['walker', 'foreArmL'],
    ['immobile', 'spine1'],
    ['immobile', 'legR'],
    ['runner', 'head'],
    ['runner', 'upLegL'],
  ];
  for (const [actor, name] of TARGETS) {
    const o = partOf(w, actor, name),
      c = centre(o);
    const rays = [
      [[c[0] + 2, c[1] + 0.01, c[2] + 0.02], [-1, 0, -0.01]],
      [[c[0] + 0.01, c[1] + 2.5, c[2] - 0.01], [0, -1, 0]],
      [[c[0] - 1.4, c[1] + 0.8, c[2] + 1.1], [1.4, -0.8, -1.1]],
    ];
    for (const f of [...FILTERS, { actors: true, ignore: [o.id] }]) for (const [from, d] of rays) add('ray', [from, d, 4, f], q.ray(from, d, 4, f));
    const s = 0.04;
    for (const f of [{}, { ignoreActors: [actor] }, { ignoreActors: true }, { actors: true }, { bodies: false }]) {
      const lo = [c[0] - s, c[1] - s, c[2] - s],
        hi = [c[0] + s, c[1] + s, c[2] + s];
      add('boxFree', [lo, hi, f], q.boxFree(lo, hi, f));
    }
  }
  return { steps: STEPS, list };
})();

// ---- carried
const carried = (() => {
  const w = world();
  // (two players' walking characters, as the worker gives them: '' the page's own)
  const bodies = { '': { feet: [0.4, 0, -0.6], grounded: true }, 1: { feet: [-1.2, 0, 0.8], grounded: false } };
  w.playerBody = (id) => bodies[id] ?? null;
  const SCHEDULE = {
    10: [{ id: 'walker', player: '' }],
    30: [{ id: 'runner', player: '1' }, { id: 'immobile', player: '', heading: 90 }],
    70: [{ id: 'walker', player: null }],
    90: [{ id: 'runner', ragdoll: true }],
    100: [{ id: 'immobile', heading: null }],
  };
  // (who may bind: a client binds an actor to its own character only, '' from it its own)
  const BINDS = [
    [undefined, { id: 'walker', player: 'x' }],
    ['p2', { id: 'walker', player: '1' }],
    ['p2', { id: 'walker', player: '' }],
    ['p2', { id: 'walker', player: 'p2' }],
    ['p2', { id: 'walker', player: null }],
    [undefined, { id: 'walker', player: 3 }],
  ];
  const frames = [],
    answers = [];
  const touching = (id) => {
    const keep = w.physics;
    w.physics = { touching: () => 0 };
    const t = w.actors.touching(id);
    w.physics = keep;
    return t;
  };
  const END = 120;
  for (let i = 1; i <= END; i++) {
    // (the characters walk before the step: the actors read their feet of the step before)
    const a = bodies[''].feet,
      b = bodies[1].feet;
    if (i < 60) (a[0] += 0.02), (a[2] += 0.01);
    else (a[0] -= 0.005), (a[2] += 0.03);
    b[0] += 0.03;
    b[2] -= i < 50 ? 0.0 : 0.02;
    bodies[1].grounded = i % 20 < 10;
    step(w);
    for (const c of SCHEDULE[i] ?? []) answers.push({ after: i, command: { type: 'actor/v1', ...c }, ...tryApply(w, { type: 'actor/v1', ...c }) });
    if (i === 110)
      for (const [by, c] of BINDS) {
        w.commandPlayer = by;
        const r = tryApply(w, { type: 'actor/v1', ...c });
        const carrier = w.actors.byId.get(c.id).carrier;
        w.commandPlayer = undefined;
        answers.push({ after: i, by: by ?? null, command: { type: 'actor/v1', ...c }, ...r, carrier });
      }
    if (i % 5 === 0 || (i >= 28 && i <= 34))
      frames.push({
        step: i,
        feet: { '': [...bodies[''].feet], 1: [...bodies[1].feet] },
        grounded: { '': bodies[''].grounded, 1: bodies[1].grounded },
        actors: w.actors.list.map((x) => ({ id: x.id, p: [...x.p], yaw: x.yaw, carrier: x.carrier, ragdoll: x.ragdoll, touching: touching(x.id) })),
      });
  }
  return { frames, answers };
})();

// ---- hits through the rules
const hits = (() => {
  const w = world();
  const seen = [];
  const rules = {
    onStep(ctx) {
      seen.push({ tick: ctx.tick, hits: structuredClone(ctx.hits()) });
      // (the rules' own push: noted in the step's hits, gone before their next turn)
      if (ctx.tick === 25) {
        const head = partOf(w, 'walker', 'head');
        ctx.command({ type: 'push/v1', object: head.id, point: centre(head), impulse: [0.5, 0, 0] });
      }
    },
  };
  const runner = new RulesRunner(w, rules, () => []);
  const given = [];
  for (let i = 1; i <= 40; i++) {
    step(w);
    runner.step();
    // (as the worker: the hits since the rules' last step, read by them, gone)
    w.stepHits.length = 0;
    const head = partOf(w, 'immobile', 'head'),
      headPt = centre(head);
    if (i === 10) {
      w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [1, 0, 0] });
      w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [1, 0, 0], hit: false });
      given.push({ after: i, kind: 'push', object: head.id, point: headPt });
    }
    if (i === 20) {
      const sp = partOf(w, 'walker', 'spine1'),
        local = sp.dims.map((d) => d * 0.005),
        pt = sp.toWorld(local);
      const cells = w.applyCommand({ type: 'shoot', object: sp.id, local, point: pt, direction: [0, 0, -1], radius: 0.05, energy: 3.4, impulse: 0.5 });
      const hips = partOf(w, 'runner', 'hips'),
        hp = centre(hips);
      w.applyCommand({ type: 'explode', object: hips.id, point: hp, radius: 0.3, force: 300 });
      given.push({ after: i, kind: 'shoot', object: sp.id, local, point: pt, cells }, { after: i, kind: 'explode', object: hips.id, point: hp });
    }
    if (i === 30) {
      w.applyCommand({ type: 'actor/v1', id: 'immobile', ragdoll: true });
      w.applyCommand({ type: 'push/v1', object: head.id, point: headPt, impulse: [2, 0, 0] });
      given.push({ after: i, kind: 'limp push', object: head.id, point: headPt });
    }
  }
  return { given, seen: seen.filter((s) => s.hits.length || s.tick === 26) };
})();

// ---- seats
const seats = (() => {
  const w = world((d) => d.objects.push(structuredClone(CART)));
  for (let i = 1; i <= 10; i++) step(w);
  const v = w.vehicles.byId.get('cart');
  const list = [];
  const COMMANDS = [
    { who: 'walker', id: 'driver' },
    { who: 'runner', id: 'driver' },
    { who: 'runner', id: 'driver', swap: true },
    { who: 'p1', id: 'back' },
    { who: 'immobile', id: 'back', swap: true },
    { who: 'runner', id: 'back', swap: true },
    { who: 'immobile', id: null },
    { who: 'runner', id: 'roof' },
    { who: 'runner', id: 'nowhere' },
    { who: '', id: 'back' },
    { who: 'p1', id: null },
    { who: 'walker', id: 'back', size: { radius: 0.4, height: 2.2 } },
    { who: 'walker', id: null, size: { radius: 0.4, height: 2.2 } },
    { who: 'runner', id: null },
  ];
  const state = () => w.actors.list.map((a) => ({ id: a.id, riding: a.riding ? [a.riding.vehicle, a.riding.seat] : null, p: [...a.p], yaw: a.yaw }));
  for (const [k, s] of COMMANDS.entries()) {
    const command = { type: 'vehicle/v1', vehicle: 'cart', seat: s };
    const r = tryApply(w, command);
    const after = state();
    step(w);
    step(w);
    list.push({ command, ...r, riders: [...(v.riders ?? new Map())], after, stepped: state() });
  }
  const unknown = tryApply(w, { type: 'vehicle/v1', vehicle: 'wagon', seat: { who: 'walker', id: 'driver' } });
  return { cart: CART, list, unknown };
})();

const out = { queries, carried, hits, seats };
writeFileSync(dir + 'rules.json', JSON.stringify(out));
console.log('rules.json', JSON.stringify(out).length, 'bytes;', queries.list.length, 'queries,', carried.frames.length, 'carried frames,', hits.seen.length, 'hit steps');
