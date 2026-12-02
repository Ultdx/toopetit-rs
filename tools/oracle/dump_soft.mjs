// The oracle's soft bodies (`physics/soft.ts`: `SoftBody`, and `rendering/deform.ts`: `displacement`, `forwardVoxelize`) on `lab`'s two
// soft objects (the rubber block and the cushion), built by `buildWorld` without physics: nothing comes out of Rapier. The carrier is a
// stub body (its velocity, rotation and translation given step by step) and the contacts a stub `ContactWorld` (their impulses,
// normals and points given step by step), so every number the lattice reads is in the golden. Dumped:
// - each object's lattice as built (`new SoftBody`: its 5 × 4 × 5 nodes' rest, mass, centre of mass and box, its links), and the order
//   of its bricks as `each` visits them (the sums of `updateMass` follow it);
// - `cut` twice on the rubber block, and on the cushion a box of cells removed then `updateMass` (links broken, masses after);
// - `kick` three times on a fresh rubber block;
// - steps (`step`, dt 1/60): the rubber block dropped onto a floor (free fall, an impact, at rest, asleep), the cushion on a tilted
//   carrier under a load (a floor below, a box above, flipped manifolds), the rubber block grabbed; at each step the hash of every
//   active node's displacement, rate and smoothed force (FNV-1a 64 of their f64 bytes), the stress, the collider moves; in full at a few
//   steps;
// - the drawn deformation of the squashed rubber block (`forwardVoxelize` of its surface cells with the lattice's f32 positions).
// The golden of `crates/tp-world/tests/soft_oracle.rs`.
//   node tools/oracle/dump_soft.mjs [out.json]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { SoftBody } = await imp('src/engine/physics/soft.js');
const { displacement, forwardVoxelize } = await imp('src/engine/rendering/deform.js');
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/soft/soft-golden.json', import.meta.url));
mkdirSync(dirname(out), { recursive: true });

// FNV-1a 64 of a list of integers (each XORed whole, as `dump_felling.mjs`), and of the little-endian bytes of a list of doubles.
const fnv = (xs) => {
  let h = 0xcbf29ce484222325n;
  for (const x of xs) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const f64 = new Float64Array(1),
  bytes = new Uint8Array(f64.buffer);
const fnvF64 = (xs) => {
  let h = 0xcbf29ce484222325n;
  for (const x of xs) {
    f64[0] = x;
    for (const b of bytes) h = BigInt.asUintN(64, (h ^ BigInt(b)) * 0x100000001b3n);
  }
  return h.toString(16);
};
const fin = (v) => (v.every(Number.isFinite) ? [...v] : null);

const scene = await loadScene('lab', pathToFileURL(oracle + 'scenes/'));
const fresh = (id) => {
  const w = buildWorld(scene),
    o = w.objects.find((x) => x.id === id);
  if (!o) throw Error(id + ' not made');
  return o;
};
const brickOrder = (o) => {
  const v = o.materialize();
  return { bricks: [...v.bricks.keys()], uniform: [...(v.uniform ?? new Map()).keys()] };
};
const lattice = (s) => ({
  nodes: s.nodes.map((n) => ({ rest: n.rest, mass: n.mass, com: n.com, min: fin(n.min), max: fin(n.max) })),
  links: s.constraints.map((c) => [c.a, c.b, c.length, c.broken ? 1 : 0]),
  fractures: s.fractures,
});
const topology = (s) => {
  const t = s.refreshTopology();
  return { active: t.active, neighbours: t.neighbours };
};

const golden = { scene: 'lab', objects: [], cuts: [], removal: null, kicks: null, runs: [], deform: null };

// 1. The lattices as built.
for (const id of ['rubber', 'cushion']) {
  const o = fresh(id),
    s = new SoftBody(o);
  golden.objects.push({
    id,
    material: o.material,
    densityScale: o.densityScale,
    dims: o.dims,
    size: s.size,
    cell: s.cell,
    order: brickOrder(o),
    count: o.materialize().count,
    ...lattice(s),
    topology: topology(s),
  });
}

// 2. Cuts (`cut`: links crossed by a sphere broken), one after the other on the same lattice.
{
  const s = new SoftBody(fresh('rubber'));
  for (const [center, radius] of [
    [[0.18, 0.16, 0.17], 0.03],
    [[0.05, 0.3, 0.0], 0.09],
  ]) {
    s.cut(center, radius);
    golden.cuts.push({ center, radius, broken: s.constraints.flatMap((c, i) => (c.broken ? [i] : [])), fractures: s.fractures, topology: topology(s) });
  }
}

// 3. A box of the cushion's cells removed (`setVoxel` 0, z then y then x), then `updateMass`.
{
  const o = fresh('cushion'),
    s = new SoftBody(o),
    box = [0, 0, 0, 22, 19, 16];
  let removed = 0;
  for (let z = box[2]; z < box[5]; z++)
    for (let y = box[1]; y < box[4]; y++)
      for (let x = box[0]; x < box[3]; x++) if (o.getVoxel(x, y, z)) removed += Number(o.setVoxel(x, y, z, 0));
  s.updateMass();
  golden.removal = { id: 'cushion', box, removed, order: brickOrder(o), ...lattice(s), topology: topology(s) };
}

// 4. Kicks on a fresh rubber block: each node's rate after the three.
{
  const s = new SoftBody(fresh('rubber')),
    kicks = [
      [[0.18, 0.32, 0.17], [0, -0.4, 0]],
      [[0.0, 0.1, 0.1], [2.5, 0.3, -0.2]],
      [[0.3, 0.05, 0.3], [-0.01, 0.02, 0.005]],
    ];
  for (const [p, i] of kicks) s.kick(p, i);
  golden.kicks = { id: 'rubber', kicks, w: s.nodes.map((n) => n.w) };
}

// 5. Steps on a stub carrier and stub contacts.
const DT = 1 / 60;
// A run: the object, its carrier and contacts per step, a grab. `contacts(k)`: [node, other, impulses, normal, local points, flipped].
const OTHERS = { floor: { handle: 500, parent: 9 }, load: { handle: 501, parent: null } };
function run(name, id, steps, carrier, contacts, grab = null, full = []) {
  const o = fresh(id),
    s = new SoftBody(o),
    cur = { v: [0, 0, 0], q: [0, 0, 0, 1], t: [...o.position], sleeping: false };
  let woke = 0;
  o.body = {
    linvel: () => ({ x: cur.v[0], y: cur.v[1], z: cur.v[2] }),
    rotation: () => ({ x: cur.q[0], y: cur.q[1], z: cur.q[2], w: cur.q[3] }),
    translation: () => ({ x: cur.t[0], y: cur.t[1], z: cur.t[2] }),
    isSleeping: () => cur.sleeping,
    wakeUp: () => woke++,
  };
  // (the node colliders as `rebuildSoftColliders` hands them out: one per node with mass, its handle the node's index here)
  const placed = [],
    colliders = new Map();
  s.nodes.forEach((n, i) => {
    if (n.mass <= 0) return;
    n.colliderHandle = i;
    colliders.set(i, { handle: i, parent: () => ({ handle: 1 }), setTranslationWrtParent: (t) => placed.push([i, t.x, t.y, t.z]) });
  });
  const others = new Map(Object.values(OTHERS).map((x) => [x.handle, { handle: x.handle, parent: () => (x.parent === null ? null : { handle: x.parent }) }]));
  let now = [];
  const sim = {
    getCollider: (h) => colliders.get(h) ?? null,
    contactPairsWith: (c, f) => {
      for (const k of now) if (k[0] === c.handle) f(others.get(OTHERS[k[1]].handle));
    },
    contactPair: (a, b, f) => {
      for (const [node, other, impulses, normal, points, flipped] of now) {
        if (node !== a.handle || OTHERS[other].handle !== b.handle) continue;
        f(
          {
            numSolverContacts: () => points.length,
            numContacts: () => impulses.length,
            contactImpulse: (i) => impulses[i],
            normal: () => ({ x: normal[0], y: normal[1], z: normal[2] }),
            solverContactPoint: (i) => ({ x: points[i][0], y: points[i][1], z: points[i][2] }),
          },
          flipped,
        );
      }
    },
  };
  if (grab) s.beginGrab(grab.at);
  const record = { name, id, dt: DT, grab, steps: [] };
  let last = null;
  for (let k = 0; k < steps; k++) {
    Object.assign(cur, carrier(k, o));
    now = contacts(k, s, cur);
    if (grab && s.grab) s.grab.target = grab.target;
    placed.length = 0;
    woke = 0;
    s.step(DT, { sim });
    const active = s.nodes.flatMap((n, i) => (n.mass > 0 ? [i] : [])),
      state = active.flatMap((i) => {
        const n = s.nodes[i];
        return [...n.u, ...n.w, ...(n.force ?? [0, 0, 0])];
      });
    // (`contacts` null: the same as the step before; the collider moves as their count and hash, in full with the nodes at a few steps)
    const json = JSON.stringify(now),
      step = {
        carrier: { v: cur.v, q: cur.q, t: cur.t, sleeping: cur.sleeping },
        contacts: json === last ? null : now,
        hash: fnvF64(state),
        stress: s.stress,
        sleeping: s.sleeping,
        placed: placed.length,
        placedHash: fnvF64(placed.flat()),
        woke,
      };
    last = json;
    if (full.includes(k)) {
      step.nodes = active.map((i) => ({ i, u: s.nodes[i].u, w: s.nodes[i].w, force: s.nodes[i].force ?? null }));
      step.moves = placed.map((p) => [...p]);
    }
    record.steps.push(step);
  }
  record.positions = Array.from(s.positions());
  golden.runs.push(record);
  return { o, s };
}

// The bottom (and top) nodes' contacts: one manifold per node with matter in the lattice's lowest (highest) layer, two points at
// its box's lower (upper) corners in the world, `impulses` given per point.
const layer = (s, y) => s.nodes.flatMap((n, i) => (n.mass > 0 && Math.floor(i / 5) % 4 === y ? [i] : []));
const toWorld = (cur, p) => {
  // (the carrier's rotation applied as `math.ts:rotate`, then its translation: the inverse of the step's `toLocal`)
  const [x, y, z] = p,
    [qx, qy, qz, qw] = cur.q,
    tx = 2 * (qy * z - qz * y),
    ty = 2 * (qz * x - qx * z),
    tz = 2 * (qx * y - qy * x);
  return [cur.t[0] + x + qw * tx + qy * tz - qz * ty, cur.t[1] + y + qw * ty + qz * tx - qx * tz, cur.t[2] + z + qw * tz + qx * ty - qy * tx];
};
const pads = (s, cur, nodes, top, other, each, normal, flipped) =>
  nodes.map((i) => {
    const n = s.nodes[i],
      y = top ? n.max[1] : n.min[1];
    return [i, other, [each, each * 0.75], normal, [toWorld(cur, [n.min[0], y, n.min[2]]), toWorld(cur, [n.max[0], y, n.max[2]])], flipped];
  });

// (a) The rubber block dropped: 8 steps falling, an impact, at rest, asleep from step 50.
let dropped = null;
{
  const fall = (k) => [0, -9.81 * (k + 1) * DT, 0];
  const r = run(
    'rubber-drop',
    'rubber',
    60,
    (k, o) => ({ v: k < 8 ? fall(k) : k === 8 ? [0, -0.02, 0] : [0, 0, 0], q: [0, 0, 0, 1], t: [o.position[0], o.position[1] + (k < 8 ? -0.5 * 9.81 * ((k + 1) * DT) ** 2 : -0.1), o.position[2]], sleeping: k >= 50 }),
    // (the impact takes the block's momentum, then each step its weight, spread over the bottom nodes' points: 1 and 0.75 each)
    (k, s, cur) => {
      if (k < 8) return [];
      const bottom = layer(s, 0),
        mass = s.nodes.reduce((a, n) => a + n.mass, 0),
        each = (k === 8 ? mass * 9.81 * 9 * DT : mass * 9.81 * DT) / (bottom.length * 1.75);
      return pads(s, cur, bottom, false, 'floor', each, [0, -1, 0], false);
    },
    null,
    [0, 8, 9, 20, 59],
  );
  dropped = r;
}
// (b) The cushion on a carrier turned 20° about z, sliding slowly (the smoothing's 0.08), a floor under it and a box resting on it
// (that manifold flipped, its body without a parent: keyed by its collider).
run(
  'cushion-load',
  'cushion',
  40,
  (k, o) => ({ v: [0.05, 0, 0], q: [0, 0, 0.17364817766693033, 0.984807753012208], t: [...o.position] }),
  // (the floor holds the cushion's weight and, from step 10, a 5 kg box's on its top nodes)
  (k, s, cur) => {
    const bottom = layer(s, 0),
      top = layer(s, 3),
      mass = s.nodes.reduce((a, n) => a + n.mass, 0) + (k >= 10 ? 5 : 0);
    return [
      ...pads(s, cur, bottom, false, 'floor', (mass * 9.81 * DT) / (bottom.length * 1.75), [0, -0.9396926207859083, 0.3420201433256687], false),
      ...(k >= 10 ? pads(s, cur, top, true, 'load', (5 * 9.81 * DT) / (top.length * 1.75), [0, -1, 0], true) : []),
    ];
  },
  null,
  [0, 10, 11, 39],
);
// (c) The rubber block grabbed near a top corner and pulled 5 cm up and aside, no contacts.
run(
  'rubber-grab',
  'rubber',
  30,
  (k, o) => ({ v: [0, 0, 0], q: [0, 0, 0, 1], t: [...o.position] }),
  () => [],
  { at: [0.3, 0.3, 0.28], target: [0.33, 0.35, 0.3] },
  [0, 1, 10, 29],
);
// (d) The rubber block asleep on its carrier (the step returns at once, its velocity kept), then woken.
run(
  'rubber-asleep',
  'rubber',
  4,
  (k, o) => ({ v: k < 2 ? [0, 0, 0] : [0.2, 0, 0], q: [0, 0, 0, 1], t: [...o.position], sleeping: k < 2 }),
  () => [],
  null,
  [0, 2, 3],
);

// 6. The drawn deformation of the dropped block (its lattice as it ended: `positions()`, f32), from its surface cells (the deformation
// cache's `surfaceEntries`: cells with an empty face neighbour, in `each`'s order).
{
  const { o, s } = dropped,
    v = o.materialize(),
    entries = [];
  v.each((x, y, z, m) => {
    if (!v.get(x - 1, y, z) || !v.get(x + 1, y, z) || !v.get(x, y - 1, z) || !v.get(x, y + 1, z) || !v.get(x, y, z - 1) || !v.get(x, y, z + 1))
      entries.push([x, y, z, m]);
  });
  const nodes = s.positions(),
    d = forwardVoxelize(o.dims, entries, nodes),
    samples = [
      [0, 0, 0],
      [0.18, 0.0, 0.17],
      [0.1, 0.05, 0.3],
      [0.355, 0.315, 0.335],
      [0.2, 0.12, 0.04],
    ].map((p) => ({ p, d: displacement(p, s.size, nodes) }));
  golden.deform = {
    id: o.id,
    surface: entries.length,
    dims: d.dims,
    offset: d.offset,
    count: d.count,
    bricks: d.bricks.map(([k, b]) => [k, fnv(b)]),
    sources: d.sources.length,
    sourcesHash: fnv(d.sources.flat()),
    samples,
  };
}

writeFileSync(out, JSON.stringify(golden));
console.log('wrote', out, golden.runs.map((r) => r.name + ' ' + r.steps.length).join(', '));
