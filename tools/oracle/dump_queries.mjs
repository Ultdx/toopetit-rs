// The oracle's public queries of a world (`queries.ts`, `WorldQueries` of the authority: `{ mirror: false }`), on `dunes` built without
// physics (its rigid barrels and rocks are bodies where the scene put them, read in their voxels as the queries read them), its columns
// streamed around its objects: rays with each filter (default, no bodies, no statics, no terrain, an object ignored, some matters only,
// the relief of a column on its way), free boxes, a prefab's shape put down (`shapeFree`, its cells tested), upright capsules free and
// swept, the ground under points, a place to appear (`findSpawn`); a column marked on its way (`terrain.pending`) answers PENDING. Every
// query's input and answer (a hit: its t, point, normal, object, matter, column; PENDING as "pending"). The golden of the port's
// `queries_oracle.rs`.
//   node tools/oracle/dump_queries.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { WorldQueries, isPending } = await imp('src/engine/simulation/queries.js');
const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const out = path.resolve(here, '../..') + '/crates/tp-world/tests/data/queries/';
mkdirSync(out, { recursive: true });

const d = await loadScene('dunes', pathToFileURL(oracle + 'scenes/'));
const world = buildWorld(d);
// (the columns within 3 m of each named object's centre: the port's test loads the same)
const named = world.objects.filter((o) => !o.column && !o.streamed && ['barrel-1', 'barrel-2', 'rock-1', 'rock-2', 'cabin', 'fence', 'cabin-table-2', 'cabin-crate-8', 'tree-2'].includes(o.id));
const centre = (o) => {
  const [lo, hi] = o.bounds();
  return [0, 1, 2].map((a) => (lo[a] + hi[a]) / 2);
};
const points = named.map(centre);
world.stream(points, { all: true, radius: 3 });
const q = new WorldQueries(world, { mirror: false });
const enc = (v) => (isPending(v) ? 'pending' : v);
const queries = [];
const add = (kind, args, answer) => queries.push({ kind, args, answer: enc(answer) });

const FILTERS = [{}, { bodies: false }, { statics: false }, { terrain: false }, { matters: ['wood'] }];
for (const o of named) {
  const c = centre(o),
    [lo, hi] = o.bounds();
  for (const f of [...FILTERS, { ignore: [o.id] }]) {
    add('ray', [[c[0], hi[1] + 2, c[2]], [0, -1, 0], 6, f], q.ray([c[0], hi[1] + 2, c[2]], [0, -1, 0], 6, f));
    add('ray', [[hi[0] + 2, c[1], c[2] + 0.01], [-1, 0.05, 0.02], 6, f], q.ray([hi[0] + 2, c[1], c[2] + 0.01], [-1, 0.05, 0.02], 6, f));
  }
  const s = 0.1;
  for (const f of [{}, { bodies: false }, { statics: false }, { matters: ['steel'] }]) {
    const blo = [c[0] - s, c[1] - s, c[2] - s],
      bhi = [c[0] + s, c[1] + s, c[2] + s];
    add('boxFree', [blo, bhi, f], q.boxFree(blo, bhi, f));
    const alo = [c[0] - 0.3, hi[1] + 0.05, c[2] - 0.3],
      ahi = [c[0] + 0.3, hi[1] + 0.6, c[2] + 0.3];
    add('boxFree', [alo, ahi, f], q.boxFree(alo, ahi, f));
  }
  // (a large box: halved until its cells are read)
  add('boxFree', [[lo[0] - 1, lo[1], lo[2] - 1], [hi[0] + 1, hi[1] + 1, hi[2] + 1], {}], q.boxFree([lo[0] - 1, lo[1], lo[2] - 1], [hi[0] + 1, hi[1] + 1, hi[2] + 1]));
  for (const yaw of [0, 45, 90]) {
    const at = [c[0] + 0.4, lo[1], c[2]];
    add('shapeFree', ['barrel', at, yaw, {}], q.shapeFree(d.prefabs.barrel, at, yaw));
    const above = [c[0], hi[1] + 0.02, c[2]];
    add('shapeFree', ['barrel', above, yaw, {}], q.shapeFree(d.prefabs.barrel, above, yaw));
  }
  for (const feet of [[c[0], lo[1], c[2]], [c[0] + 1.5, lo[1], c[2] + 1.5], [c[0], hi[1] + 0.01, c[2]]]) {
    add('capsuleFree', [feet, 0.25, 1.7, {}], q.capsuleFree(feet, 0.25, 1.7));
    add('sweepCapsule', [feet, 0.25, 1.7, [1, 0, 0.3], 3, {}], q.sweepCapsule(feet, 0.25, 1.7, [1, 0, 0.3], 3));
    add('sweepCapsule', [feet, 0.25, 1.7, [0, 0, -1], 2, { bodies: false }], q.sweepCapsule(feet, 0.25, 1.7, [0, 0, -1], 2, { bodies: false }));
  }
  for (const [dx, dz] of [[0, 0], [0.7, 0.2], [-1.3, 0.9]]) {
    add('groundAt', [c[0] + dx, c[2] + dz, {}], q.groundAt(c[0] + dx, c[2] + dz));
    add('groundAt', [c[0] + dx, c[2] + dz, { from: c[1], bodies: false }], q.groundAt(c[0] + dx, c[2] + dz, { from: c[1], bodies: false }));
  }
  add('findSpawn', [c, {}], q.findSpawn(c));
  add('findSpawn', [c, { radius: 0.4, height: 1.2, reach: 2, step: 0.25 }], q.findSpawn(c, { radius: 0.4, height: 1.2, reach: 2, step: 0.25 }));
}
// A column on its way (`terrain.pending`): next to the first object's square, not loaded.
const t = world.terrain,
  c0 = points[0],
  [cx, cz] = t.job.chunkOf(c0[0], c0[2]);
let gone = null;
for (let k = 1; k < 30 && !gone; k++) if (!t.loaded.has(cx + k + ':' + cz)) gone = [cx + k, cz];
t.pending.add(gone[0] + ':' + gone[1]);
const pendingFrom = queries.length;
const S = 0.64,
  O = t.job.spec.origin,
  mid = [O[0] + (gone[0] + 0.5) * S, c0[1], O[2] + (gone[1] + 0.5) * S];
for (const f of [{}, { relief: true }]) {
  add('ray', [[mid[0] - 3, mid[1] + 1, mid[2]], [1, -0.05, 0], 8, f], q.ray([mid[0] - 3, mid[1] + 1, mid[2]], [1, -0.05, 0], 8, f));
  add('ray', [[mid[0], mid[1] + 4, mid[2]], [0, -1, 0], 10, f], q.ray([mid[0], mid[1] + 4, mid[2]], [0, -1, 0], 10, f));
  add('boxFree', [[mid[0] - 0.1, mid[1], mid[2] - 0.1], [mid[0] + 0.1, mid[1] + 0.2, mid[2] + 0.1], f], q.boxFree([mid[0] - 0.1, mid[1], mid[2] - 0.1], [mid[0] + 0.1, mid[1] + 0.2, mid[2] + 0.1], f));
}
add('findSpawn', [mid, {}], q.findSpawn(mid));
writeFileSync(out + 'queries.json', JSON.stringify({ scene: 'dunes', points, pending: gone, pendingFrom, queries }));
console.log('queries', queries.length, 'pending', gone, 'kinds', [...new Set(queries.map((x) => x.kind))].join(','), 'pending answers', queries.filter((x) => x.answer === 'pending').length);
