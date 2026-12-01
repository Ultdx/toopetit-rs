// The oracle's resting objects cut (`splitDisconnected` on a static object with `restsOn`: `PartSearch`, `anchorsOf`, `splitResting`,
// `standingPiece`, `release`, `tip`), at the instant of the cut, no physics (`buildWorld` without one: nothing falls, the release and its
// tip are what the step after starts from). Cases in `dunes`, its scattered objects made around each: a tree's trunk cut through, the
// same trunk only notched, a rock sliced across, a branch of the crown cut off. Each cut is boxes of cells of the object removed one by
// one (`setVoxel`, z then y then x: the order of `o.removed`), then one pass (`splitDisconnected()`, untimed). Dumped: the cells removed,
// the parent after (mode, pose, dimensions, bricks, velocity, angular velocity), and every object the pass made (id order: pose,
// dimensions, mode, rests on, bricks). FNV-1a 64 of the cells, `u<m>` a uniform brick. The golden of the port's (`felling_oracle.rs`).
//   node tools/oracle/dump_felling.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const dir = 'C:/Development/Projects/toopetit-rs/crates/tp-world/tests/data/felling/';
mkdirSync(dir, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bricksOf = (o) => {
  const v = o.materialize(),
    keys = [...v.bricks.keys(), ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k)].sort((a, b) => a - b);
  return keys.map((k) => [k, v.uniformAt(k) ? 'u' + v.uniformAt(k) : fnv(v.cellsToRead(k))]);
};
const state = (o) => ({
  id: o.id,
  mode: o.mode,
  position: o.position,
  rotation: o.rotation,
  dims: o.dims,
  restsOn: o.restsOn ?? null,
  velocity: o.velocity ?? null,
  angularVelocity: o.angularVelocity ?? null,
  count: o.materialize().count,
  bricks: bricksOf(o),
});
// [name, object id, boxes of cells cut [x0, y0, z0, x1, y1, z1) in the object's frame, relative to its centre in x and z]
const CASES = [
  ['tree-severed', 'terrain:tree:-13:16:0', [[-16, 100, -16, 16, 106, 16]]],
  ['tree-notched', 'terrain:tree:-13:16:0', [[-16, 100, -16, 0, 106, 16]]],
  ['rock-sliced', 'terrain:rock:-11:13:0', [[-40, 20, -40, 40, 24, 40]]],
  // (a corner of the rock cut off on two sides, clear of the ground: a piece that falls)
  ['rock-corner', 'terrain:rock:-11:13:0', [[18, 23, -40, 20, 45, 40], [20, 23, -40, 40, 25, 40]]],
];
const out = { scene: 'dunes', cases: [] };
for (const [name, id, cut] of CASES) {
  const d = await loadScene('dunes', pathToFileURL(oracle + 'scenes/'));
  const w = buildWorld(d);
  // (its columns made around the spawn and the objects: their scattered objects in the world)
  w.stream([[-9.56, 0.5, 9.16], [-8.0, 0.5, 6.7]], { all: true, radius: 3 });
  const o = w.objects.find((x) => x.id === id);
  if (!o) throw Error(id + ' not made');
  const v = o.materialize(),
    cx = Math.floor(o.dims[0] / 2),
    cz = Math.floor(o.dims[2] / 2);
  const ids = new Set(w.objects.map((x) => x.id)),
    removed = [];
  for (const box of cut)
    for (let z = cz + box[2]; z < cz + box[5]; z++)
      for (let y = box[1]; y < box[4]; y++)
        for (let x = cx + box[0]; x < cx + box[3]; x++) if (v.get(x, y, z) && o.setVoxel(x, y, z, 0)) removed.push([x, y, z]);
  w.splitDisconnected();
  const made = w.objects.filter((x) => !ids.has(x.id)).sort((a, b) => (a.id < b.id ? -1 : 1));
  out.cases.push({ name, id, boxes: cut.map((box) => [cx + box[0], box[1], cz + box[2], cx + box[3], box[4], cz + box[5]]), removed: removed.length, removedHash: fnv(new Uint8Array(new Int32Array(removed.flat()).buffer)), parent: state(o), made: made.map(state) });
  console.log(name, 'removed', removed.length, 'parent', o.mode, o.materialize().count, 'made', made.map((m) => m.id + ' ' + m.mode + ' ' + m.materialize().count).join(', '));
}
writeFileSync(dir + 'felling-golden.json', JSON.stringify(out));
