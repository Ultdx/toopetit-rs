// The oracle's scattered objects taken out of the terrain's render tree (`TreeLod.unstamp` without a GPU generator: `ChunkJob.instanceOf`,
// `instanceBricks`, `generateNode` with `unstamped`): `dunes`' and `test-river`'s 3 x 3 regions of instances around its spawn, the largest
// instance of each of its rules (as the scattered object made of it) their instance record, the level-0 bricks of the terrain their
// matter can reach, and each brick as generated before and after the object is taken out (FNV-1a 64 of its cells, `u<m>` for one
// matter). The golden of the port's (`unstamp_oracle.rs`).
//   node tools/oracle/dump_unstamp.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const dir = 'C:/Development/Projects/toopetit-rs/crates/tp-scene/tests/data/unstamp/';
mkdirSync(dir, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const sig = (c) => (typeof c === 'number' ? 'u' + c : fnv(c instanceof Uint8Array ? c : c.cells));
const out = { scenes: [] };
for (const id of ['dunes', 'test-river']) {
  const d = await loadScene(id, pathToFileURL(oracle + 'scenes/'));
  const w = buildWorld(d);
  const p = d.player?.spawn ?? d.camera?.target ?? [0, 0, 0];
  const job = w.terrain.job,
    origin = job.spec.origin,
    span = 64 * 16;
  // (the largest instance of each rule in the 3 x 3 regions of 64 x 64 columns around the spawn: `instanceRegion`'s records, as a
  // scattered object stands for them, stamped where it was made)
  const rx0 = Math.floor((p[0] - origin[0]) / 0.01 / span),
    rz0 = Math.floor((p[2] - origin[2]) / 0.01 / span),
    best = new Map();
  for (let rz = rz0 - 1; rz <= rz0 + 1; rz++)
    for (let rx = rx0 - 1; rx <= rx0 + 1; rx++)
      for (const s of job.instanceRegion(rx, rz)) {
        const size = s.dims[0] * s.dims[1] * s.dims[2],
          b = best.get(s.r);
        if (!b || size > b.size || (size === b.size && s.id < b.s.id)) best.set(s.r, { s, size });
      }
  const picked = [...best.values()].map((b) => b.s).sort((a, b) => (a.id < b.id ? -1 : 1));
  const objects = [];
  for (const s of picked) {
    const o = { id: s.id, position: s.position, rotation: s.rotation, dims: s.dims, scatter: { rule: s.r, seed: s.seed } },
      inst = job.instanceOf(o),
      bricks = job.instanceBricks(inst).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    job.lastIn = undefined;
    const before = bricks.map((b) => sig(job.generateNode(0, b[0], b[1], b[2])));
    (job.unstamped ??= new Set()).add(o.id);
    job.lastIn = undefined;
    const after = bricks.map((b) => sig(job.generateNode(0, b[0], b[1], b[2])));
    job.unstamped.delete(o.id);
    job.lastIn = undefined;
    objects.push({
      id: s.id,
      rule: s.r,
      seed: s.seed,
      position: s.position,
      rotation: s.rotation,
      dims: s.dims,
      inst: { p: inst.p, cos: inst.cos, sin: inst.sin, lo: inst.lo, hi: inst.hi },
      bricks: bricks.map((b, i) => [b, before[i], after[i]]),
    });
    console.log(s.id, 'bricks', bricks.length, 'changed', before.filter((x, i) => x !== after[i]).length);
  }
  out.scenes.push({ id, regions: [rx0, rz0], objects });
}
writeFileSync(dir + 'unstamp-golden.json', JSON.stringify(out));
