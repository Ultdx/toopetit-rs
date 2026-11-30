// The oracle's scattered objects as world objects (`TerrainField.makeScatter`, `ChunkJob.generate`): `test-forest`'s columns within 6 m
// of its spawn streamed, then each scattered object of them: its id (`<terrain>:<rule>:<cx>:<cz>:<i>`), rule, seed, pose, dimensions,
// whether it is decor, and its bricks (FNV-1a 64 of their cells, keys in order). The golden of the port's (`scatter_oracle.rs`).
//   node tools/oracle/dump_scatter.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const dir = 'C:/Development/Projects/toopetit-rs/crates/tp-world/tests/data/scatter/';
mkdirSync(dir, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const out = { scenes: [] };
for (const [id, R] of [['test-forest', 6]]) {
  const d = await loadScene(id, pathToFileURL(oracle + 'scenes/'));
  const w = buildWorld(d);
  const p = d.player?.spawn ?? d.camera?.target ?? [0, 0, 0];
  w.stream([p], { all: true, radius: R });
  const t = w.terrain;
  const columns = [...t.loaded.values()].map((e) => e.object.column);
  const objects = [];
  for (const o of w.objects) {
    if (!o.scatter) continue;
    const v = o.materialize(),
      keys = [...v.bricks.keys(), ...(v.uniform?.keys?.() ?? [])].sort((a, b) => a - b);
    objects.push({
      id: o.id,
      rule: o.scatter.rule,
      seed: o.scatter.seed,
      position: o.position,
      rotation: o.rotation,
      dims: o.dims,
      decor: !!o.decor,
      restsOn: o.restsOn,
      bricks: keys.map((k) => [k, fnv(v.cellsToRead(k))]),
    });
  }
  objects.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  out.scenes.push({ id, at: p, radius: R, columns, objects });
  console.log(id, 'columns', columns.length, 'scattered', objects.length, 'decor', objects.filter((o) => o.decor).length);
}
writeFileSync(dir + 'scatter-golden.json', JSON.stringify(out));
