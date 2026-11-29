// The oracle's column extents and unders for a grid of columns of a few scenes (golden data for the Rust port).
import { loadScene } from 'file:///C:/Development/Projects/test-voxel-engine/src/engine/world/scene.js';
import { ChunkJob } from 'file:///C:/Development/Projects/test-voxel-engine/src/engine/chunk/terrain.js';
const out = {};
for (const [id, dir] of [['dunes', null], ['mountains', null], ['caves', null], ['test-riviere', null], ['monde', 'examples/demo-game-toopetitcraft/scenes']]) {
  const d = await loadScene(id, dir ? new URL('file:///C:/Development/Projects/test-voxel-engine/' + dir + '/') : new URL('file:///C:/Development/Projects/test-voxel-engine/scenes/')).catch((e) => (console.error(id, e.message), null));
  if (!d || !d.terrain) { console.error('skip', id); continue; }
  const job = new ChunkJob({ spec: d.terrain, seed: d.seed, prefabs: d.prefabs ?? {} });
  const rows = [];
  for (let cz = -6; cz <= 6; cz += 3) for (let cx = -6; cx <= 6; cx += 3) {
    rows.push([cx, cz, ...job.extent(cx, cz), ...(job.under(cx, cz) ?? [null, null])]);
  }
  out[id] = rows;
}
console.log(JSON.stringify(out));
