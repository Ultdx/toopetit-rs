// The oracle's supports (`VoxelWorld.checkSupports`, `supported`, a footprint per resting object), the golden of the port's: a
// stone relief (the dunes' without their sand and pyramid), crate A placed on it, crate B on crate A; then boxes of terrain cells
// removed under crate A one by one (`setVoxel` on its columns, as an edit), each followed by the oracle's island pass (which calls
// checkSupports with the regions it removed): after each, the crates' modes and their footprints' counts.
// Writes its scene (`supports.json`) and the golden (`supports-golden.json`) to the port's `crates/tp-world/tests/data/supports/`.
//   node tools/oracle/dump_supports.mjs
import { writeFileSync, readFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const dir = 'C:/Development/Projects/toopetit-rs/crates/tp-world/tests/data/supports/';
mkdirSync(dir, { recursive: true });

const dunes = JSON.parse(readFileSync(oracle + 'scenes/dunes.json', 'utf8'));
const t = dunes.terrain;
const params = { ...t.generator.params, surface: 'stone' };
delete params.pyramid;
const scene = {
  format: 'voxel-scene/1',
  name: 'Supports golden',
  seed: dunes.seed,
  terrain: { id: 'terrain', name: 'Stone dunes', material: 'stone', generator: { type: 'terrain', params }, origin: t.origin, height: t.height, blocks: t.blocks, tree: t.tree, extent: t.extent },
  objects: [
    { id: 'crate-a', mode: 'STATIC', generator: { type: 'solid' }, material: 'wood', dims: [32, 24, 32], position: [2, 0, 3], placeOn: 'terrain' },
    { id: 'crate-b', mode: 'STATIC', generator: { type: 'solid' }, material: 'stone', dims: [16, 16, 16], position: [2.08, 0, 3.08], placeOn: 'crate-a' },
  ],
};
writeFileSync(dir + 'supports.json', JSON.stringify(scene, null, 1));
const d = await loadScene('supports', pathToFileURL(dir));
const w = buildWorld(d);
const a = w.object('crate-a'),
  b = w.object('crate-b');
w.stream([a.position], { all: true });
const T = w.terrain,
  O = T.origin;
// (terrain cells: voxels from the terrain's origin)
const cellOf = (p) => [Math.floor((p[0] - O[0]) * 100 + 1e-9), Math.floor((p[1] - O[1]) * 100 + 1e-9), Math.floor((p[2] - O[2]) * 100 + 1e-9)];
const [ax, ay, az] = cellOf(a.position);
// Boxes under crate A (its 32 x 32 cells), 20 cells deep from its floor: its four quarters one by one, then a strip left under its
// last corner, then that strip.
const boxes = [
  [ax, ay - 20, az, ax + 16, ay + 1, az + 16],
  [ax + 16, ay - 20, az, ax + 32, ay + 1, az + 16],
  [ax, ay - 20, az + 16, ax + 16, ay + 1, az + 32],
  [ax + 16, ay - 20, az + 16, ax + 31, ay + 1, az + 31],
  [ax + 16, ay - 20, az + 31, ax + 32, ay + 1, az + 32],
  [ax + 31, ay - 20, az + 16, ax + 32, ay + 1, az + 31],
];
const state = () => ({
  a: { mode: a.mode, count: a.footprint?.count ?? null, cells: a.footprint?.cells.length ?? null },
  b: { mode: b.mode, count: b.footprint?.count ?? null, cells: b.footprint?.cells.length ?? null },
});
const steps = [];
for (const [x0, y0, z0, x1, y1, z1] of boxes) {
  let removed = 0;
  for (let x = x0; x < x1; x++)
    for (let z = z0; z < z1; z++) {
      const cx = Math.floor(x / 64),
        cz = Math.floor(z / 64),
        col = T.loaded.get(cx + ':' + cz)?.object;
      if (!col) throw Error('column not loaded ' + cx + ':' + cz);
      for (let y = y0; y < y1; y++) {
        const ly = y - col.yBase;
        if (ly < 0 || ly >= col.dims[1]) continue;
        if (col.getVoxel(x - cx * 64, ly, z - cz * 64)) (col.setVoxel(x - cx * 64, ly, z - cz * 64, 0), removed++);
      }
    }
  w.splitDisconnected(Infinity);
  steps.push({ box: [x0, y0, z0, x1, y1, z1], removed, ...state() });
}
const out = { a: { position: a.position, dims: a.dims, cell: [ax, ay, az] }, b: { position: b.position, dims: b.dims }, terrainOrigin: O, steps };
writeFileSync(dir + 'supports-golden.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify(out.a), JSON.stringify(out.b));
for (const s of steps) console.log(JSON.stringify(s));
