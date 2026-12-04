// The oracle's split of a moving object that was cut (`VoxelWorld.splitDisconnected`, its branch for a body), as JSON for
// `crates/tp-world/tests/cut_body_oracle.rs`: a RIGID object alone in a world without physics, cells taken out of it by `setVoxel` (a box
// at a time: y, then z, then x), then one pass. Dumped: the pieces that leave it (each its cells' count and an FNV-1a 64 of them, sorted by
// z, y, x, as little-endian i32 x, y, z, matter; the pieces by count then hash), the object's count and bricks after. The pieces are read
// where they are handed on (`granular.scatter`, or `pendingFragments` for those moved by bricks), nothing of theirs is thrown.
// Boxes: [x0, y0, z0, x1, y1, z1, matter id], later ones over earlier ones.
//   node tools/oracle/dump_cut_body.mjs [out.json]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/cut-body.json', import.meta.url));
const { VoxelObject, VoxelWorld } = await imp('src/engine/world/voxel-world.js');
const { materialIndex } = await imp('src/engine/voxel/materials.js');

const fnv = (bytes) => {
  let h = 0xcbf29ce484222325n;
  for (const x of bytes) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const hashOf = (cells) => {
  cells.sort((a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0]);
  return fnv(new Uint8Array(Int32Array.from(cells.flat()).buffer));
};
const CASES = [
  { name: 'plank', dims: [120, 6, 20], base: [[0, 0, 0, 120, 6, 20, 'wood']], cuts: [[59, 0, 0, 60, 6, 20]] },
  // (two halves as large: the first found stays)
  { name: 'equal-halves', dims: [121, 6, 20], base: [[0, 0, 0, 121, 6, 20, 'wood']], cuts: [[60, 0, 0, 61, 6, 20]] },
  { name: 'three-pieces', dims: [120, 8, 8], base: [[0, 0, 0, 120, 8, 8, 'steel']], cuts: [[30, 0, 0, 32, 8, 8], [90, 0, 0, 91, 8, 8]] },
  { name: 'not-through', dims: [120, 8, 8], base: [[0, 0, 0, 120, 8, 8, 'steel']], cuts: [[60, 2, 0, 61, 8, 8]] },
  { name: 'ring-once', dims: [64, 64, 8], base: [[0, 0, 0, 64, 64, 8, 'wood'], [16, 16, 0, 48, 48, 8, 'air']], cuts: [[30, 0, 0, 32, 16, 8]] },
  { name: 'ring-twice', dims: [64, 64, 8], base: [[0, 0, 0, 64, 64, 8, 'wood'], [16, 16, 0, 48, 48, 8, 'air']], cuts: [[30, 0, 0, 32, 16, 8], [30, 48, 0, 32, 64, 8]] },
  { name: 'crumb', dims: [40, 10, 10], base: [[0, 0, 0, 40, 10, 10, 'steel']], cuts: [[37, 8, 8, 38, 10, 10], [38, 8, 7, 40, 10, 8], [38, 7, 8, 40, 8, 10]] },
  // (a hollow parcel and what it holds, loose inside: the wall cut where it rests against it)
  {
    name: 'parcel',
    dims: [60, 40, 40],
    base: [[0, 0, 0, 60, 40, 40, 'wood'], [2, 2, 2, 58, 38, 38, 'air'], [10, 2, 10, 20, 12, 20, 'steel']],
    cuts: [[0, 0, 0, 60, 2, 40]],
  },
  { name: 'two-matters', dims: [80, 16, 16], base: [[0, 0, 0, 80, 16, 16, 'wood'], [40, 0, 0, 80, 16, 16, 'steel']], cuts: [[44, 0, 0, 46, 16, 16]] },
  // (more than HEAVY_CELLS: searched part of brick by part of brick, its pieces moved by bricks)
  { name: 'heavy', dims: [96, 96, 64], base: [[0, 0, 0, 96, 96, 64, 'stone']], cuts: [[40, 0, 0, 41, 96, 64]] },
  { name: 'heavy-corner', dims: [96, 96, 64], base: [[0, 0, 0, 96, 96, 64, 'stone']], cuts: [[10, 86, 0, 11, 96, 10], [0, 85, 0, 11, 86, 10], [0, 86, 10, 10, 96, 11]] },
  // (soil in it: by cells)
  { name: 'heavy-soil', dims: [96, 96, 64], base: [[0, 0, 0, 96, 96, 64, 'stone'], [0, 0, 0, 96, 4, 64, 'soil']], cuts: [[40, 0, 0, 41, 96, 64]] },
];
const results = [];
for (const c of CASES) {
  const mats = c.base.map((b) => (b[6] === 'air' ? 0 : materialIndex(b[6]))),
    gen = (x, y, z) => {
      let m = 0;
      c.base.forEach((b, i) => x >= b[0] && y >= b[1] && z >= b[2] && x < b[3] && y < b[4] && z < b[5] && (m = mats[i]));
      return m;
    },
    o = new VoxelObject('body', 'body', c.dims, [0, 0, 0], gen, 'RIGID', mats[0]),
    w = new VoxelWorld([o]);
  o.materialize();
  const before = o.volume.count,
    parts = [];
  // (what leaves is read here, then goes nowhere)
  w.granular.scatter = (_, entries) => (parts.push(entries.map((e) => [...e])), []);
  w.flushFragments = () => {
    for (const t of w.pendingFragments.splice(0)) {
      if (!t.made) throw Error('a piece handed on by cells');
      const cells = [];
      t.made.volume.each((x, y, z, m) => void cells.push([x + t.at[0], y + t.at[1], z + t.at[2], m]));
      parts.push(cells);
    }
  };
  let cut = 0;
  for (const [x0, y0, z0, x1, y1, z1] of c.cuts) for (let y = y0; y < y1; y++) for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) cut += o.setVoxel(x, y, z, 0) ? 1 : 0;
  // (its search by parts may take several passes)
  for (let i = 0; i < 50 && (i === 0 || o.topologyDirty); i++) w.splitDisconnected();
  const rest = [];
  o.volume.each((x, y, z, m) => void rest.push([x, y, z, m]));
  const pieces = parts.map((p) => ({ count: p.length, hash: hashOf(p) })).sort((a, b) => b.count - a.count || (a.hash < b.hash ? -1 : 1));
  results.push({ ...c, before, cut, pieces, left: rest.length, leftHash: hashOf(rest) });
  console.log(c.name, 'of', before, 'cut', cut, 'left', rest.length, 'pieces', pieces.map((p) => p.count).join(' '));
}
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify({ cases: results }));
console.log('wrote', out);
