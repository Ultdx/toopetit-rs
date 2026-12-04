// The matter a blast strikes in a regional object (`VoxelWorld.matterNear`, session 87): the nearest along the axes of the point, with
// `broken` the nearest that breaks into blocks (its `fracture`: a window's glass passed over), none there the nearest on a lattice of 13³
// within the sphere (its design's cells, `RegionalVolume.peek`). `big-city`'s building 10: points on its faces and inside it (a
// Park-Miller generator's picks), at reaches 0.5, 1.5 and 3 m, with and without `broken`. The golden of `regional_matter_oracle.rs`.
//   node tools/oracle/dump_regional_matter.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { materials } = await imp('src/engine/voxel/materials.js');
const dir = new URL('../../crates/tp-world/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const d = await loadScene('big-city', pathToFileURL(oracle + 'scenes/'));
d.objects = d.objects.filter((o) => o.id === 'building-10');
const w = buildWorld(d),
  o = w.object('building-10');
o.materialize();
let seed = 4242;
const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const points = [[7.76, 5.68, 0.08]];
for (let i = 0; i < 60; i++) {
  const p = [rand() * o.dims[0] * 0.01, rand() * o.dims[1] * 0.01, rand() * o.dims[2] * 0.01];
  // (one in two on its street front or its back)
  if (i & 1) p[2] = i & 2 ? 0.05 : o.dims[2] * 0.01 - 0.05;
  points.push(p);
}
const cases = [];
for (const p of points) for (const reach of [0.5, 1.5, 3]) cases.push([p, reach, w.matterNear(o, p, reach), w.matterNear(o, p, reach, true)]);
const breaks = materials.map((m, i) => (m?.fracture ? i : -1)).filter((i) => i >= 0);
writeFileSync(new URL('matter-golden.json', dir), JSON.stringify({ dims: [...o.dims], breaks, cases }));
console.error(cases.length, 'cases,', cases.filter((c) => c[2] !== c[3]).length, 'where the nearest does not break,', cases.filter((c) => !c[3]).length, 'none that breaks');
console.error('written', fileURLToPath(new URL('matter-golden.json', dir)));
