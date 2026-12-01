// The oracle's caves of scenes/test-sea.json flooded as their columns arrive (`tests/water-bench.mjs`'s `grotte`, its first part;
// the water's ground and air read from the terrain, not from maps: `waterMap = false`): its columns streamed around [2, 0, 0], its
// water stepped 241 times; the columns loaded, the pockets (cells, flooded, by the sea, mouths in order, openings), the full body's
// first cells, the water's level in a few of its cells, as JSON for `crates/tp-world/tests/water_caves.rs`.
//   node tools/oracle/dump_sea_caves.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/sea-caves.json', import.meta.url));
const { loadScene, buildWorld } = await import(pathToFileURL(oracle + 'src/engine/world/scene.js').href);

const d = await loadScene('test-sea');
d.terrain.scatter = [];
const w = buildWorld(d);
w.waterMap = false;
w.stream([[2, 0, 0]], { all: true });
const columns = [...w.terrain.loaded.keys()].map((k) => k.split(':').map(Number));
for (let k = 0; k < 241; k++) w.stepWater();
const s = w.shallow, P = s.pockets, O = w.terrain.origin, c = s.cell;
const cellOf = (k) => { const r = Math.floor(k / 8192); return [Math.floor(r / 1048576) - 524288, (k % 8192) - 4096, (r % 1048576) - 524288]; };
const pockets = P.list.map((p) => ({ id: p.id, cells: p.cells.size, flooded: p.flooded, bySea: p.bySea, openings: p.openings, mouths: [...p.mouths.values()], first: cellOf(p.cells.values().next().value), volume: p.volume }));
// (the water's level at a few of the full body's cells: a body there floats at the cell's top)
const levels = P.full ? [...P.full.cells].filter((_, i) => i % 97 === 0).slice(0, 12).map((k) => {
  const [x, y, z] = cellOf(k), p = [O[0] + (x + 0.5) * c, O[1] + (y + 0.5) * c, O[2] + (z + 0.5) * c];
  return [...p, w.waterLevelAt(p[0], p[2], p[1])];
}) : [];
writeFileSync(out, JSON.stringify({ scene: 'test-sea', focus: [2, 0, 0], columns, cell: c, origin: O, pockets, full: P.full?.id ?? null, levels }));
console.log(columns.length, 'columns', JSON.stringify(pockets.map((p) => [p.id, p.cells, p.flooded, p.bySea, p.mouths.length, p.openings])), levels.length, 'levels');
