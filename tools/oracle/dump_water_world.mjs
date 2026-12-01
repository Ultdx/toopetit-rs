// The oracle's water in a world (`voxel-world.ts`: `layerSource`, `groundOf`, `stepWater`, `waterLevelAt`; `water-thread.ts:setup`):
// scenes/test-lakes.json (its scattering left out, as `tests/water-bench.mjs`'s `lacs`), no column loaded, its water stepped alone a
// minute: its three lakes as basins (seeds, levels, volumes, passes, spills, where they overflow, their columns), the ground of the
// water's columns around each lake's seed, the water's level at points in and around the lakes and at sea, at checkpoints; as JSON
// for `crates/tp-world/tests/water_world_oracle.rs`.
//   node tools/oracle/dump_water_world.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/water-world.json', import.meta.url));
const { loadScene, buildWorld } = await import(pathToFileURL(oracle + 'src/engine/world/scene.js').href);

const d = await loadScene('test-lakes');
d.terrain.scatter = [];
const w = buildWorld(d);
const O = w.terrain.origin;
w.stepWater();
const s = w.shallow, cell = s.cell;
// (the ground of the columns around each lake's seed, 24 x 24: the water's ground, cells from the terrain's origin)
const grounds = s.basins.map((b) => {
  const [x0, z0] = [b.seed[0] - 12, b.seed[1] - 12], g = [], soak = [];
  for (let z = z0; z < z0 + 24; z++) for (let x = x0; x < x0 + 24; x++) g.push(s.groundAt(x, z)), soak.push(Math.fround(s.soakAt(x, z)));
  return { x0, z0, side: 24, g, soak };
});
// (points: each lake's seed and around it, between the lakes, the land, the sea)
const points = [];
for (const l of d.water.lakes) for (const [dx, dz] of [[0, 0], [1.5, 0], [-2, 1], [0, 3.2], [4, -4]]) points.push([l.point[0] + dx, l.point[1] + dz]);
points.push([0.8, -20], [0.5, 2], [12, -28], [40, 144], [30, 100]);
const basins = () =>
  s.basins.map((b) => {
    let columns = 0;
    for (const m of b.region.values()) for (const v of m) for (let k = 0; k < 32; k++) if (v & (1 << k)) columns++;
    return { id: b.id, seed: b.seed, level: b.level, volume: b.volume, spill: b.spill === Infinity ? null : b.spill, pass: b.pass, out: b.out ? (b.out.to === 'basin' ? b.out.basin.id : b.out.to) : null, hollow: b.hollow, columns, heights: b.counts.size };
  });
const checkpoints = [];
const marks = [1, 60, 600, 3600];
for (let tick = 1; tick <= marks[marks.length - 1]; tick++) {
  w.tick++;
  w.stepWater();
  if (!marks.includes(tick)) continue;
  // (the levels read as the game reads them, its water in a worker: a basin's column at its basin's level now. In this thread
  // `waterLevelAt` makes the tile of a basin's column it reads (`ground`), whose depth then stays as it was, the tile asleep: those
  // tiles taken out again)
  const before = new Set(s.tiles.keys());
  const levels = points.map(([x, z]) => w.waterLevelAt(x, z));
  for (const k of [...s.tiles.keys()]) if (!before.has(k)) s.tiles.delete(k);
  checkpoints.push({ tick, basins: basins(), stats: { sea: s.stats.sea, poured: s.stats.poured, away: s.stats.away, amount: s.stats.amount }, tiles: s.tiles.size, levels });
}
// (the same patches with the oracle's columns loaded around each lake: what its ground and infiltration read from a loaded column, per
// cell with whether its column is loaded)
const w2 = buildWorld(d);
w2.stream(d.water.lakes.map((l) => [l.point[0], l.level, l.point[1]]), { all: true });
w2.stepWater();
const s2 = w2.shallow;
const loadedGrounds = grounds.map(({ x0, z0, side }) => {
  const g = [], soak = [], loaded = [];
  for (let z = z0; z < z0 + side; z++)
    for (let x = x0; x < x0 + side; x++) {
      const [cx, cz] = w2.terrain.job.chunkOf(O[0] + (x + 0.5) * cell, O[2] + (z + 0.5) * cell);
      g.push(s2.groundAt(x, z)), soak.push(Math.fround(s2.soakAt(x, z))), loaded.push(w2.terrain.loaded.has(cx + ':' + cz) ? 1 : 0);
    }
  return { x0, z0, side, g, soak, loaded };
});
writeFileSync(out, JSON.stringify({ scene: 'test-lakes', origin: O, cell, sea: s.sea, grounds, loadedGrounds, points, marks, checkpoints }));
console.log('loaded around the lakes:', w2.terrain.loaded.size, 'columns');
for (const c of checkpoints) console.log(c.tick, c.basins.map((b) => `#${b.id} ${(O[1] + b.level * cell).toFixed(3)}/${b.spill === null ? '-' : (O[1] + b.spill * cell).toFixed(3)} ${b.columns}c > ${b.out}`).join(' | '), '| sea', (c.stats.sea * cell ** 3).toFixed(2), 'm3', c.tiles, 'tiles');
