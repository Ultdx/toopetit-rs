// The oracle's fire (`physics/fire.ts`) stepped alone in a small world, the golden of the port's: a wooden table, two wooden crates
// side by side (the fire goes from one object to the next), a cloth block, a stone floor, a wind (and a second case with rain), its gusts
// left out: the engine has its own. Each case:
// the ignite command's count, then every 20 steps the bricks on fire in their order (object, key, lit, burnt), the stats, the steam
// left; at the end each object's bricks (FNV-1a 64 of their 4 096 cells, keys in order).
// Writes its scenes (`fire-<case>.json`) and the golden (`fire.json`) to the port's `crates/tp-world/tests/data/fire/`.
//   node tools/oracle/dump_fire.mjs [folder]
import { writeFileSync, readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const dir = (process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/fire', import.meta.url))).replaceAll('\\', '/') + '/';
mkdirSync(dir, { recursive: true });
const furniture = JSON.parse(readFileSync(oracle + 'scenes/prefabs/furniture.json', 'utf8')).prefabs;

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const solid = (id, material, dims, position) => ({ id, mode: 'STATIC', generator: { type: 'solid' }, material, dims, position });
export const SCENE = (weather) => ({
  format: 'voxel-scene/1',
  name: 'Fire golden',
  seed: 7,
  prefabs: { table: furniture.table },
  environment: { weather },
  objects: [
    solid('floor', 'stone', [400, 10, 400], [-2, -0.1, -2]),
    { id: 'table', mode: 'STATIC', prefab: 'table', material: 'wood', position: [-0.6, 0, -0.4] },
    solid('crate-a', 'wood', [48, 40, 48], [0.4, 0, 0]),
    solid('crate-b', 'wood', [48, 40, 48], [0.88, 0, 0]),
    solid('cloth', 'cloth', [32, 16, 32], [0.4, 0.4, 0]),
  ],
});
const CASES = [
  { name: 'wind', weather: { wind: 4, windDir: 0.6, gust: 0 }, point: [0.5, 0.2, 0.2], radius: 0.25, steps: 1800 },
  { name: 'rain', weather: { wind: 2, windDir: 2.4, gust: 0, rain: 0.6, clouds: 0.8 }, point: [-0.3, 0.7, -0.1], radius: 0.4, steps: 1200 },
];
const out = { cases: [] };
for (const c of CASES) {
  const desc = SCENE(c.weather);
  writeFileSync(dir + 'fire-' + c.name + '.json', JSON.stringify(desc, null, 1));
  const d = await loadScene('fire-' + c.name, pathToFileURL(dir));
  const w = buildWorld(d);
  const ids = w.objects.map((o) => o.id);
  const lit = w.applyCommand({ type: 'ignite/v1', point: c.point, radius: c.radius });
  const frames = [];
  for (let s = 1; s <= c.steps; s++) {
    w.tick++;
    w.stepFire();
    if (s % 20) continue;
    const f = w.fire;
    frames.push({
      step: w.tick,
      size: f.size,
      stats: { ...f.stats },
      steam: f.steam.length / 3,
      burning: [...f.bricks.values()].map((b) => [ids.indexOf(b.o.id), b.key, b.lit, b.burnt]),
    });
  }
  const objects = w.objects.map((o) => {
    const v = o.materialize(), keys = [];
    for (let k of v.bricks.keys()) keys.push(k);
    for (let k of v.uniform?.keys?.() ?? []) keys.push(k);
    keys.sort((a, b) => a - b);
    return { id: o.id, bricks: keys.map((k) => [k, fnv(v.cellsToRead(k))]) };
  });
  out.cases.push({ name: c.name, point: c.point, radius: c.radius, lit, frames, objects });
  console.log(c.name, 'lit', lit, 'end size', w.fire.size, JSON.stringify(w.fire.stats));
}
writeFileSync(dir + 'fire.json', JSON.stringify(out));
