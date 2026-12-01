// The oracle's game setup (`setup.ts`: `defineMaterial`, `defineLook`, `definePaint` run before the scene) and the palette it gives:
// a game's matters (one from a base, one whole), a look, paints of its matter and of a built-in one, then a scene loaded on that palette
// (`test-models`: its models' colours become entries). Each entry from the first the setup defined: its id, matter, look, and the
// matter's density and color; each look from the setup's: its id and color. In its own process: the palette is the process's. The
// golden of the port's `setup_oracle.rs`.
//   node tools/oracle/dump_setup.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene } = await imp('src/engine/world/scene.js');
const m = await imp('src/engine/voxel/materials.js');
const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const out = path.resolve(here, '../..') + '/crates/tp-world/tests/data/setup/';
mkdirSync(out, { recursive: true });

// (the setup, as data: the port's `Setup` reads the same list)
const items = [
  { material: { id: 'game-mud', base: 'soil', color: [0.31, 0.22, 0.12], density: 1700 } },
  { material: { id: 'game-crystal', color: [0.6, 0.8, 0.95], density: 2600, strength: 40, hardness: 6 } },
  { look: { id: 'game-blue', color: [0.1, 0.2, 0.9] } },
  { paint: { matter: 'game-mud', look: { color: [0.5, 0.1, 0.1] }, id: 'game-mud-red' } },
  { paint: { matter: 'steel', look: 'game-blue', id: 'game-steel-blue' } },
];
const first = m.materials.length,
  firstLook = m.looks.length;
const made = [];
for (const it of items) {
  if (it.material) made.push(m.defineMaterial(it.material));
  else if (it.look) made.push(m.defineLook(it.look));
  else made.push(m.definePaint(it.paint.matter, it.paint.look, it.paint.id));
}
await loadScene('test-models', pathToFileURL(oracle + 'scenes/'));
const entries = m.materials.slice(first).map((e, k) => ({
  index: first + k,
  id: e.id,
  matter: e.matter ?? first + k,
  look: e.look ?? null,
  density: m.materials[e.matter ?? first + k].density,
  color: m.materials[e.matter ?? first + k].color,
}));
const looks = m.looks.slice(firstLook).map((l, k) => ({ index: firstLook + k, id: l.id ?? null, color: l.color }));
writeFileSync(out + 'setup.json', JSON.stringify({ items, made, first, firstLook, entries, looks }, null, 1) + '\n');
console.log('made', made, 'entries', entries.length, 'first', first, 'looks', looks.length);
