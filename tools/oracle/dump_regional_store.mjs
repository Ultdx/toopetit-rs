// The oracle's persistence of regional objects by 64³ block (`storage.ts:saveRegional`, `loadRegional`, `MemoryStore`): records
// `obj:<id>:<block>` → Map(brick key → runs) for the blocks edited since the last save, then read back into a fresh volume. Two volumes:
// a player's construction (`emptyGenerator`, 2048 × 1024 × 2048) built by a recipe (cells set, boxes removed, a far brick), saved, edited
// again in one block and saved (only that block written again), given back whole (`evict`) and saved (nothing written), and a block
// emptied of all it held; and `big-city`'s building 10 (`RegionalVolume` of its document) cut and painted in a wall. For each save:
// the records put (their keys in order, each record's bricks sorted by key with the FNV-1a 64 of their runs) and the blocks still dirty;
// for each read back: the records loaded and cells probed (as `get` reads them: a stored brick read from its runs, the rest generated).
// The golden of `regional_store_oracle.rs`.
//   node tools/oracle/dump_regional_store.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, objectGenerator, validateScene } = await imp('src/engine/world/scene.js');
const { RegionalVolume } = await imp('src/engine/voxel/volume.js');
const { emptyGenerator } = await imp('src/engine/world/voxel-world.js');
const { MemoryStore, saveRegional, loadRegional } = await imp('src/engine/storage/storage.js');
const dir = new URL('../../crates/tp-world/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const fnv = (nums) => {
  let h = 0xcbf29ce484222325n;
  for (const x of nums) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const SCENE = 'scene';
// (a store whose puts are logged, in order)
class LoggedStore extends MemoryStore {
  log = [];
  async putChunk(scene, key, record) {
    this.log.push([key, record ? [...record.entries()].sort((a, b) => a[0] - b[0]).map(([k, r]) => [k, fnv(r), r.length]) : null]);
    return super.putChunk(scene, key, record);
  }
}
// The recipe's writes on volume `v`: cells set (voxel boxes, hi exclusive), then boxes set to air, in z, y, x order.
function write(v, r) {
  for (const [x0, y0, z0, x1, y1, z1, m] of r.cells ?? []) for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v.set(x, y, z, m);
  for (const [x0, y0, z0, x1, y1, z1] of r.removes ?? []) for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v.set(x, y, z, 0);
}
const save = async (store, id, v) => {
  store.log = [];
  saveRegional(store, SCENE, { objects: [{ id, volume: v }] });
  await new Promise((r) => setTimeout(r, 0));
  return { puts: store.log, dirty: v.dirtyBlocks.size, keys: (await store.chunkKeys(SCENE)).sort() };
};
const load = async (store, id, v) => {
  const n = await loadRegional(store, SCENE, { object: (i) => (i === id ? { regional: true, materialize: () => v } : undefined) });
  return { loaded: n, edited: v.edited.size, stored: v.stored.size, known: v.known.size };
};
const probe = (v, points) => points.map(([x, y, z]) => [x, y, z, v.get(x, y, z)]);
const out = { scene: SCENE, cases: [] };

// A construction.
{
  const id = 'house', dims = [2048, 1024, 2048];
  const steps = [
    { cells: [[100, 0, 190, 340, 160, 200, 7], [600, 0, 600, 640, 40, 700, 3]], removes: [[150, 30, 190, 210, 130, 200]] },
    { cells: [[120, 10, 195, 121, 11, 196, 5]] },
    // (a block emptied of all it held: the far brick's)
    { cells: [[2000, 1000, 2000, 2016, 1016, 2016, 2]] },
    { removes: [[2000, 1000, 2000, 2016, 1016, 2016]] },
  ];
  const store = new LoggedStore(),
    v = new RegionalVolume(dims, emptyGenerator, null),
    saves = [];
  for (const [i, s] of steps.entries()) {
    write(v, s);
    saves.push(await save(store, id, v));
    if (i === 1) {
      v.evict(() => false);
      saves.push({ evicted: true, ...(await save(store, id, v)) });
    }
  }
  const back = new RegionalVolume(dims, emptyGenerator, null),
    loaded = await load(store, id, back);
  const points = [];
  for (let i = 0; i < 80; i++) points.push([90 + ((i * 37) % 280), (i * 13) % 170, 185 + (i % 20)]);
  points.push([120, 10, 195], [620, 20, 650], [2005, 1005, 2005], [5, 5, 5]);
  out.cases.push({ name: 'structure', kind: 'structure', id, dims, steps, saves, loaded, probes: probe(back, points) });
  console.error('structure', saves.map((s) => s.puts.length).join(','), 'puts', JSON.stringify(loaded));
}
// Building 10 of the big city: a wall cut and painted.
{
  const d = validateScene(await loadScene('big-city', pathToFileURL(oracle + 'scenes/')));
  const spec = d.objects.find((o) => o.id === 'building-10');
  const { generator: g, dims } = objectGenerator(d, spec);
  const id = 'building-10',
    store = new LoggedStore(),
    v = new RegionalVolume(dims, g, null);
  // (the wall found by the island dump: matter at x 96.., y 300, z 120)
  const steps = [{ removes: [[100, 290, 110, 130, 320, 140]], cells: [[96, 280, 100, 100, 330, 150, 4]] }];
  const saves = [];
  for (const s of steps) {
    // (the cells first, then the removes, as `write` does)
    write(v, s);
    saves.push(await save(store, id, v));
  }
  const back = new RegionalVolume(dims, g, null),
    loaded = await load(store, id, back);
  const points = [];
  for (let i = 0; i < 80; i++) points.push([90 + ((i * 7) % 50), 275 + ((i * 11) % 60), 95 + ((i * 3) % 60)]);
  out.cases.push({ name: 'building-10', kind: 'regional', scene: 'big-city', id, dims, steps, saves, loaded, probes: probe(back, points) });
  console.error('building-10', saves.map((s) => s.puts.length).join(','), 'puts', JSON.stringify(loaded));
}
writeFileSync(new URL('store-golden.json', dir), JSON.stringify(out));
console.error('written', fileURLToPath(new URL('store-golden.json', dir)));
