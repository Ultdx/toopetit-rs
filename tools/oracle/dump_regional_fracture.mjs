// A blast's fracture in a regional object (session 87: `FractureJob` on a `RegionalVolume`, reading its bricks in place, generated as it
// reads them, those beyond its seeds' reach not generated: `tests/fracture-away.test.mjs`'s reference). `big-city`'s building 10: the
// port's plan for a 1.5 m rocket at its street front (`tp-bench city-blast`, local [776, 568, 8]), and the oracle test's case (a hole of
// cells set to air and a brick of concrete within its reach). Each: the seeds, the pieces (their order, counts, mass, bricks' signatures),
// the cells, the writes (key, cells gone and left, what stays), their mass, the island seeds (as given and distinct, FNV of the z, y,
// x-sorted list), and the bricks the volume knows after (what the job generated). The golden of `regional_fracture_oracle.rs`.
//   node tools/oracle/dump_regional_fracture.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { buildWorld, loadScene, objectGenerator, validateScene } = await imp('src/engine/world/scene.js');
const F = await imp('src/engine/physics/fracture.js');
const { RegionalVolume } = await imp('src/engine/voxel/volume.js');
const { materials } = await imp('src/engine/voxel/materials.js');
const dir = new URL('../../crates/tp-world/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const sig = (cells) => {
  if (typeof cells === 'number') return 'u' + cells;
  const m = cells[0];
  if (m && cells.every((c) => c === m)) return 'u' + m;
  return fnv(cells);
};
const keyed = (list) => list.sort((a, b) => a[0] - b[0]);
const d = validateScene(await loadScene('big-city', pathToFileURL(oracle + 'scenes/')));
const spec = d.objects.find((o) => o.id === 'building-10');
const { generator: g, dims } = objectGenerator(d, spec);
const DENSITY = new Float64Array(256);
materials.forEach((m, i) => (DENSITY[i] = m?.density ?? 0));
const concrete = materials.findIndex((m) => m?.id === 'concrete');
// (the port's explode for r = 1.5 m: reach 1.35 r, fine 0.75 r, spacing 0.45 r within 16..40, 24 pieces, rough 0.25, core 0.55 r, a second
// level of 4 within 0.9 r)
const r = 150;
// (the plan the oracle's own world queues for that blast, at its first step: the building alone, as the port's test)
const worldPlan = () => {
  const alone = structuredClone(d);
  alone.objects = alone.objects.filter((o) => o.id === 'building-10');
  const w = buildWorld(alone),
    o = w.objects.find((x) => x.id === 'building-10');
  o.materialize();
  w.applyCommand({ type: 'explode', object: 'building-10', point: o.toWorld([7.76, 5.68, 0.08]), radius: 1.5, force: 115 });
  const { density, mask, ...plan } = w.fractures[0].job.plan;
  return plan;
};
const CASES = [
  { name: 'rocket', plan: { point: [776, 568, 8], reach: r * 1.35, fine: r * 0.75, spacing: Math.min(40, Math.max(16, r * 0.45)), most: 24, seed: 7, rough: 0.25, core: r * 0.55, split: 4, splitReach: r * 0.9 } },
  { name: 'edited', edits: true, plan: { point: [776, 568, 8], reach: 270, fine: 270, spacing: 20, most: 16, seed: 12345, rough: 0.3, core: 75 } },
  { name: 'world', plan: worldPlan() },
];
const out = { dims, density: [...DENSITY], concrete, cases: [] };
for (const c of CASES) {
  const v = new RegionalVolume(dims, g, null);
  if (c.edits) {
    for (let x = 760; x < 790; x++) for (let y = 560; y < 575; y++) v.set(x, y, 4, 0);
    v.replaceBrick((800 >> 4) | ((560 >> 4) << 10) | (0 << 20), concrete);
  }
  const t = performance.now(),
    job = new F.FractureJob(v, { ...c.plan, density: DENSITY });
  while (!job.done) job.step(1e9);
  const ms = performance.now() - t;
  if (job.failed) throw Error(c.name + ': failed');
  const pieces = [...job.pieces].map(([key, p]) => ({ key, count: p.count, mass: p.mass, bricks: keyed([...p.bricks.map(([k, cells]) => [k, sig(cells)]), ...p.uniform.map(([k, m]) => [k, 'u' + m])]) }));
  const writes = keyed(job.writes.map((w) => [w[0], w[3], w[5], w[5] ? sig(w[1]) : null]));
  const trip = [];
  for (let i = 0; i < job.islandSeeds.length; i += 3) trip.push([job.islandSeeds[i], job.islandSeeds[i + 1], job.islandSeeds[i + 2]]);
  trip.sort((a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0]);
  const uniq = trip.filter((t, i) => i === 0 || t[0] !== trip[i - 1][0] || t[1] !== trip[i - 1][1] || t[2] !== trip[i - 1][2]);
  out.cases.push({
    ...c,
    seeds: [...job.seeds],
    pieceOrder: [...job.pieces.keys()],
    pieces: pieces.sort((a, b) => a.key - b.key),
    cells: job.cells,
    writes,
    mass: job.writes.reduce((t, w) => t + w[4], 0),
    islands: { count: trip.length, faceAt: job.faceAt / 3, hash: fnv(new Uint8Array(new Int32Array(trip.flat()).buffer)), unique: uniq.length, uniqueHash: fnv(new Uint8Array(new Int32Array(uniq.flat()).buffer)) },
    known: v.known.size,
  });
  console.error(c.name, job.seeds.length / 3, 'seeds', pieces.length, 'pieces', job.cells, 'cells', writes.length, 'writes', trip.length, 'island seeds', v.known.size, 'known', ms.toFixed(0), 'ms');
}
writeFileSync(new URL('fracture-golden.json', dir), JSON.stringify(out));
console.error('written', fileURLToPath(new URL('fracture-golden.json', dir)));
