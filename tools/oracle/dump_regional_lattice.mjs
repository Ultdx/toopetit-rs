// A regional building's lattice from its design (session 87, 33.10 h): `structure.ts:designBricks` over every 64³ block of three
// buildings of `big-city` (scales 1, 2 and 8: its bricks as the lattice reads them, `[key, count × 256 + first matter]`, never generated),
// and building 10's calibration on its intact design as `VoxelWorld.latticeOf` makes it (`latticeCal`: a lattice read by those keys in
// their order, `seats`, solved whole, `needs`, `frees`), with the world's rules (`rulesOfStructure`: the scene's structure settings, the
// oracle's defaults 0.12 and 1.5). Each: counts, FNV-1a 64 of the arrays (the floats by their bytes), a few entries. The golden of
// `regional_lattice_oracle.rs`.
//   node tools/oracle/dump_regional_lattice.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, objectGenerator, validateScene } = await imp('src/engine/world/scene.js');
const { designBricks, StructureNet } = await imp('src/engine/physics/structure.js');
const { materials } = await imp('src/engine/voxel/materials.js');
const dir = new URL('../../crates/tp-world/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const fnv = (nums) => {
  let h = 0xcbf29ce484222325n;
  for (const x of nums) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const d = validateScene(await loadScene('big-city', pathToFileURL(oracle + 'scenes/')));
// (VoxelWorld.rulesOfStructure with the scene's settings: big-city has none, the defaults)
const structure = { strength: 0.12, margin: 1.5, ...(d.world?.structure ?? {}) };
const strength = new Float64Array(256).fill(Infinity),
  span = new Float64Array(256).fill(Infinity),
  density = new Float64Array(256);
materials.forEach((m, i) => {
  density[i] = m?.density ?? 0;
  if (m?.fracture) (strength[i] = m.strength * structure.strength), (span[i] = Math.floor(m.fracture.span / 32));
});
const rules = { strength, span, density, noTip: false, rests: true, budget: 0, margin: structure.margin };
const out = {
  rules: {
    noTip: false,
    rests: true,
    margin: structure.margin,
    strength: [...strength].map((v, i) => [i, v]).filter(([, v]) => v !== Infinity),
    span: [...span].map((v, i) => [i, v]).filter(([, v]) => v !== Infinity),
    density: [...density],
  },
  objects: [],
};
for (const id of ['house-38', 'building-10', 'tower-30']) {
  const spec = d.objects.find((o) => o.id === id);
  const { generator: g, dims } = objectGenerator(d, spec);
  const chunks = [];
  for (let z = 0; z < Math.ceil(dims[2] / 64); z++) for (let y = 0; y < Math.ceil(dims[1] / 64); y++) for (let x = 0; x < Math.ceil(dims[0] / 64); x++) chunks.push(x | (y << 10) | (z << 20));
  let t = performance.now();
  const design = designBricks(g, dims, Int32Array.from(chunks));
  const ms = performance.now() - t;
  const entry = { id, dims, chunks: chunks.length, bricks: design.length / 2, design: fnv(design), first: [...design.slice(0, 12)], ms };
  if (id === 'building-10') {
    const map = new Map();
    for (let i = 0; i < design.length; i += 2) map.set(design[i], design[i + 1]);
    t = performance.now();
    const net = new StructureNet(dims),
      keys = Int32Array.from(map.keys());
    net.readKeys(keys, 0, keys.length, (k) => map.get(k) ?? 0, rules.density, spec.densityScale ?? 1);
    const seat = (net.seat = net.seats());
    const run = net.steps(rules);
    let r = run.next();
    while (!r.done) r = run.next();
    const gives = r.value,
      need = net.needs(gives),
      free = net.frees(gives);
    entry.calibration = {
      n: [...net.n],
      fill: fnv(bytes(net.fill)),
      seat: fnv(seat),
      seats: seat.reduce((a, b) => a + (b ? 1 : 0), 0),
      gives: gives.length,
      givesHash: fnv(gives),
      need: fnv(bytes(need)),
      free: fnv(free),
      frees: free.reduce((a, b) => a + (b ? 1 : 0), 0),
      ms: performance.now() - t,
    };
  }
  out.objects.push(entry);
  console.error(id, dims.join('x'), entry.bricks, 'bricks', ms.toFixed(0), 'ms', entry.calibration ? JSON.stringify(entry.calibration) : '');
}
for (const o of out.objects) {
  delete o.ms;
  if (o.calibration) delete o.calibration.ms;
}
writeFileSync(new URL('lattice-golden.json', dir), JSON.stringify(out));
console.error('written', fileURLToPath(new URL('lattice-golden.json', dir)));
