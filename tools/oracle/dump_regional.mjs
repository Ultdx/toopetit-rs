// The oracle's regional objects sampled as its generation workers sample them (`chunk-worker.ts`, type 'regional'): a node of level
// k ≥ 1 of the render tree by `sampleNode` (thin cells with `ObjectTrees.thinReach`, 0.5), a level-0 brick by `regionalBrick`. For a few
// objects of `test-castle` (its three keeps: masonry, 2 644 stones, a tiling) and of `big-city` (blocky documents at scales 1 to 8, with
// and without masonry): from the root down, at each level some of the children of the mixed nodes sampled above (an LCG's picks), each
// node's kind, `mixed`, cells set and FNV-1a 64 of its cells. The golden of the port's (`regional_oracle.rs`). Each scene in a process of
// its own: the oracle's palette entries are a registry of the process, a scene loaded after another has its matters at other indices.
//   node tools/oracle/dump_regional.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, objectGenerator, validateScene } = await imp('src/engine/world/scene.js');
const { sampleNode } = await imp('src/engine/rendering/object-trees.js');
const { regionalBrick, brickKey } = await imp('src/engine/voxel/volume.js');
const dir = new URL('../../crates/tp-scene/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const solid = (cells) => {
  let n = 0;
  for (const x of cells) n += x ? 1 : 0;
  return n;
};
const REACH = 0.5;
const PER_LEVEL = 36;
const BRICKS = 64;
const pick = {
  'test-castle': ['keep-masonry', 'keep-stones', 'keep-cobble'],
  'big-city': ['ground-1-1', 'building-10', 'building-9', 'house-38', 'tower-30', 'crane-22'],
};
const only = process.argv[2];
if (!only) {
  const out = { reach: REACH, scenes: [] };
  for (const id of Object.keys(pick))
    out.scenes.push(JSON.parse(execFileSync(process.execPath, [fileURLToPath(import.meta.url), id], { maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'inherit'] }).toString()));
  writeFileSync(new URL('regional-golden.json', dir), JSON.stringify(out));
  console.error('written', fileURLToPath(new URL('regional-golden.json', dir)));
  process.exit(0);
}
for (const [id, ids] of Object.entries(pick)) {
  if (id !== only) continue;
  const d = validateScene(await loadScene(id, pathToFileURL(oracle + 'scenes/')));
  const objects = [];
  for (const oid of ids) {
    const spec = d.objects.find((o) => o.id === oid);
    const { generator: g, dims } = objectGenerator(d, spec);
    const R = Math.max(0, Math.ceil(Math.log2(Math.max(...dims) / 16)));
    // (a Park-Miller generator: the same picks at each run)
    let seed = 12345;
    const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const nodes = [];
    let level = [0],
      ms = 0;
    for (let k = R; k >= 1; k--) {
      const mixed = [];
      for (const key of level) {
        const t = performance.now(),
          r = sampleNode(g, dims, k, key, REACH);
        ms += performance.now() - t;
        nodes.push([k, key, r.kind, r.mixed ? 1 : 0, r.cells ? solid(r.cells) : 0, r.cells ? fnv(r.cells) : '']);
        if (r.mixed) mixed.push(key);
      }
      // (the children of the mixed ones, some of them)
      const kids = [];
      for (const key of mixed) {
        const x = key & 1023,
          y = (key >> 10) & 1023,
          z = key >>> 20;
        for (let o = 0; o < 8; o++) kids.push(brickKey(2 * x + (o & 1), 2 * y + ((o >> 1) & 1), 2 * z + (o >> 2)));
      }
      const most = k === 1 ? BRICKS : PER_LEVEL;
      while (kids.length > most) kids.splice(Math.floor(rand() * kids.length), 1);
      level = kids;
    }
    // Level 0: the bricks, as RegionalVolume.ensure makes them (no deltas).
    for (const key of level) {
      const t = performance.now(),
        r = regionalBrick(g, dims, key);
      ms += performance.now() - t;
      nodes.push([0, key, r.kind, 0, r.cells ? solid(r.cells) : 0, r.cells ? fnv(r.cells) : '']);
    }
    console.error(id, oid, dims.join('x'), 'R', R, nodes.length, 'nodes', ms.toFixed(0), 'ms');
    objects.push({ id: oid, dims, R, nodes });
  }
  console.log(JSON.stringify({ id, objects }));
}
