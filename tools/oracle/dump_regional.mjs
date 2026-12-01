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
const { regionalBrick, brickKey, RegionalVolume, encodeBrick } = await imp('src/engine/voxel/volume.js');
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
// (the objects whose RegionalVolume is put through a few operations too)
const OPS = ['keep-stones', 'building-10'];
const pick = {
  'test-castle': ['keep-masonry', 'keep-stones', 'keep-cobble'],
  'big-city': ['ground-1-1', 'building-10', 'building-9', 'house-38', 'tower-30', 'crane-22'],
};
// A RegionalVolume put through ensure, set, replaceBrick, evict, get after an eviction, peek and mayHold, on bricks `keys` (level 0),
// its state after each: its count, its maps' sizes, what is edited, stored and dirty, its revision, the cells read.
function operations(g, dims, keys) {
  const v = new RegionalVolume(dims, g, null),
    sorted = (s) => [...s].sort((a, b) => a - b),
    state = (op, extra = {}) => ({ op, count: v.count, bricks: v.bricks.size, uniform: v.uniform.size, known: v.known.size, edited: sorted(v.edited), stored: sorted(v.stored.keys()), dirtyBlocks: sorted(v.dirtyBlocks), revision: v.revision, ...extra }),
    at = (key, x, y, z) => [(key & 1023) * 16 + x, ((key >> 10) & 1023) * 16 + y, (key >>> 20) * 16 + z],
    out = [state('new')];
  for (const key of keys.slice(0, 8)) v.ensure(key);
  out.push(state('ensure'));
  const read = [];
  for (const key of keys.slice(0, 4)) {
    read.push(v.get(...at(key, 1, 2, 3)), v.get(...at(key, 5, 5, 5)));
    v.set(...at(key, 1, 2, 3), 0);
    v.set(...at(key, 5, 5, 5), 1);
    v.set(...at(key, 6, 5, 5), v.get(...at(key, 6, 5, 5)));
  }
  out.push(state('set', { read }));
  v.set(...at(keys[10], 7, 7, 7), 2);
  out.push(state('set unknown'));
  const half = new Uint8Array(4096);
  for (let i = 0; i < 2048; i++) half[i] = 2;
  v.replaceBrick(keys[12], 3);
  v.replaceBrick(keys[1], half);
  v.replaceBrick(keys[13], 0);
  out.push(state('replaceBrick'));
  const evicted = v.evict((key) => key === keys[2] || key === keys[3]);
  out.push(state('evict', { evicted }));
  const again = [v.get(...at(keys[0], 1, 2, 3)), v.get(...at(keys[0], 5, 5, 5)), v.get(...at(keys[1], 0, 0, 0)), v.get(...at(keys[1], 15, 15, 15))];
  out.push(state('get', { again }));
  const peeked = [];
  for (const key of keys.slice(14, 30)) peeked.push(v.peek(...at(key, 8, 8, 8)), v.peek(...at(key, 0, 15, 3)));
  out.push(state('peek', { peeked }));
  const may = keys.slice(20, 40).map((key) => (v.mayHold(key) ? 1 : 0));
  out.push(state('mayHold', { may }));
  const runs = [...v.editedBricks()].sort((a, b) => a[0] - b[0]).map(([key, r]) => [key, fnv(r)]);
  out.push(state('editedBricks', { runs }));
  return out;
}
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
    const nodes = [],
      // (the nodes with matter, for the level-0 bricks of a blocky document whose descent stops above them)
      held = [];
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
        else if (r.kind === -1) held.push([k, key]);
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
    // (where the descent stopped above level 0, bricks under the nodes of cells it met: a random way down from one of them)
    const have = new Set(level);
    for (let tries = 0; level.length < BRICKS && held.length && tries < 4 * BRICKS; tries++) {
      let [k, key] = held[Math.floor(rand() * held.length)];
      for (; k > 0; k--) {
        const o = Math.floor(rand() * 8);
        key = brickKey(2 * (key & 1023) + (o & 1), 2 * ((key >> 10) & 1023) + ((o >> 1) & 1), 2 * (key >>> 20) + (o >> 2));
      }
      if (!have.has(key)) have.add(key), level.push(key);
    }
    // Level 0: the bricks, as RegionalVolume.ensure makes them (no deltas).
    for (const key of level) {
      const t = performance.now(),
        r = regionalBrick(g, dims, key);
      ms += performance.now() - t;
      nodes.push([0, key, r.kind, 0, r.cells ? solid(r.cells) : 0, r.cells ? fnv(r.cells) : '']);
    }
    console.error(id, oid, dims.join('x'), 'R', R, nodes.length, 'nodes', ms.toFixed(0), 'ms');
    objects.push({ id: oid, dims, R, nodes, ...(OPS.includes(oid) ? { ops: operations(g, dims, level) } : {}) });
  }
  console.log(JSON.stringify({ id, objects }));
}
