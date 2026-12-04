// The oracle's island search after cells are removed (`volume.ts:detachedIslands`, its `limit`: the voxels explored at most, past it
// nothing detaches, `limited`), as the world runs it in a regional object (session 87: `regionalIslands`, 16 384 for a scene's, 262 144
// for a player's construction). Cases: volumes built by recipes (uniform bricks, cells, removed boxes and shells), replayed the same by
// the port's test; a `RegionalVolume` of `big-city`'s building 10 (its bricks generated as the search reads them) with a shell cut around
// a block of its matter; a construction (`emptyGenerator`) cut in two. Each case: the seeds (the removed cells that held matter, in their
// order), the search's closed islands (length, FNV-1a 64 of their entries x, y, z, m in order, the first entry), `openCount`,
// `limited`, and for a regional volume the bricks known after it. The golden of `regional_islands_oracle.rs`.
//   node tools/oracle/dump_regional_islands.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, objectGenerator, validateScene } = await imp('src/engine/world/scene.js');
const { SparseVolume, RegionalVolume, detachedIslands, brickKey } = await imp('src/engine/voxel/volume.js');
const { emptyGenerator } = await imp('src/engine/world/voxel-world.js');
const dir = new URL('../../crates/tp-world/tests/data/regional/', import.meta.url);
mkdirSync(dir, { recursive: true });
const fnv = (nums) => {
  let h = 0xcbf29ce484222325n;
  for (const x of nums) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};

// A recipe on volume `v`: uniform bricks (brick boxes, hi exclusive), cells set (voxel boxes), then removed boxes (`shell`: less an
// inner box) whose cells holding matter are the seeds, in z, y, x order.
function build(v, r) {
  for (const [x0, y0, z0, x1, y1, z1, m] of r.uniform ?? [])
    for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v.replaceBrick(brickKey(x, y, z), m);
  for (const [x0, y0, z0, x1, y1, z1, m] of r.cells ?? [])
    for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v.set(x, y, z, m);
  const seeds = [];
  for (const { box: [x0, y0, z0, x1, y1, z1], inner } of r.removes ?? [])
    for (let z = z0; z < z1; z++)
      for (let y = y0; y < y1; y++)
        for (let x = x0; x < x1; x++) {
          if (inner && x >= inner[0] && y >= inner[1] && z >= inner[2] && x < inner[3] && y < inner[4] && z < inner[5]) continue;
          if (!v.get(x, y, z)) continue;
          v.set(x, y, z, 0);
          seeds.push([x, y, z]);
        }
  return seeds;
}
function search(v, seeds, limit, finishAll) {
  const t = performance.now(),
    r = detachedIslands(v, seeds, finishAll, null, limit ?? Infinity),
    ms = performance.now() - t;
  return {
    openCount: r.openCount,
    limited: !!r.limited,
    closed: r.closed.map((part) => [part.length, fnv(part.flat()), part[0]]),
    ms,
  };
}
const cases = [];
// (synthetic volumes)
const SYN = [
  // A wall of uniform bricks cut through: two halves, the search stops when one is left open.
  { name: 'wall-cut', dims: [128, 64, 32], uniform: [[0, 0, 0, 8, 4, 1, 3]], removes: [{ box: [60, 0, 0, 62, 64, 16] }] },
  { name: 'wall-cut-limited', dims: [128, 64, 32], uniform: [[0, 0, 0, 8, 4, 1, 3]], removes: [{ box: [60, 0, 0, 62, 64, 16] }], limit: 4096 },
  { name: 'wall-cut-all', dims: [128, 64, 32], uniform: [[0, 0, 0, 8, 4, 1, 3]], removes: [{ box: [60, 0, 0, 62, 64, 16] }], finishAll: true },
  // A block on a slab of uniform bricks, its neck cut: the block closes, the slab stays open.
  {
    name: 'block-neck',
    dims: [128, 64, 128],
    uniform: [[0, 0, 0, 8, 1, 8, 19]],
    cells: [[40, 16, 40, 42, 20, 42, 5], [36, 20, 36, 46, 30, 46, 7]],
    removes: [{ box: [40, 17, 40, 42, 19, 42] }],
  },
  // Detailed matter: cells of two matters in a lattice of rods, a shell cut around a block of it.
  {
    name: 'rods-shell',
    dims: [96, 96, 96],
    cells: [[0, 0, 0, 96, 4, 96, 3], [10, 0, 10, 90, 90, 14, 5], [10, 0, 30, 90, 90, 34, 6], [10, 40, 10, 14, 44, 90, 7], [50, 4, 10, 54, 90, 90, 8]],
    removes: [{ box: [36, 30, 6, 70, 64, 40], inner: [40, 34, 10, 66, 60, 36] }],
  },
  { name: 'rods-shell-limited', dims: [96, 96, 96], cells: [[0, 0, 0, 96, 4, 96, 3], [10, 0, 10, 90, 90, 14, 5], [10, 0, 30, 90, 90, 34, 6], [10, 40, 10, 14, 44, 90, 7], [50, 4, 10, 54, 90, 90, 8]], removes: [{ box: [36, 30, 6, 70, 64, 40], inner: [40, 34, 10, 66, 60, 36] }], limit: 2000 },
  // Several pieces cut off at once, touching seeds, uniform and detailed bricks together.
  {
    name: 'many-pieces',
    dims: [128, 48, 64],
    uniform: [[0, 0, 0, 8, 1, 4, 3], [2, 1, 1, 6, 2, 3, 3]],
    cells: [[5, 16, 5, 120, 40, 8, 9], [70, 32, 16, 80, 44, 48, 11]],
    removes: [{ box: [0, 26, 0, 128, 28, 10] }, { box: [74, 30, 16, 76, 34, 48] }, { box: [30, 16, 5, 32, 26, 8] }, { box: [90, 16, 5, 92, 26, 8] }],
  },
];
for (const r of SYN) {
  const v = new SparseVolume(r.dims),
    seeds = build(v, r);
  cases.push({ ...r, kind: 'sparse', seeds: seeds.length, seedsHash: fnv(seeds.flat()), limit: r.limit ?? null, finishAll: !!r.finishAll, ...search(v, seeds, r.limit, !!r.finishAll) });
  console.error(r.name, seeds.length, 'seeds', cases.at(-1).closed.length, 'closed', cases.at(-1).openCount, 'open', cases.at(-1).ms.toFixed(1), 'ms');
}
// A construction (no design) cut in two halves of 3 M cells: limited at 262 144, nothing detaches (structures.test.mjs).
{
  const r = { name: 'structure-halves', dims: [1024, 256, 1024], cells: [[0, 0, 250, 600, 100, 350, 9]], removes: [{ box: [298, 0, 240, 302, 110, 360] }], limit: 262144 };
  const v = new RegionalVolume(r.dims, emptyGenerator, null),
    seeds = build(v, r);
  cases.push({ ...r, kind: 'structure', seeds: seeds.length, seedsHash: fnv(seeds.flat()), limit: r.limit, finishAll: false, ...search(v, seeds, r.limit, false), known: v.known.size });
  console.error(r.name, seeds.length, 'seeds', cases.at(-1).closed.length, 'closed', cases.at(-1).limited, 'limited', cases.at(-1).ms.toFixed(0), 'ms');
}
// Building 10 of the big city: a shell cut around a block of its matter (found along a line through it), searched at the scene's limit
// and at a construction's.
{
  const d = validateScene(await loadScene('big-city', pathToFileURL(oracle + 'scenes/')));
  const spec = d.objects.find((o) => o.id === 'building-10');
  const { generator: g, dims } = objectGenerator(d, spec);
  // (the first cell of matter along x at mid height, 1.2 m in: a wall's)
  const probe = new RegionalVolume(dims, g, null);
  let at = null;
  for (const [y, z] of [[300, 120], [150, 40], [450, 200], [300, 300]]) {
    for (let x = 0; x < dims[0] && !at; x++) if (probe.peek(x, y, z)) at = [x + 12, y, z];
    if (at) break;
  }
  for (const [limit, inner, outer] of [[16384, 10, 14], [262144, 10, 14], [16384, 4, 7], [null, 4, 7], [16384, 40, 43]]) {
    const v = new RegionalVolume(dims, g, null),
      [cx, cy, cz] = at,
      r = { name: `building-10-shell-${inner}-${limit ?? 'all'}`, dims, removes: [{ box: [cx - outer, cy - outer, cz - outer, cx + outer, cy + outer, cz + outer], inner: [cx - inner, cy - inner, cz - inner, cx + inner, cy + inner, cz + inner] }], limit };
    const seeds = build(v, r);
    cases.push({ ...r, kind: 'regional', scene: 'big-city', object: 'building-10', seeds: seeds.length, seedsHash: fnv(seeds.flat()), finishAll: false, ...search(v, seeds, limit, false), known: v.known.size });
    console.error(r.name, 'at', at.join(','), seeds.length, 'seeds', cases.at(-1).closed.length, 'closed', cases.at(-1).openCount, 'open', cases.at(-1).limited, 'limited', v.known.size, 'known', cases.at(-1).ms.toFixed(0), 'ms');
  }
}
for (const c of cases) delete c.ms;
writeFileSync(new URL('islands-golden.json', dir), JSON.stringify({ cases }));
console.error('written', fileURLToPath(new URL('islands-golden.json', dir)));
