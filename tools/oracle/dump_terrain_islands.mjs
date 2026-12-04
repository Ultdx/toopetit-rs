// The terrain's island search (`volume.ts:terrainIslands`) over a made-up view: a ground of 128³ cells (a matter a brick, its top uneven),
// boxes cut free of it by shells (some left joined by a face), and the islands it closes, in its order, each a hash of its cells in order.
// The golden of `terrain_islands_oracle.rs`, which makes the same ground.
//   node tools/oracle/dump_terrain_islands.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const { terrainIslands, CellList } = await import(pathToFileURL(oracle + 'src/engine/voxel/volume.js').href);
const dir = new URL('../../crates/tp-world/tests/data/terrain/', import.meta.url);
mkdirSync(dir, { recursive: true });
const N = 128,
  top = (x, z) => 60 + ((x * 5 + z * 3) & 31),
  index = (x, y, z) => x + N * (y + N * z);
let seed = 977;
const rand = (n) => (seed = (seed * 16807) % 2147483647) % n;
const cases = [];
for (let c = 0; c < 24; c++) {
  // (each a box and the shell cut around it: its thickness, the face it stays joined by, 6 none)
  const boxes = [];
  for (let i = 0; i < 1 + (c % 4); i++) {
    const lo = [6 + rand(60), 12 + rand(40), 6 + rand(60)],
      size = [4 + rand(50), 4 + rand(40), 4 + rand(50)];
    boxes.push({ lo, hi: lo.map((v, a) => Math.min(N - 6, v + size[a])), t: 1 + rand(3), keep: rand(3) ? 6 : rand(6) });
  }
  const cells = new Uint8Array(N * N * N),
    edited = new Set(),
    removed = new CellList();
  for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) for (let y = 0; y < top(x, z); y++) cells[index(x, y, z)] = 1 + (((x >> 4) + (y >> 4) + (z >> 4)) % 5);
  for (const b of boxes)
    for (let z = b.lo[2] - b.t; z < b.hi[2] + b.t; z++)
      for (let y = b.lo[1] - b.t; y < b.hi[1] + b.t; y++)
        for (let x = b.lo[0] - b.t; x < b.hi[0] + b.t; x++) {
          const p = [x, y, z],
            out = [];
          for (let a = 0; a < 3; a++) p[a] < b.lo[a] ? out.push(2 * a) : p[a] >= b.hi[a] && out.push(2 * a + 1);
          // (inside the box, or before the face it keeps: left)
          if (!out.length || (out.length === 1 && out[0] === b.keep)) continue;
          const i = index(x, y, z);
          if (!cells[i]) continue;
          cells[i] = 0;
          edited.add((x >> 4) + 8 * ((y >> 4) + 8 * (z >> 4)));
          removed.push(x, y, z);
        }
  const run = new Int32Array(N * N),
    highest = new Int32Array(64);
  for (let z = 0; z < N; z++)
    for (let x = 0; x < N; x++) {
      let y = 0;
      while (y < N && cells[index(x, y, z)]) y++;
      run[x + N * z] = y;
      const k = (x >> 4) + 8 * (z >> 4);
      highest[k] = Math.max(highest[k], y);
    }
  const outside = (bx, bz) => bx < 0 || bz < 0 || bx > 7 || bz > 7,
    view = {
      cells: (bx, by, bz) => {
        if (outside(bx, bz) || by < 0) return 255;
        if (by > 7) return 0;
        const b = new Uint8Array(4096);
        for (let i = 0; i < 4096; i++) b[i] = cells[index(bx * 16 + (i & 15), by * 16 + ((i >> 4) & 15), bz * 16 + (i >> 8))];
        return b.every((m) => m === b[0]) ? b[0] : b;
      },
      edited: (x, y, z) => edited.has((x >> 4) + 8 * ((y >> 4) + 8 * (z >> 4))),
      anchored: (x, y, z) => y < run[x + N * z],
      brickAnchored: (bx, by, bz) => outside(bx, bz) || by < 0 || by * 16 < highest[bx + 8 * bz],
    };
  const islands = terrainIslands(view, removed).closed.map((list) => {
    let h = 0x811c9dc5 | 0;
    for (const e of list) for (let a = 0; a < 4; a++) h = Math.imul(h ^ e[a], 16777619);
    return [list.length, h >>> 0];
  });
  cases.push({ boxes: boxes.map((b) => [...b.lo, ...b.hi, b.t, b.keep]), removed: removed.length, islands });
}
writeFileSync(new URL('islands-golden.json', dir), JSON.stringify(cases));
console.error(cases.map((c) => c.islands.map((i) => i[0]).join('+') || '-').join('  '));
console.error('written', fileURLToPath(new URL('islands-golden.json', dir)));
