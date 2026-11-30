// The oracle's hull footprints (`hull-foot.ts`): a boat of a few shapes (a hull with a cockpit and a gunwale, a keel's fin and a plate
// under the waterline, a deck over part of it), its bricks detailed or uniform by the rule of `cells` below (a brick of one matter
// all through: uniform), its `low` and `spill` at 60 cells a side, open and not; written for `crates/tp-voxel/tests/hull_foot_oracle.rs`,
// which builds the same volume from the same rule.
//   node tools/oracle/dump_hull_foot.mjs
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = 'C:/Development/Projects/toopetit-rs/crates/tp-voxel/tests/data/hull-foot.json';
const { hullFoot } = await import(pathToFileURL(oracle + 'src/engine/physics/hull-foot.js').href);

// (the same in the Rust test)
const cell = (dims, x, y, z) => {
  const [dx, dy, dz] = dims;
  const wall = 3, floor = 4;
  const inX = x >= 8 && x < dx - 8, inZ = z >= 10 && z < dz - 10;
  // a ballast block of whole bricks (uniform)
  if (x >= 16 && x < 48 && y >= 32 && y < 48 && z >= 32 && z < 64) return 5;
  // a hull: floor and walls up to the gunwale at 70 % of the height, the stern's plate and the keel's fin under it
  if (inX && inZ && y >= 20 && y < 20 + floor) return 1;
  if (inX && inZ && y >= 20 && y < Math.floor(dy * 0.7) && (x < 8 + wall || x >= dx - 8 - wall || z < 10 + wall || z >= dz - 10 - wall)) return 2;
  if (x >= dx / 2 - 2 && x < dx / 2 + 2 && z >= dz / 3 && z < (2 * dz) / 3 && y < 20) return 3;
  if (z >= dz - 10 && z < dz - 4 && x >= dx / 2 - 12 && x < dx / 2 + 12 && y >= 6 && y < 9) return 3;
  // a deck over the bow's quarter, a solid block of one matter (uniform bricks)
  if (inX && z >= 10 && z < 10 + 64 && y >= 32 && y < Math.floor(dy * 0.7)) return 4;
  return 0;
};
const build = (dims) => {
  const bricks = new Map(), uniform = new Map();
  const nb = dims.map((d) => Math.ceil(d / 16));
  for (let bz = 0; bz < nb[2]; bz++)
    for (let by = 0; by < nb[1]; by++)
      for (let bx = 0; bx < nb[0]; bx++) {
        const c = new Uint8Array(4096);
        let n = 0, first = -1, same = true;
        for (let z = 0; z < 16; z++)
          for (let y = 0; y < 16; y++)
            for (let x = 0; x < 16; x++) {
              const X = bx * 16 + x, Y = by * 16 + y, Z = bz * 16 + z;
              const m = X < dims[0] && Y < dims[1] && Z < dims[2] ? cell(dims, X, Y, Z) : 0;
              c[x + 16 * y + 256 * z] = m;
              if (m) n++;
              if (first < 0) first = m;
              else if (m !== first) same = false;
            }
        if (!n) continue;
        const k = bx | (by << 10) | (bz << 20);
        if (same) uniform.set(k, first);
        else bricks.set(k, c);
      }
  return { bricks, uniform };
};
const cases = [];
for (const dims of [[120, 64, 300], [96, 48, 160], [37, 29, 53]]) {
  const v = build(dims);
  for (const open of [true, false]) {
    const { low, spill } = hullFoot(v, dims, 60, open);
    cases.push({ dims, open, uniform: v.uniform.size, bricks: v.bricks.size, low: [...low], spill: [...spill] });
  }
}
writeFileSync(out, JSON.stringify(cases));
console.log('wrote', out, cases.map((c) => `${c.dims} open ${c.open}: ${c.uniform} uniform, ${c.bricks} detailed`).join('; '));
