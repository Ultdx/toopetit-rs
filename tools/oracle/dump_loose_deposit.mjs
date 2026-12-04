// The oracle's deposit of landed grains (`granular.ts:deposit`, its own code run on a stub whose ground is a set of voxels over a
// heightfield: a flat floor, a raised block, a pit, a ramp, a thin wall), 150 grains one after the other, each cell laid (its voxel
// and matter, in order) and each grain falling on from it, as JSON for `crates/tp-world/tests/loose_deposit_oracle.rs`.
//   node tools/oracle/dump_loose_deposit.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/loose-deposit.json', import.meta.url));
const { Granular } = await import(pathToFileURL(oracle + 'src/engine/physics/granular.js').href);

// (the ground's top in voxels by column: matter under it)
const floorAt = (x, z) => {
  if (x >= 20 && x < 40 && z >= 0 && z < 30) return 12;
  if (x >= -30 && x < -10 && z >= -20 && z < 0) return -25;
  if (x >= 50 && x < 52 && z >= -40 && z < 40) return 40;
  if (x >= -60 && x < -40) return Math.floor((x + 60) / 2);
  return 0;
};
const laid = new Map();
const vox = (v) => Math.floor(v / 0.01);
const solid = (x, y, z) => {
  const i = vox(x), j = vox(y), k = vox(z);
  return j < floorAt(i, k) || laid.has(`${i},${j},${k}`);
};
let placed = [], spawned = [];
const stub = Object.create(Granular.prototype);
Object.assign(stub, {
  stats: { deposited: 0, lost: 0 },
  bodies: [],
  world: { moving: () => [] },
  solidXYZ: (x, y, z) => (solid(x, y, z) ? true : null),
  solidAt: (p) => (solid(p[0], p[1], p[2]) ? true : null),
  heapBody: () => null,
  place: (p, m) => {
    if (solid(p[0], p[1], p[2])) return false;
    const i = vox(p[0]), j = vox(p[1]), k = vox(p[2]);
    laid.set(`${i},${j},${k}`, m);
    placed.push([i, j, k, m]);
    return true;
  },
  zone: () => {},
  spawn: (p, v, m, n, ms, piece, fell) => spawned.push({ p: [...p], n, ms: ms ? [...ms] : Array(n).fill(m), fell }),
});

let s = 5;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const grains = [];
for (let k = 0; k < 150; k++) {
  const x = (rnd() - 0.5) * 1.4, z = (rnd() - 0.5) * 1.0,
    top = floorAt(vox(x), vox(z)) * 0.01,
    kind = k % 4,
    // (landed just over the ground, inside matter laid before, or high over a void beside a wall)
    y = kind === 0 ? top + rnd() * 0.03 : kind === 1 ? top - 0.02 + rnd() * 0.02 : kind === 2 ? top + 0.15 + rnd() * 0.1 : top + rnd() * 0.06,
    n = 20 + Math.floor(rnd() * 50),
    ms = Array.from({ length: n }, () => [3, 5, 9][Math.floor(rnd() * 3)]),
    fell = k % 7 === 0 ? 1 : 0;
  placed = [];
  spawned = [];
  stub.deposit({ p: [x, y, z], v: [0, 0, 0], m: ms[0], n, ms, fell, p0: [x, y, z], v0: [0, 0, 0], t0: 0 }, null);
  grains.push({ p: [x, y, z], ms, fell, placed, spawned, lost: stub.stats.lost });
}
writeFileSync(out, JSON.stringify({ grains }));
console.log('wrote', out, grains.length, 'grains,', grains.reduce((a, g) => a + g.placed.length, 0), 'cells laid,', grains.reduce((a, g) => a + g.spawned.length, 0), 'fell on');
