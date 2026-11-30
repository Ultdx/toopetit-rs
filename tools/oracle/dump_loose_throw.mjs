// The oracle's launch of a blast's loose grains (`granular.ts:throwGrain`, run on a stub that records what it spawns): 300 grains
// of random cells, blasts, forces, free sides and noises, their position and velocity, as JSON for
// `crates/tp-physics/tests/loose_throw_oracle.rs`.
//   node tools/oracle/dump_loose_throw.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/loose-throw.json', import.meta.url));
const { Granular } = await import(pathToFileURL(oracle + 'src/engine/physics/granular.js').href);

let s = 11;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const forces = [0, 30, 70, 110, 160, 1600];
const cases = [];
for (let k = 0; k < 300; k++) {
  const n = 27 + Math.floor(rnd() * 40),
    sx = (rnd() - 0.5) * 400 * n,
    sy = (rnd() - 0.2) * 200 * n,
    sz = (rnd() - 0.5) * 400 * n,
    off = [(rnd() - 0.5) * 200, (rnd() - 0.5) * 40, (rnd() - 0.5) * 200],
    center = [off[0] + (rnd() - 0.5) * 2, off[1] + (rnd() - 0.5), off[2] + (rnd() - 0.5) * 2],
    force = forces[k % forces.length],
    free = k % 3 === 0 ? null : [rnd() - 0.5, rnd(), rnd() - 0.5],
    noise = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
    seed = Math.floor(rnd() * 1500);
  let spawned = null;
  const stub = { spawn: (p, v, m, cells, ms, piece) => (spawned = { p, v, m, cells, piece }) },
    parent = { toWorld: (l) => [l[0] + off[0], l[1] + off[1], l[2] + off[2]], velocity: undefined };
  Granular.prototype.throwGrain.call(stub, parent, sx, sy, sz, n, 7, null, { center, force, free, noise }, seed, 0);
  cases.push({ n, sx, sy, sz, off, center, force, free, noise, seed, p: spawned.p, v: spawned.v });
}
writeFileSync(out, JSON.stringify({ cases }));
console.log('wrote', out, cases.length, 'grains');
