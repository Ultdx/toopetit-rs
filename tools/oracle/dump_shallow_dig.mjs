// The oracle's shallow water (`shallow.ts`: `ShallowWater`) over a synthetic ground: a sloping channel fed by a source, running into
// a pool; after 10 s a pit is dug beside the channel across a tile seam, its columns read again (`forget`) and its tiles woken as
// `water-thread.ts:step` does for an edit. The depths, the active tiles and the stats at checkpoints before and after the dig, as JSON
// for `crates/tp-physics/tests/shallow_dig_oracle.rs`.
//   node tools/oracle/dump_shallow_dig.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/shallow-dig.json', import.meta.url));
const { ShallowWater } = await import(pathToFileURL(oracle + 'src/engine/physics/shallow.js').href);

// (the ground in cells: banks at 14, a channel z 2..5 sloping from 8 down along x, a pool at x 64..70, walls past x 0..70; the pit
// dug at x 28..37 (across the seam of x 32), z 6..10, down to 3)
let dug = false;
const PIT = { x0: 28, x1: 37, z0: 6, z1: 10 };
const ground = (x, z) => {
  if (x < 0 || x > 70) return 20;
  if (dug && x >= PIT.x0 && x <= PIT.x1 && z >= PIT.z0 && z <= PIT.z1) return 3;
  if (x >= 64 && z >= -4 && z <= 11) return 2;
  if (z >= 2 && z <= 5) return 8 - 0.04 * x;
  return 14;
};
const cell = 0.16, dt = 1 / 60;
const w = new ShallowWater(ground, { cell, manning: 0.15 });
for (let z = 2; z <= 5; z++) for (let x = 0; x <= 1; x++) w.source(x, z, ground(x, z) + 3);

const checkpoints = [];
const record = (tick) => {
  const depths = [];
  const keys = [...w.tiles.keys()].map((k) => [Math.floor(k / 65536) - 32768, (k % 65536) - 32768]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (const [tx, tz] of keys) {
    const t = w.tiles.get((tx + 32768) * 65536 + (tz + 32768));
    for (let i = 0; i < 256; i++) if (t.depth[i] !== 0) depths.push([tx * 16 + (i & 15), tz * 16 + (i >> 4), t.depth[i]]);
  }
  const active = [...w.active].map((k) => [Math.floor(k / 65536) - 32768, (k % 65536) - 32768]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  checkpoints.push({ tick, amount: w.stats.amount, poured: w.stats.poured, substeps: w.stats.substeps, updated: w.stats.updated, tiles: keys.length, active, depths });
};

const before = 600, after = [1, 10, 60, 300, 600];
let tick = 0;
for (; tick < before; tick++) w.step(dt);
record(tick);
// (the dig: `water-thread.ts:step`, an edit's box: its columns read again in the tiles there are, then its tiles woken, made if
// need be)
dug = true;
const { x0, x1, z0, z1 } = PIT;
for (let tz = Math.floor(z0 / 16); tz <= Math.floor(z1 / 16); tz++)
  for (let tx = Math.floor(x0 / 16); tx <= Math.floor(x1 / 16); tx++) {
    if (!w.tiles.has((tx + 32768) * 65536 + (tz + 32768))) continue;
    const a = Math.max(x0, tx * 16), b = Math.min(x1, tx * 16 + 15), c = Math.max(z0, tz * 16), d = Math.min(z1, tz * 16 + 15);
    for (let z = c; z <= d; z++) for (let x = a; x <= b; x++) w.forget(x, z);
  }
for (let z = z0; z <= z1 + 15; z += 16) for (let x = x0; x <= x1 + 15; x += 16) w.wake(Math.min(x, x1), Math.min(z, z1));
for (let k = 1; k <= after[after.length - 1]; k++) {
  w.step(dt);
  tick++;
  if (after.includes(k)) record(tick);
}
writeFileSync(out, JSON.stringify({ cell, dt, before, after, pit: PIT, checkpoints }));
console.log('wrote', out, checkpoints.map((c) => `${c.tick}: ${c.depths.length} wet, ${c.active.length} active, ${c.substeps} substeps`).join(' | '));
