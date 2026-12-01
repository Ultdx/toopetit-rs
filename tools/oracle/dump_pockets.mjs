// The oracle's water under the rock (`pockets.ts`: `Pockets.probe`, `step`, `Pocket.explore`, `fill`, `join`; `shallow.ts`: `top`,
// `take`, `give`, `seaColumn`) over a synthetic world: a sea beside a plateau; under the plateau a gallery with a higher chamber
// (its part over the sea's level never water), partly under columns not loaded yet (a wall until they arrive: its cells blocked,
// searched again); a tunnel opened at the shore by an edit (probed as `water-thread.ts:step` probes an edit's box) floods it from
// the sea; a pit on the plateau holds a lake as a basin, a cave beside it opened by a second edit fills from the lake's volume.
// The pockets (cells, mouths in order, openings, water, level, blocked, flooded), the lake, the water's stats at checkpoints, as
// JSON for `crates/tp-physics/tests/pockets_oracle.rs`.
//   node tools/oracle/dump_pockets.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/pockets.json', import.meta.url));
const { ShallowWater } = await import(pathToFileURL(oracle + 'src/engine/physics/shallow.js').href);

const SEA = 10;
const ground = (x, z) => {
  if (x > 120 || z < -24 || z > 36) return 40;
  if (x < 24) return 4 + 0.05 * x;
  if (x >= 60 && x <= 69 && z >= 0 && z <= 9) return 14.3;
  return 22 + 0.02 * z;
};
let opened = false, opened2 = false, opened3 = false, opened4 = false, opened5 = false, arrived = false;
const air = (x, y, z) => {
  if (x >= 46 && x <= 55 && z >= 0 && z <= 12 && !arrived) return null;
  if (y >= ground(x, z)) return true;
  if (z >= 0 && z <= 12 && y >= 3 && y <= 9 && x >= 30 && x <= 52) return true;
  if (z >= 0 && z <= 12 && y >= 3 && y <= 13 && x >= 36 && x <= 45) return true;
  if (opened && x >= 24 && x <= 29 && z >= 4 && z <= 6 && y >= 5 && y <= 8) return true;
  if (z >= 2 && z <= 6 && y >= 15 && y <= 18 && x >= 72 && x <= 78) return true;
  if (opened2 && x >= 70 && x <= 71 && z >= 2 && z <= 6 && y >= 15 && y <= 18) return true;
  // (two small caves at the shore that fill whole: the full body, then one joined to it; a second tunnel into the gallery)
  if (opened3 && x >= 24 && x <= 27 && z >= 20 && z <= 22 && y >= 5 && y <= 8) return true;
  if (opened4 && x >= 24 && x <= 27 && z >= 26 && z <= 28 && y >= 5 && y <= 8) return true;
  if (opened5 && x >= 24 && x <= 29 && z >= 9 && z <= 11 && y >= 4 && y <= 7) return true;
  return false;
};
const cell = 0.16, dt = 1 / 60;
const w = new ShallowWater(ground, { cell, manning: 0.15 });
w.sea = SEA;
w.seaAt = (x, z) => ground(x, z) < SEA;
// (as `water-thread.ts:layer` makes it)
w.pocketWorld = {
  airAt: air,
  ground: (x, z) => Math.floor(w.ground(x, z)),
  top: (x, z) => w.top(x, z),
  isSea: (x, z) => w.seaColumn(x, z),
  take: (x, z, v) => w.take(x, z, v),
  give: (x, z, v) => w.give(x, z, v),
};
const pool = w.addBasin(64, 4, 19);

// An edit (`water-thread.ts:step`): its box's columns read again in the tiles there are, its tiles woken, its box probed.
const edit = (x0, x1, y0, y1, z0, z1) => {
  for (let tz = Math.floor(z0 / 16); tz <= Math.floor(z1 / 16); tz++)
    for (let tx = Math.floor(x0 / 16); tx <= Math.floor(x1 / 16); tx++) {
      if (!w.tiles.has((tx + 32768) * 65536 + (tz + 32768))) continue;
      const a = Math.max(x0, tx * 16), b = Math.min(x1, tx * 16 + 15), c = Math.max(z0, tz * 16), d = Math.min(z1, tz * 16 + 15);
      for (let z = c; z <= d; z++) for (let x = a; x <= b; x++) w.forget(x, z);
    }
  for (let z = z0; z <= z1 + 15; z += 16) for (let x = x0; x <= x1 + 15; x += 16) w.wake(Math.min(x, x1), Math.min(z, z1));
  w.pockets.probe(w.pocketWorld, x0, x1, y0, y1, z0, z1);
};
const EDITS = { 10: [23, 30, 4, 9, 3, 7], 30: [69, 72, 14, 19, 1, 7], 50: [23, 28, 4, 9, 19, 23], 100: [23, 28, 4, 9, 25, 29], 120: [23, 30, 3, 8, 8, 12] };

const tileOf = (k) => [Math.floor(k / 65536) - 32768, (k % 65536) - 32768];
const checkpoints = [];
const record = (tick) => {
  const pockets = w.pockets.list.map((p) => ({
    id: p.id, cells: p.cells.size, first: p.cells.values().next().value ?? null, frontier: p.frontier.length, volume: p.volume, level: p.level,
    openings: p.openings, openingY: p.openingY === Infinity ? null : p.openingY, source: p.source, bySea: p.bySea, flooded: p.flooded,
    blocked: p.blocked.size, mouths: [...p.mouths.values()], columns: [...p.columns.keys()].map(tileOf),
  }));
  const active = [...w.active].map(tileOf).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  checkpoints.push({
    tick, pockets, full: w.pockets.full?.id ?? null, next: w.pockets.next, free: [...w.pockets.free], gone: [...w.pockets.gone],
    stats: { ...w.stats }, pocketStats: { ...w.pockets.stats }, tiles: w.tiles.size, active, pool: { level: pool.level, volume: pool.volume },
  });
};

const marks = [10, 11, 12, 30, 31, 50, 51, 60, 99, 100, 101, 120, 121, 122, 199, 200, 201, 300, 600, 900, 1200];
for (let tick = 1; tick <= marks[marks.length - 1]; tick++) {
  if (EDITS[tick]) {
    if (tick === 10) opened = true;
    if (tick === 30) opened2 = true;
    if (tick === 50) opened3 = true;
    if (tick === 100) opened4 = true;
    if (tick === 120) opened5 = true;
    edit(...EDITS[tick]);
  }
  const wet = w.wetted.splice(0);
  for (let k = 0; k < wet.length; k += 2) w.pockets.probe(w.pocketWorld, wet[k], wet[k], -1e9, 1e9, wet[k + 1], wet[k + 1]);
  if (tick === 200) (arrived = true), w.pockets.retry();
  w.step(dt);
  if (w.pockets.list.length) w.pockets.step(w.pocketWorld, dt, cell);
  if (marks.includes(tick)) record(tick);
}
writeFileSync(out, JSON.stringify({ cell, dt, sea: SEA, pool: [64, 4, 19], edits: EDITS, arrive: 200, marks, checkpoints }));
for (const c of checkpoints)
  console.log(c.tick, c.tiles, 'tiles |', c.pockets.map((p) => `#${p.id} ${p.cells}c ${p.mouths.length}m/${p.openings}f ${p.volume.toFixed(1)} @${p.level.toFixed(2)}${p.flooded ? ' full' : ''}${p.blocked ? ` ${p.blocked} blocked` : ''}`).join(' | '), '| pool', c.pool.level.toFixed(3), '| sea', c.stats.sea.toFixed(1));
