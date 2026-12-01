// The oracle's lakes as basins (`shallow.ts`: `ShallowWater.addBasin`, `outlet`, `overflow`, a basin's columns in the tiles' step)
// over a synthetic ground: a valley sloping down to a sea, three lakes in its hollows (the first fed from afar), a fourth hollow on
// the way that no lake seeds (an outlet makes it a basin), a source on the valley floor whose water runs into the second lake through
// tiles, rain on the water once, a dig in the second lake's bed (its columns read again: `forget`, the edit's wake). The basins (level,
// volume, pass, spill, where they overflow, their heights' counts), the water's tiles and stats at checkpoints, as JSON for
// `crates/tp-physics/tests/basins_oracle.rs`.
//   node tools/oracle/dump_basins.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-physics/tests/data/basins.json', import.meta.url));
const { ShallowWater } = await import(pathToFileURL(oracle + 'src/engine/physics/shallow.js').href);

// (cells of 16 cm; heights off the 1/16 grid on purpose: the basins count them rounded)
let dug = false;
const DIG = { x0: 44, x1: 51, z0: 5, z1: 12, depth: 4.3 };
const ground = (x, z) => {
  const dz = Math.abs(z - 8);
  if (x < -4 || dz > 24) return 80;
  let g = 50 - 0.37 * x + 0.11 * dz * dz;
  if (dz > 16) g += 30;
  const hollow = (cx, cz, r, d) => {
    const q = Math.sqrt((x - cx) * (x - cx) + (z - cz) * (z - cz));
    if (q < r) g -= d * (1 - q / r);
  };
  hollow(16, 8, 10, 9);
  hollow(48, 9, 12, 8);
  hollow(84, 7, 9, 7);
  hollow(112, 8, 4, 3);
  if (dug && x >= DIG.x0 && x <= DIG.x1 && z >= DIG.z0 && z <= DIG.z1) g -= DIG.depth;
  return g;
};
const cell = 0.16, dt = 1 / 60;
const w = new ShallowWater(ground, { cell, manning: 0.15 });
w.sea = 0;
const lakes = [[16, 8, 40.2, 0.4], [48, 9, 27.3, 0], [84, 7, 14.1, 0]];
for (const [x, z, level, inflow] of lakes) {
  const b = w.addBasin(x, z, level);
  if (b && inflow) b.inflow = inflow / cell ** 3;
}
w.source(31, 8, ground(31, 8) + 3);

const tileOf = (k) => [Math.floor(k / 65536) - 32768, (k % 65536) - 32768];
const checkpoints = [];
const record = (tick) => {
  const keys = [...w.tiles.keys()].map(tileOf).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const depths = [];
  for (const [tx, tz] of keys) {
    const t = w.tiles.get((tx + 32768) * 65536 + (tz + 32768));
    for (let i = 0; i < 256; i++) if (t.depth[i] !== 0) depths.push([tx * 16 + (i & 15), tz * 16 + (i >> 4), t.depth[i], t.basin?.[i] ?? 0]);
  }
  const active = [...w.active].map(tileOf).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const basins = w.basins.map((b) => {
    let columns = 0;
    for (const m of b.region.values()) for (const v of m) for (let k = 0; k < 32; k++) if (v & (1 << k)) columns++;
    return {
      id: b.id, level: b.level, volume: b.volume, spill: b.spill === Infinity ? null : b.spill, pass: b.pass, seed: b.seed, columns,
      tiles: [...b.region.keys()].map(tileOf), out: b.out ? (b.out.to === 'basin' ? b.out.basin.id : b.out.to) : null, hollow: b.hollow,
      linked: b.linked, counts: [...b.counts.entries()],
    };
  });
  checkpoints.push({ tick, stats: { ...w.stats }, tiles: keys.length, active, depths, basins });
};

const marks = [1, 60, 300, 301, 400, 401, 600, 900];
for (let tick = 1; tick <= marks[marks.length - 1]; tick++) {
  if (tick === 300) w.rainOn(0.05);
  if (tick === 400) {
    // (the dig: `water-thread.ts:step`, an edit's box: its columns read again in the tiles there are, then its tiles woken)
    dug = true;
    const { x0, x1, z0, z1 } = DIG;
    for (let tz = Math.floor(z0 / 16); tz <= Math.floor(z1 / 16); tz++)
      for (let tx = Math.floor(x0 / 16); tx <= Math.floor(x1 / 16); tx++) {
        if (!w.tiles.has((tx + 32768) * 65536 + (tz + 32768))) continue;
        const a = Math.max(x0, tx * 16), b = Math.min(x1, tx * 16 + 15), c = Math.max(z0, tz * 16), d = Math.min(z1, tz * 16 + 15);
        for (let z = c; z <= d; z++) for (let x = a; x <= b; x++) w.forget(x, z);
      }
    for (let z = z0; z <= z1 + 15; z += 16) for (let x = x0; x <= x1 + 15; x += 16) w.wake(Math.min(x, x1), Math.min(z, z1));
  }
  w.step(dt);
  if (marks.includes(tick)) record(tick);
}
writeFileSync(out, JSON.stringify({ cell, dt, sea: 0, lakes, source: [31, 8, 3], dig: DIG, marks, checkpoints }));
for (const c of checkpoints)
  console.log(c.tick, c.tiles, 'tiles', c.active.length, 'awake |', c.basins.map((b) => `#${b.id} ${b.level.toFixed(3)}/${b.spill?.toFixed(2) ?? '-'} ${b.columns}c > ${b.out}${b.hollow ? ' (hollow)' : ''}`).join(' | '), '| sea', c.stats.sea.toFixed(1));
