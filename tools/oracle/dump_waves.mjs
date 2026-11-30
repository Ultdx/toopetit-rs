// The oracle's sea waves (`waves.ts`: `seaWave`, `wavePhases`) at points, times, distances to the shore (null: none) and winds,
// as JSON for `crates/tp-physics/tests/waves_oracle.rs`.
//   node tools/oracle/dump_waves.mjs
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = 'C:/Development/Projects/toopetit-rs/crates/tp-physics/tests/data/waves.json';
const { seaWave, wavePhases } = await import(pathToFileURL(oracle + 'src/engine/physics/waves.js').href);

let s = 7;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const winds = [null, { c: 1, s: 0, gain: 1 }, { c: Math.cos(1.1), s: Math.sin(1.1), gain: 2.5 }];
const shores = [null, 0, 2.5, 6, 20, 45, 89, 150];
const heights = [];
for (let i = 0; i < 400; i++) {
  const x = (rnd() - 0.5) * 3000, z = (rnd() - 0.5) * 3000, t = rnd() * 20000;
  const shore = shores[i % shores.length], wind = winds[i % winds.length];
  heights.push([x, z, t, shore, wind ? [wind.c, wind.s, wind.gain] : null, seaWave(x, z, t, shore ?? Infinity, wind ?? undefined)]);
}
const phases = [];
for (const t of [0, 1.5, 333.3, 1000, 12345.678, 86400]) {
  const p = new Float32Array(12);
  wavePhases(t, p, 0);
  phases.push([t, [...p]]);
}
writeFileSync(out, JSON.stringify({ heights, phases }));
console.log('wrote', out, heights.length, 'heights');
