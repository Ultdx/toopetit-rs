// The oracle's lightning (`weather.ts`): the flashes `Weather.strikes` draws over ten minutes of `weather-storm-approach` (a front)
// and of a storm without a front, their strength over time (`flashAt`), and the bolt of each of their first ground strikes
// (`boltPath`), as JSON for `crates/tp-scene/tests/weather_oracle.rs`.
//   node tools/oracle/dump_lightning.mjs
import { writeFileSync, readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = 'C:/Development/Projects/toopetit-rs/crates/tp-scene/tests/data/lightning.json';
const { Weather, flashAt, boltPath } = await import(pathToFileURL(oracle + 'src/engine/world/weather.js').href);

const scene = JSON.parse(readFileSync(oracle + 'scenes/weather-storm-approach.json', 'utf8'));
const storm = { clouds: 0.9, storm: 0.8, events: [{ at: 20, fade: 30, until: 400, rain: 0.7, lightning: { rate: 0.6, ground: 0.5, reach: 6000, centre: [300, -800] } }] };
const cases = [];
for (const [name, doc, seed] of [['front', scene.environment.weather, scene.seed ?? 32], ['storm', storm, 7]]) {
  const w = new Weather(doc, seed);
  // (in steps of a frame and of a few seconds: the same flashes whatever the steps)
  const strikes = w.strikes(0, 600);
  const stepped = [];
  for (let t = 0; t < 600; t += 1 / 60 * 7) stepped.push(...w.strikes(t, Math.min(600, t + 1 / 60 * 7)));
  const bolts = strikes.filter((s) => s.ground).slice(0, 4).map((s) => {
    const list = [];
    boltPath(s, 1800, 12.5, list);
    return list;
  });
  cases.push({ name, doc, seed, strikes: strikes.map((s) => [s.t, s.x, s.z, s.ground ? 1 : 0, s.radius, s.seed]), stepped: stepped.length, bolts });
}
const flashes = [];
for (const seed of [0, 0.37, 0.91]) for (let a = -0.05; a < 0.5; a += 0.013) flashes.push([a, seed, flashAt(a, seed)]);
writeFileSync(out, JSON.stringify({ cases, flashes }));
console.log('wrote', out, cases.map((c) => c.name + ' ' + c.strikes.length + ' strikes').join(', '));
