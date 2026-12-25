// The oracle's world weather (`weather.ts` through `VoxelWorld.applyCommand`, `weather/v1`), the golden of the port's
// `crates/tp-world/tests/weather_oracle.rs`, written to `crates/tp-world/tests/data/weather/` beside this script's repository:
// - `events`: a scene's weather (fields, an event of its own, snow lying and melting, rain into the water), then commands at their
//   ticks: presets as the game's panel sends them (`{ ...WEATHER_PRESETS[name], fade: 4 }`, the events before cleared), a front with
//   lightning, an event with its own `at`, fronts dropped, lightning without a front, a wind turning, events refused (each kept as
//   refused or not). Every 30 ticks: the state, the state at four points (their rain into the water, their wind, their sea), the snow
//   lying, the clouds' drift and offsets, the gusts' phases, the sea, the front's 29 numbers, the flashes since the last sample, the
//   revision and the number of events.
// - `fire-storm`: a burning tree; at a step the storm preset as the panel sends it, but without gusts (the engine has its own); every
//   20 steps the bricks on fire in their order, the stats and the steam (as `dump_fire.mjs`); the same without the storm (control).
//   node tools/oracle/dump_weather.mjs [folder]
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { WEATHER_PRESETS } = await imp('src/engine/world/weather.js');
const dir = (process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/weather', import.meta.url))).replaceAll('\\', '/') + '/';
mkdirSync(dir, { recursive: true });

const solid = (id, material, dims, position) => ({ id, mode: 'STATIC', generator: { type: 'solid' }, material, dims, position });
const preset = (name) => ({ ...WEATHER_PRESETS[name], fade: 4 });

// ---- events
const EVENTS_SCENE = {
  format: 'voxel-scene/1',
  name: 'Weather golden',
  seed: 11,
  environment: { weather: { clouds: 0.3, wind: 4, windDir: 0.9, snowDepth: 2, melt: 3, events: [{ at: 5, fade: 10, until: 40, rain: 0.4 }] } },
  objects: [solid('floor', 'stone', [100, 10, 100], [-0.5, -0.1, -0.5])],
};
const COMMANDS = [
  [600, { event: preset('storm'), clear: true }],
  // (refused: out of range, no event, until before at, a front's negative number, a front's tint (a list: the oracle refuses it),
  // lightning to the ground over 1, too many flashes, a centre not a pair)
  [900, { event: { rain: 2 } }],
  [900, { event: null }],
  [900, { event: { at: 5, until: 1 } }],
  [900, { event: { front: { speed: -1 } } }],
  [900, { event: { front: { tint: [1, 1, 1] } } }],
  [900, { event: { lightning: { ground: 2 } } }],
  [900, { event: { lightning: { rate: 25 } } }],
  [900, { event: { lightning: { centre: [1] } } }],
  [900, { event: { wind: -3 } }],
  [
    1500,
    {
      event: {
        fade: 20,
        clouds: 1,
        storm: 0.8,
        rain: 0.9,
        wind: 14,
        sea: 2,
        front: { dir: 0.4, speed: 30, start: -2000, ahead: 1500, behind: 4000, rim: 1000, length: 6000, ramp: 500, cells: 3000 },
        lightning: { rate: 2, ground: 0.5, radius: 1.5, length: 3000 },
      },
    },
  ],
  [1800, { event: { at: 40, until: 55, fade: 3, rainWater: 1.5 } }],
  [2400, { event: preset('snow') }],
  [3000, { event: null, dropFronts: true }],
  [3300, { event: { lightning: { rate: 0.8, ground: 0.6, reach: 2000, centre: [100, -300] }, fade: 2, until: 80 } }],
  [3600, { event: { windDir: 4.0, gust: 0.9, until: 70, fade: 6, cirrus: 0.7, rainbow: 0.5, rainWater: 2, sea: 0.5 } }],
  [4200, { event: preset('blizzard'), clear: true }],
  [4800, { event: preset('clear'), clear: true }],
  [5100, { event: { snow: 0.8, fade: 10, lying: 20, at: 86 } }],
];
const POINTS = [
  [0, 0],
  [900, -400],
  [-2500, 1800],
  [3000, 500],
];
const LAST = 5700;
{
  writeFileSync(dir + 'weather-events.json', JSON.stringify(EVENTS_SCENE, null, 1));
  const d = await loadScene('weather-events', pathToFileURL(dir));
  const w = buildWorld(d);
  const W = w.weather;
  const fields = (s) => [s.clouds, s.cirrus, s.wind, s.windDir, s.gust, s.storm, s.rain, s.snow, s.rainbow, s.sea];
  const commands = [],
    samples = [];
  let at = 0,
    last = 0;
  for (let tick = 0; tick <= LAST; tick++) {
    while (at < COMMANDS.length && COMMANDS[at][0] === tick) {
      const [, c] = COMMANDS[at++];
      w.tick = tick;
      let refused = false;
      try {
        w.applyCommand({ type: 'weather/v1', ...c });
      } catch {
        refused = true;
      }
      commands.push({ tick, command: c, refused });
    }
    if (tick % 30) continue;
    w.tick = tick;
    const t = tick / 60;
    const frame = new Array(29).fill(0),
      on = W.frontFrame(t, frame);
    const points = POINTS.map(([x, z]) => {
      const s = fields(W.stateAt(x, z, t)),
        rain = W.rainInto(x, z, t),
        wind = [...W.wind(x, z, t)],
        sea = W.seaAtPoint(x, z, t).gain;
      return [...s, rain, ...wind, sea];
    });
    const sea = W.sea(t);
    samples.push({
      tick,
      state: fields(W.state(t)),
      points,
      snow: W.snowDepth(t),
      drift: [...W.drift(t)],
      gusts: W.gustPhases(t, [0, 0, 0, 0]),
      offsets: W.cloudOffsets(t, [0, 0, 0, 0]),
      sea: [sea.c, sea.s, sea.gain],
      front: on ? frame : null,
      strikes: W.strikes(last, t).map((s) => [s.t, s.x, s.z, s.ground ? 1 : 0, s.radius, s.seed]),
      revision: W.revision,
      events: W.events.length,
    });
    last = t;
  }
  writeFileSync(dir + 'events.json', JSON.stringify({ commands, samples }));
  console.log('events:', commands.filter((c) => c.refused).length, 'refused,', samples.length, 'samples,', samples.reduce((n, s) => n + s.strikes.length, 0), 'strikes');
}

// ---- fire-storm: a burning tree, a storm set by the panel
const TREE_SCENE = {
  format: 'voxel-scene/1',
  name: 'Weather fire golden',
  seed: 7,
  environment: { weather: { wind: 2, windDir: 0.6, gust: 0 } },
  objects: [solid('floor', 'stone', [400, 10, 400], [-2, -0.1, -2]), { id: 'tree', mode: 'STATIC', generator: { type: 'tree', params: { depth: 2, trunkShare: 0.4 } }, material: 'wood', dims: [160, 240, 160], position: [-0.8, 0, -0.8] }],
};
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bricksOf = (o) => {
  const v = o.materialize(),
    keys = [...v.bricks.keys(), ...(v.uniform?.keys?.() ?? [])].sort((a, b) => a - b);
  return keys.map((k) => [k, fnv(v.cellsToRead(k))]);
};
const FIRE = { point: [0, 1.4, 0], radius: 0.6, storm: 600, steps: 2400 };
{
  writeFileSync(dir + 'weather-fire.json', JSON.stringify(TREE_SCENE, null, 1));
  const out = { ...FIRE, cases: [] };
  for (const storm of [true, false]) {
    const d = await loadScene('weather-fire', pathToFileURL(dir));
    const w = buildWorld(d);
    const ids = w.objects.map((o) => o.id);
    const before = w.objects.map((o) => ({ id: o.id, bricks: bricksOf(o) }));
    const lit = w.applyCommand({ type: 'ignite/v1', point: FIRE.point, radius: FIRE.radius });
    const frames = [];
    for (let s = 1; s <= FIRE.steps; s++) {
      w.tick++;
      if (storm && s === FIRE.storm) w.applyCommand({ type: 'weather/v1', event: { ...preset('storm'), gust: 0 }, clear: true });
      w.stepFire();
      if (s % 20) continue;
      const f = w.fire;
      frames.push({
        step: w.tick,
        size: f.size,
        stats: { ...f.stats },
        steam: f.steam.length / 3,
        burning: [...f.bricks.values()].map((b) => [ids.indexOf(b.o.id), b.key, b.lit, b.burnt]),
      });
    }
    out.cases.push({ storm, lit, before: storm ? before : undefined, frames, objects: w.objects.map((o) => ({ id: o.id, bricks: bricksOf(o) })) });
    console.log('fire', storm ? 'storm' : 'control', 'lit', lit, 'size at', FIRE.storm, frames[FIRE.storm / 20 - 1].size, 'at the end', w.fire.size);
  }
  writeFileSync(dir + 'fire.json', JSON.stringify(out));
}
