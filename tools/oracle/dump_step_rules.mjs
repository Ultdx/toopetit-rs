// The oracle's game rules of each step (`step-rules.ts`, `RulesRunner`), driven as its simulation worker drives them, without the world's
// own steps (its tick set by hand between them): `onStart` once, the actions that came since in their order, then `onStep`; the random
// numbers from the world's seed (xorshift32); the actions' bounds (a name of 1 to 64 units, a step at most 32 back and never ahead, 256
// waiting at most). Rules that record each call as an event, with a random number each; the events taken after each step (`take`) and
// the events sent to one player (`takeSent`). Two scenes (two seeds). The golden of the port's `step_rules_oracle.rs`.
//   node tools/oracle/dump_step_rules.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { RulesRunner } = await imp('src/engine/simulation/step-rules.js');
const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const out = path.resolve(here, '../..') + '/crates/tp-world/tests/data/step-rules/';
mkdirSync(out, { recursive: true });

const rules = {
  onStart(ctx) {
    ctx.emit({ kind: 'start', tick: ctx.tick, r: ctx.random() });
  },
  onAction(ctx, a) {
    ctx.emit({ kind: 'action', name: a.name, data: a.data, player: a.player, at: a.tick, tick: ctx.tick, r: ctx.random() });
    if (a.name === 'whisper') ctx.send(a.player, { kind: 'whispered', tick: ctx.tick, r: ctx.random() });
  },
  onStep(ctx) {
    ctx.emit({ kind: 'step', tick: ctx.tick, r: [ctx.random(), ctx.random(), ctx.random()] });
  },
};
// (the script: [tick, actions before its step: [name, data, player, tick]])
const long = 'x'.repeat(65);
const SCRIPT = [
  [0, []],
  [1, [['jump', { power: 2 }, '', 1], ['shoot', [1, 2, 3], 'p1', 1]]],
  [2, []],
  [40, [['late', null, '', 3], ['ahead', 7, 'p2', 99], ['none', 'x', 'p3', undefined], ['', 1, '', 40], [long, 1, '', 40], ['é'.repeat(64), 1, '', 40], ['whisper', 'hi', 'p4', 40]]],
  [41, Array.from({ length: 300 }, (_, i) => ['n' + i, i, '', 41])],
  [42, []],
];
const cases = [];
for (const scene of ['dunes', 'test-river']) {
  const d = await loadScene(scene, pathToFileURL(oracle + 'scenes/'));
  const world = buildWorld(d);
  const runner = new RulesRunner(world, rules, () => []);
  const steps = [];
  for (const [tick, actions] of SCRIPT) {
    world.tick = tick;
    for (const [name, data, player, t] of actions) runner.action(name, data, player, t);
    runner.step();
    steps.push({ tick, events: runner.take() ?? [], sent: runner.takeSent() ?? [] });
  }
  cases.push({ scene, seed: d.seed, steps });
  console.log(scene, 'seed', d.seed, 'events', steps.reduce((n, s) => n + s.events.length, 0));
}
writeFileSync(out + 'step-rules.json', JSON.stringify({ script: SCRIPT.map(([t, a]) => [t, a.map((x) => [x[0], x[1], x[2], x[3] ?? null])]), cases }));
