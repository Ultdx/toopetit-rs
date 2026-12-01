// The oracle's `place/v1` (`placeObject`, phases 37.2 and 38): a parts prefab put down at a point, on the terrain's column there or on a
// named object, answered by the object it made (`report`), its free room checked against its own cells (`clear`, `shapeFree`), tried
// without placing anything (`dryRun`), refused (unknown matter, too large, the place taken). On `dunes` built without physics, its
// columns streamed around the points. Each command and its answer; the object made: its pose, dimensions, cells, what it rests on, its
// bricks (FNV-1a 64, `u<m>` a uniform one). The golden of the port's `place_oracle.rs`.
//   node tools/oracle/dump_place.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { WorldQueries } = await imp('src/engine/simulation/queries.js');
const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const out = path.resolve(here, '../..') + '/crates/tp-world/tests/data/place/';
mkdirSync(out, { recursive: true });
const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (const x of cells) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};

const d = await loadScene('dunes', pathToFileURL(oracle + 'scenes/'));
const world = buildWorld(d);
const cabin = world.objects.find((o) => o.id === 'cabin'),
  [clo, chi] = cabin.bounds();
// (open ground west of the barrels, and the cabin)
const points = [[-1.2, 0, 4.6], [-2.4, 0, 5.4], [(clo[0] + chi[0]) / 2, 0, (clo[2] + chi[2]) / 2]];
world.stream(points, { all: true, radius: 3 });
const q = new WorldQueries(world, { mirror: false });
const ground = (x, z) => q.groundAt(x, z, { bodies: false }).point;
const barrel = d.prefabs.barrel,
  big = { parts: [{ shape: 'box', size: [300, 10, 10], material: 'wood' }] };
const g1 = ground(-1.2, 4.6),
  g2 = ground(-2.4, 5.4);
const roof = [(clo[0] + chi[0]) / 2, chi[1] - 0.05, (clo[2] + chi[2]) / 2];
const COMMANDS = [
  { type: 'place', point: g1, prefab: barrel, report: true },
  { type: 'place', point: g2, prefab: barrel, yaw: 37, material: 'steel', name: 'Keg', report: true, clear: true },
  // (the first barrel's place again: taken)
  { type: 'place', point: g1, prefab: barrel, report: true, clear: true },
  { type: 'place', point: [g2[0] + 1.5, g2[1], g2[2]], prefab: barrel, yaw: 90, dryRun: true, clear: true },
  { type: 'place', point: g2, prefab: barrel, material: 'unobtainium', report: true },
  { type: 'place', point: g1, prefab: big, report: true },
  { type: 'place', point: roof, prefab: barrel, object: 'cabin', yaw: 15, report: true, light: { offset: [0.1, 0.5, 0.1], color: [1, 0.8, 0.5], radius: 2 } },
];
const ids = new Set(world.objects.map((o) => o.id));
const answers = [];
for (const c of COMMANDS) {
  const a = world.applyCommand(c);
  const made = world.objects.filter((o) => !ids.has(o.id));
  for (const o of made) ids.add(o.id);
  answers.push({
    answer: a,
    made: made.map((o) => {
      const v = o.volume,
        keys = [...v.bricks.keys(), ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k)].sort((x, y) => x - y);
      return {
        name: o.name,
        position: o.position,
        rotation: o.rotation,
        dims: o.dims,
        count: v.count,
        restsOn: o.restsOn === 'cabin' ? 'cabin' : o.restsOn ? 'terrain' : null,
        light: o.light ?? null,
        bricks: keys.map((k) => [k, v.uniformAt(k) ? 'u' + v.uniformAt(k) : fnv(v.cellsToRead(k))]),
      };
    }),
  });
}
const enc = (c) => ({ ...c, prefab: c.prefab === barrel ? 'barrel' : 'big' });
writeFileSync(out + 'place.json', JSON.stringify({ scene: 'dunes', points, big, commands: COMMANDS.map(enc), answers }));
console.log(answers.map((a) => JSON.stringify(a.answer) + ' made ' + a.made.length).join('\n'));
