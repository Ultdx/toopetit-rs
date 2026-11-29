// The oracle's actors of test-modeles walked without physics (buildWorld without Rapier: no walking body, a path walked straight at
// its pace), 240 steps: each actor's root, yaw, clip time and parts' poses every 20 steps. The port's golden for its scene actors.
//   node dump_walk.mjs <out.json>
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const root = 'C:/Development/Projects/test-voxel-engine/';
const { loadScene, buildWorld } = await import(pathToFileURL(root + 'src/engine/world/scene.js').href);
const d = await loadScene('test-modeles', pathToFileURL(root + 'scenes/'));
const w = buildWorld(structuredClone(d));
const frames = [];
for (let i = 1; i <= 240; i++) {
  w.machines.advance(1 / 60);
  w.tick++;
  if (i % 20) continue;
  frames.push({
    step: i,
    actors: w.actors.list.map((a) => ({ id: a.id, p: [...a.p], yaw: a.yaw, time: a.time, leg: a.leg, poses: a.poses.map((x) => ({ p: [...x.p], q: [...x.q] })) })),
  });
}
writeFileSync(process.argv[2], JSON.stringify({ frames }));
console.log(`${frames.length} frames of ${w.actors.list.length} actors`);
