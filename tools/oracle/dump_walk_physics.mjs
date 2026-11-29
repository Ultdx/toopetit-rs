// The oracle's test-modeles walked with physics (initializePhysics: each walking actor on its body): the walker's root every 30 steps.
import { pathToFileURL } from 'node:url';

const root = 'C:/Development/Projects/test-voxel-engine/';
const { loadScene, buildWorld } = await import(pathToFileURL(root + 'src/engine/world/scene.js').href);
const { initializePhysics } = await import(pathToFileURL(root + 'src/adapters/rapier/physics-world.js').href);
const d = await loadScene('test-modeles', pathToFileURL(root + 'scenes/'));
const w = buildWorld(d), p = await initializePhysics(w);
for (let i = 1; i <= 480; i++) {
  await p.step(1 / 60);
  if (i % 30) continue;
  console.log(i, w.actors.list.map((a) => `${a.id} (${a.p.map((v) => v.toFixed(2)).join(', ')}) yaw ${a.yaw.toFixed(0)}`).join(' | '));
}
p.dispose();
