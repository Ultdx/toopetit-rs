// The oracle's part poses of test-modeles' humanoid (actors.ts:samplePose: its clips at times, roots and yaws): the port's golden.
//   node dump_poses.mjs <out.json>
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const root = 'C:/Development/Projects/test-voxel-engine/';
const { loadScene } = await import(pathToFileURL(root + 'src/engine/world/scene.js').href);
const { samplePose } = await import(pathToFileURL(root + 'src/engine/models/actors.js').href);
const d = await loadScene('test-modeles', pathToFileURL(root + 'scenes/'));
const data = d.models.find((m) => m.id === 'humain').data;
const cases = [];
const clips = data.skeleton.clips.map((c) => [c.name, c.duration]);
for (const [clip, duration] of clips)
  for (const time of [0, 0.137, 0.5, duration * 0.73, duration + 0.41, 3 * duration + 0.02])
    for (const [position, yaw] of [[[0, 0, 0], 0], [[1.5, 0.2, -2.25], 30], [[-3.1, 1.05, 4.7], 213.5]]) {
      const poses = samplePose(data, { clip, time, position, yaw });
      cases.push({ clip, time, position, yaw, poses });
    }
writeFileSync(process.argv[2], JSON.stringify({ clips, cases }));
console.log(`${cases.length} cases, ${clips.map((c) => c.join(' ')).join(', ')}`);
