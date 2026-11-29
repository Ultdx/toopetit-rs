// The oracle's resolved models of a scene (loadScene → resolveModels → modelData), each written as a `voxel-model/1` file (gzipped):
// the port's goldens for its model loader.
//   node dump_models.mjs <scene> <scenes dir> <out dir>
import { gzipSync } from 'node:zlib';
import { writeFileSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [id, dir, out] = process.argv.slice(2);
const root = 'C:/Development/Projects/test-voxel-engine/';
const { loadScene } = await import(pathToFileURL(root + 'src/engine/world/scene.js').href);
const d = await loadScene(id, pathToFileURL(resolve(dir) + '/'));
mkdirSync(out, { recursive: true });
for (const m of d.models ?? []) {
  const file = { format: 'voxel-model/1', model: m.data };
  const json = JSON.stringify(file);
  const gz = gzipSync(json, { level: 9 });
  writeFileSync(join(out, `${id}-${m.id}.vox.json.gz`), gz);
  const s = m.data.stats;
  console.log(`${m.id}: dims ${m.data.dims}, ${m.data.parts.length} parts, ${s.cells} cells, ${m.data.palette.length} colours, clips ${(m.data.skeleton?.clips ?? []).map((c) => c.name)}; json ${(json.length / 1024).toFixed(0)} KB, gz ${(gz.length / 1024).toFixed(0)} KB, made in ${s.ms} ms`);
}
// the scene's palette entries and objects as resolved (the model's colours, the statue, the actors' parts)
const parts = (d.objects ?? []).filter((o) => o.generator?.type === 'model').map((o) => ({ id: o.id, generator: o.generator, dims: o.dims, material: o.material, mode: o.mode, position: o.position }));
writeFileSync(join(out, `${id}-resolved.json`), JSON.stringify({ palette: d.palette, objects: parts }, null, 1));
console.log(`${parts.length} objects of models, ${(d.palette ?? []).length} palette entries`);
