// The oracle's FBX and JPEG goldens: its JPEG fixtures decoded (sizes and a hash of their RGBA), the inverse DCT's basis as V8 computes
// it; FBX files written by its test generator (redistributable) and their model data; Erika (Mixamo, local only: written to a
// git-ignored folder).
//   node tools/oracle/dump_fbx.mjs   (from the oracle's folder or anywhere: paths are absolute)
import { writeFileSync, mkdirSync, readFileSync, readdirSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const port = 'C:/Development/Projects/toopetit-rs/crates/tp-scene/tests/data/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { decodeJpeg } = await imp('src/engine/models/jpeg.js');
const { modelData } = await imp('src/engine/models/model.js');
const { writeFbx, humanoidScene, writeTexturedBox, writePng } = await imp('tests/model-assets.mjs');

// FNV-1a 64 of bytes, as hex.
const fnv = (b) => {
  let h = 0xcbf29ce484222325n;
  for (const x of b) h = BigInt.asUintN(64, (h ^ BigInt(x)) * 0x100000001b3n);
  return h.toString(16);
};
const bits = (x) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16);
};

// JPEG
const fixtures = oracle + 'tests/fixtures/jpeg/';
const jpeg = {};
for (const f of readdirSync(fixtures).filter((f) => f.endsWith('.jpg'))) {
  const im = decodeJpeg(new Uint8Array(readFileSync(fixtures + f)));
  jpeg[f] = { width: im.width, height: im.height, hash: fnv(im.data) };
}
const idct = Array.from({ length: 64 }, (_, i) => {
  const x = i >> 3, u = i & 7;
  return bits(((u ? 1 : Math.SQRT1_2) * Math.cos(((2 * x + 1) * u * Math.PI) / 16)) / 2);
});
mkdirSync(port + 'models/fbx', { recursive: true });
writeFileSync(port + 'models/jpeg.json', JSON.stringify({ jpeg, idct }, null, 1));
console.log(`${Object.keys(jpeg).length} JPEG fixtures`);

// FBX written by the oracle's test generator
const save = (name, data) => {
  writeFileSync(port + `models/fbx/${name}.vox.json.gz`, gzipSync(JSON.stringify({ format: 'voxel-model/1', model: data }), { level: 9 }));
  console.log(`${name}: ${data.parts.length} parts, ${data.stats.cells} cells, ${data.palette.length} colours, ${data.stats.triangles} triangles`);
};
const scene = humanoidScene();
const files = {
  'h.fbx': writeFbx(scene, { pose: true }),
  'walk.fbx': writeFbx(scene, { geometry: false, animations: ['walk'], namespace: 'rig2:', drift: [0, 0, 0.8], version: 7500, zUp: false, armature: false }),
  'box.fbx': writeTexturedBox({ image: new Uint8Array(readFileSync(fixtures + 'halves.jpg')) }),
  'card.fbx': writeTexturedBox({ image: new Uint8Array(readFileSync(fixtures + 'halves.jpg')), card: true, cardImage: writePng(4, 4, new Uint8Array(64)) }),
  'share.fbx': writeTexturedBox({ image: new Uint8Array(readFileSync(fixtures + 'halves.jpg')), video: false, share: true }),
};
for (const [name, b] of Object.entries(files)) writeFileSync(port + `models/fbx/${name}`, b);
const read = async (p) => files[p];
save('h', await modelData(files['h.fbx'], { id: 'h', url: 'h.fbx', clips: [{ name: 'walk', url: 'walk.fbx', inPlace: true }] }, read));
for (const n of ['box', 'card', 'share']) save(n, await modelData(files[`${n}.fbx`], { id: n, url: `${n}.fbx` }, read));

// Erika (Mixamo): local only
const mixamo = oracle + 'examples/demo-game-toopetitcraft/scenes/';
if (existsSync(mixamo + 'models/local/erika-archer.fbx')) {
  const d = JSON.parse(readFileSync(mixamo + 'demo.json', 'utf8'));
  const spec = d.models.find((m) => m.id === 'erika');
  const t = performance.now();
  const data = await modelData(new Uint8Array(readFileSync(mixamo + spec.url)), spec, async (p) => new Uint8Array(readFileSync(mixamo + p)));
  mkdirSync(port + 'local', { recursive: true });
  writeFileSync(port + 'local/erika.vox.json.gz', gzipSync(JSON.stringify({ format: 'voxel-model/1', model: data }), { level: 9 }));
  writeFileSync(port + 'local/erika-spec.json', JSON.stringify(spec));
  console.log(`erika: ${data.parts.length} parts, ${data.stats.cells} cells, ${data.palette.length} colours, made in ${(performance.now() - t).toFixed(0)} ms`);
}
