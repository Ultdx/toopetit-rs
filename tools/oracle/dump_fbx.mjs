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
const { decodePng } = await imp('src/engine/models/png.js');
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

// Branches the generator has no option for, patched into its uncompressed output (one property each, the oracle reading the file
// it gets): a mirrored file (CoordAxisSign −1: faces turned round, the inside by their orientation), in metres, without
// pre-rotations; its clip's keys held (KeyAttrFlags with the constant bit: step channels).
const patch = (b, after, from, to) => {
  const s = Buffer.from(b), name = Buffer.from(after);
  let n = 0;
  for (let at = s.indexOf(name); at >= 0; at = s.indexOf(name, at + 1)) {
    const k = s.indexOf(Buffer.from(from), at);
    if (k < 0) break;
    Buffer.from(to).copy(s, k), n++;
  }
  if (!n) throw Error(`patch: ${after} not found`);
  return new Uint8Array(s);
};
const variants = {
  'm.fbx': patch(writeFbx(scene, { unit: 1, zUp: false, armature: false, preRotation: false, version: 7500, compress: false, pose: true }), 'CoordAxisSign', [0x49, 1, 0, 0, 0], [0x49, 0xff, 0xff, 0xff, 0xff]),
  'held.fbx': patch(writeFbx(scene, { geometry: false, animations: ['walk'], compress: false }), 'KeyAttrFlags', [0x08, 0x21, 0, 0], [0x0a, 0x21, 0, 0]),
};
for (const [name, b] of Object.entries(variants)) writeFileSync(port + `models/fbx/${name}`, b), (files[name] = b);
save('m', await modelData(files['m.fbx'], { id: 'm', url: 'm.fbx', clips: [{ name: 'walk', url: 'held.fbx' }] }, read));

// PNG: every colour type (grey, RGB, palette with and without tRNS, grey and alpha, RGBA, RGB with a tRNS it ignores), rows through
// the five filters, decoded by the oracle's decodePng.
const { deflateSync } = await import('node:zlib');
const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = crcTable[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (name, data) => {
  const b = Buffer.alloc(12 + data.length);
  b.writeUInt32BE(data.length, 0), b.write(name, 4, 'latin1'), Buffer.from(data).copy(b, 8);
  b.writeUInt32BE(crc(b.subarray(4, 8 + data.length)), 8 + data.length);
  return b;
};
const png = (w, h, type, extra = []) => {
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[type], stride = w * ch, raw = [];
  let s2 = 7 + type;
  const r = () => (s2 = (s2 * 1103515245 + 12345) >>> 0) >>> 24;
  const px = Array.from({ length: h }, () => Array.from({ length: stride }, () => (type === 3 ? r() % 6 : r())));
  for (let y = 0; y < h; y++) {
    const f = y % 5;
    raw.push(f);
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? px[y][x - ch] : 0, b = y ? px[y - 1][x] : 0, c = x >= ch && y ? px[y - 1][x - ch] : 0;
      const e = a + b - c, pa = Math.abs(e - a), pb = Math.abs(e - b), pc = Math.abs(e - c);
      const p = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f];
      raw.push((px[y][x] - p) & 255);
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0), ihdr.writeUInt32BE(h, 4), (ihdr[8] = 8), (ihdr[9] = type);
  return new Uint8Array(Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), ...extra.map(([n, d]) => chunk(n, d)), chunk('IDAT', deflateSync(Buffer.from(raw))), chunk('IEND', [])]));
};
const palette = ['PLTE', Array.from({ length: 18 }, (_, i) => (i * 47) & 255)];
const pngs = {
  'grey.png': png(7, 5, 0),
  'rgb.png': png(7, 5, 2),
  'palette.png': png(7, 5, 3, [palette]),
  'palette-trns.png': png(7, 5, 3, [palette, ['tRNS', [0, 128, 255, 7]]]),
  'grey-alpha.png': png(7, 5, 4),
  'rgba.png': png(7, 5, 6),
  'rgb-trns.png': png(7, 5, 2, [['tRNS', [0, 1, 0, 2, 0, 3]]]),
};
mkdirSync(port + 'models/png', { recursive: true });
const pngGolden = {};
for (const [name, b] of Object.entries(pngs)) {
  writeFileSync(port + `models/png/${name}`, b);
  const im = await decodePng(b);
  pngGolden[name] = { width: im.width, height: im.height, hash: fnv(im.data) };
}
writeFileSync(port + 'models/png.json', JSON.stringify(pngGolden, null, 1));
console.log(`${Object.keys(pngs).length} PNG files`);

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
