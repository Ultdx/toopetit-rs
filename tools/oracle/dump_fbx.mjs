// The oracle's FBX and JPEG goldens: its JPEG fixtures decoded (sizes and a hash of their RGBA), the inverse DCT's basis as V8 computes
// it; FBX files written by its test generator (redistributable) and their model data; Erika (Mixamo, local only: written to a
// git-ignored folder).
//   node tools/oracle/dump_fbx.mjs   (from the oracle's folder or anywhere: paths are absolute)
import { writeFileSync, mkdirSync, readFileSync, readdirSync, existsSync } from 'node:fs';
import { gzipSync, deflateSync } from 'node:zlib';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const port = fileURLToPath(new URL('../../crates/tp-scene/tests/data/', import.meta.url));
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { decodeJpeg } = await imp('src/engine/models/jpeg.js');
const { decodePng } = await imp('src/engine/models/png.js');
const { modelData } = await imp('src/engine/models/model.js');
const { samplePose } = await imp('src/engine/models/actors.js');
const { readFbxTree, arrayOf } = await imp('src/engine/models/fbx.js');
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
const save = (name, data, deterministic = false) => {
  const model = deterministic && data.stats ? { ...data, stats: { ...data.stats, ms: 0 } } : data;
  writeFileSync(port + `models/fbx/${name}.vox.json.gz`, gzipSync(JSON.stringify({ format: 'voxel-model/1', model }), { level: 9 }));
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

// ---- Extra FBX fixtures (Session 25): rigid mesh under bone, UVs by vertex, colours by index,
// non-XYZ Euler orders, pivots/offsets/post-rotations/geometric transforms.
// Built by editing trees produced by oracle's `writeFbx` / `writeTexturedBox` (and re-serializing with the same binary layout).
{
  const enc = new TextEncoder();
  const fbxNode = (name, props = [], children = []) => ({ name, props, children });
  const p70 = (entries) =>
    fbxNode(
      'Properties70',
      [],
      entries.map(([name, type, ...values]) =>
        fbxNode('P', [['S', name], ['S', type], ['S', ''], ['S', 'A'], ...values.map((v) => (Array.isArray(v) ? v : ['D', v]))]),
      ),
    );
  const fbxBytes = (roots, version = 7400, compress = true) => {
    const wide = version >= 7500;
    const prop = ([type, v]) => {
      if (type === 'S' || type === 'R') {
        const data = type === 'S' ? enc.encode(v) : v;
        const out = new Uint8Array(5 + data.length);
        out[0] = type.charCodeAt(0);
        new DataView(out.buffer).setUint32(1, data.length, true);
        out.set(data, 5);
        return out;
      }
      if ('dfilb'.includes(type)) {
        const typed =
          type === 'd'
            ? Float64Array.from(v)
            : type === 'f'
              ? Float32Array.from(v)
              : type === 'i'
                ? Int32Array.from(v)
                : type === 'l'
                  ? BigInt64Array.from(v, (x) => BigInt(x))
                  : Uint8Array.from(v);
        const raw = new Uint8Array(typed.buffer);
        const packed = compress && raw.length > 64 ? new Uint8Array(deflateSync(raw)) : raw;
        const out = new Uint8Array(13 + packed.length);
        const dv = new DataView(out.buffer);
        out[0] = type.charCodeAt(0);
        dv.setUint32(1, typed.length, true);
        dv.setUint32(5, packed === raw ? 0 : 1, true);
        dv.setUint32(9, packed.length, true);
        out.set(packed, 13);
        return out;
      }
      const size = { Y: 2, C: 1, I: 4, F: 4, D: 8, L: 8 }[type];
      const out = new Uint8Array(1 + size);
      const dv = new DataView(out.buffer);
      out[0] = type.charCodeAt(0);
      if (type === 'Y') dv.setInt16(1, v, true);
      else if (type === 'C') out[1] = v ? 1 : 0;
      else if (type === 'I') dv.setInt32(1, v, true);
      else if (type === 'F') dv.setFloat32(1, v, true);
      else if (type === 'D') dv.setFloat64(1, v, true);
      else dv.setBigInt64(1, BigInt(v), true);
      return out;
    };
    const head = wide ? 25 : 13;
    const record = (n, at) => {
      const name = enc.encode(n.name);
      const props = n.props.map(prop);
      const plen = props.reduce((t, p) => t + p.length, 0);
      const parts = [];
      let end = at + head + name.length + plen;
      for (const c of n.children) {
        const b = record(c, end);
        parts.push(b);
        end += b.length;
      }
      if (n.children.length) parts.push(new Uint8Array(head)), (end += head);
      const out = new Uint8Array(end - at);
      const dv = new DataView(out.buffer);
      if (wide) dv.setBigUint64(0, BigInt(end), true), dv.setBigUint64(8, BigInt(props.length), true), dv.setBigUint64(16, BigInt(plen), true);
      else dv.setUint32(0, end, true), dv.setUint32(4, props.length, true), dv.setUint32(8, plen, true);
      out[head - 1] = name.length;
      out.set(name, head);
      let o = head + name.length;
      for (const p of props) out.set(p, o), (o += p.length);
      for (const p of parts) out.set(p, o), (o += p.length);
      return out;
    };
    const chunks = [enc.encode('Kaydara FBX Binary  \0'), new Uint8Array([0x1a, 0]), new Uint8Array(new Uint32Array([version]).buffer)];
    let at = 27;
    for (const r of roots) {
      const b = record(r, at);
      chunks.push(b);
      at += b.length;
    }
    chunks.push(new Uint8Array(head + 160));
    const out = new Uint8Array(chunks.reduce((t, c) => t + c.length, 0));
    let o = 0;
    for (const c of chunks) out.set(c, o), (o += c.length);
    return out;
  };
  // Convert a tree parsed by oracle's `readFbxTree` back into typed properties ready for `fbxBytes`.
  const retype = async (n) => {
    const props = [];
    for (let i = 0; i < n.props.length; i++) {
      const v = n.props[i];
      if (v && typeof v === 'object' && v.kind === 'array') {
        const arr = await arrayOf(v);
        props.push([v.type, v.type === 'l' ? Array.from(arr, (x) => BigInt(Math.round(x))) : arr]);
      } else if (v instanceof Uint8Array) {
        props.push(['R', v]);
      } else if (typeof v === 'string') {
        props.push(['S', v]);
      } else if (typeof v === 'boolean') {
        props.push(['C', v]);
      } else if (typeof v === 'number') {
        // Preserve integer types on FBX header/connection/property fields where required.
        const isId = (n.name === 'C' && (i === 1 || i === 2)) || (i === 0 && ['Model', 'Geometry', 'Material', 'Texture', 'Video', 'Deformer', 'AnimationStack', 'AnimationLayer', 'AnimationCurveNode', 'AnimationCurve'].includes(n.name));
        const isInt =
          n.name === 'FBXVersion' ||
          (n.name.startsWith('LayerElement') && i === 0) ||
          (n.name === 'P' && i >= 4 && ['int', 'bool', 'enum'].includes(n.props[1]));
        const isLong = n.name === 'P' && i >= 4 && n.props[1] === 'KTime';
        props.push([isId || isLong ? 'L' : isInt ? 'I' : 'D', v]);
      }
    }
    const children = [];
    for (const c of n.children) children.push(await retype(c));
    return { name: n.name, props, children };
  };
  const loadEditable = async (bytes) => {
    const { version, nodes } = readFbxTree(bytes);
    const out = [];
    for (const n of nodes) out.push(await retype(n));
    return { version, nodes: out };
  };
  const setP70 = (modelNode, name, type, ...values) => {
    let p = modelNode.children.find((c) => c.name === 'Properties70');
    if (!p) {
      p = fbxNode('Properties70', [], []);
      modelNode.children.push(p);
    }
    const row = fbxNode('P', [['S', name], ['S', type], ['S', ''], ['S', 'A'], ...values.map((v) => (Array.isArray(v) ? v : ['D', v]))]);
    const idx = p.children.findIndex((c) => c.props[0]?.[1] === name);
    if (idx >= 0) p.children[idx] = row;
    else p.children.push(row);
  };
  const boxGeom = (lo, hi) => {
    const v = [];
    for (let c = 0; c < 8; c++) v.push(c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]);
    const quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    const polys = quads.flatMap((q) => q.map((p, i) => (i === 3 ? -p - 1 : p)));
    return { v, polys };
  };
  const oo = (a, b) => fbxNode('C', [['S', 'OO'], ['L', a], ['L', b]]);
  const op = (a, b, prop) => fbxNode('C', [['S', 'OP'], ['L', a], ['L', b], ['S', prop]]);

  // 1a. rigid-bone.fbx: humanoid from writeFbx + rigid hat under head bone (with Geometric* transform)
  // + rigid shield under an intermediate Null under foreArmL bone.
  {
    const { version, nodes } = await loadEditable(writeFbx(scene, { animations: ['walk'], version: 7400, compress: false }));
    const objs = nodes.find((n) => n.name === 'Objects').children;
    const conns = nodes.find((n) => n.name === 'Connections').children;
    const headId = objs.find((o) => o.name === 'Model' && String(o.props[1][1]).includes('head\0')).props[0][1];
    const armId = objs.find((o) => o.name === 'Model' && String(o.props[1][1]).includes('foreArmL\0')).props[0][1];
    const hat = boxGeom([-8, 0, -8], [8, 12, 8]);
    objs.push(
      fbxNode('Geometry', [['L', 9001], ['S', 'hat\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', hat.v]]),
        fbxNode('PolygonVertexIndex', [['i', hat.polys]]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 9002], ['S', 'hat\0\x01Model'], ['S', 'Mesh']], [
        p70([
          ['Lcl Translation', 'Lcl Translation', 0, 14, 0],
          ['Lcl Rotation', 'Lcl Rotation', 5, 15, -8],
          ['GeometricTranslation', 'Vector3D', 1, 2, -1],
          ['GeometricRotation', 'Vector3D', 8, -12, 6],
          ['GeometricScaling', 'Vector3D', 1.1, 0.9, 1.05],
        ]),
      ]),
      fbxNode('Material', [['L', 9003], ['S', 'hatMat\0\x01Material'], ['S', '']], [p70([['DiffuseColor', 'Color', 0.85, 0.15, 0.1]])]),
    );
    conns.push(oo(9002, headId), oo(9001, 9002), oo(9003, 9002));

    // Shield under intermediate Null under foreArmL
    const sh = boxGeom([-3, -12, -10], [3, 12, 10]);
    objs.push(
      fbxNode('Model', [['L', 9010], ['S', 'shieldMount\0\x01Model'], ['S', 'Null']], [p70([['Lcl Translation', 'Lcl Translation', 6, -8, 4], ['Lcl Rotation', 'Lcl Rotation', 0, 20, 10]])]),
      fbxNode('Geometry', [['L', 9011], ['S', 'shield\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', sh.v]]),
        fbxNode('PolygonVertexIndex', [['i', sh.polys]]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 9012], ['S', 'shield\0\x01Model'], ['S', 'Mesh']], [p70([['Lcl Translation', 'Lcl Translation', 2, 0, 0]])]),
      fbxNode('Material', [['L', 9013], ['S', 'shieldMat\0\x01Material'], ['S', '']], [p70([['DiffuseColor', 'Color', 0.15, 0.72, 0.25]])]),
    );
    conns.push(oo(9010, armId), oo(9012, 9010), oo(9011, 9012), oo(9013, 9012));

    files['rigid-bone.fbx'] = fbxBytes(nodes, version, true);
    writeFileSync(port + 'models/fbx/rigid-bone.fbx', files['rigid-bone.fbx']);
    save('rigid-bone', await modelData(files['rigid-bone.fbx'], { id: 'rigid-bone', url: 'rigid-bone.fbx' }, read), true);
  }

  // 1b. rigid-only.fbx: pure rigid-under-bone hierarchy (no Skin/Cluster deformers at all) + rotation clip.
  {
    const TICKS = 46186158000;
    const baseBox = boxGeom([-12, 0, -12], [12, 30, 12]);
    const armBox = boxGeom([-5, 0, -5], [5, 36, 5]);
    const keys = [0, 0.25, 0.5, 0.75, 1.0].map((t) => BigInt(Math.round(t * TICKS)));
    const objs = [
      fbxNode('Model', [['L', 100], ['S', 'baseBone\0\x01Model'], ['S', 'LimbNode']], [p70([['Lcl Translation', 'Lcl Translation', 0, 0, 0]])]),
      fbxNode('Model', [['L', 101], ['S', 'armBone\0\x01Model'], ['S', 'LimbNode']], [p70([['Lcl Translation', 'Lcl Translation', 0, 30, 0]])]),
      fbxNode('Geometry', [['L', 200], ['S', 'baseMesh\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', baseBox.v]]),
        fbxNode('PolygonVertexIndex', [['i', baseBox.polys]]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 201], ['S', 'baseMesh\0\x01Model'], ['S', 'Mesh']], [p70([])]),
      fbxNode('Material', [['L', 202], ['S', 'baseMat\0\x01Material'], ['S', '']], [p70([['DiffuseColor', 'Color', 0.2, 0.4, 0.85]])]),
      fbxNode('Geometry', [['L', 300], ['S', 'armMesh\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', armBox.v]]),
        fbxNode('PolygonVertexIndex', [['i', armBox.polys]]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 301], ['S', 'armMesh\0\x01Model'], ['S', 'Mesh']], [p70([['GeometricTranslation', 'Vector3D', 0, 2, 0]])]),
      fbxNode('Material', [['L', 302], ['S', 'armMat\0\x01Material'], ['S', '']], [p70([['DiffuseColor', 'Color', 0.9, 0.65, 0.1]])]),
      fbxNode('AnimationStack', [['L', 400], ['S', 'wave\0\x01AnimStack'], ['S', '']], [p70([['LocalStop', 'KTime', ['L', BigInt(TICKS)]]])]),
      fbxNode('AnimationLayer', [['L', 401], ['S', 'BaseLayer\0\x01AnimLayer'], ['S', '']]),
      fbxNode('AnimationCurveNode', [['L', 402], ['S', 'R\0\x01AnimCurveNode'], ['S', '']], [p70([['d|X', 'Number', 0], ['d|Y', 'Number', 0], ['d|Z', 'Number', 0]])]),
      fbxNode('AnimationCurve', [['L', 403], ['S', '\0\x01AnimCurve'], ['S', '']], [fbxNode('KeyTime', [['l', keys]]), fbxNode('KeyValueFloat', [['f', [0, 35, 0, -35, 0]]]), fbxNode('KeyAttrFlags', [['i', [0x2108]]]), fbxNode('KeyAttrRefCount', [['i', [5]]])]),
      fbxNode('AnimationCurve', [['L', 404], ['S', '\0\x01AnimCurve'], ['S', '']], [fbxNode('KeyTime', [['l', keys]]), fbxNode('KeyValueFloat', [['f', [0, 10, 20, 10, 0]]]), fbxNode('KeyAttrFlags', [['i', [0x2108]]]), fbxNode('KeyAttrRefCount', [['i', [5]]])]),
    ];
    const links = [
      oo(100, 0), oo(101, 100),
      oo(201, 100), oo(200, 201), oo(202, 201),
      oo(301, 101), oo(300, 301), oo(302, 301),
      oo(401, 400), oo(402, 401), op(402, 101, 'Lcl Rotation'), op(403, 402, 'd|Z'), op(404, 402, 'd|X'),
    ];
    const settings = fbxNode('GlobalSettings', [], [p70([['UpAxis', 'int', ['I', 1]], ['UpAxisSign', 'int', ['I', 1]], ['FrontAxis', 'int', ['I', 2]], ['FrontAxisSign', 'int', ['I', 1]], ['CoordAxis', 'int', ['I', 0]], ['CoordAxisSign', 'int', ['I', 1]], ['UnitScaleFactor', 'double', 1]])]);
    files['rigid-only.fbx'] = fbxBytes([fbxNode('FBXHeaderExtension', [], [fbxNode('FBXVersion', [['I', 7400]])]), settings, fbxNode('Objects', [], objs), fbxNode('Connections', [], links)], 7400, true);
    writeFileSync(port + 'models/fbx/rigid-only.fbx', files['rigid-only.fbx']);
    save('rigid-only', await modelData(files['rigid-only.fbx'], { id: 'rigid-only', url: 'rigid-only.fbx' }, read), true);
  }

  // 2a. uv-vertex.fbx: textured box with UVs mapped ByVertice (Direct) + a second UV set selected by currentUVSet
  // using ByControlPoint + IndexToDirect (UVIndex per vertex).
  {
    const { version, nodes } = await loadEditable(writeTexturedBox({ image: new Uint8Array(readFileSync(fixtures + 'halves.jpg')) }));
    const objs = nodes.find((n) => n.name === 'Objects').children;
    const geom = objs.find((o) => o.name === 'Geometry');
    const model = objs.find((o) => o.name === 'Model');
    // 8 vertices of [0..10]^3: vertices with y=0 (0,1,4,5) -> low v (0.15), vertices with y=10 (2,3,6,7) -> high v (0.85)
    const directUv = [0.2, 0.15, 0.8, 0.15, 0.2, 0.85, 0.8, 0.85, 0.2, 0.15, 0.8, 0.15, 0.2, 0.85, 0.8, 0.85];
    // Second UV set: ByControlPoint + IndexToDirect (indexed palette of 4 UV pairs, selected by currentUVSet = 'byVertIdx')
    const idxPalette = [0.1, 0.85, 0.9, 0.15, 0.5, 0.85, 0.5, 0.15];
    const uvIdx = [1, 3, 0, 2, 1, 3, 0, 2];
    geom.children = geom.children.filter((c) => c.name !== 'LayerElementUV');
    geom.children.push(
      fbxNode('LayerElementUV', [['I', 0]], [
        fbxNode('Name', [['S', 'directVert']]),
        fbxNode('MappingInformationType', [['S', 'ByVertice']]),
        fbxNode('ReferenceInformationType', [['S', 'Direct']]),
        fbxNode('UV', [['d', directUv]]),
      ]),
      fbxNode('LayerElementUV', [['I', 1]], [
        fbxNode('Name', [['S', 'byVertIdx']]),
        fbxNode('MappingInformationType', [['S', 'ByControlPoint']]),
        fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]),
        fbxNode('UV', [['d', idxPalette]]),
        fbxNode('UVIndex', [['i', uvIdx]]),
      ]),
    );
    setP70(model, 'currentUVSet', 'KString', ['S', 'byVertIdx']);
    files['uv-vertex.fbx'] = fbxBytes(nodes, version, true);
    writeFileSync(port + 'models/fbx/uv-vertex.fbx', files['uv-vertex.fbx']);
    save('uv-vertex', await modelData(files['uv-vertex.fbx'], { id: 'uv-vertex', url: 'uv-vertex.fbx' }, read), true);

    // Also test ByVertice + Direct alone (no currentUVSet -> first UV layer)
    const model2 = objs.find((o) => o.name === 'Model');
    const p = model2.children.find((c) => c.props[0]?.[1] === 'Properties70') ?? model2.children.find((c) => c.name === 'Properties70');
    p.children = p.children.filter((c) => c.props[0]?.[1] !== 'currentUVSet');
    files['uv-vertex-direct.fbx'] = fbxBytes(nodes, version, true);
    writeFileSync(port + 'models/fbx/uv-vertex-direct.fbx', files['uv-vertex-direct.fbx']);
    save('uv-vertex-direct', await modelData(files['uv-vertex-direct.fbx'], { id: 'uv-vertex-direct', url: 'uv-vertex-direct.fbx' }, read), true);
  }

  // 2b. col-index.fbx: two boxes in one scene — first has LayerElementColor ByPolygonVertex + IndexToDirect,
  // second has LayerElementColor ByVertice + IndexToDirect (distinct linear RGBA colours by index).
  {
    const b1 = boxGeom([0, 0, 0], [12, 12, 12]);
    const b2 = boxGeom([16, 0, 0], [28, 12, 12]);
    const colPalette = [
      0.9, 0.1, 0.1, 1.0, // 0: red
      0.1, 0.85, 0.15, 1.0, // 1: green
      0.1, 0.25, 0.9, 1.0, // 2: blue
      0.9, 0.8, 0.1, 1.0, // 3: yellow
      0.7, 0.15, 0.85, 1.0, // 4: purple
      0.15, 0.85, 0.85, 1.0, // 5: cyan
    ];
    // 6 quads × 4 corners = 24 corner indices (each face gets its own palette colour!)
    const cornerIdx = Array.from({ length: 24 }, (_, i) => Math.floor(i / 4));
    // 8 vertex indices (bottom 4 vertices -> red/green, top 4 vertices -> blue/yellow)
    const vertIdx = [0, 1, 2, 3, 0, 1, 2, 3];
    const objs = [
      fbxNode('Geometry', [['L', 500], ['S', 'byCorner\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', b1.v]]),
        fbxNode('PolygonVertexIndex', [['i', b1.polys]]),
        fbxNode('LayerElementColor', [['I', 0]], [
          fbxNode('MappingInformationType', [['S', 'ByPolygonVertex']]),
          fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]),
          fbxNode('Colors', [['d', colPalette]]),
          fbxNode('ColorIndex', [['i', cornerIdx]]),
        ]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 501], ['S', 'byCorner\0\x01Model'], ['S', 'Mesh']], [p70([])]),
      fbxNode('Geometry', [['L', 502], ['S', 'byVert\0\x01Geometry'], ['S', 'Mesh']], [
        fbxNode('Vertices', [['d', b2.v]]),
        fbxNode('PolygonVertexIndex', [['i', b2.polys]]),
        fbxNode('LayerElementColor', [['I', 0]], [
          fbxNode('MappingInformationType', [['S', 'ByVertice']]),
          fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]),
          fbxNode('Colors', [['d', colPalette]]),
          fbxNode('ColorIndex', [['i', vertIdx]]),
        ]),
        fbxNode('LayerElementMaterial', [['I', 0]], [fbxNode('MappingInformationType', [['S', 'AllSame']]), fbxNode('ReferenceInformationType', [['S', 'IndexToDirect']]), fbxNode('Materials', [['i', [0]]])]),
      ]),
      fbxNode('Model', [['L', 503], ['S', 'byVert\0\x01Model'], ['S', 'Mesh']], [p70([])]),
      fbxNode('Material', [['L', 504], ['S', 'white\0\x01Material'], ['S', '']], [p70([['DiffuseColor', 'Color', 1, 1, 1]])]),
    ];
    const links = [oo(501, 0), oo(500, 501), oo(504, 501), oo(503, 0), oo(502, 503), oo(504, 503)];
    const settings = fbxNode('GlobalSettings', [], [p70([['UpAxis', 'int', ['I', 1]], ['UnitScaleFactor', 'double', 1]])]);
    files['col-index.fbx'] = fbxBytes([fbxNode('FBXHeaderExtension', [], [fbxNode('FBXVersion', [['I', 7500]])]), settings, fbxNode('Objects', [], objs), fbxNode('Connections', [], links)], 7500, true);
    writeFileSync(port + 'models/fbx/col-index.fbx', files['col-index.fbx']);
    save('col-index', await modelData(files['col-index.fbx'], { id: 'col-index', url: 'col-index.fbx' }, read), true);
  }

  // 3. euler-orders.fbx: humanoid from writeFbx with all 5 non-XYZ RotationOrders (1=XZY, 2=YZX, 3=YXZ, 4=ZXY, 5=ZYX)
  // and 3-axis rotations across rest pose (PreRotation + Lcl Rotation) and walk animation curves.
  {
    const { version, nodes } = await loadEditable(writeFbx(scene, { animations: ['walk'], preRotation: true, version: 7400, compress: false }));
    const objs = nodes.find((n) => n.name === 'Objects').children;
    const boneOrders = [
      ['spine1', 1, [18, -27, 34], [12, 22, -16]], // XZY
      ['upperArmL', 2, [-23, 31, -19], [28, -14, 33]], // YZX
      ['foreArmL', 3, [29, -17, 41], [-22, 19, -25]], // YXZ
      ['upperArmR', 4, [-16, -33, 24], [17, 26, -31]], // ZXY
      ['upLegL', 5, [35, 19, -28], [-15, -24, 21]], // ZYX
    ];
    for (const [bname, ord, preR, lclR] of boneOrders) {
      const m = objs.find((o) => o.name === 'Model' && String(o.props[1][1]).includes(`${bname}\0`));
      setP70(m, 'RotationActive', 'bool', ['I', 1]);
      setP70(m, 'RotationOrder', 'enum', ['I', ord]);
      setP70(m, 'PreRotation', 'Vector3D', ...preR);
      setP70(m, 'Lcl Rotation', 'Lcl Rotation', ...lclR);
    }
    files['euler-orders.fbx'] = fbxBytes(nodes, version, true);
    writeFileSync(port + 'models/fbx/euler-orders.fbx', files['euler-orders.fbx']);
    save('euler-orders', await modelData(files['euler-orders.fbx'], { id: 'euler-orders', url: 'euler-orders.fbx' }, read), true);
  }

  // 4. pivots-geo.fbx: humanoid from writeFbx with RotationPivot, RotationOffset, PostRotation, ScalingPivot, ScalingOffset,
  // non-unit Lcl Scaling on bones (including `head` animated in Lcl Rotation only -> pivot generates a Translation channel!)
  // plus GeometricTranslation, GeometricRotation, GeometricScaling on the skinned mesh.
  {
    const { version, nodes } = await loadEditable(writeFbx(scene, { animations: ['idle', 'walk'], preRotation: true, version: 7500, compress: false }));
    const objs = nodes.find((n) => n.name === 'Objects').children;
    const byName = (name) => objs.find((o) => o.name === 'Model' && String(o.props[1][1]).includes(`${name}\0`));
    const hips = byName('hips');
    setP70(hips, 'RotationActive', 'bool', ['I', 1]);
    setP70(hips, 'RotationPivot', 'Vector3D', 3, -5, 2);
    setP70(hips, 'RotationOffset', 'Vector3D', -2, 4, 1.5);
    setP70(hips, 'PostRotation', 'Vector3D', 11, -17, 8);
    setP70(hips, 'ScalingPivot', 'Vector3D', 1.5, 2.5, -1);
    setP70(hips, 'ScalingOffset', 'Vector3D', -1, 1.5, 2);
    setP70(hips, 'Lcl Scaling', 'Lcl Scaling', 1.04, 0.96, 1.03);

    const spine1 = byName('spine1');
    setP70(spine1, 'RotationActive', 'bool', ['I', 1]);
    setP70(spine1, 'RotationOrder', 'enum', ['I', 3]); // YXZ combined with pivots + post-rotation!
    setP70(spine1, 'RotationPivot', 'Vector3D', -2, 6, -3);
    setP70(spine1, 'PostRotation', 'Vector3D', -14, 21, -9);

    // `head` is animated in `idle` via Lcl Rotation only (no Lcl Translation curve): RotationPivot + RotationOffset must synthesize a Translation track!
    const head = byName('head');
    setP70(head, 'RotationActive', 'bool', ['I', 1]);
    setP70(head, 'RotationPivot', 'Vector3D', 2.5, 4.0, -1.5);
    setP70(head, 'RotationOffset', 'Vector3D', -1.0, 2.0, 0.5);
    setP70(head, 'PostRotation', 'Vector3D', 7, -12, 15);

    const mesh = byName('corps');
    setP70(mesh, 'GeometricTranslation', 'Vector3D', 4, -6, 3);
    setP70(mesh, 'GeometricRotation', 'Vector3D', 10, -15, 20);
    setP70(mesh, 'GeometricScaling', 'Vector3D', 0.95, 1.05, 0.98);

    files['pivots-geo.fbx'] = fbxBytes(nodes, version, true);
    writeFileSync(port + 'models/fbx/pivots-geo.fbx', files['pivots-geo.fbx']);
    save('pivots-geo', await modelData(files['pivots-geo.fbx'], { id: 'pivots-geo', url: 'pivots-geo.fbx' }, read), true);
  }

  // Sample poses for all skeletal FBX fixtures across multiple timestamps to verify poses within 1e-5 m.
  const poseSamples = {};
  const poseTimes = [0, 0.15, 0.37, 0.62, 0.91];
  for (const [id, specObj] of [
    ['h', { id: 'h', url: 'h.fbx', clips: [{ name: 'walk', url: 'walk.fbx', inPlace: true }] }],
    ['rigid-bone', { id: 'rigid-bone', url: 'rigid-bone.fbx' }],
    ['rigid-only', { id: 'rigid-only', url: 'rigid-only.fbx' }],
    ['euler-orders', { id: 'euler-orders', url: 'euler-orders.fbx' }],
    ['pivots-geo', { id: 'pivots-geo', url: 'pivots-geo.fbx' }],
  ]) {
    const data = await modelData(files[specObj.url], specObj, read);
    const clipNames = data.skeleton.clips.map((c) => c.name);
    const clips = {};
    for (const cname of clipNames) {
      clips[cname] = poseTimes.map((t) => ({
        t,
        parts: samplePose(data, { clip: cname, time: t, position: [0, 0, 0], yaw: 0 }),
      }));
    }
    poseSamples[id] = { clips };
  }
  writeFileSync(port + 'models/fbx/poses.json', JSON.stringify(poseSamples));
  console.log('poses:', Object.keys(poseSamples).join(', '));
}

// PNG: every colour type (grey, RGB, palette with and without tRNS, grey and alpha, RGBA, RGB with a tRNS it ignores), rows through
// the five filters, decoded by the oracle's decodePng.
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
