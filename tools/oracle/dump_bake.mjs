// The oracle's models baked off line (`scripts/bake-model.mjs`, `voxel-model/1`), its own script run as a game runs it, one case per
// flag: defaults; clips from another file taken in place and from the model's own, anchors, colour groups by parts, an interior, clips
// compressed, fewer colours, fewer cells a part; an FBX at another scale and cell on other matters; a textured box with a mask of two
// groups. The inputs are generated files only (the oracle's `humanoid.glb`, the FBX files of its test generator already in the port's
// test data, a mask written here): never Mixamo's. Each case's file kept as the oracle writes it (gzipped), with its arguments, in
// `crates/tp-scene/tests/data/bake/` (`cases.json`); the port's `bake_oracle.rs` bakes the same and compares the JSON as values (the
// stats' `ms`, a time, left out).
//   node tools/oracle/dump_bake.mjs
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const port = 'C:/Development/Projects/toopetit-rs/';
const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const root = path.resolve(here, '../..') + '/';
const { writePng } = await import(pathToFileURL(oracle + 'tests/model-assets.mjs').href);
const out = root + 'crates/tp-scene/tests/data/bake/';
mkdirSync(out, { recursive: true });

// (the mask: 8 × 8, its top half red, its bottom half blue; the box's texture `halves.jpg` is split the other way)
const rgba = new Uint8Array(8 * 8 * 4);
for (let y = 0; y < 8; y++)
  for (let x = 0; x < 8; x++) rgba.set(y < 4 ? [255, 0, 0, 255] : [0, 0, 255, 255], 4 * (x + 8 * y));
writeFileSync(out + 'mask.png', writePng(8, 8, rgba));

// (the inputs side by side in a folder of their own: a clip's file and the mask are read beside the model)
const dir = mkdtempSync(path.join(tmpdir(), 'tp-bake-'));
copyFileSync(oracle + 'scenes/models/humanoid.glb', path.join(dir, 'humanoid.glb'));
for (const f of ['h.fbx', 'walk.fbx', 'box.fbx']) copyFileSync(root + 'crates/tp-scene/tests/data/models/fbx/' + f, path.join(dir, f));
copyFileSync(out + 'mask.png', path.join(dir, 'mask.png'));

const CASES = [
  ['human', 'humanoid.glb', ['--id=human']],
  [
    'human-rich',
    'humanoid.glb',
    [
      '--id=human-rich',
      '--clips=walk=walk.fbx:inPlace,idle',
      '--anchors=hat:spine1:0,0.18,0;grip:foreArmR:0.02,0,0.05',
      '--groups=skin:foreArmL,foreArmR,upperArmL,upperArmR;cloth:*',
      '--interior=0.42,0.03,0.02',
      '--compress=0.5,1',
      '--min-cells=32',
      '--colors=12',
    ],
  ],
  ['h-fbx', 'h.fbx', ['--id=h-fbx', '--clips=walk=walk.fbx:inPlace', '--scale=1.5', '--cell=0.02', '--matter=wood', '--interior=0.5,0.4,0.3:stone:3']],
  ['box-mask', 'box.fbx', ['--id=box-mask', '--mask=mask.png:red=#ff0000,blue=#0000ff', '--colors=6']],
];
const cases = [];
for (const [name, model, args] of CASES) {
  const file = out + name + '.vox.json.gz';
  const said = execFileSync(process.execPath, [oracle + 'scripts/bake-model.mjs', path.join(dir, model), ...args, '--out=' + file], { encoding: 'utf8' });
  cases.push({ name, model, args });
  console.log(name, said.trim());
}
writeFileSync(out + 'cases.json', JSON.stringify({ cases }, null, 1) + '\n');
// (the port's test reads the inputs from where they are kept: the oracle's humanoid, the FBX files of the port's test data)
console.log('inputs:', JSON.stringify({ 'humanoid.glb': oracle + 'scenes/models/humanoid.glb', fbx: port + 'crates/tp-scene/tests/data/models/fbx/' }));
