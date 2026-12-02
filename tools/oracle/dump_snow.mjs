// Lying snow as matter (phase 32.4): golden for `tp-scene` / `tp-world` (`snow_oracle.rs`).
// Each scene runs in its own child process so the oracle's process-global palette stays clean.
// Dumps from the oracle (no physics, deterministic):
// 1. Generator parity across `dunes`, `mountains`, `test-sea`, `test-rules` at snow depths 0, 4, 10, 20:
//    column extents, full generated columns, `snowBricks`, and brick-tree nodes at levels 0, 2, 4
//    (testing `snowShare`, `steep.snow`, `snow.floor`, `holed` over caves/overhangs, `thinTop`, `surely`).
// 2. World `stepSnow`, `mergeSnow`, `fitUp` over steps:
//    - `dunes` loaded around spawn: snow rises to 12 cm -> one brick edited with stone -> rises to 25 cm
//      (edited brick keeps stone & gets snow in air; generated bricks stay unedited) -> melts back to 0 cm;
//    - `test-sea` across the shoreline (`snow.floor` from `water.sea.level`): snow on land, none under sea;
//    - `caves` over a cave mouth (`holed`): snow on solid ground, no sheet hanging over holes.
//
// Run from anywhere:
//   node tools/oracle/dump_snow.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../..');
const outDir = resolve(repoRoot, 'crates/tp-world/tests/data/snow');

const GEN_CASES = [
  { scene: 'dunes', cols: [[0, 0], [3, 2], [-13, 16]], depths: [0, 4, 10, 20], nodeAt: [0, 0] },
  { scene: 'mountains', cols: [[0, 0], [5, 3], [-4, 6]], depths: [0, 10], nodeAt: [3.2, 1.92] },
  { scene: 'test-sea', cols: [[0, 0], [3, 0], [-6, 0]], depths: [0, 10], nodeAt: [2.0, 0.0] },
  { scene: 'test-rules', cols: [[0, 0], [4, 2]], depths: [0, 10], nodeAt: [0.0, 0.0] },
];

const WORLD_CASES = ['dunes-rise-edit-melt', 'test-sea-shoreline', 'caves-snow'];

const mode = process.argv[2];
const target = process.argv[3];

if (!mode) {
  mkdirSync(outDir, { recursive: true });
  const runChild = (m, t) =>
    JSON.parse(
      execFileSync(process.execPath, [fileURLToPath(import.meta.url), m, t], {
        maxBuffer: 1 << 28,
        stdio: ['ignore', 'pipe', 'inherit'],
      }).toString(),
    );

  const gen = GEN_CASES.map((c) => runChild('gen', c.scene));
  const world = WORLD_CASES.map((name) => runChild('world', name));
  const payload = JSON.stringify({ snowMatter: gen[0].snowMatter, gen, world });
  const gz = gzipSync(Buffer.from(payload), { mtime: 0 });
  const outPath = resolve(outDir, 'snow-golden.json.gz');
  writeFileSync(outPath, gz);
  console.error(`wrote ${outPath} (${payload.length} B raw, ${gz.length} B gz)`);
  process.exit(0);
}

const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { SparseVolume } = await imp('src/engine/voxel/volume.js');
const { materialIndex } = await imp('src/engine/voxel/materials.js');

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < cells.length; i++) h = BigInt.asUintN(64, (h ^ BigInt(cells[i])) * 0x100000001b3n);
  return h.toString(16);
};

const brickSig = (cells) => {
  const first = cells[0];
  if (first !== 0) {
    let all = true;
    for (let i = 1; i < 4096; i++) {
      if (cells[i] !== first) {
        all = false;
        break;
      }
    }
    if (all) return 'u' + first;
  }
  return fnv(cells);
};

const volumeBricks = (v) => {
  const keys = [
    ...v.bricks.keys(),
    ...[...(v.uniform ?? new Map())].filter(([, m]) => m).map(([k]) => k),
  ].sort((a, b) => a - b);
  return keys.map((k) => {
    const u = v.uniformAt(k);
    return [k, u ? 'u' + u : fnv(v.cellsToRead(k))];
  });
};

const snowBricksSig = (list) =>
  list
    .slice()
    .sort((a, b) => a[0] - b[0])
    .map(([k, cells]) => {
      let any = false;
      for (let i = 0; i < 4096; i++) {
        if (cells[i] !== 0) {
          any = true;
          break;
        }
      }
      return [k, any ? brickSig(cells) : 'u0'];
    });

const colState = (o) => ({
  cx: o.column[0],
  cz: o.column[1],
  yBase: o.yBase ?? 0,
  height: o.dims[1],
  snow: o.snow ?? null,
  editedBricks: [...o.editedBricks].sort((a, b) => a - b),
  count: o.materialize().count,
  bricks: volumeBricks(o.materialize()),
});

const stepSnowAll = (w, want) => {
  let guard = 0;
  while (guard < 5000) {
    w.stepSnow();
    guard++;
    const allDone =
      w.terrain.job.snow.depth === want &&
      [...w.terrain.loaded.values()].every((e) => !e.object.column || e.object.snow === want);
    if (allDone) break;
  }
  if (guard >= 5000) throw Error(`stepSnow did not converge to ${want}`);
  return guard;
};

if (mode === 'gen') {
  const cfg = GEN_CASES.find((c) => c.scene === target);
  if (!cfg) throw Error('unknown gen scene ' + target);
  const d = await loadScene(cfg.scene, pathToFileURL(oracle + 'scenes/'));
  const w = buildWorld(d);
  const job = w.terrain.job;
  const o = d.terrain.origin ?? [0, 0, 0];
  const snowFloor = Number.isFinite(job.snow.floor) ? job.snow.floor : null;
  const depthsOut = [];

  for (const depth of cfg.depths) {
    job.snowWas = Math.max(job.snowWas, job.snow.depth);
    job.snow.depth = depth;

    const columns = [];
    for (const [cx, cz] of cfg.cols) {
      const [yBase, height] = job.extent(cx, cz);
      const g = job.generator(cx, cz, [yBase, height]);
      const v = SparseVolume.fromGenerator([64, height, 64], g, g.classify ?? null, g.fill ?? null);
      const sb = job.snowBricks(cx, cz, yBase, height);
      columns.push({
        cx,
        cz,
        yBase,
        height,
        count: v.count,
        bricks: volumeBricks(v),
        snowBricks: snowBricksSig(sb),
      });
    }

    const wx = cfg.nodeAt[0];
    const wz = cfg.nodeAt[1];
    const hM = job.pristineHeight(wx, wz) ?? o[1] + 2.0;
    const vx = Math.floor((wx - o[0]) * 100);
    const vy = Math.floor((hM - o[1]) * 100);
    const vz = Math.floor((wz - o[2]) * 100);
    const nodeList = [];
    for (const k of [0, 2, 4]) {
      const step = 16 << k;
      const bx = Math.floor(vx / step);
      const by = Math.floor(vy / step);
      const bz = Math.floor(vz / step);
      for (const dy of [-1, 0, 1]) {
        if (by + dy >= 0) nodeList.push(k, bx, by + dy, bz);
      }
    }
    const r = job.nodes(new Int32Array(nodeList), true);
    const nodes = [];
    for (let i = 0; i < nodeList.length / 4; i++) {
      const wi = r.which.indexOf(i);
      const cells = wi >= 0 ? r.cells.subarray(wi * 4096, wi * 4096 + 4096) : null;
      nodes.push({
        k: nodeList[4 * i],
        b: [nodeList[4 * i + 1], nodeList[4 * i + 2], nodeList[4 * i + 3]],
        kind: r.kind[i],
        open: r.open[i],
        sig: cells ? brickSig(cells) : 'u' + Math.max(0, r.kind[i]),
      });
    }

    depthsOut.push({ depth, snowWas: job.snowWas, columns, nodes });
  }
  console.error(`gen ${cfg.scene}: floor=${snowFloor}, depths=${cfg.depths.join(',')}`);
  console.log(JSON.stringify({ scene: cfg.scene, snowFloor, snowMatter: job.snow.matter, depths: depthsOut }));
  process.exit(0);
}

if (mode === 'world') {
  if (target === 'dunes-rise-edit-melt') {
    const d = await loadScene('dunes', pathToFileURL(oracle + 'scenes/'));
    const w = buildWorld(d);
    const focus = [0.5, 1.0, 0.5];
    w.stream([focus], { all: true, radius: 1 });
    const cols = [...w.terrain.loaded.values()]
      .map((e) => e.object)
      .filter((o) => o.column)
      .sort((a, b) => a.column[0] - b.column[0] || a.column[1] - b.column[1]);
    const colCoords = cols.map((c) => c.column);

    w.tick = 60;
    w.applyCommand({ type: 'weather/v1', event: { lying: 12 } });
    w.tick = 600;
    const steps12 = stepSnowAll(w, 12);
    const snap12 = cols.map(colState);

    const col0 = cols[0];
    const tv = col0.materialize();
    let editKey = null;
    for (let by = (col0.dims[1] >> 4) - 1; by >= 0; by--) {
      const k = 0 | (by << 10) | (0 << 20);
      if (tv.bricks.has(k)) {
        editKey = k;
        break;
      }
    }
    if (editKey === null) throw Error('no detailed surface brick in dunes col 0');
    const stone = materialIndex('stone');
    const editedData = tv.brickData(editKey);
    editedData.fill(stone, 0, 256);
    col0.writeBricks([[editKey, editedData]]);

    w.tick = 600;
    w.applyCommand({ type: 'weather/v1', clear: true, event: { lying: 25 } });
    w.tick = 1200;
    const steps25 = stepSnowAll(w, 25);
    const snap25 = cols.map(colState);

    w.tick = 1200;
    w.applyCommand({ type: 'weather/v1', clear: true, event: { lying: 0 } });
    w.tick = 1800;
    const steps0 = stepSnowAll(w, 0);
    const snap0 = cols.map(colState);

    console.error(`world dunes-rise-edit-melt: ${cols.length} cols, editKey=${editKey}, stages=${steps12}/${steps25}/${steps0}`);
    console.log(
      JSON.stringify({
        name: 'dunes-rise-edit-melt',
        scene: 'dunes',
        cols: colCoords,
        editCol: col0.column,
        editKey,
        editMaterial: stone,
        stages: [
          { label: 'lying-12', cmdTick: 60, evalTick: 600, depth: 12, steps: steps12, columns: snap12 },
          { label: 'lying-25-after-edit', cmdTick: 600, evalTick: 1200, depth: 25, steps: steps25, columns: snap25 },
          { label: 'melted-0', cmdTick: 1200, evalTick: 1800, depth: 0, steps: steps0, columns: snap0 },
        ],
      }),
    );
    process.exit(0);
  }

  if (target === 'test-sea-shoreline') {
    const d = await loadScene('test-sea', pathToFileURL(oracle + 'scenes/'));
    const w = buildWorld(d);
    w.stream([[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0]], { all: true, radius: 0.7 });
    const cols = [...w.terrain.loaded.values()]
      .map((e) => e.object)
      .filter((o) => o.column)
      .sort((a, b) => a.column[0] - b.column[0] || a.column[1] - b.column[1]);
    w.tick = 60;
    w.applyCommand({ type: 'weather/v1', event: { lying: 10 } });
    w.tick = 600;
    const steps10 = stepSnowAll(w, 10);
    const snap10 = cols.map(colState);
    // Also test deeper snow triggering fitUp on block-based columns
    w.tick = 600;
    w.applyCommand({ type: 'weather/v1', clear: true, event: { lying: 60 } });
    w.tick = 1200;
    const steps60 = stepSnowAll(w, 60);
    const snap60 = cols.map(colState);
    console.error(`world test-sea-shoreline: ${cols.length} cols, floor=${w.terrain.job.snow.floor}, heights=${cols.map((c) => c.dims[1]).join(',')}`);
    console.log(
      JSON.stringify({
        name: 'test-sea-shoreline',
        scene: 'test-sea',
        snowFloor: w.terrain.job.snow.floor,
        cols: cols.map((c) => c.column),
        stages: [
          { label: 'lying-10', cmdTick: 60, evalTick: 600, depth: 10, steps: steps10, columns: snap10 },
          { label: 'lying-60-fitup', cmdTick: 600, evalTick: 1200, depth: 60, steps: steps60, columns: snap60 },
        ],
      }),
    );
    process.exit(0);
  }

  if (target === 'caves-snow') {
    const d = await loadScene('caves', pathToFileURL(oracle + 'scenes/'));
    const w = buildWorld(d);
    const v = d.views?.[0]?.target ?? [0, 2, 0];
    w.stream([[v[0], v[1], v[2]]], { all: true, radius: 1 });
    const cols = [...w.terrain.loaded.values()]
      .map((e) => e.object)
      .filter((o) => o.column)
      .sort((a, b) => a.column[0] - b.column[0] || a.column[1] - b.column[1]);
    w.tick = 60;
    w.applyCommand({ type: 'weather/v1', event: { lying: 10 } });
    w.tick = 600;
    const steps10 = stepSnowAll(w, 10);
    console.error(`world caves-snow: ${cols.length} cols`);
    console.log(
      JSON.stringify({
        name: 'caves-snow',
        scene: 'caves',
        cols: cols.map((c) => c.column),
        stages: [{ label: 'lying-10', cmdTick: 60, evalTick: 600, depth: 10, steps: steps10, columns: cols.map(colState) }],
      }),
    );
    process.exit(0);
  }

  throw Error('unknown world target ' + target);
}
