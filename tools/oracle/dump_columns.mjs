// Streaming columns leftovers (Session 32): golden for `tp-scene` / `tp-world` (`columns_oracle.rs`).
// Each scenario runs in its own child process so the oracle's process-global palette stays clean.
// Dumps from the oracle (deterministic, simulated clock):
// 1. `shallowDeepen` (`caves`, 6 columns from column-depth.test.mjs):
//    full vs shallow extents, shallow column bricks, edit + `deepen` vs whole vs `ChunkJob.deeper`.
// 2. `streamShallow` (`caves`):
//    focus 60 m -> shallow; 4x update at 28 m -> still shallow; 4x update at 20 m -> deepened;
//    body pin -> whole; 2-player focus [60m, 20m] -> whole; crater reaching under shallow -> immediate deepen.
// 3. `unloading` (`dunes`, simulated clock):
//    4 s outside square + 2, immediate > 8 cols, 2 s pin release, 10 s while pinned neighbour within 3 cols,
//    12 s `keepCircuit` when restored from copy within `circuit` (10 s), shallow copy mismatch guard.
// 4. `farSince` (`dunes`, mock physics):
//    solver dormancy after > 240 ticks beyond physicsRadius + margin, and 600-tick `wokenAt` grace.
//
// Run from anywhere:
//   node tools/oracle/dump_columns.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const imp = (p) => import(pathToFileURL(oracle + p).href);
const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../..');
const outDir = resolve(repoRoot, 'crates/tp-world/tests/data/columns');

const CASES = ['shallowDeepen', 'streamShallow', 'unloading', 'farSince'];
const mode = process.argv[2];

if (!mode) {
  mkdirSync(outDir, { recursive: true });
  const runChild = (m) =>
    JSON.parse(
      execFileSync(process.execPath, [fileURLToPath(import.meta.url), m], {
        maxBuffer: 1 << 28,
        stdio: ['ignore', 'pipe', 'inherit'],
      }).toString(),
    );

  const result = {};
  for (const c of CASES) result[c] = runChild(c);
  const payload = JSON.stringify(result);
  const gz = gzipSync(Buffer.from(payload), { mtime: 0 });
  const outPath = resolve(outDir, 'columns-golden.json.gz');
  writeFileSync(outPath, gz);
  console.error(`wrote ${outPath} (${payload.length} B raw, ${gz.length} B gz)`);
  process.exit(0);
}

const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { copyColumn, fromCopy } = await imp('src/engine/chunk/terrain.js');
const { SparseVolume } = await imp('src/engine/voxel/volume.js');

const fnv = (cells) => {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < cells.length; i++) h = BigInt.asUintN(64, (h ^ BigInt(cells[i])) * 0x100000001b3n);
  return h.toString(16);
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

const CAVE_COLS = [
  [0, 0],
  [3, -2],
  [-5, 4],
  [7, 7],
  [-8, -3],
  [2, 9],
];

if (mode === 'shallowDeepen') {
  const d = await loadScene('caves');
  const wA = buildWorld(structuredClone(d));
  const wB = buildWorld(structuredClone(d));
  const tA = wA.terrain;
  const tB = wB.terrain;

  const columns = [];
  for (const [cx, cz] of CAVE_COLS) {
    const fullExtent = tA.job.extent(cx, cz, false);
    const shallowExtent = tA.job.extent(cx, cz, true);
    const rec = { cx, cz, fullExtent, shallowExtent, deepened: null };
    if (shallowExtent[0] > fullExtent[0]) {
      const [here] = tA.integrate(tA.job.generate(cx, cz, false, false, true));
      const [there] = tB.integrate(tB.job.generate(cx, cz, false, false, true));
      const shallowState = {
        yBase: here.yBase,
        height: here.dims[1],
        count: here.volume.count,
        bricks: volumeBricks(here.volume),
      };
      const editY = here.dims[1] - 40;
      for (const o of [here, there]) {
        o.setVoxel(10, editY, 12, 0);
        o.setVoxel(11, editY, 12, 0);
      }
      const grew = tA.deepen(here);
      const r = tB.job.deeper(cx, cz, there.yBase, there.dims[1]);
      if (!grew || !r || r.base !== here.yBase || r.height !== here.dims[1]) {
        throw new Error(`deeper mismatch on ${cx},${cz}`);
      }
      tB.reshape(
        there,
        r.base,
        r.height,
        SparseVolume.fromBricks([64, r.height, 64], [...r.volume.bricks], r.volume.count, [...r.volume.uniform]),
      );
      const hereBricks = volumeBricks(here.volume);
      const thereBricks = volumeBricks(there.volume);
      if (JSON.stringify(hereBricks) !== JSON.stringify(thereBricks)) {
        throw new Error(`worker deeper brick mismatch on ${cx},${cz}`);
      }
      rec.deepened = {
        shallow: shallowState,
        editY,
        yBase: here.yBase,
        height: here.dims[1],
        count: here.volume.count,
        editedBricks: [...here.editedBricks].sort((a, b) => a - b),
        deeperCraters: r.craters,
        bricks: hereBricks,
      };
    }
    columns.push(rec);
  }
  process.stdout.write(JSON.stringify({ scene: 'caves', columns }));
  process.exit(0);
}

if (mode === 'streamShallow') {
  const d = await loadScene('caves');
  const w = buildWorld(structuredClone(d));
  const t = w.terrain;
  let clockMs = 0;
  t.clock = () => clockMs;

  const eligible = CAVE_COLS.filter(([cx, cz]) => t.job.extent(cx, cz, true)[0] > t.job.extent(cx, cz, false)[0]);
  const [cx, cz] = eligible[eligible.length - 1];
  const key = `${cx}:${cz}`;
  const at = (m) => [t.origin[0] + (cx + 0.5) * 0.64 + m, 0, t.origin[2] + (cz + 0.5) * 0.64];
  const rides = new Set([key]);

  t.update([at(60)], new Set([key]), { rides });
  const o = t.loaded.get(key).object;
  const s1 = {
    shallow: !!o.shallow,
    yBase: o.yBase,
    askedShallow: t.askedShallow,
    askedWhole: t.askedWhole,
  };

  for (let k = 0; k < 4; k++) t.update([at(28)], new Set([key]), { rides });
  const s2 = { shallow: !!o.shallow, yBase: o.yBase, deepened: t.deepened };

  for (let k = 0; k < 4; k++) t.update([at(20)], new Set([key]), { rides });
  const s3 = { shallow: !!o.shallow, yBase: o.yBase, deepened: t.deepened };

  const k2 = `${cx + 1}:${cz}`;
  t.update([at(60)], new Set([key, k2]), { rides });
  const s4 = { key: k2, shallow: !!t.loaded.get(k2).object.shallow, yBase: t.loaded.get(k2).object.yBase };

  // Two focus points: one at 60 m, one at 20 m -> column must be loaded whole (not skipped by distance to one player).
  const [cx2, cz2] = eligible[0];
  const k3 = `${cx2}:${cz2}`;
  const at2 = (m) => [t.origin[0] + (cx2 + 0.5) * 0.64 + m, 0, t.origin[2] + (cz2 + 0.5) * 0.64];
  t.update([at2(60), at2(20)], new Set([k3]), { rides: new Set([k3]) });
  const s5 = { key: k3, shallow: !!t.loaded.get(k3).object.shallow, yBase: t.loaded.get(k3).object.yBase };

  // Crater under a shallow column: integrated column must deepen at once in place.
  const w2 = buildWorld(structuredClone(d));
  const t2 = w2.terrain;
  const [scx, scz] = eligible[0];
  const [fullY] = t2.job.extent(scx, scz, false);
  const [shalY] = t2.job.extent(scx, scz, true);
  // Add a crater reaching below shallow yBase + 16.
  const craterPt = [
    t2.origin[0] + (scx + 0.5) * 0.64,
    t2.origin[1] + (shalY + 5) * 0.01,
    t2.origin[2] + (scz + 0.5) * 0.64,
  ];
  t2.addCrater(craterPt, 0.25, 4);
  const [oc] = t2.integrate(t2.job.generate(scx, scz, false, false, true));
  const s6 = {
    cx: scx,
    cz: scz,
    craterPt,
    fullY,
    shalY,
    shallowAfterIntegrate: !!oc.shallow,
    yBaseAfterIntegrate: oc.yBase,
    deepened: t2.deepened,
  };

  process.stdout.write(JSON.stringify({ key, cx, cz, s1, s2, s3, s4, s5, s6 }));
  process.exit(0);
}

if (mode === 'unloading') {
  const d = await loadScene('dunes');
  const w = buildWorld(structuredClone(d));
  const t = w.terrain;
  let clockMs = 0;
  t.clock = () => clockMs;

  // Synchronous mock pool so ColumnCopy (`copies`, `leftAt`, `back`, `keepCircuit`) runs the exact oracle path.
  const flushMicrotasks = async () => {
    for (let i = 0; i < 6; i++) await Promise.resolve();
  };
  const mockPool = {
    failed: null,
    idle: () => true,
    generate: (cx, cz, _p, boxes, shallow, copies) => {
      const r = t.job.generate(cx, cz, true, boxes, shallow);
      if (copies) r.copy = copyColumn(r);
      return Promise.resolve(r);
    },
    decode: (c) => Promise.resolve(fromCopy(c)),
    deepen: (cx, cz, yBase, height) => {
      const r = t.job.deeper(cx, cz, yBase, height);
      if (!r) return Promise.resolve(null);
      return Promise.resolve({
        base: r.base,
        height: r.height,
        bricks: [...r.volume.bricks],
        uniform: [...r.volume.uniform],
        count: r.volume.count,
        craters: r.craters,
      });
    },
  };

  const sq0 = t.square([0, 0, 0], t.radius);
  t.update([[0, 0, 0]], new Set());
  const initCount = t.loaded.size;
  const probe = ['-10:0', '-8:0', '0:0', '8:0', '10:0'];

  // Case A: shift focus so -10:0 is beyond square+2 (4s delay) while staying within square+8.
  // Pick a shift of +3.84 m (6 columns): old sq0.x0 was -10; new x0 is -4 -> -4 - 2 = -6, -4 - 8 = -12.
  // So -10:0 is outside margin 2 (since -10 < -6) and inside margin 8 (-10 >= -12)!
  const pShift = [3.84, 0, 0];
  const sqShift = t.square(pShift, t.radius);
  clockMs = 1000;
  t.update([pShift], new Set());
  const aAt1000 = probe.map((k) => [k, t.loaded.has(k)]);
  clockMs = 5000; // elapsed = 4000 (not > 4000)
  t.update([pShift], new Set());
  const aAt5000 = probe.map((k) => [k, t.loaded.has(k)]);
  clockMs = 5001; // elapsed = 4001 (> 4000 -> unload!)
  const remA = t.update([pShift], new Set()).removed.filter((o) => o.column).map((o) => o.column.join(':')).sort();
  const aAt5001 = probe.map((k) => [k, t.loaded.has(k)]);

  // Case B: jump far away ([100, 0, 0]) -> every column outside square+8 unloads IMMEDIATELY at the same timestamp!
  const pFar = [100, 0, 0];
  const remB = t.update([pFar], new Set()).removed.filter((o) => o.column).length;
  const bRemainingOld = probe.map((k) => [k, t.loaded.has(k)]);

  // Case C: pinned columns release rules (2 s alone, 10 s when another pin is within 3 columns).
  // Use fresh columns (-20:0, -17:0, -16:0) never previously unloaded so `copy.back` is false.
  clockMs = 10000;
  t.update([pFar], new Set(['-20:0', '-17:0']));
  // Second update while pinned records `e.pinnedAt = 10000` on the now-loaded columns.
  t.update([pFar], new Set(['-20:0', '-17:0']));
  // Release -20:0 while -17:0 stays pinned (dx=3 <= 3 -> byPin true -> kept up to 10 s).
  t.update([pFar], new Set(['-17:0']));
  clockMs = 11999;
  t.update([pFar], new Set(['-17:0']));
  const c11999 = t.loaded.has('-20:0');
  clockMs = 15000;
  t.update([pFar], new Set(['-17:0']));
  const c15000 = t.loaded.has('-20:0');
  clockMs = 19999;
  t.update([pFar], new Set(['-17:0']));
  const c19999 = t.loaded.has('-20:0');
  clockMs = 20000; // 20000 - 10000 == 10000 (not < 10000 -> unloaded!)
  t.update([pFar], new Set(['-17:0']));
  const c20000 = t.loaded.has('-20:0');

  // Now test 2 s release with no neighbour within 3 cols (4 cols away doesn't count!), using fresh -30:0 & -26:0.
  clockMs = 21000;
  t.update([pFar], new Set(['-30:0', '-26:0']));
  t.update([pFar], new Set(['-30:0', '-26:0']));
  t.update([pFar], new Set(['-26:0']));
  clockMs = 22999; // 1999 < 2000 -> kept
  t.update([pFar], new Set(['-26:0']));
  const cAlone22999 = t.loaded.has('-30:0');
  clockMs = 23000; // 2000 not < 2000 -> unloaded!
  t.update([pFar], new Set(['-26:0']));
  const cAlone23000 = t.loaded.has('-30:0');

  // Case D: circuit column (taken back from copy within `circuit` = 10 s -> kept `keepCircuit` = 12 s)
  // + shallow copy mismatch guard.
  t.pool = mockPool;
  clockMs = 30000;
  t.update([pFar], new Set(['-50:0']), { rides: new Set(['-50:0']) });
  await flushMicrotasks();
  t.arrive();
  // One pinned update records `e.pinnedAt = 30000`.
  t.update([pFar], new Set(['-50:0']), { rides: new Set(['-50:0']) });
  const dLoaded1 = t.loaded.has('-50:0');
  const dShallow1 = !!t.loaded.get('-50:0')?.object.shallow;
  // Release -50:0 and let it unload after 2 s (at 32000).
  clockMs = 32000;
  t.update([pFar], new Set());
  const dUnloaded = !t.loaded.has('-50:0');
  const dInCopies = t.copies.has('-50:0');

  // Re-pin -50:0 at 36000 (age = 4000 < 10000 -> copy taken back with back=true) with same shallow=true.
  clockMs = 36000;
  t.update([pFar], new Set(['-50:0']), { rides: new Set(['-50:0']) });
  await flushMicrotasks();
  t.arrive();
  // One pinned update records `e.pinnedAt = 36000`.
  t.update([pFar], new Set(['-50:0']), { rides: new Set(['-50:0']) });
  const dReused = t.copyCounts[0];
  const dBackFlag = !!t.loaded.get('-50:0')?.copy?.back;

  // Release -50:0 at 36000 -> should stay until 36000 + 12000 = 48000!
  clockMs = 38500;
  t.update([pFar], new Set());
  const dAt38500 = t.loaded.has('-50:0');
  clockMs = 47999;
  t.update([pFar], new Set());
  const dAt47999 = t.loaded.has('-50:0');
  clockMs = 48000;
  t.update([pFar], new Set());
  const dAt48000 = t.loaded.has('-50:0');

  // Now -50:0 is back in `copies` with shallow=true. Request it as WHOLE (not in rides): copy must NOT be reused!
  const copiesBeforeMismatch = t.copyCounts[0];
  clockMs = 49000;
  t.update([pFar], new Set(['-50:0']));
  await flushMicrotasks();
  t.arrive();
  const dMismatchReused = t.copyCounts[0] - copiesBeforeMismatch;
  const dMismatchShallow = !!t.loaded.get('-50:0')?.object.shallow;
  t.pool = null;

  process.stdout.write(
    JSON.stringify({
      radius: t.radius,
      margin: t.margin,
      keepCircuit: t.keepCircuit,
      circuit: t.circuit,
      sq0,
      sqShift,
      initCount,
      probe,
      aAt1000,
      aAt5000,
      aAt5001,
      remACount: remA.length,
      remB,
      bRemainingOld,
      c11999,
      c15000,
      c19999,
      c20000,
      cAlone22999,
      cAlone23000,
      dLoaded1,
      dShallow1,
      dUnloaded,
      dInCopies,
      dReused,
      dBackFlag,
      dAt38500,
      dAt47999,
      dAt48000,
      dMismatchReused,
      dMismatchShallow,
    }),
  );
  process.exit(0);
}

if (mode === 'farSince') {
  const d = await loadScene('dunes');
  const w = buildWorld(structuredClone(d));
  const t = w.terrain;
  const dropped = [];
  const added = [];
  w.physics = {
    graphDirty: false,
    activeRegion: () => {},
    addObject: (o) => added.push([w.tick, o.id]),
    dropGroup: (o) => dropped.push([w.tick, o.id]),
  };
  w.tick = 0;
  w.stream([[0, 0, 0]], { all: true });
  // Ensure 0:0 is awake and record its initial wokenAt.
  const c00 = t.loaded.get('0:0').object;
  w.wake(c00);
  c00.dormant = false;
  c00.wokenAt = 100;

  // Move focus far enough that 0:0 is beyond physicsRadius + margin (6 + 1.5 = 7.5 m), while still inside keep-loaded window or pinned?
  // Wait: if we don't unload 0:0 (stay inside square+2? No, square radius is 6 m, square+2 reaches ~7.68 m; we can check physicsRegion directly!).
  // Use physicsRegion directly (which VoxelWorld.stream calls):
  const farPt = [9.0, 0, 0]; // distance to col 0:0 ([0..0.64]) is 9.0 - 0.64 = 8.36 > 7.5!
  const checks = [];
  // Grace test: wokenAt = 100, far starting at tick 100.
  for (const tick of [100, 340, 341, 699, 700]) {
    w.tick = tick;
    w.physicsRegion([farPt], new Set(), new Set());
    checks.push({ phase: 'grace', tick, dormant: !!c00.dormant, farSince: c00.farSince ?? null });
  }
  // Wake again at tick 700, wait until tick 1400 (past 600-tick grace), then test exact 240 vs 241 boundary.
  w.tick = 700;
  w.wake(c00);
  // Bring focus back at tick 1399 to clear farSince.
  w.tick = 1399;
  w.physicsRegion([[0, 0, 0]], new Set(), new Set());
  checks.push({ phase: 'near', tick: 1399, dormant: !!c00.dormant, farSince: c00.farSince ?? null });

  for (const tick of [1400, 1640, 1641]) {
    w.tick = tick;
    w.physicsRegion([farPt], new Set(), new Set());
    checks.push({ phase: '240tick', tick, dormant: !!c00.dormant, farSince: c00.farSince ?? null });
  }

  process.stdout.write(
    JSON.stringify({
      physicsRadius: t.physicsRadius,
      margin: t.margin,
      farPt,
      checks,
    }),
  );
  process.exit(0);
}
