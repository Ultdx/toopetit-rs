// The oracle's water leftovers (`water-thread.ts:setLava`, `shallow.ts:setting`, `WaterSurface.levelOver`,
// `voxel-world.ts:setRock`, deferred setup at first step, ground traces vs command edit boxes):
// writes deterministic JSON to `crates/tp-world/tests/data/water-rest.json` for `water_rest_oracle.rs`.
//   node tools/oracle/dump_water_rest.mjs [out.json]
import { writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-world/tests/data/water-rest.json', import.meta.url));
const imp = (p) => import(pathToFileURL(oracle + p).href);
const { loadScene, buildWorld } = await imp('src/engine/world/scene.js');
const { WaterSurface } = await imp('src/engine/physics/shallow.js');
const { brickKey } = await imp('src/engine/voxel/volume.js');
const tileKey = (tx, tz) => (tx + 32768) * 65536 + (tz + 32768);

function fnvBrick(cells) {
  let first = cells[0], same = true;
  for (let i = 1; i < 4096; i++) if (cells[i] !== first) { same = false; break; }
  if (same) return `u${first}`;
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < 4096; i++) h = BigInt.asUintN(64, (h ^ BigInt(cells[i])) * 0x100000001b3n);
  return h.toString(16).padStart(16, '0');
}

function snapshotColumns(world, keys) {
  const out = {};
  for (const [cx, cz] of keys) {
    const o = world.terrain.loaded.get(`${cx}:${cz}`)?.object;
    if (!o || !o.volume) continue;
    const v = o.volume;
    const bricks = {};
    const nx = Math.ceil(v.dims[0] / 16), ny = Math.ceil(v.dims[1] / 16), nz = Math.ceil(v.dims[2] / 16);
    for (let by = 0; by < ny; by++)
      for (let bz = 0; bz < nz; bz++)
        for (let bx = 0; bx < nx; bx++) {
          const bk = brickKey(bx, by, bz);
          const h = fnvBrick(v.brickData(bk));
          if (h !== 'u0') bricks[`${bx},${by},${bz}`] = h;
        }
    out[`${cx}:${cz}`] = { yBase: o.yBase ?? 0, height: v.dims[1], bricks };
  }
  return out;
}

// Helper: build dunes without scatter/objects, with custom water spec and a 5x5 grid of loaded columns around (0,0).
const baseDunes = await loadScene('dunes');
function makeDunesWorld(waterSpec, radius = 2.0) {
  const d = structuredClone(baseDunes);
  d.terrain.scatter = [];
  d.objects = d.objects.slice(0, 1);
  d.fluids = [];
  d.actors = [];
  d.views = [];
  d.fires = [];
  d.water = waterSpec;
  const w = buildWorld(d);
  w.terrain.loadAll([[0, 0, 0]], new Set(), radius);
  return w;
}

function loadedKeys(world) {
  return [...world.terrain.loaded.keys()].map((k) => k.split(':').map(Number));
}

// ---- Case 1: lava meeting water (`lava_wet`) ----
function runLavaWet() {
  const w = makeDunesWorld({
    cell: 0.16,
    infiltration: 0,
    sources: [{ point: [0.64, 0.64], depth: 0.25, seconds: 0.5 }],
    lava: { cell: 0.16, cool: 120, yield: 0.03, damping: 6, sources: [{ point: [0.0, 0.0], depth: 0.35, seconds: 0.5 }] },
  });
  const initColumns = loadedKeys(w);
  const marks = [1, 15, 30, 60, 120, 180];
  const checkpoints = [];
  const allSteam = [];
  for (let tick = 1; tick <= 180; tick++) {
    w.tick++;
    const sim = w.waterThread();
    w.stepWater(1 / 60);
    if (w.fire.steam.length) {
      for (let i = 0; i < w.fire.steam.length; i += 3) allSteam.push([tick, w.fire.steam[i], w.fire.steam[i + 1], w.fire.steam[i + 2]]);
      w.fire.steam.length = 0;
    }
    if (marks.includes(tick)) {
      checkpoints.push({
        tick,
        waterAmount: sim.water.stats.amount,
        steamed: sim.water.stats.steamed,
        lavaAmount: sim.lava.stats.amount,
        lavaTiles: sim.lava.tiles.size,
        waterTiles: sim.water.tiles.size,
        frozenWaiting: sim.frozen.length / 5,
      });
    }
  }
  return {
    origin: w.terrain.origin,
    initColumns,
    checkpoints,
    steamCount: allSteam.length,
    steamSample: allSteam.slice(0, 20),
    columns: snapshotColumns(w, [[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [2, 3], [3, 3]]),
  };
}

// ---- Case 2: lava cooling until still (`lava_cool`) ----
function runLavaCool() {
  const w = makeDunesWorld({
    cell: 0.16,
    infiltration: 0,
    lava: { cell: 0.16, cool: 0.5, yield: 0.03, damping: 6, sources: [{ point: [0.32, 0.32], depth: 0.25, seconds: 0.15 }] },
  });
  const initColumns = loadedKeys(w);
  const marks = [1, 30, 90, 130, 180, 240, 300];
  const checkpoints = [];
  const allSteam = [];
  for (let tick = 1; tick <= 300; tick++) {
    w.tick++;
    w.stepWater(1 / 60);
    if (w.fire.steam.length) {
      for (let i = 0; i < w.fire.steam.length; i += 3) allSteam.push([tick, w.fire.steam[i], w.fire.steam[i + 1], w.fire.steam[i + 2]]);
      w.fire.steam.length = 0;
    }
    if (marks.includes(tick)) {
      const sim = w.waterThread();
      checkpoints.push({
        tick,
        lavaAmount: sim.lava.stats.amount,
        lavaActive: sim.lava.active.size,
        lavaTiles: sim.lava.tiles.size,
        frozenWaiting: sim.frozen.length / 5,
      });
    }
  }
  return {
    origin: w.terrain.origin,
    initColumns,
    checkpoints,
    steamCount: allSteam.length,
    steamSample: allSteam.slice(0, 20),
    columns: snapshotColumns(w, [[1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [2, 3], [3, 3]]),
  };
}

// ---- Case 3: lava setting over an unloaded column, then column arrives (`lava_unloaded`) ----
function runLavaUnloaded() {
  const w = makeDunesWorld({
    cell: 0.16,
    infiltration: 0,
    sources: [{ point: [0.32, 0.32], depth: 0.25, seconds: 0.2 }],
    lava: { cell: 0.16, cool: 120, yield: 0.03, damping: 6, sources: [{ point: [0.16, 0.16], depth: 0.3, seconds: 0.2 }] },
  });
  // Unload the column directly under [0.16, 0.16]..[0.32, 0.32] (chunk (2, 2) in dunes where origin=[-1.6, -1, -1.6]).
  w.terrain.unload('2:2');
  const initColumns = loadedKeys(w);
  for (let tick = 1; tick <= 40; tick++) {
    w.tick++;
    w.stepWater(1 / 60);
  }
  const sim = w.waterThread();
  const waitingBefore = sim.frozen.slice();
  const steamBefore = w.fire.steam.length / 3;
  // Now load column (2, 2) and step once -> waiting boxes should write stone into (2, 2) and clear.
  w.terrain.loadAll([[0, 0, 0]], new Set(), 2.0);
  w.tick++;
  w.stepWater(1 / 60);
  const waitingAfter = sim.frozen.slice();
  const steamAfter = w.fire.steam.length / 3;
  return {
    initColumns,
    unloadedKey: [2, 2],
    waitingBeforeCount: waitingBefore.length / 5,
    waitingBeforeSample: waitingBefore.slice(0, 25),
    waitingAfterCount: waitingAfter.length / 5,
    steamBefore,
    steamAfter,
    column22: snapshotColumns(w, [[2, 2]]),
  };
}

// ---- Case 4: WaterSurface.levelOver (shallow tile + basin + cave pocket with roof) ----
function runLevelOver() {
  const s = new WaterSurface();
  const ground = new Float32Array(256).fill(10);
  const depth = new Float32Array(256).fill(0);
  const basinArr = new Uint8Array(256);
  // Shallow wet column at (2, 3): ground 10, depth 5 -> surface 15
  depth[2 + 16 * 3] = 5;
  // Shallow thin column at (4, 3): depth 0.05 (0.008 m <= DRAWN_M=0.02 m) -> dry to level()
  depth[4 + 16 * 3] = 0.05;
  // Basin-marked column in shallow tile at (6, 3): ground 10, basin=1 (basin 0)
  basinArr[6 + 16 * 3] = 1;
  // Lake basin id 0 covering columns (6, 3) and (10, 10) in tile (0, 0), level 20
  const lakeMask = new Uint32Array(8);
  const setBit = (m, x, z) => { const i = (x & 15) + 16 * (z & 15); m[i >> 5] |= 1 << (i & 31); };
  setBit(lakeMask, 6, 3);
  setBit(lakeMask, 10, 10);
  const lakeGround = new Float32Array(256).fill(10);
  lakeGround[10 + 16 * 10] = 12;
  // Cave pocket id 128 in tile (0, 0) at column (12, 12): floor 2, roof 8, level 6; and at (10, 10) under the lake: floor 2, roof 7, level 6
  const caveMask = new Uint32Array(8);
  setBit(caveMask, 12, 12);
  setBit(caveMask, 10, 10);
  const caveGround = new Float32Array(256).fill(0);
  const caveRoof = new Float32Array(256).fill(0);
  caveGround[12 + 16 * 12] = 2; caveRoof[12 + 16 * 12] = 8;
  caveGround[10 + 16 * 10] = 2; caveRoof[10 + 16 * 10] = 7;

  s.apply({
    cell: 0.16,
    origin: [10, -5, 20],
    reset: true,
    sea: 14,
    tiles: [{ key: tileKey(0, 0), ground, depth, basin: basinArr }],
    basins: [
      { id: 0, level: 20, tiles: [{ key: tileKey(0, 0), mask: lakeMask, ground: lakeGround }] },
      { id: 128, level: 6, tiles: [{ key: tileKey(0, 0), mask: caveMask, ground: caveGround, roof: caveRoof }] },
    ],
  });

  const probes = [
    // Shallow wet (2, 3): ground 10, surface 15
    [2, 9.5, 3], [2, 10.0, 3], [2, 10.1, 3], [2, 12.5, 3], [2, 14.99, 3], [2, 15.0, 3], [2, 16.0, 3],
    // Shallow thin (4, 3): depth 0.05 <= DRAWN_M
    [4, 10.01, 3], [4, 10.04, 3],
    // Dry column in tile (0, 0)
    [0, 11.0, 0],
    // Basin column marked in shallow tile (6, 3): ground 10, level 20
    [6, 9.5, 3], [6, 10.0, 3], [6, 10.1, 3], [6, 19.5, 3], [6, 20.0, 3],
    // Basin column NOT marked in shallow tile (10, 10) + cave pocket underneath (floor 2, roof 7, level 6) + lake above (ground 12, level 20)
    [10, 1.5, 10], [10, 2.0, 10], [10, 4.0, 10], [10, 5.99, 10], [10, 6.0, 10], [10, 6.5, 10], [10, 7.0, 10], [10, 11.5, 10], [10, 12.0, 10], [10, 15.0, 10], [10, 19.9, 10], [10, 20.0, 10],
    // Cave pocket only (12, 12): floor 2, roof 8, level 6
    [12, 1.9, 12], [12, 2.0, 12], [12, 5.5, 12], [12, 6.0, 12], [12, 7.5, 12], [12, 8.0, 12],
    // Outside any tile
    [50, 5.0, 50],
  ];
  const results = probes.map(([x, y, z]) => {
    const v = s.levelOver(x, y, z);
    return { p: [x, y, z], level: Number.isNaN(v) ? null : v };
  });
  return { cell: s.cell, origin: s.origin, results };
}

// ---- Case 5: deferred setup on test-lakes ----
async function runDeferredSetup() {
  const d = await loadScene('test-lakes');
  d.terrain.scatter = [];
  const w = buildWorld(d);
  const sim = w.waterThread();
  const before = { set: sim.set, hasWater: sim.water !== null, basins: sim.water?.basins.length ?? 0 };
  w.tick++;
  w.stepWater(1 / 60);
  const after = { set: sim.set, hasWater: sim.water !== null, basins: sim.water?.basins.length ?? 0 };
  return { before, after };
}

// ---- Case 6: ground trace vs edit box ----
function runEditsVsGround() {
  const d = structuredClone(baseDunes);
  d.terrain.scatter = [];
  d.objects = d.objects.slice(0, 1);
  d.fluids = [];
  d.actors = [];
  d.views = [];
  d.fires = [];
  d.water = {
    cell: 0.16,
    infiltration: 0,
    sources: [{ point: [0.0, 0.0], depth: 0.25, seconds: 0.01 }],
  };
  const w = buildWorld(d);
  w.tick++;
  w.stepWater(1 / 60);
  const sim = w.waterThread();
  const far = [20.0, 0.5, 20.0];
  const O = w.terrain.origin;
  const tx = Math.floor(Math.floor((far[0] - O[0]) / 0.16) / 16);
  const tz = Math.floor(Math.floor((far[2] - O[2]) / 0.16) / 16);
  const farKey = tileKey(tx, tz);
  const tilesBefore = sim.water.tiles.size;
  const hasFarBefore = sim.water.tiles.has(farKey);
  // Ground trace far from any water tile: must NOT create a tile
  (w.waterGround ??= []).push([far, 0.4]);
  w.tick++;
  w.stepWater(1 / 60);
  const tilesAfterGround = sim.water.tiles.size;
  const hasFarAfterGround = sim.water.tiles.has(farKey);
  // Edit box far from any water tile: wakes and creates tiles
  (w.waterEdits ??= []).push([far, 0.4]);
  w.tick++;
  w.stepWater(1 / 60);
  const tilesAfterEdit = sim.water.tiles.size;
  const hasFarAfterEdit = sim.water.tiles.has(farKey);
  return { far, farTile: [tx, tz], tilesBefore, hasFarBefore, tilesAfterGround, hasFarAfterGround, tilesAfterEdit, hasFarAfterEdit };
}

// ---- Case 7: column unloaded and reloaded is probed again for caves (`reload_probe`) ----
async function runReloadProbe() {
  const d = await loadScene('test-sea');
  d.terrain.scatter = [];
  const w = buildWorld(d);
  w.waterMap = false;
  w.stream([[2, 0, 0]], { all: true });
  const sim = w.waterThread();
  // Step once to probe the first 4 columns.
  w.tick++;
  w.stepWater(1 / 60);
  const firstObj = w.waterProbeQueue.list[0];
  const target = firstObj.column.slice();
  const key = `${target[0]}:${target[1]}`;
  const probedBeforeUnload = w.waterProbed.has(firstObj);
  // Unload the probed column and bring it back via stream.
  w.terrain.unload(key);
  w.stream([[2, 0, 0]], { all: true });
  const reloadedObj = w.terrain.loaded.get(key).object;
  const probedAfterReload = w.waterProbed.has(reloadedObj);
  // Drain the rest of the probe queue (up to 240 steps) and count how many times target's box is probed.
  const O = w.terrain.origin, c = sim.water.cell;
  const origProbe = sim.water.pockets.probe.bind(sim.water.pockets);
  let targetReprobed = 0;
  const tx0 = Math.floor((reloadedObj.position[0] - O[0]) / c);
  const tz0 = Math.floor((reloadedObj.position[2] - O[2]) / c);
  sim.water.pockets.probe = (pw, x0, x1, y0, y1, z0, z1) => {
    if (x0 === tx0 && z0 === tz0 && y0 > -1e8) targetReprobed++;
    return origProbe(pw, x0, x1, y0, y1, z0, z1);
  };
  for (let tick = 2; tick <= 241; tick++) {
    w.tick++;
    w.stepWater(1 / 60);
  }
  const probedAtEnd = w.waterProbed.has(reloadedObj);
  const fullCells = sim.water.pockets.full?.cells.size ?? 0;
  return { target, probedBeforeUnload, probedAfterReload, targetReprobed, probedAtEnd, fullCells };
}

const data = {
  lavaWet: runLavaWet(),
  lavaCool: runLavaCool(),
  lavaUnloaded: runLavaUnloaded(),
  levelOver: runLevelOver(),
  deferredSetup: await runDeferredSetup(),
  editsVsGround: runEditsVsGround(),
  reloadProbe: await runReloadProbe(),
};

writeFileSync(out, JSON.stringify(data, null, 1));
console.log('lavaWet:', data.lavaWet.checkpoints.at(-1), 'steam:', data.lavaWet.steamCount);
console.log('lavaCool:', data.lavaCool.checkpoints.at(-1), 'steam:', data.lavaCool.steamCount);
console.log('lavaUnloaded: before', data.lavaUnloaded.waitingBeforeCount, 'after', data.lavaUnloaded.waitingAfterCount, 'steam:', data.lavaUnloaded.steamBefore, '->', data.lavaUnloaded.steamAfter);
console.log('levelOver:', data.levelOver.results.length, 'probes');
console.log('deferredSetup:', data.deferredSetup);
console.log('editsVsGround:', data.editsVsGround);
console.log('reloadProbe:', data.reloadProbe);
