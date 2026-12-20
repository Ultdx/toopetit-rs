//! Off-thread shallow-water, Bingham-lava, basin, and underground-pocket simulation runner
//! (`src/engine/physics/water-thread.ts`, `water-worker.ts`, and `water-link.ts`, Phase 29.5).
//!
//! Runs on a dedicated OS thread (`tp-water`) on native targets and seamlessly inline on `wasm32`,
//! reading terrain heights/infiltration/sea masks through a lock-free [`GroundMapReader`] and
//! cave air through an [`AirMapReader`]. Lava solidifying against water or after cooling emits
//! `[x, z, y, h, c, ...]` rock boxes in [`WaterFrameSnapshot::frozen`] for the main world thread
//! to write into terrain columns without cross-thread terrain mutation.

use std::sync::Arc;

use glam::DVec3;
use rustc_hash::FxHashMap;

use crate::air_map::{AirMap, AirMapReader, AirMapSource};
use crate::basins::{BASIN_LIMIT, BasinMessage};
use crate::ground_map::{
    GroundMap, GroundMapReader, GroundMapReaderGround, GroundMapSource,
};
use crate::ordered::OrderedSet;
use crate::shallow::{
    SeaMap, ShallowConfig, ShallowWater, TILE_SIDE, col_index, set_lava,
};

/// Compact render/query snapshot of a single shallow-water or lava tile published across threads.
#[derive(Debug, Clone)]
pub struct WaterTileSnapshot {
    pub tx: i32,
    pub tz: i32,
    pub ground_m: [f32; 256],
    pub depth_m: [f32; 256],
    pub flowing: bool,
    /// Its columns of a basin or the sea (`WaterTile::basin`).
    pub basin: [u8; 256],
}

/// A tile's instances to draw, made on the water's thread (`build_tile_instances_with_feet`): the main thread only uploads them.
#[derive(Debug, Clone)]
pub struct WaterTileDraw {
    pub key: (i32, i32),
    pub lava: bool,
    pub instances: Box<[f32]>,
    pub feet: Vec<f32>,
}

/// Snapshot emitted by [`WaterThread`] after stepping water, lava, basins, and pockets.
#[derive(Debug, Clone, Default)]
pub struct WaterFrameSnapshot {
    pub revision: u64,
    pub tick: u64,
    pub active_tiles: usize,
    pub total_tiles: usize,
    pub changed_tiles: Vec<WaterTileSnapshot>,
    /// Lava tiles modified since the previous snapshot.
    pub lava_changed_tiles: Vec<WaterTileSnapshot>,
    /// Basin and underground-pocket messages emitted since the previous snapshot.
    pub basins: Vec<BasinMessage>,
    /// Lava columns set to rock since the previous snapshot (`[x, z, y, h, c, ...]`, world metres),
    /// returned as an array for the world to write rather than mutating the world from the water thread.
    pub frozen: Vec<f64>,
    /// Missing water ground tiles asked of the writer thread (`GroundMap::ask`).
    pub asked_water_tiles: Vec<(i32, i32)>,
    /// Missing lava ground tiles asked of the writer thread.
    pub asked_lava_tiles: Vec<(i32, i32)>,
    /// Missing 16³ air blocks asked of the writer thread (`AirMap::ask`).
    pub asked_air_blocks: Vec<(i32, i32, i32)>,
    pub water_m3: f64,
    pub lava_m3: f64,
    pub pocket_cells: usize,
    pub pocket_m3: f64,
    pub steamed_m3: f64,
    /// The tiles to draw again ([`WaterStepInput::draws`]), and the water's counts.
    pub draws: Vec<WaterTileDraw>,
    /// The caves' water, when it changed (looked at every 30 steps, with the draws): a body's level in it is read there.
    pub pockets: Option<Box<crate::pockets::Pockets>>,
    pub stats: crate::shallow::WaterStats,
}

/// Per-step world changes sent into [`WaterThread`] (`water-thread.ts:WaterInput`).
#[derive(Debug, Clone)]
pub struct WaterStepInput {
    pub tick: u64,
    pub dt: f64,
    pub max_water_tiles: usize,
    pub max_lava_tiles: usize,
    /// Edited world spheres `(center, radius_m)`: ground refreshed, tiles woken/made, caves probed.
    pub edits: Vec<(DVec3, f64)>,
    /// Pressed ground traces `(center, radius_m)`: refreshed in existing tiles only.
    pub ground: Vec<(DVec3, f64)>,
    /// Newly loaded terrain column AABBs `[ax, ay, az, bx, by, bz]` (world m) to probe for caves.
    pub columns: Vec<[f64; 6]>,
    /// Extra air-block retry hint when the writer refreshed existing blocks.
    pub retry: bool,
    /// A second of rain over the water there is (m), in the step of each second its sender chooses (0 in the others).
    pub rain_m_per_s: f64,
    /// Emit all tiles/basins instead of incremental deltas.
    pub full_snapshot: bool,
    /// Steps of the water in this one (its speed: the lava, the rain and the edits once).
    pub steps: usize,
    /// Only the tiles whose columns moved by more than `ShallowWater::seen_m` since they were sent, with their instances to draw
    /// (`shallow.ts:takeChanges`, session 42).
    pub draws: bool,
    /// Physical surface wave impulses `[wx, wz, radius_m, strength]` applied before stepping.
    pub disturbances: Vec<[f64; 4]>,
}

impl Default for WaterStepInput {
    fn default() -> Self {
        Self {
            tick: 0,
            dt: 1.0 / 60.0,
            max_water_tiles: 512,
            max_lava_tiles: 64,
            edits: Vec::new(),
            ground: Vec::new(),
            columns: Vec::new(),
            retry: false,
            rain_m_per_s: 0.0,
            full_snapshot: false,
            steps: 1,
            draws: false,
            disturbances: Vec::new(),
        }
    }
}

/// Initialization payload for a full mapped [`WaterThread::spawn_mapped`] runner.
pub struct WaterThreadInit {
    pub origin: DVec3,
    pub water_config: ShallowConfig,
    pub lava_config: Option<ShallowConfig>,
    pub sea_level_cells: Option<f64>,
    pub sea_map: Option<Arc<SeaMap>>,
    pub sea_mapped: bool,
    pub soaks: bool,
    pub pockets_on: bool,
    pub water_ground: GroundMapReader,
    pub lava_ground: Option<GroundMapReader>,
    pub air: AirMapReader,
}

/// Commands accepted by [`WaterThread`].
#[derive(Debug, Clone)]
pub enum WaterCommand {
    Pour { wx: f64, wz: f64, volume_m3: f64 },
    SetSource { wx: f64, wz: f64, depth_cells: f64 },
    SetFlow { wx: f64, wz: f64, rate_l_per_s: f64, drain: bool },
    StopSource { wx: f64, wz: f64 },
    /// Create a lake basin at world `(wx, wz)` filled to `level_m` with optional `inflow_m3_per_s`.
    AddBasin { wx: f64, wz: f64, level_m: f64, inflow_m3_per_s: f64 },
    /// Register a water or lava spring (fixed depth or L/s flow rate), optionally expiring at `until_s`.
    AddSpring {
        lava: bool,
        wx: f64,
        wz: f64,
        depth_m: Option<f64>,
        rate_l_per_s: Option<f64>,
        until_s: Option<f64>,
    },
    /// Fill river segments (`points` in voxels from terrain origin `[x, z, y]`, `width` in voxels).
    LayRiver {
        points: Vec<[f64; 3]>,
        width: f64,
        depth_m: f64,
        rate_l_per_s: Option<f64>,
    },
    RainOn { cells: f64 },
    /// Columns (x, z, cells) kept at a level (cells) without end: a standing river beside what was dug.
    Hold(Vec<(i32, i32, f64)>),
    SetTileGround { tx: i32, tz: i32, ground_cells: [f64; 256] },
    /// Tiles' water set (the water's or the lava's; each its tile and its columns' depths, m), basins' levels set (m): another world's, a
    /// server's or a save's.
    SetWater { lava: bool, tiles: Vec<(i32, i32, Box<[f32; 256]>)>, basins: Vec<(usize, f64)> },
    /// Caves' water set: another world's, a server's or a save's.
    SetCaves(Vec<crate::pockets::CaveWater>),
    /// Simple legacy step (water layer only, keeps backward compatibility with existing callers).
    Step { dt: f64, max_tiles: usize },
    /// Full world water+lava+basins+pockets step (`water-thread.ts:step`).
    StepWorld(WaterStepInput),
}

fn pack_tile_snapshots(sw: &mut ShallowWater, full: bool) -> Vec<WaterTileSnapshot> {
    let keys: Vec<(i32, i32)> = if full {
        sw.changed.clear();
        sw.tile_keys()
    } else {
        sw.changed.drain().collect()
    };
    let cell = sw.config.cell;
    let mut snaps = Vec::with_capacity(keys.len());
    for (tx, tz) in keys {
        if let Some(t) = sw.tiles.get(&(tx, tz)).filter(|t| !t.waiting) {
            let mut gm = [0.0f32; 256];
            let mut dm = [0.0f32; 256];
            for i in 0..256 {
                gm[i] = (t.ground[i] * cell) as f32;
                dm[i] = (t.depth[i] * cell) as f32;
            }
            snaps.push(WaterTileSnapshot {
                tx,
                tz,
                ground_m: gm,
                depth_m: dm,
                flowing: t.flowing,
                basin: t.basin,
            });
        }
    }
    snaps
}

/// The tiles that visibly changed since they were last sent (`sent`: their levels then, m, and their columns' velocities, m/s), and the
/// instances of these and of those beside them (their corners and sides read across a tile's edge). A velocity changed by more than 5 cm/s
/// sends its tile too (the port's: its current drawn; at a steady level, a current that started or stopped kept what was last sent).
fn seen_changes(sw: &mut ShallowWater, lava: bool, sent: &mut FxHashMap<(i32, i32), Box<[f32; 768]>>, draws: &mut Vec<WaterTileDraw>) -> Vec<WaterTileSnapshot> {
    let (cell, seen) = (sw.config.cell, sw.seen_m as f32);
    let mut moved: OrderedSet<(i32, i32)> = OrderedSet::default();
    let changed: Vec<(i32, i32)> = sw.changed.drain().collect();
    for k in changed {
        let Some(t) = sw.tiles.get(&k).filter(|t| !t.waiting) else { continue };
        let at = |i: usize| ((t.ground[i] + t.depth[i]) * cell) as f32;
        let was = sent.entry(k).or_insert_with(|| Box::new([f32::NAN; 768]));
        // (never sent: NaN, sent)
        let mut send = (0..256).any(|i| !((at(i) - was[i]).abs() <= seen));
        // (its velocities looked at every 8 steps, the tiles in turn, or when its level sends it: each step, the water's thread took a
        // third longer)
        let due = (sw.stats.steps as i64 + 3 * k.0 as i64 + 5 * k.1 as i64).rem_euclid(8) == 0;
        let flow = (sw.draw_flow && (send || due)).then(|| sw.tile_velocities(k.0, k.1));
        if let Some(f) = flow.as_ref().filter(|_| !send) {
            // (by 10 cm/s and 30 % of the speed: a fast current's fluxes ripple from step to step, and a streak a third off is not seen)
            let same = |a: f32, b: f32| (a - b).abs() <= 0.1 + 0.3 * a.abs().max(b.abs()) || (a.is_nan() && b.is_nan());
            send = (0..256).any(|i| !same(f[i][0], was[256 + i]) || !same(f[i][1], was[512 + i]));
        }
        if send {
            for i in 0..256 {
                was[i] = at(i);
            }
            if let Some(f) = flow {
                for i in 0..256 {
                    was[256 + i] = f[i][0];
                    was[512 + i] = f[i][1];
                }
            }
            moved.insert(k);
        }
    }
    let mut out = Vec::with_capacity(moved.len());
    let mut drawn: OrderedSet<(i32, i32)> = OrderedSet::default();
    for &(tx, tz) in moved.iter() {
        let t = &sw.tiles[&(tx, tz)];
        out.push(WaterTileSnapshot {
            tx,
            tz,
            ground_m: std::array::from_fn(|i| (t.ground[i] * cell) as f32),
            depth_m: std::array::from_fn(|i| (t.depth[i] * cell) as f32),
            flowing: t.flowing,
            basin: t.basin,
        });
        for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            drawn.insert((tx + dx, tz + dz));
        }
    }
    for &k in drawn.iter() {
        if sw.tiles.get(&k).is_some_and(|t| !t.waiting) {
            let mut feet = Vec::new();
            let instances = sw.build_tile_instances_with_feet(k.0, k.1, &mut feet);
            draws.push(WaterTileDraw { key: k, lava, instances, feet });
        }
    }
    out
}

/// Core state machine executed inside the off-thread water runner (`water-thread.ts:WaterThread` +
/// `water-worker.ts`). Runs identically on a background OS thread or inline on `wasm32`.
pub struct WaterRunner {
    pub origin: DVec3,
    pub water: ShallowWater,
    pub lava: Option<ShallowWater>,
    pub water_ground: GroundMapReader,
    pub lava_ground: Option<GroundMapReader>,
    pub air: AirMapReader,
    sea_map: Option<Arc<SeaMap>>,
    springs: Vec<(bool, f64, f64, f64)>,
    lava_tiles: Vec<(i32, i32)>,
    pending_air: OrderedSet<(i32, i32, i32)>,
    revision: u64,
    /// The levels of the water's and the lava's tiles as last sent, and their columns' velocities ([`WaterStepInput::draws`]).
    sent: [FxHashMap<(i32, i32), Box<[f32; 768]>>; 2],
    /// The caves' cells, pockets and water as last sent, the steps taken.
    pockets_sent: (usize, usize, f64),
    taken: u64,
    /// Boxes of cells to look at for caves.
    probes: Vec<(i32, i32, f64, f64, i32, i32)>,
}

impl WaterRunner {
    pub fn new(init: WaterThreadInit) -> Self {
        let mut water = ShallowWater::new(init.water_config);
        water.origin = init.origin;
        water.sea_level_cells = init.sea_level_cells;
        water.sea_map = init.sea_map.clone();
        water.sea_mapped = init.sea_mapped;
        water.soaks = init.soaks;
        water.pockets_on = init.pockets_on;

        let lava = init.lava_config.map(|cfg| {
            let mut l = ShallowWater::new(cfg);
            l.origin = init.origin;
            l
        });

        Self {
            origin: init.origin,
            water,
            lava,
            water_ground: init.water_ground,
            lava_ground: init.lava_ground,
            air: init.air,
            sea_map: init.sea_map,
            springs: Vec::new(),
            lava_tiles: Vec::new(),
            pending_air: OrderedSet::default(),
            revision: 0,
            sent: Default::default(),
            pockets_sent: (0, 0, 0.0),
            taken: 0,
            probes: Vec::new(),
        }
    }

    /// Execute one command and return a [`WaterFrameSnapshot`] when a step completes.
    pub fn handle(&mut self, cmd: WaterCommand) -> Option<WaterFrameSnapshot> {
        match cmd {
            WaterCommand::Pour { wx, wz, volume_m3 } => {
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                self.water.pour(wx, wz, volume_m3, &mut g);
                None
            }
            WaterCommand::SetSource { wx, wz, depth_cells } => {
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                self.water.set_source(wx, wz, depth_cells, &mut g);
                None
            }
            WaterCommand::SetFlow { wx, wz, rate_l_per_s, drain } => {
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                self.water.set_flow(wx, wz, rate_l_per_s, drain, &mut g);
                None
            }
            WaterCommand::StopSource { wx, wz } => {
                self.water.stop_source(wx, wz);
                None
            }
            WaterCommand::AddBasin { wx, wz, level_m, inflow_m3_per_s } => {
                let (cx, cz) = self.water.world_to_col(wx, wz);
                let cell = self.water.config.cell;
                let level_cells = (level_m - self.origin.y) / cell;
                let origin_xz = [self.origin.x, self.origin.z];
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                if let Some(bi) = self.water.add_basin(cx, cz, level_cells, BASIN_LIMIT, &mut g) {
                    if inflow_m3_per_s != 0.0 {
                        self.water.basins[bi].inflow = inflow_m3_per_s / cell.powi(3);
                    }
                }
                None
            }
            WaterCommand::AddSpring { lava, wx, wz, depth_m, rate_l_per_s, until_s } => {
                if lava {
                    if let (Some(l), Some(lg)) = (self.lava.as_mut(), self.lava_ground.as_mut()) {
                        let cell = l.config.cell;
                        let mut g = GroundMapReaderGround::new(lg);
                        match rate_l_per_s {
                            Some(rate) => l.set_flow(wx, wz, rate, false, &mut g),
                            None => l.set_source(wx, wz, depth_m.unwrap_or(0.5) / cell, &mut g),
                        }
                    }
                } else {
                    let origin_xz = [self.origin.x, self.origin.z];
                    let cell = self.water.config.cell;
                    let mut g = GroundMapReaderGround {
                        reader: &mut self.water_ground,
                        sea_map: self.sea_map.as_deref(),
                        origin_xz,
                        cell,
                    };
                    match rate_l_per_s {
                        Some(rate) => self.water.set_flow(wx, wz, rate, false, &mut g),
                        None => self.water.set_source(wx, wz, depth_m.unwrap_or(0.5) / cell, &mut g),
                    }
                }
                if let Some(until) = until_s {
                    self.springs.push((lava, wx, wz, until));
                }
                None
            }
            WaterCommand::LayRiver { points, width, depth_m, rate_l_per_s } => {
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                self.water.lay_river(&[(&points[..], width)], depth_m, rate_l_per_s, &mut g);
                None
            }
            WaterCommand::RainOn { cells } => {
                self.water.rain_on(cells);
                None
            }
            WaterCommand::Hold(columns) => {
                let mut g = GroundMapReaderGround::new(&mut self.water_ground);
                for (x, z, level) in columns {
                    self.water.source_level(x, z, level, &mut g);
                }
                None
            }
            WaterCommand::SetTileGround { tx, tz, ground_cells } => {
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell,
                };
                let tile = self.water.ensure_tile(tx, tz, &mut g);
                tile.ground = ground_cells;
                self.water.active.insert((tx, tz));
                None
            }
            WaterCommand::SetWater { lava, tiles, basins } => {
                if lava {
                    if let (Some(l), Some(lg)) = (self.lava.as_mut(), self.lava_ground.as_mut()) {
                        let mut g = GroundMapReaderGround::new(lg);
                        for (tx, tz, d) in &tiles {
                            l.set_tile_depth(*tx, *tz, d, &mut g);
                        }
                    }
                    return None;
                }
                let origin_xz = [self.origin.x, self.origin.z];
                let cell = self.water.config.cell;
                let mut g = GroundMapReaderGround { reader: &mut self.water_ground, sea_map: self.sea_map.as_deref(), origin_xz, cell };
                for (tx, tz, d) in &tiles {
                    self.water.set_tile_depth(*tx, *tz, d, &mut g);
                }
                for (id, level) in basins {
                    self.water.set_basin_level(id, level);
                }
                None
            }
            WaterCommand::SetCaves(list) => {
                list.iter().for_each(|c| self.water.pockets.set(c));
                None
            }
            WaterCommand::Step { dt, max_tiles } => Some(self.step_world(WaterStepInput {
                dt,
                max_water_tiles: max_tiles,
                ..Default::default()
            })),
            WaterCommand::StepWorld(input) => Some(self.step_world(input)),
        }
    }

    /// Execute one full water+lava+basins+pockets step (`water-thread.ts:step` + `water-worker.ts:stepped`).
    pub fn step_world(&mut self, input: WaterStepInput) -> WaterFrameSnapshot {
        // 1. Check if previously requested air blocks have arrived (`water-worker.ts:92-96`).
        let mut air_arrived = false;
        let pending_keys = self.pending_air.to_vec();
        for (bx, by, bz) in pending_keys {
            if self.air.find(bx, by, bz).is_some() {
                self.pending_air.remove(&(bx, by, bz));
                air_arrived = true;
            }
        }
        let retry = input.retry || air_arrived;

        // 2. Settle any waiting ground tiles whose writer slots are now populated.
        let mut settled = self.water.settle(&mut self.water_ground);
        if let (Some(lava), Some(lg)) = (self.lava.as_mut(), self.lava_ground.as_mut()) {
            settled += lava.settle(lg);
        }

        let now = input.tick as f64 / 60.0;
        let origin_xz = [self.origin.x, self.origin.z];
        let wcell = self.water.config.cell;

        // 3. Lava: forget edited boxes, step flow, then solidify against water / cooling age -> `frozen`.
        let mut frozen = Vec::new();
        if let (Some(lava), Some(lg)) = (self.lava.as_mut(), self.lava_ground.as_mut()) {
            if !lava.tiles.is_empty() || !lava.active.is_empty() {
                {
                    let mut gl = GroundMapReaderGround::new(lg);
                    for &(p, r) in &input.edits {
                        lava.forget_box(p - DVec3::splat(r), p + DVec3::splat(r), &mut gl);
                    }
                    lava.step(input.dt, input.max_lava_tiles, &mut gl);
                }
                let mut wg = GroundMapReaderGround {
                    reader: &mut self.water_ground,
                    sea_map: self.sea_map.as_deref(),
                    origin_xz,
                    cell: wcell,
                };
                frozen = set_lava(lava, &mut self.water, &mut self.lava_tiles, now, &mut wg);
            }
        }

        // 4. Expire timed springs.
        if !self.springs.is_empty() {
            let water = &mut self.water;
            let lava = &mut self.lava;
            self.springs.retain(|&(is_lava, x, z, until)| {
                if until > now {
                    return true;
                }
                if is_lava {
                    if let Some(l) = lava.as_mut() {
                        l.stop_source(x, z);
                    }
                } else {
                    water.stop_source(x, z);
                }
                false
            });
        }

        // 5. Water ground refreshes, edits, cave probes, rain, flow, and pockets.
        let o = self.origin;
        {
            let mut wg = GroundMapReaderGround {
                reader: &mut self.water_ground,
                sea_map: self.sea_map.as_deref(),
                origin_xz,
                cell: wcell,
            };
            let air_reader = &mut self.air;

            for &(p, r) in &input.ground {
                self.water.forget_box(p - DVec3::splat(r), p + DVec3::splat(r), &mut wg);
            }
            for &(p, r) in &input.edits {
                let (lo, hi) = (p - DVec3::splat(r), p + DVec3::splat(r));
                self.water.edit(lo, hi, &mut wg);
                if self.water.pockets_on {
                    let (x0, z0) = self.water.world_to_col(lo.x, lo.z);
                    let (x1, z1) = self.water.world_to_col(hi.x, hi.z);
                    let (y0, y1) = (((lo.y - o.y) / wcell).floor(), ((hi.y - o.y) / wcell).floor());
                    self.probes.push((x0, x1, y0, y1, z0, z1));
                }
            }
            if self.water.pockets_on {
                let wet = std::mem::take(&mut self.water.wetted);
                self.probes.extend(wet.chunks_exact(2).map(|c| (c[0], c[0], -1e9, 1e9, c[1], c[1])));
                self.probes.extend(input.columns.iter().map(|&[ax, ay, az, bx, by, bz]| {
                    (
                        ((ax - o.x) / wcell).floor() as i32,
                        ((bx - o.x) / wcell).ceil() as i32 - 1,
                        ((ay - o.y) / wcell).floor(),
                        ((by - o.y) / wcell).ceil(),
                        ((az - o.z) / wcell).floor() as i32,
                        ((bz - o.z) / wcell).ceil() as i32 - 1,
                    )
                }));
                // (looked at again once what they lacked of the ground or the air has come: an arrived column is sent once, and its cave
                // was never found)
                for p in std::mem::take(&mut self.probes) {
                    let (x0, x1, y0, y1, z0, z1) = p;
                    let asked = wg.reader.asked.len() + air_reader.asked.len();
                    self.water.probe_pockets(&mut wg, &mut |x, y, z| air_reader.air(x, y, z), x0, x1, y0, y1, z0, z1);
                    let tiles = |a: i32, b: i32| (a - 1).div_euclid(TILE_SIDE)..=(b + 1).div_euclid(TILE_SIDE);
                    let waits = tiles(z0, z1).any(|tz| tiles(x0, x1).any(|tx| self.water.waits(tx * TILE_SIDE, tz * TILE_SIDE)));
                    if (waits || wg.reader.asked.len() + air_reader.asked.len() > asked) && self.probes.len() < 4096 {
                        self.probes.push(p);
                    }
                }
                if !input.columns.is_empty() || retry || settled > 0 {
                    self.water.pockets.retry();
                }
            }
            if input.rain_m_per_s > 0.0 {
                self.water.rain_on(input.rain_m_per_s / wcell);
            }
            for &[wx, wz, r, s] in &input.disturbances {
                self.water.disturb(wx, wz, r, s);
            }
            for _ in 0..input.steps.max(1) {
                self.water.step(input.dt, input.max_water_tiles, &mut wg);
                if self.water.pockets_on && !self.water.pockets.list.is_empty() {
                    self.water.step_pockets(input.dt, &mut wg, &mut |x, y, z| air_reader.air(x, y, z));
                }
            }
        }

        // 6. Publish tile snapshots, basins/pockets, frozen lava boxes, and newly asked map entries.
        let mut draws = Vec::new();
        let (changed_tiles, lava_changed_tiles) = if input.draws {
            let [sw, sl] = &mut self.sent;
            (
                seen_changes(&mut self.water, false, sw, &mut draws),
                self.lava.as_mut().map_or_else(Vec::new, |l| seen_changes(l, true, sl, &mut draws)),
            )
        } else {
            (
                pack_tile_snapshots(&mut self.water, input.full_snapshot),
                self.lava.as_mut().map_or_else(Vec::new, |l| pack_tile_snapshots(l, input.full_snapshot)),
            )
        };
        let basins = {
            let mut wg = GroundMapReaderGround {
                reader: &mut self.water_ground,
                sea_map: self.sea_map.as_deref(),
                origin_xz,
                cell: wcell,
            };
            self.water.take_basins(input.full_snapshot, &mut wg)
        };
        let asked_water_tiles = self.water_ground.take_asked();
        let asked_lava_tiles = self
            .lava_ground
            .as_mut()
            .map_or_else(Vec::new, GroundMapReader::take_asked);
        let asked_air_blocks = self.air.take_asked();
        for &b in &asked_air_blocks {
            self.pending_air.insert(b);
        }

        if !changed_tiles.is_empty()
            || !lava_changed_tiles.is_empty()
            || !basins.is_empty()
            || !frozen.is_empty()
        {
            self.revision += 1;
        }
        self.taken += 1;
        let caves = (self.water.pockets.stats.cells, self.water.pockets.list.len(), self.water.pockets.stats.volume);
        let pockets = (input.draws && self.taken % 30 == 0 && caves != self.pockets_sent).then(|| {
            self.pockets_sent = caves;
            Box::new(self.water.pockets.clone())
        });
        let cell3 = wcell * wcell * wcell;
        let lava_m3 = self
            .lava
            .as_ref()
            .map_or(0.0, |l| l.stats.amount_cells * l.config.cell.powi(3));

        WaterFrameSnapshot {
            revision: self.revision,
            tick: input.tick,
            active_tiles: self.water.active.len(),
            total_tiles: self.water.tiles.len(),
            changed_tiles,
            lava_changed_tiles,
            basins,
            frozen,
            asked_water_tiles,
            asked_lava_tiles,
            asked_air_blocks,
            water_m3: self.water.stats.amount_cells * cell3,
            lava_m3,
            pocket_cells: self.water.pockets.stats.cells,
            pocket_m3: self.water.pockets.stats.volume * cell3,
            steamed_m3: self.water.stats.steamed_cells * cell3,
            draws,
            pockets,
            stats: self.water.stats,
        }
    }
}

/// Dedicated native OS-thread runner for shallow water, lava, basins, and pockets (runs inline on
/// `wasm32`), keeping fluid simulation completely off the main Rapier/render thread.
#[cfg(not(target_arch = "wasm32"))]
pub struct WaterThread {
    tx_cmd: std::sync::mpsc::Sender<WaterCommand>,
    rx_snap: std::sync::mpsc::Receiver<WaterFrameSnapshot>,
    latest: WaterFrameSnapshot,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl WaterThread {
    /// Spawn a simple single-layer shallow-water thread with a custom ground callback.
    pub fn spawn(
        config: ShallowConfig,
        default_ground: impl Fn(i32, i32) -> f64 + Send + 'static,
    ) -> Self {
        let (tx_cmd, rx_cmd) = std::sync::mpsc::channel::<WaterCommand>();
        let (tx_snap, rx_snap) = std::sync::mpsc::channel::<WaterFrameSnapshot>();
        let handle = std::thread::Builder::new()
            .name("tp-water".to_string())
            .spawn(move || {
                let mut sw = ShallowWater::new(config);
                let mut ground = default_ground;
                let mut rev = 0u64;
                while let Ok(cmd) = rx_cmd.recv() {
                    match cmd {
                        WaterCommand::Pour { wx, wz, volume_m3 } => {
                            sw.pour(wx, wz, volume_m3, &mut ground);
                        }
                        WaterCommand::SetSource { wx, wz, depth_cells } => {
                            sw.set_source(wx, wz, depth_cells, &mut ground);
                        }
                        WaterCommand::SetFlow { wx, wz, rate_l_per_s, drain } => {
                            sw.set_flow(wx, wz, rate_l_per_s, drain, &mut ground);
                        }
                        WaterCommand::StopSource { wx, wz } => sw.stop_source(wx, wz),
                        WaterCommand::AddBasin { wx, wz, level_m, inflow_m3_per_s } => {
                            let (cx, cz) = sw.world_to_col(wx, wz);
                            let cell = sw.config.cell;
                            if let Some(bi) = sw.add_basin(
                                cx,
                                cz,
                                (level_m - sw.origin.y) / cell,
                                BASIN_LIMIT,
                                &mut ground,
                            ) {
                                if inflow_m3_per_s != 0.0 {
                                    sw.basins[bi].inflow = inflow_m3_per_s / cell.powi(3);
                                }
                            }
                        }
                        WaterCommand::AddSpring { lava: false, wx, wz, depth_m, rate_l_per_s, .. } => {
                            let cell = sw.config.cell;
                            match rate_l_per_s {
                                Some(rate) => sw.set_flow(wx, wz, rate, false, &mut ground),
                                None => sw.set_source(wx, wz, depth_m.unwrap_or(0.5) / cell, &mut ground),
                            }
                        }
                        WaterCommand::AddSpring { lava: true, .. } => {}
                        WaterCommand::LayRiver { points, width, depth_m, rate_l_per_s } => {
                            sw.lay_river(&[(&points[..], width)], depth_m, rate_l_per_s, &mut ground);
                        }
                        WaterCommand::RainOn { cells } => {
                            sw.rain_on(cells);
                        }
                        WaterCommand::Hold(columns) => {
                            columns.into_iter().for_each(|(x, z, level)| sw.source_level(x, z, level, &mut ground));
                        }
                        WaterCommand::SetTileGround { tx, tz, ground_cells } => {
                            let tile = sw.ensure_tile(tx, tz, &mut ground);
                            tile.ground = ground_cells;
                            sw.active.insert((tx, tz));
                        }
                        WaterCommand::SetWater { lava, tiles, basins } => {
                            for (tx, tz, d) in tiles.iter().filter(|_| !lava) {
                                sw.set_tile_depth(*tx, *tz, d, &mut ground);
                            }
                            for (id, level) in basins {
                                sw.set_basin_level(id, level);
                            }
                        }
                        WaterCommand::SetCaves(list) => list.iter().for_each(|c| sw.pockets.set(c)),
                        WaterCommand::Step { dt, max_tiles } => {
                            sw.step(dt, max_tiles, &mut ground);
                            if !sw.changed.is_empty() {
                                rev += 1;
                                let snaps = pack_tile_snapshots(&mut sw, false);
                                let basins = sw.take_basins(false, &mut ground);
                                let cell3 = sw.config.cell.powi(3);
                                let _ = tx_snap.send(WaterFrameSnapshot {
                                    revision: rev,
                                    active_tiles: sw.active.len(),
                                    total_tiles: sw.tiles.len(),
                                    changed_tiles: snaps,
                                    basins,
                                    water_m3: sw.stats.amount_cells * cell3,
                                    ..Default::default()
                                });
                            }
                        }
                        WaterCommand::StepWorld(input) => {
                            sw.step(input.dt, input.max_water_tiles, &mut ground);
                            rev += 1;
                            let snaps = pack_tile_snapshots(&mut sw, input.full_snapshot);
                            let basins = sw.take_basins(input.full_snapshot, &mut ground);
                            let cell3 = sw.config.cell.powi(3);
                            let _ = tx_snap.send(WaterFrameSnapshot {
                                revision: rev,
                                tick: input.tick,
                                active_tiles: sw.active.len(),
                                total_tiles: sw.tiles.len(),
                                changed_tiles: snaps,
                                basins,
                                water_m3: sw.stats.amount_cells * cell3,
                                ..Default::default()
                            });
                        }
                    }
                }
            })
            .expect("spawn tp-water thread");
        Self {
            tx_cmd,
            rx_snap,
            latest: WaterFrameSnapshot::default(),
            handle: Some(handle),
        }
    }

    /// Spawn a full mapped off-thread water+lava+basins+pockets worker reading shared
    /// [`GroundMapReader`] and [`AirMapReader`] handles (`water-worker.ts`).
    pub fn spawn_mapped(init: WaterThreadInit) -> Self {
        Self::spawn_runner(WaterRunner::new(init))
    }

    /// Spawn the thread of a runner already made (a scene's water handed over: [`WaterLink::adopt`]).
    pub fn spawn_runner(mut runner: WaterRunner) -> Self {
        let (tx_cmd, rx_cmd) = std::sync::mpsc::channel::<WaterCommand>();
        let (tx_snap, rx_snap) = std::sync::mpsc::channel::<WaterFrameSnapshot>();
        let handle = std::thread::Builder::new()
            .name("tp-water".to_string())
            .spawn(move || {
                while let Ok(cmd) = rx_cmd.recv() {
                    if let Some(snap) = runner.handle(cmd) {
                        let _ = tx_snap.send(snap);
                    }
                }
            })
            .expect("spawn tp-water mapped thread");
        Self {
            tx_cmd,
            rx_snap,
            latest: WaterFrameSnapshot::default(),
            handle: Some(handle),
        }
    }

    pub fn send(&self, cmd: WaterCommand) {
        let _ = self.tx_cmd.send(cmd);
    }

    /// Non-blocking drain of all ready snapshots, returning the latest snapshot.
    pub fn poll_snapshot(&mut self) -> &WaterFrameSnapshot {
        while let Ok(snap) = self.rx_snap.try_recv() {
            self.latest = snap;
        }
        &self.latest
    }

    /// Non-blocking drain of all snapshots queued since the last drain.
    pub fn drain_snapshots(&mut self) -> Vec<WaterFrameSnapshot> {
        let mut out = Vec::new();
        while let Ok(snap) = self.rx_snap.try_recv() {
            self.latest = snap.clone();
            out.push(snap);
        }
        out
    }

    /// The next snapshot ready, given away (its draws are megabytes: not copied).
    pub fn take_snapshot(&mut self) -> Option<WaterFrameSnapshot> {
        self.rx_snap.try_recv().ok()
    }

    /// Block until the next snapshot arrives from the worker thread (deterministic test sync).
    pub fn wait_snapshot(&mut self) -> Option<WaterFrameSnapshot> {
        let snap = self.rx_snap.recv().ok()?;
        self.latest = snap.clone();
        Some(snap)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WaterThread {
    fn drop(&mut self) {
        let (dummy_tx, _) = std::sync::mpsc::channel();
        let _ = std::mem::replace(&mut self.tx_cmd, dummy_tx);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Inline `wasm32` fallback for [`WaterThread`] with identical command/snapshot API.
#[cfg(target_arch = "wasm32")]
pub struct WaterThread {
    mode: WasmWaterMode,
    latest: WaterFrameSnapshot,
    pending_snaps: Vec<WaterFrameSnapshot>,
}

#[cfg(target_arch = "wasm32")]
enum WasmWaterMode {
    Simple {
        sw: ShallowWater,
        ground: Box<dyn FnMut(i32, i32) -> f64>,
    },
    Mapped(Box<WaterRunner>),
}

#[cfg(target_arch = "wasm32")]
impl WaterThread {
    pub fn spawn(
        config: ShallowConfig,
        default_ground: impl Fn(i32, i32) -> f64 + 'static,
    ) -> Self {
        Self {
            mode: WasmWaterMode::Simple {
                sw: ShallowWater::new(config),
                ground: Box::new(default_ground),
            },
            latest: WaterFrameSnapshot::default(),
            pending_snaps: Vec::new(),
        }
    }

    pub fn spawn_mapped(init: WaterThreadInit) -> Self {
        Self::spawn_runner(WaterRunner::new(init))
    }

    pub fn spawn_runner(runner: WaterRunner) -> Self {
        Self {
            mode: WasmWaterMode::Mapped(Box::new(runner)),
            latest: WaterFrameSnapshot::default(),
            pending_snaps: Vec::new(),
        }
    }

    pub fn send(&mut self, cmd: WaterCommand) {
        match &mut self.mode {
            WasmWaterMode::Simple { sw, ground } => {
                let mut g = |x: i32, z: i32| (ground)(x, z);
                match cmd {
                    WaterCommand::Pour { wx, wz, volume_m3 } => sw.pour(wx, wz, volume_m3, &mut g),
                    WaterCommand::SetSource { wx, wz, depth_cells } => {
                        sw.set_source(wx, wz, depth_cells, &mut g)
                    }
                    WaterCommand::SetFlow { wx, wz, rate_l_per_s, drain } => {
                        sw.set_flow(wx, wz, rate_l_per_s, drain, &mut g)
                    }
                    WaterCommand::StopSource { wx, wz } => sw.stop_source(wx, wz),
                    WaterCommand::AddBasin { wx, wz, level_m, inflow_m3_per_s } => {
                        let (cx, cz) = sw.world_to_col(wx, wz);
                        let cell = sw.config.cell;
                        if let Some(bi) = sw.add_basin(
                            cx,
                            cz,
                            (level_m - sw.origin.y) / cell,
                            BASIN_LIMIT,
                            &mut g,
                        ) {
                            if inflow_m3_per_s != 0.0 {
                                sw.basins[bi].inflow = inflow_m3_per_s / cell.powi(3);
                            }
                        }
                    }
                    WaterCommand::AddSpring { lava: false, wx, wz, depth_m, rate_l_per_s, .. } => {
                        let cell = sw.config.cell;
                        match rate_l_per_s {
                            Some(rate) => sw.set_flow(wx, wz, rate, false, &mut g),
                            None => sw.set_source(wx, wz, depth_m.unwrap_or(0.5) / cell, &mut g),
                        }
                    }
                    WaterCommand::AddSpring { lava: true, .. } => {}
                    WaterCommand::LayRiver { points, width, depth_m, rate_l_per_s } => {
                        sw.lay_river(&[(&points[..], width)], depth_m, rate_l_per_s, &mut g);
                    }
                    WaterCommand::RainOn { cells } => sw.rain_on(cells),
                    WaterCommand::Hold(columns) => {
                        columns.into_iter().for_each(|(x, z, level)| sw.source_level(x, z, level, &mut g));
                    }
                    WaterCommand::SetTileGround { tx, tz, ground_cells } => {
                        let tile = sw.ensure_tile(tx, tz, &mut g);
                        tile.ground = ground_cells;
                        sw.active.insert((tx, tz));
                    }
                    WaterCommand::SetWater { lava, tiles, basins } => {
                        for (tx, tz, d) in tiles.iter().filter(|_| !lava) {
                            sw.set_tile_depth(*tx, *tz, d, &mut g);
                        }
                        for (id, level) in basins {
                            sw.set_basin_level(id, level);
                        }
                    }
                    WaterCommand::SetCaves(list) => list.iter().for_each(|c| sw.pockets.set(c)),
                    WaterCommand::Step { dt, max_tiles } => {
                        sw.step(dt, max_tiles, &mut g);
                        if !sw.changed.is_empty() {
                            self.latest.revision += 1;
                            let snap = WaterFrameSnapshot {
                                revision: self.latest.revision,
                                active_tiles: sw.active.len(),
                                total_tiles: sw.tiles.len(),
                                changed_tiles: pack_tile_snapshots(sw, false),
                                basins: sw.take_basins(false, &mut g),
                                water_m3: sw.stats.amount_cells * sw.config.cell.powi(3),
                                ..Default::default()
                            };
                            self.latest = snap.clone();
                            self.pending_snaps.push(snap);
                        }
                    }
                    WaterCommand::StepWorld(input) => {
                        sw.step(input.dt, input.max_water_tiles, &mut g);
                        self.latest.revision += 1;
                        let snap = WaterFrameSnapshot {
                            revision: self.latest.revision,
                            tick: input.tick,
                            active_tiles: sw.active.len(),
                            total_tiles: sw.tiles.len(),
                            changed_tiles: pack_tile_snapshots(sw, input.full_snapshot),
                            basins: sw.take_basins(input.full_snapshot, &mut g),
                            water_m3: sw.stats.amount_cells * sw.config.cell.powi(3),
                            ..Default::default()
                        };
                        self.latest = snap.clone();
                        self.pending_snaps.push(snap);
                    }
                }
            }
            WasmWaterMode::Mapped(runner) => {
                if let Some(snap) = runner.handle(cmd) {
                    self.latest = snap.clone();
                    self.pending_snaps.push(snap);
                }
            }
        }
    }

    pub fn poll_snapshot(&mut self) -> &WaterFrameSnapshot {
        &self.latest
    }

    pub fn drain_snapshots(&mut self) -> Vec<WaterFrameSnapshot> {
        std::mem::take(&mut self.pending_snaps)
    }

    pub fn take_snapshot(&mut self) -> Option<WaterFrameSnapshot> {
        (!self.pending_snaps.is_empty()).then(|| self.pending_snaps.remove(0))
    }

    pub fn wait_snapshot(&mut self) -> Option<WaterFrameSnapshot> {
        if !self.pending_snaps.is_empty() {
            Some(self.pending_snaps.remove(0))
        } else {
            Some(self.latest.clone())
        }
    }
}

/// Mirror of the latest water surface & basins published by an off-thread [`WaterThread`],
/// allowing main-thread buoyancy/query checks (`water-link.ts:mirror`).
#[derive(Debug, Clone, Default)]
pub struct WaterMirror {
    pub origin: DVec3,
    pub cell: f64,
    pub tiles: FxHashMap<(i32, i32), WaterTileSnapshot>,
    pub basins: FxHashMap<usize, BasinMessage>,
    /// Its tiles kept by the caller (`ShallowWater::mirror`).
    pub basins_only: bool,
}

impl WaterMirror {
    pub fn new(origin: DVec3, cell: f64) -> Self {
        Self {
            origin,
            cell,
            tiles: FxHashMap::default(),
            basins: FxHashMap::default(),
            basins_only: false,
        }
    }

    pub fn apply(&mut self, snap: &WaterFrameSnapshot) {
        for t in snap.changed_tiles.iter().filter(|_| !self.basins_only) {
            self.tiles.insert((t.tx, t.tz), t.clone());
        }
        // (a message holds only what changed: its level, the tiles whose ground did; a pocket joined to another: gone)
        for b in &snap.basins {
            if b.level <= -1e8 && b.tiles.is_empty() {
                self.basins.remove(&b.id);
                continue;
            }
            match self.basins.get_mut(&b.id) {
                None => {
                    self.basins.insert(b.id, b.clone());
                }
                Some(old) => {
                    old.level = b.level;
                    old.hollow |= b.hollow;
                    for t in &b.tiles {
                        match old.tiles.iter_mut().find(|o| o.key == t.key) {
                            Some(o) => *o = t.clone(),
                            None => old.tiles.push(t.clone()),
                        }
                    }
                }
            }
        }
    }


    /// Water surface elevation (world m) at `(wx, wz)`, or `None` if dry (`depth <= 0.05 cells`).
    pub fn level_at(&self, wx: f64, wz: f64) -> Option<f64> {
        let cx = ((wx - self.origin.x) / self.cell).floor() as i32;
        let cz = ((wz - self.origin.z) / self.cell).floor() as i32;
        let tx = cx.div_euclid(TILE_SIDE);
        let tz = cz.div_euclid(TILE_SIDE);
        let i = col_index(cx, cz);
        let min_depth_m = 0.05 * self.cell;
        if let Some(t) = self.tiles.get(&(tx, tz)) {
            if t.depth_m[i] as f64 > min_depth_m {
                return Some(self.origin.y + t.ground_m[i] as f64 + t.depth_m[i] as f64);
            }
        }
        // Check active lake basins (id < POCKET) whose tile mask covers `(cx, cz)`.
        for b in self.basins.values() {
            if b.id >= crate::basins::POCKET {
                continue;
            }
            for bt in &b.tiles {
                if bt.key == (tx, tz) && (bt.mask[i >> 5] & (1u32 << (i & 31))) != 0 {
                    let level_m = self.origin.y + b.level * self.cell;
                    let ground_m = self.origin.y + bt.ground[i] as f64 * self.cell;
                    if level_m > ground_m {
                        return Some(level_m);
                    }
                }
            }
        }
        None
    }
}

/// A tile's ground as its layer read it, for the map it is handed to.
struct TileSource<'a>(&'a crate::shallow::WaterTile);

impl GroundMapSource for TileSource<'_> {
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        self.0.ground[col_index(x, z)]
    }
    fn soak(&mut self, x: i32, z: i32) -> f32 {
        self.0.soak[col_index(x, z)]
    }
    fn sea(&mut self, x: i32, z: i32) -> bool {
        self.0.is_sea(col_index(x, z))
    }
}

/// A writer sees one terrain snapshot during a post. Adjacent edits often cover
/// the same water cells. Keep only the previous inclusive box, never a hull:
/// no unedited cell is touched, even across a gap between two distant edits.
#[derive(Default)]
struct LastPatch<const N: usize>(Option<([i32; N], [i32; N])>);

impl<const N: usize> LastPatch<N> {
    fn refresh(&mut self, mut lo: [i32; N], mut hi: [i32; N], mut visit: impl FnMut([i32; N], [i32; N])) {
        if (0..N).any(|i| lo[i] > hi[i]) {
            return;
        }
        let Some((a, b)) = self.0.replace((lo, hi)) else { return visit(lo, hi) };
        if (0..N).any(|i| hi[i] < a[i] || lo[i] > b[i]) {
            return visit(lo, hi);
        }
        // Peel off up to two disjoint slabs per axis, leaving the intersection.
        for i in 0..N {
            if lo[i] < a[i] {
                let mut end = hi;
                end[i] = a[i] - 1;
                visit(lo, end);
                lo[i] = a[i];
            }
            if hi[i] > b[i] {
                let mut start = lo;
                start[i] = b[i] + 1;
                visit(start, hi);
                hi[i] = b[i];
            }
        }
    }
}

#[test]
fn edit_refresh_covers_exact_difference_without_touching_gaps() {
    let boxes = [
        ([-2, 1, -3], [3, 5, 0]),
        ([-2, 1, -3], [3, 5, 0]),
        ([-4, -1, -4], [4, 6, 1]),
        ([4, 3, 0], [5, 5, 2]),
        ([18, 19, -20], [20, 20, -17]),
        ([19, 20, -18], [19, 20, -18]),
        ([i32::MIN, 0, 0], [i32::MIN + 1, 0, 0]),
        ([i32::MAX, 0, 0], [i32::MAX, 0, 0]),
    ];
    let mut previous = rustc_hash::FxHashSet::default();
    let mut patch = LastPatch::default();
    for (lo, hi) in boxes {
        let mut got = rustc_hash::FxHashSet::default();
        patch.refresh(lo, hi, |[x, y, z], [u, v, w]| {
            for a in x..=u {
                for b in y..=v {
                    for c in z..=w {
                        assert!(got.insert([a, b, c]));
                    }
                }
            }
        });
        let mut current = rustc_hash::FxHashSet::default();
        for a in lo[0]..=hi[0] {
            for b in lo[1]..=hi[1] {
                for c in lo[2]..=hi[2] {
                    current.insert([a, b, c]);
                }
            }
        }
        assert_eq!(got, current.difference(&previous).copied().collect());
        previous = current;
    }
}

/// Authority-side bridge to an off-thread [`WaterThread`] (`src/engine/physics/water-link.ts`).
///
/// Owns the writer-side [`GroundMap`]s (water & optional lava) and [`AirMap`], services tile/block
/// requests from the worker thread, refreshes edited/ground regions, mirrors surface elevations,
/// and collects solidified lava rock boxes (`frozen`).
pub struct WaterLink {
    pub origin: DVec3,
    pub cell: f64,
    pub lava_cell: Option<f64>,
    pub ground: GroundMap,
    pub lava_ground: Option<GroundMap>,
    pub air: AirMap,
    pub thread: WaterThread,
    pub mirror: WaterMirror,
    pub frozen: Vec<f64>,
    pub asked_water: OrderedSet<(i32, i32)>,
    pub asked_lava: OrderedSet<(i32, i32)>,
    pub asked_air: OrderedSet<(i32, i32, i32)>,
    pub posted: u64,
    pub received: u64,
    pub last_stats: WaterFrameSnapshot,
}

impl WaterLink {
    /// Create shared writer maps and spawn the linked off-thread [`WaterThread`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        origin: DVec3,
        water_config: ShallowConfig,
        lava_config: Option<ShallowConfig>,
        sea_level_cells: Option<f64>,
        sea_map: Option<Arc<SeaMap>>,
        sea_mapped: bool,
        soaks: bool,
        pockets_on: bool,
    ) -> Self {
        let cell = water_config.cell;
        let lava_cell = lava_config.map(|c| c.cell);
        let ground = GroundMap::new(256, soaks, sea_mapped && sea_map.is_some());
        let lava_ground = lava_config.map(|_| GroundMap::new(64, false, false));
        let air = AirMap::new(64);
        let init = WaterThreadInit {
            origin,
            water_config,
            lava_config,
            sea_level_cells,
            sea_map,
            sea_mapped,
            soaks,
            pockets_on,
            water_ground: ground.attach(),
            lava_ground: lava_ground.as_ref().map(GroundMap::attach),
            air: air.attach(),
        };
        let thread = WaterThread::spawn_mapped(init);
        let mirror = WaterMirror::new(origin, cell);
        Self {
            origin,
            cell,
            lava_cell,
            ground,
            lava_ground,
            air,
            thread,
            mirror,
            frozen: Vec::new(),
            asked_water: OrderedSet::default(),
            asked_lava: OrderedSet::default(),
            asked_air: OrderedSet::default(),
            posted: 0,
            received: 0,
            last_stats: WaterFrameSnapshot::default(),
        }
    }

    /// The thread of a world's water and lava as they are, handed over whole (their tiles' ground given to the maps as they read it, never
    /// read again), with the springs that stop (`(lava, x, z, until)`) and the lava's tiles to look at.
    pub fn adopt(mut water: ShallowWater, lava: Option<ShallowWater>, springs: Vec<(bool, f64, f64, f64)>, lava_tiles: Vec<(i32, i32)>) -> Self {
        let (origin, cell) = (water.origin, water.config.cell);
        let (soaks, sea) = (water.soaks, water.sea_level_cells.is_some() && water.sea_mapped && water.sea_map.is_some());
        let map_of = |w: &mut ShallowWater, soaks: bool, sea: bool| {
            let mut map = GroundMap::new(w.tiles.len().max(256), soaks, sea);
            for (tx, tz) in w.tile_keys() {
                let Some(t) = w.tiles.get_mut(&(tx, tz)) else { continue };
                t.slot = Some(map.ask(tx, tz, &mut TileSource(t)));
            }
            map
        };
        let ground = map_of(&mut water, soaks, sea);
        // (the lakes whole are sent by the world's copy: their ground, where no tile is, has not come here and read as a wall, and they were
        // not drawn; from here their levels)
        for b in water.basins.iter_mut() {
            b.sent = true;
            b.sent_level = b.level;
            b.changed_tiles.clear();
        }
        let mut lava = lava;
        let lava_cell = lava.as_ref().map(|l| l.config.cell);
        let lava_ground = lava.as_mut().map(|l| map_of(l, false, false));
        let air = AirMap::new(64);
        let runner = WaterRunner {
            origin,
            sea_map: water.sea_map.clone(),
            water,
            lava,
            water_ground: ground.attach(),
            lava_ground: lava_ground.as_ref().map(GroundMap::attach),
            air: air.attach(),
            springs,
            lava_tiles,
            pending_air: OrderedSet::default(),
            revision: 0,
            sent: Default::default(),
            pockets_sent: (0, 0, 0.0),
            taken: 0,
            probes: Vec::new(),
        };
        Self {
            origin,
            cell,
            lava_cell,
            ground,
            lava_ground,
            air,
            thread: WaterThread::spawn_runner(runner),
            mirror: WaterMirror { basins_only: true, ..WaterMirror::new(origin, cell) },
            frozen: Vec::new(),
            asked_water: OrderedSet::default(),
            asked_lava: OrderedSet::default(),
            asked_air: OrderedSet::default(),
            posted: 0,
            received: 0,
            last_stats: WaterFrameSnapshot::default(),
        }
    }

    /// Queue a command for the worker thread, pre-populating the target column's tile in `ground`
    /// first (`water-link.ts:command`).
    pub fn command<S: GroundMapSource + ?Sized>(&mut self, cmd: WaterCommand, water_src: &mut S) {
        match &cmd {
            WaterCommand::Pour { wx, wz, .. }
            | WaterCommand::SetSource { wx, wz, .. }
            | WaterCommand::SetFlow { wx, wz, .. }
            | WaterCommand::AddBasin { wx, wz, .. }
            | WaterCommand::AddSpring { lava: false, wx, wz, .. } => {
                let cx = ((wx - self.origin.x) / self.cell).floor() as i32;
                let cz = ((wz - self.origin.z) / self.cell).floor() as i32;
                self.ground.ask(cx.div_euclid(TILE_SIDE), cz.div_euclid(TILE_SIDE), water_src);
            }
            _ => {}
        }
        self.thread.send(cmd);
    }

    /// Tiles' water (or lava) and basins' levels set ([`WaterCommand::SetWater`]), the tiles' ground given first (`src`: that layer's).
    pub fn set_water<S: GroundMapSource + ?Sized>(&mut self, lava: bool, tiles: Vec<(i32, i32, Box<[f32; 256]>)>, basins: Vec<(usize, f64)>, src: &mut S) {
        let ground = if lava { self.lava_ground.as_mut() } else { Some(&mut self.ground) };
        let Some(ground) = ground else { return };
        for (tx, tz, _) in &tiles {
            ground.ask(*tx, *tz, src);
        }
        self.thread.send(WaterCommand::SetWater { lava, tiles, basins });
    }

    /// Queue a lava spring, pre-populating its tile in `lava_ground`.
    pub fn lava_spring<S: GroundMapSource + ?Sized>(
        &mut self,
        wx: f64,
        wz: f64,
        depth_m: Option<f64>,
        rate_l_per_s: Option<f64>,
        until_s: Option<f64>,
        lava_src: &mut S,
    ) {
        if let (Some(lg), Some(lc)) = (self.lava_ground.as_mut(), self.lava_cell) {
            let cx = ((wx - self.origin.x) / lc).floor() as i32;
            let cz = ((wz - self.origin.z) / lc).floor() as i32;
            lg.ask(cx.div_euclid(TILE_SIDE), cz.div_euclid(TILE_SIDE), lava_src);
        }
        self.thread.send(WaterCommand::AddSpring {
            lava: true,
            wx,
            wz,
            depth_m,
            rate_l_per_s,
            until_s,
        });
    }

    /// Ingest any snapshots already emitted by the worker thread without blocking.
    pub fn poll(&mut self) -> Vec<WaterFrameSnapshot> {
        let mut snaps = Vec::new();
        while let Some(snap) = self.thread.take_snapshot() {
            self.ingest(&snap);
            snaps.push(snap);
        }
        snaps
    }

    /// Block until all posted steps have been answered by the worker (`water-worker.test.mjs:answered`).
    pub fn sync(&mut self) -> Vec<WaterFrameSnapshot> {
        let mut out = self.poll();
        while self.received < self.posted {
            let Some(snap) = self.thread.wait_snapshot() else {
                break;
            };
            self.ingest(&snap);
            out.push(snap);
        }
        out
    }

    fn ingest(&mut self, snap: &WaterFrameSnapshot) {
        self.received += 1;
        self.mirror.apply(snap);
        if !snap.frozen.is_empty() {
            self.frozen.extend_from_slice(&snap.frozen);
        }
        for &k in &snap.asked_water_tiles {
            self.asked_water.insert(k);
        }
        for &k in &snap.asked_lava_tiles {
            self.asked_lava.insert(k);
        }
        for &k in &snap.asked_air_blocks {
            self.asked_air.insert(k);
        }
        // (its counts only: its tiles and draws are the caller's)
        self.last_stats = WaterFrameSnapshot {
            revision: snap.revision,
            tick: snap.tick,
            active_tiles: snap.active_tiles,
            total_tiles: snap.total_tiles,
            water_m3: snap.water_m3,
            lava_m3: snap.lava_m3,
            pocket_cells: snap.pocket_cells,
            pocket_m3: snap.pocket_m3,
            steamed_m3: snap.steamed_m3,
            stats: snap.stats,
            ..Default::default()
        };
    }

    /// [`Self::post`] after what the worker answered is taken in (`water-link.ts:step`).
    pub fn step<WS, LS, AS>(
        &mut self,
        input: WaterStepInput,
        water_src: &mut WS,
        lava_src: Option<&mut LS>,
        air_src: &mut AS,
        fill_budget: usize,
    ) where
        WS: GroundMapSource + ?Sized,
        LS: GroundMapSource + ?Sized,
        AS: AirMapSource + ?Sized,
    {
        self.poll();
        self.post(input, water_src, lava_src, air_src, fill_budget);
    }

    /// Service pending map requests (up to `fill_budget` tiles/blocks), refresh edited regions on
    /// the writer maps, and dispatch the next step to the off-thread worker.
    /// Each source describes one snapshot throughout this call. Repeated samples
    /// can be reused here. The worker receives every edit in the original order.
    pub fn post<WS, LS, AS>(
        &mut self,
        input: WaterStepInput,
        water_src: &mut WS,
        mut lava_src: Option<&mut LS>,
        air_src: &mut AS,
        fill_budget: usize,
    ) where
        WS: GroundMapSource + ?Sized,
        LS: GroundMapSource + ?Sized,
        AS: AirMapSource + ?Sized,
    {

        // 1. Fulfill worker tile/block requests (ground tiles first, then air blocks).
        let mut filled = 0usize;
        let water_keys = self.asked_water.to_vec();
        for (tx, tz) in water_keys {
            if filled >= fill_budget {
                break;
            }
            self.asked_water.remove(&(tx, tz));
            self.ground.ask(tx, tz, water_src);
            filled += 1;
        }
        if let (Some(lg), Some(lsrc)) = (self.lava_ground.as_mut(), lava_src.as_deref_mut()) {
            let lava_keys = self.asked_lava.to_vec();
            for (tx, tz) in lava_keys {
                if filled >= fill_budget {
                    break;
                }
                self.asked_lava.remove(&(tx, tz));
                lg.ask(tx, tz, lsrc);
                filled += 1;
            }
        }
        let air_keys = self.asked_air.to_vec();
        for (bx, by, bz) in air_keys {
            if filled >= fill_budget {
                break;
            }
            self.asked_air.remove(&(bx, by, bz));
            self.air.ask(bx, by, bz, air_src);
            filled += 1;
        }

        // 2. Refresh writer maps where terrain changed (`edits` + `ground`).
        let mut ground_patch = LastPatch::default();
        let mut lava_patch = LastPatch::default();
        let mut air_patch = LastPatch::default();
        let o = self.origin;
        let c = self.cell;
        for &(p, r) in &input.edits {
            let x0 = ((p.x - r - o.x) / c).floor() as i32;
            let x1 = ((p.x + r - o.x) / c).floor() as i32;
            let y0 = ((p.y - r - o.y) / c).floor() as i32;
            let y1 = ((p.y + r - o.y) / c).floor() as i32;
            let z0 = ((p.z - r - o.z) / c).floor() as i32;
            let z1 = ((p.z + r - o.z) / c).floor() as i32;
            ground_patch.refresh([x0, z0], [x1, z1], |[x, z], [u, w]| {
                self.ground.refresh(x, u, z, w, water_src);
            });
            for bz in ((z0 - 1) >> 4)..=((z1 + 1) >> 4) {
                for by in (y0 >> 4)..=(y1 >> 4) {
                    for bx in ((x0 - 1) >> 4)..=((x1 + 1) >> 4) {
                        self.air.ask(bx, by, bz, air_src);
                    }
                }
            }
            air_patch.refresh([x0 - 1, y0, z0 - 1], [x1 + 1, y1, z1 + 1], |[x, y, z], [u, v, w]| {
                self.air.refresh(x, u, y, v, z, w, air_src);
            });
            if let (Some(lg), Some(lc), Some(lsrc)) =
                (self.lava_ground.as_mut(), self.lava_cell, lava_src.as_deref_mut())
            {
                let lx0 = ((p.x - r - o.x) / lc).floor() as i32;
                let lx1 = ((p.x + r - o.x) / lc).floor() as i32;
                let lz0 = ((p.z - r - o.z) / lc).floor() as i32;
                let lz1 = ((p.z + r - o.z) / lc).floor() as i32;
                lava_patch.refresh([lx0, lz0], [lx1, lz1], |[x, z], [u, w]| {
                    lg.refresh(x, u, z, w, lsrc);
                });
            }
        }
        for &(p, r) in &input.ground {
            let x0 = ((p.x - r - o.x) / c).floor() as i32;
            let x1 = ((p.x + r - o.x) / c).floor() as i32;
            let z0 = ((p.z - r - o.z) / c).floor() as i32;
            let z1 = ((p.z + r - o.z) / c).floor() as i32;
            ground_patch.refresh([x0, z0], [x1, z1], |[x, z], [u, w]| {
                self.ground.refresh(x, u, z, w, water_src);
            });
        }

        self.thread.send(WaterCommand::StepWorld(input));
        self.posted += 1;
    }

    /// Take solidified lava rock boxes `[x, z, y, h, c, ...]` for the world to write as stone.
    pub fn take_frozen(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.frozen)
    }

    /// Current worker lag in steps (`posted - received`).
    #[inline]
    pub fn lag(&self) -> u64 {
        self.posted.saturating_sub(self.received)
    }
}
