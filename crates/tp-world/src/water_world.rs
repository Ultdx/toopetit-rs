//! What the water reads of the world and what it is given each step (`voxel-world.ts`: `layerSource`, `groundOf`, `porosity`,
//! `terrainAir`, `waterInput`, `waterLevelAt`, `setRock`; `water-thread.ts:step`, `setLava`).
//!
//! The water's columns and heights count from the terrain's origin, as the oracle's (cells of `cell` m; its `O`): a column's ground
//! is the top of the loaded column at the cell's centre (the generator's height where none is loaded, a deep hole where the column
//! holds nothing), its infiltration its top matter's share of `water.infiltration`, its sea's columns those of the sea map. Each step
//! the scene's water is set up on the first step (`ensure_water_setup`), then given the boxes edited (`edits`: a command's point and
//! radius, ground read again, tiles woken and made, caves probed), the ground traces pressed (`ground`: read again in existing water
//! tiles only), the columns arrived (four a step, their caves probed; unloaded columns re-probed if they return) and the columns just
//! wet; then the lava steps and sets to rock (`set_lava` -> `set_rock`), timed springs expire, the water steps, then its pockets.

use std::collections::VecDeque;
use std::sync::Arc;

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::shallow::{Ground, SeaMap, ShallowConfig, ShallowWater};
use tp_physics::{BASIN_LIMIT, BasinMessage};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette};

use crate::commands::CommandOutcome;
use crate::terrain_stream::{COL_SIDE, COL_SIZE_M, TerrainColumn, TerrainStream};
use tp_voxel::VOXEL as VOXEL_SIZE_M;
use crate::world::VoxelWorld;

/// JS `Math.round(x)` (halves toward +infinity) to match `voxel-world.ts:setRock` voxel bounds.
#[inline]
fn js_round(x: f64) -> i32 {
    if x < 0.0 && (x - x.floor()) == 0.5 {
        x.ceil() as i32
    } else if x >= 0.0 && (x - x.floor()) == 0.5 {
        x.ceil() as i32
    } else {
        x.round() as i32
    }
}

/// Scene water specification held at load and applied on the first [`VoxelWorld::step_water`] (`water-thread.ts:setup`).
#[derive(Debug, Clone)]
pub struct PendingWaterSetup {
    pub spec: tp_scene::format::SceneWater,
    pub rivers: Vec<tp_scene::RiverParams>,
}

/// How porous a matter is (`voxel-world.ts:SOAK`): its share of the infiltration.
const SOAK: [(&str, f64); 8] =
    [("sand", 3.0), ("gravel", 2.0), ("soil", 1.0), ("snow", 1.0), ("grass", 0.7), ("foliage", 1.0), ("limestone", 0.1), ("stone", 0.02)];

fn soak_of(id: &str) -> f64 {
    SOAK.iter().find(|(k, _)| *k == id).map_or(0.0, |(_, v)| *v)
}

/// The infiltration of the terrain's surface (`porosity`): `rate` m/s (`water.infiltration`, 0.3 mm/s by default) times its top
/// matter's share; where no column is loaded the generator's strata by height, else its surface, else the terrain's material.
#[derive(Debug, Clone, Default)]
pub struct SoakRule {
    pub rate: f64,
    /// `(up_to, surface)`: under `up_to` voxels from the origin, `surface` (`strata`).
    pub strata: Vec<(f64, String)>,
    pub surface: Option<String>,
    pub material: Option<String>,
}

/// What the world gives its water besides its scene (`waterEdits`, `waterGround`, `waterProbeQueue`, `lavaTiles`, `frozen`).
#[derive(Debug, Default)]
pub struct WaterInput {
    /// Boxes of matter edited since the last step (point, radius; m): the ground read again, tiles woken and made, caves probed.
    pub edits: Vec<(DVec3, f64)>,
    /// Ground traces pressed since the last step (point, radius; m): read again in existing water tiles only (`waterGround`).
    pub ground: Vec<(DVec3, f64)>,
    /// The columns to look at for caves open on the water, four a step (`waterProbeQueue`), and those looked at.
    pub queue: VecDeque<(i32, i32)>,
    pub probed: FxHashSet<(i32, i32)>,
    /// The terrain's infiltration (`None`: none, `water.infiltration` 0).
    pub soak: Option<SoakRule>,
    /// Scene water setup deferred until the first [`VoxelWorld::step_water`] (`water-thread.ts:setup`).
    pub pending: Option<PendingWaterSetup>,
    /// Whether the deferred scene water setup has run (`water-thread.ts:set`).
    pub set: bool,
    /// Rotation queue of lava tiles inspected four per step by [`tp_physics::set_lava`] (`water-thread.ts:lavaTiles`).
    pub lava_tiles: Vec<(i32, i32)>,
    /// Lava rock boxes `[x, z, y, h, c, ...]` waiting to be written into columns (unloaded columns keep theirs until loaded, capped at 20,000 floats).
    pub frozen: Vec<f64>,
    /// The Spring tool's springs (`springs.rs`), where they rise.
    pub user_springs: Vec<DVec3>,
    /// The rivers standing in their beds (`standing_rivers.rs`).
    pub standing: Option<crate::standing_rivers::StandingRivers>,
    /// The water on its own thread (`water_off.rs`); none: stepped in the world's step.
    pub off: Option<Box<crate::water_off::WaterOff>>,
}

/// The ground, infiltration and sea's columns of a layer of `cell` m (`layerSource`; `groundOf`, `soakAt`, `seaAt`), in cells from
/// the terrain's origin.
pub struct WorldGround<'a> {
    terrain: &'a TerrainStream,
    palette: &'a Palette,
    soak: Option<&'a SoakRule>,
    cell: f64,
    origin: DVec3,
    /// The sea map and level (m): `seaAt`; the sea past the map (`ShallowWater::sea_past`).
    sea: Option<(Arc<SeaMap>, f64)>,
    sea_past: bool,
}

/// The ground of `layer` over `terrain` (its infiltration when `soak` is given: the water's, never the lava's).
pub fn layer_ground<'a>(terrain: &'a TerrainStream, palette: &'a Palette, soak: Option<&'a SoakRule>, layer: &ShallowWater) -> WorldGround<'a> {
    WorldGround {
        terrain,
        palette,
        soak: soak.filter(|s| s.rate > 0.0),
        cell: layer.config.cell,
        origin: layer.origin,
        sea: layer.sea_map.clone().filter(|_| layer.sea_mapped).zip(layer.sea_level_cells.map(|l| layer.origin.y + l * layer.config.cell)),
        sea_past: layer.sea_past,
    }
}

/// Whether no matter of the loaded column under world `(x, z)` reaches `level` (m), by its highest brick layer with matter
/// (`TerrainField.below`); false when it may, or when no column is loaded there.
pub fn column_below(terrain: &TerrainStream, x: f64, z: f64, level: f64) -> bool {
    let o = terrain.origin;
    let (cx, cz) = (((x - o.x) / COL_SIZE_M).floor() as i32, ((z - o.z) / COL_SIZE_M).floor() as i32);
    let Some(col) = terrain.columns.get(&(cx, cz)) else { return false };
    let v = &col.volume;
    let mut top = 0;
    let mut by = (v.dims.y + 15) / 16 - 1;
    while by >= 0 && top == 0 {
        for k in 0..((COL_SIDE / 16) * (COL_SIDE / 16)) {
            if v.has_brick(BrickKey::new((k % (COL_SIDE / 16)) as u32, by as u32, (k / (COL_SIDE / 16)) as u32)) {
                top = v.dims.y.min(by * 16 + 16);
                break;
            }
        }
        by -= 1;
    }
    o.y + col.y_min_cm as f64 * 0.01 + top as f64 * 0.01 < level
}

/// The top of the loaded column's voxels at `(lx, lz)` (`SparseVolume.columnTop`): the height over its highest solid cell, 0 none.
fn column_top(col: &TerrainColumn, lx: i32, lz: i32) -> i32 {
    let v = &col.volume;
    let mut y = v.dims.y - 1;
    while y >= 0 {
        if !v.has_brick(BrickKey::new((lx / 16) as u32, (y / 16) as u32, (lz / 16) as u32)) {
            y = (y / 16) * 16 - 1;
            continue;
        }
        if v.get(lx, y, lz) != 0 {
            return y + 1;
        }
        y -= 1;
    }
    0
}

/// The loaded column under world `(x, z)` (`chunkOf`), its world position and the voxel of the point in it (`min(63, floor((x -
/// position) * 100))`, the oracle's own arithmetic: a cell's centre falls on a voxel's edge).
fn column_at(terrain: &TerrainStream, x: f64, z: f64) -> Option<(&TerrainColumn, DVec3, i32, i32)> {
    let o = terrain.origin;
    let (cx, cz) = (((x - o.x) / COL_SIZE_M).floor() as i32, ((z - o.z) / COL_SIZE_M).floor() as i32);
    let col = terrain.columns.get(&(cx, cz))?;
    let p = DVec3::new(o.x + cx as f64 * COL_SIZE_M, o.y + col.y_min_cm as f64 * 0.01, o.z + cz as f64 * COL_SIZE_M);
    let lx = (((x - p.x) * 100.0).floor() as i32).min(COL_SIDE - 1);
    let lz = (((z - p.z) * 100.0).floor() as i32).min(COL_SIDE - 1);
    Some((col, p, lx, lz))
}

/// The terrain's surface at world `(x, z)` (`TerrainField.surfaceAt`): the loaded column's top (`None` when it holds nothing there),
/// else the generator's height (`pristineHeight`).
pub fn surface_at(terrain: &TerrainStream, x: f64, z: f64) -> Option<f64> {
    match column_at(terrain, x, z) {
        Some((col, p, lx, lz)) => {
            let top = column_top(col, lx, lz);
            (top != 0).then(|| p.y + top as f64 * 0.01)
        }
        None => terrain.job_ro.as_ref().and_then(|j| j.height_at_world(x, z)),
    }
}

/// Whether a world point is air in the terrain's columns (`terrainAir`): `None` where no column is loaded (a pocket's wall), matter
/// under a column's stack.
pub fn terrain_air(terrain: &TerrainStream, x: f64, y: f64, z: f64) -> Option<bool> {
    let (col, p, lx, lz) = column_at(terrain, x, z)?;
    let ly = ((y - p.y) * 100.0).floor() as i64;
    if ly < 0 {
        return Some(false);
    }
    Some(ly >= col.volume.dims.y as i64 || col.volume.get(lx, ly as i32, lz) == 0)
}

impl WorldGround<'_> {
    /// How porous the surface is at world `(x, z)` (`porosity`).
    fn porosity(&self, x: f64, z: f64) -> f64 {
        let Some(rule) = self.soak else { return 0.0 };
        match column_at(self.terrain, x, z) {
            Some((col, _, lx, lz)) => {
                let top = column_top(col, lx, lz);
                if top == 0 {
                    return 0.0;
                }
                let e = col.volume.get(lx, top - 1, lz);
                self.palette.material(self.palette.matter_of(e)).map_or(0.0, |m| soak_of(&m.id))
            }
            None => {
                let h = (surface_at(self.terrain, x, z).unwrap_or(0.0) - self.terrain.origin.y) * 100.0;
                let m = rule.strata.iter().find(|(up, _)| h < *up).map(|(_, s)| s.as_str()).or(rule.surface.as_deref()).or(rule.material.as_deref());
                m.map_or(0.0, soak_of)
            }
        }
    }
}

impl Ground for WorldGround<'_> {
    /// `groundOf`: the surface at the cell's centre (cells, not rounded); a column without matter a deep hole.
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        let o = self.origin;
        let s = surface_at(self.terrain, o.x + (x as f64 + 0.5) * self.cell, o.z + (z as f64 + 0.5) * self.cell);
        match s {
            None => -1000.0 / (self.cell / 0.08),
            Some(s) => (s - o.y) / self.cell,
        }
    }
    /// `soakAt`: the infiltration (cells a second).
    fn soak(&mut self, x: i32, z: i32) -> f64 {
        let Some(rule) = self.soak else { return 0.0 };
        let o = self.origin;
        (rule.rate * self.porosity(o.x + (x as f64 + 0.5) * self.cell, o.z + (z as f64 + 0.5) * self.cell)) / self.cell
    }
    /// `seaAt`: the generated ground under the level, near the reached sea (`SeaMap.at`).
    fn sea_at(&mut self, x: i32, z: i32) -> Option<bool> {
        let (map, level) = self.sea.as_ref()?;
        let o = self.origin;
        let (wx, wz) = (o.x + (x as f64 + 0.5) * self.cell, o.z + (z as f64 + 0.5) * self.cell);
        if !map.near(wx, wz) && !(self.sea_past && map.past(wx, wz)) {
            return Some(false);
        }
        let h = self.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(wx, wz));
        Some(h.is_none_or(|h| h < *level))
    }
}

/// [`tp_physics::AirMapSource`] over loaded terrain columns for off-thread [`tp_physics::AirMap`]
/// population and refresh (`voxel-world.ts:terrainAir`).
pub struct WorldAirSource<'a> {
    terrain: &'a TerrainStream,
    origin: DVec3,
    cell: f64,
}

impl<'a> WorldAirSource<'a> {
    pub(crate) fn new(terrain: &'a TerrainStream, origin: DVec3, cell: f64) -> Self {
        Self { terrain, origin, cell }
    }
}

impl tp_physics::AirMapSource for WorldAirSource<'_> {
    #[inline]
    fn air(&mut self, x: i32, y: i32, z: i32) -> Option<bool> {
        let o = self.origin;
        let c = self.cell;
        terrain_air(
            self.terrain,
            o.x + (x as f64 + 0.5) * c,
            o.y + (y as f64 + 0.5) * c,
            o.z + (z as f64 + 0.5) * c,
        )
    }
}

impl VoxelWorld {
    /// The water's ground (its infiltration and sea's columns with it).
    pub fn water_ground(&self) -> WorldGround<'_> {
        layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water)
    }

    /// The water pockets' air source over loaded terrain columns (`AirMapSource`).
    pub fn water_air(&self) -> WorldAirSource<'_> {
        WorldAirSource {
            terrain: &self.terrain,
            origin: self.water.origin,
            cell: self.water.config.cell,
        }
    }

    /// A water command (`water-thread.ts:command`): from it on the scene has water (`hasWater`), a dry one too (its bodies float, its
    /// fires and its edits know of the water).
    pub(crate) fn water_command(&mut self, command: tp_physics::WaterCommand) -> CommandOutcome {
        use tp_physics::WaterCommand as W;
        self.has_water = true;
        if self.water_input.off.is_some() {
            self.send_water(command);
            return CommandOutcome::Ok;
        }
        let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
        match command {
            W::Pour { wx, wz, volume_m3 } => self.water.pour(wx, wz, volume_m3, &mut g),
            W::SetSource { wx, wz, depth_cells } => self.water.set_source(wx, wz, depth_cells, &mut g),
            W::SetFlow { wx, wz, rate_l_per_s, drain } => self.water.set_flow(wx, wz, rate_l_per_s, drain, &mut g),
            W::StopSource { wx, wz } => self.water.stop_source(wx, wz),
            _ => return CommandOutcome::Refused("Not a water command of the world's".into()),
        }
        CommandOutcome::Ok
    }

    /// Whether the world has water to tell of its edits (`hasWater`).
    pub(crate) fn holds_water(&self) -> bool {
        self.has_water || !self.water.tiles.is_empty() || !self.water.basins.is_empty()
    }

    /// The matter in a box around `point` (radius `r`, m) changed (`waterEdits`): the water reads its ground again there before its
    /// next step, wakes and makes its tiles, looks for caves opened on it.
    pub fn note_water_edit(&mut self, point: DVec3, r: f64) {
        if self.holds_water() {
            self.water_input.edits.push((point, r));
        }
    }

    /// Ground traces pressed into the terrain (footprints, ruts, furrows; `waterGround`): the water reads its ground again in
    /// existing tiles only, without creating tiles or probing caves.
    pub fn note_water_ground(&mut self, point: DVec3, r: f64) {
        if self.holds_water() {
            self.water_input.ground.push((point, r));
        }
    }

    /// Whether the scene's deferred water setup has run (`water-thread.ts:set`).
    pub fn water_is_set(&self) -> bool {
        self.water_input.set
    }

    /// Pending lava rock boxes `[x, z, y, h, c, ...]` waiting on unloaded columns (`water-thread.ts:frozen`).
    pub fn frozen_lava_boxes(&self) -> &[f64] {
        &self.water_input.frozen
    }

    /// Whether terrain column `(cx, cz)` is currently marked as probed for caves (`waterProbed`).
    pub fn water_column_probed(&self, key: (i32, i32)) -> bool {
        self.water_input.probed.contains(&key)
    }

    /// Run deferred scene water setup once on the first [`Self::step_water`] (`water-thread.ts:setup`, `voxel-world.ts:4250`):
    /// springs, drains, lava layer, river beds, lakes as basins, and initial cave-probe queue.
    pub(crate) fn ensure_water_setup(&mut self) {
        if self.water_input.set {
            return;
        }
        let Some(pending) = self.water_input.pending.take() else {
            return;
        };
        self.water_input.set = true;
        // (columns loaded before the first water step: queued nearest-first if not already queued by `queue_water_columns`)
        if self.water.pockets_on && !self.terrain.columns.is_empty() {
            let queued: FxHashSet<(i32, i32)> = self.water_input.queue.iter().copied().collect();
            let mut extra: Vec<(i32, i32)> = self
                .terrain
                .columns
                .keys()
                .copied()
                .filter(|k| !queued.contains(k) && !self.water_input.probed.contains(k))
                .collect();
            let (fx, fz) = self.terrain.col_coords(self.focus.x, self.focus.z);
            extra.sort_by_key(|&(x, z)| ((x - fx).pow(2) + (z - fz).pow(2), x, z));
            self.water_input.queue.extend(extra);
        }
        let spec = pending.spec;
        let cell = self.water.config.cell;
        let now = self.tick as f64 / 60.0;
        {
            let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            for s in spec.sources.iter().flatten() {
                let (x, z) = (s.point[0], s.point[s.point.len() - 1]);
                match s.rate {
                    Some(rate) => self.water.set_flow(x, z, rate, false, &mut g),
                    None => self.water.set_source(x, z, s.depth.unwrap_or(0.5) / cell, &mut g),
                }
                if let Some(sec) = s.seconds {
                    self.springs.push((false, x, z, now + sec));
                }
            }
            for d in spec.drains.iter().flatten() {
                let (x, z) = (d.point[0], d.point[d.point.len() - 1]);
                match d.rate {
                    Some(rate) => self.water.set_flow(x, z, -rate.abs(), false, &mut g),
                    None => self.water.set_flow(x, z, 0.0, true, &mut g),
                }
            }
        }
        if let Some(ref lava) = spec.lava {
            let lcell = lava.cell.unwrap_or(0.16);
            let yield_m = lava.yield_stress.unwrap_or(0.03);
            self.lava = ShallowWater::new(ShallowConfig {
                cell: lcell,
                damping: lava.damping.unwrap_or(6.0),
                film: 0.03 / lcell,
                still: yield_m / lcell,
                bingham: yield_m / lcell,
                cool: lava.cool.unwrap_or(120.0),
                manning: 0.0,
            });
            self.lava.origin = self.terrain.origin;
            let mut gl = layer_ground(&self.terrain, &self.palette, None, &self.lava);
            for s in lava.sources.iter().flatten() {
                let (x, z) = (s.point[0], s.point[s.point.len() - 1]);
                match s.rate {
                    Some(rate) => self.lava.set_flow(x, z, rate, false, &mut gl),
                    None => self.lava.set_source(x, z, s.depth.unwrap_or(0.5) / lcell, &mut gl),
                }
                if let Some(sec) = s.seconds {
                    self.springs.push((true, x, z, now + sec));
                }
            }
        }
        if let Some(ref rivers_spec) = spec.rivers {
            let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            for r in rivers_spec {
                let chosen: Vec<(&[[f64; 3]], f64)> = match r.river {
                    Some(i) => pending.rivers.get(i).into_iter().map(|v| (&v.points[..], v.width.unwrap_or(200.0))).collect(),
                    None => pending.rivers.iter().map(|v| (&v.points[..], v.width.unwrap_or(200.0))).collect(),
                };
                self.water.lay_river(&chosen, r.depth.unwrap_or(0.3), r.rate, &mut g);
            }
        }
        if let Some(lakes) = spec.lakes.as_deref() {
            self.setup_lakes(lakes);
        }
    }

    /// The relief's rivers a spring of the scene feeds (a source within its width of the river's bed), their beds filled to `depth_m` at
    /// once (`layRiver`, what a scene's `water.rivers` asks for): they run from the start, where the spring alone takes minutes to
    /// reach their mouth (the port's, `tp-app`'s; how many rivers).
    pub fn fill_rivers(&mut self, loaded: &tp_scene::LoadedScene, depth_m: f64) -> usize {
        let Some(spec) = loaded.description.water.as_ref() else { return 0 };
        let Some(sources) = spec.sources.as_ref().filter(|_| spec.rivers.is_none() && spec.lava.is_none()) else { return 0 };
        let rivers: Vec<tp_scene::RiverParams> = loaded
            .description
            .terrain
            .as_ref()
            .and_then(|t| serde_json::to_value(&t.generator.params).ok())
            .and_then(|p| serde_json::from_value(p.get("rivers")?.clone()).ok())
            .unwrap_or_default();
        self.ensure_water_setup();
        let o = self.terrain.origin;
        let mut n = 0;
        for r in &rivers {
            let width = r.width.unwrap_or(200.0);
            let fed = sources.iter().any(|s| {
                let (x, z) = ((s.point[0] - o.x) * 100.0, (s.point[s.point.len() - 1] - o.z) * 100.0);
                r.points.windows(2).any(|p| {
                    let (dx, dz) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
                    let t = (((x - p[0][0]) * dx + (z - p[0][1]) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
                    tp_math::hypot2(x - p[0][0] - t * dx, z - p[0][1] - t * dz) <= width
                })
            });
            if fed {
                let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
                self.water.lay_river(&[(&r.points[..], width)], depth_m, None, &mut g);
                n += 1;
            }
        }
        n
    }

    /// The tiles the last steps changed, with those beside them (their corners and sides read across a tile's edge), to be drawn again.
    pub fn note_water_draws(&mut self) {
        for (layer, set) in [(&mut self.water, &mut self.water_drawn), (&mut self.lava, &mut self.lava_drawn)] {
            for (tx, tz) in layer.changed.drain() {
                for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                    if layer.tiles.contains_key(&(tx + dx, tz + dz)) {
                        set.insert((tx + dx, tz + dz));
                    }
                }
            }
        }
    }

    /// The lakes of the scene as basins (`water-thread.ts:setup`): each from its point's column, up to its level, fed from afar
    /// (`inflow` m³/s).
    pub(crate) fn setup_lakes(&mut self, lakes: &[tp_scene::format::LakeSpec]) {
        let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
        let (o, cell) = (self.water.origin, self.water.config.cell);
        for l in lakes {
            let x = ((l.point[0] - o.x) / cell).floor() as i32;
            let z = ((l.point[l.point.len() - 1] - o.z) / cell).floor() as i32;
            if let Some(b) = self.water.add_basin(x, z, (l.level - o.y) / cell, BASIN_LIMIT, &mut g) {
                if let Some(inflow) = l.inflow.filter(|&i| i != 0.0) {
                    self.water.basins[b].inflow = inflow / cell.powf(3.0);
                }
            }
        }
    }

    /// The water's step and its lava's (`water-thread.ts:step`): deferred setup on the first step; lava's ground read again
    /// beside edited boxes, its flow, and lava setting to rock (`set_lava` -> `frozen` array); timed springs stopped; water's
    /// ground read again beside `ground` traces (existing tiles only) and `edits` boxes (tiles woken/made, caves probed); caves
    /// beside wetted and arrived columns; rain; water flow and pockets; rock boxes written to loaded columns (`set_rock`).
    pub fn step_water(&mut self, dt: f64) {
        if self.water_input.off.is_some() {
            return self.step_water_off(dt);
        }
        self.ensure_water_setup();
        if !self.holds_water() && self.lava.tiles.is_empty() && self.lava.active.is_empty() && self.water_input.frozen.is_empty() {
            return;
        }
        let edits = std::mem::take(&mut self.water_input.edits);
        let ground = std::mem::take(&mut self.water_input.ground);
        let now = self.tick as f64 / 60.0;
        // (the lava: its ground read again where the matter changed, its flow, and columns cooled or meeting water set to rock)
        if !self.lava.tiles.is_empty() || !self.lava.active.is_empty() {
            {
                let mut g = layer_ground(&self.terrain, &self.palette, None, &self.lava);
                for &(p, r) in &edits {
                    self.lava.forget_box(p - DVec3::splat(r), p + DVec3::splat(r), &mut g);
                }
                self.lava.step(dt, 64, &mut g);
            }
            let mut wg = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            let frozen = tp_physics::set_lava(&mut self.lava, &mut self.water, &mut self.water_input.lava_tiles, now, &mut wg);
            self.water_input.frozen.extend(frozen);
        }
        // (springs that stop: `water-thread.ts:234`, after lava and before water)
        if !self.springs.is_empty() {
            let (water, lava) = (&mut self.water, &mut self.lava);
            self.springs.retain(|&(is_lava, x, z, until)| {
                if until > now {
                    return true;
                }
                if is_lava { lava.stop_source(x, z) } else { water.stop_source(x, z) }
                false
            });
        }
        if self.holds_water() {
            // (any columns unloaded before `queue_water_columns` ran: clear them from `probed` so they probe again if reloaded)
            for &k in &self.terrain.left {
                self.water_input.probed.remove(&k);
            }
            let terrain = &self.terrain;
            let water = &mut self.water;
            let mut g = layer_ground(terrain, &self.palette, self.water_input.soak.as_ref(), water);
            let (o, cell) = (water.origin, water.config.cell);
            let mut air = |x: i32, y: i32, z: i32| {
                terrain_air(terrain, o.x + (x as f64 + 0.5) * cell, o.y + (y as f64 + 0.5) * cell, o.z + (z as f64 + 0.5) * cell)
            };
            // (traces pressed into the ground: read again in existing tiles only, never making tiles or probing caves)
            for &(p, r) in &ground {
                water.forget_box(p - DVec3::splat(r), p + DVec3::splat(r), &mut g);
            }
            for &(p, r) in &edits {
                let (lo, hi) = (p - DVec3::splat(r), p + DVec3::splat(r));
                // (its columns read again, its tiles woken and made: a crater dug on the shore fills from the water)
                water.edit(lo, hi, &mut g);
                if water.pockets_on {
                    let (x0, z0) = water.world_to_col(lo.x, lo.z);
                    let (x1, z1) = water.world_to_col(hi.x, hi.z);
                    let (y0, y1) = (((lo.y - o.y) / cell).floor(), ((hi.y - o.y) / cell).floor());
                    water.probe_pockets(&mut g, &mut air, x0, x1, y0, y1, z0, z1);
                }
            }
            if water.pockets_on {
                // (columns just wet: the caves beside them)
                let wet = std::mem::take(&mut water.wetted);
                for c in wet.chunks_exact(2) {
                    water.probe_pockets(&mut g, &mut air, c[0], c[0], -1e9, 1e9, c[1], c[1]);
                }
                // (columns arrived, four a step: their caves open on the water flooded)
                let mut probed = 0;
                while probed < 4 {
                    let Some(key) = self.water_input.queue.pop_front() else { break };
                    let Some(col) = terrain.columns.get(&key) else { continue };
                    if !self.water_input.probed.insert(key) {
                        continue;
                    }
                    probed += 1;
                    let a = col.world_origin();
                    let b = a + DVec3::new(COL_SIZE_M, col.volume.dims.y as f64 * VOXEL_SIZE_M, COL_SIZE_M);
                    water.probe_pockets(
                        &mut g,
                        &mut air,
                        ((a.x - o.x) / cell).floor() as i32,
                        ((b.x - o.x) / cell).ceil() as i32 - 1,
                        ((a.y - o.y) / cell).floor(),
                        ((b.y - o.y) / cell).ceil(),
                        ((a.z - o.z) / cell).floor() as i32,
                        ((b.z - o.z) / cell).ceil() as i32 - 1,
                    );
                }
                if probed > 0 {
                    water.pockets.retry();
                }
            }
            // (the rain on the water there is, once a second: phase 32.3, after the edits, before the flow)
            self.rain_on_water();
            let terrain = &self.terrain;
            let water = &mut self.water;
            let mut g = layer_ground(terrain, &self.palette, self.water_input.soak.as_ref(), water);
            let mut air = |x: i32, y: i32, z: i32| {
                terrain_air(terrain, o.x + (x as f64 + 0.5) * cell, o.y + (y as f64 + 0.5) * cell, o.z + (z as f64 + 0.5) * cell)
            };
            water.step(dt, 512, &mut g);
            if water.pockets_on {
                water.step_pockets(dt, &mut g, &mut air);
            }
        }
        // (lava set as rock: written to loaded columns, steam raised, water ground refreshed; unloaded columns wait)
        if !self.water_input.frozen.is_empty() {
            self.set_rock();
        }
    }

    /// Write lava rock boxes (`water_input.frozen`, `[x, z, y, h, c, ...]`) into loaded terrain columns as `stone`
    /// (`voxel-world.ts:setRock`, phase 32.7): air voxels only, written by bricks, raising steam and noting water edits.
    /// Boxes over unloaded columns wait in `water_input.frozen` (capped at 20,000 floats).
    pub(crate) fn set_rock(&mut self) {
        let list = std::mem::take(&mut self.water_input.frozen);
        if self.terrain.job_ro.is_none() && !self.terrain.flat_ground {
            return;
        }
        let rock = self.palette.material_index("stone").unwrap_or(1);
        let o = self.terrain.origin;
        let tick = self.tick;
        let mut left: Vec<f64> = Vec::new();
        let mut writes: FxHashMap<(i32, i32), FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>> = FxHashMap::default();
        for chunk in list.chunks_exact(5) {
            let (x, z, y, h, c) = (chunk[0], chunk[1], chunk[2], chunk[3], chunk[4]);
            let top = y + h;
            self.terrain.fit_up(DVec3::new(x, 0.0, z), DVec3::new(x + c, 0.0, z + c), top + 0.2, tick);
            let mut all = true;
            let cz0 = (((z - o.z) * 100.0) / 64.0).floor() as i32;
            let cz1 = (((z + c - o.z) * 100.0 - 1.0) / 64.0).floor() as i32;
            let cx0 = (((x - o.x) * 100.0) / 64.0).floor() as i32;
            let cx1 = (((x + c - o.x) * 100.0 - 1.0) / 64.0).floor() as i32;
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    let Some(col) = self.terrain.columns.get(&(cx, cz)) else {
                        all = false;
                        continue;
                    };
                    let base = col.y_min_cm;
                    let dims_y = col.volume.dims.y;
                    let x0 = (js_round((x - o.x) * 100.0) - cx * 64).max(0);
                    let x1 = (js_round((x + c - o.x) * 100.0) - cx * 64).min(64);
                    let z0 = (js_round((z - o.z) * 100.0) - cz * 64).max(0);
                    let z1 = (js_round((z + c - o.z) * 100.0) - cz * 64).min(64);
                    let y0 = (js_round((y - o.y) * 100.0) - base).max(0);
                    let y1 = (js_round((top - o.y) * 100.0) - base).min(dims_y);
                    let bricks = writes.entry((cx, cz)).or_default();
                    for vy in y0..y1 {
                        for vz in z0..z1 {
                            for vx in x0..x1 {
                                let key = BrickKey::new((vx >> 4) as u32, (vy >> 4) as u32, (vz >> 4) as u32);
                                let b = bricks.entry(key).or_insert_with(|| col.volume.brick_data(key));
                                let n = (vx & 15) as usize + 16 * (vy & 15) as usize + 256 * (vz & 15) as usize;
                                if b[n] == 0 {
                                    b[n] = rock;
                                }
                            }
                        }
                    }
                }
            }
            if !all {
                left.extend_from_slice(&[x, z, y, h, c]);
                continue;
            }
            let at = DVec3::new(x + c * 0.5, top, z + c * 0.5);
            self.note_water_edit(at, c);
            self.fire.steam.extend_from_slice(&[at.x, at.y, at.z]);
        }
        for (col_key, bricks) in writes {
            if let Some(col) = self.terrain.columns.get_mut(&col_key) {
                let v = Arc::make_mut(&mut col.volume);
                for (key, cells) in bricks {
                    v.replace_brick_cells(key, cells, None);
                }
                col.revision += 1;
                col.edited = true;
            }
            self.terrain.mark_written(col_key);
        }
        left.truncate(20_000);
        self.water_input.frozen = left;
    }

    /// Columns arrived and left since the last call (before scattered objects take `arrived`/`left`): columns that unloaded are
    /// dropped from `probed` so they are probed again if they return; newly arrived columns are queued for pockets.
    pub fn queue_water_columns(&mut self) {
        for &k in &self.terrain.left {
            self.water_input.probed.remove(&k);
        }
        if let Some(off) = self.water_input.off.as_mut() {
            off.air_of.extend(self.terrain.left.iter().chain(&self.terrain.arrived).copied());
        }
        // (none without water: nothing would take them)
        if self.water.pockets_on && self.holds_water() {
            for &k in &self.terrain.arrived {
                if !self.water_input.probed.contains(&k) {
                    self.water_input.queue.push_back(k);
                }
            }
        }
    }

    /// The water's level at a world point (m), waves included (the sea's: `sea_wave_at`), `None` without water there
    /// (`VoxelWorld.waterLevelAt`): a point under the rock (`y` given) in a pocket's cell, the pocket's level (the full body's: up to
    /// the cell's top); the sea where its map reaches and the terrain's surface is under its level (everywhere without a terrain);
    /// else the shallow water's column over 0.05 cells, or a basin's level over its ground.
    pub fn water_level_at(&self, x: f64, z: f64, y: Option<f64>) -> Option<f64> {
        let w = &self.water;
        let has_terrain = self.terrain.job_ro.is_some();
        let (o, c) = (w.origin, w.config.cell);
        if let Some(y) = y.filter(|_| self.water_input.off.is_some()) {
            let (cx, cy, cz) = (((x - o.x) / c).floor() as i32, ((y - o.y) / c).floor() as i32, ((z - o.z) / c).floor() as i32);
            if let Some(l) = self.thread_pocket(cx, cy, cz) {
                return Some(o.y + l * c);
            }
        }
        if let Some(y) = y.filter(|_| !w.pockets.list.is_empty() && has_terrain) {
            let (cx, cy, cz) = (((x - o.x) / c).floor() as i32, ((y - o.y) / c).floor() as i32, ((z - o.z) / c).floor() as i32);
            if let Some(p) = w.pockets.owner(cx, cy, cz) {
                return Some(o.y + if p.flooded { (cy + 1) as f64 } else { p.level } * c);
            }
        }
        let t = self.tick as f64 / 60.0;
        if let Some(sea) = self.sea_level {
            // (`seaMap()?.at(x, z) ?? true`: a sea map only with a sea point)
            let at = |x: f64, z: f64| {
                !w.sea_mapped
                    || w.sea_map.as_ref().is_none_or(|_| {
                        w.sea_near(x, z) && self.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(x, z)).is_none_or(|h| h < sea)
                    })
            };
            if !has_terrain || at(x, z) {
                // (no matter of the loaded column up to the sea: under it without looking for its surface)
                if has_terrain && column_below(&self.terrain, x, z, sea) {
                    return Some(sea + self.sea_wave_at(x, z, t));
                }
                let s = if has_terrain { surface_at(&self.terrain, x, z) } else { None };
                if s.is_none_or(|s| s < sea) {
                    return Some(sea + self.sea_wave_at(x, z, t));
                }
            }
        }
        // (no water in columns without a terrain: the oracle's layer is the terrain's)
        if !has_terrain {
            return None;
        }
        let (cx, cz) = w.world_to_col(x, z);
        let d = w.depth(cx, cz);
        let tile = w.tiles.get(&(cx >> 4, cz >> 4));
        let i = tp_physics::shallow::col_index(cx, cz);
        if d > 0.05 {
            if let Some(t) = tile {
                return Some(o.y + (t.ground[i] + d) * c);
            }
        }
        let ground = || match tile {
            Some(t) => t.ground[i],
            None => self.water_ground().ground(cx, cz),
        };
        for b in &w.basins {
            if b.has(cx, cz) && b.level > ground() {
                return Some(o.y + b.level * c);
            }
        }
        // (a river standing in its bed)
        let l = self.water_input.standing.as_ref()?.level_at(x, z)?;
        surface_at(&self.terrain, x, z).is_none_or(|s| s < l).then_some(l)
    }

    /// The basins and pockets to draw (`ShallowWater.takeBasins`; `all`: everything again): new ones whole, then their levels when
    /// they move and their tiles whose ground changed; a pocket joined to another sunk out of sight.
    pub fn take_basin_draws(&mut self, all: bool) -> Vec<BasinMessage> {
        let mut msgs = if self.water_input.off.is_none() || all {
            let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            self.water.take_basins(all, &mut g)
        } else {
            Vec::new()
        };
        msgs.extend(self.take_thread_basins());
        // (a basin's level changed: the water's tiles holding its columns, whose corners read it, drawn again)
        for m in msgs.iter().filter(|m| m.id < tp_physics::POCKET) {
            let b = (m.id + 1) as u8;
            for (&k, t) in &self.water.tiles {
                if t.basin.contains(&b) {
                    self.water_drawn.insert(k);
                }
            }
        }
        msgs
    }
}

/// The soak rule of a scene (`porosity`'s strata, surface, material), `None` with an infiltration of 0.
pub(crate) fn soak_rule(description: &tp_scene::format::SceneDescription, rate: f64) -> Option<SoakRule> {
    if rate <= 0.0 {
        return None;
    }
    let terrain = description.terrain.as_ref();
    let params = terrain.and_then(|t| serde_json::to_value(&t.generator.params).ok());
    let strata = params
        .as_ref()
        .and_then(|p| p.get("strata"))
        .and_then(|s| s.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|l| {
                    let surface = l.get("surface")?.as_str()?.to_string();
                    Some((l.get("upTo").and_then(|u| u.as_f64()).unwrap_or(f64::INFINITY), surface))
                })
                .collect()
        })
        .unwrap_or_default();
    Some(SoakRule {
        rate,
        strata,
        surface: params.as_ref().and_then(|p| p.get("surface")).and_then(|s| s.as_str()).map(str::to_string),
        material: terrain.and_then(|t| t.material.clone()),
    })
}
