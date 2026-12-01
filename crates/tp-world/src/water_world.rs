//! What the water reads of the world and what it is given each step (`voxel-world.ts`: `layerSource`, `groundOf`, `porosity`,
//! `terrainAir`, `waterInput`, `waterLevelAt`; `water-thread.ts:step`).
//!
//! The water's columns and heights count from the terrain's origin, as the oracle's (cells of `cell` m; its `O`): a column's ground
//! is the top of the loaded column at the cell's centre (the generator's height where none is loaded, a deep hole where the column
//! holds nothing), its infiltration its top matter's share of `water.infiltration`, its sea's columns those of the sea map. Each step
//! the water is given the boxes edited (a command's point and radius: the ground read again, tiles woken and made, caves probed), the
//! columns written (read again only: the port's own, see `take_water_edits`), the columns arrived (four a step, their caves probed)
//! and the columns just wet; then it steps, then its pockets.

use std::collections::VecDeque;
use std::sync::Arc;

use glam::DVec3;
use rustc_hash::FxHashSet;
use tp_physics::shallow::{Ground, SeaMap, ShallowWater};
use tp_physics::{BASIN_LIMIT, BasinMessage};
use tp_voxel::{BrickKey, Palette};

use crate::terrain_stream::{COL_SIDE, COL_SIZE_M, TerrainColumn, TerrainStream};
use tp_voxel::VOXEL as VOXEL_SIZE_M;
use crate::world::VoxelWorld;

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

/// What the world gives its water besides its scene (`waterEdits`, `waterGround`, `waterProbeQueue`).
#[derive(Debug, Default)]
pub struct WaterInput {
    /// Boxes of matter edited since the last step (point, radius; m): the ground read again, tiles woken and made, caves probed.
    pub edits: Vec<(DVec3, f64)>,
    /// The columns to look at for caves open on the water, four a step (`waterProbeQueue`), and those looked at.
    pub queue: VecDeque<(i32, i32)>,
    pub probed: FxHashSet<(i32, i32)>,
    /// The terrain's infiltration (`None`: none, `water.infiltration` 0).
    pub soak: Option<SoakRule>,
}

/// The ground, infiltration and sea's columns of a layer of `cell` m (`layerSource`; `groundOf`, `soakAt`, `seaAt`), in cells from
/// the terrain's origin.
pub struct WorldGround<'a> {
    terrain: &'a TerrainStream,
    palette: &'a Palette,
    soak: Option<&'a SoakRule>,
    cell: f64,
    origin: DVec3,
    /// The sea map and level (m): `seaAt`.
    sea: Option<(Arc<SeaMap>, f64)>,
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
        if !map.near(wx, wz) {
            return Some(false);
        }
        let h = self.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(wx, wz));
        Some(h.is_none_or(|h| h < *level))
    }
}

impl VoxelWorld {
    /// The water's ground (its infiltration and sea's columns with it).
    pub fn water_ground(&self) -> WorldGround<'_> {
        layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water)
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

    /// The water's step and its lava's (`water-thread.ts:step`): the lava's ground read again where the matter changed, its flow;
    /// the water's ground read again where the terrain was written (`take_water_edits`, the port's) and in each edit's box, whose
    /// tiles are woken and made and whose caves are probed; the caves beside the columns just wet and under four columns arrived;
    /// the water's flow, then its pockets'.
    pub fn step_water(&mut self, dt: f64) {
        let edits = std::mem::take(&mut self.water_input.edits);
        let written = self.terrain.take_water_edits();
        // (the lava: its ground read again where the matter changed, its flow)
        if !self.lava.tiles.is_empty() || !self.lava.active.is_empty() {
            let mut g = layer_ground(&self.terrain, &self.palette, None, &self.lava);
            for &(lo, hi) in &written {
                self.lava.forget_box(lo, hi, &mut g);
            }
            for &(p, r) in &edits {
                self.lava.forget_box(p - DVec3::splat(r), p + DVec3::splat(r), &mut g);
            }
            self.lava.step(dt, 64, &mut g);
        }
        if !self.holds_water() {
            return;
        }
        let terrain = &self.terrain;
        let water = &mut self.water;
        let mut g = layer_ground(terrain, &self.palette, self.water_input.soak.as_ref(), water);
        let (o, cell) = (water.origin, water.config.cell);
        let mut air = |x: i32, y: i32, z: i32| {
            terrain_air(terrain, o.x + (x as f64 + 0.5) * cell, o.y + (y as f64 + 0.5) * cell, o.z + (z as f64 + 0.5) * cell)
        };
        // (the columns the world wrote: read again in the tiles there are)
        for &(lo, hi) in &written {
            water.forget_box(lo, hi, &mut g);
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

    /// Columns arrived since the last call (the stream's `arrived`, before the scattered objects take it): queued for the water's
    /// pockets to look at.
    pub fn queue_water_columns(&mut self) {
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
                    || w.sea_map.as_ref().is_none_or(|m| {
                        m.near(x, z) && self.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(x, z)).is_none_or(|h| h < sea)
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
        None
    }

    /// The basins and pockets to draw (`ShallowWater.takeBasins`; `all`: everything again): new ones whole, then their levels when
    /// they move and their tiles whose ground changed; a pocket joined to another sunk out of sight.
    pub fn take_basin_draws(&mut self, all: bool) -> Vec<BasinMessage> {
        let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
        let msgs = self.water.take_basins(all, &mut g);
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
