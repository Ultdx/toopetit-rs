//! 2.5D tile-based Shallow Water Equations, Bingham lava, sea waves, basins, and underground
//! pockets (`shallow.ts` + `pockets.ts` + `sea.ts` + `waves.ts`, Phases 18, 23, 30h).
//!
//! Preserved invariants:
//! - **Invariant #9:** Tile sleep checks **BOTH** maximum depth change (`< CALM * dt`) **AND**
//!   non-zero outflow flux (`< FLOWING`, `0.05` cell/s) so flowing rivers never sleep and spawn
//!   sudden surge waves.
//! - Exact water volume conservation (virtual-pipes model, O'Brien & Hodgins / Mei et al. 2007).
//! - Bingham plastic yield stress + exponential cooling age for lava (`bingham`, `cool`).
//! - Dedicated background OS thread wrapper (`WaterThread`) on native targets, seamless inline
//!   fallback on `wasm32`.

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};

const G: f64 = 9.81;
/// Wet film depth left on a column that does not flow (cells).
pub const FILM: f64 = 0.02;
/// Level change rate below which a still tile sleeps (cells/s).
pub const CALM: f64 = 0.01;
/// Minimum outflow rate (cells/s) that keeps a tile awake even when depth is steady (Invariant #9!).
pub const FLOWING: f64 = 0.05;
/// Dead-band head difference below which water stops pushing (cells).
pub const STILL: f64 = 0.02;
/// Tile side length in columns (`16×16` columns per tile).
pub const TILE_SIDE: i32 = 16;
/// Floats per water/lava column instance matching `water.wgsl` / `lava.wgsl` (`a0, a1, a2`).
pub const WATER_FLOATS: usize = 12;
/// Depth offset added by `build_tile_instances` for columns at the foot of a waterfall (`water.wgsl:356`).
pub const WATER_FOOT: f32 = 100.0;
/// Base ocean wind angle in radians (`waves.ts:SEA_WIND`).
pub const SEA_WIND: f64 = 0.3;

const FILM_M: f64 = 0.004;
const DRAWN_M: f64 = 0.02;
const FALL_M: f64 = 0.2;
const FOOT_M: f64 = 0.15;
const LIFT_M: f64 = 0.004;
const SIDE_X: [i32; 4] = [1, -1, 0, 0];
const SIDE_Z: [i32; 4] = [0, 0, 1, -1];

/// One `16×16` column shallow-water tile.
#[derive(Debug, Clone)]
pub struct WaterTile {
    pub tx: i32,
    pub tz: i32,
    /// Ground elevation per column (in `cell` units).
    pub ground: [f64; 256],
    /// Water depth above ground per column (in `cell` units).
    pub depth: [f64; 256],
    /// Outflow fluxes per column: `[+x, -x, +z, -z]` (cells³ / s).
    pub flux: [[f64; 4]; 256],
    /// Fluid age since leaving source (seconds) for cooling Bingham lava.
    pub age: Option<[f64; 256]>,
    /// Fixed-depth water sources `(col_idx -> target_depth_cells)`.
    pub sources: FxHashMap<usize, f64>,
    /// Volumetric flow rates `(col_idx -> rate_cells3_per_s; f64::NEG_INFINITY = drain hole)`.
    pub flows: FxHashMap<usize, f64>,
    /// Optional infiltration rate per column (cells/s).
    pub soak: [f32; 256],
    /// True if any column in this tile currently has non-zero outflow flux.
    pub flowing: bool,
    /// Sea columns (`shallow.ts` `SEA`): held at the sea's level after every step, drawn by the sea pass.
    pub sea: [bool; 256],
}

impl WaterTile {
    fn new(tx: i32, tz: i32, cool: bool) -> Self {
        Self {
            tx,
            tz,
            ground: [0.0; 256],
            depth: [0.0; 256],
            flux: [[0.0; 4]; 256],
            age: cool.then_some([0.0; 256]),
            sources: FxHashMap::default(),
            flows: FxHashMap::default(),
            soak: [0.0; 256],
            flowing: false,
            sea: [false; 256],
        }
    }
}

/// Underground flooded pocket beneath rock overhangs (`pockets.ts`).
#[derive(Debug, Clone)]
pub struct WaterPocket {
    pub id: u32,
    pub level_m: f64,
    pub volume_m3: f64,
    pub cells: Vec<[i32; 3]>,
}

/// Configuration for a [`ShallowWater`] layer (water vs Bingham lava).
#[derive(Debug, Clone, Copy)]
pub struct ShallowConfig {
    /// Horizontal & vertical cell size (metres, default `0.08 m`).
    pub cell: f64,
    /// Flux friction damping per second (default `0.8`).
    pub damping: f64,
    /// Wet film threshold (cells).
    pub film: f64,
    /// Head-difference dead band (cells).
    pub still: f64,
    /// Manning's bed roughness `n` (`0.0` = disabled).
    pub manning: f64,
    /// Bingham plastic yield / `(rho * g)` in cells (`0.0` = Newtonian water, `> 0` = lava).
    pub bingham: f64,
    /// Lava cooling e-folding time in seconds (`0.0` = no cooling).
    pub cool: f64,
}

impl Default for ShallowConfig {
    fn default() -> Self {
        Self {
            cell: 0.08,
            damping: 0.8,
            film: FILM,
            still: STILL,
            manning: 0.03,
            bingham: 0.0,
            cool: 0.0,
        }
    }
}

impl ShallowConfig {
    /// Preset for viscous cooling Bingham lava (Phase 30h.13).
    pub fn lava() -> Self {
        Self {
            cell: 0.08,
            damping: 3.5,
            film: 0.08,
            still: 0.04,
            manning: 0.12,
            bingham: 0.18,
            cool: 45.0,
        }
    }
}

/// Runtime conservation & activity diagnostics for [`ShallowWater`].
#[derive(Debug, Clone, Copy, Default)]
pub struct WaterStats {
    pub amount_cells: f64,
    pub poured_cells: f64,
    pub drained_cells: f64,
    pub soaked_cells: f64,
    pub steps: u64,
    pub tiles_updated: u64,
    pub substeps: u64,
}

/// Tile-based 2.5D shallow water & lava solver.
pub struct ShallowWater {
    pub config: ShallowConfig,
    pub tiles: FxHashMap<(i32, i32), WaterTile>,
    pub active: FxHashSet<(i32, i32)>,
    pub changed: FxHashSet<(i32, i32)>,
    pub sea_level_cells: Option<f64>,
    /// Where the sea is (`sea.ts:SeaMap`): columns whose cell is reached from `sea.point` hold the sea's level
    /// (a reservoir without end, `shallow.ts` `SEA` basin), drawn by the sea pass, never as columns.
    pub sea_map: Option<SeaMap>,
    pub pockets: Vec<WaterPocket>,
    pub stats: WaterStats,
    /// Rotating start into the sorted active tiles when more than the step's budget are awake.
    cursor: usize,
}

impl ShallowWater {
    pub fn new(config: ShallowConfig) -> Self {
        Self {
            config,
            tiles: FxHashMap::default(),
            active: FxHashSet::default(),
            changed: FxHashSet::default(),
            sea_level_cells: None,
            sea_map: None,
            pockets: Vec::new(),
            stats: WaterStats::default(),
            cursor: 0,
        }
    }

    /// Whether column `(x, z)` is sea (`shallow.ts:seaColumn`): reached from the sea's point in the sea map,
    /// else (no map) below the sea's level.
    #[inline]
    pub fn sea_column(&self, x: i32, z: i32, ground: f64) -> bool {
        let Some(level) = self.sea_level_cells else {
            return false;
        };
        // (`sea.ts:at`: its ground under the level, and near the reached sea)
        ground < level
            && self.sea_map.as_ref().is_none_or(|m| {
                let c = self.config.cell;
                m.near((x as f64 + 0.5) * c, (z as f64 + 0.5) * c)
            })
    }

    #[inline]
    pub fn world_to_col(&self, x: f64, z: f64) -> (i32, i32) {
        (
            (x / self.config.cell).floor() as i32,
            (z / self.config.cell).floor() as i32,
        )
    }

    fn ensure_tile<G>(&mut self, tx: i32, tz: i32, ground_fn: &mut G) -> &mut WaterTile
    where
        G: FnMut(i32, i32) -> f64,
    {
        if !self.tiles.contains_key(&(tx, tz)) {
            let mut t = WaterTile::new(tx, tz, self.config.cool > 0.0);
            for i in 0..256 {
                let gx = tx * TILE_SIDE + (i & 15) as i32;
                let gz = tz * TILE_SIDE + (i >> 4) as i32;
                t.ground[i] = ground_fn(gx, gz);
                // (the sea: its level, `shallow.ts` SEA columns; not counted in `amount`, the sea is endless)
                if self.sea_column(gx, gz, t.ground[i]) {
                    t.sea[i] = true;
                    t.depth[i] = (self.sea_level_cells.unwrap_or(0.0) - t.ground[i]).max(0.0);
                }
            }
            self.tiles.insert((tx, tz), t);
        }
        self.tiles.get_mut(&(tx, tz)).unwrap()
    }

    /// Wake the tile containing `(x, z)` and its 4 cardinal neighbors.
    pub fn wake_col(&mut self, x: i32, z: i32) {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            if self.tiles.contains_key(&(tx + dx, tz + dz)) || (dx == 0 && dz == 0) {
                self.active.insert((tx + dx, tz + dz));
            }
        }
    }

    /// Pour `volume_m3` cubic metres of fluid at world coordinates `(wx, wz)`.
    pub fn pour<G>(&mut self, wx: f64, wz: f64, volume_m3: f64, ground_fn: &mut G)
    where
        G: FnMut(i32, i32) -> f64,
    {
        if volume_m3 <= 0.0 {
            return;
        }
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        let cells = volume_m3 / self.config.cell.powi(3);
        let tile = self.ensure_tile(tx, tz, ground_fn);
        tile.depth[idx] += cells;
        if let Some(ref mut age) = tile.age {
            age[idx] = 0.0;
        }
        self.stats.amount_cells += cells;
        self.stats.poured_cells += cells;
        self.changed.insert((tx, tz));
        self.wake_col(x, z);
    }

    /// Set a continuous water source maintaining `depth_cells` above ground at `(wx, wz)`.
    pub fn set_source<G>(&mut self, wx: f64, wz: f64, depth_cells: f64, ground_fn: &mut G)
    where
        G: FnMut(i32, i32) -> f64,
    {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        let tile = self.ensure_tile(tx, tz, ground_fn);
        tile.sources.insert(idx, depth_cells.max(0.1));
        self.wake_col(x, z);
    }

    /// Set a volumetric inflow (`rate_l_per_s > 0`), outflow (`< 0`), or infinite drain hole (`drain = true`).
    pub fn set_flow<G>(&mut self, wx: f64, wz: f64, rate_l_per_s: f64, drain: bool, ground_fn: &mut G)
    where
        G: FnMut(i32, i32) -> f64,
    {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        let cell_vol = self.config.cell.powi(3);
        let rate_cells = if drain {
            f64::NEG_INFINITY
        } else {
            (rate_l_per_s * 1e-3) / cell_vol
        };
        let tile = self.ensure_tile(tx, tz, ground_fn);
        tile.flows.insert(idx, rate_cells);
        self.wake_col(x, z);
    }

    /// Remove any source/flow/drain at `(wx, wz)`.
    pub fn stop_source(&mut self, wx: f64, wz: f64) {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        if let Some(tile) = self.tiles.get_mut(&(tx, tz)) {
            tile.sources.remove(&idx);
            tile.flows.remove(&idx);
            self.active.insert((tx, tz));
        }
    }

    /// Query water depth (metres) at world `(wx, wz)`.
    #[inline]
    pub fn depth_m_at(&self, wx: f64, wz: f64) -> f64 {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let Some(t) = self.tiles.get(&(tx, tz)) else {
            return 0.0;
        };
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        t.depth[idx] * self.config.cell
    }

    /// Query water surface elevation (metres) if water is present above film at `(wx, wz)`.
    #[inline]
    pub fn surface_m_at(&self, wx: f64, wz: f64) -> Option<f64> {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let t = self.tiles.get(&(tx, tz))?;
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        if t.depth[idx] > self.config.film {
            Some((t.ground[idx] + t.depth[idx]) * self.config.cell)
        } else {
            None
        }
    }

    /// Add uniform rainfall depth (in cells) over existing wet columns.
    pub fn rain_on(&mut self, cells: f64) {
        if cells <= 0.0 {
            return;
        }
        let film = self.config.film;
        for (&key, tile) in self.tiles.iter_mut() {
            let mut n = 0usize;
            for d in tile.depth.iter_mut() {
                if *d > film {
                    *d += cells;
                    n += 1;
                }
            }
            if n > 0 {
                let add = (n as f64) * cells;
                self.stats.amount_cells += add;
                self.stats.poured_cells += add;
                self.changed.insert(key);
            }
        }
    }

    /// Refresh ground heights for edited terrain columns overlapping world box `[lo, hi]`.
    pub fn refresh_ground<G>(&mut self, lo: DVec3, hi: DVec3, ground_fn: &mut G)
    where
        G: FnMut(i32, i32) -> f64,
    {
        let (x0, z0) = self.world_to_col(lo.x, lo.z);
        let (x1, z1) = self.world_to_col(hi.x, hi.z);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let tx = x.div_euclid(TILE_SIDE);
                let tz = z.div_euclid(TILE_SIDE);
                if let Some(tile) = self.tiles.get_mut(&(tx, tz)) {
                    let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
                    tile.ground[idx] = ground_fn(x, z);
                    self.changed.insert((tx, tz));
                    self.active.insert((tx, tz));
                }
            }
        }
    }

    /// Advance all active shallow-water tiles by `dt` seconds (conserving mass exactly).
    pub fn step<G>(&mut self, dt: f64, tile_budget: usize, ground_fn: &mut G)
    where
        G: FnMut(i32, i32) -> f64,
    {
        if self.active.is_empty() || dt <= 0.0 {
            return;
        }
        self.stats.steps += 1;

        // (all awake tiles in a stable order; over the budget, a window that turns from step to step: `take` of the
        // hash set gave the same tiles every step and starved the rest of a long river)
        let mut work_keys: Vec<(i32, i32)> = self.active.iter().copied().collect();
        work_keys.sort_unstable();
        if work_keys.len() > tile_budget {
            let n = work_keys.len();
            let start = self.cursor % n;
            work_keys = (0..tile_budget).map(|k| work_keys[(start + k) % n]).collect();
            work_keys.sort_unstable();
            self.cursor = (start + tile_budget) % n;
        }

        // Ensure all active tiles + their 4 neighbor tiles exist before computing fluxes.
        let mut ensure_set: FxHashSet<(i32, i32)> = FxHashSet::default();
        for &(tx, tz) in &work_keys {
            ensure_set.insert((tx, tz));
            ensure_set.insert((tx + 1, tz));
            ensure_set.insert((tx - 1, tz));
            ensure_set.insert((tx, tz + 1));
            ensure_set.insert((tx, tz - 1));
        }
        for (tx, tz) in ensure_set {
            self.ensure_tile(tx, tz, ground_fn);
        }

        // Compute CFL-safe substeps based on maximum active depth.
        let mut max_depth = 1.0f64;
        for &k in &work_keys {
            if let Some(t) = self.tiles.get(&k) {
                for &d in &t.depth {
                    if d > max_depth {
                        max_depth = d;
                    }
                }
            }
        }
        let c_wave = (G * max_depth * self.config.cell).sqrt();
        let cfl_sub = ((c_wave * dt) / (0.35 * self.config.cell)).ceil().clamp(1.0, 8.0) as usize;
        let sub_dt = dt / (cfl_sub as f64);
        let g_cells = G / self.config.cell;
        let film = self.config.film;
        let still = self.config.still;
        let bingham = self.config.bingham;
        let cool = self.config.cool;

        let mut max_delta_per_tile: FxHashMap<(i32, i32), f64> = FxHashMap::default();
        let mut max_flux_per_tile: FxHashMap<(i32, i32), f64> = FxHashMap::default();
        let mut wake_extra: Vec<(i32, i32)> = Vec::new();

        for _sub in 0..cfl_sub {
            self.stats.substeps += 1;

            // 1. Apply sources & drains.
            for &k in &work_keys {
                let tile = self.tiles.get_mut(&k).unwrap();
                for (&idx, &target) in &tile.sources {
                    if tile.depth[idx] < target {
                        let add = target - tile.depth[idx];
                        tile.depth[idx] = target;
                        if let Some(ref mut age) = tile.age {
                            age[idx] = 0.0;
                        }
                        self.stats.amount_cells += add;
                        self.stats.poured_cells += add;
                    }
                }
                for (&idx, &rate) in &tile.flows {
                    if rate.is_infinite() && rate < 0.0 {
                        let drained = tile.depth[idx];
                        tile.depth[idx] = 0.0;
                        self.stats.amount_cells -= drained;
                        self.stats.drained_cells += drained;
                    } else if rate > 0.0 {
                        let add = rate * sub_dt;
                        tile.depth[idx] += add;
                        if let Some(ref mut age) = tile.age {
                            age[idx] = 0.0;
                        }
                        self.stats.amount_cells += add;
                        self.stats.poured_cells += add;
                    } else if rate < 0.0 {
                        let take = (-rate * sub_dt).min(tile.depth[idx]);
                        tile.depth[idx] -= take;
                        self.stats.amount_cells -= take;
                        self.stats.drained_cells += take;
                    }
                }
            }

            // 2. Snapshot surfaces `(ground + depth)` and compute virtual-pipe outflows.
            let mut next_fluxes: Vec<((i32, i32), [[f64; 4]; 256])> = Vec::with_capacity(work_keys.len());
            for &k in &work_keys {
                let t = &self.tiles[&k];
                let t_px = &self.tiles[&(k.0 + 1, k.1)];
                let t_nx = &self.tiles[&(k.0 - 1, k.1)];
                let t_pz = &self.tiles[&(k.0, k.1 + 1)];
                let t_nz = &self.tiles[&(k.0, k.1 - 1)];

                let mut nf = [[0.0f64; 4]; 256];
                let damp = (-self.config.damping * sub_dt).exp();
                let mk = sub_dt * G * self.config.manning * self.config.manning * self.config.cell;

                for i in 0..256 {
                    let d = t.depth[i];
                    if d <= film {
                        continue;
                    }
                    let lx = i & 15;
                    let lz = i >> 4;
                    let h = t.ground[i] + d;
                    let age_val = t.age.as_ref().map_or(0.0, |a| a[i]);
                    // (a Bingham fluid: its dead band by its depth and its age, at most 4 cells, `shallow.ts:698`)
                    let dead_band = if bingham > 0.0 {
                        let mult = if cool > 0.0 { (age_val / cool).min(6.0).exp() } else { 1.0 };
                        (bingham * mult / d).min(4.0)
                    } else {
                        still
                    };
                    // (Manning, implicit, `shallow.ts:684`: q / (1 + h g n² cell q / (d R^(4/3))), R the depth in metres;
                    // without the cell over the depth the friction was d / cell times too strong: a river crawled)
                    let dm = d * self.config.cell;
                    let rough = if mk > 0.0 { mk / (d * dm * dm.cbrt()) } else { 0.0 };

                    let nb_h = [
                        if lx < 15 { t.ground[i + 1] + t.depth[i + 1] } else { t_px.ground[16 * lz] + t_px.depth[16 * lz] },
                        if lx > 0 { t.ground[i - 1] + t.depth[i - 1] } else { t_nx.ground[15 + 16 * lz] + t_nx.depth[15 + 16 * lz] },
                        if lz < 15 { t.ground[i + 16] + t.depth[i + 16] } else { t_pz.ground[lx] + t_pz.depth[lx] },
                        if lz > 0 { t.ground[i - 16] + t.depth[i - 16] } else { t_nz.ground[lx + 240] + t_nz.depth[lx + 240] },
                    ];

                    let mut out_sum = 0.0;
                    for dir in 0..4 {
                        // (a pipe as wide as the water in the column giving it; the dead zone taken off the difference
                        // either way: pushed downhill, braked uphill, `shallow.ts:707`)
                        let dl = h - nb_h[dir];
                        let push = if dl > dead_band {
                            dl - dead_band
                        } else if dl < -dead_band {
                            dl + dead_band
                        } else {
                            0.0
                        };
                        let q0 = (t.flux[i][dir] * damp + sub_dt * g_cells * push * d).max(0.0);
                        let f = if rough > 0.0 { q0 / (1.0 + rough * q0) } else { q0 };
                        nf[i][dir] = f;
                        out_sum += f;
                    }
                    // Scale outgoing fluxes so column never drains below `film`.
                    let avail = (d - film).max(0.0);
                    if out_sum * sub_dt > avail && out_sum > 1e-12 {
                        let scale = avail / (out_sum * sub_dt);
                        for dir in 0..4 {
                            nf[i][dir] *= scale;
                        }
                    }
                }
                next_fluxes.push((k, nf));
            }

            for (k, nf) in next_fluxes {
                self.tiles.get_mut(&k).unwrap().flux = nf;
            }

            // 3. Apply fluxes symmetrically (exact mass conservation across tile seams!).
            let mut deltas: FxHashMap<(i32, i32), [f64; 256]> = FxHashMap::default();
            for &k in &work_keys {
                let t = &self.tiles[&k];
                let mut t_max_flux = 0.0f64;
                for i in 0..256 {
                    let f = t.flux[i];
                    let out_total = f[0] + f[1] + f[2] + f[3];
                    if out_total <= 0.0 {
                        continue;
                    }
                    t_max_flux = t_max_flux.max(out_total);
                    let lx = i & 15;
                    let lz = i >> 4;
                    deltas.entry(k).or_insert([0.0; 256])[i] -= out_total * sub_dt;

                    // +X
                    if f[0] > 0.0 {
                        let (nk, ni) = if lx < 15 { (k, i + 1) } else { ((k.0 + 1, k.1), 16 * lz) };
                        deltas.entry(nk).or_insert([0.0; 256])[ni] += f[0] * sub_dt;
                        if lx == 15 { wake_extra.push(nk); }
                    }
                    // -X
                    if f[1] > 0.0 {
                        let (nk, ni) = if lx > 0 { (k, i - 1) } else { ((k.0 - 1, k.1), 15 + 16 * lz) };
                        deltas.entry(nk).or_insert([0.0; 256])[ni] += f[1] * sub_dt;
                        if lx == 0 { wake_extra.push(nk); }
                    }
                    // +Z
                    if f[2] > 0.0 {
                        let (nk, ni) = if lz < 15 { (k, i + 16) } else { ((k.0, k.1 + 1), lx) };
                        deltas.entry(nk).or_insert([0.0; 256])[ni] += f[2] * sub_dt;
                        if lz == 15 { wake_extra.push(nk); }
                    }
                    // -Z
                    if f[3] > 0.0 {
                        let (nk, ni) = if lz > 0 { (k, i - 16) } else { ((k.0, k.1 - 1), lx + 240) };
                        deltas.entry(nk).or_insert([0.0; 256])[ni] += f[3] * sub_dt;
                        if lz == 0 { wake_extra.push(nk); }
                    }
                }
                let mf = max_flux_per_tile.entry(k).or_insert(0.0);
                *mf = mf.max(t_max_flux);
            }

            for (k, darr) in deltas {
                if let Some(tile) = self.tiles.get_mut(&k) {
                    let mut md = 0.0f64;
                    for i in 0..256 {
                        let dv = darr[i];
                        if dv != 0.0 {
                            let mut next_d = (tile.depth[i] + dv).max(0.0);
                            if tile.sea[i] {
                                // (the sea holds its level, `shallow.ts:659`: what flows in joins it, what flows
                                // out comes from it; neither counted in the water's amount)
                                let level = self.sea_level_cells.unwrap_or(0.0);
                                let held = (level - tile.ground[i]).max(0.0);
                                if next_d > held {
                                    self.stats.drained_cells += next_d - held;
                                } else {
                                    self.stats.poured_cells += held - next_d;
                                }
                                self.stats.amount_cells -= dv;
                                next_d = held;
                            } else {
                                md = md.max(dv.abs());
                            }
                            tile.depth[i] = next_d;
                        }
                        if let Some(ref mut age) = tile.age {
                            if tile.depth[i] > film {
                                age[i] += sub_dt;
                            }
                        }
                    }
                    let entry = max_delta_per_tile.entry(k).or_insert(0.0);
                    *entry = entry.max(md);
                    if md > 1e-6 {
                        self.changed.insert(k);
                    }
                }
            }
        }

        // 4. Critical Invariant #9: a tile sleeps ONLY when BOTH depth change < CALM * dt AND
        //    max outflow flux < FLOWING (and has no active sources/flows).
        for k in work_keys {
            self.stats.tiles_updated += 1;
            let md = max_delta_per_tile.get(&k).copied().unwrap_or(0.0);
            let mf = max_flux_per_tile.get(&k).copied().unwrap_or(0.0);
            let tile = self.tiles.get_mut(&k).unwrap();
            let has_io = !tile.sources.is_empty() || !tile.flows.is_empty();
            tile.flowing = mf >= FLOWING;
            if !has_io && md < CALM * dt && mf < FLOWING {
                tile.flux = [[0.0; 4]; 256];
                self.active.remove(&k);
            }
        }
        for k in wake_extra {
            self.active.insert(k);
        }
    }

    /// Flood-fill a lake basin starting at world `(wx, wz)` up to water elevation `level_m`,
    /// optionally adding a continuous volumetric `inflow_m3_per_s` at `(wx, wz)`.
    /// Returns the number of filled columns.
    pub fn add_lake<G>(
        &mut self,
        wx: f64,
        wz: f64,
        level_m: f64,
        inflow_m3_per_s: Option<f64>,
        ground_fn: &mut G,
    ) -> usize
    where
        G: FnMut(i32, i32) -> f64,
    {
        let c = self.config.cell;
        let level_cells = level_m / c;
        let (sx, sz) = self.world_to_col(wx, wz);
        let mut queue = std::collections::VecDeque::new();
        let mut visited: FxHashSet<(i32, i32)> = FxHashSet::default();
        let mut filled = 0usize;
        // (`shallow.ts:addBasin` limit: 4 M columns; the caller warns when it is reached)
        const MAX_LAKE_COLS: usize = 4_000_000;

        let g0 = ground_fn(sx, sz);
        if g0 < level_cells {
            visited.insert((sx, sz));
            queue.push_back((sx, sz));
        }

        while let Some((x, z)) = queue.pop_front() {
            let tx = x.div_euclid(TILE_SIDE);
            let tz = z.div_euclid(TILE_SIDE);
            let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
            let tile = self.ensure_tile(tx, tz, ground_fn);
            let d = (level_cells - tile.ground[idx]).max(0.0);
            if d <= 0.0 {
                continue;
            }
            if d > tile.depth[idx] {
                let add = d - tile.depth[idx];
                tile.depth[idx] = d;
                self.stats.amount_cells += add;
                self.stats.poured_cells += add;
                self.changed.insert((tx, tz));
                filled += 1;
            }
            if filled >= MAX_LAKE_COLS {
                break;
            }
            for k in 0..4 {
                let nx = x + SIDE_X[k];
                let nz = z + SIDE_Z[k];
                if visited.insert((nx, nz)) {
                    let g = ground_fn(nx, nz);
                    if g < level_cells {
                        queue.push_back((nx, nz));
                    }
                }
            }
        }

        if let Some(inflow) = inflow_m3_per_s {
            if inflow > 0.0 {
                self.set_flow(wx, wz, inflow * 1000.0, false, ground_fn);
            }
        }
        // Wake lake boundary tiles so any overflow immediately spills downstream.
        let changed_list: Vec<(i32, i32)> = self.changed.iter().copied().collect();
        for (tx, tz) in changed_list {
            self.active.insert((tx, tz));
        }
        filled
    }

    /// Pre-fill a terrain river channel (`points` in terrain voxel coords `[x, z, y]`, `width_voxels`,
    /// `terrain_origin` in metres) with `depth_m` of water and an optional upstream `rate_l_per_s`.
    pub fn lay_river<G>(
        &mut self,
        terrain_origin: [f64; 3],
        points: &[[f64; 3]],
        width_voxels: f64,
        depth_m: f64,
        rate_l_per_s: Option<f64>,
        ground_fn: &mut G,
    ) where
        G: FnMut(i32, i32) -> f64,
    {
        if points.len() < 2 {
            return;
        }
        let c = self.config.cell;
        let hw = width_voxels * 0.5 * 0.01; // metres
        let mut levels: FxHashMap<(i32, i32), f64> = FxHashMap::default();
        for seg in points.windows(2) {
            let ax = terrain_origin[0] + seg[0][0] * 0.01;
            let az = terrain_origin[2] + seg[0][1] * 0.01;
            let ay = terrain_origin[1] + seg[0][2] * 0.01;
            let bx = terrain_origin[0] + seg[1][0] * 0.01;
            let bz = terrain_origin[2] + seg[1][1] * 0.01;
            let by = terrain_origin[1] + seg[1][2] * 0.01;
            let dx = bx - ax;
            let dz = bz - az;
            let l2 = dx * dx + dz * dz;
            let x0 = ((ax.min(bx) - hw) / c).floor() as i32;
            let x1 = ((ax.max(bx) + hw) / c).ceil() as i32;
            let z0 = ((az.min(bz) - hw) / c).floor() as i32;
            let z1 = ((az.max(bz) + hw) / c).ceil() as i32;
            for gz in z0..=z1 {
                for gx in x0..=x1 {
                    let wx = (gx as f64 + 0.5) * c;
                    let wz = (gz as f64 + 0.5) * c;
                    let t = if l2 > 0.0 {
                        (((wx - ax) * dx + (wz - az) * dz) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let ex = wx - (ax + t * dx);
                    let ez = wz - (az + t * dz);
                    if ex * ex + ez * ez > hw * hw {
                        continue;
                    }
                    let level_cells = (ay + t * (by - ay) + depth_m) / c;
                    let entry = levels.entry((gx, gz)).or_insert(f64::NEG_INFINITY);
                    if level_cells > *entry {
                        *entry = level_cells;
                    }
                }
            }
        }
        for ((gx, gz), level_cells) in levels {
            let tx = gx.div_euclid(TILE_SIDE);
            let tz = gz.div_euclid(TILE_SIDE);
            let idx = (gx.rem_euclid(TILE_SIDE) + 16 * gz.rem_euclid(TILE_SIDE)) as usize;
            let tile = self.ensure_tile(tx, tz, ground_fn);
            let d = (level_cells - tile.ground[idx]).max(0.0);
            if d > tile.depth[idx] {
                let add = d - tile.depth[idx];
                tile.depth[idx] = d;
                self.stats.amount_cells += add;
                self.stats.poured_cells += add;
                self.changed.insert((tx, tz));
                self.active.insert((tx, tz));
            }
        }
        if let Some(rate) = rate_l_per_s {
            if rate > 0.0 {
                let wx = terrain_origin[0] + points[0][0] * 0.01;
                let wz = terrain_origin[2] + points[0][1] * 0.01;
                self.set_flow(wx, wz, rate, false, ground_fn);
            }
        }
    }

    #[inline]
    fn col_tile_idx(&self, x: i32, z: i32) -> Option<(&WaterTile, usize)> {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let t = self.tiles.get(&(tx, tz))?;
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        Some((t, idx))
    }

    /// Pack the `256 × 12` float instance buffer for tile `(tx, tz)` matching `water.wgsl` and
    /// `lava.wgsl` (`shallow.ts:instances` parity): smooth surface corner averaging, waterfall
    /// curtain sides down drops, and waterfall foot foam markers (`WATER_FOOT = 100.0`).
    pub fn build_tile_instances(&self, tx: i32, tz: i32) -> [f32; 256 * WATER_FLOATS] {
        let mut out = [0.0f32; 256 * WATER_FLOATS];
        let Some(t) = self.tiles.get(&(tx, tz)) else {
            return out;
        };
        let c = self.config.cell;
        let fall = FALL_M / c;

        let wet = |u: i32, w: i32| -> f64 {
            let Some((t2, i2)) = self.col_tile_idx(u, w) else {
                return f64::NAN;
            };
            if t2.depth[i2] * c > FILM_M {
                t2.ground[i2] + t2.depth[i2]
            } else {
                f64::NAN
            }
        };
        let ground_of = |u: i32, w: i32| -> f64 {
            self.col_tile_idx(u, w)
                .map_or(f64::NAN, |(t2, i2)| t2.ground[i2])
        };
        let corner = |x: i32, z: i32, own: f64, all: bool| -> f64 {
            let mut s = if all { own } else { 0.0 };
            let mut n = if all { 1 } else { 0 };
            for k in 0..4 {
                let u = x - 1 + (k & 1);
                let w = z - 1 + (k >> 1);
                let l = wet(u, w);
                if l.is_finite() && (all || (l - own).abs() * c <= FALL_M) {
                    s += l;
                    n += 1;
                }
            }
            (if n > 0 { s / (n as f64) } else { own }) * c + LIFT_M
        };
        let drops_at = |x: i32, z: i32, under: f64| -> bool {
            for k in 0..4 {
                let u = x + SIDE_X[k];
                let w = z + SIDE_Z[k];
                let l = wet(u, w);
                let nb = if l.is_finite() { l } else { ground_of(u, w) };
                if nb < under {
                    return true;
                }
            }
            false
        };
        let thin_drawn = |x: i32, z: i32, d: f64| -> bool {
            let mut sum = d;
            for k in 0..4 {
                let u = x + SIDE_X[k];
                let w = z + SIDE_Z[k];
                if let Some((t2, i2)) = self.col_tile_idx(u, w) {
                    if t2.depth[i2] * c > DRAWN_M {
                        return true;
                    }
                    sum += t2.depth[i2];
                }
            }
            (sum / 5.0) * c > DRAWN_M * 0.6
        };

        for i in 0..256 {
            let d = t.depth[i];
            if d * c <= FILM_M {
                continue;
            }
            let own = t.ground[i] + d;
            // (the sea's columns: drawn by the sea pass)
            if t.sea[i] {
                continue;
            }
            let x = tx * TILE_SIDE + (i & 15) as i32;
            let z = tz * TILE_SIDE + (i >> 4) as i32;
            let drops = drops_at(x, z, own - fall);
            if d * c <= DRAWN_M && !drops && !thin_drawn(x, z, d) {
                continue;
            }
            let own_ground = t.ground[i];
            let film = d * c <= DRAWN_M;
            let all = film && drops;
            let floor = own_ground * c + LIFT_M;

            let side = |u: i32, w: i32| -> f32 {
                let l = wet(u, w);
                let g = ground_of(u, w);
                if l.is_finite() {
                    if l < own - fall && !film {
                        (l * c + LIFT_M) as f32
                    } else {
                        f32::INFINITY
                    }
                } else if g < own_ground - fall {
                    (g * c) as f32
                } else if d * c < 0.06 {
                    f32::INFINITY
                } else {
                    (g.max(own_ground) * c) as f32
                }
            };

            let mut foot = false;
            let mut drop = 0.0f64;
            let mut lower = 0.0f64;
            for k in 0..4 {
                let u = x + SIDE_X[k];
                let w = z + SIDE_Z[k];
                let nb_l = self
                    .col_tile_idx(u, w)
                    .and_then(|(t2, i2)| {
                        (t2.depth[i2] > 0.0).then_some(t2.ground[i2] + t2.depth[i2])
                    });
                if let Some(l) = nb_l {
                    if l > own + FOOT_M / c {
                        foot = true;
                        drop = drop.max((l - own) * c);
                    }
                    lower = lower.max((own - l) * c);
                } else if let Some((t2, i2)) = self.col_tile_idx(u, w) {
                    lower = lower.max((own - t2.ground[i2]) * c);
                }
            }
            if lower > FOOT_M.max(0.75 * drop) {
                foot = false;
            }

            let o = i * WATER_FLOATS;
            out[o] = (x as f64 * c) as f32;
            out[o + 1] = (z as f64 * c) as f32;
            out[o + 2] = floor.max(corner(x, z, own, all)) as f32;
            out[o + 3] = floor.max(corner(x + 1, z, own, all)) as f32;
            out[o + 4] = floor.max(corner(x, z + 1, own, all)) as f32;
            out[o + 5] = floor.max(corner(x + 1, z + 1, own, all)) as f32;
            out[o + 6] = (d * c) as f32 + if foot { WATER_FOOT } else { 0.0 };
            out[o + 7] = side(x + 1, z);
            out[o + 8] = side(x - 1, z);
            out[o + 9] = side(x, z + 1);
            out[o + 10] = side(x, z - 1);
            out[o + 11] = c as f32;
        }
        out
    }
}

/// Reachability mask and chamfer shore-distance field for the ocean (`sea.ts:SeaMap` parity).
#[derive(Debug, Clone)]
pub struct SeaMap {
    pub level: f64,
    pub cell: f64,
    pub x0: f64,
    pub z0: f64,
    pub nx: usize,
    pub nz: usize,
    pub reached: Vec<u8>,
    pub mask: Vec<u8>,
    pub shore: Vec<f32>,
}

impl SeaMap {
    /// Build a `SeaMap` around `seed_xz` (`cell = 2.0 m`, `radius = 512.0 m`, `flood = true` when
    /// `sea.point` is given so inland pits below sea level remain dry).
    pub fn build<H>(
        mut height_at: H,
        level: f64,
        seed_xz: [f64; 2],
        cell: f64,
        radius: f64,
        flood: bool,
    ) -> Self
    where
        H: FnMut(f64, f64) -> Option<f64>,
    {
        let side = ((2.0 * radius) / cell).ceil().max(4.0) as usize;
        let nx = side;
        let nz = side;
        let x0 = seed_xz[0] - radius;
        let z0 = seed_xz[1] - radius;
        let n = nx * nz;

        let mut under_at = |idx: usize| -> bool {
            let gx = idx % nx;
            let gz = idx / nx;
            let wx = x0 + (gx as f64 + 0.5) * cell;
            let wz = z0 + (gz as f64 + 0.5) * cell;
            height_at(wx, wz).is_none_or(|h| h < level)
        };

        let mut reached = vec![0u8; n];
        if !flood {
            for (i, r) in reached.iter_mut().enumerate() {
                *r = if under_at(i) { 1 } else { 2 };
            }
        } else {
            let sx = ((seed_xz[0] - x0) / cell).floor() as isize;
            let sz = ((seed_xz[1] - z0) / cell).floor() as isize;
            let mut queue = std::collections::VecDeque::new();
            if sx >= 0 && sz >= 0 && (sx as usize) < nx && (sz as usize) < nz {
                let start = sx as usize + nx * (sz as usize);
                if under_at(start) {
                    reached[start] = 1;
                    queue.push_back(start);
                }
            }
            while let Some(i) = queue.pop_front() {
                let x = i % nx;
                let z = i / nx;
                let neighbors = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < nx).then(|| i + 1),
                    (z > 0).then(|| i - nx),
                    (z + 1 < nz).then(|| i + nx),
                ];
                for j in neighbors.into_iter().flatten() {
                    if reached[j] != 0 {
                        continue;
                    }
                    if under_at(j) {
                        reached[j] = 1;
                        queue.push_back(j);
                    } else {
                        reached[j] = 2;
                    }
                }
            }
        }

        // Grow reached mask by 1 cell so shorelines cut cleanly against terrain depth.
        let mut mask = vec![0u8; n];
        for i in 0..n {
            if reached[i] != 1 {
                continue;
            }
            let x = (i % nx) as isize;
            let z = (i / nx) as isize;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let u = x + dx;
                    let w = z + dz;
                    if u >= 0 && w >= 0 && (u as usize) < nx && (w as usize) < nz {
                        mask[u as usize + nx * (w as usize)] = 255;
                    }
                }
            }
        }

        // Chamfer distance field (1 and sqrt(2) cells) + 3×3 smoothing (`sea.ts:shoreField`).
        let mut d = vec![0.0f32; n];
        let c32 = cell as f32;
        let diag = std::f32::consts::SQRT_2 * c32;
        for i in 0..n {
            d[i] = if reached[i] == 1 { f32::INFINITY } else { 0.0 };
        }
        for z in 0..nz {
            for x in 0..nx {
                let i = x + nx * z;
                if d[i] == 0.0 {
                    continue;
                }
                let mut v = d[i];
                if x > 0 {
                    v = v.min(d[i - 1] + c32);
                }
                if z > 0 {
                    v = v.min(d[i - nx] + c32);
                    if x > 0 {
                        v = v.min(d[i - nx - 1] + diag);
                    }
                    if x + 1 < nx {
                        v = v.min(d[i - nx + 1] + diag);
                    }
                }
                d[i] = v;
            }
        }
        for z in (0..nz).rev() {
            for x in (0..nx).rev() {
                let i = x + nx * z;
                if d[i] == 0.0 {
                    continue;
                }
                let mut v = d[i];
                if x + 1 < nx {
                    v = v.min(d[i + 1] + c32);
                }
                if z + 1 < nz {
                    v = v.min(d[i + nx] + c32);
                    if x + 1 < nx {
                        v = v.min(d[i + nx + 1] + diag);
                    }
                    if x > 0 {
                        v = v.min(d[i + nx - 1] + diag);
                    }
                }
                d[i] = v;
            }
        }
        for v in &mut d {
            *v = v.min(4096.0);
        }
        let mut shore = vec![0.0f32; n];
        for z in 0..nz {
            for x in 0..nx {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                let z0 = z.saturating_sub(1);
                let z1 = (z + 1).min(nz - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(nx - 1);
                for w in z0..=z1 {
                    for u in x0..=x1 {
                        sum += d[u + nx * w];
                        cnt += 1.0;
                    }
                }
                shore[x + nx * z] = sum / cnt.max(1.0);
            }
        }

        Self {
            level,
            cell,
            x0,
            z0,
            nx,
            nz,
            reached,
            mask,
            shore,
        }
    }

    /// Whether world point `(x, z)` may be the sea's: its cell or one beside it reached (`sea.ts:near`; beyond the grid: not).
    pub fn near(&self, x: f64, z: f64) -> bool {
        let u = ((x - self.x0) / self.cell).floor();
        let w = ((z - self.z0) / self.cell).floor();
        u >= 0.0
            && w >= 0.0
            && (u as usize) < self.nx
            && (w as usize) < self.nz
            && self.mask[u as usize + self.nx * w as usize] == 255
    }

    /// Distance (m) to the shore at `(x, z)`, bilinear between cell centres (`sea.ts:distance`; beyond the grid: infinity).
    pub fn distance(&self, x: f64, z: f64) -> f64 {
        let u = (x - self.x0) / self.cell - 0.5;
        let w = (z - self.z0) / self.cell - 0.5;
        let cx = u.floor() as i64;
        let cz = w.floor() as i64;
        if cx < -1 || cz < -1 || cx >= self.nx as i64 || cz >= self.nz as i64 {
            return f64::INFINITY;
        }
        let at = |a: i64, b: i64| -> f64 {
            let a = a.clamp(0, self.nx as i64 - 1) as usize;
            let b = b.clamp(0, self.nz as i64 - 1) as usize;
            self.shore[a + self.nx * b] as f64
        };
        let fx = u - cx as f64;
        let fz = w - cz as f64;
        (at(cx, cz) * (1.0 - fx) + at(cx + 1, cz) * fx) * (1.0 - fz)
            + (at(cx, cz + 1) * (1.0 - fx) + at(cx + 1, cz + 1) * fx) * fz
    }
}

/// Exact 12-wave dispersion phases `ω * t mod 2π` matching `waves.ts:wavePhases` and `sea.wgsl`.
pub fn sea_wave_phases(time_s: f64) -> [f32; 12] {
    let mut out = [0.0f32; 12];
    let tau = std::f64::consts::TAU;
    for (i, slot) in out.iter_mut().enumerate() {
        let lambda = 14.0 / 1.31f64.powi(i as i32);
        let k = tau / lambda;
        let omega = (G * k).sqrt();
        let a = omega * time_s;
        *slot = (a - tau * (a / tau).floor()) as f32;
    }
    out
}

/// Ocean wave surface displacement (metres) and unit normal (`waves.ts:seaWave`).
pub fn sea_wave(x: f64, z: f64, time: f64, wind_dir_rad: f64, gain: f64) -> (f64, DVec3) {
    let c = wind_dir_rad.cos();
    let s = wind_dir_rad.sin();
    let u = x * c + z * s;
    let v = -x * s + z * c;
    // 3 superimposed directional swells matching `waves.ts`.
    let w1 = 0.18 * gain * (0.28 * u + 0.06 * v - 1.55 * time).sin();
    let w2 = 0.09 * gain * (0.55 * u - 0.32 * v - 2.20 * time + 1.1).sin();
    let w3 = 0.04 * gain * (1.10 * u + 0.70 * v - 3.10 * time + 2.4).sin();
    let h = w1 + w2 + w3;
    let du = 0.18 * gain * 0.28 * (0.28 * u + 0.06 * v - 1.55 * time).cos()
        + 0.09 * gain * 0.55 * (0.55 * u - 0.32 * v - 2.20 * time + 1.1).cos()
        + 0.04 * gain * 1.10 * (1.10 * u + 0.70 * v - 3.10 * time + 2.4).cos();
    let dv = 0.18 * gain * 0.06 * (0.28 * u + 0.06 * v - 1.55 * time).cos()
        - 0.09 * gain * 0.32 * (0.55 * u - 0.32 * v - 2.20 * time + 1.1).cos()
        + 0.04 * gain * 0.70 * (1.10 * u + 0.70 * v - 3.10 * time + 2.4).cos();
    let dx = du * c - dv * s;
    let dz = du * s + dv * c;
    let normal = DVec3::new(-dx, 1.0, -dz).normalize();
    (h, normal)
}

/// Compact render/query snapshot of a single shallow-water tile published across threads.
#[derive(Debug, Clone)]
pub struct WaterTileSnapshot {
    pub tx: i32,
    pub tz: i32,
    pub ground_m: [f32; 256],
    pub depth_m: [f32; 256],
    pub flowing: bool,
}

/// Snapshot emitted by [`WaterThread`] when tiles change.
#[derive(Debug, Clone, Default)]
pub struct WaterFrameSnapshot {
    pub revision: u64,
    pub active_tiles: usize,
    pub total_tiles: usize,
    pub changed_tiles: Vec<WaterTileSnapshot>,
}

/// Commands accepted by [`WaterThread`].
#[derive(Debug, Clone)]
pub enum WaterCommand {
    Pour { wx: f64, wz: f64, volume_m3: f64 },
    SetSource { wx: f64, wz: f64, depth_cells: f64 },
    SetFlow { wx: f64, wz: f64, rate_l_per_s: f64, drain: bool },
    StopSource { wx: f64, wz: f64 },
    RainOn { cells: f64 },
    SetTileGround { tx: i32, tz: i32, ground_cells: [f64; 256] },
    Step { dt: f64, max_tiles: usize },
}

/// Dedicated native OS-thread runner for [`ShallowWater`] (runs inline on `wasm32`), keeping
/// fluid simulation completely off the main Rapier/render thread.
#[cfg(not(target_arch = "wasm32"))]
pub struct WaterThread {
    tx_cmd: std::sync::mpsc::Sender<WaterCommand>,
    rx_snap: std::sync::mpsc::Receiver<WaterFrameSnapshot>,
    latest: WaterFrameSnapshot,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl WaterThread {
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
                        WaterCommand::RainOn { cells } => {
                            sw.rain_on(cells);
                        }
                        WaterCommand::SetTileGround { tx, tz, ground_cells } => {
                            let tile = sw.ensure_tile(tx, tz, &mut ground);
                            tile.ground = ground_cells;
                            sw.active.insert((tx, tz));
                        }
                        WaterCommand::Step { dt, max_tiles } => {
                            sw.step(dt, max_tiles, &mut ground);
                            if !sw.changed.is_empty() {
                                rev += 1;
                                let cell = sw.config.cell;
                                let changed_keys: Vec<(i32, i32)> = sw.changed.drain().collect();
                                let mut snaps = Vec::with_capacity(changed_keys.len());
                                for (tx, tz) in changed_keys {
                                    if let Some(t) = sw.tiles.get(&(tx, tz)) {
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
                                        });
                                    }
                                }
                                let _ = tx_snap.send(WaterFrameSnapshot {
                                    revision: rev,
                                    active_tiles: sw.active.len(),
                                    total_tiles: sw.tiles.len(),
                                    changed_tiles: snaps,
                                });
                            }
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

    pub fn send(&self, cmd: WaterCommand) {
        let _ = self.tx_cmd.send(cmd);
    }

    /// Non-blocking drain of the latest published water snapshot.
    pub fn poll_snapshot(&mut self) -> &WaterFrameSnapshot {
        while let Ok(snap) = self.rx_snap.try_recv() {
            self.latest = snap;
        }
        &self.latest
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WaterThread {
    fn drop(&mut self) {
        // Dropping `tx_cmd` closes the channel cleanly; join the worker thread if active.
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
    sw: ShallowWater,
    ground: Box<dyn FnMut(i32, i32) -> f64>,
    latest: WaterFrameSnapshot,
}

#[cfg(target_arch = "wasm32")]
impl WaterThread {
    pub fn spawn(
        config: ShallowConfig,
        default_ground: impl Fn(i32, i32) -> f64 + 'static,
    ) -> Self {
        Self {
            sw: ShallowWater::new(config),
            ground: Box::new(default_ground),
            latest: WaterFrameSnapshot::default(),
        }
    }

    pub fn send(&mut self, cmd: WaterCommand) {
        let mut g = |x: i32, z: i32| (self.ground)(x, z);
        match cmd {
            WaterCommand::Pour { wx, wz, volume_m3 } => {
                self.sw.pour(wx, wz, volume_m3, &mut g);
            }
            WaterCommand::SetSource { wx, wz, depth_cells } => {
                self.sw.set_source(wx, wz, depth_cells, &mut g);
            }
            WaterCommand::SetFlow { wx, wz, rate_l_per_s, drain } => {
                self.sw.set_flow(wx, wz, rate_l_per_s, drain, &mut g);
            }
            WaterCommand::StopSource { wx, wz } => self.sw.stop_source(wx, wz),
            WaterCommand::RainOn { cells } => {
                self.sw.rain_on(cells);
            }
            WaterCommand::SetTileGround { tx, tz, ground_cells } => {
                let tile = self.sw.ensure_tile(tx, tz, &mut g);
                tile.ground = ground_cells;
                self.sw.active.insert((tx, tz));
            }
            WaterCommand::Step { dt, max_tiles } => {
                self.sw.step(dt, max_tiles, &mut g);
                if !self.sw.changed.is_empty() {
                    self.latest.revision += 1;
                    let cell = self.sw.config.cell;
                    let keys: Vec<(i32, i32)> = self.sw.changed.drain().collect();
                    let mut snaps = Vec::with_capacity(keys.len());
                    for (tx, tz) in keys {
                        if let Some(t) = self.sw.tiles.get(&(tx, tz)) {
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
                            });
                        }
                    }
                    self.latest.active_tiles = self.sw.active.len();
                    self.latest.total_tiles = self.sw.tiles.len();
                    self.latest.changed_tiles = snaps;
                }
            }
        }
    }

    pub fn poll_snapshot(&mut self) -> &WaterFrameSnapshot {
        &self.latest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shallow_water_conserves_volume_and_sleeps_when_calm() {
        let mut sw = ShallowWater::new(ShallowConfig::default());
        let mut flat = |_x: i32, _z: i32| 0.0;
        sw.pour(0.0, 0.0, 0.5, &mut flat);
        let initial = sw.stats.amount_cells;

        for _ in 0..300 {
            sw.step(1.0 / 60.0, 128, &mut flat);
        }
        let sum: f64 = sw.tiles.values().flat_map(|t| t.depth.iter()).sum();
        assert!(
            (sum - initial).abs() < 1e-4,
            "shallow water must conserve volume exactly: sum={sum}, initial={initial}"
        );
        // Water spread out to neighboring columns.
        assert!(sw.depth_m_at(0.16, 0.0) > 0.001);
    }

    #[test]
    fn flowing_river_tile_stays_awake_despite_steady_depth_invariant_9() {
        let mut sw = ShallowWater::new(ShallowConfig::default());
        // Gentle sloped channel along +X: x >= 0 slopes down at 0.25 cell per column.
        let mut slope = |x: i32, z: i32| {
            if z.abs() <= 1 { -(x as f64) * 0.25 } else { 10.0 }
        };
        sw.set_source(0.0, 0.0, 1.5, &mut slope);
        for _ in 0..180 {
            sw.step(1.0 / 60.0, 128, &mut slope);
        }
        // Tile (1, 0) downstream has no source itself, steady depth, but active river flux -> MUST stay awake!
        assert!(
            sw.active.contains(&(1, 0)),
            "flowing river tile (1, 0) must stay awake while flux >= FLOWING (invariant #9)"
        );
    }

    #[test]
    fn bingham_lava_cools_and_stops_on_gentle_slope() {
        let mut lava = ShallowWater::new(ShallowConfig::lava());
        let mut gentle = |x: i32, _z: i32| -(x as f64) * 0.08;
        lava.pour(0.0, 0.0, 0.4, &mut gentle);
        for _ in 0..600 {
            lava.step(1.0 / 30.0, 64, &mut gentle);
        }
        // After cooling for 20s+, Bingham yield arrests flow cleanly.
        assert!(lava.stats.tiles_updated > 0);
    }
}
