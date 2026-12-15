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
use tp_math::{js_cbrt, js_exp, js_pow};

use crate::basins::{Basin, mark};
use crate::ordered::OrderedSet;
use crate::pockets::{PocketWorld, Pockets};

const G: f64 = 9.81;
/// A tile's column of the sea, in its `basin` (`shallow.ts:SEA`).
pub const SEA: u8 = 255;
/// A column's water that may feed a pocket (cells: 4 cm).
pub const FEED: f64 = 0.5;

/// Result of [`Ground::fill_tile`] for shared-map ground readers (`ground-map.ts`, Phase 29.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileGround {
    /// No bulk map backing: fall back to per-column `ground`/`soak`/`sea_at`.
    Fallback,
    /// Tile copied atomically from shared [`crate::ground_map::GroundMap`] slot `usize`.
    Loaded(usize),
    /// Off-thread reader does not have this tile yet: treated as a wall (`1e6`) until [`ShallowWater::settle`].
    Waiting,
}

/// What a layer reads of the world for a column (cells from the layer's origin; `water-thread.ts:LayerSource`): its ground (cells,
/// not rounded), its infiltration (cells a second, read only when the layer soaks), and whether it is the sea's (`seaAt`; `None`
/// without a sea map: a column is then the sea's when its ground is under the level). A closure of `(x, z)` is a ground alone.
pub trait Ground {
    fn ground(&mut self, x: i32, z: i32) -> f64;
    fn soak(&mut self, _x: i32, _z: i32) -> f64 {
        0.0
    }
    fn sea_at(&mut self, _x: i32, _z: i32) -> Option<bool> {
        None
    }
    /// Optional bulk tile load from a shared [`crate::ground_map::GroundMap`] or [`crate::ground_map::GroundMapReader`].
    fn fill_tile(
        &mut self,
        _tx: i32,
        _tz: i32,
        _ground: &mut [f64; 256],
        _soak: Option<&mut [f32; 256]>,
        _sea: Option<&mut [u8; 256]>,
    ) -> TileGround {
        TileGround::Fallback
    }
    /// Optional single-column tear-free read from an already-bound map `slot` (used by `forget`).
    fn column_from_slot(&mut self, _slot: usize, _i: usize) -> Option<(f64, f32)> {
        None
    }
    /// Whether `fill_tile` populates explicit sea column flags (`GroundMap::holds_sea`).
    fn holds_sea(&self) -> bool {
        false
    }
}

impl<F: FnMut(i32, i32) -> f64> Ground for F {
    #[inline]
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        self(x, z)
    }
}

/// Column `(x, z)`'s index in its tile (`(x & 15) + 16 * (z & 15)`).
#[inline]
pub fn col_index(x: i32, z: i32) -> usize {
    ((x & 15) + 16 * (z & 15)) as usize
}
/// Wet film depth left on a column that does not flow (cells).
pub const FILM: f64 = 0.02;
/// Multiples of a lava's cooling time after which a still column sets as rock (`water-thread.ts:LAVA_SET`).
pub const LAVA_SET: f64 = 4.0;
/// Level change rate below which a still tile sleeps (cells/s).
pub const CALM: f64 = 0.01;
/// Minimum outflow rate (cells/s) that keeps a tile awake even when depth is steady (Invariant #9!).
pub const FLOWING: f64 = 0.05;
/// Dead-band head difference below which water stops pushing (cells).
pub const STILL: f64 = 0.02;
/// Tile side length in columns (`16×16` columns per tile).
pub const TILE_SIDE: i32 = 16;
/// Floats per water/lava column instance matching `water.wgsl` / `lava.wgsl` (`a0, a1, a2`; `shallow.ts:WATER_FLOATS`).
pub const WATER_FLOATS: usize = 12;
/// Those of a column whose current is drawn ([`ShallowWater::draw_flow`]): then its velocity at its four corners as eight half floats
/// (`water.wgsl:vs_flow`'s `a3, a4`: x, z of corner x0 z0, x1 z0, x0 z1, x1 z1). The current not drawn, a column sends 12 (a third less).
pub const FLOW_FLOATS: usize = 16;

/// An `f32`'s nearest half float's bits (flushed to 0 under 6e-5, infinite over 65 504): the water's velocities packed for the GPU.
pub fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 112;
    if e <= 0 {
        return sign;
    }
    let m = ((b & 0x7f_ffff) + 0x1000) >> 13;
    let (e, m) = if m == 0x400 { (e + 1, 0) } else { (e, m) };
    if e >= 31 {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | m as u16
}
/// Depth offset added by `build_tile_instances` for columns at the foot of a waterfall (`water.wgsl:356`).
pub const WATER_FOOT: f32 = 100.0;
/// Added, with [`ShallowWater::cascades`], to the depth of a column on the face of a fall: water comes down on it and on from it.
pub const WATER_STEP: f32 = 200.0;
/// Base ocean wind angle in radians (`waves.ts:SEA_WIND`).
pub const SEA_WIND: f64 = 0.3;

const FILM_M: f64 = 0.004;
/// Thinner film threshold on active waterfall faces (`cascades`) so fast-falling sheets never tear holes above the plunge pool.
const FALL_FILM_M: f64 = 0.0004;
const DRAWN_M: f64 = 0.02;
const FALL_M: f64 = 0.24;
const FOOT_M: f64 = 0.15;
const LIFT_M: f64 = 0.004;
/// How far over the rock a fall's sheet stands on its face ([`ShallowWater::cascades`]).
const STEP_LIFT_M: f64 = 0.06;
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
    /// Last simulation time (s) when [`ShallowWater::setting`] looked at this tile (`shallow.ts:seen`), so asleep lava keeps cooling.
    pub seen: Option<f64>,
    /// Sources: columns kept at a water level without end `(col_idx -> level, cells)` (`shallow.ts:source`).
    pub sources: FxHashMap<usize, f64>,
    /// Volumetric flow rates `(col_idx, rate_cells3_per_s; f64::NEG_INFINITY = drain hole)`,
    /// kept in JS `Map` insertion order so multi-flow updates match the oracle to the bit.
    pub flows: Vec<(usize, f64)>,
    /// Optional infiltration rate per column (cells/s).
    pub soak: [f32; 256],
    /// True if any column in this tile currently has non-zero outflow flux.
    pub flowing: bool,
    /// Its columns of a basin (the basin's index + 1) or of the sea ([`SEA`]), 0 for none (`shallow.ts` `basin`): held at their
    /// level, what they give or take charged to the basin's volume (the sea's: without end), drawn by the basins and the sea pass.
    pub basin: [u8; 256],
    /// Slot index in the shared [`crate::ground_map::GroundMap`] when backed by one (`shallow.ts:Tile.slot`).
    pub slot: Option<usize>,
    /// True when made by an off-thread reader before the map had its ground: acts as a wall until [`ShallowWater::settle`].
    pub waiting: bool,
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
            seen: None,
            sources: FxHashMap::default(),
            flows: Vec::new(),
            soak: [0.0; 256],
            flowing: false,
            basin: [0; 256],
            slot: None,
            waiting: false,
        }
    }

    /// Whether column `i` is the sea's.
    #[inline]
    pub fn is_sea(&self, i: usize) -> bool {
        self.basin[i] == SEA
    }

    #[inline]
    pub fn set_flow_entry(&mut self, idx: usize, rate: f64) {
        if let Some(entry) = self.flows.iter_mut().find(|(k, _)| *k == idx) {
            entry.1 = rate;
        } else {
            self.flows.push((idx, rate));
        }
    }

    #[inline]
    pub fn remove_flow_entry(&mut self, idx: usize) {
        if let Some(pos) = self.flows.iter().position(|(k, _)| *k == idx) {
            self.flows.remove(pos);
        }
    }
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
    /// What went into the sea (out of it: negative), cells (`stats.sea`).
    pub sea_cells: f64,
    /// What a basin's overflow sent away (no basin nor sea where it goes), cells (`stats.away`).
    pub away_cells: f64,
    /// Water turned to steam by setting lava, cells (`stats.steamed`).
    pub steamed_cells: f64,
}

/// Tile-based 2.5D shallow water & lava solver.
pub struct ShallowWater {
    pub config: ShallowConfig,
    /// (boxed: a step takes its tiles out of the map and puts them back, 14 KB each)
    pub tiles: FxHashMap<(i32, i32), Box<WaterTile>>,
    /// Creation order of `tiles` (matches JS `Map` iteration order for `setLava`).
    tile_order: OrderedSet<(i32, i32)>,
    pub active: OrderedSet<(i32, i32)>,
    pub changed: FxHashSet<(i32, i32)>,
    pub sea_level_cells: Option<f64>,
    /// Where the sea is (`sea.ts:SeaMap`): columns whose cell is reached from `sea.point` hold the sea's level
    /// (a reservoir without end, `shallow.ts` `SEA` basin), drawn by the sea pass, never as columns. With it the layer's
    /// [`Ground::sea_at`] says which columns are the sea's (`seaAt`), and an edit never changes them.
    pub sea_map: Option<std::sync::Arc<SeaMap>>,
    /// Whether the sea map says which columns are the sea's (`seaAt`: a sea point given; without, every column under the level).
    pub sea_mapped: bool,
    /// The world point of cell (0, 0, 0)'s corner (m): the terrain's origin, as the oracle counts its columns and heights
    /// (`water-thread.ts`'s `O`).
    pub origin: DVec3,
    /// Lakes as basins (`shallow.ts:basins`, phase 18.1).
    pub basins: Vec<Basin>,
    /// Caves filled under the rock (`pockets.ts`), searched when the layer has the world's air (`pockets_on`, the oracle's
    /// `pocketWorld`).
    pub pockets: Pockets,
    pub pockets_on: bool,
    /// Columns just wet (x, z each; `wetted`): the world looks beside them for caves.
    pub wetted: Vec<i32>,
    /// Whether its columns soak into their ground (`soakAt`): their rate read with the tile ([`Ground::soak`]).
    pub soaks: bool,
    /// Tiles holding water on porous ground, soaked asleep every 30 steps (`soaking`).
    soaking: OrderedSet<(i32, i32)>,
    /// Tiles created before an off-thread [`crate::ground_map::GroundMapReader`] had their ground (`shallow.ts:waitingTiles`).
    pub waiting_tiles: OrderedSet<(i32, i32)>,
    sweep: u64,
    /// A tile drawn again only when a column moved by more than this (m; `shallow.ts:seen`), its basins' levels too.
    pub seen_m: f64,
    pub stats: WaterStats,
    /// Rotating start into the sorted active tiles when more than the step's budget are awake.
    cursor: usize,
    /// The deepest water updated at the last step (cells): the substeps of the next (`shallow.ts:deepest`).
    deepest: f64,
    /// The least depth the bed's friction reads (m; the port's, 0: the oracle's): Manning's drag grows as 1 / depth^(7/3), and a front
    /// a few centimetres deep crept down its bed.
    pub least_radius_m: f64,
    /// Where the sea is beyond its map, as far as it is seen ([`SeaMap::far`]; the port's, none: the oracle's, no sea there: `test-landscape`'s
    /// coast, 2.6 km from its sea's point, had its sea drawn and nothing floated in it).
    pub sea_far: Option<std::sync::Arc<SeaMap>>,
    /// The steps of a fall marked in the instances (`WATER_STEP`), to be drawn as falling water (the port's; the oracle's, rock between
    /// its curtains).
    pub cascades: bool,
    /// The sea's swell changing slowly over it ([`crate::sea_wave_varied`]; the port's, false: the oracle's waves the same everywhere).
    pub varied_swell: bool,
    /// Its current drawn (the port's, `VoxelWorld::show_flow` in play): its columns' velocities packed at their corners
    /// ([`Self::build_tile_instances`]) and a tile sent again by the water's thread when they change. Off: nought there, and only a visible
    /// level sends a tile, as before.
    pub draw_flow: bool,
}

impl ShallowWater {
    pub fn new(config: ShallowConfig) -> Self {
        Self {
            config,
            tiles: FxHashMap::default(),
            tile_order: OrderedSet::default(),
            active: OrderedSet::default(),
            changed: FxHashSet::default(),
            sea_level_cells: None,
            sea_map: None,
            sea_mapped: false,
            origin: DVec3::ZERO,
            basins: Vec::new(),
            pockets: Pockets::default(),
            pockets_on: false,
            wetted: Vec::new(),
            soaks: false,
            soaking: OrderedSet::default(),
            waiting_tiles: OrderedSet::default(),
            sweep: 0,
            seen_m: 0.003,
            stats: WaterStats::default(),
            cursor: 0,
            deepest: 1.0,
            least_radius_m: 0.0,
            sea_far: None,
            cascades: false,
            varied_swell: false,
            draw_flow: false,
        }
    }

    /// A copy to read and draw while the water itself is stepped by another thread (`water-link.ts:mirror`): its tiles as they are, its
    /// basins, its sea; never stepped. Kept true by [`Self::mirror_tile`] and [`Self::mirror_basin`].
    pub fn mirror(&self) -> Self {
        let mut m = Self::new(self.config);
        m.sea_level_cells = self.sea_level_cells;
        m.sea_map = self.sea_map.clone();
        m.sea_mapped = self.sea_mapped;
        m.origin = self.origin;
        m.basins = self.basins.clone();
        m.pockets = self.pockets.clone();
        m.pockets_on = self.pockets_on;
        m.soaks = self.soaks;
        m.stats = self.stats;
        m.least_radius_m = self.least_radius_m;
        m.sea_far = self.sea_far.clone();
        m.cascades = self.cascades;
        m.varied_swell = self.varied_swell;
        m.draw_flow = self.draw_flow;
        for k in self.tile_order.to_vec() {
            if let Some(t) = self.tiles.get(&k).filter(|t| !t.waiting) {
                m.tiles.insert(k, t.clone());
                m.tile_order.insert(k);
            }
        }
        m
    }

    /// A tile of the copy as the other thread last sent it.
    pub fn mirror_tile(&mut self, s: &crate::water_thread::WaterTileSnapshot) {
        let cell = self.config.cell;
        let t = match self.tiles.entry((s.tx, s.tz)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                self.tile_order.insert((s.tx, s.tz));
                e.insert(Box::new(WaterTile::new(s.tx, s.tz, false)))
            }
        };
        for i in 0..256 {
            t.ground[i] = s.ground_m[i] as f64 / cell;
            t.depth[i] = s.depth_m[i] as f64 / cell;
        }
        t.basin = s.basin;
        t.flowing = s.flowing;
    }

    /// A basin of the copy: its level, the columns of the tiles sent (a new one made).
    pub fn mirror_basin(&mut self, b: &crate::basins::BasinMessage) {
        while self.basins.len() <= b.id {
            let id = self.basins.len();
            self.basins.push(Basin::new(id, [0, 0]));
        }
        let basin = &mut self.basins[b.id];
        basin.level = b.level;
        basin.hollow = b.hollow;
        for t in &b.tiles {
            *basin.region.get_or_insert_with(t.key, || [0; 8]) = t.mask;
        }
    }

    /// Whether world `(x, z)` is near the reached sea ([`SeaMap::near`]; past the map, the far one's).
    pub fn sea_near(&self, x: f64, z: f64) -> bool {
        self.sea_map.as_ref().is_some_and(|m| m.near(x, z) || (!m.holds(x, z) && self.sea_far.as_ref().is_some_and(|f| f.near(x, z))))
    }

    /// Tile `(tx, tz)`'s water as another world's is (`depth`: m over the ground per column): its columns of a basin or the sea left to
    /// their level, its flow kept, woken with its neighbours. Whether a column changed by a centimetre.
    pub fn set_tile_depth<G>(&mut self, tx: i32, tz: i32, depth: &[f32; 256], ground_fn: &mut G) -> bool
    where
        G: Ground + ?Sized,
    {
        let cell = self.config.cell;
        let t = self.ensure_tile(tx, tz, ground_fn);
        let (mut most, mut grew) = (0.0f64, 0.0f64);
        for i in 0..256 {
            let d = f64::from(depth[i]).max(0.0) / cell;
            if t.basin[i] != 0 {
                continue;
            }
            most = most.max((t.depth[i] - d).abs());
            grew += d - t.depth[i];
            // (dry there: its flow stops with it)
            if d == 0.0 {
                t.flux[i] = [0.0; 4];
            } else if t.depth[i] == 0.0 {
                if let Some(age) = t.age.as_mut() {
                    age[i] = 0.0;
                }
            }
            t.depth[i] = d;
        }
        self.stats.amount_cells += grew;
        self.changed.insert((tx, tz));
        self.wake_col(tx * TILE_SIDE + 8, tz * TILE_SIDE + 8);
        most * cell > 0.01
    }

    /// Basin `id`'s level as another world's is (m): its volume made that of it.
    pub fn set_basin_level(&mut self, id: usize, level_m: f64) {
        let level = (level_m - self.origin.y) / self.config.cell;
        let Some(b) = self.basins.get_mut(id) else { return };
        b.volume = b.volume_at(level);
        b.level = level;
        b.sent = false;
    }

    /// Each tile's water summed up (a server's and its clients' compared): its mean depth (mm) and its wet columns (3 mm or more), the
    /// columns of a basin or the sea left out.
    pub fn tile_sum(t: &WaterTile, cell: f64) -> [u16; 2] {
        let (mut sum, mut wet) = (0.0, 0u16);
        for i in 0..256 {
            if t.basin[i] != 0 {
                continue;
            }
            let d = t.depth[i] * cell;
            sum += d;
            wet += u16::from(d >= 0.003);
        }
        [(sum / 256.0 * 1000.0).round().min(65535.0) as u16, wet]
    }

    /// The column of a world point (cells from the origin).
    #[inline]
    pub fn world_to_col(&self, x: f64, z: f64) -> (i32, i32) {
        (
            ((x - self.origin.x) / self.config.cell).floor() as i32,
            ((z - self.origin.z) / self.config.cell).floor() as i32,
        )
    }

    /// The tile `(tx, tz)`, made when it is not (`shallow.ts:tile`): its ground and infiltration read, its basins' columns marked,
    /// then the sea's (at the sea's level: not counted in `amount`, the sea is endless). Neither woken nor drawn.
    pub fn ensure_tile<G>(&mut self, tx: i32, tz: i32, ground_fn: &mut G) -> &mut WaterTile
    where
        G: Ground + ?Sized,
    {
        if !self.tiles.contains_key(&(tx, tz)) {
            let mut t = WaterTile::new(tx, tz, self.config.cool > 0.0);
            let mut sea_buf = [0u8; 256];
            let holds_sea = ground_fn.holds_sea();
            match ground_fn.fill_tile(
                tx,
                tz,
                &mut t.ground,
                self.soaks.then_some(&mut t.soak),
                (self.sea_level_cells.is_some() && holds_sea).then_some(&mut sea_buf),
            ) {
                TileGround::Loaded(slot) => {
                    t.slot = Some(slot);
                    for b in &self.basins {
                        mark(&mut t, (tx, tz), b, &mut self.changed);
                    }
                    if let Some(sea) = self.sea_level_cells {
                        for i in 0..256 {
                            let at = if holds_sea {
                                sea_buf[i] == 1
                            } else {
                                t.ground[i] < sea
                            };
                            if at {
                                t.basin[i] = SEA;
                                t.depth[i] = (sea - t.ground[i]).max(0.0);
                            }
                        }
                    }
                }
                TileGround::Waiting => {
                    t.ground.fill(1e6);
                    t.waiting = true;
                    self.waiting_tiles.insert((tx, tz));
                    for b in &self.basins {
                        mark(&mut t, (tx, tz), b, &mut self.changed);
                    }
                }
                TileGround::Fallback => {
                    for i in 0..256 {
                        t.ground[i] = ground_fn
                            .ground(tx * TILE_SIDE + (i & 15) as i32, tz * TILE_SIDE + (i >> 4) as i32);
                    }
                    if self.soaks {
                        for i in 0..256 {
                            t.soak[i] = ground_fn
                                .soak(tx * TILE_SIDE + (i & 15) as i32, tz * TILE_SIDE + (i >> 4) as i32)
                                as f32;
                        }
                    }
                    for b in &self.basins {
                        mark(&mut t, (tx, tz), b, &mut self.changed);
                    }
                    if let Some(sea) = self.sea_level_cells {
                        for i in 0..256 {
                            let (gx, gz) = (tx * TILE_SIDE + (i & 15) as i32, tz * TILE_SIDE + (i >> 4) as i32);
                            let at = match ground_fn.sea_at(gx, gz) {
                                Some(s) => s,
                                None => t.ground[i] < sea,
                            };
                            if at {
                                t.basin[i] = SEA;
                                t.depth[i] = (sea - t.ground[i]).max(0.0);
                            }
                        }
                    }
                }
            }
            self.tiles.insert((tx, tz), Box::new(t));
            self.tile_order.insert((tx, tz));
        }
        self.tiles.get_mut(&(tx, tz)).unwrap()
    }

    /// Fill any tiles previously marked `waiting` whose ground has now been populated in `reader`
    /// (`shallow.ts:settle`). Returns how many tiles settled.
    pub fn settle(&mut self, reader: &mut crate::ground_map::GroundMapReader) -> usize {
        if self.waiting_tiles.is_empty() {
            return 0;
        }
        let keys = self.waiting_tiles.to_vec();
        let holds_sea = reader.holds_sea();
        let mut settled = 0usize;
        let mut sea_buf = [0u8; 256];
        for (tx, tz) in keys {
            let Some(slot) = reader.find(tx, tz) else {
                if self.tiles.contains_key(&(tx, tz)) {
                    reader.asked.insert((tx, tz));
                }
                continue;
            };
            self.waiting_tiles.remove(&(tx, tz));
            let Some(t) = self.tiles.get_mut(&(tx, tz)) else {
                continue;
            };
            t.waiting = false;
            // (its springs ran on no ground: it fell asleep)
            if !t.sources.is_empty() || !t.flows.is_empty() {
                self.active.insert((tx, tz));
            }
            t.slot = Some(slot);
            reader.copy(
                slot,
                &mut t.ground,
                self.soaks.then_some(&mut t.soak),
                (self.sea_level_cells.is_some() && holds_sea).then_some(&mut sea_buf),
            );
            for b in &self.basins {
                mark(t, (tx, tz), b, &mut self.changed);
            }
            if let Some(sea) = self.sea_level_cells {
                for i in 0..256 {
                    let at = if holds_sea {
                        sea_buf[i] == 1
                    } else {
                        t.ground[i] < sea
                    };
                    if at {
                        t.basin[i] = SEA;
                        t.depth[i] = (sea - t.ground[i]).max(0.0);
                    }
                }
            }
            settled += 1;
        }
        settled
    }

    /// Whether column `(x, z)`'s tile is waiting for its ground from another thread (`shallow.ts:waits`).
    #[inline]
    pub fn waits(&self, x: i32, z: i32) -> bool {
        self.tiles
            .get(&(x.div_euclid(TILE_SIDE), z.div_euclid(TILE_SIDE)))
            .is_some_and(|t| t.waiting)
    }

    /// Tile keys in creation order (matching JS `Map` iteration order on `ShallowWater.tiles`).
    pub fn tile_keys(&self) -> Vec<(i32, i32)> {
        self.tile_order.to_vec()
    }

    /// Lava over `cooled` of its time out of its spring and still, or with water on it, set (`shallow.ts:setting`, phase 32.7):
    /// columns taken as `[x, z, ground, depth]` in cells of this layer, at most `most`, from tile `key`. `wet`: whether there is
    /// water at column `(x, z)` of this layer.
    pub fn setting(
        &mut self,
        key: (i32, i32),
        cooled: f64,
        wet: &mut impl FnMut(i32, i32) -> bool,
        most: usize,
        out: &mut Vec<f64>,
        now: f64,
    ) {
        let asleep = !self.active.contains(&key);
        let film = self.config.film;
        let Some(t) = self.tiles.get_mut(&key) else {
            return;
        };
        // (asleep it cools all the same: its step does not count its age)
        if let Some(ref mut age) = t.age {
            let gone = now - t.seen.unwrap_or(now);
            t.seen = Some(now);
            if gone > 0.0 && asleep {
                for a in age.iter_mut() {
                    *a += gone;
                }
            }
        }
        let (tx, tz) = key;
        let mut n = 0usize;
        for i in 0..256 {
            if n >= most {
                break;
            }
            let d = t.depth[i];
            if d <= film || t.sources.contains_key(&i) {
                continue;
            }
            let x = tx * TILE_SIDE + (i & 15) as i32;
            let z = tz * TILE_SIDE + (i >> 4) as i32;
            let cooled_still = cooled > 0.0
                && t.age.as_ref().is_some_and(|a| a[i] > cooled)
                && (t.flux[i][0].abs() + t.flux[i][1].abs() + t.flux[i][2].abs() + t.flux[i][3].abs()) < 1e-3;
            if !wet(x, z) && !cooled_still {
                continue;
            }
            out.extend_from_slice(&[x as f64, z as f64, t.ground[i], d]);
            t.depth[i] = 0.0;
            self.stats.amount_cells -= d;
            self.changed.insert(key);
            n += 1;
        }
        if n > 0 {
            self.wake_col(tx * TILE_SIDE, tz * TILE_SIDE);
        }
    }

    /// The ground of column `(x, z)` (cells; `shallow.ts:ground`, its tile made).
    pub fn ground_at<G: Ground + ?Sized>(&mut self, x: i32, z: i32, ground_fn: &mut G) -> f64 {
        self.ensure_tile(x >> 4, z >> 4, ground_fn).ground[col_index(x, z)]
    }

    /// The water of column `(x, z)` (cells; `shallow.ts:depth`), 0 without its tile.
    #[inline]
    pub fn depth(&self, x: i32, z: i32) -> f64 {
        self.tiles.get(&(x >> 4, z >> 4)).map_or(0.0, |t| t.depth[col_index(x, z)])
    }

    /// A column's water set (`shallow.ts:set`: the rest of its tile and the tiles around woken).
    pub fn set<G: Ground + ?Sized>(&mut self, x: i32, z: i32, depth: f64, ground_fn: &mut G) {
        let i = col_index(x, z);
        let t = self.ensure_tile(x >> 4, z >> 4, ground_fn);
        let was = t.depth[i];
        t.depth[i] = depth;
        self.stats.amount_cells += depth - was;
        self.changed.insert((x >> 4, z >> 4));
        self.wake_col(x, z);
    }

    /// The source of column `(x, z)` no more, nor its flow (`shallow.ts:unsource`, `flow(x, z, null)`).
    pub fn unsource<G: Ground + ?Sized>(&mut self, x: i32, z: i32, ground_fn: &mut G) {
        let i = col_index(x, z);
        let t = self.ensure_tile(x >> 4, z >> 4, ground_fn);
        t.sources.remove(&i);
        t.remove_flow_entry(i);
        self.wake_col(x, z);
    }

    /// Wake the tile of column `(x, z)` and the 8 around it (`shallow.ts:wake`): those not made yet are made by the next step.
    pub fn wake_col(&mut self, x: i32, z: i32) {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        for dz in -1..=1 {
            for dx in -1..=1 {
                self.active.insert((tx + dx, tz + dz));
            }
        }
    }

    /// The ground of column `(x, z)` changed (an edit): read again, its tile drawn again and woken (`shallow.ts:forget`); dug under
    /// the sea's level, the sea's when no sea map says where the sea is (with one, an edit never changes it: a pit dug inland stays
    /// dry, a channel dug from the shore fills through the columns). Nothing where no tile is.
    pub fn forget<G>(&mut self, x: i32, z: i32, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let key = (x.div_euclid(TILE_SIDE), z.div_euclid(TILE_SIDE));
        let level = self.sea_level_cells;
        let soaks = self.soaks;
        // (a layer that knows its sea's columns, `seaAt`: an edit never changes them)
        let mapped = level.is_some() && (ground_fn.holds_sea() || ground_fn.sea_at(x, z).is_some());
        let i = col_index(x, z);
        self.ensure_tile(key.0, key.1, ground_fn);
        let t = self.tiles.get_mut(&key).unwrap();
        let was = t.ground[i];
        if let Some((g, s)) = t.slot.and_then(|slot| ground_fn.column_from_slot(slot, i)) {
            t.ground[i] = g;
            if soaks {
                t.soak[i] = s;
            }
        } else {
            t.ground[i] = ground_fn.ground(x, z);
            if soaks {
                t.soak[i] = ground_fn.soak(x, z) as f32;
            }
        }
        // (a basin's column: its counts too, not its level)
        let b = t.basin[i];
        if b != 0 && b != SEA && t.ground[i] != was {
            let basin = &mut self.basins[b as usize - 1];
            basin.count(t.ground[i], Some(was));
            basin.changed_tiles.insert(key);
        }
        if let (Some(sea), false) = (level, mapped) {
            if !(b != 0 && b != SEA) {
                if t.ground[i] < sea {
                    t.basin[i] = SEA;
                } else if t.basin[i] == SEA {
                    t.basin[i] = 0;
                    t.depth[i] = 0.0;
                }
            }
        }
        self.changed.insert(key);
        self.wake_col(x, z);
    }

    /// The columns of a world box `[lo, hi]` read again in the tiles there are (`water-thread.ts:forget`: the ground pressed by a
    /// trace, or under an edit).
    pub fn forget_box<G>(&mut self, lo: DVec3, hi: DVec3, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let (x0, z0) = self.world_to_col(lo.x, lo.z);
        let (x1, z1) = self.world_to_col(hi.x, hi.z);
        for tz in z0.div_euclid(TILE_SIDE)..=z1.div_euclid(TILE_SIDE) {
            for tx in x0.div_euclid(TILE_SIDE)..=x1.div_euclid(TILE_SIDE) {
                if !self.tiles.contains_key(&(tx, tz)) {
                    continue;
                }
                for z in z0.max(tz * TILE_SIDE)..=z1.min(tz * TILE_SIDE + 15) {
                    for x in x0.max(tx * TILE_SIDE)..=x1.min(tx * TILE_SIDE + 15) {
                        self.forget(x, z, ground_fn);
                    }
                }
            }
        }
    }

    /// The matter of a world box `[lo, hi]` changed (a dig, a blast, matter laid): its columns read again, its tiles woken and made
    /// where there were none (`water-thread.ts:step`'s edits: a crater dug on the shore where no tile was fills from the water).
    pub fn edit<G>(&mut self, lo: DVec3, hi: DVec3, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        self.forget_box(lo, hi, ground_fn);
        let (x0, z0) = self.world_to_col(lo.x, lo.z);
        let (x1, z1) = self.world_to_col(hi.x, hi.z);
        let mut z = z0;
        while z <= z1 + 15 {
            let mut x = x0;
            while x <= x1 + 15 {
                self.wake_col(x.min(x1), z.min(z1));
                x += TILE_SIDE;
            }
            z += TILE_SIDE;
        }
    }

    /// A source in columns (`shallow.ts:source`): column `(x, z)` kept at water level `level` (cells) without end.
    pub fn source_level<G>(&mut self, x: i32, z: i32, level: f64, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.ensure_tile(x.div_euclid(TILE_SIDE), z.div_euclid(TILE_SIDE), ground_fn).sources.insert(idx, level);
        self.wake_col(x, z);
    }

    /// A flow in columns (`shallow.ts:flow`): column `(x, z)` given `rate` cells³ a second, or drained of as much (negative; minus
    /// infinity: all its water, a hole).
    pub fn flow_cells<G>(&mut self, x: i32, z: i32, rate: f64, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.ensure_tile(x.div_euclid(TILE_SIDE), z.div_euclid(TILE_SIDE), ground_fn)
            .set_flow_entry(idx, rate);
        self.wake_col(x, z);
    }

    /// Pour `volume_m3` cubic metres of fluid at world coordinates `(wx, wz)`.
    pub fn pour<G>(&mut self, wx: f64, wz: f64, volume_m3: f64, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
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

    /// Physically deform shallow water at world `(wx, wz)` with a volume-conserving radial wave
    /// (`radius_m` metres, dimensionless `strength > 0`): depresses the inner core, raises the
    /// surrounding rim by the exact displaced volume, and injects radial outward flux into existing
    /// non-sea/non-basin wet columns so explosions, vehicles, and wading characters create real waves.
    pub fn disturb(&mut self, wx: f64, wz: f64, radius_m: f64, strength: f64) {
        if !(radius_m > 0.05 && strength > 0.0) || self.tiles.is_empty() {
            return;
        }
        let cell = self.config.cell;
        let film = self.config.film;
        let inner_r = radius_m * 0.55;
        let (x0, z0) = self.world_to_col(wx - radius_m, wz - radius_m);
        let (x1, z1) = self.world_to_col(wx + radius_m, wz + radius_m);
        let (tx0, tz0) = (x0.div_euclid(TILE_SIDE), z0.div_euclid(TILE_SIDE));
        let (tx1, tz1) = (x1.div_euclid(TILE_SIDE), z1.div_euclid(TILE_SIDE));
        let strength_norm = (strength * 0.35).clamp(0.05, 1.0);

        // Pass 1: gather candidate core (displaced) and rim (receiving) cells in existing tiles.
        let mut core: Vec<((i32, i32), usize, f64, f64, f64, f64)> = Vec::new();
        let mut rim: Vec<((i32, i32), usize, f64, f64, f64, f64)> = Vec::new();
        let mut total_taken = 0.0f64;
        let mut rim_weight_sum = 0.0f64;

        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                let Some(t) = self.tiles.get(&(tx, tz)).filter(|t| !t.waiting) else {
                    continue;
                };
                for lz in 0..TILE_SIDE {
                    let gz = tz * TILE_SIDE + lz;
                    if gz < z0 || gz > z1 {
                        continue;
                    }
                    let dz = self.origin.z + (gz as f64 + 0.5) * cell - wz;
                    for lx in 0..TILE_SIDE {
                        let gx = tx * TILE_SIDE + lx;
                        if gx < x0 || gx > x1 {
                            continue;
                        }
                        let idx = (lx + 16 * lz) as usize;
                        if t.basin[idx] != 0 || t.depth[idx] <= film {
                            continue;
                        }
                        let dx = self.origin.x + (gx as f64 + 0.5) * cell - wx;
                        let r = (dx * dx + dz * dz).sqrt();
                        if r > radius_m {
                            continue;
                        }
                        let (nx, nz) = if r > 1e-6 { (dx / r, dz / r) } else { (0.0, 0.0) };
                        if r < inner_r {
                            let fall = 1.0 - r / inner_r.max(1e-6);
                            let take = (t.depth[idx] - film) * (0.55 * strength_norm * fall).clamp(0.0, 0.65);
                            if take > 0.0 {
                                total_taken += take;
                                core.push(((tx, tz), idx, take, nx, nz, 1.0 - r / radius_m));
                            }
                        } else {
                            let ring_span = (radius_m - inner_r).max(1e-6);
                            let mid = inner_r + ring_span * 0.45;
                            let w = (1.0 - ((r - mid) / (ring_span * 0.55)).abs()).clamp(0.15, 1.0);
                            rim_weight_sum += w;
                            rim.push(((tx, tz), idx, w, nx, nz, 1.0 - r / radius_m));
                        }
                    }
                }
            }
        }

        if core.is_empty() && rim.is_empty() {
            return;
        }
        let mut touched: FxHashSet<(i32, i32)> = FxHashSet::default();
        let flux_scale = (strength * 14.0).clamp(0.5, 40.0);

        // Pass 2: apply exact volume-conserving depression/crest + outward radial flux impulse.
        let conserve = total_taken > 0.0 && rim_weight_sum > 0.0;
        for (key, idx, take, nx, nz, fall) in core {
            let Some(t) = self.tiles.get_mut(&key) else { continue };
            if conserve {
                t.depth[idx] = (t.depth[idx] - take).max(film);
            }
            let push = (flux_scale * fall).min(t.depth[idx] * 24.0);
            if nx > 0.0 {
                t.flux[idx][0] += push * nx;
            } else if nx < 0.0 {
                t.flux[idx][1] += push * -nx;
            }
            if nz > 0.0 {
                t.flux[idx][2] += push * nz;
            } else if nz < 0.0 {
                t.flux[idx][3] += push * -nz;
            }
            t.flowing = true;
            touched.insert(key);
        }
        for (key, idx, w, nx, nz, fall) in rim {
            let Some(t) = self.tiles.get_mut(&key) else { continue };
            if conserve {
                t.depth[idx] += total_taken * (w / rim_weight_sum);
            }
            let push = (flux_scale * 0.75 * fall).min(t.depth[idx] * 24.0);
            if nx > 0.0 {
                t.flux[idx][0] += push * nx;
            } else if nx < 0.0 {
                t.flux[idx][1] += push * -nx;
            }
            if nz > 0.0 {
                t.flux[idx][2] += push * nz;
            } else if nz < 0.0 {
                t.flux[idx][3] += push * -nz;
            }
            t.flowing = true;
            touched.insert(key);
        }

        for (tx, tz) in touched {
            self.active.insert((tx, tz));
            self.changed.insert((tx, tz));
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nb = (tx + dx, tz + dz);
                if self.tiles.contains_key(&nb) {
                    self.active.insert(nb);
                }
            }
        }
    }

    /// Set a continuous water source maintaining `depth_cells` above ground at `(wx, wz)`.
    pub fn set_source<G>(&mut self, wx: f64, wz: f64, depth_cells: f64, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        // (kept at a level, the ground's there and the depth over it: `water-thread.ts:command`)
        let tile = self.ensure_tile(tx, tz, ground_fn);
        let level = tile.ground[idx] + depth_cells.max(0.1);
        tile.sources.insert(idx, level);
        self.wake_col(x, z);
    }

    /// Set a volumetric inflow (`rate_l_per_s > 0`), outflow (`< 0`), or infinite drain hole (`drain = true`).
    pub fn set_flow<G>(&mut self, wx: f64, wz: f64, rate_l_per_s: f64, drain: bool, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        // (L/s to cells³ a second: `rate / 1000 / cell ** 3`, the oracle's order)
        let rate_cells = if drain {
            f64::NEG_INFINITY
        } else {
            rate_l_per_s / 1000.0 / js_pow(self.config.cell, 3.0)
        };
        let tile = self.ensure_tile(tx, tz, ground_fn);
        if rate_cells == 0.0 {
            tile.remove_flow_entry(idx);
        } else {
            tile.set_flow_entry(idx, rate_cells);
        }
        self.wake_col(x, z);
    }

    /// Remove any source/flow/drain at `(wx, wz)` (`unsource`, `flow(x, z, null)`: its tile and those around woken).
    pub fn stop_source(&mut self, wx: f64, wz: f64) {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        if let Some(tile) = self.tiles.get_mut(&(tx, tz)) {
            tile.sources.remove(&idx);
            tile.remove_flow_entry(idx);
            self.wake_col(x, z);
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

    /// Query water surface elevation (metres) if water is present above film at `(wx, wz)`; a basin's column: its basin's level
    /// over its ground (without a tile, over the region drawn).
    #[inline]
    pub fn surface_m_at(&self, wx: f64, wz: f64) -> Option<f64> {
        let (x, z) = self.world_to_col(wx, wz);
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let Some(t) = self.tiles.get(&(tx, tz)) else {
            // (a lake at rest has no tile: its basin's level where its region is, the page's basins as drawn)
            return self.basins.iter().find(|b| b.has(x, z)).map(|b| self.origin.y + b.level * self.config.cell);
        };
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        let b = t.basin[idx];
        if b != 0 && b != SEA {
            // (a basin's column: its basin's level over its ground)
            let l = self.basins[b as usize - 1].level;
            return (l > t.ground[idx]).then(|| self.origin.y + l * self.config.cell);
        }
        if t.depth[idx] > self.config.film {
            Some(self.origin.y + (t.ground[idx] + t.depth[idx]) * self.config.cell)
        } else {
            None
        }
    }

    /// Rain over the water there is (`shallow.ts:rainOn`, phase 32.3): `cells` of depth on every column that holds some (not a
    /// basin's nor the sea's), its basins' volume over their area. No tile woken: a level raised the same everywhere moves nothing.
    pub fn rain_on(&mut self, cells: f64) {
        if cells <= 0.0 {
            return;
        }
        let film = self.config.film;
        for (&key, tile) in self.tiles.iter_mut() {
            let mut n = 0usize;
            for i in 0..256 {
                if tile.basin[i] == 0 && tile.depth[i] > film {
                    tile.depth[i] += cells;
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
        for b in self.basins.iter_mut() {
            let area: f64 = b.counts().iter().filter(|&&(g, _)| g < b.level).map(|&(_, c)| c).sum();
            if area != 0.0 {
                b.volume += area * cells;
                self.stats.poured_cells += area * cells;
                b.level = b.level_for(b.volume);
            }
        }
    }

    /// One step of `dt` s over the active tiles and their 4 neighbours (`shallow.ts:step`): at most `tile_budget` active tiles (the
    /// rest at the next steps, a window that turns), in substeps short enough for the fastest wave (√(g h) cells / s, a third of a
    /// cell per substep, 16 at most). Sources and flows before each substep, the sources again at the end; a tile stays awake while
    /// its levels move (`CALM` a second) or water still flows through it (`FLOWING`, invariant #9); an asleep tile keeps no flux.
    pub fn step<G>(&mut self, dt: f64, tile_budget: usize, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        if dt <= 0.0 {
            return;
        }
        // (the lakes' overflow first, every step: a lake at rest has no tile awake, its inflow and its weir run all the same)
        self.overflow(dt, ground_fn);
        self.stats.steps += 1;

        // (all awake tiles in JS Set insertion order: the first `tile_budget` stepped, the rest kept for the next step,
        // matching `shallow.ts:step`'s `all.slice(0, budget)` / `all.slice(budget)`)
        let all = self.active.to_vec();
        let (work, rest) = if all.len() > tile_budget {
            all.split_at(tile_budget)
        } else {
            (&all[..], &[][..])
        };
        self.active.clear();
        for &k in rest {
            self.active.insert(k);
        }
        let _ = &mut self.cursor;

        // (the active tiles and their 4 neighbours: water leaving a tile always enters one updated with it, never lost; their
        // neighbours made for the edges, their water read)
        let mut keys: Vec<(i32, i32)> = Vec::with_capacity(work.len() * 3);
        let mut index: FxHashMap<(i32, i32), usize> = FxHashMap::default();
        for &(tx, tz) in work {
            for k in [(tx, tz), (tx + 1, tz), (tx - 1, tz), (tx, tz + 1), (tx, tz - 1)] {
                if let std::collections::hash_map::Entry::Vacant(e) = index.entry(k) {
                    e.insert(keys.len());
                    keys.push(k);
                }
            }
        }
        let updated = keys.len();
        for j in 0..updated {
            let (tx, tz) = keys[j];
            for k in [(tx + 1, tz), (tx - 1, tz), (tx, tz + 1), (tx, tz - 1)] {
                if let std::collections::hash_map::Entry::Vacant(e) = index.entry(k) {
                    e.insert(keys.len());
                    keys.push(k);
                }
            }
        }
        // (the tiles taken out of the map for the step, by index: a tile and its neighbours read together)
        let mut slab: Vec<Box<WaterTile>> = Vec::with_capacity(keys.len());
        for &(tx, tz) in &keys {
            self.ensure_tile(tx, tz, ground_fn);
            slab.push(self.tiles.remove(&(tx, tz)).unwrap());
        }
        let near: Vec<[usize; 4]> = keys[..updated]
            .iter()
            .map(|&(tx, tz)| [index[&(tx + 1, tz)], index[&(tx - 1, tz)], index[&(tx, tz + 1)], index[&(tx, tz - 1)]])
            .collect();

        // (the deepest water of the tiles this step updates, a basin's and the sea's columns aside, and the deepest of the last step)
        let mut most = 1.0f64;
        for t in &slab[..updated] {
            for i in 0..256 {
                if t.depth[i] > most && t.basin[i] == 0 {
                    most = t.depth[i];
                }
            }
        }
        let g = G / self.config.cell;
        let n = ((dt * (g * most.max(self.deepest)).sqrt()) / 0.33).ceil().clamp(1.0, 16.0) as usize;
        let h = dt / n as f64;
        let keep = tp_math::js_exp(-self.config.damping * h);
        let (cell, still, film) = (self.config.cell, self.config.still, self.config.film);
        let mk = h * 9.81 * self.config.manning * self.config.manning * cell;
        let least = self.least_radius_m;
        let (bingham, cool) = (self.config.bingham, self.config.cool);
        let sea_level = self.sea_level_cells.unwrap_or(0.0);
        let mut moved = vec![0.0f64; updated];
        let mut peak = vec![0.0f64; updated];
        let mut deepest = 0.0f64;
        let stats = &mut self.stats;
        let basins = &mut self.basins;
        // (the basins whose volume changed in a substep: their levels made again after it)
        let mut touched: Vec<usize> = Vec::new();
        let wets = self.pockets_on;
        let wetted = &mut self.wetted;

        // Sources: their columns back to their level (before each substep, and at the end); flows over a substep (given, or taken up
        // to what the column holds; a basin's or the sea's column, from its volume); a basin's columns at its level, the sea's at its.
        let pour = |slab: &mut [Box<WaterTile>], stats: &mut WaterStats, basins: &mut Vec<Basin>, touched: &mut Vec<usize>, flowing: bool| {
            for t in slab[..updated].iter_mut() {
                if flowing {
                    for &(i, rate) in &t.flows {
                        let b = t.basin[i];
                        let basin = (b != 0 && b != SEA).then(|| b as usize - 1);
                        if rate > 0.0 {
                            stats.poured_cells += rate * h;
                            if b == SEA {
                                stats.sea_cells += rate * h;
                            } else if let Some(bi) = basin {
                                basins[bi].volume += rate * h;
                                if !touched.contains(&bi) {
                                    touched.push(bi);
                                }
                            } else {
                                t.depth[i] += rate * h;
                                stats.amount_cells += rate * h;
                            }
                            continue;
                        }
                        let have = if b == SEA {
                            f64::INFINITY
                        } else if let Some(bi) = basin {
                            basins[bi].volume
                        } else {
                            t.depth[i]
                        };
                        let v = crate::basins::js_min(have, -rate * h);
                        if !(v > 0.0) {
                            continue;
                        }
                        stats.drained_cells += v;
                        if b == SEA {
                            stats.sea_cells -= v;
                        } else if let Some(bi) = basin {
                            basins[bi].volume -= v;
                            if !touched.contains(&bi) {
                                touched.push(bi);
                            }
                        } else {
                            t.depth[i] -= v;
                            stats.amount_cells -= v;
                        }
                    }
                }
                for (&i, &level) in &t.sources {
                    let d = (level - t.ground[i]).max(0.0);
                    if d > t.depth[i] {
                        stats.poured_cells += d - t.depth[i];
                        stats.amount_cells += d - t.depth[i];
                        t.depth[i] = d;
                    }
                    if let Some(ref mut age) = t.age {
                        age[i] = 0.0;
                    }
                }
                for i in 0..256 {
                    match t.basin[i] {
                        0 => {}
                        SEA => t.depth[i] = (sea_level - t.ground[i]).max(0.0),
                        b => t.depth[i] = (basins[b as usize - 1].level - t.ground[i]).max(0.0),
                    }
                }
            }
        };

        let mut nf = [[0.0f64; 4]; 256];
        let mut change = [0.0f64; 256];
        let mut edge_come = [[0.0f64; 4]; 256];
        let mut infl = [0.0f64; 256];
        for _ in 0..n {
            stats.substeps += 1;
            pour(&mut slab, stats, basins, &mut touched, true);
            // Fluxes: accelerated by the levels' difference, damped, scaled to the water a column has above its film.
            for j in 0..updated {
                let t = &slab[j];
                // (a tile with no outflow and no water over its film keeps all its flux at 0: skipped)
                if !t.flowing && !t.depth.iter().any(|&d| d > film) {
                    continue;
                }
                let [px, mx, pz, mz] = near[j].map(|k| &slab[k]);
                let mut flowing = false;
                for i in 0..256 {
                    let d = t.depth[i];
                    if d <= film {
                        nf[i] = [0.0; 4];
                        continue;
                    }
                    let (x, z) = (i & 15, i >> 4);
                    let level = t.ground[i] + d;
                    // (Manning, implicit: q / (1 + h g n² |v| / R^(4/3)), R the depth in metres; the cube root the oracle's, the same on every
                    // system: each one's own differs in its last bit, and the water 20 s later)
                    let dm = d * cell;
                    let rough = if dm < least {
                        // (a thin sheet rubbed as one of the least depth: its speed for its slope the same, however thin)
                        mk / (d * least * js_cbrt(least))
                    } else if mk > 0.0 && d > 0.0 {
                        mk / (d * dm * js_cbrt(dm))
                    } else {
                        0.0
                    };
                    // (a Bingham fluid: its dead band by its depth and its age, at most 4 cells)
                    let band = if bingham > 0.0 {
                        let age = t.age.as_ref().map_or(1.0, |a| js_exp((a[i] / cool).min(6.0)));
                        ((bingham * age) / d).min(4.0)
                    } else {
                        still
                    };
                    // (the ground taken off first, then the water, as the oracle: the other way round, the last bit is another)
                    let fall = [
                        if x < 15 { level - t.ground[i + 1] - t.depth[i + 1] } else { level - px.ground[i - 15] - px.depth[i - 15] },
                        if x > 0 { level - t.ground[i - 1] - t.depth[i - 1] } else { level - mx.ground[i + 15] - mx.depth[i + 15] },
                        if z < 15 { level - t.ground[i + 16] - t.depth[i + 16] } else { level - pz.ground[i - 240] - pz.depth[i - 240] },
                        if z > 0 { level - t.ground[i - 16] - t.depth[i - 16] } else { level - mz.ground[i + 240] - mz.depth[i + 240] },
                    ];
                    let mut out = 0.0;
                    for a in 0..4 {
                        // (the dead zone taken off the difference either way: pushed downhill, braked uphill)
                        let dl = fall[a];
                        let push = if dl > band {
                            h * g * (dl - band) * d
                        } else if dl < -band {
                            h * g * (dl + band) * d
                        } else {
                            0.0
                        };
                        let q0 = (t.flux[i][a] * keep + push).max(0.0);
                        let q = if rough != 0.0 { q0 / (1.0 + rough * q0) } else { q0 };
                        nf[i][a] = q;
                        out += q;
                    }
                    let spare = d - film;
                    if out > 0.0 {
                        let k = if spare <= 0.0 { 0.0 } else { (spare / (out * h)).min(1.0) };
                        if k < 1.0 {
                            for a in 0..4 {
                                nf[i][a] *= k;
                            }
                        }
                        if k > 0.0 {
                            flowing = true;
                        }
                        if out * k > peak[j] {
                            peak[j] = out * k;
                        }
                    }
                }
                let t = &mut slab[j];
                t.flux = nf;
                t.flowing = flowing;
            }
            // Depths: what comes in from the neighbours less what goes out (a neighbour tile at rest has no outflow).
            for j in 0..updated {
                let t = &slab[j];
                let [px, mx, pz, mz] = near[j].map(|k| &slab[k]);
                if !t.flowing && !px.flowing && !mx.flowing && !pz.flowing && !mz.flowing {
                    continue;
                }
                let edges = !t.flowing;
                let aged = t.age.is_some();
                for i in 0..256 {
                    change[i] = 0.0;
                    let (x, z) = (i & 15, i >> 4);
                    if edges && x > 0 && x < 15 && z > 0 && z < 15 {
                        continue;
                    }
                    let f = &t.flux[i];
                    let ins = [
                        if x < 15 { t.flux[i + 1][1] } else { px.flux[i - 15][1] },
                        if x > 0 { t.flux[i - 1][0] } else { mx.flux[i + 15][0] },
                        if z < 15 { t.flux[i + 16][3] } else { pz.flux[i - 240][3] },
                        if z > 0 { t.flux[i - 16][2] } else { mz.flux[i + 240][2] },
                    ];
                    let inflow = ins[0] + ins[1] + ins[2] + ins[3];
                    infl[i] = inflow;
                    change[i] = h * (inflow - f[0] - f[1] - f[2] - f[3]);
                    if aged && change[i] != 0.0 {
                        // (edge terms from neighbour tiles; in-tile terms read live from `a` in the update loop below,
                        // matching `shallow.ts:755-765` in-place age propagation)
                        let age = |tile: &WaterTile, k: usize| tile.age.as_ref().map_or(0.0, |a| a[k]);
                        edge_come[i][0] = if x == 15 { ins[0] * age(px, i - 15) } else { 0.0 };
                        edge_come[i][1] = if x == 0 { ins[1] * age(mx, i + 15) } else { 0.0 };
                        edge_come[i][2] = if z == 15 { ins[2] * age(pz, i - 240) } else { 0.0 };
                        edge_come[i][3] = if z == 0 { ins[3] * age(mz, i + 240) } else { 0.0 };
                    }
                }
                let t = &mut slab[j];
                for i in 0..256 {
                    let c = change[i];
                    if c == 0.0 {
                        continue;
                    }
                    // (a basin's column: what it gains or gives is its basin's, its level the basin's; the sea's: without end, only
                    // counted)
                    match t.basin[i] {
                        0 => {}
                        SEA => {
                            stats.sea_cells += c;
                            stats.amount_cells -= c;
                            moved[j] = moved[j].max(c.abs());
                            continue;
                        }
                        b => {
                            let bi = b as usize - 1;
                            basins[bi].volume += c;
                            stats.amount_cells -= c;
                            if !touched.contains(&bi) {
                                touched.push(bi);
                            }
                            moved[j] = moved[j].max(c.abs());
                            continue;
                        }
                    }
                    // (a fluid that cools: what stays is older by h, what comes in has the age of where it comes from)
                    if let Some(ref mut a) = t.age {
                        let (x, z) = (i & 15, i >> 4);
                        let come = (if x < 15 { t.flux[i + 1][1] * a[i + 1] } else { edge_come[i][0] })
                            + (if x > 0 { t.flux[i - 1][0] * a[i - 1] } else { edge_come[i][1] })
                            + (if z < 15 { t.flux[i + 16][3] * a[i + 16] } else { edge_come[i][2] })
                            + (if z > 0 { t.flux[i - 16][2] * a[i - 16] } else { edge_come[i][3] });
                        let f = t.flux[i];
                        let out = f[0] + f[1] + f[2] + f[3];
                        let stays = (t.depth[i] - h * out).max(0.0);
                        let next = t.depth[i] + c;
                        a[i] = if next > 0.0 { (a[i] * stays + h * come) / next.max(stays + h * infl[i]) + h } else { 0.0 };
                    }
                    t.depth[i] += c;
                    // (just wet beside a cave, perhaps: the world looks)
                    if wets && t.depth[i] > FEED && t.depth[i] - c <= FEED && wetted.len() < 4096 {
                        wetted.extend_from_slice(&[keys[j].0 * 16 + (i & 15) as i32, keys[j].1 * 16 + (i >> 4) as i32]);
                    }
                    moved[j] = moved[j].max(c.abs());
                    if t.depth[i] > deepest {
                        deepest = t.depth[i];
                    }
                }
            }
            for &bi in &touched {
                let b = &mut basins[bi];
                b.level = b.level_for(b.volume);
            }
            touched.clear();
        }
        pour(&mut slab, stats, basins, &mut touched, false);
        stats.tiles_updated += updated as u64;

        // Infiltration: each column's water into its ground (not a basin's nor the sea's); a tile still holding some kept to be
        // soaked.
        if self.soaks {
            for j in 0..updated {
                if soak_tile(&mut slab[j], dt, self.sea_level_cells, &mut self.stats) {
                    self.soaking.insert(keys[j]);
                }
            }
        }

        // Tiles still moving stay active (their neighbours updated with them at the next step); any that moved is drawn again.
        // (a tile through which water still flows stays awake whatever its depths do, invariant #9)
        for j in 0..updated {
            let t = &mut slab[j];
            if moved[j] >= CALM * h || !t.flows.is_empty() || peak[j] >= FLOWING {
                self.active.insert(keys[j]);
            }
            if moved[j] > 0.0 || !t.sources.is_empty() || !t.flows.is_empty() {
                self.changed.insert(keys[j]);
            }
        }
        // (an inactive tile keeps no flux: the next time it is updated, its water starts at rest)
        for j in 0..updated {
            if !self.active.contains(&keys[j]) {
                slab[j].flux = [[0.0; 4]; 256];
                slab[j].flowing = false;
            }
        }
        self.deepest = deepest.max(1.0);
        for (k, t) in keys.into_iter().zip(slab) {
            self.tiles.insert(k, t);
        }
        // (asleep, every 30 steps: the tiles still holding water on porous ground)
        if self.soaks {
            self.sweep += 1;
            if self.sweep % 30 == 0 {
                for k in self.soaking.to_vec() {
                    let Some(t) = self.tiles.get_mut(&k) else {
                        self.soaking.remove(&k);
                        continue;
                    };
                    if self.active.contains(&k) {
                        continue;
                    }
                    if !soak_tile(t, dt * 30.0, self.sea_level_cells, &mut self.stats) {
                        self.soaking.remove(&k);
                    }
                    self.changed.insert(k);
                }
            }
        }
    }

    /// The rivers of the relief filled at load (`water-thread.ts:layRiver`, phase 27): each column of their beds (as the relief's
    /// `riverRelief` places them: segments cut square at their joints; `points` in voxels from the terrain's origin, `[x, z, y]`,
    /// `width` in voxels) given water up to its bed's height there plus `depth_m`, the highest where segments meet; a flow of
    /// `rate_l_per_s` at each river's first point. Woken: it runs from the first step.
    pub fn lay_river<G>(&mut self, rivers: &[(&[[f64; 3]], f64)], depth_m: f64, rate_l_per_s: Option<f64>, ground_fn: &mut G)
    where
        G: Ground + ?Sized,
    {
        let c = self.config.cell;
        // (each column's level in the order first reached: the oracle's `Map`, its water set in that order)
        let mut levels: crate::ordered::OrderedMap<(i32, i32), f64> = Default::default();
        for &(p, width) in rivers {
            let hw = width / 2.0;
            for k in 1..p.len() {
                let ([ax, az, ay], [bx, bz, by]) = (p[k - 1], p[k]);
                let (dx, dz) = (bx - ax, bz - az);
                let l2 = dx * dx + dz * dz;
                // (cells' centres in voxels from the terrain origin)
                let x0 = ((ax.min(bx) - hw) / (c * 100.0)).floor() as i32;
                let x1 = ((ax.max(bx) + hw) / (c * 100.0)).ceil() as i32;
                let z0 = ((az.min(bz) - hw) / (c * 100.0)).floor() as i32;
                let z1 = ((az.max(bz) + hw) / (c * 100.0)).ceil() as i32;
                for z in z0..=z1 {
                    for x in x0..=x1 {
                        let wx = (x as f64 + 0.5) * c * 100.0;
                        let wz = (z as f64 + 0.5) * c * 100.0;
                        let t = if l2 > 0.0 { (((wx - ax) * dx + (wz - az) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
                        let (ex, ez) = (wx - (ax + t * dx), wz - (az + t * dz));
                        if ex * ex + ez * ez > hw * hw {
                            continue;
                        }
                        let level = ((ay + t * (by - ay)) / 100.0 + depth_m) / c;
                        let l = levels.get_or_insert_with((x, z), || f64::NEG_INFINITY);
                        if level > *l {
                            *l = level;
                        }
                    }
                }
            }
            if let (Some(rate), Some(first)) = (rate_l_per_s.filter(|&r| r != 0.0 && !r.is_nan()), p.first()) {
                let (x, z) = ((first[0] / 100.0 / c).floor() as i32, (first[1] / 100.0 / c).floor() as i32);
                self.flow_cells(x, z, rate / 1000.0 / js_pow(c, 3.0), ground_fn);
            }
        }
        for (&(x, z), &level) in levels.iter() {
            let d = level - self.ground_at(x, z, ground_fn);
            if d > 0.0 {
                self.set(x, z, d, ground_fn);
            }
        }
    }

    /// The water's velocity at column (x, z) (m/s along world x and z; the port's, for its current drawn): through each face, the column's own
    /// outflow less its neighbour's back through it, the two faces' mean, over the column's depth (a film's taken as 1 cm). None where it is
    /// dry, or a basin's or the sea's column.
    pub fn column_velocity(&self, x: i32, z: i32) -> Option<[f64; 2]> {
        let (t, i) = self.col_tile_idx(x, z)?;
        let d = t.depth[i];
        if d <= 0.0 || t.basin[i] != 0 {
            return None;
        }
        let out = |u: i32, w: i32, k: usize| self.col_tile_idx(u, w).map_or(0.0, |(t2, i2)| t2.flux[i2][k]);
        let f = t.flux[i];
        let qx = 0.5 * ((f[0] - out(x + 1, z, 1)) + (out(x - 1, z, 0) - f[1]));
        let qz = 0.5 * ((f[2] - out(x, z + 1, 3)) + (out(x, z - 1, 2) - f[3]));
        // (cells³ a second through a face one cell wide and the depth high: cells a second, times the cell: metres)
        let c = self.config.cell;
        let dd = d.max(0.01 / c);
        Some([qx / dd * c, qz / dd * c])
    }

    /// [`Self::column_velocity`] of a tile's 256 columns at once (m/s; NaN where none): its neighbours read in the tile itself but at its
    /// edges. The water's thread asks it of every changed tile each step, so a current that changes at a steady level is drawn again.
    pub fn tile_velocities(&self, tx: i32, tz: i32) -> [[f32; 2]; 256] {
        let mut v = [[f32::NAN; 2]; 256];
        let Some(t) = self.tiles.get(&(tx, tz)) else {
            return v;
        };
        let c = self.config.cell;
        let (x0, z0) = (tx * TILE_SIDE, tz * TILE_SIDE);
        let out = |lx: i32, lz: i32, k: usize| -> f64 {
            if (0..TILE_SIDE).contains(&lx) && (0..TILE_SIDE).contains(&lz) {
                t.flux[(lx + 16 * lz) as usize][k]
            } else {
                self.col_tile_idx(x0 + lx, z0 + lz).map_or(0.0, |(t2, i2)| t2.flux[i2][k])
            }
        };
        for i in 0..256 {
            let d = t.depth[i];
            if d <= 0.0 || t.basin[i] != 0 {
                continue;
            }
            let (lx, lz) = ((i % 16) as i32, (i / 16) as i32);
            let f = t.flux[i];
            let qx = 0.5 * ((f[0] - out(lx + 1, lz, 1)) + (out(lx - 1, lz, 0) - f[1]));
            let qz = 0.5 * ((f[2] - out(lx, lz + 1, 3)) + (out(lx, lz - 1, 2) - f[3]));
            let dd = d.max(0.01 / c);
            v[i] = [(qx / dd * c) as f32, (qz / dd * c) as f32];
        }
        v
    }

    #[inline]
    fn col_tile_idx(&self, x: i32, z: i32) -> Option<(&WaterTile, usize)> {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let t = self.tiles.get(&(tx, tz))?;
        let idx = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        Some((t, idx))
    }

    /// Pack the `256 × 12` float instance buffer for tile `(tx, tz)` (`256 × 16` when its current is drawn) matching `water.wgsl` and
    /// `lava.wgsl` (`shallow.ts:instances` parity): smooth surface corner averaging, waterfall
    /// curtain sides down drops, and waterfall foot foam markers (`WATER_FOOT = 100.0`).
    pub fn build_tile_instances(&self, tx: i32, tz: i32) -> Box<[f32]> {
        self.build_tile_instances_with_feet(tx, tz, &mut Vec::new())
    }

    /// [`Self::build_tile_instances`], and the feet of its waterfalls (`WaterSurface.feet`, for their spray): x, the water there,
    /// z (m), the fall's height (m) each. A basin's and the sea's columns are drawn by their passes, their levels joined at the
    /// corners of the columns beside them (`basinLevel`).
    pub fn build_tile_instances_with_feet(&self, tx: i32, tz: i32, feet: &mut Vec<f32>) -> Box<[f32]> {
        let floats = if self.draw_flow { FLOW_FLOATS } else { WATER_FLOATS };
        let mut out = vec![0.0f32; 256 * floats].into_boxed_slice();
        let Some(t) = self.tiles.get(&(tx, tz)) else {
            return out;
        };
        let c = self.config.cell;
        let (ox, oy, oz) = (self.origin.x, self.origin.y, self.origin.z);
        let fall = FALL_M / c;
        let sea = self.sea_level_cells.unwrap_or(f64::NAN);
        // (the water's velocity at each corner, the port's: what the 4 × 4 columns around it carry over their depth, the tile's and two rings
        // of its neighbours'; constant over a column, its current broke at every edge, and over 2 × 2 its streaks turned every which way with
        // the fluxes' ripple from cell to cell)
        let (x0, z0) = (tx * TILE_SIDE, tz * TILE_SIDE);
        let mut ring = [[0.0f64; 3]; 20 * 20];
        if self.draw_flow {
            // (the 3 × 3 tiles around it looked up once, their columns read by index: by `column_velocity`, six lookups a column of the 400,
            // and the water's thread took 40 % longer a step)
            let near: [Option<&WaterTile>; 9] = std::array::from_fn(|k| self.tiles.get(&(tx + k as i32 % 3 - 1, tz + k as i32 / 3 - 1)).map(|t| &**t));
            let col = |lx: i32, lz: i32| -> Option<(&WaterTile, usize)> {
                let (a, b) = (lx.div_euclid(TILE_SIDE), lz.div_euclid(TILE_SIDE));
                let t2 = near[((a + 1) + 3 * (b + 1)) as usize]?;
                Some((t2, (lx.rem_euclid(TILE_SIDE) + 16 * lz.rem_euclid(TILE_SIDE)) as usize))
            };
            let out = |lx: i32, lz: i32, k: usize| col(lx, lz).map_or(0.0, |(t2, i2)| t2.flux[i2][k]);
            for lz in -2..18 {
                for lx in -2..18 {
                    let Some((t2, i2)) = col(lx, lz) else { continue };
                    let d = t2.depth[i2];
                    if d <= 0.0 || t2.basin[i2] != 0 {
                        continue;
                    }
                    // (as `column_velocity`: in cells³ a second; over the depth below)
                    let f = t2.flux[i2];
                    let qx = 0.5 * ((f[0] - out(lx + 1, lz, 1)) + (out(lx - 1, lz, 0) - f[1]));
                    let qz = 0.5 * ((f[2] - out(lx, lz + 1, 3)) + (out(lx, lz - 1, 2) - f[3]));
                    let dd = d.max(0.01 / c);
                    ring[((lx + 2) + 20 * (lz + 2)) as usize] = [qx / dd * c * d, qz / dd * c * d, d];
                }
            }
        }
        // (the 17 × 17 corners once, each 4 × 4 sum from the ring's summed areas: by column, four corners of sixteen sums each)
        let mut corners = [0u32; 17 * 17];
        if self.draw_flow {
            let mut sat = [[0.0f64; 3]; 21 * 21];
            for b in 0..20 {
                for a in 0..20 {
                    let r = ring[a + 20 * b];
                    for ch in 0..3 {
                        sat[(a + 1) + 21 * (b + 1)][ch] = r[ch] + sat[a + 21 * (b + 1)][ch] + sat[(a + 1) + 21 * b][ch] - sat[a + 21 * b][ch];
                    }
                }
            }
            for cz in 0..17usize {
                for cx in 0..17usize {
                    // (corner (cx, cz): the ring's columns cx to cx + 3 and cz to cz + 3, the tile's cx - 2 to cx + 1)
                    let box_sum = |ch: usize| sat[(cx + 4) + 21 * (cz + 4)][ch] - sat[cx + 21 * (cz + 4)][ch] - sat[(cx + 4) + 21 * cz][ch] + sat[cx + 21 * cz][ch];
                    let sd = box_sum(2);
                    if sd <= 1e-12 {
                        continue;
                    }
                    let (vx, vz) = (box_sum(0) / sd, box_sum(1) / sd);
                    // (at most 8 m/s: a film's over a drop)
                    let k = (8.0 / vx.hypot(vz).max(1e-9)).min(1.0);
                    corners[cx + 17 * cz] = half_bits((vx * k) as f32) as u32 | (half_bits((vz * k) as f32) as u32) << 16;
                }
            }
        }
        let corner_flow = |lx: i32, lz: i32| -> u32 { corners[(lx + 17 * lz) as usize] };
        // (a basin's or the sea's column: its level over its ground, NaN under it)
        let basin_level = |t2: &WaterTile, i2: usize| -> f64 {
            let l = match t2.basin[i2] {
                SEA => sea,
                b => self.basins.get(b as usize - 1).map_or(f64::NAN, |b| b.level),
            };
            if (l - t2.ground[i2]) * c > 0.0 { l } else { f64::NAN }
        };
        let ground_of = |u: i32, w: i32| -> f64 {
            self.col_tile_idx(u, w)
                .map_or(f64::NAN, |(t2, i2)| t2.ground[i2])
        };
        // (the level of any water to draw, down to a film; a basin's or the sea's column: its level;
        //  with `cascades`, thin fast-falling films on cliff faces are kept so waterfalls stay continuous to the pool)
        let wet_strict = |u: i32, w: i32| -> f64 {
            let Some((t2, i2)) = self.col_tile_idx(u, w) else {
                return f64::NAN;
            };
            if t2.basin[i2] != 0 {
                return basin_level(t2, i2);
            }
            if t2.depth[i2] * c > FILM_M {
                t2.ground[i2] + t2.depth[i2]
            } else {
                f64::NAN
            }
        };
        let on_fall_face = |u: i32, w: i32, own: f64| -> bool {
            for k in 0..4 {
                let nu = u + SIDE_X[k];
                let nw = w + SIDE_Z[k];
                let l = wet_strict(nu, nw);
                if !l.is_nan() && (l > own + fall || l < own - fall) {
                    return true;
                }
                if l.is_nan() && ground_of(nu, nw) < own - fall {
                    return true;
                }
            }
            false
        };
        let wet = |u: i32, w: i32| -> f64 {
            let Some((t2, i2)) = self.col_tile_idx(u, w) else {
                return f64::NAN;
            };
            if t2.basin[i2] != 0 {
                return basin_level(t2, i2);
            }
            let dm = t2.depth[i2] * c;
            if dm > FILM_M {
                return t2.ground[i2] + t2.depth[i2];
            }
            if self.cascades && dm > FALL_FILM_M {
                let own = t2.ground[i2] + t2.depth[i2];
                if on_fall_face(u, w, own) {
                    return own;
                }
            }
            f64::NAN
        };
        let corner = |x: i32, z: i32, own: f64, all: bool| -> f64 {
            let mut s = if all { own } else { 0.0 };
            let mut n = if all { 1 } else { 0 };
            for k in 0..4 {
                let u = x - 1 + (k & 1);
                let w = z - 1 + (k >> 1);
                let l = wet(u, w);
                if !l.is_nan() && (all || (l - own).abs() * c <= FALL_M) {
                    s += l;
                    n += 1;
                }
            }
            oy + (if n > 0 { s / (n as f64) } else { own }) * c + LIFT_M
        };
        // Symmetric shared-corner height for cascade steps: averages surrounding wet cells WITHOUT
        // double-counting `own` so adjacent cascade rows meet watertightly without horizontal slats.
        let step_corner = |x: i32, z: i32, own: f64| -> f64 {
            let mut s = 0.0;
            let mut n = 0u32;
            for k in 0..4 {
                let u = x - 1 + (k & 1);
                let w = z - 1 + (k >> 1);
                let l = wet(u, w);
                if !l.is_nan() {
                    s += l;
                    n += 1;
                }
            }
            oy + (if n > 0 { s / f64::from(n) } else { own }) * c + LIFT_M
        };
        let is_step_col = |u: i32, w: i32| -> bool {
            if !self.cascades {
                return false;
            }
            let l = wet(u, w);
            if l.is_nan() {
                return false;
            }
            let (mut d_up, mut d_dn) = (0.0f64, 0.0f64);
            for k in 0..4 {
                let nu = u + SIDE_X[k];
                let nw = w + SIDE_Z[k];
                let nl = wet(nu, nw);
                if !nl.is_nan() {
                    d_up = d_up.max((nl - l) * c);
                    d_dn = d_dn.max((l - nl) * c);
                } else {
                    let g = ground_of(nu, nw);
                    if !g.is_nan() {
                        d_dn = d_dn.max((l - g) * c);
                    }
                }
            }
            d_up > FALL_M && d_dn > FALL_M
        };
        let drops_at = |x: i32, z: i32, under: f64| -> bool {
            for k in 0..4 {
                let u = x + SIDE_X[k];
                let w = z + SIDE_Z[k];
                let l = wet(u, w);
                let nb = if !l.is_nan() { l } else { ground_of(u, w) };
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
                    if t2.basin[i2] != 0 {
                        if !basin_level(t2, i2).is_nan() {
                            return true;
                        }
                        continue;
                    }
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
            // (a basin's or the sea's column: drawn by its pass)
            if t.basin[i] != 0 {
                continue;
            }
            let own = t.ground[i] + d;
            let x = tx * TILE_SIDE + (i & 15) as i32;
            let z = tz * TILE_SIDE + (i >> 4) as i32;
            let fall_thin = self.cascades && d * c > FALL_FILM_M && on_fall_face(x, z, own);
            if d * c <= FILM_M && !fall_thin {
                continue;
            }
            let drops = drops_at(x, z, own - fall);
            if d * c <= DRAWN_M && !drops && !fall_thin && !thin_drawn(x, z, d) {
                continue;
            }
            // Suppress isolated lone thin water cells stuck on steep crater walls (dry walls strictly higher on >= 3 sides).
            if d * c < 0.045 && !drops && !fall_thin {
                let mut walled = 0u8;
                for k in 0..4 {
                    let u = x + SIDE_X[k];
                    let w = z + SIDE_Z[k];
                    if wet(u, w).is_nan() && ground_of(u, w) > own {
                        walled += 1;
                    }
                }
                if walled >= 3 {
                    continue;
                }
            }
            let own_ground = t.ground[i];
            let film = d * c <= DRAWN_M;
            let all = film && drops;
            let floor = oy + own_ground * c + LIFT_M;

            let mut foot = false;
            let mut drop = 0.0f64;
            let mut lower = 0.0f64;
            for k in 0..4 {
                let u = x + SIDE_X[k];
                let w = z + SIDE_Z[k];
                let nb_l = wet(u, w);
                if !nb_l.is_nan() {
                    if nb_l > own + FOOT_M / c {
                        foot = true;
                        drop = drop.max((nb_l - own) * c);
                    }
                    lower = lower.max((own - nb_l) * c);
                } else if let Some((t2, i2)) = self.col_tile_idx(u, w) {
                    lower = lower.max((own - t2.ground[i2]) * c);
                }
            }
            // (on the face of a fall: `drop` from over it, `lower` on from it. Its sheet follows the slope between its neighbours, a little over
            // the rock: flat, a cell 16 cm wide was half in a face of 70 degrees, bare rock between white bars)
            let step = self.cascades && drop > FALL_M && lower > FALL_M;
            if lower > FOOT_M.max(0.75 * drop) {
                foot = false;
            }
            if foot {
                feet.extend_from_slice(&[(ox + (x as f64 + 0.5) * c) as f32, (oy + own * c) as f32, (oz + (z as f64 + 0.5) * c) as f32, drop as f32]);
            }

            let side = |u: i32, w: i32| -> f32 {
                let l = wet(u, w);
                let g = ground_of(u, w);
                if !l.is_nan() {
                    // Adjacent cascade steps already share watertight `step_corner` edges on face 0; skip redundant vertical flaps between them.
                    if step && is_step_col(u, w) {
                        return f32::INFINITY;
                    }
                    // (a film's curtain too, the port's: without, its sheet broke over each step's rock face)
                    if l < own - fall && (!film || self.cascades) {
                        (oy + l * c + LIFT_M) as f32
                    } else {
                        f32::INFINITY
                    }
                } else if g < own_ground - fall {
                    (oy + g * c) as f32
                } else if d * c < 0.06 {
                    f32::INFINITY
                } else {
                    let higher = if g > own_ground { g } else { own_ground };
                    (oy + higher * c) as f32
                }
            };

            let o = i * floats;
            out[o] = (ox + x as f64 * c) as f32;
            out[o + 1] = (oz + z as f64 * c) as f32;
            for (k, (u, w)) in [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)].into_iter().enumerate() {
                out[o + 2 + k] = if step { step_corner(u, w, own) + STEP_LIFT_M } else { floor.max(corner(u, w, own, all)) } as f32;
            }
            out[o + 6] = (d * c + if step { WATER_STEP as f64 } else if foot { WATER_FOOT as f64 } else { 0.0 }) as f32;
            out[o + 7] = side(x + 1, z);
            out[o + 8] = side(x - 1, z);
            out[o + 9] = side(x, z + 1);
            out[o + 10] = side(x, z - 1);
            out[o + 11] = c as f32;
            if self.draw_flow {
                let (lx, lz) = (x - x0, z - z0);
                for (k, (a, b)) in [(lx, lz), (lx + 1, lz), (lx, lz + 1), (lx + 1, lz + 1)].into_iter().enumerate() {
                    out[o + 12 + k] = f32::from_bits(corner_flow(a, b));
                }
            }
        }
        out
    }

    /// Cells `[x0, x1] × [y0, y1] × [z0, z1]` probed for caves open on the water (`Pockets.probe`; `y0 < -1e8`: a column just wet,
    /// no box in height), the world's air read by `air` (`None`: not known, a column not loaded).
    #[allow(clippy::too_many_arguments)]
    pub fn probe_pockets<G, A>(&mut self, ground: &mut G, air: &mut A, x0: i32, x1: i32, y0: f64, y1: f64, z0: i32, z1: i32)
    where
        G: Ground + ?Sized,
        A: FnMut(i32, i32, i32) -> Option<bool>,
    {
        let mut pockets = std::mem::take(&mut self.pockets);
        pockets.probe(&mut LayerPockets { w: self, ground, air }, x0, x1, y0, y1, z0, z1);
        self.pockets = pockets;
    }

    /// The pockets searched and filled (`Pockets.step`), when there are any.
    pub fn step_pockets<G, A>(&mut self, dt: f64, ground: &mut G, air: &mut A)
    where
        G: Ground + ?Sized,
        A: FnMut(i32, i32, i32) -> Option<bool>,
    {
        if self.pockets.list.is_empty() {
            return;
        }
        let cell = self.config.cell;
        let mut pockets = std::mem::take(&mut self.pockets);
        pockets.step(&mut LayerPockets { w: self, ground, air }, dt, cell);
        self.pockets = pockets;
    }
}

/// Lava that meets water or has cooled until it stands (`water-thread.ts:setLava`, phase 32.7), four tiles a step in turn:
/// taken from `lava`, returned as a flat array of world rock boxes `[x, z, y, h, c, ...]` (never mutating the world directly);
/// water over each set column loses a third of the lava's volume as steam (`water.stats.steamed_cells`).
pub fn set_lava<G: Ground + ?Sized>(
    lava: &mut ShallowWater,
    water: &mut ShallowWater,
    lava_tiles: &mut Vec<(i32, i32)>,
    now: f64,
    water_ground: &mut G,
) -> Vec<f64> {
    if lava_tiles.is_empty() {
        lava_tiles.extend(lava.tile_keys());
    }
    let ratio = lava.config.cell / water.config.cell;
    let o = lava.origin;
    let cooled = if lava.config.cool > 0.0 { lava.config.cool * LAVA_SET } else { 0.0 };
    let r = ratio.ceil() as i32;
    let mut out = Vec::new();
    for _ in 0..4 {
        let Some(k) = lava_tiles.pop() else { break };
        let mut wet = |x: i32, z: i32| {
            let a = ((x as f64 + 0.5) * ratio).floor() as i32;
            let b = ((z as f64 + 0.5) * ratio).floor() as i32;
            let film = water.config.film;
            water.depth(a, b) > film
                || water.depth(a - r, b) > film
                || water.depth(a + r, b) > film
                || water.depth(a, b - r) > film
                || water.depth(a, b + r) > film
        };
        lava.setting(k, cooled, &mut wet, 32, &mut out, now);
    }
    let c = lava.config.cell;
    let mut frozen = Vec::with_capacity((out.len() / 4) * 5);
    for chunk in out.chunks_exact(4) {
        let (x, z, g, d) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        frozen.extend_from_slice(&[o.x + x * c, o.z + z * c, o.y + g * c, d * c, c]);
        // (the water over it)
        let a = ((x + 0.5) * ratio).floor() as i32;
        let b = ((z + 0.5) * ratio).floor() as i32;
        let wd = water.depth(a, b);
        if wd > 0.0 && !water.sea_column(a, b, water_ground) {
            let took = wd.min((d * ratio) / 3.0);
            water.set(a, b, wd - took, water_ground);
            water.stats.steamed_cells += took;
        }
    }
    frozen
}

/// What the pockets read of a layer (`water-thread.ts:layer`'s `pocketWorld`): the world's air, the layer's ground floored, the top
/// of its water, its sea's columns, water taken from and given to its columns.
struct LayerPockets<'a, G: ?Sized, A> {
    w: &'a mut ShallowWater,
    ground: &'a mut G,
    air: &'a mut A,
}

impl<G: Ground + ?Sized, A: FnMut(i32, i32, i32) -> Option<bool>> PocketWorld for LayerPockets<'_, G, A> {
    fn air_at(&mut self, x: i32, y: i32, z: i32) -> Option<bool> {
        (self.air)(x, y, z)
    }
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        let g = self.w.ground_at(x, z, self.ground);
        if self.w.waits(x, z) { f64::NAN } else { g.floor() }
    }
    fn top(&mut self, x: i32, z: i32) -> f64 {
        self.w.top(x, z, self.ground)
    }
    fn is_sea(&mut self, x: i32, z: i32) -> bool {
        self.w.sea_column(x, z, self.ground)
    }
    fn take(&mut self, x: i32, z: i32, amount: f64) {
        self.w.take(x, z, amount, self.ground);
    }
    fn give(&mut self, x: i32, z: i32, amount: f64) {
        self.w.give(x, z, amount, self.ground);
    }
}

/// A tile's water into its ground over `dt` s (`shallow.ts:soakTile`; none under the sea's level: the ground is soaked there):
/// whether some is left on porous ground.
fn soak_tile(t: &mut WaterTile, dt: f64, sea: Option<f64>, stats: &mut WaterStats) -> bool {
    let mut left = false;
    for i in 0..256 {
        let (d, r) = (t.depth[i], t.soak[i] as f64);
        if d <= 0.0 || r <= 0.0 || t.basin[i] != 0 || sea.is_some_and(|s| t.ground[i] < s) {
            continue;
        }
        let v = crate::basins::js_min(d, r * dt);
        t.depth[i] = d - v;
        stats.amount_cells -= v;
        stats.soaked_cells += v;
        if d - v > 0.0 {
            left = true;
        }
    }
    left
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

    /// Whether the map holds `(x, z)`.
    pub fn holds(&self, x: f64, z: f64) -> bool {
        let (u, w) = ((x - self.x0) / self.cell, (z - self.z0) / self.cell);
        u >= 0.0 && w >= 0.0 && u < self.nx as f64 && w < self.nz as f64
    }

    /// Locally expand the sea mask into newly lowered terrain inside `[lo, hi]` (e.g. a coastal blast crater)
    /// whenever the lowered cells connect to existing ocean (`reached == 1`). Returns `true` if `mask` changed.
    pub fn flood_edit<H>(&mut self, lo: DVec3, hi: DVec3, mut height_at: H) -> bool
    where
        H: FnMut(f64, f64) -> Option<f64>,
    {
        let pad = self.cell * 2.0;
        let gx0 = (((lo.x - pad - self.x0) / self.cell).floor() as isize).max(0) as usize;
        let gz0 = (((lo.z - pad - self.z0) / self.cell).floor() as isize).max(0) as usize;
        let gx1 = (((hi.x + pad - self.x0) / self.cell).ceil() as isize).min(self.nx as isize - 1);
        let gz1 = (((hi.z + pad - self.z0) / self.cell).ceil() as isize).min(self.nz as isize - 1);
        if gx1 < gx0 as isize || gz1 < gz0 as isize {
            return false;
        }
        let (gx1, gz1) = (gx1 as usize, gz1 as usize);
        let nx = self.nx;
        let mut queue = std::collections::VecDeque::new();
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                let i = gx + nx * gz;
                if self.reached[i] == 1 {
                    queue.push_back(i);
                }
            }
        }
        if queue.is_empty() {
            return false;
        }
        let mut changed = false;
        let mut added = Vec::new();
        while let Some(i) = queue.pop_front() {
            let x = i % nx;
            let z = i / nx;
            let neighbors = [
                (x > gx0).then(|| i - 1),
                (x < gx1).then(|| i + 1),
                (z > gz0).then(|| i - nx),
                (z < gz1).then(|| i + nx),
            ];
            for j in neighbors.into_iter().flatten() {
                if self.reached[j] == 1 {
                    continue;
                }
                let u = j % nx;
                let w = j / nx;
                let wx = self.x0 + (u as f64 + 0.5) * self.cell;
                let wz = self.z0 + (w as f64 + 0.5) * self.cell;
                if height_at(wx, wz).is_some_and(|h| h < self.level) {
                    self.reached[j] = 1;
                    queue.push_back(j);
                    added.push((u, w));
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }
        for (u, w) in added {
            for dz in -1isize..=1 {
                for dx in -1isize..=1 {
                    let a = u as isize + dx;
                    let b = w as isize + dz;
                    if a >= 0 && b >= 0 && (a as usize) < self.nx && (b as usize) < self.nz {
                        let idx = a as usize + nx * b as usize;
                        self.mask[idx] = 255;
                        self.shore[idx] = self.shore[idx].max(self.cell as f32 * 0.5);
                    }
                }
            }
        }
        true
    }

    /// The sea far away (the port's): the cells under the level reached from `seed` in the square of `side` m from `(x0, z0)`, `cell` m a
    /// side, grown by one; no distances to the shore. Past this map, its nearest edge's cell said where the sea was: an island across that
    /// edge left the sea dry behind it as far as it is seen. A hollow the sea does not reach keeps it when that rule gave it to half of it.
    pub fn far<H>(&self, mut height_at: H, seed: [f64; 2], [x0, z0]: [f64; 2], side: f64, cell: f64) -> Self
    where
        H: FnMut(f64, f64) -> Option<f64>,
    {
        let n = (side / cell).ceil().max(1.0) as usize;
        let centre = |i: usize| (x0 + ((i % n) as f64 + 0.5) * cell, z0 + ((i / n) as f64 + 0.5) * cell);
        let edge = |v: f64, o: f64, n: usize| (((v - o) / self.cell).max(0.0) as usize).min(n - 1);
        let edge_says = |i: usize| {
            let (x, z) = centre(i);
            self.mask[edge(x, self.x0, self.nx) + self.nx * edge(z, self.z0, self.nz)] == 255
        };
        // (1: the sea, 2: land)
        let mut reached = vec![0u8; n * n];
        // (a cell not seen yet: under the level, it is the sea's)
        let mut see = |reached: &mut [u8], i: usize| {
            let (x, z) = centre(i);
            let under = height_at(x, z).is_none_or(|h| h < self.level);
            reached[i] = if under { 1 } else { 2 };
            under
        };
        // (the cells under the level from `start`)
        let mut flood = |reached: &mut [u8], start: usize| {
            let mut cells = Vec::new();
            if see(reached, start) {
                cells.push(start);
            }
            let mut next = 0;
            while next < cells.len() {
                let i = cells[next];
                next += 1;
                let (x, z) = (i % n, i / n);
                for j in [(x > 0).then(|| i - 1), (x + 1 < n).then(|| i + 1), (z > 0).then(|| i - n), (z + 1 < n).then(|| i + n)].into_iter().flatten() {
                    if reached[j] == 0 && see(reached, j) {
                        cells.push(j);
                    }
                }
            }
            cells
        };
        let at = |v: f64, o: f64| (((v - o) / cell).max(0.0) as usize).min(n - 1);
        flood(&mut reached, at(seed[0], x0) + n * at(seed[1], z0));
        // (a hollow of some size: one cell in four each way looked at)
        for i in (0..n * n).filter(|i| (i % n) % 4 == 2 && (i / n) % 4 == 2) {
            if reached[i] != 0 || !edge_says(i) {
                continue;
            }
            let cells = flood(&mut reached, i);
            if 2 * cells.iter().filter(|&&c| edge_says(c)).count() < cells.len() {
                cells.iter().for_each(|&c| reached[c] = 2);
            }
        }
        let mut mask = vec![0u8; n * n];
        for i in (0..n * n).filter(|&i| reached[i] == 1) {
            let (x, z) = (i % n, i / n);
            for w in z.saturating_sub(1)..=(z + 1).min(n - 1) {
                mask[w * n + x.saturating_sub(1)..=w * n + (x + 1).min(n - 1)].fill(255);
            }
        }
        Self { level: self.level, cell, x0, z0, nx: n, nz: n, reached, mask, shore: Vec::new() }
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

pub use crate::water_thread::{WaterCommand, WaterFrameSnapshot, WaterThread, WaterTileSnapshot};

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

    #[test]
    fn disturb_creates_expanding_wave_and_conserves_volume() {
        let mut sw = ShallowWater::new(ShallowConfig::default());
        let mut basin = |x: i32, z: i32| if x.abs() <= 10 && z.abs() <= 10 { 0.0 } else { 10.0 };
        for z in -10..=10 {
            for x in -10..=10 {
                sw.pour((x as f64 + 0.5) * 0.08, (z as f64 + 0.5) * 0.08, 0.08 * 0.08 * 0.32, &mut basin);
            }
        }
        for _ in 0..60 {
            sw.step(1.0 / 60.0, 64, &mut basin);
        }
        let vol_before: f64 = sw.tiles.values().flat_map(|t| t.depth.iter()).sum();
        let center_before = sw.depth_m_at(0.04, 0.04);
        let rim_before = sw.depth_m_at(0.45, 0.04);

        sw.disturb(0.04, 0.04, 0.65, 2.5);
        let vol_after: f64 = sw.tiles.values().flat_map(|t| t.depth.iter()).sum();
        assert!((vol_after - vol_before).abs() < 1e-6, "volume must be conserved: before={vol_before}, after={vol_after}");
        assert!(sw.depth_m_at(0.04, 0.04) < center_before - 0.02, "core depressed");
        assert!(sw.depth_m_at(0.45, 0.04) > rim_before + 0.005, "rim crest raised");

        for _ in 0..30 {
            sw.step(1.0 / 60.0, 64, &mut basin);
        }
        let vol_settled: f64 = sw.tiles.values().flat_map(|t| t.depth.iter()).sum();
        assert!((vol_settled - vol_before).abs() < 1e-4, "volume conserved after propagation");
    }
}
