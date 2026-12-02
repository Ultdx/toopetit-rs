//! Streamed level-0 terrain columns (`64×H×64` voxels, 0.64 m XZ) with parallel generation,
//! persistent crater carving (Phase 31.2), and `StaticTerrainView` snapshot building.

use std::sync::Arc;

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;
use tp_physics::{ObjectId, StaticColumnEntry, StaticTerrainView};
use tp_scene::{Prefab, ReliefParts, SharedSnow, TerrainChunkJob, TerrainSpec};

#[cfg(not(target_arch = "wasm32"))]
use crate::column_pool::{ColumnPool, SnowMade};
use crate::column_copy::ColumnCopy;
use tp_voxel::{BRICK_CELLS, BrickKey, ColumnDirectory, NodeContent, Palette, SparseVolume, VOXEL as VOXEL_SIZE_M};

pub const COL_SIDE: i32 = 64;
pub const COL_SIZE_M: f64 = (COL_SIDE as f64) * VOXEL_SIZE_M; // 0.64 m
/// A column grows by blocks of 64 voxels (`terrain.ts:fit`), at most this tall (its bricks' keys hold 1,024 layers).
pub const COL_BLOCK: i32 = 64;
pub const MAX_COLUMN: i32 = 16384 - COL_BLOCK;

/// What a command reaches, to fit the columns to (`TerrainStream::fit`), in world metres.
#[derive(Debug, Clone, Copy)]
pub enum FitShape {
    Box { lo: DVec3, hi: DVec3 },
    Sphere { centre: DVec3, radius: f64 },
    /// A crater's bowl (`apply_crater_to_column`): its floor `depth` under its centre, `reach` its widest radius (the rim's
    /// noise included), up to `top` over it.
    Bowl { centre: DVec3, reach: f64, depth: f64, top: f64 },
}

impl FitShape {
    fn bounds(&self) -> (DVec3, DVec3) {
        match *self {
            FitShape::Box { lo, hi } => (lo, hi),
            FitShape::Sphere { centre, radius } => (centre - DVec3::splat(radius), centre + DVec3::splat(radius)),
            FitShape::Bowl { centre, reach, depth, top } => {
                (centre - DVec3::new(reach, depth, reach), centre + DVec3::new(reach, top, reach))
            }
        }
    }

    /// The lowest and highest heights it reaches over the column `[x0, x1] × [z0, z1]`, or none.
    fn reach(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Option<(f64, f64)> {
        let near = |c: DVec3| {
            let dx = (x0 - c.x).max(c.x - x1).max(0.0);
            let dz = (z0 - c.z).max(c.z - z1).max(0.0);
            (dx * dx + dz * dz).sqrt()
        };
        match *self {
            FitShape::Box { lo, hi } => (x1 >= lo.x && x0 <= hi.x && z1 >= lo.z && z0 <= hi.z).then_some((lo.y, hi.y)),
            FitShape::Sphere { centre, radius } => {
                let d = near(centre);
                (d < radius).then(|| {
                    let h = (radius * radius - d * d).sqrt();
                    (centre.y - h, centre.y + h)
                })
            }
            FitShape::Bowl { centre, reach, depth, top } => {
                let d = near(centre);
                (d < reach).then(|| {
                    let rr = d / reach;
                    (centre.y - depth * (1.0 - rr * rr) - 0.02, centre.y + top)
                })
            }
        }
    }
}

/// A column grown in place (`TerrainStream::fit`): its key, the brick layers it gained under its old base (its own bricks moved up
/// by as many), and its revision before and after.
#[derive(Debug, Clone, Copy)]
pub struct GrownColumn {
    pub key: (i32, i32),
    pub layers_below: u32,
    pub revision_before: u64,
    pub revision_after: u64,
}

/// Recorded explosion/impact crater applied both to loaded columns and future streamed columns.
#[derive(Debug, Clone, Copy)]
pub struct CraterRecord {
    pub center: DVec3,
    pub radius_m: f64,
    pub depth_m: f64,
    pub aspect: f64,
    pub dir_rad: f64,
    pub seed: u32,
}

/// A scattered instance of a column as a world object (`TerrainStream::scattered`).
#[derive(Clone)]
pub struct Scattered {
    pub id: String,
    pub rule: usize,
    pub seed: i32,
    pub position: DVec3,
    pub rotation: DQuat,
    pub volume: Arc<SparseVolume>,
    pub decor: bool,
}

/// One streamed `64×H×64` level-0 terrain column.
#[derive(Clone)]
pub struct TerrainColumn {
    pub id: ObjectId,
    /// Column coordinates and base in the terrain's own frame (voxels counted from its origin, as the generator's).
    pub cx: i32,
    pub cz: i32,
    pub y_min_cm: i32,
    /// The terrain's origin in the world (metres).
    pub origin: DVec3,
    pub volume: Arc<SparseVolume>,
    pub edited: bool,
    pub revision: u64,
    pub last_touch_tick: u64,
    /// The bricks written since the renderer took them (`TreeLod.editColumns`: its tree draws the terrain, never the columns).
    pub written: FxHashSet<BrickKey>,
    /// The bricks actually edited (digs, blasts, imprints, manual writes — never generated snow bricks; `o.editedBricks`).
    pub edited_bricks: FxHashSet<BrickKey>,
    /// Rounded snow depth (cm) this column holds (`o.snow`, phase 32.4); `None` when stale (e.g. restored from a copy).
    pub snow: Option<i32>,
    /// `(y, m)`: under voxel height `y` from the terrain's origin it is all matter `m` as generated (`ChunkJob.under`): it grows
    /// down there by uniform bricks, without its relief.
    pub under: Option<(i32, u8)>,
    /// Itself as generated, in runs, made with it: kept by the stream when it leaves, it comes back from it.
    pub copy: Option<Arc<ColumnCopy>>,
}

impl TerrainColumn {
    /// Itself over `[base, base + height)` voxels in place (`terrain.ts:reshape`, `regrown`): the layers gained under its old
    /// base (`under`) and over its old top (`over`), generated, its own bricks (edits included) kept as they are, moved up by the
    /// layers gained under it, and so are the bricks noted for the renderer.
    fn reshape(&mut self, base: i32, height: i32, under: Option<SparseVolume>, over: Option<SparseVolume>) {
        let old_base = self.y_min_cm;
        let old_top = old_base + self.volume.dims.y;
        let d = ((old_base - base) / 16) as u32;
        let mut v = SparseVolume::new(IVec3::new(COL_SIDE, height, COL_SIDE));
        let copy = |from: &SparseVolume, dy: u32, v: &mut SparseVolume| {
            for (k, b) in &from.bricks {
                let [x, y, z] = k.coords();
                v.insert_brick(BrickKey::new(x, y + dy, z), b.clone(), from.brick_count_ref(*k));
            }
            for (k, &m) in &from.uniform {
                let [x, y, z] = k.coords();
                v.set_uniform(BrickKey::new(x, y + dy, z), m);
            }
        };
        if let Some(u) = under {
            copy(&u, 0, &mut v);
        }
        if let Some(o) = over {
            copy(&o, ((old_top - base) / 16) as u32, &mut v);
        }
        copy(&self.volume, d, &mut v);
        // (the gained layers are generated, nothing to draw again; the bricks written and not taken yet follow the column)
        v.dirty.clear();
        let shift = |k: &BrickKey| {
            let [x, y, z] = k.coords();
            BrickKey::new(x, y + d, z)
        };
        v.dirty.extend(self.volume.dirty.iter().map(shift));
        self.written = self.written.iter().map(shift).collect();
        self.edited_bricks = self.edited_bricks.iter().map(shift).collect();
        self.y_min_cm = base;
        self.volume = Arc::new(v);
        self.revision = self.revision.wrapping_add(1);
    }

    /// The bricks its volume marked written, moved to `written` (while the volume is not shared: right after a write; the
    /// static matter's view shares it from its next refresh on, and a copy of a column to empty a set would cost its bricks).
    pub fn note_written(&mut self) {
        if let Some(v) = Arc::get_mut(&mut self.volume) {
            if !v.dirty.is_empty() {
                for k in v.dirty.drain() {
                    self.written.insert(k);
                    self.edited_bricks.insert(k);
                }
            }
        }
    }

    pub fn world_origin(&self) -> DVec3 {
        self.origin
            + DVec3::new(
                (self.cx as f64) * COL_SIZE_M,
                (self.y_min_cm as f64) * VOXEL_SIZE_M,
                (self.cz as f64) * COL_SIZE_M,
            )
    }

    pub fn as_static_entry(&self) -> StaticColumnEntry {
        StaticColumnEntry {
            id: self.id,
            cx: self.cx,
            cz: self.cz,
            position: self.world_origin(),
            dims: [self.volume.dims.x, self.volume.dims.y, self.volume.dims.z],
            revision: self.revision,
            volume: Arc::clone(&self.volume),
        }
    }

    pub fn volume_mut(&mut self) -> &mut SparseVolume {
        self.edited = true;
        self.revision = self.revision.wrapping_add(1);
        Arc::make_mut(&mut self.volume)
    }
}

/// Configuration for parallel column generation from a scene's terrain spec.
#[derive(Clone)]
pub struct TerrainGenConfig {
    pub spec: TerrainSpec,
    pub seed: i32,
    pub prefabs: FxHashMap<String, Prefab>,
    /// The scene objects' footprints the scattering keeps out of (`TerrainField.exclude`).
    pub exclusions: Vec<[f64; 4]>,
    /// The objects placed with `replace` on the terrain (`TerrainField.carve`): the terrain under their hulls cleared, in every job.
    pub carves: Vec<tp_scene::scatter::Carve>,
}

/// Streamed level-0 terrain manager backing physics, picking, editing, and shallow water.
pub struct TerrainStream {
    pub gen_cfg: Option<TerrainGenConfig>,
    /// The terrain's origin in the world (metres): columns and the generator count from it.
    pub origin: DVec3,
    pub job_ro: Option<Arc<TerrainChunkJob>>,
    /// The job of the columns made in a command (`ensure_column`, `fit`), kept.
    sync_job: Option<TerrainChunkJob>,
    /// What the terrain's reliefs share, made once (`job_ro`'s) and given to every job made after.
    parts: Option<ReliefParts>,
    /// The threads that make its columns out of the step, once started ([`Self::start_pool`]); without them the columns are made
    /// in the step.
    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<ColumnPool>,
    /// The copies of the columns that left (`TerrainField.copies`), the least recently left forgotten past `copy_bytes_most`.
    copies: FxHashMap<(i32, i32), (Arc<ColumnCopy>, u64)>,
    /// The copies in the order they left, each with its number (an entry whose copy was taken or kept again since is stale).
    copy_order: std::collections::VecDeque<((i32, i32), u64)>,
    copy_seq: u64,
    copy_bytes: usize,
    /// The bytes the copies of the columns that left may hold (`COPY_BYTES`, 256 MB).
    pub copy_bytes_most: usize,
    /// The columns taken from their copies.
    pub copied_count: u64,
    pub palette: Arc<Palette>,
    pub columns: FxHashMap<(i32, i32), TerrainColumn>,
    /// Without a generator, a flat ground of columns anyway (the worlds the benches and tests build by hand,
    /// `VoxelWorld::new_empty`); a scene without a terrain has none, as the oracle's.
    pub flat_ground: bool,
    /// The columns loaded and those unloaded since the world last took them (`take_changes`): their scattered objects made or dropped.
    pub arrived: Vec<(i32, i32)>,
    pub left: Vec<(i32, i32)>,
    pub craters: Vec<CraterRecord>,
    pub dirty_columns: FxHashSet<(i32, i32)>,
    /// The written bricks of the columns unloaded before the renderer took them (a blast far from the focus: its columns
    /// streamed out within the second).
    pub render_backlog: Vec<([i32; 3], NodeContent)>,
    /// Columns said on their way besides those asked of the threads (`terrain.pending`: a test's, a tool's): the queries answer
    /// PENDING across them ([`Self::is_pending`]).
    pub pending_marks: FxHashSet<(i32, i32)>,
    pub directory: ColumnDirectory,
    pub active_radius_cols: i32,
    pub max_columns: usize,
    pub generated_count: u64,
    pub unloaded_count: u64,
    /// The static matter's view of the columns to make again whole (at first); else only those of `static_keys`.
    pub static_dirty: bool,
    /// The columns loaded, written or gone since the static matter's view last took them ([`Self::take_static_changes`]).
    static_keys: FxHashSet<(i32, i32)>,
    /// Shared live lying snow state (`ChunkJob.snow`, phase 32.4): depth (cm), floor (voxels from origin), snow material.
    pub snow: Arc<SharedSnow>,
    /// Deepest lying snow depth seen (`ChunkJob.snowWas`), so melting scans up to where snow reached.
    pub snow_was: f64,
}

impl TerrainStream {
    pub fn new(gen_cfg: Option<TerrainGenConfig>, palette: Arc<Palette>) -> Self {
        let job_ro = gen_cfg.as_ref().map(|c| {
            let mut job = TerrainChunkJob::new(c.spec.clone(), c.seed, c.prefabs.clone(), (*palette).clone());
            // (its height probe made once: without it every `height_at_world` is `None`, the water's ground and the
            // columns' bases all at the terrain's origin)
            let _ = job.warm_probe();
            Arc::new(job)
        });
        let snow = job_ro.as_ref().map_or_else(
            || Arc::new(SharedSnow::new(0.0, f64::NEG_INFINITY, palette.material_index("snow").unwrap_or(0))),
            |j| Arc::clone(&j.snow),
        );
        let origin = gen_cfg.as_ref().map_or(DVec3::ZERO, |c| DVec3::from_array(c.spec.origin));
        let parts = job_ro.as_ref().and_then(|j| j.relief_parts());
        Self {
            gen_cfg,
            origin,
            job_ro,
            sync_job: None,
            parts,
            #[cfg(not(target_arch = "wasm32"))]
            pool: None,
            copies: FxHashMap::default(),
            copy_order: std::collections::VecDeque::new(),
            copy_seq: 0,
            copy_bytes: 0,
            copy_bytes_most: 256 << 20,
            copied_count: 0,
            palette,
            columns: FxHashMap::default(),
            flat_ground: false,
            arrived: Vec::new(),
            left: Vec::new(),
            craters: Vec::new(),
            dirty_columns: FxHashSet::default(),
            render_backlog: Vec::new(),
            pending_marks: FxHashSet::default(),
            directory: ColumnDirectory::new(16),
            active_radius_cols: 10,
            max_columns: 2048,
            generated_count: 0,
            unloaded_count: 0,
            static_dirty: true,
            static_keys: FxHashSet::default(),
            snow,
            snow_was: 0.0,
        }
    }

    /// Current lying snow depth (rounded cm, `job.snow.depth`).
    #[inline]
    pub fn snow_depth(&self) -> i32 {
        (self.snow.depth() + 0.5).floor() as i32
    }

    /// Current lying snow floor (voxels from terrain origin, `job.snow.floor`).
    #[inline]
    pub fn snow_floor(&self) -> f64 {
        self.snow.floor()
    }

    /// Snow palette material index (`job.snow.matter`).
    #[inline]
    pub fn snow_matter(&self) -> u8 {
        self.snow.matter()
    }

    /// Set lying snow depth (cm), recording previous maximum in `snow_was` and updating kept jobs.
    pub fn set_snow_depth(&mut self, depth: i32) {
        let prev = self.snow.depth();
        self.snow_was = self.snow_was.max(prev);
        self.snow.set_depth(depth as f64);
        if let Some(ref mut j) = self.sync_job {
            j.snow_was = j.snow_was.max(self.snow_was);
        }
    }

    /// Set lying snow floor (voxels from terrain origin, e.g. from sea level).
    pub fn set_snow_floor(&mut self, floor: f64) {
        self.snow.set_floor(floor);
    }

    /// World XZ -> column coordinates `(cx, cz)` in the frame of a terrain whose origin is `origin`.
    #[inline]
    pub fn col_coords_at(origin: DVec3, wx: f64, wz: f64) -> (i32, i32) {
        (
            ((wx - origin.x) / COL_SIZE_M).floor() as i32,
            ((wz - origin.z) / COL_SIZE_M).floor() as i32,
        )
    }

    /// World XZ -> column coordinates `(cx, cz)` in the terrain's frame.
    #[inline]
    /// The top of the loaded column under `(wx, wz)` (`TerrainField.surfaceAt`, `surfaceMatter` on the page): the height (m) over
    /// its highest solid cell and that cell's entry; `None` when no column is loaded there or it holds nothing there.
    pub fn column_surface(&self, wx: f64, wz: f64) -> Option<(f64, u8)> {
        let (cx, cz) = self.col_coords(wx, wz);
        let col = self.columns.get(&(cx, cz))?;
        let pos = col.world_origin();
        let lx = (((wx - pos.x) * 100.0).floor() as i32).clamp(0, COL_SIDE - 1);
        let lz = (((wz - pos.z) * 100.0).floor() as i32).clamp(0, COL_SIDE - 1);
        let v = &col.volume;
        let mut y = v.dims.y - 1;
        while y >= 0 {
            // (a brick of air skipped whole)
            if !v.has_brick(BrickKey::new((lx / 16) as u32, (y / 16) as u32, (lz / 16) as u32)) {
                y = (y / 16) * 16 - 1;
                continue;
            }
            let m = v.get(lx, y, lz);
            if m != 0 {
                return Some((pos.y + (y + 1) as f64 * VOXEL_SIZE_M, m));
            }
            y -= 1;
        }
        None
    }

    /// The scattered objects of column `(cx, cz)` as world objects (`ChunkJob.generate`'s `scatter`, `TerrainField.makeScatter`): each
    /// instance with its id (`<terrain>:<rule>:<cx>:<cz>:<i>`), its pose and its variant's volume, shared until it is written.
    pub fn scattered(&mut self, cx: i32, cz: i32) -> Vec<Scattered> {
        let Some(cfg) = self.gen_cfg.as_ref() else { return Vec::new() };
        let Some(rules) = cfg.spec.scatter.clone() else { return Vec::new() };
        let terrain = cfg.spec.id.clone();
        let mut job = self
            .sync_job
            .take()
            .unwrap_or_else(|| Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was));
        let mut out = Vec::new();
        for s in job.instances(cx, cz, None) {
            let rule = &rules[s.rule_index];
            let Ok(volume) = job.variant_volume(s.rule_index, s.seed, false) else { continue };
            let name = rule.id.clone().unwrap_or_else(|| format!("s{}", s.rule_index));
            out.push(Scattered {
                id: format!("{terrain}:{name}:{cx}:{cz}:{}", s.index),
                rule: s.rule_index,
                seed: s.seed,
                position: DVec3::from_array(s.position),
                rotation: s.rotation,
                volume,
                decor: rule.decor.unwrap_or(false),
            });
        }
        self.sync_job = Some(job);
        out
    }

    /// The loaded columns' matter at voxel `(x, y, z)` of the terrain's frame (from its origin), None where no column is loaded
    /// (`TreeLod.unstamp`'s `truth`): above a column's pile air, under it the column's deep matter (`fill`).
    pub fn terrain_cell(&self, x: i32, y: i32, z: i32) -> Option<u8> {
        let (cx, cz) = (x.div_euclid(COL_SIDE), z.div_euclid(COL_SIDE));
        let col = self.columns.get(&(cx, cz))?;
        let (lx, lz, ly) = (x - cx * COL_SIDE, z - cz * COL_SIDE, y - col.y_min_cm);
        if ly >= col.volume.dims.y {
            return Some(0);
        }
        if ly < 0 {
            return Some(col.under.map(|u| u.1).filter(|&m| m != 0).unwrap_or_else(|| match col.volume.get(lx, 0, lz) {
                0 => 1,
                m => m,
            }));
        }
        Some(col.volume.get(lx, ly, lz))
    }

    pub fn col_coords(&self, wx: f64, wz: f64) -> (i32, i32) {
        (
            ((wx - self.origin.x) / COL_SIZE_M).floor() as i32,
            ((wz - self.origin.z) / COL_SIZE_M).floor() as i32,
        )
    }

    pub(crate) fn build_column_with_job(
        job: Option<&mut TerrainChunkJob>,
        origin: DVec3,
        palette: &Palette,
        cx: i32,
        cz: i32,
        craters: &[CraterRecord],
        tick: u64,
    ) -> TerrainColumn {
        // (its extent as the oracle's, `ChunkJob.extent`: whole blocks of 64 around its relief, down to its caves' floor, never
        // under the terrain's floor; its relief made once for both)
        let snow_cm = job.as_ref().map_or(0, |j| (j.snow_depth() + 0.5).floor() as i32);
        let col = match job.map(|j| (j.generate_column_whole(cx, cz), j.column_under(cx, cz).ok().flatten())) {
            Some((Ok((y_min_cm, vol)), under)) => {
                let copy = Arc::new(ColumnCopy::of(&vol, y_min_cm, under, snow_cm));
                Self::column_of(origin, cx, cz, y_min_cm, vol, under, Some(copy), Some(snow_cm), tick)
            }
            _ => Self::flat_column(palette, origin, cx, cz, tick),
        };
        Self::carved(col, craters)
    }

    /// Column `(cx, cz)` from its copy, then carved by the craters as a generated one.
    pub(crate) fn column_from_copy(
        copy: &Arc<ColumnCopy>,
        origin: DVec3,
        cx: i32,
        cz: i32,
        craters: &[CraterRecord],
        tick: u64,
    ) -> TerrainColumn {
        let col = Self::column_of(origin, cx, cz, copy.y_min_cm, copy.volume(), copy.under, Some(Arc::clone(copy)), Some(copy.snow), tick);
        Self::carved(col, craters)
    }

    #[allow(clippy::too_many_arguments)]
    fn column_of(
        origin: DVec3,
        cx: i32,
        cz: i32,
        y_min_cm: i32,
        vol: SparseVolume,
        under: Option<(i32, u8)>,
        copy: Option<Arc<ColumnCopy>>,
        snow: Option<i32>,
        tick: u64,
    ) -> TerrainColumn {
        TerrainColumn {
            id: ObjectId::default(),
            cx,
            cz,
            y_min_cm,
            origin,
            volume: Arc::new(vol),
            edited: false,
            revision: 1,
            last_touch_tick: tick,
            written: FxHashSet::default(),
            edited_bricks: FxHashSet::default(),
            snow,
            under,
            copy,
        }
    }

    /// A column as generated carved by the craters made so far.
    fn carved(mut col: TerrainColumn, craters: &[CraterRecord]) -> TerrainColumn {
        // (as generated: nothing for the renderer, its tree generates the same relief; the craters carved next are sent, the
        // one being made too, whose columns this may load: cleared after them, its bricks were never drawn)
        if let Some(v) = Arc::get_mut(&mut col.volume) {
            v.dirty.clear();
        }
        for cr in craters {
            apply_crater_to_column(&mut col, cr, None, None, None);
        }
        col.note_written();
        col
    }

    fn flat_column(palette: &Palette, origin: DVec3, cx: i32, cz: i32, tick: u64) -> TerrainColumn {
        let grass = palette.material_index("grass").unwrap_or(1);
        let mut vol = SparseVolume::new(IVec3::new(COL_SIDE, 64, COL_SIDE));
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                vol.set_uniform(BrickKey::new(bx, 0, bz), grass);
            }
        }
        TerrainColumn {
            id: ObjectId::default(),
            cx,
            cz,
            y_min_cm: -16,
            origin,
            volume: Arc::new(vol),
            edited: false,
            revision: 1,
            last_touch_tick: tick,
            written: FxHashSet::default(),
            edited_bricks: FxHashSet::default(),
            snow: Some(0),
            under: None,
            copy: None,
        }
    }

    /// A new job of the terrain, its reliefs' shared parts and shared live snow state given.
    fn new_job(
        cfg: &TerrainGenConfig,
        palette: &Palette,
        parts: &Option<ReliefParts>,
        snow: &Arc<SharedSnow>,
        snow_was: f64,
    ) -> TerrainChunkJob {
        let mut job = TerrainChunkJob::new(cfg.spec.clone(), cfg.seed, cfg.prefabs.clone(), palette.clone());
        job.set_relief_parts(parts.clone());
        job.exclusions = cfg.exclusions.clone();
        job.carves = cfg.carves.clone();
        job.snow = Arc::clone(snow);
        job.snow_was = snow_was;
        job
    }

    /// Start the threads that make its columns out of the step (`threads`, 0: half the machine's, 2 to 6); the columns then
    /// come in as they are made ([`Self::stream_around`]). Returns how many threads (0 without a terrain generator, or on
    /// wasm32).
    pub fn start_pool(&mut self, threads: usize) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(cfg) = self.gen_cfg.as_ref() else { return 0 };
            let pool = ColumnPool::start(threads, cfg, &self.palette, self.parts.clone(), self.origin);
            let n = pool.size();
            self.pool = Some(pool);
            n
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            0
        }
    }

    /// How many threads make its columns (0: made in the step).
    pub fn pool_size(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().map_or(0, |p| p.size())
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// The columns its threads made, the mean milliseconds of one, and those whose making panicked (0 without them).
    pub fn pool_made(&self) -> (u64, f64, u64) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().map_or((0, 0.0, 0), |p| {
                let (n, ms) = p.made();
                (n, ms, p.failed())
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            (0, 0.0, 0)
        }
    }

    /// Whether column (cx, cz) is on its way (`terrain.pending`): asked of the threads and not taken yet, or marked so.
    pub fn is_pending(&self, cx: i32, cz: i32) -> bool {
        if self.pending_marks.contains(&(cx, cz)) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().is_some_and(|p| p.waiting.contains(&(cx, cz)))
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    /// The id of column (cx, cz) (`<terrain>:<cx>:<cz>`, a query's `column`).
    pub fn column_id(&self, cx: i32, cz: i32) -> String {
        let terrain = self.gen_cfg.as_ref().map_or("terrain", |c| c.spec.id.as_str());
        format!("{terrain}:{cx}:{cz}")
    }

    /// How many columns are asked of its threads and not taken yet.
    pub fn columns_waiting(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().map_or(0, |p| p.waiting.len())
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// A column's copy kept as it leaves (the least recently left forgotten past the budget).
    fn keep_copy(&mut self, key: (i32, i32), copy: Arc<ColumnCopy>) {
        self.copy_seq += 1;
        self.copy_bytes += copy.bytes();
        if let Some((old, _)) = self.copies.insert(key, (copy, self.copy_seq)) {
            self.copy_bytes -= old.bytes();
        }
        self.copy_order.push_back((key, self.copy_seq));
        while self.copy_bytes > self.copy_bytes_most {
            let Some((k, n)) = self.copy_order.pop_front() else { break };
            if self.copies.get(&k).is_some_and(|c| c.1 == n) {
                let (c, _) = self.copies.remove(&k).unwrap();
                self.copy_bytes -= c.bytes();
            }
        }
        if self.copy_order.len() > 4 * self.copies.len() + 64 {
            let copies = &self.copies;
            self.copy_order.retain(|(k, n)| copies.get(k).is_some_and(|c| c.1 == *n));
        }
    }

    /// The copy of a column that left, taken if it still matches the current snow depth (the column carries it again).
    fn take_copy(&mut self, key: (i32, i32)) -> Option<Arc<ColumnCopy>> {
        let (c, _) = self.copies.remove(&key)?;
        self.copy_bytes -= c.bytes();
        (c.snow == self.snow_depth()).then_some(c)
    }

    /// The copies kept and their bytes.
    pub fn copies_kept(&self) -> (usize, usize) {
        (self.copies.len(), self.copy_bytes)
    }

    /// The columns missing within the active radius of `focus`, nearest first (those asked of the threads left out); the
    /// loaded ones there are touched.
    fn missing_around(&mut self, focus: DVec3, tick: u64) -> (i32, i32, Vec<(i32, i32, i32)>) {
        let (fcx, fcz) = self.col_coords(focus.x, focus.z);
        let r = self.active_radius_cols;
        let mut missing: Vec<(i32, i32, i32)> = Vec::new();
        // (a scene without a terrain has no columns, as the oracle's: its ground is its objects)
        if self.job_ro.is_none() && !self.flat_ground {
            return (fcx, fcz, missing);
        }
        for dz in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dz * dz;
                if d2 > r * r {
                    continue;
                }
                let key = (fcx + dx, fcz + dz);
                if let Some(col) = self.columns.get_mut(&key) {
                    col.last_touch_tick = tick;
                    continue;
                }
                if let Some(ref j) = self.job_ro {
                    if !j.in_extent(key.0, key.1) {
                        continue;
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if self.pool.as_ref().is_some_and(|p| p.waiting.contains(&key)) {
                    continue;
                }
                missing.push((d2, key.0, key.1));
            }
        }
        missing.sort_unstable_by_key(|t| t.0);
        (fcx, fcz, missing)
    }

    /// A column made away from the world (by its threads, or in parallel in the step) taken in: carved by the craters made
    /// since it was asked, unless a command loaded it meanwhile.
    fn integrate(&mut self, mut col: TerrainColumn, craters: usize, tick: u64) -> bool {
        let key = (col.cx, col.cz);
        if self.columns.contains_key(&key) {
            return false;
        }
        col.last_touch_tick = tick;
        if craters < self.craters.len() {
            for cr in &self.craters[craters..] {
                apply_crater_to_column(&mut col, cr, None, None, None);
            }
            col.note_written();
        }
        self.dirty_columns.insert(key);
        self.columns.insert(key, col);
        self.arrived.push(key);
        self.generated_count += 1;
        self.static_keys.insert(key);
        true
    }

    /// The columns its threads made since the last call, taken in. Returns how many.
    #[cfg(not(target_arch = "wasm32"))]
    fn take_arrivals(&mut self, tick: u64) -> usize {
        let mut count = 0;
        while let Some(m) = self.pool.as_mut().and_then(|p| p.take()) {
            if let Some(col) = m.column {
                count += self.integrate(col, m.craters, tick) as usize;
            }
        }
        count
    }

    /// Stream level-0 columns around `focus`: with its threads ([`Self::start_pool`]), the columns made since the last call
    /// taken in and the nearest missing ones asked (a few per thread at a time); without them, up to `budget` new columns made
    /// now, in parallel. Returns the columns taken in.
    pub fn stream_around(&mut self, focus: DVec3, tick: u64, budget: usize) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        if self.pool.is_some() {
            let count = self.take_arrivals(tick);
            let (fcx, fcz, missing) = self.missing_around(focus, tick);
            let room = self.pool.as_ref().map_or(0, |p| p.room());
            let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
            for &(_, cx, cz) in missing.iter().take(room) {
                let copy = self.take_copy((cx, cz));
                self.copied_count += copy.is_some() as u64;
                self.pool.as_mut().unwrap().ask(cx, cz, &self.craters, copy, sd, sf, sw);
            }
            if count > 0 {
                self.evict_if_over_cap(fcx, fcz);
            }
            return count;
        }
        let (fcx, fcz, mut missing) = self.missing_around(focus, tick);
        if missing.is_empty() {
            return 0;
        }
        missing.truncate(budget.max(1));
        let count = self.build_now(&missing, tick);
        self.evict_if_over_cap(fcx, fcz);
        count
    }

    /// Load the columns around `focus` now (up to `budget` of them), waiting for them: the first load of a world, a bench's.
    /// With its threads, asked of them all and waited for; without them, made in parallel here.
    pub fn preload_around(&mut self, focus: DVec3, tick: u64, budget: usize) -> usize {
        let (fcx, fcz, mut missing) = self.missing_around(focus, tick);
        missing.truncate(budget.max(1));
        #[cfg(not(target_arch = "wasm32"))]
        if self.pool.is_some() {
            let mut count = self.take_arrivals(tick);
            let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
            for &(_, cx, cz) in &missing {
                let copy = self.take_copy((cx, cz));
                self.copied_count += copy.is_some() as u64;
                self.pool.as_mut().unwrap().ask(cx, cz, &self.craters, copy, sd, sf, sw);
            }
            while let Some(m) = self.pool.as_mut().and_then(|p| p.wait()) {
                if let Some(col) = m.column {
                count += self.integrate(col, m.craters, tick) as usize;
            }
            }
            self.evict_if_over_cap(fcx, fcz);
            return count;
        }
        if missing.is_empty() {
            return 0;
        }
        let count = self.build_now(&missing, tick);
        self.evict_if_over_cap(fcx, fcz);
        count
    }

    /// Make the columns of `list` (`(d², cx, cz)`) here, in parallel (a job per thread, the reliefs' parts given; those that left
    /// from their copies).
    fn build_now(&mut self, list: &[(i32, i32, i32)], tick: u64) -> usize {
        let asks: Vec<(i32, i32, Option<Arc<ColumnCopy>>)> = list.iter().map(|&(_, cx, cz)| (cx, cz, self.take_copy((cx, cz)))).collect();
        self.copied_count += asks.iter().filter(|a| a.2.is_some()).count() as u64;
        let gen_cfg = self.gen_cfg.as_ref();
        let palette_ref = &*self.palette;
        let craters_ref = &self.craters;
        let parts = &self.parts;
        let snow_ref = &self.snow;
        let snow_was = self.snow_was;
        let origin = self.origin;
        let make = |job: &mut Option<TerrainChunkJob>, (cx, cz, copy): &(i32, i32, Option<Arc<ColumnCopy>>)| match copy {
            Some(c) => Self::column_from_copy(c, origin, *cx, *cz, craters_ref, tick),
            None => Self::build_column_with_job(job.as_mut(), origin, palette_ref, *cx, *cz, craters_ref, tick),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let built: Vec<TerrainColumn> = {
            use rayon::prelude::*;
            asks.par_iter()
                .map_init(|| gen_cfg.map(|c| Self::new_job(c, palette_ref, parts, snow_ref, snow_was)), make)
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let built: Vec<TerrainColumn> = {
            let mut job = self
                .sync_job
                .take()
                .or_else(|| gen_cfg.map(|c| Self::new_job(c, palette_ref, parts, snow_ref, snow_was)));
            let built = asks.iter().map(|a| make(&mut job, a)).collect();
            self.sync_job = job;
            built
        };
        let n = self.craters.len();
        let mut count = 0;
        for col in built {
            count += self.integrate(col, n, tick) as usize;
        }
        count
    }

    /// Ensure column `(cx, cz)` is loaded immediately (for edits, craters, imprints).
    pub fn ensure_column(&mut self, cx: i32, cz: i32, tick: u64) -> &mut TerrainColumn {
        let key = (cx, cz);
        if !self.columns.contains_key(&key) {
            // (its job kept from one call to the next: made for each, its spec and prefabs were copied and its reliefs made again)
            let mut job = self
                .sync_job
                .take()
                .or_else(|| self.gen_cfg.as_ref().map(|c| Self::new_job(c, &self.palette, &self.parts, &self.snow, self.snow_was)));
            let col = match self.take_copy(key) {
                Some(c) => {
                    self.copied_count += 1;
                    Self::column_from_copy(&c, self.origin, cx, cz, &self.craters, tick)
                }
                None => Self::build_column_with_job(job.as_mut(), self.origin, &self.palette, cx, cz, &self.craters, tick),
            };
            self.sync_job = job;
            self.dirty_columns.insert(key);
            self.columns.insert(key, col);
            self.arrived.push(key);
            self.generated_count += 1;
            self.static_keys.insert(key);
        }
        let col = self.columns.get_mut(&key).unwrap();
        col.last_touch_tick = tick;
        col
    }

    /// Unload a single column (`terrain.ts:unload`), keeping its generated copy and render backlog and recording it in `left`
    /// and `static_keys`. Returns `true` if the column was loaded.
    pub fn unload_column(&mut self, key: (i32, i32)) -> bool {
        let Some(mut col) = self.columns.remove(&key) else {
            return false;
        };
        self.left.push(key);
        column_render_edits(&mut col, &mut self.render_backlog);
        if let Some(c) = col.copy.take() {
            self.keep_copy(key, c);
        }
        self.unloaded_count += 1;
        self.static_keys.insert(key);
        true
    }

    fn evict_if_over_cap(&mut self, fcx: i32, fcz: i32) {
        if self.columns.len() <= self.max_columns {
            return;
        }
        let over = self.columns.len() - self.max_columns;
        let mut victims: Vec<(i32, (i32, i32))> = self
            .columns
            .iter()
            .filter(|(_, c)| !c.edited)
            .map(|(&k, _)| {
                let dx = k.0 - fcx;
                let dz = k.1 - fcz;
                (dx * dx + dz * dz, k)
            })
            .collect();
        victims.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, k) in victims.into_iter().take(over) {
            self.unload_column(k);
        }
    }

    /// Carve a persistent crater (Phase 31.2 irregular bowl + optional elongated aspect) into
    /// affected columns, recording it for future streamed columns.
    /// The terrain's floor (m): its origin less its blocks below (`blocks.below`), nothing under it; `None` without a terrain.
    pub fn floor_y(&self) -> Option<f64> {
        let below = self.gen_cfg.as_ref()?.spec.blocks.as_ref().and_then(|b| b.below).unwrap_or(0).max(0);
        let floor = -((below + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK);
        Some(self.origin.y + floor as f64 * VOXEL_SIZE_M)
    }

    pub fn apply_crater(&mut self, crater: CraterRecord, tick: u64) -> u64 {
        self.apply_crater_sampled(crater, tick, None, None, None)
    }

    /// [`Self::apply_crater`], the cells it removes offered to `sample` (their world centres and palette entries) as they are
    /// cleared: an explosion's particles drawn from them without listing them.
    pub fn apply_crater_sampled(
        &mut self,
        crater: CraterRecord,
        tick: u64,
        mut sample: Option<&mut CellSample>,
        mut loose: Option<&mut crate::loose::LooseThrow>,
        mut taken: Option<&mut Vec<glam::IVec3>>,
    ) -> u64 {
        self.craters.push(crater);
        let reach = crater.radius_m * crater.aspect.max(1.0) + 0.5;
        let (cx0, cz0) = self.col_coords(crater.center.x - reach, crater.center.z - reach);
        let (cx1, cz1) = self.col_coords(crater.center.x + reach, crater.center.z + reach);
        let mut removed = 0u64;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let col = self.ensure_column(cx, cz, tick);
                let n = apply_crater_to_column(col, &crater, sample.as_deref_mut(), loose.as_deref_mut(), taken.as_deref_mut());
                col.note_written();
                if n > 0 {
                    removed += n;
                    self.dirty_columns.insert((cx, cz));
                    self.static_keys.insert((cx, cz));
                }
            }
        }
        removed
    }

    /// Columns grow where a command reaches (`terrain.ts:fit`): a removal keeps at least a block of matter under its deepest
    /// cell in each column, an addition near the top gains a block of air over it; never under the terrain's floor (`blocks.below`
    /// under its origin), at most `MAX_COLUMN` tall. Each column of the shape's box by the lowest and highest point the shape
    /// reaches over it (the oracle's lesson: the corners of a blast's box grew blocks under nothing); columns not loaded are
    /// loaded first; the gained layers generated in parallel. Returns the columns grown (their transactions' bricks move with
    /// them).
    pub fn fit(&mut self, shape: FitShape, up: bool, tick: u64) -> Vec<GrownColumn> {
        let mut out = Vec::new();
        // (a column is not dug under its floor: the relief is cut at the terrain's origin, nothing under it but this)
        let Some(below) = self.gen_cfg.as_ref().map(|c| c.spec.blocks.as_ref().and_then(|b| b.below).unwrap_or(0).max(0)) else {
            return out;
        };
        let floor = -((below + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK);
        let (lo, hi) = shape.bounds();
        let (cx0, cz0) = self.col_coords(lo.x, lo.z);
        let (cx1, cz1) = self.col_coords(hi.x, hi.z);
        // 1. Each column's new extent.
        let mut plans: Vec<((i32, i32), i32, i32)> = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
                let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
                let Some((y_lo, y_hi)) = shape.reach(x0, x0 + COL_SIZE_M, z0, z0 + COL_SIZE_M) else { continue };
                let col = self.ensure_column(cx, cz, tick);
                let base = col.y_min_cm;
                let ny = col.volume.dims.y;
                let oy = col.world_origin().y;
                let ly_lo = ((y_lo - oy) / VOXEL_SIZE_M).floor() as i32;
                let ly_hi = ((y_hi - oy) / VOXEL_SIZE_M).ceil() as i32;
                let mut new_lo = base;
                let mut new_hi = base + ny;
                if ly_lo < COL_BLOCK {
                    let gained = (COL_BLOCK - ly_lo + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK;
                    new_lo = (base - gained).max(floor.min(base));
                }
                if up && ly_hi > ny - 16 {
                    new_hi = base + (ly_hi + 16 + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK;
                }
                if new_hi - new_lo > MAX_COLUMN {
                    if up {
                        new_hi = new_lo + MAX_COLUMN;
                    } else {
                        new_lo = new_hi - MAX_COLUMN;
                    }
                }
                if new_lo > base || new_hi < base + ny || (new_lo == base && new_hi == base + ny) {
                    continue;
                }
                plans.push(((cx, cz), new_lo, new_hi));
            }
        }
        if plans.is_empty() {
            return out;
        }
        // 2. The layers each gains (`regrown`): under the matter its relief never reaches (`under`), with no crater there, uniform
        // bricks of it; else generated from its kept relief and carved by the craters made so far (as a whole column is at its
        // generation). Several columns in parallel, one job per thread; a few on the kept job.
        let parts_of = |job: &mut TerrainChunkJob, &((cx, cz), new_lo, new_hi): &((i32, i32), i32, i32), old: (i32, i32, Option<(i32, u8)>)| {
            let (old_base, old_top, under) = old;
            let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
            let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
            let mut part = |y0: i32, h: i32| -> Option<SparseVolume> {
                let top_m = self.origin.y + (y0 + h) as f64 * VOXEL_SIZE_M;
                let cratered = self.craters.iter().any(|cr| {
                    let r = cr.radius_m * cr.aspect.max(1.0) * 1.27;
                    cr.center.y - cr.depth_m < top_m
                        && cr.center.x + r > x0
                        && cr.center.x - r < x0 + COL_SIZE_M
                        && cr.center.z + r > z0
                        && cr.center.z - r < z0 + COL_SIZE_M
                });
                if let (Some((uy, m)), false) = (under, cratered) {
                    if y0 + h <= uy {
                        let mut v = SparseVolume::new(IVec3::new(COL_SIDE, h, COL_SIDE));
                        for by in 0..(h / 16) as u32 {
                            for bz in 0..(COL_SIDE / 16) as u32 {
                                for bx in 0..(COL_SIDE / 16) as u32 {
                                    v.set_uniform(BrickKey::new(bx, by, bz), m);
                                }
                            }
                        }
                        return Some(v);
                    }
                }
                let vol = job.generate_column_part(cx, cz, y0, h).ok()?;
                if !cratered {
                    return Some(vol);
                }
                let mut tmp = TerrainColumn {
                    id: ObjectId::default(),
                    cx,
                    cz,
                    y_min_cm: y0,
                    origin: self.origin,
                    volume: Arc::new(vol),
                    edited: false,
                    revision: 1,
                    last_touch_tick: tick,
                    written: FxHashSet::default(),
                    edited_bricks: FxHashSet::default(),
                    snow: None,
                    under: None,
                    copy: None,
                };
                for cr in &self.craters {
                    apply_crater_to_column(&mut tmp, cr, None, None, None);
                }
                Arc::try_unwrap(tmp.volume).ok()
            };
            let below = (new_lo < old_base).then(|| part(new_lo, old_base - new_lo)).flatten();
            let over = (new_hi > old_top).then(|| part(old_top, new_hi - old_top)).flatten();
            (below, over)
        };
        let olds: Vec<(i32, i32, Option<(i32, u8)>)> = plans
            .iter()
            .map(|(k, _, _)| self.columns.get(k).map_or((0, 0, None), |c| (c.y_min_cm, c.y_min_cm + c.volume.dims.y, c.under)))
            .collect();
        let Some(cfg) = self.gen_cfg.as_ref() else { return out };
        let new_job = || Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was);
        let mut kept = self.sync_job.take();
        let parts: Vec<(Option<SparseVolume>, Option<SparseVolume>)> = if plans.len() <= 4 || cfg!(target_arch = "wasm32") {
            let job = kept.get_or_insert_with(new_job);
            plans.iter().zip(olds.iter()).map(|(plan, old)| parts_of(job, plan, *old)).collect()
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                plans.par_iter().zip(olds.par_iter()).map_init(new_job, |job, (plan, old)| parts_of(job, plan, *old)).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                Vec::new()
            }
        };
        self.sync_job = kept;
        // 3. Each column made again in place.
        for ((key, new_lo, new_hi), (under, over)) in plans.into_iter().zip(parts) {
            let Some(col) = self.columns.get_mut(&key) else { continue };
            let revision_before = col.revision;
            let old_base = col.y_min_cm;
            if (new_lo < old_base && under.is_none()) || (new_hi > old_base + col.volume.dims.y && over.is_none()) {
                continue;
            }
            col.reshape(new_lo, new_hi - new_lo, under, over);
            out.push(GrownColumn {
                key,
                layers_below: ((old_base - new_lo) / 16) as u32,
                revision_before,
                revision_after: col.revision,
            });
            self.dirty_columns.insert(key);
            self.static_keys.insert(key);
        }
        out
    }

    /// Grow already-loaded columns under `[lo, hi]` (world m) upward to hold matter up to world height `top` plus 16 cells,
    /// never loading unloaded columns and never growing downward (`terrain.ts:fitUp`). Returns the keys of grown columns.
    pub fn fit_up(&mut self, lo: DVec3, hi: DVec3, top: f64, tick: u64) -> Vec<(i32, i32)> {
        let mut grown = Vec::new();
        let Some(cfg) = self.gen_cfg.as_ref() else {
            return grown;
        };
        if cfg.spec.blocks.is_none() {
            return grown;
        }
        let (cx0, cz0) = self.col_coords(lo.x, lo.z);
        let (cx1, cz1) = self.col_coords(hi.x, hi.z);
        let mut plans: Vec<((i32, i32), i32, i32)> = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let key = (cx, cz);
                let Some(col) = self.columns.get(&key) else { continue };
                let ly = (top - col.world_origin().y) * 100.0;
                let ny = col.volume.dims.y;
                let y_base = col.y_min_cm;
                if ly <= (ny - 16) as f64 {
                    continue;
                }
                let hi2 = (y_base + MAX_COLUMN).min(y_base + ((ly + 16.0) / COL_BLOCK as f64).ceil() as i32 * COL_BLOCK);
                if hi2 <= y_base + ny {
                    continue;
                }
                plans.push((key, y_base, hi2));
            }
        }
        if plans.is_empty() {
            return grown;
        }
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was)
        });
        job.snow_was = job.snow_was.max(self.snow_was);
        for (key, y_base, hi2) in plans {
            let (cx, cz) = key;
            let old_top = match self.columns.get(&key) {
                Some(col) => col.y_min_cm + col.volume.dims.y,
                None => continue,
            };
            let h = hi2 - old_top;
            let over = job.generate_column_part(cx, cz, old_top, h).ok().map(|vol| {
                let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
                let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
                let top_m = self.origin.y + hi2 as f64 * VOXEL_SIZE_M;
                let cratered = self.craters.iter().any(|cr| {
                    let r = cr.radius_m * cr.aspect.max(1.0) * 1.27;
                    cr.center.y - cr.depth_m < top_m
                        && cr.center.x + r > x0
                        && cr.center.x - r < x0 + COL_SIZE_M
                        && cr.center.z + r > z0
                        && cr.center.z - r < z0 + COL_SIZE_M
                });
                if !cratered {
                    return vol;
                }
                let mut tmp = TerrainColumn {
                    id: ObjectId::default(),
                    cx,
                    cz,
                    y_min_cm: old_top,
                    origin: self.origin,
                    volume: Arc::new(vol),
                    edited: false,
                    revision: 1,
                    last_touch_tick: tick,
                    written: FxHashSet::default(),
                    edited_bricks: FxHashSet::default(),
                    snow: None,
                    under: None,
                    copy: None,
                };
                for cr in &self.craters {
                    apply_crater_to_column(&mut tmp, cr, None, None, None);
                }
                Arc::try_unwrap(tmp.volume).unwrap_or_else(|a| (*a).clone())
            });
            let Some(over) = over else { continue };
            if let Some(col) = self.columns.get_mut(&key) {
                col.reshape(y_base, hi2 - y_base, None, Some(over));
                self.dirty_columns.insert(key);
                self.static_keys.insert(key);
                grown.push(key);
            }
        }
        self.sync_job = Some(job);
        grown
    }

    /// Compute the surface bricks of column `(cx, cz)` at the current snow state (`ChunkJob.snowBricks`).
    pub fn snow_bricks(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
    ) -> Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)> {
        let Some(cfg) = self.gen_cfg.as_ref() else {
            return Vec::new();
        };
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was)
        });
        job.snow_was = job.snow_was.max(self.snow_was);
        let res = job.snow_bricks(cx, cz, y_base, height).unwrap_or_default();
        self.sync_job = Some(job);
        res
    }

    /// Dispatch a `snow_bricks` job to the column worker pool (`ChunkPool.snowBricks`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn ask_snow_bricks(&mut self, cx: i32, cz: i32, y_base: i32, height: i32) -> bool {
        let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
        self.pool
            .as_mut()
            .is_some_and(|p| p.ask_snow_bricks(cx, cz, y_base, height, sd, sf, sw))
    }

    /// Harvest one completed async `snow_bricks` job from the column worker pool.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn take_snow_bricks(&mut self) -> Option<SnowMade> {
        self.pool.as_mut().and_then(|p| p.take_snow())
    }

    /// Merge generated snow bricks into column `key` (`voxel-world.ts:mergeSnow`):
    /// - Non-edited bricks update cells where air/terrain and snow differ, staying unedited (never pushed to `EditStore`).
    /// - Edited bricks keep their edited matter, update only air <-> snow cells, stay edited, and notify `written`.
    /// Always marks `static_keys` so `StaticMatter` sees the updated snow (Invariant 12).
    pub fn merge_snow(
        &mut self,
        key: (i32, i32),
        bricks: &[(BrickKey, Box<[u8; BRICK_CELLS]>)],
    ) -> usize {
        let snow_matter = self.snow.matter();
        let Some(col) = self.columns.get_mut(&key) else {
            return 0;
        };
        let mut updates: Vec<(BrickKey, Box<[u8; BRICK_CELLS]>, bool)> = Vec::new();
        for (bk, cells) in bricks {
            let was = col.volume.brick_data(*bk);
            let edited = col.edited_bricks.contains(bk);
            let mut out: Option<Box<[u8; BRICK_CELLS]>> = None;
            for i in 0..BRICK_CELLS {
                let a = was[i];
                let b = cells[i];
                let take = if edited {
                    (a == 0 && b == snow_matter) || (a == snow_matter && b == 0)
                } else {
                    a == snow_matter || b == snow_matter
                };
                if a != b && take {
                    out.get_or_insert_with(|| was.clone())[i] = b;
                }
            }
            if let Some(new_cells) = out {
                updates.push((*bk, new_cells, edited));
            }
        }
        if updates.is_empty() {
            return 0;
        }
        let count = updates.len();
        let vol = Arc::make_mut(&mut col.volume);
        for (bk, new_cells, edited) in updates {
            vol.replace_brick_cells(bk, new_cells, None);
            // Keep generated snow writes out of `vol.dirty` and `col.edited_bricks`!
            // Edited bricks stay edited and forward to `col.written` so `EditStore` gets snow in their air.
            vol.dirty.remove(&bk);
            if edited {
                col.written.insert(bk);
            }
        }
        col.revision = col.revision.wrapping_add(1);
        self.dirty_columns.insert(key);
        self.static_keys.insert(key);
        count
    }

    /// Column `key` was written: its volume's new bricks noted for the renderer, the column for the rules.
    pub fn mark_written(&mut self, key: (i32, i32)) {
        self.dirty_columns.insert(key);
        self.static_keys.insert(key);
        if let Some(col) = self.columns.get_mut(&key) {
            col.note_written();
        }
    }

    /// The bricks of the columns written since the renderer last took them (`TreeLod.editColumns`): their coordinates in the
    /// terrain's frame (level-0 bricks: voxels from its origin over 16) and their content now.
    pub fn take_render_edits(&mut self) -> Vec<([i32; 3], NodeContent)> {
        let mut out = std::mem::take(&mut self.render_backlog);
        for col in self.columns.values_mut() {
            column_render_edits(col, &mut out);
        }
        out
    }

    /// The columns loaded or written since the last call, as the static matter's view holds them, and those gone
    /// ([`tp_physics::StaticMatter::update_terrain`]); `None` when none changed.
    pub fn take_static_changes(&mut self) -> Option<(Vec<StaticColumnEntry>, Vec<(i32, i32)>)> {
        if self.static_keys.is_empty() {
            return None;
        }
        let (mut changed, mut gone) = (Vec::new(), Vec::new());
        for k in self.static_keys.drain() {
            match self.columns.get(&k) {
                Some(c) => changed.push(c.as_static_entry()),
                None => gone.push(k),
            }
        }
        Some((changed, gone))
    }

    /// Build a [`StaticTerrainView`] snapshot for [`tp_physics::StaticMatter::set_terrain`] (every column: the changes after it
    /// go by [`Self::take_static_changes`]).
    pub fn build_static_view(&mut self) -> StaticTerrainView {
        self.static_keys.clear();
        let mut cols = FxHashMap::default();
        for (&k, c) in &self.columns {
            cols.insert(k, c.as_static_entry());
        }
        StaticTerrainView {
            origin: self.origin,
            columns: cols,
            job: self.job_ro.as_ref().map(Arc::clone),
            relief_normals: true,
        }
    }

    /// Query ground surface height in metres at world `(wx, wz)`.
    /// Uses the fast analytic terrain heightfield for unedited columns (immune to stamped trees),
    /// and scans voxel columns only when edited (craters, trenches, player digging).
    pub fn ground_height_m(&self, wx: f64, wz: f64) -> f64 {
        let (cx, cz) = self.col_coords(wx, wz);
        if let Some(col) = self.columns.get(&(cx, cz)) {
            if col.edited {
                let o = self.origin;
                let lx = (((wx - o.x) / VOXEL_SIZE_M).floor() as i32 - cx * COL_SIDE).clamp(0, COL_SIDE - 1);
                let lz = (((wz - o.z) / VOXEL_SIZE_M).floor() as i32 - cz * COL_SIDE).clamp(0, COL_SIDE - 1);
                let dims = col.volume.dims;
                for y in (0..dims.y).rev() {
                    if col.volume.get(lx, y, lz) != 0 {
                        return o.y + ((col.y_min_cm + y + 1) as f64) * VOXEL_SIZE_M;
                    }
                }
            }
        }
        if let Some(ref j) = self.job_ro {
            if let Some(h) = j.height_at_world(wx, wz) {
                return h;
            }
            // (no relief over the terrain's origin: its floor, the relief is cut there; a sea floor under the origin is not
            // the sea's level)
            if let Some(ref cfg) = self.gen_cfg {
                return cfg.spec.origin[1];
            }
        }
        0.0
    }
}

/// A column's bricks written since the renderer took them, appended to `out` (coordinates in the terrain's frame).
fn column_render_edits(col: &mut TerrainColumn, out: &mut Vec<([i32; 3], NodeContent)>) {
    if !col.volume.dirty.is_empty() {
        col.note_written();
    }
    if col.written.is_empty() {
        return;
    }
    let by0 = col.y_min_cm.div_euclid(16);
    let v = &col.volume;
    for key in col.written.drain() {
        let [x, y, z] = key.coords();
        let content = match v.bricks.get(&key) {
            Some(b) => NodeContent::Detailed(b.cells.clone()),
            None => match v.uniform_at(key) {
                0 => NodeContent::Empty,
                m => NodeContent::Uniform(m),
            },
        };
        out.push(([col.cx * 4 + x as i32, by0 + y as i32, col.cz * 4 + z as i32], content));
    }
}

#[inline]
fn crater_rim_noise(ang: f64, seed: u32) -> f64 {
    let s = (seed as f64) * 0.137;
    1.0 + 0.14 * (3.0 * ang + s).sin()
        + 0.08 * (5.0 * ang - 1.7 * s).cos()
        + 0.05 * (8.0 * ang + 2.3 * s).sin()
}

fn apply_crater_to_column(
    col: &mut TerrainColumn,
    cr: &CraterRecord,
    sample: Option<&mut CellSample>,
    loose: Option<&mut crate::loose::LooseThrow>,
    taken: Option<&mut Vec<glam::IVec3>>,
) -> u64 {
    let wo = col.world_origin();
    let (ox, oy, oz) = (wo.x, wo.y, wo.z);
    let max_r = cr.radius_m * cr.aspect.max(1.0) * 1.25;
    if ox + COL_SIZE_M < cr.center.x - max_r
        || ox > cr.center.x + max_r
        || oz + COL_SIZE_M < cr.center.z - max_r
        || oz > cr.center.z + max_r
    {
        return 0;
    }

    let c = cr.dir_rad.cos();
    let s = cr.dir_rad.sin();
    let inv_rx = 1.0 / (cr.radius_m * cr.aspect.max(1.0)).max(0.05);
    let inv_rz = 1.0 / cr.radius_m.max(0.05);
    let dims = col.volume.dims;
    let mut to_clear: Vec<(i32, i32, i32)> = Vec::new();

    for lz in 0..COL_SIDE {
        let wz = oz + (lz as f64 + 0.5) * VOXEL_SIZE_M;
        let dz = wz - cr.center.z;
        for lx in 0..COL_SIDE {
            let wx = ox + (lx as f64 + 0.5) * VOXEL_SIZE_M;
            let dx = wx - cr.center.x;
            let u = (dx * c + dz * s) * inv_rx;
            let v = (-dx * s + dz * c) * inv_rz;
            let ang = v.atan2(u);
            let rr = (u * u + v * v).sqrt() / crater_rim_noise(ang, cr.seed);
            if rr >= 1.0 {
                continue;
            }
            let bowl_depth = cr.depth_m * (1.0 - rr * rr);
            let floor_y = cr.center.y - bowl_depth;
            let y0 = ((floor_y - oy) / VOXEL_SIZE_M).floor() as i32;
            let y1 = ((cr.center.y + cr.radius_m - oy) / VOXEL_SIZE_M).ceil() as i32;
            let y_lo = y0.max(0);
            let y_hi = y1.min(dims.y - 1);
            if y_lo > y_hi {
                continue;
            }
            for ly in y_lo..=y_hi {
                if col.volume.get(lx, ly, lz) != 0 {
                    to_clear.push((lx, ly, lz));
                }
            }
        }
    }
    if to_clear.is_empty() {
        return 0;
    }
    if let Some(sample) = sample {
        sample.offer(to_clear.len(), |i| {
            let (lx, ly, lz) = to_clear[i];
            let p = DVec3::new(
                ox + (lx as f64 + 0.5) * VOXEL_SIZE_M,
                oy + (ly as f64 + 0.5) * VOXEL_SIZE_M,
                oz + (lz as f64 + 0.5) * VOXEL_SIZE_M,
            );
            (p, col.volume.get(lx, ly, lz))
        });
    }
    if let Some(loose) = loose {
        // (the column's removed cells, in the order carved: its loose matter thrown, `blastLoose`)
        loose.column(to_clear.len(), |i| {
            let (lx, ly, lz) = to_clear[i];
            let p = DVec3::new(
                ox + (lx as f64 + 0.5) * VOXEL_SIZE_M,
                oy + (ly as f64 + 0.5) * VOXEL_SIZE_M,
                oz + (lz as f64 + 0.5) * VOXEL_SIZE_M,
            );
            (p, col.volume.get(lx, ly, lz))
        });
    }
    // (the cells taken, in the terrain's voxels: where its islands are looked for)
    if let Some(taken) = taken {
        let (bx, by, bz) = (col.cx * COL_SIDE, col.y_min_cm, col.cz * COL_SIDE);
        taken.extend(to_clear.iter().map(|&(lx, ly, lz)| glam::IVec3::new(bx + lx, by + ly, bz + lz)));
    }
    let vol = col.volume_mut();
    for &(lx, ly, lz) in &to_clear {
        vol.set(lx, ly, lz, 0);
    }
    to_clear.len() as u64
}

/// A uniform sample of `k` items of a stream whose length is not known (reservoir sampling, Li's algorithm L): the random draws
/// skip over items, `O(k log(n / k))` of them for `n` items, never one an item. An explosion's particles are drawn from the cells
/// its crater removes (the oracle's `blastParticles` over its removed list) without listing them.
pub struct CellSample {
    k: usize,
    seen: u64,
    next: u64,
    w: f64,
    rng: tp_math::Mulberry32,
    pub items: Vec<(DVec3, u8)>,
}

impl CellSample {
    pub fn new(k: usize, seed: i32) -> Self {
        Self { k: k.max(1), seen: 0, next: 0, w: 1.0, rng: tp_math::Mulberry32::new(seed), items: Vec::new() }
    }

    fn uniform(&mut self) -> f64 {
        // (never 0: its logarithm)
        self.rng.next_f64().max(f64::MIN_POSITIVE)
    }

    fn skip(&mut self) {
        self.w *= (self.uniform().ln() / self.k as f64).exp();
        let gap = (self.uniform().ln() / (1.0 - self.w).ln()).floor();
        self.next = self.seen + if gap.is_finite() && gap >= 0.0 { gap as u64 } else { u64::MAX / 2 };
    }

    /// `n` more items of the stream, `item(i)` the i-th of them, read only for those taken.
    pub fn offer(&mut self, n: usize, mut item: impl FnMut(usize) -> (DVec3, u8)) {
        let mut i = 0usize;
        while i < n {
            if self.items.len() < self.k {
                self.items.push(item(i));
                self.seen += 1;
                i += 1;
                if self.items.len() == self.k {
                    self.skip();
                }
                continue;
            }
            // (the next item taken: `next` counts from the stream's start)
            let ahead = self.next.saturating_sub(self.seen);
            if ahead >= (n - i) as u64 {
                self.seen += (n - i) as u64;
                return;
            }
            i += ahead as usize;
            self.seen += ahead;
            let slot = (self.uniform() * self.k as f64) as usize % self.k;
            self.items[slot] = item(i);
            self.seen += 1;
            i += 1;
            self.skip();
        }
    }

    /// Items seen so far.
    pub fn seen(&self) -> u64 {
        self.seen
    }
}
