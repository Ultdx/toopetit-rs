//! Streamed level-0 terrain columns (`64×H×64` voxels, 0.64 m XZ) with parallel generation,
//! persistent crater carving (Phase 31.2), and `StaticTerrainView` snapshot building.

use std::sync::Arc;

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;
use tp_physics::{ObjectId, StaticColumnEntry, StaticTerrainView};
use tp_scene::{Prefab, TerrainChunkJob, TerrainSpec};
use tp_voxel::{BrickKey, ColumnDirectory, NodeContent, Palette, SparseVolume, VOXEL as VOXEL_SIZE_M};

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
        self.y_min_cm = base;
        self.volume = Arc::new(v);
        self.revision = self.revision.wrapping_add(1);
    }

    /// The bricks its volume marked written, moved to `written` (while the volume is not shared: right after a write; the
    /// static matter's view shares it from its next refresh on, and a copy of a column to empty a set would cost its bricks).
    pub fn note_written(&mut self) {
        if let Some(v) = Arc::get_mut(&mut self.volume) {
            if !v.dirty.is_empty() {
                self.written.extend(v.dirty.drain());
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
}

/// Streamed level-0 terrain manager backing physics, picking, editing, and shallow water.
pub struct TerrainStream {
    pub gen_cfg: Option<TerrainGenConfig>,
    /// The terrain's origin in the world (metres): columns and the generator count from it.
    pub origin: DVec3,
    pub job_ro: Option<Arc<TerrainChunkJob>>,
    pub palette: Arc<Palette>,
    pub columns: FxHashMap<(i32, i32), TerrainColumn>,
    pub craters: Vec<CraterRecord>,
    pub dirty_columns: FxHashSet<(i32, i32)>,
    /// The written bricks of the columns unloaded before the renderer took them (a blast far from the focus: its columns
    /// streamed out within the second).
    pub render_backlog: Vec<([i32; 3], NodeContent)>,
    pub directory: ColumnDirectory,
    pub active_radius_cols: i32,
    pub max_columns: usize,
    pub generated_count: u64,
    pub unloaded_count: u64,
    pub static_dirty: bool,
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
        let origin = gen_cfg.as_ref().map_or(DVec3::ZERO, |c| DVec3::from_array(c.spec.origin));
        Self {
            gen_cfg,
            origin,
            job_ro,
            palette,
            columns: FxHashMap::default(),
            craters: Vec::new(),
            dirty_columns: FxHashSet::default(),
            render_backlog: Vec::new(),
            directory: ColumnDirectory::new(16),
            active_radius_cols: 10,
            max_columns: 2048,
            generated_count: 0,
            unloaded_count: 0,
            static_dirty: true,
        }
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
    pub fn col_coords(&self, wx: f64, wz: f64) -> (i32, i32) {
        (
            ((wx - self.origin.x) / COL_SIZE_M).floor() as i32,
            ((wz - self.origin.z) / COL_SIZE_M).floor() as i32,
        )
    }

    fn build_column_with_job(
        job: Option<&mut TerrainChunkJob>,
        probe: Option<&TerrainChunkJob>,
        origin: DVec3,
        palette: &Palette,
        cx: i32,
        cz: i32,
        craters: &[CraterRecord],
        tick: u64,
    ) -> TerrainColumn {
        let mut col = if let Some(j) = job {
            // (the column's middle and the relief there, in the terrain's frame: the generator counts from its origin)
            let mid_x = origin.x + (cx as f64 + 0.5) * COL_SIZE_M;
            let mid_z = origin.z + (cz as f64 + 0.5) * COL_SIZE_M;
            // (read in the warmed shared probe: a worker's own job has none, every column was based at the origin and cut
            // under the relief)
            let h_m = probe.and_then(|p| p.height_at_world(mid_x, mid_z)).unwrap_or(origin.y);
            let h_cm = ((h_m - origin.y) / VOXEL_SIZE_M).round() as i32;
            // (1.28 m under the relief: capped at 64 cm under the terrain's origin, a relief standing higher than ~4 m over
            // it was out of its column, `mountains`' columns 12 to 17 m under their ground: nothing to dig, blast or stand on)
            let y_min_cm = (h_cm - 128) & !15;
            let height_cm = (((h_cm + 96) - y_min_cm + 15) & !15).clamp(128, 512);
            match j.generate_column(cx, cz, y_min_cm, height_cm) {
                Ok(vol) => TerrainColumn {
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
                },
                Err(_) => Self::flat_column(palette, origin, cx, cz, tick),
            }
        } else {
            Self::flat_column(palette, origin, cx, cz, tick)
        };
        // (as generated: nothing for the renderer, its tree generates the same relief; the craters carved next are sent, the
        // one being made too, whose columns this may load: cleared after them, its bricks were never drawn)
        if let Some(v) = Arc::get_mut(&mut col.volume) {
            v.dirty.clear();
        }
        for cr in craters {
            apply_crater_to_column(&mut col, cr);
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
        }
    }

    /// Stream level-0 columns around `focus`, generating up to `budget` new columns in parallel.
    pub fn stream_around(&mut self, focus: DVec3, tick: u64, budget: usize) -> usize {
        let (fcx, fcz) = self.col_coords(focus.x, focus.z);
        let r = self.active_radius_cols;
        let mut missing: Vec<(i32, i32, i32)> = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dz * dz;
                if d2 > r * r {
                    continue;
                }
                let key = (fcx + dx, fcz + dz);
                if let Some(col) = self.columns.get_mut(&key) {
                    col.last_touch_tick = tick;
                } else {
                    if let Some(ref j) = self.job_ro {
                        if !j.in_extent(key.0, key.1) {
                            continue;
                        }
                    }
                    missing.push((d2, key.0, key.1));
                }
            }
        }
        if missing.is_empty() {
            return 0;
        }
        missing.sort_unstable_by_key(|t| t.0);
        missing.truncate(budget.max(1));

        let gen_cfg = self.gen_cfg.as_ref();
        let palette_ref = &*self.palette;
        let craters_ref = &self.craters;

        let origin = self.origin;
        let probe = self.job_ro.as_deref();
        #[cfg(not(target_arch = "wasm32"))]
        let built: Vec<TerrainColumn> = {
            use rayon::prelude::*;
            missing
                .par_iter()
                .map_init(
                    || {
                        gen_cfg.map(|c| {
                            TerrainChunkJob::new(
                                c.spec.clone(),
                                c.seed,
                                c.prefabs.clone(),
                                palette_ref.clone(),
                            )
                        })
                    },
                    |job, &(_, cx, cz)| {
                        Self::build_column_with_job(
                            job.as_mut(),
                            probe,
                            origin,
                            palette_ref,
                            cx,
                            cz,
                            craters_ref,
                            tick,
                        )
                    },
                )
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let built: Vec<TerrainColumn> = {
            let mut job = gen_cfg.map(|c| {
                TerrainChunkJob::new(
                    c.spec.clone(),
                    c.seed,
                    c.prefabs.clone(),
                    palette_ref.clone(),
                )
            });
            missing
                .iter()
                .map(|&(_, cx, cz)| {
                    Self::build_column_with_job(
                        job.as_mut(),
                        probe,
                        origin,
                        palette_ref,
                        cx,
                        cz,
                        craters_ref,
                        tick,
                    )
                })
                .collect()
        };

        let count = built.len();
        for col in built {
            let key = (col.cx, col.cz);
            self.dirty_columns.insert(key);
            self.columns.insert(key, col);
            self.generated_count += 1;
        }
        self.evict_if_over_cap(fcx, fcz);
        self.static_dirty = true;
        count
    }

    /// Ensure column `(cx, cz)` is loaded immediately (for edits, craters, imprints).
    pub fn ensure_column(&mut self, cx: i32, cz: i32, tick: u64) -> &mut TerrainColumn {
        let key = (cx, cz);
        if !self.columns.contains_key(&key) {
            let mut job = self.gen_cfg.as_ref().map(|c| {
                TerrainChunkJob::new(
                    c.spec.clone(),
                    c.seed,
                    c.prefabs.clone(),
                    (*self.palette).clone(),
                )
            });
            let col = Self::build_column_with_job(
                job.as_mut(),
                self.job_ro.as_deref(),
                self.origin,
                &self.palette,
                cx,
                cz,
                &self.craters,
                tick,
            );
            self.dirty_columns.insert(key);
            self.columns.insert(key, col);
            self.generated_count += 1;
            self.static_dirty = true;
        }
        let col = self.columns.get_mut(&key).unwrap();
        col.last_touch_tick = tick;
        col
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
            if let Some(mut col) = self.columns.remove(&k) {
                column_render_edits(&mut col, &mut self.render_backlog);
            }
            self.unloaded_count += 1;
            self.static_dirty = true;
        }
    }

    /// Carve a persistent crater (Phase 31.2 irregular bowl + optional elongated aspect) into
    /// affected columns, recording it for future streamed columns.
    pub fn apply_crater(&mut self, crater: CraterRecord, tick: u64) -> u64 {
        self.craters.push(crater);
        let reach = crater.radius_m * crater.aspect.max(1.0) + 0.5;
        let (cx0, cz0) = self.col_coords(crater.center.x - reach, crater.center.z - reach);
        let (cx1, cz1) = self.col_coords(crater.center.x + reach, crater.center.z + reach);
        let mut removed = 0u64;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let col = self.ensure_column(cx, cz, tick);
                let n = apply_crater_to_column(col, &crater);
                col.note_written();
                if n > 0 {
                    removed += n;
                    self.dirty_columns.insert((cx, cz));
                    self.static_dirty = true;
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
        // 2. The layers each gains, generated and carved by the craters made so far (as a whole column is at its generation).
        let parts_of = |job: &mut TerrainChunkJob, &((cx, cz), new_lo, new_hi): &((i32, i32), i32, i32), old: (i32, i32)| {
            let (old_base, old_top) = old;
            let mut part = |y0: i32, h: i32| -> Option<SparseVolume> {
                let vol = job.generate_column(cx, cz, y0, h).ok()?;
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
                };
                for cr in &self.craters {
                    apply_crater_to_column(&mut tmp, cr);
                }
                Arc::try_unwrap(tmp.volume).ok()
            };
            let under = (new_lo < old_base).then(|| part(new_lo, old_base - new_lo)).flatten();
            let over = (new_hi > old_top).then(|| part(old_top, new_hi - old_top)).flatten();
            (under, over)
        };
        let olds: Vec<(i32, i32)> = plans
            .iter()
            .map(|(k, _, _)| self.columns.get(k).map_or((0, 0), |c| (c.y_min_cm, c.y_min_cm + c.volume.dims.y)))
            .collect();
        let Some(cfg) = self.gen_cfg.as_ref() else { return out };
        let new_job = || TerrainChunkJob::new(cfg.spec.clone(), cfg.seed, cfg.prefabs.clone(), (*self.palette).clone());
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<(Option<SparseVolume>, Option<SparseVolume>)> = {
            use rayon::prelude::*;
            plans.par_iter().zip(olds.par_iter()).map_init(new_job, |job, (plan, old)| parts_of(job, plan, *old)).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<(Option<SparseVolume>, Option<SparseVolume>)> = {
            let mut job = new_job();
            plans.iter().zip(olds.iter()).map(|(plan, old)| parts_of(&mut job, plan, *old)).collect()
        };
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
            self.static_dirty = true;
        }
        out
    }

    /// Column `key` was written: its volume's new bricks noted for the renderer, the column for the rules.
    pub fn mark_written(&mut self, key: (i32, i32)) {
        self.dirty_columns.insert(key);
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

    /// Build a [`StaticTerrainView`] snapshot for [`tp_physics::StaticMatter::set_terrain`].
    pub fn build_static_view(&self) -> StaticTerrainView {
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

fn apply_crater_to_column(col: &mut TerrainColumn, cr: &CraterRecord) -> u64 {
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
    let vol = col.volume_mut();
    for &(lx, ly, lz) in &to_clear {
        vol.set(lx, ly, lz, 0);
    }
    to_clear.len() as u64
}
