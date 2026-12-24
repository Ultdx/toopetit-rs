//! Streamed level-0 terrain columns (`64×H×64` voxels, 0.64 m XZ) with parallel generation,
//! shallow vehicle/walker columns (`SHALLOW_FAR` / `SHALLOW_NEAR` / `deepen`), simulated-clock
//! timed unloading (`4 s` / `8 cols` / `2 s` pin / `10 s` neighbour pin / `12 s` circuit copy),
//! solver dormancy (`farSince`), worker-thread brick crater carving (`CARVE_BATCH`, `carveBricks`),
//! and `StaticTerrainView` snapshot building.

use std::collections::VecDeque;
use std::sync::Arc;

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::{IVec3, hypot2, segment_within};
use tp_physics::{ObjectId, StaticColumnEntry, StaticTerrainView};
use tp_scene::{
    Crater, CraterShape, Craters, OUTSIDE, Prefab, ReliefParts, ScatterInstance, SharedSnow, TerrainChunkJob,
    TerrainSpec, make_crater, reach_of,
};
use tp_voxel::{
    BRICK_CELLS, BrickKey, ColumnDirectory, NodeContent, Palette, SparseVolume,
    VOXEL as VOXEL_SIZE_M,
};
use web_time::Instant;

use crate::column_copy::ColumnCopy;
#[cfg(not(target_arch = "wasm32"))]
use crate::column_pool::{ColumnPool, Made, SnowMade};
use crate::crater_carve::{ActiveBlast, CraterJob, carve_column_oracle, column_mass};

pub const COL_SIDE: i32 = 64;
pub const COL_SIZE_M: f64 = (COL_SIDE as f64) * VOXEL_SIZE_M; // 0.64 m
/// A column grows by blocks of 64 voxels (`terrain.ts:fit`), at most this tall (its bricks' keys hold 1,024 layers).
pub const COL_BLOCK: i32 = 64;
pub const MAX_COLUMN: i32 = 16384 - COL_BLOCK;
/// The cells of a cut over several columns from which it is shared between threads: about a millisecond's work.
const SHARED_CELLS: f64 = 200_000.0;

/// Distance (m) beyond which a column wanted only by vehicles/walkers (`rides`) is generated shallow (without cave depth).
pub const SHALLOW_FAR: f64 = 32.0;
/// Distance (m) within which a shallow column is deepened to its full cave depth.
pub const SHALLOW_NEAR: f64 = 24.0;
/// Per-stream time budget (ms) spent deepening shallow columns and applying worker deepen replies.
pub const DEEPEN_MS: f64 = 2.0;
/// The columns edited, dug or built in, that a step takes from the threads at most, beside those pinned. Each costs the step what another does
/// ([`TerrainColumn::put_edits`]), but where edits came since it was asked for. The others need no bound of their own: they are asked for a few a
/// thread (`WAITING_PER_THREAD`), and a fast vehicle needs them all.
pub const EDITED_A_STEP: usize = 8;
/// The jobs a step keeps to make the layers of several columns side by side (`TerrainStream::grow`), a column always by the same.
#[cfg(not(target_arch = "wasm32"))]
const GROW_JOBS: usize = 4;
/// Maximum shallow columns deepened in flight on worker threads at once (`DEEPEN_ASKED`).
pub const DEEPEN_ASKED: usize = 4;

/// Even-aligned square of level-0 columns around a focus point (`TerrainField.square`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColSquare {
    pub x0: i32,
    pub z0: i32,
    pub n: i32,
}

impl ColSquare {
    #[inline]
    pub fn contains(&self, cx: i32, cz: i32, margin: i32) -> bool {
        cx >= self.x0 - margin
            && cx < self.x0 + self.n + margin
            && cz >= self.z0 - margin
            && cz < self.z0 + self.n + margin
    }
}

/// What a command reaches, to fit the columns to (`TerrainStream::fit`), in world metres.
#[derive(Debug, Clone, Copy)]
pub enum FitShape {
    Box { lo: DVec3, hi: DVec3 },
    Sphere { centre: DVec3, radius: f64 },
    /// A blade: `half` each side of the plane through its centre across `normal` (a unit, or zero), `radius` around it.
    Disc { centre: DVec3, normal: DVec3, radius: f64, half: f64 },
    /// A crater's bowl (`apply_crater_to_column`): its floor `depth` under its centre, `reach` its widest radius (the rim's
    /// noise included), up to `top` over it.
    Bowl { centre: DVec3, reach: f64, depth: f64, top: f64 },
}

impl FitShape {
    fn bounds(&self) -> (DVec3, DVec3) {
        match *self {
            FitShape::Box { lo, hi } => (lo, hi),
            FitShape::Sphere { centre, radius } => {
                (centre - DVec3::splat(radius), centre + DVec3::splat(radius))
            }
            FitShape::Disc { centre, radius, half, .. } => {
                let r = DVec3::splat(radius.hypot(half));
                (centre - r, centre + r)
            }
            FitShape::Bowl { centre, reach, depth, top } => (
                centre - DVec3::new(reach, depth, reach),
                centre + DVec3::new(reach, top, reach),
            ),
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
            FitShape::Box { lo, hi } => {
                (x1 >= lo.x && x0 <= hi.x && z1 >= lo.z && z0 <= hi.z).then_some((lo.y, hi.y))
            }
            FitShape::Sphere { centre, radius } => {
                let d = near(centre);
                (d < radius).then(|| {
                    let h = (radius * radius - d * d).sqrt();
                    (centre.y - h, centre.y + h)
                })
            }
            FitShape::Disc { centre, normal: n, radius, half } => {
                let (d, r) = (near(centre), radius.hypot(half));
                if d >= r {
                    return None;
                }
                let h = (r * r - d * d).sqrt();
                // (the heights at which the slab of its two faces is met somewhere over the column: `n · p` between `-half` and `half`)
                let side = |a: f64, b: f64, c: f64, k: f64| ((a - c) * k, (b - c) * k);
                let ((ax, bx), (az, bz)) = (side(x0, x1, centre.x, n.x), side(z0, z1, centre.z, n.z));
                let (least, most) = (ax.min(bx) + az.min(bz) - half, ax.max(bx) + az.max(bz) + half);
                let (lo, hi) = if n.y.abs() * r < 1e-6 {
                    if least > 1e-6 || most < -1e-6 {
                        return None;
                    }
                    (-h, h)
                } else {
                    let (a, b) = (-most / n.y, -least / n.y);
                    (a.min(b).max(-h), a.max(b).min(h))
                };
                (lo <= hi).then_some((centre.y + lo, centre.y + hi))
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

/// What a column was made with: the craters it was carved by, the edits put in it (their revision, [`StoredColumn::revision`]), whether its
/// craters' bricks were marked to be drawn. What came since is the world's to put in.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MadeWith {
    pub craters: usize,
    pub oracle_craters: usize,
    pub edits: Option<u64>,
    pub craters_drawn: bool,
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
    /// The bricks actually edited (digs, blasts, imprints, manual writes — never generated snow or unedited crater bricks; `o.editedBricks`).
    pub edited_bricks: FxHashSet<BrickKey>,
    /// The bricks written since the network last took them (`take_net_edits`): the renderer's `written` is drained by its own.
    pub net_written: FxHashSet<BrickKey>,
    /// Rounded snow depth (cm) this column holds (`o.snow`, phase 32.4); `None` when stale.
    pub snow: Option<i32>,
    /// `(y, m)`: under voxel height `y` from the terrain's origin it is all matter `m` as generated (`ChunkJob.under`): it grows
    /// down there by uniform bricks, without its relief.
    pub under: Option<(i32, u8)>,
    /// Itself as generated, in runs, made with it: kept by the stream when it leaves, it comes back from it.
    pub copy: Option<Arc<ColumnCopy>>,
    /// True if generated shallow (without cave depth) for a far vehicle/walker (`o.shallow`).
    pub shallow: bool,
    /// True when outside the active physics solver region (`o.dormant`).
    pub dormant: bool,
    /// Simulation tick when this column first passed `physics_radius + margin` (`o.farSince`).
    pub far_since: Option<u64>,
    /// Simulation tick when this column last entered the active solver (`o.wokenAt`, 600-tick grace).
    pub woken_at: Option<u64>,
    /// Simulated time (ms) when this column was last pinned (`e.pinnedAt`).
    pub pinned_at: Option<f64>,
    /// Simulated time (ms) when this column first left `square + 2` (`e.leftAt`).
    pub left_at: Option<f64>,
    /// Whether this column was restored from a copy within `circuit_ms` (`e.copy.back` -> kept `keep_circuit_ms`).
    pub copy_back: bool,
    /// Number of blasts currently carving this column (`o.carving`).
    pub carving: u32,
    /// Approximate column mass in kg (`o.mass`).
    pub mass: f64,
    /// Its volume's revision when its written bricks were last noted while the volume was shared ([`Self::note_written`]).
    noted: u64,
    /// The revision it had once its kept edits were put back, and their mark ([`Self::edits_mark`]).
    came_back: Option<(u64, u64)>,
}

/// An edited brick of a column that left: its place (x and z in the column, its layer counted from the terrain's origin) and its runs.
#[derive(Clone)]
pub struct StoredBrick {
    pub at: [i32; 3],
    pub runs: Vec<u8>,
}

/// What a column that left keeps of its edits (`TerrainField.stored`).
#[derive(Clone)]
pub struct StoredColumn {
    /// The column's as it left, one more for each write since (a mirror's): never the same for other edits.
    pub revision: u64,
    /// What its edits go by ([`TerrainColumn::edits_mark`]).
    pub mark: u64,
    pub bricks: Vec<StoredBrick>,
    /// Its base (voxels from the terrain's origin) when a crater reaches under the one it is generated with: it comes back as deep.
    pub base: Option<i32>,
}

/// What a column gains under its base and over its top.
type Gained = (Option<SparseVolume>, Option<SparseVolume>);

/// Whether one of `craters` (the legacy ones) reaches column `(cx, cz)` of the terrain at `origin` under its voxel height `top`.
fn legacy_touch(craters: &[CraterRecord], origin: DVec3, (cx, cz): (i32, i32), top: i32) -> bool {
    let (x0, z0) = (origin.x + cx as f64 * COL_SIZE_M, origin.z + cz as f64 * COL_SIZE_M);
    let top_m = origin.y + top as f64 * VOXEL_SIZE_M;
    craters.iter().any(|cr| {
        let r = cr.radius_m * cr.aspect.max(1.0) * 1.27;
        cr.center.y - cr.depth_m < top_m
            && cr.center.x + r > x0
            && cr.center.x - r < x0 + COL_SIZE_M
            && cr.center.z + r > z0
            && cr.center.z - r < z0 + COL_SIZE_M
    })
}

/// The layers `[y0, y0 + h)` of column `(cx, cz)` where they are all of the one matter known under it (`under`: [`TerrainColumn::under`]), no
/// crater in them: filled, without a job. `None`: they are to be generated.
fn layers_of_one(
    craters: &Craters,
    legacy_craters: &[CraterRecord],
    origin: DVec3,
    (cx, cz): (i32, i32),
    (y0, h): (i32, i32),
    under: Option<(i32, u8)>,
) -> Option<SparseVolume> {
    let (_, m) = under.filter(|(uy, _)| y0 + h <= *uy)?;
    let (x, z) = ((cx * COL_SIDE) as f64, (cz * COL_SIDE) as f64);
    let (lo, hi) = ([x, y0 as f64, z], [x + COL_SIDE as f64, (y0 + h) as f64, z + COL_SIDE as f64]);
    if craters.touch(lo, hi, None, 0) != OUTSIDE || legacy_touch(legacy_craters, origin, (cx, cz), y0 + h) {
        return None;
    }
    let mut v = SparseVolume::new(IVec3::new(COL_SIDE, h, COL_SIDE));
    for by in 0..(h / 16) as u32 {
        for i in 0..16 {
            v.set_uniform(BrickKey::new(i % 4, by, i / 4), m);
        }
    }
    Some(v)
}

/// The layers a column of the terrain at `origin` gains grown to `[new_lo, new_hi)` from `[old.0, old.1)` (`old.2`: [`TerrainColumn::under`]), under
/// its base and over its top, generated by `job` with its craters, `legacy_craters` carved in them.
fn gained_layers(
    job: &mut TerrainChunkJob,
    legacy_craters: &[CraterRecord],
    origin: DVec3,
    ((cx, cz), new_lo, new_hi): ((i32, i32), i32, i32),
    old: (i32, i32, Option<(i32, u8)>),
) -> Gained {
    let (old_base, old_top, under) = old;
    let mut part = |y0: i32, h: i32, is_lower: bool| -> Option<SparseVolume> {
        if let Some(v) = layers_of_one(&job.craters, legacy_craters, origin, (cx, cz), (y0, h), under) {
            return Some(v);
        }
        let vol = if is_lower {
            let total_h = new_hi - new_lo;
            let layers = ((old_base - new_lo) / 16).min((total_h + 15) / 16);
            job.generate_column_layers(cx, cz, new_lo, total_h, Some([0, layers])).ok()?
        } else {
            job.generate_column_part(cx, cz, y0, h).ok()?
        };
        if !legacy_touch(legacy_craters, origin, (cx, cz), y0 + h) {
            return Some(vol);
        }
        let mut tmp = TerrainColumn {
            id: ObjectId::default(),
            cx,
            cz,
            y_min_cm: y0,
            origin,
            volume: Arc::new(vol),
            edited: false,
            revision: 1,
            last_touch_tick: 0,
            written: FxHashSet::default(),
            edited_bricks: FxHashSet::default(),
            net_written: FxHashSet::default(),
            snow: None,
            under: None,
            copy: None,
            shallow: false,
            dormant: false,
            far_since: None,
            woken_at: None,
            pinned_at: None,
            left_at: None,
            copy_back: false,
            carving: 0,
            mass: 0.0,
            noted: 0,
            came_back: None,
        };
        for cr in legacy_craters {
            apply_crater_to_column(&mut tmp, cr, None, None, None);
        }
        Arc::try_unwrap(tmp.volume).ok()
    };
    let below = (new_lo < old_base).then(|| part(new_lo, old_base - new_lo, true)).flatten();
    let over = (new_hi > old_top).then(|| part(old_top, new_hi - old_top, false)).flatten();
    (below, over)
}

impl TerrainColumn {
    /// Itself over `[base, base + height)` voxels in place (`terrain.ts:reshape`, `regrown`): the layers gained under its old
    /// base (`under`) and over its old top (`over`), generated, its own bricks (edits included) kept as they are, moved up by the
    /// layers gained under it, and so are the bricks noted for the renderer.
    fn reshape(
        &mut self,
        base: i32,
        height: i32,
        under: Option<SparseVolume>,
        over: Option<SparseVolume>,
        palette: &Palette,
    ) {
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
        let mut gained_mass = 0.0f64;
        if let Some(u) = under {
            gained_mass += column_mass(&u, palette);
            copy(&u, 0, &mut v);
        }
        if let Some(o) = over {
            gained_mass += column_mass(&o, palette);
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
        self.net_written = self.net_written.iter().map(shift).collect();
        self.y_min_cm = base;
        self.volume = Arc::new(v);
        self.mass += gained_mass;
        self.revision = self.revision.wrapping_add(1);
    }

    /// The bricks its volume marked written, noted in `written` for the renderer and as edited. While the volume is shared (the static
    /// matter's view shares it from its next refresh on) they are read there and stay marked: a copy of a column to empty a set would
    /// cost its bricks. A brick never noted stays drawn as it was.
    pub fn note_written(&mut self) {
        if self.volume.dirty.is_empty() || self.noted == self.volume.revision {
            return;
        }
        match Arc::get_mut(&mut self.volume) {
            Some(v) => {
                for k in v.dirty.drain() {
                    self.written.insert(k);
                    self.edited_bricks.insert(k);
                    self.net_written.insert(k);
                }
            }
            None => {
                self.written.extend(self.volume.dirty.iter().copied());
                self.edited_bricks.extend(self.volume.dirty.iter().copied());
                self.net_written.extend(self.volume.dirty.iter().copied());
                self.noted = self.volume.revision;
            }
        }
    }

    /// What its edits go by: a number that never comes twice for other edits of the same column, the same once it left and came back with them
    /// (a save writes them again only when it changed).
    pub fn edits_mark(&self) -> u64 {
        self.came_back.filter(|c| c.0 == self.revision).map_or(self.revision, |c| c.1)
    }

    /// Its edited bricks in runs (`TerrainField.edits`), `None` when it is as generated. `craters`: those it was carved by.
    fn edits(&self, craters: &Craters) -> Option<StoredColumn> {
        // (its crater's bricks are made with it, and are no edits: generated at its usual depth, the physics would stand on its base, in the
        // middle of a pit drawn whole; not the oracle's, whose columns come back so)
        let (x, z) = ((self.cx * COL_SIDE) as f64, (self.cz * COL_SIDE) as f64);
        let base = self.copy.as_ref().filter(|c| self.y_min_cm < c.y_min_cm).map(|c| f64::from(c.y_min_cm + COL_BLOCK));
        let base = base
            .filter(|&top| {
                craters.touch([x, f64::from(self.y_min_cm), z], [x + COL_SIDE as f64, top, z + COL_SIDE as f64], None, 0) != OUTSIDE
            })
            .map(|_| self.y_min_cm);
        if self.edited_bricks.is_empty() && base.is_none() {
            return None;
        }
        let by0 = self.y_min_cm.div_euclid(16);
        let bricks = self
            .edited_bricks
            .iter()
            .map(|&k| {
                let [x, y, z] = k.coords();
                let runs = tp_voxel::encode_brick_vec(&self.volume.brick_data(k));
                StoredBrick { at: [x as i32, by0 + y as i32, z as i32], runs }
            })
            .collect();
        Some(StoredColumn { revision: self.revision, mark: self.edits_mark(), bricks, base })
    }

    /// The layers `[base, top)` it takes to hold `bricks`, as deep as `base` at least; `None`: it holds them.
    fn span_for(&self, bricks: &[StoredBrick], deep: Option<i32>) -> Option<(i32, i32)> {
        let (base, top) = (self.y_min_cm, self.y_min_cm + self.volume.dims.y);
        let layers = |f: fn(i32, i32) -> i32| bricks.iter().map(|b| b.at[1].div_euclid(COL_BLOCK / 16)).reduce(f);
        let mut lo = layers(i32::min).map_or(base, |b| base.min(b * COL_BLOCK)).min(deep.unwrap_or(base));
        let mut hi = layers(i32::max).map_or(top, |b| top.max((b + 1) * COL_BLOCK));
        if hi - lo > MAX_COLUMN {
            if lo < base {
                lo = hi - MAX_COLUMN;
            } else {
                hi = lo + MAX_COLUMN;
            }
        }
        (lo < base || hi > top).then(|| (lo.min(base), hi.max(top)))
    }

    /// `bricks` written in it, as its edits, those it has no layer for left; `draw`: the renderer told.
    fn write_bricks(&mut self, bricks: &[StoredBrick], palette: &Palette, draw: bool) {
        let density = crate::crater_carve::palette_densities(palette);
        let (by0, ny) = (self.y_min_cm.div_euclid(16), (self.volume.dims.y + 15) / 16);
        let mut mass = 0.0;
        let v = Arc::make_mut(&mut self.volume);
        for b in bricks {
            let y = b.at[1] - by0;
            if y < 0 || y >= ny {
                continue;
            }
            let k = BrickKey::new(b.at[0] as u32, y as u32, b.at[2] as u32);
            let was = v.brick_data(k);
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            tp_voxel::decode_brick_rle(&b.runs, &mut cells);
            for i in 0..BRICK_CELLS {
                if was[i] != cells[i] {
                    mass += density[cells[i] as usize] - density[was[i] as usize];
                }
            }
            v.replace_brick_cells(k, cells, None);
            v.dirty.remove(&k);
            self.edited_bricks.insert(k);
            if draw {
                self.written.insert(k);
            }
        }
        self.mass += mass * 1e-6;
        self.edited = true;
    }

    /// The edits it left with put in it as it is made, by who makes it, a thread or the step (`TerrainField.makeColumn`, `adopt`): it grows
    /// first where they go beyond what was generated (dug deeper), its layers made by `job`. Nothing to draw again: the renderer has them.
    pub(crate) fn put_edits(&mut self, edits: &StoredColumn, job: Option<&mut TerrainChunkJob>, craters: &[CraterRecord], palette: &Palette) {
        if let Some(job) = job.filter(|j| j.spec.blocks.is_some()) {
            if let Some((lo, hi)) = self.span_for(&edits.bricks, edits.base) {
                let (base, top) = (self.y_min_cm, self.y_min_cm + self.volume.dims.y);
                let (under, over) = gained_layers(job, craters, self.origin, ((self.cx, self.cz), lo, hi), (base, top, self.under));
                if (lo >= base || under.is_some()) && (hi <= top || over.is_some()) {
                    self.reshape(lo, hi - lo, under, over, palette);
                }
            }
        }
        self.write_bricks(&edits.bricks, palette, false);
        self.back_with(edits);
    }

    /// Its revision and its mark once `edits` are in it: never a revision it had before (a strict undo of what was written then is refused, its
    /// cells may have moved).
    fn back_with(&mut self, edits: &StoredColumn) {
        self.revision = self.revision.max(edits.revision).wrapping_add(1);
        self.came_back = Some((self.revision, edits.mark));
    }

    /// Its bricks the craters from `from` on touch, marked written for the renderer (a mirror's column made after them).
    pub(crate) fn draw_craters(&mut self, craters: &Craters, from: usize) {
        if craters.len() <= from {
            return;
        }
        let (x0, z0, y0) = ((self.cx * COL_SIDE) as f64, (self.cz * COL_SIDE) as f64, self.y_min_cm as f64);
        let ny = (self.volume.dims.y + 15) / 16;
        let top = y0 + (ny * 16) as f64;
        if craters.touch([x0, y0, z0], [x0 + COL_SIDE as f64, top, z0 + COL_SIDE as f64], None, from) == OUTSIDE {
            return;
        }
        for by in 0..ny {
            for bz in 0..4 {
                for bx in 0..4 {
                    let lo = [x0 + (bx * 16) as f64, y0 + (by * 16) as f64, z0 + (bz * 16) as f64];
                    let hi = [lo[0] + 16.0, lo[1] + 16.0, lo[2] + 16.0];
                    if craters.touch(lo, hi, None, from) != OUTSIDE {
                        self.written.insert(BrickKey::new(bx as u32, by as u32, bz as u32));
                    }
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
    /// The scene's volumes: a scattered object's variant is the renderer's when it made it first.
    pub volumes: tp_scene::VolumeCache,
}

/// Streamed level-0 terrain manager backing physics, picking, editing, and shallow water.
pub struct TerrainStream {
    pub gen_cfg: Option<TerrainGenConfig>,
    /// The terrain's origin in the world (metres): columns and the generator count from it.
    pub origin: DVec3,
    pub job_ro: Option<Arc<TerrainChunkJob>>,
    /// The job of the columns made in a command (`ensure_column`, `fit`, `deepen`), kept.
    sync_job: Option<TerrainChunkJob>,
    /// Those that make the layers of several columns side by side (`GROW_JOBS`), kept with their reliefs from one call of [`Self::grow`] to the next.
    grow_jobs: Vec<Option<TerrainChunkJob>>,
    /// The columns the steps grew, out of a command, since the last call to [`Self::take_grown_columns`].
    grown_columns: Vec<GrownColumn>,
    /// What the terrain's reliefs share, made once (`job_ro`'s) and given to every job made after.
    parts: Option<ReliefParts>,
    /// The threads that make, deepen, and carve its columns out of the step, once started ([`Self::start_pool`]).
    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<ColumnPool>,
    /// The copies of the columns that left (`TerrainField.copies`): `(copy, seq, left_at_ms)`.
    copies: FxHashMap<(i32, i32), (Arc<ColumnCopy>, u64, f64)>,
    /// The copies in the order they left, each with its number (an entry whose copy was taken or kept again since is stale).
    copy_order: VecDeque<((i32, i32), u64)>,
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
    /// What is scattered on the columns arrived, placed by the thread that made each, or once here ([`Self::scattered_ready`]).
    placed: FxHashMap<(i32, i32), Vec<ScatterInstance>>,
    pub left: Vec<(i32, i32)>,
    /// Summary records of craters (kept for `weather_oracle.rs` and legacy `apply_crater` callers).
    pub craters: Vec<CraterRecord>,
    /// Parallel flags marking which `self.craters` entries are backed by `self.crater_field` (never double-carved with legacy bowl).
    crater_is_oracle: Vec<bool>,
    /// Exact oracle crater field (`ChunkJob.craters`, phases 14 / 31.2 / 39.9).
    pub crater_field: Craters,
    pub dirty_columns: FxHashSet<(i32, i32)>,
    /// The written bricks of the columns unloaded before the renderer took them.
    pub render_backlog: Vec<([i32; 3], NodeContent)>,
    /// The edits of the columns that left, put back when they come again (`TerrainField.stored`).
    pub stored: FxHashMap<(i32, i32), Arc<StoredColumn>>,
    /// The edited bricks put back by the steps themselves, not by their columns' threads: those of a column made at once, or written since it
    /// was asked for.
    pub put_in_step: u64,
    /// Columns said on their way besides those asked of the threads (`terrain.pending`).
    pub pending_marks: FxHashSet<(i32, i32)>,
    pub directory: ColumnDirectory,
    pub active_radius_cols: i32,
    /// Physics solver radius in metres (`spec.stream.radius ?? 6.0`).
    pub physics_radius: f64,
    /// Streaming square radius in metres (`TerrainField.radius`, defaults to `physics_radius`).
    pub stream_radius: f64,
    /// Hysteresis margin beyond `physics_radius` in metres (`spec.stream.margin ?? 1.5`).
    pub margin: f64,
    /// Retention time (ms) after last pin for a circuit column restored from copy (`spec.stream.keepCircuit ?? 12` s).
    pub keep_circuit_ms: f64,
    /// Max absence duration (ms) for a copy restore to be tagged as a circuit column (`spec.stream.circuit ?? 10` s).
    pub circuit_ms: f64,
    /// Simulated clock in milliseconds (`TerrainField.clock`, driven from `world.tick * 1000 / 60`).
    pub clock_ms: f64,
    /// Stream scan counter (shallow columns scanned every 4th update, `scans % 4 == 0`).
    pub scans: u64,
    /// Shallow columns deepened so far (`TerrainField.deepened`).
    pub deepened_count: u64,
    /// Columns requested shallow vs whole (`askedShallow`, `askedWhole`).
    pub asked_shallow: u64,
    pub asked_whole: u64,
    pub max_columns: usize,
    pub generated_count: u64,
    /// The columns a step made itself, for a command that reached them before they were loaded (`VoxelWorld::want_columns`).
    pub made_at_once: u64,
    /// The columns grown in a step whose layers a job had to generate, and the jobs made for them (`grow`).
    pub grown_by_job: u64,
    pub grow_jobs_made: u64,
    pub unloaded_count: u64,
    /// The static matter's view of the columns to make again whole (at first); else only those of `static_keys`.
    pub static_dirty: bool,
    /// The columns loaded, written or gone since the static matter's view last took them ([`Self::take_static_changes`]).
    static_keys: FxHashSet<(i32, i32)>,
    /// Shared live lying snow state (`ChunkJob.snow`, phase 32.4): depth (cm), floor (voxels from origin), snow material.
    pub snow: Arc<SharedSnow>,
    /// Deepest lying snow depth seen (`ChunkJob.snowWas`), so melting scans up to where snow reached.
    pub snow_was: f64,
    /// When enabled (`tp-app`, `tp-game`), snow in edited columns settles onto the actual modified surface
    /// (dug holes, craters, mounds) instead of writing snow at the stale pristine height.
    /// Off by default so oracle snow goldens remain bit-exact.
    pub snow_on_edits: bool,
    /// Last `want` (each column's distance) and `pins` sets from `update_stream` (used by `take_arrivals`).
    last_want: FxHashMap<(i32, i32), f64>,
    last_pins: FxHashSet<(i32, i32)>,
    /// Monotonic job ID counter for `ColumnPool::ask_carve`.
    crater_job_seq: u64,
    /// Active spread blasts carving columns side-by-side (`voxel-world.ts:blasts`).
    pub active_blasts: VecDeque<ActiveBlast>,
    /// A server's (`tp-net`): the edited bricks written are kept for the network (`take_net_edits`), those of a column that leaves too.
    pub net_feed: bool,
    /// The edited bricks of the columns that left before the network took them.
    pub net_backlog: Vec<NetBrick>,
    /// A mirror's (`tp-net`): a column made after a crater it holds has its bricks the crater touches drawn (`draw_craters_in`): its
    /// renderer was never told of a crater carved where it had no column.
    pub mirror_draws_craters: bool,
    /// Buffered worker carve replies routed by `(job_id, batch_id)`.
    #[cfg(not(target_arch = "wasm32"))]
    pending_carve_replies: VecDeque<crate::column_pool::Carved>,
}

#[inline]
fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

fn spec_floor_y(cfg: Option<&TerrainGenConfig>) -> i32 {
    let Some(c) = cfg else { return -16 };
    if c.spec.blocks.is_some() || c.spec.band.is_some() {
        let below = c
            .spec
            .blocks
            .as_ref()
            .and_then(|b| b.below)
            .map_or(0, |b| ((b + COL_BLOCK - 1) / COL_BLOCK).max(0) * COL_BLOCK);
        16 - below
    } else {
        0
    }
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
        let stream_spec = gen_cfg.as_ref().and_then(|c| c.spec.stream.as_ref());
        let physics_radius = stream_spec.and_then(|s| s.radius).unwrap_or(6.0);
        let margin = stream_spec.and_then(|s| s.margin).unwrap_or(1.5);
        let keep_circuit_ms = stream_spec.and_then(|s| s.keep_circuit).unwrap_or(12.0) * 1000.0;
        let circuit_ms = stream_spec.and_then(|s| s.circuit).unwrap_or(10.0) * 1000.0;
        let active_radius_cols = if gen_cfg.is_some() {
            (physics_radius / COL_SIZE_M).ceil() as i32
        } else {
            10
        };
        let crater_field = Craters::new(spec_floor_y(gen_cfg.as_ref()));
        Self {
            gen_cfg,
            origin,
            job_ro,
            sync_job: None,
            grow_jobs: Vec::new(),
            grown_columns: Vec::new(),
            parts,
            #[cfg(not(target_arch = "wasm32"))]
            pool: None,
            copies: FxHashMap::default(),
            copy_order: VecDeque::new(),
            copy_seq: 0,
            copy_bytes: 0,
            copy_bytes_most: 256 << 20,
            copied_count: 0,
            palette,
            columns: FxHashMap::default(),
            flat_ground: false,
            arrived: Vec::new(),
            placed: FxHashMap::default(),
            left: Vec::new(),
            craters: Vec::new(),
            crater_is_oracle: Vec::new(),
            crater_field,
            dirty_columns: FxHashSet::default(),
            render_backlog: Vec::new(),
            net_feed: false,
            net_backlog: Vec::new(),
            mirror_draws_craters: false,
            stored: FxHashMap::default(),
            put_in_step: 0,
            pending_marks: FxHashSet::default(),
            directory: ColumnDirectory::new(16),
            active_radius_cols,
            physics_radius,
            stream_radius: physics_radius,
            margin,
            keep_circuit_ms,
            circuit_ms,
            clock_ms: 0.0,
            scans: 0,
            deepened_count: 0,
            asked_shallow: 0,
            asked_whole: 0,
            max_columns: 2048,
            generated_count: 0,
            made_at_once: 0,
            grown_by_job: 0,
            grow_jobs_made: 0,
            unloaded_count: 0,
            static_dirty: true,
            static_keys: FxHashSet::default(),
            snow,
            snow_was: 0.0,
            snow_on_edits: false,
            last_want: FxHashMap::default(),
            last_pins: FxHashSet::default(),
            crater_job_seq: 1,
            active_blasts: VecDeque::new(),
            #[cfg(not(target_arch = "wasm32"))]
            pending_carve_replies: VecDeque::new(),
        }
    }

    /// Effective stream radius in metres: scene `stream_radius` when backed by a `TerrainSpec`,
    /// or `active_radius_cols * COL_SIZE_M` for hand-built flat-ground worlds (benches & tests).
    #[inline]
    pub fn effective_radius(&self) -> f64 {
        if self.gen_cfg.is_none() {
            self.active_radius_cols as f64 * COL_SIZE_M
        } else {
            self.stream_radius
        }
    }

    /// Even-aligned square of level-0 columns around `p` (`TerrainField.square`).
    #[inline]
    pub fn square(&self, p: DVec3, radius: f64) -> ColSquare {
        let n_half = 2 * ((radius / COL_SIZE_M / 2.0).ceil() as i32);
        let cx = 2 * js_round((p.x - self.origin.x) / (2.0 * COL_SIZE_M)) as i32;
        let cz = 2 * js_round((p.z - self.origin.z) / (2.0 * COL_SIZE_M)) as i32;
        ColSquare { x0: cx - n_half, z0: cz - n_half, n: 2 * n_half }
    }

    /// Distance in metres (XZ) from point `p` to column `(cx, cz)` (`TerrainField.distance`).
    #[inline]
    pub fn distance_to_col(&self, cx: i32, cz: i32, p: DVec3) -> f64 {
        let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
        let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
        let dx = (x0 - p.x).max(0.0).max(p.x - x0 - COL_SIZE_M);
        let dz = (z0 - p.z).max(0.0).max(p.z - z0 - COL_SIZE_M);
        hypot2(dx, dz)
    }

    /// Column coordinates covered by world bounds `[lo, hi]` expanded by `margin` m (`TerrainField.columnsUnder`).
    pub fn columns_under(&self, lo: DVec3, hi: DVec3, margin: f64) -> Vec<(i32, i32)> {
        let (a, b) = self.col_coords(lo.x - margin, lo.z - margin);
        let (c, d) = self.col_coords(hi.x + margin, hi.z + margin);
        let mut out = Vec::new();
        for cz in b..=d {
            for cx in a..=c {
                if self.job_ro.as_ref().is_none_or(|j| j.in_extent(cx, cz)) {
                    out.push((cx, cz));
                }
            }
        }
        out
    }

    /// Add columns whose square comes within `r` m of segment `[(ax, az), (bx, bz)]` (`TerrainField.columnsAlong`).
    pub fn columns_along(
        &self,
        ax: f64,
        az: f64,
        bx: f64,
        bz: f64,
        r: f64,
        out: &mut FxHashSet<(i32, i32)>,
    ) {
        let s = COL_SIZE_M;
        let (c0, d0) = self.col_coords(ax.min(bx) - r, az.min(bz) - r);
        let (c1, d1) = self.col_coords(ax.max(bx) + r, az.max(bz) + r);
        for cz in d0..=d1 {
            for cx in c0..=c1 {
                if !self.job_ro.as_ref().is_none_or(|j| j.in_extent(cx, cz)) {
                    continue;
                }
                let x0 = self.origin.x + cx as f64 * s;
                let z0 = self.origin.z + cz as f64 * s;
                if segment_within(ax, az, bx, bz, x0, z0, x0 + s, z0 + s, r) {
                    out.insert((cx, cz));
                }
            }
        }
    }

    /// A height no generated matter is over at world `(wx, wz)` (a bound where the relief is displaced: asked at each step for each body).
    #[inline]
    pub fn pristine_top_most(&self, wx: f64, wz: f64) -> Option<f64> {
        self.job_ro.as_ref()?.top_most_at_world(wx, wz)
    }

    /// The highest generated matter at world `(wx, wz)`, the relief's displacement counted (`pristine_height_at` without it).
    #[inline]
    pub fn pristine_top_at(&self, wx: f64, wz: f64) -> Option<f64> {
        self.job_ro.as_ref()?.top_at_world(wx, wz)
    }

    /// Pristine terrain height at world `(wx, wz)`, or `None` outside extent / without terrain.
    #[inline]
    pub fn pristine_height_at(&self, wx: f64, wz: f64) -> Option<f64> {
        self.job_ro.as_ref()?.height_at_world(wx, wz)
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
        for j in self.sync_job.iter_mut().chain(self.grow_jobs.iter_mut().flatten()) {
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

    /// `f` of the terrain's generation job, kept from one call to the next; `None` without a generated terrain.
    pub(crate) fn with_job<R>(&mut self, f: impl FnOnce(&mut TerrainChunkJob) -> R) -> Option<R> {
        let cfg = self.gen_cfg.as_ref()?;
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
        });
        Self::sync_job_craters(&mut job, &self.crater_field, &self.palette);
        let out = f(&mut job);
        self.sync_job = Some(job);
        Some(out)
    }

    /// Are the volumes of column `(cx, cz)`'s scattered objects made? Always, without the threads of [`Self::start_pool`] (made in the
    /// step, as before); with them, the missing ones are made aside and it is asked again at a later step.
    pub fn scattered_ready(&mut self, cx: i32, cz: i32) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        let threads = self.pool.is_some();
        #[cfg(target_arch = "wasm32")]
        let threads = false;
        if !threads {
            return true;
        }
        let placed = self.placed.remove(&(cx, cz));
        let Some((placed, ready)) = self.with_job(|job| {
            let placed = placed.unwrap_or_else(|| job.instances(cx, cz, None));
            let keys: Vec<(usize, i32)> = placed.iter().map(|s| (s.rule_index, s.seed)).collect();
            let ready = job.volumes_ready(&keys);
            (placed, ready)
        }) else {
            return true;
        };
        self.placed.insert((cx, cz), placed);
        ready
    }

    /// The scattered objects of column `(cx, cz)` as world objects (`ChunkJob.generate`'s `scatter`, `TerrainField.makeScatter`).
    pub fn scattered(&mut self, cx: i32, cz: i32) -> Vec<Scattered> {
        let placed = self.placed.remove(&(cx, cz));
        let Some(cfg) = self.gen_cfg.as_ref() else { return Vec::new() };
        let Some(rules) = cfg.spec.scatter.as_deref() else { return Vec::new() };
        let terrain = &cfg.spec.id;
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
        });
        Self::sync_job_craters(&mut job, &self.crater_field, &self.palette);
        let mut out = Vec::new();
        for s in placed.unwrap_or_else(|| job.instances(cx, cz, None)) {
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

    /// The loaded columns' matter at voxel `(x, y, z)` of the terrain's frame (from its origin), None where no column is loaded.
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

    #[inline]
    pub fn col_coords(&self, wx: f64, wz: f64) -> (i32, i32) {
        (
            ((wx - self.origin.x) / COL_SIZE_M).floor() as i32,
            ((wz - self.origin.z) / COL_SIZE_M).floor() as i32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_column_with_job(
        job: Option<&mut TerrainChunkJob>,
        origin: DVec3,
        palette: &Palette,
        cx: i32,
        cz: i32,
        shallow: bool,
        craters: &[CraterRecord],
        tick: u64,
    ) -> TerrainColumn {
        let snow_cm = job.as_ref().map_or(0, |j| (j.snow_depth() + 0.5).floor() as i32);
        let oracle_crater_count = job.as_ref().map_or(0, |j| j.craters.len());
        let col = match job.map(|j| {
            (
                j.generate_column_with_extent(cx, cz, shallow),
                j.column_under(cx, cz).ok().flatten(),
            )
        }) {
            Some((Ok((y_min_cm, vol)), under)) => {
                let copy = Arc::new(ColumnCopy::of(
                    &vol,
                    y_min_cm,
                    under,
                    snow_cm,
                    shallow,
                    oracle_crater_count,
                ));
                Self::column_of(
                    origin,
                    cx,
                    cz,
                    y_min_cm,
                    vol,
                    under,
                    Some(copy),
                    Some(snow_cm),
                    shallow,
                    false,
                    palette,
                    tick,
                )
            }
            _ => Self::flat_column(palette, origin, cx, cz, tick),
        };
        Self::carved(col, craters, None)
    }

    /// Column `(cx, cz)` from its copy, then carved by craters made since it was generated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn column_from_copy(
        copy: &Arc<ColumnCopy>,
        origin: DVec3,
        palette: &Palette,
        cx: i32,
        cz: i32,
        craters: &[CraterRecord],
        oracle_craters: &Craters,
        copy_back: bool,
        tick: u64,
    ) -> TerrainColumn {
        let vol = copy.volume();
        let mass = column_mass(&vol, palette);
        let mut col = TerrainColumn {
            id: ObjectId::default(),
            cx,
            cz,
            y_min_cm: copy.y_min_cm,
            origin,
            volume: Arc::new(vol),
            edited: false,
            revision: 1,
            last_touch_tick: tick,
            written: FxHashSet::default(),
            edited_bricks: FxHashSet::default(),
            net_written: FxHashSet::default(),
            snow: Some(copy.snow),
            under: copy.under,
            copy: Some(Arc::clone(copy)),
            shallow: copy.shallow,
            dormant: false,
            far_since: None,
            woken_at: None,
            pinned_at: None,
            left_at: None,
            copy_back,
            carving: 0,
            mass,
            noted: 0,
            came_back: None,
        };
        if copy.craters < oracle_craters.len() {
            carve_column_oracle(&mut col, oracle_craters, copy.craters, palette);
        }
        Self::carved(col, craters, None)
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
        shallow: bool,
        copy_back: bool,
        palette: &Palette,
        tick: u64,
    ) -> TerrainColumn {
        let mass = column_mass(&vol, palette);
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
            net_written: FxHashSet::default(),
            snow,
            under,
            copy,
            shallow,
            dormant: false,
            far_since: None,
            woken_at: None,
            pinned_at: None,
            left_at: None,
            copy_back,
            carving: 0,
            mass,
            noted: 0,
            came_back: None,
        }
    }

    /// A column as generated carved by legacy craters made so far.
    fn carved(
        mut col: TerrainColumn,
        craters: &[CraterRecord],
        is_oracle: Option<&[bool]>,
    ) -> TerrainColumn {
        if let Some(v) = Arc::get_mut(&mut col.volume) {
            v.dirty.clear();
        }
        for (i, cr) in craters.iter().enumerate() {
            if is_oracle.is_some_and(|flags| flags.get(i).copied().unwrap_or(false)) {
                continue;
            }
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
        let mass = column_mass(&vol, palette);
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
            net_written: FxHashSet::default(),
            snow: Some(0),
            under: None,
            copy: None,
            shallow: false,
            dormant: false,
            far_since: None,
            woken_at: None,
            pinned_at: None,
            left_at: None,
            copy_back: false,
            carving: 0,
            mass,
            noted: 0,
            came_back: None,
        }
    }

    fn sync_job_craters(job: &mut TerrainChunkJob, crater_field: &Craters, palette: &Palette) {
        if job.craters.len() > crater_field.len() {
            job.craters = Craters::new(crater_field.floor_y);
        }
        if job.craters.len() < crater_field.len() {
            for c in &crater_field.list[job.craters.len()..] {
                job.craters.add(c.clone(), palette);
            }
        }
    }

    /// A new job of the terrain, its reliefs' shared parts, live snow state, and oracle craters given.
    fn new_job(
        cfg: &TerrainGenConfig,
        palette: &Palette,
        parts: &Option<ReliefParts>,
        snow: &Arc<SharedSnow>,
        snow_was: f64,
        crater_field: &Craters,
    ) -> TerrainChunkJob {
        let mut job = TerrainChunkJob::new(cfg.spec.clone(), cfg.seed, cfg.prefabs.clone(), palette.clone());
        job.set_relief_parts(parts.clone());
        job.exclusions = cfg.exclusions.clone();
        job.carves = cfg.carves.clone();
        job.volumes = cfg.volumes.clone();
        job.snow = Arc::clone(snow);
        job.snow_was = snow_was;
        Self::sync_job_craters(&mut job, crater_field, palette);
        job
    }

    /// Legacy craters slice filtered to non-oracle entries for worker requests.
    fn legacy_craters_vec(&self) -> Vec<CraterRecord> {
        self.craters
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.crater_is_oracle.get(*i).copied().unwrap_or(false))
            .map(|(_, c)| *c)
            .collect()
    }

    /// Start the threads that make, deepen, and carve its columns out of the step (`threads`, 0: half the machine's, 2 to 6).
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

    /// Stop the column worker pool if running.
    pub fn stop_pool(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool = None;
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

    /// Whether what a column that is not loaded will hold is known all the same: its relief as generated, without a cave in it, an edit
    /// kept of it nor a crater on it. (A query reads it as such: `WorldQueries`.)
    #[cfg(not(target_arch = "wasm32"))]
    fn known_as_generated(&self, cx: i32, cz: i32) -> bool {
        if self.stored.contains_key(&(cx, cz)) || self.job_ro.as_ref().is_none_or(|j| j.has_hollow()) || !self.craters.is_empty() {
            return false;
        }
        let (x0, z0) = ((cx * COL_SIDE) as f64, (cz * COL_SIDE) as f64);
        self.crater_field.is_empty() || self.crater_field.touch([x0, -1e6, z0], [x0 + COL_SIDE as f64, 1e6, z0 + COL_SIDE as f64], None, 0) == OUTSIDE
    }

    /// Whether column (cx, cz) is on its way (`terrain.pending`) and what it holds not known yet: asked of the threads and not taken, no
    /// version of it loaded, its relief as generated not enough to tell; or marked so.
    pub fn is_pending(&self, cx: i32, cz: i32) -> bool {
        if self.pending_marks.contains(&(cx, cz)) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().is_some_and(|p| p.waiting.contains(&(cx, cz))) && !self.columns.contains_key(&(cx, cz)) && !self.known_as_generated(cx, cz)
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

    /// How many shallow columns are currently being deepened by worker threads.
    pub fn deepening_waiting(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.pool.as_ref().map_or(0, |p| p.deepening.len())
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// A column's copy kept as it leaves (`TerrainField.unload`: records `left_at_ms = self.clock_ms`, LRU past budget).
    fn keep_copy(&mut self, key: (i32, i32), copy: Arc<ColumnCopy>) {
        self.copy_seq += 1;
        self.copy_bytes += copy.bytes();
        let left_at = self.clock_ms;
        if let Some((old, _, _)) = self.copies.insert(key, (copy, self.copy_seq, left_at)) {
            self.copy_bytes -= old.bytes();
        }
        self.copy_order.push_back((key, self.copy_seq));
        while self.copy_bytes > self.copy_bytes_most {
            let Some((k, n)) = self.copy_order.pop_front() else { break };
            if self.copies.get(&k).is_some_and(|c| c.1 == n) {
                let (c, _, _) = self.copies.remove(&k).unwrap();
                self.copy_bytes -= c.bytes();
            }
        }
        if self.copy_order.len() > 4 * self.copies.len() + 64 {
            let copies = &self.copies;
            self.copy_order.retain(|(k, n)| copies.get(k).is_some_and(|c| c.1 == *n));
        }
    }

    /// Take the kept copy of column `key` ONLY IF its `shallow` depth and `snow` depth match the request
    /// (`terrain.ts:3393`: `c && !!c.shallow === shallow`). Returns `(copy, back)` where `back` is true
    /// if the column returned within `self.circuit_ms` (a circuit column, kept `keep_circuit_ms`).
    fn take_copy(&mut self, key: (i32, i32), shallow: bool) -> Option<(Arc<ColumnCopy>, bool)> {
        let snow = self.snow_depth();
        {
            let (c, _, _) = self.copies.get(&key)?;
            if c.shallow != shallow {
                return None;
            }
            if c.snow != snow {
                // Stale snow copy: evict and regenerate.
                let (old, _, _) = self.copies.remove(&key)?;
                self.copy_bytes -= old.bytes();
                return None;
            }
        }
        let (c, _, left_at) = self.copies.remove(&key)?;
        self.copy_bytes -= c.bytes();
        let age = self.clock_ms - left_at;
        let back = age < self.circuit_ms;
        Some((c, back))
    }

    /// The copies kept and their bytes.
    pub fn copies_kept(&self) -> (usize, usize) {
        (self.copies.len(), self.copy_bytes)
    }

    /// Whether a copy for column `key` is currently cached.
    pub fn has_copy(&self, key: (i32, i32)) -> bool {
        self.copies.contains_key(&key)
    }

    /// Generate and immediately integrate column `(cx, cz)` (whole or `shallow`), applying any
    /// crater-under-shallow immediate deepening (`TerrainField.integrate`). Useful for deterministic
    /// tests mirroring `t.integrate(t.job.generate(cx, cz, false, false, shallow))`.
    pub fn generate_and_integrate(&mut self, cx: i32, cz: i32, shallow: bool, tick: u64) -> bool {
        let mut job = self.sync_job.take().or_else(|| {
            self.gen_cfg.as_ref().map(|c| {
                Self::new_job(c, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
            })
        });
        if let Some(ref mut j) = job {
            Self::sync_job_craters(j, &self.crater_field, &self.palette);
        }
        let legacy = self.legacy_craters_vec();
        let oracle_n = self.crater_field.len();
        let col = Self::build_column_with_job(
            job.as_mut(),
            self.origin,
            &self.palette,
            cx,
            cz,
            shallow,
            &legacy,
            tick,
        );
        self.sync_job = job;
        let with = MadeWith { craters: self.craters.len(), oracle_craters: oracle_n, ..Default::default() };
        self.integrate(col, with, tick)
    }

    /// Deepen a loaded shallow column `key` down to its full cave depth (`TerrainField.deepen`).
    /// When `later` is true and a worker pool is active, dispatches `Ask::Deepen` to workers (capped
    /// at [`DEEPEN_ASKED`] = 4 in flight) and returns `false` until applied by [`Self::take_deepened`].
    /// When `later` is false (or no pool), deepens synchronously in place and returns `true` if it grew.
    pub fn deepen_column(&mut self, key: (i32, i32), later: bool) -> bool {
        let Some((y_base, height, is_shallow)) =
            self.columns.get(&key).map(|c| (c.y_min_cm, c.volume.dims.y, c.shallow))
        else {
            return false;
        };
        #[cfg(not(target_arch = "wasm32"))]
        if later {
            if let Some(ref mut pool) = self.pool {
                if !is_shallow || pool.deepening.contains(&key) || pool.deepening.len() >= DEEPEN_ASKED {
                    return false;
                }
                let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
                pool.ask_deepen(key.0, key.1, y_base, height, &self.crater_field.list, sd, sf, sw);
                return false;
            }
        }
        let _ = (is_shallow, later);
        if let Some(col) = self.columns.get_mut(&key) {
            col.shallow = false;
        }
        let Some(cfg) = self.gen_cfg.as_ref() else {
            return false;
        };
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
        });
        Self::sync_job_craters(&mut job, &self.crater_field, &self.palette);
        job.snow_was = job.snow_was.max(self.snow_was);
        let deeper = job.deeper(key.0, key.1, y_base, height).ok().flatten();
        self.sync_job = Some(job);
        let Some(d) = deeper else {
            return false;
        };
        if let Some(col) = self.columns.get_mut(&key) {
            let (revision_before, layers_below) = (col.revision, ((col.y_min_cm - d.base) / 16) as u32);
            col.reshape(d.base, d.height, Some(d.volume), None, &self.palette);
            self.grown_columns.push(GrownColumn { key, layers_below, revision_before, revision_after: col.revision });
            self.deepened_count += 1;
            self.dirty_columns.insert(key);
            self.static_keys.insert(key);
            return true;
        }
        false
    }

    /// Apply completed worker `deepen` replies (`TerrainField.takeDeepened`) for at most `budget_ms`.
    /// Each reply is applied ONLY IF the column is still loaded, still `shallow`, and its `y_min_cm`,
    /// `height`, and `crater_field.len()` are unchanged since the request was sent.
    pub fn take_deepened(&mut self, budget_ms: f64) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let start = Instant::now();
            let mut applied = 0usize;
            let mut n = 0usize;
            while n == 0 || !budget_ms.is_finite() || start.elapsed().as_secs_f64() * 1000.0 < budget_ms {
                let Some(rep) = self.pool.as_mut().and_then(|p| p.take_deepened()) else {
                    break;
                };
                n += 1;
                if self.apply_deepened_reply(rep) {
                    applied += 1;
                }
            }
            applied
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = budget_ms;
            0
        }
    }

    /// Block until all in-flight worker `deepen` requests finish and apply them.
    pub fn wait_deepened(&mut self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut applied = 0usize;
            while let Some(rep) = self.pool.as_mut().and_then(|p| p.wait_deepened()) {
                if self.apply_deepened_reply(rep) {
                    applied += 1;
                }
            }
            applied
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_deepened_reply(&mut self, rep: crate::column_pool::Deepened) -> bool {
        let key = (rep.cx, rep.cz);
        let Some(col) = self.columns.get_mut(&key) else {
            return false;
        };
        if col.y_min_cm != rep.y_base || col.volume.dims.y != rep.height || !col.shallow {
            return false;
        }
        match rep.result {
            Err(()) => false,
            Ok(None) => {
                col.shallow = false;
                false
            }
            Ok(Some(d)) => {
                if d.craters != self.crater_field.len() {
                    return false;
                }
                col.shallow = false;
                let (revision_before, layers_below) = (col.revision, ((col.y_min_cm - d.base) / 16) as u32);
                col.reshape(d.base, d.height, Some(d.volume), None, &self.palette);
                self.grown_columns.push(GrownColumn { key, layers_below, revision_before, revision_after: col.revision });
                self.deepened_count += 1;
                self.dirty_columns.insert(key);
                self.static_keys.insert(key);
                true
            }
        }
    }

    /// A column made away from the world (by its threads, or in parallel in the step) taken in:
    /// carved by craters made since it was asked, its edits put in where its thread had not those of now, and deepened immediately if shallow
    /// under a crater.
    fn integrate(&mut self, mut col: TerrainColumn, with: MadeWith, tick: u64) -> bool {
        let key = (col.cx, col.cz);
        if self.columns.contains_key(&key) {
            return false;
        }
        // (one made with edits it has no more: asked for again)
        if with.edits.is_some() && !self.stored.contains_key(&key) {
            return false;
        }
        let (legacy_craters, oracle_craters) = (with.craters, with.oracle_craters);
        let mut put = with.edits;
        col.last_touch_tick = tick;
        if col.mass == 0.0 && col.volume.solid_count > 0 {
            col.mass = column_mass(&col.volume, &self.palette);
        }
        if legacy_craters < self.craters.len() {
            for i in legacy_craters..self.craters.len() {
                if !self.crater_is_oracle.get(i).copied().unwrap_or(false) {
                    apply_crater_to_column(&mut col, &self.craters[i], None, None, None);
                    // (it cuts what was edited too, and the edits are the last word)
                    put = None;
                }
            }
            col.note_written();
        }
        if oracle_craters < self.crater_field.len() {
            carve_column_oracle(&mut col, &self.crater_field, oracle_craters, &self.palette);
        }
        // (a crater is no edit: once one carved it, its edits go by what they came back with all the same)
        let mark = col.came_back.map(|c| c.1);
        col.came_back = mark.map(|m| (col.revision, m));
        self.dirty_columns.insert(key);
        self.columns.insert(key, col);
        self.arrived.push(key);
        self.generated_count += 1;
        self.static_keys.insert(key);
        self.restore_edits(key, put);
        if self.mirror_draws_craters {
            let from = if with.craters_drawn { oracle_craters } else { 0 };
            if let Some(col) = self.columns.get_mut(&key) {
                col.draw_craters(&self.crater_field, from);
            }
        }
        // Shallow column reached from below by an existing crater -> deepen at once in place (`terrain.ts:3626-3631`).
        if self.columns.get(&key).is_some_and(|c| c.shallow && self.crater_touches_under_shallow(c)) {
            self.deepen_column(key, false);
        }
        true
    }

    /// The edits of column `key`, now loaded, are its own: those of revision `put` are in it already ([`TerrainColumn::put_edits`]), others,
    /// written since it was asked for, are put over them here.
    fn restore_edits(&mut self, key: (i32, i32), put: Option<u64>) {
        let Some(stored) = self.stored.remove(&key) else { return };
        if put == Some(stored.revision) {
            return;
        }
        self.put_in_step += stored.bricks.len() as u64;
        self.put_bricks(key, &stored.bricks, stored.base, false);
        if let Some(col) = self.columns.get_mut(&key) {
            col.back_with(&stored);
        }
    }

    /// Bricks put in loaded column `key` (`restore_edits`, a mirror's [`Self::apply_remote_bricks`] with `draw`: the renderer told),
    /// the column grown first where they go beyond it.
    fn put_bricks(&mut self, key: (i32, i32), bricks: &[StoredBrick], base: Option<i32>, draw: bool) {
        let Some(col) = self.columns.get(&key) else { return };
        if self.gen_cfg.as_ref().is_some_and(|c| c.spec.blocks.is_some()) {
            if let Some((lo, hi)) = col.span_for(bricks, base) {
                self.grow(vec![(key, lo, hi)]);
            }
        }
        let col = self.columns.get_mut(&key).unwrap();
        col.write_bricks(bricks, &self.palette, draw);
        col.revision = col.revision.wrapping_add(1);
        if draw {
            self.dirty_columns.insert(key);
        }
        self.static_keys.insert(key);
    }

    fn crater_touches_under_shallow(&self, col: &TerrainColumn) -> bool {
        if self.crater_field.is_empty() {
            return false;
        }
        let x0 = (col.cx * COL_SIDE) as f64;
        let z0 = (col.cz * COL_SIDE) as f64;
        let below = self
            .gen_cfg
            .as_ref()
            .and_then(|c| c.spec.blocks.as_ref())
            .and_then(|b| b.below)
            .unwrap_or(0)
            .max(0);
        let floor = -((below + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK) as f64;
        self.crater_field.touch(
            [x0, floor, z0],
            [x0 + COL_SIDE as f64, (col.y_min_cm + 16) as f64, z0 + COL_SIDE as f64],
            None,
            0,
        ) != OUTSIDE
    }

    /// Harvest completed column builds from the worker pool (`TerrainField.arrive`): those pinned first, whatever they hold, then the nearest;
    /// of those edited, [`EDITED_A_STEP`] at most, the others kept in hand for the next steps.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn take_arrivals(&mut self, tick: u64) -> usize {
        let Some(pool) = self.pool.as_mut() else { return 0 };
        let mut list = std::mem::take(pool.gather());
        // (pinned: under the bodies, the characters and the vehicles, or asked for ahead)
        let rank = |m: &Made| match (self.last_pins.contains(&(m.cx, m.cz)), self.last_want.get(&(m.cx, m.cz))) {
            (true, _) => f64::NEG_INFINITY,
            (false, d) => d.copied().unwrap_or(0.0),
        };
        list.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
        let (mut count, mut edited) = (0, 0);
        for m in list {
            let key = (m.cx, m.cz);
            let pinned = self.last_pins.contains(&key);
            let wanted = self.last_want.is_empty() || self.last_want.contains_key(&key) || pinned;
            let takes = wanted && m.column.is_some() && !self.columns.contains_key(&key);
            if takes && !pinned && self.stored.contains_key(&key) {
                if edited == EDITED_A_STEP {
                    self.pool.as_mut().unwrap().in_hand.push(m);
                    continue;
                }
                edited += 1;
            }
            self.pool.as_mut().unwrap().waiting.remove(&key);
            count += usize::from(takes && self.take_made(m, tick));
        }
        count
    }

    /// A column made by the threads taken in, with what is scattered on it.
    #[cfg(not(target_arch = "wasm32"))]
    fn take_made(&mut self, m: Made, tick: u64) -> bool {
        let Some(col) = m.column else { return false };
        let taken = self.integrate(col, m.with, tick);
        if taken {
            self.placed.extend(m.scattered.map(|list| ((m.cx, m.cz), list)));
        }
        taken
    }

    /// Column `key`, needed now, taken in when its thread has made it whole already.
    fn take_if_made(&mut self, key: (i32, i32), tick: u64) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(m) = self.pool.as_mut().filter(|p| p.waiting.contains(&key)).and_then(|p| p.take(key, true)) else { return false };
            self.take_made(m, tick)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (key, tick);
            false
        }
    }

    /// The edits column `key` left with, for the thread that makes it, with the palette of now.
    #[cfg(not(target_arch = "wasm32"))]
    fn edits_for(&self, key: (i32, i32)) -> Option<(Arc<StoredColumn>, Arc<Palette>)> {
        self.stored.get(&key).map(|e| (Arc::clone(e), Arc::clone(&self.palette)))
    }

    /// Full oracle streaming pass (`TerrainField.update`):
    /// - Multi-focus square (`points`, never skipping a column by its distance to one player), plus `pins`.
    /// - Shallow columns for `rides_only` farther than [`SHALLOW_FAR`] (32 m) from EVERY focus point;
    ///   scanned 1 in 4 updates and deepened within [`SHALLOW_NEAR`] (24 m) or when pinned by a body.
    /// - Timed unloading counted in simulated `clock_ms`:
    ///   - 4 s outside `square + 2`, immediate beyond `square + 8`;
    ///   - previously pinned column kept 2 s, or 10 s while another pinned column is within 3 columns,
    ///     or `keep_circuit_ms` (12 s) if restored from copy within `circuit_ms` (10 s).
    /// Returns `(added_count, removed_count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_stream(
        &mut self,
        points: &[DVec3],
        pins: &FxHashSet<(i32, i32)>,
        rides_only: Option<&FxHashSet<(i32, i32)>>,
        under: Option<&FxHashSet<(i32, i32)>>,
        tick: u64,
        budget: usize,
    ) -> (usize, usize) {
        if self.job_ro.is_none() && !self.flat_ground {
            return (0, 0);
        }
        let radius = self.effective_radius();
        let scan = self.scans.is_multiple_of(4);
        self.scans += 1;

        // 1. Wanted columns: square around every focus point + all pins.
        let mut want: FxHashMap<(i32, i32), f64> = FxHashMap::default();
        let squares: Vec<ColSquare> = points.iter().map(|&p| self.square(p, radius)).collect();
        for (&p, &q) in points.iter().zip(&squares) {
            for cz in q.z0..q.z0 + q.n {
                for cx in q.x0..q.x0 + q.n {
                    if !self.job_ro.as_ref().is_none_or(|j| j.in_extent(cx, cz)) {
                        continue;
                    }
                    let d = self.distance_to_col(cx, cz, p);
                    let entry = want.entry((cx, cz)).or_insert(f64::INFINITY);
                    if d < *entry {
                        *entry = d;
                    }
                }
            }
        }
        for &key in pins {
            if !want.contains_key(&key) && self.job_ro.as_ref().is_none_or(|j| j.in_extent(key.0, key.1)) {
                let d = if under.is_some_and(|u| u.contains(&key)) {
                    self.physics_radius
                } else {
                    radius
                };
                want.insert(key, d);
            }
        }

        // 2. Unloading & shallow-column scan (`terrain.ts:3463-3491`).
        let now = self.clock_ms;
        let near = |cx: i32, cz: i32, margin: i32| -> bool {
            squares.iter().any(|q| q.contains(cx, cz, margin))
        };
        let by_pin = |cx: i32, cz: i32| -> bool {
            if pins.is_empty() {
                return false;
            }
            for dz in -3..=3 {
                for dx in -3..=3 {
                    if pins.contains(&(cx + dx, cz + dz)) {
                        return true;
                    }
                }
            }
            false
        };

        let mut deeper: Vec<(i32, i32)> = Vec::new();
        let mut gone: Vec<(i32, i32)> = Vec::new();
        let keep_circuit = self.keep_circuit_ms;
        let origin = self.origin;
        for (&key, col) in self.columns.iter_mut() {
            let (cx, cz) = key;
            if scan
                && col.shallow
                && ((pins.contains(&key) && !rides_only.is_some_and(|r| r.contains(&key)))
                    || points.iter().any(|&p| {
                        let x0 = origin.x + cx as f64 * COL_SIZE_M;
                        let z0 = origin.z + cz as f64 * COL_SIZE_M;
                        let dx = (x0 - p.x).max(0.0).max(p.x - x0 - COL_SIZE_M);
                        let dz = (z0 - p.z).max(0.0).max(p.z - z0 - COL_SIZE_M);
                        hypot2(dx, dz) < SHALLOW_NEAR
                    }))
            {
                deeper.push(key);
            }
            if pins.contains(&key) || col.carving > 0 {
                col.pinned_at = Some(now);
                col.left_at = None;
            } else if near(cx, cz, 2) {
                col.left_at = None;
            } else if let Some(pa) = col.pinned_at {
                let keep = if col.copy_back { keep_circuit } else { 2000.0 };
                if now - pa < keep || (now - pa < 10_000.0 && by_pin(cx, cz)) {
                    continue;
                }
                if !near(cx, cz, 8) || (now - *col.left_at.get_or_insert(now)) > 4000.0 {
                    gone.push(key);
                }
            } else if !near(cx, cz, 8) || (now - *col.left_at.get_or_insert(now)) > 4000.0 {
                gone.push(key);
            }
        }
        let mut removed = 0usize;
        for key in gone {
            if self.unload_column(key) {
                removed += 1;
            }
        }

        // 3. Apply worker deepen replies & deepen triggered shallow columns (`terrain.ts:3493-3498`).
        let deepen_start = Instant::now();
        self.take_deepened(DEEPEN_MS);
        for (idx, key) in deeper.into_iter().enumerate() {
            if idx > 0 && budget < usize::MAX && deepen_start.elapsed().as_secs_f64() * 1000.0 > DEEPEN_MS {
                break;
            }
            self.deepen_column(key, true);
        }

        // Save `last_want` and `last_pins` for `take_arrivals`.
        self.last_want.clear();
        self.last_want.extend(want.iter().map(|(&k, &d)| (k, d)));
        self.last_pins.clear();
        self.last_pins.extend(pins.iter().copied());

        // 4. Prioritize missing columns (pinned / physics radius first, then by distance).
        let mut todo: Vec<(f64, i32, i32)> = Vec::new();
        for (&key, &d) in &want {
            if self.columns.contains_key(&key) {
                if let Some(col) = self.columns.get_mut(&key) {
                    col.last_touch_tick = tick;
                }
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if self.pool.as_ref().is_some_and(|p| p.waiting.contains(&key)) {
                continue;
            }
            let pinned = pins.contains(&key);
            let p = if pinned || d <= self.physics_radius {
                -1.0 + d / 100.0
            } else {
                d / 8.0
            };
            todo.push((p, key.0, key.1));
        }
        todo.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

        let is_shallow_for = |cx: i32, cz: i32, points: &[DVec3], rides_only: Option<&FxHashSet<(i32, i32)>>, origin: DVec3| -> bool {
            if !rides_only.is_some_and(|r| r.contains(&(cx, cz))) {
                return false;
            }
            let x0 = origin.x + cx as f64 * COL_SIZE_M;
            let z0 = origin.z + cz as f64 * COL_SIZE_M;
            points.iter().all(|&p| {
                let dx = (x0 - p.x).max(0.0).max(p.x - x0 - COL_SIZE_M);
                let dz = (z0 - p.z).max(0.0).max(p.z - z0 - COL_SIZE_M);
                hypot2(dx, dz) > SHALLOW_FAR
            })
        };

        #[cfg(not(target_arch = "wasm32"))]
        if self.pool.is_some() {
            let added = self.take_arrivals(tick);
            let room = self.pool.as_ref().map_or(0, |p| p.room());
            let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
            let legacy = self.legacy_craters_vec();
            let origin = self.origin;
            for &(_, cx, cz) in todo.iter().take(room) {
                let shallow = is_shallow_for(cx, cz, points, rides_only, origin);
                if shallow {
                    self.asked_shallow += 1;
                } else {
                    self.asked_whole += 1;
                }
                let (copy, copy_back) = match self.take_copy((cx, cz), shallow) {
                    Some((c, back)) => {
                        self.copied_count += 1;
                        (Some(c), back)
                    }
                    None => (None, false),
                };
                let edits = self.edits_for((cx, cz));
                self.pool.as_mut().unwrap().ask(
                    cx,
                    cz,
                    shallow,
                    &legacy,
                    &self.crater_field.list,
                    copy,
                    copy_back,
                    sd,
                    sf,
                    sw,
                    edits,
                    self.mirror_draws_craters,
                );
            }
            if added > 0 && self.columns.len() > self.max_columns {
                if let Some(&p0) = points.first() {
                    let (fcx, fcz) = self.col_coords(p0.x, p0.z);
                    self.evict_if_over_cap(fcx, fcz);
                }
            }
            return (added, removed);
        }

        if todo.is_empty() {
            return (0, removed);
        }
        todo.truncate(budget.max(1));
        let origin = self.origin;
        let asks: Vec<(i32, i32, bool)> = todo
            .into_iter()
            .map(|(_, cx, cz)| {
                let shallow = is_shallow_for(cx, cz, points, rides_only, origin);
                if shallow {
                    self.asked_shallow += 1;
                } else {
                    self.asked_whole += 1;
                }
                (cx, cz, shallow)
            })
            .collect();
        let added = self.build_now(&asks, tick);
        if self.columns.len() > self.max_columns {
            if let Some(&p0) = points.first() {
                let (fcx, fcz) = self.col_coords(p0.x, p0.z);
                self.evict_if_over_cap(fcx, fcz);
            }
        }
        (added, removed)
    }

    /// Update solver dormancy (`farSince` / `wokenAt`, `voxel-world.ts:2646-2656`):
    /// - A column past `physics_radius + margin` (and unpinned) records `far_since = tick` and becomes
    ///   `dormant` once `tick - far_since > 240` (4 s at 60 Hz) unless woken within the last 600 ticks.
    /// - A dormant column within `physics_radius` or pinned wakes immediately (`woken_at = tick`).
    /// Returns `(woken_keys, slept_keys)`.
    pub fn update_physics_region(
        &mut self,
        points: &[DVec3],
        pins: &FxHashSet<(i32, i32)>,
        tick: u64,
    ) -> (Vec<(i32, i32)>, Vec<(i32, i32)>) {
        let mut woken = Vec::new();
        let mut slept = Vec::new();
        let pr = self.physics_radius;
        let pr_margin = pr + self.margin;
        let origin = self.origin;
        for (&key, col) in self.columns.iter_mut() {
            let x0 = origin.x + col.cx as f64 * COL_SIZE_M;
            let z0 = origin.z + col.cz as f64 * COL_SIZE_M;
            let mut d = f64::INFINITY;
            for &p in points {
                let dx = (x0 - p.x).max(0.0).max(p.x - x0 - COL_SIZE_M);
                let dz = (z0 - p.z).max(0.0).max(p.z - z0 - COL_SIZE_M);
                d = d.min(hypot2(dx, dz));
            }
            let pinned = pins.contains(&key);
            if d <= pr_margin || pinned {
                col.far_since = None;
            } else if col.far_since.is_none() {
                col.far_since = Some(tick);
            }
            if col.dormant && (d <= pr || pinned) {
                col.dormant = false;
                col.woken_at = Some(tick);
                woken.push(key);
            } else if !col.dormant {
                if let Some(fs) = col.far_since {
                    let grace = col
                        .woken_at
                        .is_some_and(|wa| (wa as i64) > (tick as i64) - 600);
                    if tick.saturating_sub(fs) > 240 && !grace {
                        col.dormant = true;
                        slept.push(key);
                    }
                }
            }
        }
        (woken, slept)
    }

    /// Stream level-0 columns around a single `focus`: delegates to [`Self::update_stream`] with
    /// simulated clock `tick * 1000 / 60`. Returns the columns taken in.
    pub fn stream_around(&mut self, focus: DVec3, tick: u64, budget: usize) -> usize {
        self.clock_ms = (tick as f64) * (1000.0 / 60.0);
        let empty = FxHashSet::default();
        self.update_stream(&[focus], &empty, None, None, tick, budget).0
    }

    /// Load the columns around `focus` now (up to `budget` of them), waiting for them: the first load of a world, a bench's.
    /// With its threads, asked of them all and waited for; without them, made in parallel here.
    pub fn preload_around(&mut self, focus: DVec3, tick: u64, budget: usize) -> usize {
        self.clock_ms = (tick as f64) * (1000.0 / 60.0);
        if self.job_ro.is_none() && !self.flat_ground {
            return 0;
        }
        let radius = self.effective_radius();
        let sq = self.square(focus, radius);
        // Unload columns outside square+8 (or > 4 s beyond square+2), matching `update_stream`.
        let now = self.clock_ms;
        let mut gone = Vec::new();
        for (&key, col) in self.columns.iter_mut() {
            if sq.contains(key.0, key.1, 2) {
                col.left_at = None;
            } else if !sq.contains(key.0, key.1, 8) || (now - *col.left_at.get_or_insert(now)) > 4000.0 {
                gone.push(key);
            }
        }
        for key in gone {
            self.unload_column(key);
        }

        let mut missing: Vec<(f64, i32, i32)> = Vec::new();
        for cz in sq.z0..sq.z0 + sq.n {
            for cx in sq.x0..sq.x0 + sq.n {
                let key = (cx, cz);
                if let Some(col) = self.columns.get_mut(&key) {
                    col.last_touch_tick = tick;
                    continue;
                }
                if !self.job_ro.as_ref().is_none_or(|j| j.in_extent(cx, cz)) {
                    continue;
                }
                #[cfg(not(target_arch = "wasm32"))]
                if self.pool.as_ref().is_some_and(|p| p.waiting.contains(&key)) {
                    continue;
                }
                let d = self.distance_to_col(cx, cz, focus);
                missing.push((d, cx, cz));
            }
        }
        missing.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
        missing.truncate(budget.max(1));

        let (fcx, fcz) = self.col_coords(focus.x, focus.z);
        #[cfg(not(target_arch = "wasm32"))]
        if self.pool.is_some() {
            self.last_want.clear();
            let mut count = 0;
            let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
            let legacy = self.legacy_craters_vec();
            for &(_, cx, cz) in &missing {
                let (copy, copy_back) = match self.take_copy((cx, cz), false) {
                    Some((c, back)) => {
                        self.copied_count += 1;
                        (Some(c), back)
                    }
                    None => (None, false),
                };
                let edits = self.edits_for((cx, cz));
                self.pool.as_mut().unwrap().ask(
                    cx,
                    cz,
                    false,
                    &legacy,
                    &self.crater_field.list,
                    copy,
                    copy_back,
                    sd,
                    sf,
                    sw,
                    edits,
                    self.mirror_draws_craters,
                );
            }
            while let Some(m) = self.pool.as_mut().and_then(|p| p.wait()) {
                count += usize::from(self.take_made(m, tick));
            }
            self.evict_if_over_cap(fcx, fcz);
            return count;
        }
        if missing.is_empty() {
            return 0;
        }
        let asks: Vec<(i32, i32, bool)> = missing.into_iter().map(|(_, cx, cz)| (cx, cz, false)).collect();
        let count = self.build_now(&asks, tick);
        self.evict_if_over_cap(fcx, fcz);
        count
    }

    /// Make the columns of `list` (`(cx, cz, shallow)`) here, in parallel (a job per thread, the reliefs' parts given).
    fn build_now(&mut self, list: &[(i32, i32, bool)], tick: u64) -> usize {
        let asks: Vec<(i32, i32, bool, Option<(Arc<ColumnCopy>, bool)>)> = list
            .iter()
            .map(|&(cx, cz, shallow)| {
                let c = self.take_copy((cx, cz), shallow);
                if c.is_some() {
                    self.copied_count += 1;
                }
                (cx, cz, shallow, c)
            })
            .collect();
        let gen_cfg = self.gen_cfg.as_ref();
        let palette_ref = &*self.palette;
        let legacy_craters = self.legacy_craters_vec();
        let oracle_craters_ref = &self.crater_field;
        let parts = &self.parts;
        let snow_ref = &self.snow;
        let snow_was = self.snow_was;
        let origin = self.origin;
        let ground = |job: &mut Option<TerrainChunkJob>,
                      (cx, cz, shallow, copy): &(i32, i32, bool, Option<(Arc<ColumnCopy>, bool)>)| match copy {
            Some((c, back)) => Self::column_from_copy(
                c,
                origin,
                palette_ref,
                *cx,
                *cz,
                &legacy_craters,
                oracle_craters_ref,
                *back,
                tick,
            ),
            None => Self::build_column_with_job(
                job.as_mut(),
                origin,
                palette_ref,
                *cx,
                *cz,
                *shallow,
                &legacy_craters,
                tick,
            ),
        };
        // (its plants with it, as the column threads make them: placed in the step, a hundred columns' took a tenth of a second)
        let grows = gen_cfg.is_some_and(|c| c.spec.scatter.as_deref().is_some_and(|s| !s.is_empty()));
        type Built = (TerrainColumn, Option<Vec<ScatterInstance>>);
        let stored = &self.stored;
        let make = |job: &mut Option<TerrainChunkJob>, ask: &(i32, i32, bool, Option<(Arc<ColumnCopy>, bool)>)| -> Built {
            let mut col = ground(job, ask);
            if let Some(e) = stored.get(&(ask.0, ask.1)) {
                col.put_edits(e, job.as_mut(), &legacy_craters, palette_ref);
            }
            (col, job.as_mut().filter(|_| grows).map(|j| j.instances(ask.0, ask.1, None)))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let built: Vec<Built> = if asks.len() <= 1 {
            let mut job = self.sync_job.take().or_else(|| {
                gen_cfg.map(|c| Self::new_job(c, palette_ref, parts, snow_ref, snow_was, oracle_craters_ref))
            });
            if let Some(ref mut j) = job {
                Self::sync_job_craters(j, oracle_craters_ref, palette_ref);
            }
            let built = asks.iter().map(|a| make(&mut job, a)).collect();
            self.sync_job = job;
            built
        } else {
            use rayon::prelude::*;
            asks.par_iter()
                .map_init(
                    || gen_cfg.map(|c| Self::new_job(c, palette_ref, parts, snow_ref, snow_was, oracle_craters_ref)),
                    make,
                )
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let built: Vec<Built> = {
            let mut job = self.sync_job.take().or_else(|| {
                gen_cfg.map(|c| Self::new_job(c, palette_ref, parts, snow_ref, snow_was, oracle_craters_ref))
            });
            if let Some(ref mut j) = job {
                Self::sync_job_craters(j, oracle_craters_ref, palette_ref);
            }
            let built = asks.iter().map(|a| make(&mut job, a)).collect();
            self.sync_job = job;
            built
        };
        let n_legacy = self.craters.len();
        let n_oracle = self.crater_field.len();
        let mut count = 0;
        for (col, plants) in built {
            let key = (col.cx, col.cz);
            let edits = self.stored.get(&key).map(|e| e.revision);
            if self.integrate(col, MadeWith { craters: n_legacy, oracle_craters: n_oracle, edits, craters_drawn: false }, tick) {
                count += 1;
                self.placed.extend(plants.map(|list| (key, list)));
            }
        }
        count
    }

    /// Ensure column `(cx, cz)` is loaded immediately (whole, for edits, craters, imprints).
    pub fn ensure_column(&mut self, cx: i32, cz: i32, tick: u64) -> &mut TerrainColumn {
        let key = (cx, cz);
        if !self.columns.contains_key(&key) && !self.take_if_made(key, tick) {
            let mut job = self.sync_job.take().or_else(|| {
                self.gen_cfg.as_ref().map(|c| {
                    Self::new_job(c, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
                })
            });
            if let Some(ref mut j) = job {
                Self::sync_job_craters(j, &self.crater_field, &self.palette);
            }
            let legacy = self.legacy_craters_vec();
            let mut col = match self.take_copy(key, false) {
                Some((c, back)) => {
                    self.copied_count += 1;
                    Self::column_from_copy(&c, self.origin, &self.palette, cx, cz, &legacy, &self.crater_field, back, tick)
                }
                None => Self::build_column_with_job(
                    job.as_mut(),
                    self.origin,
                    &self.palette,
                    cx,
                    cz,
                    false,
                    &legacy,
                    tick,
                ),
            };
            if col.mass == 0.0 && col.volume.solid_count > 0 {
                col.mass = column_mass(&col.volume, &self.palette);
            }
            if let Some(e) = self.stored.remove(&key) {
                self.put_in_step += e.bricks.len() as u64;
                col.put_edits(&e, job.as_mut(), &legacy, &self.palette);
            }
            self.sync_job = job;
            self.dirty_columns.insert(key);
            self.columns.insert(key, col);
            self.arrived.push(key);
            self.generated_count += 1;
            self.made_at_once += 1;
            self.static_keys.insert(key);
        }
        let col = self.columns.get_mut(&key).unwrap();
        col.last_touch_tick = tick;
        col
    }

    /// [`Self::ensure_column`] of each of `keys`, those missing made side by side: a blast at the edge of what is loaded made a hundred
    /// of them one after the other, half its time.
    pub fn ensure_columns(&mut self, keys: &[(i32, i32)], tick: u64) {
        let mut missing: Vec<(i32, i32, bool)> = keys.iter().filter(|k| !self.columns.contains_key(k)).map(|k| (k.0, k.1, false)).collect();
        missing.retain(|k| !self.take_if_made((k.0, k.1), tick));
        if missing.len() > 3 && self.gen_cfg.is_some() {
            self.made_at_once += self.build_now(&missing, tick) as u64;
        }
        for &(cx, cz, _) in &missing {
            self.ensure_column(cx, cz, tick);
        }
    }

    /// `f` over the loaded columns `keys`, on several threads when there are several and `cells`, what it reads in all, are many; what it answers in the order of `keys`.
    pub(crate) fn each_column<R: Send>(&mut self, keys: &[(i32, i32)], cells: f64, f: impl Fn(&mut TerrainColumn) -> R + Sync) -> Vec<R> {
        // (a small cut's one after the other: every loaded column is not gone through to find them, nor the threads waited for, which cost it many times its own work where others use them)
        if keys.len() <= 3 || cells < SHARED_CELLS {
            return keys.iter().map(|k| f(self.columns.get_mut(k).expect("every column asked for is loaded"))).collect();
        }
        let rank: FxHashMap<(i32, i32), usize> = keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let mut cols: Vec<(usize, &mut TerrainColumn)> = self.columns.iter_mut().filter_map(|(k, c)| rank.get(k).map(|&i| (i, c))).collect();
        cols.sort_unstable_by_key(|c| c.0);
        assert_eq!(cols.len(), keys.len(), "every column asked for is loaded, once");
        // (rayon on the native targets only: the core crates build for wasm32)
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            cols.into_par_iter().with_max_len(1).map(|(_, c)| f(c)).collect()
        }
        #[cfg(target_arch = "wasm32")]
        cols.into_iter().map(|(_, c)| f(c)).collect()
    }

    /// Unload a single column (`terrain.ts:unload`), keeping its edits, its generated copy and its render backlog, recording it in `left`
    /// and `static_keys`. Returns `true` if the column was loaded.
    pub fn unload_column(&mut self, key: (i32, i32)) -> bool {
        let Some(mut col) = self.columns.remove(&key) else {
            return false;
        };
        self.left.push(key);
        self.placed.remove(&key);
        column_render_edits(&mut col, &mut self.render_backlog);
        if self.net_feed {
            column_net_edits(key, &mut col, &mut self.net_backlog);
        }
        // (its edits kept: as generated when it came again, the ground dug or blasted there was whole for the physics, and the renderer,
        // which draws it dug, was never told of what the next blast took)
        if let Some(e) = col.edits(&self.crater_field) {
            self.stored.insert(key, Arc::new(e));
        }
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
            .filter(|(_, c)| !c.edited && c.carving == 0)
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

    /// The terrain's floor (m): its origin less its blocks below (`blocks.below`), nothing under it; `None` without a terrain.
    pub fn floor_y(&self) -> Option<f64> {
        let below = self.gen_cfg.as_ref()?.spec.blocks.as_ref().and_then(|b| b.below).unwrap_or(0).max(0);
        let floor = -((below + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK);
        Some(self.origin.y + floor as f64 * VOXEL_SIZE_M)
    }

    /// Build an oracle [`Crater`] from world point `point`, `radius_m`, `energy`, and optional `shape`
    /// (`TerrainField.announceCrater`).
    pub fn announce_crater(
        &self,
        point: DVec3,
        radius_m: f64,
        energy: f64,
        shape: Option<&CraterShape>,
    ) -> Crater {
        make_crater(
            [
                (point.x - self.origin.x) / VOXEL_SIZE_M,
                (point.y - self.origin.y) / VOXEL_SIZE_M,
                (point.z - self.origin.z) / VOXEL_SIZE_M,
            ],
            radius_m * 100.0,
            energy,
            shape,
        )
    }

    /// Register a previously announced oracle [`Crater`] into `self.crater_field` (`TerrainField.addMade`).
    pub fn add_made_crater(&mut self, c: Crater) -> usize {
        let s = c.as_slice();
        let center = DVec3::new(
            self.origin.x + s[0] * VOXEL_SIZE_M,
            self.origin.y + s[1] * VOXEL_SIZE_M,
            self.origin.z + s[2] * VOXEL_SIZE_M,
        );
        let radius_m = s[3] * VOXEL_SIZE_M;
        let idx = self.crater_field.add(c.clone(), &self.palette);
        self.craters.push(CraterRecord {
            center,
            radius_m,
            depth_m: radius_m,
            aspect: 1.0,
            dir_rad: 0.0,
            seed: idx as u32,
        });
        self.crater_is_oracle.push(true);
        if let Some(ref mut job) = self.sync_job {
            Self::sync_job_craters(job, &self.crater_field, &self.palette);
        }
        idx
    }

    /// Announce and add an oracle terrain crater in one call (`TerrainField.addCrater`).
    pub fn add_oracle_crater(
        &mut self,
        point: DVec3,
        radius_m: f64,
        energy: f64,
        shape: Option<&CraterShape>,
    ) -> usize {
        let c = self.announce_crater(point, radius_m, energy, shape);
        self.add_made_crater(c)
    }

    /// Carve a newly added oracle crater `crater_index` into all touched loaded columns (and deepen any
    /// touched shallow column in place first).
    /// - When `use_pool` is true, the columns are carved side by side via `rayon`, each through the batched pipeline
    ///   (`craterStepPool`: `carve_bricks`, `brick_sum` verification, face scan).
    /// - When `use_pool` is false, one after the other via `crater_here`: the same cells.
    /// Returns `(total_removed_cells, per_column_surface_seeds)`.
    #[allow(clippy::too_many_arguments)]
    pub fn carve_oracle_blast(
        &mut self,
        crater_index: usize,
        use_pool: bool,
        mut sample: Option<&mut CellSample>,
        mut loose: Option<&mut crate::loose::LooseThrow>,
        mut taken: Option<&mut Vec<glam::IVec3>>,
    ) -> (u64, Vec<((i32, i32), [i32; 3])>) {
        let c = self.crater_field.list[crater_index].clone();
        let s = c.as_slice();
        let center = DVec3::new(
            self.origin.x + s[0] * VOXEL_SIZE_M,
            self.origin.y + s[1] * VOXEL_SIZE_M,
            self.origin.z + s[2] * VOXEL_SIZE_M,
        );
        let reach_m = reach_of(&c, &self.palette) * VOXEL_SIZE_M + 0.02;
        let (cx0, cz0) = self.col_coords(center.x - reach_m, center.z - reach_m);
        let (cx1, cz1) = self.col_coords(center.x + reach_m, center.z + reach_m);

        // Deepen any shallow loaded column touched from below by this crater before carving.
        let mut keys: Vec<(i32, i32)> = Vec::new();
        let mut to_deepen: Vec<(i32, i32)> = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let key = (cx, cz);
                let Some(col) = self.columns.get(&key) else { continue };
                let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
                let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
                let y0 = col.world_origin().y;
                let y1 = y0 + col.volume.dims.y as f64 * VOXEL_SIZE_M;
                let dx = (x0 - center.x).max(0.0).max(center.x - x0 - COL_SIZE_M);
                let dy = (y0 - center.y).max(0.0).max(center.y - y1);
                let dz = (z0 - center.z).max(0.0).max(center.z - z0 - COL_SIZE_M);
                if dx * dx + dy * dy + dz * dz <= reach_m * reach_m {
                    keys.push(key);
                }
                if col.shallow && self.crater_touches_under_shallow(col) {
                    to_deepen.push(key);
                }
            }
        }
        for key in to_deepen {
            self.deepen_column(key, false);
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        if keys.is_empty() {
            return (0, Vec::new());
        }

        // Build per-column CraterJobs and increment `carving` on each column.
        let mut jobs: Vec<(u64, CraterJob)> = Vec::with_capacity(keys.len());
        for &key in &keys {
            if let Some(col) = self.columns.get_mut(&key) {
                col.carving += 1;
                let job_id = self.crater_job_seq;
                self.crater_job_seq += 1;
                jobs.push((job_id, CraterJob::new(col, &self.crater_field, crater_index, true)));
            }
        }

        // (each column on its own, side by side: its walls carved, its bricks written, its surface looked at. By rayon and not by the
        // threads that make the columns: a blast waited there behind the columns asked before it)
        let (craters, palette) = (&self.crater_field, &*self.palette);
        let carve = |job: &mut CraterJob, col: &mut TerrainColumn| {
            if !use_pool {
                job.crater_here(col, craters, palette, f64::INFINITY);
                return;
            }
            let mut tasks: Vec<(u64, tp_scene::CarveTask)> = Vec::new();
            job.crater_step_with(col, craters, palette, f64::INFINITY, |batch, task| tasks.push((batch, task)));
            for (batch, task) in tasks {
                job.deliver_batch(batch, Some(tp_scene::carve_bricks(task, palette)));
            }
            job.crater_step_with(col, craters, palette, f64::INFINITY, |_, _| {});
            debug_assert!(job.done, "column {:?} carved whole", job.col_key);
        };
        let rank: FxHashMap<(i32, i32), usize> = jobs.iter().enumerate().map(|(i, j)| (j.1.col_key, i)).collect();
        let mut cols: Vec<(usize, &mut TerrainColumn)> = self.columns.iter_mut().filter_map(|(k, c)| rank.get(k).map(|&i| (i, c))).collect();
        cols.sort_unstable_by_key(|c| c.0);
        debug_assert_eq!(jobs.len(), cols.len(), "each job its column, loaded");
        // (rayon on the native targets only: the core crates build for wasm32)
        #[cfg(not(target_arch = "wasm32"))]
        let side_by_side = use_pool && jobs.len() > 3;
        #[cfg(target_arch = "wasm32")]
        let side_by_side = false;
        if side_by_side {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                jobs.par_iter_mut().zip(cols).with_max_len(1).for_each(|((_, job), (_, col))| carve(job, col));
            }
        } else {
            for ((_, job), (_, col)) in jobs.iter_mut().zip(cols) {
                carve(job, col);
            }
        }

        let mut total_removed = 0u64;
        let mut all_surface = Vec::new();
        for (_, job) in jobs {
            let key = job.col_key;
            if let Some(col) = self.columns.get_mut(&key) {
                col.carving = col.carving.saturating_sub(1);
                if job.removed.count > 0 {
                    let origin = col.world_origin();
                    job.removed.feed_effects(origin, sample.as_deref_mut(), loose.as_deref_mut());
                    if let Some(ref mut tk) = taken {
                        let (bx, by, bz) = (col.cx * COL_SIDE, col.y_min_cm, col.cz * COL_SIDE);
                        tk.extend(job.surface.iter().map(|&[x, y, z]| glam::IVec3::new(bx + x, by + y, bz + z)));
                    }
                    self.dirty_columns.insert(key);
                    self.static_keys.insert(key);
                }
            }
            total_removed += job.removed.count;
            for pt in job.surface {
                all_surface.push((key, pt));
            }
        }
        (total_removed, all_surface)
    }

    /// Start a spread (multi-tick, side-by-side column) oracle blast (`applyCommand(..., { spread: true })`),
    /// advanced incrementally by [`Self::step_blasts`]. Returns the crater index.
    pub fn start_oracle_blast(
        &mut self,
        point: DVec3,
        radius_m: f64,
        energy: f64,
        shape: Option<&CraterShape>,
    ) -> usize {
        let crater_index = self.add_oracle_crater(point, radius_m, energy, shape);
        let c = self.crater_field.list[crater_index].clone();
        let reach_m = reach_of(&c, &self.palette) * VOXEL_SIZE_M + 0.02;
        let (cx0, cz0) = self.col_coords(point.x - reach_m, point.z - reach_m);
        let (cx1, cz1) = self.col_coords(point.x + reach_m, point.z + reach_m);

        let mut keys = Vec::new();
        let mut to_deepen = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let key = (cx, cz);
                let Some(col) = self.columns.get(&key) else { continue };
                let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
                let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
                let y0 = col.world_origin().y;
                let y1 = y0 + col.volume.dims.y as f64 * VOXEL_SIZE_M;
                let dx = (x0 - point.x).max(0.0).max(point.x - x0 - COL_SIZE_M);
                let dy = (y0 - point.y).max(0.0).max(point.y - y1);
                let dz = (z0 - point.z).max(0.0).max(point.z - z0 - COL_SIZE_M);
                if dx * dx + dy * dy + dz * dz <= reach_m * reach_m {
                    keys.push(key);
                }
                if col.shallow && self.crater_touches_under_shallow(col) {
                    to_deepen.push(key);
                }
            }
        }
        for key in to_deepen {
            self.deepen_column(key, false);
            if !keys.contains(&key) {
                keys.push(key);
            }
        }

        let blast_id = self.crater_job_seq;
        self.crater_job_seq += 1;
        let mut jobs = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(col) = self.columns.get_mut(&key) {
                col.carving += 1;
                jobs.push(CraterJob::new(col, &self.crater_field, crater_index, true));
            }
        }
        self.active_blasts.push_back(ActiveBlast {
            id: blast_id,
            crater_index,
            jobs,
            count: 0,
            surface: Vec::new(),
            done: false,
        });
        crater_index
    }

    /// Advance active spread blasts for up to `budget_ms`, carving all columns of a blast
    /// side-by-side (`voxel-world.ts:stepBlasts`). Returns completed blasts.
    pub fn step_blasts(&mut self, budget_ms: f64) -> Vec<ActiveBlast> {
        let start = Instant::now();
        let mut finished_blasts = Vec::new();

        // Drain any arrived worker carve replies into our buffer first.
        #[cfg(not(target_arch = "wasm32"))]
        while let Some(rep) = self.pool.as_mut().and_then(|p| p.take_carved()) {
            self.pending_carve_replies.push_back(rep);
        }

        while let Some(mut blast) = self.active_blasts.pop_front() {
            // Deliver any replies addressed to this blast's jobs (`job_id = (blast.id << 16) | job_col_index`).
            #[cfg(not(target_arch = "wasm32"))]
            if !self.pending_carve_replies.is_empty() {
                let mut keep = VecDeque::new();
                while let Some(rep) = self.pending_carve_replies.pop_front() {
                    let b_id = rep.job_id >> 16;
                    let col_i = (rep.job_id & 0xFFFF) as usize;
                    if b_id == blast.id {
                        if let Some(job) = blast.jobs.get_mut(col_i) {
                            job.deliver_batch(rep.batch_id, rep.result);
                        }
                    } else {
                        keep.push_back(rep);
                    }
                }
                self.pending_carve_replies = keep;
            }

            // Two passes matching `voxel-world.ts:3863`:
            // Pass 0: columns whose wall is NOT all sent yet (dispatch side-by-side to workers first!).
            // Pass 1: all active columns (harvest replies & finalize).
            let mut out_of_time = false;
            for pass in 0..2 {
                for (j_idx, job) in blast.jobs.iter_mut().enumerate() {
                    if job.done {
                        continue;
                    }
                    if pass == 0 && job.all_sent() {
                        continue;
                    }
                    let left = budget_ms - start.elapsed().as_secs_f64() * 1000.0;
                    if budget_ms.is_finite() && left <= 0.0 {
                        out_of_time = true;
                        break;
                    }
                    let key = job.col_key;
                    let Some(col) = self.columns.get_mut(&key) else {
                        job.done = true;
                        continue;
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    let done = if let Some(ref mut pool) = self.pool {
                        let job_id = (blast.id << 16) | (j_idx as u64 & 0xFFFF);
                        job.crater_step_with(col, &self.crater_field, &self.palette, left, |batch_id, task| {
                            pool.ask_carve(job_id, batch_id, task);
                        })
                    } else {
                        job.crater_here(col, &self.crater_field, &self.palette, left)
                    };
                    #[cfg(target_arch = "wasm32")]
                    let done = {
                        let _ = j_idx;
                        job.crater_here(col, &self.crater_field, &self.palette, left)
                    };
                    if done {
                        col.carving = col.carving.saturating_sub(1);
                        blast.count += job.removed.count;
                        for pt in std::mem::take(&mut job.surface) {
                            blast.surface.push((key, pt));
                        }
                        if job.removed.count > 0 {
                            self.dirty_columns.insert(key);
                            self.static_keys.insert(key);
                        }
                    }
                }
                if out_of_time {
                    break;
                }
            }

            if blast.jobs.iter().all(|j| j.done) {
                blast.done = true;
                finished_blasts.push(blast);
            } else {
                self.active_blasts.push_front(blast);
                break;
            }
        }
        finished_blasts
    }

    pub fn apply_crater(&mut self, crater: CraterRecord, tick: u64) -> u64 {
        self.apply_crater_sampled(crater, tick, None, None, None)
    }

    /// Legacy bowl crater (used by `column_pool.rs` tests and direct `CraterRecord` callers).
    pub fn apply_crater_sampled(
        &mut self,
        crater: CraterRecord,
        tick: u64,
        mut sample: Option<&mut CellSample>,
        mut loose: Option<&mut crate::loose::LooseThrow>,
        mut taken: Option<&mut Vec<glam::IVec3>>,
    ) -> u64 {
        self.craters.push(crater);
        self.crater_is_oracle.push(false);
        let reach = crater.radius_m * crater.aspect.max(1.0) + 0.5;
        let (cx0, cz0) = self.col_coords(crater.center.x - reach, crater.center.z - reach);
        let (cx1, cz1) = self.col_coords(crater.center.x + reach, crater.center.z + reach);
        let mut removed = 0u64;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let col = self.ensure_column(cx, cz, tick);
                let n = apply_crater_to_column(
                    col,
                    &crater,
                    sample.as_deref_mut(),
                    loose.as_deref_mut(),
                    taken.as_deref_mut(),
                );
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

    /// The columns the steps grew since the last call, for who keeps a place in them by its brick (the undo log).
    pub fn take_grown_columns(&mut self) -> Vec<GrownColumn> {
        std::mem::take(&mut self.grown_columns)
    }

    /// Columns grow where a command reaches (`terrain.ts:fit`).
    pub fn fit(&mut self, shape: FitShape, up: bool, tick: u64) -> Vec<GrownColumn> {
        let Some(below) = self.gen_cfg.as_ref().map(|c| {
            c.spec.blocks.as_ref().and_then(|b| b.below).unwrap_or(0).max(0)
        }) else {
            return Vec::new();
        };
        let floor = -((below + COL_BLOCK - 1) / COL_BLOCK * COL_BLOCK);
        let (lo, hi) = shape.bounds();
        let (cx0, cz0) = self.col_coords(lo.x, lo.z);
        let (cx1, cz1) = self.col_coords(hi.x, hi.z);

        let mut met: Vec<((i32, i32), (f64, f64))> = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let x0 = self.origin.x + cx as f64 * COL_SIZE_M;
                let z0 = self.origin.z + cz as f64 * COL_SIZE_M;
                met.extend(shape.reach(x0, x0 + COL_SIZE_M, z0, z0 + COL_SIZE_M).map(|y| ((cx, cz), y)));
            }
        }
        self.ensure_columns(&met.iter().map(|m| m.0).collect::<Vec<_>>(), tick);
        let mut plans: Vec<((i32, i32), i32, i32)> = Vec::new();
        {
            for ((cx, cz), (y_lo, y_hi)) in met {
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
        self.grow(plans)
    }

    /// Columns grown to the bases and tops planned (voxels from the terrain's origin), the layers they gain generated, their own bricks
    /// kept (`terrain.ts:reshape`, `regrown`). Those of one matter are filled without a job; a few others are made by the step's own, one after the
    /// other, more of them side by side by jobs kept for it.
    fn grow(&mut self, plans: Vec<((i32, i32), i32, i32)>) -> Vec<GrownColumn> {
        let mut out = Vec::new();
        if plans.is_empty() {
            return out;
        }

        let legacy_craters = self.legacy_craters_vec();
        let origin = self.origin;
        let parts_of = |job: &mut TerrainChunkJob, plan: &((i32, i32), i32, i32), old| gained_layers(job, &legacy_craters, origin, *plan, old);
        let of_one = |&(key, lo, hi): &((i32, i32), i32, i32), (base, top, under): (i32, i32, Option<(i32, u8)>)| -> Option<Gained> {
            let one = |y0: i32, h: i32| layers_of_one(&self.crater_field, &legacy_craters, origin, key, (y0, h), under);
            let below = if lo < base { Some(one(lo, base - lo)?) } else { None };
            let over = if hi > top { Some(one(top, hi - top)?) } else { None };
            Some((below, over))
        };
        let olds: Vec<(i32, i32, Option<(i32, u8)>)> = plans
            .iter()
            .map(|(k, _, _)| {
                self.columns
                    .get(k)
                    .map_or((0, 0, None), |c| (c.y_min_cm, c.y_min_cm + c.volume.dims.y, c.under))
            })
            .collect();
        let Some(cfg) = self.gen_cfg.as_ref() else { return out };
        let new_job = || Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field);
        let mut parts: Vec<Option<Gained>> = plans.iter().zip(&olds).map(|(plan, old)| of_one(plan, *old)).collect();
        let left: Vec<usize> = (0..plans.len()).filter(|&i| parts[i].is_none()).collect();
        let mut jobs_made = 0;
        if !left.is_empty() && (left.len() <= 4 || cfg!(target_arch = "wasm32")) {
            let mut kept = self.sync_job.take();
            jobs_made = usize::from(kept.is_none());
            let job = kept.get_or_insert_with(new_job);
            Self::sync_job_craters(job, &self.crater_field, &self.palette);
            left.iter().for_each(|&i| parts[i] = Some(parts_of(job, &plans[i], olds[i])));
            self.sync_job = kept;
        } else if !left.is_empty() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                // (a column always by the same job: it has its relief if it grew before)
                let mut kept = std::mem::take(&mut self.grow_jobs);
                kept.resize_with(GROW_JOBS, || None);
                let mut shares: Vec<(Option<TerrainChunkJob>, Vec<usize>)> = kept.into_iter().map(|j| (j, Vec::new())).collect();
                for &i in &left {
                    let (x, z) = plans[i].0;
                    shares[(x + 3 * z).rem_euclid(GROW_JOBS as i32) as usize].1.push(i);
                }
                jobs_made = shares.iter().filter(|(job, of)| job.is_none() && !of.is_empty()).count();
                let made: Vec<Vec<(usize, Gained)>> = shares
                    .par_iter_mut()
                    .with_max_len(1)
                    .map(|(job, of)| {
                        if of.is_empty() {
                            return Vec::new();
                        }
                        let job = job.get_or_insert_with(new_job);
                        Self::sync_job_craters(job, &self.crater_field, &self.palette);
                        of.iter().map(|&i| (i, parts_of(job, &plans[i], olds[i]))).collect()
                    })
                    .collect();
                made.into_iter().flatten().for_each(|(i, p)| parts[i] = Some(p));
                self.grow_jobs = shares.into_iter().map(|s| s.0).collect();
            }
        }
        self.grown_by_job += left.len() as u64;
        self.grow_jobs_made += jobs_made as u64;
        for ((key, new_lo, new_hi), part) in plans.into_iter().zip(parts) {
            let Some((under, over)) = part else { continue };
            let Some(col) = self.columns.get_mut(&key) else { continue };
            let revision_before = col.revision;
            let old_base = col.y_min_cm;
            if (new_lo < old_base && under.is_none()) || (new_hi > old_base + col.volume.dims.y && over.is_none()) {
                continue;
            }
            col.reshape(new_lo, new_hi - new_lo, under, over, &self.palette);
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
                let hi2 = (y_base + MAX_COLUMN)
                    .min(y_base + ((ly + 16.0) / COL_BLOCK as f64).ceil() as i32 * COL_BLOCK);
                if hi2 <= y_base + ny {
                    continue;
                }
                plans.push((key, y_base, hi2));
            }
        }
        if plans.is_empty() {
            return grown;
        }
        let legacy_craters = self.legacy_craters_vec();
        let mut job = self.sync_job.take().unwrap_or_else(|| {
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
        });
        Self::sync_job_craters(&mut job, &self.crater_field, &self.palette);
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
                let legacy_hit = legacy_craters.iter().any(|cr| {
                    let r = cr.radius_m * cr.aspect.max(1.0) * 1.27;
                    cr.center.y - cr.depth_m < top_m
                        && cr.center.x + r > x0
                        && cr.center.x - r < x0 + COL_SIZE_M
                        && cr.center.z + r > z0
                        && cr.center.z - r < z0 + COL_SIZE_M
                });
                if !legacy_hit {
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
                    net_written: FxHashSet::default(),
                    snow: None,
                    under: None,
                    copy: None,
                    shallow: false,
                    dormant: false,
                    far_since: None,
                    woken_at: None,
                    pinned_at: None,
                    left_at: None,
                    copy_back: false,
                    carving: 0,
                    mass: 0.0,
                    noted: 0,
                    came_back: None,
                };
                for cr in &legacy_craters {
                    apply_crater_to_column(&mut tmp, cr, None, None, None);
                }
                Arc::try_unwrap(tmp.volume).unwrap_or_else(|a| (*a).clone())
            });
            let Some(over) = over else { continue };
            if let Some(col) = self.columns.get_mut(&key) {
                let revision_before = col.revision;
                col.reshape(y_base, hi2 - y_base, None, Some(over), &self.palette);
                self.grown_columns.push(GrownColumn { key, layers_below: 0, revision_before, revision_after: col.revision });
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
            Self::new_job(cfg, &self.palette, &self.parts, &self.snow, self.snow_was, &self.crater_field)
        });
        Self::sync_job_craters(&mut job, &self.crater_field, &self.palette);
        job.snow_was = job.snow_was.max(self.snow_was);
        let res = job.snow_bricks(cx, cz, y_base, height).unwrap_or_default();
        self.sync_job = Some(job);
        res
    }

    /// Dispatch a `snow_bricks` job to the column worker pool (`ChunkPool.snowBricks`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn ask_snow_bricks(&mut self, cx: i32, cz: i32, y_base: i32, height: i32) -> bool {
        let (sd, sf, sw) = (self.snow.depth(), self.snow.floor(), self.snow_was);
        self.pool.as_mut().is_some_and(|p| {
            p.ask_snow_bricks(cx, cz, y_base, height, &self.crater_field.list, sd, sf, sw)
        })
    }

    /// Harvest one completed async `snow_bricks` job from the column worker pool.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn take_snow_bricks(&mut self) -> Option<SnowMade> {
        self.pool.as_mut().and_then(|p| p.take_snow())
    }

    /// Merge generated snow bricks into column `key` (`voxel-world.ts:mergeSnow`).
    pub fn merge_snow(
        &mut self,
        key: (i32, i32),
        bricks: &[(BrickKey, Box<[u8; BRICK_CELLS]>)],
    ) -> usize {
        let snow_matter = self.snow.matter();
        let depth_cm = (self.snow.depth() + 0.5).floor() as i32;
        let snow_floor = self.snow.floor();
        let snow_on_edits = self.snow_on_edits;
        let Some(col) = self.columns.get_mut(&key) else {
            return 0;
        };
        if snow_on_edits && !col.edited_bricks.is_empty() && snow_matter != 0 {
            return self.merge_snow_edited(key, bricks, snow_matter, depth_cm, snow_floor);
        }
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
            vol.dirty.remove(&bk);
            if edited {
                col.written.insert(bk);
                col.net_written.insert(bk);
            }
        }
        col.revision = col.revision.wrapping_add(1);
        self.dirty_columns.insert(key);
        self.static_keys.insert(key);
        count
    }

    /// Snow merge for interactive play when a column has edited bricks (dug holes, craters, mounds):
    /// unedited `(bx, bz)` sub-columns use the fast pristine snow bricks; edited `(bx, bz)` sub-columns
    /// strip stale/floating snow and lay snow onto the actual edited surface top (respecting `snow_floor`
    /// and steep walls) so dug holes accumulate snow on their real floor rather than forming a floating roof.
    fn merge_snow_edited(
        &mut self,
        key: (i32, i32),
        bricks: &[(BrickKey, Box<[u8; BRICK_CELLS]>)],
        snow_matter: u8,
        depth_cm: i32,
        snow_floor: f64,
    ) -> usize {
        let Some(col) = self.columns.get_mut(&key) else {
            return 0;
        };
        let mut edited_xz = [[false; 4]; 4];
        for bk in &col.edited_bricks {
            let bx = bk.bx() as usize;
            let bz = bk.bz() as usize;
            if bx < 4 && bz < 4 {
                edited_xz[bz][bx] = true;
            }
        }

        // Collect oracle snow thickness per (lx, lz) from generated snow bricks so natural snow drift is preserved.
        let mut gen_thick = [0i32; (COL_SIDE * COL_SIDE) as usize];
        for (bk, cells) in bricks {
            let bx = bk.bx() as usize;
            let bz = bk.bz() as usize;
            if bx >= 4 || bz >= 4 || !edited_xz[bz][bx] {
                continue;
            }
            let x0 = bx * 16;
            let z0 = bz * 16;
            for lz in 0..16 {
                for ly in 0..16 {
                    let row = ly * 16 + lz * 256;
                    for lx in 0..16 {
                        if cells[row + lx] == snow_matter {
                            gen_thick[(x0 + lx) + (COL_SIDE as usize) * (z0 + lz)] += 1;
                        }
                    }
                }
            }
        }

        let mut updates: Vec<(BrickKey, Box<[u8; BRICK_CELLS]>, bool)> = Vec::new();
        for (bk, cells) in bricks {
            let bx = bk.bx() as usize;
            let bz = bk.bz() as usize;
            if bx < 4 && bz < 4 && edited_xz[bz][bx] {
                continue;
            }
            let was = col.volume.brick_data(*bk);
            let mut out: Option<Box<[u8; BRICK_CELLS]>> = None;
            for i in 0..BRICK_CELLS {
                let a = was[i];
                let b = cells[i];
                if a != b && (a == snow_matter || b == snow_matter) {
                    out.get_or_insert_with(|| was.clone())[i] = b;
                }
            }
            if let Some(new_cells) = out {
                updates.push((*bk, new_cells, false));
            }
        }

        let dims_y = col.volume.dims.y;
        let ny_bricks = ((dims_y + 15) / 16).max(0) as u32;
        let y_min_cm = col.y_min_cm;
        let vol = Arc::make_mut(&mut col.volume);
        let mut count = 0usize;

        for (bk, new_cells, _) in updates {
            vol.replace_brick_cells(bk, new_cells, None);
            vol.dirty.remove(&bk);
            count += 1;
        }

        // For each edited 16x16 XZ brick column, find the actual non-snow top surface and lay snow onto it.
        let mut tops = [-1i32; (COL_SIDE * COL_SIDE) as usize];
        for bz in 0..4usize {
            for bx in 0..4usize {
                if !edited_xz[bz][bx] {
                    continue;
                }
                for lz in 0..16usize {
                    let z = (bz * 16 + lz) as i32;
                    for lx in 0..16usize {
                        let x = (bx * 16 + lx) as i32;
                        let mut top = -1i32;
                        let mut y = dims_y - 1;
                        while y >= 0 {
                            let bk = BrickKey::new(bx as u32, (y / 16) as u32, bz as u32);
                            if !vol.has_brick(bk) {
                                y = (y / 16) * 16 - 1;
                                continue;
                            }
                            let m = vol.get(x, y, z);
                            if m != 0 && m != snow_matter {
                                top = y + 1;
                                break;
                            }
                            y -= 1;
                        }
                        tops[x as usize + (COL_SIDE as usize) * z as usize] = top;
                    }
                }
            }
        }

        let mut modified_edited: FxHashSet<BrickKey> = FxHashSet::default();
        for bz in 0..4usize {
            for bx in 0..4usize {
                if !edited_xz[bz][bx] {
                    continue;
                }
                for lz in 0..16usize {
                    let z = (bz * 16 + lz) as i32;
                    for lx in 0..16usize {
                        let x = (bx * 16 + lx) as i32;
                        let idx = x as usize + (COL_SIDE as usize) * z as usize;
                        let top = tops[idx];

                        // Determine desired snow height on top of the actual edited surface.
                        let want_hi = if depth_cm > 0 && top > 0 && (y_min_cm + top) as f64 >= snow_floor {
                            // Skip near-vertical crater walls (slope > 2 voxels per cell).
                            let steep = |nx: i32, nz: i32| -> bool {
                                if nx < 0 || nx >= COL_SIDE || nz < 0 || nz >= COL_SIDE {
                                    return false;
                                }
                                let nt = tops[nx as usize + (COL_SIDE as usize) * nz as usize];
                                nt >= 0 && (nt - top).abs() > 2
                            };
                            if steep(x - 1, z) && steep(x + 1, z) || steep(x, z - 1) && steep(x, z + 1) {
                                top
                            } else {
                                let t = if gen_thick[idx] > 0 { gen_thick[idx] } else { depth_cm };
                                (top + t).min(dims_y)
                            }
                        } else {
                            top.max(0)
                        };

                        // Strip stale/floating snow above/around the edited surface and place snow on [top, want_hi).
                        for by in 0..ny_bricks {
                            let bk = BrickKey::new(bx as u32, by, bz as u32);
                            let y0 = (by * 16) as i32;
                            let y1 = (y0 + 16).min(dims_y);
                            let needs_snow = top > 0 && want_hi > top && y1 > top && y0 < want_hi;
                            if !needs_snow && !vol.has_brick(bk) {
                                continue;
                            }
                            for y in y0..y1 {
                                let cur = vol.get(x, y, z);
                                let want_snow_here = top > 0 && y >= top && y < want_hi;
                                if want_snow_here {
                                    if cur == 0 {
                                        vol.set(x, y, z, snow_matter);
                                        modified_edited.insert(bk);
                                    }
                                } else if cur == snow_matter {
                                    vol.set(x, y, z, 0);
                                    modified_edited.insert(bk);
                                }
                            }
                        }
                    }
                }
            }
        }

        for bk in &modified_edited {
            vol.dirty.remove(bk);
            col.written.insert(*bk);
            col.net_written.insert(*bk);
            col.edited_bricks.insert(*bk);
            count += 1;
        }
        if count > 0 {
            col.revision = col.revision.wrapping_add(1);
            self.dirty_columns.insert(key);
            self.static_keys.insert(key);
        }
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

    /// The bricks of the columns written since the renderer last took them (`TreeLod.editColumns`).
    pub fn take_render_edits(&mut self) -> Vec<([i32; 3], NodeContent)> {
        let mut out = std::mem::take(&mut self.render_backlog);
        for col in self.columns.values_mut() {
            column_render_edits(col, &mut out);
        }
        out
    }

    /// The columns loaded or written since the last call, as the static matter's view holds them, and those gone.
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

    /// Build a [`StaticTerrainView`] snapshot for [`tp_physics::StaticMatter::set_terrain`].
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
            if let Some(h) = j.top_at_world(wx, wz) {
                return h;
            }
            if let Some(ref cfg) = self.gen_cfg {
                return cfg.spec.origin[1];
            }
        }
        0.0
    }
}

/// A column's bricks written since the renderer took them, appended to `out` (coordinates in the terrain's frame).
/// A terrain brick as a server sends it (`tp-net`): its column, its place there (x and z of 0 to 3, its layer counted from the
/// terrain's origin, as a [`StoredBrick`]'s) and its runs.
#[derive(Debug, Clone, PartialEq)]
pub struct NetBrick {
    pub column: (i32, i32),
    pub at: [i32; 3],
    pub runs: Vec<u8>,
}

/// The edited bricks of `col` written since the network last took them, in runs.
fn column_net_edits(key: (i32, i32), col: &mut TerrainColumn, out: &mut Vec<NetBrick>) {
    if !col.volume.dirty.is_empty() {
        col.note_written();
    }
    if col.net_written.is_empty() {
        return;
    }
    let by0 = col.y_min_cm.div_euclid(16);
    let keys: Vec<BrickKey> = col.net_written.drain().collect();
    for k in keys {
        if !col.edited_bricks.contains(&k) {
            continue;
        }
        let [x, y, z] = k.coords();
        let runs = tp_voxel::encode_brick_vec(&col.volume.brick_data(k));
        out.push(NetBrick { column: key, at: [x as i32, by0 + y as i32, z as i32], runs });
    }
}

impl TerrainStream {
    /// The edited bricks written since the last call (`tp-net`'s journal), those of the columns that left since first. Only with
    /// [`Self::net_feed`].
    pub fn take_net_edits(&mut self) -> Vec<NetBrick> {
        let mut out = std::mem::take(&mut self.net_backlog);
        if !self.net_feed {
            return out;
        }
        for (&key, col) in self.columns.iter_mut() {
            column_net_edits(key, col, &mut out);
        }
        out
    }

    /// A server's edited bricks of column `key` put in this mirror: written in it when it is loaded (drawn, read by the static matter,
    /// its edits), else kept for when it comes ([`Self::stored`]) and drawn now.
    pub fn apply_remote_bricks(&mut self, key: (i32, i32), bricks: Vec<StoredBrick>) {
        if bricks.is_empty() {
            return;
        }
        // (a server's, loading its save: its clients get them too)
        if self.net_feed {
            self.net_backlog.extend(bricks.iter().map(|b| NetBrick { column: key, at: b.at, runs: b.runs.clone() }));
        }
        if self.columns.contains_key(&key) {
            self.put_bricks(key, &bricks, None, true);
            return;
        }
        for b in &bricks {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            tp_voxel::decode_brick_rle(&b.runs, &mut cells);
            let content = if cells.iter().all(|&c| c == cells[0]) {
                if cells[0] == 0 { NodeContent::Empty } else { NodeContent::Uniform(cells[0]) }
            } else {
                NodeContent::Detailed(cells)
            };
            self.render_backlog.push(([key.0 * 4 + b.at[0], b.at[1], key.1 * 4 + b.at[2]], content));
        }
        let stored = self.stored.entry(key).or_insert_with(|| Arc::new(StoredColumn { revision: 0, mark: 0, bricks: Vec::new(), base: None }));
        // (a thread that makes it has the edits it was asked with: `MadeWith::edits`)
        let stored = Arc::make_mut(stored);
        stored.revision += 1;
        stored.mark = stored.revision;
        for b in bricks {
            match stored.bricks.iter_mut().find(|s| s.at == b.at) {
                Some(s) => s.runs = b.runs,
                None => stored.bricks.push(b),
            }
        }
    }
}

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
            Some(b) => NodeContent::Detailed(b.cells.to_box()),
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

/// A uniform sample of `k` items of a stream whose length is not known (reservoir sampling, Li's algorithm L).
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
