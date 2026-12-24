//! Voxel-read static collision matter (`static-matter.ts`, Phase 28).
//!
//! Static terrain columns and static voxel objects stay outside Rapier's broadphase. Dynamic
//! bodies, walking characters, and vehicles read occupancy, outward normals, and rays directly
//! from canonical `SparseVolume` bricks (and generated heightfield relief for unloaded columns).
//!
//! Key preserved invariants:
//! - Spatial 4 m XZ grid (`GRID = 4.0`, `LARGE = 8`) for O(1) candidate lookup.
//! - Brick-level `carrying` & `brick_top` caches invalidated automatically on volume `revision`.
//! - Intact terrain slopes use **relief gradient normals** (`RELIEF_NEAR = 0.05`,
//!   `RELIEF_SPAN = 0.10`, `RELIEF_BEND = 0.025`) so ragdolls and crates sleep reliably on slopes.
//! - Thin sheets (< 4 cm across one axis) fall back to face normals aligned with approach `hint`.
//! - Empty bricks in loaded columns and air above `column_top` in unloaded columns are skipped
//!   whole during ray marching.
//! - What one goes through (a thicket's leaves, a bush whole) is out of `objects`, so it costs a walker nothing: it is kept apart, for the
//!   queries that ask for all there is ([`StaticCursor::prepare_whole`]).
//! - Thread-safe (`Sync`) read snapshots via per-query [`StaticCursor`] so `rayon` threads query
//!   static matter concurrently with zero mutex contention.

use std::sync::{Arc, Mutex, OnceLock};

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::{Key, new_key_type};
use tp_scene::TerrainChunkJob;
use tp_scene::procedural::DisplacedColumn;
use tp_voxel::{BRICK, BrickKey, CHUNK, Palette, SparseVolume, VOXEL};

new_key_type! {
    /// Generational integer handle for simulation objects (zero string lookups in hot loops).
    pub struct ObjectId;
}

/// Depth under intact relief top where relief gradient normals apply (metres).
pub const RELIEF_NEAR: f64 = 0.05;
/// Half-span of the relief gradient sample stencil (metres; 10 voxel steps on a 6° slope).
pub const RELIEF_SPAN: f64 = 0.10;
/// Maximum height deviation from the sample plane before falling back to voxel normals (metres).
pub const RELIEF_BEND: f64 = 0.025;

/// Column side length in voxels (`64`) and metres (`0.64 m`).
pub const COLUMN_VOXELS: i32 = CHUNK as i32;
pub const COLUMN_METRES: f64 = 0.64;

/// Density threshold (kg/m³) below which matter (`foliage` at 40 kg/m³) does not support rigid bodies.
pub const LIGHT_DENSITY: f64 = 100.0;

const GRID: f64 = 4.0;
const LARGE_CELLS: i32 = 8;

/// Contact sample inside static voxel matter.
#[derive(Debug, Clone, Copy)]
pub struct StaticContact {
    pub depth: f64,
    pub normal: DVec3,
    /// `None` for unloaded procedural terrain relief.
    pub object: Option<ObjectId>,
    pub is_column: bool,
    pub matter: u8,
}

/// First solid hit along a ray through static voxel matter.
#[derive(Debug, Clone, Copy)]
pub struct StaticRayHit {
    pub t: f64,
    pub normal: DVec3,
    pub object: Option<ObjectId>,
    pub is_column: bool,
    pub matter: u8,
}

/// One static non-column voxel object registered in [`StaticMatter`].
#[derive(Clone)]
pub struct StaticObjectEntry {
    pub id: ObjectId,
    pub position: DVec3,
    pub inv_rotation: DQuat,
    pub lo: DVec3,
    pub hi: DVec3,
    pub dims: [i32; 3],
    pub revision: u64,
    pub volume: Arc<SparseVolume>,
}

/// One loaded terrain column (`64×H×64` voxels) registered in [`StaticMatter`].
#[derive(Clone)]
pub struct StaticColumnEntry {
    pub id: ObjectId,
    pub cx: i32,
    pub cz: i32,
    pub position: DVec3,
    pub dims: [i32; 3],
    pub revision: u64,
    pub volume: Arc<SparseVolume>,
}

/// Optional terrain metadata for reading loaded columns and unloaded procedural relief.
pub struct StaticTerrainView {
    pub origin: DVec3,
    pub columns: FxHashMap<(i32, i32), StaticColumnEntry>,
    pub job: Option<Arc<TerrainChunkJob>>,
    /// Enable relief-gradient normals on intact terrain slopes (default `true`).
    pub relief_normals: bool,
    pub relief: ReliefRead,
}

impl Default for StaticTerrainView {
    fn default() -> Self {
        Self {
            origin: DVec3::ZERO,
            columns: FxHashMap::default(),
            job: None,
            relief_normals: true,
            relief: ReliefRead::default(),
        }
    }
}

/// The relief's heights, by columns of one cell, and what a displaced one holds, by cells, as they were read: a microsecond or more each, and a body that lies somewhere asks for the
/// same ones at each step. Where the terrain's columns are not loaded, all a contact reads is there. In parts, for threads that ask at once not to wait for each other.
#[derive(Default)]
pub struct ReliefRead {
    /// The height, and what a displaced column's cells share.
    heights: [Mutex<FxHashMap<[i32; 2], (Option<f64>, Option<DisplacedColumn>)>>; ReliefRead::PARTS],
    /// The cells of a displaced column between its bounds, 16 at a time up it, a bit each: those a body touches are over and under each other, and change as it moves.
    cells: [Mutex<FxHashMap<[i32; 3], u16>>; ReliefRead::PARTS],
}

impl ReliefRead {
    const PARTS: usize = 32;
    /// The cells kept in a part at most.
    const MOST: usize = 8192;

    /// What `kept` holds at `at`, read by `read` the first time.
    fn once<K: Copy + Eq + std::hash::Hash, T: Copy>(kept: &Mutex<FxHashMap<K, T>>, at: K, read: impl FnOnce() -> T) -> T {
        if let Some(known) = kept.lock().unwrap_or_else(|e| e.into_inner()).get(&at) {
            return *known;
        }
        // (its lock let go meanwhile)
        let told = read();
        let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() >= Self::MOST {
            kept.clear();
        }
        kept.insert(at, told);
        told
    }

    /// The part of a cell's column (squares of 8 cells a side: what one contact asks for is in one or two).
    fn part([x, _, z]: [i32; 3]) -> usize {
        ((x >> 3) + 11 * (z >> 3)).rem_euclid(Self::PARTS as i32) as usize
    }

    /// The relief's height at a place ([`TerrainChunkJob::height_at_world`]: its whole cell's), and what its cells share where it is displaced.
    fn height(&self, job: &TerrainChunkJob, x: f64, z: f64) -> (Option<f64>, Option<DisplacedColumn>) {
        let c = job.relief_cell(x, job.spec.origin[1], z);
        Self::once(&self.heights[Self::part(c)], [c[0], c[2]], || (job.height_at_world(x, z), job.displaced_column(x, z)))
    }

    /// Whether the relief holds a point, and the height down to which its column is empty ([`TerrainChunkJob::relief_probe`]).
    fn probe(&self, job: &TerrainChunkJob, p: DVec3) -> Option<(bool, f64)> {
        let (h, column) = self.height(job, p.x, p.z);
        let Some(column) = column else { return h.map(|h| (p.y < h, h)) };
        let c = job.relief_cell(p.x, p.y, p.z);
        // (over all its column may hold, or under it: told by its bounds, no cell worked out)
        let y = f64::from(c[1]);
        let (full, down) = column.told(y).unwrap_or_else(|| {
            let run = [c[0], c[1] >> 4, c[2]];
            let cells = Self::once(&self.cells[Self::part(c)], run, || job.displaced_cells(&column, run[1] << 4));
            (cells >> (c[1] & 15) & 1 != 0, y - 1.0)
        });
        Some((full, job.spec.origin[1] + down * VOXEL))
    }
}

/// Immutable per-tick snapshot of all static voxel matter (terrain columns + static objects).
///
/// Built/refreshed once per simulation tick and shared across `rayon` worker threads via `&self`.
pub struct StaticMatter {
    /// What stops what meets it: an object's cells, or the part of them, or the shape, that stands for it there.
    pub objects: Vec<StaticObjectEntry>,
    /// How many times all of them were read ([`Self::set_objects_and_whole`]).
    pub reads: u64,
    /// The objects one goes through, in part or whole, with all their cells ([`Self::set_objects_and_whole`]).
    whole: Vec<StaticObjectEntry>,
    /// Their ids, and where they are, worked out by the first query that asks for all matter.
    whole_ids: FxHashSet<ObjectId>,
    whole_index: OnceLock<GridIndex>,
    pub terrain: Option<StaticTerrainView>,
    /// Lookup table: `light_of[m] == 1` if material `m` is light (`density < 100`) or `bends`.
    pub light_of: [u8; 256],
    index: GridIndex,
    /// Precomputed per-brick highest solid local Y (`0..15`, or `-1` if empty) for loaded columns,
    /// keyed with column revision so unchanged columns are skipped on incremental updates.
    column_brick_tops: FxHashMap<(i32, i32), (u64, FxHashMap<u32, i8>)>,
}

/// Where a list of objects is.
#[derive(Default)]
struct GridIndex {
    /// Spatial 4 m XZ grid mapping packed `(gx, gz)` cell -> candidate object indices.
    cells: FxHashMap<i64, Vec<usize>>,
    /// Objects spanning >= `LARGE_CELLS` grid cells (tested in every query).
    large: Vec<usize>,
}

impl GridIndex {
    fn of(objects: &[StaticObjectEntry]) -> Self {
        let mut index = Self::default();
        for (i, o) in objects.iter().enumerate() {
            let x0 = (o.lo.x / GRID).floor() as i32;
            let z0 = (o.lo.z / GRID).floor() as i32;
            let x1 = (o.hi.x / GRID).floor() as i32;
            let z1 = (o.hi.z / GRID).floor() as i32;
            if x1 - x0 >= LARGE_CELLS || z1 - z0 >= LARGE_CELLS {
                index.large.push(i);
                continue;
            }
            for cz in z0..=z1 {
                for cx in x0..=x1 {
                    index.cells.entry(cell_key(cx, cz)).or_default().push(i);
                }
            }
        }
        index
    }

    /// The objects in the cells a box of x and z (m) reaches, each once, in their order.
    fn over(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<usize> {
        let cell = |v: f64| (v / GRID).floor() as i32;
        let mut found = self.large.clone();
        for cz in cell(lo[1])..=cell(hi[1]) {
            for cx in cell(lo[0])..=cell(hi[0]) {
                found.extend(self.cells.get(&cell_key(cx, cz)).into_iter().flatten());
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }
}

impl Default for StaticMatter {
    fn default() -> Self {
        Self::new(&Palette::new())
    }
}

#[inline]
fn cell_key(gx: i32, gz: i32) -> i64 {
    ((gx as i64) << 32) | ((gz as u32) as i64)
}

impl StaticMatter {
    pub fn new(palette: &Palette) -> Self {
        let mut s = Self {
            objects: Vec::new(),
            reads: 0,
            whole: Vec::new(),
            whole_ids: FxHashSet::default(),
            whole_index: OnceLock::new(),
            terrain: None,
            light_of: [0; 256],
            index: GridIndex::default(),
            column_brick_tops: FxHashMap::default(),
        };
        s.refresh_palette(palette);
        s
    }

    pub fn refresh_palette(&mut self, palette: &Palette) {
        self.light_of = [0; 256];
        for m in 1..palette.len().min(256) {
            if let Some(mat) = palette.material(m as u8) {
                if mat.density < LIGHT_DENSITY || mat.bends.unwrap_or(false) {
                    self.light_of[m] = 1;
                }
            }
        }
    }

    /// Replace the static object list and rebuild the 4 m XZ spatial index.
    pub fn set_objects(&mut self, objects: Vec<StaticObjectEntry>) {
        self.set_objects_and_whole(objects, Vec::new());
    }

    /// [`Self::set_objects`], and `whole`: those of them that let some matter through, and the objects that let all of it through (in
    /// `objects` no more), each with all its cells.
    pub fn set_objects_and_whole(&mut self, objects: Vec<StaticObjectEntry>, whole: Vec<StaticObjectEntry>) {
        self.reads += 1;
        self.objects = objects;
        self.index = GridIndex::of(&self.objects);
        self.whole_ids = whole.iter().map(|o| o.id).collect();
        self.whole = whole;
        self.whole_index = OnceLock::new();
    }

    /// Object `i` of a cursor's candidates: one of `objects`, or of the whole ones after them.
    #[inline]
    fn entry(&self, i: usize) -> &StaticObjectEntry {
        self.objects.get(i).unwrap_or_else(|| &self.whole[i - self.objects.len()])
    }

    /// Replace or update the terrain snapshot, reusing cached brick-top tables for unchanged columns.
    pub fn set_terrain(&mut self, terrain: Option<StaticTerrainView>) {
        self.terrain = terrain;
        let Some(ref tv) = self.terrain else {
            self.column_brick_tops.clear();
            return;
        };
        self.column_brick_tops.retain(|k, _| tv.columns.contains_key(k));
        for (&(cx, cz), col) in &tv.columns {
            if self
                .column_brick_tops
                .get(&(cx, cz))
                .is_some_and(|(rev, _)| *rev == col.revision)
            {
                continue;
            }
            self.column_brick_tops.insert((cx, cz), (col.revision, column_tops(col)));
        }
    }

    /// Whether it has a view of the terrain ([`Self::set_terrain`]).
    pub fn has_terrain(&self) -> bool {
        self.terrain.is_some()
    }

    /// Some of the terrain's columns changed (loaded, written: `changed`) or left (`gone`), the rest of its view the same: only
    /// theirs made again (`set_terrain` goes through every column, each step a column arrived: 0.4 ms of the stream's 0.5).
    pub fn update_terrain(&mut self, changed: Vec<StaticColumnEntry>, gone: &[(i32, i32)]) {
        let Some(tv) = self.terrain.as_mut() else { return };
        for k in gone {
            tv.columns.remove(k);
            self.column_brick_tops.remove(k);
        }
        for col in changed {
            let k = (col.cx, col.cz);
            self.column_brick_tops.insert(k, (col.revision, column_tops(&col)));
            tv.columns.insert(k, col);
        }
    }

    /// The terrain's columns a box (m) reaches over that are not loaded: their ground is known by the relief they would be made from alone.
    pub fn missing_columns(&self, lo: DVec3, hi: DVec3) -> Vec<(i32, i32)> {
        let Some((tv, job)) = self.terrain.as_ref().and_then(|tv| Some((tv, tv.job.as_ref()?))) else { return Vec::new() };
        let at = |p: DVec3| ((p - tv.origin) / COLUMN_METRES).floor().as_ivec3();
        let (a, b) = (at(lo), at(hi));
        let all = (a.z..=b.z).flat_map(|cz| (a.x..=b.x).map(move |cx| (cx, cz)));
        all.filter(|k| !tv.columns.contains_key(k) && job.in_extent(k.0, k.1)).collect()
    }

    /// The objects whose box reaches over a box of x and z (m), in their order.
    pub fn objects_over(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<&StaticObjectEntry> {
        let over = |o: &&StaticObjectEntry| o.lo.x <= hi[0] && o.hi.x >= lo[0] && o.lo.z <= hi[1] && o.hi.z >= lo[1];
        self.index.over(lo, hi).into_iter().map(|i| &self.objects[i]).filter(over).collect()
    }

    /// Create a thread-local query cursor bound to this immutable snapshot.
    #[inline]
    pub fn cursor(&self) -> StaticCursor<'_> {
        StaticCursor::new(self)
    }

    #[inline]
    fn column_brick_top(&self, cx: i32, cz: i32, vol: &SparseVolume, key: BrickKey) -> i32 {
        if vol.uniform.contains_key(&key) {
            return 15;
        }
        if let Some((_, map)) = self.column_brick_tops.get(&(cx, cz)) {
            if let Some(&t) = map.get(&key.0) {
                return t as i32;
            }
        }
        if let Some(b) = vol.bricks.get(&key) {
            for y in (0..BRICK).rev() {
                for z in 0..BRICK {
                    let row = 16 * y + 256 * z;
                    for x in 0..BRICK {
                        if b.cells[row + x] != 0 {
                            return y as i32;
                        }
                    }
                }
            }
        }
        -1
    }

    #[inline]
    fn carries_brick(&self, vol: &SparseVolume, key: BrickKey, light: bool) -> bool {
        if !vol.has_brick(key) {
            return false;
        }
        if !light {
            return true;
        }
        if let Some(&u) = vol.uniform.get(&key) {
            return u != 0 && self.light_of[u as usize] == 0;
        }
        if let Some(b) = vol.bricks.get(&key) {
            for &m in b.cells.iter() {
                if m != 0 && self.light_of[m as usize] == 0 {
                    return true;
                }
            }
        }
        false
    }
}

/// The highest layer with matter of each detailed brick of a column (`-1`: none).
fn column_tops(col: &StaticColumnEntry) -> FxHashMap<u32, i8> {
    let mut tops = FxHashMap::default();
    for (&bk, b) in &col.volume.bricks {
        let mut top = -1i8;
        'outer: for y in (0..BRICK).rev() {
            for z in 0..BRICK {
                let row = 16 * y + 256 * z;
                let mut any = 0u8;
                for x in 0..BRICK {
                    any |= b.cells[row + x];
                }
                if any != 0 {
                    top = y as i8;
                    break 'outer;
                }
            }
        }
        tops.insert(bk.0, top);
    }
    tops
}

/// A point relative to an object's corner in the object's frame (`q` its inverse rotation), as the oracle computes it
/// (`v + 2 w (q × v) + 2 q × (q × v)`): glam's product rounds otherwise, and a point on a cell's boundary fell in the other cell (a
/// ray down onto a turned object met it 1/16 cm deeper).
#[inline]
pub fn to_local(q: DQuat, p: DVec3) -> DVec3 {
    let (px, py, pz) = (p.x, p.y, p.z);
    let tx = 2.0 * (q.y * pz - q.z * py);
    let ty = 2.0 * (q.z * px - q.x * pz);
    let tz = 2.0 * (q.x * py - q.y * px);
    DVec3::new(px + q.w * tx + (q.y * tz - q.z * ty), py + q.w * ty + (q.z * tx - q.x * tz), pz + q.w * tz + (q.x * ty - q.y * tx))
}

/// Scratch query state for reading [`StaticMatter`] on a single thread (zero allocation in hot loops).
pub struct StaticCursor<'a> {
    pub statics: &'a StaticMatter,
    pub near: Vec<usize>,
    pub sub: Vec<usize>,
    use_sub: bool,
    pub terrain: bool,
    pub light: bool,
    pub hit_object: Option<ObjectId>,
    pub hit_is_column: bool,
    pub hit_matter: u8,
    pub lookups: u64,
    pub rays: u64,
    /// The generated relief read at a place whose column is not loaded: some 5 us each where it is displaced, against 0.07 for a loaded one.
    pub reliefs: u64,
    /// All it asks for is over the ground of the columns that are not loaded: they are read as air ([`ContactBodyTask::over_missing`](crate::ContactBodyTask)).
    pub over_missing: bool,
    stamp: Vec<u32>,
    stamp_gen: u32,
    last_relief: f64,
}

impl<'a> StaticCursor<'a> {
    pub fn new(statics: &'a StaticMatter) -> Self {
        Self {
            statics,
            near: Vec::with_capacity(16),
            sub: Vec::with_capacity(16),
            use_sub: false,
            terrain: false,
            light: false,
            hit_object: None,
            hit_is_column: false,
            hit_matter: 0,
            lookups: 0,
            rays: 0,
            reliefs: 0,
            over_missing: false,
            stamp: vec![0; statics.objects.len()],
            stamp_gen: 0,
            last_relief: f64::NEG_INFINITY,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.terrain && self.near.is_empty()
    }

    #[inline]
    pub fn wide(&mut self) {
        self.use_sub = false;
    }

    /// Gather all static candidates overlapping `[lo, hi]` (world metres).
    pub fn prepare<F>(&mut self, lo: DVec3, hi: DVec3, terrain: bool, mut skip: F, light: bool)
    where
        F: FnMut(ObjectId) -> bool,
    {
        self.light = light;
        self.near.clear();
        self.use_sub = false;
        self.terrain = terrain && self.statics.terrain.is_some();

        let n_obj = self.statics.objects.len();
        if n_obj == 0 {
            return;
        }
        if self.stamp.len() < n_obj {
            self.stamp.resize(n_obj, 0);
            self.stamp_gen = 0;
        }
        let x0 = (lo.x / GRID).floor() as i32;
        let z0 = (lo.z / GRID).floor() as i32;
        let x1 = (hi.x / GRID).floor() as i32;
        let z1 = (hi.z / GRID).floor() as i32;

        if ((x1 - x0 + 1) as i64) * ((z1 - z0 + 1) as i64) > 64 {
            for (i, o) in self.statics.objects.iter().enumerate() {
                if o.lo.x <= hi.x
                    && o.hi.x >= lo.x
                    && o.lo.y <= hi.y
                    && o.hi.y >= lo.y
                    && o.lo.z <= hi.z
                    && o.hi.z >= lo.z
                    && !skip(o.id)
                {
                    self.near.push(i);
                }
            }
            return;
        }

        if self.stamp_gen == u32::MAX - 1 {
            self.stamp.fill(0);
            self.stamp_gen = 0;
        }
        self.stamp_gen += 1;
        let stamp_id = self.stamp_gen;

        for cz in z0..=z1 {
            for cx in x0..=x1 {
                if let Some(bucket) = self.statics.index.cells.get(&cell_key(cx, cz)) {
                    for &i in bucket {
                        if self.stamp[i] == stamp_id {
                            continue;
                        }
                        self.stamp[i] = stamp_id;
                        let o = &self.statics.objects[i];
                        if o.lo.x <= hi.x
                            && o.hi.x >= lo.x
                            && o.lo.y <= hi.y
                            && o.hi.y >= lo.y
                            && o.lo.z <= hi.z
                            && o.hi.z >= lo.z
                            && !skip(o.id)
                        {
                            self.near.push(i);
                        }
                    }
                }
            }
        }
        for &i in &self.statics.index.large {
            if self.stamp[i] == stamp_id {
                continue;
            }
            self.stamp[i] = stamp_id;
            let o = &self.statics.objects[i];
            if o.lo.x <= hi.x
                && o.hi.x >= lo.x
                && o.lo.y <= hi.y
                && o.hi.y >= lo.y
                && o.lo.z <= hi.z
                && o.hi.z >= lo.z
                && !skip(o.id)
            {
                self.near.push(i);
            }
        }
        if self.near.len() > 1 {
            self.near.sort_unstable();
        }
    }

    /// [`Self::prepare`] for all the matter there is, what one goes through with it: what a tool takes, what a game asks to see.
    pub fn prepare_whole<F>(&mut self, lo: DVec3, hi: DVec3, terrain: bool, mut skip: F, light: bool)
    where
        F: FnMut(ObjectId) -> bool,
    {
        let s = self.statics;
        self.prepare(lo, hi, terrain, |id| s.whole_ids.contains(&id) || skip(id), light);
        if s.whole.is_empty() {
            return;
        }
        for i in s.whole_index.get_or_init(|| GridIndex::of(&s.whole)).over([lo.x, lo.z], [hi.x, hi.z]) {
            let o = &s.whole[i];
            if o.lo.cmple(hi).all() && o.hi.cmpge(lo).all() && !skip(o.id) {
                self.near.push(s.objects.len() + i);
            }
        }
    }

    /// Whether the last box prepared may hold an object.
    pub fn near_objects(&self) -> bool {
        !self.near.is_empty()
    }

    /// True if `[lo, hi]` holds only unloaded generated heightfield relief (no objects, no loaded columns).
    pub fn relief_only(&self, lo: DVec3, hi: DVec3) -> bool {
        if !self.terrain || !self.near.is_empty() {
            return false;
        }
        let Some(tv) = &self.statics.terrain else {
            return false;
        };
        let cx0 = ((lo.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cx1 = ((hi.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cz0 = ((lo.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        let cz1 = ((hi.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                if tv.columns.contains_key(&(cx, cz)) {
                    return false;
                }
            }
        }
        true
    }

    /// True if `[lo, hi]` surely holds no static matter for the current query.
    pub fn clear(&mut self, lo: DVec3, hi: DVec3) -> bool {
        if self.terrain {
            if let Some(tv) = &self.statics.terrain {
                let cx0 = ((lo.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
                let cx1 = ((hi.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
                let cz0 = ((lo.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
                let cz1 = ((hi.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
                for cz in cz0..=cz1 {
                    for cx in cx0..=cx1 {
                        if !tv.columns.contains_key(&(cx, cz))
                            && tv.job.as_ref().is_some_and(|j| j.in_extent(cx, cz))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        let any = self.select(lo, hi);
        self.wide();
        !any
    }

    /// A number for the objects and the columns `[lo, hi]` meets (as prepared for it), whatever their order: the same as long as none of them changed, moved, came or went. `None`: some of the
    /// ground there is not loaded.
    pub fn around(&self, lo: DVec3, hi: DVec3) -> Option<u64> {
        // (each one's own number mixed, `splitmix64`, then summed)
        let mix = |a: u64, b: u64| {
            let z = a.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b);
            let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z ^ (z >> 27)
        };
        let mut sum = 0u64;
        for &i in &self.near {
            let o = self.statics.entry(i);
            let place = (o.position * 100.0).round().as_i64vec3().to_array();
            sum = sum.wrapping_add(place.iter().fold(mix(o.id.data().as_ffi(), o.revision), |h, &p| mix(h, p as u64)));
        }
        if let Some(tv) = self.statics.terrain.as_ref().filter(|_| self.terrain) {
            let at = |x: f64, o: f64| ((x - o) / COLUMN_METRES).floor() as i32;
            for cz in at(lo.z, tv.origin.z)..=at(hi.z, tv.origin.z) {
                for cx in at(lo.x, tv.origin.x)..=at(hi.x, tv.origin.x) {
                    let col = tv.columns.get(&(cx, cz))?;
                    sum = sum.wrapping_add(mix(mix(u64::from(cx as u32) << 32 | u64::from(cz as u32), col.revision), col.dims[1] as u64));
                }
            }
        }
        Some(sum)
    }

    /// Hash signature over candidate objects & loaded columns in `[lo, hi]` for resting proxy reuse.
    pub fn signature(&self, lo: DVec3, hi: DVec3) -> u64 {
        let mut h = (self.near.len() as u64).wrapping_add(u64::from(self.terrain));
        for &i in &self.near {
            let o = self.statics.entry(i);
            h = h
                .wrapping_mul(31)
                .wrapping_add((i as u64) * 7)
                .wrapping_add(o.revision)
                .wrapping_add((o.position.y * 1000.0).round() as i64 as u64);
        }
        if self.terrain {
            if let Some(tv) = &self.statics.terrain {
                let cx0 = ((lo.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
                let cx1 = ((hi.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
                let cz0 = ((lo.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
                let cz1 = ((hi.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
                for cz in cz0..=cz1 {
                    for cx in cx0..=cx1 {
                        let col_h = if let Some(col) = tv.columns.get(&(cx, cz)) {
                            col.revision
                                .wrapping_mul(2)
                                .wrapping_add(1)
                                .wrapping_add((col.dims[1] as u64) * 3)
                        } else {
                            0
                        };
                        h = h.wrapping_mul(31).wrapping_add(col_h);
                    }
                }
            }
        }
        h
    }

    /// Narrow candidate list to static objects whose occupied bricks intersect `[lo, hi]`.
    /// Returns true if any object or terrain column may contain solid matter inside `[lo, hi]`.
    pub fn select(&mut self, lo: DVec3, hi: DVec3) -> bool {
        self.sub.clear();
        for &i in &self.near {
            let o = self.statics.entry(i);
            if o.lo.x <= hi.x
                && o.hi.x >= lo.x
                && o.lo.y <= hi.y
                && o.hi.y >= lo.y
                && o.lo.z <= hi.z
                && o.hi.z >= lo.z
                && self.object_in(o, lo, hi)
            {
                self.sub.push(i);
            }
        }
        self.use_sub = true;
        !self.sub.is_empty() || self.terrain_in(lo, hi)
    }

    fn object_in(&self, o: &StaticObjectEntry, lo: DVec3, hi: DVec3) -> bool {
        let mut lmin = DVec3::splat(f64::INFINITY);
        let mut lmax = DVec3::splat(f64::NEG_INFINITY);
        for c in 0..8 {
            let wp = DVec3::new(
                if c & 1 != 0 { hi.x } else { lo.x },
                if c & 2 != 0 { hi.y } else { lo.y },
                if c & 4 != 0 { hi.z } else { lo.z },
            );
            let lp = to_local(o.inv_rotation, wp - o.position);
            lmin = lmin.min(lp);
            lmax = lmax.max(lp);
        }
        let bx0 = (lmin.x * 6.25).floor().max(0.0) as i32;
        let by0 = (lmin.y * 6.25).floor().max(0.0) as i32;
        let bz0 = (lmin.z * 6.25).floor().max(0.0) as i32;
        let bx1 = ((lmax.x * 6.25).floor() as i32).min((o.dims[0] + 15) / 16 - 1);
        let by1 = ((lmax.y * 6.25).floor() as i32).min((o.dims[1] + 15) / 16 - 1);
        let bz1 = ((lmax.z * 6.25).floor() as i32).min((o.dims[2] + 15) / 16 - 1);
        if bx1 < bx0 || by1 < by0 || bz1 < bz0 {
            return false;
        }
        let n_bricks = ((bx1 - bx0 + 1) as i64) * ((by1 - by0 + 1) as i64) * ((bz1 - bz0 + 1) as i64);
        if n_bricks > 64 {
            return true;
        }
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    if self.statics.carries_brick(
                        &o.volume,
                        BrickKey::new(bx as u32, by as u32, bz as u32),
                        self.light,
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn terrain_in(&self, lo: DVec3, hi: DVec3) -> bool {
        if !self.terrain {
            return false;
        }
        let Some(tv) = &self.statics.terrain else {
            return false;
        };
        let cx0 = ((lo.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cx1 = ((hi.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cz0 = ((lo.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        let cz1 = ((hi.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                if let Some(col) = tv.columns.get(&(cx, cz)) {
                    let ly0 = ((lo.y - col.position.y) * 100.0).floor() as i32;
                    let ly1 = ((hi.y - col.position.y) * 100.0).floor() as i32;
                    if ly0 < 0 {
                        return true;
                    }
                    if ly0 >= col.dims[1] {
                        continue;
                    }
                    let bx0 = (((lo.x - col.position.x) * 100.0).floor() as i32 >> 4).max(0);
                    let bx1 = (((hi.x - col.position.x) * 100.0).floor() as i32 >> 4).min(3);
                    let bz0 = (((lo.z - col.position.z) * 100.0).floor() as i32 >> 4).max(0);
                    let bz1 = (((hi.z - col.position.z) * 100.0).floor() as i32 >> 4).min(3);
                    let by1 = ly1.min(col.dims[1] - 1) >> 4;
                    for by in (ly0 >> 4)..=by1 {
                        for bz in bz0..=bz1 {
                            for bx in bx0..=bx1 {
                                if col.volume.has_brick(BrickKey::new(bx as u32, by as u32, bz as u32)) {
                                    return true;
                                }
                            }
                        }
                    }
                } else if let Some(ref job) = tv.job {
                    if self.over_missing || !job.in_extent(cx, cz) {
                        continue;
                    }
                    let x0 = lo.x.max(tv.origin.x + (cx as f64) * COLUMN_METRES);
                    let x1 = hi.x.min(tv.origin.x + ((cx + 1) as f64) * COLUMN_METRES);
                    let z0 = lo.z.max(tv.origin.z + (cz as f64) * COLUMN_METRES);
                    let z1 = hi.z.min(tv.origin.z + ((cz + 1) as f64) * COLUMN_METRES);
                    let v = |w: f64, o: f64| (w - o) * 100.0;
                    let o = tv.origin;
                    if job.displaced_over(1, [v(x0, o.x), v(z0, o.z)], [v(x1, o.x), v(z1, o.z)]) {
                        return true;
                    }
                    let mut h = f64::NEG_INFINITY;
                    for (sx, sz) in [
                        (x0, z0),
                        (x1, z0),
                        (x0, z1),
                        (x1, z1),
                        (0.5 * (x0 + x1), 0.5 * (z0 + z1)),
                    ] {
                        if let Some(vh) = tv.relief.height(job, sx, sz).0 {
                            h = h.max(vh);
                        }
                    }
                    if lo.y < h + 0.3 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Highest solid cell Y (relative to terrain origin, in voxels) across loaded terrain columns
    /// overlapping `[lo, hi]`, when no static object candidates are active. Returns `None` when
    /// fast height rejection is not applicable (static objects present or unloaded columns).
    pub fn terrain_top(&self, lo: DVec3, hi: DVec3) -> Option<i32> {
        let active = if self.use_sub { &self.sub } else { &self.near };
        if !self.terrain || !active.is_empty() {
            return None;
        }
        let tv = self.statics.terrain.as_ref()?;
        let cx0 = ((lo.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cx1 = ((hi.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cz0 = ((lo.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        let cz1 = ((hi.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        let mut top = i32::MIN;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let Some(col) = tv.columns.get(&(cx, cz)) else {
                    if !self.over_missing && tv.job.as_ref().is_some_and(|j| j.in_extent(cx, cz)) {
                        return None;
                    }
                    continue;
                };
                let base = ((col.position.y - tv.origin.y) * 100.0).round() as i32;
                let ly0 = ((lo.y - col.position.y) * 100.0).floor() as i32 - 1;
                let ly1 = (((hi.y - col.position.y) * 100.0).floor() as i32 + 1).min(col.dims[1] - 1);
                if ly0 < 0 {
                    return None;
                }
                if ly1 < ly0 {
                    continue;
                }
                let bx0 = ((((lo.x - col.position.x) * 100.0).floor() as i32 - 1) >> 4).max(0);
                let bx1 = ((((hi.x - col.position.x) * 100.0).floor() as i32 + 1) >> 4).min(3);
                let bz0 = ((((lo.z - col.position.z) * 100.0).floor() as i32 - 1) >> 4).max(0);
                let bz1 = ((((hi.z - col.position.z) * 100.0).floor() as i32 + 1) >> 4).min(3);
                for by in ((ly0 >> 4)..=(ly1 >> 4)).rev() {
                    if base + 16 * by + 15 <= top {
                        break;
                    }
                    for bz in bz0..=bz1 {
                        for bx in bx0..=bx1 {
                            let k = self.statics.column_brick_top(
                                cx,
                                cz,
                                &col.volume,
                                BrickKey::new(bx as u32, by as u32, bz as u32),
                            );
                            if k >= 0 {
                                top = top.max(base + 16 * by + k);
                            }
                        }
                    }
                }
            }
        }
        Some(top)
    }

    /// Read static voxel material at world point `(x, y, z)`. Returns `0` for air.
    #[inline]
    pub fn at(&mut self, x: f64, y: f64, z: f64) -> u8 {
        self.lookups += 1;
        if self.terrain {
            let m = self.column_matter(x, y, z);
            if m != 0 {
                return m;
            }
        }
        self.objects_at(x, y, z)
    }

    #[inline]
    fn column_matter(&mut self, x: f64, y: f64, z: f64) -> u8 {
        let Some(tv) = &self.statics.terrain else {
            return 0;
        };
        let cx = ((x - tv.origin.x) / COLUMN_METRES).floor() as i32;
        let cz = ((z - tv.origin.z) / COLUMN_METRES).floor() as i32;
        if let Some(col) = tv.columns.get(&(cx, cz)) {
            let lx = (((x - col.position.x) * 100.0).floor() as i32).clamp(0, COLUMN_VOXELS - 1);
            let lz = (((z - col.position.z) * 100.0).floor() as i32).clamp(0, COLUMN_VOXELS - 1);
            let ly = ((y - col.position.y) * 100.0).floor() as i32;
            if ly >= col.dims[1] {
                return 0;
            }
            let m = if ly < 0 {
                let b = col.volume.get(lx, 0, lz);
                if b != 0 { b } else { 1 }
            } else {
                col.volume.get(lx, ly, lz)
            };
            if m == 0 || (self.light && self.statics.light_of[m as usize] != 0) {
                return 0;
            }
            self.hit_object = Some(col.id);
            self.hit_is_column = true;
            self.hit_matter = m;
            return m;
        }
        if let Some(ref job) = tv.job {
            if !self.over_missing && job.in_extent(cx, cz) {
                self.reliefs += 1;
                if let Some((full, h)) = tv.relief.probe(job, DVec3::new(x, y, z)) {
                    self.last_relief = h;
                    if full {
                        self.hit_object = None;
                        self.hit_is_column = true;
                        self.hit_matter = 1;
                        return 1;
                    }
                }
            }
        }
        0
    }

    #[inline]
    fn objects_at(&mut self, x: f64, y: f64, z: f64) -> u8 {
        let list = if self.use_sub { &self.sub } else { &self.near };
        for &idx in list {
            let o = self.statics.entry(idx);
            if x < o.lo.x || y < o.lo.y || z < o.lo.z || x > o.hi.x || y > o.hi.y || z > o.hi.z {
                continue;
            }
            let lp = to_local(o.inv_rotation, DVec3::new(x, y, z) - o.position);
            let vx = (lp.x * 100.0).floor() as i32;
            let vy = (lp.y * 100.0).floor() as i32;
            let vz = (lp.z * 100.0).floor() as i32;
            if vx < 0 || vy < 0 || vz < 0 || vx >= o.dims[0] || vy >= o.dims[1] || vz >= o.dims[2] {
                continue;
            }
            let m = o.volume.get(vx, vy, vz);
            if m != 0 && !(self.light && self.statics.light_of[m as usize] != 0) {
                self.hit_object = Some(o.id);
                self.hit_is_column = false;
                self.hit_matter = m;
                return m;
            }
        }
        0
    }

    #[inline]
    fn is_surface(&mut self, x: f64, h: f64, z: f64) -> bool {
        self.at(x, h - 0.005, z) != 0 && self.at(x, h + 0.005, z) == 0
    }

    /// Intact terrain slope relief normal (`RELIEF_NEAR`, `RELIEF_SPAN`, `RELIEF_BEND` invariant).
    fn relief_normal(&mut self, x: f64, y: f64, z: f64, is_column: bool) -> Option<DVec3> {
        if !is_column {
            return None;
        }
        let tv = self.statics.terrain.as_ref()?;
        if !tv.relief_normals {
            return None;
        }
        let job = tv.job.as_ref()?;
        let height = |x: f64, z: f64| tv.relief.height(job, x, z).0;
        let h = height(x, z)?;
        if !(h - y > 0.0 && h - y < RELIEF_NEAR) || !self.is_surface(x, h, z) {
            return None;
        }
        for (u, v) in [(x - 0.02, z), (x + 0.02, z), (x, z - 0.02), (x, z + 0.02)] {
            let e = height(u, v)?;
            if !self.is_surface(u, e, v) {
                return None;
            }
        }
        let d = RELIEF_SPAN;
        let xa = height(x - d, z)?;
        let xb = height(x + d, z)?;
        let za = height(x, z - d)?;
        let zb = height(x, z + d)?;
        if !self.is_surface(x - d, xa, z)
            || !self.is_surface(x + d, xb, z)
            || !self.is_surface(x, za, z - d)
            || !self.is_surface(x, zb, z + d)
        {
            return None;
        }
        if (xa + xb - 2.0 * h).abs() > RELIEF_BEND || (za + zb - 2.0 * h).abs() > RELIEF_BEND {
            return None;
        }
        let ax = (xb - xa) / (2.0 * d);
        let az = (zb - za) / (2.0 * d);
        let n = DVec3::new(-ax, 1.0, -az).normalize();
        Some(n)
    }

    /// Compute contact normal and penetration depth at a solid world point `p`.
    /// Stops marching depth once past `deep` (performance optimization from Phase 31.7).
    pub fn contact(&mut self, p: DVec3, hint: Option<DVec3>, deep: f64) -> Option<StaticContact> {
        let m = self.at(p.x, p.y, p.z);
        if m == 0 {
            return None;
        }
        let object = self.hit_object;
        let is_column = self.hit_is_column;
        let matter = self.hit_matter;

        let relief = self.relief_normal(p.x, p.y, p.z, is_column);
        let normal = if let Some(rn) = relief {
            rn
        } else {
            let mut g = DVec3::ZERO;
            let mut faces: u32 = 0;
            let mut off_x = 0u32;
            let mut off_y = 0u32;
            let mut off_z = 0u32;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        if self.at(
                            p.x + 0.02 * (dx as f64),
                            p.y + 0.02 * (dy as f64),
                            p.z + 0.02 * (dz as f64),
                        ) == 0
                        {
                            continue;
                        }
                        let d2 = (dx * dx + dy * dy + dz * dz) as f64;
                        if dx * dx + dy * dy + dz * dz == 1 {
                            let axis_shift = if dx != 0 { 0 } else if dy != 0 { 2 } else { 4 };
                            let sign_bit = if dx + dy + dz > 0 { 1 } else { 0 };
                            faces |= 1u32 << (axis_shift + sign_bit);
                        }
                        if dx != 0 { off_x += 1; }
                        if dy != 0 { off_y += 1; }
                        if dz != 0 { off_z += 1; }
                        g += DVec3::new(dx as f64, dy as f64, dz as f64) / d2;
                    }
                }
            }
            // Thin sheet detection (< 4 cm across one axis): face normal aligned with `hint`.
            let offs = [off_x, off_y, off_z];
            for a in 0..3 {
                let b = (a + 1) % 3;
                let c = (a + 2) % 3;
                if offs[a] == 0 && (faces & (3 << (2 * b))) != 0 && (faces & (3 << (2 * c))) != 0 {
                    let side = if hint.is_some_and(|h| h[a] < 0.0) { -1.0 } else { 1.0 };
                    g = DVec3::ZERO;
                    g[a] = -side;
                    break;
                }
            }
            let len = g.length();
            if len > 1e-6 { -g / len } else { DVec3::Y }
        };

        let until = (deep + 0.005).min(0.15);
        let mut depth = if until < 0.15 { until + 0.005 } else { 0.15 };
        let mut s = 0.005;
        while s <= until {
            let q = p + normal * s;
            if self.at(q.x, q.y, q.z) == 0 {
                let mut a = s - 0.005;
                let mut b = s;
                for _ in 0..4 {
                    let mid = 0.5 * (a + b);
                    let mp = p + normal * mid;
                    if self.at(mp.x, mp.y, mp.z) != 0 {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                depth = b;
                break;
            }
            s += 0.005;
        }
        Some(StaticContact {
            depth,
            normal,
            object,
            is_column,
            matter,
        })
    }

    /// Cast a ray from `origin` along unit `dir` up to `length` metres.
    pub fn ray(&mut self, origin: DVec3, dir: DVec3, length: f64, compute_normal: bool) -> Option<StaticRayHit> {
        self.rays += 1;
        let saved_use_sub = self.use_sub;
        if !self.use_sub && !self.near.is_empty() {
            let m = if compute_normal { 0.17 } else { 0.01 };
            let end = origin + dir * length;
            let lo = origin.min(end) - DVec3::splat(m);
            let hi = origin.max(end) + DVec3::splat(m);
            self.sub.clear();
            for &idx in &self.near {
                let o = self.statics.entry(idx);
                if o.lo.x <= hi.x
                    && o.hi.x >= lo.x
                    && o.lo.y <= hi.y
                    && o.hi.y >= lo.y
                    && o.lo.z <= hi.z
                    && o.hi.z >= lo.z
                    && self.object_in(o, lo, hi)
                {
                    self.sub.push(idx);
                }
            }
            self.use_sub = true;
            let hit = self.march(origin, dir, length, compute_normal);
            self.use_sub = saved_use_sub;
            return hit;
        }
        self.march(origin, dir, length, compute_normal)
    }

    /// Short rays well above a tiled map can miss without requesting a single fine tile.
    /// A resident column may contain edits above the original height. Always keep its exact path.
    fn above_relief(&self, origin: DVec3, end: DVec3) -> bool {
        let Some(tv) = &self.statics.terrain else { return false };
        let Some(job) = &tv.job else { return false };
        if job.given_tiles().is_none() {
            return false;
        }
        let (lo, hi) = (origin.min(end), origin.max(end));
        if !tv.columns.is_empty() {
            let at = |p: DVec3| ((p - tv.origin) / COLUMN_METRES).floor().as_ivec3();
            let (a, b) = (at(lo), at(hi));
            for z in a.z..=b.z {
                for x in a.x..=b.x {
                    if tv.columns.contains_key(&(x, z)) {
                        return false;
                    }
                }
            }
        }
        job.above_given_relief(lo.to_array(), hi.to_array())
    }

    fn march(&mut self, origin: DVec3, dir: DVec3, length: f64, compute_normal: bool) -> Option<StaticRayHit> {
        let step = 0.01;
        let no_objs = if self.use_sub {
            self.sub.is_empty()
        } else {
            self.near.is_empty()
        };
        if no_objs && self.terrain && (0.64..=32.0).contains(&length) && self.above_relief(origin, origin + dir * length) {
            return None;
        }
        let mut t = 0.0;
        loop {
            let p = origin + dir * t;
            if self.at(p.x, p.y, p.z) != 0 {
                let mut a = (t - step).max(0.0);
                let mut b = t;
                for _ in 0..4 {
                    let mid = 0.5 * (a + b);
                    let mp = origin + dir * mid;
                    if self.at(mp.x, mp.y, mp.z) != 0 {
                        b = mid;
                    } else {
                        a = mid;
                    }
                }
                if !compute_normal {
                    return Some(StaticRayHit {
                        t: b,
                        normal: -dir,
                        object: self.hit_object,
                        is_column: self.hit_is_column,
                        matter: self.hit_matter,
                    });
                }
                let hit_p = origin + dir * b;
                let contact = self.contact(hit_p, Some(-dir), 0.15);
                let mut n = contact.map_or(-dir, |c| c.normal);
                if n.dot(dir) > 0.0 {
                    n = -dir;
                }
                return Some(StaticRayHit {
                    t: b,
                    normal: n,
                    object: contact.map_or(self.hit_object, |c| c.object),
                    is_column: contact.map_or(self.hit_is_column, |c| c.is_column),
                    matter: contact.map_or(self.hit_matter, |c| c.matter),
                });
            }

            let mut next = t + step;
            if self.terrain && no_objs {
                if let Some(tv) = &self.statics.terrain {
                    let cx = ((p.x - tv.origin.x) / COLUMN_METRES).floor() as i32;
                    let cz = ((p.z - tv.origin.z) / COLUMN_METRES).floor() as i32;
                    if let Some(col) = tv.columns.get(&(cx, cz)) {
                        let lx = ((p.x - col.position.x) * 100.0).floor() as i32;
                        let ly = ((p.y - col.position.y) * 100.0).floor() as i32;
                        let lz = ((p.z - col.position.z) * 100.0).floor() as i32;
                        if lx >= 0
                            && lz >= 0
                            && lx < COLUMN_VOXELS
                            && lz < COLUMN_VOXELS
                            && ly >= 0
                            && (ly >= col.dims[1]
                                || !col.volume.has_brick(BrickKey::new(
                                    (lx >> 4) as u32,
                                    (ly >> 4) as u32,
                                    (lz >> 4) as u32,
                                )))
                        {
                            let mut exit = f64::INFINITY;
                            let over_top = ly >= col.dims[1];
                            let coords = [lx, ly, lz];
                            for a in 0..3 {
                                if dir[a].abs() < 1e-9 {
                                    continue;
                                }
                                let low = if a == 1 && over_top {
                                    col.dims[1]
                                } else {
                                    coords[a] & !15
                                };
                                let bound = if dir[a] > 0.0 {
                                    if a == 1 && over_top {
                                        f64::INFINITY
                                    } else {
                                        (low + 16) as f64 * 0.01 + col.position[a]
                                    }
                                } else {
                                    (low as f64) * 0.01 + col.position[a]
                                };
                                if bound.is_finite() {
                                    exit = exit.min((bound - p[a]) / dir[a]);
                                }
                            }
                            if exit.is_finite() && exit > step {
                                next = t + exit - 0.001;
                            }
                        }
                    } else if tv.job.as_ref().is_some_and(|j| j.in_extent(cx, cz)) {
                        let wx = ((p.x - tv.origin.x) * 100.0).floor() as i32;
                        let wz = ((p.z - tv.origin.z) * 100.0).floor() as i32;
                        let mut exit = if dir.y < -1e-9 && self.last_relief.is_finite() {
                            (p.y - self.last_relief) / -dir.y
                        } else {
                            f64::INFINITY
                        };
                        if dir.x > 1e-9 {
                            exit = exit.min((tv.origin.x + (wx + 1) as f64 * 0.01 - p.x) / dir.x);
                        } else if dir.x < -1e-9 {
                            exit = exit.min((tv.origin.x + (wx as f64) * 0.01 - p.x) / dir.x);
                        }
                        if dir.z > 1e-9 {
                            exit = exit.min((tv.origin.z + (wz + 1) as f64 * 0.01 - p.z) / dir.z);
                        } else if dir.z < -1e-9 {
                            exit = exit.min((tv.origin.z + (wz as f64) * 0.01 - p.z) / dir.z);
                        }
                        if exit.is_finite() {
                            next = t + exit.max(0.0) + 1e-4;
                        }
                    }
                }
            }
            if t >= length {
                break;
            }
            t = next.min(t + 0.64).min(length);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;
    use tp_math::IVec3;
    use tp_voxel::Brick;

    #[test]
    fn static_matter_reads_boxes_and_skips_light_foliage_when_requested() {
        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let stone_id = ids.insert(());
        let leaf_id = ids.insert(());

        let palette = Palette::new();
        let stone = palette.material_index("stone").unwrap();
        let foliage = palette.material_index("foliage").unwrap();

        let mut stone_vol = SparseVolume::new(IVec3::new(32, 32, 32));
        stone_vol.set_uniform(BrickKey::new(0, 0, 0), stone);
        let mut leaf_vol = SparseVolume::new(IVec3::new(32, 32, 32));
        leaf_vol.set_uniform(BrickKey::new(0, 0, 0), foliage);

        let mut sm = StaticMatter::new(&palette);
        sm.set_objects(vec![
            StaticObjectEntry {
                id: stone_id,
                position: DVec3::ZERO,
                inv_rotation: DQuat::IDENTITY,
                lo: DVec3::ZERO,
                hi: DVec3::splat(0.32),
                dims: [32, 32, 32],
                revision: 1,
                volume: Arc::new(stone_vol),
            },
            StaticObjectEntry {
                id: leaf_id,
                position: DVec3::new(1.0, 0.0, 0.0),
                inv_rotation: DQuat::IDENTITY,
                lo: DVec3::new(1.0, 0.0, 0.0),
                hi: DVec3::new(1.32, 0.32, 0.32),
                dims: [32, 32, 32],
                revision: 1,
                volume: Arc::new(leaf_vol),
            },
        ]);

        let mut cur = sm.cursor();
        // With `light = true` (rigid body contacts), foliage is ignored while stone is solid.
        cur.prepare(DVec3::splat(-1.0), DVec3::splat(2.0), false, |_| false, true);
        assert_eq!(cur.at(0.05, 0.05, 0.05), stone);
        assert_eq!(cur.at(1.05, 0.05, 0.05), 0);

        // With `light = false` (character rays), foliage is seen.
        cur.prepare(DVec3::splat(-1.0), DVec3::splat(2.0), false, |_| false, false);
        assert_eq!(cur.at(1.05, 0.05, 0.05), foliage);

        // Thin sheet normal check (2 cm thick wall in X).
        let wall_id = ids.insert(());
        let mut wall_vol = SparseVolume::new(IVec3::new(16, 16, 16));
        let mut b = Brick::new_zeroed();
        for z in 0..16 {
            for y in 0..16 {
                b.set(4, y, z, 1);
                b.set(5, y, z, 1);
            }
        }
        wall_vol.insert_brick(BrickKey::new(0, 0, 0), b, 512);
        sm.set_objects(vec![StaticObjectEntry {
            id: wall_id,
            position: DVec3::ZERO,
            inv_rotation: DQuat::IDENTITY,
            lo: DVec3::ZERO,
            hi: DVec3::splat(0.16),
            dims: [16, 16, 16],
            revision: 1,
            volume: Arc::new(wall_vol),
        }]);
        let mut cur = sm.cursor();
        cur.prepare(DVec3::splat(-0.5), DVec3::splat(0.5), false, |_| false, true);
        let c = cur
            .contact(DVec3::new(0.045, 0.08, 0.08), Some(DVec3::NEG_X), 0.15)
            .expect("sheet contact");
        assert!(c.normal.x < -0.9, "expected -X face normal, got {:?}", c.normal);
    }
}
