//! Sparse brick volumes (`SparseVolume`), lazy generator-backed volumes (`RegionalVolume`),
//! and vertical hull flood-fill (`vertical_hull`), matching `test-voxel-engine/src/engine/voxel/volume.ts`.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;

use crate::brick::{
    BRICK, BRICK_CELLS, Brick, BrickKey, ChunkKey, count_solid_cells, uniform_material_of,
};
use crate::rle::{decode_brick_rle, encode_brick_vec};
use crate::slab::ColumnDirectory;

/// Read-only voxel grid interface implemented by [`SparseVolume`], masked views, and wrappers.
pub trait VoxelReader {
    fn dims(&self) -> IVec3;
    fn get(&self, x: i32, y: i32, z: i32) -> u8;
    fn dense(&self, lo: IVec3, hi: IVec3) -> Vec<u8>;
    fn has_brick(&self, _key: BrickKey) -> Option<bool> {
        None
    }
    fn uniform_at(&self, _key: BrickKey) -> u8 {
        0
    }
}

/// Procedural/geometric voxel generator used by [`SparseVolume::from_generator`] and [`RegionalVolume`].
pub trait VoxelGenerator {
    /// Evaluate material at generator cell `(x, y, z)` (`0` = air).
    fn at(&self, x: i32, y: i32, z: i32) -> u8;

    /// Optional box classification for `[lo, hi)`:
    /// - `0`: guaranteed empty
    /// - `m > 0`: guaranteed uniform material `m`
    /// - `-1`: mixed / unknown
    fn classify(&self, _lo: IVec3, _hi: IVec3) -> i16 {
        -1
    }

    /// `classify.within` (`volume.ts:GeneratorView`): the generator narrowed to box `[lo, hi)`, whose answers are the same as
    /// its own in that box, when it can be narrowed (a compiled `voxel-object` document); `None` otherwise.
    fn within(&self, _lo: IVec3, _hi: IVec3) -> Option<Box<dyn GeneratorView + '_>> {
        None
    }

    /// `g.distance`: the signed distance at a point (voxels, continuous, negative inside), when the generator has one.
    fn signed_distance(&self, _x: f64, _y: f64, _z: f64) -> Option<f64> {
        None
    }

    /// Whether [`signed_distance`](Self::signed_distance) answers (`!!g.distance`).
    fn has_distance(&self) -> bool {
        false
    }

    /// `blockLevel` of a blocky document: the largest level whose cells hold one cell of the document each (a node there is
    /// exact).
    fn block_level(&self) -> Option<u8> {
        None
    }

    /// The same generator with caches of its own, for another thread (invariant 13); `None` when it has none to share.
    fn for_another_thread(&self) -> Option<Box<dyn VoxelGenerator + Send + Sync>> {
        None
    }

    /// Fill `cells` (zero-initialized `16³` brick) for `[lo, hi)` and return solid voxel count.
    fn fill(&self, lo: IVec3, hi: IVec3, cells: &mut [u8; BRICK_CELLS]) -> u32 {
        let mut n = 0u32;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                for x in lo.x..hi.x {
                    let m = self.at(x, y, z);
                    if m != 0 {
                        cells[row + (x & 15) as usize] = m;
                        n += 1;
                    }
                }
            }
        }
        n
    }
}

/// No design (`voxel-world.ts:emptyGenerator`): a player's construction, nothing generated, its edited bricks only.
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptyGenerator;

impl VoxelGenerator for EmptyGenerator {
    fn at(&self, _x: i32, _y: i32, _z: i32) -> u8 {
        0
    }
    fn classify(&self, _lo: IVec3, _hi: IVec3) -> i16 {
        0
    }
    fn fill(&self, _lo: IVec3, _hi: IVec3, _cells: &mut [u8; BRICK_CELLS]) -> u32 {
        0
    }
}

/// A generator narrowed to a box (`volume.ts:GeneratorView`): its classification, one cell, a narrower view and its distance, the
/// same answers as the whole generator's within its box (a coarse node sampled by octants, `object-trees.ts:sampleBox`).
pub trait GeneratorView {
    /// `0` empty, `m > 0` all matter `m`, `-1` mixed or unknown, for `[lo, hi)` within its box.
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16;
    /// `at`: one cell of its box as a coarse node samples it (the plain design: a masonry's bricks are not laid there).
    fn at(&self, x: i32, y: i32, z: i32) -> u8;
    /// Narrowed again to `[lo, hi)` (within its own box).
    fn within(&self, lo: IVec3, hi: IVec3) -> Box<dyn GeneratorView + '_>;
    /// `distance`: the distance of what is left of the design in its box (voxels), when it has one.
    fn distance(&self, _x: f64, _y: f64, _z: f64) -> Option<f64> {
        None
    }
    /// Whether [`distance`](Self::distance) answers.
    fn has_distance(&self) -> bool {
        false
    }
}

/// Wrapper turning any `Fn(i32, i32, i32) -> u8` closure into a [`VoxelGenerator`].
pub struct FnGenerator<F>(pub F);

impl<F: Fn(i32, i32, i32) -> u8> VoxelGenerator for FnGenerator<F> {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        (self.0)(x, y, z)
    }
}

/// Sparse voxel volume in `16³` bricks with zero-storage uniform bricks, dirty tracking,
/// revision counter, cached histogram, and optional lock-free [`ColumnDirectory`].
#[derive(Clone)]
pub struct SparseVolume {
    pub dims: IVec3,
    pub bricks: FxHashMap<BrickKey, Brick>,
    pub uniform: FxHashMap<BrickKey, u8>,
    pub counts: FxHashMap<BrickKey, u32>,
    pub dirty: FxHashSet<BrickKey>,
    pub solid_count: u64,
    pub revision: u64,
    /// `[min_by, max_by]` brick layers written since [`take_written_y`](Self::take_written_y)
    /// when enabled (`None` = disabled).
    pub written_y: Option<[u32; 2]>,
    tally: Option<(u64, Box<[u64; 256]>)>,
    pub dir: Option<Arc<ColumnDirectory>>,
    /// What its cells show where they are not their entries' own looks (`paint.rs`): a model's own colours. A volume made of some of these
    /// cells takes it too ([`paint_from`](Self::paint_from)).
    pub paint: Option<Arc<crate::paint::Paint>>,
}

impl std::fmt::Debug for SparseVolume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseVolume")
            .field("dims", &self.dims)
            .field("bricks", &self.bricks.len())
            .field("uniform", &self.uniform.len())
            .field("solid_count", &self.solid_count)
            .field("revision", &self.revision)
            .finish()
    }
}

impl SparseVolume {
    pub fn new(dims: IVec3) -> Self {
        Self {
            dims,
            bricks: FxHashMap::default(),
            uniform: FxHashMap::default(),
            counts: FxHashMap::default(),
            dirty: FxHashSet::default(),
            solid_count: 0,
            revision: 0,
            written_y: None,
            tally: None,
            dir: None,
            paint: None,
        }
    }

    #[inline]
    pub fn inside(&self, x: i32, y: i32, z: i32) -> bool {
        x >= 0 && y >= 0 && z >= 0 && x < self.dims.x && y < self.dims.y && z < self.dims.z
    }

    #[inline]
    fn clipped_brick_cells(&self, key: BrickKey) -> u32 {
        let [bx, by, bz] = key.coords();
        let x0 = (bx as i32) * 16;
        let y0 = (by as i32) * 16;
        let z0 = (bz as i32) * 16;
        let dx = (self.dims.x - x0).clamp(0, 16) as u32;
        let dy = (self.dims.y - y0).clamp(0, 16) as u32;
        let dz = (self.dims.z - z0).clamp(0, 16) as u32;
        dx * dy * dz
    }

    #[inline]
    fn is_full_brick(&self, key: BrickKey) -> bool {
        let [bx, by, bz] = key.coords();
        (bx as i32) * 16 + 16 <= self.dims.x
            && (by as i32) * 16 + 16 <= self.dims.y
            && (bz as i32) * 16 + 16 <= self.dims.z
    }

    #[inline]
    pub(crate) fn record_write_y(&mut self, key: BrickKey) {
        if let Some(ref mut wy) = self.written_y {
            let y = key.by();
            if y < wy[0] {
                wy[0] = y;
            }
            if y > wy[1] {
                wy[1] = y;
            }
        }
    }

    /// Enable tracking the `[min_by, max_by]` brick-Y span of subsequent writes.
    pub fn enable_written_y(&mut self) {
        if self.written_y.is_none() {
            self.written_y = Some([u32::MAX, 0]);
        }
    }

    /// Take and reset the `[min_by, max_by]` written brick-Y span (`None` if no writes occurred).
    pub fn take_written_y(&mut self) -> Option<[u32; 2]> {
        let wy = self.written_y.as_mut()?;
        if wy[0] > wy[1] {
            return None;
        }
        let span = *wy;
        *wy = [u32::MAX, 0];
        Some(span)
    }

    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if !self.inside(x, y, z) {
            return 0;
        }
        let key = BrickKey::from_voxel(x, y, z);
        if let Some(b) = self.bricks.get(&key) {
            return b.get((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        }
        if !self.uniform.is_empty() {
            if let Some(&m) = self.uniform.get(&key) {
                return m;
            }
        }
        0
    }

    /// Material of a uniform brick, or `0` if absent or detailed.
    #[inline]
    pub fn uniform_at(&self, key: BrickKey) -> u8 {
        if self.uniform.is_empty() {
            0
        } else {
            self.uniform.get(&key).copied().unwrap_or(0)
        }
    }

    #[inline]
    pub fn has_brick(&self, key: BrickKey) -> bool {
        self.bricks.contains_key(&key) || (!self.uniform.is_empty() && self.uniform.contains_key(&key))
    }

    /// Return a copy of one brick's `4096` cells (filled with `0` or its uniform matter).
    pub fn brick_data(&self, key: BrickKey) -> Box<[u8; BRICK_CELLS]> {
        if let Some(b) = self.bricks.get(&key) {
            b.cells.to_box()
        } else {
            Box::new([self.uniform_at(key); BRICK_CELLS])
        }
    }

    /// Solid voxel count of brick `key`, recomputing lazily if absent from `counts`.
    pub fn brick_count(&mut self, key: BrickKey) -> u32 {
        if let Some(&n) = self.counts.get(&key) {
            return n;
        }
        let n = if let Some(b) = self.bricks.get(&key) {
            b.count_solid()
        } else if self.uniform_at(key) != 0 {
            self.clipped_brick_cells(key)
        } else {
            0
        };
        if n != 0 {
            self.counts.insert(key, n);
        }
        n
    }

    /// Read-only solid voxel count of brick `key` without mutating `counts`.
    pub fn brick_count_ref(&self, key: BrickKey) -> u32 {
        if let Some(&n) = self.counts.get(&key) {
            return n;
        }
        if let Some(b) = self.bricks.get(&key) {
            b.count_solid()
        } else if self.uniform_at(key) != 0 {
            self.clipped_brick_cells(key)
        } else {
            0
        }
    }

    /// Set a whole brick as uniform `matter` (`0` clears it).
    pub fn set_uniform(&mut self, key: BrickKey, matter: u8) {
        let old = self.brick_count(key) as u64;
        self.bricks.remove(&key);
        if matter == 0 {
            self.uniform.remove(&key);
            self.counts.remove(&key);
            self.solid_count = self.solid_count.saturating_sub(old);
        } else {
            let n = self.clipped_brick_cells(key);
            self.uniform.insert(key, matter);
            self.counts.insert(key, n);
            self.solid_count = self.solid_count.saturating_sub(old) + (n as u64);
        }
        self.revision += 1;
        self.dirty.insert(key);
        self.record_write_y(key);
        if let Some(ref d) = self.dir {
            d.bump(key);
        }
    }

    /// Insert a freshly generated detailed brick with known `solid_cells`.
    /// Promotes full `16³` bricks of one material to uniform storage automatically.
    pub fn insert_brick(&mut self, key: BrickKey, brick: Brick, solid_cells: u32) {
        let old = self.brick_count(key) as u64;
        if solid_cells == 0 {
            self.bricks.remove(&key);
            self.uniform.remove(&key);
            self.counts.remove(&key);
            self.solid_count = self.solid_count.saturating_sub(old);
            return;
        }
        if solid_cells == BRICK_CELLS as u32 && self.is_full_brick(key) {
            if let Some(m) = brick.uniform_material() {
                self.bricks.remove(&key);
                self.uniform.insert(key, m);
                self.counts.insert(key, BRICK_CELLS as u32);
                self.solid_count = self.solid_count.saturating_sub(old) + BRICK_CELLS as u64;
                return;
            }
        }
        self.uniform.remove(&key);
        self.bricks.insert(key, brick);
        self.counts.insert(key, solid_cells);
        self.solid_count = self.solid_count.saturating_sub(old) + (solid_cells as u64);
    }

    /// Replace a whole brick with detailed `cells` (`solid_hint = None` counts in one pass).
    /// Promotes full bricks of one material to uniform; empties all-zero bricks.
    pub fn replace_brick_cells(
        &mut self,
        key: BrickKey,
        cells: Box<[u8; BRICK_CELLS]>,
        solid_hint: Option<u32>,
    ) {
        let old = self.brick_count(key) as u64;
        let full = self.is_full_brick(key);
        let (n, uniform_mat) = match solid_hint {
            Some(s) if s < BRICK_CELLS as u32 => (s, None),
            _ => {
                let d0 = cells[0];
                let mut n = 0u32;
                let mut same = full;
                for &v in cells.iter() {
                    if v != 0 {
                        n += 1;
                    }
                    if v != d0 {
                        same = false;
                    }
                }
                (n, if same && n == BRICK_CELLS as u32 { Some(d0) } else { None })
            }
        };
        self.solid_count = self.solid_count.saturating_sub(old) + (n as u64);
        self.uniform.remove(&key);
        if let Some(m) = uniform_mat {
            self.bricks.remove(&key);
            self.uniform.insert(key, m);
            self.counts.insert(key, BRICK_CELLS as u32);
        } else if n > 0 {
            self.bricks.insert(key, Brick::from_box(cells));
            self.counts.insert(key, n);
        } else {
            self.bricks.remove(&key);
            self.counts.remove(&key);
        }
        self.revision += 1;
        self.dirty.insert(key);
        self.record_write_y(key);
        if let Some(ref d) = self.dir {
            d.bump(key);
        }
    }

    /// Replace a whole brick with a single material `matter` (`0` empties it).
    /// If the brick is clipped by the volume bounds, stores a detailed clipped brick.
    pub fn replace_brick_uniform(&mut self, key: BrickKey, matter: u8) {
        if matter == 0 {
            self.set_uniform(key, 0);
            return;
        }
        if self.is_full_brick(key) {
            self.set_uniform(key, matter);
            return;
        }
        let [bx, by, bz] = key.coords();
        let nx = (self.dims.x - (bx as i32) * 16).clamp(0, 16) as usize;
        let ny = (self.dims.y - (by as i32) * 16).clamp(0, 16) as usize;
        let nz = (self.dims.z - (bz as i32) * 16).clamp(0, 16) as usize;
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        let mut n = 0u32;
        for z in 0..nz {
            for y in 0..ny {
                let row = 16 * y + 256 * z;
                cells[row..row + nx].fill(matter);
                n += nx as u32;
            }
        }
        self.replace_brick_cells(key, cells, Some(n));
    }

    /// Set a single voxel `(x, y, z)` to `matter`, materializing uniform bricks on first edit
    /// and dropping newly emptied bricks.
    pub fn set(&mut self, x: i32, y: i32, z: i32, matter: u8) {
        if !self.inside(x, y, z) {
            return;
        }
        let key = BrickKey::from_voxel(x, y, z);
        if !self.bricks.contains_key(&key) {
            let u = self.uniform_at(key);
            if u != 0 {
                if u == matter {
                    return;
                }
                self.detail_uniform(key, u);
            } else {
                if matter == 0 {
                    return;
                }
                self.bricks.insert(key, Brick::new_zeroed());
                self.counts.insert(key, 0);
            }
        }

        let idx = Brick::index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        let old = self.bricks.get(&key).unwrap().cells[idx];
        if old == matter {
            return;
        }
        let cur_n = self.brick_count(key);
        let delta: i64 = (matter != 0) as i64 - (old != 0) as i64;
        let new_n = (cur_n as i64 + delta) as u32;
        if let Some(b) = self.bricks.get_mut(&key) {
            b.cells[idx] = matter;
            b.revision = b.revision.wrapping_add(1);
        }
        self.solid_count = (self.solid_count as i64 + delta) as u64;
        self.revision += 1;
        self.dirty.insert(key);
        self.record_write_y(key);
        if new_n > 0 {
            self.counts.insert(key, new_n);
        } else {
            self.bricks.remove(&key);
            self.counts.remove(&key);
        }
        if let Some(ref d) = self.dir {
            d.bump(key);
        }
    }

    /// Uniform brick `key` of matter `u` made a detailed one of the same cells (its first edit).
    fn detail_uniform(&mut self, key: BrickKey, u: u8) {
        let clipped = self.clipped_brick_cells(key);
        let mut brick = Brick::new_zeroed();
        if self.is_full_brick(key) {
            brick.cells.fill(u);
        } else {
            let [bx, by, bz] = key.coords();
            let nx = (self.dims.x - (bx as i32) * 16).clamp(0, 16) as usize;
            let ny = (self.dims.y - (by as i32) * 16).clamp(0, 16) as usize;
            let nz = (self.dims.z - (bz as i32) * 16).clamp(0, 16) as usize;
            for lz in 0..nz {
                for ly in 0..ny {
                    let row = 16 * ly + 256 * lz;
                    brick.cells[row..row + nx].fill(u);
                }
            }
        }
        self.uniform.remove(&key);
        self.bricks.insert(key, brick);
        self.counts.insert(key, clipped);
    }

    /// The matter of each of `cells` (as [`Self::get`]), into `out`: a brick looked up once for a run of cells in it (a crater's
    /// millions, `take_cells`).
    pub fn read_cells(&self, cells: &[IVec3], out: &mut Vec<u8>) {
        out.reserve(cells.len());
        let mut at: Option<(BrickKey, Option<&Brick>, u8)> = None;
        for c in cells {
            if !self.inside(c.x, c.y, c.z) {
                out.push(0);
                continue;
            }
            let key = BrickKey::from_voxel(c.x, c.y, c.z);
            let (brick, u) = match at {
                Some((k, brick, u)) if k == key => (brick, u),
                _ => {
                    let held = (key, self.bricks.get(&key), self.uniform_at(key));
                    at = Some(held);
                    (held.1, held.2)
                }
            };
            out.push(brick.map_or(u, |b| b.cells[Brick::index((c.x & 15) as usize, (c.y & 15) as usize, (c.z & 15) as usize)]));
        }
    }

    /// `cells` set to air in the order given: the volume left as [`Self::set`]`(…, 0)` one by one leaves it (its bricks and counts, the
    /// bricks' and its revisions, its dirty bricks, written rows and directory), a brick looked up once for a run of cells in it (a
    /// crater's millions, `take_cells`). The cells that held matter.
    pub fn clear_cells(&mut self, cells: &[IVec3]) -> usize {
        let mut changed = 0;
        let mut i = 0;
        while i < cells.len() {
            let c = cells[i];
            if !self.inside(c.x, c.y, c.z) {
                i += 1;
                continue;
            }
            let key = BrickKey::from_voxel(c.x, c.y, c.z);
            let mut j = i + 1;
            while j < cells.len() && self.inside(cells[j].x, cells[j].y, cells[j].z) && BrickKey::from_voxel(cells[j].x, cells[j].y, cells[j].z) == key {
                j += 1;
            }
            changed += self.clear_run(key, &cells[i..j]);
            i = j;
        }
        changed
    }

    /// Cells `run`, all in brick `key` and inside, set to air (see [`Self::clear_cells`]).
    fn clear_run(&mut self, key: BrickKey, run: &[IVec3]) -> usize {
        self.clear_in(key, |cells| {
            let mut k = 0u32;
            for c in run {
                let cell = &mut cells[Brick::index((c.x & 15) as usize, (c.y & 15) as usize, (c.z & 15) as usize)];
                k += u32::from(*cell != 0);
                *cell = 0;
            }
            k
        }) as usize
    }

    /// Cells of brick `key` set to air by `take`, which answers how many held matter: the volume left as [`Self::clear_cells`] leaves it.
    /// A uniform brick is detailed first: `take` must then take one of its cells.
    pub fn clear_in(&mut self, key: BrickKey, take: impl FnOnce(&mut [u8; BRICK_CELLS]) -> u32) -> u32 {
        if !self.bricks.contains_key(&key) {
            let u = self.uniform_at(key);
            if u == 0 {
                return 0;
            }
            self.detail_uniform(key, u);
        }
        let before = self.brick_count(key);
        let Some(b) = self.bricks.get_mut(&key) else { return 0 };
        let k = take(&mut b.cells);
        if k == 0 {
            return 0;
        }
        b.revision = b.revision.wrapping_add(k);
        self.solid_count -= u64::from(k);
        self.revision += u64::from(k);
        self.dirty.insert(key);
        self.record_write_y(key);
        if before > k {
            self.counts.insert(key, before - k);
        } else {
            self.bricks.remove(&key);
            self.counts.remove(&key);
        }
        if let Some(ref d) = self.dir {
            for _ in 0..k {
                d.bump(key);
            }
        }
        k
    }

    /// Uniform brick `key` emptied, the volume left as [`Self::clear_cells`] of its 4096 cells leaves it. The cells that held matter.
    pub fn clear_whole(&mut self, key: BrickKey) -> u32 {
        let k = if self.uniform.contains_key(&key) { self.clipped_brick_cells(key) } else { 0 };
        if k == 0 {
            return 0;
        }
        self.uniform.remove(&key);
        self.counts.remove(&key);
        self.solid_count -= u64::from(k);
        self.revision += u64::from(k);
        self.dirty.insert(key);
        self.record_write_y(key);
        if let Some(ref d) = self.dir {
            d.bump(key);
        }
        k
    }

    /// Highest solid voxel `+ 1` of column `(x, z)`, or `0` when empty.
    pub fn column_top(&self, x: i32, z: i32, from_by: Option<i32>) -> i32 {
        if x < 0 || z < 0 || x >= self.dims.x || z >= self.dims.z || self.dims.y <= 0 {
            return 0;
        }
        let max_by = (self.dims.y - 1) >> 4;
        let start_by = from_by.unwrap_or(max_by).min(max_by);
        let bx = (x >> 4) as u32;
        let bz = (z >> 4) as u32;
        let lx = (x & 15) as usize;
        let lz = (z & 15) as usize;
        for by in (0..=start_by).rev() {
            let key = BrickKey::new(bx, by as u32, bz);
            if let Some(b) = self.bricks.get(&key) {
                let top_ly = (self.dims.y - 1 - by * 16).min(15);
                for ly in (0..=top_ly).rev() {
                    if b.cells[lx + 16 * (ly as usize) + 256 * lz] != 0 {
                        return by * 16 + ly + 1;
                    }
                }
            } else if self.uniform_at(key) != 0 {
                return self.dims.y.min(by * 16 + 16);
            }
        }
        0
    }

    /// Lowest solid voxel `y` of column `(x, z)` in brick layers `[from_by, to_by]`, or `-1` if empty.
    pub fn column_bottom(&self, x: i32, z: i32, from_by: i32, to_by: i32) -> i32 {
        if x < 0 || z < 0 || x >= self.dims.x || z >= self.dims.z || self.dims.y <= 0 {
            return -1;
        }
        let bx = (x >> 4) as u32;
        let bz = (z >> 4) as u32;
        let lx = (x & 15) as usize;
        let lz = (z & 15) as usize;
        let max_by = ((self.dims.y - 1) >> 4).min(to_by);
        for by in from_by.max(0)..=max_by {
            let key = BrickKey::new(bx, by as u32, bz);
            if let Some(b) = self.bricks.get(&key) {
                let lim = (self.dims.y - by * 16).min(16);
                for ly in 0..lim {
                    if b.cells[lx + 16 * (ly as usize) + 256 * lz] != 0 {
                        return by * 16 + ly;
                    }
                }
            } else if self.uniform_at(key) != 0 {
                return by * 16;
            }
        }
        -1
    }

    /// Visit every non-air voxel `(x, y, z, matter)` across detailed and uniform bricks.
    pub fn each(&self, mut f: impl FnMut(i32, i32, i32, u8)) {
        for (&key, b) in &self.bricks {
            let [bx, by, bz] = key.coords();
            let ox = (bx as i32) * 16;
            let oy = (by as i32) * 16;
            let oz = (bz as i32) * 16;
            for (i, &m) in b.cells.iter().enumerate() {
                if m != 0 {
                    f(ox + (i & 15) as i32, oy + ((i >> 4) & 15) as i32, oz + (i >> 8) as i32, m);
                }
            }
        }
        for (&key, &m) in &self.uniform {
            if m == 0 {
                continue;
            }
            let [bx, by, bz] = key.coords();
            let ox = (bx as i32) * 16;
            let oy = (by as i32) * 16;
            let oz = (bz as i32) * 16;
            let nx = (self.dims.x - ox).clamp(0, 16);
            let ny = (self.dims.y - oy).clamp(0, 16);
            let nz = (self.dims.z - oz).clamp(0, 16);
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        f(ox + x, oy + y, oz + z, m);
                    }
                }
            }
        }
    }

    /// Attach a precomputed material histogram valid for the current revision.
    pub fn set_known_histogram(&mut self, h: [u64; 256]) {
        self.tally = Some((self.revision, Box::new(h)));
    }

    /// Cached histogram if still valid for `self.revision`.
    pub fn known_histogram(&self) -> Option<&[u64; 256]> {
        self.tally
            .as_ref()
            .filter(|(rev, _)| *rev == self.revision)
            .map(|(_, h)| h.as_ref())
    }

    /// Voxel count per material (`h[0] == 0`), cached for large volumes (`> 256` bricks).
    pub fn histogram(&mut self) -> [u64; 256] {
        if let Some(h) = self.known_histogram() {
            return *h;
        }
        let mut h = [0u64; 256];
        let mut local = [0u32; 256];
        for b in self.bricks.values() {
            local.fill(0);
            for &m in b.cells.iter() {
                local[m as usize] += 1;
            }
            for m in 1..256 {
                h[m] += local[m] as u64;
            }
        }
        for (&key, &m) in &self.uniform {
            if m != 0 {
                h[m as usize] += self.clipped_brick_cells(key) as u64;
            }
        }
        h[0] = 0;
        if self.bricks.len() + self.uniform.len() > 256 {
            self.tally = Some((self.revision, Box::new(h)));
        }
        h
    }

    /// Drop any detailed bricks whose solid count is zero.
    pub fn prune(&mut self) {
        let empty_keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|&k| self.brick_count_ref(k) == 0)
            .collect();
        for k in empty_keys {
            self.bricks.remove(&k);
            self.counts.remove(&k);
            if let Some(ref d) = self.dir {
                d.bump(k);
            }
        }
    }

    /// Dense copy of region `[lo, hi)` in `x + nx * (y + ny * z)` order.
    pub fn dense(&self, lo: IVec3, hi: IVec3) -> Vec<u8> {
        let nx = (hi.x - lo.x).max(0) as usize;
        let ny = (hi.y - lo.y).max(0) as usize;
        let nz = (hi.z - lo.z).max(0) as usize;
        let mut out = vec![0u8; nx * ny * nz];
        if nx == 0 || ny == 0 || nz == 0 {
            return out;
        }
        let bx0 = lo.x >> 4;
        let by0 = lo.y >> 4;
        let bz0 = lo.z >> 4;
        let bx1 = (hi.x - 1) >> 4;
        let by1 = (hi.y - 1) >> 4;
        let bz1 = (hi.z - 1) >> 4;
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    if bx < 0 || by < 0 || bz < 0 {
                        continue;
                    }
                    let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                    let b = self.bricks.get(&key);
                    let u = if b.is_some() { 0 } else { self.uniform_at(key) };
                    if b.is_none() && u == 0 {
                        continue;
                    }
                    let x0 = lo.x.max(bx * 16);
                    let x1 = hi.x.min(bx * 16 + 16);
                    let y0 = lo.y.max(by * 16);
                    let y1 = hi.y.min(by * 16 + 16);
                    let z0 = lo.z.max(bz * 16);
                    let z1 = hi.z.min(bz * 16 + 16);
                    for z in z0..z1 {
                        for y in y0..y1 {
                            let dst_row =
                                ((y - lo.y) as usize) * nx + ((z - lo.z) as usize) * nx * ny;
                            let dst_x0 = dst_row + (x0 - lo.x) as usize;
                            let len = (x1 - x0) as usize;
                            if u != 0 {
                                out[dst_x0..dst_x0 + len].fill(u);
                            } else if let Some(brick) = b {
                                let src_row = ((y & 15) as usize) * 16
                                    + ((z & 15) as usize) * 256
                                    + (x0 & 15) as usize;
                                out[dst_x0..dst_x0 + len]
                                    .copy_from_slice(&brick.cells[src_row..src_row + len]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Dense copy of the entire volume `[0, dims)`.
    pub fn dense_all(&self) -> Vec<u8> {
        self.dense(IVec3::ZERO, self.dims)
    }

    /// Build a volume brick-by-brick from a [`VoxelGenerator`], skipping empty bricks and
    /// storing uniform bricks without cell arrays.
    pub fn from_generator(dims: IVec3, generator: &dyn VoxelGenerator, layers: Option<[i32; 2]>) -> Self {
        let ny_max = (dims.y + 15) / 16;
        let by0 = layers.map_or(0, |l| l[0].max(0));
        let by1 = layers.map_or(ny_max, |l| l[1].min(ny_max));
        let b1 = IVec3::new((dims.x + 15) / 16, by1, (dims.z + 15) / 16);
        Self::from_generator_bricks(dims, generator, IVec3::new(0, by0, 0), b1)
    }

    /// The bricks `[b0, b1)` (brick coordinates) of a volume of `dims` from `generator` (`SparseVolume.fromGenerator`): a generator
    /// that narrows (`within`) asked for blocks of bricks split in octants, empty blocks skipped, uniform ones set at once, each
    /// octant asked of its parent's narrowed view (the same cells as brick by brick: a view's classification is its generator's);
    /// otherwise brick by brick. A large object's parts generated apart are [`absorb`](Self::absorb)ed into one.
    pub fn from_generator_bricks(dims: IVec3, generator: &dyn VoxelGenerator, b0: IVec3, b1: IVec3) -> Self {
        let mut v = Self::new(dims);
        let b1 = b1.min(IVec3::new((dims.x + 15) / 16, (dims.y + 15) / 16, (dims.z + 15) / 16));
        if b0.x < b1.x && b0.y < b1.y && b0.z < b1.z {
            let lo = b0 * 16;
            let hi = (b1 * 16).min(dims);
            match generator.within(lo, hi) {
                Some(view) => v.generate_block(dims, generator, view.as_ref(), b0, b1),
                None => {
                    for bz in b0.z..b1.z {
                        for by in b0.y..b1.y {
                            for bx in b0.x..b1.x {
                                v.generate_brick(dims, generator, bx, by, bz, None);
                            }
                        }
                    }
                }
            }
        }
        v.revision = 1;
        v
    }

    /// Block of bricks `[b0, b1)` asked of view `g` (`fromGenerator`'s `block`).
    fn generate_block(&mut self, dims: IVec3, generator: &dyn VoxelGenerator, g: &dyn GeneratorView, b0: IVec3, b1: IVec3) {
        let blo = b0 * 16;
        let bhi = (b1 * 16).min(dims);
        let k = g.classify(blo, bhi);
        if k == 0 {
            return;
        }
        if b1 - b0 == IVec3::ONE {
            self.generate_brick(dims, generator, b0.x, b0.y, b0.z, Some(k));
            return;
        }
        if k > 0 {
            for bz in b0.z..b1.z {
                for by in b0.y..b1.y {
                    for bx in b0.x..b1.x {
                        self.generate_brick(dims, generator, bx, by, bz, Some(k));
                    }
                }
            }
            return;
        }
        let n = g.within(blo, bhi);
        let mid = |a0: i32, a1: i32| if a1 - a0 > 1 { a0 + ((a1 - a0 + 1) >> 1) } else { a1 };
        let m = IVec3::new(mid(b0.x, b1.x), mid(b0.y, b1.y), mid(b0.z, b1.z));
        let halves = |a0: i32, m: i32, a1: i32| if m < a1 { vec![(a0, m), (m, a1)] } else { vec![(a0, a1)] };
        for &(za, zb) in &halves(b0.z, m.z, b1.z) {
            for &(ya, yb) in &halves(b0.y, m.y, b1.y) {
                for &(xa, xb) in &halves(b0.x, m.x, b1.x) {
                    self.generate_block(dims, generator, n.as_ref(), IVec3::new(xa, ya, za), IVec3::new(xb, yb, zb));
                }
            }
        }
    }

    /// Brick `(bx, by, bz)` from `generator`, its classification `known` when given (`fromGenerator`'s `brick`).
    fn generate_brick(&mut self, dims: IVec3, generator: &dyn VoxelGenerator, bx: i32, by: i32, bz: i32, known: Option<i16>) {
        let lo = IVec3::new(bx * 16, by * 16, bz * 16);
        let hi = IVec3::new(dims.x.min(lo.x + 16), dims.y.min(lo.y + 16), dims.z.min(lo.z + 16));
        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
        let kind = known.unwrap_or_else(|| generator.classify(lo, hi));
        if kind == 0 {
            return;
        }
        let full = hi - lo == IVec3::splat(16);
        if kind > 0 && full {
            self.uniform.insert(key, kind as u8);
            self.counts.insert(key, BRICK_CELLS as u32);
            self.solid_count += BRICK_CELLS as u64;
            return;
        }
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        let n = if kind > 0 {
            let m = kind as u8;
            let mut cnt = 0u32;
            for z in lo.z..hi.z {
                for y in lo.y..hi.y {
                    let row = ((y & 15) as usize) * 16 + ((z & 15) as usize) * 256;
                    let len = (hi.x - lo.x) as usize;
                    cells[row..row + len].fill(m);
                    cnt += len as u32;
                }
            }
            cnt
        } else {
            generator.fill(lo, hi, &mut cells)
        };
        if n == 0 {
            return;
        }
        if n == BRICK_CELLS as u32 && full {
            if let Some(m) = uniform_material_of(&cells) {
                self.uniform.insert(key, m);
                self.counts.insert(key, BRICK_CELLS as u32);
                self.solid_count += BRICK_CELLS as u64;
                return;
            }
        }
        self.bricks.insert(key, Brick::from_box(cells));
        self.counts.insert(key, n);
        self.solid_count += n as u64;
    }

    /// The bricks of `part` (generated apart, the same dims, other bricks) taken into this volume.
    pub fn absorb(&mut self, part: SparseVolume) {
        self.solid_count += part.solid_count;
        self.bricks.extend(part.bricks);
        self.uniform.extend(part.uniform);
        self.counts.extend(part.counts);
        self.revision = self.revision.max(part.revision);
    }

    pub fn from_entries(dims: IVec3, entries: impl IntoIterator<Item = (i32, i32, i32, u8)>) -> Self {
        let mut v = Self::new(dims);
        for (x, y, z, m) in entries {
            v.set(x, y, z, m);
        }
        v
    }

    pub fn entries(&self) -> Vec<(i32, i32, i32, u8)> {
        let mut out = Vec::with_capacity(self.solid_count.min(1_000_000) as usize);
        self.each(|x, y, z, m| out.push((x, y, z, m)));
        out
    }

    /// Deterministic FNV-1a 64-bit hash over all cells in `(z, y, x)` order (for exact oracle parity).
    pub fn fnv1a_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for z in 0..self.dims.z {
            for y in 0..self.dims.y {
                for x in 0..self.dims.x {
                    h ^= self.get(x, y, z) as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }
}

impl VoxelReader for SparseVolume {
    #[inline]
    fn dims(&self) -> IVec3 {
        self.dims
    }

    #[inline]
    fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        SparseVolume::get(self, x, y, z)
    }

    fn dense(&self, lo: IVec3, hi: IVec3) -> Vec<u8> {
        SparseVolume::dense(self, lo, hi)
    }

    #[inline]
    fn has_brick(&self, key: BrickKey) -> Option<bool> {
        Some(SparseVolume::has_brick(self, key))
    }

    #[inline]
    fn uniform_at(&self, key: BrickKey) -> u8 {
        SparseVolume::uniform_at(self, key)
    }
}

/// Result of generating a single brick of a [`RegionalVolume`], matching `volume.ts:regionalBrick`.
pub enum RegionalBrick {
    Empty,
    Uniform(u8),
    Cells(Box<[u8; BRICK_CELLS]>),
}

/// Generate brick `key` of a regional volume on demand.
pub fn regional_brick(
    generator: &dyn VoxelGenerator,
    dims: IVec3,
    key: BrickKey,
    force_cells: bool,
) -> RegionalBrick {
    let [bx, by, bz] = key.coords();
    let lo = IVec3::new((bx as i32) * 16, (by as i32) * 16, (bz as i32) * 16);
    let hi = IVec3::new(
        dims.x.min(lo.x + 16),
        dims.y.min(lo.y + 16),
        dims.z.min(lo.z + 16),
    );
    if hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z {
        return RegionalBrick::Empty;
    }
    let k = generator.classify(lo, hi);
    if k == 0 && !force_cells {
        return RegionalBrick::Empty;
    }
    let full = hi - lo == IVec3::splat(16);
    if k > 0 && full && !force_cells {
        return RegionalBrick::Uniform(k as u8);
    }
    let mut cells = Box::new([0u8; BRICK_CELLS]);
    if k > 0 {
        let m = k as u8;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = ((y & 15) as usize) * 16 + ((z & 15) as usize) * 256;
                cells[row..row + (hi.x - lo.x) as usize].fill(m);
            }
        }
    } else if k < 0 {
        generator.fill(lo, hi, &mut cells);
    }
    RegionalBrick::Cells(cells)
}

/// What makes a [`SparseVolume`] regional (`volume.ts:RegionalVolume` without its maps of bricks): its generator answers for the
/// bricks nobody has read yet, each generated at its first read with the deltas of its document's overrides; the volume holds the
/// generated ones only (its bricks, uniform bricks and count see what was generated, never the whole object). Edited bricks are the
/// truth for them (never generated again), compressed when given back (`stored`); the 64³ blocks edited since their record are
/// `dirty_blocks`. Its methods take the volume they keep (a world object's, shared copy-on-write): generating a brick is not an edit
/// (neither the volume's `dirty` nor its revision move).
#[derive(Clone)]
pub struct Regional {
    pub generator: Arc<dyn VoxelGenerator + Send + Sync>,
    pub known: FxHashSet<BrickKey>,
    pub edited: FxHashSet<BrickKey>,
    pub overridden: FxHashSet<BrickKey>,
    pub stored: FxHashMap<BrickKey, Vec<u8>>,
    pub dirty_blocks: FxHashSet<ChunkKey>,
    pub pending: FxHashMap<BrickKey, Vec<(i32, i32, i32, u8)>>,
    classed: FxHashMap<BrickKey, bool>,
    base: u64,
    bias: u64,
}

impl std::fmt::Debug for Regional {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Regional")
            .field("known", &self.known.len())
            .field("edited", &self.edited.len())
            .field("stored", &self.stored.len())
            .field("pending", &self.pending.len())
            .finish()
    }
}

impl Regional {
    /// The bookkeeping of volume `v` (empty, its dims the object's) generated by `generator`, its document's `deltas` (cells set over
    /// the design, `voxelOverrides`) applied as their bricks are generated. `v` counts one cell while nothing is read yet (`bias`:
    /// something to draw), none for a design classified empty.
    pub fn new(
        v: &mut SparseVolume,
        generator: Arc<dyn VoxelGenerator + Send + Sync>,
        deltas: impl IntoIterator<Item = (i32, i32, i32, u8)>,
    ) -> Self {
        let mut pending: FxHashMap<BrickKey, Vec<(i32, i32, i32, u8)>> = FxHashMap::default();
        for (x, y, z, m) in deltas {
            pending.entry(BrickKey::from_voxel(x, y, z)).or_default().push((x, y, z, m));
        }
        let base = if generator.classify(IVec3::ZERO, v.dims) == 0 { 0 } else { 1 };
        v.solid_count = base;
        Self {
            generator,
            known: FxHashSet::default(),
            edited: FxHashSet::default(),
            overridden: FxHashSet::default(),
            stored: FxHashMap::default(),
            dirty_blocks: FxHashSet::default(),
            pending,
            classed: FxHashMap::default(),
            base,
            bias: base,
        }
    }

    /// Real cells arriving replace the bias.
    #[inline]
    fn unbias(&mut self, v: &mut SparseVolume) {
        v.solid_count = v.solid_count.saturating_sub(self.bias);
        self.bias = 0;
    }

    /// Brick `cells` installed for `key`: uniform when it is one matter, nothing when empty.
    fn install(&mut self, v: &mut SparseVolume, key: BrickKey, cells: Box<[u8; BRICK_CELLS]>) {
        self.unbias(v);
        let n = count_solid_cells(&cells);
        if n == 0 {
            return;
        }
        if n == BRICK_CELLS as u32 {
            if let Some(m) = uniform_material_of(&cells) {
                v.uniform.insert(key, m);
                v.counts.insert(key, BRICK_CELLS as u32);
                v.solid_count += BRICK_CELLS as u64;
                return;
            }
        }
        v.bricks.insert(key, Brick::from_box(cells));
        v.counts.insert(key, n);
        v.solid_count += n as u64;
    }

    /// A generated brick placed (its deltas over it).
    fn place(&mut self, v: &mut SparseVolume, key: BrickKey, rb: RegionalBrick, deltas: Option<&[(i32, i32, i32, u8)]>) {
        match rb {
            RegionalBrick::Empty => {}
            RegionalBrick::Uniform(m) => {
                self.unbias(v);
                v.uniform.insert(key, m);
                v.counts.insert(key, BRICK_CELLS as u32);
                v.solid_count += BRICK_CELLS as u64;
            }
            RegionalBrick::Cells(mut cells) => {
                if let Some(list) = deltas {
                    for &(x, y, z, m) in list {
                        cells[Brick::index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)] = m;
                    }
                }
                self.install(v, key, cells);
            }
        }
    }

    /// Whether brick `key` may hold matter, never generating it (`mayHold`): what it holds when known, else its design's
    /// classification; an edited, stored or overridden brick may.
    pub fn may_hold(&mut self, v: &SparseVolume, key: BrickKey) -> bool {
        if self.known.contains(&key) {
            return v.has_brick(key);
        }
        if self.stored.contains_key(&key) || self.pending.contains_key(&key) {
            return true;
        }
        if let Some(&may) = self.classed.get(&key) {
            return may;
        }
        let may = self.classify_brick(v.dims, key) != 0;
        self.classed.insert(key, may);
        may
    }

    /// Its design's classification of brick `key` (`0` empty, a matter, `-1`), out of the volume empty.
    pub fn classify_brick(&self, dims: IVec3, key: BrickKey) -> i16 {
        let [bx, by, bz] = key.coords();
        let lo = IVec3::new((bx as i32) * 16, (by as i32) * 16, (bz as i32) * 16);
        let hi = IVec3::new(dims.x.min(lo.x + 16), dims.y.min(lo.y + 16), dims.z.min(lo.z + 16));
        if hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z {
            return 0;
        }
        self.generator.classify(lo, hi)
    }

    /// Whether brick `key` is generated (or edited) now.
    #[inline]
    pub fn is_known(&self, key: BrickKey) -> bool {
        self.known.contains(&key)
    }

    /// Brick `key` generated now if it was not (its deltas applied), an edited one brought back from its runs; never an edit.
    pub fn ensure(&mut self, v: &mut SparseVolume, key: BrickKey) {
        if self.known.contains(&key) {
            return;
        }
        self.known.insert(key);
        if let Some(rle) = self.stored.remove(&key) {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            decode_brick_rle(&rle, &mut cells);
            self.install(v, key, cells);
            return;
        }
        let deltas = self.pending.remove(&key);
        if deltas.is_some() {
            self.overridden.insert(key);
        }
        let rb = regional_brick(self.generator.as_ref(), v.dims, key, deltas.is_some());
        self.place(v, key, rb, deltas.as_deref());
    }

    /// Whether brick `key` would be generated by [`ensure`](Self::ensure) (not known, neither edited nor overridden): one another
    /// thread may generate and [`adopt`](Self::adopt) give.
    pub fn wants(&self, key: BrickKey) -> bool {
        !self.known.contains(&key) && !self.stored.contains_key(&key) && !self.pending.contains_key(&key)
    }

    /// Brick `key` generated elsewhere ([`regional_brick`] on another thread), placed as [`ensure`](Self::ensure) places it; nothing
    /// when it is known by now or is not the generator's alone.
    pub fn adopt(&mut self, v: &mut SparseVolume, key: BrickKey, rb: RegionalBrick) {
        if !self.wants(key) {
            return;
        }
        self.known.insert(key);
        self.place(v, key, rb, None);
    }

    /// Every brick of box `[lo, hi)` (voxels) generated.
    pub fn ensure_range(&mut self, v: &mut SparseVolume, lo: IVec3, hi: IVec3) {
        let lo = lo.max(IVec3::ZERO);
        let hi = hi.min(v.dims);
        if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z {
            return;
        }
        for bz in (lo.z >> 4)..=((hi.z - 1) >> 4) {
            for by in (lo.y >> 4)..=((hi.y - 1) >> 4) {
                for bx in (lo.x >> 4)..=((hi.x - 1) >> 4) {
                    self.ensure(v, BrickKey::new(bx as u32, by as u32, bz as u32));
                }
            }
        }
    }

    /// The bricks of box `[lo, hi)` (voxels) not known yet that may hold matter ([`may_hold`](Self::may_hold)): those
    /// [`ensure`](Self::ensure) would generate there with something in them.
    pub fn wanted_in(&mut self, v: &SparseVolume, lo: IVec3, hi: IVec3, out: &mut Vec<BrickKey>) {
        let lo = lo.max(IVec3::ZERO);
        let hi = hi.min(v.dims);
        if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z {
            return;
        }
        for bz in (lo.z >> 4)..=((hi.z - 1) >> 4) {
            for by in (lo.y >> 4)..=((hi.y - 1) >> 4) {
                for bx in (lo.x >> 4)..=((hi.x - 1) >> 4) {
                    let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                    if !self.known.contains(&key) && self.may_hold(v, key) {
                        out.push(key);
                    }
                }
            }
        }
    }

    /// Cell `(x, y, z)` as [`get`](Self::get) reads it, its brick never generated for it (`peek`): a known brick read, else its
    /// design's cell (a stored or overridden brick read as it is, without keeping it).
    pub fn peek(&self, v: &SparseVolume, x: i32, y: i32, z: i32) -> u8 {
        if !v.inside(x, y, z) {
            return 0;
        }
        let key = BrickKey::from_voxel(x, y, z);
        if self.known.contains(&key) {
            return v.get(x, y, z);
        }
        if let Some(rle) = self.stored.get(&key) {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            decode_brick_rle(rle, &mut cells);
            return cells[Brick::index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)];
        }
        if let Some(list) = self.pending.get(&key) {
            if let Some(&(_, _, _, m)) = list.iter().rev().find(|d| d.0 == x && d.1 == y && d.2 == z) {
                return m;
            }
        }
        self.generator.at(x, y, z)
    }

    pub fn get(&mut self, v: &mut SparseVolume, x: i32, y: i32, z: i32) -> u8 {
        if !v.inside(x, y, z) {
            return 0;
        }
        self.ensure(v, BrickKey::from_voxel(x, y, z));
        v.get(x, y, z)
    }

    /// Cell `(x, y, z)` set to `matter`, its brick generated first: an edit (the brick edited, its block dirty).
    pub fn set(&mut self, v: &mut SparseVolume, x: i32, y: i32, z: i32, matter: u8) {
        if !v.inside(x, y, z) {
            return;
        }
        let key = BrickKey::from_voxel(x, y, z);
        self.ensure(v, key);
        let rev = v.revision;
        v.set(x, y, z, matter);
        if v.revision == rev {
            return;
        }
        self.edited.insert(key);
        self.dirty_blocks.insert(ChunkKey::from_voxel(x, y, z));
    }

    /// Brick `key` about to be replaced whole: never generated for it.
    fn replacing(&mut self, v: &mut SparseVolume, key: BrickKey) {
        if !self.known.contains(&key) {
            self.known.insert(key);
            self.stored.remove(&key);
            self.pending.remove(&key);
        }
        self.unbias(v);
    }

    pub fn replace_brick_cells(&mut self, v: &mut SparseVolume, key: BrickKey, cells: Box<[u8; BRICK_CELLS]>, solid_hint: Option<u32>) {
        self.replacing(v, key);
        v.replace_brick_cells(key, cells, solid_hint);
        self.edited.insert(key);
        self.dirty_blocks.insert(key.chunk_key());
    }

    pub fn replace_brick_uniform(&mut self, v: &mut SparseVolume, key: BrickKey, matter: u8) {
        self.replacing(v, key);
        v.replace_brick_uniform(key, matter);
        self.edited.insert(key);
        self.dirty_blocks.insert(key.chunk_key());
    }

    /// Bricks written in `v` by whatever wrote them (its `dirty` keys, taken): edited from now on. A brick written without being
    /// generated first is the truth as written (as a brick replaced whole).
    pub fn note_written(&mut self, v: &mut SparseVolume) -> Vec<BrickKey> {
        let keys: Vec<BrickKey> = v.dirty.drain().collect();
        for &key in &keys {
            if !self.known.contains(&key) {
                self.known.insert(key);
                self.stored.remove(&key);
                self.pending.remove(&key);
            }
            self.edited.insert(key);
            self.dirty_blocks.insert(key.chunk_key());
        }
        keys
    }

    /// Bricks given back except where `keep(key)` (`evict`): generated ones dropped (generated again when read), edited ones
    /// compressed. Returns the bricks dropped.
    pub fn evict(&mut self, v: &mut SparseVolume, mut keep: impl FnMut(BrickKey) -> bool) -> usize {
        let candidates: Vec<BrickKey> = self.known.iter().copied().collect();
        let mut evicted = 0usize;
        for key in candidates {
            if keep(key) {
                continue;
            }
            if self.edited.contains(&key) {
                let data = v.brick_data(key);
                self.stored.insert(key, encode_brick_vec(&data));
            }
            let c = v.counts.remove(&key).unwrap_or(0) as u64;
            v.solid_count = v.solid_count.saturating_sub(c);
            v.bricks.remove(&key);
            v.uniform.remove(&key);
            self.known.remove(&key);
            evicted += 1;
        }
        // (still drawable while something is there to read again)
        if v.solid_count < 1 && (self.base > 0 || !self.stored.is_empty()) {
            self.bias = 1 - v.solid_count;
            v.solid_count = 1;
        }
        evicted
    }

    /// Edited bricks as `(key, runs)`, those of 64³ block `block` only when given (records per block), by key.
    pub fn edited_bricks(&self, v: &SparseVolume, block: Option<ChunkKey>) -> Vec<(BrickKey, Vec<u8>)> {
        let mut keys: Vec<BrickKey> =
            self.edited.iter().copied().filter(|k| block.is_none_or(|b| k.chunk_key() == b)).collect();
        keys.sort_unstable();
        keys.into_iter()
            .map(|key| {
                let rle = if self.known.contains(&key) {
                    encode_brick_vec(&v.brick_data(key))
                } else if let Some(s) = self.stored.get(&key) {
                    s.clone()
                } else {
                    encode_brick_vec(&[0u8; BRICK_CELLS])
                };
                (key, rle)
            })
            .collect()
    }

    /// Edited bricks read back (`(key, runs)`: a record, a save): the truth for those bricks from now on.
    pub fn load_bricks(&mut self, v: &mut SparseVolume, entries: impl IntoIterator<Item = (BrickKey, Vec<u8>)>) {
        for (key, rle) in entries {
            self.edited.insert(key);
            if !self.known.contains(&key) {
                self.stored.insert(key, rle);
                continue;
            }
            let c = v.counts.remove(&key).unwrap_or(0) as u64;
            v.solid_count = v.solid_count.saturating_sub(c);
            v.bricks.remove(&key);
            v.uniform.remove(&key);
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            decode_brick_rle(&rle, &mut cells);
            self.install(v, key, cells);
            v.dirty.insert(key);
            v.revision += 1;
            v.record_write_y(key);
        }
        if v.solid_count < 1 && !self.stored.is_empty() {
            self.bias = 1 - v.solid_count;
            v.solid_count = 1;
        }
    }
}

/// A regional volume owning its bricks (`volume.ts:RegionalVolume`): a [`SparseVolume`] and its [`Regional`] bookkeeping.
pub struct RegionalVolume {
    pub volume: SparseVolume,
    pub regional: Regional,
}

impl RegionalVolume {
    pub fn new(
        dims: IVec3,
        generator: Arc<dyn VoxelGenerator + Send + Sync>,
        deltas: impl IntoIterator<Item = (i32, i32, i32, u8)>,
    ) -> Self {
        let mut volume = SparseVolume::new(dims);
        let regional = Regional::new(&mut volume, generator, deltas);
        Self { volume, regional }
    }

    #[inline]
    pub fn dims(&self) -> IVec3 {
        self.volume.dims
    }

    #[inline]
    pub fn solid_count(&self) -> u64 {
        self.volume.solid_count
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.volume.revision
    }

    pub fn may_hold(&mut self, key: BrickKey) -> bool {
        self.regional.may_hold(&self.volume, key)
    }

    pub fn ensure(&mut self, key: BrickKey) {
        self.regional.ensure(&mut self.volume, key);
    }

    pub fn adopt(&mut self, key: BrickKey, rb: RegionalBrick) {
        self.regional.adopt(&mut self.volume, key, rb);
    }

    pub fn ensure_range(&mut self, lo: IVec3, hi: IVec3) {
        self.regional.ensure_range(&mut self.volume, lo, hi);
    }

    pub fn peek(&self, x: i32, y: i32, z: i32) -> u8 {
        self.regional.peek(&self.volume, x, y, z)
    }

    pub fn get(&mut self, x: i32, y: i32, z: i32) -> u8 {
        self.regional.get(&mut self.volume, x, y, z)
    }

    pub fn set(&mut self, x: i32, y: i32, z: i32, matter: u8) {
        self.regional.set(&mut self.volume, x, y, z, matter);
    }

    pub fn replace_brick_cells(&mut self, key: BrickKey, cells: Box<[u8; BRICK_CELLS]>, solid_hint: Option<u32>) {
        self.regional.replace_brick_cells(&mut self.volume, key, cells, solid_hint);
    }

    pub fn replace_brick_uniform(&mut self, key: BrickKey, matter: u8) {
        self.regional.replace_brick_uniform(&mut self.volume, key, matter);
    }

    pub fn evict(&mut self, keep: impl FnMut(BrickKey) -> bool) -> usize {
        self.regional.evict(&mut self.volume, keep)
    }

    pub fn edited_bricks(&self, block: Option<ChunkKey>) -> Vec<(BrickKey, Vec<u8>)> {
        self.regional.edited_bricks(&self.volume, block)
    }

    pub fn load_bricks(&mut self, entries: impl IntoIterator<Item = (BrickKey, Vec<u8>)>) {
        self.regional.load_bricks(&mut self.volume, entries);
    }

    pub fn dense(&mut self, lo: IVec3, hi: IVec3) -> Vec<u8> {
        self.ensure_range(lo, hi);
        self.volume.dense(lo, hi)
    }

    pub fn column_top(&mut self, x: i32, z: i32, from_by: Option<i32>) -> i32 {
        self.ensure_range(IVec3::new(x, 0, z), IVec3::new(x + 1, self.volume.dims.y, z + 1));
        self.volume.column_top(x, z, from_by)
    }

    pub fn column_bottom(&mut self, x: i32, z: i32) -> i32 {
        self.ensure_range(IVec3::new(x, 0, z), IVec3::new(x + 1, self.volume.dims.y, z + 1));
        self.volume.column_bottom(x, z, 0, i32::MAX)
    }
}

/// Vertical hull of a volume for terrain `replace` placement:
/// per `(x, z)` column (`x + nx * z`), `[lo, hi)` spans from the lowest to highest cell
/// that is solid or horizontally enclosed by solid matter (`lo = -1` outside the hull).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerticalHull {
    pub lo: Vec<i16>,
    pub hi: Vec<i16>,
    pub nx: usize,
    pub nz: usize,
}

/// Compute the vertical hull of `volume` using per-slice border flood-fill with
/// identical-slice run caching, matching `volume.ts:verticalHull`.
pub fn vertical_hull(volume: &SparseVolume) -> VerticalHull {
    let nx = volume.dims.x.max(0) as usize;
    let ny = volume.dims.y.max(0) as usize;
    let nz = volume.dims.z.max(0) as usize;
    let n = nx * nz;
    let mut lo = vec![-1i16; n];
    let mut hi = vec![0i16; n];
    if n == 0 || ny == 0 {
        return VerticalHull { lo, hi, nx, nz };
    }

    let mut outside = vec![0u8; n];
    let mut slice = vec![0u8; n];
    let mut last = vec![0u8; n];
    let mut queue = vec![0usize; n];
    let mut cells: Vec<usize> = Vec::with_capacity(n);

    let mut have = false;
    let mut run: i32 = -1;
    let mut end: i32 = -1;

    let flush = |run: &mut i32, end: i32, cells: &[usize], lo: &mut [i16], hi: &mut [i16]| {
        if *run >= 0 {
            let r16 = *run as i16;
            let e16 = end as i16;
            for &i in cells {
                if lo[i] < 0 {
                    lo[i] = r16;
                }
                hi[i] = e16;
            }
            *run = -1;
        }
    };

    let nby = (ny + BRICK - 1) / BRICK;
    let nbx = (nx + BRICK - 1) / BRICK;
    let nbz = (nz + BRICK - 1) / BRICK;

    for by in 0..nby {
        let mut layer: Vec<(usize, usize, Option<&[u8; BRICK_CELLS]>)> = Vec::new();
        for bz in 0..nbz {
            for bx in 0..nbx {
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                if let Some(b) = volume.bricks.get(&key) {
                    layer.push((bx * 16, bz * 16, Some(&b.cells)));
                } else if volume.uniform_at(key) != 0 {
                    layer.push((bx * 16, bz * 16, None));
                }
            }
        }
        let mut full = true;
        let y_end = ny.min(by * 16 + 16);
        for y in (by * 16)..y_end {
            if layer.is_empty() {
                have = false;
                flush(&mut run, end, &cells, &mut lo, &mut hi);
                continue;
            }
            slice.fill(0);
            let mut any = false;
            for &(x0, z0, brick_opt) in &layer {
                let x1 = nx.min(x0 + 16);
                let z1 = nz.min(z0 + 16);
                match brick_opt {
                    None => {
                        any = true;
                        for z in z0..z1 {
                            let row = nx * z;
                            slice[row + x0..row + x1].fill(1);
                        }
                    }
                    Some(b) => {
                        for z in z0..z1 {
                            let row = nx * z;
                            let src = 16 * (y & 15) + 256 * (z & 15);
                            for x in x0..x1 {
                                let v = (b[src + (x & 15)] != 0) as u8;
                                slice[row + x] = v;
                                any |= v != 0;
                            }
                        }
                    }
                }
            }
            if !any {
                have = false;
                flush(&mut run, end, &cells, &mut lo, &mut hi);
                continue;
            }

            let mut same = have;
            if same && full {
                same = slice == last;
            } else if same {
                'cmp: for &(x0, z0, _) in &layer {
                    let x1 = nx.min(x0 + 16);
                    let z1 = nz.min(z0 + 16);
                    for z in z0..z1 {
                        let start = nx * z + x0;
                        let stop = nx * z + x1;
                        if slice[start..stop] != last[start..stop] {
                            same = false;
                            break 'cmp;
                        }
                    }
                }
            }
            full = false;

            if !same {
                flush(&mut run, end, &cells, &mut lo, &mut hi);
                outside.fill(0);
                let mut tail = 0usize;
                let mut seed = |i: usize| {
                    if outside[i] == 0 && slice[i] == 0 {
                        outside[i] = 1;
                        queue[tail] = i;
                        tail += 1;
                    }
                };
                for x in 0..nx {
                    seed(x);
                    seed(x + nx * (nz - 1));
                }
                for z in 0..nz {
                    seed(nx * z);
                    seed(nx - 1 + nx * z);
                }
                let mut head = 0usize;
                while head < tail {
                    let i = queue[head];
                    head += 1;
                    let x = i % nx;
                    if x > 0 && outside[i - 1] == 0 && slice[i - 1] == 0 {
                        outside[i - 1] = 1;
                        queue[tail] = i - 1;
                        tail += 1;
                    }
                    if x + 1 < nx && outside[i + 1] == 0 && slice[i + 1] == 0 {
                        outside[i + 1] = 1;
                        queue[tail] = i + 1;
                        tail += 1;
                    }
                    if i >= nx && outside[i - nx] == 0 && slice[i - nx] == 0 {
                        outside[i - nx] = 1;
                        queue[tail] = i - nx;
                        tail += 1;
                    }
                    if i + nx < n && outside[i + nx] == 0 && slice[i + nx] == 0 {
                        outside[i + nx] = 1;
                        queue[tail] = i + nx;
                        tail += 1;
                    }
                }
                last.copy_from_slice(&slice);
                have = true;
                cells.clear();
                for (i, &out_flag) in outside.iter().enumerate() {
                    if out_flag == 0 {
                        cells.push(i);
                    }
                }
            }

            if run < 0 {
                run = y as i32;
            }
            end = (y + 1) as i32;
        }
    }
    flush(&mut run, end, &cells, &mut lo, &mut hi);
    VerticalHull { lo, hi, nx, nz }
}
