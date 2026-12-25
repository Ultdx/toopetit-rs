//! Transactional voxel edits (`modify-volume/v1`, `create-structure/v1`, `undo/v1`, `redo/v1`).
//!
//! Bounded history (64 entries / 64 MB) storing only affected brick snapshots so large worlds
//! can undo/redo cleanly with strict revision conflict checks and 100% English diagnostics.

use std::collections::VecDeque;

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::{BRICK_CELLS, Brick, BrickKey, SparseVolume, VOXEL as VOXEL_SIZE_M};

use crate::commands::{ModifyOp, ModifyShape};
use crate::shape_raster::ShapeRaster;
use crate::taken::Taken;

pub const MAX_TRANSACTIONS: usize = 64;
/// The cells a `modify-volume/v1` shape covers at most (`MAX_CELLS`), and for regional targets (`MAX_REGIONAL_CELLS`).
pub const MAX_CELLS: f64 = 8_000_000.0;
pub const MAX_REGIONAL_CELLS: f64 = 64_000_000.0;
pub const MAX_LOG_BYTES: usize = 64 * 1024 * 1024;

/// Snapshot of a brick before/after a transactional edit.
#[derive(Clone)]
pub enum BrickState {
    Empty,
    Uniform(u8),
    Dense(Box<[u8; BRICK_CELLS]>, u32),
}

impl BrickState {
    pub fn capture(vol: &SparseVolume, key: BrickKey) -> Self {
        if let Some(&u) = vol.uniform.get(&key) {
            Self::Uniform(u)
        } else if let Some(b) = vol.bricks.get(&key) {
            let count = vol.counts.get(&key).copied().unwrap_or(0);
            Self::Dense(Box::new(*b.cells), count)
        } else {
            Self::Empty
        }
    }

    pub fn restore(&self, vol: &mut SparseVolume, key: BrickKey) {
        match self {
            Self::Empty => vol.set_uniform(key, 0),
            Self::Uniform(m) => vol.set_uniform(key, *m),
            Self::Dense(cells, count) => {
                vol.insert_brick(key, Brick::from_box(cells.clone()), *count);
            }
        }
    }

    fn cells(&self) -> Box<[u8; BRICK_CELLS]> {
        match self {
            Self::Empty => Box::new([0; BRICK_CELLS]),
            Self::Uniform(m) => Box::new([*m; BRICK_CELLS]),
            Self::Dense(cells, _) => cells.clone(),
        }
    }

    /// The edit that left `edited` where this was taken back: the cells it changed, those changed again since left as they are (a piece
    /// that went away with them, sand that ran in: their matter never comes twice).
    pub fn put_back(&self, edited: &Self, vol: &mut SparseVolume, key: BrickKey) {
        let (mut now, then, old) = (Self::capture(vol, key).cells(), edited.cells(), self.cells());
        if now == then {
            return self.restore(vol, key);
        }
        for i in 0..BRICK_CELLS {
            if old[i] != then[i] && now[i] == then[i] {
                now[i] = old[i];
            }
        }
        vol.replace_brick_cells(key, now, None);
    }

    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::Uniform(_) => 16,
            Self::Dense(_, _) => BRICK_CELLS + 24,
        }
    }
}

/// Target volume for a brick snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetVolume {
    Object(ObjectId),
    Column(i32, i32),
}

/// Single brick delta within a transaction.
#[derive(Clone)]
pub struct BrickDelta {
    pub target: TargetVolume,
    pub key: BrickKey,
    /// The base (voxels from the terrain's origin) of the column `key` counts from: one that left comes back over another, sometimes.
    pub base: i32,
    pub before: BrickState,
    pub after: BrickState,
    pub expected_revision_after: u64,
}

impl BrickDelta {
    /// Its brick in its column as it stands now, over `base` and `height` voxels high; `None` when it goes no more so far.
    pub(crate) fn key_in(&self, base: i32, height: i32) -> Option<BrickKey> {
        let [x, y, z] = self.key.coords();
        let y = y as i32 + (self.base - base).div_euclid(16);
        (y >= 0 && y * 16 < height).then(|| BrickKey::new(x, y as u32, z))
    }
}

/// Reversible transaction log entry.
#[derive(Clone)]
pub struct TransactionEntry {
    pub id: u64,
    pub label: String,
    pub deltas: Vec<BrickDelta>,
    /// A slice's: what it parted.
    pub slice: Option<Box<crate::cut_body::SliceUndo>>,
    /// Objects put down together, or taken out.
    pub objects: Option<Box<ObjectsEdit>>,
    /// What it holds: given to [`TransactionLog::push`], what its objects do; its deltas are counted there.
    pub bytes: usize,
}

/// What an edit did to whole objects: those it left in the world, those it took out of it (kept as they were). Undone, the ones go and the
/// others are put back: the same edit the other way.
#[derive(Clone, Default)]
pub struct ObjectsEdit {
    pub there: Vec<ObjectId>,
    pub gone: Vec<crate::object::VoxelObject>,
}

/// Bounded undo/redo transaction log.
#[derive(Default)]
pub struct TransactionLog {
    pub undo_stack: VecDeque<TransactionEntry>,
    pub redo_stack: Vec<TransactionEntry>,
    pub total_bytes: usize,
    next_id: u64,
    /// Who the next entries are (`VoxelWorld::command_player`, set around each command: `""` the local player), and each entry's
    /// author by its id: a player undoes and redoes its own edits only (`transactions.ts`'s author, phase 8.3).
    pub author: String,
    authors: rustc_hash::FxHashMap<u64, String>,
}

impl TransactionLog {
    /// The author of entry `id` (`""`: the local player's, or none known).
    pub fn author_of(&self, id: u64) -> &str {
        self.authors.get(&id).map_or("", |s| s.as_str())
    }

    /// The last entry `author` made that can be undone, taken out of the log.
    pub fn pop_undo_of(&mut self, author: &str) -> Option<TransactionEntry> {
        let at = self.undo_stack.iter().rposition(|e| self.authors.get(&e.id).map_or("", |s| s.as_str()) == author)?;
        let entry = self.undo_stack.remove(at)?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    /// The last entry `author` undid, taken out of the redo stack.
    pub fn pop_redo_of(&mut self, author: &str) -> Option<TransactionEntry> {
        let at = self.redo_stack.iter().rposition(|e| self.authors.get(&e.id).map_or("", |s| s.as_str()) == author)?;
        Some(self.redo_stack.remove(at))
    }

    /// Column `(cx, cz)` grew: its bricks moved up by `layers` (their deltas follow them), and a strict undo still holds where it
    /// held before the growth (its cells did not change).
    pub fn shift_column(&mut self, cx: i32, cz: i32, layers: u32, revision_before: u64, revision_after: u64) {
        let stacks = self.undo_stack.iter_mut().chain(self.redo_stack.iter_mut());
        for entry in stacks {
            for d in &mut entry.deltas {
                if d.target != TargetVolume::Column(cx, cz) {
                    continue;
                }
                if layers > 0 {
                    let [x, y, z] = d.key.coords();
                    d.key = BrickKey::new(x, y + layers, z);
                    d.base -= layers as i32 * 16;
                }
                if d.expected_revision_after == revision_before {
                    d.expected_revision_after = revision_after;
                }
            }
        }
    }

    pub fn new() -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            total_bytes: 0,
            next_id: 1,
            author: String::new(),
            authors: rustc_hash::FxHashMap::default(),
        }
    }

    pub fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn push(&mut self, mut entry: TransactionEntry) {
        entry.bytes += entry
            .deltas
            .iter()
            .map(|d| d.before.approx_bytes() + d.after.approx_bytes() + 40)
            .sum::<usize>()
            + 128;
        // (a new edit forgets what its author undid; the others' redo stays theirs)
        if self.authors.is_empty() && self.author.is_empty() {
            self.redo_stack.clear();
        } else {
            let (authors, me) = (&self.authors, self.author.as_str());
            self.redo_stack.retain(|e| authors.get(&e.id).map_or("", |s| s.as_str()) != me);
        }
        if !self.author.is_empty() {
            self.authors.insert(entry.id, self.author.clone());
        }
        self.total_bytes += entry.bytes;
        self.undo_stack.push_back(entry);
        // (the last one is kept whatever it holds, as the oracle's)
        while self.undo_stack.len() > MAX_TRANSACTIONS || (self.total_bytes > MAX_LOG_BYTES && self.undo_stack.len() > 1) {
            if let Some(old) = self.undo_stack.pop_front() {
                self.authors.remove(&old.id);
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            } else {
                break;
            }
        }
    }

    pub fn pop_undo(&mut self) -> Option<TransactionEntry> {
        let entry = self.undo_stack.pop_back()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    pub fn push_redo(&mut self, entry: TransactionEntry) {
        self.redo_stack.push(entry);
    }

    pub fn pop_redo(&mut self) -> Option<TransactionEntry> {
        self.redo_stack.pop()
    }

    pub fn push_undo_restored(&mut self, entry: TransactionEntry) {
        self.total_bytes += entry.bytes;
        self.undo_stack.push_back(entry);
    }
}

/// Compute world-space AABB `(min, max)` of a [`ModifyShape`].
pub fn shape_world_aabb(shape: &ModifyShape) -> (DVec3, DVec3) {
    match *shape {
        ModifyShape::Sphere { center, radius_m } => {
            let c = DVec3::from_array(center);
            let r = DVec3::splat(radius_m.abs());
            (c - r, c + r)
        }
        ModifyShape::Box { min, max } => {
            let a = DVec3::from_array(min);
            let b = DVec3::from_array(max);
            (a.min(b), a.max(b))
        }
        ModifyShape::Blade { center, normal, half_width_m, half_thickness_m } => {
            // (a cylinder turned: its half thickness along its axis, its disc as it is seen from each side)
            let (c, n) = (DVec3::from_array(center), DVec3::from_array(normal).normalize_or_zero());
            let r = half_thickness_m.abs() * n.abs() + half_width_m.abs() * (1.0 - n * n).max(DVec3::ZERO).map(f64::sqrt) + SLAB_NEAR;
            (c - r, c + r)
        }
        ModifyShape::Slab { center, half_extents, rotation } => {
            let c = DVec3::from_array(center);
            let r = slab_axes(rotation).iter().zip(half_extents).map(|(a, h)| a.abs() * h.abs()).sum::<DVec3>() + SLAB_NEAR;
            (c - r, c + r)
        }
    }
}

/// A cell whose centre is this near a face of a slab (m) is in it: right on the face two of them share, the arithmetic could leave it out of both.
pub(crate) const SLAB_NEAR: f64 = 1e-9;

/// The axes of a slab in the world, each a unit.
pub(crate) fn slab_axes(rotation: [f64; 4]) -> [DVec3; 3] {
    let q = DQuat::from_array(rotation).normalize();
    [DVec3::X, DVec3::Y, DVec3::Z].map(|a| q * a)
}

/// Point containment test in world metres for [`ModifyShape`].
#[inline]
pub fn shape_contains(shape: &ModifyShape, p: DVec3) -> bool {
    match *shape {
        ModifyShape::Sphere { center, radius_m } => {
            let d = p - DVec3::from_array(center);
            d.length_squared() <= radius_m * radius_m
        }
        ModifyShape::Box { min, max } => {
            let lo = DVec3::from_array(min).min(DVec3::from_array(max));
            let hi = DVec3::from_array(min).max(DVec3::from_array(max));
            p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z
        }
        ModifyShape::Blade {
            center,
            normal,
            half_width_m,
            half_thickness_m,
        } => {
            let d = p - DVec3::from_array(center);
            let n = DVec3::from_array(normal).normalize_or_zero();
            let along = d.dot(n).abs();
            if along > half_thickness_m {
                return false;
            }
            let perp2 = (d - n * d.dot(n)).length_squared();
            perp2 <= half_width_m * half_width_m
        }
        ModifyShape::Slab { center, half_extents, rotation } => {
            let d = p - DVec3::from_array(center);
            slab_axes(rotation).iter().zip(half_extents).all(|(a, h)| d.dot(*a).abs() <= h.abs() + SLAB_NEAR)
        }
    }
}

/// The voxels `[lo, hi]` (both in) of a volume of dimensions `dims` at `origin`, turned by `rotation`, the box of `shape` can meet.
fn voxels_under(dims: glam::IVec3, origin: DVec3, rotation: glam::DQuat, shape: &ModifyShape) -> Option<([i32; 3], [i32; 3])> {
    let (wlo, whi) = shape_world_aabb(shape);
    let inv_rot = rotation.conjugate();

    // Transform the 8 world-AABB corners into local voxel space to bound the brick loop.
    let mut llo = DVec3::splat(f64::INFINITY);
    let mut lhi = DVec3::splat(f64::NEG_INFINITY);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let w = DVec3::new(
                    if ix == 0 { wlo.x } else { whi.x },
                    if iy == 0 { wlo.y } else { whi.y },
                    if iz == 0 { wlo.z } else { whi.z },
                );
                let l = inv_rot * (w - origin);
                llo = llo.min(l);
                lhi = lhi.max(l);
            }
        }
    }

    let vx0 = (llo.x / VOXEL_SIZE_M).floor().max(0.0) as i32;
    let vy0 = (llo.y / VOXEL_SIZE_M).floor().max(0.0) as i32;
    let vz0 = (llo.z / VOXEL_SIZE_M).floor().max(0.0) as i32;
    let vx1 = ((lhi.x / VOXEL_SIZE_M).ceil() as i32).min(dims.x - 1);
    let vy1 = ((lhi.y / VOXEL_SIZE_M).ceil() as i32).min(dims.y - 1);
    let vz1 = ((lhi.z / VOXEL_SIZE_M).ceil() as i32).min(dims.z - 1);
    (vx0 <= vx1 && vy0 <= vy1 && vz0 <= vz1).then_some(([vx0, vy0, vz0], [vx1, vy1, vz1]))
}

/// What a cell of matter `cur` becomes.
fn modified(op: ModifyOp, cur: u8, material: u8) -> u8 {
    match op {
        ModifyOp::Remove => 0,
        ModifyOp::Add if cur == 0 => material,
        ModifyOp::Replace if cur != 0 => material,
        _ => cur,
    }
}

/// Would [`apply_shape_to_volume`] change a cell? Read alone: asked before an object's volume is written, which copies it when it is shared
/// and marks the object changed (a dig beside a tree copied every tree whose box it met, and took them out of the terrain's tree).
pub fn shape_changes_volume(
    vol: &SparseVolume,
    origin: DVec3,
    rotation: glam::DQuat,
    shape: &ModifyShape,
    op: ModifyOp,
    material: u8,
    only_materials: Option<&[u8]>,
) -> bool {
    let Some(([x0, y0, z0], [x1, y1, z1])) = voxels_under(vol.dims, origin, rotation, shape) else { return false };
    let raster = ShapeRaster::new(shape, origin, rotation);
    // (asked once a matter, not once a cell)
    let changes: [bool; 256] = std::array::from_fn(|m| {
        let cur = m as u8;
        modified(op, cur, material) != cur && only_materials.is_none_or(|f| f.contains(&cur))
    });
    let hit = |cur: u8| changes[usize::from(cur)];
    for by in y0 >> 4..=y1 >> 4 {
        for bz in z0 >> 4..=z1 >> 4 {
            let Some((bx0, bx1)) = raster.bricks(x0 >> 4, x1 >> 4, by, bz) else { continue };
            for bx in bx0..=bx1 {
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                let brick = vol.bricks.get(&key);
                if brick.is_none() && !hit(vol.uniform_at(key)) {
                    continue;
                }
                for y in y0.max(by << 4)..=y1.min((by << 4) + 15) {
                    for z in z0.max(bz << 4)..=z1.min((bz << 4) + 15) {
                        let Some((a, b)) = raster.row(x0.max(bx << 4), x1.min((bx << 4) + 15), y, z) else { continue };
                        if brick.is_none_or(|v| (a..=b).any(|x| hit(v.get((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)))) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// What the shape holds of one brick set to air: read once, its rows by spans, then the same ordered batch clear as craters. The cells
/// noted in the order they go: the islands' seeds and the revisions depend on it. `lo..=hi`: the shape's box in the brick.
fn remove_from_brick(
    vol: &mut SparseVolume,
    key: BrickKey,
    (lo, hi): (IVec3, IVec3),
    raster: &ShapeRaster<'_>,
    allowed: &[bool; 256],
    out: &mut Taken,
) -> u64 {
    let brick = vol.bricks.get(&key);
    if brick.is_none() && !allowed[usize::from(vol.uniform_at(key))] || !raster.meets(lo, hi) {
        return 0;
    }
    let at = lo & IVec3::splat(!15);
    let whole = raster.whole(lo, hi);
    // (one matter, all of it taken: no cell of it is written or noted)
    if brick.is_none() && whole && lo == at && hi == at + 15 && (at + 16).cmple(vol.dims).all() {
        out.whole.push((out.cells.len(), at));
        return u64::from(vol.clear_whole(key));
    }
    let uniform = brick.is_none();
    let (mut rows, mut n) = ([(0i32, 0i32, 0i32, 0i32); 256], 0);
    for y in lo.y..=hi.y {
        for z in lo.z..=hi.z {
            if let Some((a, b)) = if whole { Some((lo.x, hi.x)) } else { raster.row(lo.x, hi.x, y, z) } {
                rows[n] = (a, b, y, z);
                n += 1;
            }
        }
    }
    if n == 0 {
        return 0;
    }
    u64::from(vol.clear_in(key, |cells| {
        let from = out.cells.len();
        for &(a, b, y, z) in &rows[..n] {
            let row = Brick::index(0, (y & 15) as usize, (z & 15) as usize) as i32 - at.x;
            let part = &mut cells[(row + a) as usize..=(row + b) as usize];
            if uniform {
                part.fill(0);
                out.cells.extend((a..=b).map(|x| IVec3::new(x, y, z)));
            } else {
                for (x, m) in (a..).zip(part) {
                    if allowed[usize::from(*m)] {
                        *m = 0;
                        out.cells.push(IVec3::new(x, y, z));
                    }
                }
            }
        }
        (out.cells.len() - from) as u32
    }))
}

/// Apply a [`ModifyShape`] + [`ModifyOp`] to a single volume positioned at `(origin, rotation)`.
/// Records before/after brick deltas when `deltas` is `Some`. Returns number of voxels changed.
#[allow(clippy::too_many_arguments)]
pub fn apply_shape_to_volume(
    target: TargetVolume,
    vol: &mut SparseVolume,
    origin: DVec3,
    rotation: glam::DQuat,
    shape: &ModifyShape,
    op: ModifyOp,
    material: u8,
    only_materials: Option<&[u8]>,
    mut deltas: Option<&mut Vec<BrickDelta>>,
    revision_after: u64,
    mut removed: Option<&mut Taken>,
) -> u64 {
    let Some(([vx0, vy0, vz0], [vx1, vy1, vz1])) = voxels_under(vol.dims, origin, rotation, shape) else { return 0 };
    let raster = ShapeRaster::new(shape, origin, rotation);
    let mut scratch = Taken::default();
    // (the matters it may take)
    let allowed: [bool; 256] = std::array::from_fn(|m| m != 0 && only_materials.is_none_or(|filter| filter.contains(&(m as u8))));

    let bx0 = vx0 >> 4;
    let by0 = vy0 >> 4;
    let bz0 = vz0 >> 4;
    let bx1 = vx1 >> 4;
    let by1 = vy1 >> 4;
    let bz1 = vz1 >> 4;

    let mut changed = 0u64;
    for by in by0..=by1 {
        for bz in bz0..=bz1 {
            let Some((bx0, bx1)) = raster.bricks(bx0, bx1, by, bz) else { continue };
            for bx in bx0..=bx1 {
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                if matches!(op, ModifyOp::Remove | ModifyOp::Replace) && !vol.has_brick(key) {
                    continue;
                }
                let before = deltas.as_ref().map(|_| BrickState::capture(vol, key));
                let lx0 = (vx0 - (bx << 4)).max(0);
                let ly0 = (vy0 - (by << 4)).max(0);
                let lz0 = (vz0 - (bz << 4)).max(0);
                let lx1 = (vx1 - (bx << 4)).min(15);
                let ly1 = (vy1 - (by << 4)).min(15);
                let lz1 = (vz1 - (bz << 4)).min(15);

                let mut brick_changed = 0u64;
                if op == ModifyOp::Remove {
                    scratch.cells.clear();
                    scratch.whole.clear();
                    let base = IVec3::new(bx, by, bz) * 16;
                    brick_changed = remove_from_brick(
                        vol,
                        key,
                        (base + IVec3::new(lx0, ly0, lz0), base + IVec3::new(lx1, ly1, lz1)),
                        &raster,
                        &allowed,
                        removed.as_deref_mut().unwrap_or(&mut scratch),
                    );
                } else {
                    for gy in (by << 4) + ly0..=(by << 4) + ly1 {
                        for gz in (bz << 4) + lz0..=(bz << 4) + lz1 {
                            let Some((a, b)) = raster.row((bx << 4) + lx0, (bx << 4) + lx1, gy, gz) else { continue };
                            for gx in a..=b {
                                let cur = vol.get(gx, gy, gz);
                                if only_materials.is_some_and(|filter| !filter.contains(&cur)) {
                                    continue;
                                }
                                let next = modified(op, cur, material);
                                if next != cur {
                                    vol.set(gx, gy, gz, next);
                                    brick_changed += 1;
                                    // (a cell taken: noted for the island pass, as the oracle's `setVoxel(…, 0)`)
                                    if next == 0 {
                                        if let Some(r) = removed.as_mut() {
                                            r.cells.push(IVec3::new(gx, gy, gz));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if brick_changed > 0 {
                    changed += brick_changed;
                    if let (Some(ref mut out), Some(b_state)) = (deltas.as_mut(), before) {
                        out.push(BrickDelta {
                            base: 0,
                            target,
                            key,
                            before: b_state,
                            after: BrickState::capture(vol, key),
                            expected_revision_after: revision_after,
                        });
                    }
                }
            }
        }
    }
    changed
}
