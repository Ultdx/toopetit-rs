//! Transactional voxel edits (`modify-volume/v1`, `create-structure/v1`, `undo/v1`, `redo/v1`).
//!
//! Bounded history (64 entries / 64 MB) storing only affected brick snapshots so large worlds
//! can undo/redo cleanly with strict revision conflict checks and 100% English diagnostics.

use std::collections::VecDeque;

use glam::DVec3;
use tp_physics::ObjectId;
use tp_voxel::{BRICK_CELLS, Brick, BrickKey, SparseVolume, VOXEL as VOXEL_SIZE_M};

use crate::commands::{ModifyOp, ModifyShape};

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
    pub before: BrickState,
    pub after: BrickState,
    pub expected_revision_after: u64,
}

/// Reversible transaction log entry.
#[derive(Clone)]
pub struct TransactionEntry {
    pub id: u64,
    pub label: String,
    pub deltas: Vec<BrickDelta>,
    pub created_object: Option<ObjectId>,
    /// A slice's: what it parted.
    pub slice: Option<Box<crate::cut_body::SliceUndo>>,
    /// Objects put down together, or taken out.
    pub objects: Option<Box<ObjectsEdit>>,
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
        entry.bytes = entry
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
        while self.undo_stack.len() > MAX_TRANSACTIONS || self.total_bytes > MAX_LOG_BYTES {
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
        ModifyShape::Blade {
            center,
            half_width_m,
            half_thickness_m,
            ..
        } => {
            let c = DVec3::from_array(center);
            let r = DVec3::splat(half_width_m.max(half_thickness_m).abs());
            (c - r, c + r)
        }
    }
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
    let Some((lo, hi)) = voxels_under(vol.dims, origin, rotation, shape) else { return false };
    let hit = |x: i32, y: i32, z: i32, cur: u8| {
        modified(op, cur, material) != cur
            && only_materials.is_none_or(|f| f.contains(&cur))
            && shape_contains(shape, origin + rotation * (DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5) * VOXEL_SIZE_M))
    };
    for by in lo[1] >> 4..=hi[1] >> 4 {
        for bz in lo[2] >> 4..=hi[2] >> 4 {
            for bx in lo[0] >> 4..=hi[0] >> 4 {
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                if op != ModifyOp::Add && !vol.has_brick(key) {
                    continue;
                }
                for y in lo[1].max(by << 4)..=hi[1].min((by << 4) + 15) {
                    for z in lo[2].max(bz << 4)..=hi[2].min((bz << 4) + 15) {
                        for x in lo[0].max(bx << 4)..=hi[0].min((bx << 4) + 15) {
                            if hit(x, y, z, vol.get(x, y, z)) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Only whole cells go. Read one brick once, then use the same ordered batch clear as craters.
/// Capturing the selected coordinates first also preserves island seed order and per-cell revisions.
#[allow(clippy::too_many_arguments)]
fn remove_from_brick(
    vol: &mut SparseVolume,
    key: BrickKey,
    base: glam::IVec3,
    lo: glam::IVec3,
    hi: glam::IVec3,
    origin: DVec3,
    rotation: glam::DQuat,
    shape: &ModifyShape,
    only_materials: Option<&[u8]>,
    exact_box: bool,
    out: &mut Vec<glam::IVec3>,
) -> u64 {
    let brick = vol.bricks.get(&key);
    let allowed = |m| m != 0 && only_materials.is_none_or(|filter| filter.contains(&m));
    if brick.is_none() && !allowed(vol.uniform_at(key)) {
        return 0;
    }
    let from = out.len();
    for y in lo.y..=hi.y {
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if brick.is_some_and(|b| !allowed(b.get(x as usize, y as usize, z as usize))) {
                    continue;
                }
                let c = base + glam::IVec3::new(x, y, z);
                if exact_box || shape_contains(shape, origin + rotation * ((c.as_dvec3() + DVec3::splat(0.5)) * VOXEL_SIZE_M)) {
                    out.push(c);
                }
            }
        }
    }
    vol.clear_cells(&out[from..]) as u64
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
    mut removed: Option<&mut Vec<glam::IVec3>>,
) -> u64 {
    let Some((mut lo, mut hi)) = voxels_under(vol.dims, origin, rotation, shape) else { return 0 };
    // On aligned boxes the exact test separates by axis. Use the same centre arithmetic and
    // inclusive boundaries as shape_contains, even on reversed or fractional box faces.
    let exact_box = op == ModifyOp::Remove && rotation == glam::DQuat::IDENTITY
        && matches!(shape, ModifyShape::Box { .. }) && origin.is_finite();
    if exact_box {
        let (min, max) = shape_world_aabb(shape);
        for i in 0..3 {
            let inside = |v| {
                let p = origin[i] + (f64::from(v) + 0.5) * VOXEL_SIZE_M;
                p >= min[i] && p <= max[i]
            };
            while lo[i] <= hi[i] && !inside(lo[i]) { lo[i] += 1; }
            while lo[i] <= hi[i] && !inside(hi[i]) { hi[i] -= 1; }
            if lo[i] > hi[i] {
                return 0;
            }
        }
    }
    let ([vx0, vy0, vz0], [vx1, vy1, vz1]) = (lo, hi);
    let mut scratch = Vec::new();

    let bx0 = vx0 >> 4;
    let by0 = vy0 >> 4;
    let bz0 = vz0 >> 4;
    let bx1 = vx1 >> 4;
    let by1 = vy1 >> 4;
    let bz1 = vz1 >> 4;

    let mut changed = 0u64;
    for by in by0..=by1 {
        for bz in bz0..=bz1 {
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
                    scratch.clear();
                    brick_changed = remove_from_brick(
                        vol, key, glam::IVec3::new(bx << 4, by << 4, bz << 4),
                        glam::IVec3::new(lx0, ly0, lz0), glam::IVec3::new(lx1, ly1, lz1),
                        origin, rotation, shape, only_materials, exact_box,
                        removed.as_deref_mut().unwrap_or(&mut scratch),
                    );
                } else {
                    for ly in ly0..=ly1 {
                        let wy_local = ((by << 4) + ly) as f64 + 0.5;
                        for lz in lz0..=lz1 {
                            let wz_local = ((bz << 4) + lz) as f64 + 0.5;
                            for lx in lx0..=lx1 {
                                let wx_local = ((bx << 4) + lx) as f64 + 0.5;
                                let world_p = origin
                                    + rotation
                                        * (DVec3::new(wx_local, wy_local, wz_local) * VOXEL_SIZE_M);
                                if !shape_contains(shape, world_p) {
                                    continue;
                                }
                                let gx = (bx << 4) + lx;
                                let gy = (by << 4) + ly;
                                let gz = (bz << 4) + lz;
                                let cur = vol.get(gx, gy, gz);
                                if let Some(filter) = only_materials {
                                    if !filter.contains(&cur) {
                                        continue;
                                    }
                                }
                                let next = modified(op, cur, material);
                                if next != cur {
                                    vol.set(gx, gy, gz, next);
                                    brick_changed += 1;
                                    // (a cell taken: noted for the island pass, as the oracle's `setVoxel(…, 0)`)
                                    if next == 0 {
                                        if let Some(r) = removed.as_mut() {
                                            r.push(glam::IVec3::new(gx, gy, gz));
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
