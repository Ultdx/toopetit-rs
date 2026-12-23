//! A resting object cut (`voxel-world.ts`: `splitDisconnected` for a static object with `restsOn`, `anchorsOf`, `splitResting`,
//! `takeParts`, `standingPiece`, `makeFragment`, `release`, `tip`; phases 29.4, 31.5, 33.1).
//!
//! An object placed on the terrain or on another object (a tree, a rock, a table) is held by its matter standing on its support (its
//! footprint's cells that are held, `anchors_of`): what no longer reaches it falls, however large. The cells removed from it since the
//! last pass (`VoxelObject::removed`) are searched part of brick by part of brick (`tp_physics::parts`): the searches from each side of
//! the cut go in turns and stop when one side is left open, the larger.
//! - One side left open (`splitResting`): the parts cut off that still stand on an anchor become static pieces of their own, moved by
//!   bricks; those that do not fall (by bricks past `PIECE_CELLS`, else as cells); when no anchor is left outside them, the object
//!   itself falls (a tree cut at its trunk: its stump a static piece, the tree a body).
//! - Every side closed (a rock sliced across): the islands with no anchor fall; when the largest of them outweighs the rest, the object
//!   itself falls and what still stands becomes a static piece.
//!
//! A released object starts tipping about the cells removed last (its hinge) toward its foot's centre (`tip`): dropped straight onto
//! its stump, a tree cut level stayed upright. Not ported here: what `felled` does to its contacts (slice two), a sand or soil part
//! made grains or clods (`granular.scatter`, `clods`), a heavy object's wait for its boxes (built in the pass here).

use glam::{DQuat, DVec3, IVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::{hypot2, hypot3, js_cos, js_sin};
use tp_physics::parts::{PartSearch, PartsMemo, node_of, part_cells, part_count, part_piece, read_parts, split, volume_parts};
use tp_physics::{CollisionFilterMeta, ObjectId};
use tp_voxel::{BrickKey, SparseVolume};

use crate::loose_parts::{LooseParts, Of};
use crate::object::{Mode, VoxelObject, piece_name};
use crate::supports::{RestsOn, SupportRegion};
use crate::world::{RUBBLE_VOXELS, VoxelWorld};

/// A part cut off of more than this many cells moves by bricks, never listed cell by cell (`PIECE_CELLS`).
pub const PIECE_CELLS: usize = 4096;
/// An object of more than this many cells is split by its parts' bricks when every side closed (`HEAVY_CELLS`).
pub const HEAVY_CELLS: u64 = 262_144;

/// Cells removed past which the parts of the whole object are read at once.
const LONG_CUT: usize = 4096;
/// The cells of the objects cut shared out in a step (the first one always): a blow through a grove takes a few steps, not one long one.
const CUT_CELLS: u64 = 150_000;

/// A crumb cut off with the loose leaves it takes along is grains up to this many cells.
const CRUMB_CELLS: usize = 512;

/// The boxes of a piece's body at most, a chunk (`attach_dynamic_body`'s for a piece).
const PIECE_BUDGET: usize = 24;

/// A piece cut off whose body is made with the others of its pass.
pub(crate) struct BodyToMake {
    id: ObjectId,
    parent: ObjectId,
    group: u64,
}

/// A point of an object to the world (`rotate` written out, then the position: `toWorld`).
fn to_world(o: &VoxelObject, l: DVec3) -> DVec3 {
    o.position + rotate(l, o.rotation)
}

/// The oracle's `rotate`.
fn rotate(v: DVec3, q: DQuat) -> DVec3 {
    let (x, y, z) = (v.x, v.y, v.z);
    let (qx, qy, qz, qw) = (q.x, q.y, q.z, q.w);
    let tx = 2.0 * (qy * z - qz * y);
    let ty = 2.0 * (qz * x - qx * z);
    let tz = 2.0 * (qx * y - qy * x);
    DVec3::new(x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx)
}

/// The world box of local cells `[lo, hi)` (voxels) of `o` (`transformedBounds` of `region`).
fn world_box(o: &VoxelObject, lo: IVec3, hi: IVec3) -> (DVec3, DVec3) {
    let (a, b) = (lo.as_dvec3() * 0.01, hi.as_dvec3() * 0.01);
    let mut wlo = DVec3::splat(f64::INFINITY);
    let mut whi = DVec3::splat(f64::NEG_INFINITY);
    for i in 0..8 {
        let p = DVec3::new(if i & 1 == 0 { a.x } else { b.x }, if i & 2 == 0 { a.y } else { b.y }, if i & 4 == 0 { a.z } else { b.z });
        let w = to_world(o, p);
        wlo = wlo.min(w);
        whi = whi.max(w);
    }
    (wlo, whi)
}

impl VoxelWorld {
    /// Cells `cells` of object `oid` removed one by one, as the oracle's `setVoxel(x, y, z, 0)`: each noted for the next pass of
    /// [`Self::split_cut_objects`] (`o.removed`). Returns how many had matter.
    pub fn cut_cells(&mut self, oid: ObjectId, cells: &[IVec3]) -> usize {
        let Some(o) = self.objects.get_mut(oid) else { return 0 };
        let mut n = 0;
        let mut gone = Vec::new();
        {
            let v = o.volume_mut();
            for &c in cells {
                if v.get(c.x, c.y, c.z) != 0 {
                    v.set(c.x, c.y, c.z, 0);
                    gone.push(c);
                    n += 1;
                }
            }
        }
        o.removed.extend(gone);
        if o.mode == Mode::Static {
            self.static_objects_dirty = true;
        }
        n
    }

    /// Whether an object's removed cells go through this pass: a static object resting on a support, not a bearing structure (those
    /// keep the structure's lattice and the island search before it).
    pub(crate) fn cut_resting(o: &VoxelObject) -> bool {
        o.mode == Mode::Static && o.rests_on.is_some() && o.structure.is_none() && o.soft.is_none()
    }

    /// The held cells of a resting object's footprint, by column (`anchorsOf`: column `x + nx · z` → lowest cell's y).
    pub fn anchors_of(&mut self, oid: ObjectId) -> Vec<(i32, i32)> {
        let rebuild = self.objects.get(oid).is_some_and(|o| o.footprint.as_ref().is_none_or(|f| f.key != o.volume.dims));
        if rebuild {
            if let Some(o) = self.objects.get_mut(oid) {
                o.footprint = None;
            }
            self.supported(oid, None);
        }
        let Some(f) = self.objects.get(oid).and_then(|o| o.footprint.as_ref()) else { return Vec::new() };
        (0..f.held.len()).filter(|&i| f.held[i]).map(|i| f.at[i]).collect()
    }

    /// The cut resting objects looked at (`splitDisconnected`'s pass over them): each one's removed cells searched, what stands kept,
    /// what falls made bodies, the object released when nothing holds it any more; then what rests where matter went is checked.
    pub fn split_cut_objects(&mut self) {
        // (a regional object's left for its own pass, bounded, at the next step: `regional.rs`, `split_regional`; searched here through
        // its generated bricks only, a cut would end where they end and the building be released)
        let ids: Vec<ObjectId> =
            self.objects.iter().filter(|(_, o)| !o.removed.is_empty() && o.regional.is_none()).map(|(id, _)| id).collect();
        self.stats.cuts_ms = 0.0;
        if ids.is_empty() {
            return;
        }
        let begun = web_time::Instant::now();
        let mut regions: Vec<SupportRegion> = Vec::new();
        self.bodies_to_make = Some(Vec::new());
        let mut read = 0u64;
        for oid in ids {
            let Some(cells) = self.objects.get(oid).map(|o| o.volume.solid_count) else { continue };
            // (the others at the next steps, their cells already gone)
            if read > 0 && read + cells > CUT_CELLS {
                continue;
            }
            read += cells;
            let body = self.objects.get(oid).is_some_and(|o| self.cut_body(oid, o));
            let Some(o) = self.objects.get_mut(oid) else { continue };
            let removed = std::mem::take(&mut o.removed);
            // (a moving one: `cut_body.rs`)
            if body {
                self.split_body(oid, &removed);
                continue;
            }
            if !Self::cut_resting(o) || o.volume.solid_count == 0 {
                continue;
            }
            // (the matter removed: what rests on it is checked)
            let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
            for c in &removed {
                lo = lo.min(*c);
                hi = hi.max(*c + IVec3::ONE);
            }
            let (a, b) = world_box(o, lo, hi);
            regions.push(SupportRegion { support: RestsOn::Object(oid), lo: a, hi: b });
            self.split_resting_object(oid, &removed, &mut regions);
        }
        self.make_bodies();
        if !regions.is_empty() {
            self.check_supports(regions);
        }
        self.stats.cuts_ms = begun.elapsed().as_secs_f64() * 1e3;
    }

    fn split_resting_object(&mut self, oid: ObjectId, removed: &[IVec3], regions: &mut Vec<SupportRegion>) {
        let volume = std::sync::Arc::clone(&self.objects[oid].volume);
        let v: &SparseVolume = &volume;
        let mut search = PartSearch::new(v, removed, false, usize::MAX);
        // (a long cut: every brick's parts read at once, on every thread)
        if removed.len() > LONG_CUT {
            search.memo = read_parts(v);
        }
        let found = search.run();
        let mut memo = std::mem::take(&mut search.memo);
        // (its anchors prepared at its first search, cut or not)
        let bottom = self.anchors_of(oid);
        if found.closed.is_empty() {
            return;
        }
        let nx = v.dims.x;
        let node_at = |x: i32, y: i32, z: i32, memo: &mut PartsMemo| -> Option<u64> {
            let key = BrickKey::from_voxel(x, y, z);
            volume_parts(v, key, memo).map(|p| node_of(key, p.labels[((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize]))
        };
        // (the anchors still there, by their parts: read before anything is written)
        let mut anchored: FxHashSet<u64> = FxHashSet::default();
        let mut lost = false;
        for &(c, y) in &bottom {
            let (x, z) = (c % nx, c / nx);
            lost |= v.get(x, y, z) == 0;
            if v.get(x, y, z) != 0 {
                if let Some(n) = node_at(x, y, z, &mut memo) {
                    anchored.insert(n);
                }
            }
        }
        // (a side with no anchor that lies on what holds, a few cells over it: held by it too)
        let closed = found.closed;
        let anchor = |nodes: &[u64]| nodes.iter().any(|n| anchored.contains(n));
        let mut held: Vec<bool> = closed.iter().map(|n| anchor(n)).collect();
        let mut others = LooseParts::new(v, &closed, search.open_nodes());
        // (an anchor out of every closed side: on the side left open, or a leaf's that touches the ground by itself)
        let mut rest_held = false;
        let mut apart: Vec<u64> = Vec::new();
        let mut beside = false;
        for &n in &anchored {
            match others.what(n, &mut memo) {
                Of::Side(_) => beside = true,
                Of::Loose(_) => apart.push(n),
                Of::Rest => rest_held = true,
            }
        }
        // (a trunk that lay on its leaves alone, none of them cut nor on a side cut off: it lies on them still)
        rest_held |= !apart.is_empty() && !beside && !lost;
        let cut = CutCells::new(removed);
        let bears = held.clone();
        let mut lying = vec![false; closed.len()];
        for (i, nodes) in closed.iter().enumerate() {
            if !bears[i] && lies_on_rest(v, nodes, &bears, &mut others, rest_held || found.open_count == 0, &cut, &mut memo) {
                (held[i], lying[i]) = (true, true);
            }
        }
        let by_bricks = self.falls_whole(v);
        let sizes: Vec<usize> = closed.iter().map(|n| part_count(v, n, &mut memo)).collect();
        // (what stays the object: the side left open; else what stands, unless a side that falls outweighs it all the same)
        let falls: usize = (0..closed.len()).filter(|&i| !held[i]).map(|i| sizes[i]).sum();
        let largest = (0..closed.len()).filter(|&i| !held[i]).max_by_key(|&i| (sizes[i], std::cmp::Reverse(i)));
        let freed = largest.filter(|&i| found.open_count == 0 && sizes[i] > v.solid_count as usize - falls);
        let release = if found.open_count > 0 { !rest_held } else { freed.is_some() };
        // (the sides that leave it: those that fall; those that stand when it falls, or is left on the other side of the cut)
        let leaves: Vec<bool> = (0..closed.len())
            .map(|i| if held[i] { if lying[i] || found.open_count == 0 { release } else { true } } else { freed != Some(i) })
            .collect();
        let mut place: Vec<Option<usize>> = vec![None; closed.len()];
        let mut leaving: Vec<Vec<u64>> = Vec::new();
        let mut stands: Vec<bool> = Vec::new();
        let mut own: Vec<usize> = Vec::new();
        for (i, nodes) in closed.into_iter().enumerate() {
            if leaves[i] {
                place[i] = Some(leaving.len());
                leaving.push(nodes);
                stands.push(held[i]);
                own.push(sizes[i]);
            }
        }
        // (with each the loose leaves nearer it than the rest; the sides a same leaf holds together fall as one)
        let glued = others.go_with(&mut leaving, &place, &mut memo);
        let mut with: Vec<usize> = (0..leaving.len()).collect();
        fn root(with: &[usize], mut i: usize) -> usize {
            while with[i] != i {
                i = with[i];
            }
            i
        }
        for (a, b) in glued {
            let (a, b) = (root(&with, a), root(&with, b));
            if a != b && !stands[a] && !stands[b] {
                let (a, b) = (a.min(b), a.max(b));
                with[b] = a;
            }
        }
        for i in 0..leaving.len() {
            let r = root(&with, i);
            if r != i {
                let nodes = std::mem::take(&mut leaving[i]);
                leaving[r].extend(nodes);
                own[r] = own[r].max(own[i]);
            }
        }
        let (mut standing, mut drops): (Vec<&Vec<u64>>, Vec<&Vec<u64>>) = (Vec::new(), Vec::new());
        let mut falling: Vec<(Vec<[i32; 4]>, bool)> = Vec::new();
        for (i, nodes) in leaving.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
            if stands[i] {
                standing.push(nodes);
            } else if by_bricks && part_count(v, nodes, &mut memo) > PIECE_CELLS.max(self.least_piece) {
                drops.push(nodes);
            } else {
                let cells = part_cells(v, nodes, &mut memo);
                let rubble = own[i] <= RUBBLE_VOXELS && cells.len() <= CRUMB_CELLS || cells.len() <= self.least_piece;
                falling.push((cells, rubble));
            }
        }
        if found.open_count == 0 && release && v.solid_count <= HEAVY_CELLS {
            // (what still stands becomes one static piece of its own: with it the parts apart that hold to the ground by themselves)
            let mut nodes: FxHashSet<u64> = standing.iter().flat_map(|n| n.iter().copied()).collect();
            for &n in &apart {
                if let Of::Loose(k) = others.what(n, &mut memo) {
                    nodes.extend(others.parts[k as usize].iter().copied());
                }
            }
            let mut cells: Vec<[i32; 4]> = Vec::new();
            for_each_cell(v, |x, y, z, m| {
                if node_at(x, y, z, &mut memo).is_some_and(|n| nodes.contains(&n)) {
                    cells.push([x, y, z, m as i32]);
                }
            });
            if !cells.is_empty() {
                self.standing_piece(oid, &cells, regions);
            }
            standing.clear();
        }
        self.take_parts(oid, &volume, &standing, &drops, &mut memo, regions);
        if release {
            // (what rested on it checked over its whole box, as the oracle's release does: `voxel-world.ts`, "what rested on it")
            if let Some(o) = self.objects.get(oid) {
                let (lo, hi) = o.world_aabb();
                regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
            }
            self.release_cut(oid, removed, &bottom);
        }
        for (part, rubble) in falling {
            self.drop_cells_as(oid, part, rubble, regions);
        }
    }

    /// Whether an object's matter leaves it as whole pieces moved by bricks (`byBricks`): neither sand (grains) nor soil (clods) in it.
    pub(crate) fn falls_whole(&self, v: &SparseVolume) -> bool {
        let mut seen = [false; 256];
        for b in v.bricks.values() {
            for &m in b.cells.iter() {
                seen[m as usize] = true;
            }
        }
        for &m in v.uniform.values() {
            seen[m as usize] = true;
        }
        (1..256).filter(|&m| seen[m]).all(|m| {
            let p = &self.palette;
            p.material(p.matter_of(m as u8)).is_none_or(|mat| {
                mat.granular.as_ref().is_none_or(|g| g.repose <= 0.0) && mat.crumble.as_ref().is_none_or(|c| c.keep == Some(true))
            })
        })
    }

    /// Parts taken out of their object by bricks (`takeParts`): `standing` static pieces resting where it rests, `drops` bodies; the
    /// object's bricks written once (a closed piece leaves no new neighbour), its dimensions kept.
    fn take_parts(
        &mut self,
        oid: ObjectId,
        volume: &SparseVolume,
        standing: &[&Vec<u64>],
        drops: &[&Vec<u64>],
        memo: &mut PartsMemo,
        regions: &mut Vec<SupportRegion>,
    ) {
        if standing.is_empty() && drops.is_empty() {
            return;
        }
        let pieces: Vec<_> = standing.iter().map(|n| part_piece(volume, n, memo)).collect();
        let loose: Vec<_> = drops.iter().map(|n| part_piece(volume, n, memo)).collect();
        // (every piece's bricks first, then the object's bricks written once)
        let mut clear: FxHashMap<u32, FxHashSet<u16>> = FxHashMap::default();
        let mut order: Vec<BrickKey> = Vec::new();
        for nodes in standing.iter().chain(drops.iter()) {
            for &n in nodes.iter() {
                let key = BrickKey((n / 65536) as u32);
                clear
                    .entry(key.0)
                    .or_insert_with(|| {
                        order.push(key);
                        FxHashSet::default()
                    })
                    .insert((n % 65536) as u16);
            }
        }
        let mut writes: Vec<(BrickKey, Option<Box<[u8; tp_voxel::BRICK_CELLS]>>)> = Vec::new();
        for key in order {
            let labels = &clear[&key.0];
            let Some(b) = volume.bricks.get(&key) else {
                writes.push((key, None));
                continue;
            };
            let p = volume_parts(volume, key, memo).expect("a node's brick has parts");
            if labels.len() == p.n {
                writes.push((key, None));
                continue;
            }
            let mut rest = b.cells.clone();
            for i in 0..tp_voxel::BRICK_CELLS {
                if labels.contains(&p.labels[i]) {
                    rest[i] = 0;
                }
            }
            writes.push((key, Some(rest)));
        }
        {
            let o = &self.objects[oid];
            for piece in pieces.iter().chain(loose.iter()) {
                let (a, b) = world_box(o, piece.lo, piece.lo + piece.dims - IVec3::ONE);
                regions.push(SupportRegion { support: RestsOn::Object(oid), lo: a, hi: b });
            }
        }
        {
            let v = self.objects[oid].volume_mut();
            for (key, w) in writes {
                match w {
                    None => v.replace_brick_uniform(key, 0),
                    Some(cells) => v.replace_brick_cells(key, cells, None),
                }
            }
        }
        self.static_objects_dirty = true;
        let (rests, rot) = {
            let o = &self.objects[oid];
            (o.rests_on, o.rotation)
        };
        let name = self.objects[oid].name.clone();
        for piece in pieces {
            let at = to_world(&self.objects[oid], piece.lo.as_dvec3() * 0.01);
            let paint = self.objects[oid].volume.paint_from(piece.lo);
            let vol = piece_volume(piece).painted_as(paint);
            let palette = std::sync::Arc::clone(&self.palette);
            self.objects.insert_with_key(|id| {
                let mut p = VoxelObject::new(id, piece_name(&name, id), Mode::Static, vol);
                p.position = at;
                p.rotation = rot;
                p.fragment = true;
                p.rests_on = rests;
                p.mass = p.estimate_mass(&palette);
                p
            });
        }
        for piece in loose {
            let at = to_world(&self.objects[oid], piece.lo.as_dvec3() * 0.01);
            let paint = self.objects[oid].volume.paint_from(piece.lo);
            let vol = piece_volume(piece).painted_as(paint);
            let (vel, ang) = (self.objects[oid].velocity, self.objects[oid].angular_velocity);
            self.add_fragment(oid, &name, vol, at, rot, vel, ang);
        }
    }

    /// Cells of a resting object that still stand once cut off from it: a static piece of its own, resting there (`standingPiece`:
    /// no parent, or the crown falling past it would wedge into it).
    pub(crate) fn standing_piece(&mut self, oid: ObjectId, cells: &[[i32; 4]], regions: &mut Vec<SupportRegion>) {
        let (lo, hi) = cell_box(cells);
        {
            let o = &self.objects[oid];
            let (a, b) = world_box(o, lo, hi);
            regions.push(SupportRegion { support: RestsOn::Object(oid), lo: a, hi: b });
        }
        {
            let v = self.objects[oid].volume_mut();
            for c in cells {
                v.set(c[0], c[1], c[2], 0);
            }
        }
        self.static_objects_dirty = true;
        let (at, rot, rests, name) = {
            let o = &self.objects[oid];
            (to_world(o, lo.as_dvec3() * 0.01), o.rotation, o.rests_on, o.name.clone())
        };
        let vol = cells_volume(cells, lo, hi).painted_as(self.objects[oid].volume.paint_from(lo));
        let palette = std::sync::Arc::clone(&self.palette);
        self.objects.insert_with_key(|id| {
            let mut p = VoxelObject::new(id, piece_name(&name, id), Mode::Static, vol);
            p.position = at;
            p.rotation = rot;
            p.fragment = true;
            p.rests_on = rests;
            p.mass = p.estimate_mass(&palette);
            p
        });
    }

    /// Cells cut off that fall (`parts` of the pass, then `flushFragments`): out of the object, then a grain per matter when it is
    /// rubble (`RUBBLE_VOXELS`; nothing while the grains are full), nothing more for decor (its particles), else a body with its parent's
    /// velocity (`makeFragment`).
    pub(crate) fn drop_cells(&mut self, oid: ObjectId, cells: Vec<[i32; 4]>, regions: &mut Vec<SupportRegion>) {
        self.drop_cells_as(oid, cells, false, regions);
    }

    /// [`Self::drop_cells`]; `rubble`: grains whatever its size (a crumb with the loose leaves about it, a piece under `least_piece`).
    fn drop_cells_as(&mut self, oid: ObjectId, cells: Vec<[i32; 4]>, rubble: bool, regions: &mut Vec<SupportRegion>) {
        if cells.is_empty() {
            return;
        }
        let (lo, hi) = cell_box(&cells);
        {
            let o = &self.objects[oid];
            let (a, b) = world_box(o, lo, hi);
            regions.push(SupportRegion { support: RestsOn::Object(oid), lo: a, hi: b });
        }
        {
            let v = self.objects[oid].volume_mut();
            for c in &cells {
                v.set(c[0], c[1], c[2], 0);
            }
        }
        self.static_objects_dirty = true;
        let o = &self.objects[oid];
        let (rot, vel, ang, name, decor) = (o.rotation, o.velocity, o.angular_velocity, o.name.clone(), o.scatter.is_some_and(|s| s.decor));
        if decor {
            return;
        }
        if rubble || cells.len() <= RUBBLE_VOXELS {
            // (no room for its grains: gone, never a body: a crown shot to pieces made one of every cell, thousands a step)
            if self.granular.grains.len() + 4 >= tp_physics::MAX_GRAINS {
                return;
            }
            let mut by: Vec<(u8, DVec3, u32)> = Vec::new();
            for c in &cells {
                let at = DVec3::new(c[0] as f64 + 0.5, c[1] as f64 + 0.5, c[2] as f64 + 0.5);
                if let Some(b) = by.iter_mut().find(|b| b.0 == c[3] as u8) {
                    b.1 += at;
                    b.2 += 1;
                } else {
                    by.push((c[3] as u8, at, 1));
                }
            }
            for (m, sum, n) in by {
                let at = to_world(&self.objects[oid], sum / n as f64 * 0.01);
                self.granular.spawn_grain(at, vel, self.tick, m, n, 0);
            }
            return;
        }
        let at = to_world(o, lo.as_dvec3() * 0.01);
        // (the world has its bodies: it falls as rubble, `flushFragments`)
        if !self.fragment_room(at) {
            let o = &self.objects[oid];
            let frame = tp_physics::ObjectFrame { position: o.position, rotation: [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w] };
            let parent = tp_physics::granular_throw::GrainParent { frame, velocity: vel };
            let cells: Vec<_> = cells.iter().map(|c| (IVec3::new(c[0], c[1], c[2]), c[3] as u8)).collect();
            self.crumble(&parent, &cells);
            return;
        }
        let vol = cells_volume(&cells, lo, hi).painted_as(self.objects[oid].volume.paint_from(lo));
        self.add_fragment(oid, &name, vol, at, rot, vel, ang);
    }

    /// A body cut off object `parent` (`makeFragment`'s, joined to the world): a fragment ignoring its parent while they separate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_fragment(&mut self, parent: ObjectId, name: impl AsRef<str>, vol: SparseVolume, at: DVec3, rot: DQuat, vel: DVec3, ang: DVec3) {
        let palette = std::sync::Arc::clone(&self.palette);
        let id = self.objects.insert_with_key(|id| {
            let mut p = VoxelObject::new(id, piece_name(name.as_ref(), id), Mode::Rigid, vol);
            p.position = at;
            p.rotation = rot;
            p.velocity = vel;
            p.angular_velocity = ang;
            p.fragment = true;
            p.mass = p.estimate_mass(&palette);
            p
        });
        let group = self.spawn_group_seq;
        self.spawn_group_seq += 1;
        if let Some(later) = &mut self.bodies_to_make {
            later.push(BodyToMake { id, parent, group });
            return;
        }
        let shapes = self.body_shapes(id, PIECE_BUDGET, 1);
        self.fragment_body(BodyToMake { id, parent, group }, shapes);
    }

    /// The bodies of the pieces cut off in this pass: their boxes read on every thread, then each joined to the world in its order.
    fn make_bodies(&mut self) {
        let Some(mut later) = self.bodies_to_make.take() else { return };
        later.retain(|b| self.objects.contains_key(b.id));
        let palette = std::sync::Arc::clone(&self.palette);
        let of: Vec<_> = later.iter().filter_map(|b| self.objects.get(b.id)).map(crate::world::BoxesOf::new).collect();
        let shapes = tp_physics::parts::on_threads(&of, 1, |o| o.read(&palette, PIECE_BUDGET, 1));
        for (b, shapes) in later.into_iter().zip(shapes) {
            self.fragment_body(b, shapes);
        }
    }

    fn fragment_body(&mut self, BodyToMake { id, parent, group }: BodyToMake, shapes: Vec<tp_voxel::Shape>) {
        let Some((vel, ang)) = self.objects.get(id).map(|o| (o.velocity, o.angular_velocity)) else { return };
        if self.attach_body_with(id, vel, ang, true, shapes).is_some() {
            self.physics.filter_meta.insert(
                id,
                CollisionFilterMeta {
                    object: Some(id),
                    is_fragment: true,
                    born_tick: self.tick,
                    parent_id: Some(parent),
                    spawn_group: group,
                    ..Default::default()
                },
            );
        } else if let Some(p) = self.objects.get_mut(id) {
            p.mode = Mode::Rigid;
        }
    }

    /// A resting object cut free (`release`, then `tip`): a body, no longer resting (it leaves its column if it was scattered there),
    /// felled, tipping about its hinge.
    pub(crate) fn release_cut(&mut self, oid: ObjectId, hinge: &[IVec3], bottom: &[(i32, i32)]) {
        // (a flying chunk at rest, dug from under: it flies again, no body)
        if self.objects.get(oid).is_some_and(|o| o.chunk) {
            self.relaunch_chunk(oid, DVec3::ZERO, DVec3::ZERO);
            return;
        }
        self.release_scattered(oid);
        let palette = std::sync::Arc::clone(&self.palette);
        let tick = self.tick;
        let Some(o) = self.objects.get_mut(oid) else { return };
        o.freed = Some(tick);
        if o.rests_on.is_some() {
            o.felled = true;
            self.felling.push(oid);
        }
        o.rests_on = None;
        o.footprint = None;
        o.mass = o.estimate_mass(&palette);
        let (vel, ang) = tip(o, hinge, bottom, tick).unwrap_or((o.velocity, o.angular_velocity));
        o.velocity = vel;
        o.angular_velocity = ang;
        self.static_objects_dirty = true;
        if self.attach_dynamic_body(oid, vel, ang, false).is_none() {
            if let Some(o) = self.objects.get_mut(oid) {
                o.mode = Mode::Rigid;
            }
        }
    }
}

/// The cells a cut removed, a bit each, by brick.
struct CutCells(FxHashMap<u32, Box<[u64; 64]>>);

impl CutCells {
    fn new(removed: &[IVec3]) -> Self {
        let mut bricks: FxHashMap<u32, Box<[u64; 64]>> = FxHashMap::default();
        let of = |c: IVec3| BrickKey::from_voxel(c.x, c.y, c.z).0;
        let mut from = 0;
        while from < removed.len() {
            let key = of(removed[from]);
            let n = removed[from..].iter().take_while(|c| of(**c) == key).count();
            let bits = bricks.entry(key).or_insert_with(|| Box::new([0; 64]));
            for c in &removed[from..from + n] {
                bits[((c.y & 15) + 16 * (c.z & 15)) as usize >> 2] |= 1 << ((c.x & 15) + 16 * (c.y & 3));
            }
            from += n;
        }
        Self(bricks)
    }

    fn has(&self, x: i32, y: i32, z: i32) -> bool {
        let bits = self.0.get(&BrickKey::from_voxel(x, y, z).0);
        bits.is_some_and(|b| b[((y & 15) + 16 * (z & 15)) as usize >> 2] >> ((x & 15) + 16 * (y & 3)) & 1 != 0)
    }
}

/// How far under a part (cells) the matter it lies on may be: a roof 3 cm over its walls lies on them.
const LIE_GAP: i32 = 5;
/// The cells of a part read at most to find what it lies on.
const LIE_CELLS: usize = 1 << 20;
/// What bears a part is this deep under it (cells), or goes down to the object's bottom: no leaf, no twig. And one column of it bears this many of its cells.
const BEARS_DEEP: i32 = 5;
const BEARS_CELLS: usize = 400;

/// Whether part `nodes` of `v` lies on its other matter that holds: enough of its cells with solid matter of another part at most `LIE_GAP` cells under them, over
/// air that was there before the cut (`cut`: a part sawn off falls). That matter: a closed side with an anchor (`bears`), or the rest where it holds (`rest`);
/// never a loose part (`loose_parts.rs`). A roof laid on its walls without touching them (the cabin of `mountains`, 3 cm over its walls' tops at the nearest: two
/// parts from the start) is held by them; dropped whole, as the oracle's search drops it, a body of a few boxes over a hollow, it fell through the walls at the
/// first blast near them. Its lowest bricks first.
fn lies_on_rest(
    v: &SparseVolume,
    nodes: &[u64],
    bears: &[bool],
    others: &mut LooseParts,
    rest: bool,
    cut: &CutCells,
    memo: &mut PartsMemo,
) -> bool {
    let need = part_count(v, nodes, memo).div_ceil(BEARS_CELLS);
    let mut order: Vec<u64> = nodes.to_vec();
    order.sort_by_key(|&n| (split(n).0.coords()[1], n));
    let mut holds = |n: u64, memo: &mut PartsMemo| match others.what(n, memo) {
        Of::Side(i) => bears[i as usize],
        Of::Rest => rest,
        Of::Loose(_) => false,
    };
    // (the cells read, counted: a building's part is millions of them; past `LIE_CELLS`, it does not lie on anything)
    let (mut read, mut borne) = (0usize, 0usize);
    let mut columns: FxHashSet<(i32, i32)> = FxHashSet::default();
    for n in order {
        let (key, label) = split(n);
        let Some(parts) = volume_parts(v, key, memo) else { continue };
        let [cx, cy, cz] = key.coords();
        // (what may hold it there: a part that holds in its own brick, or in the brick under it; else nothing to read in this brick)
        let of: Vec<bool> = (1..=parts.n as u16).map(|l| l != label && holds(node_of(key, l), memo)).collect();
        let beside = of.iter().any(|h| *h);
        let under_key = (cy > 0).then(|| BrickKey::new(cx, cy - 1, cz));
        let under = under_key.and_then(|k| volume_parts(v, k, memo).map(|p| (k, p)));
        let under = under.map(|(k, p)| {
            let of: Vec<bool> = (1..=p.n as u16).map(|l| holds(node_of(k, l), memo)).collect();
            (p, of)
        });
        if !beside && !under.as_ref().is_some_and(|u| u.1.iter().any(|h| *h)) {
            continue;
        }
        // (with only the brick under it to lie on, its lowest rows alone)
        let rows = if beside { 16 } else { LIE_GAP as usize };
        let [bx, by, bz] = [cx, cy, cz].map(|c| c as i32 * 16);
        for z in 0..16usize {
            for x in 0..16usize {
                for y in 0..rows {
                    let i = x + 16 * y + 256 * z;
                    if parts.labels[i] != label {
                        continue;
                    }
                    read += 1;
                    if read > LIE_CELLS {
                        return false;
                    }
                    let (gx, gy, gz) = (bx + x as i32, by + y as i32, bz + z as i32);
                    for yy in (gy - LIE_GAP..gy).rev() {
                        if yy < 0 {
                            break;
                        }
                        let (p, of) = if yy >= by {
                            (&parts, &of)
                        } else if let Some((p, of)) = &under {
                            (p, of)
                        } else {
                            break;
                        };
                        let l = p.labels[((gx & 15) + 16 * (yy & 15) + 256 * (gz & 15)) as usize];
                        if l == 0 {
                            // (air the cut made: a part sawn off lies over its gap, it falls)
                            if cut.has(gx, yy, gz) {
                                break;
                            }
                            continue;
                        }
                        let deep = |d: i32| yy - d < 0 || v.get(gx, yy - d, gz) != 0;
                        if of[l as usize - 1] && (1..BEARS_DEEP).all(deep) && columns.insert((gx, gz)) {
                            borne += 1;
                            if borne >= need {
                                return true;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    false
}

/// A body cut free's boxes per chunk of 64³ (`budgetOf` of a freed body, `bounded`): `max(its box budget, 8)` a chunk at most, and
/// `PIECE_BOXES` (256) over all its chunks, merged across them (`mergeShapes`).
pub(crate) fn felled_shapes(v: &SparseVolume, mass_of: &(dyn Fn(u8) -> f64 + Sync)) -> Vec<tp_voxel::Shape> {
    const PIECE_BOXES: usize = 256;
    let mut chunks: Vec<IVec3> = Vec::new();
    let mut seen: FxHashSet<(u32, u32, u32)> = FxHashSet::default();
    for k in v.bricks.keys().chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k)) {
        let [x, y, z] = k.coords();
        if seen.insert((x >> 2, y >> 2, z >> 2)) {
            chunks.push(IVec3::new((x >> 2) as i32, (y >> 2) as i32, (z >> 2) as i32));
        }
    }
    chunks.sort_by_key(|c| (c.y, c.z, c.x));
    let budget = 8usize.min(PIECE_BOXES / chunks.len().max(1)).max(1);
    let of = |c: &IVec3| {
        let lo = *c * 64;
        let hi = (lo + IVec3::splat(64)).min(v.dims);
        tp_voxel::chunk_shapes(v, lo, hi, budget, mass_of, 1).shapes
    };
    // (a chunk at a time on every thread, in their order: a tree's took half the frame that felled it)
    #[cfg(not(target_arch = "wasm32"))]
    let parts: Vec<Vec<tp_voxel::Shape>> = {
        use rayon::prelude::*;
        chunks.par_iter().map(of).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let parts: Vec<Vec<tp_voxel::Shape>> = chunks.iter().map(of).collect();
    tp_voxel::merge_shapes(&parts.concat())
}

/// A resting object cut free starts tipping about the matter removed last (its hinge) toward its foot's centre (`tip`): the angular
/// velocity 0.4 rad/s about the horizontal axis across the fall, the velocity its origin has turning about the hinge.
pub fn tip(o: &VoxelObject, hinge: &[IVec3], bottom: &[(i32, i32)], tick: u64) -> Option<(DVec3, DVec3)> {
    if hinge.is_empty() || bottom.is_empty() {
        return None;
    }
    let nx = o.volume.dims.x;
    let (mut hx, mut hy, mut hz, mut fx, mut fz) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for c in hinge {
        hx += c.x as f64;
        hy += c.y as f64;
        hz += c.z as f64;
    }
    for &(c, _) in bottom {
        fx += (c % nx) as f64;
        fz += (c / nx) as f64;
    }
    let (hn, bn) = (hinge.len() as f64, bottom.len() as f64);
    hx /= hn;
    hy /= hn;
    hz /= hn;
    fx /= bn;
    fz /= bn;
    // (a cut centred on the foot, a blast all around: a direction from the tick)
    let (mut dx, mut dz) = (fx - hx, fz - hz);
    let l = hypot2(dx, dz);
    if l < 1.0 {
        let a = tick as f64 * 2.39996;
        dx = js_cos(a);
        dz = js_sin(a);
    } else {
        dx /= l;
        dz /= l;
    }
    let d = rotate(DVec3::new(dx, 0.0, dz), o.rotation);
    let h = to_world(o, DVec3::new((hx + 0.5) * 0.01, (hy + 0.5) * 0.01, (hz + 0.5) * 0.01));
    // (about the horizontal axis across the fall: the top goes toward d, at 0.4 rad/s)
    let axis = DVec3::new(d.z, 0.0, -d.x);
    let len = hypot3(axis.x, axis.y, axis.z);
    let k = 1.0 / if len == 0.0 { 1.0 } else { len };
    let w = DVec3::new(axis.x * k * 0.4, axis.y * k * 0.4, axis.z * k * 0.4);
    let r = o.position - h;
    let vel = DVec3::new(w.y * r.z - w.z * r.y, w.z * r.x - w.x * r.z, w.x * r.y - w.y * r.x);
    Some((vel, w))
}

/// Every cell with matter of `v`, brick by brick.
pub(crate) fn for_each_cell(v: &SparseVolume, mut f: impl FnMut(i32, i32, i32, u8)) {
    for (k, b) in &v.bricks {
        let [bx, by, bz] = k.coords().map(|c| c as i32 * 16);
        for i in 0..tp_voxel::BRICK_CELLS {
            let m = b.cells[i];
            if m != 0 {
                f(bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, m);
            }
        }
    }
    for (k, &m) in &v.uniform {
        if m == 0 {
            continue;
        }
        let [bx, by, bz] = k.coords().map(|c| c as i32 * 16);
        for i in 0..tp_voxel::BRICK_CELLS {
            f(bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, m);
        }
    }
}

/// The box `[lo, hi)` of cells.
pub(crate) fn cell_box(cells: &[[i32; 4]]) -> (IVec3, IVec3) {
    let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::ZERO);
    for c in cells {
        let p = IVec3::new(c[0], c[1], c[2]);
        lo = lo.min(p);
        hi = hi.max(p + IVec3::ONE);
    }
    (lo, hi)
}

/// A volume of `cells` shifted to `lo`, its dimensions `hi − lo` (`SparseVolume.fromEntries`).
pub(crate) fn cells_volume(cells: &[[i32; 4]], lo: IVec3, hi: IVec3) -> SparseVolume {
    let mut v = SparseVolume::new(hi - lo);
    for c in cells {
        v.set(c[0] - lo.x, c[1] - lo.y, c[2] - lo.z, c[3] as u8);
    }
    v
}

/// A piece's bricks as its volume (`SparseVolume.fromBricks`).
pub(crate) fn piece_volume(piece: tp_physics::parts::PartPiece) -> SparseVolume {
    let mut v = SparseVolume::new(piece.dims);
    for (k, cells) in piece.bricks {
        v.replace_brick_cells(k, cells, None);
    }
    for (k, m) in piece.uniform {
        v.replace_brick_uniform(k, m);
    }
    v
}

/// The upright axis's height under which a felled object lies (`FELLED_LYING`), and its spin's damping then (`FELLED_DAMPING`, 1/s).
pub const FELLED_LYING: f64 = 0.7;
pub const FELLED_DAMPING: f32 = 4.0;

/// Rubble comes to rest (`RUBBLE_DAMPING`, the scene's `settle.damping`, linear and angular, 1/s): a large piece (over `RUBBLE_LEAST`
/// cells, `settle.maxVoxels`) of a fracture, or cut free, damped while it touches static matter, from `RUBBLE_AFTER` steps after it was
/// made. Pressed against each other or rocking on a slope, pieces kept moving at 0.1 m/s for as long as they were looked at.
pub const RUBBLE_DAMPING: (f32, f32) = (1.0, 2.0);
pub const RUBBLE_AFTER: u64 = 30;
pub const RUBBLE_LEAST: u64 = 4000;
/// Rubble at rest this many steps is frozen where it lies; still moving this long after it was made (steps, `settle.latest` 6 s), slower
/// than `REST_SLOW` (m/s), too.
pub const REST_STEPS: u64 = 60;
pub const RUBBLE_LATE: u64 = 360;
pub const REST_SLOW: f64 = 0.7;
/// How long a felled object may take to fall (steps): past it, one still standing is damped as rubble.
pub const FELLED_FALL: u64 = 240;

impl VoxelWorld {
    /// The felled objects tilted past `FELLED_LYING`: their spin damped, and no longer looked at (`felling` of the physics' step).
    pub(crate) fn damp_felled(&mut self) {
        let mut i = self.felling.len();
        while i > 0 {
            i -= 1;
            let oid = self.felling[i];
            let Some(o) = self.objects.get(oid) else {
                self.felling.swap_remove(i);
                continue;
            };
            let Some(b) = o.body else { continue };
            let q = o.rotation;
            if 1.0 - 2.0 * (q.x * q.x + q.z * q.z) < FELLED_LYING {
                self.physics.set_angular_damping(b, FELLED_DAMPING);
                self.felling.remove(i);
            }
        }
    }

    /// Rubble's damping on or off as it touches static matter or leaves it (`physics-world.ts`, phase 33.4): a piece of a fracture, an
    /// object cut free; the oracle leaves felled ones out, here one lying is damped too (the halves of a sliced tree rocked on their crowns
    /// for good), never one still falling.
    pub(crate) fn damp_rubble(&mut self) {
        let tick = self.tick;
        let mut settle: Vec<ObjectId> = Vec::new();
        for (id, o) in self.objects.iter_mut() {
            // (a fracture's large piece, as the oracle's; anything cut free, small or not: crumbs of a sliced crown rolled for 30 s)
            // (a piece cut off, a fragment of no fracture: since it was made. Looked at by nobody, crumbs touching each other never slept)
            let cut_off = o.fragment && o.broken_of.is_none();
            let made = self.physics.filter_meta.get(&id).map(|m| m.born_tick);
            // (or since what held it went: one that rested, then fell again, has no step it was made any more)
            let freed = if cut_off { made.max(o.freed) } else { o.freed.filter(|_| !o.fragment) };
            if o.mode != Mode::Rigid || !(freed.is_some() || (o.broken_of.is_some() && o.volume.solid_count > RUBBLE_LEAST)) {
                continue;
            }
            let Some(h) = o.body else { continue };
            // (a felled one while it may still be falling; standing after that, it trembled on its foot for good)
            if o.felled && self.felling.contains(&id) && freed.is_none_or(|at| tick < at + FELLED_FALL) {
                continue;
            }
            let born = self.physics.filter_meta.get(&id).map_or(0, |m| m.born_tick);
            let since_born = freed.unwrap_or(born).max(born);
            let on_static = self.physics.contacts.enabled_count.get(&h).is_some_and(|&n| n > 0);
            let on_any = on_static || (freed.is_some() && self.physics.has_body_contact(h));
            let on = on_any && tick.saturating_sub(since_born) > RUBBLE_AFTER;
            let on_ground = on_static && tick.saturating_sub(since_born) > RUBBLE_AFTER;
            // (at rest on static matter, within `REST_DRIFT` and `REST_TURN` of where its rest began for `REST_STEPS`, or still moving
            // `RUBBLE_LATE` after it was made or cut free, slowly: frozen where it lies when matter holds it from under it, as the
            // oracle's (`settlePiece`, phase 33.4, session 86). Pieces of a tree crept down a slope at 4 cm/s and never slept)
            // (never one a hand holds)
            // (the step it was made or cut free known: a piece with neither is not looked at)
            if on_ground && (freed.is_some() || made.is_some()) && !self.physics.grabs.values().any(|g| g.body == h) {
                let since = freed.unwrap_or(born).max(made.unwrap_or(0));
                if let Some((p, q, v, _, _)) = self.physics.body_pose(h) {
                    let a = o.rest_at.get_or_insert((p, q, tick));
                    if a.0.distance(p) > tp_physics::REST_DRIFT || 1.0 - a.1.dot(q).abs() > tp_physics::REST_TURN {
                        *a = (p, q, tick);
                    }
                    let tried = o.rest_tried.is_some_and(|t| tick < t + REST_STEPS);
                    if !tried && (tick - a.2 >= REST_STEPS || (tick.saturating_sub(since) >= RUBBLE_LATE && v.length() < REST_SLOW)) {
                        settle.push(id);
                    }
                }
            } else {
                o.rest_at = None;
            }
            // (by its body: one made again has none)
            if on == (o.damped == Some(h)) {
                continue;
            }
            o.damped = on.then_some(h);
            let spin = if o.felled { FELLED_DAMPING } else { o.angular_damping };
            let (linear, angular) = if on { (RUBBLE_DAMPING.0, RUBBLE_DAMPING.1.max(spin)) } else { (o.linear_damping, spin) };
            self.physics.set_linear_damping(h, linear);
            self.physics.set_angular_damping(h, angular);
        }
        for id in settle {
            // (none held from under it: it goes on, looked at again `REST_STEPS` later; each try reads its whole volume, a tree's a
            // million cells at every step)
            if !self.settle_piece(id) {
                if let Some(o) = self.objects.get_mut(id) {
                    (o.rest_at, o.rest_tried) = (None, Some(tick));
                }
            }
        }
    }
}
