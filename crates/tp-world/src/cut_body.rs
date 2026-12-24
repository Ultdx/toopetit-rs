//! A moving object cut (`splitDisconnected` for a body, `voxel-world.ts`) or sliced along a plane.
//!
//! **Cut**: the cells taken from a body are looked at once a step. What they leave joined to nothing falls off as bodies of its own, with
//! its motion; the largest piece stays the object. Its boxes and its mass are made again from its matter ([`VoxelWorld::rebuild_body`],
//! what a crash's dent uses too), its joints and what holds it kept.
//!
//! **Sliced** ([`Command::Slice`](crate::Command::Slice)): parted along a plane, no matter lost, each piece an object that can be held and
//! sliced again. A static object that rests on something becomes bodies. The oracle has no such cut.
//!
//! Cutting is done in an object's cells; metres become cells, and cells metres, in one place per function.

use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3};
use tp_physics::granular_throw::{Entry, GrainBlast, GrainParent, clods, scatter};
use tp_physics::parts::{PartSearch, part_cells};
use tp_physics::slice::slice;
use tp_physics::{MAX_GRAINS, ObjectFrame, ObjectId, RUBBLE_VOXELS};
use tp_voxel::{BRICK_CELLS, BrickKey, IslandReader, SparseVolume, VOXEL, detached_islands_limited};

use crate::cut_resting::{HEAVY_CELLS, cell_box, cells_volume, piece_volume};
use crate::object::{Mode, VoxelObject, piece_name};
use crate::supports::{Footing, RestsOn, SupportRegion};
use crate::transactions::{BrickDelta, BrickState, TargetVolume, TransactionEntry};
use crate::world::VoxelWorld;

/// Nothing larger is sliced (cells): the cut and the bodies it makes would be felt, and it is a building or the ground.
const SLICE_MOST: u64 = 3_000_000;
/// The boxes of a sliced piece at most: tighter voxel fit plus plane-clipped convex colliders along angled cut faces.
pub(crate) const SLICE_BOXES: usize = 64;

/// What a slice made.
#[derive(Debug, Clone, Default)]
pub struct SliceReport {
    /// The object itself, then the pieces that left it.
    pub pieces: Vec<ObjectId>,
}

/// What undoes a slice: how its object stood and the pieces it made.
#[derive(Clone)]
pub struct SliceUndo {
    object: ObjectId,
    /// The object and its pieces with the cells each has: whole while it has as many.
    parts: Vec<(ObjectId, u64)>,
    mode: Mode,
    position: DVec3,
    rotation: DQuat,
    rests_on: Option<RestsOn>,
    footprint: Option<Footing>,
    /// The plane in the object's cells, the sides' speed (m/s).
    plane: (DVec3, DVec3),
    apart: f64,
}

/// A volume read by an island search.
struct Cells<'a>(&'a SparseVolume);

impl IslandReader for Cells<'_> {
    fn dims(&self) -> IVec3 {
        self.0.dims
    }
    fn get(&mut self, x: i32, y: i32, z: i32) -> u8 {
        self.0.get(x, y, z)
    }
    fn uniform_at(&mut self, key: BrickKey) -> u8 {
        self.0.uniform_at(key)
    }
    fn cells(&self, key: BrickKey) -> Option<&[u8; BRICK_CELLS]> {
        self.0.bricks.get(&key).map(|b| &*b.cells)
    }
}

/// The pieces that leave a moving object once cells `removed` left it, each its cells `[x, y, z, matter]`: every closed one when a side was
/// left open, else all but the largest. `heavy`: searched part of brick by part of brick (an object of more than `HEAVY_CELLS` cells that
/// falls whole).
pub fn loose_parts(v: &SparseVolume, removed: &[IVec3], heavy: bool) -> Vec<Vec<[i32; 4]>> {
    let (mut closed, open) = if heavy {
        let mut search = PartSearch::new(v, removed, false, usize::MAX);
        let found = search.run();
        let mut memo = std::mem::take(&mut search.memo);
        (found.closed.iter().map(|n| part_cells(v, n, &mut memo)).collect(), found.open_count > 0)
    } else {
        let found = detached_islands_limited(&mut Cells(v), removed, false, usize::MAX);
        (found.closed, found.open_count > 0)
    };
    if open {
        return closed;
    }
    closed.sort_by_key(|p| std::cmp::Reverse(p.len()));
    closed.into_iter().skip(1).collect()
}

/// A body's motion: its centre of mass, its velocity there, its spin.
#[derive(Clone, Copy, Default)]
struct Motion {
    at: DVec3,
    velocity: DVec3,
    spin: DVec3,
}

/// A piece to put in the world: its matter, its corner in its parent's cells, a velocity of its own, and optional cut planes in its local cells.
struct Piece {
    volume: SparseVolume,
    lo: IVec3,
    push: DVec3,
    cut_planes: Vec<(DVec3, DVec3)>,
}

impl VoxelWorld {
    /// Whether an object's removed cells go through [`Self::split_body`]: a rigid body, not soft, not an actor's part.
    pub(crate) fn cut_body(&self, id: ObjectId, o: &VoxelObject) -> bool {
        o.mode == Mode::Rigid && o.body.is_some() && o.soft.is_none() && o.regional.is_none() && !self.model_actors.part_of.contains_key(&id)
    }

    /// A moving object cut: what no longer holds to it leaves it, as grains when it is sand, clods when it is soil, rubble when it is small,
    /// else as a body; then its own body made again.
    pub(crate) fn split_body(&mut self, oid: ObjectId, removed: &[IVec3]) {
        let volume = Arc::clone(&self.objects[oid].volume);
        let heavy = volume.solid_count > HEAVY_CELLS && self.falls_whole(&volume);
        let mut pieces = Vec::new();
        for cells in loose_parts(&volume, removed, heavy) {
            let o = &mut self.objects[oid];
            let v = o.volume_mut();
            for c in &cells {
                v.set(c[0], c[1], c[2], 0);
            }
            let frame = ObjectFrame { position: o.position, rotation: [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w] };
            let parent = GrainParent { frame, velocity: o.velocity };
            let left = self.throw_loose(&parent, cells);
            if left.len() > RUBBLE_VOXELS && (left.len() <= self.least_piece || !self.fragment_room(parent.frame.position)) {
                self.crumble(&parent, &left);
            } else if left.len() > RUBBLE_VOXELS {
                let cells: Vec<[i32; 4]> = left.iter().map(|(c, m)| [c.x, c.y, c.z, i32::from(*m)]).collect();
                let (lo, hi) = cell_box(&cells);
                pieces.push(Piece { volume: cells_volume(&cells, lo, hi), lo, push: DVec3::ZERO, cut_planes: Vec::new() });
            }
        }
        // Small surface nibbles (e.g. a few burnt voxels per fire tick) with no detached islands
        // don't need a full Rapier collider rebuild every tick; preserve sliced box resolution too.
        if pieces.is_empty() && removed.len() < 64 && self.objects[oid].volume.solid_count > 0 {
            return;
        }
        let keep_sliced = !self.objects[oid].cut_planes.is_empty();
        self.part_body(oid, pieces, !keep_sliced);
    }

    /// Cells cut off that leave as grains: sand in clumps, soil and grass in clods, a small piece of anything as one grain with its cells.
    /// The others returned.
    pub(crate) fn throw_loose(&mut self, parent: &GrainParent, cells: Vec<[i32; 4]>) -> Vec<Entry> {
        let entries: Vec<Entry> = cells.into_iter().map(|c| (IVec3::new(c[0], c[1], c[2]), c[3] as u8)).collect();
        let (blast, mut out) = (GrainBlast::default(), Vec::new());
        let flying = self.granular.grains.len();
        let left = scatter(&self.granular.table, flying, parent, entries, &blast, &mut out);
        let mut left = clods(&self.granular.table, flying + out.len(), parent, left, &blast, &mut out);
        if (1..=RUBBLE_VOXELS).contains(&left.len()) && flying + out.len() < MAX_GRAINS {
            out.extend(tp_physics::granular_throw::rubble(flying + out.len(), parent, &left, &blast));
            left.clear();
        }
        let tick = self.tick;
        for t in out {
            self.granular.spawn_cells(t.p, t.v, tick, t.m, t.n, t.piece, t.ms, 0);
        }
        left
    }

    /// Cells that fall as rubble, clumps of `RUBBLE_VOXELS` at most, while the grains have room; the rest is lost (`retire`).
    pub(crate) fn crumble(&mut self, parent: &GrainParent, cells: &[Entry]) {
        let (blast, tick) = (GrainBlast::default(), self.tick);
        for part in cells.chunks(RUBBLE_VOXELS) {
            let flying = self.granular.grains.len();
            if flying >= MAX_GRAINS {
                return;
            }
            if let Some(t) = tp_physics::granular_throw::rubble(flying, parent, part, &blast) {
                self.granular.spawn_cells(t.p, t.v, tick, t.m, t.n, t.piece, t.ms, 0);
            }
        }
    }

    /// `pieces` made objects of their own, moving as object `oid` did where they were, and its own body made again. `debris`: pieces the world
    /// may freeze or clear when it has too many (a cut's); a slice's are kept. The new objects.
    fn part_body(&mut self, oid: ObjectId, pieces: Vec<Piece>, debris: bool) -> Vec<ObjectId> {
        let motion = |w: &Self, id: ObjectId| {
            let rb = w.physics.bodies.get(w.objects.get(id)?.body?)?;
            let (c, v, a) = (rb.center_of_mass(), rb.linvel(), rb.angvel());
            let d = |v: rapier3d::prelude::Vector| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
            Some(Motion { at: w.physics.origin.rapier_to_world(c), velocity: d(v), spin: d(a) })
        };
        if let Some(h) = self.objects[oid].body {
            self.physics.let_go(h);
        }
        let was = motion(self, oid).unwrap_or_default();
        let group = self.spawn_group_seq;
        self.spawn_group_seq += 1;
        let mut made: Vec<(ObjectId, IVec3)> = Vec::new();
        for p in pieces {
            let o = &self.objects[oid];
            let (position, rotation, scale) = (o.position + o.rotation * (p.lo.as_dvec3() * VOXEL), o.rotation, o.density_scale);
            let (friction, restitution, linear, angular) = (o.friction, o.restitution, o.linear_damping, o.angular_damping);
            let (base, palette, felled, freed) = (o.name.clone(), Arc::clone(&self.palette), o.felled, o.freed);
            let volume = SparseVolume::painted_as(p.volume, o.volume.paint_from(p.lo));
            let id = self.objects.insert_with_key(|id| {
                let mut n = VoxelObject::new(id, piece_name(&base, id), Mode::Rigid, volume);
                (n.position, n.rotation, n.density_scale) = (position, rotation, scale);
                (n.friction, n.restitution, n.linear_damping, n.angular_damping) = (friction, restitution, linear, angular);
                // (a piece of a felled tree is one: its crown's airy boxes hold nothing up, its spin damped once it lies)
                (n.felled, n.freed) = (felled, freed);
                n.mass = n.estimate_mass(&palette) * scale;
                n.fragment = debris;
                n.cut_planes = p.cut_planes;
                n
            });
            self.attach_body_of(id, was.velocity, was.spin, debris, if debris { 12 } else { SLICE_BOXES });
            if felled {
                self.felling.push(id);
            }
            // (the velocity it had there, turning with the object it was part of)
            if let (Some(m), Some(h)) = (motion(self, id), self.objects[id].body) {
                let v = was.velocity + was.spin.cross(m.at - was.at) + p.push;
                if let Some(rb) = self.physics.bodies.get_mut(h) {
                    rb.set_linvel(rapier3d::prelude::Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                }
            }
            made.push((id, p.lo));
        }
        // (a static one's made now)
        if self.objects[oid].body.is_none() {
            self.attach_body_of(oid, DVec3::ZERO, DVec3::ZERO, false, SLICE_BOXES);
        } else {
            self.rebuild_body_in(oid, if debris { 12 } else { SLICE_BOXES });
        }
        // Debris fragments ignore sibling overlap while separating; sliced pieces have exact
        // plane-clipped colliders that are already disjoint across the cut face, so keeping
        // collision active prevents an upper half from falling through the lower half.
        if !made.is_empty() && debris {
            for id in made.iter().map(|m| m.0).chain([oid]) {
                let meta = self.physics.filter_meta.entry(id).or_default();
                (meta.object, meta.is_fragment, meta.born_tick, meta.spawn_group) = (Some(id), true, self.tick, group);
            }
        }
        self.hand_over_grabs(oid, &made);
        made.into_iter().map(|m| m.0).collect()
    }

    /// What held object `oid` where a piece left it holds that piece now.
    fn hand_over_grabs(&mut self, oid: ObjectId, made: &[(ObjectId, IVec3)]) {
        let near = |o: &VoxelObject, c: DVec3| {
            let c = c.floor().as_ivec3();
            (-1..=1).any(|x| (-1..=1).any(|y| (-1..=1).any(|z| o.volume.get(c.x + x, c.y + y, c.z + z) != 0)))
        };
        let objects = &self.objects;
        for g in self.physics.grabs.values_mut().filter(|g| g.object == oid) {
            let at = g.anchor_local / VOXEL;
            if objects.get(oid).is_some_and(|o| near(o, at)) {
                continue;
            }
            let held = made.iter().find(|(id, lo)| objects.get(*id).is_some_and(|o| near(o, at - lo.as_dvec3())));
            if let Some((id, lo, body)) = held.and_then(|(id, lo)| Some((*id, *lo, objects.get(*id)?.body?))) {
                (g.object, g.body) = (id, body);
                g.anchor_local -= lo.as_dvec3() * VOXEL;
            }
        }
    }

    /// A body's boxes, its contact points and its mass made again from its matter as it is now: after a cut, a slice, a dent. Its motion, its
    /// joints and what holds it are kept. An object with no matter left goes.
    pub fn rebuild_body(&mut self, oid: ObjectId) {
        self.rebuild_body_in(oid, 12);
    }

    fn rebuild_body_in(&mut self, oid: ObjectId, boxes: usize) {
        let Some(o) = self.objects.get(oid) else { return };
        let Some(body) = o.body else { return };
        if o.volume.solid_count == 0 {
            self.remove_object(oid);
            return;
        }
        let (revision, dims) = (o.revision, o.volume.dims);
        let cut_planes_m: Vec<(DVec3, DVec3)> = o.cut_planes.iter().map(|&(p, n)| (p * VOXEL, n)).collect();
        let shapes = self.body_shapes(oid, boxes, 0);
        self.physics.replace_voxel_shapes_clipped(body, oid, &shapes, false, &cut_planes_m);
        self.set_matter_friction(oid, body);
        let members = [(&shapes[..], DVec3::ZERO, glam::DQuat::IDENTITY, dims.to_array(), false)];
        self.physics.contacts.ensure_points(body, revision, &members, false, false, true);
        self.touch_by_matter(oid, body, &shapes);
        // (a vehicle weighs what its scene says)
        if self.objects[oid].vehicle_id.is_some() {
            let wanted = self.vehicles.iter().find(|v| v.id == oid).and_then(|v| v.spec.mass);
            let has = self.physics.bodies.get(body).map_or(0.0, |b| f64::from(b.mass()));
            if let (Some(m), true) = (wanted, has > 0.0) {
                crate::vehicles_world::scale_mass(&mut self.physics, body, m / has);
            }
            return;
        }
        let palette = Arc::clone(&self.palette);
        let o = &mut self.objects[oid];
        o.mass = o.estimate_mass(&palette) * o.density_scale;
    }

    /// An object parted along the plane through `point` (world, m) across `normal`, the sides leaving each other at `apart` m/s: no matter
    /// lost, each piece a body. Refused for what cannot move, or when the plane parts nothing. Undone by `Command::Undo`.
    pub fn slice_object(&mut self, oid: ObjectId, point: DVec3, normal: DVec3, apart: f64) -> Result<SliceReport, &'static str> {
        let (report, entry) = self.slice_entry(oid, point, normal, apart)?;
        let id = self.transactions.allocate_id();
        self.transactions.push(TransactionEntry { id, ..entry });
        Ok(report)
    }

    /// An undone slice made again.
    pub(crate) fn slice_again(&mut self, s: &SliceUndo) -> Result<TransactionEntry, &'static str> {
        let o = self.objects.get(s.object).ok_or("no such object")?;
        let (point, normal) = (o.position + o.rotation * (s.plane.0 * VOXEL), o.rotation * s.plane.1);
        Ok(self.slice_entry(s.object, point, normal, s.apart)?.1)
    }

    /// The pieces of a slice taken away, its object about to have their matter again; false (nothing done) when one of them has lost or gained
    /// matter since.
    pub(crate) fn unslice(&mut self, s: &SliceUndo) -> bool {
        if s.parts.iter().any(|&(id, n)| self.objects.get(id).is_none_or(|o| o.volume.solid_count != n)) {
            return false;
        }
        for &(id, _) in s.parts.iter().filter(|p| p.0 != s.object) {
            self.remove_object(id);
        }
        true
    }

    /// A slice's object, whole again, where it stood.
    pub(crate) fn stand_again(&mut self, s: &SliceUndo) {
        let Some(o) = self.objects.get_mut(s.object) else { return };
        (o.position, o.rotation, o.velocity, o.angular_velocity) = (s.position, s.rotation, DVec3::ZERO, DVec3::ZERO);
        o.removed.clear();
        o.cut_planes.pop();
        // (frozen where it lay since, `damp_rubble`: a body again where it stood)
        if o.body.is_none() && s.mode == Mode::Rigid {
            (o.mode, o.rests_on, o.footprint, o.rest_at) = (Mode::Rigid, None, None, None);
            self.static_objects_dirty = true;
            self.attach_body_of(s.object, DVec3::ZERO, DVec3::ZERO, false, SLICE_BOXES);
            return;
        }
        let Some(body) = o.body else { return };
        if s.mode == Mode::Static {
            (o.mode, o.body, o.rests_on, o.footprint) = (Mode::Static, None, s.rests_on, s.footprint.clone());
            self.physics.remove_body(body);
            self.physics.filter_meta.remove(&s.object);
            self.static_objects_dirty = true;
            return;
        }
        let at = self.physics.origin.world_to_rapier(s.position);
        self.physics.let_go(body);
        if let Some(rb) = self.physics.bodies.get_mut(body) {
            let q = s.rotation.as_quat();
            rb.set_position(rapier3d::prelude::Pose::from_parts(at, rapier3d::prelude::Rotation::from_xyzw(q.x, q.y, q.z, q.w)), true);
            rb.set_linvel(rapier3d::prelude::Vector::ZERO, true);
            rb.set_angvel(rapier3d::prelude::Vector::ZERO, true);
        }
        self.rebuild_body(s.object);
    }

    /// The moving objects an undo or a redo wrote: their bodies as their matter is now.
    pub(crate) fn rebuild_edited(&mut self, entry: &TransactionEntry) {
        let mut ids: Vec<ObjectId> = entry.deltas.iter().filter_map(|d| if let TargetVolume::Object(id) = d.target { Some(id) } else { None }).collect();
        ids.dedup();
        for id in ids {
            if self.objects.get(id).is_some_and(|o| self.cut_body(id, o)) {
                self.rebuild_body(id);
            }
        }
    }

    /// [`Self::slice_object`], and what undoes it.
    fn slice_entry(&mut self, oid: ObjectId, point: DVec3, normal: DVec3, apart: f64) -> Result<(SliceReport, TransactionEntry), &'static str> {
        let Some(o) = self.objects.get(oid) else { return Err("no such object") };
        if o.regional.is_some() || o.structure.is_some() || o.soft.is_some() || o.vehicle_id.is_some() || self.model_actors.part_of.contains_key(&oid) {
            return Err("this object cannot be sliced");
        }
        match o.mode {
            Mode::Rigid => {}
            // (a room's walls and floor, met behind what one aims at)
            Mode::Static if o.rests_on.is_none() => return Err("it is fixed"),
            Mode::Static => {}
            _ => return Err("this object cannot be sliced"),
        }
        if o.volume.solid_count > SLICE_MOST {
            return Err("it is too large");
        }
        // (in its cells)
        let back = o.rotation.conjugate();
        let (at, across) = (back * (point - o.position) / VOXEL, back * normal);
        let away = normal.normalize_or_zero() * (apart * 0.5);
        let Some(cut) = slice(&o.volume, at, across) else { return Err("the plane parts nothing") };
        let mut undo = SliceUndo {
            object: oid,
            parts: Vec::new(),
            mode: o.mode,
            position: o.position,
            rotation: o.rotation,
            rests_on: o.rests_on,
            footprint: o.footprint.clone(),
            plane: (at, across),
            apart,
        };
        let was_static = o.mode == Mode::Static;
        if was_static {
            // (what rested on it is looked at again; a scattered one leaves its column)
            let (lo, hi) = o.world_aabb();
            self.support_regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
            self.release_scattered(oid);
            self.static_objects_dirty = true;
        }
        let o = &mut self.objects[oid];
        let v = o.volume_mut();
        let mut deltas = Vec::with_capacity(cut.writes.len());
        for (key, cells) in cut.writes {
            let before = BrickState::capture(v, key);
            match cells {
                Some(c) => v.replace_brick_cells(key, c, None),
                None => v.replace_brick_uniform(key, 0),
            }
            deltas.push(BrickDelta { target: TargetVolume::Object(oid), key, base: 0, before, after: BrickState::capture(v, key), expected_revision_after: 0 });
        }
        // (cut free: damped as rubble once it lies, `damp_rubble`. Not felled: with their crowns' airy boxes left out, as a felled tree's, a
        // tree's halves lay on their trunks and rolled three times as far)
        o.freed = Some(self.tick);
        if was_static {
            (o.rests_on, o.footprint) = (None, None);
        }
        // Record the exact slice half-space `(point_cells, outward_normal)` on both sides so
        // Rapier colliders along angled cut faces are clipped flush with zero overhang.
        let prev_planes = o.cut_planes.clone();
        let unit_across = across.normalize_or_zero();
        if unit_across.length_squared() > 0.5 {
            // Kept side: `cut.front == true` means `(x - at) · across >= 0`, so outward normal is `-unit_across`.
            let kept_out = if cut.front { -unit_across } else { unit_across };
            o.cut_planes.push((at, kept_out));
            if o.cut_planes.len() > 4 {
                o.cut_planes.remove(0);
            }
        }
        let pieces = cut
            .pieces
            .into_iter()
            .map(|p| {
                let lo_f = p.piece.lo.as_dvec3();
                let mut planes: Vec<(DVec3, DVec3)> = prev_planes.iter().map(|&(pt, n)| (pt - lo_f, n)).collect();
                if unit_across.length_squared() > 0.5 {
                    let piece_out = if p.front { -unit_across } else { unit_across };
                    planes.push((at - lo_f, piece_out));
                    if planes.len() > 4 {
                        planes.remove(0);
                    }
                }
                Piece {
                    lo: p.piece.lo,
                    push: if p.front { away } else { -away },
                    volume: piece_volume(p.piece),
                    cut_planes: planes,
                }
            })
            .collect();
        let mut report = SliceReport { pieces: vec![oid] };
        report.pieces.extend(self.part_body(oid, pieces, false));
        if let Some(rb) = self.objects.get(oid).and_then(|o| o.body).and_then(|h| self.physics.bodies.get_mut(h)) {
            let push = if cut.front { away } else { -away };
            rb.set_linvel(rb.linvel() + rapier3d::prelude::Vector::new(push.x as f32, push.y as f32, push.z as f32), true);
        }
        undo.parts = report.pieces.iter().filter_map(|&id| Some((id, self.objects.get(id)?.volume.solid_count))).collect();
        let revision = self.objects.get(oid).map_or(0, |o| o.revision);
        deltas.iter_mut().for_each(|d| d.expected_revision_after = revision);
        Ok((report, TransactionEntry { id: 0, label: "slice".into(), deltas, slice: Some(Box::new(undo)), objects: None, bytes: 0 }))
    }
}
