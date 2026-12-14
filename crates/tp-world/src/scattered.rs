//! The scattered objects of the terrain's columns as world objects (`TerrainField.integrate`, `makeScatter`, `unload`): each instance
//! of a loaded column a static object resting on the terrain, its variant's volume shared until it is written, made when its column
//! arrives and dropped when it leaves; one written or released keeps living (a cut tree does not grow again: the oracle stores its
//! bricks with the column, the port keeps the object), one released is never made again.
//!
//! What a rule says of its plants' contacts (`solid`, `collider`: `tp_scene::plants`) holds while they stand: the static matter has the part
//! of them that stops something, or the shape that stands for it, and their cells apart, for who asks for all there is. One cut down or
//! blown off is a body like another.

use std::sync::Arc;

use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use tp_physics::{ObjectId, StaticObjectEntry};
use tp_scene::Contact;
use tp_voxel::SparseVolume;

use crate::object::{Mode, ScatterMark, VoxelObject};
use crate::queries::WorldRayHit;
use crate::supports::RestsOn;
use crate::world::VoxelWorld;

/// What of a scattered object stops what meets it, at one of its revisions.
pub(crate) struct ObjectContact {
    revision: u64,
    contact: Contact,
    /// The box of it, in its frame (voxels).
    lo: IVec3,
    hi: IVec3,
}

impl ObjectContact {
    fn new(revision: u64, contact: Contact) -> Self {
        let (mut lo, mut hi) = (IVec3::ZERO, IVec3::ZERO);
        if let Contact::Shape(v) = &contact {
            (lo, hi) = (v.dims, IVec3::ZERO);
            for k in v.bricks.keys().chain(v.uniform.keys()) {
                let a = IVec3::from_array(k.coords().map(|c| c as i32 * 16));
                (lo, hi) = (lo.min(a), hi.max((a + 16).min(v.dims)));
            }
        }
        Self { revision, contact, lo, hi }
    }
}

impl VoxelObject {
    /// Nothing of it stops anything: one goes through it where it stands.
    pub fn lets_through(&self) -> bool {
        self.mode == Mode::Static && self.contact.as_ref().is_some_and(|c| matches!(c.contact, Contact::Nothing))
    }
}

impl VoxelWorld {
    /// The static objects as what meets them finds them, and those one goes through, in part or whole, with all their cells.
    pub(crate) fn static_entries(&mut self) -> (Vec<StaticObjectEntry>, Vec<StaticObjectEntry>) {
        let rules = if self.scatter_ids.is_empty() { None } else { self.terrain.with_job(|job| job.contact_rules()) };
        if let Some(rules) = rules.filter(|r| r.iter().any(Option::is_some)) {
            for o in self.objects.values_mut() {
                let Some(mark) = o.scatter.filter(|_| o.mode == Mode::Static) else { continue };
                let Some(rule) = rules.get(mark.rule).and_then(Option::as_ref) else { continue };
                if o.contact.as_ref().is_some_and(|c| c.revision == o.revision) {
                    continue;
                }
                // (as it grew, the shape made once for all of its variant; changed, what is left of it)
                let contact = if mark.intact(o) && !rule.nothing() {
                    self.terrain.with_job(|job| job.variant_contact(mark.rule, mark.seed).ok()).flatten().unwrap_or_default()
                } else {
                    rule.of_written(&o.volume)
                };
                o.contact = Some(Arc::new(ObjectContact::new(o.revision, contact)));
            }
        }
        let (mut solid, mut whole) = (Vec::new(), Vec::new());
        for o in self.objects.values().filter(|o| o.mode == Mode::Static && o.volume.solid_count > 0) {
            let entry = o.as_static_entry();
            match o.contact.as_ref().map(|c| (&c.contact, c)) {
                None | Some((Contact::Cells, _)) => {}
                Some((Contact::Nothing, _)) => {
                    whole.push(entry);
                    continue;
                }
                Some((Contact::Shape(volume), c)) => {
                    let mut part = entry.clone();
                    part.volume = Arc::clone(volume);
                    (part.lo, part.hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
                    for k in 0..8 {
                        let corner = IVec3::new(
                            if k & 1 == 0 { c.lo.x } else { c.hi.x },
                            if k & 2 == 0 { c.lo.y } else { c.hi.y },
                            if k & 4 == 0 { c.lo.z } else { c.hi.z },
                        );
                        let w = o.position + o.rotation * (corner.as_dvec3() * 0.01);
                        (part.lo, part.hi) = (part.lo.min(w), part.hi.max(w));
                    }
                    solid.push(part);
                    whole.push(entry);
                    continue;
                }
            }
            solid.push(entry);
        }
        (solid, whole)
    }

    /// The scattered objects of the columns loaded and unloaded since the last call.
    pub fn integrate_scatter(&mut self) {
        self.integrate_columns(true);
    }

    /// As [`Self::integrate_scatter`]; unless `now`, with the columns' threads running, the objects of a column whose volumes are not made
    /// yet come at a later call.
    pub(crate) fn integrate_columns(&mut self, now: bool) {
        let left = std::mem::take(&mut self.terrain.left);
        for key in left {
            if self.terrain.columns.contains_key(&key) {
                continue;
            }
            let Some(ids) = self.scatter_of.remove(&key) else { continue };
            let mut dropped = false;
            for id in ids {
                let intact = self.objects.get(id).is_some_and(|o| o.scatter.is_some_and(|s| s.intact(o)));
                if intact {
                    if let Some(o) = self.objects.remove(id) {
                        self.scatter_ids.remove(&o.name);
                        dropped = true;
                    }
                }
            }
            if dropped {
                self.static_objects_dirty = true;
            }
        }
        let arrived = std::mem::take(&mut self.terrain.arrived);
        for key in arrived {
            if !self.terrain.columns.contains_key(&key) || self.scatter_of.contains_key(&key) {
                continue;
            }
            if !now && !self.terrain.scattered_ready(key.0, key.1) {
                self.terrain.arrived.push(key);
                continue;
            }
            let list = self.terrain.scattered(key.0, key.1);
            let mut ids = Vec::with_capacity(list.len());
            for s in list {
                if self.released_scatter.contains(&s.id) {
                    continue;
                }
                // (one kept from before its column left: the same object again)
                if let Some(&oid) = self.scatter_ids.get(&s.id) {
                    if self.objects.contains_key(oid) {
                        ids.push(oid);
                        continue;
                    }
                }
                let name = s.id.clone();
                let oid = self.objects.insert_with_key(|id| {
                    let mut o = VoxelObject::new(id, name, Mode::Static, SparseVolume::new(glam::IVec3::ONE));
                    o.volume = s.volume;
                    o.position = s.position;
                    o.rotation = s.rotation;
                    o.streamed = true;
                    o.rests_on = Some(RestsOn::Terrain);
                    o.scatter = Some(ScatterMark {
                        rule: s.rule,
                        seed: s.seed,
                        column: key,
                        stamped_at: (s.position, s.rotation),
                        born: o.revision,
                        decor: s.decor,
                    });
                    o
                });
                self.scatter_ids.insert(s.id, oid);
                ids.push(oid);
            }
            if !ids.is_empty() {
                self.static_objects_dirty = true;
            }
            self.scatter_of.insert(key, ids);
        }
    }

    /// What a hand pointed along `dir` from `eye` reaches within `max` m, its columns loaded or not (`raycast` meets the loaded ones
    /// alone, a few metres around; `reachDistant`, `castSolid` in the oracle, by the render tree): the first scattered object or
    /// ground of the columns not loaded is found by its generator, its columns loaded with what stands on them, and the ray cast
    /// again. A tree 30 m away cut without it stayed whole: its column came with the cut, the tree after it. What one goes through does not
    /// stop it, so that a thing is put down behind a bush: a tool that cuts the bush asks [`Self::reach_whole`].
    pub fn reach(&mut self, eye: DVec3, dir: DVec3, max: f64) -> Option<WorldRayHit> {
        self.reach_past(eye, dir, max, &[])
    }

    /// [`Self::reach`] past the objects and the actors of these names ([`Self::raycast_past`]).
    pub fn reach_past(&mut self, eye: DVec3, dir: DVec3, max: f64, ignore: &[&str]) -> Option<WorldRayHit> {
        self.reach_for(eye, dir, max, ignore, false)
    }

    /// [`Self::reach_past`], stopped by the plants one goes through too ([`Self::raycast_whole`]): what a tool that digs or cuts takes.
    pub fn reach_whole(&mut self, eye: DVec3, dir: DVec3, max: f64, ignore: &[&str]) -> Option<WorldRayHit> {
        self.reach_for(eye, dir, max, ignore, true)
    }

    fn reach_for(&mut self, eye: DVec3, dir: DVec3, max: f64, ignore: &[&str], whole: bool) -> Option<WorldRayHit> {
        let hit = self.cast(eye, dir, max, ignore, whole);
        let limit = hit.as_ref().map_or(max, |h| h.distance_m);
        let Some(columns) = self.far_columns(eye, dir.normalize_or_zero(), limit, whole) else { return hit };
        for (cx, cz) in columns {
            self.terrain.ensure_column(cx, cz, self.tick);
        }
        self.integrate_scatter();
        self.refresh_statics();
        self.cast(eye, dir, max, ignore, whole)
    }

    /// The columns holding the first matter a ray meets within `limit` m where none is loaded.
    fn far_columns(&mut self, eye: DVec3, dir: DVec3, limit: f64, whole: bool) -> Option<Vec<(i32, i32)>> {
        /// What the ray is looked along at a time, and the ground's step (voxels).
        const SLICE: f64 = 1000.0;
        const STEP: f64 = 20.0;
        /// The smallest objects looked for (voxels): a tuft of grass is not.
        const LEAST: i32 = 64;
        let origin = self.terrain.origin;
        let from = ((eye - origin) * 100.0).to_array();
        let (d, end) = (dir.to_array(), limit * 100.0);
        let columns: rustc_hash::FxHashSet<(i32, i32)> = self.terrain.columns.keys().copied().collect();
        let (ids, gone) = (&self.scatter_ids, &self.released_scatter);
        let around = |x: i32, z: i32| (-1..=1).flat_map(move |a| (-1..=1).map(move |b| (x + a, z + b))).collect::<Vec<_>>();
        self.terrain.with_job(|job| {
            let slices: Vec<([f64; 3], [f64; 3], i32)> = (0..(end / SLICE).ceil() as i32)
                .map(|i| {
                    let (a, b) = (i as f64 * SLICE, ((i + 1) as f64 * SLICE).min(end));
                    let (p, q) = ([0, 1, 2].map(|k| from[k] + d[k] * a), [0, 1, 2].map(|k| from[k] + d[k] * b));
                    ([0, 1, 2].map(|k| p[k].min(q[k])), [0, 1, 2].map(|k| p[k].max(q[k]) + 1e-6), LEAST)
                })
                .collect();
            job.warm_regions_lod(&slices);
            for (i, &(lo, hi, least)) in slices.iter().enumerate() {
                let until = ((i + 1) as f64 * SLICE).min(end);
                let mut best: Option<(f64, Vec<(i32, i32)>)> = None;
                for s in job.instances_in_lod(lo, hi, least, false) {
                    if columns.contains(&(s.col_x, s.col_z)) || ids.contains_key(&s.id) || gone.contains(&s.id) {
                        continue;
                    }
                    let most = best.as_ref().map_or(end, |b| b.0);
                    if let Some(t) = job.instance_ray(&s, from, d, most, whole) {
                        best = Some((t, around(s.col_x, s.col_z)));
                    }
                }
                let mut t = i as f64 * SLICE;
                while t < best.as_ref().map_or(until, |b| b.0.min(until)) {
                    let p = eye + dir * (t * 0.01);
                    let c = job.chunk_of(p.x, p.z);
                    if !columns.contains(&c) && job.holds_at_world(p) {
                        best = Some((t, around(c.0, c.1)));
                        break;
                    }
                    t += STEP;
                }
                if let Some(b) = best {
                    return Some(b.1);
                }
            }
            None
        })?
    }

    /// A scattered object that left its column (it fell): never made again, no longer its column's.
    pub(crate) fn release_scattered(&mut self, oid: ObjectId) {
        let Some(o) = self.objects.get(oid) else { return };
        let Some(mark) = o.scatter else { return };
        self.released_scatter.insert(o.name.clone());
        if let Some(ids) = self.scatter_of.get_mut(&mark.column) {
            ids.retain(|&i| i != oid);
        }
    }

    /// Each column's scattered objects in the world, by id (those kept past their column's unload included).
    pub fn scattered_ids(&self) -> &FxHashMap<String, ObjectId> {
        &self.scatter_ids
    }
}
