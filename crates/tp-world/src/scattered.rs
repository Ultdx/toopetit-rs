//! The scattered objects of the terrain's columns as world objects (`TerrainField.integrate`, `makeScatter`, `unload`): each instance
//! of a loaded column a static object resting on the terrain, its variant's volume shared until it is written, made when its column
//! arrives and dropped when it leaves; one written or released keeps living (a cut tree does not grow again: the oracle stores its
//! bricks with the column, the port keeps the object), one released is never made again.

use glam::DVec3;
use rustc_hash::FxHashMap;
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;

use crate::object::{Mode, ScatterMark, VoxelObject};
use crate::queries::WorldRayHit;
use crate::supports::RestsOn;
use crate::world::VoxelWorld;

impl VoxelWorld {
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

    /// What a tool pointed along `dir` from `eye` reaches within `max` m, its columns loaded or not (`raycast` meets the loaded ones
    /// alone, a few metres around; `reachDistant`, `castSolid` in the oracle, by the render tree): the first scattered object or
    /// ground of the columns not loaded is found by its generator, its columns loaded with what stands on them, and the ray cast
    /// again. A tree 30 m away cut without it stayed whole: its column came with the cut, the tree after it.
    pub fn reach(&mut self, eye: DVec3, dir: DVec3, max: f64) -> Option<WorldRayHit> {
        self.reach_past(eye, dir, max, &[])
    }

    /// [`Self::reach`] past the objects and the actors of these names ([`Self::raycast_past`]).
    pub fn reach_past(&mut self, eye: DVec3, dir: DVec3, max: f64, ignore: &[&str]) -> Option<WorldRayHit> {
        let hit = self.raycast_past(eye, dir, max, ignore);
        let limit = hit.as_ref().map_or(max, |h| h.distance_m);
        let Some(columns) = self.far_columns(eye, dir.normalize_or_zero(), limit) else { return hit };
        for (cx, cz) in columns {
            self.terrain.ensure_column(cx, cz, self.tick);
        }
        self.integrate_scatter();
        self.refresh_statics();
        self.raycast_past(eye, dir, max, ignore)
    }

    /// The columns holding the first matter a ray meets within `limit` m where none is loaded.
    fn far_columns(&mut self, eye: DVec3, dir: DVec3, limit: f64) -> Option<Vec<(i32, i32)>> {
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
                    if let Some(t) = job.instance_ray(&s, from, d, most) {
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
