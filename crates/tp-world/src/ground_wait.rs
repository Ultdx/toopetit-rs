//! The moving bodies whose ground is not loaded. The relief its columns would be made from tells it, at some 5 us a cell where it is displaced: read for each
//! of their contacts, a handful of pieces took 60 to 270 ms of each step until their columns came. A body that could touch such ground is held where it is
//! instead, and goes on with the velocities it had once its columns are there; one over all they reach flies on, and reads nothing of them. Its columns are
//! made before the others (`TerrainStream::update_stream`), those it flies to asked for ahead. None is held longer than [`WAIT_MOST`]: past it, it goes on over
//! the relief read as before, until its columns come.
//!
//! An actor's limp parts, what a hand holds, a soft body and a vehicle are never held: they read the relief as before.

use glam::{DMat3, DVec3};
use rapier3d::prelude::RigidBodyHandle;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::ObjectId;

use crate::object::Mode;
use crate::terrain_stream::COL_SIZE_M;
use crate::world::VoxelWorld;

/// How near its box a body looks for its contacts (m), what it moves in the step apart.
const NEAR: f64 = 0.2;
/// How far the ground may stand over the highest of the five places a column's top is read at (m).
const BETWEEN: f64 = 0.3;
/// The columns this near a moving body's box are asked for (m): before it could wait for one of them.
const ASKED: f64 = NEAR + 0.2;
/// The columns a body flies to are asked for this long ahead (s), at so many places of its way, when it is faster than this (m/s).
const AHEAD: f64 = 1.0;
const AHEAD_PLACES: usize = 8;
const AHEAD_SPEED: f64 = 2.0;
/// The columns not loaded asked for ahead at once, all bodies together: a blast throws hundreds of pieces.
const AHEAD_MOST: usize = 96;
/// The steps a body is held at most (3 s): whatever its columns take, or if they never come, it does not hang in the air for good.
const WAIT_MOST: u64 = 180;
/// A column is asked for when a body is lower than this over its top (m).
pub(crate) const OVER_TOP: f64 = 6.0;

/// The highest a column's relief reaches (m; none has any: `NEG_INFINITY`), and whether it has some at each of the places it was read at.
pub(crate) type ColumnTop = (f64, bool);

/// A body that could touch ground that is not loaded: held until it is, [`WAIT_MOST`] steps at most.
pub(crate) struct Waiting {
    object: ObjectId,
    body: RigidBodyHandle,
    pub(crate) columns: Vec<(i32, i32)>,
    /// The step it began to wait at.
    since: u64,
    /// Held still, or let go for having waited too long.
    pub(crate) held: bool,
}

impl VoxelWorld {
    /// How high column `key` is as generated, read at its corners and its middle ([`ColumnTop`]).
    pub(crate) fn column_top(&self, key: (i32, i32)) -> ColumnTop {
        let a = self.terrain.origin + DVec3::new(f64::from(key.0), 0.0, f64::from(key.1)) * COL_SIZE_M;
        let mut top = (f64::NEG_INFINITY, true);
        for (x, z) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
            match self.terrain.pristine_top_most(a.x + x * COL_SIZE_M, a.z + z * COL_SIZE_M) {
                Some(h) => top.0 = top.0.max(h),
                None => top.1 = false,
            }
        }
        top
    }

    /// Before the physics' step: the bodies that could touch ground that is not loaded held, those whose ground came let go. The bodies over such ground and
    /// out of its reach: it is read as air for them.
    pub(crate) fn wait_for_ground(&mut self, dt: f64, chassis: &FxHashSet<RigidBodyHandle>) -> FxHashSet<RigidBodyHandle> {
        let mut over = FxHashSet::default();
        let mut waits: Vec<Waiting> = Vec::new();
        let was = std::mem::take(&mut self.ground_waits);
        let began: FxHashMap<RigidBodyHandle, u64> = was.iter().map(|w| (w.body, w.since)).collect();
        let since = |h: RigidBodyHandle| began.get(&h).copied().unwrap_or(self.tick);
        let mut tops = std::mem::take(&mut self.pin_tops);
        let hands: FxHashSet<RigidBodyHandle> = self.physics.grabs.values().map(|g| g.body).collect();
        let never = |w: &Self, id: ObjectId, h: RigidBodyHandle| {
            chassis.contains(&h) || hands.contains(&h) || w.model_actors.part_of.contains_key(&id) || w.objects.get(id).is_none_or(|o| o.mode != Mode::Rigid)
                || w.actors.list.iter().flat_map(|a| &a.parts).any(|p| p.object_id == id && !p.severed)
        };
        for (id, o) in &self.objects {
            let Some(h) = o.body.filter(|_| !matches!(o.mode, Mode::Static | Mode::Kinematic)) else { continue };
            let Some((p, q, v, w, asleep)) = self.physics.body_pose(h) else { continue };
            let held = self.physics.held_motion(h);
            // (let go for having waited too long: not held again before it has been over ground that is there. Asleep, or over what it could touch, and moved again, it hung in the
            // air for as long once more)
            let gave_up = began.get(&h).filter(|&&s| self.tick - s >= WAIT_MOST).and_then(|_| was.iter().find(|x| x.body == h));
            if asleep && held.is_none() {
                if let Some(x) = gave_up {
                    let columns: Vec<_> = x.columns.iter().copied().filter(|k| !self.terrain.columns.contains_key(k)).collect();
                    if !columns.is_empty() {
                        waits.push(Waiting { object: id, body: h, columns, since: x.since, held: false });
                    }
                }
                continue;
            }
            let (v, w) = held.unwrap_or((v, w));
            let half = 0.005 * o.volume.dims.as_dvec3();
            let (mid, m) = (p + q * half, DMat3::from_quat(q));
            let reach = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z + w.length() * half.length() * dt + NEAR;
            let (a, b) = (mid.min(mid + v * dt) - reach, mid.max(mid + v * dt) + reach);
            let columns = self.static_matter.missing_columns(a, b);
            if columns.is_empty() {
                continue;
            }
            let top = columns.iter().map(|&k| tops.entry(k).or_insert_with(|| self.column_top(k)).0.max(self.terrain.stored_top(k))).fold(f64::NEG_INFINITY, f64::max);
            if a.y > top + BETWEEN + self.terrain.snow_depth() as f64 * tp_voxel::VOXEL {
                over.insert(h);
                if let Some(x) = gave_up {
                    waits.push(Waiting { object: id, body: h, columns, since: x.since, held: false });
                }
            } else if !never(self, id, h) {
                waits.push(Waiting { object: id, body: h, columns, since: since(h), held: false });
            }
        }
        self.pin_tops = tops;

        // (what joints hold together waits together, as long as the first of it, or not at all)
        if !waits.is_empty() && self.physics.impulse_joints.iter().next().is_some() {
            let mut all: FxHashMap<RigidBodyHandle, usize> = waits.iter().enumerate().map(|(i, w)| (w.body, i)).collect();
            let mut free: FxHashSet<RigidBodyHandle> = FxHashSet::default();
            for i in 0..waits.len() {
                let with: Vec<(RigidBodyHandle, Option<ObjectId>)> = self.physics.jointed(waits[i].body).into_iter().map(|h| (h, self.physics.object_of(h))).collect();
                if with.iter().any(|&(h, id)| id.is_none_or(|id| never(self, id, h))) {
                    free.extend(with.iter().map(|b| b.0));
                    continue;
                }
                let first = with.iter().map(|b| began.get(&b.0).copied().unwrap_or(self.tick)).min().unwrap_or(self.tick);
                for (h, id) in with {
                    match (all.get(&h), id) {
                        (Some(&k), _) => waits[k].since = first,
                        (None, Some(object)) => {
                            all.insert(h, waits.len());
                            waits.push(Waiting { object, body: h, columns: waits[i].columns.clone(), since: first, held: false });
                        }
                        (None, None) => {}
                    }
                }
            }
            waits.retain(|w| !free.contains(&w.body));
            for w in &waits {
                over.remove(&w.body);
            }
        }

        let mut held: FxHashSet<RigidBodyHandle> = FxHashSet::default();
        for w in waits.iter_mut().filter(|w| self.tick - w.since < WAIT_MOST) {
            w.held = true;
            held.insert(w.body);
            self.physics.hold_still(w.body);
        }
        for w in was.iter().filter(|w| w.held && !held.contains(&w.body)) {
            self.physics.let_go(w.body);
            // (as old as when it was held: a piece that waited where it was made still goes through what it is of)
            if let Some(m) = self.physics.filter_meta.get_mut(&w.object) {
                m.born_tick += self.tick - w.since;
            }
        }
        self.ground_waits = waits;
        over
    }

    /// The columns beside the moving bodies, and those the bodies in the air will be over within [`AHEAD`] as they fall: asked for before they are needed.
    pub(crate) fn columns_ahead(&mut self) -> FxHashSet<(i32, i32)> {
        let mut ahead = FxHashSet::default();
        let mut missing = 0;
        let mut tops = std::mem::take(&mut self.pin_tops);
        for (id, o) in &self.objects {
            let Some((_, _, v, _, false)) = o.body.filter(|_| o.mode == Mode::Rigid).and_then(|h| self.physics.body_pose(h)) else { continue };
            if o.vehicle_id.is_some() || self.model_actors.part_of.contains_key(&id) {
                continue;
            }
            let (lo, hi) = o.world_aabb();
            let places = if v.length_squared() < AHEAD_SPEED * AHEAD_SPEED { 0 } else { AHEAD_PLACES };
            for k in 0..=places {
                let t = AHEAD * k as f64 / AHEAD_PLACES as f64;
                let go = v * t - DVec3::Y * (0.5 * 9.81 * t * t);
                let columns = self.terrain.columns_under(lo + go, hi + go, ASKED);
                let top = columns.iter().map(|&c| tops.entry(c).or_insert_with(|| self.column_top(c)).0).fold(f64::NEG_INFINITY, f64::max);
                if lo.y + go.y > top + OVER_TOP {
                    continue;
                }
                for c in columns {
                    if missing < AHEAD_MOST && ahead.insert(c) {
                        missing += usize::from(!self.terrain.columns.contains_key(&c));
                    }
                }
                // (it has met the ground by then)
                if hi.y + go.y < top {
                    break;
                }
            }
        }
        self.pin_tops = tops;
        ahead
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use glam::{DQuat, IVec3};
    use tp_scene::{FsAssetSource, load_scene};
    use tp_voxel::SparseVolume;

    /// Its columns never made, a body is held for [`WAIT_MOST`] steps, no more, then goes on over the relief and lies on it.
    #[test]
    fn a_body_whose_ground_never_comes_goes_on() {
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !dir.is_dir() {
            eprintln!("scenes not found: skipped");
            return;
        }
        let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-cliffs", &FsAssetSource::new(dir)).unwrap());
        w.focus = DVec3::ZERO;
        w.terrain.preload_around(w.focus, 0, 4096);
        w.refresh_statics();
        // (the threads asked for all they take at once, and for good: nothing more is asked of them)
        w.terrain.start_pool(1);
        let pool = w.terrain.pool.as_mut().unwrap();
        while pool.room() > 0 {
            pool.waiting.insert((1_000_000 + pool.waiting.len() as i32, 0));
        }
        let mut v = SparseVolume::new(IVec3::splat(20));
        for k in 0..8000 {
            v.set(k % 20, k / 20 % 20, k / 400, 1);
        }
        let top = w.relief_top(DVec3::new(39.0, 0.0, -21.0), DVec3::new(41.0, 0.0, -19.0), DVec3::ZERO);
        let id = w.add_object("left there", Mode::Rigid, v, DVec3::new(40.0, top + 0.05, -20.0), DQuat::IDENTITY);
        let h = w.objects[id].body.unwrap();
        let mut held = 0;
        for _ in 0..WAIT_MOST + 600 {
            w.step(1.0 / 60.0);
            held += u64::from(w.physics.held_motion(h).is_some());
        }
        let (lo, hi) = w.objects[id].world_aabb();
        assert!(!w.static_matter.missing_columns(lo, hi).is_empty(), "its ground never came");
        assert_eq!(held, WAIT_MOST);
        // (the relief is read under it: it has come down, and not through it)
        let at = (lo + hi) * 0.5;
        let ground = w.terrain.pristine_top_at(at.x, at.z).unwrap();
        println!("at {:.2?} after {held} steps held, the relief's top {ground:.2} m", at);
        assert!(at.y < top && lo.y > ground - 3.0, "at {at:.2?}, the relief's top {ground:.2}");
    }
}
