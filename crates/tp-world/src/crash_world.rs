//! A crash's dent in the world (`VoxelWorld.dent` and the dents of `stepBlasts`, `voxel-world.ts`): `dentSize` of the blow's energy and
//! the body's mass; nothing under 1 cm nor for a fluid or flying body; a vehicle's crush by its plastic network (`CrushJob`), any other
//! body's by `DentJob`; queued, one job a step, `DENT_CELLS` cells of work a step (a count, never the clock: Yohan's answer to the
//! plan's question 1), its writes made between calls and its network refreshed by them. What a vehicle hit and where is read from the
//! contacts of its chassis after the rigid step (`blow`, `adapters/rapier/vehicles.ts`).

use std::collections::VecDeque;

use glam::DVec3;
use tp_physics::{
    CrashEvent, CrushJob, DentJob, ObjectFrame, ObjectId, Obstacle, PlasticNet, crash_restitution, dent_size, rotate_js,
};
use tp_voxel::BrickKey;

use crate::object::{Mode, VoxelObject};
use crate::world::VoxelWorld;

/// The cells of work a dent or a crush does a step (`DENT_CELLS`, the oracle's 32 000 × its share: a share of 1).
pub const DENT_CELLS: usize = 32_000;

/// A dent or a crush under way on a body.
pub enum CrashJob {
    Dent(DentJob),
    Crush(Box<CrushJob>),
}

/// A body's dent queued (`dents`).
pub struct QueuedDent {
    pub body: ObjectId,
    pub job: CrashJob,
    /// What it hit: a crush takes its shape (read at its first step).
    pub obstacle: Option<ObjectId>,
}

/// What a chassis hit (`Crash`): the contacts' point weighted by their impulses, their normal into the chassis, the blow's speed.
#[derive(Debug, Clone, Copy)]
pub struct Blow {
    pub point: DVec3,
    pub normal: DVec3,
    pub speed: f64,
    pub other: ObjectId,
}

fn frame_of(o: &VoxelObject) -> ObjectFrame {
    ObjectFrame { position: o.position, rotation: [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w] }
}

/// The dents queued and each vehicle's plastic network.
#[derive(Default)]
pub struct Dents {
    pub queue: VecDeque<QueuedDent>,
    pub nets: rustc_hash::FxHashMap<ObjectId, PlasticNet>,
    /// Cells changed by dents and crushes, cells a crush lost, crushes queued (the oracle's `dentCells`, `crushLost`, `crushes`).
    pub cells: u64,
    pub lost: u64,
    pub crushes: u64,
}

impl VoxelWorld {
    /// A blow into body `oid` (`dent`): `point` and `push` (the blow's way into the body) in the world, `energy` J. Its size by
    /// `dentSize`; a vehicle's crush by its plastic network, `foot` the obstacle's bounds (world; `None`: the ground, everything
    /// across) and `obstacle` what it hit, any other body's dent. False when nothing is dented.
    pub fn dent(
        &mut self,
        oid: ObjectId,
        point: DVec3,
        push: DVec3,
        energy: f64,
        foot: Option<[[f64; 3]; 2]>,
        obstacle: Option<ObjectId>,
    ) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        if matches!(o.mode, Mode::Fluid | Mode::Debris) || o.volume.solid_count == 0 {
            return false;
        }
        let size = dent_size(energy, o.mass.max(1.0));
        if size.depth < 0.01 {
            return false;
        }
        let frame = frame_of(o);
        let q = frame.rotation;
        let (local, way) = (frame.to_local(point), rotate_js(push, [-q[0], -q[1], -q[2], q[3]]));
        let job = if o.vehicle_id.is_some() {
            if !self.dents.nets.contains_key(&oid) {
                let v = &o.volume;
                let net = PlasticNet::new(v, [v.dims.x, v.dims.y, v.dims.z]);
                self.dents.nets.insert(oid, net);
            }
            self.dents.crushes += 1;
            CrashJob::Crush(Box::new(CrushJob::new(local, way, energy, foot, size)))
        } else {
            let d = o.volume.dims;
            CrashJob::Dent(DentJob::new([d.x, d.y, d.z], local, way, size))
        };
        self.dents.queue.push_back(QueuedDent { body: oid, job, obstacle });
        true
    }

    /// The contacts of a crashed chassis with something not the terrain, summed by the object they touch (`blow`): the one with the
    /// fastest blow, when it is a crash. Its speed is the impulse over the mass, at most the velocity's change measured and the speed it
    /// came in at (a blow shared over a few steps: no less than a quarter of the change explained, else the change itself).
    pub(crate) fn blow(&self, ev: &CrashEvent) -> Option<Blow> {
        let v = self.vehicles.iter().find(|v| v.id == ev.vehicle_id)?;
        let p = &self.physics;
        let rb = p.bodies.get(v.body)?;
        let mass = f64::from(rb.mass()).max(1e-9);
        // (per object touched, in the order met: the impulses' vector, their points weighted, their sum)
        let mut sums: Vec<(ObjectId, DVec3, DVec3, f64)> = Vec::new();
        for &me in rb.colliders() {
            for pair in p.narrow_phase.contact_pairs_with(me) {
                let first = pair.collider1 == me;
                let other = if first { pair.collider2 } else { pair.collider1 };
                // (a static object's proxy, or a body's own collider; the terrain's proxies name no object)
                let Some(&owner) = p.contacts.proxy_targets.get(&other).or_else(|| p.collider_objects.get(&other)) else { continue };
                if owner == ev.vehicle_id {
                    continue;
                }
                let Some(pose) = p.colliders.get(pair.collider1).map(|c| *c.position()) else { continue };
                for m in pair.manifolds() {
                    let Some(sc) = m.data.solver_contacts.first() else { continue };
                    let impulse: f64 = m.points.iter().map(|c| f64::from(c.data.impulse)).sum();
                    let Some(tp) = m.points.get((sc.contact_id[0] & 0x7fff_ffff) as usize) else { continue };
                    if impulse <= 0.0 {
                        continue;
                    }
                    let n = DVec3::new(f64::from(m.data.normal.x), f64::from(m.data.normal.y), f64::from(m.data.normal.z));
                    // (the manifold's normal goes from its first collider to its second: turned into the chassis)
                    let into = if first { -n } else { n };
                    let at = p.origin.rapier_to_world(pose.rotation * tp.local_p1 + pose.translation);
                    let e = match sums.iter().position(|e| e.0 == owner) {
                        Some(i) => &mut sums[i],
                        None => {
                            sums.push((owner, DVec3::ZERO, DVec3::ZERO, 0.0));
                            let last = sums.len() - 1;
                            &mut sums[last]
                        }
                    };
                    e.1 += into * impulse;
                    e.2 += at * impulse;
                    e.3 += impulse;
                }
            }
        }
        let mut best: Option<Blow> = None;
        for (owner, vector, points, total) in sums {
            let l = vector.length();
            let normal = if l > 1e-9 { vector / l } else { DVec3::Y };
            let u = self.objects.get(owner).map_or(DVec3::ZERO, |o| o.velocity);
            let approach = v.before.map_or(f64::INFINITY, |b| -(b - u).dot(normal));
            let hit = l / mass;
            let speed = (if hit < 0.25 * ev.speed { f64::INFINITY } else { hit })
                .min(ev.speed)
                .min(if approach > 0.0 { approach } else { f64::INFINITY });
            if best.is_none_or(|b| speed > b.speed) {
                best = Some(Blow { point: points / total, normal, speed, other: owner });
            }
        }
        best.filter(|b| b.speed >= tp_physics::CRASH_SPEED)
    }

    /// A vehicle's crash into an object (`crashes`), or into the ground when `blow` finds no
    /// object contact: dented at the impact point, and a ground impact also carves a modest crater
    /// in the terrain (`CRASH_ENERGY`).
    pub(crate) fn crash_into(&mut self, ev: &CrashEvent) {
        let Some(b) = self.blow(ev) else {
            if !ev.ground {
                return;
            }
            // Severe ground impact from `Vehicle::hull_before`: dent the chassis against the ground
            // normal, and for extreme impacts (>= 16 m/s, e.g. a plane crash) also dig a shallow
            // impact crater in the terrain columns only.
            let e = crash_restitution(ev.speed);
            let energy = 0.5 * ev.mass * ev.speed * ev.speed;
            self.dent(ev.vehicle_id, ev.point, ev.normal, energy * (1.0 - e * e), None, None);
            if ev.speed < 16.0 {
                return;
            }
            let r = (0.30 + tp_math::js_cbrt(energy * tp_physics::CRASH_ENERGY / 180_000.0) * 0.35).clamp(0.30, 1.0);
            let shape = crate::ModifyShape::Sphere { center: ev.point.to_array(), radius_m: r };
            self.note_water_edit(ev.point, r + 0.1);
            // Carve terrain columns directly via `targets: Some(&[])`? No, `apply_modify_volume` skips terrain when `targets.is_some()`.
            // Instead carve terrain columns directly so vehicles and nearby objects are untouched.
            let (wlo, whi) = crate::transactions::shape_world_aabb(&shape);
            let fit = crate::terrain_stream::FitShape::Sphere { centre: ev.point, radius: r };
            for g in self.terrain.fit(fit, false, self.tick) {
                self.transactions.shift_column(g.key.0, g.key.1, g.layers_below, g.revision_before, g.revision_after);
            }
            let (cx0, cz0) = self.terrain.col_coords(wlo.x, wlo.z);
            let (cx1, cz1) = self.terrain.col_coords(whi.x, whi.z);
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    let col = self.terrain.ensure_column(cx, cz, self.tick);
                    let origin = col.world_origin();
                    let v = col.volume_mut();
                    let d = v.dims;
                    let lo_c = (((wlo - origin) * 100.0).floor().as_ivec3()).clamp(glam::IVec3::ZERO, d);
                    let hi_c = (((whi - origin) * 100.0).ceil().as_ivec3()).clamp(glam::IVec3::ZERO, d);
                    let r2 = r * r;
                    let mut changed = 0u64;
                    for z in lo_c.z..hi_c.z {
                        let dz = origin.z + (z as f64 + 0.5) * 0.01 - ev.point.z;
                        for y in lo_c.y..hi_c.y {
                            let dy = origin.y + (y as f64 + 0.5) * 0.01 - ev.point.y;
                            for x in lo_c.x..hi_c.x {
                                let dx = origin.x + (x as f64 + 0.5) * 0.01 - ev.point.x;
                                if dx * dx + dy * dy + dz * dz <= r2 && v.get(x, y, z) != 0 {
                                    v.set(x, y, z, 0);
                                    changed += 1;
                                }
                            }
                        }
                    }
                    if changed > 0 {
                        self.terrain.mark_written((cx, cz));
                    }
                }
            }
            return;
        };
        let Some(before) = self.vehicles.iter().find(|v| v.id == ev.vehicle_id).and_then(|v| v.before) else { return };
        let Some(other) = self.objects.get(b.other) else { return };
        let moving = before - other.velocity;
        let speed = moving.length();
        let push = if speed > 1.0 {
            moving * (-1.0 / speed)
        } else if b.normal.dot(moving) > 0.0 {
            -b.normal
        } else {
            b.normal
        };
        let (lo, hi) = other.world_aabb();
        let foot = [lo.to_array(), hi.to_array()];
        let dented_back = other.vehicle_id.is_none();
        let matter = self.main_matter_of(b.other);
        let mat = self.palette.material(matter);
        // (rubber and foam give: the vehicle takes a quarter of the blow, and their own rebound)
        let soft = mat.is_some_and(|m| m.shape_compliance.is_some());
        let e = if soft { 0.7 * mat.and_then(|m| m.restitution).unwrap_or(0.0) } else { crash_restitution(b.speed) };
        let ductile = mat.is_some_and(|m| !m.brittle.unwrap_or(false) && m.plasticity.unwrap_or(0.0) >= 0.1 && m.density >= 2000.0);
        let energy = 0.5 * ev.mass * b.speed * b.speed;
        self.dent(ev.vehicle_id, b.point, push, (if soft { 0.25 } else { 1.0 }) * energy * (1.0 - e * e), Some(foot), Some(b.other));
        if ductile && !soft && dented_back {
            self.dent(b.other, b.point, -push, energy, None, None);
        }
    }

    /// The first dent queued stepped (`stepBlasts`' dents): `DENT_CELLS` of work, its writes made in its body, its body's network
    /// refreshed by them; taken off the queue once done or once its body is gone.
    pub(crate) fn step_dents(&mut self) {
        let Some(oid) = self.dents.queue.front().map(|d| d.body) else { return };
        let Some(o) = self.objects.get(oid) else {
            self.dents.queue.pop_front();
            return;
        };
        let crush = matches!(self.dents.queue.front().map(|d| &d.job), Some(CrashJob::Crush(_)));
        if crush && !self.dents.nets.contains_key(&oid) {
            self.dents.queue.pop_front();
            return;
        }
        let frame = frame_of(o);
        let Some(front) = self.dents.queue.front_mut() else { return };
        let hit = front.obstacle.and_then(|id| self.objects.get(id)).map(|x| Obstacle { volume: &x.volume, frame: frame_of(x) });
        let (writes, done, changed, lost) = match &mut front.job {
            CrashJob::Dent(j) => {
                let was = j.changed;
                let w = j.step(&o.volume, DENT_CELLS);
                (w, j.done(), j.changed - was, 0)
            }
            CrashJob::Crush(j) => {
                let net = &self.dents.nets[&oid];
                let (was, lost) = (j.changed, j.lost);
                let w = j.step(&o.volume, &frame, net, hit.as_ref(), DENT_CELLS);
                (w, j.done(), j.changed - was, j.lost - lost)
            }
        };
        self.dents.cells += changed as u64;
        self.dents.lost += lost as u64;
        if done {
            self.dents.queue.pop_front();
        }
        if writes.is_empty() {
            if done {
                self.rebuild_body(oid);
            }
            return;
        }
        let keys: Vec<BrickKey> = writes.iter().map(|w| w.0).collect();
        let Some(o) = self.objects.get_mut(oid) else { return };
        let v = o.volume_mut();
        for (k, cells) in writes {
            v.replace_brick_cells(k, cells, None);
        }
        if let Some(net) = self.dents.nets.get_mut(&oid) {
            net.refresh(&o.volume, keys);
        }
        if o.mode == Mode::Static {
            self.static_objects_dirty = true;
        }
        // (its boxes and its mass as it is now, once)
        if done {
            self.rebuild_body(oid);
        }
    }
}
