//! The limp actors in Rapier (`physics-world.ts`: `rebuildAssemblies` for an actor's parts, `syncJoints`, `makeJoint`, `toneJoint`,
//! `driveTargets`, `guardHalfTurns`): a limp part a dynamic body (its damping `RAGDOLL_DAMPING` or its actor's, its velocity at its centre
//! of mass), the actors' ball joints built between their objects' bodies once both have one (kept while both are the same), their stops
//! and tone Rapier's own, their targets (`follow`, a tone's rotation) and the upright pulls driven by the engine (`joint_drive.rs`).
//!
//! The oracle's Rapier 0.17 takes the bodies' frames for a ball joint's: a joint whose zero is where its parts were when made built the
//! child's body in its parent's frame (`jointFrame`). Rapier 0.36 takes a frame per body: each body keeps its object's frame, the joint's
//! frames say its zero (the model's rest pose, `aligned`; or where both parts were when made).

use glam::{DQuat, DVec3, IVec3};
use rapier3d::prelude::{GenericJointBuilder, ImpulseJointHandle, JointAxesMask, JointAxis, MotorModel, Pose, RigidBodyHandle, Rotation, Vector};
use rustc_hash::FxHashMap;
use tp_physics::{BodyKind, DrivenJoint, HalfTurnJoint, HoldGroup, HoldOptions, JointEdge, ObjectId, UprightPull};
use tp_voxel::chunk_shapes;

use crate::commands::{CommandOutcome, VelocityBody};
use crate::model_actors::RAGDOLL_DAMPING;
use crate::object::Mode;
use crate::world::VoxelWorld;

/// An actor's joint built in Rapier: its handle, the bodies it joins, the tone revision configured.
#[derive(Debug, Clone, Copy)]
pub struct BuiltActorJoint {
    pub handle: ImpulseJointHandle,
    pub h1: RigidBodyHandle,
    pub h2: RigidBodyHandle,
    pub tone: Option<u64>,
}

const DEG: f64 = std::f64::consts::PI / 180.0;

fn pose(p: DVec3, q: DQuat) -> Pose {
    let q = q.normalize();
    Pose::from_parts(Vector::new(p.x as f32, p.y as f32, p.z as f32), Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32))
}
fn quat(q: [f64; 4]) -> DQuat {
    DQuat::from_xyzw(q[0], q[1], q[2], q[3])
}

/// The most bodies one `velocity/v1` sets.
pub const VELOCITY_BODIES: usize = 64;

impl VoxelWorld {
    /// `velocity/v1` (`setVelocity` for each body): each body's velocities set as they are before the next step (one left out kept), its
    /// body woken; static, kinematic and mounted objects skipped; with `contacts`, the bodies held off the static matter together at the
    /// next step. How many bodies it set (an object whose body is not made yet counted, as the oracle's, its velocity not set: the oracle
    /// makes it at once).
    pub(crate) fn set_velocities(&mut self, list: &[VelocityBody], contacts: Option<HoldOptions>) -> CommandOutcome {
        if list.len() > VELOCITY_BODIES {
            return CommandOutcome::Refused(format!("Velocities: a list of {VELOCITY_BODIES} bodies at most expected"));
        }
        let finite = |v: Option<DVec3>| v.is_none_or(|v| v.is_finite());
        if list.iter().any(|b| !finite(b.linear) || !finite(b.angular)) {
            return CommandOutcome::Refused("Velocities: an object and finite velocities expected".into());
        }
        if let Some(o) = contacts {
            if [o.keep, o.floor_keep, o.out, o.turn, o.step].iter().any(|x| !(x.is_finite() && *x >= 0.0)) {
                return CommandOutcome::Refused("Velocities: contacts true, false or { keep, floorKeep, out, turn, step } positive expected".into());
            }
        }
        let mut n = 0;
        let mut held = Vec::new();
        for b in list {
            let Some(o) = self.objects.get(b.object) else { continue };
            let mounted = self.vehicles.iter().any(|v| v.parts.iter().any(|p| p.object == b.object));
            if matches!(o.mode, Mode::Static | Mode::Kinematic) || mounted {
                continue;
            }
            if let Some(h) = o.body {
                self.physics.let_go(h);
            }
            if let Some(rb) = o.body.and_then(|h| self.physics.bodies.get_mut(h)) {
                if let Some(v) = b.linear {
                    rb.set_linvel(Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                }
                if let Some(w) = b.angular {
                    rb.set_angvel(Vector::new(w.x as f32, w.y as f32, w.z as f32), true);
                }
            }
            if contacts.is_some() {
                held.push(b.object);
            }
            n += 1;
        }
        if let (Some(o), false) = (contacts, held.is_empty()) {
            self.model_actors.velocity_holds.push((held, o));
        }
        CommandOutcome::Count(n)
    }

    /// The groups `velocity/v1` held, for the physics' step (`holdVelocities`): each group's bodies, a body carried through one of the
    /// actors' joints by another of the group (the joint's pivot and hinge in that body's frame), each one's lowest point.
    pub(crate) fn build_holds(&mut self) {
        for (objects, options) in std::mem::take(&mut self.model_actors.velocity_holds) {
            let mut g = HoldGroup { bodies: Vec::new(), up: Vec::new(), lowest: Vec::new(), options };
            let mut index: FxHashMap<ObjectId, usize> = FxHashMap::default();
            for o in objects {
                let Some((h, x)) = self.objects.get(o).and_then(|x| Some((x.body?, x))) else { continue };
                index.entry(o).or_insert(g.bodies.len());
                g.bodies.push(h);
                g.up.push(None);
                g.lowest.push(x.world_aabb().0.y);
            }
            for j in &self.model_actors.joints {
                let (Some(&a), Some(&b)) = (index.get(&j.a), index.get(&j.b)) else { continue };
                if j.built.is_some() {
                    g.up[b] = Some((a, DVec3::from_array(j.pivot), j.hinge.map(DVec3::from_array)));
                }
            }
            if !g.bodies.is_empty() {
                self.physics.holds.push(g);
            }
        }
    }

    /// The limp parts' bodies, the actors' joints in Rapier and their drives, before the physics' step.
    pub(crate) fn sync_actor_physics(&mut self, dt: f64) {
        for b in std::mem::take(&mut self.model_actors.dropped) {
            if self.physics.impulse_joints.get(b.handle).is_some() {
                self.physics.impulse_joints.remove(b.handle, true);
            }
            self.physics.half_turn_joints.retain(|h| h.handle != b.handle);
        }
        if self.model_actors.list.iter().all(|a| !a.limp.iter().any(|&l| l)) && self.model_actors.joints.is_empty() {
            return;
        }
        self.make_limp_bodies();
        self.build_actor_joints();
        self.drive_actor_joints(dt);
    }

    /// Each limp part without a body given one (`rebuildAssemblies`): dynamic, its damping, its velocity at its centre of mass; one
    /// whose volume changed since (cut, carved) made again with it (its joints built again on its new body). None for a part that fell
    /// under the world (`kill_y`: its body taken away for good).
    fn make_limp_bodies(&mut self) {
        let palette = std::sync::Arc::clone(&self.palette);
        let mass_fn = |m: u8| palette.material(m).map_or(0.0, |mat| mat.density) * 1e-6;
        let mut todo = Vec::new();
        let mut stale = Vec::new();
        for a in &self.model_actors.list {
            let damping = [a.limp_spec.linear_damping.unwrap_or(RAGDOLL_DAMPING[0]), a.limp_spec.angular_damping.unwrap_or(RAGDOLL_DAMPING[1])];
            for (k, &o) in a.parts.iter().enumerate() {
                let Some(x) = self.objects.get(o) else { continue };
                if !a.limp[k] || x.mode != Mode::Rigid || x.volume.solid_count == 0 || x.world_aabb().1.y < self.kill_y {
                    continue;
                }
                if let Some(h) = x.body {
                    if self.model_actors.body_revision.get(&o).is_some_and(|&r| r != x.revision) {
                        stale.push((o, h));
                        todo.push((o, damping));
                    }
                    continue;
                }
                todo.push((o, damping));
            }
        }
        for (o, h) in stale {
            self.physics.remove_body(h);
            self.objects[o].body = None;
        }
        for (oid, damping) in todo {
            let o = &self.objects[oid];
            let dims = o.volume.dims;
            let shapes = chunk_shapes(o.volume.as_ref(), IVec3::ZERO, dims, 8, &mass_fn, 1).shapes;
            if shapes.is_empty() {
                continue;
            }
            let (pos, rot, v, w, rev) = (o.position, o.rotation, o.velocity, o.angular_velocity, o.revision);
            let h = self.physics.insert_body(BodyKind::Dynamic, pos, rot, v, w, damping[0] as f32, damping[1] as f32);
            self.physics.attach_voxel_shapes(h, oid, &shapes, DVec3::ZERO, DQuat::IDENTITY, false, true);
            self.physics.contacts.ensure_points(h, rev, &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [dims.x, dims.y, dims.z], false)], true, false, true);
            // (its velocity given at its origin: Rapier's at its centre of mass)
            if let Some(rb) = self.physics.bodies.get_mut(h) {
                let com = self.physics.origin.rapier_to_world(rb.center_of_mass());
                let lv = v + w.cross(com - pos);
                rb.set_linvel(Vector::new(lv.x as f32, lv.y as f32, lv.z as f32), true);
            }
            self.objects[oid].body = Some(h);
            self.model_actors.body_revision.insert(oid, rev);
        }
    }

    /// The actors' joints built between their objects' bodies (`syncJoints`, `makeJoint`): kept while both bodies are the same; a ball
    /// joint's stops and tone Rapier's own (`toneJoint`: its motors off while the engine drives a target).
    fn build_actor_joints(&mut self) {
        for i in 0..self.model_actors.joints.len() {
            let j = &self.model_actors.joints[i];
            let (h1, h2) = match (self.objects.get(j.a).and_then(|o| o.body), self.objects.get(j.b).and_then(|o| o.body)) {
                (Some(a), Some(b)) if a != b && self.physics.bodies.get(a).is_some() && self.physics.bodies.get(b).is_some() => (a, b),
                _ => {
                    if let Some(b) = self.model_actors.joints[i].built.take() {
                        self.model_actors.dropped.push(b);
                    }
                    continue;
                }
            };
            if let Some(b) = j.built {
                if b.h1 == h1 && b.h2 == h2 && self.physics.impulse_joints.get(b.handle).is_some() {
                    continue;
                }
                self.physics.impulse_joints.remove(b.handle, true);
                self.physics.half_turn_joints.retain(|x| x.handle != b.handle);
            }
            let (pa, pb) = (&self.objects[j.a], &self.objects[j.b]);
            let (r1, t1) = (pa.rotation, pa.position);
            let (r2, t2) = (pb.rotation, pb.position);
            let world = t1 + r1 * DVec3::from_array(j.pivot);
            let anchor1 = DVec3::from_array(j.pivot);
            let anchor2 = r2.conjugate() * (world - t2);
            // (its zero: the model's rest pose, the parts' frames aligned; or where both were when it was made)
            let (f1, f2) = if j.aligned { (DQuat::IDENTITY, DQuat::IDENTITY) } else { (DQuat::IDENTITY, quat(j.rest_b.1).conjugate() * quat(j.rest_a.1)) };
            let mut data = if let Some(h) = j.hinge {
                let turn = DQuat::from_rotation_arc(DVec3::X, DVec3::from_array(h).normalize_or(DVec3::X));
                let mut d = GenericJointBuilder::new(JointAxesMask::LOCKED_REVOLUTE_AXES).local_frame1(pose(anchor1, f1 * turn)).local_frame2(pose(anchor2, f2 * turn)).contacts_enabled(false).build();
                if let Some(s) = j.stops.as_ref().filter(|s| s.len() >= 2) {
                    d.set_limits(JointAxis::AngX, [(s[0] * DEG) as f32, (s[1] * DEG) as f32]);
                }
                d
            } else {
                let mut d = GenericJointBuilder::new(JointAxesMask::LOCKED_SPHERICAL_AXES).local_frame1(pose(anchor1, f1)).local_frame2(pose(anchor2, f2)).contacts_enabled(false).build();
                if let Some(s) = j.stops.as_ref().filter(|s| s.len() == 6) {
                    for (k, ax) in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ].into_iter().enumerate() {
                        d.set_limits(ax, [(s[2 * k] * DEG) as f32, (s[2 * k + 1] * DEG) as f32]);
                    }
                }
                d
            };
            let _ = &mut data;
            let handle = self.physics.impulse_joints.insert(h1, h2, data, true);
            if let Some(s) = j.stops.as_ref().filter(|s| s.len() == 6 && j.hinge.is_none()) {
                self.physics.half_turn_joints.push(HalfTurnJoint { handle, body_a: h1, body_b: h2, stops_deg: [s[0], s[1], s[2], s[3], s[4], s[5]], open: false });
            }
            self.model_actors.joints[i].built = Some(BuiltActorJoint { handle, h1, h2, tone: None });
        }
        // (a ball joint's tone, Rapier's acceleration-based motors toward its zero; none while a target is driven: no stiffness, 10⁻⁶ of
        // damping, a motor of nothing at all)
        for j in &mut self.model_actors.joints {
            let (Some(t), Some(b)) = (j.tone, j.built.as_mut()) else { continue };
            let rev = j.tone_revision.unwrap_or(0);
            if b.tone == Some(rev) {
                continue;
            }
            b.tone = Some(rev);
            let k = if j.aim.is_some() { 0.0 } else { t[0].unwrap_or(0.0) };
            let c = (if j.aim.is_some() { 0.0 } else { t[1].unwrap_or(0.0) }).max(if k > 0.0 { 0.0 } else { 1e-6 });
            let Some(joint) = self.physics.impulse_joints.get_mut(b.handle, true) else { continue };
            let axes: &[JointAxis] = if j.hinge.is_some() { &[JointAxis::AngX] } else { &[JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] };
            for &ax in axes {
                joint.data.set_motor_model(ax, MotorModel::AccelerationBased);
                joint.data.set_motor_position(ax, 0.0, k as f32, c as f32);
            }
        }
    }

    /// The joints with a target and the limp actors' upright pulls, driven before Rapier's step (`driveTargets`, `joint-drive.ts`).
    fn drive_actor_joints(&mut self, dt: f64) {
        let mut adjacency: FxHashMap<RigidBodyHandle, Vec<JointEdge>> = FxHashMap::default();
        let mut driven = Vec::new();
        for j in &self.model_actors.joints {
            let Some(b) = j.built else { continue };
            if self.physics.impulse_joints.get(b.handle).is_none() {
                continue;
            }
            adjacency.entry(b.h1).or_default().push(JointEdge { other: b.h2, joint: b.handle });
            adjacency.entry(b.h2).or_default().push(JointEdge { other: b.h1, joint: b.handle });
            let Some(aim) = j.aim else { continue };
            let zero = if j.aligned { DQuat::IDENTITY } else { quat(j.rest_a.1).conjugate() * quat(j.rest_b.1) };
            let t = j.tone.unwrap_or([None, None]);
            driven.push(DrivenJoint {
                handle: b.handle,
                body_a: b.h1,
                body_b: b.h2,
                anchor_a: DVec3::from_array(j.pivot),
                frame_a: DQuat::IDENTITY,
                frame_b: DQuat::IDENTITY,
                zero,
                aim: quat(aim),
                hinge: j.hinge.map(DVec3::from_array),
                stiffness: t[0].unwrap_or(0.0),
                damping: t[1].unwrap_or(0.0),
            });
        }
        let mut uprights = Vec::new();
        for a in &self.model_actors.list {
            let Some(u) = a.upright.filter(|_| a.ragdoll) else { continue };
            let Some(part) = a.parts.get(u.part).and_then(|&o| self.objects.get(o)).and_then(|o| o.body) else { continue };
            let bodies: Vec<RigidBodyHandle> = a
                .parts
                .iter()
                .enumerate()
                .filter(|&(k, _)| !a.cut[k] || k == u.part)
                .filter_map(|(_, &o)| self.objects.get(o).and_then(|x| x.body))
                .filter(|h| self.physics.bodies.get(*h).is_some())
                .collect();
            if !bodies.is_empty() {
                uprights.push(UprightPull { part, frame: DQuat::IDENTITY, bodies, stiffness: u.stiffness, damping: u.damping });
            }
        }
        if driven.is_empty() && uprights.is_empty() {
            return;
        }
        // (the parts resting on the static matter at the last step of the actors whose tone says so, `ground`, and where: the mean of
        // their contacts' points, in Rapier's frame as the drive reads its bodies; a side of a joint resting on it is held by it, an
        // upright turns about it)
        let mut ground: FxHashMap<RigidBodyHandle, DVec3> = FxHashMap::default();
        for o in self.model_actors.grounded() {
            let Some(h) = self.objects.get(o).and_then(|x| x.body) else { continue };
            if self.physics.bodies.get(h).is_none() || !self.physics.contacts.enabled_count.get(&h).is_some_and(|&n| n > 0) {
                continue;
            }
            let Some(l) = self.physics.contacts.last.get(&h) else { continue };
            if self.tick.saturating_sub(l.tick) > 2 || l.samples.is_empty() {
                continue;
            }
            let sum = l.samples.iter().fold(DVec3::ZERO, |s, c| s + c.point);
            let at = self.physics.origin.world_to_rapier(sum / l.samples.len() as f64);
            ground.insert(h, DVec3::new(at.x as f64, at.y as f64, at.z as f64));
        }
        let ground = (!ground.is_empty()).then_some(&ground);
        self.physics.run_joint_drives(&driven, &uprights, &adjacency, dt, ground);
    }
}
