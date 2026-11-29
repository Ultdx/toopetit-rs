//! The machines' joints whose child is a rigid body (`physics-world.ts`: `syncJoints`, `makeJoint`, `gains`, `drive`): built
//! in Rapier between their objects' bodies, their motors driven by force before each step.
//!
//! The oracle's Rapier 0.17 takes one axis for both bodies' local frames, so a body held by a joint was built in the frame
//! of the body it hangs on and the joint's angle was shifted by where it was at its creation. Rapier 0.36 takes a whole
//! local frame per body: each frame is set from the rest poses (a's: the pivot and the axis turned to X; b's: the same frame
//! carried by b's rest pose relative to a's), so the joint's coordinate is `KinematicJoint::measure` wherever it is built,
//! without a shift. A static `a` has no body here (its matter is read in its voxels): its joints hang on the world's anchor.

use glam::{DQuat, DVec3};
use rapier3d::prelude::{
    GenericJointBuilder, JointAxesMask, JointAxis, MotorModel, Pose, RigidBodyHandle, Rotation, Vector,
};
use rustc_hash::FxHashMap;
use tp_physics::{BuiltJoint, JointKind, MotorMode, ObjectId, TransformPose};

use crate::world::VoxelWorld;

/// The motors' default response: critically damped at 4 Hz (`physics-world.ts:gains`).
const MOTOR_HZ: f64 = 4.0;

impl VoxelWorld {
    /// The bodies of each rigid joint (`syncJoints`): kept while both are the same, built again when one changed (a body
    /// rebuilt drops its joints in Rapier), dropped while b has none.
    pub(crate) fn sync_rigid_joints(&mut self) {
        for li in 0..self.machines.rigid.len() {
            let link = &self.machines.rigid[li];
            let b_body = self.objects.get(link.b).and_then(|o| o.body);
            let a_body = match link.a {
                None => Some(self.physics.anchor_body),
                Some(a) => self.objects.get(a).map(|o| o.body.unwrap_or(self.physics.anchor_body)),
            };
            let bodies = match (a_body, b_body) {
                (Some(h1), Some(h2)) if h1 != h2 && self.physics.bodies.get(h1).is_some() && self.physics.bodies.get(h2).is_some() => {
                    Some((h1, h2))
                }
                _ => None,
            };
            if let (Some(built), Some((h1, h2))) = (link.built, bodies) {
                if built.h1 == h1 && built.h2 == h2 && self.physics.impulse_joints.get(built.handle).is_some() {
                    continue;
                }
            }
            if let Some(built) = self.machines.rigid[li].built.take() {
                if self.physics.impulse_joints.get(built.handle).is_some() {
                    self.physics.impulse_joints.remove(built.handle, true);
                }
            }
            if let Some((h1, h2)) = bodies {
                self.machines.rigid[li].built = self.make_rigid_joint(li, h1, h2);
            }
        }
    }

    /// A rigid joint in Rapier between bodies `h1` (a's, or the world's anchor) and `h2` (b's) (`makeJoint`): its frames from
    /// the rest poses, contacts between its bodies off unless asked, its stops, a force-based motor.
    fn make_rigid_joint(&mut self, li: usize, h1: RigidBodyHandle, h2: RigidBodyHandle) -> Option<BuiltJoint> {
        let link = &self.machines.rigid[li];
        let j = &self.machines.kinematic_joints[link.joint];
        let pa = link.a.and_then(|a| self.objects.get(a)).map_or(TransformPose::IDENTITY, |o| TransformPose { p: o.position, q: o.rotation });
        let pb = self.objects.get(link.b).map(|o| TransformPose { p: o.position, q: o.rotation })?;
        let (t1, r1) = self.body_world_pose(h1)?;
        let (t2, r2) = self.body_world_pose(h2)?;
        let pivot = DVec3::from_array(j.spec.pivot.unwrap_or([0.0; 3]));
        // (the joint's frame in a: its pivot, its axis turned to X; in b: the same frame where b's rest puts it)
        let frame_a = DQuat::from_rotation_arc(DVec3::X, j.axis());
        let frame_b = j.rest_b.q.conjugate() * j.rest_a.q * frame_a;
        let anchor1 = r1.conjugate() * (pa.p + pa.q * pivot - t1);
        let rot1 = r1.conjugate() * pa.q * frame_a;
        let anchor2 = r2.conjugate() * (pb.p + pb.q * j.pivot_b - t2);
        let rot2 = r2.conjugate() * pb.q * frame_b;
        let pose = |p: DVec3, q: DQuat| {
            let q = q.normalize();
            Pose::from_parts(
                Vector::new(p.x as f32, p.y as f32, p.z as f32),
                Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32),
            )
        };
        let mask = match j.spec.kind {
            JointKind::Revolute => JointAxesMask::LOCKED_REVOLUTE_AXES,
            JointKind::Prismatic => JointAxesMask::LOCKED_PRISMATIC_AXES,
            JointKind::Fixed => JointAxesMask::LOCKED_FIXED_AXES,
            JointKind::Spherical => JointAxesMask::LOCKED_SPHERICAL_AXES,
        };
        let mut data = GenericJointBuilder::new(mask)
            .local_frame1(pose(anchor1, rot1))
            .local_frame2(pose(anchor2, rot2))
            .contacts_enabled(j.spec.collide.unwrap_or(false))
            .build();
        if let Some(axis) = joint_axis(j.spec.kind) {
            if let Some([lo, hi]) = j.spec.limits {
                data.set_limits(axis, [(lo * j.unit) as f32, (hi * j.unit) as f32]);
            }
            data.set_motor_model(axis, MotorModel::ForceBased);
        }
        let handle = self.physics.impulse_joints.insert(h1, h2, data, true);
        let mut built = BuiltJoint { handle, h1, h2, k: 0.0, c: 0.0, told: None, bias: 0.0, last: f64::NAN };
        let (k, c) = self.rigid_gains(li);
        built.k = k;
        built.c = c;
        Some(built)
    }

    /// A body's world pose (its translation and rotation: an object's corner and frame).
    fn body_world_pose(&self, h: RigidBodyHandle) -> Option<(DVec3, DQuat)> {
        let rb = self.physics.bodies.get(h)?;
        let r = rb.rotation();
        Some((
            self.physics.origin.rapier_to_world(rb.translation()),
            DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64),
        ))
    }

    /// A rigid joint's motor gains (`gains`): its own stiffness and damping, else critically damped at 4 Hz on the inertia it
    /// drives now (a spring of fixed gains is unstable with an arm stretched out).
    fn rigid_gains(&self, li: usize) -> (f64, f64) {
        let link = &self.machines.rigid[li];
        let j = &self.machines.kinematic_joints[link.joint];
        let m = j.spec.motor.as_ref();
        if let Some((Some(k), Some(c))) = m.map(|m| (m.stiffness, m.damping)) {
            return (k, c);
        }
        let pa = link.a.and_then(|a| self.objects.get(a)).map_or(TransformPose::IDENTITY, |o| TransformPose { p: o.position, q: o.rotation });
        let pivot = pa.p + pa.q * DVec3::from_array(j.spec.pivot.unwrap_or([0.0; 3]));
        let n = pa.q * j.axis();
        let inertia = self.driven_inertia(li, pivot, n);
        let w = 2.0 * std::f64::consts::PI * MOTOR_HZ;
        (
            m.and_then(|m| m.stiffness).unwrap_or(inertia * w * w),
            m.and_then(|m| m.damping).unwrap_or(2.0 * inertia * w),
        )
    }

    /// The inertia (kg m² about the axis `n` through `pivot`, or kg along it for a slide) of b's body and of the bodies its
    /// joints carry (`drivenInertia`).
    fn driven_inertia(&self, li: usize, pivot: DVec3, n: DVec3) -> f64 {
        let slide = self.machines.kinematic_joints[self.machines.rigid[li].joint].slide;
        let mut bodies: Vec<RigidBodyHandle> = Vec::new();
        let mut stack: Vec<(ObjectId, usize)> = vec![(self.machines.rigid[li].b, 0)];
        while let Some((id, depth)) = stack.pop() {
            if let Some(h) = self.objects.get(id).and_then(|o| o.body) {
                if self.physics.bodies.get(h).is_some_and(|rb| rb.is_dynamic()) && !bodies.contains(&h) {
                    bodies.push(h);
                }
            }
            if depth < 64 {
                for l in &self.machines.rigid {
                    if l.a == Some(id) {
                        stack.push((l.b, depth + 1));
                    }
                }
            }
        }
        let mut inertia = 0.0;
        for h in bodies {
            let rb = &self.physics.bodies[h];
            let mass = rb.mass() as f64;
            if slide {
                inertia += mass;
                continue;
            }
            let mp = &rb.mass_properties().local_mprops;
            let frame = *rb.rotation() * mp.principal_inertia_local_frame;
            let principal = mp.principal_inertia();
            for k in 0..3 {
                let e = frame * [Vector::X, Vector::Y, Vector::Z][k];
                let c = DVec3::new(e.x as f64, e.y as f64, e.z as f64).dot(n);
                inertia += principal[k] as f64 * c * c;
            }
            let d = self.physics.origin.rapier_to_world(rb.center_of_mass()) - pivot;
            let along = d.dot(n);
            inertia += mass * (d.length_squared() - along * along).max(0.0);
        }
        inertia.max(1e-6)
    }

    /// The rigid joints' motors before a step (`drive`): a velocity motor's rate, within what its force allows of b's rate
    /// in a step; a position motor toward its goal, the error a load leaves while it is held integrated into its target
    /// (1 Hz, at most what its force allows), the error it sees bounded by its force (Rapier's motor force is not bounded:
    /// its error is). A body is woken by a new goal only, so a held arm falls asleep.
    pub(crate) fn drive_rigid_joints(&mut self, dt: f64) {
        for li in 0..self.machines.rigid.len() {
            let link = &self.machines.rigid[li];
            let Some(mut built) = link.built else { continue };
            let j = &self.machines.kinematic_joints[link.joint];
            let (Some(m), Some(axis)) = (j.spec.motor.as_ref(), joint_axis(j.spec.kind)) else {
                continue;
            };
            if self.physics.impulse_joints.get(built.handle).is_none() {
                continue;
            }
            let (pa, va, wa) = link.a.and_then(|a| self.objects.get(a)).map_or(
                (TransformPose::IDENTITY, DVec3::ZERO, DVec3::ZERO),
                |o| (TransformPose { p: o.position, q: o.rotation }, o.velocity, o.angular_velocity),
            );
            let Some(b) = self.objects.get(link.b) else { continue };
            let q = j.measure(pa, TransformPose { p: b.position, q: b.rotation });
            let v = j.rate_of(pa.q, va, wa, b.velocity, b.angular_velocity);
            let max = m.max_force.unwrap_or(f64::INFINITY);
            let velocity = m.mode == MotorMode::Velocity;
            let target = m.target.unwrap_or(0.0) * j.unit;
            let goal = j.goal;
            let asleep = self.physics.bodies.get(built.h2).is_none_or(|rb| rb.is_sleeping());
            let (k, c) = self.rigid_gains(li);
            if k != built.k {
                built.told = None;
            }
            built.k = k;
            built.c = c;
            let told;
            let mut tell: Option<(f64, f64, f64, f64)> = None;
            if velocity {
                // (the most the motor may change b's rate in a step: its force over its damping)
                let mut rate = target;
                if c > 0.0 && max.is_finite() {
                    rate = v + (rate - v).clamp(-max / c, max / c);
                }
                told = Some((0, (rate * 1e6).round() as i64));
                if told != built.told {
                    tell = Some((0.0, rate, 0.0, c));
                }
            } else {
                // (asleep within 1e-4 of its goal, it holds as it is: no integral, nothing told; farther, it is woken to
                // correct it)
                let held = goal == built.last;
                let limit = (if k > 0.0 && max.is_finite() { max / k } else { f64::INFINITY }).min(0.5);
                if asleep && held && (goal - q).abs() < 1e-4 {
                    continue;
                }
                // (not at its goal yet: its chain is not calm, `PhysicsEngine::hold_jointed_awake`)
                if (goal - q).abs() >= 1e-4 {
                    self.physics.hold_jointed_awake(built.h2);
                }
                if asleep && held {
                    self.physics.wake_jointed(built.h2);
                }
                if held {
                    built.bias = (built.bias + (goal - q) * std::f64::consts::PI * dt).clamp(-limit, limit);
                } else {
                    built.bias *= 0.98;
                }
                let full = goal + built.bias - q;
                let mut e = full;
                if k > 0.0 && max.is_finite() {
                    e = e.clamp(-max / k, max / k);
                }
                let bound = e != full;
                told = Some((1 + bound as u8, ((goal + built.bias) * 1e5).round() as i64));
                if told != built.told || bound {
                    tell = Some((q + e, 0.0, k, c));
                }
            }
            if let Some((pos, vel, stiffness, damping)) = tell {
                if let Some(joint) = self.physics.impulse_joints.get_mut(built.handle, false) {
                    joint.data.set_motor(axis, pos as f32, vel as f32, stiffness as f32, damping as f32);
                }
            }
            // (woken by a new goal only: the integral's small steps let a held arm fall asleep)
            if goal != built.last || velocity && told != built.told {
                self.physics.wake_jointed(built.h2);
            }
            built.told = told;
            built.last = goal;
            self.machines.rigid[li].built = Some(built);
        }
    }

    /// The static objects each rigid joint's child must not touch through its voxel contacts (the oracle's `joined`: as
    /// Rapier's joints without `collide`, a door rubbed on its post).
    pub(crate) fn joint_partners(&self) -> FxHashMap<ObjectId, Vec<ObjectId>> {
        let mut partners: FxHashMap<ObjectId, Vec<ObjectId>> = FxHashMap::default();
        for link in &self.machines.rigid {
            let j = &self.machines.kinematic_joints[link.joint];
            if let (Some(a), false) = (link.a, j.spec.collide.unwrap_or(false)) {
                partners.entry(link.b).or_default().push(a);
                partners.entry(a).or_default().push(link.b);
            }
        }
        partners
    }

    /// set-motor/v1 on a scene's joint: its target (a motor made if it had none); a rigid child's goal starts from where it
    /// is. `false` when no joint has that id.
    pub(crate) fn set_joint_target(&mut self, id: &str, target: Option<f64>) -> bool {
        let Some(ji) = self.machines.kinematic_joints.iter().position(|j| j.spec.id == id) else {
            return false;
        };
        let j = &mut self.machines.kinematic_joints[ji];
        if let Some(t) = target {
            j.spec.motor.get_or_insert_with(Default::default).target = Some(t);
        }
        if !j.kinematic {
            let Some(link) = self.machines.rigid.iter().find(|l| l.joint == ji) else {
                return true;
            };
            let pa = link.a.and_then(|a| self.objects.get(a)).map_or(TransformPose::IDENTITY, |o| TransformPose { p: o.position, q: o.rotation });
            if let Some(b) = self.objects.get(link.b) {
                let pb = TransformPose { p: b.position, q: b.rotation };
                let j = &mut self.machines.kinematic_joints[ji];
                j.goal = j.measure(pa, pb);
            }
        }
        true
    }
}

/// The free axis of a revolute or prismatic joint (its stops and motor), none for the others.
fn joint_axis(kind: JointKind) -> Option<JointAxis> {
    match kind {
        JointKind::Revolute => Some(JointAxis::AngX),
        JointKind::Prismatic => Some(JointAxis::LinX),
        _ => None,
    }
}
