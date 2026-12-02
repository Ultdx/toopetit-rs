//! Kinematic machines, motorized joints, and keyframed motion profiles (`kinematics.ts`, Phase 19/37/38).
//!
//! Pure deterministic pose evaluation at fixed `1/60 s` steps for kinematic objects (`KINEMATIC`
//! mode) and joint target / motor tracking for dynamic rigid assemblies (`RIGID` mode).

use glam::{DQuat, DVec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tp_math::{js_cos, js_sin};

use rapier3d::prelude::{ImpulseJointHandle, RigidBodyHandle};

use crate::static_matter::ObjectId;

pub const DEG: f64 = std::f64::consts::PI / 180.0;
/// Maximum spherical joint stop angle (degrees).
pub const STOP_MOST: f64 = 179.0;

/// Rigid pose mapping local point `v` to `p + q * v`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformPose {
    pub p: DVec3,
    pub q: DQuat,
}

impl Default for TransformPose {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl TransformPose {
    pub const IDENTITY: Self = Self {
        p: DVec3::ZERO,
        q: DQuat::IDENTITY,
    };

    #[inline]
    pub fn compose(self, other: Self) -> Self {
        Self {
            p: self.p + self.q * other.p,
            q: (self.q * other.q).normalize(),
        }
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let q = self.q.conjugate();
        Self { p: -(q * self.p), q }
    }
}

/// Axis-angle quaternion using V8-exact `js_sin`/`js_cos` (assuming unit `axis`).
#[inline]
fn axis_angle_js(axis: DVec3, angle: f64) -> DQuat {
    let half = angle * 0.5;
    let s = js_sin(half);
    DQuat::from_xyzw(axis.x * s, axis.y * s, axis.z * s, js_cos(half))
}

/// Transform for a single joint displacement `v` (metres if `slide`, radians if revolute).
#[inline]
pub fn move_of(slide: bool, pivot: DVec3, axis: DVec3, v: f64) -> TransformPose {
    let n = axis.normalize_or_zero();
    if n == DVec3::ZERO {
        return TransformPose::IDENTITY;
    }
    if slide {
        TransformPose {
            p: n * v,
            q: DQuat::IDENTITY,
        }
    } else {
        let q = axis_angle_js(n, v);
        TransformPose { p: pivot - q * pivot, q }
    }
}

/// Convert intrinsic XYZ Euler angles (degrees) into a quaternion matching `anglesQ`.
#[inline]
pub fn angles_quat(deg_xyz: [f64; 3]) -> DQuat {
    let qx = axis_angle_js(DVec3::X, deg_xyz[0] * DEG);
    let qy = axis_angle_js(DVec3::Y, deg_xyz[1] * DEG);
    let qz = axis_angle_js(DVec3::Z, deg_xyz[2] * DEG);
    (qz * (qy * qx)).normalize()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RepeatMode {
    #[default]
    Loop,
    PingPong,
    Once,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileSpec {
    #[serde(default)]
    pub keys: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub speed: Option<f64>,
    #[serde(default)]
    pub range: Option<[f64; 2]>,
    #[serde(default)]
    pub repeat: RepeatMode,
    #[serde(default)]
    pub start: Option<f64>,
}

/// Evaluate a keyframed or constant-speed profile at time `t` (seconds).
pub fn eval_profile(spec: &ProfileSpec, t: f64) -> f64 {
    if let Some(ref keys) = spec.keys {
        if !keys.is_empty() {
            let period = keys.last().unwrap()[0];
            let u = if spec.repeat == RepeatMode::Once || period <= 0.0 {
                t.min(period)
            } else if spec.repeat == RepeatMode::PingPong {
                period - ((t.rem_euclid(2.0 * period)) - period).abs()
            } else {
                t.rem_euclid(period)
            };
            if u <= keys[0][0] {
                return keys[0][1];
            }
            for w in keys.windows(2) {
                if u <= w[1][0] {
                    let frac = (u - w[0][0]) / (w[1][0] - w[0][0]).max(1e-9);
                    return w[0][1] + (w[1][1] - w[0][1]) * frac;
                }
            }
            return keys.last().unwrap()[1];
        }
    }
    let start = spec.start.unwrap_or_else(|| spec.range.map_or(0.0, |r| r[0]));
    let v = start + spec.speed.unwrap_or(0.0) * t;
    let Some([r0, r1]) = spec.range else {
        return v;
    };
    let w = (r1 - r0).max(1e-9);
    match spec.repeat {
        RepeatMode::Once => v.clamp(r0, r1),
        RepeatMode::Loop => r0 + (v - r0).rem_euclid(w),
        RepeatMode::PingPong => {
            let u = (v - r0).rem_euclid(2.0 * w);
            r0 + if u <= w { u } else { 2.0 * w - u }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MotionKind {
    #[default]
    Rotate,
    Translate,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MotionSpec {
    #[serde(default, rename = "type")]
    pub kind: MotionKind,
    #[serde(default)]
    pub pivot: Option<[f64; 3]>,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(flatten)]
    pub profile: ProfileSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JointKind {
    Revolute,
    Prismatic,
    Fixed,
    Spherical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MotorMode {
    #[default]
    Position,
    Velocity,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotorSpec {
    #[serde(default)]
    pub mode: MotorMode,
    #[serde(default)]
    pub target: Option<f64>,
    #[serde(default)]
    pub speed: Option<f64>,
    #[serde(default)]
    pub keys: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub repeat: RepeatMode,
    #[serde(default)]
    pub stiffness: Option<f64>,
    #[serde(default)]
    pub damping: Option<f64>,
    #[serde(default)]
    pub max_force: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct JointTone {
    pub stiffness: f64,
    pub damping: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub id: String,
    pub kind: JointKind,
    pub a: Option<ObjectId>,
    pub b: ObjectId,
    pub pivot: DVec3,
    pub axis: DVec3,
    pub limits: Option<[f64; 2]>,
    pub position: f64,
    pub motor: Option<MotorSpec>,
    pub collide: bool,
    pub stops_deg: Option<Vec<f64>>,
    pub tone: Option<JointTone>,
    pub aligned_zero: bool,
    pub hinge: Option<DVec3>,
}

/// Clamp a target quaternion within a spherical or hinge joint's angular stops (`clampAim`).
pub fn clamp_aim(spec: &JointSpec, q: DQuat) -> DQuat {
    let mut n = q.normalize();
    if n.w < 0.0 {
        n = -n;
    }
    if let Some(h) = spec.hinge {
        let axis = h.normalize_or_zero();
        if axis == DVec3::ZERO {
            return DQuat::IDENTITY;
        }
        let along = n.x * axis.x + n.y * axis.y + n.z * axis.z;
        let mut angle = 2.0 * along.atan2(n.w);
        if let Some(ref st) = spec.stops_deg {
            if st.len() >= 2 {
                let lo = st[0] * DEG;
                let hi = st[1] * DEG;
                if angle < lo || angle > hi {
                    let wrap = |x: f64| ((x + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI).abs();
                    angle = if wrap(angle - lo) <= wrap(angle - hi) { lo } else { hi };
                }
            }
        }
        return axis_angle_js(axis, angle);
    }
    let Some(ref st) = spec.stops_deg else {
        return n;
    };
    if st.len() < 6 {
        return n;
    }
    let mut v = [n.x, n.y, n.z];
    for a in 0..3 {
        let lo = js_sin(st[2 * a] * DEG * 0.5);
        let hi = js_sin(st[2 * a + 1] * DEG * 0.5);
        v[a] = v[a].clamp(lo, hi);
    }
    let norm2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if norm2 > 1.0 {
        let k = 1.0 / norm2.sqrt();
        DQuat::from_xyzw(v[0] * k, v[1] * k, v[2] * k, 0.0)
    } else {
        DQuat::from_xyzw(v[0], v[1], v[2], (1.0 - norm2).sqrt())
    }
}

/// A joint of a scene as written (`kinematics.ts:JointSpec`): between object `a` (absent: the world) and object `b`, its
/// `pivot` and `axis` in a's frame (metres from its corner), `limits` (degrees or metres), `position` (its coordinate at the
/// start), its motor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneJointSpec {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: JointKind,
    #[serde(default)]
    pub a: Option<String>,
    pub b: String,
    #[serde(default)]
    pub pivot: Option<[f64; 3]>,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub limits: Option<[f64; 2]>,
    #[serde(default)]
    pub position: Option<f64>,
    #[serde(default)]
    pub motor: Option<MotorSpec>,
    #[serde(default)]
    pub collide: Option<bool>,
}

/// A scene's joint (`kinematics.ts:Joint`): its unit (radians or metres per scene unit), its motor's time. A kinematic
/// child's coordinate `q` is moved exactly by its motor, within its limits; a rigid child is held by a Rapier joint and its
/// position motor follows `goal` at its speed (`kinematic` false). Its objects' rest poses, and b's pivot in b's frame at rest.
#[derive(Debug, Clone)]
pub struct KinematicJoint {
    pub spec: SceneJointSpec,
    pub slide: bool,
    pub unit: f64,
    pub q: f64,
    pub tau: f64,
    pub kinematic: bool,
    pub goal: f64,
    pub rate: f64,
    pub rest_a: TransformPose,
    pub rest_b: TransformPose,
    pub pivot_b: DVec3,
}

impl KinematicJoint {
    /// A joint from its spec and its objects' rest poses (a's: the world's identity without `a`).
    pub fn new(spec: SceneJointSpec, kinematic: bool, rest_a: TransformPose, rest_b: TransformPose) -> Self {
        let slide = spec.kind == JointKind::Prismatic;
        let unit = if slide { 1.0 } else { DEG };
        let q = spec.position.unwrap_or(0.0) * unit;
        let pivot = DVec3::from_array(spec.pivot.unwrap_or([0.0; 3]));
        let pivot_b = rest_b.q.conjugate() * (rest_a.p + rest_a.q * pivot - rest_b.p);
        Self { spec, slide, unit, q, tau: 0.0, kinematic, goal: q, rate: 1.0, rest_a, rest_b, pivot_b }
    }

    /// Its axis in a's frame, normalised (y by default).
    pub fn axis(&self) -> DVec3 {
        DVec3::from_array(self.spec.axis.unwrap_or([0.0, 1.0, 0.0])).normalize_or(DVec3::Y)
    }

    /// A rigid child's coordinate from its objects' poses (`kinematics.ts:measure`: radians or metres, 0 at the scene's
    /// rest). `pa`: a's pose (the world's identity without `a`).
    pub fn measure(&self, pa: TransformPose, pb: TransformPose) -> f64 {
        let moved = pa.inverse().compose(pb).compose(self.rest_a.inverse().compose(self.rest_b).inverse());
        let axis = self.axis();
        if self.slide {
            return moved.p.dot(axis);
        }
        let r = moved.q;
        let s = if r.w < 0.0 { -1.0 } else { 1.0 };
        2.0 * (s * DVec3::new(r.x, r.y, r.z).dot(axis)).atan2(s * r.w)
    }

    /// The rate along its axis of b against a (`kinematics.ts:rateOf`: rad/s or m/s), from the objects' velocities.
    pub fn rate_of(&self, qa: DQuat, va: DVec3, wa: DVec3, vb: DVec3, wb: DVec3) -> f64 {
        let n = qa * self.axis();
        if self.slide { (vb - va).dot(n) } else { (wb - wa).dot(n) }
    }

    /// A position motor's goal now (its target, or its keys at its time).
    fn goal(&self, m: &MotorSpec) -> f64 {
        let v = match m.keys {
            Some(ref keys) if !keys.is_empty() => eval_profile(
                &ProfileSpec { keys: Some(keys.clone()), repeat: m.repeat, ..Default::default() },
                self.tau,
            ),
            _ => m.target.unwrap_or(0.0),
        };
        v * self.unit
    }
}

/// Active kinematic drive tracking one `KINEMATIC` object's pose & velocity (`kinematics.ts:Drive`): its own motion, or
/// the joint that carries it (`joint`, an index into [`Machines::kinematic_joints`]), in the frame of `parent`.
#[derive(Debug, Clone)]
pub struct KinematicDrive {
    pub object: ObjectId,
    pub parent: Option<ObjectId>,
    /// Its rest pose (its pose after the scene's placements).
    pub rest_local: TransformPose,
    /// Its parent's rest pose (relative frames: the drive is placed as it was relative to its parent at rest).
    pub parent_rest: TransformPose,
    /// Its centre in its own frame (metres): a motion's pivot by default.
    pub centre: DVec3,
    pub joint: Option<usize>,
    pub motion: Option<MotionSpec>,
    pub pose: TransformPose,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub moving: bool,
    pub time: f64,
}

/// A joint whose child is a rigid body (`kinematics.ts:Machines.dynamic`): its objects (`a` absent: held by the world) and,
/// once built between their bodies, its Rapier joint (`physics-world.ts:JointRecord`).
#[derive(Debug, Clone)]
pub struct RigidLink {
    /// Its joint, an index into [`Machines::kinematic_joints`].
    pub joint: usize,
    pub a: Option<ObjectId>,
    pub b: ObjectId,
    pub built: Option<BuiltJoint>,
}

/// A rigid joint built in Rapier: the bodies it was built between (built again when either changes), its motor's gains,
/// what its motor was told last (`None`: tell it again), the integral of a held position's error, the goal last seen.
#[derive(Debug, Clone, Copy)]
pub struct BuiltJoint {
    pub handle: ImpulseJointHandle,
    pub h1: RigidBodyHandle,
    pub h2: RigidBodyHandle,
    pub k: f64,
    pub c: f64,
    pub told: Option<(u8, i64)>,
    pub bias: f64,
    pub last: f64,
}

/// Runtime state of a dynamic motorized or toned joint.
#[derive(Debug, Clone)]
pub struct DynamicJoint {
    pub spec: JointSpec,
    pub rest_a: TransformPose,
    pub rest_b: TransformPose,
    pub goal: f64,
    pub time: f64,
    pub aim: Option<DQuat>,
    pub tone_revision: u64,
}

/// Central registry of all kinematic drives and dynamic joints in a simulation world.
#[derive(Debug, Default, Clone)]
pub struct Machines {
    pub drives: Vec<KinematicDrive>,
    pub by_object: FxHashMap<ObjectId, usize>,
    pub dynamic_joints: Vec<DynamicJoint>,
    pub kinematic_joints: Vec<KinematicJoint>,
    /// The joints whose child is a rigid body (`kinematic_joints` with `kinematic` false), built in Rapier by the world.
    pub rigid: Vec<RigidLink>,
    pub tick: u64,
}

impl Machines {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_drive(&mut self, drive: KinematicDrive) {
        let idx = self.drives.len();
        self.by_object.insert(drive.object, idx);
        self.drives.push(drive);
    }

    pub fn add_dynamic_joint(&mut self, joint: DynamicJoint) {
        self.dynamic_joints.push(joint);
    }

    pub fn remove_joints_for(&mut self, obj: ObjectId) {
        self.dynamic_joints.retain(|j| j.spec.a != Some(obj) && j.spec.b != obj);
    }

    /// Order the drives parents first (a ring in the frame of the ring around it is placed once that one is).
    pub fn sort_drives(&mut self) {
        let parent_of: FxHashMap<ObjectId, Option<ObjectId>> =
            self.drives.iter().map(|d| (d.object, d.parent)).collect();
        let depth = |mut id: Option<ObjectId>| {
            let mut n = 0usize;
            while let Some(p) = id {
                match parent_of.get(&p) {
                    Some(&up) if n <= parent_of.len() => {
                        n += 1;
                        id = up;
                    }
                    _ => break,
                }
            }
            n
        };
        let mut keyed: Vec<(usize, KinematicDrive)> =
            self.drives.drain(..).map(|d| (depth(d.parent), d)).collect();
        keyed.sort_by_key(|(k, _)| *k);
        self.drives = keyed.into_iter().map(|(_, d)| d).collect();
        self.by_object = self.drives.iter().enumerate().map(|(i, d)| (d.object, i)).collect();
    }

    /// One step of `dt` seconds (`kinematics.ts:advance`): the kinematic joints' coordinates advance by their motors, then
    /// every drive is placed, parents first: its parent's pose, the joint's move, its rest relative to its parent's; or its
    /// base and its motion's move. `parent_poses`: the objects' poses (a parent that is not a drive).
    pub fn advance(&mut self, dt: f64, parent_poses: &FxHashMap<ObjectId, TransformPose>) {
        self.tick += 1;
        for j in &mut self.kinematic_joints {
            if j.spec.motor.is_none() {
                continue;
            }
            j.tau += j.rate * dt;
            let Some(m) = j.spec.motor.as_ref() else {
                continue;
            };
            if m.mode == MotorMode::Velocity {
                if j.kinematic {
                    j.q += m.target.unwrap_or(0.0) * j.unit * dt;
                }
            } else {
                // (the most it moves per second: 90 deg/s or 0.5 m/s by default; a rigid child's motor follows `goal` at
                // that speed)
                let goal = j.goal(m);
                let step = m.speed.unwrap_or(if j.slide { 0.5 } else { 90.0 }) * j.unit * dt;
                let from = if j.kinematic { j.q } else { j.goal };
                let next = from + (goal - from).clamp(-step, step);
                if j.kinematic {
                    j.q = next;
                } else {
                    j.goal = next;
                }
            }
            if let (true, Some([lo, hi])) = (j.kinematic, j.spec.limits) {
                j.q = j.q.clamp(lo * j.unit, hi * j.unit);
            }
        }

        let n = self.drives.len();
        let mut computed: FxHashMap<ObjectId, TransformPose> = FxHashMap::default();
        for i in 0..n {
            let prev = self.drives[i].pose;
            self.drives[i].time += dt;
            let d = &self.drives[i];
            let parent = d
                .parent
                .and_then(|pid| computed.get(&pid).or_else(|| parent_poses.get(&pid)).copied())
                .unwrap_or(TransformPose::IDENTITY);
            let next = if let Some(ji) = d.joint {
                let j = &self.kinematic_joints[ji];
                let pivot = DVec3::from_array(j.spec.pivot.unwrap_or([0.0; 3]));
                let axis = DVec3::from_array(j.spec.axis.unwrap_or([0.0, 1.0, 0.0]));
                parent
                    .compose(move_of(j.slide, pivot, axis, j.q))
                    .compose(d.parent_rest.inverse().compose(d.rest_local))
            } else {
                let base = if d.parent.is_none() {
                    d.rest_local
                } else {
                    parent.compose(d.parent_rest.inverse()).compose(d.rest_local)
                };
                match d.motion {
                    Some(ref m) => {
                        let slide = m.kind == MotionKind::Translate;
                        let pivot = m.pivot.map_or(d.centre, DVec3::from_array);
                        let axis = DVec3::from_array(m.axis.unwrap_or([0.0, 1.0, 0.0]));
                        let v = eval_profile(&m.profile, d.time) * if slide { 1.0 } else { DEG };
                        base.compose(move_of(slide, pivot, axis, v))
                    }
                    None => base,
                }
            };

            let dp = next.p - prev.p;
            let mut dq = next.q * prev.q.conjugate();
            if dq.w < 0.0 {
                dq = -dq;
            }
            let (ax, ang) = dq.to_axis_angle();
            let inv_dt = if dt > 1e-9 { 1.0 / dt } else { 0.0 };
            let drv = &mut self.drives[i];
            drv.moving = next.p != prev.p || next.q != prev.q;
            drv.pose = next;
            drv.velocity = dp * inv_dt;
            drv.angular_velocity = if ang.abs() > 1e-12 { ax * (ang * inv_dt) } else { DVec3::ZERO };
            computed.insert(drv.object, next);
        }

        // Advance motorized joint goals.
        for j in &mut self.dynamic_joints {
            j.time += dt;
            if let Some(ref m) = j.spec.motor {
                if m.mode == MotorMode::Position {
                    let unit = if j.spec.kind == JointKind::Prismatic { 1.0 } else { DEG };
                    let target = if let Some(ref keys) = m.keys {
                        let prof = ProfileSpec {
                            keys: Some(keys.clone()),
                            repeat: m.repeat,
                            ..Default::default()
                        };
                        eval_profile(&prof, j.time) * unit
                    } else {
                        m.target.unwrap_or(0.0) * unit
                    };
                    if let Some(spd) = m.speed {
                        let step = spd * unit * dt;
                        let diff = target - j.goal;
                        j.goal += diff.clamp(-step, step);
                    } else {
                        j.goal = target;
                    }
                }
            }
        }
    }

    /// Update a joint's motor target or spherical aim target (`set-motor/v1`).
    pub fn set_motor(
        &mut self,
        joint_id: &str,
        target: Option<f64>,
        aim: Option<DQuat>,
        tone: Option<JointTone>,
    ) -> bool {
        let Some(j) = self.dynamic_joints.iter_mut().find(|j| j.spec.id == joint_id) else {
            return false;
        };
        if let Some(t) = target {
            if let Some(ref mut m) = j.spec.motor {
                m.target = Some(t);
            } else {
                j.spec.motor = Some(MotorSpec {
                    target: Some(t),
                    ..Default::default()
                });
            }
        }
        if let Some(q) = aim {
            j.aim = Some(clamp_aim(&j.spec, q));
        }
        if let Some(tn) = tone {
            j.spec.tone = Some(tn);
            j.tone_revision += 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;

    #[test]
    fn profile_and_kinematic_drive_compose_cleanly() {
        let prof = ProfileSpec {
            keys: Some(vec![[0.0, 0.0], [1.0, 90.0]]),
            repeat: RepeatMode::PingPong,
            ..Default::default()
        };
        assert!((eval_profile(&prof, 0.5) - 45.0).abs() < 1e-9);
        assert!((eval_profile(&prof, 1.5) - 45.0).abs() < 1e-9);

        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let arm_id = ids.insert(());
        let mut machines = Machines::new();
        machines.add_drive(KinematicDrive {
            object: arm_id,
            parent: None,
            rest_local: TransformPose::IDENTITY,
            parent_rest: TransformPose::IDENTITY,
            centre: DVec3::ZERO,
            joint: None,
            motion: Some(MotionSpec {
                kind: MotionKind::Rotate,
                pivot: Some([0.0, 0.0, 0.0]),
                axis: Some([0.0, 1.0, 0.0]),
                parent: None,
                profile: ProfileSpec {
                    speed: Some(90.0),
                    ..Default::default()
                },
            }),
            pose: TransformPose::IDENTITY,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            moving: false,
            time: 0.0,
        });

        let parents = FxHashMap::default();
        for _ in 0..60 {
            machines.advance(1.0 / 60.0, &parents);
        }
        let (_, angle) = machines.drives[0].pose.q.to_axis_angle();
        assert!((angle - std::f64::consts::FRAC_PI_2).abs() < 1e-3);
    }
}
