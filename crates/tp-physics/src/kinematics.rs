//! Kinematic machines, motorized joints, and keyframed motion profiles (`kinematics.ts`, Phase 19/37/38).
//!
//! Pure deterministic pose evaluation at fixed `1/60 s` steps for kinematic objects (`KINEMATIC`
//! mode) and joint target / motor tracking for dynamic rigid assemblies (`RIGID` mode).

use glam::{DQuat, DVec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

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
        let q = DQuat::from_axis_angle(n, v);
        TransformPose { p: pivot - q * pivot, q }
    }
}

/// Convert intrinsic XYZ Euler angles (degrees) into a quaternion matching `anglesQ`.
#[inline]
pub fn angles_quat(deg_xyz: [f64; 3]) -> DQuat {
    let qx = DQuat::from_axis_angle(DVec3::X, deg_xyz[0] * DEG);
    let qy = DQuat::from_axis_angle(DVec3::Y, deg_xyz[1] * DEG);
    let qz = DQuat::from_axis_angle(DVec3::Z, deg_xyz[2] * DEG);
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
    #[serde(default)]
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
        return DQuat::from_axis_angle(axis, angle);
    }
    let Some(ref st) = spec.stops_deg else {
        return n;
    };
    if st.len() < 6 {
        return n;
    }
    let mut v = [n.x, n.y, n.z];
    for a in 0..3 {
        let lo = (st[2 * a] * DEG * 0.5).sin();
        let hi = (st[2 * a + 1] * DEG * 0.5).sin();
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

/// Active kinematic drive tracking one `KINEMATIC` object's pose & velocity.
#[derive(Debug, Clone)]
pub struct KinematicDrive {
    pub object: ObjectId,
    pub parent: Option<ObjectId>,
    pub rest_local: TransformPose,
    pub motion: Option<MotionSpec>,
    pub pose: TransformPose,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub moving: bool,
    pub time: f64,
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

    /// Advance all kinematic drives by `dt` (computing exact world poses, linear & angular velocities).
    pub fn advance(&mut self, dt: f64, parent_poses: &FxHashMap<ObjectId, TransformPose>) {
        let n = self.drives.len();
        let mut computed: FxHashMap<ObjectId, TransformPose> = parent_poses.clone();

        for i in 0..n {
            let prev = self.drives[i].pose;
            self.drives[i].time += dt;
            let base = self.drives[i]
                .parent
                .and_then(|pid| computed.get(&pid).copied())
                .unwrap_or(TransformPose::IDENTITY);

            let local = if let Some(ref m) = self.drives[i].motion {
                let v = eval_profile(&m.profile, self.drives[i].time);
                let slide = m.kind == MotionKind::Translate;
                let pivot = DVec3::from_array(m.pivot.unwrap_or([0.0, 0.0, 0.0]));
                let axis = DVec3::from_array(m.axis.unwrap_or([0.0, 1.0, 0.0]));
                let disp = if slide { v } else { v * DEG };
                self.drives[i].rest_local.compose(move_of(slide, pivot, axis, disp))
            } else {
                self.drives[i].rest_local
            };

            let next = base.compose(local);
            let dp = next.p - prev.p;
            let dq = next.q * prev.q.conjugate();
            let (ax, ang) = dq.to_axis_angle();
            let inv_dt = if dt > 1e-9 { 1.0 / dt } else { 0.0 };

            self.drives[i].pose = next;
            self.drives[i].velocity = dp * inv_dt;
            self.drives[i].angular_velocity = ax * (ang * inv_dt);
            self.drives[i].moving = dp.length_squared() > 1e-12 || ang.abs() > 1e-9;
            computed.insert(self.drives[i].object, next);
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
