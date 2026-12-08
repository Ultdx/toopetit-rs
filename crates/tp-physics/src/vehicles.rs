//! Vehicles (`vehicles.ts` and `adapters/rapier/vehicles.ts`, phase 25): a rigid object driven by commands, on wheels, on tracks or
//! on wings. Frames: the chassis faces +z of its object, up +y, its right is −x (a wheel's axle along x); positions in metres from
//! the object's corner.
//!
//! The oracle's: the scene's format ([`VehicleSpec`]), the controls and the autopilot ([`pilot_controls`], [`Vehicle::command`]), a
//! tracked vehicle's drive ([`track_drive`], [`track_speeds`]), a plane's air ([`aero`]), a tyre's grip on a ground ([`GripTable`]),
//! where a wheel's part is drawn ([`wheel_pose`], [`part_pose`]); the adapter's wheels ([`Vehicle::wheels_before`]: each a spring and
//! a damper between its point on the chassis and the ground read in the terrain's voxels (the highest support under its arc, a
//! [`GroundProbe`]) or by a ray for anything else, a tyre whose grip is a friction ellipse; a tracked vehicle's sides held at their
//! speeds; a plane's thrust and air) and its stamps after the step ([`Vehicle::stamps_after`], [`Vehicle::pressed`]: ruts swept
//! from each wheel's and track's last stamp). Against the oracle's goldens (`tools/oracle/dump_prints.mjs`,
//! `tests/vehicles_oracle.rs`).
//!
//! Not ported yet (with the crashes, `crash.rs`): the hull's corners in the ground (`hull`, `hullContacts`, its furrows and the
//! ground's crater), a crush driven on (`goOn`), a tank running over a car (`overrun`), the wreck's wheels coming off as bodies
//! (`wreck`, `leave`), the crash found by the contacts (`blow`). The crash detection below is the port's own of Phase 3.

use glam::{DQuat, DVec3};
use rapier3d::prelude::{RigidBodyHandle, RigidBodySet, Vector};
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, hypot3, js_asin, js_atan, js_atan2, js_cos, js_sin};
use tp_scene::models::gltf::js_hypot;
use tp_voxel::Palette;

use crate::floating_origin::FloatingOrigin;
use crate::imprint::{GroundProbe, ImprintTable, PrintGround, Stamp, StampResult, TreadKind};
use crate::static_matter::ObjectId;

/// Speed into the ground or into an object (m/s) from which a crash marks the voxels (a fall of 2.5 m), and the steps between two.
pub const CRASH_SPEED: f64 = 7.0;
pub const CRASH_EVERY: u64 = 20;
/// The energy of a crash's crater in the ground (as an explosion's).
pub const CRASH_ENERGY: f64 = 0.12;
/// A crash bends the wheels it does not knock off: from this speed (m/s), those within this many times the reach of the dent (plus
/// their radius), by these angles at most (rad) past [`WHEEL_LOSS`].
pub const BEND_SPEED: f64 = 4.0;
pub const BEND_REACH: f64 = 1.6;
pub const BEND_TOE: f64 = 0.26;
pub const BEND_CAMBER: f64 = 0.30;
/// The change of velocity (m/s) from which a crash takes off the wheels within reach of its dent (43 km/h).
pub const WHEEL_LOSS: f64 = 12.0;

/// A tracked vehicle: how much of its engine a turn may take, how much holds it back when nothing is pressed.
pub const TRACK_TURN: f64 = 1.6;
pub const ENGINE_BRAKE: f64 = 0.6;
/// Steps between two stamps of a vehicle's wheels and tracks (the ground swept meanwhile pressed at once).
pub const IMPRINT_EVERY: u64 = 3;
/// The way a wheel or a track goes between two of its stamps at least (m).
pub const PRESS_STEP: f64 = 0.1;
/// Where a wheel samples its rim over the ground (shares of its radius along its forward axis): it rests on the highest of them.
pub const ARC: [f64; 5] = [-0.6, -0.3, 0.0, 0.3, 0.6];
/// Chassis hull-to-ground contact solver parameters (matching `adapters/rapier/vehicles.ts`).
pub const HULL_PASSES: usize = 4;
pub const HULL_SLOP: f64 = 0.005;
pub const HULL_HIT: f64 = 1.0;
pub const HULL_REACH: f64 = 3.0;
pub const HULL_STEEP: f64 = 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VehicleKind {
    #[default]
    Wheels,
    Tracks,
    Plane,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WheelSpec {
    /// The top of its suspension on the chassis (m, the object's frame): the wheel hangs under it.
    pub at: [f64; 3],
    pub radius: f64,
    pub width: f64,
    /// Turned by the steering (false by default), driven by the engine and braked (true by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brake: Option<bool>,
    /// The object that draws it (its axle along its x, through its centre).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// A tracked vehicle's side: 1 its right (−x), −1 its left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<f64>,
}

impl WheelSpec {
    pub fn steers(&self) -> bool {
        self.steer == Some(true)
    }
    pub fn drives(&self) -> bool {
        self.drive != Some(false)
    }
    pub fn brakes(&self) -> bool {
        self.brake != Some(false)
    }
    /// Its track: 1 the right one, 0 the left.
    pub fn track(&self) -> usize {
        (self.side == Some(1.0)) as usize
    }
}

/// Rest length and travel of the suspension (m), its stiffness (per kg of the chassis: 1/s²), its damping ratio.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SuspensionSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub travel: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping: Option<f64>,
}

/// The engine: its force at the wheels (N, shared by the driven wheels), its top speed (m/s).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct EngineSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
}

/// A tracked vehicle's tracks' contact (m), one per side.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TrackSpec {
    pub length: f64,
    pub width: f64,
}

/// A seat (metres in its frame from its corner), with where its rider gets out.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SeatSpec {
    pub id: String,
    pub at: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<[f64; 3]>,
}

/// A plane's wing: area m², span m, mean chord m, lift slope per radian, lift at zero incidence, stall angle in degrees, drag at zero
/// lift, induced drag factor.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct WingSpec {
    pub area: f64,
    pub span: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slope: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub induced: Option<f64>,
}

/// The authority of a plane's controls.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ControlAuthority {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f64>,
}

/// A part carried as it is on the chassis, without collider (a tank's tracks, a propeller); `spin`: turned about its +z by the engine
/// (radians a second at full throttle).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PartSpec {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<f64>,
}

/// A vehicle of the scene (an object's `vehicle`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VehicleSpec {
    #[serde(rename = "type", default)]
    pub kind: VehicleKind,
    /// Mass (kg): the chassis' matter scaled to it, its centre of mass and inertia from its voxels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass: Option<f64>,
    #[serde(default)]
    pub wheels: Vec<WheelSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspension: Option<SuspensionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineSpec>,
    /// Braking force (N, shared by the braked wheels), steering at full lock (degrees), tyres' grip, how much of the sideways slip a
    /// tyre takes away in a step (0.9) and its grip across as a share of its grip along (a track's 0.45).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brake: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steer: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grip: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_grip: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slip: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track: Option<TrackSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seats: Vec<SeatSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wing: Option<WingSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thrust: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<ControlAuthority>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<PartSpec>,
}

/// The controls of a vehicle, each between −1 and 1 (throttle, steer: right > 0; pitch: nose up > 0; roll: right wing down > 0; yaw:
/// nose right > 0) or 0 and 1 (brake).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct VehicleControls {
    pub throttle: f64,
    pub brake: f64,
    pub steer: f64,
    pub pitch: f64,
    pub roll: f64,
    pub yaw: f64,
}

/// The game's command (`vehicle/v1`): the controls given (a control left out keeps its value); an autopilot's looped path (`[x, z]`
/// m on the ground; `[x, y, z]` for a plane, y its altitude) followed at `pace` m/s, `Some(None)` takes it off (the vehicle stops).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VehicleCommand {
    pub throttle: Option<f64>,
    pub brake: Option<f64>,
    pub steer: Option<f64>,
    pub pitch: Option<f64>,
    pub roll: Option<f64>,
    pub yaw: Option<f64>,
    pub path: Option<Option<Vec<Vec<f64>>>>,
    pub pace: Option<f64>,
}

/// A vehicle's autopilot: its path resampled every metre (10 m for a plane), the point it heads for (−1: the nearest first), its pace
/// (m/s).
#[derive(Debug, Clone, PartialEq)]
pub struct Pilot {
    pub path: Vec<Vec<f64>>,
    pub next: i64,
    pub pace: f64,
}

/// A wheel after a step: its steering (radians), spin (radians), suspension length (m), contact and load (N), where it touches, where
/// its last stamp was and the length it pressed, how far its tread rolled, the resistance of the ground it presses (N), the matter it
/// rests on (an entry; 0: not the terrain), the load the ground feels (N, eased).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WheelState {
    pub steer: f64,
    pub spin: f64,
    pub length: f64,
    pub contact: bool,
    pub load: f64,
    pub point: Option<DVec3>,
    pub from: Option<DVec3>,
    pub from_length: f64,
    pub rolled: f64,
    pub resist: f64,
    pub matter: u8,
    pub ground: f64,
    /// Bent by a crash: its toe (rad, in its steering), its camber (rad, drawn), how far its hard point was pushed in (m, in the
    /// chassis' frame); lost (it drives no more).
    pub toe: f64,
    pub camber: f64,
    pub pushed: Option<DVec3>,
    pub lost: bool,
}

/// A track's last stamp, the length it pressed, its rolled distance and the resistance of what it presses.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackState {
    pub from: Option<DVec3>,
    pub from_length: f64,
    pub rolled: f64,
    pub resist: f64,
}

#[derive(Debug, Clone)]
pub struct CrashEvent {
    pub vehicle_id: ObjectId,
    pub point: DVec3,
    pub normal: DVec3,
    pub speed: f64,
    pub mass: f64,
    pub other: Option<ObjectId>,
    /// True when the impact was detected directly against terrain by [`Vehicle::hull_before`].
    pub ground: bool,
}

/// A part of a vehicle posed on its chassis after each step: a wheel's (its index) or a carried one (its rest on the chassis: its
/// centre in the chassis' frame and its rotation; its spin rate), its object and its size (voxels).
#[derive(Debug, Clone)]
pub struct MountedPart {
    pub object: ObjectId,
    pub wheel: Option<usize>,
    pub rest: Option<(DVec3, DQuat)>,
    pub spin: f64,
    pub dims: DVec3,
}

/// A live vehicle on a rigid body.
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub id: ObjectId,
    pub body: RigidBodyHandle,
    pub spec: VehicleSpec,
    pub controls: VehicleControls,
    pub wheels: Vec<WheelState>,
    /// Its tracks (left, right).
    pub tracks: [TrackState; 2],
    /// The engine's turn (radians: the parts that spin), the speed along its forward axis (m/s).
    pub spin: f64,
    pub speed: f64,
    /// The resistance of the ground its hull's furrows plough (N).
    pub plough: f64,
    pub pilot: Option<Pilot>,
    /// Its velocity before the step (after its own impulses: what the step changed).
    pub before: Option<DVec3>,
    /// Velocity change held by resting hull forces (excluded from crash dv detection).
    pub held: Option<DVec3>,
    /// Ground impact detected by [`Self::hull_before`] on this step.
    pub hull_crash: Option<CrashEvent>,
    /// The step of its last crash (the oracle's `crashed`, −∞ at first: it may crash from its first step).
    pub last_crash_tick: Option<u64>,
    pub wrecked: bool,
    pub riders: Vec<(String, String)>,
    pub parts: Vec<MountedPart>,
}

/// What a vehicle's wheels read of its body before the step, and what they give it ([`Vehicle::wheels_before`]): Rapier's in the
/// world, a recorded state in the goldens. An impulse changes the velocities at once (as Rapier's), a force at the step.
pub trait ChassisBody {
    fn mass(&self) -> f64;
    fn com(&self) -> DVec3;
    fn linvel(&self) -> DVec3;
    fn angvel(&self) -> DVec3;
    fn velocity_at(&self, p: DVec3) -> DVec3 {
        self.linvel() + self.angvel().cross(p - self.com())
    }
    fn is_sleeping(&self) -> bool;
    fn wake_up(&mut self);
    fn reset_forces(&mut self);
    fn add_force_at_point(&mut self, f: DVec3, p: DVec3);
    fn apply_impulse_at_point(&mut self, j: DVec3, p: DVec3);
    fn apply_impulse(&mut self, j: DVec3);
    fn apply_torque_impulse(&mut self, t: DVec3);
}

/// The quaternion's rotation of `v`, as the oracle's `rotate` computes it.
#[inline]
pub fn rotate(v: DVec3, q: DQuat) -> DVec3 {
    let (x, y, z) = (v.x, v.y, v.z);
    let (qx, qy, qz, qw) = (q.x, q.y, q.z, q.w);
    let tx = 2.0 * (qy * z - qz * y);
    let ty = 2.0 * (qz * x - qx * z);
    let tz = 2.0 * (qx * y - qy * x);
    DVec3::new(x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx)
}

/// The oracle's `multiplyQ`.
#[inline]
pub fn multiply_q(a: DQuat, b: DQuat) -> DQuat {
    DQuat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

#[inline]
fn inverse_q(q: DQuat) -> DQuat {
    DQuat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

/// The oracle's `normalize`: times the inverse of its length (`hypot3`), unchanged when 0.
#[inline]
fn normalize(a: DVec3) -> DVec3 {
    let l = hypot3(a.x, a.y, a.z);
    a * (1.0 / if l == 0.0 { 1.0 } else { l })
}

/// `Math.sign`: 0 for ±0 (and NaN for NaN).
#[inline]
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `Math.max(lo, Math.min(1, x))`.
#[inline]
fn clamp1(x: f64, lo: f64) -> f64 {
    lo.max(1f64.min(x))
}

/// A turn of `angle` about a unit `axis` (the oracle's `about`).
#[inline]
fn about(axis: DVec3, angle: f64) -> DQuat {
    let s = js_sin(angle / 2.0);
    DQuat::from_xyzw(axis.x * s, axis.y * s, axis.z * s, js_cos(angle / 2.0))
}

/// A wheel's bend by a blow `push` (a unit vector in the chassis' frame) at a lever `at` from the chassis' centre, of strength k (0 to
/// 1): its toe and its camber.
#[inline]
pub fn wheel_bend(at: DVec3, push: DVec3, k: f64) -> (f64, f64) {
    let toe = sign(at.z * push.x - at.x * push.z) * BEND_TOE * k;
    let camber = sign(at.x * push.y - at.y * push.x) * BEND_CAMBER * k;
    (toe, camber)
}

/// The restitution of a crash at a speed (~0.3 at low speed, ~0.15 at 15 m/s, under 0.1 at 25 m/s).
#[inline]
pub fn crash_restitution(speed: f64) -> f64 {
    0.3f64.min(0.5 * tp_math::js_exp(-speed / 12.0))
}

/// The marks of a crash of `energy` J: the radius of its crater in the ground and of the dent (m), as the cube root of the energy.
#[inline]
pub fn crash_marks(energy: f64) -> (f64, f64) {
    let k = tp_math::js_cbrt(energy.max(0.0) / 1000.0);
    (2.5f64.min(0.2f64.max(0.12 * k)), 1.2f64.min(0.08f64.max(0.055 * k)))
}

/// A looped path with a point every `step` m at most along it (its own points kept).
pub fn resample(path: &[Vec<f64>], step: f64) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for i in 0..path.len() {
        let a = &path[i];
        let b = &path[(i + 1) % path.len()];
        let d: Vec<f64> = b.iter().zip(a).map(|(x, y)| x - y).collect();
        let n = 1f64.max((js_hypot(&d) / step).ceil()) as usize;
        for j in 0..n {
            out.push(a.iter().enumerate().map(|(k, x)| x + ((b[k] - x) * j as f64) / n as f64).collect());
        }
    }
    out
}

/// An autopilot's controls before a step, from the chassis' centre, rotation, velocity and spin (world): the point of its path a
/// look-ahead distance away, steered for by pure pursuit (a tracked vehicle turns on its tracks), its pace held, slower into a sharp
/// turn. A plane banks towards it, holds the altitude of its path by its climb and its pace by its throttle; on the ground and slow
/// it runs straight to take off.
#[allow(clippy::too_many_arguments)]
pub fn pilot_controls(spec: &VehicleSpec, c: &mut VehicleControls, p: &mut Pilot, centre: DVec3, q: DQuat, velocity: DVec3, spin: DVec3, grounded: bool) {
    let pts = &p.path;
    let n = pts.len();
    if n == 0 {
        return;
    }
    let plane = spec.kind == VehicleKind::Plane;
    let f = rotate(DVec3::Z, q);
    let right = rotate(DVec3::NEG_X, q);
    let speed = velocity.x * f.x + velocity.y * f.y + velocity.z * f.z;
    let vv = hypot3(velocity.x, velocity.y, velocity.z);
    let look = if plane { 60f64.max(2.5 * vv) } else { 4f64.max(1.2 * speed.abs()) };
    let far2 = |k: usize| {
        let t = &pts[k];
        let (a, b) = (t[0] - centre.x, t[t.len() - 1] - centre.z);
        a * a + b * b
    };
    // (the nearest point first, then on along the path to the first one a look-ahead away)
    if p.next < 0 {
        let mut best = 0;
        for k in 1..n {
            if far2(k) < far2(best) {
                best = k;
            }
        }
        p.next = best as i64;
    }
    let mut guard = 0;
    while guard < n && far2(p.next as usize) < look * look {
        p.next = (p.next + 1) % n as i64;
        guard += 1;
    }
    let t = &pts[p.next as usize];
    let dx = t[0] - centre.x;
    let dz = t[t.len() - 1] - centre.z;
    let ahead = dx * f.x + dz * f.z;
    let side = dx * right.x + dz * right.z;
    // (the angle to the point, right > 0)
    let alpha = js_atan2(side, ahead);
    if !plane {
        let tracks = spec.kind == VehicleKind::Tracks;
        if tracks {
            c.steer = clamp1(2.5 * alpha, -1.0);
        } else {
            // Pure pursuit: the curvature to the point, the wheel's angle for it on the wheelbase.
            let mean = |front: bool| {
                let (mut s, mut k) = (0.0, 0usize);
                for w in spec.wheels.iter().filter(|w| w.steers() == front) {
                    s += w.at[2];
                    k += 1;
                }
                (s / k.max(1) as f64, k)
            };
            let ((mf, nf), (mr, nr)) = (mean(true), mean(false));
            let base = if nf > 0 && nr > 0 { (mf - mr).abs() } else { 2.5 };
            let l = 1f64.max(hypot2(dx, dz));
            let delta = js_atan((2.0 * js_sin(alpha) * base) / l);
            c.steer = clamp1(delta / ((spec.steer.unwrap_or(30.0) * std::f64::consts::PI) / 180.0), -1.0);
        }
        // (a tracked vehicle turns slowly on its tracks: slower into a turn, braked sooner)
        let wanted = p.pace * if tracks { 0.25f64.max(1.0 - 1.2 * alpha.abs()) } else { 0.35f64.max(1.0 - alpha.abs() / 1.5) };
        let gap = wanted - speed;
        c.throttle = if gap > 0.0 || speed < 0.5 { clamp1(0.15 + 0.35 * gap, 0.0) } else { 0.0 };
        c.brake = if gap < if tracks { -0.5 } else { -1.5 } { clamp1(-0.25 * gap, 0.0) } else { 0.0 };
        return;
    }
    // A plane: on the ground and slow, a straight run (its nose wheel steered), then into the air.
    let up = rotate(DVec3::Y, q);
    let rise = pts[p.next as usize][1] - centre.y;
    let gamma = if vv > 1.0 { js_asin((-1f64).max(1f64.min(velocity.y / vv))) } else { 0.0 };
    let bank = js_atan2(-right.y, up.y);
    let roll_rate = spin.x * f.x + spin.y * f.y + spin.z * f.z;
    let pitch_rate = spin.x * right.x + spin.y * right.y + spin.z * right.z;
    c.brake = 0.0;
    c.throttle = clamp1(0.65 + 0.08 * (p.pace - vv), 0.0);
    if grounded && vv < 0.8 * p.pace {
        c.steer = clamp1(2.0 * alpha, -1.0);
        c.roll = 0.0;
        c.yaw = clamp1(2.0 * alpha, -1.0);
        c.pitch = if vv > 0.6 * p.pace { 0.6 } else { 0.0 };
        c.throttle = 1.0;
        return;
    }
    c.steer = 0.0;
    // Bank towards the point (45° at most), its altitude by its climb (−12° to +14°), more lift in a bank.
    let bank_wanted = (-0.78f64).max(0.78f64.min(1.2 * alpha));
    let climb = (-0.2f64).max(0.25f64.min(0.04 * rise));
    c.roll = clamp1(1.6 * (bank_wanted - bank) - 0.6 * roll_rate, -1.0);
    c.pitch = clamp1(2.5 * (climb - gamma) + 0.4 * (1.0 / 0.5f64.max(js_cos(bank)) - 1.0) - 0.8 * pitch_rate, -1.0);
    c.yaw = clamp1(0.4 * alpha, -1.0);
}

/// The pose of a wheel's part (its corner and rotation, world) from its chassis' pose: the wheel's centre at the end of its suspension
/// (`length` under `at`), turned by its steering about the chassis' up, spun about its axle. `dims` in voxels.
pub fn wheel_pose(position: DVec3, rotation: DQuat, w: &WheelSpec, s: &WheelState, dims: DVec3) -> (DVec3, DQuat) {
    let at = DVec3::from_array(w.at);
    let local = match s.pushed {
        Some(p) => DVec3::new(at.x + p.x, at.y + p.y - s.length, at.z + p.z),
        None => DVec3::new(at.x, at.y - s.length, at.z),
    };
    let centre = rotate(local, rotation);
    let roll = about(DVec3::X, s.spin);
    let turn = if s.camber != 0.0 { multiply_q(about(DVec3::Z, s.camber), roll) } else { roll };
    let q = multiply_q(rotation, multiply_q(about(DVec3::Y, s.steer), turn));
    let half = rotate(dims * 0.005, q);
    (position + centre - half, q)
}

/// A carried part's pose: its centre fixed on the chassis where it was built (`rest`, its offset in the chassis' frame and its
/// rotation), turned about its +z.
pub fn part_pose(position: DVec3, rotation: DQuat, rest: (DVec3, DQuat), angle: f64, dims: DVec3) -> (DVec3, DQuat) {
    let q = multiply_q(rotation, multiply_q(about(DVec3::Z, angle), rest.1));
    let centre = rotate(rest.0, rotation);
    let half = rotate(dims * 0.005, q);
    (position + centre - half, q)
}

/// A carried part's rest on its chassis (`rests`): its centre in the chassis' frame and its rotation, from both poses as built (`dims`
/// the part's, in voxels).
pub fn part_rest(position: DVec3, rotation: DQuat, part_position: DVec3, part_rotation: DQuat, dims: DVec3) -> (DVec3, DQuat) {
    let inv = inverse_q(rotation);
    (rotate(part_position + rotate(dims * 0.005, part_rotation) - position, inv), multiply_q(inv, part_rotation))
}

/// Friction of a tyre on a ground (its top cell's matter, by the entry's matter).
#[derive(Debug, Clone)]
pub struct GripTable(pub [f64; 256]);

impl GripTable {
    pub fn from_palette(palette: &Palette) -> Self {
        let grip = |id: &str| match id {
            "snow" => 0.35,
            "packed-snow" => 0.3,
            "sand" => 0.55,
            "gravel" => 0.6,
            "soil" => 0.65,
            "grass" => 0.6,
            "stone" => 0.85,
            "limestone" => 0.8,
            "concrete" => 0.95,
            _ => 0.8,
        };
        let mut t = [0.8; 256];
        for (m, g) in t.iter_mut().enumerate() {
            if let Some(e) = palette.material(m as u8) {
                let id = palette.material(e.matter).map_or(e.id.as_str(), |x| x.id.as_str());
                *g = grip(id);
            }
        }
        Self(t)
    }
    #[inline]
    pub fn of(&self, m: u8) -> f64 {
        self.0[m as usize]
    }
}

/// A tracked vehicle's drive: each side's share of the engine (left, right) from the throttle and the steering.
pub fn track_drive(c: &VehicleControls) -> [f64; 2] {
    let clamp = |x: f64| (-1f64).max(1f64.min(x));
    [clamp(c.throttle + c.steer), clamp(c.throttle - c.steer)]
}

/// The speeds a tank's drive holds its tracks at (m/s; left, right): from the throttle up to its top speed (half of it backwards),
/// from the steering a turn of `turn` rad/s on the spot, half of it at top speed.
pub fn track_speeds(c: &VehicleControls, top: f64, half: f64, speed: f64, turn: f64) -> [f64; 2] {
    let ahead = c.throttle * if c.throttle >= 0.0 { top } else { top / 2.0 };
    let rate = c.steer * turn * (1.0 - 0.5 * 1f64.min(speed.abs() / top));
    let left = ahead + rate * half;
    let right = ahead - rate * half;
    let over = left.max(right) - top;
    let under = -top / 2.0 - left.min(right);
    let shift = if over > 0.0 { -over } else if under > 0.0 { under } else { 0.0 };
    [left + shift, right + shift]
}

/// A plane's aerodynamic force and torque (N, N·m, in the chassis' frame) for its velocity and spin in that frame (m/s, rad/s), its
/// controls and the air's density (kg/m³), and its incidence. Nothing under 1 m/s.
pub fn aero(spec: &VehicleSpec, v: DVec3, w: DVec3, c: &VehicleControls, rho: f64) -> (DVec3, DVec3, f64) {
    let Some(wing) = spec.wing else { return (DVec3::ZERO, DVec3::ZERO, 0.0) };
    let vv = hypot3(v.x, v.y, v.z);
    if vv < 1.0 {
        return (DVec3::ZERO, DVec3::ZERO, 0.0);
    }
    let s = wing.area;
    let b = wing.span;
    let chord = wing.chord.unwrap_or(s / b);
    let slope = wing.slope.unwrap_or(5.0);
    let zero = wing.zero.unwrap_or(0.25);
    let stall = (wing.stall.unwrap_or(15.0) * std::f64::consts::PI) / 180.0;
    let q = 0.5 * rho * vv * vv;
    // (the right is −x: speeds along the axes of the chassis)
    let (forward, up, right) = (v.z, v.y, -v.x);
    let alpha = js_atan2(-up, 1e-6f64.max(forward));
    let beta = js_atan2(right, 1e-6f64.max(hypot2(forward, up)));
    // Lift: linear to the stall, then down to 60 % of it over the next 10°.
    let a = alpha.abs();
    let linear = zero + slope * alpha;
    let cl = if a <= stall { linear } else { (zero + slope * stall * sign(alpha)) * 0.6f64.max(1.0 - (0.4 * (a - stall)) / 0.17) };
    let cd = wing.drag.unwrap_or(0.03) + wing.induced.unwrap_or(0.05) * cl * cl + 0.8 * 0f64.max(a - stall);
    let flow = normalize(v);
    let sym = normalize(DVec3::new(0.0, v.y, v.z));
    let lift = DVec3::new(0.0, sym.z, -sym.y);
    let side_force = q * s * 0.3 * -1.2 * beta;
    let mut force = DVec3::new(
        q * s * (cl * lift.x - cd * flow.x),
        q * s * (cl * lift.y - cd * flow.y),
        q * s * (cl * lift.z - cd * flow.z),
    );
    force.x += -side_force;
    // Moments (body rates: p roll about +z, q pitch about −x i.e. nose up > 0, r yaw about +y).
    let auth = spec.controls.unwrap_or_default();
    let (p, qr, r) = (w.z, -w.x, w.y);
    let cm = -0.9 * (alpha - 0.03) + auth.pitch.unwrap_or(0.3) * c.pitch - (12.0 * qr * chord) / (2.0 * vv);
    let cr = auth.roll.unwrap_or(0.06) * c.roll - (0.5 * p * b) / (2.0 * vv) - 0.08 * beta;
    let cn = -auth.yaw.unwrap_or(0.06) * c.yaw - 0.12 * beta - (0.15 * r * b) / (2.0 * vv);
    // (nose up: about −x; right wing down: about +z; nose right: about −y)
    let torque = DVec3::new(-q * s * chord * cm, q * s * b * cn, q * s * b * cr);
    (force, torque, alpha)
}

/// Who a vehicle's stamp of a step belongs to ([`Vehicle::pressed`]): its wheels, and its track (−1: none).
#[derive(Debug, Clone)]
pub struct StampOwner {
    pub wheels: Vec<usize>,
    pub track: i32,
}

/// What a vehicle's wheels read of the world before the step: the terrain (its voxels, by a [`GroundProbe`]), the imprints and grips
/// of its matters.
pub struct WheelGround<'a, G: PrintGround> {
    pub terrain: Option<&'a G>,
    pub probe: &'a mut GroundProbe,
    pub table: &'a ImprintTable,
    pub grips: &'a GripTable,
}

impl Vehicle {
    pub fn new(id: ObjectId, body: RigidBodyHandle, spec: VehicleSpec) -> Self {
        let rest = spec.suspension.and_then(|s| s.rest).unwrap_or(0.3);
        let wheels = spec.wheels.iter().map(|_| WheelState { length: rest, ..Default::default() }).collect();
        Self {
            id,
            body,
            spec,
            controls: VehicleControls::default(),
            wheels,
            tracks: Default::default(),
            spin: 0.0,
            speed: 0.0,
            plough: 0.0,
            pilot: None,
            before: None,
            held: None,
            hull_crash: None,
            last_crash_tick: None,
            wrecked: false,
            riders: Vec::new(),
            parts: Vec::new(),
        }
    }

    /// `vehicle/v1`: the controls given set, clamped; an autopilot set or taken off.
    pub fn command(&mut self, c: &VehicleCommand) -> Result<(), String> {
        let ctl = &mut self.controls;
        for (x, slot, lo) in [
            (c.throttle, &mut ctl.throttle, -1.0),
            (c.steer, &mut ctl.steer, -1.0),
            (c.pitch, &mut ctl.pitch, -1.0),
            (c.roll, &mut ctl.roll, -1.0),
            (c.yaw, &mut ctl.yaw, -1.0),
            (c.brake, &mut ctl.brake, 0.0),
        ] {
            if let Some(x) = x {
                if !x.is_finite() {
                    return Err("a control is a number".into());
                }
                *slot = clamp1(x, lo);
            }
        }
        if let Some(pace) = c.pace {
            if !(pace > 0.0 && pace <= 400.0) {
                return Err("pace in m/s (0 to 400)".into());
            }
        }
        let plane = self.spec.kind == VehicleKind::Plane;
        match &c.path {
            Some(None) => {
                if self.pilot.is_some() {
                    self.controls = VehicleControls { brake: if plane { 0.0 } else { 1.0 }, ..Default::default() };
                }
                self.pilot = None;
            }
            Some(Some(path)) => {
                let dims = if plane { 3 } else { 2 };
                if path.len() < 2 || path.len() > 4096 || path.iter().any(|p| p.len() != dims || p.iter().any(|x| !x.is_finite())) {
                    return Err(format!("path [[{}]…] in metres, 2 to 4 096 points", if plane { "x, y, z" } else { "x, z" }));
                }
                let pace = c.pace.or(self.pilot.as_ref().map(|p| p.pace)).unwrap_or(if plane { 50.0 } else { 8.0 });
                self.pilot = Some(Pilot { path: resample(path, if plane { 10.0 } else { 1.0 }), next: -1, pace });
            }
            None => {
                if let (Some(pace), Some(p)) = (c.pace, self.pilot.as_mut()) {
                    p.pace = pace;
                }
            }
        }
        Ok(())
    }

    /// Before the step (the adapter's `before`, its wheels and air): an autopilot's controls, each wheel's suspension and tyre on the
    /// ground, the engine, the brakes; a plane's thrust and air. `position`, `rotation`, `dims`: the object's pose (its corner) and
    /// size (voxels); `other(wheel, hard, up, reach)`: what a ray from a wheel's hard point along the chassis' down meets besides the terrain
    /// (a body's collider, a static object's voxels), each its distance. Returns whether it ran (a body asleep and left alone stays
    /// so).
    #[allow(clippy::too_many_arguments)]
    pub fn wheels_before<B: ChassisBody, G: PrintGround>(
        &mut self,
        body: &mut B,
        position: DVec3,
        rotation: DQuat,
        dims: DVec3,
        dt: f64,
        world: &mut WheelGround<'_, G>,
        mut other: impl FnMut(usize, DVec3, DVec3, f64) -> [Option<f64>; 2],
    ) -> bool {
        let q = rotation;
        // (an autopilot sets the controls first)
        if let Some(p) = self.pilot.as_mut() {
            let grounded = self.wheels.iter().any(|w| w.contact);
            pilot_controls(&self.spec, &mut self.controls, p, position + rotate(dims * 0.005, q), q, body.linvel(), body.angvel(), grounded);
        }
        let plane = self.spec.kind == VehicleKind::Plane;
        // (a wreck drives no more: braked on what wheels it has)
        if self.wrecked && !plane {
            self.controls.throttle = 0.0;
            self.controls.brake = 1.0;
        }
        let ctl = self.controls;
        let idle = ctl.throttle == 0.0 && ctl.steer == 0.0 && ctl.pitch == 0.0 && ctl.roll == 0.0 && ctl.yaw == 0.0;
        let spec = &self.spec;
        let up = rotate(DVec3::Y, q);
        let forward = rotate(DVec3::Z, q);
        let velocity = body.linvel();
        let speed = velocity.dot(forward);
        let m = body.mass();
        let n = spec.wheels.len();
        let s0 = spec.suspension.unwrap_or_default();
        let rest = s0.rest.unwrap_or(0.3);
        let travel = s0.travel.unwrap_or(0.2);
        let stiffness = s0.stiffness.unwrap_or(30.0);
        let k = stiffness * m;
        let damping = 2.0 * s0.damping.unwrap_or(0.35) * m * (stiffness / 1f64.max(n as f64)).sqrt();
        let most = (6.0 * m * 9.81) / 1f64.max(n as f64);
        let engine = spec.engine.unwrap_or_default();
        let top = engine.speed.unwrap_or(30.0);
        let force = engine.force.unwrap_or(0.0);
        let driven = match spec.wheels.iter().filter(|w| w.drives()).count() {
            0 => 1.0,
            k => k as f64,
        };
        let braked = match spec.wheels.iter().filter(|w| w.brakes()).count() {
            0 => 1.0,
            k => k as f64,
        };
        let tracks = spec.kind == VehicleKind::Tracks;
        // (a tracked vehicle's drive: the speed each side holds)
        let held = tracks.then(|| {
            let (lo, hi) = spec.wheels.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), w| (lo.min(w.at[0]), hi.max(w.at[0])));
            track_speeds(&ctl, top, hi / 2.0 - lo / 2.0, speed, 0.8)
        });
        let sides = tracks.then(|| track_drive(&ctl));
        let com = body.com();
        // (each wheel's share of the chassis against its tyre's slip)
        let share = m / 1f64.max(n as f64);
        self.speed = speed;
        // (asleep and left alone: it sleeps on its springs, nothing pushes it)
        if body.is_sleeping() {
            if idle {
                return false;
            }
            body.wake_up();
        }
        // (the springs are forces, integrated with gravity in the step)
        body.reset_forces();
        let steer_lock = (spec.steer.unwrap_or(30.0) * std::f64::consts::PI) / 180.0;
        for (i, w) in spec.wheels.iter().enumerate() {
            let s = &mut self.wheels[i];
            if s.lost {
                s.contact = false;
                s.load = 0.0;
                s.point = None;
                continue;
            }
            let r = w.radius;
            let at = DVec3::from_array(w.at);
            let hard = position + rotate(s.pushed.map_or(at, |p| at + p), q);
            let steer = (if w.steers() { -ctl.steer * steer_lock } else { 0.0 }) + s.toe;
            let f = rotate(DVec3::new(js_sin(steer), 0.0, js_cos(steer)), q);
            let reach = rest + travel + r + 0.3;
            s.steer = steer;
            // The ground: the highest support under the wheel's arc, in the voxels; anything else under it by a ray. Fresh ground ahead
            // of what it pressed is read as it will press it (lower by its sinkage there).
            let mut bottom = f64::NEG_INFINITY;
            let mut matter = 0u8;
            // (where on its arc it rests: under its centre, or on the lip of a rut ahead or behind)
            let mut rests = 0.0;
            // (only ahead of it in the way it rolls)
            let rolling = sign(body.velocity_at(hard).dot(f)) * if speed.abs() > 0.2 { 1.0 } else { 0.0 };
            let (from, from_length) = (s.from, s.from_length);
            let width = w.width;
            // (`load`: the load the ground feels, as it is when the support is read)
            let support = |world: &mut WheelGround<'_, G>, x: f64, z: f64, load: f64| -> Option<f64> {
                let terrain = world.terrain?;
                let h = world.probe.smooth(terrain, x, hard.y, z, reach);
                let mm = world.probe.matter;
                let h = h?;
                if rolling == 0.0 || !world.table.imprints(mm) {
                    return Some(h);
                }
                let pressed = from.is_some_and(|fr| ((x - fr.x) * f.x + (z - fr.z) * f.z) * rolling <= from_length / 2.0);
                // (each matter as this wheel presses it: fresh snow sinks, packed snow holds)
                Some(if pressed { h } else { h - world.table.wheel_contact(mm, load, r, width, 0.05f64.max(0.25 * r)).z })
            };
            if world.terrain.is_some() {
                for a in ARC {
                    let u = a * r;
                    let Some(h) = support(world, hard.x + f.x * u, hard.z + f.z * u, s.ground) else { continue };
                    let b = h - (r - (r * r - u * u).sqrt());
                    if b > bottom + 1e-4 {
                        bottom = b;
                        matter = world.probe.matter;
                        rests = u;
                    }
                }
            }
            for t in other(i, hard, up, reach).into_iter().flatten() {
                if hard.y - up.y * t > bottom {
                    bottom = hard.y - up.y * t;
                    matter = 0;
                }
            }
            // Its suspension along the chassis' up: out of reach, the wheel hangs free.
            let length = if bottom == f64::NEG_INFINITY { f64::INFINITY } else { (hard.y - bottom) / 0.3f64.max(up.y) - r };
            if length > rest + travel {
                s.contact = false;
                s.load = 0.0;
                s.ground += -s.ground * 1f64.min(dt / 0.15);
                s.length = rest + travel;
                continue;
            }
            // (the damper on the chassis' speed at its point, along its up)
            let l = length.max(0.0);
            let closing = -body.velocity_at(hard).dot(up);
            let spring = most.min(0f64.max(k * (rest - l) + damping * closing));
            s.contact = true;
            s.length = l;
            s.load = spring;
            // (the load the ground feels, eased over 0.15 s)
            s.ground += (spring - s.ground) * 1f64.min(dt / 0.15);
            s.matter = matter;
            let point = hard + up * -(l + r);
            s.point = Some(point);
            // The spring pushes along the ground's normal: from the lip it rests on towards its axle, or the ground's slope under its
            // centre (never steeper than 45°).
            let mut normal = DVec3::Y;
            if rests != 0.0 {
                normal = normalize(DVec3::new(-f.x * rests, (r * r - rests * rests).sqrt(), -f.z * rests));
            } else if world.terrain.is_some() && matter != 0 {
                let ha = support(world, point.x + f.x * r * 0.5, point.z + f.z * r * 0.5, s.ground);
                let hb = support(world, point.x - f.x * r * 0.5, point.z - f.z * r * 0.5, s.ground);
                if let (Some(ha), Some(hb)) = (ha, hb) {
                    let slope = (-1f64).max(1f64.min((ha - hb) / r));
                    normal = normalize(DVec3::new(-f.x * slope, 1.0, -f.z * slope));
                }
            }
            body.add_force_at_point(normal * spring, point);
            // The tyre: driven, braked, held sideways, within its friction ellipse (μ of the ground times its load).
            let fg = normalize(f - normal * f.dot(normal));
            let sg = normalize(DVec3::new(
                normal.y * fg.z - normal.z * fg.y,
                normal.z * fg.x - normal.x * fg.z,
                normal.x * fg.y - normal.y * fg.x,
            ));
            let vp = body.velocity_at(point);
            let along = vp.dot(fg);
            let across = vp.dot(sg);
            let held1 = held.map_or(0.0, |h| h[w.track()]);
            let left0 = held.is_none() || (ctl.throttle == 0.0 && ctl.steer == 0.0);
            let drive = if held.is_some() {
                if left0 {
                    0.0
                } else if held1 < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            } else if let Some(sd) = sides {
                sd[w.track()]
            } else {
                ctl.throttle
            };
            let fade = if drive * speed > 0.0 { 0f64.max(1.0 - speed.abs() / if drive > 0.0 { top } else { top / 2.0 }) } else { 1.0 };
            let mut jl = if w.drives() && !plane { ((drive * force * fade) / driven) * dt } else { 0.0 };
            // (its share of the engine, more for a turn, less to hold it back when nothing is pressed, towards the speed its side holds)
            if held.is_some() && w.drives() {
                let most2 = ((force * if ctl.steer != 0.0 { TRACK_TURN } else if left0 { ENGINE_BRAKE } else { 1.0 }) / driven) * dt;
                jl = (-most2).max(most2.min((held1 - along) * share * 0.2));
            }
            // (brakes, the compaction of the ground it presses, a little rolling drag when nothing drives it: against its motion,
            // never past it)
            let brake = (if w.brakes() { (ctl.brake * spec.brake.unwrap_or(0.8 * m * 9.81)) / braked } else { 0.0 })
                + s.resist
                + if jl == 0.0 && !plane { (0.03 * m * 9.81) / n as f64 } else { 0.0 };
            let stop = along.abs() * share;
            jl -= sign(along) * stop.min(brake * dt);
            // What pushes it along and across in this step, its spring's lean and its share of the weight on a slope: held still
            // against them (static friction).
            let push_along = (spring * normal.dot(fg) - share * 9.81 * fg.y) * dt;
            let push_across = (spring * normal.dot(sg) - share * 9.81 * sg.y) * dt;
            // (left alone and nearly still: held as by its parking brake, within its grip)
            if drive == 0.0 && along.abs() < 0.5 && (!plane || ctl.throttle <= 0.0) {
                jl = -along * share - push_along;
            }
            let holding = drive == 0.0 && along.abs() < 0.5 && across.abs() < 0.5;
            let mut js = -(across * share + push_across) * if holding { 1.0 } else { spec.side_grip.unwrap_or(0.9) };
            // (within an ellipse of friction: across, a share `slip` of the grip)
            let grip = spec.grip.unwrap_or(1.0) * world.grips.of(matter) * spring * dt;
            let lateral = grip * spec.slip.unwrap_or(if tracks { 0.45 } else { 1.0 });
            let j = hypot2(jl / grip, js / lateral);
            // (a track's friction along its own slip against the ground: its speed held against the ground's, and sideways)
            if held.is_some() && !holding && w.drives() {
                let a = (held1 - along).abs();
                let b = across.abs();
                let l2 = 0.2f64.max(hypot2(a, b));
                let ml = (grip * a) / l2;
                let ms = (lateral * b) / l2;
                jl = (-ml).max(ml.min(jl));
                js = (-ms).max(ms.min(js));
            } else if j > 1.0 {
                jl /= j;
                js /= j;
            }
            // (the side impulse lifted towards the centre of mass: applied at the ground, it rolled the car over in a turn)
            let lift = (com - point).dot(up) * 0.8;
            let side = point + up * lift;
            if holding {
                body.add_force_at_point(fg * (jl / dt), point);
                body.add_force_at_point(sg * (js / dt), side);
            } else {
                body.apply_impulse_at_point(fg * jl, point);
                body.apply_impulse_at_point(sg * js, side);
            }
            // Its spin, for its part: rolling with the ground, or spinning when its engine slips.
            let turn = if jl.abs() >= grip * 0.99 && drive != 0.0 { sign(drive) * along.abs().max(3.0) } else { along };
            s.spin += (turn * dt) / r;
        }
        // A plane: its engine's thrust and the air on it.
        if plane {
            let thrust = ctl.throttle.max(0.0) * spec.thrust.unwrap_or(0.0);
            let inv = inverse_q(q);
            let (af, at, _) = aero(spec, rotate(velocity, inv), rotate(body.angvel(), inv), &ctl, 1.225);
            body.apply_impulse((forward * thrust + rotate(af, q)) * dt);
            body.apply_torque_impulse(rotate(at, q) * dt);
        }
        // (the engine's turn: idling, then with the throttle)
        self.spin += 0.15f64.max(ctl.throttle.abs()) * dt;
        self.before = Some(body.linvel());
        true
    }

    /// Chassis-to-terrain voxel contacts (`adapters/rapier/vehicles.ts:hull` & `hullContacts`).
    ///
    /// Vehicle chassis colliders skip terrain columns in Rapier and `VoxelContacts` so wheel
    /// suspension drives cleanly over ruts; this solver tests every chassis cuboid's corners (and
    /// long-edge bottom midpoints) against the terrain voxels, resolves penetration and friction
    /// using the body's world inverse inertia tensor, catches high-speed landings/dives
    /// predictively before embedding, and records ground [`CrashEvent`]s above [`CRASH_SPEED`].
    pub fn hull_before<G: PrintGround>(
        &mut self,
        rb: &mut rapier3d::prelude::RigidBody,
        origin: &FloatingOrigin,
        colliders: &rapier3d::prelude::ColliderSet,
        dt: f64,
        tick: u64,
        world: &mut WheelGround<'_, G>,
    ) {
        self.hull_crash = None;
        self.held = None;
        if !rb.is_dynamic() || rb.is_sleeping() || dt <= 0.0 {
            return;
        }
        let Some(terrain) = world.terrain else { return };

        let com = origin.rapier_to_world(rb.center_of_mass());
        let lv = rb.linvel();
        let av = rb.angvel();
        let lin = DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64);
        let ang = DVec3::new(av.x as f64, av.y as f64, av.z as f64);

        struct HullPoint {
            p: DVec3,
            depth: f64,
            matter: u8,
            n: Option<DVec3>,
            predictive: bool,
        }

        let mut points: Vec<HullPoint> = Vec::new();
        let mut max_depth = 0.0f64;

        for &ch in rb.colliders() {
            let Some(col) = colliders.get(ch) else { continue };
            if col.is_sensor() {
                continue;
            }
            let Some(cuboid) = col.shape().as_cuboid() else { continue };
            let he = cuboid.half_extents;
            let (hx, hy, hz) = (he.x as f64, he.y as f64, he.z as f64);
            let pose = col.position();
            let center = origin.rapier_to_world(pose.translation);
            let r = pose.rotation;
            let q = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);

            // Fast reject when the box (plus 1 step of fall) is clearly far above pristine terrain.
            let ey = (2.0 * (q.x * q.y + q.w * q.z)).abs() * hx
                + (1.0 - 2.0 * (q.x * q.x + q.z * q.z)).abs() * hy
                + (2.0 * (q.y * q.z - q.w * q.x)).abs() * hz;
            let box_bottom = center.y - ey + lin.y.min(0.0) * dt;
            if let Some(surf) = terrain.surface_at(center.x, center.z) {
                if box_bottom > surf + 8.0 && terrain.column(((center.x - terrain.origin().x) * 100.0).floor() as i32 >> 6, ((center.z - terrain.origin().z) * 100.0).floor() as i32 >> 6).is_none() {
                    continue;
                }
            }

            // 8 box corners, plus bottom-face midpoints for wide/long boxes (wings, long chassis).
            let mut local_pts = [DVec3::ZERO; 13];
            let mut n_pts = 0usize;
            for k in 0..8 {
                local_pts[n_pts] = DVec3::new(
                    if k & 1 != 0 { hx } else { -hx },
                    if k & 2 != 0 { hy } else { -hy },
                    if k & 4 != 0 { hz } else { -hz },
                );
                n_pts += 1;
            }
            if hx > 0.5 || hz > 0.5 {
                local_pts[n_pts] = DVec3::new(0.0, -hy, 0.0);
                n_pts += 1;
                if hz > 0.5 {
                    local_pts[n_pts] = DVec3::new(-hx, -hy, 0.0);
                    local_pts[n_pts + 1] = DVec3::new(hx, -hy, 0.0);
                    n_pts += 2;
                }
                if hx > 0.5 {
                    local_pts[n_pts] = DVec3::new(0.0, -hy, -hz);
                    local_pts[n_pts + 1] = DVec3::new(0.0, -hy, hz);
                    n_pts += 2;
                }
            }

            for &lp in &local_pts[..n_pts] {
                let p = center + rotate(lp, q);
                let u = lin + ang.cross(p - com);
                let g0 = world.probe.height(terrain, p.x, p.y + 0.3, p.z, 0.6);
                if let Some(mut g) = g0 {
                    if p.y < g {
                        let matter = world.probe.matter;
                        if g >= p.y + 0.29 {
                            if let Some(higher) = world.probe.height(terrain, p.x, p.y + HULL_REACH, p.z, HULL_REACH + 0.3) {
                                g = higher;
                            }
                        }
                        let depth = g - p.y;
                        max_depth = max_depth.max(depth);
                        let mut n = None;
                        if depth > 0.1 {
                            let reach = 1.2 + depth;
                            let ha = world.probe.height(terrain, p.x - 0.15, g + 0.6, p.z, reach).unwrap_or(g);
                            let hb = world.probe.height(terrain, p.x + 0.15, g + 0.6, p.z, reach).unwrap_or(g);
                            let hc = world.probe.height(terrain, p.x, g + 0.6, p.z - 0.15, reach).unwrap_or(g);
                            let hd = world.probe.height(terrain, p.x, g + 0.6, p.z + 0.15, reach).unwrap_or(g);
                            let m = normalize(DVec3::new(ha - hb, 0.3, hc - hd));
                            if m.y < HULL_STEEP {
                                n = Some(m);
                            }
                        }
                        points.push(HullPoint { p, depth, matter, n, predictive: false });
                        continue;
                    }
                }
                // Predictive catch for fast descents (springboard landings, plane dives) so the hull
                // never clips visually into terrain for a step before being pushed back out.
                if u.y < -2.0 {
                    let next = p + u * dt;
                    let drop = (-u.y * dt).max(0.05);
                    if let Some(gn) = world.probe.height(terrain, next.x, p.y + 0.3, next.z, drop + 0.6) {
                        if next.y < gn {
                            let matter = world.probe.matter;
                            let gap = (p.y - gn).max(0.0);
                            let want_depth = (gn - next.y).min(0.08);
                            points.push(HullPoint { p, depth: if gap < 0.02 { want_depth } else { 0.0 }, matter, n: None, predictive: true });
                        }
                    }
                }
            }
        }

        if points.is_empty() {
            return;
        }

        let mass = (rb.mass() as f64).max(1e-6);
        let im = 1.0 / mass;

        // Detect high-speed ground crash before resolving velocities.
        if self.last_crash_tick.is_none_or(|last| tick.saturating_sub(last) >= CRASH_EVERY) {
            let mut best: Option<(f64, DVec3, DVec3)> = None;
            for pt in &points {
                let u = lin + ang.cross(pt.p - com);
                let speed = if let Some(n) = pt.n { -u.dot(n) } else { -u.y };
                if speed < CRASH_SPEED || best.is_some_and(|b| speed <= b.0) {
                    continue;
                }
                let ha = world.probe.height(terrain, pt.p.x - 0.15, pt.p.y + 0.6, pt.p.z, 1.2).unwrap_or(pt.p.y);
                let hb = world.probe.height(terrain, pt.p.x + 0.15, pt.p.y + 0.6, pt.p.z, 1.2).unwrap_or(pt.p.y);
                let hc = world.probe.height(terrain, pt.p.x, pt.p.y + 0.6, pt.p.z - 0.15, 1.2).unwrap_or(pt.p.y);
                let hd = world.probe.height(terrain, pt.p.x, pt.p.y + 0.6, pt.p.z + 0.15, 1.2).unwrap_or(pt.p.y);
                let n = normalize(DVec3::new(ha - hb, 0.3, hc - hd));
                let normal = if n.y >= 0.5 { n } else { DVec3::Y };
                best = Some((speed, pt.p, normal));
            }
            if let Some((speed, point, normal)) = best {
                self.last_crash_tick = Some(tick);
                self.hull_crash = Some(CrashEvent { vehicle_id: self.id, point, normal, speed, mass, other: None, ground: true });
            }
        }

        // World inverse inertia tensor (symmetric 3x3).
        let s = rb.mass_properties().effective_world_inv_inertia;
        let (a11, a12, a13) = (s.m11 as f64, s.m12 as f64, s.m13 as f64);
        let (a22, a23, a33) = (s.m22 as f64, s.m23 as f64, s.m33 as f64);

        let uf = rb.user_force();
        let ut = rb.user_torque();
        let (fx_u, fy_u, fz_u) = (uf.x as f64, uf.y as f64, uf.z as f64);
        let (tx_u, ty_u, tz_u) = (ut.x as f64, ut.y as f64, ut.z as f64);

        let vx0 = lin.x + fx_u * im * dt;
        let vy0 = lin.y + (fy_u * im - 9.81) * dt;
        let vz0 = lin.z + fz_u * im * dt;
        let wx0 = ang.x + (a11 * tx_u + a12 * ty_u + a13 * tz_u) * dt;
        let wy0 = ang.y + (a12 * tx_u + a22 * ty_u + a23 * tz_u) * dt;
        let wz0 = ang.z + (a13 * tx_u + a23 * ty_u + a33 * tz_u) * dt;

        let (mut vx, mut vy, mut vz) = (vx0, vy0, vz0);
        let (mut wx, mut wy, mut wz) = (wx0, wy0, wz0);
        let (mut lx, mut ly, mut lz) = (0.0f64, 0.0f64, 0.0f64);
        let mut hit = max_depth > 0.05;

        struct Cell {
            rx: f64,
            ry: f64,
            rz: f64,
            mx: f64,
            my: f64,
            mz: f64,
            want: f64,
            mu: f64,
            up: f64,
            fx: f64,
            fz: f64,
        }

        let mut cells: Vec<Cell> = Vec::with_capacity(points.len());
        for pt in &points {
            let rx = pt.p.x - com.x;
            let ry = pt.p.y - com.y;
            let rz = pt.p.z - com.z;
            let mx = 1.0 / (im + a22 * rz * rz - 2.0 * a23 * rz * ry + a33 * ry * ry).max(1e-12);
            let my = 1.0 / (im + a11 * rz * rz - 2.0 * a13 * rz * rx + a33 * rx * rx).max(1e-12);
            let mz = 1.0 / (im + a11 * ry * ry - 2.0 * a12 * ry * rx + a22 * rx * rx).max(1e-12);
            let want = if pt.predictive {
                0.0
            } else {
                (0.0f64.max(pt.depth.min(0.25) - HULL_SLOP) * 0.25) / dt
            };
            let mu = world.grips.of(pt.matter);
            if lin.y + ang.z * rx - ang.x * rz < -HULL_HIT {
                hit = true;
            }
            cells.push(Cell { rx, ry, rz, mx, my, mz, want, mu, up: 0.0, fx: 0.0, fz: 0.0 });
        }

        for _ in 0..HULL_PASSES {
            for c in &mut cells {
                let un = (c.up + c.my * (c.want - (vy + wz * c.rx - wx * c.rz))).max(0.0);
                let dn = un - c.up;
                let ax = -c.rz * dn;
                let az = c.rx * dn;
                vy += im * dn;
                wx += a11 * ax + a13 * az;
                wy += a12 * ax + a23 * az;
                wz += a13 * ax + a33 * az;
                c.up = un;

                let limit = c.mu * un;
                let mut fx = c.fx - c.mx * (vx + wy * c.rz - wz * c.ry);
                let mut fz = c.fz - c.mz * (vz + wx * c.ry - wy * c.rx);
                let f = hypot2(fx, fz);
                if f > limit {
                    let k = if f > 0.0 { limit / f } else { 0.0 };
                    fx *= k;
                    fz *= k;
                }
                let jx = fx - c.fx;
                let jz = fz - c.fz;
                let tx = c.ry * jz;
                let ty = c.rz * jx - c.rx * jz;
                let tz = -c.ry * jx;
                c.fx = fx;
                c.fz = fz;
                vx += im * jx;
                vz += im * jz;
                wx += a11 * tx + a12 * ty + a13 * tz;
                wy += a12 * tx + a22 * ty + a23 * tz;
                wz += a13 * tx + a23 * ty + a33 * tz;
                lx += ax + tx;
                ly += ty;
                lz += az + tz;
            }
        }

        // Steep slopes: stop velocity into the slope along its surface normal.
        for (pt, c) in points.iter().zip(&cells) {
            let Some(n) = pt.n else { continue };
            let un = (vx + wy * c.rz - wz * c.ry) * n.x
                + (vy + wz * c.rx - wx * c.rz) * n.y
                + (vz + wx * c.ry - wy * c.rx) * n.z;
            let want = (0.0f64.max(pt.depth.min(0.25) - HULL_SLOP) * 0.25) / dt;
            if un >= want {
                continue;
            }
            let cx = c.ry * n.z - c.rz * n.y;
            let cy = c.rz * n.x - c.rx * n.z;
            let cz = c.rx * n.y - c.ry * n.x;
            let ix = a11 * cx + a12 * cy + a13 * cz;
            let iy = a12 * cx + a22 * cy + a23 * cz;
            let iz = a13 * cx + a23 * cy + a33 * cz;
            let denom = (im + cx * ix + cy * iy + cz * iz).max(1e-12);
            let j = (want - un) / denom;
            if -un > HULL_HIT {
                hit = true;
            }
            vx += im * j * n.x;
            vy += im * j * n.y;
            vz += im * j * n.z;
            wx += j * ix;
            wy += j * iy;
            wz += j * iz;
            lx += j * cx;
            ly += j * cy;
            lz += j * cz;
        }

        let dv = DVec3::new(vx - vx0, vy - vy0, vz - vz0);
        let dw = DVec3::new(wx - wx0, wy - wy0, wz - wz0);
        if hit {
            rb.set_linvel(v32(lin + dv), true);
            rb.set_angvel(v32(ang + dw), true);
            // If a heavy landing or dive already embedded, lift out promptly so the chassis never clips underground.
            if max_depth > 0.03 {
                let lift = (max_depth - 0.01).min(0.25) as f32;
                let t = rb.translation();
                rb.set_translation(Vector::new(t.x, t.y + lift, t.z), true);
            }
        } else {
            let f_scale = mass / dt;
            rb.add_force(v32(dv * f_scale), false);
            rb.add_torque(v32(DVec3::new(lx / dt, ly / dt, lz / dt)), false);
            self.held = Some(dv);
        }
        // Keep `before` aligned with the post-hull velocity so `detect_vehicle_crashes` sees non-hull impacts accurately.
        let v_now = rb.linvel();
        let mut before = DVec3::new(v_now.x as f64, v_now.y as f64, v_now.z as f64);
        if let Some(h) = self.held {
            before += h;
        }
        self.before = Some(before);
    }

    /// After the step (the adapter's `after`): the ground to press under its wheels and its tracks every [`IMPRINT_EVERY`] steps (its
    /// `index` in the world's list staggers them), from the stamp each swept from. `rotation`, `velocity`: the object's after the
    /// step; `mass`: its own (scaled). Pushed into `stamps` with their owners.
    #[allow(clippy::too_many_arguments)]
    pub fn stamps_after(
        &mut self,
        tick: u64,
        index: usize,
        rotation: DQuat,
        velocity: DVec3,
        mass: f64,
        dt: f64,
        stamps: &mut Vec<Stamp>,
        owners: &mut Vec<StampOwner>,
    ) {
        let pressing = |j: usize| (tick + index as u64 + j as u64) % IMPRINT_EVERY == 0;
        let q = rotation;
        let spec = &self.spec;
        let mut side: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let weight = mass * 9.81;
        // (the way it can have gone since its last stamp)
        let reach = 1.5 * js_hypot(&[velocity.x, velocity.y, velocity.z]) * dt * IMPRINT_EVERY as f64;
        let nw = spec.wheels.len() as f64;
        for (i, w) in spec.wheels.iter().enumerate() {
            let s = &mut self.wheels[i];
            // (only the terrain is pressed: a wheel on a rock or on a crate leaves nothing)
            let Some(p) = s.point.filter(|_| s.contact && s.matter != 0) else {
                s.resist = 0.0;
                continue;
            };
            // (a stamp too far for the way since it, a wheel that flew: nothing pressed through the air)
            if s.from.is_some_and(|fr| hypot2(p.x - fr.x, p.z - fr.z) > 2.0 * w.radius + reach) {
                s.from = None;
            }
            if spec.kind == VehicleKind::Tracks {
                side[w.track()].push(i);
                continue;
            }
            if !pressing(i) {
                continue;
            }
            // (a slow wheel presses once it went PRESS_STEP from its last stamp)
            let gone = s.from.map(|fr| hypot2(p.x - fr.x, p.z - fr.z));
            if gone.is_some_and(|g| g < PRESS_STEP) {
                continue;
            }
            let f = rotate(DVec3::new(js_sin(s.steer), 0.0, js_cos(s.steer)), q);
            stamps.push(Stamp {
                at: p,
                heading: js_atan2(f.x, f.z),
                length: 0.05f64.max(0.25 * w.radius),
                width: w.width,
                load: s.ground.min((2.5 * weight) / nw),
                foot: None,
                radius: Some(w.radius),
                tread: Some(TreadKind::Tyre),
                rolled: Some(s.rolled + gone.unwrap_or(0.0)),
                from: s.from,
                from_length: (s.from_length != 0.0).then_some(s.from_length),
            });
            owners.push(StampOwner { wheels: vec![i], track: -1 });
        }
        // A track: one contact per side, the length of the track, the load of its wheels.
        if let (VehicleKind::Tracks, Some(track)) = (spec.kind, spec.track) {
            for (k, list) in side.iter().enumerate() {
                let t = &mut self.tracks[k];
                if list.is_empty() {
                    t.resist = 0.0;
                    continue;
                }
                if !pressing(k) {
                    continue;
                }
                let mut at = DVec3::ZERO;
                let mut load = 0.0;
                for &i in list {
                    let s = &self.wheels[i];
                    let p = s.point.unwrap_or_default();
                    at.x += p.x / list.len() as f64;
                    at.y += p.y / list.len() as f64;
                    at.z += p.z / list.len() as f64;
                    load += s.ground.min((2.5 * weight) / nw);
                }
                let f = rotate(DVec3::Z, q);
                if t.from.is_some_and(|fr| hypot2(at.x - fr.x, at.z - fr.z) > 1.0 + reach) {
                    t.from = None;
                }
                let gone = t.from.map(|fr| hypot2(at.x - fr.x, at.z - fr.z));
                if gone.is_some_and(|g| g < PRESS_STEP) {
                    continue;
                }
                stamps.push(Stamp {
                    at,
                    heading: js_atan2(f.x, f.z),
                    length: track.length,
                    width: track.width,
                    load,
                    foot: None,
                    radius: None,
                    tread: Some(TreadKind::Track),
                    rolled: Some(t.rolled + gone.unwrap_or(0.0)),
                    from: t.from,
                    from_length: (t.from_length != 0.0).then_some(t.from_length),
                });
                owners.push(StampOwner { wheels: list.clone(), track: k as i32 });
            }
        }
        // (its hull's corners in the snow: not yet, with the crashes)
        if pressing(0) {
            self.plough = 0.0;
        }
    }

    /// The results of its stamps of a step (`pressed`): each wheel's or track's resistance and the stamp it sweeps from next.
    pub fn pressed(&mut self, stamps: &[Stamp], owners: &[StampOwner], results: &[StampResult]) {
        for ((s0, o), r) in stamps.iter().zip(owners).zip(results) {
            for &i in &o.wheels {
                let s = &mut self.wheels[i];
                s.resist = if o.track < 0 { r.resist } else { r.resist / o.wheels.len() as f64 };
                if o.track < 0 && r.stamped {
                    s.rolled = s0.rolled.unwrap_or(s.rolled);
                    s.from = Some(s0.at);
                    s.from_length = r.length;
                }
            }
            if o.wheels.is_empty() && o.track < 0 {
                self.plough += r.resist;
            }
            if o.track >= 0 {
                let t = &mut self.tracks[o.track as usize];
                t.resist = r.resist;
                if r.stamped {
                    t.rolled = s0.rolled.unwrap_or(t.rolled);
                    t.from = Some(s0.at);
                    t.from_length = r.length;
                }
            }
        }
    }
}

/// A Rapier body as a vehicle's wheels read it and push it ([`ChassisBody`]), in world coordinates through the floating origin.
pub struct RapierChassis<'a> {
    pub rb: &'a mut rapier3d::prelude::RigidBody,
    pub origin: &'a FloatingOrigin,
}

#[inline]
fn v32(v: DVec3) -> Vector {
    Vector::new(v.x as f32, v.y as f32, v.z as f32)
}

impl ChassisBody for RapierChassis<'_> {
    fn mass(&self) -> f64 {
        self.rb.mass() as f64
    }
    fn com(&self) -> DVec3 {
        self.origin.rapier_to_world(self.rb.center_of_mass())
    }
    fn linvel(&self) -> DVec3 {
        let v = self.rb.linvel();
        DVec3::new(v.x as f64, v.y as f64, v.z as f64)
    }
    fn angvel(&self) -> DVec3 {
        let v = self.rb.angvel();
        DVec3::new(v.x as f64, v.y as f64, v.z as f64)
    }
    fn is_sleeping(&self) -> bool {
        self.rb.is_sleeping()
    }
    fn wake_up(&mut self) {
        self.rb.wake_up(true);
    }
    fn reset_forces(&mut self) {
        self.rb.reset_forces(false);
        self.rb.reset_torques(false);
    }
    fn add_force_at_point(&mut self, f: DVec3, p: DVec3) {
        self.rb.add_force_at_point(v32(f), self.origin.world_to_rapier(p), false);
    }
    fn apply_impulse_at_point(&mut self, j: DVec3, p: DVec3) {
        self.rb.apply_impulse_at_point(v32(j), self.origin.world_to_rapier(p), true);
    }
    fn apply_impulse(&mut self, j: DVec3) {
        self.rb.apply_impulse(v32(j), true);
    }
    fn apply_torque_impulse(&mut self, t: DVec3) {
        self.rb.apply_torque_impulse(v32(t), true);
    }
}

/// Detect high-speed vehicle crashes after the Rapier step (the port's own of Phase 3, not the oracle's `crashes`: with `crash.rs`).
pub fn detect_vehicle_crashes(vehicles: &mut [Vehicle], dt: f64, tick: u64, origin: &FloatingOrigin, bodies: &RigidBodySet) -> Vec<CrashEvent> {
    let mut events = Vec::new();
    for v in vehicles.iter_mut() {
        if let Some(ev) = v.hull_crash.take() {
            if ev.speed >= BEND_SPEED {
                if let Some(rb) = bodies.get(v.body) {
                    let r = rb.rotation();
                    let inv_rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64).conjugate();
                    let push_local = inv_rot * ev.normal;
                    let k = ((ev.speed - BEND_SPEED) / (WHEEL_LOSS - BEND_SPEED)).clamp(0.0, 1.0);
                    for (wi, ws) in v.wheels.iter_mut().enumerate() {
                        let at = DVec3::from_array(v.spec.wheels[wi].at);
                        let (toe, camber) = wheel_bend(at, push_local, k);
                        ws.toe += toe;
                        ws.camber += camber;
                        if ev.speed >= WHEEL_LOSS && at.dot(-push_local) > 0.2 {
                            ws.lost = true;
                        }
                    }
                    if ev.speed >= WHEEL_LOSS * 1.4 {
                        v.wrecked = true;
                    }
                }
            }
            events.push(ev);
            continue;
        }
        let Some(before) = v.before else { continue };
        if v.last_crash_tick.is_some_and(|last| tick.saturating_sub(last) < CRASH_EVERY) {
            continue;
        }
        let Some(rb) = bodies.get(v.body) else { continue };
        let lv = rb.linvel();
        let after = DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64);
        let dv = after - before - DVec3::new(0.0, -9.81 * dt, 0.0);
        let speed = dv.length();
        if speed >= CRASH_SPEED {
            v.last_crash_tick = Some(tick);
            let pos = origin.rapier_to_world(rb.center_of_mass());
            let normal = dv / speed;
            events.push(CrashEvent { vehicle_id: v.id, point: pos - normal * 0.5, normal, speed, mass: rb.mass() as f64, other: None, ground: false });
            // Bend or detach wheels on severe impacts.
            if speed >= BEND_SPEED {
                let r = rb.rotation();
                let inv_rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64).conjugate();
                let push_local = inv_rot * normal;
                let k = ((speed - BEND_SPEED) / (WHEEL_LOSS - BEND_SPEED)).clamp(0.0, 1.0);
                for (wi, ws) in v.wheels.iter_mut().enumerate() {
                    let at = DVec3::from_array(v.spec.wheels[wi].at);
                    let (toe, camber) = wheel_bend(at, push_local, k);
                    ws.toe += toe;
                    ws.camber += camber;
                    if speed >= WHEEL_LOSS && at.dot(-push_local) > 0.2 {
                        ws.lost = true;
                    }
                }
                if speed >= WHEEL_LOSS * 1.4 {
                    v.wrecked = true;
                }
            }
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_vehicle_reads_as_the_oracles_format() {
        let v: VehicleSpec = serde_json::from_str(
            r#"{"type":"tracks","mass":30000,"engine":{"force":120000,"speed":12},"brake":300000,"grip":1.4,"sideGrip":0.5,
            "suspension":{"rest":0.25,"travel":0.2,"stiffness":25,"damping":0.5},"track":{"length":4.8,"width":0.5},
            "wheels":[{"at":[0.25,0.617,1],"radius":0.4,"width":0.5,"side":1}],"parts":[{"id":"tank-track-right"}]}"#,
        )
        .unwrap();
        assert_eq!(v.kind, VehicleKind::Tracks);
        assert_eq!(v.side_grip, Some(0.5));
        assert_eq!(v.track, Some(TrackSpec { length: 4.8, width: 0.5 }));
        assert_eq!(v.wheels[0].track(), 1);
        assert!(v.wheels[0].drives() && v.wheels[0].brakes() && !v.wheels[0].steers());
    }

    #[test]
    fn a_tanks_held_speeds_turn_it_on_the_spot() {
        let c = VehicleControls { steer: 1.0, ..Default::default() };
        let [l, r] = track_speeds(&c, 12.0, 1.45, 0.0, 0.8);
        assert!(l > 0.0 && r < 0.0 && (l + r).abs() < 1e-12);
    }
}
