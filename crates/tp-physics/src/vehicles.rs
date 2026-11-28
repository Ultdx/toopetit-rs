//! Wheeled, tracked, winged, and buoyant vehicles with `rayon`-parallel wheel probes
//! (`vehicles.ts` + `adapters/rapier/vehicles.ts`, Phases 25 & 31).
//!
//! Frame convention matching the TS oracle: chassis faces `+Z`, up `+Y`, right `-X` (wheel axle
//! along `X`). Wheel suspension rays and hull probes query [`StaticMatter`] in parallel via
//! `rayon` (sequential fallback on `wasm32`) and apply impulses directly to in-process `rapier3d`.

use glam::{DQuat, DVec3};
use rapier3d::prelude::{RigidBodyHandle, RigidBodySet, Vector};
use serde::{Deserialize, Serialize};

use crate::floating_origin::FloatingOrigin;
use crate::imprint::{ImprintTable, Stamp, TreadKind};
use crate::static_matter::{ObjectId, StaticMatter};

/// Crash speed threshold into ground or obstacle (m/s).
pub const CRASH_SPEED: f64 = 7.0;
/// Minimum ticks between two crash events on the same vehicle.
pub const CRASH_EVERY: u64 = 20;
/// Energy scaling for crash craters in soft terrain.
pub const CRASH_ENERGY: f64 = 0.12;
/// Speed threshold (m/s) above which nearby wheels bend.
pub const BEND_SPEED: f64 = 4.0;
pub const BEND_REACH: f64 = 1.6;
pub const BEND_TOE: f64 = 0.26;
pub const BEND_CAMBER: f64 = 0.30;
/// Speed change (m/s) above which nearby wheels detach (`left_of`).
pub const WHEEL_LOSS_SPEED: f64 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VehicleKind {
    #[default]
    Wheels,
    Tracks,
    Plane,
    Boat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WheelSpec {
    pub at: [f64; 3],
    pub radius: f64,
    pub width: f64,
    #[serde(default)]
    pub steer: bool,
    #[serde(default = "default_true")]
    pub drive: bool,
    #[serde(default = "default_true")]
    pub brake: bool,
    #[serde(default)]
    pub part: Option<String>,
    #[serde(default)]
    pub side: i8,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuspensionSpec {
    #[serde(default = "default_rest")]
    pub rest: f64,
    #[serde(default = "default_travel")]
    pub travel: f64,
    #[serde(default = "default_stiff")]
    pub stiffness: f64,
    #[serde(default = "default_damp")]
    pub damping: f64,
}

fn default_rest() -> f64 { 0.30 }
fn default_travel() -> f64 { 0.18 }
fn default_stiff() -> f64 { 35.0 }
fn default_damp() -> f64 { 0.45 }

impl Default for SuspensionSpec {
    fn default() -> Self {
        Self {
            rest: 0.30,
            travel: 0.18,
            stiffness: 35.0,
            damping: 0.45,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingSpec {
    pub area: f64,
    pub span: f64,
    #[serde(default = "default_chord")]
    pub chord: f64,
    #[serde(default = "default_slope")]
    pub slope: f64,
    #[serde(default = "default_zero")]
    pub zero: f64,
    #[serde(default = "default_stall")]
    pub stall: f64,
    #[serde(default = "default_drag")]
    pub drag: f64,
    #[serde(default = "default_induced")]
    pub induced: f64,
}

fn default_chord() -> f64 { 1.5 }
fn default_slope() -> f64 { 4.8 }
fn default_zero() -> f64 { 0.25 }
fn default_stall() -> f64 { 16.0 }
fn default_drag() -> f64 { 0.04 }
fn default_induced() -> f64 { 0.85 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VehicleSpec {
    #[serde(default)]
    pub kind: VehicleKind,
    #[serde(default)]
    pub mass: Option<f64>,
    #[serde(default)]
    pub wheels: Vec<WheelSpec>,
    #[serde(default)]
    pub suspension: SuspensionSpec,
    #[serde(default = "default_engine_force")]
    pub engine_force: f64,
    #[serde(default = "default_top_speed")]
    pub top_speed: f64,
    #[serde(default = "default_brake")]
    pub brake_force: f64,
    #[serde(default = "default_steer_deg")]
    pub max_steer_deg: f64,
    #[serde(default = "default_grip")]
    pub grip: f64,
    #[serde(default = "default_side_grip")]
    pub side_grip: f64,
    #[serde(default)]
    pub wing: Option<WingSpec>,
    #[serde(default)]
    pub thrust: f64,
    #[serde(default)]
    pub control_authority: [f64; 3],
}

fn default_engine_force() -> f64 { 12_000.0 }
fn default_top_speed() -> f64 { 28.0 }
fn default_brake() -> f64 { 16_000.0 }
fn default_steer_deg() -> f64 { 32.0 }
fn default_grip() -> f64 { 1.1 }
fn default_side_grip() -> f64 { 1.0 }

impl Default for VehicleSpec {
    fn default() -> Self {
        Self {
            kind: VehicleKind::Wheels,
            mass: Some(1400.0),
            wheels: Vec::new(),
            suspension: SuspensionSpec::default(),
            engine_force: 12_000.0,
            top_speed: 28.0,
            brake_force: 16_000.0,
            max_steer_deg: 32.0,
            grip: 1.1,
            side_grip: 1.0,
            wing: None,
            thrust: 0.0,
            control_authority: [1.0, 1.0, 0.8],
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct VehicleControls {
    pub throttle: f64,
    pub brake: f64,
    pub steer: f64,
    pub pitch: f64,
    pub roll: f64,
    pub yaw: f64,
}

#[derive(Debug, Clone)]
pub struct Autopilot {
    pub path: Vec<DVec3>,
    pub next_idx: usize,
    pub pace: f64,
}

#[derive(Debug, Clone, Default)]
pub struct WheelState {
    pub steer: f64,
    pub spin: f64,
    pub length: f64,
    pub contact: bool,
    pub load: f64,
    pub point: Option<DVec3>,
    pub prev_stamp: Option<DVec3>,
    pub prev_length: f64,
    pub rolled: f64,
    pub matter: u8,
    pub resist: f64,
    pub toe: f64,
    pub camber: f64,
    pub pushed: DVec3,
    pub lost: bool,
}

#[derive(Debug, Clone)]
pub struct CrashEvent {
    pub vehicle_id: ObjectId,
    pub point: DVec3,
    pub normal: DVec3,
    pub speed: f64,
    pub mass: f64,
    pub other: Option<ObjectId>,
}

/// Wheel toe/camber bend caused by an off-center crash impulse (`vehicles.ts:wheelBend`).
#[inline]
pub fn wheel_bend(at: DVec3, push: DVec3, k: f64) -> (f64, f64) {
    let sign = |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
    let toe = sign(at.z * push.x - at.x * push.z) * BEND_TOE * k;
    let camber = sign(at.x * push.y - at.y * push.x) * BEND_CAMBER * k;
    (toe, camber)
}

/// Velocity-dependent crash restitution (`~0.3` low speed, `~0.15` at 15 m/s, `< 0.1` at 25 m/s).
#[inline]
pub fn crash_restitution(speed: f64) -> f64 {
    (0.5 * (-speed / 12.0).exp()).min(0.3)
}

/// Ground crater radius & vehicle dent radius from impact kinetic energy (Joules).
#[inline]
pub fn crash_marks(energy_j: f64) -> (f64, f64) {
    let k = (energy_j.max(0.0) / 1000.0).cbrt();
    let ground = (0.12 * k).clamp(0.2, 2.5);
    let dent = (0.055 * k).clamp(0.08, 1.2);
    (ground, dent)
}

/// Active runtime vehicle bound to a rigid chassis body.
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub id: ObjectId,
    pub body: RigidBodyHandle,
    pub spec: VehicleSpec,
    pub controls: VehicleControls,
    pub wheels: Vec<WheelState>,
    pub pilot: Option<Autopilot>,
    pub speed: f64,
    pub engine_spin: f64,
    pub last_vel: Option<DVec3>,
    pub last_crash_tick: u64,
    pub wrecked: bool,
    pub riders: Vec<(String, String)>,
}

impl Vehicle {
    pub fn new(id: ObjectId, body: RigidBodyHandle, spec: VehicleSpec) -> Self {
        let wheels = spec
            .wheels
            .iter()
            .map(|_| WheelState {
                length: spec.suspension.rest,
                ..Default::default()
            })
            .collect();
        Self {
            id,
            body,
            spec,
            controls: VehicleControls::default(),
            wheels,
            pilot: None,
            speed: 0.0,
            engine_spin: 0.0,
            last_vel: None,
            last_crash_tick: 0,
            wrecked: false,
            riders: Vec::new(),
        }
    }

    /// Advance autopilot waypoint steering & throttle if an [`Autopilot`] is active.
    pub fn update_autopilot(&mut self, pos: DVec3, rot: DQuat) {
        let Some(ref mut pilot) = self.pilot else {
            return;
        };
        if pilot.path.is_empty() {
            return;
        }
        let target = pilot.path[pilot.next_idx % pilot.path.len()];
        let to = target - pos;
        let dist = if self.spec.kind == VehicleKind::Plane {
            to.length()
        } else {
            to.x.hypot(to.z)
        };
        let reach = if self.spec.kind == VehicleKind::Plane { 18.0 } else { 3.5 };
        if dist < reach {
            pilot.next_idx = (pilot.next_idx + 1) % pilot.path.len();
        }
        let fwd = rot * DVec3::Z;
        let right = rot * DVec3::NEG_X;
        let desired_dir = DVec3::new(to.x, 0.0, to.z).normalize_or_zero();
        let steer_cross = fwd.x * desired_dir.z - fwd.z * desired_dir.x;
        let steer_dot = right.dot(desired_dir);
        let _ = steer_cross;
        self.controls.steer = (steer_dot * 2.5).clamp(-1.0, 1.0);
        let speed_err = pilot.pace - self.speed;
        self.controls.throttle = (speed_err * 0.4).clamp(-0.5, 1.0);
        self.controls.brake = if speed_err < -3.0 { (-speed_err * 0.2).clamp(0.0, 1.0) } else { 0.0 };
        if self.spec.kind == VehicleKind::Plane {
            let alt_err = target.y - pos.y;
            self.controls.pitch = (alt_err * 0.05).clamp(-0.6, 0.6);
            self.controls.roll = (steer_dot * 1.5).clamp(-0.7, 0.7);
            self.controls.yaw = (steer_dot * 0.5).clamp(-0.5, 0.5);
            self.controls.throttle = 0.85;
        }
    }
}

/// Snapshot of one vehicle for parallel wheel-ray probing.
struct VehicleProbeJob {
    idx: usize,
    id: ObjectId,
    pos: DVec3,
    rot: DQuat,
    com: DVec3,
    linvel: DVec3,
    angvel: DVec3,
    mass: f64,
    spec: VehicleSpec,
    controls: VehicleControls,
    prev_lengths: Vec<f64>,
    wheel_lost: Vec<bool>,
    wheel_toes: Vec<f64>,
    wheel_pushed: Vec<DVec3>,
    wrecked: bool,
}

/// Output impulses and updated wheel states computed in parallel for one vehicle.
struct VehicleProbeOut {
    idx: usize,
    total_impulse: DVec3,
    total_torque: DVec3,
    wheel_updates: Vec<(bool, f64, f64, Option<DVec3>, u8, f64, f64)>,
    speed: f64,
    stamps: Vec<Stamp>,
}

/// Step all active vehicles before the Rapier step: parallel wheel rays (`rayon` on native),
/// suspension/traction/aerodynamic forces, and imprint stamp collection.
pub fn step_vehicles_before(
    vehicles: &mut [Vehicle],
    dt: f64,
    statics: &StaticMatter,
    imprints: &ImprintTable,
    origin: &FloatingOrigin,
    bodies: &mut RigidBodySet,
) -> Vec<Stamp> {
    if vehicles.is_empty() || dt <= 0.0 {
        return Vec::new();
    }

    let mut jobs = Vec::with_capacity(vehicles.len());
    for (idx, v) in vehicles.iter_mut().enumerate() {
        let Some(rb) = bodies.get(v.body) else { continue };
        if !rb.is_dynamic() || !rb.is_enabled() {
            continue;
        }
        let pos = origin.rapier_to_world(rb.translation());
        let r = rb.rotation();
        let rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);
        let lv = rb.linvel();
        let av = rb.angvel();
        let linvel = DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64);
        let angvel = DVec3::new(av.x as f64, av.y as f64, av.z as f64);
        v.speed = linvel.dot(rot * DVec3::Z);
        v.update_autopilot(pos, rot);
        v.last_vel = Some(linvel);
        let com = origin.rapier_to_world(rb.center_of_mass());

        jobs.push(VehicleProbeJob {
            idx,
            id: v.id,
            pos,
            rot,
            com,
            linvel,
            angvel,
            mass: (rb.mass() as f64).max(1.0),
            spec: v.spec.clone(),
            controls: v.controls,
            prev_lengths: v.wheels.iter().map(|w| w.length).collect(),
            wheel_lost: v.wheels.iter().map(|w| w.lost).collect(),
            wheel_toes: v.wheels.iter().map(|w| w.toe).collect(),
            wheel_pushed: v.wheels.iter().map(|w| w.pushed).collect(),
            wrecked: v.wrecked,
        });
    }

    // Parallel wheel & aero force computation across all vehicles.
    let outs: Vec<VehicleProbeOut> = crate::par_map_slice(&jobs, |job| {
        eval_vehicle_job(job, dt, statics, imprints)
    });

    let mut all_stamps = Vec::new();
    for out in outs {
        let v = &mut vehicles[out.idx];
        v.speed = out.speed;
        v.engine_spin += v.controls.throttle * 20.0 * dt;
        for (wi, (contact, len, load, pt, matter, steer, resist)) in
            out.wheel_updates.into_iter().enumerate()
        {
            if let Some(ws) = v.wheels.get_mut(wi) {
                ws.contact = contact;
                ws.length = len;
                ws.load = load;
                ws.point = pt;
                ws.matter = matter;
                ws.steer = steer;
                ws.resist = resist;
                let r = v.spec.wheels[wi].radius.max(0.05);
                if contact {
                    let ds = v.speed * dt;
                    ws.spin += ds / r;
                    ws.rolled += ds.abs();
                }
            }
        }
        all_stamps.extend(out.stamps);

        if let Some(rb) = bodies.get_mut(v.body) {
            if out.total_impulse.length_squared() > 1e-12
                || out.total_torque.length_squared() > 1e-12
            {
                rb.apply_impulse(
                    Vector::new(
                        out.total_impulse.x as f32,
                        out.total_impulse.y as f32,
                        out.total_impulse.z as f32,
                    ),
                    true,
                );
                rb.apply_torque_impulse(
                    Vector::new(
                        out.total_torque.x as f32,
                        out.total_torque.y as f32,
                        out.total_torque.z as f32,
                    ),
                    true,
                );
            }
        }
    }
    all_stamps
}

fn eval_vehicle_job(
    job: &VehicleProbeJob,
    dt: f64,
    statics: &StaticMatter,
    imprints: &ImprintTable,
) -> VehicleProbeOut {
    let mut cur = statics.cursor();
    let fwd = job.rot * DVec3::Z;
    let up = job.rot * DVec3::Y;
    let right = job.rot * DVec3::NEG_X;
    let down = -up;
    let speed = job.linvel.dot(fwd);

    let mut total_force = DVec3::ZERO;
    let mut total_torque = DVec3::ZERO;
    let mut wheel_updates = Vec::with_capacity(job.spec.wheels.len());
    let mut stamps = Vec::new();

    let n_driven = job
        .spec
        .wheels
        .iter()
        .enumerate()
        .filter(|(i, w)| w.drive && !job.wheel_lost[*i])
        .count()
        .max(1) as f64;
    let n_braked = job
        .spec
        .wheels
        .iter()
        .enumerate()
        .filter(|(i, w)| w.brake && !job.wheel_lost[*i])
        .count()
        .max(1) as f64;

    let susp = &job.spec.suspension;
    let k_spring = susp.stiffness * job.mass;
    let c_damp = 2.0 * susp.damping * (k_spring * job.mass / job.spec.wheels.len().max(1) as f64).sqrt();
    let max_steer = job.spec.max_steer_deg.to_radians();
    let ctrl = if job.wrecked { VehicleControls::default() } else { job.controls };

    // Prepare static matter around the entire chassis once.
    let lo = job.pos - DVec3::splat(6.0);
    let hi = job.pos + DVec3::splat(6.0);
    cur.prepare(lo, hi, true, |oid| oid == job.id, false);

    for (wi, ws) in job.spec.wheels.iter().enumerate() {
        if job.wheel_lost[wi] {
            wheel_updates.push((false, susp.rest, 0.0, None, 0, 0.0, 0.0));
            continue;
        }
        let hardpoint_local = DVec3::from_array(ws.at) + job.wheel_pushed[wi];
        let hardpoint = job.pos + job.rot * hardpoint_local;
        let max_len = susp.rest + susp.travel + ws.radius;
        let steer_angle = if ws.steer { -ctrl.steer * max_steer } else { 0.0 } + job.wheel_toes[wi];

        if let Some(hit) = cur.ray(hardpoint, down, max_len, true) {
            let cur_len = (hit.t - ws.radius).clamp(0.0, susp.rest + susp.travel);
            let compression = (susp.rest + susp.travel - cur_len).max(0.0);
            let comp_vel = (job.prev_lengths[wi] - cur_len) / dt;
            let load = (k_spring * compression + c_damp * comp_vel).max(0.0);

            let contact_pt = hardpoint + down * hit.t;
            let r_arm = contact_pt - job.com;
            let v_pt = job.linvel + job.angvel.cross(r_arm);

            let w_rot = DQuat::from_axis_angle(up, steer_angle);
            let w_fwd = (w_rot * fwd).normalize_or_zero();
            let w_right = (w_rot * right).normalize_or_zero();

            let v_long = v_pt.dot(w_fwd);
            let v_lat = v_pt.dot(w_right);

            // Drive, brake, track differential steering, and Bekker rolling resistance.
            let mut f_long = 0.0;
            if ws.drive {
                let eff_throttle = if job.spec.kind == VehicleKind::Tracks {
                    (ctrl.throttle + ctrl.steer * (ws.side as f64) * 0.85).clamp(-1.0, 1.0)
                } else {
                    ctrl.throttle
                };
                if (eff_throttle > 0.0 && v_long < job.spec.top_speed)
                    || (eff_throttle < 0.0 && v_long > -job.spec.top_speed * 0.4)
                {
                    f_long += eff_throttle * job.spec.engine_force / n_driven;
                }
            }
            if ws.brake && ctrl.brake > 0.01 && v_long.abs() > 0.05 {
                f_long -= v_long.signum() * ctrl.brake * job.spec.brake_force / n_braked;
            }

            let (sink, _, eff_len) = imprints.wheel_contact(hit.matter, load, ws.radius, ws.width, 0.14);
            let resist = imprints.compaction(hit.matter, sink, ws.width);
            if v_long.abs() > 0.05 {
                f_long -= v_long.signum() * resist;
            }

            // Lateral tire grip (clamped by friction circle).
            let side_grip = job.spec.grip * job.spec.side_grip;
            let max_lat = load * side_grip;
            let f_lat = (-v_lat * job.mass * 1.5 / job.spec.wheels.len().max(1) as f64)
                .clamp(-max_lat, max_lat);
            let max_long = load * job.spec.grip;
            f_long = f_long.clamp(-max_long, max_long);

            let f_wheel = hit.normal * load + w_fwd * f_long + w_right * f_lat;
            total_force += f_wheel;
            total_torque += r_arm.cross(f_wheel);

            if sink >= 0.005 {
                let heading = w_fwd.x.atan2(w_fwd.z);
                stamps.push(Stamp {
                    at: contact_pt,
                    heading,
                    length: eff_len,
                    width: ws.width,
                    load,
                    foot: None,
                    radius: Some(ws.radius),
                    tread: Some(if job.spec.kind == VehicleKind::Tracks {
                        TreadKind::Track
                    } else {
                        TreadKind::Tyre
                    }),
                    rolled: 0.0,
                    from: None,
                    from_length: 0.0,
                });
            }

            wheel_updates.push((true, cur_len, load, Some(contact_pt), hit.matter, steer_angle, resist));
        } else {
            wheel_updates.push((false, susp.rest + susp.travel, 0.0, None, 0, steer_angle, 0.0));
        }
    }

    // Aircraft aerodynamics & thrust (thin-airfoil lift, stall dropoff, induced drag, control torques).
    if job.spec.kind == VehicleKind::Plane {
        if let Some(ref wing) = job.spec.wing {
            let rho = 1.225;
            let airspeed = job.linvel.length();
            if !job.wrecked {
                total_force += fwd * (ctrl.throttle.clamp(0.0, 1.0) * job.spec.thrust);
            }
            if airspeed > 0.5 {
                let v_dir = job.linvel / airspeed;
                let alpha = (-v_dir.dot(up)).clamp(-1.0, 1.0).asin();
                let stall_rad = wing.stall.to_radians();
                let cl = if alpha.abs() <= stall_rad {
                    wing.zero + wing.slope * alpha
                } else {
                    (wing.zero + wing.slope * stall_rad * alpha.signum()) * 0.45
                };
                let ar = (wing.span * wing.span / wing.area.max(0.1)).max(1.0);
                let cd = wing.drag + (cl * cl) / (std::f64::consts::PI * ar * wing.induced.max(0.1));
                let q_dyn = 0.5 * rho * airspeed * airspeed * wing.area;
                let lift_dir = (up - v_dir * up.dot(v_dir)).normalize_or_zero();
                total_force += lift_dir * (q_dyn * cl) - v_dir * (q_dyn * cd);

                let auth = job.spec.control_authority;
                let ctrl_scale = (q_dyn * wing.chord * 0.15).min(job.mass * 25.0);
                total_torque += right * (-ctrl.pitch * auth[0] * ctrl_scale)
                    + fwd * (ctrl.roll * auth[1] * ctrl_scale)
                    + up * (-ctrl.yaw * auth[2] * ctrl_scale);
                // Aerodynamic angular damping.
                total_torque -= job.angvel * (q_dyn * 0.08).min(job.mass * 8.0);
            }
        }
    }

    // Boat propulsion & rudder thrust.
    if job.spec.kind == VehicleKind::Boat && !job.wrecked {
        total_force += fwd * (ctrl.throttle * job.spec.engine_force);
        total_torque += up * (-ctrl.steer * job.spec.engine_force * 0.6);
    }

    VehicleProbeOut {
        idx: job.idx,
        total_impulse: total_force * dt,
        total_torque: total_torque * dt,
        wheel_updates,
        speed,
        stamps,
    }
}

/// Detect high-speed vehicle crashes after the Rapier step (`vehicles.crashes`, Phase 25.7 & 31).
pub fn detect_vehicle_crashes(
    vehicles: &mut [Vehicle],
    dt: f64,
    tick: u64,
    origin: &FloatingOrigin,
    bodies: &RigidBodySet,
) -> Vec<CrashEvent> {
    let mut events = Vec::new();
    for v in vehicles.iter_mut() {
        let Some(before) = v.last_vel else { continue };
        if tick.saturating_sub(v.last_crash_tick) < CRASH_EVERY {
            continue;
        }
        let Some(rb) = bodies.get(v.body) else { continue };
        let lv = rb.linvel();
        let after = DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64);
        let dv = after - before - DVec3::new(0.0, -9.81 * dt, 0.0);
        let speed = dv.length();
        if speed >= CRASH_SPEED {
            v.last_crash_tick = tick;
            let pos = origin.rapier_to_world(rb.center_of_mass());
            let normal = dv / speed;
            let mass = rb.mass() as f64;
            events.push(CrashEvent {
                vehicle_id: v.id,
                point: pos - normal * 0.5,
                normal,
                speed,
                mass,
                other: None,
            });
            // Bend or detach wheels on severe impacts.
            if speed >= BEND_SPEED {
                let r = rb.rotation();
                let inv_rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64).conjugate();
                let push_local = inv_rot * normal;
                let k = ((speed - BEND_SPEED) / (WHEEL_LOSS_SPEED - BEND_SPEED)).clamp(0.0, 1.0);
                for (wi, ws) in v.wheels.iter_mut().enumerate() {
                    let at = DVec3::from_array(v.spec.wheels[wi].at);
                    let (toe, camber) = wheel_bend(at, push_local, k);
                    ws.toe += toe;
                    ws.camber += camber;
                    if speed >= WHEEL_LOSS_SPEED && at.dot(-push_local) > 0.2 {
                        ws.lost = true;
                    }
                }
                if speed >= WHEEL_LOSS_SPEED * 1.4 {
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
    use std::sync::Arc;
    use slotmap::SlotMap;
    use tp_math::IVec3;
    use tp_voxel::{BrickKey, Palette, SparseVolume};
    use crate::rapier_world::{BodyKind, PhysicsEngine};
    use crate::static_matter::StaticObjectEntry;

    #[test]
    fn car_suspends_on_static_ground_and_accelerates_under_throttle() {
        let palette = Palette::new();
        let imprints = ImprintTable::from_palette(&palette);
        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let floor_id = ids.insert(());
        let car_id = ids.insert(());

        // 16 m × 0.16 m × 16 m static stone road at y = -0.16..0.0.
        let mut road_vol = SparseVolume::new(IVec3::new(1600, 16, 1600));
        for bz in 0..100u32 {
            for bx in 0..100u32 {
                road_vol.set_uniform(BrickKey::new(bx, 0, bz), 1);
            }
        }
        let mut statics = StaticMatter::new(&palette);
        statics.set_objects(vec![StaticObjectEntry {
            id: floor_id,
            position: DVec3::new(-8.0, -0.16, -8.0),
            inv_rotation: DQuat::IDENTITY,
            lo: DVec3::new(-8.0, -0.16, -8.0),
            hi: DVec3::new(8.0, 0.0, 8.0),
            dims: [1600, 16, 1600],
            revision: 1,
            volume: Arc::new(road_vol),
        }]);

        let mut engine = PhysicsEngine::new(DVec3::ZERO);
        let body = engine.insert_body(
            BodyKind::Dynamic,
            DVec3::new(0.0, 0.65, 0.0),
            DQuat::IDENTITY,
            DVec3::ZERO,
            DVec3::ZERO,
            0.05,
            0.1,
        );
        let col = rapier3d::prelude::ColliderBuilder::cuboid(0.85, 0.35, 1.9)
            .mass(1400.0)
            .build();
        engine.colliders.insert_with_parent(col, body, &mut engine.bodies);

        let spec = VehicleSpec {
            kind: VehicleKind::Wheels,
            mass: Some(1400.0),
            wheels: vec![
                WheelSpec { at: [-0.75, -0.15, 1.3], radius: 0.34, width: 0.22, steer: true, drive: true, brake: true, part: None, side: 1 },
                WheelSpec { at: [0.75, -0.15, 1.3], radius: 0.34, width: 0.22, steer: true, drive: true, brake: true, part: None, side: -1 },
                WheelSpec { at: [-0.75, -0.15, -1.3], radius: 0.34, width: 0.22, steer: false, drive: true, brake: true, part: None, side: 1 },
                WheelSpec { at: [0.75, -0.15, -1.3], radius: 0.34, width: 0.22, steer: false, drive: true, brake: true, part: None, side: -1 },
            ],
            ..Default::default()
        };
        let mut vehicles = vec![Vehicle::new(car_id, body, spec)];
        vehicles[0].controls.throttle = 1.0;

        let mut live = rustc_hash::FxHashSet::default();
        live.insert(body);
        let mut chassis = rustc_hash::FxHashSet::default();
        chassis.insert(body);

        for tick in 0..90u64 {
            step_vehicles_before(
                &mut vehicles,
                1.0 / 60.0,
                &statics,
                &imprints,
                &engine.origin,
                &mut engine.bodies,
            );
            engine.step(1.0 / 60.0, tick, &statics, &palette, &[], &live, &chassis, &[]);
        }

        let (pos, _, _, _, _) = engine.body_pose(body).unwrap();
        assert!(pos.y > 0.25 && pos.y < 1.2, "car should stay suspended on wheels, got y={}", pos.y);
        assert!(pos.z > 2.5, "car should accelerate forward along +Z, got z={}", pos.z);
        assert!(vehicles[0].wheels.iter().any(|w| w.contact));
    }
}
