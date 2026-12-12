//! The vehicles on the network: how one made while the world runs is put in a client's (its number, its chassis, its spec, its parts:
//! `VEHICLE`), its state besides its chassis' pose (`VEHICLES`: controls, wheels, riders; sent when it changes), and the vehicle a client's
//! player drives foreseen where the server will have it when the controls given now reach it ([`DriveForesight`], the oracle's
//! `vehicle-foresight.ts`: stateless, from the last pose heard and the controls sent since).

use std::collections::VecDeque;

use glam::{DQuat, DVec3};
use tp_physics::{VehicleControls, VehicleKind, VehicleSpec};
use tp_world::mirror_vehicles::{VehicleNet, WheelNet};

use crate::codec::{FrameError, Read, Reader, Writer};

/// How a vehicle is made in a client's world: its number and its chassis' handle, its spec, its parts.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleMade {
    pub id: u32,
    pub chassis: u32,
    pub spec: VehicleSpec,
    pub parts: Vec<PartMade>,
}

/// A part: its object's handle, the wheel it draws or where it rests on the chassis and its spin, its dims (voxels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartMade {
    pub object: u32,
    pub wheel: Option<usize>,
    pub rest: Option<(DVec3, DQuat)>,
    pub spin: f64,
    pub dims: DVec3,
}

impl VehicleMade {
    pub fn write(&self, w: &mut Writer) {
        w.varint(u64::from(self.id));
        w.varint(u64::from(self.chassis));
        w.bytes(&serde_json::to_vec(&self.spec).unwrap_or_default());
        w.varint(self.parts.len() as u64);
        for p in &self.parts {
            w.varint(u64::from(p.object));
            w.varint(p.wheel.map_or(0, |k| k as u64 + 1));
            w.bool(p.rest.is_some());
            if let Some((at, q)) = p.rest {
                w.dvec3(at);
                w.dquat(q);
            }
            w.f64(p.spin);
            w.dvec3(p.dims);
        }
    }

    pub fn read(r: &mut Reader) -> Read<Self> {
        let (id, chassis) = (r.varint()? as u32, r.varint()? as u32);
        let spec = serde_json::from_slice(r.bytes()?).map_err(|_| FrameError("vehicle spec"))?;
        let n = r.count(27)?;
        let mut parts = Vec::with_capacity(n);
        for _ in 0..n {
            let object = r.varint()? as u32;
            let wheel = match r.varint()? {
                0 => None,
                k => Some(k as usize - 1),
            };
            let rest = if r.bool()? { Some((r.dvec3()?, r.dquat()?)) } else { None };
            parts.push(PartMade { object, wheel, rest, spin: r.f64()?, dims: r.dvec3()? });
        }
        Ok(Self { id, chassis, spec, parts })
    }
}

fn i16_of(v: f64) -> u16 {
    (v.round().clamp(-32767.0, 32767.0) as i16) as u16
}

fn of_i16(v: u16) -> f64 {
    f64::from(v as i16)
}

/// A vehicle's state coded: its controls in hundredths, its wheels' steering in 0.1 mrad, suspension in mm, turn rate in 0.05 rad/s, its
/// riders by the names `shown` to this client. A vehicle at rest codes the same at every state (it is not sent again).
pub fn write_state(w: &mut Writer, s: &VehicleNet, shown: impl Fn(&str) -> String) {
    let c = &s.controls;
    for v in [c.throttle, c.brake, c.steer, c.pitch, c.roll, c.yaw] {
        w.u8(((v * 100.0).round().clamp(-100.0, 100.0) as i8) as u8);
    }
    w.bool(s.wrecked);
    w.u16(i16_of(s.rate * 20.0));
    w.varint(s.wheels.len() as u64);
    for x in &s.wheels {
        w.u8(u8::from(x.lost) | (u8::from(x.camber != 0.0) << 1) | (u8::from(x.pushed.is_some()) << 2));
        w.u16(i16_of(x.steer * 1e4));
        w.u16(i16_of(x.length * 1e3));
        w.u16(i16_of(x.rate * 20.0));
        if x.camber != 0.0 {
            w.f32(x.camber as f32);
        }
        if let Some(p) = x.pushed {
            for v in p.to_array() {
                w.f32(v as f32);
            }
        }
    }
    w.varint(s.riders.len() as u64);
    for (seat, who) in &s.riders {
        w.text(seat);
        w.text(&shown(who));
    }
}

pub fn read_state(r: &mut Reader) -> Read<VehicleNet> {
    let mut c = [0.0; 6];
    for v in &mut c {
        *v = f64::from(r.u8()? as i8) / 100.0;
    }
    let controls = VehicleControls { throttle: c[0], brake: c[1], steer: c[2], pitch: c[3], roll: c[4], yaw: c[5] };
    let wrecked = r.bool()?;
    let rate = of_i16(r.u16()?) / 20.0;
    let n = r.count(7)?;
    let mut wheels = Vec::with_capacity(n);
    for _ in 0..n {
        let f = r.u8()?;
        let (steer, length, rate) = (of_i16(r.u16()?) / 1e4, of_i16(r.u16()?) / 1e3, of_i16(r.u16()?) / 20.0);
        let camber = if f & 2 != 0 { f64::from(r.f32()?) } else { 0.0 };
        let pushed = if f & 4 != 0 { Some(DVec3::new(f64::from(r.f32()?), f64::from(r.f32()?), f64::from(r.f32()?))) } else { None };
        wheels.push(WheelNet { steer, length, rate, lost: f & 1 != 0, camber, pushed });
    }
    let n = r.count(2)?;
    let mut riders = Vec::with_capacity(n);
    for _ in 0..n {
        riders.push((r.text()?, r.text()?));
    }
    Ok(VehicleNet { controls, rate, wheels, riders, wrecked })
}

// ── The vehicle driven, foreseen.

const STEP: f64 = 1.0 / 60.0;
/// How fast the turn and the sideways slip follow the controls (s), a vertical speed carried on eased out (s).
const TURN_EASE: f64 = 0.15;
const SLIP_EASE: f64 = 0.12;
const RISE_EASE: f64 = 0.25;
/// What is shown less what is foreseen eased out over this (s); past this gap (m) shown at once.
const EASE: f64 = 0.12;
const JUMP: f64 = 3.0;

/// A chassis: its centre (world m), rotation, velocity there (m/s), angular velocity (rad/s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub centre: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub spin: DVec3,
}

/// What is foreseen of a vehicle: its velocity turning with it ([`ARC`]), its speed growing as it did ([`PUSH`]), and on wheels the turn its
/// steering makes (2; 1: the speed its throttle makes, farther off than without). Against the real vehicles 14 steps on
/// (`tests/vehicles.rs`, 100 ms each way), the centre's median and p90: the car 18.6 and 20.8 cm by the velocities alone (the oracle's),
/// 3.8 and 9.5 so; the tank 19.1 and 25.0 cm, 5.0 and 12.2 so.
pub fn foreseen(kind: VehicleKind) -> u8 {
    match kind {
        VehicleKind::Wheels => ARC | PUSH | 2,
        VehicleKind::Tracks | VehicleKind::Plane => ARC | PUSH,
    }
}

/// Besides the model's parts: the velocity carried on turning with the vehicle; its speed growing as it did (a constant push).
pub const ARC: u8 = 4;
pub const PUSH: u8 = 8;

/// A spec's wheelbase (m, between its steered and its other wheels), its tracks' half spacing (m).
fn shape(spec: &VehicleSpec) -> (f64, f64) {
    let mean = |steered: bool| {
        let l: Vec<f64> = spec.wheels.iter().filter(|w| w.steers() == steered).map(|w| w.at[2]).collect();
        (!l.is_empty()).then(|| l.iter().sum::<f64>() / l.len() as f64)
    };
    let wheelbase = match (mean(true), mean(false)) {
        (Some(a), Some(b)) => (a - b).abs().max(0.5),
        _ => 2.5,
    };
    let xs = spec.wheels.iter().map(|w| w.at[0]);
    let (lo, hi) = xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    (wheelbase, if hi > lo { (hi - lo) / 2.0 } else { 1.0 })
}

/// The motion `steps` steps on, the controls of each step given by `controls`; `parts` 0: the velocities alone.
fn simulate(spec: &VehicleSpec, s: &Motion, controls: &dyn Fn(usize) -> VehicleControls, steps: usize, parts: u8, push: f64) -> Motion {
    let mut m = *s;
    let (wheelbase, half) = shape(spec);
    let model = parts & 3;
    let mass = spec.mass.unwrap_or(1000.0).max(1.0);
    let (top, force) = (spec.engine.and_then(|e| e.speed).unwrap_or(30.0), spec.engine.and_then(|e| e.force).unwrap_or(0.0));
    for i in 0..steps {
        if parts & (ARC | PUSH) != 0 {
            // (its velocity turned with it, its speed along it growing as it did between the last poses heard)
            let f = m.rotation * DVec3::Z;
            if parts & PUSH != 0 {
                m.velocity += f * (push * STEP);
            }
            if parts & ARC != 0 {
                let up = m.rotation * DVec3::Y;
                m.velocity = DQuat::from_axis_angle(up, m.spin.dot(up) * STEP) * m.velocity;
            }
        } else if model != 0 && spec.kind != VehicleKind::Plane {
            let c = controls(i);
            let (f, up) = (m.rotation * DVec3::Z, m.rotation * DVec3::Y);
            let (vf, vu) = (m.velocity.dot(f), m.velocity.dot(up));
            let was = m.spin.dot(up);
            let (mut nf, mut aim);
            if spec.kind == VehicleKind::Tracks {
                let [l, r] = tp_physics::track_speeds(&c, top, half, vf, 1.0);
                let most = force / mass * STEP;
                nf = vf + ((l + r) / 2.0 - vf).clamp(-most, most);
                aim = (r - l) / (2.0 * half);
            } else {
                let drive = if vf.abs() < top || c.throttle.signum() != vf.signum() { c.throttle * force / mass } else { 0.0 };
                let stop = c.brake * spec.brake.unwrap_or(0.0) / mass * STEP;
                nf = vf + drive * STEP;
                if stop > 0.0 {
                    nf = if nf.abs() <= stop { 0.0 } else { nf - nf.signum() * stop };
                }
                let angle = (c.steer * spec.steer.unwrap_or(30.0)).to_radians();
                let most = spec.grip.unwrap_or(1.0) * 9.81 / nf.abs().max(1.0);
                aim = (-nf * angle.tan() / wheelbase).clamp(-most, most);
            }
            if parts & 1 == 0 {
                nf = vf;
            }
            if parts & 2 == 0 {
                aim = was;
            }
            let yaw = was + (aim - was) * (1.0 - (-STEP / TURN_EASE).exp());
            // (the velocity along the forward axis as driven, sideways eased out, along the up kept but eased)
            let side = m.velocity - f * vf - up * vu;
            let keep = (-STEP / SLIP_EASE).exp();
            m.velocity = f * nf + side * keep + up * (vu * (-STEP / RISE_EASE).exp());
            m.spin = up * yaw + (m.spin - up * was) * keep;
        }
        m.centre += m.velocity * STEP;
        m.rotation = (DQuat::from_scaled_axis(m.spin * STEP) * m.rotation).normalize();
    }
    m
}

/// The motion `steps` steps on from `s`: its velocities carried on, plus what the controls given (`controls`) change against those in
/// effect in `s` (`held`) by the model, `parts` of it: its difference alone (the model by itself strays farther than the velocities, its
/// accelerations are not the server's).
pub fn project(spec: &VehicleSpec, s: &Motion, controls: &dyn Fn(usize) -> VehicleControls, steps: usize, held: VehicleControls, parts: u8, push: f64) -> Motion {
    let dead = simulate(spec, s, &|_| held, steps, parts & (ARC | PUSH), push);
    if parts & 3 == 0 {
        return dead;
    }
    let a = simulate(spec, s, controls, steps, parts & 3, 0.0);
    let b = simulate(spec, s, &|_| held, steps, parts & 3, 0.0);
    Motion {
        centre: dead.centre + a.centre - b.centre,
        rotation: (a.rotation * b.rotation.conjugate() * dead.rotation).normalize(),
        velocity: dead.velocity + a.velocity - b.velocity,
        spin: dead.spin + a.spin - b.spin,
    }
}

/// A pose heard of the vehicle driven: the server's step, its motion, the controls in effect there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heard {
    pub tick: u64,
    pub motion: Motion,
    pub held: VehicleControls,
}

/// The vehicle this client's player drives, drawn where it will be when the controls given now reach the server.
#[derive(Debug, Clone, Default)]
pub struct DriveForesight {
    /// The vehicle driven (its number).
    pub vehicle: Option<u32>,
    /// The controls given, each with the mirror's step it was given at (the last 4 s).
    given: VecDeque<(u64, VehicleControls)>,
    base: Option<Heard>,
    /// Its speed's growth along it as the last poses heard say (m/s², eased).
    push: f64,

    /// What is shown less what is foreseen (centre, rotation), eased out.
    offset: DVec3,
    turn: DQuat,
    /// What of the model is taken (`None`: [`foreseen`]; a bench's variants: 0 the velocities alone, 1 the speed, 2 the turn, 3 both).
    pub parts: Option<u8>,
    /// The gap taken up at the last pose heard (m), the steps projected: diagnostics.
    pub gap: f64,
    pub steps: f64,
}

impl DriveForesight {
    /// The player drives vehicle `id` now (another than before: everything kept forgotten).
    pub fn drive(&mut self, id: Option<u32>) {
        if self.vehicle != id {
            *self = Self { vehicle: id, turn: DQuat::IDENTITY, parts: self.parts, ..Default::default() };
        }
    }

    /// Controls given at the mirror's step `tick`.
    pub fn give(&mut self, tick: u64, c: VehicleControls) {
        self.given.push_back((tick, c));
        while self.given.len() > 2 && self.given[1].0 + 240 < tick {
            self.given.pop_front();
        }
    }

    /// The controls given last (those left out of a command keep their value).
    pub fn last(&self) -> VehicleControls {
        self.given.back().map_or_else(Default::default, |g| g.1)
    }

    /// Where it is drawn: `now` heard last, `to` the server's step (fractional) the controls given now take effect at, `lag` the server's
    /// step a command is applied at less the mirror's it was given at, `dt` s since the last image; `cut`: how far along the way from a
    /// point to another is clear of static matter (0 to 1).
    pub fn pose(&mut self, spec: &VehicleSpec, now: Heard, to: f64, lag: f64, dt: f64, cut: &dyn Fn(DVec3, DVec3) -> f64) -> Motion {
        let parts = self.parts.unwrap_or_else(|| foreseen(spec.kind));
        let list = std::mem::take(&mut self.given);
        let at = |tick: f64, held: VehicleControls| list.iter().rev().find(|g| g.0 as f64 <= tick).map_or(held, |g| g.1);
        let was_push = self.push;
        if let Some(old) = self.base.filter(|b| b.tick < now.tick) {
            // (what its speed grew by, over 0.1 s or so; a blow is no push)
            let along = |h: &Heard| h.motion.velocity.dot(h.motion.rotation * DVec3::Z);
            let dt = (now.tick - old.tick) as f64 * STEP;
            let grew = ((along(&now) - along(&old)) / dt).clamp(-15.0, 15.0);
            self.push += (grew - self.push) * (1.0 - (-dt / 0.1).exp());

        }
        let foresee = |h: &Heard, push: f64| -> Motion {
            let steps = (to - h.tick as f64).clamp(0.0, 60.0);
            let whole = steps.floor();
            let given = |i: usize| at(h.tick as f64 + i as f64 - lag, h.held);
            let mut p = project(spec, &h.motion, &given, whole as usize, h.held, parts, push);
            p.centre += p.velocity * ((steps - whole) * STEP);
            p.rotation = (DQuat::from_scaled_axis(p.spin * ((steps - whole) * STEP)) * p.rotation).normalize();
            let way = cut(h.motion.centre, p.centre);
            if way < 1.0 {
                p.centre = h.motion.centre.lerp(p.centre, way.max(0.0));
            }
            p
        };
        let p = foresee(&now, self.push);
        let fade = (-dt / EASE).exp();
        self.offset *= fade;
        self.turn = DQuat::IDENTITY.slerp(if self.turn.w < 0.0 { -self.turn } else { self.turn }, fade);
        // (a new pose heard: what the last one foresees now, as shown, kept; its difference to the new one's eased out)
        if let Some(old) = self.base.filter(|b| b.tick != now.tick) {
            let o = foresee(&old, was_push);
            let shown = o.centre + self.offset;
            self.gap = shown.distance(p.centre);
            if self.gap < JUMP {
                self.offset = shown - p.centre;
                self.turn = (self.turn * o.rotation * p.rotation.conjugate()).normalize();
            } else {
                self.offset = DVec3::ZERO;
                self.turn = DQuat::IDENTITY;
            }
        }
        self.given = list;
        self.base = Some(now);
        self.steps = to - now.tick as f64;
        Motion { centre: p.centre + self.offset, rotation: (self.turn * p.rotation).normalize(), ..p }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car() -> VehicleSpec {
        serde_json::from_value(serde_json::json!({
            "type": "wheels", "mass": 1200, "steer": 30, "grip": 1.0,
            "engine": { "force": 6000, "speed": 30 },
            "wheels": [
                { "at": [0.3, 0.4, 3.2], "radius": 0.33, "width": 0.2, "steer": true },
                { "at": [1.5, 0.4, 3.2], "radius": 0.33, "width": 0.2, "steer": true },
                { "at": [0.3, 0.4, 0.8], "radius": 0.33, "width": 0.2 },
                { "at": [1.5, 0.4, 0.8], "radius": 0.33, "width": 0.2 }
            ]
        }))
        .unwrap()
    }

    #[test]
    fn a_state_read_back_and_the_same_at_rest() {
        let s = VehicleNet {
            controls: VehicleControls { throttle: 0.5, brake: 0.0, steer: -1.0, ..Default::default() },
            rate: 12.0,
            wheels: vec![WheelNet { steer: -0.5, length: 0.253, rate: 30.0, lost: false, camber: 0.25, pushed: Some(DVec3::new(0.01, 0.0, -0.02)) }; 2],
            riders: vec![("driver".into(), "player__2".into())],
            wrecked: false,
        };
        let mut w = Writer::new();
        write_state(&mut w, &s, |n| n.replace("__2", ""));
        let back = read_state(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(back.riders, vec![("driver".to_string(), "player".to_string())]);
        assert!((back.controls.throttle - 0.5).abs() < 1e-9 && back.controls.steer == -1.0);
        assert!((back.wheels[1].steer + 0.5).abs() < 1e-3 && (back.wheels[0].length - 0.253).abs() < 1e-3);
        assert!((back.wheels[0].rate - 30.0).abs() < 0.05 && (back.wheels[0].camber - 0.25).abs() < 1e-6);
        assert!((back.wheels[0].pushed.unwrap() - DVec3::new(0.01, 0.0, -0.02)).length() < 1e-6);
    }

    #[test]
    fn a_vehicle_made_read_back() {
        let m = VehicleMade {
            id: 7,
            chassis: 41,
            spec: car(),
            parts: vec![
                PartMade { object: 42, wheel: Some(0), rest: None, spin: 0.0, dims: DVec3::new(20.0, 66.0, 66.0) },
                PartMade { object: 43, wheel: None, rest: Some((DVec3::X, DQuat::IDENTITY)), spin: 3.0, dims: DVec3::ONE },
            ],
        };
        let mut w = Writer::new();
        m.write(&mut w);
        assert_eq!(VehicleMade::read(&mut Reader::new(&w.buf)).unwrap(), m);
    }

    #[test]
    fn the_controls_unchanged_carry_the_velocities_alone_and_a_turn_shows_at_once() {
        let spec = car();
        let s = Motion { centre: DVec3::ZERO, rotation: DQuat::IDENTITY, velocity: DVec3::Z * 10.0, spin: DVec3::ZERO };
        let held = VehicleControls { throttle: 1.0, ..Default::default() };
        let p = project(&spec, &s, &|_| held, 12, held, 2, 0.0);
        assert!((p.centre - DVec3::Z * 2.0).length() < 1e-9, "{:?}", p.centre);
        let turned = project(&spec, &s, &|_| VehicleControls { steer: 1.0, ..held }, 12, held, 2, 0.0);
        let heading = (turned.rotation * DVec3::Z).x;
        assert!(heading < -0.05, "steered right, its front toward -x: {heading}");
    }
}
