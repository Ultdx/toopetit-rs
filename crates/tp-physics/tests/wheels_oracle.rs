//! A vehicle's wheels before a step as the oracle's adapter gives them (`RapierVehicles.before`), teacher-forced: against
//! `tools/oracle/dump_wheels.mjs` (`tests/data/wheels.json.gz`, the scene `test-vehicles`): a car and a tank driven by the bench's
//! scripts, a car and a plane on an autopilot; at each capture the vehicle's and its body's state as the oracle's run had them, the
//! terrain's bricks its probe read. [`Vehicle::wheels_before`] over the same mock body (an impulse changes its velocities at once, by
//! its mass and its world inverse inertia) must give the same forces and impulses, in the same order, and leave each wheel as the
//! oracle's (steering, spin, suspension, contact, load, point, eased load, matter), the vehicle's speed, spin, velocity, controls.
//!
//! Within 1e-9 relative: a wheel's support reads a sinkage (`Math.pow`, fdlibm's in the port, V8's last bit differs for ~5 %).

use std::collections::HashMap;
use std::io::Read;

use glam::{DQuat, DVec3, IVec3};
use serde_json::Value;
use tp_physics::{
    ChassisBody, GripTable, GroundProbe, ImprintTable, Pilot, PrintColumn, PrintGround, Vehicle, VehicleControls, VehicleSpec,
    WheelGround, WheelState,
};
use tp_voxel::{BrickKey, Palette, SparseVolume, BRICK_CELLS};

fn golden() -> Value {
    let mut raw = Vec::new();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/wheels.json.gz");
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_end(&mut raw).unwrap();
    serde_json::from_slice(&raw).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("a number: {v}"))
}
fn v3(v: &Value) -> DVec3 {
    DVec3::new(f(&v[0]), f(&v[1]), f(&v[2]))
}
fn opt3(v: &Value) -> Option<DVec3> {
    (!v.is_null()).then(|| v3(v))
}

fn base64(s: &str) -> Vec<u8> {
    let val = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for q in b.chunks(4) {
        let n = q.iter().take_while(|&&c| c != b'=').count();
        let w = q.iter().enumerate().fold(0u32, |w, (i, &c)| w | (if c == b'=' { 0 } else { val(c) }) << (18 - 6 * i));
        out.extend_from_slice(&[(w >> 16) as u8, (w >> 8) as u8, w as u8][..n.saturating_sub(1)]);
    }
    out
}

/// The bricks a capture's probe read, as columns from the terrain's origin; the relief's heights it asked where none is loaded.
struct Ground {
    origin: DVec3,
    columns: HashMap<(i32, i32), (SparseVolume, IVec3)>,
    reliefs: HashMap<(u64, u64), Option<f64>>,
}

impl PrintGround for Ground {
    fn origin(&self) -> DVec3 {
        self.origin
    }
    fn column(&self, cx: i32, cz: i32) -> Option<PrintColumn<'_>> {
        self.columns.get(&(cx, cz)).map(|(v, o)| PrintColumn { volume: v, offset: *o, floor: 16 })
    }
    fn surface_at(&self, x: f64, z: f64) -> Option<f64> {
        *self.reliefs.get(&(x.to_bits(), z.to_bits())).unwrap_or_else(|| panic!("the relief at ({x}, {z}) was not asked of the oracle's"))
    }
}

fn ground(c: &Value) -> Ground {
    let origin = v3(&c["origin"]);
    let g = &c["ground"];
    let data = base64(g["data"].as_str().unwrap());
    let mut columns = HashMap::new();
    let mut keys = Vec::new();
    for col in g["columns"].as_array().unwrap() {
        let p = v3(&col["position"]);
        let d = &col["dims"];
        let dims = IVec3::new(d[0].as_i64().unwrap() as i32, d[1].as_i64().unwrap() as i32, d[2].as_i64().unwrap() as i32);
        let off = ((p - origin) * 100.0).round();
        let off = IVec3::new(off.x as i32, off.y as i32, off.z as i32);
        let key = ((off.x as f64 / 64.0).round() as i32, (off.z as f64 / 64.0).round() as i32);
        columns.insert(key, (SparseVolume::new(dims), off));
        keys.push(key);
    }
    let mut d = 0;
    for t in g["bricks"].as_array().unwrap().chunks(3) {
        let (ci, key, m) = (t[0].as_u64().unwrap() as usize, t[1].as_u64().unwrap() as u32, t[2].as_u64().unwrap() as u8);
        let v = &mut columns.get_mut(&keys[ci]).unwrap().0;
        if m != 0 {
            v.set_uniform(BrickKey(key), m);
        } else {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            cells.copy_from_slice(&data[d * BRICK_CELLS..(d + 1) * BRICK_CELLS]);
            d += 1;
            v.replace_brick_cells(BrickKey(key), cells, None);
        }
    }
    let reliefs = g["reliefs"].as_array().unwrap().iter().map(|r| ((f(&r[0]).to_bits(), f(&r[1]).to_bits()), r[2].as_f64())).collect();
    Ground { origin, columns, reliefs }
}

/// The dump's mock body, its arithmetic in the same order.
#[derive(Default)]
struct Mock {
    mass: f64,
    com: DVec3,
    lin: DVec3,
    ang: DVec3,
    a: [f64; 6],
    calls: Vec<(&'static str, DVec3, Option<DVec3>)>,
}

impl Mock {
    fn turn(&self, t: DVec3) -> DVec3 {
        let a = &self.a;
        DVec3::new(a[0] * t.x + a[1] * t.y + a[2] * t.z, a[1] * t.x + a[3] * t.y + a[4] * t.z, a[2] * t.x + a[4] * t.y + a[5] * t.z)
    }
}

impl ChassisBody for Mock {
    fn mass(&self) -> f64 {
        self.mass
    }
    fn com(&self) -> DVec3 {
        self.com
    }
    fn linvel(&self) -> DVec3 {
        self.lin
    }
    fn angvel(&self) -> DVec3 {
        self.ang
    }
    fn velocity_at(&self, p: DVec3) -> DVec3 {
        let r = p - self.com;
        let (l, a) = (self.lin, self.ang);
        DVec3::new(l.x + (a.y * r.z - a.z * r.y), l.y + (a.z * r.x - a.x * r.z), l.z + (a.x * r.y - a.y * r.x))
    }
    fn is_sleeping(&self) -> bool {
        false
    }
    fn wake_up(&mut self) {}
    fn reset_forces(&mut self) {
        self.calls.push(("reset", DVec3::ZERO, None));
    }
    fn add_force_at_point(&mut self, f: DVec3, p: DVec3) {
        self.calls.push(("force", f, Some(p)));
    }
    fn apply_impulse_at_point(&mut self, j: DVec3, p: DVec3) {
        self.calls.push(("impulse", j, Some(p)));
        let r = p - self.com;
        let d = self.turn(DVec3::new(r.y * j.z - r.z * j.y, r.z * j.x - r.x * j.z, r.x * j.y - r.y * j.x));
        let im = 1.0 / self.mass;
        self.lin += DVec3::new(j.x * im, j.y * im, j.z * im);
        self.ang += d;
    }
    fn apply_impulse(&mut self, j: DVec3) {
        self.calls.push(("linear", j, None));
        let im = 1.0 / self.mass;
        self.lin += DVec3::new(j.x * im, j.y * im, j.z * im);
    }
    fn apply_torque_impulse(&mut self, t: DVec3) {
        self.calls.push(("torque", t, None));
        let d = self.turn(t);
        self.ang += d;
    }
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}
fn close3(a: DVec3, b: DVec3) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z)
}

fn specs() -> Option<HashMap<String, VehicleSpec>> {
    let file = std::path::Path::new("C:/Development/Projects/test-voxel-engine/scenes/test-vehicles.json");
    let scene: Value = serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?;
    Some(
        scene["objects"]
            .as_array()?
            .iter()
            .filter(|o| !o["vehicle"].is_null())
            .map(|o| (o["id"].as_str().unwrap().to_string(), serde_json::from_value(o["vehicle"].clone()).unwrap()))
            .collect(),
    )
}

fn controls(v: &Value) -> VehicleControls {
    VehicleControls { throttle: f(&v["throttle"]), brake: f(&v["brake"]), steer: f(&v["steer"]), pitch: f(&v["pitch"]), roll: f(&v["roll"]), yaw: f(&v["yaw"]) }
}

#[test]
fn a_vehicles_wheels_push_its_body_as_the_oracles() {
    let Some(specs) = specs() else {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    };
    let g = golden();
    let dt = f(&g["dt"]);
    let palette = Palette::new();
    let table = ImprintTable::from_palette(&palette);
    let grips = GripTable::from_palette(&palette);
    let (mut calls, mut contacts) = (0, 0);
    let mut labels: HashMap<String, usize> = HashMap::new();
    for (k, c) in g["captures"].as_array().unwrap().iter().enumerate() {
        let label = c["label"].as_str().unwrap();
        let id = label.split('-').next().unwrap();
        let at = format!("capture {k} ({label}, tick {})", c["tick"]);
        let terrain = ground(c);
        let b = &c["body"];
        let q = &b["rotation"];
        let rotation = DQuat::from_xyzw(f(&q[0]), f(&q[1]), f(&q[2]), f(&q[3]));
        let dims = v3(&b["dims"]);
        let mut a = [0.0; 6];
        for (i, x) in b["invInertia"].as_array().unwrap().iter().enumerate() {
            a[i] = f(x);
        }
        let mut body = Mock { mass: f(&b["mass"]), com: v3(&b["com"]), lin: v3(&b["linvel"]), ang: v3(&b["angvel"]), a, calls: Vec::new() };
        let before = &c["vehicle"];
        let mut v = Vehicle::new(Default::default(), rapier3d::prelude::RigidBodyHandle::invalid(), specs[id].clone());
        v.controls = controls(&before["controls"]);
        v.spin = f(&before["spin"]);
        for (s, w) in v.wheels.iter_mut().zip(before["wheels"].as_array().unwrap()) {
            *s = WheelState {
                steer: f(&w["steer"]),
                spin: f(&w["spin"]),
                length: f(&w["length"]),
                contact: w["contact"].as_bool().unwrap(),
                load: f(&w["load"]),
                point: opt3(&w["point"]),
                from: opt3(&w["from"]),
                from_length: f(&w["fromLength"]),
                rolled: f(&w["rolled"]),
                resist: f(&w["resist"]),
                matter: w["matter"].as_u64().unwrap() as u8,
                ground: f(&w["ground"]),
                toe: w["toe"].as_f64().unwrap_or(0.0),
                camber: w["camber"].as_f64().unwrap_or(0.0),
                pushed: opt3(&w["pushed"]),
                lost: false,
            };
        }
        if let Some(p) = before["pilot"].as_object() {
            let path = p["path"].as_array().unwrap().iter().map(|x| x.as_array().unwrap().iter().map(f).collect()).collect();
            v.pilot = Some(Pilot { path, next: p["next"].as_i64().unwrap(), pace: f(&p["pace"]) });
        }
        let mut probe = GroundProbe::new();
        let mut world = WheelGround { terrain: Some(&terrain), probe: &mut probe, table: &table, grips: &grips };
        let ran = v.wheels_before(&mut body, v3(&b["position"]), rotation, dims, dt, &mut world, |_, _, _, _| [None, None]);
        assert!(ran, "{at}: it ran");
        // The forces and impulses, in their order.
        let want = c["calls"].as_array().unwrap();
        assert_eq!(body.calls.len(), want.len(), "{at}: calls {:?}", body.calls.iter().map(|x| x.0).collect::<Vec<_>>());
        for (i, ((kind, vec, p), w)) in body.calls.iter().zip(want).enumerate() {
            assert_eq!(*kind, w[0].as_str().unwrap(), "{at}: call {i}");
            if *kind == "reset" {
                continue;
            }
            assert!(close3(*vec, v3(&w[1])), "{at}: call {i} ({kind}) {vec:?} against {}", w[1]);
            if let Some(p) = p {
                assert!(close3(*p, v3(&w[2])), "{at}: call {i} ({kind}) at {p:?} against {}", w[2]);
            }
        }
        // The state it left.
        let after = &c["after"];
        for (i, (s, w)) in v.wheels.iter().zip(after["wheels"].as_array().unwrap()).enumerate() {
            let at = format!("{at}, wheel {i}");
            assert_eq!(s.contact, w["contact"].as_bool().unwrap(), "{at}: contact");
            assert_eq!(s.matter as u64, w["matter"].as_u64().unwrap(), "{at}: matter");
            for (name, x) in [("steer", s.steer), ("spin", s.spin), ("length", s.length), ("load", s.load), ("ground", s.ground)] {
                assert!(close(x, f(&w[name])), "{at}: {name} {x} against {}", w[name]);
            }
            match (s.point, opt3(&w["point"])) {
                (Some(a), Some(b)) => assert!(close3(a, b), "{at}: point {a:?} against {b:?}"),
                (a, b) => assert_eq!(a, b, "{at}: point"),
            }
            contacts += s.contact as usize;
        }
        assert!(close(v.speed, f(&after["speed"])) && close(v.spin, f(&after["spin"])), "{at}: speed {} spin {}", v.speed, v.spin);
        assert!(close3(v.before.unwrap(), v3(&after["before"])), "{at}: velocity after its impulses {:?}", v.before);
        let ctl = controls(&after["controls"]);
        for (name, x, y) in [("throttle", v.controls.throttle, ctl.throttle), ("brake", v.controls.brake, ctl.brake), ("steer", v.controls.steer, ctl.steer), ("pitch", v.controls.pitch, ctl.pitch), ("roll", v.controls.roll, ctl.roll), ("yaw", v.controls.yaw, ctl.yaw)] {
            assert!(close(x, y), "{at}: {name} {x} against {y}");
        }
        assert_eq!(v.pilot.as_ref().map(|p| p.next), after["next"].as_i64(), "{at}: the autopilot's point");
        calls += body.calls.len();
        *labels.entry(label.to_string()).or_default() += 1;
    }
    eprintln!("{calls} calls, {contacts} wheels in contact: {labels:?}");
    assert!(contacts > 400, "{contacts} wheels in contact");
}
