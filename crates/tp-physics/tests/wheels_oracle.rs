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
    ChassisBody, GripTable, GroundProbe, ImprintTable, Pilot, PrintColumn, PrintGround, StampResult, TreadKind, Vehicle, VehicleControls,
    TrackState, VehicleSpec, WheelGround, WheelSpec, WheelState, part_pose, part_rest, wheel_pose,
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

fn specs(g: &Value) -> HashMap<String, VehicleSpec> {
    g["specs"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), serde_json::from_value(v.clone()).unwrap())).collect()
}

fn stamp_result(r: &Value) -> StampResult {
    StampResult {
        sink: f(&r["sink"]),
        resist: f(&r["resist"]),
        ground: r["ground"].as_f64(),
        cells: r["cells"].as_u64().unwrap() as u32,
        matter: r["matter"].as_u64().unwrap() as u8,
        stamped: r["stamped"].as_bool().unwrap(),
        length: f(&r["length"]),
        ahead: f(&r["ahead"]),
    }
}

fn controls(v: &Value) -> VehicleControls {
    VehicleControls { throttle: f(&v["throttle"]), brake: f(&v["brake"]), steer: f(&v["steer"]), pitch: f(&v["pitch"]), roll: f(&v["roll"]), yaw: f(&v["yaw"]) }
}

#[test]
fn a_vehicles_wheels_push_its_body_as_the_oracles() {
    let g = golden();
    let specs = specs(&g);
    let dt = f(&g["dt"]);
    let palette = Palette::new();
    let table = ImprintTable::from_palette(&palette);
    let grips = GripTable::from_palette(&palette);
    let (mut calls, mut contacts, mut stamps, mut tracks) = (0, 0, 0, 0);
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
        for (t, w) in v.tracks.iter_mut().zip(before["tracks"].as_array().unwrap()) {
            *t = TrackState { from: opt3(&w["from"]), from_length: f(&w["fromLength"]), rolled: f(&w["rolled"]), resist: f(&w["resist"]) };
        }
        v.plough = f(&before["plough"]);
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
        // Its stamps after a step at three successive ticks, from the state `before` left, and the stamp each sweeps from next.
        let ob = &c["object"];
        for a in c["afters"].as_array().unwrap() {
            let tick = a["tick"].as_u64().unwrap();
            let at = format!("{at}, after at tick {tick}");
            let mut v2 = v.clone();
            let (mut list, mut owners) = (Vec::new(), Vec::new());
            v2.stamps_after(tick, 0, rotation, v3(&ob["velocity"]), f(&ob["mass"]), dt, &mut list, &mut owners);
            let want = a["stamps"].as_array().unwrap();
            assert_eq!(list.len(), want.len(), "{at}: stamps");
            for (i, (s, w)) in list.iter().zip(want).enumerate() {
                let at = format!("{at}, stamp {i}");
                assert!(close3(s.at, v3(&w["at"])), "{at}: at {:?} against {}", s.at, w["at"]);
                for (name, x) in [("heading", s.heading), ("length", s.length), ("width", s.width), ("load", s.load)] {
                    assert!(close(x, f(&w[name])), "{at}: {name} {x} against {}", w[name]);
                }
                assert_eq!(s.radius, w["radius"].as_f64(), "{at}: radius");
                assert_eq!(s.tread, w["tread"].as_str().map(|t| if t == "tyre" { TreadKind::Tyre } else { TreadKind::Track }), "{at}: tread");
                assert!(close(s.rolled.unwrap(), f(&w["rolled"])), "{at}: rolled {:?} against {}", s.rolled, w["rolled"]);
                match (s.from, opt3(&w["from"])) {
                    (Some(a), Some(b)) => assert!(close3(a, b), "{at}: from {a:?} against {b:?}"),
                    (a, b) => assert_eq!(a, b, "{at}: from"),
                }
                assert_eq!(s.from_length.is_some(), !w["fromLength"].is_null(), "{at}: fromLength given");
                if let Some(l) = s.from_length {
                    assert!(close(l, f(&w["fromLength"])), "{at}: fromLength {l} against {}", w["fromLength"]);
                }
            }
            let results: Vec<StampResult> = a["results"].as_array().unwrap().iter().map(stamp_result).collect();
            v2.pressed(&list, &owners, &results);
            for (i, (s, w)) in v2.wheels.iter().zip(a["wheels"].as_array().unwrap()).enumerate() {
                let at = format!("{at}, wheel {i}");
                match (s.from, opt3(&w["from"])) {
                    (Some(a), Some(b)) => assert!(close3(a, b), "{at}: from {a:?} against {b:?}"),
                    (a, b) => assert_eq!(a, b, "{at}: from"),
                }
                for (name, x) in [("fromLength", s.from_length), ("rolled", s.rolled), ("resist", s.resist)] {
                    assert!(close(x, f(&w[name])), "{at}: {name} {x} against {}", w[name]);
                }
            }
            for (i, (t, w)) in v2.tracks.iter().zip(a["tracks"].as_array().unwrap()).enumerate() {
                let at = format!("{at}, track {i}");
                match (t.from, opt3(&w["from"])) {
                    (Some(a), Some(b)) => assert!(close3(a, b), "{at}: from {a:?} against {b:?}"),
                    (a, b) => assert_eq!(a, b, "{at}: from"),
                }
                for (name, x) in [("fromLength", t.from_length), ("rolled", t.rolled), ("resist", t.resist)] {
                    assert!(close(x, f(&w[name])), "{at}: {name} {x} against {}", w[name]);
                }
            }
            assert!(close(v2.plough, f(&a["plough"])), "{at}: plough");
            stamps += list.len();
            tracks += list.iter().filter(|s| s.tread == Some(TreadKind::Track)).count();
        }
        calls += body.calls.len();
        *labels.entry(label.to_string()).or_default() += 1;
    }
    eprintln!("{calls} calls, {contacts} wheels in contact, {stamps} stamps after ({tracks} of tracks): {labels:?}");
    assert!(contacts > 400, "{contacts} wheels in contact");
    assert!(stamps > 100 && tracks > 10, "{stamps} stamps after, {tracks} of tracks");
}

fn q4(v: &Value) -> DQuat {
    DQuat::from_xyzw(f(&v[0]), f(&v[1]), f(&v[2]), f(&v[3]))
}

#[test]
fn parts_are_posed_on_their_chassis_as_the_oracles() {
    let g = golden();
    let bits3 = |a: DVec3, b: &Value, at: &str| assert!((0..3).all(|k| a[k].to_bits() == f(&b[k]).to_bits()), "{at}: {a:?} against {b}");
    let bitsq = |a: DQuat, b: &Value, at: &str| {
        assert!([a.x, a.y, a.z, a.w].iter().zip(b.as_array().unwrap()).all(|(x, y)| x.to_bits() == f(y).to_bits()), "{at}: {a:?} against {b}")
    };
    // (a carried part's rest, as the Vehicles constructor makes it)
    let rests = g["rests"].as_array().unwrap();
    assert!(rests.len() >= 3, "the tank's two tracks and the plane's propeller");
    for r in rests {
        let at = format!("{}'s {}", r["vehicle"], r["part"]);
        let (offset, rotation) = part_rest(v3(&r["position"]), q4(&r["rotation"]), v3(&r["partPosition"]), q4(&r["partRotation"]), v3(&r["dims"]));
        bits3(offset, &r["offset"], &at);
        bitsq(rotation, &r["rest"], &at);
    }
    for (k, c) in g["poses"].as_array().unwrap().iter().enumerate() {
        let at = format!("pose {k}");
        let (p, q) = (v3(&c["chassis"]["position"]), q4(&c["chassis"]["rotation"]));
        let w = WheelSpec { at: [f(&c["w"]["at"][0]), f(&c["w"]["at"][1]), f(&c["w"]["at"][2])], radius: 0.3, width: 0.2, ..Default::default() };
        let s = &c["s"];
        let state = WheelState {
            steer: f(&s["steer"]),
            spin: f(&s["spin"]),
            length: f(&s["length"]),
            camber: s["camber"].as_f64().unwrap_or(0.0),
            pushed: opt3(&s["pushed"]),
            ..Default::default()
        };
        let dims = v3(&c["dims"]);
        let (wp, wq) = wheel_pose(p, q, &w, &state, dims);
        bits3(wp, &c["wheel"][0], &format!("{at}: wheel"));
        bitsq(wq, &c["wheel"][1], &format!("{at}: wheel"));
        let (pp, pq) = part_pose(p, q, (v3(&c["rest"]["offset"]), q4(&c["rest"]["rotation"])), f(&c["angle"]), dims);
        bits3(pp, &c["part"][0], &format!("{at}: part"));
        bitsq(pq, &c["part"][1], &format!("{at}: part"));
    }
}
