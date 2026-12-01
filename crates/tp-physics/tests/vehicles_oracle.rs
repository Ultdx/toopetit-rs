//! A vehicle's pure parts as the oracle's (`vehicles.ts`), against `tools/oracle/dump_prints.mjs` (`tests/data/prints.json.gz`, the
//! scene `test-vehicles`):
//! - `pilotControls`: a car, a tank and a plane on an autopilot's looped path (each step's centre, rotation, velocity, spin and
//!   contact as the oracle's adapter gave them, the controls and the point it set), and 600 cases drawn at random;
//! - `resample` through `Vehicles.command` (the paths of those three);
//! - a tracked vehicle's drive and held speeds (`trackDrive`, `trackSpeeds`), a plane's air (`aero`), a tyre's grip on each entry.
//!
//! Every number to the bit (no `Math.pow` in them): `atan2`, `atan`, `asin` are fdlibm's (the `libm` crate's, as V8's), `sin` and `cos`
//! V8's own (`tp_math::js_sin`, `js_cos`).

use std::io::Read;

use glam::{DQuat, DVec3};
use serde_json::Value;
use tp_physics::{
    GripTable, Pilot, VehicleCommand, VehicleControls, VehicleSpec, Vehicle, aero, pilot_controls, track_drive, track_speeds,
};
use tp_voxel::Palette;

fn golden() -> Value {
    let mut raw = Vec::new();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/prints.json.gz");
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_end(&mut raw).unwrap();
    serde_json::from_slice(&raw).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("a number: {v}"))
}
fn v3(v: &Value) -> DVec3 {
    DVec3::new(f(&v[0]), f(&v[1]), f(&v[2]))
}
fn path(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(|p| p.as_array().unwrap().iter().map(f).collect()).collect()
}

/// The scene's vehicles' specs (`test-vehicles.json`), as the oracle's scene gives them.
fn specs() -> Option<Vec<(String, VehicleSpec)>> {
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

fn same_controls(c: &VehicleControls, next: i64, w: &Value, at: &str) {
    for (name, a) in [("throttle", c.throttle), ("brake", c.brake), ("steer", c.steer), ("pitch", c.pitch), ("roll", c.roll), ("yaw", c.yaw)] {
        assert_eq!(a.to_bits(), f(&w[name]).to_bits(), "{at}: {name} {a} against {}", w[name]);
    }
    assert_eq!(next, w["next"].as_i64().unwrap(), "{at}: the point it heads for");
}

#[test]
fn the_autopilots_controls_are_the_oracles() {
    let Some(specs) = specs() else {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    };
    let g = golden();
    let spec = |id: &str| &specs.iter().find(|(k, _)| k == id).unwrap().1;
    let resampled = &g["resampled"];
    let mut n = 0;
    for (label, list) in [("recorded", &g["pilots"]), ("random", &g["randomPilots"])] {
        for (k, r) in list.as_array().unwrap().iter().enumerate() {
            let id = r["id"].as_str().unwrap();
            let pace = r["pace"].as_f64().unwrap_or_else(|| f(&resampled[id]["pace"]));
            let mut pilot = Pilot { path: path(&resampled[id]["resampled"]), next: r["next"].as_i64().unwrap(), pace };
            let mut c = VehicleControls::default();
            let q = &r["q"];
            let q = DQuat::from_xyzw(f(&q[0]), f(&q[1]), f(&q[2]), f(&q[3]));
            pilot_controls(spec(id), &mut c, &mut pilot, v3(&r["centre"]), q, v3(&r["velocity"]), v3(&r["spin"]), r["grounded"].as_bool().unwrap());
            // (a car's and a tank's pitch, roll and yaw it never sets: 0, as the dump's; a plane's it sets in every branch)
            same_controls(&c, pilot.next, &r["out"], &format!("{label} {k} ({id})"));
            n += 1;
        }
    }
    assert!(n >= 3000, "{n} cases");
}

#[test]
fn a_paths_points_are_resampled_as_the_oracles() {
    let Some(specs) = specs() else {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    };
    let g = golden();
    for (id, r) in g["resampled"].as_object().unwrap() {
        let spec = specs.iter().find(|(k, _)| k == id).unwrap().1.clone();
        let mut v = Vehicle::new(Default::default(), rapier3d::prelude::RigidBodyHandle::invalid(), spec);
        v.command(&VehicleCommand { path: Some(Some(path(&r["path"]))), pace: Some(f(&r["pace"])), ..Default::default() }).unwrap();
        let p = v.pilot.as_ref().unwrap();
        let want = path(&r["resampled"]);
        assert_eq!(p.path.len(), want.len(), "{id}: points");
        for (k, (a, b)) in p.path.iter().zip(&want).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{id}: point {k} {a:?} against {b:?}");
        }
        assert_eq!((p.next, p.pace), (-1, f(&r["pace"])), "{id}");
    }
}

#[test]
fn tracks_air_and_grips_are_the_oracles() {
    let Some(specs) = specs() else {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    };
    let g = golden();
    let s = &g["small"];
    let bits = |a: f64, b: &Value, at: &str| assert_eq!(a.to_bits(), f(b).to_bits(), "{at}: {a} against {b}");
    for r in s["trackDrive"].as_array().unwrap() {
        let c = VehicleControls { throttle: f(&r[0]), steer: f(&r[1]), ..Default::default() };
        let [l, rt] = track_drive(&c);
        bits(l, &r[2], "trackDrive left");
        bits(rt, &r[3], "trackDrive right");
    }
    for r in s["trackSpeeds"].as_array().unwrap() {
        let c = VehicleControls { throttle: f(&r[0]), steer: f(&r[1]), ..Default::default() };
        let [l, rt] = track_speeds(&c, f(&r[2]), f(&r[3]), f(&r[4]), 0.8);
        bits(l, &r[5], "trackSpeeds left");
        bits(rt, &r[6], "trackSpeeds right");
    }
    let plane = &specs.iter().find(|(k, _)| k == "airplane").unwrap().1;
    for (k, r) in s["aero"].as_array().unwrap().iter().enumerate() {
        let c = &r["c"];
        let ctl = VehicleControls { throttle: f(&c["throttle"]), steer: f(&c["steer"]), brake: 0.0, pitch: f(&c["pitch"]), roll: f(&c["roll"]), yaw: f(&c["yaw"]) };
        let (force, torque, alpha) = aero(plane, v3(&r["v"]), v3(&r["w"]), &ctl, 1.225);
        let at = format!("aero {k}");
        for a in 0..3 {
            bits(force[a], &r["force"][a], &at);
            bits(torque[a], &r["torque"][a], &at);
        }
        bits(alpha, &r["alpha"], &at);
    }
    let grips = GripTable::from_palette(&Palette::new());
    for r in s["grip"].as_array().unwrap() {
        let m = r[0].as_u64().unwrap() as u8;
        if (m as usize) < Palette::new().len() {
            bits(grips.of(m), &r[1], &format!("grip of entry {m}"));
        }
    }
}
