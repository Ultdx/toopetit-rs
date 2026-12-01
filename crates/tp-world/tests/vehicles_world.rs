//! The scene `test-vehicles` in the world: its car, tank and plane made from their `vehicle` (masses scaled to their specs, their
//! wheels' and carried parts mounted without bodies), the car settled on its wheels in the crest's snow then driven: it gathers speed
//! as the oracle's does (its run: 3.9 m/s after 1.2 s, 10.3 m/s after 3.2 s at full throttle, `tools/oracle/dump_wheels.mjs`) and
//! leaves ruts (cells pressed, packed snow under them). Behaviour, not trajectories: the port's Rapier is not the oracle's.

use std::path::Path;

use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

#[test]
fn the_scenes_vehicles_drive_and_leave_ruts() {
    let scenes = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-vehicles", &FsAssetSource::new(scenes)).unwrap());
    assert_eq!(w.vehicles.len(), 3, "the car, the tank, the plane");
    let car = w.vehicle_named("car").expect("the car");
    let idx = w.vehicle_ids.iter().position(|&v| v == car).unwrap();
    let oid = w.vehicles[idx].id;
    assert!((w.objects[oid].mass - 1300.0).abs() < 1e-9, "the car weighs its spec's 1 300 kg: {}", w.objects[oid].mass);
    let body = w.physics.bodies.get(w.vehicles[idx].body).unwrap();
    assert!((body.mass() as f64 - 1300.0).abs() < 1.0, "its body too: {}", body.mass());
    assert_eq!(w.vehicles[idx].parts.len(), 4, "its four wheels mounted");
    for p in &w.vehicles[idx].parts {
        assert!(w.objects[p.object].body.is_none(), "{}: no body of its own", w.objects[p.object].name);
    }
    let tank = w.vehicles.iter().find(|v| w.objects[v.id].name == "tank").unwrap();
    assert!((w.objects[tank.id].mass - 30000.0).abs() < 1e-9 && tank.parts.len() == 2, "the tank: 30 t, its two tracks carried");
    let start = w.objects[oid].position;
    w.focus = start;
    w.terrain.preload_around(start, 0, 256);
    // (settled on its springs)
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let v = &w.vehicles[idx];
    assert_eq!(v.wheels.iter().filter(|s| s.contact).count(), 4, "on its four wheels: {:?}", v.wheels.iter().map(|s| (s.contact, s.length)).collect::<Vec<_>>());
    assert!(v.speed.abs() < 0.3, "parked, it stays: {} m/s", v.speed);
    let settled = w.objects[oid].position;
    assert!((settled - start).length() < 0.5, "settled where it stood: {start:?} → {settled:?}");
    let pressed = w.vehicles_state.imprinted.cells;
    w.apply_command(Command::Vehicle { vehicle_id: car, command: tp_physics::VehicleCommand { throttle: Some(1.0), ..Default::default() } });
    let mut speeds = Vec::new();
    for i in 0..192 {
        w.focus = w.objects[oid].position;
        w.step(FIXED_DT);
        if i == 71 || i == 191 {
            speeds.push(w.vehicles[idx].speed);
        }
    }
    let up = tp_physics::vehicles::rotate(glam::DVec3::Y, w.objects[oid].rotation);
    assert!(up.y > 0.9, "upright: {up:?}");
    assert!(speeds[0] > 2.0 && speeds[0] < 6.0, "after 1.2 s: {} m/s (the oracle's 3.9)", speeds[0]);
    assert!(speeds[1] > 6.0 && speeds[1] < 14.0, "after 3.2 s: {} m/s (the oracle's 10.3)", speeds[1]);
    let ruts = w.vehicles_state.imprinted.cells - pressed;
    assert!(ruts > 5_000, "its ruts: {ruts} cells");
    eprintln!("speeds {speeds:?}, ruts {ruts} cells, {:?}", w.vehicles_state.imprinted);
}
