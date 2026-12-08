//! The scene `test-vehicles` in the world: its car, tank and plane made from their `vehicle` (masses scaled to their specs, their
//! wheels' and carried parts mounted without bodies), the car settled on its wheels in the crest's snow then driven: it gathers speed
//! as the oracle's does (its run: 3.9 m/s after 1.2 s, 10.3 m/s after 3.2 s at full throttle, `tools/oracle/dump_wheels.mjs`) and
//! leaves ruts (cells pressed, packed snow under them). Behaviour, not trajectories: the port's Rapier is not the oracle's.

use std::path::Path;

use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

#[test]
fn the_scenes_vehicles_drive_and_leave_ruts() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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
    // (its wheels' parts on their hubs: the end of each suspension under its hard point)
    let v = &w.vehicles[idx];
    let (p, q) = (w.objects[oid].position, w.objects[oid].rotation);
    for m in &v.parts {
        let i = m.wheel.unwrap();
        let part = &w.objects[m.object];
        let centre = part.position + tp_physics::vehicles::rotate(m.dims * 0.005, part.rotation);
        let at = glam::DVec3::from_array(v.spec.wheels[i].at) - glam::DVec3::Y * v.wheels[i].length;
        let hub = p + tp_physics::vehicles::rotate(at, q);
        assert!((centre - hub).length() < 1e-9, "wheel {i}'s part at {centre:?}, its hub at {hub:?}");
    }
    eprintln!("speeds {speeds:?}, ruts {ruts} cells, {:?}", w.vehicles_state.imprinted);
}

/// A walker on the crest's snow leaves its footfalls (`Character::footfalls`, pressed after the step): the same world without it
/// presses only its parked vehicles' settling.
#[test]
fn a_walker_leaves_footprints_in_the_snow() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let run = |walker: bool| {
        let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-vehicles", &FsAssetSource::new(scenes)).unwrap());
        let at = glam::DVec3::new(40.0, 0.0, -10.0);
        w.focus = at;
        w.terrain.preload_around(at, 0, 256);
        w.refresh_statics();
        let ground = w.terrain.ground_height_m(at.x, at.z);
        let aid = walker.then(|| w.spawn_humanoid(glam::DVec3::new(at.x, ground + 0.02, at.z), 0.0));
        if let Some(a) = aid.and_then(|id| w.actors.get_mut(id)) {
            a.walk_dir = [0.0, 1.0];
            a.walk_speed = 1.6;
        }
        for _ in 0..240 {
            w.step(FIXED_DT);
        }
        let walked = aid.and_then(|id| w.actors.get_mut(id)).map(|a| a.character.state.position.z - at.z);
        (w.vehicles_state.imprinted, walked)
    };
    let (alone, _) = run(false);
    let (with, walked) = run(true);
    let walked = walked.unwrap();
    assert!(walked > 3.0, "it walked {walked} m");
    // (a footfall every half stride: strides of 0.74 m at 1.6 m/s, the first after half of one)
    let soles = with.stamps - alone.stamps;
    let cells = with.cells - alone.cells;
    assert!(soles as f64 >= (walked / 0.74).floor() && soles as f64 <= walked / 0.74 + 2.0, "{soles} footfalls over {walked} m");
    assert!(cells > 200 * soles, "{cells} cells pressed by {soles} footfalls");
    eprintln!("walked {walked:.2} m: {soles} footfalls, {cells} cells");
}
