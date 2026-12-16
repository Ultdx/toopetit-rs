//! The game SDK's controllers on a world of the oracle's models and vehicles (skipped without the oracle's scenes): a character walked
//! by the player's controls, its jump, its stop; a vehicle of another scene spawned in a bare world, driven, got into and out of with a
//! character, removed; the folder's vehicles found.

use std::path::Path;

use glam::DVec3;
use tp_scene::FsAssetSource;
use tp_scene::models::read_scene_model;
use tp_scene::vehicles::{read_scene_vehicle, scene_vehicles};
use tp_sdk::game::camera::CameraRig;
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::{characters, spawn_character};
use tp_sdk::game::input::Controls;
use tp_sdk::game::vehicle::{Pilot, VehicleKind, nearest_vehicle, vehicles};
use tp_voxel::Palette;
use tp_world::{FIXED_DT, VoxelWorld};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// A flat ground (`new_empty`), its columns 20 m around the origin loaded.
fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    for cz in -32..32 {
        for cx in -32..32 {
            w.terrain.ensure_column(cx, cz, 0);
        }
    }
    w.refresh_statics();
    w
}

fn oracle() -> Option<FsAssetSource> {
    Path::new(SCENES).is_dir().then(|| FsAssetSource::new(SCENES)).or_else(|| {
        eprintln!("the oracle's scenes not found: skipped");
        None
    })
}

/// The humanoid of `test-models` standing at the origin, as `id`.
fn with_humanoid(w: &mut VoxelWorld, source: &FsAssetSource, id: &str) {
    let m = read_scene_model("test-models", "human", source).unwrap().expect("test-models' humanoid");
    w.add_model(&m).unwrap();
    spawn_character(w, id, "human", None, DVec3::new(0.0, 0.05, 0.0), 0.0).unwrap();
}

fn step(w: &mut VoxelWorld, ctl: &mut CharacterController, c: &Controls, n: usize) {
    for _ in 0..n {
        ctl.before_step(w, c).unwrap();
        w.step(FIXED_DT);
        ctl.after_step(w);
    }
}

#[test]
fn a_character_runs_where_the_view_looks_jumps_and_stops() {
    let Some(source) = oracle() else { return };
    let mut w = world();
    with_humanoid(&mut w, &source, "hero");
    let mut ctl = CharacterController::new("hero");
    step(&mut w, &mut ctl, &Controls::default(), 30);
    let start = character_state(&w, "hero").unwrap().feet;
    // (forward with the view turned to +x: yaw π/2)
    let run = Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() };
    step(&mut w, &mut ctl, &run, 60);
    let ran = character_state(&w, "hero").unwrap();
    let moved = ran.feet - start;
    assert!(moved.x > 2.5 && moved.z.abs() < 0.5, "a second's run along +x at 4.2 m/s: {moved}");
    assert!((ran.heading - 90.0).abs() < 20.0, "turned along its way: {}", ran.heading);
    // (a jump: its feet rise, then land)
    let jump = Controls { jump: true, ..run };
    let before = ran.feet.y;
    let mut top = before;
    for k in 0..40 {
        step(&mut w, &mut ctl, if k < 2 { &jump } else { &run }, 1);
        top = top.max(character_state(&w, "hero").unwrap().feet.y);
    }
    assert!(top > before + 0.3, "jumped: {before} to {top}");
    // (let go: it stops where it is)
    step(&mut w, &mut ctl, &Controls::default(), 30);
    let still = character_state(&w, "hero").unwrap().feet;
    step(&mut w, &mut ctl, &Controls::default(), 30);
    let after = character_state(&w, "hero").unwrap().feet;
    assert!((after - still).length() < 0.05, "stopped: {still} then {after}");
    // (the camera's feet between two steps)
    let (a, b) = (ctl.feet(0.0).unwrap(), ctl.feet(1.0).unwrap());
    // (where they are drawn: the height it landed at is eased, what is left of it a second later some two millimetres)
    let left = b - after;
    println!("{:.2} mm left of its landing", left.length() * 1e3);
    assert!(left.length() < 0.004 && left.with_y(0.0).length() < 1e-9 && (a - b).length() < 0.2, "{left}");
    // (the third person: its full 2.8 m behind the head on open ground, whichever way the view turns: the character's own parts never
    // pull it in)
    let mut rig = CameraRig::default();
    for k in 0..8 {
        let yaw = k as f64 * std::f64::consts::FRAC_PI_4;
        let v = rig.view(&w, "hero", after, yaw, -0.2, 1.0);
        let head = after + DVec3::Y * rig.height + DVec3::new(yaw.cos(), 0.0, yaw.sin()) * rig.shoulder;
        assert!((v.eye.distance(head) - rig.distance).abs() < 1e-6, "turned {yaw}: {} m back", v.eye.distance(head));
    }
}

#[test]
fn a_vehicle_of_another_scene_is_spawned_driven_and_left() {
    let Some(source) = oracle() else { return };
    let found = scene_vehicles(&source);
    for kind in ["wheels", "tracks", "plane"] {
        assert!(found.iter().any(|e| e.kind == kind), "a vehicle on {kind} in the folder: {found:?}");
    }
    let mut w = world();
    with_humanoid(&mut w, &source, "driver");
    let kit = read_scene_vehicle("test-vehicles", "car", &source, (*w.palette).clone()).unwrap().expect("test-vehicles' car");
    assert_eq!(kit.objects[0].id, "car");
    assert!(kit.objects.len() >= 5, "the car and its wheels: {}", kit.objects.len());
    // (its front to +x, beside the driver)
    let added = w.add_vehicle(&kit, "my-car", DVec3::new(4.0, 0.0, 0.0), 90.0).unwrap();
    let list = vehicles(&w);
    assert_eq!(list.len(), 1);
    assert_eq!((list[0].name.as_str(), list[0].kind, list[0].object), ("my-car", VehicleKind::Wheels, added.object));
    assert!(w.add_vehicle(&kit, "my-car", DVec3::ZERO, 0.0).is_err(), "one name, one vehicle");
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let parked = w.objects[added.object].position;
    // (the driver gets in: the scene's car has no seat of its own, the world gave it one; the driver rides it, in the world)
    let near = nearest_vehicle(&w, DVec3::new(0.0, 1.0, 0.0), 6.0).expect("the car near the driver");
    let mut pilot = Pilot::enter(&mut w, near, Some("driver")).unwrap();
    w.step(FIXED_DT);
    let over_the_car = |w: &tp_world::VoxelWorld| {
        let s = character_state(w, "driver").expect("the driver in the world");
        let (lo, hi) = w.objects[added.object].world_aabb();
        assert!(s.riding && s.feet.x > lo.x && s.feet.x < hi.x && s.feet.z > lo.z && s.feet.z < hi.z, "riding over the car: {s:?} in {lo}..{hi}");
        assert!(s.feet.y > lo.y && s.feet.y < hi.y, "its hips in the car, the rest out: {} in {}..{}", s.feet.y, lo.y, hi.y);
    };
    over_the_car(&w);
    assert!(characters(&w).iter().any(|c| c.id == "driver" && c.riding), "listed, riding");
    let go = Controls { forward: 1.0, ..Default::default() };
    for _ in 0..180 {
        pilot.before_step(&mut w, &go, FIXED_DT).unwrap();
        w.step(FIXED_DT);
    }
    let drove = w.objects[added.object].position - parked;
    assert!(drove.x > 2.0 && drove.z.abs() < 1.5, "three seconds of throttle along +x: {drove}");
    over_the_car(&w);
    let view = pilot.view(&w).unwrap();
    assert!(view.speed > 1.0, "{view:?}");
    // (the chase view its full distance back: the ray goes through the car, its wheels and its driver)
    let mut rig = CameraRig::default();
    let chase = rig.chase(&w, pilot.vehicle.object, view.target, view.distance, view.heading, -0.3, 1.0);
    assert!((chase.eye.distance(view.target + DVec3::Y * 0.6) - view.distance).abs() < 1e-6, "{chase:?} for {view:?}");
    // (looking up, the view backs down into the ground: pulled in over it, though its ray starts inside the car)
    let ground = w.raycast(DVec3::new(0.0, 5.0, 0.0), DVec3::NEG_Y, 30.0).expect("the ground").point.y;
    let mut rig = CameraRig::default();
    let low = rig.chase(&w, pilot.vehicle.object, view.target, view.distance, view.heading, 0.5, 1.0);
    let back = low.eye.distance(view.target + DVec3::Y * 0.6);
    assert!(low.eye.y > ground && back > 0.5 && back < view.distance - 1.0, "over the ground ({ground}): {low:?} for {view:?}");
    let out = pilot.leave(&mut w).expect("a place beside the car");
    let back = character_state(&w, "driver").expect("the driver back out");
    assert!((back.feet - out).length() < 0.5, "{} at {out}", back.feet);
    let car = w.objects[added.object].world_aabb();
    assert!(out.distance(DVec3::new((car.0.x + car.1.x) * 0.5, out.y, (car.0.z + car.1.z) * 0.5)) < 4.0, "beside it: {out}");
    // (taken away with its wheels)
    let n = w.objects.len();
    assert!(w.remove_vehicle("my-car"));
    assert!(vehicles(&w).is_empty() && w.objects.len() <= n - 5);
}

/// Put in the air, or its keys let go while it falls, a character comes down to the ground, its feet told all the way.
#[test]
fn a_character_let_go_in_the_air_comes_down() {
    let Some(source) = oracle() else { return };
    let mut w = world();
    with_humanoid(&mut w, &source, "hero");
    let ground = w.raycast(DVec3::new(4.0, 5.0, 4.0), DVec3::NEG_Y, 30.0).expect("the ground").point.y;
    let put = |w: &mut tp_world::VoxelWorld, y: f64| {
        let command = serde_json::json!({ "type": "actor/v1", "id": "hero", "revive": { "position": [0.0, y, 0.0] } });
        assert!(!matches!(w.apply_command(tp_world::Command::ModelActor(command)), tp_world::CommandOutcome::Refused(_)));
    };
    // (never asked to move)
    put(&mut w, ground + 3.0);
    let mut ctl = CharacterController::new("hero");
    step(&mut w, &mut ctl, &Controls::default(), 12);
    let falling = character_state(&w, "hero").unwrap();
    assert!(!falling.grounded && falling.feet.y < ground + 2.95 && falling.feet.y > ground + 0.5, "on its way: {falling:?}");
    step(&mut w, &mut ctl, &Controls::default(), 90);
    let down = character_state(&w, "hero").unwrap();
    assert!(down.grounded && (down.feet.y - ground).abs() < 0.03, "{down:?} for a ground at {ground}");
    // (running, then let go half way down)
    put(&mut w, ground + 3.0);
    let mut ctl = CharacterController::new("hero");
    step(&mut w, &mut ctl, &Controls { forward: 1.0, ..Default::default() }, 20);
    let let_go = character_state(&w, "hero").unwrap().feet;
    assert!(let_go.y > ground + 1.0, "{let_go}");
    step(&mut w, &mut ctl, &Controls::default(), 90);
    let down = character_state(&w, "hero").unwrap();
    assert!(down.grounded && (down.feet.y - ground).abs() < 0.03, "{down:?} let go at {let_go}");
    assert!((down.feet - let_go).with_y(0.0).length() < 0.2, "straight down: {let_go} to {}", down.feet);
    // (put back up, in the same hands)
    put(&mut w, ground + 3.0);
    step(&mut w, &mut ctl, &Controls::default(), 90);
    let down = character_state(&w, "hero").unwrap();
    assert!(down.grounded && (down.feet.y - ground).abs() < 0.03, "{down:?} once made again");
}
