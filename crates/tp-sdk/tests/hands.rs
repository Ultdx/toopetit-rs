//! The game SDK's hands: a torch carried, a body grabbed and thrown, blocks built into a construction and taken away; a character
//! crouching; a vehicle's telemetry and cockpit view; a tank's gun. On a bare world; the character, the car and the tank of the oracle's
//! scenes (skipped without them).

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_scene::FsAssetSource;
use tp_scene::models::read_scene_model;
use tp_scene::vehicles::read_scene_vehicle;
use tp_sdk::game::camera::{CameraRig, ViewMode};
use tp_sdk::game::character::{CROUCH_CAPSULE, CharacterController, character_state};
use tp_sdk::game::characters::{remove_character, spawn_character};
use tp_sdk::game::construction::Construction;
use tp_sdk::game::events::GameEvent;
use tp_sdk::game::grab::grab;
use tp_sdk::game::held::{Gesture, HeldPose, HeldShape, HeldSpec, HeldTool, Holder, hold_custom, hold_torch};
use tp_sdk::game::input::Controls;
use tp_sdk::game::tools::Aim;
use tp_sdk::game::torches::TorchLook;
use tp_sdk::game::turret::Turret;
use tp_sdk::game::vehicle::{Pilot, vehicles};
use tp_voxel::Palette;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, UndoMode, VoxelWorld};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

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

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

#[test]
fn a_body_is_grabbed_held_up_and_thrown() {
    let mut w = world();
    let stone = w.palette.material_index("stone").unwrap();
    let crate_ = match w.apply_command(Command::AddBlock {
        name: "crate".into(),
        origin: DVec3::new(-0.15, 0.02, 1.85),
        rotation: DQuat::IDENTITY,
        dims_cm: [30, 30, 30],
        material: stone,
        mode: Mode::Rigid,
        undo: UndoMode::None,
    }) {
        CommandOutcome::Spawned(o) => o,
        o => panic!("{o:?}"),
    };
    steps(&mut w, 30);
    let low = w.objects[crate_].position.y;
    // (from the eye 1.6 m up, toward the crate 2 m ahead: taken, held where it was met, then raised by aiming higher)
    let aim = Aim { from: DVec3::new(0.0, 1.6, 0.0), dir: DVec3::new(0.0, -1.35, 2.0).normalize(), reach: 6.0 };
    let g = grab(&mut w, &aim).expect("the crate taken");
    assert_eq!(g.object, crate_);
    let up = Aim { dir: DVec3::new(0.0, 0.2, 1.0).normalize(), ..aim };
    for _ in 0..90 {
        g.hold(&mut w, &up);
        w.step(FIXED_DT);
    }
    let high = w.objects[crate_].position.y;
    assert!(high > low + 1.0, "held up: {low} to {high}");
    g.release(&mut w, DVec3::Z, 8.0);
    w.step(FIXED_DT);
    let v = w.objects[crate_].velocity;
    assert!(v.z > 5.0, "thrown along +z: {v}");
    assert!(grab(&mut w, &Aim { dir: DVec3::NEG_Y, ..aim }).is_err(), "the ground is not taken");
}

#[test]
fn blocks_are_built_into_a_construction_and_taken_away() {
    let mut w = world();
    let down = Aim { from: DVec3::new(0.5, 2.0, 0.5), dir: DVec3::NEG_Y, reach: 6.0 };
    let k = Construction::new(&mut w, Some("house"), DVec3::new(0.5, 0.0, 0.5), "stone").unwrap();
    assert!(k.holds(DVec3::new(0.5, 0.1, 0.5)) && !k.holds(DVec3::new(30.0, 0.0, 0.0)));
    let cells = k.place_block(&mut w, &down, 0.2, "stone").expect("a block on the ground");
    assert_eq!(cells, 20 * 20 * 20, "a 20 cm block");
    // (the next one on top of it: the aim meets the block's top)
    assert_eq!(k.place_block(&mut w, &down, 0.2, "stone").unwrap(), 8000, "a second block on the first");
    let top = w.raycast(down.from, down.dir, 6.0).unwrap().point.y;
    assert!((top - 0.4).abs() < 0.02, "two blocks high: {top}");
    assert_eq!(k.remove_block(&mut w, &down, 0.2).unwrap(), 8000, "the top block taken away");
    assert!(k.place_block(&mut w, &Aim { from: DVec3::new(40.0, 2.0, 0.5), ..down }, 0.2, "stone").is_err(), "outside it");
}

#[test]
fn a_character_carries_a_torch_crouches_and_drives_with_its_telemetry() {
    let Some(source) = oracle() else { return };
    let mut w = world();
    let m = read_scene_model("test-models", "human", &source).unwrap().unwrap();
    w.add_model(&m).unwrap();
    spawn_character(&mut w, "hero", "human", None, DVec3::new(0.0, 0.05, 0.0), 0.0).unwrap();
    let mut ctl = CharacterController::new("hero");
    let torch = hold_torch(&mut w, "hero", &TorchLook::default()).unwrap();
    let o = &w.objects[torch.object];
    assert!(o.body.is_none() && o.mode == Mode::Kinematic && o.lights.len() == 1, "held: no body, a light");
    let run = Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() };
    for _ in 0..60 {
        ctl.before_step(&mut w, &run).unwrap();
        w.step(FIXED_DT);
        ctl.after_step(&w);
        assert!(torch.after_step(&mut w));
    }
    let feet = character_state(&w, "hero").unwrap().feet;
    let (lit, ..) = w.objects[torch.object].world_lights().next().unwrap();
    assert!((lit - feet).length() < 2.0 && lit.y > feet.y + 0.5, "the torch carried: its flame at {lit}, the feet at {feet}");
    // (crouched: its capsule lowered, the first person's eyes with it; up again)
    let crouch = Controls { crouch: true, ..Default::default() };
    for _ in 0..10 {
        ctl.before_step(&mut w, &crouch).unwrap();
        w.step(FIXED_DT);
    }
    assert_eq!(character_state(&w, "hero").unwrap().height, CROUCH_CAPSULE[0]);
    let mut rig = CameraRig::default();
    rig.mode = ViewMode::FirstPerson;
    let eye = rig.view(&w, "hero", feet, 0.0, 0.0, 1.0 / 60.0).eye;
    assert!((eye.y - feet.y - (CROUCH_CAPSULE[0] - 0.1)).abs() < 1e-9, "crouched eyes: {eye}");
    for _ in 0..10 {
        ctl.before_step(&mut w, &Controls::default()).unwrap();
        w.step(FIXED_DT);
    }
    assert_eq!(character_state(&w, "hero").unwrap().height, 1.7, "standing again");
    // (the character gone, its torch has no hand: put away)
    remove_character(&mut w, "hero");
    assert!(!torch.after_step(&mut w));
    let oid = torch.object;
    torch.put_away(&mut w);
    assert!(!w.objects.contains_key(oid));
    // (a car: its wheels' turns at its speed, its damage after a blast on it, the cockpit over its front)
    let kit = read_scene_vehicle("test-vehicles", "car", &source, (*w.palette).clone()).unwrap().unwrap();
    let added = w.add_vehicle(&kit, "car", DVec3::new(4.0, 0.0, 0.0), 0.0).unwrap();
    steps(&mut w, 60);
    let car = vehicles(&w).remove(0);
    let mut p = Pilot::enter(&mut w, car, None).unwrap();
    for _ in 0..120 {
        p.before_step(&mut w, &Controls { forward: 1.0, ..Default::default() }, FIXED_DT).unwrap();
        w.step(FIXED_DT);
    }
    let v = p.view(&w).unwrap();
    assert!(v.wheel_rpm.is_some_and(|r| r > 30.0) && v.damage == 0.0, "{v:?}");
    let blast = Command::Explode { center: v.target, radius_m: 0.6, force: 1600.0, ignite: false, seed: 3 };
    w.apply_command(blast);
    assert!(p.view(&w).unwrap().damage > 0.0, "damaged by the blast");
    let mut rig = CameraRig::default();
    rig.mode = ViewMode::FirstPerson;
    let cockpit = rig.chase(&w, added.object, v.target, v.distance, v.heading, 0.0, 1.0);
    let (lo, hi) = w.objects[added.object].world_aabb();
    assert!(cockpit.eye.y > hi.y - 0.2 && cockpit.eye.x > lo.x && cockpit.eye.x < hi.x, "over the car: {} in {lo}..{hi}", cockpit.eye);
}

#[test]
fn a_games_own_tools_are_held_one_in_each_hand() {
    let Some(source) = oracle() else { return };
    let mut w = world();
    let m = read_scene_model("test-models", "human", &source).unwrap().unwrap();
    w.add_model(&m).unwrap();
    spawn_character(&mut w, "hero", "human", None, DVec3::new(0.0, 0.05, 0.0), 0.0).unwrap();
    let parts = |v: serde_json::Value| HeldShape::Parts(serde_json::from_value(v).unwrap());
    // (a spear 2 m long gripped in its middle, pointing forward; a shield on the left side)
    let mut spear = HeldSpec::new(parts(serde_json::json!({ "parts": [{ "at": [0, 0, 0], "size": [3, 200, 3], "material": "wood" }] })), DVec3::new(0.015, 1.0, 0.015));
    spear.third.rotation = glam::DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    (spear.gesture, spear.duration) = (Gesture::Thrust, 0.5);
    let mut shield = HeldSpec::new(parts(serde_json::json!({ "parts": [{ "at": [0, 0, 0], "size": [60, 60, 4], "material": "wood" }] })), DVec3::new(0.3, 0.3, 0.02));
    (shield.holder, shield.gesture) = (Holder::LeftHand, Gesture::Still);
    shield.third = HeldPose { offset: DVec3::new(0.1, 0.0, 0.0), rotation: glam::DQuat::IDENTITY };
    let mut spear = hold_custom(&mut w, "hero", &spear).unwrap();
    let mut held = hold_custom(&mut w, "hero", &shield).unwrap();
    assert!(w.objects[spear.object].name != w.objects[held.object].name && spear.kind.is_none());
    let middle = |w: &VoxelWorld, t: &HeldTool| {
        let o = &w.objects[t.object];
        o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005)
    };
    // (an actor of heading 0 looks along +z, its left is +x)
    let (s0, h0) = (middle(&w, &spear), middle(&w, &held));
    assert!(h0.x > s0.x + 0.2, "one in each hand: {s0} {h0}");
    let tip = w.objects[spear.object].rotation * DVec3::Y;
    assert!(tip.z > 0.999, "the spear forward: {tip}");
    spear.trigger_swing();
    spear.tick_gesture(0.25);
    assert!(spear.after_step(&mut w));
    let s1 = middle(&w, &spear);
    assert!((s1 - s0 - DVec3::new(0.0, 0.0, 0.4)).length() < 1e-6, "thrust 40 cm forward: {}", s1 - s0);
    // (the shield raised by the game: its pose changed while it is held)
    held.third.offset = DVec3::new(-0.1, 0.2, 0.3);
    assert!(held.after_step(&mut w));
    assert!((middle(&w, &held) - h0 - DVec3::new(-0.2, 0.2, 0.3)).length() < 1e-6);
    let nothing = HeldSpec { holder: Holder::Part("tail".into()), ..shield };
    assert!(hold_custom(&mut w, "hero", &nothing).is_err(), "no such part");
    spear.put_away(&mut w);
    held.put_away(&mut w);
}

#[test]
fn a_tanks_gun_fires_past_it_and_reloads() {
    let Some(source) = oracle() else { return };
    let mut w = world();
    let kit = read_scene_vehicle("test-vehicles", "tank", &source, (*w.palette).clone()).unwrap().expect("test-vehicles' tank");
    let added = w.add_vehicle(&kit, "tank", DVec3::new(0.0, 0.0, -2.0), 0.0).unwrap();
    steps(&mut w, 30);
    let mut gun = Turret::on(&w, added.object).unwrap();
    let (lo, hi) = w.objects[added.object].world_aabb();
    let muzzle = gun.muzzle_now(&w).unwrap();
    assert!(muzzle.x > lo.x && muzzle.x < hi.x && muzzle.z > lo.z && muzzle.z < hi.z && muzzle.y > lo.y + 1.0, "its muzzle on it: {muzzle}");
    let x = (lo.x + hi.x) * 0.5;
    // (looking steeply down through it, the view meets the ground under it, and so would the muzzle's line: refused, the gun not fired)
    let from = DVec3::new(x, hi.y + 4.0, lo.z - 1.0);
    let down = Aim { from, dir: (DVec3::new(x, 0.0, (lo.z + hi.z) * 0.5) - from).normalize(), reach: 100.0 };
    let refused = gun.fire(&mut w, &down, 1).expect_err("under the tank");
    assert!(refused.starts_with("Too close") && gun.reloading(&w) == 0.0, "{refused}");
    // (from behind and over it, through it, to the ground 6 m past its front: the shell lands there, not on the tank)
    let from = DVec3::new(x, hi.y + 1.5, lo.z - 3.0);
    let aim = Aim { from, dir: (DVec3::new(x, 0.0, hi.z + 6.0) - from).normalize(), reach: 100.0 };
    let shot = gun.fire(&mut w, &aim, 1).expect("fired");
    assert!(shot.to.z > hi.z, "past the tank: {} beyond {}", shot.to, hi.z);
    let GameEvent::Blast { cells, radius, .. } = shot.blast else { panic!("{:?}", shot.blast) };
    assert!(cells > 1000 && radius == gun.radius, "a crater: {cells} cells");
    assert!(gun.fire(&mut w, &aim, 2).is_err() && gun.reloading(&w) > 1.0, "reloading");
    steps(&mut w, 95);
    assert_eq!(gun.reloading(&w), 0.0);
    // (looking down through it less steeply, as a chase view does, at the ground under its middle: the shell leaves the muzzle along the
    // view, and lands past its front)
    let mid = DVec3::new(x, 0.0, (lo.z + hi.z) * 0.5);
    let from = mid + DVec3::new(0.0, 5.5, -10.0);
    let chase = Aim { from, dir: (mid - from).normalize(), reach: 100.0 };
    let shot = gun.fire(&mut w, &chase, 3).expect("fired again, from its muzzle");
    assert!(shot.to.z > hi.z && shot.to.distance(shot.from) < 8.0, "past its front, from the muzzle: {} beyond {}", shot.to, hi.z);
}
