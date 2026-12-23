//! A model actor walking up to a rigid beam and through it after a change of policy.
use glam::{DQuat, DVec3, IVec3};
use std::path::Path;
use tp_physics::WalkerResponse;
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{FIXED_DT, Mode, VoxelWorld};

#[test]
fn the_controller_stops_at_a_blocking_beam_until_it_is_ignored() {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let mut scene = load_scene("test-shore", &source).unwrap();
    let d = &mut scene.description;
    (d.actors, d.water, d.terrain) = (None, None, None);
    d.objects.truncate(1);
    d.objects[0].dims = Some([400, 16, 300]);
    d.objects[0].position = [-2.0, -0.16, -1.5];
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.focus = DVec3::ZERO;
    w.refresh_statics();

    // (higher than a step: nearly still, it is met by its cells, and one lower is climbed)
    let mut beam = SparseVolume::new(IVec3::new(32, 64, 192));
    let wood = w.palette.material_index("wood").unwrap();
    for x in 0..2 {
        for y in 0..4 {
            for z in 0..12 {
                beam.set_uniform(BrickKey::new(x, y, z), wood);
            }
        }
    }
    let id = w.add_object("beam", Mode::Rigid, beam, DVec3::new(-0.16, 0.02, -0.96), DQuat::IDENTITY);
    let handle = w.objects[id].body.unwrap();
    assert!(w.physics.set_walker_response(handle, WalkerResponse::Block));
    spawn_character(&mut w, "hero", "human", Some("idle"), DVec3::new(-0.8, 0.02, 0.0), 90.0).unwrap();
    let mut ctrl = CharacterController::new("hero");
    ctrl.paces.run = 1.5;
    let c = Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() };
    let mut run = |w: &mut VoxelWorld, input: &Controls, frames| {
        for _ in 0..frames {
            ctrl.before_step(w, input).unwrap();
            w.step(FIXED_DT);
            ctrl.after_step(w);
        }
        character_state(w, "hero").unwrap().feet.x
    };
    run(&mut w, &Controls::default(), 30);
    let start = w.objects[id].position;
    let stopped = run(&mut w, &c, 48);
    assert!(w.physics.set_walker_response(handle, WalkerResponse::Ignore));
    let passed = run(&mut w, &c, 48);
    let moved = start.distance(w.objects[id].position);
    println!("walker stopped at {stopped:.3} m, passed to {passed:.3} m, beam moved {moved:.4} m");
    assert!((-0.41..-0.35).contains(&stopped) && passed > 0.7 && moved < 0.005);
}

/// One stands in the hollow of a heap of sticks, a way out before one: the boxes of its body fill it all and leave no way, its cells do once it hardly moves. A wall of it is still
/// in the way.
#[test]
fn a_body_that_hardly_moves_stops_a_walker_by_its_cells() {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let mut scene = load_scene("test-shore", &source).unwrap();
    let d = &mut scene.description;
    (d.actors, d.water, d.terrain) = (None, None, None);
    d.objects.truncate(1);
    d.objects[0].dims = Some([600, 16, 600]);
    d.objects[0].position = [-3.0, -0.16, -3.0];
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.focus = DVec3::ZERO;
    w.refresh_statics();

    let wood = w.palette.material_index("wood").unwrap();
    let mut heap = SparseVolume::new(IVec3::splat(200));
    let mut seed = 5u32;
    let mut draw = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed % 1000) / 1000.0
    };
    let mut put = |x: i32, y: i32, z: i32| {
        // (room to stand, 45 cm about the middle, and the way out of it, toward +x)
        let (dx, dz) = (x - 100, z - 100);
        if dx * dx + dz * dz > 45 * 45 && !(dx > 0 && dz.abs() < 42) {
            heap.set(x, y, z, wood);
        }
    };
    for _ in 0..90 {
        let mut end = || (std::f64::consts::TAU * draw(), 50.0 + 45.0 * draw(), 2.0 + 190.0 * draw());
        let [a, b] = [end(), end()].map(|(t, r, y)| DVec3::new(100.0 + r * t.cos(), y, 100.0 + r * t.sin()));
        for k in 0..=400 {
            let c = a.lerp(b, f64::from(k) / 400.0).as_ivec3();
            (0..8).for_each(|i| put(c.x + (i & 1), c.y + (i >> 1 & 1), c.z + (i >> 2)));
        }
    }
    // (its floor, a frame it stands on, and the wall behind)
    for i in 0..200 * 200 {
        let (a, b) = (i % 200, i / 200);
        if !(6..194).contains(&a) || !(6..194).contains(&b) {
            put(a, 0, b);
        }
        if (60..140).contains(&b) {
            put(48, a, b);
            put(49, a, b);
        }
    }
    let id = w.add_object("heap", Mode::Rigid, heap, DVec3::new(-1.0, 0.0, -1.0), DQuat::IDENTITY);
    // (as a piece cut off: its body in few boxes)
    let mut saved = w.save_object(id, true).unwrap();
    saved.fragment = true;
    w.remove_object(id);
    let id = w.load_object(&saved).unwrap();
    let handle = w.objects[id].body.unwrap();
    assert!(w.physics.set_walker_response(handle, WalkerResponse::Block));
    spawn_character(&mut w, "hero", "human", Some("idle"), DVec3::new(0.0, 0.0, 0.0), 90.0).unwrap();
    let mut ctrl = CharacterController::new("hero");
    ctrl.paces.run = 1.5;
    let mut run = |w: &mut VoxelWorld, [forward, yaw]: [f64; 2], frames| {
        for _ in 0..frames {
            ctrl.before_step(w, &Controls { forward, yaw, ..Default::default() }).unwrap();
            w.step(FIXED_DT);
            ctrl.after_step(w);
        }
        character_state(w, "hero").unwrap().feet
    };
    let feet = run(&mut w, [0.0, 0.0], 40);
    // (how far one goes toward the way out by its boxes, of two metres)
    let walker = tp_physics::WalkerState::new(feet, 0.22, 1.8, 0.35, 0.0);
    let way = |w: &VoxelWorld| w.physics.walker_displacement(&walker, 0, 2.0);
    w.physics.set_walker_by_cells(handle, false);
    let boxed = way(&w);
    w.step(FIXED_DT);
    assert_eq!(way(&w), 2.0, "met by its cells, no more by its boxes");
    run(&mut w, [0.0, 0.0], 40);
    let start = w.objects[id].position;
    let back = run(&mut w, [1.0, -std::f64::consts::FRAC_PI_2], 60);
    let out = run(&mut w, [1.0, std::f64::consts::FRAC_PI_2], 120);
    println!("{boxed:.2} m out by its boxes; back to {:.2} m, out to {:.2} m; the heap moved {:.4} m", back.x, out.x, start.distance(w.objects[id].position));
    assert!(boxed < 0.5 && (-0.35..-0.1).contains(&back.x) && out.x > 1.3);
    assert!(start.distance(w.objects[id].position) < 0.01);
}

/// A crate one leans on is met by its cells, by its box as soon as it moves, and by its cells again once it is down.
#[test]
fn a_body_is_met_by_its_boxes_while_it_moves() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    let wood = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new(IVec3::splat(100));
    (0..1_000_000).for_each(|i| v.set(i % 100, i / 100 % 100, i / 10_000, wood));
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    let id = w.add_object("crate", Mode::Rigid, v, DVec3::new(0.6, ground, -0.5), DQuat::IDENTITY);
    let handle = w.objects[id].body.unwrap();
    assert!(w.physics.set_walker_response(handle, WalkerResponse::Block));
    let walker = tp_physics::WalkerState::new(DVec3::Y * ground, 0.22, 1.8, 0.35, 0.0);
    let way = |w: &VoxelWorld| w.physics.walker_displacement(&walker, 0, 2.0);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    assert_eq!(way(&w), 2.0, "by its cells, which the world asks for");
    w.physics.bodies.get_mut(handle).unwrap().set_linvel([0.0, 1.5, 0.0].into(), true);
    w.step(FIXED_DT);
    assert!(way(&w) < 0.5, "by its box as it moves");
    for _ in 0..90 {
        w.step(FIXED_DT);
    }
    assert_eq!(way(&w), 2.0, "by its cells once down");
}
