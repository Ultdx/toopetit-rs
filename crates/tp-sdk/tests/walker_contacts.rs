//! A model actor walking up to a rigid beam and through it after a change of policy.
use glam::{DQuat, DVec3, IVec3};
use std::path::Path;
use tp_physics::WalkerResponse;
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_voxel::{BrickKey, SparseVolume};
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

    let mut beam = SparseVolume::new(IVec3::new(32, 32, 192));
    let wood = w.palette.material_index("wood").unwrap();
    for x in 0..2 {
        for y in 0..2 {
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
