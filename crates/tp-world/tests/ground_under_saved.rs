//! A saved world's moving bodies have their ground when its first step is made (`VoxelWorld::load_ground_under_bodies`).

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, UndoMode, VoxelWorld};

fn world() -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-cliffs", &FsAssetSource::new(scenes_dir)).unwrap());
    w.focus = DVec3::ZERO;
    for _ in 0..4 {
        w.step(FIXED_DT);
    }
    Some(w)
}

fn columns(w: &VoxelWorld, id: ObjectId) -> Vec<(i32, i32)> {
    let (lo, hi) = w.objects[id].world_aabb();
    w.terrain.columns_under(lo, hi, 0.2)
}

#[test]
fn the_ground_under_a_saved_body_is_loaded_with_it() {
    let Some(mut w) = world() else { return };
    // (far from where one stands: nothing there is loaded)
    let at = DVec3::new(48.0, 0.0, -36.0);
    let at = at.with_y(w.terrain.ground_height_m(at.x, at.z) + 0.6);
    let block = Command::AddBlock { name: "left there".into(), origin: at, rotation: DQuat::IDENTITY, dims_cm: [90, 20, 30], material: 1, mode: Mode::Rigid, undo: UndoMode::None };
    let CommandOutcome::Spawned(id) = w.apply_command(block) else { panic!("a block") };
    w.step(FIXED_DT);
    let saved = w.save_object(id, true).expect("saved");

    let mut w = world().unwrap();
    let id = w.load_object(&saved).expect("loaded");
    let under = columns(&w, id);
    assert!(under.iter().any(|k| !w.terrain.columns.contains_key(k)), "far enough for its ground not to be there");
    let begun = std::time::Instant::now();
    let made = w.load_ground_under_bodies();
    println!("{made} columns made in {:.0} ms", begun.elapsed().as_secs_f64() * 1e3);
    w.refresh_statics();
    assert_eq!(w.load_ground_under_bodies(), 0, "nothing more to make");
    // (it falls, lies down, and its ground stays under it)
    for k in 0..240 {
        for c in columns(&w, id) {
            assert!(w.terrain.columns.contains_key(&c), "step {k}: column {c:?} under it");
        }
        w.step(FIXED_DT);
    }
    let o = &w.objects[id];
    println!("it lies {:.2} m under where it was, at {:.3} m/s", at.y - o.position.y, o.velocity.length());
    assert!(o.velocity.length() < 0.05, "it lies: {:?}", o.velocity);
}
