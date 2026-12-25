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

/// A displaced relief whose columns are not there costs microseconds a cell to read, and a body over it asks for the same ones at each step: read once, they answer the same.
#[test]
fn what_is_read_of_a_ground_not_there_is_kept() {
    let Some(mut w) = world() else { return };
    w.refresh_statics();
    let job = w.terrain.job_ro.clone().expect("a generated terrain");
    let kept = |x: f64, z: f64| w.terrain.columns_under(DVec3::new(x, 0.0, z), DVec3::new(x, 0.0, z), 0.0).iter().any(|k| w.terrain.columns.contains_key(k));
    // (half a metre about the ground of the cliffs, along the sea and far from where one stands, two cells apart)
    let mut points = Vec::new();
    for (x, z) in (0..60).map(|i| (8.0 + f64::from(i % 10) * 1.3, 36.0 + f64::from(i / 10) * 0.9)).filter(|&(x, z)| !kept(x, z)) {
        let y = w.terrain.ground_height_m(x, z);
        points.extend((0..512).map(|i| DVec3::new(x + f64::from(i % 8) * 0.02, y - 0.5 + f64::from(i / 64) * 0.13, z + f64::from(i / 8 % 8) * 0.02)));
    }
    let displaced = points.iter().filter(|p| job.relief_probe_told(p.x, p.y, p.z).1).count();
    assert!(displaced > 2_000, "{displaced} of {} points on displaced ground not there", points.len());
    let mut cursor = w.static_matter.cursor();
    cursor.terrain = true;
    let mut read = || {
        let begun = std::time::Instant::now();
        let full: Vec<bool> = points.iter().map(|p| cursor.at(p.x, p.y, p.z) != 0).collect();
        (full, begun.elapsed().as_secs_f64() * 1e6 / points.len() as f64)
    };
    let ((first, before), (again, after)) = (read(), read());
    println!("{} points, {displaced} on displaced ground: {before:.2} us each, then {after:.2}", points.len());
    let told: Vec<bool> = points.iter().map(|p| job.relief_probe(p.x, p.y, p.z).is_some_and(|h| h.0)).collect();
    assert!(first == told && again == told, "the same matter as the relief's own");
    assert!(first.contains(&true) && first.contains(&false));
    assert!(after * 3.0 < before, "{before:.2} us a point, then {after:.2}");
}
