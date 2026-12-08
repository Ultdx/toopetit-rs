//! Objects laid on a terrain whose origin is not the world's stay where they lie.
//!
//! The terrain's columns are generated in the terrain's own frame (voxels from its origin); placed or looked up as if the
//! origin were the world's, the physics' ground was a metre off the drawn one (`dunes`: origin y -1) and every rigid body
//! fell through it for good. Their bases come from the relief's height probe, warmed once and shared by every worker.

use std::path::Path;

use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Mode, VoxelWorld};

#[test]
fn rigid_objects_laid_on_dunes_stay_on_its_relief() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("dunes", &FsAssetSource::new(scenes_dir)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    // (the physics' ground under a barrel is the relief's surface, to a few millimetres)
    let hit = world.raycast(glam::DVec3::new(0.9, 2.0, 0.9), glam::DVec3::NEG_Y, 10.0).expect("ground under the barrel");
    let surface = world.terrain.ground_height_m(0.9, 0.9);
    assert!((hit.point.y - surface).abs() < 0.02, "ground hit at {} for a relief at {surface}", hit.point.y);
    let start: Vec<(String, f64)> =
        world.objects.values().filter(|o| o.mode == Mode::Rigid).map(|o| (o.name.clone(), o.position.y)).collect();
    assert!(!start.is_empty());
    for _ in 0..300 {
        world.step(1.0 / 60.0);
    }
    for (name, y0) in start {
        let o = world.objects.values().find(|o| o.name == name).unwrap();
        assert!((o.position.y - y0).abs() < 0.1, "{name} went from y {y0:.3} to {:.3}", o.position.y);
    }
}
