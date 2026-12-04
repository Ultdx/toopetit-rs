//! A tool used on a tree farther than the loaded columns reaches it, and cuts it (`VoxelWorld::reach`).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, VoxelWorld};

#[test]
fn a_tool_reaches_a_tree_beyond_the_loaded_columns() {
    let scenes = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-forest", &FsAssetSource::new(scenes)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let eye = DVec3::new(137.96, 31.61, 162.45);
    world.focus = eye;
    world.step(1.0 / 60.0);
    // (a tree 15 m away at least, seen through the clearing: rays turned around the eye until one meets one)
    let mut found = None;
    for k in 0..180 {
        let (yaw, pitch) = (k as f64 * 2.0f64.to_radians(), 0.05f64);
        let dir = DVec3::new(yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos());
        let before = world.raycast(eye, dir, 60.0);
        let t = std::time::Instant::now();
        let Some(hit) = world.reach(eye, dir, 60.0) else { continue };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if let tp_world::WorldHitTarget::StaticObject(id) = hit.target {
            if world.objects[id].scatter.is_some() && hit.distance_m > 15.0 {
                eprintln!("yaw {:.0}: {} at {:.1} m, {ms:.1} ms (loaded columns alone: {:?})", yaw.to_degrees(), world.objects[id].name, hit.distance_m, before.as_ref().map(|h| h.distance_m));
                found = Some((id, hit, before));
                if std::env::var_os("TP_REACH_ALL").is_none() {
                    break;
                }
            }
        }
    }
    let (id, hit, before) = found.expect("a far tree in sight");
    assert!(before.is_none_or(|h| h.distance_m > hit.distance_m), "it was loaded already");
    let cells = world.objects[id].volume.solid_count;
    world.apply_command(Command::Dig { center: hit.point, radius_m: 0.3, material: None });
    assert!(world.objects[id].volume.solid_count < cells, "the tree was not cut");
    let o = &world.objects[id];
    assert!(!o.scatter.unwrap().intact(o));
}
