//! A tool used on a tree farther than the loaded columns reaches it, and cuts it (`VoxelWorld::reach`).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, VoxelWorld};

#[test]
fn a_tool_reaches_a_tree_beyond_the_loaded_columns() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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

/// A dig in the ground under the trees changes none of them: each one whose box it met (5 to 9 m wide) was copied whole and marked as
/// changed, so drawn again as an object of its own.
#[test]
fn a_dig_beside_the_trees_leaves_them_as_they_are() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-forest", &FsAssetSource::new(scenes)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let eye = DVec3::new(137.96, 31.61, 162.45);
    world.focus = eye;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let under = |w: &VoxelWorld, p: DVec3| {
        w.objects.values().filter(|o| o.scatter.is_some() && { let (a, b) = o.world_aabb(); p.cmpge(a).all() && p.cmple(b).all() }).count()
    };
    // (ground in the boxes of two trees at least, none of their wood there)
    let mut dug = 0;
    for k in 0..400 {
        let at = eye + DVec3::new((k % 20) as f64 * 0.3 - 3.0, 0.0, (k / 20) as f64 * 0.3 - 3.0);
        let Some(hit) = world.raycast(at, DVec3::NEG_Y, 10.0) else { continue };
        if !matches!(hit.target, tp_world::WorldHitTarget::Terrain { .. }) || under(&world, hit.point + DVec3::Y * 0.1) < 2 {
            continue;
        }
        world.apply_command(Command::Dig { center: hit.point, radius_m: 0.06, material: None });
        dug += 1;
        if dug == 8 {
            break;
        }
    }
    let changed: Vec<&str> = world.objects.values().filter(|o| o.scatter.is_some_and(|s| !s.intact(o))).map(|o| o.name.as_str()).collect();
    eprintln!("{dug} digs, changed: {changed:?}");
    assert!(dug >= 4, "{dug} digs among the trees");
    assert!(changed.len() <= 1, "trees changed by digs beside them: {changed:?}");
}
