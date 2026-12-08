//! With the columns' threads running (`start_pool`, the app), the step never makes a tree's volume: the objects of a column whose
//! variants are met for the first time come once these are made aside.

use std::path::Path;
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

#[test]
fn a_tree_met_for_the_first_time_does_not_hold_the_step() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-forest", &FsAssetSource::new(scenes)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    world.terrain.start_pool(2);
    // (into the wood, from a meadow without a tree)
    let trees = |w: &VoxelWorld| w.objects.values().filter(|o| o.scatter.is_some() && o.volume.dims.y > 800).count();
    world.focus = DVec3::new(137.96, 31.61, 162.45);
    let (start, mut worst, mut seen, mut waited) = (Instant::now(), Duration::ZERO, 0, false);
    while start.elapsed() < Duration::from_secs(30) && seen == 0 {
        let t = Instant::now();
        world.step(1.0 / 60.0);
        worst = worst.max(t.elapsed());
        waited |= !world.terrain.columns.is_empty() && trees(&world) == 0;
        seen = trees(&world);
        std::thread::sleep(Duration::from_millis(5));
    }
    eprintln!("{seen} trees after {:.0} ms, the longest step {:.0} ms", start.elapsed().as_secs_f64() * 1e3, worst.as_secs_f64() * 1e3);
    assert!(seen > 0, "no tree ever came");
    assert!(waited, "the first tree was made in the step that loaded its column");
}
