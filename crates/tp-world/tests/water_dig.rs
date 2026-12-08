//! A pit dug at a river's bank fills from the river (`water-thread.ts:step`'s edits): the water reads the dug ground again and
//! wakes its tiles. Before, it kept the ground it read when its tile was made and the pit stayed dry under a sheet at the old level.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

#[test]
fn a_pit_dug_at_test_rivers_bank_fills_from_the_river() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-river", &FsAssetSource::new(scenes_dir)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // (below the first fall, where the river runs after a minute; the bank right of it: `tp-bench gpu --dig` there)
    let (x, z) = (2.17, -31.69);
    w.focus = DVec3::new(x, 14.0, z);
    for _ in 0..60 * 60 {
        w.step(FIXED_DT);
    }
    let surface = w.terrain.ground_height_m(x, z);
    let before = w.water.depth_m_at(x, z);
    // (the river's edge: a few centimetres of water at most over the bank)
    assert!(before < 0.15, "the bank before the dig: {before} m of water");
    for k in 0..3 {
        w.apply_command(Command::Dig { center: DVec3::new(x, surface - 0.3 * k as f64, z), radius_m: 0.6, material: None });
    }
    let floor = w.terrain.ground_height_m(x, z);
    assert!(floor < surface - 0.5, "dug: {surface} -> {floor}");
    for _ in 0..5 * 60 {
        w.step(FIXED_DT);
    }
    let cell = w.water.config.cell;
    let (cx, cz) = w.water.world_to_col(x, z);
    let tile = &w.water.tiles[&(cx.div_euclid(16), cz.div_euclid(16))];
    let ground = w.water.origin.y + tile.ground[(cx.rem_euclid(16) + 16 * cz.rem_euclid(16)) as usize] * cell;
    assert!((ground - floor).abs() < 0.02, "the water reads the dug floor: {ground} against {floor}");
    let depth = w.water.depth_m_at(x, z);
    println!("bank {surface:.2} m ({before:.2} m of water), dug to {floor:.2} m, water {depth:.2} m after 5 s");
    assert!(depth > 0.4, "the pit filled from the river: {depth} m of water");
}
