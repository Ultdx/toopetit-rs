//! A river the scene gives no water stands in its bed (`VoxelWorld::stand_rivers`).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    Some(load_scene(id, &FsAssetSource::new(dir)).unwrap())
}

#[test]
fn a_river_without_its_own_water_stands_in_its_bed() {
    let Some(loaded) = scene("test-landscape") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    assert!(w.stand_rivers(&loaded) > 40, "its three rivers");
    let segs = w.standing_rivers().unwrap().segments();
    // (the middle of each segment: how many hold water over their ground, as the relief dug them)
    let (mut wet, mut hang) = (0, 0);
    for s in &segs {
        let (x, z) = ((s[0] + s[4]) as f64 / 2.0, (s[1] + s[5]) as f64 / 2.0);
        let l = w.standing_rivers().unwrap().level_at(x, z).expect("a level over its bed");
        let g = tp_world::water_world::surface_at(&w.terrain, x, z).unwrap();
        wet += (l > g && l - g < 1.0) as usize;
        hang += (l - g >= 1.0) as usize;
    }
    println!("{} segments: {wet} with their water in their bed, {hang} over a hollow", segs.len());
    assert!(wet * 2 > segs.len(), "{wet} of {}", segs.len());
    let off = w.standing_rivers().unwrap().level_at(0.0, 6900.0);
    assert!(off.is_none(), "no water off the rivers: {off:?}");
    // (a scene that gives its river's water keeps it)
    let river = scene("test-river").unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&river);
    assert_eq!(w.stand_rivers(&river), 0);
}

/// The sea past its map (512 m around its point): drawn to the horizon, felt there too by the water as it is played; the oracle's, none.
#[test]
fn the_played_sea_goes_on_past_its_map() {
    let Some(loaded) = scene("test-landscape") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let job = w.terrain.job_ro.clone().unwrap();
    // (the bay of the `coast` view, 2.4 km from the sea's point)
    let (x, z) = (0..100).map(|k| (-4400.0 + 10.0 * k as f64, -1120.0)).find(|&(x, z)| job.height_at_world(x, z).is_some_and(|h| h < -3.0)).expect("sea there");
    assert_eq!(w.water_level_at(x, z, None), None, "the oracle's map ends before");
    w.play_water(&loaded, 1);
    let level = w.water_level_at(x, z, None).expect("the sea there");
    assert!(level.abs() < 1.5, "at its level, waves included: {level}");
    let inland = (-1400.0, -3500.0);
    assert_eq!(w.water_level_at(inland.0, inland.1, None), None, "no sea in the forest");
}

/// A bank dug open: the river's water fills the pit, on the water's own thread.
#[test]
fn a_standing_river_runs_into_a_pit_dug_in_its_bank() {
    let Some(loaded) = scene("test-landscape") else { return };
    trench(&loaded, false);
}

/// The same trench cut by thin slices, the farthest from the river first: the last alone meets it.
#[test]
fn a_standing_river_runs_into_a_trench_cut_by_slices() {
    let Some(loaded) = scene("test-landscape") else { return };
    trench(&loaded, true);
}

fn trench(loaded: &LoadedScene, slices: bool) {
    let mut w = VoxelWorld::from_loaded_scene(loaded);
    w.play_water(loaded, 2);
    // (the middle of a segment in its bed, and its side: where the bank comes out of the water)
    let job = w.terrain.job_ro.clone().unwrap();
    let rivers = w.standing_rivers().unwrap().clone();
    let (mx, mz, nx, nz, level, at) = rivers
        .segments()
        .iter()
        .find_map(|s| {
            let (mx, mz) = ((s[0] + s[4]) as f64 / 2.0, (s[1] + s[5]) as f64 / 2.0);
            let l = (s[4] - s[0]).hypot(s[5] - s[1]) as f64;
            let (nx, nz) = (-(s[5] - s[1]) as f64 / l, (s[4] - s[0]) as f64 / l);
            let (level, at) = (rivers.level_at(mx, mz)?, s[3] as f64 - 0.3);
            let h = |d: f64| job.height_at_world(mx + nx * d, mz + nz * d).unwrap();
            (level - h(0.0) < 0.6 && h(at + 1.4) > level + 0.2 && h(at + 1.4) < level + 1.0).then_some((mx, mz, nx, nz, level, at))
        })
        .expect("a bank over the water");
    let (x, z) = (mx + nx * at, mz + nz * at);
    w.focus = DVec3::new(x, level + 2.0, z);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    assert!(w.water.tiles.is_empty(), "nothing stepped before the dig");
    // (a trench out of the river, 1.5 m past its edge, 0.6 m under its level)
    for k in 0..if slices { 0 } else { 4 } {
        let d = at + 0.5 * k as f64;
        w.apply_command(Command::Dig { center: DVec3::new(mx + nx * d, level, mz + nz * d), radius_m: 0.6, material: None });
    }
    for k in (0..if slices { 42 } else { 0 }).rev() {
        // (discs of 5 cm across the way out, one every eight steps)
        let d = at - 0.4 + 0.05 * k as f64;
        let shape = ModifyShape::Blade { center: [mx + nx * d, level, mz + nz * d], normal: [nx, 0.0, nz], half_width_m: 0.6, half_thickness_m: 0.03 };
        w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
        for _ in 0..8 {
            w.step(FIXED_DT);
        }
    }
    for _ in 0..8 * 60 {
        w.step(FIXED_DT);
        w.settle_water_thread();
    }
    let d = at + 1.4;
    let (px, pz) = (mx + nx * d, mz + nz * d);
    let (depth, ground) = (w.water.depth_m_at(px, pz), tp_world::water_world::surface_at(&w.terrain, px, pz).unwrap());
    println!("the river at {level:.2} m; the trench's end, 1.1 m past it, dug to {ground:.2} m: {depth:.2} m of water, {} tiles", w.water.tiles.len());
    assert!(ground < level - 0.3 && depth > 0.2, "{depth} m of water over {ground}, the river at {level}");
}
