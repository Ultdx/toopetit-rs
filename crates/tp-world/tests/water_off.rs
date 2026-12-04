//! The world's water on its own thread (`VoxelWorld::start_water_thread`, `tp-app`'s): what is poured is kept, its copy says what the
//! thread holds, a dig beside it fills, bodies feel it, at any speed.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(r"C:\Development\Projects\test-voxel-engine\scenes");
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    Some(load_scene(id, &FsAssetSource::new(dir)).unwrap())
}

/// The copy's water (cells): what its tiles hold, the sea's and basins' columns aside.
fn held(w: &VoxelWorld) -> f64 {
    w.water.tiles.values().map(|t| (0..256).filter(|&i| t.basin[i] == 0).map(|i| t.depth[i]).sum::<f64>()).sum()
}

#[test]
fn the_water_on_its_thread_is_conserved_at_every_speed_and_its_copy_follows() {
    let Some(loaded) = scene("test-river") else { return };
    for steps in [1usize, 3] {
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.focus = DVec3::new(-20.0, 25.0, -50.0);
        w.water.least_radius_m = 0.05;
        w.start_water_thread(steps);
        for _ in 0..8 * 60 {
            w.step(FIXED_DT);
            w.settle_water_thread();
        }
        let s = w.water.stats;
        assert_eq!(s.steps, (8 * 60 * steps) as u64, "every step taken");
        let kept = s.poured_cells - s.drained_cells - s.soaked_cells - s.sea_cells - s.away_cells;
        assert!(s.poured_cells > 0.0 && (kept - s.amount_cells).abs() < 1e-6 * s.poured_cells, "conserved at {steps}: {kept} against {}", s.amount_cells);
        // (the copy: what moved by more than 3 mm since it was sent)
        let copy = held(&w);
        println!("{steps} steps a tick: {:.1} cells kept, {:.1} in the copy, {} tiles", s.amount_cells, copy, w.water.tiles.len());
        assert!((copy - s.amount_cells).abs() < 0.05 * s.amount_cells, "the copy: {copy} against {}", s.amount_cells);
        assert!(!w.take_water_draws(false, 4096).is_empty(), "its tiles come packed to draw");
        assert!(w.water_level_at(-22.2, -54.0, None).is_some(), "its level read over the spring");
    }
}

#[test]
fn a_pit_dug_beside_the_water_on_its_thread_fills() {
    let Some(loaded) = scene("test-river") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let (x, z) = (2.17, -31.69);
    w.focus = DVec3::new(x, 14.0, z);
    w.start_water_thread(1);
    for _ in 0..60 * 60 {
        w.step(FIXED_DT);
        w.settle_water_thread();
    }
    let surface = w.terrain.ground_height_m(x, z);
    for k in 0..3 {
        w.apply_command(Command::Dig { center: DVec3::new(x, surface - 0.3 * k as f64, z), radius_m: 0.6, material: None });
    }
    for _ in 0..5 * 60 {
        w.step(FIXED_DT);
        w.settle_water_thread();
    }
    let depth = w.water.depth_m_at(x, z);
    println!("{depth:.2} m of water in the pit after 5 s");
    assert!(depth > 0.4, "the pit filled from the river: {depth} m of water");
}
