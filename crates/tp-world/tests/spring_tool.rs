//! The Spring tool (`tp-app`'s key 8) on scenes without water of their own: it runs, its water is all that was poured less what soaked
//! in, a body floats in it, and it stops.

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_voxel::SparseVolume;
use tp_math::IVec3;
use tp_world::{FIXED_DT, Mode, VoxelWorld};

fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    Some(load_scene(id, &FsAssetSource::new(dir)).unwrap())
}

fn world(id: &str) -> Option<VoxelWorld> {
    Some(VoxelWorld::from_loaded_scene(&scene(id)?))
}

/// Where the ray of the tool meets the ground under the scene's focus.
fn down(w: &VoxelWorld) -> (DVec3, DVec3) {
    let (x, z) = (w.focus.x + 0.5, w.focus.z + 0.5);
    let top = tp_world::water_world::surface_at(&w.terrain, x, z).unwrap();
    (DVec3::new(x, top + 2.0, z), DVec3::NEG_Y)
}

#[test]
fn a_spring_runs_on_a_dry_scene_and_stops() {
    let Some(mut w) = world("dunes") else { return };
    w.step(FIXED_DT);
    assert!(w.water.tiles.is_empty(), "a dry scene");
    let (eye, dir) = down(&w);
    let at = w.spring_tool(eye, dir, 60.0).expect("a spring in the dunes");
    assert_eq!(w.user_springs().len(), 1);
    for _ in 0..10 * 60 {
        w.step(FIXED_DT);
    }
    let s = w.water.stats;
    let m3 = |c: f64| c * w.water.config.cell.powi(3);
    println!("after 10 s: {:.3} m3 of water, {:.3} poured, {:.3} soaked, {} tiles", m3(s.amount_cells), m3(s.poured_cells), m3(s.soaked_cells), w.water.tiles.len());
    assert!((m3(s.poured_cells) - 0.6).abs() < 1e-6, "60 L/s for 10 s: {} m3", m3(s.poured_cells));
    let kept = s.poured_cells - s.drained_cells - s.soaked_cells;
    assert!((kept - s.amount_cells).abs() < 1e-6 * s.poured_cells, "conserved: {kept} against {}", s.amount_cells);
    assert!(w.water_level_at(at.x, at.z, None).is_some_and(|l| l > at.y), "water over the spring");
    // (the same column again: its rate changed, not another spring)
    w.spring_tool(eye, dir, 30.0).unwrap();
    assert_eq!(w.user_springs().len(), 1);
    assert_eq!(w.stop_user_springs(), 1);
    let poured = w.water.stats.poured_cells;
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    assert_eq!(w.water.stats.poured_cells, poured, "stopped");
    assert!(w.user_springs().is_empty());
}

#[test]
fn a_body_floats_in_the_water_of_a_spring_on_a_dry_scene() {
    let Some(mut w) = world("dunes") else { return };
    w.step(FIXED_DT);
    let (eye, dir) = down(&w);
    // (a pit a metre deep, filled by the spring: the water stands over 30 cm in it)
    let at = eye + dir * 2.0;
    w.apply_command(tp_world::Command::Dig { center: at, radius_m: 1.0, material: None });
    w.spring_tool(eye, dir, 400.0).unwrap();
    for _ in 0..12 * 60 {
        w.step(FIXED_DT);
    }
    let level = w.water_level_at(at.x, at.z, None).expect("water in the pit");
    let wood = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new(IVec3::new(16, 16, 16));
    v.set_uniform(tp_voxel::BrickKey::new(0, 0, 0), wood);
    let id = w.add_object("cork", Mode::Rigid, v, DVec3::new(at.x - 0.08, level + 0.05, at.z - 0.08), DQuat::IDENTITY);
    for _ in 0..3 * 60 {
        w.step(FIXED_DT);
    }
    let p = w.objects[id].position;
    let (level, ground) = (w.water_level_at(p.x + 0.08, p.z + 0.08, None).unwrap(), tp_world::water_world::surface_at(&w.terrain, p.x + 0.08, p.z + 0.08).unwrap());
    println!("the block of wood's foot at {:.2} m, the water there at {level:.2} m over a ground at {ground:.2} m", p.y);
    assert!(w.float_points(id).is_some() && p.y > ground + 0.3, "the wood floats: its foot {:.2} m, the ground {ground:.2} m", p.y);
    assert!((p.y - level).abs() < 0.3, "at the water's level {level:.2} m: {:.2} m", p.y);
}

#[test]
fn no_spring_without_a_terrain() {
    let Some(mut w) = world("lab") else { return };
    let eye = DVec3::new(0.0, 3.0, 0.0);
    assert!(w.spring_tool(eye, DVec3::NEG_Y, 60.0).is_err());
    assert!(w.user_springs().is_empty());
}

/// As `tp-app` plays it: the water on its own thread, the scene dry.
#[test]
fn a_spring_runs_on_a_dry_scene_with_the_water_on_its_thread() {
    let Some(loaded) = scene("dunes") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    w.play_water(&loaded, 2);
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    assert!(w.take_water_draws(false, 4096).is_empty(), "nothing to draw on a dry scene");
    let (eye, dir) = down(&w);
    let at = w.spring_tool(eye, dir, 60.0).expect("a spring in the dunes");
    for _ in 0..5 * 60 {
        w.step(FIXED_DT);
        w.settle_water_thread();
    }
    let m3 = |c: f64| c * w.water.config.cell.powi(3);
    println!("{:.3} m3 poured in 5 s at two steps a step, {} tiles", m3(w.water.stats.poured_cells), w.water.tiles.len());
    assert!((m3(w.water.stats.poured_cells) - 0.3).abs() < 0.01, "60 L/s of the world's time");
    assert!(w.water_level_at(at.x, at.z, None).is_some_and(|l| l > at.y), "water over the spring");
    assert!(!w.take_water_draws(false, 4096).is_empty(), "its tiles to draw");
    assert_eq!(w.stop_user_springs(), 1);
    w.step(FIXED_DT);
    w.settle_water_thread();
    let poured = w.water.stats.poured_cells;
    for _ in 0..30 {
        w.step(FIXED_DT);
        w.settle_water_thread();
    }
    assert_eq!(w.water.stats.poured_cells, poured, "stopped");
}
