//! The world's water on its own thread (`VoxelWorld::start_water_thread`, `tp-app`'s): what is poured is kept, its copy says what the
//! thread holds, a dig beside it fills, bodies feel it, at any speed.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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

/// Lakes as basins, the first fed: their levels on the thread those of the world's own step.
#[test]
fn lakes_on_their_thread_rise_as_in_the_step() {
    let Some(loaded) = scene("test-lakes") else { return };
    let run = |thread: bool| {
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        if thread {
            w.start_water_thread(1);
        }
        let mut levels = Vec::new();
        // (as the app hands them over: all at first, then what changed; each lake's columns under its level as they are drawn)
        let mut tiles: std::collections::HashMap<(usize, (i32, i32)), Vec<f64>> = Default::default();
        let mut at: std::collections::HashMap<usize, f64> = Default::default();
        let mut page = |msgs: Vec<tp_physics::BasinMessage>| {
            let n = msgs.len();
            for m in msgs {
                at.insert(m.id, m.level);
                for t in &m.tiles {
                    let ground = (0..256).filter(|&i| t.mask[i >> 5] & (1 << (i & 31)) != 0).map(|i| t.ground[i] as f64).collect();
                    tiles.insert((m.id, t.key), ground);
                }
            }
            (n, tiles.iter().map(|((id, _), g)| g.iter().filter(|&&g| g < at[id]).count()).sum::<usize>())
        };
        page(w.take_basin_draws(true));
        for _ in 0..20 * 60 {
            w.tick += 1;
            w.step_water(FIXED_DT);
            w.settle_water_thread();
        }
        for p in loaded.description.water.as_ref().unwrap().lakes.iter().flatten() {
            levels.push(w.water_level_at(p.point[0], p.point[p.point.len() - 1], None).expect("a lake"));
        }
        (levels, page(w.take_basin_draws(false)))
    };
    let ((a, (_, wet)), (b, (drawn, on_thread))) = (run(false), run(true));
    println!("in the step {a:.3?}, on the thread {b:.3?}");
    println!("columns of lake drawn: {wet} in the step, {on_thread} on the thread");
    assert!(drawn > 0, "their levels come to be drawn");
    assert!(wet > 1000 && (wet as i64 - on_thread as i64).abs() < wet as i64 / 50, "the lakes drawn: {wet} columns against {on_thread}");
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 0.005), "{a:?} against {b:?}");
}

/// A cave open on the sea, under columns that arrive: flooded on the thread, its level read by a body in it.
#[test]
fn a_sea_cave_floods_on_the_thread() {
    let Some(mut loaded) = scene("test-sea") else { return };
    if let Some(t) = loaded.description.terrain.as_mut() {
        t.scatter = None;
    }
    let golden: serde_json::Value = serde_json::from_str(include_str!("data/sea-caves.json")).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    w.start_water_thread(1);
    for k in golden["columns"].as_array().unwrap() {
        w.terrain.ensure_column(k[0].as_i64().unwrap() as i32, k[1].as_i64().unwrap() as i32, 0);
    }
    w.queue_water_columns();
    for _ in 0..600 {
        w.tick += 1;
        w.step_water(FIXED_DT);
        w.settle_water_thread();
    }
    let (mut wet, mut all) = (0, 0);
    for l in golden["levels"].as_array().unwrap() {
        let Some(want) = l[3].as_f64() else { continue };
        let (x, y, z) = (l[0].as_f64().unwrap(), l[1].as_f64().unwrap(), l[2].as_f64().unwrap());
        all += 1;
        let got = w.water_level_at(x, z, Some(y));
        wet += (got == Some(want)) as usize;
    }
    assert!(all > 0 && wet == all, "{wet} of {all} points of the cave at the oracle's level");
}

/// The lava goes with the water: as far down its bed on the thread as in the step, and drawn.
#[test]
fn lava_on_the_waters_thread_flows_as_in_the_step() {
    let Some(loaded) = scene("test-lava") else { return };
    let run = |thread: bool| {
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        if thread {
            w.start_water_thread(1);
        }
        for _ in 0..20 * 60 {
            w.tick += 1;
            w.step_water(FIXED_DT);
            w.settle_water_thread();
        }
        w.note_water_draws();
        let cells: f64 = w.lava.tiles.values().flat_map(|t| t.depth.iter()).sum();
        (cells * w.lava.config.cell.powi(3), w.take_water_draws(true, 4096).len())
    };
    let ((a, da), (b, db)) = (run(false), run(true));
    println!("lava after 20 s: {a:.2} m3 in the step ({da} tiles drawn), {b:.2} m3 on the thread ({db})");
    assert!(a > 0.0 && (a - b).abs() < 0.03 * a, "{a} against {b}");
    assert!(da > 0 && db > 0, "drawn");
}

#[test]
fn the_played_sea_is_where_it_is_seen_however_far() {
    for id in ["test-landscape", "test-sea", "test-lakes", "test-rules"] {
        let Some(loaded) = scene(id) else { return };
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        let t = std::time::Instant::now();
        w.play_water(&loaded, 1);
        let m = w.water.sea_far.clone().expect("a sea as far as it is seen");
        let seas = m.reached.iter().filter(|&&r| r == 1).count();
        println!("{id}: {} x {} cells of {} m, {seas} of them the sea, {:.0} ms with the rivers", m.nx, m.nz, m.cell, t.elapsed().as_secs_f64() * 1000.0);
        let near = w.water.sea_map.clone().unwrap();
        // (the two maps agree on the fine one's edge)
        let (mut same, mut all) = (0, 0);
        for k in 0..near.nx {
            let (x, z) = (near.x0 + (k as f64 + 0.5) * near.cell, near.z0 + 0.5 * near.cell);
            (same, all) = (same + (near.near(x, z) == m.near(x, z)) as usize, all + 1);
        }
        assert!(same as f64 > 0.95 * all as f64, "{id}: {same} of {all} cells of the edge agree");
        if id == "test-landscape" {
            // (behind an island across the fine map's edge, the coast 2.6 km away, the top of the island itself)
            assert!(w.water.sea_near(-6090.0, 1900.0), "the sea behind an island");
            assert!(w.water.sea_near(-2450.0, 60.0), "the landlocked bay keeps its water");
            let inland = w.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(-3000.0, -700.0)).unwrap();
            assert!(inland > 5.0 && !w.water.sea_near(-3000.0, -700.0), "no sea inland");
        }
    }
}
