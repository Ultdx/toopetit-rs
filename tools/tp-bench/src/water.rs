//! Phase 3 shallow-water, flowing-river sleep invariant (#9), Bingham lava, and dedicated
//! `WaterThread` throughput benchmark (`tp-bench water`).

use std::process::ExitCode;
use std::time::Instant;

use tp_physics::{ShallowConfig, ShallowWater, WaterCommand, WaterThread};

/// `tp-bench water --front[=seconds] [--radius=m] [--speed=n] [--least=m] [--manning=n] [--lay=m] [--thread]`: a river's front followed from its spring on a scene
/// (`--scene=`, `test-river` by default), the world's own water stepped alone: how far down the bed it is (m along the river, water
/// over 2 cm), what was poured and kept, the awake tiles and the step's time.
fn front(args: &[String]) -> ExitCode {
    let num = |k: &str, d: f64| crate::flag_value(args, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let scene = crate::flag_value(args, "scene").unwrap_or("test-river");
    let loaded = match tp_scene::load_scene(scene, &tp_scene::FsAssetSource::new(dir)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("no scene '{scene}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let rivers: Vec<tp_scene::RiverParams> = loaded
        .description
        .terrain
        .as_ref()
        .and_then(|t| serde_json::to_value(&t.generator.params).ok())
        .and_then(|p| serde_json::from_value(p.get("rivers")?.clone()).ok())
        .unwrap_or_default();
    let mut w = tp_world::VoxelWorld::from_loaded_scene(&loaded);
    w.water.least_radius_m = num("least", 0.0);
    w.water.config.manning = num("manning", w.water.config.manning);
    let lay = num("lay", 0.0);
    if lay > 0.0 {
        let t = Instant::now();
        let n = w.fill_rivers(&loaded, lay);
        println!("  {n} rivers filled to {lay} m in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    // (what the bed was filled with: kept, never poured)
    let laid = w.water.stats.amount_cells;
    let speed = num("speed", 1.0) as usize;
    let seconds = num("front", 90.0);
    // (the water on its own thread: the world's side of each step timed, the thread waited for apart)
    let thread = crate::has_flag(args, "thread");
    if thread {
        w.start_water_thread(speed);
    }
    let o = w.water.origin;
    // (the first river's bed, a point every 25 cm)
    let mut path: Vec<(f64, f64, f64)> = Vec::new();
    let mut along = 0.0;
    for p in rivers.first().map_or(&[][..], |r| &r.points[..]).windows(2) {
        let (a, b) = ([o.x + p[0][0] * 0.01, o.z + p[0][1] * 0.01], [o.x + p[1][0] * 0.01, o.z + p[1][1] * 0.01]);
        let l = tp_math::hypot2(b[0] - a[0], b[1] - a[1]);
        for k in 0..(l / 0.25).ceil() as usize {
            let t = k as f64 * 0.25 / l;
            path.push((along + t * l, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])));
        }
        along += l;
    }
    println!("=== The river's front: {scene}, {along:.0} m of bed, {speed} steps a tick, least depth for the drag {} m ===", w.water.least_radius_m);
    let (mut spent, mut peak, mut draw, mut drawn, mut waited) = (0.0f64, 0.0f64, 0.0f64, 0usize, 0.0f64);
    let every = (seconds / 10.0).max(1.0);
    for s in 0..10 {
        let mut part = 0.0;
        let ticks = (every * 60.0) as usize;
        for _ in 0..ticks {
            w.tick += 1;
            let t = Instant::now();
            for _ in 0..if thread { 1 } else { speed } {
                w.step_water(1.0 / 60.0);
            }
            let ms = t.elapsed().as_secs_f64() * 1e3;
            part += ms;
            peak = peak.max(ms);
            if thread {
                let t = Instant::now();
                w.settle_water_thread();
                waited += t.elapsed().as_secs_f64() * 1e3;
            }
            // (what the page draws again, as `tp-app` takes it at each frame)
            let t = Instant::now();
            w.note_water_draws();
            drawn += w.take_water_draws(false, 384).len();
            draw += t.elapsed().as_secs_f64() * 1e3;
        }
        spent += part;
        let wet = path.iter().filter(|p| w.water.depth_m_at(p.1, p.2) > 0.02).fold(0.0f64, |m, p| m.max(p.0));
        let c3 = w.water.config.cell.powi(3);
        let st = w.water.stats;
        println!(
            "  {:>5.0} s: front {wet:6.1} m | poured {:7.2} m3, kept {:7.2}, soaked {:6.2}, sea {:6.2} | {:>4} tiles, {:>4} awake | {:.3} ms a tick",
            (s + 1) as f64 * every,
            st.poured_cells * c3,
            st.amount_cells * c3,
            st.soaked_cells * c3,
            st.sea_cells * c3,
            w.water.tiles.len(),
            w.water_counts().0,
            part / ticks as f64
        );
        // (what was poured is what is kept, soaked, gone to the sea, sent away or drained)
        let gap = st.poured_cells - st.drained_cells - st.soaked_cells - st.sea_cells - st.away_cells - (st.amount_cells - laid);
        if gap.abs() > 1e-6 * st.poured_cells.max(1.0) {
            println!("  NOT CONSERVED: {gap:.6} cells of {:.0}", st.poured_cells);
            return ExitCode::FAILURE;
        }
    }
    let n = every * 600.0;
    println!("  {spent:.0} ms in all, the longest tick {peak:.2} ms; drawn again: {:.1} tiles, {:.3} ms a tick", drawn as f64 / n, draw / n);
    if thread {
        println!("  its thread: {:.3} ms a tick", waited / n);
    }
    ExitCode::SUCCESS
}

pub fn run(args: &[String]) -> ExitCode {
    if crate::has_flag(args, "front") || crate::flag_value(args, "front").is_some() {
        return front(args);
    }
    // 1. Exact volume conservation in a flat basin.
    let mut basin = ShallowWater::new(ShallowConfig::default());
    let mut flat = |_x: i32, _z: i32| 0.0;
    basin.pour(0.0, 0.0, 2.5, &mut flat);
    let init_cells = basin.stats.amount_cells;

    let t_basin = Instant::now();
    for _ in 0..300 {
        basin.step(1.0 / 60.0, 256, &mut flat);
    }
    let basin_us = t_basin.elapsed().as_secs_f64() * 1e6 / 300.0;
    let final_cells: f64 = basin.tiles.values().flat_map(|t| t.depth.iter()).sum();
    let drift = (final_cells - init_cells).abs();

    // 2. Flowing river sleep invariant (#9): steady-depth downstream tile MUST stay awake.
    let mut river = ShallowWater::new(ShallowConfig::default());
    let mut channel = |x: i32, z: i32| {
        if z.abs() <= 2 { -(x as f64) * 0.25 } else { 12.0 }
    };
    river.set_source(0.0, 0.0, 1.8, &mut channel);
    let t_river = Instant::now();
    for _ in 0..300 {
        river.step(1.0 / 60.0, 256, &mut channel);
    }
    let river_us = t_river.elapsed().as_secs_f64() * 1e6 / 300.0;
    let river_awake = river.active.contains(&(1, 0));

    // 3. Bingham lava flow + cooling arrest.
    let mut lava = ShallowWater::new(ShallowConfig::lava());
    let mut slope = |x: i32, _z: i32| -(x as f64) * 0.12;
    lava.pour(0.0, 0.0, 1.2, &mut slope);
    for _ in 0..300 {
        lava.step(1.0 / 30.0, 128, &mut slope);
    }

    // 4. Lakes as basins (`shallow.ts:addBasin`, `outlet`, `overflow`): three lakes down a valley to a sea, the first fed (0.4
    // m³/s), a minute; each overflows into the next, the last into the sea (the golden `basins_oracle.rs`'s valley).
    let mut lakes = ShallowWater::new(ShallowConfig { cell: 0.16, manning: 0.15, ..ShallowConfig::default() });
    lakes.sea_level_cells = Some(0.0);
    let mut valley = |x: i32, z: i32| {
        let dz = (z - 8).abs() as f64;
        if x < -4 || dz > 24.0 {
            return 80.0;
        }
        let (xf, zf) = (x as f64, z as f64);
        let mut g = 50.0 - 0.37 * xf + 0.11 * dz * dz + if dz > 16.0 { 30.0 } else { 0.0 };
        for (cx, cz, r, d) in [(16.0, 8.0, 10.0, 9.0), (48.0, 9.0, 12.0, 8.0), (84.0, 7.0, 9.0, 7.0), (112.0, 8.0, 4.0, 3.0)] {
            let q: f64 = ((xf - cx) * (xf - cx) + (zf - cz) * (zf - cz)).sqrt();
            if q < r {
                g -= d * (1.0 - q / r);
            }
        }
        g
    };
    for (x, z, level, inflow) in [(16, 8, 40.2, 0.4), (48, 9, 27.3, 0.0), (84, 7, 14.1, 0.0)] {
        if let Some(b) = lakes.add_basin(x, z, level, tp_physics::BASIN_LIMIT, &mut valley) {
            lakes.basins[b].inflow = inflow / 0.16f64.powf(3.0);
        }
    }
    let t_lakes = Instant::now();
    for _ in 0..3600 {
        lakes.step(1.0 / 60.0, 512, &mut valley);
    }
    let lakes_us = t_lakes.elapsed().as_secs_f64() * 1e6 / 3600.0;
    let to_sea_m3 = lakes.stats.sea_cells * 0.16f64.powf(3.0);
    let poured_m3 = lakes.stats.poured_cells * 0.16f64.powf(3.0);

    // 5. Dedicated OS-thread `WaterThread` smoke & throughput check.
    let wt = WaterThread::spawn(ShallowConfig::default(), |x, z| {
        if z.abs() <= 2 { -(x as f64) * 0.2 } else { 10.0 }
    });
    wt.send(WaterCommand::Pour {
        wx: 0.0,
        wz: 0.0,
        volume_m3: 1.0,
    });
    let t_thread = Instant::now();
    for _ in 0..120 {
        wt.send(WaterCommand::Step {
            dt: 1.0 / 60.0,
            max_tiles: 128,
        });
    }
    drop(wt);
    let thread_ms = t_thread.elapsed().as_secs_f64() * 1000.0;

    println!("=== tp-bench water ===");
    println!(
        "  basin (300 ticks): {:.1} us/tick | tiles={} | volume drift={:.2e}",
        basin_us,
        basin.tiles.len(),
        drift
    );
    println!(
        "  river (300 ticks): {:.1} us/tick | active={} | downstream (1,0) awake={} (invariant #9)",
        river_us,
        river.active.len(),
        river_awake
    );
    println!(
        "  Bingham lava: tiles={} | updates={}",
        lava.tiles.len(),
        lava.stats.tiles_updated
    );
    println!(
        "  lakes (3600 ticks): {:.1} us/tick | {} basins (a hollow made: {}) | poured {:.1} m3, to the sea {:.1} m3",
        lakes_us,
        lakes.basins.len(),
        lakes.basins.iter().any(|b| b.hollow),
        poured_m3,
        to_sea_m3
    );
    println!("  WaterThread (120 async steps + clean join): {:.2} ms", thread_ms);

    // (the lakes: their chain reaches the sea, a minute's inflow spilled there in part)
    let pass = drift < 1e-3 && river_awake && lava.stats.tiles_updated > 0 && lakes.basins.len() == 4 && to_sea_m3 > 1.0;
    println!("  result: {}", if pass { "PASS" } else { "FAIL" });
    if pass { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
