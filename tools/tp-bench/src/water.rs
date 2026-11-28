//! Phase 3 shallow-water, flowing-river sleep invariant (#9), Bingham lava, and dedicated
//! `WaterThread` throughput benchmark (`tp-bench water`).

use std::process::ExitCode;
use std::time::Instant;

use tp_physics::{ShallowConfig, ShallowWater, WaterCommand, WaterThread};

pub fn run(_args: &[String]) -> ExitCode {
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

    // 4. Dedicated OS-thread `WaterThread` smoke & throughput check.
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
    println!("  WaterThread (120 async steps + clean join): {:.2} ms", thread_ms);

    let pass = drift < 1e-3 && river_awake && lava.stats.tiles_updated > 0;
    println!("  result: {}", if pass { "PASS" } else { "FAIL" });
    if pass { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
