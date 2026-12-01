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
