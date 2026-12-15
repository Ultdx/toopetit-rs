//! `tp-bench stream`: the terrain's columns streamed around a focus that moves across a scene (a vehicle's speed by default),
//! the world stepped at its pace (real time unless `--free`): the step's times, the streaming's part of them, and the columns
//! missing around the focus (the oracle's `colonnesManquantes`), with the columns made in the step or by its threads
//! (`--pool=n`, 0: the default count; `--pool=off`: in the step).
//!
//! `tp-bench stream [--scene=dunes] [--scenes-dir=…] [--at=x,z] [--yaw=deg] [--speed=15] [--seconds=20] [--pool=0|n|off]
//! [--near=4] [--free] [--circuit=r] [--copies=MB]` (`--circuit`: laps of a circle of r metres; `--copies`: the bytes the copies
//! of the columns that left may hold, 0: none); `--make=n`: n columns made one after the other on one thread (a square around `--at`, two rounds on
//! two squares), the ms of a column's relief, extent and cells (the oracle's `column-bench.mjs --at=x,z`); `--blast=r` `[--rounds=2]`:
//! A-B-A-B crater benchmark of an `r`-metre blast comparing legacy cell-by-cell (`apply_crater_sampled`) vs brick-based local (`crater_here`),
//! worker-pool synchronous (`carve_oracle_blast`), and worker-pool spread (`start_oracle_blast` + `step_blasts(4.0)`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_scene::FsAssetSource;
use tp_world::{FIXED_DT, VoxelWorld};

use crate::given::load_scene;
use crate::{flag_value, has_flag};

fn scenes_dir(args: &[String]) -> PathBuf {
    if let Some(dir) = flag_value(args, "scenes-dir") {
        return PathBuf::from(dir);
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"))
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Columns within `r` columns of the focus that the terrain has not loaded (and could: inside its extent).
fn missing(world: &VoxelWorld, r: i32) -> (usize, usize) {
    let t = &world.terrain;
    let (fcx, fcz) = t.col_coords(world.focus.x, world.focus.z);
    let (mut all, mut gone) = (0, 0);
    for dz in -r..=r {
        for dx in -r..=r {
            if dx * dx + dz * dz > r * r {
                continue;
            }
            let k = (fcx + dx, fcz + dz);
            if t.job_ro.as_ref().is_some_and(|j| !j.in_extent(k.0, k.1)) {
                continue;
            }
            all += 1;
            gone += (!t.columns.contains_key(&k)) as usize;
        }
    }
    (gone, all)
}

pub fn run(args: &[String]) -> ExitCode {
    let scene = flag_value(args, "scene").unwrap_or("dunes");
    let speed: f64 = flag_value(args, "speed").and_then(|s| s.parse().ok()).unwrap_or(15.0);
    let seconds: f64 = flag_value(args, "seconds").and_then(|s| s.parse().ok()).unwrap_or(20.0);
    let yaw: f64 = flag_value(args, "yaw").and_then(|s| s.parse::<f64>().ok()).unwrap_or(30.0).to_radians();
    let near: i32 = flag_value(args, "near").and_then(|s| s.parse().ok()).unwrap_or(4);
    let pool = flag_value(args, "pool").unwrap_or("0");
    let free = has_flag(args, "free");

    let source = FsAssetSource::new(scenes_dir(args));
    let loaded = match load_scene(scene, &source) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: scene {scene}: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(n) = flag_value(args, "make").and_then(|s| s.parse::<i32>().ok()) {
        return make(&loaded, n, flag_value(args, "at"));
    }
    if let Some(r) = flag_value(args, "blast").and_then(|s| s.parse::<f64>().ok()) {
        let rounds: usize = flag_value(args, "rounds").and_then(|s| s.parse().ok()).unwrap_or(2);
        return blast_bench(&loaded, scene, r, flag_value(args, "at"), pool, rounds);
    }
    let t0 = Instant::now();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let built_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let at = flag_value(args, "at").and_then(|s| {
        let v: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
        (v.len() == 2).then(|| (v[0], v[1]))
    });
    if let Some((x, z)) = at {
        let y = world.terrain.ground_height_m(x, z) + 1.7;
        world.focus = DVec3::new(x, y, z);
    }
    let threads = if pool == "off" { 0 } else { world.terrain.start_pool(pool.parse().unwrap_or(0)) };
    if let Some(mb) = flag_value(args, "copies").and_then(|s| s.parse::<usize>().ok()) {
        world.terrain.copy_bytes_most = mb << 20;
    }
    let circuit: Option<f64> = flag_value(args, "circuit").and_then(|s| s.parse().ok());
    let t1 = Instant::now();
    let first = world.terrain.preload_around(world.focus, 0, 4096);
    world.refresh_statics();
    let preload_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "stream {scene} at {:.1},{:.1},{:.1}: world {built_ms:.0} ms, {threads} column threads, {first} columns preloaded in \
         {preload_ms:.0} ms, radius {} columns",
        world.focus.x,
        world.focus.y,
        world.focus.z,
        world.terrain.active_radius_cols
    );

    let dir = DVec3::new(yaw.sin(), 0.0, yaw.cos());
    // (a circuit: a circle of that radius through the start, its centre to the side)
    let centre = circuit.map(|r| world.focus + DVec3::new(dir.z, 0.0, -dir.x) * r);
    let steps = (seconds / FIXED_DT).round() as usize;
    let (mut step_ms, mut stream_ms) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    let (mut near_gone, mut near_all, mut far_gone, mut far_all) = (0usize, 0usize, 0usize, 0usize);
    let made0 = world.terrain.generated_count;
    let mut statics_ms = 0.0;
    let start = Instant::now();
    for i in 0..steps {
        let mut f = match (circuit, centre) {
            (Some(r), Some(c)) => {
                let a = (i + 1) as f64 * FIXED_DT * speed / r;
                let (s0, c0) = (-dir.z, dir.x);
                let (sa, ca) = a.sin_cos();
                c + DVec3::new(s0 * ca - c0 * sa, 0.0, s0 * sa + c0 * ca) * r
            }
            _ => world.focus + dir * (speed * FIXED_DT),
        };
        f.y = world.terrain.ground_height_m(f.x, f.z) + 1.7;
        world.focus = f;
        let t = Instant::now();
        world.step(FIXED_DT);
        step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        stream_ms.push(world.stats.stream_ms);
        statics_ms += world.stats.statics_ms;
        let (g, a) = missing(&world, near);
        near_gone += g;
        near_all += a;
        let (g, a) = missing(&world, world.terrain.active_radius_cols);
        far_gone += g;
        far_all += a;
        if !free {
            let due = start + Duration::from_secs_f64((i + 1) as f64 * FIXED_DT);
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
    }
    let wall = start.elapsed().as_secs_f64();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let (step_mean, stream_mean) = (mean(&step_ms), mean(&stream_ms));
    step_ms.sort_by(f64::total_cmp);
    stream_ms.sort_by(f64::total_cmp);
    println!(
        "  {steps} steps in {wall:.1} s (pace {:.2}): step mean {step_mean:.2} p50 {:.2} p95 {:.2} p99 {:.2} max {:.1} ms",
        seconds / wall,
        pct(&step_ms, 0.5),
        pct(&step_ms, 0.95),
        pct(&step_ms, 0.99),
        pct(&step_ms, 1.0)
    );
    println!(
        "  stream mean {stream_mean:.2} (statics {:.2}) p99 {:.2} max {:.1} ms; columns made {}, waiting {}; missing within {near}: {:.1} %, \
         within {}: {:.1} %",
        statics_ms / steps.max(1) as f64,
        pct(&stream_ms, 0.99),
        pct(&stream_ms, 1.0),
        world.terrain.generated_count - made0,
        world.terrain.columns_waiting(),
        100.0 * near_gone as f64 / near_all.max(1) as f64,
        world.terrain.active_radius_cols,
        100.0 * far_gone as f64 / far_all.max(1) as f64
    );
    let (kept, bytes) = world.terrain.copies_kept();
    println!(
        "  columns from their copies {}, copies kept {kept} ({:.1} MB, {:.1} KB each)",
        world.terrain.copied_count,
        bytes as f64 / 1048576.0,
        bytes as f64 / 1024.0 / kept.max(1) as f64
    );
    let (made, ms, failed) = world.terrain.pool_made();
    if made > 0 {
        println!("  threads: {made} columns made, {ms:.2} ms each, {failed} failed");
    }
    ExitCode::SUCCESS
}

/// `--make=n`: the columns of a square made on one thread, their relief, extent and cells timed apart.
fn make(loaded: &tp_scene::LoadedScene, n: i32, at: Option<&str>) -> ExitCode {
    let d = &loaded.description;
    let Some(spec) = d.terrain.clone() else {
        eprintln!("ERROR: no terrain");
        return ExitCode::FAILURE;
    };
    let (x, z) = at
        .and_then(|s| {
            let v: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 2).then(|| (v[0], v[1]))
        })
        .unwrap_or((0.0, 0.0));
    let o = spec.origin;
    let mut job = tp_scene::TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), loaded.palette.clone());
    let side = (n as f64).sqrt().ceil() as i32;
    let (cx0, cz0) = (((x - o[0]) / 0.64).floor() as i32 - side / 2, ((z - o[2]) / 0.64).floor() as i32 - side / 2);
    for round in 0..2 {
        let (mut relief, mut extent, mut cells, mut bricks, mut layers) = (0.0, 0.0, 0.0, 0usize, 0i64);
        let mut made = 0;
        for i in 0..n {
            let (cx, cz) = (cx0 + i % side + round * side, cz0 + i / side);
            let t = Instant::now();
            let _ = job.column_relief(cx, cz);
            let t1 = Instant::now();
            let Ok((base, h)) = job.column_extent(cx, cz, false) else { continue };
            let t2 = Instant::now();
            let Ok(v) = job.generate_column_part(cx, cz, base, h) else { continue };
            let t3 = Instant::now();
            if round == 0 && i == 0 {
                continue;
            }
            relief += (t1 - t).as_secs_f64() * 1000.0;
            extent += (t2 - t1).as_secs_f64() * 1000.0;
            cells += (t3 - t2).as_secs_f64() * 1000.0;
            bricks += v.bricks.len();
            layers += (h / 64) as i64;
            made += 1;
        }
        let m = made.max(1) as f64;
        println!(
            "make round {round}: {made} columns, ms per column: relief {:.2}, extent {:.2}, cells {:.2}, all {:.2} ({:.1} blocks, {:.0} bricks)",
            relief / m,
            extent / m,
            cells / m,
            (relief + extent + cells) / m,
            layers as f64 / m,
            bricks as f64 / m
        );
    }
    ExitCode::SUCCESS
}

/// `--blast=r [--rounds=2]`: A-B-A-B crater carving benchmark on freshly preloaded columns at `--at`.
/// Compares:
/// - A (`legacy`): pre-Session-32 cell-by-cell `apply_crater_sampled`
/// - B1 (`here`): single-threaded brick-based `carve_oracle_blast(use_pool = false)`
/// - B2 (`pool`): worker-thread brick-based `carve_oracle_blast(use_pool = true)`
/// - B3 (`spread`): worker-thread brick-based `start_oracle_blast` + `step_blasts(4.0)` across ticks
fn blast_bench(
    loaded: &tp_scene::LoadedScene,
    scene: &str,
    radius: f64,
    at: Option<&str>,
    pool_flag: &str,
    rounds: usize,
) -> ExitCode {
    use tp_world::terrain_stream::{CraterRecord, FitShape};
    let (x, z) = at
        .and_then(|s| {
            let v: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 2).then(|| (v[0], v[1]))
        })
        .unwrap_or((0.94, 3.56));
    let force = 1600.0;
    let energy = force * 0.2;
    let pool_threads: usize = if pool_flag == "off" { 0 } else { pool_flag.parse().unwrap_or(0) };

    println!("blast bench: scene={scene} at=({x:.2},{z:.2}) radius={radius:.2} m force={force:.0} energy={energy:.1} rounds={rounds}");

    let prep = || {
        let mut w = VoxelWorld::from_loaded_scene(loaded);
        let y = w.terrain.ground_height_m(x, z);
        let center = DVec3::new(x, y, z);
        w.focus = center;
        w.terrain.active_radius_cols = ((radius + 3.0) / 0.64).ceil() as i32;
        w.terrain.preload_around(center, 0, 512);
        (w, center)
    };

    let shape = tp_scene::CraterShape {
        along: None,
        stretch: None,
        flat: Some(0.6),
        rough: Some(12.0),
        normal: None,
    };

    let mut legacy_ms = Vec::new();
    let mut here_ms = Vec::new();
    let mut pool_ms = Vec::new();
    let mut spread_max_ms = Vec::new();
    let mut spread_total_ms = Vec::new();

    for round in 0..rounds {
        // A: Legacy cell-by-cell (`apply_crater_sampled`, the exact path on main before Session 32).
        {
            let (mut w, center) = prep();
            let t0 = Instant::now();
            let bowl = FitShape::Bowl {
                centre: center,
                reach: radius * 1.27,
                depth: radius * 0.62,
                top: radius,
            };
            let _ = w.terrain.fit(bowl, false, 0);
            let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let removed = w.terrain.apply_crater_sampled(
                CraterRecord {
                    center,
                    radius_m: radius,
                    depth_m: radius * 0.62,
                    aspect: 1.0,
                    dir_rad: 0.0,
                    seed: 7,
                },
                0,
                None,
                None,
                None,
            );
            let carve_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let bricks = w.take_terrain_edits().len();
            legacy_ms.push(carve_ms);
            println!("  r{round} A  legacy : fit {fit_ms:6.2} ms | carve {carve_ms:6.2} ms | removed {removed:>9} | bricks {bricks}");
        }

        // B1: Oracle brick-based local (`crater_here`).
        let (here_removed, here_surf) = {
            let (mut w, center) = prep();
            let t0 = Instant::now();
            let made = w.terrain.announce_crater(center, radius, energy, Some(&shape));
            let rg = (tp_scene::reach_of(&made, &w.palette) * 0.01).max(radius);
            let _ = w.terrain.fit(FitShape::Sphere { centre: center, radius: rg + 0.02 }, false, 0);
            let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let idx = w.terrain.add_made_crater(made);
            let (removed, surf) = w.terrain.carve_oracle_blast(idx, false, None, None, None);
            let carve_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let bricks = w.take_terrain_edits().len();
            here_ms.push(carve_ms);
            println!("  r{round} B1 here   : fit {fit_ms:6.2} ms | carve {carve_ms:6.2} ms | removed {removed:>9} | surf {:>6} | bricks {bricks}", surf.len());
            (removed, surf.len())
        };

        // B2: Oracle brick-based worker-pool sync (`craterStepPool` / `ColumnPool`).
        let (pool_removed, pool_surf) = {
            let (mut w, center) = prep();
            let nt = if pool_flag == "off" { 0 } else { w.terrain.start_pool(pool_threads) };
            let t0 = Instant::now();
            let made = w.terrain.announce_crater(center, radius, energy, Some(&shape));
            let rg = (tp_scene::reach_of(&made, &w.palette) * 0.01).max(radius);
            let _ = w.terrain.fit(FitShape::Sphere { centre: center, radius: rg + 0.02 }, false, 0);
            let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let idx = w.terrain.add_made_crater(made);
            let (removed, surf) = w.terrain.carve_oracle_blast(idx, true, None, None, None);
            let carve_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let bricks = w.take_terrain_edits().len();
            pool_ms.push(carve_ms);
            println!("  r{round} B2 pool({nt}): fit {fit_ms:6.2} ms | carve {carve_ms:6.2} ms | removed {removed:>9} | surf {:>6} | bricks {bricks}", surf.len());
            (removed, surf.len())
        };

        // B3: Oracle brick-based worker-pool spread across ticks (4 ms budget/step, `step_blasts`).
        let (spread_removed, spread_surf) = {
            let (mut w, center) = prep();
            let nt = if pool_flag == "off" { 0 } else { w.terrain.start_pool(pool_threads) };
            let t0 = Instant::now();
            let made = w.terrain.announce_crater(center, radius, energy, Some(&shape));
            let rg = (tp_scene::reach_of(&made, &w.palette) * 0.01).max(radius);
            let _ = w.terrain.fit(FitShape::Sphere { centre: center, radius: rg + 0.02 }, false, 0);
            let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let _idx = w.terrain.start_oracle_blast(center, radius, energy, Some(&shape));
            let mut ticks = 0usize;
            let mut step_times = Vec::new();
            let mut removed = 0u64;
            let mut surf = 0usize;
            while !w.terrain.active_blasts.is_empty() && ticks < 2000 {
                let ts = Instant::now();
                let done = w.terrain.step_blasts(4.0);
                step_times.push(ts.elapsed().as_secs_f64() * 1000.0);
                ticks += 1;
                for b in done {
                    removed += b.count;
                    surf += b.surface.len();
                }
                if !w.terrain.active_blasts.is_empty() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            let wall_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let cpu_ms: f64 = step_times.iter().sum();
            step_times.sort_by(f64::total_cmp);
            let max_step = pct(&step_times, 1.0);
            let p50_step = pct(&step_times, 0.5);
            let bricks = w.take_terrain_edits().len();
            spread_max_ms.push(max_step);
            spread_total_ms.push(wall_ms);
            println!(
                "  r{round} B3 spread({nt}): fit {fit_ms:6.2} ms | {ticks} ticks (p50 {p50_step:5.2} max {max_step:5.2} ms, cpu {cpu_ms:5.2} ms, wall {wall_ms:5.2} ms) | removed {removed:>9} | surf {surf:>6} | bricks {bricks}"
            );
            (removed, surf)
        };

        if here_removed != pool_removed || here_removed != spread_removed || here_surf != pool_surf || here_surf != spread_surf {
            eprintln!(
                "ERROR: parity mismatch: here=({here_removed}, {here_surf}) pool=({pool_removed}, {pool_surf}) spread=({spread_removed}, {spread_surf})"
            );
            return ExitCode::FAILURE;
        }
    }

    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let a = avg(&legacy_ms);
    let b1 = avg(&here_ms);
    let b2 = avg(&pool_ms);
    let b3_max = avg(&spread_max_ms);
    let b3_wall = avg(&spread_total_ms);
    println!(
        "SUMMARY ({rounds} rounds): legacy={a:.2} ms | here={b1:.2} ms ({:.2}x) | pool={b2:.2} ms ({:.2}x) | spread max_tick={b3_max:.2} ms ({:.1}x lower peak), wall={b3_wall:.2} ms — exact parity OK",
        a / b1.max(0.001),
        a / b2.max(0.001),
        a / b3_max.max(0.001),
    );
    ExitCode::SUCCESS
}
