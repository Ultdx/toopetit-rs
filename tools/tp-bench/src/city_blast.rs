//! A blast in a regional building of `big-city` (`tp-bench city-blast`): the oracle's `collapse-bench` scenarios `ville-roquette`
//! and `ville-roquettes` (`tests/collapse-scenarios.mjs`): building 10, a regional object at scale 2, and the ground slab it stands
//! on (`with`), the rest of the scene left out. One rocket (1.5 m, force 115) into its street front at (-18, 6, -10.32), or four at
//! once (`--four`), after half a second of the world; then two simulated seconds. CPU only: what the blast's command and the steps
//! after it cost (the regional bricks it generates, its fracture, what flies). `--radius=m`: another radius (the scenario's 1.5).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

use crate::{flag_value, has_flag};

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[(((sorted.len() as f64 - 1.0) * p).round() as usize).min(sorted.len() - 1)]
}

fn scenes_dir(args: &[String]) -> PathBuf {
    if let Some(d) = flag_value(args, "scenes-dir") {
        return PathBuf::from(d);
    }
    [PathBuf::from(r"C:\Development\Projects\test-voxel-engine\scenes"), PathBuf::from("../test-voxel-engine/scenes")]
        .into_iter()
        .find(|p| p.is_dir())
        .unwrap_or_else(|| PathBuf::from("scenes"))
}

pub fn run(args: &[String]) -> ExitCode {
    let four = has_flag(args, "four");
    let radius: f64 = flag_value(args, "radius").and_then(|s| s.parse().ok()).unwrap_or(1.5);
    let steps: usize = flag_value(args, "steps").and_then(|s| s.parse().ok()).unwrap_or(120);
    let dir = scenes_dir(args);
    let t_load = Instant::now();
    let mut loaded = match load_scene("big-city", &FsAssetSource::new(&dir)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: big-city from {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    // (`keep` and `with`: the building and its ground slab)
    loaded.description.objects.retain(|o| o.id == "building-10" || o.id == "ground-1-1");
    if loaded.description.objects.len() != 2 {
        eprintln!("ERROR: building-10 and ground-1-1 not both in big-city");
        return ExitCode::FAILURE;
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let t_world = Instant::now();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let world_ms = t_world.elapsed().as_secs_f64() * 1000.0;
    // (the oracle's scenario: `loose: 0.15`)
    w.blast_loose = 0.15;
    let points: Vec<DVec3> = if four {
        [[-14.0, 3.0], [-18.0, 6.0], [-22.0, 9.0], [-26.0, 4.0]].iter().map(|&[x, y]| DVec3::new(x, y, -10.32)).collect()
    } else {
        vec![DVec3::new(-18.0, 6.0, -10.32)]
    };
    // (the focus beside the blast, on the street: where the player stands)
    w.focus = DVec3::new(-18.0, 1.7, -6.0);
    let t_warm = Instant::now();
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    let t_blast = Instant::now();
    let mut cells = 0u64;
    let mut blast_ms = Vec::new();
    for (i, &p) in points.iter().enumerate() {
        let tb = Instant::now();
        if let CommandOutcome::Explode(r) =
            w.apply_command(Command::Explode { center: p, radius_m: radius, force: 115.0, ignite: false, seed: 1 + i as u32 })
        {
            cells += r.object_cells_removed;
        }
        blast_ms.push(tb.elapsed().as_secs_f64() * 1000.0);
    }
    let commands_ms = t_blast.elapsed().as_secs_f64() * 1000.0;

    let mut step_ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        let ts = Instant::now();
        w.step(FIXED_DT);
        step_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    // (what each blast broke leaves with its pieces over the steps)
    let made = w.fractures.stats;
    let (bodies, chunks) = (made.bodies, made.chunks);
    cells += made.cells;
    let first_step = step_ms.first().copied().unwrap_or(0.0);
    let total_steps: f64 = step_ms.iter().sum();
    step_ms.sort_by(|a, b| a.total_cmp(b));

    let (mut generated, mut known, mut edited, mut unknown) = (0u64, 0usize, 0usize, 0u64);
    for o in w.objects.values() {
        if let Some(r) = o.regional.as_deref() {
            generated += r.generated;
            known += r.regional.known.len();
            edited += r.regional.edited.len();
            unknown += r.unknown_writes;
        }
    }

    println!(
        "=== tp-bench city-blast ({} of {radius} m, {steps} steps after) ===",
        if four { "four rockets" } else { "one rocket" }
    );
    println!("  load {load_ms:.0} ms, world {world_ms:.0} ms, half a second {warm_ms:.0} ms");
    println!(
        "  blast commands {commands_ms:.1} ms (each: {}), cells removed {cells}, bodies {bodies}, flying chunks {chunks}",
        blast_ms.iter().map(|m| format!("{m:.1}")).collect::<Vec<_>>().join(", ")
    );
    println!(
        "  steps: first {first_step:.1} ms, p50 {:.2}, p95 {:.2}, p99 {:.2}, max {:.1} ms; all {total_steps:.0} ms",
        percentile(&step_ms, 0.5),
        percentile(&step_ms, 0.95),
        percentile(&step_ms, 0.99),
        step_ms.last().copied().unwrap_or(0.0)
    );
    println!(
        "  blast and steps: {:.0} ms; regional: {generated} bricks generated, {known} known, {edited} edited, {unknown} written \
         before generated; {} objects",
        commands_ms + total_steps,
        w.objects.len()
    );
    if cells == 0 {
        eprintln!("FAIL: the blast removed nothing from building-10");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
