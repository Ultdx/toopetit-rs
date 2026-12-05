//! Phase 3 destruction & structural collapse benchmark (`tp-bench collapse`).
//!
//! Builds a calibrated multi-story brick/concrete tower (`128×192×128` voxels) with `StructureNet`,
//! saps its base with sequential explosions (`Command::Explode`), and measures blast latency,
//! fracture/flying-chunk counts, and tick p50/p95/p99/max ms over 5 simulated seconds.

use std::process::ExitCode;
use std::time::Instant;

use glam::{DQuat, DVec3};
use tp_math::IVec3;
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, VoxelWorld};

use crate::flag_value;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Build a hollow 3-story masonry building (`128×192×128` cm = 1.28 × 1.92 × 1.28 m scaled walls).
fn build_masonry_tower(palette: &Palette) -> SparseVolume {
    let brick = palette.material_index("brick").unwrap_or(1);
    let concrete = palette.material_index("concrete").unwrap_or(1);
    let mut vol = SparseVolume::new(IVec3::new(128, 192, 128));
    // Outer load-bearing brick walls (16 cm thick) + 3 concrete floor slabs.
    for by in 0..12u32 {
        let is_slab = by == 0 || by == 4 || by == 8 || by == 11;
        for bz in 0..8u32 {
            for bx in 0..8u32 {
                let is_wall = bx == 0 || bx == 7 || bz == 0 || bz == 7;
                if is_slab {
                    vol.set_uniform(BrickKey::new(bx, by, bz), concrete);
                } else if is_wall {
                    vol.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
        }
    }
    vol
}

pub fn run(args: &[String]) -> ExitCode {
    let steps: usize = flag_value(args, "steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);

    let palette = Palette::new();
    let mut world = VoxelWorld::new_empty(palette.clone());
    world.terrain.active_radius_cols = 8;
    world.terrain.preload_around(DVec3::ZERO, 0, 256);

    let tower = build_masonry_tower(&palette);
    let initial_voxels = tower.solid_count;
    let tower_id = world.add_object(
        "masonry_tower",
        Mode::Static,
        tower,
        DVec3::new(-0.64, 0.0, -0.64),
        DQuat::IDENTITY,
    );
    world.enable_structure(tower_id);
    world.refresh_statics();
    // (`--knock-spin=x`, `--speed-most=x`, `--spin-most=x`: the blast's spin bound and the speed caps, `inf` for none, each compared alone)
    let set = |name: &str, v: &mut f64| {
        if let Some(x) = flag_value(args, name).and_then(|s| s.parse().ok()) {
            *v = x;
        }
    };
    set("knock-spin", &mut world.physics.knock_spin);
    set("speed-most", &mut world.physics.speed_most);
    set("spin-most", &mut world.physics.spin_most);

    // Warm up 10 ticks.
    for _ in 0..10 {
        world.step(FIXED_DT);
    }

    let blast_points = [
        (0usize, DVec3::new(-0.56, 0.24, -0.56)),
        (12usize, DVec3::new(0.56, 0.24, -0.56)),
        (24usize, DVec3::new(0.0, 0.24, 0.56)),
    ];

    let mut step_ms = Vec::with_capacity(steps);
    let mut blast_ms = Vec::new();
    let mut peak_breakdown = (0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

    let mut awake = 0usize;
    let wall_t0 = Instant::now();
    // (the steps' sums: contacts, Rapier, the grains, all: what the rest of a step costs)
    let mut parts = [0.0f64; 4];
    // (`TP_ORACLE_FRICTION`: every contact the oracle's 0.65)
    if std::env::var("TP_ORACLE_FRICTION").is_ok() {
        world.set_oracle_friction(true);
    }
    for t in 0..steps {
        for &(bt, pos) in &blast_points {
            if t == bt {
                let tb = Instant::now();
                let out = world.apply_command(Command::Explode {
                    center: pos,
                    radius_m: 0.52,
                    force: 1800.0,
                    ignite: false,
                    seed: 100 + t as u32,
                });
                let dt_b = tb.elapsed().as_secs_f64() * 1000.0;
                blast_ms.push(dt_b);
                assert!(matches!(out, CommandOutcome::Explode(_)));
            }
        }
        let ts = Instant::now();
        world.step(FIXED_DT);
        let dt_s = ts.elapsed().as_secs_f64() * 1000.0;
        if dt_s > peak_breakdown.1 {
            peak_breakdown = (
                t,
                dt_s,
                world.stats.stream_ms,
                world.stats.physics.contacts_ms,
                world.stats.physics.rapier_ms,
            );
        }
        step_ms.push(dt_s);
        awake += world.physics.stats.awake_bodies;
        parts[0] += world.stats.physics.contacts_ms;
        parts[1] += world.stats.physics.rapier_ms;
        parts[2] += world.stats.granular_ms;
        parts[3] += dt_s;
    }
    let made = world.fractures.stats;
    let (total_bodies, total_chunks) = (made.bodies, made.chunks);
    let wall_s = wall_t0.elapsed().as_secs_f64();
    let sim_s = (steps as f64) * FIXED_DT;

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&step_ms, 0.50);
    let p95 = percentile(&step_ms, 0.95);
    let p99 = percentile(&step_ms, 0.99);
    let max_ms = *step_ms.last().unwrap_or(&0.0);
    let max_blast = blast_ms.iter().copied().fold(0.0f64, f64::max);
    let remaining_voxels = world
        .objects
        .get(tower_id)
        .map(|o| o.volume.solid_count)
        .unwrap_or(0);

    println!("=== tp-bench collapse ({steps} steps, 3 sapping blasts) ===");
    println!("  awake bodies a step: {:.2}; tamed {}", awake as f64 / steps as f64, world.physics.stats.too_fast);
    println!(
        "  tower voxels: {} -> {} (removed/collapsed: {})",
        initial_voxels,
        remaining_voxels,
        initial_voxels.saturating_sub(remaining_voxels)
    );
    println!(
        "  spawned: {} dynamic bodies, {} flying chunks, {} lumps ({} fractures, {} cells, {} as dust) | max blast: {:.2} ms",
        total_bodies, total_chunks, made.lumps, made.done, made.cells, made.dust, max_blast
    );
    println!(
        "  tick ms: p50={:.3}  p95={:.3}  p99={:.3}  max={:.3} (peak tick {}: stream={:.2} contacts={:.2} rapier={:.2}) | rhythm={:.2}x",
        p50,
        p95,
        p99,
        max_ms,
        peak_breakdown.0,
        peak_breakdown.2,
        peak_breakdown.3,
        peak_breakdown.4,
        sim_s / wall_s.max(1e-6)
    );

    let pass = remaining_voxels < initial_voxels
        && (total_bodies + total_chunks) > 0
        && p99 <= 12.0
        && max_ms <= 25.0;
    println!("  gate (p99 <= 12 ms, max <= 25 ms): {}", if pass { "PASS" } else { "WARN" });
    let statics = world.objects.values().filter(|o| o.mode == Mode::Static && o.fragment).count();
    println!(
        "  steps' sums: contacts {:.0} ms, rapier {:.0}, grains {:.0}, the rest {:.0} of {:.0}; at the end {} flying, {statics} pieces at rest as static matter, {} fell again, {} frozen",
        parts[0],
        parts[1],
        parts[2],
        parts[3] - parts[0] - parts[1] - parts[2],
        parts[3],
        world.flying_chunks.len(),
        made.fell_again,
        made.frozen
    );
    if remaining_voxels < initial_voxels && (total_bodies + total_chunks) > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
