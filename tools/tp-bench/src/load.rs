//! Phase 29/3 full-world load benchmark (`tp-bench load`).
//!
//! Exercises simultaneous walking NPC actors, drivable wheeled vehicles, continuous terrain
//! diggers & builders, flowing shallow water, and periodic explosions inside `VoxelWorld`.
//! Measures real-time rhythm (`sim_s / wall_s`), p50/p95/p99/max tick ms, and active entities.

use std::process::ExitCode;
use std::time::Instant;

use glam::{DQuat, DVec3};
use tp_math::IVec3;
use tp_physics::{EngineSpec, SuspensionSpec, VehicleControls, VehicleKind, VehicleSpec, WheelSpec};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{Command, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

use crate::flag_value;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn wheeled_spec() -> VehicleSpec {
    let mk = |x: f64, z: f64, steer: bool, drive: bool| WheelSpec {
        at: [x, 0.22, z],
        radius: 0.32,
        width: 0.20,
        steer: Some(steer),
        drive: Some(drive),
        ..Default::default()
    };
    VehicleSpec {
        kind: VehicleKind::Wheels,
        mass: Some(1200.0),
        wheels: vec![
            mk(-0.7, 1.1, true, false),
            mk(0.7, 1.1, true, false),
            mk(-0.7, -1.1, false, true),
            mk(0.7, -1.1, false, true),
        ],
        suspension: Some(SuspensionSpec { rest: Some(0.3), travel: Some(0.2), stiffness: Some(30.0), damping: Some(0.5) }),
        engine: Some(EngineSpec { force: Some(10_000.0), speed: Some(18.0) }),
        brake: Some(14_000.0),
        steer: Some(28.0),
        grip: Some(1.1),
        ..Default::default()
    }
}

fn chassis_vol(palette: &Palette) -> SparseVolume {
    let steel = palette.material_index("steel").unwrap_or(1);
    let mut vol = SparseVolume::new(IVec3::new(144, 48, 256));
    for bz in 0..16u32 {
        for bx in 0..9u32 {
            vol.set_uniform(BrickKey::new(bx, 1, bz), steel);
        }
    }
    vol
}

fn run_profile(label: &str, n_actors: usize, n_vehicles: usize, n_diggers: usize, steps: usize, inert: usize) -> bool {
    let palette = Palette::new();
    let brick = palette.material_index("brick").unwrap_or(1);
    let mut world = VoxelWorld::new_empty(palette.clone());
    world.terrain.active_radius_cols = 14;
    world.terrain.preload_around(DVec3::ZERO, 0, 512);
    // (`--inert=n`: that many small static objects standing on a grid over 40 m beside the load (x from 30 m), a wooden trunk each: what the oracle's scattered
    // objects would be as world objects, ~10 000 in a loaded game; what the step pays for each object it holds)
    if inert > 0 {
        let wood = palette.material_index("wood").unwrap_or(1);
        let side = (inert as f64).sqrt().ceil() as usize;
        let gap = 40.0 / side as f64;
        for i in 0..inert {
            let (a, b) = ((i % side) as f64, (i / side) as f64);
            let mut v = SparseVolume::new(IVec3::new(16, 64, 16));
            for y in 0..4 {
                v.set_uniform(BrickKey::new(0, y, 0), wood);
            }
            world.add_object(format!("trunk_{i}"), Mode::Static, v, DVec3::new(30.0 + a * gap, 0.0, -20.0 + b * gap), DQuat::IDENTITY);
        }
    }
    world.refresh_statics();

    // Spawn NPC walkers distributed in a ring around origin.
    for i in 0..n_actors {
        let ang = (i as f64) * std::f64::consts::TAU / (n_actors.max(1) as f64);
        let r = 3.0 + (i % 4) as f64 * 2.5;
        let aid = world.spawn_humanoid(DVec3::new(ang.cos() * r, 0.02, ang.sin() * r), ang);
        if let Some(a) = world.actors.get_mut(aid) {
            a.walk_dir = [-ang.sin(), ang.cos()];
            a.walk_speed = 2.6;
        }
    }

    // Spawn driving wheeled vehicles on an outer loop.
    let cvol = chassis_vol(&palette);
    for i in 0..n_vehicles {
        let ang = (i as f64) * std::f64::consts::TAU / (n_vehicles.max(1) as f64);
        let r = 14.0 + (i % 2) as f64 * 4.0;
        if let Some((vid, _)) = world.spawn_vehicle(
            format!("veh_{i}"),
            wheeled_spec(),
            cvol.clone(),
            DVec3::new(ang.cos() * r, 0.45, ang.sin() * r),
            DQuat::from_rotation_y(ang + std::f64::consts::FRAC_PI_2),
        ) {
            world.apply_command(Command::VehicleDrive {
                vehicle_id: vid,
                controls: VehicleControls {
                    throttle: 0.45,
                    steer: 0.25,
                    ..Default::default()
                },
            });
        }
    }

    // Seed an active shallow-water channel.
    world.apply_command(Command::WaterPour {
        wx: 1.0,
        wz: 1.0,
        volume_m3: 1.5,
    });

    // Warm up 20 ticks.
    for _ in 0..20 {
        world.step(FIXED_DT);
    }

    let mut tick_ms = Vec::with_capacity(steps);
    let (mut statics_sum, mut statics_most, mut physics_sum) = (0.0f64, 0.0f64, 0.0f64);
    let (mut edited, mut take_ms) = (0usize, 0.0f64);
    let wall_t0 = Instant::now();
    for t in 0..steps {
        // Periodic diggers + builder simulating live players editing terrain.
        if t % 15 == 0 {
            for d in 0..n_diggers {
                let x = -4.0 + (d as f64) * 2.5 + ((t / 15) as f64) * 0.25;
                world.apply_command(Command::ModifyVolume {
                    shape: ModifyShape::Sphere {
                        center: [x, -0.02, -5.0],
                        radius_m: 0.14,
                    },
                    op: ModifyOp::Remove,
                    material: 0,
                    only_materials: None,
                    undo: UndoMode::None,
                    targets: None,
                });
            }
            if t % 30 == 0 {
                let bx = -2.0 + ((t / 30) as f64) * 0.30;
                world.apply_command(Command::ModifyVolume {
                    shape: ModifyShape::Box {
                        min: [bx, 0.0, 5.0],
                        max: [bx + 0.24, 0.24, 5.24],
                    },
                    op: ModifyOp::Add,
                    material: brick,
                    only_materials: None,
                    undo: UndoMode::None,
                    targets: None,
                });
            }
        }
        let ts = Instant::now();
        world.step(FIXED_DT);
        tick_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        statics_sum += world.stats.statics_ms;
        statics_most = statics_most.max(world.stats.statics_ms);
        physics_sum += world.physics.stats.total_ms;
        // (the terrain's bricks a renderer would take after each step: dug, built, pressed by walkers and wheels)
        let tt = Instant::now();
        edited += world.take_terrain_edits().len();
        take_ms += tt.elapsed().as_secs_f64() * 1000.0;
    }
    let wall_s = wall_t0.elapsed().as_secs_f64();
    let sim_s = (steps as f64) * FIXED_DT;
    let rhythm = sim_s / wall_s.max(1e-6);

    tick_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&tick_ms, 0.50);
    let p95 = percentile(&tick_ms, 0.95);
    let p99 = percentile(&tick_ms, 0.99);
    let max_ms = *tick_ms.last().unwrap_or(&0.0);

    println!(
        "  [{label}] actors={n_actors}, vehicles={n_vehicles}, diggers={n_diggers}, cols={} | rhythm={rhythm:.2}x | p50={p50:.3} p95={p95:.3} p99={p99:.3} max={max_ms:.3} ms",
        world.terrain.columns.len()
    );
    println!(
        "  [{label}] static matter refreshed in {:.3} ms a step ({:.2} at most), physics {:.3} ms a step",
        statics_sum / steps as f64,
        statics_most,
        physics_sum / steps as f64
    );
    println!(
        "  [{label}] terrain bricks handed to the renderer: {:.0} a second, taken in {:.3} ms a step",
        edited as f64 / sim_s,
        take_ms / steps as f64
    );
    // (the vehicles on their wheels, and what the prints pressed: the walkers' footfalls and the wheels' ruts)
    let wheels: usize = world.vehicles.iter().map(|v| v.wheels.iter().filter(|w| w.contact).count()).sum();
    let all: usize = world.vehicles.iter().map(|v| v.wheels.len()).sum();
    let upright = world.vehicles.iter().filter(|v| tp_physics::vehicles::rotate(DVec3::Y, world.objects[v.id].rotation).y > 0.8).count();
    let im = world.vehicles_state.imprinted;
    println!(
        "  [{label}] vehicles: {upright} of {} upright, {wheels} of {all} wheels on the ground | prints: {} stamps, {} cells, {} bricks",
        world.vehicles.len(),
        im.stamps,
        im.cells,
        im.bricks
    );
    rhythm >= 0.99 && p99 <= 12.0
}

pub fn run(args: &[String]) -> ExitCode {
    let load = flag_value(args, "load").unwrap_or("both");
    let steps: usize = flag_value(args, "steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(240);
    let inert: usize = flag_value(args, "inert").and_then(|s| s.parse().ok()).unwrap_or(0);

    println!("=== tp-bench load ({steps} ticks @ 60 Hz{}) ===", if inert > 0 { format!(", {inert} inert objects") } else { String::new() });
    let mut ok = true;
    if load == "half" || load == "both" {
        ok &= run_profile("half-load", 16, 4, 2, steps, inert);
    }
    if load == "full" || load == "both" {
        ok &= run_profile("full-load", 32, 8, 4, steps, inert);
    }
    println!(
        "  gate (rhythm >= 0.99, p99 <= 12 ms): {}",
        if ok { "PASS" } else { "WARN" }
    );
    ExitCode::SUCCESS
}
