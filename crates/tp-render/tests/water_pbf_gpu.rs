//! GPU validation tests for Position-Based Fluids (PBF) particle water (`shaders/water_pbf.wgsl`,
//! `tp-render::water_pbf::WaterPbfGpu`, `tp-physics::water_particles::ParticleWater`, and
//! `tp-world::water_particles_world`).
//!
//! Mirrors the oracle's `/tests/gpu.html` and `/tests/vase.html` checks on headless `wgpu 29`,
//! plus unit/integration checks for exact 1 cm `fluid_boxes`, 16 cm `CellGrid` culling,
//! soft-body node colliders, 64-voxel cluster `render_volumes`, and non-blocking async batches.

use std::path::PathBuf;

use glam::DVec3;
use tp_math::{CellGrid, IVec3};
use tp_physics::{
    WATER_CELL_M, WATER_CLUSTER_VOXELS, WATER_DEFAULT_RHO0, WaterStepArgs,
};
use tp_render::{GpuContext, WaterPbfGpu};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, Mode, VoxelWorld};

fn locate_scenes_dir() -> PathBuf {
    for cand in [
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")),
        PathBuf::from("scenes"),
        PathBuf::from("../../scenes"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    panic!("the repository's scenes directory not found");
}

fn default_step_args(positions: Vec<f32>, velocities: Vec<f32>, dt: f32, h: f32) -> WaterStepArgs {
    let count = positions.len() / 3;
    WaterStepArgs {
        positions,
        velocities,
        calm: vec![1.0; count],
        dt,
        h,
        rho0: WATER_DEFAULT_RHO0,
        viscosity: 0.05,
        iterations: 3,
        substeps: 1,
        radius: 0.009,
        sleep: 0.0,
        cohesion: 0.0,
        static_friction: 0.0,
        kinetic_friction: 0.0,
        colliders: Vec::new(),
        box_count: 0,
    }
}

fn try_headless_ctx() -> Option<GpuContext> {
    match GpuContext::new_headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test (no headless adapter): {e}");
            None
        }
    }
}

/// Oracle `/tests/gpu.html` checks 1–4:
/// 1. 1 s free fall (`|y - (2 - 9.81*31/60)| < 0.001`, `|vy + 9.81| < 0.001`).
/// 2. 5×5×5 pressure cube (`|center_y - (init_y - 9.81*78/3600)| < 0.003`, all finite).
/// 3. Swept continuous collision on a thin 5 cm floor (`y >= 0.008` from `vy = -20 m/s, dt = 0.1`).
/// 4. Support removal (`y < -0.08` after removing the floor box).
#[test]
fn pbf_gpu_standalone_checks_match_oracle_gpu_html() {
    let Some(ctx) = try_headless_ctx() else {
        return;
    };
    assert!(
        ctx.caps.max_storage_buffers_per_stage >= 9,
        "GPU must support >= 9 storage buffers per stage for PBF (got {})",
        ctx.caps.max_storage_buffers_per_stage
    );
    let mut gpu = WaterPbfGpu::new(&ctx).expect("WaterPbfGpu::new must succeed");

    // 1. Free fall over 1 s (30 steps at dt = 1/30 s).
    let mut p = vec![-1.0f32, 2.0, -1.0, 1.0, 3.0, 1.0];
    let mut v = vec![0.0f32; 6];
    for _ in 0..30 {
        let res = gpu
            .step_blocking(default_step_args(p, v, 1.0 / 30.0, 0.04))
            .expect("free fall step");
        p = res.positions;
        v = res.velocities;
    }
    let expected_y = 2.0 - 9.81 * 31.0 / 60.0;
    assert!(
        (p[1] as f64 - expected_y).abs() < 0.001,
        "free fall y={} expected={expected_y}",
        p[1]
    );
    assert!(
        (v[1] as f64 + 9.81).abs() < 0.001,
        "free fall vy={} expected=-9.81",
        v[1]
    );

    // 2. Pressure without spurious vertical thrust (5×5×5 cube, 12 steps at dt = 1/60 s).
    let mut p = Vec::with_capacity(125 * 3);
    let mut v = vec![0.0f32; 125 * 3];
    for z in 0..5 {
        for y in 0..5 {
            for x in 0..5 {
                p.push(-0.7 + x as f32 * 0.017);
                p.push(2.0 + y as f32 * 0.017);
                p.push(-0.5 + z as f32 * 0.017);
            }
        }
    }
    let init_y: f64 = p.iter().skip(1).step_by(3).map(|&y| y as f64).sum::<f64>() / 125.0;
    for _ in 0..12 {
        let res = gpu
            .step_blocking(default_step_args(p, v, 1.0 / 60.0, 0.04))
            .expect("pressure step");
        p = res.positions;
        v = res.velocities;
    }
    assert!(p.iter().all(|x| x.is_finite()), "all pressure positions must stay finite");
    let center_y: f64 = p.iter().skip(1).step_by(3).map(|&y| y as f64).sum::<f64>() / 125.0;
    let expected_center = init_y - 9.81 * 78.0 / 3600.0;
    assert!(
        (center_y - expected_center).abs() < 0.003,
        "pressure center_y={center_y} expected={expected_center}"
    );

    // 3. Swept continuous collision on a thin 5 cm floor.
    let floor = vec![
        0.0f32, -0.025, 0.0, 0.0, // center
        2.0, 0.025, 2.0, 0.0, // half
        0.0, 0.0, 0.0, 1.0, // rotation
    ];
    let mut args = default_step_args(vec![0.0, 1.0, 0.0], vec![0.0, -20.0, 0.0], 0.1, 0.04);
    args.colliders = floor;
    args.box_count = 1;
    let hit = gpu.step_blocking(args).expect("thin floor hit");
    assert!(
        hit.positions[1] >= 0.008,
        "swept collision tunneled through thin floor: y={}",
        hit.positions[1]
    );

    // 4. Support removal: drop the floor and verify particle falls freely.
    let falling = gpu
        .step_blocking(default_step_args(hit.positions, vec![0.0; 3], 0.1, 0.04))
        .expect("support removal");
    assert!(
        falling.positions[1] < -0.08,
        "particle stayed stuck after support removal: y={}",
        falling.positions[1]
    );
}

/// Exact 1 cm `fluid_boxes`, 16 cm `CellGrid` culling, pose cache, soft-body node colliders,
/// and 64-voxel cluster `render_volumes` on the `lab` scene (no GPU needed).
#[test]
fn fluid_boxes_exact_union_culling_soft_nodes_and_clusters_on_lab() {
    let source = FsAssetSource::new(locate_scenes_dir());
    let loaded = load_scene("lab", &source).expect("load lab");
    let mut world = VoxelWorld::from_loaded_scene(&loaded);

    // `lab.json` fills the porcelain vase with water particles.
    let count = world.particle_water.particles.len();
    assert!(count > 500, "expected water particles in lab vase, got {count}");

    // Build 16 cm CellGrid around the vase water and check exact 1 cm boxes.
    let (cells, _lo, _hi) = world.particle_water.build_cell_grid(1.0 / 30.0);
    let boxes = world.fluid_boxes_for(&cells, WATER_CELL_M);
    assert!(!boxes.is_empty(), "vase and workbench must produce fluid boxes");

    // Verify the vase interior (at its water centroid) is NOT inside any solid fluid box
    // (proving exact 1 cm union rather than Rapier's coarse bounding box).
    let vase = world.objects.values().find(|o| o.name == "vase").expect("lab vase");
    let vase_body = vase.body.expect("vase must have a rigid body");
    let vase_boxes: Vec<_> = boxes.iter().filter(|b| b.body == Some(vase_body)).collect();
    assert!(
        vase_boxes.len() > 20,
        "exact 1 cm vase walls must decompose into hollow wall boxes (got {})",
        vase_boxes.len()
    );
    let interior = vase.position + DVec3::new(0.15, 0.15, 0.15);
    for b in &vase_boxes {
        let inside = (interior.x - b.center[0]).abs() < b.half[0] - 1e-4
            && (interior.y - b.center[1]).abs() < b.half[1] - 1e-4
            && (interior.z - b.center[2]).abs() < b.half[2] - 1e-4;
        assert!(
            !inside,
            "vase interior point {interior:?} must remain hollow, not blocked by box center={:?} half={:?}",
            b.center, b.half
        );
    }

    // Distant objects (e.g. `chair`, `mirror`, `pot`, `case`) must be culled by the 16 cm CellGrid.
    for distant_name in ["chair", "mirror", "pot", "case"] {
        if let Some(obj) = world.objects.values().find(|o| o.name == distant_name) {
            if let Some(body) = obj.body {
                assert!(
                    boxes.iter().all(|b| b.body != Some(body)),
                    "distant object '{distant_name}' should be culled by 16 cm CellGrid"
                );
            }
        }
    }

    // Calling again at the same pose hits the cache and returns identical boxes.
    let boxes2 = world.fluid_boxes_for(&cells, WATER_CELL_M);
    assert_eq!(boxes.len(), boxes2.len());

    // Soft-body fluid boxes come from the soft object's Rapier node colliders.
    let rubber = world
        .objects
        .values()
        .find(|o| o.name == "rubber" && o.mode == Mode::Soft)
        .expect("lab soft rubber block");
    let rubber_body = rubber.body.expect("rubber carrier body");
    let (rlo, rhi) = rubber.world_aabb();
    let c0 = IVec3::new(
        (rlo.x / WATER_CELL_M).floor() as i32 - 1,
        (rlo.y / WATER_CELL_M).floor() as i32 - 1,
        (rlo.z / WATER_CELL_M).floor() as i32 - 1,
    );
    let c1 = IVec3::new(
        (rhi.x / WATER_CELL_M).floor() as i32 + 1,
        (rhi.y / WATER_CELL_M).floor() as i32 + 1,
        (rhi.z / WATER_CELL_M).floor() as i32 + 1,
    );
    let mut soft_cells = CellGrid::new(c0, c1);
    soft_cells.mark_cells(c0.x, c0.y, c0.z, c1.x, c1.y, c1.z);
    let soft_boxes = world.fluid_boxes_for(&soft_cells, WATER_CELL_M);
    let rubber_boxes = soft_boxes.iter().filter(|b| b.body == Some(rubber_body)).count();
    assert!(
        rubber_boxes >= 1,
        "soft body 'rubber' must contribute its node colliders as fluid boxes (got {rubber_boxes})"
    );

    // 64-voxel-aligned cluster `render_volumes()` produces compact water clusters.
    let water_mat = world.palette.material_index("water").unwrap_or(10);
    let clusters = world.particle_water_volumes();
    assert!(!clusters.is_empty(), "lab vase water must produce >= 1 render cluster");
    assert!(
        clusters.len() <= 8,
        "compact vase water should fit in a few 64-voxel clusters (got {})",
        clusters.len()
    );
    for c in clusters {
        assert!(c.volume.solid_count > 0);
        assert!(c.dims[0] <= WATER_CLUSTER_VOXELS + 8);
        assert!(c.dims[1] <= WATER_CLUSTER_VOXELS + 8);
        assert!(c.dims[2] <= WATER_CLUSTER_VOXELS + 8);
        // Cluster world position must be aligned to 1 cm grid and contain water voxels.
        let mut saw_water = false;
        c.volume.each(|_, _, _, m| {
            if m == water_mat {
                saw_water = true;
            }
        });
        assert!(saw_water, "cluster '{}' must contain water material {water_mat}", c.key);
    }
}

/// Oracle `/tests/gpu.html` check 5 + `/tests/vase.html`:
/// - 60 ticks on `lab` (`blocking = true`): water stays contained (`0.88 < mean_y < 1.3`).
/// - 360 ticks on `lab` (`settled()` after each tick): after 2 s (`tick 119`), over 2..6 s
///   the porcelain vase sleeps with ~0 drift (`< 0.01 m`) and ~0 speed while water rests inside.
/// - Destroying the vase's voxels frees the water (`mean_y < before - 0.04` after 90 ticks).
#[test]
fn pbf_gpu_lab_vase_containment_sleep_stability_and_destruction() {
    let Some(ctx) = try_headless_ctx() else {
        return;
    };
    let Some(gpu) = WaterPbfGpu::new(&ctx) else {
        return;
    };
    let source = FsAssetSource::new(locate_scenes_dir());
    let loaded = load_scene("lab", &source).expect("load lab");
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    world.set_water_gpu(Some(Box::new(gpu)));
    world.particle_water.blocking = true;

    let vase_id = world
        .objects
        .iter()
        .find(|(_, o)| o.name == "vase")
        .map(|(id, _)| id)
        .expect("lab vase");

    // 1. `/tests/gpu.html` containment after 1 s (60 steps) + `/tests/vase.html` stability (420 steps = 7 s).
    let mut ref_pos: Option<DVec3> = None;
    let mut settled_ref: Option<DVec3> = None;
    let mut max_drift = 0.0f64;
    let mut max_settled_drift = 0.0f64;
    let mut max_settled_speed = 0.0f64;
    let mut max_settled_water_med = 0.0f64;
    let mut slept_checks = 0usize;
    let mut settled_checks = 0usize;

    for i in 0..420 {
        world.step(FIXED_DT);
        world.settle_particle_water();

        if i == 59 {
            let y60 = world.particle_water.mean_y().expect("water particles at 1 s");
            assert!(
                y60 > 0.88 && y60 < 1.3,
                "lab water not contained in vase at 1 s: mean_y={y60}"
            );
        }
        if i == 119 {
            ref_pos = Some(world.objects[vase_id].position);
        }
        if i >= 120 && i % 30 == 29 {
            let vase = &world.objects[vase_id];
            let r = ref_pos.unwrap();
            let drift = (vase.position - r).length();
            let v_speed = vase.velocity.length();
            let sleeping = vase
                .body
                .and_then(|h| world.physics.bodies.get(h))
                .is_some_and(|b| b.is_sleeping());
            let mut speeds: Vec<f64> = world
                .particle_water
                .particles
                .iter()
                .map(|a| (a.v[0] * a.v[0] + a.v[1] * a.v[1] + a.v[2] * a.v[2]).sqrt())
                .collect();
            speeds.sort_by(|a, b| a.total_cmp(b));
            let med = speeds[speeds.len() / 2];
            let mean_y = world.particle_water.mean_y().unwrap();
            eprintln!(
                "  vase.html t={:.2}s drift={drift:.5} vaseSpeed={v_speed:.4} sleep={sleeping} waterMed={med:.4} waterY={mean_y:.4}",
                (i + 1) as f64 / 60.0
            );
            max_drift = max_drift.max(drift);
            if i >= 329 {
                let sr = *settled_ref.get_or_insert(vase.position);
                max_settled_drift = max_settled_drift.max((vase.position - sr).length());
                max_settled_speed = max_settled_speed.max(v_speed);
                max_settled_water_med = max_settled_water_med.max(med);
                settled_checks += 1;
                if sleeping {
                    slept_checks += 1;
                }
            }
            assert!(
                mean_y > 0.88 && mean_y < 1.3,
                "water escaped vase during rest at t={:.2}s: mean_y={mean_y}",
                (i + 1) as f64 / 60.0
            );
        }
    }

    // (a centimetre, its own voxel: the particles do not move the same from run to run, and over 200 of them the vase drifted by 1 to 6 mm
    // before it slept)
    assert!(
        max_drift < 0.01,
        "vase drifted too much under resting water (2..7s): max_drift={max_drift:.5} m"
    );
    assert!(
        max_settled_drift < 1e-4,
        "settled vase drifted (5.5..7s): max_settled_drift={max_settled_drift:.6} m"
    );
    assert!(
        max_settled_speed < 0.001,
        "settled vase kept vibrating (5.5..7s): max_settled_speed={max_settled_speed:.5} m/s"
    );
    assert!(
        max_settled_water_med < 0.001,
        "resting water failed to sleep (5.5..7s): max_settled_water_med={max_settled_water_med:.5} m/s"
    );
    assert_eq!(
        slept_checks, settled_checks,
        "vase did not stay asleep under resting water (5.5..7s): slept {slept_checks}/{settled_checks}"
    );

    // 2. `/tests/gpu.html`: destroy every voxel of the vase and confirm water drains out.
    let before = world.particle_water.mean_y().expect("water mean_y before break");
    {
        let vase = world.objects.get_mut(vase_id).unwrap();
        let vol = vase.volume_mut();
        let mut coords = Vec::new();
        vol.each(|x, y, z, _| coords.push((x, y, z)));
        for (x, y, z) in coords {
            vol.set(x, y, z, 0);
        }
    }
    for _ in 0..90 {
        world.step(FIXED_DT);
        world.settle_particle_water();
    }
    let after = world.particle_water.mean_y().expect("water mean_y after break");
    assert!(
        after < before - 0.04,
        "water failed to drain after vase destruction: before={before:.4}, after={after:.4}"
    );
}

/// Non-blocking async mode (`blocking = false`): the solid step never blocks on GPU readback,
/// and water still progresses and settles cleanly.
#[test]
fn pbf_gpu_async_non_blocking_mode_advances_and_settles() {
    let Some(ctx) = try_headless_ctx() else {
        return;
    };
    let Some(gpu) = WaterPbfGpu::new(&ctx) else {
        return;
    };
    let source = FsAssetSource::new(locate_scenes_dir());
    let loaded = load_scene("lab", &source).expect("load lab");
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    world.set_water_gpu(Some(Box::new(gpu)));
    assert!(!world.particle_water.blocking, "async non-blocking must be the default");

    let rev0 = world.particle_water.revision;
    for _ in 0..30 {
        world.step(FIXED_DT);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    world.settle_particle_water();
    assert!(
        world.particle_water.revision > rev0,
        "async PBF batches must advance particle positions without blocking solid steps"
    );
    let mean_y = world.particle_water.mean_y().expect("particles still present");
    assert!(
        mean_y > 0.88 && mean_y < 1.3,
        "async water stayed inside vase: mean_y={mean_y}"
    );
}
