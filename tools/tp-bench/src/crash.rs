//! Phase 3 vehicle crash, Campbell plastic crush, glass shatter, and snow furrow benchmark
//! (`tp-bench crash`).

use std::process::ExitCode;
use std::time::Instant;

use glam::{DQuat, DVec3};
use tp_math::IVec3;
use tp_physics::{
    ImprintTable, SuspensionSpec, VehicleControls, VehicleKind, VehicleSpec, WheelSpec,
    crush_volume_plastic, plough_furrow_in_volume, press_stamp_in_volume, Stamp,
};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{Command, FIXED_DT, Mode, VoxelWorld};

fn make_car_spec() -> VehicleSpec {
    let mk_wheel = |x: f64, z: f64, steer: bool, drive: bool| WheelSpec {
        at: [x, 0.25, z],
        radius: 0.34,
        width: 0.22,
        steer,
        drive,
        brake: true,
        part: None,
        side: 0,
    };
    VehicleSpec {
        kind: VehicleKind::Wheels,
        mass: Some(1350.0),
        wheels: vec![
            mk_wheel(-0.75, 1.25, true, false),
            mk_wheel(0.75, 1.25, true, false),
            mk_wheel(-0.75, -1.25, false, true),
            mk_wheel(0.75, -1.25, false, true),
        ],
        suspension: SuspensionSpec::default(),
        engine_force: 16_000.0,
        top_speed: 30.0,
        brake_force: 18_000.0,
        max_steer_deg: 30.0,
        grip: 1.2,
        side_grip: 1.1,
        wing: None,
        thrust: 0.0,
        control_authority: [1.0, 1.0, 0.8],
    }
}

fn make_car_volume(palette: &Palette) -> SparseVolume {
    let steel = palette.material_index("steel").unwrap_or(1);
    let glass = palette.material_index("glass").unwrap_or(2);
    let mut vol = SparseVolume::new(IVec3::new(160, 80, 320));
    // Hollow steel body shell (floor, front/rear bumpers, left/right side panels) so Campbell
    // plastic crushing has realistic cabin/engine-bay air volume to indent metal inward into.
    for bz in 0..20u32 {
        for bx in 0..10u32 {
            // Floor pan (y = 16..31)
            vol.set_uniform(BrickKey::new(bx, 1, bz), steel);
            // Outer shell walls & front/rear bumpers (y = 32..47)
            let is_shell = bx == 0 || bx == 9 || bz == 0 || bz >= 18;
            if is_shell {
                vol.set_uniform(BrickKey::new(bx, 2, bz), steel);
            }
        }
    }
    // Front glass windshield (y = 48..79, z = 256..271)
    for bx in 1..9u32 {
        vol.set_uniform(BrickKey::new(bx, 3, 16), glass);
        vol.set_uniform(BrickKey::new(bx, 4, 16), glass);
    }
    vol
}

pub fn run(_args: &[String]) -> ExitCode {
    let palette = Palette::new();
    let t0 = Instant::now();

    // 1. Campbell plastic crush + brittle glass shatter verification at front bumper + windshield.
    let mut car_vol = make_car_volume(&palette);
    let crush = crush_volume_plastic(
        &mut car_vol,
        DVec3::new(0.80, 0.45, 2.85),
        DVec3::NEG_Z,
        0.75,
        0.5 * 1350.0 * 18.0 * 18.0,
        &palette,
    );

    // 2. Snow plough furrow + side berm + Bekker compacted wheel imprint (with air headroom y=32..47).
    let snow = palette.material_index("snow").unwrap_or(20);
    let mut snow_bed = SparseVolume::new(IVec3::new(128, 48, 128));
    for bz in 0..8u32 {
        for bx in 0..8u32 {
            snow_bed.set_uniform(BrickKey::new(bx, 0, bz), snow);
            snow_bed.set_uniform(BrickKey::new(bx, 1, bz), snow);
        }
    }
    let furrow = plough_furrow_in_volume(
        &mut snow_bed,
        DVec3::ZERO,
        DVec3::new(0.20, 0.30, 0.64),
        DVec3::new(1.08, 0.30, 0.64),
        0.32,
        0.16,
        0.45,
        &palette,
    );
    let table = ImprintTable::from_palette(&palette);
    let stamp_res = press_stamp_in_volume(
        &table,
        &Stamp {
            at: DVec3::new(0.64, 0.32, 0.25),
            heading: 0.0,
            length: 0.24,
            width: 0.20,
            load: 3500.0,
            foot: None,
            radius: Some(0.34),
            tread: None,
            rolled: 0.0,
            from: None,
            from_length: 0.0,
        },
        &mut snow_bed,
        DVec3::ZERO,
    );

    // 3. Full live vehicle driving & concrete wall impact inside `VoxelWorld`.
    let mut world = VoxelWorld::new_empty(palette.clone());
    world.terrain.active_radius_cols = 10;
    world.terrain.preload_around(DVec3::ZERO, 0, 256);

    let concrete = palette.material_index("concrete").unwrap_or(1);
    let mut wall = SparseVolume::new(IVec3::new(256, 128, 48));
    for bz in 0..3u32 {
        for by in 0..8u32 {
            for bx in 0..16u32 {
                wall.set_uniform(BrickKey::new(bx, by, bz), concrete);
            }
        }
    }
    world.add_object("crash_wall", Mode::Static, wall, DVec3::new(-1.28, 0.0, 6.0), DQuat::IDENTITY);
    world.refresh_statics();

    let (vid, car_oid) = world
        .spawn_vehicle(
            "test_car",
            make_car_spec(),
            make_car_volume(&palette),
            DVec3::new(-0.8, 0.35, 0.0),
            DQuat::IDENTITY,
        )
        .expect("spawn vehicle");
    world.apply_command(Command::VehicleDrive {
        vehicle_id: vid,
        controls: VehicleControls {
            throttle: 1.0,
            ..Default::default()
        },
    });
    world.apply_command(Command::SetVelocity {
        object: car_oid,
        linear: DVec3::new(0.0, 0.0, 16.0),
        angular: None,
    });

    let mut max_speed = 0.0f64;
    for _ in 0..90 {
        world.step(FIXED_DT);
        if let Some(o) = world.objects.get(car_oid) {
            max_speed = max_speed.max(o.velocity.length());
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== tp-bench crash ({elapsed_ms:.1} ms total) ===");
    println!(
        "  Campbell plastic crush: depth={:.3} m, displaced={} vox, glass_shattered={} vox",
        crush.crush_depth_m, crush.voxels_moved, crush.voxels_shattered
    );
    println!(
        "  Snow furrow: carved={} vox, berm_raised={} vox | Bekker rut: sink={:.3} m, changed={}",
        furrow.cells_carved, furrow.berm_cells_raised, stamp_res.sink, stamp_res.cells_changed
    );
    println!("  Live vehicle wall-run peak speed: {:.2} m/s", max_speed);

    let pass = crush.crush_depth_m > 0.05
        && crush.voxels_moved > 0
        && furrow.cells_carved > 100
        && furrow.berm_cells_raised > 0
        && stamp_res.cells_changed > 20;
    println!("  result: {}", if pass { "PASS" } else { "FAIL" });
    if pass { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
