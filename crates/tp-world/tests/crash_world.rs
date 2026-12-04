//! A crash's dent through the world (the physics port plan's B5, `VoxelWorld.dent` and the dents of `stepBlasts`): queued, stepped
//! `DENT_CELLS` a step, its writes in the body; the same cells as the job run alone (`tp_physics::DentJob`, compared with the oracle's
//! in `crash_oracle.rs`); a blow into the front pushes the front in, never out.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::{DentJob, EngineSpec, SuspensionSpec, VehicleKind, VehicleSpec, WheelSpec, dent_size};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::object::Mode;
use tp_world::{Command, FIXED_DT, VoxelWorld};

/// The oracle's `block`: solid steel, 96³ (`dent.test.mjs`).
fn block(steel: u8) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::splat(96));
    for bz in 0..6u32 {
        for by in 0..6u32 {
            for bx in 0..6u32 {
                v.set_uniform(BrickKey::new(bx, by, bz), steel);
            }
        }
    }
    v
}

/// The first cell with matter along +z or −z through (x, y) (`probe`): how far in the face is.
fn face(v: &SparseVolume, x: i32, y: i32, from_far: bool) -> i32 {
    let n = v.dims.z;
    (0..n).find(|&k| v.get(x, y, if from_far { n - 1 - k } else { k }) != 0).unwrap_or(-1)
}

#[test]
fn a_blow_dents_the_face_it_strikes_as_the_job_alone() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    let steel = w.palette.material_index("steel").unwrap();
    let oid = w.add_object("block", Mode::Static, block(steel), DVec3::ZERO, DQuat::IDENTITY);
    let mass = w.objects[oid].mass;
    // (a blow at the block's far face (z = 0.96 m), into it along −z, 20 kJ)
    let (point, push, energy) = (DVec3::new(0.48, 0.48, 0.96), DVec3::new(0.0, 0.0, -1.0), 20_000.0);
    assert!(w.dent(oid, point, push, energy, None, None), "nothing dented");
    let mut steps = 0;
    while !w.dents.queue.is_empty() {
        w.step(1.0 / 60.0);
        steps += 1;
        assert!(steps < 1000, "the dent never ends");
    }
    let got = &w.objects[oid].volume;
    // (the face pushed in at the point, untouched far from it)
    let (at, far) = (face(got, 48, 48, true), face(got, 2, 2, true));
    assert!(at > 0 && far == 0, "the face {at} cells in at the point, {far} far from it");
    // (the same cells as the job alone, its writes made between calls)
    let mut v = block(steel);
    let mut job = DentJob::new([96, 96, 96], point, push, dent_size(energy, mass));
    while !job.done() {
        for (k, cells) in job.step(&v, 32_000) {
            v.replace_brick_cells(k, cells, None);
        }
    }
    assert_eq!(v.fnv1a_hash(), got.fnv1a_hash(), "the world's dent is not the job's");
    assert_eq!(w.dents.cells, job.changed as u64);
}

/// `tp-bench crash`'s car: a hollow steel shell 1.6 x 0.8 x 3.2 m, its front at +z.
fn car(steel: u8) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(160, 80, 320));
    for bz in 0..20u32 {
        for bx in 0..10u32 {
            v.set_uniform(BrickKey::new(bx, 1, bz), steel);
            if bx == 0 || bx == 9 || bz == 0 || bz >= 18 {
                v.set_uniform(BrickKey::new(bx, 2, bz), steel);
            }
        }
    }
    v
}

fn car_spec() -> VehicleSpec {
    let wheel = |x: f64, z: f64, front: bool| WheelSpec {
        at: [x, 0.25, z],
        radius: 0.34,
        width: 0.22,
        steer: Some(front),
        drive: Some(!front),
        ..Default::default()
    };
    VehicleSpec {
        kind: VehicleKind::Wheels,
        mass: Some(1350.0),
        wheels: vec![wheel(-0.75, 1.25, true), wheel(0.75, 1.25, true), wheel(-0.75, -1.25, false), wheel(0.75, -1.25, false)],
        suspension: Some(SuspensionSpec { rest: Some(0.3), travel: Some(0.2), stiffness: Some(30.0), damping: Some(0.5) }),
        engine: Some(EngineSpec { force: Some(16_000.0), speed: Some(30.0) }),
        brake: Some(18_000.0),
        steer: Some(30.0),
        grip: Some(1.2),
        ..Default::default()
    }
}

/// A car into a concrete wall at 16 m/s: its front crushed, by tens of centimetres and not by a metre (its dent was centred 0.5 m ahead
/// of its centre of mass, deep in its cabin: plan bug crash B3), its back untouched, its matter kept but for what the crush loses.
#[test]
fn a_car_into_a_wall_is_crushed_at_its_front() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 10;
    w.terrain.preload_around(DVec3::ZERO, 0, 256);
    let (steel, concrete) = (w.palette.material_index("steel").unwrap(), w.palette.material_index("concrete").unwrap());
    let mut wall = SparseVolume::new(IVec3::new(256, 128, 48));
    for bz in 0..3u32 {
        for by in 0..8u32 {
            for bx in 0..16u32 {
                wall.set_uniform(BrickKey::new(bx, by, bz), concrete);
            }
        }
    }
    w.add_object("wall", Mode::Static, wall, DVec3::new(-1.28, 0.0, 6.0), DQuat::IDENTITY);
    w.refresh_statics();
    let (_, oid) = w.spawn_vehicle("car", car_spec(), car(steel), DVec3::new(-0.8, 0.35, 0.0), DQuat::IDENTITY).unwrap();
    let before = car(steel);
    w.apply_command(Command::SetVelocity { object: oid, linear: DVec3::new(0.0, 0.0, 16.0), angular: None });
    // (the steps that crush it against the others)
    let (mut crushing, mut others) = (0.0f64, 0.0f64);
    for _ in 0..240 {
        let busy = !w.dents.queue.is_empty();
        w.step(FIXED_DT);
        let longest = if busy || !w.dents.queue.is_empty() { &mut crushing } else { &mut others };
        *longest = longest.max(w.stats.step_ms);
    }
    eprintln!("longest step: {crushing:.2} ms while crushing, {others:.2} ms else");
    let after = &w.objects[oid].volume;
    assert!(w.dents.crushes >= 1, "no crush");
    assert!(w.dents.queue.is_empty(), "the crush never ends");
    // (the first cell with matter from each end, along the lines of the bumper, air behind it to fold into; the floor pan under it has
    // none and holds)
    let ends = |v: &SparseVolume, far: bool| (2..158).step_by(12).map(|x| face(v, x, 40, far)).max().unwrap();
    let (front, back) = (ends(after, true) - ends(&before, true), ends(after, false) - ends(&before, false));
    eprintln!("front {front} cells in, back {back}; {} cells of {}, {} lost", after.solid_count, before.solid_count, w.dents.lost);
    assert!((3..=100).contains(&front), "its front {front} cells in");
    assert_eq!(back, 0, "its back moved");
    assert!(before.solid_count - after.solid_count <= w.dents.lost + before.solid_count / 100, "matter lost");
}
