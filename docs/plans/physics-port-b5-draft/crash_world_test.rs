//! A crash's dent through the world (the physics port plan's B5, `VoxelWorld.dent` and the dents of `stepBlasts`): queued, stepped
//! `DENT_CELLS` a step, its writes in the body; the same cells as the job run alone (`tp_physics::DentJob`, compared with the oracle's
//! in `crash_oracle.rs`); a blow into the front pushes the front in, never out.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::{DentJob, dent_size};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::VoxelWorld;
use tp_world::object::Mode;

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
    assert!(w.dent(oid, point, push, energy, None), "nothing dented");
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
