//! A blast's fracture gates (the physics port plan's B1, `VoxelWorld.fractureBody` in `voxel-world.ts`): an object is broken into
//! blocks only when its main matter has a `fracture` (brick, concrete, stone, limestone) and it is not a soft body, a vehicle, decor,
//! a kinematic object nor a small piece of an earlier fracture; any other the blast reaches gets its crater carved (`damageJob`).

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::VoxelWorld;
use tp_world::commands::{Command, CommandOutcome, ExplodeReport};
use tp_world::object::Mode;

fn block(m: u8) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(64, 64, 16));
    for by in 0..4u32 {
        for bx in 0..4u32 {
            v.set_uniform(BrickKey::new(bx, by, 0), m);
        }
    }
    v
}

fn blast(world: &mut VoxelWorld) -> ExplodeReport {
    match world.apply_command(Command::Explode { center: DVec3::new(0.32, 0.32, 0.08), radius_m: 0.28, force: 800.0, ignite: false, seed: 42 }) {
        CommandOutcome::Explode(r) => r,
        other => panic!("expected Explode, got {other:?}"),
    }
}

/// A blast at a block of `matter`, made `mode` (and a fragment when asked): the report, the block's cells before and after, the
/// objects before and after.
fn blast_block(matter: &str, mode: Mode, fragment: bool) -> (ExplodeReport, u64, u64, usize, usize) {
    let mut world = VoxelWorld::new_empty(Palette::new());
    let m = world.palette.material_index(matter).unwrap();
    let oid = world.add_object("block", mode, block(m), DVec3::ZERO, DQuat::IDENTITY);
    world.objects.get_mut(oid).unwrap().fragment = fragment;
    world.refresh_statics();
    let (cells, objects) = (world.objects[oid].volume.solid_count, world.objects.len());
    let report = blast(&mut world);
    (report, cells, world.objects.get(oid).map_or(0, |o| o.volume.solid_count), objects, world.objects.len())
}

#[test]
fn a_blast_breaks_only_matter_that_breaks_into_blocks() {
    // (brick and concrete: broken into blocks)
    for matter in ["brick", "concrete"] {
        let (r, ..) = blast_block(matter, Mode::Static, false);
        assert!(r.fractured_objects == 1 && r.spawned_bodies + r.spawned_flying_chunks > 0, "{matter}: not broken ({r:?})");
    }
    // (steel and wood: no `fracture` in the oracle's matters; their crater carved, no piece made)
    for matter in ["steel", "wood"] {
        let (r, before, after, objects, objects_after) = blast_block(matter, Mode::Static, false);
        assert_eq!(r.fractured_objects, 0, "{matter}: broken into blocks");
        assert_eq!(objects_after, objects, "{matter}: pieces made");
        assert!(after < before, "{matter}: no crater ({before} cells before, {after} after)");
        assert_eq!(r.object_cells_removed, before - after, "{matter}: the report's cells");
    }
}

#[test]
fn a_blast_does_not_break_a_soft_body_nor_a_small_piece_again() {
    // (a soft object: its crater, no fracture)
    let (r, before, after, ..) = blast_block("brick", Mode::Soft, false);
    assert_eq!(r.fractured_objects, 0, "a soft body broken");
    assert!(after < before);
    // (a piece of an earlier fracture under HEAVY_CELLS: pushed, carved, not broken again)
    let (r, before, after, ..) = blast_block("brick", Mode::Rigid, true);
    assert_eq!(r.fractured_objects, 0, "a small piece broken again");
    assert!(after < before);
    // (the same block not a piece: broken)
    let (r, ..) = blast_block("brick", Mode::Rigid, false);
    assert_eq!(r.fractured_objects, 1);
}
