//! Where landed grains are laid in the world (`granular.ts`: `place`, `onBody`): in the terrain, in the static object under them, on a
//! movable body, which carries them (Invariant #8).

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{FIXED_DT, Mode, VoxelWorld};

/// A flat ground and a steel box of 48 × 16 × 48 cells on it.
fn world(mode: Mode) -> (VoxelWorld, ObjectId, f64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    // (the grains' flight and their laying alone: the flow off, `granular_flow.rs` has it)
    w.granular_flow = false;
    w.terrain.active_radius_cols = 4;
    w.terrain.preload_around(DVec3::ZERO, 0, 64);
    let steel = w.palette.material_index("steel").unwrap();
    let mut v = SparseVolume::new(IVec3::new(48, 16, 48));
    for z in 0..3u32 {
        for x in 0..3u32 {
            v.set_uniform(BrickKey::new(x, 0, z), steel);
        }
    }
    let ground = w.terrain.ground_height_m(0.2, 0.2);
    let id = w.add_object("box", mode, v, DVec3::new(0.0, ground, 0.0), DQuat::IDENTITY);
    w.refresh_statics();
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    (w, id, ground)
}

fn drop_grain(w: &mut VoxelWorld, p: DVec3) -> u64 {
    let gravel = w.palette.material_index("gravel").unwrap();
    let was = (w.loose_laid, w.loose_lost);
    w.granular.spawn_grain(p, DVec3::ZERO, w.tick, gravel, 25, 0);
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    assert!(w.granular.grains.is_empty(), "still in flight");
    assert_eq!(w.loose_lost, was.1, "cells lost");
    w.loose_laid - was.0
}

#[test]
fn a_grain_come_down_on_a_movable_body_rides_it() {
    let (mut w, id, ground) = world(Mode::Rigid);
    let before = w.objects[id].volume.solid_count;
    let terrain: u64 = w.terrain.columns.values().map(|c| c.volume.solid_count).sum();
    assert_eq!(drop_grain(&mut w, DVec3::new(0.24, ground + 0.6, 0.24)), 25);
    assert_eq!(w.objects[id].volume.solid_count, before + 25, "the cells are the body's");
    assert_eq!(w.terrain.columns.values().map(|c| c.volume.solid_count).sum::<u64>(), terrain, "none in the terrain");
}

#[test]
fn a_heap_over_an_objects_edge_is_laid_on_both() {
    let (mut w, id, ground) = world(Mode::Static);
    let before = w.objects[id].volume.solid_count;
    let terrain: u64 = w.terrain.columns.values().map(|c| c.volume.solid_count).sum();
    // (its landing cell the last on the box: two of its five columns stand over the ground, 16 cells down)
    assert_eq!(drop_grain(&mut w, DVec3::new(0.475, ground + 0.6, 0.245)), 25);
    let on_box = w.objects[id].volume.solid_count - before;
    let on_ground = w.terrain.columns.values().map(|c| c.volume.solid_count).sum::<u64>() - terrain;
    assert_eq!(on_box + on_ground, 25, "{on_box} on the box, {on_ground} on the ground");
    let o = &w.objects[id];
    let d = o.volume.dims;
    for x in 0..d.x {
        for z in 0..d.z {
            for y in 1..d.y {
                assert!(o.volume.get(x, y, z) == 0 || o.volume.get(x, y - 1, z) != 0, "a cell over nothing at {x} {y} {z}");
            }
        }
    }
}
