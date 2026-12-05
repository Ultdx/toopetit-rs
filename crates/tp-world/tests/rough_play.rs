//! What rough play broke (`tp-bench play`): a bush cut free falling through the ground, a shot tree's crumbs each made a body.

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{Palette, SparseVolume};
use tp_world::{Command, FIXED_DT, Mode, VoxelWorld};

fn world() -> (VoxelWorld, u8) {
    let palette = Palette::new();
    let steel = palette.material_index("steel").unwrap();
    (VoxelWorld::new_empty(palette), steel)
}

fn fill(v: &mut SparseVolume, lo: IVec3, hi: IVec3, m: u8) {
    for (x, y, z) in (lo.x..hi.x).flat_map(|x| (lo.y..hi.y).flat_map(move |y| (lo.z..hi.z).map(move |z| (x, y, z)))) {
        v.set(x, y, z, m);
    }
}

/// A felled tree lies on its trunk, its crown's airy boxes hold nothing up; a bush has nothing else: it lies on them.
#[test]
fn a_bush_cut_free_rests_on_the_ground() {
    let (mut w, steel) = world();
    let wood = w.palette.material_index("wood").unwrap();
    let mut floor = SparseVolume::new(IVec3::new(192, 16, 192));
    fill(&mut floor, IVec3::ZERO, IVec3::new(192, 16, 192), steel);
    w.add_object("floor", Mode::Static, floor, DVec3::new(0.0, 2.0, 0.0), DQuat::IDENTITY);
    // (one cell in 64: 12 kg/m3)
    let mut bush = SparseVolume::new(IVec3::splat(64));
    for (x, y, z) in (0..16).flat_map(|x| (0..16).flat_map(move |y| (0..16).map(move |z| (x * 4, y * 4, z * 4)))) {
        bush.set(x, y, z, wood);
    }
    let id = w.add_object("bush", Mode::Rigid, bush, DVec3::new(0.6, 2.3, 0.6), DQuat::IDENTITY);
    w.objects[id].felled = true;
    w.attach_dynamic_body(id, DVec3::ZERO, DVec3::ZERO, false);
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    let y = w.objects[id].position.y;
    eprintln!("the floor's top at 2.160 m, the bush at {y:.3}");
    assert!((y - 2.16).abs() < 0.05, "it rests on the floor: {y}");
}

/// While the grains are full, the crumbs a cut leaves loose are gone: a body each, they were thousands.
#[test]
fn crumbs_never_become_bodies_while_the_grains_are_full() {
    let (mut w, steel) = world();
    let mut rack = SparseVolume::new(IVec3::new(64, 64, 64));
    fill(&mut rack, IVec3::ZERO, IVec3::new(64, 4, 64), steel);
    for (x, z) in (0..6).flat_map(|x| (0..6).map(move |z| (20 + x * 4, 20 + z * 4))) {
        fill(&mut rack, IVec3::new(x, 4, z), IVec3::new(x + 1, 40, z + 1), steel);
    }
    let id = w.add_object("rack", Mode::Static, rack, DVec3::ZERO, DQuat::IDENTITY);
    // (resting on the ground, as a scattered tree: cut by parts, `cut_resting.rs`)
    w.objects[id].rests_on = Some(tp_world::supports::RestsOn::Terrain);
    w.refresh_statics();
    while w.granular.grains.len() < tp_physics::MAX_GRAINS {
        w.granular.spawn_grain(DVec3::new(30.0, 60.0, 30.0), DVec3::ZERO, 0, steel, 1, 0);
    }
    let before = w.objects.len();
    // (the pins cut through at mid-height: 36 crumbs of a dozen cells over the cut)
    w.apply_command(Command::Dig { center: DVec3::new(0.32, 0.2, 0.32), radius_m: 0.16, material: None });
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let left = w.objects.get(id).map_or(0, |o| o.volume.solid_count);
    eprintln!("{} objects, then {}; {left} cells left in the rack", before, w.objects.len());
    assert!(left < 64 * 64 * 4 + 36 * 30, "the pins are cut");
    assert_eq!(w.objects.len(), before, "no crumb became an object");
}
