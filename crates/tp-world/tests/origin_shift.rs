//! The floating origin shifts by steps of 64 m once the focus is more than 512 m from it, every body with it: what rests on the static matter
//! still rests on it, what falls after the shift lands on it.

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{Palette, SparseVolume};
use tp_world::{FIXED_DT, Mode, VoxelWorld};

fn block(dims: IVec3, m: u8) -> SparseVolume {
    let mut v = SparseVolume::new(dims);
    for (x, y, z) in (0..dims.x).flat_map(|x| (0..dims.y).flat_map(move |y| (0..dims.z).map(move |z| (x, y, z)))) {
        v.set(x, y, z, m);
    }
    v
}

#[test]
fn what_rests_on_the_ground_still_does_after_the_origin_shifts() {
    let palette = Palette::new();
    let steel = palette.material_index("steel").unwrap();
    let mut w = VoxelWorld::new_empty(palette);
    w.focus = DVec3::new(505.0, 1.0, 0.0);
    w.add_object("floor", Mode::Static, block(IVec3::new(192, 16, 192), steel), DVec3::new(505.0, 2.0, 0.0), DQuat::IDENTITY);
    let cube = |w: &mut VoxelWorld, name: &str, x: f64, y: f64| w.add_object(name, Mode::Rigid, block(IVec3::splat(16), steel), DVec3::new(505.0 + x, y, 0.6), DQuat::IDENTITY);
    let a = cube(&mut w, "before", 0.2, 2.2);
    for _ in 0..40 {
        w.step(FIXED_DT);
    }
    let (y0, shifts) = (w.objects[a].position.y, w.physics.origin.shifts);
    w.focus.x = 530.0;
    let b = cube(&mut w, "after", 0.8, 2.3);
    for _ in 0..90 {
        w.step(FIXED_DT);
    }
    let (ya, yb) = (w.objects[a].position.y, w.objects[b].position.y);
    eprintln!("the floor's top at 2.160 m; before the shift at {y0:.4}; {} shift; then at {ya:.4}, one dropped after it at {yb:.4}", w.physics.origin.shifts - shifts);
    assert!((y0 - 2.16).abs() < 0.01, "it rests on the floor");
    assert_eq!(w.physics.origin.shifts, shifts + 1);
    assert!((ya - y0).abs() < 0.005, "still there");
    assert!((yb - 2.16).abs() < 0.01, "landed on the floor");
}
