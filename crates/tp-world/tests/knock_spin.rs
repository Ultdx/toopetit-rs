//! A blast's push spins a body at most as a blow on its matter would (`knockSpin`, the oracle's `knock-spin.test.mjs`): a thin steel rod
//! turned 45°, pushed as a blast 25 cm from its middle pushes it (at its box's corner nearest the blast, away through its middle: the
//! knock of `VoxelWorld::explode`, which calls the same `apply_impulse_spun`; the port's blast carves the rod, the oracle's test's has
//! `energy: 0`); and no body faster than `world.speedMost` nor `spinMost` (`tame`), its directions kept.

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{Palette, SparseVolume};
use tp_world::{FIXED_DT, Mode, VoxelWorld};

/// A rod of steel 3 × 40 × 3 cells turned 45° about z over a steel floor, a blast 25 cm from its middle: its speeds and rim after
/// (`spin`: the bound, `knock_spin`).
fn knocked(spin: f64) -> (DVec3, DVec3, f64) {
    let palette = Palette::new();
    let steel = palette.material_index("steel").unwrap();
    let mut w = VoxelWorld::new_empty(palette);

    let mut floor = SparseVolume::new(IVec3::new(208, 16, 208));
    for z in 0..200 {
        for x in 0..200 {
            for y in 0..16 {
                floor.set(x, y, z, steel);
            }
        }
    }
    w.add_object("floor", Mode::Static, floor, DVec3::ZERO, DQuat::IDENTITY);
    let mut rod = SparseVolume::new(IVec3::new(16, 48, 16));
    for y in 0..40 {
        for z in 0..3 {
            for x in 0..3 {
                rod.set(x, y, z, steel);
            }
        }
    }
    let q = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
    let id = w.add_object("rod", Mode::Rigid, rod, DVec3::new(1.0, 1.2, 1.0), q);
    w.refresh_statics();
    let o = &w.objects[id];
    let half = DVec3::new(3.0, 40.0, 3.0) * 0.005;
    let mid = o.position + o.rotation * half;
    // (the blast's knock: at the corner of its box nearest the blast, away from it through its middle)
    let centre = mid + DVec3::new(0.25, 0.05, 0.1);
    let (lo, hi) = o.world_aabb();
    let at = centre.clamp(lo, hi);
    let dir = (mid - centre + DVec3::new(0.0, 0.05, 0.0)).normalize();
    let h = o.body.unwrap();
    w.physics.apply_impulse_spun(h, at, dir * 2.0, spin, mid, half.length());
    let (_, _, v, a, _) = w.physics.body_pose(h).unwrap();
    (v, a, (3.0f64 * 3.0 + 40.0 * 40.0 + 3.0 * 3.0).sqrt() * 0.005)
}

#[test]
fn a_blast_spins_a_thin_rod_at_most_as_a_blow_at_its_end_would() {
    let (v, w, rim) = knocked(tp_physics::DEFAULT_KNOCK_SPIN);
    let (v0, w0, _) = knocked(f64::INFINITY);
    eprintln!("bounded: {:.3} m/s, {:.1} rad/s (rim {:.3} m/s); unbounded: {:.3} m/s, {:.1} rad/s", v.length(), w.length(), w.length() * rim, v0.length(), w0.length());
    assert!((v.length() - v0.length()).abs() < 1e-3, "the push the same: {v} against {v0}");
    assert!(v.length() > 0.5, "pushed: {v}");
    assert!(w.length() * rim <= 3.0 * v.length() * 1.001, "its rim {} m/s for {} m/s", w.length() * rim, v.length());
    assert!(w0.length() > 3.0 * w.length(), "unbounded {} rad/s, bounded {}", w0.length(), w.length());
}

#[test]
fn a_body_faster_than_any_world_has_is_tamed_before_the_step() {
    let palette = Palette::new();
    let steel = palette.material_index("steel").unwrap();
    let mut w = VoxelWorld::new_empty(palette);
    let mut rod = SparseVolume::new(IVec3::new(16, 48, 16));
    for y in 0..40 {
        rod.set(1, y, 1, steel);
    }
    let id = w.add_object("rod", Mode::Rigid, rod, DVec3::new(1.0, 50.0, 1.0), DQuat::IDENTITY);
    let h = w.objects[id].body.unwrap();
    let rb = &mut w.physics.bodies[h];
    rb.set_linvel(rapier3d::prelude::Vector::new(3000.0, 4000.0, 0.0), true);
    rb.set_angvel(rapier3d::prelude::Vector::new(0.0, 40000.0, 0.0), true);
    let before = w.physics.stats.too_fast;
    w.step(FIXED_DT);
    let (_, _, v, a, _) = w.physics.body_pose(h).unwrap();
    assert!(v.length() <= 300.0 + 1.0, "{v}");
    assert!(a.length() <= 1000.0 + 1.0, "{a}");
    assert!((v.x / v.length() - 0.6).abs() < 0.01 && (v.y / v.length() - 0.8).abs() < 0.01, "its direction: {v}");
    assert_eq!(w.physics.stats.too_fast - before, 1);
}
