//! The granular flow in the world (A6): a pile of sand laid by hand slides down to its angle of repose (Invariant #8: the drop over the
//! 8-voxel base counted from the grain's own level); switched off, it keeps its shape; at a flatter angle of repose, its slope is flatter.

use glam::DVec3;
use tp_voxel::Palette;
use tp_world::{Command, FIXED_DT, VoxelWorld};

/// A flat world, a ball of sand of 30 cm laid on its ground, `seconds` stepped: the pile's heights over the ground every 10 cm out
/// from its middle, and the steps' longest (ms).
fn pile(flow: bool, set: impl FnOnce(&mut VoxelWorld, u8), seconds: usize) -> (Vec<f64>, f64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = flow;
    let sand = w.palette.material_index("sand").unwrap();
    set(&mut w, sand);
    let (x, z) = (0.31, 0.27);
    let g = w.terrain.ground_height_m(x, z);
    w.apply_command(Command::Dig { center: DVec3::new(x, g + 0.25, z), radius_m: 0.3, material: Some(sand) });
    let mut worst = 0.0f64;
    for _ in 0..seconds * 60 {
        let t = std::time::Instant::now();
        w.step(FIXED_DT);
        worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
    }
    let heights = (0..9).map(|k| w.terrain.ground_height_m(x + 0.1 * k as f64, z) - g).collect();
    (heights, worst)
}

/// The pile's slope between 10 cm and 50 cm out from its middle (degrees).
fn slope(h: &[f64]) -> f64 {
    ((h[1] - h[5]) / 0.4).atan().to_degrees()
}

#[test]
fn a_pile_of_sand_slides_to_its_angle_of_repose() {
    let (kept, _) = pile(false, |_, _| {}, 3);
    let (flowed, worst) = pile(true, |_, _| {}, 3);
    println!("off: {kept:.2?}; on: {flowed:.2?}, its slope {:.1}°, the longest step {worst:.1} ms", slope(&flowed));
    // (off: a ball, steep at its rim; on: a cone at sand's angle, 32° by the 8-voxel rule)
    assert!(kept[3] < 0.05 && kept[0] > 0.4, "switched off, the ball keeps its shape: {kept:.2?}");
    assert!(flowed[0] < kept[0] - 0.1, "its top comes down: {:.2} -> {:.2}", kept[0], flowed[0]);
    assert!(flowed[4] > 0.05, "it spreads past its rim: {flowed:.2?}");
    let s = slope(&flowed);
    assert!((25.0..=38.0).contains(&s), "at sand's angle of repose: {s:.1}°");
}

#[test]
fn a_flatter_angle_of_repose_leaves_a_flatter_pile_and_a_matter_switched_off_stays() {
    let (sand, _) = pile(true, |_, _| {}, 3);
    let (flat, _) = pile(true, |w, m| w.set_repose_deg(m, 15.0), 4);
    let (off, _) = pile(true, |w, m| w.set_granular_enabled(m, false), 3);
    println!("34°: {sand:.2?} ({:.1}°); 15°: {flat:.2?} ({:.1}°); off: {off:.2?}", slope(&sand), slope(&flat));
    assert!(slope(&flat) < slope(&sand) - 5.0, "flatter at 15°: {:.1}° against {:.1}°", slope(&flat), slope(&sand));
    assert!(off[0] > 0.4 && off[3] < 0.05, "switched off, it keeps its shape: {off:.2?}");
}
