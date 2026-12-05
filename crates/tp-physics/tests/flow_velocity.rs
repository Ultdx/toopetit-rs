//! The water's velocity from its fluxes (`ShallowWater::column_velocity`), what its current drawn shows: down a channel fed at one end it
//! runs downstream and carries what is poured in; a still pond's is nought.

use tp_physics::{ShallowConfig, ShallowWater};

/// A channel 4 columns wide (z 1 to 4) and 96 long, its bed falling 1 cell in 12 along x, walls 40 cells high elsewhere.
fn channel(x: i32, z: i32) -> f64 {
    if (0..96).contains(&x) && (1..=4).contains(&z) { (96 - x) as f64 / 12.0 } else { 40.0 }
}

#[test]
fn a_channels_water_runs_downstream_and_carries_its_inflow() {
    let mut w = ShallowWater::new(ShallowConfig::default());
    let c = w.config.cell;
    let per_l = 1.0 / 1000.0 / (c * c * c);
    let mut ground = channel;
    // (2 L/s poured in at the top, drained at the bottom)
    w.flow_cells(2, 2, 2.0 * per_l, &mut ground);
    w.flow_cells(93, 2, -50.0 * per_l, &mut ground);
    let mut trace = Vec::new();
    for s in 0..2400 {
        w.step(1.0 / 60.0, usize::MAX, &mut ground);
        if s >= 2280 {
            trace.push(w.column_velocity(48, 2).unwrap_or([0.0; 2]));
        }
    }
    // (through the section at x = 48: the velocity times the depth times a cell, summed over its width)
    let mut carried = 0.0;
    for z in 1..=4 {
        let Some(v) = w.column_velocity(48, z) else { continue };
        let (t, i) = (w.tiles.get(&(3, 0)).unwrap(), (z * 16) as usize);
        carried += v[0] * t.depth[i] * c * c;
        assert!(v[0] > 0.0, "downstream at (48, {z}): {v:?}");
    }
    let jumps = trace.windows(2).map(|p| (p[1][0] - p[0][0]).abs().max((p[1][1] - p[0][1]).abs())).fold(0.0f64, f64::max);
    let mean = trace.iter().map(|v| v[0]).sum::<f64>() / trace.len() as f64;
    println!("carried {:.3} L/s of 2; at (48, 2) {mean:.3} m/s down the channel, its largest change a step {jumps:.4} m/s", carried * 1000.0);
    assert!((carried * 1000.0 - 2.0).abs() < 0.5, "the inflow carried: {} L/s", carried * 1000.0);

    // (drawn: the corner x 48, z 2 of the column there packs what the 4 × 4 columns around it carry over their depth)
    w.draw_flow = true;
    let inst = w.build_tile_instances(3, 0);
    let o = (2 * 16) * tp_physics::FLOW_FLOATS;
    assert_eq!(inst.len(), 256 * tp_physics::FLOW_FLOATS, "16 floats a column with its current");
    let bits = inst[o + 12].to_bits();
    let packed = [half(bits as u16), half((bits >> 16) as u16)];
    let (mut sx, mut sz, mut sd) = (0.0, 0.0, 0.0);
    for z in 0..4 {
        for x in 46..50 {
            if let Some(v) = w.column_velocity(x, z) {
                let d = w.tiles[&(x.div_euclid(16), 0)].depth[(x.rem_euclid(16) + 16 * z) as usize];
                (sx, sz, sd) = (sx + v[0] * d, sz + v[1] * d, sd + d);
            }
        }
    }
    let want = [sx / sd, sz / sd];
    println!("corner (48, 2): packed {packed:?}, from column_velocity {want:?}");
    assert!((packed[0] as f64 - want[0]).abs() < 2e-3 * want[0].abs().max(0.1) && (packed[1] as f64 - want[1]).abs() < 2e-3, "packed as computed");
}

/// A half float's value (normal ones and nought).
fn half(h: u16) -> f32 {
    let e = (h >> 10) & 0x1f;
    let m = (h & 0x3ff) as f32 / 1024.0;
    let v = if e == 0 { 0.0 } else { (1.0 + m) * 2f32.powi(e as i32 - 15) };
    if h & 0x8000 != 0 { -v } else { v }
}

#[test]
fn a_still_ponds_water_does_not_move() {
    let mut w = ShallowWater::new(ShallowConfig::default());
    let c = w.config.cell;
    let per_l = 1.0 / 1000.0 / (c * c * c);
    let mut ground = |x: i32, z: i32| if (0..24).contains(&x) && (0..24).contains(&z) { 0.0 } else { 40.0 };
    w.flow_cells(12, 12, 20.0 * per_l, &mut ground);
    for _ in 0..600 {
        w.step(1.0 / 60.0, usize::MAX, &mut ground);
    }
    w.unsource(12, 12, &mut ground);
    for _ in 0..1800 {
        w.step(1.0 / 60.0, usize::MAX, &mut ground);
    }
    let mut most = 0.0f64;
    for z in 0..24 {
        for x in 0..24 {
            if let Some(v) = w.column_velocity(x, z) {
                most = most.max(v[0].hypot(v[1]));
            }
        }
    }
    println!("a still pond's fastest column: {most:.5} m/s");
    assert!(most < 0.01, "still: {most} m/s");
}

#[test]
fn half_floats_pack_the_velocities() {
    use tp_physics::half_bits;
    assert_eq!([half_bits(1.0), half_bits(0.5), half_bits(-2.0), half_bits(8.0), half_bits(0.0)], [0x3c00, 0x3800, 0xc000, 0x4800, 0]);
    assert_eq!(half_bits(0.1), 0x2e66, "0.1 to the nearest half");
    assert_eq!(half_bits(1e-6), 0, "flushed");
}
