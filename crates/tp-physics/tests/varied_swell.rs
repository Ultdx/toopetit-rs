//! The swell changing slowly over the sea (`sea_wave_varied`, the port's): without it the oracle's waves to the bit; with it the same sea on
//! average, its waves higher here and lower there, never the same at two places a wave apart.

use tp_physics::{sea_wave, sea_wave_varied};

#[test]
fn the_varied_swell_keeps_the_sea_level_and_changes_over_it() {
    let wind = Some([0.9, 0.2, 1.0]);
    let (mut sum, mut sq, mut top, mut plain_top, mut n, mut moved) = (0.0, 0.0, 0.0f64, 0.0f64, 0usize, 0.0);
    for i in 0..200 {
        for j in 0..200 {
            let (x, z, t) = (-3000.0 + i as f64 * 17.3, 1200.0 + j as f64 * 13.1, 41.7 + i as f64 * 0.01);
            assert_eq!(sea_wave_varied(x, z, t, f64::INFINITY, wind, false).to_bits(), sea_wave(x, z, t, f64::INFINITY, wind).to_bits());
            let h = sea_wave_varied(x, z, t, f64::INFINITY, wind, true);
            let plain = sea_wave(x, z, t, f64::INFINITY, wind);
            (sum, sq, n) = (sum + h, sq + h * h, n + 1);
            top = top.max(h.abs());
            plain_top = plain_top.max(plain.abs());
            moved += (h - plain).abs();
        }
    }
    let (mean, rms) = (sum / n as f64, (sq / n as f64).sqrt());
    println!("varied: mean {mean:.4} m, rms {rms:.3} m, highest {top:.3} m (plain {plain_top:.3}); moved {:.3} m on average", moved / n as f64);
    assert!(mean.abs() < 0.01 && rms > 0.03, "the sea's level kept: mean {mean}, rms {rms}");
    assert!(top < 1.6 * plain_top, "no wave out of reason: {top} against {plain_top}");
    assert!(moved / n as f64 > 0.02, "the waves changed");
}
