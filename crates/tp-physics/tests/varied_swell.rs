//! The swell changing slowly over the sea (`sea_wave_varied`, the port's): without it the oracle's waves to the bit; with it the same sea on
//! average, its waves higher here and lower there, never the same at two places a wave apart.

use glam::DVec2;
use tp_physics::{SeaMap, sea_wave, sea_wave_varied};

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

/// A line through the gap and two lines in the lee of round islands. Measure
/// travel from the surface, including its envelope and the real distance map.
/// For a travelling profile h(x - vt), -h_t times its slope points downwave.
#[test]
fn the_swell_crosses_a_channel_and_keeps_going_past_the_islands() {
    for rotation in [0.0_f64, std::f64::consts::FRAC_PI_2, -0.3, std::f64::consts::PI - 0.3] {
        let heading = DVec2::from_angle(0.3 + rotation);
        let across = heading.perp();
        let doc = serde_json::json!({"windDir":0.3, "swellDir":0.3 + rotation, "sea":0.45});
        let sea = tp_scene::weather::Weather::from_value(Some(&doc), 0).sea(0.0);
        let wind = Some([sea.c, sea.s, sea.gain]);
        let map = SeaMap::build(
            |x, z| {
                let p = DVec2::new(x, z);
                Some(20.0 - p.dot(heading).hypot(p.dot(across).abs() - 36.0))
            },
            0.0,
            [0.0; 2],
            2.0,
            192.0,
            true,
        );
        let mut worst = 0.0_f64;
        let mut change = 0.0_f64;
        let mut back = 0;
        for (along, side) in [(-150.0, 0.0), (0.0, -6.0), (0.0, 0.0), (0.0, 6.0), (34.0, -36.0), (34.0, 36.0), (80.0, 36.0)] {
            let at = heading * along + across * side;
            let mut travel = DVec2::ZERO;
            let mut interval = DVec2::ZERO;
            // Keep the original 96-sample probes. Measure both opposing
            // cardinal headings over several slower envelope cycles too.
            let steps = if rotation == 0.0 || rotation == std::f64::consts::FRAC_PI_2 { 96 } else { 384 };
            for step in 0..steps {
                let t = step as f64 * 0.37;
                for advance in [-3.0, 0.0, 3.0] {
                    let p = at + heading * advance;
                    let level = |q: DVec2, time| {
                        let d = map.distance(q.x, q.y);
                        assert!(d >= 6.0);
                        sea_wave_varied(q.x, q.y, time, d, wind, true)
                    };
                    let open = sea_wave_varied(p.x, p.y, t, f64::INFINITY, wind, true);
                    change = change.max((level(p, t) - open).abs());
                    // Sample across a metre each way to favour the longer waves.
                    let slope = |v| level(p + v, t) - level(p - v, t);
                    let dt = level(p, t + 0.2) - level(p, t - 0.2);
                    interval -= dt * DVec2::new(slope(heading), slope(across));
                }
                // A reversal lasting several wave periods must not disappear
                // in the longer average used to estimate the heading.
                if step % 24 == 23 {
                    back += usize::from(interval.x <= 0.0);
                    travel += interval;
                    interval = DVec2::ZERO;
                }
            }
            let angle = travel.y.atan2(travel.x).to_degrees();
            eprintln!("turn={rotation:.2} at ({along}, {side}) travel={angle:.2} deg");
            worst = worst.max(angle.abs());
        }
        eprintln!("max height change from open water {change:.6} m, worst turn {worst:.2} deg, {back} reversed");
        assert_eq!(back, 0);
        assert!(worst < 10.0);
        assert_eq!(change, 0.0);
    }
}

#[test]
fn the_local_turn_fades_into_open_water_and_keeps_a_quiet_waterline() {
    let mut peak = 0.0_f64;
    for i in 0..48 {
        let level = |shore| sea_wave_varied(3.75, -6.25, 0.25 * i as f64, shore, Some([1.0, 0.0, 0.45]), true);
        let open = level(f64::INFINITY);
        assert_eq!(level(0.0), 0.0);
        assert_eq!(level(6.0), open);
        for j in 1..24 {
            let f = j as f64 / 24.0;
            let faded = open * f * f * (3.0 - 2.0 * f);
            peak = peak.max((level(f * 6.0) - faded).abs());
        }
    }
    eprintln!("peak effect of local refraction on height {:.3} mm", peak * 1000.0);
    assert!((0.0001..0.01).contains(&peak));
}
