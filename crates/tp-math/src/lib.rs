//! Core math, geometry, deterministic PRNGs, hashes, and noise functions with bit-level
//! parity against the TypeScript reference engine (`test-voxel-engine`).
//!
//! Precision convention:
//! - World coordinates, camera eye, and terrain bounds use `DVec3` / `DQuat` (`f64`).
//! - Local physics and camera-relative GPU coordinates use `Vec3` / `Quat` (`f32`).

pub use glam::{
    DQuat, DVec2, DVec3, DVec4, IVec2, IVec3, Mat3, Mat4, Quat, UVec2, UVec3, Vec2, Vec3, Vec4,
};

pub mod geom;
pub mod js;
pub mod js_math;
pub mod noise;
pub mod rng;

pub use geom::{
    Aabb, AabbF32, CellGrid, hypot2, hypot3, ray_box, ray_box_f32, segment_to_square,
    segment_within, transformed_bounds, transformed_bounds_f32, yaw_dquat, yaw_quat,
};
pub use js::{fdlibm_pow, js_asin, js_atan, js_atan2, js_cos, js_lattice_mix, js_lattice_mix2, js_sin, js_to_fixed, js_to_int32};
pub use js_math::{js_cbrt, js_exp, js_hypot, js_pow, js_round, js_tan};
pub use noise::{
    GRADIENT_SLOPE, GradientNoise3, NOISE_BOUND, ValueNoise2, ValueNoise3, smoothstep,
    smoothstep_f32,
};
pub use rng::{
    Mulberry32, Xorshift32, cover_hash, first_random, hash2_f64, hash3_f64, instance_threshold,
    rule_hash,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry_first_random_matches() {
        for seed in [-100, -5, 0, 1, 2, 21, 77, 123456, i32::MAX, i32::MIN] {
            let mut rng = Mulberry32::new(seed);
            assert_eq!(rng.next_f64(), first_random(seed));
        }
    }

    #[test]
    fn oracle_hashes_match_ts_bit_for_bit() {
        // Golden vectors from test-voxel-engine (phase1-oracle.mjs).
        assert_eq!(rule_hash(0, 0, 0), 0);
        assert_eq!(rule_hash(17, -42, 1337), 1_405_348_852);
        assert_eq!(rule_hash(-99999, 54321, -7), 2_311_153_125);

        assert_eq!(instance_threshold(0, 0, 0, 0), 137);
        assert_eq!(instance_threshold(3, -12, 45, 7), 22);
        assert_eq!(instance_threshold(11, 500, -300, 2), 57);
    }

    #[test]
    fn hypot_edge_cases_and_stability() {
        assert_eq!(hypot2(3.0, 4.0), 5.0);
        assert_eq!(hypot2(0.0, -0.0), 0.0);
        assert!(hypot2(f64::INFINITY, f64::NAN).is_infinite());
        assert!(hypot2(f64::NAN, 1.0).is_nan());
        assert!((hypot2(1e200, 1e200) - 2.0_f64.sqrt() * 1e200).abs() < 1e186);
        assert_eq!(hypot3(2.0, 3.0, 6.0), 7.0);
        assert_eq!(hypot3(0.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn ray_box_and_transformed_bounds_match_oracle() {
        assert_eq!(
            ray_box(DVec3::ZERO, DVec3::X, DVec3::new(2.0, -1.0, -1.0), DVec3::new(5.0, 1.0, 1.0)),
            Some((2.0, 5.0))
        );
        assert_eq!(
            ray_box(DVec3::new(3.0, 0.0, 0.0), DVec3::X, DVec3::new(2.0, -1.0, -1.0), DVec3::new(5.0, 1.0, 1.0)),
            Some((0.0, 2.0))
        );
        assert_eq!(
            ray_box(DVec3::new(0.0, 2.0, 0.0), DVec3::X, DVec3::new(2.0, -1.0, -1.0), DVec3::new(5.0, 1.0, 1.0)),
            None
        );
        assert_eq!(
            ray_box(
                DVec3::new(-1.0, -2.0, -3.0),
                DVec3::new(0.5, 1.0, 1.5),
                DVec3::splat(1.0),
                DVec3::new(4.0, 5.0, 6.0)
            ),
            Some((4.0, 6.0))
        );

        let q = DQuat::from_xyzw(0.1, -0.7, 0.2, 0.67).normalize();
        let b = transformed_bounds(
            DVec3::new(-1.0, -2.0, -3.0),
            DVec3::new(4.0, 5.0, 6.0),
            DVec3::new(10.0, 20.0, 30.0),
            q,
        );
        let exp_min = DVec3::new(2.2010314490848426, 15.56092628172717, 28.205480837293962);
        let exp_max = DVec3::new(13.621296389928203, 26.268075639599555, 34.28486196784306);
        assert!((b.min - exp_min).length() < 1e-12, "min mismatch: {:?} vs {:?}", b.min, exp_min);
        assert!((b.max - exp_max).length() < 1e-12, "max mismatch: {:?} vs {:?}", b.max, exp_max);
    }

    #[test]
    fn segment_to_square_matches_oracle() {
        assert_eq!(segment_to_square(0.0, 0.0, 10.0, 10.0, 2.0, 2.0, 4.0, 4.0), 0.0);
        let d1 = segment_to_square(0.0, 0.0, 1.0, 0.0, 3.0, 4.0, 5.0, 6.0);
        assert!((d1 - 4.47213595499958).abs() < 1e-12);
        let d2 = segment_to_square(-2.0, 5.0, 8.0, 5.0, 1.0, 1.0, 4.0, 3.0);
        assert!((d2 - 2.0).abs() < 1e-12);
        assert!(segment_within(-2.0, 5.0, 8.0, 5.0, 1.0, 1.0, 4.0, 3.0, 2.0));
        assert!(!segment_within(-2.0, 5.0, 8.0, 5.0, 1.0, 1.0, 4.0, 3.0, 1.99));
    }

    #[test]
    fn cell_grid_mark_and_query() {
        let mut g = CellGrid::new(IVec3::new(-4, 0, -4), IVec3::new(4, 8, 4));
        assert!(!g.any(IVec3::new(-4, 0, -4), IVec3::new(4, 8, 4)));
        g.mark(IVec3::new(1, 2, -1), IVec3::new(2, 3, 0));
        assert!(g.any(IVec3::new(2, 3, 0), IVec3::new(4, 5, 4)));
        assert!(!g.any(IVec3::new(-4, 0, -4), IVec3::new(0, 8, 4)));
        assert!(g.any_cells(1, 2, -1, 1, 2, -1));
        g.clear();
        assert!(!g.any_cells(-4, 0, -4, 4, 8, 4));
    }

    #[test]
    fn value_noise_3_column_matches_sample() {
        let vn = ValueNoise3::new(42);
        for &(x, y, z) in &[(0.3, 1.7, -2.4), (-5.2, 0.0, 11.8), (12.5, -3.25, 4.75)] {
            let v = vn.sample(x, y, z);
            assert!((0.0..=1.0).contains(&v));
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let z0 = z.floor() as i32;
            let sy = smoothstep(y - y0 as f64);
            let sz = smoothstep(z - z0 as f64);
            let a = vn.column(x0, y0, z0, sy, sz);
            let b = vn.column(x0 + 1, y0, z0, sy, sz);
            assert_eq!(v, a + (b - a) * smoothstep(x - x0 as f64));
        }
    }

    #[test]
    fn gradient_noise_bounded_and_deterministic() {
        let g1 = GradientNoise3::new(322);
        let g2 = GradientNoise3::new(322);
        for i in -10..10 {
            let v1 = g1.sample(i as f64 * 0.37, i as f64 * -0.19, i as f64 * 0.71);
            let v2 = g2.sample(i as f64 * 0.37, i as f64 * -0.19, i as f64 * 0.71);
            assert_eq!(v1, v2);
            assert!(v1.abs() <= NOISE_BOUND);
            let f = g1.fbm(i as f64 * 12.3, i as f64 * -4.7, i as f64 * 8.1, 16.0, 4, 2.5);
            assert!(f.abs() <= 2.5 + 1e-9);
        }
    }
}
