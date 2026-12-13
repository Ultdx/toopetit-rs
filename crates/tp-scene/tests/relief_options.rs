//! What a terrain's description may ask of its relief besides the oracle's: how a map is read between its nodes, what lies beyond it, the
//! fine noise kept over it; patches of matter bent off their lattice; a band along a shore.

use serde_json::{Value, json};
use tp_scene::{GeneratorContext, SceneError, TerrainGenerator, TerrainParams};
use tp_voxel::{Palette, VoxelGenerator};

fn made(params: Value, dims: [i32; 3]) -> Result<TerrainGenerator, SceneError> {
    let params: TerrainParams = serde_json::from_value(params).unwrap();
    let palette = Palette::new();
    let none = Default::default();
    TerrainGenerator::new(&params, dims, &GeneratorContext::simple(1, &palette, "stone", &none))
}

/// A roof: its ridge at z = 400 (height 1 000), its eaves at 800 every other row.
fn roof(shape: &str, more: Value) -> Value {
    let heights: Vec<f64> = (0..9).flat_map(|j| (0..9).map(move |_| if j == 4 { 1000.0 } else { 1000.0 - 50.0 * (j as f64 - 4.0).abs() })).collect();
    let mut map = json!({ "origin": [0, 0], "step": 100, "size": [9, 9], "heights": heights, "mode": "replace", "shape": shape });
    map.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    json!({ "surface": "stone", "base": 0, "amplitude": 0, "roughness": 0, "heightmap": map })
}

#[test]
fn a_map_is_read_as_asked_between_its_nodes() {
    let at = |shape: &str, x: f64, z: f64| made(roof(shape, json!({})), [16, 16, 16]).unwrap().height_at(x, z);
    // (the ridge kept sharp, rounded by an eighth of its fall with a spline)
    assert!((at("smooth", 400.0, 400.0) - 987.5).abs() < 0.01, "{}", at("smooth", 400.0, 400.0));
    for shape in ["linear", "facets"] {
        assert_eq!(at(shape, 400.0, 400.0), 1000.0, "{shape}");
        for (z, h) in [(350.0, 975.0), (399.0, 999.5), (401.0, 999.5), (250.0, 925.0)] {
            assert!((at(shape, 437.0, z) - h).abs() < 1e-3, "{shape} at {z}: {}", at(shape, 437.0, z));
        }
    }
    // (a cell whose corners are not in a plane: curved or folded)
    let mut p = roof("linear", json!({}));
    p["heightmap"]["heights"][9 * 2 + 2] = json!(1100.0);
    let linear = made(p.clone(), [16, 16, 16]).unwrap();
    p["heightmap"]["shape"] = json!("facets");
    let facets = made(p, [16, 16, 16]).unwrap();
    assert_eq!((linear.height_at(200.0, 200.0), facets.height_at(200.0, 200.0)), (1100.0, 1100.0));
    let bent = (0..10).map(|k| (linear.height_at(205.0 + 9.0 * k as f64, 230.0) - facets.height_at(205.0 + 9.0 * k as f64, 230.0)).abs()).fold(0.0, f64::max);
    assert!(bent > 5.0, "two readings of one cell: {bent}");
    let e = made(roof("linear", json!({ "shape": "linear", "outside": { "height": 10.0, "fade": -4.0 } })), [16, 16, 16]);
    assert!(e.is_err(), "a fade over 0");
}

#[test]
fn the_land_goes_where_it_is_told_beyond_a_map() {
    let without = made(roof("linear", json!({})), [16, 16, 16]).unwrap();
    assert_eq!(without.height_at(400.0, 9000.0), 800.0, "its edge's height goes on");
    let with = made(roof("linear", json!({ "outside": { "height": 120.0, "fade": 200.0 } })), [16, 16, 16]).unwrap();
    assert_eq!((with.height_at(400.0, 9000.0), with.height_at(-5000.0, 400.0)), (120.0, 120.0));
    for (x, z) in [(400.0, 400.0), (13.0, 710.0), (790.0, 90.0)] {
        assert_eq!(with.height_at(x, z), without.height_at(x, z), "the map itself untouched");
    }
    let out: Vec<f64> = (0..=20).map(|k| with.height_at(400.0, 800.0 + 15.0 * k as f64)).collect();
    assert!(out.windows(2).all(|w| w[1] <= w[0]) && out[0] == 800.0 && out[20] == 120.0, "down without a step: {out:?}");
    assert!(out.windows(2).all(|w| w[0] - w[1] < 120.0));
}

#[test]
fn a_replacing_map_keeps_its_fine_noise_when_asked() {
    let flat = made(roof("linear", json!({})), [16, 16, 16]).unwrap();
    let rough = made(roof("linear", json!({ "roughness": 6.0 })), [16, 16, 16]).unwrap();
    let d: Vec<f64> = (0..400).map(|k| rough.height_at(1.7 * k as f64, 333.0) - flat.height_at(1.7 * k as f64, 333.0)).collect();
    let (lo, hi) = d.iter().fold((0.0f64, 0.0f64), |(l, h), &v| (l.min(v), h.max(v)));
    assert!(hi - lo > 2.0 && hi <= 6.0 && lo >= -6.0, "{lo}..{hi}");
}

/// The matter on top of each column of a square of 64 by 64, its first at `at`.
fn tops(params: &Value, at: [i32; 2]) -> Vec<u8> {
    let p: TerrainParams = serde_json::from_value(params.clone()).unwrap();
    let palette = Palette::new();
    let none = Default::default();
    let mut ctx = GeneratorContext::simple(1, &palette, "stone", &none);
    ctx.offset = [at[0], 0, at[1]];
    let g = TerrainGenerator::new(&p, [64, 1100, 64], &ctx).unwrap();
    (0..64 * 64)
        .map(|k| {
            let (x, z) = (k % 64, k / 64);
            let y = g.height_at((at[0] + x) as f64, (at[1] + z) as f64).ceil() as i32 - 1;
            g.at(x, y, z)
        })
        .collect()
}

#[test]
fn large_patches_are_bent_off_their_lattice() {
    let params = |warp: f64| {
        json!({ "surface": "stone", "base": 500, "amplitude": 0, "roughness": 0,
            "rules": [{ "surface": "grass", "noise": { "size": 900, "above": 0.5, "seed": 3, "warp": warp } }] })
    };
    // (both matters about as much as without it, a good part of the cells the other's)
    let all = |warp: f64| -> Vec<u8> { (0..49).flat_map(|k| tops(&params(warp), [1310 * (k % 7), 1310 * (k / 7)])).collect() };
    let (plain, bent) = (all(0.0), all(1.0));
    let grass = Palette::new().material_index("grass").unwrap();
    let share = |t: &[u8]| t.iter().filter(|&&m| m == grass).count() as f64 / t.len() as f64;
    let moved = plain.iter().zip(&bent).filter(|(a, b)| a != b).count() as f64 / plain.len() as f64;
    println!("grass on {:.2} and {:.2}, {moved:.2} changed", share(&plain), share(&bent));
    assert!((0.1..0.9).contains(&share(&plain)) && (share(&plain) - share(&bent)).abs() < 0.2 && moved > 0.05);
    // (a wave and patches of 100 m; not of a kilometre)
    let sized = |n: i32| made(json!({ "surface": "stone", "rules": [{ "surface": "grass", "noise": { "size": n, "above": 0.5 }, "below": 900, "wave": { "size": n, "amplitude": 40 } }] }), [16, 16, 16]);
    assert!(sized(10_000).is_ok() && sized(100_000).is_err());
}

#[test]
fn a_shore_is_a_band_along_the_waters_line() {
    // (a plane rising 1 in 2 along z from 600 to 1 000: the sea at 800, its shore at z = 400)
    let heights: Vec<f64> = (0..9).flat_map(|j| (0..9).map(move |_| 600.0 + 50.0 * j as f64)).collect();
    let params = json!({ "surface": "stone", "base": 0, "amplitude": 0, "roughness": 0,
        "heightmap": { "origin": [0, 0], "step": 100, "size": [9, 9], "heights": heights, "mode": "replace", "shape": "linear" },
        "zones": [{ "id": "shore", "box": [0, 0, 800, 800], "cell": 10, "shore": { "level": 800, "within": 60, "soft": 10 } }],
        "rules": [{ "zone": "shore", "surface": "sand" }] });
    let g = made(params, [16, 16, 16]).unwrap();
    for (z, inside) in [(400.0, true), (345.0, true), (455.0, true), (320.0, false), (480.0, false), (100.0, false), (700.0, false)] {
        assert_eq!(g.zone_weight("shore", 400.0, z) > 127, inside, "at {z}: {}", g.zone_weight("shore", 400.0, z));
    }
}

#[test]
fn a_steep_zone_goes_on_over_the_flats_within_it() {
    // (two walls of 3 m, 1 in 0.5, a ledge of 1 m between them, a plateau behind)
    let row = [0.0, 0.0, 0.0, 100.0, 200.0, 300.0, 300.0, 300.0, 400.0, 500.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0];
    let heights: Vec<f64> = row.iter().flat_map(|&h| [h + 500.0; 17]).collect();
    let weight = |grow: f64, z: f64| {
        let params = json!({ "surface": "stone", "base": 0, "amplitude": 0, "roughness": 0,
            "heightmap": { "origin": [0, 0], "step": 50, "size": [17, 17], "heights": heights, "mode": "replace", "shape": "linear" },
            "zones": [{ "id": "cliff", "box": [0, 0, 800, 800], "cell": 25, "slope": { "above": 1.0, "soft": 0.2, "span": 25, "grow": grow } }] });
        made(params, [16, 16, 16]).map(|g| g.zone_weight("cliff", 400.0, z))
    };
    let at = |grow: f64, z: f64| weight(grow, z).unwrap();
    assert_eq!((at(0.0, 200.0), at(0.0, 300.0), at(0.0, 450.0), at(0.0, 600.0)), (255, 0, 255, 0), "without: the ledge out of it");
    assert_eq!((at(75.0, 200.0), at(75.0, 300.0), at(75.0, 450.0), at(75.0, 550.0)), (255, 255, 255, 255), "the ledge in it, the brink too");
    assert_eq!((at(75.0, 740.0), at(50.0, 0.0)), (0, 0), "not the plateau, nor the beach");
    assert!(weight(900.0, 0.0).is_err(), "over 32 cells");
}

#[test]
fn needles_of_rock_stand_on_a_map() {
    let with = |spires: Value| made(roof("linear", json!({ "step": 25, "size": [33, 33], "heights": vec![500.0; 33 * 33], "spires": spires })), [16, 16, 16]);
    let g = with(json!([{ "at": [400, 400], "height": 600, "width": 300, "seed": 4 }])).unwrap();
    let top = (0..33 * 33).map(|k| g.height_at(25.0 * (k % 33) as f64, 25.0 * (k / 33) as f64)).fold(0.0, f64::max);
    assert!((1080.0..=1100.0).contains(&top), "{top}");
    // (steep: half as high within a fifth of its width; the ground around untouched)
    let around = |r: f64| (0..16).map(|k| g.height_at(400.0 + r * (k as f64 * 0.3927).cos(), 400.0 + r * (k as f64 * 0.3927).sin())).collect::<Vec<_>>();
    assert!(around(20.0).iter().all(|&h| h > 950.0) && around(300.0).iter().all(|&h| h == 500.0));
    let half = around(100.0);
    assert!(half.iter().any(|&h| h < 800.0) && half.iter().any(|&h| h > half.iter().fold(f64::MAX, |a, &b| a.min(b)) + 60.0), "out of round: {half:?}");
    assert_eq!(with(json!([{ "at": [-9000, 400], "height": 600, "width": 300 }])).unwrap().height_at(400.0, 400.0), 500.0);
    assert!(with(json!([{ "at": [0, 0], "height": 600, "width": 300, "peaks": 9 }])).is_err());
}
