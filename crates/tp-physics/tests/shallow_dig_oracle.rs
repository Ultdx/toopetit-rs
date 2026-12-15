//! The shallow water after a dig against the oracle's (`tools/oracle/dump_shallow_dig.mjs`): a sloping channel fed by a source runs
//! for 10 s, a pit is dug beside it across a tile seam, its columns read again (`forget`) and its tiles woken as the oracle's water
//! thread does for an edit; the depths, the awake tiles and the substeps at checkpoints before and after.

use std::cell::Cell;

use glam::DVec3;
use serde_json::Value;
use tp_physics::shallow::{FILM, STILL, ShallowConfig, ShallowWater};

#[test]
fn a_pit_dug_beside_a_channel_fills_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/shallow-dig.json")).unwrap();
    let cell = golden["cell"].as_f64().unwrap();
    let dt = golden["dt"].as_f64().unwrap();
    let pit = &golden["pit"];
    let (px0, px1, pz0, pz1) = (
        pit["x0"].as_i64().unwrap() as i32,
        pit["x1"].as_i64().unwrap() as i32,
        pit["z0"].as_i64().unwrap() as i32,
        pit["z1"].as_i64().unwrap() as i32,
    );
    let dug = Cell::new(false);
    let mut ground = |x: i32, z: i32| -> f64 {
        if !(0..=70).contains(&x) {
            return 20.0;
        }
        if dug.get() && (px0..=px1).contains(&x) && (pz0..=pz1).contains(&z) {
            return 3.0;
        }
        if x >= 64 && (-4..=11).contains(&z) {
            return 2.0;
        }
        if (2..=5).contains(&z) {
            return 8.0 - 0.04 * x as f64;
        }
        14.0
    };
    let mut w = ShallowWater::new(ShallowConfig {
        cell,
        damping: 0.8,
        film: FILM,
        still: STILL,
        manning: 0.15,
        bingham: 0.0,
        cool: 0.0,
    });
    for z in 2..=5 {
        for x in 0..=1 {
            let level = ground(x, z) + 3.0;
            w.source_level(x, z, level, &mut ground);
        }
    }

    let checkpoints = golden["checkpoints"].as_array().unwrap();
    let before = golden["before"].as_u64().unwrap();
    let mut tick = 0u64;
    let mut worst = 0.0f64;
    let mut check = |w: &ShallowWater, tick: u64, c: &Value| {
        assert_eq!(c["tick"].as_u64().unwrap(), tick);
        assert_eq!(w.stats.substeps, c["substeps"].as_u64().unwrap(), "substeps at tick {tick}");
        assert_eq!(w.stats.tiles_updated, c["updated"].as_u64().unwrap(), "tiles updated at tick {tick}");
        assert_eq!(w.tiles.len() as u64, c["tiles"].as_u64().unwrap(), "tiles at tick {tick}");
        let mut active: Vec<(i32, i32)> = w.active.iter().copied().collect();
        active.sort_unstable();
        let want: Vec<(i32, i32)> = c["active"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32))
            .collect();
        assert_eq!(active, want, "awake tiles at tick {tick}");
        let mut wet = 0usize;
        for d in c["depths"].as_array().unwrap() {
            let (x, z, depth) = (d[0].as_i64().unwrap() as i32, d[1].as_i64().unwrap() as i32, d[2].as_f64().unwrap());
            let t = &w.tiles[&(x.div_euclid(16), z.div_euclid(16))];
            let got = t.depth[(x.rem_euclid(16) + 16 * z.rem_euclid(16)) as usize];
            let err = (got - depth).abs();
            // (to the bit: a last one that differs is 1.5e-8 of a cell at the last tick, another number on each system)
            assert!(err == 0.0, "depth at ({x}, {z}), tick {tick}: {got} against the oracle's {depth}");
            worst = worst.max(err);
            wet += 1;
        }
        let port_wet: usize = w.tiles.values().map(|t| t.depth.iter().filter(|&&d| d != 0.0).count()).sum();
        assert_eq!(port_wet, wet, "wet columns at tick {tick}");
        let amount = c["amount"].as_f64().unwrap();
        assert!((w.stats.amount_cells - amount).abs() <= 1e-9 * amount.max(1.0), "amount at tick {tick}");
    };
    for _ in 0..before {
        w.step(dt, usize::MAX, &mut ground);
        tick += 1;
    }
    check(&w, tick, &checkpoints[0]);
    // (the dig: its box's columns read again, its tiles woken, made at the next step)
    dug.set(true);
    let lo = DVec3::new((px0 as f64 + 0.5) * cell, 0.0, (pz0 as f64 + 0.5) * cell);
    let hi = DVec3::new((px1 as f64 + 0.5) * cell, 0.0, (pz1 as f64 + 0.5) * cell);
    w.edit(lo, hi, &mut ground);
    let after: Vec<u64> = golden["after"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    let mut next = 1;
    for k in 1..=*after.last().unwrap() {
        w.step(dt, usize::MAX, &mut ground);
        tick += 1;
        if after.contains(&k) {
            check(&w, tick, &checkpoints[next]);
            next += 1;
        }
    }
    assert_eq!(next, checkpoints.len());
    println!("worst depth difference: {worst:e} cells");
    // (the pit holds water: the dug columns are under the channel's level)
    let t = &w.tiles[&(1, 0)];
    let pit_depth = t.depth[(14 + 16 * 8) as usize];
    assert!(pit_depth > 1.0, "the pit filled: {pit_depth} cells");
}
