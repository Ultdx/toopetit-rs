//! Lakes as basins against the oracle's (`tools/oracle/dump_basins.mjs`): a valley sloping down to a sea, three lakes in its hollows
//! (the first fed from afar), a fourth hollow an outlet makes a basin, a source whose water runs into the second lake through tiles,
//! rain once, a dig in the second lake's bed. At each checkpoint: the basins (region, heights counted in their order, pass, spill,
//! where they overflow, level and volume), the water's tiles, the awake ones, every wet column, the stats.

use std::cell::Cell;

use serde_json::Value;
use tp_physics::basins::{BASIN_LIMIT, Outlet};
use tp_physics::shallow::{FILM, STILL, ShallowConfig, ShallowWater};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn basins_overflow_into_each_other_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/basins.json")).unwrap();
    let cell = golden["cell"].as_f64().unwrap();
    let dt = golden["dt"].as_f64().unwrap();
    let dig = &golden["dig"];
    let (dx0, dx1, dz0, dz1, ddepth) = (
        dig["x0"].as_i64().unwrap() as i32,
        dig["x1"].as_i64().unwrap() as i32,
        dig["z0"].as_i64().unwrap() as i32,
        dig["z1"].as_i64().unwrap() as i32,
        dig["depth"].as_f64().unwrap(),
    );
    let dug = Cell::new(false);
    let mut ground = |x: i32, z: i32| -> f64 {
        let dz = (z - 8).abs() as f64;
        if x < -4 || dz > 24.0 {
            return 80.0;
        }
        let xf = x as f64;
        let zf = z as f64;
        let mut g = 50.0 - 0.37 * xf + 0.11 * dz * dz;
        if dz > 16.0 {
            g += 30.0;
        }
        let mut hollow = |cx: f64, cz: f64, r: f64, d: f64| {
            let q = ((xf - cx) * (xf - cx) + (zf - cz) * (zf - cz)).sqrt();
            if q < r {
                g -= d * (1.0 - q / r);
            }
        };
        hollow(16.0, 8.0, 10.0, 9.0);
        hollow(48.0, 9.0, 12.0, 8.0);
        hollow(84.0, 7.0, 9.0, 7.0);
        hollow(112.0, 8.0, 4.0, 3.0);
        if dug.get() && (dx0..=dx1).contains(&x) && (dz0..=dz1).contains(&z) {
            g -= ddepth;
        }
        g
    };
    let mut w = ShallowWater::new(ShallowConfig { cell, damping: 0.8, film: FILM, still: STILL, manning: 0.15, bingham: 0.0, cool: 0.0 });
    w.sea_level_cells = Some(golden["sea"].as_f64().unwrap());
    for l in golden["lakes"].as_array().unwrap() {
        let (x, z, level, inflow) = (l[0].as_i64().unwrap() as i32, l[1].as_i64().unwrap() as i32, l[2].as_f64().unwrap(), l[3].as_f64().unwrap());
        let b = w.add_basin(x, z, level, BASIN_LIMIT, &mut ground).expect("a lake under its level");
        if inflow != 0.0 {
            w.basins[b].inflow = inflow / cell.powf(3.0);
        }
    }
    let s = &golden["source"];
    let (sx, sz) = (s[0].as_i64().unwrap() as i32, s[1].as_i64().unwrap() as i32);
    let level = ground(sx, sz) + s[2].as_f64().unwrap();
    w.source_level(sx, sz, level, &mut ground);

    let checkpoints = golden["checkpoints"].as_array().unwrap();
    let last = checkpoints.last().unwrap()["tick"].as_u64().unwrap();
    let mut next = 0;
    let (mut worst_level, mut worst_depth) = (0.0f64, 0.0f64);
    for tick in 1..=last {
        if tick == 300 {
            w.rain_on(0.05);
        }
        if tick == 400 {
            dug.set(true);
            let lo = glam::DVec3::new(dx0 as f64 * cell + 1e-9, 0.0, dz0 as f64 * cell + 1e-9);
            let hi = glam::DVec3::new(dx1 as f64 * cell + 1e-9, 0.0, dz1 as f64 * cell + 1e-9);
            w.edit(lo, hi, &mut ground);
        }
        w.step(dt, usize::MAX, &mut ground);
        let c = &checkpoints[next];
        if c["tick"].as_u64().unwrap() != tick {
            continue;
        }
        next += 1;
        // The basins: their discrete state exactly, their levels and volumes to the last bits (the tiles' order sums them).
        let want = c["basins"].as_array().unwrap();
        assert_eq!(w.basins.len(), want.len(), "basins at tick {tick}");
        for (b, o) in w.basins.iter().zip(want) {
            let id = b.id;
            assert_eq!(id as u64, o["id"].as_u64().unwrap());
            assert_eq!(b.columns() as u64, o["columns"].as_u64().unwrap(), "basin {id}'s columns at tick {tick}");
            let tiles: Vec<(i32, i32)> = o["tiles"].as_array().unwrap().iter().map(|t| (t[0].as_i64().unwrap() as i32, t[1].as_i64().unwrap() as i32)).collect();
            assert_eq!(b.region.keys().copied().collect::<Vec<_>>(), tiles, "basin {id}'s tiles in order at tick {tick}");
            assert_eq!(b.hollow, o["hollow"].as_bool().unwrap(), "basin {id} a hollow");
            assert_eq!(b.linked, o["linked"].as_bool().unwrap(), "basin {id} linked");
            assert_eq!([b.pass[0] as i64, b.pass[1] as i64], [o["pass"][0].as_i64().unwrap(), o["pass"][1].as_i64().unwrap()], "basin {id}'s pass");
            assert_eq!([b.seed[0] as i64, b.seed[1] as i64], [o["seed"][0].as_i64().unwrap(), o["seed"][1].as_i64().unwrap()], "basin {id}'s seed");
            match o["spill"].as_f64() {
                Some(s) => assert_eq!(b.spill, s, "basin {id}'s spill"),
                None => assert!(b.spill.is_infinite(), "basin {id} without a pass"),
            }
            let out = match b.out {
                None => Value::Null,
                Some(Outlet::Basin(o)) => Value::from(o as u64),
                Some(Outlet::Sea) => Value::from("sea"),
                Some(Outlet::Away) => Value::from("away"),
            };
            assert_eq!(out, o["out"], "where basin {id} overflows");
            let counts: Vec<(f64, f64)> = o["counts"].as_array().unwrap().iter().map(|e| (e[0].as_f64().unwrap(), e[1].as_f64().unwrap())).collect();
            assert_eq!(b.counts(), &counts[..], "basin {id}'s heights at tick {tick}");
            let (level, volume) = (o["level"].as_f64().unwrap(), o["volume"].as_f64().unwrap());
            assert!(close(b.level, level, 1e-9), "basin {id}'s level at tick {tick}: {} against the oracle's {level}", b.level);
            assert!(close(b.volume, volume, 1e-9), "basin {id}'s volume at tick {tick}: {} against the oracle's {volume}", b.volume);
            worst_level = worst_level.max((b.level - level).abs());
        }
        // The water's tiles.
        let st = &c["stats"];
        assert_eq!(w.stats.substeps, st["substeps"].as_u64().unwrap(), "substeps at tick {tick}");
        assert_eq!(w.stats.tiles_updated, st["updated"].as_u64().unwrap(), "tiles updated at tick {tick}");
        assert_eq!(w.tiles.len() as u64, c["tiles"].as_u64().unwrap(), "tiles at tick {tick}");
        let mut active: Vec<(i32, i32)> = w.active.iter().copied().collect();
        active.sort_unstable();
        let want: Vec<(i32, i32)> = c["active"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32)).collect();
        assert_eq!(active, want, "awake tiles at tick {tick}");
        let mut wet = 0usize;
        for d in c["depths"].as_array().unwrap() {
            let (x, z, depth, basin) = (d[0].as_i64().unwrap() as i32, d[1].as_i64().unwrap() as i32, d[2].as_f64().unwrap(), d[3].as_u64().unwrap());
            let t = &w.tiles[&(x.div_euclid(16), z.div_euclid(16))];
            let i = (x.rem_euclid(16) + 16 * z.rem_euclid(16)) as usize;
            assert_eq!(t.basin[i] as u64, basin, "column ({x}, {z})'s basin at tick {tick}");
            let got = t.depth[i];
            assert!(close(got, depth, 1e-9), "depth at ({x}, {z}), tick {tick}: {got} against the oracle's {depth}");
            worst_depth = worst_depth.max((got - depth).abs());
            wet += 1;
        }
        let here = w.tiles.values().map(|t| t.depth.iter().filter(|&&d| d != 0.0).count()).sum::<usize>();
        assert_eq!(here, wet, "wet columns at tick {tick}");
        for (k, v) in [("amount", w.stats.amount_cells), ("poured", w.stats.poured_cells), ("sea", w.stats.sea_cells), ("away", w.stats.away_cells)] {
            let o = st[k].as_f64().unwrap();
            assert!(close(v, o, 1e-9), "{k} at tick {tick}: {v} against the oracle's {o}");
        }
    }
    assert_eq!(next, checkpoints.len());
    println!("{} checkpoints, levels within {worst_level:e} cells, depths within {worst_depth:e} cells", checkpoints.len());
}
