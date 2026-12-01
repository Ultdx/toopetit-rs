//! Water under the rock against the oracle's (`tools/oracle/dump_pockets.mjs`): a sea beside a plateau; under it a gallery with a
//! higher chamber (air trapped over the sea's level), partly under columns not loaded yet (blocked, searched again when they
//! arrive), flooded from the sea through a tunnel an edit opens; two small caves at the shore that fill whole (the full body, then one
//! joined to it); a second tunnel into the gallery; a lake as a basin on the plateau draining into a cave beside it. At each
//! checkpoint every pocket (cells, first cell, mouths in order, openings, water, level, blocked, flooded), the ids, the lake, the
//! water's tiles and stats.

use std::cell::Cell;

use serde_json::Value;
use tp_physics::basins::BASIN_LIMIT;
use tp_physics::shallow::{FILM, Ground, STILL, ShallowConfig, ShallowWater};

const SEA: f64 = 10.0;

fn ground(x: i32, z: i32) -> f64 {
    if x > 120 || !(-24..=36).contains(&z) {
        return 40.0;
    }
    if x < 24 {
        return 4.0 + 0.05 * x as f64;
    }
    if (60..=69).contains(&x) && (0..=9).contains(&z) {
        return 14.3;
    }
    22.0 + 0.02 * z as f64
}

/// The synthetic world's ground and its sea's columns (`seaAt`: under the level).
struct Synthetic;

impl Ground for Synthetic {
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        ground(x, z)
    }
    fn sea_at(&mut self, x: i32, z: i32) -> Option<bool> {
        Some(ground(x, z) < SEA)
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    a == b || (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn num(v: &Value) -> f64 {
    // (JSON has no infinities: the oracle's -Infinity written null)
    v.as_f64().unwrap_or(f64::NEG_INFINITY)
}

#[test]
fn caves_fill_under_the_rock_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/pockets.json")).unwrap();
    let cell = golden["cell"].as_f64().unwrap();
    let dt = golden["dt"].as_f64().unwrap();
    let opened: [Cell<bool>; 5] = Default::default();
    let arrived = Cell::new(false);
    let mut air = |x: i32, y: i32, z: i32| -> Option<bool> {
        if (46..=55).contains(&x) && (0..=12).contains(&z) && !arrived.get() {
            return None;
        }
        let yf = y as f64;
        let inside = |x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32| (x0..=x1).contains(&x) && (y0..=y1).contains(&y) && (z0..=z1).contains(&z);
        Some(
            yf >= ground(x, z)
                || inside(30, 52, 3, 9, 0, 12)
                || inside(36, 45, 3, 13, 0, 12)
                || (opened[0].get() && inside(24, 29, 5, 8, 4, 6))
                || inside(72, 78, 15, 18, 2, 6)
                || (opened[1].get() && inside(70, 71, 15, 18, 2, 6))
                || (opened[2].get() && inside(24, 27, 5, 8, 20, 22))
                || (opened[3].get() && inside(24, 27, 5, 8, 26, 28))
                || (opened[4].get() && inside(24, 29, 4, 7, 9, 11)),
        )
    };
    let mut g = Synthetic;
    let mut w = ShallowWater::new(ShallowConfig { cell, damping: 0.8, film: FILM, still: STILL, manning: 0.15, bingham: 0.0, cool: 0.0 });
    w.sea_level_cells = Some(SEA);
    w.pockets_on = true;
    let pool = w.add_basin(64, 4, 19.0, BASIN_LIMIT, &mut g).unwrap();

    // (the caves opened in the order of their ticks, as `opened`, `opened2`, ... of the dump)
    let mut edits: Vec<(u64, [i32; 6])> = golden["edits"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.parse().unwrap(), std::array::from_fn(|i| v[i].as_i64().unwrap() as i32)))
        .collect();
    edits.sort_by_key(|e| e.0);
    let arrive = golden["arrive"].as_u64().unwrap();
    let checkpoints = golden["checkpoints"].as_array().unwrap();
    let last = checkpoints.last().unwrap()["tick"].as_u64().unwrap();
    let mut next = 0;
    for tick in 1..=last {
        if let Some(k) = edits.iter().position(|e| e.0 == tick) {
            opened[k].set(true);
            let [x0, x1, y0, y1, z0, z1] = edits[k].1;
            // (`water-thread.ts:step`'s edit: the box's columns read again in the tiles there are, its tiles woken, the box probed)
            for tz in z0.div_euclid(16)..=z1.div_euclid(16) {
                for tx in x0.div_euclid(16)..=x1.div_euclid(16) {
                    if !w.tiles.contains_key(&(tx, tz)) {
                        continue;
                    }
                    for z in z0.max(tz * 16)..=z1.min(tz * 16 + 15) {
                        for x in x0.max(tx * 16)..=x1.min(tx * 16 + 15) {
                            w.forget(x, z, &mut g);
                        }
                    }
                }
            }
            let mut z = z0;
            while z <= z1 + 15 {
                let mut x = x0;
                while x <= x1 + 15 {
                    w.wake_col(x.min(x1), z.min(z1));
                    x += 16;
                }
                z += 16;
            }
            w.probe_pockets(&mut g, &mut air, x0, x1, y0 as f64, y1 as f64, z0, z1);
        }
        let wet = std::mem::take(&mut w.wetted);
        for c in wet.chunks_exact(2) {
            w.probe_pockets(&mut g, &mut air, c[0], c[0], -1e9, 1e9, c[1], c[1]);
        }
        if tick == arrive {
            arrived.set(true);
            w.pockets.retry();
        }
        w.step(dt, usize::MAX, &mut g);
        w.step_pockets(dt, &mut g, &mut air);

        let c = &checkpoints[next];
        if c["tick"].as_u64().unwrap() != tick {
            continue;
        }
        next += 1;
        let want = c["pockets"].as_array().unwrap();
        assert_eq!(w.pockets.list.len(), want.len(), "pockets at tick {tick}");
        for (p, o) in w.pockets.list.iter().zip(want) {
            let id = p.id;
            assert_eq!(id as u64, o["id"].as_u64().unwrap(), "pocket ids at tick {tick}");
            assert_eq!(p.cells.len() as u64, o["cells"].as_u64().unwrap(), "pocket {id}'s cells at tick {tick}");
            assert_eq!(p.cells.first().copied(), o["first"].as_u64(), "pocket {id}'s first cell");
            assert_eq!(p.frontier.len() as u64, o["frontier"].as_u64().unwrap(), "pocket {id}'s frontier at tick {tick}");
            assert_eq!(p.openings, o["openings"].as_u64().unwrap(), "pocket {id}'s openings at tick {tick}");
            assert_eq!(p.opening_y, o["openingY"].as_f64().unwrap_or(f64::INFINITY), "pocket {id}'s lowest opening");
            assert_eq!(p.by_sea, o["bySea"].as_bool().unwrap(), "pocket {id} by the sea");
            assert_eq!(p.flooded, o["flooded"].as_bool().unwrap(), "pocket {id} flooded at tick {tick}");
            assert_eq!(p.blocked.len() as u64, o["blocked"].as_u64().unwrap(), "pocket {id}'s blocked cells at tick {tick}");
            assert!(close(p.source, num(&o["source"]), 1e-9), "pocket {id}'s source at tick {tick}: {} against {}", p.source, o["source"]);
            let mouths: Vec<(i64, i64, f64, i64, i64, bool)> = o["mouths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| (m[0].as_i64().unwrap(), m[1].as_i64().unwrap(), m[2].as_f64().unwrap(), m[3].as_i64().unwrap(), m[4].as_i64().unwrap(), m[5].as_i64().unwrap() == 1))
                .collect();
            let got: Vec<(i64, i64, f64, i64, i64, bool)> = p.mouths.values().map(|m| (m.x as i64, m.z as i64, m.faces, m.low as i64, m.high as i64, m.sea)).collect();
            assert_eq!(got, mouths, "pocket {id}'s mouths at tick {tick}");
            let tiles: Vec<(i32, i32)> = o["columns"].as_array().unwrap().iter().map(|t| (t[0].as_i64().unwrap() as i32, t[1].as_i64().unwrap() as i32)).collect();
            assert_eq!(p.columns.keys().copied().collect::<Vec<_>>(), tiles, "pocket {id}'s tiles at tick {tick}");
            assert!(close(p.volume, num(&o["volume"]), 1e-9), "pocket {id}'s water at tick {tick}: {} against {}", p.volume, o["volume"]);
            assert!(close(p.level, num(&o["level"]), 1e-9), "pocket {id}'s level at tick {tick}: {} against {}", p.level, o["level"]);
        }
        assert_eq!(w.pockets.full.map(|f| f as u64), c["full"].as_u64(), "the full body at tick {tick}");
        assert_eq!(w.pockets.next as u64, c["next"].as_u64().unwrap(), "next id at tick {tick}");
        let ids = |v: &Value| v.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as usize).collect::<Vec<_>>();
        assert_eq!(w.pockets.free, ids(&c["free"]), "ids given again at tick {tick}");
        assert_eq!(w.pockets.gone, ids(&c["gone"]), "ids gone at tick {tick}");
        let ps = &c["pocketStats"];
        assert_eq!(w.pockets.stats.cells as u64, ps["cells"].as_u64().unwrap());
        assert_eq!(w.pockets.stats.searched, ps["searched"].as_i64().unwrap(), "cells searched at tick {tick}");
        assert!(close(w.pockets.stats.volume, ps["volume"].as_f64().unwrap(), 1e-9));
        let st = &c["stats"];
        assert_eq!(w.stats.substeps, st["substeps"].as_u64().unwrap(), "substeps at tick {tick}");
        assert_eq!(w.stats.tiles_updated, st["updated"].as_u64().unwrap(), "tiles updated at tick {tick}");
        assert_eq!(w.tiles.len() as u64, c["tiles"].as_u64().unwrap(), "tiles at tick {tick}");
        let mut active: Vec<(i32, i32)> = w.active.iter().copied().collect();
        active.sort_unstable();
        let want: Vec<(i32, i32)> = c["active"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32)).collect();
        assert_eq!(active, want, "awake tiles at tick {tick}");
        for (k, v) in [("amount", w.stats.amount_cells), ("sea", w.stats.sea_cells)] {
            let o = st[k].as_f64().unwrap();
            assert!(close(v, o, 1e-9), "{k} at tick {tick}: {v} against the oracle's {o}");
        }
        let b = &w.basins[pool];
        assert!(close(b.level, c["pool"]["level"].as_f64().unwrap(), 1e-9), "the lake's level at tick {tick}: {}", b.level);
        assert!(close(b.volume, c["pool"]["volume"].as_f64().unwrap(), 1e-9), "the lake's water at tick {tick}: {}", b.volume);
    }
    assert_eq!(next, checkpoints.len());
}
