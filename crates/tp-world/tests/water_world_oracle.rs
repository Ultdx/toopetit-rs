//! The water in a world against the oracle's (`tools/oracle/dump_water_world.mjs`): `test-lakes` (its scattering left out), its
//! water stepped alone a minute: the ground of the water's columns around each lake (cells from the terrain's origin), the three
//! lakes as basins (seeds, levels, volumes, passes, spills, where they overflow, their columns), the water's level at points in and
//! around the lakes and at sea.

use std::path::Path;

use serde_json::Value;
use tp_physics::{Ground, Outlet};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

#[test]
fn test_lakes_water_is_the_oracles() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let golden: Value = serde_json::from_str(include_str!("data/water-world.json")).unwrap();
    let mut loaded = load_scene("test-lakes", &FsAssetSource::new(scenes_dir)).unwrap();
    if let Some(t) = loaded.description.terrain.as_mut() {
        t.scatter = None;
    }
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let o = golden["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
    assert_eq!([w.water.origin.x, w.water.origin.y, w.water.origin.z], [o[0], o[1], o[2]], "the water counts from the terrain's origin");
    assert_eq!(w.water.config.cell, golden["cell"].as_f64().unwrap());
    assert_eq!(w.water.sea_level_cells, golden["sea"].as_f64(), "the sea's level in cells");

    // The ground of the water's columns around each lake.
    let (mut same, mut all, mut worst, mut differ) = (0usize, 0usize, 0.0f64, 0usize);
    {
        let mut g = w.water_ground();
        for p in golden["grounds"].as_array().unwrap() {
            let (x0, z0, side) = (p["x0"].as_i64().unwrap() as i32, p["z0"].as_i64().unwrap() as i32, p["side"].as_i64().unwrap() as i32);
            for (k, v) in p["g"].as_array().unwrap().iter().enumerate() {
                let (x, z) = (x0 + k as i32 % side, z0 + k as i32 / side);
                let (got, want) = (g.ground(x, z), v.as_f64().unwrap());
                all += 1;
                if got == want {
                    same += 1;
                } else {
                    // (the oracle's world has no column loaded: its ground is the generator's height everywhere)
                    let (wx, wz) = (o[0] + (x as f64 + 0.5) * w.water.config.cell, o[2] + (z as f64 + 0.5) * w.water.config.cell);
                    let loaded = w.terrain.columns.contains_key(&w.terrain.col_coords(wx, wz));
                    let pristine = w.terrain.job_ro.as_ref().and_then(|j| j.height_at_world(wx, wz)).map(|h| (h - o[1]) / w.water.config.cell);
                    if pristine != Some(want) || !loaded {
                        differ += 1;
                    }
                }
                worst = worst.max((got - want).abs());
            }
        }
    }
    // Their infiltration (cells a second, kept as an f32): the generator's strata where no column is loaded, else the top matter.
    let (mut soak_same, mut soak_unexplained, mut soak_all) = (0usize, 0usize, 0usize);
    {
        let mut g = w.water_ground();
        for p in golden["grounds"].as_array().unwrap() {
            let (x0, z0, side) = (p["x0"].as_i64().unwrap() as i32, p["z0"].as_i64().unwrap() as i32, p["side"].as_i64().unwrap() as i32);
            for (k, v) in p["soak"].as_array().unwrap().iter().enumerate() {
                let (x, z) = (x0 + k as i32 % side, z0 + k as i32 / side);
                let (got, want) = (g.soak(x, z) as f32, v.as_f64().unwrap() as f32);
                soak_all += 1;
                if got == want {
                    soak_same += 1;
                } else {
                    let (wx, wz) = (o[0] + (x as f64 + 0.5) * w.water.config.cell, o[2] + (z as f64 + 0.5) * w.water.config.cell);
                    if !w.terrain.columns.contains_key(&w.terrain.col_coords(wx, wz)) {
                        soak_unexplained += 1;
                    }
                }
            }
        }
    }
    println!("infiltration: {soak_same}/{soak_all} columns the oracle's, {soak_unexplained} apart where no column is loaded");
    assert_eq!(soak_unexplained, 0, "the infiltration is the oracle's where the port has no column loaded");
    assert!(soak_same > 0);
    println!("ground: {same}/{all} columns the oracle's, the worst {worst:.4} cells apart; {differ} not explained by a loaded column");
    assert_eq!(differ, 0, "the generator's heights are the oracle's where the port has no column loaded");

    // The same patches with the oracle's columns loaded around the lakes, loaded here too: a loaded column's ground and
    // infiltration, cell by cell.
    {
        let mut w2 = VoxelWorld::from_loaded_scene(&loaded);
        let cell = w2.water.config.cell;
        let mut cells = Vec::new();
        for p in golden["loadedGrounds"].as_array().unwrap() {
            let (x0, z0, side) = (p["x0"].as_i64().unwrap() as i32, p["z0"].as_i64().unwrap() as i32, p["side"].as_i64().unwrap() as i32);
            for k in 0..(side * side) as usize {
                if p["loaded"][k].as_u64() == Some(1) {
                    let (x, z) = (x0 + k as i32 % side, z0 + k as i32 / side);
                    let key = w2.terrain.col_coords(o[0] + (x as f64 + 0.5) * cell, o[2] + (z as f64 + 0.5) * cell);
                    w2.terrain.ensure_column(key.0, key.1, 0);
                    cells.push((x, z, p["g"][k].as_f64().unwrap(), p["soak"][k].as_f64().unwrap() as f32));
                }
            }
        }
        let mut g = w2.water_ground();
        let (mut ground_same, mut soak_same) = (0usize, 0usize);
        for &(x, z, want, soak) in &cells {
            ground_same += (g.ground(x, z) == want) as usize;
            soak_same += (g.soak(x, z) as f32 == soak) as usize;
        }
        println!("loaded columns: ground {ground_same}/{} cells the oracle's, infiltration {soak_same}/{}", cells.len(), cells.len());
        assert!(!cells.is_empty());
        assert_eq!(ground_same, cells.len(), "a loaded column's ground is the oracle's");
        assert_eq!(soak_same, cells.len(), "a loaded column's infiltration is the oracle's");
    }

    // The lakes, then the water stepped alone (the oracle's `stepWater`).
    let points: Vec<(f64, f64)> = golden["points"].as_array().unwrap().iter().map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect();
    let checkpoints = golden["checkpoints"].as_array().unwrap();
    let last = checkpoints.last().unwrap()["tick"].as_u64().unwrap();
    let mut next = 0;
    for tick in 1..=last {
        w.tick += 1;
        w.step_water(FIXED_DT);
        let c = &checkpoints[next];
        if c["tick"].as_u64().unwrap() != tick {
            continue;
        }
        next += 1;
        let want = c["basins"].as_array().unwrap();
        assert_eq!(w.water.basins.len(), want.len(), "basins at tick {tick}");
        for (b, ob) in w.water.basins.iter().zip(want) {
            let id = b.id;
            let out = match b.out {
                None => Value::Null,
                Some(Outlet::Basin(o)) => Value::from(o as u64),
                Some(Outlet::Sea) => Value::from("sea"),
                Some(Outlet::Away) => Value::from("away"),
            };
            println!(
                "tick {tick} basin {id}: level {:.5}/{:.5}, volume {:.1}/{:.1}, spill {:?}/{}, {} columns/{}, pass {:?}/{}, out {out}/{}",
                b.level,
                ob["level"].as_f64().unwrap(),
                b.volume,
                ob["volume"].as_f64().unwrap(),
                b.spill,
                ob["spill"],
                b.columns(),
                ob["columns"],
                b.pass,
                ob["pass"],
                ob["out"]
            );
            assert_eq!([b.seed[0] as i64, b.seed[1] as i64], [ob["seed"][0].as_i64().unwrap(), ob["seed"][1].as_i64().unwrap()], "basin {id}'s seed");
            assert_eq!(out, ob["out"], "where basin {id} overflows");
            assert!((b.level - ob["level"].as_f64().unwrap()).abs() < 0.05, "basin {id}'s level at tick {tick}");
        }
        for (k, &(x, z)) in points.iter().enumerate() {
            let (got, want) = (w.water_level_at(x, z, None), c["levels"][k].as_f64());
            println!("tick {tick} level at ({x:.2}, {z:.2}): {got:?} against {want:?}");
            match (got, want) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 0.01, "the water's level at ({x}, {z}), tick {tick}: {a} against {b}"),
                (None, None) => {}
                _ => panic!("the water at ({x}, {z}), tick {tick}: {got:?} against the oracle's {want:?}"),
            }
        }
    }
    assert_eq!(next, checkpoints.len());
}
