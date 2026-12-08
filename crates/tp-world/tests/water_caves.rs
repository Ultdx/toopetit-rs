//! The water under the rock in a world against the oracle's (`tools/oracle/dump_sea_caves.mjs`, the first part of
//! `tests/water-bench.mjs`'s `grotte`): `test-sea`'s columns the oracle streams around [2, 0, 0] loaded, the water stepped alone 241
//! times: the caves open on the sea flooded as their columns arrive, one full body; a body in it floats at its cell's top
//! (`water_level_at` with its height).

use std::path::Path;

use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

#[test]
fn test_seas_caves_flood_as_the_oracles() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let golden: Value = serde_json::from_str(include_str!("data/sea-caves.json")).unwrap();
    let mut loaded = load_scene("test-sea", &FsAssetSource::new(scenes_dir)).unwrap();
    if let Some(t) = loaded.description.terrain.as_mut() {
        t.scatter = None;
    }
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // (the oracle's columns, in the order they were loaded; the port's own preloaded ones stay)
    for k in golden["columns"].as_array().unwrap() {
        let (cx, cz) = (k[0].as_i64().unwrap() as i32, k[1].as_i64().unwrap() as i32);
        w.terrain.ensure_column(cx, cz, 0);
    }
    w.queue_water_columns();
    let t = std::time::Instant::now();
    for _ in 0..241 {
        w.tick += 1;
        w.step_water(FIXED_DT);
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0 / 241.0;
    let p = &w.water.pockets;
    let want = golden["pockets"].as_array().unwrap();
    let got: Vec<(usize, bool, bool, usize, u64)> = p.list.iter().map(|q| (q.cells.len(), q.flooded, q.by_sea, q.mouths.len(), q.openings)).collect();
    let oracle: Vec<(usize, bool, bool, usize, u64)> = want
        .iter()
        .map(|q| (q["cells"].as_u64().unwrap() as usize, q["flooded"].as_bool().unwrap(), q["bySea"].as_bool().unwrap(), q["mouths"].as_array().unwrap().len(), q["openings"].as_u64().unwrap()))
        .collect();
    println!("{} columns loaded, {ms:.2} ms a water step; pockets (cells, flooded, by the sea, mouths, faces): {got:?}, the oracle's {oracle:?}", w.terrain.columns.len());
    assert_eq!(got, oracle, "the pockets, the oracle's");
    let full = p.full.and_then(|f| p.list.iter().find(|q| q.id == f)).expect("a cave open on the sea flooded: the full body");
    let of = want.iter().find(|q| Some(q["id"].as_u64().unwrap()) == golden["full"].as_u64()).unwrap();
    let first: Vec<i64> = of["first"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    assert!(full.has(first[0] as i32, first[1] as i32, first[2] as i32), "the full body holds the oracle's first cell {first:?}");
    let (cells, ocells) = (full.cells.len() as f64, of["cells"].as_f64().unwrap());
    assert_eq!(cells, ocells, "the full body's cells");
    // A body in it floats at its cell's top.
    for l in golden["levels"].as_array().unwrap() {
        let (x, y, z, level) = (l[0].as_f64().unwrap(), l[1].as_f64().unwrap(), l[2].as_f64().unwrap(), l[3].as_f64());
        let got = w.water_level_at(x, z, Some(y));
        assert_eq!(got, level, "the water's level in the cave at ({x:.2}, {y:.2}, {z:.2})");
    }
}
