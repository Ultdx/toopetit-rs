//! Oracle parity tests for the water's leftovers (`tools/oracle/dump_water_rest.mjs`, `data/water-rest.json`):
//! - lava meeting water (`lavaWet`) and lava cooling until still (`lavaCool`): `set_lava`/`setting`/`set_rock`,
//!   exact column bricks, steamed water, lava & water volumes, and steam puffs;
//! - lava setting over an unloaded column, deferred in `frozen_lava_boxes` until the column arrives (`lavaUnloaded`);
//! - deferred scene water setup at the first `step_water` rather than at load (`deferredSetup`);
//! - `waterGround` traces vs `waterEdits` boxes (`editsVsGround`);
//! - an unloaded & reloaded column re-probed for caves (`reloadProbe`).

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::format::SceneWater;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::{BrickKey, SparseVolume};
use tp_world::{FIXED_DT, VoxelWorld};

fn fnv_brick(cells: &[u8; 4096]) -> String {
    let first = cells[0];
    if cells.iter().all(|&c| c == first) {
        return format!("u{first}");
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for &c in cells {
        h = (h ^ c as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn check_columns(w: &VoxelWorld, want: &serde_json::Map<String, Value>, label: &str) {
    for (key_str, exp) in want {
        let mut parts = key_str.split(':');
        let cx: i32 = parts.next().unwrap().parse().unwrap();
        let cz: i32 = parts.next().unwrap().parse().unwrap();
        let col = w
            .terrain
            .columns
            .get(&(cx, cz))
            .unwrap_or_else(|| panic!("{label}: missing column {key_str}"));
        let want_y_base = exp["yBase"].as_i64().unwrap() as i32;
        let want_height = exp["height"].as_i64().unwrap() as i32;
        assert_eq!(col.y_min_cm, want_y_base, "{label}: column {key_str} yBase");
        assert_eq!(col.volume.dims.y, want_height, "{label}: column {key_str} height");
        let want_bricks = exp["bricks"].as_object().unwrap();
        let v: &SparseVolume = &col.volume;
        let nx = (v.dims.x + 15) / 16;
        let ny = (v.dims.y + 15) / 16;
        let nz = (v.dims.z + 15) / 16;
        let mut got_count = 0usize;
        for by in 0..ny {
            for bz in 0..nz {
                for bx in 0..nx {
                    let bk = BrickKey::new(bx as u32, by as u32, bz as u32);
                    let h = fnv_brick(&v.brick_data(bk));
                    if h == "u0" {
                        continue;
                    }
                    got_count += 1;
                    let k = format!("{bx},{by},{bz}");
                    let exp_h = want_bricks
                        .get(&k)
                        .and_then(|v| v.as_str())
                        .unwrap_or_else(|| panic!("{label}: col {key_str} unexpected non-empty brick {k} ({h})"));
                    assert_eq!(h, exp_h, "{label}: col {key_str} brick {k} hash mismatch");
                }
            }
        }
        assert_eq!(got_count, want_bricks.len(), "{label}: col {key_str} non-empty brick count");
    }
}

fn make_dunes_world(scenes_dir: &Path, water_spec: SceneWater, init_columns: Option<&[Value]>) -> VoxelWorld {
    let mut loaded = load_scene("dunes", &FsAssetSource::new(scenes_dir)).unwrap();
    if let Some(t) = loaded.description.terrain.as_mut() {
        t.scatter = None;
    }
    loaded.description.objects.truncate(1);
    loaded.description.fluids = None;
    loaded.description.actors = None;
    loaded.description.views = None;
    loaded.description.water = Some(water_spec);
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // Replace preloaded columns with the exact oracle column set so ground matches cell-for-cell.
    w.terrain.columns.clear();
    w.terrain.arrived.clear();
    w.terrain.left.clear();
    w.terrain.static_dirty = true;
    if let Some(cols) = init_columns {
        for c in cols {
            let cx = c[0].as_i64().unwrap() as i32;
            let cz = c[1].as_i64().unwrap() as i32;
            w.terrain.ensure_column(cx, cz, 0);
        }
        w.terrain.arrived.clear();
    }
    w
}

#[test]
fn lava_setting_wet_cool_and_unloaded_matches_oracle() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let golden: Value = serde_json::from_str(include_str!("data/water-rest.json")).unwrap();

    // ---- Case 1: lavaWet ----
    {
        let g = &golden["lavaWet"];
        let spec: SceneWater = serde_json::from_value(serde_json::json!({
            "cell": 0.16,
            "infiltration": 0,
            "sources": [{ "point": [0.64, 0.64], "depth": 0.25, "seconds": 0.5 }],
            "lava": {
                "cell": 0.16,
                "cool": 120,
                "yield": 0.03,
                "damping": 6,
                "sources": [{ "point": [0.0, 0.0], "depth": 0.35, "seconds": 0.5 }]
            }
        }))
        .unwrap();
        let mut w = make_dunes_world(scenes_dir, spec, Some(g["initColumns"].as_array().unwrap()));
        let checkpoints = g["checkpoints"].as_array().unwrap();
        let mut next = 0usize;
        let mut all_steam: Vec<(u64, f64, f64, f64)> = Vec::new();
        for tick in 1..=180u64 {
            w.tick += 1;
            w.step_water(FIXED_DT);
            let steam = w.fire.take_steam();
            for s in steam.chunks_exact(3) {
                all_steam.push((tick, s[0], s[1], s[2]));
            }
            if next < checkpoints.len() && checkpoints[next]["tick"].as_u64().unwrap() == tick {
                let c = &checkpoints[next];
                next += 1;
                let tol = 1e-11;
                assert!(
                    (w.water.stats.amount_cells - c["waterAmount"].as_f64().unwrap()).abs() <= tol,
                    "lavaWet tick {tick} waterAmount: got {} vs {}",
                    w.water.stats.amount_cells,
                    c["waterAmount"]
                );
                assert!(
                    (w.water.stats.steamed_cells - c["steamed"].as_f64().unwrap()).abs() <= tol,
                    "lavaWet tick {tick} steamed: got {} vs {}",
                    w.water.stats.steamed_cells,
                    c["steamed"]
                );
                assert!(
                    (w.lava.stats.amount_cells - c["lavaAmount"].as_f64().unwrap()).abs() <= tol,
                    "lavaWet tick {tick} lavaAmount: got {} vs {}",
                    w.lava.stats.amount_cells,
                    c["lavaAmount"]
                );
                assert_eq!(w.lava.tiles.len(), c["lavaTiles"].as_u64().unwrap() as usize, "lavaWet tick {tick} lavaTiles");
                assert_eq!(w.water.tiles.len(), c["waterTiles"].as_u64().unwrap() as usize, "lavaWet tick {tick} waterTiles");
                assert_eq!(
                    w.frozen_lava_boxes().len() / 5,
                    c["frozenWaiting"].as_u64().unwrap() as usize,
                    "lavaWet tick {tick} frozenWaiting"
                );
            }
        }
        assert_eq!(next, checkpoints.len());
        assert_eq!(all_steam.len(), g["steamCount"].as_u64().unwrap() as usize, "lavaWet steamCount");
        for (i, want) in g["steamSample"].as_array().unwrap().iter().enumerate() {
            let (t, x, y, z) = all_steam[i];
            assert_eq!(t, want[0].as_u64().unwrap(), "lavaWet steam[{i}] tick");
            assert!((x - want[1].as_f64().unwrap()).abs() <= 1e-12, "lavaWet steam[{i}] x");
            assert!((y - want[2].as_f64().unwrap()).abs() <= 1e-11, "lavaWet steam[{i}] y");
            assert!((z - want[3].as_f64().unwrap()).abs() <= 1e-12, "lavaWet steam[{i}] z");
        }
        check_columns(&w, g["columns"].as_object().unwrap(), "lavaWet");
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None, "lavaWet static_view_problem");
    }

    // ---- Case 2: lavaCool ----
    {
        let g = &golden["lavaCool"];
        let spec: SceneWater = serde_json::from_value(serde_json::json!({
            "cell": 0.16,
            "infiltration": 0,
            "lava": {
                "cell": 0.16,
                "cool": 0.5,
                "yield": 0.03,
                "damping": 6,
                "sources": [{ "point": [0.32, 0.32], "depth": 0.25, "seconds": 0.15 }]
            }
        }))
        .unwrap();
        let mut w = make_dunes_world(scenes_dir, spec, Some(g["initColumns"].as_array().unwrap()));
        let checkpoints = g["checkpoints"].as_array().unwrap();
        let mut next = 0usize;
        let mut all_steam: Vec<(u64, f64, f64, f64)> = Vec::new();
        for tick in 1..=300u64 {
            w.tick += 1;
            w.step_water(FIXED_DT);
            let steam = w.fire.take_steam();
            for s in steam.chunks_exact(3) {
                all_steam.push((tick, s[0], s[1], s[2]));
            }
            if next < checkpoints.len() && checkpoints[next]["tick"].as_u64().unwrap() == tick {
                let c = &checkpoints[next];
                next += 1;
                let tol = 1e-11;
                assert!(
                    (w.lava.stats.amount_cells - c["lavaAmount"].as_f64().unwrap()).abs() <= tol,
                    "lavaCool tick {tick} lavaAmount: got {} vs {}",
                    w.lava.stats.amount_cells,
                    c["lavaAmount"]
                );
                assert_eq!(w.lava.active.len(), c["lavaActive"].as_u64().unwrap() as usize, "lavaCool tick {tick} lavaActive");
                assert_eq!(w.lava.tiles.len(), c["lavaTiles"].as_u64().unwrap() as usize, "lavaCool tick {tick} lavaTiles");
                assert_eq!(
                    w.frozen_lava_boxes().len() / 5,
                    c["frozenWaiting"].as_u64().unwrap() as usize,
                    "lavaCool tick {tick} frozenWaiting"
                );
            }
        }
        assert_eq!(next, checkpoints.len());
        assert_eq!(all_steam.len(), g["steamCount"].as_u64().unwrap() as usize, "lavaCool steamCount");
        for (i, want) in g["steamSample"].as_array().unwrap().iter().enumerate() {
            let (t, x, y, z) = all_steam[i];
            assert_eq!(t, want[0].as_u64().unwrap(), "lavaCool steam[{i}] tick");
            assert!((x - want[1].as_f64().unwrap()).abs() <= 1e-12, "lavaCool steam[{i}] x");
            assert!((y - want[2].as_f64().unwrap()).abs() <= 1e-11, "lavaCool steam[{i}] y");
            assert!((z - want[3].as_f64().unwrap()).abs() <= 1e-12, "lavaCool steam[{i}] z");
        }
        check_columns(&w, g["columns"].as_object().unwrap(), "lavaCool");
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None, "lavaCool static_view_problem");
    }

    // ---- Case 3: lavaUnloaded ----
    {
        let g = &golden["lavaUnloaded"];
        let spec: SceneWater = serde_json::from_value(serde_json::json!({
            "cell": 0.16,
            "infiltration": 0,
            "sources": [{ "point": [0.32, 0.32], "depth": 0.25, "seconds": 0.2 }],
            "lava": {
                "cell": 0.16,
                "cool": 120,
                "yield": 0.03,
                "damping": 6,
                "sources": [{ "point": [0.16, 0.16], "depth": 0.3, "seconds": 0.2 }]
            }
        }))
        .unwrap();
        let mut w = make_dunes_world(scenes_dir, spec, Some(g["initColumns"].as_array().unwrap()));
        for _ in 1..=40 {
            w.tick += 1;
            w.step_water(FIXED_DT);
        }
        let waiting_before = w.frozen_lava_boxes().to_vec();
        assert_eq!(
            waiting_before.len() / 5,
            g["waitingBeforeCount"].as_u64().unwrap() as usize,
            "lavaUnloaded waitingBeforeCount"
        );
        for (i, want) in g["waitingBeforeSample"].as_array().unwrap().iter().enumerate() {
            assert!(
                (waiting_before[i] - want.as_f64().unwrap()).abs() <= 1e-11,
                "lavaUnloaded waitingBefore[{i}]: got {} vs {}",
                waiting_before[i],
                want
            );
        }
        assert_eq!(w.fire.steam.len() / 3, g["steamBefore"].as_u64().unwrap() as usize, "lavaUnloaded steamBefore");
        let uk = g["unloadedKey"].as_array().unwrap();
        w.terrain.ensure_column(uk[0].as_i64().unwrap() as i32, uk[1].as_i64().unwrap() as i32, w.tick);
        w.tick += 1;
        w.step_water(FIXED_DT);
        assert_eq!(
            w.frozen_lava_boxes().len() / 5,
            g["waitingAfterCount"].as_u64().unwrap() as usize,
            "lavaUnloaded waitingAfterCount"
        );
        assert_eq!(w.fire.steam.len() / 3, g["steamAfter"].as_u64().unwrap() as usize, "lavaUnloaded steamAfter");
        check_columns(&w, g["column22"].as_object().unwrap(), "lavaUnloaded");
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None, "lavaUnloaded static_view_problem");
    }
}

#[test]
fn deferred_setup_edits_vs_ground_and_reload_probe_match_oracle() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let golden: Value = serde_json::from_str(include_str!("data/water-rest.json")).unwrap();

    // ---- Case 5: deferredSetup ----
    {
        let g = &golden["deferredSetup"];
        let mut loaded = load_scene("test-lakes", &FsAssetSource::new(scenes_dir)).unwrap();
        if let Some(t) = loaded.description.terrain.as_mut() {
            t.scatter = None;
        }
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        assert_eq!(w.water_is_set(), g["before"]["set"].as_bool().unwrap());
        assert_eq!(w.water.basins.len(), g["before"]["basins"].as_u64().unwrap() as usize);
        w.tick += 1;
        w.step_water(FIXED_DT);
        assert_eq!(w.water_is_set(), g["after"]["set"].as_bool().unwrap());
        assert_eq!(w.water.basins.len(), g["after"]["basins"].as_u64().unwrap() as usize);
    }

    // ---- Case 6: editsVsGround ----
    {
        let g = &golden["editsVsGround"];
        let spec: SceneWater = serde_json::from_value(serde_json::json!({
            "cell": 0.16,
            "infiltration": 0,
            "sources": [{ "point": [0.0, 0.0], "depth": 0.25, "seconds": 0.01 }]
        }))
        .unwrap();
        let mut w = make_dunes_world(scenes_dir, spec, None);
        w.tick += 1;
        w.step_water(FIXED_DT);
        let far_arr = g["far"].as_array().unwrap();
        let far = DVec3::new(
            far_arr[0].as_f64().unwrap(),
            far_arr[1].as_f64().unwrap(),
            far_arr[2].as_f64().unwrap(),
        );
        let ft = (
            g["farTile"][0].as_i64().unwrap() as i32,
            g["farTile"][1].as_i64().unwrap() as i32,
        );
        assert_eq!(w.water.tiles.len(), g["tilesBefore"].as_u64().unwrap() as usize);
        assert_eq!(w.water.tiles.contains_key(&ft), g["hasFarBefore"].as_bool().unwrap());

        w.note_water_ground(far, 0.4);
        w.tick += 1;
        w.step_water(FIXED_DT);
        assert_eq!(w.water.tiles.len(), g["tilesAfterGround"].as_u64().unwrap() as usize);
        assert_eq!(w.water.tiles.contains_key(&ft), g["hasFarAfterGround"].as_bool().unwrap());

        w.note_water_edit(far, 0.4);
        w.tick += 1;
        w.step_water(FIXED_DT);
        assert_eq!(w.water.tiles.len(), g["tilesAfterEdit"].as_u64().unwrap() as usize);
        assert_eq!(w.water.tiles.contains_key(&ft), g["hasFarAfterEdit"].as_bool().unwrap());
    }

    // ---- Case 7: reloadProbe ----
    {
        let g = &golden["reloadProbe"];
        let sea_golden: Value = serde_json::from_str(include_str!("data/sea-caves.json")).unwrap();
        let mut loaded = load_scene("test-sea", &FsAssetSource::new(scenes_dir)).unwrap();
        if let Some(t) = loaded.description.terrain.as_mut() {
            t.scatter = None;
        }
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.terrain.columns.clear();
        w.terrain.arrived.clear();
        w.terrain.left.clear();
        let cols: Vec<(i32, i32)> = sea_golden["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| (k[0].as_i64().unwrap() as i32, k[1].as_i64().unwrap() as i32))
            .collect();
        for &(cx, cz) in &cols {
            w.terrain.ensure_column(cx, cz, 0);
        }
        w.queue_water_columns();
        w.terrain.arrived.clear();
        // Step once so the first 4 columns (including target) are probed.
        w.tick += 1;
        w.step_water(FIXED_DT);
        let target = (
            g["target"][0].as_i64().unwrap() as i32,
            g["target"][1].as_i64().unwrap() as i32,
        );
        // Unload target column and reload it; queue_water_columns must drop it from `probed` and re-queue it.
        assert_eq!(w.water_column_probed(target), g["probedBeforeUnload"].as_bool().unwrap());
        assert!(w.terrain.unload_column(target), "target column must be loaded before unload");
        w.queue_water_columns();
        w.terrain.left.clear();
        w.terrain.ensure_column(target.0, target.1, w.tick);
        w.queue_water_columns();
        w.terrain.arrived.clear();
        assert_eq!(w.water_column_probed(target), g["probedAfterReload"].as_bool().unwrap());
        // Finish draining the probe queue: the sea cave still floods to the exact oracle cell count.
        for _ in 2..=241 {
            w.tick += 1;
            w.step_water(FIXED_DT);
        }
        assert_eq!(w.water_column_probed(target), g["probedAtEnd"].as_bool().unwrap());
        let full_cells = w
            .water
            .pockets
            .full
            .and_then(|id| w.water.pockets.list.iter().find(|p| p.id == id))
            .map_or(0, |p| p.cells.len());
        assert_eq!(full_cells, g["fullCells"].as_u64().unwrap() as usize, "reloadProbe fullCells");
    }
}
