//! Lying snow as real matter (Phase 32.4) against the oracle (`tools/oracle/dump_snow.mjs`,
//! `tests/data/snow/snow-golden.json.gz`):
//! - CPU procedural generator (`lying`, `snowShare`, `steep.snow`, `snow.floor`, `holed` over caves,
//!   `thinTop`, `surely`) for full columns, `snow_bricks`, and brick-tree nodes at levels 0, 2, 4;
//! - World `step_snow`, `merge_snow`, `fit_up`, `edited_bricks` preservation across rise/edit/melt
//!   (`dunes`), sea-level floor + upward column growth (`test-sea`), and cave mouths (`caves`);
//! - Async `ColumnPool` snow brick jobs matching synchronous `step_snow` brick-for-brick;
//! - Sure-bound invariant (`open == 0` nodes never disagree with actual 1 cm cells with snow);
//! - Lying snow behaves as real solid matter for raycasts and edits.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use flate2::read::GzDecoder;
use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::{BRICK_CELLS, BrickKey, NodeContent, SparseVolume};
use tp_world::{Command, TerrainColumn, VoxelWorld, WeatherCommand};

fn oracle_scenes_dir() -> Option<&'static Path> {
    let p = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    p.is_dir().then_some(p)
}

fn load_golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/snow/snow-golden.json.gz");
    let file = File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut gz = GzDecoder::new(file);
    let mut raw = String::new();
    gz.read_to_string(&mut raw).expect("decompress snow-golden.json.gz");
    serde_json::from_str(&raw).expect("parse snow-golden.json.gz")
}

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn brick_sig(cells: &[u8; BRICK_CELLS]) -> String {
    let first = cells[0];
    if first != 0 && cells.iter().all(|&c| c == first) {
        return format!("u{first}");
    }
    fnv(cells)
}

fn volume_bricks(v: &SparseVolume) -> Vec<(u32, String)> {
    let mut keys: Vec<u32> = v
        .bricks
        .keys()
        .map(|k| k.0)
        .chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0))
        .collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| {
            let bk = BrickKey(k);
            let u = v.uniform_at(bk);
            let sig = if u != 0 {
                format!("u{u}")
            } else {
                fnv(&*v.brick_data(bk))
            };
            (k, sig)
        })
        .collect()
}

fn compare_bricks(ctx: &str, got: &[(u32, String)], want: &Value, problems: &mut Vec<String>) {
    let expected: Vec<(u32, &str)> = want
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_str().unwrap()))
        .collect();
    if got.len() != expected.len() {
        problems.push(format!("{ctx}: {} bricks against {}", got.len(), expected.len()));
        return;
    }
    for ((gk, gs), (wk, ws)) in got.iter().zip(expected.iter()) {
        if gk != wk || gs != ws {
            problems.push(format!("{ctx}: brick ({gk}, {gs}) against ({wk}, {ws})"));
            if problems.len() >= 20 {
                return;
            }
        }
    }
}

fn compare_column_state(ctx: &str, col: &TerrainColumn, want: &Value, problems: &mut Vec<String>) {
    let wy = want["yBase"].as_i64().unwrap() as i32;
    let wh = want["height"].as_i64().unwrap() as i32;
    let ws = want["snow"].as_i64().map(|v| v as i32);
    let wc = want["count"].as_u64().unwrap();
    let mut got_eb: Vec<u32> = col.edited_bricks.iter().map(|k| k.0).collect();
    got_eb.sort_unstable();
    let want_eb: Vec<u32> = want["editedBricks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    if col.y_min_cm != wy || col.volume.dims.y != wh {
        problems.push(format!(
            "{ctx}: extent ({}, {}) against ({wy}, {wh})",
            col.y_min_cm, col.volume.dims.y
        ));
    }
    if col.snow != ws {
        problems.push(format!("{ctx}: snow {:?} against {ws:?}", col.snow));
    }
    if got_eb != want_eb {
        problems.push(format!("{ctx}: editedBricks {got_eb:?} against {want_eb:?}"));
    }
    if col.volume.solid_count != wc {
        problems.push(format!("{ctx}: count {} against {wc}", col.volume.solid_count));
    }
    compare_bricks(ctx, &volume_bricks(&col.volume), &want["bricks"], problems);
}

fn step_snow_all(w: &mut VoxelWorld, want: i32) -> usize {
    for guard in 1..=5000 {
        w.step_snow();
        let all_done = w.terrain.snow_depth() == want
            && w.terrain.columns.values().all(|c| c.snow == Some(want));
        if all_done {
            return guard;
        }
    }
    panic!("step_snow did not converge to {want}");
}

#[test]
fn snow_generators_and_nodes_match_oracle() {
    let Some(scenes_dir) = oracle_scenes_dir() else {
        eprintln!("oracle scenes not found: skipped");
        return;
    };
    let golden = load_golden();
    let snow_matter = golden["snowMatter"].as_u64().unwrap() as u8;
    let src = FsAssetSource::new(scenes_dir);
    let mut problems: Vec<String> = Vec::new();

    for sc in golden["gen"].as_array().unwrap() {
        let scene_id = sc["scene"].as_str().unwrap();
        let loaded = load_scene(scene_id, &src).unwrap();
        let world_check = VoxelWorld::from_loaded_scene(&loaded);
        let spec = loaded.description.terrain.clone().unwrap();
        let mut job = TerrainChunkJob::new(
            spec,
            loaded.description.seed,
            loaded.description.prefabs.clone(),
            loaded.palette.clone(),
        );
        if let Some(floor) = sc["snowFloor"].as_f64() {
            assert!(
                (world_check.terrain.snow_floor() - floor).abs() < 1e-12,
                "{scene_id}: world snowFloor {} vs {floor}",
                world_check.terrain.snow_floor()
            );
            job.set_snow_floor(floor);
        } else {
            assert!(
                world_check.terrain.snow_floor().is_infinite()
                    && world_check.terrain.snow_floor().is_sign_negative(),
                "{scene_id}: expected -inf snowFloor"
            );
        }
        assert_eq!(job.snow_matter(), snow_matter, "{scene_id}: snowMatter");

        for entry in sc["depths"].as_array().unwrap() {
            let depth = entry["depth"].as_f64().unwrap();
            let want_was = entry["snowWas"].as_f64().unwrap();
            job.set_snow_depth(depth);
            assert!(
                (job.snow_was - want_was).abs() < 1e-12,
                "{scene_id} depth={depth}: snowWas {} vs {want_was}",
                job.snow_was
            );

            for col in entry["columns"].as_array().unwrap() {
                let cx = col["cx"].as_i64().unwrap() as i32;
                let cz = col["cz"].as_i64().unwrap() as i32;
                let want_yb = col["yBase"].as_i64().unwrap() as i32;
                let want_h = col["height"].as_i64().unwrap() as i32;
                let (yb, h) = job.column_extent(cx, cz, false).unwrap();
                let ctx = format!("{scene_id} d={depth} col({cx},{cz})");
                if (yb, h) != (want_yb, want_h) {
                    problems.push(format!("{ctx}: extent ({yb},{h}) vs ({want_yb},{want_h})"));
                    continue;
                }
                let vol = job.generate_column(cx, cz, yb, h).unwrap();
                let want_count = col["count"].as_u64().unwrap();
                if vol.solid_count != want_count {
                    problems.push(format!("{ctx}: count {} vs {want_count}", vol.solid_count));
                }
                compare_bricks(&ctx, &volume_bricks(&vol), &col["bricks"], &mut problems);

                let mut sb = job.snow_bricks(cx, cz, yb, h).unwrap();
                sb.sort_by_key(|(k, _)| k.0);
                let sb_sigs: Vec<(u32, String)> = sb
                    .iter()
                    .map(|(k, cells)| {
                        let any = cells.iter().any(|&c| c != 0);
                        (k.0, if any { brick_sig(cells) } else { "u0".to_string() })
                    })
                    .collect();
                compare_bricks(&format!("{ctx} snowBricks"), &sb_sigs, &col["snowBricks"], &mut problems);
            }

            for nd in entry["nodes"].as_array().unwrap() {
                let k = nd["k"].as_u64().unwrap() as u32;
                let b = nd["b"].as_array().unwrap();
                let bx = b[0].as_i64().unwrap() as i32;
                let by = b[1].as_i64().unwrap() as i32;
                let bz = b[2].as_i64().unwrap() as i32;
                let want_kind = nd["kind"].as_i64().unwrap() as i32;
                let want_open = nd["open"].as_u64().unwrap() as u8;
                let want_sig = nd["sig"].as_str().unwrap();

                let st = job.node_structure(k, bx, by, bz, true).unwrap();
                let got_open: u8 = match st {
                    -2 => 2,
                    -3 => 3,
                    s if s < 0 => 1,
                    _ => 0,
                };
                let (got_kind, got_sig) = if st >= 0 {
                    (st, format!("u{st}"))
                } else {
                    let got = job.generate_node(k, bx, by, bz, true).unwrap();
                    match &got.content {
                        NodeContent::Empty => (0, "u0".to_string()),
                        NodeContent::Uniform(m) => (*m as i32, format!("u{m}")),
                        NodeContent::Detailed(cells) => (-1, brick_sig(cells)),
                    }
                };
                let ctx = format!("{scene_id} d={depth} node(k={k},{bx},{by},{bz})");
                if got_kind != want_kind || got_open != want_open || got_sig != want_sig {
                    problems.push(format!(
                        "{ctx}: got (kind={got_kind}, open={got_open}, sig={got_sig}) vs want (kind={want_kind}, open={want_open}, sig={want_sig})"
                    ));
                }
            }
        }
    }

    assert!(
        problems.is_empty(),
        "snow generator parity mismatches ({}):\n{}",
        problems.len(),
        problems.join("\n")
    );
}

#[test]
fn snow_world_steps_edit_fitup_and_caves_match_oracle() {
    let Some(scenes_dir) = oracle_scenes_dir() else {
        eprintln!("oracle scenes not found: skipped");
        return;
    };
    let golden = load_golden();
    let src = FsAssetSource::new(scenes_dir);
    let mut problems: Vec<String> = Vec::new();

    for case in golden["world"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let scene_id = case["scene"].as_str().unwrap();
        let loaded = load_scene(scene_id, &src).unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);

        let cols: Vec<(i32, i32)> = case["cols"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c[0].as_i64().unwrap() as i32, c[1].as_i64().unwrap() as i32))
            .collect();
        for &(cx, cz) in &cols {
            w.terrain.ensure_column(cx, cz, 0);
        }
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None, "{name}: initial static view");

        if let Some(floor) = case.get("snowFloor").and_then(Value::as_f64) {
            assert!(
                (w.terrain.snow_floor() - floor).abs() < 1e-12,
                "{name}: snowFloor {} vs {floor}",
                w.terrain.snow_floor()
            );
        }

        let stages = case["stages"].as_array().unwrap();
        for (si, st) in stages.iter().enumerate() {
            let label = st["label"].as_str().unwrap();
            let cmd_tick = st["cmdTick"].as_u64().unwrap();
            let eval_tick = st["evalTick"].as_u64().unwrap();
            let depth = st["depth"].as_i64().unwrap() as i32;

            // In `dunes-rise-edit-melt`, edit brick `editKey` in `editCol` between stage 0 and stage 1.
            if name == "dunes-rise-edit-melt" && si == 1 {
                // Before editing, generated snow must NOT have queued any terrain render edits.
                assert!(
                    w.take_terrain_edits().is_empty(),
                    "{name}: unedited snow should not emit EditStore terrain edits"
                );
                let ec = case["editCol"].as_array().unwrap();
                let key = (ec[0].as_i64().unwrap() as i32, ec[1].as_i64().unwrap() as i32);
                let edit_key = BrickKey(case["editKey"].as_u64().unwrap() as u32);
                let stone = case["editMaterial"].as_u64().unwrap() as u8;
                {
                    let col = w.terrain.columns.get_mut(&key).unwrap();
                    let mut data = col.volume.brick_data(edit_key);
                    data[..256].fill(stone);
                    let vol = Arc::make_mut(&mut col.volume);
                    vol.replace_brick_cells(edit_key, data, None);
                    col.edited = true;
                    col.revision = col.revision.wrapping_add(1);
                }
                w.terrain.mark_written(key);
                let _ = w.take_terrain_edits();
            }

            w.tick = cmd_tick;
            let clear = si > 0;
            let cmd: WeatherCommand = serde_json::from_value(serde_json::json!({
                "clear": clear,
                "event": { "lying": depth }
            }))
            .unwrap();
            w.apply_command(Command::Weather(cmd));
            w.tick = eval_tick;
            step_snow_all(&mut w, depth);

            // Invariant 12: StaticMatter must stay in sync with every snow write.
            w.refresh_statics();
            assert_eq!(w.static_view_problem(), None, "{name}/{label}: static view");

            // After stage 1 in `dunes-rise-edit-melt`, only the edited brick may have emitted render edits.
            if name == "dunes-rise-edit-melt" && si == 1 {
                let edits = w.take_terrain_edits();
                assert_eq!(
                    edits.len(),
                    1,
                    "{name}/{label}: expected exactly 1 render edit (the edited brick), got {}",
                    edits.len()
                );
            }

            for want_col in st["columns"].as_array().unwrap() {
                let cx = want_col["cx"].as_i64().unwrap() as i32;
                let cz = want_col["cz"].as_i64().unwrap() as i32;
                let col = &w.terrain.columns[&(cx, cz)];
                compare_column_state(
                    &format!("{name}/{label} col({cx},{cz})"),
                    col,
                    want_col,
                    &mut problems,
                );
            }
        }
    }

    assert!(
        problems.is_empty(),
        "snow world parity mismatches ({}):\n{}",
        problems.len(),
        problems.join("\n")
    );
}

#[test]
fn snow_column_pool_matches_sync_step_snow() {
    let Some(scenes_dir) = oracle_scenes_dir() else {
        eprintln!("oracle scenes not found: skipped");
        return;
    };
    let src = FsAssetSource::new(scenes_dir);
    let loaded = load_scene("dunes", &src).unwrap();
    let mut sync_w = VoxelWorld::from_loaded_scene(&loaded);
    let mut pool_w = VoxelWorld::from_loaded_scene(&loaded);
    assert_eq!(pool_w.terrain.start_pool(2), 2);

    for cz in -2..=2 {
        for cx in -2..=2 {
            sync_w.terrain.ensure_column(cx, cz, 0);
            pool_w.terrain.ensure_column(cx, cz, 0);
        }
    }

    for (cmd_tick, eval_tick, depth, clear) in [(60, 600, 14, false), (600, 1200, 0, true)] {
        let cmd: WeatherCommand = serde_json::from_value(serde_json::json!({
            "clear": clear,
            "event": { "lying": depth }
        }))
        .unwrap();
        sync_w.tick = cmd_tick;
        sync_w.apply_command(Command::Weather(cmd.clone()));
        sync_w.tick = eval_tick;
        step_snow_all(&mut sync_w, depth);

        pool_w.tick = cmd_tick;
        pool_w.apply_command(Command::Weather(cmd));
        pool_w.tick = eval_tick;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        loop {
            pool_w.step_snow();
            let done = pool_w.terrain.snow_depth() == depth
                && pool_w.snow_pending() == 0
                && pool_w.terrain.columns.values().all(|c| c.snow == Some(depth));
            if done {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "ColumnPool step_snow timed out waiting for depth {depth}"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        for (&k, sc) in &sync_w.terrain.columns {
            let pc = &pool_w.terrain.columns[&k];
            assert_eq!(
                (pc.y_min_cm, pc.volume.dims.y, pc.snow, pc.volume.solid_count),
                (sc.y_min_cm, sc.volume.dims.y, sc.snow, sc.volume.solid_count),
                "depth={depth} col {k:?} header mismatch"
            );
            assert_eq!(
                volume_bricks(&pc.volume),
                volume_bricks(&sc.volume),
                "depth={depth} col {k:?} bricks mismatch"
            );
        }
    }
}

#[test]
fn snow_sure_bounds_never_claim_empty_or_wrong_uniform() {
    let Some(scenes_dir) = oracle_scenes_dir() else {
        eprintln!("oracle scenes not found: skipped");
        return;
    };
    let src = FsAssetSource::new(scenes_dir);
    for scene_id in ["dunes", "mountains", "test-sea"] {
        let loaded = load_scene(scene_id, &src).unwrap();
        let spec = loaded.description.terrain.clone().unwrap();
        let mut job = TerrainChunkJob::new(
            spec.clone(),
            loaded.description.seed,
            loaded.description.prefabs.clone(),
            loaded.palette.clone(),
        );
        if let Some(sea) = loaded.description.water.as_ref().and_then(|w| w.sea.as_ref()) {
            job.set_snow_floor((sea.level - spec.origin[1]) * 100.0);
        }
        for depth in [4.0, 12.0, 30.0] {
            job.set_snow_depth(depth);
            let h_m = job.pristine_height(0.0, 0.0).unwrap_or(spec.origin[1] + 2.0);
            let vy = ((h_m - spec.origin[1]) * 100.0).floor() as i32;
            for k in [0u32, 1, 2, 4] {
                let step = 16i32 << k;
                let by0 = vy.div_euclid(step);
                for dy in -2..=3 {
                    let by = by0 + dy;
                    if by < 0 {
                        continue;
                    }
                    let st = job.node_structure(k, 0, by, 0, true).unwrap();
                    if st < 0 {
                        continue;
                    }
                    let want_m = st as u8;
                    // Verify actual 1 cm column cells inside the node match the sure claim.
                    let x0 = 0i32;
                    let y0 = by * step;
                    let z0 = 0i32;
                    let cx = x0.div_euclid(64);
                    let cz = z0.div_euclid(64);
                    let (col_yb, col_h) = job.column_extent(cx, cz, false).unwrap();
                    if y0 + step <= col_yb || y0 >= col_yb + col_h {
                        // Above column extent: must be air if want_m == 0
                        if y0 >= col_yb + col_h {
                            assert_eq!(
                                want_m, 0,
                                "{scene_id} d={depth} k={k} by={by}: sure {want_m} above column top"
                            );
                        }
                        continue;
                    }
                    let vol = job.generate_column(cx, cz, col_yb, col_h).unwrap();
                    let sample_step = (step / 4).max(1);
                    let mut z = 0;
                    while z < step.min(64) {
                        let mut x = 0;
                        while x < step.min(64) {
                            let mut y = 0;
                            while y < step {
                                let ly = y0 + y - col_yb;
                                if ly >= 0 && ly < col_h {
                                    let actual = vol.get(x, ly, z);
                                    assert_eq!(
                                        actual, want_m,
                                        "{scene_id} d={depth} k={k} by={by}: sure bound claimed {want_m} but 1 cm cell ({x},{},{z}) is {actual}",
                                        y0 + y
                                    );
                                }
                                y += sample_step;
                            }
                            x += sample_step;
                        }
                        z += sample_step;
                    }
                }
            }
        }
    }
}

#[test]
fn lying_snow_is_real_matter_for_raycast_and_dig() {
    let Some(scenes_dir) = oracle_scenes_dir() else {
        eprintln!("oracle scenes not found: skipped");
        return;
    };
    let src = FsAssetSource::new(scenes_dir);
    let loaded = load_scene("dunes", &src).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let snow_mat = w.terrain.snow_matter();
    assert_ne!(snow_mat, 0);

    w.terrain.ensure_column(0, 0, 0);
    w.refresh_statics();
    let probe_x = w.terrain.origin.x + 0.32;
    let probe_z = w.terrain.origin.z + 0.32;
    let ray_start = DVec3::new(probe_x, w.terrain.origin.y + 40.0, probe_z);
    let bare_hit = w.raycast(ray_start, DVec3::NEG_Y, 60.0).expect("bare terrain hit");
    assert_ne!(bare_hit.material, snow_mat, "bare dunes should not be snow");

    w.tick = 60;
    let cmd: WeatherCommand =
        serde_json::from_value(serde_json::json!({ "event": { "lying": 16 } })).unwrap();
    w.apply_command(Command::Weather(cmd));
    w.tick = 600;
    step_snow_all(&mut w, 16);
    w.refresh_statics();

    let snow_hit = w.raycast(ray_start, DVec3::NEG_Y, 60.0).expect("snow terrain hit");
    assert_eq!(snow_hit.material, snow_mat, "raycast must hit real snow matter");
    assert!(
        snow_hit.point.y > bare_hit.point.y + 0.05,
        "lying snow must raise surface height (bare={:.3}, snow={:.3})",
        bare_hit.point.y,
        snow_hit.point.y
    );

    // Digging into the lying snow carves real snow cells and emits render edits.
    let _ = w.take_terrain_edits();
    w.apply_command(Command::Dig {
        center: snow_hit.point,
        radius_m: 0.12,
        material: None,
    });
    w.refresh_statics();
    let dug_hit = w.raycast(ray_start, DVec3::NEG_Y, 60.0).expect("dug terrain hit");
    assert!(
        dug_hit.point.y < snow_hit.point.y - 0.04,
        "digging snow must lower surface (snow={:.3}, dug={:.3})",
        snow_hit.point.y,
        dug_hit.point.y
    );
    assert!(
        !w.take_terrain_edits().is_empty(),
        "digging snow must emit render edits"
    );
}
