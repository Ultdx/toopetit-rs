//! Oracle parity tests for Session 32 streaming columns leftovers (`dump_columns.mjs`):
//! - Shallow columns for vehicles/walkers (`SHALLOW_FAR` = 32 m, `SHALLOW_NEAR` = 24 m),
//!   in-place and worker-pool `deeper` deepening, multi-player focus, and crater-under-shallow immediate deepen.
//! - Simulated-clock timed unloading (4 s outside square+2, immediate > 8 cols, 2 s pin release,
//!   10 s while pinned neighbour within 3 cols, 12 s `keepCircuit` for circuit copies, shallow copy guard).
//! - Solver `farSince` dormancy (> 240 ticks past `physics_radius + margin`) and 600-tick `wokenAt` grace.
//! - Walker counted by root (not parts) in `stream_pins`, and prints near a column's top growing it via `fit_up`.

use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use glam::DVec3;
use rustc_hash::FxHashSet;
use serde_json::Value;
use tp_physics::Stamp;
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::{BrickKey, SparseVolume};
use tp_world::{COL_SIZE_M, Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn load_golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/columns/columns-golden.json.gz");
    let raw = std::fs::read(&path).expect("columns-golden.json.gz");
    let mut dec = GzDecoder::new(&raw[..]);
    let mut s = String::new();
    dec.read_to_string(&mut s).expect("decompress columns-golden.json.gz");
    serde_json::from_str(&s).expect("parse columns-golden.json.gz")
}

fn oracle_world(id: &str) -> Option<VoxelWorld> {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes)).expect("load scene");
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn fnv64(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in cells {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn volume_bricks(v: &SparseVolume) -> Vec<(u32, String)> {
    let mut keys: Vec<BrickKey> = v
        .bricks
        .keys()
        .copied()
        .chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(&k, _)| k))
        .collect();
    keys.sort_unstable_by_key(|k| k.0);
    keys.into_iter()
        .map(|k| {
            let u = v.uniform_at(k);
            if u != 0 {
                (k.0, format!("u{u}"))
            } else {
                (k.0, fnv64(&*v.bricks[&k].cells))
            }
        })
        .collect()
}

fn golden_bricks(v: &Value) -> Vec<(u32, String)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|pair| (pair[0].as_u64().unwrap() as u32, pair[1].as_str().unwrap().to_string()))
        .collect()
}

fn parse_key(k: &str) -> (i32, i32) {
    let (a, b) = k.split_once(':').unwrap();
    (a.parse().unwrap(), b.parse().unwrap())
}

#[test]
fn shallow_columns_and_deepening_match_oracle_to_the_bit() {
    let Some(mut w_sync) = oracle_world("caves") else { return };
    let Some(mut w_pool) = oracle_world("caves") else { return };
    w_pool.terrain.start_pool(2);
    let g = load_golden();
    let cols = g["shallowDeepen"]["columns"].as_array().unwrap();
    let cfg = w_sync.terrain.gen_cfg.as_ref().unwrap().clone();
    let mut job = TerrainChunkJob::new(
        cfg.spec.clone(),
        cfg.seed,
        cfg.prefabs.clone(),
        (*w_sync.palette).clone(),
    );

    let mut checked = 0usize;
    for rec in cols {
        let cx = rec["cx"].as_i64().unwrap() as i32;
        let cz = rec["cz"].as_i64().unwrap() as i32;
        let full_g = (
            rec["fullExtent"][0].as_i64().unwrap() as i32,
            rec["fullExtent"][1].as_i64().unwrap() as i32,
        );
        let shal_g = (
            rec["shallowExtent"][0].as_i64().unwrap() as i32,
            rec["shallowExtent"][1].as_i64().unwrap() as i32,
        );
        assert_eq!(job.column_extent(cx, cz, false).unwrap(), full_g, "full extent {cx},{cz}");
        assert_eq!(job.column_extent(cx, cz, true).unwrap(), shal_g, "shallow extent {cx},{cz}");

        if rec["deepened"].is_null() {
            continue;
        }
        let d = &rec["deepened"];
        // 1. Shallow generation parity
        assert!(w_sync.terrain.generate_and_integrate(cx, cz, true, 0));
        assert!(w_pool.terrain.generate_and_integrate(cx, cz, true, 0));
        {
            let col = &w_sync.terrain.columns[&(cx, cz)];
            assert!(col.shallow);
            assert_eq!(col.y_min_cm, d["shallow"]["yBase"].as_i64().unwrap() as i32);
            assert_eq!(col.volume.dims.y, d["shallow"]["height"].as_i64().unwrap() as i32);
            assert_eq!(col.volume.solid_count, d["shallow"]["count"].as_u64().unwrap());
            assert_eq!(volume_bricks(&col.volume), golden_bricks(&d["shallow"]["bricks"]), "shallow bricks {cx},{cz}");
        }
        // 2. Apply exact same two edits near top on both sync and pool worlds
        let edit_y = d["editY"].as_i64().unwrap() as i32;
        for w in [&mut w_sync, &mut w_pool] {
            let col = w.terrain.columns.get_mut(&(cx, cz)).unwrap();
            let v = col.volume_mut();
            v.set(10, edit_y, 12, 0);
            v.set(11, edit_y, 12, 0);
            w.terrain.mark_written((cx, cz));
        }
        // 3. Deepen synchronously in place vs asynchronously via ColumnPool worker (`ChunkJob.deeper`)
        assert!(w_sync.terrain.deepen_column((cx, cz), false), "sync deepen {cx},{cz}");
        w_pool.terrain.deepen_column((cx, cz), true);
        assert_eq!(w_pool.terrain.wait_deepened(), 1, "pool deepen applied {cx},{cz}");

        let want_y = d["yBase"].as_i64().unwrap() as i32;
        let want_h = d["height"].as_i64().unwrap() as i32;
        let want_count = d["count"].as_u64().unwrap();
        let want_edited: Vec<u32> = d["editedBricks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_bricks = golden_bricks(&d["bricks"]);

        for (label, w) in [("sync", &w_sync), ("pool", &w_pool)] {
            let col = &w.terrain.columns[&(cx, cz)];
            assert!(!col.shallow, "{label} {cx},{cz} no longer shallow");
            assert_eq!(col.y_min_cm, want_y, "{label} {cx},{cz} yBase");
            assert_eq!(col.volume.dims.y, want_h, "{label} {cx},{cz} height");
            assert_eq!(col.volume.solid_count, want_count, "{label} {cx},{cz} count");
            let mut got_edited: Vec<u32> = col.edited_bricks.iter().map(|k| k.0).collect();
            got_edited.sort_unstable();
            assert_eq!(got_edited, want_edited, "{label} {cx},{cz} editedBricks");
            assert_eq!(volume_bricks(&col.volume), want_bricks, "{label} {cx},{cz} deepened bricks");
        }
        checked += 1;
    }
    assert!(checked >= 2);
}

#[test]
fn stream_shallow_hysteresis_multiplayer_and_crater_under_shallow_match_oracle() {
    let Some(mut w) = oracle_world("caves") else { return };
    // Start cleanly with no preloaded columns (matching oracle `buildWorld` before first `update`).
    w.terrain.columns.clear();
    let g = load_golden();
    let ss = &g["streamShallow"];
    let cx = ss["cx"].as_i64().unwrap() as i32;
    let cz = ss["cz"].as_i64().unwrap() as i32;
    let key = (cx, cz);
    let o = w.terrain.origin;
    let at = |m: f64| DVec3::new(o.x + (cx as f64 + 0.5) * COL_SIZE_M + m, 0.0, o.z + (cz as f64 + 0.5) * COL_SIZE_M);
    let mut pins = FxHashSet::default();
    pins.insert(key);
    let rides = pins.clone();

    w.terrain.clock_ms = 0.0;
    w.terrain.update_stream(&[at(60.0)], &pins, Some(&rides), None, 0, usize::MAX);
    let col = &w.terrain.columns[&key];
    assert_eq!(col.shallow, ss["s1"]["shallow"].as_bool().unwrap());
    assert_eq!(col.y_min_cm, ss["s1"]["yBase"].as_i64().unwrap() as i32);
    assert_eq!(w.terrain.asked_shallow, ss["s1"]["askedShallow"].as_u64().unwrap());
    assert_eq!(w.terrain.asked_whole, ss["s1"]["askedWhole"].as_u64().unwrap());

    for _ in 0..4 {
        w.terrain.update_stream(&[at(28.0)], &pins, Some(&rides), None, 0, usize::MAX);
    }
    assert_eq!(w.terrain.columns[&key].shallow, ss["s2"]["shallow"].as_bool().unwrap());
    assert_eq!(w.terrain.deepened_count, ss["s2"]["deepened"].as_u64().unwrap());

    for _ in 0..4 {
        w.terrain.update_stream(&[at(20.0)], &pins, Some(&rides), None, 0, usize::MAX);
    }
    assert_eq!(w.terrain.columns[&key].shallow, ss["s3"]["shallow"].as_bool().unwrap());
    assert_eq!(w.terrain.columns[&key].y_min_cm, ss["s3"]["yBase"].as_i64().unwrap() as i32);
    assert_eq!(w.terrain.deepened_count, ss["s3"]["deepened"].as_u64().unwrap());

    // Pinned by a body (not in `rides`): whole at once
    let k2 = parse_key(ss["s4"]["key"].as_str().unwrap());
    let mut pins2 = pins.clone();
    pins2.insert(k2);
    w.terrain.update_stream(&[at(60.0)], &pins2, Some(&rides), None, 0, usize::MAX);
    assert_eq!(w.terrain.columns[&k2].shallow, ss["s4"]["shallow"].as_bool().unwrap());
    assert_eq!(w.terrain.columns[&k2].y_min_cm, ss["s4"]["yBase"].as_i64().unwrap() as i32);

    // Two focus points [60 m, 20 m]: never skip by distance to one player -> whole!
    let k3 = parse_key(ss["s5"]["key"].as_str().unwrap());
    let at2 = |m: f64| {
        DVec3::new(
            o.x + (k3.0 as f64 + 0.5) * COL_SIZE_M + m,
            0.0,
            o.z + (k3.1 as f64 + 0.5) * COL_SIZE_M,
        )
    };
    let mut pins3 = FxHashSet::default();
    pins3.insert(k3);
    w.terrain.update_stream(&[at2(60.0), at2(20.0)], &pins3, Some(&pins3), None, 0, usize::MAX);
    assert_eq!(w.terrain.columns[&k3].shallow, ss["s5"]["shallow"].as_bool().unwrap());
    assert_eq!(w.terrain.columns[&k3].y_min_cm, ss["s5"]["yBase"].as_i64().unwrap() as i32);

    // Crater under a shallow column: deepens immediately in place on integrate!
    let Some(mut w2) = oracle_world("caves") else { return };
    w2.terrain.columns.clear();
    let s6 = &ss["s6"];
    let scx = s6["cx"].as_i64().unwrap() as i32;
    let scz = s6["cz"].as_i64().unwrap() as i32;
    let cpt = DVec3::new(
        s6["craterPt"][0].as_f64().unwrap(),
        s6["craterPt"][1].as_f64().unwrap(),
        s6["craterPt"][2].as_f64().unwrap(),
    );
    w2.terrain.add_oracle_crater(cpt, 0.25, 4.0, None);
    assert!(w2.terrain.generate_and_integrate(scx, scz, true, 0));
    let oc = &w2.terrain.columns[&(scx, scz)];
    assert_eq!(oc.shallow, s6["shallowAfterIntegrate"].as_bool().unwrap());
    assert_eq!(oc.y_min_cm, s6["yBaseAfterIntegrate"].as_i64().unwrap() as i32);
    assert_eq!(w2.terrain.deepened_count, s6["deepened"].as_u64().unwrap());
}

#[test]
fn timed_unloading_and_circuit_copies_match_oracle() {
    let Some(mut w) = oracle_world("dunes") else { return };
    w.terrain.columns.clear();
    let g = load_golden();
    let u = &g["unloading"];

    assert_eq!(w.terrain.stream_radius, u["radius"].as_f64().unwrap());
    assert_eq!(w.terrain.margin, u["margin"].as_f64().unwrap());
    assert_eq!(w.terrain.keep_circuit_ms, u["keepCircuit"].as_f64().unwrap());
    assert_eq!(w.terrain.circuit_ms, u["circuit"].as_f64().unwrap());

    let sq0 = w.terrain.square(DVec3::ZERO, w.terrain.stream_radius);
    assert_eq!(sq0.x0, u["sq0"]["x0"].as_i64().unwrap() as i32);
    assert_eq!(sq0.z0, u["sq0"]["z0"].as_i64().unwrap() as i32);
    assert_eq!(sq0.n, u["sq0"]["n"].as_i64().unwrap() as i32);

    let empty = FxHashSet::default();
    w.terrain.clock_ms = 0.0;
    w.terrain.update_stream(&[DVec3::ZERO], &empty, None, None, 0, usize::MAX);
    assert_eq!(w.terrain.columns.len(), u["initCount"].as_u64().unwrap() as usize);

    let probe: Vec<(i32, i32)> = u["probe"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| parse_key(s.as_str().unwrap()))
        .collect();
    let check_probe = |w: &VoxelWorld, want: &Value, label: &str| {
        for (i, &k) in probe.iter().enumerate() {
            assert_eq!(
                w.terrain.columns.contains_key(&k),
                want[i][1].as_bool().unwrap(),
                "{label} col {k:?}"
            );
        }
    };

    // Case A: 4 s delay outside square+2
    let p_shift = DVec3::new(3.84, 0.0, 0.0);
    w.terrain.clock_ms = 1000.0;
    w.terrain.update_stream(&[p_shift], &empty, None, None, 0, usize::MAX);
    check_probe(&w, &u["aAt1000"], "aAt1000");

    w.terrain.clock_ms = 5000.0;
    w.terrain.update_stream(&[p_shift], &empty, None, None, 0, usize::MAX);
    check_probe(&w, &u["aAt5000"], "aAt5000");

    w.terrain.clock_ms = 5001.0;
    let (_, rem_a) = w.terrain.update_stream(&[p_shift], &empty, None, None, 0, usize::MAX);
    assert_eq!(rem_a, u["remACount"].as_u64().unwrap() as usize);
    check_probe(&w, &u["aAt5001"], "aAt5001");

    // Case B: immediate unload beyond 8 cols
    let p_far = DVec3::new(100.0, 0.0, 0.0);
    let (_, rem_b) = w.terrain.update_stream(&[p_far], &empty, None, None, 0, usize::MAX);
    assert_eq!(rem_b, u["remB"].as_u64().unwrap() as usize);
    check_probe(&w, &u["bRemainingOld"], "bRemainingOld");

    // Case C: 10 s while pinned neighbour within 3 cols, 2 s alone (fresh columns so copy_back is false)
    let pin_set = |ks: &[(i32, i32)]| -> FxHashSet<(i32, i32)> { ks.iter().copied().collect() };
    w.terrain.clock_ms = 10000.0;
    w.terrain.update_stream(&[p_far], &pin_set(&[(-20, 0), (-17, 0)]), None, None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &pin_set(&[(-20, 0), (-17, 0)]), None, None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &pin_set(&[(-17, 0)]), None, None, 0, usize::MAX);
    for (t, field) in [(11999.0, "c11999"), (15000.0, "c15000"), (19999.0, "c19999"), (20000.0, "c20000")] {
        w.terrain.clock_ms = t;
        w.terrain.update_stream(&[p_far], &pin_set(&[(-17, 0)]), None, None, 0, usize::MAX);
        assert_eq!(w.terrain.columns.contains_key(&(-20, 0)), u[field].as_bool().unwrap(), "{field}");
    }

    w.terrain.clock_ms = 21000.0;
    w.terrain.update_stream(&[p_far], &pin_set(&[(-30, 0), (-26, 0)]), None, None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &pin_set(&[(-30, 0), (-26, 0)]), None, None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &pin_set(&[(-26, 0)]), None, None, 0, usize::MAX);
    for (t, field) in [(22999.0, "cAlone22999"), (23000.0, "cAlone23000")] {
        w.terrain.clock_ms = t;
        w.terrain.update_stream(&[p_far], &pin_set(&[(-26, 0)]), None, None, 0, usize::MAX);
        assert_eq!(w.terrain.columns.contains_key(&(-30, 0)), u[field].as_bool().unwrap(), "{field}");
    }

    // Case D: circuit copy (keepCircuit = 12 s when returned within 10 s) + shallow copy mismatch guard
    let ride_pin = pin_set(&[(-50, 0)]);
    w.terrain.clock_ms = 30000.0;
    w.terrain.update_stream(&[p_far], &ride_pin, Some(&ride_pin), None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &ride_pin, Some(&ride_pin), None, 0, usize::MAX);
    assert_eq!(w.terrain.columns.contains_key(&(-50, 0)), u["dLoaded1"].as_bool().unwrap());
    assert_eq!(w.terrain.columns[&(-50, 0)].shallow, u["dShallow1"].as_bool().unwrap());

    w.terrain.clock_ms = 32000.0;
    w.terrain.update_stream(&[p_far], &empty, None, None, 0, usize::MAX);
    assert_eq!(!w.terrain.columns.contains_key(&(-50, 0)), u["dUnloaded"].as_bool().unwrap());
    assert_eq!(w.terrain.has_copy((-50, 0)), u["dInCopies"].as_bool().unwrap());

    let copies_before = w.terrain.copied_count;
    w.terrain.clock_ms = 36000.0;
    w.terrain.update_stream(&[p_far], &ride_pin, Some(&ride_pin), None, 0, usize::MAX);
    w.terrain.update_stream(&[p_far], &ride_pin, Some(&ride_pin), None, 0, usize::MAX);
    assert_eq!(w.terrain.copied_count - copies_before, u["dReused"].as_u64().unwrap());
    assert_eq!(w.terrain.columns[&(-50, 0)].copy_back, u["dBackFlag"].as_bool().unwrap());

    for (t, field) in [(38500.0, "dAt38500"), (47999.0, "dAt47999"), (48000.0, "dAt48000")] {
        w.terrain.clock_ms = t;
        w.terrain.update_stream(&[p_far], &empty, None, None, 0, usize::MAX);
        assert_eq!(w.terrain.columns.contains_key(&(-50, 0)), u[field].as_bool().unwrap(), "{field}");
    }

    // Shallow copy mismatch guard: -50:0 is cached as shallow=true; requesting whole must NOT reuse it!
    let copies_before_mismatch = w.terrain.copied_count;
    w.terrain.clock_ms = 49000.0;
    w.terrain.update_stream(&[p_far], &ride_pin, None, None, 0, usize::MAX);
    assert_eq!(
        w.terrain.copied_count - copies_before_mismatch,
        u["dMismatchReused"].as_u64().unwrap()
    );
    assert_eq!(
        w.terrain.columns[&(-50, 0)].shallow,
        u["dMismatchShallow"].as_bool().unwrap()
    );
}

#[test]
fn solver_far_since_and_woken_grace_match_oracle() {
    let Some(mut w) = oracle_world("dunes") else { return };
    let g = load_golden();
    let fs = &g["farSince"];
    assert_eq!(w.terrain.physics_radius, fs["physicsRadius"].as_f64().unwrap());
    assert_eq!(w.terrain.margin, fs["margin"].as_f64().unwrap());

    let empty = FxHashSet::default();
    w.terrain.preload_around(DVec3::ZERO, 0, 4096);
    {
        let c00 = w.terrain.columns.get_mut(&(0, 0)).unwrap();
        c00.dormant = false;
        c00.woken_at = Some(100);
        c00.far_since = None;
    }
    let far_pt = DVec3::new(
        fs["farPt"][0].as_f64().unwrap(),
        fs["farPt"][1].as_f64().unwrap(),
        fs["farPt"][2].as_f64().unwrap(),
    );

    for check in fs["checks"].as_array().unwrap() {
        let phase = check["phase"].as_str().unwrap();
        let tick = check["tick"].as_u64().unwrap();
        if phase == "near" {
            // Wake at tick 700 first (as oracle test does)
            let c00 = w.terrain.columns.get_mut(&(0, 0)).unwrap();
            c00.dormant = false;
            c00.woken_at = Some(700);
            w.terrain.update_physics_region(&[DVec3::ZERO], &empty, tick);
        } else {
            w.terrain.update_physics_region(&[far_pt], &empty, tick);
        }
        let c00 = &w.terrain.columns[&(0, 0)];
        assert_eq!(c00.dormant, check["dormant"].as_bool().unwrap(), "{phase} tick {tick} dormant");
        let want_fs = check["farSince"].as_u64();
        assert_eq!(c00.far_since, want_fs, "{phase} tick {tick} farSince");
    }
}

#[test]
fn prints_near_column_top_grow_column_with_fit_up() {
    let Some(mut w) = oracle_world("dunes") else { return };
    w.terrain.preload_around(DVec3::ZERO, 0, 256);
    let key = (0, 0);
    // Shrink/position a synthetic high surface right at the top of column (0, 0) so the raised rim
    // would clip without `fit_up`.
    let sand = w.palette.material_index("sand").expect("sand");
    let (old_height, top_world_y, wx, wz) = {
        let col = w.terrain.columns.get_mut(&key).unwrap();
        let h = col.volume.dims.y;
        let wo = col.world_origin();
        let vol = col.volume_mut();
        for z in 16..48 {
            for x in 16..48 {
                for y in (h - 20)..h {
                    vol.set(x, y, z, sand);
                }
            }
        }
        w.terrain.mark_written(key);
        (h, wo.y + (h as f64) * 0.01, wo.x + 0.32, wo.z + 0.32)
    };
    let stamp = Stamp::rect(DVec3::new(wx, top_world_y, wz), 0.0, 0.25, 0.20, 8000.0);
    let mut results = Vec::new();
    let changed = w.press(&[stamp], Some(&mut results));
    assert!(changed > 0, "print modified sand cells");
    let new_height = w.terrain.columns[&key].volume.dims.y;
    assert!(
        new_height > old_height,
        "column grew upward via fit_up ({old_height} -> {new_height}) so rim is never clipped"
    );
    // Verify at least one raised rim cell exists AT OR ABOVE the old column top!
    let col = &w.terrain.columns[&key];
    let mut above_old_top = 0usize;
    for z in 10..54 {
        for x in 10..54 {
            for y in old_height..new_height {
                if col.volume.get(x, y, z) != 0 {
                    above_old_top += 1;
                }
            }
        }
    }
    assert!(above_old_top > 0, "raised sand rim wrote {above_old_top} voxels above old top {old_height}");
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None, "static view stays consistent after fit_up + press");
}

#[test]
fn animated_walker_counted_by_root_in_stream_pins() {
    let Some(mut w) = oracle_world("caves") else { return };
    w.terrain.columns.clear();
    let pos = DVec3::new(80.0, 5.0, 80.0);
    w.spawn_humanoid(pos, 0.0);
    // Focus far away (> SHALLOW_FAR = 32 m) from the animated walker.
    w.focus = DVec3::new(0.0, 5.0, 0.0);
    let (pins, rides, under) = w.stream_pins();
    let root_col = w.terrain.col_coords(pos.x, pos.z);
    assert!(rides.contains(&root_col), "walker root column in rides");
    assert!(under.contains(&root_col), "walker root column in under");
    assert!(
        !pins.contains(&root_col),
        "animated walker parts must NOT pin their columns as bodies (only root in rides!)"
    );
}

/// An edit of a shallow column is taken back once the threads deepened it: the undo log follows its bricks and its revision.
#[test]
fn an_edit_of_a_shallow_column_is_undone_once_it_is_deep() {
    let Some(mut w) = oracle_world("caves") else { return };
    let loaded: Vec<(i32, i32)> = w.terrain.columns.keys().copied().collect();
    for k in loaded {
        w.terrain.unload_column(k);
    }
    let ss = &load_golden()["streamShallow"];
    let key = (ss["cx"].as_i64().unwrap() as i32, ss["cz"].as_i64().unwrap() as i32);
    let middle = w.terrain.origin + DVec3::new(f64::from(key.0) + 0.5, 0.0, f64::from(key.1) + 0.5) * COL_SIZE_M;
    let pins: FxHashSet<(i32, i32)> = [key].into_iter().collect();
    w.terrain.update_stream(&[middle + DVec3::X * 60.0], &pins, Some(&pins), None, 0, usize::MAX);
    let (base, top) = (w.terrain.columns[&key].y_min_cm, w.terrain.ground_height_m(middle.x, middle.z));
    assert!(w.terrain.columns[&key].shallow);
    let cells = |w: &VoxelWorld| {
        let c = &w.terrain.columns[&key];
        (base..base + 256).flat_map(|y| (0..64).map(move |x| (x, y))).map(|(x, y)| c.volume.get(x, y - c.y_min_cm, 32)).collect::<Vec<u8>>()
    };
    let whole = cells(&w);
    let shape = ModifyShape::Sphere { center: [middle.x, top, middle.z], radius_m: 0.25 };
    w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::Strict, targets: None });
    let dug = cells(&w);
    assert!(whole != dug && w.terrain.columns[&key].shallow, "dug, shallow still");

    w.terrain.start_pool(1);
    w.focus = middle.with_y(top + 1.0);
    let mut steps = 0;
    while w.terrain.columns[&key].shallow {
        assert!(steps < 2000, "never deepened");
        steps += 1;
        w.step(FIXED_DT);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    // (grown upwards too, out of a command)
    let c = &w.terrain.columns[&key];
    let up = c.world_origin().y + f64::from(c.volume.dims.y) * 0.01 + 0.5;
    assert_eq!(w.terrain.fit_up(middle, middle, up, 0), [key]);
    assert!(w.terrain.columns[&key].y_min_cm < base && cells(&w) == dug, "deeper, dug as it was");
    let undone = w.apply_command(Command::Undo { mode: UndoMode::Strict });
    assert!(matches!(undone, CommandOutcome::Undone(_)), "{undone:?}");
    assert!(cells(&w) == whole, "whole again");
}
