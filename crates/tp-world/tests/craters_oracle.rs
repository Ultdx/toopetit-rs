//! Oracle parity tests for Session 32 worker-thread brick crater carving (`dump_craters.mjs`):
//! - `brick_sum` checksums (uniform, empty, detailed).
//! - `carve_bricks` direct worker batch results (sphere, upright shaped, oriented, floor-clipped).
//! - Spherical & shaped blasts comparing worker pool (`craterStepPool` / `ColumnPool` + `carving` count)
//!   vs local (`craterHere`), asserting exact equality of cells, count, `edited_bricks`, mass, and surface seeds.
//! - Mid-flight modified-brick checksum retry path.
//! - Fresh `TerrainChunkJob` generation with `craters` and `carve_column_oracle` parity.

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{
    CarveTask, Crater, CraterShape, Craters, TerrainChunkJob, TerrainSpec, brick_sum, carve_bricks,
    reach_of,
};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette, SparseVolume};
use tp_world::crater_carve::{CraterJob, carve_column_oracle};
use tp_world::{TerrainGenConfig, TerrainStream};

fn load_golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/columns/craters-golden.json");
    let raw = std::fs::read_to_string(&path).expect("craters-golden.json");
    serde_json::from_str(&raw).expect("parse craters-golden.json")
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

fn flat_terrain_stream() -> TerrainStream {
    let palette = std::sync::Arc::new(Palette::default());
    let spec: TerrainSpec = serde_json::from_value(serde_json::json!({
        "id": "ground",
        "material": "stone",
        "generator": {
            "type": "terrain",
            "params": {
                "base": 30,
                "amplitude": 0,
                "roughness": 0,
                "surface": "grass",
                "under": "stone",
                "soil": "soil",
                "surfaceDepth": 3,
                "soilDepth": 12
            }
        },
        "origin": [0.0, 0.0, 0.0],
        "height": 64,
        "stream": { "radius": 1.0, "margin": 0.5 }
    }))
    .expect("flat terrain spec");
    let cfg = TerrainGenConfig {
        spec,
        seed: 3,
        prefabs: Default::default(),
        exclusions: Vec::new(),
        carves: Vec::new(),
        volumes: Default::default(),
    };
    let mut t = TerrainStream::new(Some(cfg), palette);
    let empty = Default::default();
    t.update_stream(&[DVec3::new(0.64, 0.3, 0.64)], &empty, None, None, 0, usize::MAX);
    t
}

fn make_pattern_brick(kind: &str, palette: &Palette) -> Box<[u8; BRICK_CELLS]> {
    let grass = palette.material_index("grass").unwrap();
    let soil = palette.material_index("soil").unwrap();
    let stone = palette.material_index("stone").unwrap();
    let steel = palette.material_index("steel").unwrap();
    let mut b = Box::new([0u8; BRICK_CELLS]);
    match kind {
        "ramp" => {
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = (i & 255) as u8;
            }
        }
        "layers" => {
            for z in 0..16 {
                for y in 0..16 {
                    for x in 0..16 {
                        b[x + 16 * y + 256 * z] = if y < 6 {
                            stone
                        } else if y < 12 {
                            soil
                        } else if y < 14 {
                            grass
                        } else {
                            0
                        };
                    }
                }
            }
        }
        "single" => {
            b[0] = steel;
            b[4095] = grass;
        }
        "highbit" => {
            b.fill(255);
            b[13] = 128;
            b[2049] = 7;
        }
        "checker" => {
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = if ((i ^ (i >> 4) ^ (i >> 8)) & 1) != 0 { soil } else { stone };
            }
        }
        other => panic!("unknown pattern {other}"),
    }
    b
}

#[test]
fn brick_sum_matches_oracle_bit_for_bit() {
    let g = load_golden();
    let palette = Palette::default();
    for case in g["brickSumCases"].as_array().unwrap() {
        let kind = case["kind"].as_str().unwrap();
        let u = case["u"].as_u64().unwrap() as u8;
        let want = case["sum"].as_i64().unwrap();
        let got = if kind.starts_with("uniform") {
            brick_sum(None, u)
        } else {
            let b = make_pattern_brick(kind, &palette);
            brick_sum(Some(&b), 0)
        };
        assert_eq!(got, want, "brick_sum {kind}");
    }
}

#[test]
fn carve_bricks_worker_batches_match_oracle_bit_for_bit() {
    let g = load_golden();
    let palette = Palette::default();
    for case in g["carveBrickCases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let crater: Crater = serde_json::from_value(case["crater"].clone()).unwrap();
        let want_reach = case["reach"].as_f64().unwrap();
        assert!((reach_of(&crater, &palette) - want_reach).abs() < 1e-12, "{name} reach");

        let floor_y = case["floorY"].as_i64().unwrap() as i32;
        let base_a = case["base"].as_array().unwrap();
        let base = [
            base_a[0].as_i64().unwrap() as i32,
            base_a[1].as_i64().unwrap() as i32,
            base_a[2].as_i64().unwrap() as i32,
        ];
        let keys: Vec<BrickKey> = case["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| BrickKey(v.as_u64().unwrap() as u32))
            .collect();
        let kinds: Vec<&str> = case["brickKinds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let mut cells = Vec::with_capacity(keys.len() * BRICK_CELLS);
        for k in kinds {
            cells.extend_from_slice(&*make_pattern_brick(k, &palette));
        }
        let res = carve_bricks(CarveTask { crater, floor_y, base, keys: keys.clone(), cells }, &palette);
        let to_i32 = |v: &Value| -> Vec<i32> {
            v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect()
        };
        assert_eq!(res.n, to_i32(&case["n"]), "{name} n");
        assert_eq!(res.solid, to_i32(&case["solid"]), "{name} solid");
        assert_eq!(res.listed, to_i32(&case["listed"]), "{name} listed");
        assert_eq!(res.seeds, to_i32(&case["seeds"]), "{name} seeds");
        assert_eq!(res.faces, to_i32(&case["faces"]), "{name} faces");
        assert_eq!(res.at, to_i32(&case["at"]), "{name} at");
        let want_mass: Vec<f64> = case["mass"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        for (i, (&got_m, &want_m)) in res.mass.iter().zip(&want_mass).enumerate() {
            assert!((got_m - want_m).abs() < 1e-6, "{name} mass[{i}]: {got_m} vs {want_m}");
        }
        for (i, want_h) in case["outHashes"].as_array().unwrap().iter().enumerate() {
            let got_h = fnv64(&res.cells[i * BRICK_CELLS..(i + 1) * BRICK_CELLS]);
            assert_eq!(got_h, want_h.as_str().unwrap(), "{name} brick[{i}] hash");
        }
    }
}

fn check_blast_against_golden(name: &str, blast_g: &Value) {
    let cmd = &blast_g["cmd"];
    let point = DVec3::new(
        cmd["point"][0].as_f64().unwrap(),
        cmd["point"][1].as_f64().unwrap(),
        cmd["point"][2].as_f64().unwrap(),
    );
    let radius = cmd["radius"].as_f64().unwrap();
    let force = cmd["force"].as_f64().unwrap();
    let energy = force * 0.2;
    let shape = if let Some(cr) = cmd.get("crater") {
        Some(CraterShape {
            along: cr.get("along").and_then(|v| {
                let a = v.as_array()?;
                Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
            }),
            stretch: cr.get("stretch").and_then(|v| v.as_f64()),
            flat: cr.get("flat").and_then(|v| v.as_f64()),
            rough: cr.get("rough").and_then(|v| v.as_f64()),
            normal: None,
        })
    } else {
        // Default oracle `craterShape` on flat ground (`voxel-world.ts:4729`): `{ flat: 0.6, rough: 12 }`.
        Some(CraterShape {
            along: None,
            stretch: None,
            flat: Some(0.6),
            rough: Some(12.0),
            normal: None,
        })
    };

    let want_crater: Crater = serde_json::from_value(blast_g["crater"].clone()).unwrap();
    let want_count = blast_g["count"].as_u64().unwrap();
    let want_surface: Vec<String> = blast_g["surface"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();

    for mode in ["here", "pool-sync", "pool-spread"] {
        let mut t = flat_terrain_stream();
        let steel = t.palette.material_index("steel").unwrap();
        {
            let palette = std::sync::Arc::clone(&t.palette);
            let c00 = t.columns.get_mut(&(0, 0)).unwrap();
            c00.volume_mut().set(60, 25, 60, steel);
            c00.mass = tp_world::crater_carve::column_mass(&c00.volume, &palette);
            t.mark_written((0, 0));
        }

        let (count, surface_raw) = match mode {
            "here" => {
                let idx = t.add_oracle_crater(point, radius, energy, shape.as_ref());
                assert_eq!(t.crater_field.list[idx], want_crater, "{name} {mode} crater");
                t.carve_oracle_blast(idx, false, None, None, None)
            }
            "pool-sync" => {
                assert_eq!(t.start_pool(2), 2);
                let idx = t.add_oracle_crater(point, radius, energy, shape.as_ref());
                assert_eq!(t.crater_field.list[idx], want_crater, "{name} {mode} crater");
                t.carve_oracle_blast(idx, true, None, None, None)
            }
            "pool-spread" => {
                assert_eq!(t.start_pool(2), 2);
                let idx = t.start_oracle_blast(point, radius, energy, shape.as_ref());
                assert_eq!(t.crater_field.list[idx], want_crater, "{name} {mode} crater");
                // Verify `carving` count is > 0 across touched columns while in progress!
                assert!(t.columns[&(0, 0)].carving > 0, "{name} carving > 0 while active");
                let mut done_blast = None;
                for _ in 0..500 {
                    let finished = t.step_blasts(100.0);
                    if let Some(b) = finished.into_iter().next() {
                        done_blast = Some(b);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let b = done_blast.expect("spread blast completed");
                assert_eq!(t.columns[&(0, 0)].carving, 0, "{name} carving back to 0 when done");
                (b.count, b.surface)
            }
            _ => unreachable!(),
        };

        assert_eq!(count, want_count, "{name} {mode} count");
        let mut got_surface: Vec<String> = surface_raw
            .into_iter()
            .map(|((cx, cz), [x, y, z])| format!("ground:{cx}:{cz}:{x},{y},{z}"))
            .collect();
        got_surface.sort();
        assert_eq!(got_surface, want_surface, "{name} {mode} surface seeds");

        for col_g in blast_g["columns"].as_array().unwrap() {
            let cx = col_g["cx"].as_i64().unwrap() as i32;
            let cz = col_g["cz"].as_i64().unwrap() as i32;
            let col = &t.columns[&(cx, cz)];
            assert_eq!(col.volume.solid_count, col_g["count"].as_u64().unwrap(), "{name} {mode} col {cx},{cz} count");
            let want_mass = col_g["mass"].as_f64().unwrap();
            assert!((col.mass - want_mass).abs() < 1e-4, "{name} {mode} col {cx},{cz} mass: {} vs {want_mass}", col.mass);
            let mut got_edited: Vec<u32> = col.edited_bricks.iter().map(|k| k.0).collect();
            got_edited.sort_unstable();
            let want_edited: Vec<u32> = col_g["editedBricks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(got_edited, want_edited, "{name} {mode} col {cx},{cz} editedBricks");
            assert_eq!(
                volume_bricks(&col.volume),
                golden_bricks(&col_g["bricks"]),
                "{name} {mode} col {cx},{cz} bricks"
            );
        }
    }
}

#[test]
fn spherical_and_shaped_blasts_match_oracle_across_here_and_pool() {
    let g = load_golden();
    check_blast_against_golden("sphereBlast", &g["sphereBlast"]);
    check_blast_against_golden("shapedBlast", &g["shapedBlast"]);
}

#[test]
fn modified_wall_brick_triggers_checksum_retry_and_matches_oracle() {
    let g = load_golden();
    let retry_g = &g["retryCase"];
    let mut t = flat_terrain_stream();
    let steel = t.palette.material_index("steel").unwrap();
    {
        let c00 = t.columns.get_mut(&(0, 0)).unwrap();
        c00.volume_mut().set(60, 25, 60, steel);
        t.mark_written((0, 0));
    }
    let default_shape = CraterShape {
        along: None,
        stretch: None,
        flat: Some(0.6),
        rough: Some(12.0),
        normal: None,
    };
    let idx = t.add_oracle_crater(DVec3::new(0.64, 0.3, 0.64), 0.2, 2.0, Some(&default_shape));
    let mut job = CraterJob::new(&t.columns[&(0, 0)], &t.crater_field, idx, true);
    let mut batches = Vec::new();
    {
        let col = t.columns.get_mut(&(0, 0)).unwrap();
        let done = job.crater_step_with(col, &t.crater_field, &t.palette, f64::INFINITY, |bid, task| {
            batches.push((bid, task));
        });
        assert!(!done, "wall batches dispatched and awaiting worker results");
        assert!(!batches.is_empty());
        // Mutate a wall brick cell while batch is in flight -> brickSum checksum mismatch!
        col.volume_mut().set(48, 20, 48, steel);
        col.note_written();
    }
    // Deliver worker results computed from the stale pre-mutation cells:
    for (bid, task) in batches {
        let res = carve_bricks(task, &t.palette);
        job.deliver_batch(bid, Some(res));
    }
    {
        let col = t.columns.get_mut(&(0, 0)).unwrap();
        assert!(job.crater_step_with(col, &t.crater_field, &t.palette, f64::INFINITY, |_, _| {}));
        let mut got_edited: Vec<u32> = col.edited_bricks.iter().map(|k| k.0).collect();
        got_edited.sort_unstable();
        let want_edited: Vec<u32> = retry_g["c00Edited"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got_edited, want_edited, "retry c00 editedBricks");
        assert_eq!(
            volume_bricks(&col.volume),
            golden_bricks(&retry_g["c00Bricks"]),
            "retry c00 bricks"
        );
    }
}

#[test]
fn generator_with_craters_and_carve_column_match_oracle() {
    let g = load_golden();
    let crater: Crater = serde_json::from_value(g["sphereBlast"]["crater"].clone()).unwrap();
    let t = flat_terrain_stream();
    let cfg = t.gen_cfg.as_ref().unwrap();

    // 1. Fresh TerrainChunkJob with crater in `job.craters`
    let mut job = TerrainChunkJob::new(cfg.spec.clone(), cfg.seed, cfg.prefabs.clone(), (*t.palette).clone());
    job.craters.add(crater.clone(), &t.palette);

    // 2. Clean stream with `carve_column_oracle` applied after generation
    let mut craters = Craters::new(0);
    craters.add(crater, &t.palette);

    for check in g["genChecks"].as_array().unwrap() {
        let cx = check["cx"].as_i64().unwrap() as i32;
        let cz = check["cz"].as_i64().unwrap() as i32;
        let want_count = check["count"].as_u64().unwrap();
        let want_bricks = golden_bricks(&check["bricks"]);

        let (_, g_vol) = job.generate_column_whole(cx, cz).unwrap();
        assert_eq!(g_vol.solid_count, want_count, "gen {cx},{cz} count");
        assert_eq!(volume_bricks(&g_vol), want_bricks, "gen {cx},{cz} bricks");

        let mut clean = flat_terrain_stream();
        let col = clean.columns.get_mut(&(cx, cz)).unwrap();
        carve_column_oracle(col, &craters, 0, &t.palette);
        assert_eq!(col.volume.solid_count, want_count, "carve_column {cx},{cz} count");
        assert_eq!(volume_bricks(&col.volume), want_bricks, "carve_column {cx},{cz} bricks");
    }
}
