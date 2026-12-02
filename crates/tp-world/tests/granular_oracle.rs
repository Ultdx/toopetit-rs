//! The granular matter on the streamed terrain as the oracle's (`granular.ts`'s `TerrainSpace`, `collapse`), golden
//! `tools/oracle/dump_granular_terrain.mjs` (`tests/data/granular/`), run without physics: a flat relief (sand, or grass), a box dug
//! cell by cell, then the sand alone step after step to rest. Cases: the oracle's own sand pit (`granular.test.mjs`), the same pit around
//! a steel post (static matter the sand slides against, never into), a grass roof 1.4 m wide over a cavity (wider than its `span`: it
//! comes down at once, `collapse`). Compared here: the columns as generated (the same bricks) and after the dig, then at rest: the
//! port's world has no relaxation (the granular port plan, `granular.md`, step 7: the world's spaces), so what is compared at rest is
//! what the dig left.

use std::collections::BTreeMap;

use serde_json::Value;
use tp_scene::{MemoryAssetSource, load_scene};
use tp_world::VoxelWorld;

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

/// A brick against the oracle's signature: its cells' hash, or `u<m>` for a brick of one matter (uniform in either engine).
fn same_brick(want: &str, cells: &[u8; 4096]) -> bool {
    want == fnv(cells) || (cells[0] != 0 && cells.iter().all(|&c| c == cells[0]) && want == format!("u{}", cells[0]))
}

fn bricks_differ(v: &tp_voxel::SparseVolume, want: &BTreeMap<u32, String>) -> Vec<String> {
    let mut keys: Vec<u32> = v.bricks.keys().map(|k| k.0).chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0)).collect();
    keys.sort_unstable();
    let mut out = Vec::new();
    for k in &keys {
        if !want.contains_key(k) && v.brick_data(tp_voxel::BrickKey(*k)).iter().any(|&c| c != 0) {
            out.push(format!("brick {k} not the oracle's"));
        }
    }
    for (k, w) in want {
        if !keys.contains(k) {
            out.push(format!("brick {k} missing"));
        } else if !same_brick(w, &v.brick_data(tp_voxel::BrickKey(*k))) {
            out.push(format!("brick {k} differs"));
        }
    }
    out
}

fn key_of(v: &Value) -> (i32, i32) {
    (v[0].as_i64().unwrap() as i32, v[1].as_i64().unwrap() as i32)
}

#[test]
#[ignore = "until granular step 7 (the world's spaces): no relaxation in the world, the pit stays as dug (the start compared for real)"]
fn terrain_relaxations_as_the_oracles() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/granular/granular-terrain-golden.json");
    if !p.is_file() {
        eprintln!("{} not found (node tools/oracle/dump_granular_terrain.mjs): skipped", p.display());
        return;
    }
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut problems: Vec<String> = Vec::new();
    for case in golden["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut source = MemoryAssetSource::new();
        source.insert_text("granular-case.json", serde_json::to_string(&case["scene"]).unwrap());
        let loaded = load_scene("granular-case", &source).unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        // (the oracle's columns, made; as generated, the same bricks)
        let mut start: BTreeMap<(i32, i32), BTreeMap<u32, String>> = BTreeMap::new();
        for c in case["start"].as_array().unwrap() {
            let key = key_of(&c["key"]);
            let col = w.terrain.ensure_column(key.0, key.1, 0);
            let base = c["yBase"].as_i64().unwrap() as i32;
            if col.y_min_cm != base || col.volume.dims.y != c["dims"][1].as_i64().unwrap() as i32 {
                problems.push(format!("{name}: column {key:?} from {} {} high against {base} {}", col.y_min_cm, col.volume.dims.y, c["dims"][1]));
            }
            let bricks: BTreeMap<u32, String> =
                c["bricks"].as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string())).collect();
            for d in bricks_differ(&col.volume, &bricks) {
                problems.push(format!("{name}: column {key:?} as generated: {d}"));
            }
            start.insert(key, bricks);
        }
        // (the dig, cell by cell, each column written noted: Invariant #12)
        let mut edited = 0u64;
        for b in case["edits"].as_array().unwrap() {
            let b: Vec<i32> = (0..6).map(|i| b[i].as_i64().unwrap() as i32).collect();
            for y in b[1]..b[4] {
                for z in b[2]..b[5] {
                    for x in b[0]..b[3] {
                        let key = (x >> 6, z >> 6);
                        let col = w.terrain.columns.get_mut(&key).unwrap();
                        let ly = y - col.y_min_cm;
                        if col.volume.get(x & 63, ly, z & 63) != 0 {
                            col.volume_mut().set(x & 63, ly, z & 63, 0);
                            w.terrain.mark_written(key);
                            edited += 1;
                        }
                    }
                }
            }
        }
        if edited != case["edited"].as_u64().unwrap() {
            problems.push(format!("{name}: {edited} cells dug against {}", case["edited"]));
        }
        // (the oracle's bricks at a checkpoint: those as generated, changed since; step 0 is after the dig, the last at rest)
        let states = case["states"].as_array().unwrap();
        for (k, label) in [(0, "after the dig"), (states.len() - 1, "at rest")] {
            let mut want = start.clone();
            for c in states[k]["changed"].as_array().unwrap() {
                let (key, brick, sig) = (key_of(&c[0]), c[1].as_u64().unwrap() as u32, c[2].as_str().unwrap());
                let m = want.entry(key).or_default();
                if sig == "0" {
                    m.remove(&brick);
                } else {
                    m.insert(brick, sig.to_string());
                }
            }
            let mut n = 0;
            for (key, bricks) in &want {
                let d = bricks_differ(&w.terrain.columns[key].volume, bricks);
                n += d.len();
                if let Some(first) = d.first() {
                    problems.push(format!("{name}: {label}, column {key:?}: {} bricks differ ({first})", d.len()));
                }
            }
            if n == 0 && k > 0 && states.len() > 1 {
                // (nothing moved in the port: the oracle's rest is its dig only when nothing moved in it either)
                assert_eq!(states[k]["stats"]["moved"].as_u64(), Some(0), "{name}");
            }
        }
        // (the static objects: the post the sand never enters)
        for s in states[states.len() - 1]["statics"].as_array().unwrap() {
            let id = s["id"].as_str().unwrap();
            if let Some(o) = w.objects.values().find(|o| o.name == id) {
                if o.volume.solid_count != s["count"].as_u64().unwrap() {
                    problems.push(format!("{name}: {id} holds {} cells against {}", o.volume.solid_count, s["count"]));
                }
            } else {
                problems.push(format!("{name}: no object {id}"));
            }
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}
