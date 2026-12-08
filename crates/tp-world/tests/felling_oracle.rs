//! A resting object cut, as the oracle's at the instant of the cut (`splitDisconnected` on a static object with `restsOn`):
//! golden `tools/oracle/dump_felling.mjs` (`tests/data/felling/`). In `dunes`: a tree's trunk cut through (its stump stands, the tree
//! falls tipping), the same trunk only notched (nothing), a rock sliced across (every side closed: its top falls, its lower half
//! stands), a rock's corner cut off (the corner falls, the rock stays). The cells removed, the parent after (mode, bricks, velocity,
//! angular velocity), each object the pass made (mode, pose, dimensions, what it rests on, bricks).

use std::path::Path;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::object::{Mode, VoxelObject};
use tp_world::supports::RestsOn;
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

fn bricks_differ(o: &VoxelObject, want: &Value) -> Vec<String> {
    let v = &o.volume;
    let mut keys: Vec<u32> = v.bricks.keys().map(|k| k.0).chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0)).collect();
    keys.sort_unstable();
    let want: Vec<(u32, &str)> = want.as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap())).collect();
    let mut out = Vec::new();
    if keys.len() != want.len() {
        out.push(format!("{} bricks against {}", keys.len(), want.len()));
    }
    for (k, w) in &want {
        if !keys.contains(k) {
            out.push(format!("brick {k} missing"));
        } else if !same_brick(w, &v.brick_data(tp_voxel::BrickKey(*k))) {
            out.push(format!("brick {k} differs"));
        }
    }
    out
}

fn v3(x: &Value) -> DVec3 {
    DVec3::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap())
}

#[test]
fn resting_objects_cut_as_in_the_oracle() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/felling");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("felling-golden.json")).unwrap()).unwrap();
    let loaded = load_scene(golden["scene"].as_str().unwrap(), &FsAssetSource::new(scenes)).unwrap();
    let mut problems: Vec<String> = Vec::new();
    for case in golden["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        // (the columns within 3 m of the two points the oracle streamed around, and their scattered objects)
        for p in [DVec3::new(-9.56, 0.5, 9.16), DVec3::new(-8.0, 0.5, 6.7)] {
            let (x0, z0) = w.terrain.col_coords(p.x - 3.0, p.z - 3.0);
            let (x1, z1) = w.terrain.col_coords(p.x + 3.0, p.z + 3.0);
            for cz in z0..=z1 {
                for cx in x0..=x1 {
                    w.terrain.ensure_column(cx, cz, 0);
                }
            }
        }
        w.integrate_scatter();
        let id = case["id"].as_str().unwrap();
        let &oid = w.scattered_ids().get(id).unwrap_or_else(|| panic!("{name}: {id} not made"));
        let before: std::collections::BTreeSet<_> = w.objects.keys().collect();
        // (the cells cut one by one, z then y then x, as the oracle's loop)
        let mut cells = Vec::new();
        let mut seen = std::collections::HashSet::new();
        {
            let v = &w.objects[oid].volume;
            for b in case["boxes"].as_array().unwrap() {
                let b: Vec<i32> = (0..6).map(|i| b[i].as_i64().unwrap() as i32).collect();
                for z in b[2]..b[5] {
                    for y in b[1]..b[4] {
                        for x in b[0]..b[3] {
                            if v.get(x, y, z) != 0 && seen.insert((x, y, z)) {
                                cells.push(IVec3::new(x, y, z));
                            }
                        }
                    }
                }
            }
        }
        let n = w.cut_cells(oid, &cells);
        let flat: Vec<u8> = cells.iter().flat_map(|c| [c.x, c.y, c.z]).flat_map(|v| v.to_le_bytes()).collect();
        if n as u64 != case["removed"].as_u64().unwrap() || fnv(&flat) != case["removedHash"].as_str().unwrap() {
            problems.push(format!("{name}: {n} cells removed against {}", case["removed"]));
        }
        w.split_cut_objects();
        let o = &w.objects[oid];
        let g = &case["parent"];
        let mode = if o.mode == Mode::Static { "STATIC" } else { "RIGID" };
        if mode != g["mode"].as_str().unwrap() {
            problems.push(format!("{name}: the object {mode} against {}", g["mode"]));
        }
        if g["velocity"].is_array() {
            let (vel, ang) = (v3(&g["velocity"]), v3(&g["angularVelocity"]));
            if (o.velocity - vel).length() > 1e-12 || (o.angular_velocity - ang).length() > 1e-12 {
                problems.push(format!("{name}: tipping {:?} {:?} against {vel:?} {ang:?}", o.velocity, o.angular_velocity));
            }
        }
        for d in bricks_differ(o, &g["bricks"]) {
            problems.push(format!("{name}: the object: {d}"));
        }
        let made: Vec<_> = w.objects.keys().filter(|k| !before.contains(k)).collect();
        let want = case["made"].as_array().unwrap();
        if made.len() != want.len() {
            problems.push(format!("{name}: {} objects made against {}", made.len(), want.len()));
            continue;
        }
        for (k, m) in made.iter().zip(want) {
            let p = &w.objects[*k];
            let mode = if p.mode == Mode::Static { "STATIC" } else { "RIGID" };
            let d = p.volume.dims;
            let rests = match p.rests_on {
                Some(RestsOn::Terrain) => Value::String("terrain".into()),
                Some(RestsOn::Object(_)) => Value::String("object".into()),
                None => Value::Null,
            };
            if mode != m["mode"].as_str().unwrap()
                || [d.x, d.y, d.z] != [0, 1, 2].map(|a| m["dims"][a].as_i64().unwrap() as i32)
                || (p.position - v3(&m["position"])).length() > 1e-9
                || p.volume.solid_count != m["count"].as_u64().unwrap()
                || rests != m["restsOn"]
            {
                problems.push(format!(
                    "{name}: made {mode} {:?} at {:?}, {} cells, on {rests} against {} {} at {} {} on {}",
                    d, p.position, p.volume.solid_count, m["mode"], m["dims"], m["position"], m["count"], m["restsOn"]
                ));
            }
            for d in bricks_differ(p, &m["bricks"]) {
                problems.push(format!("{name}: made: {d}"));
            }
        }
    }
    assert!(problems.is_empty(), "{:#?}", problems);
}
