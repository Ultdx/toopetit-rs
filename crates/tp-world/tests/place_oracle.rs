//! `place/v1` as the oracle's (`placeObject`): golden `tools/oracle/dump_place.mjs` (`tests/data/place/`). On `dunes` (columns loaded
//! around the points): a barrel put down on the terrain; another turned, of steel, named, its room checked; the first's place again
//! (taken); a dry run (taken too); an unknown matter; a prefab too large; a barrel on the cabin's roof with a light. Each answer (placed or
//! not, its cells; the oracle's reasons are French, the port's English: compared by kind) and each object made: its pose, dimensions,
//! cells, what it rests on, its light, its bricks.

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, PartsPrefab, Prefab, load_scene};
use tp_world::object::VoxelObject;
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, PlaceLight, PlaceRequest, VoxelWorld};

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

fn bricks_of(o: &VoxelObject) -> Vec<(u32, String)> {
    let v = &o.volume;
    let mut keys: Vec<u32> = v.bricks.keys().map(|k| k.0).chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0)).collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| {
            let cells = v.brick_data(tp_voxel::BrickKey(k));
            let s = if cells[0] != 0 && cells.iter().all(|&c| c == cells[0]) { format!("u{}", cells[0]) } else { fnv(&cells[..]) };
            (k, s)
        })
        .collect()
}

#[test]
fn place_puts_down_what_the_oracle_does() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/place");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("place.json")).unwrap()).unwrap();
    let loaded = load_scene("dunes", &FsAssetSource::new(scenes)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    for p in golden["points"].as_array().unwrap() {
        let p = v3(p);
        let (x0, z0) = w.terrain.col_coords(p.x - 3.0, p.z - 3.0);
        let (x1, z1) = w.terrain.col_coords(p.x + 3.0, p.z + 3.0);
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                w.terrain.ensure_column(cx, cz, 0);
            }
        }
    }
    w.integrate_scatter();
    w.refresh_statics();
    let barrel = match loaded.description.prefabs.get("barrel") {
        Some(Prefab::Parts(p)) => p.clone(),
        _ => panic!("dunes' barrel"),
    };
    // (the oracle refuses over 256 cells an axis, the port over `PLACE_MOST`: its too large prefab four times as large)
    let mut big = golden["big"].clone();
    for p in big["parts"].as_array_mut().unwrap() {
        p["size"].as_array_mut().unwrap().iter_mut().for_each(|v| *v = (v.as_i64().unwrap() * 4).into());
    }
    let big: PartsPrefab = serde_json::from_value(big).unwrap();
    let mut problems = Vec::new();
    for (k, (c, want)) in golden["commands"].as_array().unwrap().iter().zip(golden["answers"].as_array().unwrap()).enumerate() {
        let f = |key: &str| c.get(key).and_then(Value::as_f64);
        let r = PlaceRequest {
            point: v3(&c["point"]),
            prefab: if c["prefab"] == "barrel" { barrel.clone() } else { big.clone() },
            design: None,
            material: c.get("material").and_then(Value::as_str).map(str::to_string),
            light: c.get("light").map(|l| PlaceLight { offset: v3(&l["offset"]).to_array(), color: v3(&l["color"]).to_array(), radius: l["radius"].as_f64().unwrap() }),
            yaw: f("yaw").unwrap_or(0.0),
            name: c.get("name").and_then(Value::as_str).map(str::to_string),
            object: c.get("object").and_then(Value::as_str).map(str::to_string),
            dry_run: c.get("dryRun").and_then(Value::as_bool).unwrap_or(false),
            clear: c.get("clear").and_then(Value::as_bool).unwrap_or(false),
        };
        let before: std::collections::BTreeSet<_> = w.objects.keys().collect();
        let CommandOutcome::Placed(rep) = w.apply_command(Command::Place(Box::new(r))) else { panic!("#{k}: not a place answer") };
        let a = &want["answer"];
        if rep.ok != a["ok"].as_bool().unwrap() || rep.cells != a["cells"].as_u64().unwrap() || rep.id.is_some() != a["id"].is_string() {
            problems.push(format!("#{k}: {rep:?} against {a}"));
        }
        let made: Vec<_> = w.objects.keys().filter(|x| !before.contains(x)).collect();
        let wm = want["made"].as_array().unwrap();
        if made.len() != wm.len() {
            problems.push(format!("#{k}: {} objects made against {}", made.len(), wm.len()));
            continue;
        }
        for (oid, m) in made.iter().zip(wm) {
            let o = &w.objects[*oid];
            let q = &m["rotation"];
            let rot = glam::DQuat::from_xyzw(q[0].as_f64().unwrap(), q[1].as_f64().unwrap(), q[2].as_f64().unwrap(), q[3].as_f64().unwrap());
            let label = match m["name"].as_str().unwrap() {
                "Objet" => "Object",
                n => n,
            };
            let rests = match o.rests_on {
                Some(RestsOn::Terrain) => "terrain".to_string(),
                Some(RestsOn::Object(id)) => w.objects[id].name.clone(),
                None => "none".into(),
            };
            let d = o.volume.dims;
            if (o.position - v3(&m["position"])).abs().max_element() > 1e-12
                || (o.rotation.to_array().iter().zip(rot.to_array()).any(|(a, b)| (a - b).abs() > 1e-15))
                || [d.x, d.y, d.z] != [0, 1, 2].map(|a| m["dims"][a].as_i64().unwrap() as i32)
                || o.volume.solid_count != m["count"].as_u64().unwrap()
                || o.label.as_deref() != Some(label)
                || rests != m["restsOn"].as_str().unwrap()
                || o.lights.len() != m["light"].is_object() as usize
            {
                problems.push(format!("#{k}: made {:?} {:?} {:?} {} {:?} on {rests}, lights {}, against {m}", o.position, o.rotation, d, o.volume.solid_count, o.label, o.lights.len()));
            }
            let want_bricks: Vec<(u32, String)> = m["bricks"].as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string())).collect();
            if bricks_of(o) != want_bricks {
                problems.push(format!("#{k}: its bricks differ"));
            }
        }
    }
    assert!(problems.is_empty(), "{:#?}", problems);
}
