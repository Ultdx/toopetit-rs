//! A world's public queries as the oracle's (`queries.ts`, `WorldQueries` of the authority): golden `tools/oracle/dump_queries.mjs`
//! (`tests/data/queries/`). `dunes` built without physics, its columns loaded around nine of its objects (rigid barrels and rocks, the
//! furnished cabin, the fence, a tree): rays with each filter, free boxes, a barrel's shape put down, upright capsules free and swept, the
//! ground under points, a place to appear; a column marked on its way answers PENDING (and its relief with `relief`).

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, Prefab, load_scene};
use tp_world::{Pending, QueryFilter, QueryHit, SpawnOptions, VoxelWorld, WorldQueries};

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

fn filter(v: &Value) -> QueryFilter {
    let strings = |k: &str| v.get(k).and_then(Value::as_array).map_or(Vec::new(), |a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect());
    QueryFilter {
        terrain: v.get("terrain").and_then(Value::as_bool),
        statics: v.get("statics").and_then(Value::as_bool),
        bodies: v.get("bodies").and_then(Value::as_bool),
        matters: strings("matters"),
        ignore: strings("ignore"),
        relief: v.get("relief").and_then(Value::as_bool).unwrap_or(false),
        ..Default::default()
    }
}

/// A hit against the oracle's: its numbers within 1e-9, its object, matter and column the same.
fn hit_differs(h: &QueryHit, w: &Value) -> Option<String> {
    let close = |a: DVec3, b: DVec3| (a - b).abs().max_element() <= 1e-9;
    let col = w.get("column").and_then(Value::as_str);
    let same = (h.t - w["t"].as_f64().unwrap()).abs() <= 1e-9
        && close(h.point, v3(&w["point"]))
        && close(h.normal, v3(&w["normal"]))
        && h.object.as_deref() == w["object"].as_str()
        && h.matter as u64 == w["matter"].as_u64().unwrap()
        && h.column.as_deref() == col
        && h.relief == w.get("relief").is_some_and(|r| r == true);
    (!same).then(|| format!("t {} at {:?} n {:?} {:?} m {} col {:?} relief {}", h.t, h.point, h.normal, h.object, h.matter, h.column, h.relief))
}

fn answer_hit(a: Result<Option<QueryHit>, Pending>, w: &Value) -> Option<String> {
    match (a, w) {
        (Err(Pending), Value::String(s)) if s == "pending" => None,
        (Ok(None), Value::Null) => None,
        (Ok(Some(h)), Value::Object(_)) => hit_differs(&h, w),
        (a, _) => Some(format!("{a:?}")),
    }
}

fn answer_bool(a: Result<bool, Pending>, w: &Value) -> Option<String> {
    match (a, w) {
        (Err(Pending), Value::String(s)) if s == "pending" => None,
        (Ok(b), Value::Bool(x)) if b == *x => None,
        (a, _) => Some(format!("{a:?}")),
    }
}

#[test]
fn queries_answer_as_the_oracles() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/queries");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("queries.json")).unwrap()).unwrap();
    let loaded = load_scene(golden["scene"].as_str().unwrap(), &FsAssetSource::new(scenes)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // (the columns within 3 m of each point the oracle streamed around, and their scattered objects)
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
    let pend = &golden["pending"];
    let pending = (pend[0].as_i64().unwrap() as i32, pend[1].as_i64().unwrap() as i32);
    let pending_from = golden["pendingFrom"].as_u64().unwrap() as usize;
    let barrel = match loaded.description.prefabs.get("barrel") {
        Some(Prefab::Parts(p)) => p.clone(),
        _ => panic!("dunes' barrel: a parts prefab"),
    };
    let mut problems: Vec<String> = Vec::new();
    let mut counts = [0usize; 2];
    let queries = golden["queries"].as_array().unwrap();
    let mut q = WorldQueries::new(&w);
    for (i, query) in queries.iter().enumerate() {
        // (the column marked on its way from query `pendingFrom` on, as the dump marks it)
        if i == pending_from {
            drop(q);
            w.terrain.pending_marks.insert(pending);
            q = WorldQueries::new(&w);
        }
        let a = &query["args"];
        let want = &query["answer"];
        let kind = query["kind"].as_str().unwrap();
        let bad = match kind {
            "ray" => answer_hit(q.ray(v3(&a[0]), v3(&a[1]), a[2].as_f64().unwrap(), &filter(&a[3])), want),
            "boxFree" => answer_bool(q.box_free(v3(&a[0]), v3(&a[1]), &filter(&a[2])), want),
            "shapeFree" => answer_bool(q.shape_free(&barrel, v3(&a[1]), a[2].as_f64().unwrap(), &filter(&a[3])).unwrap(), want),
            "capsuleFree" => answer_bool(q.capsule_free(v3(&a[0]), a[1].as_f64().unwrap(), a[2].as_f64().unwrap(), &filter(&a[3])), want),
            "sweepCapsule" => answer_hit(
                q.sweep_capsule(v3(&a[0]), a[1].as_f64().unwrap(), a[2].as_f64().unwrap(), v3(&a[3]), a[4].as_f64().unwrap(), &filter(&a[5])),
                want,
            ),
            "groundAt" => {
                let o = &a[2];
                let f = filter(o);
                let from = o.get("from").and_then(Value::as_f64);
                let above = o.get("above").and_then(Value::as_f64).unwrap_or(3.0);
                let below = o.get("below").and_then(Value::as_f64).unwrap_or(20.0);
                answer_hit(q.ground_at(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), from, above, below, &f), want)
            }
            "findSpawn" => {
                let o = &a[1];
                let d = SpawnOptions::default();
                let g = |k: &str, v: f64| o.get(k).and_then(Value::as_f64).unwrap_or(v);
                let opts = SpawnOptions {
                    radius: g("radius", d.radius),
                    height: g("height", d.height),
                    reach: g("reach", d.reach),
                    step: g("step", d.step),
                    above: g("above", d.above),
                    below: g("below", d.below),
                    slope: g("slope", d.slope),
                };
                match (q.find_spawn(v3(&a[0]), &opts), want) {
                    (Err(Pending), Value::String(s)) if s == "pending" => None,
                    (Ok(None), Value::Null) => None,
                    (Ok(Some(p)), Value::Array(_)) if (p - v3(want)).abs().max_element() <= 1e-9 => None,
                    (r, _) => Some(format!("{r:?}")),
                }
            }
            k => panic!("unknown query {k}"),
        };
        counts[bad.is_some() as usize] += 1;
        if let Some(b) = bad {
            if problems.len() < 40 {
                problems.push(format!("#{i} {kind} {}: the port's {b}, the oracle's {want}", a));
            }
        }
    }
    eprintln!("queries: {} as the oracle's, {} differ", counts[0], counts[1]);
    assert!(problems.is_empty(), "{} differ:\n{:#?}", counts[1], problems);
}
