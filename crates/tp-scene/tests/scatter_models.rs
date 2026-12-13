//! What a terrain scatters beyond prefabs and generated plants: the scene's models, objects stood on ledges; and what is wrong with a
//! rule said when the scene loads.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tp_scene::{FsAssetSource, MemoryAssetSource, SceneError, TerrainChunkJob, load_scene};

fn scenes() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")
}

/// `test-cliffs` with the statue of `test-models` and these scatter rules.
fn cliffs_with(rules: Value) -> Result<(TerrainChunkJob, i32), SceneError> {
    let read = |f: &str| -> Value { serde_json::from_str(&std::fs::read_to_string(scenes().join(f)).unwrap()).unwrap() };
    let mut scene = read("test-cliffs.json");
    scene["models"] = json!([read("test-models.json")["models"].as_array().unwrap().iter().find(|m| m["id"] == "statue").unwrap()]);
    scene["terrain"]["scatter"] = rules;
    // (its own plants' library is not in this source)
    scene.as_object_mut().unwrap().remove("imports");
    let mut source = MemoryAssetSource::new();
    source.insert_bytes("cliffs.json", scene.to_string().into_bytes());
    source.insert_bytes("models/statue.glb", std::fs::read(scenes().join("models/statue.glb")).unwrap());
    let mut s = load_scene("cliffs", &source)?;
    let mut job = TerrainChunkJob::new(s.description.terrain.take().unwrap(), s.description.seed, s.description.prefabs.clone(), s.palette.clone());
    job.warm_probe()?;
    Ok((job, 0))
}

/// A model drawn voxel by voxel grows where its rule says, its own cells at 1 cm and its reduced ones afar.
#[test]
fn a_model_is_scattered() {
    let (mut job, _) = cliffs_with(json!([{ "id": "statue", "generator": { "type": "model", "params": { "model": "statue" } }, "density": 0.05, "variants": 1 }])).unwrap();
    let found = job.instances_in([0.0, 0.0, 0.0], [4000.0, 12000.0, 4000.0]);
    assert!(found.len() > 20, "{} statues over 1 600 m²", found.len());
    let s = &found[0];
    assert_eq!(s.dims, job.spec.models.0["statue"].dims);
    let v = job.variant_volume(s.rule_index, s.seed, false).unwrap();
    let cells = v.bricks.len() + v.uniform.len();
    assert!(cells > 10, "{cells} bricks");
    let far = job.variant_cells(s.rule_index, s.seed, 8).unwrap();
    assert!(far.cells.iter().any(|&c| c != 0));
}

/// A rule whose object cannot be made stops the load, its name and its reason told.
#[test]
fn a_wrong_rule_is_told() {
    let said = |rule: Value| cliffs_with(json!([rule])).err().expect("refused").to_string();
    let e = said(json!({ "id": "pine", "generator": { "type": "model", "params": { "model": "pine" } }, "density": 0.1 }));
    assert!(e.contains("pine") && e.contains("unknown model"), "{e}");
    let e = said(json!({ "id": "rock", "generator": { "type": "superellipsoid", "params": {} }, "dims": [40, 40, 40], "material": "no-such-rock", "density": 0.1 }));
    assert!(e.contains("no-such-rock"), "{e}");
    let e = said(json!({ "id": "bush", "generator": { "type": "model", "params": { "model": "statue" } }, "density": 0.1, "ledge": { "width": 0.0, "search": 2.0 } }));
    assert!(e.contains("ledge"), "{e}");
}

/// On a ledge: the foot on matter, open air over it, flat about it, the model's x axis to the side the ground falls away.
#[test]
fn plants_stand_on_ledges() {
    let (mut job, _) = cliffs_with(json!([{
        "id": "statue", "generator": { "type": "model", "params": { "model": "statue" } }, "density": 0.3, "variants": 1,
        "ledge": { "width": 0.6, "search": 1.5, "headroom": 1.2 }
    }])).unwrap();
    let probe = job.tree_relief(0, 0, 0).unwrap();
    // (the cliffs: 6 to 22 m from the shore)
    let found = job.instances_in([700.0, 0.0, 0.0], [2200.0, 12000.0, 3000.0]);
    assert!(found.len() > 15, "{} of them", found.len());
    let (mut under, mut falls, mut seen) = (0, 0, 0);
    for s in &found {
        // (its foot: the middle of its base)
        let c = [s.p[0] + 0.5 * (s.cos * s.dims[0] as f64 + s.sin * s.dims[2] as f64), s.p[1], s.p[2] + 0.5 * (-s.sin * s.dims[0] as f64 + s.cos * s.dims[2] as f64)];
        let (x, y, z) = (c[0].floor(), c[1].round(), c[2].floor());
        assert!(probe.displaced_solid(x, y - 3.0, z), "{}: nothing under its foot ({x}, {y}, {z})", s.id);
        for up in [5.0, 40.0, 80.0] {
            assert!(!probe.displaced_solid(x, y + up, z), "{}: matter {up} cm over its foot", s.id);
        }
        under += (y + 100.0 < probe.top_at(x, z)) as i32;
        // (1.2 m to its front, against 1.2 m to its back)
        let at = |d: f64| probe.ledges_at((x + d * s.cos).floor(), (z - d * s.sin).floor(), 20, y as i32 - 400, y as i32 + 60).first().map_or(-400, |&h| h - y as i32);
        seen += 1;
        falls += (at(90.0) <= at(-90.0)) as i32;
    }
    println!("{} on ledges, {under} with rock over them, {falls} of {seen} turned to the drop", found.len());
    assert!(falls * 10 > seen * 7);
}

/// The scene's own file is read as it is.
#[test]
fn the_cliffs_load() {
    load_scene("test-cliffs", &FsAssetSource::new(scenes())).unwrap();
}

/// What it costs to stand plants on ledges (`--ignored --nocapture`).
#[test]
#[ignore]
fn ledges_cost() {
    let rules = |ledge: bool| {
        let mut r = json!([0.012, 0.022, 0.05].iter().enumerate().map(|(k, d)| json!({ "id": format!("s{k}"), "generator": { "type": "model", "params": { "model": "statue" } }, "density": d, "variants": 1 })).collect::<Vec<_>>());
        if ledge {
            r.as_array_mut().unwrap().iter_mut().for_each(|r| r["ledge"] = json!({ "width": 0.6, "search": 1.5, "headroom": 1.2 }));
        }
        r
    };
    for ledge in [false, true] {
        let (mut job, _) = cliffs_with(rules(ledge)).unwrap();
        job.instances_in([0.0, 0.0, 0.0], [1.0, 12000.0, 1.0]);
        for round in 0..2 {
            let t = std::time::Instant::now();
            let n = job.instances_in([700.0, 0.0, 0.0], [2700.0, 12000.0, 4000.0]).len();
            let mut lods = 0;
            for d in [40, 80, 160] {
                lods += job.instances_in_lod([700.0, 0.0, 0.0], [2700.0, 12000.0, 4000.0], d, false).len();
            }
            println!("ledge {ledge}, round {round}: {n} and {lods} in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            // (as the world beside its renderer: another job of the same scene)
            let mut other = TerrainChunkJob::new(job.spec.clone(), job.seed, job.prefabs.clone(), job.palette.clone());
            let t = std::time::Instant::now();
            let m = other.instances_in([700.0, 0.0, 0.0], [2700.0, 12000.0, 4000.0]).len();
            println!("  another job of the scene: {m} in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(n, m);
        }
    }
}
