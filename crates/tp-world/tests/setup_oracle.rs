//! A game's setup as the oracle's (`setup.ts`: `defineMaterial`, `defineLook`, `definePaint` before the scene): golden
//! `tools/oracle/dump_setup.mjs` (`tests/data/setup/`). Two matters (one from a base), a look, two paints, then `test-models` loaded on
//! that palette (`load_scene_with`): each entry from the first the setup made (its id, matter, look; its matter's density and color),
//! each look (its id and color), index for index.

use std::path::Path;

use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene_with};
use tp_voxel::Setup;

#[test]
fn a_games_setup_gives_the_oracles_palette() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/setup");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("setup.json")).unwrap()).unwrap();
    let setup: Setup = serde_json::from_value(serde_json::json!({ "items": golden["items"] })).unwrap();
    let mut palette = tp_voxel::Palette::new();
    let made = setup.run(&mut palette).unwrap();
    let want_made: Vec<u8> = golden["made"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
    assert_eq!(made, want_made, "the indices the setup's definitions gave");
    let loaded = load_scene_with("test-models", &FsAssetSource::new(scenes), palette).unwrap();
    let p = &loaded.palette;
    let mut problems = Vec::new();
    assert_eq!(p.len() as u64 - golden["first"].as_u64().unwrap(), golden["entries"].as_array().unwrap().len() as u64, "entries after the built-in ones");
    for e in golden["entries"].as_array().unwrap() {
        let i = e["index"].as_u64().unwrap() as u8;
        let Some(m) = p.material(i) else {
            problems.push(format!("entry {i} missing"));
            continue;
        };
        let matter = p.matter_of(i);
        let base = p.material(matter).unwrap();
        let color = |v: &Value| [0, 1, 2].map(|k| v[k].as_f64().unwrap());
        let same = m.id == e["id"].as_str().unwrap()
            && matter as u64 == e["matter"].as_u64().unwrap()
            && e["look"].as_u64().is_none_or(|l| p.look_of(i) as u64 == l)
            && base.density == e["density"].as_f64().unwrap()
            && base.color == color(&e["color"]);
        if !same {
            problems.push(format!("entry {i}: {} on {matter} look {} ({}, {:?}) against {e}", m.id, p.look_of(i), base.density, base.color));
        }
    }
    for l in golden["looks"].as_array().unwrap() {
        let i = l["index"].as_u64().unwrap() as u8;
        match p.look(i) {
            Some(x) if l["id"].as_str().is_none_or(|id| x.id == id) && x.color == [0, 1, 2].map(|k| l["color"][k].as_f64().unwrap()) => {}
            x => problems.push(format!("look {i}: {:?} against {l}", x.map(|x| (&x.id, x.color)))),
        }
    }
    assert!(problems.is_empty(), "{:#?}", problems);
}
