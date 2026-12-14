//! What a scene may ask of its matters seen close (`docs/architecture/matters.md`): read as it is written, a load stopped by what it may not say.

use serde_json::{Value, json};
use tp_scene::{FsAssetSource, MemoryAssetSource, list_scenes, load_scene};

/// The smallest scene, with that look, that environment and that sea.
fn loaded(look: Value, environment: Value, sea: Value) -> Result<tp_scene::LoadedScene, String> {
    let scene = json!({
        "format": "voxel-scene/1", "seed": 1, "environment": environment, "water": {"sea": sea},
        "palette": [{"id": "m", "matter": "stone", "look": look}],
        "objects": [{"id": "box", "name": "Box", "material": "m", "dims": [4, 4, 4], "position": [0, 0, 0], "generator": {"type": "solid"}}]
    });
    let mut files = MemoryAssetSource::new();
    files.insert_text("m.json", scene.to_string());
    load_scene("m", &files).map_err(|e| e.to_string())
}

#[test]
fn a_scene_asks_for_them() {
    let look = json!({"id": "m", "color": [0.5, 0.5, 0.5], "translucency": 0.5, "wear": {"edges": 0.4}, "grain": {"size": 0.01}, "cut": {"blocks": 0.6}});
    let s = loaded(look, json!({}), json!({"level": 0, "wet": {"height": 1.5}})).unwrap();
    let l = s.palette.looks().iter().find(|l| l.id == "m").unwrap();
    assert_eq!((l.translucency, l.wear.unwrap().edges, l.grain.unwrap().size, l.cut.unwrap().blocks), (Some(0.5), Some(0.4), 0.01, Some(0.6)));
    let wet = s.description.water.as_ref().unwrap().sea.as_ref().unwrap().wet.clone().unwrap();
    assert_eq!((wet.height, wet.strength), (Some(1.5), None));
}

#[test]
fn a_wrong_value_stops_the_load_with_its_name() {
    let plain = || json!({"color": [0.5, 0.5, 0.5]});
    let sea = || json!({"level": 0});
    for (look, env, sea, says) in [
        (json!({"color": [0.5, 0.5, 0.5], "translucency": 2}), json!({}), sea(), "translucency"),
        (json!({"color": [0.5, 0.5, 0.5], "wear": {"hollows": -1}}), json!({}), sea(), "wear.hollows"),
        (json!({"color": [0.5, 0.5, 0.5], "grain": {"size": 0.5}}), json!({}), sea(), "grain.size"),
        (json!({"color": [0.5, 0.5, 0.5], "cut": {"blocks": 3}}), json!({}), sea(), "cut.blocks"),
        (plain(), json!({}), json!({"level": 0, "wet": {"height": 0}}), "wet.height"),
        (plain(), json!({}), json!({"level": 0, "wet": {"strength": 2}}), "wet.strength"),
        (plain(), json!({}), json!({"level": 0, "wet": {"hight": 1}}), "hight"),
    ] {
        match loaded(look, env, sea) {
            Ok(_) => panic!("{says}: accepted"),
            Err(e) => assert!(e.contains(says), "{says}: {e}"),
        }
    }
}

#[test]
fn the_repositorys_other_scenes_ask_for_none() {
    let dir = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    for s in list_scenes(&dir).unwrap() {
        let Ok(text) = std::fs::read_to_string(format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/{}.json"), s.id)) else { continue };
        let d: Value = serde_json::from_str(&text).unwrap();
        let asked = !d["water"]["sea"]["wet"].is_null() || text.contains("\"translucency\"") && !text.contains("\"foliage\": {") && !text.contains("\"grass\": {");
        assert!(!asked || s.id == "test-matters", "{}", s.id);
    }
}
