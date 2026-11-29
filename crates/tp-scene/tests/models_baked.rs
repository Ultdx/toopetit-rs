//! Models read from baked `voxel-model/1` files and written into a scene as the oracle's `resolveModels` does: `test-modeles` with its
//! two models baked by the oracle (`tests/data/models/`: its humanoid and statue as its `loadScene` voxelises them), against the oracle's
//! resolved scene (`test-modeles-resolved.json`: its palette entries and the objects of its models); and Snowxel's baked reindeer.

use std::path::Path;

use serde_json::Value;
use tp_scene::{FsAssetSource, build_scene_objects, load_scene};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/models");

#[test]
fn a_scene_with_baked_models_is_the_oracles_resolved_scene() {
    let loaded = load_scene("modeles-cuits", &FsAssetSource::new(Path::new(DATA))).unwrap();
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DATA}/test-modeles-resolved.json")).unwrap()).unwrap();
    let d = &loaded.description;

    // (its models' colours as palette entries, on their matters, their colours as the oracle wrote them)
    let mut compared = 0;
    for e in golden["palette"].as_array().unwrap() {
        let id = e["id"].as_str().unwrap();
        if !id.starts_with("humain-") && !id.starts_with("statue-") {
            continue;
        }
        let k = loaded.palette.material_index(id).unwrap_or_else(|_| panic!("palette entry {id}"));
        let matter = loaded.palette.material(loaded.palette.matter_of(k)).unwrap();
        assert_eq!(matter.id, e["matter"].as_str().unwrap(), "{id}: matter");
        let look = loaded.palette.look(loaded.palette.look_of(k)).unwrap();
        let want: Vec<f64> = e["look"]["color"].as_array().unwrap().iter().map(|c| c.as_f64().unwrap()).collect();
        assert_eq!(look.color.to_vec(), want, "{id}: colour");
        compared += 1;
    }
    assert_eq!(compared, 17 + 24, "the two models' entries");

    // (the statue made of the whole model, each actor's parts made KINEMATIC objects, as the oracle resolves them)
    let objects: Vec<&Value> = golden["objects"].as_array().unwrap().iter().collect();
    assert_eq!(objects.len(), 34);
    for g in &objects {
        let id = g["id"].as_str().unwrap();
        let o = d.objects.iter().find(|o| o.id == id).unwrap_or_else(|| panic!("object {id}"));
        let generator = o.generator.as_ref().unwrap();
        assert_eq!(generator.kind, "model", "{id}");
        assert_eq!(Value::Object(generator.params.clone()), g["generator"]["params"], "{id}: params");
        let dims: Vec<i64> = g["dims"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(o.dims.unwrap().map(i64::from).to_vec(), dims, "{id}: dims");
        assert_eq!(o.material.as_deref(), g["material"].as_str(), "{id}: material");
        assert_eq!(o.mode.map(|m| m.as_str()), g["mode"].as_str(), "{id}: mode");
        let position: Vec<f64> = g["position"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(o.position.to_vec(), position, "{id}: position");
    }

    // (built: each part's cells the oracle's count, the statue the whole model's)
    let humain = &d.model_data["humain"];
    let statue = &d.model_data["statue"];
    let built = build_scene_objects(&loaded).unwrap();
    for mut b in built {
        let Some(g) = objects.iter().find(|g| g["id"] == b.id.as_str()) else { continue };
        let params = &g["generator"]["params"];
        let want = match params["part"].as_u64() {
            Some(p) => humain.parts[p as usize].count,
            None => statue.parts.iter().map(|p| p.count).sum(),
        };
        let id = b.id.clone();
        assert_eq!(b.materialize().solid_count, want, "{id}: cells");
    }
}

#[test]
fn snowxels_baked_reindeer_reads_with_its_parts_and_skeleton() {
    // (its scene, `hameau`, wants Snowxel's own matters, defined by its setup module: not in the port)
    let file = Path::new(r"C:\Development\Projects	est-voxel-engine\examples\demo-game-snowxel\scenes\models
eindeer.vox.json.gz");
    if !file.is_file() {
        eprintln!("the oracle's Snowxel not found: skipped");
        return;
    }
    let baked = tp_scene::models::read_baked(&std::fs::read(file).unwrap(), "reindeer").unwrap();
    let d = &baked.model;
    let skeleton = d.skeleton.as_ref().expect("its skeleton");
    assert!(d.parts.len() > 3 && !skeleton.clips.is_empty(), "{} parts, {} clips", d.parts.len(), skeleton.clips.len());
    // (each part's cells decoded: as many as it says)
    for (k, p) in d.parts.iter().enumerate() {
        let n: u64 = d.bricks(Some(k)).values().map(|b| b.iter().filter(|&&c| c != 0).count() as u64).sum();
        assert_eq!(n, p.count, "part {}: cells", p.name);
    }
    let whole: u64 = d.bricks(None).values().map(|b| b.iter().filter(|&&c| c != 0).count() as u64).sum();
    assert_eq!(whole, d.parts.iter().map(|p| p.count).sum::<u64>(), "the whole model's cells");
    let actor = serde_json::json!({ "id": "renne", "model": "reindeer", "position": [1.0, 0.0, 2.0], "boxBudget": 3 });
    let parts = tp_scene::models::actor_part_specs(&actor, "reindeer", d).unwrap();
    assert_eq!(parts.len(), d.parts.len());
    assert!(parts.iter().all(|o| o.id.starts_with("renne/") && o.physics.is_some()), "its parts' objects");
}
