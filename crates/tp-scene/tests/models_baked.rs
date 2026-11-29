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
    let file = Path::new("C:/Development/Projects/test-voxel-engine/examples/demo-game-snowxel/scenes/models/reindeer.vox.json.gz");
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
    // (its parts overlap where its meshes do: a cell of two parts is one cell of the whole model, as the oracle's `bricksOf` writes it;
    // the oracle counts 543 924 for 560 042 parts' cells in today's file)
    assert!(whole <= d.parts.iter().map(|p| p.count).sum::<u64>() && whole > 0, "the whole model's cells");
    let actor = serde_json::json!({ "id": "renne", "model": "reindeer", "position": [1.0, 0.0, 2.0], "boxBudget": 3 });
    let parts = tp_scene::models::actor_part_specs(&actor, "reindeer", d).unwrap();
    assert_eq!(parts.len(), d.parts.len());
    assert!(parts.iter().all(|o| o.id.starts_with("renne/") && o.physics.is_some()), "its parts' objects");
}

/// The oracle's `test-modeles` with its models from their `.glb` files, voxelised here: each model's data the oracle's (its baked
/// golden), field by field (every part's brick runs, its palette and colours, its skeleton and clips' arrays).
#[test]
fn models_voxelised_from_their_glb_are_the_oracles_data() {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let t = std::time::Instant::now();
    let loaded = load_scene("test-modeles", &FsAssetSource::new(dir)).unwrap();
    eprintln!("test-modeles loaded in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    for id in ["humain", "statue"] {
        let got = &loaded.description.model_data[id];
        let want = tp_scene::models::read_baked(&std::fs::read(format!("{DATA}/{id}.vox.json.gz")).unwrap(), id).unwrap().model;
        assert_eq!((got.cell, got.scale, got.origin, got.dims), (want.cell, want.scale, want.origin, want.dims), "{id}: its box");
        assert_eq!(got.palette, want.palette, "{id}: palette");
        assert_eq!(got.interior, want.interior, "{id}: interior");
        assert_eq!(got.parts.len(), want.parts.len(), "{id}: parts");
        for (a, b) in got.parts.iter().zip(&want.parts) {
            assert_eq!((&a.name, a.bone, a.parent, a.lo, a.dims, a.count), (&b.name, b.bone, b.parent, b.lo, b.dims, b.count), "{id}: part {}", b.name);
            let differ = a.bricks.iter().zip(&b.bricks).filter(|(x, y)| x != y).count();
            assert!(a.bricks.len() == b.bricks.len() && differ == 0, "{id}: part {}: {differ} of {} bricks differ", b.name, b.bricks.len());
        }
        assert_eq!(got.colors, want.colors, "{id}: colours");
        match (&got.skeleton, &want.skeleton) {
            (Some(a), Some(b)) => {
                assert_eq!(a.bones, b.bones, "{id}: bones");
                assert_eq!(a.base, b.base, "{id}: base");
                assert_eq!(a.clips, b.clips, "{id}: clips");
            }
            (a, b) => assert_eq!(a.is_some(), b.is_some(), "{id}: skeleton"),
        }
    }
}

/// The humanoid's part poses for its clips at times (past their end too), roots and yaws (`samplePose`), against the oracle's
/// (`humain-poses.json`): to 1e-12 (V8's sine and cosine of a yaw can differ from Rust's in their last bit).
#[test]
fn a_models_sampled_poses_are_the_oracles() {
    let data = tp_scene::models::read_baked(&std::fs::read(format!("{DATA}/humain.vox.json.gz")).unwrap(), "humain").unwrap().model;
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DATA}/humain-poses.json")).unwrap()).unwrap();
    let (mut cases, mut worst) = (0, 0.0f64);
    for c in golden["cases"].as_array().unwrap() {
        let v3 = |v: &Value| -> [f64; 3] { [0, 1, 2].map(|k| v[k].as_f64().unwrap()) };
        let poses = tp_scene::models::pose::sample_pose(
            &data,
            c["clip"].as_str(),
            c["time"].as_f64().unwrap(),
            v3(&c["position"]),
            c["yaw"].as_f64().unwrap(),
        )
        .unwrap();
        let want = c["poses"].as_array().unwrap();
        assert_eq!(poses.len(), want.len());
        for ((name, p, q), w) in poses.iter().zip(want) {
            assert_eq!(name, w["part"].as_str().unwrap());
            for k in 0..3 {
                worst = worst.max((p[k] - w["p"][k].as_f64().unwrap()).abs());
            }
            for k in 0..4 {
                worst = worst.max((q[k] - w["q"][k].as_f64().unwrap()).abs());
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 54);
    assert!(worst < 1e-12, "the poses {worst:e} from the oracle's");
    eprintln!("54 poses of 11 parts, at most {worst:e} from the oracle's");
}
