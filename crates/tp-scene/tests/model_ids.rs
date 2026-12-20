//! Model names are keys, shared by scene references, the baker and private palettes.
use serde_json::{Value, json};
use tp_scene::models::bake::{bake, parse_bake_args};
use tp_scene::models::{read_baked, read_scene_model};
use tp_scene::{MemoryAssetSource, build_scene_objects, load_scene};
use tp_voxel::Palette;

fn source(models: Value) -> MemoryAssetSource {
    let mut files = MemoryAssetSource::new();
    files.insert_text(
        "sample.json",
        json!({
            "format": "voxel-scene/1", "seed": 1, "objects": [], "models": models
        })
        .to_string(),
    );
    files
}

#[test]
fn model_ids_use_the_same_grammar_at_bake_and_load() {
    let palette = Palette::new();
    let accepts = |id: &str| {
        parse_bake_args(&["unit.glb".to_string(), format!("--id={id}")], &palette).is_ok()
    };
    for id in ["unit", "unit-2", "unit_2", "2_a-b", "a__b_"] {
        assert!(accepts(id));
        let assets = source(json!([{"id":id, "url":"missing.fbx"}]));
        assert!(read_scene_model("sample", id, &assets).unwrap().is_none());
    }
    for id in [
        "",
        "_unit",
        "-unit",
        "Unit",
        "u nit",
        "u+nit",
        "u.nit",
        "u:nit",
        "u/nit",
        "u\\nit",
        "../unit",
        "a\u{ff3f}b",
    ] {
        assert!(!accepts(id), "{id}");
        let assets = source(json!([{"id":id, "url":"missing.fbx"}]));
        assert!(read_scene_model("sample", id, &assets).is_err(), "{id}");
    }
}

#[test]
fn duplicate_models_and_unsafe_paths_are_rejected_before_fetching_assets() {
    let id = "field_unit";
    let files = source(json!([
        {"id":id, "url":"optional.fbx"},
        {"id":id, "baked":"models/field_unit.vox.json.gz"}
    ]));
    assert!(
        load_scene("sample", &files)
            .err()
            .unwrap()
            .to_string()
            .contains("repeated id")
    );
    assert!(
        read_scene_model("sample", id, &files)
            .unwrap_err()
            .to_string()
            .contains("repeated id")
    );
    for spec in [
        json!({"id":id,"baked":"models/../field_unit.json"}),
        json!({"id":id,"baked":"/field_unit.json.gz"}),
        json!({"id":id,"url":"models/../field_unit.fbx"}),
        json!({"id":id,"url":"models\\field_unit.glb"}),
    ] {
        let files = source(json!([spec]));
        let error = read_scene_model("sample", id, &files).unwrap_err();
        assert!(error.to_string().contains("invalid ."), "{error}");
    }
}

#[test]
fn bake_and_load_keep_hyphen_and_underscore_models_and_paints_distinct() {
    let args = [
        "humanoid.glb",
        "--id=field_unit",
        "--cell=0.02",
        "--colors=4",
    ]
    .map(String::from);
    let parsed = parse_bake_args(&args, &Palette::new()).unwrap();
    let mesh = include_bytes!("../../../scenes/models/humanoid.glb");
    let baked = bake(&parsed, &mut |_| Ok(mesh.to_vec()), &|| 0.).unwrap();
    let data = read_baked(&baked.bytes, "field_unit").unwrap().model;
    assert_eq!(data.palette[0], "field_unit-c0");
    let path = "models/field_unit.vox.json.gz";
    for (private, shared) in [("field_unit", "field-unit"), ("field-unit", "field_unit")] {
        let mut files = MemoryAssetSource::new();
        files.insert_bytes(path, baked.bytes.clone());
        files.insert_text(
            "sample.json",
            json!({
                "format":"voxel-scene/1", "seed":1,
                "models":[
                    {"id":shared, "baked":path},
                    {"id":private, "baked":path, "palette":[
                        {"id":"field_unit-c0","matter":"wood","look":{"color":[0.2,0.3,0.4]}}
                    ]}
                ],
                "objects":[{"id":"sample","mode":"STATIC","position":[0,0,0],"model":shared}],
                "actors":[{"id":"walker","position":[3,0,0],"model":private}]
            })
            .to_string(),
        );
        let scene = load_scene("sample", &files).unwrap();
        let desc = &scene.description;
        assert_eq!(desc.model_data.len(), 2);
        for id in [private, shared] {
            assert_eq!(desc.model_data[id].id, id);
            let one = read_scene_model("sample", id, &files).unwrap().unwrap();
            assert_eq!(one.id, id);
            assert_eq!(one.own, id == private);
            assert_eq!(one.data.palette, data.palette);
        }
        let built = build_scene_objects(&scene).unwrap();
        assert!(built.len() > 1);
        assert!(built.iter().any(|o| o.id == "sample" && o.paint.is_none()));
        assert!(
            built
                .iter()
                .any(|o| o.id.starts_with("walker/") && o.paint.is_some())
        );
        let mut restored = Palette::new();
        restored.apply_state(&scene.palette.state()).unwrap();
        for p in [&scene.palette, &restored] {
            let colour = &data.palette[0];
            let common = p.world_entry(colour).unwrap();
            let wood = p.world_entry("wood").unwrap();
            assert_ne!(common, wood);
            assert_eq!(p.model_entries(shared, &data.palette).unwrap()[1], common);
            assert_eq!(p.model_entries(private, &data.palette).unwrap()[1], wood);
            assert_eq!(
                p.own_colour(&format!("{private}:{colour}")).unwrap().matter,
                wood
            );
            assert!(p.own_of(shared).is_none());
        }
    }
}
