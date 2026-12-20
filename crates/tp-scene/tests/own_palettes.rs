//! The models' own palettes (`tp_scene::models::own`, `docs/architecture/palette.md`): which models of a scene have one, that a scene that fits
//! is what it was, and that a model shows the same colours whichever palette they are in.

use std::path::Path;

use serde_json::{Value, json};
use tp_math::IVec3;
use tp_scene::{AssetSource, FsAssetSource, LoadedScene, SceneError, build_scene_objects, load_scene};
use tp_voxel::OwnLook;

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// The repository's scenes, one of them (`as`) made from `test-cloth` by `change`.
struct With(FsAssetSource, Value);

impl AssetSource for With {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "as.json" { Ok(self.1.to_string()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

fn changed(change: impl FnOnce(&mut Value)) -> Result<LoadedScene, SceneError> {
    let files = FsAssetSource::new(Path::new(SCENES));
    let mut scene: Value = serde_json::from_str(&files.read_text("test-cloth.json").unwrap()).unwrap();
    change(&mut scene);
    load_scene("as", &With(files, scene))
}

/// `n` entries of a scene's own.
fn paints(n: usize) -> Value {
    (0..n).map(|k| json!({ "id": format!("own-{k}"), "matter": "stone", "look": { "color": [0.004 * k as f64, 0.3, 0.3] } })).collect()
}

#[test]
fn imported_models_with_the_same_colour_names_are_independent_in_both_orders() {
    for reverse in [false, true] {
        let scene = changed(|s| {
            let one = json!({"id": "dressed", "baked": "models/dressed.vox.json.gz", "matter": "wood"});
            let two = json!({"id": "armour", "baked": "models/dressed.vox.json.gz", "matter": "steel"});
            s["models"] = if reverse { json!([two, one]) } else { json!([one, two]) };
        }).unwrap();
        for (model, expected) in [("dressed", "wood"), ("armour", "steel")] {
            let data = &scene.description.model_data[model];
            let mut palette = scene.palette.clone();
            let id = format!("{model}:{}", data.palette[0]);
            palette.define_paint(tp_voxel::MaterialRef::Id("soil"), tp_voxel::LookSpec::Index(2), Some(&id)).unwrap();
            let map = palette.model_entries(model, &data.palette).unwrap();
            assert_eq!(map[1], palette.world_entry(expected).unwrap());
            assert_ne!(Some(map[1]), palette.world_entry(&id));
            tp_scene::models::ModelGenerator::from_palette(data.clone(), None, &palette).unwrap();
        }
    }
}

#[test]
fn a_scene_that_fits_keeps_its_models_colours_in_its_palette() {
    let plain = changed(|_| {}).unwrap();
    assert!(plain.palette.own().is_empty() && plain.description.own_palettes.is_empty());
    // (179 entries and the model's 21: 200)
    let most = changed(|s| s["palette"] = paints(179)).unwrap();
    assert!(most.palette.own().is_empty());
    assert_eq!(most.palette.len(), 37 + 200);
    assert_eq!(most.palette.material(most.palette.material_index("dressed-c3").unwrap()).unwrap().id, "dressed-c3");
    assert!(build_scene_objects(&most).unwrap().iter().all(|o| o.paint.is_none()));
    // (one more: the model has its own, the scene its 180; and all of 200)
    for n in [180, 200] {
        let more = changed(|s| s["palette"] = paints(n)).unwrap();
        assert_eq!((more.palette.len(), more.palette.looks().len()), (37 + n, 37 + n));
        assert_eq!(more.palette.own().len(), 1);
        assert_eq!(more.palette.own()[0].entries.len(), 21);
        let plastic = more.palette.material_index("plastic").unwrap();
        assert_eq!(more.palette.material_index("dressed-c3").unwrap(), plastic);
        assert_eq!(more.palette.material_index("dressed:dressed-c3").unwrap(), plastic);
    }
    assert!(changed(|s| s["palette"] = paints(201)).is_err());
    // (its colours all named by the scene: entries of the scene's, whatever their number; some of them: those alone)
    let colours: Vec<Value> = (0..16).map(|k| json!({ "id": format!("dressed-c{k}"), "matter": "wood", "look": { "color": [0.1, 0.2, 0.3] } })).collect();
    let some = changed(|s| {
        let mut list = paints(184).as_array().unwrap().clone();
        list.extend(colours);
        s["palette"] = Value::Array(list);
    })
    .unwrap();
    let own = some.palette.own_of("dressed").unwrap();
    let entry = some.palette.material_index("dressed-c3").unwrap();
    assert_eq!(some.palette.material(entry).unwrap().id, "dressed-c3");
    assert_eq!((own.entries[3].matter, &own.entries[3].look), (entry, &OwnLook::World(some.palette.look_of(entry))));
    assert!(matches!(&own.entries[17].look, OwnLook::Own(_)));
}

#[test]
fn repeated_model_overrides_must_agree() {
    let entry = json!({ "id": "dressed-c3", "matter": "cloth", "look": { "color": [1.0, 0.0, 0.0] } });
    let once = changed(|s| s["models"][0]["palette"] = json!([entry])).unwrap();
    let twice = changed(|s| s["models"][0]["palette"] = json!([entry, entry])).unwrap();
    assert_eq!(once.palette.state(), twice.palette.state());
    let mut different = entry.clone();
    different["look"]["color"][2] = json!(1.0);
    let error = changed(|s| s["models"][0]["palette"] = json!([entry, different])).err().unwrap();
    assert!(error.to_string().contains("defined differently twice"));
}

#[test]
fn a_model_shows_the_same_whichever_palette_its_colours_are_in() {
    let (a, b) = (changed(|_| {}).unwrap(), changed(|s| s["models"][0]["palette"] = json!([])).unwrap());
    assert_eq!(b.palette.own().len(), 1);
    assert_eq!(b.palette.len(), 37, "nothing of the world's palette");
    let (mut of_a, mut of_b) = (build_scene_objects(&a).unwrap(), build_scene_objects(&b).unwrap());
    assert_eq!(of_a.len(), of_b.len());
    let mut cells = 0u64;
    for (x, y) in of_a.iter_mut().zip(&mut of_b) {
        let (va, vb) = (x.materialize().clone(), y.materialize().clone());
        assert_eq!((x.id.as_str(), va.solid_count), (y.id.as_str(), vb.solid_count));
        let drawn = tp_voxel::painted(&vb, &b.palette);
        assert_eq!(drawn.is_some(), x.id != "ground");
        va.each(|i, j, k, m| {
            let n = vb.get(i, j, k);
            // (the same matter, an entry of the world's; the same look)
            assert_eq!(a.palette.material(a.palette.matter_of(m)).unwrap().id, b.palette.material(n).unwrap().id);
            let c = IVec3::new(i, j, k);
            let (shown, want) = (b.palette.look_at(&vb, c).unwrap(), a.palette.look_at(&va, c).unwrap());
            assert!(shown.same_appearance(want), "{} {c}: {shown:?}, {want:?}", x.id);
            cells += 1;
        });
    }
    assert!(cells > 80_000, "{cells}");
}

#[test]
fn what_a_model_may_not_ask_is_refused() {
    let told = |r: Result<LoadedScene, SceneError>| r.err().map(|e| e.to_string()).unwrap_or_default();
    let look = json!({ "color": [1.0, 0.0, 0.0] });
    let unknown = told(changed(|s| s["models"][0]["palette"] = json!([{ "id": "dressed-c99", "matter": "cloth", "look": look }])));
    assert!(unknown.contains("no colour 'dressed-c99'"), "{unknown}");
    let matter = told(changed(|s| s["models"][0]["palette"] = json!([{ "id": "dressed-c3", "matter": "velvet", "look": look }])));
    assert!(matter.contains("model dressed") && matter.contains("velvet"), "{matter}");
    let layers = json!({ "color": [1.0, 0.0, 0.0], "layers": [{ "noise": "cells", "scale": 0.0 }] });
    let wrong = told(changed(|s| s["models"][0]["palette"] = json!([{ "id": "dressed-c3", "matter": "cloth", "look": layers }])));
    assert!(wrong.contains("model dressed"), "{wrong}");
    // (made by a prefab, as what the terrain scatters: its cells are the terrain's)
    let stamped = told(changed(|s| {
        s["models"][0]["palette"] = json!([]);
        s["prefabs"] = json!({ "guard": { "generator": { "type": "model", "params": { "model": "dressed" } }, "size": [100, 180, 60] } });
    }));
    assert!(stamped.contains("takes the scene's"), "{stamped}");
    let counted = changed(|s| {
        s["palette"] = paints(179);
        s["prefabs"] = json!({ "guard": { "generator": { "type": "model", "params": { "model": "dressed" } }, "size": [100, 180, 60] } });
    });
    assert!(counted.unwrap().palette.own().is_empty());
    let full = told(changed(|s| {
        s["palette"] = paints(180);
        s["prefabs"] = json!({ "guard": { "generator": { "type": "model", "params": { "model": "dressed" } }, "size": [100, 180, 60] } });
    }));
    assert!(full.contains("at most 200 entries"), "{full}");
}

#[test]
fn eleven_models_beside_a_full_palette() {
    let s = load_scene("test-palettes", &FsAssetSource::new(Path::new(SCENES))).unwrap();
    assert_eq!((s.palette.len(), s.palette.own().len()), (237, 11));
    let colours: usize = s.palette.own().iter().map(|o| o.entries.len()).sum();
    assert_eq!(colours, 9 * 21 + 17 + 24);
    // (one file, nine outfits: each its own)
    let of = |m: &str| match &s.palette.own_colour(&format!("{m}:dressed-c6")).unwrap().look {
        OwnLook::Own(l) => l.color,
        OwnLook::World(_) => panic!(),
    };
    assert_ne!(of("crimson"), of("forest"));
    let steel = s.palette.material_index("knight:dressed-c6").unwrap();
    assert_eq!(s.palette.material(steel).unwrap().id, "steel");
}
