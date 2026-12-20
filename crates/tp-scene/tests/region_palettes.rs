//! Regions of a terrain with palettes of their own (`docs/architecture/palette.md`, step 2): their entries take bytes shared by all regions and
//! kept for a matter, so a byte is one matter everywhere and each region gives it its look.

use std::path::Path;

use serde_json::json;
use tp_scene::{FsAssetSource, apply_scene_palette, load_scene};
use tp_voxel::Palette;

fn scene_with(regions: serde_json::Value) -> Option<Result<Palette, String>> {
    scene_pinned(regions, None, false)
}

/// (`common`: one more entry of the scene's own, after the others; `pinned`: the regions' bytes the scene gives)
fn scene_pinned(regions: serde_json::Value, pinned: Option<serde_json::Value>, common: bool) -> Option<Result<Palette, String>> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        eprintln!("the landscape's relief not found: skipped");
        return None;
    }
    let mut scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    scene.description.terrain.as_mut().unwrap().palettes = Some(serde_json::from_value(regions).unwrap());
    scene.description.terrain.as_mut().unwrap().region_bytes = pinned.map(|p| serde_json::from_value(p).unwrap());
    if common {
        let more = json!({ "id": "p-added", "matter": "stone", "look": look(0.4, 0.4, 0.45) });
        scene.description.palette.as_mut().unwrap().push(serde_json::from_value(more).unwrap());
    }
    let mut p = Palette::new();
    Some(apply_scene_palette(&scene.description, &mut p).map(|()| p).map_err(|e| e.to_string()))
}

fn look(r: f64, g: f64, b: f64) -> serde_json::Value {
    json!({ "color": [r, g, b] })
}

#[test]
fn a_regions_entries_share_bytes_by_matter_and_keep_their_looks() {
    let regions = json!([
        { "zone": "forest", "entries": [
            { "id": "forest-moss", "matter": "p-grass", "look": look(0.2, 0.5, 0.2) },
            { "id": "forest-fern", "matter": "p-grass", "look": look(0.1, 0.4, 0.1) },
            { "id": "forest-bark", "matter": "p-bark", "look": look(0.3, 0.2, 0.1) },
            { "id": "forest-glow", "matter": "p-grass", "look": { "color": [0.9, 0.9, 0.5], "emission": [1.0, 1.0, 0.5] } }
        ] },
        { "zone": "b-dry", "entries": [
            { "id": "dry-tuft", "matter": "p-grass", "look": look(0.6, 0.5, 0.2) },
            { "id": "dry-bark", "matter": "p-bark", "look": look(0.5, 0.4, 0.3) },
            { "id": "dry-bark-pale", "matter": "p-bark", "look": look(0.7, 0.6, 0.5) }
        ] }
    ]);
    let Some(p) = scene_with(regions) else { return };
    let p = p.unwrap();
    let at = |id: &str| p.material_index(id).unwrap_or_else(|e| panic!("{id}: {e}"));
    // (the first entry on a matter in either region, the same byte; the second its own; a glowing one apart)
    assert_eq!(at("forest-moss"), at("dry-tuft"));
    assert_eq!(at("forest-bark"), at("dry-bark"));
    assert_ne!(at("forest-fern"), at("forest-moss"));
    assert_ne!(at("dry-bark-pale"), at("dry-bark"));
    assert_ne!(at("forest-glow"), at("forest-fern"));
    // (each byte one matter, the one its entries are painted on)
    for (id, on) in [("forest-moss", "p-grass"), ("forest-fern", "p-grass"), ("dry-bark-pale", "p-bark"), ("forest-glow", "p-grass")] {
        assert_eq!(p.matter_of(at(id)), p.matter_of(at(on)), "{id}");
    }
    // (5 bytes in all: two of grass, two of bark, a glowing one)
    let regional = p.materials().iter().filter(|m| m.id.contains('~')).count();
    assert_eq!(regional, 5, "{:?}", p.materials().iter().map(|m| m.id.as_str()).collect::<Vec<_>>());
    // (each region shows its own look on the bytes it uses)
    for (zone, id, colour) in [("forest", "forest-moss", [0.2, 0.5, 0.2]), ("b-dry", "dry-tuft", [0.6, 0.5, 0.2])] {
        let own = p.own_of(&format!("region:{zone}")).expect("its palette");
        let e = own.by_cell()[usize::from(at(id))].expect("its look at that byte");
        let tp_voxel::OwnLook::Own(l) = &e.look else { panic!("{zone}: a look of its own") };
        assert!(l.color.iter().zip(colour).all(|(a, b)| (f64::from(*a) - b).abs() < 0.01), "{zone}: {:?}", l.color);
    }
}

#[test]
fn live_material_preserves_pinned_region_and_private_rows() {
    use tp_voxel::{MaterialDraft, OwnPalette};
    let regions = json!([{ "zone": "forest", "entries": [
        { "id": "bed", "matter": "stone", "look": look(0.35, 0.65, 0.41) }
    ] }]);
    let Some(p) = scene_pinned(regions, Some(json!({"stone~0": 255})), false) else { return };
    let mut p = p.unwrap();
    let mut owner = OwnPalette::new("plate", vec![p.entry_as_own(2)]);
    owner.cells = vec![254];
    p.put_own(owner).unwrap();
    let mut replica = p.clone();
    let pinned = p.material(255).unwrap().clone();
    let row = p.define_terrain_material(MaterialDraft {
        id: "marl".into(), base: Some("stone".into()), density: Some(1730.0), ..Default::default()
    }).unwrap();
    assert!(row < 254);
    assert_eq!(p.matter_of(row), row);
    assert_eq!(p.material(row).unwrap().density, 1730.0);
    assert_eq!(p.material(255), Some(&pinned));
    assert_eq!(p.material_index("bed").unwrap(), 255);
    assert_eq!(p.own_of("plate").unwrap().cells, [254]);
    replica.apply_state(&p.state()).unwrap();
    assert_eq!(replica.state(), p.state());
}

#[test]
fn too_many_regional_entries_are_told() {
    let many: Vec<serde_json::Value> = (0..240).map(|k| json!({ "id": format!("f{k}"), "matter": "p-grass", "look": look(0.001 * k as f64, 0.5, 0.2) })).collect();
    let Some(p) = scene_with(json!([{ "zone": "forest", "entries": many }])) else { return };
    let e = p.unwrap_err();
    assert!(e.contains("240 bytes of regions needed"), "{e}");
}

/// A save reads a cell's matter by its byte: the regions' bytes the scene gives stay where they are when an entry of its own is added before
/// them, or a regional one (the game's, 18/12).
#[test]
fn the_regions_bytes_a_scene_gives_stay_when_entries_are_added() {
    let entries = |more: bool| {
        let mut forest = vec![
            json!({ "id": "forest-moss", "matter": "p-grass", "look": look(0.2, 0.5, 0.2) }),
            json!({ "id": "forest-bark", "matter": "p-bark", "look": look(0.3, 0.2, 0.1) }),
            json!({ "id": "forest-glow", "matter": "p-grass", "look": { "color": [0.9, 0.9, 0.5], "emission": [1.0, 1.0, 0.5] } }),
        ];
        if more {
            forest.push(json!({ "id": "forest-fern", "matter": "p-grass", "look": look(0.1, 0.4, 0.1) }));
        }
        json!([
            { "zone": "forest", "entries": forest },
            { "zone": "b-dry", "entries": [{ "id": "dry-tuft", "matter": "p-grass", "look": look(0.6, 0.5, 0.2) }] }
        ])
    };
    // (the names of the bytes the regions need, from a scene that gives none)
    let Some(p) = scene_with(entries(false)) else { return };
    let p = p.unwrap();
    let names: Vec<String> = p.materials().iter().filter(|m| m.id.contains('~')).map(|m| m.id.clone()).collect();
    assert_eq!(names.len(), 3, "{names:?}");
    let pinned: serde_json::Map<String, serde_json::Value> = names.iter().enumerate().map(|(i, n)| (n.clone(), json!(250 - i))).collect();
    let bytes = |p: &Palette| ["forest-moss", "forest-bark", "forest-glow", "dry-tuft"].map(|id| p.material_index(id).unwrap());
    let given = scene_pinned(entries(false), Some(json!(pinned)), false).unwrap().unwrap();
    let at = bytes(&given);
    // (grass, bark, glowing grass: in the order the regions need them)
    assert_eq!(at, [250, 249, 248, 250], "{names:?}");
    // (an entry of the scene's own added: no regional byte moves, nor its matter)
    let added = scene_pinned(entries(false), Some(json!(pinned)), true).unwrap().unwrap();
    assert!(added.material_index("p-added").unwrap() < 248);
    assert_eq!(bytes(&added), at);
    for b in at {
        assert_eq!(added.material(added.matter_of(b)).map(|m| &m.id), given.material(given.matter_of(b)).map(|m| &m.id));
    }
    // (a regional entry added on a matter it had: its new byte is asked for by name, then taken; the others stay)
    let err = scene_pinned(entries(true), Some(json!(pinned)), true).unwrap().unwrap_err();
    assert!(err.contains("no byte for") && err.contains("~1") && err.contains("the next: 251"), "{err}");
    let mut more = pinned.clone();
    let fern = err.split("no byte for ").nth(1).unwrap().split(':').next().unwrap().to_string();
    more.insert(fern, json!(251));
    let grown = scene_pinned(entries(true), Some(json!(more)), true).unwrap().unwrap();
    assert_eq!(bytes(&grown), at);
    assert_eq!(grown.material_index("forest-fern").unwrap(), 251);
    // (a byte the scene gives that its regions need no more keeps its matter)
    let fewer = scene_pinned(entries(false), Some(json!(more)), true).unwrap().unwrap();
    assert_eq!(fewer.matter_of(251), grown.matter_of(251));
    assert_eq!(bytes(&fewer), at);
}
