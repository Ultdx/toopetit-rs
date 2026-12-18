//! Regions of a terrain with palettes of their own (`docs/architecture/palette.md`, step 2): their entries take bytes shared by all regions and
//! kept for a matter, so a byte is one matter everywhere and each region gives it its look.

use std::path::Path;

use serde_json::json;
use tp_scene::{FsAssetSource, apply_scene_palette, load_scene};
use tp_voxel::Palette;

fn scene_with(regions: serde_json::Value) -> Option<Result<Palette, String>> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        eprintln!("the landscape's relief not found: skipped");
        return None;
    }
    let mut scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    scene.description.terrain.as_mut().unwrap().palettes = Some(serde_json::from_value(regions).unwrap());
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
fn too_many_regional_entries_are_told() {
    let many: Vec<serde_json::Value> = (0..240).map(|k| json!({ "id": format!("f{k}"), "matter": "p-grass", "look": look(0.001 * k as f64, 0.5, 0.2) })).collect();
    let Some(p) = scene_with(json!([{ "zone": "forest", "entries": many }])) else { return };
    let e = p.unwrap_err();
    assert!(e.contains("240 bytes of regions needed"), "{e}");
}
