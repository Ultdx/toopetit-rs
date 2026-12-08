//! The world's structure as the oracle's (the physics port plan's B2, `scene.ts:615`, `:660`): the objects a scene flags
//! `structure: true` bear themselves, and only those; a lattice is never calibrated outside a regional object; the scene's
//! `world.structure` over the oracle's settings (strength × 0.12, margin 1.5, waves of 512 cells). Skipped without the oracle's scenes.

use std::path::Path;

use tp_physics::StructureSettings;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

#[test]
fn test_citys_flagged_objects_and_only_those_bear_themselves() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-city", &FsAssetSource::new(scenes)).unwrap();
    let w = VoxelWorld::from_loaded_scene(&loaded);
    let mut bearing: Vec<&str> = w.objects.values().filter(|o| o.structure.is_some()).map(|o| o.name.as_str()).collect();
    bearing.sort_unstable();
    assert_eq!(bearing, ["building-a", "building-b", "building-c", "chimney", "slab", "wall"]);
    for o in w.objects.values() {
        if let Some(net) = &o.structure {
            assert!(net.seat.is_none() && net.need.is_none() && net.free.is_none(), "{}: calibrated", o.name);
        }
    }
    assert_eq!(w.structure_settings, StructureSettings { strength: 0.17, ..StructureSettings::default() });
    assert_eq!((w.structure_settings.margin, w.structure_settings.wave), (1.5, 512));
}
