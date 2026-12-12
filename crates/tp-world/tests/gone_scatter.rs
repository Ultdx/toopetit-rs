//! A scattered object that is no more when a world is loaded or joined (`VoxelWorld::load_gone`): found by its id alone as its generator
//! makes it, its column loaded or not, for the renderer to take it out of the terrain's tree; never made again.

use std::path::Path;

use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

#[test]
fn a_scattered_object_gone_is_found_by_its_id_whether_its_column_is_there_or_not() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let loaded = load_scene("test-forest", &FsAssetSource::new(scenes)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let at = glam::DVec3::new(137.96, 31.61, 162.45);
    w.focus = at;
    w.terrain.preload_around(at, 0, 200);
    for _ in 0..90 {
        w.step(tp_world::FIXED_DT);
    }
    let mut trees: Vec<_> = w.objects.values().filter_map(|o| Some((o.name.clone(), o.scatter?, o.volume.dims.to_array()))).collect();
    trees.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(trees.len() > 3, "{} scattered objects there", trees.len());
    // (another world that never loaded them)
    let mut far = VoxelWorld::from_loaded_scene(&loaded);
    for (name, mark, dims) in trees.iter().take(6) {
        far.load_gone(name);
        let (n, m, d) = far.take_gone_scatter().pop().unwrap_or_else(|| panic!("{name}: not found by its id"));
        assert_eq!((&n, m.rule, m.seed, m.column, d), (name, mark.rule, mark.seed, mark.column, *dims));
        assert!(m.stamped_at.0.distance(mark.stamped_at.0) < 1e-9 && m.stamped_at.1.dot(mark.stamped_at.1).abs() > 1.0 - 1e-12, "{name}: {m:?} {mark:?}");
        // (and where it was loaded)
        w.load_gone(name);
        assert_eq!(w.take_gone_scatter().len(), 1);
        assert!(w.scattered_named(name).is_none());
    }
    for _ in 0..30 {
        w.step(tp_world::FIXED_DT);
    }
    for (name, ..) in trees.iter().take(6) {
        assert!(!w.objects.values().any(|o| &o.name == name), "{name}: made again");
    }
}
