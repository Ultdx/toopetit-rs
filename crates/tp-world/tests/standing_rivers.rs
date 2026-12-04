//! A river the scene gives no water stands in its bed (`VoxelWorld::stand_rivers`).

use std::path::Path;

use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::VoxelWorld;

fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(r"C:\Development\Projects\test-voxel-engine\scenes");
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    Some(load_scene(id, &FsAssetSource::new(dir)).unwrap())
}

#[test]
fn a_river_without_its_own_water_stands_in_its_bed() {
    let Some(loaded) = scene("test-landscape") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    assert!(w.stand_rivers(&loaded) > 40, "its three rivers");
    let segs = w.standing_rivers().unwrap().segments();
    // (the middle of each segment: how many hold water over their ground, as the relief dug them)
    let (mut wet, mut hang) = (0, 0);
    for s in &segs {
        let (x, z) = ((s[0] + s[4]) as f64 / 2.0, (s[1] + s[5]) as f64 / 2.0);
        let l = w.standing_rivers().unwrap().level_at(x, z).expect("a level over its bed");
        let g = tp_world::water_world::surface_at(&w.terrain, x, z).unwrap();
        wet += (l > g && l - g < 1.0) as usize;
        hang += (l - g >= 1.0) as usize;
    }
    println!("{} segments: {wet} with their water in their bed, {hang} over a hollow", segs.len());
    assert!(wet * 2 > segs.len(), "{wet} of {}", segs.len());
    let off = w.standing_rivers().unwrap().level_at(0.0, 6900.0);
    assert!(off.is_none(), "no water off the rivers: {off:?}");
    // (a scene that gives its river's water keeps it)
    let river = scene("test-river").unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&river);
    assert_eq!(w.stand_rivers(&river), 0);
}
