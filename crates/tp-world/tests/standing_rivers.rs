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

/// The sea past its map (512 m around its point): drawn to the horizon, felt there too by the water as it is played; the oracle's, none.
#[test]
fn the_played_sea_goes_on_past_its_map() {
    let Some(loaded) = scene("test-landscape") else { return };
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let job = w.terrain.job_ro.clone().unwrap();
    // (the bay of the `coast` view, 2.4 km from the sea's point)
    let (x, z) = (0..100).map(|k| (-4400.0 + 10.0 * k as f64, -1120.0)).find(|&(x, z)| job.height_at_world(x, z).is_some_and(|h| h < -3.0)).expect("sea there");
    assert_eq!(w.water_level_at(x, z, None), None, "the oracle's map ends before");
    w.play_water(&loaded, 1);
    let level = w.water_level_at(x, z, None).expect("the sea there");
    assert!(level.abs() < 1.5, "at its level, waves included: {level}");
    let inland = (-1400.0, -3500.0);
    assert_eq!(w.water_level_at(inland.0, inland.1, None), None, "no sea in the forest");
}
