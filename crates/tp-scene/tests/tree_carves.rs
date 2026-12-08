//! The terrain's tree generated on the CPU (`TerrainChunkJob::generate_node`, the oracle's `treeLayer`: a dig's or an unstamp's nodes)
//! carved by the objects placed with `replace`, as the GPU's batches are: inside the dunes' cabin, no sand over its floor.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, TerrainChunkJob, build_scene_objects, load_scene, terrain_carves};
use tp_voxel::NodeContent;

#[test]
fn the_cpu_trees_nodes_are_carved_by_the_dunes_cabin() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("dunes", &FsAssetSource::new(scenes_dir)).unwrap();
    let d = &loaded.description;
    let built = build_scene_objects(&loaded).unwrap();
    let cabin = built.iter().find(|o| o.id == "cabin").expect("the cabin");
    let spec = d.terrain.clone().unwrap();
    let origin = DVec3::from_array(spec.origin);
    // (60 cm over the middle of its floor, in the terrain's voxels)
    let inside = DVec3::from_array(cabin.position)
        + cabin.rotation * DVec3::new(cabin.dims[0] as f64 * 0.005, 0.6, cabin.dims[2] as f64 * 0.005);
    let v = ((inside - origin) / 0.01).floor();
    let (vx, vy, vz) = (v.x as i32, v.y as i32, v.z as i32);
    let (bx, by, bz) = (vx.div_euclid(16), vy.div_euclid(16), vz.div_euclid(16));
    let idx = (vx.rem_euclid(16) + 16 * (vy.rem_euclid(16) + 16 * vz.rem_euclid(16))) as usize;
    let cell = |c: &NodeContent| match c {
        NodeContent::Empty => 0,
        NodeContent::Uniform(m) => *m,
        NodeContent::Detailed(b) => b[idx],
    };
    let mut plain = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
    let mut carved = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), loaded.palette.clone());
    carved.carves = terrain_carves(&built);
    let before = cell(&plain.generate_node(0, bx, by, bz, true).unwrap().content);
    let after = cell(&carved.generate_node(0, bx, by, bz, true).unwrap().content);
    println!("60 cm over the cabin's floor: {before} without its carve, {after} with it");
    assert_ne!(before, 0, "the dune's sand is there without the carve");
    assert_eq!(after, 0, "the cabin's inside is carved out of the CPU's node");
}
