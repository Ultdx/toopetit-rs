//! A plant beside a dig is drawn whole: the ground's edited bricks keep the scattered objects still drawn with the terrain (after a blast,
//! the plants around its crater were cut flat at the bricks' borders, their tops in the air).

use std::path::Path;

use glam::DVec3;
use tp_render::{GpuContext, ShaderLibrary, VoxelRenderer};
use tp_scene::scatter::instance_cell;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, VoxelWorld};

#[test]
fn a_dig_beside_plants_leaves_them_whole() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), wgpu::TextureFormat::Rgba8UnormSrgb).expect("create VoxelRenderer");
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    let o = w.terrain.origin;
    let at = ((DVec3::from_array(cam.eye) - o) * 100.0).to_array();
    let job = &mut r.tree_lod.terrain.as_mut().unwrap().job;
    let plants = job.instances_in([at[0] - 1500.0, -1e5, at[2] - 1500.0], [at[0] + 1500.0, 1e5, at[2] + 1500.0]);
    // (a hole 10 cm wide at the foot of each of the first ones)
    for p in plants.iter().take(24) {
        let foot = o + DVec3::new((p.lo[0] + p.hi[0]) * 0.5, p.lo[1], (p.lo[2] + p.hi[2]) * 0.5) * 0.01;
        w.apply_command(Command::Dig { center: foot, radius_m: 0.1, material: None });
    }
    let edits = w.take_terrain_edits();
    let bricks: Vec<[i32; 3]> = edits.iter().map(|e| e.0).collect();
    r.tree_lod.queue_terrain_edits(edits);
    while r.tree_lod.flush_terrain_edits(1000.0) > 0 {}

    let (mut cells, mut lost) = (0usize, 0usize);
    for b in &bricks {
        let drawn = *r.tree_lod.edits.get(0, *b).expect("an edit stored");
        let lo = b.map(|v| v * 16);
        let job = &mut r.tree_lod.terrain.as_mut().unwrap().job;
        for p in job.instances_in(lo.map(f64::from), lo.map(|v| f64::from(v + 16))) {
            let v = job.variant_volume(p.rule_index, p.seed, false).expect("its volume");
            for i in 0..4096i32 {
                let c = [lo[0] + (i & 15), lo[1] + ((i >> 4) & 15), lo[2] + (i >> 8)];
                if instance_cell(&v, &p, c[0], c[1], c[2]) != 0 {
                    cells += 1;
                    lost += usize::from(drawn[i as usize] == 0);
                }
            }
        }
    }
    assert!(bricks.len() > 20 && cells > 500, "{} bricks dug, {cells} cells of plants in them", bricks.len());
    assert_eq!(lost, 0, "cells of plants not drawn any more, of {cells}");
}
