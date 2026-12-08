//! An edit far from the eye reaches the coarse nodes drawn there without a node made on the CPU (`test-landscape`'s car, settling 4 km
//! away, froze a frame for 7 s as the scene began), and is whole when the eye comes near.

use std::path::Path;

use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::NodeContent;

#[test]
fn an_edit_far_away_is_reduced_by_the_generator() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    r.warm_up(&ctx, &cam, target.width, target.height, 4).expect("warm_up");

    // A block of 2.56 m (16 bricks a side, one brick of level 4) in the air over the ground 300 m behind the eye, where the tree is coarse.
    let rt = r.tree_lod.terrain.as_ref().unwrap();
    let f = cam.forward();
    let len = f[0].hypot(f[2]).max(1e-6);
    let (x, z) = (cam.eye[0] - f[0] / len * 300.0, cam.eye[2] - f[2] / len * 300.0);
    let ground = rt.surface_at(x, z).expect("ground 300 m behind the eye");
    let top = [x, ground + 8.0, z];
    let at = [0, 1, 2].map(|a| ((top[a] - rt.origin[a]) / 2.56).floor() as i32);
    let mid = [0, 1, 2].map(|a| rt.origin[a] + (at[a] as f64 + 0.5) * 2.56);
    let mut edits = Vec::new();
    for i in 0..4096 {
        edits.push(([at[0] * 16 + (i & 15), at[1] * 16 + ((i >> 4) & 15), at[2] * 16 + (i >> 8)], NodeContent::Uniform(1)));
    }
    r.tree_lod.queue_terrain_edits(edits);
    let mut frames = 0;
    while !r.tree_lod.edit_queue.settled() && frames < 2000 {
        r.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
        std::thread::sleep(std::time::Duration::from_millis(2));
        frames += 1;
    }
    assert!(frames < 2000, "the edit still waits for its parents");
    assert_eq!(r.tree_lod.edit_stats.2, 0, "nodes made on the CPU, in the frame");
    let whole = r.tree_lod.edits.get(4, at).expect("its brick of level 4");
    let off = whole.iter().filter(|&&m| m != 1).count();
    assert_eq!(off, 0, "cells of the block's brick of level 4 that are not its matter");
    // (level 7, 1.28 m a cell: its 8 cells)
    let coarse = r.tree_lod.edits.get(7, at.map(|v| v.div_euclid(8))).expect("its brick of level 7");
    assert!(coarse.iter().filter(|&&m| m == 1).count() >= 8, "the block is not in the brick of level 7 over it");

    // The eye comes near: the block stands there.
    let near = Camera::look_at([mid[0] + 4.0, mid[1] + 3.0, mid[2] + 4.0], mid, cam.fov_deg);
    let mut seen = None;
    for _ in 0..1000 {
        r.render_frame(&ctx, &near, &target.view, target.width, target.height, 2.0).expect("render_frame");
        std::thread::sleep(std::time::Duration::from_millis(2));
        seen = r.tree_lod.leaf_at(mid);
        if seen.is_some_and(|l| l.0 <= 4) {
            break;
        }
    }
    let (k, _, kind, ..) = seen.expect("a leaf at the block's middle");
    assert_eq!(kind, 1, "the block's middle, seen from 6 m, in a leaf of level {k}");
}

/// What a block of 2.56 m standing on the ground 300 m behind the eye leaves in the levels over it: each level's bricks.
fn block_on_ground(r: &mut VoxelRenderer, ctx: &GpuContext, target: &OffscreenTarget, scene: &tp_scene::LoadedScene, here: bool) -> Vec<Vec<([i32; 3], Vec<u8>)>> {
    let cam = r.load_scene(ctx, scene).expect("renderer load_scene");
    r.warm_up(ctx, &cam, target.width, target.height, 4).expect("warm_up");
    r.tree_lod.edit_queue.parents_here = here;
    let rt = r.tree_lod.terrain.as_ref().unwrap();
    let f = cam.forward();
    let len = f[0].hypot(f[2]).max(1e-6);
    let (x, z) = (cam.eye[0] - f[0] / len * 300.0, cam.eye[2] - f[2] / len * 300.0);
    let top = [x, rt.surface_at(x, z).expect("ground") + 1.0, z];
    let at = [0, 1, 2].map(|a| ((top[a] - rt.origin[a]) / 2.56).floor() as i32);
    let edits = (0..4096).map(|i| ([at[0] * 16 + (i & 15), at[1] * 16 + ((i >> 4) & 15), at[2] * 16 + (i >> 8)], NodeContent::Uniform(1)));
    r.tree_lod.queue_terrain_edits(edits.collect());
    let mut frames = 0;
    while !r.tree_lod.edit_queue.settled() {
        r.render_frame(ctx, &cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
        std::thread::sleep(std::time::Duration::from_millis(2));
        frames += 1;
        assert!(frames < 4000, "the edit still waits for its parents");
    }
    (1..=8)
        .map(|k| {
            let mut l: Vec<([i32; 3], Vec<u8>)> = r.tree_lod.edits.level(k).map(|b| (*b, r.tree_lod.edits.get(k, *b).unwrap().to_vec())).collect();
            l.sort();
            l
        })
        .collect()
}

#[test]
fn a_far_edit_on_the_ground_is_the_cpus() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let cpu = block_on_ground(&mut r, &ctx, &target, &scene, true);
    // (several times: which parents come back together changes from one to the next)
    for run in 0..6 {
        let made = block_on_ground(&mut r, &ctx, &target, &scene, false);
        // (level 7 and coarser: the CPU also stamps objects the generator leaves out there)
        for (k, (a, b)) in made.iter().zip(&cpu).take(6).enumerate() {
            assert!(!a.is_empty() && a.iter().map(|e| e.0).eq(b.iter().map(|e| e.0)), "run {run}, level {}: not the same bricks", k + 1);
            let cells = a.iter().zip(b).flat_map(|((at, x), (_, y))| (0..x.len()).filter(|&i| x[i] != y[i]).map(|i| (*at, [i & 15, (i >> 4) & 15, i >> 8], x[i], y[i])));
            let differ: Vec<_> = cells.collect();
            assert!(differ.is_empty(), "run {run}, level {}: {} cells are not the CPU's (brick, cell, matter, the CPU's): {:?}", k + 1, differ.len(), &differ[..differ.len().min(6)]);
        }
    }
}
