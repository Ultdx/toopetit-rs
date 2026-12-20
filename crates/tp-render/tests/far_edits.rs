//! An edit far from the eye reaches the coarse nodes drawn there without a node made on the CPU (`test-landscape`'s car, settling 4 km
//! away, froze a frame for 7 s as the scene began), and is whole when the eye comes near.

use std::path::Path;

use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::NodeContent;

/// The fine row changes right away even if a cold parent is still being made. In particular
/// another cut of the same octant, and a restoration, must not be lost on the first reply.
#[test]
fn a_near_parent_uses_the_latest_children_while_in_flight() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("renderer");
    for synchronous in [true, false] {
        let cam = r.load_scene(&ctx, &scene).expect("scene");
        r.tree_lod.edit_queue.eye = cam.eye;
        r.tree_lod.edit_queue.parents_here = synchronous;
        let origin = r.tree_lod.terrain.as_ref().unwrap().origin;
        let parent = [0, 1, 2].map(|i| ((cam.eye[i] - origin[i] + [1., 25., 0.][i]) / 0.32).floor() as i32);
        assert_eq!(r.tree_lod.node_at(1, parent), 0);
        let child = |o: i32| [0, 1, 2].map(|i| parent[i] * 2 + ((o >> i) & 1));
        let initial = (0..8).map(|o| (child(o), NodeContent::Uniform(1))).collect();
        let write = |r: &mut VoxelRenderer, edits| {
            r.tree_lod.queue_terrain_edits(edits);
            assert_eq!(r.tree_lod.flush_terrain_edits(f64::INFINITY), 0);
        };
        write(&mut r, initial);
        assert_eq!(r.tree_lod.edit_queue.settled(), synchronous);
        if !synchronous {
            r.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0).expect("submit");
            assert!(!r.tree_lod.edits.has(1, parent), "the first parent is still pending");
        }
        write(&mut r, vec![(child(1), NodeContent::Empty), (child(2), NodeContent::Empty)]);
        write(&mut r, vec![(child(2), NodeContent::Uniform(1)), (child(5), NodeContent::Empty)]);
        let expected = |o| u8::from(o != 1 && o != 5);
        for o in 0..8 {
            assert!(r.tree_lod.edits.get(0, child(o)).unwrap().iter().all(|&m| m == expected(o)));
        }
        let mut frames = 0;
        while !r.tree_lod.edit_queue.settled() {
            r.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0).expect("advance");
            std::thread::sleep(std::time::Duration::from_millis(2));
            frames += 1;
            assert!(frames < 1000, "edit parents did not finish");
        }
        assert_eq!(r.tree_lod.edit_stats.2 > 0, synchronous);
        let cells = r.tree_lod.edits.get(1, parent).unwrap();
        for (i, &m) in cells.iter().enumerate() {
            let o = ((i >> 3) & 1) | ((i >> 6) & 2) | ((i >> 9) & 4);
            assert_eq!(m, expected(o as i32), "cell {i}");
        }
        println!("synchronous={synchronous} frames={frames} cpu_generated={}", r.tree_lod.edit_stats.2);
    }
}

#[test]
fn an_edit_far_away_is_reduced_by_the_generator() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let Some(ctx) = GpuContext::for_tests() else { return };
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
    let Some(ctx) = GpuContext::for_tests() else { return };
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

/// A tree of the forest far from the eye, the ground dug at its foot, then taken out of the terrain's tree: what is stored of the levels over it, and how
/// many nodes were made on the CPU for it, in their frame.
fn a_tree_leaves(r: &mut VoxelRenderer, ctx: &GpuContext, target: &OffscreenTarget, scene: &tp_scene::LoadedScene, here: bool) -> (Vec<Vec<([i32; 3], Vec<u8>)>>, u64) {
    let cam = r.load_scene(ctx, scene).expect("renderer load_scene");
    r.warm_up(ctx, &cam, target.width, target.height, 4).expect("warm_up");
    r.tree_lod.edit_queue.parents_here = here;
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    // (the first tree found 250 m from the eye, all round it)
    let tree = (0..16)
        .find_map(|k| {
            let (s, c) = (f64::from(k) * std::f64::consts::PI / 8.0).sin_cos();
            let (x, z) = (cam.eye[0] + 250.0 * s, cam.eye[2] + 250.0 * c);
            let at = [x, rt.surface_at(x, z)?, z];
            let at = [0, 1, 2].map(|a| (at[a] - rt.origin[a]) * 100.0);
            rt.job.instances_in_lod(at.map(|v| v - 3000.0), at.map(|v| v + 3000.0), 300, false).into_iter().min_by(|a, b| a.id.cmp(&b.id))
        })
        .expect("a tree 250 m from the eye");
    let settle = |r: &mut VoxelRenderer, done: &dyn Fn(&VoxelRenderer) -> bool| {
        let mut frames = 0;
        while !done(r) {
            r.tree_lod.pump_unstamps(3.0, &|_, _, _| None);
            r.render_frame(ctx, &cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
            std::thread::sleep(std::time::Duration::from_millis(2));
            frames += 1;
            assert!(frames < 6000, "still waiting");
        }
    };
    // (a hole of 1.28 m beside its trunk)
    let foot = [0, 1, 2].map(|a| (tree.p[a] / 16.0).floor() as i32);
    let hole = (0..512).map(|i| ([foot[0] + (i & 7), foot[1] - 4 + ((i >> 3) & 7), foot[2] + (i >> 6)], NodeContent::Empty));
    r.tree_lod.queue_terrain_edits(hole.collect());
    settle(r, &|r| r.tree_lod.edit_queue.settled());
    let before = r.tree_lod.edit_stats.2;
    let q = tree.rotation;
    let o = tp_render::Stamped {
        id: tree.id.clone(),
        rule: tree.rule_index,
        seed: tree.seed,
        column: (tree.col_x, tree.col_z),
        position: tree.position,
        rotation: [q.x, q.y, q.z, q.w],
        dims: tree.dims,
    };
    assert!(r.tree_lod.unstamp(&o));
    settle(r, &|r| r.tree_lod.unstamps_waiting() == 0 && r.tree_lod.edit_queue.settled());
    let levels = (1..=6).map(|k| {
        let mut l: Vec<([i32; 3], Vec<u8>)> = r.tree_lod.edits.level(k).map(|b| (*b, r.tree_lod.edits.get(k, *b).unwrap().to_vec())).collect();
        l.sort();
        l
    });
    (levels.collect(), r.tree_lod.edit_stats.2 - before)
}

/// The nodes over a dug ground that hold a tree taken out of the terrain are made again by the generator, off the frame: on the CPU, one of 160 m with its
/// forest took 10 s.
#[test]
fn a_tree_far_away_leaves_the_dug_ground_without_a_node_made_in_the_frame() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-forest", &FsAssetSource::new(dir)).expect("load scene");
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let (cpu, in_frame) = a_tree_leaves(&mut r, &ctx, &target, &scene, true);
    assert!(in_frame > 0, "nothing to make again: no test");
    let (made, in_frame) = a_tree_leaves(&mut r, &ctx, &target, &scene, false);
    assert_eq!(in_frame, 0, "nodes made on the CPU, in the frame");
    for (k, (a, b)) in made.iter().zip(&cpu).enumerate() {
        assert!(!a.is_empty() && a.iter().map(|e| e.0).eq(b.iter().map(|e| e.0)), "level {}: not the same bricks", k + 1);
        let differ: usize = a.iter().zip(b).map(|((_, x), (_, y))| x.iter().zip(y).filter(|(a, b)| a != b).count()).sum();
        assert_eq!(differ, 0, "level {}: cells that are not the CPU's", k + 1);
    }
}
