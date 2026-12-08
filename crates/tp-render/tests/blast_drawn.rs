//! Blasts repeated among scattered objects leave no block of the relief drawn over the craters (Yohan, 04/12: flat-sided blocks stayed in
//! the air in `test-river`, which a blast no longer touched): the objects a blast changes are taken out of the terrain's tree while its
//! crater still waits to be drawn.

use std::path::Path;

use glam::DVec3;
use rustc_hash::FxHashSet;
use tp_render::{Stamped, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

/// A frame as the game makes it (`tp-app`: `render`): a step, the scattered objects that changed taken out of the terrain's tree, the
/// terrain's edits sent, the bricks under those objects made again, then the image.
fn frame(w: &mut VoxelWorld, r: &mut VoxelRenderer, ctx: &GpuContext, t: &OffscreenTarget, cam: &Camera, sent: &mut FxHashSet<[i32; 3]>) {
    w.step(FIXED_DT);
    for (_, obj) in &w.objects {
        let Some(s) = obj.scatter else { continue };
        if s.intact(obj) {
            continue;
        }
        let ((p, q), d, r0) = (s.stamped_at, obj.volume.dims, obj.rotation);
        let o = Stamped {
            id: obj.name.clone(),
            rule: s.rule,
            seed: s.seed,
            column: s.column,
            position: p.to_array(),
            rotation: [q.x, q.y, q.z, q.w],
            dims: [d.x, d.y, d.z],
        };
        let moving = !matches!(obj.mode, tp_world::Mode::Static);
        r.draw_scattered(&o, &obj.volume, obj.position.to_array(), [r0.x, r0.y, r0.z, r0.w], true, moving);
    }
    let edits = w.take_terrain_edits();
    sent.extend(edits.iter().map(|e| e.0));
    r.tree_lod.queue_terrain_edits(edits);
    let terrain = &w.terrain;
    r.tree_lod.pump_unstamps(3.0, &|x, y, z| terrain.terrain_cell(x, y, z));
    r.render_frame(ctx, cam, &t.view, t.width, t.height, 1.0).expect("render_frame");
}

/// `n` blasts of the game's tool shot from `back` metres at the scattered objects nearest a rock and at the ground between them.
fn blasted(back: f64, n: u32) {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.blast_loose = 0.1;
    let o = w.terrain.origin;
    let at = ((DVec3::from_array(cam.eye) - o) * 100.0).to_array();
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    let near = rt.job.instances_in([at[0] - 3000.0, -1e5, at[2] - 3000.0], [at[0] + 3000.0, 1e5, at[2] + 3000.0]);
    let mid = |i: &tp_scene::RegionInstance| DVec3::from_array([0, 1, 2].map(|a| (i.lo[a] + i.hi[a]) * 0.5)) * 0.01;
    let rock = near
        .iter()
        .filter(|i| i.rule_index == 1)
        .max_by_key(|i| near.iter().filter(|j| mid(i).distance(mid(j)) < 2.5).count())
        .expect("a rock near the eye");
    let center = mid(rock);
    let mut targets: Vec<(f64, DVec3)> = near.iter().map(|i| (mid(i).distance(center), mid(i))).filter(|t| t.0 < 2.5).collect();
    targets.sort_by(|a, b| a.0.total_cmp(&b.0));
    let aim = o + center;
    let eye = aim + DVec3::new(0.6, 0.55, 0.58).normalize() * back;
    let cam = Camera::look_at(eye.to_array(), aim.to_array(), cam.fov_deg);
    w.focus = eye;
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    r.warm_up(&ctx, &cam, target.width, target.height, 4).expect("warm_up");
    let mut sent = FxHashSet::default();
    let mut seed = 5u64;
    let mut rand = || {
        seed = seed * 16807 % 2147483647;
        seed as f64 / 2147483647.0 - 0.5
    };
    for i in 0..n {
        let t = targets[i as usize % targets.len()].1 + o;
        let to = t + DVec3::new(rand(), 0.4 * rand() - 0.2, rand()) - eye;
        let Some(hit) = w.raycast(eye, to.normalize(), 120.0) else { continue };
        w.apply_command(Command::Explode { center: hit.point, radius_m: 0.65, force: 1600.0, ignite: false, seed: 1 + i });
        for _ in 0..30 {
            frame(&mut w, &mut r, &ctx, &target, &cam, &mut sent);
        }
    }
    let mut left = 900;
    while left > 0 && (left > 700 || r.tree_lod.unstamps_waiting() > 0 || !r.tree_lod.edit_queue.is_empty()) {
        frame(&mut w, &mut r, &ctx, &target, &cam, &mut sent);
        left -= 1;
    }
    let out = w.objects.values().filter(|o| o.scatter.is_some() && r.tree_lod.unstamped(&o.name)).count();

    // The relief as generated where the column is air now.
    let mut fresh = VoxelWorld::from_loaded_scene(&scene);
    let mut bricks = Vec::new();
    for b in &sent {
        fresh.terrain.ensure_column(b[0].div_euclid(4), b[2].div_euclid(4), 0);
        let Some(cells) = r.tree_lod.edits.get(0, *b) else { continue };
        let n = (0..4096i32)
            .filter(|&i| {
                let (m, v) = (cells[i as usize], [b[0] * 16 + (i & 15), b[1] * 16 + ((i >> 4) & 15), b[2] * 16 + (i >> 8)]);
                m != 0 && w.terrain.terrain_cell(v[0], v[1], v[2]) == Some(0) && fresh.terrain.terrain_cell(v[0], v[1], v[2]) == Some(m)
            })
            .count();
        if n > 0 {
            bricks.push((n, *b));
        }
    }
    bricks.sort_by(|a, b| b.cmp(a));

    assert!(sent.len() > 1000 && out > 0, "{} bricks written, {out} scattered objects taken out of the terrain's tree", sent.len());
    assert!(bricks.is_empty(), "{back} m away: the relief drawn again over the craters in {} bricks (voxels, brick): {:?}", bricks.len(), &bricks[..bricks.len().min(5)]);
}

/// From 3 m away: the columns stay loaded.
#[test]
fn near() {
    blasted(3.0, 16);
}

/// From farther away than the columns the eye keeps.
#[test]
fn far() {
    blasted(10.0, 16);
}
