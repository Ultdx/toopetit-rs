//! An object's shadow follows it in the sun's maps (Yohan, 05/12: a sliced rock's old shadow stayed on the mountainside, a vehicle left
//! its shadow behind it as it drove): its old place lit again once it has moved, been edited or gone.

use std::path::Path;

use glam::IVec3;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;

/// A block of stone 3 m a side.
fn block() -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(300, 300, 300));
    for z in 0..300 {
        for y in 0..300 {
            for x in 0..300 {
                v.set(x, y, z, 1);
            }
        }
    }
    v
}

struct Shots {
    ctx: GpuContext,
    target: OffscreenTarget,
}

impl Shots {
    /// The image after `n` frames (`body`: the block's pose sent at each, as the game sends a body's).
    fn after(&self, r: &mut VoxelRenderer, cam: &Camera, n: usize, t: &mut f32, body: Option<[f64; 3]>) -> Vec<f32> {
        for _ in 0..n {
            if let Some(p) = body {
                r.sync_object_pose("block", p, [0.0, 0.0, 0.0, 1.0]);
            }
            *t += 1.0 / 60.0;
            r.render_frame(&self.ctx, cam, &self.target.view, self.target.width, self.target.height, *t).expect("render_frame");
        }
        let rgba = self.target.read_rgba8(&self.ctx).expect("read_rgba8");
        rgba.chunks(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect()
    }
}

/// The scene with the block at `at` from its first frame (None: without it), then moved to `then` (None: kept), the image after
/// (`body`: moved by its pose at each frame, as a body: near the eye, out of the sun's maps).
fn seen(s: &Shots, scene: &tp_scene::LoadedScene, at: Option<[f64; 3]>, then: Option<[f64; 3]>, body: bool) -> (Vec<f32>, Vec<f32>) {
    let mut r = VoxelRenderer::new(&s.ctx, ShaderLibrary::default_dir(), s.target.format).expect("create VoxelRenderer");
    let cam = r.load_scene(&s.ctx, scene).expect("renderer load_scene");
    if let Some(p) = at {
        r.upsert_object_volume("block".into(), block(), p, [0.0, 0.0, 0.0, 1.0], Some(false));
    }
    r.warm_up(&s.ctx, &cam, s.target.width, s.target.height, 8).expect("warm_up");
    let mut t = 0.0;
    let before = s.after(&mut r, &cam, 90, &mut t, at.filter(|_| body));
    let Some(p) = then else { return (before.clone(), before) };
    r.sync_object_pose("block", p, [0.0, 0.0, 0.0, 1.0]);
    let after = s.after(&mut r, &cam, 90, &mut t, Some(p).filter(|_| body));
    (before, after)
}

/// The pixels the block and its shadow darken, and those still dark once it moved away, as the game moves it (`body`) or not.
fn moved(body: bool) -> Option<(usize, usize)> {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let s = Shots { ctx, target };

    // (where the block stands: 14 m in front of the eye, 1.5 m over the ground; where it goes: 400 m away, out of the view and its maps)
    let mut probe = VoxelRenderer::new(&s.ctx, ShaderLibrary::default_dir(), s.target.format).expect("create VoxelRenderer");
    let cam = probe.load_scene(&s.ctx, &scene).expect("renderer load_scene");
    let f = cam.forward();
    let len = f[0].hypot(f[2]).max(1e-6);
    let (x, z) = (cam.eye[0] + f[0] / len * 14.0 - 1.5, cam.eye[2] + f[2] / len * 14.0 - 1.5);
    let ground = probe.tree_lod.terrain.as_ref().unwrap().surface_at(x + 1.5, z + 1.5).expect("ground");
    let here = [x, ground + 1.5, z];
    let away = [x + 300.0, ground + 1.5, z + 300.0];
    drop(probe);

    let (never, _) = seen(&s, &scene, None, None, false);
    let (with, moved) = seen(&s, &scene, Some(here), Some(away), body);
    // (the pixels the block and its shadow darken, from 10 levels of 255 on)
    let marked: Vec<usize> = (0..never.len()).filter(|&i| never[i] - with[i] > 10.0).collect();
    let left = marked.iter().filter(|&&i| never[i] - moved[i] > 10.0).count();
    eprintln!("body {body}: {} pixels darkened by the block and its shadow, {left} still dark once it moved", marked.len());
    Some((marked.len(), left))
}

#[test]
fn a_moved_objects_old_shadow_is_lit_again() {
    let Some((marked, left)) = moved(false) else { return };
    assert!(marked > 200, "the block and its shadow are not seen: {marked} pixels");
    assert!(left * 20 < marked, "{left} of {marked} pixels still dark after the block moved 400 m away");
}

/// A body near the eye is out of the sun's maps, its shadow traced at each frame (O.1): there, and gone once it moved away.
#[test]
fn a_bodys_shadow_is_traced_where_it_is() {
    let Some((marked, left)) = moved(true) else { return };
    assert!(marked > 200, "the body and its shadow are not seen: {marked} pixels");
    assert!(left * 20 < marked, "{left} of {marked} pixels still dark after the body moved 400 m away");
}
