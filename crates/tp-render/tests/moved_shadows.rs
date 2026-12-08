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
    /// The image after `n` frames (`body`: the block's pose sent at each, as the game sends a body's). The time stands still: the water
    /// and the sky do not move from one image to the next.
    fn after(&self, r: &mut VoxelRenderer, cam: &Camera, n: usize, body: Option<[f64; 3]>) -> Vec<f32> {
        for _ in 0..n {
            if let Some(p) = body {
                r.sync_object_pose("block", p, [0.0, 0.0, 0.0, 1.0]);
            }
            r.render_frame(&self.ctx, cam, &self.target.view, self.target.width, self.target.height, 1.0).expect("render_frame");
        }
        let rgba = self.target.read_rgba8(&self.ctx).expect("read_rgba8");
        rgba.chunks(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect()
    }

    /// The image once it holds still: the terrain loaded, the sun's maps and the light grids done, however busy the PC (fewer than one
    /// pixel in 200 moving by more than 3 levels over 30 frames, twice in a row; at most 2,400 frames).
    fn settled(&self, r: &mut VoxelRenderer, cam: &Camera, body: Option<[f64; 3]>) -> Vec<f32> {
        let mut last = self.after(r, cam, 30, body);
        let mut still = 0;
        for _ in 0..80 {
            let now = self.after(r, cam, 30, body);
            let moving = now.iter().zip(&last).filter(|(a, b)| (*a - *b).abs() > 3.0).count();
            last = now;
            still = if moving * 200 < last.len() { still + 1 } else { 0 };
            if still >= 2 {
                break;
            }
        }
        last
    }
}

/// The pixels the block and its shadow darken, and those still dark once it moved away, as the game moves it (`body`) or not: one
/// renderer, the scene settled without the block, with it, then once it moved 400 m away.
fn moved(body: bool) -> Option<(usize, usize)> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let scene = load_scene("test-river", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let s = Shots { ctx, target };
    let mut r = VoxelRenderer::new(&s.ctx, ShaderLibrary::default_dir(), s.target.format).expect("create VoxelRenderer");
    let cam = r.load_scene(&s.ctx, &scene).expect("renderer load_scene");
    r.warm_up(&s.ctx, &cam, s.target.width, s.target.height, 8).expect("warm_up");

    // (where the block stands: 14 m in front of the eye, 1.5 m over the ground; where it goes: 400 m away, out of the view and its maps)
    let f = cam.forward();
    let len = f[0].hypot(f[2]).max(1e-6);
    let (x, z) = (cam.eye[0] + f[0] / len * 14.0 - 1.5, cam.eye[2] + f[2] / len * 14.0 - 1.5);
    let ground = r.tree_lod.terrain.as_ref().unwrap().surface_at(x + 1.5, z + 1.5).expect("ground");
    let here = [x, ground + 1.5, z];
    let away = [x + 300.0, ground + 1.5, z + 300.0];

    let never = s.settled(&mut r, &cam, None);
    r.upsert_object_volume("block".into(), block(), here, [0.0, 0.0, 0.0, 1.0], Some(false));
    let with = s.settled(&mut r, &cam, Some(here).filter(|_| body));
    r.sync_object_pose("block", away, [0.0, 0.0, 0.0, 1.0]);
    let moved = s.settled(&mut r, &cam, Some(away).filter(|_| body));
    // (the pixels the block and its shadow darken, from 10 levels of 255 on)
    let marked: Vec<usize> = (0..never.len()).filter(|&i| never[i] - with[i] > 10.0).collect();
    let left = marked.iter().filter(|&&i| never[i] - moved[i] > 10.0).count();
    eprintln!("body {body}: {} pixels darkened by the block and its shadow, {left} still dark once it moved", marked.len());
    Some((marked.len(), left))
}

#[test]
fn a_moved_objects_old_shadow_is_lit_again() {
    let Some((marked, left)) = moved(false) else { return };
    assert!(marked > 600, "the block and its shadow are not seen: {marked} pixels");
    assert!(left * 20 < marked, "{left} of {marked} pixels still dark after the block moved 400 m away");
}

// (settled, on a loaded PC as on an idle one, three runs: 1,320 to 1,345 pixels darkened, 30 still dark once moved; on `main` `9accd1d`,
// 527 of 1,343 and 1,345)

/// A body near the eye is out of the sun's maps, its shadow traced at each frame (O.1): there, and gone once it moved away.
#[test]
fn a_bodys_shadow_is_traced_where_it_is() {
    let Some((marked, left)) = moved(true) else { return };
    assert!(marked > 600, "the body and its shadow are not seen: {marked} pixels");
    assert!(left * 20 < marked, "{left} of {marked} pixels still dark after the body moved 400 m away");
}
