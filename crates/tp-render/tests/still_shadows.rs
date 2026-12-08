//! Without the TAA, nothing averages the lighting rays' noise (B3, Yohan's play test: the fortress' shadows stippled without the TAA, a
//! checkerboard in the 16-bit style): a still view holds still from one frame to the next, and its shadows' edges are clean, not a
//! stipple of lit and dark pixels.

use std::path::Path;

use tp_render::{AaMode, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 640;
const H: u32 = 360;

fn light(rgba: &[u8]) -> Vec<f32> {
    rgba.chunks(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect()
}

#[test]
fn without_the_taa_the_fortress_holds_still_and_its_shadows_are_clean() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("fortress", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    r.options.post.aa_mode = AaMode::None;
    let cam = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    r.warm_up(&ctx, &cam, W, H, 4).expect("warm_up");
    let frame = |r: &mut VoxelRenderer| {
        r.render_frame(&ctx, &cam, &target.view, W, H, 1.0).expect("render_frame");
        light(&target.read_rgba8(&ctx).expect("read the image"))
    };
    for _ in 0..240 {
        frame(&mut r);
    }
    let a = frame(&mut r);
    let b = frame(&mut r);
    let c = frame(&mut r);
    // (from one frame to the next: the pixels that move by more than 12 levels of 255)
    let moving = |x: &[f32], y: &[f32]| x.iter().zip(y).filter(|(p, q)| (*p - *q).abs() > 12.0).count();
    let (ab, bc) = (moving(&a, &b), moving(&b, &c));
    // (a stipple: a pixel that stands out by more than 24 levels from both its neighbours along x, or along y, on the same side)
    let at = |x: u32, y: u32| c[(y * W + x) as usize];
    let mut lone = 0;
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let v = at(x, y);
            let out = |p: f32, q: f32| (v - p > 24.0 && v - q > 24.0) || (p - v > 24.0 && q - v > 24.0);
            if out(at(x - 1, y), at(x + 1, y)) || out(at(x, y - 1), at(x, y + 1)) {
                lone += 1;
            }
        }
    }
    eprintln!("without the TAA: {ab} and {bc} pixels moving from a frame to the next, {lone} lone pixels of {}", W * H);
    assert!(ab.max(bc) * 1000 < (W * H) as usize, "the still view flickers: {ab} and {bc} pixels moving");
    assert!(lone * 100 < (W * H) as usize, "the shadows are a stipple: {lone} lone pixels");
}
