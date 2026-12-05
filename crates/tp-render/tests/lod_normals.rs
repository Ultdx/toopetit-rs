//! A face keeps its light across the tree's levels of detail (B4): in `dunes`, flying toward the pyramid, its steps of 70 cm seen edge on
//! are mostly risers at levels 3 and 4 (their blocks' normals face the eye, n.L about 0.05) and the slope's normal at level 5 (n.L about
//! 0.6). Switched at once where the selection went from one level to the next, a ring of light swept across the face as the eye flew.

use std::path::Path;

use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 640;
const H: u32 = 360;

fn shot(r: &mut VoxelRenderer, ctx: &GpuContext, target: &OffscreenTarget, cam: &Camera, view: i32, frames: usize) -> Vec<u8> {
    r.options.view_mode = view;
    for _ in 0..frames {
        r.render_frame(ctx, cam, &target.view, W, H, 1.0).expect("render_frame");
    }
    target.read_rgba8(ctx).expect("read the image")
}

/// The brightness steps where the levels meet on the pyramid's face, seen from `z`: (row, the face's mean light over the 8 rows above
/// and below, the step), along the image's middle fifth.
fn steps_at(r: &mut VoxelRenderer, ctx: &GpuContext, target: &OffscreenTarget, z: f64, fov: f32) -> Vec<(u32, f64, f64)> {
    let eye = [-25.49, 83.57, z];
    let cam = Camera::look_at(eye, [eye[0], eye[1], eye[2] + 10.0], fov);
    r.warm_up(ctx, &cam, W, H, 4).expect("warm_up");
    let lit = shot(r, ctx, target, &cam, 0, 90);
    let lod = shot(r, ctx, target, &cam, 3, 3);
    if let Ok(d) = std::env::var("TP_LOD_DUMP") {
        std::fs::write(format!("{d}/lit_{z}.rgba"), &lit).ok();
        std::fs::write(format!("{d}/lod_{z}.rgba"), &lod).ok();
    }
    let (x0, x1) = (W * 2 / 5, W * 3 / 5);
    let px = |img: &[u8], x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        [img[i] as f64, img[i + 1] as f64, img[i + 2] as f64]
    };
    // (each row over the band, on the face only (its stone: red over blue; the sky is bluer): the level's colour as a chromaticity, its
    // shading divided out, and the face's mean light)
    let rows: Vec<Option<([f64; 3], f64)>> = (0..H)
        .map(|y| {
            let (mut chroma, mut light, mut n) = ([0.0; 3], 0.0, 0);
            for x in x0..x1 {
                let l = px(&lit, x, y);
                if l[0] < l[2] {
                    continue;
                }
                let c = px(&lod, x, y);
                let sum = (c[0] + c[1] + c[2]).max(1.0);
                for a in 0..3 {
                    chroma[a] += c[a] / sum;
                }
                light += (0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]) / 255.0;
                n += 1;
            }
            (n * 10 >= (x1 - x0) * 9).then(|| (chroma.map(|v| v / n as f64), light / n as f64))
        })
        .collect();
    // (where the level changes: the chromaticity of the 10 rows above against the 10 below, 4 rows away on each side (the boundary runs
    // along the steps, jagged over a few rows), the most of it within 12 rows)
    let mean = |r: std::ops::Range<u32>| -> Option<([f64; 3], f64)> {
        let (mut c, mut l) = ([0.0; 3], 0.0);
        for k in r.clone() {
            let (rc, rl) = rows[k as usize]?;
            for a in 0..3 {
                c[a] += rc[a];
            }
            l += rl;
        }
        let n = r.len() as f64;
        Some((c.map(|v| v / n), l / n))
    };
    let jump = |y: u32| -> Option<(f64, f64, f64)> {
        let (cu, lu) = mean(y - 14..y - 4)?;
        let (cd, ld) = mean(y + 4..y + 14)?;
        let dc = (0..3).map(|a| (cu[a] - cd[a]).abs()).sum::<f64>();
        Some((dc, 0.5 * (lu + ld), (lu - ld).abs()))
    };
    let mut steps = Vec::new();
    for y in 14..H - 14 {
        let Some((dc, light, step)) = jump(y) else { continue };
        let best = (y.saturating_sub(12).max(14)..(y + 12).min(H - 14)).all(|k| jump(k).is_none_or(|j| j.0 <= dc));
        if dc > 0.06 && best {
            steps.push((y, light, step));
        }
    }
    steps
}

#[test]
fn the_pyramids_face_keeps_its_light_across_the_levels() {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        return eprintln!("the oracle's scenes not found: skipped");
    }
    let scene = load_scene("dunes", &FsAssetSource::new(dir)).expect("load scene");
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    r.options.post.aa_mode = AaMode::None;
    let fov = r.load_scene(&ctx, &scene).expect("renderer load_scene").fov_deg;
    // (the flight of the play test, from (-25.49, 83.57, -31.26) toward the pyramid: 67 and 160 m flown)
    let mut worst: f64 = 0.0;
    let mut seen = 0;
    for z in [35.4, 128.7] {
        for (y, light, step) in steps_at(&mut r, &ctx, &target, z, fov) {
            eprintln!("from z = {z}: levels meet at row {y}, the face's light {light:.3}, a step of {step:.3} ({:.0} %)", 100.0 * step / light);
            worst = worst.max(step / light);
            seen += 1;
        }
    }
    assert!(seen >= 2, "levels meeting on the face: {seen}");
    assert!(worst < 0.08, "the face's light steps by {:.0} % where two levels meet", 100.0 * worst);
}
