//! A stem one cell thick that goes on from a wider piece is drawn whole whatever side it is seen from, its surface drawn smooth: no cell of it left out
//! where it meets the piece, the ground behind seen through.

use std::path::{Path, PathBuf};

use glam::{DQuat, DVec3};
use tp_math::IVec3;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;

const W: u32 = 640;
const H: u32 = 360;
const FOV: f32 = 40.0;

/// A stem one cell thick from end to end, a flat piece of one cell near its foot, another at its head.
fn arrow() -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(8, 80, 4));
    (0..=70).for_each(|y| v.set(4, y, 1, 1));
    (2..=14).for_each(|y| (1..8).for_each(|x| v.set(x, y, 1, 1)));
    (69..=79).for_each(|y| (2..7).for_each(|x| v.set(x, y, 1, 1)));
    v
}

#[test]
fn a_stem_is_drawn_whole_where_it_meets_a_wider_piece() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let scene = load_scene("mountains", &source).expect("load scene");
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let from = r.load_scene(&ctx, &scene).expect("renderer load_scene");
    r.options.smooth_surface = true;
    // (up in the air, the sky behind it)
    let eye = DVec3::from_array(from.eye) + DVec3::Y * 60.0;
    let cam = Camera::look_at(eye.to_array(), (eye + DVec3::new(0.0, 0.3, -1.0)).to_array(), FOV);
    r.warm_up(&ctx, &cam, W, H, 4).expect("warm_up");
    let shot = |r: &mut VoxelRenderer, frames: usize, name: &str| {
        for _ in 0..frames {
            r.render_frame(&ctx, &cam, &target.view, W, H, 1.0).expect("render_frame");
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("stem-{name}.png"))).unwrap();
        }
        target.read_rgba8(&ctx).expect("read the image")
    };
    let sky = shot(&mut r, 40, "none");
    let (f, right) = (DVec3::from_array(cam.forward()), DVec3::from_array(cam.right()));
    let up = right.cross(f);
    let mut holes = Vec::new();
    for tilt in [0.0f64, 0.4, -0.4] {
        for turn in 0..24 {
            let q = DQuat::from_axis_angle(f, 0.5) * DQuat::from_axis_angle(right, tilt) * DQuat::from_rotation_y(f64::from(turn) * 15f64.to_radians());
            let corner = eye + f * 1.1 - q * DVec3::new(0.045, 0.40, 0.015);
            r.remove_object("arrow");
            assert!(r.upsert_object_volume("arrow".into(), arrow(), corner.to_array(), q.to_array(), Some(true)));
            let img = shot(&mut r, 12, &format!("{tilt}-{:03}", turn * 15));
            let drawn = |x: i32, y: i32| {
                let i = 4 * (y * W as i32 + x) as usize;
                (0..3).map(|k| (i32::from(img[i + k]) - i32::from(sky[i + k])).abs()).max() > Some(14)
            };
            let missing: Vec<i32> = (0..80)
                .filter(|&cell| {
                    let d = corner + q * (DVec3::new(4.5, f64::from(cell) + 0.5, 1.5) * 0.01) - eye;
                    let z = d.dot(f) * f64::from(FOV.to_radians() * 0.5).tan();
                    let x = (d.dot(right) / z / (f64::from(W) / f64::from(H)) * 0.5 + 0.5) * f64::from(W);
                    let y = (0.5 - 0.5 * d.dot(up) / z) * f64::from(H);
                    !(-1..=1).any(|a| (-1..=1).any(|b| drawn(x as i32 + a, y as i32 + b)))
                })
                .collect();
            if !missing.is_empty() {
                holes.push((tilt, turn * 15, missing));
            }
        }
    }
    println!("{} of 72 views with a hole: {holes:?}", holes.len());
    assert!(holes.is_empty(), "the tilt, the turn (degrees), the cells of the stem left out");
}
