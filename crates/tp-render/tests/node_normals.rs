//! Every node of the terrain is sent with its normals when the eye is put elsewhere: the warm-up there frees the nodes of the place it left and
//! gives their numbers to those it makes, in several rounds before anything is sent, and what was forgotten of the first was taken from the
//! second. Their steps of 1 cm then showed their faces: dark lines a pixel wide, in squares of ground, until they were made again.

use std::path::Path;

use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 320;
const H: u32 = 180;

#[test]
fn nodes_keep_their_normals_when_the_eye_is_put_elsewhere() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let ctx = GpuContext::new_headless().expect("headless wgpu context");
    let scene = load_scene("dunes", &FsAssetSource::new(dir)).unwrap();
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let fov = r.load_scene(&ctx, &scene).expect("renderer load_scene").fov_deg;
    let cam = |k: usize| {
        let eye = [-40.0 + 25.0 * (k % 3) as f64, 4.0, 30.0 - 25.0 * (k % 2) as f64];
        Camera::look_at(eye, [eye[0] + 10.0, 3.0, eye[2]], fov)
    };
    let before = r.tree_lod.trace.parents_sent;
    for k in 0..6 {
        r.warm_up(&ctx, &cam(k), W, H, 4).expect("warm_up");
        for f in 0..20 {
            r.render_frame(&ctx, &cam(k), &target.view, W, H, (20 * k + f) as f32 / 60.0).expect("render_frame");
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        }
    }
    let sent = r.tree_lod.trace.parents_sent - before;
    println!("{sent} parents refined, {} nodes without normals", r.tree_lod.trace.bare);
    assert_eq!(r.tree_lod.trace.bare, 0, "nodes sent without their normals");
}
