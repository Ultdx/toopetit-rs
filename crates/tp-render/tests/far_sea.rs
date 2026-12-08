//! The sea is drawn to the horizon (`sea.wgsl:seaFar`): the oracle's ends at 819 m, a straight line across the image from any height.

use std::path::Path;

use tp_render::{Camera, GpuContext, OffscreenTarget, SeaMapData, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

#[test]
fn the_sea_goes_on_past_its_rings() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let Ok(ctx) = GpuContext::new_headless() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let loaded = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    let (w, h) = (320u32, 180u32);
    let target = OffscreenTarget::new(&ctx.device, w, h);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let cam: Camera = r.load_scene(&ctx, &loaded).unwrap();
    // (300 m over the open sea, looking out to it)
    let cam = Camera { eye: [-5800.0, 300.0, 0.0], yaw: -std::f64::consts::FRAC_PI_2, pitch: -0.2, ..cam };
    let map = SeaMapData { level: 0.0, x0: -7092.0, z0: -512.0, cell: 256.0, nx: 4, nz: 4, mask: &[255; 16], shore: &[500.0; 16] };
    r.water.set_sea(&ctx.device, &ctx.queue, Some(map));
    // (the terrain settled first: no node made and as many of them for 30 frames; what was drawn 600 m away changed between the two looks as
    // it loaded, faster or slower as the machine was busy, and the sea within its rings looked brighter with the far sea than without)
    r.warm_up(&ctx, &cam, w, h, 32).unwrap();
    let (mut last, mut still) = (0usize, 0);
    for k in 0..900 {
        let s = r.render_frame(&ctx, &cam, &target.view, w, h, 1.0).unwrap();
        still = if s.generated_nodes == 0 && s.tree_nodes == last { still + 1 } else { 0 };
        last = s.tree_nodes;
        if still >= 30 {
            println!("the terrain settled after {k} frames, {last} nodes");
            break;
        }
    }
    // (the row of the image that sees the sea `d` m away, its brightness and how blue it is)
    let row = |d: f64| {
        let down = (300.0f64 / d).atan() + cam.pitch;
        ((0.5 + 0.5 * down.tan() / cam.tan_half_fov() as f64) * h as f64) as usize
    };
    let mut look = |far: bool| {
        r.water.far = far;
        for k in 0..12 {
            r.render_frame(&ctx, &cam, &target.view, w, h, 1.0 + k as f32 / 60.0).unwrap();
        }
        let px = target.read_rgba8(&ctx).unwrap();
        move |d: f64| -> f64 {
            let y = row(d);
            (0..w as usize).map(|x| px[4 * (x + y * w as usize)] as f64).sum::<f64>() / w as f64
        }
    };
    let with = look(true);
    let without = look(false);
    for d in [600.0, 1500.0, 3000.0] {
        println!("{d:>5} m: red {:.0} with the far sea, {:.0} without", with(d), without(d));
    }
    // (within its rings the same; past them water, brighter with the distance, where the fog showed)
    assert!((with(600.0) - without(600.0)).abs() < 12.0, "the sea within its rings kept");
    assert!(with(600.0) < with(1500.0) && with(1500.0) < with(3000.0), "the sky more and more in it");
    assert!(with(1500.0) < without(1500.0) - 50.0 && with(3000.0) < without(3000.0) - 30.0, "the sea past 819 m");
}
