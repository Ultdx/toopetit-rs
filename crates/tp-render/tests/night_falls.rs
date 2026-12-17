//! The stars come little by little as the night falls, the brightest first, and go so at dawn (`TP_PICTURES=<folder>`: the sky at each hour, kept).

use std::path::Path;

use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 640;
const H: u32 = 360;

#[test]
fn the_stars_come_little_by_little() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let scene = load_scene("test-obstacles", &FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))).unwrap();
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    r.options.post.aa_mode = AaMode::None;
    let cam = r.load_scene(&ctx, &scene).unwrap();
    let cam = Camera { yaw: 0.3, pitch: 1.0, ..cam };
    r.warm_up(&ctx, &cam, W, H, 8).unwrap();
    // (the places of the stars: what the deep of the night has over the sky about it)
    let mut sky = |hour: f32| -> Vec<f32> {
        r.options.time_of_day = Some(hour);
        for _ in 0..30 {
            r.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("sky-{hour:05.2}.png"))).unwrap();
        }
        let image = target.read_rgba8(&ctx).unwrap();
        let light = |x: u32, y: u32| (0..3).map(|k| f32::from(image[(4 * (x + W * y) + k) as usize])).sum::<f32>();
        (1..H - 1).flat_map(|y| (1..W - 1).map(move |x| (x, y))).map(|(x, y)| light(x, y) - 0.25 * (light(x - 1, y - 1) + light(x + 1, y + 1) + light(x - 1, y + 1) + light(x + 1, y - 1))).collect()
    };
    let deep = sky(0.0);
    let stars: Vec<usize> = (0..deep.len()).filter(|&i| deep[i] > 40.0).collect();
    assert!(stars.len() > 100, "{} stars at midnight", stars.len());
    for hours in [[18.0, 18.25, 18.45, 18.6, 18.75, 18.95, 19.2], [6.0, 5.75, 5.55, 5.4, 5.25, 5.05, 4.8]] {
        let seen: Vec<f32> = hours
            .iter()
            .map(|&h| {
                let s = sky(h);
                stars.iter().filter(|&&i| s[i] > 12.0).count() as f32 / stars.len() as f32
            })
            .collect();
        println!("at {hours:?}: {seen:.3?} of them seen");
        assert!(seen[0] < 0.02 && seen[6] > 0.9, "{seen:?}");
        assert!(seen.windows(2).all(|s| s[1] >= s[0] - 0.02 && s[1] - s[0] < 0.45), "all at once: {seen:?}");
        assert!(seen.iter().filter(|s| (0.03..0.9).contains(*s)).count() >= 3, "no dusk: {seen:?}");
    }
}
