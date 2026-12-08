//! A flash lights the clouds for its own 0.45 s and leaves nothing behind (session 44, `WeatherOptions::flash_apart`): the oracle marches
//! its light into the clouds' history (0.9, half the texels a frame), which lit them over a second, dimmer than the flash, and left a trail
//! in squares as it faded.

use std::path::Path;

use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::weather::{FLASH_TIME, Strike, Weather, WeatherEvent};
use tp_scene::{FsAssetSource, load_scene};

/// The image's mean luminance (8-bit) at every frame from `from` to `to` s, a frame every 1/60 s.
fn lumas(r: &mut VoxelRenderer, ctx: &GpuContext, target: &OffscreenTarget, cam: &Camera, from: f64, to: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut f = 0;
    loop {
        let t = from + f as f64 / 60.0;
        if t > to {
            return out;
        }
        r.render_frame(ctx, cam, &target.view, target.width, target.height, t as f32).unwrap();
        let px = target.read_rgba8(ctx).unwrap();
        let sum: f64 = px.chunks_exact(4).map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64).sum();
        out.push((t, sum / (px.len() / 4) as f64));
        f += 1;
    }
}

#[test]
fn a_flash_leaves_no_trail_on_the_clouds() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let Ok(ctx) = GpuContext::new_headless() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let loaded = load_scene("test-weather", &FsAssetSource::new(dir)).unwrap();
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let cam = r.load_scene(&ctx, &loaded).unwrap();
    // (looking up into an overcast sky: the image all clouds; no anti-aliasing nor exposure, the clouds' history alone)
    let cam = Camera { pitch: 0.9, ..cam };
    r.options.post.aa_mode = tp_render::post::AaMode::None;
    r.options.post.reconstruct = false;
    r.options.post.auto_exposure = false;
    r.warm_up(&ctx, &cam, target.width, target.height, 8).unwrap();
    // (flashes in the clouds over the eye, none to the ground: the scene's own events replaced)
    let desc = &loaded.description;
    let mut world = Weather::from_value(desc.environment.as_ref().and_then(|e| e.weather.as_ref()), desc.seed);
    let e: WeatherEvent = serde_json::from_str(&format!(
        r#"{{"at": 0, "fade": 0, "clouds": 1, "storm": 0.5, "lightning": {{"rate": 0.25, "ground": 0, "reach": 400, "centre": [{}, {}]}}}}"#,
        cam.eye[0], cam.eye[2]
    ))
    .unwrap();
    world.set_events(vec![e]);
    r.sync_weather(&world);
    // A flash alone, none within 3 s of it.
    let mut all: Vec<Strike> = Vec::new();
    world.strikes(0.0, 600.0, &mut all);
    let s = all
        .iter()
        .filter(|s| s.t > 5.0)
        .find(|s| all.iter().all(|o| o.t == s.t || (o.t - s.t).abs() > 3.0))
        .copied()
        .expect("a flash alone in ten minutes");
    let end = s.t + FLASH_TIME;
    println!("the flash at {:.3} s, {:.0} m from the eye", s.t, tp_math::hypot2(s.x - cam.eye[0], s.z - cam.eye[2]));
    let mut run = |apart: bool| {
        r.options.weather.flash_apart = apart;
        let l = lumas(&mut r, &ctx, &target, &cam, s.t - 1.5, end + 0.5);
        let mean = |a: f64, b: f64| {
            let v: Vec<f64> = l.iter().filter(|(t, _)| *t >= a && *t < b).map(|(_, y)| *y).collect();
            v.iter().sum::<f64>() / v.len().max(1) as f64
        };
        let before = mean(s.t - 0.5, s.t);
        let peak = l.iter().filter(|(t, _)| *t >= s.t && *t < end).map(|(_, y)| *y).fold(0.0, f64::max);
        // (from two frames after the flash is over: its light is gone from the frame's numbers)
        let after = mean(end + 2.0 / 60.0, end + 6.0 / 60.0);
        println!("flash_apart {apart}: before {before:.2}, peak {peak:.2}, after {after:.2}");
        for (t, y) in &l {
            if *t >= s.t - 0.05 && *t < end + 0.3 {
                println!("  {:+.3} s {y:.2}", t - s.t);
            }
        }
        (before, peak, after)
    };
    let (b0, p0, a0) = run(false);
    let (b1, p1, a1) = run(true);
    assert!(p1 - b1 > 8.0, "the flash lights the clouds: {b1:.2} -> {p1:.2}");
    assert!((a1 - b1).abs() < 1.0, "nothing left of it once over: {b1:.2} before, {a1:.2} after");
    // (the oracle's: its trail, what the test sees without the fix)
    assert!(a0 - b0 > 2.0, "the oracle's history keeps it: {b0:.2} before, {a0:.2} after");
    assert!(p1 - b1 > p0 - b0, "lit at once, brighter than through the history: {:.2} against {:.2}", p1 - b1, p0 - b0);
}
