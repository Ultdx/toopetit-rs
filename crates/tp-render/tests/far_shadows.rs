//! A low sun draws the mountains' shadows as far as one sees, where the relief itself says they are, past the 6 km of the world sheet
//! (`SunMap::wide`; `TP_PICTURES=<folder>`: what is seen without and with it, kept).

use std::path::Path;

use glam::DVec3;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer, sky_at};
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

const W: u32 = 640;
const H: u32 = 360;
/// The sun 6 degrees over the horizon: 700 m of mountain shade 7 km.
const HOUR: f32 = 6.4;

#[test]
fn the_mountains_shadows_reach_as_far_as_one_sees() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        return eprintln!("the landscape's relief not found: skipped");
    }
    let Some(ctx) = GpuContext::for_tests() else { return };
    let mut scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    // (its ground alone, in a clear air, seen from end to end: 14 km a side)
    let env = scene.description.environment.as_mut().unwrap();
    (env.view_distance, env.fog_start, env.sun_map_world) = (Some(20_000.0), Some(0.95), None);
    (env.fog_height_density, env.scatter) = (Some(0.0), None);
    scene.description.terrain.as_mut().unwrap().scatter = None;
    let d = &scene.description;
    let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), scene.palette.clone());
    job.warm_probe().unwrap();
    let ground = |x: f64, z: f64| job.height_at_world(x, z).unwrap_or(f64::MIN);

    let target = OffscreenTarget::new(&ctx.device, W, H);
    let eye = [-6500.0, ground(-6500.0, 6500.0) + 900.0, 6500.0];
    let cam = Camera::look_at(eye, [1500.0, ground(1500.0, -2800.0), -2800.0], 40.0);
    let mut seen = |own: Option<f64>, name: &str| {
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        r.options.post.aa_mode = AaMode::None;
        r.options.default_sun_world = true;
        r.options.time_of_day = Some(HOUR);
        let mut scene = scene.clone();
        scene.description.environment.as_mut().unwrap().sun_map_world = own;
        r.load_scene(&ctx, &scene).unwrap();
        r.warm_up(&ctx, &cam, W, H, 60).unwrap();
        for _ in 0..120 {
            r.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("far-shadows-{name}.png"))).unwrap();
        }
        target.read_rgba8(&ctx).unwrap()
    };
    let before = seen(Some(6000.0), "6km");
    let after = seen(None, "wide");

    // What each fourth pixel shows, past the 6 km, and whether the relief hides the sun from it.
    let (f, right) = (DVec3::from(cam.forward()), DVec3::from(cam.right()));
    let up = right.cross(f);
    let half = (f64::from(cam.fov_deg).to_radians() * 0.5).tan();
    let sun = DVec3::from(sky_at(Some(HOUR), [0.0; 3], [0.0; 3], 1.0).sun.map(f64::from));
    let light = |image: &[u8], x: u32, y: u32| (0..3).map(|k| f32::from(image[(4 * (x + W * y) + k) as usize])).sum::<f32>();
    let (mut in_shade, mut in_sun) = (Vec::new(), Vec::new());
    for (x, y) in (2..H).step_by(4).flat_map(|y| (2..W).step_by(4).map(move |x| (x, y))) {
        let (a, b) = ((f64::from(x) + 0.5) / f64::from(W) * 2.0 - 1.0, 1.0 - (f64::from(y) + 0.5) / f64::from(H) * 2.0);
        let ray = (f + right * a * half * f64::from(W) / f64::from(H) + up * b * half).normalize();
        let meets = |from: DVec3, way: DVec3, first: f64, last: f64, step: f64| {
            let mut t = first;
            while t < last {
                let p = from + way * t;
                if p.x.abs().max(p.z.abs()) > 6990.0 {
                    return None;
                }
                if p.y < ground(p.x, p.z) {
                    return Some(p);
                }
                t += step;
            }
            None
        };
        let Some(p) = meets(DVec3::from(eye), ray, 100.0, 18_000.0, 10.0) else { continue };
        let far = (p - DVec3::from(eye)).length();
        if far < 7000.0 {
            continue;
        }
        // (what the sun's light would touch, beyond the world sheet: it lies across the light, however far along it)
        let across = sun.cross(DVec3::Y).normalize().dot(p - DVec3::from(eye)).abs();
        let slope = |x: f64, z: f64| (ground(p.x + x, p.z + z) - ground(p.x - x, p.z - z)) / 40.0;
        let faces = DVec3::new(-slope(20.0, 0.0), 1.0, -slope(0.0, 20.0)).normalize().dot(sun);
        if across < 6200.0 || faces < 0.05 {
            continue;
        }
        // (the edges of a shadow left out: told alike 60 m over the ground and 20 m over it)
        let shade = |over: f64| meets(p + DVec3::Y * over, sun, 60.0, 12_000.0, 20.0).is_some();
        let (low, high) = (shade(20.0), shade(60.0));
        if low != high {
            continue;
        }
        let share = light(&after, x, y) / light(&before, x, y).max(1.0);
        if low { in_shade.push(share) } else { in_sun.push(share) }
    }
    let (told, of_shade) = (in_shade.iter().filter(|&&s| s < 0.97).count(), in_shade.len());
    let (kept, of_sun) = (in_sun.iter().filter(|&&s| s > 0.98).count(), in_sun.len());
    for v in [&mut in_shade, &mut in_sun] {
        v.sort_by(f32::total_cmp);
        println!("their light over what it was, at each tenth: {:.2?}", (0..10).map(|k| v.get(v.len() * k / 10).copied().unwrap_or(-1.0)).collect::<Vec<_>>());
    }
    println!("past 7 km: {told} of {of_shade} places in the relief's shadow darker than before, {kept} of {of_sun} in the sun as before");
    assert!(of_shade > 100 && of_sun > 100, "{of_shade} places in the shadow, {of_sun} in the sun");
    assert!(told * 10 > of_shade * 8 && kept * 10 > of_sun * 9, "{told} of {of_shade}, {kept} of {of_sun}");
}
