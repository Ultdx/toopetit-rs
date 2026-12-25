//! Opt-in end-to-end motion benchmark. Run with a real adapter and a single test thread.
use super::*;
use crate::{AaMode, OffscreenTarget};
use tp_scene::MemoryAssetSource;

struct Samples {
    left: f64,
    departure: f64,
    front: f64,
    stationary: Vec<u8>,
    timings: Vec<f64>,
}

// A ten-by-four pixel plate advances three pixels per frame across the sky. A
// stationary thin stem below it tests that neither its edges nor the sky change.
fn sweep(ctx: &GpuContext, renderer: &mut VoxelRenderer, target: &OffscreenTarget, camera: &Camera, scale: f32, motion: bool) -> Samples {
    let mut samples = Samples {
        left: 0.0,
        departure: 0.0,
        front: 0.0,
        stationary: Vec::new(),
        timings: Vec::new(),
    };
    renderer.objects.temporal_motion = motion;
    renderer.options.post.reconstruct = scale > 0.0;
    renderer.options.post.reconstruct_scale = if scale > 0.0 { scale } else { 1.0 };
    renderer.frame = 0;
    renderer.post.reset_history(&ctx.queue);
    const WARM: usize = 16;
    const N: usize = 40;
    let mut sky = Vec::new();
    for frame in 0..WARM + N {
        let x = 70 + 3 * (frame + 1).saturating_sub(WARM);
        let at = [(x as f64 - 160.0) / 40.0, -0.05, -0.01];
        assert!(renderer.sync_object_pose("plate", at, [0.0, 0.0, 0.0, 1.0]));
        let stats = renderer
            .render_frame(ctx, camera, &target.view, 320, 180, frame as f32 / 60.0)
            .unwrap();
        if frame + 1 < WARM {
            continue;
        }
        let pixels = target.read_rgba8(ctx).unwrap();
        if frame + 1 == WARM {
            sky = pixels;
            continue;
        }
        // The first exposed pixel still has an unsigned history depth.
        // Compare with the open sky just to its left in the same frame.
        if frame == WARM {
            for y in 89..=90 {
                let i = 4 * (y * 320 + x - 1);
                for k in 0..3 {
                    samples.departure += f64::from(pixels[i + k].abs_diff(pixels[i + k - 24])) / 6.0;
                }
            }
        }
        if frame < WARM + 5 {
            continue;
        }
        if let Some(t) = stats.timings.passes.iter().find(|t| t.name == "taa") {
            samples.timings.push(t.last_ms);
        }
        for y in 89..=90 {
            let contrast = |px: usize| {
                let i = 4 * (320 * y + px);
                (0..3).map(|k| pixels[i + k].abs_diff(sky[i + k]) as f64).sum::<f64>() / 3.0
            };
            samples.left += contrast(x - 1);
            samples.front += contrast(x + 9);
        }
        for y in 97..132 {
            let i = 4 * (y * 320 + 152);
            samples.stationary.extend_from_slice(&pixels[i..i + 16 * 4]);
        }
    }
    samples.left /= 2.0 * (N - 5) as f64;
    samples.front /= 2.0 * (N - 5) as f64;
    samples
}

// A close-up of the same plate. A post next to it partially obscures the sky.
// The pose advances by 0.02 pixel on alternating frames. Rigid reprojection
// should retain history across both halves of each pair of frames.
fn shadow_noise(ctx: &GpuContext, renderer: &mut VoxelRenderer, target: &OffscreenTarget, motion: bool) -> f64 {
    renderer.objects.temporal_motion = motion;
    renderer.options.post.reconstruct = false;
    renderer.options.light_grid = false;
    renderer.options.sun_map = false;
    renderer.options.sun_bodies = false;
    renderer.frame = 0;
    renderer.post.reset_history(&ctx.queue);
    let camera = Camera::look_at([0.0, 0.0, 0.36], [0.0; 3], 53.130104);
    assert!(renderer.sync_object_pose("stem", [0.072, -0.3, 0.0], [0.0, 0.0, 0.0, 1.0]));
    let mut previous: Vec<u8> = Vec::new();
    let mut sum = 0.0;
    let mut count = 0;
    for frame in 0..56 {
        let x = -0.125 + 0.00004 * ((frame / 2) % 2) as f64;
        assert!(renderer.sync_object_pose("plate", [x, -0.05, -0.01], [0.0, 0.0, 0.0, 1.0]));
        renderer
            .render_frame(ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0)
            .unwrap();
        if frame < 20 {
            continue;
        }
        let pixels = target.read_rgba8(ctx).unwrap();
        if !previous.is_empty() {
            for y in 72..108 {
                for x in 126..194 {
                    let i = (320 * y + x) * 4;
                    for k in 0..3 {
                        sum += (pixels[i + k] as f64 - previous[i + k] as f64).powi(2);
                        count += 1;
                    }
                }
            }
        }
        previous = pixels;
    }
    (sum / count as f64).sqrt()
}

// The camera tracks a plate advancing two pixels per frame. Its silhouette
// straddles the centres of two pixels and moves only 0.02 px relative to the
// eye. Measure horizontal contrast centroid jitter over three Halton cycles.
fn tracking_noise(ctx: &GpuContext, renderer: &mut VoxelRenderer, target: &OffscreenTarget) -> f64 {
    renderer.objects.temporal_motion = true;
    renderer.options.post.reconstruct = false;
    renderer.frame = 0;
    renderer.post.reset_history(&ctx.queue);
    let mut centers = Vec::new();
    for frame in 0..48 {
        let eye = f64::from(frame) * 0.05;
        let x = eye + (100.5 - 160.0 + f64::from(frame % 2) * 0.02) / 40.0;
        let camera = Camera::look_at([eye, 0.0, 4.5], [eye, 0.0, 0.0], 53.130104);
        assert!(renderer.sync_object_pose("plate", [x, -0.05, -0.01], [0.0, 0.0, 0.0, 1.0]));
        renderer.render_frame(ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0).unwrap();
        if frame < 24 {
            continue;
        }
        let pixels = target.read_rgba8(ctx).unwrap();
        let mut moment = 0.0;
        let mut mass = 0.0;
        for row in 89..=90 {
            let sky = 4 * (320 * row + 88);
            for col in 98..=112 {
                let i = 4 * (320 * row + col);
                let contrast: f64 = (0..3).map(|k| f64::from(pixels[i + k].abs_diff(pixels[sky + k]))).sum();
                moment += col as f64 * contrast;
                mass += contrast;
            }
        }
        assert!(mass > 100.0, "missing silhouette");
        centers.push(moment / mass);
    }
    let mean = centers.iter().sum::<f64>() / centers.len() as f64;
    (centers.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / centers.len() as f64).sqrt()
}

#[test]
#[ignore = "offscreen motion benchmark, requires a graphics adapter"]
fn moving_plate_rejects_stale_edges_without_changing_stationary_detail() {
    let ctx = GpuContext::new_headless().unwrap();
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let mut src = MemoryAssetSource::new();
    src.insert_text(
        "motion.json",
        r#"{
        "format": "voxel-scene/1", "seed": 42,
        "objects": [
          { "id":"plate", "mode":"STATIC", "material":"stone",
            "generator":{"type":"solid","params":{"material":"stone"}},
            "dims":[25,10,1], "position":[-2.25,-0.05,-0.01] },
          { "id":"stem", "mode":"STATIC", "material":"foliage",
            "generator":{"type":"solid","params":{"material":"foliage"}},
            "dims":[3,60,3], "position":[-0.01,-0.9,-0.03] }
        ]
    }"#,
    );
    let scene = tp_scene::load_scene("motion", &src).unwrap();
    renderer.load_scene(&ctx, &scene).unwrap();
    renderer.options.budget.enabled = false;
    renderer.options.sync_timings = true;
    renderer.options.post.aa_mode = AaMode::Taa;
    renderer.options.post.bloom = false;
    renderer.options.post.auto_exposure = false;
    let camera = Camera::look_at([0.0, 0.0, 4.5], [0.0; 3], 53.130104);
    for scale in [0.0, 1.0, 0.75] {
        let a = sweep(&ctx, &mut renderer, &target, &camera, scale, false);
        let b = sweep(&ctx, &mut renderer, &target, &camera, scale, true);
        let changed = a.stationary.iter().zip(&b.stationary).filter(|(p, q)| p != q).count();
        let stats = |t: &[f64]| {
            let mut t = t.to_vec();
            t.sort_by(f64::total_cmp);
            (!t.is_empty()).then(|| (t[t.len() / 2], t[(t.len() * 95).div_ceil(100) - 1]))
        };
        println!(
            "scale={scale} trail={:.3}/{:.3} edge={:.3}/{:.3} control_changed={changed}/{} taa_ms_median_p95={:?}/{:?}",
            a.left,
            b.left,
            a.front,
            b.front,
            a.stationary.len(),
            stats(&a.timings),
            stats(&b.timings)
        );
        println!("departure={:.3}/{:.3}", a.departure, b.departure);
        assert!(a.front + a.left > 5.0, "the plate must be visible");
        assert!(b.front > a.front, "leading edge contrast");
        assert!(b.left < a.left * 0.5, "residual trailing edge");
        assert!(b.departure < a.departure * 0.5, "the first step must also reveal the background");
        assert_eq!(changed, 0, "stationary detail");
    }
    let spread = tracking_noise(&ctx, &mut renderer, &target);
    println!("tracking_centroid_rms={spread:.4}");
    assert!(spread < 0.2, "a tracked silhouette should not follow the jitter sequence");
    let a = shadow_noise(&ctx, &mut renderer, &target, false);
    let b = shadow_noise(&ctx, &mut renderer, &target, true);
    println!("repeated_pose_noise_rms={a:.3}/{b:.3}");
    assert!(b < a * 1.5 + 0.35, "subpixel animation should not reset shadow history");
}

// Move a screen away from a shaded wall in one frame. A single pair of
// lighting rays exposed directly to the eye draws a stippled silhouette
// despite correct depth rejection. Compare with the settled wall in place.
#[test]
#[ignore = "offscreen motion benchmark, requires a graphics adapter"]
fn a_revealed_wall_does_not_inherit_the_occluder_or_its_noise() {
    let ctx = GpuContext::new_headless().unwrap();
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let mut src = MemoryAssetSource::new();
    src.insert_text(
        "reveal.json",
        r#"{
        "format": "voxel-scene/1", "seed": 42, "environment":{"viewDistance":180},
        "objects": [
          { "id":"wall", "mode":"STATIC", "material":"stone",
            "generator":{"type":"solid","params":{"material":"stone"}},
            "dims":[50,30,1], "position":[-0.25,-0.15,-0.01] },
          { "id":"shade", "mode":"STATIC", "material":"stone",
            "generator":{"type":"solid","params":{"material":"stone"}},
            "dims":[50,2,11], "position":[-0.25,0.07,0.0] },
          { "id":"screen", "mode":"STATIC", "material":"wood",
            "generator":{"type":"solid","params":{"material":"wood"}},
            "dims":[12,8,1], "position":[-0.06,-0.04,0.12] }
        ]
    }"#,
    );
    let scene = tp_scene::load_scene("reveal", &src).unwrap();
    renderer.load_scene(&ctx, &scene).unwrap();
    renderer.options.budget.enabled = false;
    renderer.options.sync_timings = true;
    renderer.options.post.aa_mode = AaMode::Taa;
    renderer.options.post.bloom = false;
    renderer.options.post.auto_exposure = false;
    assert!(!renderer.env.indoor);
    renderer.options.light_grid = true;
    renderer.options.sun_map = false;
    renderer.options.sun_bodies = false;
    renderer.objects.temporal_motion = true;
    let camera = Camera::look_at([0.0, 0.0, 0.36], [0.0; 3], 53.130104);
    for scale in [0.0, 0.75, 0.67] {
        renderer.options.post.reconstruct = scale > 0.0;
        renderer.options.post.reconstruct_scale = if scale > 0.0 { scale } else { 1.0 };
        renderer.frame = 0;
        renderer.post.reset_history(&ctx.queue);
        let mut frames = Vec::new();
        for frame in 0..64 {
            let at = [if frame < 24 { -0.06 } else { 0.35 }, -0.04, 0.12];
            assert!(renderer.sync_object_pose("screen", at, [0.0, 0.0, 0.0, 1.0]));
            renderer.render_frame(&ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0).unwrap();
            if [23, 24, 25, 27, 31, 49, 63].contains(&frame) {
                frames.push(target.read_rgba8(&ctx).unwrap());
            }
        }
        let noise = |frame: usize| {
            let mut sq = [0.0; 2];
            let mut count = 0;
            for y in 72..108 {
                for x in 126..194 {
                    let i = (320 * y + x) * 4;
                    let delta = |j| f64::from(frames[frame][j]) - f64::from(frames[6][j]);
                    let v = delta(i);
                    let around = (delta(i - 4) + delta(i + 4) + delta(i - 1280) + delta(i + 1280)) / 4.0;
                    sq[0] += v * v;
                    sq[1] += (v - around).powi(2);
                    count += 1;
                }
            }
            sq.map(|v| (v / count as f64).sqrt())
        };
        let [covered, first, second, fourth, eighth, last] = [0, 1, 2, 3, 4, 5].map(noise);
        println!("scale={scale} rms and high pass: covered={covered:.2?} reveal={first:.2?} next={second:.2?} fourth={fourth:.2?} eighth={eighth:.2?} 26th={last:.2?}");
        assert!(covered[0] > 4.0, "the screen should be visible");
        assert!(first[0] < covered[0], "the wall should appear at once");
        // The reference under daylight reached 33 RMS and 43 high pass
        // at native resolution, and about 20 at three quarter resolution.
        assert!(first[0] < 15.0 && first[1] < 12.0, "noise on the first visible frame: {first:?}");
    }
}

// The wall is partly shaded by a canopy. A one-voxel strip crosses
// the sky. Each remains still or moves by 0.02 pixel between frames.
// Measure consecutive differences, thin-edge contrast and its centroid.
#[test]
#[ignore = "offscreen motion benchmark, requires a graphics adapter"]
fn still_shade_and_subpixel_edges_share_temporal_coverage() {
    let ctx = GpuContext::new_headless().unwrap();
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let mut src = MemoryAssetSource::new();
    src.insert_text(
        "shade.json",
        r#"{
        "format": "voxel-scene/1", "seed": 42, "environment":{"viewDistance":180},
        "objects": [
          { "id":"wall", "mode":"STATIC", "material":"stone",
            "generator":{"type":"solid","params":{"material":"stone"}},
            "dims":[90,64,2], "position":[-0.447,-0.35,-0.02] },
          { "id":"shade", "mode":"STATIC", "material":"stone",
            "generator":{"type":"solid","params":{"material":"stone"}},
            "dims":[90,2,43], "position":[-0.447,0.35,0.0] },
          { "id":"strip", "mode":"STATIC", "material":"wood",
            "generator":{"type":"solid","params":{"material":"wood"}},
            "dims":[70,1,1], "position":[-0.35,0.617,-0.01] }
        ]
    }"#,
    );
    let scene = tp_scene::load_scene("shade", &src).unwrap();
    renderer.load_scene(&ctx, &scene).unwrap();
    renderer.options.budget.enabled = false;
    renderer.options.post.aa_mode = AaMode::Taa;
    renderer.options.post.bloom = false;
    renderer.options.post.auto_exposure = false;
    renderer.options.sun_map = false;
    renderer.options.sun_bodies = false;
    renderer.objects.temporal_motion = true;
    let camera = Camera::look_at([0.0, 0.0, 1.8], [0.0; 3], 53.130104);
    for scale in [0.0, 0.75] {
        for micro in [false, true] {
            renderer.options.post.reconstruct = scale > 0.0;
            renderer.options.post.reconstruct_scale = if scale > 0.0 { scale } else { 1.0 };
            renderer.frame = 0;
            renderer.post.reset_history(&ctx.queue);
            let mut last = Vec::<u8>::new();
            let mut samples = Vec::new();
            let mut variance = [0.0; 3];
            for frame in 0..160 {
                let t = if micro && frame % 2 == 1 { 0.0002 } else { 0.0 };
                for (id, at) in [("wall", [-0.447 + t, -0.35, -0.02]), ("strip", [-0.35, 0.617 + t, -0.01])] {
                    assert!(renderer.sync_object_pose(id, at, [0.0, 0.0, 0.0, 1.0]));
                }
                renderer.render_frame(&ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0).unwrap();
                if frame < 128 {
                    continue;
                }
                let pixels = target.read_rgba8(&ctx).unwrap();
                let level = |x: usize, y: usize| f64::from(pixels[4 * (y * 320 + x)]);
                let mut moment = 0.0;
                let mut mass = 0.0;
                for x in 135..185 {
                    let sky = 0.5 * (level(x, 23) + level(x, 31));
                    for y in 25..=29 {
                        let contrast = (sky - level(x, y)).abs();
                        mass += contrast;
                        moment += contrast * y as f64;
                    }
                }
                assert!(mass > 50.0);
                samples.push((moment / mass, mass / 50.0));
                if !last.is_empty() {
                    for (n, (x0, x1, y0, y1)) in [(130, 190, 75, 105), (135, 185, 26, 29), (112, 119, 70, 111)].into_iter().enumerate() {
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let change = level(x, y) - f64::from(last[4 * (y * 320 + x)]);
                                variance[n] += change * change / ((x1 - x0) * (y1 - y0)) as f64;
                            }
                        }
                    }
                }
                last = pixels;
            }
            let n = samples.len() as f64;
            let rms = variance.map(|v| (v / (n - 1.0)).sqrt());
            let center = samples.iter().map(|v| v.0).sum::<f64>() / n;
            let spread = (samples.iter().map(|v| (v.0 - center).powi(2)).sum::<f64>() / n).sqrt();
            let contrast = samples.iter().map(|v| v.1).sum::<f64>() / n;
            println!("scale={scale} micro={micro} shade/strip/edge rms={rms:.3?} strip_center_rms={spread:.4} contrast={contrast:.2}");
            // Reject both an erased strip and a return to the raw jitter
            // (0.38 pixels, 48 levels on the strip and 35 at the wall).
            assert!(contrast > 35.0, "thin strip lost its contrast: {contrast}");
            assert!(spread < 0.1, "strip centroid moved by {spread} pixels RMS");
            assert!(rms[0] < 2.0 && rms[1] < 8.0 && rms[2] < 8.0, "unstable lighting or coverage: {rms:?}");
        }
    }
}

/// A wall and a post under a sky, in a haze; no terrain.
fn objects_alone(ctx: &GpuContext, target: &OffscreenTarget, haze: f64) -> VoxelRenderer {
    let mut src = MemoryAssetSource::new();
    let scene = serde_json::json!({
        "format": "voxel-scene/1", "seed": 42, "environment": { "viewDistance": 180, "haze": haze },
        "objects": [
            { "id": "wall", "mode": "STATIC", "material": "stone", "generator": { "type": "solid", "params": { "material": "stone" } }, "dims": [400, 200, 10], "position": [-2.0, -1.0, -0.1] },
            { "id": "post", "mode": "STATIC", "material": "wood", "generator": { "type": "solid", "params": { "material": "wood" } }, "dims": [10, 100, 10], "position": [0.2, -1.0, 0.5] }
        ]
    });
    src.insert_text("alone.json", scene.to_string());
    let mut renderer = VoxelRenderer::new(ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    renderer.load_scene(ctx, &tp_scene::load_scene("alone", &src).unwrap()).unwrap();
    renderer.options.budget.enabled = false;
    renderer.options.sync_timings = true;
    renderer.options.post.auto_exposure = false;
    renderer
}

/// The light grids are the terrain's: without one, each pixel's own memory holds its light from one image to the next, and the picture is the one traced whole.
#[test]
fn a_scene_of_objects_alone_keeps_its_light_from_one_image_to_the_next() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let camera = Camera::look_at([0.3, 0.2, 2.6], [0.0; 3], 53.130104);
    let [kept, whole] = [true, false].map(|kept| {
        let mut renderer = objects_alone(&ctx, &target, 0.0);
        // (the mean of the last images: traced whole, none keeps anything of the one before, and each is noisy)
        let (mut lit, mut mean) = (Vec::new(), vec![0.0f64; 4 * 320 * 180]);
        for frame in 0..48 {
            if !kept {
                renderer.post.prev_cam.valid = false;
            }
            let stats = renderer.render_frame(&ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0).unwrap();
            assert!(frame == 0 || (renderer.params.prev_eye[3] > 1.5) == kept, "image {frame}: {}", renderer.params.prev_eye[3]);
            lit.extend(stats.timings.passes.iter().filter(|t| frame > 20 && t.name == "rays").map(|t| t.last_ms));
            if frame >= 24 {
                mean.iter_mut().zip(target.read_rgba8(&ctx).unwrap()).for_each(|(m, v)| *m += f64::from(v) / 24.0);
            }
        }
        lit.sort_by(f64::total_cmp);
        (mean, lit.get(lit.len() / 2).copied())
    });
    let off = whole.0.iter().zip(&kept.0).map(|(a, b)| (a - b).abs()).sum::<f64>() / whole.0.len() as f64;
    println!("its light traced whole {:?} ms, kept {:?} ms; {off:.2} of 255 apart", whole.1, kept.1);
    assert!(off < 2.0, "{off} apart from the one traced whole");
}

/// The light kept follows: after a cut of the camera, and once a roof is gone, no square of the shade stays lit as it was before (each tile's turn to trace comes one image in two, and
/// what it traces counts).
#[test]
fn a_light_kept_follows_a_cut_and_a_roof_gone() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    // (a deep porch: its wall sees the sky under the roof's edge alone)
    let slab = |id: &str, dims: [i32; 3], position: [f64; 3]| {
        serde_json::json!({ "id": id, "mode": "STATIC", "material": "stone", "generator": { "type": "solid", "params": { "material": "stone" } }, "dims": dims, "position": position })
    };
    let mut objects = vec![
        slab("floor", [1000, 20, 700], [-5.0, -0.2, -4.0]),
        slab("back", [1000, 500, 20], [-5.0, 0.0, -4.0]),
        slab("roof", [1000, 40, 450], [-5.0, 5.0, -4.0]),
    ];
    objects.extend((0..5).map(|k| slab(&format!("post{k}"), [40, 500, 40], [-4.8 + 2.3 * f64::from(k), 0.0, 0.0])));
    let scene = serde_json::json!({ "format": "voxel-scene/1", "seed": 42, "environment": { "viewDistance": 180, "haze": 0.0 }, "objects": objects });
    let mut src = MemoryAssetSource::new();
    src.insert_text("porch.json", scene.to_string());
    let scene = tp_scene::load_scene("porch", &src).unwrap();
    let away = Camera::look_at([0.0, 3.0, 30.0], [0.0, 3.0, 60.0], 14.0);
    let porch = Camera::look_at([0.0, 3.0, 30.0], [0.0, 2.6, 0.0], 14.0);
    // (the means of the picture's squares of 16 pixels)
    let squares = |lit: &[f64]| -> Vec<f64> {
        let mut at = vec![[0.0f64; 2]; 20 * 12];
        for (i, v) in lit.chunks(4).enumerate() {
            let s = &mut at[i % 320 / 16 + 20 * (i / 320 / 16)];
            *s = [s[0] + v[0] + v[1] + v[2], s[1] + 3.0];
        }
        at.iter().map(|s| s[0] / s[1].max(1.0)).collect()
    };
    let apart = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    // (one that looked elsewhere before, or whose roof went at image 40, beside one that saw the same from the start; each square's mean at some images)
    let run = |before: &Camera, roof_goes: Option<usize>| -> Vec<(usize, Vec<f64>)> {
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        renderer.load_scene(&ctx, &scene).unwrap();
        renderer.options.budget.enabled = false;
        renderer.options.post.auto_exposure = false;
        let mut said = Vec::new();
        for frame in 0..160 {
            if roof_goes == Some(frame) {
                assert!(renderer.remove_object("roof"));
            }
            renderer.render_frame(&ctx, if frame < 40 { before } else { &porch }, &target.view, 320, 180, 1.0).unwrap();
            if [39, 41, 48, 64, 80, 159].contains(&frame) {
                let lit = target.read_rgba8(&ctx).unwrap();
                said.push((frame, squares(&lit.into_iter().map(f64::from).collect::<Vec<_>>())));
            }
        }
        said
    };
    let [still, cut, roofless, gone] = [(&porch, None), (&away, None), (&porch, Some(0)), (&porch, Some(40))].map(|(c, r)| run(c, r));
    let off = |a: &[(usize, Vec<f64>)], b: &[(usize, Vec<f64>)]| -> Vec<(usize, f64)> { a.iter().zip(b).map(|(a, b)| (a.0, apart(&a.1, &b.1))).collect() };
    let (cut, gone) = (off(&cut, &still), off(&gone, &roofless));
    let drift = [&still, &roofless].map(|s| apart(&s[3].1, &s[5].1));
    println!("the square the furthest from one who saw the same from the start, image by image, after a cut at 40: {cut:.2?}\nafter a roof gone at 40: {gone:.2?}\nfrom image 64 to 159, nothing moving: {drift:.2?}");
    for (what, off) in [("a cut", &cut), ("a roof gone", &gone)] {
        assert!(off[0].1 > 8.0, "{what} changes nothing: {off:?}");
        assert!(off[4].1 < 5.0 && off[5].1 < 1.0, "after {what}, a square keeps another light: {off:?}");
    }
    // (kept as the average of its neighbours, it spread at each image: a shade's edge a little softer each time)
    assert!(drift.iter().all(|d| *d < 4.0), "a light that nothing moves goes on changing: {drift:?}");
}

/// A scene's haze is seen: the pass that draws it ran, and read it where it was not written.
#[test]
fn a_haze_is_seen() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 320, 180);
    let camera = Camera::look_at([0.3, 0.2, 2.6], [0.0; 3], 53.130104);
    let [clear, hazy] = [0.0, 0.05].map(|haze| {
        let mut renderer = objects_alone(&ctx, &target, haze);
        (renderer.options.volumetric, renderer.options.haze) = (true, true);
        for frame in 0..24 {
            renderer.render_frame(&ctx, &camera, &target.view, 320, 180, frame as f32 / 60.0).unwrap();
        }
        target.read_rgba8(&ctx).unwrap()
    });
    let off = clear.iter().zip(&hazy).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / clear.len() as f64;
    println!("{off:.2} of 255 apart with the haze and without");
    assert!(off > 1.0, "the haze does not show: {off}");
}

/// What a metal that takes nothing sends back of the sun, over every direction, by the lighting's own `ggx`: near the whole of it, polished and seen from over it.
#[test]
fn a_metal_sends_the_sun_back_whole() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    for shader in ["ray_phase42", "ray_phase42_toon"] {
        let code = std::fs::read_to_string(ShaderLibrary::default_dir().join(format!("{shader}.wgsl"))).unwrap().replace('\r', "");
        let from = code.find("fn ggx(").unwrap();
        let own = &code[from..from + code[from..].find("\n}\n").unwrap() + 3];
        let source = format!(
            "struct Rows {{ looksOn: vec4f }};
            @group(0) @binding(0) var<storage, read> P: Rows;
            @group(0) @binding(1) var<storage, read_write> told: array<f32>;
            {own}
            @compute @workgroup_size(1) fn all(@builtin(global_invocation_id) id: vec3u) {{
              let rough = 0.3 + 0.25 * f32(id.x); let l = vec3f(0.0, 1.0, 0.0); var sum = 0.0;
              for (var i = 0; i < 128; i++) {{ for (var j = 0; j < 128; j++) {{
                let y = (f32(i) + 0.5) / 128.0; let turn = 6.2831853 * (f32(j) + 0.5) / 128.0; let r = sqrt(1.0 - y * y);
                sum += y * ggx(l, vec3f(r * cos(turn), y, r * sin(turn)), l, rough, vec3f(1.0)).x;
              }} }}
              told[id.x] = 2.0 * sum / (128.0 * 128.0);
            }}"
        );
        let [now, whole] = [1.0f32, std::f32::consts::PI].map(|on| {
            use wgpu::util::DeviceExt;
            let device = &ctx.device;
            let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&[on, 0.0, 0.0, 0.0]), usage: wgpu::BufferUsages::STORAGE });
            let out = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.as_str().into()) });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("all"), compilation_options: Default::default(), cache: None });
            let entries = [wgpu::BindGroupEntry { binding: 0, resource: rows.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }];
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(2, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &back, 0, 16);
            ctx.queue.submit([enc.finish()]);
            back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
            device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            let told: [f32; 4] = *bytemuck::from_bytes(&back.slice(..).get_mapped_range());
            told
        });
        println!("{shader}: of the sun over it, a metal of roughness 0.3 and 0.55 sends back {:.2?}; whole, {:.2?}", &now[..2], &whole[..2]);
        assert!((0.9..1.02).contains(&whole[0]) && (0.7..1.02).contains(&whole[1]), "{whole:?}");
    }
}
