//! The plants near the eye lean in the wind (`RenderOptions::lean_plants`, `leaning.rs`): the way it blows, more at their top than at their foot; nothing without a
//! wind (`TP_PICTURES=<folder>`: the pictures, kept).

use std::path::{Path, PathBuf};

use serde_json::json;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, LoadedScene, SceneError, load_scene};

const SIZE: [u32; 2] = [960, 540];

/// The scenes' folder, the plants' scene written over.
struct Over(FsAssetSource, String);

impl AssetSource for Over {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "test-plants.json" { Ok(self.1.clone()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

/// The plants' scene, its weather and its leaves' sway told.
fn windy(speed: f64, dir: f64, gust: f64, sway: f64) -> LoadedScene {
    let scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(scenes.join("test-plants.json")).unwrap()).unwrap();
    v["environment"]["weather"] = json!({ "wind": speed, "windDir": dir, "gust": gust, "sea": 0.01 });
    for m in v["palette"].as_array_mut().unwrap() {
        if m["matter"] == "foliage" {
            // (`TP_TREES=0`: the bushes' and the grass's leaves alone)
            let still = std::env::var("TP_TREES").is_ok_and(|v| v == "0") && m["id"].as_str().unwrap().starts_with("pine");
            m["look"]["sway"] = json!(if still { 0.0 } else { sway });
        }
    }
    load_scene("test-plants", &Over(FsAssetSource::new(&scenes), serde_json::to_string(&v).unwrap())).unwrap()
}

/// The plants' scene in a wind of `speed` m/s toward `dir` (radians), its leaves swaying by `sway`: its largest mastic bush seen from the side, a metre over its foot,
/// the images asked for (how far the plants lean), the bush's height (m).
fn bush(ctx: &GpuContext, [speed, dir, sway]: [f64; 3], leans: &[f32], name: &str) -> (Vec<Vec<u8>>, f64) {
    let loaded = windy(speed, dir, 0.0, sway);
    let target = OffscreenTarget::new(&ctx.device, SIZE[0], SIZE[1]);
    let mut r = VoxelRenderer::new(ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    r.options.post.aa_mode = AaMode::None;
    let mut cam: Camera = r.load_scene(ctx, &loaded).unwrap();
    let about = loaded.description.camera.as_ref().unwrap().target;
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    let o = rt.origin;
    let mid = [0, 1, 2].map(|a| (about[a] - o[a]) * 100.0);
    let bush = rt.job.instances_in_lod(mid.map(|v| v - 3000.0), mid.map(|v| v + 3000.0), 60, false).into_iter().filter(|s| s.rule_index == 1).max_by(|a, b| (a.hi[1] - a.lo[1]).total_cmp(&(b.hi[1] - b.lo[1]))).expect("a bush");
    let at = [0, 2].map(|a| o[a] + 0.005 * (bush.lo[a] + bush.hi[a]));
    let ground = rt.surface_at(at[0], at[1]).unwrap();
    (cam.eye, cam.yaw, cam.pitch, cam.fov_deg) = ([at[0], ground + 1.0, at[1] + 3.2], 0.0, 0.0, 60.0);
    r.warm_up(ctx, &cam, SIZE[0], SIZE[1], 16).unwrap();
    let mut first = true;
    let shots = leans
        .iter()
        .map(|&lean| {
            r.options.lean_plants = lean;
            for _ in 0..if std::mem::take(&mut first) { 200 } else { 12 } {
                r.render_frame(ctx, &cam, &target.view, SIZE[0], SIZE[1], 2.0).unwrap();
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            if let Some(d) = std::env::var_os("TP_PICTURES") {
                target.save_png(ctx, &Path::new(&d).join(format!("{name}-{lean}.png"))).unwrap();
            }
            target.read_rgba8(ctx).unwrap()
        })
        .collect();
    (shots, 0.01 * (bush.hi[1] - bush.lo[1]))
}

/// The share of the pixels that differ from one image to the other.
fn differ(a: &[u8], b: &[u8]) -> f64 {
    a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24)).count() as f64 / f64::from(SIZE[0] * SIZE[1])
}

/// What is a leaf's colour here, and what is the trunk's, in the shade of its leaves.
fn leaf([r, g, b]: [i32; 3]) -> bool {
    g > r + 3 && g > b + 15
}
fn wood([r, g, b]: [i32; 3]) -> bool {
    r >= g + 7 && r + g + b < 150
}

/// How many pixels to the right what is `of` a colour (the leaves, the wood) `a` shows in the rows `rows`, about the image's middle, are in `b`: by which of the pixels are of a leaf, the colours of
/// two leaves side by side being as far apart as those of a leaf and of what is behind it.
fn moved(a: &[u8], b: &[u8], rows: std::ops::Range<usize>, of: fn([i32; 3]) -> bool) -> i32 {
    let is = |v: &[u8], x: i32, y: usize| of(std::array::from_fn(|k| i32::from(v[4 * (x as usize + y * SIZE[0] as usize) + k])));
    let apart = |s: i32| rows.clone().map(|y| (360..600).filter(|&x| is(a, x, y) != is(b, x + s, y)).count()).sum::<usize>();
    (-40..=40).min_by_key(|&s| apart(s)).unwrap()
}

#[test]
fn the_leaves_lean_the_way_the_wind_blows() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let mut tops = Vec::new();
    for (dir, name) in [(0.0, "wind-right"), (std::f64::consts::PI, "wind-left")] {
        let (shots, high) = bush(&ctx, [12.0, dir, 1.0], &[0.0, 14.0, 0.0], name);
        assert!(differ(&shots[0], &shots[1]) > 0.02 && differ(&shots[0], &shots[2]) < 0.001, "as before once they lean no more");
        // (a metre at 3.2 m: 146 pixels; the eye's height in the middle)
        let row = |up: f64| (270.0 - 146.0 * (up - 1.0)).clamp(0.0, 539.0) as usize;
        // (its trunk by its colour, where it leaves the ground: the leaves seen that low are nearer the eye than it, and a hand's height up)
        let (top, foot) = (moved(&shots[0], &shots[1], row(0.8 * high)..row(0.5 * high), leaf), moved(&shots[0], &shots[1], row(0.03)..row(-0.03), wood));
        println!("{name}: a bush of {high:.2} m, its top moved by {top} pixels, its trunk's foot by {foot}");
        assert!(top.abs() >= 4 && 3 * foot.abs() <= top.abs(), "its top moved by {top} pixels, its trunk's foot by {foot}");
        tops.push(top);
    }
    assert!(tops[0] > 0 && tops[1] < 0, "{tops:?} pixels, in a wind to the right, then to the left");
}

#[test]
fn nothing_leans_without_a_wind_or_leaves_that_sway() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    for (wind, name) in [([0.0, 0.0, 1.0], "no-wind"), ([12.0, 0.0, 0.0], "no-sway")] {
        // (two images of the same differ by the shadows still being made: no more than those)
        let (shots, _) = bush(&ctx, wind, &[0.0, 0.0, 14.0], name);
        let [same, asked] = [0, 1].map(|k| differ(&shots[k], &shots[k + 1]));
        println!("{name}: {same:.5} of the pixels differ between two images of the same, {asked:.5} once asked to lean");
        assert!(asked <= same.max(0.0001), "{name}: the same image");
    }
}

/// What it costs and how it looks as it moves, the smoothing over the images on (`cargo test --release -- --ignored --nocapture`, on a calm machine): the card's time
/// still, leaning, still, leaning, in three views; and with `TP_PICTURES`, eight images a tenth of a second apart of each.
#[test]
#[ignore]
fn what_it_costs_and_how_it_moves() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let (w, h) = (1280, 720);
    let speed = std::env::var("TP_WIND").ok().and_then(|v| v.parse().ok()).unwrap_or(12.0);
    // (`TP_REACH`: how far they lean; 0, still all along: the engine's cost without it, told against another's shaders)
    let reach = std::env::var("TP_REACH").ok().and_then(|v| v.parse().ok()).unwrap_or(14.0f32);
    let loaded = windy(speed, 0.3, 0.4, 1.0);
    let target = OffscreenTarget::new(&ctx.device, w, h);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    let mut cam: Camera = r.load_scene(&ctx, &loaded).unwrap();
    let about = loaded.description.camera.as_ref().unwrap().target;
    let rt = r.tree_lod.terrain.as_mut().unwrap();
    let o = rt.origin;
    let mid = [0, 1, 2].map(|a| (about[a] - o[a]) * 100.0);
    let mut places = Vec::new();
    let all = rt.job.instances_in_lod(mid.map(|v| v - 3000.0), mid.map(|v| v + 3000.0), 60, false);
    for rule in [1, 0] {
        let Some(s) = all.iter().filter(|s| s.rule_index == rule).max_by(|a, b| (a.hi[1] - a.lo[1]).total_cmp(&(b.hi[1] - b.lo[1]))) else { continue };
        let at = [0, 2].map(|a| o[a] + 0.005 * (s.lo[a] + s.hi[a]));
        places.push((at, rt.surface_at(at[0], at[1] + 3.0).unwrap(), 0.01 * (s.hi[1] - s.lo[1])));
    }
    for (name, k, back, up, pitch) in [("bush", 0, 3.0, 1.2, -0.05), ("scrub", 0, 5.0, 1.7, -0.45), ("tree", 1, 6.0, 1.7, 0.25), ("walk", 0, 9.0, 1.7, -0.08)] {
        let Some(&(at, ground, high)) = places.get(k) else { continue };
        (cam.eye, cam.yaw, cam.pitch, cam.fov_deg) = ([at[0], ground + up, at[1] + back], 0.0, pitch, 60.0);
        r.options.lean_plants = 0.0;
        r.warm_up(&ctx, &cam, w, h, 16).unwrap();
        let mut time = 1.0;
        let mut frames = |r: &mut VoxelRenderer, n: usize, lean: f32, shots: bool| {
            r.options.lean_plants = lean;
            let mut parts: std::collections::BTreeMap<String, f64> = Default::default();
            for f in 0..n {
                time += 1.0 / 60.0;
                let s = r.render_frame(&ctx, &cam, &target.view, w, h, time as f32).unwrap();
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                *parts.entry("all".into()).or_default() += s.timings.total_gpu_ms / n as f64;
                for p in &s.timings.passes {
                    *parts.entry(p.name.clone()).or_default() += p.last_ms / n as f64;
                }
                if let Some(d) = std::env::var_os("TP_PICTURES").filter(|_| shots && f + 48 >= n && (n - 1 - f) % 6 == 0) {
                    target.save_png(&ctx, &Path::new(&d).join(format!("{name}-{lean}-{}.png", (n - 1 - f) / 6))).unwrap();
                }
            }
            parts
        };
        frames(&mut r, 240, 0.0, false);
        frames(&mut r, 20, reach, false);
        let runs: Vec<_> = [0.0, reach, 0.0, reach].iter().enumerate().map(|(i, &l)| (frames(&mut r, 20, l, false), frames(&mut r, 90, l, i > 1)).1).collect();
        println!("{name} ({high:.1} m high), wind {speed} m/s over {reach} m, ms of the card still | leaning | still | leaning");
        for p in ["all", "view", "taa"] {
            println!("  {p:>5}: {}", runs.iter().map(|m| format!("{:6.2}", m.get(p).copied().unwrap_or(f64::NAN))).collect::<Vec<_>>().join(" "));
        }
    }
}
