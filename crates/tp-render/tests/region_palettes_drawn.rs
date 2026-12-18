//! The regions of a terrain drawn in their own looks (`docs/architecture/palette.md`, step 2): the same byte red in one zone and blue in another,
//! its matter's look where no region is; and what reading the region costs a frame (`TP_PICTURES=<folder>`: the pictures, kept).

use std::path::Path;

use serde_json::json;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

const W: u32 = 640;
const H: u32 = 360;

#[test]
fn each_region_draws_its_own_look_on_a_shared_byte() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        return eprintln!("the landscape's relief not found: skipped");
    }
    let Some(ctx) = GpuContext::for_tests() else { return };
    let base = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    // (its ground of the regions' byte everywhere, without plants: red in its forest, blue where it is dry, its grass's look elsewhere)
    let with = |regions: bool| {
        let mut s = base.clone();
        let t = s.description.terrain.as_mut().unwrap();
        t.scatter = None;
        let params = &mut t.generator.params;
        params.insert("surface".into(), json!("moss"));
        params.insert("strata".into(), json!([]));
        params.remove("steep");
        let entries = |id: &str, c: [f64; 3]| json!([{ "id": id, "matter": "p-grass", "look": { "color": c } }]);
        let mut zones = vec![json!({ "zone": "forest", "entries": entries("moss", [0.9, 0.05, 0.05]) })];
        if regions {
            zones.push(json!({ "zone": "b-dry", "entries": entries("dry-moss", [0.05, 0.05, 0.9]) }));
        } else {
            // (the same byte, no region but one that lies nowhere)
            zones = vec![json!({ "zone": "nowhere", "entries": entries("moss", [0.9, 0.05, 0.05]) })];
        }
        t.palettes = Some(serde_json::from_value(json!(zones)).unwrap());
        // (a scene's palette made again with them)
        let mut p = tp_voxel::Palette::new();
        tp_scene::apply_scene_palette(&s.description, &mut p).unwrap();
        s.palette = p;
        s
    };
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let cam = Camera::look_at([0.0, 1600.0, 0.0], [1500.0, 0.0, 1500.0], 60.0);
    let mut seen = |scene: &tp_scene::LoadedScene, name: &str| {
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        r.options.post.aa_mode = AaMode::None;
        r.load_scene(&ctx, scene).unwrap();
        r.warm_up(&ctx, &cam, W, H, 30).unwrap();
        let mut gpu = Vec::new();
        for k in 0..240 {
            let s = r.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
            if k >= 120 {
                gpu.push(s.timings.total_gpu_ms);
            }
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("regions-{name}.png"))).unwrap();
        }
        let image = target.read_rgba8(&ctx).unwrap();
        let px: Vec<[u32; 3]> = image.chunks(4).map(|c| [c[0], c[1], c[2]].map(u32::from)).collect();
        let red = px.iter().filter(|c| c[0] > 2 * c[1].max(c[2]) && c[0] > 60).count() as f64 / px.len() as f64;
        let blue = px.iter().filter(|c| c[2] > 2 * c[0].max(c[1]) && c[2] > 60).count() as f64 / px.len() as f64;
        gpu.sort_by(f64::total_cmp);
        (red, blue, gpu[gpu.len() / 2])
    };
    let (red, blue, ms) = seen(&with(true), "two");
    let (red0, blue0, ms0) = seen(&with(false), "none");
    println!("two regions: {:.1} % red, {:.1} % blue, {ms:.2} ms; none here: {:.1} % red, {:.1} % blue, {ms0:.2} ms", 100.0 * red, 100.0 * blue, 100.0 * red0, 100.0 * blue0);
    assert!(red > 0.01 && blue > 0.01, "each region's look: {red} {blue}");
    assert!(red0 < 0.001 && blue0 < 0.001, "the matter's look where no region is: {red0} {blue0}");
}

/// What the regions cost: a land without them, with two, and with five of 180 entries each (1 087 looks in all), the card's time of a frame and the
/// tables' memory, each twice in turn (`cargo test -- --ignored`).
#[test]
#[ignore]
fn what_regions_cost() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let Some(ctx) = GpuContext::for_tests() else { return };
    let base = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    let with = |zones: Option<Vec<(&str, usize)>>| {
        let mut s = base.clone();
        let t = s.description.terrain.as_mut().unwrap();
        t.scatter = None;
        let Some(zones) = zones else {
            return s;
        };
        let params = &mut t.generator.params;
        params.insert("surface".into(), json!("forest-0"));
        params.insert("strata".into(), json!([]));
        params.remove("steep");
        let matters = ["p-grass", "p-bark", "p-foliage", "sand"];
        let regions: Vec<serde_json::Value> = zones
            .iter()
            .map(|(zone, n)| {
                let entries: Vec<serde_json::Value> = (0..*n)
                    .map(|k| json!({ "id": format!("{zone}-{k}"), "matter": matters[k % 4], "look": { "color": [0.2 + 0.003 * k as f64, 0.5, (zone.len() % 7) as f64 * 0.1] } }))
                    .collect();
                json!({ "zone": zone, "entries": entries })
            })
            .collect();
        t.palettes = Some(serde_json::from_value(json!(regions)).unwrap());
        let mut p = tp_voxel::Palette::new();
        tp_scene::apply_scene_palette(&s.description, &mut p).unwrap();
        s.palette = p;
        s
    };
    let target = OffscreenTarget::new(&ctx.device, 1280, 720);
    let cam = Camera::look_at([0.0, 1600.0, 0.0], [1500.0, 0.0, 1500.0], 60.0);
    let five: Vec<(&str, usize)> = ["forest", "b-wet", "b-plain", "b-dry", "b-slope"].iter().map(|z| (*z, 180)).collect();
    let scenes = [("none", with(None)), ("two", with(Some(vec![("forest", 4), ("b-dry", 4)]))), ("five", with(Some(five)))];
    for round in 0..2 {
        for (name, scene) in &scenes {
            let looks = scene.palette.looks().len() + scene.palette.own().iter().map(|o| o.entries.len()).sum::<usize>();
            let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
            r.options.post.aa_mode = AaMode::None;
            r.load_scene(&ctx, scene).unwrap();
            r.warm_up(&ctx, &cam, 1280, 720, 30).unwrap();
            let mut gpu = Vec::new();
            for k in 0..300 {
                let s = r.render_frame(&ctx, &cam, &target.view, 1280, 720, 0.0).unwrap();
                if k >= 120 {
                    gpu.push(s.timings.total_gpu_ms);
                }
            }
            gpu.sort_by(f64::total_cmp);
            println!("round {round}, {name}: {} entries, {looks} looks; the card {:.3} ms a frame (median); tables and map {:.2} MB", scene.palette.len(), gpu[gpu.len() / 2], r.objects.own_bytes() as f64 / 1e6);
        }
    }
}
