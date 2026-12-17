//! The fresh water a game gives its land, as it is drawn: over the beach of `scenes/test-shore.json` seen from above, the picture changes where its river and its
//! pool are, to their edges, and nowhere else (`TP_PICTURES=<folder>`: kept, with one seen from the ground).

use std::path::Path;

use tp_game::WorldSync;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FreshWater, FsAssetSource, Lake, River, load_scene};
use tp_world::VoxelWorld;

const W: u32 = 960;
const H: u32 = 540;

#[test]
fn it_is_drawn_to_its_edges_and_nowhere_else() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let water = FreshWater {
        rivers: vec![River { points: vec![[-12.0, -20.0, 3.2, 2.0], [-12.0, 0.0, 2.8, 4.0], [-12.0, 20.0, 2.8, 4.0]] }],
        lakes: vec![Lake { contour: vec![[-6.0, -8.0], [-1.0, -8.0], [-1.0, 8.0], [-3.0, 8.0], [-3.0, 0.0], [-6.0, 0.0]], level: 2.6 }],
    };
    let above = Camera { eye: [-8.0, 22.0, 0.0], yaw: 0.0, pitch: -1.55, fov_deg: 60.0 };
    let aside = Camera { eye: [-4.0, 5.0, 14.0], yaw: -0.35, pitch: -0.25, fov_deg: 70.0 };
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let draw = |fresh: Option<FreshWater>| -> Vec<Vec<u8>> {
        let mut loaded = load_scene("test-shore", &FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))).unwrap();
        (loaded.description.objects, loaded.description.actors) = (Vec::new(), None);
        let name = if fresh.is_some() { "given" } else { "bare" };
        if let Some(f) = fresh {
            loaded.give_fresh_water(f).unwrap();
        }
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        renderer.options.post.aa_mode = AaMode::None;
        renderer.load_scene(&ctx, &loaded).unwrap();
        renderer.warm_up(&ctx, &above, W, H, 64).unwrap();
        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        world.stand_rivers(&loaded);
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &above, W as f64 / H as f64);
        [("above", above), ("aside", aside)]
            .map(|(view, cam)| {
                for _ in 0..80 {
                    sync.objects(&mut world, &mut renderer);
                    sync.water(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
                    renderer.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
                }
                if let Some(d) = std::env::var_os("TP_PICTURES") {
                    target.save_png(&ctx, &Path::new(&d).join(format!("fresh-{view}-{name}.png"))).unwrap();
                }
                target.read_rgba8(&ctx).unwrap()
            })
            .into()
    };
    let (bare, given) = (draw(None), draw(Some(water.clone())));
    let changed = |x: f64, y: f64, z: f64| -> Option<i32> {
        let forward = [0.0, above.pitch.sin(), -above.pitch.cos()];
        let up = [0.0, above.pitch.cos(), above.pitch.sin()];
        let d = [x - above.eye[0], y - above.eye[1], z - above.eye[2]];
        let dot = |a: [f64; 3]| (0..3).map(|k| a[k] * d[k]).sum::<f64>();
        let s = dot(forward) * (above.fov_deg as f64).to_radians().mul_add(0.5, 0.0).tan();
        let (px, py) = ((d[0] / (s * W as f64 / H as f64) + 1.0) * 0.5 * W as f64, (1.0 - dot(up) / s) * 0.5 * H as f64);
        if !(0.0..W as f64).contains(&px) || !(0.0..H as f64).contains(&py) {
            return None;
        }
        let at = 4 * (px as usize + W as usize * py as usize);
        Some((0..3).map(|k| (i32::from(bare[0][at + k]) - i32::from(given[0][at + k])).abs()).sum())
    };
    let (mut wet, mut dry) = (Vec::new(), Vec::new());
    for i in -36..=0 {
        for j in -18..=18 {
            let (x, z) = (f64::from(i) * 0.5 - 0.1, f64::from(j) * 0.5 + 0.1);
            let half = if z < 0.0 { 4.0 + z / 20.0 * 2.0 } else { 4.0 };
            let (beside, level) = ((x + 12.0).abs() - half, if z < 0.0 { 2.8 - z * 0.02 } else { 2.8 });
            let pool = water.lakes[0].holds(x, z);
            let near = [-0.5, 0.0, 0.5].iter().any(|dx| [-0.5, 0.0, 0.5].iter().any(|dz| water.lakes[0].holds(x + dx, z + dz) != pool));
            if beside.abs() < 0.5 || near {
                continue;
            }
            let is = beside < 0.0 || pool;
            let Some(c) = changed(x, if beside < 0.0 { level } else if pool { 2.6 } else { 2.0 }, z) else { continue };
            if is { wet.push(c) } else { dry.push(c) }
        }
    }
    let share = |v: &[i32]| v.iter().filter(|c| **c > 24).count() as f64 / v.len() as f64;
    println!("{} places in it, {:.3} of them changed; {} beside it, {:.3}", wet.len(), share(&wet), dry.len(), share(&dry));
    assert!(wet.len() > 200 && dry.len() > 150 && share(&wet) > 0.97 && share(&dry) < 0.03);
}
