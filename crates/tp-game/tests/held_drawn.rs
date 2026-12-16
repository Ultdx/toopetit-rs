//! Each tool as the eyes of who holds it see it: the same picture whichever way they look (`TP_PICTURES=<folder>`: kept, to be looked at).

use std::path::Path;

use tp_game::WorldSync;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::held::{HeldKind, hold_tool};
use tp_sdk::game::input::View;
use tp_sdk::game::torches::TorchLook;
use tp_world::VoxelWorld;

const W: u32 = 480;
const H: u32 = 270;

#[test]
fn a_tool_is_held_the_same_whichever_way_one_looks() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let mut loaded = load_scene("test-shore", &FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))).unwrap();
    // (the sky alone about it)
    (loaded.description.water, loaded.description.terrain) = (None, None);
    loaded.description.objects.clear();
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
    renderer.options.post.aa_mode = AaMode::None;
    renderer.load_scene(&ctx, &loaded).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let eye = glam::DVec3::new(0.0, 60.0, 0.0);
    let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &Camera { eye: eye.to_array(), ..Default::default() }, W as f64 / H as f64);
    spawn_character(&mut world, "hero", "human", Some("idle"), eye - glam::DVec3::Y * 30.0, 0.0).unwrap();
    for kind in HeldKind::ALL {
        let tool = hold_tool(&mut world, "hero", kind, Some("wood"), &TorchLook::default()).unwrap();
        let mut seen: Vec<[f64; 4]> = Vec::new();
        for (k, (yaw, pitch)) in [(0.0f64, 0.0), (1.5708, 0.0), (2.5, 0.0), (0.7, -0.8)].into_iter().enumerate() {
            let v = View { eye, yaw, pitch };
            let right = glam::DVec3::new(yaw.cos(), 0.0, yaw.sin());
            assert!(tool.pose_first_person(&mut world, eye, v.forward(), right, right.cross(v.forward()), 0.0));
            let cam = Camera { eye: eye.to_array(), yaw, pitch, fov_deg: 60.0 };
            for _ in 0..6 {
                sync.objects(&mut world, &mut renderer);
                renderer.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
            }
            if let Some(d) = std::env::var_os("TP_PICTURES") {
                target.save_png(&ctx, &Path::new(&d).join(format!("{}-{k}.png", kind.name()))).unwrap();
            }
            // (where it is in the image: the box of what is no sky)
            let image = target.read_rgba8(&ctx).unwrap();
            let sky = |p: &[u8]| p[2] as i32 > p[0] as i32 + 24 && p[2] > 120;
            let mut at = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for (n, _) in image.chunks_exact(4).enumerate().filter(|(_, p)| !sky(p)) {
                let (x, y) = ((n as u32 % W) as f64, (n as u32 / W) as f64);
                at = [at[0].min(x), at[1].min(y), at[2].max(x), at[3].max(y)];
            }
            seen.push(at);
        }
        println!("{}: {seen:?}", kind.name());
        let [x0, y0, x1, y1] = seen[0];
        assert!(x0 > W as f64 * 0.5 && x1 < W as f64 && y0 > H as f64 * 0.2 && (x1 - x0) * (y1 - y0) > 1500.0, "{}: to the right and low, {:?}", kind.name(), seen[0]);
        assert!(seen.iter().all(|s| (0..4).all(|k| (s[k] - seen[0][k]).abs() <= 2.0)), "{}: {seen:?}", kind.name());
        tool.put_away(&mut world);
    }
}
