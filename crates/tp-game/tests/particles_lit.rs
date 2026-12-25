//! A flying cube is lit as an object of the same matter beside it: the sun on the face turned to it, the sky, and the sun the ground sends back
//! (`TP_PICTURES=<folder>`: the pictures, kept).

use std::path::Path;

use serde_json::json;
use tp_game::{DustParticle, WorldSync};
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::VoxelWorld;

const W: u32 = 320;
const H: u32 = 180;

/// The scenes' folder, with one more.
struct OneMore(FsAssetSource, String);

impl AssetSource for OneMore {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "one-more.json" { Ok(self.1.clone()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

#[test]
fn a_flying_cube_is_lit_as_an_object_beside_it() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("test-materials.json")).unwrap()).unwrap();
    // A pale ground.
    v["palette"] = json!([
        { "id": "pale", "matter": "stone", "look": { "color": [0.9, 0.9, 0.86], "roughness": 0.95 } },
        { "id": "red", "matter": "stone", "look": { "color": [0.7, 0.08, 0.08], "roughness": 0.95 } }
    ]);
    v["terrain"]["material"] = json!("pale");
    (v["terrain"]["generator"]["params"]["surface"], v["terrain"]["generator"]["params"]["under"]) = (json!("pale"), json!("pale"));
    let block = |id: &str, dims: [i32; 3], at: [f64; 3]| json!({ "id": id, "name": id, "mode": "STATIC", "generator": { "type": "solid" }, "material": "red", "dims": dims, "position": at });
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let cam = Camera { eye: [0.0, 0.6, 1.2], yaw: 0.0, pitch: 0.0, fov_deg: 60.0 };
    let cube = || block("cube", [10; 3], [-0.35, 0.55, -0.05]);
    for (shaded, sun, objects) in [
        // (the sun behind the eye, then ahead: the face one sees is turned to it, then from it)
        ("sunlit", 0.7, vec![cube()]),
        ("against", -0.7, vec![cube()]),
        // (under a roof 3 m wide: what light there is comes from the ground around)
        ("roofed", -0.7, vec![cube(), block("roof", [300, 10, 300], [-1.5, 1.6, -1.5])]),
    ] {
        v["objects"] = json!(objects);
        v["environment"]["sun"] = json!([0.0, 0.7, sun]);
        let loaded = load_scene("one-more", &OneMore(FsAssetSource::new(dir), v.to_string())).unwrap();
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        renderer.options.post.aa_mode = AaMode::None;
        renderer.load_scene(&ctx, &loaded).unwrap();
        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        let red = world.palette.material_index("red").unwrap();
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
        for _ in 0..240 {
            sync.water(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
            sync.draw_particles(&ctx, &mut renderer, |out| {
                out.push(DustParticle { p0: glam::Vec3::new(0.3, 0.6, 0.0), v0: glam::Vec3::ZERO, t0: 0, die: 600, material: red, size: 10.0, rest: true, tint: 0 });
            });
            renderer.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("particle-lit-{shaded}.png"))).unwrap();
        }
        let seen = target.read_rgba8(&ctx).unwrap();
        // (0.3 m aside, 1.15 m ahead: 40 pixels; the mean of the 5 × 5 pixels at the middle of each)
        let mean = |x: i32| -> [f64; 3] {
            let mut sum = [0.0; 3];
            for (dx, dy) in (-2..=2).flat_map(|a| (-2..=2).map(move |b| (a, b))) {
                let i = (4 * ((H as i32 / 2 + dy) * W as i32 + W as i32 / 2 + x + dx)) as usize;
                (0..3).for_each(|k| sum[k] += f64::from(seen[i + k]) / 25.0);
            }
            sum
        };
        let (object, flying) = (mean(-40), mean(40));
        eprintln!("{shaded}: the object {object:.1?}, the flying cube {flying:.1?}");
        assert!(object[0] > 2.0 * object[1], "the red of the object is looked at: {object:.1?}");
        // (levels of the image, whose curve halves a difference of light: within 15 % of light)
        assert!((flying[0] - object[0]).abs() < 0.08 * object[0] + 4.0, "the object {object:.1?}, the flying cube {flying:.1?}");
    }
}
