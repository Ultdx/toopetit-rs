//! What a game draws of its own, for the image alone: its particles (`WorldSync::draw_particles`), in the world of one who plays alone or hosts
//! and in a guest's, neither of them having any (`TP_PICTURES=<folder>`: the pictures, kept).

use std::path::Path;

use serde_json::json;
use tp_game::{DustParticle, WorldSync};
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::VoxelWorld;

const W: u32 = 320;
const H: u32 = 180;

/// The scenes' folder, the shore's scene written over.
struct Over(FsAssetSource, String);

impl AssetSource for Over {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == "test-shore.json" { Ok(self.1.clone()) } else { self.0.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.0.read_bytes(path)
    }
}

#[test]
fn a_games_own_particles_are_the_images_alone() {
    let Some(ctx) = GpuContext::for_tests() else { return };
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("test-shore.json")).unwrap()).unwrap();
    v["palette"] = json!([{ "id": "spark", "matter": "light", "look": { "color": [0.2, 0.2, 1.0], "emission": [0.1, 0.1, 1.0], "intensity": 2.0 } }]);
    let mut loaded = load_scene("test-shore", &Over(FsAssetSource::new(dir), serde_json::to_string(&v).unwrap())).unwrap();
    // (the sky alone about them)
    (loaded.description.water, loaded.description.terrain) = (None, None);
    loaded.description.objects.clear();
    let target = OffscreenTarget::new(&ctx.device, W, H);
    let cam = Camera { eye: [0.0, 60.0, 0.0], yaw: 0.0, pitch: 0.0, fov_deg: 60.0 };
    for guest in [false, true] {
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        renderer.options.post.aa_mode = AaMode::None;
        renderer.load_scene(&ctx, &loaded).unwrap();
        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        if guest {
            world.make_mirror();
        }
        let spark = world.palette.material_index("spark").unwrap();
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
        let mut image = |tints: &[u32], name: &str| {
            for _ in 0..8 {
                sync.water(&ctx, &mut renderer, &mut world, &cam, W as f64 / H as f64);
                sync.draw_particles(&ctx, &mut renderer, |out| {
                    assert!(out.is_empty());
                    out.extend(tints.iter().enumerate().map(|(k, &tint)| DustParticle {
                        p0: glam::Vec3::new(k as f32 * 0.3 - 0.3, 60.0, -1.0),
                        v0: glam::Vec3::ZERO,
                        t0: 0,
                        die: 600,
                        material: spark,
                        size: 10.0,
                        rest: true,
                        tint,
                    }));
                });
                renderer.render_frame(&ctx, &cam, &target.view, W, H, 0.0).unwrap();
                assert!(world.debris.particles.is_empty() && world.particle_segments().is_empty(), "the world has none");
            }
            if let Some(d) = std::env::var_os("TP_PICTURES") {
                target.save_png(&ctx, &Path::new(&d).join(format!("particles-{guest}-{name}.png"))).unwrap();
            }
            target.read_rgba8(&ctx).unwrap()
        };
        let red = DustParticle::tint_of([1.0, 0.05, 0.05]);
        let without = image(&[], "without");
        let with = image(&[0, red, red | DustParticle::TINT_GLOWS], "with");
        let after = image(&[], "after");
        let changed = |b: &[u8]| without.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24)).count();
        // (at 1 m, 0.3 m apart: 47 pixels)
        let at = |k: i32| {
            let i = (4 * (W as i32 * (H as i32 / 2) + W as i32 / 2 + (k - 1) * 47)) as usize;
            [with[i], with[i + 1], with[i + 2]]
        };
        eprintln!("guest {guest}: {} pixels with them, {} after; its matter's {:?}, tinted {:?}, its light too {:?}", changed(&with), changed(&after), at(0), at(1), at(2));
        assert!(changed(&with) > 300 && changed(&after) < 20);
        // (a tint is the matter's colour in the light, and that of the light it gives where asked)
        assert!(at(0)[2] > at(0)[0] && at(1)[2] > at(1)[0], "the matter gives its own light");
        assert!(at(2)[0] > at(2)[2], "the light it gives is red");
    }
}
