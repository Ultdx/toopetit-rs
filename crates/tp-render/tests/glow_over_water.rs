//! A thin glowing ring 2 m over a calm sea, seen from behind at a man's height, nearly level: its reflection in the water stands under the water's
//! line, as a mirror's, not between the ring and the water (`TP_PICTURES=<folder>`: the pictures, kept; `cargo test -- --ignored`).

use std::path::Path;

use serde_json::json;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};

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
#[ignore]
fn a_glowing_ring_over_the_water() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let Some(ctx) = GpuContext::for_tests() else { return };
    let target = OffscreenTarget::new(&ctx.device, 960, 540);
    for (name, look) in [
        ("glowing", json!({ "color": [1.0, 0.75, 0.3], "emission": [1.0, 0.62, 0.18], "intensity": 5.0 })),
        ("white", json!({ "color": [0.93, 0.98, 1.0] })),
    ] {
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("test-shore.json")).unwrap()).unwrap();
        v["palette"] = json!([{ "id": "halo", "matter": "light", "look": look }]);
        v["prefabs"]["ring"] = json!({ "format": "voxel-object", "version": 1, "bounds": { "min": [0, 0, 0], "max": [28, 2, 28] },
            "root": { "op": "clip", "min": [0, 0, 0], "max": [28, 2, 28], "child": { "op": "torus", "radius": 12, "tube": 1, "material": "halo" } } });
        v["objects"].as_array_mut().unwrap().push(json!({ "id": "ring", "prefab": "ring", "mode": "STATIC", "material": "halo", "position": [15.0, 2.0, 0.0] }));
        let scene = load_scene("test-shore", &Over(FsAssetSource::new(dir), serde_json::to_string(&v).unwrap())).unwrap();
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        r.options.post.aa_mode = AaMode::None;
        r.load_scene(&ctx, &scene).unwrap();
        let cam = Camera::look_at([15.1, 1.75, -2.5], [15.1, 1.2, 12.0], 60.0);
        r.warm_up(&ctx, &cam, 960, 540, 20).unwrap();
        for _ in 0..60 {
            r.render_frame(&ctx, &cam, &target.view, 960, 540, 0.0).unwrap();
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("ring-{name}.png"))).unwrap();
        }
    }
}
