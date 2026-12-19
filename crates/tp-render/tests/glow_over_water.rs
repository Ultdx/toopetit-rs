//! A thin glowing ring 2 m over a calm sea, seen from behind at a man's height, nearly level: its reflection in the water stands under the water's
//! line, as a mirror's, not between the ring and the water (`TP_PICTURES=<folder>`: the pictures, kept; `cargo test -- --ignored`).

use std::path::Path;

use serde_json::json;
use tp_render::{AaMode, Camera, GpuContext, OffscreenTarget, SeaMapData, ShaderLibrary, VoxelRenderer};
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
            "root": { "op": "clip", "min": [0, 0, 0], "max": [28, 2, 28], "child": { "op": "torus", "radius": 12, "tube": 1, "material": "halo", "transform": { "position": [14, 1, 14] } } } });
        v["objects"].as_array_mut().unwrap().push(json!({ "id": "ring", "prefab": "ring", "mode": "STATIC", "material": "halo", "position": [15.0, 2.0, 0.0] }));
        // A wall beyond the ring for the reflected ray to meet. Keep a little swell so the weather is active.
        v["objects"][2]["position"] = json!([10, -2, 32]);
        v["objects"][2]["dims"] = json!([1000, 1000, 40]);
        v["environment"]["weather"] = json!({ "sea": 0.01 });
        let scene = load_scene("test-shore", &Over(FsAssetSource::new(dir), serde_json::to_string(&v).unwrap())).unwrap();
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        r.options.post.aa_mode = AaMode::None;
        r.load_scene(&ctx, &scene).unwrap();
        // load_scene clears the water. A game normally supplies its map at the first step.
        let map = SeaMapData { level: 0.0, x0: -64.0, z0: -64.0, cell: 32.0, nx: 4, nz: 4, mask: &[255; 16], shore: &[50.0; 16] };
        r.water.set_sea(&ctx.device, &ctx.queue, Some(map));
        let cam = Camera::look_at([15.1, 1.75, -2.5], [15.1, 1.2, 12.0], 60.0);
        r.warm_up(&ctx, &cam, 960, 540, 20).unwrap();
        for _ in 0..15 {
            r.render_frame(&ctx, &cam, &target.view, 960, 540, 0.0).unwrap();
        }
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            target.save_png(&ctx, &Path::new(&d).join(format!("ring-{name}.png"))).unwrap();
        }
    }
}

/// A patch of water 10 m ahead of the eye, which is 5 m up. The reflected ray meets a green bank 20 m from the eye.
/// Halfway through its last step it projects onto row 131, where a red strip can hide the bank from the eye.
/// The strip is either in front of the water, or beyond the water but well short of the ray. Neither is a hit.
#[test]
fn refining_a_reflection_keeps_the_bank_behind_a_foreground_strip() {
    use wgpu::util::{DeviceExt, TextureDataOrder};
    let Some(ctx) = GpuContext::for_tests() else { return };
    let sea = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/sea.wgsl");
    let source = std::fs::read_to_string(sea).unwrap();
    let walk = &source[source.find("fn seenAt(").unwrap()..source.find("fn mirrorHash(").unwrap()];
    // Four columns of one image: the bank alone, the two strips, open sky. Each ray sees its own column.
    let code = format!(r#"
        struct Params {{ eye: vec4f, extras: vec4f, jitter: vec4f }}
        struct View {{ viewProjection: mat4x4f }}
        const P = Params(vec4f(0, 5, 0, 1), vec4f(1), vec4f(0));
        var<private> V: View;
        @group(0) @binding(0) var sceneCopy: texture_2d<f32>;
        @group(0) @binding(1) var<storage, read_write> out: array<vec4f, 4>;
        {walk}
        @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3u) {{
          let x = f32(id.x) * 0.5 - 0.75;
          V.viewProjection = mat4x4f(vec4f(1,0,0,0), vec4f(0,1,0,0), vec4f(x,0,1,1), vec4f(0));
          let p = vec3f(0,0,10);
          out[id.x] = waterReflection(p, normalize(vec3f(0,5,10)), distance(p, P.eye.xyz), 0.5);
        }}"#);
    let module = ShaderLibrary::compile_inline(&ctx.device, "reflection", &code).unwrap();
    let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
    });
    // The scene copy holds colour and distance in binary16: 1, 20, 65504 (sky), 2 and 12.
    let mut image = [[[0u16, 0x3c00, 0, 0x4d00]; 4]; 256];
    for row in &mut image {
        row[3] = [0, 0, 0x3c00, 0x7bff];
    }
    image[131][1] = [0x3c00, 0, 0, 0x4000];
    image[131][2] = [0x3c00, 0, 0, 0x4a00];
    let texture = ctx.device.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: 4, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    }, TextureDataOrder::LayerMajor, bytemuck::cast_slice(&image));
    let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&texture.create_view(&Default::default())) },
            wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
        ],
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);
    let bytes = ctx.read_buffer_sync(&out, 0, 64).unwrap();
    let hits: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    assert!(hits[..3].iter().all(|h| h[1] == 1.0 && h[3] > 0.9), "bank, strip at 2 m, strip at 12 m, sky: {hits:?}");
    assert_eq!(hits[3][3], 0.0, "sky");
}
