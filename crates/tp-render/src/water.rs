//! Phase 18 water passes (`renderer.ts` water pass): the image copied, then under the water (the eye below the sea),
//! the lava (opaque, writing its depth), the sea (rings of quads around the eye, cut by its map) and the shallow water's
//! columns (`water.wgsl`, 30 vertices an instance), each pixel seeing what is behind it through the water it crosses.
//!
//! The pass knows nothing of the simulation: it takes the instances of the water and lava tiles (`WATER_FLOATS` floats a
//! column, 256 columns a tile, packed by `tp-physics::ShallowWater::build_tile_instances`) and the sea's map.

use rustc_hash::FxHashMap;

use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// Floats per water/lava column instance (`shallow.ts:WATER_FLOATS`).
pub const WATER_FLOATS: usize = 12;
/// Floats of one tile's instances.
pub const TILE_FLOATS: usize = 256 * WATER_FLOATS;
/// The sea's rings of `64 × 64` quads around the eye (`renderer.ts:SEA_RINGS`).
const SEA_RINGS: u32 = 8;
/// `struct View` of the water shaders: a matrix, `now`, `mask`, `shore`, 3 + 6 `vec4f`.
const VIEW_FLOATS: usize = 64;
/// `struct Wakes`: count, 64 rings, 24 hull rows, 3 600 foot words (`renderer.ts:4806`).
const WAKES_BYTES: u64 = 16 + 16 * 64 + 16 * 24 + 16 * 3600;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The sea's map for the shader (`sea.ts:SeaMap`): the reached cells grown by one (255) and the distance to the shore.
pub struct SeaMapData<'a> {
    pub level: f64,
    pub x0: f64,
    pub z0: f64,
    pub cell: f64,
    pub nx: u32,
    pub nz: u32,
    pub mask: &'a [u8],
    pub shore: &'a [f32],
}

/// The instances of one layer (water or lava): a slot of 256 instances per tile, in one vertex buffer.
struct InstanceLayer {
    label: &'static str,
    buf: Option<wgpu::Buffer>,
    slots: FxHashMap<(i32, i32), u32>,
    count: u32,
}

impl InstanceLayer {
    fn new(label: &'static str) -> Self {
        Self { label, buf: None, slots: FxHashMap::default(), count: 0 }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.count = 0;
        self.buf = None;
    }

    /// Write tiles' instances, each into its slot (a new tile: the next slot; the buffer grown: the old contents copied).
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, tiles: &[((i32, i32), Box<[f32]>)]) {
        for (key, _) in tiles {
            if !self.slots.contains_key(key) {
                self.slots.insert(*key, self.count);
                self.count += 1;
            }
        }
        let need = self.count as u64 * (TILE_FLOATS * 4) as u64;
        let have = self.buf.as_ref().map_or(0, |b| b.size());
        if need > have {
            let size = (need * 2).max(1 << 20);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if let Some(old) = self.buf.take() {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-water-grow") });
                enc.copy_buffer_to_buffer(&old, 0, &buf, 0, Some(old.size()));
                queue.submit(Some(enc.finish()));
            }
            self.buf = Some(buf);
        }
        let buf = self.buf.as_ref().unwrap();
        for (key, data) in tiles {
            let slot = self.slots[key] as u64;
            queue.write_buffer(buf, slot * (TILE_FLOATS * 4) as u64, bytemuck::cast_slice(&data[..TILE_FLOATS.min(data.len())]));
        }
    }
}

/// The water passes' GPU state.
pub struct WaterPassGpu {
    layout: wgpu::BindGroupLayout,
    sea_layout: wgpu::BindGroupLayout,
    water_pipe: wgpu::RenderPipeline,
    lava_pipe: wgpu::RenderPipeline,
    sea_pipe: wgpu::RenderPipeline,
    under_pipe: wgpu::RenderPipeline,
    view_buf: wgpu::Buffer,
    wakes_buf: wgpu::Buffer,
    no_veil: wgpu::Texture,
    linear: wgpu::Sampler,
    sea_mask: Option<wgpu::Texture>,
    sea_shore: Option<wgpu::Texture>,
    sea: Option<[f64; 4]>,
    /// The sea's mask on the CPU (`nx`, `nz`, cells): whether the eye may be over the sea.
    sea_cpu: (u32, u32, Vec<u8>),
    water: InstanceLayer,
    lava: InstanceLayer,
    /// The eye's depth under the sea (m), 0 over it (`renderer.ts:underwater`).
    pub under: f32,
}

impl WaterPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vf,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let texture = |binding: u32, filterable: bool, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let head = [
            uniform(0),
            uniform(1),
            texture(2, false, wgpu::ShaderStages::FRAGMENT),
            uniform(6),
            // (the curtains of the clouds' pass, and their filter: session 94)
            texture(7, true, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-water-layout"), entries: &head });
        let mut sea_entries = head.to_vec();
        sea_entries.push(texture(3, true, wgpu::ShaderStages::FRAGMENT));
        sea_entries.push(texture(4, false, vf));
        let sea_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-sea-layout"), entries: &sea_entries });

        let instances = [wgpu::VertexBufferLayout {
            array_stride: (WATER_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
            ],
        }];
        // (written opaque: it reads the image behind it; the image's alpha, the distance the TAA reads, kept)
        let depth = |write: bool, compare: wgpu::CompareFunction| wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let le = wgpu::CompareFunction::LessEqual;
        let water_pipe = build(device, shaders, "water", &layout, &instances, depth(false, le))?;
        let lava_pipe = build(device, shaders, "lava", &layout, &instances, depth(true, le))?;
        let sea_pipe = build(device, shaders, "sea", &sea_layout, &[], depth(false, le))?;
        let under_pipe = build(device, shaders, "under", &layout, &[], depth(false, wgpu::CompareFunction::Always))?;

        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-water-view"),
            size: (VIEW_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (no wakes nor hulls yet: a count of 0)
        let wakes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-water-wakes"),
            size: WAKES_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let no_veil = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-no-curtains"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-water-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            layout,
            sea_layout,
            water_pipe,
            lava_pipe,
            sea_pipe,
            under_pipe,
            view_buf,
            wakes_buf,
            no_veil,
            linear,
            sea_mask: None,
            sea_shore: None,
            sea: None,
            sea_cpu: (0, 0, Vec::new()),
            water: InstanceLayer::new("tp-water-instances"),
            lava: InstanceLayer::new("tp-lava-instances"),
            under: 0.0,
        })
    }

    /// Forget the scene's water (a new scene loaded).
    pub fn clear(&mut self) {
        self.water.clear();
        self.lava.clear();
        self.sea = None;
        self.sea_mask = None;
        self.sea_shore = None;
        self.under = 0.0;
    }

    /// The sea: its level and its map (`None`: no sea).
    pub fn set_sea(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, map: Option<SeaMapData<'_>>) {
        let Some(m) = map else {
            self.sea = None;
            return;
        };
        let size = wgpu::Extent3d { width: m.nx.max(1), height: m.nz.max(1), depth_or_array_layers: 1 };
        let mk = |label: &str, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mask = mk("tp-sea-mask", wgpu::TextureFormat::R8Unorm);
        let shore = mk("tp-sea-shore", wgpu::TextureFormat::R32Float);
        let layout = |bpp: u32| wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(m.nx * bpp), rows_per_image: Some(m.nz) };
        queue.write_texture(mask.as_image_copy(), m.mask, layout(1), size);
        queue.write_texture(shore.as_image_copy(), bytemuck::cast_slice(m.shore), layout(4), size);
        self.sea_mask = Some(mask);
        self.sea_shore = Some(shore);
        self.sea = Some([m.level, m.x0, m.z0, m.cell]);
        self.sea_cpu = (m.nx, m.nz, m.mask.to_vec());
    }

    /// Whether world point `(x, z)` may be the sea's (`sea.ts:near`: its cell or one beside it reached; beyond the map, its nearest
    /// edge cell's, as the sea is drawn).
    pub fn eye_over_sea(&self, x: f64, z: f64) -> bool {
        let Some([_, x0, z0, cell]) = self.sea else {
            return false;
        };
        let (nx, nz, ref mask) = self.sea_cpu;
        if nx == 0 || nz == 0 {
            return false;
        }
        // (beyond the map, its nearest edge cell, as the sea is drawn: `seaHere`)
        let u = ((x - x0) / cell).floor().clamp(0.0, (nx - 1) as f64);
        let w = ((z - z0) / cell).floor().clamp(0.0, (nz - 1) as f64);
        mask[u as usize + nx as usize * w as usize] == 255
    }

    /// The water's (or lava's) tiles to draw again.
    pub fn upload_tiles(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lava: bool, tiles: &[((i32, i32), Box<[f32]>)]) {
        if tiles.is_empty() {
            return;
        }
        let layer = if lava { &mut self.lava } else { &mut self.water };
        layer.upload(device, queue, tiles);
    }

    /// Whether anything is to be drawn.
    pub fn active(&self) -> bool {
        self.sea.is_some() || self.water.count > 0 || self.lava.count > 0
    }

    /// The sea's level, if there is one.
    pub fn sea_level(&self) -> Option<f64> {
        self.sea.map(|s| s[0])
    }

    /// Encode the water pass over the scene image (`scene_tex`, its copy read through the water), its light cache
    /// attachment kept and the rays' depth tested (and written by the lava).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_tex: &wgpu::Texture,
        scene_copy_tex: &wgpu::Texture,
        light_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        camera: ViewCamera,
        time_s: f64,
        veil: Option<&wgpu::Texture>,
        timer: &mut PassTimer,
    ) {
        if !self.active() {
            return;
        }
        // Projection with depth 0 near … 1 far as the rays write it (`P.depthNear`, `P.depthFar`), without the eye's
        // translation: the shaders project the point less the eye (session 70).
        let ViewCamera { forward: fw, right: r, up, fov: f, aspect, near, far } = camera;
        let a = 1.0 / (f * aspect);
        let b = 1.0 / f;
        let c = far / (near - far);
        let z = (near * far) / (near - far);
        let rows = [
            [r[0] * a, r[1] * a, r[2] * a, 0.0],
            [up[0] * b, up[1] * b, up[2] * b, 0.0],
            [-fw[0] * c, -fw[1] * c, -fw[2] * c, z],
            [fw[0], fw[1], fw[2], 0.0],
        ];
        let mut data = [0.0f32; VIEW_FLOATS];
        for col in 0..4 {
            for row in 0..4 {
                data[col * 4 + row] = rows[row][col];
            }
        }
        let ticks = time_s * 60.0;
        data[16] = (ticks % 1.0e6) as f32;
        data[17] = (self.water.count * 256) as f32;
        data[18] = self.sea.map_or(0.0, |s| s[0]) as f32;
        data[19] = self.under;
        if let Some(s) = self.sea {
            data[20] = s[1] as f32;
            data[21] = s[2] as f32;
            data[22] = s[3] as f32;
            data[23] = 1.0;
            data[24] = s[1] as f32;
            data[25] = s[2] as f32;
            data[26] = s[3] as f32;
            data[27] = 1.0;
        }
        water_clock(&mut data, time_s);
        queue.write_buffer(&self.view_buf, 0, bytemuck::cast_slice(&data));

        encoder.copy_texture_to_texture(scene_tex.as_image_copy(), scene_copy_tex.as_image_copy(), scene_tex.size());
        let scene_view = scene_tex.create_view(&Default::default());
        let light_view = light_tex.create_view(&Default::default());
        let copy_view = scene_copy_tex.create_view(&Default::default());
        // (the clouds' curtains of this frame, laid over the water; none: rgb 0, alpha 1)
        let veil_view = veil.unwrap_or(&self.no_veil).create_view(&Default::default());
        let head = |extra: Vec<wgpu::BindGroupEntry<'_>>, layout: &wgpu::BindGroupLayout| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&copy_view) },
                wgpu::BindGroupEntry { binding: 6, resource: self.wakes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&veil_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.linear) },
            ];
            entries.extend(extra);
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tp-water-bg"), layout, entries: &entries })
        };
        let group = head(Vec::new(), &self.layout);
        let sea_views = self.sea.and(self.sea_mask.as_ref().zip(self.sea_shore.as_ref())).map(|(m, s)| {
            (m.create_view(&Default::default()), s.create_view(&Default::default()))
        });
        let sea_group = sea_views.as_ref().map(|(m, s)| {
            head(
                vec![
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(m) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(s) },
                ],
                &self.sea_layout,
            )
        });

        let ts = timer.render_writes("water");
        let mut wp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &light_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // (under the water first: it reads the image without the lava and writes every pixel)
        if self.under > 0.0 {
            wp.set_pipeline(&self.under_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.draw(0..3, 0..1);
        }
        if let (Some(buf), true) = (self.lava.buf.as_ref(), self.lava.count > 0) {
            wp.set_pipeline(&self.lava_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..30, 0..self.lava.count * 256);
        }
        if let Some(ref g) = sea_group {
            wp.set_pipeline(&self.sea_pipe);
            wp.set_bind_group(0, g, &[]);
            wp.draw(0..6, 0..SEA_RINGS * 4096);
        }
        if let (Some(buf), true) = (self.water.buf.as_ref(), self.water.count > 0) {
            wp.set_pipeline(&self.water_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..30, 0..self.water.count * 256);
        }
    }

    /// Fill the 1×1 "no curtains" texture (rgb 0, alpha 1: nothing over the water).
    pub fn init(&self, queue: &wgpu::Queue) {
        queue.write_texture(
            self.no_veil.as_image_copy(),
            &[0, 0, 0, 255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
    }
}

/// The camera as the water's projection needs it (`P.fov` the tangent of half the vertical field of view).
#[derive(Debug, Clone, Copy)]
pub struct ViewCamera {
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

/// Each of the sea's 12 waves' `ω t` modulo 2π (`waves.ts:wavePhases`), then the drifts of the water's value noise modulo
/// its hash's period (`renderer.ts:waterClock`), computed in double.
fn water_clock(data: &mut [f32; VIEW_FLOATS], t: f64) {
    use std::f64::consts::{PI, TAU};
    for i in 0..12 {
        let l = 14.0 / 1.31f64.powi(i as i32);
        let w = (9.81 * TAU / l).sqrt();
        let a = w * t;
        data[28 + i] = (a - TAU * (a / TAU).floor()) as f32;
    }
    let at = 40;
    let wrap = |v: f64| v - 1e4 * (v / 1e4).floor();
    let turn = |v: f64| v - 2.0 * PI * (v / (2.0 * PI)).floor();
    // (the sea's wind as `P.seaWind`'s default: cos 1, sin 0)
    let sea_wind = 0.3f64;
    let w = [sea_wind.cos(), sea_wind.sin()];
    let c = [-w[1], w[0]];
    let mut f = 1.7f64;
    for o in 0..3 {
        let run = t * (9.81 / (2.0 * PI * f)).sqrt() * f;
        data[at + 4 * o] = wrap(-w[0] * run) as f32;
        data[at + 4 * o + 1] = wrap(-w[1] * run) as f32;
        data[at + 4 * o + 2] = wrap(c[0] * run * 0.8) as f32;
        data[at + 4 * o + 3] = wrap(c[1] * run * 0.8) as f32;
        f *= 2.3;
    }
    let d = [t * 0.21, t * 0.13, -t * 0.37, t * 0.29, t * 3.5, t * 6.0, t * 0.04, t * 0.025, -t * 0.07, t * 0.05];
    for (k, v) in d.iter().enumerate() {
        data[at + 12 + k] = wrap(*v) as f32;
    }
    data[at + 22] = turn(t * 1.7) as f32;
    data[at + 23] = 0.0;
}

fn build(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    name: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[wgpu::VertexBufferLayout<'_>],
    depth: wgpu::DepthStencilState,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let opaque_keep_alpha = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    Ok(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers, compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            targets: &[
                Some(wgpu::ColorTargetState { format: HDR, blend: Some(opaque_keep_alpha), write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::empty() }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(depth),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    }))
}
