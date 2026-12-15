//! Blades of grass around the eye (`grass.ts`, phase 32.8; a scene's `environment.grass: true` or its fields, not the tufts of 42.4):
//! drawn by the page, no cell changed. Each blade a strip of 5 points placed by the GPU from its number (a grid locked to the world,
//! wrapped around the eye), its foot on a height map kept here (`planner.ts:grassFrame`: 128² texels of 0.5 m, toric, indexed by
//! world cell, `GRASS_NONE` where no grass grows, 2 000 texels refreshed a frame), bent by the wind; its colour the ground's under it,
//! read in a copy of the image before it (`grass.wgsl`).

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;
use crate::tree_lod::TerrainRuntime;
use tp_voxel::Palette;

pub const GRASS_TEXELS: usize = 128;
pub const GRASS_CELL: f64 = 0.5;
pub const GRASS_NONE: f32 = -1e9;

/// `GRASS_DEFAULTS` and a scene's fields over them.
#[derive(Debug, Clone)]
pub struct BladeLook {
    pub side: u32,
    pub spacing: f32,
    pub height: f32,
    pub width: f32,
    pub lean: f32,
    pub breeze: f32,
    pub on: Vec<String>,
}

impl Default for BladeLook {
    fn default() -> Self {
        Self { side: 420, spacing: 0.14, height: 0.17, width: 0.016, lean: 0.03, breeze: 1.2, on: vec!["grass".into()] }
    }
}

impl BladeLook {
    /// A scene's `grass` object over the defaults (`{ ...GRASS_DEFAULTS, ...grass }`).
    pub fn from_value(v: &serde_json::Value) -> Self {
        let mut l = Self::default();
        let num = |k: &str| v.get(k).and_then(serde_json::Value::as_f64);
        if let Some(x) = num("side") {
            l.side = x.max(1.0) as u32;
        }
        if let Some(x) = num("spacing") {
            l.spacing = x as f32;
        }
        if let Some(x) = num("height") {
            l.height = x as f32;
        }
        if let Some(x) = num("width") {
            l.width = x as f32;
        }
        if let Some(x) = num("lean") {
            l.lean = x as f32;
        }
        if let Some(x) = num("breeze") {
            l.breeze = x as f32;
        }
        if let Some(on) = v.get("on").and_then(serde_json::Value::as_array) {
            l.on = on.iter().filter_map(|s| s.as_str().map(String::from)).collect();
        }
        l
    }
}

pub struct BladesPassGpu {
    pipe: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    heights: wgpu::Texture,
    map: Vec<f32>,
    cells: Vec<f64>,
    at: usize,
    dirty: bool,
    pub look: Option<BladeLook>,
    /// The ground of the texels over the loaded columns the world wrote (`TerrainField.surfaceAt` on the page: a crater, a
    /// dig), its height (m) and its top cell's entry: read before the generated relief.
    ground: rustc_hash::FxHashMap<(i64, i64), (f32, u8)>,
}

impl BladesPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let module = shaders.load(device, "grass")?;
        let pipe = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("grass"),
            layout: None,
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-grass-u"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let heights = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-grass-heights"),
            size: wgpu::Extent3d { width: GRASS_TEXELS as u32, height: GRASS_TEXELS as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let n = GRASS_TEXELS * GRASS_TEXELS;
        Ok(Self {
            pipe,
            uniform,
            heights,
            map: vec![GRASS_NONE; n],
            cells: vec![f64::NAN; n],
            at: 0,
            dirty: true,
            look: None,
            ground: rustc_hash::FxHashMap::default(),
        })
    }

    /// The ground of texel `(ix, iz)` (`GRASS_CELL` m each, from the world's origin) as a loaded column has it: its height and its
    /// top cell's entry, or `None` (no column there: the generated relief again).
    pub fn set_ground(&mut self, ix: i64, iz: i64, ground: Option<(f32, u8)>) {
        match ground {
            Some(g) => self.ground.insert((ix, iz), g),
            None => self.ground.remove(&(ix, iz)),
        };
    }

    /// The scene's blades (`None`: none, or its tufts), the map forgotten.
    pub fn configure(&mut self, look: Option<BladeLook>) {
        self.ground.clear();
        self.look = look;
        self.map.fill(GRASS_NONE);
        self.cells.fill(f64::NAN);
        self.at = 0;
        self.dirty = true;
    }

    /// `planner.ts:grassFrame`: 2 000 texels of the map around the eye refreshed, each its cell's ground height where its surface's
    /// matter is one the grass grows on.
    fn frame_map(&mut self, terrain: &TerrainRuntime, palette: &Palette, eye: [f64; 3]) {
        let Some(look) = &self.look else { return };
        let n = GRASS_TEXELS as i64;
        if !terrain.ground_ready(eye[0], eye[2], (0.5 * n as f64 + 2.0) * GRASS_CELL) {
            return;
        }
        let ex = (eye[0] / GRASS_CELL).floor() as i64 - (n >> 1);
        let ez = (eye[2] / GRASS_CELL).floor() as i64 - (n >> 1);
        for _ in 0..2000 {
            let k = self.at;
            let (a, b) = ((k as i64) % n, (k as i64) / n);
            self.at = (k + 1) % (GRASS_TEXELS * GRASS_TEXELS);
            let ix = ex + (a - ex).rem_euclid(n);
            let iz = ez + (b - ez).rem_euclid(n);
            let (x, z) = ((ix as f64 + 0.5) * GRASS_CELL, (iz as f64 + 0.5) * GRASS_CELL);
            // (a loaded column the world wrote first, as the oracle's page reads its own columns; else the generated relief)
            let column = self.ground.get(&(ix, iz)).copied();
            let entry = column.map_or_else(|| terrain.surface_entry(x, z), |g| g.1);
            let grows = entry != 0
                && palette.material(palette.matter_of(entry)).is_some_and(|m| look.on.iter().any(|o| *o == m.id));
            let v = if !grows {
                GRASS_NONE
            } else if let Some(g) = column {
                g.0
            } else {
                terrain.surface_at(x, z).map_or(GRASS_NONE, |h| h as f32)
            };
            let cell = ix as f64 * 1e7 + iz as f64;
            if self.cells[k] != cell || self.map[k] != v {
                self.cells[k] = cell;
                self.map[k] = v;
                self.dirty = true;
            }
        }
    }

    /// The map refreshed, the image copied (the blades' colours), then the blades over it, writing their depth.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_tex: &wgpu::Texture,
        scene_copy_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        terrain: Option<&TerrainRuntime>,
        palette: &Palette,
        eye: [f64; 3],
        time_s: f32,
        timer: &mut PassTimer,
    ) {
        let (Some(look), Some(t)) = (self.look.clone(), terrain) else { return };
        self.frame_map(t, palette, eye);
        if self.dirty {
            self.dirty = false;
            queue.write_texture(
                self.heights.as_image_copy(),
                bytemuck::cast_slice(&self.map),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((GRASS_TEXELS * 4) as u32), rows_per_image: Some(GRASS_TEXELS as u32) },
                wgpu::Extent3d { width: GRASS_TEXELS as u32, height: GRASS_TEXELS as u32, depth_or_array_layers: 1 },
            );
        }
        encoder.copy_texture_to_texture(
            scene_tex.as_image_copy(),
            scene_copy_tex.as_image_copy(),
            wgpu::Extent3d { width: scene_tex.width(), height: scene_tex.height(), depth_or_array_layers: 1 },
        );
        let u: [f32; 12] = [0.0, 0.0, 0.0, time_s % 1000.0, look.side as f32, look.spacing, look.height, look.width, look.lean, look.breeze, 0.0, 0.0];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&u));
        let heights = self.heights.create_view(&Default::default());
        let ground = scene_copy_tex.create_view(&Default::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-grass-bg"),
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&heights) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ground) },
            ],
        });
        let scene_view = scene_tex.create_view(&Default::default());
        let ts = timer.render_writes("grass");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("grass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.pipe);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..5, 0..look.side * look.side);
    }
}
