//! Fire, steam and the dust of a collapse or a blast (`flames.ts`, `dust.ts`, `planner.ts:dust`, `dustFrame`): quads drawn by the GPU
//! from a few numbers each, over the image after the water, the scene's depth read only.
//! - **Flames and smoke** from the burning bricks (x, y, z, heat each: the world's fire), **steam** from its puffs (a brick doused:
//!   kept 3 s): `flames.wgsl`, flames added (their alpha a negative distance), smoke and steam over the image by their share.
//! - **Dust**: the clouds the world raises (where, how wide, how thick, its colour, the step it was raised), kept here as the oracle's
//!   planner keeps them: a cloud raised near a young one thickens it (`dustMerge` 1.5 s), each lives `dustLife` 9 s (longer for a
//!   wide one), 64 at most, 20 puffs each lit by the light grids (`dust.wgsl`).
//!
//! The effects' clock is the simulation's (s): a cloud ages from the step that raised it, not from the frame that took it.

use crate::programs::Programs;
use crate::timer::PassTimer;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;

/// The most dust clouds at once (`options.dust`).
pub const DUST_MOST: usize = 64;
/// Puffs a cloud (`options.dustPuffs`) and their share (`options.dustOpacity`).
pub const DUST_PUFFS: u32 = 20;
pub const DUST_OPACITY: f32 = 0.32;
/// The strength clouds merged into one reach at most.
pub const DUST_THICK: f32 = 0.75;
/// A cloud's life (s, `options.dustLife`: the oracle's 9), and how long a cloud stays young enough to take a new one near it (`dustMerge`).
pub const DUST_LIFE: f64 = 7.0;
pub const DUST_MERGE: f64 = 1.5;
/// How long a puff of steam is drawn (s).
pub const STEAM_LIFE: f64 = 3.0;

#[derive(Debug, Clone, Copy)]
struct Cloud {
    p: [f32; 3],
    start: f64,
    radius: f32,
    strength: f32,
    color: [f32; 3],
    life: f64,
    seed: f32,
}

/// The effects drawn, between the frames that take the world's.
#[derive(Default)]
pub struct EffectsState {
    clouds: Vec<Cloud>,
    seed: u32,
    /// The burning bricks: x, y, z, heat each.
    pub fires: Vec<f32>,
    /// Steam puffs: x, y, z, the time they end.
    steam: Vec<[f32; 4]>,
}

impl EffectsState {
    /// A dust cloud raised at `start` (s on the simulation's clock: `planner.ts:dust`), merged into a young one near it.
    pub fn dust(&mut self, p: [f32; 3], radius: f32, strength: f32, color: [f32; 3], start: f64, now: f64) {
        let life = DUST_LIFE * (1.0 + (radius as f64 / 6.0).min(1.0));
        let born = if start <= now { start } else { now };
        if now - born >= life {
            return;
        }
        for c in &mut self.clouds {
            if now - c.start > DUST_MERGE {
                continue;
            }
            // (taken in from farther and thickened less than the oracle's, 0.6 of the width and 0.35 of the strength up to 1: the clouds
            // of a collapse made an opaque wall)
            let d = ((c.p[0] - p[0]).powi(2) + (c.p[1] - p[1]).powi(2) + (c.p[2] - p[2]).powi(2)).sqrt();
            if d > 0.9 * c.radius.max(radius) {
                continue;
            }
            c.radius = (c.radius.max(radius) + 0.2 * c.radius.min(radius)).min(c.radius.max(6.0));
            c.strength = (c.strength + 0.25 * strength).min(DUST_THICK.max(c.strength));
            return;
        }
        self.seed = (self.seed + 1) % 65536;
        self.clouds.push(Cloud { p, start: born, radius, strength, color, life, seed: self.seed as f32 });
        if self.clouds.len() > DUST_MOST {
            let extra = self.clouds.len() - DUST_MOST;
            self.clouds.drain(0..extra);
        }
    }

    /// A puff of steam at `p`, from `start` (s).
    pub fn steam(&mut self, p: [f32; 3], start: f64) {
        self.steam.push([p[0], p[1], p[2], (start + STEAM_LIFE) as f32]);
        if self.steam.len() > 512 {
            let extra = self.steam.len() - 512;
            self.steam.drain(0..extra);
        }
    }

    /// The clouds alive at `now`, 12 numbers each (`dustFrame`: x, y, z, age; width, strength, life, number; r, g, b, 0).
    fn dust_frame(&mut self, now: f64) -> Vec<f32> {
        self.clouds.retain(|c| now - c.start < c.life);
        let mut out = Vec::with_capacity(self.clouds.len() * 12);
        for c in &self.clouds {
            out.extend_from_slice(&[
                c.p[0],
                c.p[1],
                c.p[2],
                (now - c.start) as f32,
                c.radius,
                c.strength,
                c.life as f32,
                c.seed,
                c.color[0],
                c.color[1],
                c.color[2],
                0.0,
            ]);
        }
        out
    }

    fn steam_frame(&mut self, now: f64) -> Vec<f32> {
        self.steam.retain(|s| (s[3] as f64) > now);
        self.steam.iter().flatten().copied().collect()
    }
}

struct Records {
    buf: wgpu::Buffer,
    cap: u64,
}

impl Records {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        Self { buf: storage(device, label, 4096), cap: 4096 }
    }
    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, data: &[f32]) {
        let bytes = (data.len() * 4) as u64;
        if bytes > self.cap {
            self.cap = (bytes * 2).max(4096);
            self.buf = storage(device, label, self.cap);
        }
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(data));
    }
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Over the image by its share, its alpha kept (smoke, steam, dust).
const OVER: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
};
/// Added (flames), preserving the scene's depth alpha so objects behind flames never blink in TAAU.
const ADDED: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
};

fn quads(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entry: &str,
    blend: wgpu::BlendState,
    mask: wgpu::ColorWrites,
) -> wgpu::RenderPipeline {
    device.render_program(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(blend), write_mask: mask })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub struct EffectsPassGpu {
    flame_pipe: wgpu::RenderPipeline,
    smoke_pipe: wgpu::RenderPipeline,
    dust_pipe: wgpu::RenderPipeline,
    uniforms: [wgpu::Buffer; 4],
    fires: Records,
    steam: Records,
    dust: Records,
    sampler: wgpu::Sampler,
    pub state: EffectsState,
}

impl EffectsPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let rgb = wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE;
        let module = shaders.load(device, "flames")?;
        let flame_pipe = quads(device, module, "flames", "flame", ADDED, rgb);
        let smoke_pipe = quads(device, module, "smoke", "smoke", OVER, rgb);
        let module = shaders.load(device, "dust")?;
        let dust_pipe = quads(device, module, "dust", "fs", OVER, rgb);
        // (the grids are toric)
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-dust-grids"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            flame_pipe,
            smoke_pipe,
            dust_pipe,
            uniforms: [uniform(device, "tp-flame-u"), uniform(device, "tp-smoke-u"), uniform(device, "tp-steam-u"), uniform(device, "tp-dust-u")],
            fires: Records::new(device, "tp-fires"),
            steam: Records::new(device, "tp-steam"),
            dust: Records::new(device, "tp-dust"),
            sampler,
            state: EffectsState::default(),
        })
    }

    /// Fire, steam and dust at `now` (s on the simulation's clock) over `scene_view`, `depth_view` read only.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        fine_grid: &wgpu::Texture,
        coarse_grid: &wgpu::Texture,
        now: f64,
        timer: &mut PassTimer,
    ) {
        // Spatially thin dense fires (> 192 burning bricks) on a 0.32 m grid and cap GPU instances
        // to avoid catastrophic fullscreen smoke/flame overdraw while preserving crisp wildfire visuals.
        let fires = {
            let raw = &self.state.fires;
            let raw_n = raw.len() / 4;
            if raw_n <= 192 {
                raw.clone()
            } else {
                const MAX_FIRE_EMITTERS: usize = 256;
                let mut seen: rustc_hash::FxHashSet<(i32, i32, i32)> = rustc_hash::FxHashSet::default();
                let mut thinned = Vec::with_capacity(MAX_FIRE_EMITTERS * 4);
                let stride = (raw_n / MAX_FIRE_EMITTERS).max(1);
                let cell = if raw_n > 800 { 0.48f32 } else { 0.32f32 };
                let inv = 1.0 / cell;
                for i in (0..raw_n).step_by(stride) {
                    let b = &raw[i * 4..i * 4 + 4];
                    let key = ((b[0] * inv).floor() as i32, (b[1] * inv).floor() as i32, (b[2] * inv).floor() as i32);
                    if seen.insert(key) {
                        thinned.extend_from_slice(b);
                        if thinned.len() >= MAX_FIRE_EMITTERS * 4 {
                            break;
                        }
                    }
                }
                thinned
            }
        };
        let steam = self.state.steam_frame(now);
        let dust = self.state.dust_frame(now);
        let (nf, ns, nd) = ((fires.len() / 4) as u32, (steam.len() / 4) as u32, (dust.len() / 12) as u32);
        let nf_smoke = nf.min(192);
        if nf == 0 && ns == 0 && nd == 0 {
            return;
        }
        // (the flames' clock: seconds modulo 1 000, a whole number of each one's loops in it)
        let time = (now % 1000.0) as f32;
        if nf > 0 {
            self.fires.write(device, queue, "tp-fires", &fires);
        }
        if ns > 0 {
            self.steam.write(device, queue, "tp-steam", &steam);
        }
        if nd > 0 {
            self.dust.write(device, queue, "tp-dust", &dust);
        }
        // (kind, puffs a record, time, the records drawn from their place: all the world's)
        queue.write_buffer(&self.uniforms[0], 0, bytemuck::cast_slice(&[0.0f32, 3.0, time, nf as f32]));
        queue.write_buffer(&self.uniforms[1], 0, bytemuck::cast_slice(&[1.0f32, 2.0, time, nf_smoke as f32]));
        queue.write_buffer(&self.uniforms[2], 0, bytemuck::cast_slice(&[2.0f32, 3.0, time, ns as f32]));
        queue.write_buffer(&self.uniforms[3], 0, bytemuck::cast_slice(&[DUST_PUFFS as f32, DUST_OPACITY, 0.0, 0.0]));

        let group = |pipe: &wgpu::RenderPipeline, u: &wgpu::Buffer, records: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-effects-bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: records.as_entire_binding() },
                ],
            })
        };
        let smoke_bg = (nf > 0).then(|| group(&self.smoke_pipe, &self.uniforms[1], &self.fires.buf));
        let steam_bg = (ns > 0).then(|| group(&self.smoke_pipe, &self.uniforms[2], &self.steam.buf));
        let flame_bg = (nf > 0).then(|| group(&self.flame_pipe, &self.uniforms[0], &self.fires.buf));
        let dust_bg = (nd > 0).then(|| {
            let fine = fine_grid.create_view(&Default::default());
            let coarse = coarse_grid.create_view(&Default::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-dust-bg"),
                layout: &self.dust_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.uniforms[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.dust.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&fine) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&coarse) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            })
        });
        let ts = timer.render_writes("flames-dust");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("flames-dust"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth_view, depth_ops: None, stencil_ops: None }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // (smoke and steam behind, the flames added over them, then the dust)
        if let Some(bg) = &smoke_bg {
            rp.set_pipeline(&self.smoke_pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..6, 0..nf_smoke * 2);
        }
        if let Some(bg) = &steam_bg {
            rp.set_pipeline(&self.smoke_pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..6, 0..ns * 3);
        }
        if let Some(bg) = &flame_bg {
            rp.set_pipeline(&self.flame_pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..6, 0..nf * 3);
        }
        if let Some(bg) = &dust_bg {
            rp.set_pipeline(&self.dust_pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..6, 0..nd * DUST_PUFFS);
        }
    }
}

/// Lightning's bolts (`clouds.ts:boltShader`, `bolts`): each segment of `weather.ts:boltPath` a ribbon facing the eye, at least a pixel and a
/// half wide, added to the image behind what stands before it (the depth read only). Drawn before the water, which mirrors them; with the
/// flashes apart (`WeatherOptions::flash_apart`) their pixels have no history in the TAA (alpha -60000).
pub struct BoltsPassGpu {
    pipe: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
}

impl BoltsPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        use tp_scene::weather::{BOLT_FLOATS, BOLT_SEGMENTS};
        let module = shaders.load(device, "bolts")?;
        let attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 16, shader_location: 1 },
        ];
        let pipe = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("bolts"),
            layout: None,
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: (BOLT_FLOATS * 4) as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &attributes,
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs"),
                // (added; the alpha the smaller of theirs and the image's: a pixel of a bolt without history, `bolts.wgsl`)
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-bolts"),
            size: (2 * BOLT_SEGMENTS * BOLT_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { pipe, buffer })
    }

    /// The frame's bolts (`BOLT_FLOATS` numbers a segment) over the image.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        data: &[f32],
        timer: &mut PassTimer,
    ) {
        use tp_scene::weather::{BOLT_FLOATS, BOLT_SEGMENTS};
        let count = (data.len() / BOLT_FLOATS).min(2 * BOLT_SEGMENTS);
        if count == 0 {
            return;
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&data[..count * BOLT_FLOATS]));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-bolts-bg"),
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() }],
        });
        let ts = timer.render_writes("bolts");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bolts"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth_view, depth_ops: None, stencil_ops: None }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.pipe);
        rp.set_bind_group(0, &bg, &[]);
        rp.set_vertex_buffer(0, self.buffer.slice(..));
        rp.draw(0..6, 0..count as u32);
    }
}
