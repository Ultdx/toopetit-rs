//! Phase 32.2 clouds (`clouds.ts:CloudPass`): the noise textures baked once (`clouds.wgsl`, mips by `clouds_3`/`clouds_4`),
//! the layers marched at part of the image's size into one of two textures with the last one as history, the rain and snow
//! curtains into another pair (`clouds_1.wgsl`, `march`), then laid over the image where the rays saw the sky or far
//! (`clouds_2.wgsl`, `apply`). Drawn after the rays, before the grass and the water (which reads the curtains).

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// The clouds' settings (`planner.ts` options: cloudScale, cloudSteps, cloudLightSteps, cloudHistory, cloudSharp, cloudSoft, cloudSplit).
#[derive(Debug, Clone, Copy)]
pub struct CloudSettings {
    pub scale: f32,
    pub steps: f32,
    pub light_steps: f32,
    pub history: f32,
    pub sharp: f32,
    pub soft: f32,
    pub split: u32,
    pub sea: Option<f32>,
    /// The flashes' light kept out of the histories (`WeatherOptions::flash_apart`, set by the renderer each frame): the curtains the
    /// image and the water lay are then those lit by this frame's flash (`veil_lit`), the clouds lit as they are laid (`flashes`).
    pub apart: bool,
}

impl Default for CloudSettings {
    fn default() -> Self {
        Self { scale: 0.5, steps: 56.0, light_steps: 3.0, history: 0.9, sharp: 3.0, soft: 0.6, split: 2, sea: None, apart: true }
    }
}

pub struct CloudPassGpu {
    map: wgpu::Texture,
    billow: wgpu::Texture,
    sampler: wgpu::Sampler,
    clamped: wgpu::Sampler,
    bake_layout: wgpu::BindGroupLayout,
    mip_layout: wgpu::BindGroupLayout,
    mip3d_layout: wgpu::BindGroupLayout,
    march_layout: wgpu::BindGroupLayout,
    apply_layout: wgpu::BindGroupLayout,
    bake_map: wgpu::ComputePipeline,
    bake_billow: wgpu::ComputePipeline,
    mip: wgpu::ComputePipeline,
    mip3d: wgpu::ComputePipeline,
    march: wgpu::ComputePipeline,
    apply: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    frames: Vec<wgpu::Texture>,
    veils: Vec<wgpu::Texture>,
    /// What the flashes make of the clouds and curtains, this frame's and the last (`clouds_1.wgsl`: `flashOut`), with the flashes apart.
    flashes: Vec<wgpu::Texture>,
    /// The curtains lit by this frame's flashes, with the flashes apart: those the image and the water lay.
    veil_lit: Vec<wgpu::Texture>,
    /// Whether this frame's curtains to lay are `veil_lit`.
    apart_now: bool,
    at: usize,
    parity: u32,
    baked: bool,
    /// Forces a clean full-pixel cloud march with zero temporal reprojection on the next frame
    /// (set on creation and whenever switching scenes or resetting temporal history).
    need_fresh: bool,
    /// Previous frame's `[sky_light.rgb, daylight]` used to detect rapid lighting changes
    /// (e.g. sunset/night timelapse) and damp temporal cloud history so clouds never lag behind sky lighting.
    prev_light: Option<[f32; 4]>,
    /// The curtains this frame's march wrote: laid over the water by its pass.
    pub veil_now: Option<usize>,
}

fn storage(binding: u32, dim: wgpu::TextureViewDimension, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: dim },
        count: None,
    }
}

fn texture(binding: u32, vis: wgpu::ShaderStages, dim: wgpu::TextureViewDimension, sample: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture { sample_type: sample, view_dimension: dim, multisampled: false },
        count: None,
    }
}

fn uniform(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn sampler(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}

fn compute(device: &wgpu::Device, shaders: &mut ShaderLibrary, name: &str, entry: &str, layout: &wgpu::BindGroupLayout) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &[Some(layout)], immediate_size: 0 });
    Ok(device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    }))
}

impl CloudPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        use wgpu::TextureFormat as F;
        use wgpu::TextureViewDimension as D;
        let c = wgpu::ShaderStages::COMPUTE;
        let f = wgpu::ShaderStages::FRAGMENT;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let depth = wgpu::TextureSampleType::Depth;
        let tex = |label: &str, size: wgpu::Extent3d, dim: wgpu::TextureDimension, mips: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: mips,
                sample_count: 1,
                dimension: dim,
                format: F::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let map = tex("cloud-map", wgpu::Extent3d { width: 1024, height: 1024, depth_or_array_layers: 1 }, wgpu::TextureDimension::D2, 7);
        let billow = tex("cloud-billows", wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 64 }, wgpu::TextureDimension::D3, 6);
        let repeat = wgpu::AddressMode::Repeat;
        let sampler_s = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cloud-tile"),
            address_mode_u: repeat,
            address_mode_v: repeat,
            address_mode_w: repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let clamped = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cloud-edge"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-bake"),
            entries: &[storage(0, D::D2, F::Rgba8Unorm), storage(1, D::D3, F::Rgba8Unorm)],
        });
        let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-mip"),
            entries: &[texture(0, c, D::D2, float), storage(1, D::D2, F::Rgba8Unorm)],
        });
        let mip3d_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-mip3d"),
            entries: &[texture(0, c, D::D3, float), storage(1, D::D3, F::Rgba8Unorm)],
        });
        let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-march"),
            entries: &[
                uniform(0, c),
                texture(1, c, D::D2, depth),
                texture(2, c, D::D2, float),
                texture(3, c, D::D3, float),
                sampler(4, c),
                storage(5, D::D2, F::Rgba16Float),
                uniform(6, c),
                texture(7, c, D::D2, float),
                storage(8, D::D2, F::Rgba16Float),
                texture(9, c, D::D2, float),
                sampler(10, c),
                storage(11, D::D2, F::Rgba16Float),
                texture(12, c, D::D2, float),
                storage(13, D::D2, F::Rgba16Float),
            ],
        });
        let apply_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-apply"),
            entries: &[
                uniform(0, f),
                texture(1, f, D::D2, depth),
                texture(2, f, D::D2, float),
                sampler(3, f),
                texture(4, f, D::D2, float),
                uniform(5, f),
                texture(6, f, D::D2, float),
            ],
        });
        let bake_map = compute(device, shaders, "clouds", "bakeMap", &bake_layout)?;
        let bake_billow = compute(device, shaders, "clouds", "bakeBillow", &bake_layout)?;
        let mip = compute(device, shaders, "clouds_3", "down", &mip_layout)?;
        let mip3d = compute(device, shaders, "clouds_4", "down", &mip3d_layout)?;
        let march = compute(device, shaders, "clouds_1", "march", &march_layout)?;
        let apply_module = shaders.load(device, "clouds_2")?;
        let apply_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cloud-apply"), bind_group_layouts: &[Some(&apply_layout)], immediate_size: 0 });
        let apply = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("cloud-apply"),
            layout: Some(&apply_pl),
            vertex: wgpu::VertexState { module: apply_module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: apply_module,
                entry_point: Some("apply"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: F::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloud-uniform"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            map,
            billow,
            sampler: sampler_s,
            clamped,
            bake_layout,
            mip_layout,
            mip3d_layout,
            march_layout,
            apply_layout,
            bake_map,
            bake_billow,
            mip,
            mip3d,
            march,
            apply,
            uniform: uniform_buf,
            frames: Vec::new(),
            veils: Vec::new(),
            flashes: Vec::new(),
            veil_lit: Vec::new(),
            apart_now: false,
            at: 0,
            parity: 0,
            baked: false,
            need_fresh: true,
            prev_light: None,
            veil_now: None,
        })
    }

    /// Drop cloud temporal reprojection history on scene load or camera cut so the next frame
    /// marches 100% of pixels cleanly without reprojecting the previous scene's sky.
    pub fn reset(&mut self) {
        self.need_fresh = true;
        self.prev_light = None;
        self.veil_now = None;
    }

    /// The curtains texture of this frame, if the clouds were drawn (lit by this frame's flashes).
    pub fn veil(&self) -> Option<&wgpu::Texture> {
        if self.apart_now {
            return self.veil_now.and_then(|_| self.veil_lit.first());
        }
        self.veil_now.and_then(|i| self.veils.get(i))
    }

    /// This frame's clouds into the image (`scene`), after the rays and before the water. `depth`: the rays' depth.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::Texture,
        depth: &wgpu::Texture,
        params_buf: &wgpu::Buffer,
        o: &CloudSettings,
        prev_cam_valid: bool,
        light_sig: [f32; 4],
        timer: &mut PassTimer,
    ) {
        if !self.baked {
            self.baked = true;
            let view = |t: &wgpu::Texture, level: u32| {
                t.create_view(&wgpu::TextureViewDescriptor { base_mip_level: level, mip_level_count: Some(1), ..Default::default() })
            };
            let bake_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cloud-bake"),
                layout: &self.bake_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view(&self.map, 0)) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(&self.billow, 0)) },
                ],
            });
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cloud-bake"), timestamp_writes: None });
            cp.set_bind_group(0, &bake_group, &[]);
            cp.set_pipeline(&self.bake_map);
            cp.dispatch_workgroups(128, 128, 1);
            cp.set_pipeline(&self.bake_billow);
            cp.dispatch_workgroups(16, 16, 16);
            cp.set_pipeline(&self.mip);
            for level in 1..7u32 {
                let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cloud-mip"),
                    layout: &self.mip_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view(&self.map, level - 1)) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(&self.map, level)) },
                    ],
                });
                cp.set_bind_group(0, &g, &[]);
                let n = (1024u32 >> level).div_ceil(8);
                cp.dispatch_workgroups(n, n, 1);
            }
            cp.set_pipeline(&self.mip3d);
            for level in 1..6u32 {
                let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cloud-mip3d"),
                    layout: &self.mip3d_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view(&self.billow, level - 1)) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(&self.billow, level)) },
                    ],
                });
                cp.set_bind_group(0, &g, &[]);
                let n = (64u32 >> level).div_ceil(4);
                cp.dispatch_workgroups(n, n, n);
            }
        }
        let size = scene.size();
        let w = ((size.width as f32 * o.scale).ceil() as u32).max(16);
        let h = ((size.height as f32 * o.scale).ceil() as u32).max(16);
        let mut fresh = false;
        if self.frames.first().map(|t| (t.width(), t.height())) != Some((w, h)) {
            let mk = |label: &str| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            self.frames = vec![mk("clouds"), mk("clouds")];
            self.veils = vec![mk("curtains"), mk("curtains")];
            self.flashes = vec![mk("clouds-flashed"), mk("clouds-flashed")];
            self.veil_lit = vec![mk("curtains-lit")];
            fresh = true;
        }
        if self.need_fresh || !prev_cam_valid {
            fresh = true;
            self.need_fresh = false;
        }
        // Damp temporal cloud history when sky lighting shifts rapidly (e.g. twilight timelapse or
        // sun-hour scrubbing) so clouds never carry stale warm sunset colors into night skies.
        let light_delta = self.prev_light.map_or(0.0f32, |prev| {
            let mut m = 0.0f32;
            for i in 0..4 {
                m = m.max((light_sig[i] - prev[i]).abs());
            }
            m
        });
        self.prev_light = Some(light_sig);
        let history = if fresh {
            0.0
        } else if light_delta > 0.0015 {
            o.history.clamp(0.0, 0.97) * (1.0 - (light_delta * 45.0).min(0.88))
        } else {
            o.history.clamp(0.0, 0.97)
        };
        let split = if o.split == 2 && !fresh && light_delta <= 0.005 { self.parity as f32 } else { -1.0 };
        self.parity = 1 - self.parity;
        let u: [f32; 12] = [
            w as f32,
            h as f32,
            o.steps.round().max(1.0),
            o.light_steps.round().max(0.0),
            history,
            o.sharp,
            o.soft,
            split,
            o.sea.unwrap_or(0.0),
            if o.sea.is_some() { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&u));
        let (now, last) = (self.at, 1 - self.at);
        self.veil_now = Some(now);
        self.apart_now = o.apart;
        self.at = 1 - self.at;
        let v = |t: &wgpu::Texture| t.create_view(&Default::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let (out_v, last_v, veil_v, veil_last_v) = (v(&self.frames[now]), v(&self.frames[last]), v(&self.veils[now]), v(&self.veils[last]));
        let (flash_v, flash_last_v, lit_v) = (v(&self.flashes[now]), v(&self.flashes[last]), v(&self.veil_lit[0]));
        let (map_v, billow_v) = (v(&self.map), v(&self.billow));
        let march_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud-march"),
            layout: &self.march_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&map_v) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&billow_v) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&out_v) },
                wgpu::BindGroupEntry { binding: 6, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&last_v) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&veil_v) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&veil_last_v) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(&self.clamped) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&flash_v) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&flash_last_v) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&lit_v) },
            ],
        });
        {
            let ts = timer.compute_writes("clouds");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("clouds"), timestamp_writes: ts });
            cp.set_pipeline(&self.march);
            cp.set_bind_group(0, &march_group, &[]);
            cp.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        let apply_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud-apply"),
            layout: &self.apply_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out_v) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.clamped) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(if o.apart { &lit_v } else { &veil_v }) },
                wgpu::BindGroupEntry { binding: 5, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&flash_v) },
            ],
        });
        let scene_view = scene.create_view(&Default::default());
        let ts = timer.render_writes("clouds-apply");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clouds-apply"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.apply);
        rp.set_bind_group(0, &apply_group, &[]);
        rp.draw(0..3, 0..1);
    }
}
