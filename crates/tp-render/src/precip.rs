//! Phase 32.3 rain and snow in flight (`precip.ts:PrecipPass`): drops and flakes in a box around the eye, each placed by the
//! GPU from its number and the time (`precip.wgsl`), hidden where the light grids see no sky; over everything drawn so far.

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

pub struct PrecipPassGpu {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: [wgpu::Buffer; 2],
    sampler: wgpu::Sampler,
}

impl PrecipPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vf,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let grid = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vf,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("precip"),
            entries: &[
                uniform(0),
                uniform(1),
                grid(2),
                grid(3),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: vf, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let module = shaders.load(device, "precip")?;
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("precip"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("precip"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs"),
                // (what a drop lets through: thin, the image under it kept nearly whole, the blend constant 0.94)
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::Constant, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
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
        let mk = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("precip-uniform"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("precip-grids"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self { layout, pipeline, uniforms: [mk(), mk()], sampler })
    }

    /// Rain (`rain` drops) and snow (`snow` flakes) within `radius` m of the eye, at the precipitation's clock `time` (s).
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        params_buf: &wgpu::Buffer,
        fine: &wgpu::Texture,
        coarse: &wgpu::Texture,
        rain: f32,
        snow: f32,
        radius: f32,
        time: f32,
        heavy: f32,
        heavy_snow: f32,
        timer: &mut PassTimer,
    ) {
        if rain <= 0.0 && snow <= 0.0 {
            return;
        }
        let scene_view = scene.create_view(&Default::default());
        let (fine_v, coarse_v) = (fine.create_view(&Default::default()), coarse.create_view(&Default::default()));
        let draws = [(rain, [0.0f32, 0.28, 0.75, 0.12]), (snow, [1.0, 0.92, 1.25, 0.6])];
        let mut groups = Vec::new();
        for (k, (count, kind)) in draws.iter().enumerate() {
            if *count <= 0.0 {
                continue;
            }
            // (box.w: how much of a downpour/blizzard precipitation is drawn as)
            let u = [radius, radius * 1.4, time, if k == 0 { heavy } else { heavy_snow }, kind[0], kind[1], kind[2], kind[3]];
            queue.write_buffer(&self.uniforms[k], 0, bytemuck::cast_slice(&u));
            groups.push((
                count.round() as u32,
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("precip"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.uniforms[k].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&fine_v) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&coarse_v) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                }),
            ));
        }
        let ts = timer.render_writes("precip");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("precip"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.pipeline);
        rp.set_blend_constant(wgpu::Color { r: 0.94, g: 0.94, b: 0.94, a: 1.0 });
        for (count, group) in &groups {
            rp.set_bind_group(0, group, &[]);
            rp.draw(0..6, 0..*count);
        }
    }
}
