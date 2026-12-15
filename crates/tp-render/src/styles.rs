//! Image styles (phase 36): the outlines (`outline.ts`, 36.1) and the painting (`paint.ts`, 36.5). Off by default: no pass at all.
//! Not yet: the cel shading (`LIT_TOON`, a variant of the lighting shader) and the pixel art (`POST_PIXEL`, a variant of the final
//! pass), whose shader variants are not extracted.
//!
//! - **Outlines**: right after the rays (before the water, the clouds, the dust and the TAA), from the view pass's hit (its normal and
//!   distance, its voxel, object and matter) and the depth, never the image; a pixel's outline where a neighbour `width` pixels away
//!   is the sky, past its plane (a silhouette), another object, turned past the crease or of another matter; times the strength, the
//!   look's weight (`P.looks[4 l + 2].w`) and a fade from `near` to `far` metres; over the image by blending (one, src-alpha), the
//!   alpha (the distance the TAA reads) never written.
//! - **Painting**: an anisotropic Kuwahara filter (8 sectors of an ellipse along the image's structure tensor), after the
//!   anti-aliasing and before the exposure, the bloom and the final pass (which does not sharpen a painted image); its alpha the
//!   centre pixel's.

use tp_scene::style::ImageStyle;

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// The outlines' pass (`OutlinePass`).
pub struct OutlinePassGpu {
    pipe: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
}

impl OutlinePassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let module = shaders.load(device, "outline")?;
        let pipe = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("outline"),
            layout: None,
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs"),
                // (rgb = colour × w + image × (1 − w); the alpha, the distance, not written)
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-outline-u"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { pipe, uniform })
    }

    /// The outlines of `s` over `scene_view` (`OutlinePass.frame`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_view: &wgpu::TextureView,
        view_a: &wgpu::Texture,
        view_b: &wgpu::Texture,
        depth: &wgpu::Texture,
        (objects, slots): (&wgpu::Texture, &wgpu::Buffer),
        s: &ImageStyle,
        timer: &mut PassTimer,
    ) {
        let crease = if s.outline_crease > 0.0 { (s.outline_crease * std::f64::consts::PI / 180.0).cos() } else { -2.0 };
        let c = s.outline_color;
        let u: [f32; 12] = [
            s.outline as f32,
            s.outline_width as f32,
            s.outline_depth as f32,
            crease as f32,
            c[0] as f32,
            c[1] as f32,
            c[2] as f32,
            if s.outline_objects { 1.0 } else { 0.0 },
            s.outline_near as f32,
            s.outline_far as f32,
            if s.outline_materials { 1.0 } else { 0.0 },
            0.0,
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&u));
        let va = view_a.create_view(&Default::default());
        let vb = view_b.create_view(&Default::default());
        let dv = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-outline-bg"),
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&va) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&vb) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&dv) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&objects.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 6, resource: slots.as_entire_binding() },
            ],
        });
        let ts = timer.render_writes("outline");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("outline"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.pipe);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }
}

/// The painting's pass (`PaintPass`): the structure tensor, then the strokes, at `paint_scale` of the image.
pub struct PaintPassGpu {
    structure: wgpu::RenderPipeline,
    strokes: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// The tensor and the painted image, and their size.
    targets: Option<(wgpu::Texture, wgpu::Texture, u32, u32)>,
    none: wgpu::Texture,
}

impl PaintPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let module = shaders.load(device, "paint")?;
        let f = wgpu::ShaderStages::FRAGMENT;
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: f,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-paint-layout"),
            entries: &[
                tex(0),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: f, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: f,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex(3),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tp-paint"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let make = |entry: &str| {
            device.render_program(&wgpu::RenderPipelineDescriptor {
                label: Some("paint"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let (structure, strokes) = (make("structure"), make("strokes"));
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-paint-u"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-paint-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let none = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-paint-none"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Ok(Self { structure, strokes, layout, uniform, sampler, targets: None, none })
    }

    /// The painted image of `src` (`w` × `h`) for `s` (`PaintPass.frame`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        src_w: u32,
        src_h: u32,
        s: &ImageStyle,
        timer: &mut PassTimer,
    ) -> wgpu::TextureView {
        let scale = s.paint_scale.clamp(0.25, 1.0);
        let w = ((src_w as f64 * scale).round() as u32).max(1);
        let h = ((src_h as f64 * scale).round() as u32).max(1);
        if !matches!(self.targets, Some((_, _, tw, th)) if tw == w && th == h) {
            let mk = |label: &str| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            self.targets = Some((mk("tp-paint-tensor"), mk("tp-paint-out"), w, h));
        }
        let (tensor, out, _, _) = self.targets.as_ref().unwrap();
        let u: [f32; 12] = [
            s.paint_radius.max(1.0) as f32,
            s.paint_sharp as f32,
            s.paint_canvas as f32,
            s.paint_saturation as f32,
            s.paint.min(1.0) as f32,
            s.paint_hard as f32,
            1.0 / w as f32,
            1.0 / h as f32,
            s.paint_streaks as f32,
            s.paint_step.clamp(1.0, 4.0) as f32,
            0.0,
            0.0,
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&u));
        let tensor_view = tensor.create_view(&Default::default());
        let out_view = out.create_view(&Default::default());
        let none_view = self.none.create_view(&Default::default());
        for (pipe, target, read) in [(&self.structure, &tensor_view, &none_view), (&self.strokes, &out_view, &tensor_view)] {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-paint-bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(read) },
                ],
            });
            let ts = timer.render_writes("paint");
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("paint"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, &bg, &[]);
            rp.draw(0..3, 0..1);
        }
        out_view
    }
}
