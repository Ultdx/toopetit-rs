//! Native-only launch option. There is no pipeline, frame allocation or
//! readback in a normal render. The pass reads the renderer's real hits.
use super::{Programs, RenderError, ShaderLibrary};

pub(super) struct CanopyMask {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    zone: Option<usize>,
    stamps: [u8; 2],
}

impl CanopyMask {
    pub(super) fn requested(
        device: &wgpu::Device,
        shaders: &mut ShaderLibrary,
        output: wgpu::TextureFormat,
    ) -> Result<Option<Self>, RenderError> {
        #[cfg(not(target_arch = "wasm32"))]
        let option = std::env::var("TP_CANOPY_MASK").ok();
        #[cfg(target_arch = "wasm32")]
        let option: Option<String> = None;
        let Some(s) = option else { return Ok(None) };
        let zone = match s.as_str() {
            "off" | "" => return Ok(None),
            "all" => None,
            _ => Some(s.parse::<usize>().map_err(|_| RenderError::Config(
                "TP_CANOPY_MASK expects all, off or a zone index".into()))?),
        };
        let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-canopy-mask"),
            entries: &[
                tex(0, wgpu::TextureSampleType::Float { filterable: false }),
                tex(1, wgpu::TextureSampleType::Sint),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-canopy-mask"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tp-canopy-mask"), bind_group_layouts: &[Some(&layout)], immediate_size: 0,
        });
        let module = shaders.load(device, "canopy_mask")?;
        let pipeline = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("tp-canopy-mask"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module, entry_point: Some("fs"), targets: &[Some(output.into())], compilation_options: Default::default(),
            }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(),
            multiview_mask: None, cache: None,
        });
        Ok(Some(Self { pipeline, layout, params, zone, stamps: [0; 2] }))
    }

    pub(super) fn reserve(&mut self, free: &mut impl Iterator<Item = u8>) -> Result<(Option<usize>, [u8; 2]), RenderError> {
        for t in &mut self.stamps {
            *t = free.next().ok_or_else(|| RenderError::Config("Canopy mask requires two spare render entries".into()))?;
        }
        eprintln!("canopy-mask zone={:?} volume={} footprint={}", self.zone, self.stamps[0], self.stamps[1]);
        Ok((self.zone, self.stamps))
    }

    pub(super) fn flag(&self, p: &mut super::GpuParams) {
        for (&slot, flags) in self.stamps.iter().zip([64.0, 0.0]) {
            if slot != 0 { p.entries[slot as usize] = [0.0, 0.0, 0.0, flags]; }
        }
    }

    pub(super) fn draw(
        &self, ctx: &super::GpuContext, encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView, hit: [&wgpu::Texture; 2], [w, h]: [u32; 2],
    ) {
        let data = [w, h, self.stamps[0] as u32, self.stamps[1] as u32];
        ctx.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-canopy-mask"), layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hit[0].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hit[1].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tp-canopy-mask"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target, depth_slice: None, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
#[test]
fn distance_mask_validates() {
    ShaderLibrary::validate_wgsl("canopy_mask", include_str!("../../../shaders/canopy_mask.wgsl")).unwrap();
}
