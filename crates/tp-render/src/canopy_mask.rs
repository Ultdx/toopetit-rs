//! Native-only launch option. There is no pipeline, frame allocation or
//! readback in a normal render. The pass reads the renderer's real hits.
use super::{Programs, RenderError, ShaderLibrary};

pub(super) struct CanopyMask {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    pub(super) diagnostic: crate::terrain_gen::CanopyDiagnostic,
    entries: [u32; 8],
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
            size: 48,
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
        let diagnostic = crate::terrain_gen::CanopyDiagnostic { zone, ..Default::default() };
        Ok(Some(Self { pipeline, layout, params, diagnostic, entries: [0; 8] }))
    }

    pub(super) fn reset(&mut self, free: &mut impl ExactSizeIterator<Item = u8>, active: bool, palette: usize) {
        self.entries = [0; 8];
        self.diagnostic.reset(free, active);
        let mode = if !active { "inactive" } else if self.diagnostic.tags.is_some() { "tags" } else { "materials" };
        eprintln!("canopy-mask mode={mode} palette={palette} zone={:?} tags={:?}", self.diagnostic.zone, self.diagnostic.tags);
    }

    pub(super) fn flag(&self, p: &mut super::GpuParams) {
        if let Some([volume, footprint]) = self.diagnostic.tags {
            p.crown_rows[volume as usize] = (u32::from(volume) << 8) | 64;
            p.crown_rows[footprint as usize] = u32::from(footprint) << 8;
        }
    }

    /// The flags and looks include the renderer's real aliases at this point.
    pub(super) fn finish(&mut self, palette: &tp_voxel::Palette, p: &super::GpuParams) {
        if let Some(tags) = self.diagnostic.tags {
            for m in tags {
                self.entries[usize::from(m >> 5)] |= 1u32 << (m & 31);
            }
            return;
        }
        for m in 1..=255u8 {
            let (word, bit) = (usize::from(m >> 5), 1u32 << (m & 31));
            if self.diagnostic.selected[word] & bit == 0 { continue; }
            let source = p.crown_source(m);
            let reason = if self.diagnostic.other[word] & bit != 0 {
                "shared"
            } else if (p.entries[usize::from(source)][3] as u32 & 8) == 0 {
                "non-leaf"
            } else {
                self.entries[usize::from(source >> 5)] |= 1u32 << (source & 31);
                "included"
            };
            #[cfg(not(target_arch = "wasm32"))]
            eprintln!("canopy-mask {reason} {}", super::canopy_colour(palette, p, m, m));
        }
    }

    pub(super) fn draw(
        &self, ctx: &super::GpuContext, encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView, hit: [&wgpu::Texture; 2], [w, h]: [u32; 2],
    ) {
        let mut data = [0u32; 12];
        data[..2].copy_from_slice(&[w, h]);
        data[4..].copy_from_slice(&self.entries);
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
