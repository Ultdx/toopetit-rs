//! What the lighting wants of each pixel and reads from an image, worked out before it by passes of their own, by tiles (`ray_phase42.wgsl`): the shadow rays of
//! the near lamps and of the bodies out of the sun's maps (`shadeRays`), what matter has close to (`closeTiles`, `close_up.rs`). In the lighting's own
//! program, the largest, a ray per pixel cost it up to ten times what it costs here.

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

pub struct TilePass {
    label: &'static str,
    out: u32,
    layout: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
    image: Option<wgpu::Texture>,
}

impl TilePass {
    /// The pass of `entry`, its image written at binding `out` of group 1, a uniform at binding 8 if `uniform`.
    fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary, ray_layout: &wgpu::BindGroupLayout, label: &'static str, entry: &str, out: u32, uniform: bool) -> Result<Self, RenderError> {
        let bound = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let read = |sample_type| wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let image = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba8Unorm,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let mut entries = vec![bound(0, read(wgpu::TextureSampleType::Float { filterable: false })), bound(1, read(wgpu::TextureSampleType::Sint)), bound(out, image)];
        if uniform {
            entries.push(bound(8, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(ray_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipe = device.compute_program(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: shaders.load(device, "ray_phase42")?,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { label, out, layout, pipe, image: None })
    }

    /// The shadow rays: the bodies' in the sun in x, the strongest lamp's in y.
    pub fn shadow_rays(device: &wgpu::Device, shaders: &mut ShaderLibrary, ray_layout: &wgpu::BindGroupLayout) -> Result<Self, RenderError> {
        Self::new(device, shaders, ray_layout, "shadow-rays", "shadeRays", 9, false)
    }

    /// What matter has close to (the rules its rock is cut by in `uniform`, given to `encode`).
    pub fn close_up(device: &wgpu::Device, shaders: &mut ShaderLibrary, ray_layout: &wgpu::BindGroupLayout) -> Result<Self, RenderError> {
        Self::new(device, shaders, ray_layout, "close-up", "closeTiles", 10, true)
    }

    /// What the last pass left.
    pub fn image(&self) -> &wgpu::Texture {
        self.image.as_ref().expect("read before a pass made it")
    }

    /// The pass over the view's hits (`view`, the traced size `size`), its group 0 as the lighting's.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        view: [&wgpu::Texture; 2],
        uniform: Option<&wgpu::Buffer>,
        size: [u32; 2],
        timer: &mut PassTimer,
    ) {
        if self.image.as_ref().is_none_or(|t| [t.width(), t.height()] != size) {
            self.image = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some(self.label),
                size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }));
        }
        let [a, b, out] = [view[0], view[1], self.image()].map(|t| t.create_view(&Default::default()));
        let mut entries: Vec<wgpu::BindGroupEntry> =
            [(0, &a), (1, &b), (self.out, &out)].map(|(binding, v)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }).into();
        entries.extend(uniform.map(|u| wgpu::BindGroupEntry { binding: 8, resource: u.as_entire_binding() }));
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.label), layout: &self.layout, entries: &entries });
        let ts = timer.compute_writes(self.label);
        let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(self.label), timestamp_writes: ts });
        cp.set_pipeline(&self.pipe);
        cp.set_bind_group(0, group, &[]);
        cp.set_bind_group(1, &bg1, &[]);
        cp.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
}
