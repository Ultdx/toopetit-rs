//! Grains, debris and dust particles (`renderer.ts`: `setParticles`, the `particle-light` pass and the particles drawn after the
//! rays): each particle a ballistic segment of 12 floats (its start and step, its velocity and resting flag, its last step, its
//! palette entry, its size in cm, `tp_physics::DebrisField::pack_segments`), placed by the GPU at the shown time. Its light is
//! traced first, one texel a particle in a texture 256 wide (`particle_light.wgsl`: the sky over three directions and the sun, or
//! the light grids and the sun's map where they are), with the rays pass' group 0; then a cube of 36 vertices an instance
//! (`particle.wgsl`) over the scene's image, tested against the view's depth, its alpha the negative distance (the TAA takes a
//! grain as it is, without history).

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;
use crate::water::ViewCamera;

/// Floats a particle (`debris-field.ts` `SEGMENT`).
pub const PARTICLE_FLOATS: usize = 12;
/// Particles a row of the light texture (`PARTICLE_ROW`).
pub const PARTICLE_ROW: u32 = 256;
/// The most particles drawn (the oracle draws all it is given; 64 rows of light).
pub const PARTICLES_MOST: usize = 256 * 256;

pub struct ParticlePassGpu {
    draw_layout: wgpu::BindGroupLayout,
    light_layout: wgpu::BindGroupLayout,
    draw_pipe: wgpu::RenderPipeline,
    light_pipe: wgpu::RenderPipeline,
    cube_buf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    inst_cap: usize,
    view_buf: wgpu::Buffer,
    light_tex: Option<wgpu::Texture>,
    count: u32,
}

impl ParticlePassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary, ray_layout: &wgpu::BindGroupLayout) -> Result<Self, RenderError> {
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-particles-bgl"),
            entries: &[
                uniform_entry(0, vf),
                uniform_entry(1, vf),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-particle-light-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let module = shaders.load(device, "particle")?;
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let instance_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 4 },
        ];
        let vertex_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
        ];
        let draw_pipe = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("particle"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                buffers: &[
                    wgpu::VertexBufferLayout { array_stride: 24, step_mode: wgpu::VertexStepMode::Vertex, attributes: &vertex_attrs },
                    wgpu::VertexBufferLayout { array_stride: 48, step_mode: wgpu::VertexStepMode::Instance, attributes: &instance_attrs },
                ],
                compilation_options: Default::default(),
            },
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
            // (without its depth written, a cube's last faces were seen through its first: of the two along an axis, the one turned away, lit as such, as often as not)
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            // (the oracle's `depthStencil(false)`: tested, not written)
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

        let module = shaders.load(device, "particle_light")?;
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle-light"),
            bind_group_layouts: &[Some(ray_layout), Some(&light_layout)],
            immediate_size: 0,
        });
        let light_pipe = device.render_program(&wgpu::RenderPipelineDescriptor {
            label: Some("particle-light"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // A unit cube (36 vertices: corner, normal), as the oracle's.
        let mut cube: Vec<f32> = Vec::with_capacity(36 * 6);
        for n in [[0.0f32, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
            let a = n.iter().position(|&v| v != 0.0).unwrap();
            let others: Vec<usize> = (0..3).filter(|&i| i != a).collect();
            // (its corners turn as seen from outside: x and z the other way round than the two other pairs)
            let (u, w) = if (n[a] > 0.0) == (a != 1) { (others[0], others[1]) } else { (others[1], others[0]) };
            for (s, t) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut c = [0.0f32; 3];
                c[a] = n[a] * 0.5;
                c[u] = s * 0.5;
                c[w] = t * 0.5;
                cube.extend_from_slice(&c);
                cube.extend_from_slice(&n);
            }
        }
        let cube_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-particles-cube"),
            size: (cube.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: true,
        });
        cube_buf.slice(..).get_mapped_range_mut().copy_from_slice(bytemuck::cast_slice(&cube));
        cube_buf.unmap();
        let inst_cap = 4096;
        let inst_buf = instance_buffer(device, inst_cap);
        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-particles-view"),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { draw_layout, light_layout, draw_pipe, light_pipe, cube_buf, inst_buf, inst_cap, view_buf, light_tex: None, count: 0 })
    }

    /// The particles to draw (`PARTICLE_FLOATS` floats each), uploaded now (`setParticles`).
    pub fn set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) {
        let n = (data.len() / PARTICLE_FLOATS).min(PARTICLES_MOST);
        self.count = n as u32;
        if n == 0 {
            return;
        }
        if n > self.inst_cap {
            self.inst_cap = n.next_power_of_two();
            self.inst_buf = instance_buffer(device, self.inst_cap);
        }
        queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&data[..n * PARTICLE_FLOATS]));
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// Clear all uploaded particles when switching scenes so previous-scene debris never leaks.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Their light traced, then their cubes drawn over the scene's image. `now_ticks`: the shown time in steps of 1/60 s,
    /// unwrapped (a particle's start and end are steps of the world).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        ray_group: &wgpu::BindGroup,
        scene_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        camera: ViewCamera,
        now_ticks: f64,
        timer: &mut PassTimer,
    ) {
        if self.count == 0 {
            return;
        }
        // The view: the projection without the eye's translation (the shader projects the point less the eye), the time.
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
        let mut data = [0.0f32; 64];
        for col in 0..4 {
            for row in 0..4 {
                data[col * 4 + row] = rows[row][col];
            }
        }
        data[16] = now_ticks as f32;
        data[17] = self.count as f32;
        queue.write_buffer(&self.view_buf, 0, bytemuck::cast_slice(&data));

        let lines = self.count.div_ceil(PARTICLE_ROW);
        if self.light_tex.as_ref().is_none_or(|t| t.height() < lines) {
            self.light_tex = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tp-particle-light"),
                size: wgpu::Extent3d { width: PARTICLE_ROW, height: lines.max(16), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }));
        }
        let light_view = self.light_tex.as_ref().unwrap().create_view(&Default::default());
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-particle-light-bg"),
            layout: &self.light_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
            ],
        });
        {
            let ts = timer.render_writes("particle-light");
            let mut lp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particle-light"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &light_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            lp.set_pipeline(&self.light_pipe);
            lp.set_bind_group(0, ray_group, &[]);
            lp.set_bind_group(1, &light_bg, &[]);
            lp.set_scissor_rect(0, 0, PARTICLE_ROW, lines);
            lp.draw(0..3, 0..1);
        }

        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-particles-bg"),
            layout: &self.draw_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&light_view) },
            ],
        });
        let ts = timer.render_writes("particles");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("particles"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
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
        rp.set_pipeline(&self.draw_pipe);
        rp.set_bind_group(0, &draw_bg, &[]);
        rp.set_vertex_buffer(0, self.cube_buf.slice(..));
        rp.set_vertex_buffer(1, self.inst_buf.slice(..));
        rp.draw(0..36, 0..self.count);
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn instance_buffer(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tp-particles-instances"),
        size: (cap * PARTICLE_FLOATS * 4).max(4096) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
