//! Lighting, shadow cascades, toroidal 3D sky/torch grids, sunlight color bounce, beam acceleration,
//! contact AO, smooth surface fitting, and volumetric sunlight passes (`planner.ts` & `renderer.ts` parity).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::atlas::{BrickAtlas, ROW_BITS, ROW_MASK};
use crate::error::RenderError;
use crate::objects::ScenePointLight;
use crate::params::GpuParams;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;
use crate::tree_lod::{BrickGpuJob, RenderTreeLod};

pub const SKY_GRID_DIMS: [u32; 3] = [160, 96, 160];
pub const COARSE_GRID_DIMS: [u32; 3] = [128, 40, 128];
pub const SUN_MAP_SIZE: u32 = 1024;
pub const SUN_FINE_SIZE: u32 = 512;
pub const SUN_TILES_MAX: usize = 40_960;
const NORMAL_JOBS_MAX: usize = 256;
const SURFACE_JOBS_MAX: usize = 512;
const AO_JOBS_MAX: usize = 256;

/// Sun/moon, sky gradient, horizon glow, and fog state for a time of day (`planner.ts:skyAt`).
#[derive(Clone, Debug)]
pub struct SkyState {
    pub light: [f32; 3],
    pub light_color: [f32; 3],
    pub sky_light: [f32; 3],
    pub sky: [f32; 3],
    pub fog: [f32; 3],
    pub horizon: [f32; 3],
    pub stars: f32,
    pub sun: [f32; 3],
    pub disc: f32,
    pub elevation: f32,
    pub day: f32,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Compute sun/moon/sky/fog colors for `hours` (`0..24`, or `None` for fixed default sun).
pub fn sky_at(hours: Option<f32>, env_sky: [f32; 3], env_fog: [f32; 3], daylight: f32) -> SkyState {
    let fixed_sun = Vec3::new(-0.35, 1.0, 0.45).normalize();
    let Some(hours) = hours else {
        let d = 0.05 + 0.95 * daylight;
        return SkyState {
            light: fixed_sun.to_array(),
            light_color: [0.62 * d, 0.62 * d, 0.62 * d],
            sky_light: [0.40 * d, 0.41 * d, 0.43 * d],
            sky: [env_sky[0] * d, env_sky[1] * d, env_sky[2] * d],
            fog: [env_fog[0] * d, env_fog[1] * d, env_fog[2] * d],
            horizon: [0.0, 0.0, 0.0],
            stars: 0.0,
            sun: fixed_sun.to_array(),
            disc: 0.0,
            elevation: fixed_sun.y,
            day: daylight,
        };
    };

    let h = hours.rem_euclid(24.0);
    let a = ((h - 6.0) / 12.0) * std::f32::consts::PI;
    let sun = Vec3::new(a.cos(), a.sin(), 0.35).normalize();
    let e = sun.y;
    let day = smoothstep(-0.12, 0.18, e);
    let warm = 1.0 - smoothstep(0.02, 0.40, e);
    let up = smoothstep(-0.03, 0.05, e);
    let night = 1.0 - smoothstep(-0.20, -0.02, e);
    let moon = Vec3::new(-sun.x, (-sun.y).max(0.25), 0.2).normalize();

    let light_color = if e > -0.02 {
        let base = mix3([0.66, 0.64, 0.60], [0.95, 0.45, 0.20], warm);
        [base[0] * up, base[1] * up, base[2] * up]
    } else {
        [0.05 * night, 0.065 * night, 0.10 * night]
    };

    let night_sky = [0.008, 0.012, 0.03];
    let warm_sky = [env_sky[0] * 0.8 + 0.12, env_sky[1] * 0.75 + 0.03, env_sky[2] * 0.6];
    let sky = mix3(night_sky, mix3(env_sky, warm_sky, warm * 0.6), day);
    let fog = mix3([0.01, 0.014, 0.028], mix3(env_fog, [0.85, 0.55, 0.38], warm * 0.55), day);
    let sky_light = mix3([0.02, 0.025, 0.045], mix3([0.38, 0.40, 0.44], [0.30, 0.26, 0.30], warm), day);
    let horizon = [1.0 * warm * day, 0.42 * warm * day, 0.16 * warm * day];

    SkyState {
        light: if e > -0.02 { sun.to_array() } else { moon.to_array() },
        light_color,
        sky_light,
        sky,
        fog,
        horizon,
        stars: night,
        sun: sun.to_array(),
        disc: smoothstep(-0.04, 0.01, e),
        elevation: e,
        day,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridPassUniform {
    lo: [i32; 4],
    dims: [i32; 4],
    wrap: [i32; 4],
    prev: [i32; 4],
    decay: [f32; 4],
    bounce: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BouncePassUniform {
    lo: [i32; 4],
    dims: [i32; 4],
    prev: [i32; 4],
    fine: [i32; 4],
    fine_dims: [i32; 4],
    fine_wrap: [i32; 4],
    keep: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SunMapsUniform {
    maps: [[f32; 4]; 16],
    count: [u32; 4],
    fine: [[f32; 4]; 4],
    world: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeUniform {
    size: [f32; 4],
    medium: [f32; 4],
}

/// Ping-pong 3D light grid (fine or coarse) + optional half-res sunlight bounce grid.
pub struct LightGridGpu {
    pub dims: [u32; 3],
    pub cell_voxels: i32,
    pub level: i32,
    pub eye_at: [i32; 3],
    pub walk_step: f32,
    pub walk_level: f32,
    pub decay_scale: f32,

    pub tex_a: wgpu::Texture,
    pub tex_b: wgpu::Texture,
    pub view_tex: wgpu::Texture,
    pub emit_tex: wgpu::Texture,
    pub above_buf: wgpu::Buffer,
    pub uniform_buf: wgpu::Buffer,
    pub seeds_buf: wgpu::Buffer,

    pub bounce_a: wgpu::Texture,
    pub bounce_b: wgpu::Texture,
    pub bounce_view: wgpu::Texture,
    pub bounce_uniform: wgpu::Buffer,

    pub at: usize,
    pub last_base: Option<[i32; 3]>,
    pub last_corner: Option<[i32; 3]>,
    pub bounce_lo: Option<[i32; 3]>,
    emit_lit: Vec<[u32; 3]>,
}

impl LightGridGpu {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        label: &str,
        dims: [u32; 3],
        cell_voxels: i32,
        level: i32,
        eye_at: [i32; 3],
        walk_step: f32,
        walk_level: f32,
        decay_scale: f32,
        with_bounce: bool,
    ) -> Self {
        let half = if with_bounce {
            [(dims[0] >> 1).max(1), (dims[1] >> 1).max(1), (dims[2] >> 1).max(1)]
        } else {
            [1, 1, 1]
        };
        let mk3d = |name: &str, d: [u32; 3], is_view: bool| {
            let usage = if is_view {
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
            } else {
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
            };
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(name),
                size: wgpu::Extent3d { width: d[0], height: d[1], depth_or_array_layers: d[2] },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage,
                view_formats: &[],
            })
        };
        let tex_a = mk3d(&format!("{label}-a"), dims, false);
        let tex_b = mk3d(&format!("{label}-b"), dims, false);
        let view_tex = mk3d(&format!("{label}-view"), dims, true);
        let emit_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label}-emit")),
            size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let above_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-above")),
            size: ((dims[0] * dims[2] * 4) as u64).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-uniform")),
            size: std::mem::size_of::<GridPassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seeds_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-seeds")),
            size: ((half[0] * half[1] * half[2] * 4) as u64).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bounce_a = mk3d(&format!("{label}-bounce-a"), half, false);
        let bounce_b = mk3d(&format!("{label}-bounce-b"), half, false);
        let bounce_view = mk3d(&format!("{label}-bounce-view"), half, true);
        let bounce_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-bounce-u")),
            size: std::mem::size_of::<BouncePassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            dims,
            cell_voxels,
            level,
            eye_at,
            walk_step,
            walk_level,
            decay_scale,
            tex_a,
            tex_b,
            view_tex,
            emit_tex,
            above_buf,
            uniform_buf,
            seeds_buf,
            bounce_a,
            bounce_b,
            bounce_view,
            bounce_uniform,
            at: 0,
            last_base: None,
            last_corner: None,
            bounce_lo: None,
            emit_lit: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.last_base = None;
        self.last_corner = None;
        self.bounce_lo = None;
        self.emit_lit.clear();
    }
}

/// Active sun cascade state.
#[derive(Clone, Debug)]
struct CascadeState {
    center: [f32; 3],
    u: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    texel: f32,
    size: u32,
    depth: f32,
    ready: bool,
}

impl Default for CascadeState {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 0.0, 1.0],
            l: [0.0, 1.0, 0.0],
            texel: 1.0,
            size: SUN_MAP_SIZE,
            depth: 300.0,
            ready: false,
        }
    }
}

/// Complete lighting & auxiliary compute pass suite for `VoxelRenderer`.
pub struct LightingSystem {
    pub sky_sampler: wgpu::Sampler,
    pub fine_grid: LightGridGpu,
    pub coarse_grid: LightGridGpu,
    pub sun_maps: [wgpu::Texture; 4], // 0,1 = near(+fine), 2,3 = far(+world)
    pub torch_maps: wgpu::Texture,
    pub beam_tex: wgpu::Texture,
    pub beam_none: wgpu::Texture,
    pub beam_w: u32,
    pub beam_h: u32,

    pub sun_fade_buf: wgpu::Buffer,
    pub sun_world_buf: wgpu::Buffer,
    pub contact_buf: wgpu::Buffer,
    pub toon_buf: wgpu::Buffer,

    sun_map_uniform: wgpu::Buffer,
    sun_tiles_buf: wgpu::Buffer,
    sun_map_layout: wgpu::BindGroupLayout,
    sun_map_pipe: wgpu::ComputePipeline,

    grid_layout: wgpu::BindGroupLayout,
    column_pipe: wgpu::ComputePipeline,
    spread_pipe: wgpu::ComputePipeline,

    bounce_layout: wgpu::BindGroupLayout,
    bounce_pipe: wgpu::ComputePipeline,

    normals_layout: wgpu::BindGroupLayout,
    normals_pipe: wgpu::ComputePipeline,
    ao_pipe: wgpu::ComputePipeline,
    normals_jobs_buf: wgpu::Buffer,
    normals_out_buf: wgpu::Buffer,
    ao_jobs_buf: wgpu::Buffer,
    ao_out_buf: wgpu::Buffer,

    surface_layout: wgpu::BindGroupLayout,
    surface_pipe: wgpu::ComputePipeline,
    surface_jobs_buf: wgpu::Buffer,
    surface_out_buf: wgpu::Buffer,

    beam_pipe: wgpu::RenderPipeline,

    vol_march_layout: wgpu::BindGroupLayout,
    vol_apply_layout: wgpu::BindGroupLayout,
    vol_march_pipe: wgpu::ComputePipeline,
    vol_apply_pipe: wgpu::RenderPipeline,
    vol_uniform: wgpu::Buffer,
    vol_tex: wgpu::Texture,
    vol_w: u32,
    vol_h: u32,

    near_cascade: CascadeState,
    far_cascade: CascadeState,
    sun_needs_refresh: bool,
    pub version: u64,
}

impl LightingSystem {
    pub fn new(
        device: &wgpu::Device,
        shaders: &mut ShaderLibrary,
        ray_layout: &wgpu::BindGroupLayout,
    ) -> Result<Self, RenderError> {
        let sky_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-sky-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fine_grid = LightGridGpu::new(
            device,
            "tp-fine-grid",
            SKY_GRID_DIMS,
            16,
            4,
            [80, 48, 80],
            64.0,
            6.0,
            1.0,
            true,
        );
        let coarse_grid = LightGridGpu::new(
            device,
            "tp-coarse-grid",
            COARSE_GRID_DIMS,
            128,
            7,
            [64, 20, 64],
            256.0,
            8.0,
            8.0,
            false,
        );

        let sun_maps = std::array::from_fn(|k| {
            let w = if k < 2 { SUN_MAP_SIZE } else { SUN_MAP_SIZE * 2 };
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(if k < 2 { "tp-sun-near" } else { "tp-sun-far" }),
                size: wgpu::Extent3d { width: w, height: SUN_MAP_SIZE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });

        let torch_maps = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-torch-maps"),
            size: wgpu::Extent3d { width: 384, height: 512, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });

        let beam_none = create_beam_tex(device, 1, 1);
        let beam_tex = create_beam_tex(device, 161, 91);

        let sun_fade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-sun-fade"),
            size: 80,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_world_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-sun-world"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let contact_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-contact"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let toon_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-toon"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sun_map_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-sun-map-u"),
            size: std::mem::size_of::<SunMapsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-sun-tiles"),
            size: (SUN_TILES_MAX * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let c = wgpu::ShaderStages::COMPUTE;
        let sun_map_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-sun-map-bgl"),
            entries: &[
                bgl_uniform(0, c),
                bgl_storage_ro(1, c),
                bgl_storage_tex_2d(2, c, wgpu::TextureFormat::R32Float),
                bgl_storage_tex_2d(3, c, wgpu::TextureFormat::R32Float),
                bgl_storage_tex_2d(4, c, wgpu::TextureFormat::R32Float),
                bgl_storage_tex_2d(5, c, wgpu::TextureFormat::R32Float),
            ],
        });

        let grid_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-sky-grid-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: c,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                bgl_uniform(2, c),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                bgl_storage_rw(4, c),
                bgl_storage_rw(5, c),
            ],
        });

        let bounce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-bounce-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: c,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_storage_ro(2, c),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: c,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                bgl_uniform(5, c),
            ],
        });

        let normals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-normals-bgl"),
            entries: &[bgl_uniform(0, c), bgl_storage_rw(1, c)],
        });
        let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-surface-fit-bgl"),
            entries: &[bgl_uniform(0, c), bgl_storage_rw(1, c)],
        });

        let normals_jobs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-normals-jobs"),
            size: (16 + 32 * NORMAL_JOBS_MAX) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let normals_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-normals-out"),
            size: (NORMAL_JOBS_MAX * 1024) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ao_jobs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-ao-jobs"),
            size: (16 + 32 * AO_JOBS_MAX) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ao_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-ao-out"),
            size: (AO_JOBS_MAX * 256) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let surface_jobs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-surface-jobs"),
            size: (16 + 4 * SURFACE_JOBS_MAX) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surface_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-surface-out"),
            size: (SURFACE_JOBS_MAX * 512) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let vol_march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-vol-march-bgl"),
            entries: &[
                bgl_uniform(0, c),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: c,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_storage_tex_2d(6, c, wgpu::TextureFormat::Rgba16Float),
                bgl_uniform(7, c),
            ],
        });
        let f = wgpu::ShaderStages::FRAGMENT;
        let vol_apply_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-vol-apply-bgl"),
            entries: &[
                bgl_uniform(0, f),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let vol_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-vol-u"),
            size: std::mem::size_of::<VolumeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_tex = create_vol_tex(device, 1, 1);

        let sun_map_pipe = build_sun_map_pipe(device, shaders, ray_layout, &sun_map_layout)?;
        let (column_pipe, spread_pipe) = build_sky_grid_pipes(device, shaders, ray_layout, &grid_layout)?;
        let bounce_pipe = build_bounce_pipe(device, shaders, &bounce_layout)?;
        let (normals_pipe, ao_pipe) = build_normals_pipes(device, shaders, ray_layout, &normals_layout)?;
        let surface_pipe = build_surface_fit_pipe(device, shaders, ray_layout, &surface_layout)?;
        let beam_pipe = build_beam_pipe(device, shaders, ray_layout)?;
        let (vol_march_pipe, vol_apply_pipe) =
            build_volume_pipes(device, shaders, &vol_march_layout, &vol_apply_layout)?;

        Ok(Self {
            sky_sampler,
            fine_grid,
            coarse_grid,
            sun_maps,
            torch_maps,
            beam_tex,
            beam_none,
            beam_w: 161,
            beam_h: 91,
            sun_fade_buf,
            sun_world_buf,
            contact_buf,
            toon_buf,
            sun_map_uniform,
            sun_tiles_buf,
            sun_map_layout,
            sun_map_pipe,
            grid_layout,
            column_pipe,
            spread_pipe,
            bounce_layout,
            bounce_pipe,
            normals_layout,
            normals_pipe,
            ao_pipe,
            normals_jobs_buf,
            normals_out_buf,
            ao_jobs_buf,
            ao_out_buf,
            surface_layout,
            surface_pipe,
            surface_jobs_buf,
            surface_out_buf,
            beam_pipe,
            vol_march_layout,
            vol_apply_layout,
            vol_march_pipe,
            vol_apply_pipe,
            vol_uniform,
            vol_tex,
            vol_w: 1,
            vol_h: 1,
            near_cascade: CascadeState::default(),
            far_cascade: CascadeState::default(),
            sun_needs_refresh: true,
            version: 1,
        })
    }

    pub fn invalidate_for_scene(&mut self) {
        self.fine_grid.reset();
        self.coarse_grid.reset();
        self.near_cascade.ready = false;
        self.far_cascade.ready = false;
        self.sun_needs_refresh = true;
    }

    pub fn mark_sun_dirty(&mut self) {
        self.sun_needs_refresh = true;
    }

    pub fn ensure_beam_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let bw = w.div_ceil(8) + 1;
        let bh = h.div_ceil(8) + 1;
        if bw != self.beam_w || bh != self.beam_h {
            self.beam_tex = create_beam_tex(device, bw, bh);
            self.beam_w = bw;
            self.beam_h = bh;
            self.version += 1;
        }
    }

    /// Hot-reload any changed lighting shaders while preserving last-good pipelines on error.
    pub fn reload_shader(
        &mut self,
        device: &wgpu::Device,
        shaders: &mut ShaderLibrary,
        ray_layout: &wgpu::BindGroupLayout,
        name: &str,
    ) -> Result<(), RenderError> {
        match name {
            "sun_map_far" => {
                self.sun_map_pipe = build_sun_map_pipe(device, shaders, ray_layout, &self.sun_map_layout)?;
            }
            "sky_grid" => {
                let (col, spr) = build_sky_grid_pipes(device, shaders, ray_layout, &self.grid_layout)?;
                self.column_pipe = col;
                self.spread_pipe = spr;
            }
            "bounce" => {
                self.bounce_pipe = build_bounce_pipe(device, shaders, &self.bounce_layout)?;
            }
            "normals" => {
                let (n, a) = build_normals_pipes(device, shaders, ray_layout, &self.normals_layout)?;
                self.normals_pipe = n;
                self.ao_pipe = a;
            }
            "surface_fit" => {
                self.surface_pipe = build_surface_fit_pipe(device, shaders, ray_layout, &self.surface_layout)?;
            }
            "beam" => {
                self.beam_pipe = build_beam_pipe(device, shaders, ray_layout)?;
            }
            "volume" => {
                let (m, a) = build_volume_pipes(device, shaders, &self.vol_march_layout, &self.vol_apply_layout)?;
                self.vol_march_pipe = m;
                self.vol_apply_pipe = a;
            }
            _ => {}
        }
        Ok(())
    }

    /// Plan sun shadow cascades for `eye_m` & `sun_dir`, writing `GpuParams` fields and returning
    /// tiles to trace this frame (near + far).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_sun_maps(
        &mut self,
        params: &mut GpuParams,
        eye_m: [f64; 3],
        ground_y: Option<f64>,
        has_terrain: bool,
        sun_map_on: bool,
        sun_range: f32,
        sun_far_range: f32,
        sun_soft: f32,
    ) -> Vec<u32> {
        if !sun_map_on || !has_terrain {
            params.sun_map_v = [0.0; 4];
            params.sun_far_v = [0.0; 4];
            params.grids[2] = 0.0;
            params.grids[3] = 0.0;
            return Vec::new();
        }

        let l = Vec3::new(params.sun_dir[0], params.sun_dir[1], params.sun_dir[2]).normalize_or_zero();
        if l.length_squared() < 0.5 || l.y <= 0.01 {
            params.sun_map_v = [0.0; 4];
            params.sun_far_v = [0.0; 4];
            return Vec::new();
        }
        let up_ref = if l.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
        let u = up_ref.cross(l).normalize();
        let v = l.cross(u).normalize();

        let foot_y = match ground_y {
            Some(gy) if gy < eye_m[1] => gy,
            _ => eye_m[1],
        };
        let foot = Vec3::new(eye_m[0] as f32, foot_y as f32, eye_m[2] as f32);
        let eye = Vec3::new(eye_m[0] as f32, eye_m[1] as f32, eye_m[2] as f32);

        let mut tiles = Vec::new();

        // Near cascade (slot 0)
        let near_texel = (2.0 * sun_range) / SUN_MAP_SIZE as f32;
        let near_height = 150.0f32;
        let near_center = u * ((foot.dot(u) / near_texel).round() * near_texel - 0.5 * near_texel)
            + v * ((foot.dot(v) / near_texel).round() * near_texel - 0.5 * near_texel)
            + l * (eye.dot(l) + near_height);
        let near_moved = !self.near_cascade.ready
            || self.sun_needs_refresh
            || Vec3::from_array(self.near_cascade.l).dot(l) < 0.99999
            || (eye - Vec3::from_array(self.near_cascade.center)).dot(u).abs() > sun_range * 0.25
            || (eye - Vec3::from_array(self.near_cascade.center)).dot(v).abs() > sun_range * 0.25;

        if near_moved {
            self.near_cascade = CascadeState {
                center: near_center.to_array(),
                u: u.to_array(),
                v: v.to_array(),
                l: l.to_array(),
                texel: near_texel,
                size: SUN_MAP_SIZE,
                depth: 2.0 * near_height + 2.0 * sun_range,
                ready: true,
            };
            let n = SUN_MAP_SIZE >> 3;
            for ty in 0..n {
                for tx in 0..n {
                    tiles.push(tx | (ty << 10) | (0 << 20));
                }
            }
        }

        // Far cascade (slot 2)
        let far_texel = (2.0 * sun_far_range) / SUN_MAP_SIZE as f32;
        let far_height = sun_far_range + 150.0;
        let far_center = u * ((foot.dot(u) / far_texel).round() * far_texel - 0.5 * far_texel)
            + v * ((foot.dot(v) / far_texel).round() * far_texel - 0.5 * far_texel)
            + l * (eye.dot(l) + far_height);
        let far_moved = !self.far_cascade.ready
            || self.sun_needs_refresh
            || Vec3::from_array(self.far_cascade.l).dot(l) < 0.9998
            || (eye - Vec3::from_array(self.far_cascade.center)).dot(u).abs() > sun_far_range * 0.25
            || (eye - Vec3::from_array(self.far_cascade.center)).dot(v).abs() > sun_far_range * 0.25;

        if far_moved {
            self.far_cascade = CascadeState {
                center: far_center.to_array(),
                u: u.to_array(),
                v: v.to_array(),
                l: l.to_array(),
                texel: far_texel,
                size: SUN_MAP_SIZE,
                depth: 2.0 * far_height + 2.0 * sun_far_range,
                ready: true,
            };
            let n = SUN_MAP_SIZE >> 3;
            for ty in 0..n {
                for tx in 0..n {
                    if tiles.len() < SUN_TILES_MAX {
                        tiles.push(tx | (ty << 10) | (2 << 20));
                    }
                }
            }
        }

        self.sun_needs_refresh = false;

        let nc = &self.near_cascade;
        params.sun_map_o = [nc.center[0], nc.center[1], nc.center[2], nc.texel];
        params.sun_map_u = [nc.u[0], nc.u[1], nc.u[2], nc.size as f32];
        params.sun_map_v = [nc.v[0], nc.v[1], nc.v[2], sun_soft.max(1e-4)];
        params.sun_map_l = [nc.l[0], nc.l[1], nc.l[2], nc.depth];

        let fc = &self.far_cascade;
        params.sun_far_o = [fc.center[0], fc.center[1], fc.center[2], fc.texel];
        params.sun_far_u = [fc.u[0], fc.u[1], fc.u[2], fc.size as f32];
        params.sun_far_v = [fc.v[0], fc.v[1], fc.v[2], sun_soft.max(1e-4)];
        params.sun_far_l = [fc.l[0], fc.l[1], fc.l[2], 1.0]; // sunChain = 1

        // No separate fine sub-sheet in this baseline (`grids.zw = 0`).
        params.grids[2] = 0.0;
        params.grids[3] = 0.0;

        tiles
    }

    /// Encode sun shadow map trace compute pass for the given `tiles`.
    pub fn encode_sun_maps(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ray_group_sun: &wgpu::BindGroup,
        tiles: &[u32],
        timer: &mut PassTimer,
    ) {
        if tiles.is_empty() {
            return;
        }
        let n = tiles.len().min(SUN_TILES_MAX);
        let mut u = SunMapsUniform::zeroed();
        let nc = &self.near_cascade;
        u.maps[0] = [nc.center[0], nc.center[1], nc.center[2], nc.texel];
        u.maps[1] = [nc.u[0], nc.u[1], nc.u[2], nc.size as f32];
        u.maps[2] = [nc.v[0], nc.v[1], nc.v[2], 0.0];
        u.maps[3] = [nc.l[0], nc.l[1], nc.l[2], nc.depth];
        let fc = &self.far_cascade;
        u.maps[8] = [fc.center[0], fc.center[1], fc.center[2], fc.texel];
        u.maps[9] = [fc.u[0], fc.u[1], fc.u[2], fc.size as f32];
        u.maps[10] = [fc.v[0], fc.v[1], fc.v[2], 0.0];
        u.maps[11] = [fc.l[0], fc.l[1], fc.l[2], fc.depth];
        u.count = [n as u32, 0, 0, 0];

        queue.write_buffer(&self.sun_map_uniform, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&self.sun_tiles_buf, 0, bytemuck::cast_slice(&tiles[..n]));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-sun-map-bg"),
            layout: &self.sun_map_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.sun_map_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.sun_tiles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.sun_maps[0].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.sun_maps[1].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.sun_maps[2].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.sun_maps[3].create_view(&Default::default())) },
            ],
        });

        let ts = timer.compute_writes("sun-map");
        let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sun-map"),
            timestamp_writes: ts,
        });
        cp.set_pipeline(&self.sun_map_pipe);
        cp.set_bind_group(0, ray_group_sun, &[]);
        cp.set_bind_group(1, &bg, &[]);
        let gx = (n as u32).min(1024);
        let gy = (n as u32).div_ceil(1024);
        cp.dispatch_workgroups(gx, gy, 1);
    }

    /// Plan and dispatch fine + coarse 3D toroidal sky/torch light grids and sunlight color bounce.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_and_encode_light_grids(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ray_group: &wgpu::BindGroup,
        params: &mut GpuParams,
        tree_lod: &RenderTreeLod,
        eye_m: [f64; 3],
        torches: &[ScenePointLight],
        frame: u32,
        light_grid_on: bool,
        bounce_gain: f32,
        spread_passes: u32,
        timer: &mut PassTimer,
    ) {
        if !light_grid_on || tree_lod.terrain.is_none() {
            params.sky_grid_lo = [0.0; 4];
            params.coarse_lo = [0.0; 4];
            return;
        }

        let (eye_iv, eye_fv, corner_roots, root_size) = tree_lod.terrain_eye_voxels(eye_m);
        let sky_decay = 0.02f32;
        let torch_decay = 0.04f32;
        let torch_gain = 1.4f32;
        let reach_m = 0.16 / torch_decay;

        for k in 0..2 {
            let g = if k == 0 { &mut self.fine_grid } else { &mut self.coarse_grid };
            let dims = [g.dims[0] as i32, g.dims[1] as i32, g.dims[2] as i32];
            let cell = g.cell_voxels;
            let corner = [
                (corner_roots[0] * root_size) / cell,
                (corner_roots[1] * root_size) / cell,
                (corner_roots[2] * root_size) / cell,
            ];
            let base = [
                (eye_iv[0].div_euclid(cell) + corner[0] - g.eye_at[0]).div_euclid(8) * 8 - corner[0],
                (eye_iv[1].div_euclid(cell) + corner[1] - g.eye_at[1]).div_euclid(8) * 8 - corner[1],
                (eye_iv[2].div_euclid(cell) + corner[2] - g.eye_at[2]).div_euclid(8) * 8 - corner[2],
            ];
            let wrap = [
                corner[0].rem_euclid(dims[0]),
                corner[1].rem_euclid(dims[1]),
                corner[2].rem_euclid(dims[2]),
            ];
            let prev = match (g.last_base, g.last_corner) {
                (Some(lb), Some(lc)) if lc == corner => [lb[0], lb[1], lb[2], 1],
                _ => [0, 0, 0, 0],
            };
            g.last_base = Some(base);
            g.last_corner = Some(corner);

            // Clear previous torch emit voxels and write current torches.
            let zero_px = [0u8; 1];
            for &[x, y, z] in &g.emit_lit {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &g.emit_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &zero_px,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: Some(1) },
                    wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                );
            }
            g.emit_lit.clear();
            for t in torches {
                let q = [
                    ((eye_iv[0] as f64 + eye_fv[0] + (t.position[0] - eye_m[0]) * 100.0) / cell as f64).floor() as i32,
                    ((eye_iv[1] as f64 + eye_fv[1] + (t.position[1] - eye_m[1]) * 100.0) / cell as f64).floor() as i32,
                    ((eye_iv[2] as f64 + eye_fv[2] + (t.position[2] - eye_m[2]) * 100.0) / cell as f64).floor() as i32,
                ];
                if q[0] < base[0] || q[0] >= base[0] + dims[0]
                    || q[1] < base[1] || q[1] >= base[1] + dims[1]
                    || q[2] < base[2] || q[2] >= base[2] + dims[2]
                {
                    continue;
                }
                let tx = (q[0] + wrap[0]).rem_euclid(dims[0]) as u32;
                let ty = (q[1] + wrap[1]).rem_euclid(dims[1]) as u32;
                let tz = (q[2] + wrap[2]).rem_euclid(dims[2]) as u32;
                let val = ((t.radius / reach_m).clamp(0.2, 1.0) * 255.0).round() as u8;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &g.emit_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: tx, y: ty, z: tz },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &[val],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: Some(1) },
                    wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                );
                g.emit_lit.push([tx, ty, tz]);
            }

            let bounce_on = k == 0 && bounce_gain > 0.0;
            let u = GridPassUniform {
                lo: [base[0], base[1], base[2], g.level],
                dims: [dims[0], dims[1], dims[2], if (frame & 3) == 0 || prev[3] == 0 { 1 } else { 0 }],
                wrap: [wrap[0], wrap[1], wrap[2], cell],
                prev,
                decay: [
                    sky_decay * g.decay_scale,
                    torch_decay * g.decay_scale,
                    g.walk_step,
                    g.walk_level,
                ],
                bounce: [if bounce_on { 1.0 } else { 0.0 }, 1.0, 0.0, 0.0],
            };
            queue.write_buffer(&g.uniform_buf, 0, bytemuck::bytes_of(&u));

            if k == 0 {
                params.sky_grid_lo = [base[0] as f32, base[1] as f32, base[2] as f32, 4.0 * torch_gain];
                params.sky_grid_info = [dims[0] as f32, dims[1] as f32, dims[2] as f32, 0.6]; // gridAo = 0.6
                params.sky_grid_wrap = [wrap[0] as f32, wrap[1] as f32, wrap[2] as f32, torch_decay];
            } else {
                params.coarse_lo = [base[0] as f32, base[1] as f32, base[2] as f32, 2.0]; // cubic B-spline
                params.coarse_info = [dims[0] as f32, dims[1] as f32, dims[2] as f32, cell as f32];
                params.coarse_wrap = [wrap[0] as f32, wrap[1] as f32, wrap[2] as f32, 0.1]; // far floor
            }

            if bounce_on {
                encoder.clear_buffer(&g.seeds_buf, 0, None);
            }

            let va = g.tex_a.create_view(&Default::default());
            let vb = g.tex_b.create_view(&Default::default());
            let ve = g.emit_tex.create_view(&Default::default());
            let mk_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-sky-grid-bg"),
                    layout: &self.grid_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(dst) },
                        wgpu::BindGroupEntry { binding: 2, resource: g.uniform_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ve) },
                        wgpu::BindGroupEntry { binding: 4, resource: g.above_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: g.seeds_buf.as_entire_binding() },
                    ],
                })
            };
            let bg_ab = mk_bg(&va, &vb);
            let bg_ba = mk_bg(&vb, &va);

            let label = if k == 0 { "light-grid-fine" } else { "light-grid-coarse" };
            let ts = timer.compute_writes(label);
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: ts,
                });
                cp.set_bind_group(0, ray_group, &[]);
                cp.set_pipeline(&self.column_pipe);
                cp.set_bind_group(1, if g.at == 0 { &bg_ab } else { &bg_ba }, &[]);
                g.at ^= 1;
                cp.dispatch_workgroups(g.dims[0].div_ceil(8), g.dims[2].div_ceil(8), 1);

                cp.set_pipeline(&self.spread_pipe);
                let passes = if k == 0 { spread_passes.max(1) } else { 1 };
                for _ in 0..passes {
                    cp.set_bind_group(1, if g.at == 0 { &bg_ab } else { &bg_ba }, &[]);
                    g.at ^= 1;
                    cp.dispatch_workgroups(g.dims[0] / 8, g.dims[1] / 8, g.dims[2] / 8);
                }
            }

            let written_tex = if g.at == 1 { &g.tex_b } else { &g.tex_a };
            encoder.copy_texture_to_texture(
                written_tex.as_image_copy(),
                g.view_tex.as_image_copy(),
                wgpu::Extent3d { width: g.dims[0], height: g.dims[1], depth_or_array_layers: g.dims[2] },
            );

            // Sunlight bounce pass for fine grid.
            if bounce_on {
                let half = [g.dims[0] >> 1, g.dims[1] >> 1, g.dims[2] >> 1];
                let blo = [base[0] >> 1, base[1] >> 1, base[2] >> 1];
                let bprev = match g.bounce_lo {
                    Some(p) => [p[0], p[1], p[2], 1],
                    None => [0, 0, 0, 0],
                };
                g.bounce_lo = Some(blo);
                let keep = 0.85f32;
                let bu = BouncePassUniform {
                    lo: [blo[0], blo[1], blo[2], 0],
                    dims: [half[0] as i32, half[1] as i32, half[2] as i32, 0],
                    prev: bprev,
                    fine: [base[0], base[1], base[2], 0],
                    fine_dims: [dims[0], dims[1], dims[2], 0],
                    fine_wrap: [wrap[0], wrap[1], wrap[2], 0],
                    keep: [keep * keep, 8.0, 1.0, 0.0],
                };
                queue.write_buffer(&g.bounce_uniform, 0, bytemuck::bytes_of(&bu));

                let bbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-bounce-bg"),
                    layout: &self.bounce_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&g.view_tex.create_view(&Default::default())) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sky_sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: g.seeds_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g.bounce_a.create_view(&Default::default())) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&g.bounce_b.create_view(&Default::default())) },
                        wgpu::BindGroupEntry { binding: 5, resource: g.bounce_uniform.as_entire_binding() },
                    ],
                });
                let bts = timer.compute_writes("bounce");
                {
                    let mut bp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bounce"),
                        timestamp_writes: bts,
                    });
                    bp.set_pipeline(&self.bounce_pipe);
                    bp.set_bind_group(0, &bbg, &[]);
                    bp.dispatch_workgroups(half[0] / 8, half[1] / 8, half[2] / 8);
                }
                encoder.copy_texture_to_texture(
                    g.bounce_b.as_image_copy(),
                    g.bounce_view.as_image_copy(),
                    wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: half[2] },
                );
                std::mem::swap(&mut g.bounce_a, &mut g.bounce_b);
            }
        }
    }

    /// Dispatch queued GPU normals, smooth surface plane fitting, and contact AO passes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_brick_jobs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ray_group: &wgpu::BindGroup,
        tree_lod: &mut RenderTreeLod,
        atlas: &BrickAtlas,
        smooth_surface: bool,
        timer: &mut PassTimer,
    ) {
        // 1. GPU normals for edited bricks.
        if !tree_lod.normal_jobs.is_empty() {
            let jobs: Vec<BrickGpuJob> = tree_lod
                .normal_jobs
                .drain(..tree_lod.normal_jobs.len().min(NORMAL_JOBS_MAX))
                .filter(|j| tree_lod.tree_rows.get(&j.node_id) == Some(&j.row))
                .collect();
            if !jobs.is_empty() {
                let mut buf = vec![0i32; 4 + jobs.len() * 8];
                buf[0] = jobs.len() as i32;
                for (i, j) in jobs.iter().enumerate() {
                    let o = 4 + i * 8;
                    buf[o] = j.row as i32;
                    buf[o + 1] = j.level;
                    buf[o + 4] = j.origin[0];
                    buf[o + 5] = j.origin[1];
                    buf[o + 6] = j.origin[2];
                }
                queue.write_buffer(&self.normals_jobs_buf, 0, bytemuck::cast_slice(&buf));
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-normals-bg"),
                    layout: &self.normals_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.normals_jobs_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.normals_out_buf.as_entire_binding() },
                    ],
                });
                let ts = timer.compute_writes("normals");
                {
                    let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("normals"),
                        timestamp_writes: ts,
                    });
                    cp.set_pipeline(&self.normals_pipe);
                    cp.set_bind_group(0, ray_group, &[]);
                    cp.set_bind_group(1, &bg, &[]);
                    cp.dispatch_workgroups((jobs.len() * 4) as u32, 1, 1);
                }
                for (i, j) in jobs.iter().enumerate() {
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.normals_out_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: (i * 1024) as u64,
                                bytes_per_row: Some(1024),
                                rows_per_image: Some(1),
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &atlas.tree_normals_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: j.row & ROW_MASK,
                                z: j.row >> ROW_BITS,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d { width: 512, height: 1, depth_or_array_layers: 1 },
                    );
                    tree_lod.surface_rows.insert(j.row);
                }
            }
        }

        // 2. Smooth surface plane fit (when enabled).
        if smooth_surface && !tree_lod.surface_rows.is_empty() {
            let rows: Vec<u32> = tree_lod
                .surface_rows
                .iter()
                .copied()
                .take(SURFACE_JOBS_MAX)
                .collect();
            for &r in &rows {
                tree_lod.surface_rows.remove(&r);
            }
            let mut buf = vec![0i32; 4 + SURFACE_JOBS_MAX];
            buf[0] = rows.len() as i32;
            for (i, &r) in rows.iter().enumerate() {
                buf[4 + i] = r as i32;
            }
            queue.write_buffer(&self.surface_jobs_buf, 0, bytemuck::cast_slice(&buf));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-surface-bg"),
                layout: &self.surface_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.surface_jobs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.surface_out_buf.as_entire_binding() },
                ],
            });
            let ts = timer.compute_writes("surface-fit");
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("surface-fit"),
                    timestamp_writes: ts,
                });
                cp.set_pipeline(&self.surface_pipe);
                cp.set_bind_group(0, ray_group, &[]);
                cp.set_bind_group(1, &bg, &[]);
                cp.dispatch_workgroups((rows.len() * 2) as u32, 1, 1);
            }
            for (i, &row) in rows.iter().enumerate() {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.surface_out_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: (i * 512) as u64,
                            bytes_per_row: Some(512),
                            rows_per_image: Some(1),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &atlas.tree_surface_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: row & ROW_MASK,
                            z: row >> ROW_BITS,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: 512, height: 1, depth_or_array_layers: 1 },
                );
            }
        }

        // 3. Contact occlusion (`treeAo`) for terrain nodes of levels 0 & 1.
        if !tree_lod.ao_jobs.is_empty() {
            let jobs: Vec<BrickGpuJob> = tree_lod
                .ao_jobs
                .drain(..tree_lod.ao_jobs.len().min(AO_JOBS_MAX))
                .filter(|j| tree_lod.tree_rows.get(&j.node_id) == Some(&j.row))
                .collect();
            if !jobs.is_empty() {
                let mut buf = vec![0i32; 4 + jobs.len() * 8];
                buf[0] = jobs.len() as i32;
                for (i, j) in jobs.iter().enumerate() {
                    let o = 4 + i * 8;
                    buf[o] = j.row as i32;
                    buf[o + 1] = j.level;
                    buf[o + 4] = j.origin[0];
                    buf[o + 5] = j.origin[1];
                    buf[o + 6] = j.origin[2];
                }
                queue.write_buffer(&self.ao_jobs_buf, 0, bytemuck::cast_slice(&buf));
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-ao-bg"),
                    layout: &self.normals_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.ao_jobs_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.ao_out_buf.as_entire_binding() },
                    ],
                });
                let ts = timer.compute_writes("contact-ao");
                {
                    let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("contact-ao"),
                        timestamp_writes: ts,
                    });
                    cp.set_pipeline(&self.ao_pipe);
                    cp.set_bind_group(0, ray_group, &[]);
                    cp.set_bind_group(1, &bg, &[]);
                    cp.dispatch_workgroups(jobs.len() as u32, 1, 1);
                }
                for (i, j) in jobs.iter().enumerate() {
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.ao_out_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: (i * 256) as u64,
                                bytes_per_row: Some(256),
                                rows_per_image: Some(1),
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &atlas.tree_ao_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: j.row & ROW_MASK,
                                z: j.row >> ROW_BITS,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d { width: 256, height: 1, depth_or_array_layers: 1 },
                    );
                }
            }
        }
    }

    /// Encode the `8×8` beam empty-space acceleration pass.
    pub fn encode_beam(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        beam_group: &wgpu::BindGroup,
        timer: &mut PassTimer,
    ) {
        let view = self.beam_tex.create_view(&Default::default());
        let ts = timer.render_writes("beams");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("beams"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.beam_pipe);
        rp.set_bind_group(0, beam_group, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Encode half-resolution volumetric sunlight march + bilateral depth-aware apply pass.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        param_buf: &wgpu::Buffer,
        depth_view: &wgpu::TextureView,
        scene_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        volumetric_range: f32,
        steps: u32,
        timer: &mut PassTimer,
    ) {
        let vw = w.div_ceil(2).max(1);
        let vh = h.div_ceil(2).max(1);
        if vw != self.vol_w || vh != self.vol_h {
            self.vol_tex = create_vol_tex(device, vw, vh);
            self.vol_w = vw;
            self.vol_h = vh;
        }
        let vu = VolumeUniform {
            size: [vw as f32, vh as f32, 0.0, steps.max(1) as f32],
            medium: [volumetric_range, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.vol_uniform, 0, bytemuck::bytes_of(&vu));

        let vol_view = self.vol_tex.create_view(&Default::default());
        let bg_march = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-vol-march-bg"),
            layout: &self.vol_march_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.sun_maps[0].create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.fine_grid.view_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.coarse_grid.view_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sky_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&vol_view) },
                wgpu::BindGroupEntry { binding: 7, resource: self.vol_uniform.as_entire_binding() },
            ],
        });
        let ts1 = timer.compute_writes("volume");
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume"),
                timestamp_writes: ts1,
            });
            cp.set_pipeline(&self.vol_march_pipe);
            cp.set_bind_group(0, &bg_march, &[]);
            cp.dispatch_workgroups(vw.div_ceil(8), vh.div_ceil(8), 1);
        }

        let bg_apply = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-vol-apply-bg"),
            layout: &self.vol_apply_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&vol_view) },
            ],
        });
        let ts2 = timer.render_writes("volume-apply");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("volume-apply"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: ts2,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.vol_apply_pipe);
        rp.set_bind_group(0, &bg_apply, &[]);
        rp.draw(0..3, 0..1);
    }
}

fn create_beam_tex(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tp-beam"),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn create_vol_tex(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tp-volume"),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_ro(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_rw(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_tex_2d(
    binding: u32,
    visibility: wgpu::ShaderStages,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn build_sun_map_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    sun_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, "sun_map_far")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-sun-map-pl"),
        bind_group_layouts: &[Some(ray_layout), Some(sun_layout)],
        immediate_size: 0,
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-sun-map-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("trace8"),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn build_sky_grid_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    grid_layout: &wgpu::BindGroupLayout,
) -> Result<(wgpu::ComputePipeline, wgpu::ComputePipeline), RenderError> {
    let module = shaders.load(device, "sky_grid")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-sky-grid-pl"),
        bind_group_layouts: &[Some(ray_layout), Some(grid_layout)],
        immediate_size: 0,
    });
    let col = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-sky-grid-col"),
        layout: Some(&pl),
        module,
        entry_point: Some("column"),
        compilation_options: Default::default(),
        cache: None,
    });
    let spr = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-sky-grid-spr"),
        layout: Some(&pl),
        module,
        entry_point: Some("spread"),
        compilation_options: Default::default(),
        cache: None,
    });
    Ok((col, spr))
}

fn build_bounce_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    bounce_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, "bounce")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-bounce-pl"),
        bind_group_layouts: &[Some(bounce_layout)],
        immediate_size: 0,
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-bounce-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("bounce"),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn build_normals_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    normals_layout: &wgpu::BindGroupLayout,
) -> Result<(wgpu::ComputePipeline, wgpu::ComputePipeline), RenderError> {
    let module = shaders.load(device, "normals")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-normals-pl"),
        bind_group_layouts: &[Some(ray_layout), Some(normals_layout)],
        immediate_size: 0,
    });
    let nrm = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-normals-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("normals"),
        compilation_options: Default::default(),
        cache: None,
    });
    let ao = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-ao-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("occlusion"),
        compilation_options: Default::default(),
        cache: None,
    });
    Ok((nrm, ao))
}

fn build_surface_fit_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    surface_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, "surface_fit")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-surface-fit-pl"),
        bind_group_layouts: &[Some(ray_layout), Some(surface_layout)],
        immediate_size: 0,
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-surface-fit-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("surface"),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn build_beam_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, "beam")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-beam-pl"),
        bind_group_layouts: &[Some(ray_layout)],
        immediate_size: 0,
    });
    Ok(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tp-beam-pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    }))
}

fn build_volume_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    march_layout: &wgpu::BindGroupLayout,
    apply_layout: &wgpu::BindGroupLayout,
) -> Result<(wgpu::ComputePipeline, wgpu::RenderPipeline), RenderError> {
    let module = shaders.load(device, "volume")?;
    let pl_m = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-vol-march-pl"),
        bind_group_layouts: &[Some(march_layout)],
        immediate_size: 0,
    });
    let march = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-vol-march-pipe"),
        layout: Some(&pl_m),
        module,
        entry_point: Some("volume"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pl_a = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-vol-apply-pl"),
        bind_group_layouts: &[Some(apply_layout)],
        immediate_size: 0,
    });
    let apply = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tp-vol-apply-pipe"),
        layout: Some(&pl_a),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("apply"),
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
    Ok((march, apply))
}
