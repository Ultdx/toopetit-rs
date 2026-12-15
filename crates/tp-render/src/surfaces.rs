//! Phase 42 visual layers on `wgpu 29`:
//! - **42.2 & 42.3 `SurfaceTiles`**: GPU-baked seamless `512×512` albedo+AO (`tilesA`) and
//!   normal+roughness+height (`tilesB`) texture arrays with full mip chains (`tile_bake.wgsl`,
//!   `tile_mip.wgsl`), toroidal `SplatMap` (`Rgba16Uint`), and triplanar/hex compute pass (`tiles.wgsl`).
//! - **42.4 `TuftsPass`**: Indirect-drawn multi-species procedural grass tufts (`tufts_cull.wgsl`,
//!   `tufts_draw.wgsl`) with coverage-preserving mipmapped `256×256` atlas (`tp_scene::draw_tuft`).
//! - **42.6 `FoliagePass`**: Indirect-drawn tree crown fronds (`foliage_cull.wgsl`, `foliage_draw.wgsl`)
//!   anchored to scatter tree branches (`tp_scene::draw_frond`, `tp_scene::pack_anchors`).

use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;
use tp_scene::{
    FOLIAGE_DEFAULTS, FOLIAGE_ROWS, FROND_TILE, FoliageLook, SplatLook, SplatMap, TUFT_CELL,
    TUFT_DEFAULTS, TUFT_ROWS, TUFT_TILE, TuftLook, TuftMap, draw_frond, draw_tuft, foliage_seed,
    foliage_tables, pack_anchors, tuft_mips, tuft_tables,
};
use tp_voxel::Palette;

use crate::programs::Programs;
use crate::error::RenderError;
use crate::params::{GpuParams, LAYER_HEAD, LAYER_STRIDE, LAYER_WORDS, PALETTE_LOOKS, layer_words, look_rows, pack_surface_tables};
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;
use crate::objects::SceneObjectsGpu;
use crate::tree_lod::TerrainRuntime;

pub const SURFACE_TILE_SIZE: u32 = 512;
const SL_ROWS: usize = PALETTE_LOOKS + 4; // 260 vec4f
const TUFT_REC_BYTES: u64 = 80;
const FOLIAGE_REC_BYTES: u64 = 80;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileBakeUniform {
    look: i32,
    side: u32,
    size: f32,
    layer: i32,
}

/// Phase 42.2 & 42.3 seamless surface tile baking + triplanar/hex/splat compute pass.
pub struct SurfaceTilesGpu {
    pub tiles_out_buf: wgpu::Buffer,
    pub tiles_none_buf: wgpu::Buffer,
    tiles_uniform: wgpu::Buffer,
    tiles_sampler: wgpu::Sampler,
    tiles_a: wgpu::Texture,
    tiles_b: wgpu::Texture,
    splat_none: wgpu::Texture,
    splat_tex: Option<wgpu::Texture>,
    pub splat_map: Option<SplatMap>,
    pub splat_look: Option<SplatLook>,
    pub tiled_looks: Vec<usize>,
    out_w: u32,
    out_h: u32,

    g0_layout: wgpu::BindGroupLayout,
    g1_layout: wgpu::BindGroupLayout,
    bake_g0_layout: wgpu::BindGroupLayout,
    bake_g1_layout: wgpu::BindGroupLayout,
    mip_layout: wgpu::BindGroupLayout,

    tiles_pipe: wgpu::ComputePipeline,
    bake_pipe: wgpu::ComputePipeline,
    mip_pipe: wgpu::ComputePipeline,

    pub version: u64,
}

/// The looks of the models' own palettes that have tiles, numbered as the shaders number them.
fn own_tiled(palette: &Palette) -> impl Iterator<Item = usize> + '_ {
    crate::own::own_looks(palette).enumerate().filter(|(_, l)| l.surface.is_some()).map(|(k, _)| PALETTE_LOOKS + k)
}

impl SurfaceTilesGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let c = wgpu::ShaderStages::COMPUTE;
        let g0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tiles-g0"),
            entries: &[
                bgl_uniform(0, c),
                bgl_tex_2d(2, c, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_storage_ro(12, c),
            ],
        });
        let g1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tiles-g1"),
            entries: &[
                bgl_tex_2d(0, c, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_tex_2d(1, c, wgpu::TextureSampleType::Sint),
                bgl_tex_2d_array(2, c, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: c,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_storage_rw(4, c),
                bgl_uniform(5, c),
                bgl_tex_2d_array(6, c, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_tex_2d(7, c, wgpu::TextureSampleType::Uint),
            ],
        });
        let bake_g0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tile-bake-g0"),
            entries: &[bgl_uniform(0, c)],
        });
        let bake_g1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tile-bake-g1"),
            entries: &[
                bgl_storage_tex_2d_array(0, c, wgpu::TextureFormat::Rgba8Unorm),
                bgl_storage_tex_2d_array(1, c, wgpu::TextureFormat::Rgba8Unorm),
                bgl_uniform(2, c),
                bgl_uniform(4, c),
            ],
        });
        let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tile-mip-g0"),
            entries: &[
                bgl_tex_2d_array(0, c, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_storage_tex_2d_array(1, c, wgpu::TextureFormat::Rgba8Unorm),
                bgl_uniform(2, c),
            ],
        });

        let tiles_pipe = build_compute(device, shaders, "tiles", "main", &[Some(&g0_layout), Some(&g1_layout)])?;
        let bake_pipe = build_compute(device, shaders, "tile_bake", "bake", &[Some(&bake_g0_layout), Some(&bake_g1_layout)])?;
        let mip_pipe = build_compute(device, shaders, "tile_mip", "mip", &[Some(&mip_layout)])?;

        let tiles_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-tiles-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let tiles_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tiles-sl"),
            size: (SL_ROWS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tiles_none_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tiles-none"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tiles_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tiles-out"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let splat_none = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-splat-none"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let tiles_a = create_tile_array(device, "tp-tiles-a", 1, 1, 2, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let tiles_b = create_tile_array(device, "tp-tiles-b", 1, 1, 2, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING);

        Ok(Self {
            tiles_out_buf,
            tiles_none_buf,
            tiles_uniform,
            tiles_sampler,
            tiles_a,
            tiles_b,
            splat_none,
            splat_tex: None,
            splat_map: None,
            splat_look: None,
            tiled_looks: Vec::new(),
            out_w: 0,
            out_h: 0,
            g0_layout,
            g1_layout,
            bake_g0_layout,
            bake_g1_layout,
            mip_layout,
            tiles_pipe,
            bake_pipe,
            mip_pipe,
            version: 1,
        })
    }

    pub fn reload_shader(&mut self, device: &wgpu::Device, shaders: &mut ShaderLibrary, name: &str) -> Result<(), RenderError> {
        match name {
            "tiles" => self.tiles_pipe = build_compute(device, shaders, "tiles", "main", &[Some(&self.g0_layout), Some(&self.g1_layout)])?,
            "tile_bake" => self.bake_pipe = build_compute(device, shaders, "tile_bake", "bake", &[Some(&self.bake_g0_layout), Some(&self.bake_g1_layout)])?,
            "tile_mip" => self.mip_pipe = build_compute(device, shaders, "tile_mip", "mip", &[Some(&self.mip_layout)])?,
            _ => {}
        }
        Ok(())
    }

    pub fn set_splat(&mut self, look: Option<SplatLook>) {
        self.splat_map = look.as_ref().map(SplatMap::new);
        self.splat_look = look;
        self.splat_tex = None;
    }

    /// Bake seamless 512×512 PBR surface tiles + full mip pyramid for every look with `surface`.
    /// The table of looks written for a palette that grew, its tiles kept (`false` when a new look has tiles of its own: the whole bake).
    pub fn refresh_table(&self, queue: &wgpu::Queue, palette: &Palette) -> bool {
        let (table, mut tiled) = pack_surface_tables(palette);
        tiled.extend(own_tiled(palette));
        if tiled != self.tiled_looks {
            return false;
        }
        queue.write_buffer(&self.tiles_uniform, 0, bytemuck::cast_slice(&table));
        true
    }

    pub fn bake_for_palette(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &Palette,
        params_buf: &wgpu::Buffer,
        layers_buf: &wgpu::Buffer,
    ) {
        let (sl_table, mut tiled) = pack_surface_tables(palette);
        tiled.extend(own_tiled(palette));
        self.tiled_looks = tiled;
        queue.write_buffer(&self.tiles_uniform, 0, bytemuck::cast_slice(&sl_table));
        if self.tiled_looks.is_empty() {
            return;
        }

        let r = SURFACE_TILE_SIZE;
        let levels = r.trailing_zeros() + 1;
        let n_layers = (2 * self.tiled_looks.len()).max(2) as u32;

        let baked_a = create_tile_array(
            device,
            "tp-tiles-a-bake",
            r,
            levels,
            n_layers,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        self.tiles_a = create_tile_array(
            device,
            "tp-tiles-a",
            r,
            levels,
            n_layers,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        self.tiles_b = create_tile_array(
            device,
            "tp-tiles-b",
            r,
            levels,
            n_layers,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        );

        let group0 = |params: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-tile-bake-bg0"),
                layout: &self.bake_g0_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }],
            })
        };
        let g0 = group0(params_buf);
        let own: Vec<&tp_voxel::Look> = crate::own::own_looks(palette).collect();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tp-tiles-bake"),
        });

        let view_mip = |t: &wgpu::Texture, l: u32| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: l,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let ba0 = view_mip(&baked_a, 0);
        let bb0 = view_mip(&self.tiles_b, 0);

        for (k, &look_idx) in self.tiled_looks.iter().enumerate() {
            // (a look past the table's 256, a model's own: baked as the first of tables of its own)
            let own = look_idx.checked_sub(PALETTE_LOOKS).and_then(|k| own.get(k).copied());
            let its = own.map(|l| {
                let mut params: GpuParams = bytemuck::Zeroable::zeroed();
                params.looks[..4].copy_from_slice(&look_rows(l));
                let mut layers = vec![0u32; LAYER_WORDS];
                let list = l.layers.as_deref().unwrap_or_default();
                let list = &list[..list.len().min(tp_voxel::LAYER_MOST)];
                layers[0] = (list.len() as u32) << 16;
                for (row, y) in layers[LAYER_HEAD * 4..].chunks_exact_mut(LAYER_STRIDE).zip(list) {
                    row.copy_from_slice(&layer_words(l, y).0);
                }
                (
                    group0(&create_init_uniform(device, "tp-tile-own-params", bytemuck::bytes_of(&params))),
                    create_init_uniform(device, "tp-tile-own-layers", bytemuck::cast_slice(&layers)),
                )
            });
            let (g0, layers_buf) = its.as_ref().map_or((&g0, layers_buf), |(g, l)| (g, l));
            let look = own.or_else(|| palette.look(look_idx as u8));
            let size_m = look.and_then(|l| l.surface.as_ref()).map_or(2.0, |s| s.size as f32);
            for side in 0..2u32 {
                let job = TileBakeUniform {
                    look: if own.is_some() { 0 } else { look_idx as i32 },
                    side,
                    size: size_m,
                    layer: (2 * k as u32 + side) as i32,
                };
                let job_buf = create_init_uniform(device, "tp-tile-job", bytemuck::bytes_of(&job));
                let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-tile-bake-bg1"),
                    layout: &self.bake_g1_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ba0) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bb0) },
                        wgpu::BindGroupEntry { binding: 2, resource: job_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: layers_buf.as_entire_binding() },
                    ],
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tiles-bake"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.bake_pipe);
                cp.set_bind_group(0, g0, &[]);
                cp.set_bind_group(1, &g1, &[]);
                cp.dispatch_workgroups(r / 8, r / 8, 1);
            }
        }

        // Generate mip chains for both tilesA (sRGB) and tilesB (linear).
        for (tex, is_srgb) in [(&baked_a, 1u32), (&self.tiles_b, 0u32)] {
            let mip_u = [is_srgb, 0u32, 0, 0];
            let mip_buf = create_init_uniform(device, "tp-mip-u", bytemuck::cast_slice(&mip_u));
            for l in 1..levels {
                let sz = (r >> l).max(1);
                let src = view_mip(tex, l - 1);
                let dst = view_mip(tex, l);
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-tile-mip-bg"),
                    layout: &self.mip_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dst) },
                        wgpu::BindGroupEntry { binding: 2, resource: mip_buf.as_entire_binding() },
                    ],
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tiles-mip"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.mip_pipe);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(sz.div_ceil(8), sz.div_ceil(8), n_layers);
            }
        }

        // Copy baked sRGB bytes into the sRGB-sampled tiles_a texture.
        for l in 0..levels {
            let sz = (r >> l).max(1);
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &baked_a,
                    mip_level: l,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.tiles_a,
                    mip_level: l,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: n_layers },
            );
        }

        queue.submit(Some(enc.finish()));
    }

    pub fn is_active(&self) -> bool {
        !self.tiled_looks.is_empty()
    }

    /// The tiles of the world's looks: the models' own come after.
    pub fn world_tiles(&self) -> usize {
        self.tiled_looks.partition_point(|&l| l < PALETTE_LOOKS)
    }

    pub fn ensure_out_buffer(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if w != self.out_w || h != self.out_h {
            self.tiles_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tp-tiles-out"),
                size: ((w as u64) * (h as u64) * 8).max(16),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.out_w = w;
            self.out_h = h;
            self.version += 1;
        }
    }

    /// Incrementally populate splat map texels around `eye_m` and upload when dirty.
    pub fn update_splat(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        eye_m: [f64; 3],
        terrain: Option<&TerrainRuntime>,
        sea_level: Option<f64>,
        budget_texels: usize,
    ) {
        let (Some(sm), Some(look), Some(rt)) = (&mut self.splat_map, &self.splat_look, terrain) else {
            return;
        };
        let cell = sm.cell;
        // (its window, the places its curves are read from past it)
        if !rt.ground_ready(eye_m[0], eye_m[2], (0.5 * sm.n as f64 + 3.0) * cell) {
            return;
        }
        let shore = look.shore.clone();
        let deadline = Instant::now()
            + Duration::from_micros(if budget_texels > 4096 { 25_000 } else { 1_200 });

        sm.step(
            eye_m[0],
            eye_m[2],
            |x, z, out, max| {
                let h0 = rt.surface_at(x, z);
                // Sample 4 cardinal neighbors at 2*cell to compute surface curvature.
                let step = cell * 2.0;
                let h_px = rt.surface_at(x + step, z);
                let h_mx = rt.surface_at(x - step, z);
                let h_pz = rt.surface_at(x, z + step);
                let h_mz = rt.surface_at(x, z - step);
                let lap = match (h0, h_px, h_mx, h_pz, h_mz) {
                    (Some(c), Some(a), Some(b), Some(d), Some(e)) => {
                        ((c - 0.25 * (a + b + d + e)) / (step * 0.25)).clamp(-1.0, 1.0)
                    }
                    _ => 0.0,
                };
                out[30] = lap;
                out[31] = match (sea_level, &shore, h0) {
                    (Some(sl), Some(sh), Some(y_m)) if sh.band > 0.0 => {
                        (1.0 - ((y_m - sl).max(0.0) / sh.band)).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                };
                out[29] = 0.0;

                let weights = rt.surface_weights(x, z, max.min(3));
                if !weights.is_empty() {
                    let count = weights.len().min(3);
                    for (i, &(e, w)) in weights[..count].iter().enumerate() {
                        out[2 * i] = e as f64;
                        out[2 * i + 1] = w;
                    }
                    count
                } else {
                    let e0 = rt.surface_entry(x, z);
                    out[0] = e0 as f64;
                    out[1] = 1.0;
                    1
                }
            },
            || Instant::now() >= deadline,
            budget_texels,
        );

        let n = sm.n as u32;
        if self.splat_tex.as_ref().is_none_or(|t| t.width() != n) {
            self.splat_tex = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tp-splat"),
                size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }));
            sm.dirty = true;
        }
        if sm.dirty {
            sm.dirty = false;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: self.splat_tex.as_ref().unwrap(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&sm.data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * 8),
                    rows_per_image: Some(n),
                },
                wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
            );
        }
    }

    pub fn splat_texture(&self) -> &wgpu::Texture {
        self.splat_tex.as_ref().unwrap_or(&self.splat_none)
    }

    /// Encode the per-pixel `tiles.wgsl` surface sampling compute pass.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tiles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        objects_tex: &wgpu::Texture,
        object_slots_buf: &wgpu::Buffer,
        view_a: &wgpu::Texture,
        view_b: &wgpu::Texture,
        w: u32,
        h: u32,
        triplanar: bool,
        hex: bool,
        sharp: f32,
        hex_cells: f32,
        splat_on: bool,
        timer: &mut PassTimer,
    ) {
        if self.tiled_looks.is_empty() {
            return;
        }
        let mut flags = [0.0f32; 16];
        flags[0] = if triplanar { 1.0 } else { 0.0 };
        flags[1] = if hex { 1.0 } else { 0.0 };
        flags[2] = sharp;
        flags[3] = hex_cells;
        if let (true, Some(sm), Some(sk)) = (splat_on && self.splat_tex.is_some(), &self.splat_map, &self.splat_look) {
            flags[4] = 1.0;
            flags[5] = sm.cell as f32;
            flags[6] = sm.n as f32;
            flags[7] = sk.depth as f32;
            flags[8] = sm.centre_x as f32;
            flags[9] = sm.centre_z as f32;
            flags[10] = (sk.soft as f32).max(1e-3);
            flags[11] = sk.curvature.unwrap_or(0.0) as f32;
            flags[12] = sk.shore.as_ref().map_or(0.0, |s| s.darken as f32);
        }
        queue.write_buffer(&self.tiles_uniform, (PALETTE_LOOKS * 16) as u64, bytemuck::cast_slice(&flags));

        let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-tiles-bg0"),
            layout: &self.g0_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&objects_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 12, resource: object_slots_buf.as_entire_binding() },
            ],
        });
        let ta_view = self.tiles_a.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let tb_view = self.tiles_b.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let splat_view = self.splat_texture().create_view(&Default::default());
        let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-tiles-bg1"),
            layout: &self.g1_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view_a.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view_b.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ta_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.tiles_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: self.tiles_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.tiles_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&tb_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&splat_view) },
            ],
        });

        let ts = timer.compute_writes("tiles");
        let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tiles"),
            timestamp_writes: ts,
        });
        cp.set_pipeline(&self.tiles_pipe);
        cp.set_bind_group(0, &g0, &[]);
        cp.set_bind_group(1, &g1, &[]);
        cp.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
}

/// Phase 42.4 indirect-drawn procedural grass tufts.
pub struct TuftsPassGpu {
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    cull_pipe: wgpu::ComputePipeline,
    draw_pipe: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    args_buf: wgpu::Buffer,
    recs_buf: wgpu::Buffer,
    recs_cap: u32,
    sampler: wgpu::Sampler,

    atlas_tex: Option<wgpu::Texture>,
    map_tex: Option<wgpu::Texture>,
    tuft_map: Option<TuftMap>,
    table_f32: Vec<f32>,
    side: u32,
    vertices: u32,
    active: bool,
}

impl TuftsPassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let c = wgpu::ShaderStages::COMPUTE;
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tufts-cull-bgl"),
            entries: &[
                bgl_uniform(0, c),
                bgl_uniform(1, c),
                bgl_tex_2d(2, c, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_tex_2d(3, c, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_tex_2d(4, c, wgpu::TextureSampleType::Uint),
                bgl_storage_ro(5, c),
                bgl_storage_rw(6, c),
                bgl_storage_rw(7, c),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-tufts-draw-bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                bgl_storage_ro(1, wgpu::ShaderStages::VERTEX),
                bgl_tex_2d_array(2, wgpu::ShaderStages::FRAGMENT, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let cull_pipe = build_compute(device, shaders, "tufts_cull", "cull", &[Some(&cull_layout)])?;
        let draw_pipe = build_tufts_draw(device, shaders, "tufts_draw", &draw_layout)?;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tufts-u"),
            size: (TUFT_ROWS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tufts-args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let recs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tufts-recs"),
            size: TUFT_REC_BYTES * 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-tufts-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // (the oracle's `maxAnisotropy: 4`: a blade or a leaf seen nearly edge on, without it, fell to a coarser level of its
            // atlas, crossing the alpha test from frame to frame as it swayed: it flickered)
            anisotropy_clamp: 4,
            ..Default::default()
        });

        Ok(Self {
            cull_layout,
            draw_layout,
            cull_pipe,
            draw_pipe,
            uniform_buf,
            args_buf,
            recs_buf,
            recs_cap: 64,
            sampler,
            atlas_tex: None,
            map_tex: None,
            tuft_map: None,
            table_f32: vec![0.0; TUFT_ROWS * 4],
            side: 0,
            vertices: 24,
            active: false,
        })
    }

    pub fn configure(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, look: Option<&TuftLook>, palette: &Palette) {
        let Some(look) = look else {
            self.active = false;
            self.atlas_tex = None;
            self.tuft_map = None;
            return;
        };
        let mats = palette.materials();
        let entries: Vec<(&str, &str)> = mats
            .iter()
            .map(|m| {
                let matter_id = mats
                    .get(m.matter as usize)
                    .map_or(m.id.as_str(), |mm| mm.id.as_str());
                (m.id.as_str(), matter_id)
            })
            .collect();
        let tables = tuft_tables(look, &entries);

        let radius = look.radius.unwrap_or(TUFT_DEFAULTS.radius);
        let spacing = look.spacing.unwrap_or(TUFT_DEFAULTS.spacing).max(0.05);
        // Exact `planner.ts:3577` parity: `side = 2 * ceil(radius / spacing)` (even grid).
        let side = (2 * (radius / spacing).ceil() as u32).min(512);
        let max_planes = look
            .species
            .iter()
            .map(|s| s.planes.unwrap_or(2))
            .max()
            .unwrap_or(2)
            .clamp(1, 6);
        self.side = side;
        self.vertices = 8 * max_planes;

        let mut buf = vec![0.0f32; TUFT_ROWS * 4];
        // head[1] = [side, spacing, radius, fade]
        buf[4] = side as f32;
        buf[5] = spacing as f32;
        buf[6] = radius as f32;
        buf[7] = look.fade.unwrap_or(TUFT_DEFAULTS.fade) as f32;
        // head[4] = [lean, breeze, 0, 0]
        buf[16] = look.lean.unwrap_or(TUFT_DEFAULTS.lean) as f32;
        buf[17] = look.breeze.unwrap_or(TUFT_DEFAULTS.breeze) as f32;
        // head[5] = [clump, 1/clumpScale, patch, 1/patchScale]
        buf[20] = look.clump.unwrap_or(TUFT_DEFAULTS.clump) as f32;
        buf[21] = (1.0 / look.clump_scale.unwrap_or(TUFT_DEFAULTS.clump_scale).max(1e-3)) as f32;
        buf[22] = look.patch.unwrap_or(TUFT_DEFAULTS.patch) as f32;
        buf[23] = (1.0 / look.patch_scale.unwrap_or(TUFT_DEFAULTS.patch_scale).max(1e-3)) as f32;
        // head[7] = [speciesCount, profileCount, ao, 0] (`planner.ts:3586`)
        buf[28] = look.species.len().min(8) as f32;
        buf[29] = look.profiles.len().min(8) as f32;
        buf[30] = look.ao.unwrap_or(TUFT_DEFAULTS.ao) as f32;
        // species (rows 8..24 = floats 32..96)
        buf[32..32 + tables.species.len()].copy_from_slice(&tables.species);
        // profiles (rows 24..80 = floats 96..320)
        buf[96..96 + tables.profiles.len()].copy_from_slice(&tables.profiles);
        // entries (rows 80..144 = floats 320..576 as raw u32 bits)
        for (i, &ep) in tables.entry_profile.iter().enumerate() {
            buf[320 + i] = f32::from_bits(ep);
        }
        self.table_f32 = buf;

        // Rasterize procedural species tiles + coverage-preserving mipmaps.
        let n_species = look.species.len().max(1) as u32;
        let mips = TUFT_TILE.trailing_zeros() + 1;
        let tex = create_tile_array(
            device,
            "tp-tufts-atlas",
            TUFT_TILE as u32,
            mips,
            n_species,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        for (layer, sp) in look.species.iter().enumerate() {
            let drawn = draw_tuft(sp, TUFT_TILE, (1009 + layer * 97) as i32);
            let pyramid = tuft_mips(&drawn.rgba, TUFT_TILE);
            for (mip_lvl, rgba) in pyramid.iter().enumerate() {
                let sz = (TUFT_TILE >> mip_lvl).max(1) as u32;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: mip_lvl as u32,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(sz * 4),
                        rows_per_image: Some(sz),
                    },
                    wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: 1 },
                );
            }
        }
        self.atlas_tex = Some(tex);

        // Exact `planner.ts:3562` parity: `ceil(2 * (radius + 2) / TUFT_CELL / 16) * 16`.
        let map_n = (((2.0 * (radius + 2.0) / TUFT_CELL).ceil() as usize).div_ceil(16) * 16)
            .clamp(16, 512);
        let tm = TuftMap::new(map_n, TUFT_CELL);
        let map_n_u32 = tm.n as u32;
        self.map_tex = Some(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-tuft-map"),
            size: wgpu::Extent3d { width: map_n_u32, height: map_n_u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }));
        self.tuft_map = Some(tm);

        let need = self.side * self.side;
        if need > self.recs_cap {
            self.recs_cap = need;
            self.recs_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tp-tufts-recs"),
                size: TUFT_REC_BYTES * (need as u64),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
        }
        self.active = true;
    }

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
        tiles_gpu: &SurfaceTilesGpu,
        terrain: Option<&TerrainRuntime>,
        eye_m: [f64; 3],
        sea_level: Option<f64>,
        time_s: f32,
        map_budget: usize,
        timer: &mut PassTimer,
    ) {
        if !self.active {
            return;
        }
        let (Some(tm), Some(rt), Some(atlas_tex), Some(map_tex)) =
            (&mut self.tuft_map, terrain, &self.atlas_tex, &self.map_tex)
        else {
            return;
        };

        let deadline = Instant::now()
            + Duration::from_micros(if map_budget > 4096 { 25_000 } else { 600 });
        if rt.ground_ready(eye_m[0], eye_m[2], (0.5 * tm.n as f64 + 2.0) * TUFT_CELL) {
            tm.step(
                eye_m[0],
                eye_m[2],
                |x, z| (rt.surface_at(x, z).unwrap_or(f64::NAN), rt.surface_entry(x, z) as f32),
                || Instant::now() >= deadline,
                map_budget,
                24,
            );
        }
        if tm.dirty {
            tm.dirty = false;
            let n = tm.n as u32;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: map_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&tm.data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * 8),
                    rows_per_image: Some(n),
                },
                wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
            );
        }

        // Update dynamic header slots in uniform table (`planner.ts:3582-3586`).
        self.table_f32[0] = time_s % 1000.0;
        self.table_f32[1] = 1.0; // density scale
        self.table_f32[2] = tm.n as f32;
        self.table_f32[3] = tm.cell as f32;
        if let Some(ref sm) = tiles_gpu.splat_map {
            self.table_f32[8] = 1.0;
            self.table_f32[9] = sm.cell as f32;
            self.table_f32[10] = sm.n as f32;
            self.table_f32[12] = sm.centre_x as f32;
            self.table_f32[13] = sm.centre_z as f32;
        } else {
            self.table_f32[8] = 0.0;
        }
        self.table_f32[11] = if tiles_gpu.is_active() { 1.0 } else { 0.0 };
        self.table_f32[14] = sea_level.unwrap_or(-1e9) as f32;
        // head[6] = player feet flatten zone when eye stands near the ground (`planner.ts:3584-3586`).
        if let Some(ground) = rt.surface_at(eye_m[0], eye_m[2]) {
            if eye_m[1] - ground < 2.2 {
                self.table_f32[24] = eye_m[0] as f32;
                self.table_f32[25] = ground as f32;
                self.table_f32[26] = eye_m[2] as f32;
                self.table_f32[27] = 0.45;
            } else {
                self.table_f32[24..28].fill(0.0);
            }
        } else {
            self.table_f32[24..28].fill(0.0);
        }

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::cast_slice(&self.table_f32));
        let zero_args: [u32; 4] = [self.vertices, 0, 0, 0];
        queue.write_buffer(&self.args_buf, 0, bytemuck::cast_slice(&zero_args));

        // Snapshot scene color so cull can read ground lighting without RW hazard.
        encoder.copy_texture_to_texture(
            scene_tex.as_image_copy(),
            scene_copy_tex.as_image_copy(),
            wgpu::Extent3d {
                width: scene_tex.width(),
                height: scene_tex.height(),
                depth_or_array_layers: 1,
            },
        );

        let so_buf = if tiles_gpu.is_active() {
            &tiles_gpu.tiles_out_buf
        } else {
            &tiles_gpu.tiles_none_buf
        };
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-tufts-cull-bg"),
            layout: &self.cull_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&map_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&scene_copy_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&tiles_gpu.splat_texture().create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 5, resource: so_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.recs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.args_buf.as_entire_binding() },
            ],
        });
        let ts1 = timer.compute_writes("tufts-cull");
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tufts-cull"),
                timestamp_writes: ts1,
            });
            cp.set_pipeline(&self.cull_pipe);
            cp.set_bind_group(0, &cull_bg, &[]);
            cp.dispatch_workgroups((self.side * self.side).div_ceil(64), 1, 1);
        }

        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-tufts-draw-bg"),
            layout: &self.draw_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.recs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&atlas_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let scene_view = scene_tex.create_view(&Default::default());
        let ts2 = timer.render_writes("tufts");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tufts"),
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
            timestamp_writes: ts2,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.draw_pipe);
        rp.set_bind_group(0, &draw_bg, &[]);
        rp.draw_indirect(&self.args_buf, 0);
    }
}

/// A tree out of the terrain's tree, drawn as an object: what its fronds read of it, the pose they were last drawn at and its anchors
/// hidden (a bit each, the object's tree and revision they were made from).
struct FelledTree {
    rule: usize,
    seed: i32,
    frond_seed: u32,
    pose: [f64; 7],
    mask: (usize, u64, Vec<u32>),
}

/// Phase 42.6 indirect-drawn tree crown fronds.
pub struct FoliagePassGpu {
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    cull_pipe: wgpu::ComputePipeline,
    draw_pipe: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    args_buf: wgpu::Buffer,
    insts_buf: wgpu::Buffer,
    anchors_buf: wgpu::Buffer,
    recs_buf: wgpu::Buffer,
    masks_buf: wgpu::Buffer,
    recs_cap: u32,
    insts_cap: u32,
    anchors_cap: u32,
    sampler: wgpu::Sampler,

    atlas_tex: Option<wgpu::Texture>,
    table_f32: Vec<f32>,
    rule_to_shape: Vec<i32>,
    per_anchor: Vec<u32>,
    range_m: f64,
    vertices: u32,
    /// By variant (rule, seed): its first anchor and their count, `None` without any.
    variant_anchors: FxHashMap<(usize, i32), Option<(u32, u32)>>,
    /// The variants met whose anchors are being made.
    waiting: Vec<(usize, i32)>,
    /// The trees drawn as objects, by id, and those within reach of the eye.
    felled: FxHashMap<String, FelledTree>,
    felled_near: Vec<String>,
    masks_cap: usize,
    /// The trees out of the terrain's tree at the last gathering, and the regions that were not held.
    unstamped: usize,
    regions_missing: usize,
    anchors_data: Vec<f32>,
    anchors_uploaded: usize,
    cached_eye: [f64; 2],
    cache_age: u32,
    cached_inst_data: Vec<f32>,
    cached_inst_count: u32,
    cached_max_records: u32,
    insts_dirty: bool,
    active: bool,
    /// Where a look gives none, how far the fronds are drawn (m) and from which share of that they shrink, in place of the oracle's
    /// 30 m and 0.7; and where its fronds thin out, fewer and larger (m, from and to; none: the oracle's, every frond to the end). Set
    /// before `configure` (the port's own, Session 39).
    pub range_default: Option<[f64; 2]>,
    pub thin: Option<[f64; 2]>,
    /// How wide an anchor's fronds spread (of its sphere's radius) and how many more of them (a factor of its shape's count), to fill the
    /// crown the voxels draw (none: the oracle's 1.1 and its count).
    pub fill: Option<[f64; 2]>,
    /// Where the voxel crowns take over from the view's rays (m: air to the first, in fewer and fewer blocks to the second), in place of
    /// from where the fronds shrink to halfway to their end.
    pub crown_air: Option<[f64; 2]>,
}

impl FoliagePassGpu {
    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let c = wgpu::ShaderStages::COMPUTE;
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-foliage-cull-bgl"),
            entries: &[
                bgl_uniform(0, c),
                bgl_uniform(1, c),
                bgl_storage_ro(2, c),
                bgl_storage_ro(3, c),
                bgl_storage_rw(4, c),
                bgl_storage_rw(5, c),
                bgl_tex_2d(6, c, wgpu::TextureSampleType::Float { filterable: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: c,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                bgl_storage_ro(10, c),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-foliage-draw-bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                bgl_storage_ro(1, wgpu::ShaderStages::VERTEX),
                bgl_tex_2d_array(2, wgpu::ShaderStages::FRAGMENT, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let cull_pipe = build_compute(device, shaders, "foliage_cull", "cull", &[Some(&cull_layout)])?;
        let draw_pipe = build_tufts_draw(device, shaders, "foliage_draw", &draw_layout)?;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-foliage-u"),
            size: (FOLIAGE_ROWS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-foliage-args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let insts_buf = create_buf(device, "tp-foliage-insts", 64 * 48, true);
        let anchors_buf = create_buf(device, "tp-foliage-anchors", 256 * 64, true);
        let recs_buf = create_buf(device, "tp-foliage-recs", 1024 * FOLIAGE_REC_BYTES, false);
        let masks_buf = create_buf(device, "tp-foliage-masks", 64, true);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-foliage-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // (the oracle's `maxAnisotropy: 4`: a blade or a leaf seen nearly edge on, without it, fell to a coarser level of its
            // atlas, crossing the alpha test from frame to frame as it swayed: it flickered)
            anisotropy_clamp: 4,
            ..Default::default()
        });

        Ok(Self {
            cull_layout,
            draw_layout,
            cull_pipe,
            draw_pipe,
            uniform_buf,
            args_buf,
            insts_buf,
            anchors_buf,
            recs_buf,
            masks_buf,
            recs_cap: 1024,
            insts_cap: 64,
            anchors_cap: 256,
            sampler,
            atlas_tex: None,
            table_f32: vec![0.0; FOLIAGE_ROWS * 4],
            rule_to_shape: Vec::new(),
            per_anchor: Vec::new(),
            range_m: FOLIAGE_DEFAULTS.range,
            range_default: None,
            thin: None,
            fill: None,
            crown_air: None,
            vertices: 24,
            variant_anchors: FxHashMap::default(),
            waiting: Vec::new(),
            felled: FxHashMap::default(),
            felled_near: Vec::new(),
            masks_cap: 16,
            unstamped: 0,
            regions_missing: 0,
            anchors_data: Vec::new(),
            anchors_uploaded: 0,
            cached_eye: [f64::NAN, f64::NAN],
            cache_age: 0,
            cached_inst_data: Vec::new(),
            cached_inst_count: 0,
            cached_max_records: 0,
            insts_dirty: true,
            active: false,
        })
    }

    pub fn configure(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        look: Option<&FoliageLook>,
        scatter_rule_ids: &[String],
    ) {
        self.variant_anchors.clear();
        self.waiting.clear();
        self.felled.clear();
        self.felled_near.clear();
        self.unstamped = 0;
        self.regions_missing = 0;
        self.anchors_data.clear();
        self.anchors_uploaded = 0;
        self.cached_eye = [f64::NAN, f64::NAN];
        self.cache_age = 0;
        self.cached_inst_data.clear();
        self.cached_inst_count = 0;
        self.cached_max_records = 0;
        self.insts_dirty = true;

        let Some(look) = look else {
            self.active = false;
            self.atlas_tex = None;
            return;
        };
        let rule_opts: Vec<Option<&str>> = scatter_rule_ids
            .iter()
            .map(|s| Some(s.as_str()))
            .collect();
        let mut tables = foliage_tables(look, &rule_opts);
        let [range0, fade0] = self.range_default.unwrap_or([FOLIAGE_DEFAULTS.range, FOLIAGE_DEFAULTS.fade]);
        let range = look.range.unwrap_or(range0);
        let fade = look.fade.unwrap_or(fade0);
        tables.table[2] = range as f32;
        tables.table[3] = (range * fade) as f32;
        let [t0, t1] = self.thin.unwrap_or([0.0, 0.0]);
        tables.table[9] = t0 as f32;
        tables.table[10] = t1 as f32;
        let [spread, more] = self.fill.unwrap_or([0.0, 1.0]);
        tables.table[11] = spread as f32;
        tables.table[12] = more as f32;
        tables.table[4] = look.sway.unwrap_or(FOLIAGE_DEFAULTS.sway) as f32;
        tables.table[5] = look.breeze.unwrap_or(FOLIAGE_DEFAULTS.breeze) as f32;
        tables.table[6] = look.ao.unwrap_or(FOLIAGE_DEFAULTS.ao) as f32;
        let max_planes = look
            .shapes
            .iter()
            .map(|s| s.planes.unwrap_or(2))
            .max()
            .unwrap_or(2)
            .clamp(1, 6);
        self.table_f32 = tables.table;
        self.vertices = 8 * max_planes;
        self.range_m = range;
        self.per_anchor = look.shapes.iter().map(|s| (s.count.unwrap_or(2) as f64 * more.max(1.0)).round() as u32).collect();
        self.rule_to_shape = tables.rule_shape;

        let n_shapes = look.shapes.len().max(1) as u32;
        let mips = FROND_TILE.trailing_zeros() + 1;
        let tex = create_tile_array(
            device,
            "tp-foliage-atlas",
            FROND_TILE as u32,
            mips,
            n_shapes,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        for (layer, sh) in look.shapes.iter().enumerate() {
            let drawn = draw_frond(sh, FROND_TILE, (layer + 1) as i32);
            let pyramid = tuft_mips(&drawn.rgba, FROND_TILE);
            for (mip_lvl, rgba) in pyramid.iter().enumerate() {
                let sz = (FROND_TILE >> mip_lvl).max(1) as u32;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: mip_lvl as u32,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(sz * 4),
                        rows_per_image: Some(sz),
                    },
                    wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: 1 },
                );
            }
        }
        self.atlas_tex = Some(tex);
        self.active = true;
    }

    /// The trees within reach of the eye, from the regions the terrain's job holds (`foliageGather`; `place`: how many of those it does
    /// not hold are placed here, at most). A tree whose variant has no anchors yet waits for them, without fronds.
    fn gather(&mut self, rt: &mut TerrainRuntime, eye_m: [f64; 3], place: usize) {
        self.cached_eye = [eye_m[0], eye_m[2]];
        self.cache_age = 0;
        self.unstamped = rt.job.unstamped.len();
        self.cached_inst_data.clear();
        self.cached_inst_count = 0;
        self.cached_max_records = 0;
        self.insts_dirty = true;

        let want: Vec<bool> = self.rule_to_shape.iter().map(|&s| s >= 0).collect();
        let (vx, vz) = ((eye_m[0] - rt.origin[0]) * 100.0, (eye_m[2] - rt.origin[2]) * 100.0);
        let far = self.range_m * 100.0 + rt.job.instance_reach();
        let mut near: Vec<(usize, i32, [f64; 3], f64, u32)> = Vec::new();
        self.regions_missing = rt.job.instances_held(vx, vz, far, &want, place, |inst| {
            let half = inst.sin.atan2(inst.cos) * 0.5;
            near.push((inst.rule_index, inst.seed, inst.position, half, foliage_seed(inst.col_x, inst.col_z, inst.index)));
        });
        for (rule, seed, at, half, frond_seed) in near {
            let shape = self.rule_to_shape[rule];
            let Some((first, count)) = self.place_anchors(rt, rule, seed) else { continue };
            self.cached_inst_data.extend_from_slice(&[
                at[0] as f32,
                at[1] as f32,
                at[2] as f32,
                first as f32,
                0.0,
                half.sin() as f32,
                0.0,
                half.cos() as f32,
                count as f32,
                shape as f32,
                -1.0,
                (2 * frond_seed) as f32,
            ]);
            self.cached_inst_count += 1;
            self.cached_max_records += count * self.per_anchor[shape as usize];
        }

        // (the trees drawn as objects: within 10 m more, they may fall toward the eye)
        self.felled_near.clear();
        for o in &rt.left {
            if self.rule_to_shape.get(o.rule).is_none_or(|&s| s < 0) {
                continue;
            }
            if (o.position[0] - eye_m[0]).hypot(o.position[2] - eye_m[2]) * 100.0 > far + 1000.0 {
                continue;
            }
            self.felled.entry(o.id.clone()).or_insert_with(|| {
                // (its id ends with its index: the seed its fronds had stamped)
                let index = o.id.rsplit(':').next().and_then(|i| i.parse().ok()).unwrap_or(0);
                FelledTree {
                    rule: o.rule,
                    seed: o.seed,
                    frond_seed: foliage_seed(o.column.0, o.column.1, index),
                    pose: [f64::NAN; 7],
                    mask: (0, 0, Vec::new()),
                }
            });
            self.felled_near.push(o.id.clone());
        }
    }

    /// By scatter rule: is it drawn in fronds?
    pub fn fronded(&self) -> Vec<bool> {
        self.rule_to_shape.iter().map(|&s| self.active && s >= 0).collect()
    }

    /// Where the voxel crowns take over from the fronds (m): from where these begin to shrink to halfway to their end.
    pub fn crown_range(&self) -> (f64, f64) {
        if let Some([from, to]) = self.crown_air {
            return (from, to);
        }
        let (end, fade) = (self.table_f32[2] as f64, self.table_f32[3] as f64);
        (fade, 0.5 * (fade + end))
    }

    /// Live-update the fine-crown / voxel-crown handoff distance (m): fronds only inside `dist_m`,
    /// voxel crowns only beyond `dist_m`, with no double-crown overlap.
    pub fn set_switch_distance(&mut self, dist_m: f64) {
        let d = dist_m.clamp(8.0, 125.0);
        let fade = (d - 3.0).max(0.0);
        let air_from = (d - 2.0).max(0.0);
        if (self.range_m - d).abs() > 0.05
            || self.crown_air != Some([air_from, d])
            || (self.table_f32[2] - d as f32).abs() > 0.05
        {
            self.range_m = d;
            self.table_f32[2] = d as f32;
            self.table_f32[3] = fade as f32;
            self.crown_air = Some([air_from, d]);
            self.cached_eye = [f64::NAN, f64::NAN];
        }
    }

    /// The trees drawn as objects within reach of the eye, by id.
    pub fn felled_near(&self) -> &[String] {
        &self.felled_near
    }

    /// The trees drawn as objects, every frame after the intact ones (`foliageObjects`): at their objects' poses (a felled tree falls with
    /// its fronds), moving while these change (no history for the TAA), the fronds whose wood or cluster is gone left out. Returns the
    /// masks' words.
    fn felled_fronds(&mut self, rt: &TerrainRuntime, objects: &SceneObjectsGpu, data: &mut Vec<f32>, records: &mut u32) -> Vec<u32> {
        let mut words: Vec<u32> = Vec::new();
        let near = std::mem::take(&mut self.felled_near);
        for id in near {
            let Some(mut t) = self.felled.remove(&id) else { continue };
            if let (Some(e), Some((first, count))) = (objects.entries.iter().find(|e| e.id == id), self.place_anchors(rt, t.rule, t.seed)) {
                if (t.mask.0, t.mask.1) != (e.root, e.revision) {
                    let mut mask = vec![0u32; count.div_ceil(32) as usize];
                    let solid = |a: &[f32]| {
                        let c = [a[0], a[1], a[2]].map(|v| v.floor() as i32);
                        (0..3).all(|i| c[i] >= 0 && c[i] < e.dims[i]) && e.volume.get(c[0], c[1], c[2]) != 0
                    };
                    for i in 0..count as usize {
                        let a = &self.anchors_data[(first as usize + i) * 16..][..16];
                        if !solid(&a[12..15]) || !solid(&a[0..3]) {
                            mask[i >> 5] |= 1 << (i & 31);
                        }
                    }
                    t.mask = (e.root, e.revision, mask);
                }
                let (p, q) = (e.position, e.rotation);
                let pose = [p[0], p[1], p[2], q[0], q[1], q[2], q[3]];
                let moved = !(0..7).all(|i| (pose[i] - t.pose[i]).abs() < 1e-6);
                t.pose = pose;
                let shape = self.rule_to_shape[t.rule];
                data.extend_from_slice(&[
                    p[0] as f32,
                    p[1] as f32,
                    p[2] as f32,
                    first as f32,
                    q[0] as f32,
                    q[1] as f32,
                    q[2] as f32,
                    q[3] as f32,
                    count as f32,
                    shape as f32,
                    words.len() as f32,
                    (2 * t.frond_seed + moved as u32) as f32,
                ]);
                words.extend_from_slice(&t.mask.2);
                *records += count * self.per_anchor[shape as usize];
            }
            self.felled.insert(id.clone(), t);
            self.felled_near.push(id);
        }
        words
    }

    /// Where a variant's anchors are in the buffer and how many, appended to it the first time (`foliageMake`); `None` without any, or
    /// while they are made.
    fn place_anchors(&mut self, rt: &TerrainRuntime, rule: usize, seed: i32) -> Option<(u32, u32)> {
        let key = (rule, seed);
        if let Some(&at) = self.variant_anchors.get(&key) {
            return at;
        }
        let Some(raw) = rt.job.anchors_held(rule, seed) else {
            if !self.waiting.contains(&key) {
                self.waiting.push(key);
            }
            return None;
        };
        let at = raw.filter(|r| !r.is_empty()).map(|r| {
            let packed = pack_anchors(r);
            let first = (self.anchors_data.len() / 16) as u32;
            self.anchors_data.extend_from_slice(&packed);
            (first, (packed.len() / 16) as u32)
        });
        self.variant_anchors.insert(key, at);
        at
    }

    /// The fronds around `eye_m` ready for the first image, waited for (the scene's load).
    pub fn warm_up(&mut self, rt: &mut TerrainRuntime, eye_m: [f64; 3]) {
        if !self.active {
            return;
        }
        self.gather(rt, eye_m, usize::MAX);
        for (rule, seed) in std::mem::take(&mut self.waiting) {
            rt.job.variant_anchors(rule, seed);
        }
        self.cached_eye = [f64::NAN, f64::NAN];
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        sun_map_tex: &wgpu::Texture,
        fine_grid_tex: &wgpu::Texture,
        coarse_grid_tex: &wgpu::Texture,
        sky_sampler: &wgpu::Sampler,
        terrain: Option<&mut TerrainRuntime>,
        objects: &SceneObjectsGpu,
        eye_m: [f64; 3],
        time_s: f32,
        timer: &mut PassTimer,
    ) {
        if !self.active {
            return;
        }
        let (Some(rt), Some(atlas_tex)) = (terrain, self.atlas_tex.clone()) else {
            return;
        };

        // The anchors waited for (made on a thread of their own), then the trees gathered again: the eye moved by a metre, a tree was
        // taken out of the terrain's tree, anchors or a region arrived, or every 30 frames (`planner.ts:foliageFrame`).
        if !self.waiting.is_empty() && rt.job.warm_anchors_detached(&self.waiting) {
            self.waiting.clear();
            self.cached_eye = [f64::NAN, f64::NAN];
        }
        let moved_xz = (eye_m[0] - self.cached_eye[0]).hypot(eye_m[2] - self.cached_eye[1]);
        self.cache_age = self.cache_age.saturating_add(1);
        // `gather` pulls trees out to `range_m + instance_reach` (~10+ m slack), so re-gathering every 3 m
        // avoids redundant full tree scans & GPU instance uploads while flying or driving fast.
        if !(moved_xz < 3.0) || self.cache_age > 30 || self.unstamped != rt.job.unstamped.len() || self.regions_missing > 0 {
            self.gather(rt, eye_m, 1);
        }

        let mut max_records = self.cached_max_records;
        let mut felled = Vec::new();
        let masks = self.felled_fronds(rt, objects, &mut felled, &mut max_records);
        let inst_count = self.cached_inst_count + (felled.len() / 12) as u32;
        if inst_count == 0 || self.anchors_data.is_empty() {
            return;
        }
        let max_records = max_records.min(1 << 19);
        if masks.len() > self.masks_cap {
            self.masks_cap = masks.len().next_power_of_two();
            self.masks_buf = create_buf(device, "tp-foliage-masks", (self.masks_cap * 4) as u64, true);
        }
        if !masks.is_empty() {
            queue.write_buffer(&self.masks_buf, 0, bytemuck::cast_slice(&masks));
        }

        // Grow GPU buffers if needed.
        if inst_count > self.insts_cap {
            self.insts_cap = inst_count.next_power_of_two().max(64);
            self.insts_buf = create_buf(device, "tp-foliage-insts", (self.insts_cap as u64) * 48, true);
            self.insts_dirty = true;
        }
        let total_anchors = (self.anchors_data.len() / 16) as u32;
        if total_anchors > self.anchors_cap {
            self.anchors_cap = total_anchors.next_power_of_two().max(256);
            self.anchors_buf = create_buf(device, "tp-foliage-anchors", (self.anchors_cap as u64) * 64, true);
            self.anchors_uploaded = 0;
        }
        if self.anchors_uploaded < self.anchors_data.len() {
            queue.write_buffer(
                &self.anchors_buf,
                (self.anchors_uploaded * 4) as u64,
                bytemuck::cast_slice(&self.anchors_data[self.anchors_uploaded..]),
            );
            self.anchors_uploaded = self.anchors_data.len();
        }
        if max_records > self.recs_cap {
            self.recs_cap = max_records.next_power_of_two().min(1 << 19);
            self.recs_buf = create_buf(device, "tp-foliage-recs", (self.recs_cap as u64) * FOLIAGE_REC_BYTES, false);
        }

        self.table_f32[0] = time_s % 1000.0;
        self.table_f32[1] = 1.0;
        self.table_f32[7] = inst_count as f32;
        self.table_f32[8] = max_records as f32;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::cast_slice(&self.table_f32));
        if self.insts_dirty {
            queue.write_buffer(&self.insts_buf, 0, bytemuck::cast_slice(&self.cached_inst_data));
            self.insts_dirty = false;
        }
        if !felled.is_empty() {
            queue.write_buffer(&self.insts_buf, self.cached_inst_count as u64 * 48, bytemuck::cast_slice(&felled));
        }
        let zero_args: [u32; 4] = [self.vertices, 0, 0, 0];
        queue.write_buffer(&self.args_buf, 0, bytemuck::cast_slice(&zero_args));

        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-foliage-cull-bg"),
            layout: &self.cull_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.insts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.anchors_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.recs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.args_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&sun_map_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&fine_grid_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&coarse_grid_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(sky_sampler) },
                wgpu::BindGroupEntry { binding: 10, resource: self.masks_buf.as_entire_binding() },
            ],
        });
        let ts1 = timer.compute_writes("foliage-cull");
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("foliage-cull"),
                timestamp_writes: ts1,
            });
            cp.set_pipeline(&self.cull_pipe);
            cp.set_bind_group(0, &cull_bg, &[]);
            cp.dispatch_workgroups(inst_count.min(65_535), inst_count.div_ceil(65_535), 1);
        }

        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-foliage-draw-bg"),
            layout: &self.draw_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.recs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&atlas_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let ts2 = timer.render_writes("foliage");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("foliage"),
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
            timestamp_writes: ts2,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.draw_pipe);
        rp.set_bind_group(0, &draw_bg, &[]);
        rp.draw_indirect(&self.args_buf, 0);
    }
}

fn create_tile_array(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    mips: u32,
    layers: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.max(1), height: size.max(1), depth_or_array_layers: layers.max(1) },
        mip_level_count: mips.max(1),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn create_init_uniform(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len().max(16) as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: true,
    });
    buf.slice(..bytes.len() as u64)
        .get_mapped_range_mut()
        .copy_from_slice(bytes);
    buf.unmap();
    buf
}

fn create_buf(device: &wgpu::Device, label: &str, size: u64, copy_dst: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE;
    if copy_dst {
        usage |= wgpu::BufferUsages::COPY_DST;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn build_compute(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    name: &str,
    entry: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    Ok(device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn build_tufts_draw(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    name: &str,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    Ok(device.render_program(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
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
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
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
    }))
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

fn bgl_tex_2d(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_tex_2d_array(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_storage_tex_2d_array(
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
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    }
}
