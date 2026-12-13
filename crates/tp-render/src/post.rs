//! Post-processing pipeline (`renderer.ts` parity):
//! - `view_depth.wgsl`: copies `R32Float` primary hit depth into `Depth32Float` for raster overlays
//!   (grass tufts, foliage fronds, future particles/water).
//! - `taa.wgsl`: temporal anti-aliasing (`fs`) and temporal upscaling (`upscale`) with Catmull-Rom
//!   sharp history, 3×3 neighborhood clamping, and motion-aware calm blending.
//! - `edge_aa.wgsl`: morphological SMAA (`edges` -> `weights` -> `blend`) and `fxaa`.
//! - `meter.wgsl`: 16×16 log-luminance auto-exposure compute pass.
//! - `bloom.wgsl`: 6-level dual Kawase/box downsample + additive upsample HDR bloom chain.
//! - `post_default.wgsl`: sharpening/distance blur, bloom mix, exposure, Neutral / AgX / Shoulder
//!   tonemapping, exact sRGB encoding, and subtle vignette.

use bytemuck::{Pod, Zeroable};
use tp_scene::light::{SceneTone, ToneCurve};

use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

pub const BLOOM_LEVELS: usize = 6;

/// Anti-aliasing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AaMode {
    Taa,
    Smaa,
    Fxaa,
    None,
}

impl AaMode {
    pub fn as_str(self) -> &'static str {
        match self {
            AaMode::Taa => "TAA",
            AaMode::Smaa => "SMAA",
            AaMode::Fxaa => "FXAA",
            AaMode::None => "Off",
        }
    }
}

/// Filmic tonemapping curve (`post_default.wgsl: V.look.x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TonemapMode {
    Shoulder = 0,
    Neutral = 1,
    AgX = 2,
}

impl From<ToneCurve> for TonemapMode {
    fn from(c: ToneCurve) -> Self {
        match c {
            ToneCurve::Neutral => TonemapMode::Neutral,
            ToneCurve::Agx => TonemapMode::AgX,
            ToneCurve::Shoulder => TonemapMode::Shoulder,
        }
    }
}

impl TonemapMode {
    pub fn as_str(self) -> &'static str {
        match self {
            TonemapMode::Shoulder => "Shoulder",
            TonemapMode::Neutral => "Neutral",
            TonemapMode::AgX => "AgX",
        }
    }
}

/// Runtime post-processing configuration.
#[derive(Debug, Clone)]
pub struct PostSettings {
    pub aa_mode: AaMode,
    pub reconstruct: bool,
    /// Per-axis raytrace resolution scale when `aa_mode == AaMode::Taa && reconstruct`
    /// (`0.75` = oracle Phase 29.8 default: 56.25% rays temporally reconstructed to native output).
    pub reconstruct_scale: f32,
    pub tonemap: TonemapMode,
    pub tonemap_toe: f32,
    pub bloom: bool,
    pub bloom_share: f32,
    pub auto_exposure: bool,
    pub max_exposure: f32,
    pub exposure_key: f32,
    pub exposure_rate: f32,
    pub exposure_dark: f32,
    pub sharpen: f32,
    pub blur: f32,
    pub blur_start: f32,
    pub still_share: f32,
    pub slow_share: f32,
    pub slow_pixels: f32,
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            aa_mode: AaMode::Taa,
            reconstruct: true,
            reconstruct_scale: 0.75,
            tonemap: TonemapMode::Neutral,
            tonemap_toe: 0.0,
            bloom: true,
            bloom_share: 0.04,
            auto_exposure: true,
            max_exposure: 3.0,
            exposure_key: 0.02,
            exposure_rate: 0.03,
            exposure_dark: 0.002,
            sharpen: 0.35,
            blur: 0.0,
            blur_start: 120.0,
            still_share: 0.04,
            slow_share: 0.10,
            slow_pixels: 1.0,
        }
    }
}

/// Previous-frame camera uniform for `taa.wgsl` (`struct Prev`, 96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrevUniform {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    info: [f32; 4],
    size: [f32; 4],
}

/// `meter.wgsl` uniform (`struct Meter`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeterUniform {
    info: [f32; 4],
}

/// A blast's shock wave (`planner.ts:shockwave`, phase 33.6): a shell through the image, its front growing to `radius` m in
/// `duration` s, pushing the image out by up to `strength` of its height near it, fading out; 8 at most.
#[derive(Debug, Clone, Copy)]
pub struct Shockwave {
    pub p: [f64; 3],
    pub start: f64,
    pub radius: f64,
    pub strength: f64,
    pub duration: f64,
}

/// The shells drawn this frame (`planner.ts:shockRings`, the shell mode, session 87): [count, mode 2, depth, flat], then per wave its
/// centre from the eye and its front's radius, its age, hot air and shimmer, its front's thickness, push and light.
fn shock_rings(waves: &mut Vec<Shockwave>, now: f64, eye: [f64; 3], forward: [f32; 3], u: &mut PostUniform) {
    // (`shockDepth` 2, `shockFlat` 0.5, `shockLight` 3, `shockwave` 1)
    u.waves = [0.0, 2.0, 2.0, 0.5];
    u.ring = [[0.0; 4]; 8];
    u.haze = [[0.0; 4]; 8];
    u.shell = [[0.0; 4]; 8];
    waves.retain(|w| now - w.start < w.duration && now >= w.start - 1.0);
    let mut n = 0;
    for w in waves.iter() {
        let age = (now - w.start) / w.duration;
        if !(0.0..1.0).contains(&age) {
            continue;
        }
        let (dx, dy, dz) = (w.p[0] - eye[0], w.p[1] - eye[1], w.p[2] - eye[2]);
        let z = dx * forward[0] as f64 + dy * forward[1] as f64 + dz * forward[2] as f64;
        // (wholly behind the eye, nothing; its front fast at first, slowing; weaker far away and as it fades)
        let front = w.radius * age.powf(0.6);
        let thick = 0.12 * front + 0.05;
        if z < -(front + 3.0 * thick) {
            continue;
        }
        let near = (10.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3)).min(1.0);
        let push = w.strength * (1.0 - age).powf(1.5) * near;
        u.ring[n] = [dx as f32, dy as f32, dz as f32, front as f32];
        u.haze[n] = [age as f32, (w.radius * 0.45) as f32, (w.strength * 0.06 * (1.0 - age) * near) as f32, 0.0];
        u.shell[n] = [thick as f32, push as f32, (push * 3.0) as f32, 0.0];
        n += 1;
        if n >= 8 {
            break;
        }
    }
    u.waves[0] = n as f32;
}

/// `post_default.wgsl` uniform (`struct Post`, 448 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    info: [f32; 4],
    look: [f32; 4],
    more: [f32; 4],
    waves: [f32; 4],
    ring: [[f32; 4]; 8],
    haze: [[f32; 4]; 8],
    shell: [[f32; 4]; 8],
    /// Pixel art (phase 36.3, `post_pixel.wgsl` only): pixels a side, the dither's strength, the Bayer matrix's bits, the
    /// palette's colours; the blocks' offset on the screen, levels a channel without a palette, the palette's colours; the palette
    /// in OKLab and in sRGB.
    pix: [f32; 4],
    crop: [f32; 4],
    pal_lab: [[f32; 4]; 32],
    pal_rgb: [[f32; 4]; 32],
}

/// Snapshot of camera basis saved between frames for TAA reprojection.
#[derive(Clone, Copy, Debug)]
pub struct PrevCameraState {
    pub eye: [f64; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub aspect: f32,
    pub valid: bool,
}

impl Default for PrevCameraState {
    fn default() -> Self {
        Self {
            eye: [0.0; 3],
            forward: [0.0, 0.0, -1.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov: 0.577,
            aspect: 16.0 / 9.0,
            valid: false,
        }
    }
}

/// Complete post-processing pass suite.
pub struct PostPipeline {
    output_format: wgpu::TextureFormat,
    lin_sampler: wgpu::Sampler,

    view_depth_layout: wgpu::BindGroupLayout,
    view_depth_pipe: wgpu::RenderPipeline,

    taa_layout: wgpu::BindGroupLayout,
    taa_pipe: wgpu::RenderPipeline,
    upscale_pipe: wgpu::RenderPipeline,
    prev_buf: wgpu::Buffer,
    history: [wgpu::Texture; 2],
    hist_idx: usize,
    pub prev_cam: PrevCameraState,

    edge_layout: wgpu::BindGroupLayout,
    edge_edges_pipe: wgpu::RenderPipeline,
    edge_weights_pipe: wgpu::RenderPipeline,
    edge_blend_pipe: wgpu::RenderPipeline,
    fxaa_pipe: wgpu::RenderPipeline,
    edges_tex: wgpu::Texture,
    weights_tex: wgpu::Texture,
    aa_out_tex: wgpu::Texture,

    meter_layout: wgpu::BindGroupLayout,
    meter_pipe: wgpu::ComputePipeline,
    pub exposure_buf: wgpu::Buffer,
    meter_buf: wgpu::Buffer,

    bloom_layout: wgpu::BindGroupLayout,
    bloom_down_pipe: wgpu::RenderPipeline,
    bloom_up_pipe: wgpu::RenderPipeline,
    bloom_mips: Vec<wgpu::Texture>,
    bloom_black: wgpu::Texture,

    post_layout: wgpu::BindGroupLayout,
    post_pipe: wgpu::RenderPipeline,
    /// The final pass of the pixel art (`postShaderOf(POST_PIXEL)`): each block's traced pixel, quantized.
    post_pixel_pipe: wgpu::RenderPipeline,
    post_buf: wgpu::Buffer,
    /// The image the scene asks for (`VoxelRenderer::set_scene_look`): its exposure, contrast and colours over the settings', how far the eye
    /// adapts. Its curve is in the settings, where the player may change it.
    pub tone: SceneTone,
    /// The blasts' shock waves drawn by the final pass, and the effects' clock (s) they are drawn at.
    pub shockwaves: Vec<Shockwave>,
    pub shock_now: f64,

    out_w: u32,
    out_h: u32,

    /// The groups and views of the chain kept from frame to frame.
    cache: PostCache,
}

/// The post chain's bind groups and texture views kept from frame to frame, each made again only when what it binds changes: made
/// at every frame they were about 15 groups and 12 views, CPU time of every frame (`encode`).
#[derive(Default)]
struct PostCache {
    /// The view-depth pass's group, for that depth texture.
    view_depth: Option<(wgpu::Texture, wgpu::BindGroup)>,
    /// The TAA's group for each history it reads, and what else it binds.
    taa: [Option<(TaaKey, wgpu::BindGroup)>; 2],
    /// The histories' views (made with them: `ensure_size`).
    history: Option<[wgpu::TextureView; 2]>,
    /// The bloom's views and the groups that read only its mips (made with them).
    bloom: Option<BloomCache>,
    /// The groups that read the anti-aliased image (the exposure's, the bloom's first downsample, the final pass), for that image:
    /// the last two (the TAA writes each history in turn).
    hdr: Vec<(HdrKey, HdrGroups)>,
}

#[derive(PartialEq)]
struct TaaKey {
    scene: wgpu::Texture,
    light: wgpu::Texture,
    objects: wgpu::Texture,
    params: wgpu::Buffer,
}

struct BloomCache {
    mips: Vec<wgpu::TextureView>,
    black: wgpu::TextureView,
    /// Downsample `i` (from 1) reads mip `i - 1`; at `i - 1`.
    down: Vec<wgpu::BindGroup>,
    /// Upsample `i` (from 1) reads mip `i`; at `i - 1`.
    up: Vec<wgpu::BindGroup>,
}

/// The anti-aliased image read (the history written, the SMAA's or FXAA's image, the scene), whether the bloom is drawn, the
/// renderer's parameters.
#[derive(PartialEq)]
struct HdrKey {
    image: wgpu::Texture,
    bloom: bool,
    params: wgpu::Buffer,
}

struct HdrGroups {
    meter: wgpu::BindGroup,
    bloom_down: Option<wgpu::BindGroup>,
    post: wgpu::BindGroup,
}

impl PostPipeline {
    pub fn new(
        device: &wgpu::Device,
        shaders: &mut ShaderLibrary,
        output_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let f = wgpu::ShaderStages::FRAGMENT;
        let c = wgpu::ShaderStages::COMPUTE;

        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-post-lin"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let view_depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-view-depth-bgl"),
            entries: &[bgl_tex_2d(0, f, wgpu::TextureSampleType::Float { filterable: false })],
        });

        let taa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-taa-bgl"),
            entries: &[
                bgl_uniform(0, f),
                bgl_tex_2d(1, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_tex_2d(2, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_sampler(3, f),
                bgl_uniform(4, f),
                bgl_tex_2d(5, f, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_tex_2d(6, f, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });

        let edge_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-edge-aa-bgl"),
            entries: &[
                bgl_tex_2d(0, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_tex_2d(1, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_sampler(2, f),
            ],
        });

        let meter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-meter-bgl"),
            entries: &[
                bgl_tex_2d(0, c, wgpu::TextureSampleType::Float { filterable: false }),
                bgl_storage_rw(1, c),
                bgl_uniform(2, c),
            ],
        });

        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-bloom-bgl"),
            entries: &[
                bgl_tex_2d(0, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_sampler(1, f),
            ],
        });

        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tp-post-bgl"),
            entries: &[
                bgl_uniform(0, f),
                bgl_tex_2d(1, f, wgpu::TextureSampleType::Float { filterable: true }),
                bgl_sampler(2, f),
                bgl_uniform(3, f),
                bgl_storage_ro(4, f),
                bgl_tex_2d(5, f, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        });

        let view_depth_pipe = build_view_depth_pipe(device, shaders, &view_depth_layout)?;
        let (taa_pipe, upscale_pipe) = build_taa_pipes(device, shaders, &taa_layout)?;
        let (edge_edges_pipe, edge_weights_pipe, edge_blend_pipe, fxaa_pipe) =
            build_edge_pipes(device, shaders, &edge_layout)?;
        let meter_pipe = build_meter_pipe(device, shaders, &meter_layout)?;
        let (bloom_down_pipe, bloom_up_pipe) = build_bloom_pipes(device, shaders, &bloom_layout)?;
        let post_pipe = build_post_pipe(device, shaders, &post_layout, output_format)?;
        let post_pixel_pipe = build_post_pipe_of(device, shaders, &post_layout, output_format, "post_pixel")?;

        let prev_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-taa-prev"),
            size: std::mem::size_of::<PrevUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Initialize exposure buffer to `[1.0, 0.0, 0.0, 0.0]`.
        let exposure_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-exposure"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let init_exp: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        exposure_buf
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&init_exp));
        exposure_buf.unmap();

        let meter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-meter-u"),
            size: std::mem::size_of::<MeterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-post-u"),
            size: std::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let history = [
            create_hdr_tex(device, "tp-history-0", 1, 1),
            create_hdr_tex(device, "tp-history-1", 1, 1),
        ];
        let edges_tex = create_2d_tex(device, "tp-smaa-edges", 1, 1, wgpu::TextureFormat::Rg8Unorm);
        let weights_tex = create_2d_tex(device, "tp-smaa-weights", 1, 1, wgpu::TextureFormat::Rgba8Unorm);
        let aa_out_tex = create_hdr_tex(device, "tp-aa-out", 1, 1);
        let bloom_black = create_hdr_tex(device, "tp-bloom-black", 1, 1);

        Ok(Self {
            output_format,
            lin_sampler,
            view_depth_layout,
            view_depth_pipe,
            taa_layout,
            taa_pipe,
            upscale_pipe,
            prev_buf,
            history,
            hist_idx: 0,
            prev_cam: PrevCameraState::default(),
            edge_layout,
            edge_edges_pipe,
            edge_weights_pipe,
            edge_blend_pipe,
            fxaa_pipe,
            edges_tex,
            weights_tex,
            aa_out_tex,
            meter_layout,
            meter_pipe,
            exposure_buf,
            meter_buf,
            bloom_layout,
            bloom_down_pipe,
            bloom_up_pipe,
            bloom_mips: Vec::new(),
            bloom_black,
            post_layout,
            post_pipe,
            post_pixel_pipe,
            post_buf,
            tone: SceneTone::default(),
            shockwaves: Vec::new(),
            shock_now: 0.0,
            out_w: 1,
            out_h: 1,
            cache: PostCache::default(),
        })
    }

    pub fn reset_history(&mut self, queue: &wgpu::Queue) {
        self.prev_cam.valid = false;
        let init_exp: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        queue.write_buffer(&self.exposure_buf, 0, bytemuck::cast_slice(&init_exp));
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if w == self.out_w && h == self.out_h && !self.bloom_mips.is_empty() {
            return;
        }
        self.out_w = w.max(1);
        self.out_h = h.max(1);
        self.history = [
            create_hdr_tex(device, "tp-history-0", self.out_w, self.out_h),
            create_hdr_tex(device, "tp-history-1", self.out_w, self.out_h),
        ];

        self.bloom_mips.clear();
        let mut bw = self.out_w >> 1;
        let mut bh = self.out_h >> 1;
        for lvl in 0..BLOOM_LEVELS {
            if bw < 4 || bh < 4 {
                break;
            }
            self.bloom_mips.push(create_hdr_tex(
                device,
                &format!("tp-bloom-{lvl}"),
                bw,
                bh,
            ));
            bw >>= 1;
            bh >>= 1;
        }
        self.prev_cam.valid = false;
        // (the views and groups of the textures made again here)
        self.cache = PostCache::default();
    }

    /// The groups that read the anti-aliased image: the exposure's, the bloom's first downsample, the final pass's.
    fn hdr_groups(&self, device: &wgpu::Device, hdr_view: &wgpu::TextureView, bloom: bool, param_buf: &wgpu::Buffer) -> HdrGroups {
        let cached = self.cache.bloom.as_ref().expect("the bloom's views made first");
        let meter = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-meter-bg"),
            layout: &self.meter_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: self.exposure_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.meter_buf.as_entire_binding() },
            ],
        });
        let bloom_down = bloom.then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-bloom-down-bg"),
                layout: &self.bloom_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(hdr_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.lin_sampler) },
                ],
            })
        });
        let bloom_view = if bloom { &cached.mips[0] } else { &cached.black };
        let post = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-post-bg"),
            layout: &self.post_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.lin_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.post_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.exposure_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(bloom_view) },
            ],
        });
        HdrGroups { meter, bloom_down, post }
    }

    /// The histories' views and the bloom's, made once for their textures.
    fn cached_views(&mut self, device: &wgpu::Device) {
        if self.cache.history.is_none() {
            self.cache.history = Some(self.history.clone().map(|t| t.create_view(&Default::default())));
        }
        if self.cache.bloom.is_none() {
            let mips: Vec<wgpu::TextureView> = self.bloom_mips.iter().map(|t| t.create_view(&Default::default())).collect();
            let group = |view: &wgpu::TextureView, label: &str| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.bloom_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.lin_sampler) },
                    ],
                })
            };
            let down = (1..mips.len()).map(|i| group(&mips[i - 1], "tp-bloom-down-bg")).collect();
            let up = (1..mips.len()).map(|i| group(&mips[i], "tp-bloom-up-bg")).collect();
            let black = self.bloom_black.create_view(&Default::default());
            self.cache.bloom = Some(BloomCache { mips, black, down, up });
        }
    }

    /// SMAA's and FXAA's textures at the size of the image they smooth (the rays' size: the oracle's `edgeAA`, its `edgeTextures`).
    fn ensure_edge_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if self.aa_out_tex.width() == w && self.aa_out_tex.height() == h {
            return;
        }
        self.edges_tex = create_2d_tex(device, "tp-smaa-edges", w, h, wgpu::TextureFormat::Rg8Unorm);
        self.weights_tex = create_2d_tex(device, "tp-smaa-weights", w, h, wgpu::TextureFormat::Rgba8Unorm);
        self.aa_out_tex = create_hdr_tex(device, "tp-aa-out", w, h);
    }

    pub fn reload_shader(
        &mut self,
        device: &wgpu::Device,
        shaders: &mut ShaderLibrary,
        name: &str,
    ) -> Result<(), RenderError> {
        match name {
            "view_depth" => {
                self.view_depth_pipe = build_view_depth_pipe(device, shaders, &self.view_depth_layout)?;
            }
            "taa" => {
                let (t, u) = build_taa_pipes(device, shaders, &self.taa_layout)?;
                self.taa_pipe = t;
                self.upscale_pipe = u;
            }
            "edge_aa" => {
                let (e, w, b, fx) = build_edge_pipes(device, shaders, &self.edge_layout)?;
                self.edge_edges_pipe = e;
                self.edge_weights_pipe = w;
                self.edge_blend_pipe = b;
                self.fxaa_pipe = fx;
            }
            "meter" => {
                self.meter_pipe = build_meter_pipe(device, shaders, &self.meter_layout)?;
            }
            "bloom" => {
                let (d, u) = build_bloom_pipes(device, shaders, &self.bloom_layout)?;
                self.bloom_down_pipe = d;
                self.bloom_up_pipe = u;
            }
            "post_default" => {
                self.post_pipe = build_post_pipe(device, shaders, &self.post_layout, self.output_format)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Populate `Depth32Float` buffer from `hit_depth` (`R32Float`).
    pub fn encode_view_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hit_depth_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        timer: &mut PassTimer,
    ) {
        if self.cache.view_depth.as_ref().is_none_or(|(t, _)| t != hit_depth_tex) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-view-depth-bg"),
                layout: &self.view_depth_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hit_depth_tex.create_view(&Default::default())),
                }],
            });
            self.cache.view_depth = Some((hit_depth_tex.clone(), bg));
        }
        let bg = &self.cache.view_depth.as_ref().unwrap().1;
        let ts = timer.render_writes("view-depth");
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("view-depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.view_depth_pipe);
        rp.set_bind_group(0, bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Execute AA (TAA / SMAA / FXAA / None) -> auto-exposure -> 6-level bloom -> tonemap/post.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_post_chain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        param_buf: &wgpu::Buffer,
        scene_tex: &wgpu::Texture,
        light_written_tex: &wgpu::Texture,
        objects_tex: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        cur_eye: [f64; 3],
        cur_fwd: [f32; 3],
        cur_right: [f32; 3],
        cur_up: [f32; 3],
        cur_fov: f32,
        out_w: u32,
        out_h: u32,
        settings: &PostSettings,
        paint: Option<(&mut crate::styles::PaintPassGpu, &tp_scene::style::ImageStyle)>,
        pixel: Option<&tp_scene::style::ImageStyle>,
        timer: &mut PassTimer,
    ) {
        self.ensure_size(device, out_w, out_h);

        // (moving: the eye moved more than 2 mm since the last frame, the oracle's `moved > 0.002`; a turn alone is not: the history
        // is reprojected. Any 0.1 mm or any turn kept the history at 0.2 of the frame instead of 0.1, the far thin foliage shimmered)
        let de = [cur_eye[0] - self.prev_cam.eye[0], cur_eye[1] - self.prev_cam.eye[1], cur_eye[2] - self.prev_cam.eye[2]];
        let moved = self.prev_cam.valid && (de[0] * de[0] + de[1] * de[1] + de[2] * de[2]).sqrt() > 0.002;

        self.cached_views(device);

        // 1. Anti-aliasing pass -> produces `hdr_tex` to feed exposure, bloom, and post (and which texture it is: the groups that
        // read it are kept for it).
        let (hdr_view, hdr_image): (wgpu::TextureView, Option<wgpu::Texture>) = match settings.aa_mode {
            AaMode::Taa => {
                let read_idx = self.hist_idx;
                let write_idx = 1 - self.hist_idx;
                let move_share = if moved { 0.2 } else { 0.1 };
                let prev_u = PrevUniform {
                    eye: [
                        self.prev_cam.eye[0] as f32,
                        self.prev_cam.eye[1] as f32,
                        self.prev_cam.eye[2] as f32,
                        settings.slow_share,
                    ],
                    forward: [
                        self.prev_cam.forward[0],
                        self.prev_cam.forward[1],
                        self.prev_cam.forward[2],
                        0.0,
                    ],
                    right: [
                        self.prev_cam.right[0],
                        self.prev_cam.right[1],
                        self.prev_cam.right[2],
                        0.0,
                    ],
                    up: [
                        self.prev_cam.up[0],
                        self.prev_cam.up[1],
                        self.prev_cam.up[2],
                        0.0,
                    ],
                    info: [
                        self.prev_cam.fov,
                        self.prev_cam.aspect,
                        if self.prev_cam.valid { 1.0 } else { 0.0 },
                        move_share,
                    ],
                    size: [
                        out_w as f32,
                        out_h as f32,
                        settings.still_share,
                        settings.slow_pixels,
                    ],
                };
                queue.write_buffer(&self.prev_buf, 0, bytemuck::bytes_of(&prev_u));

                let key = TaaKey {
                    scene: scene_tex.clone(),
                    light: light_written_tex.clone(),
                    objects: objects_tex.clone(),
                    params: param_buf.clone(),
                };
                if self.cache.taa[read_idx].as_ref().is_none_or(|(k, _)| *k != key) {
                    let read_view = &self.cache.history.as_ref().unwrap()[read_idx];
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("tp-taa-bg"),
                        layout: &self.taa_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&scene_tex.create_view(&Default::default())),
                            },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(read_view) },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(&self.lin_sampler),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: self.prev_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&light_written_tex.create_view(&Default::default())),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(&objects_tex.create_view(&Default::default())),
                            },
                        ],
                    });
                    self.cache.taa[read_idx] = Some((key, bg));
                }
                let bg = &self.cache.taa[read_idx].as_ref().unwrap().1;
                let dst_view = self.cache.history.as_ref().unwrap()[write_idx].clone();
                let ts = timer.render_writes("taa");
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("taa"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &dst_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    let use_upscale =
                        scene_tex.width() != out_w || scene_tex.height() != out_h;
                    rp.set_pipeline(if use_upscale {
                        &self.upscale_pipe
                    } else {
                        &self.taa_pipe
                    });
                    rp.set_bind_group(0, bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                self.hist_idx = write_idx;
                (dst_view, Some(self.history[write_idx].clone()))
            }
            AaMode::Smaa => {
                self.ensure_edge_size(device, scene_tex.width(), scene_tex.height());
                let scene_view = scene_tex.create_view(&Default::default());
                let edges_view = self.edges_tex.create_view(&Default::default());
                let weights_view = self.weights_tex.create_view(&Default::default());
                let out_view = self.aa_out_tex.create_view(&Default::default());

                let mk = |c_v: &wgpu::TextureView, aux_v: &wgpu::TextureView| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("tp-smaa-bg"),
                        layout: &self.edge_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(c_v) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(aux_v) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.lin_sampler) },
                        ],
                    })
                };
                // (each pass's side input is never its target: the edges pass reads the weights, as the oracle's `edgeAA` binds them; the
                // edges bound to the pass writing them was a usage conflict, wgpu's validation panic when SMAA was chosen)
                let bg_e = mk(&scene_view, &weights_view);
                let bg_w = mk(&scene_view, &edges_view);
                let bg_b = mk(&scene_view, &weights_view);
                draw_fullscreen(encoder, &self.edge_edges_pipe, &bg_e, &edges_view, "smaa-edges", false, timer);
                draw_fullscreen(encoder, &self.edge_weights_pipe, &bg_w, &weights_view, "smaa-weights", false, timer);
                draw_fullscreen(encoder, &self.edge_blend_pipe, &bg_b, &out_view, "smaa-blend", false, timer);
                (out_view, Some(self.aa_out_tex.clone()))
            }
            AaMode::Fxaa => {
                self.ensure_edge_size(device, scene_tex.width(), scene_tex.height());
                let scene_view = scene_tex.create_view(&Default::default());
                let edges_view = self.edges_tex.create_view(&Default::default());
                let out_view = self.aa_out_tex.create_view(&Default::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tp-fxaa-bg"),
                    layout: &self.edge_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scene_view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&edges_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.lin_sampler) },
                    ],
                });
                draw_fullscreen(encoder, &self.fxaa_pipe, &bg, &out_view, "fxaa", false, timer);
                (out_view, Some(self.aa_out_tex.clone()))
            }
            AaMode::None => (scene_tex.create_view(&Default::default()), Some(scene_tex.clone())),
        };
        // (painting, phase 36.5: after the anti-aliasing, the history never painted; the exposure, the bloom and the final pass read
        // the painted image, which the final pass does not sharpen)
        let (src_w, src_h) = if settings.aa_mode == AaMode::Taa { (out_w, out_h) } else { (scene_tex.width(), scene_tex.height()) };
        let painted = paint.map(|(pass, style)| pass.encode(device, queue, encoder, &hdr_view, src_w, src_h, style, timer));
        let hdr_view = painted.clone().unwrap_or(hdr_view);
        // (the groups that read the image kept for it; a painted image's made for this frame alone)
        let bloom_active = settings.bloom && settings.bloom_share > 0.0 && !self.bloom_mips.is_empty();
        let key = hdr_image.filter(|_| painted.is_none()).map(|image| HdrKey { image, bloom: bloom_active, params: param_buf.clone() });
        let made;
        let groups: &HdrGroups = match key {
            Some(k) => {
                let at = match self.cache.hdr.iter().position(|(c, _)| *c == k) {
                    Some(at) => at,
                    None => {
                        let g = self.hdr_groups(device, &hdr_view, bloom_active, param_buf);
                        if self.cache.hdr.len() >= 2 {
                            self.cache.hdr.remove(0);
                        }
                        self.cache.hdr.push((k, g));
                        self.cache.hdr.len() - 1
                    }
                };
                &self.cache.hdr[at].1
            }
            None => {
                made = self.hdr_groups(device, &hdr_view, bloom_active, param_buf);
                &made
            }
        };

        // 2. Auto-exposure meter compute pass.
        let meter_u = MeterUniform {
            info: [
                if settings.auto_exposure { self.tone.adapt.unwrap_or(settings.max_exposure) } else { 1.0 },
                settings.exposure_key,
                settings.exposure_rate,
                settings.exposure_dark,
            ],
        };
        queue.write_buffer(&self.meter_buf, 0, bytemuck::bytes_of(&meter_u));
        let ts_m = timer.compute_writes("exposure");
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure"),
                timestamp_writes: ts_m,
            });
            cp.set_pipeline(&self.meter_pipe);
            cp.set_bind_group(0, &groups.meter, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }

        // 3. Multi-level HDR bloom chain (downsample + additive upsample).
        if bloom_active {
            let bloom = self.cache.bloom.as_ref().unwrap();
            let n = bloom.mips.len();
            for i in 0..n {
                let bg = if i == 0 { groups.bloom_down.as_ref().unwrap() } else { &bloom.down[i - 1] };
                draw_fullscreen(encoder, &self.bloom_down_pipe, bg, &bloom.mips[i], "bloom", false, timer);
            }
            for i in (1..n).rev() {
                draw_fullscreen(encoder, &self.bloom_up_pipe, &bloom.up[i - 1], &bloom.mips[i - 1], "bloom", true, timer);
            }
        }

        // 4. Final post pass (sharpen + bloom mix + exposure + tonemap + sRGB + vignette).
        let post_u = PostUniform {
            info: [out_w as f32, out_h as f32, settings.blur, settings.blur_start],
            look: [
                settings.tonemap as u32 as f32,
                if bloom_active { settings.bloom_share } else { 0.0 },
                if bloom_active { 1.0 / (self.bloom_mips.len() as f32) } else { 1.0 },
                settings.tonemap_toe,
            ],
            more: [
                if settings.aa_mode == AaMode::Taa && painted.is_none() { settings.sharpen } else { 0.0 },
                // (1, 1, 1 for a scene that asks for nothing: the shader then leaves the image alone)
                self.tone.exposure,
                self.tone.contrast,
                self.tone.saturation,
            ],
            waves: [0.0, 2.0, 2.0, 0.5],
            ring: [[0.0; 4]; 8],
            haze: [[0.0; 4]; 8],
            shell: [[0.0; 4]; 8],
            pix: [0.0; 4],
            crop: [0.0; 4],
            pal_lab: [[0.0; 4]; 32],
            pal_rgb: [[0.0; 4]; 32],
        };
        let mut post_u = post_u;
        shock_rings(&mut self.shockwaves, self.shock_now, cur_eye, cur_fwd, &mut post_u);
        // (pixel art, phase 36.3: `renderer.ts:pixelPost`; the blocks centred on the screen)
        if let Some(st) = pixel {
            let n = st.pixel_size.max(1) as f32;
            let colours = tp_scene::style::palette_colors(&st.palette);
            let count = colours.len().min(32);
            for (i, c) in colours.iter().take(32).enumerate() {
                let lab = tp_scene::style::oklab(*c);
                post_u.pal_lab[i] = [lab[0] as f32, lab[1] as f32, lab[2] as f32, 0.0];
                post_u.pal_rgb[i] = [c[0] as f32, c[1] as f32, c[2] as f32, 0.0];
            }
            let (sw, sh) = (scene_tex.width() as f32, scene_tex.height() as f32);
            post_u.pix = [n, st.dither.clamp(0.0, 1.0) as f32, if st.dither_size == 8 { 3.0 } else { 2.0 }, count as f32];
            post_u.crop = [
                ((sw * n - out_w as f32) / 2.0).floor(),
                ((sh * n - out_h as f32) / 2.0).floor(),
                if count >= 2 { 0.0 } else { st.palette_levels.round().max(0.0) as f32 },
                count as f32,
            ];
        }
        queue.write_buffer(&self.post_buf, 0, bytemuck::bytes_of(&post_u));

        draw_fullscreen(encoder, if pixel.is_some() { &self.post_pixel_pipe } else { &self.post_pipe }, &groups.post, target_view, "post", false, timer);

        // Save camera for next frame's reprojection.
        // Match `taa.wgsl:185`: `prev_cam.aspect` must use the traced image's aspect ratio so a
        // still reconstructed view reprojects onto itself without subpixel rounding drift.
        self.prev_cam = PrevCameraState {
            eye: cur_eye,
            forward: cur_fwd,
            right: cur_right,
            up: cur_up,
            fov: cur_fov,
            aspect: (scene_tex.width() as f32) / (scene_tex.height().max(1) as f32),
            valid: true,
        };
    }
}

fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    target_view: &wgpu::TextureView,
    label: &str,
    load_existing: bool,
    timer: &mut PassTimer,
) {
    let ts = timer.render_writes(label);
    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if load_existing {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: ts,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    rp.set_pipeline(pipeline);
    rp.set_bind_group(0, bg, &[]);
    rp.draw(0..3, 0..1);
}

fn create_hdr_tex(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::Texture {
    create_2d_tex(device, label, w, h, wgpu::TextureFormat::Rgba16Float)
}

fn create_2d_tex(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn build_view_depth_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, "view_depth")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-view-depth-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    Ok(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tp-view-depth-pipe"),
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
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    }))
}

fn build_taa_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline), RenderError> {
    let module = shaders.load(device, "taa")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-taa-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let mk = |label: &str, entry: &str| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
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
        })
    };
    Ok((mk("tp-taa-fs", "fs"), mk("tp-taa-upscale", "upscale")))
}

fn build_edge_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
) -> Result<
    (
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
        wgpu::RenderPipeline,
    ),
    RenderError,
> {
    let module = shaders.load(device, "edge_aa")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-edge-aa-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let mk = |label: &str, entry: &str, format: wgpu::TextureFormat| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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
        })
    };
    Ok((
        mk("tp-smaa-edges", "edges", wgpu::TextureFormat::Rg8Unorm),
        mk("tp-smaa-weights", "weights", wgpu::TextureFormat::Rgba8Unorm),
        mk("tp-smaa-blend", "blend", wgpu::TextureFormat::Rgba16Float),
        mk("tp-fxaa", "fxaa", wgpu::TextureFormat::Rgba16Float),
    ))
}

fn build_meter_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, RenderError> {
    let module = shaders.load(device, "meter")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-meter-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-meter-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("meter"),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn build_bloom_pipes(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline), RenderError> {
    let module = shaders.load(device, "bloom")?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-bloom-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let mk = |label: &str, entry: &str, additive: bool| {
        let blend = if additive {
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            })
        } else {
            None
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    Ok((mk("tp-bloom-down", "down", false), mk("tp-bloom-up", "up", true)))
}

fn build_post_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
) -> Result<wgpu::RenderPipeline, RenderError> {
    build_post_pipe_of(device, shaders, layout, output_format, "post_default")
}

/// The final pass of a variant of its shader (`post_default`, `post_pixel`).
fn build_post_pipe_of(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    layout: &wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
    name: &str,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-post-pl"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    Ok(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tp-post-pipe"),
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
                format: output_format,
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

fn bgl_sampler(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}
