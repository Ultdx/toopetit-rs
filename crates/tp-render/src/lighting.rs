//! Lighting, shadow cascades, toroidal 3D sky/torch grids, sunlight color bounce, beam acceleration,
//! contact AO, smooth surface fitting, and volumetric sunlight passes (`planner.ts` & `renderer.ts` parity).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use tp_scene::light::{DAY_SKY, DAY_SUN, LowSun, SUNRISE, SUNSET, SceneLight, SunCourse};

use crate::programs::Programs;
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
pub const SUN_NEAR_WIDTH: u32 = SUN_MAP_SIZE + SUN_FINE_SIZE; // 1536 (near + fine)
pub const SUN_NEAR_TEX_WIDTH: u32 = SUN_NEAR_WIDTH * 2; // 3072 (active + O.10 fade copy)
pub const SUN_MAP_ROWS: u32 = 64;
pub const SUN_EDIT_TILES: usize = 2048;
/// The first frame traces every sheet whole: near 16,384 tiles, its fine one 4,096, far and world 16,384 each.
pub const SUN_TILES_MAX: usize = 73_728;
const NORMAL_JOBS_MAX: usize = 256;
const SURFACE_JOBS_MAX: usize = 512;
const AO_JOBS_MAX: usize = 256;
const GRID_SETTLE_FRAMES: u32 = 20;

/// Center the toroidal volume to within four cells of the eye on each axis. The lighting shaders
/// reserve that offset when fading to the next grid, independently of this eight-cell alignment.
fn grid_base(eye_voxels: i32, cell: i32, corner: i32, eye_at: i32) -> i32 {
    (eye_voxels.div_euclid(cell) + corner - eye_at + 4).div_euclid(8) * 8 - corner
}

/// Light that gives a torch's whole light to the light grids (the largest of its colour's three; a lamp of the built-in light's matter gives 1.8).
const TORCH_FULL: f32 = 0.5;
/// The light grids' torches' own colour (`ray_phase42.wgsl`: `torchTint`), that of a fire, and the colour of the lights it is kept for.
const TORCH_TINT: [f32; 3] = [1.6, 1.1, 0.55];
const LAMP_HUE: [f32; 3] = [1.0, 1.5 / 1.8, 1.1 / 1.8];

/// What a light gives the light grid's cell it is in (0: nothing): as far as it reaches, as strong as it is. Its reach alone was told, and a
/// lamp of a hundredth of a torch's light lit a character as a torch, flat.
fn torch_emit(t: &ScenePointLight, reach_m: f32) -> u8 {
    let strength = (t.color.iter().fold(0.0f32, |a, &c| a.max(c)) / TORCH_FULL).clamp(0.0, 1.0);
    ((t.radius / reach_m).clamp(0.2, 1.0) * strength * 255.0).round() as u8
}

/// The colour the light grid's torches give (its three, 0 to 2, a byte each, in one number; 0: a fire's, `TORCH_TINT`): that of the lights
/// in it, weighed by their light, where it is not a lamp's or a fire's. A blue lamp lit a character orange.
fn torch_tint(lights: &[ScenePointLight]) -> f32 {
    let mut sum = [0.0f32; 3];
    for t in lights {
        let most = t.color.iter().fold(0.0f32, |a, &c| a.max(c));
        if most > 0.0 {
            for a in 0..3 {
                sum[a] += t.color[a] * t.radius;
            }
        }
    }
    let most = sum.iter().fold(0.0f32, |a, &c| a.max(c));
    if most <= 0.0 {
        return 0.0;
    }
    let hue = sum.map(|c| c / most);
    // (as a lamp's or warmer: a fire's)
    if hue[0] >= 0.999 && hue[1] <= LAMP_HUE[1] + 0.05 && hue[2] <= LAMP_HUE[2] + 0.05 {
        return 0.0;
    }
    let tint = hue.map(|h| (h * TORCH_TINT[0]).clamp(0.0, 2.0));
    let byte = |v: f32| (v / 2.0 * 255.0).round() as u32;
    (byte(tint[0]) | byte(tint[1]) << 8 | byte(tint[2]) << 16).max(1) as f32
}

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

/// The sine of the sun's height where the moon takes the light over: neither gives any there, for the shadows to turn unseen.
const SUN_GONE: f32 = -0.02;
/// The lowest the sun's light comes from, as a sine: its shadows' maps stop under 0.01, and all they held lit up at once as it set.
const SUN_LEAST: f32 = 0.012;

/// Compute sun/moon/sky/fog colors for `hours` (`0..24`, or `None` for fixed default sun), in the engine's own light.
pub fn sky_at(hours: Option<f32>, env_sky: [f32; 3], env_fog: [f32; 3], daylight: f32) -> SkyState {
    sky_at_with(hours, env_sky, env_fog, daylight, &SceneLight::default())
}

/// [`sky_at`] in the light a scene asks for (`environment.light`): with the engine's own, the same to the bit.
pub fn sky_at_with(hours: Option<f32>, env_sky: [f32; 3], env_fog: [f32; 3], daylight: f32, light: &SceneLight) -> SkyState {
    let fixed_sun = Vec3::new(-0.35, 1.0, 0.45).normalize();
    let Some(hours) = hours else {
        let d = 0.05 + 0.95 * daylight;
        // (this sun's own two colours, but where the scene gives the day's)
        let sun = if light.day_sun == DAY_SUN { [0.62; 3] } else { light.day_sun };
        let sky = if light.day_sky == DAY_SKY { [0.40, 0.41, 0.43] } else { light.day_sky };
        return SkyState {
            light: fixed_sun.to_array(),
            light_color: sun.map(|v| v * d * light.sun),
            sky_light: sky.map(|v| v * d * light.sky),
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
    let a = sun_angle(h, &light.course);
    // (the scene's course turned about the vertical, its moon with it)
    let (ts, tc) = light.course.turn.sin_cos();
    let turned = |v: Vec3| if light.course.turn == 0.0 { v } else { Vec3::new(v.x * tc - v.z * ts, v.y, v.x * ts + v.z * tc) };
    let straight = Vec3::new(a.cos(), a.sin(), light.course.lean).normalize();
    let sun = turned(straight);
    let e = sun.y;
    let day = smoothstep(-0.12, 0.18, e);
    let warm = 1.0 - smoothstep(0.02, light.golden, e);
    let up = smoothstep(SUN_GONE, 0.05, e);
    let night = 1.0 - smoothstep(-0.20, -0.02, e);
    let moon = turned(Vec3::new(-straight.x, (-straight.y).max(0.25), 0.2).normalize());

    // (the low sun's colours: the morning's before noon, the evening's after it, one into the other around noon, where a sun that never
    // stands high has them too)
    let late = smoothstep(-0.25, 0.25, -a.cos());
    let (m, v) = (&light.morning, &light.evening);
    let warm_sky = [env_sky[0] * 0.8 + 0.12, env_sky[1] * 0.75 + 0.03, env_sky[2] * 0.6];
    let low_sky = |s: &LowSun| s.sky.map_or_else(|| mix3(env_sky, warm_sky, warm * 0.6), |c| mix3(env_sky, c, warm));
    let low_fog = |s: &LowSun| s.fog.map_or_else(|| mix3(env_fog, [0.85, 0.55, 0.38], warm * 0.55), |c| mix3(env_fog, c, warm));

    let light_color = if e > SUN_GONE {
        let base = mix3(light.day_sun, mix3(m.sun_light, v.sun_light, late), warm);
        [base[0] * up * light.sun, base[1] * up * light.sun, base[2] * up * light.sun]
    } else {
        [0.05 * night, 0.065 * night, 0.10 * night]
    };

    let night_sky = [0.008, 0.012, 0.03];
    let sky = mix3(night_sky, mix3(low_sky(m), low_sky(v), late), day);
    let fog = mix3([0.01, 0.014, 0.028], mix3(low_fog(m), low_fog(v), late), day);
    let by_day = mix3(light.day_sky, mix3(m.sky_light, v.sky_light, late), warm);
    let sky_light = mix3([0.02, 0.025, 0.045], by_day.map(|v| v * light.sky), day);
    let glow = mix3(m.glow, v.glow, late);
    let horizon = [glow[0] * warm * day, glow[1] * warm * day, glow[2] * warm * day];

    SkyState {
        light: if e > SUN_GONE { sun.with_y(e.max(SUN_LEAST)).normalize().to_array() } else { moon.to_array() },
        light_color,
        sky_light,
        sky,
        fog,
        horizon,
        // (longer to come than the dark: the faintest once the last light of the day is gone)
        stars: 1.0 - smoothstep(-0.28, SUN_GONE, e),
        sun: sun.to_array(),
        disc: smoothstep(-0.04, 0.01, e),
        elevation: e,
        day,
    }
}

/// How far the sun is on its way round at hour `h` (radians: 0 as it rises, π as it sets), its days and its nights each at one pace.
fn sun_angle(h: f32, course: &SunCourse) -> f32 {
    use std::f32::consts::PI;
    if course.sunrise == SUNRISE && course.sunset == SUNSET {
        return ((h - 6.0) / 12.0) * PI;
    }
    let long = course.sunset - course.sunrise;
    let since = (h - course.sunrise).rem_euclid(24.0);
    if since <= long { since / long * PI } else { PI + (since - long) / (24.0 - long) * PI }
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
    wide: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SunFadeUniform {
    o: [f32; 4],
    u: [f32; 4],
    v: [f32; 4],
    l: [f32; 4],
    f: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeUniform {
    size: [f32; 4],
    medium: [f32; 4],
}

/// Planned per-frame light-grid GPU work (`plan_light_grids` -> `encode_light_grids`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LightGridPlan {
    pub run_coarse: bool,
    pub run_fine: bool,
    pub fine_passes: u32,
    pub run_bounce: bool,
}

/// Planned O.7 near+fine sun map texel scroll (`from` = `sun_spare`, `to` = `sun_maps[slot]`).
#[derive(Clone, Copy, Debug)]
pub struct SunScroll {
    pub slot: usize,
    pub sx: i32,
    pub sy: i32,
    pub fx: i32,
    pub fy: i32,
    pub keep_fade: bool,
}

/// Planned per-frame sun shadow cascade work (`plan_sun_maps` -> `encode_sun_maps`).
#[derive(Clone, Debug, Default)]
pub struct SunFramePlan {
    pub tiles: Vec<u32>,
    pub scroll: Option<SunScroll>,
    pub fade_copy: Option<(usize, usize)>,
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
    bg_ab: wgpu::BindGroup,
    bg_ba: wgpu::BindGroup,

    pub bounce_a: wgpu::Texture,
    pub bounce_b: wgpu::Texture,
    pub bounce_view: wgpu::Texture,
    pub bounce_uniform: wgpu::Buffer,
    bounce_bg_ab: wgpu::BindGroup,
    bounce_bg_ba: wgpu::BindGroup,
    bounce_at: usize,

    pub at: usize,
    /// The window's base of its last passes, in absolute cells (the tree's window added): its texels hold the same absolute cells
    /// wherever the tree's window is, kept when it moves.
    pub last_base: Option<[i32; 3]>,
    pub bounce_lo: Option<[i32; 3]>,
    pub settle_frames: u32,
    /// The passes made since the grid began.
    passes: u32,
    emit_lit: Vec<[u32; 3]>,
}

impl LightGridGpu {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        grid_layout: &wgpu::BindGroupLayout,
        bounce_layout: &wgpu::BindGroupLayout,
        sky_sampler: &wgpu::Sampler,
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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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

        let va = tex_a.create_view(&Default::default());
        let vb = tex_b.create_view(&Default::default());
        let ve = emit_tex.create_view(&Default::default());
        let mk_grid_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-sky-grid-bg"),
                layout: grid_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 2, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ve) },
                    wgpu::BindGroupEntry { binding: 4, resource: above_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: seeds_buf.as_entire_binding() },
                ],
            })
        };
        let bg_ab = mk_grid_bg(&va, &vb);
        let bg_ba = mk_grid_bg(&vb, &va);

        let vv = view_tex.create_view(&Default::default());
        let bva = bounce_a.create_view(&Default::default());
        let bvb = bounce_b.create_view(&Default::default());
        let mk_bounce_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-bounce-bg"),
                layout: bounce_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vv) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sky_sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: seeds_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 5, resource: bounce_uniform.as_entire_binding() },
                ],
            })
        };
        let bounce_bg_ab = mk_bounce_bg(&bva, &bvb);
        let bounce_bg_ba = mk_bounce_bg(&bvb, &bva);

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
            bg_ab,
            bg_ba,
            bounce_a,
            bounce_b,
            bounce_view,
            bounce_uniform,
            bounce_bg_ab,
            bounce_bg_ba,
            bounce_at: 0,
            at: 0,
            last_base: None,
            bounce_lo: None,
            settle_frames: 0,
            passes: 0,
            emit_lit: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.last_base = None;
        self.bounce_lo = None;
        (self.settle_frames, self.passes) = (0, 0);
        self.emit_lit.clear();
    }
}

/// One orthographic shadow sheet (near, fine, or far) with per-8×8-tile dirty tracking.
#[derive(Clone, Debug)]
struct SunSheet {
    center: Vec3,
    texel: f32,
    size: u32,
    depth: f32,
    row: u32,
    dirty: Vec<u8>,
    dirty_count: usize,
}

impl SunSheet {
    fn new(center: Vec3, texel: f32, size: u32, depth: f32) -> Self {
        let n = (size >> 3) as usize;
        Self {
            center,
            texel,
            size,
            depth,
            row: 0,
            dirty: vec![0u8; n * n],
            dirty_count: 0,
        }
    }

    fn shift(
        &mut self,
        u: Vec3,
        v: Vec3,
        sx: i32,
        sy: i32,
        first_tile_x: u32,
        slot: u32,
        tiles: &mut Vec<u32>,
    ) {
        let n = (self.size >> 3) as i32;
        let step = 8.0 * self.texel;
        self.center += (u * sx as f32 + v * sy as f32) * step;
        let mut next = vec![0u8; (n * n) as usize];
        let mut count = 0usize;
        for y in 0..n {
            for x in 0..n {
                let fx = x + sx;
                let fy = y + sy;
                if fx < 0 || fx >= n || fy < 0 || fy >= n {
                    if tiles.len() < SUN_TILES_MAX {
                        tiles.push((first_tile_x + x as u32) | ((y as u32) << 10) | (slot << 20));
                    }
                } else if self.dirty[(fy * n + fx) as usize] != 0 {
                    next[(y * n + x) as usize] = 1;
                    count += 1;
                }
            }
        }
        self.dirty = next;
        self.dirty_count = count;
    }

    /// Its tiles to trace again, in `order`, as many as `budget` lets: told in map `k` from the tile `first` along x.
    fn drain(&mut self, order: &[usize], first: u32, k: u32, budget: &mut usize, tiles: &mut Vec<u32>) {
        let n = self.size >> 3;
        for &t in order {
            if *budget == 0 || self.dirty_count == 0 || tiles.len() >= SUN_TILES_MAX {
                break;
            }
            if self.dirty[t] != 0 {
                self.dirty[t] = 0;
                self.dirty_count -= 1;
                *budget -= 1;
                tiles.push((first + t as u32 % n) | ((t as u32 / n) << 10) | (k << 20));
            }
        }
    }

    fn mark_box(&mut self, u: Vec3, v: Vec3, b: &[f32; 6]) {
        let n = (self.size >> 3) as i32;
        let made = if self.row >= self.size {
            n
        } else {
            (self.row >> 3) as i32
        };
        if made <= 0 {
            return;
        }
        let mut x0 = 0.0f32;
        let mut x1 = 0.0f32;
        let mut y0 = 0.0f32;
        let mut y1 = 0.0f32;
        let ua = u.to_array();
        let va = v.to_array();
        let ca = self.center.to_array();
        for a in 0..3 {
            let lo = b[a] - ca[a];
            let hi = b[a + 3] - ca[a];
            x0 += (lo * ua[a]).min(hi * ua[a]);
            x1 += (lo * ua[a]).max(hi * ua[a]);
            y0 += (lo * va[a]).min(hi * va[a]);
            y1 += (lo * va[a]).max(hi * va[a]);
        }
        let half = self.size as f32 * 0.5;
        let tx0 = ((x0 / self.texel + half - 1.0) / 8.0).floor().max(0.0) as i32;
        let tx1 = ((x1 / self.texel + half + 1.0) / 8.0)
            .floor()
            .min((n - 1) as f32) as i32;
        let ty0 = ((y0 / self.texel + half - 1.0) / 8.0).floor().max(0.0) as i32;
        let ty1 = ((y1 / self.texel + half + 1.0) / 8.0)
            .floor()
            .min((made - 1) as f32) as i32;
        if tx0 > tx1 || ty0 > ty1 {
            return;
        }
        for y in ty0..=ty1 {
            let row_off = (y * n) as usize;
            for x in tx0..=tx1 {
                let idx = row_off + x as usize;
                if self.dirty[idx] == 0 {
                    self.dirty[idx] = 1;
                    self.dirty_count += 1;
                }
            }
        }
    }
}

/// One complete cascade map (near + optional fine sheet, or far).
#[derive(Clone, Debug)]
struct SunMap {
    sheet: SunSheet,
    u: Vec3,
    v: Vec3,
    l: Vec3,
    /// The second sheet at the right of its own in its texture: the near map's fine one, or the far map's world one (`sunMapWorld`, the
    /// shadows of the mountains beyond it, its own plane farther up the light).
    fine: Option<SunSheet>,
    /// The far map's widest sheet, at the right of its world one: the mountains' shadows as far as one sees (`SUN_WIDE_MAX`).
    wide: Option<SunSheet>,
}

/// Active O.10 crossfade from previous near cascade into the newly swapped one.
#[derive(Clone, Debug)]
struct SunFadeState {
    center: Vec3,
    u: Vec3,
    v: Vec3,
    l: Vec3,
    fine_offset: [f32; 2],
    fine_size: f32,
    fine_texel: f32,
    start_frame: u32,
    frames: u32,
}

/// Double-buffered sun shadow cascade (`planner.ts:sunCascade` parity).
#[derive(Clone, Debug, Default)]
struct SunCascade {
    at: usize,
    held: [Option<SunMap>; 2],
    pending: Option<SunMap>,
    anchor: Option<(Vec3, f32)>,
    /// The world sheet's own (`worldAnchor`).
    world_anchor: Option<(Vec3, f32)>,
    fade: Option<SunFadeState>,
    swapped_frame: Option<u32>,
}

/// How much farther than about the eye the rays of the sun's maps go (m): from a summit, the plain below. What they did not reach was told in
/// shadow, a rectangle of it at the edge of the far map. They stop at the ground: only those cost more that met none before.
const SUN_DEEPER: f32 = 4000.0;

fn center_out_tile_order(n: u32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..(n * n) as usize).collect();
    let mid = n as f32 * 0.5 - 0.5;
    order.sort_by(|&a, &b| {
        let ax = (a as u32 % n) as f32 - mid;
        let ay = (a as u32 / n) as f32 - mid;
        let bx = (b as u32 % n) as f32 - mid;
        let by = (b as u32 / n) as f32 - mid;
        (ax * ax + ay * ay).total_cmp(&(bx * bx + by * by))
    });
    order
}

/// Complete lighting & auxiliary compute pass suite for `VoxelRenderer`.
pub struct LightingSystem {
    /// The light the scene asks for (`VoxelRenderer::set_scene_look`).
    pub light: SceneLight,
    pub sky_sampler: wgpu::Sampler,
    pub fine_grid: LightGridGpu,
    pub coarse_grid: LightGridGpu,
    pub sun_maps: [wgpu::Texture; 4], // 0,1 = near(+fine+fade), 2,3 = far(+world)
    sun_spare: wgpu::Texture,         // O.7 spare texture for near+fine scroll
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

    sun_cascades: [SunCascade; 2],
    sun_order_128: Vec<usize>,
    sun_order_64: Vec<usize>,
    sun_needs_refresh: bool,
    last_grid_sun: Vec3,
    last_torch_sig: u64,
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

        let mk_sun_tex = |label: &str, w: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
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
        };
        let sun_maps = std::array::from_fn(|k| {
            if k < 2 {
                mk_sun_tex("tp-sun-near", SUN_NEAR_TEX_WIDTH)
            } else {
                mk_sun_tex("tp-sun-far", SUN_MAP_SIZE * 3)
            }
        });
        let sun_spare = mk_sun_tex("tp-sun-near-spare", SUN_NEAR_TEX_WIDTH);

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
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let contact_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-contact"),
            size: crate::close_up::CONTACT_BYTES,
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

        let fine_grid = LightGridGpu::new(
            device,
            &grid_layout,
            &bounce_layout,
            &sky_sampler,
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
            &grid_layout,
            &bounce_layout,
            &sky_sampler,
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
            light: SceneLight::default(),
            sky_sampler,
            fine_grid,
            coarse_grid,
            sun_maps,
            sun_spare,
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
            sun_cascades: [SunCascade::default(), SunCascade::default()],
            sun_order_128: center_out_tile_order(SUN_MAP_SIZE >> 3),
            sun_order_64: center_out_tile_order(SUN_FINE_SIZE >> 3),
            sun_needs_refresh: true,
            last_grid_sun: Vec3::ZERO,
            last_torch_sig: 0,
            version: 1,
        })
    }

    /// The sun, the sky and the fog at `hours` in the scene's light (`None`: the fixed sun).
    pub fn sky_at(&self, hours: Option<f32>, env_sky: [f32; 3], env_fog: [f32; 3], daylight: f32) -> SkyState {
        sky_at_with(hours, env_sky, env_fog, daylight, &self.light)
    }

    pub fn invalidate_for_scene(&mut self) {
        self.fine_grid.reset();
        self.coarse_grid.reset();
        self.sun_cascades = [SunCascade::default(), SunCascade::default()];
        self.sun_needs_refresh = true;
        self.last_grid_sun = Vec3::ZERO;
        self.last_torch_sig = 0;
    }

    pub fn mark_sun_dirty(&mut self) {
        self.sun_needs_refresh = true;
        self.fine_grid.settle_frames = 0;
        self.coarse_grid.settle_frames = 0;
    }

    /// Currently active near (+ fine + O.10 fade) sun shadow map texture.
    #[inline]
    pub fn active_sun_near(&self) -> &wgpu::Texture {
        &self.sun_maps[self.sun_cascades[0].at]
    }

    /// Currently active far sun shadow map texture.
    #[inline]
    pub fn active_sun_far(&self) -> &wgpu::Texture {
        &self.sun_maps[2 + self.sun_cascades[1].at]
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

    /// Plan double-buffered near (+ O.5 fine + O.7 scroll + O.10 fade) and far sun shadow cascades
    /// (`planner.ts:sunMapFrame` parity). Updates `GpuParams`, `sun_fade_buf`, `sun_world_buf`, and
    /// swaps `sun_maps[slot]` with `sun_spare` when scrolling so `build_ray_group` binds the active map.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_sun_maps(
        &mut self,
        params: &mut GpuParams,
        queue: &wgpu::Queue,
        eye_m: [f64; 3],
        ground_y: Option<f64>,
        has_terrain: bool,
        sun_map_on: bool,
        sun_range: f32,
        sun_far_range: f32,
        sun_world: f32,
        sun_wide: f32,
        sun_fine_range: f32,
        sun_soft: f32,
        dirty_boxes: &mut Vec<[f32; 6]>,
        frame: u32,
    ) -> SunFramePlan {
        let mut plan = SunFramePlan::default();
        if !sun_map_on || !has_terrain {
            params.sun_map_v = [0.0; 4];
            params.sun_far_v = [0.0; 4];
            params.sun_box_u[3] = 0.0;
            params.sun_box_v[3] = 0.0;
            params.grids[2] = 0.0;
            params.grids[3] = 0.0;
            dirty_boxes.clear();
            let zero_fade = SunFadeUniform::zeroed();
            queue.write_buffer(&self.sun_fade_buf, 0, bytemuck::bytes_of(&zero_fade));
            return plan;
        }

        let l = Vec3::new(params.sun_dir[0], params.sun_dir[1], params.sun_dir[2]).normalize_or_zero();
        if l.length_squared() < 0.5 || l.y <= 0.01 {
            params.sun_map_v = [0.0; 4];
            params.sun_far_v = [0.0; 4];
            params.sun_box_u[3] = 0.0;
            params.sun_box_v[3] = 0.0;
            params.grids[2] = 0.0;
            params.grids[3] = 0.0;
            dirty_boxes.clear();
            return plan;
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

        let fsize = if sun_fine_range > 0.0 { SUN_FINE_SIZE } else { 0 };
        let ftexel = if fsize > 0 {
            (2.0 * sun_fine_range) / fsize as f32
        } else {
            0.0
        };

        // (the far map's world sheet, `sunMapWorld` m around the eye: 0, none)
        let wtexel = if sun_world > 0.0 { 2.0 * sun_world / SUN_MAP_SIZE as f32 } else { 0.0 };
        // (its widest one, about the eye to `sun_wide` m, beyond the world sheet)
        let vtexel = if sun_world > 0.0 && sun_wide > sun_world { 2.0 * sun_wide / SUN_MAP_SIZE as f32 } else { 0.0 };

        // 1. O.7 Tile Scroll: active near (+ fine) cascade follows the eye's foot by whole 8-texel tiles.
        if !self.sun_needs_refresh {
            let cas = &mut self.sun_cascades[0];
            let slot = cas.at;
            if let Some(m) = cas.held[slot].as_mut() {
                if m.sheet.size == SUN_MAP_SIZE {
                    let n = (m.sheet.size >> 3) as i32;
                    let step = 8.0 * m.sheet.texel;
                    let rel = foot - m.sheet.center;
                    let sx = (rel.dot(m.u) / step).round() as i32;
                    let sy = (rel.dot(m.v) / step).round() as i32;
                    let mut sc_opt: Option<SunScroll> = None;
                    if (sx != 0 || sy != 0) && sx.abs() < n / 2 && sy.abs() < n / 2 {
                        m.sheet.shift(m.u, m.v, sx, sy, 0, slot as u32, &mut plan.tiles);
                        sc_opt = Some(SunScroll {
                            slot,
                            sx: sx * 8,
                            sy: sy * 8,
                            fx: 0,
                            fy: 0,
                            keep_fade: false,
                        });
                    }
                    if let Some(f) = m.fine.as_mut() {
                        let step_f = 8.0 * f.texel;
                        let rel_f = foot - f.center;
                        let fx = (rel_f.dot(m.u) / step_f).round() as i32;
                        let fy = (rel_f.dot(m.v) / step_f).round() as i32;
                        if fx != 0 || fy != 0 {
                            f.shift(
                                m.u,
                                m.v,
                                fx,
                                fy,
                                SUN_MAP_SIZE >> 3,
                                slot as u32,
                                &mut plan.tiles,
                            );
                            let sc = sc_opt.get_or_insert(SunScroll {
                                slot,
                                sx: 0,
                                sy: 0,
                                fx: 0,
                                fy: 0,
                                keep_fade: false,
                            });
                            sc.fx = fx * 8;
                            sc.fy = fy * 8;
                        }
                    }
                    if let Some(sc) = sc_opt {
                        plan.scroll = Some(sc);
                    }
                }
            }
        }

        // 2. O.4 / O.6 Mark dirty boxes from newly arrived/refined terrain LOD nodes & edited objects.
        let take_boxes = dirty_boxes.len().min(4096);
        let boxes: Vec<[f32; 6]> = dirty_boxes.drain(..take_boxes).collect();
        for b in &boxes {
            let max_ext = (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2]);
            for c in 0..2 {
                if c == 1 && max_ext < 0.64 {
                    continue;
                }
                let cas = &mut self.sun_cascades[c];
                let at = cas.at;
                for m in [cas.held[at].as_mut(), cas.pending.as_mut()].into_iter().flatten() {
                    m.sheet.mark_box(m.u, m.v, b);
                    // (the world sheet: boxes of a quarter of its texel and more)
                    if let Some(f) = m.fine.as_mut().filter(|f| c == 0 || max_ext >= f.texel * 0.25) {
                        f.mark_box(m.u, m.v, b);
                    }
                    if let Some(f) = m.wide.as_mut().filter(|f| max_ext >= f.texel * 0.25) {
                        f.mark_box(m.u, m.v, b);
                    }
                }
            }
        }

        // Drain dirty tiles in center-out order (nearest to eye first, up to SUN_EDIT_TILES/frame).
        let mut edit_budget = SUN_EDIT_TILES;
        // (the widest sheet first, on a share of its own: while a land is loading, the others always have some to do)
        let mut wide_budget = SUN_EDIT_TILES / 8;
        let cas = &mut self.sun_cascades[1];
        let at = cas.at;
        for (m, k) in [(cas.held[at].as_mut(), 2 + at as u32), (cas.pending.as_mut(), 2 + (1 - at) as u32)] {
            if let Some(f) = m.and_then(|m| m.wide.as_mut()) {
                f.drain(&self.sun_order_128, 2 * SUN_MAP_SIZE >> 3, k, &mut wide_budget, &mut plan.tiles);
            }
        }
        for c in 0..2 {
            let cas = &mut self.sun_cascades[c];
            let at = cas.at;
            for (m, k) in [(cas.held[at].as_mut(), (2 * c + at) as u32), (cas.pending.as_mut(), (2 * c + (1 - at)) as u32)] {
                let Some(m) = m else { continue };
                // (the near map's fine sheet first, the nearest to the eye; the far map's world one after it, at the next frame if need be)
                if let Some(f) = m.fine.as_mut().filter(|_| c == 0 || m.sheet.dirty_count == 0) {
                    let order = if f.size >> 3 == 64 { &self.sun_order_64 } else { &self.sun_order_128 };
                    f.drain(order, m.sheet.size >> 3, k, &mut edit_budget, &mut plan.tiles);
                }
                m.sheet.drain(&self.sun_order_128, 0, k, &mut edit_budget, &mut plan.tiles);
            }
        }

        // 3. Double-buffered cascade rebuilds with anchored texel snapping & amortized rows.
        for c in 0..2 {
            let cas = &mut self.sun_cascades[c];
            if self.sun_needs_refresh {
                cas.pending = None;
            }
            let range = if c == 0 { sun_range } else { sun_far_range };
            let height = if c == 0 { 150.0f32 } else { sun_far_range + 150.0 };
            let texel = (2.0 * range) / SUN_MAP_SIZE as f32;

            let anchor_at = match cas.anchor {
                Some((a, t)) if (t - texel).abs() < 1e-6 => a,
                _ => foot,
            };
            let du = ((foot - anchor_at).dot(u) / texel).round() * texel;
            let dv = ((foot - anchor_at).dot(v) / texel).round() * texel;
            let at_world = anchor_at + u * du + v * dv;
            let cu = at_world.dot(u) - 0.5 * texel;
            let cv = at_world.dot(v) - 0.5 * texel;
            let cl = eye.dot(l) + height;
            let center = u * cu + v * cv + l * cl;

            let turn_deg: f32 = if c == 0 { 0.15 } else { 1.0 };
            let cos_turn = turn_deg.to_radians().cos();
            let cur = cas.held[cas.at].as_ref();
            let away = match cur {
                Some(m) if c == 0 => {
                    let off = eye - m.sheet.center;
                    (off.dot(m.l) + height).abs() > height * 0.5
                        || (foot.dot(m.u) - m.sheet.center.dot(m.u)).abs() > range * 0.25
                        || (foot.dot(m.v) - m.sheet.center.dot(m.v)).abs() > range * 0.25
                }
                Some(m) => {
                    let off = eye - m.sheet.center;
                    off.dot(m.u).abs() > range * 0.25 || off.dot(m.v).abs() > range * 0.25
                }
                None => true,
            };
            let fine_off = c == 0
                && cur.is_some_and(|m| match &m.fine {
                    Some(f) => f.size != fsize || (f.texel - ftexel).abs() > 1e-6,
                    None => fsize > 0,
                });
            let world_off = c == 1
                && cur.is_some_and(|m| m.fine.as_ref().map_or(wtexel > 0.0, |f| (f.texel - wtexel).abs() > 1e-6) || m.wide.as_ref().map_or(vtexel > 0.0, |f| (f.texel - vtexel).abs() > 1e-6));
            let stale = self.sun_needs_refresh
                || world_off
                || cur.is_none()
                || cur.is_some_and(|m| {
                    m.sheet.size != SUN_MAP_SIZE
                        || (m.sheet.texel - texel).abs() > 1e-6
                        || m.l.dot(l) < cos_turn
                })
                || away
                || fine_off;

            if stale && cas.pending.is_none() {
                let depth = 2.0 * height + 100.0 + SUN_DEEPER;
                let fine = if c == 0 && fsize > 0 {
                    let fu = ((foot.dot(u) - cu) / ftexel).round() * ftexel;
                    let fv = ((foot.dot(v) - cv) / ftexel).round() * ftexel;
                    Some(SunSheet::new(center + u * fu + v * fv, ftexel, fsize, depth))
                } else if c == 1 && wtexel > 0.0 {
                    // (about the eye's foot, its rays through a point of the ground kept from sheet to sheet, its plane `sunMapWorld` +
                    // 150 m up the light from the eye)
                    let from = match cas.world_anchor {
                        Some((a, t)) if (t - wtexel).abs() < 1e-6 => a,
                        _ => foot,
                    };
                    let wu = ((foot - from).dot(u) / wtexel).round() * wtexel;
                    let wv = ((foot - from).dot(v) / wtexel).round() * wtexel;
                    let at_w = from + u * wu + v * wv;
                    let hw = sun_world + 150.0;
                    cas.world_anchor = Some((at_w, wtexel));
                    let at = u * (at_w.dot(u) - 0.5 * wtexel) + v * (at_w.dot(v) - 0.5 * wtexel) + l * (eye.dot(l) + hw);
                    Some(SunSheet::new(at, wtexel, SUN_MAP_SIZE, 2.0 * hw + 100.0 + SUN_DEEPER))
                } else {
                    None
                };
                // (as the world sheet, its place held to its own texels, its plane as far up the light as it is wide)
                let wide = (c == 1 && vtexel > 0.0).then(|| {
                    let at = |axis: Vec3| (foot.dot(axis) / vtexel).round() * vtexel - 0.5 * vtexel;
                    let h = sun_wide + 150.0;
                    SunSheet::new(u * at(u) + v * at(v) + l * (eye.dot(l) + h), vtexel, SUN_MAP_SIZE, 2.0 * h + 100.0 + SUN_DEEPER)
                });
                cas.pending = Some(SunMap {
                    sheet: SunSheet::new(center, texel, SUN_MAP_SIZE, depth),
                    u,
                    v,
                    l,
                    fine,
                    wide,
                });
                cas.anchor = Some((at_world, texel));
            }

            let pending_slot = (2 * c + (1 - cas.at)) as u32;
            let has_cur = cas.held[cas.at].is_some();
            if let Some(p) = cas.pending.as_mut() {
                // Build first map completely on frame 0 so there are zero partial-shadow startup frames;
                // subsequent rebuilds stream smoothly at SUN_MAP_ROWS (64) rows/frame in the background!
                let rows = if has_cur { SUN_MAP_ROWS } else { p.sheet.size };
                let y0 = p.sheet.row >> 3;
                let y1 = p.sheet.size.min(p.sheet.row + rows) >> 3;
                let nx = p.sheet.size >> 3;
                for ty in y0..y1 {
                    for tx in 0..nx {
                        if plan.tiles.len() < SUN_TILES_MAX {
                            plan.tiles.push(tx | (ty << 10) | (pending_slot << 20));
                        }
                    }
                }
                p.sheet.row += rows;

                for (f, first) in [(p.fine.as_mut(), p.sheet.size), (p.wide.as_mut(), 2 * p.sheet.size)].into_iter().filter_map(|(f, first)| Some((f?, first))) {
                    if f.row < f.size {
                        let rows_f = if rows >= p.sheet.size {
                            f.size
                        } else {
                            ((f.size * rows).div_ceil(p.sheet.size).div_ceil(8) * 8).max(8)
                        };
                        let fy0 = f.row >> 3;
                        let fy1 = f.size.min(f.row + rows_f) >> 3;
                        let fnx = f.size >> 3;
                        let first_x = first >> 3;
                        for ty in fy0..fy1 {
                            for tx in 0..fnx {
                                if plan.tiles.len() < SUN_TILES_MAX {
                                    plan.tiles
                                        .push((first_x + tx) | (ty << 10) | (pending_slot << 20));
                                }
                            }
                        }
                        f.row += rows_f;
                    }
                }

                let done = p.sheet.row >= p.sheet.size
                    && [&p.fine, &p.wide].into_iter().flatten().all(|f| f.row >= f.size);
                if done {
                    let finished = cas.pending.take().unwrap();
                    let old_slot = cas.at;
                    let old_opt = cas.held[old_slot].clone();
                    cas.at = 1 - cas.at;
                    let new_slot = cas.at;
                    if c == 0 {
                        let period = cas
                            .swapped_frame
                            .map_or(16, |prev| frame.saturating_sub(prev).clamp(4, 32));
                        cas.swapped_frame = Some(frame);
                        if let Some(old) = old_opt {
                            let d = finished.sheet.center - old.sheet.center;
                            let can_fade = old.sheet.size == finished.sheet.size
                                && (old.sheet.texel - finished.sheet.texel).abs() < 1e-6
                                && old.l.dot(finished.l) > 0.996
                                && d.dot(finished.u).abs() < range * 0.25
                                && d.dot(finished.v).abs() < range * 0.25;
                            if can_fade {
                                let (fo, fsz, ft) = match &old.fine {
                                    Some(of) => (
                                        [
                                            of.center.dot(old.u) - old.sheet.center.dot(old.u),
                                            of.center.dot(old.v) - old.sheet.center.dot(old.v),
                                        ],
                                        of.size as f32,
                                        of.texel,
                                    ),
                                    None => ([0.0, 0.0], 0.0, 0.0),
                                };
                                cas.fade = Some(SunFadeState {
                                    center: old.sheet.center,
                                    u: old.u,
                                    v: old.v,
                                    l: old.l,
                                    fine_offset: fo,
                                    fine_size: fsz,
                                    fine_texel: ft,
                                    start_frame: frame,
                                    frames: period,
                                });
                                plan.fade_copy = Some((old_slot, new_slot));
                            } else {
                                cas.fade = None;
                            }
                        }
                    }
                    cas.held[new_slot] = Some(finished);
                }
            }
        }
        self.sun_needs_refresh = false;

        // 4. Write active cascade parameters into `GpuParams` and `sun_fade_buf`.
        let mut fade_u = SunFadeUniform::zeroed();
        if let Some(r) = self.sun_cascades[0].held[self.sun_cascades[0].at].as_ref() {
            params.sun_map_o = [r.sheet.center.x, r.sheet.center.y, r.sheet.center.z, r.sheet.texel];
            params.sun_map_u = [r.u.x, r.u.y, r.u.z, r.sheet.size as f32];
            params.sun_map_v = [r.v.x, r.v.y, r.v.z, sun_soft.max(1e-4)];
            // CRITICAL (LIT_BIAS): `P.sunMapL.w` is the shadow-bias multiplier (1.0), NEVER `r.depth`!
            params.sun_map_l = [r.l.x, r.l.y, r.l.z, 1.0];

            if let Some(f) = &r.fine {
                params.sun_box_u[3] = f.center.dot(r.u) - r.sheet.center.dot(r.u);
                params.sun_box_v[3] = f.center.dot(r.v) - r.sheet.center.dot(r.v);
                params.grids[2] = f.size as f32;
                params.grids[3] = f.texel;
            } else {
                params.sun_box_u[3] = 0.0;
                params.sun_box_v[3] = 0.0;
                params.grids[2] = 0.0;
                params.grids[3] = 0.0;
            }

            let mut clear_fade = false;
            if let Some(fd) = &self.sun_cascades[0].fade {
                let t = (frame.saturating_sub(fd.start_frame) + 1) as f32 / fd.frames.max(1) as f32;
                if t >= 1.0 {
                    clear_fade = true;
                } else {
                    let fine_match = r.fine.as_ref().is_some_and(|rf| {
                        fd.fine_size > 0.0
                            && (rf.size as f32 - fd.fine_size).abs() < 0.5
                            && (rf.texel - fd.fine_texel).abs() < 1e-6
                    });
                    fade_u = SunFadeUniform {
                        o: [fd.center.x, fd.center.y, fd.center.z, 1.0 - t],
                        u: [fd.u.x, fd.u.y, fd.u.z, 0.0],
                        v: [fd.v.x, fd.v.y, fd.v.z, 0.0],
                        l: [fd.l.x, fd.l.y, fd.l.z, 0.0],
                        f: [
                            if fine_match { fd.fine_offset[0] } else { 0.0 },
                            if fine_match { fd.fine_offset[1] } else { 0.0 },
                            SUN_NEAR_WIDTH as f32,
                            if fine_match { fd.fine_size } else { 0.0 },
                        ],
                    };
                }
            }
            if clear_fade {
                self.sun_cascades[0].fade = None;
            }
        } else {
            params.sun_map_v = [0.0; 4];
            params.sun_box_u[3] = 0.0;
            params.sun_box_v[3] = 0.0;
            params.grids[2] = 0.0;
            params.grids[3] = 0.0;
        }
        queue.write_buffer(&self.sun_fade_buf, 0, bytemuck::bytes_of(&fade_u));

        if let Some(r) = self.sun_cascades[1].held[self.sun_cascades[1].at].as_ref() {
            params.sun_far_o = [r.sheet.center.x, r.sheet.center.y, r.sheet.center.z, r.sheet.texel];
            params.sun_far_u = [r.u.x, r.u.y, r.u.z, r.sheet.size as f32];
            params.sun_far_v = [r.v.x, r.v.y, r.v.z, sun_soft.max(1e-4)];
            params.sun_far_l = [r.l.x, r.l.y, r.l.z, 1.0]; // sunChain = 1
        } else {
            params.sun_far_v = [0.0; 4];
        }
        // (the world sheet the lighting reads, in the far map's texture: `sunWorldRead`)
        let world_read: [f32; 16] = match self.sun_cascades[1].held[self.sun_cascades[1].at].as_ref() {
            Some(SunMap { sheet, fine: Some(f), wide, .. }) => {
                let mut read = [0.0; 16];
                read[..6].copy_from_slice(&[f.center.x, f.center.y, f.center.z, f.texel, f.size as f32, sheet.size as f32]);
                if let Some(w) = wide {
                    read[8..14].copy_from_slice(&[w.center.x, w.center.y, w.center.z, w.texel, w.size as f32, 2.0 * sheet.size as f32]);
                }
                read
            }
            _ => [0.0; 16],
        };
        queue.write_buffer(&self.sun_world_buf, 0, bytemuck::cast_slice(&world_read));

        // If O.7 scroll occurred, swap `sun_maps[slot]` with `sun_spare` NOW so `build_ray_group`
        // binds the destination texture while `encode_sun_maps` copies shifted texels from `sun_spare`.
        if let Some(ref mut sc) = plan.scroll {
            sc.keep_fade = fade_u.o[3] > 0.0 && plan.fade_copy.is_none();
            std::mem::swap(&mut self.sun_maps[sc.slot], &mut self.sun_spare);
        }

        plan
    }

    /// Encode O.7 scroll copies, sun shadow map tile trace compute pass, and O.10 fade copy.
    pub fn encode_sun_maps(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ray_group_sun: &wgpu::BindGroup,
        plan: &SunFramePlan,
        timer: &mut PassTimer,
    ) {
        // 1. O.7 Copy scrolled texels from `sun_spare` (old active) into `sun_maps[slot]` (new active).
        if let Some(sc) = plan.scroll {
            let from = &self.sun_spare;
            let to = &self.sun_maps[sc.slot];
            let size = SUN_MAP_SIZE as i32;
            let w = size - sc.sx.abs();
            let h = size - sc.sy.abs();
            if w > 0 && h > 0 {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: from,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: sc.sx.max(0) as u32,
                            y: sc.sy.max(0) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: to,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: (-sc.sx).max(0) as u32,
                            y: (-sc.sy).max(0) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                );
            }
            let fsize = SUN_FINE_SIZE as i32;
            let fw = fsize - sc.fx.abs();
            let fh = fsize - sc.fy.abs();
            if fw > 0 && fh > 0 {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: from,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: SUN_MAP_SIZE + sc.fx.max(0) as u32,
                            y: sc.fy.max(0) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: to,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: SUN_MAP_SIZE + (-sc.fx).max(0) as u32,
                            y: (-sc.fy).max(0) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: fw as u32, height: fh as u32, depth_or_array_layers: 1 },
                );
            }
            if sc.keep_fade {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: from,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: SUN_NEAR_WIDTH, y: 0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: to,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: SUN_NEAR_WIDTH, y: 0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: SUN_NEAR_WIDTH, height: SUN_MAP_SIZE, depth_or_array_layers: 1 },
                );
            }
        }

        // 2. Dispatch tile trace compute pass.
        if !plan.tiles.is_empty() {
            let n = plan.tiles.len().min(SUN_TILES_MAX);
            let mut u = SunMapsUniform::zeroed();
            for c in 0..2 {
                let cas = &self.sun_cascades[c];
                for k in 0..2 {
                    let m_opt = if k == 1 - cas.at && cas.pending.is_some() {
                        cas.pending.as_ref()
                    } else {
                        cas.held[k].as_ref()
                    };
                    if let Some(m) = m_opt {
                        let o = 4 * (2 * c + k);
                        u.maps[o] = [m.sheet.center.x, m.sheet.center.y, m.sheet.center.z, m.sheet.texel];
                        u.maps[o + 1] = [m.u.x, m.u.y, m.u.z, m.sheet.size as f32];
                        u.maps[o + 2] = [m.v.x, m.v.y, m.v.z, 0.0];
                        u.maps[o + 3] = [m.l.x, m.l.y, m.l.z, m.sheet.depth];
                        if c == 0 {
                            if let Some(f) = &m.fine {
                                u.fine[2 * k] = [f.center.x, f.center.y, f.center.z, f.texel];
                                u.fine[2 * k + 1] = [f.size as f32, m.sheet.size as f32, 0.0, 0.0];
                            }
                        } else if let Some(f) = &m.fine {
                            u.world[2 * k] = [f.center.x, f.center.y, f.center.z, f.texel];
                            u.world[2 * k + 1] = [f.size as f32, f.depth, 0.0, 0.0];
                            if let Some(w) = &m.wide {
                                u.wide[2 * k] = [w.center.x, w.center.y, w.center.z, w.texel];
                                u.wide[2 * k + 1] = [w.size as f32, w.depth, 0.0, 0.0];
                            }
                        }
                    }
                }
            }
            u.count = [n as u32, 0, 0, 0];

            queue.write_buffer(&self.sun_map_uniform, 0, bytemuck::bytes_of(&u));
            queue.write_buffer(&self.sun_tiles_buf, 0, bytemuck::cast_slice(&plan.tiles[..n]));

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

        // 3. O.10 Copy previous near+fine map into the fade half after tracing this frame's tiles.
        if let Some((from_slot, to_slot)) = plan.fade_copy {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.sun_maps[from_slot],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.sun_maps[to_slot],
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: SUN_NEAR_WIDTH, y: 0, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: SUN_NEAR_WIDTH, height: SUN_MAP_SIZE, depth_or_array_layers: 1 },
            );
        }
    }

    /// Plan fine + coarse 3D toroidal sky/torch light grids & sunlight bounce (updates `GpuParams`
    /// and grid uniforms BEFORE the single per-frame `param_buf` upload).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_light_grids(
        &mut self,
        queue: &wgpu::Queue,
        params: &mut GpuParams,
        tree_lod: &RenderTreeLod,
        eye_m: [f64; 3],
        torches: &[ScenePointLight],
        frame: u32,
        light_grid_on: bool,
        bounce_gain: f32,
        spread_passes: u32,
        coarse_every: u32,
        dirty_boxes: &[[f32; 6]],
    ) -> LightGridPlan {
        let mut plan = LightGridPlan::default();
        // (the scene's share of the sunlight thrown back by the ground)
        let bounce_gain = bounce_gain * self.light.bounce;
        params.extras[2] *= self.light.bounce;
        if !light_grid_on || tree_lod.terrain.is_none() {
            params.sky_grid_lo = [0.0; 4];
            params.coarse_lo = [0.0; 4];
            return plan;
        }

        let sun = Vec3::new(params.sun_dir[0], params.sun_dir[1], params.sun_dir[2]).normalize_or_zero();
        let mut torch_sig = torches.len() as u64;
        for t in torches {
            torch_sig = torch_sig.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (t.position[0].to_bits() ^ t.position[1].to_bits() ^ t.position[2].to_bits() ^ (t.radius.to_bits() as u64))
                ^ (u64::from(t.color[0].to_bits() ^ t.color[1].to_bits().rotate_left(11) ^ t.color[2].to_bits().rotate_left(22)) << 7);
        }
        let env_changed = sun.dot(self.last_grid_sun) < 0.9999
            || torch_sig != self.last_torch_sig;
        if env_changed {
            self.fine_grid.settle_frames = 0;
            self.coarse_grid.settle_frames = 0;
            self.last_grid_sun = sun;
            self.last_torch_sig = torch_sig;
        }

        let (eye_iv, eye_fv, corner_roots, root_size) = tree_lod.terrain_eye_voxels(eye_m);
        let origin_m = tree_lod.terrain.as_ref().map_or([0.0; 3], |rt| rt.origin);
        let sky_decay = 0.02f32;
        let torch_decay = 0.04f32;
        let torch_gain = 1.4f32;
        let reach_m = 0.16 / torch_decay;
        let coarse_step = coarse_every.max(1);

        // Plan coarse (k=1) then fine (k=0) so `coarse_grid` seeds newly entering `fine_grid` cells.
        for k in [1usize, 0usize] {
            let g = if k == 0 { &mut self.fine_grid } else { &mut self.coarse_grid };
            let dims = [g.dims[0] as i32, g.dims[1] as i32, g.dims[2] as i32];
            let cell = g.cell_voxels;
            let corner = [
                (corner_roots[0] * root_size) / cell,
                (corner_roots[1] * root_size) / cell,
                (corner_roots[2] * root_size) / cell,
            ];
            let base: [i32; 3] = std::array::from_fn(|i| grid_base(eye_iv[i], cell, corner[i], g.eye_at[i]));
            let wrap = [
                corner[0].rem_euclid(dims[0]),
                corner[1].rem_euclid(dims[1]),
                corner[2].rem_euclid(dims[2]),
            ];
            // (the last passes' window, counted from the tree's window now: its light goes on when the eye crosses into another root
            // cell. The oracle starts the grids again from dark there, `planner.ts`: every shadow and crown darker for a second)
            let last = g.last_base.map(|b| [b[0] - corner[0], b[1] - corner[1], b[2] - corner[2]]);
            let moved_window = last != Some(base);
            // Reset settling only if a newly refined/edited terrain node actually overlaps this
            // grid's world-space AABB (distant horizon refinement 200 m away leaves the fine grid calm).
            let mut box_overlaps = false;
            if !dirty_boxes.is_empty() && !moved_window {
                let cell_m = cell as f64 * 0.01;
                let gx0 = (origin_m[0] + (corner[0] + base[0]) as f64 * cell_m) as f32;
                let gy0 = (origin_m[1] + (corner[1] + base[1]) as f64 * cell_m) as f32;
                let gz0 = (origin_m[2] + (corner[2] + base[2]) as f64 * cell_m) as f32;
                let gx1 = gx0 + (dims[0] as f64 * cell_m) as f32;
                let gy1 = gy0 + (dims[1] as f64 * cell_m) as f32 + 24.0; // include column walk above top
                let gz1 = gz0 + (dims[2] as f64 * cell_m) as f32;
                // Fine grid reads tree level 4 (`2.56 m` bricks); coarse grid reads level 5 (`5.12 m` bricks,
                // `sky_grid.wgsl:1014` `level = k - 2 = 5`). Sub-level LOD refinement (`L0..L3` for fine,
                // `L0..L4` for coarse) leaves grid inputs bit-identical, so skip resetting settle_frames.
                let min_grid_ext = if k == 0 { 2.5 } else { 5.0 };
                for b in dirty_boxes {
                    let max_ext = (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2]);
                    if max_ext < min_grid_ext {
                        continue;
                    }
                    if b[3] > gx0 && b[0] < gx1 && b[4] > gy0 && b[1] < gy1 && b[5] > gz0 && b[2] < gz1 {
                        box_overlaps = true;
                        break;
                    }
                }
            }
            if moved_window || box_overlaps {
                g.settle_frames = 0;
            }

            // Always publish active grid window coordinates into `GpuParams`!
            if k == 0 {
                params.sky_grid_lo = [base[0] as f32, base[1] as f32, base[2] as f32, 4.0 * torch_gain];
                params.rainbow[3] = torch_tint(torches);
                params.sky_grid_info = [dims[0] as f32, dims[1] as f32, dims[2] as f32, 0.6]; // gridAo = 0.6
                params.sky_grid_wrap = [wrap[0] as f32, wrap[1] as f32, wrap[2] as f32, torch_decay];
            } else {
                let active_base = if g.settle_frames >= GRID_SETTLE_FRAMES
                    || (coarse_step > 1 && g.settle_frames >= 4 && !frame.is_multiple_of(coarse_step))
                {
                    last.unwrap_or(base)
                } else {
                    base
                };
                params.coarse_lo = [active_base[0] as f32, active_base[1] as f32, active_base[2] as f32, 2.0];
                params.coarse_info = [dims[0] as f32, dims[1] as f32, dims[2] as f32, cell as f32];
                params.coarse_wrap = [wrap[0] as f32, wrap[1] as f32, wrap[2] as f32, 0.1]; // lightGridFarFloor = 0.1
            }

            let should_run = if g.settle_frames >= GRID_SETTLE_FRAMES {
                false
            } else if k == 1 {
                last.is_none() || g.settle_frames < 4 || frame.is_multiple_of(coarse_step)
            } else {
                true
            };
            // (once it is lit, one image in two, the fine grid and the coarse one in turn: a walk brings new matter at every image, and both at each took
            // 2 ms of it. Their windows moved, at once)
            let should_run = should_run && (moved_window || g.passes < 2 * GRID_SETTLE_FRAMES || frame as usize % 2 == k);
            if !should_run {
                continue;
            }

            let prev = last.map_or([0; 4], |b| [b[0], b[1], b[2], 1]);
            g.last_base = Some([base[0] + corner[0], base[1] + corner[1], base[2] + corner[2]]);
            g.settle_frames = g.settle_frames.saturating_add(1);
            g.passes = g.passes.saturating_add(1);

            // Clear previous torch emit voxels and write current torches only if torches exist or existed.
            if !g.emit_lit.is_empty() || !torches.is_empty() {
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
                    let val = torch_emit(t, reach_m);
                    if val == 0 {
                        continue;
                    }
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
            }

            let bounce_on = k == 0 && bounce_gain > 0.0;
            let u = GridPassUniform {
                lo: [base[0], base[1], base[2], g.level],
                dims: [dims[0], dims[1], dims[2], if (g.passes & 3) == 0 || prev[3] == 0 { 1 } else { 0 }],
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

            if k == 1 {
                plan.run_coarse = true;
            } else {
                plan.run_fine = true;
                plan.fine_passes = spread_passes.max(1);
                if bounce_on {
                    let half = [g.dims[0] >> 1, g.dims[1] >> 1, g.dims[2] >> 1];
                    let blo = [base[0] >> 1, base[1] >> 1, base[2] >> 1];
                    // (in absolute cells too, the tree's window a whole number of them)
                    let at = [corner[0] >> 1, corner[1] >> 1, corner[2] >> 1];
                    let bprev = g.bounce_lo.map_or([0; 4], |p| [p[0] - at[0], p[1] - at[1], p[2] - at[2], 1]);
                    g.bounce_lo = Some([blo[0] + at[0], blo[1] + at[1], blo[2] + at[2]]);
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
                    plan.run_bounce = true;
                }
            }
        }

        plan
    }

    /// Encode coarse-then-fine toroidal light grids and sunlight bounce using cached bind groups.
    pub fn encode_light_grids(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ray_group: &wgpu::BindGroup,
        plan: &LightGridPlan,
        timer: &mut PassTimer,
    ) {
        for (k, should_run, passes, bounce_on, label) in [
            (1usize, plan.run_coarse, 1u32, false, "light-grid-coarse"),
            (0usize, plan.run_fine, plan.fine_passes, plan.run_bounce, "light-grid-fine"),
        ] {
            if !should_run {
                continue;
            }
            let g = if k == 0 { &mut self.fine_grid } else { &mut self.coarse_grid };
            if bounce_on {
                encoder.clear_buffer(&g.seeds_buf, 0, None);
            }
            let ts = timer.compute_writes(label);
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: ts,
                });
                cp.set_bind_group(0, ray_group, &[]);
                cp.set_pipeline(&self.column_pipe);
                cp.set_bind_group(1, if g.at == 0 { &g.bg_ab } else { &g.bg_ba }, &[]);
                g.at ^= 1;
                cp.dispatch_workgroups(g.dims[0].div_ceil(8), g.dims[2].div_ceil(8), 1);

                cp.set_pipeline(&self.spread_pipe);
                for _ in 0..passes {
                    cp.set_bind_group(1, if g.at == 0 { &g.bg_ab } else { &g.bg_ba }, &[]);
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

            if bounce_on {
                let half = [g.dims[0] >> 1, g.dims[1] >> 1, g.dims[2] >> 1];
                let bts = timer.compute_writes("bounce");
                {
                    let mut bp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bounce"),
                        timestamp_writes: bts,
                    });
                    bp.set_pipeline(&self.bounce_pipe);
                    bp.set_bind_group(0, if g.bounce_at == 0 { &g.bounce_bg_ab } else { &g.bounce_bg_ba }, &[]);
                    bp.dispatch_workgroups(half[0] / 8, half[1] / 8, half[2] / 8);
                }
                let b_dst = if g.bounce_at == 0 { &g.bounce_b } else { &g.bounce_a };
                encoder.copy_texture_to_texture(
                    b_dst.as_image_copy(),
                    g.bounce_view.as_image_copy(),
                    wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: half[2] },
                );
                g.bounce_at ^= 1;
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
        ao_budget: usize,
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
                    let mask = tree_lod.normal_job_mask(j.node_id);
                    buf[o + 2] = mask as i32;
                    buf[o + 3] = (mask >> 32) as i32;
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
        let surface_cap = if ao_budget >= AO_JOBS_MAX {
            SURFACE_JOBS_MAX
        } else {
            128
        };
        if smooth_surface && !tree_lod.surface_rows.is_empty() {
            let rows: Vec<u32> = tree_lod
                .surface_rows
                .iter()
                .copied()
                .take(surface_cap)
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
        let ao_cap = ao_budget.min(AO_JOBS_MAX);
        if ao_cap > 0 && !tree_lod.ao_jobs.is_empty() {
            let jobs: Vec<BrickGpuJob> = tree_lod
                .ao_jobs
                .drain(..tree_lod.ao_jobs.len().min(ao_cap))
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
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.active_sun_near().create_view(&Default::default())) },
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
    Ok(device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    let col = device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-sky-grid-col"),
        layout: Some(&pl),
        module,
        entry_point: Some("column"),
        compilation_options: Default::default(),
        cache: None,
    });
    let spr = device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    Ok(device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    let nrm = device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-normals-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("normals"),
        compilation_options: Default::default(),
        cache: None,
    });
    let ao = device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    Ok(device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    Ok(device.render_program(&wgpu::RenderPipelineDescriptor {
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
    let march = device.compute_program(&wgpu::ComputePipelineDescriptor {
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
    let apply = device.render_program(&wgpu::RenderPipelineDescriptor {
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

#[cfg(test)]
mod grid_edges {
    use super::*;

    const RAY: &str = include_str!("../../../shaders/ray_phase42.wgsl");

    fn blend_code<'a>(src: &'a str, name: &str) -> &'a str {
        let start = src.find(&format!("fn {name}(")).unwrap();
        src[start..].split_once('}').unwrap().0.split_once('{').unwrap().1
    }

    /// Have naga evaluate the shader's own blend with constant inputs. No device or shader interpreter.
    fn weight(dims: [u32; 3], offset: [f32; 3], fade: f32) -> f32 {
        let [x, y, z] = offset;
        let [w, h, d] = dims;
        let expr = blend_code(RAY, "gridWeight").replace("let ", "const ").replace("return ", "const result: f32 = ");
        let code = format!(
            "const offset = vec3f({x:?}, {y:?}, {z:?}); const dims = vec3f({w}.0, {h}.0, {d}.0); const fade = {fade:?}; {expr}"
        );
        scalar(&code)
    }

    fn scalar(code: &str) -> f32 {
        let m = naga::front::wgsl::parse_str(code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
        let init = m.constants.iter().find(|(_, c)| c.name.as_deref() == Some("result")).unwrap().1.init;
        let naga::Expression::Literal(naga::Literal::F32(value)) = m.global_expressions[init] else {
            panic!("expected a constant blend weight");
        };
        value
    }

    fn sky(local: f32, visibility: f32, incidence: f32, elevation: f32) -> f32 {
        let expr = blend_code(RAY, "sunlitSky").replace("let ", "const ").replace("return ", "const result: f32 = ");
        scalar(&format!(
            "const local = {local:?}; const visibility = {visibility:?}; const incidence = {incidence:?}; const elevation = {elevation:?}; {expr}"
        ))
    }

    #[test]
    fn axial_sky_keeps_contact_and_softens_the_roof_edge_only_without_history() {
        let expr = blend_code(RAY, "lateralSky").replace("let ", "const ").replace("return ", "const result: f32 = ");
        let at = |travel: f32, vertical: f32| scalar(&format!("const travel = {travel:?}; const vertical = {vertical:?}; {expr}"));
        for src in [RAY, include_str!("../../../shaders/ray_phase42_toon.wgsl")] {
            assert_eq!(blend_code(src, "lateralSky"), blend_code(RAY, "lateralSky"));
            let branch = src.split_once("if (P.jitter.w > 1.5 && h.id >= 0 && h.id != TREE_ID) {").unwrap().1;
            let block = branch.split_once('}').unwrap().0;
            assert!(block.contains("hit.id != TREE_ID && P.skyGridLo.w <= 0.0 && nearAo < 0.0"));
            assert!(block.contains("skyVis = max(skyVis, lateralSky(h.t, abs(hit.n.y)))"));
        }
        for y in [0.0, 0.5, 1.0] {
            assert_eq!(at(0.0, y), 0.0);
            assert!(at(0.02, y) < 0.02);
            assert!((0.0..=1.0).contains(&at(5.0, y)));
        }
        assert!(at(3.0, 1.0) < 0.33);
        assert!(1.0 - at(3.0, 0.0) < 0.04);
        eprintln!("sky step at a 3 m overhang, side: 1 -> {:.5}, overhead: 1 -> {:.5}", 1.0 - at(3.0, 0.0), 1.0 - at(3.0, 1.0));
    }

    #[test]
    fn distant_sky_blends_gradually_and_preserves_a_closed_cavity() {
        let expr = blend_code(RAY, "distantSkyWeight").replace("let ", "const ").replace("return ", "const result: f32 = ");
        let sample = |radial: f32, sky: f32, edge: f32| {
            scalar(&format!("const radial = {radial:?}; const sky = {sky:?}; const edge = {edge:?}; {expr}"))
        };
        for src in [RAY, include_str!("../../../shaders/ray_phase42_toon.wgsl")] {
            assert_eq!(blend_code(src, "distantSkyWeight"), blend_code(RAY, "distantSkyWeight"));
            assert!(src.contains("let weight = distantSkyWeight(radial, c.x, c.z);"));
            assert!(src.contains("torch = c.y * c.z;"));
        }
        let mut peaks = [0.0_f32; 2];
        for axis in 0..2 {
            let half = COARSE_GRID_DIMS[axis] as f32 * 0.5 - 6.0;
            let mut last = [1.0; 2];
            for i in 0..=(half * 1.28 * 10.0).ceil() as usize {
                let cells = i as f32 * 0.1 / 1.28;
                let edge = ((half - cells) / 6.0).clamp(0.0, 1.0);
                let r = cells / half;
                assert_eq!(sample(r, 0.0, edge), edge);
                let now = [edge, sample(r, 0.3, edge)];
                assert!((0.0..=last[1] + 1e-6).contains(&now[1]));
                for j in 0..2 {
                    peaks[j] = peaks[j].max(last[j] - now[j]);
                }
                last = now;
            }
            assert_eq!(last[1], 0.0);
            eprintln!("peak window change over a 10 cm step on axis {axis}: {peaks:?}");
            assert!(peaks[1] < peaks[0] * if axis == 0 { 0.20 } else { 0.80 });
            peaks = [0.0; 2];
        }
        for sky in [0.0, 0.1, 0.5, 1.0] {
            assert_eq!(sample(0.0, sky, 1.0), 1.0);
            assert_eq!(sample(1.1, sky, 0.0), 0.0);
        }
    }

    #[test]
    fn one_clock_step_on_a_curved_surface_keeps_the_sky_continuous() {
        // With a fifth of the sky visible and an unobstructed sun, one clock step used to expose
        // the entire sky on the ground at dawn, then on successive normals of a curved surface.
        let change = |hour: f32, normal: Vec3| {
            let pair = [hour, hour + 0.01].map(|h| {
                let s = sky_at(Some(h), [0.0; 3], [0.0; 3], 1.0);
                let d = normal.dot(Vec3::from_array(s.light));
                let old = if d > 0.05 && s.elevation >= 0.1 { 1.0 } else { 0.2 };
                (old, sky(0.2, 1.0, d, s.elevation))
            });
            (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1)
        };
        let dawn = change(6.4, Vec3::Y);
        assert!(dawn.0 > 0.79 && (0.0..0.02).contains(&dawn.1));
        let mut crossings = 0;
        let mut peak = 0.0_f32;
        for i in 0..=120 {
            let a = (-30.0 + i as f32 * 0.05).to_radians();
            let (old, new) = change(8.0, Vec3::new(a.sin(), a.cos(), 0.0));
            crossings += usize::from(old > 0.79);
            peak = peak.max(new.abs());
        }
        eprintln!("sky change at dawn {dawn:?}, curved surface: {crossings} old switches, peak change {peak}");
        assert_eq!(crossings, 3);
        assert!((0.0..0.03).contains(&peak));
    }

    #[test]
    fn a_partial_shadow_blends_without_lighting_a_hidden_surface() {
        let toon = include_str!("../../../shaders/ray_phase42_toon.wgsl");
        for src in [RAY, toon] {
            assert_eq!(blend_code(src, "sunlitSky"), blend_code(RAY, "sunlitSky"));
            assert_eq!(src.matches("skyVis = sunlitSky(worldSky, sunVis, dot(hit.n, P.sunDir.xyz), P.sunColor.w)").count(), 2);
        }
        let at = |v| sky(0.2, v, 0.5, 0.7);
        assert_eq!(at(0.0), 0.2);
        assert_eq!(at(0.75), 0.2);
        assert_eq!(at(1.0), 1.0);
        assert!(at(1.0) - at(0.9999) < 1e-6);
        assert!((at(0.875) - 0.6).abs() < 1e-6);
        assert_eq!(sky(0.2, 1.0, -0.01, 0.7), 0.2);
        assert_eq!(sky(0.2, 1.0, 0.5, -0.01), 0.2);
        assert_eq!(sky(1.0, 0.8, 0.03, 0.09), 1.0);
    }

    #[test]
    fn a_fixed_surface_fades_through_a_vertical_window_change() {
        for (dims, cell_m, fade) in [(SKY_GRID_DIMS, 0.16_f32, 40.0_f32), (COARSE_GRID_DIMS, 1.28, 6.0)] {
            let half = dims[1] as f32 * 0.5;
            let mm = 0.001 / cell_m;
            // A fixed sample one cell above the old window's next bottom. Crossing an eight-cell
            // boundary in one millimetre used to remove its entire weight (six-cell fade).
            let old = |eye: f32| {
                let bottom = ((eye - half) / 8.0).floor() * 8.0;
                ((1.0 - bottom - 2.0) / 6.0).clamp(0.0, 1.0)
            };
            let pair = [half - mm * 0.5, half + mm * 0.5];
            assert_eq!(pair.map(old), [1.0, 0.0]);
            let at = |dy| weight(dims, [0.0, dy, 0.0], fade);
            assert_eq!(pair.map(|eye| at(1.0 - eye)), [0.0; 2]);

            // Move across the new snap at both sides of the eye, halfway through the blend.
            let middle = half - 6.0 - fade.min(12.0) * 0.5;
            for sign in [-1.0, 1.0] {
                let w = [middle - mm * 0.5, middle + mm * 0.5].map(|d| at(sign * d));
                let change = w[0] - w[1];
                assert!((w[0] + w[1] - 1.0).abs() < 1e-5 && change > 0.0 && change < 0.001);
                eprintln!("{cell_m} m cells, old jump 1 at {:.2} m, new change in 1 mm at half weight: {change:.6}", (half - 1.0) * cell_m);
            }
        }
    }

    #[test]
    fn the_filter_stays_inside_the_resident_window() {
        for (dims, cell) in [(SKY_GRID_DIMS, 16), (COARSE_GRID_DIMS, 128)] {
            for axis in 0..3 {
                let half = dims[axis] as i32 / 2;
                let bound = half - 6;
                for sign in [-1.0, 1.0] {
                    let mut edge = [0.0; 3];
                    edge[axis] = sign * bound as f32;
                    assert_eq!(weight(dims, edge, 6.0), 0.0);
                    edge[axis] -= sign;
                    assert!(weight(dims, edge, 6.0) > 0.0);
                }
                for corner in [-256, 0, 256] {
                    for eye in -8 * cell..=8 * cell {
                        let base = grid_base(eye, cell, corner, half);
                        assert_eq!((base + corner).rem_euclid(8), 0);
                        let offset = eye - (base + half) * cell;
                        assert!((-4 * cell..4 * cell).contains(&offset));
                        assert!((half - bound) * cell - offset.abs() >= 2 * cell);
                    }
                }
            }
        }
    }

    #[test]
    fn the_lighting_shaders_share_the_blend_and_validate() {
        for (name, code) in [
            ("ray_phase42", RAY),
            ("ray_phase42_toon", include_str!("../../../shaders/ray_phase42_toon.wgsl")),
            ("particle_light", include_str!("../../../shaders/particle_light.wgsl")),
        ] {
            // Worktrees may mix checkout line endings when testing a shader update.
            assert!(blend_code(code, "gridWeight").lines().eq(blend_code(RAY, "gridWeight").lines()), "{name}");
            assert_eq!(code.matches("let edge = gridWeight(").count(), 3);
            crate::shaders::ShaderLibrary::validate_wgsl(name, code).unwrap();
        }
    }
}

#[cfg(test)]
mod torch_tests {
    use super::*;

    fn lamp(color: [f32; 3]) -> ScenePointLight {
        ScenePointLight { position: [0.0; 3], color, radius: 3.2 }
    }

    /// A light gives the light grid as much as it lights: a lamp of the built-in matter or a strong one all, a faint one next to nothing.
    #[test]
    fn a_faint_light_gives_the_grid_next_to_nothing() {
        let reach = 0.16 / 0.04;
        let whole = torch_emit(&lamp([1.8, 1.5, 1.1]), reach);
        assert_eq!(whole, ((3.2f32 / reach).clamp(0.2, 1.0) * 255.0).round() as u8, "a lamp as before");
        assert_eq!(torch_emit(&lamp([0.2; 3]), reach), (whole as f32 * 0.4).round() as u8);
        assert!(torch_emit(&lamp([0.07; 3]), reach) < whole / 6);
        assert_eq!(torch_emit(&lamp([0.005; 3]), reach), 2);
        assert_eq!(torch_emit(&lamp([0.0; 3]), reach), 0);
    }

    /// Every shader that reads the grid's torches gives them their own colour, whatever the picture's style and whatever they light: the cartoon's, the plants', the grains' and
    /// the mist's had a fire's for all.
    #[test]
    fn every_shader_lights_with_the_lights_colour() {
        let mut read = 0;
        for f in std::fs::read_dir(crate::ShaderLibrary::default_dir()).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "wgsl")) {
            let text = std::fs::read_to_string(&f).unwrap();
            for line in text.lines().filter(|l| l.contains("vec3f(1.6, 1.1, 0.55)")) {
                assert!(line.contains("P.rainbow.w <= 0.0"), "{}: {line}", f.display());
                read += 1;
            }
        }
        assert!(read >= 5, "{read} shaders");
    }

    /// The grid's torches are a fire's colour for a lamp's and a fire's lights, the lights' own for any other: a blue lamp lights blue.
    #[test]
    fn the_grid_lights_with_its_lights_colour() {
        assert_eq!(torch_tint(&[]), 0.0);
        assert_eq!(torch_tint(&[lamp([1.8, 1.5, 1.1])]), 0.0, "a lamp");
        assert_eq!(torch_tint(&[lamp([1.0, 0.6, 0.3]), lamp([2.0, 1.6, 1.0])]), 0.0, "fires and lamps");
        let c = torch_tint(&[lamp([0.1, 0.2, 1.0])]) as u32;
        let tint = [c & 255, (c >> 8) & 255, c >> 16].map(|b| b as f32 * 2.0 / 255.0);
        assert!(tint[2] > 1.55 && tint[0] < 0.2 && tint[1] < 0.35, "blue: {tint:?}");
        let c = torch_tint(&[lamp([0.005; 3])]) as u32;
        assert_eq!([c & 255, (c >> 8) & 255, c >> 16], [204; 3], "white, however faint (its strength is in the grid)");
    }
}
