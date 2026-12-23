//! Phase 18 water passes (`renderer.ts` water pass): the image copied, then under the water (the eye below the sea),
//! the lava (opaque, writing its depth), the sea (rings of quads around the eye, cut by its map) and the shallow water's
//! columns (`water.wgsl`, 30 vertices an instance), each pixel seeing what is behind it through the water it crosses.
//!
//! The pass knows nothing of the simulation: it takes the instances of the water and lava tiles (`WATER_FLOATS` floats a
//! column, 256 columns a tile, packed by `tp-physics::ShallowWater::build_tile_instances`) and the sea's map.

use rustc_hash::FxHashMap;
use tp_scene::light::WaterLook;

use crate::programs::Programs;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::timer::PassTimer;

/// Floats per water/lava column instance (`shallow.ts:WATER_FLOATS`), the physics' own; with the water's current drawn, `FLOW_FLOATS`: then its
/// velocity at the four corners, half floats.
pub const WATER_FLOATS: usize = tp_physics::WATER_FLOATS;
pub const FLOW_FLOATS: usize = tp_physics::FLOW_FLOATS;
/// Floats per standing river segment (`tp_world::StandingRivers::segments`).
pub const RIVER_FLOATS: usize = 12;
const RIVER_VERTEX: usize = RIVER_FLOATS + 2;

/// Half a decimetre allows for rounding at a shared water line.
const JOINT_LEVEL: f32 = 0.05;

/// Keep the public input unchanged. The two private floats carry a neighbour's
/// signed grade or, for an unpaired end, whether it touches still water.
/// Do this once per upload. Most lakes lie outside each end's elevation range.
fn river_vertices(
    segments: &[[f32; RIVER_FLOATS]],
    sea: Option<f64>,
    over_sea: impl Fn(f64, f64) -> bool,
) -> Vec<[f32; RIVER_VERTEX]> {
    let mut strips: Vec<_> = segments.iter().filter(|s| s[7] < 0.0).collect();
    strips.sort_unstable_by(|a, b| a[2].total_cmp(&b[2]));
    let still = |x: f32, z: f32, y: f32| {
        let marine = sea.is_some_and(|level| (level - y as f64).abs() <= JOINT_LEVEL as f64
            && over_sea(x as f64, z as f64));
        let lo = strips.partition_point(|s| s[2] < y - JOINT_LEVEL);
        let calm = marine || strips[lo..].iter().take_while(|s| s[2] <= y + JOINT_LEVEL)
            .any(|s| (s[1] - z).abs() <= s[3] && (s[0]..=s[4]).contains(&x));
        if calm { 1.0 } else { 0.0 }
    };
    let grade = |s: &[f32; RIVER_FLOATS]| {
        (s[2] - s[6]) / (s[4] - s[0]).hypot(s[5] - s[1]).max(1e-3)
    };
    segments.iter().enumerate().map(|(i, s)| {
        let mut v = [0.0; RIVER_VERTEX];
        v[..RIVER_FLOATS].copy_from_slice(s);
        if s[7] >= 0.0 {
            let prev = i.checked_sub(1).and_then(|j| segments.get(j))
                .filter(|p| p[7] >= 0.0 && p[4..7] == s[0..3] && s[8..10] != [0.0; 2]);
            let next = segments.get(i + 1)
                .filter(|p| p[7] >= 0.0 && p[0..3] == s[4..7] && s[10..12] != [0.0; 2]);
            v[12] = if s[8..10] == [0.0; 2] { still(s[0], s[1], s[2]) } else { grade(prev.unwrap_or(s)) };
            v[13] = if s[10..12] == [0.0; 2] { still(s[4], s[5], s[6]) } else { grade(next.unwrap_or(s)) };
        }
        v
    }).collect()
}

/// Floats of one tile's instances.
pub const TILE_FLOATS: usize = 256 * WATER_FLOATS;
/// The sea's rings of `64 × 64` quads around the eye (`renderer.ts:SEA_RINGS`): 819 m; from there to the horizon, the four sides of
/// `sea.wgsl:seaFar` (the port's), when the fog ends further.
const SEA_RINGS: u32 = 8;
const SEA_FAR_M: f32 = 800.0;
/// `struct View` of the water shaders: a matrix, `now`, `mask`, `shore`, 3 + 6 `vec4f`; the sea's: `farSea`, `swell`; the columns': `current`;
/// the waters' colours, 9 `vec4f` from [`LOOK_AT`] on.
const VIEW_FLOATS: usize = LOOK_AT + 36;
const LOOK_AT: usize = 76;
/// `struct Wakes`: count, 64 rings, 24 hull rows, 3 600 foot words (`renderer.ts:4806`).
const WAKES_BYTES: u64 = 16 + 16 * 64 + 16 * 24 + 16 * 3600;
/// The rings drawn at once (`WAKES`), the hulls cut out of the water (`HULLS`), a hull's footprint's cells a side (`HULL_SIDE`).
pub const WAKES: usize = 64;
pub const HULLS: usize = 8;
pub const HULL_SIDE: usize = 60;
/// Where the hulls' footprints start in the wakes' buffer.
const FOOT_AT: u64 = 16 + 16 * WAKES as u64 + 48 * HULLS as u64;

/// A rigid body in the solver, for the wakes (`renderer.ts:wakes`: a body across the water's level leaves rings and foam, and its hull
/// is cut out of the water).
pub struct WakeBody<'a> {
    /// What tells it from the others from frame to frame.
    pub key: u64,
    /// Its world box (m).
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Its local origin (m), rotation (x, y, z, w) and volume (its dims, its matter).
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub volume: &'a tp_voxel::SparseVolume,
    /// Its volume's revision: its footprint is read again when it changes.
    pub revision: u64,
}

/// What the wakes keep from frame to frame (`renderer.ts:wakeList`, `wakeSeen`, `hullFeet`, `hullSlots`).
#[derive(Default)]
struct WakeState {
    /// The rings: x, z, when (s), strength.
    list: Vec<f64>,
    /// Each body's centre, the time it was seen, when it last made a ring.
    seen: rustc_hash::FxHashMap<u64, ([f64; 3], f64, f64)>,
    /// Each body's footprint and the revision it was read for.
    feet: rustc_hash::FxHashMap<u64, (u64, std::sync::Arc<Vec<u8>>)>,
    /// The footprint each slot holds, all of them as written.
    slots: [Option<(u64, u64)>; HULLS],
    bytes: Vec<u8>,
    dirty: bool,
}
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The sea's map for the shader (`sea.ts:SeaMap`): the reached cells grown by one (255) and the distance to the shore.
pub struct SeaMapData<'a> {
    pub level: f64,
    pub x0: f64,
    pub z0: f64,
    pub cell: f64,
    pub nx: u32,
    pub nz: u32,
    pub mask: &'a [u8],
    pub shore: &'a [f32],
}

/// The instances of one layer (water or lava): a slot of 256 instances per tile, in one vertex buffer, `floats` each (12, or 16 with the
/// water's current: as its tiles come).
struct InstanceLayer {
    label: &'static str,
    buf: Option<wgpu::Buffer>,
    slots: FxHashMap<(i32, i32), u32>,
    count: u32,
    floats: usize,
}

impl InstanceLayer {
    fn new(label: &'static str) -> Self {
        Self { label, buf: None, slots: FxHashMap::default(), count: 0, floats: WATER_FLOATS }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.count = 0;
        self.buf = None;
    }

    /// Write tiles' instances, each into its slot (a new tile: the next slot; the buffer grown: the old contents copied).
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, tiles: &[((i32, i32), Box<[f32]>)]) {
        // (tiles of another size: the layer begins again with theirs; the water's current turned on once, at `play_water`, which sends them all)
        if let Some(floats) = tiles.first().map(|(_, d)| d.len() / 256).filter(|&f| f != self.floats && (f == WATER_FLOATS || f == FLOW_FLOATS)) {
            self.clear();
            self.floats = floats;
        }
        let tile_floats = 256 * self.floats;
        for (key, _) in tiles {
            if !self.slots.contains_key(key) {
                self.slots.insert(*key, self.count);
                self.count += 1;
            }
        }
        let need = self.count as u64 * (tile_floats * 4) as u64;
        let have = self.buf.as_ref().map_or(0, |b| b.size());
        if need > have {
            let size = (need * 2).max(1 << 20);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if let Some(old) = self.buf.take() {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-water-grow") });
                enc.copy_buffer_to_buffer(&old, 0, &buf, 0, Some(old.size()));
                queue.submit(Some(enc.finish()));
            }
            self.buf = Some(buf);
        }
        let buf = self.buf.as_ref().unwrap();
        for (key, data) in tiles {
            let slot = self.slots[key] as u64;
            if data.len() == tile_floats {
                queue.write_buffer(buf, slot * (tile_floats * 4) as u64, bytemuck::cast_slice(&data[..]));
            }
        }
    }
}

/// The water passes' GPU state.
pub struct WaterPassGpu {
    layout: wgpu::BindGroupLayout,
    sea_layout: wgpu::BindGroupLayout,
    basin_layout: wgpu::BindGroupLayout,
    basin_pipe: wgpu::RenderPipeline,
    /// The lakes as basins and the caves' water (`WaterSurface.basins`), drawn after the sea.
    pub basins: crate::basins::BasinPage,
    water_pipe: wgpu::RenderPipeline,
    /// The same with its current drawn (`vs_flow`: the corners' velocities read): the other's vertices read none of it.
    flow_pipe: wgpu::RenderPipeline,
    lava_pipe: wgpu::RenderPipeline,
    sea_pipe: wgpu::RenderPipeline,
    under_pipe: wgpu::RenderPipeline,
    view_buf: wgpu::Buffer,
    wakes_buf: wgpu::Buffer,
    no_veil: wgpu::Texture,
    linear: wgpu::Sampler,
    sea_mask: Option<wgpu::Texture>,
    sea_shore: Option<wgpu::Texture>,
    sea: Option<[f64; 4]>,
    /// The sea's mask on the CPU (`nx`, `nz`, cells): whether the eye may be over the sea.
    sea_cpu: (u32, u32, Vec<u8>),
    /// The sea past its map (`set_far_sea`): its corner x, z and cell (m), its cells a side, its mask.
    far_cpu: Option<([f64; 3], u32, Vec<u8>)>,
    far_mask: Option<wgpu::Texture>,
    water: InstanceLayer,
    lava: InstanceLayer,
    /// The eye's depth under the water (m), 0 over it (`renderer.ts:underwater`).
    pub under: f32,
    /// World terrain surface height and sea wave offset at the eye supplied by the caller (`sync_water`);
    /// when `None`, the renderer falls back to its own terrain generator height and zero wave.
    pub eye_surface: Option<(Option<f64>, f64)>,
    wakes: WakeState,
    /// The standing rivers' segments (`set_rivers`) and their count.
    river_pipe: wgpu::RenderPipeline,
    rivers: Option<(wgpu::Buffer, u32)>,
    eye_fresh: Option<f64>,
    surface_wind: Option<SurfaceWind>,
    /// The port's far water: the sea to the horizon, the rivers kept bright far away (the oracle's look without).
    pub far: bool,
    /// The swell changing slowly over the sea (the port's, `sea.wgsl:swellFields`): as the physics' waves are
    /// (`ShallowWater::varied_swell`), so what floats rides the waves drawn.
    pub varied_swell: bool,
    /// The water's Manning coefficient (the world's, `ShallowConfig::manning`): how fast the rivers drawn run (`water.wgsl`).
    pub manning: f32,
    /// The water's current drawn (the port's, `water.wgsl`): streaks along the columns' own velocities, longer and brighter where it runs
    /// fast, its ripples carried by it; still water calm. Off: the columns' ripples carried down their slope at Manning's speed, as before.
    pub flow: bool,
    /// The colour of the scene's waters (`VoxelRenderer::set_scene_look`).
    pub look: WaterLook,
}

impl WaterPassGpu {
    pub(crate) fn follow_wind(&mut self, weather: Option<&mut tp_scene::weather::Weather>, t: f64) {
        self.surface_wind = Some(SurfaceWind::at(weather, t));
    }

    pub fn new(device: &wgpu::Device, shaders: &mut ShaderLibrary) -> Result<Self, RenderError> {
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vf,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let texture = |binding: u32, filterable: bool, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let head = [
            uniform(0),
            uniform(1),
            texture(2, false, wgpu::ShaderStages::FRAGMENT),
            uniform(6),
            // (the curtains of the clouds' pass, and their filter: session 94)
            texture(7, true, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-water-layout"), entries: &head });
        let mut sea_entries = head.to_vec();
        sea_entries.push(texture(3, true, wgpu::ShaderStages::FRAGMENT));
        sea_entries.push(texture(4, false, vf));
        sea_entries.push(texture(5, true, wgpu::ShaderStages::FRAGMENT));
        let sea_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-sea-layout"), entries: &sea_entries });
        // (the basins: their columns' bits and grounds read by the fragment, their levels by the vertex)
        let storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut basin_entries = head.to_vec();
        basin_entries.push(storage(3, wgpu::ShaderStages::FRAGMENT));
        basin_entries.push(storage(4, wgpu::ShaderStages::FRAGMENT));
        basin_entries.push(storage(5, wgpu::ShaderStages::VERTEX));
        let basin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-basin-layout"), entries: &basin_entries });

        let instances = [wgpu::VertexBufferLayout {
            array_stride: (WATER_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
            ],
        }];
        // (with the water's current: 16 floats, its corners' velocities after them)
        let flow_instances = [wgpu::VertexBufferLayout {
            array_stride: (FLOW_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 48, shader_location: 3 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 56, shader_location: 4 },
            ],
        }];
        // (a standing river's segment and its neighbouring gradients)
        let rivers = [wgpu::VertexBufferLayout {
            array_stride: (RIVER_VERTEX * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 48, shader_location: 3 },
            ],
        }];
        // (written opaque: it reads the image behind it; the image's alpha, the distance the TAA reads, kept)
        let depth = |write: bool, compare: wgpu::CompareFunction| wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let le = wgpu::CompareFunction::LessEqual;
        let always = wgpu::CompareFunction::Always;
        let water_pipe = build(device, shaders, "water", ["vs", "fs"], &layout, &instances, depth(false, le))?;
        let flow_pipe = build(device, shaders, "water", ["vs_flow", "fs"], &layout, &flow_instances, depth(false, le))?;
        let river_pipe = build(device, shaders, "water", ["vs_river", "fs_river"], &layout, &rivers, depth(false, always))?;
        let lava_pipe = build(device, shaders, "lava", ["vs", "fs"], &layout, &instances, depth(true, le))?;
        let sea_pipe = build(device, shaders, "sea", ["vs", "fs"], &sea_layout, &[], depth(false, le))?;
        let under_pipe = build(device, shaders, "under", ["vs", "fs"], &layout, &[], depth(false, always))?;
        let basin_instances = [wgpu::VertexBufferLayout {
            array_stride: (crate::basins::BASIN_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 }],
        }];
        let basin_pipe = build(device, shaders, "basin", ["vs", "fs"], &basin_layout, &basin_instances, depth(false, le))?;

        let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-water-view"),
            size: (VIEW_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (no wakes nor hulls yet: a count of 0)
        let wakes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-water-wakes"),
            size: WAKES_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let no_veil = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-no-curtains"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tp-water-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            layout,
            sea_layout,
            basin_layout,
            basin_pipe,
            basins: Default::default(),
            water_pipe,
            flow_pipe,
            lava_pipe,
            sea_pipe,
            under_pipe,
            view_buf,
            wakes_buf,
            no_veil,
            linear,
            sea_mask: None,
            sea_shore: None,
            sea: None,
            sea_cpu: (0, 0, Vec::new()),
            far_cpu: None,
            far_mask: None,
            water: InstanceLayer::new("tp-water-instances"),
            lava: InstanceLayer::new("tp-lava-instances"),
            under: 0.0,
            eye_surface: None,
            wakes: WakeState { bytes: vec![0; 2 * HULL_SIDE * HULL_SIDE * HULLS], ..Default::default() },
            river_pipe,
            rivers: None,
            eye_fresh: None,
            surface_wind: None,
            far: true,
            varied_swell: false,
            manning: 0.035,
            flow: false,
            look: WaterLook::default(),
        })
    }

    /// Forget the scene's water (a new scene loaded).
    pub fn clear(&mut self) {
        self.water.clear();
        self.lava.clear();
        self.basins.clear();
        (self.rivers, self.eye_fresh, self.surface_wind) = (None, None, None);
        self.sea = None;
        self.sea_mask = None;
        self.sea_shore = None;
        self.far_cpu = None;
        self.far_mask = None;
        self.under = 0.0;
        self.eye_surface = None;
        self.wakes = WakeState { bytes: vec![0; 2 * HULL_SIDE * HULL_SIDE * HULLS], dirty: true, ..Default::default() };
    }

    /// Inject a transient wake ring (e.g. character footstep/plunge, explosion in water) before [`Self::set_wakes`].
    pub fn add_wake(&mut self, x: f64, z: f64, now: f64, strength: f64) {
        if strength > 0.0 && x.is_finite() && z.is_finite() && now.is_finite() {
            self.wakes.list.extend_from_slice(&[x, z, now, strength.min(0.35)]);
        }
    }

    /// The wakes of the frame (`renderer.ts:wakes`, phase 18): a rigid body across the water's level (`level_at`: the sea's where
    /// the sea is, else the shallow water's) leaves a ring and foam where it is every 0.12 s while it moves (stronger when faster and
    /// larger), and one when it falls in; the last `WAKES` of them, 6 s at most, go to the water's shaders; its hull too (`HULLS` at
    /// most: its footprint, `hull_foot`, read once per revision: no water drawn in it). `now`: the water's clock (s). Rendered: the
    /// bursts of drops of the bodies that fell in (`renderer.ts:splash`'s arguments: x, the water's level, z, drops, up, out).
    pub fn set_wakes(
        &mut self,
        queue: &wgpu::Queue,
        bodies: &[WakeBody<'_>],
        level_at: &dyn Fn(f64, f64) -> Option<f64>,
        now: f64,
    ) -> Vec<[f64; 6]> {
        let mut falls = Vec::new();
        let st = &mut self.wakes;
        let mut hulls: Vec<f32> = Vec::new();
        st.seen.retain(|k, _| bodies.iter().any(|b| b.key == *k));
        st.feet.retain(|k, _| bodies.iter().any(|b| b.key == *k));
        for b in bodies {
            let at = [(b.lo[0] + b.hi[0]) / 2.0, (b.lo[1] + b.hi[1]) / 2.0, (b.lo[2] + b.hi[2]) / 2.0];
            let seen = st.seen.get(&b.key).copied();
            let level = level_at(at[0], at[2]).unwrap_or(f64::NAN);
            let mut made = seen.map_or(f64::NEG_INFINITY, |s| s.2);
            if let Some((s_at, s_time, _)) = seen {
                if now > s_time && b.lo[1] < level + 0.05 && b.hi[1] > level - 0.3 {
                    let dt = now - s_time;
                    let speed = tp_math::hypot2(at[0] - s_at[0], at[2] - s_at[2]) / dt;
                    let vy = (at[1] - s_at[1]) / dt;
                    let size = (b.hi[0] - b.lo[0]).max(b.hi[2] - b.lo[2]);
                    let fall = vy < -1.2 && now - made > 0.5;
                    if hulls.len() < 12 * HULLS {
                        // (its footprint in its slot, sent again only when the slots' bodies or volumes changed)
                        let slot = hulls.len() / 12;
                        let foot = match st.feet.get(&b.key) {
                            Some((rev, f)) if *rev == b.revision => f.clone(),
                            _ => {
                                let (low, spill) = tp_voxel::hull_foot(b.volume, HULL_SIDE, true);
                                let mut f = low;
                                f.extend_from_slice(&spill);
                                let f = std::sync::Arc::new(f);
                                st.feet.insert(b.key, (b.revision, f.clone()));
                                f
                            }
                        };
                        if st.slots[slot] != Some((b.key, b.revision)) {
                            st.slots[slot] = Some((b.key, b.revision));
                            let n = 2 * HULL_SIDE * HULL_SIDE;
                            st.bytes[slot * n..(slot + 1) * n].copy_from_slice(&foot);
                            st.dirty = true;
                        }
                        let d = b.volume.dims;
                        hulls.extend_from_slice(&[
                            b.position[0] as f32,
                            b.position[1] as f32,
                            b.position[2] as f32,
                            0.0,
                            b.rotation[0] as f32,
                            b.rotation[1] as f32,
                            b.rotation[2] as f32,
                            b.rotation[3] as f32,
                            d.x as f32 * 0.01,
                            d.y as f32 * 0.01,
                            d.z as f32 * 0.01,
                            0.0,
                        ]);
                    }
                    if fall || (now - made >= 0.12 && speed > 0.15) {
                        let strength = if fall { (0.03 * -vy * size).min(0.15) } else { (0.012 * speed * size.sqrt()).min(0.05) };
                        st.list.extend_from_slice(&[at[0], at[2], now, strength]);
                        // Fast vehicles/hulls skimming water throw live foam spray alongside their wake rings.
                        if !fall && speed > 1.8 && size >= 0.7 {
                            let drops = (5.0 * speed * size.sqrt()).clamp(6.0, 36.0);
                            let up = (0.7 + 0.35 * speed).min(3.5);
                            let out = (0.6 + 0.25 * speed).min(2.6);
                            falls.push([at[0], level + 0.03, at[2], drops, up, out]);
                        }
                        made = now;
                    }
                    // (falling in: a burst of drops, by its speed and size)
                    if fall {
                        falls.push([at[0], level, at[2], (60.0 * -vy * size + 0.5).floor().min(400.0), (0.8 * -vy).min(5.0), (0.5 * -vy).min(3.0)]);
                    }
                }
            }
            if seen.is_none_or(|s| now != s.1) {
                st.seen.insert(b.key, (at, now, made));
            }
        }
        let mut drop = 0;
        while drop < st.list.len()
            && (st.list.len() - drop > 4 * WAKES || st.list[drop + 2] < now - 6.0 || st.list[drop + 2] > now)
        {
            drop += 4;
        }
        st.list.drain(..drop);
        let mut data = vec![0u8; FOOT_AT as usize];
        data[0..4].copy_from_slice(&((st.list.len() / 4) as u32).to_le_bytes());
        data[4..8].copy_from_slice(&((hulls.len() / 12) as u32).to_le_bytes());
        for (i, v) in st.list.iter().enumerate() {
            data[16 + 4 * i..20 + 4 * i].copy_from_slice(&(*v as f32).to_le_bytes());
        }
        let at = 16 + 16 * WAKES;
        for (i, v) in hulls.iter().enumerate() {
            data[at + 4 * i..at + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(&self.wakes_buf, 0, &data);
        if st.dirty {
            st.dirty = false;
            queue.write_buffer(&self.wakes_buf, FOOT_AT, &st.bytes);
        }
        falls
    }

    /// The sea: its level and its map (`None`: no sea).
    pub fn set_sea(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, map: Option<SeaMapData<'_>>) {
        let Some(m) = map else {
            self.sea = None;
            return;
        };
        let size = wgpu::Extent3d { width: m.nx.max(1), height: m.nz.max(1), depth_or_array_layers: 1 };
        let mk = |label: &str, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mask = mk("tp-sea-mask", wgpu::TextureFormat::R8Unorm);
        let shore = mk("tp-sea-shore", wgpu::TextureFormat::R32Float);
        let layout = |bpp: u32| wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(m.nx * bpp), rows_per_image: Some(m.nz) };
        queue.write_texture(mask.as_image_copy(), m.mask, layout(1), size);
        queue.write_texture(shore.as_image_copy(), bytemuck::cast_slice(m.shore), layout(4), size);
        self.sea_mask = Some(mask);
        self.sea_shore = Some(shore);
        self.sea = Some([m.level, m.x0, m.z0, m.cell]);
        self.sea_cpu = (m.nx, m.nz, m.mask.to_vec());
    }

    /// Where the sea is past its map (`tp_physics::SeaMap::far`: its corner x, z and cell, m; its cells a side; 255 where it is).
    pub fn set_far_sea(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, far: Option<([f64; 3], u32, &[u8])>) {
        self.far_cpu = far.map(|(at, n, mask)| (at, n, mask.to_vec()));
        self.far_mask = far.map(|(_, n, mask)| {
            let size = wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 };
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tp-sea-far"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(t.as_image_copy(), mask, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n), rows_per_image: Some(n) }, size);
            t
        });
    }

    /// Whether world point `(x, z)` may be the sea's (`sea.ts:near`: its cell or one beside it reached; beyond the map, its nearest
    /// edge cell's, as the sea is drawn).
    pub fn eye_over_sea(&self, x: f64, z: f64) -> bool {
        let Some([_, x0, z0, cell]) = self.sea else {
            return false;
        };
        let (nx, nz, ref mask) = self.sea_cpu;
        if nx == 0 || nz == 0 {
            return false;
        }
        // (beyond the map: the far one's, else its nearest edge cell, as the sea is drawn: `seaHere`)
        if let Some(([fx, fz, c], n, far)) = self.far_cpu.as_ref().filter(|_| x < x0 || z < z0 || x >= x0 + nx as f64 * cell || z >= z0 + nz as f64 * cell) {
            let at = |v: f64, o: f64| ((v - o) / c).floor().clamp(0.0, (n - 1) as f64) as usize;
            return far[at(x, *fx) + *n as usize * at(z, *fz)] == 255;
        }
        let u = ((x - x0) / cell).floor().clamp(0.0, (nx - 1) as f64);
        let w = ((z - z0) / cell).floor().clamp(0.0, (nz - 1) as f64);
        mask[u as usize + nx as usize * w as usize] == 255
    }

    /// The water's (or lava's) tiles to draw again.
    pub fn upload_tiles(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lava: bool, tiles: &[((i32, i32), Box<[f32]>)]) {
        if tiles.is_empty() {
            return;
        }
        let layer = if lava { &mut self.lava } else { &mut self.water };
        layer.upload(device, queue, tiles);
    }

    /// The standing rivers (none: an empty list): a segment each, in world metres: x, z, its water's level and half its width, the other
    /// end's x, z, level and 0, then the directions of the segments before and after it (`tp_world::StandingRivers::segments`).
    pub fn set_rivers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, segments: &[[f32; RIVER_FLOATS]]) {
        self.rivers = (!segments.is_empty()).then(|| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tp-rivers"),
                size: (segments.len() * RIVER_VERTEX * 4) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let vertices = river_vertices(segments, self.sea_level(), |x, z| self.eye_over_sea(x, z));
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(&vertices));
            (buf, segments.len() as u32)
        });
    }

    /// Whether anything is to be drawn.
    pub fn active(&self) -> bool {
        self.rivers.is_some()
            || self.sea.is_some() || self.water.count > 0 || self.lava.count > 0 || self.basins.slots > 0
    }

    /// The sea's map: its level, corner x, z and cell (m), its cells along x and z, 255 where the sea is or is beside.
    pub(crate) fn sea_cells(&self) -> Option<([f64; 4], u32, u32, &[u8])> {
        self.sea.map(|s| (s, self.sea_cpu.0, self.sea_cpu.1, self.sea_cpu.2.as_slice()))
    }

    /// The sea's level, if there is one.
    pub fn sea_level(&self) -> Option<f64> {
        self.sea.map(|s| s[0])
    }

    /// Provide the world's terrain surface height (m) and sea wave offset (m) at the camera eye for [`Self::underwater`].
    pub fn set_eye_surface(&mut self, terrain_surface_y: Option<f64>, sea_wave_m: f64) {
        self.eye_surface = Some((terrain_surface_y, sea_wave_m));
    }

    /// The level of the river or the lake standing over the eye, if there is one over the ground there ([`Self::underwater`]).
    pub fn set_eye_fresh(&mut self, level: Option<f64>) {
        self.eye_fresh = level;
    }

    /// Eye depth under water in metres (`renderer.ts:underwater`, `:7092-7109`): sea (above the terrain top, so dry caves under
    /// the seabed stay dry), else shallow water, basin, or flooded cave pocket (`BasinPage::level_over_world`).
    pub fn underwater(&self, eye: [f64; 3], terrain_surface_y: Option<f64>, sea_wave_m: f64) -> f32 {
        if let Some(sea_level) = self.sea_level() {
            if self.eye_over_sea(eye[0], eye[2]) {
                let level = sea_level + sea_wave_m;
                let top = terrain_surface_y.unwrap_or(f64::NEG_INFINITY);
                if eye[1] < level && eye[1] > top {
                    return (level - eye[1]) as f32;
                }
            }
        }
        if let Some(level) = self.basins.level_over_world(eye[0], eye[1], eye[2]) {
            if eye[1] < level {
                return (level - eye[1]) as f32;
            }
        }
        let top = terrain_surface_y.unwrap_or(f64::NEG_INFINITY);
        self.eye_fresh.filter(|&l| eye[1] < l && eye[1] > top).map_or(0.0, |l| (l - eye[1]) as f32)
    }

    /// Encode the water pass over the scene image (`scene_tex`, its copy read through the water), its light cache
    /// attachment kept and the rays' depth tested (and written by the lava).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params_buf: &wgpu::Buffer,
        scene_tex: &wgpu::Texture,
        scene_copy_tex: &wgpu::Texture,
        light_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        camera: ViewCamera,
        time_s: f64,
        veil: Option<&wgpu::Texture>,
        timer: &mut PassTimer,
    ) {
        if !self.active() {
            return;
        }
        // Projection with depth 0 near … 1 far as the rays write it (`P.depthNear`, `P.depthFar`), without the eye's
        // translation: the shaders project the point less the eye (session 70).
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
        let mut data = [0.0f32; VIEW_FLOATS];
        for col in 0..4 {
            for row in 0..4 {
                data[col * 4 + row] = rows[row][col];
            }
        }
        let ticks = time_s * 60.0;
        data[16] = (ticks % 1.0e6) as f32;
        data[17] = (self.water.count * 256) as f32;
        data[18] = self.sea.map_or(0.0, |s| s[0]) as f32;
        data[19] = self.under;
        if let Some(s) = self.sea {
            data[20] = s[1] as f32;
            data[21] = s[2] as f32;
            data[22] = s[3] as f32;
            data[23] = 1.0;
            data[24] = s[1] as f32;
            data[25] = s[2] as f32;
            data[26] = s[3] as f32;
            data[27] = 1.0;
        }
        water_clock(&mut data, time_s, self.surface_wind.take().unwrap_or_else(|| SurfaceWind::at(None, time_s)));
        // (`V.drift[5].w`: the rivers kept bright far away)
        data[63] = if self.far { 1.0 } else { 0.0 };
        if let Some(([x, z, c], ..)) = self.far_cpu.as_ref().filter(|_| self.far) {
            data[64..68].copy_from_slice(&[*x as f32, *z as f32, *c as f32, 1.0]);
        }
        data[68] = if self.varied_swell { 1.0 } else { 0.0 };
        data[69] = self.manning.max(0.01);
        // (its current drawn as the water's tiles have it: 16 floats a column)
        data[72] = if self.flow && self.water.floats == FLOW_FLOATS { 1.0 } else { 0.0 };
        data[LOOK_AT..].copy_from_slice(&look_floats(&self.look));
        queue.write_buffer(&self.view_buf, 0, bytemuck::cast_slice(&data));
        // (the basins' tiles written when new or changed, their levels every frame)
        self.basins.upload(device, queue);

        encoder.copy_texture_to_texture(scene_tex.as_image_copy(), scene_copy_tex.as_image_copy(), scene_tex.size());
        let scene_view = scene_tex.create_view(&Default::default());
        let light_view = light_tex.create_view(&Default::default());
        let copy_view = scene_copy_tex.create_view(&Default::default());
        // (the clouds' curtains of this frame, laid over the water; none: rgb 0, alpha 1)
        let veil_view = veil.unwrap_or(&self.no_veil).create_view(&Default::default());
        let head = |extra: Vec<wgpu::BindGroupEntry<'_>>, layout: &wgpu::BindGroupLayout| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&copy_view) },
                wgpu::BindGroupEntry { binding: 6, resource: self.wakes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&veil_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.linear) },
            ];
            entries.extend(extra);
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tp-water-bg"), layout, entries: &entries })
        };
        let group = head(Vec::new(), &self.layout);
        let sea_views = self.sea.and(self.sea_mask.as_ref().zip(self.sea_shore.as_ref())).map(|(m, s)| {
            (m.create_view(&Default::default()), s.create_view(&Default::default()), self.far_mask.as_ref().unwrap_or(m).create_view(&Default::default()))
        });
        let sea_group = sea_views.as_ref().map(|(m, s, far)| {
            head(
                vec![
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(m) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(s) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(far) },
                ],
                &self.sea_layout,
            )
        });
        let basin_group = self.basins.gpu.as_ref().filter(|_| self.basins.slots > 0).map(|b| {
            (
                head(
                    vec![
                        wgpu::BindGroupEntry { binding: 3, resource: b.masks.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: b.grounds.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: b.levels.as_entire_binding() },
                    ],
                    &self.basin_layout,
                ),
                &b.instances,
            )
        });

        let ts = timer.render_writes("water");
        let mut wp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &light_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // (under the water first: it reads the image without the lava and writes every pixel)
        if self.under > 0.0 {
            wp.set_pipeline(&self.under_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.draw(0..3, 0..1);
        }
        if let (Some(buf), true) = (self.lava.buf.as_ref(), self.lava.count > 0) {
            wp.set_pipeline(&self.lava_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..30, 0..self.lava.count * 256);
        }
        if let Some(ref g) = sea_group {
            wp.set_pipeline(&self.sea_pipe);
            wp.set_bind_group(0, g, &[]);
            // (to the horizon where the fog lets it be seen that far; none: past the far plane, 4 more instances)
            wp.draw(0..6, 0..SEA_RINGS * 4096 + if self.far && far > SEA_FAR_M { 4 } else { 0 });
        }
        if let Some((ref buf, n)) = self.rivers {
            wp.set_pipeline(&self.river_pipe);
            wp.set_bind_group(0, &group, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..18, 0..n);
        }
        if let Some((ref g, buf)) = basin_group {
            wp.set_pipeline(&self.basin_pipe);
            wp.set_bind_group(0, g, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..6, 0..self.basins.slots);
        }
        if let (Some(buf), true) = (self.water.buf.as_ref(), self.water.count > 0) {
            wp.set_pipeline(if self.water.floats == FLOW_FLOATS { &self.flow_pipe } else { &self.water_pipe });
            wp.set_bind_group(0, &group, &[]);
            wp.set_vertex_buffer(0, buf.slice(..));
            wp.draw(0..30, 0..self.water.count * 256);
        }
    }

    /// Fill the 1×1 "no curtains" texture (rgb 0, alpha 1: nothing over the water).
    pub fn init(&self, queue: &wgpu::Queue) {
        queue.write_texture(
            self.no_veil.as_image_copy(),
            &[0, 0, 0, 255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
    }
}

/// The camera as the water's projection needs it (`P.fov` the tangent of half the vertical field of view).
#[derive(Debug, Clone, Copy)]
pub struct ViewCamera {
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

/// The waters' colours as `struct View` holds them, from `absorb` to `crestOwn`.
fn look_floats(l: &WaterLook) -> [f32; 36] {
    let rows = [
        l.absorption,
        l.color,
        l.silt,
        l.river_down,
        l.river_color,
        l.under_absorption,
        l.under_dimming,
        l.under_color,
        l.crest_color,
    ];
    let mut o: [f32; 36] = std::array::from_fn(|i| if i % 4 < 3 { rows[i / 4][i % 4] } else { 0.0 });
    o[3] = l.foam;
    o
}

/// Integrated drift keeps distant points stationary under a camera move. Changing
/// the wind changes a wave's speed without rotating a whole sheet around the origin.
#[derive(Clone, Copy)]
struct SurfaceWind {
    travel: [f64; 2],
    speed: f32,
    gust: f32,
}

impl SurfaceWind {
    fn at(weather: Option<&mut tp_scene::weather::Weather>, t: f64) -> Self {
        use tp_scene::weather::{SEA_WIND, WeatherDefaults};
        let Some(w) = weather else {
            return Self { travel: [t * SEA_WIND.cos(), t * SEA_WIND.sin()], speed: 0.0, gust: 0.0 };
        };
        let wind = w.state(t);
        let d = w.drift(t);
        let down = [w.prevailing().cos(), w.prevailing().sin()];
        // Gravity waves keep moving in a lull. The reference wind is the one
        // producing unit swell. Use the same drift integral as the weather.
        Self {
            travel: [0, 1].map(|i| 0.62 * t * down[i] + 0.38 * d[i] / WeatherDefaults::SEA_SPEED),
            speed: (wind.wind / WeatherDefaults::SEA_SPEED).clamp(0.0, 2.5) as f32,
            gust: (wind.gust * (wind.wind / 3.0).clamp(0.0, 1.0)).clamp(0.0, 1.0) as f32,
        }
    }
}

/// The twelve gravity wave phases and the optical bands' motion in double precision.
fn water_clock(data: &mut [f32; VIEW_FLOATS], t: f64, wind: SurfaceWind) {
    use std::f64::consts::{PI, TAU};
    for i in 0..12 {
        let l = 14.0 / 1.31f64.powi(i as i32);
        let w = (9.81 * TAU / l).sqrt();
        let a = w * t;
        data[28 + i] = (a - TAU * (a / TAU).floor()) as f32;
    }
    let at = 40;
    let wrap = |v: f64| v - 1e4 * (v / 1e4).floor();
    let turn = |v: f64| v - 2.0 * PI * (v / (2.0 * PI)).floor();
    // Each noise domain rotates by the same angle as its drift. Their velocities
    // in world space agree even as a different octave comes into view.
    let mut w = wind.travel;
    data[73] = wind.speed;
    data[74] = wind.gust;
    let mut f = 1.7f64;
    let far_wrap = |v: f64| v - 1e5 * (v / 1e5).floor();
    for o in 0..3 {
        let run = (9.81 * f / TAU).sqrt();
        let a = at + 4 * o;
        let drift = [w[0], w[1], 0.52 * w[0] - 0.66 * w[1], 0.52 * w[1] + 0.66 * w[0]];
        // Keep small negative drifts near zero to preserve fine motion in f32.
        data[a..a + 4].copy_from_slice(&drift.map(|x| ((-x * run) % 1e5) as f32));
        w = [0.8 * w[0] - 0.6 * w[1], 0.6 * w[0] + 0.8 * w[1]];
        f *= 2.3;
    }
    let d = [t * 0.21, t * 0.13, -t * 0.37, t * 0.29, t * 3.5, t * 6.0, t * 0.04, t * 0.025, -t * 0.07, t * 0.05];
    for (k, v) in d.iter().enumerate() {
        data[at + 12 + k] = wrap(*v) as f32;
    }
    data[at + 22] = turn(t * 1.7) as f32;
    data[at + 23] = 0.0;
    // (`V.swell.zw`: how far the sea's finer fields have travelled with its waves, 2 and 1 m/s; tp_physics::sea_wave_varied the same)
    data[70] = far_wrap(2.0 * t) as f32;
    data[71] = far_wrap(t) as f32;
}

fn build(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    name: &str,
    entries: [&str; 2],
    layout: &wgpu::BindGroupLayout,
    buffers: &[wgpu::VertexBufferLayout<'_>],
    depth: wgpu::DepthStencilState,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let module = shaders.load(device, name)?;
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let opaque_keep_alpha = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    Ok(device.render_program(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        vertex: wgpu::VertexState { module, entry_point: Some(entries[0]), buffers, compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entries[1]),
            targets: &[
                Some(wgpu::ColorTargetState { format: HDR, blend: Some(opaque_keep_alpha), write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::empty() }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(depth),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEA: &str = include_str!("../../../shaders/sea.wgsl");

    /// Evaluate the exact shader expressions with constant input, without a GPU.
    fn scalar(name: &str, inputs: &str) -> f32 {
        shader_scalar(SEA, name, inputs)
    }

    fn shader_scalar(shader: &str, name: &str, inputs: &str) -> f32 {
        let start = shader.find(&format!("fn {name}(")).unwrap();
        let body = shader[start..].split_once('{').unwrap().1.split_once('}').unwrap().0;
        let code = format!("{} {}", inputs, body.replace("let ", "const ").replace("return ", "const result: f32 = "));
        let module = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        let init = module.constants.iter().find(|(_, c)| c.name.as_deref() == Some("result")).unwrap().1.init;
        let naga::Expression::Literal(naga::Literal::F32(value)) = module.global_expressions[init] else {
            panic!("expected a constant scalar");
        };
        value
    }

    #[test]
    fn shallow_refraction_keeps_the_incoming_phase_and_the_roller_faces_the_swell() {
        let path = |d: f32| scalar("shoalPath", &format!("const d = {d:?};"));
        let slope = |d: f32| scalar("shoalSlope", &format!("const d = {d:?};"));
        for d in [6.0, 10.0, 30.0, 60.0, 90.0, 150.0] {
            assert_eq!(path(d), 0.0);
            assert_eq!(slope(d), 0.0);
        }
        for d in [0.25, 1.0, 3.0, 5.75] {
            let measured = (path(d + 0.01) - path(d - 0.01)) / 0.02;
            assert!((slope(d) - measured).abs() < 1e-5);
            assert!((-0.10..0.0).contains(&measured));
        }
        let exposure = |x: f32, z: f32, c: f32, s: f32| {
            scalar("rollerIncidence", &format!("const gradient = vec2f({x:?}, {z:?}); const turn = vec2f({c:?}, {s:?});"))
        };
        assert!(exposure(-1.0, 0.0, 1.0, 0.0) > 0.95);
        assert!(exposure(1.0, 0.0, 1.0, 0.0) < 0.0);
        assert!(exposure(0.0, -1.0, 0.0, 1.0) > 0.95);
        assert!(exposure(0.0, 1.0, 0.0, 1.0) < 0.0);
        // The four displaced heights keep the offshore clock's sign.
        assert_eq!(SEA.matches(" * path").count(), 4);
        assert_eq!(SEA.matches(" * bend)").count(), 4);
        assert_eq!(SEA.matches(" - V.waves[0]").count(), 4);
        assert!(SEA.contains("let oracleMix = select(1.0 - smoothstep(30.0, 90.0, shore.x), 0.0, varied);"));
    }

    #[test]
    fn the_breaking_crest_goes_with_the_swell_on_either_bank_even_after_clock_wrap() {
        let mut view = [0.0; VIEW_FLOATS];
        let mut prior = None;
        for i in 0..=24 {
            let t = i as f64 / 12.0;
            water_clock(&mut view, t, SurfaceWind::at(None, t));
            let clock = view[32];
            let phase = |d: f32| scalar("rollerPhase", &format!(
                "const against = {d:?}; const clock = {clock:?};"
            ));
            let p = phase(3.0);
            let k = phase(4.0) - p;
            if let Some(prev) = prior {
                let delta = (p - prev + std::f32::consts::TAU) % std::f32::consts::TAU;
                // (metres along the swell in a twelfth of a second)
                let travel = delta / k;
                assert!((0.1..0.3).contains(&travel), "{travel}");
            }
            prior = Some(p);
        }
        // (its phase told along the swell, never by the distance to land: two banks as far from the water had one crest each, going apart from the middle)
        assert!(SEA.contains("let phase = rollerPhase(-dot(heading, p) + ") && !SEA.contains("rollerPhase(shore.x"));
        assert!(SEA.contains("let exposed = smoothstep(0.1, 0.7, rollerIncidence(shore.yz, P.seaWind.xy));") && SEA.contains("amount *= openToSwell(p, heading);"));
    }

    #[test]
    fn finite_crests_keep_vertex_heights_and_filter_grazing_stripes() {
        let span = |a: f32, b: f32, c: f32| scalar("crestFoot", &format!(
            "const a2 = {:?}; const b2 = {:?}; const c = {c:?};", a * a, b * b - a * a
        ));
        // The vertex path uses a square spacing. The same 12 heights reach it.
        for spacing in [0.2, 0.6, 1.8, 3.5] {
            for c in [0.0, 0.55, 1.0] {
                assert!((span(spacing, spacing, c) - spacing).abs() < 1e-5);
            }
        }
        // A 40 cm pixel reaching 16 m along the view used to leave a 14 m wave
        // fully resolved at right angles, long after all the others disappeared.
        let cross = span(0.4, 16.0, 0.0);
        eprintln!("grazing transverse footprint before=0.4 after={cross:.4} m");
        assert!(cross > 3.5);
        assert!((span(0.4, 16.0, 1.0) - 16.0).abs() < 1e-5);
        assert_eq!(SEA.matches("crestFoot(a2, b2, c)").count(), 12);
    }

    #[test]
    fn distant_sea_filters_both_pixel_axes_without_dimming_the_near_surface() {
        let span = |width: f32, sine: f32, filtered: f32| {
            let across = scalar("wavePixel", &format!("const width = {width:?}; const filtered = {filtered:?};"));
            scalar("facetSpan", &format!(
                "const foot = vec2f({across:?}, {:?}); const filtered = {filtered:?};", across / sine.max(0.025)
            ))
        };
        let transmitted = |span: f32, frequency: f32| {
            let t = ((span * frequency - 0.19) / 0.28).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        assert!(SEA.contains("smoothstep(60.0, 160.0, d) * smoothstep(0.07, 0.26, width)"));
        assert!(SEA.contains("seaWave(p, vec4f(sp, sp, 1.0, 0.0), shoreAt(p))"));
        assert!(SEA.contains("seaFacets(i.world.xz, foot, gain, w, filtered)"));
        for sine in [0.025, 0.2, 0.5, 1.0] {
            let width = 0.1;
            let near = span(width, sine, 0.0);
            let before = 0.7 * width * (0.9 + 0.1 / (sine * sine)).sqrt();
            assert!((near - before).abs() < 1e-6);
            let mut last = near;
            for step in 1..=16 {
                let current = span(width, sine, step as f32 / 16.0);
                assert!(current >= last);
                last = current;
            }
        }
        // Centre rays, 70 degree vertical field of view, 720 lines. The two
        // noise derivatives must not sparkle in the solar lobe below a pixel.
        for (height, angle, frequency) in [(300.0, 18.0_f32, 0.127), (300.0, 50.0, 0.443), (700.0, 50.0, 0.127)] {
            let sine = angle.to_radians().sin();
            let width = height / sine * 2.0 * 35.0_f32.to_radians().tan() / 720.0;
            let a = transmitted(span(width, sine, 0.0), frequency);
            let b = transmitted(span(width, sine, 1.0), frequency);
            eprintln!("height={height} pitch={angle} width={width:.3} band={frequency} slope={a:.3}->{b:.3}");
            assert!(a > 0.75 && b < 0.15);
            let lost = scalar("lostPower", &format!("const f = {b:?};"));
            assert!((b * b + lost - 1.0).abs() < 1e-6);
        }
        assert!(transmitted(span(0.75, 0.8, 1.0), 0.127) > 0.95);
    }

    #[test]
    fn oblique_groups_use_only_unresolved_slope_variance() {
        let group = |filtered: f32, grazing: f32, visible: f32, resolved: f32| scalar("seaGroup", &format!(
            "const filtered = {filtered:?}; const grazing = {grazing:?}; const visible = {visible:?}; const resolved = {resolved:?};"
        ));
        assert_eq!(group(0.0, 1.0, 1.0, 0.0), 0.0);
        assert_eq!(group(1.0, 0.0, 1.0, 0.0), 0.0);
        assert_eq!(group(1.0, 1.0, 0.0, 0.0), 0.0);
        assert_eq!(group(1.0, 1.0, 1.0, 1.0), 0.0);
        assert!(SEA.contains("lostPower(a) - group * group + lostPower(b)"));
        for step in 0..=16 {
            let a = step as f32 / 16.0;
            let resolved = group(1.0, 1.0, 1.0, a);
            let lost = scalar("lostPower", &format!("const f = {a:?};")) - resolved * resolved;
            assert!(lost >= 0.0 && resolved <= 0.65);
            assert!((a * a + resolved * resolved + lost - 1.0).abs() < 1e-6);
        }
        let sine = 18.0_f32.to_radians().sin();
        for height in [300.0, 700.0, 1200.0] {
            let across = height / sine * 2.0 * 35.0_f32.to_radians().tan() / 720.0;
            let span = scalar("facetSpan", &format!(
                "const foot = vec2f({across:?}, {:?}); const filtered = 1.0;", across / sine
            ));
            let t = ((span * 0.020 - 0.19) / 0.28).clamp(0.0, 1.0);
            let g = group(1.0, 1.0, 1.0 - t * t * (3.0 - 2.0 * t), 0.0);
            eprintln!("height={height} pitch=18 span={span:.3} oblique group={g:.3}");
            if height == 1200.0 {
                assert_eq!(g, 0.0);
            } else {
                assert!(g > 0.2 && across / sine * 0.020 < 0.3);
            }
        }
    }

    #[test]
    fn fading_waves_preserve_the_solar_lobes_variance() {
        let mut old_dip = 0.0f32;
        let mut error = 0.0f32;
        for i in 0..=32 {
            let f = i as f32 / 32.0;
            let lost = scalar("lostPower", &format!("const f = {f:?};"));
            old_dip = old_dip.max(1.0 - (f * f + 1.0 - f));
            error = error.max((1.0 - (f * f + lost)).abs());
        }
        eprintln!("peak variance error before={old_dip:.4} after={error:.4}");
        assert_eq!(old_dip, 0.25);
        assert!(error < 1e-6);
        let bands: Vec<f32> = SEA.lines().filter_map(|line| {
            let (_, e) = line.split_once("lostPower(f) * g * g * ")?;
            e.trim_end_matches(';').parse().ok()
        }).collect();
        assert_eq!(bands.len(), 12);
        assert!((bands.iter().sum::<f32>() - 0.016251).abs() < 1e-6);
    }

    #[test]
    fn all_ripple_scales_follow_the_integrated_weather_in_world_space() {
        use tp_scene::weather::Weather;
        let t = 10.0;
        let clock = |dir: f64, speed: f64| {
            let doc = serde_json::json!({"sea":0.45,"wind":speed,"windDir":dir,"gust":0.3});
            let mut weather = Weather::from_value(Some(&doc), 42);
            let mut view = [0.0; VIEW_FLOATS];
            water_clock(&mut view, t, SurfaceWind::at(Some(&mut weather), t));
            view
        };
        let still = clock(0.0, 0.0);
        let east = clock(0.0, 8.0);
        let north = clock(std::f64::consts::FRAC_PI_2, 8.0);
        assert_eq!(&east[28..40], &north[28..40]);
        assert_eq!(&still[28..40], &north[28..40]);
        assert_eq!((still[73], still[74], east[73]), (0.0, 0.0, 1.0));
        assert!(east[74] > 0.0);
        let mut axis = [1.0f32, 0.0];
        for i in [40, 44, 48] {
            assert!(east[i].hypot(east[i + 1]) > still[i].hypot(still[i + 1]));
            assert!((east[i] * axis[1] - east[i + 1] * axis[0]).abs() < 1e-4);
            assert!(east[i] * axis[0] + east[i + 1] * axis[1] < 0.0);
            for j in [i, i + 2] {
                assert!((east[j] - north[j + 1]).abs() < 1e-4);
                assert!((east[j + 1] + north[j]).abs() < 1e-4);
            }
            axis = [0.8 * axis[0] - 0.6 * axis[1], 0.6 * axis[0] + 0.8 * axis[1]];
        }
    }

    #[test]
    fn neighbouring_reaches_share_grade_and_speed_and_fade_into_still_water() {
        let data = [
            [0., 0., 3., 1., 10., 0., 2., 1., 0., 0., 0., 1.],
            [10., 0., 2., 1., 10., 8., 2., 1., 1., 0., 0., 0.],
            [10., 8., 2., 1., 12., 8., 2., -1., 0., 0., 0., 0.],
        ];
        let v = river_vertices(&data, None, |_, _| false);
        assert_eq!(&v[0][12..], &[0.0, 0.0]);
        assert_eq!(&v[1][12..], &[0.1, 1.0]);
        assert_eq!(&v[2][12..], &[0.0, 0.0]);
        for (row, old) in v.iter().zip(data) { assert_eq!(row[..12], old); }
        let shader = include_str!("../../../shaders/water.wgsl");
        let speed = |g: f32| shader_scalar(shader, "channelSpeed", &format!("const grade = {g:?}f; const manning = 0.04f;"));
        let a = 0.5 * (speed(0.1) + speed(v[0][13]));
        let b = 0.5 * (speed(v[1][12]) + speed(0.0));
        assert_eq!(a, b);
        assert!((a - 1.65).abs() < 1e-5);
        assert_eq!(speed(-0.1), -3.0);
        let fade = |x: f32| shader_scalar(shader, "channelBlend", &format!("const along = {x:?}f; const reach = 2f;"));
        assert_eq!([0., 1., 2., 3.].map(fade), [0., 0.5, 1., 1.]);
        assert!(shader.contains("let river = clamp(-crest, 0.0, 1.0);"));
        assert!(shader.contains("mix(V.absorb.xyz, V.riverDown.xyz, river)"));
    }

    #[test]
    fn free_inland_ends_keep_river_colour_even_over_a_sea_mask() {
        let data = [
            [0., 0., 32., 2., 12., 0., 30., 2., 0., 0., 0., 0.],
            [12., -12., 30., 4., 12., 12., 30., 4., 0., 0., 0., 0.],
            [10., 0., 20., 2., 14., 0., 20., -1., 0., 0., 0., 0.],
            [0., 1., 0., 1., 12., 1., 0., 1., 0., 0., 0., 0.],
        ];
        let v = river_vertices(&data, Some(0.), |x, _| x > 0.);
        assert_eq!(&v[0][12..], &[0., 0.], "tributary over a lower lake");
        assert_eq!(&v[1][12..], &[0., 0.], "inland main channel");
        assert_eq!(&v[3][12..], &[0., 1.], "only the wet end at sea level");
        let shader = include_str!("../../../shaders/water.wgsl");
        let silt = |linked: bool, speed: f32, blend: f32| shader_scalar(shader, "channelSilt",
            &format!("const linked = {linked}; const endpointSpeed = {speed:?}f; const blend = {blend:?}f;"));
        for x in [0., 0.5, 1.] {
            assert_eq!(silt(false, 0.3, x), 1.);
            assert_eq!(silt(false, -0.3, x), 1.);
            assert_eq!(silt(true, 0., x), 1.);
            assert_eq!(silt(false, 0., x), x);
        }
    }

    #[test]
    fn surface_optics_are_shared_across_the_five_passes() {
        fn optics(src: &str) -> &str {
            let start = src.find("fn lostPower(").unwrap();
            let end = src.find("  o.color = vec4f(curtained(atmosphere(mix(water, white, foam)").unwrap();
            &src[start..end]
        }
        for name in ["water", "basin", "lava", "under"] {
            let code = std::fs::read_to_string(ShaderLibrary::default_dir().join(format!("{name}.wgsl"))).unwrap();
            assert!(optics(&code).lines().eq(optics(SEA).lines()), "optical code drift in {name}");
        }
    }

    /// The five water shaders read one buffer: a member at another place in one of them, and its lakes or its dives take the far sea's corner for
    /// their colour.
    #[test]
    fn the_water_shaders_read_the_waters_colours_where_they_are_written() {
        for name in ["sea", "water", "basin", "lava", "under"] {
            let code = std::fs::read_to_string(ShaderLibrary::default_dir().join(format!("{name}.wgsl"))).unwrap();
            let module = ShaderLibrary::validate_wgsl(name, &code).unwrap_or_else(|e| panic!("{name}.wgsl: {e}"));
            let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("View")).expect("struct View");
            let naga::TypeInner::Struct { ref members, span } = ty.inner else { panic!("View is a struct") };
            assert_eq!(span as usize, VIEW_FLOATS * 4, "{name}.wgsl's View");
            let at = |m: &str| members.iter().find(|x| x.name.as_deref() == Some(m)).unwrap_or_else(|| panic!("{name}.wgsl: {m}")).offset as usize / 4;
            let rows = ["absorb", "own", "silt", "riverDown", "riverOwn", "underAbsorb", "underDim", "underOwn", "crestOwn"];
            assert_eq!(rows.map(at), std::array::from_fn(|i| LOOK_AT + 4 * i), "{name}.wgsl");
            assert_eq!((at("now"), at("farSea"), at("swell"), at("current")), (16, 64, 68, 72), "{name}.wgsl");
        }
    }

    /// A scene that asks for nothing: the numbers the shaders had in their code.
    #[test]
    fn the_engines_own_waters_are_the_shaders_of_before() {
        let want: [[f32; 3]; 9] = [
            [0.42, 0.12, 0.09],
            [0.015, 0.075, 0.09],
            [1.3, 1.1, 1.2],
            [0.42, 0.12, 0.09],
            [0.03, 0.07, 0.055],
            [0.48, 0.18, 0.15],
            [0.21, 0.06, 0.045],
            [0.02, 0.09, 0.11],
            [0.02, 0.12, 0.1],
        ];
        let got = look_floats(&WaterLook::default());
        for (k, row) in want.iter().enumerate() {
            assert_eq!(got[4 * k..4 * k + 4], [row[0], row[1], row[2], 0.0]);
        }
    }
}
