//! High-level `wgpu 29` voxel renderer orchestrating the complete Phase 42 frame graph:
//!
//! 1. **Brick auxiliary passes**: GPU normals, smooth surface plane fit, contact AO (`lighting.rs`)
//! 2. **Shadow cascades**: 2-cascade sun shadow maps (`sun_map_far.wgsl`)
//! 3. **3D light grids**: toroidal fine (`160×96×160`) + coarse (`128×40×128`) sky/torch propagation
//!    (`sky_grid.wgsl`) + half-resolution sunlight color bounce (`bounce.wgsl`)
//! 4. **Beams**: `8×8` tile empty-space acceleration (`beam.wgsl`)
//! 5. **Primary visibility**: `8×8` compute tile raytracer (`view_tile_compute.wgsl`) + `Depth32Float`
//!    depth copy (`view_depth.wgsl`)
//! 6. **Phase 42.2/42.3 surface tiles**: baked `512×512` seamless PBR triplanar/hex/splat pass (`tiles.wgsl`)
//! 7. **Shading & lighting rays**: full Phase 42 shading + SSCS contact shadows (`ray_phase42.wgsl`)
//! 8. **Phase 42.4 grass tufts & 42.6 foliage fronds**: GPU-culled indirect-drawn alpha-cutout overlays
//! 9. **Volumetric sunlight**: half-resolution sun-shaft march + bilateral depth-aware composite (`volume.wgsl`)
//! 10. **Post-processing**: TAA / SMAA / FXAA -> auto-exposure -> 6-level HDR bloom -> Neutral/AgX/Shoulder
//!     tonemapping + exact sRGB encoding (`post.rs`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use glam::DVec3;
use tp_scene::{
    ColorBlendSpec, GrassSpec, LoadedScene, SmoothSpec, SplatLook, SplatSpec, build_scene_objects,
};
use tp_voxel::{Palette, SparseVolume};

#[path = "canopy_mask.rs"]
mod canopy_mask;

use crate::programs::Programs;
use crate::atlas::BrickAtlas;
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::hot_reload::ReloadEvent;
use crate::lighting::LightingSystem;
use crate::objects::{SceneObjectsGpu, ScenePointLight, Stamped};
use crate::params::{
    GPU_PARAMS_HEAD_BYTES, GPU_PARAMS_SIZE, GpuParams, LAYER_WORDS, MIX_WORDS, pack_blend_groups,
    pack_layer_tables,
};
use crate::post::{AaMode, PostPipeline, PostSettings};
use crate::shaders::ShaderLibrary;
use crate::blades::{BladeLook, BladesPassGpu};
use crate::effects::{BoltsPassGpu, EffectsPassGpu};
use crate::styles::{OutlinePassGpu, PaintPassGpu};
use crate::particles::ParticlePassGpu;
use crate::shadow_rays::TilePass;
use crate::skins::{SkinCamera, SkinOptions, SkinsGpu};
use crate::surfaces::{FoliagePassGpu, SurfaceTilesGpu, TuftsPassGpu};
use crate::timer::{FrameTimings, PassTimer};
use crate::tree_lod::{DEFAULT_DETAIL_RAD, RenderTreeLod, TerrainRuntime, WarmFrustum};
use crate::clouds::{CloudPassGpu, CloudSettings};
use crate::precip::PrecipPassGpu;
use crate::water::{ViewCamera, WaterPassGpu};
use crate::weather_frame::{WeatherFrame, WeatherFrameState, WeatherOptions, weather_frame};

/// Halton radical inverse in base `b` for TAA subpixel jitter.
#[inline]
fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let bf = base as f32;
    while idx > 0 {
        f /= bf;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

/// First-person / free-fly camera state in double-precision world metres.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: [f64; 3],
    /// Horizontal yaw in radians (`0` looks along `-Z`, `+PI/2` along `+X`).
    pub yaw: f64,
    /// Vertical pitch in radians (`0` horizontal, positive looks up, clamped to `±1.55`).
    pub pitch: f64,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: [0.0, 2.0, 5.0],
            yaw: 0.0,
            pitch: -0.2,
            fov_deg: 48.0,
        }
    }
}

impl Camera {
    /// Construct a camera positioned at `eye` looking directly toward `target`.
    pub fn look_at(eye: [f64; 3], target: [f64; 3], fov_deg: f32) -> Self {
        let d = DVec3::new(target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]);
        let fwd = if d.length_squared() > 1e-12 {
            d.normalize()
        } else {
            DVec3::NEG_Z
        };
        let pitch = fwd.y.clamp(-0.999, 0.999).asin();
        // forward = [sin(yaw)*cos(pitch), sin(pitch), -cos(yaw)*cos(pitch)]
        let yaw = fwd.x.atan2(-fwd.z);
        Self {
            eye,
            yaw,
            pitch,
            fov_deg,
        }
    }

    /// Derive the default camera for a [`LoadedScene`] from its `camera` (orbit) or `walk` block,
    /// lifting above terrain height when the scene places the camera relative to open ground.
    pub fn from_scene(scene: &LoadedScene, terrain: Option<&TerrainRuntime>) -> Self {
        let desc = &scene.description;
        if let Some(ref c) = desc.camera {
            let mut target = c.target;
            if let Some(rt) = terrain {
                if let Some(gy) = rt.surface_at(target[0], target[2]) {
                    // Orbit targets in terrain scenes sit near local ground when target.y is low.
                    if target[1] < gy - 0.5 && gy.is_finite() {
                        target[1] += gy;
                    }
                }
            }
            let cp = c.pitch.cos();
            let eye = [
                target[0] + c.distance * c.yaw.sin() * cp,
                target[1] + c.distance * c.pitch.sin(),
                target[2] + c.distance * c.yaw.cos() * cp,
            ];
            return Self::look_at(eye, target, 48.0);
        }
        if let Some(ref w) = desc.walk {
            let mut eye = w.eye;
            if let Some(rt) = terrain {
                if let Some(gy) = rt.surface_at(eye[0], eye[2]) {
                    if eye[1] < gy + 0.5 {
                        eye[1] = gy + 1.65;
                    }
                }
            }
            return Self {
                eye,
                yaw: 0.0,
                pitch: -0.08,
                fov_deg: 48.0,
            };
        }
        Self::default()
    }

    /// Unit forward vector in world coordinates.
    pub fn forward(&self) -> [f64; 3] {
        let cp = self.pitch.cos();
        [self.yaw.sin() * cp, self.pitch.sin(), -self.yaw.cos() * cp]
    }

    /// Unit right vector in world coordinates (`forward × +Y`).
    pub fn right(&self) -> [f64; 3] {
        let f = DVec3::from_array(self.forward());
        let r = f.cross(DVec3::Y);
        let rn = if r.length_squared() > 1e-12 {
            r.normalize()
        } else {
            DVec3::X
        };
        rn.to_array()
    }

    /// Unit screen-up vector in world coordinates (`right × forward`).
    pub fn up(&self) -> [f64; 3] {
        let f = DVec3::from_array(self.forward());
        let r = DVec3::from_array(self.right());
        r.cross(f).normalize().to_array()
    }

    /// Tangent of half vertical FOV (`P.fov` in WGSL).
    #[inline]
    pub fn tan_half_fov(&self) -> f32 {
        (self.fov_deg.to_radians() * 0.5).tan()
    }
}

/// The terrain's plants let through by the view right before the eye: their cells of 1 cm seen from as near are large cubes, which hide what one looks at.
/// Their shade stays, and whatever else the world knows of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClearPlants {
    /// None of them is drawn nearer than the first (m, 5 at most), all from the second, between them a share of their cells.
    pub from: f64,
    pub to: f64,
    /// Their wood too, not their leaves alone.
    pub wood: bool,
}

impl ClearPlants {
    /// A camera behind its character: what it looks at is farther than any of them.
    pub const BEHIND: Self = Self { from: 0.9, to: 1.4, wood: true };
    /// The eyes of one who walks among them: the leaves that would touch them.
    pub const EYES: Self = Self { from: 0.12, to: 0.35, wood: false };

    /// As the shaders read it (`plantAir`).
    fn told(&self) -> f32 {
        let cm = |m: f64| (m * 100.0).round().clamp(0.0, 511.0) as u32;
        (cm(self.from.min(self.to)) | cm(self.to) << 9 | u32::from(self.wood) << 18) as f32
    }
}

/// Interactive & benchmark renderer options covering all Phase 26 + Phase 42 features.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub detail_scale: f64,
    pub detail_reach_m: f64,
    pub max_gen_nodes_per_frame: usize,
    /// The bodies near the eye out of the sun's maps, their shadows traced at each frame (the oracle's `sunBodies`, `shadow_boxes.rs`).
    pub sun_bodies: bool,
    /// The characters whose model has a skin drawn as one surface bent by their parts (`skins.rs`).
    pub skins: SkinOptions,
    /// How long `warm_up` goes on refining (ms), its round under way finished: what is left refines as the scene is played.
    pub warm_ms: f64,
    /// The terrain's edits applied in a frame at most (ms, `renderer.editMs`).
    pub edit_ms: f64,
    /// What the objects' trees may take of a frame to add nodes (ms).
    pub object_ms: f64,
    pub smooth_surface: bool,
    pub smooth_surface_all: bool,
    pub beams: bool,
    pub sun_map: bool,
    pub sun_range: f32,
    pub sun_far_range: f32,
    pub sun_fine_range: f32,
    pub sun_soft: f32,
    pub light_grid: bool,
    pub light_grid_spreads: u32,
    pub light_grid_coarse_every: u32,
    pub grid_bounce: f32,
    pub contact_ao: f32,
    pub volumetric: bool,
    /// The scene's `haze` in that light: off, for no scene to change its look unasked.
    pub haze: bool,
    /// Metals and polished looks send back the whole of the sun's light and the lamps', three times what they do without it: off, as the haze.
    pub whole_highlights: bool,
    pub volumetric_range: f32,
    pub volumetric_steps: u32,
    pub surfaces: bool,
    pub tiles_triplanar: bool,
    pub tiles_hex: bool,
    pub tiles_sharp: f32,
    pub tiles_hex_cells: f32,
    pub splat: bool,
    pub tufts: bool,
    /// The image's style (phase 36, `STYLE_PRESET_NAMES`): its outlines and painting drawn (its cel shading and pixel art not yet).
    pub style: tp_scene::style::ImageStyle,
    pub foliage: bool,
    /// Near the eye, a tree drawn in fronds shows its wood and its fronds alone, its voxel crown from where they fade (a departure from
    /// the oracle, which draws both). Read when a scene is loaded.
    pub near_crowns: bool,
    /// Past the last level whose nodes stamp the scattered objects (7: cells of 1.28 m, about 2 km at the app's detail), the trees' rules
    /// drawn as their forest's canopy by the terrain's generator (the port's own; the oracle draws nothing there). Read when a scene is
    /// loaded.
    pub far_canopy: bool,
    /// A scene with trees and no fronds of its own (`environment.foliage`) gets its trees' default ones, from their kind and their crowns'
    /// colours (`TerrainChunkJob::default_foliage`; the port's own). Read when a scene is loaded.
    pub default_fronds: bool,
    /// Where a scene's fronds give none: how far they are drawn (m) and the share of that from which they shrink (the oracle's 30 m and
    /// 0.7); where they thin out, fewer and larger (m, from and to); where the voxel crowns take over from the view's rays (m, air to the
    /// first, whole from the second; none: from where the fronds shrink to halfway to their end). Read when a scene is loaded.
    pub frond_range: Option<[f64; 2]>,
    pub frond_thin: Option<[f64; 2]>,
    /// How wide an anchor's fronds spread (of its sphere's radius) and how many more there are (none: the oracle's 1.1 and the shape's
    /// count): fronds that fill the crown the voxels draw.
    pub frond_fill: Option<[f64; 2]>,
    pub crown_air: Option<[f64; 2]>,
    /// The terrain's plants not drawn right before the eye, all of them up to a distance, then fewer and fewer up to another (none: all drawn).
    pub clear_plants: Option<ClearPlants>,
    /// The leaves about the bodies told (`VoxelRenderer::set_partings`) pushed aside by them (`partings.rs`). Off: the view's program has nothing of it.
    pub part_plants: bool,
    /// How far from the eye the leaves that sway (`look.sway`) lean in the scene's wind (m, [`crate::leaning::LEAN_MOST`] at most; `leaning.rs`), 0: they stay
    /// still, their light alone stirred, and the view's program has nothing of it.
    pub lean_plants: f32,
    /// Live fine-crown / voxel-crown switch distance (m) when `near_crowns` is enabled (`None`: scene/default `frond_range` + `crown_air`).
    /// Within this distance only fine frond crowns render (no voxel crown); beyond it only voxel crowns render.
    pub fine_crown_distance_m: Option<f32>,
    /// The water passes (phase 18: sea, shallow water, lava, under the water).
    pub water: bool,
    /// The weather's clouds (phase 32.2) and rain and snow in flight (32.3), and their settings.
    pub clouds: bool,
    pub cloud: CloudSettings,
    pub precip: bool,
    pub precip_radius: f32,
    pub weather: WeatherOptions,
    pub contact_shadows: bool,
    pub contact_length: f32,
    pub contact_steps: u32,
    pub contact_thickness: f32,
    pub contact_strength: f32,
    pub time_of_day: Option<f32>,
    pub daylight: f32,
    pub view_mode: i32,
    pub light_debug: i32,
    pub sync_timings: bool,
    /// The view's tiles in two dispatches: those no object's box reaches by a pipeline without the objects' walk (9 to 11 % of the pass on
    /// terrain alone), the others by the whole one (Session 39; false: every tile by the whole one, as before).
    pub view_tile_lists: bool,
    /// The objects a tile's rays may meet told by the nodes of their trees (`objects/tiles.rs`), else by the hierarchy of their boxes.
    pub tile_objects: bool,
    pub post: PostSettings,
    /// The frame budget (the oracle's `frameBudget`, `minScale`): the resolution and the tree's detail follow the frame rate.
    /// `detail_scale` and `detail_reach_m` are then the finest it draws.
    pub budget: crate::budget::FrameBudget,
    /// How far the terrain is drawn (m), in place of the scene's `viewDistance`, from the next load on (`None`: the scene's). Its root window
    /// follows (`far_view::root_window`): what a PC does not keep up with, shorter.
    pub view_distance_m: Option<f32>,
    /// How far a scene with terrain is drawn (m) when `view_distance_m` asks nothing (`None`: the scene's `viewDistance`). `tp-app`: 14 km,
    /// Yohan's wish; the benches and goldens keep the scene's.
    pub outdoor_view_m: Option<f32>,
    /// Default outdoor fog start share of `view_distance` when `outdoor_view_m` or `view_distance_m` is set (e.g. `10.0 / 14.0` for 10–14 km fog).
    pub outdoor_fog_start_frac: Option<f32>,
    /// A world sheet for the far sun map (`sunMapWorld`) for a scene that sets none and is drawn farther than the far map reaches: `0.6 ×` its
    /// view distance, from the far map's range to 6 km (`test-landscape`, the oracle's only scene that sets one: 6 km for 10). Its far
    /// hills and canopy shadowed past 600 m. `tp-app`: on; the benches and goldens keep the scene's.
    pub default_sun_world: bool,
    /// The most the terrain's atlas may grow to: layers of 2048 bricks (32 to 192, 5.5 MB of textures each) and MB of their cells. `None`: 192, and
    /// all a buffer may be (2 GB on a card of 8 GB: with its textures, 3 GB). Past it the tree is drawn coarser.
    /// Use [crate::automatic_terrain_memory] for live budgeting above or below manual limits.
    pub atlas_most: Option<[u32; 2]>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            detail_scale: 1.0,
            detail_reach_m: 3.0,
            max_gen_nodes_per_frame: 512,
            sun_bodies: true,
            skins: SkinOptions::default(),
            warm_ms: f64::INFINITY,
            edit_ms: 4.0,
            object_ms: 4.0,
            smooth_surface: false,
            smooth_surface_all: false,
            beams: true,
            sun_map: true,
            sun_range: 48.0,
            sun_far_range: 600.0,
            sun_fine_range: 6.0,
            sun_soft: 0.06,
            light_grid: true,
            light_grid_spreads: 1,
            light_grid_coarse_every: 2,
            grid_bounce: 1.0,
            contact_ao: 1.0,
            volumetric: false,
            haze: false,
            whole_highlights: false,
            volumetric_range: 96.0,
            volumetric_steps: 8,
            surfaces: true,
            tiles_triplanar: true,
            tiles_hex: true,
            tiles_sharp: 4.0,
            tiles_hex_cells: 6.0,
            splat: true,
            tufts: true,
            style: tp_scene::style::neutral_style(),
            foliage: true,
            near_crowns: false,
            far_canopy: false,
            default_fronds: false,
            frond_range: None,
            frond_thin: None,
            frond_fill: None,
            crown_air: None,
            clear_plants: None,
            part_plants: false,
            lean_plants: 0.0,
            fine_crown_distance_m: None,
            water: true,
            clouds: true,
            cloud: CloudSettings::default(),
            precip: true,
            precip_radius: 22.0,
            weather: WeatherOptions::default(),
            contact_shadows: false,
            contact_length: 0.12,
            contact_steps: 4,
            contact_thickness: 0.08,
            contact_strength: 0.5,
            time_of_day: Some(10.5),
            daylight: 1.0,
            view_mode: 0,
            light_debug: 0,
            sync_timings: false,
            view_tile_lists: true,
            tile_objects: std::env::var_os("TP_TILE_OBJECTS").is_none_or(|v| v != "0"),
            post: PostSettings::default(),
            budget: crate::budget::FrameBudget::default(),
            view_distance_m: None,
            outdoor_view_m: None,
            outdoor_fog_start_frac: None,
            default_sun_world: false,
            atlas_most: None,
        }
    }
}

/// Per-frame renderer statistics surfaced in the F3 telemetry overlay and `tp-bench gpu`.
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    pub frame: u32,
    pub width: u32,
    pub height: u32,
    pub trace_width: u32,
    pub trace_height: u32,
    pub objects: usize,
    pub tree_nodes: usize,
    pub generated_nodes: usize,
    pub atlas_bricks: usize,
    pub atlas_layers: u32,
    pub atlas_data_mb: f64,
    pub atlas_pressure: f64,
    pub statics_near_mb: f64,
    pub cpu_step_ms: f64,
    pub cpu_sync_ms: f64,
    pub cpu_encode_ms: f64,
    pub cpu_submit_ms: f64,
    pub timings: FrameTimings,
    /// The LOD scale and fine reach drawn, and the reach before the atlas's pressure pulls it in.
    pub detail_scale: f64,
    pub detail_reach_m: f64,
    pub detail_reach_free_m: f64,
}

impl RenderStats {
    /// The share of the window's resolution traced, on a side.
    pub fn resolution_share(&self) -> f32 {
        if self.width == 0 || self.trace_width == 0 { 1.0 } else { self.trace_width as f32 / self.width as f32 }
    }

    /// The quality drawn, as the F3 panel says it: what is traced and refined now, never the sliders.
    pub fn quality_line(&self) -> String {
        let mut line = format!(
            "resolution {:.0}% | LOD scale {:.2} | fine reach {:.1} m",
            self.resolution_share() * 100.0,
            self.detail_scale,
            self.detail_reach_m
        );
        if self.detail_reach_m < self.detail_reach_free_m - 0.05 {
            line += &format!(" (of {:.1}: the atlas is full)", self.detail_reach_free_m);
        }
        if self.atlas_pressure > 1.0 {
            line += &format!(" | far cells x{:.1}", self.atlas_pressure);
        }
        line
    }
}

/// Resolve the same alias, matter and base colour as a distant crown's shader.
#[cfg(any(test, not(target_arch = "wasm32")))]
fn canopy_colour(palette: &Palette, gpu: &GpuParams, source: u8, entry: u8) -> String {
    let row = gpu.entries[gpu.crown_source(entry) as usize];
    let [r, g, b, _] = gpu.looks[4 * row[0] as usize];
    let matter = palette.material(row[2] as u8).map_or("unknown", |m| m.id.as_str());
    let look = palette.look(row[0] as u8).map_or("unknown", |l| l.id.as_str());
    format!("canopy-colour palette={source} entry={entry} matter={matter:?} look={look:?} rgb={r:.5},{g:.5},{b:.5}")
}

/// The far sun map's world sheet (m around the eye) for a scene that sets none (`RenderOptions::default_sun_world`): `0.6 ×` its view
/// distance, from the far map's range to 6 km (`test-landscape`: 6 km for 10), none when the far map reaches as far as the view.
pub fn default_sun_world(view_distance: f32, far_range: f32) -> f32 {
    if view_distance <= far_range { 0.0 } else { (0.6 * view_distance).clamp(far_range, 6000.0) }
}

/// How far the mountains' shadows reach at the widest (m about the eye): as far as one sees, to 24 km (texels of 47 m; the sun's own
/// penumbra is as wide 5 km behind what casts it), none where the world sheet nearly does.
pub fn sun_wide(view_distance: f32, world: f32) -> f32 {
    if world <= 0.0 || view_distance < 1.25 * world { 0.0 } else { view_distance.min(24_000.0) }
}

/// Cached scene environment parameters extracted from `SceneDescription::environment`.
#[derive(Debug, Clone)]
struct SceneEnvironment {
    sky: [f32; 3],
    fog: [f32; 3],
    fog_density: f32,
    far_distance: f32,
    view_distance: f32,
    /// How far the mountains' shadows reach (m around the eye, `sunMapWorld`; 0: the far map's 600 m alone).
    sun_map_world: f32,
    /// And how far at the widest, in a coarser sheet (m: where one sees farther than `sun_map_world` and the scene set none; 0: none).
    sun_map_wide: f32,
    fog_start_frac: f32,
    fog_height: f32,
    fog_falloff: f32,
    fog_height_density: f32,
    scatter: f32,
    scatter_g: f32,
    haze: f32,
    variation: f32,
    sea_level: Option<f64>,
    has_terrain: bool,
    indoor: bool,
}

impl Default for SceneEnvironment {
    fn default() -> Self {
        Self {
            sky: [0.22, 0.48, 0.90],
            fog: [0.70, 0.78, 0.88],
            fog_density: 0.0,
            far_distance: 1200.0,
            view_distance: 800.0,
            sun_map_world: 0.0,
            sun_map_wide: 0.0,
            fog_start_frac: 0.7,
            fog_height: 0.0,
            fog_falloff: 0.0,
            fog_height_density: 0.0,
            scatter: 0.18,
            scatter_g: 0.65,
            haze: 0.0,
            variation: 1.0,
            sea_level: None,
            has_terrain: false,
            indoor: false,
        }
    }
}

/// Bricks the objects' trees may add in a frame (`objectBricks`): a cut tree's own, 2,000 to 7,000, over a dozen frames.
const OBJECT_BRICKS: usize = 384;
/// The same while an object cut waits for its own trees to be whole (`SceneObjectsGpu::swapping`): a tree of 9 m waited 22 frames for its 8,000. The frame's time
/// for them (`object_ms`) bounds them still.
const SWAP_BRICKS: usize = 1536;

/// Main native `wgpu 29` voxel renderer.
pub struct VoxelRenderer {
    pub shaders: ShaderLibrary,
    pub timer: PassTimer,
    pub atlas: BrickAtlas,
    video_memory: crate::video_memory::VideoMemory,
    pub tree_lod: RenderTreeLod,
    pub objects: SceneObjectsGpu,
    /// The objects as the sun's maps last saw them: their moves, edits and departures traced again there.
    shadow_boxes: crate::shadow_boxes::ShadowBoxes,
    /// The characters drawn by a skin.
    pub skins: SkinsGpu,
    pub lighting: LightingSystem,
    pub surfaces: SurfaceTilesGpu,
    pub tufts: TuftsPassGpu,
    pub foliage: FoliagePassGpu,
    /// By scatter rule, the renderer-flagged entry of its crown when fronds stand for it near the eye.
    crowns: Vec<Option<u8>>,
    /// Deduplicated `(orig_entry, alias_entry)` mappings for fronded tree crowns so bit 4 (`crownAir`)
    /// never affects non-fronded bushes/ferns sharing the same material name (e.g. `foliage` in `test-lakes`).
    crown_aliases: Vec<(u8, u8)>,
    /// The terrain's regions' map being made on a thread of its own (`TerrainChunkJob::region_map`).
    region_map: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    /// The far canopy's crowns: the entry each is drawn with, and its own (`farCrownAir`).
    pub far_crowns: Vec<(u8, u8)>,
    canopy_mask: Option<canopy_mask::CanopyMask>,
    /// Grains, debris and dust in flight (`setParticles`): traced light, then cubes over the rays' image.
    pub particles: ParticlePassGpu,
    /// Fire, steam and the dust of collapses and blasts (`flames.ts`, `dust.ts`), after the water.
    pub effects: EffectsPassGpu,
    /// The blades of grass of `grass: true` (`grass.ts`): drawn where a scene has no tufts.
    pub blades: BladesPassGpu,
    /// Lightning's bolts (`clouds.ts:bolts`), over the clouds.
    pub bolts: BoltsPassGpu,
    /// The image styles' passes (phase 36).
    pub outline: OutlinePassGpu,
    pub paint: PaintPassGpu,
    /// The style the scene last asked for (JSON): applied when it changes, so a style chosen by the player stays (`sceneStyleKey`).
    scene_style_key: Option<String>,
    pub water: WaterPassGpu,
    fluid_cluster_ids: Vec<String>,
    fluid_cluster_rev: Option<u64>,
    pub clouds: CloudPassGpu,
    pub precip: PrecipPassGpu,
    /// The scene's weather (`environment.weather`), the frame's, and what it keeps from frame to frame.
    pub weather: Option<tp_scene::weather::Weather>,
    pub weather_now: WeatherFrame,
    weather_state: WeatherFrameState,
    /// The revision of the world's weather last taken (`sync_weather`).
    weather_revision: u64,
    /// The segments the bullets travelled this frame (16 at most, world m): drawn as tracers (`planner.ts:draw`'s `bullets`).
    pub bullets: Vec<[[f64; 3]; 2]>,
    pub post: PostPipeline,
    pub options: RenderOptions,
    /// The frame budget's state (`resolutionScale`, the detail's steps) and the GPU time of the last frames measured.
    pub budget: crate::budget::BudgetState,
    last_load: crate::budget::FrameLoad,
    last_frame_at: Option<std::time::Instant>,

    palette: Palette,
    params: GpuParams,
    param_buf: wgpu::Buffer,
    layers_buf: wgpu::Buffer,
    mixes_buf: wgpu::Buffer,
    /// The scene blends its colours by matter (`color_blend: matter`), for a palette that grows.
    mixes_by_matter: bool,
    sun_dummy: wgpu::Texture,

    ray_layout: wgpu::BindGroupLayout,
    view_tile_layout: wgpu::BindGroupLayout,
    ray_view_layout: wgpu::BindGroupLayout,
    /// The lighting pass with cel shading (phase 36.2, `LIT_TOON`), and its uniform (`T`: share, bands, edge; highlight, rim;
    /// the shadow's tint).
    ray_toon_pipe: wgpu::ComputePipeline,
    toon_buf: wgpu::Buffer,
    view_tile_pipe: ViewPipes,
    view_tile_smooth_pipe: ViewPipes,
    ray_pipe: wgpu::ComputePipeline,
    /// What the scene asks of the matters seen close, and the lighting pass compiled with it (`MATTERS`; its cel-shaded twin), made when first drawn.
    close_up: crate::close_up::CloseUp,
    close_pipes: [RayPipe; 2],
    /// The lighting pass and its cel-shaded variant for an image with characters drawn by a skin, made with the first of them.
    skin_pipes: [RayPipe; 2],
    /// Before the lighting pass: the lamps' and the bodies' shadow rays, then what matter has close to.
    tile_passes: [TilePass; 2],

    view_a: wgpu::Texture,
    view_b: wgpu::Texture,
    hit_depth: wgpu::Texture,
    depth_tex: wgpu::Texture,
    scene_tex: wgpu::Texture,
    scene_copy_tex: wgpu::Texture,
    light_caches: [wgpu::Texture; 2],
    light_idx: usize,
    object_tiles_buf: wgpu::Buffer,
    object_tiles_cpu: Vec<f32>,
    /// The objects of each tile ([`crate::objects::tiles`]), and the words written to the card.
    tile_lists: crate::objects::tiles::TileLists,
    object_tiles_words: Vec<u32>,
    tile_ms: f64,
    /// The tiles no object's box reaches this frame (the first of `object_tiles_cpu`'s lists).
    view_tiles_alone: usize,
    /// The bodies that push the plants, as told last; this image's.
    partings: Vec<crate::partings::Parting>,
    parted: Vec<crate::partings::Parting>,
    leaning: crate::leaning::Leaning,
    /// What the view's programs have for the leaves that lean while none does (`leaning::spans_image`).
    no_spans: wgpu::Texture,
    /// Where they are looked for, made at the first image where some lean.
    lean_tiles: Option<crate::leaning::LeanTiles>,
    parted_tiles: [[u32; 2]; 2],
    /// The palette's entries marked as the wood of plants one goes through (a bit each).
    bending: [u64; 4],
    /// Which of the plants' matters lean in the wind, as they are marked too; and the designs and the looks that was told from.
    kinds: crate::leaning::Kinds,
    kinds_of: Vec<[u64; 4]>,
    rt_w: u32,
    rt_h: u32,

    env: SceneEnvironment,
    /// This frame's lights ([`Self::refresh_point_lights`]), in an order that stays from frame to frame.
    point_lights: Vec<ScenePointLight>,
    /// The lights the world's objects carry, where they are now, each with its object's id ([`Self::set_object_lights`]).
    object_lights: Vec<(String, ScenePointLight)>,
    /// A closed scene's room light, when none of its objects glows (`lab`).
    room_light: Option<ScenePointLight>,
    /// The lights the light grids are given: the list held while each of its lights is within 8 cm (half a fine cell) of where it was
    /// held, at the same radius. The grids start again whenever their lights change: a light carried, or on a body still settling,
    /// would keep them running at every frame.
    grid_lights: Vec<ScenePointLight>,
    /// Short lights (`planner.ts:flash`): a blast's, a ground strike's within 400 m; where, colour, radius (m), start and length
    /// (s, the effects' time), 8 at most.
    flashes: Vec<([f64; 3], [f32; 3], f32, f64, f64)>,
    pub scene_id: String,
    pub frame: u32,
}

impl VoxelRenderer {
    /// Initialize the complete Phase 42 voxel rendering pipeline on `ctx`.
    pub fn new(
        ctx: &GpuContext,
        shaders_dir: PathBuf,
        output_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let device = &ctx.device;
        let mut shaders = ShaderLibrary::new(shaders_dir);
        let timer = PassTimer::new(ctx);

        let ray_layout = create_ray_bind_group_layout(device);
        let view_tile_layout = create_view_tile_layout(device);
        let ray_view_layout = create_ray_view_layout(device);

        // (each on a thread, the longest first: one after the other they took most of a first opening)
        let dir = shaders.root().to_path_buf();
        let (view_tile_pipe, view_tile_smooth_pipe, ray_pipe, ray_toon_pipe, tile_passes, lighting, passes, plants, over, water, clouds, post, skins) = std::thread::scope(|on| {
            macro_rules! apart {
                (|$own:ident| $make:expr) => {
                    crate::programs::Apart::begin(on, &dir, |$own| $make)
                };
            }
            let view = apart!(|own| build_view_tile_pipe(device, own, "view_tile_compute", &ray_layout, &view_tile_layout));
            let view_smooth = apart!(|own| build_view_tile_pipe(device, own, "view_tile_compute_smooth", &ray_layout, &view_tile_layout));
            let ray = apart!(|own| build_ray_pipe(device, own, &ray_layout, &ray_view_layout));
            let ray_toon = apart!(|own| build_ray_pipe_of(device, own, &ray_layout, &ray_view_layout, "ray_phase42_toon"));
            let shadow = apart!(|own| TilePass::shadow_rays(device, own, &ray_layout));
            let close = apart!(|own| TilePass::close_up(device, own, &ray_layout));
            let lighting = apart!(|own| LightingSystem::new(device, own, &ray_layout));
            let passes = apart!(|own| Ok((SurfaceTilesGpu::new(device, own)?, ParticlePassGpu::new(device, own, &ray_layout)?, EffectsPassGpu::new(device, own)?)));
            let plants = apart!(|own| Ok((TuftsPassGpu::new(device, own)?, FoliagePassGpu::new(device, own)?, BladesPassGpu::new(device, own)?)));
            let over = apart!(|own| Ok((BoltsPassGpu::new(device, own)?, OutlinePassGpu::new(device, own)?, PaintPassGpu::new(device, own)?, PrecipPassGpu::new(device, own)?)));
            let water = apart!(|own| WaterPassGpu::new(device, own));
            let clouds = apart!(|own| CloudPassGpu::new(device, own));
            let post = apart!(|own| Ok((PostPipeline::new(device, own, output_format)?, canopy_mask::CanopyMask::requested(device, own, output_format)?)));
            let skins = apart!(|own| SkinsGpu::new(device, own));
            let of = &mut shaders;
            Ok::<_, RenderError>((
                view.end(of)?, view_smooth.end(of)?, ray.end(of)?, ray_toon.end(of)?, [shadow.end(of)?, close.end(of)?], lighting.end(of)?, passes.end(of)?, plants.end(of)?, over.end(of)?,
                water.end(of)?, clouds.end(of)?, post.end(of)?, skins.end(of)?,
            ))
        })?;
        let ((surfaces, particles, effects), (tufts, foliage, blades), (bolts, outline, paint, precip), (post, canopy_mask)) = (passes, plants, over, post);
        water.init(&ctx.queue);
        let toon_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-toon-u"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atlas = BrickAtlas::new(device);
        let tree_lod = RenderTreeLod::new(device);
        let objects = SceneObjectsGpu::new(device);

        let params = GpuParams::default();
        let param_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-params"),
            size: GPU_PARAMS_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layers_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-layers"),
            size: (LAYER_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mixes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-mixes"),
            size: (MIX_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-sun-dummy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let (view_a, view_b, hit_depth, depth_tex, scene_tex, scene_copy_tex, light_caches, object_tiles_buf) =
            create_frame_targets(device, 64, 64);

        Ok(Self {
            shaders,
            timer,
            atlas,
            video_memory: Default::default(),
            tree_lod,
            objects,
            shadow_boxes: Default::default(),
            skins,
            lighting,
            surfaces,
            tufts,
            foliage,
            crowns: Vec::new(),
            crown_aliases: Vec::new(),
            region_map: None,
            far_crowns: Vec::new(),
            canopy_mask,
            particles,
            effects,
            blades,
            bolts,
            outline,
            paint,
            scene_style_key: None,
            water,
            fluid_cluster_ids: Vec::new(),
            fluid_cluster_rev: None,
            clouds,
            precip,
            weather: None,
            weather_now: WeatherFrame::default(),
            weather_state: WeatherFrameState::default(),
            weather_revision: 0,
            bullets: Vec::new(),
            post,
            options: RenderOptions::default(),
            palette: Palette::new(),
            params,
            param_buf,
            layers_buf,
            mixes_buf,
            mixes_by_matter: false,
            sun_dummy,
            ray_layout,
            view_tile_layout,
            ray_view_layout,
            ray_toon_pipe,
            toon_buf,
            view_tile_pipe,
            view_tile_smooth_pipe,
            ray_pipe,
            close_up: Default::default(),
            close_pipes: [RayPipe::of(false), RayPipe::of(false)],
            skin_pipes: [RayPipe::of(true), RayPipe::of(true)],
            tile_passes,
            view_a,
            view_b,
            hit_depth,
            depth_tex,
            scene_tex,
            scene_copy_tex,
            light_caches,
            light_idx: 0,
            budget: crate::budget::BudgetState::default(),
            last_load: crate::budget::FrameLoad::gpu(f64::NAN),
            last_frame_at: None,
            object_tiles_buf,
            object_tiles_cpu: vec![1e30; 64],
            tile_lists: Default::default(),
            object_tiles_words: Vec::new(),
            tile_ms: 0.0,
            view_tiles_alone: 0,
            partings: Vec::new(),
            parted: Vec::new(),
            leaning: Default::default(),
            no_spans: crate::leaning::spans_image(device, [1, 1]),
            lean_tiles: None,
            parted_tiles: [[0; 2]; 2],
            bending: [0; 4],
            kinds: crate::leaning::Kinds { swings: [0.0; 2], of: [0; 256] },
            kinds_of: Vec::new(),
            rt_w: 64,
            rt_h: 64,
            env: SceneEnvironment::default(),
            point_lights: Vec::new(),
            object_lights: Vec::new(),
            room_light: None,
            grid_lights: Vec::new(),
            flashes: Vec::new(),
            scene_id: String::new(),
            frame: 0,
        })
    }

    /// The bodies that push the plants aside from the next image on (`RenderOptions::part_plants`), in place of those told before.
    pub fn set_partings(&mut self, bodies: Vec<crate::partings::Parting>) {
        self.partings = bodies;
    }

    /// Whether the next image draws the skins as their actors are now: one hurt keeps the surface it had until its own is made, on a thread. For what
    /// compares images; a game's frames never wait for it.
    pub fn skins_ready(&self) -> bool {
        self.skins.ready()
    }

    /// An actor of a model with a skin, new or changed (`skins.rs`); its parts are objects the renderer has.
    pub fn set_skin(&mut self, actor: crate::skins::SkinActor) {
        self.skins.set(actor);
    }

    /// Objects the view's own rays do not meet, though all others do (a character's head around its own eye: its shadow stays, and what a mirror
    /// shows): these names alone, those given before seen again.
    pub fn hide_from_view(&mut self, names: impl IntoIterator<Item = String>) {
        self.skins.kept_out.clear();
        self.skins.kept_out.extend(names);
    }

    /// The palette of a running world that grew (`VoxelWorld::add_model`: entries added at its end): its looks and layers written again.
    pub fn extend_palette(&mut self, ctx: &GpuContext, palette: &Palette) {
        let (device, queue) = (&ctx.device, &ctx.queue);
        self.palette = palette.clone();
        self.tree_lod.edits.extend_palette(self.palette.len(), &self.crown_aliases, &self.far_crowns);
        self.params.write_palette(&self.palette);
        queue.write_buffer(&self.param_buf, 0, bytemuck::bytes_of(&self.params));
        queue.write_buffer(&self.layers_buf, 0, &pack_layer_tables(&self.palette).bytes);
        queue.write_buffer(&self.mixes_buf, 0, bytemuck::cast_slice(&pack_blend_groups(&self.palette, self.mixes_by_matter)));
        self.flag_crowns(queue);
        self.close_up.of_palette(&self.palette);
        if !self.surfaces.refresh_table(queue, &self.palette) {
            self.surfaces.bake_for_palette(device, queue, &self.palette, &self.param_buf, &self.layers_buf);
        }
        self.objects.set_palette(&self.palette, self.surfaces.world_tiles());
    }

    /// Load a validated [`LoadedScene`] into the renderer, baking Phase 42 PBR tiles, tufts,
    /// foliage atlases, and object brick trees. Returns the scene's default [`Camera`].
    pub fn load_scene(&mut self, ctx: &GpuContext, scene: &LoadedScene) -> Result<Camera, RenderError> {
        self.load_scene_told(ctx, scene, &mut |_| ())
    }

    /// The same, `told` how much of it is done (0 to 1) after each of its steps, by the time they take in a large world.
    pub fn load_scene_told(&mut self, ctx: &GpuContext, scene: &LoadedScene, told: &mut dyn FnMut(f32)) -> Result<Camera, RenderError> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let desc = &scene.description;

        // (`TP_LOAD_TRACE`: the time of each step, on stderr)
        let trace = std::env::var_os("TP_LOAD_TRACE").is_some();
        let mut lap = std::time::Instant::now();
        let mut mark = |what: &str, done: f32| {
            told(done);
            if trace {
                eprintln!("    load_scene {what}: {:.1} ms", lap.elapsed().as_secs_f64() * 1000.0);
                lap = std::time::Instant::now();
            }
        };
        self.scene_id = desc.id.clone().unwrap_or_else(|| "scene".to_string());
        self.palette = scene.palette.clone();
        self.frame = 0;
        self.water.clear();
        self.fluid_cluster_ids.clear();
        self.fluid_cluster_rev = None;
        // (the scene's weather: none without one, the sky as it always was)
        let weather = tp_scene::weather::Weather::from_value(
            desc.environment.as_ref().and_then(|e| e.weather.as_ref()),
            desc.seed,
        );
        self.weather = weather.active().then_some(weather);
        self.weather_revision = 0;
        crate::weather_frame::reset_weather_params(&mut self.params);
        self.weather_state = WeatherFrameState::default();
        self.weather_now = WeatherFrame::default();
        self.leaning.forget();

        // 1. Write palette & procedural pattern layer tables to GPU uniforms.
        self.params = GpuParams::default();
        self.params.write_palette(&self.palette);
        let packed_layers = pack_layer_tables(&self.palette);
        let by_matter = matches!(
            desc.environment.as_ref().and_then(|e| e.color_blend.as_ref()),
            Some(ColorBlendSpec::Mode(m)) if m == "matter"
        );
        let packed_mixes = pack_blend_groups(&self.palette, by_matter);
        self.mixes_by_matter = by_matter;
        queue.write_buffer(&self.param_buf, 0, bytemuck::bytes_of(&self.params));
        queue.write_buffer(&self.layers_buf, 0, &packed_layers.bytes);
        queue.write_buffer(&self.mixes_buf, 0, bytemuck::cast_slice(&packed_mixes));

        // 2. Bake Phase 42.2 seamless 512×512 PBR surface tiles.
        self.surfaces.bake_for_palette(
            device,
            queue,
            &self.palette,
            &self.param_buf,
            &self.layers_buf,
        );

        // 3. Configure environment, splat map, tufts, and foliage.
        let mut env = SceneEnvironment::default();
        env.has_terrain = desc.terrain.is_some();
        env.sea_level = desc
            .water
            .as_ref()
            .and_then(|w| w.sea.as_ref())
            .map(|s| s.level);

        let mut splat_look: Option<SplatLook> = None;
        let mut tuft_look = None;
        let mut blade_look: Option<BladeLook> = None;
        let mut foliage_look = None;

        if let Some(ref e) = desc.environment {
            if let Some(s) = e.sky {
                env.sky = [s[0] as f32, s[1] as f32, s[2] as f32];
            }
            if let Some(f) = e.fog {
                env.fog = [f[0] as f32, f[1] as f32, f[2] as f32];
            }
            env.fog_density = e.fog_density.unwrap_or(0.0) as f32;
            env.view_distance = e.view_distance.unwrap_or(0.0) as f32;
            env.sun_map_world = e.sun_map_world.unwrap_or(0.0) as f32;
            env.far_distance = e
                .far_distance
                .or(e.view_distance)
                .unwrap_or(if env.has_terrain { 1200.0 } else { 80.0 }) as f32;
            env.fog_start_frac = e.fog_start.unwrap_or(0.7) as f32;
            env.fog_height = e.fog_height.unwrap_or(0.0) as f32;
            env.fog_falloff = e.fog_falloff.unwrap_or(0.0) as f32;
            env.fog_height_density = e.fog_height_density.unwrap_or(0.0) as f32;
            env.scatter = e.scatter.unwrap_or(if env.view_distance > 0.0 { 0.16 } else { 0.0 }) as f32;
            env.scatter_g = e.scatter_g.unwrap_or(0.65) as f32;
            env.haze = e.haze.unwrap_or(0.0) as f32;
            env.variation = e.variation.unwrap_or(1.0) as f32;
            env.indoor = !env.has_terrain && env.view_distance <= 0.0;

            if let Some(ref sp) = e.splat {
                match sp {
                    SplatSpec::Bool(true) => splat_look = Some(SplatLook::default()),
                    SplatSpec::Bool(false) => splat_look = None,
                    SplatSpec::Custom(custom) => splat_look = Some((**custom).clone()),
                }
            }
            // (`planner.ts:grassPick`: a look with species is tufts, `true` or another object the blades over their defaults)
            match e.grass {
                Some(GrassSpec::Tufts(ref t)) => tuft_look = Some((**t).clone()),
                Some(GrassSpec::Bool(true)) => blade_look = Some(BladeLook::default()),
                Some(GrassSpec::Legacy(ref v)) if v.is_object() => blade_look = Some(BladeLook::from_value(v)),
                _ => {}
            }
            if let Some(ref fl) = e.foliage {
                foliage_look = Some(fl.clone());
            }
            // Exact `planner.ts:1759` parity: `environment.smooth` enables Phase 15 smooth plane
            // intersection (`true`/`1` = smooth matter, `"all"`/`2` = all matter, `false`/`0` = off).
            match e.smooth {
                Some(SmoothSpec::Bool(true)) | Some(SmoothSpec::Level(1)) => {
                    self.options.smooth_surface = true;
                    self.options.smooth_surface_all = false;
                }
                Some(SmoothSpec::Mode(ref m)) if m == "all" => {
                    self.options.smooth_surface = true;
                    self.options.smooth_surface_all = true;
                }
                Some(SmoothSpec::Level(n)) if n >= 2 => {
                    self.options.smooth_surface = true;
                    self.options.smooth_surface_all = true;
                }
                _ => {
                    self.options.smooth_surface = false;
                    self.options.smooth_surface_all = false;
                }
            }
            let _ = matches!(e.color_blend, Some(ColorBlendSpec::Bool(true) | ColorBlendSpec::Mode(_)));
        } else {
            self.options.smooth_surface = false;
            self.options.smooth_surface_all = false;
            env.indoor = !env.has_terrain;
            if env.indoor {
                env.view_distance = 0.0;
                env.far_distance = 80.0;
                env.scatter = 0.0;
            }
        }
        // (the player's own view distance: the fog and the depth's end with it)
        let asked = self.options.view_distance_m.or(self.options.outdoor_view_m.filter(|_| env.has_terrain));
        if let Some(v) = asked.filter(|_| env.view_distance > 0.0) {
            env.far_distance *= v / env.view_distance;
            env.view_distance = v;
            if let Some(frac) = self.options.outdoor_fog_start_frac {
                env.fog_start_frac = frac.clamp(0.0, 0.99);
            }
        }
        // (a scene without its own world sheet, drawn farther than the far map reaches: one from its view distance, as `test-landscape`'s)
        let own_sheet = desc.environment.as_ref().is_some_and(|e| e.sun_map_world.is_some());
        if self.options.default_sun_world && env.has_terrain && !own_sheet {
            env.sun_map_world = default_sun_world(env.view_distance, self.options.sun_far_range);
            env.sun_map_wide = sun_wide(env.view_distance, env.sun_map_world);
        }
        self.env = env;
        self.set_scene_look(desc);

        // (the scene's image style, applied when it changes: `setEnvironment`'s `sceneStyleKey`)
        let style = desc.environment.as_ref().and_then(|e| e.style.as_ref());
        let key = style.and_then(|s| serde_json::to_string(s).ok());
        if key != self.scene_style_key {
            self.options.style = tp_scene::style::resolve_style(style);
            self.scene_style_key = key;
        }
        self.surfaces.set_splat(splat_look);
        self.tufts.configure(device, queue, tuft_look.as_ref(), &self.palette);
        self.blades.configure(blade_look);
        let scatter_ids: Vec<String> = desc
            .terrain
            .as_ref()
            .and_then(|t| t.scatter.as_ref())
            .map(|rules| {
                rules
                    .iter()
                    .enumerate()
                    .map(|(i, r)| r.id.clone().unwrap_or_else(|| i.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        (self.foliage.range_default, self.foliage.thin, self.foliage.fill, self.foliage.crown_air) =
            (self.options.frond_range, self.options.frond_thin, self.options.frond_fill, self.options.crown_air);
        self.foliage
            .configure(device, queue, foliage_look.as_ref(), &scatter_ids);

        mark("environment", 0.05);
        // 4. Reset BrickTree, terrain runtime, and compile all scene objects into the shared tree (built first: the scattering keeps
        // out of their footprints).
        let built = build_scene_objects(scene)
            .map_err(|e| RenderError::Config(format!("failed to build scene objects: {e}")))?;
        mark("objects told", 0.08);
        self.tree_lod.reset_for_scene(
            ctx,
            &mut self.shaders,
            &mut self.atlas,
            desc.terrain.clone(),
            desc.seed,
            desc.prefabs.clone(),
            self.palette.clone(),
            tp_scene::scatter_exclusions(&built),
            tp_scene::terrain_carves(&built),
            self.env.view_distance as f64,
        )?;
        mark("terrain's own", 0.25);
        // Apply both manual and automatic ceilings before the first warm-up batch.
        self.video_memory.apply(ctx, &mut self.atlas, self.options.atlas_most);
        self.close_up.of_scene(queue, &self.lighting.contact_buf, desc, &self.palette, self.tree_lod.terrain.as_ref());
        self.ask_close(device, false)?;
        // (lying snow floor at sea level, and any initial snow depth before warm-up: phase 32.4)
        if let (Some(sea_y), Some(rt)) = (self.env.sea_level, self.tree_lod.terrain.as_ref()) {
            let floor_v = (sea_y - rt.origin[1]) * 100.0;
            self.tree_lod.set_snow_floor(floor_v);
        }
        if let Some(ref mut w) = self.weather {
            let depth = (w.snow_depth(0.0) + 0.5).floor() as i32;
            if depth != 0 {
                self.tree_lod.set_snow(depth, None);
            }
        }

        // (the scattered objects' volumes: those the world reads, made once)
        self.crowns = Vec::new();
        self.crown_aliases.clear();
        self.far_crowns.clear();
        let mut raw_crowns: Vec<Option<u8>> = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mut report = None;
        let mut slots = crate::own::alias_slots(&self.palette).into_iter();
        let active = self.tree_lod.terrain.is_some() && self.options.far_canopy && !scatter_ids.is_empty();
        let mask = self.canopy_mask.as_mut().map(|m| {
            m.reset(&mut slots, active, self.palette.len());
            &mut m.diagnostic
        });
        if let Some(rt) = self.tree_lod.terrain.as_mut() {
            rt.job.volumes = scene.volumes.clone();
            // (a scene with trees and no fronds of its own: their default ones)
            if self.options.default_fronds && foliage_look.is_none() {
                if let Some(look) = rt.job.default_foliage() {
                    self.foliage.configure(device, queue, Some(&look), &scatter_ids);
                }
            }
            // (the trees drawn in fronds near the eye: no crown in their finest nodes, and isolated alias slots
            //  for coarse crown entries so non-fronded bushes/ferns sharing `foliage` are never hidden by `crownAir`)
            if self.options.near_crowns {
                raw_crowns = rt.job.set_bare(self.foliage.fronded());
                let mut map: rustc_hash::FxHashMap<u8, u8> = rustc_hash::FxHashMap::default();
                let mut rule_aliases: Vec<Option<(u8, u8)>> = Vec::with_capacity(raw_crowns.len());
                for &c in &raw_crowns {
                    match c {
                        Some(orig) => {
                            let alias = *map.entry(orig).or_insert_with(|| {
                                let slot = slots.next().unwrap_or(orig);
                                self.crown_aliases.push((orig, slot));
                                slot
                            });
                            self.crowns.push(Some(alias));
                            rule_aliases.push(Some((orig, alias)));
                        }
                        None => {
                            self.crowns.push(None);
                            rule_aliases.push(None);
                        }
                    }
                }
                rt.job.set_crown_aliases(rule_aliases);
            }
            mark("crowns drawn in fronds", 0.35);
            // (the far forests, where no scattered object is stamped)
            if self.options.far_canopy {
                let (mut rules, water) = (rt.job.canopy_rules(), rt.job.water_zone());
                // (an entry of their own for their crowns, made air near the eye: `farCrownAir`)
                let mut map: rustc_hash::FxHashMap<u8, u8> = rustc_hash::FxHashMap::default();
                for c in &mut rules {
                    c.entry = *map.entry(c.entry).or_insert_with(|| {
                        let slot = slots.next().unwrap_or(c.entry);
                        if slot != c.entry {
                            self.far_crowns.push((c.entry, slot));
                        }
                        slot
                    });
                }
                #[cfg(not(target_arch = "wasm32"))]
                if std::env::var_os("TP_CANOPY_REPORT").is_some_and(|v| v == "1") {
                    report = Some(map);
                }
                rt.gpu_gen.set_canopy_debug(&rules, water, crate::tree_lod::STAMPED_MOST + 1, mask);
            }
        }
        self.flag_crowns(queue);
        if let Some(mask) = self.canopy_mask.as_mut() {
            mask.finish(&self.palette, &self.params);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(colours) = report {
            let mut rows: Vec<_> = colours.into_iter().collect();
            rows.sort_unstable();
            for (source, entry) in rows {
                eprintln!("{}", canopy_colour(&self.palette, &self.params, source, entry));
            }
        }
        self.objects.crowns = raw_crowns;
        self.objects.crown_aliases.clone_from(&self.crowns);
        self.tree_lod.set_crowns(device, &self.crowns);
        // (where no budget is given the atlas may hold twice as many layers, which few lands fill)
        let layers = if self.options.atlas_most.is_some() { self.atlas.most_layers } else { self.atlas.most_layers.min(96) };
        self.tree_lod.reserve(layers);

        mark("terrain tree reset", 0.5);
        // (the scene before's objects freed on a thread of their own: `ville`'s took 20 s on this one)
        crate::drop_later(self.objects.take());
        mark("objects cleared", 0.5);
        // The traversal resolves a crown to its source before the region or model reads its look.
        self.objects.table_aliases.clear();
        self.objects.region_layout = None;
        self.region_map = None;
        if let Some(rt) = self.tree_lod.terrain.as_ref() {
            let spec = rt.job.spec.clone();
            if let (Some(_), Some(e)) = (spec.palettes.as_ref().filter(|p| !p.is_empty()), spec.extent.as_ref()) {
                let at = |c: i32, a: usize| spec.origin[a] + f64::from(c) * 0.64;
                let layout = crate::own::RegionLayout::over([at(e.min[0], 0), at(e.min[1], 2)], [at(e.max[0], 0), at(e.max[1], 2)], 1024, 2.0);
                self.objects.region_layout = Some(layout);
                let (seed, prefabs, palette, parts) = (rt.job.seed, rt.job.prefabs.clone(), rt.job.palette.clone(), rt.job.relief_parts());
                let make = move || {
                    let mut job = tp_scene::TerrainChunkJob::new(spec, seed, prefabs, palette);
                    job.set_relief_parts(parts);
                    let _ = job.warm_probe();
                    job.region_map(layout.lo, layout.cell, layout.n)
                };
                let (tx, rx) = std::sync::mpsc::channel();
                #[cfg(not(target_arch = "wasm32"))]
                let _ = std::thread::Builder::new().name("tp-region-map".into()).spawn(move || drop(tx.send(make())));
                #[cfg(target_arch = "wasm32")]
                let _ = tx.send(make());
                self.region_map = Some(rx);
            }
        }
        self.objects.set_palette(&self.palette, self.surfaces.world_tiles());
        self.objects
            .load_built(built, &mut self.tree_lod.store, &self.palette, Some(&scene.volumes));
        self.shadow_boxes = Default::default();
        self.skins.clear();
        self.object_lights.clear();

        // In closed indoor scenes with emissive ceiling panels (like `lab`), ensure bright room
        // point lights illuminate the scene even when ceiling voxels are spread across one object.
        self.room_light = (self.env.indoor && self.objects.lights_now().next().is_none()).then(|| ScenePointLight {
            position: [0.0, 2.85, 0.0],
            color: [2.2, 2.1, 1.95],
            radius: 7.5,
        });
        self.refresh_point_lights();

        mark("objects built", 0.9);
        // 5. Reset lighting cascades, grids, transient effects/particles, clouds, and temporal history.
        self.effects.state = crate::effects::EffectsState::default();
        self.particles.clear();
        self.bullets.clear();
        self.lighting.invalidate_for_scene();
        self.post.reset_history(queue);
        self.clouds.reset();

        mark("lighting and history reset", 0.9);
        let camera = Camera::from_scene(scene, self.tree_lod.terrain.as_ref());

        // Initial upload of object trees + root terrain nodes around the spawn camera.
        let (detail_scale, reach_cm) = (self.detail_scale_now(), self.reach_now() * 100.0);
        // (the normals of the bricks it selects made on all threads first: one by one in the selection, `test-castle`'s took 2.9 s)
        self.objects.make_wanted_normals(camera.eye, DEFAULT_DETAIL_RAD * detail_scale, reach_cm, &self.palette);
        mark("objects' normals", 0.95);
        self.objects.note_room(&self.atlas);
        self.objects.update(
            &mut self.tree_lod.store,
            camera.eye,
            DEFAULT_DETAIL_RAD * detail_scale,
            reach_cm,
            &self.palette,
            device,
            queue,
        );
        mark("first selection of the objects", 0.97);
        self.tree_lod.sun_dirty_boxes.append(&mut self.objects.sun_boxes);
        self.shadow_boxes.track(&self.objects.entries, None);
        self.tree_lod
            .sync_nodes(device, queue, &mut self.atlas, 0, true);
        self.atlas.flush(device, queue);

        mark("first upload", 1.0);
        Ok(camera)
    }

    /// The wind of this image told to the leaves that lean in it (`leaning.rs`). Whether any does.
    fn lean_plants(&mut self, eye: [f64; 3], time: f64) -> bool {
        let p = &self.params;
        let Some(land) = self.tree_lod.terrain.as_ref() else { return false };
        let wind = crate::leaning::Wind { speed: [p.wind[0], p.wind[1]], gust: p.wind[2], phases: [p.wind_phase[0], p.wind_phase[1]], swings: self.kinds.swings };
        self.leaning.frame(eye, time, wind, self.options.lean_plants, |x, z| land.job.height_at_scale(x, z, 100))
    }

    /// How much each matter of the plants there are sways: its leaves' look (`look.sway`), and as the most of them the twigs of a plant one goes through.
    fn sways(&self, bending: [u64; 4]) -> [f32; 256] {
        let p = &self.params;
        let mut out = [0.0f32; 256];
        for rule in self.tree_lod.terrain.as_ref().map_or(&[][..], |t| t.job.plant_matters()) {
            let of = |e: &usize| rule[e >> 6] >> (e & 63) & 1 == 1;
            let own = |e: usize| if p.entries[e][3] as u32 & 8 != 0 { p.looks[4 * p.entries[e][0] as usize + 3][3] } else { 0.0 };
            let most = (0..256).filter(of).map(own).fold(0.0, f32::max);
            for e in (0..256).filter(of) {
                let twig = p.entries[e][3] as u32 & 16 != 0 && bending[e >> 6] >> (e & 63) & 1 == 1;
                out[e] = out[e].max(if twig { most } else { own(e) });
            }
        }
        out
    }

    /// The plants' matters marked in the palette's table (`entries[e].w`), as their designs are made: 32 the wood of those one goes through, pushed aside with their
    /// leaves; 128 what leans in the wind, 131072 that of it that sways the less.
    fn mark_plants(&mut self, queue: &wgpu::Queue) {
        const MARKS: u32 = 32 | 128 | 131_072;
        let now = self.tree_lod.terrain.as_ref().map_or([0; 4], |t| t.job.bending_matters());
        let there = self.tree_lod.terrain.as_ref().map_or(&[][..], |t| t.job.plant_matters());
        let wanted = |e: usize, p: &GpuParams, kinds: &crate::leaning::Kinds| {
            let wood = if now[e >> 6] >> (e & 63) & 1 == 1 && p.entries[e][3] as u32 & 16 != 0 { 32 } else { 0 };
            wood | [0, 128, 128 | 131_072][usize::from(kinds.of[e])]
        };
        // (the table written again since: its marks with it)
        if now == self.bending && there == self.kinds_of && (0..256).all(|e| self.params.entries[e][3] as u32 & MARKS == wanted(e, &self.params, &self.kinds)) {
            return;
        }
        self.kinds_of = there.to_vec();
        self.bending = now;
        self.kinds = crate::leaning::Kinds::of(&self.sways(now));
        for e in 0..256 {
            let w = self.params.entries[e][3] as u32;
            self.params.entries[e][3] = (w & !MARKS | wanted(e, &self.params, &self.kinds)) as f32;
        }
        queue.write_buffer(&self.param_buf, GPU_PARAMS_HEAD_BYTES as u64, bytemuck::cast_slice(&self.params.entries));
        self.flag_crowns(queue);
    }

    /// Terrain-only flags and source bytes, uploaded at palette or bending changes.
    fn flag_crowns(&mut self, queue: &wgpu::Queue) {
        self.params.map_crowns(&self.crown_aliases, &self.far_crowns);
        if let Some(mask) = &self.canopy_mask { mask.flag(&mut self.params); }
        queue.write_buffer(&self.param_buf, std::mem::offset_of!(GpuParams, crown_rows) as u64, bytemuck::cast_slice(&self.params.crown_rows));
    }

    /// Pre-populate terrain LOD bricks, splat map, and shadow cascades around `camera` before
    /// capturing screenshots or starting interactive play (`rounds` = 6..12 gives crisp terrain).
    pub fn warm_up(
        &mut self,
        ctx: &GpuContext,
        camera: &Camera,
        width: u32,
        height: u32,
        rounds: usize,
    ) -> Result<(), RenderError> {
        self.warm_up_told(ctx, camera, width, height, rounds, &mut |_| ())
    }

    /// The same, `told` how much of it is done (0 to 1) after each round: of its rounds or of its time, whichever ends first.
    pub fn warm_up_told(
        &mut self,
        ctx: &GpuContext,
        camera: &Camera,
        width: u32,
        height: u32,
        rounds: usize,
        told: &mut dyn FnMut(f32),
    ) -> Result<(), RenderError> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let detail = self.detail_rad(camera, height);
        let reach_cm = self.reach_now() * 100.0;
        let fwd = camera.forward();
        let warm_frustum = WarmFrustum::new(
            camera.right(),
            camera.up(),
            camera.tan_half_fov() as f64,
            width.max(1) as f64 / height.max(1) as f64,
        );

        let start = std::time::Instant::now();
        // (`TP_LOAD_TRACE`: each round's parts on stderr, ms)
        let trace = std::env::var_os("TP_LOAD_TRACE").is_some();
        let mut rounds_done = 0;
        // (the ground about the eye, which its maps of matters and grass read place after place: a given relief's tiles there, on every thread)
        if let Some(t) = &self.tree_lod.terrain {
            const ABOUT: f64 = 66.0;
            t.job.prepare_heights([camera.eye[0] - ABOUT, camera.eye[2] - ABOUT], [camera.eye[0] + ABOUT, camera.eye[2] + ABOUT], 1);
        }
        // (the normals of the objects' bricks it selects made on all threads first, as the load's)
        self.objects.make_wanted_normals(camera.eye, self.tree_lod.effective_detail(detail), reach_cm, &self.palette);
        for r in 0..rounds {
            let t0 = std::time::Instant::now();
            self.tree_lod.note_room(&self.atlas);
            let n_gen = self.tree_lod.step_terrain(
                ctx,
                camera.eye,
                fwd,
                detail,
                reach_cm,
                2048,
                self.frame,
                Some(warm_frustum),
            )?;
            let t1 = std::time::Instant::now();
            let eff_detail = self.tree_lod.effective_detail(detail);
            self.objects.note_room(&self.atlas);
            self.objects.update(
                &mut self.tree_lod.store,
                camera.eye,
                eff_detail,
                reach_cm,
                &self.palette,
                device,
                queue,
            );
            let t2 = std::time::Instant::now();
            self.tree_lod.sun_dirty_boxes.append(&mut self.objects.sun_boxes);
            self.tree_lod
                .sync_nodes(device, queue, &mut self.atlas, self.frame, true);
            self.atlas.flush(device, queue);
            self.surfaces.update_splat(
                device,
                queue,
                camera.eye,
                self.tree_lod.terrain.as_ref(),
                self.env.sea_level,
                16_384,
            );
            // (and the regional objects' nodes asked of their samplers back: their trees wait for them)
            let busy = self.objects.regional_busy();
            if trace {
                let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
                eprintln!(
                    "    warm_up round {r}: terrain {:.1} ms ({n_gen} nodes), objects {:.1} ms, upload {:.1} ms; {busy} regional nodes asked",
                    ms(t0, t1),
                    ms(t1, t2),
                    ms(t2, std::time::Instant::now())
                );
            }
            rounds_done = r + 1;
            told((rounds_done as f64 / rounds as f64).max(start.elapsed().as_secs_f64() * 1000.0 / self.options.warm_ms).min(1.0) as f32);
            if r > 0 && n_gen == 0 && busy == 0 || start.elapsed().as_secs_f64() * 1000.0 > self.options.warm_ms {
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if busy > 0 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        if trace {
            eprintln!(
                "    warm_up ended after {rounds_done} rounds, {:.0} ms: {} tree nodes, {} regional nodes sampled",
                start.elapsed().as_secs_f64() * 1e3,
                self.tree_lod.store.count,
                self.objects.regional_received()
            );
        }
        if let (true, Some(rt)) = (self.options.foliage, self.tree_lod.terrain.as_mut()) {
            self.foliage.warm_up(rt, camera.eye);
        }
        self.ensure_targets(device, width, height, width, height);
        self.shadow_boxes.track(&self.objects.entries, None);
        self.lighting.mark_sun_dirty();
        self.ask_close(device, true)
    }

    /// The lighting of the matters seen close, if the scene asks for any: asked of a thread, or waited for (`now`). Made at the first image, it held
    /// the game for two seconds after its load.
    fn ask_close(&mut self, device: &wgpu::Device, now: bool) -> Result<(), RenderError> {
        let toon = usize::from(self.options.style.cel > 0.0 && self.options.view_mode < 3);
        if self.close_up.wanted {
            self.close_pipes[toon].ready(device, &mut self.shaders, [&self.ray_layout, &self.ray_view_layout], RAYS[toon], true, now)?;
        }
        Ok(())
    }

    /// Sync a live simulation object's world pose `[x, y, z]` + quaternion `[x, y, z, w]` without
    /// rebuilding its brick tree.
    /// A blast's shock wave at `p` (`planner.ts:shockwave`): its front growing to `radius` m in 0.7 s, pushing the image out by up to
    /// `strength` of its height near it; `now`: the effects' clock (s, the time given to `render_frame`). 8 at most.
    /// The scene's fog and atmosphere as they are drawn (`weather_frame::Atmosphere`, a panel's).
    pub fn atmosphere(&self) -> crate::weather_frame::Atmosphere {
        let e = &self.env;
        crate::weather_frame::Atmosphere {
            view_distance: e.view_distance,
            fog_start: e.fog_start_frac,
            fog_density: e.fog_density,
            fog_height: e.fog_height,
            fog_falloff: e.fog_falloff,
            fog_height_density: e.fog_height_density,
            scatter: e.scatter,
            scatter_g: e.scatter_g,
        }
    }

    /// Change the fog and atmosphere live (the oracle's `setEnvironment` from `weather-panel.ts`); the terrain's reach stays the
    /// load's (`options.view_distance_m`, at a reload).
    pub fn set_atmosphere(&mut self, a: &crate::weather_frame::Atmosphere) {
        let e = &mut self.env;
        (e.view_distance, e.fog_start_frac, e.fog_density) = (a.view_distance, a.fog_start, a.fog_density);
        (e.fog_height, e.fog_falloff, e.fog_height_density, e.scatter, e.scatter_g) =
            (a.fog_height, a.fog_falloff, a.fog_height_density, a.scatter, a.scatter_g);
    }

    /// The world's weather when its events changed (`weather/v1`; the page's `world.weather.setEvents(m.weather)`, by the weather's
    /// `revision`): the frame's weather is then the world's, its rain, snow and bolts those the world simulates (the same flashes
    /// from the same events, seed and time). A scene without weather has one once events arrive, none when they are cleared again.
    pub fn sync_weather(&mut self, world: &tp_scene::weather::Weather) {
        if world.revision == self.weather_revision {
            return;
        }
        self.weather_revision = world.revision;
        match self.weather.as_mut() {
            Some(w) => w.set_events(world.events.clone()),
            None => self.weather = Some(world.clone()),
        }
        if !self.weather.as_ref().is_some_and(|w| w.active()) {
            self.weather = None;
            crate::weather_frame::reset_weather_params(&mut self.params);
            self.weather_now = WeatherFrame::default();
        self.leaning.forget();
        }
    }

    /// A short light at `p` (`planner.ts:flash`, an explosion: `[6, 3.6, 1.6]`, 6 m, 0.35 s by default): its colour, radius (m)
    /// and length (s), fading out from `now` (the effects' time, s).
    pub fn flash(&mut self, p: [f64; 3], color: [f32; 3], radius: f32, duration: f64, now: f64) {
        self.flashes.push((p, color, radius, now, duration));
        if self.flashes.len() > 8 {
            self.flashes.remove(0);
        }
    }

    pub fn shockwave(&mut self, p: [f64; 3], radius: f64, strength: f64, now: f64) {
        let waves = &mut self.post.shockwaves;
        waves.push(crate::post::Shockwave { p, start: now, radius, strength, duration: 0.7 });
        if waves.len() > 8 {
            waves.remove(0);
        }
    }

    /// The particles to draw (`PARTICLE_FLOATS` floats each: `tp_world`'s debris and grains in flight), until the next call.
    pub fn set_particles(&mut self, ctx: &GpuContext, data: &[f32]) {
        self.particles.set(&ctx.device, &ctx.queue, data);
    }

    pub fn sync_object_pose(&mut self, id: &str, position: [f64; 3], rotation: [f64; 4]) -> bool {
        // (drawn by its pose: a body, whose shadow may be traced at each frame near the eye)
        self.shadow_boxes.body(id);
        self.objects.sync_pose(id, position, rotation)
    }

    /// The lights the world's objects carry (a placed torch's), where they are now, each with its object's id: an object with one is
    /// lit by it and not by its glowing cells (the oracle's `o.light ?? emissiveLight(o)`). The list given replaces the last.
    pub fn set_object_lights(&mut self, lights: impl IntoIterator<Item = (String, ScenePointLight)>) {
        self.object_lights.clear();
        self.object_lights.extend(lights);
    }

    /// This frame's lights (`point_lights`): the world's objects' own, every other object's glow where it is now, the room's light.
    /// In the same order from frame to frame: the light grids start again when their list changes.
    fn refresh_point_lights(&mut self) {
        self.point_lights.clear();
        self.point_lights.extend(self.object_lights.iter().map(|(_, l)| l.clone()));
        let own: rustc_hash::FxHashSet<&str> = self.object_lights.iter().map(|(id, _)| id.as_str()).collect();
        self.point_lights.extend(self.objects.lights_now().filter(|(id, _)| !own.contains(id)).map(|(_, l)| l));
        self.point_lights.extend(self.room_light.clone());
        let held = self.grid_lights.len() == self.point_lights.len()
            && self.grid_lights.iter().zip(&self.point_lights).all(|(g, l)| {
                g.radius == l.radius && DVec3::from_array(g.position).distance_squared(DVec3::from_array(l.position)) < 0.08 * 0.08
            });
        if !held {
            self.grid_lights.clone_from(&self.point_lights);
        }
    }

    /// Insert or update a live simulation object's voxel volume and mark shadows dirty.
    pub fn upsert_object_volume(
        &mut self,
        id: String,
        vol: SparseVolume,
        position: [f64; 3],
        rotation: [f64; 4],
        smooth: Option<bool>,
    ) -> bool {
        let changed = self.objects.upsert_volume(
            id,
            vol,
            position,
            rotation,
            smooth,
            &mut self.tree_lod.store,
            &self.palette,
        );
        changed
    }

    /// Object `id` drawn again from the world's volume `vol` (its revision changed): by the bricks that changed when it is drawn from a
    /// volume of the same size (`ObjectTrees::update_volume`), else built whole (`upsert_object_volume`).
    pub fn update_object_volume(&mut self, id: &str, vol: &SparseVolume, position: [f64; 3], rotation: [f64; 4]) -> bool {
        if self.objects.update_volume(id, vol, position, rotation, &mut self.tree_lod.store, &self.palette) {
            return true;
        }
        self.upsert_object_volume(id.to_string(), vol.clone(), position, rotation, None)
    }

    /// The objects of the last image's tiles: what telling them took (ms), how many a tile, the share of the tiles that have none, the nodes looked into.
    pub fn tile_objects_told(&self) -> (f64, f64, f64, usize) {
        let tiles = self.object_tiles_cpu.len().max(1) as f64;
        (self.tile_ms, self.tile_lists.words.len() as f64 * 0.5 / tiles, self.view_tiles_alone as f64 / tiles, self.tile_lists.nodes)
    }

    /// Object `id` of the world drawn as its volume `vol` is now, new or changed, from the next image on. Cut in pieces, it is drawn as it was until they are fine
    /// enough, each told in the same way under its name and a number of its own (`SceneObjectsGpu::sync_volume`).
    pub fn sync_object_volume(&mut self, id: &str, vol: &std::sync::Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4]) -> bool {
        self.objects.sync_volume(id, vol, position, rotation)
    }

    /// Scattered object `o` of the world, no longer as the terrain's tree stamps it: its volume and pose now, `changed` since the last
    /// call, `moving` when it fell. Its own tree is made aside, drawn once whole, and only then taken out of the terrain's
    /// (`SceneObjectsGpu::leave`, the oracle's `unstampWhole`).
    pub fn draw_scattered(&mut self, o: &Stamped, vol: &std::sync::Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4], changed: bool, moving: bool) {
        if !self.tree_lod.unstamped(&o.id) {
            if !self.objects.leaves(&o.id) {
                self.tree_lod.foresee(o);
            }
            if self.objects.leave(o, vol, position, rotation, &self.palette) {
                return;
            }
        }
        if changed {
            self.sync_object_volume(&o.id, vol, position, rotation);
        } else if moving {
            self.sync_object_pose(&o.id, position, rotation);
        }
    }

    /// The world's edited bricks of regional object `id` drawn as they are (`bricks`: level 0, their content; `take_regional_edits`;
    /// `dims`: the object's now): its tree reduced again over them, never rebuilt. False when `id` is not drawn as a regional object.
    pub fn edit_regional_object(
        &mut self,
        id: &str,
        bricks: Vec<(tp_voxel::BrickKey, tp_voxel::NodeContent)>,
        dims: [i32; 3],
    ) -> bool {
        let changed = self.objects.edit_regional(id, bricks, dims, &mut self.tree_lod.store, &self.palette);
        if changed {
            self.lighting.mark_sun_dirty();
        }
        changed
    }

    /// A regional object the world made at run time (a player's construction) drawn: its tree from `generator` (its design, none for
    /// a construction), fed by its edited bricks ([`Self::edit_regional_object`]). False when it is drawn already.
    pub fn add_regional_object(
        &mut self,
        id: String,
        generator: std::sync::Arc<dyn tp_voxel::VoxelGenerator + Send + Sync>,
        dims: [i32; 3],
        position: [f64; 3],
        rotation: [f64; 4],
    ) -> bool {
        self.objects.add_regional(id, generator, dims, position, rotation, &mut self.tree_lod.store, &self.palette)
    }

    /// Whether `id` is drawn as a regional object (its tree sampled, fed by its edited bricks, never by its world volume).
    pub fn is_regional_object(&self, id: &str) -> bool {
        self.objects.is_regional(id)
    }

    /// Remove a destroyed/removed simulation object from the rendered scene.
    pub fn remove_object(&mut self, id: &str) -> bool {
        self.objects.remove_by_id(id, &mut self.tree_lod.store)
    }

    /// Synchronize 64-voxel-aligned particle-water iso-surface clusters (`__fluid_<key>`) with
    /// the rendered object table. Skips all work when `revision` is unchanged.
    pub fn sync_fluid_clusters(
        &mut self,
        revision: u64,
        clusters: &[tp_physics::ClusterVolume],
    ) {
        if self.fluid_cluster_rev == Some(revision) {
            return;
        }
        let mut next_ids: Vec<String> = Vec::with_capacity(clusters.len());
        let mut next_set: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        for c in clusters {
            let id = format!("__fluid_{}", c.key);
            next_set.insert(id.clone());
            next_ids.push(id);
        }
        let old_ids = std::mem::take(&mut self.fluid_cluster_ids);
        for old in old_ids {
            if !next_set.contains(&old) {
                self.remove_object(&old);
            }
        }
        for (id, c) in next_ids.iter().zip(clusters.iter()) {
            let rot = [0.0, 0.0, 0.0, 1.0];
            if !self.objects.update_volume(
                id,
                &c.volume,
                c.position,
                rot,
                &mut self.tree_lod.store,
                &self.palette,
            ) {
                self.upsert_object_volume(
                    id.clone(),
                    c.volume.clone(),
                    c.position,
                    rot,
                    Some(true),
                );
            }
        }
        self.fluid_cluster_ids = next_ids;
        self.fluid_cluster_rev = Some(revision);
    }

    /// Hot-reload any changed `.wgsl` shaders reported by [`crate::HotReloader`].
    /// Returns per-shader status strings (`Ok(name)` or `Err(msg)`), keeping last-good pipelines on error.
    pub fn reload_shaders(
        &mut self,
        ctx: &GpuContext,
        events: &[ReloadEvent],
    ) -> Vec<Result<String, String>> {
        let device = &ctx.device;
        let mut results = Vec::new();
        for ev in events {
            let ReloadEvent::Shader { name, .. } = ev else {
                continue;
            };
            match self.shaders.reload(device, name) {
                Ok(false) => continue,
                Err(e) => {
                    results.push(Err(format!("{name}.wgsl: {e}")));
                    continue;
                }
                Ok(true) => {}
            }
            let rebuild = match name.as_str() {
                "view_tile_compute" => {
                    build_view_tile_pipe(
                        device,
                        &mut self.shaders,
                        "view_tile_compute",
                        &self.ray_layout,
                        &self.view_tile_layout,
                    )
                    .map(|p| self.view_tile_pipe = p)
                }
                "view_tile_compute_smooth" => {
                    build_view_tile_pipe(
                        device,
                        &mut self.shaders,
                        "view_tile_compute_smooth",
                        &self.ray_layout,
                        &self.view_tile_layout,
                    )
                    .map(|p| self.view_tile_smooth_pipe = p)
                }
                "ray_phase42" => {
                    if let (Ok(a), Ok(b)) = (TilePass::shadow_rays(device, &mut self.shaders, &self.ray_layout), TilePass::close_up(device, &mut self.shaders, &self.ray_layout)) {
                        self.tile_passes = [a, b];
                    }
                    build_ray_pipe(device, &mut self.shaders, &self.ray_layout, &self.ray_view_layout)
                        .map(|p| (self.ray_pipe, self.skin_pipes[0], self.close_pipes[0]) = (p, RayPipe::of(true), RayPipe::of(false)))
                }
                "ray_phase42_toon" => {
                    build_ray_pipe_of(device, &mut self.shaders, &self.ray_layout, &self.ray_view_layout, "ray_phase42_toon")
                        .map(|p| (self.ray_toon_pipe, self.skin_pipes[1], self.close_pipes[1]) = (p, RayPipe::of(true), RayPipe::of(false)))
                }
                "sun_map_far" | "sky_grid" | "bounce" | "normals" | "surface_fit" | "beam" | "volume" => {
                    self.lighting
                        .reload_shader(device, &mut self.shaders, &self.ray_layout, name)
                }
                "tiles" | "tile_bake" | "tile_mip" => {
                    self.surfaces.reload_shader(device, &mut self.shaders, name)
                }
                "skin_pose" | "skin_draw" | "skin_shadow" | "cloth" => self.skins.reload(device, &mut self.shaders),
                "view_depth" | "taa" | "edge_aa" | "meter" | "bloom" | "post_default" => {
                    self.post.reload_shader(device, &mut self.shaders, name)
                }
                _ => Ok(()),
            };
            match rebuild {
                Ok(()) => results.push(Ok(name.clone())),
                Err(e) => results.push(Err(format!("{name}.wgsl pipeline: {e}"))),
            }
        }
        results
    }

    #[inline]
    fn detail_rad(&self, camera: &Camera, height: u32) -> f64 {
        // Match oracle `DEFAULT_DETAIL_RAD` floor (`height >= 890` reference -> 0.002003 rad at 48° FOV)
        // so 720p windows keep full oracle LOD density and 1080p/1440p scale sharper automatically.
        let h = height.max(890) as f64;
        (2.0 * camera.tan_half_fov() as f64 / h * 2.0) * self.detail_scale_now().max(0.25)
    }

    /// The LOD scale drawn: the player's, coarser by the frame budget's steps.
    pub fn detail_scale_now(&self) -> f64 {
        self.budget.effective_detail_scale(&self.options.budget, self.options.detail_scale)
    }

    /// The fine reach drawn (m): the player's, shorter by the frame budget's steps, and pulled in as the atlas strains (its pressure
    /// over 1: down to half at 2). The atlas's pressure relaxes the detail beyond the reach (`effective_detail`), never within it,
    /// where every node is split to 1 cm: with tp-app's 10 m in a forest, a full atlas could free no row near the eye and a dig's
    /// bricks waited for one, the hole drawn coarse. (The oracle's own reach, 1 to 3 m, never filled it.)
    pub fn reach_now(&self) -> f64 {
        let r = self.budget.effective_reach_m(&self.options.budget, self.options.detail_reach_m);
        r / self.tree_lod.effective_detail(1.0)
    }

    /// Emit the last OS reading and actual atlas state without polling the driver.
    pub fn report_video_memory(&self, mut tell: impl FnMut(&str, f64)) {
        self.video_memory.report(&self.atlas, &mut tell);
        tell("vram.pressure", self.tree_lod.pressure);
        tell("vram.scale", self.tree_lod.memory_scale);
    }

    /// Wait for any pending GPU timestamp ring slots and return the latest timings snapshot.
    pub fn drain_timings(&mut self, ctx: &GpuContext) -> FrameTimings {
        self.timer.collect_sync(ctx).clone()
    }

    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        trace_width: u32,
        trace_height: u32,
        out_width: u32,
        out_height: u32,
    ) {
        let tw = trace_width.max(1);
        let th = trace_height.max(1);
        if tw != self.rt_w || th != self.rt_h {
            let (va, vb, hd, dt, sc, scc, lc, otb) = create_frame_targets(device, tw, th);
            self.view_a = va;
            self.view_b = vb;
            self.hit_depth = hd;
            self.depth_tex = dt;
            self.scene_tex = sc;
            self.scene_copy_tex = scc;
            self.light_caches = lc;
            self.object_tiles_buf = otb;
            let tiles = (tw.div_ceil(8) * th.div_ceil(8)) as usize;
            self.object_tiles_cpu.resize(tiles.max(1), 1e30);
            self.rt_w = tw;
            self.rt_h = th;
        }
        self.lighting.ensure_beam_size(device, tw, th);
        self.surfaces.ensure_out_buffer(device, tw, th);
        self.post.ensure_size(device, out_width.max(1), out_height.max(1));
    }

    /// Build a Group 0 bind group (`ray_layout`) with explicit resource choices to prevent RW hazards.
    fn build_ray_group(
        &self,
        device: &wgpu::Device,
        beam_tex: &wgpu::Texture,
        light_read_tex: &wgpu::Texture,
        sun_near_tex: &wgpu::Texture,
        sun_far_tex: &wgpu::Texture,
    ) -> wgpu::BindGroup {
        let d2a = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tp-ray-bg0"),
            layout: &self.ray_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.objects.objects_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.objects.hierarchy_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 4, resource: self.atlas.atlas_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.atlas.subblocks_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 6, resource: self.tree_lod.tree_nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.tree_lod.tree_roots_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.atlas.tree_normals_tex.create_view(&d2a)) },
                wgpu::BindGroupEntry { binding: 9, resource: self.tree_lod.tree_asked_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.tree_lod.tree_masks_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&beam_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 12, resource: self.objects.slots_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&light_read_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 14, resource: self.atlas.light_bake_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&self.lighting.fine_grid.view_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::Sampler(&self.lighting.sky_sampler) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&sun_near_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&self.lighting.coarse_grid.view_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&sun_far_tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&self.skins.shadows().unwrap_or(&self.lighting.torch_maps).create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(&self.atlas.tree_surface_tex.create_view(&d2a)) },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.lighting.fine_grid.bounce_view.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&self.atlas.tree_ao_tex.create_view(&d2a)) },
            ],
        })
    }

    /// Execute one complete frame into `target_view` (`width × height`) and return telemetry stats.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        ctx: &GpuContext,
        camera: &Camera,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        time_s: f32,
    ) -> Result<RenderStats, RenderError> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let w = width.max(1);
        let h = height.max(1);
        // (pixel art, phase 36.3: the rays traced at the canvas's pixels over `pixel_size`, rounded up, without the jitter, the TAA,
        // the reconstruction nor any anti-aliasing; its own final pass shows the middle of their blocks)
        let pixel = self.options.style.pixel_size >= 1 && self.options.view_mode < 3;
        let taa_on = self.options.post.aa_mode == AaMode::Taa && !pixel;
        let reconstructed = taa_on && self.options.view_mode < 3 && self.options.post.reconstruct;
        // (the frame budget, `VoxelRenderer.budget`: the GPU time of the last frames; the resolution follows it only where the TAA
        // rebuilds the image at the canvas's size, the tree's detail in every mode)
        let best = self.options.post.reconstruct_scale;
        self.budget.coarse_left = self.tree_lod.coarse_left();
        self.budget.frame(&self.options.budget, self.frame, self.last_load, best, reconstructed);
        (self.tree_lod.fine_parents, self.tree_lod.most_parents) = self.budget.parents(&self.options.budget);
        let scale = if reconstructed {
            self.budget.resolution(&self.options.budget, best).clamp(0.5, 1.0)
        } else {
            1.0
        };
        let (tw, th) = if pixel {
            let n = self.options.style.pixel_size.max(1);
            (w.div_ceil(n).max(1), h.div_ceil(n).max(1))
        } else if scale < 0.995 {
            (
                ((w as f32 * scale).round() as u32).clamp(64, w),
                ((h as f32 * scale).round() as u32).clamp(64, h),
            )
        } else {
            (w, h)
        };
        self.ensure_targets(device, tw, th, w, h);

        let detail = self.detail_rad(camera, h);
        let reach_cm = self.reach_now() * 100.0;
        let fwd = camera.forward();
        let right = camera.right();
        let up = camera.up();
        let fov = camera.tan_half_fov();

        // 1. Update brick-atlas pressure, step terrain brick-tree LOD (non-blocking async),
        //    update object brick trees, stage atlas bricks, and step splat map.
        let t_cpu0 = std::time::Instant::now();
        // (lying snow as matter in the terrain render tree, phase 32.4: `simulation-client.ts:249`)
        let snow_cm = self
            .weather
            .as_mut()
            .map_or(0, |w| (w.snow_depth(time_s as f64) + 0.5).floor() as i32);
        self.tree_lod.set_snow(snow_cm, Some(camera.eye));
        // (the atlas within what the game lets it grow to)
        // (when it changes alone: what a test set by hand stays)
        self.video_memory.apply(ctx, &mut self.atlas, self.options.atlas_most);
        self.tree_lod.note_room(&self.atlas);
        // Match the projected image with extra lateral room for turns.
        self.tree_lod.near_view = Some(WarmFrustum::new(
            camera.right(), camera.up(), camera.tan_half_fov() as f64 * 1.12, tw as f64 / th.max(1) as f64,
        ));
        let generated_nodes = self.tree_lod.step_terrain(
            ctx,
            camera.eye,
            fwd,
            detail,
            reach_cm,
            self.options.max_gen_nodes_per_frame,
            self.frame,
            None,
        )?;
        // (the terrain's edits the world sent, applied for a few ms a frame: `flushEdits`)
        self.tree_lod.flush_terrain_edits(self.options.edit_ms);
        let cpu_step_ms = t_cpu0.elapsed().as_secs_f64() * 1000.0;
        let t_cpu1 = std::time::Instant::now();
        let eff_detail = self.tree_lod.effective_detail(detail);
        let t_part = std::time::Instant::now();
        // (a few ms a frame: `buildMs`; when raised above the default 4 ms budget, scale brick cap too)
        // (and in an image longer than one at 60 a second, as much more while something cut waits: a blow makes images of a tenth of a second)
        let share = self.objects.swap_share();
        if self.frame >= 4 {
            let bricks = if !self.options.object_ms.is_finite() {
                usize::MAX
            } else {
                let most = if self.objects.swapping() { SWAP_BRICKS } else { OBJECT_BRICKS };
                ((self.options.object_ms / 4.0).max(1.0) * share * most as f64).round() as usize
            };
            (self.objects.build_ms, self.objects.build_bricks) = (self.options.object_ms * share, bricks);
        }
        let tree = &self.tree_lod;
        self.objects.take_place(|id| tree.stands(id));
        self.tree_lod.prepare_to_leave();
        // (the bodies near the eye out of the sun's maps, marked in the objects' table: its pass leaves them out)
        self.shadow_boxes.out_of_maps = self.options.sun_bodies;
        self.shadow_boxes.choose(&self.objects.entries, camera.eye);
        self.objects.unmapped.clone_from(&self.shadow_boxes.unmapped);
        // (the characters near the eye by their skins: their parts out of the view's rays alone)
        // (by their parts while the lighting that knows them is still being made: the scene's first images wait for it)
        let toon = self.options.style.cel > 0.0 && self.options.view_mode < 3;
        let mut skins = self.options.skins;
        let close = self.close_up.wanted;
        if skins.on && self.skins.any() {
            skins.on = self.skin_pipes[toon as usize].ready(device, &mut self.shaders, [&self.ray_layout, &self.ray_view_layout], RAYS[toon as usize], close, self.frame < 4)?;
        }
        // (made by a thread since the load, which waited for it: by the plain one meanwhile where a palette that grew is the first to ask)
        if close {
            self.close_pipes[toon as usize].ready(device, &mut self.shaders, [&self.ray_layout, &self.ray_view_layout], RAYS[toon as usize], true, self.frame < 4)?;
        }
        self.close_up.follow_sea(queue, &self.lighting.contact_buf, self.water.sea_cells());
        self.skins.choose(device, &self.palette, &self.objects.entries, camera.eye, fov, th, &skins, self.frame < 4);
        self.objects.unseen.clone_from(&self.skins.unseen);
        let (shadowed, skins_shading) = self.skins.shade(device, self.shadow_boxes.out());
        self.objects.skin_shadowed = shadowed;
        self.objects.temporal_eye = (taa_on && self.options.view_mode < 3 && self.post.prev_cam.valid)
            .then(|| glam::DVec3::from_array(self.post.prev_cam.eye));
        // (a body in cloth wider than its parts, from the next image on)
        self.shadow_boxes.wider = self.skins.clothed().map(|id| (id.to_string(), crate::skins::CLOTH_REACH)).collect();
        self.objects.note_room(&self.atlas);
        self.objects.update(
            &mut self.tree_lod.store,
            camera.eye,
            eff_detail,
            reach_cm,
            &self.palette,
            device,
            queue,
        );
        // (the regions' map once made, and where it starts from the eye: after the slots of this frame are written)
        if let Some(cells) = self.region_map.as_ref().and_then(|r| r.try_recv().ok()) {
            self.objects.set_region_map(&cells);
            self.region_map = None;
        }
        self.objects.region_eye(queue, camera.eye);
        (self.objects.build_ms, self.objects.build_bricks) = (f64::INFINITY, usize::MAX);
        // (the scattered objects drawn as objects from this frame on leave the terrain's tree)
        for o in self.objects.have_left() {
            let replaced = self.objects.takes_place_of(&o.id);
            self.tree_lod.unstamp_as(&o, replaced);
        }
        self.tree_lod.step_parts.objects = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_part = std::time::Instant::now();
        self.tree_lod.sun_dirty_boxes.append(&mut self.objects.sun_boxes);
        // (the objects moved, edited, come or gone since the last frame: their old and new boxes traced again in the sun's maps)
        self.shadow_boxes.track(&self.objects.entries, Some(&mut self.tree_lod.sun_dirty_boxes));
        self.tree_lod.sync_nodes(
            device,
            queue,
            &mut self.atlas,
            self.frame,
            self.frame < 4,
        );
        self.tree_lod.step_parts.nodes = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_part = std::time::Instant::now();
        // (snow's finest nodes, all there now: contact AO again against their updated neighbours, `planner.ts:2941`)
        self.tree_lod.queue_snow_occlusion();
        self.atlas.flush(device, queue);
        self.tree_lod.step_parts.flush = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_part = std::time::Instant::now();
        if self.options.splat {
            let splat_budget = if self.frame < 4 { 2048 } else { 256 };
            self.surfaces.update_splat(
                device,
                queue,
                camera.eye,
                self.tree_lod.terrain.as_ref(),
                self.env.sea_level,
                splat_budget,
            );
        }
        self.tree_lod.step_parts.splat = t_part.elapsed().as_secs_f64() * 1000.0;
        let cpu_sync_ms = t_cpu1.elapsed().as_secs_f64() * 1000.0;
        let t_cpu2 = std::time::Instant::now();

        // 2. Populate `GpuParams` header (camera, sky/sun, fog, atmosphere, lights, tree, jitter).
        // (Halton (2, 3) over 8 frames; reconstructed, over 8 times the window's pixels per traced one: `planner.ts`, 14 frames at
        // 0.75 of a side, 8 at the whole window; the frame budget's resolution counted)
        let jitter = if taa_on {
            let share = if scale < 0.995 { scale as f64 } else { 1.0 };
            let period = ((8.0 / (share * share)).round() as u32).max(8);
            let idx = (self.frame % period) + 1;
            [halton(idx, 2) - 0.5, halton(idx, 3) - 0.5]
        } else {
            [0.0, 0.0]
        };

        let sky = self.lighting.sky_at(
            if self.env.indoor { None } else { self.options.time_of_day },
            self.env.sky,
            self.env.fog,
            self.options.daylight,
        );

        // (the objects' lights where they are now, `planner.ts`: a torch put down or carried lights at once)
        self.refresh_point_lights();
        let p = &mut self.params;
        p.eye = [camera.eye[0] as f32, camera.eye[1] as f32, camera.eye[2] as f32, 0.0];
        p.forward = [fwd[0] as f32, fwd[1] as f32, fwd[2] as f32, 0.0];
        p.right = [right[0] as f32, right[1] as f32, right[2] as f32, 0.0];
        p.up = [up[0] as f32, up[1] as f32, up[2] as f32, 0.0];
        p.sky = [sky.sky[0], sky.sky[1], sky.sky[2], 0.0];
        p.fog_color = [sky.fog[0], sky.fog[1], sky.fog[2], 0.0];
        p.resolution = [tw as f32, th as f32];
        p.fov = fov;
        p.time = time_s % 1000.0;
        p.fog_density = self.env.fog_density;
        p.far_distance = self.env.far_distance;
        p.depth_near = 0.05;
        p.depth_far = self.env.far_distance.max(200.0);
        p.daylight = sky.day;
        p.tree_size = self.objects.bvh_node_count;
        p.selected = -1;
        p.view = self.options.view_mode;
        // (the bullets' segments travelled this frame, `planner.ts:draw`'s `bullets`: their tracers)
        p.bullet_count = self.bullets.len().min(16) as i32;
        for (i, [a, b]) in self.bullets.iter().take(16).enumerate() {
            p.bullet_a[i] = [a[0] as f32, a[1] as f32, a[2] as f32, 0.0];
            p.bullet_b[i] = [b[0] as f32, b[1] as f32, b[2] as f32, 0.0];
        }
        p.smooth_on = 2; // smoothWide (distance-2 normal smoothing on objects, planner.ts parity)
        p.subblock_on = 1;
        p.highlight_on = 0;
        // Beams (12.6): stop at sub-blocks below `beamScale (4) * 8` traced pixels (`planner.ts:4651`).
        p.beam_detail = (4.0 * 8.0 * 2.0 * fov) / (th as f32);

        if self.env.view_distance > 0.0 {
            p.fog_start = self.env.view_distance * self.env.fog_start_frac;
            p.fog_end = self.env.view_distance;
        } else {
            p.fog_start = 0.0;
            p.fog_end = 0.0;
        }

        // Point lights (16 at most): the flashes first, fading (their radius to 0.6 of it, their colour as the square of what is
        // left of them), then the objects' lights nearest the eye, where the objects are now ([`Self::refresh_point_lights`]).
        let now = time_s as f64;
        // (one of a time to come is of a world left since, as a wave's)
        self.flashes.retain(|f| now < f.3 + f.4 && now >= f.3 - 1.0);
        let mut n_lights = 0;
        for f in &self.flashes {
            let k = (1.0 - (now - f.3) / f.4).clamp(0.0, 1.0) as f32;
            p.light_pos[n_lights] = [f.0[0] as f32, f.0[1] as f32, f.0[2] as f32, f.2 * (0.6 + 0.4 * k)];
            p.light_color[n_lights] = [f.1[0] * k * k, f.1[1] * k * k, f.1[2] * k * k, 0.0];
            n_lights += 1;
        }
        let eye = DVec3::from_array(camera.eye);
        let mut nearest: Vec<(f64, &ScenePointLight)> =
            self.point_lights.iter().map(|l| (DVec3::from_array(l.position).distance_squared(eye), l)).collect();
        nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, l) in nearest.into_iter().take(16 - n_lights) {
            p.light_pos[n_lights] = [l.position[0] as f32, l.position[1] as f32, l.position[2] as f32, l.radius];
            p.light_color[n_lights] = [l.color[0], l.color[1], l.color[2], 0.0];
            n_lights += 1;
        }
        p.light_count = n_lights as i32;

        // Sun, sky, horizon, lighting & atmosphere.
        let sun_scale = if self.env.indoor { 0.0 } else { 1.0 };
        p.sun_dir = [sky.light[0], sky.light[1], sky.light[2], 240.0];
        self.shadow_boxes.params(p, camera.eye, self.frame);
        p.sun_color = [
            sky.light_color[0] * sun_scale,
            sky.light_color[1] * sun_scale,
            sky.light_color[2] * sun_scale,
            sky.elevation,
        ];
        p.sky_light = [
            sky.sky_light[0] * (if self.env.indoor { 0.25 } else { 1.0 }),
            sky.sky_light[1] * (if self.env.indoor { 0.25 } else { 1.0 }),
            sky.sky_light[2] * (if self.env.indoor { 0.25 } else { 1.0 }),
            24.0,
        ];
        // lighting = [min_ambient, shadowGrow + 10 * round(100 * shadowGraze), shadowDetail, shadowFar]
        p.lighting = [if self.env.indoor { 0.04 } else { 0.012 }, 4.0 + 10.0 * 50.0, 2.0, 160.0];
        p.jitter = [jitter[0], jitter[1], (self.frame % 64) as f32, if taa_on { 1.0 } else { 2.0 }];
        p.horizon = [sky.horizon[0], sky.horizon[1], sky.horizon[2], sky.stars];
        p.sun = [sky.sun[0], sky.sun[1], sky.sun[2], sky.disc];
        p.extra = [
            1.0,
            if self.env.indoor { 1.0 } else { 0.0 },
            self.options.light_debug as f32,
            1.5 + 40_000.0,
        ];

        // (whether the light grids are there: they hold the terrain's light alone, under a sky. In a scene of objects, taken for there, every pixel traced its sky and its
        // lamps at each image: the pixels' own memory serves it)
        let grids = self.options.light_grid && self.tree_lod.terrain.is_some() && !self.env.indoor;
        let rays_apart = grids && (self.options.view_mode < 3 || self.options.view_mode == 7) && (p.light_count > 0 || p.mover_info[0] > 0.0);
        // Previous frame camera for lightCache reprojection.
        let pc = &self.post.prev_cam;
        p.prev_eye = [
            pc.eye[0] as f32,
            pc.eye[1] as f32,
            pc.eye[2] as f32,
            // (1: the light grids hold the rest, the lamps' and the bodies' rays traced by their own pass, `shadow_rays.rs`)
            if rays_apart {
                1.0
            } else if pc.valid && !grids {
                2.0
            } else {
                0.0
            },
        ];
        p.prev_forward = [pc.forward[0], pc.forward[1], pc.forward[2], pc.fov];
        p.prev_right = [pc.right[0], pc.right[1], pc.right[2], pc.aspect];
        // (w: which tiles trace their light again at this image, one in two in turns, the others showing what their pixels kept. Told 0 at each image, the same tiles always
        // traced, the rest never did: a checkerboard of 32 pixels over the shade after a cut)
        let keeps = p.prev_eye[3] > 1.5;
        p.prev_up = [pc.up[0], pc.up[1], pc.up[2], if keeps { (self.frame % 2) as f32 } else { 0.0 }];
        // (the share of what is traced again, + 10 its eight neighbours averaged, + 100 each pixel keeps its own value and not that average, which spread at each image: the
        // oracle's. At 0, what was traced was thrown away wherever something was kept)
        if keeps {
            p.fog_color[3] = 0.35 + 10.0 + 100.0;
        }

        p.image = [1.0, if self.env.indoor { 0.12 } else { 0.03 }, 1.0, 1.0];
        // (y: 1, or over 1.5 the word of the regions' map in the objects' slots + 2: `regionOf`)
        p.looks_on = [if self.options.whole_highlights { std::f32::consts::PI } else { 1.0 }, self.objects.regions_at().map_or(1.0, |h| 2.0 + h as f32), 1.0, self.options.clear_plants.map_or(0.0, |c| c.told())];
        p.atmosphere = [self.env.fog_height, self.env.fog_falloff, self.env.fog_height_density, 0.0];
        p.scattering = [self.env.scatter, self.env.scatter_g, if self.options.haze { self.env.haze } else { 0.0 }, self.objects.unseen_nodes as f32];
        p.extras = [
            0.25, // polished reflections cutoff roughness (`planner.ts:1436`)
            1.0,
            if self.options.light_grid { self.options.grid_bounce } else { 0.0 },
            self.options.contact_ao,
        ];
        // `grids.x` = gridFade (40 cells = 6.4 m smooth fine->coarse light transition, `planner.ts:1436`).
        // (and `grids.y` the characters whose skin casts their shadow, a bit each by their place among the bodies)
        p.grids = [40.0, skins_shading as f32, 0.0, 0.0];
        p.wet = [0.0, 0.0, 0.0, self.env.variation];

        // Brick tree flags (`planner.ts:4649` exact bitmask):
        // bit 0 = treeAsked, bit 1 = treeFade, bit 2 = treeMasks, bit 3 = objectNormals,
        // bit 4 = beams, bit 5 = clearBoxes, bit 6 = smoothSurface, bit 7 = smoothAll, bit 8 = blockSkip.
        p.tree_flags = 1
            | 2
            | 4
            | 8
            | if self.options.beams { 16 } else { 0 }
            | 32
            | if self.options.smooth_surface { 64 } else { 0 }
            | if self.options.smooth_surface && self.options.smooth_surface_all {
                128
            } else {
                0
            }
            | 256;
        // (bit 9 = crowns: their voxels air to the view's rays up to a distance dithered between bits 16 to 23 and 24 to 30, m)
        if self.options.near_crowns {
            if let Some(dist_m) = self.options.fine_crown_distance_m {
                self.foliage.set_switch_distance(dist_m as f64);
            }
        }
        if self.options.foliage && self.crowns.iter().any(Option::is_some) {
            let (from, to) = self.foliage.crown_range();
            p.tree_flags |= 512 | (from.clamp(0.0, 255.0) as i32) << 16 | (to.clamp(0.0, 127.0) as i32) << 24;
        }
        // The weather of the frame (phase 32): the shaders' numbers, and overcast the sky turned grey and darker.
        if let Some(ref mut w) = self.weather {
            // (a bolt down to the ground's height under it, the generated relief's; with the flashes apart, down to the sea's surface over
            // it, not the seabed: a bolt's pixels have no history in the TAA, and the sea drawn over its part under the surface kept that)
            let terrain = self.tree_lod.terrain.as_ref();
            let sea = self.water.sea_level().filter(|_| self.options.weather.flash_apart);
            let ground = |x: f64, z: f64| {
                let g = terrain.and_then(|t| t.surface_at(x, z)).unwrap_or(0.0);
                sea.map_or(g, |s| g.max(s))
            };
            self.weather_now = weather_frame(
                w,
                &mut self.weather_state,
                &mut self.params,
                camera.eye,
                time_s as f64,
                self.env.view_distance as f64,
                &self.options.weather,
                &ground,
            );
            // (a strike on the ground within 400 m lights the world around it a moment, `planner.ts:lightningFrame`)
            let fresh: Vec<[f64; 3]> =
                self.weather_state.heard.iter().filter(|(s, d)| s.ground && *d < 400.0).map(|(s, _)| [s.x, camera.eye[1], s.z]).collect();
            for at in fresh {
                self.flash(at, [40.0, 40.0, 55.0], 200.0, tp_scene::weather::FLASH_TIME, time_s as f64);
            }
        }
        self.tree_lod.write_params(
            &mut self.params,
            camera.eye,
            detail,
            reach_cm / 100.0,
            self.frame,
        );

        // Plan sun shadow maps (O.4/O.5/O.6/O.7/O.10) & 3D toroidal light grids BEFORE uploading `param_buf` ONCE!
        // Plan 3D toroidal light grids BEFORE `plan_sun_maps` drains `sun_dirty_boxes` so
        // light-grid settling only resets when newly refined/edited bricks overlap the grid AABB.
        let effective_spreads = if self.frame < 10 {
            self.options.light_grid_spreads.max(2)
        } else {
            self.options.light_grid_spreads
        };
        let grid_plan = self.lighting.plan_light_grids(
            queue,
            &mut self.params,
            &self.tree_lod,
            camera.eye,
            &self.grid_lights,
            self.frame,
            self.options.light_grid && !self.env.indoor,
            self.options.grid_bounce,
            effective_spreads,
            self.options.light_grid_coarse_every,
            &self.tree_lod.sun_dirty_boxes,
        );
        let ground_y = self
            .tree_lod
            .terrain
            .as_ref()
            .and_then(|rt| rt.surface_at(camera.eye[0], camera.eye[2]));
        let sun_plan = self.lighting.plan_sun_maps(
            &mut self.params,
            queue,
            camera.eye,
            ground_y,
            self.env.has_terrain,
            self.options.sun_map && !self.env.indoor,
            self.options.sun_range,
            self.options.sun_far_range,
            self.env.sun_map_world,
            self.env.sun_map_wide,
            self.options.sun_fine_range,
            self.options.sun_soft,
            &mut self.tree_lod.sun_dirty_boxes,
            self.frame,
        );

        // Compute per-8×8-tile nearest object distance for `view_tile_compute*.wgsl` at traced size.
        let tiles = (tw.div_ceil(8) * th.div_ceil(8)) as usize;
        self.object_tiles_cpu.resize(tiles, 1e30);
        let t_tiles = std::time::Instant::now();
        self.parted = if self.options.part_plants { crate::partings::seen(&self.partings, camera.eye) } else { Vec::new() };
        if !self.parted.is_empty() || self.options.lean_plants > 0.0 {
            self.mark_plants(queue);
        }
        let leans = self.lean_plants(camera.eye, time_s as f64);
        if leans {
            match &mut self.lean_tiles {
                Some(t) => t.resize(device, [tw, th]),
                none => *none = Some(crate::leaning::LeanTiles::new(device, &mut self.shaders, [tw, th])?),
            }
        }
        if leans || self.params.lean.lean[3] > 0.0 {
            self.params.lean = self.leaning.rows;
            queue.write_buffer(&self.param_buf, std::mem::offset_of!(GpuParams, lean) as u64, bytemuck::bytes_of(&self.params.lean));
        }
        // (the lighting's word of it)
        self.params.wind[3] = self.params.lean.lean[3];
        if !self.parted.is_empty() || self.params.partings[1][3] > 0.0 {
            self.parted_tiles = crate::partings::tiles(&self.parted, camera.eye, [fwd, right, up], fov as f64, [tw, th]);
            self.params.partings = crate::partings::rows(&self.parted, camera.eye, self.parted_tiles[0]);
            queue.write_buffer(&self.param_buf, std::mem::offset_of!(GpuParams, partings) as u64, bytemuck::cast_slice(&self.params.partings));
        }
        let boxes: Vec<[f64; 6]> = self.parted.iter().map(|p| p.bounds()).collect();
        self.objects.compute_object_tiles(
            camera.eye,
            fwd,
            right,
            up,
            fov as f64,
            [jitter[0] as f64, jitter[1] as f64],
            tw,
            th,
            !self.options.tile_objects,
            &boxes,
            &mut self.object_tiles_cpu[..tiles],
        );
        let from = crate::objects::tiles::SeenFrom { eye: camera.eye, forward: fwd, right, up, fov: fov as f64, jitter: [jitter[0] as f64, jitter[1] as f64], width: tw, height: th };
        self.objects.list_tiles(&self.tree_lod.store, &from, self.options.tile_objects, crate::objects::tiles::TILE_ITEMS * tiles, &mut self.object_tiles_cpu, &mut self.tile_lists);
        self.tile_ms = t_tiles.elapsed().as_secs_f64() * 1e3;
        // (the tiles by list: those no object's box reaches first, their count before them)
        let near = &self.object_tiles_cpu;
        let alone = near.iter().filter(|&&d| d >= 1e29).count();
        let words = &mut self.object_tiles_words;
        words.clear();
        words.extend(near.iter().map(|d| d.to_bits()));
        words.push(alone as u32);
        words.extend((0..tiles as u32).filter(|&i| near[i as usize] >= 1e29));
        words.extend((0..tiles as u32).filter(|&i| near[i as usize] < 1e29));
        // (the objects of each, after them)
        words.extend_from_slice(&self.tile_lists.heads);
        words.extend_from_slice(&self.tile_lists.words);
        self.view_tiles_alone = alone;
        queue.write_buffer(
            &self.object_tiles_buf,
            0,
            bytemuck::cast_slice(&self.object_tiles_words),
        );

        // Update SSCS contact shadow uniform (`CS`).
        let contact_u: [f32; 4] = if self.options.contact_shadows {
            [
                self.options.contact_length,
                self.options.contact_steps as f32,
                self.options.contact_thickness,
                self.options.contact_strength,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        queue.write_buffer(&self.lighting.contact_buf, 0, bytemuck::cast_slice(&contact_u));

        // Upload finalized `GpuParams` header ONCE per frame.
        queue.write_buffer(
            &self.param_buf,
            0,
            &bytemuck::bytes_of(&self.params)[..GPU_PARAMS_HEAD_BYTES],
        );

        // 3. Begin command encoding + zero-stall async timestamp profiling.
        self.timer.begin_frame_async(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tp-frame"),
        });

        let light_read_idx = self.light_idx;
        let light_write_idx = 1 - self.light_idx;

        // Clear & read back `treeAsked` hash table every 2 frames so newly visible trees while
        // moving or turning enter the LOD queue immediately without a 4-frame stall.
        let ask_mask = 1u32;
        if (self.frame & ask_mask) == 0 {
            encoder.clear_buffer(&self.tree_lod.tree_asked_buf, 0, None);
        }

        // Build hazard-free Group 0 bind groups referencing the active double-buffered sun cascades.
        let active_near = self.lighting.active_sun_near();
        let active_far = self.lighting.active_sun_far();
        let ray_group_sun = self.build_ray_group(
            device,
            &self.lighting.beam_none,
            &self.light_caches[light_read_idx],
            &self.sun_dummy,
            &self.sun_dummy,
        );
        let ray_group_beam = self.build_ray_group(
            device,
            &self.lighting.beam_none,
            &self.light_caches[light_read_idx],
            active_near,
            active_far,
        );
        let ray_group_main = self.build_ray_group(
            device,
            if self.options.beams {
                &self.lighting.beam_tex
            } else {
                &self.lighting.beam_none
            },
            &self.light_caches[light_read_idx],
            active_near,
            active_far,
        );

        // Pass 1: Queued GPU normals, smooth surface fit (if enabled), and throttled contact AO.
        let ao_budget = if self.frame < 4 { 256 } else { 32 };
        self.lighting.encode_brick_jobs(
            device,
            queue,
            &mut encoder,
            &ray_group_main,
            &mut self.tree_lod,
            &self.atlas,
            self.options.smooth_surface,
            ao_budget,
            &mut self.timer,
        );

        // Pass 2: Sun shadow map cascades (O.7 scroll + tiles + O.10 fade copy).
        if sun_plan.scroll.is_some() || !sun_plan.tiles.is_empty() || sun_plan.fade_copy.is_some() {
            self.lighting.encode_sun_maps(
                device,
                queue,
                &mut encoder,
                &ray_group_sun,
                &sun_plan,
                &mut self.timer,
            );
        }

        // Pass 3: Coarse-then-fine toroidal 3D sky/torch light grids + sunlight bounce.
        if grid_plan.run_coarse || grid_plan.run_fine {
            self.lighting.encode_light_grids(
                &mut encoder,
                &ray_group_main,
                &grid_plan,
                &mut self.timer,
            );
        }

        // Pass 4: 8×8 beam empty-space pre-pass.
        if self.options.beams {
            self.lighting
                .encode_beam(&mut encoder, &ray_group_beam, &mut self.timer);
        }

        // Pass 5: Primary visibility compute pass (`view_tile_compute*.wgsl`) + Depth32Float copy.
        {
            let leaning = self.lean_tiles.as_ref().filter(|_| self.params.lean.lean[3] > 0.0);
            if let Some(t) = leaning {
                encoder.clear_buffer(&t.tiles, 0, None);
            }
            let view_bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-view-tile-bg1"),
                layout: &self.view_tile_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.view_a.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.view_b.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.hit_depth.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 3, resource: self.object_tiles_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&leaning.map_or(&self.no_spans, |t| &t.spans).create_view(&Default::default())) },
                ],
            });
            let ts = self.timer.compute_writes("view");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("view"),
                timestamp_writes: ts,
            });
            let pipes = if self.options.smooth_surface { &mut self.view_tile_smooth_pipe } else { &mut self.view_tile_pipe };
            // (made at the first image that has such a body)
            let leans = self.params.lean.lean[3] > 0.0;
            // (where both may be, one program for both: not one more made as the first body comes near)
            let parts = !self.parted.is_empty() || (leans && self.options.part_plants);
            let mut apart = None;
            let [whole, terrain, objects] = if !parts && !leans {
                [&pipes.whole, &pipes.terrain, &pipes.objects]
            } else {
                let a = &*pipes.apart[usize::from(parts) + 2 * usize::from(leans) - 1].get_or_insert_with(|| (pipes.make_apart)(device, parts, leans));
                apart = Some(a);
                [&a.whole, a.terrain.as_ref().unwrap_or(&pipes.terrain), &a.objects]
            };
            cp.set_bind_group(0, &ray_group_main, &[]);
            // (what draws the plants apart, over `[x, y]` tiles of the view's images)
            let walk = |cp: &mut wgpu::ComputePass<'_>, pipe: &wgpu::ComputePipeline, tiles: Option<&wgpu::Buffer>, [x, y]: [u32; 2]| {
                let views = [&self.view_a, &self.view_b, &self.hit_depth].map(|t| t.create_view(&Default::default()));
                let mut entries: Vec<_> = (0..).zip(&views).map(|(binding, v)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }).collect();
                entries.extend(tiles.map(|t| wgpu::BindGroupEntry { binding: 3, resource: t.as_entire_binding() }));
                let layout = &pipe.get_bind_group_layout(1);
                cp.set_bind_group(1, &device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tp-view-apart-bg1"), layout, entries: &entries }), &[]);
                cp.set_pipeline(pipe);
                cp.dispatch_workgroups(x, y, 1);
            };
            cp.set_bind_group(1, &view_bg1, &[]);
            // (by list where a quarter of the tiles at least has no object: in big-city, nearly every tile has one, and the lists cost the
            // pass 0.1 ms there)
            let tiles = (tw.div_ceil(8) * th.div_ceil(8)) as usize;
            if self.options.view_tile_lists && 4 * self.view_tiles_alone >= tiles {
                // (a workgroup a tile of each list, 65 535 a row)
                for (pipe, n) in [(terrain, self.view_tiles_alone), (objects, tiles - self.view_tiles_alone)] {
                    if n > 0 {
                        cp.set_pipeline(pipe);
                        cp.dispatch_workgroups((n as u32).min(65_535), (n as u32).div_ceil(65_535), 1);
                    }
                }
            } else {
                cp.set_pipeline(whole);
                cp.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
            }
            // (then the leaves that lean, over the tiles that may see some)
            if let (Some(leaves), Some(t)) = (apart.and_then(|a| a.leaning.as_ref()), leaning) {
                t.spread(device, &mut cp, &self.param_buf);
                cp.set_bind_group(0, &ray_group_main, &[]);
                walk(&mut cp, leaves, Some(&t.tiles), [tw.div_ceil(8), th.div_ceil(8)]);
            }
            // (then those pushed aside, before or behind what those rays met)
            if let Some(parting) = apart.and_then(|a| a.parting.as_ref()).filter(|_| !self.parted.is_empty() && self.parted_tiles[1].iter().all(|&n| n > 0)) {
                walk(&mut cp, parting, None, self.parted_tiles[1]);
            }
        }

        let depth_view = self.depth_tex.create_view(&Default::default());
        self.post
            .encode_view_depth(device, &mut encoder, &self.hit_depth, &depth_view, &mut self.timer);

        // Pass 5b: the characters' skins over what the rays met, in the same images.
        let skin_camera = SkinCamera {
            eye: camera.eye,
            forward: fwd,
            right,
            up,
            tan_half_fov: fov,
            width: tw,
            height: th,
            jitter: [jitter[0], jitter[1]],
            near: self.params.depth_near,
            far: self.params.depth_far,
        };
        self.skins.encode(device, queue, &mut encoder, &self.objects.entries, &skin_camera, time_s as f64, self.env.indoor, &self.params, &self.view_a, &self.view_b, &depth_view, &mut self.timer);

        // Pass 6: Phase 42.2/42.3 surface tiles compute pass (`tiles.wgsl`).
        let use_tiles = self.options.surfaces && self.surfaces.is_active();
        if use_tiles {
            self.surfaces.encode_tiles(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &self.objects.objects_tex,
                &self.objects.slots_buf,
                &self.view_a,
                &self.view_b,
                tw,
                th,
                self.options.tiles_triplanar,
                self.options.tiles_hex,
                self.options.tiles_sharp,
                self.options.tiles_hex_cells,
                self.options.splat,
                &mut self.timer,
            );
        }

        // Pass 6b: the lamps' and the bodies' shadow rays, which the lighting pass reads in place of its cache.
        let view = [&self.view_a, &self.view_b];
        if rays_apart {
            self.tile_passes[0].encode(device, &mut encoder, &ray_group_main, view, None, [tw, th], &mut self.timer);
        }
        // Pass 6c: what matter has close to, its group 0 with the view's depth in place of the beams, which are the view's alone.
        if self.close_up.wanted {
            let group = self.build_ray_group(device, &self.hit_depth, &self.light_caches[light_read_idx], self.lighting.active_sun_near(), self.lighting.active_sun_far());
            self.tile_passes[1].encode(device, &mut encoder, &group, view, Some(&self.lighting.contact_buf), [tw, th], &mut self.timer);
        }
        // (the lighting's own group: those two passes' images in place of its cache and of the beams)
        let ray_group_main = self.build_ray_group(
            device,
            if self.close_up.wanted { self.tile_passes[1].image() } else { &self.lighting.beam_none },
            if rays_apart { self.tile_passes[0].image() } else { &self.light_caches[light_read_idx] },
            self.lighting.active_sun_near(),
            self.lighting.active_sun_far(),
        );

        // Pass 7: Main Phase 42 shading + shadow + lighting ray pass (`ray_phase42.wgsl`).
        {
            let sv_buf = if use_tiles {
                &self.surfaces.tiles_out_buf
            } else {
                &self.surfaces.tiles_none_buf
            };
            // (cel shading, phase 36.2: its share, the sun's bands, the sky's, half a band's edge; the highlight, the rim; the
            // shadow's tint: `renderer.ts:toonGpu`)
            let st = &self.options.style;
            let toon = st.cel > 0.0 && self.options.view_mode < 3;
            if toon {
                let t = st.cel_shadow_tint;
                let u: [f32; 12] = [
                    st.cel as f32,
                    st.cel_bands as f32,
                    st.cel_ambient as f32,
                    (st.cel_soft.max(1e-3) * 0.5) as f32,
                    st.cel_spec as f32,
                    st.cel_rim as f32,
                    0.0,
                    0.0,
                    t[0] as f32,
                    t[1] as f32,
                    t[2] as f32,
                    0.0,
                ];
                queue.write_buffer(&self.toon_buf, 0, bytemuck::cast_slice(&u));
            }
            let scene_view = self.scene_tex.create_view(&Default::default());
            let light_out_view = self.light_caches[light_write_idx].create_view(&Default::default());
            let ray_bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tp-ray-bg1"),
                layout: &self.ray_view_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.view_a.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.view_b.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.lighting.sun_fade_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.toon_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.layers_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.lighting.sun_world_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: sv_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.lighting.contact_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&scene_view) },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&light_out_view) },
                ],
            });
            let ts = self.timer.compute_writes("rays");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rays"), timestamp_writes: ts });
            let plain = if toon { &self.ray_toon_pipe } else { &self.ray_pipe };
            let plain = self.close_pipes[toon as usize].made.as_ref().filter(|_| self.close_up.wanted).unwrap_or(plain);
            let skinned = self.skin_pipes[toon as usize].made.as_ref().filter(|_| self.skins.count().1 > 0);
            cp.set_pipeline(skinned.unwrap_or(plain));
            cp.set_bind_group(0, &ray_group_main, &[]);
            cp.set_bind_group(1, &ray_bg1, &[]);
            cp.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
        }

        // Pass 7a: grains, debris and dust in flight, over the rays' image as the oracle draws them in the rays pass (not in the
        // diagnostic views: their counts are the rays' alone).
        if self.particles.count() > 0 && self.options.view_mode < 3 {
            let scene_view = self.scene_tex.create_view(&Default::default());
            self.particles.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &ray_group_main,
                &scene_view,
                &depth_view,
                ViewCamera {
                    forward: [fwd[0] as f32, fwd[1] as f32, fwd[2] as f32],
                    right: [right[0] as f32, right[1] as f32, right[2] as f32],
                    up: [up[0] as f32, up[1] as f32, up[2] as f32],
                    fov,
                    aspect: tw as f32 / th as f32,
                    near: self.params.depth_near,
                    far: self.params.depth_far,
                },
                time_s as f64 * 60.0,
                &mut self.timer,
            );
        }

        // Pass 7a': the outlines (phase 36.1), over the rays' image before the water, the clouds and the TAA, from the view pass's hit.
        if self.options.style.outline > 0.0 && self.options.view_mode < 3 {
            let scene_view = self.scene_tex.create_view(&Default::default());
            self.outline.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &scene_view,
                &self.view_a,
                &self.view_b,
                &self.depth_tex,
                (&self.objects.objects_tex, &self.objects.slots_buf),
                &self.options.style,
                &mut self.timer,
            );
        }

        // Pass 7b: the clouds (phase 32.2) on the sky, before the water that reflects them from the image; their curtains
        // laid over the water by its pass too.
        let clouds_drawn = self.options.clouds
            && self.weather.is_some()
            && self.params.clouds[3] > 0.0
            && self.params.fog_end > 0.0
            && self.options.view_mode < 3;
        if clouds_drawn {
            let mut settings = self.options.cloud;
            settings.sea = self.water.sea_level().map(|l| l as f32);
            settings.apart = self.options.weather.flash_apart;
            self.clouds.frame(
                device,
                queue,
                &mut encoder,
                &self.scene_tex,
                &self.depth_tex,
                &self.param_buf,
                &settings,
                self.post.prev_cam.valid,
                [self.params.sun_dir[0], self.params.sun_dir[1], self.params.sun_dir[2], self.params.daylight],
                &mut self.timer,
            );
            // (the bolts of the frame's lightning over the clouds: `clouds.ts:bolts`)
            if !self.weather_state.bolts.is_empty() {
                let scene_view = self.scene_tex.create_view(&Default::default());
                self.bolts.encode(device, queue, &mut encoder, &self.param_buf, &scene_view, &depth_view, &self.weather_state.bolts, &mut self.timer);
            }
        } else {
            self.clouds.veil_now = None;
        }

        // Pass 8: Phase 42.4 grass tufts & 42.6 foliage fronds overlays.
        if self.options.tufts {
            let tuft_budget = if self.frame < 4 { 2048 } else { 64 };
            self.tufts.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &self.scene_tex,
                &self.scene_copy_tex,
                &depth_view,
                &self.surfaces,
                self.tree_lod.terrain.as_ref(),
                camera.eye,
                self.env.sea_level,
                time_s,
                tuft_budget,
                &mut self.timer,
            );
        }
        // (or the blades of `grass: true`, their colour the image's, before the water: the oracle's `GrassPass`)
        if self.options.tufts && self.blades.look.is_some() && self.options.view_mode < 3 {
            self.blades.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &self.scene_tex,
                &self.scene_copy_tex,
                &depth_view,
                self.tree_lod.terrain.as_ref(),
                &self.palette,
                camera.eye,
                time_s,
                &mut self.timer,
            );
        }
        if self.options.foliage {
            let scene_view = self.scene_tex.create_view(&Default::default());
            self.foliage.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &scene_view,
                &depth_view,
                self.lighting.active_sun_near(),
                &self.lighting.fine_grid.view_tex,
                &self.lighting.coarse_grid.view_tex,
                &self.lighting.sky_sampler,
                self.tree_lod.terrain.as_mut(),
                &self.objects,
                camera.eye,
                time_s,
                &mut self.timer,
            );
        }

        // Pass 8b: the water (phase 18): the image copied, then under the water, the lava, the sea and the shallow
        // water's columns over it, each pixel seeing what is behind it through the water it crosses.
        if self.options.water && self.water.active() && self.options.view_mode < 3 {
            let (top, wave) = match self.water.eye_surface {
                Some(s) => s,
                None => (
                    self.tree_lod.terrain.as_ref().and_then(|t| t.job.height_at_world(camera.eye[0], camera.eye[2])),
                    0.0,
                ),
            };
            self.water.under = self.water.underwater(camera.eye, top, wave);
            self.water.follow_wind(self.weather.as_mut(), time_s as f64);
            let near = self.params.depth_near;
            let far = self.params.depth_far;
            self.water.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &self.scene_tex,
                &self.scene_copy_tex,
                &self.light_caches[light_write_idx],
                &depth_view,
                ViewCamera {
                    forward: [fwd[0] as f32, fwd[1] as f32, fwd[2] as f32],
                    right: [right[0] as f32, right[1] as f32, right[2] as f32],
                    up: [up[0] as f32, up[1] as f32, up[2] as f32],
                    fov,
                    aspect: tw as f32 / th as f32,
                    near,
                    far,
                },
                time_s as f64,
                self.clouds.veil(),
                &mut self.timer,
            );
        }

        // Pass 8b': fire and steam (phase 32.6, 32.7), then the dust of collapses and blasts (phase 33.6), after the water as the
        // oracle draws them, the scene's depth read only (not in the diagnostic views).
        if self.options.view_mode < 3 {
            let scene_view = self.scene_tex.create_view(&Default::default());
            self.effects.encode(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &scene_view,
                &depth_view,
                &self.lighting.fine_grid.view_tex,
                &self.lighting.coarse_grid.view_tex,
                time_s as f64,
                &mut self.timer,
            );
        }

        // Pass 8c: rain and snow in flight (phase 32.3), over everything drawn so far.
        if self.options.precip && self.options.view_mode < 3 && (self.weather_now.rain_drops > 0.0 || self.weather_now.snow_flakes > 0.0) {
            self.precip.frame(
                device,
                queue,
                &mut encoder,
                &self.scene_tex,
                &depth_view,
                &self.param_buf,
                &self.lighting.fine_grid.view_tex,
                &self.lighting.coarse_grid.view_tex,
                self.weather_now.rain_drops,
                self.weather_now.snow_flakes,
                self.options.precip_radius,
                self.weather_now.time,
                self.weather_now.heavy,
                self.weather_now.heavy_snow,
                &mut self.timer,
            );
        }

        // Pass 9: Volumetric sunlight rays (when enabled and scene has haze > 0): in the height fog, and in the haze where it is asked for.
        if self.options.volumetric && self.env.haze > 0.0 && !self.env.indoor {
            let scene_view = self.scene_tex.create_view(&Default::default());
            self.lighting.encode_volume(
                device,
                queue,
                &mut encoder,
                &self.param_buf,
                &depth_view,
                &scene_view,
                tw,
                th,
                self.options.volumetric_range,
                self.options.volumetric_steps,
                &mut self.timer,
            );
        }

        // Pass 10: Post-processing chain (TAA/SMAA/FXAA -> exposure -> bloom -> tonemap/sRGB); pixel art: no anti-aliasing.
        let mut post_settings = self.options.post.clone();
        if pixel {
            post_settings.aa_mode = AaMode::None;
        }
        self.post.shock_now = time_s as f64;
        self.post.encode_post_chain(
            device,
            queue,
            &mut encoder,
            &self.param_buf,
            &self.scene_tex,
            &self.light_caches[light_write_idx],
            &self.objects.objects_tex,
            target_view,
            camera.eye,
            [fwd[0] as f32, fwd[1] as f32, fwd[2] as f32],
            [right[0] as f32, right[1] as f32, right[2] as f32],
            [up[0] as f32, up[1] as f32, up[2] as f32],
            fov,
            w,
            h,
            &post_settings,
            (self.options.style.paint > 0.0 && self.options.view_mode < 3 && !pixel).then_some((&mut self.paint, &self.options.style)),
            pixel.then_some(&self.options.style),
            &mut self.timer,
        );

        if let Some(mask) = &self.canopy_mask {
            mask.draw(ctx, &mut encoder, target_view, [&self.view_a, &self.view_b], [w, h]);
        }

        // Queue zero-stall async `treeAsked` copy inside the main encoder.
        if self.tree_lod.terrain.is_some() && (self.frame & ask_mask) == ask_mask {
            self.tree_lod.encode_asked_copy(&mut encoder);
        }

        // Resolve GPU timestamp queries and submit the frame.
        self.timer.resolve(&mut encoder);
        let cpu_encode_ms = t_cpu2.elapsed().as_secs_f64() * 1000.0;
        let t_cpu3 = std::time::Instant::now();
        queue.submit(Some(encoder.finish()));

        // Harvest GPU timestamps & `treeAsked` readbacks without blocking the pipeline (unless `sync_timings`).
        let timings = if self.options.sync_timings {
            self.timer.collect_sync(ctx).clone()
        } else {
            self.timer.finish_submit_async(device).clone()
        };
        if self.tree_lod.terrain.is_some() {
            self.tree_lod.finish_asked_async(device, self.frame);
        }
        let cpu_submit_ms = t_cpu3.elapsed().as_secs_f64() * 1000.0;
        // (without timestamp queries, the time between frames: the budget then follows the frame rate itself)
        let now = std::time::Instant::now();
        let frame_ms = self.last_frame_at.map_or(f64::NAN, |t| (now - t).as_secs_f64() * 1000.0);
        // (the nodes made beside the passes, timed with their batch: half of a walk's frame once, which the budget knew nothing of)
        let (making, made) = self.tree_lod.terrain.as_ref().filter(|_| generated_nodes > 0).map_or((0.0, 0), |t| (t.gpu_gen.card_ms, t.gpu_gen.card_nodes));
        self.last_load = crate::budget::FrameLoad {
            gpu_ms: if timings.total_gpu_ms > 0.0 { timings.total_gpu_ms + making } else { frame_ms },
            making_ms: if timings.total_gpu_ms > 0.0 { making } else { 0.0 },
            made,
            frame_ms,
            tree_ms: cpu_step_ms + cpu_sync_ms,
        };
        self.last_frame_at = Some(now);

        self.light_idx = light_write_idx;
        self.frame = self.frame.wrapping_add(1);

        let statics_near_mb = self
            .tree_lod
            .terrain
            .as_ref()
            .map_or(0.0, |rt| rt.gpu_gen.paged_near_bytes() as f64 / (1024.0 * 1024.0));

        Ok(RenderStats {
            frame: self.frame,
            width: w,
            height: h,
            trace_width: tw,
            trace_height: th,
            objects: self.objects.entries.len(),
            tree_nodes: self.tree_lod.store.count,
            generated_nodes,
            atlas_bricks: self.atlas.used_rows(),
            atlas_layers: self.atlas.layers(),
            atlas_data_mb: self.atlas.data_bytes() as f64 / (1024.0 * 1024.0),
            atlas_pressure: self.tree_lod.pressure,
            statics_near_mb,
            cpu_step_ms,
            cpu_sync_ms,
            cpu_encode_ms,
            cpu_submit_ms,
            timings,
            detail_scale: self.detail_scale_now(),
            detail_reach_m: self.reach_now(),
            detail_reach_free_m: self.budget.effective_reach_m(&self.options.budget, self.options.detail_reach_m),
        })
    }
}

fn create_ray_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fc = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    let tex2d = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fc,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let tex2da = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fc,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    let tex3d = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fc,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    };
    let buf = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fc,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let uf = wgpu::TextureSampleType::Float { filterable: false };

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tp-ray-bgl0"),
        entries: &[
            buf(0, wgpu::BufferBindingType::Uniform),
            tex2d(2, uf),
            tex2d(3, uf),
            buf(4, ro),
            tex2d(5, wgpu::TextureSampleType::Uint),
            buf(6, ro),
            buf(7, ro),
            tex2da(8, wgpu::TextureSampleType::Uint),
            buf(9, rw),
            buf(10, ro),
            tex2d(11, uf),
            buf(12, ro),
            tex2d(13, uf),
            buf(14, rw),
            tex3d(15),
            wgpu::BindGroupLayoutEntry {
                binding: 16,
                visibility: fc,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex2d(17, uf),
            tex3d(18),
            tex2d(19, uf),
            tex2d(20, uf),
            tex2da(21, wgpu::TextureSampleType::Uint),
            tex3d(22),
            tex2da(23, wgpu::TextureSampleType::Uint),
        ],
    })
}

fn create_view_tile_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let c = wgpu::ShaderStages::COMPUTE;
    let stex = |binding: u32, format: wgpu::TextureFormat| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: c,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tp-view-tile-bgl1"),
        entries: &[
            stex(0, wgpu::TextureFormat::Rgba32Float),
            stex(1, wgpu::TextureFormat::Rgba32Sint),
            stex(2, wgpu::TextureFormat::R32Float),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: c,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            stex(4, wgpu::TextureFormat::Rg32Uint),
        ],
    })
}

fn create_ray_view_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let f = wgpu::ShaderStages::COMPUTE;
    let image = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: f,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };
    let buf = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: f,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tp-ray-bgl1"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: f,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: f,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Sint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            buf(2, wgpu::BufferBindingType::Uniform),
            buf(3, wgpu::BufferBindingType::Uniform),
            buf(4, wgpu::BufferBindingType::Uniform),
            buf(6, wgpu::BufferBindingType::Uniform),
            buf(7, wgpu::BufferBindingType::Storage { read_only: true }),
            buf(8, wgpu::BufferBindingType::Uniform),
            image(11),
            image(12),
        ],
    })
}

/// The view's pipelines of a shader: every tile by one (`viewTile`), or the tiles by list (`viewTilesTerrain`, made without the objects'
/// walk, and `viewTilesObjects`).
struct ViewPipes {
    whole: wgpu::ComputePipeline,
    terrain: wgpu::ComputePipeline,
    objects: wgpu::ComputePipeline,
    /// Those of the images where a body pushes the plants aside, where they lean in the wind, where both are: once there was one. And what makes them.
    apart: [Option<ApartPipes>; 3],
    make_apart: Box<dyn Fn(&wgpu::Device, bool, bool) -> ApartPipes + Send + Sync>,
}

/// [`ViewPipes`]'s whose rays go through plants drawn elsewhere (PARTED, LEAN), and what draws those (`viewParted`, `viewLeaning`). `terrain`: none where the tiles
/// without an object have no such plant (the bodies' boxes count as objects).
struct ApartPipes {
    whole: wgpu::ComputePipeline,
    terrain: Option<wgpu::ComputePipeline>,
    objects: wgpu::ComputePipeline,
    parting: Option<wgpu::ComputePipeline>,
    leaning: Option<wgpu::ComputePipeline>,
}

fn build_view_tile_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    shader_name: &str,
    ray_layout: &wgpu::BindGroupLayout,
    view_tile_layout: &wgpu::BindGroupLayout,
) -> Result<ViewPipes, RenderError> {
    let module = shaders.load(device, shader_name)?.clone();
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-view-tile-pl"),
        bind_group_layouts: &[Some(ray_layout), Some(view_tile_layout)],
        immediate_size: 0,
    });
    // (the depth read, then written: one format may be both)
    let image = |binding: u32, format: wgpu::TextureFormat, access: wgpu::StorageTextureAccess| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access, format, view_dimension: wgpu::TextureViewDimension::D2 },
        count: None,
    };
    use wgpu::StorageTextureAccess::{ReadWrite, WriteOnly};
    let view = [image(0, wgpu::TextureFormat::Rgba32Float, WriteOnly), image(1, wgpu::TextureFormat::Rgba32Sint, WriteOnly), image(2, wgpu::TextureFormat::R32Float, ReadWrite)];
    let tiles = wgpu::BindGroupLayoutEntry {
        binding: 3,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let laid = |entries: &[wgpu::BindGroupLayoutEntry]| {
        let apart = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tp-view-apart-bgl1"), entries });
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tp-view-apart-pl"), bind_group_layouts: &[Some(ray_layout), Some(&apart)], immediate_size: 0 })
    };
    let (pl_parted, pl_leaning) = (laid(&view), laid(&[view[0], view[1], view[2], tiles]));
    let label = shader_name.to_string();
    let make = move |device: &wgpu::Device, entry: &str, objects: f64, parted: f64, lean: f64| {
        device.compute_program(&wgpu::ComputePipelineDescriptor {
            label: Some(&label),
            layout: Some(match entry {
                "viewParted" => &pl_parted,
                "viewLeaning" => &pl_leaning,
                _ => &pl,
            }),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions { constants: &[("OBJECTS", objects), ("PARTED", parted), ("LEAN", lean), ("LEAVES", f64::from(entry == "viewLeaning"))], ..Default::default() },
            cache: None,
        })
    };
    Ok(ViewPipes {
        whole: make(device, "viewTile", 1.0, 0.0, 0.0),
        terrain: make(device, "viewTilesTerrain", 0.0, 0.0, 0.0),
        objects: make(device, "viewTilesObjects", 1.0, 0.0, 0.0),
        apart: [None, None, None],
        make_apart: Box::new(move |device, parted, leans| {
            let (p, l) = (f64::from(parted), f64::from(leans));
            ApartPipes {
                whole: make(device, "viewTile", 1.0, p, l),
                terrain: leans.then(|| make(device, "viewTilesTerrain", 0.0, 0.0, l)),
                objects: make(device, "viewTilesObjects", 1.0, p, l),
                parting: parted.then(|| make(device, "viewParted", 0.0, p, l)),
                leaning: leans.then(|| make(device, "viewLeaning", 0.0, p, l)),
            }
        }),
    })
}

fn build_ray_pipe(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    ray_view_layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, RenderError> {
    build_ray_pipe_of(device, shaders, ray_layout, ray_view_layout, RAYS[0])
}

/// The lighting pass's shader, and its cel-shaded variant.
const RAYS: [&str; 2] = ["ray_phase42", "ray_phase42_toon"];

/// The lighting pass for what only some images need: characters drawn by a skin (`SKINS`), matters seen close (`MATTERS`). Two seconds of the
/// driver's, hence by a thread.
struct RayPipe {
    made: Option<wgpu::ComputePipeline>,
    coming: Option<Arc<Mutex<Option<wgpu::ComputePipeline>>>>,
    skins: bool,
    /// Made with what is seen close.
    close: bool,
}

impl RayPipe {
    fn of(skins: bool) -> Self {
        Self { made: None, coming: None, skins, close: false }
    }

    /// Whether it is there; asked of a thread the first time, waited for if `now`.
    fn ready(&mut self, device: &wgpu::Device, shaders: &mut ShaderLibrary, layouts: [&wgpu::BindGroupLayout; 2], name: &str, close: bool, now: bool) -> Result<bool, RenderError> {
        if self.close != close {
            *self = Self { close, ..Self::of(self.skins) };
        }
        let skins = self.skins;
        while let Some(coming) = self.coming.as_ref().filter(|_| self.made.is_none()) {
            // (its thread gone without it: made again)
            let gone = Arc::strong_count(coming) == 1;
            self.made = coming.lock().ok().and_then(|mut c| c.take());
            if self.made.is_some() || gone {
                self.coming = None;
            } else if now {
                std::thread::sleep(std::time::Duration::from_millis(1));
            } else {
                break;
            }
        }
        if self.made.is_some() || self.coming.is_some() {
        } else if now {
            self.made = Some(ray_pipe_of(device, shaders.load(device, name)?, layouts, skins, close));
        } else {
            let reply = Arc::new(Mutex::new(None));
            self.coming = Some(Arc::clone(&reply));
            let (device, module, layouts) = (device.clone(), shaders.load(device, name)?.clone(), layouts.map(Clone::clone));
            crate::skins::aside(move || ray_pipe_of(&device, &module, [&layouts[0], &layouts[1]], skins, close), reply);
        }
        Ok(self.made.is_some())
    }
}

/// The lighting pass of a variant of its shader (`ray_phase42`, or `ray_phase42_toon`: the oracle's `LIT_TOON`, phase 36.2).
fn build_ray_pipe_of(
    device: &wgpu::Device,
    shaders: &mut ShaderLibrary,
    ray_layout: &wgpu::BindGroupLayout,
    ray_view_layout: &wgpu::BindGroupLayout,
    name: &str,
) -> Result<wgpu::ComputePipeline, RenderError> {
    Ok(ray_pipe_of(device, shaders.load(device, name)?, [ray_layout, ray_view_layout], false, false))
}

/// `skins`: what the characters drawn by a skin need of it is in (`SKINS`); `close`: what is seen close (`MATTERS`, `close_up.rs`).
fn ray_pipe_of(device: &wgpu::Device, module: &wgpu::ShaderModule, layouts: [&wgpu::BindGroupLayout; 2], skins: bool, close: bool) -> wgpu::ComputePipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tp-ray-pl"),
        bind_group_layouts: &layouts.map(Some),
        immediate_size: 0,
    });
    let constants = [("SKINS", f64::from(u8::from(skins))), ("MATTERS", f64::from(u8::from(close)))];
    device.compute_program(&wgpu::ComputePipelineDescriptor {
        label: Some("tp-ray-pipe"),
        layout: Some(&pl),
        module,
        entry_point: Some("litTiles"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
        cache: None,
    })
}

#[allow(clippy::type_complexity)]
fn create_frame_targets(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    [wgpu::Texture; 2],
    wgpu::Buffer,
) {
    let mk = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let view_a = mk(
        "tp-view-a",
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let view_b = mk(
        "tp-view-b",
        wgpu::TextureFormat::Rgba32Sint,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let hit_depth = mk(
        "tp-hit-depth",
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let depth_tex = mk(
        "tp-depth",
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let scene_tex = mk(
        "tp-scene",
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let scene_copy_tex = mk(
        "tp-scene-copy",
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let light_caches = [
        mk(
            "tp-light-cache-0",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        mk(
            "tp-light-cache-1",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ),
    ];
    let tiles = (w.div_ceil(8) * h.div_ceil(8)).max(1) as u64;
    let object_tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tp-object-tiles"),
        // (the tiles' distances, the count of those without objects and the tiles by list; then each one's objects)
        size: (3 * tiles + 1 + 2 * crate::objects::tiles::TILE_ITEMS as u64 * tiles) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (view_a, view_b, hit_depth, depth_tex, scene_tex, scene_copy_tex, light_caches, object_tiles_buf)
}

#[cfg(test)]
#[path = "motion_tests.rs"]
mod motion_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canopy_colour_reports_the_uploaded_alias() {
        let palette = Palette::new();
        let mut gpu = GpuParams::default();
        gpu.write_palette(&palette);
        let id = palette.material_index("foliage").unwrap();
        gpu.map_crowns(&[], &[(id, 240)]);
        let row = canopy_colour(&palette, &gpu, id, 240);
        assert!(row.contains(r#"entry=240 matter="foliage""#));
        assert!(row.contains("rgb=0.16000,0.44000,0.14000"));
    }

    #[test]
    fn a_scene_without_a_world_sheet_gets_one_from_its_view_distance() {
        // (tp-app's 14 km and test-landscape's 10 km: 6 km, test-landscape's own; a view of 1.2 km: 720 m; within the far map's 600 m: none)
        assert_eq!(default_sun_world(14_000.0, 600.0), 6000.0);
        assert_eq!(default_sun_world(10_000.0, 600.0), 6000.0);
        assert!((default_sun_world(1200.0, 600.0) - 720.0).abs() < 1e-3);
        assert_eq!(default_sun_world(900.0, 600.0), 600.0);
        assert_eq!(default_sun_world(400.0, 600.0), 0.0);
        assert_eq!((sun_wide(20_000.0, 6000.0), sun_wide(60_000.0, 6000.0)), (20_000.0, 24_000.0));
        assert_eq!((sun_wide(7_000.0, 6000.0), sun_wide(20_000.0, 0.0)), (0.0, 0.0));
    }
    use crate::context::OffscreenTarget;
    use tp_scene::{FsAssetSource, load_scene};

    /// `test-landscape` from where its walk begins, to be warmed up for a tenth of a second alone: most of it is still to be made then.
    fn land_to_be_made(ctx: &GpuContext) -> Option<(VoxelRenderer, Camera, OffscreenTarget)> {
        let scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            return None;
        }
        let scene = load_scene("test-landscape", &FsAssetSource::new(scenes)).expect("load scene");
        let target = OffscreenTarget::new(&ctx.device, 640, 360);
        let mut r = VoxelRenderer::new(ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        (r.options.detail_scale, r.options.warm_ms, r.tree_lod.coarse_ahead, r.tree_lod.follow_asks) = (0.5, 100.0, 4.0, true);
        let _ = r.load_scene(ctx, &scene).expect("load_scene");
        let eye = scene.description.walk.as_ref().expect("a walk").eye;
        Some((r, Camera::look_at(eye, [eye[0] + 10.0, eye[1], eye[2] + 4.0], 70.0), target))
    }

    /// Each image that makes fewer nodes than its budget lets it tells one reason, and how many fewer; the others tell none.
    #[test]
    fn an_image_that_makes_fewer_nodes_than_it_may_tells_why() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let Some((mut r, cam, target)) = land_to_be_made(&ctx) else { return };
        r.warm_up(&ctx, &cam, 640, 360, 1).expect("warm_up");
        let (mut told, mut whole) = (std::collections::BTreeMap::<&str, usize>::new(), 0);
        for i in 0..300 {
            let before = r.tree_lod.trace.parents_sent;
            r.render_frame(&ctx, &cam, &target.view, 640, 360, i as f32 / 60.0).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            let sent = (r.tree_lod.trace.parents_sent - before) as usize;
            let may = (r.options.max_gen_nodes_per_frame / 8).min(r.tree_lod.most_parents);
            match r.tree_lod.take_short() {
                Some((why, fewer)) => {
                    assert_eq!(sent + fewer, may, "image {i}, {why}");
                    *told.entry(why).or_default() += 1;
                }
                None => {
                    assert!(sent >= may, "image {i}: {sent} parents of {may}, and nothing told");
                    whole += 1;
                }
            }
        }
        println!("{whole} images made all they may, the others: {told:?}");
        assert!(whole > 0 && !told.is_empty(), "{whole} {told:?}");
    }

    /// An eye that walks into a land has the contact shadow of the ground at its feet, all along: the bricks gone behind it took the turn of those it came to, none of which had its own
    /// after some 70 m.
    #[test]
    fn the_ground_at_the_feet_of_an_eye_that_walks_has_its_contact_shadow() {
        let scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let scene = load_scene("mountains", &FsAssetSource::new(scenes)).expect("load scene");
        let target = OffscreenTarget::new(&ctx.device, 640, 360);
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let mut eye = glam::DVec3::from_array(r.load_scene(&ctx, &scene).expect("load_scene").eye);
        let way = glam::DVec3::new(0.8, 0.0, 0.6);
        let look = |eye: glam::DVec3| Camera::look_at(eye.to_array(), (eye + way * 4.0 - glam::DVec3::Y * 1.4).to_array(), 60.0);
        r.warm_up(&ctx, &look(eye), 640, 360, 4).expect("warm_up");
        let (mut without, mut seen, mut most, mut waits) = (0, 0, 0.0f64, 0);
        for i in 0..900 {
            eye += way * 0.12;
            eye.y = r.tree_lod.terrain.as_ref().unwrap().surface_at(eye.x, eye.z).expect("its ground") + 1.7;
            r.render_frame(&ctx, &look(eye), &target.view, 640, 360, i as f32 / 60.0).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            // (all the ground a scene opens on waits at first)
            if i >= 300 {
                let near = r.tree_lod.contact_within(200.0);
                (without, seen) = (without + near.0, seen + near.1);
                (most, waits) = (most.max(near.0 as f64 / near.1.max(1) as f64), waits.max(r.tree_lod.contact_waits()));
            }
        }
        let (rows, share) = (r.tree_lod.tree_rows.len(), without as f64 / seen.max(1) as f64);
        println!("under 2 m of the eye {} bricks an image, {:.0} % of them without, {:.0} at the most; {waits} wait at the most, {rows} are there at the end", seen / 600, share * 100.0, most * 100.0);
        assert!(seen > 600 * 100, "too little ground at its feet to tell");
        assert!(share < 0.5 && waits < rows, "{:.0} % of the ground at its feet waits for its contact shadow, {waits} bricks in all of {rows}", share * 100.0);
    }

    /// As an eye goes into a land, the tables of the tree stay where the scene's load made them, whatever it holds more: made again twice as large, and all they held moved, each took
    /// 5 to 13 ms of one image.
    #[test]
    fn the_tables_of_the_tree_are_made_once() {
        let scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let scene = load_scene("mountains", &FsAssetSource::new(scenes)).expect("load scene");
        let target = OffscreenTarget::new(&ctx.device, 640, 360);
        let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let mut cam = r.load_scene(&ctx, &scene).expect("load_scene");
        r.warm_up(&ctx, &cam, 640, 360, 4).expect("warm_up");
        let _ = r.tree_lod.take_grown();
        let began = r.tree_lod.store.capacity();
        let (mut grown, mut most) = (Vec::new(), 0);
        for i in 0..600 {
            cam.eye[0] += 0.4;
            cam.eye[1] = r.tree_lod.terrain.as_ref().unwrap().surface_at(cam.eye[0], cam.eye[2]).expect("its ground") + 1.7;
            let before = r.tree_lod.store.capacity();
            r.render_frame(&ctx, &cam, &target.view, 640, 360, i as f32 / 60.0).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            most = most.max(r.tree_lod.store.capacity() - before);
            grown.extend(r.tree_lod.take_grown().into_iter().filter(|g| ["nodes", "places", "packed", "rows"].contains(&g.0)));
            if r.tree_lod.store.count > began + 40_000 {
                break;
            }
        }
        println!("{began} nodes held at first, {} at last, {} there; {most} more at once at the most; made again: {grown:?}", r.tree_lod.store.capacity(), r.tree_lod.store.count);
        assert!(r.tree_lod.store.count > began + 40_000, "the tree did not grow enough to tell");
        assert!(grown.is_empty() && most <= 8192, "{grown:?}, {most} nodes at once");
    }

    /// The world's weather events taken by the renderer (`sync_weather`): a scene without weather gets one when an event with
    /// lightning arrives, and the flashes it draws frame after frame are those the world's weather simulates (the same times, places
    /// and seeds); the events cleared, none again and the sky's numbers as without weather.
    #[test]
    fn the_renderer_draws_the_world_weathers_flashes() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let loaded = load_scene("lab", &FsAssetSource::new(&oracle_scenes)).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        assert!(renderer.weather.is_none(), "lab has no weather");
        // (the world's: the same scene's weather, an event added as `weather/v1` adds it)
        let desc = &loaded.description;
        let mut world = tp_scene::weather::Weather::from_value(desc.environment.as_ref().and_then(|e| e.weather.as_ref()), desc.seed);
        let e: tp_scene::weather::WeatherEvent =
            serde_json::from_str(r#"{"at": 0, "fade": 0, "clouds": 0.8, "rain": 0.6, "lightning": {"rate": 3, "ground": 0.5, "reach": 300, "centre": [0, 0]}}"#)
                .unwrap();
        world.add(e);
        renderer.sync_weather(&world);
        assert!(renderer.weather.is_some(), "a weather once events arrive");
        let mut drawn: Vec<tp_scene::weather::Strike> = Vec::new();
        for f in 0..=12 {
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.25).expect("render_frame");
            drawn.extend(renderer.weather_state.heard.iter().map(|(s, _)| *s));
        }
        let mut simulated = Vec::new();
        world.strikes(0.0, 3.0, &mut simulated);
        assert!(simulated.len() >= 4, "{} flashes in 3 s", simulated.len());
        // (asked a frame at a time, a second's flashes come by their draw, not their time: both by their time)
        drawn.sort_by(|a, b| a.t.total_cmp(&b.t));
        simulated.sort_by(|a, b| a.t.total_cmp(&b.t));
        assert_eq!(drawn, simulated, "the flashes drawn are the world's");
        // (the events cleared: no weather drawn, its numbers as without it)
        world.set_events(Vec::new());
        renderer.sync_weather(&world);
        assert!(renderer.weather.is_none());
        assert_eq!(renderer.params.clouds, GpuParams::default().clouds);
    }

    /// A bullet's segment of the frame (`VoxelRenderer::bullets`, the oracle's `bulletA`/`bulletB`) is drawn as a tracer: the same
    /// frame with one across the view differs from it without.
    #[test]
    fn a_bullets_tracer_is_drawn() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let loaded = load_scene("lab", &FsAssetSource::new(&oracle_scenes)).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.options.post.reconstruct = false;
        renderer.options.post.aa_mode = crate::post::AaMode::None;
        renderer.warm_up(&ctx, &cam, target.width, target.height, 8).expect("warm_up");
        let frame = |r: &mut VoxelRenderer| {
            r.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
            target.read_rgba8(&ctx).expect("read")
        };
        let without = frame(&mut renderer);
        let (e, f, rt) = (DVec3::from_array(cam.eye), DVec3::from_array(cam.forward()), DVec3::from_array(cam.right()));
        renderer.bullets = vec![[(e + f * 1.5 - rt * 0.6).to_array(), (e + f * 2.5 + rt * 0.6).to_array()]];
        let with = frame(&mut renderer);
        renderer.bullets.clear();
        let changed = without.chunks_exact(4).zip(with.chunks_exact(4)).filter(|(a, b)| a != b).count();
        println!("{changed} pixels changed by the tracer");
        assert!(changed > 20, "the tracer is drawn: {changed} pixels changed");
    }

    /// An object placed with `replace` empties the terrain under its hull in the renderer's tree too (the oracle's `treeCarves`,
    /// `GpuNodePool.prepare`): inside the dunes' cabin, 60 cm over its floor, the tree's leaf is not the dune's sand.
    #[test]
    fn the_dunes_cabin_is_carved_out_of_the_terrains_tree() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let loaded = load_scene("dunes", &FsAssetSource::new(&oracle_scenes)).expect("load scene");
        let built = tp_scene::build_scene_objects(&loaded).expect("objects");
        let cabin = built.iter().find(|o| o.id == "cabin").expect("the cabin");
        let inside = DVec3::from_array(cabin.position)
            + cabin.rotation * DVec3::new(cabin.dims[0] as f64 * 0.005, 0.6, cabin.dims[2] as f64 * 0.005);
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        cam.eye = (inside + DVec3::new(0.0, 0.6, 0.0)).to_array();
        cam.pitch = -1.25;
        renderer.warm_up(&ctx, &cam, target.width, target.height, 32).expect("warm_up");
        let leaf = renderer.tree_lod.leaf_at(inside.to_array()).expect("a leaf there");
        let sand = renderer.palette.material_index("sand").unwrap_or(0) as i32;
        println!("the leaf 60 cm over the cabin's floor: level {}, kind {} (sand {sand})", leaf.0, leaf.2);
        assert!(leaf.2 <= 0, "the terrain's matter fills the cabin: a uniform leaf of {} at level {}", leaf.2, leaf.0);
    }

    #[test]
    fn headless_render_lab_and_dunes_produce_valid_images() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer =
            VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format)
                .expect("create VoxelRenderer");
        let source = FsAssetSource::new(&oracle_scenes);

        for scene_id in ["lab", "dunes"] {
            let loaded = load_scene(scene_id, &source).expect("load scene");
            let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
            renderer.warm_up(&ctx, &cam, target.width, target.height, 4).expect("warm_up");
            let mut last_stats = RenderStats::default();
            for f in 0..4 {
                last_stats = renderer
                    .render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.016)
                    .expect("render_frame");
            }
            let rgba = target.read_rgba8(&ctx).expect("read_rgba8");
            assert_eq!(rgba.len(), (target.width * target.height * 4) as usize);
            let mut min_luma = 255u8;
            let mut max_luma = 0u8;
            let mut non_black = 0usize;
            for px in rgba.chunks_exact(4) {
                let lum = ((px[0] as u32 * 54 + px[1] as u32 * 183 + px[2] as u32 * 19) >> 8) as u8;
                min_luma = min_luma.min(lum);
                max_luma = max_luma.max(lum);
                if lum > 4 {
                    non_black += 1;
                }
            }
            assert!(
                non_black > 5000 && max_luma > 40 && max_luma > min_luma + 20,
                "scene '{scene_id}' rendered suspiciously flat/dark image (non_black={non_black}, min={min_luma}, max={max_luma}, bricks={})",
                last_stats.atlas_bricks,
            );
        }
    }

    /// The eye moved two root cells away (a flight): the window's new roots arrive and the tree goes on refining. The slots that
    /// changed kept their old coordinates, every batch of their roots was thrown away and asked again, and the tree refined nothing
    /// more (Yohan, 29/11: the terrain and the trees coarse until the eye came near, for seconds to minutes).
    #[test]
    fn the_terrain_tree_refines_after_the_eye_crosses_into_other_roots() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer =
            VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format)
                .expect("create VoxelRenderer");
        let source = FsAssetSource::new(&oracle_scenes);
        let loaded = load_scene("dunes", &source).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 4).expect("warm_up");
        let root_m = renderer.tree_lod.terrain.as_ref().unwrap().root_size_voxels() as f64 / 100.0;
        cam.eye[0] += 2.0 * root_m;
        let _ = renderer.tree_lod.take_trace();
        for f in 0..90 {
            renderer
                .render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.016)
                .expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        let empty = renderer.tree_lod.store.roots.iter().filter(|&&r| r <= 0).count();
        let trace = renderer.tree_lod.take_trace();
        assert_eq!(empty, 0, "slots without their root after the eye moved");
        assert!(trace.batches > 0, "the tree refines after its new roots: {trace:?}");
    }

    /// The F3 panel's line says what is drawn: the pixels traced of the window's, the reach as the full atlas pulls it in.
    #[test]
    fn the_quality_line_says_what_is_drawn() {
        let mut s = RenderStats {
            width: 1280,
            height: 720,
            trace_width: 1024,
            trace_height: 576,
            detail_scale: 0.5,
            detail_reach_m: 10.0,
            detail_reach_free_m: 16.0,
            atlas_pressure: 1.6,
            ..Default::default()
        };
        assert_eq!(s.quality_line(), "resolution 80% | LOD scale 0.50 | fine reach 10.0 m (of 16.0: the atlas is full) | far cells x1.6");
        (s.detail_reach_m, s.atlas_pressure) = (16.0, 0.4);
        assert_eq!(s.quality_line(), "resolution 80% | LOD scale 0.50 | fine reach 16.0 m");
    }

    /// The eye crossing into another root cell under the trees: the shade as bright as a step before. The light grids started again
    /// from dark there, every crown's shade darker for a second (Yohan, 04/12: the shadows that flash darker while moving).
    #[test]
    fn the_shade_keeps_its_light_when_the_root_window_moves() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer =
            VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format)
                .expect("create VoxelRenderer");
        renderer.options.post.aa_mode = AaMode::None;
        renderer.options.post.auto_exposure = false;
        renderer.options.time_of_day = Some(10.5);
        let source = FsAssetSource::new(&oracle_scenes);
        let loaded = load_scene("test-forest", &source).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        let (edge, ground) = {
            let rt = renderer.tree_lod.terrain.as_ref().unwrap();
            let root = rt.root_size_voxels() as f64 / 100.0;
            let edge = rt.origin[0] + ((cam.eye[0] - rt.origin[0]) / root).ceil() * root;
            (edge, rt.surface_at(edge, cam.eye[2]).unwrap())
        };
        cam.eye = [edge - 0.02, ground + 1.7, cam.eye[2]];
        renderer.warm_up(&ctx, &cam, target.width, target.height, 8).expect("warm_up");
        let mut f = 0;
        let mut frames = |renderer: &mut VoxelRenderer, cam: &Camera, n: usize| -> f64 {
            for _ in 0..n {
                // (the clock held: the fronds and the clouds still)
                renderer.render_frame(&ctx, cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                f += 1;
            }
            let rgba = target.read_rgba8(&ctx).expect("read_rgba8");
            rgba.chunks_exact(4).map(|p| p[0] as f64 + p[1] as f64 + p[2] as f64).sum::<f64>() / rgba.len() as f64
        };
        let settled = frames(&mut renderer, &cam, 120);
        let corner = renderer.tree_lod.terrain.as_ref().unwrap().corner;
        cam.eye[0] += 0.04;
        let crossed = frames(&mut renderer, &cam, 1);
        assert_ne!(renderer.tree_lod.terrain.as_ref().unwrap().corner, corner, "the window moved");
        assert!(crossed > settled * 0.985, "darker when the root window moves: {settled:.2} -> {crossed:.2} (frame {f})");
    }

    /// Lying snow depth changes on the render tree (`TreeLod.setSnow` + `snowStep`, phase 32.4):
    /// surface parents are queued and refreshed progressively (at most 24 parents per batch, never all
    /// at once), and the rendered ground turns snow-covered without dropping subtrees.
    #[test]
    fn the_terrain_tree_updates_lying_snow_progressively() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer =
            VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format)
                .expect("create VoxelRenderer");
        let source = FsAssetSource::new(&oracle_scenes);
        let loaded = load_scene("dunes", &source).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 8).expect("warm_up");

        // Feed a weather event with 14 cm of lying snow (past the 5 s bucket at t = 10 s).
        let desc = &loaded.description;
        let mut weather = tp_scene::weather::Weather::from_value(
            desc.environment.as_ref().and_then(|e| e.weather.as_ref()),
            desc.seed,
        );
        let ev: tp_scene::weather::WeatherEvent =
            serde_json::from_str(r#"{"at": 0, "fade": 0, "lying": 14}"#).unwrap();
        weather.add(ev);
        renderer.sync_weather(&weather);

        // First frame with lying snow queues surface parents and pops at most 24 parents.
        renderer
            .render_frame(&ctx, &cam, &target.view, target.width, target.height, 10.0)
            .expect("render_frame 0");
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        assert_eq!(renderer.tree_lod.snow_depth(), 14);
        let mut prev_q = renderer.tree_lod.snow_queue_len();
        assert!(prev_q > 0, "expected progressive snow queue after 1 frame, got empty");

        let mut drained_steps = 0usize;
        for f in 1..300 {
            renderer
                .render_frame(&ctx, &cam, &target.view, target.width, target.height, 10.0 + f as f32 * 0.016)
                .expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            let cur_q = renderer.tree_lod.snow_queue_len();
            assert!(
                prev_q.saturating_sub(cur_q) <= 24,
                "snow_step popped {} > 24 parents in a single frame",
                prev_q.saturating_sub(cur_q)
            );
            prev_q = cur_q;
            drained_steps += 1;
            if cur_q == 0 {
                break;
            }
        }
        assert_eq!(prev_q, 0, "snow queue did not finish draining within 300 frames");
        assert!(drained_steps >= 2, "snow refresh should span multiple frames (drained in {drained_steps})");
    }

    /// A tree cut becomes an object without showing twice nor going missing: the terrain's tree shows it until its own is whole, then
    /// loses it, at every level, within half a second (it stood beside the one that fell for seconds), and its fronds go with it.
    #[test]
    fn a_cut_tree_is_drawn_once() {
        use tp_scene::scatter::instance_cell;
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 960, 540);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let loaded = load_scene("test-forest", &FsAssetSource::new(&oracle_scenes)).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        (cam.eye, cam.yaw, cam.pitch) = ([137.96, 31.61, 162.45], -1.897, 0.0);
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");

        // (the nearest tree)
        let rt = renderer.tree_lod.terrain.as_mut().unwrap();
        let e = [0, 1, 2].map(|a| (cam.eye[a] - rt.origin[a]) * 100.0);
        let near = rt.job.instances_in_lod(e.map(|v| v - 800.0), e.map(|v| v + 800.0), 300, false);
        let mid = |s: &tp_scene::RegionInstance| (s.lo[0] + s.hi[0] - 2.0 * e[0]).hypot(s.lo[2] + s.hi[2] - 2.0 * e[2]);
        let tree = near.iter().min_by(|a, b| mid(a).total_cmp(&mid(b))).expect("a tree by the eye").clone();
        let volume = rt.job.variant_volume(tree.rule_index, tree.seed, false).unwrap();
        let bricks = rt.job.instance_bricks(&tree).unwrap();

        // (its cells in the terrain tree's resident bricks of 1 cm that nothing else puts there)
        let ghost = |r: &mut VoxelRenderer| -> usize {
            let mut n = 0;
            for &b in &bricks {
                let id = r.tree_lod.node_at(0, b);
                if id == 0 || r.tree_lod.store.kind[id] == 0 {
                    continue;
                }
                let cells = r.tree_lod.store.cells(id).map(|c| Box::new(c.into_owned()));
                let kind = r.tree_lod.store.kind[id];
                let at = |i: usize| cells.as_ref().map_or(kind.max(0) as u8, |c| c[i]);
                let mut mine = Vec::new();
                for i in 0..tp_voxel::BRICK_CELLS {
                    let (x, y, z) = ((i & 15) as i32, ((i >> 4) & 15) as i32, (i >> 8) as i32);
                    let m = instance_cell(&volume, &tree, b[0] * 16 + x, b[1] * 16 + y, b[2] * 16 + z);
                    if m != 0 && at(i) == m {
                        mine.push((i, m));
                    }
                }
                if mine.is_empty() {
                    continue;
                }
                // (the generator without it)
                let job = &mut r.tree_lod.terrain.as_mut().unwrap().job;
                let held = job.unstamped.insert(tree.id.clone());
                let made = job.generate_node(0, b[0], b[1], b[2], true).unwrap().content;
                if held {
                    job.unstamped.remove(&tree.id);
                }
                let without = |i: usize| match &made {
                    tp_voxel::NodeContent::Empty => 0,
                    tp_voxel::NodeContent::Uniform(m) => *m,
                    tp_voxel::NodeContent::Detailed(c) => c[i],
                };
                n += mine.iter().filter(|&&(i, m)| without(i) != m).count();
            }
            n
        };
        let mut before = ghost(&mut renderer);
        assert!(before > 10_000, "{} has {before} cells in the terrain's tree", tree.id);

        // (its first cut: a ball of 30 cm out of its trunk)
        let mut cut = (*volume).clone();
        let (cx, cz) = (cut.dims.x / 2, cut.dims.z / 2);
        for x in -30..30 {
            for y in -30..30 {
                for z in -30..30 {
                    if x * x + y * y + z * z < 900 {
                        cut.set(cx + x, 100 + y, cz + z, 0);
                    }
                }
            }
        }
        let cut = std::sync::Arc::new(cut);
        let q = tree.rotation;
        let o = Stamped {
            id: tree.id.clone(),
            rule: tree.rule_index,
            seed: tree.seed,
            column: (tree.col_x, tree.col_z),
            position: tree.position,
            rotation: [q.x, q.y, q.z, q.w],
            dims: tree.dims,
        };
        let (mut drawn, mut gone, mut worst) = (None, None, 0.0f64);
        for f in 0..240 {
            let t = std::time::Instant::now();
            renderer.draw_scattered(&o, &cut, o.position, o.rotation, f == 0, false);
            if renderer.tree_lod.unstamps_waiting() > 0 {
                renderer.tree_lod.pump_unstamps(3.0, &|_, _, _| None);
            }
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.016).expect("render_frame");
            worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            let shown = renderer.objects.entries.iter().any(|e| e.id == o.id && !e.hidden);
            if shown && drawn.is_none() {
                drawn = Some(f);
            }
            if drawn.is_none() && f % 8 == 0 {
                // (more of them as its last nodes come, on a loaded machine; never fewer)
                let now = ghost(&mut renderer);
                assert!(now >= before, "frame {f}: cells gone before it is drawn as an object, {now} of {before}");
                before = now;
            }
            if drawn.is_some() && renderer.tree_lod.unstamps_waiting() == 0 {
                gone = Some(f);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (drawn, gone) = (drawn.expect("never drawn as an object"), gone.expect("never out of the terrain's tree"));
        eprintln!("{}: {before} cells; drawn as an object at frame {drawn}, out of the terrain's tree at {gone}; the worst frame {worst:.1} ms", tree.id);
        assert!(gone - drawn <= 30, "shown twice from frame {drawn} to {gone}");
        for f in 0..4 {
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, 5.0 + f as f32 * 0.016).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        let left = ghost(&mut renderer);
        assert!(left * 1000 < before, "{left} of its {before} cells stay in the terrain's tree");
        assert_eq!(renderer.foliage.felled_near().len(), 1, "its fronds are not drawn with it");
    }

    /// A tree cut in the same step as the bushes about it, told to leave the terrain's tree after them: it is out first, whatever they take (one of them a frame
    /// here). Behind them, in a wood dug through, it stood whole some forty frames more while its pieces waited for it.
    #[test]
    fn a_tree_cut_among_bushes_does_not_wait_for_them() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 480, 270);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-forest", &source).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        let rt = renderer.tree_lod.terrain.as_mut().unwrap();
        let e = [0, 1, 2].map(|a| (cam.eye[a] - rt.origin[a]) * 100.0);
        let mut plants = rt.job.instances_in_lod(e.map(|v| v - 2000.0), e.map(|v| v + 2000.0), 20, false);
        let size = |s: &tp_scene::RegionInstance| (0..3).map(|a| s.hi[a] - s.lo[a]).product::<f64>();
        plants.sort_by(|a, b| size(a).total_cmp(&size(b)));
        // (twelve small ones, then the largest)
        assert!(plants.len() > 20, "{} plants by the eye", plants.len());
        let tree = plants.pop().unwrap();
        plants.truncate(12);
        plants.push(tree.clone());
        for s in &plants {
            rt.job.variant_volume(s.rule_index, s.seed, false).unwrap();
        }
        for s in &plants {
            let q = s.rotation;
            let o = Stamped {
                id: s.id.clone(),
                rule: s.rule_index,
                seed: s.seed,
                column: (s.col_x, s.col_z),
                position: s.position,
                rotation: [q.x, q.y, q.z, q.w],
                dims: s.dims,
            };
            assert!(renderer.tree_lod.unstamp(&o), "{} out already", s.id);
        }
        let mut calls = 0;
        while renderer.tree_lod.stands(&tree.id) {
            // (no time to spare: a call takes one object at most)
            renderer.tree_lod.pump_unstamps(0.02, &|_, _, _| None);
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, calls as f32 * 0.016).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            calls += 1;
            assert!(calls < 600, "{} never out", tree.id);
        }
        let still = plants[..12].iter().filter(|s| renderer.tree_lod.stands(&s.id)).count();
        assert!(still >= 10, "{} out after {calls} calls, {} of the 12 bushes before it", tree.id, 12 - still);
    }

    /// An eye in the crown of a pine (a model's, no fronds): the cells about it are of 1 cm, as everywhere near it.
    #[test]
    fn the_leaves_about_the_eye_are_fine_and_let_the_view_through() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 960, 540);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-plants", &source).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        let rt = renderer.tree_lod.terrain.as_mut().unwrap();
        let o = rt.origin;
        let about = loaded.description.camera.as_ref().expect("its camera").target;
        let mid = [0, 1, 2].map(|a| (about[a] - o[a]) * 100.0);
        let pine = rt.job.instances_in_lod(mid.map(|v| v - 3000.0), mid.map(|v| v + 3000.0), 150, false).into_iter().find(|s| s.rule_index == 0).expect("a pine");
        // (an empty cell in the middle of its crown)
        let c = [0.5 * (pine.lo[0] + pine.hi[0]) + 20.0, pine.lo[1] + 0.6 * (pine.hi[1] - pine.lo[1]), 0.5 * (pine.lo[2] + pine.hi[2])];
        cam.eye = [0, 1, 2].map(|a| o[a] + c[a] * 0.01);
        (cam.yaw, cam.pitch) = (0.7, -0.1);
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        for f in 0..60 {
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.016).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        // (`TP_PICTURES=<folder>`: the images kept)
        let keep = |name: &str| if let Some(d) = std::env::var_os("TP_PICTURES") { target.save_png(&ctx, &PathBuf::from(d).join(name)).unwrap() };
        keep("drawn.png");
        let drawn = target.read_rgba8(&ctx).expect("the image");
        let mut by = std::collections::BTreeMap::new();
        for x in -12..=12 {
            for y in -12..=12 {
                for z in -12..=12 {
                    let p = [cam.eye[0] + x as f64 * 0.08, cam.eye[1] + y as f64 * 0.08, cam.eye[2] + z as f64 * 0.08];
                    if let Some((k, m)) = renderer.tree_lod.shown_at(p) {
                        *by.entry((k, m != 0)).or_insert(0usize) += 1;
                    }
                }
            }
        }
        println!("cells shown within 1 m of the eye, by level and whether matter: {by:?}");
        assert!(by.get(&(0, true)).is_some_and(|n| *n > 100) && by.keys().all(|&(k, matter)| k == 0 || !matter), "{by:?}");
        // (how near the image is, in its middle: what is seen through them)
        let mut near = |clear: Option<ClearPlants>, name: &str| {
            renderer.options.clear_plants = clear;
            for f in 0..24 {
                renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0 + f as f32 * 0.016).expect("render_frame");
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            keep(name);
            let now = target.read_rgba8(&ctx).expect("the image");
            now.chunks_exact(4).zip(drawn.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24)).count() as f64 / (target.width * target.height) as f64
        };
        let (same, leaves, both) = (near(None, "again.png"), near(Some(ClearPlants::EYES), "eyes.png"), near(Some(ClearPlants::BEHIND), "behind.png"));
        println!("share of the image changed: {same:.3} with them all, {leaves:.3} without the leaves that touch the eye, {both:.3} without any about it");
        assert!(same < 0.02 && leaves < both && both > 0.3);
    }

    /// A body in a mastic bush: its leaves pushed aside show what is behind it, those farther stay, each on its side as the body goes on or turns, and all is as before once it is gone.
    #[test]
    fn a_body_pushes_the_leaves_aside() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 960, 540);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        (renderer.options.part_plants, renderer.options.post.aa_mode) = (true, crate::AaMode::None);
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-plants", &source).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        let about = loaded.description.camera.as_ref().expect("its camera").target;
        let rt = renderer.tree_lod.terrain.as_mut().unwrap();
        let o = rt.origin;
        let mid = [0, 1, 2].map(|a| (about[a] - o[a]) * 100.0);
        // (the largest mastic bush about)
        let bush = rt.job.instances_in_lod(mid.map(|v| v - 3000.0), mid.map(|v| v + 3000.0), 60, false).into_iter().filter(|s| s.rule_index == 1).max_by(|a, b| (a.hi[1] - a.lo[1]).total_cmp(&(b.hi[1] - b.lo[1]))).expect("a bush");
        let at = [0, 2].map(|a| o[a] + 0.005 * (bush.lo[a] + bush.hi[a]));
        let ground = rt.surface_at(at[0], at[1]).unwrap();
        (cam.eye, cam.yaw, cam.pitch) = ([at[0], ground + 1.7, at[1] + 2.6], 0.0, -0.35);
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        let mut draw = |push: f64, [x, z]: [f64; 2], way: f64, name: &str| {
            let body = crate::partings::Parting { feet: [at[0] + x, ground, at[1] + z], height: 1.75, aside: 0.08, reach: 0.75, push, way: Some(way) };
            renderer.set_partings(vec![body]);
            // (until the land is whole: what changes is the bush's)
            for f in 0..if name == "still.png" { 240 } else { 12 } {
                renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0 + f as f32 * 1e-4).expect("render_frame");
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            if let Some(d) = std::env::var_os("TP_PICTURES") {
                target.save_png(&ctx, &PathBuf::from(d).join(name)).unwrap();
            }
            target.read_rgba8(&ctx).expect("the image")
        };
        let [still, parted, aside] = [(0.0, 0.0, "still.png"), (1.0, 0.0, "parted.png"), (1.0, 0.5, "aside.png")].map(|(p, x, n)| draw(p, [x, 0.0], 0.0, n));
        // (three images of a walk along its way, 7.5 cm apart, then a turn of a degree at three places)
        let walk = [0.0, 0.075, 0.15].map(|z| draw(1.0, [0.0, z], 0.0, &format!("walk-{:03}.png", (z * 1000.0) as i32)));
        let turned = [0.0, 0.5, 1.0].map(|turns| turns * std::f64::consts::PI).map(|w| [-0.5f64, 0.5].map(|d| draw(1.0, [0.0; 2], w + d.to_radians(), &format!("turn-{w:.1}{d:+}.png"))));
        let after = draw(0.0, [0.0; 2], 0.0, "after.png");
        let differ = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 24)).count() as f64 / (960.0 * 540.0);
        println!("share of the image changed: {:.3} in its middle, {:.3} beside it, {:.4} once gone", differ(&still, &parted), differ(&still, &aside), differ(&still, &after));
        assert!(differ(&still, &parted) > 0.02 && differ(&still, &aside) > 0.02 && differ(&still, &after) < 0.001);
        let (walked, turned) = ([differ(&walk[0], &walk[1]), differ(&walk[1], &walk[2])], turned.map(|[a, b]| differ(&a, &b)));
        println!("share of the image changed: {walked:.3?} by 7.5 cm walked, {turned:.3?} by a degree turned");
    }

    /// A small object that moves is drawn by its smooth surface at once, however many bricks of the land wait for theirs as one goes on: taken among them in no order, some of its own
    /// were square for seconds, another run none.
    #[test]
    fn a_small_object_is_smooth_while_the_land_comes() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 640, 360);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-landscape", &source).expect("load scene");
        let mut cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        assert!(renderer.options.smooth_surface, "a scene drawn smooth");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        let mut ball = tp_voxel::SparseVolume::new(tp_math::IVec3::splat(40));
        for (x, y, z) in (0..40).flat_map(|x| (0..40).flat_map(move |y| (0..40).map(move |z| (x, y, z)))) {
            if [x, y, z].iter().map(|v| (v - 20) * (v - 20)).sum::<i32>() < 19 * 19 {
                ball.set(x, y, z, 1);
            }
        }
        let way = [cam.yaw.sin(), -cam.yaw.cos()];
        let (mut waits, mut land) = (Vec::new(), 0);
        for f in 0..180 {
            // (12 m/s, the ball 1.5 m ahead)
            (cam.eye[0], cam.eye[2]) = (cam.eye[0] + 0.2 * way[0], cam.eye[2] + 0.2 * way[1]);
            let at = [cam.eye[0] + 1.5 * way[0] - 0.2, cam.eye[1] - 0.6, cam.eye[2] + 1.5 * way[1] - 0.2];
            if f == 60 {
                assert!(renderer.upsert_object_volume("ball".into(), ball.clone(), at, [0.0, 0.0, 0.0, 1.0], Some(true)));
            } else if f > 60 {
                renderer.sync_object_pose("ball", at, [0.0, 0.0, 0.0, 1.0]);
            }
            renderer.render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 / 60.0).expect("render_frame");
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            if let Some(d) = std::env::var_os("TP_PICTURES").filter(|_| f > 60 && f % 10 == 5) {
                target.save_png(&ctx, &PathBuf::from(d).join(format!("ball-{f:03}.png"))).unwrap();
            }
            let tree = &renderer.tree_lod;
            land = land.max(tree.surface_rows.len());
            let mut rows = Vec::new();
            let mut stack: Vec<usize> = renderer.objects.entries.iter().filter(|e| e.id == "ball").map(|e| e.root).collect();
            while let Some(id) = stack.pop() {
                match tree.store.child[id] {
                    0 => rows.extend(tree.tree_rows.get(&id)),
                    c => stack.extend(c as usize..c as usize + 8),
                }
            }
            if f >= 60 {
                waits.push((rows.len(), rows.iter().filter(|r| tree.surface_rows.waits(**r)).count()));
            }
        }
        println!("the ball's bricks, and those of them still square, image by image: {waits:?}; {land} bricks waiting at the most");
        assert!(waits[119].0 >= 8 && land > 128, "a ball, and a land that comes: {land}");
        assert!(waits.iter().all(|w| w.1 == 0), "{waits:?}");
    }

    /// An object whose box grew by what was laid on it is drawn as one made so from the first: its picture, its shadow, the boxes it is found by. And as fine as it was in the image
    /// that has it so first, though that one has no time for the objects: its tree made again whole, it was drawn by its coarsest cells until an image had.
    #[test]
    fn an_object_grown_by_what_is_laid_on_it_is_drawn_as_one_made_so() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 640, 360);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-landscape", &source).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        // (on the ground some metres ahead, seen from above and aside)
        let (x, z) = (cam.eye[0] + 6.0 * cam.yaw.sin(), cam.eye[2] - 6.0 * cam.yaw.cos());
        let mut down = (0..8000).map(|n| cam.eye[1] + 40.0 - 0.05 * f64::from(n));
        let ground = down.find(|&y| renderer.tree_lod.shown_at([x, y, z]).is_some_and(|c| c.1 != 0)).expect("the ground");
        let at = [x - 0.5, ground + 0.1, z - 0.5];
        let cam = Camera::look_at([x + 1.0, ground + 1.35, z + 1.2], [x, ground + 0.35, z], 60.0);
        renderer.warm_up(&ctx, &cam, target.width, target.height, 16).expect("warm_up");
        renderer.options.post.aa_mode = crate::post::AaMode::None;

        let turn = glam::DQuat::from_rotation_y(0.5).to_array();
        let mut slab = tp_voxel::SparseVolume::new(tp_math::IVec3::new(96, 32, 96));
        for (x, y, z) in (0..96).flat_map(|x| (0..32).flat_map(move |y| (0..96).map(move |z| (x, y, z)))) {
            if (x / 12 + z / 12) % 2 == 0 || y < 20 {
                slab.set(x, y, z, 1);
            }
        }
        // (a heap laid on a corner of it, over its box)
        let mut heaped = slab.clone();
        heaped.dims.y = 64;
        for (x, y, z) in (8..60).flat_map(|x| (20..64).flat_map(move |y| (30..90).map(move |z| (x, y, z)))) {
            if (x - 34) * (x - 34) + (z - 60) * (z - 60) < (64 - y) * (64 - y) / 3 {
                heaped.set(x, y, z, 2);
            }
        }
        let (slab, heaped) = (std::sync::Arc::new(slab), std::sync::Arc::new(heaped));
        let settle = |r: &mut VoxelRenderer, images: usize| {
            for _ in 0..images {
                r.render_frame(&ctx, &cam, &target.view, target.width, target.height, 1.0).expect("render_frame");
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            target.read_rgba8(&ctx).unwrap()
        };
        // Its image lit, then which object and how fine, its normals, how far; and what it is found by.
        let seen = |r: &mut VoxelRenderer| {
            let lit = settle(r, 128);
            let views = [3, 4, 9].map(|mode| {
                r.options.view_mode = mode;
                settle(r, 2)
            });
            r.options.view_mode = 0;
            let e = r.objects.entries.iter().find(|e| e.id == "slab").unwrap();
            (lit, views, (e.dims, e.occupied_lo, e.occupied_hi, e.grid, e.rg, e.r_level, e.volume.solid_count), e.root)
        };
        // How far each pixel is, in tenths of a millimetre.
        let far = |r: &mut VoxelRenderer| -> Vec<i32> {
            r.options.view_mode = 9;
            let p = settle(r, 1);
            r.options.view_mode = 0;
            p.chunks(4).map(|p| i32::from(p[0]) | i32::from(p[1]) << 8 | i32::from(p[2]) << 16).collect()
        };
        assert!(renderer.sync_object_volume("slab", &slab, at, turn));
        let first = seen(&mut renderer);
        let before = far(&mut renderer);
        let budget = std::mem::replace(&mut renderer.options.object_ms, 0.0);
        assert!(renderer.sync_object_volume("slab", &heaped, at, turn));
        let at_once = far(&mut renderer);
        renderer.options.object_ms = budget;
        let grown = seen(&mut renderer);
        let then = far(&mut renderer);
        assert!(renderer.remove_object("slab"));
        // (gone from the shadows' maps too)
        settle(&mut renderer, 32);
        assert!(renderer.sync_object_volume("slab", &heaped, at, turn));
        let made = seen(&mut renderer);

        let off = |a: &[u8], b: &[u8], by: i32| a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| (0..3).any(|k| (i32::from(a[k]) - i32::from(b[k])).abs() > by)).count();
        if let Some(d) = std::env::var_os("TP_PICTURES") {
            for (name, s) in [("slab", &first), ("grown", &grown), ("made", &made)] {
                crate::context::write_png(&PathBuf::from(&d).join(format!("{name}.png")), 640, 360, &s.0).unwrap();
            }
        }
        // (the object and what is about it: the edge of a shadow far from there is not traced again at the same time)
        let about = |p: &[u8]| -> Vec<u8> { p.chunks(4).enumerate().filter(|(i, _)| (200..520).contains(&(i % 640)) && (80..300).contains(&(i / 640))).flat_map(|(_, c)| c.to_vec()).collect() };
        let (lit, laid) = (off(&about(&grown.0), &about(&made.0), 12), off(&first.0, &grown.0, 12));
        let views = [0, 1, 2].map(|k| off(&grown.1[k], &made.1[k], 0));
        println!("{laid} pixels changed by the heap; grown and made so: {lit} pixels lit otherwise, {views:?} of another object, normal, distance");
        println!("found by {:?}, made so by {:?}", grown.2, made.2);
        // (3 cm: two of the cells it is drawn by there. Where the heap is not: its own matter is new, and comes finer as any. Its rim, coarse meanwhile, still covers some of
        // the slab, and a few edges beside it are a pixel aside: 99 pixels, against 10 529 all over the slab when its tree was made again)
        let coarse = (0..then.len()).filter(|&i| (then[i] - before[i]).abs() < 300 && (at_once[i] - then[i]).abs() > 300).count();
        println!("{coarse} pixels over 3 cm off in the image that has it so first; the same tree: {}", grown.3 == first.3);
        assert!(laid > 2000, "{laid} pixels changed by the heap");
        assert!(coarse < 200, "{coarse} pixels over 3 cm off in the image that has it so first");
        assert_eq!(grown.2, made.2, "its box, its entries");
        assert_eq!(views, [0; 3], "pixels of another object, normal, distance");
        assert!(lit <= 10, "{lit} pixels lit otherwise");
    }

    /// The lighting of the matters seen close is there at the end of the load (made at the first image, it held the game for two seconds), and not made
    /// where a scene asks for none.
    #[test]
    fn the_close_lighting_is_made_by_the_load() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
        let source = FsAssetSource::new(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        for (id, asks) in [("test-plants", false), ("test-matters", true)] {
            let loaded = load_scene(id, &source).expect("load scene");
            let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
            renderer.warm_up(&ctx, &cam, target.width, target.height, 2).expect("warm_up");
            assert_eq!((renderer.close_up.wanted, renderer.close_pipes[0].made.is_some(), renderer.close_pipes[1].made.is_some()), (asks, asks, false), "{id}");
        }
    }

    #[test]
    fn sky_grid_propagation_stays_aligned_with_columns() {
        let oracle_scenes = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !oracle_scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let target = OffscreenTarget::new(&ctx.device, 320, 180);
        let mut renderer =
            VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format)
                .expect("create VoxelRenderer");
        let source = FsAssetSource::new(&oracle_scenes);
        let loaded = load_scene("dunes", &source).expect("load scene");
        let cam = renderer.load_scene(&ctx, &loaded).expect("renderer load_scene");
        renderer.warm_up(&ctx, &cam, target.width, target.height, 8).expect("warm_up");
        for f in 0..8 {
            renderer
                .render_frame(&ctx, &cam, &target.view, target.width, target.height, f as f32 * 0.016)
                .expect("render_frame");
        }
        let g = &renderer.lighting.fine_grid;
        let [w, h, d] = g.dims;
        let bpr = (w * 4).div_ceil(256) * 256;
        let total = (bpr * h * d) as u64;
        let mk_stg = |lbl: &str| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: total,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let sa = mk_stg("sa");
        let sb = mk_stg("sb");
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for (tex, dst) in [(&g.tex_a, &sa), (&g.tex_b, &sb)] {
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: dst,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
            );
        }
        ctx.queue.submit(Some(enc.finish()));
        let ra = ctx.map_and_read(&sa, total).unwrap();
        let rb = ctx.map_and_read(&sb, total).unwrap();
        let p = &renderer.params;
        let base_y = p.sky_grid_lo[1] as i32;
        let wrap_y = p.sky_grid_wrap[1] as i32;
        let top_ty = (base_y + h as i32 - 1 + wrap_y).rem_euclid(h as i32) as u32;
        let written = if g.at == 1 { &rb } else { &ra };
        let mut top_lit = 0usize;
        let mut alpha_mismatches = 0usize;
        for tz in 0..d {
            for ty in 0..h {
                let ro = ((tz * h + ty) * bpr) as usize;
                for tx in 0..w {
                    let o = ro + (tx * 4) as usize;
                    if ra[o + 3] != rb[o + 3] {
                        alpha_mismatches += 1;
                    }
                    if ty == top_ty && written[o] >= 250 && written[o + 2] >= 250 && written[o + 3] == 0 {
                        top_lit += 1;
                    }
                }
            }
        }
        assert_eq!(
            alpha_mismatches, 0,
            "spread pass must never shift full-cell occupancy relative to column pass (gridMod wrap bug)"
        );
        assert!(
            top_lit > (w * d) as usize * 95 / 100,
            "open desert top layer should have >95% full-sky texels, got {top_lit}/{}",
            w * d
        );
    }
}
