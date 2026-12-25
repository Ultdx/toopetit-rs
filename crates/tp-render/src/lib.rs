//! Native `wgpu 29` voxel renderer, GPU brick-tree terrain generator, pass profiler, and hot-reload
//! engine for `toopetit-rs` (Phase 2 — including Phase 42 visual layers natively).

pub mod atlas;
mod video_memory;
pub use video_memory::automatic_terrain_memory;

/// Frees `value` on a thread of its own (what a large scene leaves behind takes seconds to free); inline if no thread can start.
pub fn drop_later<T: Send + 'static>(value: T) {
    let _ = std::thread::Builder::new().name("tp-drop".into()).spawn(move || drop(value));
}
pub mod blades;
pub mod budget;
mod card_tiles;
pub mod close_up;
pub mod cloth;
pub mod clouds;
pub mod contact_queue;
pub mod context;
pub mod effects;
pub mod error;
pub mod far_view;
pub mod hot_reload;
pub mod leaning;
pub mod lighting;
pub mod objects;
#[cfg(not(target_arch = "wasm32"))]
mod region_thread;
pub mod regional_trees;
pub mod own;
pub mod partings;
pub mod params;
pub mod particles;
pub mod post;
pub mod precip;
pub mod programs;
mod prune;
pub mod renderer;
mod scene_look;
pub mod shaders;
pub mod shadow_boxes;
mod shadow_rays;
pub mod skins;
pub mod basins;
pub mod splashes;
pub mod styles;
mod row_lines;
pub mod surface_queue;
pub mod surfaces;
pub mod terrain_edits;
pub mod terrain_gen;
pub mod timer;
pub mod tree_lod;
pub(crate) mod crowns;
pub mod unstamp;
pub mod water;
pub mod water_pbf;
pub mod weather_frame;

pub use atlas::{
    ATLAS_HEIGHT, BrickAtlas, BrickFormat, INITIAL_ATLAS_LAYERS, MAX_ATLAS_LAYERS, ROW_BITS,
    ROW_MASK, UnitAllocator, brick_format, known_format, pack_brick_words,
};
pub use budget::{BudgetState, FrameBudget};
pub use context::{GpuCapabilities, GpuContext, OffscreenTarget};
pub use error::RenderError;
pub use hot_reload::{HotReloader, ReloadEvent};
pub use lighting::{LightingSystem, SkyState, sky_at, sky_at_with};
pub use objects::{MAX_OBJECTS, ObjectTreeEntry, SceneObjectsGpu, ScenePointLight, Stamped, TREE_ID};
pub use params::{
    GPU_PARAMS_HEAD_BYTES, GPU_PARAMS_SIZE, GpuParams, LAYER_HEAD, LAYER_STRIDE, LAYER_TOTAL,
    LAYER_WORDS, MIX_WORDS, PALETTE_ENTRIES, PALETTE_LOOKS, PackedLayers, pack_blend_groups,
    pack_layer_tables, pack_surface_tables,
};
pub use post::{AaMode, BLOOM_LEVELS, PostPipeline, PostSettings, TonemapMode};
pub use renderer::{Camera, ClearPlants, RenderOptions, RenderStats, VoxelRenderer};
pub use shaders::ShaderLibrary;
pub use skins::{SkinActor, SkinOptions};
pub use surfaces::{FoliagePassGpu, SURFACE_TILE_SIZE, SurfaceTilesGpu, TuftsPassGpu};
pub use terrain_gen::{
    DEFAULT_BATCH_NODES, GpuGeneratedNodes, GpuNodeCarve, GpuNodeCraters, GpuNodeInstance,
    GpuTerrainGen, GpuVariant, NODE_NORMAL_BYTES, REC_BYTES, REC_WORDS, VARIANT_BRICK_WORDS,
};
pub use timer::{FrameTimings, MAX_TIMED_PASSES, PassTimer, PassTiming};
pub use clouds::{CloudPassGpu, CloudSettings};
pub use precip::PrecipPassGpu;
pub use weather_frame::{Atmosphere, OVERCAST, WeatherFrame, WeatherFrameState, WeatherOptions, reset_weather_params, weather_frame};
pub use water::{SeaMapData, TILE_FLOATS, ViewCamera, WATER_FLOATS, WaterPassGpu};
pub use water_pbf::WaterPbfGpu;
pub use tree_lod::{
    BrickGpuJob, DEFAULT_DETAIL_RAD, LodTrace, RenderTreeLod, StepParts, TREE_ASKED_WORDS, TerrainRuntime, want_key,
};
