//! `tp-world` — Unified OS-agnostic voxel simulation world for `toopetit-rs`.
//!
//! Orchestrates streamed level-0 terrain columns, copy-on-write `VoxelObject`s, `tp-physics`
//! (`rapier3d`, voxel contacts, granular sand, fracture, structural collapse, vehicles,
//! kinematics, soft bodies, shallow water, fire), articulated animated/ragdoll actors,
//! weather, transactional edits with undo/redo, and deterministic `StepRules` hooks.
//! Zero `wgpu`/`winit`/`egui`/`std::fs` dependencies; 100% `wasm32-unknown-unknown` compatible.

pub mod actor_models;
pub use actor_models::ACTOR_TOOL_MODELS;
pub mod actor_parts;
pub use actor_parts::ActorToolOutcome;
pub mod actor_physics;
pub mod actor_seats;
pub use actor_seats::{SeatAnswer, SeatRequest, SeatSwapped};
pub mod actors;
mod column_copy;
#[cfg(not(target_arch = "wasm32"))]
mod column_pool;
pub mod commands;
pub mod crater_carve;
pub mod cut_body;
pub mod cut_resting;
mod fire_world;
pub mod crash_world;
mod fracture_world;
pub mod fractures;
mod soft_world;
mod grain_world;
pub mod loose;
mod loose_parts;
mod piece_boxes;
pub mod mirror;
pub mod mirror_vehicles;
pub mod saved;
mod scattered;
mod struck;
pub mod supports;
pub mod model_actors;
pub mod models;
pub mod object;
pub mod queries;
pub mod regional;
pub mod regional_lattice;
pub mod storage;
mod rigid_joints;
pub mod held;
pub mod place;
pub mod rules;
pub mod session;
pub mod shape_raster;
mod springs;
pub mod standing_rivers;
pub mod step_rules;
pub mod world_queries;
mod cuts_ahead;
mod islands_beside;
pub mod terrain_islands;
mod shared_work;
pub mod terrain_stream;
pub mod transactions;
pub mod taken;
mod tints;
pub mod vehicle_kits;
pub mod vehicles_world;
mod still_bodies;
mod ground_wait;
mod water_off;
pub use water_off::WATER_SPEED;
pub mod water_particles_world;
pub mod water_world;
pub mod weather;
pub mod world;

pub use actors::{ACTOR_FAR_DIST_M, Actor, ActorMode, ActorPartBinding, Actors, GLUED_PART_DIST_M};
pub use model_actors::{ActorChanges, ActorHit, HitKind, ModelParts};
pub use commands::{
    Command, CommandOutcome, ExplodeReport, ModifyOp, ModifyReport, ModifyShape, UndoMode, VelocityBody,
};
pub use models::{
    ModelJointKind, ModelPart, VoxelModel, evaluate_walk_poses, procedural_humanoid,
};
pub use object::{Mode, ObjectAnchor, ObjectLight, ScatterMark, VoxelObject};
pub use queries::{WorldHitTarget, WorldRayHit, find_spawn, raycast_world};
pub use regional::RegionalPart;
pub use storage::{ChunkRecord, ChunkStore, MemoryStore, load_regional_volume, regional_key, save_regional_volume};
pub use rules::{RenderObjectPose, RenderSnapshot};
pub use step_rules::{
    ACTION_STEPS, ACTIONS_MOST, ActorView, AnswerId, NoRules, PlayerView, RulesState, StepAction, StepContext, StepRules,
};
pub use terrain_stream::{
    COL_BLOCK, COL_SIDE, COL_SIZE_M, ColSquare, CraterRecord, DEEPEN_ASKED, DEEPEN_MS, GrownColumn,
    MAX_COLUMN, SHALLOW_FAR, SHALLOW_NEAR, TerrainColumn, TerrainGenConfig, TerrainStream,
};
pub use cut_body::SliceReport;
pub use transactions::{
    BrickDelta, BrickState, MAX_LOG_BYTES, MAX_TRANSACTIONS, TargetVolume, TransactionEntry,
    TransactionLog,
};
pub use vehicles_world::{Imprinted, VehiclesState};
pub use weather::{HeavyStorm, PRESET_FADE, STORM_HEAVY, WeatherCommand, WeatherPreset};
pub use world::{FIXED_DT, GranularMatter, SceneJet, StepPace, VoxelWorld, WorldStats};
pub use world_queries::{ActorsFilter, Pending, Query, QueryFilter, QueryHit, SPAWN_DEFAULTS, SpawnOptions, WorldQueries};
pub use place::{PlaceLight, PlaceReport, PlaceRequest};
pub use vehicle_kits::{AddedVehicle, VehicleRefused};
pub use session::{Session, SessionError, SessionOptions};
