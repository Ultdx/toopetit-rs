//! Unified native Rust physics engine for `toopetit-rs` (`wasm32`-ready, zero `wgpu`/`winit`/`egui`).
//!
//! Combines in-process `rapier3d 0.36` (with 64 m floating-origin shifting), `rayon`-parallel
//! voxel-read static contacts (`StaticMatter` + `VoxelContacts`), raycast walking (`Character`),
//! articulated active-ragdoll drives (`drive_joints` + `hold_off` + `guard_half_turns`), and
//! (in sub-phases 3B–3E) granular sand, islands, structural fracture, vehicles/crashes,
//! kinematics, soft bodies, shallow water, and fire.

pub mod air_map;
pub mod basins;
pub mod crash;
pub mod deform;
pub mod dent;
pub mod fire;
pub mod floating_origin;
pub mod flow;
pub mod fracture;
pub mod fracture_job;
pub mod fracture_plan;
pub mod granular;
pub mod granular_flight;
pub mod granular_relax;
mod hollows;
pub mod granular_throw;
pub mod ground_map;
pub mod held_off;
pub mod imprint;
pub mod islands;
pub mod parts;
pub mod plastic;
pub mod joint_drive;
pub mod kinematics;
pub mod ordered;
pub mod pockets;
pub mod rapier_world;
pub mod shallow;
pub mod slice;
pub mod soft;
pub mod static_matter;
pub mod structure;
pub mod vehicles;
pub mod voxel_contacts;
pub mod walker;
mod walker_contacts;
pub mod crossing;
pub mod walker_moves;
pub mod water_particles;
pub mod water_pbf_cpu;
pub mod water_thread;
pub mod waves;

pub use dent::DentJob;
pub use plastic::{CrushJob, LATTICE as PLASTIC_LATTICE, ObjectFrame, Obstacle, PlasticNet, plane_at};
pub use crash::{
    CAMPBELL_STIFFNESS, CrushResult, DentSize, PloughResult, break_reach, campbell_crush_depth, dent_size,
    crush_volume_plastic, plough_furrow_in_volume, tear_volume,
};
pub use fire::{Burning, Fire, FireConfig, FireRef, FireStats, FireWorld, FlameEmitter};
pub use floating_origin::{FloatingOrigin, SHIFT_STEP, SHIFT_THRESHOLD};
pub use flow::{
    FLOW_FALLING, FLOW_FULL, FLOW_KNOWN, FLOW_LEAST, FLOW_LEVELS, FLOW_MOST, FLOW_SOLID,
    FLOW_SOURCE, FLOW_SQUEEZE, FlowBlock, FlowLayer, FlowMode, FlowStats, flow_block_coords,
    flow_block_key, flow_cell_coords, flow_cell_key, flow_stable,
};
pub use fracture::{
    CHUNK_BOUNCE, CHUNK_CELLS, CHUNK_FREE_TICKS, CHUNK_SLIDES, CHUNK_STEP, CORE_KEY,
    DustCloudEvent, EDGE_CELL, EDGE_NOISE, FEET_DIRS, FlyingChunk, FractureMask, FractureOutput,
    FracturePiece, FracturePlan, SMASH_CELLS, SMASH_LEAST, SMASH_MOST, SPLIT_KEY, core_parts,
    chunk_around, chunk_holder, densities, execute_fracture, fracture_seeds, step_flying_chunks,
};
pub use fracture_job::{
    BrickBefore, CELL_BRICK, FractureJob, FractureWrite, MasonryUnit, WHOLE_BRICK, cell_reach, draw_hash, edge_factor,
    nearest_seed, piece_of, plan_box, seed_reach, sub_seeds,
};
pub use fracture_plan::{BLAST_ROUGH, FractureSettings, LUMP_CELLS, blast_plan, plan_seed, whole_plan};
pub use granular::{
    DEPOSIT_CELLS, DebrisField, DustParticle, Grain, Granular, GranularTable,
    MAX_CLUMP, MAX_DEBRIS, MAX_DROP, MAX_GRAINS, POUR_DROP, RELAX_CHECKS, REPOSE_BASE,
    SEGMENT_FLOATS,
};
pub use granular_relax::{Calm, GrainWorld, RelaxStats, Relaxation, Space};
pub use granular_throw::{GrainBlast, GrainParent, Thrown, piece_side};
pub use held_off::{HOLD_DEFAULTS, HeldBody, HoldOptions, HoldStats, hold_off};
pub use imprint::{
    FootSide, Gait, GroundProbe, ImprintParams, ImprintTable, OneColumn, PACKED_CELLS, PressOutcome, PrintChange, PrintColumn,
    PrintGround, SOLE_LENGTH, SOLE_WIDTH, Stamp, StampResult, TreadKind, WheelContact, press_ground, sole, tread, write_print,
};
pub use islands::{
    FOOT_CELLS, Footprint, IslandResult, RUBBLE_VOXELS, TerrainColumnView, VoxelCell,
    detached_islands, shave_volume, terrain_islands,
};
pub use joint_drive::{DriveStats, DrivenJoint, JointEdge, UprightPull, drive_joints};
pub use kinematics::{
    BuiltJoint, DEG, DynamicJoint, JointKind, JointSpec, JointTone, KinematicDrive, KinematicJoint, Machines, RigidLink,
    MotionKind, SceneJointSpec,
    MotionSpec, MotorMode, MotorSpec, ProfileSpec, RepeatMode, STOP_MOST, TransformPose,
    angles_quat, clamp_aim, eval_profile, move_of,
};
pub use rapier_world::{
    BodyImpact, BodyKind, CALM_DRIFT, CALM_TIME, CALM_TURN, CCD_CHASSIS, CCD_STEP,
    CollisionFilterMeta, DEFAULT_KNOCK_SPIN, DEFAULT_SPEED_MOST, DEFAULT_SPIN_MOST, GrabState, HALF_MARGIN_DEG,
    HALF_SLACK_DEG, HalfTurnJoint, HoldGroup, JOLT_STEPS, PhysicsEngine, PhysicsStepStats, REST_DRIFT, REST_TURN, RUBBLE_KICK,
    VoxelPhysicsHooks, friction_of,
};
pub use waves::{sea_wave, sea_wave_varied, swell_fields, wave_phases};
pub use water_particles::{
    ClusterVolume, FluidBox, ParticleWater, WATER_CELL_M, WATER_CLUSTER_VOXELS, WATER_DEFAULT_RHO0,
    WATER_LOAD_SMOOTHING, WATER_STEP_DT, WaterGpuBackend, WaterLoad, WaterParticle, WaterStepArgs,
    WaterStepResult, WaterTimings, density_volumes, pack_colliders_bvh,
};
pub use air_map::{AirMap, AirMapReader, AirMapSource};
pub use ground_map::{
    GroundMap, GroundMapReader, GroundMapReaderGround, GroundMapSource, GroundMapWriterGround,
    GroundSourceAdapter, READER_WALL_CELLS,
};
pub use basins::{BASIN_LIMIT, Basin, BasinMessage, BasinTileMessage, Outlet, POCKET};
pub use pockets::{CaveWater, Pocket, PocketWorld, Pockets};
pub use shallow::{
    CALM, FILM, FLOWING, LAVA_SET, SEA_WIND, STILL, SeaMap, ShallowConfig, ShallowWater, TILE_SIDE,
    FLOW_FLOATS, Ground, SEA, TileGround, WATER_FLOATS, WATER_FOOT, WaterCommand, WaterFrameSnapshot, half_bits,
    WaterStats, WaterThread, WaterTile, WaterTileSnapshot, set_lava,
};
pub use water_thread::{WaterLink, WaterMirror, WaterRunner, WaterStepInput, WaterThreadInit};
pub use soft::{
    GRID as SOFT_GRID, NoContacts, SoftBody, SoftCarrier, SoftContacts, SoftLink, SoftManifold, SoftNode, SoftStep, SoftTopology,
    rotate_js,
};
pub use static_matter::{
    COLUMN_METRES, COLUMN_VOXELS, LIGHT_DENSITY, ObjectId, RELIEF_BEND, RELIEF_NEAR, RELIEF_SPAN,
    StaticColumnEntry, StaticContact, StaticCursor, StaticMatter, StaticObjectEntry, StaticRayHit,
    StaticTerrainView,
};
pub use structure::{BEARS_SHARE, ChunkSet, SOLID_SHARE, STRUCT_CELL, StructureNet, StructureRules, StructureSettings, StructureSolve, StructureWave};
pub use vehicles::{
    ARC, BEND_CAMBER, BEND_REACH, BEND_SPEED, BEND_TOE, CRASH_ENERGY, CRASH_EVERY, CRASH_SPEED, ChassisBody, ControlAuthority,
    CrashEvent, ENGINE_BRAKE, EngineSpec, GripTable, IMPRINT_EVERY, MountedPart, PRESS_STEP, PartSpec, Pilot, RapierChassis,
    SeatSpec, StampOwner, SuspensionSpec, TRACK_TURN, TrackSpec, TrackState, Vehicle, VehicleCommand, VehicleControls, VehicleKind,
    VehicleSpec, WHEEL_LOSS, WheelGround, WheelSpec, WheelState, WingSpec, aero, crash_marks, crash_restitution, detect_vehicle_crashes,
    part_pose, part_rest, pilot_controls, resample, track_drive, track_speeds, wheel_bend, wheel_pose,
};
pub use voxel_contacts::{
    ACTOR_SIDE, BIG_BOXES, BRITTLE_ENERGY, BodyPoints, BrittleBreakEvent, COVERED_SQ,
    ContactBodyResult, ContactBodyTask, ContactSample, DEEP, KEEP_DIST, LastBodyContacts, MARGIN,
    MAX_CONTACTS, PIECE_POINTS, POINTS_MOST, PROXY_HALF, PROXY_THICK, SLOW_SPEED, SPLINTER_ENERGY,
    VoxelContactStats, VoxelContacts, airy_box, quat_from_normal,
};
pub use crossing::{CROSSED_HEIGHT, CROSSED_THICK, Cross, Gesture, TRAVERSES, Traverse};
pub use walker_moves::{Climb, Haul, Medium, Moves, Swim};
pub use walker_contacts::{WalkerImpact, WalkerResponse};
pub use walker::{
    Character, InputSchedule, WalkerInput, WalkerQueries, WalkerState, capsule_near, capsule_ray,
    sweep_box, walk_step, walker_area,
};

/// Parallel map helper: uses `rayon` on native targets and sequential iteration on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn par_map_slice<T, R, F>(slice: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
{
    use rayon::prelude::*;
    if slice.len() <= 2 {
        slice.iter().map(f).collect()
    } else {
        slice.par_iter().map(f).collect()
    }
}

#[cfg(target_arch = "wasm32")]
#[inline]
pub fn par_map_slice<T, R, F>(slice: &[T], f: F) -> Vec<R>
where
    F: Fn(&T) -> R,
{
    slice.iter().map(f).collect()
}
