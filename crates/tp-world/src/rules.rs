//! The lock-free renderer snapshot of a step (the game's rules: `step_rules.rs`).

use glam::{DQuat, DVec3, Vec3};
use tp_physics::{DustCloudEvent, FlameEmitter, ObjectId, WaterTileSnapshot};


/// Render-ready pose of one dynamic or moved voxel object.
#[derive(Debug, Clone, Copy)]
pub struct RenderObjectPose {
    pub id: ObjectId,
    pub position: DVec3,
    pub rotation: DQuat,
    pub revision: u64,
}

/// Published end-of-tick snapshot consumed by `tp-render` without locking simulation state.
#[derive(Debug, Clone, Default)]
pub struct RenderSnapshot {
    pub tick: u64,
    pub time_s: f64,
    pub floating_origin: DVec3,
    pub object_poses: Vec<RenderObjectPose>,
    pub dirty_columns: Vec<(i32, i32)>,
    pub flame_emitters: Vec<FlameEmitter>,
    pub dust_clouds: Vec<DustCloudEvent>,
    pub water_tiles: Vec<WaterTileSnapshot>,
    pub debris_segments: Vec<f32>,
    pub steam_events: Vec<Vec3>,
}
