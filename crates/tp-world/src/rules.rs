//! Game-loop rule hook trait (`StepRules` — Invariant #14) and lock-free renderer snapshot.

use glam::{DQuat, DVec3, Vec3};
use tp_physics::{DustCloudEvent, FlameEmitter, ObjectId, WaterTileSnapshot};

use crate::commands::Command;
use crate::weather::WeatherSnapshot;

/// High-level game action forwarded into [`StepRules::on_action`].
#[derive(Debug, Clone)]
pub enum GameAction {
    Command(Command),
    Trigger { name: String, point: DVec3 },
}

/// Minimal state visible to [`StepRules`] callbacks during a step.
pub struct RuleView<'a> {
    pub tick: u64,
    pub time_s: f64,
    pub dt: f64,
    pub queued_commands: &'a mut Vec<Command>,
}

/// Game-specific deterministic rule hooks cleanly separated from engine simulation
/// (Critical Invariant #14: engine code never imports game logic).
pub trait StepRules: Send {
    fn on_start(&mut self, _view: &mut RuleView<'_>) {}
    fn on_action(&mut self, _action: &GameAction, _view: &mut RuleView<'_>) {}
    fn on_step(&mut self, _view: &mut RuleView<'_>) {}
}

/// Default no-op rules implementation for sandbox / viewer / benchmarks.
#[derive(Default)]
pub struct NoopRules;

impl StepRules for NoopRules {}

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
    pub weather: WeatherSnapshot,
    pub object_poses: Vec<RenderObjectPose>,
    pub dirty_columns: Vec<(i32, i32)>,
    pub flame_emitters: Vec<FlameEmitter>,
    pub dust_clouds: Vec<DustCloudEvent>,
    pub water_tiles: Vec<WaterTileSnapshot>,
    pub debris_segments: Vec<f32>,
    pub steam_events: Vec<Vec3>,
}
