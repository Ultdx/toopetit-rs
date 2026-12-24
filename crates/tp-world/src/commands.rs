//! Strongly-typed simulation command protocol (`protocol.ts` -> Rust enum).

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use tp_physics::{JointTone, ObjectId, VehicleCommand, VehicleControls};

use crate::object::Mode;
use crate::weather::WeatherCommand;

/// Geometric region for `modify-volume/v1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ModifyShape {
    Sphere {
        center: [f64; 3],
        radius_m: f64,
    },
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    Blade {
        center: [f64; 3],
        normal: [f64; 3],
        half_width_m: f64,
        half_thickness_m: f64,
    },
    /// A box turned any way: `half_extents` (m) each side of its centre along its own axes, `rotation` theirs (a quaternion, x, y, z, w). Two laid end to end leave no cell between them.
    Slab {
        center: [f64; 3],
        half_extents: [f64; 3],
        rotation: [f64; 4],
    },
}

/// Operation for `modify-volume/v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModifyOp {
    Remove,
    Add,
    Replace,
}

/// Undo conflict checking policy (`undo/v1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UndoMode {
    #[default]
    Strict,
    Live,
    None,
}

/// Blast report returned by [`Command::Explode`].
#[derive(Debug, Clone, Default)]
pub struct ExplodeReport {
    pub center: DVec3,
    pub radius_m: f64,
    pub terrain_cells_removed: u64,
    pub object_cells_removed: u64,
    /// Objects being broken: their pieces come over the next steps (`VoxelWorld::fractures`).
    pub fractured_objects: usize,
    pub grains_released: usize,
    pub bricks_ignited: usize,
    /// Cells of the crater thrown as loose matter (`blastLoose`).
    pub loose_cells: u64,
}

/// Report returned by [`Command::ModifyVolume`].
#[derive(Debug, Clone, Default)]
pub struct ModifyReport {
    pub transaction_id: u64,
    pub cells_changed: u64,
    pub objects_touched: usize,
    pub columns_touched: usize,
}

/// Result of executing a [`Command`] on [`crate::VoxelWorld`].
#[derive(Debug, Clone)]
pub enum CommandOutcome {
    Ok,
    Explode(ExplodeReport),
    Modify(ModifyReport),
    Spawned(ObjectId),
    Undone(u64),
    Redone(u64),
    Refused(String),
    /// `place/v1`'s answer: the object made, or why not.
    Placed(crate::place::PlaceReport),
    /// `PlaceGroup`'s: each object made, in order, or of each what is wrong with it (none of them placed).
    PlacedGroup(Vec<crate::place::PlaceReport>),
    /// What a slice made.
    Sliced(crate::cut_body::SliceReport),
    /// How many things a command did (`velocity/v1`: the bodies whose velocities it set).
    Count(u32),
    /// `vehicle/v1`'s `seat`: the seat taken or left.
    Seated(crate::actor_seats::SeatAnswer),
    /// A mirror's (`tp-net`): sent to its server, which applies it; what it did comes with the server's states.
    Sent,
}

/// One body of `velocity/v1`: its object, its linear velocity (m/s, its centre of mass's) and angular velocity (rad/s) in the world's
/// frame; one left out kept.
#[derive(Debug, Clone, Copy)]
pub struct VelocityBody {
    pub object: ObjectId,
    pub linear: Option<DVec3>,
    pub angular: Option<DVec3>,
}

impl Command {
    /// The longest side (m) of the box of matter it may change or make, `None` for one that does neither or is held elsewhere (a throw's
    /// ball, a fire, `place/v1`).
    pub fn span_m(&self) -> Option<f64> {
        Some(match self {
            Self::Dig { radius_m, .. } | Self::Bullet { radius_m, .. } | Self::Explode { radius_m, .. } | Self::Recolor { radius_m, .. } => radius_m.abs() * 2.0,
            Self::ModifyVolume { shape, .. } => {
                let (lo, hi) = crate::transactions::shape_world_aabb(shape);
                (hi - lo).to_array().into_iter().fold(0.0, |a, b| if b.is_nan() { b } else { b.max(a) })
            }
            Self::AddBlock { dims_cm, .. } => f64::from(dims_cm.iter().copied().max().unwrap_or(0)) * tp_voxel::VOXEL,
            _ => return None,
        })
    }
}

/// Strongly-typed command dispatched to [`crate::VoxelWorld::apply_command`].
#[derive(Debug, Clone)]
pub enum Command {
    /// An object parted along the plane through `point` across `normal`, no matter lost, its sides leaving each other at `apart_mps`: each
    /// piece a body of its own (`cut_body.rs`).
    Slice {
        object: ObjectId,
        point: DVec3,
        normal: DVec3,
        apart_mps: f64,
    },
    Dig {
        center: DVec3,
        radius_m: f64,
        material: Option<u8>,
    },
    Shoot {
        origin: DVec3,
        dir: DVec3,
        speed_mps: f64,
        radius_m: f64,
        material: u8,
    },
    /// A bullet's hit (the oracle's `shoot` command, `voxel-world.ts`): the matter of a sphere of `radius_m` at `point` taken as
    /// its hardness allows (`damage`: matter m within `radius (1 − 0.35 hardness / energy)`), a sixth of it thrown as spall (48
    /// specks at most, 0.8 s) toward the free side and the shooter, the body hit (`object`) pushed by `impulse` N·s along
    /// `direction`.
    Bullet {
        point: DVec3,
        direction: DVec3,
        radius_m: f64,
        energy: f64,
        impulse: f64,
        object: Option<ObjectId>,
    },
    Explode {
        center: DVec3,
        radius_m: f64,
        force: f64,
        ignite: bool,
        seed: u32,
    },
    /// `modify-volume/v1`: `targets` (the objects' ids) edits those objects only, never the terrain, up to 64 M cells when they are all
    /// regional (8 M otherwise); none: whatever the shape overlaps.
    ModifyVolume {
        shape: ModifyShape,
        op: ModifyOp,
        material: u8,
        only_materials: Option<Vec<u8>>,
        undo: UndoMode,
        targets: Option<Vec<ObjectId>>,
    },
    /// A block of `dims_cm` voxels of one matter, of any mode, made at once (the port's, for tests and tools: not the oracle's
    /// `create-structure/v1`); undone by taking it away.
    AddBlock {
        name: String,
        origin: DVec3,
        rotation: DQuat,
        dims_cm: [i32; 3],
        material: u8,
        mode: Mode,
        undo: UndoMode,
    },
    /// `create-structure/v1` (`VoxelWorld::create_structure`): an empty regional static object for a player's construction, 16 to
    /// 16 384 voxels a side, its corner at `position`; named `id` (else `structure-<n>`), labelled `name`; `material` its nominal
    /// matter. Its matter comes by `modify-volume/v1` with its id in `targets`. Never undone.
    CreateStructure {
        id: Option<String>,
        name: Option<String>,
        position: DVec3,
        rotation: DQuat,
        dims: [i32; 3],
        material: u8,
    },
    Undo {
        mode: UndoMode,
    },
    Redo,
    Recolor {
        object: ObjectId,
        center: DVec3,
        radius_m: f64,
        paint: u8,
    },
    /// `weather/v1`: an event of the authority's weather (`VoxelWorld::weather_command`).
    Weather(WeatherCommand),
    Ignite {
        center: DVec3,
        radius_m: f64,
    },
    Douse {
        center: DVec3,
        radius_m: f64,
    },
    Push {
        object: ObjectId,
        impulse: DVec3,
        point: Option<DVec3>,
    },
    /// Steering push (`push/v1` with `hit: false`): applies the impulse without recording an `ActorHit`.
    PushSilent {
        object: ObjectId,
        impulse: DVec3,
        point: Option<DVec3>,
    },
    SetVelocity {
        object: ObjectId,
        linear: DVec3,
        angular: Option<DVec3>,
    },
    /// `velocity/v1`: velocities given to bodies as they are before the next step (64 at most; static, kinematic and mounted objects
    /// skipped), applied where a push is, before the step's speed caps; with `contacts`, the bodies held off the static matter together at
    /// the next step (`tp_physics::hold_off`: `HoldOptions::default()` is `contacts: true`). Answers how many bodies it set.
    Velocity {
        bodies: Vec<VelocityBody>,
        contacts: Option<tp_physics::HoldOptions>,
    },
    /// `vehicle/v1`'s `seat` (`actor_seats.rs`): a seat taken or left, an actor of the world carried by it or set down.
    VehicleSeat(crate::actor_seats::SeatRequest),
    SetTimeScale {
        scale: f64,
    },
    WaterPour {
        wx: f64,
        wz: f64,
        volume_m3: f64,
    },
    WaterSource {
        wx: f64,
        wz: f64,
        depth_cells: f64,
    },
    WaterFlow {
        wx: f64,
        wz: f64,
        rate_l_per_s: f64,
        drain: bool,
    },
    WaterStop {
        wx: f64,
        wz: f64,
    },
    SetMotor {
        joint_id: String,
        target: Option<f64>,
        aim: Option<DQuat>,
        tone: Option<JointTone>,
    },
    SetPose {
        object: ObjectId,
        position: DVec3,
        rotation: DQuat,
    },
    VehicleDrive {
        vehicle_id: u32,
        controls: VehicleControls,
    },
    /// `vehicle/v1`: controls given (others kept), an autopilot's path and pace (`vehicles.ts:Vehicles.command`).
    Vehicle {
        vehicle_id: u32,
        command: VehicleCommand,
    },
    ActorRagdoll {
        actor_id: u32,
        active: bool,
        impulse: Option<DVec3>,
    },
    ActorRevive {
        actor_id: u32,
    },
    /// `actor/v1`, `actor-spawn/v1`, or `actor-remove/v1` on model actors (`model_actors.rs`): the oracle's JSON command
    /// as written (absent, null, or present fields each carry their own meaning).
    ModelActor(serde_json::Value),
    /// A `Dig`, `Bullet`, or `Explode` command aimed at the animated actor poses shown at fractional step `tick`
    /// (`voxel-world.ts:poseSeen`, `reach`). For `Dig` and `Bullet` targeting a specific part, `object`, `local` (metres in
    /// that part at `tick`), and `energy` may be provided; when `local` is `None`, it is derived from the world point and
    /// `pose_seen(object, Some(tick))`.
    Aimed {
        tick: f64,
        object: Option<ObjectId>,
        local: Option<DVec3>,
        energy: Option<f64>,
        command: Box<Command>,
    },
    GrabStart {
        object: ObjectId,
        local_point: DVec3,
        target: DVec3,
        max_force: f64,
    },
    GrabMove {
        target: DVec3,
    },
    GrabRelease,
    /// `place/v1`: a parts prefab put down at a point (`place.rs`).
    Place(Box<crate::place::PlaceRequest>),
    /// Several of them at once ([`crate::VoxelWorld::place_group`]): all put down or none, undone together.
    PlaceGroup {
        requests: Vec<crate::place::PlaceRequest>,
        undo: UndoMode,
    },
    /// An object taken out of the world, its envelope with it ([`crate::VoxelWorld::take_out`]); undone, it is put back.
    RemoveObject {
        object: ObjectId,
        undo: UndoMode,
    },
    /// A vehicle of another scene (`scene`'s object `vehicle`) added near `near`, its front toward `heading` (degrees), where it fits; its
    /// model read by the world's host ([`crate::VoxelWorld::vehicle_kits`]). Named `name` (else `<vehicle>-<n>`).
    AddVehicle {
        scene: String,
        vehicle: String,
        name: Option<String>,
        near: DVec3,
        heading: f64,
    },
    /// A vehicle and its parts taken away (`name`: its chassis' object); refused while another player drives it.
    RemoveVehicle { name: String },
    /// The hour of the day the world is drawn at (0 to 24; `None`: the scene's), the same for every player (`day/v1`'s hour).
    SunHour { hour: Option<f32> },
}
