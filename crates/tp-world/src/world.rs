//! Core `VoxelWorld` orchestrator tying together `tp-voxel`, `tp-scene`, and `tp-physics`.
//!
//! 100% OS-agnostic and `wasm32`-ready (uses `web_time::Instant`, zero `wgpu`/`winit`/`std::fs`).

use std::sync::Arc;

use glam::{DQuat, DVec3, Vec3};
use rapier3d::prelude::{RigidBodyHandle, Vector};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::SlotMap;
use tp_math::IVec3;
use tp_physics::{
    BodyKind, ClusterVolume, CollisionFilterMeta, ContactBodyTask, DebrisField, DustCloudEvent, Fire, FireConfig,
    FlyingChunk, GrabState, Granular, ImprintTable, Machines,
    ObjectId, ParticleWater, PhysicsEngine, PhysicsStepStats, ShallowConfig, ShallowWater, SoftBody,
    StaticMatter, StructureNet, StructureSettings, TransformPose, Vehicle, VehicleSpec, WaterCommand, WaterGpuBackend,
    detached_islands, detect_vehicle_crashes, step_flying_chunks,
};
use tp_scene::{LoadedScene, ObjectMode, build_scene_objects};
use tp_voxel::{BrickKey, Palette, SparseVolume, VOXEL as VOXEL_SIZE_M, chunk_shapes};
use web_time::Instant;

use crate::taken::Taken;
use crate::actors::Actors;
use crate::commands::{
    Command, CommandOutcome, ExplodeReport, ModifyOp, ModifyReport, ModifyShape, UndoMode,
};
use crate::models::{VoxelModel, procedural_humanoid};
use crate::object::{Mode, VoxelObject};
use crate::queries::{WorldRayHit, find_spawn, raycast_world};
use crate::rules::{RenderObjectPose, RenderSnapshot};
use crate::step_rules::{NoRules, RulesState, StepRules};
use crate::supports::{RestsOn, SupportRegion};
use crate::terrain_stream::{TerrainGenConfig, TerrainStream};
use crate::transactions::{
    BrickDelta, TargetVolume, TransactionEntry, TransactionLog, apply_shape_to_volume,
};

/// The dust clouds a step raised, those near each other one (`dust` of the renderer merges a cloud into a young one near it, a little;
/// a building's collapse raised a cloud a piece and a wave, tens of them over the same few metres, a wall of white): within 0.75 of the
/// larger's width, the larger a fifth of the other's wider, thicker by a third of the other's, `DUST_STEP_THICK` at most, its colour
/// their mean by thickness.
pub fn coalesce_dust(events: Vec<DustCloudEvent>) -> Vec<DustCloudEvent> {
    const DUST_STEP_THICK: f32 = 0.6;
    let mut out: Vec<DustCloudEvent> = Vec::with_capacity(events.len());
    for e in events {
        let near = out.iter_mut().find(|c| (c.position - e.position).length() <= 0.75 * c.radius.max(e.radius));
        match near {
            Some(c) => {
                let (a, b) = (c.opacity, e.opacity);
                for k in 0..3 {
                    c.color[k] = (c.color[k] * a + e.color[k] * b) / (a + b).max(1e-6);
                }
                if e.radius > c.radius {
                    c.position = e.position;
                }
                c.radius = (c.radius.max(e.radius) + 0.2 * c.radius.min(e.radius)).min(c.radius.max(e.radius).max(6.0));
                c.opacity = (a.max(b) + a.min(b) / 3.0).min(DUST_STEP_THICK.max(a));
            }
            None => out.push(e),
        }
    }
    out
}

/// The flow's budget a pass in a world (cells checked, edited cells collected), a pass every step:
/// brisk granular sand settling while keeping cohesive trench crumbling well inside the 60 Hz step budget.
pub const FLOW_CHECKS: usize = 500;
pub const FLOW_COLLECTS: usize = 4_000;

/// A matter the granular flow moves, as the panel shows it ([`VoxelWorld::granular_matters`]).
#[derive(Debug, Clone)]
pub struct GranularMatter {
    pub entry: u8,
    pub name: String,
    pub enabled: bool,
    /// Its angle of repose now (degrees) and its palette's; `None` for cohesive matter that only crumbles.
    pub repose_deg: Option<f64>,
    pub base_repose_deg: Option<f64>,
    /// It crumbles (soil, grass): by its overhangs, spans and needles.
    pub cohesive: bool,
}

/// A piece this small (cells) is rubble (`RUBBLE_VOXELS`): a falling grain laid as matter, not an object.
pub const RUBBLE_VOXELS: usize = 64;
/// Columns made a step at most for grains landing where none is loaded (the others wait where they landed).
pub const DEPOSIT_COLUMNS: usize = 2;

/// A fountain's jet of a scene's water source (`WaterJet`): from its point (x, z: on the ground), `rate` L/s, its drops thrown
/// along `direction` at `speed` m/s over a cone of `spread` degrees; `seconds`: while it flows.
#[derive(Debug, Clone)]
pub struct SceneJet {
    pub point: Vec<f64>,
    pub rate: f64,
    pub direction: [f64; 3],
    pub speed: f64,
    pub spread: f64,
    pub seconds: Option<f64>,
}

/// The most particles an explosion throws (`voxel-world.ts` `BLAST_PARTICLES`).
const BLAST_PARTICLES: usize = 240;

/// Fixed simulation timestep (60 Hz).
pub const FIXED_DT: f64 = 1.0 / 60.0;

/// Simulation pacing & slow-motion clock (`StepPace`, Phase 23).
#[derive(Debug, Clone, Copy)]
pub struct StepPace {
    pub time_scale: f64,
    pub target_scale: f64,
    pub accumulator: f64,
    pub fixed_dt: f64,
    /// The steps of a frame at most (4). With fewer, a world whose steps cost more than their time slows down sooner and its picture holds better.
    pub most_steps: usize,
}

impl Default for StepPace {
    fn default() -> Self {
        Self {
            time_scale: 1.0,
            target_scale: 1.0,
            accumulator: 0.0,
            fixed_dt: FIXED_DT,
            most_steps: 4,
        }
    }
}

impl StepPace {
    /// Advance accumulator by `real_dt` and return how many fixed substeps to execute (capped at `most_steps`). What is owed past one more frame of them is
    /// dropped: kept, slow frames piled up seconds of it, and the frames went on at the most steps long after what had slowed them.
    pub fn advance(&mut self, real_dt: f64) -> usize {
        self.time_scale += (self.target_scale - self.time_scale) * (real_dt * 12.0).clamp(0.0, 1.0);
        let scaled = (real_dt * self.time_scale).clamp(0.0, 0.1);
        self.accumulator += scaled;
        let mut steps = 0usize;
        while self.accumulator >= self.fixed_dt && steps < self.most_steps {
            self.accumulator -= self.fixed_dt;
            steps += 1;
        }
        self.accumulator = self.accumulator.min(self.fixed_dt * self.most_steps as f64);
        steps
    }
}

/// Comprehensive per-step simulation telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorldStats {
    pub tick: u64,
    pub time_s: f64,
    pub step_ms: f64,
    pub stream_ms: f64,
    /// The part of `stream_ms` that made the scattered objects of the columns that arrived.
    pub scatter_ms: f64,
    /// The part of `stream_ms` that refreshed the static matter's view of the columns.
    pub statics_ms: f64,
    pub physics: PhysicsStepStats,
    pub object_count: usize,
    pub column_count: usize,
    pub actor_count: usize,
    pub vehicle_count: usize,
    pub grain_count: usize,
    pub flying_chunks: usize,
    pub burning_bricks: usize,
    pub water_active_tiles: usize,
    pub water_total_tiles: usize,
    pub dust_clouds: usize,
    pub last_blast_ms: f64,
    /// The grains' step (ms): their flight, their deposits and the flow (`step_granular`).
    pub granular_ms: f64,
    /// Its parts (ms): the edits from outside taken in, the flight and deposits, the edits collected, the flow's pass.
    pub granular_parts: [f64; 4],
    /// The last search for the terrain's islands (`terrain_islands`, ms) and the islands it detached.
    pub islands_ms: f64,
    pub islands: u64,
    /// The last sharing out of the objects cut (`split_cut_objects`, ms): what falls of each, and its bodies.
    pub cuts_ms: f64,
    /// Its parts (ms): the cuts read in the step, the pieces put in the world, the objects let go, the small pieces, the bodies made, what rested there.
    pub cuts_parts: [f64; 6],
    /// The commands answered by what was prepared for them ([`VoxelWorld::prepare_cuts`]), and those asked of an object it was prepared for in vain, since the world began.
    pub cuts_ahead: [u64; 2],
    pub total_blasts: u64,
    /// Bodies that fell under the world's floor (`kill_y`) and were removed or stopped.
    pub fallen: u64,
    /// Bodies held still until the ground they could touch is loaded, a few seconds at most (`ground_wait.rs`).
    pub waiting: usize,
}

/// What the boxes of an object's body are read from: apart from the world, for several to be read at once.
pub(crate) struct BoxesOf {
    volume: Arc<SparseVolume>,
    scale: f64,
    felled: bool,
    vehicle: bool,
    /// What a cut left (`piece_boxes.rs`): its boxes few, or not so few (`many_boxes`).
    few: Option<bool>,
}

impl BoxesOf {
    pub(crate) fn new(o: &VoxelObject) -> Self {
        Self { volume: Arc::clone(&o.volume), scale: o.density_scale, felled: o.felled, vehicle: o.vehicle_id.is_some(), few: (o.felled || o.fragment && o.broken_of.is_none()).then_some(!o.many_boxes) }
    }

    pub(crate) fn read(&self, palette: &Palette, boxes: usize, hint: i32) -> Vec<tp_voxel::Shape> {
        read_boxes(self.volume.as_ref(), palette, self.scale, self.felled, self.vehicle, self.few, boxes, hint)
    }
}

/// The boxes of matter `v`, `boxes` at most, of a density `scale` times its matter's; `hint`: `VoxelWorld::body_shapes`'s.
#[allow(clippy::too_many_arguments)]
fn read_boxes(v: &SparseVolume, palette: &Palette, scale: f64, felled: bool, vehicle: bool, few: Option<bool>, boxes: usize, hint: i32) -> Vec<tp_voxel::Shape> {
    let mass_fn = |m: u8| palette.material(palette.matter_of(m)).map_or(0.0, |mat| mat.density) * 1e-6 * scale;
    // (a felled object: its boxes per chunk under the oracle's bound for a body cut free, `budgetOf`; its foliage's then whole
    // boxes, sensors that hold nothing up, `airyBox`)
    // (one of a large box, a tree's, sliced or made again: the same, its whole box read for its few boxes took 100 to 500 ms, at each hit;
    // any piece of one: a cabin's hollow roof cut free fell through the walls it lay on, its 12 boxes filling its hollow. A vehicle's
    // boxes stay its own)
    let sliced = boxes == crate::cut_body::SLICE_BOXES;
    let hint = if sliced { 0 } else { hint };
    let shapes = if felled || (!vehicle && v.dims.as_dvec3().element_product() > 2e6) {
        crate::cut_resting::felled_shapes(v, &mass_fn)
    } else {
        chunk_shapes(v, IVec3::ZERO, v.dims, boxes, &mass_fn, hint).shapes
    };
    match few {
        Some(few) => crate::piece_boxes::few_boxes(shapes, few),
        None => shapes,
    }
}

/// The boxes of a cut's piece (`few`: [`BoxesOf`]'s), no vehicle's.
pub(crate) fn boxes_of(v: &SparseVolume, palette: &Palette, scale: f64, felled: bool, few: Option<bool>, boxes: usize) -> Vec<tp_voxel::Shape> {
    read_boxes(v, palette, scale, felled, false, few, boxes, 1)
}

/// Unified native voxel simulation world (`world.ts`).
pub struct VoxelWorld {
    pub palette: Arc<Palette>,
    pub density_lut: [f64; 256],
    pub objects: SlotMap<ObjectId, VoxelObject>,
    pub terrain: TerrainStream,
    pub static_matter: StaticMatter,
    /// The bodies that hardly move, as one on foot meets them.
    pub(crate) still_bodies: crate::still_bodies::StillBodies,
    pub physics: PhysicsEngine,
    pub granular: Granular,
    /// The share of a blast's crater thrown as loose matter that lands and is laid again (the oracle's command `loose`: 0 by
    /// default as its; its grenades and thrown charges 0.1). Cells laid and lost since the world began.
    pub blast_loose: f64,
    /// What a cut frees of an object is grains up to this many cells, a body over it (0: `RUBBLE_VOXELS`). A game that fells many trees sets some
    /// hundreds: a pine's tufts are a dozen bodies of under 500 cells.
    pub least_piece: usize,
    /// A large resting object cut (a tree) is shared out beside the steps, on threads of their own, and what falls of it falls once that is done, a few steps after the blow: the
    /// step that would have done it all took three frames' time. The pieces of ground a dig cuts off are looked for so too (`islands_beside.rs`). `false`: in the step after the
    /// cut, as the oracle.
    pub cuts_beside: bool,
    /// The pieces of ground a dig cuts off are looked for beside the steps, and nothing else is: for a game whose felled trees must be shared out in the step of the blow.
    pub ground_beside: bool,
    /// The voxels an island search explores at most in a regional object of a scene (`world.regionalIslands`, `regional.rs`).
    pub regional_islands: usize,
    pub loose_laid: u64,
    pub loose_lost: u64,
    pub debris: DebrisField,
    pub imprint_table: ImprintTable,
    pub machines: Machines,
    pub water: ShallowWater,
    pub lava: ShallowWater,
    /// Asynchronous GPU PBF particle water (`water.ts`, `water-pbf.ts`).
    pub particle_water: ParticleWater,
    pub(crate) water_gpu: Option<Box<dyn WaterGpuBackend>>,
    pub(crate) fluid_box_cache: crate::water_particles_world::FluidBoxCache,
    pub(crate) particle_water_clusters_rev: u64,
    pub(crate) particle_water_clusters: Vec<ClusterVolume>,
    pub fire: Fire,
    /// The weather's flashes that reached the ground (`weatherStrikes`), each an explosion there.
    pub weather_strikes: u64,
    /// Progressive lying-snow updater on loaded terrain columns (`stepSnow`, phase 32.4).
    pub snow_stepper: crate::weather::SnowStepper,
    pub actors: Actors,
    /// The scene's actors made of models (`model_actors.rs`).
    pub model_actors: crate::model_actors::ModelActors,
    pub vehicles: Vec<Vehicle>,
    pub vehicle_ids: Vec<u32>,
    /// The vehicles' and prints' own state: the tyres' grips, the ground probe, the prints' counts (`vehicles_world.rs`).
    pub vehicles_state: crate::vehicles_world::VehiclesState,
    pub flying_chunks: Vec<FlyingChunk>,
    /// The chunks at rest, and where the round that looks at them again is (`settledList`, `settledNext`).
    pub(crate) settled_round: (Vec<crate::fractures::Settled>, usize),
    /// The chunks the round let fall, from where they lay.
    pub(crate) fell_from: FxHashMap<ObjectId, DVec3>,
    pub dust_clouds: Vec<DustCloudEvent>,
    /// Dust clouds and steam puffs of the steps before, with the step that raised them, until the page takes them.
    pub(crate) dust_queue: Vec<(DustCloudEvent, u64)>,
    pub(crate) steam_queue: Vec<(Vec3, u64)>,
    pub transactions: TransactionLog,
    /// The game's rules of each step (`step_rules.rs`, `set_rules`), and what their runner keeps between steps.
    pub(crate) rules: Box<dyn StepRules>,
    pub(crate) rules_state: RulesState,
    /// What a loaded world's rules had kept, for the rules its game sets (`saved.rs`).
    pub(crate) rules_saved: Option<serde_json::Value>,
    /// The scene's seed (`world.seed`: the rules' random numbers start from it).
    pub seed: i32,
    pub pace: StepPace,
    pub tick: u64,
    pub time_s: f64,
    pub focus: DVec3,
    /// Optional multi-player focus points (when empty, [`Self::focus`] is used as the sole focus point).
    pub focus_points: Vec<DVec3>,
    pub stats: WorldStats,
    /// Water and lava tiles whose drawn instances must be packed again (changed, or beside one that changed:
    /// a column's corners and sides read its neighbours). Kept across substeps until the renderer takes them.
    pub water_drawn: FxHashSet<(i32, i32)>,
    /// The water's current drawn when it is played (`play_water` gives it to `ShallowWater::draw_flow`; `tp_render::WaterPassGpu::flow`).
    pub show_flow: bool,
    pub lava_drawn: FxHashSet<(i32, i32)>,
    /// Springs that dry after their `seconds` (`water-thread.ts:spring`): lava or water, column, time they stop.
    pub(crate) springs: Vec<(bool, f64, f64, f64)>,
    pub(crate) static_objects_dirty: bool,
    /// Every contact's friction the oracle's 0.65 ([`Self::set_oracle_friction`]), else each matter's.
    pub(crate) oracle_friction: bool,
    /// Granular matter flows (`Granular.relax`): what a dig or a blast leaves too steep slides and crumbles (granular 7, invariant 8).
    /// Off until a game or the panel (F3, Granular Matter) turns it on (`tp-app` starts with it on). A world's flow is a game's: its
    /// work a pass `FLOW_CHECKS`, `FLOW_COLLECTS`, a pass every step, its falls moved as cells (`Relaxation::cells_fall`): in `dunes`,
    /// digs and blasts for a minute (`tp-bench play`), 12 s on against 9 s off, p99 10.8 against 8.0 ms (51 s at the oracle's budget
    /// with its falls flown as grains).
    pub granular_flow: bool,
    /// The scene's water sources with a jet (`description.water.sources`).
    pub water_jets: Vec<SceneJet>,
    /// The feet of the water's waterfalls by tile (x, y, z, the fall's height each), as its instances were last packed.
    pub water_feet: FxHashMap<(i32, i32), Vec<f32>>,
    /// The cells of the world's objects the fire burnt to air since its islands were last looked for.
    fire_removed: Vec<(ObjectId, Vec<IVec3>)>,
    /// Where matter was taken from a support since the last step (`checkSupports`' regions).
    pub(crate) support_regions: Vec<SupportRegion>,
    /// The terrain's cells taken by digs, shots and craters since the last step (voxels of the terrain's frame): its islands are
    /// looked for around them (`terrain_islands`).
    pub(crate) terrain_taken: Taken,
    /// The structural settings (`VoxelWorld.structure`: the oracle's, a scene's `world.structure` over them).
    pub structure_settings: StructureSettings,
    /// What is being broken (`fractures.rs`).
    pub fractures: crate::fractures::Fractures,
    /// The dents and crushes queued, the vehicles' plastic networks (`crash_world.rs`).
    pub dents: crate::crash_world::Dents,
    /// Each object's main matter once known (`mainMatterOf`, `fracture_world.rs`).
    pub(crate) main_matters: rustc_hash::FxHashMap<ObjectId, u8>,
    /// The scattered objects of each loaded column (`TerrainField.loaded`'s `scatter`), and the ids of those that left their column
    /// (fell, `terrain.released`): never made again.
    pub scatter_of: FxHashMap<(i32, i32), Vec<ObjectId>>,
    pub released_scatter: FxHashSet<String>,
    pub(crate) gone_scatter: Vec<(String, crate::object::ScatterMark, [i32; 3])>,
    /// What was struck and broke lately (`struck.rs`).
    pub(crate) struck: crate::struck::Struck,
    pub(crate) scatter_ids: FxHashMap<String, ObjectId>,
    /// Under this height a body has fallen out of the world (2 m under the lowest static matter, kept with it).
    pub kill_y: f64,
    /// The scene's weather as `weather.ts` has it (the sea's wind and swell under its fronts: what a floating body feels).
    pub scene_weather: tp_scene::weather::Weather,
    /// The scene's sea level (m), if it has a sea; whether it has water at all (bodies float only then).
    pub sea_level: Option<f64>,
    pub(crate) has_water: bool,
    /// What the world gives its water besides its scene: the boxes edited, the columns to look at for caves, its infiltration.
    pub(crate) water_input: crate::water_world::WaterInput,
    /// Each body's sampled columns for its buoyancy, by its volume's revision (`VoxelWorld.floatShapes`).
    float_shapes: FxHashMap<ObjectId, FloatShape>,
    pub(crate) spawn_group_seq: u64,
    /// The felled objects not yet lying (`felling`): their spin damped once they are (`damp_felled`).
    pub(crate) felling: Vec<ObjectId>,
    /// The top of the generated relief over each column a moving body was over (`stream_pins`, `ground_wait.rs`).
    pub(crate) pin_tops: FxHashMap<(i32, i32), crate::ground_wait::ColumnTop>,
    /// The bodies held still until the ground they could touch is loaded (`ground_wait.rs`).
    pub(crate) ground_waits: Vec<crate::ground_wait::Waiting>,
    /// The columns a game wants loaded, until which step ([`Self::want_columns`]).
    pub(crate) columns_wanted: FxHashMap<(i32, i32), u64>,
    /// The pieces cut off in the pass under way, whose bodies wait for its end (`cut_resting.rs`).
    pub(crate) bodies_to_make: Option<Vec<crate::cut_resting::BodyToMake>>,
    /// The cuts worked out beside the steps (`cuts_beside`).
    pub(crate) cuts_shared: Vec<crate::cut_resting::Sharing>,
    /// The cuts worked out before their blow lands ([`Self::prepare_cuts`]).
    pub(crate) cuts_ahead: Vec<crate::cuts_ahead::Ahead>,
    /// The terrain's islands looked for beside the steps (`ground_beside`).
    pub(crate) islands_beside: crate::islands_beside::IslandsBeside,
    next_vehicle_id: u32,
    /// The objects `place/v1` made (`placed-N`).
    pub(crate) placed_seq: u64,
    default_humanoid: Arc<VoxelModel>,
    /// A client's world (`tp-net`): a mirror of a server's, its game's commands sent there rather than applied (`mirror.rs`).
    pub mirror: Option<crate::mirror::MirrorLink>,
    /// The objects made for this world's own view alone (a tool in a character's hand, `add_held_object`): never sent to the others
    /// (`tp-net`), and on a mirror their commands applied here only.
    pub visual_objects: FxHashSet<ObjectId>,
    /// View-local pose timing. Independent of replication and physics.
    frame_poses: FxHashSet<ObjectId>,
    /// The hour of the day the world is drawn at (`Command::SunHour`; `None`: the scene's).
    pub sun_hour: Option<f32>,
    /// The blasts set off by a command, with whose (`command_player`; `""` the local player's, `"server"` a mirror's other players'):
    /// a game shows the others' flash and shake (`EventPump`), 64 at most.
    pub blast_notices: Vec<(DVec3, f64, String)>,
    /// A server's copy of the water's commands and of the blasts (`tp-net`).
    pub(crate) net_more: Option<(Vec<Command>, Vec<(DVec3, f64, String)>)>,
    /// A server's copy of the dust clouds and steam puffs raised (`tp-net`: the renderer's `take_effects` drains the others).
    pub(crate) net_effects: Option<(Vec<(DustCloudEvent, u64)>, Vec<(Vec3, u64)>)>,
    /// How a vehicle of another scene is read (`Command::AddVehicle`): its host's, from its own files (none: such a command is refused).
    pub vehicle_kits: Option<crate::vehicle_kits::KitSource>,
    pub(crate) added_vehicles: u64,
    /// Who drives each vehicle (its number): the player, the step of its last control, whether seated at its first seat. Another player's
    /// controls are refused while it is seated, or for a second after its last one.
    pub vehicle_drivers: FxHashMap<u32, (String, u64, bool)>,
    /// The player whose command is being applied (`commandPlayer`, set by a server around `apply_command`; `""` the local player): its
    /// grab, the author of its transactions.
    pub command_player: String,
}

impl VoxelWorld {
    /// Construct an empty world with flat procedural ground (ideal for unit tests & benchmarks).
    pub fn new_empty(palette: Palette) -> Self {
        let mut density_lut = [1000.0; 256];
        density_lut[0] = 0.0;
        for m in 1..palette.len().min(256) {
            if let Some(mat) = palette.material(m as u8) {
                density_lut[m] = mat.density;
            }
        }
        let palette = Arc::new(palette);
        let static_matter = StaticMatter::new(&palette);
        let granular = Granular::new(&palette);
        let imprint_table = ImprintTable::from_palette(&palette);
        let default_humanoid = Arc::new(procedural_humanoid(&palette));
        // (a flat ground of columns: a world built by hand stands on it; a scene's world takes its own terrain, or none)
        let mut terrain = TerrainStream::new(None, Arc::clone(&palette));
        terrain.flat_ground = true;

        let mut world = Self {
            palette: Arc::clone(&palette),
            density_lut,
            objects: SlotMap::with_key(),
            terrain,
            static_matter,
            still_bodies: Default::default(),
            physics: PhysicsEngine::new(DVec3::ZERO),
            oracle_friction: false,
            granular_flow: false,
            granular,
            blast_loose: 0.0,
            least_piece: 0,
            cuts_beside: false,
            ground_beside: false,
            regional_islands: crate::regional::REGIONAL_ISLANDS,
            loose_laid: 0,
            loose_lost: 0,
            debris: DebrisField::new(),
            imprint_table,
            machines: Machines::new(),
            water: ShallowWater::new(ShallowConfig::default()),
            lava: ShallowWater::new(ShallowConfig::lava()),
            particle_water: ParticleWater::new(),
            water_gpu: None,
            fluid_box_cache: crate::water_particles_world::FluidBoxCache::default(),
            particle_water_clusters_rev: 0,
            particle_water_clusters: Vec::new(),
            fire: Fire::new(FireConfig::default()),
            weather_strikes: 0,
            snow_stepper: crate::weather::SnowStepper::default(),
            actors: Actors::new(),
            model_actors: Default::default(),
            vehicles: Vec::new(),
            vehicle_ids: Vec::new(),
            vehicles_state: crate::vehicles_world::VehiclesState::new(&palette),
            flying_chunks: Vec::new(),
            settled_round: (Vec::new(), 0),
            fell_from: FxHashMap::default(),
            dust_clouds: Vec::new(),
            dust_queue: Vec::new(),
            steam_queue: Vec::new(),
            transactions: TransactionLog::new(),
            rules: Box::new(NoRules),
            rules_state: RulesState::new(731),
            rules_saved: None,
            mirror: None,
            visual_objects: FxHashSet::default(),
            frame_poses: FxHashSet::default(),
            sun_hour: None,
            blast_notices: Vec::new(),
            net_more: None,
            net_effects: None,
            command_player: String::new(),
            vehicle_drivers: FxHashMap::default(),
            vehicle_kits: None,
            added_vehicles: 0,
            seed: 731,
            pace: StepPace::default(),
            tick: 0,
            time_s: 0.0,
            focus: DVec3::ZERO,
            focus_points: Vec::new(),
            stats: WorldStats::default(),
            water_drawn: FxHashSet::default(),
            show_flow: true,
            lava_drawn: FxHashSet::default(),
            springs: Vec::new(),
            static_objects_dirty: true,
            water_feet: FxHashMap::default(),
            water_jets: Vec::new(),
            fire_removed: Vec::new(),
            support_regions: Vec::new(),
            terrain_taken: Taken::default(),
            main_matters: Default::default(),
            fractures: Default::default(),
            dents: Default::default(),
            structure_settings: StructureSettings::default(),
            scatter_of: FxHashMap::default(),
            released_scatter: FxHashSet::default(),
            gone_scatter: Vec::new(),
            struck: Default::default(),
            scatter_ids: FxHashMap::default(),
            kill_y: -500.0,
            scene_weather: tp_scene::weather::Weather::from_value(None, 0),
            sea_level: None,
            has_water: false,
            water_input: Default::default(),
            float_shapes: FxHashMap::default(),
            spawn_group_seq: 1,
            felling: Vec::new(),
            pin_tops: FxHashMap::default(),
            ground_waits: Vec::new(),
            columns_wanted: FxHashMap::default(),
            bodies_to_make: None,
            cuts_shared: Vec::new(),
            cuts_ahead: Vec::new(),
            islands_beside: Default::default(),
            next_vehicle_id: 1,
            placed_seq: 0,
            default_humanoid,
        };
        world.physics.set_frictions(&palette, false);
        // (the flow's work a pass: less than the oracle's, spread over more passes; what compares with its goldens sets `None`)
        world.granular.relaxation.budget = Some((FLOW_CHECKS, FLOW_COLLECTS));
        // (and its falls moved as cells, not flown, a pass every step: what compares with the oracle's goldens sets them off)
        world.granular.relaxation.cells_fall = true;
        world.granular.relaxation.across = true;
        world.granular.relaxation.hangs = true;
        world.granular.relaxation.every_step = true;
        world
    }

    /// The oracle's one friction (0.65) for every contact with the static matter, or each matter's own (the default): what compares
    /// bodies' motions with the oracle's goldens asks for the oracle's.
    pub fn set_oracle_friction(&mut self, oracle: bool) {
        self.oracle_friction = oracle;
        let palette = Arc::clone(&self.palette);
        self.physics.set_frictions(&palette, oracle);
    }

    /// Matter added in the terrain over `shape` (a dig's matter laid, a build) wakes the flow there: its cells beside the shape's edge (the
    /// taken ones are the islands', `terrain_islands`). Read before it is written, the cells are those of the shape: a pile laid by hand
    /// slides as a dug slope does.
    pub(crate) fn wake_flow_over(&mut self, shape: &ModifyShape) {
        if !self.granular_flow {
            return;
        }
        let (lo, hi) = crate::transactions::shape_world_aabb(shape);
        let o = self.terrain.origin;
        let cell = |p: DVec3| ((p - o) / tp_voxel::VOXEL).floor().as_ivec3();
        let (a, b) = (cell(lo), cell(hi));
        if (b - a).as_dvec3().element_product() > 8e6 {
            return;
        }
        let inside = |c: IVec3| crate::transactions::shape_contains(shape, o + (c.as_dvec3() + DVec3::splat(0.5)) * tp_voxel::VOXEL);
        let sides = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let c = IVec3::new(x, y, z);
                    if inside(c) && sides.iter().any(|d| !inside(c + *d)) {
                        self.granular.relaxation.edit(None, c);
                    }
                }
            }
        }
    }

    /// The palette's matters that flow or crumble, as the granular table has them now: the panel's rows (`ui_granular.rs`).
    pub fn granular_matters(&self) -> Vec<GranularMatter> {
        let t = &self.granular.table;
        (1..self.palette.len().min(256))
            .filter_map(|i| {
                let m = i as u8;
                let mat = self.palette.material(m)?;
                (mat.matter == m && t.slides_or_crumbles(m)).then(|| GranularMatter {
                    entry: m,
                    name: mat.name.clone(),
                    enabled: !t.off[i],
                    // (as the rule holds them: none steeper than `REPOSE_MOST`, gravel's 40° and snow's 38° rest at 36.9°)
                    repose_deg: t.repose_deg(m).map(|d| d.min(tp_physics::granular::REPOSE_MOST)),
                    base_repose_deg: (t.base_repose[i] > 0.0)
                        .then(|| f64::from(t.base_repose[i]).atan().to_degrees().min(tp_physics::granular::REPOSE_MOST)),
                    cohesive: t.overhang[i] > 0,
                })
            })
            .collect()
    }

    /// A matter (`entry`, and every entry of that matter: its paints) moved by the granular flow or not.
    pub fn set_granular_enabled(&mut self, entry: u8, on: bool) {
        for i in 0..self.palette.len().min(256) {
            if self.palette.matter_of(i as u8) == entry {
                self.granular.table.set_enabled(i as u8, on);
            }
        }
    }

    /// A matter's angle of repose (degrees; `entry` and its paints), for granular matter: its slopes settle to it.
    pub fn set_repose_deg(&mut self, entry: u8, degrees: f64) {
        for i in 0..self.palette.len().min(256) {
            if self.palette.matter_of(i as u8) == entry {
                self.granular.table.set_repose_deg(i as u8, degrees);
            }
        }
    }

    /// Construct a live simulation world from a `tp-scene::LoadedScene`.
    pub fn from_loaded_scene(loaded: &LoadedScene) -> Self {
        let palette = Arc::new(loaded.palette.clone());
        // (its objects first: the scattering keeps out of their footprints, `world.terrain.exclude(world.objects)`)
        let built_all = build_scene_objects(loaded).ok();
        let exclusions = built_all.as_deref().map(tp_scene::scatter_exclusions).unwrap_or_default();
        // (the objects placed with `replace` on the terrain: their hulls cleared in its generator, `world.terrain.carve(o, hull)`)
        let carves = built_all.as_deref().map(tp_scene::terrain_carves).unwrap_or_default();
        let gen_cfg = loaded.description.terrain.as_ref().map(|spec| TerrainGenConfig {
            spec: spec.clone(),
            seed: loaded.description.seed,
            prefabs: loaded.description.prefabs.clone(),
            exclusions,
            carves,
            volumes: loaded.volumes.clone(),
        });

        let mut world = Self::new_empty(loaded.palette.clone());
        // (the scene's `world.structure` over the oracle's settings; its objects flagged `structure: true` bear themselves)
        if let Some(st) = loaded.description.world.as_ref().and_then(|w| w.structure.as_ref()) {
            world.structure_settings = crate::fracture_world::structure_settings_of(st, world.structure_settings);
        }
        let bearing: FxHashSet<String> =
            loaded.description.objects.iter().filter(|o| o.structure == Some(true)).map(|o| o.id.clone()).collect();
        if let Some(w) = loaded.description.world.as_ref() {
            world.fractures.settings = crate::fractures::fracture_settings_of(w);
        }
        world.terrain = TerrainStream::new(gen_cfg, Arc::clone(&palette));
        // (`world.seed = d.seed`: the rules' random numbers from it)
        world.seed = loaded.description.seed;
        world.rules_state = RulesState::new(world.seed);
        if let Some(n) = loaded.description.world.as_ref().and_then(|w| w.regional_islands) {
            world.regional_islands = n as usize;
        }
        if let Some(sea) = loaded.description.water.as_ref().and_then(|w| w.sea.as_ref()) {
            world.terrain.set_snow_floor((sea.level - world.terrain.origin.y) * 100.0);
        }

        if let Some(ref cam) = loaded.description.camera {
            world.focus = DVec3::from_array(cam.target);
        } else if let Some(ref w) = loaded.description.walk {
            world.focus = DVec3::from_array(w.eye);
        }
        world.physics = PhysicsEngine::new(world.focus);
        // (no body faster than the scene's `world.speedMost` m/s nor `spinMost` rad/s: `tame`)
        if let Some(s) = loaded.description.world.as_ref() {
            world.physics.speed_most = s.speed_most.unwrap_or(world.physics.speed_most);
            world.physics.spin_most = s.spin_most.unwrap_or(world.physics.spin_most);
            world.physics.knock_spin = s.knock_spin.unwrap_or(world.physics.knock_spin);
        }

        // Materialize and insert scene objects via `tp_scene::build_scene_objects`.
        let mut ids: FxHashMap<String, ObjectId> = FxHashMap::default();
        let mut resting: Vec<(ObjectId, String)> = Vec::new();
        if let Some(mut built_list) = built_all {
            // (their volumes made on all threads, a large one in parts; a regional one's never)
            tp_scene::materialize_all(&mut built_list, Some(&loaded.volumes));
            for mut built in built_list {
                let mode = match built.mode {
                    ObjectMode::Static => Mode::Static,
                    ObjectMode::Rigid => Mode::Rigid,
                    ObjectMode::Soft => Mode::Soft,
                    ObjectMode::Kinematic => Mode::Kinematic,
                };
                let pos = DVec3::from_array(built.position);
                let rot = built.rotation.normalize();
                // (a regional object: generated where it is read, never whole, `regional.rs`)
                if built.regional {
                    let mut vol = SparseVolume::new(IVec3::from_array(built.dims));
                    let radius = loaded
                        .description
                        .terrain
                        .as_ref()
                        .and_then(|t| t.stream.as_ref())
                        .and_then(|s| s.radius)
                        .unwrap_or(crate::regional::FOCUS_RADIUS);
                    let generator: Arc<dyn tp_voxel::VoxelGenerator + Send + Sync> = built.generator.clone();
                    let part = crate::regional::RegionalPart::new(&mut vol, generator, std::mem::take(&mut built.deltas), radius);
                    let oid = world.add_object(built.id.clone(), mode, vol, pos, rot);
                    world.objects[oid].regional = Some(Box::new(part));
                    ids.insert(built.id.clone(), oid);
                    if let Some(s) = built.rests_on.take() {
                        resting.push((oid, s));
                    }
                    continue;
                }
                built.materialize();
                let vol = built.volume.take().unwrap();
                let solid_count = vol.solid_count;
                let oid = world.add_object_with_density_scale(
                    built.id.clone(),
                    mode,
                    vol,
                    pos,
                    rot,
                    built.density_scale,
                );
                ids.insert(built.id.clone(), oid);
                if let Some(s) = built.rests_on.take() {
                    resting.push((oid, s));
                }
                // (`spec.structure`: it bears itself, its lattice read; never a regional object's here)
                if mode == Mode::Static && solid_count > 0 && bearing.contains(&built.id) {
                    world.enable_structure(oid);
                }
            }
        }

        // (what each placed object rests on: the terrain or another object, `restsOn`)
        let terrain_id = loaded.description.terrain.as_ref().map(|t| t.id.clone());
        for (oid, s) in resting {
            let on = if Some(&s) == terrain_id.as_ref() {
                Some(crate::supports::RestsOn::Terrain)
            } else {
                ids.get(&s).map(|&o| crate::supports::RestsOn::Object(o))
            };
            world.objects[oid].rests_on = on;
        }

        // Stream initial terrain columns around focus so ground physics is live on tick 0.
        world.terrain.preload_around(world.focus, 0, 64);
        world.integrate_scatter();
        world.refresh_statics();
        world.setup_water(loaded);
        world.setup_particle_fluids(loaded, &ids);
        world.setup_machines(loaded, &ids);
        world.setup_vehicles(loaded, &ids);
        world.model_actors = crate::model_actors::ModelActors::of_scene(
            &loaded.description,
            &ids,
            &mut world.objects,
            &mut world.physics,
            &palette,
        );
        world
    }

    /// The scene's machines (`kinematics.ts:Machines` constructor, built after the placements): an object's own motion
    /// (KINEMATIC), the joints whose child is kinematic, moved exactly by their motors, and those whose child is a rigid
    /// body, held by Rapier's joints (`rigid_joints.rs`, built at the first step); rest poses are the objects' poses now.
    fn setup_machines(&mut self, loaded: &LoadedScene, ids: &FxHashMap<String, ObjectId>) {
        use tp_physics::{KinematicDrive, KinematicJoint, MotionSpec, RigidLink, SceneJointSpec};
        let pose_of = |w: &Self, id: Option<ObjectId>| {
            id.and_then(|o| w.objects.get(o))
                .map_or(TransformPose::IDENTITY, |o| TransformPose { p: o.position, q: o.rotation })
        };
        let drive = |w: &Self, object: ObjectId, parent: Option<ObjectId>, joint: Option<usize>, motion: Option<MotionSpec>| {
            let rest = pose_of(w, Some(object));
            let centre = w.objects.get(object).map_or(DVec3::ZERO, |o| {
                let d = o.volume.dims;
                DVec3::new(d.x as f64, d.y as f64, d.z as f64) * (VOXEL_SIZE_M * 0.5)
            });
            KinematicDrive {
                object,
                parent,
                rest_local: rest,
                parent_rest: pose_of(w, parent),
                centre,
                joint,
                motion,
                pose: rest,
                velocity: DVec3::ZERO,
                angular_velocity: DVec3::ZERO,
                moving: false,
                time: 0.0,
            }
        };
        for value in loaded.description.joints.iter().flatten() {
            let Ok(spec) = serde_json::from_value::<SceneJointSpec>(value.clone()) else {
                continue;
            };
            let Some(&b) = ids.get(&spec.b) else {
                continue;
            };
            let a = spec.a.as_ref().and_then(|a| ids.get(a).copied());
            let kinematic = self.objects.get(b).map(|o| o.mode) == Some(Mode::Kinematic);
            let index = self.machines.kinematic_joints.len();
            self.machines.kinematic_joints.push(KinematicJoint::new(spec, kinematic, pose_of(self, a), pose_of(self, Some(b))));
            if kinematic {
                let d = drive(self, b, a, Some(index), None);
                self.machines.add_drive(d);
            } else {
                self.machines.rigid.push(RigidLink { joint: index, a, b, built: None });
            }
        }
        for o in &loaded.description.objects {
            let (Some(motion), Some(&oid)) = (o.motion.as_ref(), ids.get(&o.id)) else {
                continue;
            };
            if self.machines.by_object.contains_key(&oid) {
                continue;
            }
            let Ok(m) = serde_json::from_value::<MotionSpec>(motion.clone()) else {
                continue;
            };
            let parent = m.parent.as_ref().and_then(|p| ids.get(p).copied());
            let d = drive(self, oid, parent, None, Some(m));
            self.machines.add_drive(d);
        }
        self.machines.sort_drives();
    }

    /// The scene's water (`water-thread.ts:layer`, `setup`): its layer in the terrain's frame (`water.cell` m of the scene, 8 cm by
    /// default; the bed's friction Manning 0.15; its infiltration; its pockets under the rock), then, with the scene's water, the sea
    /// (a reservoir without end at its level, its columns those its map reaches from its point), springs and drains, the lava, the
    /// rivers' beds filled, the lakes as basins.
    fn setup_water(&mut self, loaded: &LoadedScene) {
        self.scene_weather = tp_scene::weather::Weather::from_value(
            loaded.description.environment.as_ref().and_then(|e| e.weather.as_ref()),
            loaded.description.seed,
        );
        let spec = loaded.description.water.clone();
        let terrain = self.terrain.job_ro.is_some();
        self.water = ShallowWater::new(ShallowConfig {
            cell: spec.as_ref().and_then(|s| s.cell).unwrap_or(0.08),
            manning: spec.as_ref().and_then(|s| s.manning).unwrap_or(0.15),
            ..ShallowConfig::default()
        });
        self.water.origin = self.terrain.origin;
        // (infiltration: `water.infiltration` m/s, 0.3 mm/s by default, times its ground's matter; the caves it reaches under the
        // rock: pockets, from the terrain's air)
        self.water_input.soak = crate::water_world::soak_rule(&loaded.description, spec.as_ref().and_then(|s| s.infiltration).unwrap_or(0.0003));
        self.water.soaks = terrain && self.water_input.soak.is_some();
        self.water.pockets_on = terrain;
        let Some(spec) = spec else {
            return;
        };
        self.has_water = true;
        self.sea_level = spec.sea.as_ref().map(|s| s.level);
        let (cell, o) = (self.water.config.cell, self.water.origin);
        if let Some(ref sea) = spec.sea {
            self.water.sea_level_cells = Some((sea.level - o.y) / cell);
            // (`sea.ts:SeaMap`: the relief as generated under the level, reached from `sea.point`, its columns the sea's (`seaAt`);
            // without a point every column under the level is the sea's, the map (every cell under the level around the focus) only
            // turns the waves)
            if let Some(job) = self.terrain.job_ro.clone() {
                let seed = sea.point.unwrap_or([self.focus.x, self.focus.z]);
                let (cell, radius) = (2.0, 512.0);
                let s = (50.0 * cell) as i32;
                job.prepare_heights(seed.map(|v| v - radius), seed.map(|v| v + radius), s);
                let map = tp_physics::SeaMap::build(
                    |x, z| job.height_at_scale(x, z, s),
                    sea.level,
                    seed,
                    cell,
                    radius,
                    sea.point.is_some(),
                );
                self.water.sea_map = Some(std::sync::Arc::new(map));
                self.water.sea_mapped = sea.point.is_some();
            }
        }
        for s in spec.sources.iter().flatten() {
            // (a fountain's jet: drops of the page while it flows, `VoxelWorld.jets`)
            if let (Some(jet), Some(rate)) = (&s.jet, s.rate) {
                let num = |k: &str, d: f64| jet.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
                let direction = jet
                    .get("direction")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 3)
                    .map_or([0.0, 1.0, 0.0], |a| std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0)));
                self.water_jets.push(SceneJet {
                    point: s.point.clone(),
                    rate,
                    direction,
                    speed: num("speed", 4.0),
                    spread: num("spread", 6.0),
                    seconds: s.seconds,
                });
            }
        }
        // (the relief's rivers: their points in voxels from the terrain's origin, [x, z, y]; deferred with the rest of
        // `water-thread.ts:setup` until the first `step_water`)
        let rivers: Vec<tp_scene::RiverParams> = if spec.rivers.is_some() {
            loaded
                .description
                .terrain
                .as_ref()
                .and_then(|t| serde_json::to_value(&t.generator.params).ok())
                .and_then(|p| p.get("rivers").cloned())
                .and_then(|r| serde_json::from_value(r).ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        self.water_input.pending = Some(crate::water_world::PendingWaterSetup { spec, rivers });
        self.water_input.set = false;
    }

    /// The jets of water to draw (`VoxelWorld.jets`): the scene's sources with a jet while they flow (`seconds`), each from its
    /// point, or from the ground under it.
    pub fn jets(&self) -> Vec<SceneJet> {
        let t = self.tick as f64 / 60.0;
        self.water_jets
            .iter()
            .filter(|j| j.rate != 0.0 && j.seconds.is_none_or(|s| t < s))
            .map(|j| {
                let mut j = j.clone();
                if j.point.len() < 3 {
                    let (x, z) = (j.point[0], j.point[1]);
                    let y = self.terrain.ground_height_m(x, z);
                    j.point = vec![x, if y.is_finite() { y } else { 0.0 }, z];
                }
                j
            })
            .collect()
    }

    /// The instances of the water (or lava) tiles to draw again, packed for `water.wgsl` (`shallow.ts:instances`),
    /// at most `most` tiles a call (the rest at the next). Each tile is drawn again with its four neighbours.
    pub fn take_water_draws(&mut self, lava: bool, most: usize) -> Vec<((i32, i32), Box<[f32]>)> {
        let (layer, set) = if lava {
            (&self.lava, &mut self.lava_drawn)
        } else {
            (&self.water, &mut self.water_drawn)
        };
        let keys: Vec<(i32, i32)> = set.iter().copied().take(most).collect();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            set.remove(&k);
            if layer.tiles.contains_key(&k) {
                let mut feet = Vec::new();
                out.push((k, layer.build_tile_instances_with_feet(k.0, k.1, &mut feet)));
                // (the water's waterfalls' feet by tile, as its instances were made: their spray, `WaterSurface.feet`)
                if !lava {
                    if feet.is_empty() {
                        self.water_feet.remove(&k);
                    } else {
                        self.water_feet.insert(k, feet);
                    }
                }
            } else if !lava {
                self.water_feet.remove(&k);
            }
        }
        self.take_thread_draws(lava, most, &mut out);
        out
    }

    /// Add a voxel object to the world and (if dynamic/kinematic) register its Rapier body.
    pub fn add_object(
        &mut self,
        name: impl Into<String>,
        mode: Mode,
        volume: SparseVolume,
        position: DVec3,
        rotation: DQuat,
    ) -> ObjectId {
        self.add_object_with_density_scale(name, mode, volume, position, rotation, 1.0)
    }

    pub(crate) fn add_object_with_density_scale(
        &mut self,
        name: impl Into<String>,
        mode: Mode,
        volume: SparseVolume,
        position: DVec3,
        rotation: DQuat,
        density_scale: f64,
    ) -> ObjectId {
        let palette = Arc::clone(&self.palette);
        let oid = self.objects.insert_with_key(|id| {
            let mut obj = VoxelObject::new(id, name, mode, volume);
            obj.position = position;
            obj.rotation = rotation;
            obj.density_scale = density_scale;
            obj.mass = obj.estimate_mass(&palette) * density_scale;
            obj
        });

        match mode {
            Mode::Static => {
                self.static_objects_dirty = true;
            }
            Mode::Rigid => {
                self.attach_dynamic_body(oid, DVec3::ZERO, DVec3::ZERO, false);
            }
            Mode::Debris => {}
            Mode::Kinematic => {
                let handle = self.physics.insert_body(
                    BodyKind::Kinematic,
                    position,
                    rotation,
                    DVec3::ZERO,
                    DVec3::ZERO,
                    0.0,
                    0.0,
                );
                // (its boxes, `BOX_BUDGET.KINEMATIC` 8 a chunk: it pushes and carries the rigid bodies; its colliders move
                // with it at every step, 55 boxes a ring cost 26.9 ms a step in the oracle)
                if let Some(obj) = self.objects.get(oid) {
                    let vol = Arc::clone(&obj.volume);
                    let mass_fn = |m: u8| palette.material(palette.matter_of(m)).map_or(0.0, |mat| mat.density) * 1e-6;
                    let shapes = chunk_shapes(vol.as_ref(), IVec3::ZERO, vol.dims, 8, &mass_fn, 1).shapes;
                    if !shapes.is_empty() {
                        self.physics.attach_voxel_shapes(handle, oid, &shapes, DVec3::ZERO, DQuat::IDENTITY, false, true);
                    }
                }
                if let Some(obj) = self.objects.get_mut(oid) {
                    obj.body = Some(handle);
                }
            }
            Mode::Soft => {
                let density = self.density_lut;
                if let Some(obj) = self.objects.get_mut(oid) {
                    // (its matter: the volume's most common, the scene's `material` of a soft object)
                    let h = obj.volume.known_histogram().copied().unwrap_or_else(|| {
                        let mut h = [0u64; 256];
                        obj.volume.each(|_, _, _, m| h[m as usize] += 1);
                        h
                    });
                    let matter = (1..256).max_by_key(|&m| (h[m], std::cmp::Reverse(m))).unwrap_or(0) as u8;
                    obj.soft = Some(SoftBody::new(obj.volume.as_ref(), matter, obj.density_scale, &density));
                }
                // (its carrier body, its colliders the lattice's nodes: `soft_world.rs`)
                self.attach_soft_carrier(oid);
            }
            Mode::Fluid => {}
        }
        oid
    }

    /// Attach or rebuild a dynamic Rapier rigid body + voxel shapes + `VoxelContacts` points.
    pub fn attach_dynamic_body(
        &mut self,
        oid: ObjectId,
        linvel: DVec3,
        angvel: DVec3,
        is_piece: bool,
    ) -> Option<RigidBodyHandle> {
        // Fit Voronoi/blast pieces with tighter compound boxes (24 vs 12) so curved rock/wall chunks
        // do not overhang into siblings or ground and snap on contact.
        self.attach_body_of(oid, linvel, angvel, is_piece, if is_piece { 24 } else { 12 })
    }

    /// A body's boxes given the friction of its object's main matter (none with the oracle's friction).
    pub(crate) fn set_matter_friction(&mut self, oid: ObjectId, body: RigidBodyHandle) {
        if !self.oracle_friction {
            let m = self.main_matter_of(oid);
            self.physics.set_body_friction(body, tp_physics::friction_of(&self.palette, m) as f32);
        }
    }

    /// The boxes of an object's body, `boxes` at most (a felled one's: `cut_resting::felled_shapes`), with the mass of its matter. `hint`: the
    /// first size tried (`chunk_shapes`; 0: by halves, fewer tries for a large object).
    pub(crate) fn body_shapes(&self, oid: ObjectId, boxes: usize, hint: i32) -> Vec<tp_voxel::Shape> {
        self.objects.get(oid).map_or_else(Vec::new, |o| BoxesOf::new(o).read(&self.palette, boxes, hint))
    }

    /// [`Self::attach_dynamic_body`], the body made of `boxes` boxes at most.
    pub(crate) fn attach_body_of(
        &mut self,
        oid: ObjectId,
        linvel: DVec3,
        angvel: DVec3,
        is_piece: bool,
        boxes: usize,
    ) -> Option<RigidBodyHandle> {
        let shapes = self.body_shapes(oid, boxes, 1);
        self.attach_body_with(oid, linvel, angvel, is_piece, shapes)
    }

    /// [`Self::attach_dynamic_body`], the body's boxes already read.
    pub(crate) fn attach_body_with(
        &mut self,
        oid: ObjectId,
        linvel: DVec3,
        angvel: DVec3,
        is_piece: bool,
        shapes: Vec<tp_voxel::Shape>,
    ) -> Option<RigidBodyHandle> {
        let (pos, rot, ld, ad, dims, rev, cut_planes_m) = {
            let obj = self.objects.get(oid)?;
            let planes: Vec<(DVec3, DVec3)> = obj.cut_planes.iter().map(|&(p, n)| (p * VOXEL_SIZE_M, n)).collect();
            (obj.position, obj.rotation, obj.linear_damping, obj.angular_damping, obj.volume.dims, obj.revision, planes)
        };
        if let Some(old) = self.objects.get_mut(oid).and_then(|o| o.body.take()) {
            self.physics.remove_body(old);
        }
        if shapes.is_empty() {
            return None;
        }
        let handle = self
            .physics
            .insert_body(BodyKind::Dynamic, pos, rot, linvel, angvel, ld, ad);
        self.physics.attach_voxel_shapes_clipped(
            handle,
            oid,
            &shapes,
            DVec3::ZERO,
            DQuat::IDENTITY,
            // (a felled one's airy boxes are none of these already: `few_boxes`)
            false,
            true,
            &cut_planes_m,
        );
        self.physics.contacts.ensure_points(
            handle,
            rev,
            &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [dims.x, dims.y, dims.z], false)],
            false,
            is_piece,
            true,
        );
        self.touch_by_matter(oid, handle, &shapes);
        self.set_matter_friction(oid, handle);
        if let Some(obj) = self.objects.get_mut(oid) {
            obj.body = Some(handle);
            obj.mode = Mode::Rigid;
        }
        Some(handle)
    }

    /// The body of a piece told by many boxes (`many_boxes`) touches what stands by its matter, not by them.
    pub(crate) fn touch_by_matter(&mut self, oid: ObjectId, body: RigidBodyHandle, shapes: &[tp_voxel::Shape]) {
        let Some(o) = self.objects.get(oid).filter(|o| o.many_boxes) else { return };
        let points = crate::piece_boxes::matter_points(&o.volume, shapes);
        if !points.is_empty() {
            let extent = f64::from(o.volume.dims.max_element()) * 0.01;
            self.physics.contacts.set_points(body, tp_physics::BodyPoints::of_matter(o.revision, &points, extent));
        }
    }

    /// A static object made to bear itself (`bearing`, the scene's `structure: true`): its [`StructureNet`] read, never calibrated
    /// (the oracle calibrates a regional object's lattice only, on its design).
    pub fn enable_structure(&mut self, oid: ObjectId) -> bool {
        let Some(obj) = self.objects.get_mut(oid) else {
            return false;
        };
        let dims = obj.volume.dims;
        let mut net = StructureNet::new([dims.x, dims.y, dims.z]);
        net.read_volume(obj.volume.as_ref(), &self.density_lut, obj.density_scale);
        obj.structure = Some(net);
        true
    }

    /// Spawn a playable/AI humanoid actor using the built-in 11-part articulated model.
    pub fn spawn_humanoid(&mut self, feet_pos: DVec3, yaw: f64) -> u32 {
        self.actors.spawn(
            Arc::clone(&self.default_humanoid),
            feet_pos,
            yaw,
            &mut self.objects,
            &mut self.physics,
            &self.palette,
        )
    }

    /// Spawn a drivable voxel vehicle (on wheels, on tracks or on wings) on a new rigid object.
    pub fn spawn_vehicle(
        &mut self,
        name: impl Into<String>,
        spec: VehicleSpec,
        volume: SparseVolume,
        position: DVec3,
        rotation: DQuat,
    ) -> Option<(u32, ObjectId)> {
        let oid = self.add_object(name, Mode::Rigid, volume, position, rotation);
        let body = self.objects.get(oid)?.body?;
        let vid = self.make_vehicle(oid, body, spec, &FxHashMap::default());
        Some((vid, oid))
    }

    /// A vehicle registered on object `oid`'s body: its number, its chassis marked for the voxel contacts.
    pub(crate) fn register_vehicle(&mut self, oid: ObjectId, body: RigidBodyHandle, spec: VehicleSpec) -> u32 {
        let vid = self.next_vehicle_id;
        self.next_vehicle_id += 1;
        if let Some(obj) = self.objects.get_mut(oid) {
            obj.vehicle_id = Some(vid);
        }
        self.physics.filter_meta.insert(
            oid,
            CollisionFilterMeta {
                object: Some(oid),
                is_vehicle_chassis: true,
                ..Default::default()
            },
        );
        self.vehicles.push(Vehicle::new(oid, body, spec));
        self.vehicle_ids.push(vid);
        vid
    }

    /// The vehicle `i` of the list given number `id` (a saved one's: its drivers', its clients').
    pub(crate) fn renumber_vehicle(&mut self, i: usize, id: u32) {
        if self.vehicle_ids[i] == id || self.vehicle_ids.contains(&id) {
            return;
        }
        self.vehicle_ids[i] = id;
        self.next_vehicle_id = self.next_vehicle_id.max(id + 1);
        if let Some(o) = self.objects.get_mut(self.vehicles[i].id) {
            o.vehicle_id = Some(id);
        }
    }

    /// Spawn a lightweight ballistic flying chunk (no Rapier body; settles as static rubble).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_flying_chunk(
        &mut self,
        of: &str,
        volume: SparseVolume,
        position: DVec3,
        rotation: DQuat,
        velocity: DVec3,
        angular_velocity: DVec3,
        parent: Option<ObjectId>,
        through: bool,
    ) -> ObjectId {
        let (center_local, feet_local) = FlyingChunk::compute_feet(&volume);
        let cells = volume.solid_count as usize;
        let oid = self.add_object("", Mode::Debris, volume, position, rotation);
        self.objects[oid].name = crate::object::piece_name(of, oid);
        self.objects[oid].chunk = true;
        self.flying_chunks.push(FlyingChunk {
            object: oid,
            parent,
            born_tick: self.tick,
            position,
            rotation,
            velocity,
            angular_velocity,
            center_local,
            feet_local,
            cells,
            slides: 0,
            through,
            bounced: false,
            settled: false,
        });
        oid
    }

    /// Mark a moving object's pose as already evaluated for display time.
    /// Call once after creation when updating it in the frame callback.
    /// The mark is local to this view and lasts until removal. It changes
    /// neither simulation nor replication. Missing and static IDs return false.
    pub fn mark_at_frame(&mut self, oid: ObjectId) -> bool {
        if self.objects.get(oid).is_none_or(|o| o.mode == Mode::Static) {
            return false;
        }
        self.frame_poses.insert(oid);
        true
    }

    /// The local frame callback or a remote pose sampler has already
    /// advanced this object to the time of the displayed image.
    pub fn pose_at_frame(&self, oid: ObjectId) -> bool {
        self.frame_poses.contains(&oid) || self.mirror.as_ref().is_some_and(|m| m.at_frame.contains(&oid))
    }

    /// Remove an object and its physics/static registrations cleanly. What stood or lay on it falls at the next step (`check_supports`).
    pub fn remove_object(&mut self, oid: ObjectId) {
        let shown = self.visual_objects.remove(&oid);
        self.frame_poses.remove(&oid);
        if let Some(m) = self.mirror.as_mut() {
            m.at_frame.remove(&oid);
        }
        if let Some(obj) = self.objects.remove(oid) {
            if let Some(h) = obj.body {
                self.physics.remove_body(h);
            }
            self.physics.filter_meta.remove(&oid);
            if obj.mode == Mode::Static {
                self.static_objects_dirty = true;
                // (one only shown, a tool in hand, bears nothing; what a mirror's bore falls at its server's)
                if !shown && self.mirror.is_none() {
                    let (lo, hi) = obj.world_aabb();
                    self.support_regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
                }
            }
            // (a scattered one: never made again when its column comes back; one drawn with the terrain still: out of its tree)
            if let Some(mark) = obj.scatter.filter(|_| self.mirror.is_none()) {
                if self.released_scatter.insert(obj.name.clone()) {
                    self.gone_scatter.push((obj.name.clone(), mark, obj.volume.dims.to_array()));
                }
            }
        }
    }

    /// The height under which a body has fallen out of the world (`physics.killY`): 2 m under the lowest static matter, the
    /// terrain's floor (its origin less its blocks below) or the lowest static object.
    fn compute_kill_y(&self) -> f64 {
        let mut low = f64::INFINITY;
        if let Some(floor) = self.terrain.floor_y() {
            low = floor;
        }
        for o in self.objects.values() {
            if o.mode == Mode::Static && !o.fragment && o.volume.solid_count > 0 {
                low = low.min(o.world_aabb().0.y);
            }
        }
        if low.is_finite() { low - 2.0 } else { -500.0 }
    }

    /// The sea's waves at (x, z) (m over its level) at time `t` (s), turned by its shore and by the weather's swell there
    /// (`VoxelWorld.seaWaveAt`).
    pub fn sea_wave_at(&self, x: f64, z: f64, t: f64) -> f64 {
        let shore = self.water.sea_map.as_ref().map_or(f64::INFINITY, |m| m.distance(x, z));
        let w = self.scene_weather.sea_at_point(x, z, t);
        tp_physics::sea_wave_varied(x, z, t, shore, Some([w.c, w.s, w.gain]), self.water.varied_swell)
    }

    /// A body's buoyancy (`VoxelWorld.floatPoints`, phase 18): its columns of matter, sampled (256 at most), each closed from its
    /// bottom to the body's top (a hull's air counts: a boat floats), the part of each under the water at its place (waves
    /// included). The points (world) and the volumes (m³) under water there; `None` out of the water.
    pub fn float_points(&mut self, oid: ObjectId) -> Option<Vec<(DVec3, f64)>> {
        let o = self.objects.get(oid)?;
        let v = &o.volume;
        if v.solid_count == 0 || !self.has_water {
            return None;
        }
        let (lo, hi) = o.world_aabb();
        let level = self.water_level_at((lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0, None)?;
        if level + 0.3 < lo.y {
            return None;
        }
        if self.float_shapes.get(&oid).is_none_or(|f| f.revision != v.revision) {
            let shape = float_shape(v);
            self.float_shapes.insert(oid, shape);
        }
        let o = &self.objects[oid];
        let f = &self.float_shapes[&oid];
        let time = self.tick as f64 / 60.0;
        let (cx, cz) = ((lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0);
        // (on the open sea at its centre: the sea's waves at each column, the sea not asked again per column)
        let open = match (self.sea_level, self.water.sea_map.as_ref()) {
            (Some(level), Some(_)) => self.terrain.job_ro.is_some() && self.water.sea_near(cx, cz) && self.terrain.ground_height_m(cx, cz) < level - 0.5,
            _ => false,
        };
        // (the body's frame once: a sample's two ends are its origin plus the rotated local points)
        let origin = o.position;
        let ax_x = o.rotation * DVec3::new(0.01, 0.0, 0.0);
        let ax_y = o.rotation * DVec3::new(0.0, 0.01, 0.0);
        let ax_z = o.rotation * DVec3::new(0.0, 0.0, 0.01);
        let mut out = Vec::new();
        for q in f.samples.chunks_exact(4) {
            let (x, y0, z, y1) = (q[0], q[1], q[2], q[3]);
            let a = origin + ax_x * x + ax_y * y0 + ax_z * z;
            let b = a + ax_y * (y1 - y0);
            let (p, r) = if a.y <= b.y { (a, b) } else { (b, a) };
            let wl = if open { self.sea_level.map(|l| l + self.sea_wave_at(p.x, p.z, time)) } else { self.water_level_at(p.x, p.z, Some(p.y)) };
            let Some(wl) = wl else { continue };
            if wl <= p.y {
                continue;
            }
            let frac = ((wl - p.y) / (r.y - p.y).max(1e-6)).min(1.0);
            out.push((p + (r - p) * (frac / 2.0), frac * f.area * (y1 - y0) * 0.01));
        }
        (!out.is_empty()).then_some(out)
    }

    /// Highest pristine terrain height (m; where the relief is displaced, a bound of it) at the corners and centre of `[lo, hi]` swept 1 s along `ahead`
    /// (`voxel-world.ts:reliefTop`). Used by [`Self::stream_pins`] so flying vehicles high over terrain pin nothing.
    pub fn relief_top(&self, lo: DVec3, hi: DVec3, ahead: DVec3) -> f64 {
        let x0 = lo.x.min(lo.x + ahead.x);
        let x1 = hi.x.max(hi.x + ahead.x);
        let z0 = lo.z.min(lo.z + ahead.z);
        let z1 = hi.z.max(hi.z + ahead.z);
        let mut top = f64::NEG_INFINITY;
        for (x, z) in [
            (x0, z0),
            (x1, z0),
            (x0, z1),
            (x1, z1),
            ((x0 + x1) * 0.5, (z0 + z1) * 0.5),
        ] {
            let h = self.terrain.pristine_top_most(x, z).unwrap_or(f64::INFINITY);
            top = top.max(h);
        }
        top
    }

    /// Columns pinned by moving bodies (`pins`), vehicles & animated walkers (`rides`), and currently
    /// beneath a body (`under`, prioritized ahead of look-ahead columns) (`voxel-world.ts:streamPins`).
    /// Animated walkers are counted by their root (not their parts), with 0.35 m margin and 0.5 s look-ahead.
    pub fn stream_pins(
        &mut self,
    ) -> (FxHashSet<(i32, i32)>, FxHashSet<(i32, i32)>, FxHashSet<(i32, i32)>) {
        let mut tops = std::mem::take(&mut self.pin_tops);
        if self.tick % 600 == 0 || tops.len() > 4096 {
            tops.clear();
        }
        let out = self.pins_of(&mut tops);
        self.pin_tops = tops;
        out
    }

    /// The terrain's columns under a box made by its threads, before those that are only seen, and kept `seconds`: where a game is about to act beyond what is loaded about its players
    /// (a blow that reaches far, a shell in flight). Several boxes add up. No step waits for them: [`Self::column_ready`] tells when one is there. One that is not yet when a command
    /// reaches it is made by that command, in its step, as ever (100 to 200 ms where trees grow; `TerrainStream::made_at_once` counts them), and what the threads bring later is left.
    pub fn want_columns(&mut self, lo: DVec3, hi: DVec3, seconds: f64) {
        let until = self.tick + (seconds.clamp(0.0, 60.0) * 60.0).ceil() as u64;
        for k in self.terrain.columns_under(lo.min(hi), hi.max(lo), 0.0) {
            let t = self.columns_wanted.entry(k).or_insert(until);
            *t = until.max(*t);
        }
    }

    /// The undo log follows the columns the steps grew, as it does those a command grows.
    pub(crate) fn follow_growth(&mut self) {
        for g in self.terrain.take_grown_columns() {
            self.transactions.shift_column(g.key.0, g.key.1, g.layers_below, g.revision_before, g.revision_after);
        }
    }

    /// Whether a column is loaded and its plants and trees are in the world.
    pub fn column_ready(&self, key: (i32, i32)) -> bool {
        self.terrain.columns.contains_key(&key) && self.scatter_of.contains_key(&key)
    }

    fn pins_of(
        &self,
        tops: &mut FxHashMap<(i32, i32), crate::ground_wait::ColumnTop>,
    ) -> (FxHashSet<(i32, i32)>, FxHashSet<(i32, i32)>, FxHashSet<(i32, i32)>) {
        let mut pins = FxHashSet::default();
        let mut rides = FxHashSet::default();
        let mut under = FxHashSet::default();
        let t = &self.terrain;
        if t.job_ro.is_none() && !t.flat_ground {
            return (pins, rides, under);
        }

        // 1. Animated walkers counted by root (not parts!): 0.35 m margin + 0.5 s ahead (`voxel-world.ts:2417-2430`).
        let mut animated_parts = FxHashSet::default();
        for actor in &self.model_actors.list {
            if actor.ragdoll {
                continue;
            }
            for &pid in &actor.parts {
                animated_parts.insert(pid);
            }
            let p = DVec3::from_array(actor.p);
            let lo = DVec3::new(p.x - 0.3, p.y, p.z - 0.3);
            let hi = DVec3::new(p.x + 0.3, p.y + 1.8, p.z + 0.3);
            for k in t.columns_under(lo, hi, 0.35) {
                rides.insert(k);
                under.insert(k);
            }
            if let Some(ref ch) = actor.body {
                let v = (ch.state.position - ch.before) / FIXED_DT;
                if v.x * v.x + v.z * v.z > 0.09 {
                    let shift = DVec3::new(v.x * 0.5, 0.0, v.z * 0.5);
                    for k in t.columns_under(lo + shift, hi + shift, 0.35) {
                        rides.insert(k);
                    }
                }
            }
        }
        for actor in &self.actors.list {
            if matches!(
                actor.mode,
                crate::actors::ActorMode::LimpRagdoll | crate::actors::ActorMode::ActiveRagdoll
            ) {
                continue;
            }
            for pb in &actor.parts {
                animated_parts.insert(pb.object_id);
            }
            let p = actor.character.state.position;
            let lo = DVec3::new(p.x - 0.3, p.y, p.z - 0.3);
            let hi = DVec3::new(p.x + 0.3, p.y + 1.8, p.z + 0.3);
            for k in t.columns_under(lo, hi, 0.35) {
                rides.insert(k);
                under.insert(k);
            }
            let v = (actor.character.state.position - actor.character.before) / FIXED_DT;
            if v.x * v.x + v.z * v.z > 0.09 {
                let shift = DVec3::new(v.x * 0.5, 0.0, v.z * 0.5);
                for k in t.columns_under(lo + shift, hi + shift, 0.35) {
                    rides.insert(k);
                }
            }
        }

        // 2. Vehicles: oriented footprint along longest horizontal axis + look-ahead (`voxel-world.ts:2440-2462`).
        //    When terrain scatters forest trees, keep columns pinned up to canopy height (26 m) so low-flying
        //    planes collide solidly with tree trunks, while capping look-ahead length at high flight speeds.
        let has_scatter = t.gen_cfg.as_ref().is_some_and(|c| c.spec.scatter.as_ref().is_some_and(|s| !s.is_empty()));
        let fly_clearance = if has_scatter { 26.0 } else { 6.0 };
        let mut vehicle_ids = FxHashSet::default();
        for v in &self.vehicles {
            vehicle_ids.insert(v.id);
            for m in &v.parts {
                vehicle_ids.insert(m.object);
            }
            let Some(o) = self.objects.get(v.id) else { continue };
            let sleeping = self.physics.bodies.get(v.body).is_some_and(|rb| rb.is_sleeping());
            let mut ahead = if sleeping { DVec3::ZERO } else { o.velocity };
            let (lo, hi) = o.world_aabb();
            let top = self.relief_top(lo, hi, ahead);
            if lo.y - ahead.y.min(0.0) > top + fly_clearance {
                continue;
            }
            // Cap look-ahead distance when flying fast (especially in canopy band) to keep streaming fast
            // while ensuring obstacles directly ahead of the aircraft are loaded before impact.
            let is_plane = v.spec.kind == tp_physics::VehicleKind::Plane;
            let max_ahead = if lo.y > top + 6.0 { 12.0 } else if is_plane { 16.0 } else { 30.0 };
            let way0 = tp_math::hypot2(ahead.x, ahead.z);
            if way0 > max_ahead {
                let s = max_ahead / way0;
                ahead.x *= s;
                ahead.z *= s;
            }
            let h = DVec3::new(
                o.volume.dims.x as f64 * 0.005,
                o.volume.dims.y as f64 * 0.005,
                o.volume.dims.z as f64 * 0.005,
            );
            let c = o.position + o.rotation * h;
            let axes = [
                o.rotation * DVec3::new(h.x, 0.0, 0.0),
                o.rotation * DVec3::new(0.0, h.y, 0.0),
                o.rotation * DVec3::new(0.0, 0.0, h.z),
            ];
            let long = axes
                .into_iter()
                .max_by(|a, b| tp_math::hypot2(a.x, a.z).total_cmp(&tp_math::hypot2(b.x, b.z)))
                .unwrap_or(DVec3::X);
            let ul = tp_math::hypot2(long.x, long.z);
            let ul = if ul > 0.0 { ul } else { 1.0 };
            let ux = long.x / ul;
            let uz = long.z / ul;
            let hl: f64 = axes.iter().map(|a| (a.x * ux + a.z * uz).abs()).sum();
            let hw: f64 = axes.iter().map(|a| (a.z * ux - a.x * uz).abs()).sum::<f64>() + 0.1;
            let way = tp_math::hypot2(ahead.x, ahead.z);
            let n = if way > 1.0 { (way / hw.max(0.5)).ceil() as usize } else { 0 };
            t.columns_along(c.x - ux * hl, c.z - uz * hl, c.x + ux * hl, c.z + uz * hl, hw, &mut under);
            t.columns_along(c.x - ux * hl, c.z - uz * hl, c.x + ux * hl, c.z + uz * hl, hw, &mut rides);
            for k in 1..=n {
                let f = k as f64 / n as f64;
                let x = c.x + ahead.x * f;
                let z = c.z + ahead.z * f;
                t.columns_along(x - ux * hl, z - uz * hl, x + ux * hl, z + uz * hl, hw, &mut rides);
            }
        }

        // 3. Other moving bodies (excluding animated walker parts, vehicle chassis/mounted parts, sleeping fragments, static objects).
        for (oid, o) in &self.objects {
            if o.mode == Mode::Static || vehicle_ids.contains(&oid) || animated_parts.contains(&oid) {
                continue;
            }
            if let Some(&(actor_idx, _)) = self.model_actors.part_of.get(&oid) {
                if self.model_actors.list.get(actor_idx).is_some_and(|a| !a.ragdoll) {
                    continue;
                }
            }
            if o.fragment {
                let sleeping = o
                    .body
                    .and_then(|h| self.physics.bodies.get(h))
                    .is_some_and(|rb| rb.is_sleeping());
                if sleeping {
                    continue;
                }
            }
            let (lo, hi) = o.world_aabb();
            // (the relief's top read once a column: at each step under each body, 122 pieces of a tree cost 3 to 4 ms)
            let ((ax, az), (bx, bz)) = (t.col_coords(lo.x, lo.z), t.col_coords(hi.x, hi.z));
            let mut top = f64::NEG_INFINITY;
            for k in (az..=bz).flat_map(|cz| (ax..=bx).map(move |cx| (cx, cz))) {
                let (most, whole) = *tops.entry(k).or_insert_with(|| self.column_top(k));
                top = top.max(if whole { most } else { f64::INFINITY });
            }
            if lo.y > top + crate::ground_wait::OVER_TOP {
                continue;
            }
            for k in t.columns_under(lo, hi, 0.1) {
                pins.insert(k);
                under.insert(k);
            }
        }

        // (those held until their ground is there, asleep or not)
        for k in self.ground_waits.iter().flat_map(|w| &w.columns) {
            pins.insert(*k);
            under.insert(*k);
        }

        (pins, rides, under)
    }

    /// Refresh [`StaticMatter`] whenever static objects or terrain columns changed.
    pub fn refresh_statics(&mut self) {
        if self.static_objects_dirty {
            self.kill_y = self.compute_kill_y();
            let (entries, whole) = self.static_entries();
            self.static_matter.set_objects_and_whole(entries, whole);
            self.static_objects_dirty = false;
        }
        if self.terrain.static_dirty || !self.static_matter.has_terrain() {
            let tv = self.terrain.build_static_view();
            self.static_matter.set_terrain(Some(tv));
            self.terrain.static_dirty = false;
        } else if let Some((changed, gone)) = self.terrain.take_static_changes() {
            self.static_matter.update_terrain(changed, &gone);
        }
    }

    /// What differs between the static matter's view of the columns and the stream's columns, after [`Self::refresh_statics`]
    /// (`None`: nothing): the same columns, each the volume it holds now or one of the same revision and cells. The view is kept by
    /// changes ([`TerrainStream::take_static_changes`]): a column write that skipped `mark_written` would stay out of it for good.
    pub fn static_view_problem(&self) -> Option<String> {
        let Some(tv) = self.static_matter.terrain.as_ref() else {
            return (!self.terrain.columns.is_empty()).then(|| "no view of the terrain".to_string());
        };
        if tv.columns.len() != self.terrain.columns.len() {
            return Some(format!("{} columns in the view, {} loaded", tv.columns.len(), self.terrain.columns.len()));
        }
        for (k, col) in &self.terrain.columns {
            let Some(v) = tv.columns.get(k) else { return Some(format!("column {k:?} not in the view")) };
            let same = Arc::ptr_eq(&v.volume, &col.volume)
                || (v.volume.revision == col.volume.revision && v.volume.solid_count == col.volume.solid_count);
            // (not the column's own revision: `volume_mut` moves it for a command that then writes nothing, the cells the same)
            if !same || v.dims[1] != col.volume.dims.y || v.position != col.world_origin() {
                return Some(format!(
                    "column {k:?}: the view holds revision {}/{} ({} cells, {} tall, at {:?}), the stream {}/{} ({} cells, {} tall,                      at {:?})",
                    v.revision, v.volume.revision, v.volume.solid_count, v.dims[1], v.position, col.revision,
                    col.volume.revision, col.volume.solid_count, col.volume.dims.y, col.world_origin()
                ));
            }
        }
        None
    }

    /// Unified raycast picking against static terrain, static objects, dynamic bodies, and the actors' parts (`pick` through their
    /// voxels: an animated part has no body). What a walker goes through (a bush its scatter rule says is not `solid`) does not stop it:
    /// [`Self::raycast_whole`] meets that too.
    pub fn raycast(&self, origin: DVec3, dir: DVec3, max_dist_m: f64) -> Option<WorldRayHit> {
        self.raycast_past(origin, dir, max_dist_m, &[])
    }

    /// [`Self::raycast`] past the objects of these names (a tool in hand, what is being put down) and past the actors of these ids, their
    /// parts and bodies with them.
    pub fn raycast_past(&self, origin: DVec3, dir: DVec3, max_dist_m: f64, ignore: &[&str]) -> Option<WorldRayHit> {
        self.cast(origin, dir, max_dist_m, ignore, false)
    }

    /// [`Self::raycast_past`] that the plants one goes through stop too: what a tool takes, what a game asks to name.
    pub fn raycast_whole(&self, origin: DVec3, dir: DVec3, max_dist_m: f64, ignore: &[&str]) -> Option<WorldRayHit> {
        self.cast(origin, dir, max_dist_m, ignore, true)
    }

    pub(crate) fn cast(&self, origin: DVec3, dir: DVec3, max_dist_m: f64, ignore: &[&str], whole: bool) -> Option<WorldRayHit> {
        let skip = |id: ObjectId| {
            !ignore.is_empty()
                && self.objects.get(id).is_some_and(|o| ignore.iter().any(|n| o.name == *n || o.name.strip_prefix(n).is_some_and(|rest| rest.starts_with('/'))))
        };
        let hit = raycast_world(
            origin,
            dir,
            max_dist_m,
            false,
            &self.static_matter,
            &self.physics,
            &self.objects,
            self.terrain.origin,
            &skip,
            whole,
        );
        let d = dir.normalize_or_zero();
        // (a regional object read through its design where its bricks are not generated, `regional.rs`)
        let limit = hit.as_ref().map_or(max_dist_m, |h| h.distance_m);
        let hit = self.regional_ray(origin, d, limit, &skip).or(hit);
        // (a mirror's moving objects: no bodies to cast against, their cells walked instead)
        let hit = if self.mirror.is_some() && d != DVec3::ZERO {
            let limit = hit.as_ref().map_or(max_dist_m, |h| h.distance_m);
            self.mirror_object_ray(origin, d, limit, &skip).or(hit)
        } else {
            hit
        };
        let reach = hit.as_ref().map_or(max_dist_m, |h| h.distance_m);
        if self.model_actors.list.is_empty() || d == DVec3::ZERO {
            return hit;
        }
        match self.model_actors.pick_past(&self.objects, origin.to_array(), d.to_array(), reach, ignore) {
            Some(p) if p.t < reach => {
                // (the face of the cell it entered by, in the world: the last of the planes it crossed to get in, `castSolid`)
                let o = &self.objects[p.object];
                let ld = o.rotation.conjugate() * d;
                let (mut axis, mut last) = (1usize, f64::NEG_INFINITY);
                for a in 0..3 {
                    if ld[a].abs() < 1e-12 {
                        continue;
                    }
                    let s = ((if ld[a] > 0.0 { p.voxel[a] as f64 } else { p.voxel[a] as f64 + 1.0 }) - p.local[a] * 100.0) / ld[a];
                    if s > last {
                        last = s;
                        axis = a;
                    }
                }
                let mut n = DVec3::ZERO;
                n[axis] = if ld[axis] > 0.0 { -1.0 } else { 1.0 };
                Some(WorldRayHit {
                    distance_m: p.t,
                    point: DVec3::from_array(p.point),
                    normal: o.rotation * n,
                    material: p.material,
                    target: crate::queries::WorldHitTarget::ActorPart(p.object),
                })
            }
            _ => hit,
        }
    }

    /// Find a safe standing spawn coordinate above terrain/structures.
    pub fn find_spawn(&self, wx: f64, wz: f64, clearance_m: f64) -> DVec3 {
        find_spawn(wx, wz, clearance_m, &self.terrain, &self.static_matter)
    }

    /// A clear place for a character to stand near `near` (its feet): on the ground as it is now, dry, `apart` m at least from the
    /// other actors, the nearest on rings 1.5 m apart up to `reach` m; its columns made if they are not there. At the height of `near` first: one left in a room comes back
    /// in it, not on its roof.
    pub fn spawn_place(&mut self, near: DVec3, apart: f64, reach: f64) -> Option<DVec3> {
        use crate::world_queries::{SPAWN_DEFAULTS, SpawnOptions, WorldQueries};
        if !near.is_finite() {
            return None;
        }
        let terrain = self.terrain.gen_cfg.is_some() || self.terrain.flat_ground;
        let options = SpawnOptions { reach: 0.5, above: 4.0, below: 40.0, ..SPAWN_DEFAULTS };
        // (looked for from 4 m above alone, it was on the roof of a low room, and nowhere under a thick one)
        let level = SpawnOptions { above: 0.6, below: 1.0, ..options };
        let others: Vec<DVec3> = self.model_actors.list.iter().map(|a| DVec3::from_array(a.p)).collect();
        let mut r = 0.0;
        while r <= reach {
            let n = if r == 0.0 { 1 } else { (std::f64::consts::TAU * r / 1.5).ceil() as usize };
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                let at = near + DVec3::new(r * a.sin(), 0.0, r * a.cos());
                if terrain {
                    let (lo, hi) = (self.terrain.col_coords(at.x - 1.0, at.z - 1.0), self.terrain.col_coords(at.x + 1.0, at.z + 1.0));
                    for cz in lo.1..=hi.1 {
                        for cx in lo.0..=hi.0 {
                            self.terrain.ensure_column(cx, cz, self.tick);
                        }
                    }
                    self.refresh_statics();
                }
                for o in [&level, &options] {
                    let Ok(Some(feet)) = WorldQueries::new(self).find_spawn(at, o) else { continue };
                    if others.iter().any(|o| (o.x - feet.x).hypot(o.z - feet.z) < apart && (o.y - feet.y).abs() < 2.0) {
                        continue;
                    }
                    if self.water_level_at(feet.x, feet.z, Some(feet.y)).is_some_and(|l| l > feet.y + 0.9) {
                        continue;
                    }
                    return Some(feet);
                }
            }
            r += 1.5;
        }
        None
    }

    /// Execute a single typed [`Command`] immediately.
    pub fn apply_command(&mut self, mut cmd: Command) -> CommandOutcome {
        // (a mirror's game commands go to its server: the actors' commands are applied here too, the game reads its character at once)
        if let Some(m) = self.mirror.as_mut() {
            // (a construction made here at once too, by an id of its own: the server's is the same, the player's)
            if let Command::CreateStructure { id: id @ None, .. } = &mut cmd {
                m.made += 1;
                *id = Some(format!("structure-{}-{}", self.tick, m.made));
            }
            // (a command on an object of its own alone: applied here only)
            if let Command::SetPose { object, .. } | Command::SetVelocity { object, .. } = &cmd {
                if self.visual_objects.contains(object) {
                    return self.apply_command_here(cmd);
                }
            }
            // (the actors its game spawns are its own: stepped here, foreseen)
            if let Command::ModelActor(v) = &cmd {
                let id = v.get("id").and_then(|i| i.as_str()).unwrap_or_default().to_string();
                match v.get("type").and_then(|t| t.as_str()) {
                    Some("actor-spawn/v1") => {
                        m.own_actors.insert(id);
                    }
                    Some("actor-remove/v1") => {
                        // (another's: its server says whether it goes)
                        if !m.own_actors.remove(&id) {
                            m.outbox.push((self.tick, cmd));
                            return CommandOutcome::Sent;
                        }
                        m.foresight.remove(&id);
                    }
                    _ => {}
                }
            }
            // (a seat taken or left here at once too: the game reads whether its character rides; the server's word on it counts from the
            // step it applied this command on)
            if let Command::VehicleSeat(_) = &cmd {
                m.seated_at = Some(self.tick);
            }
            // (an actor's commands here too only for this game's own walking; gone limp, up again or hurt, whoever's it is: its server's
            // word, its bodies are there)
            let local = match &cmd {
                Command::ModelActor(v) => {
                    let whole = matches!(v.get("type").and_then(|t| t.as_str()), Some("actor-spawn/v1" | "actor-remove/v1"));
                    let id = v.get("id").and_then(|i| i.as_str()).unwrap_or_default();
                    let hurt = ["ragdoll", "stand", "revive", "sever", "limp"].iter().any(|k| v.get(k).is_some());
                    whole || (!hurt && m.own_actors.contains(id))
                }
                c => matches!(c, Command::CreateStructure { .. } | Command::VehicleSeat(_)),
            };
            m.outbox.push((self.tick, cmd.clone()));
            if !local {
                return CommandOutcome::Sent;
            }
        }
        self.apply_command_here(cmd)
    }

    /// A command applied to this world whatever it is (a mirror's own: what its server sent).
    pub fn apply_command_here(&mut self, cmd: Command) -> CommandOutcome {
        if self.transactions.author != self.command_player {
            self.transactions.author.clone_from(&self.command_player);
        }
        self.follow_growth();
        // (the bricks of the regional objects it writes, generated first; what it wrote in them edited at once, read as written)
        self.regional_before(&cmd);
        // (a hole in soft matter: the links of its lattice it crosses cut)
        let hole = match &cmd {
            Command::Dig { center, radius_m, material: None } | Command::Explode { center, radius_m, .. } => Some((*center, *radius_m)),
            Command::Bullet { point, radius_m, .. } => Some((*point, *radius_m)),
            _ => None,
        };
        let softs = if hole.is_some() { self.soft_revisions() } else { Vec::new() };
        let out = self.run_command(cmd);
        if let Some((center, radius)) = hole.filter(|_| !softs.is_empty()) {
            self.cut_softs(&softs, center, radius);
        }
        self.regional_after();
        out
    }

    fn run_command(&mut self, cmd: Command) -> CommandOutcome {
        match cmd {
            Command::Dig {
                center,
                radius_m,
                material,
            } => {
                let (op, mat, hit_kind) = match material {
                    Some(m) => (ModifyOp::Add, m, None),
                    None => (ModifyOp::Remove, 0, Some(crate::model_actors::HitKind::Dig)),
                };
                // Sample a handful of solid voxels inside the dig sphere before removal so digging
                // emits crisp flying matter ejecta chips in the exact dug material colors.
                let mut ejecta_samples: Vec<(DVec3, u8)> = Vec::new();
                if op == ModifyOp::Remove {
                    let mut cur = self.static_matter.cursor();
                    let r_pad = DVec3::splat(radius_m + 0.05);
                    cur.prepare_whole(center - r_pad, center + r_pad, true, |_| false, false);
                    let mut rng = tp_math::Mulberry32::from_u32(
                        (self.seed as u32)
                            .wrapping_add((self.tick as u32).wrapping_mul(2654435761))
                            .wrapping_add(((center.x * 100.0) as i32 as u32).wrapping_mul(73856093)),
                    );
                    for _ in 0..48 {
                        let ox = (rng.next_f64() * 2.0 - 1.0) * radius_m;
                        let oy = (rng.next_f64() * 2.0 - 1.0) * radius_m;
                        let oz = (rng.next_f64() * 2.0 - 1.0) * radius_m;
                        if ox * ox + oy * oy + oz * oz > radius_m * radius_m {
                            continue;
                        }
                        let pt = center + DVec3::new(ox, oy, oz);
                        let m = cur.at(pt.x, pt.y, pt.z);
                        if m != 0 {
                            ejecta_samples.push((pt, m));
                            if ejecta_samples.len() >= 22 {
                                break;
                            }
                        }
                    }
                }
                self.note_water_edit(center, radius_m + 0.1);
                let shape = ModifyShape::Sphere { center: center.to_array(), radius_m };
                if op == ModifyOp::Add {
                    self.wake_flow_over(&shape);
                }
                let report = self.apply_modify_volume(shape, op, mat, None, UndoMode::Live, hit_kind, None);
                if !ejecta_samples.is_empty() && report.cells_changed > 0 {
                    let mut rng = tp_math::Mulberry32::from_u32((self.tick as u32).wrapping_mul(1664525).wrapping_add(1013904223));
                    let free = DVec3::new(0.0, 1.0, 0.0);
                    for (pt, m) in ejecta_samples {
                        let noise = DVec3::new(rng.next_f64() - 0.5, 0.4 + rng.next_f64() * 0.9, rng.next_f64() - 0.5);
                        let sz = 1.6 + rng.next_f64() as f32 * 2.2;
                        self.debris.spawn(
                            &[(pt, m)],
                            Some(center - DVec3::Y * (radius_m * 0.35)),
                            18.0 + radius_m * 30.0,
                            noise,
                            Some(free),
                            sz,
                            1.35,
                            self.tick as u32,
                            DVec3::ZERO,
                            false,
                        );
                    }
                }
                CommandOutcome::Modify(report)
            }
            Command::Shoot {
                origin,
                dir,
                speed_mps,
                radius_m,
                material,
            } => {
                let d_cm = ((radius_m * 2.0 / VOXEL_SIZE_M).round() as i32).clamp(4, 32);
                let mut vol = SparseVolume::new(IVec3::splat(d_cm));
                let r_cm = (d_cm as f64) * 0.5;
                for z in 0..d_cm {
                    for y in 0..d_cm {
                        for x in 0..d_cm {
                            let dx = x as f64 + 0.5 - r_cm;
                            let dy = y as f64 + 0.5 - r_cm;
                            let dz = z as f64 + 0.5 - r_cm;
                            if dx * dx + dy * dy + dz * dz <= r_cm * r_cm {
                                vol.set(x, y, z, material);
                            }
                        }
                    }
                }
                let oid = self.add_object("projectile", Mode::Rigid, vol, origin, DQuat::IDENTITY);
                if let Some(h) = self.objects.get(oid).and_then(|o| o.body) {
                    let v = dir.normalize_or_zero() * speed_mps;
                    if let Some(rb) = self.physics.bodies.get_mut(h) {
                        rb.set_linvel(Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                    }
                }
                CommandOutcome::Spawned(oid)
            }
            Command::Bullet { point, direction, radius_m, energy, impulse, object } => {
                CommandOutcome::Modify(self.bullet_hit(point, direction, radius_m, energy, impulse, object))
            }
            Command::Explode {
                center,
                radius_m,
                force,
                ignite,
                seed,
            } => {
                // (the matter there changes: the water reads its ground again before its next step, `waterEdits`)
                self.note_water_edit(center, radius_m + 0.1);
                let r = self.explode(center, radius_m, force, ignite, seed);
                let notice = (center, radius_m, self.command_player.clone());
                if let Some((_, b)) = self.net_more.as_mut() {
                    b.push(notice.clone());
                }
                if self.blast_notices.len() < 64 {
                    self.blast_notices.push(notice);
                }
                CommandOutcome::Explode(r)
            }
            Command::SunHour { hour } => {
                self.sun_hour = hour.filter(|h| h.is_finite()).map(|h| h.rem_euclid(24.0));
                CommandOutcome::Ok
            }
            Command::ModifyVolume {
                shape,
                op,
                material,
                only_materials,
                undo,
                targets,
            } => {
                // (`targets`: those objects only, all of them there; a shape of `MAX_CELLS` at most, 64 M for regional ones)
                if let Some(t) = &targets {
                    if t.iter().any(|&id| !self.objects.contains_key(id)) {
                        return CommandOutcome::Refused("missing target".into());
                    }
                    let regional = !t.is_empty() && t.iter().all(|&id| self.objects[id].regional.is_some());
                    let most = if regional { crate::transactions::MAX_REGIONAL_CELLS } else { crate::transactions::MAX_CELLS };
                    let (lo, hi) = crate::transactions::shape_world_aabb(&shape);
                    let d = hi - lo;
                    if d.x * d.y * d.z * 1e6 > most {
                        return CommandOutcome::Refused(format!("shape too large (more than {most} cells)"));
                    }
                }
                // (what it may change, `waterEdits`)
                let (lo, hi) = crate::transactions::shape_world_aabb(&shape);
                self.note_water_box(lo - 0.1, hi + 0.1);
                CommandOutcome::Modify(self.apply_modify_volume(
                    shape,
                    op,
                    material,
                    only_materials.as_deref(),
                    undo,
                    None,
                    targets.as_deref(),
                ))
            }
            Command::CreateStructure { id, name, position, rotation, dims, material } => {
                if self.palette.material(material).is_none() {
                    return CommandOutcome::Refused(format!("unknown matter {material}"));
                }
                match self.create_structure(id.as_deref(), name.as_deref(), position, rotation, IVec3::from_array(dims)) {
                    Ok(oid) => CommandOutcome::Spawned(oid),
                    Err(e) => CommandOutcome::Refused(e),
                }
            }
            Command::AddBlock {
                name,
                origin,
                rotation,
                dims_cm,
                material,
                mode,
                undo,
            } => {
                let dims = IVec3::new(dims_cm[0].max(1), dims_cm[1].max(1), dims_cm[2].max(1));
                let most = crate::transactions::MAX_REGIONAL_CELLS;
                if dims.as_dvec3().element_product() > most {
                    return CommandOutcome::Refused(format!("block too large (more than {most} cells)"));
                }
                // (brick by brick, those its edges cut with their cells)
                let mut vol = SparseVolume::new(dims);
                let bricks = if material == 0 { IVec3::ZERO } else { (dims + 15) / 16 };
                for bz in 0..bricks.z {
                    for by in 0..bricks.y {
                        for bx in 0..bricks.x {
                            vol.replace_brick_uniform(BrickKey::new(bx as u32, by as u32, bz as u32), material);
                        }
                    }
                }
                let oid = self.add_object(name.clone(), mode, vol, origin, rotation);
                if undo != UndoMode::None {
                    self.note_objects(&format!("create-structure:{name}"), crate::transactions::ObjectsEdit { there: vec![oid], gone: Vec::new() }, undo);
                }
                CommandOutcome::Spawned(oid)
            }
            Command::Undo { mode } => self.undo(mode),
            Command::Redo => self.redo(),
            Command::Recolor {
                object,
                center,
                radius_m,
                paint,
            } => {
                if let Some(obj) = self.objects.get_mut(object) {
                    let origin = obj.position;
                    let rot = obj.rotation;
                    let rev = obj.revision + 1;
                    let shape = ModifyShape::Sphere {
                        center: center.to_array(),
                        radius_m,
                    };
                    let n = apply_shape_to_volume(
                        TargetVolume::Object(object),
                        obj.volume_mut(),
                        origin,
                        rot,
                        &shape,
                        ModifyOp::Replace,
                        paint,
                        None,
                        None,
                        rev,
                        None,
                    );
                    if n > 0 && obj.mode == Mode::Static {
                        self.static_objects_dirty = true;
                    }
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused("Object not found for recolor".into())
                }
            }
            Command::Weather(c) => self.weather_command(c),
            Command::Ignite { center, radius_m } => {
                self.ignite(center, radius_m.clamp(0.02, 8.0));
                CommandOutcome::Ok
            }
            Command::Douse { center, radius_m } => {
                self.fire.douse(center, radius_m.clamp(0.02, 32.0));
                CommandOutcome::Ok
            }
            Command::Push {
                object,
                impulse,
                point,
            } => self.push_object(object, point, impulse, true),
            Command::PushSilent {
                object,
                impulse,
                point,
            } => self.push_object(object, point, impulse, false),
            Command::SetVelocity {
                object,
                linear,
                angular,
            } => {
                if let Some(h) = self.objects.get(object).and_then(|o| o.body) {
                    self.physics.let_go(h);
                    if let Some(rb) = self.physics.bodies.get_mut(h) {
                        rb.set_linvel(
                            Vector::new(linear.x as f32, linear.y as f32, linear.z as f32),
                            true,
                        );
                        if let Some(av) = angular {
                            rb.set_angvel(
                                Vector::new(av.x as f32, av.y as f32, av.z as f32),
                                true,
                            );
                        }
                    }
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused("Target object has no physics body".into())
                }
            }
            Command::Velocity { bodies, contacts } => self.set_velocities(&bodies, contacts),
            Command::VehicleSeat(r) => self.seat_command(&r),
            Command::SetTimeScale { scale } => {
                self.pace.target_scale = scale.clamp(0.05, 2.0);
                CommandOutcome::Ok
            }
            Command::WaterPour { wx, wz, volume_m3 } => {
                if let Some((w, _)) = self.net_more.as_mut() {
                    w.push(Command::WaterPour { wx, wz, volume_m3 });
                }
                self.water_command(WaterCommand::Pour { wx, wz, volume_m3 })
            }
            Command::WaterSource { wx, wz, depth_cells } => {
                self.log_water(&Command::WaterSource { wx, wz, depth_cells });
                if let Some((w, _)) = self.net_more.as_mut() {
                    w.push(Command::WaterSource { wx, wz, depth_cells });
                }
                self.water_command(WaterCommand::SetSource { wx, wz, depth_cells })
            }
            Command::WaterFlow { wx, wz, rate_l_per_s, drain } => {
                self.log_water(&Command::WaterFlow { wx, wz, rate_l_per_s, drain });
                if let Some((w, _)) = self.net_more.as_mut() {
                    w.push(Command::WaterFlow { wx, wz, rate_l_per_s, drain });
                }
                self.water_command(WaterCommand::SetFlow { wx, wz, rate_l_per_s, drain })
            }
            Command::WaterStop { wx, wz } => {
                self.log_water(&Command::WaterStop { wx, wz });
                if let Some((w, _)) = self.net_more.as_mut() {
                    w.push(Command::WaterStop { wx, wz });
                }
                self.water_command(WaterCommand::StopSource { wx, wz })
            }
            Command::SetMotor {
                joint_id,
                target,
                aim,
                tone,
            } => {
                if self.set_joint_target(&joint_id, target) || self.machines.set_motor(&joint_id, target, aim, tone) {
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused(format!("Joint '{joint_id}' not found"))
                }
            }
            Command::SetPose {
                object,
                position,
                rotation,
            } => {
                if let Some(obj) = self.objects.get_mut(object) {
                    obj.position = position;
                    obj.rotation = rotation.normalize();
                    if let Some(h) = obj.body {
                        if let Some(rb) = self.physics.bodies.get_mut(h) {
                            let rp = self.physics.origin.world_to_rapier(position);
                            rb.set_translation(rp, true);
                        }
                    }
                    if obj.mode == Mode::Static {
                        self.static_objects_dirty = true;
                    }
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused("Object not found for set-pose".into())
                }
            }
            Command::AddVehicle { scene, vehicle, name, near, heading } => self.add_vehicle_near(&scene, &vehicle, name, near, heading),
            Command::RemoveVehicle { name } => {
                let Some(id) = self.vehicle_named(&name) else { return CommandOutcome::Refused(format!("Unknown vehicle: {name}")) };
                match self.takes_wheel(id) {
                    Ok(()) => {
                        self.remove_vehicle(&name);
                        self.vehicle_drivers.remove(&id);
                        CommandOutcome::Ok
                    }
                    Err(why) => CommandOutcome::Refused(why),
                }
            }
            Command::Vehicle { vehicle_id, command } => {
                match self.takes_wheel(vehicle_id).and_then(|()| self.command_vehicle(vehicle_id, &command)) {
                    Ok(()) => CommandOutcome::Ok,
                    Err(e) => CommandOutcome::Refused(e),
                }
            }
            Command::VehicleDrive {
                vehicle_id,
                controls,
            } => {
                if let Err(why) = self.takes_wheel(vehicle_id) {
                    return CommandOutcome::Refused(why);
                }
                if let Some(idx) = self.vehicle_ids.iter().position(|&id| id == vehicle_id) {
                    self.vehicles[idx].controls = controls;
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused(format!("Vehicle {vehicle_id} not found"))
                }
            }
            Command::ActorRagdoll {
                actor_id,
                active,
                impulse,
            } => {
                if self.actors.enter_ragdoll(
                    actor_id,
                    active,
                    impulse,
                    &mut self.objects,
                    &mut self.physics,
                    &self.palette,
                ) {
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused(format!("Actor {actor_id} not found"))
                }
            }
            Command::ModelActor(c) => {
                let tick = self.tick;
                let seats = crate::model_actors::SeatPlaces::default();
                let waters = crate::model_actors::WaterPlaces::default();
                let mut w = crate::model_actors::ActorWorld {
                    objects: &mut self.objects,
                    statics: &self.static_matter,
                    still: &self.still_bodies.matter,
                    physics: &mut self.physics,
                    palette: &self.palette,
                    seats: &seats,
                    waters: &waters,
                };
                match self.model_actors.command(&c, tick, &mut w) {
                    Ok(_) => CommandOutcome::Ok,
                    Err(e) => CommandOutcome::Refused(e),
                }
            }
            Command::Aimed {
                tick,
                object,
                local,
                energy,
                command,
            } => self.apply_aimed(tick, object, local, energy, *command),
            Command::ActorRevive { actor_id } => {
                let ground = self
                    .actors
                    .get(actor_id)
                    .map(|a| {
                        let p = a.root_position(&self.objects);
                        self.terrain.ground_height_m(p.x, p.z)
                    })
                    .unwrap_or(0.0);
                if self
                    .actors
                    .revive(actor_id, &mut self.objects, &mut self.physics, ground)
                {
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused(format!("Actor {actor_id} not found"))
                }
            }
            Command::GrabStart {
                object,
                local_point,
                target,
                max_force,
            } => {
                // (a piece frozen where it lay, `damp_rubble`: a body again to be held)
                if self.objects.get(object).is_some_and(|o| o.mode == Mode::Static && o.body.is_none() && (o.freed.is_some() || o.broken_of.is_some())) {
                    self.release_resting(object);
                }
                let player = self.command_player.clone();
                if self.physics.grabs.iter().any(|(who, g)| *who != player && g.object == object) {
                    return CommandOutcome::Refused("Another player holds it".into());
                }
                if let Some(s) = self.objects.get_mut(object).and_then(|o| o.soft.as_mut()) {
                    s.begin_grab(local_point);
                }
                if let Some(body) = self.objects.get(object).and_then(|o| o.body) {
                    self.physics.grabs.insert(
                        self.command_player.clone(),
                        GrabState {
                            object,
                            body,
                            anchor_local: local_point,
                            target_world: target,
                            max_force: max_force.max(50.0),
                        },
                    );
                    CommandOutcome::Ok
                } else {
                    CommandOutcome::Refused("Cannot grab an object without a dynamic body".into())
                }
            }
            Command::GrabMove { target } => {
                if let Some(g) = self.physics.grabs.get_mut(self.command_player.as_str()) {
                    g.target_world = target;
                }
                CommandOutcome::Ok
            }
            Command::GrabRelease => {
                let player = self.command_player.clone();
                self.physics.grabs.remove(&player);
                CommandOutcome::Ok
            }
            Command::Place(r) => CommandOutcome::Placed(self.place_object(&r)),
            Command::PlaceGroup { requests, undo } => CommandOutcome::PlacedGroup(self.place_group(&requests, undo)),
            Command::RemoveObject { object, undo } => match self.take_out(object, undo) {
                Ok(()) => CommandOutcome::Ok,
                Err(why) => CommandOutcome::Refused(why),
            },
            Command::Slice { object, point, normal, apart_mps } => match self.slice_object(object, point, normal, apart_mps) {
                Ok(r) => CommandOutcome::Sliced(r),
                Err(why) => CommandOutcome::Refused(why.into()),
            },
        }
    }

    pub(crate) fn apply_modify_volume(
        &mut self,
        shape: ModifyShape,
        op: ModifyOp,
        material: u8,
        only_materials: Option<&[u8]>,
        undo: UndoMode,
        hit_kind: Option<crate::model_actors::HitKind>,
        targets: Option<&[ObjectId]>,
    ) -> ModifyReport {
        let tx_id = self.transactions.allocate_id();
        let record_deltas = undo != UndoMode::None;
        let mut deltas: Vec<BrickDelta> = Vec::new();
        let mut report = ModifyReport {
            transaction_id: tx_id,
            ..Default::default()
        };

        let (wlo, whi) = crate::transactions::shape_world_aabb(&shape);

        // 1. Edit overlapping voxel objects (`targets`: those only).
        let obj_ids: Vec<ObjectId> = match targets {
            Some(t) => t.to_vec(),
            // (what is made for this world's own view alone is no matter of it)
            None => self.objects.keys().filter(|id| !self.visual_objects.contains(id)).collect(),
        };
        for oid in obj_ids {
            let (olo, ohi, origin, rot, is_static) = {
                let obj = &self.objects[oid];
                let (a, b) = obj.world_aabb();
                (a, b, obj.position, obj.rotation, obj.mode == Mode::Static)
            };
            if olo.x > whi.x
                || ohi.x < wlo.x
                || olo.y > whi.y
                || ohi.y < wlo.y
                || olo.z > whi.z
                || ohi.z < wlo.z
            {
                continue;
            }
            // (prepared before the blow: `cuts_ahead.rs`)
            let ahead = op == ModifyOp::Remove && !record_deltas && hit_kind.is_none() && targets.is_some_and(|t| t.len() == 1);
            let ready = if ahead { self.cut_ahead(oid, &shape, only_materials) } else { None };
            // (nothing of it there: left as it is)
            let none = match &ready {
                Some(r) => r.cells == 0,
                None => !crate::transactions::shape_changes_volume(&self.objects[oid].volume, origin, rot, &shape, op, material, only_materials),
            };
            if none {
                continue;
            }
            let body = self.cut_body(oid, &self.objects[oid]);
            let obj = self.objects.get_mut(oid).unwrap();
            let rev_after = obj.revision.wrapping_add(1);
            // (a resting object's cells taken: its island pass's seeds, `cut_resting.rs`; an actor's part's, `actor_parts.rs`)
            let mut taken = Taken::default();
            // (and a regional object's: its bounded search's, `regional.rs`; a moving body's, `cut_body.rs`)
            let resting = body || Self::cut_resting(obj) || obj.regional.is_some() || self.model_actors.part_of.contains_key(&oid);
            let n = if let Some(r) = ready {
                (obj.volume, obj.revision) = (r.volume, rev_after);
                obj.removed.extend(r.removed);
                r.cells
            } else {
                apply_shape_to_volume(
                    TargetVolume::Object(oid),
                    obj.volume_mut(),
                    origin,
                    rot,
                    &shape,
                    op,
                    material,
                    only_materials,
                    record_deltas.then_some(&mut deltas),
                    rev_after,
                    resting.then_some(&mut taken),
                )
            };
            obj.removed.extend(taken.into_cells());
            if let Some(kind) = hit_kind.filter(|_| op == ModifyOp::Remove && self.model_actors.part_of.contains_key(&oid)) {
                let pt = match shape {
                    ModifyShape::Sphere { center, .. } | ModifyShape::Blade { center, .. } | ModifyShape::Slab { center, .. } => center,
                    ModifyShape::Box { min, max } => [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5],
                };
                let q = [rot.x, rot.y, rot.z, rot.w];
                let local = crate::model_actors::to_local_pose(pt, (origin.to_array(), q));
                self.note_hit(oid, pt, local, kind, n);
            }
            if n > 0 {
                report.cells_changed += n;
                report.objects_touched += 1;
                if is_static {
                    self.static_objects_dirty = true;
                }
                // (matter added to a moving body: its boxes and mass made again; taken from it, once its pieces left)
                if body && op != ModifyOp::Remove {
                    self.rebuild_body(oid);
                }
                // (matter taken from it: what rests on it is checked, `checkSupports`)
                if op == ModifyOp::Remove {
                    self.support_regions.push(SupportRegion { support: RestsOn::Object(oid), lo: wlo, hi: whi });
                }
            }
        }

        // 2. Edit overlapping terrain columns (never with `targets`), grown first where the command reaches under their base or over
        // their top.
        if targets.is_none() {
            // (`terrain.ts:fit`: a block of matter under its deepest cell, of air over an addition; over a replacement, which lays nothing in the air, none: a column made taller for it had its
            // relief worked out again, in the step)
            let up = op == ModifyOp::Add;
            let fit = match shape {
                ModifyShape::Sphere { center, radius_m } => {
                    crate::terrain_stream::FitShape::Sphere { centre: DVec3::from_array(center), radius: radius_m }
                }
                ModifyShape::Blade { center, normal, half_width_m, half_thickness_m } => crate::terrain_stream::FitShape::Disc {
                    centre: DVec3::from_array(center),
                    normal: DVec3::from_array(normal).normalize_or_zero(),
                    radius: half_width_m.abs(),
                    half: half_thickness_m.abs(),
                },
                _ => crate::terrain_stream::FitShape::Box { lo: wlo, hi: whi },
            };
            for g in self.terrain.fit(fit, up, self.tick) {
                self.transactions.shift_column(g.key.0, g.key.1, g.layers_below, g.revision_before, g.revision_after);
            }
            let (cx0, cz0) = self.terrain.col_coords(wlo.x, wlo.z);
            let (cx1, cz1) = self.terrain.col_coords(whi.x, whi.z);
            let side = crate::terrain_stream::COL_SIDE;
            let raster = crate::shape_raster::ShapeRaster::new(&shape, self.terrain.origin, DQuat::IDENTITY);
            let heights = [wlo.y, whi.y].map(|y| ((y - self.terrain.origin.y) / tp_voxel::VOXEL).floor() as i32);
            let mut keys: Vec<(i32, i32)> = Vec::new();
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    // (a blade's or a ball's box holds columns it never touches: not made, not copied, not marked)
                    let lo = IVec3::new(cx * side, heights[0], cz * side);
                    if raster.meets(lo, IVec3::new(lo.x + side - 1, heights[1], lo.z + side - 1)) {
                        keys.push((cx, cz));
                    }
                }
            }
            self.terrain.ensure_columns(&keys, self.tick);
            // (each column cut on its own, side by side; what they took is put together in their order)
            let cut = |col: &mut crate::terrain_stream::TerrainColumn| {
                let (origin, rev_after) = (col.world_origin(), col.revision.wrapping_add(1));
                let mut deltas = Vec::new();
                // (the cells it takes: where the terrain's islands are looked for, `terrain_islands`)
                let mut taken = Taken::default();
                let n = apply_shape_to_volume(
                    TargetVolume::Column(col.cx, col.cz),
                    col.volume_mut(),
                    origin,
                    DQuat::IDENTITY,
                    &shape,
                    op,
                    material,
                    only_materials,
                    record_deltas.then_some(&mut deltas),
                    rev_after,
                    (op == ModifyOp::Remove).then_some(&mut taken),
                );
                (n, deltas, taken, col.y_min_cm)
            };
            // (the cells of the shape, for what sharing the columns between threads is worth)
            let cells = match shape {
                ModifyShape::Sphere { radius_m, .. } => 4.2 * radius_m.abs().powi(3),
                ModifyShape::Blade { half_width_m, half_thickness_m, .. } => 6.3 * half_width_m * half_width_m * half_thickness_m.abs(),
                ModifyShape::Box { .. } => (whi - wlo).element_product(),
                ModifyShape::Slab { half_extents: [x, y, z], .. } => 8.0 * (x * y * z).abs(),
            } * 1e6;
            for (&key, (n, parts, taken, base)) in keys.iter().zip(self.terrain.each_column(&keys, cells, cut)) {
                deltas.extend(parts.into_iter().map(|d| crate::transactions::BrickDelta { base, ..d }));
                self.terrain_taken.append(taken, IVec3::new(key.0 * side, base, key.1 * side));
                if n > 0 {
                    report.cells_changed += n;
                    report.columns_touched += 1;
                    self.terrain.mark_written(key);
                    if op == ModifyOp::Remove {
                        self.support_regions.push(SupportRegion { support: RestsOn::Terrain, lo: wlo, hi: whi });
                    }
                }
            }
        }

        if record_deltas && !deltas.is_empty() {
            self.transactions.push(TransactionEntry {
                id: tx_id,
                label: "modify-volume".into(),
                deltas,
                slice: None,
                objects: None,
                bytes: 0,
            });
        }
        report
    }

    fn undo(&mut self, mode: UndoMode) -> CommandOutcome {
        let player = self.command_player.clone();
        let Some(entry) = self.transactions.pop_undo_of(&player) else {
            return CommandOutcome::Refused("Nothing to undo".into());
        };
        self.load_edited(&entry);
        if mode == UndoMode::Strict {
            for d in &entry.deltas {
                let cur_rev = match d.target {
                    TargetVolume::Object(oid) => self.objects.get(oid).map(|o| o.revision),
                    TargetVolume::Column(cx, cz) => {
                        self.terrain.columns.get(&(cx, cz)).map(|c| c.revision)
                    }
                };
                if cur_rev != Some(d.expected_revision_after) {
                    self.transactions.push_undo_restored(entry);
                    return CommandOutcome::Refused(
                        "Undo refused in strict mode: target volume changed after transaction"
                            .into(),
                    );
                }
            }
        }
        let id = entry.id;
        if let Some(edit) = entry.objects {
            let objects = Some(Box::new(self.turn_back(*edit)));
            self.transactions.push_redo(TransactionEntry { objects, ..entry });
            return CommandOutcome::Undone(id);
        }
        // (a slice whose pieces changed stays; the edits before it can still be undone)
        if let Some(s) = &entry.slice {
            if !self.unslice(s) {
                return CommandOutcome::Refused("The slice can't be undone: one of its pieces has changed".into());
            }
        }
        for d in entry.deltas.iter().rev() {
            match d.target {
                TargetVolume::Object(oid) => {
                    if let Some(obj) = self.objects.get_mut(oid) {
                        d.before.put_back(&d.after, obj.volume_mut(), d.key);
                        if obj.mode == Mode::Static {
                            self.static_objects_dirty = true;
                        }
                    }
                }
                TargetVolume::Column(cx, cz) => {
                    if let Some((col, key)) = self.terrain.columns.get_mut(&(cx, cz)).and_then(|c| d.key_in(c.y_min_cm, c.volume.dims.y).map(|k| (c, k))) {
                        d.before.put_back(&d.after, col.volume_mut(), key);
                        let [bx, by, bz] = key.coords();
                        let at = col.world_origin() + DVec3::new(bx as f64 + 0.5, by as f64 + 0.5, bz as f64 + 0.5) * 0.16;
                        self.terrain.mark_written((cx, cz));
                        self.note_water_edit(at, 0.18);
                    }
                }
            }
        }
        match &entry.slice {
            Some(s) => self.stand_again(s),
            None => self.rebuild_edited(&entry),
        }
        self.transactions.push_redo(entry);
        CommandOutcome::Undone(id)
    }

    /// The columns an edit changed loaded again, with what was dug in them since: far from where the player is they had left, and the edit
    /// was told as taken back while the hole stayed.
    fn load_edited(&mut self, entry: &TransactionEntry) {
        let mut keys: Vec<(i32, i32)> = entry.deltas.iter().filter_map(|d| if let TargetVolume::Column(x, z) = d.target { Some((x, z)) } else { None }).collect();
        keys.sort_unstable();
        keys.dedup();
        keys.retain(|k| !self.terrain.columns.contains_key(k));
        self.terrain.ensure_columns(&keys, self.tick);
    }

    fn redo(&mut self) -> CommandOutcome {
        let player = self.command_player.clone();
        let Some(entry) = self.transactions.pop_redo_of(&player) else {
            return CommandOutcome::Refused("Nothing to redo".into());
        };
        let id = entry.id;
        if let Some(edit) = entry.objects {
            let objects = Some(Box::new(self.turn_back(*edit)));
            self.transactions.push_undo_restored(TransactionEntry { objects, ..entry });
            return CommandOutcome::Redone(id);
        }
        if let Some(s) = &entry.slice {
            return match self.slice_again(s) {
                Ok(again) => {
                    self.transactions.push_undo_restored(TransactionEntry { id, bytes: entry.bytes, ..again });
                    CommandOutcome::Redone(id)
                }
                Err(why) => CommandOutcome::Refused(why.into()),
            };
        }
        self.load_edited(&entry);
        for d in &entry.deltas {
            match d.target {
                TargetVolume::Object(oid) => {
                    if let Some(obj) = self.objects.get_mut(oid) {
                        d.after.put_back(&d.before, obj.volume_mut(), d.key);
                        if obj.mode == Mode::Static {
                            self.static_objects_dirty = true;
                        }
                    }
                }
                TargetVolume::Column(cx, cz) => {
                    if let Some((col, key)) = self.terrain.columns.get_mut(&(cx, cz)).and_then(|c| d.key_in(c.y_min_cm, c.volume.dims.y).map(|k| (c, k))) {
                        d.after.put_back(&d.before, col.volume_mut(), key);
                        let [bx, by, bz] = key.coords();
                        let at = col.world_origin() + DVec3::new(bx as f64 + 0.5, by as f64 + 0.5, bz as f64 + 0.5) * 0.16;
                        self.terrain.mark_written((cx, cz));
                        self.note_water_edit(at, 0.18);
                    }
                }
            }
        }
        self.rebuild_edited(&entry);
        self.transactions.push_undo_restored(entry);
        CommandOutcome::Redone(id)
    }

    /// Execute a full hybrid voxel explosion (craters + 2-level Voronoi fracture + flying chunks +
    /// structural stability check + blast impulse + optional fire ignition).
    /// The free side of the static matter around `center` (`voxel-world.ts:freeDirection`): the cells within `radius` (3 cm at
    /// least, a dozen samples a radius), each pushing away from itself by the inverse of its squared distance; straight up when
    /// nothing is around.
    pub fn free_direction(&self, center: DVec3, radius_m: f64) -> DVec3 {
        let r = ((radius_m * 100.0).ceil() as i32).max(3);
        let stride = ((r as f64 / 12.0).round() as i32).max(1);
        let c = [(center.x * 100.0).floor(), (center.y * 100.0).floor(), (center.z * 100.0).floor()];
        let span = (r as f64 + 1.0) * 0.01;
        let mut cur = self.static_matter.cursor();
        cur.prepare(center - DVec3::splat(span), center + DVec3::splat(span), true, |_| false, false);
        let mut sum = DVec3::ZERO;
        let mut z = -r;
        while z <= r {
            let mut y = -r;
            while y <= r {
                let mut x = -r;
                while x <= r {
                    let d2 = x * x + y * y + z * z;
                    if d2 != 0 && d2 <= r * r {
                        let p = [(c[0] + x as f64 + 0.5) * 0.01, (c[1] + y as f64 + 0.5) * 0.01, (c[2] + z as f64 + 0.5) * 0.01];
                        if cur.at(p[0], p[1], p[2]) != 0 {
                            sum -= DVec3::new(x as f64, y as f64, z as f64) / d2 as f64;
                        }
                    }
                    x += stride;
                }
                y += stride;
            }
            z += stride;
        }
        if sum.length() < 1e-6 { DVec3::Y } else { sum.normalize() }
    }

    /// A bullet's hit at `point` (the oracle's `shoot`, `voxel-world.ts`): matter m of the sphere of `radius_m` taken within
    /// `radius_m (1 − 0.35 hardness / energy)` (`damage`; none where that is not positive), a sixth of what goes thrown as spall
    /// (48 specks at most, living 0.8 to 1.6 s) toward the free side of the surface and back toward the shooter, the body hit
    /// pushed by `impulse` N·s along `direction`. Not ported: brittle matter's cracks (`shatter`).
    pub fn bullet_hit(
        &mut self,
        point: DVec3,
        direction: DVec3,
        radius_m: f64,
        energy: f64,
        impulse: f64,
        object: Option<ObjectId>,
    ) -> ModifyReport {
        self.bullet_hit_at(point, direction, radius_m, energy, impulse, object, None, None)
    }

    /// A bullet's hit optionally aimed at an earlier step `tick` (`poseSeen`, `reach` for actor parts).
    #[allow(clippy::too_many_arguments)]
    pub fn bullet_hit_at(
        &mut self,
        point: DVec3,
        direction: DVec3,
        radius_m: f64,
        energy: f64,
        impulse: f64,
        object: Option<ObjectId>,
        local: Option<DVec3>,
        tick: Option<f64>,
    ) -> ModifyReport {
        if let Some(oid) = object.filter(|id| self.model_actors.part_of.contains_key(id)) {
            self.note_water_edit(point, radius_m + 0.1);
            return self.shoot_part_at(oid, point, direction, local, radius_m, energy, impulse, tick);
        }
        let dir = direction.normalize_or_zero();
        let free = (self.free_direction(point, radius_m) - dir * 0.7).normalize_or(DVec3::Y);
        // (each entry's reach, the entries of one reach carved together)
        let mut reach: [f64; 256] = [-1.0; 256];
        let mut groups: Vec<(f64, Vec<u8>)> = Vec::new();
        for m in 1..self.palette.len().min(256) {
            let h = self.palette.material(m as u8).map_or(0.0, |x| x.hardness);
            let q = 1.0 - 0.35 * h / energy.max(1e-6);
            if q <= 0.0 {
                continue;
            }
            let r = radius_m * q.min(1.0);
            reach[m] = r;
            match groups.iter_mut().find(|g| g.0 == r) {
                Some(g) => g.1.push(m as u8),
                None => groups.push((r, vec![m as u8])),
            }
        }
        // (the static matter's cells it takes, sampled for the spall before they go)
        let seed = (self.tick as u32).wrapping_mul(2_654_435_761) ^ (point.x.to_bits() as u32);
        let mut sample = crate::terrain_stream::CellSample::new(48, seed as i32);
        let rc = (radius_m * 100.0).ceil() as i32 + 1;
        let c = [(point.x * 100.0).floor(), (point.y * 100.0).floor(), (point.z * 100.0).floor()];
        let span = (rc as f64 + 1.0) * 0.01;
        let mut cur = self.static_matter.cursor();
        cur.prepare_whole(point - DVec3::splat(span), point + DVec3::splat(span), true, |_| false, false);
        let mut found = [false; 256];
        for z in -rc..=rc {
            for y in -rc..=rc {
                for x in -rc..=rc {
                    let p = DVec3::new((c[0] + x as f64 + 0.5) * 0.01, (c[1] + y as f64 + 0.5) * 0.01, (c[2] + z as f64 + 0.5) * 0.01);
                    let m = cur.at(p.x, p.y, p.z);
                    if m != 0 && (p - point).length() < reach[m as usize] {
                        found[m as usize] = true;
                        sample.offer(1, |_| (p, m));
                    }
                }
            }
        }
        // (a pass of the carve by reach, for the matters the static matter holds there; a moving body, which it does not hold: all)
        let moving = object.and_then(|o| self.objects.get(o)).is_some_and(|o| o.body.is_some());
        groups.retain_mut(|g| {
            if !moving {
                g.1.retain(|&m| found[m as usize]);
            }
            !g.1.is_empty()
        });
        self.note_water_edit(point, radius_m + 0.1);
        let mut report = ModifyReport::default();
        for (r, ms) in groups {
            let rep = self.apply_modify_volume(
                ModifyShape::Sphere { center: point.to_array(), radius_m: r },
                ModifyOp::Remove,
                0,
                Some(&ms),
                UndoMode::None,
                Some(crate::model_actors::HitKind::Shoot),
                None,
            );
            report.cells_changed += rep.cells_changed;
            report.objects_touched = report.objects_touched.max(rep.objects_touched);
            report.columns_touched = report.columns_touched.max(rep.columns_touched);
        }
        self.blast_particles(&sample, report.cells_changed, point, energy * 4.0, Some(free), 1.0 / 6.0, 48, (0.8, 0.8), seed);
        if let Some((oid, h)) = object.and_then(|o| Some((o, self.objects.get(o)?.body?))) {
            self.physics.apply_impulse_at_point(h, point, dir * impulse);
            self.kick_soft(oid, point, dir * impulse);
        }
        report
    }

    /// Matter blown out of a crater as visual particles only (`voxel-world.ts:blastParticles`): `share` of the `removed` cells (at
    /// most `most`) from their uniform sample, by groups of six with one noise vector each, living `life.0 + life.1 × u` s; a
    /// larger blast throws larger specks (1 or 2 cm).
    #[allow(clippy::too_many_arguments)]
    pub fn blast_particles(
        &mut self,
        sample: &crate::terrain_stream::CellSample,
        removed: u64,
        center: DVec3,
        force: f64,
        free: Option<DVec3>,
        share: f64,
        most: usize,
        life: (f64, f64),
        seed: u32,
    ) {
        if removed == 0 || sample.items.is_empty() {
            return;
        }
        let n = ((removed as f64 * share).ceil() as usize).clamp(1, most).min(sample.items.len());
        let size = (((removed as f64 / n as f64).cbrt() * 0.5 + 0.5).floor()).clamp(1.0, 2.0) as f32;
        let mut rng = tp_math::Mulberry32::new((seed as i32) ^ (self.tick as i32).wrapping_mul(7919));
        let tick = self.tick as u32;
        let mut i = 0;
        while i < n {
            let entries: Vec<(DVec3, u8)> = sample.items[i..(i + 6).min(n)].iter().copied().filter(|e| e.1 != 0).collect();
            let noise = DVec3::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            let l = life.0 + rng.next_f64() * life.1;
            if !entries.is_empty() {
                self.debris.spawn(&entries, Some(center), force, noise, free, size, l, tick, DVec3::ZERO, false);
            }
            i += 6;
        }
    }

    /// Sets on fire what burns within `radius` m of `p` (`Fire.ignite` over `VoxelWorld.fireWorld`): the bricks lit.
    pub fn ignite(&mut self, p: DVec3, radius: f64) -> usize {
        let mut fire = std::mem::take(&mut self.fire);
        let palette = self.palette.clone();
        let lit = fire.ignite(&mut crate::fire_world::WorldFire::new(self), &palette, p, radius);
        self.fire = fire;
        lit
    }

    /// The fire's step (`VoxelWorld.stepFire`): its bricks burn, spread and go out; what they burnt written as an edit.
    pub fn step_fire(&mut self) {
        if self.fire.is_empty() {
            return;
        }
        let mut fire = std::mem::take(&mut self.fire);
        let palette = self.palette.clone();
        let mut world = crate::fire_world::WorldFire::new(self);
        let tick = world.w.tick;
        fire.step(&mut world, &palette, tick);
        let (written_static, removed, ground) = (world.written_static, std::mem::take(&mut world.removed), std::mem::take(&mut world.ground));
        self.fire = fire;
        // (matter burnt away from a support: what rests on it is checked, `checkSupports`)
        for (lo, hi) in ground {
            self.support_regions.push(SupportRegion { support: RestsOn::Terrain, lo, hi });
        }
        for (id, _) in &removed {
            if let Some(o) = self.objects.get(*id) {
                let (lo, hi) = o.world_aabb();
                self.support_regions.push(SupportRegion { support: RestsOn::Object(*id), lo, hi });
            }
        }
        if written_static {
            self.static_objects_dirty = true;
        }
        // (what it burnt to air is an edit: the matter left beside it is where islands are looked for, in the world's step after it,
        // as the oracle's `splitDisconnected` after `writeBricks`)
        self.fire_removed.extend(removed);
    }

    /// The islands of what the fire burnt to air (`fire_removed`): the matter left beside it, looked for as after a dig.
    fn fire_islands(&mut self) {
        let removed = std::mem::take(&mut self.fire_removed);
        if !removed.is_empty() {
            let mut damaged = Vec::with_capacity(removed.len());
            for (id, gone) in removed {
                // (a resting object: its cells to its own pass, `cut_resting.rs`; a regional object's to its bounded one, `regional.rs`)
                let body = self.objects.get(id).is_some_and(|o| self.cut_body(id, o));
                if let Some(o) = self.objects.get_mut(id) {
                    if body || Self::cut_resting(o) || o.regional.is_some() {
                        o.removed.extend(gone);
                        continue;
                    }
                }
                let Some(o) = self.objects.get(id) else { continue };
                let v = &o.volume;
                let mut seen: FxHashSet<IVec3> = FxHashSet::default();
                for c in gone {
                    for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                        let n = c + d;
                        if n.cmpge(IVec3::ZERO).all() && n.cmplt(v.dims).all() && v.get(n.x, n.y, n.z) != 0 {
                            seen.insert(n);
                        }
                    }
                }
                if !seen.is_empty() {
                    damaged.push((id, seen.into_iter().collect::<Vec<_>>()));
                }
            }
            if !damaged.is_empty() {
                self.evaluate_damaged_structures(&damaged);
            }
        }
    }

    pub fn explode(
        &mut self,
        center: DVec3,
        radius_m: f64,
        force: f64,
        ignite: bool,
        seed: u32,
    ) -> ExplodeReport {
        self.explode_at_with_energy(center, radius_m, force, None, ignite, seed, None)
    }

    /// Execute an explosion, evaluating animated actor parts at optional past step `tick` (`poseSeen`).
    pub fn explode_at(
        &mut self,
        center: DVec3,
        radius_m: f64,
        force: f64,
        ignite: bool,
        seed: u32,
        tick: Option<f64>,
    ) -> ExplodeReport {
        self.explode_at_with_energy(center, radius_m, force, None, ignite, seed, tick)
    }

    /// Execute an explosion with an optional explicit crater `energy` override (e.g. lightning strikes
    /// use `s.radius * 1.5` instead of `force * 0.2`, `voxel-world.ts:4099`).
    #[allow(clippy::too_many_arguments)]
    pub fn explode_at_with_energy(
        &mut self,
        center: DVec3,
        radius_m: f64,
        force: f64,
        energy_override: Option<f64>,
        ignite: bool,
        seed: u32,
        tick: Option<f64>,
    ) -> ExplodeReport {
        let t0 = Instant::now();
        let mut report = ExplodeReport {
            center,
            radius_m,
            ..Default::default()
        };
        // (its fire first, on what is there before its crater: `voxel-world.ts:explode`)
        if ignite {
            report.bricks_ignited = self.ignite(center, (radius_m * 1.25).clamp(0.02, 8.0));
        }

        // (the objects before the blast: its knock spares the pieces it makes)
        let before: FxHashSet<ObjectId> = self.objects.keys().collect();

        // 1. Announce oracle crater (using oracle default `craterShape` on the surface), ensure/grow
        // columns underneath (`fit`), register crater, then carve by bricks in parallel across worker threads.
        // Only when the world has terrain (or already-loaded columns): never fabricate columns in `lab`.
        let has_terrain = self.terrain.gen_cfg.is_some()
            || self.terrain.flat_ground
            || !self.terrain.columns.is_empty();
        if has_terrain {
            let energy = energy_override.unwrap_or_else(|| (force * 0.2).max(0.01));
            let default_shape = {
                let top = self
                    .terrain
                    .column_surface(center.x, center.z)
                    .map(|(y, _)| y)
                    .or_else(|| self.terrain.pristine_top_at(center.x, center.z));
                let above = top.map_or(f64::NEG_INFINITY, |y| center.y - y);
                tp_scene::CraterShape {
                    along: None,
                    stretch: None,
                    flat: (above > -0.3 * radius_m && above < radius_m).then_some(0.6),
                    rough: Some(12.0),
                    normal: None,
                }
            };
            let made = self.terrain.announce_crater(center, radius_m, energy, Some(&default_shape));
            let rg = (tp_scene::reach_of(&made, &self.palette) * VOXEL_SIZE_M).max(radius_m);
            let reach = rg + 0.02;
            // Ensure unloaded columns touched by the blast BEFORE `add_made_crater` so their pristine
            // bricks are carved and emitted via `take_terrain_edits()`.
            let (cx0, cz0) = self.terrain.col_coords(center.x - reach, center.z - reach);
            let (cx1, cz1) = self.terrain.col_coords(center.x + reach, center.z + reach);
            let mut missing = Vec::new();
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    if !self.terrain.columns.contains_key(&(cx, cz)) {
                        let mx = self.terrain.origin.x + (cx as f64 + 0.5) * crate::terrain_stream::COL_SIZE_M;
                        let mz = self.terrain.origin.z + (cz as f64 + 0.5) * crate::terrain_stream::COL_SIZE_M;
                        let top_est = if self.terrain.gen_cfg.is_some() {
                            self.terrain.ground_height_m(mx, mz) + 1.0
                        } else {
                            self.terrain.origin.y + 0.5
                        };
                        if center.y - reach <= top_est {
                            missing.push((cx, cz));
                        }
                    }
                }
            }
            self.terrain.ensure_columns(&missing, self.tick);
            let sphere = crate::terrain_stream::FitShape::Sphere {
                centre: center,
                radius: reach,
            };
            for g in self.terrain.fit(sphere, false, self.tick) {
                self.transactions.shift_column(g.key.0, g.key.1, g.layers_below, g.revision_before, g.revision_after);
            }
            let crater_idx = self.terrain.add_made_crater(made);
            // (the free side of the ground, read before the crater: its particles leave toward it)
            let free = self.free_direction(center, radius_m);
            let mut sample = crate::terrain_stream::CellSample::new(BLAST_PARTICLES, seed as i32 ^ self.tick as i32);
            let mut loose = (self.blast_loose > 0.0)
                .then(|| crate::loose::LooseThrow::new(self.blast_loose, &self.granular.table, self.granular.grains.len()));
            let mut taken = std::mem::take(&mut self.terrain_taken);
            let (removed, _) = self.terrain.carve_oracle_blast(
                crater_idx,
                true,
                Some(&mut sample),
                loose.as_mut(),
                Some(&mut taken.cells),
            );
            report.terrain_cells_removed = removed;
            self.terrain_taken = taken;
            // The crater's matter flies as visual particles (`blastParticles`): no pieces, grains nor rubble.
            self.blast_particles(&sample, report.terrain_cells_removed, center, force, Some(free), 1.0, BLAST_PARTICLES, (2.5, 2.0), seed);
            // (its loose matter thrown, to land and be laid again)
            if let Some(loose) = loose {
                report.loose_cells = loose.thrown;
                report.grains_released += loose.throws.len();
                let mut rng = tp_math::Mulberry32::new(seed.wrapping_add(self.tick as u32) as i32);
                loose.launch(&mut self.granular, center, force, Some(free), &mut rng, self.tick);
            }
        }

        // 2. Carve actor parts at `pose_seen(id, tick)` (`voxel-world.ts:3475-3484`), then fracture other overlapping objects.
        report.object_cells_removed += self.explode_actor_parts(center, radius_m, force * 0.2, tick);
        let candidates: Vec<ObjectId> = self
            .objects
            .iter()
            .filter_map(|(id, o)| {
                if self.model_actors.part_of.contains_key(&id) || self.visual_objects.contains(&id) {
                    return None;
                }
                let (lo, hi) = o.world_aabb();
                let closest = center.clamp(lo, hi);
                ((closest - center).length() <= radius_m).then_some(id)
            })
            .collect();

        // (an object of matter that breaks into blocks: what the blast reaches broken over the next steps, the crater's core with it,
        // `fractures.rs`; any other, its crater carved now)
        let mut dusted = false;
        let mut object_free: Option<DVec3> = None;
        for oid in candidates {
            if !self.blast_breaks_object(oid, center, radius_m, force) {
                // (a regional object's bricks there generated before they are carved)
                if self.objects.get(oid).is_some_and(|o| o.regional.is_some()) {
                    self.regional_ensure_box(center - DVec3::splat(radius_m + 0.1), center + DVec3::splat(radius_m + 0.1), i64::MAX);
                }
                // (its matter flies as the terrain's does: a car, a tree, a cabin threw nothing)
                let mut sample = crate::terrain_stream::CellSample::new(BLAST_PARTICLES, seed as i32 ^ (self.tick as i32).wrapping_add(slotmap::Key::data(&oid).as_ffi() as i32));
                let n = self.blast_crater(oid, center, radius_m, force * 0.2, &mut sample) as u64;
                if n > 0 {
                    let free = *object_free.get_or_insert_with(|| self.free_direction(center, radius_m));
                    self.blast_particles(&sample, n, center, force, Some(free), 1.0, BLAST_PARTICLES, (2.5, 2.0), seed);
                    if self.blast_loose > 0.0 {
                        let mut obj_loose = crate::loose::LooseThrow::new(self.blast_loose, &self.granular.table, self.granular.grains.len());
                        obj_loose.from_object_sample(n, &sample.items);
                        if !obj_loose.throws.is_empty() {
                            report.loose_cells += obj_loose.thrown;
                            report.grains_released += obj_loose.throws.len();
                            let mut rng = tp_math::Mulberry32::new(seed.wrapping_add(self.tick as u32).wrapping_add(17) as i32);
                            obj_loose.launch(&mut self.granular, center, force, Some(free), &mut rng, self.tick);
                        }
                    }
                }
                report.object_cells_removed += n;
                // (a chunk at rest flies again, thrown away: `relaunch(body, center, force × 0.25, near)`)
                if let Some((lo, hi)) = self.objects.get(oid).filter(|o| o.chunk).map(|o| o.world_aabb()) {
                    let near = (1.0 - (center.clamp(lo, hi) - center).length() / radius_m).max(0.0);
                    self.blast_chunk(oid, center, force * 0.25, near);
                }
                continue;
            }
            report.fractured_objects += 1;
            // (its dust with the blast, once, the colour of the matter nearest it: `raiseDust(center, max(0.8, min(5, 1.8 r)), 0.6, matter)`)
            if !std::mem::replace(&mut dusted, true) {
                let local = self.objects.get(oid).map_or(DVec3::ZERO, |o| o.rotation.conjugate() * (center - o.position));
                let near = self.matter_near(oid, local, radius_m, false);
                let entry = if near != 0 { near } else { self.main_matter_of(oid) };
                let paint = self.objects.get(oid).and_then(|o| o.volume.paint.as_deref());
                let color = self.palette.colour_of(paint, entry).map_or([0.62, 0.58, 0.52], |c| c.map(|v| v as f32));
                self.dust_clouds.push(DustCloudEvent {
                    position: Vec3::new(center.x as f32, center.y as f32, center.z as f32),
                    radius: (radius_m * 1.8).clamp(0.8, 5.0) as f32,
                    color,
                    opacity: 0.6,
                });
            }
        }

        // 3. Matter taken from the terrain: what rests there is checked, `checkSupports`.
        let reach = DVec3::splat(radius_m * 1.35);
        if report.terrain_cells_removed > 0 {
            self.support_regions.push(SupportRegion { support: RestsOn::Terrain, lo: center - reach, hi: center + reach });
        }

        // 4. The blast's knock on the bodies it reaches (`voxel-world.ts:explode`): at the point of each nearest the blast, away from
        // it through the body's middle, falling off with that point's distance over the blast's radius, at most 4.5 m/s on the body
        // (enough to move furniture); never on the pieces this blast made (they leave with their own speed). The whole force on any
        // body within three radii launched a 2 kg piece at 800 m/s, through the walls, and it never came down.
        let fresh: FxHashSet<ObjectId> = self.objects.keys().filter(|id| !before.contains(id)).collect();
        let mut knocks: Vec<(RigidBodyHandle, DVec3, DVec3, DVec3, f64, Option<ObjectId>)> = Vec::new();
        for (id, obj) in &self.objects {
            let Some(h) = obj.body else { continue };
            if fresh.contains(&id) {
                continue;
            }
            let (lo, hi) = obj.world_aabb();
            let closest = center.clamp(lo, hi);
            let d = (closest - center).length();
            if d > radius_m {
                continue;
            }
            let middle = (lo + hi) * 0.5;
            let dir = (middle - center + DVec3::new(0.0, 0.05, 0.0)).normalize_or_zero();
            let falloff = (1.0 - d / radius_m).max(0.0);
            let mass = self.physics.bodies.get(h).map_or(0.0, |b| b.mass() as f64);
            let capped = (force * falloff * 0.85).min(4.5 * mass.max(0.05));
            // (its spin bounded, `knockSpin`: the push at its box's corner, far from a thin limb's axis)
            let d = obj.volume.dims;
            let half = DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005;
            knocks.push((h, closest, dir * capped, obj.position + obj.rotation * half, half.length(), obj.soft.is_some().then_some(id)));
        }
        let spin = self.physics.knock_spin;
        for (h, at, j, mid, half, soft) in knocks {
            self.physics.apply_impulse_spun(h, at, j, spin, mid, half);
            if let Some(oid) = soft {
                self.kick_soft(oid, at, j);
            }
        }


        if self.water_input.water_blasts.len() < 32 {
            self.water_input.water_blasts.push([center.x, center.y, center.z, radius_m]);
        }
        if self.water_input.disturb_on {
            self.disturb_water(
                center.x,
                center.z,
                (radius_m * 2.2).clamp(1.2, 5.5),
                (radius_m * 1.5).clamp(1.2, 4.5),
            );
        }

        self.stats.last_blast_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.total_blasts += 1;
        report
    }

    /// Run `StructureNet` stability wave + `detached_islands` on damaged static objects.
    pub(crate) fn evaluate_damaged_structures(&mut self, damaged: &[(ObjectId, Vec<IVec3>)]) {
        let rules = self.structure_settings.rules(&self.palette);
        let wave_cells = self.structure_settings.wave;
        let mut waves = Vec::new();
        let mut to_spawn_rigid: Vec<(String, SparseVolume, DVec3, DQuat, ObjectId)> = Vec::new();
        let mut to_spawn_fly: Vec<(String, SparseVolume, DVec3, DQuat, ObjectId)> = Vec::new();

        for (oid, seeds) in damaged {
            let oid = *oid;
            let Some(obj) = self.objects.get_mut(oid) else {
                continue;
            };
            // (a regional object: no island searched through bricks not generated, `regional.rs`)
            if obj.mode != Mode::Static || obj.volume.solid_count == 0 || obj.regional.is_some() {
                continue;
            }
            let origin = obj.position;
            let rot = obj.rotation;
            let name = obj.name.clone();

            // Check structural network collapse first if enabled.
            if let Some(mut net) = obj.structure.take() {
                net.read_volume(obj.volume.as_ref(), &self.density_lut, obj.density_scale);
                let failed = net.solve(&rules);
                if !failed.is_empty() {
                    waves.push((oid, net.build_wave(&failed, wave_cells)));
                }
                obj.structure = Some(net);
            }

            // Detached-island split for floating disconnected pieces.
            if !seeds.is_empty() {
                let res = detached_islands(obj.volume.as_ref(), seeds, |_x, y, _z| y <= 0, 8192);
                if !res.islands.is_empty() {
                    let vol = obj.volume_mut();
                    self.static_objects_dirty = true;
                    for (i, cells) in res.islands.into_iter().enumerate() {
                        if cells.is_empty() {
                            continue;
                        }
                        // (a small piece is rubble, `RUBBLE_VOXELS`: one grain falling and laid as matter where it lands, never an
                        // object of its own: a crown burnt away left thousands)
                        if cells.len() <= RUBBLE_VOXELS && self.granular.grains.len() + 4 >= tp_physics::MAX_GRAINS {
                            // (no room for its grains: gone)
                            for c in &cells {
                                vol.set(c.x, c.y, c.z, 0);
                            }
                            continue;
                        }
                        if cells.len() <= RUBBLE_VOXELS {
                            // (a grain per matter of it: the oracle's keeps each cell's)
                            let mut by: Vec<(u8, DVec3, u32)> = Vec::new();
                            for c in &cells {
                                vol.set(c.x, c.y, c.z, 0);
                                let at = DVec3::new(c.x as f64 + 0.5, c.y as f64 + 0.5, c.z as f64 + 0.5);
                                if let Some(b) = by.iter_mut().find(|b| b.0 == c.m) {
                                    b.1 += at;
                                    b.2 += 1;
                                } else {
                                    by.push((c.m, at, 1));
                                }
                            }
                            for (m, sum, n) in by {
                                let at = origin + rot * (sum / n as f64 * VOXEL_SIZE_M);
                                self.granular.spawn_grain(at, DVec3::ZERO, self.tick, m, n, 0);
                            }
                            continue;
                        }
                        let mut lo = IVec3::splat(i32::MAX);
                        let mut hi = IVec3::splat(i32::MIN);
                        for c in &cells {
                            let p = IVec3::new(c.x, c.y, c.z);
                            lo = lo.min(p);
                            hi = hi.max(p);
                            vol.set(c.x, c.y, c.z, 0);
                        }
                        let dims = hi - lo + IVec3::ONE;
                        let mut ivol = SparseVolume::new(dims);
                        for c in &cells {
                            ivol.set(c.x - lo.x, c.y - lo.y, c.z - lo.z, c.m);
                        }
                        ivol.paint = vol.paint_from(lo);
                        let wp = origin
                            + rot
                                * (DVec3::new(lo.x as f64, lo.y as f64, lo.z as f64)
                                    * VOXEL_SIZE_M);
                        if i < 6 && ivol.solid_count >= 64 {
                            to_spawn_rigid.push((name.clone(), ivol, wp, rot, oid));
                        } else {
                            to_spawn_fly.push((name.clone(), ivol, wp, rot, oid));
                        }
                    }
                }
            }
        }

        let group = self.spawn_group_seq;
        self.spawn_group_seq += 1;
        for (name, volume, at, rot, parent) in to_spawn_rigid {
            if self.fragment_room(at) {
                self.spawn_piece(&name, volume, at, rot, DVec3::ZERO, DVec3::ZERO, parent, group, None);
            } else {
                to_spawn_fly.push((name, volume, at, rot, parent));
            }
        }
        for (name, volume, at, rot, parent) in to_spawn_fly {
            self.spawn_flying_chunk(&name, volume, at, rot, DVec3::new(0.0, -0.5, 0.0), DVec3::ZERO, Some(parent), false);
        }
        // (what its lattice says gives way: broken out over the next steps, solved again once it is)
        for (oid, wave) in waves {
            self.break_wave(oid, wave.mask, wave.center_voxels, wave.radius_voxels);
        }
    }

    /// Execute one deterministic fixed simulation tick (`dt`, normally `1/60 s`).
    pub fn step(&mut self, dt: f64) -> RenderSnapshot {
        // (a mirror of a server's world writes nothing of its own: `mirror.rs`)
        if self.mirror.is_some() {
            self.mirror_step(dt);
            return self.build_render_snapshot();
        }
        let t_step = Instant::now();
        self.tick += 1;
        self.time_s += dt;
        // (the dust and steam of the step before, kept with it until the page takes them: `take_effects`; a frame may follow
        // several steps or none)
        let raised = self.tick - 1;
        let dust = coalesce_dust(std::mem::take(&mut self.dust_clouds));
        let steam = self.fire.take_steam();
        if let Some((d, s)) = self.net_effects.as_mut() {
            d.extend(dust.iter().map(|e| (*e, raised)));
            s.extend(steam.chunks_exact(3).map(|p| (Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32), raised)));
        }
        self.dust_queue.extend(dust.into_iter().map(|e| (e, raised)));
        self.steam_queue.extend(steam.chunks_exact(3).map(|p| (Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32), raised)));
        if self.dust_queue.len() > 256 {
            let extra = self.dust_queue.len() - 256;
            self.dust_queue.drain(0..extra);
        }
        if self.steam_queue.len() > 512 {
            let extra = self.steam_queue.len() - 512;
            self.steam_queue.drain(0..extra);
        }

        // 0. Floating-origin recenter (64 m steps at > 512 m drift — Invariant #1).
        self.physics.recenter_origin(self.focus);

        // (the weather's flashes on the ground, `stepWeather`: blasts as the commands', before the static matter is read again)
        self.step_weather();

        // (what is being broken, its pieces put in the world: `fractures.rs`)
        self.step_fractures();

        // 2. Stream nearby level-0 terrain columns (with shallow vehicle/walker columns, timed unloading,
        //    and solver `farSince` dormancy), advance spread blasts, & refresh `StaticMatter`.
        let t_stream = Instant::now();
        self.terrain.clock_ms = (self.tick as f64) * (1000.0 / 60.0);
        let points: Vec<DVec3> = if self.focus_points.is_empty() {
            vec![self.focus]
        } else {
            self.focus_points.clone()
        };
        let (pins, rides, under) = self.stream_pins();
        let ahead = self.columns_ahead();
        let now = self.tick;
        self.columns_wanted.retain(|_, until| *until > now);
        let wanted = &self.columns_wanted;
        let loads: FxHashSet<(i32, i32)> = if rides.is_empty() && wanted.is_empty() && ahead.is_empty() {
            pins.clone()
        } else {
            pins.iter().chain(rides.iter()).chain(wanted.keys()).chain(ahead.iter()).copied().collect()
        };
        let rides_only: FxHashSet<(i32, i32)> =
            rides.iter().copied().filter(|k| !pins.contains(k) && !wanted.contains_key(k) && !ahead.contains(k)).collect();
        self.terrain.update_stream(
            &points,
            &loads,
            (!rides_only.is_empty()).then_some(&rides_only),
            (!under.is_empty()).then_some(&under),
            self.tick,
            8,
        );
        self.follow_growth();
        self.terrain.update_physics_region(&points, &pins, self.tick);
        for finished in self.terrain.step_blasts(4.0) {
            for (key, [lx, ly, lz]) in finished.surface {
                if let Some(col) = self.terrain.columns.get(&key) {
                    let bx = col.cx * crate::terrain_stream::COL_SIDE;
                    let by = col.y_min_cm;
                    let bz = col.cz * crate::terrain_stream::COL_SIDE;
                    self.terrain_taken.cells.push(IVec3::new(bx + lx, by + ly, bz + lz));
                }
            }
        }
        self.queue_water_columns();
        let t_scatter = Instant::now();
        self.integrate_columns(false);
        self.stats.scatter_ms = t_scatter.elapsed().as_secs_f64() * 1000.0;
        // (the regional objects' edits noted, their bricks given back away from the focus, made around the bodies awake)
        self.step_regional();
        let t_statics = Instant::now();
        self.refresh_statics();
        self.stats.stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
        self.stats.statics_ms = t_statics.elapsed().as_secs_f64() * 1000.0;

        // 3. The fire (`fire.ts`), reading the weather's rain and wind.
        self.step_fire();
        self.fire_islands();
        // (an actor's part cut since the last step: what no longer holds to its bone's head falls, `actor_parts.rs`; before the resting
        // objects' pass, which takes every object's removed cells)
        self.split_actor_parts();
        // (the resting objects cut since the last step: what no longer stands on their support falls, `splitDisconnected`)
        self.split_cut_objects();
        // (the terrain cut off by the edits since the last step falls: `splitDisconnected` on the terrain's columns)
        self.terrain_islands();
        // (what rests where matter was taken falls if nothing holds it any more)
        if !self.support_regions.is_empty() {
            let regions = std::mem::take(&mut self.support_regions);
            self.check_supports(regions);
        }

        // 4. Kinematic machines (`kinematics.ts`).
        if !self.machines.drives.is_empty() || !self.machines.rigid.is_empty() {
            let mut parent_poses: FxHashMap<ObjectId, TransformPose> = FxHashMap::default();
            for (oid, obj) in &self.objects {
                parent_poses.insert(
                    oid,
                    TransformPose {
                        p: obj.position,
                        q: obj.rotation,
                    },
                );
            }
            self.machines.advance(dt, &parent_poses);
            for drv in &self.machines.drives {
                if let Some(obj) = self.objects.get_mut(drv.object) {
                    obj.position = drv.pose.p;
                    obj.rotation = drv.pose.q;
                    if let Some(h) = obj.body {
                        if let Some(rb) = self.physics.bodies.get_mut(h) {
                            let rp = self.physics.origin.world_to_rapier(drv.pose.p);
                            let q = drv.pose.q;
                            rb.set_next_kinematic_position(rapier3d::prelude::Pose::from_parts(
                                rp,
                                rapier3d::prelude::Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32),
                            ));
                        }
                    }
                    // (a moved object: its pose drawn, its revision untouched: a motion never rebuilds a volume)
                }
            }
        }
        // (the joints whose child is a rigid body: built where their bodies are, their motors told, `physics-world.ts:drive`)
        if !self.machines.rigid.is_empty() {
            self.sync_rigid_joints();
            self.drive_rigid_joints(dt);
        }

        self.tell_still_bodies();
        // 5. Actors (animated walkers + active ragdoll joint drives), then the scene's actors made of models.
        self.actors.step(
            dt,
            self.focus,
            &mut self.objects,
            &self.static_matter,
            &self.still_bodies.matter,
            &mut self.physics,
        );
        if !self.model_actors.list.is_empty() || !self.model_actors.dropped.is_empty() {
            // (the actors, the joints of the parts cut since the last step looked at)
            let (tick, focus) = (self.tick, [self.focus]);
            let seats = self.seat_places();
            let waters = self.water_places();
            let mut w = crate::model_actors::ActorWorld {
                objects: &mut self.objects,
                statics: &self.static_matter,
                still: &self.still_bodies.matter,
                physics: &mut self.physics,
                palette: &self.palette,
                seats: &seats,
                waters: &waters,
            };
            self.model_actors.step(dt, tick, &focus, &mut w);
            self.sync_actor_physics(dt);
        }

        // 6. Vehicles: each one's autopilot, wheels on the ground (read in the voxels) and air (`vehicles_world.rs`).
        let chassis_bodies = self.vehicles_before(dt);
        let over_missing = self.wait_for_ground(dt, &chassis_bodies);

        // 7. Dynamic voxel-contact tasks and Rapier step (the grabs' springs with it).
        let mut contact_tasks: Vec<ContactBodyTask> = Vec::new();
        let partners = if self.machines.rigid.is_empty() { FxHashMap::default() } else { self.joint_partners() };
        let mut live_bodies: FxHashSet<RigidBodyHandle> = FxHashSet::default();
        let mut brittle_watch: Vec<(RigidBodyHandle, ObjectId, f64, bool)> = Vec::new();

        // (the blow a body breaks at: its main matter's, `fracture.speed`; a matter without one never breaks so)
        let unknown: Vec<ObjectId> =
            self.objects.iter().filter(|(id, o)| o.mode == Mode::Rigid && o.body.is_some() && !self.main_matters.contains_key(id)).map(|(id, _)| id).collect();
        for id in unknown {
            self.main_matter_of(id);
        }
        for (oid, obj) in &self.objects {
            let Some(h) = obj.body else { continue };
            live_bodies.insert(h);
            let Some((pos, rot, lv, av, sleeping)) = self.physics.body_pose(h) else {
                continue;
            };
            // (one held until its ground is loaded touches nothing)
            if sleeping || self.physics.held_motion(h).is_some() {
                continue;
            }
            if let Some(rb) = self.physics.bodies.get(h) {
                if !rb.is_dynamic() {
                    continue;
                }
                let com = self.physics.origin.rapier_to_world(rb.center_of_mass());
                let skip_terrain = chassis_bodies.contains(&h);
                let mut ignored = FxHashSet::default();
                if let Some(list) = partners.get(&oid) {
                    ignored.extend(list.iter().copied());
                }
                let mut first_placement = self.tick <= 1;
                if let Some(meta) = self.physics.filter_meta.get(&oid) {
                    if meta.is_fragment && self.tick.saturating_sub(meta.born_tick) < 15 {
                        if let Some(pid) = meta.parent_id {
                            ignored.insert(pid);
                        }
                        if self.tick <= meta.born_tick + 1 {
                            first_placement = true;
                        }
                    }
                }
                contact_tasks.push(ContactBodyTask {
                    body: h,
                    primary_object: oid,
                    world_pos: pos,
                    rotation: rot,
                    world_com: com,
                    linvel: lv,
                    angvel: av,
                    mass: rb.mass() as f64,
                    skip_terrain,
                    over_missing: over_missing.contains(&h),
                    first_placement,
                    ignored,
                    breaking_objects: self.struck.now(self.tick),
                });
                let matter = self.main_matters.get(&oid).filter(|_| obj.mode == Mode::Rigid);
                if let Some(f) = matter.and_then(|&m| self.palette.material(m)).and_then(|m| m.fracture.as_ref()) {
                    brittle_watch.push((h, oid, f.speed, false));
                }
            }
        }

        // (buoyancy, phase 18: a rigid body in the water pushed up by the water it displaces at each of its sampled columns, a
        // hull's air counted, and dragged as it moves through it; one impulse and one angular impulse a body: `PhysicsWorld.step`)
        if self.has_water {
            let floating: Vec<(ObjectId, RigidBodyHandle)> = self
                .objects
                .iter()
                .filter(|(_, o)| o.mode == Mode::Rigid)
                .filter_map(|(id, o)| o.body.map(|h| (id, h)))
                .collect();
            for (oid, h) in floating {
                if let Some(points) = self.float_points(oid) {
                    self.physics.apply_buoyancy(h, &points, dt);
                }
            }
        }

        // (a felled tree once tilted past `FELLED_LYING`: its spin damped, or its crown first on the ground and its trunk going on over
        // it, it ended standing on its head)
        self.damp_felled();
        self.damp_rubble();
        // (the soft lattices before the rigid step, on their carriers and the contacts of the last one: `soft_world.rs`)
        self.step_soft_lattices(dt);
        // (velocity/v1's `contacts`: the groups held off at this step)
        if !self.model_actors.velocity_holds.is_empty() {
            self.build_holds();
        }
        let (struck, impacts) = self.physics.step(
            dt,
            self.tick,
            &self.static_matter,
            &self.palette,
            &contact_tasks,
            &live_bodies,
            &chassis_bodies,
            &brittle_watch,
        );
        self.break_struck(struck);
        self.break_by_impacts(&impacts);

        // 8. Sync live rigid-body poses back into `VoxelObject`s; what fell below the world goes (`physics.killY`, 2 m under the
        // lowest static matter: a piece through a hole is removed, a scene's object loses its body; else they fall for ever, never
        // sleep, and the scene slows for good).
        let kill_y = self.kill_y;
        let mut fallen: Vec<ObjectId> = Vec::new();
        for (id, obj) in self.objects.iter_mut() {
            if obj.body.is_some() && matches!(obj.mode, Mode::Rigid | Mode::Debris | Mode::Soft) {
                obj.sync_from_physics(&self.physics);
                if obj.world_aabb().1.y < kill_y {
                    fallen.push(id);
                }
            }
        }
        for id in fallen {
            let fragment = self.objects.get(id).is_some_and(|o| o.fragment);
            if fragment {
                self.remove_object(id);
            } else if let Some(h) = self.objects.get_mut(id).and_then(|o| o.body.take()) {
                self.physics.remove_body(h);
            }
            self.stats.fallen += 1;
        }

        // (the vehicles' ruts pressed and their parts posed, then the characters' footfalls: `vehicles.after`, `footfalls`)
        self.vehicles_after(dt);
        self.press_footfalls(dt);

        // 9. Vehicle crash detection -> Campbell plastic denting + snow/soil ploughing.
        if !self.vehicles.is_empty() {
            let crashes = detect_vehicle_crashes(
                &mut self.vehicles,
                dt,
                self.tick,
                &self.physics.origin,
                &self.physics.bodies,
            );
            for ev in crashes {
                // (what it hit and where from its chassis' contacts, dented there: `crash_world.rs`. The port ploughed a furrow at every
                // crash; the oracle digs a crater at a crash into the ground (crash step 9), nothing at one into an object)
                self.crash_into(&ev);
            }
        }
        // (the first dent queued stepped: `crash_world.rs`)
        self.step_dents();

        // 10. Ballistic flying fracture chunks, granular sand, debris streaks, and soft bodies.
        if !self.flying_chunks.is_empty() {
            let kill_y = self.kill_y;
            let (settled_idxs, _smashes, dust) = step_flying_chunks(
                &mut self.flying_chunks,
                dt,
                self.tick,
                kill_y,
                &self.static_matter,
            );
            // (each the colour of its chunk's matter, `raiseDust(…, o.material)`)
            for (idx, mut ev) in dust {
                let of = self.flying_chunks[idx].object;
                let m = self.main_matter_of(of);
                let paint = self.objects.get(of).and_then(|o| o.volume.paint.as_deref());
                if let Some(c) = self.palette.colour_of(paint, m) {
                    ev.color = c.map(|v| v as f32);
                }
                self.dust_clouds.push(ev);
            }
            for ch in &self.flying_chunks {
                if let Some(obj) = self.objects.get_mut(ch.object) {
                    obj.position = ch.position;
                    obj.rotation = ch.rotation;
                }
            }
            self.settle_chunks(&settled_idxs);
            self.flying_chunks.retain(|c| !c.settled);
        }
        // (a few of the chunks at rest looked at again: one with nothing under it any more falls again)
        self.round_settled();

        // (the grains in flight, those landed laid, and what the edits woke settling: sand slides to its angle of repose, soil and grass
        // crumble, `grain_world.rs`; off with `granular_flow`)
        let t_granular = Instant::now();
        self.step_granular(self.granular_flow);
        self.stats.granular_ms = t_granular.elapsed().as_secs_f64() * 1000.0;
        self.debris.step(self.tick as u32);
        self.step_particle_water(dt);


        // 11. Shallow water & Bingham lava steps (`water-thread.ts:step`: deferred setup, lava & `set_lava`, timed springs,
        // ground traces & command edits, cave probes, rain, water flow & pockets, `set_rock`).
        self.step_water(dt);
        // (lying snow as matter on loaded terrain columns: `stepSnow`, phase 32.4)
        self.step_snow();

        self.note_water_draws();

        // 12. The game's rules after the step (`RulesRunner.step`: their commands applied now, their events with the next state).
        self.rules_step();
        self.model_actors.step_hits.clear();

        // 13. Publish lock-free RenderSnapshot and update telemetry stats.
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        self.stats = WorldStats {
            tick: self.tick,
            time_s: self.time_s,
            step_ms,
            stream_ms: self.stats.stream_ms,
            scatter_ms: self.stats.scatter_ms,
            statics_ms: self.stats.statics_ms,
            physics: self.physics.stats,
            object_count: self.objects.len(),
            column_count: self.terrain.columns.len(),
            actor_count: self.actors.list.len(),
            vehicle_count: self.vehicles.len(),
            grain_count: self.granular.grains.len(),
            flying_chunks: self.flying_chunks.len(),
            burning_bricks: self.fire.len(),
            water_active_tiles: self.water_counts().0,
            water_total_tiles: self.water_counts().1,
            dust_clouds: self.dust_clouds.len(),
            last_blast_ms: self.stats.last_blast_ms,
            granular_ms: self.stats.granular_ms,
            granular_parts: self.stats.granular_parts,
            islands_ms: self.stats.islands_ms,
            islands: self.stats.islands,
            cuts_ms: self.stats.cuts_ms,
            cuts_parts: self.stats.cuts_parts,
            cuts_ahead: self.stats.cuts_ahead,
            total_blasts: self.stats.total_blasts,
            fallen: self.stats.fallen,
            waiting: self.ground_waits.iter().filter(|w| w.held).count(),
        };

        self.build_render_snapshot()
    }

    /// The terrain's bricks written since the renderer last took them (dug, built, blasted, pressed): its tree draws them.
    pub fn take_terrain_edits(&mut self) -> Vec<([i32; 3], tp_voxel::NodeContent)> {
        self.terrain.take_render_edits()
    }

    /// The ground of the cells of side `cell` (m, from the world's origin) over the bricks of the terrain `edits` gave
    /// ([`Self::take_terrain_edits`]): the top of the loaded column at each cell's centre and its entry
    /// ([`TerrainStream::column_surface`]), for what the page draws on the ground (the grass blades' height map).
    pub fn ground_over(&self, edits: &[([i32; 3], tp_voxel::NodeContent)], cell: f64) -> Vec<((i64, i64), Option<(f32, u8)>)> {
        let o = self.terrain.origin;
        let mut cells: FxHashSet<(i64, i64)> = FxHashSet::default();
        for (b, _) in edits {
            let (x0, z0) = (o.x + b[0] as f64 * 0.16, o.z + b[2] as f64 * 0.16);
            for ix in (x0 / cell).floor() as i64..=((x0 + 0.16) / cell).floor() as i64 {
                for iz in (z0 / cell).floor() as i64..=((z0 + 0.16) / cell).floor() as i64 {
                    cells.insert((ix, iz));
                }
            }
        }
        let mut out: Vec<_> = cells
            .into_iter()
            .map(|(ix, iz)| {
                let g = self.terrain.column_surface((ix as f64 + 0.5) * cell, (iz as f64 + 0.5) * cell);
                ((ix, iz), g.map(|(h, m)| (h as f32, m)))
            })
            .collect();
        out.sort_unstable_by_key(|c| c.0);
        out
    }

    /// The dust clouds and steam puffs raised since the last call, each with the time it was raised (s, the simulation's clock):
    /// the page ages them from it (`dustQueue`, session 98: a page that took them late drew them as raised then).
    pub fn take_effects(&mut self) -> (Vec<(DustCloudEvent, f64)>, Vec<(Vec3, f64)>) {
        let now = self.tick;
        let at = |t: u64| t as f64 * FIXED_DT;
        let mut dust: Vec<(DustCloudEvent, f64)> = self.dust_queue.drain(..).map(|(e, t)| (e, at(t))).collect();
        dust.extend(coalesce_dust(std::mem::take(&mut self.dust_clouds)).into_iter().map(|e| (e, at(now))));
        let mut steam: Vec<(Vec3, f64)> = self.steam_queue.drain(..).map(|(p, t)| (p, at(t))).collect();
        let left = self.fire.take_steam();
        steam.extend(left.chunks_exact(3).map(|p| (Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32), at(now))));
        (dust, steam)
    }

    /// The burning bricks as the page draws their flames and smoke (`world.fires`): x, y, z, heat each.
    pub fn fire_records(&self) -> Vec<f32> {
        if let Some(m) = &self.mirror {
            return m.fires.clone();
        }
        let mut out = Vec::new();
        for e in self.fire.emitters() {
            out.extend_from_slice(&[e.position.x, e.position.y, e.position.z, e.heat]);
        }
        out
    }

    /// What the page draws as particles (`setParticles`): the debris' segments, then the grains in flight, 12 floats each.
    pub fn particle_segments(&self) -> Vec<f32> {
        if let Some(m) = &self.mirror {
            return m.particles.clone();
        }
        let mut out = self.debris.pack_segments();
        self.granular.pack_segments(&mut out);
        out
    }

    fn build_render_snapshot(&mut self) -> RenderSnapshot {
        self.tint_thrown();
        let object_poses = self
            .objects
            .values()
            .filter(|o| o.mode != Mode::Static)
            .map(|o| RenderObjectPose {
                id: o.id,
                position: o.position,
                rotation: o.rotation,
                revision: o.revision,
            })
            .collect();
        let dirty_columns: Vec<(i32, i32)> = self.terrain.dirty_columns.drain().collect();
        let water_tiles = self
            .water_drawn
            .iter()
            .copied()
            .filter_map(|(tx, tz)| {
                let t = self.water.tiles.get(&(tx, tz))?;
                let cell = self.water.config.cell;
                let mut gm = [0.0f32; 256];
                let mut dm = [0.0f32; 256];
                for i in 0..256 {
                    gm[i] = (self.water.origin.y + t.ground[i] * cell) as f32;
                    dm[i] = (t.depth[i] * cell) as f32;
                }
                Some(tp_physics::WaterTileSnapshot {
                    tx,
                    tz,
                    ground_m: gm,
                    depth_m: dm,
                    flowing: t.flowing,
                    basin: t.basin,
                })
            })
            .collect();

        RenderSnapshot {
            tick: self.tick,
            time_s: self.time_s,
            floating_origin: self.physics.origin.origin,
            object_poses,
            dirty_columns,
            flame_emitters: self.fire.emitters(),
            dust_clouds: self.dust_clouds.clone(),
            water_tiles,
            debris_segments: self.particle_segments(),
            steam_events: self.fire.steam.chunks_exact(3).map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)).collect(),
        }
    }
}

#[cfg(test)]
#[path = "removal_probe.rs"]
mod removal_probe;

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::BrickKey;

    #[test]
    fn transactional_modify_volume_undo_and_redo_preserve_exact_voxels() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        let brick = world.palette.material_index("brick").unwrap();

        let mut wall = SparseVolume::new(IVec3::new(32, 32, 16));
        for by in 0..2u32 {
            for bx in 0..2u32 {
                wall.set_uniform(BrickKey::new(bx, by, 0), brick);
            }
        }
        let initial_solids = wall.solid_count;
        let oid = world.add_object("wall", Mode::Static, wall, DVec3::ZERO, DQuat::IDENTITY);
        world.refresh_statics();

        let out = world.apply_command(Command::ModifyVolume {
            shape: ModifyShape::Sphere {
                center: [0.16, 0.16, 0.08],
                radius_m: 0.10,
            },
            op: ModifyOp::Remove,
            material: 0,
            only_materials: None,
            undo: UndoMode::Strict,
            targets: None,
        });
        let carved = match out {
            CommandOutcome::Modify(r) => r.cells_changed,
            other => panic!("expected Modify outcome, got {other:?}"),
        };
        assert!(carved > 100);
        assert_eq!(world.objects[oid].volume.solid_count, initial_solids - carved);

        assert!(matches!(
            world.apply_command(Command::Undo { mode: UndoMode::Strict }),
            CommandOutcome::Undone(_)
        ));
        assert_eq!(world.objects[oid].volume.solid_count, initial_solids);

        assert!(matches!(
            world.apply_command(Command::Redo),
            CommandOutcome::Redone(_)
        ));
        assert_eq!(world.objects[oid].volume.solid_count, initial_solids - carved);
    }

    /// Matter hardened at the top of a column does not make it taller: only what is added in the air does.
    #[test]
    fn matter_replaced_grows_no_column_upwards() {
        // (a scene's ground: the columns of a world without one have one height for good)
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut w = VoxelWorld::from_loaded_scene(&tp_scene::load_scene("test-materials", &tp_scene::FsAssetSource::new(scenes)).unwrap());
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let y = w.terrain.ground_height_m(0.3, 0.3);
        let tall = |w: &VoxelWorld| w.terrain.columns[&w.terrain.col_coords(0.3, 0.3)].volume.dims.y;
        let was = tall(&w);
        let top = w.terrain.columns[&w.terrain.col_coords(0.3, 0.3)].world_origin().y + f64::from(was) * VOXEL_SIZE_M;
        let stone = w.palette.material_index("limestone").unwrap();
        let mut write = |op| match w.apply_command(Command::ModifyVolume {
            shape: ModifyShape::Box { min: [0.2, y - 0.1, 0.2], max: [0.4, top + 0.5, 0.4] },
            op,
            material: stone,
            only_materials: None,
            undo: UndoMode::None,
            targets: None,
        }) {
            CommandOutcome::Modify(r) => (r.cells_changed, tall(&w)),
            other => panic!("{other:?}"),
        };
        let (replaced, then) = write(ModifyOp::Replace);
        assert!(replaced > 1000 && then == was, "{replaced} cells replaced, the column {was} cells tall, then {then}");
        let (added, then) = write(ModifyOp::Add);
        assert!(added > 1000 && then > was, "{added} cells added, the column {was} cells tall, then {then}");
    }

    /// A small cut across a corner of four columns or more is made on the thread that asks for it, a large one on several.
    #[test]
    fn a_small_cut_over_many_columns_is_not_shared() {
        let mut w = VoxelWorld::new_empty(Palette::new());
        w.terrain.active_radius_cols = 4;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let keys: Vec<(i32, i32)> = (-2..2).flat_map(|x| (-2..2).map(move |z| (x, z))).collect();
        w.terrain.ensure_columns(&keys, 0);
        // (and which of them other threads made)
        let mut on = |cells: f64| -> (Vec<(i32, i32)>, usize) {
            let made = w.terrain.each_column(&keys, cells, |c| ((c.cx, c.cz), std::thread::current().id()));
            (made.iter().map(|m| m.0).collect(), made.iter().filter(|m| m.1 != std::thread::current().id()).count())
        };
        assert_eq!(on(47_000.0), (keys.clone(), 0));
        // (by as many as are free: none, when they have other work)
        assert_eq!(on(5e6).0, keys);
    }

    #[test]
    fn explosion_fractures_brick_wall_spawns_fragments_and_steps_cleanly() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        let brick = world.palette.material_index("brick").unwrap();
        let mut wall = SparseVolume::new(IVec3::new(64, 64, 16));
        for by in 0..4u32 {
            for bx in 0..4u32 {
                wall.set_uniform(BrickKey::new(bx, by, 0), brick);
            }
        }
        let oid = world.add_object("brick_wall", Mode::Static, wall, DVec3::ZERO, DQuat::IDENTITY);
        world.enable_structure(oid);
        world.refresh_statics();

        let report = match world.apply_command(Command::Explode {
            center: DVec3::new(0.32, 0.32, 0.08),
            radius_m: 0.28,
            force: 800.0,
            ignite: false,
            seed: 42,
        }) {
            CommandOutcome::Explode(r) => r,
            other => panic!("expected Explode, got {other:?}"),
        };
        assert!(report.fractured_objects >= 1);

        for _ in 0..60 {
            let snap = world.step(FIXED_DT);
            assert!(snap.floating_origin.is_finite());
        }
        let made = world.fractures.stats;
        assert!(made.bodies + made.chunks >= 1, "{made:?}");
        assert_eq!(world.stats.tick, 60);
    }

    #[test]
    fn humanoid_actor_walks_ragdolls_severs_limb_and_revives() {
        let mut world = VoxelWorld::new_empty(Palette::new());
        world.terrain.stream_around(DVec3::ZERO, 0, 16);
        world.refresh_statics();

        let aid = world.spawn_humanoid(DVec3::new(0.0, 0.05, 0.0), 0.0);
        if let Some(a) = world.actors.get_mut(aid) {
            a.walk_dir = [1.0, 0.0];
        }
        for _ in 0..20 {
            world.step(FIXED_DT);
        }
        let walked_x = world.actors.get(aid).unwrap().character.state.position.x;
        assert!(walked_x > 0.2, "actor should walk along +X, got {walked_x}");

        assert!(matches!(
            world.apply_command(Command::ActorRagdoll {
                actor_id: aid,
                active: true,
                impulse: Some(DVec3::new(2.0, 1.5, 0.0)),
            }),
            CommandOutcome::Ok
        ));
        for _ in 0..30 {
            world.step(FIXED_DT);
        }
        assert!(world.actors.sever_part(
            aid,
            4,
            DVec3::new(3.0, 2.0, 0.0),
            &mut world.objects,
            &mut world.physics,
            &world.palette
        ));
        for _ in 0..15 {
            world.step(FIXED_DT);
        }
        assert!(matches!(
            world.apply_command(Command::ActorRevive { actor_id: aid }),
            CommandOutcome::Ok
        ));
    }
}

/// A body's sampled columns for its buoyancy (`floatShapes`): x, bottom, z, top in local voxels, 4 numbers each, the area each
/// stands for (m²), and the volume's revision they were read at.
struct FloatShape {
    revision: u64,
    samples: Vec<f64>,
    area: f64,
}

/// A body's columns, one in `s` along x and z (256 at most), each from its lowest matter to the body's top (`floatPoints`): each
/// brick column's highest and lowest occupied layers first, its voxel columns searched from there (climbing every voxel column
/// cell by cell, a sailboat's first step took 163 ms in the oracle).
fn float_shape(v: &SparseVolume) -> FloatShape {
    let (nx, ny, nz) = (v.dims.x.max(0), v.dims.y.max(0), v.dims.z.max(0));
    let s = (((nx as f64 * nz as f64) / 256.0).sqrt().ceil() as i32).max(2);
    let (bnx, bnz, layers) = ((nx + 15) / 16, (nz + 15) / 16, (ny + 15) / 16);
    let mut high = vec![-1i32; (bnx * bnz) as usize];
    let mut low = vec![-1i32; (bnx * bnz) as usize];
    for bz in 0..bnz {
        for bx in 0..bnx {
            let i = (bx + bnx * bz) as usize;
            for by in (0..layers).rev() {
                if v.has_brick(tp_voxel::BrickKey::new(bx as u32, by as u32, bz as u32)) {
                    high[i] = by;
                    break;
                }
            }
            for by in 0..layers {
                if v.has_brick(tp_voxel::BrickKey::new(bx as u32, by as u32, bz as u32)) {
                    low[i] = by;
                    break;
                }
            }
        }
    }
    // (the top: only in the brick columns reaching the highest layer, any other one ends below that layer)
    let highest = high.iter().copied().max().unwrap_or(-1);
    let mut top = 0;
    for x in 0..nx {
        for z in 0..nz {
            if high[((x >> 4) + bnx * (z >> 4)) as usize] == highest {
                top = top.max(v.column_top(x, z, Some(highest)));
            }
        }
    }
    let mut samples = Vec::new();
    let mut x = 0;
    while x < nx {
        let mut z = 0;
        while z < nz {
            let mut bottom = i32::MAX;
            for a in 0..s.min(nx - x) {
                for b in 0..s.min(nz - z) {
                    let l = low[(((x + a) >> 4) + bnx * ((z + b) >> 4)) as usize];
                    if l < 0 {
                        continue;
                    }
                    let y = v.column_bottom(x + a, z + b, l, i32::MAX);
                    if y >= 0 {
                        bottom = bottom.min(y);
                    }
                }
            }
            if bottom < top {
                samples.extend_from_slice(&[x as f64 + s as f64 / 2.0, bottom as f64, z as f64 + s as f64 / 2.0, top as f64]);
            }
            z += s;
        }
        x += s;
    }
    FloatShape { revision: v.revision, samples, area: (s as f64 * 0.01) * (s as f64 * 0.01) }
}

#[cfg(test)]
mod pace_tests {
    use super::StepPace;

    /// Slow frames owe the world one frame of steps at most: once they are over it goes on at its own pace.
    #[test]
    fn slow_frames_do_not_pile_steps_up() {
        let mut pace = StepPace::default();
        for _ in 0..60 {
            assert!(pace.advance(0.2) <= 4);
        }
        let after: usize = (0..60).map(|_| pace.advance(1.0 / 60.0)).sum();
        assert!((60..=65).contains(&after), "{after} steps in a second");
        pace.most_steps = 2;
        assert!((0..20).all(|_| pace.advance(0.1) == 2));
    }
}
