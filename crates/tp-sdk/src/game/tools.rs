//! A player's tools (the editor's and the demo's): each used along an aim ([`Aim`]: from the eye along the view, so far), through the
//! world's commands: dig, build, blast, shoot, slice, set alight, pour water, put a torch down; undo and redo; a hotbar of nine.

use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld, WorldHitTarget, WorldRayHit};

use super::events::GameEvent;
use super::torches::{TorchLook, place_torch};

/// What a tool is, with its settings (m, the engine's force units).
#[derive(Debug, Clone, PartialEq)]
pub enum Tool {
    Dig { radius: f64 },
    /// Matter `material` (a palette entry's id) added in a ball against the surface aimed at.
    Build { material: String, radius: f64 },
    Explode { radius: f64, force: f64 },
    /// A shot's hit: the matter of a small ball taken as its hardness allows, the body pushed.
    Shoot { radius: f64, energy: f64, impulse: f64 },
    /// What the aim meets cut along the view's vertical plane.
    Slice,
    Ignite { radius: f64 },
    Water { litres: f64 },
    Torch(TorchLook),
}

impl Tool {
    /// The tool's name, for a HUD.
    pub fn name(&self) -> &'static str {
        match self {
            Tool::Dig { .. } => "Dig",
            Tool::Build { .. } => "Build",
            Tool::Explode { .. } => "Explode",
            Tool::Shoot { .. } => "Shoot",
            Tool::Slice => "Slice",
            Tool::Ignite { .. } => "Fire",
            Tool::Water { .. } => "Water",
            Tool::Torch(_) => "Torch",
        }
    }
}

/// Where a tool is aimed: from `from` along `dir` (a unit vector), at most `reach` m.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aim {
    pub from: DVec3,
    pub dir: DVec3,
    pub reach: f64,
}

/// What a use did.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolOutcome {
    /// The aim met nothing within reach.
    Nothing,
    /// Cells changed (dug, built, shot).
    Changed(u64),
    /// A blast (its event for the game's [`super::events::EventPump`]).
    Blast(GameEvent),
    /// An object cut into pieces.
    Sliced(usize),
    Lit,
    Poured,
    Torch(ObjectId),
    Refused(String),
}

/// A tool used along an aim; `seed` numbers its blasts (each a different crater).
pub fn use_tool(world: &mut VoxelWorld, tool: &Tool, aim: &Aim, seed: u32) -> ToolOutcome {
    let dir = aim.dir.normalize_or_zero();
    let Some(hit) = world.reach(aim.from, dir, aim.reach) else { return ToolOutcome::Nothing };
    let refused = |o: CommandOutcome| match o {
        CommandOutcome::Refused(why) => ToolOutcome::Refused(why),
        _ => ToolOutcome::Nothing,
    };
    match tool {
        Tool::Dig { radius } => match world.apply_command(Command::Dig { center: hit.point, radius_m: *radius, material: None }) {
            CommandOutcome::Modify(r) => ToolOutcome::Changed(r.cells_changed),
            o => refused(o),
        },
        Tool::Build { material, radius } => {
            let Ok(m) = world.palette.material_index(material.as_str()) else { return ToolOutcome::Refused(format!("Unknown matter {material}")) };
            let c = hit.point + hit.normal.normalize_or_zero() * radius * 0.8;
            let shape = ModifyShape::Sphere { center: c.to_array(), radius_m: *radius };
            match world.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Add, material: m, only_materials: None, undo: UndoMode::Live, targets: None }) {
                CommandOutcome::Modify(r) => ToolOutcome::Changed(r.cells_changed),
                o => refused(o),
            }
        }
        Tool::Explode { radius, force } => {
            match world.apply_command(Command::Explode { center: hit.point, radius_m: *radius, force: *force, ignite: false, seed }) {
                CommandOutcome::Explode(r) => ToolOutcome::Blast(GameEvent::Blast {
                    point: r.center,
                    radius: r.radius_m,
                    cells: r.terrain_cells_removed + r.object_cells_removed,
                    broken: r.fractured_objects,
                }),
                o => refused(o),
            }
        }
        Tool::Shoot { radius, energy, impulse } => {
            let shot = Command::Bullet { point: hit.point, direction: dir, radius_m: *radius, energy: *energy, impulse: *impulse, object: object_of(&hit) };
            match world.apply_command(shot) {
                CommandOutcome::Modify(r) => ToolOutcome::Changed(r.cells_changed),
                _ => ToolOutcome::Changed(0),
            }
        }
        Tool::Slice => {
            let (WorldHitTarget::StaticObject(object) | WorldHitTarget::DynamicBody(object)) = hit.target else {
                return ToolOutcome::Refused("Nothing to slice there".into());
            };
            let normal = dir.cross(DVec3::Y).normalize_or_zero();
            match world.apply_command(Command::Slice { object, point: hit.point, normal, apart_mps: 0.4 }) {
                CommandOutcome::Sliced(r) => ToolOutcome::Sliced(r.pieces.len()),
                o => refused(o),
            }
        }
        Tool::Ignite { radius } => {
            world.apply_command(Command::Ignite { center: hit.point, radius_m: *radius });
            ToolOutcome::Lit
        }
        Tool::Water { litres } => {
            world.apply_command(Command::WaterPour { wx: hit.point.x, wz: hit.point.z, volume_m3: litres / 1000.0 });
            ToolOutcome::Poured
        }
        Tool::Torch(look) => match place_torch(world, &hit, look) {
            Ok(oid) => ToolOutcome::Torch(oid),
            Err(why) => ToolOutcome::Refused(why),
        },
    }
}

/// The object a hit is on (none for the terrain).
fn object_of(hit: &WorldRayHit) -> Option<ObjectId> {
    match hit.target {
        WorldHitTarget::DynamicBody(o) | WorldHitTarget::StaticObject(o) | WorldHitTarget::ActorPart(o) => Some(o),
        WorldHitTarget::Terrain { .. } => None,
    }
}

/// The last change undone (`undo/v1`, live: what moved since is kept): its transaction, or why not.
pub fn undo(world: &mut VoxelWorld) -> Result<u64, String> {
    match world.apply_command(Command::Undo { mode: UndoMode::Live }) {
        CommandOutcome::Undone(id) => Ok(id),
        CommandOutcome::Refused(why) => Err(why),
        _ => Err("Nothing to undo".into()),
    }
}

/// The last change undone made again.
pub fn redo(world: &mut VoxelWorld) -> Result<u64, String> {
    match world.apply_command(Command::Redo) {
        CommandOutcome::Redone(id) => Ok(id),
        CommandOutcome::Refused(why) => Err(why),
        _ => Err("Nothing to redo".into()),
    }
}

/// Nine tools at hand (keys 1 to 9), the one held.
#[derive(Debug, Clone, PartialEq)]
pub struct Hotbar {
    pub slots: Vec<Tool>,
    pub held: usize,
}

impl Default for Hotbar {
    /// The demo's: dig, build stone, blast, shoot, slice, fire, water, a torch.
    fn default() -> Self {
        Self {
            slots: vec![
                Tool::Dig { radius: 0.28 },
                Tool::Build { material: "stone".into(), radius: 0.25 },
                Tool::Explode { radius: 0.65, force: 1600.0 },
                Tool::Shoot { radius: 0.05, energy: 3.4, impulse: 0.73 },
                Tool::Slice,
                Tool::Ignite { radius: 0.5 },
                Tool::Water { litres: 600.0 },
                Tool::Torch(TorchLook::default()),
            ],
            held: 0,
        }
    }
}

impl Hotbar {
    /// The tool held.
    pub fn tool(&self) -> Option<&Tool> {
        self.slots.get(self.held)
    }

    /// Slot `k` (0 for key 1) held, when there is one.
    pub fn hold(&mut self, k: usize) -> bool {
        let there = k < self.slots.len();
        if there {
            self.held = k;
        }
        there
    }
}
