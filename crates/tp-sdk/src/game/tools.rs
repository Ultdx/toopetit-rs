//! A player's tools (the editor's and the demo's): each used along an aim ([`Aim`]: from the eye along the view, so far), through the
//! world's commands: dig, build, blast, shoot, slice, set alight, pour water, put a torch down; undo and redo; a hotbar of nine. A dig's and
//! a blast's size is the player's, within limits ([`DIG_RADIUS`], [`BLAST_RADIUS`]).

use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld, WorldHitTarget, WorldRayHit};

use super::events::GameEvent;
use super::torches::{TorchLook, place_torch};

/// The sizes a tool takes (a radius, m): the least, the most, the one it starts with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Size {
    pub least: f64,
    pub most: f64,
    pub default: f64,
}

impl Size {
    /// `r` within the limits.
    pub fn clamp(&self, r: f64) -> f64 {
        r.clamp(self.least, self.most)
    }

    /// The limits, for a slider.
    pub fn range(&self) -> std::ops::RangeInclusive<f64> {
        self.least..=self.most
    }
}

/// A dig's radius: from fine work (5 cm) to a hole 1.5 m across. The most keeps the frame that follows near 100 ms (`tp-app`, `caves`'s
/// flat ground: 0.75 m, 860 000 cells in 43 ms, the longest frame 98 ms; 1 m 175 ms, 1.5 m 510 ms: the cost goes with the cells taken).
pub const DIG_RADIUS: Size = Size { least: 0.05, most: 0.75, default: 0.28 };
/// A blast's radius: from a small charge to a crater 3 m across. The most keeps the frame that follows near 100 ms (`tp-app`'s blast of
/// force 1600: 1.5 m, 47 to 52 ms in the world, the longest frame 85 to 100 ms in `caves`, 92 ms on `fortress`'s wall; 2 m 150 to 260 ms,
/// 3 m 330 to 590 ms, 4 m over a second).
pub const BLAST_RADIUS: Size = Size { least: 0.1, most: 1.5, default: 0.65 };

/// What a tool is, with its settings (m, the engine's force units).
#[derive(Debug, Clone, PartialEq)]
pub enum Tool {
    /// The matter of a ball taken away; its radius within [`DIG_RADIUS`].
    Dig { radius: f64 },
    /// Matter `material` (a palette entry's id) added in a ball against the surface aimed at.
    Build { material: String, radius: f64 },
    /// A blast: a crater, what is near broken and thrown; its radius within [`BLAST_RADIUS`].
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

    /// The limits of its size, for the tools whose size a player sets (dig, blast).
    pub fn size_limits(&self) -> Option<Size> {
        match self {
            Tool::Dig { .. } => Some(DIG_RADIUS),
            Tool::Explode { .. } => Some(BLAST_RADIUS),
            _ => None,
        }
    }

    /// Its size (a radius, m), for the tools whose size a player sets.
    pub fn size(&self) -> Option<f64> {
        match self {
            Tool::Dig { radius } | Tool::Explode { radius, .. } => Some(*radius),
            _ => None,
        }
    }

    /// Its size set to `r` m, within its limits: the size it took (`None`: a tool without one).
    pub fn set_size(&mut self, r: f64) -> Option<f64> {
        let r = self.size_limits()?.clamp(r);
        match self {
            Tool::Dig { radius } | Tool::Explode { radius, .. } => *radius = r,
            _ => return None,
        }
        Some(r)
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
    /// Sent to the server (a client's: what it did comes with the server's states).
    Sent,
}

/// A tool used along an aim; `seed` numbers its blasts (each a different crater). A dig's and a blast's radius are held within their limits.
pub fn use_tool(world: &mut VoxelWorld, tool: &Tool, aim: &Aim, seed: u32) -> ToolOutcome {
    let dir = aim.dir.normalize_or_zero();
    // (what cuts, burns or puts out takes the plants one goes through; what is put down goes behind them, and a shot)
    let whole = matches!(tool, Tool::Dig { .. } | Tool::Explode { .. } | Tool::Slice | Tool::Ignite { .. } | Tool::Water { .. });
    let hit = if whole { world.reach_whole(aim.from, dir, aim.reach, &[]) } else { world.reach(aim.from, dir, aim.reach) };
    let Some(hit) = hit else { return ToolOutcome::Nothing };
    let refused = |o: CommandOutcome| match o {
        CommandOutcome::Refused(why) => ToolOutcome::Refused(why),
        CommandOutcome::Sent => ToolOutcome::Sent,
        _ => ToolOutcome::Nothing,
    };
    match tool {
        Tool::Dig { radius } => match world.apply_command(Command::Dig { center: hit.point, radius_m: DIG_RADIUS.clamp(*radius), material: None }) {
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
            let radius_m = BLAST_RADIUS.clamp(*radius);
            match world.apply_command(Command::Explode { center: hit.point, radius_m, force: *force, ignite: false, seed }) {
                CommandOutcome::Explode(r) => ToolOutcome::Blast(GameEvent::Blast {
                    point: r.center,
                    radius: r.radius_m,
                    cells: r.terrain_cells_removed + r.object_cells_removed,
                    broken: r.fractured_objects,
                }),
                // (a client's: its flash and its shake at once, the crater with the server's state)
                CommandOutcome::Sent => ToolOutcome::Blast(GameEvent::Blast { point: hit.point, radius: radius_m, cells: 0, broken: 0 }),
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
            world.apply_command(Command::Douse { center: hit.point, radius_m: 1.5 });
            world.apply_command(Command::WaterPour { wx: hit.point.x, wz: hit.point.z, volume_m3: litres / 1000.0 });
            ToolOutcome::Poured
        }
        Tool::Torch(look) if world.is_mirror() => match super::torches::torch_request(world, &hit, look) {
            Some(r) => {
                world.apply_command(Command::Place(Box::new(r)));
                ToolOutcome::Sent
            }
            None => ToolOutcome::Refused("Torches stand on floors or hang on walls".into()),
        },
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
        CommandOutcome::Sent => Ok(0),
        CommandOutcome::Refused(why) => Err(why),
        _ => Err("Nothing to undo".into()),
    }
}

/// The last change undone made again.
pub fn redo(world: &mut VoxelWorld) -> Result<u64, String> {
    match world.apply_command(Command::Redo) {
        CommandOutcome::Redone(id) => Ok(id),
        CommandOutcome::Sent => Ok(0),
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
                Tool::Dig { radius: DIG_RADIUS.default },
                Tool::Build { material: "stone".into(), radius: 0.25 },
                Tool::Explode { radius: BLAST_RADIUS.default, force: 1600.0 },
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

    /// The held tool's size times `factor`, within its limits: the size it took (`None`: a tool without one).
    pub fn scale_size(&mut self, factor: f64) -> Option<f64> {
        let tool = self.slots.get_mut(self.held)?;
        let r = tool.size()?;
        tool.set_size(r * factor)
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
