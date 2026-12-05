//! Building into a construction of the player's own (`create-structure/v1`, then `modify-volume/v1` aimed at it alone): blocks on a grid
//! of the construction's own, each put against the face the aim meets, taken away the same way. The construction is an empty regional
//! object made where the first block goes (a cube of [`Construction::SIDE`] m around it); its matter is only what was built.

use glam::{DQuat, DVec3};
use tp_physics::ObjectId;
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

use super::tools::Aim;

/// A construction of the player's.
#[derive(Debug, Clone, PartialEq)]
pub struct Construction {
    pub object: ObjectId,
    /// Its corner (world m) and side (m).
    pub corner: DVec3,
    pub side: f64,
}

impl Construction {
    /// The side of a construction (m): 2 560 cells.
    pub const SIDE: f64 = 25.6;

    /// A construction centred on `around` (its corner on a metre), named `id` (`structure-<n>` when `None`), its nominal matter `material`.
    pub fn new(world: &mut VoxelWorld, id: Option<&str>, around: DVec3, material: &str) -> Result<Self, String> {
        let m = world.palette.material_index(material).map_err(|e| e.to_string())?;
        let corner = (around - DVec3::splat(Self::SIDE * 0.5)).floor();
        let n = (Self::SIDE * 100.0).round() as i32;
        let c = Command::CreateStructure {
            id: id.map(str::to_string),
            name: Some("Construction".into()),
            position: corner,
            rotation: DQuat::IDENTITY,
            dims: [n, n, n],
            material: m,
        };
        match world.apply_command(c) {
            CommandOutcome::Spawned(object) => Ok(Self { object, corner, side: Self::SIDE }),
            CommandOutcome::Refused(why) => Err(why),
            _ => Err("Construction not made".into()),
        }
    }

    /// Whether `p` is inside it.
    pub fn holds(&self, p: DVec3) -> bool {
        (0..3).all(|a| p[a] >= self.corner[a] && p[a] < self.corner[a] + self.side)
    }

    /// The box (world m) of the grid's block of `size` m holding `p`.
    pub fn block_at(&self, p: DVec3, size: f64) -> (DVec3, DVec3) {
        let lo = self.corner + ((p - self.corner) / size).floor() * size;
        (lo, lo + DVec3::splat(size))
    }

    /// A block of `size` m of `material` against the face the aim meets: the cells it changed, or why not (nothing within reach,
    /// outside the construction, an unknown matter).
    pub fn place_block(&self, world: &mut VoxelWorld, aim: &Aim, size: f64, material: &str) -> Result<u64, String> {
        let m = world.palette.material_index(material).map_err(|e| e.to_string())?;
        let hit = world.reach(aim.from, aim.dir.normalize_or_zero(), aim.reach).ok_or("Nothing within reach")?;
        let p = hit.point + hit.normal.normalize_or_zero() * size * 0.5;
        self.change(world, p, size, ModifyOp::Add, m)
    }

    /// The block of `size` m the aim meets taken away (only the construction's: never the terrain).
    pub fn remove_block(&self, world: &mut VoxelWorld, aim: &Aim, size: f64) -> Result<u64, String> {
        let hit = world.reach(aim.from, aim.dir.normalize_or_zero(), aim.reach).ok_or("Nothing within reach")?;
        let p = hit.point - hit.normal.normalize_or_zero() * size * 0.5;
        self.change(world, p, size, ModifyOp::Remove, 0)
    }

    fn change(&self, world: &mut VoxelWorld, p: DVec3, size: f64, op: ModifyOp, material: u8) -> Result<u64, String> {
        if !self.holds(p) {
            return Err("Outside the construction".into());
        }
        let (lo, hi) = self.block_at(p, size);
        let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
        let c = Command::ModifyVolume { shape, op, material, only_materials: None, undo: UndoMode::Live, targets: Some(vec![self.object]) };
        match world.apply_command(c) {
            CommandOutcome::Modify(r) => Ok(r.cells_changed),
            CommandOutcome::Refused(why) => Err(why),
            _ => Ok(0),
        }
    }
}
