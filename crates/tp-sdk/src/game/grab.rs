//! Grab and throw ([`Grab`]): a body taken by the point the aim meets, held along the aim by the physics' spring (`GrabStart`,
//! `GrabMove`), let go, or thrown (a push of its mass times the speed asked).

use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{Command, CommandOutcome, VoxelWorld, WorldHitTarget};

use super::tools::Aim;

/// The pull of a grab (N): enough for a crate or a log, not a car.
pub const GRAB_FORCE: f64 = 900.0;

/// A body held.
#[derive(Debug, Clone, PartialEq)]
pub struct Grab {
    pub object: ObjectId,
    /// How far along the aim it is held (m): where it was taken.
    pub distance: f64,
}

/// The body the aim meets taken by that point (a body: a felled tree, a crate, a limp character's part; not the terrain nor a static
/// object).
pub fn grab(world: &mut VoxelWorld, aim: &Aim) -> Result<Grab, String> {
    let hit = world.raycast(aim.from, aim.dir.normalize_or_zero(), aim.reach).ok_or("Nothing within reach")?;
    let WorldHitTarget::DynamicBody(object) = hit.target else { return Err("Only a loose body can be taken".into()) };
    let o = world.objects.get(object).ok_or("Nothing there")?;
    // (the anchor in the body's own frame: its translation is the object's corner)
    let local_point = o.rotation.inverse() * (hit.point - o.position);
    match world.apply_command(Command::GrabStart { object, local_point, target: hit.point, max_force: GRAB_FORCE }) {
        CommandOutcome::Refused(why) => Err(why),
        _ => Ok(Grab { object, distance: hit.distance_m.max(0.5) }),
    }
}

impl Grab {
    /// Before each step: held `distance` m along the aim (the aim's reach unread).
    pub fn hold(&self, world: &mut VoxelWorld, aim: &Aim) {
        world.apply_command(Command::GrabMove { target: aim.from + aim.dir.normalize_or_zero() * self.distance });
    }

    /// Let go, thrown along `dir` at `speed` m/s (0: dropped).
    pub fn release(self, world: &mut VoxelWorld, dir: DVec3, speed: f64) {
        world.apply_command(Command::GrabRelease);
        if speed > 0.0 {
            if let Some(mass) = world.objects.get(self.object).map(|o| o.mass) {
                let impulse: DVec3 = dir.normalize_or_zero() * mass * speed;
                world.apply_command(Command::Push { object: self.object, impulse, point: None });
            }
        }
    }
}
