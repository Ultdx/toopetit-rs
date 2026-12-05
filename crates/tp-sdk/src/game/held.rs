//! A tool in a character's hand ([`HeldTool`], the oracle demo's held tools): an object of the world without a body
//! (`VoxelWorld::add_held_object`), posed after each step where the character's hand is, upright and turned with the character. A held
//! torch lights where it is carried (its light is the object's, drawn where the object is now).

use glam::{DQuat, DVec3, IVec3, Vec3};
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;
use tp_world::{Command, ObjectLight, VoxelWorld};

use super::torches::{TorchLook, torch_prefab};

/// Where the hand grips a torch, in the torch's own metres from its corner: its stick, 6 cm up from its foot.
const TORCH_GRIP: DVec3 = DVec3::new(0.02, 0.06, 0.02);
/// The torch's light, in its own metres: its flame (the placed torch's).
const TORCH_FLAME: Vec3 = Vec3::new(0.02, 0.245, 0.02);

/// A tool held by a character.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldTool {
    pub actor: String,
    pub object: ObjectId,
    /// The holding part, by its rank among the character's parts; the grip in the tool's own metres.
    hand: usize,
    grip: DVec3,
}

/// The part of a character that holds a tool: its right hand (a part named with `hand` and `right`), else its right forearm, else its
/// last part.
fn hand_of(world: &VoxelWorld, actor: &str) -> Option<usize> {
    let a = world.model_actors.list.iter().find(|a| a.id == actor)?;
    let names: Vec<String> = a.data.parts.iter().map(|p| p.name.to_ascii_lowercase()).collect();
    let find = |what: &str| names.iter().position(|n| n.contains(what) && n.contains("right"));
    find("hand").or_else(|| find("forearm")).or_else(|| names.len().checked_sub(1))
}

/// A torch in character `actor`'s right hand, lit (`look`: its light's reach and warmth).
pub fn hold_torch(world: &mut VoxelWorld, actor: &str, look: &TorchLook) -> Result<HeldTool, String> {
    let hand = hand_of(world, actor).ok_or_else(|| format!("{actor}: no such character"))?;
    let prefab = torch_prefab();
    let dims = tp_scene::prefab_size(&prefab).map_err(|e| e.to_string())?;
    let palette = &world.palette;
    let shape = tp_scene::compile_prefab(&prefab, |m| {
        palette.material_index(m).map_err(|e| tp_scene::SceneError::validation(format!("{e}")))
    })
    .map_err(|e| e.to_string())?;
    let volume = SparseVolume::from_generator(IVec3::from_array(dims), &shape, None);
    let oid = world.add_held_object(format!("{actor}/held"), volume, DVec3::ZERO, DQuat::IDENTITY);
    let c = look.color();
    world.objects[oid].lights.push(ObjectLight {
        local_pos: TORCH_FLAME,
        color: Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32),
        intensity: 1.0,
        radius: look.radius_m as f32,
    });
    let held = HeldTool { actor: actor.to_string(), object: oid, hand, grip: TORCH_GRIP };
    held.after_step(world);
    Ok(held)
}

impl HeldTool {
    /// After a step: the tool where its character's hand is now, upright, turned with the character. `false` when the character or the
    /// tool is gone (the caller drops it).
    pub fn after_step(&self, world: &mut VoxelWorld) -> bool {
        let Some(a) = world.model_actors.list.iter().find(|a| a.id == self.actor) else { return false };
        let Some(part) = a.parts.get(self.hand).and_then(|&p| world.objects.get(p)) else { return false };
        if !world.objects.contains_key(self.object) {
            return false;
        }
        let d = part.volume.dims;
        let hand = part.position + part.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005);
        // (an actor's heading turns its front, +z, toward (sin, cos))
        let rotation = DQuat::from_rotation_y(a.yaw.to_radians());
        let position = hand - rotation * self.grip;
        world.apply_command(Command::SetPose { object: self.object, position, rotation });
        true
    }

    /// The tool put away (taken out of the world).
    pub fn put_away(self, world: &mut VoxelWorld) {
        world.remove_object(self.object);
    }
}
