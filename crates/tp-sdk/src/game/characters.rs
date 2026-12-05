//! The world's characters for a game or an editor (model actors: `actor-spawn/v1`, `actor/v1`, `actor-remove/v1`): spawned standing,
//! listed, made limp and stood up again, taken away.

use glam::DVec3;
use serde_json::json;
use tp_world::{Command, CommandOutcome, VoxelWorld};

/// A character of the world: its id, its model, where its feet are, whether it is limp or riding a seat.
#[derive(Debug, Clone, PartialEq)]
pub struct CharacterInfo {
    pub id: String,
    pub model: String,
    pub feet: DVec3,
    pub limp: bool,
    pub riding: bool,
}

/// The world's characters, in their order.
pub fn characters(world: &VoxelWorld) -> Vec<CharacterInfo> {
    world
        .model_actors
        .list
        .iter()
        .map(|a| CharacterInfo {
            id: a.id.clone(),
            model: a.made.get("model").and_then(|m| m.as_str()).unwrap_or_default().to_string(),
            feet: DVec3::from_array(a.p),
            limp: a.ragdoll,
            riding: a.riding.is_some(),
        })
        .collect()
}

/// A character `id` of model `model` standing at `feet`, its front turned to `heading` (degrees: toward (sin, cos)), playing `clip`
/// (its model's first when `None`).
pub fn spawn_character(world: &mut VoxelWorld, id: &str, model: &str, clip: Option<&str>, feet: DVec3, heading: f64) -> Result<(), String> {
    let mut spawn = json!({ "type": "actor-spawn/v1", "id": id, "model": model, "position": [feet.x, feet.y, feet.z], "yaw": heading });
    if let Some(c) = clip {
        spawn["clip"] = json!(c);
    }
    match world.apply_command(Command::ModelActor(spawn)) {
        CommandOutcome::Refused(why) => Err(why),
        _ if world.model_actors.index_of(id).is_some() => Ok(()),
        _ => Err(format!("{id}: not spawned")),
    }
}

/// A character made limp (its ragdoll, pushed by `impulse` N·s), or stood up again where it lies.
pub fn set_limp(world: &mut VoxelWorld, id: &str, limp: bool, impulse: DVec3) -> Result<(), String> {
    let cmd = if limp {
        json!({ "type": "actor/v1", "id": id, "ragdoll": true, "impulse": [impulse.x, impulse.y, impulse.z] })
    } else {
        json!({ "type": "actor/v1", "id": id, "stand": {} })
    };
    match world.apply_command(Command::ModelActor(cmd)) {
        CommandOutcome::Refused(why) => Err(why),
        _ => Ok(()),
    }
}

/// A character taken away (its parts with it): whether it was there.
pub fn remove_character(world: &mut VoxelWorld, id: &str) -> bool {
    let there = world.model_actors.index_of(id).is_some();
    world.apply_command(Command::ModelActor(json!({ "type": "actor-remove/v1", "id": id })));
    there && world.model_actors.index_of(id).is_none()
}
