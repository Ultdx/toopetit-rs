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

/// The model a game's character takes (`ACTOR_TOOL_MODELS`, in their order): the first the world knows, else the first read from
/// `sources` (each tried in turn, a model's scene by its id) and added to the world. `Some((model, clip, grew))`, `grew` when the
/// world's palette grew with it (the renderer takes it again). The same choice in the same order on a server and its clients: their
/// palettes grow alike (`tp-net`).
pub fn character_model(world: &mut VoxelWorld, sources: &[&dyn tp_scene::AssetSource]) -> Option<(&'static str, &'static str, bool)> {
    if let Some(&(m, clip, _)) = tp_world::ACTOR_TOOL_MODELS.iter().find(|(m, ..)| world.knows_model(m)) {
        return Some((m, clip, false));
    }
    for source in sources {
        for &(m, clip, scene) in tp_world::ACTOR_TOOL_MODELS {
            if let Ok(Some(added)) = tp_scene::models::read_scene_model(scene, m, *source) {
                let grew = matches!(world.add_model(&added), Ok(true));
                return Some((m, clip, grew));
            }
        }
    }
    None
}

/// The characters' models `ids` (a server's, `Welcome::models`) added to the world in their order, each read from the first of
/// `sources` that has it (its scene by `ACTOR_TOOL_MODELS`): whether the palette grew. One no source has is left out (the client's
/// palette then differs from its server's: `NetClient::problem` says so).
pub fn add_models(world: &mut VoxelWorld, ids: &[String], sources: &[&dyn tp_scene::AssetSource]) -> bool {
    let mut grew = false;
    for m in ids {
        let Some(&(_, _, scene)) = tp_world::ACTOR_TOOL_MODELS.iter().find(|(id, ..)| id == m) else { continue };
        if world.knows_model(m) {
            continue;
        }
        for source in sources {
            if let Ok(Some(added)) = tp_scene::models::read_scene_model(scene, m, *source) {
                grew |= matches!(world.add_model(&added), Ok(true));
                break;
            }
        }
    }
    grew
}
