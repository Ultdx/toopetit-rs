//! The models of the Actor tool (`tp_world::ACTOR_TOOL_MODELS`), in whatever scene: nothing is read until the tool is used in a scene that
//! does not declare them; a model is then read once, on a thread of its own (Erika's FBX takes most of a second), and kept for the next
//! scenes. The character it was asked for stands when it is read.

use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use glam::DVec3;
use tp_scene::FsAssetSource;
use tp_scene::models::{AddedModel, read_scene_model};
use tp_world::{ACTOR_TOOL_MODELS, VoxelWorld};

/// A use of the tool: the camera's ray and yaw, in scene `scene`.
#[derive(Debug, Clone)]
pub struct Use {
    pub eye: DVec3,
    pub fwd: DVec3,
    pub yaw: f64,
    pub scene: String,
}

/// What a use of the tool may do now.
#[derive(Debug, PartialEq, Eq)]
pub enum Ready {
    /// The world knows the model it will have (or none can be had); `true`: its palette grew for it.
    Now(bool),
    /// Its model is being read.
    Reading,
}

#[derive(Default)]
pub struct ActorToolModels {
    /// The models read (`None`: not there, or refused).
    read: HashMap<&'static str, Option<AddedModel>>,
    reading: Option<(&'static str, Receiver<Option<AddedModel>>, Use)>,
}

impl ActorToolModels {
    /// The first model of the tool's that can be had, made known to `world`; read first if it must be, for `u`.
    pub fn ready(&mut self, world: &mut VoxelWorld, scenes_dir: &Path, u: &Use) -> Ready {
        for &(model, _, scene) in ACTOR_TOOL_MODELS {
            if world.knows_model(model) {
                return Ready::Now(false);
            }
            match self.read.get(model) {
                Some(Some(m)) => match world.add_model(m) {
                    Ok(grew) => return Ready::Now(grew),
                    Err(e) => eprintln!("[Actor tool] {model}: {e}"),
                },
                Some(None) => {}
                None => {
                    if let Some((_, _, last)) = self.reading.as_mut() {
                        // (used again meanwhile: one character, where the last use asks for it)
                        *last = u.clone();
                    } else {
                        let (tx, rx) = channel();
                        let dir = scenes_dir.to_path_buf();
                        std::thread::spawn(move || {
                            let m = read_scene_model(scene, model, &FsAssetSource::new(&dir)).unwrap_or_else(|e| {
                                eprintln!("[Actor tool] {model}: {e}");
                                None
                            });
                            let _ = tx.send(m);
                        });
                        self.reading = Some((model, rx, u.clone()));
                    }
                    return Ready::Reading;
                }
            }
        }
        Ready::Now(false)
    }

    /// The use a model was read for, once it is read (or found missing): `None` while it is not.
    pub fn poll(&mut self) -> Option<Use> {
        let (model, rx, _) = self.reading.as_ref()?;
        let m = match rx.try_recv() {
            Ok(m) => m,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => None,
        };
        self.read.insert(*model, m);
        self.reading.take().map(|(_, _, u)| u)
    }
}
