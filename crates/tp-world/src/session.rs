//! A game's session (`runtime/session.ts`, `startHeadless`, phase 37): a world started from a scene, the game's setup made on its
//! palette first and its rules of each step given to it; stepped by whole steps of 1/60 s, commanded, asked (its queries, its actors), its
//! rules' events collected. The headless one: no window, no renderer (a game's tests, its bots' training, a bench, a server's world). The
//! oracle's runs its world in a worker and mirrors it on the page; here the session owns the world (`tp-app` draws the same world).

use glam::DVec3;
use serde_json::Value;
use tp_scene::{AssetSource, SceneError, load_scene_with};
use tp_voxel::Setup;

use crate::commands::{Command, CommandOutcome};
use crate::step_rules::{ActorView, StepRules};
use crate::world::{FIXED_DT, VoxelWorld};
use crate::world_queries::{Pending, SpawnOptions, WorldQueries};

/// How a session starts (`SessionOptions`): its scene (an id read from `source`), the game's setup (its matters and paints, before the
/// scene), its rules of each step, and the threads that make its terrain's columns (0: made in the step, as the oracle's tests do).
pub struct SessionOptions<'a> {
    pub scene: &'a str,
    pub source: &'a dyn AssetSource,
    pub setup: Option<&'a Setup>,
    pub rules: Option<Box<dyn StepRules>>,
    pub threads: usize,
}

/// A session's failure to start: its setup refused by the palette, or its scene.
#[derive(Debug)]
pub enum SessionError {
    Setup(tp_voxel::palette::PaletteError),
    Scene(SceneError),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Setup(e) => write!(f, "the game's setup: {e}"),
            Self::Scene(e) => write!(f, "the scene: {e}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// A started world (`Session`): the world, and the events its rules emitted so far (`events`, kept: the oracle's page keeps them).
pub struct Session {
    pub world: VoxelWorld,
    pub events: Vec<Value>,
}

impl Session {
    /// A world started (`startHeadless`): the setup's palette, the scene loaded on it and built, the rules given, the column threads
    /// started.
    pub fn start(o: SessionOptions<'_>) -> Result<Self, SessionError> {
        let palette = match o.setup {
            Some(s) => s.palette().map_err(SessionError::Setup)?,
            None => tp_voxel::Palette::new(),
        };
        let loaded = load_scene_with(o.scene, o.source, palette).map_err(SessionError::Scene)?;
        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        if let Some(r) = o.rules {
            world.set_rules(r);
        }
        if o.threads > 0 {
            world.terrain.start_pool(o.threads);
        }
        Ok(Self { world, events: Vec::new() })
    }

    /// `n` steps of 1/60 s (`step(n)`): the world's tick after them.
    pub fn step(&mut self, n: u32) -> u64 {
        for _ in 0..n {
            self.world.step(FIXED_DT);
            let e = self.world.take_events();
            self.events.extend(e);
        }
        self.world.tick
    }

    /// Steps until `test` holds (`until`), `most` at most: whether it held.
    pub fn until(&mut self, most: u32, mut test: impl FnMut(&Self) -> bool) -> bool {
        for _ in 0..most {
            if test(self) {
                return true;
            }
            self.step(1);
        }
        test(self)
    }

    /// A command of the engine applied now.
    pub fn command(&mut self, c: Command) -> CommandOutcome {
        self.world.apply_command(c)
    }

    /// An action of the game for its rules, taken before the next step (`SimulationClient.action`): the local player's (`""`).
    pub fn action(&mut self, name: &str, data: Value) {
        let tick = self.world.tick;
        self.world.action(name, data, "", Some(tick));
    }

    /// An actor as the world has it (`actor`).
    pub fn actor(&self, id: &str) -> Option<ActorView> {
        self.world.actor_view(id)
    }

    /// The world's queries as it is now.
    pub fn queries(&self) -> WorldQueries<'_> {
        WorldQueries::new(&self.world)
    }

    /// A place for a body to appear near `near` (`findSpawn`), stepping while its columns are on their way (`most` steps at most):
    /// its feet, or none.
    pub fn find_spawn(&mut self, near: DVec3, options: &SpawnOptions, most: u32) -> Option<DVec3> {
        for _ in 0..=most {
            self.world.refresh_statics();
            match WorldQueries::new(&self.world).find_spawn(near, options) {
                Ok(p) => return p,
                Err(Pending) => {
                    self.step(1);
                }
            }
        }
        None
    }
}
