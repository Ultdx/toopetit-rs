//! What happened in the world, typed ([`GameEvent`]), for a game's sounds, HUD and rules: the weather's lightning (where, how far from
//! the listener, when its thunder comes), the actors' parts hit, the events its step rules emitted, the blasts its tools set off. An
//! [`EventPump`] drains them after the steps of a frame.

use glam::DVec3;
use serde_json::Value;
use tp_world::{ActorHit, VoxelWorld};

/// The speed of sound (m/s), for a thunder's delay.
pub const SOUND_SPEED: f64 = 343.0;

/// What happened.
#[derive(Debug, Clone, PartialEq)]
pub enum GameEvent {
    /// A flash of lightning at `time` (the world's seconds): where (on the ground when it struck it, else in the clouds over it), how far
    /// from the listener (m), how long after it its thunder is heard (s).
    Lightning { time: f64, point: DVec3, ground: bool, distance: f64, thunder_in: f64 },
    /// An actor's part hit (a shot, a blade, a blast): the engine's record.
    ActorHit(ActorHit),
    /// What the game's step rules emitted (`StepContext::emit`), or sent to this player alone (`StepContext::send`).
    Rule(Value),
    /// A blast a tool set off: its centre, radius (m), the cells it took and the objects it broke.
    Blast { point: DVec3, radius: f64, cells: u64, broken: usize },
}

/// The height (m) a flash in the clouds is heard from, over the ground.
const CLOUD_FLASH: f64 = 1500.0;

/// Drains the world's events once a frame.
#[derive(Debug, Default)]
pub struct EventPump {
    /// The world's time of the last call (s): the lightning between it and now is the next call's.
    since: Option<f64>,
    /// Events a game added itself (its tools' blasts), given with the next call's.
    pending: Vec<GameEvent>,
}

impl EventPump {
    pub fn new() -> Self {
        Self::default()
    }

    /// An event of the game's own (a tool's blast), given with the next call's.
    pub fn push(&mut self, e: GameEvent) {
        self.pending.push(e);
    }

    /// The events since the last call: the world's rules' and actors' hits (drained), the weather's lightning between the last call's
    /// time and now, their distance from `listener` (the camera, the player).
    pub fn take(&mut self, world: &mut VoxelWorld, listener: DVec3) -> Vec<GameEvent> {
        let mut out = std::mem::take(&mut self.pending);
        // (the others' blasts: a game's own come from its tools)
        for (point, radius, whose) in world.take_blast_notices() {
            if !whose.is_empty() {
                out.push(GameEvent::Blast { point, radius, cells: 0, broken: 0 });
            }
        }
        out.extend(world.take_events().into_iter().map(GameEvent::Rule));
        // (those for this player alone; the others' are the server's to send)
        out.extend(world.take_sent().into_iter().filter(|(player, _)| player.is_empty()).map(|(_, e)| GameEvent::Rule(e)));
        out.extend(world.take_actor_hits().into_iter().map(GameEvent::ActorHit));
        let now = world.weather_time();
        let from = self.since.replace(now).unwrap_or(now);
        if now > from {
            let mut strikes = Vec::new();
            world.scene_weather.strikes(from, now, &mut strikes);
            for s in strikes {
                let ground_y = tp_world::water_world::surface_at(&world.terrain, s.x, s.z).unwrap_or(listener.y);
                let point = DVec3::new(s.x, if s.ground { ground_y } else { ground_y + CLOUD_FLASH }, s.z);
                let distance = point.distance(listener);
                out.push(GameEvent::Lightning { time: s.t, point, ground: s.ground, distance, thunder_in: distance / SOUND_SPEED });
            }
        }
        out
    }
}
