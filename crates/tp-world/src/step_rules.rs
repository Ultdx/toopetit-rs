//! A game's rules taken at each step of the simulation (`step-rules.ts`, phases 37.8 and 38): the same rules in a game played locally
//! and on a server, so that a bot, a projectile or a game's clock advance at the same step on both sides. They read the world (its
//! actors, its players' feet, its queries) and act on it only by commands, applied at once as a page's are; they tell the pages what
//! happened by events (a K.-O., a score), never by a state of their own that changes the world. Their own memory is the rules' own value
//! (the struct that implements [`StepRules`]: the oracle's `ctx.state`).
//!
//! The order of a step's rules (`RulesRunner.step`): `on_start` once, before the first; then the final answers of the commands given
//! with [`StepContext::command_answered`] whose work ended, in that order; then the game's actions that arrived since, in theirs; then
//! `on_step`. They run after the world's step (its physics, water, weather, fire), as the oracle's worker runs them.

use serde_json::Value;

use crate::commands::{Command, CommandOutcome};
use crate::world::VoxelWorld;

/// An action of the game (`StepAction`: a shot, a reload, a score asked by a player): its name and data as the game made them, whose it
/// is (a player's id, stamped by a server; `""` the local player's own, or the server's rules), the step the page showed when it was sent
/// (bounded to the last [`ACTION_STEPS`]).
#[derive(Debug, Clone, PartialEq)]
pub struct StepAction {
    pub name: String,
    pub data: Value,
    pub player: String,
    pub tick: u64,
}

/// How far back an action's step may be (`action`: the last 32 steps the worker keeps).
pub const ACTION_STEPS: u64 = 32;
/// The actions waiting at most; the oldest given up past it.
pub const ACTIONS_MOST: usize = 256;
/// An action's name: 64 UTF-16 units at most (`name.length`), never empty.
pub const ACTION_NAME_MOST: usize = 64;

/// The answer of a command given with [`StepContext::command_answered`], by the number it returned.
pub type AnswerId = u64;

/// An actor as the rules see it (`ctx.actor`): its feet, heading, clip, whether limp.
#[derive(Debug, Clone, PartialEq)]
pub struct ActorView {
    pub p: [f64; 3],
    pub yaw: f64,
    pub clip: Option<String>,
    pub ragdoll: bool,
}

/// A walking player as the rules see it (`ctx.players`): its id (`""` the local player's), its feet, whether on the ground.
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerView {
    pub id: String,
    pub feet: [f64; 3],
    pub grounded: bool,
}

/// A game's rules (`StepRules`): each hook optional.
pub trait StepRules: Send {
    /// Once the world is built, before its first step.
    fn on_start(&mut self, _ctx: &mut StepContext<'_>) {}
    /// The final answer of a command given with [`StepContext::command_answered`] (the oracle's `done` callback), before the actions of
    /// the step that follows the end of its work.
    fn on_answer(&mut self, _ctx: &mut StepContext<'_>, _id: AnswerId, _answer: &CommandOutcome) {}
    /// An action of the game, in the order they came, before the step that follows its arrival.
    fn on_action(&mut self, _ctx: &mut StepContext<'_>, _action: &StepAction) {}
    /// After each step.
    fn on_step(&mut self, _ctx: &mut StepContext<'_>) {}
    /// What the rules keep of a world that is saved (a score, a wave's number): null for nothing.
    fn save(&self) -> Value {
        Value::Null
    }
    /// What they had kept, given back before `on_start` in a world loaded.
    fn load(&mut self, _saved: &Value) {}
}

/// No rules (a viewer, a bench).
#[derive(Default)]
pub struct NoRules;

impl StepRules for NoRules {}

/// What the rules' runner keeps between steps (`RulesRunner`): the events for the pages, the actions waiting, the answers due, the
/// random numbers' state.
#[derive(Debug, Default)]
pub struct RulesState {
    pub(crate) events: Vec<Value>,
    pub(crate) sent: Vec<(String, Value)>,
    pub(crate) actions: Vec<StepAction>,
    pub(crate) answers: Vec<(AnswerId, CommandOutcome)>,
    pub(crate) next_answer: AnswerId,
    pub(crate) seed: u32,
    pub(crate) started: bool,
    /// A server's copy of the events (`tp-net`: its clients get them, the host's own game takes the others).
    pub(crate) net: Option<(Vec<Value>, Vec<(String, Value)>)>,
}

impl RulesState {
    /// A runner's state for a world of seed `seed` (`(seed ^ 0x9e3779b9) >>> 0 || 1`).
    pub fn new(seed: i32) -> Self {
        let s = (seed as u32) ^ 0x9e37_79b9;
        Self { seed: if s == 0 { 1 } else { s }, next_answer: 1, ..Default::default() }
    }

    /// A number in [0, 1) from the world's seed and the calls before (xorshift32: the same numbers in every thread, on both sides).
    pub fn random(&mut self) -> f64 {
        let mut x = self.seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.seed = x;
        x as f64 / 4_294_967_296.0
    }

    /// An action of the game, taken before the next step (`action`): a name of 1 to 64 units, else nothing; its step bounded to the last
    /// [`ACTION_STEPS`] before `now`; the oldest given up past [`ACTIONS_MOST`].
    pub fn action(&mut self, name: &str, data: Value, player: &str, tick: Option<u64>, now: u64) {
        let units = name.encode_utf16().count();
        if units == 0 || units > ACTION_NAME_MOST {
            return;
        }
        let t = tick.map_or(now, |t| t.clamp(now.saturating_sub(ACTION_STEPS), now));
        if self.actions.len() >= ACTIONS_MOST {
            self.actions.remove(0);
        }
        self.actions.push(StepAction { name: name.to_string(), data, player: player.to_string(), tick: t });
    }
}

/// What a game's rules read and do at a step (`StepContext`).
pub struct StepContext<'a> {
    pub(crate) world: &'a mut VoxelWorld,
    pub(crate) state: &'a mut RulesState,
}

impl StepContext<'_> {
    /// The world's step (1/60 s each).
    pub fn tick(&self) -> u64 {
        self.world.tick
    }

    /// The step's length (s).
    pub fn dt(&self) -> f64 {
        1.0 / 60.0
    }

    /// The world, to read: commands change it.
    pub fn world(&self) -> &VoxelWorld {
        self.world
    }

    /// [`VoxelWorld::want_columns`]: the columns under a box asked of the terrain's threads, ahead of a command that will reach them.
    pub fn want_columns(&mut self, lo: glam::DVec3, hi: glam::DVec3, seconds: f64) {
        self.world.want_columns(lo, hi, seconds);
    }

    /// [`VoxelWorld::prepare_cuts`]: what a blow will ask for within `seconds`, worked out beside the steps meanwhile.
    pub fn prepare_cuts(&mut self, commands: &[Command], seconds: f64) {
        self.world.prepare_cuts(commands, seconds);
    }

    /// A command of the engine applied now, as a page's: its answer now.
    pub fn command(&mut self, c: Command) -> CommandOutcome {
        self.world.apply_command(c)
    }

    /// A command applied now whose final answer is wanted (`command(c, done)`): its answer now, and its number; the final answer comes by
    /// [`StepRules::on_answer`] before the actions of the step that follows the end of its work (every command of the port ends its work
    /// in it: the next step's).
    pub fn command_answered(&mut self, c: Command) -> (CommandOutcome, AnswerId) {
        let now = self.world.apply_command(c);
        let id = self.state.next_answer;
        self.state.next_answer += 1;
        self.state.answers.push((id, now.clone()));
        (now, id)
    }

    /// An event for every page (and every client of a server), with the next state.
    pub fn emit(&mut self, event: Value) {
        if let Some((all, _)) = self.state.net.as_mut() {
            all.push(event.clone());
        }
        self.state.events.push(event);
    }

    /// An event for one player only (its id; `""` the local player's own).
    pub fn send(&mut self, player: &str, event: Value) {
        if let Some((_, sent)) = self.state.net.as_mut() {
            sent.push((player.to_string(), event.clone()));
        }
        self.state.sent.push((player.to_string(), event));
    }

    /// An actor as the world has it, `None` when there is none.
    pub fn actor(&self, id: &str) -> Option<ActorView> {
        self.world.actor_view(id)
    }

    /// The walking players: their feet.
    pub fn players(&self) -> Vec<PlayerView> {
        self.world.player_views()
    }

    /// Hits on model actors' parts since the rules' last step (`ctx.hits`).
    pub fn hits(&self) -> &[crate::model_actors::ActorHit] {
        &self.world.model_actors.step_hits
    }

    /// Actor `id`'s parts touching the static matter at the last step, by name (`ctx.touching`): a limp actor's parts in contact; an
    /// animated actor's feet, toes and legs when its walking body (or the character carrying it) is on the ground.
    pub fn touching(&self, id: &str) -> Vec<String> {
        self.world.model_actors.touching(id, &self.world.objects, &self.world.physics)
    }

    /// A number in [0, 1) from the world's seed and the steps (the same on both sides).
    pub fn random(&mut self) -> f64 {
        self.state.random()
    }
}

impl VoxelWorld {
    /// The game's rules of each step (`initialize({ rules })`, `startServer({ stepRules })`): they start at the next step.
    pub fn set_rules(&mut self, rules: Box<dyn StepRules>) {
        self.rules = rules;
        let net = self.rules_state.net.take();
        self.rules_state = RulesState::new(self.seed);
        self.rules_state.net = net;
        // (a world loaded before its game gave its rules)
        if let Some(saved) = self.rules_saved.take() {
            self.rules.load(&saved);
        }
    }

    /// An action of the game for the rules (`SimulationClient.action`, a server's `ctx.action`), taken before the next step: its name,
    /// data, whose (`""` the local player's), the step the page showed (bounded to the last 32).
    pub fn action(&mut self, name: &str, data: Value, player: &str, tick: Option<u64>) {
        let now = self.tick;
        self.rules_state.action(name, data, player, tick, now);
    }

    /// The events the rules emitted since the last call (`take`).
    pub fn take_events(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.rules_state.events)
    }

    /// The rules' events copied for a server's clients from now on ([`Self::take_net_events`]).
    pub fn enable_net_events(&mut self) {
        if self.rules_state.net.is_none() {
            self.rules_state.net = Some((Vec::new(), Vec::new()));
        }
        if self.net_effects.is_none() {
            self.net_effects = Some((Vec::new(), Vec::new()));
        }
        if self.net_more.is_none() {
            self.net_more = Some((Vec::new(), Vec::new()));
        }
    }

    /// The water's commands and the blasts since the last call, for a server's clients (each blast with whose it was).
    pub fn take_net_more(&mut self) -> (Vec<Command>, Vec<(glam::DVec3, f64, String)>) {
        match self.net_more.as_mut() {
            Some((w, b)) => (std::mem::take(w), std::mem::take(b)),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// The blasts set off since the last call (where, how large, whose).
    pub fn take_blast_notices(&mut self) -> Vec<(glam::DVec3, f64, String)> {
        std::mem::take(&mut self.blast_notices)
    }

    /// The dust clouds and steam puffs raised since the last call, for a server's clients (each with the step that raised it).
    pub fn take_net_effects(&mut self) -> (Vec<(tp_physics::DustCloudEvent, u64)>, Vec<(glam::Vec3, u64)>) {
        match self.net_effects.as_mut() {
            Some((d, s)) => (std::mem::take(d), std::mem::take(s)),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// The rules' events since the last call for a server's clients: those to all, those to one player.
    pub fn take_net_events(&mut self) -> (Vec<Value>, Vec<(String, Value)>) {
        match self.rules_state.net.as_mut() {
            Some((all, sent)) => (std::mem::take(all), std::mem::take(sent)),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// An event of the server's rules put in a mirror (its game takes it as its world's).
    pub fn push_mirror_event(&mut self, event: Value) {
        self.rules_state.events.push(event);
    }

    /// The events the rules sent to one player since the last call (`takeSent`), `[player, event]`.
    pub fn take_sent(&mut self) -> Vec<(String, Value)> {
        std::mem::take(&mut self.rules_state.sent)
    }

    /// The rules' turn (`RulesRunner.step`): `on_start` once, the answers due, the actions, `on_step`. [`VoxelWorld::step`] takes it after
    /// its own work; a test or a tool may take it alone.
    pub fn rules_step(&mut self) {
        let mut rules = std::mem::replace(&mut self.rules, Box::new(NoRules));
        let mut state = std::mem::take(&mut self.rules_state);
        {
            let mut ctx = StepContext { world: self, state: &mut state };
            if !ctx.state.started {
                ctx.state.started = true;
                rules.on_start(&mut ctx);
            }
            if !ctx.state.answers.is_empty() {
                let list = std::mem::take(&mut ctx.state.answers);
                for (id, answer) in &list {
                    rules.on_answer(&mut ctx, *id, answer);
                }
            }
            if !ctx.state.actions.is_empty() {
                let list = std::mem::take(&mut ctx.state.actions);
                for a in &list {
                    rules.on_action(&mut ctx, a);
                }
            }
            rules.on_step(&mut ctx);
        }
        self.rules_state = state;
        self.rules = rules;
    }

    /// An actor as the rules see it (`ctx.actor`): a model actor's root, heading, clip and limpness.
    pub fn actor_view(&self, id: &str) -> Option<ActorView> {
        let a = self.model_actors.list.iter().find(|a| a.id == id)?;
        Some(ActorView {
            p: a.p,
            yaw: a.yaw,
            clip: a.skeleton.as_ref().and_then(|s| s.clips.get(a.clip)).map(|c| c.name.clone()),
            ragdoll: a.ragdoll,
        })
    }

    /// The walking players (`players`): the port's characters, the first the local player's (`""`), the others by their number.
    pub fn player_views(&self) -> Vec<PlayerView> {
        self.physics
            .characters
            .iter()
            .enumerate()
            .map(|(i, c)| PlayerView {
                id: if i == 0 { String::new() } else { i.to_string() },
                feet: c.state.position.to_array(),
                grounded: c.state.grounded,
            })
            .collect()
    }
}
