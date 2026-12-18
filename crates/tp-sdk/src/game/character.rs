//! A character the player walks (`actor/v1` on a model actor of the world: the oracle demo's player, its avatar and its route commands
//! in one): the player's controls turned into its motion, pace and jumps, before each step; its clip chosen by what it does (idle, walk,
//! run, in the air) from the names its model has ([`ClipRoles`]); its feet remembered after each step, for a camera drawn between two.
//! A limp character, or one riding a seat, is left as it is.

use glam::DVec3;
use serde_json::{Value, json};
use tp_physics::{Climb, Cross, Gesture, Medium, Swim, TRAVERSES, Traverse};
use tp_world::{Command, CommandOutcome, VoxelWorld};

use super::input::Controls;

/// The clips a character plays by what it does: for each, the names to try in order (the first its model has). A walk without its own
/// clip plays the run's, and a run the walk's; in the air without one, the clip goes on.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipRoles {
    pub idle: Vec<String>,
    pub walk: Vec<String>,
    pub run: Vec<String>,
    pub jump: Vec<String>,
    pub crouch: Vec<String>,
    /// Up a wall, over a ledge (played once, from its first image as it begins), swimming, and still in the water.
    pub climb: Vec<String>,
    pub hoist: Vec<String>,
    pub swim: Vec<String>,
    pub tread: Vec<String>,
}

impl Default for ClipRoles {
    fn default() -> Self {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect();
        Self {
            idle: names(&["idle", "rest"]),
            walk: names(&["walk"]),
            run: names(&["run"]),
            jump: names(&["jump"]),
            crouch: names(&["crouch"]),
            climb: names(&["climb"]),
            hoist: names(&["hoist"]),
            swim: names(&["swim"]),
            tread: names(&["tread"]),
        }
    }
}

/// How fast a character goes (m/s): walking (Ctrl), running (the motion keys alone) and sprinting (Shift); the demo's player's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Paces {
    pub walk: f64,
    pub run: f64,
    pub sprint: f64,
}

impl Default for Paces {
    fn default() -> Self {
        Self { walk: 1.5, run: 4.2, sprint: 6.0 }
    }
}

/// What a character does: the role of its clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    Idle,
    Walk,
    Run,
    Air,
    /// Crouched, still or moving (its walking capsule lowered).
    Crouch,
    /// On a wall, over a ledge, in water going somewhere, in water going nowhere.
    Climb,
    Hoist,
    Swim,
    Tread,
}

/// A crouching character's walking capsule (m): its height and radius.
pub const CROUCH_CAPSULE: [f64; 2] = [1.1, 0.22];

/// A character as it is now: its feet (its root, world m), heading (degrees: its front toward (sin, cos)), its clip, whether it is on
/// the ground, limp, or riding a seat.
#[derive(Debug, Clone, PartialEq)]
pub struct CharacterState {
    pub feet: DVec3,
    pub heading: f64,
    pub clip: Option<String>,
    pub grounded: bool,
    pub limp: bool,
    pub riding: bool,
    /// The height of its walking capsule (m: 1.7 standing).
    pub height: f64,
    /// Where it is (on the ground, in the air, on a wall, over a ledge, in water), the same for another player's as for one's own.
    pub medium: Medium,
    /// The way out of the wall it climbs or goes over (a unit vector, x and z).
    pub wall: Option<[f64; 2]>,
    /// How far it is over the ledge it goes over, 0 to 1.
    pub hoist: Option<f64>,
    /// How fast it goes up (m/s; down: negative).
    pub vy: f64,
    /// What it is going over without stopping: the gesture, where, how far it is (`Cross::share`).
    pub cross: Option<Cross>,
    /// The water over its head (m; negative: how far its head is out of it). `None`: no water there.
    pub head_depth: Option<f64>,
}

/// The state of a character of `world` (`None`: no such actor).
pub fn character_state(world: &VoxelWorld, id: &str) -> Option<CharacterState> {
    let a = world.model_actors.list.iter().find(|a| a.id == id)?;
    let height = a.capsule.map_or(1.7, |c| c[0]);
    Some(CharacterState {
        feet: DVec3::from_array(a.p),
        heading: a.yaw,
        clip: a.skeleton.as_ref().and_then(|s| s.clips.get(a.clip)).map(|c| c.name.clone()),
        grounded: a.body.as_ref().map_or(a.stance.medium == Medium::Ground, |b| b.state.grounded),
        limp: a.ragdoll,
        riding: a.riding.is_some(),
        height,
        medium: a.stance.medium,
        wall: a.stance.wall,
        hoist: a.stance.hoist,
        vy: a.stance.vy,
        cross: a.stance.cross,
        head_depth: world.water_level_at(a.p[0], a.p[2], Some(a.p[1] + 0.05)).map(|level| level - a.p[1] - height),
    })
}

/// How a character climbs the walls higher than it can haul itself over: how fast (m/s), and how high at most over the ground or the water it last
/// left (m; `None`: as high as they go).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClimbLimits {
    pub pace: f64,
    pub most: Option<f64>,
}

/// The low obstacles gone over in the stride ([`CharacterController::traverse`]), at any pace: a step over what is 35 to 60 cm high and less than 40 cm thick,
/// a stride onto what is thicker.
pub fn low_obstacles() -> Vec<Traverse> {
    let (height, pace) = ([0.35, 0.6], [0.0, f64::INFINITY]);
    vec![
        Traverse { gesture: Gesture::StepOver, height, thick: [0.0, 0.4], pace },
        Traverse { gesture: Gesture::Stride, height, thick: [0.4, f64::INFINITY], pace },
    ]
}

/// The steepest ground a player's character walks up by default (degrees).
pub const MAX_SLOPE: f64 = 50.0;

/// The player's hold on a character of the world.
#[derive(Debug, Clone)]
pub struct CharacterController {
    pub actor: String,
    pub roles: ClipRoles,
    pub paces: Paces,
    /// The steepest ground it walks up (degrees); it slides down what is steeper. `None`: it climbs all that rises less than its step.
    pub max_slope: Option<f64>,
    /// What it may do off the ground: the highest ledge it hauls itself onto (m over the ground it left: a jump takes it no higher), how it climbs what is higher, how it swims. None of it
    /// by default; changed at any time, as a game's stamina does.
    pub hoist: Option<f64>,
    pub climb: Option<ClimbLimits>,
    pub swim: Option<Swim>,
    /// What it goes over without stopping, the first that fits (`TRAVERSES` at most; none by default): a stride onto it, a step over it.
    pub traverse: Vec<Traverse>,
    /// Which way it goes up or down in water and on a wall, in place of what the controls say (`Controls::jump` up, `Controls::crouch` down, in
    /// water): -1 sinks one who has no strength left.
    pub rise: Option<f64>,
    /// Its feet put on the ground as it is under each of them, its knees bent for it, on a slope or a step (default: yes).
    pub footing: bool,
    /// What was last given: its gait, its motion and pace, whether the jump button was held.
    gait: Option<Gait>,
    moving: Option<[f64; 2]>,
    pace: f64,
    jump_held: bool,
    crouched: bool,
    /// Whether it was asked to take its walking body, without which it stays where it was put, in the air or not; whether it had it at the
    /// last step (made again elsewhere, it has it no more).
    embodied: bool,
    had_body: bool,
    /// Its feet after the step before the last, and after the last.
    feet: Option<[DVec3; 2]>,
}

impl CharacterController {
    pub fn new(actor: impl Into<String>) -> Self {
        Self {
            actor: actor.into(),
            roles: ClipRoles::default(),
            paces: Paces::default(),
            max_slope: Some(MAX_SLOPE),
            hoist: None,
            climb: None,
            swim: None,
            traverse: Vec::new(),
            rise: None,
            footing: true,
            gait: None,
            moving: None,
            pace: 0.0,
            jump_held: false,
            crouched: false,
            embodied: false,
            had_body: false,
            feet: None,
        }
    }

    /// Before a step: the controls given to the character (`actor/v1`): its motion and pace when they change, a jump when its button is
    /// pressed on the ground, the clip of what it now does. `Err`: the character is gone, or a command was refused.
    pub fn before_step(&mut self, world: &mut VoxelWorld, c: &Controls) -> Result<(), String> {
        let state = character_state(world, &self.actor).ok_or_else(|| format!("{}: gone", self.actor))?;
        let pressed = c.jump && !self.jump_held;
        self.jump_held = c.jump;
        if state.limp || state.riding {
            (self.gait, self.moving, self.embodied) = (None, None, false);
            return Ok(());
        }
        let m = c.ground_motion();
        let moving = (m[0] * m[0] + m[1] * m[1] > 1e-4).then_some(m);
        let wet = matches!(state.medium, Medium::Swimming | Medium::Diving);
        let pace = match self.swim.filter(|_| wet) {
            Some(s) if c.sprint && state.medium == Medium::Swimming => s.sprint,
            Some(s) if state.medium == Medium::Diving => s.under,
            Some(s) => s.surface,
            None if c.slow || c.crouch => self.paces.walk,
            None if c.sprint => self.paces.sprint,
            None => self.paces.run,
        };
        let crouch = c.crouch && !wet;
        let rise = self.rise.unwrap_or(if wet { f64::from(u8::from(c.jump)) - f64::from(u8::from(c.crouch)) } else { 0.0 });
        let gait = match (state.grounded, moving) {
            // (over something: its legs as it goes, put where they go by the engine)
            _ if state.medium == Medium::Crossing && state.cross.is_some_and(|c| c.pace <= self.paces.walk) => Gait::Walk,
            _ if state.medium == Medium::Crossing => Gait::Run,
            _ if state.medium == Medium::Climbing => Gait::Climb,
            _ if state.medium == Medium::Hoisting => Gait::Hoist,
            _ if wet && (moving.is_some() || rise != 0.0) => Gait::Swim,
            _ if wet => Gait::Tread,
            (false, _) => Gait::Air,
            (true, _) if crouch => Gait::Crouch,
            (true, Some(_)) if pace <= self.paces.walk => Gait::Walk,
            (true, Some(_)) => Gait::Run,
            (true, None) => Gait::Idle,
        };
        let mut cmd = json!({ "type": "actor/v1", "id": self.actor });
        let mut any = false;
        let actor = world.model_actors.list.iter().find(|a| a.id == self.actor);
        let held = actor.and_then(|a| a.max_slope);
        let may = actor.map(|a| a.moves).unwrap_or_default();
        let rose = actor.map_or(0.0, |a| a.rise);
        // (a model whose legs are not found asks for nothing)
        let footed = actor.is_some_and(|a| a.made.get("footing") == Some(&Value::Bool(true)));
        let body = actor.is_some_and(|a| a.body.is_some());
        self.embodied &= body || !self.had_body;
        self.had_body = body;
        if held != self.max_slope {
            cmd["maxSlope"] = json!(self.max_slope);
            any = true;
        }
        if may.hoist != self.hoist {
            cmd["hoist"] = json!(self.hoist);
            any = true;
        }
        let climb = self.climb.map(|l| Climb { pace: l.pace, most: l.most.unwrap_or(f64::INFINITY) });
        if may.climb != climb {
            cmd["climb"] = self.climb.map_or(Value::Null, |l| json!({ "pace": l.pace, "most": l.most }));
            any = true;
        }
        if may.swim != self.swim {
            cmd["swim"] = self.swim.map_or(Value::Null, |s| json!({ "depth": s.depth, "surface": s.surface, "under": s.under, "sprint": s.sprint }));
            any = true;
        }
        let traverse: [Option<Traverse>; TRAVERSES] = std::array::from_fn(|i| self.traverse.get(i).copied());
        if may.traverse != traverse {
            // (what is not bounded is not told)
            let range = |r: [f64; 2]| json!([r[0], Some(r[1]).filter(|v| v.is_finite())]);
            let lines = traverse.iter().flatten().map(|t| {
                let gesture = if t.gesture == Gesture::Stride { "stride" } else { "step-over" };
                json!({ "gesture": gesture, "height": range(t.height), "thick": range(t.thick), "pace": range(t.pace) })
            });
            cmd["traverse"] = lines.collect();
            any = true;
        }
        if footed != self.footing {
            cmd["footing"] = json!(self.footing);
            any = true;
        }
        if rise != rose {
            cmd["rise"] = json!(rise);
            any = true;
        }
        // (crouched: its capsule lowered; up again where there is room overhead, the engine's walker tries each step)
        if crouch != self.crouched {
            cmd["capsule"] = if crouch { json!({ "height": CROUCH_CAPSULE[0], "radius": CROUCH_CAPSULE[1] }) } else { Value::Null };
            self.crouched = crouch;
            any = true;
        }
        if moving != self.moving || (moving.is_some() && pace != self.pace) || !self.embodied {
            // (asked to go nowhere, it gets its body, and falls to the ground)
            let none = if self.embodied { Value::Null } else { json!([0.0, 0.0]) };
            cmd["move"] = moving.map_or(none, |m| json!(m));
            self.embodied = true;
            cmd["pace"] = json!(pace);
            (self.moving, self.pace) = (moving, pace);
            any = true;
        }
        if pressed && state.grounded {
            cmd["jump"] = json!(true);
            any = true;
        }
        if Some(gait) != self.gait || (moving.is_some() && cmd.get("pace").is_some()) {
            if let Some((name, natural)) = self.clip_of(world, gait) {
                cmd["clip"] = json!(name);
                // (a gait's clip played at the pace of the feet: its natural pace, or the engine's 1.4 m/s)
                // (up a wall at the pace it climbs; over a ledge, as it is told by `CharacterState::hoist`)
                let pace = if gait == Gait::Climb { self.climb.map_or(pace, |l| l.pace) } else { pace };
                cmd["speed"] = json!(if moving.is_some() && !matches!(gait, Gait::Air | Gait::Hoist) { pace / natural.unwrap_or(1.4) } else { 1.0 });
                any = true;
            }
            self.gait = Some(gait);
        }
        if !any {
            return Ok(());
        }
        match world.apply_command(Command::ModelActor(cmd)) {
            CommandOutcome::Refused(why) => Err(why),
            _ => Ok(()),
        }
    }

    /// After a step: its feet remembered, as they are drawn (its height eased over broken ground: `ModelActor::drawn_at`).
    pub fn after_step(&mut self, world: &VoxelWorld) {
        if let Some(now) = world.model_actors.list.iter().find(|a| a.id == self.actor).map(|a| a.drawn_at()) {
            self.feet = Some(match self.feet {
                Some([_, last]) => [last, now],
                None => [now, now],
            });
        }
    }

    /// Where its feet are drawn at `alpha` of the way from the step before the last to the last (0 to 1).
    pub fn feet(&self, alpha: f64) -> Option<DVec3> {
        let [a, b] = self.feet?;
        Some(a.lerp(b, alpha.clamp(0.0, 1.0)))
    }

    /// Let go: it stops where it is and rests (not when limp).
    pub fn release(&mut self, world: &mut VoxelWorld) {
        if character_state(world, &self.actor).is_some_and(|s| !s.limp && !s.riding) {
            let mut cmd = json!({ "type": "actor/v1", "id": self.actor, "move": Value::Null, "rise": 0.0 });
            if let Some((name, _)) = self.clip_of(world, Gait::Idle) {
                (cmd["clip"], cmd["speed"]) = (json!(name), json!(1.0));
            }
            world.apply_command(Command::ModelActor(cmd));
        }
        (self.gait, self.moving, self.feet) = (None, None, None);
    }

    /// The clip of a gait its model has, with its natural pace (m/s).
    fn clip_of(&self, world: &VoxelWorld, gait: Gait) -> Option<(String, Option<f64>)> {
        let a = world.model_actors.list.iter().find(|a| a.id == self.actor)?;
        let clips = &a.skeleton.as_ref()?.clips;
        let r = &self.roles;
        let tries: Vec<&Vec<String>> = match gait {
            Gait::Idle => vec![&r.idle],
            Gait::Walk => vec![&r.walk, &r.run],
            Gait::Run => vec![&r.run, &r.walk],
            Gait::Air => vec![&r.jump],
            Gait::Climb => vec![&r.climb, &r.jump],
            Gait::Hoist => vec![&r.hoist, &r.climb, &r.jump],
            Gait::Swim => vec![&r.swim, &r.tread, &r.idle],
            Gait::Tread => vec![&r.tread, &r.swim, &r.idle],
            Gait::Crouch => vec![&r.crouch, &r.walk],
        };
        let name = tries.into_iter().flatten().find(|n| clips.iter().any(|c| &c.name == *n))?;
        let natural = a.data.skeleton.as_ref().and_then(|s| s.clips.iter().find(|c| &c.name == name)).and_then(|c| c.pace);
        Some((name.clone(), natural.filter(|p| *p > 0.0)))
    }
}
