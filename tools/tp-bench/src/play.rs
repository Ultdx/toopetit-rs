//! `tp-bench play`: rough play, without a window: from a seed, a player walks and flies about a scene and uses every tool of `tp-app`
//! where the camera looks, through the world's functions its buttons call (dig, explode, shoot, fire, water, actor, spring, slice, undo,
//! redo, the weather's presets, a pause, the scene loaded again; and a body grabbed, which no button does yet). What it watches for: a
//! panic (of any thread), a pose that is no number, a step or a tool over 100 ms, the memory, bodies sunk in the static matter or fallen
//! out of the world. The renderer and the particle water (the GPU's) are not there.
//!   tp-bench play [--scenes=lab,dunes] [--minutes=3] [--seed=1] [--slow=100] [--actions] [--only=slice,grab] [--threads=0] [--until=step]
//!     [--no-keep] (an actor's slow parts' contacts written at each step, `VoxelContacts::keep_proxies` off)
//! With the water's and the columns' threads as the app has them, a run is not the same twice: `--threads=0` leaves them out.

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::Instant;

use glam::{DVec3, IVec3};
use tp_math::Mulberry32;
use tp_physics::ObjectId;
use tp_scene::models::{AddedModel, read_scene_model};
use tp_scene::{FsAssetSource, LoadedScene};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, UndoMode, VoxelWorld, WeatherPreset, WorldHitTarget};

use crate::given::load_scene;
use crate::{flag_value, has_flag};

const SCENES: &str = "lab,test-river,dunes,demo-load,test-landscape,test-city,big-city,test-castle";
const DIRS: [&str; 2] = [
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/exploration-demo/scenes"),
];
/// The tools and how often each is picked.
const TOOLS: &[(&str, u32)] = &[
    ("dig", 20),
    ("explode", 12),
    ("shoot", 14),
    ("fire", 6),
    ("water", 6),
    ("actor", 5),
    ("spring", 4),
    ("slice", 8),
    ("grab", 8),
    ("undo", 6),
    ("redo", 4),
    ("weather", 4),
    ("pause", 2),
    ("stop-springs", 1),
    ("far", 1),
];
/// The actors spawned at most.
const ACTORS: usize = 8;

/// The panics of every thread since the last look, with where they came from.
static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn watch_panics() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current().name().unwrap_or("?").to_string();
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let ours: Vec<&str> = trace.lines().map(str::trim).filter(|l| l.contains("tp_") && !l.contains("play::watch_panics")).take(10).collect();
        let text = format!("thread {thread}: {info}\n      {}", ours.join("\n      "));
        if let Ok(mut p) = PANICS.lock() {
            p.push(text);
        }
    }));
}

/// The process's memory (MB), as Windows tells it.
pub fn memory_mb() -> f64 {
    let out = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {}", std::process::id()), "/FO", "CSV", "/NH"]).output();
    let text = out.map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let last = text.trim().rsplit("\",\"").next().unwrap_or("").chars().filter(char::is_ascii_digit).collect::<String>();
    last.parse::<f64>().unwrap_or(0.0) / 1024.0
}

struct Player<'a> {
    loaded: &'a LoadedScene,
    models: &'a HashMap<&'static str, Option<AddedModel>>,
    args: &'a [String],
    w: VoxelWorld,
    rng: Mulberry32,
    home: DVec3,
    eye: DVec3,
    yaw: f64,
    pitch: f64,
    goal: DVec3,
    /// How far from home it goes (a scene without a terrain: as far as its things), what it looks at.
    range: f64,
    look_at: Option<DVec3>,
    /// How high over the ground it goes, how fast (m/s).
    over: f64,
    speed: f64,
    step: u64,
    next: u64,
    paused: u64,
    /// The tool held, how often it acts again (steps), until when.
    held: Option<(&'static str, u64, u64)>,
    grab: Option<(f64, u64)>,
    actors: usize,
    blasts: u32,
    reloaded: bool,
    slow_ms: f64,
    slow: Vec<(f64, u64, String)>,
    steps_ms: Vec<f32>,
    /// The steps' parts summed (ms): the stream (its static matter's view), the contacts, Rapier, the grains (outside, flight, collect,
    /// the flow's pass), the rest of the step; and what the renderer takes, outside it.
    sums: [f64; 10],
    last: VecDeque<String>,
    problems: Vec<String>,
    /// The bodies looked at before: in the static matter then or not.
    seen: HashMap<ObjectId, bool>,
    under: HashMap<ObjectId, (String, f64)>,
    /// The bodies' names, where each last rested, where it was first 1 m under that.
    paths: HashMap<ObjectId, (String, DVec3, Option<DVec3>)>,
    fallen: u64,
}

/// Where a player stays: around the camera's start on a terrain, else in the middle of the scene's static matter, as far as it goes.
fn grounds(w: &VoxelWorld) -> (DVec3, f64) {
    if w.terrain.job_ro.is_some() {
        return (w.focus, 40.0);
    }
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for o in w.objects.values().filter(|o| o.mode == Mode::Static) {
        let (a, b) = o.world_aabb();
        (lo, hi) = (lo.min(a), hi.max(b));
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (w.focus, 10.0);
    }
    let c = (lo + hi) * 0.5;
    (DVec3::new(c.x, w.focus.y, c.z), (0.4 * (hi.x - lo.x).min(hi.z - lo.z)).clamp(2.0, 40.0))
}

fn world_of(loaded: &LoadedScene, threads: bool, args: &[String]) -> VoxelWorld {
    let mut w = VoxelWorld::from_loaded_scene(loaded);
    w.blast_loose = 0.1;
    // (the granular flow on, as `tp-app` starts)
    w.granular_flow = true;
    w.physics.contacts.keep_proxies &= !has_flag(args, "no-keep");
    // (the granular flow as the world has it, off or on (`TP_FLOW=off`, `on`), or on at a budget a pass, checks and collected cells
    // (`TP_FLOW=600,10000`); its falls flown as the oracle's grains with `TP_FLOW_FLY`)
    match std::env::var("TP_FLOW").ok().as_deref() {
        Some("off") => w.granular_flow = false,
        Some("on") => w.granular_flow = true,
        Some(b) => {
            let n: Vec<usize> = b.split(',').filter_map(|v| v.parse().ok()).collect();
            if let [checks, collects] = n[..] {
                w.granular.relaxation.budget = Some((checks, collects));
                w.granular_flow = true;
            }
        }
        None => {}
    }
    if std::env::var("TP_FLOW_FLY").is_ok() {
        w.granular.relaxation.cells_fall = false;
    }
    w.granular.timed = true;
    if threads {
        w.play_water(loaded, tp_world::WATER_SPEED);
        w.terrain.start_pool(1);
    }
    w
}

impl<'a> Player<'a> {
    fn new(loaded: &'a LoadedScene, models: &'a HashMap<&'static str, Option<AddedModel>>, args: &'a [String], seed: u32) -> Self {
        let w = world_of(loaded, !threads_off(args), args);
        let (home, range) = grounds(&w);
        let start = w.focus;
        Self {
            loaded,
            models,
            args,
            w,
            rng: Mulberry32::from_u32(seed),
            home,
            range,
            look_at: None,
            eye: start,
            yaw: 0.0,
            pitch: -0.3,
            goal: home,
            over: 1.7,
            speed: 4.0,
            step: 0,
            next: 30,
            paused: 0,
            held: None,
            grab: None,
            actors: 0,
            blasts: 0,
            reloaded: false,
            slow_ms: flag_value(args, "slow").and_then(|s| s.parse().ok()).unwrap_or(100.0),
            slow: Vec::new(),
            steps_ms: Vec::new(),
            sums: [0.0; 10],
            last: VecDeque::new(),
            problems: Vec::new(),
            seen: HashMap::new(),
            under: HashMap::new(),
            paths: HashMap::new(),
            fallen: 0,
        }
    }

    fn r(&mut self) -> f64 {
        self.rng.next_f64()
    }

    fn forward(&self) -> DVec3 {
        let ((sy, cy), (sp, cp)) = (self.yaw.sin_cos(), self.pitch.sin_cos());
        DVec3::new(sy * cp, sp, -cy * cp)
    }

    fn note(&mut self, what: String) {
        if has_flag(self.args, "actions") {
            println!("    {}: {what}", self.step);
        }
        self.last.push_back(format!("{}: {what}", self.step));
        if self.last.len() > 8 {
            self.last.pop_front();
        }
    }

    fn problem(&mut self, what: String) {
        let after = self.last.iter().cloned().collect::<Vec<_>>().join(" | ");
        if self.problems.len() < 40 {
            println!("  !! step {}: {what}\n     after {after}", self.step);
        }
        self.problems.push(what);
    }

    /// A tool's or a step's time, noted when it is long.
    fn timed(&mut self, t: Instant, what: &str) {
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if ms > self.slow_ms {
            let s = &self.w.stats;
            let parts = format!("stream {:.0}, physics {:.0}, islands {:.0}, blast {:.0}", s.stream_ms, s.physics.total_ms, s.islands_ms, s.last_blast_ms);
            let before = self.last.back().cloned().unwrap_or_default();
            self.slow.push((ms, self.step, format!("{what} ({parts}) after {before}")));
        }
    }

    /// A step toward the goal, over the ground under it; another goal once there.
    fn walk(&mut self) {
        let to = (self.goal - self.eye) * DVec3::new(1.0, 0.0, 1.0);
        if to.length() < 0.5 {
            let (a, d) = (self.r() * std::f64::consts::TAU, self.range * (0.1 + 0.9 * self.r()));
            self.goal = self.home + DVec3::new(a.cos() * d, 0.0, a.sin() * d);
            (self.over, self.speed) = if self.r() < 0.6 { (1.7, 4.0) } else { (3.0 + 9.0 * self.r(), 12.0) };
        } else {
            self.eye += to.normalize() * (self.speed * FIXED_DT).min(to.length());
        }
        if self.step % 6 == 0 {
            let from = self.eye + DVec3::new(0.0, 3.0, 0.0);
            if let Some(h) = self.w.raycast(from, DVec3::NEG_Y, 80.0) {
                self.eye.y += ((h.point.y + self.over - self.eye.y) * 0.3).clamp(-1.0, 1.0);
            }
        }
        if let Some(p) = self.look_at {
            let d = (p - self.eye).normalize_or_zero();
            self.yaw = d.x.atan2(-d.z);
            self.pitch = d.y.clamp(-1.0, 1.0).asin();
        }
        self.w.focus = self.eye;
    }

    /// The camera turned to what its ray meets: half of the time an object nearby, else anywhere under the horizon.
    fn aim(&mut self) {
        for _ in 0..6 {
            self.turn();
            self.look_at = self.w.raycast(self.eye, self.forward(), 60.0).map(|h| h.point);
            if self.look_at.is_some() {
                return;
            }
        }
    }

    fn turn(&mut self) {
        let near: Vec<DVec3> = self
            .w
            .objects
            .values()
            .filter(|o| o.volume.solid_count > 0)
            .map(|o| {
                let (lo, hi) = o.world_aabb();
                (lo + hi) * 0.5
            })
            .filter(|c| ((*c - self.eye).length() - 9.0).abs() < 8.0)
            .collect();
        if !near.is_empty() && self.r() < 0.5 {
            let k = (self.r() * near.len() as f64) as usize;
            let d = (near[k.min(near.len() - 1)] - self.eye).normalize_or_zero();
            self.yaw = d.x.atan2(-d.z);
            self.pitch = d.y.clamp(-1.0, 1.0).asin();
        } else {
            self.yaw += (self.r() - 0.5) * 2.5;
            self.pitch = -0.05 - 0.9 * self.r();
        }
    }

    /// The next thing done: a tool, once or held.
    fn decide(&mut self) {
        let only: Vec<&str> = flag_value(self.args, "only").map(|s| s.split(',').collect()).unwrap_or_default();
        let list: Vec<_> = TOOLS.iter().filter(|(t, _)| only.is_empty() || only.contains(t)).collect();
        let mut k = self.r() * list.iter().map(|t| f64::from(t.1)).sum::<f64>();
        let tool = list.iter().find(|t| {
            k -= f64::from(t.1);
            k < 0.0
        });
        let tool = tool.or(list.last()).map_or("dig", |t| t.0);
        self.aim();
        let long = 20 + (self.r() * 100.0) as u64;
        self.held = match tool {
            "dig" => Some((tool, 12, self.step + long)),
            "shoot" => Some((tool, 8, self.step + long)),
            "undo" | "redo" if self.r() < 0.5 => Some((tool, 10, self.step + long / 2)),
            "explode" if self.r() < 0.4 => Some((tool, 20, self.step + long)),
            _ => None,
        };
        self.use_tool(tool);
        self.next = self.step + 10 + long + (self.r() * 60.0) as u64;
    }

    fn use_tool(&mut self, tool: &'static str) {
        let t = Instant::now();
        let what = self.tool(tool);
        self.note(what);
        self.timed(t, tool);
    }

    fn tool(&mut self, tool: &'static str) -> String {
        let (eye, fwd) = (self.eye, self.forward());
        let reach = match tool {
            "explode" => 120.0,
            "slice" | "grab" => 20.0,
            _ => 80.0,
        };
        let hit = self.w.raycast(eye, fwd, reach);
        let at = hit.as_ref().map(|h| format!("{:?} at {:.2} m, ({:.2}, {:.2}, {:.2})", h.target, h.distance_m, h.point.x, h.point.y, h.point.z)).unwrap_or("nothing".into());
        match (tool, hit) {
            ("dig", Some(h)) => {
                self.w.apply_command(Command::Dig { center: h.point, radius_m: 0.28, material: None });
            }
            ("explode", Some(h)) => {
                self.blasts += 1;
                self.w.apply_command(Command::Explode { center: h.point, radius_m: 0.65, force: 1600.0, ignite: false, seed: self.blasts });
            }
            ("shoot", _) => self.bullet(eye, fwd),
            ("fire", Some(h)) => {
                self.w.apply_command(Command::Ignite { center: h.point, radius_m: 0.5 });
            }
            ("water", Some(h)) => {
                self.w.apply_command(Command::WaterPour { wx: h.point.x, wz: h.point.z, volume_m3: 0.6 });
            }
            ("actor", _) => return format!("actor: {}", self.actor(eye, fwd)),
            ("spring", _) => return format!("spring: {:?}", self.w.spring_tool(eye, fwd, 200.0)),
            ("stop-springs", _) => {
                self.w.stop_user_springs();
            }
            ("slice", Some(h)) => {
                let (WorldHitTarget::StaticObject(object) | WorldHitTarget::DynamicBody(object)) = h.target else { return format!("slice: {at}") };
                let right = DVec3::new(self.yaw.cos(), 0.0, self.yaw.sin());
                let (sin, cos) = ((self.r() * 4.0).floor() * std::f64::consts::FRAC_PI_4).sin_cos();
                let normal = right * cos + right.cross(fwd) * sin;
                let name = self.w.objects.get(object).map(|o| o.name.clone()).unwrap_or_default();
                return match self.w.apply_command(Command::Slice { object, point: h.point, normal, apart_mps: 0.4 }) {
                    CommandOutcome::Sliced(r) => format!("slice: {name} into {}", r.pieces.len()),
                    CommandOutcome::Refused(why) => format!("slice: {name} refused ({why})"),
                    r => format!("slice: {name}: {r:?}"),
                };
            }
            ("grab", Some(h)) => {
                let WorldHitTarget::DynamicBody(object) = h.target else { return format!("grab: {at}") };
                let Some(o) = self.w.objects.get(object) else { return "grab: gone".into() };
                let local_point = o.rotation.conjugate() * (h.point - o.position);
                let r = self.w.apply_command(Command::GrabStart { object, local_point, target: h.point, max_force: 2000.0 });
                self.grab = Some((h.distance_m, self.step + 40 + (self.r() * 120.0) as u64));
                return format!("grab: {at}: {r:?}");
            }
            ("undo", _) => return format!("undo: {:?}", short(&self.w.apply_command(Command::Undo { mode: UndoMode::Live }))),
            ("redo", _) => return format!("redo: {:?}", short(&self.w.apply_command(Command::Redo))),
            ("weather", _) => {
                use WeatherPreset::*;
                let p = [Clear, Cloudy, Overcast, Rain, Storm, Snow, Blizzard][(self.r() * 7.0) as usize % 7];
                self.w.apply_command(Command::Weather(p.command()));
                return format!("weather: {}", p.name());
            }
            ("pause", _) => {
                self.paused = self.step + 30 + (self.r() * 90.0) as u64;
            }
            // (a long flight: over 512 m, the physics' origin shifts)
            ("far", _) if self.w.terrain.job_ro.is_some() => {
                let a = self.r() * std::f64::consts::TAU;
                self.home += DVec3::new(a.cos(), 0.0, a.sin()) * 620.0;
                (self.goal, self.over, self.speed) = (self.home, 12.0, 60.0);
                self.look_at = None;
            }
            _ => return format!("{tool}: nothing there"),
        }
        format!("{tool}: {at}")
    }

    /// The Actor tool (`tp-app`'s `use_actor_tool`): its model read when the scene has none.
    fn actor(&mut self, eye: DVec3, fwd: DVec3) -> String {
        if self.actors >= ACTORS {
            return "enough of them".into();
        }
        for &(model, ..) in tp_world::ACTOR_TOOL_MODELS {
            if self.w.knows_model(model) {
                break;
            }
            if self.models.get(model).and_then(Option::as_ref).is_some_and(|m| self.w.add_model(m).is_ok()) {
                break;
            }
        }
        self.actors += 1;
        let id = format!("panel-actor-{}", self.actors);
        format!("{:?}", self.w.actor_tool(eye, fwd, &id, self.yaw))
    }

    /// A bullet through what it meets within 35 m (`tp-app`'s `step_bullets`, its flight at once).
    fn bullet(&mut self, eye: DVec3, fwd: DVec3) {
        let (full, mut t) = (1.2 + 4.0 * 0.55, 0.0f64);
        let mut energy: f64 = full;
        for _ in 0..2 {
            let Some(h) = self.w.raycast(eye + fwd * t, fwd, 35.0 - t) else { return };
            let object = match h.target {
                WorldHitTarget::DynamicBody(o) | WorldHitTarget::StaticObject(o) | WorldHitTarget::ActorPart(o) => Some(o),
                WorldHitTarget::Terrain { .. } => None,
            };
            let radius_m = 0.04 * (0.7 + 4.0 * 0.08);
            self.w.apply_command(Command::Bullet { point: h.point, direction: fwd, radius_m, energy: full * (energy / full).max(0.25), impulse: 0.25 + 4.0 * 0.12, object });
            energy *= 0.55;
            t += h.distance_m + 0.02;
        }
    }

    /// What the app takes from the world for its renderer, every frame.
    fn drawn(&mut self) {
        let w = &mut self.w;
        let edits = w.take_terrain_edits();
        if !edits.is_empty() {
            w.ground_over(&edits, 0.5);
        }
        for (oid, keys) in w.take_regional_edits() {
            w.brick_contents(oid, &keys);
        }
        w.take_effects();
        w.fire_records();
        w.take_basin_draws(false);
        w.take_water_draws(false, 384);
        w.take_water_draws(true, 384);
        w.particle_segments();
        w.jets();
    }

    /// The bodies: their poses numbers; none sunk in the static matter since the last look (its cells, eight at random, six in it).
    fn look(&mut self) {
        let mut bad = Vec::new();
        for (oid, o) in &self.w.objects {
            if !(o.position.is_finite() && o.rotation.is_finite()) {
                bad.push(format!("{} has no number for a pose: {:?} {:?}", o.name, o.position, o.rotation));
            }
            if let Some(rb) = o.body.and_then(|h| self.w.physics.bodies.get(h)) {
                if !(rb.linvel().is_finite() && rb.angvel().is_finite()) {
                    bad.push(format!("{} has no number for a speed", o.name));
                }
            }
            let _ = oid;
        }
        if !bad.is_empty() {
            let n = bad.len();
            self.problem(format!("{} ({n} of them)", bad[0]));
        }
        if self.step % 30 != 0 {
            return;
        }
        let mut sunk = Vec::new();
        let mut cur = self.w.static_matter.cursor();
        let mut rng = Mulberry32::from_u32(self.step as u32);
        for (oid, o) in &self.w.objects {
            let Some(rb) = o.body.and_then(|h| self.w.physics.bodies.get(h)) else { continue };
            if o.mode != Mode::Rigid || rb.is_sleeping() && self.seen.contains_key(&oid) {
                continue;
            }
            let (lo, hi) = o.world_aabb();
            if !lo.is_finite() || !hi.is_finite() {
                continue;
            }
            cur.prepare(lo, hi, true, |_| false, false);
            let d = o.volume.dims;
            let (mut cells, mut within, mut by) = (0, 0, String::new());
            for _ in 0..80 {
                let mut k = |n: i32| (rng.next_f64() * f64::from(n)) as i32;
                let c = IVec3::new(k(d.x), k(d.y), k(d.z));
                if o.volume.get(c.x, c.y, c.z) == 0 {
                    continue;
                }
                let p = o.position + o.rotation * ((c.as_dvec3() + 0.5) * 0.01);
                cells += 1;
                if cur.at(p.x, p.y, p.z) != 0 {
                    within += 1;
                    by = cur.contact(p, None, 100.0).map_or(by, |c| match c.object.filter(|_| !c.is_column).and_then(|o| self.w.objects.get(o)) {
                        Some(x) => x.name.clone(),
                        None => "the terrain".into(),
                    });
                }
                if cells == 8 {
                    break;
                }
            }
            cur.wide();
            let is = cells >= 4 && within * 4 >= cells * 3;
            let was = self.seen.insert(oid, is);
            if is && was == Some(false) {
                let (v, c) = (rb.linvel().length(), &self.w.physics.contacts);
                let h = o.body.unwrap();
                let points = c.points_cache.get(&h).map(|p| p.local.len());
                let held = c.last.get(&h).map_or(0, |l| l.samples.len());
                let mid = (lo + hi) * 0.5 - self.w.terrain.origin;
                let m = tp_physics::COLUMN_METRES;
                let key = ((mid.x / m).floor() as i32, (mid.z / m).floor() as i32);
                let column = self.w.terrain.columns.contains_key(&key);
                sunk.push((
                    oid,
                    format!(
                        "{} sunk in {by} at ({:.2}, {:.2}, {:.2}), {v:.1} m/s, {} cells, {d}, contact points {points:?}, touching {held}, its column there: {column}",
                        o.name, o.position.x, o.position.y, o.position.z, o.volume.solid_count
                    ),
                ));
            }
        }
        drop(cur);
        for (oid, what) in sunk {
            if !self.under.contains_key(&oid) {
                self.under.insert(oid, (what.clone(), 0.0));
                self.problem(what);
            }
        }
        let mut gone = Vec::new();
        for (oid, o) in self.w.objects.iter().filter(|(_, o)| o.body.is_some() && o.mode == Mode::Rigid) {
            let p = self.paths.entry(oid).or_insert_with(|| (o.name.clone(), o.position, None));
            if p.2.is_none() && o.position.y < p.1.y - 1.0 {
                p.2 = Some(o.position);
            } else if o.velocity.length() < 0.3 {
                (p.1, p.2) = (o.position, None);
            }
        }
        let w = &self.w;
        self.paths.retain(|&oid, p| {
            let there = w.objects.get(oid).is_some_and(|o| o.position.y > w.kill_y);
            if !there && p.2.is_some() {
                gone.push(format!("{} (at rest at {:.2}, under it at {:.2})", p.0, p.1, p.2.unwrap()));
            }
            there
        });
        if self.w.stats.fallen > self.fallen {
            let n = self.w.stats.fallen - self.fallen;
            self.fallen = self.w.stats.fallen;
            gone.truncate(4);
            self.problem(format!("{n} bodies fell out of the world: {}", gone.join(", ")));
        }
    }

    /// The objects whose names hold `TP_WATCH`, from step `TP_WATCH_FROM` on: their state each step, and the share of 64 of their cells
    /// (the same each step) the static matter holds.
    fn watch(&mut self) {
        let Ok(name) = std::env::var("TP_WATCH") else { return };
        let from: u64 = std::env::var("TP_WATCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if self.step < from {
            return;
        }
        let mut cur = self.w.static_matter.cursor();
        for (oid, o) in self.w.objects.iter().filter(|(_, o)| o.name.contains(name.as_str())) {
            let (lo, hi) = o.world_aabb();
            let rb = o.body.and_then(|h| self.w.physics.bodies.get(h));
            let mut rng = Mulberry32::from_u32(7);
            let d = o.volume.dims;
            let (mut cells, mut within) = (0, 0);
            if lo.is_finite() && hi.is_finite() {
                cur.prepare(lo, hi, true, |_| false, false);
                for _ in 0..4000 {
                    let mut k = |n: i32| (rng.next_f64() * f64::from(n)) as i32;
                    let c = IVec3::new(k(d.x), k(d.y), k(d.z));
                    if o.volume.get(c.x, c.y, c.z) == 0 {
                        continue;
                    }
                    let p = o.position + o.rotation * ((c.as_dvec3() + 0.5) * 0.01);
                    cells += 1;
                    within += usize::from(cur.at(p.x, p.y, p.z) != 0);
                    if cells == 64 {
                        break;
                    }
                }
                cur.wide();
            }
            let enabled = o.body.and_then(|h| self.w.physics.contacts.enabled_count.get(&h).copied());
            let born = self.w.physics.filter_meta.get(&oid).map(|m| m.born_tick);
            println!(
                "    watch {} (tick {}) {:?} {}: {:?} body {} asleep {} at {:.3} turned {:.3} speed {:.2}, box {:.2}..{:.2}, {} cells, {within}/{cells} in static matter, freed {:?} rest {:?}; felled {}, damped {}, contacts on {enabled:?}, born {born:?}",
                self.step,
                self.w.tick,
                oid,
                o.name,
                o.mode,
                rb.is_some(),
                rb.is_some_and(|b| b.is_sleeping()),
                o.position,
                o.rotation,
                o.velocity.length(),
                lo,
                hi,
                o.volume.solid_count,
                o.freed,
                o.rest_at.map(|r| r.2),
                o.felled,
                o.damped.is_some()
            );
        }
    }

    fn frame(&mut self) {
        self.walk();
        if let Some((tool, every, until)) = self.held {
            if self.step >= until {
                self.held = None;
            } else if self.step % every == 0 {
                self.use_tool(tool);
            }
        }
        if let Some((dist, until)) = self.grab {
            if self.step >= until {
                self.w.apply_command(Command::GrabRelease);
                self.grab = None;
            } else {
                let lift = DVec3::new(0.0, 0.6, 0.0);
                self.w.apply_command(Command::GrabMove { target: self.eye + self.forward() * dist + lift });
            }
        }
        if self.step >= self.next {
            self.decide();
        }
        if self.step >= self.paused {
            let t = Instant::now();
            self.w.step(FIXED_DT);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            self.steps_ms.push(ms as f32);
            let st = &self.w.stats;
            let g = st.granular_parts;
            let parts = [st.stream_ms, st.statics_ms, st.physics.contacts_ms, st.physics.rapier_ms, g[0], g[1], g[2], g[3]];
            for (sum, part) in self.sums.iter_mut().zip(parts) {
                *sum += part;
            }
            self.sums[8] += ms - st.stream_ms - st.physics.contacts_ms - st.physics.rapier_ms - st.granular_ms;
            self.timed(t, "step");
        }
        self.watch();
        let t = Instant::now();
        self.drawn();
        self.sums[9] += t.elapsed().as_secs_f64() * 1000.0;
        self.timed(t, "what the renderer takes");
        if self.step % 5 == 0 {
            self.look();
        }
        let panics: Vec<String> = PANICS.lock().map(|mut p| p.drain(..).collect()).unwrap_or_default();
        for p in panics {
            self.problem(format!("PANIC, {p}"));
        }
        self.step += 1;
    }

    /// F5: the scene loaded again.
    fn reload(&mut self) {
        let t = Instant::now();
        let w = world_of(self.loaded, !threads_off(self.args), self.args);
        tp_render::drop_later(std::mem::replace(&mut self.w, w));
        self.seen.clear();
        self.under.clear();
        self.fallen = 0;
        self.actors = 0;
        self.grab = None;
        self.paths.clear();
        self.look_at = None;
        (self.home, self.range) = grounds(&self.w);
        (self.eye, self.goal) = (self.w.focus, self.home);
        self.reloaded = true;
        self.note(format!("the scene loaded again ({:.0} ms)", t.elapsed().as_secs_f64() * 1000.0));
    }

    fn counts(&self) -> String {
        let (w, s) = (&self.w, &self.w.stats);
        format!(
            "{:>5.0} MB, {} objects, {} bodies ({} awake), {} colliders, {} columns, {} water tiles, {} grains, {} burning",
            memory_mb(),
            w.objects.len(),
            w.physics.bodies.len(),
            s.physics.awake_bodies,
            w.physics.colliders.len(),
            w.terrain.columns.len(),
            w.water.tiles.len(),
            s.grain_count,
            s.burning_bricks
        )
    }
}

fn threads_off(args: &[String]) -> bool {
    flag_value(args, "threads") == Some("0")
}

fn short(o: &CommandOutcome) -> String {
    match o {
        CommandOutcome::Refused(why) => format!("refused ({why})"),
        CommandOutcome::Undone(n) => format!("undone {n}"),
        CommandOutcome::Redone(n) => format!("redone {n}"),
        _ => "done".into(),
    }
}

pub fn run(args: &[String]) -> ExitCode {
    watch_panics();
    let minutes: f64 = flag_value(args, "minutes").and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let seed: u32 = flag_value(args, "seed").and_then(|s| s.parse().ok()).unwrap_or(1);
    let steps = flag_value(args, "until").and_then(|s| s.parse().ok()).unwrap_or((minutes * 3600.0) as u64);
    // (read first: the app reads them on a thread of their own)
    let mut models: HashMap<&'static str, Option<AddedModel>> = HashMap::new();
    for &(model, _, scene) in tp_world::ACTOR_TOOL_MODELS {
        models.insert(model, read_scene_model(scene, model, &FsAssetSource::new(Path::new(DIRS[0]))).ok().flatten());
    }
    let mut summary = Vec::new();
    for scene in flag_value(args, "scenes").unwrap_or(SCENES).split(',') {
        let Some(dir) = DIRS.iter().find(|d| scene == crate::given::LAND || Path::new(d).join(format!("{scene}.json")).is_file()) else {
            println!("=== {scene}: not found");
            continue;
        };
        let source = FsAssetSource::new(Path::new(dir));
        println!("=== {scene}, seed {seed}, {steps} steps");
        let t = Instant::now();
        let loaded = match catch_unwind(AssertUnwindSafe(|| load_scene(scene, &source))) {
            Ok(Ok(l)) => l,
            Ok(Err(e)) => {
                println!("  not loaded: {e}");
                continue;
            }
            Err(_) => {
                println!("  !! PANIC at its load: {:?}", PANICS.lock().map(|mut p| p.drain(..).collect::<Vec<_>>()));
                continue;
            }
        };
        let mut p = Player::new(&loaded, &models, args, seed);
        println!("  loaded in {:.1} s; {}", t.elapsed().as_secs_f64(), p.counts());
        let t = Instant::now();
        let ended = catch_unwind(AssertUnwindSafe(|| {
            while p.step < steps {
                // (a world running away stops here: it never holds the computer)
                let (bodies, s) = (p.w.physics.bodies.len(), t.elapsed().as_secs_f64());
                if bodies > 3000 || s > 600.0 {
                    p.problem(format!("RUNAWAY, the run stopped: {bodies} bodies, {} objects, {s:.0} s in", p.w.objects.len()));
                    return;
                }
                if p.step == steps / 2 && !p.reloaded {
                    p.reload();
                    // (the parts summed from here, as the world's counters: since the reload)
                    p.sums = [0.0; 10];
                }
                p.frame();
                if p.step % 1800 == 0 {
                    println!("  {:>4} s: {}", p.step / 60, p.counts());
                }
            }
        }));
        if ended.is_err() {
            let panics: Vec<String> = PANICS.lock().map(|mut q| q.drain(..).collect()).unwrap_or_default();
            p.problem(format!("PANIC, the run stopped: {}", panics.join("\n")));
        }
        p.steps_ms.sort_by(f32::total_cmp);
        let q = |f: f64| p.steps_ms.get((f * (p.steps_ms.len().max(1) - 1) as f64) as usize).copied().unwrap_or(0.0);
        let line = format!(
            "{scene} seed {seed}: {} steps in {:.0} s; step p50 {:.1}, p99 {:.1}, max {:.0} ms; {} over {:.0} ms; {} problems",
            p.step,
            t.elapsed().as_secs_f64(),
            q(0.5),
            q(0.99),
            q(1.0),
            p.slow.len(),
            p.slow_ms,
            p.problems.len()
        );
        println!("  {line}");
        let [stream, statics, contacts, rapier, outside, flight, collect, pass, rest, drawn] = p.sums.map(|v| v / 1000.0);
        let (st, g) = (&p.w.granular.relaxation.stats, &p.w.granular);
        println!(
            "    the steps' parts since the reload (s): stream {stream:.1} (static view {statics:.1}), contacts {contacts:.1}, Rapier {rapier:.1}, grains {:.1}              (outside {outside:.1}, flight {flight:.1}, collect {collect:.1}, flow {pass:.1}), the rest {rest:.1}; what the renderer takes {drawn:.1}",
            outside + flight + collect + pass,
        );
        println!(
            "    since the reload: {} checks, {} moved, {} slid, {} crumbled, {} fell as cells; {} grains spawned, {} points marched ({:.1} s), {} deposits              ({:.1} s), {} cells laid",
            st.checks,
            st.moved,
            st.slid,
            st.crumbled,
            st.fell_as_cells,
            g.flown.spawned,
            g.flown.marched,
            g.flight_ms[0] / 1e3,
            g.flown.deposits,
            g.flight_ms[1] / 1e3,
            g.flown.deposited
        );
        println!(
            "    the grains' steps since the reload: waiting {} ({:.1} s), in flight {} ({:.1} s), at their flight's end {} ({:.1} s); the bodies listed {:.1} s",
            g.flight_steps[0],
            g.flight_ms[2] / 1e3,
            g.flight_steps[1],
            g.flight_ms[3] / 1e3,
            g.flight_steps[2],
            g.flight_ms[4] / 1e3,
            g.flight_ms[5] / 1e3
        );
        p.slow.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ms, step, what) in p.slow.iter().take(12) {
            println!("    {ms:>6.0} ms at step {step}: {what}");
        }
        summary.push(line);
        if ended.is_err() {
            // (a world a panic left half written is not dropped: its drop may panic too)
            std::mem::forget(p);
        }
    }
    println!("=== all");
    for l in &summary {
        println!("  {l}");
    }
    ExitCode::SUCCESS
}
