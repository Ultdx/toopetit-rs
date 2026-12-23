//! `tp-bench dig`: large destruction, repeatable. Three scripts, each on a scene of the engine:
//!
//! - `tunnel` (`mountains`): a gallery 2.4 m wide bored through rock, half a metre a stroke, the eye behind the face;
//! - `shock` (`mountains`): blasts of 2.5 m side by side, one every quarter of a second;
//! - `slices` (`mountains`): a gallery 2 m wide and 2.5 m high cut 10 cm at a time, as a game digs it, every 8 steps: six boxes under one another make its arch,
//!   of the ground's matters only;
//! - `blade` (`test-forest`): a disc 8 m wide and 12 cm thick swung upright through the trees and the ground, 6 m further each time.
//!
//! What each costs, by part: the command, the world's step (its islands, its grains), what is handed to the renderer, the frame and the
//! card; the longest of each; the memory. `--cpu`: the world alone, on this thread, its matter hashed at the end (two programs that cut
//! alike print the same digest). `--net`: a server and one client in memory, the bytes sent and the longest backlog.
//!
//! `tp-bench dig [--cases=tunnel,slices,shock,blade] [--cpu | --net] [--strokes=24] [--every=12] [--after=120] [--scale=1] [--csv=path]
//! [--shots=folder] [--width=1280] [--height=720] [--rounds=1]`
//!
//! `--cpu --pool=N`: with the threads that make a game's columns (0: as many as a game has), which are there when it is drawn. What they
//! bring, and when, changes from one run to the next: without them, two runs are the same.

use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use glam::DVec3;
use tp_game::sync::WorldSync;
use tp_net::{ClientOptions, MemoryHub, NetClient, NetServer, ServerOptions};
use tp_render::{Camera, GpuContext, OffscreenTarget, VoxelRenderer};
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

use crate::{flag_value, has_flag};

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Tunnel,
    Slices,
    Shock,
    Blade,
}

impl Case {
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "tunnel" => Self::Tunnel,
            "slices" => Self::Slices,
            "shock" => Self::Shock,
            "blade" => Self::Blade,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Tunnel => "tunnel",
            Self::Slices => "slices",
            Self::Shock => "shock",
            Self::Blade => "blade",
        }
    }

    fn scene(self) -> &'static str {
        match self {
            Self::Tunnel | Self::Slices | Self::Shock => "mountains",
            Self::Blade => "test-forest",
        }
    }

    /// Strokes, and the steps between two of them.
    fn pace(self) -> (usize, usize) {
        match self {
            Self::Tunnel => (24, 12),
            Self::Slices => (40, 8),
            Self::Shock => (6, 15),
            Self::Blade => (8, 20),
        }
    }
}

/// A script laid on its scene's ground: every stroke's place is known before the first.
struct Script {
    case: Case,
    strokes: usize,
    every: usize,
    scale: f64,
    start: DVec3,
    way: DVec3,
}

impl Script {
    fn new(case: Case, loaded: &LoadedScene, w: &VoxelWorld, args: &[String]) -> Self {
        let number = |name: &str| flag_value(args, name).and_then(|s| s.parse::<usize>().ok());
        let (strokes, every) = case.pace();
        let c = loaded.description.camera.as_ref().expect("a scene with a camera");
        let yaw = c.yaw;
        let flat = DVec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let at = DVec3::from_array(c.target) + if case == Case::Shock { flat * 6.0 } else { DVec3::ZERO };
        let start = DVec3::new(at.x, w.terrain.ground_height_m(at.x, at.z), at.z);
        Self {
            case,
            strokes: number("strokes").unwrap_or(strokes),
            every: number("every").unwrap_or(every).max(1),
            scale: flag_value(args, "scale").and_then(|s| s.parse().ok()).unwrap_or(1.0),
            start,
            way: match case {
                Case::Tunnel => (flat - DVec3::Y * 0.3).normalize(),
                // (along the grid, as the boxes are)
                Case::Slices if flat.x.abs() > flat.z.abs() => DVec3::X * flat.x.signum(),
                Case::Slices => DVec3::Z * flat.z.signum(),
                _ => flat,
            },
        }
    }

    /// What stroke `k` asks for.
    fn commands(&self, w: &VoxelWorld, k: usize) -> Vec<Command> {
        if self.case != Case::Slices {
            return vec![self.command(w, k)];
        }
        // (bottom, top and half-width, cm; its floor 3 m under the ground where it starts)
        const ARCH: [(i32, i32, i32); 6] = [(0, 190, 100), (190, 210, 94), (210, 225, 83), (225, 237, 69), (237, 245, 50), (245, 250, 30)];
        let ground: Vec<u8> = (1..w.palette.materials().len().min(256)).map(|m| m as u8).collect();
        let at = self.start - DVec3::Y * 3.0 + self.way * (k as f64 * 0.1);
        let side = self.way.cross(DVec3::Y);
        ARCH.map(|(low, high, half)| {
            let a = at + DVec3::Y * (f64::from(low) * 0.01) - side * (f64::from(half) * 0.01);
            let b = at + DVec3::Y * (f64::from(high) * 0.01) + side * (f64::from(half) * 0.01) + self.way * 0.1;
            Command::ModifyVolume {
                shape: ModifyShape::Box { min: a.min(b).to_array(), max: a.max(b).to_array() },
                op: ModifyOp::Remove,
                material: 0,
                only_materials: Some(ground.clone()),
                undo: UndoMode::None,
                targets: None,
            }
        })
        .into()
    }

    fn command(&self, w: &VoxelWorld, k: usize) -> Command {
        let cut = |center: DVec3, normal: DVec3, half_width_m: f64, half_thickness_m: f64| Command::ModifyVolume {
            shape: ModifyShape::Blade { center: center.to_array(), normal: normal.to_array(), half_width_m, half_thickness_m },
            op: ModifyOp::Remove,
            material: 0,
            only_materials: None,
            undo: UndoMode::None,
            targets: None,
        };
        let s = self.scale;
        match self.case {
            Case::Slices => unreachable!("several boxes: `commands`"),
            Case::Tunnel => cut(self.start + DVec3::Y * 0.8 + self.way * (k as f64 * 0.5), self.way, 1.2 * s, 0.275),
            Case::Shock => {
                let a = k as f64 * std::f64::consts::TAU / self.strokes as f64;
                let p = self.start + DVec3::new(a.cos(), 0.0, a.sin()) * 4.0 * s;
                let y = w.terrain.ground_height_m(p.x, p.z);
                Command::Explode { center: DVec3::new(p.x, y, p.z), radius_m: 2.5 * s, force: 1600.0, ignite: false, seed: k as u32 + 1 }
            }
            Case::Blade => {
                let p = self.start + self.way * (k as f64 * 6.0 * s);
                let y = w.terrain.ground_height_m(p.x, p.z) + 1.5;
                // (upright along the way, leaning a little: no plane of the grid)
                let side = self.way.cross(DVec3::Y).normalize();
                cut(DVec3::new(p.x, y, p.z), (side + DVec3::Y * 0.12).normalize(), 4.0 * s, 0.06)
            }
        }
    }

    /// Where the eye is once `done` strokes (a share of one too) are made, and what it looks at.
    fn eye(&self, w: &VoxelWorld, done: f64) -> (DVec3, DVec3) {
        let side = self.way.cross(DVec3::Y).normalize();
        match self.case {
            Case::Slices => {
                let face = self.start - DVec3::Y * 1.6 + self.way * (done * 0.1);
                (face - self.way * 2.6, face)
            }
            Case::Tunnel => {
                let face = self.start + DVec3::Y * 0.8 + self.way * (done * 0.5);
                (face - self.way * 2.6 + DVec3::Y * 0.3, face)
            }
            Case::Shock => {
                let p = self.start - self.way * 12.0 * self.scale;
                let y = w.terrain.ground_height_m(p.x, p.z).max(self.start.y) + 2.0;
                (DVec3::new(p.x, y, p.z), self.start)
            }
            Case::Blade => {
                let p = self.start + self.way * (done * 6.0 * self.scale - 9.0) + side * 1.5;
                (DVec3::new(p.x, w.terrain.ground_height_m(p.x, p.z) + 1.7, p.z), self.start + self.way * (done * 6.0 * self.scale) + DVec3::Y)
            }
        }
    }
}

/// What a series of milliseconds says: its mean, its 95th percentile, its longest.
#[derive(Default)]
struct Series(Vec<f64>);

impl Series {
    fn told(&self) -> String {
        if self.0.is_empty() {
            return "-".into();
        }
        let mut v = self.0.clone();
        v.sort_by(f64::total_cmp);
        format!("{:7.2} / {:7.2} / {:7.2}", v.iter().sum::<f64>() / v.len() as f64, v[(v.len() - 1) * 95 / 100], v[v.len() - 1])
    }
}

const PARTS: [&str; 12] = ["command", "step", "  islands", "  grains", "  water+rest", "handed over", "renderer's edits", "tree step", "uploads", "encode+submit", "card", "WHOLE FRAME"];

/// The world's matter: every brick of the ground edited (by its place: how deep its column was made does not count), every object's
/// cells and place.
fn digest(w: &VoxelWorld) -> (u64, u64) {
    let mut h = rustc_hash::FxHasher::default();
    let mut bricks: Vec<_> = Vec::new();
    for (k, c) in &w.terrain.columns {
        for b in &c.edited_bricks {
            let [x, y, z] = b.coords();
            bricks.push((*k, c.y_min_cm.div_euclid(16) + y as i32, z, x, *b));
        }
    }
    bricks.sort_unstable_by_key(|b| (b.0, b.1, b.2, b.3));
    for (k, y, z, x, b) in bricks {
        (k, y, z, x).hash(&mut h);
        w.terrain.columns[&k].volume.brick_data(b).hash(&mut h);
    }
    let ground = h.finish();
    let mut h = rustc_hash::FxHasher::default();
    let mut objects: Vec<_> = w.objects.values().filter(|o| !matches!(o.mode, tp_world::Mode::Static)).collect();
    objects.sort_by(|a, b| a.name.cmp(&b.name));
    for o in objects {
        (&o.name, o.volume.solid_count, o.position.to_array().map(f64::to_bits)).hash(&mut h);
    }
    (ground, h.finish())
}

/// Every column around the focus there and the world still, before the first stroke.
pub(crate) fn warm(w: &mut VoxelWorld, at: DVec3) {
    w.focus = at;
    let (mut last, mut still) = (usize::MAX, 0);
    for _ in 0..1200 {
        w.step(FIXED_DT);
        w.settle_water_thread();
        let n = w.terrain.columns.len();
        still = if n == last { still + 1 } else { 0 };
        last = n;
        if still > 90 {
            break;
        }
    }
    let _ = (w.take_terrain_edits(), w.take_effects());
}

fn removed(o: &CommandOutcome) -> (u64, usize) {
    match o {
        CommandOutcome::Modify(r) => (r.cells_changed, r.objects_touched),
        CommandOutcome::Explode(r) => (r.terrain_cells_removed + r.object_cells_removed, r.fractured_objects),
        other => {
            println!("  refused: {other:?}");
            (0, 0)
        }
    }
}

struct Report {
    parts: Vec<Series>,
    rows: Vec<String>,
    cells: u64,
    objects: usize,
    bricks: usize,
}

impl Report {
    fn new() -> Self {
        Self { parts: PARTS.iter().map(|_| Series::default()).collect(), rows: Vec::new(), cells: 0, objects: 0, bricks: 0 }
    }

    fn frame(&mut self, f: usize, ms: [f64; 12], stroke: bool) {
        for (i, v) in ms.iter().enumerate() {
            if i != 0 || stroke {
                self.parts[i].0.push(*v);
            }
        }
        self.rows.push(format!("{f},{}", ms.map(|v| format!("{v:.3}")).join(",")));
    }

    fn print(&self, drawn: bool) {
        println!("  {} cells taken, {} objects cut, {} terrain bricks handed over", self.cells, self.objects, self.bricks);
        println!("  {:<18} {:>27}", "ms", "mean /     p95 / longest");
        for (i, name) in PARTS.iter().enumerate() {
            if drawn || i < 6 || i == 11 {
                println!("  {name:<18} {:>27}", self.parts[i].told());
            }
        }
    }
}

fn step_parts(w: &VoxelWorld, islands_before: bool) -> [f64; 4] {
    let s = &w.stats;
    let islands = if islands_before { s.islands_ms } else { 0.0 };
    [s.step_ms, islands, s.granular_ms, (s.step_ms - islands - s.granular_ms).max(0.0)]
}

/// The world alone: no card, no thread unless `--pool`, the same at each run.
fn run_world(case: Case, loaded: &LoadedScene, args: &[String], after: usize) -> Report {
    let mut w = VoxelWorld::from_loaded_scene(loaded);
    (w.blast_loose, w.granular_flow, w.terrain.snow_on_edits) = (0.1, true, true);
    let at = DVec3::from_array(loaded.description.camera.as_ref().unwrap().target);
    if let Some(n) = flag_value(args, "pool").and_then(|n| n.parse().ok()) {
        w.terrain.start_pool(n);
    }
    warm(&mut w, at);
    let script = Script::new(case, loaded, &w, args);
    let mut r = Report::new();
    for f in 0..script.strokes * script.every + after {
        let done = (f as f64 / script.every as f64).min(script.strokes as f64);
        w.focus = script.eye(&w, done).0;
        let stroke = f % script.every == 0 && f / script.every < script.strokes;
        let t = Instant::now();
        if stroke {
            for c in script.commands(&w, f / script.every) {
                let (cells, objects) = removed(&w.apply_command(c));
                r.cells += cells;
                r.objects += objects;
            }
        }
        let command = t.elapsed().as_secs_f64() * 1e3;
        w.step(FIXED_DT);
        let s = step_parts(&w, stroke);
        let t = Instant::now();
        let edits = w.take_terrain_edits();
        r.bricks += edits.len();
        std::hint::black_box(w.ground_over(&edits, 0.16));
        let handed = t.elapsed().as_secs_f64() * 1e3;
        r.frame(f, [command, s[0], s[1], s[2], s[3], handed, 0.0, 0.0, 0.0, 0.0, 0.0, command + s[0] + handed], stroke);
    }
    let (ground, moving) = digest(&w);
    println!("  digest {ground:016x} (moving {moving:016x}), {} objects, {} columns, {:.0} MB", w.objects.len(), w.terrain.columns.len(), crate::play::memory_mb());
    r
}

/// The world played and drawn, as a game's host does: a step a frame, each frame waited for.
fn run_drawn(case: Case, loaded: &LoadedScene, args: &[String], after: usize, ctx: &GpuContext) -> Result<Report, String> {
    let size = |name: &str, d: u32| flag_value(args, name).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (width, height) = (size("width", 1280), size("height", 720));
    let aspect = f64::from(width) / f64::from(height);
    let target = OffscreenTarget::new(&ctx.device, width, height);
    let mut renderer = VoxelRenderer::new(ctx, tp_render::ShaderLibrary::default_dir(), target.format).map_err(|e| e.to_string())?;
    renderer.options.warm_ms = 4000.0;
    renderer.load_scene(ctx, loaded).map_err(|e| e.to_string())?;
    let mut w = tp_net::game_world(loaded, 0);
    let at = DVec3::from_array(loaded.description.camera.as_ref().unwrap().target);
    warm(&mut w, at);
    let script = Script::new(case, loaded, &w, args);
    let look = |w: &VoxelWorld, done: f64| {
        let (eye, to) = script.eye(w, done);
        Camera::look_at(eye.to_array(), to.to_array(), 60.0)
    };
    let mut camera = look(&w, 0.0);
    let mut sync = WorldSync::new(ctx, &mut renderer, &mut w, &camera, aspect);
    let shots = flag_value(args, "shots").map(PathBuf::from);
    let mut r = Report::new();
    let quiet = 180;
    let mut memory = (0.0, 0.0);
    let (mut bricks, mut atlas) = (0, (0, 0));
    for f in 0..quiet + script.strokes * script.every + after {
        let k = f.checked_sub(quiet);
        if k == Some(0) {
            memory.0 = crate::play::memory_mb();
        }
        let whole = Instant::now();
        let done = k.map_or(0.0, |k| (k as f64 / script.every as f64).min(script.strokes as f64));
        camera = look(&w, done);
        w.focus = DVec3::from_array(camera.eye);
        let stroke = k.is_some_and(|k| k % script.every == 0 && k / script.every < script.strokes);
        let t = Instant::now();
        if stroke {
            for c in script.commands(&w, k.unwrap() / script.every) {
                let (cells, objects) = removed(&w.apply_command(c));
                r.cells += cells;
                r.objects += objects;
            }
        }
        let command = t.elapsed().as_secs_f64() * 1e3;
        sync.before_step(&w);
        w.step(FIXED_DT);
        let s = step_parts(&w, stroke);
        let edits_before = renderer.tree_lod.edit_stats;
        let t = Instant::now();
        sync.water(ctx, &mut renderer, &mut w, &camera, aspect);
        sync.objects(&mut w, &mut renderer);
        sync.terrain(&mut w, &mut renderer);
        let handed = t.elapsed().as_secs_f64() * 1e3;
        let stats = renderer.render_frame(ctx, &camera, &target.view, width, height, w.time_s as f32).map_err(|e| e.to_string())?;
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let whole = whole.elapsed().as_secs_f64() * 1e3;
        let e = renderer.tree_lod.edit_stats;
        if let Some(k) = k {
            bricks += (e.0 - edits_before.0) as usize;
            r.frame(
                k,
                [command, s[0], s[1], s[2], s[3], handed, e.1 - edits_before.1, stats.cpu_step_ms, stats.cpu_sync_ms, stats.cpu_encode_ms + stats.cpu_submit_ms, stats.timings.total_gpu_ms, whole],
                stroke,
            );
            atlas = (stats.atlas_bricks, stats.atlas_layers);
            if let Some(dir) = &shots {
                let _ = std::fs::create_dir_all(dir);
                if k % 24 == 6 || k + 1 == script.strokes * script.every + after {
                    let _ = target.save_png(ctx, &dir.join(format!("{}-{k:04}.png", case.name())));
                }
            }
        }
    }
    r.bricks = bricks;
    memory.1 = crate::play::memory_mb();
    println!("  memory {:.0} -> {:.0} MB, atlas {} bricks in {} layers, {} edits still waiting", memory.0, memory.1, atlas.0, atlas.1, renderer.tree_lod.edit_queue.len());
    Ok(r)
}

/// A server cutting, one client a few metres away: what is sent, when, and what the client's world takes to follow.
fn run_net(case: Case, loaded: &LoadedScene, args: &[String], after: usize) {
    let at = DVec3::from_array(loaded.description.camera.as_ref().unwrap().target);
    let mut world = tp_net::game_world(loaded, 0);
    let mut mirror = tp_net::game_world(loaded, 0);
    let mut server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new(case.scene().to_string()) });
    let hub = MemoryHub::new();
    server.listen(Box::new(hub.listener()));
    server.start(&mut world);
    warm(&mut world, at);
    mirror.focus = at;
    let mut client = NetClient::connect(Box::new(hub.connect()), &ClientOptions { nickname: "seer".into(), scene: Some(case.scene().into()), ..Default::default() });
    for _ in 0..2000 {
        server.receive(&mut world);
        server.publish(&mut world);
        if client.poll_welcome().expect("welcomed").is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    client.attach(&mut mirror);
    let script = Script::new(case, loaded, &world, args);
    let quiet = 240;
    let (mut publish, mut follow, mut backlog, mut second) = (Series::default(), Series::default(), 0, 0u64);
    let (mut from, mut by) = (0u64, rustc_hash::FxHashMap::default());
    let mut sent: Vec<u64> = Vec::new();
    let end = quiet + script.strokes * script.every + after;
    let mut f = 0;
    // (until the last state left, 20 s at most)
    while f < end || (server.waiting() > 0 && f < end + 1200) {
        let due = Instant::now();
        if f == quiet {
            (from, by) = (server.stats.bytes, server.stats.bytes_by_section.clone());
        }
        server.receive(&mut world);
        let k = f.checked_sub(quiet);
        if let Some(k) = k.filter(|k| k % script.every == 0 && k / script.every < script.strokes) {
            for c in script.commands(&world, k / script.every) {
                world.apply_command(c);
            }
        }
        server.before_step(&mut world);
        world.step(FIXED_DT);
        let t = Instant::now();
        server.publish(&mut world);
        if k.is_some() {
            publish.0.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let t = Instant::now();
        client.pump(&mut mirror);
        mirror.step(FIXED_DT);
        client.flush(&mut mirror);
        let _ = (mirror.take_terrain_edits(), mirror.take_effects(), world.take_terrain_edits(), world.take_effects());
        if k.is_some() {
            follow.0.push(t.elapsed().as_secs_f64() * 1e3);
            backlog = backlog.max(server.waiting());
            sent.push(server.stats.bytes);
            let ago = sent.len().saturating_sub(61);
            second = second.max(server.stats.bytes - sent[ago]);
        }
        f += 1;
        if let Some(left) = std::time::Duration::from_millis(16).checked_sub(due.elapsed()) {
            std::thread::sleep(left);
        }
    }
    println!("  sent {:.0} KB, at most {:.0} KB in a second, {:.0} KB waiting at most, all of it left after {:.1} s", (server.stats.bytes - from) as f64 / 1024.0, second as f64 / 1024.0, backlog as f64 / 1024.0, (f - quiet) as f64 / 60.0);
    println!("  publish ms {}\n  client's frame ms {}", publish.told(), follow.told());
    let mut list: Vec<(u8, u64)> = server.stats.bytes_by_section.iter().map(|(&k, &v)| (k, v - by.get(&k).copied().unwrap_or(0))).filter(|e| e.1 > 0).collect();
    list.sort_by_key(|e| std::cmp::Reverse(e.1));
    for (tag, bytes) in list.into_iter().take(6) {
        println!("  {:>16}: {:>8.1} KB", crate::net::section_name(tag), bytes as f64 / 1024.0);
    }
    // (the world held where it is and its last state sent: what differs then is not what was on its way: scree flows for
    // some 25 s after a blast. Published again and again, what waits leaving with a state, so much each)
    let mut held = 0;
    while held < 60 || (server.waiting() > 0 && held < 6000) {
        server.receive(&mut world);
        server.publish_now(&mut world);
        client.pump(&mut mirror);
        client.flush(&mut mirror);
        std::thread::sleep(std::time::Duration::from_millis(2));
        held += 1;
    }
    println!("  held still: {held} states more, {} KB waiting", server.waiting() / 1024);
    let edited: Vec<_> = world.terrain.columns.iter().filter(|(k, c)| !c.edited_bricks.is_empty() && mirror.terrain.columns.contains_key(*k)).map(|(k, _)| *k).collect();
    let differ: Vec<String> =
        edited.iter().filter_map(|&k| crate::net::brick_differences(&crate::net::column_bricks(&world, k), &crate::net::column_bricks(&mirror, k)).map(|d| format!("{k:?}: {d}"))).collect();
    println!("  {} edited columns shared, {} differ{}", edited.len(), differ.len(), differ.first().map_or(String::new(), |d| format!(" ({d})")));
}

pub fn run(args: &[String]) -> ExitCode {
    let dir = flag_value(args, "scenes-dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let number = |name: &str, d: usize| flag_value(args, name).and_then(|s| s.parse().ok()).unwrap_or(d);
    let after = number("after", 120);
    let cases: Vec<Case> = match flag_value(args, "cases").unwrap_or("tunnel,slices,shock,blade").split(',').map(Case::of).collect() {
        Some(c) => c,
        None => {
            eprintln!("dig: --cases among tunnel, shock, blade");
            return ExitCode::FAILURE;
        }
    };
    let (cpu, net) = (has_flag(args, "cpu"), has_flag(args, "net"));
    let ctx = if cpu || net {
        None
    } else {
        match GpuContext::new_headless() {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("dig: no card: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    for round in 0..number("rounds", 1) {
        for &case in &cases {
            let loaded = match load_scene(case.scene(), &FsAssetSource::new(&dir)) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("dig: scene {}: {e}", case.scene());
                    return ExitCode::FAILURE;
                }
            };
            println!("\n=== {} on {}, round {} ===", case.name(), case.scene(), round + 1);
            if net {
                run_net(case, &loaded, args, after);
                continue;
            }
            let report = match &ctx {
                None => run_world(case, &loaded, args, after),
                Some(ctx) => match run_drawn(case, &loaded, args, after, ctx) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("dig: {e}");
                        return ExitCode::FAILURE;
                    }
                },
            };
            report.print(ctx.is_some());
            if let Some(path) = flag_value(args, "csv") {
                let head = format!("frame,{}\n", PARTS.map(str::trim).join(","));
                let _ = std::fs::write(format!("{path}-{}-{}.csv", case.name(), round + 1), head + &report.rows.join("\n"));
            }
        }
    }
    ExitCode::SUCCESS
}
