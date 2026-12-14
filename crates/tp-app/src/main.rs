//! `tp-app` — Native `winit 0.30` + `wgpu 29` + `egui 0.35` playable voxel viewer &
//! live simulation sandbox for `toopetit-rs`.
//!
//! Controls:
//! - Right Mouse Button (hold) + Move: Look around
//! - Left Mouse Button: Apply active sandbox tool (Dig / Explode / Shoot / Fire / Water / Actor / Spring)
//! - WASD / Arrow Keys + Space (up) + C/Q (down): Fly camera (Shift = 4x boost, Ctrl = 0.25x slow)
//! - F: take or let go of the nearest character | E: get in or out of the nearest vehicle (F3: Actors & Vehicles)
//! - Mouse Wheel: Adjust fly speed
//! - 1..9, 0: Select sandbox tool (0: Torch) | P: Pause/Resume simulation | Z/Y: Undo/Redo
//! - F3: Toggle the telemetry, physics and visual control panel
//! - F5: Reload current scene JSON from disk | R: Reset camera

mod actor_tool;
mod camera;
mod cinema;
mod measure;
mod ui;
mod ui_actors;
mod ui_granular;
mod ui_weather;

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_render::{
    Camera, GpuContext, HotReloader, ReloadEvent, RenderStats, ShaderLibrary,
    VoxelRenderer,
};
use tp_scene::{FsAssetSource, list_scenes, load_scene};
use tp_world::{
    Command, CommandOutcome, FIXED_DT, UndoMode, VoxelWorld, WeatherPreset,
};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use tp_sdk::game::tools::{BLAST_RADIUS, DIG_RADIUS};

use crate::camera::FlyController;
use crate::ui::SandboxTool;

struct CliConfig {
    scene_id: String,
    scenes_dir: PathBuf,
    shaders_dir: PathBuf,
    /// `--shot=<png>`: the frame saved there `--shot-after=<s>` seconds (6 by default) after the scene's load, then the app closes.
    shot: Option<(PathBuf, f64)>,
    /// `--shot-ui`: the shot with the panels drawn over it, as the window shows them (without it, the image alone).
    shot_ui: bool,
    /// `--cinema`: started in Cinema Mode (no HUD at all, `cinema.rs`).
    cinema: bool,
    /// `--record-dir=<path>`: a PNG sequence recorded there `--record-after=<s>` seconds (0 by default) after the scene's load, then
    /// the app closes: `--record-seconds=<s>` long (3 by default; a rail's own time with `--rail`), `--record-fps=<n>` frames a
    /// second (60 by default). `--rail=<file>`: a rail read (`tp-app-rail/1`), played while recording.
    record_dir: Option<String>,
    record_after: f64,
    record_seconds: f64,
    record_fps: u32,
    rail: Option<String>,
    measure: measure::MeasureArgs,
    /// `--play=<s>:<action>,…`: at those seconds after the scene's load, what the player would do where the camera looks (`dig`, `explode`,
    /// either with its radius in m: `dig=0.6`, `torch`, `crowns`: the F3 panel's "Fine Crowns" changed, `scene=<id>`: that scene loaded as
    /// the scene list loads it, the Actors & Vehicles section's (`ui_actors.rs`: `character`, `vehicle` or `vehicle=<n>`, `f`, `e`, `w`, `hand`, `gun`), a weather
    /// by name (`storm`, `downpour`, …), `weather-panel`: the Weather & Atmosphere panel opened, `end`: nothing), the longest frame of each
    /// stretch between two printed.
    play: Vec<(f64, String)>,
    /// `--eye=x,y,z,yaw,pitch`: where the camera stands, instead of the scene's.
    eye: Option<[f64; 5]>,
    /// `--hour=<0..24>`: the time of day at first, as the F3 panel's slider sets it (10.5).
    hour: Option<f32>,
}

impl CliConfig {
    fn parse() -> Self {
        let args: Vec<String> = env::args().skip(1).collect();
        let flag = |name: &str| {
            let prefix = format!("--{name}=");
            args.iter().find_map(|a| a.strip_prefix(&prefix).map(String::from))
        };
        let scene_id = flag("scene").unwrap_or_else(|| "test-forest".to_string());
        let scenes_dir = flag("scenes-dir").map(PathBuf::from).unwrap_or_else(|| {
            // The repository's scenes (`scenes/`), from the working folder or from the workspace's root.
            for cand in [PathBuf::from("scenes"), PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"))] {
                if cand.is_dir() {
                    return cand;
                }
            }
            PathBuf::from("scenes")
        });
        let shaders_dir = flag("shaders-dir")
            .map(PathBuf::from)
            .unwrap_or_else(ShaderLibrary::default_dir);
        let after = flag("shot-after").and_then(|s| s.parse().ok()).unwrap_or(6.0);
        let shot = flag("shot").map(|p| (PathBuf::from(p), after));
        let shot_ui = args.iter().any(|a| a == "--shot-ui");
        let cinema = args.iter().any(|a| a == "--cinema");
        let record_dir = flag("record-dir");
        let record_after = flag("record-after").and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let record_seconds = flag("record-seconds").and_then(|s| s.parse().ok()).unwrap_or(3.0);
        let record_fps = flag("record-fps").and_then(|s| s.parse().ok()).unwrap_or(60);
        let rail = flag("rail");
        let play = flag("play").unwrap_or_default().split(',').filter_map(|a| a.split_once(':').and_then(|(s, a)| Some((s.parse().ok()?, a.to_string())))).collect();
        let eye = flag("eye").and_then(|e| e.split(',').filter_map(|v| v.parse().ok()).collect::<Vec<f64>>().try_into().ok());
        let hour = flag("hour").and_then(|h| h.parse().ok());
        Self {
            scene_id,
            scenes_dir,
            shaders_dir,
            shot,
            shot_ui,
            cinema,
            record_dir,
            record_after,
            record_seconds,
            record_fps,
            rail,
            measure: measure::MeasureArgs::parse(&flag),
            play,
            eye,
            hour,
        }
    }
}

/// The share of a blast's crater thrown as loose matter (the oracle's grenades' and thrown charges' `loose`).
const BLAST_LOOSE: f64 = 0.1;
/// The granular flow at start (F3, Granular Matter: on or off, kept across scenes): sand dug or blasted slides to its angle of repose.
const GRANULAR_FLOW: bool = true;
/// What a spring of the Spring tool gives at first (L/s).
const SPRING_RATE: f64 = 200.0;

/// The gun's power (the oracle's `#muzzle`, 4 by default) and the hole's radius setting (`#radius`, 4 cm by default).
const MUZZLE: f64 = 4.0;
const SHOT_RADIUS_CM: f64 = 4.0;
/// Shots a second while the button is held (`#fire-rate`, 8 by default).
const FIRE_RATE: f64 = 8.0;

/// A bullet in flight along the aim ray of its shot (`app.ts:spawnProjectile`): `t` how far it went, `tail` where it was a frame
/// before (its tracer), its energy and how many surfaces it still goes through.
struct Bullet {
    ro: DVec3,
    rd: DVec3,
    t: f64,
    tail: f64,
    energy: f64,
    penetration: i32,
    speed: f64,
    done: bool,
}

struct ActiveApp {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    ctx: GpuContext,
    renderer: Box<VoxelRenderer>,
    world: Box<VoxelWorld>,
    /// What the renderer was last given of the world (`tp_game::WorldSync`): its objects, its water, its drops.
    sync: tp_game::WorldSync,
    sim_running: bool,
    time_scale: f64,
    /// `--shot`: where and when the frame is saved; `done` once it is (the app then closes).
    shot: Option<(PathBuf, Instant)>,
    /// `--shot-ui`: the panels drawn over the shot.
    shot_ui: bool,
    measure: Option<measure::Measure>,
    /// `--play`: the actions left, the last one done, and the frames since: the longest (ms), those over 33 ms.
    play: std::collections::VecDeque<(Instant, String)>,
    played: Option<(String, f64, u32)>,
    done: bool,
    /// `TP_LOAD_TRACE`: when the last load ended, the regional nodes sampled and when that count last changed, until it rests for a
    /// second with no request in flight (then printed).
    regional_wait: Option<(Instant, u64, Instant)>,
    active_tool: SandboxTool,
    /// The Slice tool's cut, turned about the line of sight (eighths of a turn from upright).
    slice_turn: u32,
    blast_seed: u32,
    /// The Actor tool's actors so far (their ids).
    actor_seq: u32,
    actor_models: actor_tool::ActorToolModels,
    /// The F3 panel's Actors & Vehicles section (`ui_actors.rs`).
    actors_ui: ui_actors::ActorsPanel,
    /// What the Spring tool's next spring gives (L/s); the water's steps a world step.
    spring_rate: f64,
    water_speed: usize,
    /// The Dig and Explode tools' sizes (the F3 panel's sliders).
    tool_sizes: ui::ToolSizes,
    /// The bullets in flight (16 at most), the button held (`firing`) and the time toward the next shot.
    bullets: Vec<Bullet>,
    firing: bool,
    fire_acc: f64,
    /// The camera shaken by blasts near it (`app.ts:shakes`): when each began, its amplitude (m).
    shakes: Vec<(Instant, f64)>,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    reloader: Option<HotReloader>,

    scenes_dir: PathBuf,
    available_scenes: Vec<String>,
    current_scene: String,
    camera: Camera,
    default_camera: Camera,
    fly: FlyController,

    show_overlay: bool,
    /// Cinema Mode (`F1`, `--cinema`): no HUD at all, the quality held (`cinema.rs`).
    cinema: cinema::Cinema,
    /// `--record-dir`: when its recording starts.
    record_at: Option<Instant>,
    last_frame: Instant,
    fps_ema: f64,
    cpu_ms_ema: f64,
    last_stats: RenderStats,
    toast: Option<(String, Instant)>,
}

impl ActiveApp {
    fn new(window: Arc<Window>, cfg: &CliConfig) -> Result<Box<Self>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| format!("create_surface failed: {e}"))?;
        let ctx = GpuContext::new_with_surface(instance, &surface)
            .map_err(|e| format!("GpuContext::new_with_surface failed: {e}"))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&ctx.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::AutoVsync
        };
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &surface_config);

        let mut renderer = Box::new(
            VoxelRenderer::new(&ctx, cfg.shaders_dir.clone(), format)
                .map_err(|e| format!("VoxelRenderer::new failed: {e}"))?,
        );
        // (the application's quality, as the oracle's game sets its renderer: the frame budget on, the image traced at the window's
        // size and lowered only by the budget; the tree's detail at its finest LOD 0.5 and 3 m of fine reach: 1 cm
        // cells out to 23 m, as with LOD 0.75 and 10 m before, the distance half again finer; roaming test-river and test-forest after
        // 25 s they hold 185,000 to 233,000 of the atlas's 393,000 rows, its pressure at 0), coarsened by the budget down to LOD 1: all of it
        // settings of the F3 panel)
        renderer.options.budget = tp_render::FrameBudget::app();
        renderer.options.post.reconstruct_scale = 1.0;
        renderer.options.detail_scale = 0.5;
        renderer.options.detail_reach_m = 3.0;
        // (a hundred kinds of trees seen from the air: their models went on being made for 7 s before the first image)
        renderer.options.warm_ms = 4000.0;
        // (the trees up close in branches and fronds, Yohan's wish: the F3 panel's "Fine Crowns" goes back to the oracle's)
        renderer.options.near_crowns = true;
        // (the forests past 2 km, where no tree is stamped, drawn as their canopy)
        renderer.options.far_canopy = true;
        // (fronds for every scene with trees, made from them where the scene gives none; drawn to 75 m, fewer and larger from 25 m, filling
        // the voxel crowns they are drawn over past 14 m, where these become whole to the view: measured among test-forest's trees, 1080p,
        // the view pass 5.30 to 5.49 ms, against 5.96 to 6.07 with the crowns' air to 21 m, 7.5 with it to 56 m, 5.05 the oracle's)
        renderer.options.default_fronds = true;
        renderer.options.frond_range = Some([50.0, 0.94]);
        renderer.options.frond_thin = Some([25.0, 48.0]);
        renderer.options.frond_fill = Some([2.0, 1.67]);
        renderer.options.crown_air = Some([48.0, 50.0]);
        renderer.options.fine_crown_distance_m = Some(50.0);
        // (a turn shows the coarse ground and its forests at once: the nodes no ray asked for refined to four times coarser than the view
        // wants, the children of those asked for asked as they arrive)
        renderer.tree_lod.coarse_ahead = 4.0;
        renderer.tree_lod.follow_asks = true;
        renderer.tree_lod.prefetch_regions = true;
        // (768 nodes generated a frame at most, not 512: a turn in mountains makes 41 % more in its first second, no frame over 17 ms at
        // 60 frames/s; 1 024 makes 85 % more, a frame of 20 to 22 ms a turn)
        renderer.options.max_gen_nodes_per_frame = 768;
        // (14 km for any scene with terrain, fog from 10 km to 14 km; `--view-km=km` for every scene with a view, `--view-km=0` the scene's own)
        renderer.options.view_distance_m = cfg.measure.view_km.filter(|&km| km > 0.0).map(|km| (km * 1000.0) as f32);
        renderer.options.outdoor_view_m = cfg.measure.view_km.is_none().then_some(14_000.0);
        renderer.options.outdoor_fog_start_frac = Some(10.0 / 14.0);
        // (and a far sun map's world sheet for the scenes that set none: the far hills and canopy shadowed past 600 m)
        renderer.options.default_sun_world = true;
        if cfg.hour.is_some() {
            renderer.options.time_of_day = cfg.hour;
        }

        let source = FsAssetSource::new(&cfg.scenes_dir);
        let available_scenes = list_scenes(&source)
            .map(|list| list.into_iter().map(|e| e.id).collect())
            .unwrap_or_else(|_| vec![cfg.scene_id.clone()]);

        let t_load = Instant::now();
        let loaded = load_scene(&cfg.scene_id, &source)
            .map_err(|e| format!("failed to load scene '{}': {e}", cfg.scene_id))?;
        let mut camera = renderer
            .load_scene(&ctx, &loaded)
            .map_err(|e| format!("renderer.load_scene failed: {e}"))?;
        let t_warm = Instant::now();
        if let Some([x, y, z, yaw, pitch]) = cfg.eye {
            (camera.eye, camera.yaw, camera.pitch) = ([x, y, z], yaw, pitch);
        }
        let _ = renderer.warm_up(&ctx, &camera, surface_config.width, surface_config.height, 32);
        let t_world = Instant::now();

        let mut world = Box::new(VoxelWorld::from_loaded_scene(&loaded));
        if !world.particle_water.particles.is_empty() {
            if let Some(gpu_water) = tp_render::WaterPbfGpu::new(&ctx) {
                world.set_water_gpu(Some(Box::new(gpu_water)));
            }
        }
        // (the load's parts on the console: the scene and renderer, the warm-up, the world)
        println!(
            "tp-app: scene '{}' loaded in {:.2} s (renderer {:.2} s, warm-up {:.2} s, world {:.2} s)",
            cfg.scene_id,
            t_load.elapsed().as_secs_f64(),
            (t_warm - t_load).as_secs_f64(),
            (t_world - t_warm).as_secs_f64(),
            t_world.elapsed().as_secs_f64()
        );
        // (a blast throws a tenth of its crater as loose matter, laid again where it lands: the oracle's grenades and thrown charges)
        world.blast_loose = BLAST_LOOSE;
        world.granular_flow = GRANULAR_FLOW;
        world.terrain.snow_on_edits = true;
        world.play_water(&loaded, tp_world::WATER_SPEED);
        // (its columns made out of the step, as the oracle's page starts its generation workers)
        world.terrain.start_pool(0);
        let aspect = surface_config.width as f64 / surface_config.height.max(1) as f64;
        let sync = tp_game::WorldSync::new(&ctx, &mut renderer, &mut world, &camera, aspect);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(ctx.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &ctx.device,
            format,
            egui_wgpu::RendererOptions::default(),
        );

        let watch_dirs = [cfg.shaders_dir.as_path(), cfg.scenes_dir.as_path()];
        let reloader = HotReloader::new(&watch_dirs).ok();

        Ok(Box::new(Self {
            window,
            surface,
            surface_config,
            ctx,
            renderer,
            world,
            sync,
            sim_running: true,
            time_scale: 1.0,
            active_tool: SandboxTool::Inspect,
            slice_turn: 0,
            blast_seed: 1,
            actor_seq: 0,
            actor_models: Default::default(),
            actors_ui: Default::default(),
            spring_rate: SPRING_RATE,
            water_speed: tp_world::WATER_SPEED,
            tool_sizes: Default::default(),
            bullets: Vec::new(),
            firing: false,
            fire_acc: 0.0,
            shakes: Vec::new(),
            egui_ctx,
            egui_state,
            egui_renderer,
            reloader,
            scenes_dir: cfg.scenes_dir.clone(),
            available_scenes,
            current_scene: cfg.scene_id.clone(),
            camera,
            default_camera: camera,
            fly: FlyController::new(),
            show_overlay: true,
            cinema: cinema::Cinema::new(cfg.cinema, &cfg.scene_id),
            record_at: cfg.record_dir.as_ref().map(|_| Instant::now() + Duration::from_secs_f64(cfg.record_after)),
            last_frame: Instant::now(),
            fps_ema: 60.0,
            cpu_ms_ema: 0.0,
            last_stats: RenderStats::default(),
            toast: None,
            shot: cfg.shot.as_ref().map(|(p, s)| (p.clone(), Instant::now() + Duration::from_secs_f64(*s))),
            shot_ui: cfg.shot_ui,
            measure: cfg.measure.seconds.map(measure::Measure::new),
            play: cfg.play.iter().map(|(s, a)| (Instant::now() + Duration::from_secs_f64(*s), a.clone())).collect(),
            played: (!cfg.play.is_empty()).then(|| ("start".to_string(), 0.0, 0)),
            done: false,
            regional_wait: std::env::var_os("TP_LOAD_TRACE").map(|_| (Instant::now(), 0, Instant::now())),
        }))
    }

    /// `--record-dir`, `--record-seconds`, `--record-fps`, `--rail`: Cinema Mode's settings from the command line.
    fn command_line_cinema(&mut self, cfg: &CliConfig) {
        let c = &mut self.cinema;
        (c.record_fps, c.record_seconds) = (cfg.record_fps.clamp(1, 240), cfg.record_seconds.max(0.05));
        c.record_dir = cfg.record_dir.clone().unwrap_or_default();
        if let Some(path) = &cfg.rail {
            c.rail_path = path.clone();
            match c.load_rail() {
                Ok(what) => println!("tp-app: {what} from {path}"),
                Err(e) => eprintln!("tp-app: the rail not read: {e}"),
            }
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(4)));
    }

    fn switch_scene(&mut self, scene_id: &str) {
        let source = FsAssetSource::new(&self.scenes_dir);
        let t_load = Instant::now();
        match load_scene(scene_id, &source) {
            Ok(loaded) => match self.renderer.load_scene(&self.ctx, &loaded) {
                Ok(cam) => {
                    let t_world = Instant::now();
                    self.current_scene = scene_id.to_string();
                    self.cinema.rail_path = cinema::rail_path(scene_id);
                    self.fly.reset();
                    self.camera = cam;
                    self.default_camera = cam;
                    // (the world before freed on a thread of its own: `ville`'s takes seconds; the flow as the panel left it)
                    let flow = self.world.granular_flow;
                    tp_render::drop_later(std::mem::replace(&mut self.world, Box::new(VoxelWorld::from_loaded_scene(&loaded))));
                    self.world.granular_flow = flow;
                    if !self.world.particle_water.particles.is_empty() {
                        if let Some(gpu_water) = tp_render::WaterPbfGpu::new(&self.ctx) {
                            self.world.set_water_gpu(Some(Box::new(gpu_water)));
                        }
                    }
                    self.world.blast_loose = BLAST_LOOSE;
                    self.world.terrain.snow_on_edits = true;
                    self.actors_ui.reset();
                    self.world.play_water(&loaded, self.water_speed);
                    self.world.terrain.start_pool(0);
                    let aspect = self.surface_config.width as f64 / self.surface_config.height.max(1) as f64;
                    self.sync = tp_game::WorldSync::new(&self.ctx, &mut self.renderer, &mut self.world, &self.camera, aspect);
                    let t_warm = Instant::now();
                    let _ = self.renderer.warm_up(
                        &self.ctx,
                        &self.camera,
                        self.surface_config.width,
                        self.surface_config.height,
                        32,
                    );
                    // (the switch's parts on the console, as the first load's)
                    println!(
                        "tp-app: scene '{scene_id}' loaded in {:.2} s (renderer {:.2} s, world {:.2} s, warm-up {:.2} s)",
                        t_load.elapsed().as_secs_f64(),
                        (t_world - t_load).as_secs_f64(),
                        (t_warm - t_world).as_secs_f64(),
                        t_warm.elapsed().as_secs_f64()
                    );
                    self.regional_wait = std::env::var_os("TP_LOAD_TRACE").map(|_| (Instant::now(), 0, Instant::now()));
                    self.set_toast(format!("Loaded scene '{scene_id}'"));
                }
                Err(e) => self.set_toast(format!("Renderer load error: {e}")),
            },
            Err(e) => self.set_toast(format!("Scene load error: {e}")),
        }
    }

    /// Moved, edited, made or taken away objects drawn as they are, their lights, the regional objects' edited bricks
    /// (`tp_game::WorldSync::objects`).
    fn sync_world_to_renderer(&mut self) {
        self.sync.objects(&mut self.world, &mut self.renderer);
    }

    /// Execute the active sandbox tool along the center camera ray (driving a tank: its gun, `ui_actors.rs`).
    fn fire_active_tool(&mut self) {
        if self.fire_gun() {
            return;
        }
        let eye = DVec3::from_array(self.camera.eye);
        let fwd = DVec3::from_array(self.camera.forward());
        match self.active_tool {
            SandboxTool::Inspect => {
                if let Some(hit) = self.world.reach_whole(eye, fwd, 120.0, &[]) {
                    self.set_toast(format!(
                        "Hit {:?} at {:.2} m (mat {})",
                        hit.target, hit.distance_m, hit.material
                    ));
                }
            }
            SandboxTool::Dig => {
                if let Some(hit) = self.world.reach_whole(eye, fwd, 80.0, &[]) {
                    let t = Instant::now();
                    let radius_m = DIG_RADIUS.clamp(self.tool_sizes.dig_m);
                    if let CommandOutcome::Modify(rep) = self.world.apply_command(Command::Dig { center: hit.point, radius_m, material: None }) {
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        self.set_toast(format!("Dug {} voxels ({ms:.1} ms)", rep.cells_changed));
                    }
                }
            }
            SandboxTool::Explode => {
                if let Some(hit) = self.world.reach_whole(eye, fwd, 120.0, &[]) {
                    self.blast_seed = self.blast_seed.wrapping_add(1);
                    let (r, force) = (BLAST_RADIUS.clamp(self.tool_sizes.blast_m), 1600.0f64);
                    self.blast_seen(hit.point, r, force);
                    if let CommandOutcome::Explode(rep) = self.world.apply_command(Command::Explode {
                        center: hit.point,
                        radius_m: r,
                        force,
                        ignite: false,
                        seed: self.blast_seed,
                    }) {
                        self.set_toast(format!(
                            "Blast: {} objects breaking ({:.1} ms)",
                            rep.fractured_objects, self.world.stats.last_blast_ms
                        ));
                    }
                }
            }
            SandboxTool::Shoot => {
                // (fired at once, then at the fire rate while the button is held: `app.ts`, tool `shoot`)
                self.firing = true;
                self.fire_acc = 0.0;
                self.spawn_bullet();
            }
            SandboxTool::Ignite => {
                if let Some(hit) = self.world.reach_whole(eye, fwd, 80.0, &[]) {
                    self.world.apply_command(Command::Ignite {
                        center: hit.point,
                        radius_m: 0.5,
                    });
                    self.set_toast(format!("Fire bricks active: {}", self.world.fire.len()));
                }
            }
            SandboxTool::Water => {
                if let Some(hit) = self.world.reach_whole(eye, fwd, 80.0, &[]) {
                    let fire_before = self.world.fire.len();
                    self.world.apply_command(Command::Douse {
                        center: hit.point,
                        radius_m: 1.5,
                    });
                    self.world.apply_command(Command::WaterPour {
                        wx: hit.point.x,
                        wz: hit.point.z,
                        volume_m3: 0.6,
                    });
                    let doused = fire_before.saturating_sub(self.world.fire.len());
                    if doused > 0 {
                        self.set_toast(format!(
                            "Water poured — extinguished {doused} fire bricks ({} active tiles)",
                            self.world.water_counts().0
                        ));
                    } else {
                        self.set_toast(format!("Water poured ({} active tiles)", self.world.water_counts().0));
                    }
                }
            }
            SandboxTool::Spring => match self.world.spring_tool(eye, fwd, self.spring_rate) {
                Ok(p) => {
                    let n = self.world.user_springs().len();
                    self.set_toast(format!("Spring at ({:.1}, {:.1}): {:.0} L/s, {n} running", p.x, p.z, self.spring_rate));
                }
                Err(why) => self.set_toast(why),
            },
            SandboxTool::Slice => {
                let hit = self.world.raycast(eye, fwd, 20.0);
                let Some(tp_world::WorldHitTarget::StaticObject(object) | tp_world::WorldHitTarget::DynamicBody(object)) = hit.as_ref().map(|h| h.target.clone())
                else {
                    self.set_toast("Nothing to slice there");
                    return;
                };
                // (the plane holds the line of sight, turned about it: the line drawn on the screen)
                let right = DVec3::from_array(self.camera.right());
                let (sin, cos) = (f64::from(self.slice_turn) * std::f64::consts::FRAC_PI_4).sin_cos();
                let normal = right * cos + right.cross(fwd) * sin;
                let point = hit.map_or(eye, |h| h.point);
                match self.world.apply_command(Command::Slice { object, point, normal, apart_mps: 0.4 }) {
                    CommandOutcome::Sliced(r) => self.set_toast(format!("Sliced into {} pieces", r.pieces.len())),
                    CommandOutcome::Refused(why) => self.set_toast(format!("Not sliced: {why}")),
                    _ => {}
                }
            }
            SandboxTool::SpawnActor => {
                let u = actor_tool::Use { eye, fwd, yaw: self.camera.yaw, scene: self.current_scene.clone() };
                // (a model actor under the ray goes limp: no model to have)
                let limp = matches!(self.world.raycast(eye, fwd, 80.0).map(|h| h.target), Some(tp_world::WorldHitTarget::ActorPart(_)));
                self.use_actor_tool(u, limp);
            }
            SandboxTool::Torch => self.use_torch_tool(),
        }
    }

    /// A blast of radius `r` m and force `force` at `point` seen and felt: its shock wave through the image and the camera shaken, as the
    /// oracle's app (`app.ts`, tool `explode`; its force on the oracle's scale of 100).
    pub(crate) fn blast_seen(&mut self, point: DVec3, r: f64, force: f64) {
        let push = 0.03 * (force / 100.0).min(1.5);
        self.renderer.shockwave(point.to_array(), 3.0 + r * 4.0, push, self.world.time_s);
        let d = (point - DVec3::from_array(self.camera.eye)).length();
        let reach = 3.0 + 6.0 * r;
        let amp = 0.06 * (force / 100.0).min(1.5) * (r / 0.4).min(1.0) / (1.0 + (d / reach) * (d / reach));
        if amp > 0.002 {
            self.shakes.push((Instant::now(), amp));
        }
    }

    /// The Actor tool: a model actor under the ray limp, shoved along it; else a voxel character as the oracle's games add one
    /// (`actor-spawn/v1`), facing the camera: Erika when her files are there (models/local, never committed), else test-models' humanoid,
    /// read and added to the scene when it does not declare them ([`actor_tool`]); with neither, the procedural humanoid's ragdoll.
    /// (`VoxelWorld::actor_tool`, `tp-bench gpu --actor-tool`'s too)
    fn use_actor_tool(&mut self, u: actor_tool::Use, limp: bool) {
        if !limp {
            match self.actor_models.ready(&mut self.world, &self.scenes_dir, &u) {
                actor_tool::Ready::Now(true) => self.renderer.extend_palette(&self.ctx, &self.world.palette),
                actor_tool::Ready::Now(false) => {}
                actor_tool::Ready::Reading => return self.set_toast("Reading the character's model..."),
            }
        }
        let id = format!("panel-actor-{}", self.actor_seq + 1);
        match self.world.actor_tool(u.eye, u.fwd, &id, u.yaw) {
            tp_world::ActorToolOutcome::Limp(id) => self.set_toast(format!("{id}: limp")),
            tp_world::ActorToolOutcome::Spawned(what) => {
                self.actor_seq += 1;
                self.set_toast(what);
            }
            tp_world::ActorToolOutcome::Fallback { humanoid, refused } => {
                self.actor_seq += 1;
                self.set_toast(format!("Spawned active ragdoll #{humanoid} ({refused})"));
            }
        }
    }

    /// A bullet along the camera's aim (`app.ts:spawnProjectile`): 16 in flight at most, the oldest dropped.
    fn spawn_bullet(&mut self) {
        if self.bullets.len() >= 16 {
            self.bullets.remove(0);
        }
        self.bullets.push(Bullet {
            ro: DVec3::from_array(self.camera.eye),
            rd: DVec3::from_array(self.camera.forward()).normalize_or_zero(),
            t: 0.0,
            tail: 0.0,
            energy: 1.2 + MUZZLE * 0.55,
            penetration: ((MUZZLE / 2.0).round() as i32).max(1),
            speed: 35.0 + MUZZLE * 3.0,
            done: false,
        });
    }

    /// The bullets moved by a frame of `elapsed` s (`app.ts:updateProjectiles`): each surface met carved as a shot's (`Bullet`, its
    /// energy scaled by what the bullet has left), the bullet through it 2 cm further with 0.55 of its energy, stopped when it has
    /// gone through as many as its penetration, its energy under 0.4, or 35 m away. Their tracers handed to the renderer.
    fn step_bullets(&mut self, elapsed: f64) {
        if self.firing && self.active_tool == SandboxTool::Shoot {
            self.fire_acc += elapsed;
            let interval = 1.0 / FIRE_RATE;
            while self.fire_acc >= interval {
                self.fire_acc -= interval;
                self.spawn_bullet();
            }
        }
        let full = 1.2 + MUZZLE * 0.55;
        let radius = SHOT_RADIUS_CM * 0.01 * (0.7 + MUZZLE * 0.08);
        let impulse = 0.25 + MUZZLE * 0.12;
        let mut bullets = std::mem::take(&mut self.bullets);
        for b in &mut bullets {
            let d = elapsed * b.speed;
            b.tail = b.t;
            let mut travelled = 0.0;
            while travelled < d && !b.done {
                let p = b.ro + b.rd * b.t;
                let Some(hit) = self.world.raycast(p, b.rd, d - travelled) else {
                    b.t += d - travelled;
                    break;
                };
                travelled += hit.distance_m + 0.02;
                let object = match hit.target {
                    tp_world::WorldHitTarget::DynamicBody(o)
                    | tp_world::WorldHitTarget::StaticObject(o)
                    | tp_world::WorldHitTarget::ActorPart(o) => Some(o),
                    tp_world::WorldHitTarget::Terrain { .. } => None,
                };
                self.world.apply_command(Command::Bullet {
                    point: hit.point,
                    direction: b.rd,
                    radius_m: radius,
                    energy: full * (b.energy / full).max(0.25),
                    impulse,
                    object,
                });
                b.penetration -= 1;
                b.energy *= 0.55;
                b.t += hit.distance_m + 0.02;
                if b.penetration <= 0 || b.energy < 0.4 {
                    b.done = true;
                }
            }
            if b.t > 35.0 {
                b.done = true;
            }
        }
        bullets.retain(|b| !b.done);
        self.renderer.bullets = bullets.iter().map(|b| [(b.ro + b.rd * b.tail).to_array(), (b.ro + b.rd * b.t).to_array()]).collect();
        self.bullets = bullets;
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&self.ctx.device, &self.surface_config);
    }

    fn poll_hot_reload(&mut self) {
        let Some(ref reloader) = self.reloader else {
            return;
        };
        let events = reloader.poll();
        if events.is_empty() {
            return;
        }
        let shader_results = self.renderer.reload_shaders(&self.ctx, &events);
        for res in shader_results {
            match res {
                Ok(name) => self.set_toast(format!("Hot-reloaded shader '{name}.wgsl'")),
                Err(err) => {
                    eprintln!("Hot-reload shader error: {err}");
                    self.set_toast(format!("Shader error: {err}"));
                }
            }
        }
        let current_file = format!("{}.json", self.current_scene);
        for ev in &events {
            if let ReloadEvent::SceneJson { path } = ev {
                if path.file_name().and_then(|s| s.to_str()) == Some(current_file.as_str()) {
                    let id = self.current_scene.clone();
                    self.switch_scene(&id);
                    break;
                }
            }
        }
    }

    /// `--play`: the frames timed, the actions due done.
    fn play_next(&mut self, now: Instant) {
        let Some((last, worst, slow)) = self.played.as_mut() else { return };
        let ms = (now - self.last_frame).as_secs_f64() * 1e3;
        *worst = worst.max(ms);
        *slow += u32::from(ms > 33.0);
        let due = self.play.front().is_some_and(|(at, _)| now >= *at);
        if !due {
            return;
        }
        let (e, toast) = (self.camera.eye, self.toast.as_ref().map_or("", |(t, _)| t.as_str()));
        println!("play: after {last}: the longest frame {worst:.1} ms, {slow} over 33 ms (eye {:.2}, {:.2}, {:.2}) {toast}", e[0], e[1], e[2]);
        let Some((_, action)) = self.play.pop_front() else {
            self.played = None;
            return;
        };
        // (`dig=0.6`, `explode=2.5`: the tool's size set first, m; `scene=<id>`)
        let (name, value) = action.split_once('=').map_or((action.as_str(), None), |(n, v)| (n, Some(v)));
        let size = value.and_then(|r| r.parse::<f64>().ok());
        match name {
            "dig" => {
                self.tool_sizes.dig_m = size.unwrap_or(self.tool_sizes.dig_m);
                self.active_tool = SandboxTool::Dig;
            }
            "explode" => {
                self.tool_sizes.blast_m = size.unwrap_or(self.tool_sizes.blast_m);
                self.active_tool = SandboxTool::Explode;
            }
            "torch" => self.active_tool = SandboxTool::Torch,
            "crowns" => {
                self.renderer.options.near_crowns = !self.renderer.options.near_crowns;
                self.reload_in_place();
            }
            "weather-panel" => ui_weather::open(&self.egui_ctx),
            // (another scene loaded, as the scene list loads it)
            "scene" => self.switch_scene(value.unwrap_or_default()),
            // (`storm`, `downpour`, `clear`…: the weather chosen by name, as the F3 panel's buttons send it; else the Actors & Vehicles section's)
            other => {
                if let Some(p) = WeatherPreset::ALL.into_iter().find(|p| p.name() == other) {
                    self.world.apply_command(Command::Weather(p.command_at([self.camera.eye[0], self.camera.eye[2]], true)));
                } else {
                    // (with its value: `vehicle=1`)
                    self.play_actors(if value.is_some() { &action } else { other });
                }
            }
        }
        if matches!(name, "dig" | "explode" | "torch") {
            self.fire_active_tool();
        }
        self.played = Some((action, 0.0, 0));
    }

    /// The scene loaded again, seen from where the eye is (an option its trees are made with changed).
    fn reload_in_place(&mut self) {
        let (id, seen_from) = (self.current_scene.clone(), self.camera);
        self.switch_scene(&id);
        self.camera = seen_from;
    }

    /// `--shot`'s frame saved (`target`), then the app closes.
    fn save_shot(&self, target: &tp_render::OffscreenTarget, path: &std::path::Path) {
        match target.save_png(&self.ctx, path) {
            Ok(()) => println!(
                "tp-app: frame saved to {} ({} regional nodes sampled, {} requests in flight)",
                path.display(),
                self.renderer.objects.regional_received(),
                self.renderer.objects.regional_busy()
            ),
            Err(e) => eprintln!("tp-app: the frame not saved: {e}"),
        }
    }

    /// `F1`: Cinema Mode on or off (no HUD at all; the tools still work, silently); a rail playing stopped, the HUD back.
    fn toggle_cinema(&mut self) {
        if self.cinema.recording.is_some() {
            // (no HUD while recording: Esc or F2 stops it)
        } else if self.cinema.playing.is_some() {
            self.cinema.stop();
            self.fly.reset();
            self.cinema.on = false;
        } else {
            self.cinema.on = !self.cinema.on;
        }
    }

    /// `F2`: the rail played from its start in Cinema Mode, or stopped (the HUD as it was).
    fn play_rail(&mut self) {
        if self.cinema.recording.is_some() {
            self.finish_recording(true);
        } else if self.cinema.playing.is_some() {
            self.cinema.stop();
            self.fly.reset();
            self.set_toast("Rail stopped");
        } else {
            match self.cinema.play() {
                Ok(()) => self.fly.reset(),
                Err(why) => self.set_toast(why),
            }
        }
    }

    /// What the Cinema Mode section asked (and the keys `[`, `]`).
    fn cinema_ask(&mut self, ask: cinema::Ask) {
        let here = cinema::Keyframe::of(&self.camera);
        let rail = &mut self.cinema.rail;
        let toast = match ask {
            cinema::Ask::Toggle => return self.toggle_cinema(),
            cinema::Ask::Fullscreen => return cinema::toggle_fullscreen(&self.window),
            cinema::Ask::PlayRail => return self.play_rail(),
            cinema::Ask::Record => return self.start_recording(false),
            cinema::Ask::SetStart => {
                rail.start = Some(here);
                "Rail: start set".to_string()
            }
            cinema::Ask::SetEnd => {
                rail.end = Some(here);
                "Rail: end set".to_string()
            }
            cinema::Ask::AddKeyframe => {
                rail.between.push(here);
                format!("Rail: keyframe {} added before the end", rail.between.len())
            }
            cinema::Ask::ClearRail => {
                rail.clear();
                "Rail cleared".to_string()
            }
            cinema::Ask::SaveRail => self.cinema.save_rail(&self.current_scene).unwrap_or_else(|e| e),
            cinema::Ask::LoadRail => self.cinema.load_rail().unwrap_or_else(|e| e),
        };
        self.set_toast(toast);
    }

    /// "Record PNGs" (`--record-dir`): a PNG sequence of the rail's whole time (one pass) or of `record_seconds`, at `record_fps`, in
    /// Cinema Mode with the quality held; into `record_dir` or `captures/<scene>-<time>`.
    fn start_recording(&mut self, exit_after: bool) {
        if self.cinema.recording.is_some() {
            return;
        }
        let c = &self.cinema;
        let dir = if c.record_dir.trim().is_empty() {
            PathBuf::from("captures").join(format!("{}-{}", self.current_scene, cinema::stamp()))
        } else {
            PathBuf::from(c.record_dir.trim())
        };
        let seconds = if c.rail.ready() { c.rail.total_s() } else { c.record_seconds };
        let frames = (seconds * f64::from(c.record_fps)).round().max(1.0) as u32;
        let (w, h) = (self.surface_config.width, self.surface_config.height);
        let target = tp_render::OffscreenTarget::with_format(&self.ctx.device, w, h, self.surface_config.format);
        match cinema::Recording::new(dir, c.record_fps, frames, 1.0 / FIXED_DT * self.time_scale, target, c.on) {
            Ok(mut rec) => {
                rec.exit_after = exit_after;
                println!("tp-app: recording {frames} frames at {} fps ({seconds:.2} s, {w}x{h}) into {}", rec.fps, rec.dir.display());
                self.cinema.on = true;
                if self.cinema.rail.ready() {
                    let _ = self.cinema.play();
                }
                self.cinema.recording = Some(rec);
                self.fly.reset();
            }
            Err(e) => {
                eprintln!("tp-app: not recording: {e}");
                self.set_toast(format!("Not recording: {e}"));
                self.done |= exit_after;
            }
        }
    }

    /// A frame of the recording: drawn offscreen at the recording's size (no surface, no HUD), its pixels to the PNG pool; the window's
    /// title says how far it is.
    fn record_frame(&mut self) {
        let elapsed_s = self.world.time_s as f32;
        let shaken = tp_game::shake_camera(&self.camera, &mut self.shakes);
        let Some(rec) = self.cinema.recording.as_mut() else { return };
        let (w, h) = (rec.target.width, rec.target.height);
        if let Ok(stats) = self.renderer.render_frame(&self.ctx, &shaken, &rec.target.view, w, h, elapsed_s) {
            self.last_stats = stats;
        }
        match rec.target.read_rgba8(&self.ctx) {
            Ok(pixels) => rec.push(pixels),
            Err(e) => {
                eprintln!("tp-app: frame {} not read: {e}", rec.frame + 1);
                rec.frame += 1;
            }
        }
        self.window.set_title(&format!("toopetit-rs — {} — recording frame {} of {}", self.current_scene, rec.frame, rec.frames));
        if rec.done() {
            self.finish_recording(false);
        }
    }

    /// The recording ended (all its frames, or Esc, F2, the window closed): the frames sent written, the `ffmpeg` command printed,
    /// the rail stopped, the HUD as it was.
    fn finish_recording(&mut self, cancelled: bool) {
        let Some(mut rec) = self.cinema.recording.take() else { return };
        let (written, error) = rec.finish();
        self.cinema.stop();
        self.cinema.on = rec.hidden_before;
        self.fly.reset();
        self.window.set_title(&format!("toopetit-rs — {}", self.current_scene));
        let what = format!(
            "{written} of {} frames written to {} in {:.1} s{}",
            rec.frames,
            rec.dir.display(),
            rec.started.elapsed().as_secs_f64(),
            if cancelled { " (stopped)" } else { "" }
        );
        println!("tp-app: {what}");
        if let Some(e) = error {
            eprintln!("tp-app: a frame not written: {e}");
        }
        if written > 0 {
            println!("{}", rec.ffmpeg());
        }
        self.set_toast(what);
        if rec.exit_after {
            self.done = true;
        }
    }

    fn render(&mut self) {
        let now = Instant::now();
        self.play_next(now);
        if self.record_at.is_some_and(|at| now >= at) {
            self.record_at = None;
            self.start_recording(true);
        }
        // (recording: exactly a frame's time, whatever the frame took)
        let dt_s = match &self.cinema.recording {
            Some(rec) => rec.dt(),
            None => (now - self.last_frame).as_secs_f64().clamp(1e-4, 0.1),
        };
        self.last_frame = now;
        let inst_fps = 1.0 / dt_s;
        self.fps_ema = self.fps_ema * 0.92 + inst_fps * 0.08;

        self.poll_hot_reload();
        // (a character asked for in the scene still there, its model read)
        if let Some(u) = self.actor_models.poll().filter(|u| u.scene == self.current_scene) {
            self.use_actor_tool(u, false);
        }
        // (the free camera damped in Cinema Mode or with "Smooth Camera"; never while a character, a vehicle or a rail holds it)
        let holds = self.actors_ui.holds_camera();
        let (move_k, look_k) = if holds { (0.0, 0.0) } else { self.cinema.smoothing() };
        self.fly.set_smoothing(move_k, look_k);
        if !holds && self.cinema.playing.is_none() {
            self.fly.step(&mut self.camera, dt_s);
        }

        // Step the live simulation at fixed 60 Hz with smooth time scaling.
        self.world.focus = DVec3::from_array(self.camera.eye);
        self.world.pace.target_scale = self.time_scale;
        if self.sim_running {
            let substeps = match &self.cinema.recording {
                Some(rec) => rec.steps_now() as usize,
                None => self.world.pace.advance(dt_s),
            };
            for i in 0..substeps {
                if i + 1 == substeps {
                    self.sync.before_step(&self.world);
                }
                self.before_world_step();
                let _snap = self.world.step(FIXED_DT);
                self.after_world_step();
            }
            let alpha = if self.cinema.recording.is_some() {
                1.0
            } else {
                (self.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0)
            };
            self.sync.objects_at(&mut self.world, &mut self.renderer, alpha);
            // (the water's and lava's changed tiles, a bounded number a frame: a river changes hundreds at every step)
            let aspect = self.surface_config.width as f64 / self.surface_config.height.max(1) as f64;
            self.sync.water(&self.ctx, &mut self.renderer, &mut self.world, &self.camera, aspect);
        }
        // (a character or a vehicle held: the camera where the game SDK's rig puts it)
        self.place_held_camera(dt_s);
        // (a rail playing: the camera on it, after anything else placed it)
        if self.cinema.playing.is_some() {
            if let Some(pose) = self.cinema.advance(dt_s) {
                pose.put(&mut self.camera);
            }
            if self.cinema.playing.is_none() {
                self.fly.reset();
            }
        }
        // (the bullets in flight, their hits carved before the terrain's edits are taken)
        self.step_bullets(dt_s);
        // (the terrain's bricks dug, built, blasted or pressed, the scattered objects taken out of its tree: `WorldSync::terrain`)
        self.sync.terrain(&mut self.world, &mut self.renderer);

        // (recording: the frame offscreen only, no surface to lose a frame to; F and E still answered)
        if self.cinema.recording.is_some() {
            self.cinema.hold_quality(&mut self.renderer.options.budget);
            drop(self.egui_state.take_egui_input(&self.window));
            self.record_frame();
            self.apply_actors_panel();
            return;
        }

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.ctx.device, &self.surface_config);
                return;
            }
            _ => return,
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let t_cpu = Instant::now();
        // (the simulation's clock, as the oracle's effects: the weather, the water and the grass stop with the simulation)
        let elapsed_s = self.world.time_s as f32;
        // (the camera drawn, shaken by blasts nearby; picking, the tools and the world's focus read it unshaken: `app.ts:camera`)
        let shaken = tp_game::shake_camera(&self.camera, &mut self.shakes);
        if let Ok(stats) = self.renderer.render_frame(
            &self.ctx,
            &shaken,
            &view,
            self.surface_config.width,
            self.surface_config.height,
            elapsed_s,
        ) {
            self.last_stats = stats;
        }
        // (`TP_LOAD_TRACE`: how long after the load the regional objects went on refining: until their last node came)
        if let Some((loaded, n, at)) = self.regional_wait {
            let (now_n, busy) = (self.renderer.objects.regional_received(), self.renderer.objects.regional_busy());
            if now_n != n {
                self.regional_wait = Some((loaded, now_n, Instant::now()));
            } else if busy == 0 && at.elapsed().as_secs_f64() > 1.0 {
                eprintln!("tp-app: regional nodes settled {:.2} s after the load ({now_n} sampled)", (at - loaded).as_secs_f64());
                self.regional_wait = None;
            }
        }
        // (`--shot`: this frame drawn again offscreen and saved, as `tp-bench gpu` saves its; with `--shot-ui`, once the panels are
        // drawn over it, below)
        let mut shot = None;
        if let Some((path, at)) = self.shot.clone() {
            if Instant::now() >= at {
                let (w, h) = (self.surface_config.width, self.surface_config.height);
                let target = tp_render::OffscreenTarget::with_format(&self.ctx.device, w, h, self.surface_config.format);
                let _ = self.renderer.render_frame(&self.ctx, &shaken, &target.view, w, h, elapsed_s);
                shot = Some((target, path));
                self.shot = None;
                self.done = true;
            }
        }
        if !self.shot_ui {
            if let Some((target, path)) = shot.take() {
                self.save_shot(&target, &path);
            }
        }
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        self.cpu_ms_ema = self.cpu_ms_ema * 0.9 + cpu_ms * 0.1;

        // (Cinema Mode, `cinema.rs`: no HUD at all, the frame budget paused while it lasts)
        self.cinema.hold_quality(&mut self.renderer.options.budget);
        let hidden = self.cinema.hud_hidden();
        let mut actions = ui::UiActions::default();
        let mut springs = ui::SpringPanel { rate: self.spring_rate, count: self.world.user_springs().len(), speed: self.water_speed };
        let mut granular = ui_granular::GranularPanel::of(&self.world);
        // (egui run with the HUD, and once more as it goes: an empty frame, so that nothing it knew of the panels, the pointer over one
        // or a field holding the keys, outlives them; then not at all, its input dropped)
        let mut drawn = None;
        if self.cinema.egui_runs() {
            let toast_str = self
                .toast
                .as_ref()
                .and_then(|(m, until)| if Instant::now() < *until { Some(m.as_str()) } else { None });
            let raw_input = self.egui_state.take_egui_input(&self.window);
            let held_view = self.held_view();
            let full_output = self.egui_ctx.run_ui(raw_input, |ctx| {
                if hidden {
                    return;
                }
                actions = ui::draw_overlay(
                    ctx,
                    self.show_overlay,
                    &self.ctx.caps,
                    &self.last_stats,
                    &self.world.stats,
                    &mut self.sim_running,
                    &mut self.time_scale,
                    &mut self.active_tool,
                    // (the weather in play, not the last button: a slider moves it away from every preset)
                    WeatherPreset::in_play(&self.world.scene_weather, self.world.weather_time()),
                    self.fps_ema,
                    self.cpu_ms_ema,
                    &self.camera,
                    self.fly.speed_mps,
                    &self.current_scene,
                    &self.available_scenes,
                    &mut self.renderer.options,
                    toast_str,
                    &mut springs,
                    &mut self.tool_sizes,
                    &mut |ui: &mut egui::Ui| {
                        ui_actors::section(ui, &mut self.actors_ui);
                        ui_granular::section(ui, &mut granular);
                        ui_weather::toggle(ui);
                        cinema::section(ui, &mut self.cinema, &self.camera);
                    },
                );
                if self.active_tool == SandboxTool::Slice {
                    ui::draw_slice_line(ctx, f64::from(self.slice_turn) * std::f64::consts::FRAC_PI_4);
                }
                ui_weather::draw(ctx, self.show_overlay, &mut self.world, &mut self.renderer, &self.camera);
                ui_actors::hud(ctx, &self.actors_ui, held_view);
            });
            self.egui_state.handle_platform_output(&self.window, full_output.platform_output);
            let clipped = self.egui_ctx.tessellate(full_output.shapes, self.window.scale_factor() as f32);
            drawn = Some((clipped, full_output.textures_delta));
        } else {
            drop(self.egui_state.take_egui_input(&self.window));
        }
        self.cinema.egui_ran();
        granular.apply(&mut self.world);
        self.spring_rate = springs.rate;
        self.apply_actors_panel();
        if springs.speed != self.water_speed {
            self.water_speed = springs.speed;
            self.world.start_water_thread(self.water_speed);
        }

        // (the panels drawn over the image, and over `--shot-ui`'s shot; no pass when nothing is drawn: Cinema Mode)
        if let Some((clipped, textures)) = &drawn {
            let screen_desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.surface_config.width, self.surface_config.height],
                pixels_per_point: self.window.scale_factor() as f32,
            };
            let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-egui") });
            for (id, delta) in &textures.set {
                self.egui_renderer.update_texture(&self.ctx.device, &self.ctx.queue, *id, delta);
            }
            if !clipped.is_empty() {
                self.egui_renderer.update_buffers(&self.ctx.device, &self.ctx.queue, &mut enc, clipped, &screen_desc);
                let targets = std::iter::once(&view).chain(shot.as_ref().map(|(target, _)| &target.view));
                for (i, target) in targets.enumerate() {
                    let mut rpass = enc
                        .begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some(if i == 0 { "tp-egui-pass" } else { "tp-egui-shot" }),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: target,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        })
                        .forget_lifetime();
                    self.egui_renderer.render(&mut rpass, clipped, &screen_desc);
                }
            }
            self.ctx.queue.submit(Some(enc.finish()));
        }
        if let Some((target, path)) = shot {
            self.save_shot(&target, &path);
        }
        if let Some((_, textures)) = &drawn {
            for id in &textures.free {
                self.egui_renderer.free_texture(id);
            }
        }

        output.present();
        if self.measure.as_mut().is_some_and(|m| m.frame(&self.last_stats)) {
            self.done = true;
        }

        if let Some(next) = actions.load_scene {
            self.switch_scene(&next);
        } else if actions.reload_scene {
            let id = self.current_scene.clone();
            self.switch_scene(&id);
        } else if actions.reload_in_place {
            self.reload_in_place();
        }
        if actions.reset_camera {
            self.camera = self.default_camera;
            self.fly.reset();
        }
        if actions.stop_springs {
            let n = self.world.stop_user_springs();
            self.set_toast(format!("{n} springs stopped"));
        }
        if actions.undo {
            match self.world.apply_command(Command::Undo { mode: UndoMode::Live }) {
                CommandOutcome::Undone(id) => self.set_toast(format!("Undid transaction #{id}")),
                CommandOutcome::Refused(msg) => self.set_toast(msg),
                _ => {}
            }
        }
        if actions.redo {
            match self.world.apply_command(Command::Redo) {
                CommandOutcome::Redone(id) => self.set_toast(format!("Redid transaction #{id}")),
                CommandOutcome::Refused(msg) => self.set_toast(msg),
                _ => {}
            }
        }
        for ask in std::mem::take(&mut self.cinema.asked) {
            self.cinema_ask(ask);
        }
        if let Some(preset) = actions.weather_preset {
            // (`weather/v1`, as the oracle's panel: the preset's fields over 4 s, the events before forgotten)
            match self.world.apply_command(Command::Weather(preset.command_at([self.camera.eye[0], self.camera.eye[2]], true))) {
                CommandOutcome::Refused(msg) => self.set_toast(msg),
                _ => self.set_toast(format!("Weather: {}", preset.name())),
            }
        }
    }
}

struct AppRunner {
    cfg: CliConfig,
    state: Option<Box<ActiveApp>>,
}

impl ApplicationHandler for AppRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let (w, h) = self.cfg.measure.window.unwrap_or((1280, 720));
        let attrs = Window::default_attributes()
            .with_title(format!("toopetit-rs — {}", self.cfg.scene_id))
            .with_decorations(self.cfg.measure.window.is_none())
            .with_inner_size(PhysicalSize::new(w, h));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        match ActiveApp::new(window, &self.cfg) {
            Ok(mut app) => {
                app.command_line_cinema(&self.cfg);
                self.state = Some(app);
            }
            Err(e) => {
                eprintln!("FATAL: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(app) = self.state.as_mut() else {
            return;
        };
        let mut resp = app.egui_state.on_window_event(&app.window, &event);
        // (Cinema Mode: no panel to take a click or a key)
        resp.consumed &= !app.cinema.hud_hidden();
        match event {
            WindowEvent::CloseRequested => {
                // (a recording's frames written first)
                app.finish_recording(true);
                event_loop.exit();
            }
            WindowEvent::Resized(sz) => app.resize(sz),
            WindowEvent::RedrawRequested => {
                app.render();
                if app.done {
                    event_loop.exit();
                }
            }
            WindowEvent::MouseInput { button: MouseButton::Right, state, .. } => {
                app.fly.looking = state == ElementState::Pressed;
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } if !resp.consumed => {
                app.fire_active_tool();
            }
            WindowEvent::MouseInput { button: MouseButton::Left, state: ElementState::Released, .. } => {
                app.firing = false;
            }
            WindowEvent::MouseWheel { delta, .. } if !resp.consumed => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
                app.fly.on_scroll(lines);
            }
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                let pressed = key_ev.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = key_ev.physical_key {
                    if pressed && code == KeyCode::F3 {
                        app.show_overlay = !app.show_overlay;
                    } else if pressed && code == KeyCode::F1 {
                        app.toggle_cinema();
                    } else if pressed && code == KeyCode::F11 {
                        cinema::toggle_fullscreen(&app.window);
                    } else if pressed && code == KeyCode::F5 {
                        let id = app.current_scene.clone();
                        app.switch_scene(&id);
                    } else if pressed && code == KeyCode::KeyR && !resp.consumed {
                        app.camera = app.default_camera;
                        app.fly.reset();
                    } else if pressed && code == KeyCode::F2 {
                        app.play_rail();
                    } else if pressed && matches!(code, KeyCode::BracketLeft | KeyCode::F6) && !resp.consumed {
                        app.cinema_ask(cinema::Ask::SetStart);
                    } else if pressed && matches!(code, KeyCode::BracketRight | KeyCode::F7) && !resp.consumed {
                        app.cinema_ask(cinema::Ask::SetEnd);
                    } else if pressed && code == KeyCode::F8 && !resp.consumed {
                        app.cinema_ask(cinema::Ask::AddKeyframe);
                    } else if pressed && code == KeyCode::KeyT && !resp.consumed && app.active_tool == SandboxTool::Slice {
                        app.slice_turn = (app.slice_turn + 1) % 4;
                    } else if pressed && code == KeyCode::KeyF && !resp.consumed {
                        app.toggle_character();
                    } else if pressed && code == KeyCode::KeyE && !resp.consumed {
                        app.toggle_vehicle();
                    } else if pressed && code == KeyCode::KeyP && !resp.consumed {
                        app.sim_running = !app.sim_running;
                        app.set_toast(if app.sim_running { "Simulation resumed" } else { "Simulation paused" });
                    } else if pressed && code == KeyCode::KeyZ && !resp.consumed {
                        match app.world.apply_command(Command::Undo { mode: UndoMode::Live }) {
                            CommandOutcome::Undone(id) => app.set_toast(format!("Undid transaction #{id}")),
                            CommandOutcome::Refused(why) => app.set_toast(why),
                            _ => {}
                        }
                    } else if pressed && code == KeyCode::KeyY && !resp.consumed {
                        match app.world.apply_command(Command::Redo) {
                            CommandOutcome::Redone(id) => app.set_toast(format!("Redid transaction #{id}")),
                            CommandOutcome::Refused(why) => app.set_toast(why),
                            _ => {}
                        }
                    } else if pressed
                        && !resp.consumed
                        && matches!(
                            code,
                            KeyCode::Digit0
                                | KeyCode::Digit1
                                | KeyCode::Digit2
                                | KeyCode::Digit3
                                | KeyCode::Digit4
                                | KeyCode::Digit5
                                | KeyCode::Digit6
                                | KeyCode::Digit7
                                | KeyCode::Digit8
                                | KeyCode::Digit9
                        )
                    {
                        let idx = match code {
                            KeyCode::Digit1 => 0,
                            KeyCode::Digit2 => 1,
                            KeyCode::Digit3 => 2,
                            KeyCode::Digit4 => 3,
                            KeyCode::Digit5 => 4,
                            KeyCode::Digit6 => 5,
                            KeyCode::Digit7 => 6,
                            KeyCode::Digit8 => 7,
                            KeyCode::Digit9 => 8,
                            _ => 9,
                        };
                        app.active_tool = SandboxTool::ALL[idx];
                        app.set_toast(format!("Tool: {}", app.active_tool.label()));
                    } else if pressed && code == KeyCode::Escape {
                        // (a recording or a rail stopped, then out of Cinema Mode: Escape quits from the HUD only)
                        if app.cinema.recording.is_some() || app.cinema.playing.is_some() {
                            app.play_rail();
                        } else if app.cinema.on {
                            app.toggle_cinema();
                        } else {
                            event_loop.exit();
                        }
                    } else if !resp.consumed || !pressed {
                        app.fly.on_key(code, pressed);
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(app) = self.state.as_mut() else {
            return;
        };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            app.fly.on_mouse_delta(&mut app.camera, dx, dy);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(app) = self.state.as_ref() {
            app.window.request_redraw();
        }
    }
}

fn main() {
    let cfg = CliConfig::parse();
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = AppRunner { cfg, state: None };
    event_loop.run_app(&mut runner).expect("run event loop");
}
