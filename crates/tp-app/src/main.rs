//! `tp-app` — Native `winit 0.30` + `wgpu 29` + `egui 0.35` playable voxel viewer &
//! live simulation sandbox for `toopetit-rs`.
//!
//! Controls:
//! - Right Mouse Button (hold) + Move: Look around
//! - Left Mouse Button: Apply active sandbox tool (Dig / Explode / Shoot / Fire / Water / Actor / Spring)
//! - WASD / Arrow Keys + Space/E (up) + C/Q (down): Fly camera (Shift = 4x boost, Ctrl = 0.25x slow)
//! - Mouse Wheel: Adjust fly speed
//! - 1..8: Select sandbox tool | P: Pause/Resume simulation | Z/Y: Undo/Redo
//! - F3: Toggle the telemetry, physics and visual control panel
//! - F5: Reload current scene JSON from disk | R: Reset camera

mod actor_tool;
mod camera;
mod measure;
mod ui;

use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_physics::ObjectId;
use tp_render::splashes::{Jet, SplashWorld, Splashes};
use tp_render::{
    Camera, GpuContext, HotReloader, ReloadEvent, RenderStats, SeaMapData, ShaderLibrary,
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

use crate::camera::FlyController;
use crate::ui::SandboxTool;

struct CliConfig {
    scene_id: String,
    scenes_dir: PathBuf,
    shaders_dir: PathBuf,
    /// `--shot=<png>`: the frame saved there `--shot-after=<s>` seconds (6 by default) after the scene's load, then the app closes.
    shot: Option<(PathBuf, f64)>,
    measure: measure::MeasureArgs,
    /// `--play=<s>:<action>,…`: at those seconds after the scene's load, what the player would do where the camera looks (`dig`, `explode`,
    /// `crowns`: the F3 panel's "Fine Crowns" changed, `end`: nothing), the longest frame of each stretch between two printed.
    play: Vec<(f64, String)>,
    /// `--eye=x,y,z,yaw,pitch`: where the camera stands, instead of the scene's.
    eye: Option<[f64; 5]>,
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
            for cand in [
                PathBuf::from(r"C:\Development\Projects\test-voxel-engine\scenes"),
                PathBuf::from("scenes"),
                PathBuf::from("../test-voxel-engine/scenes"),
            ] {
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
        let play = flag("play").unwrap_or_default().split(',').filter_map(|a| a.split_once(':').and_then(|(s, a)| Some((s.parse().ok()?, a.to_string())))).collect();
        let eye = flag("eye").and_then(|e| e.split(',').filter_map(|v| v.parse().ok()).collect::<Vec<f64>>().try_into().ok());
        Self {
            scene_id,
            scenes_dir,
            shaders_dir,
            shot,
            measure: measure::MeasureArgs::parse(&flag),
            play,
            eye,
        }
    }
}

/// The share of a blast's crater thrown as loose matter (the oracle's grenades' and thrown charges' `loose`).
const BLAST_LOOSE: f64 = 0.1;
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
    renderer: VoxelRenderer,
    world: VoxelWorld,
    synced_revisions: HashMap<ObjectId, (String, u64)>,
    sim_running: bool,
    time_scale: f64,
    /// `--shot`: where and when the frame is saved; `done` once it is (the app then closes).
    shot: Option<(PathBuf, Instant)>,
    measure: Option<measure::Measure>,
    /// `--play`: the actions left, the last one done, and the frames since: the longest (ms), those over 33 ms.
    play: std::collections::VecDeque<(Instant, String)>,
    played: Option<(String, f64, u32)>,
    done: bool,
    active_tool: SandboxTool,
    /// The Slice tool's cut, turned about the line of sight (eighths of a turn from upright).
    slice_turn: u32,
    current_weather: WeatherPreset,
    blast_seed: u32,
    /// The Actor tool's actors so far (their ids).
    actor_seq: u32,
    actor_models: actor_tool::ActorToolModels,
    /// What the Spring tool's next spring gives (L/s); the water's steps a world step.
    spring_rate: f64,
    water_speed: usize,
    /// The bullets in flight (16 at most), the button held (`firing`) and the time toward the next shot.
    bullets: Vec<Bullet>,
    firing: bool,
    fire_acc: f64,
    /// The camera shaken by blasts near it (`app.ts:shakes`): when each began, its amplitude (m).
    shakes: Vec<(Instant, f64)>,
    /// The page's own drops (`renderer.ts:splash`): bodies falling into the water, the rain on the ground, the waterfalls, the jets.
    splashes: Splashes,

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
    last_frame: Instant,
    fps_ema: f64,
    cpu_ms_ema: f64,
    last_stats: RenderStats,
    toast: Option<(String, Instant)>,
}

impl ActiveApp {
    fn new(window: Arc<Window>, cfg: &CliConfig) -> Result<Self, String> {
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

        let mut renderer = VoxelRenderer::new(&ctx, cfg.shaders_dir.clone(), format)
            .map_err(|e| format!("VoxelRenderer::new failed: {e}"))?;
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
        renderer.options.frond_range = Some([75.0, 0.8]);
        renderer.options.frond_thin = Some([25.0, 55.0]);
        renderer.options.frond_fill = Some([2.0, 1.67]);
        renderer.options.crown_air = Some([10.0, 14.0]);
        // (a turn shows the coarse ground and its forests at once: the nodes no ray asked for refined to four times coarser than the view
        // wants, the children of those asked for asked as they arrive)
        renderer.tree_lod.coarse_ahead = 4.0;
        renderer.tree_lod.follow_asks = true;
        // (14 km for any scene with terrain, Yohan's wish; `--view-km=km` for every scene with a view, `--view-km=0` the scene's own)
        renderer.options.view_distance_m = cfg.measure.view_km.filter(|&km| km > 0.0).map(|km| (km * 1000.0) as f32);
        renderer.options.outdoor_view_m = cfg.measure.view_km.is_none().then_some(14_000.0);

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

        let mut world = VoxelWorld::from_loaded_scene(&loaded);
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
        world.play_water(&loaded, tp_world::WATER_SPEED);
        // (its columns made out of the step, as the oracle's page starts its generation workers)
        world.terrain.start_pool(0);
        let mut splashes = splashes_of(&world);
        let aspect = surface_config.width as f64 / surface_config.height.max(1) as f64;
        sync_water(&ctx, &mut renderer, &mut world, &mut splashes, &camera, aspect, true);
        let synced_revisions: HashMap<ObjectId, (String, u64)> = world
            .objects
            .iter()
            .map(|(id, o)| (id, (o.name.clone(), o.revision)))
            .collect();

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

        Ok(Self {
            window,
            surface,
            surface_config,
            ctx,
            renderer,
            world,
            synced_revisions,
            sim_running: true,
            time_scale: 1.0,
            active_tool: SandboxTool::Inspect,
            slice_turn: 0,
            current_weather: WeatherPreset::Clear,
            blast_seed: 1,
            actor_seq: 0,
            actor_models: Default::default(),
            spring_rate: SPRING_RATE,
            water_speed: tp_world::WATER_SPEED,
            bullets: Vec::new(),
            firing: false,
            fire_acc: 0.0,
            shakes: Vec::new(),
            splashes,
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
            last_frame: Instant::now(),
            fps_ema: 60.0,
            cpu_ms_ema: 0.0,
            last_stats: RenderStats::default(),
            toast: None,
            shot: cfg.shot.as_ref().map(|(p, s)| (p.clone(), Instant::now() + Duration::from_secs_f64(*s))),
            measure: cfg.measure.seconds.map(measure::Measure::new),
            play: cfg.play.iter().map(|(s, a)| (Instant::now() + Duration::from_secs_f64(*s), a.clone())).collect(),
            played: (!cfg.play.is_empty()).then(|| ("start".to_string(), 0.0, 0)),
            done: false,
        })
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(4)));
    }

    fn switch_scene(&mut self, scene_id: &str) {
        let source = FsAssetSource::new(&self.scenes_dir);
        match load_scene(scene_id, &source) {
            Ok(loaded) => match self.renderer.load_scene(&self.ctx, &loaded) {
                Ok(cam) => {
                    self.current_scene = scene_id.to_string();
                    self.camera = cam;
                    self.default_camera = cam;
                    // (the world before freed on a thread of its own: `ville`'s takes seconds)
                    tp_render::drop_later(std::mem::replace(&mut self.world, VoxelWorld::from_loaded_scene(&loaded)));
                    if !self.world.particle_water.particles.is_empty() {
                        if let Some(gpu_water) = tp_render::WaterPbfGpu::new(&self.ctx) {
                            self.world.set_water_gpu(Some(Box::new(gpu_water)));
                        }
                    }
                    self.world.blast_loose = BLAST_LOOSE;
                    self.world.play_water(&loaded, self.water_speed);
                    self.world.terrain.start_pool(0);
                    self.splashes = splashes_of(&self.world);
                    let aspect = self.surface_config.width as f64 / self.surface_config.height.max(1) as f64;
                    sync_water(&self.ctx, &mut self.renderer, &mut self.world, &mut self.splashes, &self.camera, aspect, true);
                    self.synced_revisions = self
                        .world
                        .objects
                        .iter()
                        .map(|(id, o)| (id, (o.name.clone(), o.revision)))
                        .collect();
                    self.current_weather = WeatherPreset::Clear;
                    let _ = self.renderer.warm_up(
                        &self.ctx,
                        &self.camera,
                        self.surface_config.width,
                        self.surface_config.height,
                        32,
                    );
                    self.set_toast(format!("Loaded scene '{scene_id}'"));
                }
                Err(e) => self.set_toast(format!("Renderer load error: {e}")),
            },
            Err(e) => self.set_toast(format!("Scene load error: {e}")),
        }
    }

    /// Sync moved, edited, spawned, or removed simulation objects into `VoxelRenderer`.
    fn sync_world_to_renderer(&mut self) {
        // 1. Remove deleted objects from renderer.
        let mut stale: Vec<(ObjectId, String)> = Vec::new();
        for (&oid, (name, _)) in &self.synced_revisions {
            if !self.world.objects.contains_key(oid) {
                stale.push((oid, name.clone()));
            }
        }
        for (oid, name) in stale {
            self.renderer.remove_object(&name);
            self.synced_revisions.remove(&oid);
        }

        // 2. Sync poses and dirty/new volumes (not an intact scattered object: the terrain's render tree stamps it).
        for (oid, obj) in &self.world.objects {
            if let Some(s) = obj.scatter {
                if s.intact(obj) {
                    continue;
                }
                // (from its first change on drawn as an object, out of the terrain's tree: `VoxelRenderer::draw_scattered`)
                let ((p, q), d) = (s.stamped_at, obj.volume.dims);
                let o = tp_render::Stamped {
                    id: obj.name.clone(),
                    rule: s.rule,
                    seed: s.seed,
                    column: s.column,
                    position: p.to_array(),
                    rotation: [q.x, q.y, q.z, q.w],
                    dims: [d.x, d.y, d.z],
                };
                let changed = self.synced_revisions.get(&oid).is_none_or(|(_, rev)| *rev != obj.revision);
                let r = obj.rotation;
                let moving = !matches!(obj.mode, tp_world::Mode::Static);
                self.renderer.draw_scattered(&o, &obj.volume, obj.position.to_array(), [r.x, r.y, r.z, r.w], changed, moving);
                self.synced_revisions.insert(oid, (obj.name.clone(), obj.revision));
                continue;
            }
            let pos = obj.position.to_array();
            let rot = [
                obj.rotation.x,
                obj.rotation.y,
                obj.rotation.z,
                obj.rotation.w,
            ];
            let needs_upload = self
                .synced_revisions
                .get(&oid)
                .map(|(_, rev)| *rev != obj.revision)
                .unwrap_or(true);
            // (a regional object: its tree sampled from its document, fed its edited bricks below, never the world's volume; one made
            // at run time, a player's construction, given its tree first)
            if let Some(part) = obj.regional.as_deref() {
                if !self.synced_revisions.contains_key(&oid) && !self.renderer.is_regional_object(&obj.name) {
                    let d = obj.volume.dims;
                    self.renderer.add_regional_object(
                        obj.name.clone(),
                        part.regional.generator.clone(),
                        [d.x, d.y, d.z],
                        pos,
                        rot,
                    );
                }
                self.synced_revisions.insert(oid, (obj.name.clone(), obj.revision));
                continue;
            }
            if needs_upload {
                // (by the bricks that changed when it is drawn already: grains laid on a bush rebuilt it whole at every step)
                self.renderer.update_object_volume(&obj.name, &obj.volume, pos, rot);
                self.synced_revisions.insert(oid, (obj.name.clone(), obj.revision));
            } else if !matches!(obj.mode, tp_world::Mode::Static) {
                self.renderer.sync_object_pose(&obj.name, pos, rot);
            }
        }
    }

    /// The regional objects' edited bricks drawn as they are (`take_regional_edits`).
    fn sync_regional_edits(&mut self) {
        for (oid, keys) in self.world.take_regional_edits() {
            let bricks = self.world.brick_contents(oid, &keys);
            let (name, d) = (self.world.objects[oid].name.clone(), self.world.objects[oid].volume.dims);
            self.renderer.edit_regional_object(&name, bricks, d.to_array());
        }
    }

    /// Execute the active sandbox tool along the center camera ray.
    fn fire_active_tool(&mut self) {
        let eye = DVec3::from_array(self.camera.eye);
        let fwd = DVec3::from_array(self.camera.forward());
        match self.active_tool {
            SandboxTool::Inspect => {
                if let Some(hit) = self.world.reach(eye, fwd, 120.0) {
                    self.set_toast(format!(
                        "Hit {:?} at {:.2} m (mat {})",
                        hit.target, hit.distance_m, hit.material
                    ));
                }
            }
            SandboxTool::Dig => {
                if let Some(hit) = self.world.reach(eye, fwd, 80.0) {
                    if let CommandOutcome::Modify(rep) = self.world.apply_command(Command::Dig {
                        center: hit.point,
                        radius_m: 0.28,
                        material: None,
                    }) {
                        self.set_toast(format!("Dug {} voxels", rep.cells_changed));
                    }
                }
            }
            SandboxTool::Explode => {
                if let Some(hit) = self.world.reach(eye, fwd, 120.0) {
                    self.blast_seed = self.blast_seed.wrapping_add(1);
                    // (its shock wave through the image and the camera shaken, as the oracle's app: `app.ts`, tool `explode`; its
                    // force on the oracle's scale of 100)
                    let (r, force) = (0.65f64, 1600.0f64);
                    let push = 0.03 * (force / 100.0).min(1.5);
                    self.renderer.shockwave(hit.point.to_array(), 3.0 + r * 4.0, push, self.world.time_s);
                    let d = (hit.point - eye).length();
                    let reach = 3.0 + 6.0 * r;
                    let amp = 0.06 * (force / 100.0).min(1.5) * (r / 0.4).min(1.0) / (1.0 + (d / reach) * (d / reach));
                    if amp > 0.002 {
                        self.shakes.push((Instant::now(), amp));
                    }
                    if let CommandOutcome::Explode(rep) = self.world.apply_command(Command::Explode {
                        center: hit.point,
                        radius_m: 0.65,
                        force: 1600.0,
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
                if let Some(hit) = self.world.reach(eye, fwd, 80.0) {
                    self.world.apply_command(Command::Ignite {
                        center: hit.point,
                        radius_m: 0.5,
                    });
                    self.set_toast(format!("Fire bricks active: {}", self.world.fire.len()));
                }
            }
            SandboxTool::Water => {
                if let Some(hit) = self.world.reach(eye, fwd, 80.0) {
                    self.world.apply_command(Command::WaterPour {
                        wx: hit.point.x,
                        wz: hit.point.z,
                        volume_m3: 0.6,
                    });
                    self.set_toast(format!("Water poured ({} active tiles)", self.world.water_counts().0));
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
        println!("play: after {last}: the longest frame {worst:.1} ms, {slow} over 33 ms");
        let Some((_, action)) = self.play.pop_front() else {
            self.played = None;
            return;
        };
        match action.as_str() {
            "dig" => self.active_tool = SandboxTool::Dig,
            "explode" => self.active_tool = SandboxTool::Explode,
            "crowns" => {
                self.renderer.options.near_crowns = !self.renderer.options.near_crowns;
                self.reload_in_place();
            }
            _ => {}
        }
        if matches!(action.as_str(), "dig" | "explode") {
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

    fn render(&mut self) {
        let now = Instant::now();
        self.play_next(now);
        let dt_s = (now - self.last_frame).as_secs_f64().clamp(1e-4, 0.1);
        self.last_frame = now;
        let inst_fps = 1.0 / dt_s;
        self.fps_ema = self.fps_ema * 0.92 + inst_fps * 0.08;

        self.poll_hot_reload();
        // (a character asked for in the scene still there, its model read)
        if let Some(u) = self.actor_models.poll().filter(|u| u.scene == self.current_scene) {
            self.use_actor_tool(u, false);
        }
        self.fly.step(&mut self.camera, dt_s);

        // Step the live simulation at fixed 60 Hz with smooth time scaling.
        self.world.focus = DVec3::from_array(self.camera.eye);
        self.world.pace.target_scale = self.time_scale;
        if self.sim_running {
            let substeps = self.world.pace.advance(dt_s);
            for _ in 0..substeps {
                let _snap = self.world.step(FIXED_DT);
            }
            if substeps > 0 {
                self.sync_world_to_renderer();
                self.sync_regional_edits();
            }
            // (the water's and lava's changed tiles, a bounded number a frame: a river changes hundreds at every step)
            let aspect = self.surface_config.width as f64 / self.surface_config.height.max(1) as f64;
            sync_water(&self.ctx, &mut self.renderer, &mut self.world, &mut self.splashes, &self.camera, aspect, false);
        }
        // (the bullets in flight, their hits carved before the terrain's edits are taken)
        self.step_bullets(dt_s);
        // (the terrain's bricks dug, built, blasted or pressed: its render tree draws them, the columns are never drawn)
        let edits = self.world.take_terrain_edits();
        if !edits.is_empty() {
            // (the grass blades over what was dug or blasted: the loaded columns' tops, as the oracle's page reads its own)
            for (k, g) in self.world.ground_over(&edits, tp_render::blades::GRASS_CELL) {
                self.renderer.blades.set_ground(k.0, k.1, g);
            }
            self.renderer.tree_lod.queue_terrain_edits(edits);
        }
        // (the scattered objects taken out of the terrain's tree: their bricks made again without them, a few ms a frame)
        if self.renderer.tree_lod.unstamps_waiting() > 0 {
            let terrain = &self.world.terrain;
            self.renderer.tree_lod.pump_unstamps(3.0, &|x, y, z| terrain.terrain_cell(x, y, z));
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
        let shaken = shake_camera(&self.camera, &mut self.shakes);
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
        // (`--shot`: this frame drawn again offscreen and saved, as `tp-bench gpu` saves its)
        if let Some((path, at)) = self.shot.clone() {
            if Instant::now() >= at {
                let (w, h) = (self.surface_config.width, self.surface_config.height);
                let target = tp_render::OffscreenTarget::with_format(&self.ctx.device, w, h, self.surface_config.format);
                let _ = self.renderer.render_frame(&self.ctx, &shaken, &target.view, w, h, elapsed_s);
                match target.save_png(&self.ctx, &path) {
                    Ok(()) => println!(
                        "tp-app: frame saved to {} ({} regional nodes sampled, {} requests in flight)",
                        path.display(),
                        self.renderer.objects.regional_received(),
                        self.renderer.objects.regional_busy()
                    ),
                    Err(e) => eprintln!("tp-app: the frame not saved: {e}"),
                }
                self.shot = None;
                self.done = true;
            }
        }
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        self.cpu_ms_ema = self.cpu_ms_ema * 0.9 + cpu_ms * 0.1;

        let toast_str = self
            .toast
            .as_ref()
            .and_then(|(m, until)| if Instant::now() < *until { Some(m.as_str()) } else { None });
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut actions = ui::UiActions::default();
        let mut springs = ui::SpringPanel { rate: self.spring_rate, count: self.world.user_springs().len(), speed: self.water_speed };
        let full_output = self.egui_ctx.run_ui(raw_input, |ctx| {
            actions = ui::draw_overlay(
                ctx,
                self.show_overlay,
                &self.ctx.caps,
                &self.last_stats,
                &self.world.stats,
                &mut self.sim_running,
                &mut self.time_scale,
                &mut self.active_tool,
                self.current_weather,
                self.fps_ema,
                self.cpu_ms_ema,
                &self.camera,
                self.fly.speed_mps,
                &self.current_scene,
                &self.available_scenes,
                &mut self.renderer.options,
                toast_str,
                &mut springs,
            );
            if self.active_tool == SandboxTool::Slice {
                ui::draw_slice_line(ctx, f64::from(self.slice_turn) * std::f64::consts::FRAC_PI_4);
            }
        });
        self.spring_rate = springs.rate;
        if springs.speed != self.water_speed {
            self.water_speed = springs.speed;
            self.world.start_water_thread(self.water_speed);
        }
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        let clipped = self
            .egui_ctx
            .tessellate(full_output.shapes, self.window.scale_factor() as f32);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: self.window.scale_factor() as f32,
        };

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tp-egui"),
            });
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.ctx.device, &self.ctx.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(
            &self.ctx.device,
            &self.ctx.queue,
            &mut enc,
            &clipped,
            &screen_desc,
        );
        {
            let mut rpass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tp-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut rpass, &clipped, &screen_desc);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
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
        if let Some(preset) = actions.weather_preset {
            self.current_weather = preset;
            // (`weather/v1`, as the oracle's panel: the preset's fields over 4 s, the events before forgotten)
            match self.world.apply_command(Command::Weather(preset.command())) {
                CommandOutcome::Refused(msg) => self.set_toast(msg),
                _ => self.set_toast(format!("Weather: {}", preset.name())),
            }
        }
    }
}

struct AppRunner {
    cfg: CliConfig,
    state: Option<ActiveApp>,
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
            Ok(app) => self.state = Some(app),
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
        let resp = app.egui_state.on_window_event(&app.window, &event);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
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
                    } else if pressed && code == KeyCode::F5 {
                        let id = app.current_scene.clone();
                        app.switch_scene(&id);
                    } else if pressed && code == KeyCode::KeyR && !resp.consumed {
                        app.camera = app.default_camera;
                    } else if pressed && code == KeyCode::KeyT && !resp.consumed && app.active_tool == SandboxTool::Slice {
                        app.slice_turn = (app.slice_turn + 1) % 4;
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
                            KeyCode::Digit1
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
                            _ => 8,
                        };
                        app.active_tool = SandboxTool::ALL[idx];
                        app.set_toast(format!("Tool: {}", app.active_tool.label()));
                    } else if pressed && code == KeyCode::Escape {
                        event_loop.exit();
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

/// Hand the world's water to the renderer: the sea's map (`first`, a scene loaded), then the water and lava tiles
/// changed since the last call (`first`: all of them; else at most 384 a layer, the rest at the next frame).
/// `app.ts:shakeOffset`: each shake a few tenths of a second (450 ms), fading as the square of its age, the eye moved along three
/// sines and turned (`SHAKE_TURN` 0.35 rad a metre: a translation alone barely shows at 10 m).
fn shake_camera(camera: &Camera, shakes: &mut Vec<(Instant, f64)>) -> Camera {
    let mut c = camera.clone();
    if shakes.is_empty() {
        return c;
    }
    let now = Instant::now();
    shakes.retain(|(t, _)| now.duration_since(*t).as_secs_f64() < 0.45);
    let mut out = [0.0f64; 5];
    for (k, &(t, amp)) in shakes.iter().enumerate() {
        let s = now.duration_since(t).as_secs_f64();
        let a = amp * (1.0 - s / 0.45).powi(2);
        // (the oracle's phases from its start in ms: here from its rank)
        let t0 = k as f64 * 997.0;
        out[0] += a * (s * 61.0 + t0).sin();
        out[1] += a * (s * 47.0 + t0 * 1.3).sin();
        out[2] += a * (s * 53.0 + t0 * 0.7).sin();
        out[3] += a * 0.35 * (s * 43.0 + t0 * 0.4).sin();
        out[4] += a * 0.35 * (s * 57.0 + t0 * 0.9).sin();
    }
    c.eye = [c.eye[0] + out[0], c.eye[1] + out[1], c.eye[2] + out[2]];
    c.yaw += out[3];
    c.pitch += out[4];
    c
}

/// The drops of a world, white as the oracle's (its `snow` entry).
fn splashes_of(world: &VoxelWorld) -> Splashes {
    Splashes::new(world.palette.material_index("snow").unwrap_or(0))
}

fn sync_water(
    ctx: &GpuContext,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
    splashes: &mut Splashes,
    camera: &Camera,
    aspect: f64,
    first: bool,
) {
    // (the authority's weather events, when they changed: the same sky, rain and bolts as the world's)
    renderer.sync_weather(&world.scene_weather);
    let mut falls = Vec::new();
    // (the burning bricks, state; the dust and steam raised since the last frame, events aged from their step)
    let (dust, steam) = world.take_effects();
    let now = world.time_s;
    let fx = &mut renderer.effects.state;
    for (e, t) in dust {
        fx.dust([e.position.x, e.position.y, e.position.z], e.radius, e.opacity, e.color, t, now);
    }
    for (p, t) in steam {
        fx.steam([p.x, p.y, p.z], t);
    }
    fx.fires = world.fire_records();
    if first {
        let map = world.water.sea_map.as_ref().map(|m| SeaMapData {
            level: m.level,
            x0: m.x0,
            z0: m.z0,
            cell: m.cell,
            nx: m.nx as u32,
            nz: m.nz as u32,
            mask: &m.mask,
            shore: &m.shore,
        });
        renderer.water.set_sea(&ctx.device, &ctx.queue, map);
        let far = world.water.sea_far.as_ref().map(|m| ([m.x0, m.z0, m.cell], m.nx as u32, &m.mask[..]));
        renderer.water.set_far_sea(&ctx.device, &ctx.queue, far);
        let rivers = world.standing_rivers().map_or_else(Vec::new, |r| r.segments());
        renderer.water.set_rivers(&ctx.device, &ctx.queue, &rivers);
    }
    // (the lakes as basins and the caves' water: before the tiles, whose corners read their levels)
    let basins = world.take_basin_draws(first);
    if !basins.is_empty() {
        let draws: Vec<tp_render::basins::BasinDraw> = basins
            .into_iter()
            .map(|b| tp_render::basins::BasinDraw {
                id: b.id,
                level: b.level,
                hollow: b.hollow,
                tiles: b.tiles.into_iter().map(|t| tp_render::basins::BasinDrawTile { key: t.key, mask: t.mask, ground: t.ground, roof: t.roof }).collect(),
            })
            .collect();
        let o = world.water.origin;
        renderer.water.basins.apply(&draws, world.water.config.cell, [o.x, o.y, o.z]);
    }
    for lava in [false, true] {
        loop {
            let tiles = world.take_water_draws(lava, if first { 4096 } else { 384 });
            if tiles.is_empty() {
                break;
            }
            if !lava {
                let o = world.water.origin;
                let surfaces: Vec<tp_render::basins::WaterTileSurface> = tiles
                    .iter()
                    .filter_map(|(k, _)| {
                        let t = world.water.tiles.get(k)?;
                        let mut g = Box::new([0.0f32; 256]);
                        let mut d = Box::new([0.0f32; 256]);
                        for i in 0..256 {
                            g[i] = t.ground[i] as f32;
                            d[i] = t.depth[i] as f32;
                        }
                        Some(tp_render::basins::WaterTileSurface { key: *k, ground: g, depth: d, basin: Box::new(t.basin) })
                    })
                    .collect();
                renderer.water.basins.apply_tiles(&surfaces, world.water.config.cell, [o.x, o.y, o.z], world.water.sea_level_cells);
            }
            renderer.water.upload_tiles(&ctx.device, &ctx.queue, lava, &tiles);
            if !first {
                break;
            }
        }
    }
    let eye = camera.eye;
    renderer.water.set_eye_surface(
        tp_world::water_world::surface_at(&world.terrain, eye[0], eye[2]),
        world.sea_wave_at(eye[0], eye[2], world.time_s),
    );
    // (the rigid bodies in the solver for the wakes and the hulls cut out of the water: `renderer.ts:wakes`)
    if renderer.water.active() {
        let bodies: Vec<tp_render::water::WakeBody<'_>> = world
            .objects
            .iter()
            .filter(|(_, o)| o.mode == tp_world::Mode::Rigid && o.body.is_some() && o.volume.solid_count > 0)
            .map(|(_, o)| {
                let (lo, hi) = o.world_aabb();
                tp_render::water::WakeBody {
                    key: o.key(),
                    lo: lo.to_array(),
                    hi: hi.to_array(),
                    position: o.position.to_array(),
                    rotation: o.rotation.to_array(),
                    volume: &o.volume,
                    revision: o.revision,
                }
            })
            .collect();
        let water = &world.water;
        let level_at = |x: f64, z: f64| match &water.sea_map {
            Some(m) if water.sea_near(x, z) => Some(m.level),
            _ => water.surface_m_at(x, z),
        };
        falls = renderer.water.set_wakes(&ctx.queue, &bodies, &level_at, now);
    }
    // (the page's drops, `renderer.ts:flushParticles`: falling in, the rain landing, the waterfalls' feet, the jets; in the shown
    // time's ticks, as the particles)
    let ticks = world.time_s * 60.0;
    for f in falls {
        splashes.splash([f[0], f[1], f[2]], f[1], f[3] as usize, f[4], f[5], ticks, 2.0);
    }
    {
        let terrain = &world.terrain;
        let water = &world.water;
        let basins_ref = &renderer.water.basins;
        let ground = |x: f64, z: f64| tp_world::water_world::surface_at(terrain, x, z);
        let level = |x: f64, z: f64, y: f64| {
            let mut l: Option<f64> = None;
            if let Some(m) = &water.sea_map {
                if water.sea_near(x, z) {
                    let s = m.level + world.sea_wave_at(x, z, world.time_s);
                    if s > y {
                        l = Some(s);
                    }
                }
            }
            if let Some(s) = basins_ref.level_over_world(x, y, z) {
                if s > l.unwrap_or(y) {
                    l = Some(s);
                }
            }
            l
        };
        let rain = world.scene_weather.state_at(eye[0], eye[2], world.time_s).rain;
        let sky = SplashWorld { ground: &ground, water: &level, rain };
        let (sy, cy) = camera.yaw.sin_cos();
        let cp = camera.pitch.cos();
        let forward = [sy * cp, camera.pitch.sin(), -cy * cp];
        let fov = (camera.fov_deg as f64 * std::f64::consts::PI / 360.0).tan();
        let feet: Vec<f32> = world.water_feet.values().flatten().copied().collect();
        let jets: Vec<Jet> = world
            .jets()
            .into_iter()
            .map(|j| Jet { point: [j.point[0], j.point[1], j.point[2]], rate: j.rate, direction: j.direction, speed: j.speed, spread: j.spread })
            .collect();
        splashes.flush(&sky, eye, forward, fov, aspect, &feet, water.config.cell, &jets, ticks);
    }
    // (the debris and grains in flight, state: the renderer draws them at the shown time until the next upload; the drops after them)
    let mut particles = world.particle_segments();
    particles.extend_from_slice(&splashes.list);
    renderer.set_particles(ctx, &particles);
    let rev = world.particle_water.revision;
    if !world.particle_water.particles.is_empty() || rev != 0 || first {
        let clusters = world.particle_water_volumes();
        renderer.sync_fluid_clusters(rev, clusters);
    }
}
