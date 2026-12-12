//! The game host ([`run`]): a window, the GPU and the renderer; a scene loaded into a world; the world stepped at a fixed 60 Hz, the
//! game's hooks called around each step ([`Game`]), the world drawn as it is ([`crate::WorldSync`]), its events handed to the game, the
//! camera where the game puts it, the game's interface drawn over the image.
//!
//! Multiplayer ([`NetMode`], `tp-net`): `Host` serves the world the host plays to clients (QUIC, Steam's P2P), its frames taken before
//! the steps and its states published after them; `Join` plays a server's world: the scene the server names, made a mirror of it, the
//! game's commands sent there. The game's code is the same either way.
//!
//! Input: the motion keys (WASD or the arrows), Space, Shift, Ctrl and C are held as the game SDK's [`Controls`]; the mouse looks around
//! while the cursor is captured (a click in the image captures it, Escape lets it go) or while the right button is held. Every other key
//! and the buttons go to the game.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use glam::DVec3;
use tp_render::{Camera, GpuContext, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::events::{EventPump, GameEvent};
use tp_sdk::game::input::{Controls, View};
use tp_world::{FIXED_DT, VoxelWorld};
use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::WorldSync;

/// How a game is started: its scene and where scenes and shaders are read, its window.
#[derive(Debug, Clone)]
pub struct HostOptions {
    pub title: String,
    pub scene: String,
    pub scenes_dir: PathBuf,
    pub shaders_dir: PathBuf,
    pub size: (u32, u32),
    /// `--shot`: the image saved there after so many seconds, then the game closes (a test's, a bench's).
    pub shot: Option<(PathBuf, f64)>,
    /// Alone, hosting the world for others, or joining another's.
    pub net: NetMode,
    /// With others: the id the game gives its player's character (`player`), the others' then `player__<their number>`: their
    /// nicknames drawn over their heads.
    pub name_tags: Option<String>,
    /// Folders a joining client reads the server's characters' models from besides `scenes_dir` (the engine's scenes); the vehicles
    /// added while the world runs are read there too.
    pub asset_dirs: Vec<PathBuf>,
    /// The file this world is kept in (alone or hosting): loaded when it is there, written every `autosave_s` and when the game closes.
    pub save: Option<PathBuf>,
    pub autosave_s: f64,
}

/// How a game plays with others.
#[derive(Debug, Clone, Default)]
pub enum NetMode {
    /// Alone.
    #[default]
    Solo,
    /// The world played here served to clients: on QUIC at `bind` (`0.0.0.0:7777`), and on Steam's P2P with `steam`.
    Host { bind: Option<String>, steam: bool, nickname: String },
    /// A server's world played here: `address` its QUIC address (`host:7777`) or `steam:<steam id>`.
    Join { address: String, nickname: String },
}

/// The game's link to others, as the host keeps it.
enum Net {
    Solo,
    Host(Box<tp_net::NetServer>),
    Join(Box<tp_net::NetClient>),
}

impl HostOptions {
    /// Scene `scene` read from `scenes_dir`, the shaders from where `tp-render` finds them.
    pub fn new(title: impl Into<String>, scene: impl Into<String>, scenes_dir: impl Into<PathBuf>) -> Self {
        Self {
            title: title.into(),
            scene: scene.into(),
            scenes_dir: scenes_dir.into(),
            shaders_dir: ShaderLibrary::default_dir(),
            size: (1280, 720),
            shot: None,
            net: NetMode::Solo,
            name_tags: None,
            asset_dirs: Vec::new(),
            save: None,
            autosave_s: 30.0,
        }
    }
}

/// A game, as the host calls it.
pub trait Game: 'static {
    /// Once, the world loaded and its first image warmed up: the player made, the rules set.
    fn init(&mut self, cx: &mut GameContext);
    /// Before each step of the world (60 a second): the player's controls given to it (the SDK's controllers).
    fn fixed_update(&mut self, cx: &mut GameContext);
    /// After each step.
    fn after_step(&mut self, _cx: &mut GameContext) {}
    /// Each frame, after the steps and the events: where the camera is now (`None`: where it was), `dt` s after the last frame.
    fn frame_update(&mut self, cx: &mut GameContext, dt: f64) -> Option<View>;
    /// What happened in the world since the last frame.
    fn on_event(&mut self, _cx: &mut GameContext, _event: &GameEvent) {}
    /// A key pressed or let go (the motion keys too, after the host took them as controls).
    fn on_key(&mut self, _cx: &mut GameContext, _key: KeyCode, _pressed: bool) {}
    /// A mouse button pressed or let go in the image (not on the interface; the capturing click not given).
    fn on_button(&mut self, _cx: &mut GameContext, _button: MouseButton, _pressed: bool) {}
    /// Mouse wheel scrolled (`delta_y > 0`: scroll up / previous slot, `< 0`: scroll down / next slot).
    fn on_scroll(&mut self, _cx: &mut GameContext, _delta_y: f64) {}
    /// The game's interface over the image.
    fn ui(&mut self, _ctx: &egui::Context, _cx: &mut GameContext) {}
}

/// What a game's hooks reach: the world, the player's controls and view, the scenes' folder; and what they may ask of the host.
pub struct GameContext<'a> {
    pub world: &'a mut VoxelWorld,
    /// The player's held controls, the view's heading and pitch.
    pub controls: Controls,
    /// The camera as last drawn.
    pub view: View,
    /// How far between the last two steps the image is drawn (0 to 1): what a camera following a body reads.
    pub alpha: f64,
    pub scenes_dir: &'a std::path::Path,
    /// Whether the mouse cursor is currently captured for mouselook.
    pub cursor_captured: bool,
    asks: &'a mut Asks,
    players: &'a [(u32, String)],
    me: u32,
    publics: &'a HashMap<u32, serde_json::Value>,
    start: &'a Start,
}

/// Where this player starts and what its game had kept with it.
#[derive(Debug, Clone, Default)]
pub struct Start {
    /// Its feet and its heading (degrees): its server's choice, its save's place (`None`: the game's own choice).
    pub at: Option<(DVec3, f64)>,
    /// Whether it comes back, and what its game kept ([`GameContext::keep`]; null: nothing).
    pub returning: bool,
    pub kept: serde_json::Value,
}

/// What the hooks asked of the host this frame.
#[derive(Default)]
struct Asks {
    toast: Option<(String, Instant)>,
    palette_grew: bool,
    shakes: Vec<(Instant, f64)>,
    quit: bool,
    events: Vec<GameEvent>,
    capture: Option<bool>,
    sun_hour: Option<Option<f32>>,
    public: Option<serde_json::Value>,
    kept: Option<serde_json::Value>,
}

impl GameContext<'_> {
    /// Where this player starts, and what its game had kept with it (a server's player, a saved world's).
    pub fn start(&self) -> &Start {
        self.start
    }
    /// What the game keeps with this player (its inventory…; 64 KB at most): given back in [`Self::start`] when it comes back.
    pub fn keep(&mut self, v: serde_json::Value) {
        self.asks.kept = Some(v);
    }
    /// A line shown at the top of the image for a few seconds.
    pub fn toast(&mut self, message: impl Into<String>) {
        self.asks.toast = Some((message.into(), Instant::now() + std::time::Duration::from_secs(4)));
    }
    /// The world's palette grew (a model or a vehicle added): the renderer takes it again.
    pub fn palette_grew(&mut self) {
        self.asks.palette_grew = true;
    }
    /// The camera shaken (`amplitude` m: a blast near it).
    pub fn shake(&mut self, amplitude: f64) {
        self.asks.shakes.push((Instant::now(), amplitude));
    }
    /// An event of the game's own (a tool's blast), handed back with the world's at the next frame.
    pub fn event(&mut self, e: GameEvent) {
        self.asks.events.push(e);
    }
    /// Request capturing (`true`) or releasing (`false`) the mouse cursor (e.g. when opening/closing UI menus).
    pub fn set_cursor_captured(&mut self, captured: bool) {
        self.asks.capture = Some(captured);
    }
    /// Override time of day (`Some(0.0..=24.0)`) or restore scene default (`None`).
    pub fn set_sun_hour(&mut self, hour: Option<f32>) {
        self.asks.sun_hour = Some(hour);
    }
    /// The game closes.
    pub fn quit(&mut self) {
        self.asks.quit = true;
    }
    /// The players of the game (their number and nickname: the host's 0), when it is played with others.
    pub fn players(&self) -> &[(u32, String)] {
        self.players
    }
    /// This player's number in the game (0: alone, or the host; a client's from 1).
    pub fn me(&self) -> u32 {
        self.me
    }
    /// This player's public state (the game's own: its tool in hand, a gesture…), shown to the others ([`Self::public_of`]).
    pub fn set_public(&mut self, v: serde_json::Value) {
        self.asks.public = Some(v);
    }
    /// Player `handle`'s public state, as it last set it (`None` for this player's own, or none set).
    pub fn public_of(&self, handle: u32) -> Option<&serde_json::Value> {
        self.publics.get(&handle)
    }
    /// The id of player `handle`'s actor in this world, the game naming its own `base` (`player`): its own `base`, another's
    /// `base__<handle>` (the host's `base__0`).
    pub fn actor_of(&self, handle: u32, base: &str) -> String {
        if handle == self.me { base.to_string() } else { format!("{base}__{handle}") }
    }
}

/// The game run in a window until it is closed (or quits). Errors: the window, the GPU or the scene.
pub fn run(options: HostOptions, game: impl Game) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut host = Host { options, game: Some(Box::new(game)), running: None, failed: None };
    event_loop.run_app(&mut host).map_err(|e| format!("event loop: {e}"))?;
    host.failed.map_or(Ok(()), Err)
}

struct Host {
    options: HostOptions,
    game: Option<Box<dyn Game>>,
    running: Option<Box<Running>>,
    failed: Option<String>,
}

/// A game running: its window, GPU, renderer, world and what the host keeps between frames.
struct Running {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    ctx: GpuContext,
    renderer: Box<VoxelRenderer>,
    world: Box<VoxelWorld>,
    sync: WorldSync,
    camera: Camera,
    scenes_dir: PathBuf,
    game: Box<dyn Game>,
    pump: EventPump,
    asks: Asks,
    net: Net,
    players: Vec<(u32, String)>,
    me: u32,
    publics: HashMap<u32, serde_json::Value>,
    start: Start,
    /// The world's save, how often it is written, what this player's game keeps (alone: kept here).
    saver: Option<tp_net::WorldSaver>,
    autosave_s: f64,
    kept: serde_json::Value,
    /// The world's palette the renderer has (its version).
    palette_version: u64,
    name_tags: Option<String>,
    held: Held,
    captured: bool,
    looking: bool,
    /// A hook ran outside the steps (a key, a button): what it changed is drawn at the next frame.
    touched: bool,
    last: Instant,
    shot: Option<(PathBuf, Instant)>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

/// The held keys the host turns into controls.
#[derive(Default)]
struct Held {
    forward: bool,
    back: bool,
    left: bool,
    right: bool,
    jump: bool,
    sprint: bool,
    slow: bool,
    crouch: bool,
}

impl Held {
    fn key(&mut self, code: KeyCode, pressed: bool) {
        match code {
            KeyCode::KeyW | KeyCode::ArrowUp => self.forward = pressed,
            KeyCode::KeyS | KeyCode::ArrowDown => self.back = pressed,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.left = pressed,
            KeyCode::KeyD | KeyCode::ArrowRight => self.right = pressed,
            KeyCode::Space => self.jump = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.sprint = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => self.slow = pressed,
            KeyCode::KeyC => self.crouch = pressed,
            _ => {}
        }
    }
    fn controls(&self, camera: &Camera) -> Controls {
        let axis = |a: bool, b: bool| f64::from(u8::from(a)) - f64::from(u8::from(b));
        Controls {
            forward: axis(self.forward, self.back),
            right: axis(self.right, self.left),
            jump: self.jump,
            sprint: self.sprint,
            slow: self.slow,
            crouch: self.crouch,
            yaw: camera.yaw,
            pitch: camera.pitch,
        }
    }
}

fn view_of(c: &Camera) -> View {
    View { eye: DVec3::from_array(c.eye), yaw: c.yaw, pitch: c.pitch }
}

impl Running {
    fn new(window: Arc<Window>, options: &HostOptions, mut game: Box<dyn Game>) -> Result<Box<Self>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(Arc::clone(&window)).map_err(|e| format!("surface: {e}"))?;
        let ctx = GpuContext::new_with_surface(instance, &surface).map_err(|e| format!("GPU: {e}"))?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&ctx.adapter);
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let present_mode =
            if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::AutoVsync };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &config);
        let mut renderer = Box::new(VoxelRenderer::new(&ctx, options.shaders_dir.clone(), format).map_err(|e| format!("renderer: {e}"))?);
        // (the quality `tp-app` plays at: the frame budget on, fine crowns to 50 m, 14 km view with 10–14 km fog)
        renderer.options.budget = tp_render::FrameBudget::app();
        renderer.options.post.reconstruct_scale = 1.0;
        renderer.options.detail_scale = 0.5;
        renderer.options.detail_reach_m = 3.0;
        renderer.options.warm_ms = 4000.0;
        renderer.options.near_crowns = true;
        renderer.options.far_canopy = true;
        renderer.options.default_fronds = true;
        renderer.options.frond_range = Some([50.0, 0.94]);
        renderer.options.frond_thin = Some([25.0, 48.0]);
        renderer.options.frond_fill = Some([2.0, 1.67]);
        renderer.options.crown_air = Some([48.0, 50.0]);
        renderer.options.fine_crown_distance_m = Some(50.0);
        renderer.options.outdoor_view_m = Some(14_000.0);
        renderer.options.outdoor_fog_start_frac = Some(10.0 / 14.0);
        renderer.options.default_sun_world = true;
        renderer.options.max_gen_nodes_per_frame = 768;
        renderer.tree_lod.coarse_ahead = 4.0;
        renderer.tree_lod.follow_asks = true;
        renderer.tree_lod.prefetch_regions = true;
        // (joining: the server's welcome first, its scene the one played)
        let mut net = Net::Solo;
        let mut scene = options.scene.clone();
        if let NetMode::Join { address, nickname } = &options.net {
            let client = join(address, nickname)?;
            scene = client.welcome.as_ref().map(|w| w.scene.clone()).unwrap_or(scene);
            net = Net::Join(Box::new(client));
        }
        let source = FsAssetSource::new(&options.scenes_dir);
        let loaded = load_scene(&scene, &source).map_err(|e| format!("scene '{scene}': {e}"))?;
        let camera = renderer.load_scene(&ctx, &loaded).map_err(|e| format!("renderer: {e}"))?;
        let _ = renderer.warm_up(&ctx, &camera, config.width, config.height, 32);
        // (the world as a server and its clients make theirs: `tp_net::game_world`)
        let mut world = Box::new(tp_net::game_world(&loaded, 0));
        if !world.particle_water.particles.is_empty() {
            if let Some(gpu) = tp_render::WaterPbfGpu::new(&ctx) {
                world.set_water_gpu(Some(Box::new(gpu)));
            }
        }
        world.focus = DVec3::from_array(camera.eye);
        let dirs: Vec<PathBuf> = std::iter::once(&options.scenes_dir).chain(&options.asset_dirs).cloned().collect();
        let sources: Vec<Arc<dyn tp_scene::AssetSource>> = dirs.iter().map(|d| Arc::new(FsAssetSource::new(d)) as Arc<dyn tp_scene::AssetSource>).collect();
        world.vehicle_kits = Some(tp_net::vehicle_kits(sources));
        // (the world as its scene drew it: what a save or a server changes of it drawn as any change)
        let aspect = config.width as f64 / config.height.max(1) as f64;
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &camera, aspect);
        let base = tp_world::saved::Baseline::of(&world);
        let mut start = Start::default();
        let mut saver = None;
        match (&mut net, &options.net) {
            (Net::Join(client), _) => {
                client.attach(&mut world);
                // (the characters' models the server's game added, added here first in its order: the palettes grow alike)
                let models = client.welcome.as_ref().map(|w| w.models.clone()).unwrap_or_default();
                add_models(&mut world, &models, &dirs);
                if let Some(w) = &client.welcome {
                    start = Start { at: w.spawn.map(|(p, yaw)| (DVec3::from_array(p), yaw)), returning: w.returning, kept: w.kept.clone() };
                }
                if let Some((p, _)) = start.at {
                    world.focus = p + DVec3::Y * 1.6;
                    world.terrain.preload_around(p, 0, 64);
                }
                // (the world as it is there first: the models this computer lacks, what was changed; 20 s at most)
                let t = Instant::now();
                while t.elapsed().as_secs_f64() < 20.0 && client.is_open() && !(client.models_ready(&world) && client.caught_up) {
                    client.pump(&mut world);
                    std::thread::sleep(std::time::Duration::from_millis(4));
                }
                println!("the server's world here in {:.1} s ({} KB)", t.elapsed().as_secs_f64(), client.stats.bytes_in / 1024);
            }
            (_, NetMode::Host { bind, steam, nickname }) => {
                let mut server = host(&scene, bind.as_deref(), *steam, nickname, tp_net::scene_start(&loaded))?;
                // (the world as the scene made it, before the game adds its own: what every client makes itself)
                server.start(&mut world);
                net = Net::Host(Box::new(server));
            }
            _ => {}
        }
        if let (Some(path), false) = (&options.save, matches!(net, Net::Join(_))) {
            let mut s = tp_net::WorldSaver::new(tp_net::open_world(path)?, scene.clone(), base);
            let t = Instant::now();
            match s.load(&mut world, &mut |w, ids| add_models(w, ids, &dirs)).map_err(|e| format!("{}: {e}", path.display()))? {
                Some(l) => {
                    println!("world loaded from {} in {:.2} s ({} records)", path.display(), t.elapsed().as_secs_f64(), l.records);
                    l.problems.iter().for_each(|p| eprintln!("not put back: {p}"));
                    let mine = l.players["profiles"][tp_net::server::HOST_PROFILE].clone();
                    let p: tp_net::server::Profile = serde_json::from_value(mine).unwrap_or_default();
                    start = Start { at: p.at.map(|(p, yaw)| (DVec3::from_array(p), yaw)), returning: p.at.is_some(), kept: p.kept };
                    if let Net::Host(server) = &mut net {
                        server.load_players(&l.players);
                    }
                }
                None => println!("a new world, kept in {}", path.display()),
            }
            saver = Some(s);
            if let Some((p, _)) = start.at {
                world.focus = p + DVec3::Y * 1.6;
                start.at = world.spawn_place(p, 0.5, 6.0).map(|q| (q, start.at.unwrap().1));
            }
        }
        renderer.extend_palette(&ctx, &world.palette);
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(ctx.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&ctx.device, format, egui_wgpu::RendererOptions::default());
        let mut asks = Asks::default();
        {
            let mut cx = GameContext {
                world: &mut world,
                controls: Controls { yaw: camera.yaw, pitch: camera.pitch, ..Default::default() },
                view: view_of(&camera),
                alpha: 0.0,
                scenes_dir: &options.scenes_dir,
                cursor_captured: false,
                asks: &mut asks,
                players: &[],
                publics: &HashMap::new(),
                start: &start,
                me: match &net {
                    Net::Join(c) => c.welcome.as_ref().map_or(0, |w| w.handle),
                    _ => 0,
                },
            };
            game.init(&mut cx);
        }
        if std::mem::take(&mut asks.palette_grew) {
            renderer.extend_palette(&ctx, &world.palette);
        }
        let palette_version = world.palette.version();
        sync.objects(&mut world, &mut renderer);
        let shot = options.shot.as_ref().map(|(p, s)| (p.clone(), Instant::now() + std::time::Duration::from_secs_f64(*s)));
        Ok(Box::new(Self {
            window,
            surface,
            config,
            ctx,
            renderer,
            world,
            sync,
            camera,
            scenes_dir: options.scenes_dir.clone(),
            game,
            pump: EventPump::new(),
            asks,
            me: match &net {
                Net::Join(c) => c.welcome.as_ref().map_or(0, |w| w.handle),
                _ => 0,
            },
            net,
            players: Vec::new(),
            publics: HashMap::new(),
            kept: start.kept.clone(),
            start,
            saver,
            autosave_s: options.autosave_s.max(1.0),
            palette_version,
            name_tags: options.name_tags.clone(),
            held: Held::default(),
            captured: false,
            looking: false,
            touched: false,
            last: Instant::now(),
            shot,
            egui_ctx,
            egui_state,
            egui_renderer,
        }))
    }

    /// The game's hook `f` called with a context of this frame.
    fn call<R>(&mut self, alpha: f64, f: impl FnOnce(&mut dyn Game, &mut GameContext) -> R) -> R {
        let mut cx = GameContext {
            world: &mut self.world,
            controls: self.held.controls(&self.camera),
            view: view_of(&self.camera),
            alpha,
            scenes_dir: &self.scenes_dir,
            cursor_captured: self.captured,
            asks: &mut self.asks,
            players: &self.players,
            me: self.me,
            publics: &self.publics,
            start: &self.start,
        };
        let out = f(self.game.as_mut(), &mut cx);
        if let Some(cap) = self.asks.capture.take() {
            self.capture(cap);
        }
        if let Some(hour) = self.asks.sun_hour.take() {
            // (the world's hour, the same for every player: sent to the server by a client)
            self.world.apply_command(tp_world::Command::SunHour { hour });
        }
        out
    }

    fn capture(&mut self, on: bool) {
        let grab = if on { CursorGrabMode::Locked } else { CursorGrabMode::None };
        let ok = self.window.set_cursor_grab(grab).or_else(|_| self.window.set_cursor_grab(if on { CursorGrabMode::Confined } else { grab }));
        self.captured = on && ok.is_ok();
        self.window.set_cursor_visible(!self.captured);
    }

    /// A frame: the steps due, the world drawn as it is, the events, the camera, the image and the interface. `true`: the game closes.
    fn frame(&mut self) -> bool {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f64().clamp(1e-4, 0.1);
        self.last = now;
        self.world.focus = DVec3::from_array(self.camera.eye);
        // (the others: their frames before the steps, a state of the world after them)
        match &mut self.net {
            Net::Host(server) => {
                server.receive(&mut self.world);
                self.players = server.players();
                self.publics = self.players.iter().filter_map(|(h, _)| server.public_of(*h).map(|v| (*h, v.clone()))).collect();
                self.publics.remove(&0);
            }
            Net::Join(client) => {
                client.pump(&mut self.world);
                // (what the server refused, and what is wrong with this world, shown)
                if let Some((_, why)) = client.replies.drain(..).last() {
                    self.asks.toast = Some((format!("The server: {why}"), Instant::now() + std::time::Duration::from_secs(4)));
                }
                if let Some(p) = &client.problem {
                    self.asks.toast = Some((format!("Multiplayer: {p}"), Instant::now() + std::time::Duration::from_secs(2)));
                }
                self.players.clone_from(&client.players);
                self.publics = client.publics.iter().map(|(k, v)| (*k, v.clone())).collect();
                if !client.is_open() && !self.asks.quit {
                    self.asks.toast = Some(("The server closed the connection".into(), Instant::now() + std::time::Duration::from_secs(30)));
                }
            }
            Net::Solo => {}
        }
        let steps = self.world.pace.advance(dt);
        for i in 0..steps {
            if i + 1 == steps {
                self.sync.before_step(&self.world);
            }
            self.call(0.0, |g, cx| g.fixed_update(cx));
            if let Net::Host(server) = &mut self.net {
                server.before_step(&mut self.world);
            }
            let _ = self.world.step(FIXED_DT);
            if let Net::Host(server) = &mut self.net {
                server.publish(&mut self.world);
            }
            self.call(1.0, |g, cx| g.after_step(cx));
        }
        // (this player's public state, then a client's commands of this frame sent at once)
        if let Some(v) = self.asks.public.take() {
            match &mut self.net {
                Net::Host(server) => server.set_host_public(v),
                Net::Join(client) => client.set_public(v),
                Net::Solo => {}
            }
        }
        if let Some(v) = self.asks.kept.take() {
            match &mut self.net {
                Net::Host(server) => server.keep_host(v),
                Net::Join(client) => client.keep(v),
                Net::Solo => self.kept = v,
            }
        }
        if let Net::Join(client) = &mut self.net {
            client.flush(&mut self.world);
        }
        if self.saver.as_mut().is_some_and(|s| s.due(self.autosave_s)) {
            self.save();
        }
        let aspect = self.config.width as f64 / self.config.height.max(1) as f64;
        self.sync.water(&self.ctx, &mut self.renderer, &mut self.world, &self.camera, aspect);
        // (the world's events and the game's own, then the camera where the game puts it)
        let mut events = std::mem::take(&mut self.asks.events);
        events.extend(self.pump.take(&mut self.world, DVec3::from_array(self.camera.eye)));
        let alpha = (self.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
        for e in &events {
            if let GameEvent::Blast { point, radius, .. } = e {
                self.renderer.shockwave(point.to_array(), 3.0 + radius * 4.0, 0.045, self.world.time_s);
            }
            self.call(alpha, |g, cx| g.on_event(cx, e));
        }
        if let Some(v) = self.call(alpha, |g, cx| g.frame_update(cx, dt)) {
            (self.camera.eye, self.camera.yaw, self.camera.pitch) = (v.eye.to_array(), v.yaw, v.pitch);
        }
        // (the palette grown: by the game's models, by a vehicle another player added, by its server's)
        let version = self.world.palette.version();
        if std::mem::take(&mut self.asks.palette_grew) || version != self.palette_version {
            self.palette_version = version;
            self.renderer.extend_palette(&self.ctx, &self.world.palette);
        }
        // Always sync moving poses at sub-step `alpha` so animated characters, held tools, and
        // vehicles glide smoothly in lockstep with `CameraRig` at high refresh rates.
        let _ = std::mem::take(&mut self.touched);
        self.sync.objects_at(&mut self.world, &mut self.renderer, alpha);
        self.sync.terrain(&mut self.world, &mut self.renderer);
        self.renderer.options.time_of_day = self.world.sun_hour;
        let mut shakes = std::mem::take(&mut self.asks.shakes);
        let shaken = crate::shake_camera(&self.camera, &mut shakes);
        self.asks.shakes = shakes;

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.ctx.device, &self.config);
                return false;
            }
            _ => return false,
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (w, h) = (self.config.width, self.config.height);
        let time = self.world.time_s as f32;
        let _ = self.renderer.render_frame(&self.ctx, &shaken, &view, w, h, time);
        let mut done = false;
        if let Some((path, at)) = self.shot.clone() {
            if Instant::now() >= at {
                let target = tp_render::OffscreenTarget::with_format(&self.ctx.device, w, h, self.config.format);
                let _ = self.renderer.render_frame(&self.ctx, &shaken, &target.view, w, h, time);
                match target.save_png(&self.ctx, &path) {
                    Ok(()) => println!("frame saved to {}", path.display()),
                    Err(e) => eprintln!("frame not saved: {e}"),
                }
                done = true;
            }
        }

        // (the game's interface, the toast over it)
        let raw = self.egui_state.take_egui_input(&self.window);
        let egui_ctx = self.egui_ctx.clone();
        let mut asks = std::mem::take(&mut self.asks);
        let status = self.net_status();
        let tags = self.name_tags_now(&shaken);
        let ppp = self.window.scale_factor() as f32;
        let full = {
            let mut cx = GameContext {
                world: &mut self.world,
                controls: self.held.controls(&self.camera),
                view: view_of(&self.camera),
                alpha,
                scenes_dir: &self.scenes_dir,
                cursor_captured: self.captured,
                asks: &mut asks,
                players: &self.players,
                me: self.me,
                publics: &self.publics,
                start: &self.start,
            };
            let game = self.game.as_mut();
            egui_ctx.run_ui(raw, |ctx| {
                game.ui(ctx, &mut cx);
                // (the others' nicknames over their heads)
                for (x, y, name, fade) in &tags {
                    let p = egui::pos2(*x / ppp, *y / ppp);
                    let color = egui::Color32::from_white_alpha((255.0 * fade) as u8);
                    let painter = ctx.layer_painter(egui::LayerId::background());
                    let galley = painter.layout_no_wrap(name.clone(), egui::FontId::proportional(15.0), color);
                    let at = p - egui::vec2(galley.size().x / 2.0, galley.size().y);
                    painter.rect_filled(egui::Rect::from_min_size(at, galley.size()).expand(3.0), 4.0, egui::Color32::from_black_alpha((120.0 * fade) as u8));
                    painter.galley(at, galley, color);
                }
                if let Some(line) = &status {
                    egui::Area::new(egui::Id::new("tp-game-net")).anchor(egui::Align2::RIGHT_TOP, [-10.0, 8.0]).show(ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| ui.label(egui::RichText::new(line.as_str()).small()));
                    });
                }
                if let Some((msg, until)) = cx.asks.toast.as_ref().filter(|(_, until)| Instant::now() < *until) {
                    let _ = until;
                    egui::Area::new(egui::Id::new("tp-game-toast")).anchor(egui::Align2::CENTER_TOP, [0.0, 12.0]).show(ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| ui.label(egui::RichText::new(msg.as_str()).strong()));
                    });
                }
            })
        };
        self.asks = asks;
        if let Some(cap) = self.asks.capture.take() {
            self.capture(cap);
        }
        if let Some(hour) = self.asks.sun_hour.take() {
            self.world.apply_command(tp_world::Command::SunHour { hour });
        }
        self.egui_state.handle_platform_output(&self.window, full.platform_output);
        let clipped = self.egui_ctx.tessellate(full.shapes, self.window.scale_factor() as f32);
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: self.window.scale_factor() as f32 };
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-game-egui") });
        for (id, delta) in &full.textures_delta.set {
            self.egui_renderer.update_texture(&self.ctx.device, &self.ctx.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(&self.ctx.device, &self.ctx.queue, &mut enc, &clipped, &screen);
        {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tp-game-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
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
            self.egui_renderer.render(&mut pass, &clipped, &screen);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        for id in &full.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        output.present();
        done || self.asks.quit
    }
}

impl Running {
    /// The world written in its save, with this player's place (the character `name_tags` names) and what its game keeps.
    fn save(&mut self) {
        let Some(saver) = self.saver.as_mut() else { return };
        let mine = self.name_tags.as_deref();
        let players = match &mut self.net {
            Net::Host(server) => server.players_saved(&self.world, mine),
            _ => {
                let a = mine.and_then(|id| self.world.model_actors.index_of(id)).map(|i| &self.world.model_actors.list[i]);
                let p = tp_net::server::Profile { nickname: String::new(), at: a.map(|a| (a.p, a.yaw)), kept: self.kept.clone() };
                serde_json::json!({ "next": 1, "profiles": { tp_net::server::HOST_PROFILE: p } })
            }
        };
        let net = &self.net;
        let theirs = |id: &str| match net {
            Net::Host(server) => server.is_players(id, mine),
            _ => mine == Some(id),
        };
        if let Err(e) = saver.save(&self.world, &players, &theirs) {
            self.asks.toast = Some((format!("The world was not saved: {e}"), Instant::now() + std::time::Duration::from_secs(8)));
        }
    }

    /// The game closing: its world saved once what is in the air has landed (5 s of the world at most), its link closed.
    fn close(&mut self) {
        if self.saver.is_some() {
            for _ in 0..300 {
                if self.world.is_quiet() {
                    break;
                }
                let _ = self.world.step(FIXED_DT);
            }
            self.save();
            if let Some(s) = self.saver.as_mut() {
                match s.flush() {
                    Ok(()) => println!("world saved ({} records written last)", s.stats.written),
                    Err(e) => eprintln!("the world was not saved: {e}"),
                }
            }
        }
        match &mut self.net {
            Net::Host(server) => server.stop("the host closed its game"),
            Net::Join(client) => client.close(),
            Net::Solo => {}
        }
    }

    /// The others' nicknames over their characters' heads as the camera `c` sees them (120 m at most, paler farther): their place on
    /// the image (pixels), the name, its opacity.
    fn name_tags_now(&self, c: &Camera) -> Vec<(f32, f32, String, f32)> {
        let Some(base) = &self.name_tags else { return Vec::new() };
        if matches!(self.net, Net::Solo) {
            return Vec::new();
        }
        let (w, h) = (self.config.width as f64, self.config.height as f64);
        let (sy, cy) = c.yaw.sin_cos();
        let cp = c.pitch.cos();
        let forward = DVec3::new(sy * cp, c.pitch.sin(), -cy * cp);
        let right = forward.cross(DVec3::Y).normalize_or_zero();
        let up = right.cross(forward);
        let tan = (c.fov_deg as f64 * std::f64::consts::PI / 360.0).tan();
        let eye = DVec3::from_array(c.eye);
        let mut out = Vec::new();
        for (handle, name) in &self.players {
            if *handle == self.me {
                continue;
            }
            let id = format!("{base}__{handle}");
            let Some(a) = self.world.model_actors.list.iter().find(|a| a.id == id) else { continue };
            let height = a.capsule.map_or(1.7, |k| k[0]);
            let d = DVec3::from_array(a.p) + DVec3::Y * (height + 0.35) - eye;
            let z = d.dot(forward);
            if z < 0.3 || z > 120.0 {
                continue;
            }
            let (x, y) = (d.dot(right) / (z * tan * w / h), d.dot(up) / (z * tan));
            if x.abs() > 1.1 || y.abs() > 1.1 {
                continue;
            }
            let fade = (1.0 - (z - 40.0).max(0.0) / 80.0).clamp(0.25, 1.0) as f32;
            out.push((((x + 1.0) * 0.5 * w) as f32, ((1.0 - y) * 0.5 * h) as f32, name.clone(), fade));
        }
        out
    }

    /// The line the host shows of the game's link (`None` alone): its role, its players, its ping and traffic.
    fn net_status(&self) -> Option<String> {
        let names = |p: &[(u32, String)]| p.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(", ");
        match &self.net {
            Net::Solo => None,
            Net::Host(s) => Some(format!("hosting · {} players: {} · {:.0} KB sent", self.players.len(), names(&self.players), s.stats.bytes as f64 / 1024.0)),
            Net::Join(c) => Some(format!(
                "joined · ping {:.0} ms · {} players: {} · ↓ {:.0} KB",
                c.stats.rtt_ms,
                self.players.len(),
                names(&self.players),
                c.stats.bytes_in as f64 / 1024.0
            )),
        }
    }
}

/// The characters' models named added to `world`, each read from the first of `dirs` that has it.
fn add_models(world: &mut VoxelWorld, models: &[String], dirs: &[PathBuf]) {
    let dirs: Vec<FsAssetSource> = dirs.iter().map(FsAssetSource::new).collect();
    let sources: Vec<&dyn tp_scene::AssetSource> = dirs.iter().map(|d| d as &dyn tp_scene::AssetSource).collect();
    tp_sdk::game::characters::add_models(world, models, &sources);
}

/// The secret this computer's player of that nickname is known again by on a server: random, kept in the user's own folder; made at the
/// first game (empty, a guest, where it cannot be kept).
fn player_token(nickname: &str) -> String {
    use std::hash::{BuildHasher, Hasher};
    let home = |k: &str, rest: &str| std::env::var_os(k).map(|d| PathBuf::from(d).join(rest));
    let dir = home("APPDATA", "toopetit").or_else(|| home("XDG_DATA_HOME", "toopetit")).or_else(|| home("HOME", ".local/share/toopetit"));
    let Some(dir) = dir else { return String::new() };
    let plain: String = nickname.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).take(24).collect();
    let file = dir.join(format!("player-{plain}.id"));
    if let Ok(t) = std::fs::read_to_string(&file) {
        if t.trim().len() >= 32 {
            return t.trim().to_string();
        }
    }
    // (the system's own randomness: each `RandomState` takes fresh keys from it)
    let token: String = (0..4).map(|_| format!("{:016x}", std::collections::hash_map::RandomState::new().build_hasher().finish())).collect();
    match std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&file, &token)) {
        Ok(()) => token,
        Err(_) => String::new(),
    }
}

/// A server's welcome, waited for (10 s at most): QUIC at `address`, or Steam's P2P (`steam:<id>`).
fn join(address: &str, nickname: &str) -> Result<tp_net::NetClient, String> {
    let conn: Box<dyn tp_net::Connection> = match address.strip_prefix("steam:") {
        Some(id) => steam_connect(id)?,
        None => Box::new(tp_net::quic::QuicConnection::connect(address, std::time::Duration::from_secs(10))?),
    };
    let token = player_token(nickname);
    let mut client = tp_net::NetClient::connect(conn, &tp_net::ClientOptions { nickname: nickname.to_string(), scene: None, token });
    let start = Instant::now();
    loop {
        if client.poll_welcome()?.is_some() {
            println!("joined {address}: scene '{}', player {}", client.welcome.as_ref().unwrap().scene, client.welcome.as_ref().unwrap().handle);
            return Ok(client);
        }
        if start.elapsed().as_secs_f64() > 10.0 {
            return Err(format!("{address}: no welcome in 10 s"));
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[cfg(feature = "steam")]
fn steam_connect(id: &str) -> Result<Box<dyn tp_net::Connection>, String> {
    let id: u64 = id.parse().map_err(|_| format!("steam:{id}: a Steam id (a number) expected"))?;
    Ok(Box::new(tp_net::steam::SteamConnection::connect(id)?))
}

#[cfg(not(feature = "steam"))]
fn steam_connect(_id: &str) -> Result<Box<dyn tp_net::Connection>, String> {
    Err("built without Steam (the `steam` feature)".into())
}

/// The server of the world played here: QUIC on `bind` (`0.0.0.0:7777` by default), Steam's P2P with `steam`.
fn host(scene: &str, bind: Option<&str>, steam: bool, nickname: &str, spawn: (DVec3, f64)) -> Result<tp_net::NetServer, String> {
    let mut options = tp_net::ServerOptions::new(scene);
    options.spawn = Some(spawn);
    options.host = Some(nickname.to_string());
    let mut server = tp_net::NetServer::new(options);
    let bind = bind.unwrap_or("0.0.0.0:7777");
    server.listen(Box::new(tp_net::quic::QuicListener::bind(bind)?));
    if steam {
        #[cfg(feature = "steam")]
        server.listen(Box::new(tp_net::steam::SteamListener::start(None)?));
        #[cfg(not(feature = "steam"))]
        return Err("built without Steam (the `steam` feature)".into());
    }
    Ok(server)
}

impl ApplicationHandler for Host {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        let Some(game) = self.game.take() else { return };
        let (w, h) = self.options.size;
        let attrs = Window::default_attributes().with_title(self.options.title.clone()).with_inner_size(PhysicalSize::new(w, h));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.failed = Some(format!("window: {e}"));
                return event_loop.exit();
            }
        };
        match Running::new(window, &self.options, game) {
            Ok(r) => self.running = Some(r),
            Err(e) => {
                self.failed = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(r) = self.running.as_mut() else { return };
        let resp = r.egui_state.on_window_event(&r.window, &event);
        match event {
            WindowEvent::CloseRequested => {
                r.close();
                event_loop.exit();
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                (r.config.width, r.config.height) = (size.width, size.height);
                r.surface.configure(&r.ctx.device, &r.config);
            }
            WindowEvent::RedrawRequested => {
                if r.frame() {
                    r.close();
                    event_loop.exit();
                }
            }
            WindowEvent::MouseInput { button, state, .. } => {
                let pressed = state == ElementState::Pressed;
                if button == MouseButton::Right {
                    r.looking = pressed;
                }
                if resp.consumed && !r.captured {
                    return;
                }
                if pressed && !r.captured && button == MouseButton::Left {
                    return r.capture(true);
                }
                let alpha = (r.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
                r.call(alpha, |g, cx| g.on_button(cx, button, pressed));
                r.touched = true;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if resp.consumed && !r.captured {
                    return;
                }
                let dy = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y as f64,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y / 32.0,
                };
                if dy.abs() > 0.01 {
                    let alpha = (r.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
                    r.call(alpha, |g, cx| g.on_scroll(cx, dy));
                    r.touched = true;
                }
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                let PhysicalKey::Code(code) = key.physical_key else { return };
                let pressed = key.state == ElementState::Pressed;
                if resp.consumed && pressed && !r.captured {
                    return;
                }
                if code == KeyCode::Escape && pressed {
                    return r.capture(false);
                }
                r.held.key(code, pressed);
                if !key.repeat {
                    let alpha = (r.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
                    r.call(alpha, |g, cx| g.on_key(cx, code, pressed));
                    r.touched = true;
                }
            }
            WindowEvent::Focused(false) => {
                r.held = Held::default();
                r.capture(false);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(r) = self.running.as_mut() else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if r.captured || r.looking {
                r.camera.yaw += dx * 0.0025;
                r.camera.pitch = (r.camera.pitch - dy * 0.0025).clamp(-1.54, 1.54);
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(r) = self.running.as_ref() {
            r.window.request_redraw();
        }
    }
}
