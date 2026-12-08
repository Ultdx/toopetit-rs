//! The game host ([`run`]): a window, the GPU and the renderer; a scene loaded into a world; the world stepped at a fixed 60 Hz, the
//! game's hooks called around each step ([`Game`]), the world drawn as it is ([`crate::WorldSync`]), its events handed to the game, the
//! camera where the game puts it, the game's interface drawn over the image.
//!
//! Input: the motion keys (WASD or the arrows), Space, Shift, Ctrl and C are held as the game SDK's [`Controls`]; the mouse looks around
//! while the cursor is captured (a click in the image captures it, Escape lets it go) or while the right button is held. Every other key
//! and the buttons go to the game.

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
}

impl GameContext<'_> {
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
        let source = FsAssetSource::new(&options.scenes_dir);
        let loaded = load_scene(&options.scene, &source).map_err(|e| format!("scene '{}': {e}", options.scene))?;
        let camera = renderer.load_scene(&ctx, &loaded).map_err(|e| format!("renderer: {e}"))?;
        let _ = renderer.warm_up(&ctx, &camera, config.width, config.height, 32);
        let mut world = Box::new(VoxelWorld::from_loaded_scene(&loaded));
        if !world.particle_water.particles.is_empty() {
            if let Some(gpu) = tp_render::WaterPbfGpu::new(&ctx) {
                world.set_water_gpu(Some(Box::new(gpu)));
            }
        }
        world.terrain.snow_on_edits = true;
        world.blast_loose = 0.1;
        world.granular_flow = true;
        world.play_water(&loaded, tp_world::WATER_SPEED);
        world.terrain.start_pool(0);
        let aspect = config.width as f64 / config.height.max(1) as f64;
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &camera, aspect);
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
            };
            game.init(&mut cx);
        }
        if std::mem::take(&mut asks.palette_grew) {
            renderer.extend_palette(&ctx, &world.palette);
        }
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
        };
        let out = f(self.game.as_mut(), &mut cx);
        if let Some(cap) = self.asks.capture.take() {
            self.capture(cap);
        }
        if let Some(hour) = self.asks.sun_hour.take() {
            self.renderer.options.time_of_day = hour;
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
        let steps = self.world.pace.advance(dt);
        for i in 0..steps {
            if i + 1 == steps {
                self.sync.before_step(&self.world);
            }
            self.call(0.0, |g, cx| g.fixed_update(cx));
            let _ = self.world.step(FIXED_DT);
            self.call(1.0, |g, cx| g.after_step(cx));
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
        if std::mem::take(&mut self.asks.palette_grew) {
            self.renderer.extend_palette(&self.ctx, &self.world.palette);
        }
        // Always sync moving poses at sub-step `alpha` so animated characters, held tools, and
        // vehicles glide smoothly in lockstep with `CameraRig` at high refresh rates.
        let _ = std::mem::take(&mut self.touched);
        self.sync.objects_at(&mut self.world, &mut self.renderer, alpha);
        self.sync.terrain(&mut self.world, &mut self.renderer);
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
        let full = {
            let mut cx = GameContext {
                world: &mut self.world,
                controls: self.held.controls(&self.camera),
                view: view_of(&self.camera),
                alpha,
                scenes_dir: &self.scenes_dir,
                cursor_captured: self.captured,
                asks: &mut asks,
            };
            let game = self.game.as_mut();
            egui_ctx.run_ui(raw, |ctx| {
                game.ui(ctx, &mut cx);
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
            self.renderer.options.time_of_day = hour;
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
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                (r.config.width, r.config.height) = (size.width, size.height);
                r.surface.configure(&r.ctx.device, &r.config);
            }
            WindowEvent::RedrawRequested => {
                if r.frame() {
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
