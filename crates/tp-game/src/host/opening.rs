//! A session opens: its scene read, its image and its world made on a thread of its own, the game's part of it ([`Game::scene_loaded`], [`Game::init`]) on the
//! window's. Meanwhile the window answers, and the game may draw how far it has come ([`Game::opening`]).

use super::*;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Duration;

/// What a session that opens is at. The stages come in this order; one that has nothing to do is passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OpeningStage {
    /// Its scene read, what the game gives of it too ([`Game::scene_loaded`]). Before it the renderer made, at the first session; the server joined.
    Scene,
    /// The scene's image: its objects and its land on the card, down to what the first view needs.
    Image,
    /// Its world.
    World,
    /// What the server joined has changed of it.
    Server,
    /// A world kept, put back.
    Save,
    /// The game's own start ([`Game::init`]).
    Game,
    /// The views it asked for ([`GameContext::prewarm_views`]).
    Views,
}

/// How far a session that opens has come.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    pub stage: OpeningStage,
    /// How much of this stage is done (0 to 1), where it is told: it stays at 0 in a stage of one piece.
    pub part: f32,
    /// Since the session was asked for (s).
    pub elapsed: f64,
}

/// How often the window draws meanwhile.
const EVERY: Duration = Duration::from_millis(33);

/// How far the thread has come.
struct Come {
    at: Mutex<(OpeningStage, f32)>,
    /// `TP_LOAD_TRACE`: when the stage began; each one's time on stderr.
    since: Option<Mutex<Instant>>,
}

impl Come {
    fn new() -> Self {
        let trace = std::env::var_os("TP_LOAD_TRACE").is_some();
        Self { at: Mutex::new((OpeningStage::Scene, 0.0)), since: trace.then(|| Mutex::new(Instant::now())) }
    }

    /// `part` of `stage` done: never back from what was told.
    fn at(&self, stage: OpeningStage, part: f32) {
        let mut at = self.at.lock().unwrap();
        if stage > at.0 {
            self.tell(at.0);
            *at = (stage, 0.0);
        }
        if stage == at.0 {
            at.1 = at.1.max(part.clamp(0.0, 1.0));
        }
    }

    fn tell(&self, stage: OpeningStage) {
        if let Some(since) = &self.since {
            let mut since = since.lock().unwrap();
            eprintln!("opening {stage:?}: {:.0} ms", since.elapsed().as_secs_f64() * 1e3);
            *since = Instant::now();
        }
    }

    /// `TP_LOAD_TRACE`: a part of a stage, or one beside it, since `t`.
    fn took(&self, what: &str, t: Instant) {
        if self.since.is_some() {
            eprintln!("    {what}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn now(&self) -> (OpeningStage, f32) {
        *self.at.lock().unwrap()
    }
}

/// What the thread works with. The renderer comes back with it, whatever became of the session.
struct Kit {
    options: HostOptions,
    ctx: GpuContext,
    /// `None` before the first session: made there, its programs take seconds the first time they are.
    renderer: Option<Box<VoxelRenderer>>,
    format: wgpu::TextureFormat,
    size: [u32; 2],
    fov: f32,
    come: Arc<Come>,
}

/// What the thread has made, the window's to go on from.
enum Done {
    /// The scene, the game's to complete.
    Read(Net, String, Box<LoadedScene>),
    /// The world, the game's to start in.
    Made(Box<Made>),
    /// All of it.
    Ready(Box<Made>),
}

/// The thread's work, and its kit back.
type Work = (Kit, Result<Done, String>);

/// A world and what goes with it, before a session runs in it.
pub(super) struct Made {
    pub net: Net,
    pub world: Box<VoxelWorld>,
    pub sync: WorldSync,
    pub camera: Camera,
    pub start: Start,
    pub saver: Option<tp_net::WorldSaver>,
    pub asks: Asks,
}

/// A session that opens.
pub(super) struct Opens {
    thread: Option<JoinHandle<Work>>,
    come: Arc<Come>,
    begun: Instant,
    /// How many failed before it, each the answer of [`Game::start_failed`] to the last.
    failed: usize,
    /// When the window last drew.
    drew: Option<Instant>,
    /// The window was closed: the game closes once the thread is done.
    pub closing: bool,
}

impl Kit {
    fn on_thread(mut self, work: impl FnOnce(&mut Kit) -> Result<Done, String> + Send + 'static) -> JoinHandle<Work> {
        let thread = std::thread::Builder::new().name("opening".into()).stack_size(8 << 20);
        thread
            .spawn(move || {
                let done = work(&mut self);
                (self, done)
            })
            .expect("a thread for the session that opens")
    }

    /// The scene read; joining, the server's welcome first: its scene is the one played.
    fn read(&mut self, client: Option<Box<tp_net::NetClient>>) -> Result<Done, String> {
        if self.renderer.is_none() {
            self.renderer = Some(renderer_of(&self.ctx, &self.options, self.format)?);
        }
        self.come.at(OpeningStage::Scene, 0.4);
        let mut net = Net::Solo;
        let mut scene = self.options.scene.clone();
        if let NetMode::Join { address, nickname } = &self.options.net {
            let client = match client {
                Some(c) => c,
                None => Box::new(join(address, nickname)?),
            };
            scene = client.welcome.as_ref().map(|w| w.scene.clone()).unwrap_or(scene);
            net = Net::Join(client);
        }
        let source = FsAssetSource::new(&self.options.scenes_dir);
        let loaded = load_scene(&scene, &source).map_err(|e| format!("scene '{scene}': {e}"))?;
        self.come.at(OpeningStage::Scene, 0.8);
        Ok(Done::Read(net, scene, Box::new(loaded)))
    }

    /// The scene's image, its world, what a server or a save changed of it.
    fn make(&mut self, mut net: Net, scene: String, loaded: Box<LoadedScene>) -> Result<Done, String> {
        let Self { options, ctx, renderer, size: [w, h], fov, come, .. } = self;
        let (ctx, renderer) = (&*ctx, &mut **renderer.as_mut().expect("the renderer, made with the first scene"));
        come.at(OpeningStage::Image, 0.0);
        // (the world beside the image: neither reads of the other but the objects' volumes, made once for both, `LoadedScene::volumes`. As a server and its clients make theirs:
        // `tp_net::game_world`)
        let (camera, mut world) = std::thread::scope(|s| {
            let make = || {
                let t = Instant::now();
                let world = Box::new(tp_net::game_world(&loaded, 0));
                come.took("the world beside the image", t);
                world
            };
            let world = std::thread::Builder::new().name("opening-world".into()).stack_size(8 << 20).spawn_scoped(s, make).expect("a thread for the world of the session that opens");
            let camera = renderer.load_scene_told(ctx, &loaded, &mut |part| come.at(OpeningStage::Image, 0.7 * part)).map(|c| Camera { fov_deg: *fov, ..c });
            if let Ok(camera) = &camera {
                let t = Instant::now();
                let _ = renderer.warm_up_told(ctx, camera, *w, *h, 32, &mut |part| come.at(OpeningStage::Image, 0.7 + 0.3 * part));
                come.took("the first warm-up", t);
            }
            come.at(OpeningStage::World, 0.0);
            (camera, world.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
        });
        let camera = camera.map_err(|e| format!("renderer: {e}"))?;
        come.at(OpeningStage::World, 0.6);
        if !world.particle_water.particles.is_empty() {
            if let Some(gpu) = tp_render::WaterPbfGpu::new(ctx) {
                world.set_water_gpu(Some(Box::new(gpu)));
            }
        }
        world.focus = DVec3::from_array(camera.eye);
        let dirs: Vec<PathBuf> = std::iter::once(&options.scenes_dir).chain(&options.asset_dirs).cloned().collect();
        let sources: Vec<Arc<dyn tp_scene::AssetSource>> = dirs.iter().map(|d| Arc::new(FsAssetSource::new(d)) as Arc<dyn tp_scene::AssetSource>).collect();
        world.vehicle_kits = Some(tp_net::vehicle_kits(sources));
        // (the world as its scene drew it: what a save or a server changes of it drawn as any change)
        let aspect = f64::from(*w) / f64::from((*h).max(1));
        let t = Instant::now();
        let sync = WorldSync::new(ctx, renderer, &mut world, &camera, aspect);
        come.took("the world drawn as it is", t);
        come.at(OpeningStage::World, 0.8);
        let t = Instant::now();
        let base = tp_world::saved::Baseline::of(&world);
        come.took("what a save compares with", t);
        let mut start = Start::default();
        let mut saver = None;
        match (&mut net, &options.net) {
            (Net::Join(client), _) => {
                come.at(OpeningStage::Server, 0.0);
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
                    std::thread::sleep(Duration::from_millis(4));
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
            come.at(OpeningStage::Save, 0.0);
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
        renderer.extend_palette(ctx, &world.palette);
        Ok(Done::Made(Box::new(Made { net, world, sync, camera, start, saver, asks: Asks::default() })))
    }

    /// What the game's start added drawn, and the views it asked for.
    fn views(&mut self, mut made: Box<Made>) -> Result<Done, String> {
        let Self { ctx, renderer, size: [w, h], come, .. } = self;
        let (ctx, renderer) = (&*ctx, &mut **renderer.as_mut().expect("the renderer, made with the first scene"));
        come.at(OpeningStage::Views, 0.0);
        let Made { world, sync, camera, asks, .. } = &mut *made;
        if std::mem::take(&mut asks.palette_grew) {
            renderer.extend_palette(ctx, &world.palette);
        }
        sync.objects(world, renderer);
        // Keep the extra work bounded across all views. Each round is atomic.
        // Leave the renderer and world on the real camera for the first frame.
        let saved = renderer.options.warm_ms;
        let limit = saved.min(1500.0);
        let start = Instant::now();
        let all = asks.warm_views.iter().map(|(_, n)| *n).sum::<usize>();
        let mut passes = all;
        for (v, n) in std::mem::take(&mut asks.warm_views) {
            let left = limit - start.elapsed().as_secs_f64() * 1000.0;
            if left <= 0.0 {
                break;
            }
            renderer.options.warm_ms = left * n as f64 / passes as f64;
            let view = Camera { eye: v.eye.to_array(), yaw: v.yaw, pitch: v.pitch, ..*camera };
            let done = (all - passes) as f32;
            let result = renderer.warm_up_told(ctx, &view, *w, *h, n, &mut |part| come.at(OpeningStage::Views, (done + part * n as f32) / all as f32));
            renderer.options.warm_ms = saved;
            result.map_err(|e| format!("warm-up: {e}"))?;
            passes -= n;
        }
        come.tell(OpeningStage::Views);
        Ok(Done::Ready(made))
    }
}

impl Opens {
    /// Draws how far it has come, thirty times a second at most: comes back by then, or as soon as the thread is done.
    fn draw(&mut self, gpu: &mut Gpu, game: &mut dyn Game) {
        while let Some(drew) = self.drew.filter(|t| t.elapsed() < EVERY) {
            if self.thread.as_ref().is_none_or(|t| t.is_finished()) {
                return;
            }
            std::thread::sleep((EVERY.saturating_sub(drew.elapsed())).min(Duration::from_millis(2)));
        }
        self.drew = Some(Instant::now());
        let (stage, part) = self.come.now();
        let at = Opening { stage, part, elapsed: self.begun.elapsed().as_secs_f64() };
        let raw = gpu.egui_state.take_egui_input(&gpu.window);
        let ctx = gpu.egui_ctx.clone();
        let mut drawn = false;
        let full = ctx.run_ui(raw, |ctx| drawn = game.opening(ctx, &at));
        // (nothing drawn, or a surface to be made again: the last image stays, the interface's textures are the renderer's all the same)
        let image = if drawn { gpu.surface.get_current_texture() } else { wgpu::CurrentSurfaceTexture::Timeout };
        match image {
            wgpu::CurrentSurfaceTexture::Success(image) | wgpu::CurrentSurfaceTexture::Suboptimal(image) => {
                let view = image.texture.create_view(&wgpu::TextureViewDescriptor::default());
                gpu.paint(full, &[&view], wgpu::LoadOp::Clear(wgpu::Color::BLACK));
                image.present();
            }
            other => {
                gpu.paint(full, &[], wgpu::LoadOp::Load);
                if matches!(other, wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost) {
                    gpu.surface.configure(&gpu.ctx.device, &gpu.config);
                }
            }
        }
    }
}

impl Host {
    /// The session the options say begins to open, its server already joined (`client`) or joined by it.
    pub(super) fn open(&mut self, client: Option<Box<tp_net::NetClient>>) {
        self.open_after(client, 0);
    }

    fn open_after(&mut self, client: Option<Box<tp_net::NetClient>>, failed: usize) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let come = Arc::new(Come::new());
        let kit = Kit {
            options: self.options.clone(),
            ctx: gpu.ctx.clone(),
            renderer: self.renderer.take(),
            format: gpu.config.format,
            size: [gpu.config.width, gpu.config.height],
            fov: gpu.settings.fov_deg.clamp(20.0, 120.0) as f32,
            come: Arc::clone(&come),
        };
        let thread = Some(kit.on_thread(move |k| k.read(client)));
        self.opens = Some(Opens { thread, come, begun: Instant::now(), failed, drew: None, closing: false });
    }

    /// A turn of the window while a session opens: how far it has come drawn, or its next piece begun. `false`: the game closes.
    pub(super) fn tend_opening(&mut self) -> bool {
        let (Some(o), Some(gpu), Some(game)) = (self.opens.as_mut(), self.gpu.as_mut(), self.game.as_mut()) else { return true };
        let Some(thread) = o.thread.take_if(|t| t.is_finished()) else {
            if o.closing {
                std::thread::sleep(Duration::from_millis(5));
            } else {
                o.draw(gpu, game.as_mut());
            }
            return true;
        };
        let (mut kit, done) = thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        if o.closing {
            self.failed = None;
            return false;
        }
        let next = match done {
            Ok(Done::Read(net, scene, mut loaded)) => match game.scene_loaded(&scene, &mut loaded) {
                Ok(()) => Ok(kit.on_thread(move |k| k.make(net, scene, loaded))),
                Err(e) => Err((kit, format!("scene '{scene}': {e}"))),
            },
            Ok(Done::Made(mut made)) => {
                o.come.at(OpeningStage::Game, 0.0);
                // (its image once more before the game holds the window's thread)
                o.drew = None;
                o.draw(gpu, game.as_mut());
                made.init(gpu, game.as_mut(), &kit.options.scenes_dir);
                Ok(kit.on_thread(move |k| k.views(made)))
            }
            Ok(Done::Ready(made)) => {
                let renderer = kit.renderer.take().expect("the renderer, made with the first scene");
                let (gpu, game) = (self.gpu.take().expect("the window's GPU"), self.game.take().expect("the game"));
                self.running = Some(Running::of(gpu, renderer, game, *made, &self.options));
                (self.opens, self.failed) = (None, None);
                return true;
            }
            Err(why) => Err((kit, why)),
        };
        match next {
            Ok(thread) => o.thread = Some(thread),
            Err((kit, why)) => {
                let failed = o.failed + 1;
                self.renderer = kit.renderer;
                // (no renderer: no session can be)
                let instead = if self.renderer.is_some() { game.start_failed(&why) } else { None };
                self.failed = Some(why);
                let Some(s) = instead.filter(|_| failed < STARTS_MOST) else { return false };
                self.take(s);
                self.open_after(None, failed);
            }
        }
        true
    }

    /// What the window is told while a session opens.
    pub(super) fn event_while_opening(&mut self, event: WindowEvent) {
        let (Some(o), Some(gpu)) = (self.opens.as_mut(), self.gpu.as_mut()) else { return };
        let _ = gpu.egui_state.on_window_event(&gpu.window, &event);
        match event {
            WindowEvent::CloseRequested => {
                o.closing = true;
                gpu.window.set_visible(false);
            }
            WindowEvent::Resized(size) => gpu.resized(size),
            _ => {}
        }
    }
}

impl Made {
    fn init(&mut self, gpu: &mut Gpu, game: &mut dyn Game, scenes_dir: &std::path::Path) {
        let (screen, fullscreen) = (gpu.screen(), gpu.is_fullscreen());
        let camera = self.camera;
        let mut cx = GameContext {
            world: &mut self.world,
            controls: Controls { yaw: camera.yaw, pitch: camera.pitch, ..Default::default() },
            view: view_of(&camera),
            alpha: 0.0,
            scenes_dir,
            cursor_captured: false,
            settings: &mut gpu.settings,
            drawn: Drawn::default(),
            camera,
            screen,
            fullscreen,
            joining: None,
            asks: &mut self.asks,
            players: &[],
            publics: &HashMap::new(),
            start: &self.start,
            me: self.net.me(),
        };
        game.init(&mut cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is told goes on: no stage before the last told, no less of one than was.
    #[test]
    fn an_opening_never_goes_back() {
        let come = Come::new();
        assert_eq!(come.now(), (OpeningStage::Scene, 0.0));
        come.at(OpeningStage::Image, 0.5);
        come.at(OpeningStage::Scene, 0.9);
        come.at(OpeningStage::Image, 0.2);
        assert_eq!(come.now(), (OpeningStage::Image, 0.5));
        come.at(OpeningStage::Save, 0.0);
        assert_eq!(come.now(), (OpeningStage::Save, 0.0), "another begins at its beginning, one with nothing to do passed");
        come.at(OpeningStage::Save, 7.0);
        assert_eq!(come.now(), (OpeningStage::Save, 1.0));
    }
}
