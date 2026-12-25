//! The game host ([`run`]): a window, the GPU and the renderer; a scene loaded into a world; the world stepped at a fixed 60 Hz, the
//! game's hooks called around each step ([`Game`]), the world drawn as it is ([`crate::WorldSync`]), its events handed to the game, the
//! camera where the game puts it, the game's interface drawn over the image.
//!
//! Multiplayer ([`NetMode`], `tp-net`): `Host` serves the world the host plays to clients (QUIC, Steam's P2P), its frames taken before
//! the steps and its states published after them; `Join` plays a server's world: the scene the server names, made a mirror of it, the
//! game's commands sent there. The game's code is the same either way.
//!
//! Input: the keys of [`Keys`] (WASD or the arrows, Space, Shift, Ctrl and C, unless the game chose others) are held as the game SDK's
//! [`Controls`]; the mouse looks around while the cursor is captured (a click in the image captures it, Escape lets it go) or while the
//! right button is held. Every key and the buttons go to the game too. The field of view, the keys and the mouse are the game's to
//! change while it runs ([`HostSettings`]).
//!
//! Sessions: what is played (a scene, its save, with whom) is a [`Session`]; a game goes from one to another without its window closing
//! ([`GameContext::play`]: a menu's "join", back to a game alone), told when one could not start or was lost ([`Game::on_refused`],
//! [`Game::start_failed`], [`Game::on_lost`]). What the host says to the player are [`Notice`]s and a [`NetLine`], a game's to word.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use glam::DVec3;
use tp_render::{Camera, GpuContext, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_sdk::game::events::{EventPump, GameEvent};
use tp_sdk::game::input::{Controls, View};
use tp_world::{FIXED_DT, VoxelWorld};
use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowAttributes, WindowId};

mod opening;

pub use opening::{Opening, OpeningStage};

use crate::WorldSync;
use crate::video::{Drawn, FrameSync, VideoSettings};

/// How a game is started: its scene and where scenes and shaders are read, its window.
#[derive(Debug, Clone)]
pub struct HostOptions {
    pub title: String,
    pub scene: String,
    pub scenes_dir: PathBuf,
    pub shaders_dir: PathBuf,
    pub size: (u32, u32),
    /// The window over the whole of its screen, without borders, from its first image on; `size` is what it has once it leaves it
    /// ([`GameContext::set_fullscreen`]). With `shot`, a window all the same: the image saved is of `size`.
    pub fullscreen: bool,
    /// `--shot`: the image saved there after so many seconds, then the game closes (a test's, a bench's).
    pub shot: Option<(PathBuf, f64)>,
    /// `--shot-ui`: the shot with the game's interface over it, as the window shows it (without it, the image alone).
    pub shot_ui: bool,
    /// The field of view, the keys, the mouse as the game starts.
    pub settings: HostSettings,
    /// Steam started with the game (the `steam` feature), alone too: its friends listed and invited, an invitation accepted told
    /// ([`Game::on_invited`]).
    pub steam: bool,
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

/// What the player may set: read and changed by the game at any time ([`GameContext::settings`]), kept from a session to the next.
#[derive(Debug, Clone, PartialEq)]
pub struct HostSettings {
    /// The vertical field of view (degrees, 20 to 120).
    pub fov_deg: f64,
    pub keys: Keys,
    /// How far the view turns for one count of the mouse (radians), and whether up looks down.
    pub mouse: f64,
    pub invert_y: bool,
    /// The characters drawn by a skin that bends, where their model has one, and their cloth hung; else by their rigid parts, their cloth as one of them.
    pub skins: bool,
    pub cloth: bool,
    /// The plants right before the camera not drawn (none: all are): `ClearPlants::BEHIND` for one behind its character, `EYES` for its eyes, as
    /// [`tp_sdk::game::camera::CameraRig::mode`] changes.
    pub clear_plants: Option<tp_render::ClearPlants>,
    /// The bushes and the herbs pushed aside by the characters who walk through them, and coming back behind them (`partings.rs`). Seen alone.
    pub part_plants: bool,
    /// How far from the eye the leaves that sway lean in the wind (m, 14 at most; 0: they stay still). Seen alone (`tp_render::leaning`).
    pub lean_plants: f32,
    /// The player's choices of the image ([`VideoSettings`]).
    pub video: VideoSettings,
}

impl Default for HostSettings {
    fn default() -> Self {
        Self { fov_deg: 48.0, keys: Keys::default(), mouse: 0.0025, invert_y: false, skins: true, cloth: true, clear_plants: None, part_plants: false, lean_plants: 0.0, video: VideoSettings::default() }
    }
}

/// The keys held as the player's [`Controls`], by their place on the keyboard (`KeyCode::KeyW` is `Z` on a French one); several for one
/// control, or none: it is then never asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Keys {
    pub forward: Vec<KeyCode>,
    pub back: Vec<KeyCode>,
    pub left: Vec<KeyCode>,
    pub right: Vec<KeyCode>,
    pub jump: Vec<KeyCode>,
    pub sprint: Vec<KeyCode>,
    pub slow: Vec<KeyCode>,
    pub crouch: Vec<KeyCode>,
    /// Lets the captured cursor go (the game is told of the key too; none: the game does it, [`GameContext::set_cursor_captured`]).
    pub release: Vec<KeyCode>,
}

impl Default for Keys {
    fn default() -> Self {
        Self {
            forward: vec![KeyCode::KeyW, KeyCode::ArrowUp],
            back: vec![KeyCode::KeyS, KeyCode::ArrowDown],
            left: vec![KeyCode::KeyA, KeyCode::ArrowLeft],
            right: vec![KeyCode::KeyD, KeyCode::ArrowRight],
            jump: vec![KeyCode::Space],
            sprint: vec![KeyCode::ShiftLeft, KeyCode::ShiftRight],
            slow: vec![KeyCode::ControlLeft, KeyCode::ControlRight],
            crouch: vec![KeyCode::KeyC],
            release: vec![KeyCode::Escape],
        }
    }
}

impl Keys {
    /// What the keys held (`down`) ask for, the view's heading and pitch with it.
    pub fn controls(&self, down: &[KeyCode], yaw: f64, pitch: f64) -> Controls {
        let held = |keys: &[KeyCode]| keys.iter().any(|k| down.contains(k));
        let axis = |a: &[KeyCode], b: &[KeyCode]| f64::from(u8::from(held(a))) - f64::from(u8::from(held(b)));
        Controls {
            forward: axis(&self.forward, &self.back),
            right: axis(&self.right, &self.left),
            jump: held(&self.jump),
            sprint: held(&self.sprint),
            slow: held(&self.slow),
            crouch: held(&self.crouch),
            yaw,
            pitch,
        }
    }
}

/// What is played: a scene, with whom, the file its world is kept in.
#[derive(Debug, Clone)]
pub struct Session {
    /// The scene (joining: the server's, whatever this says).
    pub scene: String,
    pub net: NetMode,
    pub save: Option<PathBuf>,
}

/// What the host has to tell the player; its words in English are its `Display`, a game's its own ([`Game::notice`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Notice<'a> {
    /// The server refused a command of this player's, and why (the engine's words).
    ServerRefused(&'a str),
    /// What is wrong between this world and the server's.
    Problem(&'a str),
    /// The server closed the connection, or answers no more.
    ServerGone,
    /// A session asked for could not start, and why.
    NotStarted(&'a str),
    /// The world could not be written in its save, and why.
    NotSaved(&'a str),
}

impl std::fmt::Display for Notice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Notice::ServerRefused(why) => write!(f, "The server: {why}"),
            Notice::Problem(why) => write!(f, "Multiplayer: {why}"),
            Notice::ServerGone => write!(f, "The server closed the connection"),
            Notice::NotStarted(why) => write!(f, "{why}"),
            Notice::NotSaved(why) => write!(f, "The world was not saved: {why}"),
        }
    }
}

/// The state of the game's link to others, shown in a corner; its words in English are its `Display`, a game's its own
/// ([`Game::net_line`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetLine<'a> {
    /// This player's computer is the server.
    pub hosting: bool,
    pub players: &'a [(u32, String)],
    /// The answer's time (ms; 0 hosting), and what was sent (hosting) or received (joined), in bytes.
    pub ping_ms: f64,
    pub bytes: u64,
}

impl std::fmt::Display for NetLine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.players.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(", ");
        let (n, kb) = (self.players.len(), self.bytes as f64 / 1024.0);
        if self.hosting {
            write!(f, "hosting · {n} players: {names} · {kb:.0} KB sent")
        } else {
            write!(f, "joined · ping {:.0} ms · {n} players: {names} · ↓ {kb:.0} KB", self.ping_ms)
        }
    }
}

/// The game's link to others, as the host keeps it.
enum Net {
    Solo,
    Host(Box<tp_net::NetServer>),
    Join(Box<tp_net::NetClient>),
}

impl Net {
    /// This player's number in the game.
    fn me(&self) -> u32 {
        match self {
            Net::Join(c) => c.welcome.as_ref().map_or(0, |w| w.handle),
            _ => 0,
        }
    }
}

/// What to tell when the shaders in `dir` are not those this program was built with (`shader_stamp`): a game's copy of them left from another
/// version of the engine reads what the program writes otherwise, and loses the graphics card at its first frames (18/12).
pub fn stale_shaders(dir: &std::path::Path) -> Option<String> {
    let built: u64 = env!("TP_SHADERS_STAMP").parse().ok().filter(|&s| s != 0)?;
    let read = crate::shader_stamp::shaders_stamp(dir)?;
    (read != built).then(|| {
        format!(
            "warning: the shaders in {} are not those this program was built with: from another version of the engine, they may lose the \
             graphics card at the first frames. Copy the engine's shaders there again, or take that folder away.",
            dir.display()
        )
    })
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
            fullscreen: false,
            shot: None,
            shot_ui: false,
            settings: HostSettings::default(),
            steam: false,
            net: NetMode::Solo,
            name_tags: None,
            asset_dirs: Vec::new(),
            save: None,
            autosave_s: 30.0,
        }
    }

    /// What is played as the game starts.
    pub fn session(&self) -> Session {
        Session { scene: self.scene.clone(), net: self.net.clone(), save: self.save.clone() }
    }
}

/// A game, as the host calls it.
pub trait Game: 'static {
    /// The scene of a session read by its name (a joined one's is the server's), before anything is made of it, its image and its world alike:
    /// what the game gives besides, its terrain's relief first (`TerrainSpec::give_relief`). The same on the server and on every computer that
    /// joins it: each makes its world from what this leaves. What it refuses, the session does not start ([`Self::start_failed`], or
    /// [`Self::on_refused`] while another runs).
    fn scene_loaded(&mut self, _scene: &str, _loaded: &mut LoadedScene) -> Result<(), String> {
        Ok(())
    }
    /// Once a session, its world loaded and its first image warmed up: the player made, the rules set. Called again for each session the
    /// game asked for ([`GameContext::play`]), on a world of its own: nothing of the one before is in it (what the game held of it, object
    /// ids and controllers, is to be let go here).
    fn init(&mut self, cx: &mut GameContext);
    /// Before each step of the world (60 a second): the player's controls given to it (the SDK's controllers).
    fn fixed_update(&mut self, cx: &mut GameContext);
    /// After each step.
    fn after_step(&mut self, _cx: &mut GameContext) {}
    /// Each frame, after the steps and the events: where the camera is now (`None`: where it was), `dt` s after the last frame.
    fn frame_update(&mut self, cx: &mut GameContext, dt: f64) -> Option<View>;
    /// After frame_update, append the complete set of temporary visual changes to an empty buffer.
    /// Omit a cell to show its current source again. If repeated, the last valid entry wins.
    /// This hook never edits the simulation. See [crate::CellAppearance] for coordinates and scope.
    fn draw_cells(&mut self, _world: &VoxelWorld, _out: &mut Vec<crate::CellAppearance>) {}
    /// After [`Self::draw_cells`], each frame: the game's own particles put in an empty list (sparks, embers, a trail), drawn in this image with the
    /// world's debris. Neither the world, nor its count of debris, nor a save, nor the other players have any of them: each machine gives its
    /// own, a host's and a guest's alike.
    fn draw_particles(&mut self, _world: &VoxelWorld, _out: &mut Vec<crate::DustParticle>) {}
    /// Each frame, with the particles: the figures the game shows and poses itself, put in an empty list, each drawn by its model's skin. See [`crate::DisplaySkin`].
    fn draw_skins(&mut self, _world: &VoxelWorld, _out: &mut Vec<crate::DisplaySkin>) {}
    /// What happened in the world since the last frame.
    fn on_event(&mut self, _cx: &mut GameContext, _event: &GameEvent) {}
    /// A session asked for while one runs ([`GameContext::play`]) could not start (the server does not answer, refuses this player, plays
    /// another version), and why: the present one goes on. Shown for 8 s unless the game does otherwise.
    fn on_refused(&mut self, cx: &mut GameContext, why: &str) {
        if let Some(line) = self.notice(&Notice::NotStarted(why)) {
            cx.toast_for(line, 8.0);
        }
    }
    /// The server of the session closed or answers no more: the world stays as it was last seen, nothing in it moves. Said once, for
    /// 30 s, unless the game does otherwise (another session: [`GameContext::play`]).
    fn on_lost(&mut self, cx: &mut GameContext) {
        if let Some(line) = self.notice(&Notice::ServerGone) {
            cx.toast_for(line, 30.0);
        }
    }
    /// No session runs and the one asked for could not start (the first one, a scene that does not load), and why: what to play instead.
    /// `None`: the game closes with that error.
    fn start_failed(&mut self, _why: &str) -> Option<Session> {
        None
    }
    /// An invitation of a Steam friend's accepted while the game runs ([`HostOptions::steam`]): the address to join ([`NetMode::Join`]).
    fn on_invited(&mut self, _cx: &mut GameContext, _address: &str) {}
    /// What the host says to the player, in the game's own words (`None`: nothing is shown).
    fn notice(&self, notice: &Notice) -> Option<String> {
        Some(notice.to_string())
    }
    /// The line in the corner of a game played with others, in the game's own words (`None`: nothing is shown).
    fn net_line(&self, line: &NetLine) -> Option<String> {
        Some(line.to_string())
    }
    /// A key pressed or let go (the motion keys too, after the host took them as controls, and the one that let the cursor go).
    fn on_key(&mut self, _cx: &mut GameContext, _key: KeyCode, _pressed: bool) {}
    /// A mouse button pressed or let go in the image (not on the interface; the capturing click not given).
    fn on_button(&mut self, _cx: &mut GameContext, _button: MouseButton, _pressed: bool) {}
    /// Mouse wheel scrolled (`delta_y > 0`: scroll up / previous slot, `< 0`: scroll down / next slot).
    fn on_scroll(&mut self, _cx: &mut GameContext, _delta_y: f64) {}
    /// The game's interface over the image.
    fn ui(&mut self, _ctx: &egui::Context, _cx: &mut GameContext) {}
    /// A session opens and no world runs, thirty times a second at most: the interface alone, over black. `false`: nothing is shown, the last image stays. The
    /// scene, its image and its world are made beside the window meanwhile; [`Self::scene_loaded`] and [`Self::init`] hold it for as long as they last.
    fn opening(&mut self, _ctx: &egui::Context, _at: &Opening) -> bool {
        false
    }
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
    /// The field of view, the keys, the mouse: changed here, in force from the next frame.
    pub settings: &'a mut HostSettings,
    /// What the last frame was drawn with, and what it took.
    pub drawn: Drawn,
    /// The camera as drawn, the image's size (egui's points).
    camera: Camera,
    screen: [f32; 2],
    fullscreen: bool,
    /// The server being joined ([`Self::play`]).
    joining: Option<&'a str>,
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
    image_style: Option<Box<tp_scene::style::ImageStyle>>,
    shakes: Vec<(Instant, f64)>,
    quit: bool,
    fullscreen: Option<bool>,
    events: Vec<GameEvent>,
    capture: Option<bool>,
    frame_path: Option<PathBuf>,
    warm_views: Vec<(View, usize)>,
    sun_hour: Option<Option<f32>>,
    /// The plants shaken this frame (`shake_plants`).
    plant_shakes: Vec<(DVec3, f64, f64)>,
    /// The lights and the shock waves set off this frame (`flash`, `shockwave`).
    flashes: Vec<(DVec3, [f32; 3], f64, f64)>,
    waves: Vec<(DVec3, f64, f64)>,
    public: Option<serde_json::Value>,
    hidden: Option<Vec<String>>,
    kept: Option<serde_json::Value>,
    play: Option<Session>,
    stop_joining: bool,
}

fn warm_views(views: &[(View, u32)]) -> Vec<(View, usize)> {
    let mut remaining = 16;
    let mut out = Vec::new();
    for &(view, rounds) in views {
        if rounds == 0 || !view.eye.is_finite() || !view.yaw.is_finite() || !view.pitch.is_finite() {
            continue;
        }
        let count = remaining.min(rounds as usize);
        out.push((view, count));
        remaining -= count;
        if remaining == 0 {
            break;
        }
    }
    out
}

impl Asks {
    fn set_image_style(&mut self, choice: tp_scene::style::StyleChoice) -> Result<(), String> {
        tp_scene::style::validate_style(&choice)?;
        self.image_style = Some(Box::new(tp_scene::style::resolve_style(Some(&choice))));
        Ok(())
    }

    fn apply_image_style(&mut self, current: &mut tp_scene::style::ImageStyle) -> bool {
        let Some(next) = self.image_style.take() else { return false };
        if *current == *next {
            return false;
        }
        *current = *next;
        true
    }

    /// The lights and the waves asked for given to the renderer, at the world's time `now` (s).
    fn light_up(&mut self, renderer: &mut VoxelRenderer, now: f64) {
        for (at, color, radius, seconds) in self.flashes.drain(..) {
            renderer.flash(at.to_array(), color, radius as f32, seconds, now);
        }
        for (at, radius, strength) in self.waves.drain(..) {
            renderer.shockwave(at.to_array(), radius, strength, now);
        }
    }

    fn toast(&mut self, message: String, seconds: f64) {
        self.toast = Some((message, Instant::now() + std::time::Duration::from_secs_f64(seconds.clamp(0.0, 3600.0))));
    }
}

/// Where world point `p` is on an image of `w`×`h` seen by camera `c`, and how far ahead it is (m); `None` behind it.
fn on_image(c: &Camera, w: f64, h: f64, p: DVec3) -> Option<(f64, f64, f64)> {
    let forward = view_of(c).forward();
    let right = DVec3::new(c.yaw.cos(), 0.0, c.yaw.sin());
    let up = right.cross(forward);
    let d = p - DVec3::from_array(c.eye);
    let z = d.dot(forward);
    if z < 0.01 {
        return None;
    }
    let tan = (c.fov_deg as f64 * std::f64::consts::PI / 360.0).tan();
    let (x, y) = (d.dot(right) / (z * tan * w / h), d.dot(up) / (z * tan));
    Some(((x + 1.0) * 0.5 * w, (1.0 - y) * 0.5 * h, z))
}

impl GameContext<'_> {
    /// Choose a scene image style for this view, starting at the next draw. A menu
    /// should call this only on a change. Like the editor, a new scene style takes
    /// precedence when the scene's choice changes. An invalid choice has no effect.
    pub fn set_image_style(&mut self, choice: tp_scene::style::StyleChoice) -> Result<(), String> {
        self.asks.set_image_style(choice)
    }

    /// Another session asked for: the present one ends (its world saved, its link closed) and [`Game::init`] is called on the new one's
    /// world. A server is joined while the present session goes on ([`Self::joining`]), which ends only once it answered; what could not
    /// start is told by [`Game::on_refused`] or [`Game::start_failed`].
    pub fn play(&mut self, session: Session) {
        self.asks.play = Some(session);
    }
    /// The address of the server being joined, until it answers.
    pub fn joining(&self) -> Option<&str> {
        self.joining
    }
    /// The server being joined given up.
    pub fn stop_joining(&mut self) {
        self.asks.stop_joining = true;
    }
    /// The image's size, in the interface's points.
    pub fn screen(&self) -> [f32; 2] {
        self.screen
    }
    /// Where world point `p` is on the image (the interface's points), and how far ahead of the camera (m); `None`: behind it.
    pub fn project(&self, p: DVec3) -> Option<([f32; 2], f64)> {
        on_image(&self.camera, self.screen[0] as f64, self.screen[1] as f64, p).map(|(x, y, z)| ([x as f32, y as f32], z))
    }
    /// This player's Steam friends, those playing this game first, then those online ([`HostOptions::steam`], or a game hosted on Steam).
    pub fn steam_friends(&self) -> Result<Vec<SteamFriend>, String> {
        steam_friends()
    }
    /// The language the player chose in Steam for this game ([`steam_language`]).
    pub fn steam_language(&self) -> Option<String> {
        steam_language()
    }
    /// Steam friend `id` invited to the game hosted here.
    pub fn steam_invite(&self, id: u64) -> Result<(), String> {
        steam_invite(id)
    }
    /// [`Self::toast`], for so many seconds.
    pub fn toast_for(&mut self, message: impl Into<String>, seconds: f64) {
        self.asks.toast(message.into(), seconds);
    }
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
        self.asks.toast(message.into(), 4.0);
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
    /// During Game::init, request additional views of the newly loaded scene.
    /// The last request wins. Weights are passes, with a combined cap of 16.
    /// Finish near the first visible frame. No simulation or camera is advanced.
    pub fn prewarm_views(&mut self, views: &[(View, u32)]) {
        self.asks.warm_views = warm_views(views);
    }
    /// Save this frame before the interface, without ending the session. Last request wins.
    /// For visual tests, set `TP_FRAME_CAPTURE=1` before opening the window to read its
    /// image directly where supported. Readback can delay the next frame.
    pub fn capture_frame(&mut self, path: impl Into<PathBuf>) {
        self.asks.frame_path = Some(path.into());
    }
    /// Request capturing (`true`) or releasing (`false`) the mouse cursor (e.g. when opening/closing UI menus).
    pub fn set_cursor_captured(&mut self, captured: bool) {
        self.asks.capture = Some(captured);
    }
    /// The plants about `at` shaken, `reach` m around it, as hard as `strength` (0 to 1): their leaves swing a few times and are still after 0.7 s
    /// (a tree hit by an axe). The picture's alone, as the characters' partings: shown where `HostSettings::part_plants` is on.
    pub fn shake_plants(&mut self, at: DVec3, reach: f64, strength: f64) {
        self.asks.plant_shakes.push((at, reach, strength));
    }
    /// A light at `at` that goes out by itself within `seconds`, `color` its strength (over 1 for a bright one: an explosion's `[6.0, 3.6, 1.6]`),
    /// lighting `radius_m` about it at first. Eight at once at most, the last ones. The light grids do not know it: nothing is made again
    /// when it comes or goes, as for a lamp an object carries. This player's image alone has it.
    pub fn flash(&mut self, at: DVec3, color: [f32; 3], radius_m: f64, seconds: f64) {
        if at.is_finite() && color.iter().all(|c| c.is_finite()) && [radius_m, seconds].iter().all(|v| v.is_finite() && *v > 0.0) {
            self.asks.flashes.push((at, color, radius_m, seconds));
        }
    }
    /// A ring that bends the image as it grows from `at` to `radius_m` in 0.7 s, as hard as `strength` (a blast's: 0.045). Eight at once at
    /// most, the last ones. This player's image alone has it: a [`GameEvent::Blast`] sets off one of its own.
    pub fn shockwave(&mut self, at: DVec3, radius_m: f64, strength: f64) {
        if at.is_finite() && [radius_m, strength].iter().all(|v| v.is_finite() && *v > 0.0) {
            self.asks.waves.push((at, radius_m, strength));
        }
    }
    /// Override time of day (`Some(0.0..=24.0)`) or restore scene default (`None`).
    pub fn set_sun_hour(&mut self, hour: Option<f32>) {
        self.asks.sun_hour = Some(hour);
    }
    /// The objects this player's own eye does not see, by name (an actor's part: `player/Head`), though they keep their shadow and a mirror shows them:
    /// those alone, until told again (none: all seen). What a camera in a character's head asks for.
    pub fn hide_from_eye(&mut self, objects: impl IntoIterator<Item = String>) {
        self.asks.hidden = Some(objects.into_iter().collect());
    }
    /// The window over the whole of its screen, without borders, or back where it was and as large, once this frame is shown. Kept from a session to the next
    /// ([`Self::play`]). Nothing where an image is to be saved (`HostOptions::shot`).
    pub fn set_fullscreen(&mut self, on: bool) {
        self.asks.fullscreen = Some(on);
    }
    /// Whether the window is over the whole of its screen: as it is, not as last asked.
    pub fn fullscreen(&self) -> bool {
        self.fullscreen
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
    let mut host = Host { options, gpu: None, renderer: None, game: Some(Box::new(game)), opens: None, running: None, failed: None };
    event_loop.run_app(&mut host).map_err(|e| format!("event loop: {e}"))?;
    host.failed.map_or(Ok(()), Err)
}

struct Host {
    options: HostOptions,
    /// The window's and the game, between two sessions (a session running holds them).
    gpu: Option<Box<Gpu>>,
    renderer: Option<Box<VoxelRenderer>>,
    game: Option<Box<dyn Game>>,
    /// The session that opens, before it runs.
    opens: Option<opening::Opens>,
    running: Option<Box<Running>>,
    failed: Option<String>,
}

/// The window and the GPU, and the player's settings: kept from a session to the next.
struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// The fastest way its images may be shown ([`FrameSync::Fastest`]).
    fastest: wgpu::PresentMode,
    ctx: GpuContext,
    settings: HostSettings,
    shot: Option<(PathBuf, f64)>,
    shot_ui: bool,
    steam: bool,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

/// A session running: its world and what the host keeps between frames.
struct Running {
    gpu: Box<Gpu>,
    renderer: Box<VoxelRenderer>,
    world: Box<VoxelWorld>,
    sync: WorldSync,
    drawn: Drawn,
    partings: crate::partings::Partings,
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
    /// The hour one sees, gliding from each one told to the next.
    hour: crate::hour::SeenHour,
    /// The world's palette the renderer has (its version).
    palette_version: u64,
    name_tags: Option<String>,
    /// The keys down.
    down: Vec<KeyCode>,
    /// The server being joined while this session runs, and whether this one's was lost (told once).
    joining: Option<Joining>,
    lost: bool,
    captured: bool,
    looking: bool,
    /// A hook ran outside the steps (a key, a button): what it changed is drawn at the next frame.
    touched: bool,
    last: Instant,
    frames: crate::frames::Frames,
    shot: Option<(PathBuf, Instant)>,
    frames_out: FrameWriter,
    near_report: bool,
}

/// A single encoder bounds the pending work and drains on session close.
#[derive(Default)]
struct FrameWriter(Option<std::thread::JoinHandle<()>>);

impl Drop for FrameWriter {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
    }
}

impl FrameWriter {
    fn save(&mut self, target: &tp_render::OffscreenTarget, ctx: &GpuContext, path: PathBuf) {
        let mut pixels = match target.read_rgba8(ctx) {
            Ok(pixels) => pixels,
            Err(e) => {
                eprintln!("frame readback failed: {e}");
                return;
            }
        };
        let (w, h, format) = (target.width, target.height, target.format);
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
        self.0 = Some(std::thread::spawn(move || {
            if matches!(format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb) {
                for pixel in pixels.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            if let Err(e) = tp_render::context::write_png(&path, w, h, &pixels) {
                eprintln!("frame not saved: {e}");
            }
        }));
    }
}

/// A server being joined: on a thread of its own, its welcome waited for.
struct Joining {
    session: Session,
    address: String,
    thread: std::thread::JoinHandle<Result<tp_net::NetClient, String>>,
}

/// What comes after a frame.
enum After {
    Go,
    Close,
    /// Another session, its server already joined.
    Play(Session, Option<Box<tp_net::NetClient>>),
}

fn view_of(c: &Camera) -> View {
    View { eye: DVec3::from_array(c.eye), yaw: c.yaw, pitch: c.pitch }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        tp_render::programs::save(true);
    }
}

/// How the window's images are given to the screen.
fn shown_by(sync: FrameSync, fastest: wgpu::PresentMode) -> wgpu::PresentMode {
    match sync {
        FrameSync::Fastest => fastest,
        FrameSync::Screen => wgpu::PresentMode::AutoVsync,
    }
}

/// The renderer of a game, before its first scene.
fn renderer_of(ctx: &GpuContext, options: &HostOptions, format: wgpu::TextureFormat) -> Result<Box<VoxelRenderer>, String> {
    let mut renderer = Box::new(VoxelRenderer::new(ctx, options.shaders_dir.clone(), format).map_err(|e| format!("renderer: {e}"))?);
    // (the quality `tp-app` plays at, but for what the player chose)
    options.settings.video.apply(&mut renderer.options);
    renderer.options.warm_ms = 4000.0;
    renderer.options.near_crowns = true;
    renderer.options.default_fronds = true;
    renderer.options.frond_range = Some([50.0, 0.94]);
    renderer.options.frond_thin = Some([25.0, 48.0]);
    renderer.options.frond_fill = Some([2.0, 1.67]);
    renderer.options.crown_air = Some([48.0, 50.0]);
    renderer.options.default_sun_world = true;
    renderer.options.max_gen_nodes_per_frame = 768;
    renderer.tree_lod.coarse_ahead = 4.0;
    renderer.tree_lod.follow_asks = true;
    renderer.tree_lod.prefetch_regions = true;
    Ok(renderer)
}

/// The window as it opens.
fn window_of(o: &HostOptions) -> WindowAttributes {
    let (w, h) = o.size;
    // (one that only takes a picture leaves the keyboard to who has it)
    let window = Window::default_attributes().with_title(o.title.clone()).with_inner_size(PhysicalSize::new(w, h)).with_active(o.shot.is_none());
    if !o.fullscreen || o.shot.is_some() {
        return window;
    }
    // (on Windows it is shown, then put over the screen: hidden until then, else seen small for a moment)
    window.with_fullscreen(Some(Fullscreen::Borderless(None))).with_visible(!cfg!(windows))
}

impl Gpu {
    /// The interface drawn on `views`, over what they show (`load`). Its textures are brought up to date all the same with no view: they are told once.
    fn paint(&mut self, full: egui::FullOutput, views: &[&wgpu::TextureView], load: wgpu::LoadOp<wgpu::Color>) {
        self.egui_state.handle_platform_output(&self.window, full.platform_output);
        let pixels_per_point = self.window.scale_factor() as f32;
        let clipped = self.egui_ctx.tessellate(full.shapes, pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [self.config.width, self.config.height], pixels_per_point };
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tp-game-egui") });
        for (id, delta) in &full.textures_delta.set {
            self.egui_renderer.update_texture(&self.ctx.device, &self.ctx.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(&self.ctx.device, &self.ctx.queue, &mut enc, &clipped, &screen);
        for view in views {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tp-game-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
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
    }

    /// The window has another size.
    fn resized(&mut self, size: PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            (self.config.width, self.config.height) = (size.width, size.height);
            self.surface.configure(&self.ctx.device, &self.config);
        }
    }

    fn is_fullscreen(&self) -> bool {
        self.window.fullscreen().is_some()
    }

    fn set_fullscreen(&self, on: bool) {
        if self.shot.is_none() && on != self.is_fullscreen() {
            self.window.set_fullscreen(on.then_some(Fullscreen::Borderless(None)));
        }
    }

    /// The player's choices told to the renderer and to the window, those changed since the last frame with them.
    fn choose_video(&mut self, renderer: &mut VoxelRenderer) {
        self.settings.video.apply(&mut renderer.options);
        let mode = shown_by(self.settings.video.sync, self.fastest);
        if mode != self.config.present_mode {
            self.config.present_mode = mode;
            self.surface.configure(&self.ctx.device, &self.config);
        }
    }

    fn new(window: Arc<Window>, options: &HostOptions) -> Result<Box<Self>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(Arc::clone(&window)).map_err(|e| format!("surface: {e}"))?;
        let ctx = GpuContext::new_with_surface(instance, &surface).map_err(|e| format!("GPU: {e}"))?;
        if let Some(dir) = kept_dir() {
            tp_render::programs::keep(&ctx, &dir);
        }
        let size = window.inner_size();
        let caps = surface.get_capabilities(&ctx.adapter);
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let fastest = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::AutoVsync };
        let present_mode = shown_by(options.settings.video.sync, fastest);
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if std::env::var("TP_FRAME_CAPTURE").as_deref() == Ok("1") && caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let config = wgpu::SurfaceConfiguration {
            usage,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &config);
        if let Some(w) = stale_shaders(&options.shaders_dir) {
            eprintln!("{w}");
        }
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
        if options.steam {
            steam_start()?;
        }
        Ok(Box::new(Self {
            window,
            surface,
            config,
            fastest,
            ctx,
            settings: options.settings.clone(),
            shot: options.shot.clone(),
            shot_ui: options.shot_ui,
            steam: options.steam,
            egui_ctx,
            egui_state,
            egui_renderer,
        }))
    }

    /// The image's size in the interface's points.
    fn screen(&self) -> [f32; 2] {
        let ppp = self.window.scale_factor() as f32;
        [self.config.width as f32 / ppp, self.config.height as f32 / ppp]
    }

    /// Camera `c` with the player's field of view.
    fn seen(&self, c: &Camera) -> Camera {
        let mut c = *c;
        c.fov_deg = self.settings.fov_deg.clamp(20.0, 120.0) as f32;
        c
    }
}

impl Running {
    /// A session whose world is made, as it begins to run.
    fn of(gpu: Box<Gpu>, renderer: Box<VoxelRenderer>, game: Box<dyn Game>, made: opening::Made, options: &HostOptions) -> Box<Self> {
        let opening::Made { net, world, sync, camera, start, saver, asks } = made;
        let shot = gpu.shot.as_ref().map(|(p, s)| (p.clone(), Instant::now() + std::time::Duration::from_secs_f64(*s)));
        Box::new(Self {
            gpu,
            renderer,
            game,
            palette_version: world.palette.version(),
            world,
            sync,
            drawn: Drawn::default(),
            partings: Default::default(),
            camera,
            scenes_dir: options.scenes_dir.clone(),
            pump: EventPump::new(),
            asks,
            me: net.me(),
            net,
            players: Vec::new(),
            publics: HashMap::new(),
            kept: start.kept.clone(),
            start,
            saver,
            autosave_s: options.autosave_s.max(1.0),
            hour: Default::default(),
            name_tags: options.name_tags.clone(),
            down: Vec::new(),
            joining: None,
            lost: false,
            captured: false,
            looking: false,
            touched: false,
            last: Instant::now(),
            frames: crate::frames::Frames::new(),
            shot,
            frames_out: FrameWriter::default(),
            near_report: std::env::var("TP_NEAR_REPORT").as_deref() == Ok("1"),
        })
    }

    /// The game's hook `f` called with a context of this frame.
    fn call<R>(&mut self, alpha: f64, f: impl FnOnce(&mut dyn Game, &mut GameContext) -> R) -> R {
        let (screen, camera, fullscreen) = (self.gpu.screen(), self.gpu.seen(&self.camera), self.gpu.is_fullscreen());
        let mut cx = GameContext {
            world: &mut self.world,
            controls: self.gpu.settings.keys.controls(&self.down, self.camera.yaw, self.camera.pitch),
            view: view_of(&self.camera),
            alpha,
            scenes_dir: &self.scenes_dir,
            cursor_captured: self.captured,
            settings: &mut self.gpu.settings,
            drawn: self.drawn,
            camera,
            screen,
            fullscreen,
            joining: self.joining.as_ref().map(|j| j.address.as_str()),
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
        let ok = self.gpu.window.set_cursor_grab(grab).or_else(|_| self.gpu.window.set_cursor_grab(if on { CursorGrabMode::Confined } else { grab }));
        self.captured = on && ok.is_ok();
        self.gpu.window.set_cursor_visible(!self.captured);
    }

    /// A frame: the steps due, the world drawn as it is, the events, the camera, the image and the interface; what comes after it.
    fn frame(&mut self) -> After {
        if let After::Play(s, c) = self.joined() {
            return After::Play(s, c);
        }
        // (no more of them than the player wants: most of the wait slept, its end watched)
        if let Some(most) = self.gpu.settings.video.most_fps.filter(|f| *f >= 10.0) {
            let next = self.last + std::time::Duration::from_secs_f64(1.0 / f64::from(most));
            if let Some(left) = next.checked_duration_since(Instant::now()).and_then(|d| d.checked_sub(std::time::Duration::from_millis(2))) {
                std::thread::sleep(left);
            }
            while Instant::now() < next {
                std::hint::spin_loop();
            }
        }
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f64().clamp(1e-4, 0.1);
        self.frames.begin((now - self.last).as_secs_f64() * 1e3);
        self.last = now;
        self.world.focus = DVec3::from_array(self.camera.eye);
        // (the others: their frames before the steps, a state of the world after them)
        let mut lost = false;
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
                if let Some(line) = client.replies.drain(..).last().and_then(|(_, why)| self.game.notice(&Notice::ServerRefused(&why))) {
                    self.asks.toast(line, 4.0);
                }
                if let Some(line) = client.problem.as_ref().and_then(|p| self.game.notice(&Notice::Problem(p))) {
                    self.asks.toast(line, 2.0);
                }
                self.players.clone_from(&client.players);
                self.publics = client.publics.iter().map(|(k, v)| (*k, v.clone())).collect();
                lost = !client.is_open() && !self.asks.quit && !std::mem::replace(&mut self.lost, !client.is_open());
            }
            Net::Solo => {}
        }
        if lost {
            self.call(0.0, |g, cx| g.on_lost(cx));
        }
        if self.gpu.steam {
            if let Some(address) = steam_invited() {
                self.call(0.0, |g, cx| g.on_invited(cx, &address));
            }
        }
        self.frames.mark("net");
        let steps = self.world.pace.advance(dt);
        for i in 0..steps {
            if i + 1 == steps {
                self.sync.before_step(&self.world);
            }
            self.call(0.0, |g, cx| g.fixed_update(cx));
            if let Net::Host(server) = &mut self.net {
                server.before_step(&mut self.world);
            }
            self.frames.mark("w.before");
            let _ = self.world.step(FIXED_DT);
            self.frames.mark("w.step");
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
        self.frames.mark("w.after");
        let aspect = self.gpu.config.width as f64 / self.gpu.config.height.max(1) as f64;
        self.sync.water(&self.gpu.ctx, &mut self.renderer, &mut self.world, &self.camera, aspect);
        self.frames.mark("water");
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
        self.camera = self.gpu.seen(&self.camera);
        self.frames.mark("game");
        // (the palette grown: by the game's models, by a vehicle another player added, by its server's)
        let version = self.world.palette.version();
        if std::mem::take(&mut self.asks.palette_grew) || version != self.palette_version {
            self.palette_version = version;
            let started = self.frames.on().then(Instant::now);
            self.renderer.extend_palette(&self.gpu.ctx, &self.world.palette);
            if let Some(started) = started {
                self.frames.tell("palette", started.elapsed().as_secs_f64() * 1e3);
            }
        }
        // Always sync moving poses at sub-step `alpha` so animated characters, held tools, and
        // vehicles glide smoothly in lockstep with `CameraRig` at high refresh rates.
        let _ = std::mem::take(&mut self.touched);
        let world = &*self.world;
        if let Some(cells) = self.sync.appearance.update(world, |out| self.game.draw_cells(world, out)) {
            self.renderer.tree_lod.draw_terrain_cells(cells);
        }
        self.sync.draw_particles(&self.gpu.ctx, &mut self.renderer, |out| self.game.draw_particles(world, out));
        self.sync.draw_skins(|out| self.game.draw_skins(world, out));
        self.sync.objects_at(&mut self.world, &mut self.renderer, alpha);
        self.sync.terrain(&mut self.world, &mut self.renderer);
        self.renderer.options.time_of_day = self.hour.at(self.world.sun_hour, dt);
        (self.renderer.options.skins.on, self.renderer.options.skins.cloth) = (self.gpu.settings.skins, self.gpu.settings.cloth);
        self.gpu.choose_video(&mut self.renderer);
        if self.asks.apply_image_style(&mut self.renderer.options.style) {
            // Do not blend the previous style into this one. Keep the eye's exposure.
            self.renderer.post.prev_cam.valid = false;
        }
        self.renderer.options.clear_plants = self.gpu.settings.clear_plants;
        self.renderer.options.part_plants = self.gpu.settings.part_plants;
        self.renderer.options.lean_plants = self.gpu.settings.lean_plants;
        for (at, reach, strength) in std::mem::take(&mut self.asks.plant_shakes) {
            self.partings.shake(at, reach, strength);
        }
        self.asks.light_up(&mut self.renderer, self.world.time_s);
        if self.gpu.settings.part_plants {
            self.renderer.set_partings(self.partings.of(&self.world, dt));
        }
        if let Some(objects) = self.asks.hidden.take() {
            self.renderer.hide_from_view(objects);
        }
        let mut shakes = std::mem::take(&mut self.asks.shakes);
        let shaken = crate::shake_camera(&self.camera, &mut shakes);
        self.asks.shakes = shakes;

        self.frames.mark("sync");
        let output = match self.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.gpu.surface.configure(&self.gpu.ctx.device, &self.gpu.config);
                return After::Go;
            }
            _ => return After::Go,
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (w, h) = (self.gpu.config.width, self.gpu.config.height);
        let time = self.world.time_s as f32;
        self.frames.mark("acquire");
        let stats = self.renderer.render_frame(&self.gpu.ctx, &shaken, &view, w, h, time);
        self.frames.mark("render");
        if let Ok(stats) = &stats {
            self.drawn.note(dt * 1e3, stats);
            self.frames.drawn(stats, &self.renderer.tree_lod.step_parts);
            self.frames.tell("making", self.renderer.tree_lod.terrain.as_ref().filter(|_| stats.generated_nodes > 0).map_or(0.0, |t| t.gpu_gen.card_ms));
            self.frames.tell("most", self.renderer.tree_lod.most_parents.min(999) as f64);
            self.frames.tell("queue", self.renderer.tree_lod.coarse_left() as f64);
            // (the bricks still square, whose smooth surface is to be fitted)
            self.frames.tell("square", self.renderer.tree_lod.surface_rows.len() as f64);
            self.frames.tell("contact", self.renderer.tree_lod.contact_waits() as f64);
            // (what the card's allocator holds and has asked for, MB, once a second: a report walks its blocks)
            if self.frames.on() && stats.frame % 60 == 0 {
                if let Some(r) = self.gpu.ctx.device.generate_allocator_report() {
                    self.frames.tell("card.held", (r.total_allocated_bytes >> 20) as f64);
                    self.frames.tell("card.asked", (r.total_reserved_bytes >> 20) as f64);
                    // (`TP_HEAP_BIG`: its largest buffers and textures by name, every ten seconds)
                    if stats.frame % 600 == 0 && std::env::var_os("TP_HEAP_BIG").is_some() {
                        let mut by: std::collections::BTreeMap<String, (u64, usize)> = std::collections::BTreeMap::new();
                        for a in &r.allocations {
                            let e = by.entry(a.name.clone()).or_default();
                            (e.0, e.1) = (e.0 + a.size, e.1 + 1);
                        }
                        let mut by: Vec<_> = by.into_iter().collect();
                        by.sort_by_key(|(_, (s, _))| std::cmp::Reverse(*s));
                        let top: Vec<String> = by.iter().take(14).map(|(n, (s, k))| format!("{n} {} MB in {k}", s >> 20)).collect();
                        eprintln!("card at frame {}: {} MB held, {} MB asked in {} blocks; {}", stats.frame, r.total_allocated_bytes >> 20, r.total_reserved_bytes >> 20, r.blocks.len(), top.join("; "));
                    }
                }
            }
            self.frames.tell("fine", self.renderer.tree_lod.fine_parents.min(999) as f64);
            // (what nodes were put off for this frame, the regions of plants to place, the rows the atlas has left)
            let ([places, designs, others, tiles], regions, cleared) = self.renderer.tree_lod.take_waits();
            for (n, v) in [("wait.places", places), ("wait.designs", designs + others), ("wait.tiles", tiles), ("regions", regions as u64), ("regions.cleared", cleared)] {
                self.frames.tell(n, v as f64);
            }
            // (why it made fewer than it may, and how many fewer)
            if let Some((why, fewer)) = self.renderer.tree_lod.take_short() {
                self.frames.tell(&format!("short.{why}"), fewer as f64);
            }
            self.frames.tell("room", self.renderer.tree_lod.rows_room.min(999_999) as f64);
            // (the tables made again to grow, those of the loading in the first image)
            for (name, holds) in self.renderer.tree_lod.take_grown() {
                self.frames.tell(&format!("grew.{name}"), holds as f64);
            }
            for (n, v) in [("x", shaken.eye[0]), ("y", shaken.eye[1]), ("z", shaken.eye[2]), ("yaw", shaken.yaw), ("pitch", shaken.pitch)] {
                self.frames.tell(n, v);
            }
            if self.frames.on() && stats.frame % 15 == 0 {
                let frames = &mut self.frames;
                self.renderer.report_video_memory(|name, value| frames.tell(name, value));
            }
            if self.near_report && self.frames.on() && (stats.frame % 15 == 0 || self.asks.frame_path.is_some()) {
                let started = Instant::now();
                let tan_x = shaken.tan_half_fov() as f64 * w as f64 / h as f64;
                let frames = &mut self.frames;
                self.renderer.tree_lod.report_near(&self.renderer.atlas, shaken.yaw, tan_x, |name, v| frames.tell(name, v));
                self.frames.tell("near.ms", started.elapsed().as_secs_f64() * 1e3);
            }
        }
        if let Some(path) = self.asks.frame_path.take() {
            let direct = self.gpu.config.usage.contains(wgpu::TextureUsages::COPY_SRC);
            let target = if direct {
                tp_render::OffscreenTarget {
                    width: w,
                    height: h,
                    format: self.gpu.config.format,
                    texture: output.texture.clone(),
                    view: view.clone(),
                }
            } else {
                let target = tp_render::OffscreenTarget::with_format(&self.gpu.ctx.device, w, h, self.gpu.config.format);
                let _ = self.renderer.render_frame(&self.gpu.ctx, &shaken, &target.view, w, h, time);
                target
            };
            self.frames_out.save(&target, &self.gpu.ctx, path);
            self.frames.tell("capture", 1.0);
            self.frames.tell("capture.direct", f64::from(u8::from(direct)));
            self.frames.mark("capture.ms");
        }
        // (the shot: the same frame drawn again offscreen, the interface over it with `shot_ui`)
        let shot = self.shot.take_if(|(_, at)| Instant::now() >= *at).map(|(path, _)| {
            let target = tp_render::OffscreenTarget::with_format(&self.gpu.ctx.device, w, h, self.gpu.config.format);
            let _ = self.renderer.render_frame(&self.gpu.ctx, &shaken, &target.view, w, h, time);
            (target, path)
        });

        // (the game's interface, the toast over it)
        let gpu = &mut *self.gpu;
        let raw = gpu.egui_state.take_egui_input(&gpu.window);
        let egui_ctx = self.gpu.egui_ctx.clone();
        let mut asks = std::mem::take(&mut self.asks);
        let status = self.net_status();
        let tags = self.name_tags_now(&shaken);
        let ppp = self.gpu.window.scale_factor() as f32;
        let (screen, fullscreen) = (self.gpu.screen(), self.gpu.is_fullscreen());
        let full = {
            let mut cx = GameContext {
                world: &mut self.world,
                controls: self.gpu.settings.keys.controls(&self.down, self.camera.yaw, self.camera.pitch),
                view: view_of(&self.camera),
                alpha,
                scenes_dir: &self.scenes_dir,
                cursor_captured: self.captured,
                settings: &mut self.gpu.settings,
            drawn: self.drawn,
                camera: shaken,
                screen,
                fullscreen,
                joining: self.joining.as_ref().map(|j| j.address.as_str()),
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
        let over = shot.as_ref().filter(|_| self.gpu.shot_ui).map(|(target, _)| &target.view);
        let views: Vec<&wgpu::TextureView> = std::iter::once(&view).chain(over).collect();
        self.gpu.paint(full, &views, wgpu::LoadOp::Load);
        self.frames.mark("ui");
        output.present();
        self.frames.mark("present");
        tp_render::programs::tend();
        if let Some((target, path)) = &shot {
            match target.save_png(&self.gpu.ctx, path) {
                Ok(()) => println!("frame saved to {}", path.display()),
                Err(e) => eprintln!("frame not saved: {e}"),
            }
        }
        if shot.is_some() || self.asks.quit {
            return After::Close;
        }
        if let Some(on) = self.asks.fullscreen.take() {
            self.gpu.set_fullscreen(on);
        }
        if std::mem::take(&mut self.asks.stop_joining) {
            self.joining = None;
        }
        match self.asks.play.take() {
            None => After::Go,
            // (a server: joined on a thread, this session going on until it answers)
            Some(session) => match session.net.clone() {
                NetMode::Join { address, nickname } => {
                    let to = address.clone();
                    let thread = std::thread::spawn(move || join(&to, &nickname));
                    self.joining = Some(Joining { session, address, thread });
                    After::Go
                }
                _ => After::Play(session, None),
            },
        }
    }

    /// The server being joined, once it answered: its session, or the game told why not.
    fn joined(&mut self) -> After {
        let Some(j) = self.joining.take_if(|j| j.thread.is_finished()) else { return After::Go };
        let why = match j.thread.join() {
            Ok(Ok(client)) => return After::Play(j.session, Some(Box::new(client))),
            Ok(Err(why)) => why,
            Err(_) => "the connection failed".into(),
        };
        self.call(0.0, |g, cx| g.on_refused(cx, &why));
        After::Go
    }
}

impl Running {
    /// The world written in its save, with this player's place (the character `name_tags` names) and what its game keeps.
    fn save(&mut self) {
        let Some(saver) = self.saver.as_mut() else { return };
        self.world.finish_cuts();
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
        if let Some(e) = saver.save(&self.world, &players, &theirs).err().or_else(|| saver.trouble.take()) {
            if let Some(line) = self.game.notice(&Notice::NotSaved(&e.to_string())) {
                self.asks.toast(line, 8.0);
            }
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
            // (one that could not be written: all of the world, once more)
            if self.saver.as_mut().is_some_and(|s| s.flush().is_err()) {
                self.save();
            }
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
        let (w, h) = (self.gpu.config.width as f64, self.gpu.config.height as f64);
        let mut out = Vec::new();
        for (handle, name) in &self.players {
            if *handle == self.me {
                continue;
            }
            let id = format!("{base}__{handle}");
            let Some(a) = self.world.model_actors.list.iter().find(|a| a.id == id) else { continue };
            let height = a.capsule.map_or(1.7, |k| k[0]);
            let Some((x, y, z)) = on_image(c, w, h, DVec3::from_array(a.p) + DVec3::Y * (height + 0.35)) else { continue };
            if !(0.3..=120.0).contains(&z) || (x / w - 0.5).abs() > 0.55 || (y / h - 0.5).abs() > 0.55 {
                continue;
            }
            let fade = (1.0 - (z - 40.0).max(0.0) / 80.0).clamp(0.25, 1.0) as f32;
            out.push((x as f32, y as f32, name.clone(), fade));
        }
        out
    }

    /// The line the host shows of the game's link (`None` alone), in the game's words.
    fn net_status(&self) -> Option<String> {
        let players = &self.players[..];
        self.game.net_line(&match &self.net {
            Net::Solo => return None,
            Net::Host(s) => NetLine { hosting: true, players, ping_ms: 0.0, bytes: s.stats.bytes },
            Net::Join(c) => NetLine { hosting: false, players, ping_ms: c.stats.rtt_ms, bytes: c.stats.bytes_in },
        })
    }
}

/// The characters' models named added to `world`, each read from the first of `dirs` that has it.
fn add_models(world: &mut VoxelWorld, models: &[String], dirs: &[PathBuf]) {
    let dirs: Vec<FsAssetSource> = dirs.iter().map(FsAssetSource::new).collect();
    let sources: Vec<&dyn tp_scene::AssetSource> = dirs.iter().map(|d| d as &dyn tp_scene::AssetSource).collect();
    tp_sdk::game::characters::add_models(world, models, &sources);
}

/// Where what can be made again is kept from a launch to the next, for every game of the engine.
fn kept_dir() -> Option<PathBuf> {
    let home = |k: &str, rest: &str| std::env::var_os(k).map(|d| PathBuf::from(d).join(rest));
    home("LOCALAPPDATA", "toopetit/programs").or_else(|| home("XDG_CACHE_HOME", "toopetit/programs")).or_else(|| home("HOME", ".cache/toopetit/programs"))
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

/// A Steam friend, as a list to invite from shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteamFriend {
    pub id: u64,
    pub name: String,
    pub online: bool,
    /// Playing this very game now.
    pub playing: bool,
}

#[cfg(feature = "steam")]
mod steam {
    use super::SteamFriend;

    pub fn steam_start() -> Result<(), String> {
        tp_net::steam::start(None)
    }
    pub fn steam_friends() -> Result<Vec<SteamFriend>, String> {
        Ok(tp_net::steam::friends()?.into_iter().map(|f| SteamFriend { id: f.id, name: f.name, online: f.online, playing: f.playing }).collect())
    }
    pub fn steam_invite(id: u64) -> Result<(), String> {
        tp_net::steam::invite(id)
    }
    pub fn steam_invited() -> Option<String> {
        tp_net::steam::invited()
    }
    pub fn steam_language() -> Option<String> {
        tp_net::steam::game_language()
    }
}

#[cfg(not(feature = "steam"))]
mod steam {
    use super::SteamFriend;

    const WITHOUT: &str = "built without Steam (the `steam` feature)";

    pub fn steam_start() -> Result<(), String> {
        Err(WITHOUT.into())
    }
    pub fn steam_friends() -> Result<Vec<SteamFriend>, String> {
        Err(WITHOUT.into())
    }
    pub fn steam_invite(_id: u64) -> Result<(), String> {
        Err(WITHOUT.into())
    }
    pub fn steam_invited() -> Option<String> {
        None
    }
    pub fn steam_language() -> Option<String> {
        None
    }
}
use steam::{steam_friends, steam_invite, steam_invited, steam_start};

/// The language the player chose in Steam for this game, Steam's own code (`"english"`, `"french"`, `"schinese"`…: each game maps it to its
/// own); `None` without Steam running, or a game built without the `steam` feature. Never fails; may be asked before [`run`] (it opens Steam's
/// client, which the game's networking takes after: `tp_net::steam::game_language`).
pub fn steam_language() -> Option<String> {
    steam::steam_language()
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

/// How many sessions are tried one after the other before the game closes (each the answer of [`Game::start_failed`] to the last).
const STARTS_MOST: usize = 4;

impl Host {
    /// What is played from now on.
    fn take(&mut self, s: Session) {
        (self.options.scene, self.options.net, self.options.save) = (s.scene, s.net, s.save);
    }
}

impl ApplicationHandler for Host {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() || self.gpu.is_some() {
            return;
        }
        let window = match event_loop.create_window(window_of(&self.options)) {
            Ok(w) => {
                w.set_visible(true);
                Arc::new(w)
            }
            Err(e) => {
                self.failed = Some(format!("window: {e}"));
                return event_loop.exit();
            }
        };
        match Gpu::new(window, &self.options) {
            Ok(gpu) => self.gpu = Some(gpu),
            Err(e) => {
                self.failed = Some(e);
                return event_loop.exit();
            }
        }
        self.open(None);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(r) = self.running.as_mut() else { return self.event_while_opening(event) };
        let resp = r.gpu.egui_state.on_window_event(&r.gpu.window, &event);
        match event {
            WindowEvent::CloseRequested => {
                r.close();
                event_loop.exit();
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                r.gpu.resized(size);
                // (a cursor held stays where it was held: out of a window that is no more over the whole screen, the next click went to another's)
                if r.captured {
                    r.capture(false);
                    let _ = r.gpu.window.set_cursor_position(PhysicalPosition::new(size.width / 2, size.height / 2));
                    r.capture(true);
                }
            }
            WindowEvent::RedrawRequested => match r.frame() {
                After::Go => {}
                After::Close => {
                    r.close();
                    event_loop.exit();
                }
                // (this session ended as a game closing: saved, its link closed; its world freed on a thread of its own)
                After::Play(session, client) => {
                    r.close();
                    r.capture(false);
                    let Some(r) = self.running.take() else { return };
                    let Running { gpu, renderer, game, world, .. } = *r;
                    tp_render::drop_later(world);
                    (self.gpu, self.renderer, self.game) = (Some(gpu), Some(renderer), Some(game));
                    self.take(session);
                    self.open(client);
                }
            },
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
                if pressed && r.captured && r.gpu.settings.keys.release.contains(&code) {
                    r.capture(false);
                }
                r.down.retain(|&k| k != code);
                if pressed {
                    r.down.push(code);
                }
                if !key.repeat {
                    let alpha = (r.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
                    r.call(alpha, |g, cx| g.on_key(cx, code, pressed));
                    r.touched = true;
                }
            }
            WindowEvent::Focused(false) => {
                r.down.clear();
                r.capture(false);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(r) = self.running.as_mut() else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if r.captured || r.looking {
                let (turn, down) = (r.gpu.settings.mouse, if r.gpu.settings.invert_y { -1.0 } else { 1.0 });
                r.camera.yaw += dx * turn;
                r.camera.pitch = (r.camera.pitch - dy * turn * down).clamp(-1.54, 1.54);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // (from here and not as it is asked to draw itself: a window hidden or put down never is)
        if !self.tend_opening() {
            event_loop.exit();
        }
        if let Some(r) = self.running.as_ref() {
            r.gpu.window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Over the whole screen from its first image where the game asks for it; a window of the size asked for where an image is to be saved.
    #[test]
    fn a_window_opens_as_asked() {
        let mut o = HostOptions::new("a game", "lab", "scenes");
        assert!(window_of(&o).fullscreen.is_none() && window_of(&o).visible);
        o.fullscreen = true;
        assert_eq!(window_of(&o).fullscreen, Some(Fullscreen::Borderless(None)));
        assert_eq!(window_of(&o).inner_size, Some(PhysicalSize::new(1280, 720).into()), "what it has once it leaves the screen");
        o.shot = Some((PathBuf::from("shot.png"), 8.0));
        assert!(window_of(&o).fullscreen.is_none() && window_of(&o).visible && !window_of(&o).active);
    }

    #[test]
    fn prewarm_views_reject_invalid_eyes_and_cap_the_whole_path() {
        let v = View { eye: DVec3::ZERO, yaw: 0.0, pitch: 0.0 };
        let invalid = View { eye: DVec3::NAN, ..v };
        let next = View { eye: DVec3::X, ..v };
        let views = warm_views(&[(invalid, 12), (v, 0), (v, 3), (next, u32::MAX), (v, 1)]);
        assert_eq!(views, [(v, 3), (next, 13)]);
        assert!(warm_views(&[]).is_empty());
    }

    #[test]
    fn image_style_changes_only_on_a_valid_request() {
        use tp_scene::style::{STYLE_PRESET_NAMES, StyleChoice, StyleOverride, neutral_style, resolve_style};

        let mut asks = Asks::default();
        let mut style = resolve_style(Some(&StyleChoice::Preset("painting".into())));
        assert!(!asks.apply_image_style(&mut style));
        assert_eq!(style.paint, 1.0);
        for name in STYLE_PRESET_NAMES {
            let choice = StyleChoice::Preset(name.into());
            asks.set_image_style(choice.clone()).unwrap();
            assert!(asks.set_image_style(StyleChoice::Preset("unknown".into())).is_err());
            assert!(asks.apply_image_style(&mut style));
            assert_eq!(style, resolve_style(Some(&choice)));
            asks.set_image_style(choice).unwrap();
            assert!(!asks.apply_image_style(&mut style));
        }
        let toon = StyleOverride { cel: Some(1.0), ..Default::default() };
        asks.set_image_style(StyleChoice::Fields(Box::new(toon))).unwrap();
        assert!(asks.apply_image_style(&mut style));
        assert_eq!((style.cel, style.outline, style.pixel_size, style.paint), (1.0, 0.0, 0, 0.0));
        asks.set_image_style(StyleChoice::Preset("none".into())).unwrap();
        assert!(asks.apply_image_style(&mut style));
        assert_eq!(style, neutral_style());
    }

    #[test]
    fn keys_are_the_games_to_choose() {
        let mut keys = Keys::default();
        let c = keys.controls(&[KeyCode::KeyW, KeyCode::ArrowUp, KeyCode::Space], 1.0, 0.5);
        assert_eq!((c.forward, c.right, c.jump, c.crouch, c.yaw, c.pitch), (1.0, 0.0, true, false, 1.0, 0.5));
        // (one of two keys of a control let go: still held; both ways at once: neither)
        assert_eq!(keys.controls(&[KeyCode::ArrowUp], 0.0, 0.0).forward, 1.0);
        assert_eq!(keys.controls(&[KeyCode::KeyW, KeyCode::KeyS], 0.0, 0.0).forward, 0.0);
        (keys.jump, keys.crouch) = (vec![KeyCode::KeyQ], Vec::new());
        let c = keys.controls(&[KeyCode::Space, KeyCode::KeyC, KeyCode::KeyQ], 0.0, 0.0);
        assert!(c.jump && !c.crouch && !keys.controls(&[KeyCode::Space], 0.0, 0.0).jump);
    }

    #[test]
    fn a_point_of_the_world_is_found_on_the_image() {
        let c = Camera { eye: [10.0, 2.0, 5.0], yaw: 0.0, pitch: 0.0, fov_deg: 90.0, ..Camera::look_at([0.0; 3], [0.0, 0.0, -1.0], 90.0) };
        // (it looks along −z: the middle; at 45° up, the top edge; 1 m right at 2 m, a quarter of the height from the middle)
        let at = |x: f64, y: f64, z: f64| on_image(&c, 1600.0, 900.0, DVec3::new(x, y, z));
        let near = |a: Option<(f64, f64, f64)>, b: (f64, f64, f64)| a.is_some_and(|a| (a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs() < 1e-6);
        assert!(near(at(10.0, 2.0, 0.0), (800.0, 450.0, 5.0)));
        assert!(near(at(10.0, 5.0, 2.0), (800.0, 0.0, 3.0)));
        assert!(near(at(11.0, 2.0, 3.0), (1025.0, 450.0, 2.0)));
        assert!(at(10.0, 2.0, 6.0).is_none(), "behind");
    }

    #[test]
    fn the_hosts_words_in_english() {
        let players = [(0, "Ann".to_string()), (1, "Bob".to_string())];
        let line = NetLine { hosting: true, players: &players, ping_ms: 0.0, bytes: 2048 };
        assert_eq!(line.to_string(), "hosting · 2 players: Ann, Bob · 2 KB sent");
        assert_eq!(Notice::ServerGone.to_string(), "The server closed the connection");
    }

    #[test]
    fn a_game_sets_off_lights_and_waves_of_its_own() {
        let Some(ctx) = GpuContext::for_tests() else { return };
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut loaded = tp_scene::load_scene("test-shore", &tp_scene::FsAssetSource::new(dir)).unwrap();
        // (a wall alone, at night)
        (loaded.description.water, loaded.description.terrain) = (None, None);
        loaded.description.objects.clear();
        let (w, h) = (160, 90);
        let target = tp_render::OffscreenTarget::new(&ctx.device, w, h);
        let mut renderer = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).unwrap();
        renderer.options.post.aa_mode = tp_render::AaMode::None;
        renderer.options.time_of_day = Some(0.0);
        renderer.load_scene(&ctx, &loaded).unwrap();
        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        let camera = Camera { eye: [0.0, 60.0, 0.0], yaw: 0.0, pitch: 0.0, fov_deg: 60.0 };
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &camera, 16.0 / 9.0);
        let material = world.palette.material_index("stone").unwrap();
        world.apply_command(tp_world::Command::AddBlock { name: "wall".into(), origin: DVec3::new(-3.0, 57.0, -4.0), rotation: glam::DQuat::IDENTITY, dims_cm: [600, 600, 20], material, mode: tp_world::Mode::Static, undo: tp_world::UndoMode::None });
        let (mut asks, mut settings, start, publics) = (Asks::default(), HostSettings::default(), Start::default(), HashMap::new());
        let mut cx = GameContext {
            world: &mut world,
            controls: Controls::default(),
            view: view_of(&camera),
            alpha: 1.0,
            scenes_dir: dir,
            cursor_captured: false,
            settings: &mut settings,
            drawn: Drawn::default(),
            camera,
            screen: [w as f32, h as f32],
            joining: None,
            asks: &mut asks,
            players: &[],
            me: 0,
            publics: &publics,
            fullscreen: false,
            start: &start,
        };
        let at = DVec3::new(0.0, 60.0, -3.0);
        cx.flash(at, [6.0, 3.6, 1.6], 6.0, 0.4);
        cx.shockwave(at, 5.0, 0.045);
        // (nothing of what is no light, no wave)
        cx.flash(at, [f32::NAN; 3], 6.0, 0.4);
        cx.flash(at, [1.0; 3], 0.0, 0.4);
        cx.shockwave(DVec3::NAN, 5.0, 0.045);
        assert_eq!((asks.flashes.len(), asks.waves.len()), (1, 1));
        let mut lit = |renderer: &mut VoxelRenderer, time: f32| {
            for _ in 0..6 {
                sync.objects(&mut world, renderer);
                renderer.render_frame(&ctx, &camera, &target.view, w, h, time).unwrap();
            }
            target.read_rgba8(&ctx).unwrap().chunks_exact(4).map(|p| p[0] as f64).sum::<f64>() / f64::from(w * h)
        };
        let before = lit(&mut renderer, 10.0);
        asks.light_up(&mut renderer, 10.0);
        assert!(asks.flashes.is_empty() && asks.waves.is_empty(), "set off once");
        assert_eq!(renderer.post.shockwaves.len(), 1);
        let (with, after) = (lit(&mut renderer, 10.05), lit(&mut renderer, 10.9));
        eprintln!("the wall's red: {before:.1} before, {with:.1} with the light, {after:.1} after");
        assert!(with > before + 20.0 && after < before + 5.0);
        // (one set off in a world left since, whose time was later)
        asks.flashes.push((at, [6.0; 3], 6.0, 0.4));
        asks.light_up(&mut renderer, 500.0);
        assert!(lit(&mut renderer, 1.0) < before + 5.0);
    }
}
