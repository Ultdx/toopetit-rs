//! The exploration demo (the oracle's `demo-game-toopetitcraft`, its first steps), built on the game host (`tp-game`) and the game SDK
//! (`tp_sdk::game`) alone:
//! - a scene, its player a character of the scene's models (Erika in the demo's scene), else the humanoid of the Actor tool, walked in
//!   the third or first person (V); without one, a free camera;
//! - its vehicles got into (E: its driver rides on its seat) and out of, and driven; a tank's gun fired with the left button;
//! - the tools of a hotbar (1 to 8: dig, build, blast, shoot, slice, fire, water, torch) used with the left button: Build lays 20 cm
//!   blocks into a construction of the player's own; the dig's and the blast's size (- and =); undo (Z), redo (Y);
//! - a torch carried in the hand (T), a loose body grabbed (G) and thrown (the left button), crouching (C);
//! - the weather ([ and ]), its lightning's thunder told on the HUD.
//!
//! `exploration-demo [--scene=<id>] [--scenes-dir=<folder>] [--shot=<png> [--shot-after=<s>]]`: the demo's own scene when the oracle's
//! demo folder is there, else `test-landscape` of the oracle's scenes.

use std::path::{Path, PathBuf};

use glam::DVec3;
use tp_game::{Game, GameContext, HostOptions, KeyCode, MouseButton, run};
use tp_scene::FsAssetSource;
use tp_scene::models::read_scene_model;
use tp_sdk::game::camera::{CameraRig, ViewMode};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::construction::Construction;
use tp_sdk::game::events::GameEvent;
use tp_sdk::game::grab::{Grab, grab};
use tp_sdk::game::held::{HeldTool, hold_torch};
use tp_sdk::game::torches::TorchLook;
use tp_sdk::game::input::View;
use tp_sdk::game::tools::{Aim, Hotbar, Tool, ToolOutcome, redo, undo, use_tool};
use tp_sdk::game::turret::Turret;
use tp_sdk::game::vehicle::{Pilot, VehicleKind, nearest_vehicle};
use tp_sdk::game::weather::{PRESETS, set_weather};
use tp_world::ACTOR_TOOL_MODELS;

/// The player's character's id.
const PLAYER: &str = "player";

#[derive(Default)]
struct Demo {
    player: Option<CharacterController>,
    pilot: Option<Pilot>,
    rig: CameraRig,
    hotbar: Hotbar,
    weather: usize,
    seed: u32,
    /// The thunders coming (seconds left, how far the flash was).
    thunder: Vec<(f64, f64)>,
    /// The free camera's place when there is no character.
    free: Option<View>,
    /// The torch in the hand, the body held, the player's construction.
    torch: Option<HeldTool>,
    held: Option<Grab>,
    construction: Option<Construction>,
    /// The gun of the tank driven (made at its first shot).
    gun: Option<Turret>,
}

/// A block of the Build tool (m), and the speed a body is thrown at (m/s).
const BLOCK: f64 = 0.2;
const THROW: f64 = 8.0;

impl Demo {
    /// The character's model: the first of the scene's own the Actor tool knows (Erika), else the Actor tool's read from the folder.
    /// Then the same read from the engine's scenes (`scenes/` at the workspace's root): `test-models`' humanoid without Mixamo's files.
    fn model(cx: &mut GameContext) -> Option<(&'static str, &'static str)> {
        if let Some(&(m, clip, _)) = ACTOR_TOOL_MODELS.iter().find(|(m, ..)| cx.world.knows_model(m)) {
            return Some((m, clip));
        }
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
        for dir in [cx.scenes_dir, engine.as_path()] {
            let source = FsAssetSource::new(dir);
            for &(m, clip, scene) in ACTOR_TOOL_MODELS {
                if let Ok(Some(added)) = read_scene_model(scene, m, &source) {
                    if matches!(cx.world.add_model(&added), Ok(true)) {
                        cx.palette_grew();
                    }
                    return Some((m, clip));
                }
            }
        }
        None
    }

    /// The aim along the view, `reach` m (a character's leaves from over its shoulder: past its own head).
    fn aim(&self, cx: &GameContext, reach: f64) -> Aim {
        let (from, dir) = (cx.view.eye, cx.view.forward());
        let from = from + dir * if self.player.is_some() && self.rig.mode == ViewMode::ThirdPerson { self.rig.distance } else { 0.0 };
        Aim { from, dir, reach }
    }

    /// The tool held used along the view (8 m for what is built or put down, 60 m for blasts and shots).
    fn use_held(&mut self, cx: &mut GameContext) {
        let Some(tool) = self.hotbar.tool().cloned() else { return };
        let reach = match tool {
            Tool::Explode { .. } | Tool::Shoot { .. } => 60.0,
            _ => 8.0,
        };
        let aim = self.aim(cx, reach);
        // (Build: a block into the player's construction, made where the first one goes)
        if let Tool::Build { material, .. } = &tool {
            if self.construction.as_ref().is_none_or(|k| cx.world.reach(aim.from, aim.dir, aim.reach).is_some_and(|h| !k.holds(h.point))) {
                let Some(h) = cx.world.reach(aim.from, aim.dir, aim.reach) else { return };
                match Construction::new(cx.world, None, h.point, material) {
                    Ok(k) => self.construction = Some(k),
                    Err(why) => return cx.toast(why),
                }
            }
            if let Some(k) = &self.construction {
                if let Err(why) = k.place_block(cx.world, &aim, BLOCK, material) {
                    cx.toast(why);
                }
            }
            return;
        }
        self.seed = self.seed.wrapping_add(1);
        match use_tool(cx.world, &tool, &aim, self.seed) {
            ToolOutcome::Blast(e) => cx.event(e),
            ToolOutcome::Refused(why) => cx.toast(why),
            ToolOutcome::Sliced(n) => cx.toast(format!("Sliced into {n} pieces")),
            _ => {}
        }
    }

    /// The left button while driving a tank: its gun fired where the view looks.
    fn fire_gun(&mut self, cx: &mut GameContext) {
        let Some(p) = self.pilot.as_ref().filter(|p| p.vehicle.kind == VehicleKind::Tracks) else { return };
        if self.gun.as_ref().is_none_or(|g| g.vehicle != p.vehicle.object) {
            self.gun = Turret::on(cx.world, p.vehicle.object);
        }
        let Some(gun) = self.gun.as_mut() else { return };
        let aim = Aim { from: cx.view.eye, dir: cx.view.forward(), reach: gun.range };
        self.seed = self.seed.wrapping_add(1);
        match gun.fire(cx.world, &aim, self.seed) {
            Ok(shot) => cx.event(shot.blast),
            Err(why) => cx.toast(why),
        }
    }

    /// E: out of the vehicle (the character back beside it), or into the nearest one.
    fn toggle_vehicle(&mut self, cx: &mut GameContext) {
        if let Some(p) = self.pilot.take() {
            let name = p.vehicle.name.clone();
            let out = p.leave(cx.world);
            if self.player.is_some() && character_state(cx.world, PLAYER).is_some() {
                self.player = Some(CharacterController::new(PLAYER));
            } else if let Some(at) = out {
                self.free = Some(View { eye: at + DVec3::Y * 1.6, ..cx.view });
            }
            return cx.toast(format!("Out of {name}"));
        }
        let from = character_state(cx.world, PLAYER).map_or(cx.view.eye, |s| s.feet + DVec3::Y);
        let Some(v) = nearest_vehicle(cx.world, from, if self.player.is_some() { 3.5 } else { 8.0 }) else {
            return cx.toast("No vehicle near");
        };
        let rider = self.player.as_ref().map(|_| PLAYER);
        match Pilot::enter(cx.world, v, rider) {
            Ok(p) => {
                cx.toast(format!("Driving {} (E gets out)", p.vehicle.name));
                self.pilot = Some(p);
            }
            Err(why) => cx.toast(why),
        }
    }
}

impl Game for Demo {
    fn init(&mut self, cx: &mut GameContext) {
        let ahead = DVec3::new(cx.view.forward().x, 0.0, cx.view.forward().z).normalize_or_zero() * 3.0;
        let feet = cx.world.find_spawn(cx.view.eye.x + ahead.x, cx.view.eye.z + ahead.z, 0.04);
        match Self::model(cx) {
            Some((model, clip)) => {
                let heading = ahead.x.atan2(ahead.z).to_degrees();
                match spawn_character(cx.world, PLAYER, model, Some(clip), feet, heading) {
                    Ok(()) => {
                        self.player = Some(CharacterController::new(PLAYER));
                        cx.toast(format!("{model}: WASD, Space, Shift; E for vehicles; 1 to 8 and the left button for tools; V the view"));
                    }
                    Err(why) => cx.toast(format!("No character ({why}): a free camera")),
                }
            }
            None => cx.toast("No character's model: a free camera"),
        }
        self.free = Some(cx.view);
    }

    fn fixed_update(&mut self, cx: &mut GameContext) {
        let c = cx.controls;
        if let Some(g) = &self.held {
            let aim = self.aim(cx, 0.0);
            g.hold(cx.world, &aim);
        }
        let result = match (&mut self.pilot, &mut self.player) {
            (Some(p), _) => p.before_step(cx.world, &c, tp_world::FIXED_DT),
            (None, Some(ch)) => ch.before_step(cx.world, &c),
            (None, None) => Ok(()),
        };
        if let Err(why) = result {
            cx.toast(why);
            (self.pilot, self.player) = (None, None);
        }
    }

    fn after_step(&mut self, cx: &mut GameContext) {
        if let (None, Some(ch)) = (&self.pilot, &mut self.player) {
            ch.after_step(cx.world);
        }
        // (the torch in the hand follows it; put away with its character)
        if let Some(t) = self.torch.take() {
            if t.after_step(cx.world) {
                self.torch = Some(t);
            } else {
                t.put_away(cx.world);
            }
        }
    }

    fn frame_update(&mut self, cx: &mut GameContext, dt: f64) -> Option<View> {
        self.thunder.retain_mut(|(left, _)| {
            *left -= dt;
            *left > 0.0
        });
        let (yaw, pitch) = (cx.controls.yaw, cx.controls.pitch);
        if let Some(p) = &self.pilot {
            let v = p.view(cx.world)?;
            return Some(self.rig.chase(cx.world, p.vehicle.object, v.target, v.distance, yaw, pitch, dt));
        }
        if let Some(ch) = &self.player {
            let feet = ch.feet(cx.alpha).or_else(|| character_state(cx.world, PLAYER).map(|s| s.feet))?;
            return Some(self.rig.view(cx.world, PLAYER, feet, yaw, pitch, dt));
        }
        // (no character: a free camera, flown by the motion keys)
        let c = cx.controls;
        let free = self.free.get_or_insert(cx.view);
        let speed = if c.sprint { 24.0 } else { 6.0 } * dt;
        let v = View { eye: free.eye, yaw, pitch };
        let right = DVec3::new(yaw.cos(), 0.0, yaw.sin());
        free.eye += (v.forward() * c.forward + right * c.right + DVec3::Y * f64::from(u8::from(c.jump))) * speed;
        (free.yaw, free.pitch) = (yaw, pitch);
        Some(*free)
    }

    fn on_event(&mut self, cx: &mut GameContext, event: &GameEvent) {
        match event {
            GameEvent::Lightning { thunder_in, distance, .. } if *distance < 6000.0 => self.thunder.push((*thunder_in, *distance)),
            GameEvent::Blast { point, radius, .. } => {
                let d = point.distance(cx.view.eye);
                let reach = 3.0 + 6.0 * radius;
                cx.shake(0.06 * (radius / 0.4).min(1.0) / (1.0 + (d / reach).powi(2)));
            }
            _ => {}
        }
    }

    fn on_key(&mut self, cx: &mut GameContext, key: KeyCode, pressed: bool) {
        if !pressed {
            return;
        }
        let digits = [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8];
        if let Some(k) = digits.iter().position(|&d| d == key) {
            self.hotbar.hold(k);
            return;
        }
        match key {
            KeyCode::KeyE => self.toggle_vehicle(cx),
            KeyCode::KeyT => match self.torch.take() {
                Some(t) => t.put_away(cx.world),
                None if self.pilot.is_none() && self.player.is_some() => match hold_torch(cx.world, PLAYER, &TorchLook::default()) {
                    Ok(t) => self.torch = Some(t),
                    Err(why) => cx.toast(why),
                },
                None => {}
            },
            KeyCode::KeyG => match self.held.take() {
                Some(g) => g.release(cx.world, cx.view.forward(), 0.0),
                None => {
                    let aim = self.aim(cx, 6.0);
                    match grab(cx.world, &aim) {
                        Ok(g) => self.held = Some(g),
                        Err(why) => cx.toast(why),
                    }
                }
            },
            KeyCode::KeyV => {
                self.rig.mode = if self.rig.mode == ViewMode::ThirdPerson { ViewMode::FirstPerson } else { ViewMode::ThirdPerson };
            }
            KeyCode::BracketLeft | KeyCode::BracketRight => {
                let n = PRESETS.len();
                self.weather = if key == KeyCode::BracketRight { (self.weather + 1) % n } else { (self.weather + n - 1) % n };
                let preset = PRESETS[self.weather];
                match set_weather(cx.world, preset) {
                    Ok(()) => cx.toast(format!("Weather: {}", preset.name())),
                    Err(why) => cx.toast(why),
                }
            }
            KeyCode::Minus | KeyCode::Equal => {
                let name = self.hotbar.tool().map_or("", Tool::name);
                if let Some(r) = self.hotbar.scale_size(if key == KeyCode::Equal { 1.25 } else { 0.8 }) {
                    cx.toast(format!("{name}: {r:.2} m"));
                }
            }
            KeyCode::KeyZ => match undo(cx.world) {
                Ok(id) => cx.toast(format!("Undid #{id}")),
                Err(why) => cx.toast(why),
            },
            KeyCode::KeyY => match redo(cx.world) {
                Ok(id) => cx.toast(format!("Redid #{id}")),
                Err(why) => cx.toast(why),
            },
            _ => {}
        }
    }

    fn on_button(&mut self, cx: &mut GameContext, button: MouseButton, pressed: bool) {
        if !pressed || button != MouseButton::Left {
            return;
        }
        if self.pilot.is_some() {
            return self.fire_gun(cx);
        }
        match self.held.take() {
            Some(g) => g.release(cx.world, cx.view.forward(), THROW),
            None => self.use_held(cx),
        }
    }

    fn ui(&mut self, ctx: &egui::Context, cx: &mut GameContext) {
        // (the hotbar, the held tool lit)
        egui::Area::new(egui::Id::new("demo-hotbar")).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -12.0]).show(ctx, |ui| {
            ui.horizontal(|ui| {
                for (k, t) in self.hotbar.slots.iter().enumerate() {
                    let size = t.size().map_or(String::new(), |r| format!(" {r:.2} m"));
                    let text = egui::RichText::new(format!("{} {}{size}", k + 1, t.name())).strong();
                    let frame = egui::Frame::popup(ui.style()).fill(if k == self.hotbar.held {
                        egui::Color32::from_rgb(200, 140, 40)
                    } else {
                        egui::Color32::from_black_alpha(160)
                    });
                    frame.show(ui, |ui| ui.label(text));
                }
            });
        });
        // (what is held, the weather, the thunder coming)
        let mut lines = vec![format!("Weather: {}", PRESETS[self.weather].name())];
        if let Some(p) = &self.pilot {
            if let Some(v) = p.view(cx.world) {
                let rpm = v.wheel_rpm.map_or(String::new(), |r| format!(", wheels {r:.0} rpm"));
                let gun = match self.gun.as_ref().filter(|g| g.vehicle == p.vehicle.object).map(|g| g.reloading(cx.world)) {
                    _ if p.vehicle.kind != VehicleKind::Tracks => String::new(),
                    Some(t) if t > 0.0 => format!(", the gun reloads ({t:.1} s)"),
                    _ => ", the left button fires the gun".into(),
                };
                lines.push(format!("{}: {:.0} km/h{rpm}, damage {:.0} %{gun} (WASD, Space brakes, V the view, E gets out)", p.vehicle.name, v.speed * 3.6, v.damage * 100.0));
            }
        }
        if self.held.is_some() {
            lines.push("Holding a body: the left button throws it, G lets it go".into());
        }
        if let Some(&(left, d)) = self.thunder.iter().min_by(|a, b| a.0.total_cmp(&b.0)) {
            lines.push(format!("Thunder in {left:.1} s ({:.1} km away)", d / 1000.0));
        }
        egui::Area::new(egui::Id::new("demo-status")).anchor(egui::Align2::LEFT_TOP, [12.0, 12.0]).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                for l in &lines {
                    ui.label(l);
                }
            });
        });
        // (the aim)
        let c = ctx.content_rect().center();
        ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("demo-aim")))
            .circle_stroke(c, 3.0, egui::Stroke::new(1.5, egui::Color32::from_white_alpha(200)));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(&format!("--{name}=")).map(str::to_string));
    // The demo's own scenes (`games/exploration-demo/scenes`), else the engine's (`scenes/` at the workspace's root).
    let demo_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scenes");
    let engine_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
    let (dir, scene) = match (flag("scenes-dir"), flag("scene")) {
        (Some(d), s) => (PathBuf::from(d), s.unwrap_or_else(|| "demo".into())),
        (None, Some(s)) => (if demo_dir.join(format!("{s}.json")).is_file() { demo_dir } else { engine_dir }, s),
        (None, None) if demo_dir.join("demo.json").is_file() => (demo_dir, "demo".into()),
        (None, None) => (engine_dir, "test-landscape".into()),
    };
    let mut options = HostOptions::new(format!("toopetit-rs exploration demo: {scene}"), scene, dir);
    let after = flag("shot-after").and_then(|s| s.parse().ok()).unwrap_or(8.0);
    options.shot = flag("shot").map(|p| (PathBuf::from(p), after));
    if let Err(e) = run(options, Demo::default()) {
        eprintln!("exploration-demo: {e}");
        std::process::exit(1);
    }
}
