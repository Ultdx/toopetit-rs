//! The F3 panel's "Actors & Vehicles" section, and what goes with it:
//! - the Torch tool (key `0`) and its settings;
//! - characters spawned, taken control of (`F`) and let go, made limp and stood up, removed;
//! - vehicles of the folder's scenes spawned in any scene, entered and left (`E`), driven, removed.
//!
//! The game SDK's controllers do the work ([`tp_sdk::game`]): the editor turns its keys into the SDK's controls, gives them before each
//! step, and places the camera where the SDK's rig says. It holds no rules of its own.

use std::sync::mpsc::{Receiver, TryRecvError, channel};

use glam::DVec3;
use tp_physics::ObjectId;
use tp_scene::FsAssetSource;
use tp_scene::vehicles::{VehicleEntry, VehicleKit, read_scene_vehicle, scene_vehicles};
use tp_sdk::game::camera::{CameraRig, ViewMode};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::held::{HeldTool, hold_torch};
use tp_sdk::game::characters::{CharacterInfo, characters, remove_character, set_limp, spawn_character};
use tp_sdk::game::events::GameEvent;
use tp_sdk::game::input::Controls;
use tp_sdk::game::tools::Aim;
use tp_sdk::game::torches::{TorchLook, clear_torches, place_torch};
use tp_sdk::game::turret::Turret;
use tp_sdk::game::vehicle::{Pilot, PilotView, VehicleInfo, VehicleKind, nearest_vehicle, vehicles};
use tp_world::{ACTOR_TOOL_MODELS, FIXED_DT};

use crate::ActiveApp;
use crate::actor_tool;

/// How near a vehicle must be to be got into (m): from the editor's camera (the free camera flies to what it takes), or from the held
/// character's feet (a few steps, as the demo's player). `F` takes the nearest character wherever it is.
const NEAR_CAMERA: f64 = 30.0;
const NEAR_FEET: f64 = 3.5;

/// What the section asked for this frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Ask {
    SpawnCharacter,
    Possess(String),
    Release,
    Limp(String, bool),
    RemoveCharacter(String),
    SpawnVehicle(usize),
    Drive(String),
    Leave,
    RemoveVehicle(String),
    /// A torch in the held character's hand, or put away.
    HandTorch,
}

/// The player's hold: nothing (the editor's free camera), a character, or a vehicle (and the character that got in, taken back out).
#[derive(Debug, Default)]
pub enum Control {
    #[default]
    Free,
    Character(CharacterController),
    Vehicle { pilot: Pilot, then: Option<CharacterController> },
}

/// The section's state, kept from frame to frame.
#[derive(Default)]
pub struct ActorsPanel {
    pub torch: TorchLook,
    /// The torches the Torch tool put down in this scene.
    pub torches: Vec<ObjectId>,
    pub clear_torches: bool,
    /// The world's characters and vehicles as the frame began.
    pub characters: Vec<CharacterInfo>,
    pub vehicles: Vec<VehicleInfo>,
    /// The vehicles the folder's scenes declare (`None` until read; read once, on a thread of its own), the one chosen.
    pub catalog: Option<Vec<VehicleEntry>>,
    catalog_reading: Option<Receiver<Vec<VehicleEntry>>>,
    pub chosen: usize,
    /// A vehicle being read: its entry, where it goes (the ground under it, its heading), its reader.
    kit_reading: Option<(VehicleEntry, DVec3, f64, Receiver<Option<VehicleKit>>)>,
    vehicle_seq: u32,
    pub control: Control,
    pub rig: CameraRig,
    /// A torch in a character's hand (`held.rs`), posed after each step.
    pub hand_torch: Option<HeldTool>,
    /// The gun of the tank driven (made at its first shot), and the seconds before it fires again, for the HUD.
    pub gun: Option<Turret>,
    pub gun_left: Option<f64>,
    pub asked: Vec<Ask>,
}

impl ActorsPanel {
    /// A new scene: its torches, characters, vehicles and hold forgotten (the catalogue kept).
    pub fn reset(&mut self) {
        self.torches.clear();
        (self.characters, self.vehicles) = (Vec::new(), Vec::new());
        self.kit_reading = None;
        self.control = Control::Free;
        self.hand_torch = None;
        (self.gun, self.gun_left) = (None, None);
    }

    /// Whether the camera is the SDK's (a character or a vehicle held), not the editor's free one.
    pub fn holds_camera(&self) -> bool {
        !matches!(self.control, Control::Free)
    }

    fn held_character(&self) -> Option<&str> {
        match &self.control {
            Control::Character(c) => Some(&c.actor),
            Control::Vehicle { then, .. } => then.as_ref().map(|c| c.actor.as_str()),
            Control::Free => None,
        }
    }

    fn driven(&self) -> Option<&Pilot> {
        match &self.control {
            Control::Vehicle { pilot, .. } => Some(pilot),
            _ => None,
        }
    }
}

/// The section in the F3 panel.
pub fn section(ui: &mut egui::Ui, p: &mut ActorsPanel) {
    ui.separator();
    egui::CollapsingHeader::new("Actors & Vehicles").default_open(true).show(ui, |ui| {
        ui.label(egui::RichText::new("Torch (0): click a floor or a wall").small());
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut p.torch.radius_m, 1.0..=12.0).step_by(0.5).text("Light").suffix(" m"));
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut p.torch.warmth, 0.0..=1.0).text("Warmth"));
            let n = p.torches.len();
            p.clear_torches |= ui.add_enabled(n > 0, egui::Button::new(format!("Clear Torches ({n})"))).clicked();
        });

        ui.separator();
        ui.label(egui::RichText::new("F: take or let go of the nearest character | E: get in or out of the nearest vehicle").small());
        ui.horizontal(|ui| {
            if ui.button("Spawn Character").on_hover_text("Erika when her files are there, else the humanoid, ahead of the camera").clicked() {
                p.asked.push(Ask::SpawnCharacter);
            }
            ui.label("View:");
            ui.selectable_value(&mut p.rig.mode, ViewMode::ThirdPerson, "3rd person");
            ui.selectable_value(&mut p.rig.mode, ViewMode::FirstPerson, "1st person");
        });
        let held = p.held_character().map(str::to_string);
        let driven = p.driven().map(|d| d.vehicle.name.clone());
        for c in p.characters.clone() {
            ui.horizontal(|ui| {
                let state = if c.limp { " (limp)" } else if c.riding { " (riding)" } else { "" };
                ui.label(format!("{} [{}]{state}", c.id, c.model));
                if held.as_deref() == Some(c.id.as_str()) {
                    if ui.button("Let Go (F)").clicked() {
                        p.asked.push(Ask::Release);
                    }
                    let lit = p.hand_torch.as_ref().is_some_and(|t| t.actor == c.id);
                    if ui.button(if lit { "Put Torch Away" } else { "Torch in Hand" }).clicked() {
                        p.asked.push(Ask::HandTorch);
                    }
                } else if ui.add_enabled(!c.limp, egui::Button::new("Control")).clicked() {
                    p.asked.push(Ask::Possess(c.id.clone()));
                }
                if ui.button(if c.limp { "Stand" } else { "Ragdoll" }).clicked() {
                    p.asked.push(Ask::Limp(c.id.clone(), !c.limp));
                }
                if ui.button("Remove").clicked() {
                    p.asked.push(Ask::RemoveCharacter(c.id.clone()));
                }
            });
        }

        ui.separator();
        ui.horizontal(|ui| {
            match p.catalog.as_deref() {
                None => {
                    ui.label("Reading the scenes' vehicles...");
                }
                Some([]) => {
                    ui.label("No scene of the folder has a vehicle");
                }
                Some(list) => {
                    p.chosen = p.chosen.min(list.len() - 1);
                    egui::ComboBox::from_id_salt("vehicle-kind").selected_text(list[p.chosen].name.clone()).show_ui(ui, |ui| {
                        for (k, e) in list.iter().enumerate() {
                            ui.selectable_value(&mut p.chosen, k, format!("{} ({}, {})", e.name, e.kind, e.scene));
                        }
                    });
                    let reading = p.kit_reading.is_some();
                    if ui.add_enabled(!reading, egui::Button::new(if reading { "Reading..." } else { "Spawn Vehicle" })).clicked() {
                        p.asked.push(Ask::SpawnVehicle(p.chosen));
                    }
                }
            }
        });
        for v in p.vehicles.clone() {
            ui.horizontal(|ui| {
                ui.label(format!("{} [{:?}]", v.name, v.kind));
                if driven.as_deref() == Some(v.name.as_str()) {
                    if ui.button("Get Out (E)").clicked() {
                        p.asked.push(Ask::Leave);
                    }
                } else if ui.button("Drive").clicked() {
                    p.asked.push(Ask::Drive(v.name.clone()));
                }
                if ui.button("Remove").clicked() {
                    p.asked.push(Ask::RemoveVehicle(v.name.clone()));
                }
            });
        }
    });
}

/// Over the image while a character or a vehicle is held: what it is, its speed, the keys.
pub fn hud(ctx: &egui::Context, p: &ActorsPanel, view: Option<PilotView>) {
    let line = match &p.control {
        Control::Free => return,
        Control::Character(c) => {
            format!("{}: WASD, Space jumps, Shift sprints, Ctrl walks, C crouches, right button looks | F lets go | E gets in", c.actor)
        }
        Control::Vehicle { pilot, .. } => {
            let kmh = view.map_or(0.0, |v| v.speed) * 3.6;
            let rpm = view.and_then(|v| v.wheel_rpm).map_or(String::new(), |r| format!(" | wheels {r:.0} rpm"));
            let damage = view.map_or(0.0, |v| v.damage) * 100.0;
            let extra = match pilot.vehicle.kind {
                VehicleKind::Plane => format!(" | throttle {:.0} % (Shift, Ctrl)", pilot.throttle * 100.0),
                VehicleKind::Tracks => match p.gun_left.filter(|&t| t > 0.0) {
                    Some(t) => format!(" | the gun reloads ({t:.1} s)"),
                    None => " | the left button fires the gun".into(),
                },
                _ => String::new(),
            };
            format!("{}: {kmh:.0} km/h{rpm}{extra} | damage {damage:.0} % | WASD drives, Space brakes | E gets out", pilot.vehicle.name)
        }
    };
    egui::Area::new(egui::Id::new("tp-actors-hud")).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -16.0]).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.label(egui::RichText::new(line).strong());
        });
    });
}

impl ActiveApp {
    /// The left button while driving a tank: its gun fired where the camera looks (a blast there, seen and felt as the Explode tool's);
    /// `false` when not driving one (the button is the tool's).
    pub(crate) fn fire_gun(&mut self) -> bool {
        let Some(pilot) = self.actors_ui.driven().filter(|p| p.vehicle.kind == VehicleKind::Tracks) else { return false };
        let object = pilot.vehicle.object;
        if self.actors_ui.gun.as_ref().is_none_or(|g| g.vehicle != object) {
            self.actors_ui.gun = Turret::on(&self.world, object);
        }
        let Some(gun) = self.actors_ui.gun.as_mut() else { return false };
        let aim = Aim { from: DVec3::from_array(self.camera.eye), dir: DVec3::from_array(self.camera.forward()), reach: gun.range };
        self.blast_seed = self.blast_seed.wrapping_add(1);
        let force = gun.force;
        match gun.fire(&mut self.world, &aim, self.blast_seed) {
            Ok(shot) => {
                if let GameEvent::Blast { point, radius, cells, .. } = shot.blast {
                    self.blast_seen(point, radius, force);
                    self.set_toast(format!("Shell: {cells} cells blown away, {:.0} m off", shot.from.distance(shot.to)));
                }
            }
            Err(why) => self.set_toast(why),
        }
        true
    }

    /// The Torch tool: a torch where the aim meets a floor or a wall, drawn and lit at once (paused too).
    pub(crate) fn use_torch_tool(&mut self) {
        let (eye, fwd) = (DVec3::from_array(self.camera.eye), DVec3::from_array(self.camera.forward()));
        let Some(hit) = self.world.reach(eye, fwd, 80.0) else { return self.set_toast("Nothing to put a torch on") };
        match place_torch(&mut self.world, &hit, &self.actors_ui.torch) {
            Ok(oid) => {
                self.actors_ui.torches.push(oid);
                self.sync_world_to_renderer();
                self.set_toast(format!("Torch {} ({:.1} m of light)", self.actors_ui.torches.len(), self.actors_ui.torch.radius_m));
            }
            Err(why) => self.set_toast(why),
        }
    }

    /// The player's controls now: the editor's held keys (its fly controller's) and the camera's heading and pitch.
    fn controls(&self) -> Controls {
        let f = &self.fly;
        let axis = |a: bool, b: bool| f64::from(u8::from(a)) - f64::from(u8::from(b));
        Controls {
            forward: axis(f.forward, f.back),
            right: axis(f.right, f.left),
            jump: f.up,
            sprint: f.boost,
            slow: f.slow,
            // (the free camera's down keys, C and Q)
            crouch: f.down,
            yaw: self.camera.yaw,
            pitch: self.camera.pitch,
        }
    }

    /// Before each world step: the held character's or vehicle's controls given (`actor/v1`, `vehicle/v1`).
    pub(crate) fn before_world_step(&mut self) {
        let c = self.controls();
        let result = match &mut self.actors_ui.control {
            Control::Free => return,
            Control::Character(ctl) => ctl.before_step(&mut self.world, &c),
            Control::Vehicle { pilot, .. } => pilot.before_step(&mut self.world, &c, FIXED_DT),
        };
        if let Err(why) = result {
            self.actors_ui.control = Control::Free;
            self.set_toast(format!("Let go: {why}"));
        }
    }

    /// After each world step: the held character's feet or driven vehicle's chase target remembered.
    pub(crate) fn after_world_step(&mut self) {
        match &mut self.actors_ui.control {
            Control::Character(ctl) => ctl.after_step(&self.world),
            Control::Vehicle { pilot, .. } => pilot.after_step(&self.world),
            Control::Free => {}
        }
        // (a torch in a hand follows it; put away with its character)
        if let Some(t) = self.actors_ui.hand_torch.take() {
            if t.after_step(&mut self.world) {
                self.actors_ui.hand_torch = Some(t);
            } else {
                t.put_away(&mut self.world);
            }
        }
    }

    /// The camera where the SDK's rig puts it (a character held: behind it or at its eyes; a vehicle: chasing it, turned with it while
    /// the right button is not held); `dt`: the frame's.
    pub(crate) fn place_held_camera(&mut self, dt: f64) {
        let alpha = (self.world.pace.accumulator / FIXED_DT).clamp(0.0, 1.0);
        let (yaw, pitch) = (self.camera.yaw, self.camera.pitch);
        let view = match &self.actors_ui.control {
            Control::Free => return,
            Control::Character(ctl) => {
                let Some(feet) = ctl.feet(alpha).or_else(|| character_state(&self.world, &ctl.actor).map(|s| s.feet)) else { return };
                self.actors_ui.rig.view(&self.world, &ctl.actor, feet, yaw, pitch, dt)
            }
            Control::Vehicle { pilot, .. } => {
                let Some(v) = pilot.view_at(&self.world, alpha) else { return };
                let yaw = if self.fly.looking {
                    yaw
                } else {
                    let d = (v.heading - yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                    yaw + d * (dt * 2.0).min(1.0)
                };
                self.actors_ui.rig.chase(&self.world, pilot.vehicle.object, v.target, v.distance, yaw, pitch, dt)
            }
        };
        (self.camera.eye, self.camera.yaw, self.camera.pitch) = (view.eye.to_array(), view.yaw, view.pitch);
    }

    /// The held vehicle's speed, wheels and damage, for the HUD.
    pub(crate) fn held_view(&self) -> Option<PilotView> {
        self.actors_ui.driven().and_then(|p| p.view(&self.world))
    }

    /// `F`: the held character let go, or the one nearest the camera taken.
    pub(crate) fn toggle_character(&mut self) {
        match &self.actors_ui.control {
            Control::Character(_) => self.actors_ui.asked.push(Ask::Release),
            Control::Vehicle { .. } => self.set_toast("Get out of the vehicle first (E)"),
            Control::Free => {
                let eye = DVec3::from_array(self.camera.eye);
                let near = characters(&self.world)
                    .into_iter()
                    .filter(|c| !c.limp && !c.riding)
                    .map(|c| (c.feet.distance(eye), c.id))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                match near {
                    Some((_, id)) => self.actors_ui.asked.push(Ask::Possess(id)),
                    None => self.set_toast("No character to take: spawn one in the F3 panel (Actors & Vehicles)"),
                }
            }
        }
    }

    /// `E`: out of the vehicle held, or into the nearest one (from the held character's feet, else the camera).
    pub(crate) fn toggle_vehicle(&mut self) {
        if self.actors_ui.driven().is_some() {
            return self.actors_ui.asked.push(Ask::Leave);
        }
        let from = match self.actors_ui.held_character().and_then(|id| character_state(&self.world, id)) {
            Some(s) => (s.feet + DVec3::Y, NEAR_FEET),
            None => (DVec3::from_array(self.camera.eye), NEAR_CAMERA),
        };
        match nearest_vehicle(&self.world, from.0, from.1) {
            Some(v) => self.actors_ui.asked.push(Ask::Drive(v.name)),
            None => self.set_toast("No vehicle near: spawn one in the F3 panel (Actors & Vehicles)"),
        }
    }

    /// `--play`'s actions of the section: `character` (Spawn Character), `vehicle` (Spawn Vehicle, the catalogue's first: waits for it),
    /// `f` and `e` (the keys), `w` (the forward key held, or let go), `hand` (Torch in Hand).
    pub(crate) fn play_actors(&mut self, action: &str) {
        match action {
            "character" => self.actors_ui.asked.push(Ask::SpawnCharacter),
            // (`vehicle=<n>`: the catalogue's n-th, else the one chosen in the section)
            a if a.split('=').next() == Some("vehicle") => match self.actors_ui.catalog.as_deref() {
                Some([_, ..]) => {
                    let k = a.split_once('=').and_then(|(_, n)| n.parse().ok()).unwrap_or(self.actors_ui.chosen);
                    self.actors_ui.asked.push(Ask::SpawnVehicle(k));
                }
                Some([]) => println!("play: no vehicle in the folder's scenes"),
                None => {
                    // (asked again a little later, once the catalogue is read)
                    self.play.push_front((std::time::Instant::now() + std::time::Duration::from_millis(250), action.to_string()));
                }
            },
            "f" => self.toggle_character(),
            "e" => self.toggle_vehicle(),
            "w" => self.fly.forward = !self.fly.forward,
            "hand" => self.actors_ui.asked.push(Ask::HandTorch),
            "gun" => {
                self.fire_gun();
            }
            _ => {}
        }
    }

    /// What the section and the keys asked for this frame; the lists for the next; the vehicles' catalogue read once, a vehicle read.
    pub(crate) fn apply_actors_panel(&mut self) {
        if std::mem::take(&mut self.actors_ui.clear_torches) {
            let n = clear_torches(&mut self.world, &mut self.actors_ui.torches);
            self.sync_world_to_renderer();
            self.set_toast(format!("{n} torches cleared"));
        }
        for ask in std::mem::take(&mut self.actors_ui.asked) {
            self.answer(ask);
        }
        self.poll_vehicles();
        self.actors_ui.gun_left = self.actors_ui.gun.as_ref().map(|g| g.reloading(&self.world));
        self.actors_ui.characters = characters(&self.world);
        self.actors_ui.vehicles = vehicles(&self.world);
    }

    fn answer(&mut self, ask: Ask) {
        match ask {
            Ask::SpawnCharacter => self.spawn_character_ahead(),
            Ask::Possess(id) => {
                self.let_go();
                if character_state(&self.world, &id).is_some_and(|s| !s.limp && !s.riding) {
                    self.set_toast(format!("Controlling {id} (F lets go)"));
                    self.actors_ui.control = Control::Character(CharacterController::new(id));
                }
            }
            Ask::Release => self.let_go(),
            Ask::HandTorch => match self.actors_ui.hand_torch.take() {
                Some(t) => t.put_away(&mut self.world),
                None => {
                    let Some(who) = self.actors_ui.held_character().map(str::to_string) else { return };
                    match hold_torch(&mut self.world, &who, &self.actors_ui.torch) {
                        Ok(t) => self.actors_ui.hand_torch = Some(t),
                        Err(why) => self.set_toast(why),
                    }
                    self.sync_world_to_renderer();
                }
            },
            Ask::Limp(id, limp) => {
                if limp && self.actors_ui.held_character() == Some(id.as_str()) && self.actors_ui.driven().is_none() {
                    self.let_go();
                }
                let push = DVec3::from_array(self.camera.forward()) * 60.0 + DVec3::new(0.0, 30.0, 0.0);
                if let Err(why) = set_limp(&mut self.world, &id, limp, push) {
                    self.set_toast(why);
                }
            }
            Ask::RemoveCharacter(id) => {
                if self.actors_ui.held_character() == Some(id.as_str()) {
                    self.let_go();
                }
                remove_character(&mut self.world, &id);
            }
            Ask::SpawnVehicle(k) => self.spawn_vehicle_ahead(k),
            Ask::Drive(name) => {
                let Some(v) = vehicles(&self.world).into_iter().find(|v| v.name == name) else { return };
                let then = match std::mem::take(&mut self.actors_ui.control) {
                    Control::Character(c) => Some(c),
                    Control::Vehicle { pilot, then } => {
                        pilot.leave(&mut self.world);
                        then
                    }
                    Control::Free => None,
                };
                match Pilot::enter(&mut self.world, v, then.as_ref().map(|c| c.actor.as_str())) {
                    Ok(pilot) => {
                        self.set_toast(format!("Driving {name} (E gets out)"));
                        self.actors_ui.control = Control::Vehicle { pilot, then };
                    }
                    Err(why) => {
                        self.set_toast(format!("Not in {name}: {why}"));
                        self.actors_ui.control = then.map_or(Control::Free, Control::Character);
                    }
                }
            }
            Ask::Leave => self.get_out(),
            Ask::RemoveVehicle(name) => {
                if self.actors_ui.driven().is_some_and(|p| p.vehicle.name == name) {
                    self.get_out();
                }
                if self.world.remove_vehicle(&name) {
                    self.set_toast(format!("{name} removed"));
                }
            }
        }
    }

    /// The held character let go where it is (its motion stopped); the editor's camera stays where it was.
    fn let_go(&mut self) {
        match std::mem::take(&mut self.actors_ui.control) {
            Control::Character(mut c) => c.release(&mut self.world),
            Control::Vehicle { pilot, .. } => {
                pilot.leave(&mut self.world);
            }
            Control::Free => {}
        }
    }

    /// Out of the vehicle: the character that got in back beside it and held again, else the free camera there.
    fn get_out(&mut self) {
        let Control::Vehicle { pilot, then } = std::mem::take(&mut self.actors_ui.control) else { return };
        let name = pilot.vehicle.name.clone();
        let at = pilot.leave(&mut self.world);
        match (then, at) {
            (Some(c), _) if character_state(&self.world, &c.actor).is_some() => {
                self.actors_ui.control = Control::Character(CharacterController::new(c.actor));
            }
            (_, Some(at)) => self.camera.eye = (at + DVec3::Y * 1.6).to_array(),
            _ => {}
        }
        self.set_toast(format!("Out of {name}"));
    }

    /// A character ahead of the camera: the first model of the Actor tool's that can be had (read first if it must be: it stands where
    /// the Actor tool's would when read).
    fn spawn_character_ahead(&mut self) {
        let (eye, fwd) = (DVec3::from_array(self.camera.eye), DVec3::from_array(self.camera.forward()));
        let u = actor_tool::Use { eye, fwd, yaw: self.camera.yaw, scene: self.current_scene.clone() };
        match self.actor_models.ready(&mut self.world, &self.scenes_dir, &u) {
            actor_tool::Ready::Now(true) => self.renderer.extend_palette(&self.ctx, &self.world.palette),
            actor_tool::Ready::Now(false) => {}
            actor_tool::Ready::Reading => return self.set_toast("Reading the character's model..."),
        }
        let Some(&(model, clip, _)) = ACTOR_TOOL_MODELS.iter().find(|(m, ..)| self.world.knows_model(m)) else {
            return self.set_toast("No character's model can be read");
        };
        let Some(feet) = self.ground_ahead(4.0) else { return self.set_toast("No ground ahead") };
        self.actor_seq += 1;
        let id = format!("panel-actor-{}", self.actor_seq);
        // (facing the camera: an actor's heading turns its front to (sin, cos))
        let heading = (-fwd.x).atan2(-fwd.z).to_degrees().rem_euclid(360.0);
        match spawn_character(&mut self.world, &id, model, Some(clip), feet + DVec3::Y * 0.04, heading) {
            Ok(()) => self.set_toast(format!("{id}: {model} (F takes control)")),
            Err(why) => self.set_toast(why),
        }
    }

    /// Where the camera's aim meets the ground within 30 m, else a clear place `ahead` m before the camera.
    fn ground_ahead(&mut self, ahead: f64) -> Option<DVec3> {
        let (eye, fwd) = (DVec3::from_array(self.camera.eye), DVec3::from_array(self.camera.forward()));
        if let Some(h) = self.world.reach(eye, fwd, 30.0).filter(|h| h.normal.y > 0.5) {
            return Some(h.point);
        }
        let flat = DVec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
        Some(self.world.find_spawn(eye.x + flat.x * ahead, eye.z + flat.z * ahead, 0.04))
    }

    /// A vehicle of the catalogue ahead of the camera, its front away from it: read on a thread (its scene's prefabs built on the world's
    /// palette), added when read.
    fn spawn_vehicle_ahead(&mut self, k: usize) {
        let Some(entry) = self.actors_ui.catalog.as_ref().and_then(|c| c.get(k)).cloned() else { return };
        let Some(at) = self.ground_ahead(8.0) else { return self.set_toast("No ground ahead") };
        let fwd = DVec3::from_array(self.camera.forward());
        let heading = fwd.x.atan2(fwd.z).to_degrees();
        self.read_kit(entry, at, heading);
    }

    fn read_kit(&mut self, entry: VehicleEntry, at: DVec3, heading: f64) {
        let (tx, rx) = channel();
        let (dir, palette, e) = (self.scenes_dir.clone(), (*self.world.palette).clone(), entry.clone());
        std::thread::spawn(move || {
            let kit = read_scene_vehicle(&e.scene, &e.id, &FsAssetSource::new(&dir), palette).unwrap_or_else(|err| {
                eprintln!("[Vehicles] {} of {}: {err}", e.id, e.scene);
                None
            });
            let _ = tx.send(kit);
        });
        self.actors_ui.kit_reading = Some((entry, at, heading, rx));
    }

    /// The catalogue asked for once (read on a thread); a vehicle read added where it was asked for (read again on the world's palette
    /// when that changed meanwhile).
    fn poll_vehicles(&mut self) {
        if self.actors_ui.catalog.is_none() && self.actors_ui.catalog_reading.is_none() {
            let (tx, rx) = channel();
            let dir = self.scenes_dir.clone();
            std::thread::spawn(move || {
                let _ = tx.send(scene_vehicles(&FsAssetSource::new(&dir)));
            });
            self.actors_ui.catalog_reading = Some(rx);
        }
        if let Some(rx) = &self.actors_ui.catalog_reading {
            match rx.try_recv() {
                Ok(list) => (self.actors_ui.catalog, self.actors_ui.catalog_reading) = (Some(list), None),
                Err(TryRecvError::Disconnected) => (self.actors_ui.catalog, self.actors_ui.catalog_reading) = (Some(Vec::new()), None),
                Err(TryRecvError::Empty) => {}
            }
        }
        let Some((_, _, _, rx)) = &self.actors_ui.kit_reading else { return };
        let kit = match rx.try_recv() {
            Ok(kit) => kit,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => None,
        };
        let Some((entry, at, heading, _)) = self.actors_ui.kit_reading.take() else { return };
        let Some(kit) = kit else { return self.set_toast(format!("{} not read", entry.name)) };
        let Some(place) = self.world.find_vehicle_spawn(at, heading, &kit) else {
            return self.set_toast(format!("No clear flat ground nearby for {}", entry.name));
        };
        self.actors_ui.vehicle_seq += 1;
        let name = format!("panel-{}-{}", entry.id, self.actors_ui.vehicle_seq);
        match self.world.add_vehicle(&kit, &name, place + DVec3::Y * 0.05, heading) {
            Ok(added) => {
                if added.palette_grew {
                    self.renderer.extend_palette(&self.ctx, &self.world.palette);
                }
                self.sync_world_to_renderer();
                self.set_toast(format!("{name}: {} (E gets in)", entry.name));
            }
            Err(tp_world::VehicleRefused::ReadAgain) => self.read_kit(entry, at, heading),
            Err(why) => self.set_toast(why.to_string()),
        }
    }
}
