//! The exploration demo (modeled on `demo-game-toopetitcraft`), built on the game host (`tp-game`) and the game SDK (`tp_sdk::game`):
//! - Erika (or the humanoid fallback) holding the active voxel tool in her right hand (Pickaxe, Axe, Shovel, Rifle, Grenade,
//!   Flamethrower, Water Hose, 64 cm Torch, or Build Block), switching seamlessly between 3rd-person and 1st-person viewmodels (`V`);
//! - 9-slot hotbar (`1..=9` or mouse wheel) + full **Inventory & Tools** panel (`I` / `Tab`) with block materials and tool sizes;
//! - Full **Weather & Atmosphere** panel (`M`) with Clear/Rain/Storm/Snow/Blizzard presets, Sun Hour, live weather sliders, and
//!   approaching Storm Front;
//! - Vehicles entered/exited with `E` (smooth interpolated chase camera + tank gun on LMB), body grabbing (`G`), undo (`Z`) & redo (`Y`).
//!
//! - Furniture and vehicles put down where aimed (the inventory panel's, then LMB; `P` lets go), the player back at its start (`R`), up
//!   again by itself when knocked down;
//! - The obstacle course (`--scene=test-obstacles`): each obstacle's name and measure over it, the limits of the player's character changed as one
//!   walks (top right; Esc for the cursor).
//! - With others: `--host[=addr]`, `--join=<host:port>`, `--steam-host`, `--steam-join=<id>`, `--name=`; the world kept with `--world=<name>`.
//!
//! - The whole screen, or a window (`F11`, `--fullscreen`).
//! - A server that does not answer, refuses or closes leaves the player alone on the demo's scene, told why.
//!
//! `exploration-demo [--scene=<id>] [--scenes-dir=<folder>] [--world=<name>] [--fov=<degrees>] [--fullscreen] [--shot=<png> [--shot-after=<s>] [--shot-ui]]`

use std::path::{Path, PathBuf};

use glam::DVec3;
use tp_game::{ClearPlants, Game, GameContext, HostOptions, KeyCode, MouseButton, NetMode, Notice, Opening, Session, run};
use tp_scene::FsAssetSource;
use tp_scene::weather::{WeatherEvent, WeatherFields, WeatherFront, WeatherLightning, rain_rate, snow_rate};
use tp_sdk::game::aim::{aim, eyes_of};
use tp_sdk::game::camera::{CameraRig, ViewMode};
use tp_sdk::game::character::{CharacterController, ClimbLimits, character_state, low_obstacles};
use tp_sdk::game::characters::{character_model, remove_character, set_limp, spawn_character};
use tp_sdk::game::construction::Construction;
use tp_sdk::game::events::GameEvent;
use tp_sdk::game::grab::{Grab, grab};
use tp_sdk::game::held::{HeldKind, HeldTool, hold_tool};
use tp_sdk::game::input::View;
use tp_sdk::game::inventory::{HOTBAR_SLOTS, Inventory, ItemCategory};
use tp_sdk::game::tools::{Aim, BLAST_RADIUS, DIG_RADIUS, Tool, ToolOutcome, redo, undo, use_tool};
use tp_sdk::game::turret::Turret;
use tp_sdk::game::vehicle::{Pilot, VehicleKind, nearest_vehicle};
use tp_sdk::game::weather::{PRESETS, set_weather};
use tp_world::{Command, CommandOutcome, PlaceLight, PlaceRequest, WeatherCommand, WeatherPreset};

/// The player's character ID.
const PLAYER: &str = "player";
/// Speed a grabbed body is thrown at (m/s).
const THROW: f64 = 8.0;

/// The scene where a character's limits are tried.
const COURSE: &str = "test-obstacles";
/// How near an obstacle is for its name to be told over it (m).
const TOLD_WITHIN: f64 = 15.0;

/// The obstacle course: what its obstacles are called, each where its name is told; what the player's character may do there.
struct Course {
    names: Vec<(String, DVec3)>,
    hauls: bool,
    hoist: f64,
    climbs: bool,
    climb: f64,
    strides: bool,
}

impl Course {
    fn of(scene: &tp_scene::SceneDescription) -> Self {
        let names = scene.objects.iter().filter_map(|o| {
            let dims = o.dims.or_else(|| match scene.prefabs.get(o.prefab.as_ref()?)? {
                tp_scene::Prefab::Document(d) => Some(d.bounds.max.map(|v| v as i32)),
                _ => None,
            })?;
            let size = DVec3::from_array(dims.map(f64::from)) * 0.01;
            let at = DVec3::from_array(o.position) + DVec3::new(size.x * 0.5, 0.0, size.z * 0.5);
            // (before the eyes of one who stands there, however high it is)
            Some((o.name.clone()?, DVec3::new(at.x, (at.y + size.y + 0.25).clamp(0.5, 2.0), at.z)))
        });
        Self { names: names.collect(), hauls: true, hoist: 2.2, climbs: false, climb: 3.0, strides: true }
    }

    fn limit(&self, c: &mut CharacterController) {
        c.hoist = self.hauls.then_some(self.hoist);
        c.climb = self.climbs.then_some(ClimbLimits { pace: 0.9, most: Some(self.climb) });
        c.traverse = if self.strides { low_obstacles() } else { Vec::new() };
    }

    /// The obstacles' names over them, and the character's limits.
    fn ui(&mut self, ctx: &egui::Context, cx: &GameContext) {
        let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("demo-course")));
        for (name, at) in &self.names {
            let Some(([x, y], far)) = cx.project(*at).filter(|(_, far)| *far < TOLD_WITHIN) else { continue };
            let strong = (1.0 - (far / TOLD_WITHIN).powi(4)).clamp(0.0, 1.0);
            let text = p.layout_no_wrap(name.clone(), egui::FontId::proportional(16.0), egui::Color32::WHITE.gamma_multiply(strong as f32));
            let at = egui::pos2(x, y) - text.size() * 0.5;
            p.rect_filled(egui::Rect::from_min_size(at, text.size()).expand2(egui::vec2(7.0, 3.0)), 4.0, egui::Color32::from_black_alpha((170.0 * strong) as u8));
            p.galley(at, text, egui::Color32::WHITE);
        }
        egui::Area::new(egui::Id::new("demo-limits")).anchor(egui::Align2::RIGHT_TOP, [-12.0, 12.0]).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.label(egui::RichText::new("What the character may do (Esc: cursor)").strong());
                ui.checkbox(&mut self.strides, "Goes over 35 to 60 cm in its stride");
                ui.checkbox(&mut self.hauls, "Hauls itself up, to at most");
                ui.add_enabled(self.hauls, egui::Slider::new(&mut self.hoist, 0.4..=4.0).step_by(0.1).suffix(" m"));
                ui.checkbox(&mut self.climbs, "Climbs what is higher, to at most");
                ui.add_enabled(self.climbs, egui::Slider::new(&mut self.climb, 0.5..=8.0).step_by(0.1).suffix(" m"));
                ui.label(egui::RichText::new("On its feet alone: steps of 35 cm, slopes of 50°").small());
            });
        });
    }
}

#[derive(Clone)]
struct WeatherUiState {
    open: bool,
    preset_idx: usize,
    heavy_storm: bool,
    fade_s: f64,
    sun_override: bool,
    sun_hour: f32,
    clouds: f64,
    storm: f64,
    rain: f64,
    snow: f64,
    wind: f64,
    wind_dir_deg: f64,
    sea_swell: f64,
    lying_snow_cm: f64,
    synced: bool,
}

impl Default for WeatherUiState {
    fn default() -> Self {
        Self {
            open: false,
            preset_idx: 0,
            heavy_storm: true,
            fade_s: 4.0,
            sun_override: false,
            sun_hour: 11.5,
            clouds: 0.25,
            storm: 0.0,
            rain: 0.0,
            snow: 0.0,
            wind: 4.0,
            wind_dir_deg: 20.0,
            sea_swell: 1.0,
            lying_snow_cm: 0.0,
            synced: false,
        }
    }
}

struct Demo {
    player: Option<CharacterController>,
    pilot: Option<Pilot>,
    rig: CameraRig,
    inventory: Inventory,
    weather_ui: WeatherUiState,
    inventory_open: bool,
    seed: u32,
    /// Incoming thunders `(seconds_left, distance_m)`.
    thunder: Vec<(f64, f64)>,
    /// Free camera pose when no character is present.
    free: Option<View>,
    /// Currently held voxel tool in the character's right hand (or 1st-person view).
    held_item: Option<HeldTool>,
    /// Signature of the currently spawned held voxel object so we only rebuild on slot/material/torch change.
    held_sig: Option<(HeldKind, Option<String>, f64, f64)>,
    /// Grabbed rigid body (`G`), player construction (`Build`), and tank turret.
    grabbed: Option<Grab>,
    construction: Option<Construction>,
    gun: Option<Turret>,
    /// Whether the left mouse button is currently held down (for continuous rifle/flamethrower/water spray).
    firing_held: bool,
    fire_cooldown: f64,
    /// Latest camera view computed in `frame_update`, used to pose first-person held tools.
    last_view: Option<View>,
    /// With others: this player's swings so far (its public state carries them), and the others' tools in their characters' hands.
    swings: u64,
    others: std::collections::HashMap<u32, OtherTool>,
    /// The players last seen (their nicknames: an arrival and a departure told).
    seen: Option<Vec<(u32, String)>>,
    /// Where the player starts (its feet, its heading), its character's model and clip; how long it has been limp, or gone (s).
    home: (DVec3, f64),
    model: Option<(&'static str, &'static str)>,
    down: f64,
    /// What may be put down, read when the panel first opens; what is in hand to be.
    props: Option<Props>,
    placing: Option<Placing>,
    /// The weather's revision the panel shows.
    weather_rev: u64,
    /// The scene played alone when a server does not answer or is lost, the player's nickname, what is said once the next world is there.
    alone: Option<Session>,
    /// Whether a world was played already, or a server's asked for: what does not start is then left for that scene.
    started: bool,
    nickname: String,
    said: Option<String>,
    course: Option<Course>,
}

/// The furniture (name, prefab) and the vehicles of every scene.
struct Props {
    furniture: Vec<(String, tp_scene::ObjectDocument)>,
    vehicles: Vec<tp_scene::vehicles::VehicleEntry>,
}

/// What the next click puts down.
#[derive(Clone)]
enum Placing {
    Prop(usize),
    Vehicle(usize),
}

/// Another player's tool as this game draws it in its character's hand (from its public state).
struct OtherTool {
    sig: String,
    held: Option<HeldTool>,
    swings: u64,
}

impl Default for Demo {
    fn default() -> Self {
        Self {
            player: None,
            pilot: None,
            rig: CameraRig::default(),
            inventory: Inventory::starting(),
            weather_ui: WeatherUiState::default(),
            inventory_open: false,
            seed: 0,
            thunder: Vec::new(),
            free: None,
            held_item: None,
            held_sig: None,
            grabbed: None,
            construction: None,
            gun: None,
            firing_held: false,
            fire_cooldown: 0.0,
            last_view: None,
            swings: 0,
            others: std::collections::HashMap::new(),
            seen: None,
            home: (DVec3::ZERO, 0.0),
            model: None,
            down: 0.0,
            props: None,
            placing: None,
            weather_rev: 0,
            alone: None,
            started: false,
            nickname: "player".into(),
            said: None,
            course: None,
        }
    }
}

impl Demo {
    /// Choose the character model: first model already in the scene (Erika), else load from the scenes folder.
    /// Then the same read from the engine's scenes (`scenes/` at the workspace's root): `test-models`' humanoid without Mixamo's files.
    fn model(cx: &mut GameContext) -> Option<(&'static str, &'static str)> {
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
        let (own, engine) = (FsAssetSource::new(cx.scenes_dir), FsAssetSource::new(&engine));
        let (m, clip, grew) = character_model(cx.world, &[&own, &engine])?;
        if grew {
            cx.palette_grew();
        }
        Some((m, clip))
    }

    /// The furniture and the vehicles that may be put down (`prefabs/furniture.json`, the scenes' vehicles), read once.
    fn read_props(&mut self, cx: &GameContext) {
        if self.props.is_some() {
            return;
        }
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
        let sources = [FsAssetSource::new(&engine), FsAssetSource::new(cx.scenes_dir)];
        let text = tp_scene::AssetSource::read_text(&sources[0], "prefabs/furniture.json").unwrap_or_default();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        let mut furniture: Vec<(String, tp_scene::ObjectDocument)> = value
            .get("prefabs")
            .unwrap_or(&value)
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, v)| Some((k.clone(), serde_json::from_value(v.clone()).ok()?)))
            .collect();
        furniture.sort_by(|a, b| a.0.cmp(&b.0));
        let mut vehicles: Vec<tp_scene::vehicles::VehicleEntry> = Vec::new();
        for s in &sources {
            for v in tp_scene::vehicles::scene_vehicles(s) {
                if !vehicles.iter().any(|w| w.name == v.name) {
                    vehicles.push(v);
                }
            }
        }
        self.props = Some(Props { furniture, vehicles });
    }

    /// What is in hand put down where the player aims (12 m at most): a piece of furniture on what is there, a vehicle where it fits.
    fn put_down(&mut self, cx: &mut GameContext) {
        let (Some(what), Some(props)) = (self.placing.clone(), self.props.as_ref()) else { return };
        let aim = self.aim(cx, 12.0);
        let Some(hit) = cx.world.reach(aim.from, aim.dir, aim.reach) else { return cx.toast("Nothing there to put it on") };
        // (turned to the player)
        let yaw = (-aim.dir.x).atan2(-aim.dir.z).to_degrees().rem_euclid(360.0);
        let (name, out) = match what {
            Placing::Prop(i) => {
                let Some((name, prefab)) = props.furniture.get(i) else { return };
                let on = match hit.target {
                    tp_world::WorldHitTarget::StaticObject(o) => cx.world.objects.get(o).map(|o| o.name.clone()),
                    _ => None,
                };
                let lit = name == "lantern" || name == "candelabra";
                let request = PlaceRequest {
                    point: hit.point,
                    prefab: tp_scene::PartsPrefab { size: None, parts: Vec::new() },
                    design: Some(Box::new(prefab.clone())),
                    material: None,
                    light: lit.then(|| PlaceLight { offset: [0.0, 0.25, 0.0], radius: 5.0, ..Default::default() }),
                    yaw,
                    name: None,
                    object: on,
                    dry_run: false,
                    clear: true,
                };
                (name.clone(), cx.world.apply_command(Command::Place(Box::new(request))))
            }
            Placing::Vehicle(i) => {
                let Some(v) = props.vehicles.get(i) else { return };
                let add = Command::AddVehicle { scene: v.scene.clone(), vehicle: v.id.clone(), name: None, near: hit.point, heading: yaw };
                (v.name.clone(), cx.world.apply_command(add))
            }
        };
        match out {
            CommandOutcome::Refused(why) => cx.toast(why),
            CommandOutcome::Placed(r) if !r.ok => cx.toast(r.reason.unwrap_or_else(|| "Not there".into())),
            _ => cx.toast(format!("{name} put down (LMB: another, P: done)")),
        }
    }

    /// The player's character made (again) at its start, at a clear place apart from the others.
    fn respawn(&mut self, cx: &mut GameContext, why: &str) {
        let Some((model, clip)) = self.model else { return };
        if let Some(p) = self.pilot.take() {
            p.leave(cx.world);
        }
        if let Some(g) = self.grabbed.take() {
            g.release(cx.world, cx.view.forward(), 0.0);
        }
        if let Some(t) = self.held_item.take() {
            t.put_away(cx.world);
        }
        self.held_sig = None;
        remove_character(cx.world, PLAYER);
        let (near, yaw) = self.home;
        let feet = cx.world.spawn_place(near, 1.0, 24.0).unwrap_or(near);
        self.down = 0.0;
        match spawn_character(cx.world, PLAYER, model, Some(clip), feet, yaw) {
            Ok(()) => {
                self.player = Some(CharacterController::new(PLAYER));
                self.sync_held_visual(cx.world);
                cx.toast(why);
            }
            Err(e) => {
                self.player = None;
                cx.toast(format!("No character ({e}): free camera"));
            }
        }
    }

    /// The player's character looked after: up again after three seconds down, made again when it fell out of the world or is no more.
    fn look_after(&mut self, cx: &mut GameContext) {
        if self.player.is_none() || self.pilot.is_some() {
            self.down = 0.0;
            return;
        }
        let dt = tp_world::FIXED_DT;
        match character_state(cx.world, PLAYER) {
            Some(s) if s.feet.y < cx.world.kill_y + 1.0 => self.respawn(cx, "Fallen out of the world: back at the start"),
            Some(s) if s.limp => {
                self.down += dt;
                if self.down > 3.0 {
                    self.down = 0.0;
                    if let Err(why) = set_limp(cx.world, PLAYER, false, DVec3::ZERO) {
                        cx.toast(why);
                    }
                }
            }
            Some(_) => self.down = 0.0,
            None => {
                self.down += dt;
                if self.down > 1.0 {
                    self.respawn(cx, "Back at the start");
                }
            }
        }
    }

    /// Synchronize the 3D voxel tool carried in Erika's hand with the active hotbar slot.
    fn sync_held_visual(&mut self, world: &mut tp_world::VoxelWorld) {
        let should_hold = self.player.is_some() && self.pilot.is_none() && self.grabbed.is_none();
        let wanted = if should_hold {
            self.inventory.active_held().map(|(kind, mat)| {
                let look = self.inventory.torch_look;
                (kind, mat.map(str::to_string), look.radius_m, look.warmth)
            })
        } else {
            None
        };
        if self.held_sig == wanted && self.held_item.as_ref().is_some_and(|h| world.objects.contains_key(h.object)) {
            return;
        }
        if let Some(old) = self.held_item.take() {
            old.put_away(world);
        }
        self.held_sig = wanted.clone();
        if let Some((kind, mat, ..)) = wanted {
            if let Ok(h) = hold_tool(world, PLAYER, kind, mat.as_deref(), &self.inventory.torch_look) {
                self.held_item = Some(h);
            }
        }
    }

    /// With others: this player's tool in hand and its swings as its public state; the others' tools made in their characters' hands
    /// as their states say, posed there after each step, swung when they swing.
    fn sync_others(&mut self, cx: &mut GameContext) {
        if cx.players().is_empty() {
            return;
        }
        // (who came, who left)
        let now = cx.players().to_vec();
        if let Some(before) = self.seen.replace(now.clone()) {
            let me = cx.me();
            let told = |l: &[(u32, String)], of: &[(u32, String)]| l.iter().find(|(h, _)| *h != me && !of.iter().any(|(k, _)| k == h)).map(|p| p.1.clone());
            if let Some(n) = told(&now, &before) {
                cx.toast(format!("{n} joined"));
            } else if let Some(n) = told(&before, &now) {
                cx.toast(format!("{n} left"));
            }
        }
        let mine = match &self.held_sig {
            Some((kind, mat, radius, warmth)) => serde_json::json!({ "tool": kind.name(), "mat": mat, "torch": [radius, warmth], "swings": self.swings }),
            None => serde_json::json!({ "swings": self.swings }),
        };
        cx.set_public(mine);
        let me = cx.me();
        let others: Vec<u32> = cx.players().iter().map(|(h, _)| *h).filter(|h| *h != me).collect();
        self.others.retain(|h, o| {
            let keep = others.contains(h);
            if !keep {
                if let Some(t) = o.held.take() {
                    t.put_away(cx.world);
                }
            }
            keep
        });
        for h in others {
            let actor = cx.actor_of(h, PLAYER);
            let public = cx.public_of(h).cloned().unwrap_or_default();
            let tool = public.get("tool").and_then(|t| t.as_str()).and_then(HeldKind::from_name);
            let mat = public.get("mat").and_then(|m| m.as_str()).map(str::to_string);
            let torch = public.get("torch").and_then(|t| t.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()).unwrap_or_default();
            let swings = public.get("swings").and_then(|s| s.as_u64()).unwrap_or(0);
            let there = cx.world.model_actors.index_of(&actor).is_some();
            let sig = if there { format!("{tool:?}/{mat:?}/{torch:?}") } else { String::new() };
            let o = self.others.entry(h).or_insert(OtherTool { sig: String::new(), held: None, swings });
            if o.sig != sig || o.held.as_ref().is_some_and(|t| !cx.world.objects.contains_key(t.object)) {
                if let Some(t) = o.held.take() {
                    t.put_away(cx.world);
                }
                o.sig = sig;
                if let (Some(kind), true) = (tool, there) {
                    let mut look = self.inventory.torch_look;
                    if let [r, w] = torch[..] {
                        (look.radius_m, look.warmth) = (r, w);
                    }
                    o.held = hold_tool(cx.world, &actor, kind, mat.as_deref(), &look).ok();
                }
            }
            if let Some(t) = o.held.as_mut() {
                if swings > o.swings {
                    t.trigger_swing();
                }
                if !t.after_step(cx.world) {
                    if let Some(t) = o.held.take() {
                        t.put_away(cx.world);
                    }
                    o.sig.clear();
                }
            }
            o.swings = swings;
        }
    }

    /// The ray of the player's tools: from its character toward what the view is on (`reach` m at most), the free camera's own without one.
    fn aim(&self, cx: &mut GameContext, reach: f64) -> Aim {
        aim(cx.world, &cx.view, self.player.is_some().then_some(PLAYER), reach)
    }

    /// Execute the active hotbar tool along the player's aim.
    fn use_held(&mut self, cx: &mut GameContext) {
        let Some(tool) = self.inventory.active_tool().cloned() else { return };
        if let Some(h) = self.held_item.as_mut() {
            h.trigger_swing();
            self.swings += 1;
        }
        let reach = match tool {
            Tool::Explode { .. } | Tool::Shoot { .. } => 80.0,
            Tool::Ignite { .. } | Tool::Water { .. } => 24.0,
            _ => 8.0,
        };
        let aim = self.aim(cx, reach);
        if let Tool::Build { material, .. } = &tool {
            let block_m = self.inventory.block_size_m;
            if self.construction.as_ref().is_none_or(|k| cx.world.reach(aim.from, aim.dir, aim.reach).is_some_and(|h| !k.holds(h.point))) {
                let Some(h) = cx.world.reach(aim.from, aim.dir, aim.reach) else { return };
                match Construction::new(cx.world, None, h.point, material) {
                    Ok(k) => self.construction = Some(k),
                    Err(why) => return cx.toast(why),
                }
            }
            if let Some(k) = &self.construction {
                if let Err(why) = k.place_block(cx.world, &aim, block_m, material) {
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
            ToolOutcome::Torch(_) => cx.toast("Placed 64 cm torch"),
            _ => {}
        }
    }

    /// Fire the driven tank's main cannon along the view.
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

    /// Enter or exit the nearest vehicle (`E`).
    fn toggle_vehicle(&mut self, cx: &mut GameContext) {
        if let Some(p) = self.pilot.take() {
            let name = p.vehicle.name.clone();
            let out = p.leave(cx.world);
            if self.player.is_some() && character_state(cx.world, PLAYER).is_some() {
                self.player = Some(CharacterController::new(PLAYER));
            } else if let Some(at) = out {
                self.free = Some(View { eye: at + DVec3::Y * 1.6, ..cx.view });
            }
            self.sync_held_visual(cx.world);
            return cx.toast(format!("Exited {name}"));
        }
        let from = character_state(cx.world, PLAYER).map_or(cx.view.eye, |s| s.feet + DVec3::Y);
        let Some(v) = nearest_vehicle(cx.world, from, if self.player.is_some() { 4.0 } else { 8.0 }) else {
            return cx.toast("No vehicle nearby");
        };
        let rider = self.player.as_ref().map(|_| PLAYER);
        match Pilot::enter(cx.world, v, rider) {
            Ok(p) => {
                cx.toast(format!("Driving {} (E to exit)", p.vehicle.name));
                self.pilot = Some(p);
                self.sync_held_visual(cx.world);
            }
            Err(why) => cx.toast(why),
        }
    }

    /// Apply a live weather preset (`Clear`, `Rain`, `Storm`, `Snow`, `Blizzard`).
    fn apply_weather_preset(&mut self, cx: &mut GameContext, preset: WeatherPreset) {
        let eye = cx.view.eye;
        let mut cmd = preset.command_at([eye.x, eye.z], self.weather_ui.heavy_storm);
        if let Some(ev) = cmd.event.as_mut() {
            ev.fade = Some(self.weather_ui.fade_s);
        }
        cx.world.apply_command(Command::Weather(cmd));
        self.weather_ui.synced = false;
        if let Some(idx) = PRESETS.iter().position(|p| p.name().eq_ignore_ascii_case(preset.label())) {
            self.weather_ui.preset_idx = idx;
        }
        cx.toast(format!("Weather: {}", preset.label()));
    }

    /// Send an approaching storm front 10 km ahead of the player's camera heading.
    fn send_storm_front(&mut self, cx: &mut GameContext) {
        let fwd = cx.view.forward();
        let horiz = DVec3::new(fwd.x, 0.0, fwd.z).normalize_or(DVec3::NEG_Z);
        let start = DVec3::new(cx.view.eye.x, 0.0, cx.view.eye.z) + horiz * 10_000.0;
        let dir = (-horiz.z).atan2(-horiz.x);
        let ev = WeatherEvent {
            fade: Some(25.0),
            fields: WeatherFields {
                clouds: Some(1.0),
                storm: Some(0.95),
                rain: Some(0.90),
                snow: Some(0.0),
                wind: Some(18.0),
                sea: Some(3.5),
                gust: Some(0.7),
                ..Default::default()
            },
            front: Some(WeatherFront {
                dir: Some(dir),
                speed: Some(18.0),
                from: Some([start.x, start.z]),
                ahead: Some(7_000.0),
                behind: Some(10_000.0),
                rim: Some(4_000.0),
                shelf: Some(1_800.0),
                drop: Some(550.0),
                tiers: Some(3.0),
                cells: Some(7_000.0),
                gaps: Some(0.3),
                anvil: Some(9_000.0),
                length: Some(0.0),
                wobble: Some(900.0),
                bend: Some(7_000.0),
                ..Default::default()
            }),
            lightning: Some(WeatherLightning {
                rate: Some(1.0),
                ground: Some(0.4),
                radius: Some(1.2),
                length: Some(24_000.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        cx.world.apply_command(Command::Weather(WeatherCommand {
            event: Some(ev),
            clear: false,
            drop_fronts: true,
        }));
        cx.toast("Approaching storm front spawned 10 km ahead!");
    }

    fn send_weather_field(&self, world: &mut tp_world::VoxelWorld, fields: WeatherFields, fade: f64) {
        let ev = WeatherEvent {
            fade: Some(fade),
            fields,
            ..Default::default()
        };
        world.apply_command(Command::Weather(WeatherCommand {
            event: Some(ev),
            clear: false,
            drop_fronts: false,
        }));
    }

    fn any_panel_open(&self) -> bool {
        self.inventory_open || self.weather_ui.open
    }

    fn draw_inventory_window(&mut self, ctx: &egui::Context, cx: &mut GameContext) {
        self.read_props(cx);
        let mut chosen: Option<Placing> = None;
        let mut open = self.inventory_open;
        egui::Window::new("Inventory & Tools (I)")
            .open(&mut open)
            .resizable(true)
            .default_width(500.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, -24.0])
            .show(ctx, |ui| {
                ui.label(egui::RichText::new("Hotbar (click a slot to select, then pick any tool or block below)").small());
                ui.horizontal_wrapped(|ui| {
                    for i in 0..HOTBAR_SLOTS {
                        let selected = i == self.inventory.selected;
                        let label = match &self.inventory.hotbar[i] {
                            Some(s) => format!("{}: {}", i + 1, s.name),
                            None => format!("{}: —", i + 1),
                        };
                        let btn = egui::Button::new(label).fill(if selected {
                            egui::Color32::from_rgb(198, 134, 34)
                        } else {
                            egui::Color32::from_gray(44)
                        });
                        if ui.add(btn).clicked() {
                            self.inventory.select(i);
                            self.sync_held_visual(cx.world);
                        }
                    }
                });
                ui.separator();

                ui.label(egui::RichText::new("Tools & Weapons").strong());
                ui.horizontal_wrapped(|ui| {
                    for idx in 0..self.inventory.catalog.len() {
                        let item = &self.inventory.catalog[idx];
                        if !matches!(item.category, ItemCategory::Tool | ItemCategory::Weapon) {
                            continue;
                        }
                        let [r, g, b] = item.swatch;
                        let text = format!("[{}] {}", item.badge, item.name);
                        let btn = egui::Button::new(text).stroke(egui::Stroke::new(1.5, egui::Color32::from_rgb(r, g, b)));
                        if ui.add(btn).clicked() {
                            let target = self.inventory.selected;
                            self.inventory.equip_from_catalog(idx, target);
                            self.sync_held_visual(cx.world);
                        }
                    }
                });
                ui.separator();

                ui.label(egui::RichText::new("Building Blocks").strong());
                ui.horizontal_wrapped(|ui| {
                    for idx in 0..self.inventory.catalog.len() {
                        let item = &self.inventory.catalog[idx];
                        if item.category != ItemCategory::Block {
                            continue;
                        }
                        let [r, g, b] = item.swatch;
                        let fill = egui::Color32::from_rgb(r, g, b);
                        let lum = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
                        let text_col = if lum > 140.0 { egui::Color32::BLACK } else { egui::Color32::WHITE };
                        let label = item.name.trim_end_matches(" Block");
                        let btn = egui::Button::new(egui::RichText::new(label).color(text_col).strong()).fill(fill);
                        if ui.add(btn).clicked() {
                            let target = self.inventory.selected;
                            self.inventory.equip_from_catalog(idx, target);
                            self.sync_held_visual(cx.world);
                        }
                    }
                });
                ui.separator();

                if let Some(props) = &self.props {
                    ui.label(egui::RichText::new("Put down (then LMB in the world)").strong());
                    ui.horizontal_wrapped(|ui| {
                        for (i, (name, _)) in props.furniture.iter().enumerate() {
                            if ui.button(name.replace('-', " ")).clicked() {
                                chosen = Some(Placing::Prop(i));
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        for (i, v) in props.vehicles.iter().enumerate() {
                            if ui.button(format!("{} ({})", v.name, v.kind)).clicked() {
                                chosen = Some(Placing::Vehicle(i));
                            }
                        }
                    });
                    ui.separator();
                }

                ui.label(egui::RichText::new("Active Tool & Torch Settings").strong());
                if let Some(slot) = self.inventory.active_mut() {
                    match &mut slot.tool {
                        Tool::Dig { radius } => {
                            ui.add(egui::Slider::new(radius, DIG_RADIUS.range()).suffix(" m").text("Dig Radius"));
                        }
                        Tool::Explode { radius, .. } => {
                            ui.add(egui::Slider::new(radius, BLAST_RADIUS.range()).suffix(" m").text("Blast Radius"));
                        }
                        Tool::Build { .. } => {
                            ui.add(egui::Slider::new(&mut self.inventory.block_size_m, 0.10..=0.50).suffix(" m").text("Block Size"));
                        }
                        _ => {}
                    }
                }
                let mut torch_changed = false;
                torch_changed |= ui
                    .add(egui::Slider::new(&mut self.inventory.torch_look.radius_m, 2.0..=14.0).suffix(" m").text("Torch Light"))
                    .changed();
                torch_changed |= ui
                    .add(egui::Slider::new(&mut self.inventory.torch_look.warmth, 0.0..=1.0).text("Torch Warmth"))
                    .changed();
                if torch_changed {
                    self.inventory.sync_torch_look();
                    self.sync_held_visual(cx.world);
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Undo (Z)").clicked() {
                        match undo(cx.world) {
                            Ok(id) => cx.toast(format!("Undid #{id}")),
                            Err(why) => cx.toast(why),
                        }
                    }
                    if ui.button("Redo (Y)").clicked() {
                        match redo(cx.world) {
                            Ok(id) => cx.toast(format!("Redid #{id}")),
                            Err(why) => cx.toast(why),
                        }
                    }
                    if ui.button("Toggle 1st / 3rd Person (V)").clicked() {
                        self.rig.mode = if self.rig.mode == ViewMode::ThirdPerson { ViewMode::FirstPerson } else { ViewMode::ThirdPerson };
                    }
                });
            });
        self.inventory_open = open;
        if chosen.is_some() {
            self.placing = chosen;
            self.inventory_open = false;
            cx.set_cursor_captured(true);
            cx.toast("LMB puts it down where you aim, P lets go");
        }
    }

    fn draw_weather_window(&mut self, ctx: &egui::Context, cx: &mut GameContext) {
        let t = cx.world.weather_time();
        let eye = cx.view.eye;
        // (changed by another player, or by its scene: the panel shows the world's)
        if self.weather_rev != cx.world.scene_weather.revision {
            self.weather_rev = cx.world.scene_weather.revision;
            self.weather_ui.synced = false;
        }
        self.weather_ui.sun_override = cx.world.sun_hour.is_some();
        if let Some(h) = cx.world.sun_hour {
            self.weather_ui.sun_hour = h;
        }
        if !self.weather_ui.synced {
            let s = cx.world.scene_weather.state(t);
            self.weather_ui.clouds = s.clouds.clamp(0.0, 1.0);
            self.weather_ui.storm = s.storm.clamp(0.0, 1.0);
            self.weather_ui.rain = s.rain.clamp(0.0, 1.0);
            self.weather_ui.snow = s.snow.clamp(0.0, 1.0);
            self.weather_ui.wind = s.wind.clamp(0.0, 40.0);
            self.weather_ui.wind_dir_deg = s.wind_dir.to_degrees().rem_euclid(360.0);
            self.weather_ui.sea_swell = cx.world.scene_weather.sea(t).gain.clamp(0.0, 6.0);
            self.weather_ui.lying_snow_cm = cx.world.scene_weather.snow_depth(t).clamp(0.0, 30.0);
            self.weather_ui.synced = true;
        }
        let local = cx.world.scene_weather.state_at(eye.x, eye.z, t);
        let lying_now = cx.world.scene_weather.snow_depth(t);
        let fires = cx.world.fire.len();

        let mut open = self.weather_ui.open;
        let mut chosen_preset: Option<WeatherPreset> = None;
        let mut spawn_front = false;
        let mut pending_fields: Vec<(WeatherFields, f64)> = Vec::new();
        let mut sun_change: Option<Option<f32>> = None;

        egui::Window::new("Weather & Atmosphere (M)")
            .open(&mut open)
            .resizable(true)
            .default_width(380.0)
            .anchor(egui::Align2::RIGHT_TOP, [-12.0, 12.0])
            .show(ctx, |ui| {
                ui.label(format!(
                    "Here: clouds {:.0}% | rain {:.1} mm/h | snow {:.1} cm/h | wind {:.0} m/s | lying snow {:.1} cm | fire {} bricks",
                    local.clouds * 100.0,
                    rain_rate(local.rain),
                    snow_rate(local.snow),
                    local.wind,
                    lying_now,
                    fires,
                ));
                ui.separator();

                ui.label(egui::RichText::new("Presets").strong());
                ui.horizontal_wrapped(|ui| {
                    for preset in WeatherPreset::ALL {
                        if ui.button(preset.label()).clicked() {
                            chosen_preset = Some(preset);
                        }
                    }
                });
                ui.checkbox(&mut self.weather_ui.heavy_storm, "Heavy storm with lightning");
                ui.add(egui::Slider::new(&mut self.weather_ui.fade_s, 0.0..=30.0).step_by(1.0).suffix(" s").text("Transition Fade"));
                if ui.button("Bring Approaching Storm Front (10 km ahead)").clicked() {
                    spawn_front = true;
                }
                ui.separator();

                ui.label(egui::RichText::new("Time of Day").strong());
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut self.weather_ui.sun_override, "Sun Hour").changed() {
                        sun_change = Some(self.weather_ui.sun_override.then_some(self.weather_ui.sun_hour));
                    }
                    if self.weather_ui.sun_override
                        && ui.add(egui::Slider::new(&mut self.weather_ui.sun_hour, 0.0..=24.0).suffix(" h")).changed()
                    {
                        sun_change = Some(Some(self.weather_ui.sun_hour));
                    }
                });
                ui.separator();

                ui.label(egui::RichText::new("Live Controls (applied on release)").strong());
                let fade = self.weather_ui.fade_s;
                let released = |r: &egui::Response| r.drag_stopped() || (r.changed() && !r.dragged());
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.clouds, 0.0..=1.0).text("Clouds"))) {
                    pending_fields.push((WeatherFields { clouds: Some(self.weather_ui.clouds), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.storm, 0.0..=1.0).text("Storm"))) {
                    pending_fields.push((WeatherFields { storm: Some(self.weather_ui.storm), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.rain, 0.0..=1.0).text("Rain"))) {
                    pending_fields.push((WeatherFields { rain: Some(self.weather_ui.rain), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.snow, 0.0..=1.0).text("Snow"))) {
                    pending_fields.push((WeatherFields { snow: Some(self.weather_ui.snow), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.wind, 0.0..=40.0).suffix(" m/s").text("Wind"))) {
                    pending_fields.push((WeatherFields { wind: Some(self.weather_ui.wind), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.wind_dir_deg, 0.0..=360.0).suffix("°").text("Wind Dir"))) {
                    pending_fields.push((
                        WeatherFields { wind_dir: Some(self.weather_ui.wind_dir_deg.to_radians()), ..Default::default() },
                        fade,
                    ));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.sea_swell, 0.0..=6.0).text("Sea Swell"))) {
                    pending_fields.push((WeatherFields { sea: Some(self.weather_ui.sea_swell), ..Default::default() }, fade));
                }
                if released(&ui.add(egui::Slider::new(&mut self.weather_ui.lying_snow_cm, 0.0..=30.0).suffix(" cm").text("Lying Snow"))) {
                    pending_fields.push((WeatherFields { lying: Some(self.weather_ui.lying_snow_cm), ..Default::default() }, 0.0));
                }
            });

        self.weather_ui.open = open;
        if let Some(p) = chosen_preset {
            self.apply_weather_preset(cx, p);
        }
        if spawn_front {
            self.send_storm_front(cx);
        }
        for (fields, fade) in pending_fields {
            self.send_weather_field(cx.world, fields, fade);
        }
        if let Some(h) = sun_change {
            cx.set_sun_hour(h);
        }
    }
}

impl Game for Demo {
    fn scene_loaded(&mut self, scene: &str, loaded: &mut tp_scene::LoadedScene) -> Result<(), String> {
        self.course = (scene == COURSE).then(|| Course::of(&loaded.description));
        Ok(())
    }

    fn init(&mut self, cx: &mut GameContext) {
        // (a session after another: nothing held of the world before)
        let (alone, nickname, said, course) = (self.alone.take(), std::mem::take(&mut self.nickname), self.said.take(), self.course.take());
        *self = Demo { alone, nickname, course, started: true, ..Default::default() };
        let ahead = DVec3::new(cx.view.forward().x, 0.0, cx.view.forward().z).normalize_or_zero() * 3.0;
        // (each player of a game with others a metre and a half to the right of the one before: never born inside another)
        let side = DVec3::new(-ahead.z, 0.0, ahead.x).normalize_or_zero() * 1.5 * f64::from(cx.me());
        // (where its server, or its world's save, has it start; else ahead of the camera)
        let start = cx.start().clone();
        let (feet, heading) = start.at.unwrap_or_else(|| {
            let feet = cx.world.find_spawn(cx.view.eye.x + ahead.x + side.x, cx.view.eye.z + ahead.z + side.z, 0.04);
            (feet, ahead.x.atan2(ahead.z).to_degrees())
        });
        self.home = (feet, heading);
        if let Some(k) = start.kept.as_object() {
            let n = |k: Option<&serde_json::Value>| k.and_then(|v| v.as_f64());
            self.inventory.select(n(k.get("slot")).unwrap_or(0.0) as usize);
            self.inventory.block_size_m = n(k.get("block")).unwrap_or(self.inventory.block_size_m).clamp(0.10, 0.50);
            if let Some(t) = k.get("torch").and_then(|t| t.as_array()) {
                self.inventory.torch_look.radius_m = n(t.first()).unwrap_or(self.inventory.torch_look.radius_m).clamp(2.0, 14.0);
                self.inventory.torch_look.warmth = n(t.get(1)).unwrap_or(self.inventory.torch_look.warmth).clamp(0.0, 1.0);
                self.inventory.sync_torch_look();
            }
        }
        self.model = Self::model(cx);
        match self.model {
            Some((model, clip)) => {
                match spawn_character(cx.world, PLAYER, model, Some(clip), feet, heading) {
                    Ok(()) => {
                        self.player = Some(CharacterController::new(PLAYER));
                        self.sync_held_visual(cx.world);
                        let hello = if start.returning { "Welcome back! " } else { "" };
                        cx.toast(format!("{hello}WASD/Space/Shift | 1-9 or Wheel tools | I Inventory | M Weather | V View | E Vehicle | R Start"));
                    }
                    Err(why) => cx.toast(format!("No character ({why}): free camera")),
                }
            }
            None => cx.toast("No character model found: free camera"),
        }
        self.free = Some(cx.view);
        if let Some(line) = said {
            cx.toast_for(line, 8.0);
        }
    }

    /// The server does not answer, refuses this player, or its scene is not here: the demo's own scene alone, the reason said there.
    fn start_failed(&mut self, why: &str) -> Option<Session> {
        // (the scene asked for on the command line does not load: an error, nothing played instead)
        let alone = self.alone.clone().filter(|_| std::mem::replace(&mut self.started, false))?;
        eprintln!("exploration-demo: {why}");
        self.said = Some(format!("{why}: playing alone"));
        Some(alone)
    }

    fn on_lost(&mut self, cx: &mut GameContext) {
        let line = self.notice(&Notice::ServerGone).unwrap_or_default();
        match self.alone.clone() {
            Some(s) => {
                self.said = Some(format!("{line}: playing alone"));
                cx.play(s);
            }
            None => cx.toast_for(line, 30.0),
        }
    }

    fn on_invited(&mut self, cx: &mut GameContext, address: &str) {
        cx.toast_for(format!("Joining {address}…"), 10.0);
        let net = NetMode::Join { address: address.to_string(), nickname: self.nickname.clone() };
        cx.play(Session { scene: String::new(), net, save: None });
    }

    fn fixed_update(&mut self, cx: &mut GameContext) {
        let c = cx.controls;
        if let Some(g) = &self.grabbed {
            // (held along the view from the character's eyes: what it aims at may be the body held)
            let from = eyes_of(cx.world, PLAYER).filter(|_| self.player.is_some()).unwrap_or(cx.view.eye);
            g.hold(cx.world, &Aim { from, dir: cx.view.forward(), reach: 0.0 });
        }
        if let (Some(course), Some(ch)) = (&self.course, &mut self.player) {
            course.limit(ch);
        }
        let result = match (&mut self.pilot, &mut self.player) {
            (Some(p), _) => p.before_step(cx.world, &c, tp_world::FIXED_DT),
            (None, Some(ch)) => ch.before_step(cx.world, &c),
            (None, None) => Ok(()),
        };
        if let Err(why) = result {
            // (out of its vehicle: on its feet again; its character gone: made again a moment later)
            if self.pilot.take().is_some() && self.player.is_some() {
                self.player = Some(CharacterController::new(PLAYER));
                self.sync_held_visual(cx.world);
            }
            if self.down == 0.0 {
                cx.toast(why);
            }
        }
        self.look_after(cx);
    }

    fn after_step(&mut self, cx: &mut GameContext) {
        if let Some(p) = self.pilot.as_mut() {
            p.after_step(cx.world);
        } else if let Some(ch) = self.player.as_mut() {
            ch.after_step(cx.world);
        }
        self.sync_others(cx);
        // (what is kept with this player: given back when it returns)
        let look = self.inventory.torch_look;
        cx.keep(serde_json::json!({ "slot": self.inventory.selected, "block": self.inventory.block_size_m, "torch": [look.radius_m, look.warmth] }));
        // Keep third-person held tool snapped to Erika's hand after every physics step.
        if self.rig.mode == ViewMode::ThirdPerson {
            if let Some(h) = self.held_item.take() {
                if h.after_step(cx.world) {
                    self.held_item = Some(h);
                } else {
                    h.put_away(cx.world);
                    self.held_sig = None;
                }
            }
        }
    }

    fn frame_update(&mut self, cx: &mut GameContext, dt: f64) -> Option<View> {
        self.thunder.retain_mut(|(left, _)| {
            *left -= dt;
            *left > 0.0
        });
        if let Some(h) = self.held_item.as_mut() {
            h.tick_gesture(dt);
        }
        for o in self.others.values_mut() {
            if let Some(h) = o.held.as_mut() {
                h.tick_gesture(dt);
            }
        }
        if self.fire_cooldown > 0.0 {
            self.fire_cooldown = (self.fire_cooldown - dt).max(0.0);
        }
        // Rapid fire / continuous spray while LMB is held for rifle, flamethrower, or water hose.
        if self.firing_held && !self.any_panel_open() && self.pilot.is_none() && self.grabbed.is_none() && self.fire_cooldown <= 0.0 {
            let rate = match self.inventory.active_tool() {
                Some(Tool::Shoot { .. }) => Some(0.11),
                Some(Tool::Ignite { .. } | Tool::Water { .. }) => Some(0.18),
                _ => None,
            };
            if let Some(interval) = rate {
                self.fire_cooldown = interval;
                self.use_held(cx);
            }
        }

        let (yaw, pitch) = (cx.controls.yaw, cx.controls.pitch);
        let next_view = if let Some(p) = &self.pilot {
            let v = p.view_at(cx.world, cx.alpha)?;
            Some(self.rig.chase(cx.world, p.vehicle.object, v.target, v.distance, yaw, pitch, dt))
        } else if let Some(ch) = &self.player {
            let feet = ch.feet(cx.alpha).or_else(|| character_state(cx.world, PLAYER).map(|s| s.feet))?;
            cx.settings.part_plants = true;
            // (the leaves and twigs the camera goes through do not hide the player)
            cx.settings.clear_plants = Some(if self.rig.mode == ViewMode::FirstPerson { ClearPlants::EYES } else { ClearPlants::BEHIND });
            Some(self.rig.view(cx.world, PLAYER, feet, yaw, pitch, dt))
        } else {
            let c = cx.controls;
            let free = self.free.get_or_insert(cx.view);
            let speed = if c.sprint { 24.0 } else { 6.0 } * dt;
            let v = View { eye: free.eye, yaw, pitch };
            let right = DVec3::new(yaw.cos(), 0.0, yaw.sin());
            free.eye += (v.forward() * c.forward + right * c.right + DVec3::Y * f64::from(u8::from(c.jump))) * speed;
            (free.yaw, free.pitch) = (yaw, pitch);
            Some(*free)
        };
        self.last_view = next_view;

        // Pose held voxel tool cleanly in front of the camera when in First-Person mode.
        if self.rig.mode == ViewMode::FirstPerson {
            if let (Some(v), Some(h)) = (next_view, self.held_item.as_ref()) {
                let fwd = v.forward();
                let right = DVec3::new(v.yaw.cos(), 0.0, v.yaw.sin()).normalize_or(DVec3::X);
                let up = right.cross(fwd).normalize_or(DVec3::Y);
                let _ = h.pose_first_person(cx.world, v.eye, fwd, right, up, cx.world.time_s);
            }
        }
        next_view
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

    fn on_scroll(&mut self, cx: &mut GameContext, delta_y: f64) {
        if self.any_panel_open() {
            return;
        }
        let step = if delta_y > 0.0 { -1 } else { 1 };
        self.inventory.scroll(step);
        self.sync_held_visual(cx.world);
        if let Some(s) = self.inventory.active() {
            cx.toast(format!("{}: {}", self.inventory.selected + 1, s.name));
        }
    }

    fn on_key(&mut self, cx: &mut GameContext, key: KeyCode, pressed: bool) {
        if !pressed {
            return;
        }
        let digits = [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
        ];
        if let Some(k) = digits.iter().position(|&d| d == key) {
            self.inventory.select(k);
            self.placing = None;
            self.sync_held_visual(cx.world);
            return;
        }
        match key {
            KeyCode::KeyR => {
                if self.player.is_some() || self.model.is_some() {
                    self.respawn(cx, "Back at the start");
                }
            }
            KeyCode::KeyP => {
                if self.placing.take().is_some() {
                    cx.toast("Nothing in hand to put down");
                }
            }
            KeyCode::KeyI | KeyCode::Tab => {
                self.inventory_open = !self.inventory_open;
                cx.set_cursor_captured(!self.any_panel_open());
            }
            KeyCode::KeyM => {
                self.weather_ui.open = !self.weather_ui.open;
                if self.weather_ui.open {
                    self.weather_ui.synced = false;
                }
                cx.set_cursor_captured(!self.any_panel_open());
            }
            // (it let the cursor go; an open panel it closes, the cursor taken again)
            KeyCode::Escape if self.any_panel_open() => {
                (self.inventory_open, self.weather_ui.open) = (false, false);
                cx.set_cursor_captured(true);
            }
            KeyCode::KeyE => self.toggle_vehicle(cx),
            KeyCode::KeyT => {
                // Quick-equip the Torch slot (8) if not already selected, else toggle back to Pickaxe (1).
                let next = if self.inventory.active().is_some_and(|s| s.held == HeldKind::Torch) { 0 } else { 7 };
                self.inventory.select(next);
                self.sync_held_visual(cx.world);
            }
            KeyCode::KeyG => match self.grabbed.take() {
                Some(g) => {
                    g.release(cx.world, cx.view.forward(), 0.0);
                    self.sync_held_visual(cx.world);
                }
                None => {
                    let aim = self.aim(cx, 6.0);
                    match grab(cx.world, &aim) {
                        Ok(g) => {
                            self.grabbed = Some(g);
                            self.sync_held_visual(cx.world);
                        }
                        Err(why) => cx.toast(why),
                    }
                }
            },
            KeyCode::KeyV => {
                self.rig.mode = if self.rig.mode == ViewMode::ThirdPerson { ViewMode::FirstPerson } else { ViewMode::ThirdPerson };
                if self.rig.mode == ViewMode::ThirdPerson {
                    if let Some(h) = self.held_item.as_ref() {
                        let _ = h.after_step(cx.world);
                    }
                }
            }
            KeyCode::BracketLeft | KeyCode::BracketRight => {
                let n = PRESETS.len();
                self.weather_ui.preset_idx = if key == KeyCode::BracketRight {
                    (self.weather_ui.preset_idx + 1) % n
                } else {
                    (self.weather_ui.preset_idx + n - 1) % n
                };
                let preset = PRESETS[self.weather_ui.preset_idx];
                match set_weather(cx.world, preset) {
                    Ok(()) => {
                        self.weather_ui.synced = false;
                        cx.toast(format!("Weather: {}", preset.name()));
                    }
                    Err(why) => cx.toast(why),
                }
            }
            KeyCode::Minus | KeyCode::Equal => {
                let name = self.inventory.active().map_or("", |s| s.name.as_str()).to_string();
                if let Some(r) = self.inventory.scale_active_size(if key == KeyCode::Equal { 1.25 } else { 0.8 }) {
                    cx.toast(format!("{name}: {r:.2} m"));
                }
            }
            KeyCode::F11 => {
                let on = !cx.fullscreen();
                cx.set_fullscreen(on);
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
        if button == MouseButton::Left {
            self.firing_held = pressed;
            if !pressed {
                return;
            }
        } else {
            return;
        }
        if self.any_panel_open() {
            return;
        }
        if self.pilot.is_some() {
            return self.fire_gun(cx);
        }
        if self.placing.is_some() {
            self.firing_held = false;
            return self.put_down(cx);
        }
        match self.grabbed.take() {
            Some(g) => {
                g.release(cx.world, cx.view.forward(), THROW);
                self.sync_held_visual(cx.world);
            }
            None => {
                self.fire_cooldown = 0.14;
                self.use_held(cx);
            }
        }
    }

    fn opening(&mut self, ctx: &egui::Context, at: &Opening) -> bool {
        const TOLD: [&str; 7] =
            ["The scene is read", "The land is drawn", "The world is made", "The server is asked what changed", "The world is put back", "It starts", "A look around"];
        let stage = at.stage as usize;
        egui::Area::new(egui::Id::new("demo-opening")).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.label(egui::RichText::new(TOLD[stage]).size(18.0));
                ui.add(egui::ProgressBar::new((stage as f32 + at.part) / TOLD.len() as f32).desired_width(360.0));
            });
        });
        true
    }

    fn ui(&mut self, ctx: &egui::Context, cx: &mut GameContext) {
        // 1. Top-left status & quick-menu buttons (Inventory / Weather / View).
        egui::Area::new(egui::Id::new("demo-status"))
            .anchor(egui::Align2::LEFT_TOP, [12.0, 12.0])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(self.inventory_open, "Inventory (I)").clicked() {
                            self.inventory_open = !self.inventory_open;
                            cx.set_cursor_captured(!self.any_panel_open());
                        }
                        if ui.selectable_label(self.weather_ui.open, "Weather (M)").clicked() {
                            self.weather_ui.open = !self.weather_ui.open;
                            if self.weather_ui.open {
                                self.weather_ui.synced = false;
                            }
                            cx.set_cursor_captured(!self.any_panel_open());
                        }
                        // (hosting on Steam: its friends online, invited by a click)
                        #[cfg(feature = "steam")]
                        if cx.me() == 0 && !cx.players().is_empty() {
                            ui.menu_button("Invite", |ui| match cx.steam_friends() {
                                Ok(friends) => {
                                    for f in friends.iter().filter(|f| f.online).take(24) {
                                        if ui.button(&f.name).clicked() {
                                            match cx.steam_invite(f.id) {
                                                Ok(()) => cx.toast(format!("{} invited", f.name)),
                                                Err(why) => cx.toast(why),
                                            }
                                            ui.close();
                                        }
                                    }
                                }
                                Err(why) => {
                                    ui.label(why);
                                }
                            });
                        }
                        let view_lbl = if self.rig.mode == ViewMode::FirstPerson { "1st Person (V)" } else { "3rd Person (V)" };
                        if ui.button(view_lbl).clicked() {
                            self.rig.mode = if self.rig.mode == ViewMode::ThirdPerson {
                                ViewMode::FirstPerson
                            } else {
                                ViewMode::ThirdPerson
                            };
                        }
                    });
                    let eye = cx.view.eye;
                    let wstate = cx.world.scene_weather.state_at(eye.x, eye.z, cx.world.weather_time());
                    let weather_summary = if wstate.snow > 0.05 {
                        format!("Snow ({:.1} cm/h)", snow_rate(wstate.snow))
                    } else if wstate.rain > 0.05 {
                        format!("Rain ({:.1} mm/h)", rain_rate(wstate.rain))
                    } else if wstate.storm > 0.25 {
                        "Storm".into()
                    } else if wstate.clouds > 0.6 {
                        "Cloudy".into()
                    } else {
                        PRESETS[self.weather_ui.preset_idx].name().to_string()
                    };
                    ui.label(egui::RichText::new(format!("Weather: {weather_summary}  |  Esc: Cursor  |  Wheel/1-9: Tools  |  E: Vehicle")).small());

                    if let Some(p) = &self.pilot {
                        if let Some(v) = p.view_at(cx.world, cx.alpha) {
                            let rpm = v.wheel_rpm.map_or(String::new(), |r| format!(", {r:.0} rpm"));
                            let gun = match self.gun.as_ref().filter(|g| g.vehicle == p.vehicle.object).map(|g| g.reloading(cx.world)) {
                                _ if p.vehicle.kind != VehicleKind::Tracks => String::new(),
                                Some(t) if t > 0.0 => format!(" | Reloading {t:.1} s"),
                                _ => " | LMB fires cannon".into(),
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}: {:.0} km/h{rpm} | Damage {:.0}%{gun}",
                                    p.vehicle.name,
                                    v.speed * 3.6,
                                    v.damage * 100.0
                                ))
                                .strong(),
                            );
                        }
                    }
                    if self.grabbed.is_some() {
                        ui.label(egui::RichText::new("Holding body: LMB throws, G drops").color(egui::Color32::from_rgb(240, 200, 90)));
                    }
                    if let Some(&(left, d)) = self.thunder.iter().min_by(|a, b| a.0.total_cmp(&b.0)) {
                        ui.label(format!("Thunder in {left:.1} s ({:.1} km away)", d / 1000.0));
                    }
                });
            });

        if let Some(course) = self.course.as_mut() {
            course.ui(ctx, cx);
        }

        // 2. Toggleable Inventory & Weather windows.
        if self.inventory_open {
            self.draw_inventory_window(ctx, cx);
        }
        if self.weather_ui.open {
            self.draw_weather_window(ctx, cx);
        }

        // 3. Bottom 9-slot hotbar with swatches, badges, names, and sizes.
        egui::Area::new(egui::Id::new("demo-hotbar"))
            .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -14.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for i in 0..HOTBAR_SLOTS {
                        let active = i == self.inventory.selected;
                        let (fill, stroke) = if active {
                            (
                                egui::Color32::from_rgba_unmultiplied(196, 132, 32, 230),
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 224, 130)),
                            )
                        } else {
                            (
                                egui::Color32::from_rgba_unmultiplied(18, 22, 28, 195),
                                egui::Stroke::new(1.0, egui::Color32::from_white_alpha(45)),
                            )
                        };
                        let resp = egui::Frame::popup(ui.style())
                            .fill(fill)
                            .stroke(stroke)
                            .inner_margin(egui::Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.set_width(66.0);
                                ui.vertical_centered(|ui| {
                                    if let Some(slot) = &self.inventory.hotbar[i] {
                                        let [r, g, b] = slot.swatch;
                                        ui.horizontal(|ui| {
                                            ui.label(egui::RichText::new(format!("{}", i + 1)).small().weak());
                                            ui.label(
                                                egui::RichText::new(&slot.badge)
                                                    .small()
                                                    .strong()
                                                    .color(if active { egui::Color32::WHITE } else { egui::Color32::from_rgb(r, g, b) }),
                                            );
                                        });
                                        ui.label(egui::RichText::new(&slot.name).small().strong().color(egui::Color32::WHITE));
                                        let sub = slot.subtitle();
                                        if !sub.is_empty() {
                                            ui.label(egui::RichText::new(sub).size(10.0).color(egui::Color32::from_white_alpha(200)));
                                        }
                                    } else {
                                        ui.label(egui::RichText::new(format!("{}", i + 1)).small().weak());
                                        ui.label(egui::RichText::new("Empty").small().weak());
                                    }
                                });
                            })
                            .response
                            .interact(egui::Sense::click());
                        if resp.clicked() {
                            self.inventory.select(i);
                            self.sync_held_visual(cx.world);
                        }
                    }
                });
            });

        // 4. Center crosshair when playing without modal menu blocking.
        if !self.any_panel_open() {
            let c = ctx.content_rect().center();
            let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("demo-aim")));
            p.circle_stroke(c, 3.5, egui::Stroke::new(1.5, egui::Color32::from_white_alpha(210)));
        }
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
    // (with others: `--host[=0.0.0.0:7777]` and `--steam-host` serve this world, `--join=host:7777` and `--steam-join=<steam id>` play
    // another's; `--name=` the nickname shown to the others)
    let has = |name: &str| args.iter().any(|a| a == &format!("--{name}"));
    let nickname = flag("name").unwrap_or_else(|| "player".into());
    let mut demo = Demo { nickname: nickname.clone(), ..Default::default() };
    demo.alone = Some(Session { net: NetMode::Solo, save: None, ..options.session() });
    options.net = if let Some(address) = flag("join") {
        NetMode::Join { address, nickname }
    } else if let Some(id) = flag("steam-join") {
        NetMode::Join { address: format!("steam:{id}"), nickname }
    } else if has("host") || flag("host").is_some() || has("steam-host") {
        NetMode::Host { bind: flag("host"), steam: has("steam-host"), nickname }
    } else {
        NetMode::Solo
    };
    options.name_tags = Some(PLAYER.into());
    // (the world kept: `--world=<name>` in `--saves-dir=` (`saves`), alone or hosting, loaded when it is there)
    if let Some(name) = flag("world") {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) {
            eprintln!("exploration-demo: --world={name}: letters, digits, '-' and '_' expected");
            std::process::exit(1);
        }
        options.save = Some(flag("saves-dir").map_or_else(|| PathBuf::from("saves"), PathBuf::from).join(format!("{name}.tpw")));
    }
    if let Some(s) = flag("autosave").and_then(|s| s.parse().ok()) {
        options.autosave_s = s;
    }
    // (a joining client reads the server's characters' models from the engine's scenes too, as `Demo::model` does)
    options.asset_dirs = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")];
    let after = flag("shot-after").and_then(|s| s.parse().ok()).unwrap_or(8.0);
    options.shot = flag("shot").map(|p| (PathBuf::from(p), after));
    options.shot_ui = has("shot-ui");
    options.fullscreen = has("fullscreen");
    options.steam = has("steam") || has("steam-host") || flag("steam-join").is_some();
    if let Some(fov) = flag("fov").and_then(|s| s.parse().ok()) {
        options.settings.fov_deg = fov;
    }
    demo.started = matches!(options.net, NetMode::Join { .. });
    if let Err(e) = run(options, demo) {
        eprintln!("exploration-demo: {e}");
        std::process::exit(1);
    }
}
