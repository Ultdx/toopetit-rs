//! The Weather & Atmosphere panel (session 44), after the oracle's `weather-panel.ts` (`demo-game-toopetitcraft`):
//! - the fog and the atmosphere, changed live;
//! - weathers by name, and the weather's fields sent as `weather/v1` events (`Command::Weather`) when a slider is let go;
//! - a storm front brought in from a distance, ahead of the camera;
//! - what the weather is at the eye, and where the front is.
//!
//! Opened from the F3 panel ([`toggle`]); its numbers are kept by egui, none for the next run.

use tp_render::{Atmosphere, Camera, VoxelRenderer};
use tp_scene::weather::{WeatherEvent, WeatherFields, WeatherFront, WeatherLightning, rain_rate, snow_rate};
use tp_world::{Command, CommandOutcome, VoxelWorld, WeatherCommand, WeatherPreset};

const ID: &str = "tp-weather-panel";

/// The weather's fields a slider sends (`weather-panel.ts:field`): its key, label, top, step.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Clouds,
    Cirrus,
    Storm,
    Rain,
    Snow,
    Wind,
    WindDir,
    Gust,
    Sea,
    /// The share of the rain poured into the lakes and rivers (1: what falls; more: what runs off around them).
    RainWater,
    /// Snow lying on the ground (cm): real cells of snow over the relief.
    Lying,
}

impl Field {
    const ALL: [Self; 11] = [
        Self::Clouds,
        Self::Cirrus,
        Self::Storm,
        Self::Rain,
        Self::Snow,
        Self::Wind,
        Self::WindDir,
        Self::Gust,
        Self::Sea,
        Self::RainWater,
        Self::Lying,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Clouds => "Clouds",
            Self::Cirrus => "Cirrus",
            Self::Storm => "Storm",
            Self::Rain => "Rain",
            Self::Snow => "Snow",
            Self::Wind => "Wind",
            Self::WindDir => "Wind Dir",
            Self::Gust => "Gust",
            Self::Sea => "Sea Swell",
            Self::RainWater => "Rain into Water",
            Self::Lying => "Lying Snow",
        }
    }

    /// Its range as the slider shows it (the wind's direction in degrees).
    fn top(self) -> f64 {
        match self {
            Self::Wind => 40.0,
            Self::WindDir => 360.0,
            Self::Sea => 6.0,
            Self::RainWater => 50.0,
            Self::Lying => 30.0,
            _ => 1.0,
        }
    }

    /// What the slider shows of `v`.
    fn show(self, v: f64) -> String {
        match self {
            Self::Rain => format!("{:.2} ({:.1} mm/h)", v, rain_rate(v)),
            Self::Snow => format!("{:.2} ({:.1} cm/h)", v, snow_rate(v)),
            Self::Wind => format!("{v:.1} m/s"),
            Self::WindDir => format!("{v:.0}°"),
            Self::Sea => format!("x {v:.2}"),
            Self::RainWater if v <= 0.0 => "none".into(),
            Self::RainWater => format!("x {v:.0}"),
            Self::Lying => format!("{v:.1} cm"),
            _ => format!("{:.0} %", v * 100.0),
        }
    }

    /// The engine's value at time `t`, as the slider shows it.
    fn read(self, w: &mut tp_scene::weather::Weather, t: f64) -> f64 {
        let s = w.state(t);
        match self {
            Self::Clouds => s.clouds,
            Self::Cirrus => s.cirrus,
            Self::Storm => s.storm,
            Self::Rain => s.rain,
            Self::Snow => s.snow,
            Self::Wind => s.wind,
            Self::WindDir => s.wind_dir.to_degrees().rem_euclid(360.0),
            Self::Gust => s.gust,
            Self::Sea => w.sea(t).gain,
            // (the doc's own, then the last event's that names it, `weather-panel.ts`)
            Self::RainWater => w.events.iter().rev().find_map(|e| e.fields.rain_water).or(w.doc_rain_water).unwrap_or(0.0),
            Self::Lying => w.snow_depth(t),
        }
        .max(0.0)
    }

    /// The event that asks for `v` (the slider's value).
    fn fields(self, v: f64) -> WeatherFields {
        let mut f = WeatherFields::default();
        match self {
            Self::Clouds => f.clouds = Some(v),
            Self::Cirrus => f.cirrus = Some(v),
            Self::Storm => f.storm = Some(v),
            Self::Rain => f.rain = Some(v),
            Self::Snow => f.snow = Some(v),
            Self::Wind => f.wind = Some(v),
            Self::WindDir => f.wind_dir = Some(v.to_radians()),
            Self::Gust => f.gust = Some(v),
            Self::Sea => f.sea = Some(v),
            Self::RainWater => f.rain_water = Some(v),
            Self::Lying => f.lying = Some(v),
        }
        f
    }
}

/// The front to bring in (`weather-panel.ts`: `front`), kilometres where the oracle's panel says so.
#[derive(Clone)]
struct Front {
    distance_km: f64,
    speed: f64,
    /// Where it starts and where it goes (degrees: 0 toward +x, 90 toward +z).
    x: f64,
    z: f64,
    dir_deg: f64,
    clouds: f64,
    storm: f64,
    rain: f64,
    wind: f64,
    sea: f64,
    /// Flashes a second, the share that reach the ground, and whether those blast and light fires.
    lightning: f64,
    ground: f64,
    fire: bool,
    shelf_km: f64,
    anvil_km: f64,
    /// Its storm cells' spacing (0: one wall).
    cells_km: f64,
    fade: f64,
}

impl Default for Front {
    fn default() -> Self {
        Self {
            distance_km: 12.0,
            speed: 15.0,
            x: 0.0,
            z: 0.0,
            dir_deg: 0.0,
            clouds: 1.0,
            storm: 0.95,
            rain: 0.9,
            wind: 18.0,
            sea: 3.5,
            lightning: 1.0,
            ground: 0.4,
            fire: true,
            shelf_km: 1.8,
            anvil_km: 9.0,
            cells_km: 7.0,
            fade: 30.0,
        }
    }
}

/// The panel's own numbers, kept by egui from frame to frame.
#[derive(Clone)]
struct Panel {
    open: bool,
    /// How long a change sets in (s): the events' `fade`.
    fade: f64,
    /// The presets' storm a downpour with lightning around the eye (`WeatherPreset::command_at`; off: the oracle's).
    heavy_storm: bool,
    /// The fields asked here (the engine's otherwise), until a preset is chosen.
    asked: [Option<f64>; 11],
    front: Front,
    /// The front placed (ahead of the camera, or by its sliders): brought from there.
    placed: bool,
    message: String,
}

impl Default for Panel {
    fn default() -> Self {
        Self { open: false, fade: 4.0, heavy_storm: true, asked: [None; 11], front: Front::default(), placed: false, message: String::new() }
    }
}

/// The F3 panel's button that opens or closes this one.
pub fn toggle(ui: &mut egui::Ui) {
    let id = egui::Id::new(ID);
    let mut p = ui.ctx().data_mut(|d| d.get_temp::<Panel>(id)).unwrap_or_default();
    if ui.selectable_label(p.open, "Weather & Atmosphere...").clicked() {
        p.open = !p.open;
        ui.ctx().data_mut(|d| d.insert_temp(id, p));
    }
}

/// Opens the panel (`tp-app --play=<s>:weather-panel`).
pub fn open(ctx: &egui::Context) {
    let id = egui::Id::new(ID);
    let mut p = ctx.data_mut(|d| d.get_temp::<Panel>(id)).unwrap_or_default();
    p.open = true;
    ctx.data_mut(|d| d.insert_temp(id, p));
}

/// The panel, when the F3 panel is `visible` and it is open.
pub fn draw(ctx: &egui::Context, visible: bool, world: &mut VoxelWorld, renderer: &mut VoxelRenderer, camera: &Camera) {
    let id = egui::Id::new(ID);
    let mut p = ctx.data_mut(|d| d.get_temp::<Panel>(id)).unwrap_or_default();
    if !visible || !p.open {
        return;
    }
    let mut open = true;
    egui::Window::new("Weather & Atmosphere")
        .open(&mut open)
        .default_pos([390.0, 12.0])
        .default_width(360.0)
        .vscroll(true)
        .show(ctx, |ui| p.ui(ui, world, renderer, camera));
    p.open = open;
    ctx.data_mut(|d| d.insert_temp(id, p));
}

/// A slider let go (or set by a click or a key): an event is sent then, never while it is dragged.
fn released(r: &egui::Response) -> bool {
    r.drag_stopped() || (r.changed() && !r.dragged())
}

impl Panel {
    fn send(&mut self, world: &mut VoxelWorld, event: Option<WeatherEvent>, clear: bool, drop_fronts: bool) {
        if let CommandOutcome::Refused(m) = world.apply_command(Command::Weather(WeatherCommand { event, drop_fronts, clear })) {
            self.message = m;
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, world: &mut VoxelWorld, renderer: &mut VoxelRenderer, camera: &Camera) {
        let t = world.weather_time();
        let eye = camera.eye;
        self.readout(ui, world, eye, t);
        ui.separator();
        self.presets(ui, world, eye);
        egui::CollapsingHeader::new("Weather").default_open(true).show(ui, |ui| self.fields(ui, world, renderer, t));
        egui::CollapsingHeader::new("Storm Front").default_open(true).show(ui, |ui| self.front_ui(ui, world, camera));
        egui::CollapsingHeader::new("Fog & Atmosphere").default_open(true).show(ui, |ui| atmosphere(ui, renderer));
        if !self.message.is_empty() {
            ui.separator();
            ui.label(egui::RichText::new(&self.message).small());
        }
    }

    /// What the weather is at the eye (`weather-panel.ts`: `#weather-now`), and where the front is.
    fn readout(&self, ui: &mut egui::Ui, world: &mut VoxelWorld, eye: [f64; 3], t: f64) {
        let s = world.scene_weather.state_at(eye[0], eye[2], t);
        let lying = world.scene_weather.snow_depth(t);
        ui.label(format!(
            "At the eye: clouds {:.0} % | rain {:.1} mm/h | snow {:.1} cm/h | wind {:.0} m/s | storm {:.0} % | lying snow {:.1} cm",
            s.clouds * 100.0,
            rain_rate(s.rain),
            snow_rate(s.snow),
            s.wind,
            s.storm * 100.0,
            lying
        ));
        ui.label(front_line(&world.scene_weather, eye, t));
    }

    fn presets(&mut self, ui: &mut egui::Ui, world: &mut VoxelWorld, eye: [f64; 3]) {
        ui.horizontal_wrapped(|ui| {
            for preset in WeatherPreset::ALL {
                if ui.button(preset.label()).clicked() {
                    // (as the oracle's panel: the preset's fields over the fade, the events before forgotten, what was asked here too)
                    let mut c = preset.command_at([eye[0], eye[2]], self.heavy_storm);
                    if let Some(e) = c.event.as_mut() {
                        e.fade = Some(self.fade);
                    }
                    self.asked = [None; 11];
                    self.message = format!("Weather: {}", preset.label());
                    self.send(world, c.event, c.clear, c.drop_fronts);
                }
            }
        });
        ui.checkbox(&mut self.heavy_storm, "Storm as a downpour with lightning (off: the oracle's)");
        ui.add(egui::Slider::new(&mut self.fade, 0.0..=60.0).step_by(1.0).text("Fade s"));
    }

    fn fields(&mut self, ui: &mut egui::Ui, world: &mut VoxelWorld, renderer: &mut VoxelRenderer, t: f64) {
        for (k, f) in Field::ALL.into_iter().enumerate() {
            let mut v = self.asked[k].unwrap_or_else(|| f.read(&mut world.scene_weather, t));
            let r = ui.add(
                egui::Slider::new(&mut v, 0.0..=f.top())
                    .text(f.label())
                    .custom_formatter(move |v, _| f.show(v)),
            );
            if released(&r) {
                self.asked[k] = Some(v);
                // (the snow lying and the rain into the water at once, as the oracle's panel sends them: no fade)
                let fade = (!matches!(f, Field::RainWater | Field::Lying)).then_some(self.fade);
                let e = WeatherEvent { fade, fields: f.fields(v), ..Default::default() };
                self.send(world, Some(e), false, false);
            }
        }
        // (the drawing of the rain: the renderer's, live)
        let o = &mut renderer.options.weather;
        ui.add(egui::Slider::new(&mut o.rain_drops, 0.0..=150_000.0).step_by(1000.0).text("Rain Density (drops)"));
        ui.add(egui::Slider::new(&mut o.curtain, 0.0..=0.015).step_by(0.0001).text("Curtains"));
        ui.add(egui::Slider::new(&mut o.downpour, 0.0..=1.0).text("Downpour look (0: the oracle's)"));
        ui.add(egui::Slider::new(&mut o.lightning_light, 0.0..=8.0).text("Lightning light"));
        ui.checkbox(&mut o.flash_apart, "Crisp lightning: flashes kept out of the histories (off: the oracle's)");
    }

    /// The storm front to bring in (`weather-panel.ts`'s storm front section).
    fn front_ui(&mut self, ui: &mut egui::Ui, world: &mut VoxelWorld, camera: &Camera) {
        ui.add(egui::Slider::new(&mut self.front.distance_km, 1.0..=60.0).step_by(1.0).text("Distance km"));
        if ui.button("Place Ahead of Camera").clicked() {
            place_ahead(&mut self.front, camera);
            self.placed = true;
        }
        let f = &mut self.front;
        ui.add(egui::Slider::new(&mut f.speed, 0.0..=60.0).step_by(1.0).text("Speed m/s"));
        let moved = ui.add(egui::Slider::new(&mut f.dir_deg, 0.0..=360.0).step_by(1.0).text("Direction °")).changed();
        ui.label(egui::RichText::new("Intensity").strong());
        ui.add(egui::Slider::new(&mut f.clouds, 0.0..=1.0).text("Clouds"));
        ui.add(egui::Slider::new(&mut f.storm, 0.0..=1.0).text("Storm"));
        ui.add(egui::Slider::new(&mut f.rain, 0.0..=1.0).text("Rain").custom_formatter(|v, _| format!("{:.2} ({:.1} mm/h)", v, rain_rate(v))));
        ui.add(egui::Slider::new(&mut f.wind, 0.0..=40.0).step_by(1.0).text("Wind m/s"));
        ui.add(egui::Slider::new(&mut f.lightning, 0.0..=10.0).step_by(0.1).text("Lightning /s"));
        ui.add(egui::Slider::new(&mut f.ground, 0.0..=1.0).text("Ground strikes").custom_formatter(|v, _| format!("{:.0} %", v * 100.0)));
        ui.checkbox(&mut f.fire, "Ground strikes blast and light fires");
        ui.label(egui::RichText::new("Shape").strong());
        ui.add(egui::Slider::new(&mut f.shelf_km, 0.0..=5.0).step_by(0.1).text("Shelf km"));
        ui.add(egui::Slider::new(&mut f.anvil_km, 0.0..=40.0).step_by(1.0).text("Anvil km"));
        ui.add(egui::Slider::new(&mut f.cells_km, 0.0..=30.0).step_by(0.5).text("Cells km (0: a wall)"));
        if moved {
            self.placed = true;
        }
        ui.horizontal(|ui| {
            if ui.button("Bring Storm Front").clicked() {
                self.bring(world, camera);
            }
            if ui.button("Clear Fronts").clicked() {
                self.message = "Fronts cleared".into();
                self.send(world, None, false, true);
            }
        });
        if self.placed {
            let f = &self.front;
            let d = (f.x - camera.eye[0]).hypot(f.z - camera.eye[2]);
            ui.label(format!("To bring: {:.1} km away, heading {:.0}°", d / 1000.0, f.dir_deg));
        }
    }

    /// Bring the front in (`weather-panel.ts:bringFront`), placed ahead of the camera unless it was placed.
    fn bring(&mut self, world: &mut VoxelWorld, camera: &Camera) {
        if !self.placed {
            place_ahead(&mut self.front, camera);
            self.placed = true;
        }
        let f = self.front.clone();
        let dir = f.dir_deg.to_radians();
        // (how far it has to go to reach the eye, along its way)
        let gap = dir.cos() * (camera.eye[0] - f.x) + dir.sin() * (camera.eye[2] - f.z);
        let e = WeatherEvent {
            fade: Some(f.fade),
            fields: WeatherFields {
                clouds: Some(f.clouds),
                storm: Some(f.storm),
                rain: Some(f.rain),
                snow: Some(0.0),
                wind: Some(f.wind),
                sea: Some(f.sea),
                gust: Some(0.7),
                ..Default::default()
            },
            front: Some(WeatherFront {
                dir: Some(dir),
                speed: Some(f.speed),
                from: Some([f.x, f.z]),
                ahead: Some(7000.0),
                behind: Some(10000.0),
                rim: Some(4000.0),
                shelf: Some(f.shelf_km * 1000.0),
                drop: Some(550.0),
                tiers: Some(3.0),
                cells: Some(f.cells_km * 1000.0),
                gaps: Some(0.3),
                anvil: Some(f.anvil_km * 1000.0),
                length: Some(0.0),
                wobble: Some(900.0),
                bend: Some(7000.0),
                ..Default::default()
            }),
            lightning: Some(WeatherLightning {
                rate: Some(f.lightning),
                ground: Some(f.ground),
                radius: Some(if f.fire { 1.2 } else { 0.0 }),
                length: Some(24000.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        self.message = if gap > 0.0 && f.speed > 0.0 {
            format!("Storm front: here in {:.1} min", gap / f.speed / 60.0)
        } else if gap > 0.0 {
            "Storm front: standing still, out there".into()
        } else {
            "Storm front: moving away from you".into()
        };
        self.send(world, Some(e), false, false);
    }
}

/// The front `distance_km` ahead of where the camera looks, coming toward it (`weather-panel.ts:placeAhead`, from the camera's
/// forward vector).
fn place_ahead(f: &mut Front, camera: &Camera) {
    let fwd = camera.forward();
    let n = fwd[0].hypot(fwd[2]);
    let (hx, hz) = if n > 1e-6 { (fwd[0] / n, fwd[2] / n) } else { (0.0, -1.0) };
    f.x = camera.eye[0] + hx * f.distance_km * 1000.0;
    f.z = camera.eye[2] + hz * f.distance_km * 1000.0;
    f.dir_deg = (-hz).atan2(-hx).to_degrees().rem_euclid(360.0);
}

/// Where the front that holds is from the eye, and when it gets there (its line, its bend aside).
fn front_line(w: &tp_scene::weather::Weather, eye: [f64; 3], t: f64) -> String {
    let (mut a, mut b) = ([0.0f64; 29], [0.0f64; 29]);
    if !w.front_frame(t, &mut a) {
        return "No storm front".into();
    }
    // (its speed: how far its line goes in a second)
    let speed = if w.front_frame(t + 1.0, &mut b) { b[2] - a[2] } else { 0.0 };
    let ahead = a[0] * eye[0] + a[1] * eye[2] - a[2];
    if ahead <= 0.0 {
        format!("Storm front: over the eye, its line {:.1} km past", -ahead / 1000.0)
    } else if speed > 0.0 {
        format!("Storm front: {:.1} km away, here in {:.1} min ({:.0} m/s)", ahead / 1000.0, ahead / speed / 60.0, speed)
    } else {
        format!("Storm front: {:.1} km away, not moving closer", ahead / 1000.0)
    }
}

/// The fog and the atmosphere, live (`weather-panel.ts`'s fog and atmosphere section), the sun's hour and softness.
fn atmosphere(ui: &mut egui::Ui, renderer: &mut VoxelRenderer) {
    let mut a: Atmosphere = renderer.atmosphere();
    let before = a;
    if a.view_distance > 0.0 {
        ui.add(egui::Slider::new(&mut a.view_distance, 100.0..=20000.0).logarithmic(true).text("View Distance m (fog)"));
        ui.add(egui::Slider::new(&mut a.fog_start, 0.0..=1.0).text("Fog Start").custom_formatter(|v, _| format!("{:.0} %", v * 100.0)));
    } else {
        ui.add(egui::Slider::new(&mut a.fog_density, 0.0..=0.1).step_by(0.0005).text("Fog Density /m (indoor)"));
    }
    ui.add(egui::Slider::new(&mut a.fog_height, -100.0..=2000.0).step_by(1.0).text("Height Fog Base m"));
    ui.add(egui::Slider::new(&mut a.fog_falloff, 0.0..=0.5).step_by(0.001).text("Height Fog Falloff /m"));
    ui.add(egui::Slider::new(&mut a.fog_height_density, 0.0..=0.2).step_by(0.001).text("Height Fog Density /m"));
    ui.add(egui::Slider::new(&mut a.scatter, 0.0..=2.0).text("Scattering"));
    ui.add(egui::Slider::new(&mut a.scatter_g, 0.0..=0.95).text("Scattering toward the sun"));
    if a != before {
        renderer.set_atmosphere(&a);
    }
    ui.label(egui::RichText::new("The terrain's reach is the load's: Quality & Frame Budget, View km, at Reload.").small());
    let o = &mut renderer.options;
    let mut hour_on = o.time_of_day.is_some();
    let mut hour = o.time_of_day.unwrap_or(10.5);
    ui.horizontal(|ui| {
        let a = ui.checkbox(&mut hour_on, "");
        let b = ui.add(egui::Slider::new(&mut hour, 0.0..=24.0).step_by(0.05).text("Sun Hour").custom_formatter(|h, _| {
            format!("{:02} h {:02}", h.floor() as i32, ((h % 1.0) * 60.0).floor() as i32)
        }));
        if a.changed() || b.changed() {
            o.time_of_day = if hour_on || b.changed() { Some(hour) } else { None };
        }
    });
    ui.add(egui::Slider::new(&mut o.sun_soft, 0.01..=0.15).text("Sun Softness"));
}
