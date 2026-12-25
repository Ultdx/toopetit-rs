//! Phase 32 weather (`weather.ts`): a pure function of the scene's seed, the simulated time (s) and a short list of events.
//!
//! A field of the state: the scene's value, then each event that names it in the order of the list, over `fade` s from `at`,
//! back over `fade` s from `until`. An event with a `front`: a straight line that moves; its fields hold behind that line, so
//! the state depends on the point ([`Weather::state_at`]). Every number a scene may tune is a field, its default in
//! [`WeatherDefaults`]. The tables (drift, snow) are kept by the instance: methods that read them take `&mut self`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_math::{js_cos, js_sin};

/// The sea's mean wind direction (radians, `waves.ts:SEA_WIND`).
pub const SEA_WIND: f64 = 0.3;
/// The clouds' noise period (cells): the baked textures tile, offsets are sent modulo it.
pub const CLOUD_PERIOD: f64 = 64.0;
/// The low layer's field grid the shadow reads (`CLOUD_GRID²` vertices).
pub const CLOUD_GRID: usize = 32;
const DRIFT_STEP: f64 = 5.0;
const TAU: f64 = std::f64::consts::TAU;
/// The events a world keeps at most (`MAX_EVENTS`): its state over all of them at every frame and step.
pub const MAX_EVENTS: usize = 1024;

/// The intensity of rain and snow by its name (`PRECIP_LEVELS`): light, moderate, heavy, a downpour or a blizzard.
pub const PRECIP_LIGHT: f64 = 0.25;
pub const PRECIP_MODERATE: f64 = 0.5;
pub const PRECIP_HEAVY: f64 = 0.75;
pub const PRECIP_DOWNPOUR: f64 = 1.0;
pub const PRECIP_BLIZZARD: f64 = 1.0;

/// The rain that falls at an intensity of 0 to 1, mm/h (`rainRate`: ~1 light, 7.5 moderate, 25 heavy, 60 a downpour).
#[inline]
pub fn rain_rate(i: f64) -> f64 {
    60.0 * i * i * i
}

/// The snow that falls at an intensity of 0 to 1, cm/h (`snowRate`: ~0.3, 1.8, 5, 10).
#[inline]
pub fn snow_rate(i: f64) -> f64 {
    10.0 * i.powf(2.5)
}

/// A moving front (`weather.ts:WeatherFront`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherFront {
    pub dir: Option<f64>,
    pub speed: Option<f64>,
    pub start: Option<f64>,
    pub from: Option<[f64; 2]>,
    pub length: Option<f64>,
    pub centre: Option<f64>,
    pub side: Option<f64>,
    pub wobble: Option<f64>,
    pub bend: Option<f64>,
    pub ramp: Option<f64>,
    pub edge: Option<f64>,
    pub ahead: Option<f64>,
    pub behind: Option<f64>,
    pub rim: Option<f64>,
    pub shelf: Option<f64>,
    pub drop: Option<f64>,
    pub tiers: Option<f64>,
    pub cells: Option<f64>,
    pub gaps: Option<f64>,
    pub anvil: Option<f64>,
    pub tint: Option<[f64; 3]>,
}

/// Lightning while an event holds (`weather.ts:WeatherLightning`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherLightning {
    pub rate: Option<f64>,
    pub ground: Option<f64>,
    pub radius: Option<f64>,
    pub length: Option<f64>,
    pub reach: Option<f64>,
    pub centre: Option<Value>,
}

/// The numbers of the state an event or the scene names (all optional).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherFields {
    pub clouds: Option<f64>,
    pub cirrus: Option<f64>,
    pub wind: Option<f64>,
    pub wind_dir: Option<f64>,
    pub gust: Option<f64>,
    pub storm: Option<f64>,
    pub rain: Option<f64>,
    pub snow: Option<f64>,
    pub rainbow: Option<f64>,
    pub sea: Option<f64>,
    pub lying: Option<f64>,
    pub rain_water: Option<f64>,
}

/// A weather event (`weather.ts:WeatherEvent`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherEvent {
    pub at: Option<f64>,
    pub until: Option<f64>,
    pub fade: Option<f64>,
    #[serde(flatten)]
    pub fields: WeatherFields,
    pub front: Option<WeatherFront>,
    pub lightning: Option<WeatherLightning>,
}

/// The look of the clouds (`weather.ts:CloudLook`), metres.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloudLook {
    pub shear: Option<f64>,
    pub base: Option<f64>,
    pub thickness: Option<f64>,
    pub size: Option<f64>,
    pub density: Option<f64>,
    pub erosion: Option<f64>,
    pub detail: Option<f64>,
    pub tower: Option<f64>,
    pub tower_size: Option<f64>,
    pub tower_gap: Option<f64>,
    pub tower_share: Option<f64>,
    pub anvil: Option<f64>,
    pub storm_dark: Option<f64>,
    pub cirrus_height: Option<f64>,
    pub cirrus_size: Option<f64>,
    pub far: Option<f64>,
    pub shadow: Option<f64>,
}

/// The scene's `environment.weather` (`weather.ts:WeatherDoc`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherDoc {
    /// Travel direction of the swell in radians, from +X towards +Z. Defaults to windDir.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swell_dir: Option<f64>,
    pub preset: Option<String>,
    pub snow_depth: Option<f64>,
    pub melt: Option<f64>,
    pub events: Option<Vec<WeatherEvent>>,
    pub cloud: Option<CloudLook>,
    #[serde(flatten)]
    pub fields: WeatherFields,
}

/// The clouds' look with every default filled (`WEATHER_DEFAULTS.cloud` over the scene's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudParams {
    pub shear: f64,
    pub base: f64,
    pub thickness: f64,
    pub size: f64,
    pub density: f64,
    pub erosion: f64,
    pub detail: f64,
    pub tower: f64,
    pub tower_size: f64,
    pub tower_gap: f64,
    pub tower_share: f64,
    pub anvil: f64,
    pub storm_dark: f64,
    pub cirrus_height: f64,
    pub cirrus_size: f64,
    pub far: f64,
    pub shadow: f64,
}

/// `WEATHER_DEFAULTS` (heights over the sea: fair weather's clouds up to ~3 km, cirrus at 9 km, a cumulonimbus to ~12 km).
pub struct WeatherDefaults;
impl WeatherDefaults {
    pub const CLOUD: CloudParams = CloudParams {
        shear: 5000.0,
        base: 1200.0,
        thickness: 1700.0,
        size: 1500.0,
        density: 0.012,
        erosion: 0.75,
        detail: 900.0,
        tower: 11000.0,
        tower_size: 12000.0,
        tower_gap: 40000.0,
        tower_share: 0.55,
        anvil: 1.0,
        storm_dark: 0.8,
        cirrus_height: 9000.0,
        cirrus_size: 2600.0,
        far: 70000.0,
        shadow: 0.7,
    };
    pub const FRONT_SPEED: f64 = 12.0;
    /// `WEATHER_DEFAULTS.lightning`: flashes a second, the share that reach the ground, the explosion there (m), the length of a
    /// front they fall along (m), how far from the centre without a front (m).
    pub const LIGHTNING_RATE: f64 = 0.15;
    pub const LIGHTNING_GROUND: f64 = 0.3;
    pub const LIGHTNING_RADIUS: f64 = 1.2;
    pub const LIGHTNING_LENGTH: f64 = 30000.0;
    pub const LIGHTNING_REACH: f64 = 8000.0;
    pub const FRONT_START: f64 = -8000.0;
    pub const FRONT_AHEAD: f64 = 6000.0;
    pub const FRONT_BEHIND: f64 = 9000.0;
    pub const FRONT_RIM: f64 = 4000.0;
    pub const FRONT_SHELF: f64 = 1800.0;
    pub const FRONT_WOBBLE: f64 = 900.0;
    pub const FRONT_BEND: f64 = 7000.0;
    pub const FRONT_RAMP: f64 = 0.0;
    pub const FRONT_EDGE: f64 = 0.25;
    pub const FRONT_DROP: f64 = 550.0;
    pub const FRONT_TIERS: f64 = 3.0;
    pub const FRONT_CELLS: f64 = 7000.0;
    pub const FRONT_GAPS: f64 = 0.3;
    pub const FRONT_ANVIL: f64 = 9000.0;
    pub const FRONT_TINT: [f64; 3] = [0.74, 0.88, 1.0];
    pub const SEA_SPEED: f64 = 8.0;
    pub const SEA_MOST: f64 = 4.0;
}

/// Weathers by name (`WEATHER_PRESETS`).
pub fn weather_preset(name: &str) -> WeatherFields {
    let f = |clouds: f64, cirrus: Option<f64>, rain: f64, snow: f64, wind: f64, storm: f64, gust: Option<f64>, lying: Option<f64>| WeatherFields {
        clouds: (clouds > 0.0).then_some(clouds),
        cirrus,
        rain: (rain > 0.0).then_some(rain),
        snow: (snow > 0.0).then_some(snow),
        wind: (wind > 0.0).then_some(wind),
        storm: (storm > 0.0).then_some(storm),
        gust,
        lying,
        ..Default::default()
    };
    match name {
        "hazy" => f(0.0, Some(0.45), 0.0, 0.0, 3.0, 0.0, None, None),
        "cloudy" => f(0.35, None, 0.0, 0.0, 4.0, 0.0, None, None),
        "overcast" => f(0.75, None, 0.0, 0.0, 5.0, 0.0, None, None),
        "grey" => f(1.0, None, 0.0, 0.0, 5.0, 0.0, None, None),
        "drizzle" => f(0.9, None, 0.25, 0.0, 3.0, 0.0, None, None),
        "rain" => f(1.0, None, 0.5, 0.0, 5.0, 0.0, None, None),
        "shower" => f(1.0, None, 0.75, 0.0, 8.0, 0.3, None, None),
        "downpour" => f(1.0, None, 1.0, 0.0, 12.0, 0.6, None, None),
        "snow" => f(0.9, None, 0.0, 0.5, 2.0, 0.0, None, Some(4.0)),
        "blizzard" => f(1.0, None, 0.0, 1.0, 18.0, 0.2, None, Some(12.0)),
        "storm" => f(1.0, None, 0.75, 0.0, 12.0, 0.9, Some(0.7), None),
        _ => WeatherFields::default(),
    }
}

/// A preset as an event, as a tool sends it by `weather/v1` (`weather-panel.ts:applyPreset`: `{ ...WEATHER_PRESETS[name], fade }`).
pub fn preset_event(name: &str, fade: f64) -> WeatherEvent {
    WeatherEvent { fade: Some(fade), fields: weather_preset(name), ..Default::default() }
}

/// A weather event refused (`eventProblem`: the message) or `None`. As the oracle's: a front's numbers other than its place and
/// direction are positive numbers (its `tint`, a list, is refused there too); a lightning's `ground` 1 at most, its `rate` 20.
pub fn event_problem(e: &WeatherEvent) -> Option<String> {
    let finite = |v: Option<f64>| v.is_none_or(f64::is_finite);
    let positive = |v: Option<f64>| v.is_none_or(|v| v.is_finite() && v >= 0.0);
    if let Some(f) = &e.front {
        for (k, v) in [
            ("speed", f.speed),
            ("length", f.length),
            ("side", f.side),
            ("wobble", f.wobble),
            ("bend", f.bend),
            ("ramp", f.ramp),
            ("edge", f.edge),
            ("ahead", f.ahead),
            ("behind", f.behind),
            ("rim", f.rim),
            ("shelf", f.shelf),
            ("drop", f.drop),
            ("tiers", f.tiers),
            ("cells", f.cells),
            ("gaps", f.gaps),
            ("anvil", f.anvil),
        ] {
            if !positive(v) {
                return Some(format!("Weather: front.{k} must be a positive number"));
            }
        }
        if f.tint.is_some() {
            return Some("Weather: front.tint must be a positive number".into());
        }
        let (x, z) = (f.from.map(|p| p[0]), f.from.map(|p| p[1]));
        for (k, v) in [("dir", f.dir), ("start", f.start), ("centre", f.centre), ("x", x), ("z", z)] {
            if !finite(v) {
                return Some(format!("Weather: front.{k} must be a number"));
            }
        }
    }
    if let Some(l) = &e.lightning {
        for (k, v) in [("rate", l.rate), ("ground", l.ground), ("radius", l.radius), ("length", l.length), ("reach", l.reach)] {
            if !positive(v) {
                return Some(format!("Weather: lightning.{k} must be a positive number"));
            }
        }
        let number = |v: Option<&Value>| v.and_then(Value::as_f64).is_some_and(f64::is_finite);
        let centre_ok = match &l.centre {
            None => true,
            Some(Value::Array(a)) => number(a.first()) && number(a.get(1)),
            Some(v) => number(Some(v)),
        };
        if !centre_ok {
            return Some("Weather: lightning.centre must be a number".into());
        }
        if l.ground.unwrap_or(0.0) > 1.0 {
            return Some("Weather: lightning.ground between 0 and 1".into());
        }
        if l.rate.unwrap_or(0.0) > 20.0 {
            return Some("Weather: lightning.rate 20 at most".into());
        }
    }
    let f = &e.fields;
    for (k, v) in [
        ("clouds", f.clouds),
        ("cirrus", f.cirrus),
        ("wind", f.wind),
        ("gust", f.gust),
        ("storm", f.storm),
        ("rain", f.rain),
        ("snow", f.snow),
        ("rainbow", f.rainbow),
        ("sea", f.sea),
        ("windDir", f.wind_dir),
        ("at", e.at),
        ("until", e.until),
        ("fade", e.fade),
        ("lying", f.lying),
        ("rainWater", f.rain_water),
    ] {
        if !finite(v) {
            return Some(format!("Weather: {k} must be a number"));
        }
    }
    for (k, v) in [("clouds", f.clouds), ("cirrus", f.cirrus), ("storm", f.storm), ("rain", f.rain), ("snow", f.snow), ("rainbow", f.rainbow)] {
        if v.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
            return Some(format!("Weather: {k} between 0 and 1"));
        }
    }
    for (k, v) in [("wind", f.wind), ("gust", f.gust), ("fade", e.fade), ("sea", f.sea), ("lying", f.lying), ("rainWater", f.rain_water)] {
        if v.is_some_and(|v| v < 0.0) {
            return Some(format!("Weather: {k} cannot be negative"));
        }
    }
    if e.until.is_some_and(|u| u < e.at.unwrap_or(0.0)) {
        return Some("Weather: until before at".into());
    }
    None
}

/// The state at a time (and a point, with the fronts over it).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherState {
    pub clouds: f64,
    pub cirrus: f64,
    pub wind: f64,
    pub wind_dir: f64,
    pub gust: f64,
    pub storm: f64,
    pub rain: f64,
    pub snow: f64,
    pub rainbow: f64,
    /// The height asked of the sea; -1: it follows the wind.
    pub sea: f64,
}

/// What the sea's waves read: their turn from `SEA_WIND` (cosine, sine) and a factor on their height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeaWind {
    pub c: f64,
    pub s: f64,
    pub gain: f64,
}

fn cloud_hash(x: i32, y: i32) -> f64 {
    let mut h = (x & 63).wrapping_mul(1597334677) ^ (y & 63).wrapping_mul(3812015801u32 as i32);
    h = (h ^ ((h as u32) >> 16) as i32).wrapping_mul(2654435769u32 as i32);
    ((h as u32) >> 16) as f64 / 65535.0
}

fn cloud_noise(px: f64, py: f64) -> f64 {
    let cx = px.floor();
    let cy = py.floor();
    let fx = px - cx;
    let fy = py - cy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let (cx, cy) = (cx as i32, cy as i32);
    let a = cloud_hash(cx, cy);
    let b = cloud_hash(cx.wrapping_add(1), cy);
    let c = cloud_hash(cx, cy.wrapping_add(1));
    let d = cloud_hash(cx.wrapping_add(1), cy.wrapping_add(1));
    let top = a + (b - a) * ux;
    top + (c + (d - c) * ux - top) * uy
}

/// The clouds' field (`weather.ts:cloudField`): the same noise as the baked texture.
pub fn cloud_field(px: f64, py: f64, octaves: f64) -> f64 {
    let warp = cloud_noise(px + 7.0, py + 7.0) - 0.5;
    let mut qx = px + warp * 1.1;
    let mut qy = py - warp * 0.7;
    let mut a = 0.5;
    let mut sum = 0.0;
    let mut total = 0.0;
    for o in 0..3 {
        let k = (octaves - o as f64).clamp(0.0, 1.0);
        sum += a * if k > 0.0 { 0.5 + (cloud_noise(qx, qy) - 0.5) * k } else { 0.5 };
        total += a;
        let nx = 2.0 * qx - qy + 11.0;
        qy = qx + 2.0 * qy + 11.0;
        qx = nx;
        a *= 0.47;
    }
    sum / total
}

/// What the gusts make of a wind, `gust` its gustiness (0 to 1) and `[a, b, c, e]` where the four waves stand at the place and time asked for (radians): how many times its
/// speed it blows, and how far its heading turns (radians). Fronts of 40 to 200 m over one another: they come and fall, never twice the same, and rise higher than the lulls
/// between them are deep, its speed the same over time. The shaders have the same (`gustsAt`).
pub fn gusting(gust: f64, [a, b, c, e]: [f64; 4]) -> [f64; 2] {
    let n = 0.45 * js_sin(a) + 0.35 * js_sin(b) + 0.3 * js_sin(3.0 * a + c) + 0.2 * js_sin(5.0 * b - e);
    [(1.0 + gust * (n + 0.35 * (n * n - 0.22))).max(0.1), 0.25 * gust * (js_sin(c) + js_sin(e))]
}

/// The 4 gust waves: x, z of their wave vector, pace, phase (`weather.ts:GUSTS`).
pub fn gusts() -> [[f64; 4]; 4] {
    let mut seed: i64 = 20261108;
    let mut draw = || {
        seed = (seed * 16807) % 2147483647;
        seed as f64 / 2147483647.0
    };
    let mut out = [[0.0; 4]; 4];
    for g in &mut out {
        let a = draw() * TAU;
        let k = TAU / (60.0 + 170.0 * draw());
        *g = [js_cos(a) * k, js_sin(a) * k, 0.15 + 0.5 * draw(), draw() * TAU];
    }
    out
}

#[inline]
fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}
#[inline]
fn smooth(x: f64) -> f64 {
    x * x * (3.0 - 2.0 * x)
}

/// The share of an event at time t, from 0 to 1 and back.
fn share(e: &WeatherEvent, t: f64) -> f64 {
    let at = e.at.unwrap_or(0.0);
    let fade = e.fade.unwrap_or(60.0);
    if t < at {
        return 0.0;
    }
    let mut w = if fade > 0.0 { smooth(clamp01((t - at) / fade)) } else { 1.0 };
    if let Some(until) = e.until {
        if t > until {
            w *= if fade > 0.0 { 1.0 - smooth(clamp01((t - until) / fade)) } else { 0.0 };
        }
    }
    w
}

fn front_start(f: &WeatherFront, dir: f64) -> f64 {
    match f.from {
        Some(p) => js_cos(dir) * p[0] + js_sin(dir) * p[1],
        None => f.start.unwrap_or(WeatherDefaults::FRONT_START),
    }
}

fn front_centre(f: &WeatherFront, dir: f64) -> f64 {
    f.centre.unwrap_or_else(|| f.from.map_or(0.0, |p| -js_sin(dir) * p[0] + js_cos(dir) * p[1]))
}

fn front_bend(across: f64, wobble: f64, bend: f64) -> f64 {
    if bend == 0.0 {
        0.0
    } else {
        wobble * (js_sin((across * TAU) / bend) + 0.5 * js_sin((across * TAU * 2.3) / bend + 1.7)) / 1.5
    }
}

fn front_depth(e: &WeatherEvent, x: f64, z: f64, t: f64, wind: f64) -> f64 {
    let f = e.front.as_ref().unwrap();
    let dir = f.dir.unwrap_or(wind);
    let (c, n) = (js_cos(dir), js_sin(dir));
    front_start(f, dir) + f.speed.unwrap_or(WeatherDefaults::FRONT_SPEED) * (t - e.at.unwrap_or(0.0)) - (c * x + n * z)
        + front_bend(-n * x + c * z, f.wobble.unwrap_or(WeatherDefaults::FRONT_WOBBLE), f.bend.unwrap_or(WeatherDefaults::FRONT_BEND))
}

fn front_cell(f: &WeatherFront, across: f64, d: f64) -> f64 {
    let size = f.cells.unwrap_or(WeatherDefaults::FRONT_CELLS);
    if size <= 0.0 {
        return 1.0;
    }
    let a = (across * TAU) / size;
    let b = (d * TAU) / size;
    smooth(clamp01(
        (0.6 * js_sin(a + 1.4 * js_sin(a * 0.37 + 1.1) + b * 0.3) + 0.4 * js_sin(a * 1.9 + 2.2 - b * 0.45) + 0.3) / 0.8,
    ))
}

fn front_fall(e: &WeatherEvent, d: f64, across: f64) -> f64 {
    let f = e.front.as_ref().unwrap();
    let shelf = f.shelf.unwrap_or(WeatherDefaults::FRONT_SHELF);
    let ramp = f.ramp.unwrap_or(WeatherDefaults::FRONT_RAMP);
    let edge = f.edge.unwrap_or(WeatherDefaults::FRONT_EDGE);
    let gaps = f.gaps.unwrap_or(WeatherDefaults::FRONT_GAPS);
    let wall = smooth(clamp01((d - shelf * 0.1) / (shelf * 0.5)));
    wall * (if ramp > 0.0 { edge + (1.0 - edge) * clamp01(d / ramp) } else { 1.0 }) * (gaps + (1.0 - gaps) * front_cell(f, across, d))
}

fn front_share(e: &WeatherEvent, x: f64, z: f64, t: f64, wind: f64) -> f64 {
    let f = e.front.as_ref().unwrap();
    let dir = f.dir.unwrap_or(wind);
    let (c, n) = (js_cos(dir), js_sin(dir));
    let across = -n * x + c * z;
    let ahead = f.ahead.unwrap_or(WeatherDefaults::FRONT_AHEAD);
    let d = front_depth(e, x, z, t, wind);
    if d <= -ahead {
        return 0.0;
    }
    let behind = f.behind.unwrap_or(WeatherDefaults::FRONT_BEHIND);
    let mut w = smooth(clamp01((d + ahead) / ahead)) * (1.0 - smooth(clamp01((d - behind) / f.rim.unwrap_or(WeatherDefaults::FRONT_RIM))));
    if let Some(length) = f.length.filter(|l| *l != 0.0) {
        let side = f.side.unwrap_or(length * 0.2);
        w *= 1.0 - smooth(clamp01(((across - front_centre(f, dir)).abs() - length / 2.0 + side) / side.max(1.0)));
    }
    w
}

/// The weather of a scene (`weather.ts:Weather`).
#[derive(Debug, Clone)]
pub struct Weather {
    /// The doc's fields over its preset.
    pub base: WeatherFields,
    pub snow_depth0: f64,
    pub melt: f64,
    pub events: Vec<WeatherEvent>,
    pub cloud: CloudParams,
    pub seed_int: i32,
    pub seed_phase: f64,
    /// Each change of the events (`revision`): what the page last took of the authority's.
    pub revision: u64,
    /// The doc's own `rainWater` (not its preset's): the share of the rain that falls into the water there is.
    pub doc_rain_water: Option<f64>,
    swell_dir: Option<f64>,
    drifts: Vec<f64>,
    depths: Vec<f64>,
    gusts: [[f64; 4]; 4],
}

impl Weather {
    /// The weather of `environment.weather` (absent or unreadable: none), drawn from the scene's seed.
    pub fn from_value(doc: Option<&Value>, seed: i32) -> Self {
        let doc: WeatherDoc = doc.and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or_default();
        Self::new(&doc, seed)
    }

    pub fn new(doc: &WeatherDoc, seed: i32) -> Self {
        let mut base = doc.preset.as_deref().map(weather_preset).unwrap_or_default();
        let own = &doc.fields;
        macro_rules! over {
            ($($f:ident),*) => { $( if own.$f.is_some() { base.$f = own.$f; } )* };
        }
        over!(clouds, cirrus, wind, wind_dir, gust, storm, rain, snow, rainbow, sea, lying, rain_water);
        let c = doc.cloud.clone().unwrap_or_default();
        let d = WeatherDefaults::CLOUD;
        let cloud = CloudParams {
            shear: c.shear.unwrap_or(d.shear),
            base: c.base.unwrap_or(d.base),
            thickness: c.thickness.unwrap_or(d.thickness),
            size: c.size.unwrap_or(d.size),
            density: c.density.unwrap_or(d.density),
            erosion: c.erosion.unwrap_or(d.erosion),
            detail: c.detail.unwrap_or(d.detail),
            tower: c.tower.unwrap_or(d.tower),
            tower_size: c.tower_size.unwrap_or(d.tower_size),
            tower_gap: c.tower_gap.unwrap_or(d.tower_gap),
            tower_share: c.tower_share.unwrap_or(d.tower_share),
            anvil: c.anvil.unwrap_or(d.anvil),
            storm_dark: c.storm_dark.unwrap_or(d.storm_dark),
            cirrus_height: c.cirrus_height.unwrap_or(d.cirrus_height),
            cirrus_size: c.cirrus_size.unwrap_or(d.cirrus_size),
            far: c.far.unwrap_or(d.far),
            shadow: c.shadow.unwrap_or(d.shadow),
        };
        Self {
            base,
            snow_depth0: doc.snow_depth.unwrap_or(0.0),
            melt: doc.melt.unwrap_or(0.0),
            events: doc.events.clone().unwrap_or_default(),
            cloud,
            seed_int: seed,
            seed_phase: (seed.wrapping_mul(2654435761u32 as i32) as u32) as f64 / 4294967296.0,
            revision: 0,
            doc_rain_water: doc.fields.rain_water,
            swell_dir: doc.swell_dir.filter(|v| v.is_finite()),
            drifts: vec![0.0, 0.0],
            depths: Vec::new(),
            gusts: gusts(),
        }
    }

    /// Is there any weather at all? (none: the sky, the sea and everything else as they always were)
    pub fn active(&self) -> bool {
        let b = &self.base;
        !self.events.is_empty()
            || [b.clouds, b.cirrus, b.wind, b.storm, b.rain, b.snow, b.rainbow, b.sea].iter().any(|v| v.unwrap_or(0.0) > 0.0)
    }

    /// Base wind direction, also used by the swell unless the scene names a separate heading.
    pub fn prevailing(&self) -> f64 {
        self.base.wind_dir.unwrap_or(SEA_WIND)
    }

    /// An event added at the end of the list (`add`; the authority's, `weather/v1`).
    pub fn add(&mut self, e: WeatherEvent) {
        self.events.push(e);
        self.changed();
    }

    /// The events as the authority has them (`setEvents`: the page's copy, a save).
    pub fn set_events(&mut self, list: Vec<WeatherEvent>) {
        self.events = list;
        self.changed();
    }

    /// Fronts forgotten (`dropFronts`, a tool's: the others stay).
    pub fn drop_fronts(&mut self) {
        self.events.retain(|e| e.front.is_none());
        self.changed();
    }

    /// (each change of the events: a revision, the tables worked out again from the time 0)
    fn changed(&mut self) {
        self.revision += 1;
        self.drifts.truncate(2);
        self.depths.clear();
    }

    /// The rain falling into the water at (x, z), m/s (`rainInto`, phase 32.3): 0 unless the scene or an event asks for it
    /// (`rainWater`, the last event from its `at` on).
    pub fn rain_into(&self, x: f64, z: f64, t: f64) -> f64 {
        let mut share = self.doc_rain_water.unwrap_or(0.0);
        for e in &self.events {
            if let Some(v) = e.fields.rain_water {
                if e.at.unwrap_or(0.0) <= t {
                    share = v;
                }
            }
        }
        if share > 0.0 { (rain_rate(self.state_at(x, z, t).rain) * share) / 3.6e6 } else { 0.0 }
    }

    /// The state at time t, fronts apart.
    pub fn state(&self, t: f64) -> WeatherState {
        self.fill(t, 0.0, 0.0, false)
    }

    /// The state at a point, with the fronts over it.
    pub fn state_at(&self, x: f64, z: f64, t: f64) -> WeatherState {
        self.fill(t, x, z, true)
    }

    /// Where the weather is going at time t (not the oracle's, session 44: what a panel lights): the state once the fades of the
    /// events begun by then are over, fronts apart; an event's `until` passed, it is gone, and the events still to come are left out.
    pub fn heading(&self, t: f64) -> WeatherState {
        self.fill_by(&self.events, t, 0.0, 0.0, false, |e| {
            let begun = e.at.unwrap_or(0.0) <= t;
            let ended = e.until.is_some_and(|u| t > u);
            if begun && !ended { 1.0 } else { 0.0 }
        })
    }

    /// The state the scene's own weather (its doc, without its events) takes under `e` once its fade is over, fronts apart: what a
    /// preset sent by `weather/v1` (the events before forgotten) leads to (session 44).
    pub fn settled_under(&self, e: &WeatherEvent) -> WeatherState {
        self.fill_by(std::slice::from_ref(e), 0.0, 0.0, 0.0, false, |_| 1.0)
    }

    fn fill(&self, t: f64, x: f64, z: f64, local: bool) -> WeatherState {
        self.fill_by(&self.events, t, x, z, local, |e| share(e, t))
    }

    /// The state over `events`, each by its `share`.
    fn fill_by(&self, events: &[WeatherEvent], t: f64, x: f64, z: f64, local: bool, share: impl Fn(&WeatherEvent) -> f64) -> WeatherState {
        let d = &self.base;
        let mut s = WeatherState {
            clouds: d.clouds.unwrap_or(0.0),
            cirrus: 0.0,
            wind: d.wind.unwrap_or(0.0),
            wind_dir: self.prevailing(),
            gust: d.gust.unwrap_or(0.4),
            storm: d.storm.unwrap_or(0.0),
            rain: d.rain.unwrap_or(0.0),
            snow: d.snow.unwrap_or(0.0),
            rainbow: d.rainbow.unwrap_or(0.0),
            sea: d.sea.unwrap_or(-1.0),
        };
        let mut cirrus = d.cirrus.unwrap_or(-1.0);
        for e in events {
            if e.front.is_some() && !local {
                continue;
            }
            let mut w = share(e);
            if w > 0.0 && e.front.is_some() {
                w *= front_share(e, x, z, t, s.wind_dir);
            }
            if w <= 0.0 {
                continue;
            }
            let f = &e.fields;
            if let Some(v) = f.clouds {
                s.clouds += (v - s.clouds) * w;
            }
            if let Some(v) = f.wind {
                s.wind += (v - s.wind) * w;
            }
            if let Some(v) = f.gust {
                s.gust += (v - s.gust) * w;
            }
            if let Some(v) = f.storm {
                s.storm += (v - s.storm) * w;
            }
            // (a front's only behind its line, as its curtains show it)
            let fall = match e.front {
                Some(ref fr) if f.rain.is_some() || f.snow.is_some() => {
                    let dir = fr.dir.unwrap_or(s.wind_dir);
                    front_fall(e, front_depth(e, x, z, t, s.wind_dir), -js_sin(dir) * x + js_cos(dir) * z)
                }
                _ => 1.0,
            };
            let k = if e.front.is_some() { (fall * 4.0).min(1.0) } else { 1.0 };
            if let Some(v) = f.rain {
                s.rain += (v * fall - s.rain) * w * k;
            }
            if let Some(v) = f.snow {
                s.snow += (v * fall - s.snow) * w * k;
            }
            if let Some(v) = f.rainbow {
                s.rainbow += (v - s.rainbow) * w;
            }
            if let Some(v) = f.sea {
                s.sea = if s.sea < 0.0 {
                    if w >= 1.0 { v } else { self.gain_of(s.wind) + (v - self.gain_of(s.wind)) * w }
                } else {
                    s.sea + (v - s.sea) * w
                };
            }
            if let Some(v) = f.cirrus {
                let from = if cirrus >= 0.0 { cirrus } else { s.clouds * 0.5 };
                cirrus = from + (v - from) * w;
            }
            if let Some(v) = f.wind_dir {
                let mut a = (v - s.wind_dir) % TAU;
                if a > std::f64::consts::PI {
                    a -= TAU;
                } else if a < -std::f64::consts::PI {
                    a += TAU;
                }
                s.wind_dir += a * w;
            }
        }
        s.cirrus = if cirrus >= 0.0 { cirrus } else { s.clouds * 0.5 };
        s
    }

    /// A rainbow seen from (x, z) (`weather.ts:rainbowAt`).
    pub fn rainbow_at(&self, x: f64, z: f64, t: f64, sun: f64, open: f64, front: f64) -> f64 {
        let s = self.state_at(x, z, t);
        if sun <= 0.0 {
            return 0.0;
        }
        let low = 1.0 - ((sun - 0.55) / 0.2).clamp(0.0, 1.0);
        let wet = (s.rain.max(front) * 3.0).min(1.0);
        s.rainbow.max(wet * open.max(0.0) * low * (sun / 0.05).min(1.0) * 0.7)
    }

    /// The last front holding at time t, its 29 numbers in `out` (`weather.ts:frontFrame`).
    pub fn front_frame(&self, t: f64, out: &mut [f64; 29]) -> bool {
        for (i, e) in self.events.iter().enumerate().rev() {
            let Some(ref f) = e.front else {
                continue;
            };
            let w = share(e, t);
            if w <= 0.0 {
                continue;
            }
            let st = self.state(t);
            let dir = f.dir.unwrap_or(st.wind_dir);
            let bend = f.bend.unwrap_or(WeatherDefaults::FRONT_BEND);
            out[0] = js_cos(dir);
            out[1] = js_sin(dir);
            out[2] = front_start(f, dir) + f.speed.unwrap_or(WeatherDefaults::FRONT_SPEED) * (t - e.at.unwrap_or(0.0));
            out[3] = w;
            out[4] = f.ahead.unwrap_or(WeatherDefaults::FRONT_AHEAD);
            out[5] = f.behind.unwrap_or(WeatherDefaults::FRONT_BEHIND);
            out[6] = f.rim.unwrap_or(WeatherDefaults::FRONT_RIM);
            out[7] = e.fields.clouds.unwrap_or(st.clouds);
            out[8] = e.fields.storm.unwrap_or(0.0);
            out[9] = e.fields.rain.unwrap_or(0.0);
            out[10] = e.fields.snow.unwrap_or(0.0);
            out[11] = f.shelf.unwrap_or(WeatherDefaults::FRONT_SHELF);
            out[12] = front_centre(f, dir);
            let length = f.length.unwrap_or(0.0);
            out[13] = if length != 0.0 { length / 2.0 } else { 0.0 };
            out[14] = if length != 0.0 { f.side.unwrap_or(length * 0.2) } else { 1.0 };
            out[15] = f.wobble.unwrap_or(WeatherDefaults::FRONT_WOBBLE);
            // (0: straight, never a division by it: a NaN in the shader took every cloud away)
            out[16] = if bend != 0.0 { TAU / bend } else { 0.0 };
            out[17] = e.fields.sea.unwrap_or_else(|| match e.fields.wind {
                Some(wd) => self.gain_of(wd),
                None => self.sea(t).gain,
            });
            out[18] = f.ramp.unwrap_or(WeatherDefaults::FRONT_RAMP);
            out[19] = f.edge.unwrap_or(WeatherDefaults::FRONT_EDGE);
            out[20] = f.cells.unwrap_or(WeatherDefaults::FRONT_CELLS);
            out[21] = f.gaps.unwrap_or(WeatherDefaults::FRONT_GAPS);
            out[22] = f.drop.unwrap_or(WeatherDefaults::FRONT_DROP);
            out[23] = f.tiers.unwrap_or(WeatherDefaults::FRONT_TIERS);
            let tint = f.tint.unwrap_or(WeatherDefaults::FRONT_TINT);
            out[24] = tint[0];
            out[25] = tint[1];
            out[26] = tint[2];
            out[27] = f.anvil.unwrap_or(WeatherDefaults::FRONT_ANVIL);
            // (its towers' draw: a number by the seed and this event)
            let h = (self.seed_int ^ ((i as i32) + 1).wrapping_mul(73856093)).wrapping_mul(19349663) as u32;
            out[28] = (h % 1000) as f64 / 10.0;
            return true;
        }
        false
    }

    fn gain_of(&self, wind: f64) -> f64 {
        if self.base.wind.is_some() || self.events.iter().any(|e| e.fields.wind.is_some()) {
            (wind / WeatherDefaults::SEA_SPEED).clamp(0.25, WeatherDefaults::SEA_MOST)
        } else {
            1.0
        }
    }

    /// What the sea's waves read at time t, fronts apart.
    pub fn sea(&self, t: f64) -> SeaWind {
        let a = self.swell_dir.unwrap_or_else(|| self.prevailing()) - SEA_WIND;
        let s = self.state(t);
        SeaWind {
            c: if a == 0.0 { 1.0 } else { js_cos(a) },
            s: if a == 0.0 { 0.0 } else { js_sin(a) },
            gain: if s.sea >= 0.0 { s.sea } else { self.gain_of(s.wind) },
        }
    }

    /// The same at a point, under the fronts (`weather.ts:seaAtPoint`): a storm's swell comes with it.
    pub fn sea_at_point(&self, x: f64, z: f64, t: f64) -> SeaWind {
        let base = self.sea(t);
        if !self.events.iter().any(|e| e.front.is_some()) {
            return base;
        }
        let wind = self.state(t).wind_dir;
        let mut gain = base.gain;
        for e in &self.events {
            if e.front.is_none() {
                continue;
            }
            let to = e.fields.sea.unwrap_or_else(|| e.fields.wind.map_or(gain, |w| self.gain_of(w)));
            let w = share(e, t) * front_share(e, x, z, t, wind);
            if w > 0.0 {
                gain += (to - gain) * w;
            }
        }
        SeaWind { gain, ..base }
    }

    /// Where the clouds' two layers are at time t (cells of their noise: low x, z, high x, z), modulo their period.
    pub fn cloud_offsets(&mut self, t: f64) -> [f64; 4] {
        let d = self.drift(t);
        let wrap = |x: f64| ((x % CLOUD_PERIOD) + CLOUD_PERIOD) % CLOUD_PERIOD;
        let seed = self.seed_phase * CLOUD_PERIOD;
        let low = 1.0 / self.cloud.size;
        let high = 1.0 / self.cloud.cirrus_size;
        [
            wrap(seed - d[0] * low),
            wrap(seed * 0.37 - d[1] * low),
            wrap(seed * 0.61 - d[0] * high),
            wrap(seed * 0.83 - d[1] * high),
        ]
    }

    /// The wind's integral at time t (x, z, m), tabled every 5 s.
    pub fn drift(&mut self, t: f64) -> [f64; 2] {
        let n = t.max(0.0) / DRIFT_STEP;
        let k = n.floor() as usize;
        let mut i = self.drifts.len() / 2 - 1;
        while i <= k {
            let at = (i as f64 + 0.5) * DRIFT_STEP;
            let s = self.state(at);
            let mut x = js_cos(s.wind_dir) * s.wind;
            let mut z = js_sin(s.wind_dir) * s.wind;
            // (a front carries its clouds at its own speed, as much as it holds)
            for ev in &self.events {
                let Some(ref fr) = ev.front else {
                    continue;
                };
                let w = share(ev, at);
                if w <= 0.0 {
                    continue;
                }
                let dir = fr.dir.unwrap_or(s.wind_dir);
                let speed = fr.speed.unwrap_or(WeatherDefaults::FRONT_SPEED);
                x += (js_cos(dir) * speed - x) * w;
                z += (js_sin(dir) * speed - z) * w;
            }
            let (px, pz) = (self.drifts[2 * i], self.drifts[2 * i + 1]);
            self.drifts.push(px + x * DRIFT_STEP);
            self.drifts.push(pz + z * DRIFT_STEP);
            i += 1;
        }
        let f = n - k as f64;
        let tb = &self.drifts;
        [tb[2 * k] + (tb[2 * k + 2] - tb[2 * k]) * f, tb[2 * k + 1] + (tb[2 * k + 3] - tb[2 * k + 1]) * f]
    }

    /// The snow lying on the ground at time t (cm).
    pub fn snow_depth(&mut self, t: f64) -> f64 {
        let first = self.snow_depth0;
        let n = t.max(0.0) / DRIFT_STEP;
        let k = n.floor() as usize;
        if self.depths.is_empty() {
            self.depths.push(first);
        }
        let snowy = self.base.snow.unwrap_or(0.0) > 0.0 || self.events.iter().any(|e| e.fields.snow.unwrap_or(0.0) > 0.0);
        if !snowy && first == 0.0 && !self.events.iter().any(|e| e.fields.lying.is_some()) {
            return 0.0;
        }
        let mut i = self.depths.len() - 1;
        while i <= k {
            let at = (i as f64 + 0.5) * DRIFT_STEP;
            let mut snow = self.state(at).snow;
            for ev in &self.events {
                if ev.front.is_some() {
                    if let Some(v) = ev.fields.snow {
                        snow = snow.max(v * share(ev, at));
                    }
                }
            }
            let rate = if snow > 0.0 { snow_rate(snow) } else { -self.melt };
            let mut next = (self.depths[i] + rate * DRIFT_STEP / 3600.0).max(0.0);
            for ev in &self.events {
                if let Some(lying) = ev.fields.lying {
                    let at = ev.at.unwrap_or(0.0);
                    if at >= i as f64 * DRIFT_STEP && at < (i + 1) as f64 * DRIFT_STEP {
                        next = lying;
                    }
                }
            }
            self.depths.push(next);
            i += 1;
        }
        self.depths[k] + (self.depths[k + 1] - self.depths[k]) * (n - k as f64)
    }

    /// The gusts' 4 phases at time t (radians, in [0, 2π[).
    pub fn gust_phases(&mut self, t: f64) -> [f64; 4] {
        let d = self.drift(t);
        let mut out = [0.0; 4];
        for (i, g) in self.gusts.iter().enumerate() {
            let p = -(g[0] * d[0] + g[1] * d[1]) - g[2] * t + g[3] + TAU * self.seed_phase;
            out[i] = ((p % TAU) + TAU) % TAU;
        }
        out
    }

    /// The wind (x, z, m/s) at a point and time, the fronts over it: its prevailing speed and direction there, and its gusts ([`gusting`]).
    pub fn wind(&mut self, x: f64, z: f64, t: f64) -> [f64; 2] {
        // (the phases first: their table reads other times)
        let p = self.gust_phases(t);
        let s = self.state_at(x, z, t);
        let g = self.gusts;
        let [along, turn] = gusting(s.gust, std::array::from_fn(|k| g[k][0] * x + g[k][1] * z + p[k]));
        let speed = s.wind * along;
        [js_cos(s.wind_dir + turn) * speed, js_sin(s.wind_dir + turn) * speed]
    }
}

/// A flash (`weather.ts:Strike`): its time (s), point, whether it reaches the ground, the size of its explosion there, a number for
/// its drawing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Strike {
    pub t: f64,
    pub x: f64,
    pub z: f64,
    pub ground: bool,
    pub radius: f64,
    pub seed: f64,
}

impl Weather {
    /// The flashes between `t0` and `t1` (s), drawn from the seed, the event and the second (`weather.ts:strikes`): the page and the
    /// authority work out the same ones, whatever the steps they ask in.
    pub fn strikes(&self, t0: f64, t1: f64, out: &mut Vec<Strike>) {
        type D = WeatherDefaults;
        for (i, e) in self.events.iter().enumerate() {
            let Some(l) = e.lightning.as_ref() else { continue };
            if t1 <= e.at.unwrap_or(0.0) {
                continue;
            }
            let rate = l.rate.unwrap_or(D::LIGHTNING_RATE);
            let head = (self.seed_int ^ ((i as i32) + 1).wrapping_mul(73856093)).wrapping_mul(19349663);
            let mut k = t0.floor();
            while k < t1 {
                let ki = k as i64 as i32;
                for j in 0..rate.ceil().max(0.0) as i32 {
                    let r = |n: i32| -> f64 {
                        let mut h = head ^ ki.wrapping_mul(83492791) ^ (j * 8 + n + 1).wrapping_mul(2654435769u32 as i32);
                        h = (h ^ ((h as u32) >> 15) as i32).wrapping_mul(2246822519u32 as i32);
                        h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(3266489917u32 as i32);
                        ((h ^ ((h as u32) >> 16) as i32) as u32) as f64 / 4294967296.0
                    };
                    let t = k + r(0);
                    if t < t0 || t >= t1 || r(1) >= (rate - j as f64) * share(e, t) {
                        continue;
                    }
                    let (x, z);
                    if let Some(f) = e.front.as_ref() {
                        let dir = f.dir.unwrap_or_else(|| self.state(t).wind_dir);
                        let (c, n) = (js_cos(dir), js_sin(dir));
                        let centre = match l.centre.as_ref().and_then(Value::as_f64) {
                            Some(v) => v,
                            None => front_centre(f, dir),
                        };
                        let length = l.length.unwrap_or_else(|| match f.length {
                            Some(v) if v != 0.0 => v,
                            _ => D::LIGHTNING_LENGTH,
                        });
                        let across = centre + (r(2) - 0.5) * length;
                        // (from the line to a third of what is behind it: where its towers are)
                        let along = front_start(f, dir)
                            + f.speed.unwrap_or(D::FRONT_SPEED) * (t - e.at.unwrap_or(0.0))
                            + front_bend(across, f.wobble.unwrap_or(D::FRONT_WOBBLE), f.bend.unwrap_or(D::FRONT_BEND))
                            - r(3) * f.behind.unwrap_or(D::FRONT_BEHIND) * 0.35;
                        x = c * along - n * across;
                        z = n * along + c * across;
                    } else {
                        let at = match l.centre.as_ref().and_then(Value::as_array) {
                            Some(a) => [a.first().and_then(Value::as_f64).unwrap_or(0.0), a.get(1).and_then(Value::as_f64).unwrap_or(0.0)],
                            None => [0.0, 0.0],
                        };
                        let a = r(2) * TAU;
                        let far = r(3).sqrt() * l.reach.unwrap_or(D::LIGHTNING_REACH);
                        x = at[0] + js_cos(a) * far;
                        z = at[1] + js_sin(a) * far;
                    }
                    out.push(Strike {
                        t,
                        x,
                        z,
                        ground: r(4) < l.ground.unwrap_or(D::LIGHTNING_GROUND),
                        radius: l.radius.unwrap_or(D::LIGHTNING_RADIUS),
                        seed: r(5),
                    });
                }
                k += 1.0;
            }
        }
    }
}

/// How long a flash lasts (s, `FLASH_TIME`).
pub const FLASH_TIME: f64 = 0.45;

/// The strength of a flash `age` s after it (`weather.ts:flashAt`): a stroke and its return strokes, each its own by its seed, 0 when over.
pub fn flash_at(age: f64, seed: f64) -> f64 {
    if !(0.0..=FLASH_TIME).contains(&age) {
        return 0.0;
    }
    let again = 0.09 + 0.1 * seed;
    (-age / 0.05).exp() + if age > again { 0.7 * (-(age - again) / 0.06).exp() } else { 0.0 }
}

/// A bolt's segments (`BOLT_SEGMENTS`) and the numbers of each (`BOLT_FLOATS`: a, b, its width in metres).
pub const BOLT_SEGMENTS: usize = 44;
pub const BOLT_FLOATS: usize = 7;

/// A bolt's segments from the clouds' `top` down to the ground's `bottom`, pushed on `out` (`weather.ts:boltPath`): the main channel
/// by midpoint displacement and two branches, drawn from the flash's seed: the same on every client.
pub fn bolt_path(s: &Strike, top: f64, bottom: f64, out: &mut Vec<f64>) {
    let mut seed = (s.seed * 2147483646.0).floor() as i64 + 1;
    let mut draw = || {
        seed = (seed * 16807) % 2147483647;
        seed as f64 / 2147483647.0 - 0.5
    };
    let h = (top - bottom).max(1.0);
    let x0 = s.x + draw() * h * 0.5;
    let z0 = s.z + draw() * h * 0.5;
    let mut pts: Vec<f64> = vec![x0, top, z0, s.x, bottom, s.z];
    let mut amp = h * 0.16;
    for _ in 0..5 {
        let mut i = pts.len() as i64 - 6;
        while i >= 0 {
            let u = i as usize;
            let mx = (pts[u] + pts[u + 3]) / 2.0 + draw() * amp;
            let my = (pts[u + 1] + pts[u + 4]) / 2.0 + draw() * amp * 0.4;
            let mz = (pts[u + 2] + pts[u + 5]) / 2.0 + draw() * amp;
            pts.splice(u + 3..u + 3, [mx, my, mz]);
            i -= 3;
        }
        amp *= 0.55;
    }
    let seg = |a: &[f64], i: usize, j: usize, width: f64, out: &mut Vec<f64>| out.extend_from_slice(&[a[i], a[i + 1], a[i + 2], a[j], a[j + 1], a[j + 2], width]);
    let n = pts.len() / 3;
    for i in 0..n - 1 {
        seg(&pts, i * 3, (i + 1) * 3, h * 0.0016, out);
    }
    // (two branches from the upper half, going down and away)
    for _ in 0..2 {
        let from = ((0.2 + (draw() + 0.5) * 0.4) * n as f64).floor() as usize * 3;
        let dir = [draw() * 0.8, -0.5 - (draw() + 0.5) * 0.4, draw() * 0.8];
        let len = h * (0.04 + (draw() + 0.5) * 0.03);
        let mut arm = vec![pts[from], pts[from + 1], pts[from + 2]];
        for _ in 0..6 {
            let last = arm.len() - 3;
            let ax = arm[last] + (dir[0] + draw() * 0.5) * len;
            let ay = arm[last + 1] + (dir[1] + draw() * 0.3) * len;
            let az = arm[last + 2] + (dir[2] + draw() * 0.5) * len;
            arm.extend_from_slice(&[ax, ay, az]);
            seg(&arm, last, last + 3, h * 0.0007, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gusts leave the wind its mean speed and heading, rise higher over it than they fall under it, never stop it, and are none where it has none.
    #[test]
    fn gusts_rise_higher_than_the_lulls_are_deep() {
        let wind = |gust: f64| Weather::new(&serde_json::from_value::<WeatherDoc>(serde_json::json!({"wind": 10, "windDir": 0.7, "gust": gust})).unwrap(), 5);
        let to = [0.7f64.cos(), 0.7f64.sin()];
        let (mut sum, mut least, mut most, mut across) = (0.0, f64::INFINITY, 0.0f64, 0.0);
        let (mut w, n) = (wind(0.5), 40_000);
        for k in 0..n {
            let at = f64::from(k);
            let [x, z] = w.wind(37.0 * (at % 83.0) - 1500.0, 0.73 * at, 0.31 * at);
            let speed = x.hypot(z);
            (sum, least, most) = (sum + speed, least.min(speed), most.max(speed));
            across += (z * to[0] - x * to[1]) / speed;
        }
        let mean = sum / f64::from(n);
        assert!((mean - 10.0).abs() < 0.2 && (across / f64::from(n)).abs() < 0.02, "{mean} m/s, {} aside", across / f64::from(n));
        assert!(most - mean > 1.4 * (mean - least) && least > 5.0 && most < 20.0, "from {least} to {most} m/s about {mean}");
        // (the strongest: it never stops, nor turns back)
        let mut w = wind(1.0);
        for k in 0..n {
            let [x, z] = w.wind(11.0 * f64::from(k % 97), 0.0, 0.31 * f64::from(k));
            assert!(x * to[0] + z * to[1] > 0.8, "{x} {z}");
        }
        let still = wind(0.0).wind(120.0, -40.0, 33.0);
        assert!((still[0] - 10.0 * to[0]).abs() < 1e-12 && (still[1] - 10.0 * to[1]).abs() < 1e-12);
    }

    #[test]
    fn swell_heading_is_independent_of_air_and_front_motion() {
        let mut value = serde_json::json!({"sea":0.55,"wind":4,"windDir":0.1,
            "events":[{"at":0,"fade":2,"windDir":1.8,"sea":0.7,
                "front":{"dir":0.2,"speed":50,"start":-9000,"ahead":3500,"behind":60000,"rim":4000}}]});
        let mut original = Weather::from_value(Some(&value), 3);
        value["swellDir"] = serde_json::json!(std::f64::consts::PI);
        let mut changed = Weather::from_value(Some(&value), 3);
        for t in [0.0, 1.0, 30.0] {
            let at = |w: &Weather| w.sea_at_point(2.0, 5.0, t);
            let heading = |w: &Weather| at(w).s.atan2(at(w).c) + SEA_WIND;
            assert!((heading(&original) - 0.1).abs() < 1e-10);
            assert!((heading(&changed) - std::f64::consts::PI).abs() < 1e-10);
            assert_eq!(at(&original).gain, at(&changed).gain);
            assert_eq!(original.drift(t), changed.drift(t));
        }
    }

    #[test]
    fn a_front_brings_its_storm_behind_its_line() {
        let doc: WeatherDoc = serde_json::from_str(
            r#"{"clouds":0.3,"wind":4,"windDir":0,"events":[{"at":0,"fade":0,"clouds":1,"storm":0.95,"rain":0.9,
                "front":{"dir":0,"speed":50,"start":-9000,"ahead":3500,"behind":60000,"rim":4000,"shelf":1800}}]}"#,
        )
        .unwrap();
        let w = Weather::new(&doc, 7);
        assert!(w.active());
        // (the line at -9000 + 50 t along +x: far ahead of it, the scene's own state)
        let ahead = w.state_at(0.0, 0.0, 0.0);
        assert!((ahead.clouds - 0.3).abs() < 1e-9 && ahead.storm == 0.0);
        // (at t = 200 s the line is at +1000 m: the origin 1 km behind it, under its storm and rain)
        let under = w.state_at(0.0, 0.0, 200.0);
        assert!(under.clouds > 0.99 && under.storm > 0.9 && under.rain > 0.2, "{under:?}");
        let mut out = [0.0; 29];
        assert!(w.front_frame(200.0, &mut out));
        assert!((out[2] - 1000.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod preset_names {
    use super::*;

    /// The weather presets are named in English (the oracle's too, since 30/11): each but `clear` sets something, a French one nothing.
    #[test]
    fn weather_presets_have_english_names() {
        for name in crate::WEATHER_PRESETS {
            assert_eq!(weather_preset(name) == WeatherFields::default(), *name == "clear", "{name}");
        }
        for old in ["nuageux", "pluie", "neige", "orage"] {
            assert_eq!(weather_preset(old), WeatherFields::default(), "{old}");
            assert!(!crate::WEATHER_PRESETS.contains(&old), "{old}");
        }
    }
}
