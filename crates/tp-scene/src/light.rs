//! What a scene sets of its light, of the image made of it and of its water's colour: `environment.light`, `environment.tone`, `water.look` and
//! `water.riverLook` (`docs/architecture/lighting.md`).
//!
//! Every field is optional, and what is left out is the engine's: the constants below, those the renderer had in its code. [`SceneLight`],
//! [`SceneTone`] and [`WaterLook`] are the same with nothing missing, what the renderer reads. The light's numbers are shares of what a white
//! face gives back: lit by 1, it is as bright as the image goes at an exposure of 1.

use serde::{Deserialize, Serialize};

use crate::format::{SceneDescription, SeaSpec};

/// The sun's light in the day, and the sky's (on a face turned up).
pub const DAY_SUN: [f32; 3] = [0.66, 0.64, 0.60];
pub const DAY_SKY: [f32; 3] = [0.38, 0.40, 0.44];
/// The same with the sun low, and the glow of the sky around it.
pub const LOW_SUN: [f32; 3] = [0.95, 0.45, 0.20];
pub const LOW_SKY: [f32; 3] = [0.30, 0.26, 0.30];
pub const LOW_GLOW: [f32; 3] = [1.0, 0.42, 0.16];
/// The sine of the sun's height under which its light begins to turn to the morning's or the evening's (23.6°).
pub const GOLDEN: f32 = 0.40;
/// The sun's course: how far it leans toward +Z (its share of a vertical of 1 at noon: 70.7° high there), the hours it rises and sets at.
pub const COURSE_LEAN: f32 = 0.35;
pub const SUNRISE: f32 = 6.0;
pub const SUNSET: f32 = 18.0;

/// What clear water takes from the light a metre (the sea's, the lakes'), and the colour it gives back where it is deep.
pub const CLEAR_ABSORPTION: [f32; 3] = [0.42, 0.12, 0.09];
pub const CLEAR_COLOR: [f32; 3] = [0.015, 0.075, 0.09];
/// What a river's silt takes on top of it, and the colour of its water.
pub const SILT_ABSORPTION: [f32; 3] = [1.3, 1.1, 1.2];
pub const RIVER_COLOR: [f32; 3] = [0.03, 0.07, 0.055];
/// Seen from under the surface: what the water takes a metre of sight, what it takes of the light a metre down, and its haze.
pub const UNDER_ABSORPTION: [f32; 3] = [0.48, 0.18, 0.15];
pub const UNDER_DIMMING: [f32; 3] = [0.21, 0.06, 0.045];
pub const UNDER_COLOR: [f32; 3] = [0.02, 0.09, 0.11];
/// The sun seen through a thin crest.
pub const CREST_COLOR: [f32; 3] = [0.02, 0.12, 0.1];

/// `environment.light`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LightSpec {
    /// The sun's strength, in times the engine's (0 to 8, default 1). The moon's stays.
    #[serde(default)]
    pub sun: Option<f64>,
    /// The strength of the sky's light by day, what the shade gets (0 to 8, default 1). The night's stays.
    #[serde(default)]
    pub sky: Option<f64>,
    /// The strength of the sunlight thrown back by the ground, what lights a wall in the shade beside it (0 to 4, default 1).
    #[serde(default)]
    pub bounce: Option<f64>,
    /// The colours of the two lights, the sun high.
    #[serde(default)]
    pub day: Option<DayLight>,
    /// The colours with the sun low, before noon and after it.
    #[serde(default)]
    pub morning: Option<LowLight>,
    #[serde(default)]
    pub evening: Option<LowLight>,
    /// The sun's height (degrees, 2 to 80, default 23.6) under which its light begins to turn to the morning's or the evening's.
    #[serde(default)]
    pub golden: Option<f64>,
    #[serde(default)]
    pub course: Option<CourseSpec>,
}

/// `environment.light.day` (its sky and its fog are the environment's own).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DayLight {
    #[serde(default)]
    pub sun_light: Option<[f64; 3]>,
    #[serde(default)]
    pub sky_light: Option<[f64; 3]>,
}

/// `environment.light.morning` and `evening`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LowLight {
    #[serde(default)]
    pub sun_light: Option<[f64; 3]>,
    #[serde(default)]
    pub sky_light: Option<[f64; 3]>,
    /// The sky's own colour and the fog's, the sun on the horizon (default: the environment's, warmed).
    #[serde(default)]
    pub sky: Option<[f64; 3]>,
    #[serde(default)]
    pub fog: Option<[f64; 3]>,
    /// The glow of the sky around the sun.
    #[serde(default)]
    pub glow: Option<[f64; 3]>,
}

/// `environment.light.course`: the sun's way through the sky.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct CourseSpec {
    /// The whole course turned about the vertical, degrees from +X toward +Z (-360 to 360, default 0: it rises toward +X and passes over +Z).
    #[serde(default)]
    pub turn: Option<f64>,
    /// How high the sun stands at noon, degrees (5 to 90, default 70.7).
    #[serde(default)]
    pub noon: Option<f64>,
    /// The hours it rises and sets at (default 6 and 18; a day of 2 to 22 hours).
    #[serde(default)]
    pub sunrise: Option<f64>,
    #[serde(default)]
    pub sunset: Option<f64>,
}

/// How the image's light is laid on the screen (`environment.tone.curve`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToneCurve {
    /// Colours kept as they are up to 0.76, what is over it rolled off (the engine's).
    Neutral,
    /// A film's: a long roll-off, its brightest colours paler.
    Agx,
    /// Colours kept up to 0.8, each channel rolled off by itself.
    Shoulder,
}

/// `environment.tone`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ToneSpec {
    /// The image's light times this, after the eye's adaptation (0.05 to 16, default 1).
    #[serde(default)]
    pub exposure: Option<f64>,
    /// How many times brighter the eye makes a dark image at most (1: never, to 16; default the host's, 3).
    #[serde(default)]
    pub adapt: Option<f64>,
    /// Default the host's, `neutral`.
    #[serde(default)]
    pub curve: Option<ToneCurve>,
    /// The spread of the light about a middle grey of 0.18 (0.5 to 2, default 1).
    #[serde(default)]
    pub contrast: Option<f64>,
    /// The strength of the colours (0: grey, to 2; default 1).
    #[serde(default)]
    pub saturation: Option<f64>,
}

/// `water.look` and `water.riverLook`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WaterLookSpec {
    /// What a metre of it takes from the red, the green and the blue (1/m, 0 to 20): a share `1 - exp(-a)`.
    #[serde(default)]
    pub absorption: Option<[f64; 3]>,
    /// The colour it gives back by itself, what it is where its bed is no longer seen (0 to 4).
    #[serde(default)]
    pub color: Option<[f64; 3]>,
}

fn f3(c: [f64; 3]) -> [f32; 3] {
    c.map(|v| v as f32)
}

/// The colours of a low sun, nothing missing but a sky and a fog of its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowSun {
    pub sun_light: [f32; 3],
    pub sky_light: [f32; 3],
    pub glow: [f32; 3],
    pub sky: Option<[f32; 3]>,
    pub fog: Option<[f32; 3]>,
}

impl Default for LowSun {
    fn default() -> Self {
        Self { sun_light: LOW_SUN, sky_light: LOW_SKY, glow: LOW_GLOW, sky: None, fog: None }
    }
}

impl LowSun {
    fn of(s: Option<&LowLight>) -> Self {
        let Some(s) = s else { return Self::default() };
        Self {
            sun_light: s.sun_light.map_or(LOW_SUN, f3),
            sky_light: s.sky_light.map_or(LOW_SKY, f3),
            glow: s.glow.map_or(LOW_GLOW, f3),
            sky: s.sky.map(f3),
            fog: s.fog.map(f3),
        }
    }
}

/// The sun's way through the sky.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunCourse {
    /// Turned about the vertical (radians, from +X toward +Z).
    pub turn: f32,
    /// How far it leans toward +Z before the turn, for a vertical of 1 at noon.
    pub lean: f32,
    pub sunrise: f32,
    pub sunset: f32,
}

impl Default for SunCourse {
    fn default() -> Self {
        Self { turn: 0.0, lean: COURSE_LEAN, sunrise: SUNRISE, sunset: SUNSET }
    }
}

/// `environment.light`, nothing missing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneLight {
    pub sun: f32,
    pub sky: f32,
    pub bounce: f32,
    pub day_sun: [f32; 3],
    pub day_sky: [f32; 3],
    pub morning: LowSun,
    pub evening: LowSun,
    /// The sine of the height its colours begin to turn at.
    pub golden: f32,
    pub course: SunCourse,
}

impl Default for SceneLight {
    fn default() -> Self {
        Self {
            sun: 1.0,
            sky: 1.0,
            bounce: 1.0,
            day_sun: DAY_SUN,
            day_sky: DAY_SKY,
            morning: LowSun::default(),
            evening: LowSun::default(),
            golden: GOLDEN,
            course: SunCourse::default(),
        }
    }
}

impl SceneLight {
    /// The light `desc` asks for, the engine's where it asks for none.
    pub fn of(desc: &SceneDescription) -> Self {
        let Some(s) = desc.environment.as_ref().and_then(|e| e.light.as_ref()) else { return Self::default() };
        let one = |v: Option<f64>| v.unwrap_or(1.0) as f32;
        let day = s.day.clone().unwrap_or_default();
        let course = s.course.clone().unwrap_or_default();
        Self {
            sun: one(s.sun),
            sky: one(s.sky),
            bounce: one(s.bounce),
            day_sun: day.sun_light.map_or(DAY_SUN, f3),
            day_sky: day.sky_light.map_or(DAY_SKY, f3),
            morning: LowSun::of(s.morning.as_ref()),
            evening: LowSun::of(s.evening.as_ref()),
            golden: s.golden.map_or(GOLDEN, |d| d.to_radians().sin() as f32),
            course: SunCourse {
                turn: course.turn.unwrap_or(0.0).to_radians() as f32,
                // (90° high at noon: no lean at all, not the 6e-17 of a cosine)
                lean: course.noon.map_or(COURSE_LEAN, |d| if d >= 90.0 { 0.0 } else { (1.0 / d.to_radians().tan()) as f32 }),
                sunrise: course.sunrise.map_or(SUNRISE, |h| h as f32),
                sunset: course.sunset.map_or(SUNSET, |h| h as f32),
            },
        }
    }
}

/// `environment.tone`, nothing missing but what stays the host's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneTone {
    pub exposure: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub adapt: Option<f32>,
    pub curve: Option<ToneCurve>,
}

impl Default for SceneTone {
    fn default() -> Self {
        Self { exposure: 1.0, contrast: 1.0, saturation: 1.0, adapt: None, curve: None }
    }
}

impl SceneTone {
    /// The image `desc` asks for.
    pub fn of(desc: &SceneDescription) -> Self {
        let Some(s) = desc.environment.as_ref().and_then(|e| e.tone.as_ref()) else { return Self::default() };
        let one = |v: Option<f64>| v.unwrap_or(1.0) as f32;
        Self {
            exposure: one(s.exposure),
            contrast: one(s.contrast),
            saturation: one(s.saturation),
            adapt: s.adapt.map(|v| v as f32),
            curve: s.curve,
        }
    }
}

/// The colour of a scene's waters, nothing missing: the clear one (the sea, the lakes), the rivers', the one seen from under the surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterLook {
    pub absorption: [f32; 3],
    pub color: [f32; 3],
    /// What the rivers take on top of the clear water, what they take of the light on its way down to their bed, and their colour.
    pub silt: [f32; 3],
    pub river_down: [f32; 3],
    pub river_color: [f32; 3],
    pub under_absorption: [f32; 3],
    pub under_dimming: [f32; 3],
    pub under_color: [f32; 3],
    pub crest_color: [f32; 3],
    /// The foam at the foot of the rocks that stand in the sea (`water.sea.foam`).
    pub foam: f32,
}

impl Default for WaterLook {
    fn default() -> Self {
        Self {
            absorption: CLEAR_ABSORPTION,
            color: CLEAR_COLOR,
            silt: SILT_ABSORPTION,
            river_down: CLEAR_ABSORPTION,
            river_color: RIVER_COLOR,
            under_absorption: UNDER_ABSORPTION,
            under_dimming: UNDER_DIMMING,
            under_color: UNDER_COLOR,
            crest_color: CREST_COLOR,
            foam: 0.0,
        }
    }
}

impl WaterLook {
    /// The waters `desc` asks for. The clear water's two numbers say what is seen from under it and through its crests too, each changed in
    /// the proportion they are; the rivers keep the engine's whatever the sea's are.
    pub fn of(desc: &SceneDescription) -> Self {
        let mut o = Self::default();
        let Some(w) = desc.water.as_ref() else { return o };
        o.foam = w.sea.as_ref().and_then(|s| s.foam).unwrap_or(0.0) as f32;
        let scaled = |v: [f32; 3], of: [f32; 3], to: [f32; 3]| [0, 1, 2].map(|i| v[i] * to[i] / of[i]);
        if let Some(a) = w.look.as_ref().and_then(|l| l.absorption).map(f3) {
            o.absorption = a;
            o.under_absorption = scaled(UNDER_ABSORPTION, CLEAR_ABSORPTION, a);
            o.under_dimming = scaled(UNDER_DIMMING, CLEAR_ABSORPTION, a);
            o.silt = [0, 1, 2].map(|i| CLEAR_ABSORPTION[i] + SILT_ABSORPTION[i] - a[i]);
        }
        if let Some(c) = w.look.as_ref().and_then(|l| l.color).map(f3) {
            o.color = c;
            o.under_color = scaled(UNDER_COLOR, CLEAR_COLOR, c);
            o.crest_color = scaled(CREST_COLOR, CLEAR_COLOR, c);
        }
        if let Some(a) = w.river_look.as_ref().and_then(|l| l.absorption).map(f3) {
            o.silt = [0, 1, 2].map(|i| a[i] - o.absorption[i]);
            // (a river's silt is in what it takes on the way to the eye, not on the way down; clearer than clear water, it takes less there too)
            o.river_down = [0, 1, 2].map(|i| a[i].min(CLEAR_ABSORPTION[i]));
        }
        if let Some(c) = w.river_look.as_ref().and_then(|l| l.color).map(f3) {
            o.river_color = c;
        }
        o
    }
}

fn check(v: Option<f64>, name: &str, lo: f64, hi: f64) -> Result<(), String> {
    match v {
        Some(v) if !(v.is_finite() && v >= lo && v <= hi) => Err(format!("{name} must be between {lo} and {hi}, got {v}")),
        _ => Ok(()),
    }
}

fn check3(c: Option<[f64; 3]>, name: &str, what: &str, hi: f64) -> Result<(), String> {
    match c {
        Some(c) if !c.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= hi) => {
            Err(format!("{name} must be {what}, each between 0 and {hi}, got {c:?}"))
        }
        _ => Ok(()),
    }
}

const COLOR: &str = "an [r, g, b] colour";

/// What `environment.light` may not ask for.
pub fn validate_light(s: &LightSpec) -> Result<(), String> {
    check(s.sun, "sun", 0.0, 8.0)?;
    check(s.sky, "sky", 0.0, 8.0)?;
    check(s.bounce, "bounce", 0.0, 4.0)?;
    check(s.golden, "golden", 2.0, 80.0)?;
    if let Some(d) = &s.day {
        check3(d.sun_light, "day.sunLight", COLOR, 8.0)?;
        check3(d.sky_light, "day.skyLight", COLOR, 8.0)?;
    }
    for (name, l) in [("morning", &s.morning), ("evening", &s.evening)] {
        if let Some(l) = l {
            for (field, c) in [("sunLight", l.sun_light), ("skyLight", l.sky_light), ("sky", l.sky), ("fog", l.fog), ("glow", l.glow)] {
                check3(c, &format!("{name}.{field}"), COLOR, 8.0)?;
            }
        }
    }
    if let Some(c) = &s.course {
        check(c.turn, "course.turn", -360.0, 360.0)?;
        check(c.noon, "course.noon", 5.0, 90.0)?;
        check(c.sunrise, "course.sunrise", 0.0, 24.0)?;
        check(c.sunset, "course.sunset", 0.0, 24.0)?;
        let (a, b) = (c.sunrise.unwrap_or(f64::from(SUNRISE)), c.sunset.unwrap_or(f64::from(SUNSET)));
        if !(2.0..=22.0).contains(&(b - a)) {
            return Err(format!("course.sunset must come 2 to 22 hours after course.sunrise, got {a} and {b}"));
        }
    }
    Ok(())
}

/// What `environment.tone` may not ask for.
pub fn validate_tone(s: &ToneSpec) -> Result<(), String> {
    check(s.exposure, "exposure", 0.05, 16.0)?;
    check(s.adapt, "adapt", 1.0, 16.0)?;
    check(s.contrast, "contrast", 0.5, 2.0)?;
    check(s.saturation, "saturation", 0.0, 2.0)
}

/// What `water.sea` may not ask for.
pub fn validate_sea(s: &SeaSpec) -> Result<(), String> {
    check(s.foam, "foam", 0.0, 1.0)
}

/// What `water.look` and `water.riverLook` may not ask for.
pub fn validate_water_look(s: &WaterLookSpec) -> Result<(), String> {
    check3(s.absorption, "absorption", "[r, g, b] shares a metre", 20.0)?;
    check3(s.color, "color", COLOR, 4.0)
}
