//! What a scene may ask of its light, of its image and of its waters (`environment.light`, `environment.tone`, `water.look`,
//! `water.riverLook`): the engine's own without them, what they say with them, a load stopped by what they may not say.

use serde_json::{Value, json};
use tp_scene::light::LowSun;
use tp_scene::{FsAssetSource, MemoryAssetSource, SceneDescription, SceneLight, SceneTone, ToneCurve, WaterLook, list_scenes, load_scene};

/// The smallest scene, with that environment and that water.
fn loaded(environment: Value, water: Value) -> Result<SceneDescription, String> {
    let scene = json!({
        "format": "voxel-scene/1", "seed": 1, "environment": environment, "water": water,
        "objects": [{ "id": "box", "name": "Box", "material": "stone", "dims": [4, 4, 4], "position": [0, 0, 0], "generator": { "type": "solid" } }]
    });
    let mut files = MemoryAssetSource::new();
    files.insert_text("light.json", scene.to_string());
    load_scene("light", &files).map(|s| s.description).map_err(|e| e.to_string())
}

fn light(v: Value) -> Result<SceneLight, String> {
    loaded(json!({ "light": v }), json!({})).map(|d| SceneLight::of(&d))
}

#[test]
fn a_scene_that_asks_for_nothing_keeps_the_engines_light() {
    for (e, w) in [(json!({}), json!({})), (json!({ "light": {}, "tone": {} }), json!({ "look": {}, "riverLook": {} }))] {
        let d = loaded(e, w).unwrap();
        assert_eq!((SceneLight::of(&d), SceneTone::of(&d), WaterLook::of(&d)), Default::default());
    }
    // (the numbers the renderer and its shaders had in their code)
    let l = SceneLight::default();
    assert_eq!((l.sun, l.sky, l.bounce, l.golden), (1.0, 1.0, 1.0, 0.40));
    assert_eq!((l.day_sun, l.day_sky), ([0.66, 0.64, 0.60], [0.38, 0.40, 0.44]));
    let low = LowSun { sun_light: [0.95, 0.45, 0.20], sky_light: [0.30, 0.26, 0.30], glow: [1.0, 0.42, 0.16], sky: None, fog: None };
    assert_eq!((l.morning, l.evening), (low, low));
    assert_eq!((l.course.turn, l.course.lean, l.course.sunrise, l.course.sunset), (0.0, 0.35, 6.0, 18.0));
    let w = WaterLook::default();
    assert_eq!((w.absorption, w.color, w.silt, w.river_color), ([0.42, 0.12, 0.09], [0.015, 0.075, 0.09], [1.3, 1.1, 1.2], [0.03, 0.07, 0.055]));
    assert_eq!((w.under_absorption, w.under_dimming, w.under_color, w.crest_color, w.river_down), ([0.48, 0.18, 0.15], [0.21, 0.06, 0.045], [0.02, 0.09, 0.11], [0.02, 0.12, 0.1], w.absorption));
    assert_eq!(w.foam, 0.0);
    // (the repository's scenes: all of them but the one made for this ask for none)
    let dir = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    for s in list_scenes(&dir).unwrap().iter().filter(|s| s.id != "test-light") {
        let Ok(text) = std::fs::read_to_string(format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/{}.json"), s.id)) else { continue };
        let d: Value = serde_json::from_str(&text).unwrap();
        assert!(d["environment"]["light"].is_null() && d["environment"]["tone"].is_null() && d["water"]["look"].is_null(), "{}", s.id);
    }
}

#[test]
fn a_scene_sets_its_light() {
    let l = light(json!({
        "sun": 1.5, "sky": 0.5, "bounce": 0.25, "golden": 30,
        "day": { "sunLight": [0.7, 0.65, 0.55] },
        "morning": { "sunLight": [1, 0.6, 0.4], "sky": [0.5, 0.4, 0.6], "fog": [0.9, 0.7, 0.6] },
        "evening": { "skyLight": [0.2, 0.2, 0.3], "glow": [1, 0.2, 0.1] },
        "course": { "turn": 90, "noon": 45, "sunrise": 5, "sunset": 21 }
    }))
    .unwrap();
    assert_eq!((l.sun, l.sky, l.bounce), (1.5, 0.5, 0.25));
    assert!((l.golden - 0.5).abs() < 1e-6, "the sine of 30 degrees: {}", l.golden);
    assert_eq!((l.day_sun, l.day_sky), ([0.7, 0.65, 0.55], SceneLight::default().day_sky));
    assert_eq!((l.morning.sun_light, l.morning.sky, l.morning.fog), ([1.0, 0.6, 0.4], Some([0.5, 0.4, 0.6]), Some([0.9, 0.7, 0.6])));
    assert_eq!(l.morning.glow, LowSun::default().glow, "what it leaves out stays the engine's");
    assert_eq!((l.evening.sun_light, l.evening.sky_light, l.evening.glow), (LowSun::default().sun_light, [0.2, 0.2, 0.3], [1.0, 0.2, 0.1]));
    assert!((l.course.turn - std::f32::consts::FRAC_PI_2).abs() < 1e-6 && (l.course.lean - 1.0).abs() < 1e-6, "{:?}", l.course);
    assert_eq!((l.course.sunrise, l.course.sunset), (5.0, 21.0));
    assert_eq!(light(json!({ "course": { "noon": 90 } })).unwrap().course.lean, 0.0, "a sun straight up at noon");
}

#[test]
fn a_scene_sets_its_image() {
    let d = loaded(json!({ "tone": { "exposure": 1.2, "adapt": 1, "curve": "agx", "contrast": 1.1, "saturation": 0.9 } }), json!({})).unwrap();
    assert_eq!(SceneTone::of(&d), SceneTone { exposure: 1.2, contrast: 1.1, saturation: 0.9, adapt: Some(1.0), curve: Some(ToneCurve::Agx) });
    let d = loaded(json!({ "tone": { "exposure": 2 } }), json!({})).unwrap();
    assert_eq!(SceneTone::of(&d), SceneTone { exposure: 2.0, ..Default::default() });
}

#[test]
fn a_scene_sets_the_colour_of_its_waters() {
    let near = |a: [f32; 3], b: [f32; 3]| assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5), "{a:?} against {b:?}");
    let engine = WaterLook::default();
    // (the sea's absorption doubled: what is seen from under it with it; the rivers as they were)
    let d = loaded(json!({}), json!({ "look": { "absorption": [0.84, 0.24, 0.18], "color": [0.03, 0.15, 0.18] } })).unwrap();
    let w = WaterLook::of(&d);
    assert_eq!((w.absorption, w.color), ([0.84, 0.24, 0.18], [0.03, 0.15, 0.18]));
    near(w.under_absorption, engine.under_absorption.map(|v| 2.0 * v));
    near(w.under_dimming, engine.under_dimming.map(|v| 2.0 * v));
    near(w.under_color, engine.under_color.map(|v| 2.0 * v));
    near(w.crest_color, engine.crest_color.map(|v| 2.0 * v));
    near([0, 1, 2].map(|i| w.absorption[i] + w.silt[i]), [1.72, 1.22, 1.29]);
    assert_eq!((w.river_down, w.river_color), (engine.river_down, engine.river_color));
    // (a marsh's water, the sea's kept; a river clearer than the sea takes less on the way down too)
    let d = loaded(json!({}), json!({ "riverLook": { "absorption": [2, 2.5, 4], "color": [0.06, 0.05, 0.02] } })).unwrap();
    let w = WaterLook::of(&d);
    assert_eq!((w.absorption, w.color, w.under_color), (engine.absorption, engine.color, engine.under_color));
    near([0, 1, 2].map(|i| w.absorption[i] + w.silt[i]), [2.0, 2.5, 4.0]);
    assert_eq!((w.river_down, w.river_color), (engine.river_down, [0.06, 0.05, 0.02]));
    let d = loaded(json!({}), json!({ "riverLook": { "absorption": [0.3, 0.05, 0.04] } })).unwrap();
    assert_eq!(WaterLook::of(&d).river_down, [0.3, 0.05, 0.04]);
    let d = loaded(json!({}), json!({ "sea": { "level": 0, "foam": 0.7 } })).unwrap();
    assert_eq!(WaterLook::of(&d), WaterLook { foam: 0.7, ..engine });
}

#[test]
fn what_a_light_may_not_be_stops_the_load() {
    let refused = |environment: Value, water: Value, says: &[&str]| {
        let e = loaded(environment.clone(), water.clone()).expect_err(&format!("{environment} {water} taken"));
        assert!(says.iter().all(|s| e.contains(s)), "{environment} {water}: '{e}' should say {says:?}");
    };
    let light = |v: Value, says: &[&str]| refused(json!({ "light": v }), json!({}), says);
    light(json!({ "sun": -1 }), &["environment.light: sun", "between 0 and 8", "-1"]);
    light(json!({ "sky": 9 }), &["sky must be between 0 and 8"]);
    light(json!({ "bounce": 5 }), &["bounce"]);
    light(json!({ "golden": 0 }), &["golden", "between 2 and 80"]);
    light(json!({ "day": { "sunLight": [1, -0.5, 1] } }), &["day.sunLight must be an [r, g, b] colour"]);
    light(json!({ "evening": { "fog": [1, 1, 20] } }), &["evening.fog"]);
    light(json!({ "course": { "noon": 2 } }), &["course.noon must be between 5 and 90"]);
    light(json!({ "course": { "turn": 1000 } }), &["course.turn"]);
    light(json!({ "course": { "sunrise": 19 } }), &["course.sunset must come 2 to 22 hours after course.sunrise, got 19 and 18"]);
    // (a name mistaken, a wrong kind of value: told, not left out)
    light(json!({ "sunn": 1 }), &["light.json", "unknown field `sunn`"]);
    light(json!({ "morning": { "color": [1, 1, 1] } }), &["unknown field `color`"]);
    light(json!({ "sun": "strong" }), &["invalid type"]);
    light(json!({ "day": { "sunLight": [1, 1] } }), &["invalid length 2"]);
    refused(json!({ "tone": { "exposure": 0 } }), json!({}), &["environment.tone: exposure must be between 0.05 and 16"]);
    refused(json!({ "tone": { "curve": "aces" } }), json!({}), &["unknown variant `aces`", "agx"]);
    refused(json!({ "tone": { "contrast": 3 } }), json!({}), &["contrast"]);
    refused(json!({ "tone": { "adapt": 0.5 } }), json!({}), &["adapt"]);
    refused(json!({}), json!({ "look": { "absorption": [-1, 0, 0] } }), &["water.look: absorption"]);
    refused(json!({}), json!({ "riverLook": { "color": [9, 0, 0] } }), &["water.riverLook: color"]);
    refused(json!({}), json!({ "sea": { "level": 0, "foam": 2 } }), &["water.sea: foam must be between 0 and 1"]);
    refused(json!({}), json!({ "look": { "colour": [0, 0, 0] } }), &["unknown field `colour`"]);
}
