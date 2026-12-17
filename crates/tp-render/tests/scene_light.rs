//! The light a scene asks for (`environment.light`), as the renderer works it out (`sky_at_with`).

use glam::Vec3;
use tp_render::{SkyState, sky_at, sky_at_with};
use tp_scene::light::{LowSun, SceneLight, SunCourse};

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// The renderer's `sky_at` before a scene could set its light, as it was.
fn sky_before(hours: Option<f32>, env_sky: [f32; 3], env_fog: [f32; 3], daylight: f32) -> SkyState {
    let fixed_sun = Vec3::new(-0.35, 1.0, 0.45).normalize();
    let Some(hours) = hours else {
        let d = 0.05 + 0.95 * daylight;
        return SkyState {
            light: fixed_sun.to_array(),
            light_color: [0.62 * d, 0.62 * d, 0.62 * d],
            sky_light: [0.40 * d, 0.41 * d, 0.43 * d],
            sky: [env_sky[0] * d, env_sky[1] * d, env_sky[2] * d],
            fog: [env_fog[0] * d, env_fog[1] * d, env_fog[2] * d],
            horizon: [0.0, 0.0, 0.0],
            stars: 0.0,
            sun: fixed_sun.to_array(),
            disc: 0.0,
            elevation: fixed_sun.y,
            day: daylight,
        };
    };

    let h = hours.rem_euclid(24.0);
    let a = ((h - 6.0) / 12.0) * std::f32::consts::PI;
    let sun = Vec3::new(a.cos(), a.sin(), 0.35).normalize();
    let e = sun.y;
    let day = smoothstep(-0.12, 0.18, e);
    let warm = 1.0 - smoothstep(0.02, 0.40, e);
    let up = smoothstep(-0.02, 0.05, e);
    let night = 1.0 - smoothstep(-0.20, -0.02, e);
    let moon = Vec3::new(-sun.x, (-sun.y).max(0.25), 0.2).normalize();

    let light_color = if e > -0.02 {
        let base = mix3([0.66, 0.64, 0.60], [0.95, 0.45, 0.20], warm);
        [base[0] * up, base[1] * up, base[2] * up]
    } else {
        [0.05 * night, 0.065 * night, 0.10 * night]
    };

    let night_sky = [0.008, 0.012, 0.03];
    let warm_sky = [env_sky[0] * 0.8 + 0.12, env_sky[1] * 0.75 + 0.03, env_sky[2] * 0.6];
    let sky = mix3(night_sky, mix3(env_sky, warm_sky, warm * 0.6), day);
    let fog = mix3([0.01, 0.014, 0.028], mix3(env_fog, [0.85, 0.55, 0.38], warm * 0.55), day);
    let sky_light = mix3([0.02, 0.025, 0.045], mix3([0.38, 0.40, 0.44], [0.30, 0.26, 0.30], warm), day);
    let horizon = [1.0 * warm * day, 0.42 * warm * day, 0.16 * warm * day];

    SkyState {
        light: if e > -0.02 { sun.with_y(e.max(0.012)).normalize().to_array() } else { moon.to_array() },
        light_color,
        sky_light,
        sky,
        fog,
        horizon,
        stars: 1.0 - smoothstep(-0.28, -0.02, e),
        sun: sun.to_array(),
        disc: smoothstep(-0.04, 0.01, e),
        elevation: e,
        day,
    }
}

/// Every number of a sky, as its bits.
fn bits(s: &SkyState) -> Vec<u32> {
    let mut v: Vec<f32> = Vec::new();
    for c in [s.light, s.light_color, s.sky_light, s.sky, s.fog, s.horizon, s.sun] {
        v.extend(c);
    }
    v.extend([s.stars, s.disc, s.elevation, s.day]);
    v.iter().map(|x| x.to_bits()).collect()
}

const SKY: [f32; 3] = [0.16, 0.36, 0.78];
const FOG: [f32; 3] = [0.75, 0.79, 0.84];

fn at(hour: f32, l: &SceneLight) -> SkyState {
    sky_at_with(Some(hour), SKY, FOG, 1.0, l)
}

#[test]
fn the_engines_own_light_is_the_same_to_the_bit() {
    let hours = (0..=2400).map(|k| Some(k as f32 * 0.01)).chain([None, Some(-3.0), Some(31.4)]);
    for h in hours {
        for (sky, fog, daylight) in [(SKY, FOG, 1.0), ([0.22, 0.48, 0.90], [0.70, 0.78, 0.88], 0.4)] {
            assert_eq!(bits(&sky_at(h, sky, fog, daylight)), bits(&sky_before(h, sky, fog, daylight)), "at {h:?}");
        }
    }
}

#[test]
fn a_scene_sets_the_strength_of_its_two_lights() {
    let l = SceneLight { sun: 1.5, sky: 0.5, ..Default::default() };
    let (a, b) = (at(11.0, &SceneLight::default()), at(11.0, &l));
    for i in 0..3 {
        assert!((b.light_color[i] - 1.5 * a.light_color[i]).abs() < 1e-5 && (b.sky_light[i] - 0.5 * a.sky_light[i]).abs() < 1e-5);
    }
    assert_eq!((a.sky, a.fog), (b.sky, b.fog), "the sky is as blue as it was: its own colour is the environment's");
    // (the night's own light is neither the sun's nor the day's)
    let (a, b) = (at(0.0, &SceneLight::default()), at(0.0, &l));
    assert_eq!((a.light_color, a.sky_light), (b.light_color, b.sky_light));
    // (the fixed sun of a scene without an hour takes them too)
    let b = sky_at_with(None, SKY, FOG, 1.0, &l);
    assert!((b.light_color[0] - 0.93).abs() < 1e-5 && (b.sky_light[0] - 0.20).abs() < 1e-5);
}

#[test]
fn the_morning_and_the_evening_have_their_own_colours() {
    let rose = LowSun { sun_light: [0.9, 0.5, 0.5], fog: Some([0.8, 0.5, 0.6]), ..Default::default() };
    let red = LowSun { sun_light: [1.0, 0.2, 0.05], glow: [1.0, 0.1, 0.0], ..Default::default() };
    let l = SceneLight { morning: rose, evening: red, ..Default::default() };
    let (am, pm) = (at(6.15, &l), at(17.85, &l));
    let hue = |c: [f32; 3]| [c[1] / c[0], c[2] / c[0]];
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 0.06 && (a[1] - b[1]).abs() < 0.06;
    assert!(near(hue(am.light_color), hue(rose.sun_light)), "{:?}", am.light_color);
    assert!(near(hue(pm.light_color), hue(red.sun_light)), "{:?}", pm.light_color);
    assert!(am.fog[2] > am.fog[1] && pm.fog[2] < pm.fog[1], "the morning's fog alone is its own");
    assert!(pm.horizon[1] < 0.5 * am.horizon[1], "the evening's glow");
    // (noon is the day's, and nothing jumps on the way)
    assert_eq!(at(12.0, &l).light_color, at(12.0, &SceneLight::default()).light_color);
    for l in [l, SceneLight { course: SunCourse { lean: 4.0, ..Default::default() }, ..l }] {
        for k in 0..2400 {
            let (a, b) = (at(k as f32 * 0.01, &l), at((k + 1) as f32 * 0.01, &l));
            for (x, y) in [(a.sky_light, b.sky_light), (a.sky, b.sky), (a.fog, b.fog), (a.horizon, b.horizon)] {
                assert!((0..3).all(|i| (x[i] - y[i]).abs() < 0.04), "at {} h: {x:?} then {y:?}", k as f32 * 0.01);
            }
        }
    }
    // (a golden hour longer than the engine's)
    let long = SceneLight { golden: 0.9, ..Default::default() };
    assert!(at(8.5, &long).light_color[2] < at(8.5, &SceneLight::default()).light_color[2] - 0.05);
}

#[test]
fn a_scene_sets_the_course_of_its_sun() {
    let course = |turn: f32, noon: f32, sunrise: f32, sunset: f32| SceneLight {
        course: SunCourse { turn: turn.to_radians(), lean: 1.0 / noon.to_radians().tan(), sunrise, sunset },
        ..Default::default()
    };
    let l = course(0.0, 40.0, 7.5, 16.5);
    let high = |h: f32, l: &SceneLight| at(h, l).sun[1].asin().to_degrees();
    assert!((high(12.0, &l) - 40.0).abs() < 1e-3, "{}", high(12.0, &l));
    assert!(high(7.5, &l).abs() < 1e-3 && high(16.5, &l).abs() < 1e-3 && high(7.0, &l) < -1.0 && high(17.0, &l) < -1.0);
    assert!((0..240).all(|k| high(12.0, &l) >= high(k as f32 * 0.1, &l) - 1e-3), "never higher than at noon");
    // (it comes up at `turn` + 90 - `noon` degrees from +X toward +Z)
    for turn in [0.0, 35.0, 180.0, -100.0f32] {
        let l = course(turn, 60.0, 6.5, 18.0);
        let s = at(6.5, &l).sun;
        let want = (turn + 30.0).to_radians();
        assert!((s[0] - want.cos()).abs() < 1e-4 && (s[2] - want.sin()).abs() < 1e-4, "turned by {turn}: {s:?}");
        // (the moon with it, over the horizon all night)
        let m = at(1.0, &l).light;
        let plain = at(1.0, &course(0.0, 60.0, 6.5, 18.0)).light;
        assert!((m[1] - plain[1]).abs() < 1e-5 && m[1] > 0.2);
        assert!(((m[0] * plain[0] + m[2] * plain[2]) / (plain[0].hypot(plain[2]).powi(2)) - turn.to_radians().cos()).abs() < 1e-3);
    }
    // (the same course told by other words: the hours of 6 and 18 worked out, not taken as they are)
    let l = course(0.0, 70.709_95, 6.0, 18.0000019);
    for k in 0..48 {
        let (a, b) = (at(k as f32 * 0.5, &l).sun, at(k as f32 * 0.5, &SceneLight::default()).sun);
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 1e-4), "{a:?} {b:?}");
    }
}

/// A scene loaded gives its light, its image and its waters to the renderer, and the next one takes the engine's own back.
#[test]
fn a_scene_loaded_sets_the_renderer() {
    use tp_render::{GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
    use tp_scene::{FsAssetSource, load_scene};
    let Some(ctx) = GpuContext::for_tests() else { return eprintln!("no adapter: skipped") };
    let target = OffscreenTarget::new(&ctx.device, 64, 36);
    let mut r = VoxelRenderer::new(&ctx, ShaderLibrary::default_dir(), target.format).expect("create VoxelRenderer");
    let source = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    for (id, own) in [("test-light", true), ("lab", false)] {
        let scene = load_scene(id, &source).expect("load scene");
        r.load_scene(&ctx, &scene).expect("renderer load_scene");
        assert_eq!(r.lighting.light != SceneLight::default(), own, "{id}'s light");
        assert_eq!(r.lighting.light, SceneLight::of(&scene.description));
        assert_eq!(r.post.tone != tp_scene::SceneTone::default(), own, "{id}'s image");
        assert_eq!(r.water.look != tp_scene::WaterLook::default(), own, "{id}'s waters");
    }
}

/// From noon to midnight and back, second after second: the light on the ground never jumps, above all as the sun sets and the moon takes over, and
/// always comes from high enough for its shadows to be drawn.
#[test]
fn the_light_never_jumps_from_the_sun_to_the_moon() {
    let faces = [Vec3::Y, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z, Vec3::new(1.0, 1.0, 0.0).normalize(), Vec3::new(-1.0, 1.0, 0.0).normalize()];
    let lit = |s: &SkyState| faces.map(|n| s.light_color.iter().sum::<f32>() * n.dot(Vec3::from(s.light)).max(0.0));
    let step = 1.0 / 3600.0;
    let mut was = at(0.0, &SceneLight::default());
    for k in 1..=24 * 3600 {
        let now = at(k as f32 * step, &SceneLight::default());
        let hour = k as f32 * step;
        for (a, b) in lit(&was).into_iter().zip(lit(&now)) {
            // (the fastest it goes by itself: a wall the rising sun faces; the sun going out under the horizon was 0.07 at once)
            assert!((a - b).abs() < 0.004, "at {hour:.3} h: {a} then {b}");
        }
        assert!((was.stars - now.stars).abs() < 0.003 && now.light[1] > 0.0115, "at {hour:.3} h: the light from {:?}", now.light);
        was = now;
    }
}
