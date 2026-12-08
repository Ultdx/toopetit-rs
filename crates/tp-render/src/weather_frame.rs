//! The weather of the frame (`planner.ts:weatherFrame`, phase 32): what the shaders read of the scene's weather and, overcast,
//! the sky turned grey and darker. Nothing changes without one (`Weather::active`).

use tp_scene::weather::{BOLT_FLOATS, BOLT_SEGMENTS, CLOUD_GRID, FLASH_TIME, Strike, Weather, bolt_path, cloud_field, flash_at};

use crate::params::GpuParams;

/// The share of the sun the clouds' shadow takes under an overcast sky (`planner.ts:OVERCAST`).
pub const OVERCAST: f64 = 0.95;

/// What the flashes add to the sky's light for each unit of their strength (`planner.ts:lightningFrame`; the clouds' shaders
/// take the same colour away, `flashSky`).
pub const FLASH_SKY: [f64; 3] = [0.9, 0.95, 1.2];

/// The renderer's weather options (`planner.ts` defaults).
#[derive(Debug, Clone, Copy)]
pub struct WeatherOptions {
    pub snow_hides: f64,
    pub puddle_size: f64,
    pub puddles: f64,
    pub lightning_water: f64,
    pub curtain_motion: f64,
    pub rainbow: f64,
    pub wet_rise: f64,
    pub wet_fall: f64,
    pub wet_freeze: f64,
    pub wet_dark: f64,
    pub wet_shine: f64,
    pub rain_drops: f64,
    pub snow_flakes: f64,
    pub curtain: f64,
    /// How much the flashes light the world through the sky's light (`options.lightningLight`).
    pub lightning_light: f64,
    /// The flashes' light kept out of the temporal histories (not the oracle's, session 44): the clouds and their curtains marched
    /// without it and lit by it as they are laid over the image (`clouds_2.wgsl`), the bolts' pixels taken by the TAA as they are
    /// (a negative distance, as a grain's). `false`: the oracle's, the light marched into the clouds' history (`history` 0.9, half
    /// of them a frame), a flash of 0.45 s lit them over a second and left trails in squares, and the TAA blended the bolts in.
    pub flash_apart: bool,
    /// A downpour drawn as one (not the oracle's, session 44): from rain 0.55 up to 1, more drops (up to 2.5 times), longer, wider and
    /// brighter streaks, and lighter curtains (down to 0.6 times: the oracle's at rain 1 hid all ground past 200 m, a grey wall from
    /// any height; the streaks carry the downpour), by this share (0: the oracle's drops and curtains at any rain).
    pub downpour: f64,
}

impl Default for WeatherOptions {
    fn default() -> Self {
        Self {
            snow_hides: 3.0,
            puddle_size: 4.5,
            puddles: 1.0,
            lightning_water: 1.0,
            curtain_motion: 0.14,
            rainbow: 1.0,
            wet_rise: 40.0,
            wet_fall: 400.0,
            wet_freeze: 60.0,
            wet_dark: 0.32,
            wet_shine: 0.9,
            rain_drops: 30000.0,
            snow_flakes: 30000.0,
            curtain: 0.005,
            lightning_light: 2.0,
            flash_apart: true,
            downpour: 1.0,
        }
    }
}

/// The scene's fog and atmosphere as a panel changes them live (`VoxelRenderer::atmosphere`, `set_atmosphere`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atmosphere {
    /// The distance fog's end (m; 0: none, an indoor scene's fog by its density).
    pub view_distance: f32,
    /// Where the distance fog starts, a share of `view_distance`.
    pub fog_start: f32,
    /// The indoor fog's density (1/m, without a view distance).
    pub fog_density: f32,
    /// The height fog: the height of its base (m), its falloff (1/m up), its density there (1/m).
    pub fog_height: f32,
    pub fog_falloff: f32,
    pub fog_height_density: f32,
    /// The fog's light toward the sun (Henyey-Greenstein): its share and its anisotropy.
    pub scatter: f32,
    pub scatter_g: f32,
}

/// What the frame's weather keeps from one frame to the next: the ground's wetness and the clouds' grid.
#[derive(Debug, Clone)]
pub struct WeatherFrameState {
    wet_now: f64,
    wet_clock: Option<f64>,
    cloud_corner: [f64; 2],
    cloud_row: usize,
    grid: Vec<f64>,
    /// Lightning (`planner.ts:lightningFrame`): the clock the flashes were last asked to, those still lit.
    flash_clock: f64,
    live: Vec<Strike>,
    /// This frame's bolts (`BOLT_FLOATS` numbers a segment: a, b, its width), for the bolts' pass.
    pub bolts: Vec<f32>,
    /// The flashes that began this frame and their distance from the eye (m: the oracle's `onLightning`, a game's thunder).
    pub heard: Vec<(Strike, f64)>,
}

impl Default for WeatherFrameState {
    fn default() -> Self {
        Self {
            wet_now: 0.0,
            wet_clock: None,
            cloud_corner: [f64::NAN, f64::NAN],
            cloud_row: 0,
            grid: vec![0.0; CLOUD_GRID * CLOUD_GRID],
            flash_clock: f64::NAN,
            live: Vec::new(),
            bolts: Vec::new(),
            heard: Vec::new(),
        }
    }
}

/// What the passes of the frame need: drops and flakes to draw around the eye, the precipitation's clock, whether clouds.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeatherFrame {
    pub rain_drops: f32,
    pub snow_flakes: f32,
    /// How much of a downpour the rain at the eye is drawn as (`WeatherOptions::downpour`, 0 to 1).
    pub heavy: f32,
    /// How much of a blizzard the snow at the eye is drawn as (`WeatherOptions::downpour`, 0 to 1).
    pub heavy_snow: f32,
    pub time: f32,
    pub clouds: bool,
}

/// Put the weather's numbers of `p` back to their neutral values (`GpuParams::default`): a scene without weather must not
/// keep the clouds, fronts, precipitation or sea of the scene before it (the params persist from scene to scene).
pub fn reset_weather_params(p: &mut GpuParams) {
    let n = GpuParams::default();
    p.clouds = n.clouds;
    p.cloud_drift = n.cloud_drift;
    p.wind = n.wind;
    p.wind_phase = n.wind_phase;
    p.sea_wind = n.sea_wind;
    p.cloud_grid_at = n.cloud_grid_at;
    p.cloud_shape = n.cloud_shape;
    p.cloud_tower = n.cloud_tower;
    p.cirrus = n.cirrus;
    p.front = n.front;
    p.front_at = n.front_at;
    p.front_to = n.front_to;
    p.flash = n.flash;
    p.flash_color = n.flash_color;
    p.wet = n.wet;
    p.precip_sky = n.precip_sky;
    p.snow_cover = n.snow_cover;
    p.rainbow = n.rainbow;
    p.front_shape = n.front_shape;
    p.front_extra = n.front_extra;
    p.front_rain = n.front_rain;
    p.front_cell = n.front_cell;
    p.front_tint = n.front_tint;
    p.towers = n.towers;
    p.cloud_grid = n.cloud_grid;
}

fn v4(a: [f64; 4]) -> [f32; 4] {
    [a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32]
}

/// Fill `p` with the weather at time `t` (s) seen from `eye` (`planner.ts:weatherFrame`). `view_distance`: the scene's
/// (the clouds' grid spans it).
pub fn weather_frame(
    w: &mut Weather,
    st: &mut WeatherFrameState,
    p: &mut GpuParams,
    eye: [f64; 3],
    t: f64,
    view_distance: f64,
    o: &WeatherOptions,
    ground: &dyn Fn(f64, f64) -> f64,
) -> WeatherFrame {
    let sea = w.sea(t);
    p.sea_wind = [sea.c as f32, sea.s as f32, sea.gain as f32, 0.0];
    let snow_depth = w.snow_depth(t);
    p.snow_cover = v4([snow_depth, o.snow_hides, 10.0 / o.puddle_size.max(0.1), o.puddles]);
    p.rainbow = [0.0, 0.0, if o.flash_apart { 1.0 } else { 0.0 }, 0.0];
    p.wind_phase = v4(w.gust_phases(t));
    // (the wind where the eye is, a front's when it is under it)
    let b0 = w.state_at(eye[0], eye[2], t);
    p.wind = v4([b0.wind_dir.cos() * b0.wind, b0.wind_dir.sin() * b0.wind, b0.gust, 0.0]);
    // (a front, also for the sea)
    let mut f = [0.0f64; 29];
    let on = w.front_frame(t, &mut f);
    let look = w.cloud;
    if on {
        p.front = v4([f[0], f[1], f[2], f[3]]);
        p.front_at = v4([f[4], f[5], f[6], f[11]]);
        p.front_to = v4([f[7], f[8], f[9], f[10]]);
        p.front_shape = v4([f[12], f[13], f[14], f[15]]);
        p.front_extra = v4([f[16], f[17], look.shear, o.lightning_water]);
        p.front_rain = v4([f[18], f[19], o.curtain_motion, 0.0]);
        p.front_cell = v4([f[20], f[21], f[22], f[23]]);
        p.front_tint = v4([f[24], f[25], f[26], f[27]]);
    } else {
        p.front = [0.0; 4];
        p.front_at = [1.0, 1.0, 1.0, 0.0];
        p.front_to = [0.0; 4];
        p.front_shape = [0.0, 0.0, 1.0, 0.0];
        p.front_extra = v4([0.0, 1.0, 0.0, o.lightning_water]);
        p.front_rain = v4([0.0, 1.0, o.curtain_motion, 0.0]);
        p.front_cell = [0.0, 1.0, 0.0, 0.0];
        p.front_tint = [1.0, 1.0, 1.0, 0.0];
    }
    if !w.active() {
        p.clouds = [0.0; 4];
        p.wet[0] = 0.0;
        return WeatherFrame::default();
    }
    let drift = w.cloud_offsets(t);
    p.cloud_drift = v4(drift);
    let base = w.state(t);
    let mut c = [base.clouds, base.cirrus, base.storm, 0.0];
    p.cloud_shape = v4([look.base, look.thickness, 1.0 / look.size, look.density]);
    p.cloud_tower = v4([look.tower, look.anvil, 1.0 / look.detail, look.erosion]);
    p.cirrus = v4([look.cirrus_height, 1.0 / look.cirrus_size, look.far, look.storm_dark]);
    p.towers = v4([look.tower_size, look.tower_gap, look.tower_share, if on { f[28] } else { (w.seed_phase * 100.0) % 100.0 }]);
    // (at the eye, the fronts over it: overcast, toward a grey of the same brightness, darker under a storm, the sun hardly
    // through; the sky's light up by what the clouds scatter; the glow around the sun gone)
    let s = w.state_at(eye[0], eye[2], t);
    let k = ((s.clouds - 0.35) / 0.65).clamp(0.0, 1.0);
    let over = k * k * (3.0 - 2.0 * k);
    let dim = (1.0 - 0.15 * over) * (1.0 - 0.6 * s.storm);
    let grey = |v: &mut [f32; 4]| {
        let l = (0.3 * v[0] as f64 + 0.6 * v[1] as f64 + 0.1 * v[2] as f64) * dim;
        for x in v.iter_mut().take(3) {
            *x += ((l - *x as f64) * over) as f32;
        }
    };
    if over > 0.0 || s.storm > 0.0 {
        grey(&mut p.sky);
        grey(&mut p.fog_color);
        grey(&mut p.sky_light);
        for i in 0..3 {
            p.sky_light[i] *= (1.0 + 0.6 * over) as f32;
        }
        let sun = 1.0 - 0.3 * s.storm;
        for i in 0..3 {
            p.sun_color[i] *= sun as f32;
            p.horizon[i] *= (1.0 - over) as f32;
        }
    }
    c[3] = if base.clouds > 0.0 || base.cirrus > 0.0 || on { look.shadow + (OVERCAST - look.shadow) * over } else { 0.0 };
    // (the rainbow: the sun's share at the eye from the clouds' field there)
    {
        let sun_high = p.sun[1] as f64;
        let at = cloud_field(eye[0] / look.size + drift[0], eye[2] / look.size + drift[1], 3.0);
        let edge = 0.7 + (0.24 - 0.7) * s.clouds;
        let open = 1.0 - ((at - edge + 0.03) / 0.17).clamp(0.0, 1.0);
        let strength = w.rainbow_at(eye[0], eye[2], t, sun_high, open, if on { f[9] * f[3] } else { 0.0 }) * o.rainbow;
        p.rainbow[0] = strength as f32;
        if strength > 0.0 && c[3] <= 0.0 {
            c[3] = 1e-3;
        }
    }
    lightning_frame(w, st, p, eye, t, o, ground);
    p.clouds = v4(c);
    // (rain and snow at the eye; the ground gets wet under rain and dries after it)
    let (rain, snow) = (s.rain, s.snow);
    let dt = (t - st.wet_clock.unwrap_or(t)).clamp(0.0, 1.0);
    st.wet_clock = Some(t);
    let freeze = o.wet_freeze > 0.0;
    let fall = if freeze && snow > 0.0 { o.wet_fall.min(o.wet_freeze) } else { o.wet_fall };
    let hidden = if freeze { (snow_depth / o.snow_hides.max(1e-3)).clamp(0.0, 1.0) } else { 0.0 };
    st.wet_now = (st.wet_now
        + if rain > 0.0 {
            dt / o.wet_rise.max(0.01) * rain.sqrt() * if rain >= st.wet_now { 1.0 } else { 0.0 }
        } else {
            -dt / fall.max(0.01)
        })
    .clamp(0.0, 1.0);
    p.wet = [
        (st.wet_now * (1.0 - hidden * hidden * (3.0 - 2.0 * hidden))) as f32,
        o.wet_dark as f32,
        o.wet_shine as f32,
        p.wet[3],
    ];
    p.front_rain[3] = rain as f32;
    let time = (t % 1000.0) as f32;
    // (a downpour's curtains lighter, by the heaviest rain of the sky's and the eye's: the oracle's grow as rain^2.2, at rain 1 the
    // ground 300 m away was 78 % hidden, a grey wall seen from a hill; 0.6 times at rain 1, still growing with the rain all the way)
    let heavy_sky = heavy_share(base.rain.max(rain), o.downpour);
    p.precip_sky = v4([base.rain, base.snow, o.curtain * (1.0 - 0.4 * heavy_sky), t % 1000.0]);
    if c[3] > 0.0 {
        cloud_grid_frame(st, p, eye, look.size, drift, view_distance);
    }
    let heavy = heavy_share(rain, o.downpour);
    let heavy_snow = heavy_share(snow, o.downpour);
    WeatherFrame {
        rain_drops: (rain.powf(1.3) * o.rain_drops * (1.0 + 1.5 * heavy)) as f32,
        snow_flakes: (snow.powf(1.3) * o.snow_flakes * (1.0 + 1.6 * heavy_snow)) as f32,
        heavy: heavy as f32,
        heavy_snow: heavy_snow as f32,
        time,
        clouds: c[3] > 0.0,
    }
}

/// How much of a downpour rain of intensity `rain` is drawn as (`WeatherOptions::downpour`): none up to 0.55, all of it at 1.
pub fn heavy_share(rain: f64, downpour: f64) -> f64 {
    let k = ((rain - 0.55) / 0.45).clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k) * downpour.clamp(0.0, 1.0)
}

/// Lightning (`planner.ts:lightningFrame`, phase 32.5): the same flashes as the authority's, drawn from the seed and the time; the
/// strongest lights the clouds from inside (`P.flash`), all of them the world through the sky's light; those that reach the ground
/// draw their bolt (`st.bolts`, two at most). `ground`: the ground's height under a strike (m).
fn lightning_frame(w: &Weather, st: &mut WeatherFrameState, p: &mut GpuParams, eye: [f64; 3], t: f64, o: &WeatherOptions, ground: &dyn Fn(f64, f64) -> f64) {
    st.heard.clear();
    // (a jump of the clock: no burst of what it skipped)
    if !(t >= st.flash_clock && t - st.flash_clock < 2.0) {
        st.flash_clock = t;
    }
    if t > st.flash_clock {
        let from = st.live.len();
        w.strikes(st.flash_clock, t, &mut st.live);
        for s in &st.live[from..] {
            st.heard.push((*s, tp_math::hypot2(s.x - eye[0], s.z - eye[2])));
        }
        st.flash_clock = t;
    }
    let old = st.live.iter().take_while(|s| t - s.t > FLASH_TIME).count();
    st.live.drain(..old);
    let (mut best, mut seen) = (0.0f64, 0.0f64);
    let top = w.cloud.base;
    let mut list: Vec<f64> = Vec::new();
    p.flash = [0.0; 4];
    for s in &st.live {
        let power = flash_at(t - s.t, s.seed);
        let d = tp_math::hypot2(s.x - eye[0], s.z - eye[2]);
        seen += power / (1.0 + (d / 3000.0) * (d / 3000.0));
        if power > best {
            best = power;
            p.flash = v4([s.x, top + 900.0, s.z, power * 3.0]);
        }
        if s.ground && list.len() < 2 * BOLT_SEGMENTS * BOLT_FLOATS - BOLT_SEGMENTS * BOLT_FLOATS + 1 {
            bolt_path(s, top, ground(s.x, s.z), &mut list);
        }
    }
    p.flash_color = [1.1, 1.15, 1.45, 3500.0];
    let gain = o.lightning_light;
    if seen > 0.0 && gain > 0.0 {
        p.sky_light[0] += (FLASH_SKY[0] * seen * gain) as f32;
        p.sky_light[1] += (FLASH_SKY[1] * seen * gain) as f32;
        p.sky_light[2] += (FLASH_SKY[2] * seen * gain) as f32;
        for i in 0..3 {
            p.sky[i] += (0.25 * seen * gain) as f32;
        }
        // (how much: the clouds take it away from the sky's light they are marched with, and add it as they are laid, `flash_apart`)
        p.rainbow[1] = (seen * gain) as f32;
    }
    let count = (2 * BOLT_SEGMENTS).min(list.len() / BOLT_FLOATS);
    st.bolts.clear();
    st.bolts.extend(list[..count * BOLT_FLOATS].iter().map(|v| *v as f32));
}

/// The low layer's field on a grid around where the sun's ray from the eye meets the clouds' bottom (`planner.ts:cloudGridFrame`):
/// all of it when the grid moved, else 4 rows a frame; each cell's four corners in `P.cloudGrid`.
fn cloud_grid_frame(st: &mut WeatherFrameState, p: &mut GpuParams, eye: [f64; 3], size: f64, d: [f64; 4], view_distance: f64) {
    let n = CLOUD_GRID;
    let l = p.sun_dir;
    let cell = (((if view_distance > 0.0 { view_distance } else { 1000.0 }) * 2.2) / (n - 1) as f64).min(256.0);
    let den = (l[1] as f64).max(0.02) + 0.08;
    let over = p.cloud_shape[0] as f64 - eye[1];
    let x0 = (((eye[0] + l[0] as f64 / den * over) / cell).floor() - (n >> 1) as f64) * cell;
    let z0 = (((eye[2] + l[2] as f64 / den * over) / cell).floor() - (n >> 1) as f64) * cell;
    let moved = x0 != st.cloud_corner[0] || z0 != st.cloud_corner[1] || cell != p.cloud_grid_at[2] as f64;
    p.cloud_grid_at = [x0 as f32, z0 as f32, cell as f32, 0.0];
    st.cloud_corner = [x0, z0];
    let rows = if moved { n } else { 4 };
    for r in 0..rows {
        let row = if moved {
            r
        } else {
            st.cloud_row = (st.cloud_row + 1) % n;
            st.cloud_row
        };
        for i in 0..n {
            st.grid[row * n + i] = cloud_field((x0 + i as f64 * cell) / size + d[0], (z0 + row as f64 * cell) / size + d[1], 3.0);
        }
    }
    let g = &st.grid;
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let i = y * n + x;
            p.cloud_grid[i] = [g[i] as f32, g[i + 1] as f32, g[i + n] as f32, g[i + n + 1] as f32];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A downpour drawn as one (session 44): nothing changes up to rain 0.55 nor with `downpour` 0 (the oracle's), all of it at 1.
    #[test]
    fn a_downpour_is_drawn_heavier_than_the_oracles_rain() {
        assert_eq!(heavy_share(0.5, 1.0), 0.0);
        assert_eq!(heavy_share(0.55, 1.0), 0.0);
        assert_eq!(heavy_share(1.0, 1.0), 1.0);
        assert_eq!(heavy_share(1.0, 0.0), 0.0);
        let mid = heavy_share(0.8, 1.0);
        assert!(mid > 0.3 && mid < 0.8, "{mid}");
        // (the frame's drops: the oracle's at 0, 2.5 times as many in a downpour; its curtains 0.6 times as dense)
        let mut w = Weather::from_value(None, 3);
        w.add(serde_json::from_str(r#"{"at": 0, "fade": 0, "clouds": 1, "rain": 1}"#).unwrap());
        let drops = |downpour: f64| {
            let o = WeatherOptions { downpour, ..Default::default() };
            let (mut st, mut p) = (WeatherFrameState::default(), GpuParams::default());
            let f = weather_frame(&mut w.clone(), &mut st, &mut p, [0.0, 2.0, 0.0], 10.0, 1000.0, &o, &|_, _| 0.0);
            (f.rain_drops, f.heavy, p.precip_sky[2])
        };
        let (oracle, heavy) = (drops(0.0), drops(1.0));
        assert_eq!(oracle, (30000.0, 0.0, 0.005));
        assert_eq!(heavy.0, 75000.0);
        assert_eq!(heavy.1, 1.0);
        assert!((heavy.2 - 0.003).abs() < 1e-6, "{}", heavy.2);
        // (the curtains still thicker as the rain grows, lighter as they are: rain^2.2 times the curtains' factor)
        let sigma = |r: f64| r.powf(2.2) * (1.0 - 0.4 * heavy_share(r, 1.0));
        for i in 0..45 {
            let r = 0.55 + 0.01 * f64::from(i);
            assert!(sigma(r + 0.01) > sigma(r), "rain {r}");
        }
    }
}
