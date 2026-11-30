//! The sea's waves (`waves.ts`, phase 18): one definition for the physics (`sea_wave`: what a floating body feels) and the
//! renderer (the same terms in `sea.wgsl`, their phases by `wave_phases`). Each wave: its direction (radians), its wavelength (m),
//! its amplitude (m) and its phase; its speed from deep water's dispersion (ω = √(g k)). Time in seconds, never wrapped.
//!
//! Near the shore (its distance d, m, from the sea's map: `SeaMap::distance`) the `SHORE_WAVES` longest turn toward it, their
//! crests along the lines of equal distance, coming in, and every wave dies over the last `SHORE_CALM` metres.

use std::sync::OnceLock;

const G: f64 = 9.81;
/// The wind's direction (radians): the waves spread around it.
pub const SEA_WIND: f64 = 0.3;
/// The waves turned toward the shore (the swell), between `SHORE_NEAR` and `SHORE_FAR` m from it, all gone at the shore over
/// `SHORE_CALM` m.
pub const SHORE_WAVES: usize = 4;
pub const SHORE_NEAR: f64 = 30.0;
pub const SHORE_FAR: f64 = 90.0;
pub const SHORE_CALM: f64 = 6.0;
/// Each wave's profile, exp(sin φ − 1), centred and scaled to a height of 2 from trough to crest.
const MEAN: f64 = 0.4657596;

struct Term {
    dx: f64,
    dz: f64,
    k: f64,
    w: f64,
    amp: f64,
    phase: f64,
}

/// The 12 waves (`SEA_WAVES`): from 14 m to 0.7 m, wavelengths in a ratio of 1.31, directions spread around the wind (wider for
/// the shorter ones), amplitudes ∝ λ^0.85, phases and directions from a fixed draw.
fn terms() -> &'static [Term; 12] {
    static TERMS: OnceLock<[Term; 12]> = OnceLock::new();
    TERMS.get_or_init(|| {
        let mut seed: i64 = 20261031;
        let mut draw = || {
            seed = (seed * 16807) % 2147483647;
            seed as f64 / 2147483647.0
        };
        std::array::from_fn(|i| {
            let l = 14.0 / 1.31f64.powf(i as f64);
            let a = SEA_WIND + (draw() * 2.0 - 1.0) * (0.35 + 0.09 * i as f64);
            let amp = 0.009 * l.powf(0.85);
            let phase = draw() * 2.0 * std::f64::consts::PI;
            let k = (2.0 * std::f64::consts::PI) / l;
            Term { dx: tp_math::js_cos(a) * k, dz: tp_math::js_sin(a) * k, k, w: (G * k).sqrt(), amp, phase }
        })
    })
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Height of the sea's surface over its level at (x, z) at time `t` (s) (`waves.ts:seaWave`); `shore`: the distance to the shore
/// there (m, infinity: far or unknown); `wind`: the weather's (`Weather::sea_at_point`: the open sea's waves turned from
/// `SEA_WIND` by (c, s), their height times gain).
pub fn sea_wave(x0: f64, z0: f64, t: f64, shore: f64, wind: Option<[f64; 3]>) -> f64 {
    let (x, z) = match wind {
        Some([c, s, _]) => (x0 * c + z0 * s, z0 * c - x0 * s),
        None => (x0, z0),
    };
    let scale = 2.0 / (1.0 - (-2.0f64).exp());
    let near = 1.0 - smooth(SHORE_NEAR, SHORE_FAR, shore);
    let calm = smooth(0.0, SHORE_CALM, shore);
    let mut h = 0.0;
    for (i, q) in terms().iter().enumerate() {
        let mut e = (tp_math::js_sin(q.dx * x + q.dz * z - q.w * t + q.phase) - 1.0).exp() - MEAN;
        if i < SHORE_WAVES && near > 0.0 {
            e = e * (1.0 - near) + ((tp_math::js_sin(q.k * shore + q.w * t + q.phase) - 1.0).exp() - MEAN) * near;
        }
        h += q.amp * scale * e;
    }
    match wind {
        Some([_, _, gain]) => h * calm * gain,
        None => h * calm,
    }
}

/// Each wave's ω t modulo 2π at time `t` (s), in double (`waves.ts:wavePhases`): what the GPU reads.
pub fn wave_phases(t: f64) -> [f32; 12] {
    let tau = 2.0 * std::f64::consts::PI;
    std::array::from_fn(|i| {
        let a = terms()[i].w * t;
        (a - tau * (a / tau).floor()) as f32
    })
}
