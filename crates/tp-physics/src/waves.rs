//! The sea's waves (`waves.ts`, phase 18): one definition for the physics (`sea_wave`: what a floating body feels) and the
//! renderer (the same terms in `sea.wgsl`, their phases by `wave_phases`). Each wave: its direction (radians), its wavelength (m),
//! its amplitude (m) and its phase; its speed from deep water's dispersion (ω = √(g k)). Time in seconds, never wrapped.
//!
//! In play the swell crosses the map on its offshore heading, bending a little
//! in the final six metres. All waves fade to zero as they meet the shore.

use std::sync::OnceLock;

const G: f64 = 9.81;
/// The wind's direction (radians): the waves spread around it.
pub const SEA_WIND: f64 = 0.3;
/// The longest waves. Only the original reference model aligns these to
/// shore contours between `SHORE_NEAR` and `SHORE_FAR` metres.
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

/// The swell's slow change over the sea at world (x, z) (the port's, [`sea_wave_varied`]; `sea.wgsl:swellFields`, the same): three fields
/// between -1 and 1 over about 400 m. The four longest waves' heights are times 1 + 0.45 of one and their phases moved by 1.6 of the next;
/// the others' the same at (x, z) × 2.7, over 150 m. Twelve plane waves summed made one grid of crossing crests as far as the sea was seen.
pub fn swell_fields(x: f64, z: f64) -> [f64; 3] {
    [
        (0.0123 * x + 0.0071 * z + 1.3 + 0.9 * (-0.0047 * x + 0.0101 * z + 0.4).sin()).sin(),
        (-0.0062 * x + 0.0137 * z + 4.1 + 0.8 * (0.0089 * x + 0.0043 * z + 2.2).sin()).sin(),
        (0.0097 * x - 0.0083 * z + 2.7 + 0.7 * (0.0031 * x + 0.0067 * z + 5.1).sin()).sin(),
    ]
}

/// Each wave's own mix of the fine fields for its phase (`sea.wgsl:seaWave`'s, to 4 decimals: the golden angle apart), so no two waves
/// wander together: the swell's beats were lines meeting at one point on the horizon, the shorter waves' crossings a lattice.
const WANDER: [[f64; 3]; 12] = [
    [0.8798, 0.0000, 0.4754],
    [-0.5520, 0.5057, 0.6629],
    [0.0816, -0.9295, -0.3597],
    [0.4405, 0.5745, -0.6898],
    [-0.9619, -0.1702, 0.2138],
    [0.5993, -0.3812, 0.7040],
    [-0.2593, 0.9647, -0.0455],
    [-0.3261, -0.6278, -0.7068],
    [0.9316, 0.3402, -0.1281],
    [-0.6613, 0.2730, 0.6987],
    [0.4060, -0.8676, 0.2872],
    [0.2198, 0.7008, -0.6787],
];
/// And for its height.
const ENVELOPE: [[f64; 3]; 12] = [
    [0.3840, 0.5980, -0.7035],
    [-0.9654, -0.2551, 0.0540],
    [0.6263, -0.3287, 0.7069],
    [-0.3366, 0.9340, 0.1199],
    [-0.2755, -0.6596, -0.6993],
    [0.8712, 0.4032, -0.2801],
    [-0.6987, 0.2224, 0.6800],
    [0.4532, -0.7898, 0.4133],
    [0.1669, 0.7442, -0.6467],
    [-0.7029, -0.4897, -0.5159],
    [0.7957, -0.1065, 0.5962],
    [-0.5174, 0.6192, 0.5907],
];

/// Height of the sea's surface over its level at (x, z) at time `t` (s) (`waves.ts:seaWave`); `shore`: the distance to the shore
/// there (m, infinity: far or unknown); `wind`: the weather's (`Weather::sea_at_point`: the open sea's waves turned from
/// `SEA_WIND` by (c, s), their height times gain).
pub fn sea_wave(x0: f64, z0: f64, t: f64, shore: f64, wind: Option<[f64; 3]>) -> f64 {
    sea_wave_varied(x0, z0, t, shore, wind, false)
}

/// With `varied`, use the travelling swell of play ([`swell_fields`]).
/// Otherwise preserve the reference [`sea_wave`] at every shore distance.
pub fn sea_wave_varied(x0: f64, z0: f64, t: f64, shore: f64, wind: Option<[f64; 3]>, varied: bool) -> f64 {
    let (x, z) = match wind {
        Some([c, s, _]) => (x0 * c + z0 * s, z0 * c - x0 * s),
        None => (x0, z0),
    };
    let scale = 2.0 / (1.0 - (-2.0f64).exp());
    let oracle_mix = if varied { 0.0 } else { 1.0 - smooth(SHORE_NEAR, SHORE_FAR, shore) };
    // A continuous extra path (m), not a second clock tied to the nearest
    // coast. Its slope is at most 0.10 per metre of shore distance and
    // zero at the outer edge (sea.wgsl:shoalPath, shoalSlope).
    let u = if varied { (1.0 - shore / SHORE_CALM).clamp(0.0, 1.0) } else { 0.0 };
    let path = 0.30 * u * u;
    let calm = smooth(0.0, SHORE_CALM, shore);
    let mut h = 0.0;
    // (the same fields finer, about 70 m for the swell's four and 20 m for the others: each wave's phase wanders by its own mix of them and
    // its height by another; carried with the waves at about their group's speed, 2 and 1 m/s down the wind, the distance wrapped at 1e5 m as
    // the GPU's `V.swell.zw`)
    let (long, short, mid, fine) = if varied {
        let f = swell_fields;
        let (dx, dz) = match wind {
            Some([c, s, _]) => (c, s),
            None => (1.0, 0.0),
        };
        let wrap = |v: f64| v - 1e5 * (v / 1e5).floor();
        let (m, n) = (wrap(2.0 * t), wrap(t));
        (
            f(x0, z0),
            f(x0 * 2.7, z0 * 2.7),
            f((x0 - dx * m) * 6.0 + 137.0, (z0 - dz * m) * 6.0 + 59.0),
            f((x0 - dx * n) * 19.0 - 311.0, (z0 - dz * n) * 19.0 + 173.0),
        )
    } else {
        ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3])
    };
    for (i, q) in terms().iter().enumerate() {
        let (g, m, a, b) = if i < SHORE_WAVES { (long, mid, 1.3, 0.3) } else { (short, fine, 1.5, 0.6) };
        let dot = |v: [f64; 3]| m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
        let (gain, shift) = ((1.0 + 0.45 * g[i % 3]) * (1.0 + b * dot(ENVELOPE[i])).max(0.0), 1.6 * g[(i + 1) % 3] + a * dot(WANDER[i]));
        let bend = if i < SHORE_WAVES { q.k * path } else { 0.0 };
        let mut e = (tp_math::js_sin(q.dx * x + q.dz * z - q.w * t + bend + q.phase + shift) - 1.0).exp() - MEAN;
        if i < SHORE_WAVES && oracle_mix > 0.0 {
            e = e * (1.0 - oracle_mix) + ((tp_math::js_sin(q.k * shore + q.w * t + q.phase + shift) - 1.0).exp() - MEAN) * oracle_mix;
        }
        h += q.amp * scale * e * gain;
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
