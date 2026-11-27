//! Piecewise-linear monotonic terrain relief curves (Phase 39.8): terraces, plateaus, and mesas.

use serde::{Deserialize, Serialize};

use crate::error::SceneError;
use crate::zones::{ZoneMaps, zone_span, zone_value};

pub const MAX_CURVES: usize = 4;
pub const CURVE_POINTS: usize = 16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveSpec {
    pub points: Vec<[f64; 2]>,
    #[serde(default)]
    pub period: Option<f64>,
    #[serde(default)]
    pub zone: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ReliefCurve {
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
    pub period: f32,
    pub zone: i32,
}

/// Validate and compile terrain `curves` specifications.
pub fn build_relief_curves(
    list: Option<&[CurveSpec]>,
    zones: &ZoneMaps,
) -> Result<Vec<ReliefCurve>, SceneError> {
    let Some(list) = list else {
        return Ok(Vec::new());
    };
    if list.len() > MAX_CURVES {
        return Err(SceneError::validation(format!(
            "terrain.curves: at most {MAX_CURVES} curves allowed"
        )));
    }
    let mut out = Vec::with_capacity(list.len());
    for (k, c) in list.iter().enumerate() {
        let w = format!("terrain.curves[{k}]");
        if c.points.len() < 2
            || c.points.len() > CURVE_POINTS
            || !c.points.iter().all(|p| p[0].is_finite() && p[1].is_finite())
        {
            return Err(SceneError::validation(format!(
                "{w}.points: expected 2 to {CURVE_POINTS} finite [h, h'] points"
            )));
        }
        let xs: Vec<f32> = c.points.iter().map(|p| p[0] as f32).collect();
        let ys: Vec<f32> = c.points.iter().map(|p| p[1] as f32).collect();
        for i in 1..xs.len() {
            if !(xs[i] > xs[i - 1]) {
                return Err(SceneError::validation(format!(
                    "{w}.points: input heights h must be strictly increasing"
                )));
            }
            if !(ys[i] >= ys[i - 1]) {
                return Err(SceneError::validation(format!(
                    "{w}.points: output heights h' must be non-decreasing"
                )));
            }
        }
        let period = c.period.unwrap_or(0.0);
        if c.period.is_some() {
            if !(period.is_finite() && period > 0.0) {
                return Err(SceneError::validation(format!(
                    "{w}.period: expected positive period in voxels"
                )));
            }
            let p32 = period as f32;
            if ((xs[0] as f64 + period) as f32) != *xs.last().unwrap()
                || ((ys[0] as f64 + period) as f32) != *ys.last().unwrap()
            {
                return Err(SceneError::validation(format!(
                    "{w}.period: last [h, h'] must equal first [h, h'] + period"
                )));
            }
            let _ = p32;
        }
        let zone = match &c.zone {
            None => -1,
            Some(zid) => zones
                .index_of(zid)
                .map(|idx| idx as i32)
                .ok_or_else(|| {
                    SceneError::validation(format!("{w}: unknown zone '{zid}'"))
                })?,
        };
        out.push(ReliefCurve {
            xs,
            ys,
            period: period as f32,
            zone,
        });
    }
    Ok(out)
}

/// Evaluate a single curve at height `h` (voxels).
#[inline]
pub fn curve_at(c: &ReliefCurve, h: f64) -> f64 {
    let n = c.xs.len();
    let mut x = h;
    let mut shift = 0.0f64;
    if c.period != 0.0 {
        let p = c.period as f64;
        let k = ((h - c.xs[0] as f64) / p).floor();
        x = h - k * p;
        shift = k * p;
    }
    let x0 = c.xs[0] as f64;
    let y0 = c.ys[0] as f64;
    if x <= x0 {
        return x + (y0 - x0) + shift;
    }
    let xn = c.xs[n - 1] as f64;
    let yn = c.ys[n - 1] as f64;
    if x >= xn {
        return x + (yn - xn) + shift;
    }
    let mut i = 1usize;
    while (c.xs[i] as f64) < x {
        i += 1;
    }
    let yi = c.ys[i] as f64;
    let ym = c.ys[i - 1] as f64;
    let res = if c.ys[i] == c.ys[i - 1] {
        yi
    } else {
        ym + ((x - c.xs[i - 1] as f64) * (yi - ym)) / (c.xs[i] as f64 - c.xs[i - 1] as f64)
    };
    res + shift
}

/// Pass relief height `h` through all curves in order at world column `(wx, wz)`.
#[inline]
pub fn curves_at(curves: &[ReliefCurve], zones: &ZoneMaps, mut h: f64, wx: f64, wz: f64) -> f64 {
    for c in curves {
        if c.zone < 0 {
            h = curve_at(c, h);
            continue;
        }
        let t = zone_value(zones, c.zone as usize, wx, wz);
        let f = if t > 0.0 { curve_at(c, h) } else { h };
        if f != h {
            h = h * (1.0 - t) + f * t;
        }
    }
    h
}

/// Propagate conservative relief interval `[a, b]` over columns `[x0, x1] × [z0, z1]` through all curves.
pub fn curves_bound(
    curves: &[ReliefCurve],
    zones: &ZoneMaps,
    mut a: f64,
    mut b: f64,
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
) -> [f64; 2] {
    for c in curves {
        let fa = curve_at(c, a);
        let fb = curve_at(c, b);
        if c.zone < 0 {
            a = fa;
            b = fb;
        } else {
            let [mn, mx] = zone_span(zones, c.zone as usize, x0, x1, z0, z1);
            if mn == 255 {
                a = fa;
                b = fb;
            } else if mx > 0 {
                a = a.min(fa);
                b = b.max(fb);
            }
        }
    }
    [a, b]
}
