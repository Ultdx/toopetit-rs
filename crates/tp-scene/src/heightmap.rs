//! Data-driven terrain heightmap grid (Phase 39.8 & 41.7): quadratic B-spline interpolation
//! centered around the nearest node (for exact flat tops in `f32`), plus min/max and slope
//! pyramids packed into a single `Vec<f32>` shared with GPU `terrain-gen`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::SceneError;

pub const HEIGHTMAP_NODES: usize = 1 << 24;
pub const HEIGHTMAP_STEP: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeightmapMode {
    #[default]
    Add,
    Replace,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightmapSpec {
    pub origin: [i32; 2],
    pub step: i32,
    pub size: [usize; 2],
    #[serde(default)]
    pub heights: Option<Vec<f64>>,
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub mode: Option<HeightmapMode>,
    /// Populated by `load_scene` when `file` is loaded as little-endian `f32` values.
    #[serde(skip)]
    pub raw_f32: Option<Arc<[f32]>>,
}

/// Compiled heightmap + min/max pyramid + slope pyramid packed in a single `Vec<f32>`.
#[derive(Debug, Clone)]
pub struct HeightGrid {
    pub x0: i32,
    pub z0: i32,
    pub step: i32,
    pub nx: usize,
    pub nz: usize,
    pub replace: bool,
    pub data: Vec<f32>,
    pub pyramid: usize,
    pub slopes: usize,
}

/// Validate and compile a `HeightmapSpec` into a `HeightGrid`.
pub fn build_height_grid(spec: Option<&HeightmapSpec>) -> Result<Option<HeightGrid>, SceneError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    let w = "terrain.heightmap";
    if spec.step < HEIGHTMAP_STEP {
        return Err(SceneError::validation(format!(
            "{w}.step: expected integer >= {HEIGHTMAP_STEP} voxels"
        )));
    }
    let [nx, nz] = spec.size;
    if nx < 2 || nz < 2 {
        return Err(SceneError::validation(format!(
            "{w}.size: at least 2 nodes per axis"
        )));
    }
    if nx * nz > HEIGHTMAP_NODES {
        return Err(SceneError::validation(format!(
            "{w}: {nx} x {nz} nodes exceeds maximum {HEIGHTMAP_NODES}"
        )));
    }
    let scale = spec.scale.unwrap_or(1.0);
    if !scale.is_finite() {
        return Err(SceneError::validation(format!(
            "{w}.scale: expected finite number"
        )));
    }

    let expected = nx * nz;
    let mut size = expected;
    let mut tiles = 0usize;
    let mut w2 = nx;
    let mut d2 = nz;
    while w2 > 1 || d2 > 1 {
        w2 = (w2 + 1) >> 1;
        d2 = (d2 + 1) >> 1;
        size += 2 * w2 * d2;
        tiles += w2 * d2;
    }
    let slopes = size;
    size += expected + tiles;
    let mut data = vec![0.0f32; size];

    if let Some(ref raw) = spec.raw_f32 {
        if raw.len() != expected || !raw.iter().all(|v| v.is_finite()) {
            return Err(SceneError::validation(format!(
                "{w}.heights: expected {expected} finite heights"
            )));
        }
        for i in 0..expected {
            data[i] = (raw[i] as f64 * scale) as f32;
        }
    } else if let Some(ref heights) = spec.heights {
        if heights.len() != expected || !heights.iter().all(|v| v.is_finite()) {
            return Err(SceneError::validation(format!(
                "{w}.heights: expected {expected} finite heights"
            )));
        }
        for i in 0..expected {
            data[i] = (heights[i] * scale) as f32;
        }
    } else if let Some(ref f) = spec.file {
        return Err(SceneError::validation(format!(
            "{w}.file: '{f}' not resolved (load through load_scene)"
        )));
    } else {
        return Err(SceneError::validation(format!(
            "{w}: heights or file is required"
        )));
    }

    // Build min/max pyramid
    let mut at = expected;
    let mut from = 0usize;
    let mut from_max = 0usize;
    let mut w2 = nx;
    let mut d2 = nz;
    while w2 > 1 || d2 > 1 {
        let wn = (w2 + 1) >> 1;
        let dn = (d2 + 1) >> 1;
        let n = wn * dn;
        for t in 0..n {
            data[at + t] = f32::INFINITY;
            data[at + n + t] = f32::NEG_INFINITY;
        }
        for j in 0..d2 {
            for i in 0..w2 {
                let t = (i >> 1) + wn * (j >> 1);
                data[at + t] = data[at + t].min(data[from + i + w2 * j]);
                data[at + n + t] = data[at + n + t].max(data[from_max + i + w2 * j]);
            }
        }
        from = at;
        from_max = at + n;
        at += 2 * n;
        w2 = wn;
        d2 = dn;
    }

    // Build slope grid + max pyramid
    let added = spec.mode.unwrap_or(HeightmapMode::Add) != HeightmapMode::Replace;
    for j in 0..nz {
        for i in 0..nx {
            let v = data[i + nx * j];
            let mut m = 0.0f32;
            if i + 1 < nx {
                m = m.max((data[i + 1 + nx * j] - v).abs());
            }
            if j + 1 < nz {
                m = m.max((data[i + nx * (j + 1)] - v).abs());
            }
            if added && (i == 0 || j == 0 || i == nx - 1 || j == nz - 1) {
                m = m.max(v.abs());
            }
            data[slopes + i + nx * j] = m;
        }
    }
    at = slopes + expected;
    from = slopes;
    w2 = nx;
    d2 = nz;
    while w2 > 1 || d2 > 1 {
        let wn = (w2 + 1) >> 1;
        let dn = (d2 + 1) >> 1;
        for j in 0..d2 {
            for i in 0..w2 {
                let t = at + (i >> 1) + wn * (j >> 1);
                data[t] = data[t].max(data[from + i + w2 * j]);
            }
        }
        from = at;
        at += wn * dn;
        w2 = wn;
        d2 = dn;
    }

    Ok(Some(HeightGrid {
        x0: spec.origin[0],
        z0: spec.origin[1],
        step: spec.step,
        nx,
        nz,
        replace: !added,
        data,
        pyramid: expected,
        slopes,
    }))
}

#[inline]
fn grid_node(g: &HeightGrid, i: i32, j: i32) -> f64 {
    let nx = g.nx as i32;
    let nz = g.nz as i32;
    let (ci, cj) = if i < 0 || j < 0 || i >= nx || j >= nz {
        if !g.replace {
            return 0.0;
        }
        (i.clamp(0, nx - 1), j.clamp(0, nz - 1))
    } else {
        (i, j)
    };
    g.data[ci as usize + g.nx * cj as usize] as f64
}

#[inline]
fn nearest_node(w: i64, w0: i64, step: i64) -> i32 {
    (2 * (w - w0) + step).div_euclid(2 * step) as i32
}

/// Evaluate quadratic B-spline height at world voxel `(wx, wz)`, exact on flat regions.
#[inline]
pub fn grid_at(g: &HeightGrid, wx: f64, wz: f64) -> f64 {
    let ux = (wx - g.x0 as f64) / g.step as f64;
    let uz = (wz - g.z0 as f64) / g.step as f64;
    let i = (ux + 0.5).floor() as i32;
    let j = (uz + 0.5).floor() as i32;
    if !g.replace && (i + 1 < 0 || j + 1 < 0 || i - 1 >= g.nx as i32 || j - 1 >= g.nz as i32) {
        return 0.0;
    }
    let dx = ux - i as f64;
    let dz = uz - j as f64;
    let ax = 0.5 * (0.5 - dx) * (0.5 - dx);
    let bx = 0.75 - dx * dx;
    let cx = 0.5 * (0.5 + dx) * (0.5 + dx);
    let az = 0.5 * (0.5 - dz) * (0.5 - dz);
    let bz = 0.75 - dz * dz;
    let cz = 0.5 * (0.5 + dz) * (0.5 + dz);
    let c = grid_node(g, i, j);
    c + az
        * (ax * (grid_node(g, i - 1, j - 1) - c)
            + bx * (grid_node(g, i, j - 1) - c)
            + cx * (grid_node(g, i + 1, j - 1) - c))
        + bz * (ax * (grid_node(g, i - 1, j) - c) + cx * (grid_node(g, i + 1, j) - c))
        + cz * (ax * (grid_node(g, i - 1, j + 1) - c)
            + bx * (grid_node(g, i, j + 1) - c)
            + cx * (grid_node(g, i + 1, j + 1) - c))
}

/// Conservative `[min, max, max_slope]` over voxel columns `[x0, x1] × [z0, z1]`.
pub fn grid_range(g: &HeightGrid, x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 3] {
    let r0 = nearest_node(x0.floor() as i64, g.x0 as i64, g.step as i64) - 1;
    let r1 = nearest_node(x1.ceil() as i64, g.x0 as i64, g.step as i64) + 1;
    let q0 = nearest_node(z0.floor() as i64, g.z0 as i64, g.step as i64) - 1;
    let q1 = nearest_node(z1.ceil() as i64, g.z0 as i64, g.step as i64) + 1;
    let nx = g.nx as i32;
    let nz = g.nz as i32;
    if !g.replace && (r1 < 0 || q1 < 0 || r0 >= nx || q0 >= nz) {
        return [0.0, 0.0, 0.0];
    }
    let a0 = r0.clamp(0, nx - 1);
    let a1 = r1.clamp(0, nx - 1);
    let b0 = q0.clamp(0, nz - 1);
    let b1 = q1.clamp(0, nz - 1);
    let mut lvl = 0u32;
    while (a1 >> lvl) - (a0 >> lvl) > 1 || (b1 >> lvl) - (b0 >> lvl) > 1 {
        lvl += 1;
    }
    let mut at = 0usize;
    let mut sl = g.slopes;
    let mut w = g.nx;
    let mut d = g.nz;
    let mut n = 0usize;
    if lvl > 0 {
        at = g.pyramid;
        sl += g.nx * g.nz;
        for l in 1..=lvl {
            w = (w + 1) >> 1;
            d = (d + 1) >> 1;
            if l < lvl {
                at += 2 * w * d;
                sl += w * d;
            }
        }
        n = w * d;
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut dm = 0.0f64;
    for j in (b0 >> lvl)..=(b1 >> lvl) {
        for i in (a0 >> lvl)..=(a1 >> lvl) {
            let idx = i as usize + w * j as usize;
            mn = mn.min(g.data[at + idx] as f64);
            mx = mx.max(g.data[at + n + idx] as f64);
            dm = dm.max(g.data[sl + idx] as f64);
        }
    }
    if !g.replace && (r0 < 0 || q0 < 0 || r1 >= nx || q1 >= nz) {
        mn = mn.min(0.0);
        mx = mx.max(0.0);
    }
    [mn, mx, dm / g.step as f64]
}
