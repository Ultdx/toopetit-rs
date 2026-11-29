//! Terrain zones (Phase 39.8 & 41.7): 2D signed-distance, grid, or slope masks rasterized into
//! compact `u8` grids with min/max pyramids for conservative node culling and GPU upload.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, rule_hash};

use crate::error::SceneError;

pub const MAX_ZONES: usize = 16;
pub const ZONE_NODES: usize = 1 << 22;

/// Binary or inline normalized grid backing a `ZoneSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneGridSpec {
    pub origin: [i32; 2],
    pub size: [usize; 2],
    #[serde(default)]
    pub values: Option<Vec<f64>>,
    #[serde(default)]
    pub file: Option<String>,
    /// Populated by `load_scene` when `file` is resolved into raw `u8` bytes.
    #[serde(skip)]
    pub raw_bytes: Option<Arc<[u8]>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneSlopeSpec {
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub soft: Option<f64>,
    #[serde(default)]
    pub span: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZoneSpec {
    pub id: String,
    #[serde(default, rename = "box")]
    pub box_: Option<[f64; 4]>,
    #[serde(default)]
    pub polygon: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub path: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub r#loop: Option<bool>,
    #[serde(default)]
    pub transition: Option<f64>,
    #[serde(default)]
    pub cell: Option<i32>,
    #[serde(default)]
    pub dither: Option<f64>,
    #[serde(default)]
    pub grid: Option<ZoneGridSpec>,
    #[serde(default)]
    pub slope: Option<ZoneSlopeSpec>,
}

// Custom serde rename for `box` field without breaking deny_unknown_fields:
// Wait: serde `#[serde(rename = "box")]` works directly! Let's use `ZoneSpec` with rename on `r#box`.

/// GPU-compatible 8-word header per zone (`2 × vec4<i32>` in `terrain-gen.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq, Eq)]
pub struct GpuZoneHead {
    pub x0: i32,
    pub z0: i32,
    pub nx: i32,
    pub nz: i32,
    pub cell: i32,
    pub offset: i32,
    pub dither_step: i32,
    pub pyramid_offset: i32,
}

const _: () = assert!(std::mem::size_of::<GpuZoneHead>() == 32);

#[derive(Debug, Clone)]
pub struct SlopeZoneEntry {
    pub index: usize,
    pub spec: ZoneSpec,
}

/// Compiled terrain zone grids and min/max pyramids (CPU + GPU shared layout).
#[derive(Debug, Clone, Default)]
pub struct ZoneMaps {
    pub ids: Vec<String>,
    pub slopes: Vec<SlopeZoneEntry>,
    pub slopes_made: bool,
    pub heads: Vec<GpuZoneHead>,
    pub bytes: Vec<u8>,
}

impl ZoneMaps {
    pub fn empty() -> Self {
        Self {
            ids: Vec::new(),
            slopes: Vec::new(),
            slopes_made: true,
            heads: Vec::new(),
            bytes: Vec::new(),
        }
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.ids.iter().position(|s| s == id)
    }

    /// Raw `i32` header slice (`8` words per zone) for GPU upload.
    pub fn head_words(&self) -> &[i32] {
        bytemuck::cast_slice(&self.heads)
    }
}

fn signed_distance(s: &ZoneSpec, x: f64, z: f64) -> f64 {
    if let Some([x0, z0, x1, z1]) = s.box_ {
        let dx = (x0 - x).max(x - x1);
        let dz = (z0 - z).max(z - z1);
        let out = hypot2(dx.max(0.0), dz.max(0.0));
        return if out > 0.0 { out } else { dx.max(dz) };
    }
    let is_poly = s.polygon.is_some();
    let pts = s.polygon.as_deref().or(s.path.as_deref()).unwrap_or(&[]);
    let closed = is_poly || s.r#loop.unwrap_or(false);
    let n = pts.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    let mut best = f64::INFINITY;
    let mut inside = false;
    for i in 0..segs {
        let [ax, az] = pts[i];
        let [bx, bz] = pts[(i + 1) % n];
        let ex = bx - ax;
        let ez = bz - az;
        let l2 = ex * ex + ez * ez;
        let t = if l2 > 0.0 {
            (((x - ax) * ex + (z - az) * ez) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = hypot2(x - ax - t * ex, z - az - t * ez);
        if d < best {
            best = d;
        }
        if is_poly && ((az > z) != (bz > z)) && x < ax + ((z - az) * ex) / ez {
            inside = !inside;
        }
    }
    if is_poly {
        if inside { -best } else { best }
    } else {
        best - s.width.unwrap_or(0.0) * 0.5
    }
}

fn write_grid(bytes: &mut [u8], head: &GpuZoneHead, g: &[u8]) {
    let nx = head.nx as usize;
    let nz = head.nz as usize;
    let off = head.offset as usize;
    bytes[off..off + g.len()].copy_from_slice(g);
    let mut mn = g.to_vec();
    let mut mx = g.to_vec();
    let mut lw = nx;
    let mut ld = nz;
    let mut at = head.pyramid_offset as usize;
    while lw > 1 || ld > 1 {
        let w2 = (lw + 1) >> 1;
        let d2 = (ld + 1) >> 1;
        let mut a = vec![255u8; w2 * d2];
        let mut b = vec![0u8; w2 * d2];
        for j in 0..ld {
            for i in 0..lw {
                let t = (i >> 1) + w2 * (j >> 1);
                let idx = i + lw * j;
                a[t] = a[t].min(mn[idx]);
                b[t] = b[t].max(mx[idx]);
            }
        }
        let len = a.len();
        bytes[at..at + len].copy_from_slice(&a);
        bytes[at + len..at + 2 * len].copy_from_slice(&b);
        at += 2 * len;
        mn = a;
        mx = b;
        lw = w2;
        ld = d2;
    }
}

/// Validate and build `ZoneMaps` from terrain `zones` specifications.
pub fn build_zone_maps(list: Option<&[ZoneSpec]>) -> Result<ZoneMaps, SceneError> {
    let Some(list) = list else {
        return Ok(ZoneMaps::empty());
    };
    if list.len() > MAX_ZONES {
        return Err(SceneError::validation(format!(
            "terrain.zones: at most {MAX_ZONES} zones allowed"
        )));
    }
    let mut grids: Vec<Option<Vec<u8>>> = Vec::with_capacity(list.len());
    let mut heads: Vec<GpuZoneHead> = Vec::with_capacity(list.len());
    let mut ids: Vec<String> = Vec::with_capacity(list.len());
    let mut seen = FxHashSet::default();
    let mut slopes: Vec<SlopeZoneEntry> = Vec::new();
    let mut offset = 0usize;

    for (k, s) in list.iter().enumerate() {
        let w = format!("terrain.zones[{k}]");
        if s.id.is_empty() {
            return Err(SceneError::validation(format!("{w}: id is required")));
        }
        if !seen.insert(s.id.as_str()) {
            return Err(SceneError::validation(format!(
                "{w}: duplicate zone id '{}'",
                s.id
            )));
        }
        let shapes = usize::from(s.box_.is_some())
            + usize::from(s.polygon.is_some())
            + usize::from(s.path.is_some())
            + usize::from(s.grid.is_some());
        if shapes != 1 {
            return Err(SceneError::validation(format!(
                "{w}: specify exactly one of box, polygon, path, or grid"
            )));
        }
        if let Some(ref q) = s.slope {
            if s.box_.is_none() {
                return Err(SceneError::validation(format!(
                    "{w}.slope: requires a 'box' region"
                )));
            }
            if q.above.is_none() && q.below.is_none() {
                return Err(SceneError::validation(format!(
                    "{w}.slope: 'above' or 'below' is required"
                )));
            }
            for (name, val) in [
                ("above", q.above),
                ("below", q.below),
                ("soft", q.soft),
                ("span", q.span),
            ] {
                if let Some(v) = val {
                    if !v.is_finite() || v < 0.0 {
                        return Err(SceneError::validation(format!(
                            "{w}.slope.{name}: expected a non-negative finite number"
                        )));
                    }
                }
            }
        }
        if let Some(ref g) = s.grid {
            if g.size[0] < 2 || g.size[1] < 2 {
                return Err(SceneError::validation(format!(
                    "{w}.grid.size: at least 2 nodes per axis"
                )));
            }
            let expected = g.size[0] * g.size[1];
            if let Some(ref raw) = g.raw_bytes {
                if raw.len() != expected {
                    return Err(SceneError::validation(format!(
                        "{w}.grid: expected {expected} bytes, got {}",
                        raw.len()
                    )));
                }
            } else if let Some(ref vals) = g.values {
                if vals.len() != expected
                    || !vals.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                {
                    return Err(SceneError::validation(format!(
                        "{w}.grid.values: expected {expected} values in 0..=1"
                    )));
                }
            } else if let Some(ref f) = g.file {
                return Err(SceneError::validation(format!(
                    "{w}.grid.file: '{f}' not resolved (load through load_scene)"
                )));
            } else {
                return Err(SceneError::validation(format!(
                    "{w}.grid: values or file required"
                )));
            }
        }
        if let Some([x0, z0, x1, z1]) = s.box_ {
            if !([x0, z0, x1, z1].iter().all(|v| v.is_finite()) && x1 > x0 && z1 > z0) {
                return Err(SceneError::validation(format!(
                    "{w}.box: expected [x0, z0, x1, z1] with x1 > x0 and z1 > z0"
                )));
            }
        }
        if let Some(ref poly) = s.polygon {
            if poly.len() < 3 || !poly.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                return Err(SceneError::validation(format!(
                    "{w}.polygon: at least 3 finite [x, z] points required"
                )));
            }
        }
        if let Some(ref path) = s.path {
            let width = s.width.unwrap_or(0.0);
            if path.len() < 2
                || !path.iter().all(|p| p[0].is_finite() && p[1].is_finite())
                || !(width.is_finite() && width > 0.0)
            {
                return Err(SceneError::validation(format!(
                    "{w}.path: at least 2 finite [x, z] points and positive width required"
                )));
            }
        }

        let t_width = s.transition.unwrap_or(200.0);
        let cell = s.cell.unwrap_or(50);
        if !(t_width.is_finite() && t_width > 0.0) {
            return Err(SceneError::validation(format!(
                "{w}.transition: expected positive width in voxels"
            )));
        }
        if !(4..=1024).contains(&cell) {
            return Err(SceneError::validation(format!(
                "{w}.cell: expected integer from 4 to 1024 voxels"
            )));
        }
        if let Some(d) = s.dither {
            if !(d.is_finite() && (0.0..=1.0).contains(&d)) {
                return Err(SceneError::validation(format!(
                    "{w}.dither: expected value in 0..=1"
                )));
            }
        }

        let (x0, z0, nx, nz) = if let Some(ref g) = s.grid {
            (g.origin[0], g.origin[1], g.size[0], g.size[1])
        } else {
            let (min_x, max_x, min_z, max_z) = if let Some([bx0, bz0, bx1, bz1]) = s.box_ {
                (bx0, bx1, bz0, bz1)
            } else {
                let pts = s.polygon.as_deref().or(s.path.as_deref()).unwrap();
                let mut mx0 = f64::INFINITY;
                let mut mx1 = f64::NEG_INFINITY;
                let mut mz0 = f64::INFINITY;
                let mut mz1 = f64::NEG_INFINITY;
                for &[px, pz] in pts {
                    mx0 = mx0.min(px);
                    mx1 = mx1.max(px);
                    mz0 = mz0.min(pz);
                    mz1 = mz1.max(pz);
                }
                (mx0, mx1, mz0, mz1)
            };
            let pad = if s.slope.is_some() {
                0.0
            } else {
                t_width * 0.5 + s.width.unwrap_or(0.0) * 0.5 + cell as f64
            };
            let cf = cell as f64;
            let x0 = ((min_x - pad) / cf).floor() as i32 * cell;
            let z0 = ((min_z - pad) / cf).floor() as i32 * cell;
            let nx = (((max_x + pad - x0 as f64) / cf).ceil() as usize) + 1;
            let nz = (((max_z + pad - z0 as f64) / cf).ceil() as usize) + 1;
            (x0, z0, nx, nz)
        };

        if nx * nz > ZONE_NODES {
            return Err(SceneError::validation(format!(
                "{w}: grid has {nx} x {nz} nodes (max {ZONE_NODES}); increase cell size"
            )));
        }

        let g = if s.slope.is_some() {
            slopes.push(SlopeZoneEntry {
                index: k,
                spec: s.clone(),
            });
            None
        } else if let Some(ref grid) = s.grid {
            if let Some(ref raw) = grid.raw_bytes {
                Some(raw.to_vec())
            } else {
                let vals = grid.values.as_ref().unwrap();
                Some(
                    vals.iter()
                        .map(|&v| (255.0 * v).round().clamp(0.0, 255.0) as u8)
                        .collect(),
                )
            }
        } else {
            let mut buf = vec![0u8; nx * nz];
            for j in 0..nz {
                for i in 0..nx {
                    let sd = signed_distance(s, (x0 + i as i32 * cell) as f64, (z0 + j as i32 * cell) as f64);
                    let v = (255.0 * (0.5 - sd / t_width)).round().clamp(0.0, 255.0) as u8;
                    buf[i + nx * j] = v;
                }
            }
            Some(buf)
        };

        let mut pyr_size = 0usize;
        let mut lw = nx;
        let mut ld = nz;
        while lw > 1 || ld > 1 {
            lw = (lw + 1) >> 1;
            ld = (ld + 1) >> 1;
            pyr_size += 2 * lw * ld;
        }
        let pyramid = (nx * nz + 3) & !3;
        let dither_step =
            ((s.dither.unwrap_or(0.25) * 255.0 * (cell as f64) * (cell as f64)) / 256.0).round()
                as i32;
        heads.push(GpuZoneHead {
            x0,
            z0,
            nx: nx as i32,
            nz: nz as i32,
            cell,
            offset: offset as i32,
            dither_step,
            pyramid_offset: (offset + pyramid) as i32,
        });
        grids.push(g);
        ids.push(s.id.clone());
        offset += pyramid + ((pyr_size + 3) & !3);
    }

    let mut bytes = vec![0u8; offset];
    for (k, g) in grids.into_iter().enumerate() {
        if let Some(buf) = g {
            write_grid(&mut bytes, &heads[k], &buf);
        }
    }
    let slopes_made = slopes.is_empty();
    Ok(ZoneMaps {
        ids,
        slopes,
        slopes_made,
        heads,
        bytes,
    })
}

/// Populate slope-based zones in two passes: curve-referenced zones read `before_curves`, others read `after_curves`.
pub fn make_slope_zones<F1, F2>(
    maps: &mut ZoneMaps,
    before_curves: F1,
    after_curves: F2,
    curve_read_zones: Option<&FxHashSet<usize>>,
) where
    F1: Fn(f64, f64) -> f64,
    F2: Fn(f64, f64) -> f64,
{
    if maps.slopes_made {
        return;
    }
    let slopes = maps.slopes.clone();
    let first: Vec<&SlopeZoneEntry> = slopes
        .iter()
        .filter(|z| curve_read_zones.is_none_or(|set| set.contains(&z.index)))
        .collect();
    let then: Vec<&SlopeZoneEntry> = slopes
        .iter()
        .filter(|z| curve_read_zones.is_some_and(|set| !set.contains(&z.index)))
        .collect();

    for (use_before, list) in [(true, first), (false, then)] {
        for entry in list {
            let k = entry.index;
            let head = maps.heads[k];
            let x0 = head.x0;
            let z0 = head.z0;
            let nx = head.nx as usize;
            let nz = head.nz as usize;
            let cell = head.cell;
            let q = entry.spec.slope.as_ref().unwrap();
            let d = q.span.unwrap_or(cell as f64);
            let soft = q.soft.unwrap_or(0.2).max(1e-9);
            let [bx0, bz0, bx1, bz1] = entry.spec.box_.unwrap();
            let mut g = vec![0u8; nx * nz];
            for j in 0..nz {
                for i in 0..nx {
                    let x = (x0 + i as i32 * cell) as f64;
                    let z = (z0 + j as i32 * cell) as f64;
                    if x < bx0 || z < bz0 || x > bx1 || z > bz1 {
                        continue;
                    }
                    let sample = |sx: f64, sz: f64| {
                        if use_before {
                            before_curves(sx, sz)
                        } else {
                            after_curves(sx, sz)
                        }
                    };
                    let slope = (sample(x + d, z) - sample(x - d, z))
                        .abs()
                        .max((sample(x, z + d) - sample(x, z - d)).abs())
                        / (2.0 * d);
                    let wa = match q.above {
                        Some(a) => ((slope - a) / soft + 0.5).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    let wb = match q.below {
                        Some(b) => ((b - slope) / soft + 0.5).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    g[i + nx * j] = (255.0 * wa * wb).round() as u8;
                }
            }
            write_grid(&mut maps.bytes, &head, &g);
        }
    }
    maps.slopes_made = true;
}

#[inline]
fn zone_node(maps: &ZoneMaps, at: usize, nx: i32, nz: i32, i: i32, j: i32) -> i64 {
    if i < 0 || j < 0 || i >= nx || j >= nz {
        0
    } else {
        maps.bytes[at + i as usize + nx as usize * j as usize] as i64
    }
}

/// Conservative `[min, max]` (`0..=255`) of zone `k` over voxel columns `[x0, x1] × [z0, z1]`.
pub fn zone_span(maps: &ZoneMaps, k: usize, x0: f64, x1: f64, z0: f64, z1: f64) -> [i32; 2] {
    let h = maps.heads[k];
    let c = h.cell as f64;
    let nx = h.nx;
    let nz = h.nz;
    let i0 = ((x0 - h.x0 as f64) / c).floor() as i32;
    let i1 = ((x1 - h.x0 as f64) / c).floor() as i32 + 1;
    let j0 = ((z0 - h.z0 as f64) / c).floor() as i32;
    let j1 = ((z1 - h.z0 as f64) / c).floor() as i32 + 1;
    let a0 = i0.max(0);
    let a1 = i1.min(nx - 1);
    let b0 = j0.max(0);
    let b1 = j1.min(nz - 1);
    let mut mn = 0i32;
    let mut mx = 0i32;
    if a0 <= a1 && b0 <= b1 {
        let mut lvl = 0u32;
        while (a1 >> lvl) - (a0 >> lvl) > 1 || (b1 >> lvl) - (b0 >> lvl) > 1 {
            lvl += 1;
        }
        let mut at = h.offset as usize;
        let mut w = nx as usize;
        let mut d = nz as usize;
        let mut n = 0usize;
        if lvl > 0 {
            at = h.pyramid_offset as usize;
            for l in 1..=lvl {
                w = (w + 1) >> 1;
                d = (d + 1) >> 1;
                if l < lvl {
                    at += 2 * w * d;
                }
            }
            n = w * d;
        }
        mn = 255;
        for j in (b0 >> lvl)..=(b1 >> lvl) {
            for i in (a0 >> lvl)..=(a1 >> lvl) {
                let idx = at + i as usize + w * j as usize;
                mn = mn.min(maps.bytes[idx] as i32);
                mx = mx.max(maps.bytes[idx + n] as i32);
            }
        }
        if a0 > i0 || a1 < i1 || b0 > j0 || b1 < j1 {
            mn = 0;
        }
    }
    [mn, mx]
}

/// Conservative zone bound over `[x0, x1] × [z0, z1]`: `2` surely inside, `0` surely outside, `1` unknown.
pub fn zone_bound(maps: &ZoneMaps, k: usize, x0: f64, x1: f64, z0: f64, z1: f64) -> i32 {
    let [mn, mx] = zone_span(maps, k, x0, x1, z0, z1);
    let h = maps.heads[k];
    let cc = (h.cell as i64) * (h.cell as i64);
    let step = h.dither_step as i64;
    if (mn as i64) * cc - 128 * step >= 128 * cc {
        2
    } else if (mx as i64) * cc + 127 * step < 128 * cc {
        0
    } else {
        1
    }
}

#[inline]
fn zone_interp_raw(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> (i64, i64, i32, i32) {
    let h = maps.heads[k];
    let c = h.cell as i64;
    let ix = wx.floor() as i32;
    let iz = wz.floor() as i32;
    let rx = ix as i64 - h.x0 as i64;
    let rz = iz as i64 - h.z0 as i64;
    let gx = rx.div_euclid(c) as i32;
    let gz = rz.div_euclid(c) as i32;
    let fx = rx - gx as i64 * c;
    let fz = rz - gz as i64 * c;
    let at = h.offset as usize;
    let nx = h.nx;
    let nz = h.nz;
    let a = zone_node(maps, at, nx, nz, gx, gz) * (c - fx)
        + zone_node(maps, at, nx, nz, gx + 1, gz) * fx;
    let b = zone_node(maps, at, nx, nz, gx, gz + 1) * (c - fx)
        + zone_node(maps, at, nx, nz, gx + 1, gz + 1) * fx;
    let v = a * (c - fz) + b * fz;
    (v, c * c, ix, iz)
}

/// Smooth zone value in `[0, 1]` without dither.
#[inline]
pub fn zone_value(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> f64 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    v as f64 / (255.0 * cc as f64)
}

/// Integer zone weight in `0..=255` (`floor(v / C^2)`).
#[inline]
pub fn zone_weight(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> u8 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    v.div_euclid(cc) as u8
}

/// Exact probability in `[0, 1]` that `in_zone` returns true under dithered hash draws.
#[inline]
pub fn zone_chance(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> f64 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    let dither = maps.heads[k].dither_step as i64;
    if dither <= 0 {
        return if v >= 128 * cc { 1.0 } else { 0.0 };
    }
    let least = ((128 * cc - v) as f64 / dither as f64).ceil();
    (128.0 - least).clamp(0.0, 256.0) / 256.0
}

/// Dithered boolean membership test for zone `k` at world column `(wx, wz)`, exact with GPU WGSL.
#[inline]
pub fn in_zone(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> bool {
    let (v, cc, ix, iz) = zone_interp_raw(maps, k, wx, wz);
    let d = ((rule_hash(ix, iz, 0x2f6b + k as i32) & 255) as i64) - 128;
    v + d * (maps.heads[k].dither_step as i64) >= 128 * cc
}
