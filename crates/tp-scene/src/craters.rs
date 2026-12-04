//! Procedural terrain craters (Phases 14, 31.2, 39.9): spherical, upright-shaped, and oriented
//! craters applied identically in CPU chunk/tree generation and GPU `terrain-gen`.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, hypot3};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette};

use crate::error::SceneError;

const CELL: i32 = 400;
pub const MAX_CRATER: f64 = 10_000.0;
pub const CRATER_HEAD: usize = 32;
pub const MAX_SHAPED: f64 = 800.0;
/// Wall bricks per request to a generation worker (`CARVE_BATCH`, 1 MB of cells).
pub const CARVE_BATCH: usize = 256;

pub const F_U: usize = 0;
pub const F_V: usize = 3;
pub const F_N: usize = 6;
pub const F_P: usize = 9;
pub const F_Q: usize = 12;
pub const F_WA: usize = 15;
pub const F_WB: usize = 16;
pub const F_WN: usize = 17;
pub const F_ROUGH: usize = 18;
pub const F_SECT: usize = 19;
pub const F_SEED: usize = 20;
pub const FORM_WORDS: usize = 21;
pub const BOX_WORDS: usize = 22;

pub const OUTSIDE: i32 = 0;
pub const ACROSS: i32 = 1;
pub const INSIDE: i32 = 2;

const RIM_SECTORS: i32 = 3;

pub type CraterForm = [i32; FORM_WORDS];

/// Serializable crater definition (5, 11, or 15 numbers matching `craters.ts`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Crater {
    Sphere([f64; 5]),
    Upright([f64; 11]),
    Oriented([f64; 15]),
}

impl Crater {
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Sphere(a) => a,
            Self::Upright(a) => a,
            Self::Oriented(a) => a,
        }
    }

    pub fn center(&self) -> [i32; 3] {
        let s = self.as_slice();
        [s[0] as i32, s[1] as i32, s[2] as i32]
    }

    pub fn radius(&self) -> f64 {
        self.as_slice()[3]
    }

    pub fn energy(&self) -> f64 {
        self.as_slice()[4]
    }
}

#[derive(Debug, Clone, Default)]
pub struct CraterShape {
    pub along: Option<[f64; 3]>,
    pub stretch: Option<f64>,
    pub flat: Option<f64>,
    pub rough: Option<f64>,
    pub normal: Option<[f64; 3]>,
}

#[inline]
pub fn upright(s: &CraterForm) -> bool {
    s[F_N] == 0 && s[F_N + 2] == 0
}

#[inline]
pub fn rim_hash(i: i32, j: i32, seed: u32) -> i32 {
    let mut k = (i as u32)
        .wrapping_mul(0x27d4_eb2d)
        ^ (j as u32).wrapping_mul(0x1656_67b1)
        ^ seed;
    k = (k ^ (k >> 15)).wrapping_mul(0x2c1b_3c6d);
    ((k ^ (k >> 12)) & 31) as i32
}

#[inline]
pub fn rim_of(s: &CraterForm, dx: i32, dz: i32) -> i32 {
    let rough = s[F_ROUGH];
    if rough == 0 || (dx == 0 && dz == 0) {
        return 32;
    }
    let k = s[F_SECT];
    let seed = s[F_SEED] as u32;
    let (q, num, den) = if dx > 0 && dz >= 0 {
        (0, dz, dx + dz)
    } else if dx <= 0 && dz > 0 {
        (1, -dx, dz - dx)
    } else if dx < 0 && dz <= 0 {
        (2, -dz, -dx - dz)
    } else {
        (3, dx, dx - dz)
    };
    let t = k * num;
    let i = t.div_euclid(den);
    let fr = t - i * den;
    let s0 = q * k + i;
    let v = (rim_hash(s0, 0, seed) * (den - fr)
        + rim_hash((s0 + 1) % (4 * k), 0, seed) * fr)
        .div_euclid(den);
    32 + (((2 * v - 31) * rough) >> 5)
}

#[inline]
pub fn rim_at(s: &CraterForm, dx: i32, dy: i32, dz: i32) -> i32 {
    rim_of(
        s,
        (s[F_P] * dx + s[F_P + 1] * dy + s[F_P + 2] * dz) >> 6,
        (s[F_Q] * dx + s[F_Q + 1] * dy + s[F_Q + 2] * dz) >> 6,
    )
}

#[inline]
pub fn in_form(s: &CraterForm, dx: i32, dy: i32, dz: i32, reach_r: i32, f: i32) -> bool {
    if reach_r < 0 {
        return false;
    }
    let a = ((s[F_U] * dx + s[F_U + 1] * dy + s[F_U + 2] * dz) >> 6) as i64;
    let b = ((s[F_V] * dx + s[F_V + 1] * dy + s[F_V + 2] * dz) >> 6) as i64;
    let n = ((s[F_N] * dx + s[F_N + 1] * dy + s[F_N + 2] * dz) >> 6) as i64;
    let h = s[F_WA] as i64 * a * a + s[F_WB] as i64 * b * b;
    let v = s[F_WN] as i64 * n * n;
    let r = reach_r as i64;
    v < 16 * r && h <= 24 * r && 32 * h < (f as i64) * (16 * r - v)
}

/// Classify voxel box `[lo, hi)` against a single crater's `BOX_WORDS` descriptor.
#[allow(clippy::too_many_arguments)]
pub fn box_kind(
    b: &[f64; BOX_WORDS],
    lo0: f64,
    lo1: f64,
    lo2: f64,
    hi0: f64,
    hi1: f64,
    hi2: f64,
    floor_y: f64,
) -> i32 {
    let x0 = 2.0 * (lo0 - b[0]);
    let x1 = 2.0 * (hi0 - b[0]);
    let y0 = 2.0 * (lo1 - b[1]);
    let y1 = 2.0 * (hi1 - b[1]);
    let z0 = 2.0 * (lo2 - b[2]);
    let z1 = 2.0 * (hi2 - b[2]);
    let nx = if x0 > 0.0 { x0 } else if x1 < 0.0 { x1 } else { 0.0 };
    let ny = if y0 > 0.0 { y0 } else if y1 < 0.0 { y1 } else { 0.0 };
    let nz = if z0 > 0.0 { z0 } else if z1 < 0.0 { z1 } else { 0.0 };
    let fx = x0.abs().max(x1.abs());
    let fy = y0.abs().max(y1.abs());
    let fz = z0.abs().max(z1.abs());
    if nx * nx + ny * ny + nz * nz >= b[3]
        || nx * nx >= b[5]
        || ny * ny >= b[6]
        || nz * nz >= b[7]
    {
        return OUTSIDE;
    }
    if lo1 < floor_y {
        return ACROSS;
    }
    if fx * fx + fy * fy + fz * fz < b[4] {
        return INSIDE;
    }
    let limit = b[8];
    if limit <= 0.0 {
        return ACROSS;
    }
    let wa = b[18];
    let wb = b[19];
    let wn = b[20];
    let f0 = b[21];
    let up = b[15] == 0.0 && b[17] == 0.0;
    let mut most = 0.0f64;
    for c in 0..8 {
        let dx = if (c & 1) != 0 { x1 } else { x0 };
        let dy = if (c & 2) != 0 { y1 } else { y0 };
        let dz = if (c & 4) != 0 { z1 } else { z0 };
        let a = (b[9] * dx + b[10] * dy + b[11] * dz) / 64.0;
        let e = (b[12] * dx + b[13] * dy + b[14] * dz) / 64.0;
        let n = (b[15] * dx + b[16] * dy + b[17] * dz) / 64.0;
        let val = (35.2 * (wa * a * a + wb * e * e)) / f0
            + if up { wn * n * n } else { 1.1 * wn * n * n };
        most = most.max(val);
    }
    if most + (352.0 * (wa + wb)) / f0 + if up { 0.0 } else { 11.0 * wn } < limit {
        INSIDE
    } else {
        ACROSS
    }
}

/// Compute `4 * reach^2` per palette entry (`-1` when the material resists the crater).
pub fn crater_reach(c: &Crater, palette: &Palette) -> [i32; 256] {
    let r = c.radius();
    let e = c.energy();
    let mut out = [-1i32; 256];
    for (i, m) in palette.materials().iter().enumerate().take(256) {
        let q = 1.0 - (0.35 * m.hardness) / e;
        if q > 0.0 && m.density > 0.0 {
            let clamped = q.min(1.0);
            out[i] = (4.0 * r * r * clamped * clamped).ceil() as i32;
        }
    }
    out
}

fn form_of(c: &Crater) -> Option<CraterForm> {
    let s = c.as_slice();
    if s.len() < 11 {
        return None;
    }
    let x = s[0] as i32;
    let y = s[1] as i32;
    let z = s[2] as i32;
    let r = s[3];
    let seed = (x as u32).wrapping_mul(0x9e37_79b1)
        ^ (y as u32).wrapping_mul(0x85eb_ca77)
        ^ (z as u32).wrapping_mul(0xc2b2_ae3d);
    let f: CraterForm = if s.len() == 11 {
        let ux = s[5] as i32;
        let uz = s[6] as i32;
        let wa = s[7] as i32;
        let wb = s[8] as i32;
        let wy = s[9] as i32;
        let rough = s[10] as i32;
        [
            ux, 0, uz, -uz, 0, ux, 0, 64, 0, 64, 0, 0, 0, 0, 64, wa, wb, wy, rough, RIM_SECTORS,
            seed as i32,
        ]
    } else {
        let ux = s[5] as i32;
        let uy = s[6] as i32;
        let uz = s[7] as i32;
        let nx = s[8] as i32;
        let ny = s[9] as i32;
        let nz = s[10] as i32;
        let wa = s[11] as i32;
        let wb = s[12] as i32;
        let wn = s[13] as i32;
        let rough = s[14] as i32;
        let vx = ((ny * uz - nz * uy) as f64 / 64.0).round() as i32;
        let vy = ((nz * ux - nx * uz) as f64 / 64.0).round() as i32;
        let vz = ((nx * uy - ny * ux) as f64 / 64.0).round() as i32;
        [
            ux, uy, uz, vx, vy, vz, nx, ny, nz, ux, uy, uz, vx, vy, vz, wa, wb, wn, rough,
            RIM_SECTORS, seed as i32,
        ]
    };
    let w1 = f[F_WA].max(f[F_WB]).max(f[F_WN]) as f64;
    let f1 = (32 + (31 * f[F_ROUGH]) / 32) as f64;
    let r_sq = 4.0 * r * r + 1.0;
    let bound = (if upright(&f) { 1.0 } else { 1.35 })
        * (((1.14 * r_sq * f1) / (2.0 * f[F_WA].min(f[F_WB]) as f64))
            .max((16.0 * r_sq) / f[F_WN] as f64))
        .ceil()
        + 64.0;
    if r > MAX_SHAPED || w1 * (1.14 * bound + 22.0) >= 1.07e9 {
        return None;
    }
    Some(f)
}

pub fn shape_words(r: f64, shape: Option<&CraterShape>) -> Option<Vec<f64>> {
    let shape = shape?;
    if r > MAX_SHAPED {
        return None;
    }
    let weight = |k: Option<f64>| -> f64 {
        let base = k.unwrap_or(1.0).max(0.5);
        (16.0 / (base * base)).round().clamp(1.0, 64.0)
    };
    if let Some(m) = shape.normal {
        let l = hypot3(m[0], m[1], m[2]);
        if !(l > 1e-6) {
            return None;
        }
        let n = [m[0] / l, m[1] / l, m[2] / l];
        let mut t = shape.along.unwrap_or([0.0, 0.0, 0.0]);
        let k = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
        for c in 0..3 {
            t[c] -= k * n[c];
        }
        let mut tl = hypot3(t[0], t[1], t[2]);
        let along = tl > 1e-3;
        if !along {
            let side = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            t = [
                n[1] * side[2] - n[2] * side[1],
                n[2] * side[0] - n[0] * side[2],
                n[0] * side[1] - n[1] * side[0],
            ];
            tl = hypot3(t[0], t[1], t[2]);
        }
        let wa = if along { weight(shape.stretch) } else { 16.0 };
        let wn = weight(shape.flat);
        let rough = shape.rough.unwrap_or(0.0).round().clamp(0.0, 16.0);
        if wa == 16.0 && wn == 16.0 && rough == 0.0 {
            return None;
        }
        let norm0 = |v: f64| if v == 0.0 { 0.0 } else { v };
        return Some(vec![
            norm0((64.0 * t[0] / tl).round()),
            norm0((64.0 * t[1] / tl).round()),
            norm0((64.0 * t[2] / tl).round()),
            norm0((64.0 * n[0]).round()),
            norm0((64.0 * n[1]).round()),
            norm0((64.0 * n[2]).round()),
            wa,
            16.0,
            wn,
            rough,
        ]);
    }
    let (ux, uz) = if let Some(a) = shape.along {
        let h = hypot2(a[0], a[2]);
        if h > 1e-6 {
            ((64.0 * a[0] / h).round(), (64.0 * a[2] / h).round())
        } else {
            (64.0, 0.0)
        }
    } else {
        (64.0, 0.0)
    };
    let wa = weight(shape.stretch);
    let wy = weight(shape.flat);
    let rough = shape.rough.unwrap_or(0.0).round().clamp(0.0, 16.0);
    if wa == 16.0 && wy == 16.0 && rough == 0.0 {
        return None;
    }
    Some(vec![ux, uz, wa, 16.0, wy, rough])
}

/// Build a `Crater` at terrain voxel `p`, radius `r`, energy `e`, and optional `shape`.
pub fn make_crater(p: [f64; 3], r: f64, e: f64, shape: Option<&CraterShape>) -> Crater {
    let base = [p[0].round(), p[1].round(), p[2].round(), r.min(MAX_CRATER), e];
    match shape_words(base[3], shape) {
        None => Crater::Sphere(base),
        Some(w) if w.len() == 6 => Crater::Upright([
            base[0], base[1], base[2], base[3], base[4], w[0], w[1], w[2], w[3], w[4], w[5],
        ]),
        Some(w) if w.len() == 10 => Crater::Oriented([
            base[0], base[1], base[2], base[3], base[4], w[0], w[1], w[2], w[3], w[4], w[5], w[6],
            w[7], w[8], w[9],
        ]),
        _ => Crater::Sphere(base),
    }
}

#[inline]
fn cell_key(gx: i32, gz: i32) -> i64 {
    ((gx as i64) << 32) | (gz as u32 as i64)
}

/// Spatially indexed list of terrain craters.
#[derive(Debug, Clone)]
pub struct Craters {
    pub list: Vec<Crater>,
    pub reach: Vec<[i32; 256]>,
    pub most: Vec<i32>,
    pub outer: Vec<f64>,
    pub inner: Vec<f64>,
    pub forms: Vec<Option<CraterForm>>,
    pub boxes: Vec<[f64; BOX_WORDS]>,
    grid: FxHashMap<i64, Vec<usize>>,
    pub floor_y: i32,
}

impl Craters {
    pub fn new(floor_y: i32) -> Self {
        Self {
            list: Vec::new(),
            reach: Vec::new(),
            most: Vec::new(),
            outer: Vec::new(),
            inner: Vec::new(),
            forms: Vec::new(),
            boxes: Vec::new(),
            grid: FxHashMap::default(),
            floor_y,
        }
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn refresh_palette(&mut self, palette: &Palette) {
        self.reach = self.list.iter().map(|c| crater_reach(c, palette)).collect();
    }

    pub fn add(&mut self, c: Crater, palette: &Palette) -> usize {
        let i = self.list.len();
        let reach = crater_reach(&c, palette);
        let mut most = 0i32;
        let mut least = i32::MAX;
        for (k, m) in palette.materials().iter().enumerate().take(256) {
            if !(m.density > 0.0) {
                continue;
            }
            most = most.max(reach[k]);
            least = least.min(reach[k]);
        }
        let least_f = if least > 0 && least < i32::MAX {
            least as f64
        } else {
            -1.0
        };
        let most_f = most as f64;
        let form = form_of(&c);
        let mut bx = [0.0f64; BOX_WORDS];
        let s = c.as_slice();
        bx[0] = s[0];
        bx[1] = s[1];
        bx[2] = s[2];
        let mut outer = most_f;
        let mut inner = least_f;

        if let Some(ref f) = form {
            if !upright(f) {
                let wa = f[F_WA] as f64;
                let wb = f[F_WB] as f64;
                let wn = f[F_WN] as f64;
                let h0 = wa.min(wb);
                let h1 = wa.max(wb);
                let f0 = 32.0 - ((31 * f[F_ROUGH]) as f64 / 32.0).ceil();
                let f1 = 32.0 + ((31 * f[F_ROUGH]) as f64 / 32.0).floor();
                let k_val = (most_f * f1) / 2.0;
                let m_val = 16.0 * most_f;
                let ext = |axis: usize| -> f64 {
                    let fu = f[F_U + axis] as f64;
                    let fv = f[F_V + axis] as f64;
                    let fn_ = f[F_N + axis] as f64;
                    let val = (1.1
                        * ((k_val * fu * fu / wa + k_val * fv * fv / wb + m_val * fn_ * fn_ / wn)
                            .sqrt()
                            + fu.abs()
                            + fv.abs()
                            + fn_.abs()))
                        / 64.0
                        + 2.0;
                    val * val
                };
                let c1 = 1.34 * ((32.0 * h1) / f0 + wn);
                let c0 = (22.0 * 32.0 * h1) / f0 + 11.0 * wn;
                outer = (1.35 * (k_val / h0).max(m_val / wn)).ceil() + 64.0;
                inner = if least_f > 0.0 {
                    ((16.0 * least_f - c0) / c1).floor() - 1.0
                } else {
                    -1.0
                };
                if inner <= 0.0 {
                    inner = -1.0;
                }
                bx[3] = outer;
                bx[4] = inner;
                bx[5] = ext(0);
                bx[6] = ext(1);
                bx[7] = ext(2);
                bx[8] = if least_f > 0.0 { 16.0 * least_f } else { -1.0 };
                for idx in 0..9 {
                    bx[9 + idx] = f[F_U + idx] as f64;
                }
                bx[18] = wa;
                bx[19] = wb;
                bx[20] = wn;
                bx[21] = f0;
            } else {
                let ux = f[F_U] as f64;
                let uz = f[F_U + 2] as f64;
                let wa = f[F_WA] as f64;
                let wb = f[F_WB] as f64;
                let wy = f[F_WN] as f64;
                let u2 = ux * ux + uz * uz;
                let h0 = wa.min(wb);
                let h1 = wa.max(wb);
                let f0 = 32.0 - ((31 * f[F_ROUGH]) as f64 / 32.0).ceil();
                let f1 = 32.0 + ((31 * f[F_ROUGH]) as f64 / 32.0).floor();
                let k_val = (most_f * f1) / 2.0;
                let ex = (64.0
                    * ((k_val * (ux * ux / wa + uz * uz / wb)).sqrt() + ux.abs() + uz.abs()))
                    / u2
                    + 1e-6;
                let ez = (64.0
                    * ((k_val * (uz * uz / wa + ux * ux / wb)).sqrt() + ux.abs() + uz.abs()))
                    / u2
                    + 1e-6;
                let c1 = ((1.14 * h1 * 32.0) / f0).max(wy);
                let c0 = (22.0 * h1 * 32.0) / f0;
                outer = (((1.14 * k_val) / h0).max((16.0 * most_f) / wy)).ceil() + 24.0;
                inner = if least_f > 0.0 {
                    ((16.0 * least_f - c0) / c1).floor() - 1.0
                } else {
                    -1.0
                };
                if inner <= 0.0 {
                    inner = -1.0;
                }
                bx[3] = outer;
                bx[4] = inner;
                bx[5] = ex * ex;
                bx[6] = (16.0 * most_f) / wy + 1e-6;
                bx[7] = ez * ez;
                bx[8] = if least_f > 0.0 { 16.0 * least_f } else { -1.0 };
                for idx in 0..9 {
                    bx[9 + idx] = f[F_U + idx] as f64;
                }
                bx[18] = wa;
                bx[19] = wb;
                bx[20] = wy;
                bx[21] = f0;
            }
        } else {
            bx[3] = outer;
            bx[4] = inner;
            bx[5] = outer;
            bx[6] = outer;
            bx[7] = outer;
            bx[8] = -1.0;
        }

        let r_bound = outer.sqrt() * 0.5 + 1.0;
        let gx0 = ((s[0] - r_bound) / CELL as f64).floor() as i32;
        let gx1 = ((s[0] + r_bound) / CELL as f64).floor() as i32;
        let gz0 = ((s[2] - r_bound) / CELL as f64).floor() as i32;
        let gz1 = ((s[2] + r_bound) / CELL as f64).floor() as i32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                self.grid.entry(cell_key(gx, gz)).or_default().push(i);
            }
        }
        self.list.push(c);
        self.reach.push(reach);
        self.most.push(most);
        self.outer.push(outer);
        self.inner.push(inner);
        self.forms.push(form);
        self.boxes.push(bx);
        i
    }

    /// Query craters touching `[lo, hi)` (terrain voxels). Appends touching crater indices to `out`.
    pub fn touch(
        &self,
        lo: [f64; 3],
        hi: [f64; 3],
        mut out: Option<&mut Vec<usize>>,
        from: usize,
    ) -> i32 {
        if self.list.len() <= from {
            return OUTSIDE;
        }
        let mut seen = Vec::new();
        let mut kind = OUTSIDE;
        let gz0 = (lo[2] / CELL as f64).floor() as i32;
        let gz1 = ((hi[2] - 1.0) / CELL as f64).floor() as i32;
        let gx0 = (lo[0] / CELL as f64).floor() as i32;
        let gx1 = ((hi[0] - 1.0) / CELL as f64).floor() as i32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                let Some(bucket) = self.grid.get(&cell_key(gx, gz)) else {
                    continue;
                };
                for &i in bucket {
                    if i < from || seen.contains(&i) {
                        continue;
                    }
                    seen.push(i);
                    let k = box_kind(
                        &self.boxes[i],
                        lo[0],
                        lo[1],
                        lo[2],
                        hi[0],
                        hi[1],
                        hi[2],
                        self.floor_y as f64,
                    );
                    if k == OUTSIDE {
                        continue;
                    }
                    if k == INSIDE {
                        kind = INSIDE;
                    } else if kind == OUTSIDE {
                        kind = ACROSS;
                    }
                    if let Some(ref mut v) = out {
                        v.push(i);
                    }
                }
            }
        }
        kind
    }

    /// Carve craters in `list` from a brick (`cells`, cell size `s`, lower corner `lo`).
    #[allow(clippy::too_many_arguments)]
    pub fn carve(
        &self,
        cells: &mut [u8; BRICK_CELLS],
        lo: [i32; 3],
        s: i32,
        list: &[usize],
        bounds: [usize; 6],
    ) -> usize {
        let [x0, x1, y0, y1, z0, z1] = bounds;
        let mut n = 0usize;
        let mut rims = [32i32; 16];
        for &i in list {
            let [cx, cy, cz] = self.list[i].center();
            let reach = &self.reach[i];
            let form = self.forms[i].as_ref();
            let outer = self.outer[i];
            let r = outer.sqrt() * 0.5;
            let sf = s as f64;
            let a0 = (x0 as i32).max(((cx as f64 - r - lo[0] as f64) / sf).floor() as i32) as usize;
            let a1 = (x1 as i32).min(((cx as f64 + r - lo[0] as f64) / sf).ceil() as i32 + 1).max(0) as usize;
            let b0 = (y0 as i32)
                .max(((cy as f64 - r - lo[1] as f64) / sf).floor() as i32)
                .max(((self.floor_y - lo[1]) as f64 / sf).ceil() as i32) as usize;
            let b1 = (y1 as i32).min(((cy as f64 + r - lo[1] as f64) / sf).ceil() as i32 + 1).max(0) as usize;
            let c0 = (z0 as i32).max(((cz as f64 - r - lo[2] as f64) / sf).floor() as i32) as usize;
            let c1 = (z1 as i32).min(((cz as f64 + r - lo[2] as f64) / sf).ceil() as i32 + 1).max(0) as usize;
            let ey2 = form.map_or(f64::INFINITY, |_| self.boxes[i][6]);
            let flat = form.is_some_and(|f| f[F_P + 1] == 0 && f[F_Q + 1] == 0);
            for z in c0..c1 {
                let dz = 2 * (lo[2] + z as i32 * s - cz) + s;
                if flat {
                    let f = form.unwrap();
                    for x in a0..a1 {
                        rims[x] = rim_at(f, 2 * (lo[0] + x as i32 * s - cx) + s, 0, dz);
                    }
                }
                for y in b0..b1 {
                    let dy = 2 * (lo[1] + y as i32 * s - cy) + s;
                    let yz = (dy as i64 * dy as i64 + dz as i64 * dz as i64) as f64;
                    let row = 16 * y + 256 * z;
                    if yz >= outer || (dy as f64) * (dy as f64) >= ey2 {
                        continue;
                    }
                    let h = (outer - yz).sqrt();
                    let from_x = (a0 as i32)
                        .max((((cx - lo[0]) as f64 - h * 0.5 - sf * 0.5) / sf).floor() as i32 - 1)
                        .max(0) as usize;
                    let to_x = (a1 as i32)
                        .min((((cx - lo[0]) as f64 + h * 0.5 - sf * 0.5) / sf).ceil() as i32 + 2)
                        .max(0) as usize;
                    for x in from_x..to_x {
                        let m = cells[x + row];
                        if m == 0 {
                            continue;
                        }
                        let dx = 2 * (lo[0] + x as i32 * s - cx) + s;
                        let q = dx as f64 * dx as f64 + yz;
                        let hit = if let Some(f) = form {
                            q < outer
                                && in_form(
                                    f,
                                    dx,
                                    dy,
                                    dz,
                                    reach[m as usize],
                                    if flat { rims[x] } else { rim_at(f, dx, dy, dz) },
                                )
                        } else {
                            q < reach[m as usize] as f64
                        };
                        if hit {
                            cells[x + row] = 0;
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }

    /// Test whether cell at terrain voxel `(x, y, z)` of size `s` and matter `m` (`None` = max reach) is carved.
    pub fn carved(&self, x: i32, y: i32, z: i32, s: i32, m: Option<u8>, list: &[usize]) -> bool {
        if y < self.floor_y {
            return false;
        }
        for &i in list {
            let [cx, cy, cz] = self.list[i].center();
            let dx = 2 * (x - cx) + s;
            let dy = 2 * (y - cy) + s;
            let dz = 2 * (z - cz) + s;
            let q = (dx as i64 * dx as i64 + dy as i64 * dy as i64 + dz as i64 * dz as i64) as f64;
            let reach_r = match m {
                None => self.most[i],
                Some(mat) => self.reach[i][mat as usize],
            };
            let hit = if let Some(ref f) = self.forms[i] {
                q < self.outer[i] && in_form(f, dx, dy, dz, reach_r, rim_at(f, dx, dy, dz))
            } else {
                q < reach_r as f64
            };
            if hit {
                return true;
            }
        }
        false
    }

    pub fn validate_and_restore(&mut self, list: &[Crater], palette: &Palette) -> Result<(), SceneError> {
        if list.len() > 1_000_000 {
            return Err(SceneError::validation("craters: list exceeds 1,000,000 entries"));
        }
        for c in list {
            let s = c.as_slice();
            if !s[0..3]
                .iter()
                .all(|&v| v.is_finite() && v.fract() == 0.0 && v.abs() < (1i64 << 30) as f64)
                || !(s[3] > 0.0 && s[3] <= MAX_CRATER)
                || !(s[4] > 0.0 && s[4] < 1e6)
            {
                return Err(SceneError::validation("craters: invalid crater parameters"));
            }
        }
        self.list.clear();
        self.reach.clear();
        self.most.clear();
        self.outer.clear();
        self.inner.clear();
        self.forms.clear();
        self.boxes.clear();
        self.grid.clear();
        for c in list {
            self.add(c.clone(), palette);
        }
        Ok(())
    }
}

/// Half the largest doubled offset crater `c` may remove, in voxels (`reachOf`, phase 39.9).
pub fn reach_of(c: &Crater, palette: &Palette) -> f64 {
    let mut one = Craters::new(i32::MIN / 2);
    one.add(c.clone(), palette);
    one.outer[0].sqrt() * 0.5
}

/// Checksum of a brick's cells (`voxel-world.ts:brickSum`): negative `-1 - uniform` for uniform/empty bricks,
/// non-negative `u32` (as `i64`) for detailed bricks so uniform and detailed never collide.
pub fn brick_sum(cells: Option<&[u8; BRICK_CELLS]>, uniform: u8) -> i64 {
    let Some(b) = cells else {
        return -1 - uniform as i64;
    };
    let mut h = 0u32;
    for (i, chunk) in b.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        h = h.wrapping_add(w.wrapping_mul((i + 1) as u32));
    }
    h as i64
}

/// A crater's wall bricks of one terrain column carved on a worker thread (`craters.ts:CarveTask`).
#[derive(Debug, Clone)]
pub struct CarveTask {
    pub crater: Crater,
    pub floor_y: i32,
    pub base: [i32; 3],
    pub keys: Vec<BrickKey>,
    pub cells: Vec<u8>,
}

/// Worker-thread brick carve output (`craters.ts:CarveResult`).
#[derive(Debug, Clone)]
pub struct CarveResult {
    pub cells: Vec<u8>,
    pub n: Vec<i32>,
    pub mass: Vec<f64>,
    pub solid: Vec<i32>,
    /// Removed cells sampled 1 in 8 (`x, y, z, matter` in column-local voxel coords).
    pub listed: Vec<i32>,
    /// Removed cells adjacent to remaining matter inside their brick (`x, y, z`).
    pub seeds: Vec<i32>,
    /// Removed cells on a brick face with no adjacent solid inside their brick (cell index `0..4096`).
    pub faces: Vec<i32>,
    /// Offsets into `listed`, `seeds`, and `faces` (`3 * (m + 1)` entries).
    pub at: Vec<i32>,
}

/// Carve a batch of wall bricks for one crater (`craters.ts:carveBricks`).
pub fn carve_bricks(mut task: CarveTask, palette: &Palette) -> CarveResult {
    let m = task.keys.len();
    let mut density = [0.0f64; 256];
    for (i, mat) in palette.materials().iter().enumerate().take(256) {
        density[i] = mat.density;
    }
    let mut one = Craters::new(task.floor_y);
    one.add(task.crater, palette);
    let mut n = vec![0i32; m];
    let mut mass = vec![0.0f64; m];
    let mut solid = vec![0i32; m];
    let mut listed = Vec::new();
    let mut seeds = Vec::new();
    let mut faces = Vec::new();
    let mut at = vec![0i32; 3 * (m + 1)];
    let mut before = [0u8; BRICK_CELLS];
    let list = [0usize];

    for i in 0..m {
        at[3 * i] = listed.len() as i32;
        at[3 * i + 1] = seeds.len() as i32;
        at[3 * i + 2] = faces.len() as i32;
        let [bx, by, bz] = task.keys[i].coords();
        let x0 = (bx as i32) * 16;
        let y0 = (by as i32) * 16;
        let z0 = (bz as i32) * 16;
        let slice = &mut task.cells[i * BRICK_CELLS..(i + 1) * BRICK_CELLS];
        let cells: &mut [u8; BRICK_CELLS] = slice.try_into().expect("brick slice");
        before.copy_from_slice(cells);
        let k = one.carve(
            cells,
            [task.base[0] + x0, task.base[1] + y0, task.base[2] + z0],
            1,
            &list,
            [0, 16, 0, 16, 0, 16],
        );
        let mut s0 = 0i32;
        let mut ms = 0.0f64;
        let mut c = 0usize;
        for j in 0..BRICK_CELLS {
            let was = before[j];
            if was != 0 {
                s0 += 1;
            }
            if k == 0 || cells[j] == was {
                continue;
            }
            ms -= density[was as usize];
            let x = (j & 15) as i32;
            let y = ((j >> 4) & 15) as i32;
            let z = (j >> 8) as i32;
            if (c & 7) == 0 {
                listed.extend_from_slice(&[x0 + x, y0 + y, z0 + z, was as i32]);
            }
            c += 1;
            if (x > 0 && cells[j - 1] != 0)
                || (x < 15 && cells[j + 1] != 0)
                || (y > 0 && cells[j - 16] != 0)
                || (y < 15 && cells[j + 16] != 0)
                || (z > 0 && cells[j - 256] != 0)
                || (z < 15 && cells[j + 256] != 0)
            {
                seeds.extend_from_slice(&[x0 + x, y0 + y, z0 + z]);
            } else if x == 0 || x == 15 || y == 0 || y == 15 || z == 0 || z == 15 {
                faces.push(j as i32);
            }
        }
        n[i] = k as i32;
        mass[i] = ms;
        solid[i] = s0 - k as i32;
    }
    at[3 * m] = listed.len() as i32;
    at[3 * m + 1] = seeds.len() as i32;
    at[3 * m + 2] = faces.len() as i32;
    CarveResult { cells: task.cells, n, mass, solid, listed, seeds, faces, at }
}
