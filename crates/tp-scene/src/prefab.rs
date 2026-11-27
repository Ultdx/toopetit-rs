//! Geometric parts-list prefabs (`PartsPrefab`), matching `prefab.ts` bit-for-bit.
//!
//! Each prefab is an ordered list of primitive parts (`box`, `cylinder`, `cone`, `sphere`, `wedge`)
//! with optional `hollow`, `open` faces, `repeat`, `material`, and `carve`. Later parts override
//! earlier ones. Compiled into a fast `VoxelGenerator` implementing `classify` and `fill`.

use serde::{Deserialize, Serialize};
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, VoxelGenerator};

use crate::error::SceneError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartAxis {
    X,
    #[default]
    Y,
    Z,
}

impl PartAxis {
    #[inline]
    pub fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartShape {
    #[default]
    Box,
    Cylinder,
    Cone,
    Sphere,
    Wedge,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartRepeat {
    pub count: [i32; 3],
    pub step: [i32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Part {
    #[serde(default)]
    pub shape: Option<PartShape>,
    #[serde(default)]
    pub at: Option<[i32; 3]>,
    pub size: [i32; 3],
    #[serde(default)]
    pub axis: Option<PartAxis>,
    #[serde(default)]
    pub hollow: Option<i32>,
    #[serde(default)]
    pub open: Option<Vec<String>>,
    #[serde(default)]
    pub repeat: Option<PartRepeat>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub carve: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartsPrefab {
    #[serde(default)]
    pub size: Option<[i32; 3]>,
    pub parts: Vec<Part>,
}

fn part_bounds(part: &Part) -> ([i32; 3], [i32; 3]) {
    let at = part.at.unwrap_or([0, 0, 0]);
    let count = part.repeat.as_ref().map_or([1, 1, 1], |r| r.count);
    let step = part.repeat.as_ref().map_or([0, 0, 0], |r| r.step);
    let hi = [
        at[0] + (count[0] - 1) * step[0] + part.size[0],
        at[1] + (count[1] - 1) * step[1] + part.size[1],
        at[2] + (count[2] - 1) * step[2] + part.size[2],
    ];
    (at, hi)
}

/// Scale a parts prefab by `s` before compiling so edges remain one voxel sharp.
pub fn scale_prefab(prefab: &PartsPrefab, s: f64) -> PartsPrefab {
    if !s.is_finite() || s <= 0.0 || s == 1.0 {
        return prefab.clone();
    }
    let sv = |a: [i32; 3]| -> [i32; 3] {
        [
            (a[0] as f64 * s).round() as i32,
            (a[1] as f64 * s).round() as i32,
            (a[2] as f64 * s).round() as i32,
        ]
    };
    PartsPrefab {
        size: prefab.size.map(sv),
        parts: prefab
            .parts
            .iter()
            .map(|p| {
                let sz = sv(p.size);
                Part {
                    shape: p.shape,
                    at: p.at.map(sv),
                    size: [sz[0].max(1), sz[1].max(1), sz[2].max(1)],
                    axis: p.axis,
                    hollow: p
                        .hollow
                        .filter(|&h| h > 0)
                        .map(|h| ((h as f64 * s).round() as i32).max(1)),
                    open: p.open.clone(),
                    repeat: p.repeat.as_ref().map(|r| PartRepeat {
                        count: r.count,
                        step: sv(r.step),
                    }),
                    material: p.material.clone(),
                    carve: p.carve,
                }
            })
            .collect(),
    }
}

/// Compute the bounding size `[nx, ny, nz]` in voxels of a `PartsPrefab`.
pub fn prefab_size(prefab: &PartsPrefab) -> Result<[i32; 3], SceneError> {
    if let Some(size) = prefab.size {
        return Ok(size);
    }
    let mut hi = [1, 1, 1];
    for part in &prefab.parts {
        if part.carve.unwrap_or(false) {
            continue;
        }
        let (lo, top) = part_bounds(part);
        for a in 0..3 {
            hi[a] = hi[a].max(top[a]);
        }
        if lo.iter().any(|&v| v < 0) {
            return Err(SceneError::validation(
                "prefab part extends into negative coordinates",
            ));
        }
    }
    Ok(hi)
}

#[derive(Debug, Clone)]
struct CompiledPart {
    shape: PartShape,
    axis: Option<PartAxis>,
    at: [i32; 3],
    size: [i32; 3],
    count: [i32; 3],
    step: [i32; 3],
    lo: [i32; 3],
    hi: [i32; 3],
    inner: Option<([i32; 3], [i32; 3])>,
    value: u8,
    repeated: bool,
}

#[inline]
fn inside_shape(
    shape: PartShape,
    axis: Option<PartAxis>,
    q: [f64; 3],
    lo: [i32; 3],
    hi: [i32; 3],
) -> bool {
    let n0 = (q[0] - lo[0] as f64) / (hi[0] - lo[0]) as f64;
    let n1 = (q[1] - lo[1] as f64) / (hi[1] - lo[1]) as f64;
    let n2 = (q[2] - lo[2] as f64) / (hi[2] - lo[2]) as f64;
    if n0 < 0.0 || n1 < 0.0 || n2 < 0.0 || n0 >= 1.0 || n1 >= 1.0 || n2 >= 1.0 {
        return false;
    }
    if shape == PartShape::Box {
        return true;
    }
    let c0 = (n0 - 0.5) * 2.0;
    let c1 = (n1 - 0.5) * 2.0;
    let c2 = (n2 - 0.5) * 2.0;
    if shape == PartShape::Sphere {
        return c0 * c0 + c1 * c1 + c2 * c2 <= 1.0;
    }
    let a = axis
        .unwrap_or(if shape == PartShape::Wedge {
            PartAxis::Z
        } else {
            PartAxis::Y
        })
        .index();
    let c = [c0, c1, c2];
    match shape {
        PartShape::Cylinder => {
            let cb = c[(a + 1) % 3];
            let cd = c[(a + 2) % 3];
            cb * cb + cd * cd <= 1.0
        }
        PartShape::Cone => {
            let n_arr = [n0, n1, n2];
            let r = 1.0 - n_arr[a];
            let cb = c[(a + 1) % 3];
            let cd = c[(a + 2) % 3];
            cb * cb + cd * cd <= r * r
        }
        PartShape::Wedge => {
            let across = if a == 1 { 0 } else { 2 - a };
            n1 <= 1.0 - c[across].abs()
        }
        PartShape::Box | PartShape::Sphere => unreachable!(),
    }
}

#[inline]
fn overlaps_inner(p: &CompiledPart, lo: [i32; 3], hi: [i32; 3]) -> bool {
    let Some((ilo, ihi)) = p.inner else {
        return false;
    };
    for a in 0..3 {
        if hi[a] <= p.at[a] + ilo[a] || lo[a] >= p.at[a] + ihi[a] {
            return false;
        }
    }
    true
}

#[inline]
fn outside(p: &CompiledPart, lo: [i32; 3], hi: [i32; 3]) -> bool {
    if p.shape != PartShape::Wedge || p.repeated {
        return false;
    }
    let a = p.axis.unwrap_or(PartAxis::Z).index();
    let across = if a == 1 { 0 } else { 2 - a };
    let mut above0 = true;
    let mut above1 = true;
    for k in 0..8 {
        if !above0 && !above1 {
            break;
        }
        let y = (if (k & 2) != 0 { hi[1] } else { lo[1] } - p.at[1]) as f64;
        let w_coord = if across == 0 {
            if (k & 1) != 0 { hi[0] } else { lo[0] }
        } else if (k & 4) != 0 {
            hi[2]
        } else {
            lo[2]
        };
        let w = (w_coord - p.at[across]) as f64;
        let n1 = y / p.size[1] as f64;
        let c = (w / p.size[across] as f64 - 0.5) * 2.0;
        if n1 <= 1.0 - c {
            above0 = false;
        }
        if n1 <= 1.0 + c {
            above1 = false;
        }
    }
    above0 || above1
}

/// Compiled parts prefab implementing [`VoxelGenerator`] (thread-safe `Send + Sync`).
#[derive(Debug, Clone)]
pub struct CompiledPrefab {
    parts: Vec<CompiledPart>,
}

impl CompiledPrefab {
    #[inline]
    fn reaches(p: &CompiledPart, lo: [i32; 3], hi: [i32; 3]) -> bool {
        !(hi[0] <= p.lo[0]
            || hi[1] <= p.lo[1]
            || hi[2] <= p.lo[2]
            || lo[0] >= p.hi[0]
            || lo[1] >= p.hi[1]
            || lo[2] >= p.hi[2])
            && !outside(p, lo, hi)
    }
}

/// Compile a `PartsPrefab` with a material lookup closure.
pub fn compile_prefab<F>(prefab: &PartsPrefab, mut material: F) -> Result<CompiledPrefab, SceneError>
where
    F: FnMut(&str) -> Result<u8, SceneError>,
{
    let mut parts = Vec::with_capacity(prefab.parts.len());
    for part in &prefab.parts {
        let (lo, hi) = part_bounds(part);
        let t = part.hollow.unwrap_or(0);
        let open = part.open.as_deref().unwrap_or(&[]);
        let has_open = |tag: &str| open.iter().any(|s| s == tag);
        let inner = if t > 0 {
            let ilo = [
                if has_open("-x") { -1 } else { t },
                if has_open("-y") { -1 } else { t },
                if has_open("-z") { -1 } else { t },
            ];
            let ihi = [
                if has_open("+x") { part.size[0] + 1 } else { part.size[0] - t },
                if has_open("+y") { part.size[1] + 1 } else { part.size[1] - t },
                if has_open("+z") { part.size[2] + 1 } else { part.size[2] - t },
            ];
            Some((ilo, ihi))
        } else {
            None
        };
        let count = part.repeat.as_ref().map_or([1, 1, 1], |r| r.count);
        let step = part.repeat.as_ref().map_or([0, 0, 0], |r| r.step);
        let value = if part.carve.unwrap_or(false) {
            0
        } else {
            material(part.material.as_deref().unwrap_or(""))?
        };
        parts.push(CompiledPart {
            shape: part.shape.unwrap_or(PartShape::Box),
            axis: part.axis,
            at: part.at.unwrap_or([0, 0, 0]),
            size: part.size,
            count,
            step,
            lo,
            hi,
            inner,
            value,
            repeated: count.iter().any(|&n| n > 1),
        });
    }
    Ok(CompiledPrefab { parts })
}

impl VoxelGenerator for CompiledPrefab {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let mut m = 0u8;
        for p in &self.parts {
            if x < p.lo[0]
                || y < p.lo[1]
                || z < p.lo[2]
                || x >= p.hi[0]
                || y >= p.hi[1]
                || z >= p.hi[2]
            {
                continue;
            }
            let mut q = [
                x as f64 + 0.5 - p.at[0] as f64,
                y as f64 + 0.5 - p.at[1] as f64,
                z as f64 + 0.5 - p.at[2] as f64,
            ];
            if p.repeated {
                for a in 0..3 {
                    if p.count[a] > 1 {
                        let k = ((q[a] / p.step[a] as f64).floor() as i32).min(p.count[a] - 1);
                        q[a] -= (k * p.step[a]) as f64;
                    }
                }
            }
            if !inside_shape(p.shape, p.axis, q, [0, 0, 0], p.size) {
                continue;
            }
            if let Some((ilo, ihi)) = p.inner {
                if inside_shape(p.shape, p.axis, q, ilo, ihi) {
                    continue;
                }
            }
            m = p.value;
        }
        m
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let lo_a = [lo.x, lo.y, lo.z];
        let hi_a = [hi.x, hi.y, hi.z];
        let list: Vec<&CompiledPart> = self
            .parts
            .iter()
            .filter(|p| Self::reaches(p, lo_a, hi_a))
            .collect();
        if let Some(&last) = list.last() {
            if last.shape == PartShape::Box
                && !last.repeated
                && (0..3).all(|a| lo_a[a] >= last.lo[a] && hi_a[a] <= last.hi[a])
                && !(last.inner.is_some() && overlaps_inner(last, lo_a, hi_a))
            {
                return last.value as i16;
            }
        }
        for p in list {
            let Some((ilo, ihi)) = p.inner else {
                return -1;
            };
            if p.repeated {
                return -1;
            }
            for k in 0..8 {
                let q = [
                    if (k & 1) != 0 { hi_a[0] as f64 - 0.5 } else { lo_a[0] as f64 + 0.5 } - p.at[0] as f64,
                    if (k & 2) != 0 { hi_a[1] as f64 - 0.5 } else { lo_a[1] as f64 + 0.5 } - p.at[1] as f64,
                    if (k & 4) != 0 { hi_a[2] as f64 - 0.5 } else { lo_a[2] as f64 + 0.5 } - p.at[2] as f64,
                ];
                if !inside_shape(p.shape, p.axis, q, ilo, ihi) {
                    return -1;
                }
            }
        }
        0
    }

    fn fill(&self, lo: IVec3, hi: IVec3, out: &mut [u8; BRICK_CELLS]) -> u32 {
        let lo_a = [lo.x, lo.y, lo.z];
        let hi_a = [hi.x, hi.y, hi.z];
        for p in &self.parts {
            if !Self::reaches(p, lo_a, hi_a) {
                continue;
            }
            let x0 = lo_a[0].max(p.lo[0]);
            let x1 = hi_a[0].min(p.hi[0]);
            let y0 = lo_a[1].max(p.lo[1]);
            let y1 = hi_a[1].min(p.hi[1]);
            let z0 = lo_a[2].max(p.lo[2]);
            let z1 = hi_a[2].min(p.hi[2]);
            if p.shape == PartShape::Box && !p.repeated {
                let v = p.value;
                if let Some((ilo, ihi)) = p.inner {
                    let ix0 = (p.at[0] + ilo[0]) as f64 - 0.5;
                    let ix1 = (p.at[0] + ihi[0]) as f64 - 0.5;
                    let iy0 = (p.at[1] + ilo[1]) as f64 - 0.5;
                    let iy1 = (p.at[1] + ihi[1]) as f64 - 0.5;
                    let iz0 = (p.at[2] + ilo[2]) as f64 - 0.5;
                    let iz1 = (p.at[2] + ihi[2]) as f64 - 0.5;
                    for z in z0..z1 {
                        let zf = z as f64;
                        for y in y0..y1 {
                            let yf = y as f64;
                            let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                            let hollow_row = zf >= iz0 && zf < iz1 && yf >= iy0 && yf < iy1;
                            for x in x0..x1 {
                                let xf = x as f64;
                                if !(hollow_row && xf >= ix0 && xf < ix1) {
                                    out[(x & 15) as usize + row] = v;
                                }
                            }
                        }
                    }
                } else {
                    for z in z0..z1 {
                        for y in y0..y1 {
                            let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                            let start = (x0 & 15) as usize + row;
                            let len = (x1 - x0) as usize;
                            out[start..start + len].fill(v);
                        }
                    }
                }
                continue;
            }
            for z in z0..z1 {
                for y in y0..y1 {
                    let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                    for x in x0..x1 {
                        let mut q = [
                            x as f64 + 0.5 - p.at[0] as f64,
                            y as f64 + 0.5 - p.at[1] as f64,
                            z as f64 + 0.5 - p.at[2] as f64,
                        ];
                        if p.repeated {
                            for a in 0..3 {
                                if p.count[a] > 1 {
                                    let k = ((q[a] / p.step[a] as f64).floor() as i32)
                                        .min(p.count[a] - 1);
                                    q[a] -= (k * p.step[a]) as f64;
                                }
                            }
                        }
                        if !inside_shape(p.shape, p.axis, q, [0, 0, 0], p.size) {
                            continue;
                        }
                        if let Some((ilo, ihi)) = p.inner {
                            if inside_shape(p.shape, p.axis, q, ilo, ihi) {
                                continue;
                            }
                        }
                        out[(x & 15) as usize + row] = p.value;
                    }
                }
            }
        }
        out.iter().filter(|&&b| b != 0).count() as u32
    }
}
