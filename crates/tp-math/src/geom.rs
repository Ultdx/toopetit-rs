//! Geometry primitives, ray-box intersection, transformed bounds,
//! segment-to-square distance, Kahan hypot, and coarse `CellGrid`.

use glam::{DQuat, DVec3, IVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Overflow/underflow-safe 2D Euclidean norm with Kahan summation,
/// matching `src/engine/math.ts:hypot2` (and IEEE `Math.hypot`).
#[inline]
pub fn hypot2(a: f64, b: f64) -> f64 {
    let x = a.abs();
    let y = b.abs();
    if x.is_infinite() || y.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let max = if x > y { x } else { y };
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut c = 0.0;
    let n = x / max;
    let s = n * n - c;
    let p = sum + s;
    c = p - sum - s;
    sum = p;
    let n = y / max;
    let s = n * n - c;
    let p = sum + s;
    p.sqrt() * max
}

/// Overflow/underflow-safe 3D Euclidean norm with Kahan summation,
/// matching `src/engine/math.ts:hypot3` (and IEEE `Math.hypot`).
#[inline]
pub fn hypot3(a: f64, b: f64, d: f64) -> f64 {
    let x = a.abs();
    let y = b.abs();
    let z = d.abs();
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() || z.is_nan() {
        return f64::NAN;
    }
    let mut max = if x > y { x } else { y };
    if z > max {
        max = z;
    }
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut c = 0.0;
    for v in [x, y, z] {
        let n = v / max;
        let s = n * n - c;
        let p = sum + s;
        c = p - sum - s;
        sum = p;
    }
    sum.sqrt() * max
}

/// Double-precision axis-aligned bounding box `[min, max)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: DVec3::splat(f64::INFINITY),
        max: DVec3::splat(f64::NEG_INFINITY),
    };

    #[inline]
    pub const fn new(min: DVec3, max: DVec3) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min.x >= self.max.x || self.min.y >= self.max.y || self.min.z >= self.max.z
    }

    #[inline]
    pub fn size(&self) -> DVec3 {
        self.max - self.min
    }

    #[inline]
    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn contains_point(&self, p: DVec3) -> bool {
        p.x >= self.min.x
            && p.x < self.max.x
            && p.y >= self.min.y
            && p.y < self.max.y
            && p.z >= self.min.z
            && p.z < self.max.z
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }

    #[inline]
    pub fn expand_point(&mut self, p: DVec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    pub fn ray_intersect(&self, ro: DVec3, rd: DVec3) -> Option<(f64, f64)> {
        ray_box(ro, rd, self.min, self.max)
    }

    #[inline]
    pub fn transformed(&self, pos: DVec3, rot: DQuat) -> Self {
        transformed_bounds(self.min, self.max, pos, rot)
    }
}

/// Single-precision axis-aligned bounding box `[min, max)` for local physics & GPU culling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AabbF32 {
    pub min: Vec3,
    pub max: Vec3,
}

impl AabbF32 {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }

    #[inline]
    pub fn ray_intersect(&self, ro: Vec3, rd: Vec3) -> Option<(f32, f32)> {
        ray_box_f32(ro, rd, self.min, self.max)
    }

    #[inline]
    pub fn transformed(&self, pos: Vec3, rot: Quat) -> Self {
        transformed_bounds_f32(self.min, self.max, pos, rot)
    }
}

/// Entry and exit distances `(near, far)` of ray `ro + t * rd` in box `[lo, hi]`,
/// clamped to `t >= 0`, matching `src/engine/math.ts:rayBox`.
#[inline]
pub fn ray_box(ro: DVec3, rd: DVec3, lo: DVec3, hi: DVec3) -> Option<(f64, f64)> {
    let mut near = 0.0_f64;
    let mut far = f64::INFINITY;
    let ro_a = ro.to_array();
    let rd_a = rd.to_array();
    let lo_a = lo.to_array();
    let hi_a = hi.to_array();
    for a in 0..3 {
        if rd_a[a].abs() < 1e-9 {
            if ro_a[a] < lo_a[a] || ro_a[a] > hi_a[a] {
                return None;
            }
            continue;
        }
        let mut t1 = (lo_a[a] - ro_a[a]) / rd_a[a];
        let mut t2 = (hi_a[a] - ro_a[a]) / rd_a[a];
        if t1 > t2 {
            core::mem::swap(&mut t1, &mut t2);
        }
        if t1 > near {
            near = t1;
        }
        if t2 < far {
            far = t2;
        }
        if near > far {
            return None;
        }
    }
    Some((near, far))
}

/// Single-precision variant of [`ray_box`].
#[inline]
pub fn ray_box_f32(ro: Vec3, rd: Vec3, lo: Vec3, hi: Vec3) -> Option<(f32, f32)> {
    let mut near = 0.0_f32;
    let mut far = f32::INFINITY;
    let ro_a = ro.to_array();
    let rd_a = rd.to_array();
    let lo_a = lo.to_array();
    let hi_a = hi.to_array();
    for a in 0..3 {
        if rd_a[a].abs() < 1e-7 {
            if ro_a[a] < lo_a[a] || ro_a[a] > hi_a[a] {
                return None;
            }
            continue;
        }
        let mut t1 = (lo_a[a] - ro_a[a]) / rd_a[a];
        let mut t2 = (hi_a[a] - ro_a[a]) / rd_a[a];
        if t1 > t2 {
            core::mem::swap(&mut t1, &mut t2);
        }
        if t1 > near {
            near = t1;
        }
        if t2 < far {
            far = t2;
        }
        if near > far {
            return None;
        }
    }
    Some((near, far))
}

/// World AABB of local box `[lo, hi]` rotated by quaternion `q` and translated by `pos`,
/// using the exact quaternion rotation arithmetic of `src/engine/math.ts:transformedBounds`.
#[inline]
pub fn transformed_bounds(lo: DVec3, hi: DVec3, pos: DVec3, q: DQuat) -> Aabb {
    let qx = q.x;
    let qy = q.y;
    let qz = q.z;
    let qw = q.w;
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for c in 0..8 {
        let x = if (c & 1) != 0 { hi.x } else { lo.x };
        let y = if (c & 2) != 0 { hi.y } else { lo.y };
        let z = if (c & 4) != 0 { hi.z } else { lo.z };
        let tx = 2.0 * (qy * z - qz * y);
        let ty = 2.0 * (qz * x - qx * z);
        let tz = 2.0 * (qx * y - qy * x);
        let p = DVec3::new(
            pos.x + (x + qw * tx + qy * tz - qz * ty),
            pos.y + (y + qw * ty + qz * tx - qx * tz),
            pos.z + (z + qw * tz + qx * ty - qy * tx),
        );
        min = min.min(p);
        max = max.max(p);
    }
    Aabb { min, max }
}

/// Single-precision variant of [`transformed_bounds`].
#[inline]
pub fn transformed_bounds_f32(lo: Vec3, hi: Vec3, pos: Vec3, q: Quat) -> AabbF32 {
    let qx = q.x;
    let qy = q.y;
    let qz = q.z;
    let qw = q.w;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for c in 0..8 {
        let x = if (c & 1) != 0 { hi.x } else { lo.x };
        let y = if (c & 2) != 0 { hi.y } else { lo.y };
        let z = if (c & 4) != 0 { hi.z } else { lo.z };
        let tx = 2.0 * (qy * z - qz * y);
        let ty = 2.0 * (qz * x - qx * z);
        let tz = 2.0 * (qx * y - qy * x);
        let p = Vec3::new(
            pos.x + (x + qw * tx + qy * tz - qz * ty),
            pos.y + (y + qw * ty + qz * tx - qx * tz),
            pos.z + (z + qw * tz + qx * ty - qy * tx),
        );
        min = min.min(p);
        max = max.max(p);
    }
    AabbF32 { min, max }
}

/// Yaw rotation quaternion around +Y (radians).
#[inline]
pub fn yaw_quat(yaw: f32) -> Quat {
    Quat::from_rotation_y(yaw)
}

/// Double-precision yaw rotation quaternion around +Y (degrees, the oracle's `yawQuaternion`).
#[inline]
pub fn yaw_dquat(degrees: f64) -> DQuat {
    // (`yawQuaternion`: degrees, as every caller gives it, the scene's `yaw` and a scattered instance's; read as radians, a tree drawn
    // at 293.5° stood at 256°, and its corner, placed from the rotated half of its footprint, 12 cm away)
    let h = (degrees * std::f64::consts::PI) / 360.0;
    DQuat::from_xyzw(0.0, crate::js_sin(h), 0.0, crate::js_cos(h))
}

#[inline]
fn point_to_square(x: f64, z: f64, x0: f64, z0: f64, x1: f64, z1: f64) -> f64 {
    hypot2((x0 - x).max(0.0).max(x - x1), (z0 - z).max(0.0).max(z - z1))
}

#[inline]
fn point_to_segment(x: f64, z: f64, ax: f64, az: f64, dx: f64, dz: f64, len: f64) -> f64 {
    let t = if len > 0.0 {
        (((x - ax) * dx + (z - az) * dz) / len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    hypot2(ax + t * dx - x, az + t * dz - z)
}

/// 2D distance from segment `[a, b]` to axis-aligned square `[x0, x1] × [z0, z1]`
/// (0 when intersecting), matching `terrain.ts:segmentToSquare`.
#[inline]
pub fn segment_to_square(
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
) -> f64 {
    let dx = bx - ax;
    let dz = bz - az;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let mut meets = true;
    for k in 0..4 {
        let (p, q) = match k {
            0 => (-dx, ax - x0),
            1 => (dx, x1 - ax),
            2 => (-dz, az - z0),
            _ => (dz, z1 - az),
        };
        if p == 0.0 {
            if q < 0.0 {
                meets = false;
                break;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
        if t0 > t1 {
            meets = false;
            break;
        }
    }
    if meets {
        return 0.0;
    }
    let len = dx * dx + dz * dz;
    point_to_square(ax, az, x0, z0, x1, z1)
        .min(point_to_square(bx, bz, x0, z0, x1, z1))
        .min(point_to_segment(x0, z0, ax, az, dx, dz, len))
        .min(point_to_segment(x1, z0, ax, az, dx, dz, len))
        .min(point_to_segment(x0, z1, ax, az, dx, dz, len))
        .min(point_to_segment(x1, z1, ax, az, dx, dz, len))
}

/// Returns whether `segment_to_square(...) <= r`, matching `terrain.ts:segmentWithin`.
#[inline]
pub fn segment_within(
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    r: f64,
) -> bool {
    let dx = bx - ax;
    let dz = bz - az;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let mut meets = true;
    for k in 0..4 {
        let (p, q) = match k {
            0 => (-dx, ax - x0),
            1 => (dx, x1 - ax),
            2 => (-dz, az - z0),
            _ => (dz, z1 - az),
        };
        if p == 0.0 {
            if q < 0.0 {
                meets = false;
                break;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
        if t0 > t1 {
            meets = false;
            break;
        }
    }
    if meets {
        return 0.0 <= r;
    }
    let len = dx * dx + dz * dz;
    if point_to_square(ax, az, x0, z0, x1, z1) <= r {
        return true;
    }
    if point_to_square(bx, bz, x0, z0, x1, z1) <= r {
        return true;
    }
    for c in 0..4 {
        let x = if (c & 1) != 0 { x1 } else { x0 };
        let z = if (c & 2) != 0 { z1 } else { z0 };
        if point_to_segment(x, z, ax, az, dx, dz, len) <= r {
            return true;
        }
    }
    false
}

/// Coarse 3D occupancy grid over an inclusive integer box `[lo, hi]`,
/// matching `src/engine/math.ts:CellGrid` (flat `Vec<u8>`, no hashing).
#[derive(Clone, Debug)]
pub struct CellGrid {
    pub lo: IVec3,
    pub dims: IVec3,
    pub data: Vec<u8>,
}

impl CellGrid {
    pub fn new(lo: IVec3, hi: IVec3) -> Self {
        let dims = (hi - lo + IVec3::ONE).max(IVec3::ZERO);
        let len = (dims.x as usize) * (dims.y as usize) * (dims.z as usize);
        Self {
            lo,
            dims,
            data: vec![0u8; len],
        }
    }

    pub fn clear(&mut self) {
        self.data.fill(0);
    }

    /// Mark every cell in inclusive box `[lo, hi]` clamped to the grid.
    pub fn mark(&mut self, lo: IVec3, hi: IVec3) {
        self.mark_cells(lo.x, lo.y, lo.z, hi.x, hi.y, hi.z);
    }

    /// Scalar version of [`mark`](Self::mark) avoiding vector construction.
    pub fn mark_cells(&mut self, ax: i32, ay: i32, az: i32, bx: i32, by: i32, bz: i32) {
        let x0 = (ax - self.lo.x).max(0);
        let y0 = (ay - self.lo.y).max(0);
        let z0 = (az - self.lo.z).max(0);
        let x1 = (bx - self.lo.x).min(self.dims.x - 1);
        let y1 = (by - self.lo.y).min(self.dims.y - 1);
        let z1 = (bz - self.lo.z).min(self.dims.z - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        let nx = self.dims.x as usize;
        let ny = self.dims.y as usize;
        for z in z0..=z1 {
            for y in y0..=y1 {
                let row = nx * (y as usize + ny * (z as usize));
                self.data[row + x0 as usize..=row + x1 as usize].fill(1);
            }
        }
    }

    /// Returns whether any cell in inclusive box `[lo, hi]` is marked.
    #[inline]
    pub fn any(&self, lo: IVec3, hi: IVec3) -> bool {
        self.any_cells(lo.x, lo.y, lo.z, hi.x, hi.y, hi.z)
    }

    /// Scalar version of [`any`](Self::any), matching `math.ts:CellGrid.anyCells`.
    #[inline]
    pub fn any_cells(&self, ax: i32, ay: i32, az: i32, bx: i32, by: i32, bz: i32) -> bool {
        let x0 = (ax - self.lo.x).max(0);
        let y0 = (ay - self.lo.y).max(0);
        let z0 = (az - self.lo.z).max(0);
        let x1 = (bx - self.lo.x).min(self.dims.x - 1);
        let y1 = (by - self.lo.y).min(self.dims.y - 1);
        let z1 = (bz - self.lo.z).min(self.dims.z - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return false;
        }
        let nx = self.dims.x as usize;
        let ny = self.dims.y as usize;
        for z in z0..=z1 {
            for y in y0..=y1 {
                let row = nx * (y as usize + ny * (z as usize));
                for x in x0..=x1 {
                    if self.data[row + x as usize] != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}
