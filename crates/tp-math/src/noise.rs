//! Deterministic 2D/3D value and gradient noise functions matching `test-voxel-engine`.

use crate::rng::{Mulberry32, hash2_f64, hash3_f64};

/// Maximum gradient slope per lattice unit and axis for `GradientNoise3`.
pub const GRADIENT_SLOPE: f64 = 3.0;
/// Conservative upper bound on `|GradientNoise3::sample|` used for early cave pruning.
pub const NOISE_BOUND: f64 = 1.1;

/// Cubic Hermite smoothstep `3t² - 2t³` for `t` in `[0, 1]`.
#[inline]
pub fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Single-precision cubic Hermite smoothstep `3t² - 2t³` for `t` in `[0, 1]`.
#[inline]
pub fn smoothstep_f32(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Smooth 2D value noise in `[0, 1]`, matching `procedural.ts:valueNoise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueNoise2 {
    pub seed: i32,
}

impl ValueNoise2 {
    #[inline]
    pub const fn new(seed: i32) -> Self {
        Self { seed }
    }

    #[inline]
    pub fn sample(&self, x: f64, z: f64) -> f64 {
        let x0 = x.floor() as i32;
        let z0 = z.floor() as i32;
        let fx = x - (x0 as f64);
        let fz = z - (z0 as f64);
        let sx = smoothstep(fx);
        let sz = smoothstep(fz);
        let h00 = hash2_f64(x0, z0, self.seed);
        let h10 = hash2_f64(x0.wrapping_add(1), z0, self.seed);
        let h01 = hash2_f64(x0, z0.wrapping_add(1), self.seed);
        let h11 = hash2_f64(x0.wrapping_add(1), z0.wrapping_add(1), self.seed);
        let a = h00 + (h10 - h00) * sx;
        let b = h01 + (h11 - h01) * sx;
        a + (b - a) * sz
    }

    /// Upper bound over `[x0, x1] × [z0, z1]`: interpolation never exceeds lattice corner maxima.
    #[inline]
    pub fn max_over(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> f64 {
        let ix0 = x0.floor() as i32;
        let iz0 = z0.floor() as i32;
        let ix1 = (x1.floor() as i32) + 1;
        let iz1 = (z1.floor() as i32) + 1;
        let mut m = 0.0_f64;
        for z in iz0..=iz1 {
            for x in ix0..=ix1 {
                m = m.max(hash2_f64(x, z, self.seed));
            }
        }
        m
    }
}

/// Smooth 3D value noise in `[0, 1]` on an integer lattice, matching `procedural.ts:valueNoise3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueNoise3 {
    pub seed: i32,
}

impl ValueNoise3 {
    #[inline]
    pub const fn new(seed: i32) -> Self {
        Self { seed }
    }

    /// Bilinear value on lattice line `x = i` at `(y0 + frac_y, z0 + frac_z)` where `sy`/`sz`
    /// are precomputed `smoothstep(frac_y)` and `smoothstep(frac_z)`.
    /// Used for row-wise evaluation along `x` with identical arithmetic to `sample`.
    #[inline]
    pub fn column(&self, i: i32, y0: i32, z0: i32, sy: f64, sz: f64) -> f64 {
        let h00 = hash3_f64(i, y0, z0, self.seed);
        let h10 = hash3_f64(i, y0.wrapping_add(1), z0, self.seed);
        let h01 = hash3_f64(i, y0, z0.wrapping_add(1), self.seed);
        let h11 = hash3_f64(i, y0.wrapping_add(1), z0.wrapping_add(1), self.seed);
        let a = h00 + (h10 - h00) * sy;
        let b = h01 + (h11 - h01) * sy;
        a + (b - a) * sz
    }

    #[inline]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let z0 = z.floor() as i32;
        let sy = smoothstep(y - (y0 as f64));
        let sz = smoothstep(z - (z0 as f64));
        let a = self.column(x0, y0, z0, sy, sz);
        let b = self.column(x0.wrapping_add(1), y0, z0, sy, sz);
        a + (b - a) * smoothstep(x - (x0 as f64))
    }
}

/// 3D improved Perlin gradient noise in ~`[-1, 1]`, bit-exact with `procedural.ts:gradientNoise3`.
#[derive(Clone, Debug)]
pub struct GradientNoise3 {
    perm: [u8; 512],
}

const GX: [f64; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GY: [f64; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GZ: [f64; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

impl GradientNoise3 {
    pub fn new(seed: i32) -> Self {
        let mut perm = [0u8; 512];
        let mut rng = Mulberry32::new(seed.wrapping_mul(7919).wrapping_add(17));
        for i in 0..256 {
            perm[i] = i as u8;
        }
        for i in (1..256).rev() {
            let j = (rng.next_f64() * ((i + 1) as f64)).floor() as usize;
            perm.swap(i, j);
        }
        for i in 0..256 {
            perm[i + 256] = perm[i];
        }
        Self { perm }
    }

    #[inline]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let xf = x.floor();
        let yf = y.floor();
        let zf = z.floor();
        let fx = x - xf;
        let fy = y - yf;
        let fz = z - zf;
        let xi = (xf as i32 & 255) as usize;
        let yi = (yf as i32 & 255) as usize;
        let zi = (zf as i32 & 255) as usize;
        let u = smoothstep(fx);
        let v = smoothstep(fy);
        let w = smoothstep(fz);

        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;

        let h000 = (p[aa] & 15) as usize;
        let g000 = GX[h000] * fx + GY[h000] * fy + GZ[h000] * fz;
        let h100 = (p[ba] & 15) as usize;
        let g100 = GX[h100] * (fx - 1.0) + GY[h100] * fy + GZ[h100] * fz;
        let h010 = (p[ab] & 15) as usize;
        let g010 = GX[h010] * fx + GY[h010] * (fy - 1.0) + GZ[h010] * fz;
        let h110 = (p[bb] & 15) as usize;
        let g110 = GX[h110] * (fx - 1.0) + GY[h110] * (fy - 1.0) + GZ[h110] * fz;
        let h001 = (p[aa + 1] & 15) as usize;
        let g001 = GX[h001] * fx + GY[h001] * fy + GZ[h001] * (fz - 1.0);
        let h101 = (p[ba + 1] & 15) as usize;
        let g101 = GX[h101] * (fx - 1.0) + GY[h101] * fy + GZ[h101] * (fz - 1.0);
        let h011 = (p[ab + 1] & 15) as usize;
        let g011 = GX[h011] * fx + GY[h011] * (fy - 1.0) + GZ[h011] * (fz - 1.0);
        let h111 = (p[bb + 1] & 15) as usize;
        let g111 = GX[h111] * (fx - 1.0) + GY[h111] * (fy - 1.0) + GZ[h111] * (fz - 1.0);

        let a0 = g000 + (g100 - g000) * u;
        let a1 = g010 + (g110 - g010) * u;
        let a2 = g001 + (g101 - g001) * u;
        let a3 = g011 + (g111 - g011) * u;
        let b0 = a0 + (a1 - a0) * v;
        let b1 = a2 + (a3 - a2) * v;
        b0 + (b1 - b0) * w
    }

    /// Multi-octave FBM matching `fields.ts:compileField` (`noise` op).
    #[inline]
    pub fn fbm(&self, x: f64, y: f64, z: f64, scale: f64, octaves: u32, amplitude: f64) -> f64 {
        let mut norm = 0.0_f64;
        let mut w = 1.0_f64;
        let mut k = 1.0 / scale;
        let mut v = 0.0_f64;
        for o in 0..octaves {
            let of = o as f64;
            let s = self
                .sample(x * k + 17.3 * of, y * k + 31.7 * of, z * k + 7.1 * of)
                .clamp(-1.0, 1.0);
            v += w * s;
            norm += w;
            w *= 0.5;
            k *= 2.0;
        }
        if norm > 0.0 { (amplitude * v) / norm } else { 0.0 }
    }
}
