//! Core math, deterministic PRNGs, and noise functions with bit-level parity
//! against the TypeScript reference engine (`test-voxel-engine`).
//!
//! Precision convention:
//! - World coordinates, camera eye, and terrain bounds use `DVec3` (`f64`).
//! - Local physics and camera-relative GPU coordinates use `Vec3` / `Quat` (`f32`).

pub use glam::{DQuat, DVec3, IVec2, IVec3, Mat3, Mat4, Quat, UVec3, Vec2, Vec3, Vec4};

/// Deterministic Mulberry32 PRNG matching `src/engine/math.ts:random`.
#[derive(Clone, Debug)]
pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    #[inline]
    pub fn new(seed: i32) -> Self {
        Self { state: seed as u32 }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t));
        ((t ^ (t >> 14)) as f64) / 4_294_967_296.0
    }
}

/// First draw of `Mulberry32`, matching `src/engine/math.ts:firstRandom`.
#[inline]
pub fn first_random(seed: i32) -> f64 {
    let s = (seed as u32).wrapping_add(0x6d2b_79f5);
    let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t));
    ((t ^ (t >> 14)) as f64) / 4_294_967_296.0
}

/// Deterministic Xorshift32 PRNG matching `StepContext.random` in `step-rules.ts`.
#[derive(Clone, Debug)]
pub struct Xorshift32 {
    state: u32,
}

impl Xorshift32 {
    #[inline]
    pub fn new(world_seed: i32) -> Self {
        let s = (world_seed as u32) ^ 0x9e37_79b9;
        Self {
            state: if s == 0 { 1 } else { s },
        }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        (x as f64) / 4_294_967_296.0
    }
}

/// 2D integer lattice hash in `[0, 1)`, bit-exact with `procedural.ts:valueNoise` / `structureHash`.
#[inline]
pub fn hash2_f64(x: i32, z: i32, seed: i32) -> f64 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(z.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_147_483_647));
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    let u = (h as u32) ^ ((h as u32) >> 16);
    (u as f64) / 4_294_967_296.0
}

/// Smooth 2D value noise in `[0, 1]`, matching `procedural.ts:valueNoise`.
#[derive(Clone, Copy, Debug)]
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
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sz = fz * fz * (3.0 - 2.0 * fz);
        let h00 = hash2_f64(x0, z0, self.seed);
        let h10 = hash2_f64(x0.wrapping_add(1), z0, self.seed);
        let h01 = hash2_f64(x0, z0.wrapping_add(1), self.seed);
        let h11 = hash2_f64(x0.wrapping_add(1), z0.wrapping_add(1), self.seed);
        let a = h00 + (h10 - h00) * sx;
        let b = h01 + (h11 - h01) * sx;
        a + (b - a) * sz
    }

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
        let u = fx * fx * (3.0 - 2.0 * fx);
        let v = fy * fy * (3.0 - 2.0 * fy);
        let w = fz * fz * (3.0 - 2.0 * fz);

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry_first_random_matches() {
        for seed in [-100, 0, 1, 21, 77, 123456] {
            let mut rng = Mulberry32::new(seed);
            assert_eq!(rng.next_f64(), first_random(seed));
        }
    }

    #[test]
    fn gradient_noise_bounded_and_deterministic() {
        let g1 = GradientNoise3::new(322);
        let g2 = GradientNoise3::new(322);
        for i in -10..10 {
            let v1 = g1.sample(i as f64 * 0.37, i as f64 * -0.19, i as f64 * 0.71);
            let v2 = g2.sample(i as f64 * 0.37, i as f64 * -0.19, i as f64 * 0.71);
            assert_eq!(v1, v2);
            assert!(v1.abs() <= 1.1);
        }
    }
}
