//! Phase 0.2 — Native Rust `column-bench` PoC with exact bit-for-bit parity
//! against `test-voxel-engine` (`dunes` and `monde` scenes, including 3D quadratic
//! B-spline caves, 32³/16³/8³ lattice pruning, and separable B-spline passes).

use std::process::ExitCode;
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use tp_math::{GradientNoise3, IVec3, ValueNoise2, hash2_f64};
use tp_voxel::{BRICK, Brick, BrickKey, CHUNK, SparseVolume, encode_brick_rle};

use crate::flag_value;

// Material indices matching `src/engine/voxel/materials.ts`.
const MAT_SOIL: u8 = 15;
const MAT_SAND: u8 = 18;
const MAT_STONE: u8 = 19;
const MAT_GRASS: u8 = 21;
const MAT_LIMESTONE: u8 = 22;

const CAVE_STEP: usize = 8;
const FIELD_MARGIN: f64 = 1e-9;

#[derive(Clone)]
struct PyramidParams {
    x: f64,
    z: f64,
    base: f64,
    height: f64,
    top: f64,
    step: f64,
    y: f64,
    seed: i32,
    material: u8,
}

#[derive(Clone)]
struct CaveSpec {
    roof: f64,
    depth: f64,
    fade: f64,
    ch_scale: f64,
    ch_threshold: f64,
    ch_flatten: f64,
    tu_scale: f64,
    tu_width: f64,
    tu_flatten: f64,
    en_scale: f64,
    en_threshold: f64,
    en_ramp: f64,
}

#[derive(Clone)]
struct TerrainSpec {
    name: &'static str,
    seed: i32,
    base: f64,
    amplitude: f64,
    wavelength: f64,
    cos_d: f64,
    sin_d: f64,
    warp: f64,
    roughness: f64,
    octaves: usize,
    lee: f64,
    phase: f64,
    ripples: f64,
    ripple_length: f64,
    mountains: f64,
    mountain_scale: f64,
    mountain_octaves: usize,
    surface: u8,
    soil: u8,
    soil_depth: f64,
    under: u8,
    surface_depth: f64,
    steep_slope: Option<(f64, u8)>,
    pyramid: Option<PyramidParams>,
    caves: Option<CaveSpec>,
    origin_x: f64,
    origin_z: f64,
    block_depth: i32,
    block_headroom: i32,
    block_below: i32,
}

impl TerrainSpec {
    fn dunes() -> Self {
        let dir: f64 = 0.6;
        Self {
            name: "dunes",
            seed: 77,
            base: 100.0,
            amplitude: 160.0,
            wavelength: 2500.0,
            cos_d: dir.cos(),
            sin_d: dir.sin(),
            warp: 1.5,
            roughness: 6.0,
            octaves: 4,
            lee: 0.1,
            phase: 0.8,
            ripples: 1.5,
            ripple_length: 12.0,
            mountains: 0.0,
            mountain_scale: 1600.0,
            mountain_octaves: 4,
            surface: MAT_SAND,
            soil: 0,
            soil_depth: 6.0,
            under: MAT_SAND,
            surface_depth: 6.0,
            steep_slope: None,
            pyramid: Some(PyramidParams {
                x: -2840.0,
                z: 26160.0,
                base: 23030.0,
                height: 14660.0,
                top: 13850.0,
                step: 70.0,
                y: 100.0,
                seed: 2560,
                material: MAT_LIMESTONE,
            }),
            caves: None,
            origin_x: -1.6,
            origin_z: -1.6,
            block_depth: 128,
            block_headroom: 64,
            block_below: 0,
        }
    }

    fn monde() -> Self {
        let dir: f64 = 0.3;
        Self {
            name: "monde",
            seed: 21,
            base: 600.0,
            amplitude: 400.0,
            wavelength: 3000.0,
            cos_d: dir.cos(),
            sin_d: dir.sin(),
            warp: 0.0,
            roughness: 6.0,
            octaves: 4,
            lee: 0.0,
            phase: 0.0,
            ripples: 0.0,
            ripple_length: 12.0,
            mountains: 500.0,
            mountain_scale: 5000.0,
            mountain_octaves: 4,
            surface: MAT_GRASS,
            soil: MAT_SOIL,
            soil_depth: 45.0,
            under: MAT_STONE,
            surface_depth: 5.0,
            steep_slope: Some((1.2, MAT_STONE)),
            pyramid: None,
            caves: Some(CaveSpec {
                roof: 150.0,
                depth: 500.0,
                fade: 150.0_f64.min(500.0 / 3.0),
                ch_scale: 2400.0,
                ch_threshold: 0.42,
                ch_flatten: 0.6,
                tu_scale: 1500.0,
                tu_width: 0.075,
                tu_flatten: 0.75,
                en_scale: 2400.0,
                en_threshold: 0.6,
                en_ramp: 0.12,
            }),
            origin_x: 0.0,
            origin_z: 0.0,
            block_depth: 128,
            block_headroom: 64,
            block_below: 4096,
        }
    }
}

/// Shared immutable noise tables (thread-safe across rayon workers).
struct TerrainNoises {
    spec: TerrainSpec,
    noise: ValueNoise2,
    ridges: ValueNoise2,
    bends: ValueNoise2,
    cave_nc: [GradientNoise3; 4],
    cave_na: GradientNoise3,
    cave_nb: GradientNoise3,
    cave_nwig: GradientNoise3,
    cave_nw: GradientNoise3,
    cave_ne: ValueNoise2,
    spline8: [[f64; 3]; CAVE_STEP],
    cave_weights: Box<[[f64; 27]; CAVE_STEP * CAVE_STEP * CAVE_STEP]>,
}

impl TerrainNoises {
    fn new(spec: TerrainSpec) -> Self {
        let seed = spec.seed;
        let mut spline8 = [[0.0; 3]; CAVE_STEP];
        for u in 0..CAVE_STEP {
            let t = (u as f64) / (CAVE_STEP as f64);
            spline8[u] = [0.5 * (1.0 - t) * (1.0 - t), 0.5 + t * (1.0 - t), 0.5 * t * t];
        }
        let mut cave_weights = Box::new([[0.0; 27]; CAVE_STEP * CAVE_STEP * CAVE_STEP]);
        for v in 0..(CAVE_STEP * CAVE_STEP * CAVE_STEP) {
            let a = spline8[v % CAVE_STEP];
            let b = spline8[(v / CAVE_STEP) % CAVE_STEP];
            let c = spline8[v / (CAVE_STEP * CAVE_STEP)];
            for n in 0..27 {
                cave_weights[v][n] = a[n % 3] * b[(n / 3) % 3] * c[n / 9];
            }
        }
        Self {
            noise: ValueNoise2::new(seed),
            ridges: ValueNoise2::new(seed + 101),
            bends: ValueNoise2::new(seed + 202),
            cave_nc: [
                GradientNoise3::new(seed + 301),
                GradientNoise3::new(seed + 311),
                GradientNoise3::new(seed + 321),
                GradientNoise3::new(seed + 331),
            ],
            cave_na: GradientNoise3::new(seed + 302),
            cave_nb: GradientNoise3::new(seed + 303),
            cave_nwig: GradientNoise3::new(seed + 307),
            cave_nw: GradientNoise3::new(seed + 306),
            cave_ne: ValueNoise2::new(seed + 304),
            spline8,
            cave_weights,
            spec,
        }
    }

    #[inline]
    fn pyramid_at(&self, wx: f64, wz: f64) -> f64 {
        let Some(ref q) = self.spec.pyramid else {
            return f64::NEG_INFINITY;
        };
        let d = (wx - q.x).abs().max((wz - q.z).abs());
        let half = q.base * 0.5;
        if d >= half {
            return f64::NEG_INFINITY;
        }
        let mut c = ((q.height * (1.0 - d / half)) / q.step).floor() as i32;
        if c > 0
            && hash2_f64(
                (wx / 130.0).floor() as i32 + 7919 * c,
                (wz / 130.0).floor() as i32,
                q.seed,
            ) < 0.12
        {
            c -= 1;
        }
        q.y + q.top.min((c as f64) * q.step)
    }

    #[inline]
    fn relief_at(&self, wx: f64, wz: f64) -> f64 {
        let s = &self.spec;
        let mut fbm = 0.0;
        let mut scale = 1.0 / 48.0;
        let mut weight = 0.5;
        for _ in 0..s.octaves {
            fbm += self.noise.sample(wx * scale, wz * scale) * weight;
            scale *= 2.0;
            weight *= 0.5;
        }
        let u = wx * s.cos_d + wz * s.sin_d;
        let dune = if s.lee != 0.0 {
            let f = 1.0 / s.wavelength;
            let bend = self.bends.sample(wx * f, wz * f)
                + 0.5 * self.bends.sample(wx * f * 2.3, wz * f * 2.3);
            let mut t = (u / s.wavelength + bend * s.warp * 0.25 + s.phase) % 1.0;
            if t < 0.0 {
                t += 1.0;
            }
            if t < 1.0 - s.lee {
                let k = t / (1.0 - s.lee);
                k * k * (3.0 - 2.0 * k)
            } else {
                1.0 - (t - (1.0 - s.lee)) / s.lee
            }
        } else {
            let d = 0.5 + 0.5 * ((u / s.wavelength) * std::f64::consts::TAU + fbm * s.warp * std::f64::consts::PI).sin();
            d * d
        };
        let mut h = s.base + s.amplitude * dune + s.roughness * fbm;
        if s.ripples != 0.0 {
            h += s.ripples * (0.5 + 0.5 * ((u / s.ripple_length) * std::f64::consts::TAU + fbm * 9.0).sin());
        }
        if s.mountains != 0.0 {
            let mut r = 0.0;
            let mut f = 1.0 / s.mountain_scale;
            let mut w = 0.6;
            for _ in 0..s.mountain_octaves {
                let ridge = 1.0 - (2.0 * self.ridges.sample(wx * f, wz * f) - 1.0).abs();
                r += ridge * ridge * w;
                f *= 2.1;
                w *= 0.45;
            }
            h += s.mountains * r * r;
        }
        h
    }

    #[inline]
    fn sample_cave(&self, x: f64, y: f64, z: f64, cs: &CaveSpec) -> [f64; 4] {
        const OCT: [f64; 4] = [1.0, 0.5, 0.25, 0.12];
        const FREQ: [f64; 4] = [1.0, 2.1, 4.4, 9.3];
        let cx = 1.0 / cs.ch_scale;
        let cy = 1.0 / (cs.ch_scale * cs.ch_flatten);
        let mut v = 0.0;
        for i in 0..4 {
            v += OCT[i] * self.cave_nc[i].sample(x * cx * FREQ[i], y * cy * FREQ[i], z * cx * FREQ[i]);
        }
        let tx = 1.0 / cs.tu_scale;
        let ty = 1.0 / (cs.tu_scale * cs.tu_flatten);
        let wig = 0.25 * self.cave_nwig.sample(x * tx * 3.2, y * ty * 3.2, z * tx * 3.2);
        let a = self.cave_na.sample(x * tx, y * ty, z * tx) + wig;
        let b = self.cave_nb.sample(x * tx, y * ty, z * tx) - wig;
        let w = cs.tu_width
            * (0.55
                + 0.9
                    * (0.5 + 0.6 * self.cave_nw.sample(x * tx * 0.5, y * ty * 0.5, z * tx * 0.5))
                        .clamp(0.0, 1.0));
        [v, a, b, w]
    }
}

/// Per-column scratch state (allocated once per thread, zero allocations per brick).
struct CaveEval<'a> {
    noises: &'a TerrainNoises,
    cs: &'a CaveSpec,
    i0: i32,
    k0: i32,
    k1: i32,
    stride_i: usize,
    layers: FxHashMap<i32, Vec<[f64; 4]>>,
    cell: [[f64; 4]; 27],
    loaded: (i32, i32, i32),
    fields: [[f64; 512]; 4],
    pass_x: [f64; 72],
    pass_y: [f64; 192],
    coarse: FxHashMap<i64, i8>,
}

impl<'a> CaveEval<'a> {
    fn new(noises: &'a TerrainNoises, cs: &'a CaveSpec, ox: i32, oz: i32) -> Self {
        let g = CAVE_STEP as i32;
        let i0 = (ox - 1).div_euclid(g) - 2;
        let i1 = (ox + CHUNK as i32 + g - 1).div_euclid(g) + 2;
        let k0 = (oz - 1).div_euclid(g) - 2;
        let k1 = (oz + CHUNK as i32 + g - 1).div_euclid(g) + 2;
        Self {
            noises,
            cs,
            i0,
            k0,
            k1,
            stride_i: (i1 - i0 + 1) as usize,
            layers: FxHashMap::default(),
            cell: [[0.0; 4]; 27],
            loaded: (i32::MIN, i32::MIN, i32::MIN),
            fields: [[0.0; 512]; 4],
            pass_x: [0.0; 72],
            pass_y: [0.0; 192],
            coarse: FxHashMap::default(),
        }
    }

    #[inline]
    fn corner(&mut self, i: i32, j: i32, k: i32) -> [f64; 4] {
        let len_k = (self.k1 - self.k0 + 1) as usize;
        let stride_i = self.stride_i;
        let noises = self.noises;
        let cs = self.cs;
        let layer = self
            .layers
            .entry(j)
            .or_insert_with(|| vec![[f64::NAN; 4]; stride_i * len_k]);
        let q = (i - self.i0) as usize + stride_i * ((k - self.k0) as usize);
        if layer[q][0].is_nan() {
            let g = CAVE_STEP as f64;
            layer[q] = noises.sample_cave((i as f64) * g, (j as f64) * g, (k as f64) * g, cs);
        }
        layer[q]
    }

    #[inline]
    fn load(&mut self, i: i32, j: i32, k: i32) {
        if self.loaded == (i, j, k) {
            return;
        }
        self.loaded = (i, j, k);
        for n in 0..27 {
            let di = (n % 3) as i32 - 1;
            let dj = ((n / 3) % 3) as i32 - 1;
            let dk = (n / 9) as i32 - 1;
            self.cell[n] = self.corner(i + di, j + dj, k + dk);
        }
    }

    #[inline]
    fn top(&self, t: f64) -> f64 {
        if t >= self.cs.roof {
            0.0
        } else {
            let r = 1.0 - t / self.cs.roof;
            r * r
        }
    }

    #[inline]
    fn bottom(&self, t: f64) -> f64 {
        if t <= self.cs.depth - self.cs.fade {
            0.0
        } else {
            let r = (t - self.cs.depth + self.cs.fade) / self.cs.fade;
            r * r
        }
    }

    #[inline]
    fn lift(&self, t: f64, f: f64) -> f64 {
        1.2 * (f * self.top(t) + self.bottom(t))
    }

    #[inline]
    fn lift_low(&self, t0: f64, t1: f64, f0: f64) -> f64 {
        1.2 * (f0 * self.top(t1.min(self.cs.depth)) + self.bottom(t0.max(0.0)))
    }

    #[inline]
    fn lift_high(&self, t0: f64, t1: f64, f1: f64) -> f64 {
        1.2 * (f1 * self.top(t0.max(0.0)) + self.bottom(t1.min(self.cs.depth)))
    }

    #[inline]
    fn judge(&self, range: &[[f64; 2]; 4], lo: f64, hi: f64) -> i8 {
        let mut some = false;
        if range[0][0] - hi > self.cs.ch_threshold {
            return 1;
        }
        if range[0][1] - lo > self.cs.ch_threshold {
            some = true;
        }
        if lo < 1.0 {
            let an = range[1][0];
            let ax = range[1][1];
            let bn = range[2][0];
            let bx = range[2][1];
            let wn = range[3][0];
            let wx = range[3][1];
            let wmax = wx * (1.0 - lo);
            let wmin = wn * (1.0 - hi).max(0.0);
            if (-an).max(ax) < wmin && (-bn).max(bx) < wmin {
                return 1;
            }
            if an < wmax && ax > -wmax && bn < wmax && bx > -wmax {
                some = true;
            }
        }
        if some { -1 } else { 0 }
    }

    #[inline]
    fn decide_loaded(&self, lo: f64, hi: f64) -> i8 {
        let mut range = [[f64::INFINITY, f64::NEG_INFINITY]; 4];
        for n in 0..27 {
            for c in 0..4 {
                let v = self.cell[n][c];
                if v < range[c][0] {
                    range[c][0] = v;
                }
                if v > range[c][1] {
                    range[c][1] = v;
                }
            }
        }
        self.judge(&range, lo, hi)
    }

    fn decide_cells(&mut self, i: i32, j: i32, k: i32, n: i32, lo: f64, hi: f64) -> i8 {
        let mut range = [[f64::INFINITY, f64::NEG_INFINITY]; 4];
        for c in (k - 1)..=(k + n) {
            for b in (j - 1)..=(j + n) {
                for a in (i - 1)..=(i + n) {
                    let v = self.corner(a, b, c);
                    for f in 0..4 {
                        if v[f] < range[f][0] {
                            range[f][0] = v[f];
                        }
                        if v[f] > range[f][1] {
                            range[f][1] = v[f];
                        }
                    }
                }
            }
        }
        self.judge(&range, lo, hi)
    }

    fn decide_box(
        &mut self,
        ox: i32,
        oy: i32,
        oz: i32,
        rel: &[f32; CHUNK * CHUNK],
        fracs: &[f32; CHUNK * CHUNK],
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        z0: usize,
        z1: usize,
        top: bool,
    ) -> i8 {
        if !top && (x0 >> 5) == ((x1 - 1) >> 5) && (y0 >> 5) == ((y1 - 1) >> 5) && (z0 >> 5) == ((z1 - 1) >> 5) {
            let bx = (x0 >> 5) as i64;
            let by = (y0 >> 5) as i64;
            let bz = (z0 >> 5) as i64;
            let key = bx + 64 * (by + 4096 * bz);
            let k = if let Some(&v) = self.coarse.get(&key) {
                v
            } else {
                let v = self.decide_box(
                    ox,
                    oy,
                    oz,
                    rel,
                    fracs,
                    (bx as usize) * 32,
                    ((bx as usize) * 32 + 32).min(CHUNK),
                    (by as usize) * 32,
                    (by as usize) * 32 + 32,
                    (bz as usize) * 32,
                    ((bz as usize) * 32 + 32).min(CHUNK),
                    true,
                );
                self.coarse.insert(key, v);
                v
            };
            if k != -1 {
                return k;
            }
        }

        let mut h_min = f32::INFINITY;
        let mut h_max = f32::NEG_INFINITY;
        let mut f_min = f32::INFINITY;
        let mut f_max = f32::NEG_INFINITY;
        for z in z0..z1 {
            let row = z * CHUNK;
            for x in x0..x1 {
                let k = row + x;
                let h = rel[k];
                let f = fracs[k];
                if h < h_min {
                    h_min = h;
                }
                if h > h_max {
                    h_max = h;
                }
                if f < f_min {
                    f_min = f;
                }
                if f > f_max {
                    f_max = f;
                }
            }
        }

        let t0 = (h_min as f64) - ((y1 - 1) as f64);
        let t1 = (h_max as f64) - (y0 as f64);
        if t1 <= 0.0 || t0 > self.cs.depth {
            return 0;
        }
        let lo = self.lift_low(t0, t1, f_min as f64);
        let hi = self.lift_high(t0, t1, f_max as f64);
        let s = CAVE_STEP as i32;
        let k = if x1 - x0 == CAVE_STEP && y1 - y0 == CAVE_STEP && z1 - z0 == CAVE_STEP {
            self.load((ox + x0 as i32) / s, (oy + y0 as i32) / s, (oz + z0 as i32) / s);
            self.decide_loaded(lo, hi)
        } else {
            let n = if top { 32 / s } else { 16 / s };
            self.decide_cells((ox + x0 as i32) / s, (oy + y0 as i32) / s, (oz + z0 as i32) / s, n, lo, hi)
        };
        if k == 1 && !(t0 > 0.0 && t1 <= self.cs.depth) {
            -1
        } else {
            k
        }
    }

    /// Separable 3-pass quadratic B-spline evaluation over all 512 voxels of the loaded 8³ cell.
    #[inline]
    fn block_fields(&mut self) {
        let sp = &self.noises.spline8;
        for o in 0..4 {
            for q in 0..9 {
                let c = q * 3;
                let c0 = self.cell[c][o];
                let c1 = self.cell[c + 1][o];
                let c2 = self.cell[c + 2][o];
                for u in 0..8 {
                    self.pass_x[q * 8 + u] = sp[u][0] * c0 + sp[u][1] * c1 + sp[u][2] * c2;
                }
            }
            for c in 0..3 {
                let r = c * 24;
                for v in 0..8 {
                    let [w0, w1, w2] = sp[v];
                    let dst = c * 64 + v * 8;
                    for u in 0..8 {
                        self.pass_y[dst + u] =
                            w0 * self.pass_x[r + u] + w1 * self.pass_x[r + 8 + u] + w2 * self.pass_x[r + 16 + u];
                    }
                }
            }
            let f_out = &mut self.fields[o];
            for w in 0..8 {
                let [w0, w1, w2] = sp[w];
                let base = w * 64;
                for q in 0..64 {
                    f_out[base + q] =
                        w0 * self.pass_y[q] + w1 * self.pass_y[64 + q] + w2 * self.pass_y[128 + q];
                }
            }
        }
    }

    #[inline]
    fn at4(&self, v: usize, o: usize) -> f64 {
        let w = &self.noises.cave_weights[v];
        let mut r = 0.0;
        for n in 0..27 {
            r += w[n] * self.cell[n][o];
        }
        r
    }

    #[inline]
    fn in_quarter(&self, v: usize, l: f64) -> bool {
        if self.at4(v, 0) - l > self.cs.ch_threshold {
            return true;
        }
        if l >= 1.0 {
            return false;
        }
        let wd = self.at4(v, 3) * (1.0 - l);
        let a = self.at4(v, 1);
        if a <= -wd || a >= wd {
            return false;
        }
        let b = self.at4(v, 2);
        b > -wd && b < wd
    }

    #[inline]
    fn in_block(&self, v: usize, l: f64) -> bool {
        let d = self.fields[0][v] - l - self.cs.ch_threshold;
        if d > FIELD_MARGIN {
            return true;
        }
        if d >= -FIELD_MARGIN {
            return self.in_quarter(v, l);
        }
        if l >= 1.0 {
            return false;
        }
        let wd = self.fields[3][v] * (1.0 - l);
        let a = self.fields[1][v];
        let b = self.fields[2][v];
        if (a.abs() - wd).abs() <= FIELD_MARGIN || (b.abs() - wd).abs() <= FIELD_MARGIN {
            return self.in_quarter(v, l);
        }
        a > -wd && a < wd && b > -wd && b < wd
    }
}

struct ColumnResult {
    volume: SparseVolume,
    rle_bytes: usize,
}

fn generate_column(
    noises: &TerrainNoises,
    cx: i32,
    cz: i32,
    forced_band: Option<(i32, i32)>,
    shallow: bool,
    pack_rle: bool,
) -> ColumnResult {
    let spec = &noises.spec;
    let ox = cx * (CHUNK as i32);
    let oz = cz * (CHUNK as i32);
    const W: usize = CHUNK + 2;
    let mut heights = [0.0_f32; W * W];
    let mut built = [0u8; W * W];
    let mut lowest = f32::INFINITY;
    let mut highest = f32::NEG_INFINITY;

    for z in -1..=(CHUNK as i32) {
        for x in -1..=(CHUNK as i32) {
            let wx = (ox + x) as f64;
            let wz = (oz + z) as f64;
            let r = noises.relief_at(wx, wz);
            let q = noises.pyramid_at(wx, wz);
            let h = r.max(q).max(0.0) as f32;
            let idx = (x + 1) as usize + W * ((z + 1) as usize);
            heights[idx] = h;
            if spec.pyramid.is_some() && q >= r {
                built[idx] = 1;
            }
            if x >= 0 && z >= 0 && (x as usize) < CHUNK && (z as usize) < CHUNK {
                lowest = lowest.min(h);
                highest = highest.max(h);
            }
        }
    }

    let (oy, height) = if let Some(b) = forced_band {
        b
    } else {
        let b = CHUNK as f64;
        let c1 = (((highest as f64) + (spec.block_headroom as f64)) / b).ceil().max(1.0) as i32;
        let reach = if let Some(ref cs) = spec.caves {
            if shallow {
                spec.block_depth as f64
            } else {
                (spec.block_depth as f64).max(cs.depth + b)
            }
        } else {
            spec.block_depth as f64
        };
        let c0 = ((((lowest as f64) - reach) / b).floor() as i32)
            .max(-(spec.block_below / (CHUNK as i32)))
            .max(c1 - 16);
        (c0 * (CHUNK as i32), (c1 - c0) * (CHUNK as i32))
    };

    let mut column = [0.0_f32; CHUNK * CHUNK];
    let mut rel = [0.0_f32; CHUNK * CHUNK];
    let mut tops = [spec.surface; CHUNK * CHUNK];
    let mut fracs = [1.0_f32; CHUNK * CHUNK];
    let mut low_b = [f32::INFINITY; 16];
    let mut high_b = [f32::NEG_INFINITY; 16];
    let mut plain_b = [1u8; 16];
    let mut built_b = [0u8; 16];

    for z in 0..CHUNK {
        for x in 0..CHUNK {
            let i = x + 1 + W * (z + 1);
            let c = x + CHUNK * z;
            let h_rel = heights[i] - (oy as f32);
            rel[c] = h_rel;
            let h = h_rel.clamp(0.0, height as f32);
            column[c] = h;
            let mut m = spec.surface;
            if let Some((slope_limit, steep_mat)) = spec.steep_slope {
                let slope = ((heights[i + 1] - heights[i - 1]).abs())
                    .max((heights[i + W] - heights[i - W]).abs())
                    * 0.5;
                if (slope as f64) > slope_limit {
                    m = steep_mat;
                }
            }
            if spec.pyramid.is_some() && built[i] != 0 {
                m = spec.pyramid.as_ref().unwrap().material;
            }
            tops[c] = m;

            let bi = (x >> 4) + 4 * (z >> 4);
            low_b[bi] = low_b[bi].min(h);
            high_b[bi] = high_b[bi].max(h);
            if m != spec.surface {
                plain_b[bi] = 0;
            }
            if spec.pyramid.is_some() {
                let b = built[i];
                let first = (x & 15) == 0 && (z & 15) == 0;
                built_b[bi] = if first {
                    b
                } else if built_b[bi] == b {
                    b
                } else {
                    2
                };
            }
            if let Some(ref cs) = spec.caves {
                let wx = (ox + x as i32) as f64;
                let wz = (oz + z as i32) as f64;
                let f = ((cs.en_threshold - noises.cave_ne.sample(wx / cs.en_scale, wz / cs.en_scale))
                    / cs.en_ramp)
                    .clamp(0.0, 1.0);
                fracs[c] = f as f32;
            }
        }
    }

    let mut cave_eval = spec.caves.as_ref().map(|cs| CaveEval::new(noises, cs, ox, oz));
    let ny_bricks = (height as usize + BRICK - 1) / BRICK;
    let mut vol = SparseVolume::new(IVec3::new(CHUNK as i32, height, CHUNK as i32));
    let mut rle_scratch = Vec::with_capacity(512);
    let mut rle_bytes = 0usize;

    let soil_depth = if spec.soil != 0 {
        spec.soil_depth.max(spec.surface_depth)
    } else {
        spec.surface_depth
    };

    for bz in 0..4usize {
        for bx in 0..4usize {
            let bi = bx + 4 * bz;
            let lo_h = low_b[bi] as f64;
            let hi_h = high_b[bi] as f64;
            let x0_b = bx * BRICK;
            let z0_b = bz * BRICK;

            for by in 0..ny_bricks {
                let y0_b = by * BRICK;
                let y1_b = (y0_b + BRICK).min(height as usize);
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);

                // Brick-level fast classification (matches `procedural.ts:classify`).
                if (y0_b as f64) >= hi_h {
                    continue;
                }
                let uniform_mat = if (y1_b as f64) <= lo_h {
                    let cave_k = if let Some(ref mut ce) = cave_eval {
                        ce.decide_box(ox, oy, oz, &rel, &fracs, x0_b, x0_b + BRICK, y0_b, y1_b, z0_b, z0_b + BRICK, false)
                    } else {
                        0
                    };
                    if cave_k == 1 {
                        continue;
                    } else if cave_k == 0 {
                        if built_b[bi] == 1 {
                            Some(spec.pyramid.as_ref().unwrap().material)
                        } else if built_b[bi] == 0 {
                            if (y1_b as f64) <= lo_h - soil_depth {
                                Some(spec.under)
                            } else if spec.soil != 0
                                && plain_b[bi] != 0
                                && (y0_b as f64) >= hi_h - soil_depth
                                && (y1_b as f64) <= lo_h - spec.surface_depth
                            {
                                Some(spec.soil)
                            } else if plain_b[bi] != 0 && (y0_b as f64) >= hi_h - spec.surface_depth {
                                Some(spec.surface)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(m) = uniform_mat {
                    vol.set_uniform(key, m);
                    vol.solid_count += ((BRICK * BRICK) * (y1_b - y0_b)) as u64;
                    continue;
                }

                // Detailed brick fill (8³ cave sub-blocks + separable B-spline).
                let mut brick = Brick::new_zeroed();
                let mut solid = 0u32;
                let cells = brick.cells.as_mut_slice();

                for z0 in (z0_b..(z0_b + BRICK)).step_by(CAVE_STEP) {
                    let z1 = (z0 + CAVE_STEP).min(z0_b + BRICK);
                    for y0 in (y0_b..y1_b).step_by(CAVE_STEP) {
                        let y1 = (y0 + CAVE_STEP).min(y1_b);
                        for x0 in (x0_b..(x0_b + BRICK)).step_by(CAVE_STEP) {
                            let x1 = (x0 + CAVE_STEP).min(x0_b + BRICK);
                            let k = if let Some(ref mut ce) = cave_eval {
                                ce.decide_box(ox, oy, oz, &rel, &fracs, x0, x1, y0, y1, z0, z1, false)
                            } else {
                                0
                            };
                            if k == 1 {
                                continue;
                            }
                            let lattice = k == -1 && (x1 - x0 == CAVE_STEP) && (y1 - y0 == CAVE_STEP) && (z1 - z0 == CAVE_STEP);
                            if lattice {
                                if let Some(ref mut ce) = cave_eval {
                                    ce.block_fields();
                                }
                            }
                            if k == 0 && built_b[bi] == 0 {
                                let mut bot = f64::INFINITY;
                                for z in z0..z1 {
                                    for x in x0..x1 {
                                        bot = bot.min(column[x + CHUNK * z] as f64);
                                    }
                                }
                                if ((y1 - 1) as f64) < bot - soil_depth {
                                    for z in z0..z1 {
                                        for y in y0..y1 {
                                            let r = 16 * (y & 15) + 256 * (z & 15);
                                            cells[(r + (x0 & 15))..(r + (x0 & 15) + (x1 - x0))].fill(spec.under);
                                        }
                                    }
                                    solid += ((x1 - x0) * (y1 - y0) * (z1 - z0)) as u32;
                                    continue;
                                }
                            }

                            for z in z0..z1 {
                                for x in x0..x1 {
                                    let c = x + CHUNK * z;
                                    let h = column[c] as f64;
                                    let top = tops[c];
                                    let sc = if top == spec.surface { spec.soil } else { 0 };
                                    let ys = h - spec.surface_depth;
                                    let yl = if sc != 0 { h - soil_depth } else { f64::INFINITY };
                                    let is_pyr = spec.pyramid.is_some() && built[(x + 1) + W * (z + 1)] != 0;

                                    if k == 0 && !is_pyr {
                                        let y_end = (h.ceil() as usize).min(y1);
                                        if y_end > y0 {
                                            let mut idx = (x & 15) + 16 * (y0 & 15) + 256 * (z & 15);
                                            for y in y0..y_end {
                                                let yf = y as f64;
                                                cells[idx] = if yf >= ys {
                                                    top
                                                } else if yf >= yl {
                                                    sc
                                                } else {
                                                    spec.under
                                                };
                                                idx += 16;
                                            }
                                            solid += (y_end - y0) as u32;
                                        }
                                        continue;
                                    }

                                    let y_end = (h.ceil() as usize).min(y1);
                                    for y in y0..y_end {
                                        if k != 0 {
                                            if let Some(ref ce) = cave_eval {
                                                let t = (rel[c] as f64) - (y as f64);
                                                if t > 0.0 && t <= ce.cs.depth {
                                                    let v_idx = (x - x0) + CAVE_STEP * ((y - y0) + CAVE_STEP * (z - z0));
                                                    if ce.in_block(v_idx, ce.lift(t, fracs[c] as f64)) {
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                        let yf = y as f64;
                                        let mat = if is_pyr {
                                            spec.pyramid.as_ref().unwrap().material
                                        } else if yf >= ys {
                                            top
                                        } else if yf >= yl {
                                            sc
                                        } else {
                                            spec.under
                                        };
                                        cells[(x & 15) + 16 * (y & 15) + 256 * (z & 15)] = mat;
                                        solid += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                if pack_rle && solid > 0 {
                    rle_scratch.clear();
                    encode_brick_rle(&brick.cells, &mut rle_scratch);
                    rle_bytes += rle_scratch.len();
                }
                vol.insert_brick(key, brick, solid);
            }
        }
    }

    ColumnResult { volume: vol, rle_bytes }
}

fn verify_oracle_hashes(noises: &TerrainNoises, expected: &[(i32, i32, i32, i32, u64, u64)]) -> bool {
    let mut all_ok = true;
    for &(cx, cz, y_base, height, exp_count, exp_hash) in expected {
        let res = generate_column(noises, cx, cz, Some((y_base, height)), false, false);
        let h = res.volume.fnv1a_hash();
        let ok = res.volume.solid_count == exp_count && h == exp_hash;
        if !ok {
            eprintln!(
                "  [PARITY FAIL] {} ({cx},{cz}): count={} (exp {exp_count}), hash={h:016x} (exp {exp_hash:016x})",
                noises.spec.name, res.volume.solid_count
            );
            all_ok = false;
        }
    }
    if all_ok {
        println!(
            "  [PARITY OK] {}: all {} reference columns match TS oracle BIT-FOR-BIT (0 differing voxels)!",
            noises.spec.name,
            expected.len()
        );
    }
    all_ok
}

fn bench_scene(spec: TerrainSpec, n: usize, rounds: usize, expected: &[(i32, i32, i32, i32, u64, u64)]) -> bool {
    let noises = TerrainNoises::new(spec);
    println!("\n--- Scene: {} ({n} columns around (0,0), {rounds} rounds) ---", noises.spec.name);
    let parity_ok = verify_oracle_hashes(&noises, expected);

    let side = (n as f64).sqrt().ceil() as i32;
    let c0x = (-(noises.spec.origin_x / 0.64)).floor() as i32 - (side >> 1);
    let c0z = (-(noises.spec.origin_z / 0.64)).floor() as i32 - (side >> 1);
    let coords: Vec<(i32, i32)> = (0..n)
        .map(|i| (c0x + (i as i32 % side), c0z + (i as i32 / side)))
        .collect();

    for shallow in [false, true] {
        let mode = if shallow { "shallow" } else { "whole" };
        for r in 0..rounds {
            // 1. Single-threaded (apples-to-apples vs 1 Node worker)
            let t0 = Instant::now();
            let mut bricks_1t = 0usize;
            let mut rle_1t = 0usize;
            for &(cx, cz) in &coords {
                let res = generate_column(&noises, cx, cz, None, shallow, true);
                bricks_1t += res.volume.bricks.len();
                rle_1t += res.rle_bytes;
            }
            let ms_1t = (t0.elapsed().as_secs_f64() * 1000.0) / (n as f64);

            // 2. Rayon multi-threaded (all native CPU cores)
            let t1 = Instant::now();
            let (bricks_mt, rle_mt): (usize, usize) = coords
                .par_iter()
                .map(|&(cx, cz)| {
                    let res = generate_column(&noises, cx, cz, None, shallow, true);
                    (res.volume.bricks.len(), res.rle_bytes)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let ms_mt = (t1.elapsed().as_secs_f64() * 1000.0) / (n as f64);
            let cols_per_sec = (n as f64) / t1.elapsed().as_secs_f64();

            assert_eq!(bricks_1t, bricks_mt);
            assert_eq!(rle_1t, rle_mt);
            println!(
                "  {mode:<7} round {r}: 1-thread = {ms_1t:5.2} ms/col | rayon ({} threads) = {ms_mt:5.2} ms/col ({cols_per_sec:6.0} cols/s) | bricks={bricks_1t} rle={:.1} MB",
                rayon::current_num_threads(),
                (rle_1t as f64) / (1024.0 * 1024.0),
            );
        }
    }
    parity_ok
}

pub fn run(args: &[String]) -> ExitCode {
    let scene = flag_value(args, "scene").unwrap_or("all");
    let n_monde: usize = flag_value(args, "n").and_then(|s| s.parse().ok()).unwrap_or(200);
    let rounds: usize = flag_value(args, "rounds").and_then(|s| s.parse().ok()).unwrap_or(2);

    println!("=== Phase 0.2: Native Rust Column Generation Benchmark (CPU threads: {}) ===", rayon::current_num_threads());

    // Exact oracle FNV-1a hashes captured from `test-voxel-engine` (25/11/2026).
    let dunes_oracle = [
        (0, 0, 0, 192, 444_114, 0x8623_1d1c_b0a7_e8cd),
        (1, 0, 0, 192, 451_473, 0x7802_e955_6c68_7d07),
        (0, 1, 0, 192, 451_129, 0x27d0_8765_6ca9_8587),
        (-1, -1, 0, 192, 433_003, 0x6c0f_7c1a_b9e5_2d4f),
        (3, -2, 0, 192, 452_331, 0x6a86_b6fc_56ef_55b7),
    ];
    let monde_oracle = [
        (0, 0, 128, 704, 1_332_101, 0x653e_a55c_9723_1612),
        (1, 0, 128, 768, 1_690_035, 0x32ab_4ac6_1628_4d3a),
        (0, 1, 128, 704, 1_799_285, 0xc0e4_8b79_63dd_1580),
        (-1, -1, 64, 768, 1_477_568, 0xacee_64c6_6695_ff43),
        (3, -2, 256, 640, 2_219_259, 0xb19f_4769_089c_5a56),
    ];

    let mut ok = true;
    if scene == "dunes" || scene == "all" {
        let n_dunes = flag_value(args, "n").and_then(|s| s.parse().ok()).unwrap_or(400);
        ok &= bench_scene(TerrainSpec::dunes(), n_dunes, rounds, &dunes_oracle);
    }
    if scene == "monde" || scene == "all" {
        ok &= bench_scene(TerrainSpec::monde(), n_monde, rounds, &monde_oracle);
    }

    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
