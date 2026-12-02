//! A vehicle's plastic network (`plastic.ts`, phase 31.4), line for line: the crush of a crash decided by the vehicle's own structure.
//! A coarse lattice over the vehicle (cells of [`LATTICE`] voxels, 2³ bricks), each cell's fill read from its bricks' counts. A crash
//! is a rigid plane driven into the vehicle over the lattice's columns the obstacle covers: at each centimetre every column the plane
//! has reached resists by the fill f of its cell there, crushing a depth δ of it taking `CRUSH_Q · A · (f^1.5 + F0) · (1 + δ / D_REF)`
//! per metre (a crushed structure's strength as its density^1.5, Gibson and Ashby; a force rising with the depth, Campbell's), until
//! the blow's energy is spent. `f^1.5` is V8's `Math.pow` ([`tp_math::js_pow`]): the fill is an `f32`, the oracle's `Float32Array`.

use std::collections::HashSet;

use tp_math::js_pow;
use tp_voxel::{BrickKey, SparseVolume};

/// Side of a lattice cell (voxels): 2³ bricks, its fill the sum of their counts.
pub const LATTICE: usize = 32;
/// Crush strength of a full cell (J/m³), the floor of an empty one's, the depth (m) over which the force doubles.
pub const CRUSH_Q: f64 = 0.7e6;
pub const F0: f64 = 0.01;
pub const D_REF: f64 = 0.3;
/// The plane's way into the vehicle at most (m).
pub const MOST: f64 = 1.2;
/// The share of the whole front's strength a narrow obstacle meets.
pub const SPREAD: f64 = 0.3;

/// Where a plane through `p` across unit `nrm`, `d` voxels along nrm from p, crosses line (u, v) of axis `a` (u along (a + 1) % 3, v
/// along (a + 2) % 3), as k: voxels along a from the side the blow comes from (the object `n` voxels long along a) (`planeAt`).
pub fn plane_at(nrm: [f64; 3], p: [f64; 3], a: usize, n: f64, u: f64, v: f64, d: f64) -> f64 {
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let x = p[a] + (d - nrm[b] * (u - p[b]) - nrm[c] * (v - p[c])) / nrm[a];
    if nrm[a] >= 0.0 { x } else { n - 1.0 - x }
}

/// A vehicle's plastic network (`PlasticNet`): each lattice cell's fill (an `f32`).
#[derive(Debug, Clone)]
pub struct PlasticNet {
    pub n: [usize; 3],
    pub dims: [i32; 3],
    pub fill: Vec<f32>,
}

impl PlasticNet {
    /// The network of a volume of `dims` voxels, every cell read.
    pub fn new(volume: &SparseVolume, dims: [i32; 3]) -> Self {
        let n = [0, 1, 2].map(|a| (dims[a] as usize).div_ceil(LATTICE));
        let mut net = Self { n, dims, fill: vec![0.0; n[0] * n[1] * n[2]] };
        let keys: Vec<BrickKey> = volume.bricks.keys().chain(volume.uniform.keys()).copied().collect();
        net.refresh(volume, keys);
        net
    }

    /// The lattice cells of these bricks read again from their bricks' counts (`refresh`).
    pub fn refresh(&mut self, volume: &SparseVolume, keys: impl IntoIterator<Item = BrickKey>) {
        let [nx, ny, _] = self.n;
        let mut done = HashSet::new();
        for k in keys {
            let (cx, cy, cz) = ((k.bx() >> 1) as usize, (k.by() >> 1) as usize, (k.bz() >> 1) as usize);
            let i = cx + nx * (cy + ny * cz);
            if i >= self.fill.len() || !done.insert(i) {
                continue;
            }
            let mut n = 0u32;
            for d in 0..8 {
                let key = BrickKey::new((2 * cx + (d & 1)) as u32, (2 * cy + ((d >> 1) & 1)) as u32, (2 * cz + (d >> 2)) as u32);
                if volume.uniform_at(key) != 0 || volume.bricks.contains_key(&key) {
                    n += volume.brick_count_ref(key);
                }
            }
            self.fill[i] = (f64::from(n) / (LATTICE * LATTICE * LATTICE) as f64) as f32;
        }
    }

    /// How far (voxels, along `nrm`) a rigid plane through `p` (voxels in the object) across `nrm` (the unit push, in the object) goes
    /// into the columns of `foot` (the lattice's columns across `a`, its axis nearest `nrm`, u + nu · v; `None`: all) for `energy` J
    /// (`plane`). `shape`, an obstacle's surface: the plane's k at a column's centre for δ = 0, instead of [`plane_at`]'s.
    pub fn plane(&self, a: usize, p: [f64; 3], nrm: [f64; 3], energy: f64, foot: Option<&[u8]>, shape: Option<&dyn Fn(f64, f64) -> f64>) -> f64 {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let s = if nrm[a] >= 0.0 { 1.0 } else { -1.0 };
        let along = nrm[a].abs();
        let [nx, ny, _] = self.n;
        let (nu, nv, na) = (self.n[b], self.n[c], self.n[a]);
        let n = f64::from(self.dims[a]);
        let index = |i: usize, j: usize, ci: usize| {
            let mut cell = [0usize; 3];
            cell[a] = ci;
            cell[b] = i;
            cell[c] = j;
            cell[0] + nx * (cell[1] + ny * cell[2])
        };
        let lattice = LATTICE as f64;
        // (each column's face, k: the near side of its first cell with matter, -1 none; the plane's k at its centre for δ = 0)
        let mut faces = vec![-1.0f64; nu * nv];
        let mut zero = vec![0.0f64; nu * nv];
        let area = (lattice * 0.01) * (lattice * 0.01);
        for j in 0..nv {
            for i in 0..nu {
                if foot.is_some_and(|f| f[i + nu * j] == 0) {
                    continue;
                }
                let (cu, cv) = ((i as f64 + 0.5) * lattice, (j as f64 + 0.5) * lattice);
                zero[i + nu * j] = match shape {
                    Some(shape) => shape(cu, cv),
                    None => plane_at(nrm, p, a, n, cu, cv, 0.0),
                };
                for t in 0..na {
                    let ci = if s > 0.0 { t } else { na - 1 - t };
                    if f64::from(self.fill[index(i, j, ci)]) <= 0.002 {
                        continue;
                    }
                    faces[i + nu * j] = if s > 0.0 { (ci * LATTICE) as f64 } else { (n - ((ci + 1) * LATTICE) as f64).max(0.0) };
                    break;
                }
            }
        }
        let cell_at = |x: f64| ((x / lattice).floor().min(na as f64 - 1.0).max(0.0)) as usize;
        let strength = |i: usize, j: usize, ci: usize| js_pow(f64::from(self.fill[index(i, j, ci)]), 1.5) + F0;
        // (a narrow obstacle: at least a share of what the whole front opposes)
        let mut least = 0.0;
        if shape.is_some() {
            for j in 0..nv {
                for i in 0..nu {
                    let face = faces[i + nu * j];
                    if face >= 0.0 {
                        let ci = cell_at(if s > 0.0 { face } else { n - 1.0 - face });
                        least += (SPREAD * CRUSH_Q * area * strength(i, j, ci) * 0.01) / along;
                    }
                }
            }
        }
        let (mut left, mut d) = (energy, 0.0f64);
        // (centimetre by centimetre along the push: every column reached resists by its cell at the plane, crushed 1 / along cm a
        // step; the plane goes on free through air)
        while left > 0.0 && d < MOST * 100.0 {
            let mut per = 0.0;
            for j in 0..nv {
                for i in 0..nu {
                    let face = faces[i + nu * j];
                    let k = zero[i + nu * j] + d / along;
                    if face < 0.0 || face > k || k >= n {
                        continue;
                    }
                    let ci = cell_at(if s > 0.0 { k } else { n - 1.0 - k });
                    per += (CRUSH_Q * area * strength(i, j, ci) * (1.0 + (k - face) / (100.0 * D_REF)) * 0.01) / along;
                }
            }
            per = per.max(least);
            if per >= left {
                d += left / per;
                break;
            }
            left -= per;
            d += 1.0;
        }
        d
    }
}
