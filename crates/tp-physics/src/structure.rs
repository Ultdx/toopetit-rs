//! Structural integrity lattice solver (`structure.ts`, Phase 33.5 & 33.10).
//!
//! Tracks a 32-voxel (`0.32 m`) cell lattice over scene buildings and evaluates:
//! - Ground/pillar standing support (requiring both vertical brick halves to bear `>= BEARS`).
//! - Horizontal cantilever span (`<= span` cells across connected X/Z brick halves).
//! - Top-down hanging-from-above stubs.
//! - Bidirectional gravitational load accumulation & compressive stress failure (`> strength * margin`).
//! - Per-component **slender tipping** (when upper-body CoM overhangs the standing support box).
//! - Intact calibration (`seat`, `need`, `free`) so large city buildings stand intact as designed
//!   and collapse progressively wave by wave once sapped.

use rustc_hash::FxHashMap;
use tp_voxel::{BrickKey, Palette, SparseVolume};

use crate::fracture::FractureMask;

/// Lattice cell edge in voxels (`32` = `0.32 m`, 2 bricks per side).
pub const STRUCT_CELL: usize = 32;
/// Minimum cell fill fraction to be considered solid (`512` voxels).
pub const SOLID_SHARE: f32 = 1.0 / 64.0;
/// Minimum half-cell fill fraction to carry load vertically.
pub const BEARS_SHARE: f32 = 0.10;
const CELL_AREA: f64 = 0.32 * 0.32;
const GRAVITY: f64 = 9.81;

/// Material structural parameters derived from a [`Palette`].
#[derive(Debug, Clone)]
pub struct StructureRules {
    /// Compressive yield strength (Pa; `f64::INFINITY` = unbreakable).
    pub strength: [f64; 256],
    /// Maximum horizontal cantilever / hanging span in 32-voxel lattice cells.
    pub span: [i32; 256],
    /// Material density (kg/m³).
    pub density: [f64; 256],
    pub no_tip: bool,
    /// Infinite-strength decor/furniture rests on any holding cell below.
    pub rests: bool,
    /// Safety factor multiplier on calibrated intact stress (`need`).
    pub margin: f64,
}

impl StructureRules {
    pub fn from_palette(palette: &Palette) -> Self {
        Self::from_palette_scaled(palette, 1.0)
    }

    pub fn from_palette_scaled(palette: &Palette, strength_scale: f64) -> Self {
        let mut r = Self {
            strength: [f64::INFINITY; 256],
            span: [i32::MAX / 4; 256],
            density: [0.0; 256],
            no_tip: false,
            rests: true,
            margin: 1.15,
        };
        for i in 0..palette.len().min(256) {
            let Some(m) = palette.material(i as u8) else { continue };
            r.density[i] = m.density;
            if let Some(ref f) = m.fracture {
                r.strength[i] = m.strength * strength_scale;
                r.span[i] = (f.span / (STRUCT_CELL as f64)).floor().max(0.0) as i32;
            }
        }
        r
    }
}

/// Output collapse wave ready to feed into [`crate::fracture::FracturePlan::mask`].
#[derive(Debug, Clone)]
pub struct StructureWave {
    pub mask: FractureMask,
    pub count: usize,
    pub center_voxels: [f64; 3],
    pub radius_voxels: f64,
}

/// 32-voxel structural integrity lattice for a single building/object.
#[derive(Debug, Clone)]
pub struct StructureNet {
    pub dims: [usize; 3],
    pub fill: Vec<f32>,
    pub mass: Vec<f64>,
    pub matter: Vec<u8>,
    pub half_y: Vec<f32>,
    pub half_x: Vec<f32>,
    pub half_z: Vec<f32>,
    from_key: Vec<u32>,
    /// Last solve state: `0` unsupported, `1` standing, `2` hanging cantilever, `3` held from above.
    pub state: Vec<u8>,
    /// Cumulative downward force borne by each cell (Newtons).
    pub load: Vec<f64>,
    /// Lowest layer index that tipped during the last solve (`None` if none).
    pub tipped: Option<usize>,
    /// Intact design calibration: cells allowed to rest on thin floors below.
    pub seat: Option<Vec<u8>>,
    /// Intact design calibration: stress (Pa) already borne intact above material strength.
    pub need: Option<Vec<f32>>,
    /// Intact design calibration: cells beyond cantilever span intact (kept while attached).
    pub free: Option<Vec<u8>>,
}

impl StructureNet {
    pub fn new(voxel_dims: [i32; 3]) -> Self {
        let nx = (voxel_dims[0].max(1) as usize).div_ceil(STRUCT_CELL);
        let ny = (voxel_dims[1].max(1) as usize).div_ceil(STRUCT_CELL);
        let nz = (voxel_dims[2].max(1) as usize).div_ceil(STRUCT_CELL);
        let cells = nx * ny * nz;
        Self {
            dims: [nx, ny, nz],
            fill: vec![0.0; cells],
            mass: vec![0.0; cells],
            matter: vec![0; cells],
            half_y: vec![0.0; cells * 2],
            half_x: vec![0.0; cells * 2],
            half_z: vec![0.0; cells * 2],
            from_key: vec![u32::MAX; cells],
            state: vec![0; cells],
            load: vec![0.0; cells],
            tipped: None,
            seat: None,
            need: None,
            free: None,
        }
    }

    #[inline]
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dims[0] * (k + self.dims[2] * j)
    }

    #[inline]
    pub fn center_voxels(&self, c: usize) -> [f64; 3] {
        let [nx, _, nz] = self.dims;
        let layer = nx * nz;
        let j = c / layer;
        let r = c % layer;
        let i = r % nx;
        let k = r / nx;
        [
            (i as f64 + 0.5) * (STRUCT_CELL as f64),
            (j as f64 + 0.5) * (STRUCT_CELL as f64),
            (k as f64 + 0.5) * (STRUCT_CELL as f64),
        ]
    }

    fn add_brick(&mut self, key: BrickKey, count: usize, m: u8, density: &[f64; 256], scale: f64) {
        if count == 0 || m == 0 {
            return;
        }
        let i = (key.bx() >> 1) as usize;
        let j = (key.by() >> 1) as usize;
        let k = (key.bz() >> 1) as usize;
        if i >= self.dims[0] || j >= self.dims[1] || k >= self.dims[2] {
            return;
        }
        let c = self.index(i, j, k);
        let cf = count as f32;
        self.fill[c] += cf / ((STRUCT_CELL * STRUCT_CELL * STRUCT_CELL) as f32);
        let half_denom = (STRUCT_CELL * STRUCT_CELL * 16) as f32;
        self.half_y[2 * c + (key.by() & 1) as usize] += cf / half_denom;
        self.half_x[2 * c + (key.bx() & 1) as usize] += cf / half_denom;
        self.half_z[2 * c + (key.bz() & 1) as usize] += cf / half_denom;
        self.mass[c] += (count as f64) * density[m as usize] * 1e-6 * scale;
        if self.matter[c] == 0 || key.0 < self.from_key[c] {
            self.matter[c] = m;
            self.from_key[c] = key.0;
        }
    }

    /// Populate the entire lattice from a [`SparseVolume`].
    pub fn read_volume(&mut self, vol: &SparseVolume, density: &[f64; 256], density_scale: f64) {
        self.fill.fill(0.0);
        self.mass.fill(0.0);
        self.matter.fill(0);
        self.half_y.fill(0.0);
        self.half_x.fill(0.0);
        self.half_z.fill(0.0);
        self.from_key.fill(u32::MAX);

        for (&k, &u) in &vol.uniform {
            if u != 0 {
                self.add_brick(k, 4096, u, density, density_scale);
            }
        }
        for (&k, b) in &vol.bricks {
            let mut first = 0u8;
            let mut count = 0usize;
            for &m in b.cells.iter() {
                if m != 0 {
                    count += 1;
                    if first == 0 {
                        first = m;
                    }
                }
            }
            if count > 0 {
                self.add_brick(k, count, first, density, density_scale);
            }
        }
    }

    /// Calibrate `seat`, `need`, and `free` on an intact building so it stands as designed.
    pub fn calibrate_intact(&mut self, rules: &StructureRules) {
        let [nx, _, nz] = self.dims;
        let layer = nx * nz;
        let mut seats = vec![0u8; self.fill.len()];
        for c in layer..self.fill.len() {
            let d = c - layer;
            if self.fill[c] >= SOLID_SHARE
                && self.fill[d] >= SOLID_SHARE
                && !(self.half_y[2 * d] >= BEARS_SHARE && self.half_y[2 * d + 1] >= BEARS_SHARE)
            {
                seats[c] = 1;
            }
        }
        self.seat = Some(seats);
        let gives = self.solve(rules);
        let mut needs = vec![0.0f32; self.fill.len()];
        let mut frees = vec![0u8; self.fill.len()];
        let mut any_need = false;
        let mut any_free = false;
        for &c in &gives {
            if self.state[c] == 1 && self.fill[c] > 0.0 {
                needs[c] = (self.load[c] / (self.fill[c] as f64 * CELL_AREA)) as f32;
                any_need = true;
            } else if self.state[c] == 0 {
                frees[c] = 1;
                any_free = true;
            }
        }
        self.need = any_need.then_some(needs);
        self.free = any_free.then_some(frees);
    }

    /// Run all 5 structural sweeps and return lattice cell indices that fail (lowest layer first).
    pub fn solve(&mut self, rules: &StructureRules) -> Vec<usize> {
        let [nx, ny, nz] = self.dims;
        let layer = nx * nz;
        let total = self.fill.len();
        self.state.fill(0);
        self.load.fill(0.0);
        let mut dist = vec![-1i32; total];
        let mut root = vec![0usize; total];
        let mut queue = vec![0usize; layer];

        let bears = |c: usize| -> bool {
            self.half_y[2 * c] >= BEARS_SHARE && self.half_y[2 * c + 1] >= BEARS_SHARE
        };
        let across_x = |c: usize, d: usize| -> bool {
            self.half_x[2 * c + 1] >= SOLID_SHARE && self.half_x[2 * d] >= SOLID_SHARE
        };
        let across_z = |c: usize, d: usize| -> bool {
            self.half_z[2 * c + 1] >= SOLID_SHARE && self.half_z[2 * d] >= SOLID_SHARE
        };
        let across_y = |c: usize, d: usize| -> bool {
            self.half_y[2 * c + 1] >= SOLID_SHARE && self.half_y[2 * d] >= SOLID_SHARE
        };

        // 1. Bottom-up: standing cells + horizontal cantilever BFS.
        for j in 0..ny {
            let base = layer * j;
            let mut head = 0usize;
            let mut tail = 0usize;
            for c in base..(base + layer) {
                if self.fill[c] < SOLID_SHARE {
                    continue;
                }
                let mat = self.matter[c] as usize;
                let stands = j == 0
                    || (self.state[c - layer] != 0
                        && (bears(c - layer)
                            || self.seat.as_ref().is_some_and(|s| s[c] != 0)
                            || (rules.rests && rules.strength[mat].is_infinite())));
                if stands {
                    self.state[c] = 1;
                    dist[c] = 0;
                    root[c] = c;
                    queue[tail] = c;
                    tail += 1;
                }
            }
            while head < tail {
                let c = queue[head];
                head += 1;
                let r = c - base;
                let i = r % nx;
                let k = r / nx;
                let next_d = dist[c] + 1;
                let neighbors = [
                    (i > 0, c.wrapping_sub(1), 0u8),
                    (i + 1 < nx, c + 1, 1u8),
                    (k > 0, c.wrapping_sub(nx), 2u8),
                    (k + 1 < nz, c + nx, 3u8),
                ];
                for (valid, d, dir) in neighbors {
                    if !valid || dist[d] >= 0 || self.fill[d] < SOLID_SHARE {
                        continue;
                    }
                    if next_d > rules.span[self.matter[d] as usize] {
                        continue;
                    }
                    let linked = match dir {
                        0 => across_x(d, c),
                        1 => across_x(c, d),
                        2 => across_z(d, c),
                        _ => across_z(c, d),
                    };
                    if !linked {
                        continue;
                    }
                    dist[d] = next_d;
                    root[d] = root[c];
                    self.state[d] = 2;
                    queue[tail] = d;
                    tail += 1;
                }
            }
        }

        // 2. Top-down: hanging stubs held from above.
        for j in (0..ny.saturating_sub(1)).rev() {
            let base = layer * j;
            for c in base..(base + layer) {
                if self.fill[c] < SOLID_SHARE || self.state[c] != 0 || self.state[c + layer] == 0 {
                    continue;
                }
                let drop = if self.state[c + layer] == 3 {
                    dist[c + layer] + 1
                } else {
                    1
                };
                if drop <= rules.span[self.matter[c] as usize] {
                    self.state[c] = 3;
                    dist[c] = drop;
                }
            }
        }

        // 3. Load propagation: own weight + hanging upward, then cantilever/standing downward.
        for j in 0..ny {
            let base = layer * j;
            if j == 0 {
                for c in 0..layer {
                    self.load[c] = if self.state[c] != 0 { self.mass[c] * GRAVITY } else { 0.0 };
                }
            }
            if j + 1 < ny {
                for c in (base + layer)..(base + 2 * layer) {
                    self.load[c] = if self.state[c] != 0 { self.mass[c] * GRAVITY } else { 0.0 };
                }
                for c in base..(base + layer) {
                    if self.state[c] == 3 {
                        self.load[c + layer] += self.load[c];
                    }
                }
            }
        }
        for j in (0..ny).rev() {
            let base = layer * j;
            for c in base..(base + layer) {
                if self.state[c] == 2 {
                    self.load[root[c]] += self.load[c];
                }
            }
            if j > 0 {
                for c in base..(base + layer) {
                    if self.state[c] == 1 {
                        self.load[c - layer] += self.load[c];
                    }
                }
            }
        }

        // 4. Connected-component slender tipping check (Sessions 82–83).
        let mut part: Vec<usize> = (0..total).collect();
        let find = |mut c: usize, p: &mut [usize]| -> usize {
            while p[c] != c {
                p[c] = p[p[c]];
                c = p[c];
            }
            c
        };
        let join = |a: usize, b: usize, p: &mut [usize]| {
            let ra = find(a, p);
            let rb = find(b, p);
            if ra != rb {
                let hi = ra.max(rb);
                let lo = ra.min(rb);
                p[hi] = lo;
            }
        };
        for j in 0..ny {
            let base = layer * j;
            for c in base..(base + layer) {
                if self.state[c] == 0 {
                    continue;
                }
                let r = c - base;
                let i = r % nx;
                if i + 1 < nx && self.state[c + 1] != 0 && across_x(c, c + 1) {
                    join(c, c + 1, &mut part);
                }
                if r + nx < layer && self.state[c + nx] != 0 && across_z(c, c + nx) {
                    join(c, c + nx, &mut part);
                }
                if j + 1 < ny && self.state[c + layer] != 0 && across_y(c, c + layer) {
                    join(c, c + layer, &mut part);
                }
            }
        }

        let mut sums: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        let mut tips: FxHashMap<usize, usize> = FxHashMap::default();
        for j in (0..ny).rev() {
            let base = layer * j;
            if !rules.no_tip {
                let mut boxes: FxHashMap<usize, [usize; 4]> = FxHashMap::default();
                for c in base..(base + layer) {
                    if self.state[c] != 1 || !bears(c) {
                        continue;
                    }
                    let comp = find(c, &mut part);
                    let r = c - base;
                    let i = r % nx;
                    let k = r / nx;
                    boxes
                        .entry(comp)
                        .and_modify(|b| {
                            b[0] = b[0].min(i);
                            b[1] = b[1].max(i + 1);
                            b[2] = b[2].min(k);
                            b[3] = b[3].max(k + 1);
                        })
                        .or_insert([i, i + 1, k, k + 1]);
                }
                for (comp, b) in boxes {
                    if let Some(&s) = sums.get(&comp) {
                        if s[0] > 0.0 {
                            let x = s[1] / s[0];
                            let z = s[2] / s[0];
                            if x < b[0] as f64 || x > b[1] as f64 || z < b[2] as f64 || z > b[3] as f64 {
                                tips.insert(comp, j);
                            }
                        }
                    }
                }
            }
            for c in base..(base + layer) {
                if self.state[c] == 0 {
                    continue;
                }
                let comp = find(c, &mut part);
                let r = c - base;
                let i = r % nx;
                let k = r / nx;
                let entry = sums.entry(comp).or_insert([0.0; 3]);
                entry[0] += self.mass[c];
                entry[1] += self.mass[c] * (i as f64 + 0.5);
                entry[2] += self.mass[c] * (k as f64 + 0.5);
            }
        }
        self.tipped = tips.values().copied().min();

        // 5. Flood-keep calibrated `free` or infinite-strength decor touching holding cells.
        let keep = if self.free.is_some() || rules.rests {
            let mut kmap = vec![0u8; total];
            let mut flood = Vec::new();
            let can_keep = |d: usize, km: &[u8]| -> bool {
                km[d] == 0
                    && self.state[d] == 0
                    && self.fill[d] >= SOLID_SHARE
                    && (self.free.as_ref().is_some_and(|f| f[d] != 0)
                        || (rules.rests && rules.strength[self.matter[d] as usize].is_infinite()))
            };
            let push_neighbors = |c: usize, km: &mut [u8], fl: &mut Vec<usize>| {
                let r = c % layer;
                let i = r % nx;
                let k = r / nx;
                let j = c / layer;
                if i > 0 && can_keep(c - 1, km) { km[c - 1] = 1; fl.push(c - 1); }
                if i + 1 < nx && can_keep(c + 1, km) { km[c + 1] = 1; fl.push(c + 1); }
                if k > 0 && can_keep(c - nx, km) { km[c - nx] = 1; fl.push(c - nx); }
                if k + 1 < nz && can_keep(c + nx, km) { km[c + nx] = 1; fl.push(c + nx); }
                if j > 0 && can_keep(c - layer, km) { km[c - layer] = 1; fl.push(c - layer); }
                if j + 1 < ny && can_keep(c + layer, km) { km[c + layer] = 1; fl.push(c + layer); }
            };
            for c in 0..total {
                if self.state[c] != 0 {
                    push_neighbors(c, &mut kmap, &mut flood);
                }
            }
            let mut head = 0usize;
            while head < flood.len() {
                let c = flood[head];
                head += 1;
                push_neighbors(c, &mut kmap, &mut flood);
            }
            Some(kmap)
        } else {
            None
        };

        // Collect all failing cells (lowest layer first).
        let mut out = Vec::new();
        for j in 0..ny {
            let base = layer * j;
            for c in base..(base + layer) {
                if self.fill[c] >= SOLID_SHARE && self.state[c] == 0 {
                    if keep.as_ref().is_none_or(|km| km[c] == 0) {
                        out.push(c);
                    }
                } else if self.state[c] == 1 {
                    let comp = find(c, &mut part);
                    let tipped_here = tips.get(&comp).copied() == Some(j);
                    let cal_need = self
                        .need
                        .as_ref()
                        .map_or(0.0, |n| (n[c] as f64) * rules.margin);
                    let limit = rules.strength[self.matter[c] as usize].max(cal_need);
                    if tipped_here || self.load[c] > limit * (self.fill[c] as f64) * CELL_AREA {
                        out.push(c);
                    }
                }
            }
        }
        out
    }

    /// Pack the first `most` failing cells into a [`StructureWave`] mask for fracturing.
    pub fn build_wave(&self, failing: &[usize], most: usize) -> StructureWave {
        let count = failing.len().min(most);
        let mut cells = vec![0u8; self.fill.len()];
        let mut center = [0.0f64; 3];
        for &c in &failing[..count] {
            cells[c] = 1;
            let p = self.center_voxels(c);
            for a in 0..3 {
                center[a] += p[a] / (count.max(1) as f64);
            }
        }
        let mut radius = 0.0f64;
        for &c in &failing[..count] {
            let p = self.center_voxels(c);
            let d = ((p[0] - center[0]).powi(2)
                + (p[1] - center[1]).powi(2)
                + (p[2] - center[2]).powi(2))
            .sqrt();
            radius = radius.max(d);
        }
        StructureWave {
            mask: FractureMask { dims: self.dims, cells },
            count,
            center_voxels: center,
            radius_voxels: radius,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_math::IVec3;

    #[test]
    fn structure_net_holds_intact_building_and_fails_when_sapped_or_notched() {
        let palette = Palette::new();
        let brick = palette.material_index("brick").unwrap();
        let rules = StructureRules::from_palette(&palette);

        // 2x4x2 cell (64x128x64 voxels) masonry tower.
        let mut vol = SparseVolume::new(IVec3::new(64, 128, 64));
        for bz in 0..4u32 {
            for by in 0..8u32 {
                for bx in 0..4u32 {
                    vol.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
        }
        let mut net = StructureNet::new([64, 128, 64]);
        net.read_volume(&vol, &rules.density, 1.0);
        let intact_fails = net.solve(&rules);
        assert!(intact_fails.is_empty(), "intact tower should stand");

        // Sap the entire ground layer (by = 0..2).
        for bz in 0..4u32 {
            for by in 0..2u32 {
                for bx in 0..4u32 {
                    vol.uniform.remove(&BrickKey::new(bx, by, bz));
                }
            }
        }
        net.read_volume(&vol, &rules.density, 1.0);
        let sapped_fails = net.solve(&rules);
        assert!(!sapped_fails.is_empty(), "sapped tower must fail");

        // Tall overhanging L-chimney tips when its CoM leaves its base support box.
        let mut chim = SparseVolume::new(IVec3::new(128, 128, 32));
        // Narrow 1-cell base (bx=0..2, by=0..8) + heavy 3-cell upper overhang (bx=2..8, by=4..8).
        for bz in 0..2u32 {
            for by in 0..8u32 {
                for bx in 0..2u32 {
                    chim.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
            for by in 4..8u32 {
                for bx in 2..8u32 {
                    chim.set_uniform(BrickKey::new(bx, by, bz), brick);
                }
            }
        }
        let mut cnet = StructureNet::new([128, 128, 32]);
        cnet.read_volume(&chim, &rules.density, 1.0);
        let tip_fails = cnet.solve(&rules);
        assert!(cnet.tipped.is_some() && !tip_fails.is_empty(), "overhanging chimney must tip");
    }
}
