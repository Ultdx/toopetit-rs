//! A vehicle's plastic network (`plastic.ts`, phase 31.4), line for line: the crush of a crash decided by the vehicle's own structure.
//! A coarse lattice over the vehicle (cells of [`LATTICE`] voxels, 2³ bricks), each cell's fill read from its bricks' counts. A crash
//! is a rigid plane driven into the vehicle over the lattice's columns the obstacle covers: at each centimetre every column the plane
//! has reached resists by the fill f of its cell there, crushing a depth δ of it taking `CRUSH_Q · A · (f^1.5 + F0) · (1 + δ / D_REF)`
//! per metre (a crushed structure's strength as its density^1.5, Gibson and Ashby; a force rising with the depth, Campbell's), until
//! the blow's energy is spent. `f^1.5` is V8's `Math.pow` ([`tp_math::js_pow`]): the fill is an `f32`, the oracle's `Float32Array`.

use std::collections::HashSet;

use glam::DVec3;
use rustc_hash::FxHashMap;
use tp_math::{hypot3, js_pow, js_round};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::crash::DentSize;
use crate::dent::DentJob;
use crate::soft::rotate_js;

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

// ---- CrushJob (appended to plastic.rs)

/// How far behind the plane, along the lines around it, a folded cell may go past REACH (cells).
const DEEPER: usize = 96;
/// How far across a buckled cell is folded at most, how far behind the plane, across plus behind (cells).
const FOLD: i32 = 10;
const BEHIND: i32 = 16;
const REACH: i32 = 12;
/// The cells a call reads for each one of its budget.
const READS: f64 = 4.0;
/// The share of the lines an obstacle reached whose faces stop the body going on.
const HOLDING: f64 = 0.05;
/// The obstacle's surface: sampled every SHAPE voxels; how far past the contact plane a line starts looking; the sheet's slope.
const SHAPE: f64 = 8.0;
const OVERLAP: f64 = 30.0;
const TAPER: f64 = 0.7;

/// An object's pose as the oracle's `toLocal` and `toWorld` read it (`math.ts`'s arithmetic): position (m), rotation (x, y, z, w).
#[derive(Debug, Clone, Copy)]
pub struct ObjectFrame {
    pub position: DVec3,
    pub rotation: [f64; 4],
}

impl ObjectFrame {
    pub fn to_local(&self, world: DVec3) -> DVec3 {
        let q = self.rotation;
        rotate_js(world - self.position, [-q[0], -q[1], -q[2], q[3]])
    }

    pub fn to_world(&self, local: DVec3) -> DVec3 {
        self.position + rotate_js(local, self.rotation)
    }
}

/// What a crush hit, its surface read along the lines: its volume and its pose.
pub struct Obstacle<'a> {
    pub volume: &'a SparseVolume,
    pub frame: ObjectFrame,
}

/// A crush written line by line (`CrushJob`, phase 31.4): each line of voxels along the axis of the blow in the obstacle's footprint
/// whose face is in front of the plane, packed from its face inwards. Made ready in its first call (the plane, its lines). `solid`:
/// the lines sampled have not the air the plane asks for: pressed as a dent instead ([`DentJob`]).
pub struct CrushJob {
    a: usize,
    s: i32,
    b: usize,
    c: usize,
    p: [f64; 3],
    nrm: [f64; 3],
    depth: f64,
    cols: Vec<u32>,
    range: [i32; 4],
    col: usize,
    cell: u32,
    ready: bool,
    calls: u32,
    fallback: Option<DentJob>,
    pub changed: usize,
    pub lost: usize,
    pub folded: usize,
    pub solid: bool,
    landed: FxHashMap<u32, Vec<i32>>,
    faces: Vec<u32>,
    lines: u32,
    point: DVec3,
    push: DVec3,
    energy: f64,
    foot: Option<[[f64; 3]; 2]>,
    size: DentSize,
    surface: Option<Vec<f32>>,
    surface_size: [usize; 2],
    line: Vec<u8>,
    out: Vec<u8>,
    fixed: Vec<u8>,
}

/// The brick a line's cell was last read from: this call's copy of it, the volume's own cells, or its one matter.
#[derive(Clone, Copy)]
enum Last<'v> {
    Matter(u8),
    Copy(usize),
    Cells(&'v [u8; BRICK_CELLS]),
}

/// One call's lines: the volume read, this call's copies of the bricks it wrote (each once a call, in the order first written), the
/// line's cell, the cost so far.
struct Lines<'v, 'j> {
    vol: &'v SparseVolume,
    a: usize,
    b: usize,
    c: usize,
    s: i32,
    n: i32,
    dims: [i32; 3],
    cell: [i32; 3],
    copies: Vec<(u32, Box<[u8; BRICK_CELLS]>)>,
    copy_at: FxHashMap<u32, usize>,
    last_key: i64,
    last: Last<'v>,
    visited: f64,
    changed: usize,
    landed: &'j mut FxHashMap<u32, Vec<i32>>,
    last_u: i32,
    last_w: i32,
    last_k: i32,
}

impl Lines<'_, '_> {
    #[inline]
    fn key(&self) -> u32 {
        BrickKey::new((self.cell[0] >> 4) as u32, (self.cell[1] >> 4) as u32, (self.cell[2] >> 4) as u32).0
    }

    #[inline]
    fn index(&self) -> usize {
        ((self.cell[0] & 15) + 16 * ((self.cell[1] & 15) + 16 * (self.cell[2] & 15))) as usize
    }

    /// The cell at `x` along the axis of the current line.
    fn read(&mut self, x: i32) -> u8 {
        self.cell[self.a] = x;
        let kk = self.key();
        if i64::from(kk) != self.last_key {
            self.last_key = i64::from(kk);
            self.last = match self.copy_at.get(&kk) {
                Some(&i) => Last::Copy(i),
                None => {
                    let u = self.vol.uniform_at(BrickKey(kk));
                    if u != 0 {
                        Last::Matter(u)
                    } else {
                        match self.vol.bricks.get(&BrickKey(kk)) {
                            Some(b) => Last::Cells(&b.cells),
                            None => Last::Matter(0),
                        }
                    }
                }
            };
        }
        let i = self.index();
        match self.last {
            Last::Matter(m) => m,
            Last::Copy(c) => self.copies[c].1[i],
            Last::Cells(c) => c[i],
        }
    }

    /// The cell at `x` along the line written in this call's copy of its brick.
    fn write(&mut self, x: i32, m: u8) {
        self.cell[self.a] = x;
        let kk = self.key();
        let at = match self.copy_at.get(&kk) {
            Some(&i) => i,
            None => {
                let cells = match self.vol.bricks.get(&BrickKey(kk)) {
                    Some(b) => b.cells.to_box(),
                    None => Box::new([self.vol.uniform_at(BrickKey(kk)); BRICK_CELLS]),
                };
                self.copies.push((kk, cells));
                self.copy_at.insert(kk, self.copies.len() - 1);
                if i64::from(kk) == self.last_key {
                    self.last_key = -1;
                }
                self.copies.len() - 1
            }
        };
        let i = self.index();
        self.copies[at].1[i] = m;
        self.visited += 4.0;
    }

    /// A cell put at `kx` of line (uu, ww) when it is air there; kept there for the rest of the job.
    fn place(&mut self, uu: i32, ww: i32, kx: i32, m: u8, u: i32, w: i32) -> bool {
        let x = if self.s > 0 { kx } else { self.n - 1 - kx };
        self.cell[self.b] = uu;
        self.cell[self.c] = ww;
        let free = self.read(x) == 0;
        self.visited += 2.0;
        if free {
            self.write(x, m);
            self.changed += 1;
            self.landed.entry(uu as u32 + 65536 * ww as u32).or_default().push(x);
            (self.last_u, self.last_w, self.last_k) = (uu, ww, kx);
        }
        self.cell[self.b] = u;
        self.cell[self.c] = w;
        free
    }

    /// A buckled cell folded into a neighbouring line's air behind the plane (`fold`): where the line's last went, then the nearest
    /// across within FOLD cells and REACH in all, then further back along the lines around it where matter closes the air.
    fn fold(&mut self, kx: i32, m: u8, u: i32, w: i32) -> bool {
        let n = self.n;
        if self.last_u >= 0 && self.last_k + 1 >= kx && self.last_k + 1 < n && self.place(self.last_u, self.last_w, self.last_k + 1, m, u, w) {
            return true;
        }
        let (db, dc) = (self.dims[self.b], self.dims[self.c]);
        let around = |r: i32, q: i32| (u + if q == 0 { r } else if q == 1 { -r } else { 0 }, w + if q == 2 { r } else if q == 3 { -r } else { 0 });
        for d in 1..=REACH {
            for r in (d - BEHIND + 1).max(1)..=d.min(FOLD) {
                let t = d - r;
                if kx + t >= n {
                    continue;
                }
                for q in 0..4 {
                    let (uu, ww) = around(r, q);
                    if uu < 0 || ww < 0 || uu >= db || ww >= dc {
                        continue;
                    }
                    if self.place(uu, ww, kx + t, m, u, w) {
                        return true;
                    }
                }
            }
        }
        let mut r = 1;
        while r <= 8 {
            for q in 0..4 {
                let (uu, ww) = around(r, q);
                if uu < 0 || ww < 0 || uu >= db || ww >= dc {
                    continue;
                }
                self.cell[self.b] = uu;
                self.cell[self.c] = ww;
                let (mut air, mut closed) = (-1i32, false);
                let end = n.min(kx + DEEPER as i32);
                let mut k = kx + REACH;
                while k < end && !closed {
                    let full = self.read(if self.s > 0 { k } else { n - 1 - k }) != 0;
                    self.visited += 1.0;
                    if !full && air < 0 {
                        air = k;
                    } else if full && air >= 0 {
                        closed = true;
                    }
                    k += 1;
                }
                self.cell[self.b] = u;
                self.cell[self.c] = w;
                if closed && self.place(uu, ww, air, m, u, w) {
                    return true;
                }
            }
            r *= 2;
        }
        false
    }
}

impl CrushJob {
    /// `point` (m, in the object) the contact, `push` (in the object) the blow's way into it, `energy` (J), `foot` the obstacle's
    /// bounds (world; `None`: the ground, everything across), `size` the dent for a solid block.
    pub fn new(point: DVec3, push: DVec3, energy: f64, foot: Option<[[f64; 3]; 2]>, size: DentSize) -> Self {
        Self {
            a: 0,
            s: 1,
            b: 1,
            c: 2,
            p: [point.x * 100.0, point.y * 100.0, point.z * 100.0],
            nrm: [0.0, 0.0, 1.0],
            depth: 0.0,
            cols: Vec::new(),
            range: [0; 4],
            col: 0,
            cell: 0,
            ready: false,
            calls: 0,
            fallback: None,
            changed: 0,
            lost: 0,
            folded: 0,
            solid: false,
            landed: FxHashMap::default(),
            faces: vec![0; (MOST * 100.0).ceil() as usize + 2],
            lines: 0,
            point,
            push,
            energy,
            foot,
            size,
            surface: None,
            surface_size: [0, 0],
            line: Vec::new(),
            out: Vec::new(),
            fixed: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        self.ready && self.fallback.as_ref().map_or(self.col >= self.cols.len(), DentJob::done)
    }

    /// The plane's depth (voxels along the push), its axis, its brick columns and the range of its lines.
    pub fn plan(&self) -> (f64, usize, usize, [i32; 4]) {
        (self.depth, self.a, self.cols.len(), self.range)
    }

    /// The lines it reached (`lines`).
    pub fn lines(&self) -> u32 {
        self.lines
    }

    /// How far along the blow its body may go on (m) as the crush is written (`travel`).
    pub fn travel(&self) -> f64 {
        if !self.ready || self.fallback.is_some() || self.lines == 0 {
            return 0.0;
        }
        let (mut seen, mut d) = (0u32, 0usize);
        let want = (f64::from(self.lines) * HOLDING).ceil() as u32;
        while d < self.faces.len() - 1 && {
            seen += self.faces[d];
            seen < want
        } {
            d += 1;
        }
        let share = if self.cols.is_empty() { 1.0 } else { (self.col as f64 / self.cols.len() as f64).min(1.0) };
        (d as f64).min(self.depth * share) * 0.01
    }

    /// The plane along line (u, v), k: voxels along a from the side the blow comes from.
    fn plane_of(&self, n: f64, u: f64, v: f64) -> f64 {
        if self.surface.is_some() {
            self.shape_at(u + 0.5, v + 0.5) + self.depth / self.nrm[self.a].abs()
        } else {
            plane_at(self.nrm, self.p, self.a, n, u + 0.5, v + 0.5, self.depth)
        }
    }

    /// The obstacle's surface along line (u, v), k (bilinear between its samples).
    fn shape_at(&self, u: f64, v: f64) -> f64 {
        let s = self.surface.as_ref().expect("a surface");
        let [nu, nv] = self.surface_size;
        let x = (u / SHAPE).min(nu as f64 - 1.001).max(0.0);
        let y = (v / SHAPE).min(nv as f64 - 1.001).max(0.0);
        let (i, j) = (x.floor(), y.floor());
        let (f, g) = (x - i, y - j);
        let at = i as usize + nu * j as usize;
        f64::from(s[at]) * (1.0 - f) * (1.0 - g)
            + f64::from(s[at + 1]) * f * (1.0 - g)
            + f64::from(s[at + nu]) * (1.0 - f) * g
            + f64::from(s[at + nu + 1]) * f * g
    }

    /// What it hit seen along the lines (`readSurface`): from a little inside the plane out towards it, the first of its matter; then
    /// the sheet's slope around it (a chamfer, both ways).
    fn read_surface(&mut self, dims: [i32; 3], frame: &ObjectFrame, o: &Obstacle<'_>) {
        let (a, s, b, c) = (self.a, self.s, self.b, self.c);
        let n = f64::from(dims[a]);
        let nu = (f64::from(dims[b]) / SHAPE).ceil() as usize + 1;
        let nv = (f64::from(dims[c]) / SHAPE).ceil() as usize + 1;
        let mut surf = vec![-1e6f32; nu * nv];
        let range = MOST * 100.0 + OVERLAP;
        let nd = [o.volume.dims.x, o.volume.dims.y, o.volume.dims.z];
        for j in 0..nv {
            for i in 0..nu {
                let (u, v) = (i as f64 * SHAPE, j as f64 * SHAPE);
                let k0 = plane_at(self.nrm, self.p, a, n, u, v, 0.0) + OVERLAP;
                let mut q = [0.0f64; 3];
                q[a] = if s > 0 { k0 } else { n - 1.0 - k0 };
                q[b] = u;
                q[c] = v;
                let from = o.frame.to_local(frame.to_world(DVec3::new(q[0] * 0.01, q[1] * 0.01, q[2] * 0.01)));
                q[a] += if s > 0 { -range } else { range };
                let to = o.frame.to_local(frame.to_world(DVec3::new(q[0] * 0.01, q[1] * 0.01, q[2] * 0.01)));
                let steps = (range / 2.0).ceil();
                let mut t = 0.0;
                while t <= steps {
                    let f = t / steps;
                    let x = ((from.x + (to.x - from.x) * f) * 100.0).floor();
                    let y = ((from.y + (to.y - from.y) * f) * 100.0).floor();
                    let z = ((from.z + (to.z - from.z) * f) * 100.0).floor();
                    t += 1.0;
                    if x < 0.0 || y < 0.0 || z < 0.0 || x >= f64::from(nd[0]) || y >= f64::from(nd[1]) || z >= f64::from(nd[2]) {
                        continue;
                    }
                    if o.volume.get(x as i32, y as i32, z as i32) == 0 {
                        continue;
                    }
                    surf[i + nu * j] = (k0 - range * f) as f32;
                    break;
                }
            }
        }
        // (a chamfer: each sample at most TAPER voxels along the blow per voxel across below the highest around it, both ways)
        let drop = SHAPE * TAPER;
        let diag = drop * 1.414;
        let (nu_i, nv_i) = (nu as i64, nv as i64);
        for pass in 0..2 {
            let sign: i64 = if pass == 1 { -1 } else { 1 };
            let mut j: i64 = if pass == 1 { nv_i - 1 } else { 0 };
            while j >= 0 && j < nv_i {
                let mut i: i64 = if pass == 1 { nu_i - 1 } else { 0 };
                while i >= 0 && i < nu_i {
                    let at = i + nu_i * j;
                    let g = |k: i64| f64::from(surf[k as usize]);
                    let mut best = g(at);
                    if i - sign >= 0 && i - sign < nu_i {
                        best = best.max(g(at - sign) - drop);
                    }
                    if j - sign >= 0 && j - sign < nv_i {
                        best = best.max(g(at - sign * nu_i) - drop);
                        if i - sign >= 0 && i - sign < nu_i {
                            best = best.max(g(at - sign * nu_i - sign) - diag);
                        }
                        if i + sign >= 0 && i + sign < nu_i {
                            best = best.max(g(at - sign * nu_i + sign) - diag);
                        }
                    }
                    surf[at as usize] = best as f32;
                    i += sign;
                }
                j += sign;
            }
        }
        self.surface = Some(surf);
        self.surface_size = [nu, nv];
    }

    /// The plane, the brick columns, solid or not (`prepare`).
    fn prepare(&mut self, vol: &SparseVolume, frame: &ObjectFrame, net: &PlasticNet, obstacle: Option<&Obstacle<'_>>) {
        self.ready = true;
        let dims = [vol.dims.x, vol.dims.y, vol.dims.z];
        let push = self.push;
        let l = hypot3(push.x, push.y, push.z);
        let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
        let nrm = [push.x / l, push.y / l, push.z / l];
        let a = if nrm[0].abs() >= nrm[1].abs() && nrm[0].abs() >= nrm[2].abs() {
            0
        } else if nrm[1].abs() >= nrm[2].abs() {
            1
        } else {
            2
        };
        let s = if nrm[a] >= 0.0 { 1 } else { -1 };
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let n = dims[a];
        let (nu, nv) = (net.n[b], net.n[c]);
        (self.a, self.s, self.b, self.c, self.nrm) = (a, s, b, c, nrm);
        // (the footprint: the lattice's columns the obstacle's bounds cover across the blow, their corners in the object's voxels)
        let (mut lo, mut hi) = ([0.0f64; 3], [f64::from(dims[0]), f64::from(dims[1]), f64::from(dims[2])]);
        if let Some(foot) = self.foot {
            lo = [f64::INFINITY; 3];
            hi = [f64::NEG_INFINITY; 3];
            for k in 0..8 {
                let q = frame.to_local(DVec3::new(foot[k & 1][0], foot[(k >> 1) & 1][1], foot[k >> 2][2]));
                for e in 0..3 {
                    lo[e] = lo[e].min(q[e] * 100.0);
                    hi[e] = hi[e].max(q[e] * 100.0);
                }
            }
        }
        let lat = LATTICE as f64;
        let mut mask = vec![0u8; nu * nv];
        let (mut i0, mut i1) = ((lo[b] / lat).floor().max(0.0), (hi[b] / lat).floor().min(nu as f64 - 1.0));
        let (mut j0, mut j1) = ((lo[c] / lat).floor().max(0.0), (hi[c] / lat).floor().min(nv as f64 - 1.0));
        let mut j = j0;
        while j <= j1 {
            let mut i = i0;
            while i <= i1 {
                mask[i as usize + nu * j as usize] = 1;
                i += 1.0;
            }
            j += 1.0;
        }
        if let Some(o) = obstacle {
            self.read_surface(dims, frame, o);
            let depth = net.plane(a, self.p, nrm, self.energy, None, Some(&|u, v| self.shape_at(u, v)));
            self.depth = depth;
            // (the lines it gets to, and no others)
            let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            let [su, sv] = self.surface_size;
            let reach = self.depth / nrm[a].abs();
            let surf = self.surface.as_ref().expect("a surface");
            for jj in 0..sv {
                for ii in 0..su {
                    if f64::from(surf[ii + su * jj]) + reach >= 0.0 {
                        x0 = x0.min(ii as f64);
                        x1 = x1.max(ii as f64);
                        y0 = y0.min(jj as f64);
                        y1 = y1.max(jj as f64);
                    }
                }
            }
            lo[b] = (x0 - 1.0) * SHAPE;
            hi[b] = (x1 + 1.0) * SHAPE;
            lo[c] = (y0 - 1.0) * SHAPE;
            hi[c] = (y1 + 1.0) * SHAPE;
            if !x0.is_finite() {
                (lo[b], hi[b], lo[c], hi[c]) = (0.0, 0.0, 0.0, 0.0);
            }
            (i0, i1, j0, j1) = (0.0, nu as f64 - 1.0, 0.0, nv as f64 - 1.0);
        } else {
            self.depth = net.plane(a, self.p, nrm, self.energy, Some(&mask), None);
        }
        // (its brick columns, the nearest to the point first)
        let u0 = lo[b].max(i0 * lat).floor().max(0.0) as i32;
        let u1 = f64::from(dims[b]).min(hi[b].ceil()).min((i1 + 1.0) * lat) as i32;
        let v0 = lo[c].max(j0 * lat).floor().max(0.0) as i32;
        let v1 = f64::from(dims[c]).min(hi[c].ceil()).min((j1 + 1.0) * lat) as i32;
        self.range = [u0, u1, v0, v1];
        let mut list: Vec<(f64, u32)> = Vec::new();
        let mut bv = v0 >> 4;
        while bv * 16 < v1 {
            let mut bu = u0 >> 4;
            while bu * 16 < u1 {
                let (du, dv) = (f64::from(bu * 16 + 8) - self.p[b], f64::from(bv * 16 + 8) - self.p[c]);
                list.push((du * du + dv * dv, bu as u32 + 65536 * bv as u32));
                bu += 1;
            }
            bv += 1;
        }
        list.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        self.cols = list.into_iter().map(|e| e.1).collect();
        // (solid? the middle lines of the nearest brick columns with matter in front of the plane, 16 at most: the air their windows
        // hold against the crush the plane asks of them; less than half: a solid block)
        let mut q = [0i32; 3];
        let get = |q: &mut [i32; 3], k: i32| {
            q[a] = if s > 0 { k } else { n - 1 - k };
            vol.get(q[0], q[1], q[2])
        };
        let (mut want, mut room, mut seen) = (0.0f64, 0.0f64, 0);
        for &id in &self.cols {
            if seen >= 16 {
                break;
            }
            let u = (u1 - 1).min(u0.max((id & 65535) as i32 * 16 + 8));
            let v = (v1 - 1).min(v0.max((id >> 16) as i32 * 16 + 8));
            let big_k = self.plane_of(f64::from(n), f64::from(u), f64::from(v));
            q[b] = u;
            q[c] = v;
            let (mut face, mut k) = (-1i32, 0i32);
            while f64::from(k) < big_k && face < 0 {
                if get(&mut q, k) != 0 {
                    face = k;
                }
                k += 1;
            }
            if face < 0 {
                continue;
            }
            seen += 1;
            let shift = js_round(big_k - f64::from(face));
            let (mut air, mut trail) = (0.0f64, 0.0f64);
            let end = f64::from(n - 1).min(f64::from(face) + shift + 2.0 * lat);
            while f64::from(k) <= end {
                if get(&mut q, k) != 0 {
                    trail = 0.0;
                } else {
                    air += 1.0;
                    trail += 1.0;
                }
                k += 1;
            }
            let mut closed = trail == 0.0;
            while k < n && !closed {
                closed = get(&mut q, k) != 0;
                k += 1;
            }
            if !closed {
                air -= trail;
            }
            want += shift;
            room += air.min(shift);
        }
        self.solid = want > 0.0 && room < 0.5 * want;
        if self.solid {
            self.fallback = Some(DentJob::new(dims, self.point, push, self.size));
        }
    }

    /// The next lines, READS · `budget` cells read at most (`step`): the bricks they changed (copies, each written once a call). Its
    /// first call prepares it alone. `vol` the body's volume (its earlier writes made by the caller), `frame` its pose, `net` its
    /// plastic network (refreshed by the caller after each write), `obstacle` what it hit.
    pub fn step(
        &mut self,
        vol: &SparseVolume,
        frame: &ObjectFrame,
        net: &PlasticNet,
        obstacle: Option<&Obstacle<'_>>,
        budget: usize,
    ) -> Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)> {
        if !self.ready {
            self.prepare(vol, frame, net, obstacle);
            return Vec::new();
        }
        if let Some(f) = self.fallback.as_mut() {
            let writes = f.step(vol, budget);
            self.changed = f.changed;
            return writes;
        }
        let dims = [vol.dims.x, vol.dims.y, vol.dims.z];
        let (a, s, b, c) = (self.a, self.s, self.b, self.c);
        let [u0, u1, v0, v1] = self.range;
        let n = dims[a];
        let len = n as usize;
        if self.line.len() < len {
            self.line = vec![0; 2 * len];
            self.out = vec![0; 2 * len];
            self.fixed = vec![0; 2 * len];
        }
        let mut line = std::mem::take(&mut self.line);
        let mut out = std::mem::take(&mut self.out);
        let mut fixed = std::mem::take(&mut self.fixed);
        self.calls += 1;
        let most = READS * budget as f64 * (f64::from(self.calls) / 4.0).min(1.0);
        let mut landed = std::mem::take(&mut self.landed);
        let mut lines = Lines {
            vol,
            a,
            b,
            c,
            s,
            n,
            dims,
            cell: [0; 3],
            copies: Vec::new(),
            copy_at: FxHashMap::default(),
            last_key: -1,
            last: Last::Matter(0),
            visited: 0.0,
            changed: 0,
            landed: &mut landed,
            last_u: -1,
            last_w: -1,
            last_k: -1,
        };
        let at = |k: i32| if s > 0 { k } else { n - 1 - k };
        let (mut lost, mut folded) = (0usize, 0usize);
        while self.col < self.cols.len() && lines.visited < most {
            let cid = self.cols[self.col];
            let u = (cid & 65535) as i32 * 16 + (self.cell & 15) as i32;
            let w = (cid >> 16) as i32 * 16 + (self.cell >> 4) as i32;
            self.cell += 1;
            if self.cell == 256 {
                self.cell = 0;
                self.col += 1;
            }
            if u < u0 || u >= u1 || w < v0 || w >= v1 {
                continue;
            }
            let big_k = self.plane_of(f64::from(n), f64::from(u), f64::from(w));
            if big_k < 1.0 {
                continue;
            }
            let got = lines.landed.get(&(u as u32 + 65536 * w as u32)).cloned();
            lines.cell[b] = u;
            lines.cell[c] = w;
            lines.last_u = -1;
            // (the cells folded into this line by the job: fixed while it is read)
            if let Some(got) = &got {
                for &x in got {
                    fixed[at(x) as usize] = 1;
                }
            }
            // (the line from the side the blow comes from, read to its face (none past the plane), then a window behind it)
            let (mut face, mut shift) = (-1i32, 0.0f64);
            let mut limit = (n - 1).min(big_k.floor() as i32);
            let mut k = 0;
            while k <= limit {
                let m = lines.read(at(k));
                line[k as usize] = m;
                lines.visited += 1.0;
                if m != 0 && fixed[k as usize] == 0 && face < 0 {
                    face = k;
                    shift = js_round(big_k - f64::from(k));
                    limit = (n - 1).min(k + shift as i32 + 2 * LATTICE as i32);
                }
                k += 1;
            }
            let mut front = face;
            'crush: {
                if !(face >= 0 && shift >= 1.0) {
                    break 'crush;
                }
                // (the window's air after its last matter is the body's own only if matter closes it further on)
                if line[limit as usize] == 0 {
                    let mut closed = false;
                    let mut k = limit + 1;
                    while k < n && !closed {
                        closed = lines.read(at(k)) != 0;
                        lines.visited += 1.0;
                        k += 1;
                    }
                    if !closed {
                        while line[limit as usize] == 0 {
                            limit -= 1;
                        }
                    }
                }
                // (crushed only as far as the window's air lets it: a wall along the blow with no air of its own buckles, its front
                // cells folded into a neighbouring line's air behind the plane)
                let mut air = (face..=limit).filter(|&k| line[k as usize] == 0).count() as i32;
                lines.visited += f64::from(2 * (limit - face));
                if f64::from(air) < shift {
                    let from = face;
                    let need = shift as i32 - air;
                    let mut k = face;
                    while k <= limit && f64::from(face + air) < f64::from(from) + shift {
                        if line[k as usize] == 0 || fixed[k as usize] != 0 {
                            k += 1;
                            continue;
                        }
                        let into = (n - 1).min((k + need).max(big_k.ceil() as i32));
                        if k > face || !lines.fold(into, line[k as usize], u, w) {
                            break;
                        }
                        lines.write(at(k), 0);
                        lines.changed += 1;
                        folded += 1;
                        line[k as usize] = 0;
                        face = k + 1;
                        while face <= limit && (line[face as usize] == 0 || fixed[face as usize] != 0) {
                            if line[face as usize] == 0 {
                                air -= 1;
                            }
                            face += 1;
                        }
                        k += 1;
                    }
                    front = face;
                    if face > limit {
                        front = -1;
                        break 'crush;
                    }
                    shift = (f64::from(from) + shift - f64::from(face)).min(f64::from(air));
                    if shift < 1.0 {
                        break 'crush;
                    }
                }
                // (packed: each cell of matter at the next free place or its own, from the face pushed by the shift)
                let sh = shift as i32;
                let (mut pos, mut end, mut moved) = (face + sh, limit, 0);
                for k in face..=limit {
                    out[k as usize] = if fixed[k as usize] != 0 { line[k as usize] } else { 0 };
                }
                for k in face..=limit {
                    let m = line[k as usize];
                    if m == 0 || fixed[k as usize] != 0 {
                        continue;
                    }
                    while pos <= limit && fixed[pos as usize] != 0 {
                        pos += 1;
                    }
                    if k >= pos {
                        out[k as usize] = m;
                        end = k;
                        break;
                    }
                    if pos > limit {
                        lost += 1;
                        continue;
                    }
                    out[pos as usize] = m;
                    pos += 1;
                    moved += 1;
                }
                if moved > 0 {
                    for k in face..=end {
                        if out[k as usize] != line[k as usize] {
                            lines.write(at(k), out[k as usize]);
                            lines.changed += 1;
                        }
                    }
                }
                front = face + if moved > 0 { sh } else { 0 };
            }
            if let Some(got) = &got {
                for &x in got {
                    fixed[at(x) as usize] = 0;
                }
            }
            // (where its face was left, along the plane's way)
            if front >= 0 {
                let d = (self.depth - (big_k - f64::from(front)) * self.nrm[a].abs()).floor().min((self.faces.len() - 1) as f64).max(0.0);
                self.faces[d as usize] += 1;
                self.lines += 1;
            }
        }
        self.changed += lines.changed;
        self.lost += lost;
        self.folded += folded;
        let writes = lines.copies.into_iter().map(|(k, cells)| (BrickKey(k), cells)).collect();
        self.landed = landed;
        self.line = line;
        self.out = out;
        self.fixed = fixed;
        writes
    }
}
