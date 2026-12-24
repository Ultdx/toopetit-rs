//! The oracle's `FractureJob` (`fracture.ts`, phase 33.3 and session 87) line for line, and the plan's primitives it reads: what a
//! [`FracturePlan`] breaks of a volume, by bricks in the order of their keys, in units of work a call (1 for a brick of one matter
//! that goes whole, [`WHOLE_BRICK`] for a detailed one, [`CELL_BRICK`] for one read cell by cell). Pure: the volume is only read; the
//! job gives its pieces (in the order they were first met, the oracle's `Map`), its writes (what `writeBricks` takes) and its island
//! seeds (the cells that leave beside a cell that stays, within each brick, then across the faces of the bricks written).
//!
//! Each brick's read depends on the plan alone, never on another brick's (the oracle's rule): a call decides the bricks it may reach
//! on all threads, then takes them in their order until its units are spent, the same pieces, writes and seeds as one by one.
//! Not ported here (the regional objects' session): a share of a job read by generation workers (`part`, `margin`, `from`, `adopt`),
//! a regional volume's bricks generated when read (`ensure`, `beyond`, `ahead`).

use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use tp_voxel::{BRICK_CELLS, Brick, BrickKey, SparseVolume};

use crate::fracture::{CORE_KEY, EDGE_CELL, EDGE_NOISE, FractureMask, FracturePiece, FracturePlan, SPLIT_KEY};

/// What a brick read cell by cell counts for in a step's budget.
pub const CELL_BRICK: usize = 200;
/// What a detailed brick that goes whole counts for (its cells counted).
pub const WHOLE_BRICK: usize = 8;

/// The construction brick of a cell of masonry (`FractureJob.unit`, the design's `masonryUnit`, in the volume's voxels): for the cell
/// at (x, y, z) of matter m, its brick's centre and id, or `None` (not laid as a brick: cell by cell).
pub type MasonryUnit = dyn Fn(i32, i32, i32, u8) -> Option<[f64; 4]> + Send + Sync;

// (a construction brick's decision when it stays, or goes to the crater)
const UNIT_REST: i32 = -1;
const UNIT_CORE: i32 = -2;

/// An integer hash of a grid cell and a seed, as a number in [0, 1) (`draw`).
#[inline]
pub fn draw_hash(i: i32, j: i32, k: i32, seed: u32) -> f64 {
    let mut h = (i.wrapping_add(0x632b_e5ab_u32 as i32) as u32).wrapping_mul(0x9e37_79b1)
        ^ (j.wrapping_add(0x1b87_3593) as u32).wrapping_mul(0x85eb_ca6b)
        ^ (k.wrapping_add(0x27d4_eb2f) as u32).wrapping_mul(0xc2b2_ae35)
        ^ seed.wrapping_mul(0x1656_67b1);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    f64::from(h ^ (h >> 15)) / 4_294_967_296.0
}

/// The edge's noise of a rough plan (`EdgeField.at`), in [-1, 1]: a value noise on a lattice of [`EDGE_CELL`] voxels.
fn edge_noise(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    let (gx, gy, gz) = (x / EDGE_CELL, y / EDGE_CELL, z / EDGE_CELL);
    let (i, j, k) = (gx.floor() as i32, gy.floor() as i32, gz.floor() as i32);
    let mut c = [0.0f64; 8];
    for (n, v) in c.iter_mut().enumerate() {
        *v = draw_hash(i + (n & 1) as i32, j + ((n >> 1) & 1) as i32, k + (n >> 2) as i32, seed.wrapping_add(11));
    }
    let (mut fx, mut fy, mut fz) = (gx - f64::from(i), gy - f64::from(j), gz - f64::from(k));
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    fz = fz * fz * (3.0 - 2.0 * fz);
    let x0 = c[0] + (c[1] - c[0]) * fx;
    let x1 = c[2] + (c[3] - c[2]) * fx;
    let x2 = c[4] + (c[5] - c[4]) * fx;
    let x3 = c[6] + (c[7] - c[6]) * fx;
    let y0 = x0 + (x1 - x0) * fy;
    let y1 = x2 + (x3 - x2) * fy;
    2.0 * (y0 + (y1 - y0) * fz) - 1.0
}

/// The edge's factor at cell centre (x, y, z) (`edgeFactor`): 1 ± [`EDGE_NOISE`], read at the middle of the cell's sub-block of 4³.
pub fn edge_factor(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    1.0 + EDGE_NOISE * edge_noise((x / 4.0).floor() * 4.0 + 2.0, (y / 4.0).floor() * 4.0 + 2.0, (z / 4.0).floor() * 4.0 + 2.0, seed)
}

/// The seed nearest the point (`nearestSeed`): the first of equals.
#[inline]
pub fn nearest_seed(seeds: &[DVec3], p: DVec3) -> usize {
    let mut best = 0usize;
    let mut d0 = f64::INFINITY;
    for (s, q) in seeds.iter().enumerate() {
        let (dx, dy, dz) = (p.x - q.x, p.y - q.y, p.z - q.z);
        let d = dx * dx + dy * dy + dz * dz;
        if d < d0 {
            d0 = d;
            best = s;
        }
    }
    best
}

/// The seeds of the second level (`subSeeds`): for each seed within `split_reach` of the point, its `split` own ones, drawn within ±
/// its spacing around it; `None` for the others; `None` whole with no split, a mask or no reach.
pub fn sub_seeds(plan: &FracturePlan, seeds: &[DVec3]) -> Option<Vec<Option<Vec<DVec3>>>> {
    let n = plan.split;
    if n == 0 || plan.mask.is_some() || plan.reach == f64::INFINITY {
        return None;
    }
    let near = plan.split_reach.unwrap_or(plan.reach / 2.0);
    let w = plan.spacing.max(4.0);
    let p = plan.point;
    Some(
        seeds
            .iter()
            .enumerate()
            .map(|(s, q)| {
                let d = ((q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) + (q.z - p.z) * (q.z - p.z)).sqrt();
                if d > near {
                    return None;
                }
                let draw = |t: usize, a: i32| (2.0 * draw_hash(s as i32, t as i32, a, plan.seed.wrapping_add(23)) - 1.0) * w;
                Some((0..n).map(|t| DVec3::new(q.x + draw(t, 0), q.y + draw(t, 1), q.z + draw(t, 2))).collect())
            })
            .collect(),
    )
}

/// The piece of a cell of seed `j` at `p` (`pieceOf`): `j`, or its second level's (`SPLIT_KEY + 64 j + t`).
#[inline]
pub fn piece_of(subs: Option<&[Option<Vec<DVec3>>]>, j: usize, p: DVec3) -> i32 {
    match subs.and_then(|s| s[j].as_ref()) {
        Some(sub) => SPLIT_KEY + 64 * j as i32 + nearest_seed(sub, p) as i32,
        None => j as i32,
    }
}

/// How far seed `s`'s piece of a rough plan goes (`seedReach`): its reach times 1 ± rough / 2, drawn by seed.
pub fn seed_reach(plan: &FracturePlan, s: usize) -> f64 {
    if plan.rough > 0.0 && plan.reach != f64::INFINITY && plan.mask.is_none() {
        plan.reach * (1.0 + plan.rough * (draw_hash(s as i32, 7, 13, plan.seed.wrapping_add(5)) - 0.5))
    } else {
        plan.reach
    }
}

/// How far seed `s`'s piece goes at cell centre (x, y, z) (`cellReach`): its reach moved by the edge's noise.
pub fn cell_reach(plan: &FracturePlan, s: usize, x: f64, y: f64, z: f64) -> f64 {
    let r = seed_reach(plan, s);
    if plan.rough > 0.0 && plan.reach != f64::INFINITY && plan.mask.is_none() { r * edge_factor(x, y, z, plan.seed) } else { r }
}

/// The box of voxels `[x0, y0, z0, x1, y1, z1]` a plan may read and write (`planBox`): its reach grown by its rough edge, a spacing and
/// a brick; a mask's cells and a brick around; `None` for the whole object.
pub fn plan_box(plan: &FracturePlan) -> Option<[f64; 6]> {
    if let Some(mask) = &plan.mask {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let [nx, _, nz] = mask.dims;
        for (c, &m) in mask.cells.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let (i, k, j) = ((c % nx) as f64, ((c / nx) % nz) as f64, (c / (nx * nz)) as f64);
            b[0] = b[0].min(i * 32.0);
            b[1] = b[1].min(j * 32.0);
            b[2] = b[2].min(k * 32.0);
            b[3] = b[3].max(i * 32.0 + 32.0);
            b[4] = b[4].max(j * 32.0 + 32.0);
            b[5] = b[5].max(k * 32.0 + 32.0);
        }
        return (b[0] != f64::INFINITY).then(|| [b[0] - 16.0, b[1] - 16.0, b[2] - 16.0, b[3] + 16.0, b[4] + 16.0, b[5] + 16.0]);
    }
    let r = plan.reach * (1.0 + plan.rough / 2.0) * if plan.rough > 0.0 { 1.0 + EDGE_NOISE } else { 1.0 } + plan.spacing.max(4.0) + 16.0;
    if r == f64::INFINITY {
        return None;
    }
    let p = plan.point;
    Some([p.x - r, p.y - r, p.z - r, p.x + r, p.y + r, p.z + r])
}

/// Whether a brick lies in a cell of a plan's mask (`masked`).
#[inline]
fn masked(mask: &FractureMask, key: u32) -> bool {
    let (i, j, k) = (((key & 1023) >> 1) as usize, (((key >> 10) & 1023) >> 1) as usize, ((key >> 20) >> 1) as usize);
    i < mask.dims[0] && j < mask.dims[1] && k < mask.dims[2] && mask.cells[i + mask.dims[0] * (k + mask.dims[2] * j)] != 0
}

/// A brick seen in place: its cells, or its one matter.
#[derive(Clone, Copy)]
enum Seen<'a> {
    Cells(&'a [u8; BRICK_CELLS]),
    Uniform(u8),
}

impl Seen<'_> {
    #[inline]
    fn at(self, i: usize) -> u8 {
        match self {
            Self::Cells(c) => c[i],
            Self::Uniform(u) => u,
        }
    }
}

/// What a brick held before a write: its cells, or its one matter.
#[derive(Debug, Clone)]
pub enum BrickBefore {
    Cells(Box<[u8; BRICK_CELLS]>),
    Uniform(u8),
}

impl BrickBefore {
    #[inline]
    fn at(&self, i: usize) -> u8 {
        match self {
            Self::Cells(c) => c[i],
            Self::Uniform(u) => *u,
        }
    }
}

/// A brick of the volume as the job writes it (the oracle's `[key, after, before, gone, mass, left]`): what stays of it (`None`: it
/// is emptied), what it held, the cells that leave and the mass they take (density × cells, negative), the cells that stay.
#[derive(Debug, Clone)]
pub struct FractureWrite {
    pub key: BrickKey,
    pub after: Option<Box<[u8; BRICK_CELLS]>>,
    pub before: BrickBefore,
    pub gone: usize,
    pub mass: f64,
    pub left: usize,
}

/// What one brick of the list gives (decided alone, taken in the order of the keys).
enum Read {
    /// (no matter: nothing, no work)
    Empty,
    /// (read, nothing left it: its work only)
    Stays(usize),
    /// (whole, to a piece)
    Whole { piece: i32, before: BrickBefore, count: usize, mass: f64, work: usize },
    /// (cell by cell)
    Cells {
        pieces: Vec<(i32, Box<[u8; BRICK_CELLS]>, usize, f64)>,
        core: Option<(Box<[u8; BRICK_CELLS]>, usize, f64)>,
        rest: Option<Box<[u8; BRICK_CELLS]>>,
        before: BrickBefore,
        left: usize,
        gone: usize,
        mass: f64,
        seeds: Vec<[i32; 3]>,
    },
}

/// A fracture under way (`FractureJob`): its seeds and list at the first [`Self::step`], then `most` units of work a step.
pub struct FractureJob {
    pub plan: FracturePlan,
    /// (by entry of the palette, kg/m³ × 1e-6 per cell: the plan's `density`)
    density: Box<[f64; 256]>,
    pub done: bool,
    /// (the volume was written since the job started: what it found is not its matter any more)
    pub failed: bool,
    pub seeds: Vec<DVec3>,
    pub subs: Option<Vec<Option<Vec<DVec3>>>>,
    reach1: Option<Vec<f64>>,
    keys: Option<Vec<u32>>,
    next: usize,
    /// The pieces by key, in the order first met (the oracle's `Map`).
    pub pieces: Vec<(i32, FracturePiece)>,
    piece_at: FxHashMap<i32, usize>,
    pub writes: Vec<FractureWrite>,
    /// The cells that leave.
    pub cells: usize,
    /// The cells that leave next to matter that stays (within a reach or a mask): those found within the bricks, then from
    /// [`Self::face_at`] on, those between them.
    pub island_seeds: Vec<[i32; 3]>,
    pub face_at: usize,
    /// (the revision the volume had when its bricks were listed)
    pub revision: u64,
    /// The construction brick of a cell of masonry (`unit`), or none: cell by cell.
    pub unit: Option<std::sync::Arc<MasonryUnit>>,
}

impl FractureJob {
    /// A job of `plan`; `density` the palette's densities (kg/m³) by entry, the mass of its pieces.
    pub fn new(plan: FracturePlan, density: &[f64; 256]) -> Self {
        Self {
            plan,
            density: Box::new(*density),
            done: false,
            failed: false,
            seeds: Vec::new(),
            subs: None,
            reach1: None,
            keys: None,
            next: 0,
            pieces: Vec::new(),
            piece_at: FxHashMap::default(),
            writes: Vec::new(),
            cells: 0,
            island_seeds: Vec::new(),
            face_at: 0,
            revision: 0,
            unit: None,
        }
    }

    /// The bricks it may read (`list`, listed at its first step) and how many it has read.
    pub fn progress(&self) -> Option<(usize, usize)> {
        self.keys.as_ref().map(|k| (self.next, k.len()))
    }

    /// The box it reads and writes (`box`), `None` for the whole object.
    pub fn plan_box(&self) -> Option<[f64; 6]> {
        plan_box(&self.plan)
    }

    /// Whether it reads brick `key` or its faces (`reads`): a mask's, a brick of its cells or beside one; any other, all.
    pub fn reads(&self, key: BrickKey) -> bool {
        let Some(mask) = &self.plan.mask else { return true };
        let (x, y, z) = (key.bx() as i32, key.by() as i32, key.bz() as i32);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if x + dx >= 0
                        && y + dy >= 0
                        && z + dz >= 0
                        && masked(mask, BrickKey::new((x + dx) as u32, (y + dy) as u32, (z + dz) as u32).0)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether a chunk of 64 voxels written while it reads meets what it reads (`meets`): its box; never a mask's (a wave empties its
    /// bricks whole: what is written in them meanwhile goes with them).
    pub fn meets(&self, chunk: u32) -> bool {
        if self.plan.mask.is_some() {
            return false;
        }
        let Some(b) = self.plan_box() else { return true };
        let (cx, cy, cz) = (f64::from((chunk & 1023) * 64), f64::from(((chunk >> 10) & 1023) * 64), f64::from((chunk >> 20) * 64));
        cx < b[3] && cx + 64.0 > b[0] && cy < b[4] && cy + 64.0 > b[1] && cz < b[5] && cz + 64.0 > b[2]
    }

    /// The bricks with matter the plan reaches, in the order of their keys (`list`).
    fn list(&self, v: &SparseVolume) -> Vec<u32> {
        let p = self.plan.point;
        let r = self.plan.reach * (1.0 + self.plan.rough / 2.0) * if self.plan.rough > 0.0 { 1.0 + EDGE_NOISE } else { 1.0 };
        let within = |key: u32| {
            if let Some(mask) = &self.plan.mask {
                return masked(mask, key);
            }
            if r == f64::INFINITY {
                return true;
            }
            let mut d = 0.0;
            for (a, pa) in [p.x, p.y, p.z].into_iter().enumerate() {
                let b = f64::from((key >> (10 * a)) & 1023) * 16.0;
                let g = (b - pa).max(pa - (b + 16.0)).max(0.0);
                d += g * g;
            }
            d <= r * r
        };
        let mut out: Vec<u32> = v.bricks.keys().map(|k| k.0).filter(|&k| within(k)).collect();
        out.extend(v.uniform.iter().filter(|&(&k, &m)| m != 0 && within(k.0)).map(|(k, _)| k.0));
        out.sort_unstable();
        out
    }

    /// Its seeds and its bricks at the first call, then `most` units of work a call (the volume read as it is: `revision` its
    /// revision, the job fails once it changed). Done when [`Self::done`].
    pub fn step(&mut self, v: &SparseVolume, revision: u64, most: usize) {
        if self.done {
            return;
        }
        if self.keys.is_some() && revision != self.revision {
            self.failed = true;
            self.done = true;
            return;
        }
        if self.keys.is_none() {
            self.revision = revision;
            self.seeds = crate::fracture::fracture_seeds(v, &self.plan);
            self.subs = sub_seeds(&self.plan, &self.seeds);
            if self.plan.rough > 0.0 && self.plan.reach != f64::INFINITY && self.plan.mask.is_none() {
                self.reach1 = Some((0..self.seeds.len()).map(|s| seed_reach(&self.plan, s)).collect());
            }
            let keys = if self.seeds.is_empty() { Vec::new() } else { self.list(v) };
            self.done = keys.is_empty();
            self.keys = Some(keys);
            return;
        }
        let keys = self.keys.take().unwrap_or_default();
        let mut n = 0usize;
        // (the bricks a call may reach decided on all threads, a batch at a time; each costs at least a unit)
        while n < most && self.next < keys.len() {
            let room = most - n;
            let reach = if most == usize::MAX { room } else { room.min(256) };
            let batch = &keys[self.next..keys.len().min(self.next.saturating_add(reach))];
            let reads = crate::par_map_slice(batch, |&key| self.read(v, key));
            for (&key, read) in batch.iter().zip(reads) {
                if n >= most {
                    break;
                }
                self.next += 1;
                n += self.take(key, read);
            }
        }
        let finished = self.next >= keys.len();
        self.keys = Some(keys);
        if finished {
            self.face_at = self.island_seeds.len();
            if self.plan.reach != f64::INFINITY || self.plan.mask.is_some() {
                self.face_seeds(v);
            }
            self.done = true;
        }
    }

    /// A brick's read taken: its pieces, its write, its island seeds; the units it cost.
    fn take(&mut self, key: u32, read: Read) -> usize {
        match read {
            Read::Empty => 0,
            Read::Stays(work) => work,
            Read::Whole { piece, before, count, mass, work } => {
                let k = BrickKey(key);
                let p = self.piece(piece);
                match &before {
                    BrickBefore::Cells(c) => p.bricks.push((k, Brick { cells: c.clone().into(), revision: 0 })),
                    BrickBefore::Uniform(u) => p.uniform.push((k, *u)),
                }
                p.count += count;
                p.density_sum -= mass;
                self.cells += count;
                self.writes.push(FractureWrite { key: k, after: None, before, gone: count, mass, left: 0 });
                work
            }
            Read::Cells { pieces, core, rest, before, left, gone, mass, seeds } => {
                let k = BrickKey(key);
                self.cells += gone;
                self.island_seeds.extend(seeds);
                for (q, cells, count, m) in pieces {
                    let p = self.piece(q);
                    p.bricks.push((k, Brick { cells: cells.into(), revision: 0 }));
                    p.count += count;
                    p.density_sum += m;
                }
                if let Some((cells, count, m)) = core {
                    let p = self.piece(CORE_KEY);
                    p.bricks.push((k, Brick { cells: cells.into(), revision: 0 }));
                    p.count += count;
                    p.density_sum += m;
                }
                self.writes.push(FractureWrite { key: k, after: if left > 0 { rest } else { None }, before, gone, mass, left });
                CELL_BRICK
            }
        }
    }

    fn piece(&mut self, key: i32) -> &mut FracturePiece {
        let at = *self.piece_at.entry(key).or_insert_with(|| {
            self.pieces.push((key, FracturePiece { is_core: key == CORE_KEY, ..Default::default() }));
            self.pieces.len() - 1
        });
        &mut self.pieces[at].1
    }

    /// One brick read (`step`'s body for `key`): alone, from the plan and the volume only.
    fn read(&self, v: &SparseVolume, key: u32) -> Read {
        let k = BrickKey(key);
        let b = v.bricks.get(&k).map(|b| &b.cells);
        let u = if b.is_some() { 0 } else { v.uniform_at(k) };
        if b.is_none() && u == 0 {
            return Read::Empty;
        }
        let plan = &self.plan;
        let seeds = &self.seeds;
        let subs = self.subs.as_deref();
        let p = plan.point;
        let r2 = if plan.reach == f64::INFINITY || plan.mask.is_some() { f64::INFINITY } else { plan.reach * plan.reach };
        let rs = self.reach1.as_deref();
        let far2 = if rs.is_some() {
            let f = plan.reach * (1.0 + plan.rough / 2.0) * (1.0 + EDGE_NOISE);
            f * f
        } else {
            r2
        };
        let d = &*self.density;
        let seed = plan.seed;
        let c2 = if plan.core > 0.0 { plan.core * plan.core } else { 0.0 };
        let coarse = plan.coarse && r2 == f64::INFINITY && plan.mask.is_none();
        let (bx, by, bz) = (f64::from((key & 1023) * 16), f64::from(((key >> 10) & 1023) * 16), f64::from((key >> 20) * 16));
        let cell = |i: usize| b.map_or(u, |c| c[i]);
        let before = || b.map_or(BrickBefore::Uniform(u), |c| BrickBefore::Cells(c.to_box()));

        // (rough: the noise over the brick between the least and the most of its lattice's corners)
        let (mut lo, mut hi) = (1.0, 1.0);
        if rs.is_some() {
            let span = |o: f64| ((o + 0.5) / EDGE_CELL).floor() as i32..=((o + 15.5) / EDGE_CELL).floor() as i32 + 1;
            let (mut least, mut most) = (1.0f64, 0.0f64);
            for kk in span(bz) {
                for jj in span(by) {
                    for ii in span(bx) {
                        let dr = draw_hash(ii, jj, kk, seed.wrapping_add(11));
                        if dr < least {
                            least = dr;
                        }
                        if dr > most {
                            most = dr;
                        }
                    }
                }
            }
            lo = 1.0 + EDGE_NOISE * (2.0 * least - 1.0);
            hi = 1.0 + EDGE_NOISE * (2.0 * most - 1.0);
        }
        let unit = self.unit.as_deref();
        let mut same: i32 = -1;
        let mut whole = unit.is_none_or(|unit| !holds_units(unit, b.map(|c| &**c), u, bx as i32, by as i32, bz as i32));
        if coarse {
            same = nearest_seed(seeds, DVec3::new(bx + 8.0, by + 8.0, bz + 8.0)) as i32;
        }
        let corner = |c: usize| {
            DVec3::new(
                bx + if c & 1 != 0 { 15.5 } else { 0.5 },
                by + if c & 2 != 0 { 15.5 } else { 0.5 },
                bz + if c & 4 != 0 { 15.5 } else { 0.5 },
            )
        };
        let d2_of = |q: DVec3| (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) + (q.z - p.z) * (q.z - p.z);
        if c2 > 0.0 && !coarse && (0..8).all(|c| d2_of(corner(c)) <= c2) {
            same = CORE_KEY;
        }
        let mut c = 0;
        while c < 8 && whole && !coarse && same != CORE_KEY {
            let q = corner(c);
            let d2 = d2_of(q);
            if d2 > far2 {
                whole = false;
            } else {
                let s = nearest_seed(seeds, q);
                let pq = piece_of(subs, s, q);
                if rs.is_some_and(|rs| d2 > (rs[s] * lo) * (rs[s] * lo)) {
                    whole = false;
                } else if same < 0 {
                    same = pq;
                } else if pq != same {
                    whole = false;
                }
            }
            c += 1;
        }
        if whole {
            return match b {
                Some(cells) => {
                    let (mut count, mut g) = (0usize, 0.0f64);
                    for &m in cells.iter() {
                        if m != 0 {
                            count += 1;
                            g -= d[m as usize];
                        }
                    }
                    Read::Whole { piece: same, before: before(), count, mass: g, work: WHOLE_BRICK }
                }
                None => Read::Whole { piece: same, before: before(), count: 4096, mass: -4096.0 * d[u as usize], work: 1 },
            };
        }

        // (cell by cell: the seeds that may be the nearest of a cell of the brick)
        let mut least = f64::INFINITY;
        for q in seeds {
            let fx = (q.x - (bx + 0.5)).max(bx + 15.5 - q.x);
            let fy = (q.y - (by + 0.5)).max(by + 15.5 - q.y);
            let fz = (q.z - (bz + 0.5)).max(bz + 15.5 - q.z);
            let far = fx * fx + fy * fy + fz * fz;
            if far < least {
                least = far;
            }
        }
        let gap = |o: f64, s: f64| (o + 0.5 - s).max(s - (o + 15.5)).max(0.0);
        let near: Vec<usize> = (0..seeds.len())
            .filter(|&s| {
                let (gx, gy, gz) = (gap(bx, seeds[s].x), gap(by, seeds[s].y), gap(bz, seeds[s].z));
                gx * gx + gy * gy + gz * gz <= least
            })
            .collect();
        // (rough: no cell of it as near the point as the farthest reach of the seeds it may go to: it stays whole, nothing read)
        if let Some(rs) = rs {
            let reach = near.iter().fold(0.0f64, |r, &s| r.max(rs[s]));
            let (gx, gy, gz) = (gap(bx, p.x), gap(by, p.y), gap(bz, p.z));
            if gx * gx + gy * gy + gz * gz > (reach * hi) * (reach * hi) {
                return Read::Stays(CELL_BRICK);
            }
        }
        let mut slots: Vec<(i32, Box<[u8; BRICK_CELLS]>, usize, f64)> = Vec::new();
        let slot = |slots: &mut Vec<(i32, Box<[u8; BRICK_CELLS]>, usize, f64)>, q: i32| match slots.iter().position(|s| s.0 == q) {
            Some(i) => i,
            None => {
                slots.push((q, Box::new([0u8; BRICK_CELLS]), 0, 0.0));
                slots.len() - 1
            }
        };
        let mut factors = [0.0f64; 64];
        let mut rest: Option<Box<[u8; BRICK_CELLS]>> = None;
        let mut core: Option<(Box<[u8; BRICK_CELLS]>, usize, f64)> = None;
        let (mut left, mut gone, mut mass) = (0usize, 0usize, 0.0f64);
        let mut units: FxHashMap<u64, i32> = FxHashMap::default();
        let stay = |rest: &mut Option<Box<[u8; BRICK_CELLS]>>, i: usize, m: u8| {
            rest.get_or_insert_with(|| Box::new([0u8; BRICK_CELLS]))[i] = m;
        };
        let go_core = |core: &mut Option<(Box<[u8; BRICK_CELLS]>, usize, f64)>, i: usize, m: u8| {
            let c = core.get_or_insert_with(|| (Box::new([0u8; BRICK_CELLS]), 0, 0.0));
            c.0[i] = m;
            c.1 += 1;
            c.2 += d[m as usize];
        };
        for i in 0..BRICK_CELLS {
            let m = cell(i);
            if m == 0 {
                continue;
            }
            let (ix, iy, iz) = ((i & 15) as i32, ((i >> 4) & 15) as i32, (i >> 8) as i32);
            // (a cell of masonry: its brick's decision, made once at its centre)
            if let Some(at) = unit.and_then(|unit| unit(bx as i32 + ix, by as i32 + iy, bz as i32 + iz, m)) {
                let j = *units.entry(at[3].to_bits()).or_insert_with(|| self.unit_seed(at, far2, c2));
                if j == UNIT_REST {
                    stay(&mut rest, i, m);
                    left += 1;
                } else if j == UNIT_CORE {
                    go_core(&mut core, i, m);
                    gone += 1;
                    mass -= d[m as usize];
                } else {
                    let k = slot(&mut slots, piece_of(subs, j as usize, DVec3::new(at[0], at[1], at[2])));
                    slots[k].1[i] = m;
                    slots[k].2 += 1;
                    slots[k].3 += d[m as usize];
                    gone += 1;
                    mass -= d[m as usize];
                }
                continue;
            }
            let (x, y, z) = (bx + f64::from(ix) + 0.5, by + f64::from(iy) + 0.5, bz + f64::from(iz) + 0.5);
            let d2 = (x - p.x) * (x - p.x) + (y - p.y) * (y - p.y) + (z - p.z) * (z - p.z);
            if d2 > far2 {
                stay(&mut rest, i, m);
                left += 1;
                continue;
            }
            if d2 <= c2 {
                go_core(&mut core, i, m);
                gone += 1;
                mass -= d[m as usize];
                continue;
            }
            let (mut s, mut d0) = (0usize, f64::INFINITY);
            for (k, &j) in near.iter().enumerate() {
                let (dx, dy, dz) = (x - seeds[j].x, y - seeds[j].y, z - seeds[j].z);
                let dd = dx * dx + dy * dy + dz * dz;
                if dd < d0 {
                    d0 = dd;
                    s = k;
                }
            }
            // (rough: beyond its seed's own reach, moved by the edge's noise, it stays)
            if let Some(rs) = rs {
                let r = rs[near[s]];
                if d2 > (r * lo) * (r * lo) && (d2 > (r * hi) * (r * hi) || {
                    let sb = ((i & 15) >> 2) | ((((i >> 4) & 15) >> 2) << 2) | ((i >> 10) << 4);
                    if factors[sb] == 0.0 {
                        factors[sb] = edge_factor(x, y, z, seed);
                    }
                    d2 > (r * factors[sb]) * (r * factors[sb])
                }) {
                    stay(&mut rest, i, m);
                    left += 1;
                    continue;
                }
            }
            let k = slot(&mut slots, piece_of(subs, near[s], DVec3::new(x, y, z)));
            slots[k].1[i] = m;
            slots[k].2 += 1;
            slots[k].3 += d[m as usize];
            gone += 1;
            mass -= d[m as usize];
        }
        if gone == 0 {
            return Read::Stays(CELL_BRICK);
        }
        // (in the brick: the cells that leave beside one that stays)
        let mut seeds_out = Vec::new();
        if left > 0 {
            if let Some(rest) = &rest {
                let mut mark = [false; BRICK_CELLS];
                for i in 0..BRICK_CELLS {
                    if rest[i] == 0 {
                        continue;
                    }
                    let (x, y, z) = (i & 15, (i >> 4) & 15, i >> 8);
                    for (ok, j) in [
                        (x > 0, i.wrapping_sub(1)),
                        (x < 15, i + 1),
                        (y > 0, i.wrapping_sub(16)),
                        (y < 15, i + 16),
                        (z > 0, i.wrapping_sub(256)),
                        (z < 15, i + 256),
                    ] {
                        if !ok || rest[j] != 0 || mark[j] || cell(j) == 0 {
                            continue;
                        }
                        mark[j] = true;
                        seeds_out.push([bx as i32 + (j & 15) as i32, by as i32 + ((j >> 4) & 15) as i32, bz as i32 + (j >> 8) as i32]);
                    }
                }
            }
        }
        Read::Cells { pieces: slots, core, rest, before: before(), left, gone, mass, seeds: seeds_out }
    }

    /// A construction brick's decision at its centre (`unitSeed`): its seed among all of them, or [`UNIT_REST`], [`UNIT_CORE`].
    fn unit_seed(&self, at: [f64; 4], far2: f64, c2: f64) -> i32 {
        let p = self.plan.point;
        let (x, y, z) = (at[0], at[1], at[2]);
        let d2 = (x - p.x) * (x - p.x) + (y - p.y) * (y - p.y) + (z - p.z) * (z - p.z);
        if d2 > far2 {
            return UNIT_REST;
        }
        if d2 <= c2 {
            return UNIT_CORE;
        }
        let j = nearest_seed(&self.seeds, DVec3::new(x, y, z));
        if let Some(rs) = &self.reach1 {
            let r = rs[j] * edge_factor(x, y, z, self.plan.seed);
            if d2 > r * r {
                return UNIT_REST;
            }
        } else if d2 > self.plan.reach * self.plan.reach {
            return UNIT_REST;
        }
        j as i32
    }

    /// The cells that leave on the faces of the bricks written, against a brick that keeps matter there (`faceSeeds`).
    fn face_seeds(&mut self, v: &SparseVolume) {
        let after: FxHashMap<u32, Option<&[u8; BRICK_CELLS]>> = self.writes.iter().map(|w| (w.key.0, w.after.as_deref())).collect();
        let n = [(v.dims.x + 15) / 16, (v.dims.y + 15) / 16, (v.dims.z + 15) / 16];
        let stride = [1usize, 16, 256];
        let mut out = Vec::new();
        for w in &self.writes {
            let key = w.key.0;
            let c = [(key & 1023) as i32, ((key >> 10) & 1023) as i32, (key >> 20) as i32];
            let mine = w.after.as_deref();
            for f in 0..6 {
                let (a, up) = (f >> 1, f & 1 == 1);
                let at = c[a] + if up { 1 } else { -1 };
                if at < 0 || at >= n[a] {
                    continue;
                }
                let step = [1u32, 1024, 1_048_576][a];
                let nk = if up { key + step } else { key - step };
                // (a neighbour written: what stays of it; else as it is)
                let theirs: Option<Seen<'_>> = match after.get(&nk) {
                    Some(Some(cells)) => Some(Seen::Cells(cells)),
                    Some(None) => None,
                    None => match v.bricks.get(&BrickKey(nk)) {
                        Some(b) => Some(Seen::Cells(&b.cells)),
                        None => Some(Seen::Uniform(v.uniform_at(BrickKey(nk)))).filter(|t| !matches!(t, Seen::Uniform(0))),
                    },
                };
                let Some(theirs) = theirs else { continue };
                let (pp, qq) = (stride[(a + 1) % 3], stride[(a + 2) % 3]);
                let (me, them) = if up { (15 * stride[a], 0) } else { (0, 15 * stride[a]) };
                for s in 0..16 {
                    for t in 0..16 {
                        let i = me + s * pp + t * qq;
                        if w.before.at(i) == 0 || mine.is_some_and(|m| m[i] != 0) {
                            continue;
                        }
                        if theirs.at(them + s * pp + t * qq) != 0 {
                            out.push([c[0] * 16 + (i & 15) as i32, c[1] * 16 + ((i >> 4) & 15) as i32, c[2] * 16 + (i >> 8) as i32]);
                        }
                    }
                }
            }
        }
        self.island_seeds.extend(out);
    }

    /// The job's writes made in `v` (`writeBricks`): each brick emptied, or what stays of it, through the volume's own write paths
    /// (its revision, its dirty bricks and written rows noted; `insert_brick` notes none of them).
    pub fn write(&self, v: &mut SparseVolume) {
        for w in &self.writes {
            match &w.after {
                None => v.replace_brick_uniform(w.key, 0),
                Some(cells) => v.replace_brick_cells(w.key, cells.clone(), Some(w.left as u32)),
            }
        }
    }

    /// Its island seeds as cells.
    pub fn island_cells(&self) -> Vec<IVec3> {
        self.island_seeds.iter().map(|s| IVec3::new(s[0], s[1], s[2])).collect()
    }
}

/// Whether a brick holds a cell of masonry (`holdsUnits`): its first cell of the rule's matter laid as a brick.
fn holds_units(unit: &MasonryUnit, b: Option<&[u8; BRICK_CELLS]>, u: u8, bx: i32, by: i32, bz: i32) -> bool {
    match b {
        None => unit(bx + 8, by + 8, bz + 8, u).is_some(),
        Some(cells) => (0..BRICK_CELLS)
            .any(|i| cells[i] != 0 && unit(bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, cells[i]).is_some()),
    }
}
