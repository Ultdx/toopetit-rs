//! Voronoi + two-level block fracturing, crater core chunks, and flying rubble pieces
//! (`fracture.ts` + `voxel-world.ts:stepFlying`, Phase 33.3–33.10).
//!
//! Splits brick, concrete, and stone structures into convex Voronoi pieces (with optional
//! second-level refinement near the blast and rough non-spherical edges). A brick whose 8 corners
//! fall into the same Voronoi cell moves whole (uniform bricks stay uniform!). Pieces beyond the
//! active rigid-body budget fly ballistically as [`FlyingChunk`]s probed by 26 hull directions
//! (`FEET`), bouncing/sliding/smashing against [`StaticMatter`] and emitting collapse dust clouds.

use glam::{DQuat, DVec3, IVec3, Vec3};
use rustc_hash::FxHashMap;
use tp_voxel::{BRICK, Brick, BrickKey, Palette, SparseVolume};

use crate::fracture_job::{FractureJob, draw_hash};
use crate::static_matter::{ObjectId, StaticCursor, StaticMatter, StaticRayHit};

/// Key offset for second-level subdivided Voronoi pieces (`SPLIT_KEY + 64 * seed + sub_idx`).
pub const SPLIT_KEY: i32 = 4096;
/// Piece key reserved for the blast's immediate crater core (`CORE = -2`).
pub const CORE_KEY: i32 = -2;
/// Noise cell spacing for rough fracture edges (voxels).
pub const EDGE_CELL: f64 = 28.0;
/// Amplitude of rough fracture edge modulation.
pub const EDGE_NOISE: f64 = 0.18;

/// Flying chunk thresholds matching `voxel-world.ts`.
pub const CHUNK_CELLS: usize = 4096;
pub const CHUNK_FREE_TICKS: u64 = 15;
pub const CHUNK_STEP: f64 = 0.04;
pub const CHUNK_BOUNCE: f64 = 3.0;
pub const CHUNK_SLIDES: u32 = 600;
/// A chunk raises dust where it lands from this many cells (`voxel-world.ts`, session 86).
pub const LANDING_DUST_CELLS: usize = 20_000;
/// The speed a chunk tips off an edge or a side at (m/s, `CHUNK_TIP`).
pub const CHUNK_TIP: f64 = 0.8;
/// The speed the middle of one that leans on a single end goes down at (m/s).
const LEAN_SPEED: f64 = 0.4;
pub const SMASH_LEAST: usize = 24576;
pub const SMASH_CELLS: usize = 12288;
pub const SMASH_MOST: usize = 12;

/// 26 hull probe directions (axes, cube diagonals, face diagonals) for [`FlyingChunk`].
pub const FEET_DIRS: [[f64; 3]; 26] = [
    [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0],
    [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0],
    [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, 1.0], [0.0, -1.0, -1.0],
];

/// Optional 32-voxel lattice mask restricting fracture to failing cells of a [`crate::structure::StructureNet`].
#[derive(Debug, Clone)]
pub struct FractureMask {
    pub dims: [usize; 3],
    pub cells: Vec<u8>,
}

impl FractureMask {
    #[inline]
    pub fn contains_brick(&self, key: BrickKey) -> bool {
        let i = (key.bx() >> 1) as usize;
        let j = (key.by() >> 1) as usize;
        let k = (key.bz() >> 1) as usize;
        i < self.dims[0]
            && j < self.dims[1]
            && k < self.dims[2]
            && self.cells[i + self.dims[0] * (k + self.dims[2] * j)] != 0
    }
}

/// Parameters controlling a single Voronoi fracture event.
#[derive(Debug, Clone)]
pub struct FracturePlan {
    /// Impact point in local voxel coordinates.
    pub point: DVec3,
    /// Radius of affected matter in voxels (`f64::INFINITY` = whole object).
    pub reach: f64,
    /// Radius within which piece spacing stays at `spacing` (voxels).
    pub fine: f64,
    /// Voronoi grid spacing near the impact (voxels).
    pub spacing: f64,
    /// Maximum top-level Voronoi seeds.
    pub most: usize,
    pub seed: u32,
    /// Whole-brick coarse fracture (for huge falling buildings).
    pub coarse: bool,
    /// Optional structural-wave mask.
    pub mask: Option<FractureMask>,
    /// Edge roughness (0.0 = sphere, 0.3 = jagged blast edge).
    pub rough: f64,
    /// Inner crater core radius (voxels, assigned to `CORE_KEY`).
    pub core: f64,
    /// Second-level split count per near seed (0 = disabled).
    pub split: usize,
    /// Radius within which seeds are subdivided by `split`.
    pub split_reach: Option<f64>,
}

/// One fractured piece extracted from a volume, retaining local brick keys.
#[derive(Debug, Clone, Default)]
pub struct FracturePiece {
    pub bricks: Vec<(BrickKey, Brick)>,
    pub uniform: Vec<(BrickKey, u8)>,
    pub count: usize,
    /// Sum of `density[m]` over all cells in this piece (multiply by `1e-6 * density_scale` for kg).
    pub density_sum: f64,
    pub is_core: bool,
}

impl FracturePiece {
    /// Materialize this piece into a tightly-bounded [`SparseVolume`] plus its local voxel origin
    /// offset `(min_bx * 16, min_by * 16, min_bz * 16)` relative to the parent object.
    pub fn to_volume(&self) -> Option<(SparseVolume, IVec3)> {
        if self.count == 0 {
            return None;
        }
        let mut lo = IVec3::splat(i32::MAX);
        let mut hi = IVec3::splat(i32::MIN);
        for &(k, _) in &self.uniform {
            let p = IVec3::new(k.bx() as i32, k.by() as i32, k.bz() as i32);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        for &(k, _) in &self.bricks {
            let p = IVec3::new(k.bx() as i32, k.by() as i32, k.bz() as i32);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if lo.x > hi.x {
            return None;
        }
        let dims = (hi - lo + IVec3::ONE) * (BRICK as i32);
        let mut vol = SparseVolume::new(dims);
        for &(k, m) in &self.uniform {
            if m != 0 {
                let nk = BrickKey::new(
                    (k.bx() as i32 - lo.x) as u32,
                    (k.by() as i32 - lo.y) as u32,
                    (k.bz() as i32 - lo.z) as u32,
                );
                vol.set_uniform(nk, m);
            }
        }
        for (k, b) in &self.bricks {
            let nk = BrickKey::new(
                (k.bx() as i32 - lo.x) as u32,
                (k.by() as i32 - lo.y) as u32,
                (k.bz() as i32 - lo.z) as u32,
            );
            let cnt = b.cells.iter().filter(|&&c| c != 0).count() as u32;
            if cnt > 0 {
                vol.insert_brick(nk, b.clone(), cnt);
            }
        }
        Some((vol, lo * (BRICK as i32)))
    }
}

/// Output of executing a [`FracturePlan`] on a [`SparseVolume`].
#[derive(Debug, Default)]
pub struct FractureOutput {
    pub pieces: Vec<(i32, FracturePiece)>,
    pub removed_cells: usize,
    pub island_seeds: Vec<IVec3>,
}

/// Generate Voronoi seeds in `vol` for `plan`.
pub fn fracture_seeds(vol: &SparseVolume, plan: &FracturePlan) -> Vec<DVec3> {
    let g = plan.spacing.max(4.0);
    let p = plan.point;
    let r = plan.reach;
    let dims = [vol.dims.x as f64, vol.dims.y as f64, vol.dims.z as f64];
    let lo = [0, 1, 2].map(|a| {
        if r.is_infinite() {
            0
        } else {
            ((p[a] - r - g) / g).floor().max(0.0) as i32
        }
    });
    let hi = [0, 1, 2].map(|a| {
        let max_g = (dims[a] / g).ceil() as i32 - 1;
        if r.is_infinite() {
            max_g
        } else {
            (((p[a] + r + g) / g).floor() as i32).min(max_g)
        }
    });
    let h = g * 0.5;
    let has = |x: f64, y: f64, z: f64| -> bool {
        if x < 0.0 || y < 0.0 || z < 0.0 || x >= dims[0] || y >= dims[1] || z >= dims[2] {
            return false;
        }
        vol.has_brick(BrickKey::new(
            (x as i32 >> 4) as u32,
            (y as i32 >> 4) as u32,
            (z as i32 >> 4) as u32,
        ))
    };

    let mut found: Vec<(f64, DVec3)> = Vec::new();
    for k in lo[2]..=hi[2] {
        for j in lo[1]..=hi[1] {
            for i in lo[0]..=hi[0] {
                let x = (i as f64 + 0.15 + 0.7 * draw_hash(i, j, k, plan.seed.wrapping_add(1))) * g;
                let y = (j as f64 + 0.15 + 0.7 * draw_hash(i, j, k, plan.seed.wrapping_add(2))) * g;
                let z = (k as f64 + 0.15 + 0.7 * draw_hash(i, j, k, plan.seed.wrapping_add(3))) * g;
                let pt = DVec3::new(x, y, z);
                let d = (pt - p).length();
                if d > r + g {
                    continue;
                }
                if let Some(ref mask) = plan.mask {
                    let bx = (x.min(dims[0] - 1.0).max(0.0) as u32) >> 4;
                    let by = (y.min(dims[1] - 1.0).max(0.0) as u32) >> 4;
                    let bz = (z.min(dims[2] - 1.0).max(0.0) as u32) >> 4;
                    if !mask.contains_brick(BrickKey::new(bx, by, bz)) {
                        continue;
                    }
                }
                if !(has(x, y, z)
                    || has(x - h, y, z)
                    || has(x + h, y, z)
                    || has(x, y - h, z)
                    || has(x, y + h, z)
                    || has(x, y, z - h)
                    || has(x, y, z + h))
                {
                    continue;
                }
                let far = (d / plan.fine.max(1.0)).max(1.0);
                found.push((draw_hash(i, j, k, plan.seed) * far * far * far, pt));
            }
        }
    }
    // (by rank, then x, y, z: the oracle's sort)
    found.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.x.partial_cmp(&b.1.x).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.1.y.partial_cmp(&b.1.y).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.1.z.partial_cmp(&b.1.z).unwrap_or(std::cmp::Ordering::Equal))
    });
    found.truncate(plan.most.max(1));
    found.into_iter().map(|(_, pt)| pt).collect()
}

/// The crater's core (piece [`CORE_KEY`]) in parts of 2³ bricks, 32 voxels a side (`coreParts`, session 87): in the order each part
/// is first met, its bricks then its uniform bricks; each part's count and mass by its cells.
pub fn core_parts(piece: &FracturePiece, palette: &Palette) -> Vec<FracturePiece> {
    let density = densities(palette);
    let mut parts: Vec<FracturePiece> = Vec::new();
    let mut at: FxHashMap<u32, usize> = FxHashMap::default();
    let mut part = |k: BrickKey, parts: &mut Vec<FracturePiece>| -> usize {
        let g = (k.bx() >> 1) | ((k.by() >> 1) << 10) | ((k.bz() >> 1) << 20);
        *at.entry(g).or_insert_with(|| {
            parts.push(FracturePiece { is_core: true, ..Default::default() });
            parts.len() - 1
        })
    };
    for (k, b) in &piece.bricks {
        let q = part(*k, &mut parts);
        let (mut n, mut m) = (0usize, 0.0f64);
        for &c in b.cells.iter() {
            if c != 0 {
                n += 1;
                m += density[c as usize];
            }
        }
        let q = &mut parts[q];
        q.bricks.push((*k, b.clone()));
        q.count += n;
        q.density_sum += m;
    }
    for &(k, u) in &piece.uniform {
        let q = part(k, &mut parts);
        let q = &mut parts[q];
        q.uniform.push((k, u));
        q.count += 4096;
        q.density_sum += 4096.0 * density[u as usize];
    }
    parts
}

/// The palette's densities (kg/m³) by entry: a plan's `density`.
pub fn densities(palette: &Palette) -> [f64; 256] {
    let mut d = [0.0f64; 256];
    for (i, v) in d.iter_mut().enumerate().take(palette.len().min(256)) {
        *v = palette.material(i as u8).map_or(0.0, |m| m.density);
    }
    d
}

/// A [`FracturePlan`] carried out at once on `vol`: the oracle's [`FractureJob`] read to its end, its writes made. The pieces in the
/// order first met (the oracle's `Map`), the cells that left, and the island seeds (the cells that leave beside a cell that stays,
/// within each brick, then across the faces of the bricks written).
pub fn execute_fracture(vol: &mut SparseVolume, plan: &FracturePlan, palette: &Palette) -> FractureOutput {
    let mut job = FractureJob::new(plan.clone(), &densities(palette));
    while !job.done {
        job.step(vol, 0, usize::MAX);
    }
    job.write(vol);
    FractureOutput { island_seeds: job.island_cells(), removed_cells: job.cells, pieces: std::mem::take(&mut job.pieces) }
}

/// Collapse dust cloud event emitted when heavy pieces smash or settle (`dust.ts` pass).
#[derive(Debug, Clone, Copy)]
pub struct DustCloudEvent {
    pub position: Vec3,
    pub radius: f32,
    pub color: [f32; 3],
    pub opacity: f32,
}

/// Lightweight flying fracture chunk that moves ballistically without a Rapier body and freezes
/// where it settles (`world.fractureChunks`, Phase 33.5 bis + Session 86/87).
#[derive(Debug, Clone)]
pub struct FlyingChunk {
    pub object: ObjectId,
    pub parent: Option<ObjectId>,
    pub born_tick: u64,
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub center_local: DVec3,
    /// Farthest hull probe points in local space along [`FEET_DIRS`].
    pub feet_local: Vec<DVec3>,
    pub cells: usize,
    pub slides: u32,
    /// It flies through what is left of its parent (`through`: a wave's, an object's broken where it stands).
    pub through: bool,
    pub bounced: bool,
    /// Let fall again, a single end of it borne: what it leans on stays, its middle goes down, until it is borne on both sides.
    pub leans: bool,
    pub settled: bool,
}

impl FlyingChunk {
    /// The middle of a piece's box and the points of its matter farthest along [`FEET_DIRS`] (`takeOff`): what may touch first.
    pub fn compute_feet(vol: &SparseVolume) -> (DVec3, Vec<DVec3>) {
        let d = vol.dims;
        let centre = DVec3::new(f64::from(d.x) * 0.005, f64::from(d.y) * 0.005, f64::from(d.z) * 0.005);
        // (the uniform bricks first: of two cells as far, the first read is kept)
        let mut keys: Vec<BrickKey> = vol.uniform.iter().filter(|e| *e.1 != 0).map(|e| *e.0).collect();
        keys.sort_unstable();
        let uniform = keys.len();
        keys.extend(vol.bricks.keys().copied());
        keys[uniform..].sort_unstable();
        let corner = |k: BrickKey| [k.bx() as i32 * 16, k.by() as i32 * 16, k.bz() as i32 * 16].map(f64::from);
        let mut feet = vec![DVec3::ZERO; FEET_DIRS.len()];
        let mut order: Vec<(f64, BrickKey)> = Vec::with_capacity(keys.len());
        for (foot, dir) in feet.iter_mut().zip(&FEET_DIRS) {
            // (each brick's farthest cell centre along it at most: read from the farthest while one may hold a cell farther than found)
            order.clear();
            order.extend(keys.iter().map(|&k| {
                let b = corner(k);
                let end = |a: usize| (b[a] + if dir[a] > 0.0 { 15.5 } else { 0.5 }) * dir[a];
                (end(0) + end(1) + end(2), k)
            }));
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut best = f64::NEG_INFINITY;
            for &(bound, k) in &order {
                if !(bound > best) {
                    break;
                }
                let b = corner(k);
                let Some(brick) = vol.bricks.get(&k) else {
                    best = bound;
                    let at = |a: usize| b[a] + if dir[a] > 0.0 { 15.5 } else if dir[a] < 0.0 { 0.5 } else { 8.0 };
                    *foot = DVec3::new(at(0), at(1), at(2));
                    continue;
                };
                let base = (b[0] + 0.5) * dir[0] + (b[1] + 0.5) * dir[1] + (b[2] + 0.5) * dir[2];
                // (by sub-blocks of 4³, then their cells: the first of the farthest, in that order)
                for sub in 0..64i32 {
                    let s = [(sub & 3) * 4, ((sub >> 2) & 3) * 4, (sub >> 4) * 4];
                    let far = |a: usize| f64::from(s[a] + if dir[a] > 0.0 { 3 } else { 0 }) * dir[a];
                    if base + far(0) + far(1) + far(2) <= best {
                        continue;
                    }
                    for z in s[2]..s[2] + 4 {
                        for y in s[1]..s[1] + 4 {
                            for x in s[0]..s[0] + 4 {
                                if brick.cells[(x + 16 * y + 256 * z) as usize] == 0 {
                                    continue;
                                }
                                let score = base + f64::from(x) * dir[0] + f64::from(y) * dir[1] + f64::from(z) * dir[2];
                                if score > best {
                                    best = score;
                                    *foot = DVec3::new(b[0] + f64::from(x) + 0.5, b[1] + f64::from(y) + 0.5, b[2] + f64::from(z) + 0.5);
                                }
                            }
                        }
                    }
                }
            }
            *foot *= 0.01;
        }
        (centre, feet)
    }
}

fn step_single_chunk(
    idx: usize,
    ch: &mut FlyingChunk,
    dt: f64,
    tick: u64,
    kill_y: f64,
    statics: &StaticMatter,
) -> (bool, Option<(usize, DVec3, f64)>, Option<DustCloudEvent>) {
    // (`voxel-world.ts:stepFlying`, one step: gravity, then substeps of at most CHUNK_STEP, turning about its centre; a touch
    // while falling moves it straight down along what it grazes, tips it off an edge with nothing under its middle, moves it off a
    // side that holds nothing under it, bounces it once; it freezes only where it cannot go down, at the last free place on its
    // way. Blocked at its first touch with its speed growing every step, pieces hung for 10 s on the walls they grazed)
    if ch.settled {
        return (false, None, None);
    }
    let v0 = DVec3::new(ch.velocity.x, ch.velocity.y - 9.81 * dt, ch.velocity.z);
    let n = ((v0.length() * dt) / CHUNK_STEP).ceil().max(1.0) as usize;
    let h = dt / n as f64;
    let skip_parent = ch.through || tick.saturating_sub(ch.born_tick) < CHUNK_FREE_TICKS;
    let c = ch.center_local;

    // The static matter around its whole way this step (its moves down, off a side and the looks under it within the margin).
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let reach = v0.length() * dt + CHUNK_STEP;
    for &f in &ch.feet_local {
        let wp = ch.position + ch.rotation * f;
        lo = lo.min(wp);
        hi = hi.max(wp);
    }
    let mut cur: StaticCursor<'_> = statics.cursor();
    let (object, parent) = (ch.object, ch.parent);
    cur.prepare(
        lo - DVec3::splat(reach + 0.25),
        hi + DVec3::splat(reach + 0.25),
        true,
        |oid| oid == object || (skip_parent && parent == Some(oid)),
        true,
    );
    let feet = ch.feet_local.clone();
    // (the first of its feet in matter at this place and turn: `chunkTouches`, `touchAt`)
    let touches = |cur: &mut StaticCursor<'_>, pos: DVec3, rot: DQuat| -> Option<DVec3> {
        feet.iter().map(|&f| pos + rot * f).find(|wp| cur.at(wp.x, wp.y, wp.z) != 0)
    };

    ch.velocity = v0;
    let mut v = v0;
    let mut smash_out = None;
    for _ in 0..n {
        let spin = ch.angular_velocity.length();
        let rot = if spin > 1e-6 {
            (DQuat::from_axis_angle(ch.angular_velocity / spin, spin * h) * ch.rotation).normalize()
        } else {
            ch.rotation
        };
        let from = ch.position;
        let centre = from + ch.rotation * c;
        let to = centre + v * h - rot * c;
        let Some(touch) = touches(&mut cur, to, rot) else {
            ch.position = to;
            ch.rotation = rot;
            continue;
        };
        if ch.slides < CHUNK_SLIDES {
            // (rising or level when it touched: it stops there and falls back, its sideways speed turned back a little)
            if v.y >= 0.0 {
                ch.slides += 1;
                v = DVec3::new(-v.x * 0.2, 0.0, -v.z * 0.2);
                ch.velocity = v;
                continue;
            }
            // (down along what it grazes, its sideways speed lost; not counted among its slides, it goes down: counted, as the oracle's,
            // a piece sliding down a tall wall spent them all in a second or two and froze in the air beside it)
            let down = centre + DVec3::new(0.0, v.y * h, 0.0) - rot * c;
            if touches(&mut cur, down, rot).is_none() {
                ch.position = down;
                ch.rotation = rot;
                v = DVec3::new(-v.x * 0.15, v.y, -v.z * 0.15);
                ch.velocity = v;
                continue;
            }
            // (held by an edge, nothing under its middle: it tips off it, away from the point that touched, and falls on)
            let low = touch.y - 0.05;
            let mut under = false;
            let mut y = centre.y;
            while y > low && !under {
                under = cur.at(centre.x, y, centre.z) != 0;
                y -= 0.03;
            }
            let (dx, dz) = (centre.x - touch.x, centre.z - touch.z);
            let l = dx.hypot(dz);
            if !under && l > 0.02 {
                ch.slides += 8;
                v = DVec3::new(dx / l * CHUNK_TIP, v.y.min(0.0) * 0.5, dz / l * CHUNK_TIP);
                ch.velocity = v;
                ch.angular_velocity += DVec3::new(dz / l * 2.0, 0.0, -dx / l * 2.0);
                continue;
            }
            // (nothing under it: held by a corner or its side, it is moved off what it touched and falls on)
            if !holder_below(&mut cur, &feet, from, ch.rotation) {
                let l = if l > 0.0 { l } else { 1.0 };
                ch.slides += 4;
                let off = from + DVec3::new(dx / l * 0.02, 0.0, dz / l * 0.02);
                if touches(&mut cur, off, ch.rotation).is_none() {
                    ch.position = off;
                }
                v = DVec3::new(dx / l * CHUNK_TIP, v.y.min(0.0) * 0.5, dz / l * CHUNK_TIP);
                ch.velocity = v;
                continue;
            }
            // (let fall again, borne by an end alone: it turns about it, its other end going down)
            if ch.leans && l > 0.01 && !borne(&mut cur, feet.iter().map(|&f| from + ch.rotation * f)) {
                ch.slides += 1;
                v = DVec3::ZERO;
                ch.velocity = v;
                ch.angular_velocity = DVec3::new(dz / l, 0.0, -dx / l) * (LEAN_SPEED / l).min(8.0);
                continue;
            }
            // (on what is under it, hard and large: it breaks there)
            let speed = v.length();
            if ch.cells >= SMASH_LEAST && speed >= 5.0 && tick.saturating_sub(ch.born_tick) >= 30 {
                smash_out = Some((idx, touch, speed));
            }
            // (on what is under it, fast: one bounce, slowed, turning)
            if smash_out.is_none() && -v.y > CHUNK_BOUNCE && !ch.bounced {
                ch.bounced = true;
                v = DVec3::new(v.x * 0.4, -v.y * 0.2, v.z * 0.4);
                ch.velocity = v;
                ch.angular_velocity *= -0.7;
                continue;
            }
        }
        // (the last free place on its way, turned as it was)
        let (mut free, mut taken) = (0.0f64, 1.0f64);
        for _ in 0..3 {
            let t = (free + taken) / 2.0;
            if touches(&mut cur, from + (to - from) * t, ch.rotation).is_some() {
                taken = t;
            } else {
                free = t;
            }
        }
        if free > 0.0 {
            ch.position = from + (to - from) * free;
        }
        // (its dust where it lands, as wide as it is, session 86: light, a puff of what it shook loose, from a large piece only; a cloud a
        // piece, the fall of a building was a white wall. Its colour its matter's: the world's, `settle_chunks`)
        let n = ch.cells as f32;
        let foot = ch.position + ch.rotation * DVec3::new(c.x, 0.0, c.z);
        let dust_out = (ch.cells > LANDING_DUST_CELLS).then(|| DustCloudEvent {
            position: Vec3::new(foot.x as f32, foot.y as f32, foot.z as f32),
            radius: (n.cbrt() * 0.01).clamp(0.3, 2.0),
            color: [0.6, 0.58, 0.54],
            opacity: (n / 5e5).clamp(0.08, 0.3),
        });
        ch.velocity = DVec3::ZERO;
        ch.angular_velocity = DVec3::ZERO;
        ch.settled = true;
        return (true, smash_out, dust_out);
    }
    if ch.position.y < kill_y {
        ch.settled = true;
        return (true, None, None);
    }
    (false, None, None)
}

/// Whether matter holds a chunk from under it (`voxel-world.ts:holderBelow`): under the middle of its box, from that middle down to
/// 15 cm under its bottom, or on both sides along its length (a quarter of it from the middle).
fn holder_below(cur: &mut StaticCursor<'_>, feet: &[DVec3], position: DVec3, rotation: DQuat) -> bool {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for &f in feet {
        let wp = position + rotation * f;
        lo = lo.min(wp);
        hi = hi.max(wp);
    }
    let (top, low) = ((lo.y + hi.y) / 2.0, lo.y - 0.15);
    let (cx, cz) = ((lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0);
    let long = hi.x - lo.x > hi.z - lo.z;
    let q = if long { hi.x - lo.x } else { hi.z - lo.z } / 4.0;
    let mut under = |x: f64, z: f64| -> bool {
        let mut y = top;
        while y >= low {
            if cur.at(x, y, z) != 0 {
                return true;
            }
            y -= 0.03;
        }
        false
    };
    if under(cx, cz) {
        return true;
    }
    if long { under(cx - q, cz) && under(cx + q, cz) } else { under(cx, cz - q) && under(cx, cz + q) }
}

/// What holds a chunk at rest from under it (`holderBelow`, as [`holder_below`] looks): the static matter met going down under the middle
/// of its box, from that middle to 15 cm under its bottom, else under both points a quarter of its length either side (a beam across a
/// gap; the first's). `None`: nothing, it falls again. Its own object (`own`) is not looked at.
pub fn chunk_holder(statics: &StaticMatter, own: ObjectId, feet: &[DVec3], position: DVec3, rotation: DQuat) -> Option<StaticRayHit> {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for &f in feet {
        let wp = position + rotation * f;
        lo = lo.min(wp);
        hi = hi.max(wp);
    }
    if !lo.is_finite() {
        return None;
    }
    let (top, low) = ((lo.y + hi.y) / 2.0, lo.y - 0.15);
    let (cx, cz) = ((lo.x + hi.x) / 2.0, (lo.z + hi.z) / 2.0);
    let mut cur = statics.cursor();
    cur.prepare(DVec3::new(lo.x, low, lo.z) - DVec3::splat(0.05), hi + DVec3::splat(0.05), true, |oid| oid == own, true);
    let mut under = |x: f64, z: f64| cur.ray(DVec3::new(x, top, z), DVec3::NEG_Y, top - low, false);
    if let Some(h) = under(cx, cz) {
        return Some(h);
    }
    let long = hi.x - lo.x > hi.z - lo.z;
    let q = if long { hi.x - lo.x } else { hi.z - lo.z } / 4.0;
    let (a, b) = if long { ((cx - q, cz), (cx + q, cz)) } else { ((cx, cz - q), (cx, cz + q)) };
    let first = under(a.0, a.1)?;
    under(b.0, b.1).map(|_| first)
}

/// How near its feet a chunk at rest has what holds it (m): it froze within a few millimetres of it, turned a little.
const CHUNK_NEAR: f64 = 0.03;

/// What is around a chunk at rest ([`StaticCursor::around`], its own object `own` left out), and whether what its feet have against them, under or beside, bears it: its middle lies between
/// them, seen from above. One that nothing touches hangs, one that leans on a single end does too, whatever [`chunk_holder`] meets a hand's breadth under its middle. `None`: some of the ground
/// there is not loaded.
pub fn chunk_around(statics: &StaticMatter, own: ObjectId, feet: &[DVec3], position: DVec3, rotation: DQuat, was: Option<u64>) -> Option<(u64, bool)> {
    let at: Vec<DVec3> = feet.iter().map(|&f| position + rotation * f).collect();
    let (lo, hi) = at.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |s, &p| (s.0.min(p), s.1.max(p)));
    if !lo.is_finite() {
        return None;
    }
    let (lo, hi) = (lo - DVec3::splat(2.0 * CHUNK_NEAR), hi + DVec3::splat(2.0 * CHUNK_NEAR));
    let mut cur = statics.cursor();
    cur.prepare(lo, hi, true, |oid| oid == own, true);
    let around = cur.around(lo, hi)?;
    // (the same as when it was looked at: so is what touches it)
    if was == Some(around) {
        return Some((around, true));
    }
    Some((around, borne(&mut cur, at.iter().copied())))
}

/// Whether what a chunk's feet (`at`) have against them, under or beside, bears it: its middle lies between them, seen from above.
fn borne(cur: &mut StaticCursor<'_>, at: impl Iterator<Item = DVec3> + Clone) -> bool {
    let (lo, hi) = at.clone().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |s, p| (s.0.min(p), s.1.max(p)));
    let ways = [DVec3::NEG_Y, DVec3::X, DVec3::NEG_X, DVec3::Z, DVec3::NEG_Z, DVec3::Y];
    let mut matter = |p: DVec3| cur.at(p.x, p.y, p.z) != 0;
    let held: Vec<DVec3> = at.filter(|&p| matter(p) || ways.iter().any(|&w| (1..=3).any(|k| matter(p + w * (CHUNK_NEAR * f64::from(k) / 3.0))))).collect();
    // (whichever way one looks from the middle, one of them lies that way, or as good as under it)
    let middle = 0.5 * (lo + hi);
    (0..16).all(|k| {
        let (s, c) = (f64::from(k) * std::f64::consts::TAU / 16.0).sin_cos();
        held.iter().any(|p| (p.x - middle.x) * c + (p.z - middle.z) * s > -CHUNK_NEAR)
    })
}

/// Advance flying chunks ballistically against [`StaticMatter`] (`rayon`-parallel on native),
/// returning settled chunk indices, hard-impact smash candidates (`>= SMASH_LEAST`), and dust events (each with its chunk's index).
pub fn step_flying_chunks(
    chunks: &mut [FlyingChunk],
    dt: f64,
    tick: u64,
    kill_y: f64,
    statics: &StaticMatter,
) -> (Vec<usize>, Vec<(usize, DVec3, f64)>, Vec<(usize, DustCloudEvent)>) {
    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<(usize, bool, Option<(usize, DVec3, f64)>, Option<DustCloudEvent>)> = {
        use rayon::prelude::*;
        if chunks.len() > 8 {
            chunks
                .par_iter_mut()
                .enumerate()
                .map(|(idx, ch)| {
                    let (s, sm, du) = step_single_chunk(idx, ch, dt, tick, kill_y, statics);
                    (idx, s, sm, du)
                })
                .collect()
        } else {
            chunks
                .iter_mut()
                .enumerate()
                .map(|(idx, ch)| {
                    let (s, sm, du) = step_single_chunk(idx, ch, dt, tick, kill_y, statics);
                    (idx, s, sm, du)
                })
                .collect()
        }
    };
    #[cfg(target_arch = "wasm32")]
    let results: Vec<(usize, bool, Option<(usize, DVec3, f64)>, Option<DustCloudEvent>)> = chunks
        .iter_mut()
        .enumerate()
        .map(|(idx, ch)| {
            let (s, sm, du) = step_single_chunk(idx, ch, dt, tick, kill_y, statics);
            (idx, s, sm, du)
        })
        .collect();

    let mut settled = Vec::new();
    let mut smashes = Vec::new();
    let mut dust = Vec::new();
    for (idx, is_settled, sm, du) in results {
        if is_settled {
            settled.push(idx);
        }
        if let Some(s) = sm {
            smashes.push(s);
        }
        if let Some(d) = du {
            dust.push((idx, d));
        }
    }
    (settled, smashes, dust)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voronoi_fracture_conserves_100_percent_of_voxels() {
        let palette = Palette::new();
        let brick_mat = palette.material_index("brick").unwrap();
        let mut vol = SparseVolume::new(IVec3::new(64, 64, 32));
        for bz in 0..2u32 {
            for by in 0..4u32 {
                for bx in 0..4u32 {
                    vol.set_uniform(BrickKey::new(bx, by, bz), brick_mat);
                }
            }
        }
        let orig = vol.solid_count;
        let plan = FracturePlan {
            point: DVec3::new(32.0, 32.0, 16.0),
            reach: 30.0,
            fine: 16.0,
            spacing: 12.0,
            most: 12,
            seed: 42,
            coarse: false,
            mask: None,
            rough: 0.3,
            core: 10.0,
            split: 2,
            split_reach: Some(15.0),
        };
        let out = execute_fracture(&mut vol, &plan, &palette);
        assert!(out.pieces.len() >= 3, "expected multiple fractured pieces, got {}", out.pieces.len());
        let pieces_total: usize = out.pieces.iter().map(|(_, p)| p.count).sum();
        assert_eq!(pieces_total, out.removed_cells);
        assert_eq!(
            (pieces_total as u64) + vol.solid_count,
            orig,
            "fracture must conserve 100% of solid voxels"
        );
    }
}
