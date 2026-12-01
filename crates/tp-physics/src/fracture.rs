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

use crate::static_matter::{ObjectId, StaticCursor, StaticMatter};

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
/// The speed a chunk tips off an edge or a side at (m/s, `CHUNK_TIP`).
pub const CHUNK_TIP: f64 = 0.8;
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

#[inline]
fn draw_hash(i: i32, j: i32, k: i32, seed: u32) -> f64 {
    let mut h = (i.wrapping_add(0x632b_e5ab_u32 as i32) as u32).wrapping_mul(0x9e37_79b1)
        ^ (j.wrapping_add(0x1b87_3593) as u32).wrapping_mul(0x85eb_ca6b)
        ^ (k.wrapping_add(0x27d4_eb2f) as u32).wrapping_mul(0xc2b2_ae35)
        ^ seed.wrapping_mul(0x1656_67b1);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) as f64) / 4_294_967_296.0
}

#[inline]
fn edge_noise_at(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    let gx = ((x / 4.0).floor() * 4.0 + 2.0) / EDGE_CELL;
    let gy = ((y / 4.0).floor() * 4.0 + 2.0) / EDGE_CELL;
    let gz = ((z / 4.0).floor() * 4.0 + 2.0) / EDGE_CELL;
    let i = gx.floor() as i32;
    let j = gy.floor() as i32;
    let k = gz.floor() as i32;
    let mut c = [0.0f64; 8];
    for n in 0..8 {
        c[n] = draw_hash(
            i + (n & 1) as i32,
            j + ((n >> 1) & 1) as i32,
            k + ((n >> 2) & 1) as i32,
            seed.wrapping_add(11),
        );
    }
    let smooth = |u: f64| u * u * (3.0 - 2.0 * u);
    let fx = smooth(gx - i as f64);
    let fy = smooth(gy - j as f64);
    let fz = smooth(gz - k as f64);
    let x0 = c[0] + (c[1] - c[0]) * fx;
    let x1 = c[2] + (c[3] - c[2]) * fx;
    let x2 = c[4] + (c[5] - c[4]) * fx;
    let x3 = c[6] + (c[7] - c[6]) * fx;
    let y0 = x0 + (x1 - x0) * fy;
    let y1 = x2 + (x3 - x2) * fy;
    1.0 + EDGE_NOISE * (2.0 * (y0 + (y1 - y0) * fz) - 1.0)
}

#[inline]
fn nearest_seed(seeds: &[DVec3], p: DVec3) -> usize {
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (idx, &s) in seeds.iter().enumerate() {
        let d = (p - s).length_squared();
        if d < best_d {
            best_d = d;
            best = idx;
        }
    }
    best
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
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.truncate(plan.most.max(1));
    found.into_iter().map(|(_, pt)| pt).collect()
}

/// Split a crater core piece into `2³`-brick (32-voxel) sub-pieces (`coreParts`, Session 87).
pub fn core_parts(piece: &FracturePiece, palette: &Palette) -> Vec<FracturePiece> {
    let mut groups: FxHashMap<u32, FracturePiece> = FxHashMap::default();
    let group_key = |k: BrickKey| -> u32 {
        (k.bx() >> 1) | ((k.by() >> 1) << 10) | ((k.bz() >> 1) << 20)
    };
    for (k, b) in &piece.bricks {
        let g = groups.entry(group_key(*k)).or_insert_with(|| FracturePiece {
            is_core: true,
            ..Default::default()
        });
        let mut n = 0usize;
        let mut dens = 0.0;
        for &m in b.cells.iter() {
            if m != 0 {
                n += 1;
                dens += palette.material(m).map_or(0.0, |mat| mat.density);
            }
        }
        g.bricks.push((*k, b.clone()));
        g.count += n;
        g.density_sum += dens;
    }
    for &(k, u) in &piece.uniform {
        let g = groups.entry(group_key(k)).or_insert_with(|| FracturePiece {
            is_core: true,
            ..Default::default()
        });
        g.uniform.push((k, u));
        g.count += 4096;
        g.density_sum += 4096.0 * palette.material(u).map_or(0.0, |mat| mat.density);
    }
    groups.into_values().collect()
}

/// What a brick of a fracture becomes (`execute_fracture`): left as it is, taken whole into a piece, or split cell by cell (what
/// stays, the cells each piece takes).
enum Decided {
    Skip,
    Whole(i32),
    Split { remain: Brick, stayed: usize, took: usize, per_piece: FxHashMap<i32, (Brick, usize, f64)> },
}

/// Execute a Voronoi [`FracturePlan`] on `vol`, carving out all fractured cells in place and
/// returning the extracted pieces plus island-search seeds along the boundary.
pub fn execute_fracture(
    vol: &mut SparseVolume,
    plan: &FracturePlan,
    palette: &Palette,
) -> FractureOutput {
    let seeds = fracture_seeds(vol, plan);
    if seeds.is_empty() {
        return FractureOutput::default();
    }

    // Optional second-level seeds near impact.
    let sub_seeds: Vec<Option<Vec<DVec3>>> = if plan.split > 0 && plan.mask.is_none() && plan.reach.is_finite() {
        let near = plan.split_reach.unwrap_or(plan.reach * 0.5);
        let w = plan.spacing.max(4.0);
        seeds
            .iter()
            .enumerate()
            .map(|(si, &s)| {
                if (s - plan.point).length() > near {
                    return None;
                }
                let mut sub = Vec::with_capacity(plan.split);
                for t in 0..plan.split {
                    let dx = (2.0 * draw_hash(si as i32, t as i32, 0, plan.seed.wrapping_add(23)) - 1.0) * w;
                    let dy = (2.0 * draw_hash(si as i32, t as i32, 1, plan.seed.wrapping_add(23)) - 1.0) * w;
                    let dz = (2.0 * draw_hash(si as i32, t as i32, 2, plan.seed.wrapping_add(23)) - 1.0) * w;
                    sub.push(s + DVec3::new(dx, dy, dz));
                }
                Some(sub)
            })
            .collect()
    } else {
        vec![None; seeds.len()]
    };

    let seed_reaches: Vec<f64> = (0..seeds.len())
        .map(|s| {
            if plan.rough > 0.0 && plan.reach.is_finite() && plan.mask.is_none() {
                plan.reach * (1.0 + plan.rough * (draw_hash(s as i32, 7, 13, plan.seed.wrapping_add(5)) - 0.5))
            } else {
                plan.reach
            }
        })
        .collect();

    let piece_of = |pt: DVec3| -> (i32, usize) {
        let j = nearest_seed(&seeds, pt);
        let pk = if let Some(ref subs) = sub_seeds[j] {
            SPLIT_KEY + 64 * (j as i32) + (nearest_seed(subs, pt) as i32)
        } else {
            j as i32
        };
        (pk, j)
    };

    let max_reach = if plan.reach.is_infinite() {
        f64::INFINITY
    } else {
        plan.reach * (1.0 + plan.rough * 0.5) * (1.0 + if plan.rough > 0.0 { EDGE_NOISE } else { 0.0 }) + 28.0
    };

    // Collect candidate brick keys overlapping the plan.
    let mut keys: Vec<BrickKey> = Vec::new();
    for &k in vol.uniform.keys().chain(vol.bricks.keys()) {
        if let Some(ref mask) = plan.mask {
            if !mask.contains_brick(k) {
                continue;
            }
        } else if max_reach.is_finite() {
            let mid = DVec3::new(
                (k.bx() as f64) * 16.0 + 8.0,
                (k.by() as f64) * 16.0 + 8.0,
                (k.bz() as f64) * 16.0 + 8.0,
            );
            if (mid - plan.point).length() > max_reach {
                continue;
            }
        }
        keys.push(k);
    }

    let mut pieces: FxHashMap<i32, FracturePiece> = FxHashMap::default();
    let mut removed_cells = 0usize;
    let mut island_seeds: Vec<IVec3> = Vec::new();
    let core_r2 = plan.core * plan.core;

    let decide = |&k: &BrickKey| -> Decided {
        let bx0 = (k.bx() as i32) * 16;
        let by0 = (k.by() as i32) * 16;
        let bz0 = (k.bz() as i32) * 16;

        // Check whether all 8 brick corners map cleanly to one single piece (whole-brick fast path!).
        let mut whole_piece: Option<i32> = None;
        if plan.coarse {
            let mid = DVec3::new(bx0 as f64 + 8.0, by0 as f64 + 8.0, bz0 as f64 + 8.0);
            let d = (mid - plan.point).length();
            if plan.mask.is_some() || d <= plan.reach {
                if plan.core > 0.0 && d * d <= core_r2 {
                    whole_piece = Some(CORE_KEY);
                } else {
                    whole_piece = Some(piece_of(mid).0);
                }
            } else {
                return Decided::Skip;
            }
        } else {
            let mut same: Option<i32> = None;
            let mut all_in = true;
            for c in 0..8 {
                let pt = DVec3::new(
                    bx0 as f64 + if c & 1 != 0 { 15.5 } else { 0.5 },
                    by0 as f64 + if c & 2 != 0 { 15.5 } else { 0.5 },
                    bz0 as f64 + if c & 4 != 0 { 15.5 } else { 0.5 },
                );
                let d2 = (pt - plan.point).length_squared();
                let (pk, sj) = if plan.core > 0.0 && d2 <= core_r2 {
                    (CORE_KEY, 0)
                } else {
                    piece_of(pt)
                };
                if plan.mask.is_none() && plan.reach.is_finite() {
                    let lim = if pk == CORE_KEY {
                        plan.core
                    } else {
                        seed_reaches[sj]
                            * if plan.rough > 0.0 {
                                edge_noise_at(pt.x, pt.y, pt.z, plan.seed)
                            } else {
                                1.0
                            }
                    };
                    if d2 > lim * lim {
                        all_in = false;
                        break;
                    }
                }
                match same {
                    None => same = Some(pk),
                    Some(prev) if prev != pk => {
                        all_in = false;
                        break;
                    }
                    _ => {}
                }
            }
            if all_in {
                whole_piece = same;
            }
        }

        if let Some(pk) = whole_piece {
            return Decided::Whole(pk);
        }

        // Mixed brick: split cell by cell.
        let src_uniform = vol.uniform.get(&k).copied();
        let src_brick = vol.bricks.get(&k).cloned();
        if src_uniform.is_none() && src_brick.is_none() {
            return Decided::Skip;
        }
        let mut remain = if let Some(u) = src_uniform {
            Brick::new_filled(u)
        } else {
            src_brick.unwrap()
        };
        let mut per_piece: FxHashMap<i32, (Brick, usize, f64)> = FxHashMap::default();
        let mut took = 0usize;
        let mut stayed = 0usize;

        for lz in 0..BRICK {
            for ly in 0..BRICK {
                for lx in 0..BRICK {
                    let idx = lx + 16 * ly + 256 * lz;
                    let m = remain.cells[idx];
                    if m == 0 {
                        continue;
                    }
                    let pt = DVec3::new(
                        (bx0 + lx as i32) as f64 + 0.5,
                        (by0 + ly as i32) as f64 + 0.5,
                        (bz0 + lz as i32) as f64 + 0.5,
                    );
                    let d2 = (pt - plan.point).length_squared();
                    let (pk, sj) = if plan.core > 0.0 && d2 <= core_r2 {
                        (CORE_KEY, 0)
                    } else {
                        piece_of(pt)
                    };
                    let inside = if plan.mask.is_some() || plan.reach.is_infinite() {
                        true
                    } else if pk == CORE_KEY {
                        true
                    } else {
                        let lim = seed_reaches[sj]
                            * if plan.rough > 0.0 {
                                edge_noise_at(pt.x, pt.y, pt.z, plan.seed)
                            } else {
                                1.0
                            };
                        d2 <= lim * lim
                    };
                    if inside {
                        remain.cells[idx] = 0;
                        took += 1;
                        let dens = palette.material(m).map_or(0.0, |mat| mat.density);
                        let p_entry = per_piece
                            .entry(pk)
                            .or_insert_with(|| (Brick::new_zeroed(), 0, 0.0));
                        p_entry.0.cells[idx] = m;
                        p_entry.1 += 1;
                        p_entry.2 += dens;
                    } else {
                        stayed += 1;
                    }
                }
            }
        }

        if took == 0 {
            return Decided::Skip;
        }
        Decided::Split { remain, stayed, took, per_piece }
    };

    // (each brick decided on its own, in parallel natively: the cells' seeds and noise for a car's blast were 138 ms on one thread;
    // then applied in the bricks' order, as before)
    let decided = crate::par_map_slice(&keys, decide);
    for (k, d) in keys.into_iter().zip(decided) {
        let bx0 = (k.bx() as i32) * 16;
        let by0 = (k.by() as i32) * 16;
        let bz0 = (k.bz() as i32) * 16;
        match d {
            Decided::Skip => {}
            Decided::Whole(pk) => {
                if let Some(&u) = vol.uniform.get(&k) {
                    vol.set_uniform(k, 0);
                    let entry = pieces.entry(pk).or_insert_with(|| FracturePiece {
                        is_core: pk == CORE_KEY,
                        ..Default::default()
                    });
                    entry.uniform.push((k, u));
                    entry.count += 4096;
                    entry.density_sum += 4096.0 * palette.material(u).map_or(0.0, |mat| mat.density);
                    removed_cells += 4096;
                    if plan.reach.is_finite() {
                        island_seeds.push(IVec3::new(bx0, by0, bz0));
                    }
                } else if let Some(b) = vol.bricks.get(&k).cloned() {
                    let cnt = b.cells.iter().filter(|&&c| c != 0).count();
                    vol.set_uniform(k, 0);
                    let dens: f64 = b
                        .cells
                        .iter()
                        .filter(|&&c| c != 0)
                        .map(|&c| palette.material(c).map_or(0.0, |mat| mat.density))
                        .sum();
                    let entry = pieces.entry(pk).or_insert_with(|| FracturePiece {
                        is_core: pk == CORE_KEY,
                        ..Default::default()
                    });
                    entry.bricks.push((k, b));
                    entry.count += cnt;
                    entry.density_sum += dens;
                    removed_cells += cnt;
                    if plan.reach.is_finite() {
                        island_seeds.push(IVec3::new(bx0, by0, bz0));
                    }
                }
            }
            Decided::Split { remain, stayed, took, per_piece } => {
                removed_cells += took;
                if stayed > 0 {
                    vol.insert_brick(k, remain, stayed as u32);
                    if plan.reach.is_finite() {
                        island_seeds.push(IVec3::new(bx0 + 8, by0 + 8, bz0 + 8));
                    }
                } else {
                    vol.set_uniform(k, 0);
                }
                for (pk, (b, cnt, dens)) in per_piece {
                    let entry = pieces.entry(pk).or_insert_with(|| FracturePiece {
                        is_core: pk == CORE_KEY,
                        ..Default::default()
                    });
                    entry.bricks.push((k, b));
                    entry.count += cnt;
                    entry.density_sum += dens;
                }
            }
        }
    }

    FractureOutput {
        pieces: pieces.into_iter().collect(),
        removed_cells,
        island_seeds,
    }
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
    pub bounced: bool,
    pub settled: bool,
}

impl FlyingChunk {
    /// Precompute the 26 extremal hull points (`FEET_DIRS`) of `vol` for fast ground/wall probing.
    pub fn compute_feet(vol: &SparseVolume) -> (DVec3, Vec<DVec3>) {
        let mut best_dot = [f64::NEG_INFINITY; 26];
        let mut best_pt = [DVec3::ZERO; 26];
        let mut sum = DVec3::ZERO;
        let mut count = 0usize;

        let mut visit = |x: i32, y: i32, z: i32| {
            let p = DVec3::new((x as f64 + 0.5) * 0.01, (y as f64 + 0.5) * 0.01, (z as f64 + 0.5) * 0.01);
            sum += p;
            count += 1;
            for (k, d) in FEET_DIRS.iter().enumerate() {
                let dot = p.x * d[0] + p.y * d[1] + p.z * d[2];
                if dot > best_dot[k] {
                    best_dot[k] = dot;
                    best_pt[k] = p;
                }
            }
        };

        for (&bk, &u) in &vol.uniform {
            if u == 0 {
                continue;
            }
            let bx = (bk.bx() as i32) * 16;
            let by = (bk.by() as i32) * 16;
            let bz = (bk.bz() as i32) * 16;
            for dz in [0, 15] {
                for dy in [0, 15] {
                    for dx in [0, 15] {
                        visit(bx + dx, by + dy, bz + dz);
                    }
                }
            }
        }
        for (&bk, b) in &vol.bricks {
            let bx = (bk.bx() as i32) * 16;
            let by = (bk.by() as i32) * 16;
            let bz = (bk.bz() as i32) * 16;
            for lz in 0..16 {
                for ly in 0..16 {
                    for lx in 0..16 {
                        if b.cells[lx + 16 * ly + 256 * lz] != 0 {
                            visit(bx + lx as i32, by + ly as i32, bz + lz as i32);
                        }
                    }
                }
            }
        }
        let center = if count > 0 { sum / (count as f64) } else { DVec3::ZERO };
        let mut feet = Vec::new();
        for k in 0..26 {
            if best_dot[k].is_finite() {
                let pt = best_pt[k];
                if !feet.iter().any(|&ex: &DVec3| (ex - pt).length_squared() < 1e-4) {
                    feet.push(pt);
                }
            }
        }
        (center, feet)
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
    let skip_parent = tick.saturating_sub(ch.born_tick) < CHUNK_FREE_TICKS;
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
            // (down along what it grazes, its sideways speed lost)
            let down = centre + DVec3::new(0.0, v.y * h, 0.0) - rot * c;
            if touches(&mut cur, down, rot).is_none() {
                ch.position = down;
                ch.rotation = rot;
                ch.slides += 1;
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
        let speed = v.length();
        let dust_out = (speed > 3.0).then(|| DustCloudEvent {
            position: Vec3::new(touch.x as f32, touch.y as f32, touch.z as f32),
            radius: ((ch.cells as f32).cbrt() * 0.03).clamp(0.4, 3.0),
            color: [0.62, 0.58, 0.52],
            opacity: (speed as f32 * 0.08).clamp(0.2, 0.85),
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

/// Advance flying chunks ballistically against [`StaticMatter`] (`rayon`-parallel on native),
/// returning settled chunk indices, hard-impact smash candidates (`>= SMASH_LEAST`), and dust events.
pub fn step_flying_chunks(
    chunks: &mut [FlyingChunk],
    dt: f64,
    tick: u64,
    kill_y: f64,
    statics: &StaticMatter,
) -> (Vec<usize>, Vec<(usize, DVec3, f64)>, Vec<DustCloudEvent>) {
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
            dust.push(d);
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
