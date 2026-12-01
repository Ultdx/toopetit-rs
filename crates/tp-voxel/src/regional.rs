//! The nodes of a regional object's render tree sampled from its generator (`object-trees.ts:sampleNode`, `sampleBox`,
//! `thinCells`): pure, the same on whatever thread samples them (the oracle's generation workers and its page's `ObjectTrees`).
//! A level-0 brick is [`crate::regional_brick`].

use tp_math::{IVec3, hypot3};

use crate::brick::{BRICK_CELLS, BrickKey};
use crate::tree::{THIN_LEVEL, THIN_SHELL};
use crate::volume::{GeneratorView, VoxelGenerator};

/// `BRICK_NONE`: nothing at all (out of the volume, or classified empty).
pub const NODE_NONE: i16 = -2;
/// `BRICK_CELLS`: the node's 16³ cells.
pub const NODE_CELLS: i16 = -1;
/// `ObjectTrees.thinReach`: how far from a sampled cell's centre the matter makes it a candidate thin cell (cells).
pub const THIN_REACH: f64 = 0.5;

/// A node of a regional object's tree as its generator gives it (`SampledNode`): its kind ([`NODE_NONE`], a matter, `0` with
/// `mixed` when its cells all went to air, or [`NODE_CELLS`]), whether its subtree differs from it, and its cells for
/// [`NODE_CELLS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampledNode {
    pub kind: i16,
    pub mixed: bool,
    pub cells: Option<Box<[u8; BRICK_CELLS]>>,
}

impl SampledNode {
    const NONE: SampledNode = SampledNode { kind: NODE_NONE, mixed: false, cells: None };
}

/// `uniformOf`: the one matter of all its cells, if they are all the same.
fn uniform(b: &[u8; BRICK_CELLS]) -> Option<u8> {
    let m = b[0];
    b.iter().all(|&c| c == m).then_some(m)
}

/// Node `(k ≥ 1, key)` of a regional volume of dims `dims` from its generator `g` (`sampleNode`): empty or one matter all the way
/// down when its classification proves it (exact: no children), else its 16³ cells sampled at their centres (by octants where a
/// view narrows, `sampleBox`), with the thin matter kept up to [`THIN_LEVEL`] (`thinCells`), mixed; a blocky document's node at
/// or under its `blockLevel` is its content exactly. `reach`: [`THIN_REACH`].
pub fn sample_node(g: &dyn VoxelGenerator, dims: IVec3, k: u8, key: BrickKey, reach: f64) -> SampledNode {
    let [bx, by, bz] = key.coords();
    let size = 16i32 << k;
    let lo = IVec3::new(bx as i32 * size, by as i32 * size, bz as i32 * size);
    let hi = IVec3::new(dims.x.min(lo.x + size), dims.y.min(lo.y + size), dims.z.min(lo.z + size));
    if hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z {
        return SampledNode::NONE;
    }
    let c = g.classify(lo, hi);
    if c == 0 {
        return SampledNode::NONE;
    }
    if c > 0 {
        return SampledNode { kind: c, mixed: false, cells: None };
    }
    let view = g.within(lo, hi);
    let cell = 1i32 << k;
    let half = cell >> 1;
    let mut b = Box::new([0u8; BRICK_CELLS]);
    let mut n: u32 = 0;
    if let Some(view) = view.as_deref() {
        n = sample_box(view, lo, cell, dims, &mut b, 0, 0, 0, 16);
    } else {
        for z in 0..16 {
            let vz = lo.z + z * cell + half;
            if vz >= dims.z {
                continue;
            }
            for y in 0..16 {
                let vy = lo.y + y * cell + half;
                if vy >= dims.y {
                    continue;
                }
                for x in 0..16 {
                    let vx = lo.x + x * cell + half;
                    if vx >= dims.x {
                        continue;
                    }
                    let m = g.at(vx, vy, vz);
                    if m != 0 {
                        b[(x + 16 * y + 256 * z) as usize] = m;
                        n += 1;
                    }
                }
            }
        }
    }
    // (a blocky document: cells no larger than its own are its content exactly, nothing thin to look for, no children)
    if g.block_level().is_some_and(|l| k <= l) {
        if n == 0 {
            return SampledNode::NONE;
        }
        return match uniform(&b) {
            Some(m) if n == BRICK_CELLS as u32 => SampledNode { kind: m as i16, mixed: false, cells: None },
            _ => SampledNode { kind: NODE_CELLS, mixed: false, cells: Some(b) },
        };
    }
    if k > 0 && k <= THIN_LEVEL {
        n += thin_cells(g, &mut b, lo, cell, dims, reach);
    }
    if n == 0 {
        return SampledNode { kind: 0, mixed: true, cells: None };
    }
    match uniform(&b) {
        Some(m) => SampledNode { kind: m as i16, mixed: true, cells: None },
        None => SampledNode { kind: NODE_CELLS, mixed: true, cells: Some(b) },
    }
}

/// `sampleBox`: the cells `(i0, j0, k0)` to `+ s` of a node of cells of `cell` voxels from voxel `lo`, sampled at their centres into
/// `b` by octants: a box its view classifies empty left, one of a matter filled at once, a mixed one narrowed and split down to boxes
/// of 2³ cells, those evaluated cell by cell; the cells whose centre is past the volume left out. Returns the cells set.
#[allow(clippy::too_many_arguments)]
fn sample_box(
    v: &dyn GeneratorView,
    lo: IVec3,
    cell: i32,
    dims: IVec3,
    b: &mut [u8; BRICK_CELLS],
    i0: i32,
    j0: i32,
    k0: i32,
    s: i32,
) -> u32 {
    let half = cell >> 1;
    let x0 = lo.x + i0 * cell;
    let y0 = lo.y + j0 * cell;
    let z0 = lo.z + k0 * cell;
    // (the cells whose centre is in the volume: `Math.ceil((dims - half - x0) / cell)`)
    let count = |d: i32, o: i32| s.min(((d - half - o) as f64 / cell as f64).ceil() as i32);
    let (nx, ny, nz) = (count(dims.x, x0), count(dims.y, y0), count(dims.z, z0));
    if nx <= 0 || ny <= 0 || nz <= 0 {
        return 0;
    }
    let blo = IVec3::new(x0, y0, z0);
    let bhi = IVec3::new(
        dims.x.min(x0 + nx * cell),
        dims.y.min(y0 + ny * cell),
        dims.z.min(z0 + nz * cell),
    );
    let c = v.classify(blo, bhi);
    if c == 0 {
        return 0;
    }
    if c > 0 {
        for z in 0..nz {
            for y in 0..ny {
                let at = (i0 + 16 * (j0 + y) + 256 * (k0 + z)) as usize;
                b[at..at + nx as usize].fill(c as u8);
            }
        }
        return (nx * ny * nz) as u32;
    }
    let mut n = 0u32;
    if s <= 2 {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let m = v.at(x0 + x * cell + half, y0 + y * cell + half, z0 + z * cell + half);
                    if m != 0 {
                        b[(i0 + x + 16 * (j0 + y) + 256 * (k0 + z)) as usize] = m;
                        n += 1;
                    }
                }
            }
        }
        return n;
    }
    let w = v.within(blo, bhi);
    let h = s >> 1;
    for o in 0..8 {
        n += sample_box(
            w.as_ref(),
            lo,
            cell,
            dims,
            b,
            i0 + (o & 1) * h,
            j0 + ((o >> 1) & 1) * h,
            k0 + (o >> 2) * h,
            h,
        );
    }
    n
}

/// `thinCells`: the empty cells of sampled node `b` (16³ cells of `cell` voxels from voxel `lo`) that the generator's matter reaches
/// (its distance at the centre within `reach` of a cell, or its classification of the cell's box without a distance), with at most
/// [`THIN_SHELL`] of their known neighbours full, the nearest of their candidate neighbours: given the matter met inside them (at a
/// quarter of the cell from the centre, else down the distance's gradient). Returns how many.
fn thin_cells(g: &dyn VoxelGenerator, b: &mut [u8; BRICK_CELLS], lo: IVec3, cell: i32, dims: IVec3, thin_reach: f64) -> u32 {
    let has_dist = g.has_distance();
    let dist = |x: f64, y: f64, z: f64| g.signed_distance(x, y, z).unwrap_or(f64::INFINITY);
    let reach = thin_reach * cell as f64;
    let half = cell as f64 / 2.0;
    // (candidates' distances, as the oracle's `Float32Array`)
    let mut near = vec![f32::INFINITY; BRICK_CELLS];
    // (its sub-blocks of 4³ cells the generator proves empty, and each one's view grown by the reach, for its distance)
    let mut empty = [false; 64];
    let mut near1: Vec<Option<Box<dyn GeneratorView + '_>>> = (0..64).map(|_| None).collect();
    let grow = reach.ceil() as i32 + 2;
    // (each sub-block's distance, the design narrowed to it grown by the reach, where the generator narrows: `GeneratorView.distance`)
    let narrow = has_dist;
    for sz in 0..4 {
        for sy in 0..4 {
            for sx in 0..4 {
                let l = IVec3::new(lo.x + sx * 4 * cell, lo.y + sy * 4 * cell, lo.z + sz * 4 * cell);
                let h = IVec3::new(
                    dims.x.min(l.x + 4 * cell),
                    dims.y.min(l.y + 4 * cell),
                    dims.z.min(l.z + 4 * cell),
                );
                let s = (sx + 4 * (sy + 4 * sz)) as usize;
                if h.x <= l.x || h.y <= l.y || h.z <= l.z || g.classify(l, h) == 0 {
                    empty[s] = true;
                } else if narrow {
                    let gl = IVec3::new((l.x - grow).max(0), (l.y - grow).max(0), (l.z - grow).max(0));
                    let gh = IVec3::new((h.x + grow).min(dims.x), (h.y + grow).min(dims.y), (h.z + grow).min(dims.z));
                    if let Some(v) = g.within(gl, gh) {
                        if v.has_distance() {
                            near1[s] = Some(v);
                        }
                    }
                }
            }
        }
    }
    for z in 0..16i32 {
        for y in 0..16i32 {
            for x in 0..16i32 {
                let i = (x + 16 * y + 256 * z) as usize;
                let s = ((x >> 2) + 4 * ((y >> 2) + 4 * (z >> 2))) as usize;
                if b[i] != 0 || empty[s] {
                    continue;
                }
                let cx = (lo.x + x * cell) as f64 + half;
                let cy = (lo.y + y * cell) as f64 + half;
                let cz = (lo.z + z * cell) as f64 + half;
                if cx >= dims.x as f64 || cy >= dims.y as f64 || cz >= dims.z as f64 {
                    continue;
                }
                if has_dist {
                    let d = match &near1[s] {
                        Some(v) => v.distance(cx, cy, cz).unwrap_or(f64::INFINITY),
                        None => dist(cx, cy, cz),
                    };
                    if d <= reach {
                        near[i] = d as f32;
                    }
                } else {
                    let l = IVec3::new((cx - half) as i32, (cy - half) as i32, (cz - half) as i32);
                    let h = IVec3::new(
                        ((cx + half) as i32).min(dims.x),
                        ((cy + half) as i32).min(dims.y),
                        ((cz + half) as i32).min(dims.z),
                    );
                    if g.classify(l, h) != 0 {
                        near[i] = 0.0;
                    }
                }
            }
        }
    }
    let mut found: Vec<(usize, u8)> = Vec::new();
    let q = cell as f64 / 4.0;
    for z in 0..16i32 {
        for y in 0..16i32 {
            for x in 0..16i32 {
                let i = (x + 16 * y + 256 * z) as usize;
                let d0 = near[i];
                if d0 == f32::INFINITY {
                    continue;
                }
                // (ties all kept)
                if (x > 0 && near[i - 1] < d0)
                    || (x < 15 && near[i + 1] < d0)
                    || (y > 0 && near[i - 16] < d0)
                    || (y < 15 && near[i + 16] < d0)
                    || (z > 0 && near[i - 256] < d0)
                    || (z < 15 && near[i + 256] < d0)
                {
                    continue;
                }
                let cx = (lo.x + x * cell) as f64 + half;
                let cy = (lo.y + y * cell) as f64 + half;
                let cz = (lo.z + z * cell) as f64 + half;
                let (mut known, mut full) = (0u32, 0u32);
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (xx, yy, zz) = (x + dx, y + dy, z + dz);
                            if (dx == 0 && dy == 0 && dz == 0) || xx < 0 || yy < 0 || zz < 0 || xx > 15 || yy > 15 || zz > 15 {
                                continue;
                            }
                            known += 1;
                            if b[(xx + 16 * yy + 256 * zz) as usize] != 0 {
                                full += 1;
                            }
                        }
                    }
                }
                if full as f64 > THIN_SHELL * known as f64 {
                    continue;
                }
                // (its matter: one of 8 points at a quarter of the cell, else the surface down the gradient)
                let mut m = 0u8;
                for o in 0..8 {
                    if m != 0 {
                        break;
                    }
                    m = g.at(
                        (cx + if o & 1 != 0 { q } else { -q }).floor() as i32,
                        (cy + if o & 2 != 0 { q } else { -q }).floor() as i32,
                        (cz + if o & 4 != 0 { q } else { -q }).floor() as i32,
                    );
                }
                if m == 0 && has_dist {
                    let d = dist(cx, cy, cz);
                    let e = 0.5;
                    let gx = dist(cx + e, cy, cz) - dist(cx - e, cy, cz);
                    let gy = dist(cx, cy + e, cz) - dist(cx, cy - e, cz);
                    let gz = dist(cx, cy, cz + e) - dist(cx, cy, cz - e);
                    let mut l = hypot3(gx, gy, gz);
                    if l == 0.0 || l.is_nan() {
                        l = 1.0;
                    }
                    let s = d + 0.5;
                    m = g.at(
                        (cx - (gx / l) * s).floor() as i32,
                        (cy - (gy / l) * s).floor() as i32,
                        (cz - (gz / l) * s).floor() as i32,
                    );
                }
                if m != 0 {
                    found.push((i, m));
                }
            }
        }
    }
    // (set after the pass: the neighbours counted are the sampled ones)
    for &(i, m) in &found {
        b[i] = m;
    }
    found.len() as u32
}
