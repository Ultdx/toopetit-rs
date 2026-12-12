//! The drawn deformation of a soft object (`rendering/deform.ts`, `deformation-cache.ts`), line for line: its surface cells carried by the
//! displacement of its lattice's nodes (`f32`, as the drawing reads them), each written as a small box into a volume of its own: a forward
//! map only, nothing inverted.

use std::collections::HashMap;

use glam::{DVec3, IVec3};
use tp_math::hypot3;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::soft::{GRID, SoftBody};

/// Below this largest displacement of a node (m) the rest shape is drawn (at 1 cm the deformation is invisible and only adds seams).
pub const DEFORM_LEAST: f64 = 0.004;
/// A deformed volume's side at most (cells).
const SIDE_MOST: i32 = 400;

/// A deformed volume: its cells, where its corner is in the object's frame (m), which cell of the object each of its was made from
/// (both as `x + nx (y + ny z)`).
#[derive(Debug, Clone)]
pub struct Deformed {
    pub volume: SparseVolume,
    pub offset: DVec3,
    pub sources: Vec<(i64, i64)>,
}

/// Where the lattice carries the point `p` (m, the object's frame) from its rest, `nodes` the positions of its nodes (x, y, z each),
/// `size` the object's extent (m).
pub fn displacement(p: DVec3, size: DVec3, nodes: &[f32]) -> DVec3 {
    let (mut c, mut t) = ([0usize; 3], [0.0f64; 3]);
    for a in 0..3 {
        let f = ((p[a] / size[a]) * GRID[a] as f64 - 0.5).min(GRID[a] as f64 - 1.00001).max(0.0);
        c[a] = f.floor() as usize;
        t[a] = f - c[a] as f64;
    }
    let mut d = DVec3::ZERO;
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                let i = [c[0] + x, c[1] + y, c[2] + z];
                let n = (i[0] + GRID[0] * (i[1] + GRID[1] * i[2])) * 3;
                let w = (if x == 1 { t[0] } else { 1.0 - t[0] }) * (if y == 1 { t[1] } else { 1.0 - t[1] }) * (if z == 1 { t[2] } else { 1.0 - t[2] });
                for a in 0..3 {
                    d[a] += (f64::from(nodes[n + a]) - ((i[a] as f64 + 0.5) / GRID[a] as f64) * size[a]) * w;
                }
            }
        }
    }
    d
}

/// The cells of `v` with an empty one beside them (its surface: a ray stops there), in the order its bricks are visited.
pub fn surface_cells(v: &SparseVolume) -> Vec<(IVec3, u8)> {
    let mut out = Vec::new();
    let mut bricks: Vec<u32> = v.bricks.keys().map(|k| k.0).collect();
    bricks.sort_unstable();
    let mut uniform: Vec<u32> = v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0).collect();
    uniform.sort_unstable();
    for key in bricks.into_iter().chain(uniform) {
        let [bx, by, bz] = BrickKey(key).coords();
        let at = IVec3::new(bx as i32, by as i32, bz as i32) * 16;
        let cells = v.brick_data(BrickKey(key));
        for (i, &m) in cells.iter().enumerate().take(BRICK_CELLS) {
            if m == 0 {
                continue;
            }
            let l = IVec3::new((i & 15) as i32, ((i >> 4) & 15) as i32, (i >> 8) as i32);
            let beside = |d: IVec3| {
                let n = l + d;
                if n.min_element() >= 0 && n.max_element() < 16 {
                    cells[(n.x | (n.y << 4) | (n.z << 8)) as usize]
                } else {
                    v.get(at.x + n.x, at.y + n.y, at.z + n.z)
                }
            };
            let open = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z].into_iter().any(|d| beside(d) == 0);
            if open {
                out.push((at + l, m));
            }
        }
    }
    out
}

/// The volume the cells `entries` of an object of `dims` voxels make where its lattice's nodes are (`None`: past 400 cells a side).
pub fn forward_voxelize(dims: IVec3, entries: &[(IVec3, u8)], nodes: &[f32]) -> Option<Deformed> {
    let size = dims.as_dvec3() * 0.01;
    let mut points: Vec<(DVec3, DVec3, u8, i64)> = Vec::with_capacity(entries.len());
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for &(c, m) in entries {
        let p = DVec3::new((f64::from(c.x) + 0.5) * 0.01, (f64::from(c.y) + 0.5) * 0.01, (f64::from(c.z) + 0.5) * 0.01);
        let d = displacement(p, size, nodes);
        let out = p + d;
        let mut half = DVec3::ZERO;
        for a in 0..3 {
            let mut q = p;
            q[a] += 0.01;
            let dd = displacement(q, size, nodes);
            for b in 0..3 {
                half[b] += ((if a == b { 0.01 } else { 0.0 }) + dd[b] - d[b]).abs() * 0.5;
            }
        }
        for a in 0..3 {
            // (a little over half a voxel: the boxes side by side overlap, no cracks)
            half[a] = half[a].min(0.018).max(0.0055);
            lo[a] = lo[a].min(((out[a] - half[a] + 1e-7) * 100.0).floor());
            hi[a] = hi[a].max(((out[a] + half[a] - 1e-7) * 100.0).ceil());
        }
        points.push((out, half, m, i64::from(c.x) + i64::from(dims.x) * (i64::from(c.y) + i64::from(dims.y) * i64::from(c.z))));
    }
    if points.is_empty() {
        return Some(Deformed { volume: SparseVolume::new(IVec3::ONE), offset: DVec3::ZERO, sources: Vec::new() });
    }
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).max_element() > f64::from(SIDE_MOST) {
        return None;
    }
    let shape = (hi - lo).as_ivec3().max(IVec3::ONE);
    let at = |c: IVec3| i64::from(c.x) + i64::from(shape.x) * (i64::from(c.y) + i64::from(shape.y) * i64::from(c.z));
    let mut volume = SparseVolume::new(shape);
    let mut order: Vec<(i64, i64)> = Vec::new();
    let mut place: HashMap<i64, usize> = HashMap::new();
    for (p, h, m, source) in points {
        let a = ((p - h + DVec3::splat(1e-7)) * 100.0).floor() - lo;
        let b = ((p + h - DVec3::splat(1e-7)) * 100.0).ceil() - lo;
        let (a, b) = (a.as_ivec3(), b.as_ivec3());
        for z in a.z..b.z {
            for y in a.y..b.y {
                for x in a.x..b.x {
                    let c = IVec3::new(x, y, z);
                    volume.set(x, y, z, m);
                    // (in the order each was first written, its last source: a JS `Map`)
                    match place.entry(at(c)) {
                        std::collections::hash_map::Entry::Occupied(e) => order[*e.get()].1 = source,
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(order.len());
                            order.push((at(c), source));
                        }
                    }
                }
            }
        }
    }
    Some(Deformed { volume, offset: lo * 0.01, sources: order })
}

impl SoftBody {
    /// The largest displacement of a node with matter (m).
    pub fn largest(&self) -> f64 {
        self.nodes.iter().filter(|n| n.mass != 0.0).map(|n| hypot3(n.p.x - n.rest.x, n.p.y - n.rest.y, n.p.z - n.rest.z)).fold(0.0, f64::max)
    }
}
