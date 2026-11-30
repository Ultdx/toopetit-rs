//! A floating body's footprint for the water's shaders (`hull-foot.ts`, phase 30h.7, session 71): across its box (x, z), `side`² cells,
//! the lowest matter of each column and how high above it the hull keeps the water out. The water drawn over a body is cut where a
//! point is in its hull: at or over that lowest matter and under that height (`spill`).
//!
//! `spill`: the level from which the water outside reaches the air just over the column's lowest matter, through the air of the box
//! (a flood by levels over a coarse grid of the box's occupancy, its sides and bottom open): a cockpit's air is reached over its
//! gunwale (dry up to there), the air over a plate at its own height (nothing dry over it).
//!
//! Pure, run once per revision of a body's volume (never per frame). Heights in a byte: the box's height × v / 254; 255: no matter.

use crate::SparseVolume;

/// The grid of the flood: its layers' thickness (voxels).
const LAYER: i32 = 2;

/// `low` and `spill` (`side`² bytes each) of `v` (its dims). `open` false: the whole column over its lowest matter dry (spill 254).
pub fn hull_foot(v: &SparseVolume, side: usize, open: bool) -> (Vec<u8>, Vec<u8>) {
    let s = side;
    let (dx, dy, dz) = (v.dims.x.max(0) as usize, v.dims.y.max(0), v.dims.z.max(0) as usize);
    let mut low = vec![f64::INFINITY; s * s];
    let cell_x: Vec<usize> = (0..dx).map(|x| (s - 1).min(((x as f64 / dx as f64) * s as f64).floor() as usize)).collect();
    let cell_z: Vec<usize> = (0..dz).map(|z| s * (s - 1).min(((z as f64 / dz as f64) * s as f64).floor() as usize)).collect();
    let h = ((dy as f64 / LAYER as f64).ceil() as usize).max(1);
    let mut occ = if open { vec![0u8; s * s * h] } else { Vec::new() };
    // The lowest matter of each cell (exact, voxels) and the coarse occupancy (a layer of a cell full when any voxel of it is matter).
    for (k, &m) in &v.uniform {
        if m == 0 {
            continue;
        }
        let [bx, by, bz] = k.coords().map(|c| c as i32 * 16);
        let ly0 = (by / LAYER) as usize;
        let ly1 = h.min(((by + 16).min(dy) as f64 / LAYER as f64).ceil() as usize);
        for z in bz as usize..(bz as usize + 16).min(dz) {
            for x in bx as usize..(bx as usize + 16).min(dx) {
                let c = cell_x[x] + cell_z[z];
                if (by as f64) < low[c] {
                    low[c] = by as f64;
                }
                if open {
                    for l in ly0..ly1 {
                        occ[c + s * s * l] = 1;
                    }
                }
            }
        }
    }
    for (k, brick) in &v.bricks {
        let [bx, by, bz] = k.coords().map(|c| c as i32 * 16);
        let cells = &brick.cells;
        let mut lz = 0;
        while lz < 16 && (bz + lz) < dz as i32 {
            let mut lx = 0;
            while lx < 16 && (bx + lx) < dx as i32 {
                let c = cell_x[(bx + lx) as usize] + cell_z[(bz + lz) as usize];
                // (the occupancy read one column of voxels in two along x and z: a wall 2 cm thick or more is seen; the lowest matter
                // of each column stays exact)
                let all = open && (lx & 1) == 0 && (lz & 1) == 0;
                let mut ly = 0;
                while ly < 16 && by + ly < dy {
                    if cells[(lx + 16 * ly + 256 * lz) as usize] != 0 {
                        let y = by + ly;
                        if (y as f64) < low[c] {
                            low[c] = y as f64;
                        }
                        // (the first matter of every column marked: its layer is never air under the others)
                        if open {
                            occ[c + s * s * (y / LAYER) as usize] = 1;
                        }
                        if !all {
                            break;
                        }
                    }
                    ly += 1;
                }
                lx += 1;
            }
            lz += 1;
        }
    }
    let byte = |y: f64| -> u8 { (254.0f64).min(((y / dy as f64) * 254.0).floor()) as u8 };
    let low_b: Vec<u8> = low.iter().map(|&l| if l == f64::INFINITY { 255 } else { byte(l) }).collect();
    let mut spill: Vec<u8> = low.iter().map(|&l| if l == f64::INFINITY { 255 } else { 254 }).collect();
    if !open {
        return (low_b, spill);
    }
    // The flood: `level` of an air cell, the lowest layer the water outside must rise over to reach it (its path's highest layer), by
    // levels from the box's open sides and bottom.
    let n = s * s * h;
    let mut level = vec![h as i32; n];
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); h];
    let seed = |i: usize, l: i32, level: &mut [i32], buckets: &mut [Vec<usize>]| {
        if occ[i] != 0 || level[i] <= l {
            return;
        }
        level[i] = l;
        buckets[l as usize].push(i);
    };
    for l in 0..h {
        for z in 0..s {
            for x in 0..s {
                if l == 0 || x == 0 || z == 0 || x == s - 1 || z == s - 1 {
                    seed(x + s * z + s * s * l, l as i32, &mut level, &mut buckets);
                }
            }
        }
    }
    for b in 0..h {
        let mut q = std::mem::take(&mut buckets[b]);
        let mut at = 0;
        while at < q.len() {
            let i = q[at];
            at += 1;
            if level[i] != b as i32 {
                continue;
            }
            let l = i / (s * s);
            let c = i - l * s * s;
            let (x, z) = (c % s, c / s);
            let bi = b as i32;
            let li = l as i32;
            // (a level pushed onto this bucket while it is read is read in it: the oracle's queue grows as it walks)
            let push = |j: usize, lv: i32, level: &mut [i32], buckets: &mut [Vec<usize>], q: &mut Vec<usize>| {
                if occ[j] != 0 || level[j] <= lv {
                    return;
                }
                level[j] = lv;
                if lv as usize == b { q.push(j) } else { buckets[lv as usize].push(j) }
            };
            if x > 0 {
                push(i - 1, bi.max(li), &mut level, &mut buckets, &mut q);
            }
            if x < s - 1 {
                push(i + 1, bi.max(li), &mut level, &mut buckets, &mut q);
            }
            if z > 0 {
                push(i - s, bi.max(li), &mut level, &mut buckets, &mut q);
            }
            if z < s - 1 {
                push(i + s, bi.max(li), &mut level, &mut buckets, &mut q);
            }
            if l > 0 {
                push(i - s * s, bi.max(li - 1), &mut level, &mut buckets, &mut q);
            }
            if l < h - 1 {
                push(i + s * s, bi.max(li + 1), &mut level, &mut buckets, &mut q);
            }
        }
        q.clear();
        buckets[b] = q;
    }
    // Each column: the first air layer over its lowest matter; dry up to where the water reaches it (the box's top: none reaches it).
    for c in 0..s * s {
        if low[c] == f64::INFINITY {
            continue;
        }
        let mut l = (low[c] / LAYER as f64).floor() as usize;
        while l < h && occ[c + s * s * l] != 0 {
            l += 1;
        }
        spill[c] = if l >= h { 254 } else { byte((dy as f64).min((level[c + s * s * l] * LAYER) as f64)) };
    }
    (low_b, spill)
}
