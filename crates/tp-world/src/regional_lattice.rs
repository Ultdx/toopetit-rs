//! A regional building's lattice from its design (session 87, 33.10 h: `designBricks`, `o.remoteLattice`, `latticeOf`): its bricks as
//! the lattice reads them, never generated (a brick of one matter by its classification, a mixed one by 64 points of the view of its
//! 64³ block), read on all threads (the oracle's generation workers) at its first loss of matter, never at load; the lattice calibrated on
//! that design intact (`seats`, `needs`, `frees`: resting on a thin floor, overloaded intact, not holding intact); its first lattice read
//! by those bricks and the ones it knows (as they are, an edited one from its runs), never by all its chunks. What solves the lattice
//! and breaks what gives way (`stepStructures`) is the physics port's (its phase B): this is what it reads for a regional object.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use tp_math::IVec3;
use tp_physics::{ObjectId, StructureNet, StructureRules};
use tp_voxel::{BRICK_CELLS, BrickKey, Regional, SparseVolume, VoxelGenerator, decode_brick_rle};

/// Every 64³ block of a volume of `dims`, by z, y, x (`chunkKey`).
pub fn all_chunks(dims: IVec3) -> Vec<u32> {
    let n = IVec3::new((dims.x + 63) / 64, (dims.y + 63) / 64, (dims.z + 63) / 64);
    let mut out = Vec::with_capacity((n.x * n.y * n.z).max(0) as usize);
    for z in 0..n.z {
        for y in 0..n.y {
            for x in 0..n.x {
                out.push((x as u32) | ((y as u32) << 10) | ((z as u32) << 20));
            }
        }
    }
    out
}

/// The bricks of block `ck` of design `g` (`designBricks`' body for one block): `(key, count × 256 + first matter)` of each that holds
/// matter.
fn block_bricks(g: &dyn VoxelGenerator, dims: IVec3, ck: u32, out: &mut Vec<(u32, u32)>) {
    let (cx, cy, cz) = ((ck & 1023) as i32, ((ck >> 10) & 1023) as i32, (ck >> 20) as i32);
    let lo = IVec3::new(cx * 64, cy * 64, cz * 64);
    let hi = IVec3::new(dims.x.min(lo.x + 64), dims.y.min(lo.y + 64), dims.z.min(lo.z + 64));
    if hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z {
        return;
    }
    let whole = g.classify(lo, hi);
    if whole == 0 {
        return;
    }
    let view = if whole < 0 { g.within(lo, hi) } else { None };
    let at = |x: i32, y: i32, z: i32| view.as_deref().map_or_else(|| g.at(x, y, z), |v| v.at(x, y, z));
    let classify = |l: IVec3, h: IVec3| view.as_deref().map_or_else(|| g.classify(l, h), |v| v.classify(l, h));
    for bz in cz * 4..cz * 4 + 4 {
        for by in cy * 4..cy * 4 + 4 {
            for bx in cx * 4..cx * 4 + 4 {
                let l = IVec3::new(bx * 16, by * 16, bz * 16);
                let h = IVec3::new(dims.x.min(l.x + 16), dims.y.min(l.y + 16), dims.z.min(l.z + 16));
                if h.x <= l.x || h.y <= l.y || h.z <= l.z {
                    continue;
                }
                let key = (bx as u32) | ((by as u32) << 10) | ((bz as u32) << 20);
                let k = if whole > 0 { whole } else { classify(l, h) };
                if k == 0 {
                    continue;
                }
                if k > 0 {
                    out.push((key, 4096 * 256 + k as u32));
                    continue;
                }
                let (mut hits, mut first) = (0u32, 0u8);
                for z in (2..16).step_by(4) {
                    for y in (2..16).step_by(4) {
                        for x in (2..16).step_by(4) {
                            let m = if l.x + x < dims.x && l.y + y < dims.y && l.z + z < dims.z { at(l.x + x, l.y + y, l.z + z) } else { 0 };
                            if m != 0 {
                                hits += 1;
                                if first == 0 {
                                    first = m;
                                }
                            }
                        }
                    }
                }
                if hits > 0 {
                    out.push((key, hits * 64 * 256 + first as u32));
                }
            }
        }
    }
}

/// `designBricks`: the bricks of blocks `chunks` of design `g` as the lattice reads them, in the blocks' order (the blocks shared out
/// to all threads, as the oracle's workers, then put back in their order).
pub fn design_bricks(g: &(dyn VoxelGenerator + Sync), dims: IVec3, chunks: &[u32]) -> Vec<(u32, u32)> {
    let per = |&ck: &u32| {
        let mut out = Vec::new();
        block_bricks(g, dims, ck, &mut out);
        out
    };
    #[cfg(not(target_arch = "wasm32"))]
    let parts: Vec<Vec<(u32, u32)>> = {
        use rayon::prelude::*;
        chunks.par_iter().map(per).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let parts: Vec<Vec<(u32, u32)>> = chunks.iter().map(per).collect();
    parts.into_iter().flatten().collect()
}

/// A regional object's brick `key` as its lattice reads it, never generating it (`latticeOf`'s `of`): known here as it is, an edited
/// one given back from its runs, else its design's (`count × 256 + first matter`, 0 none).
pub fn lattice_brick(regional: &Regional, volume: &SparseVolume, design: &FxHashMap<u32, u32>, key: u32) -> u32 {
    let k = BrickKey(key);
    let count = |cells: &[u8; BRICK_CELLS]| {
        let (mut n, mut m) = (0u32, 0u8);
        for &c in cells.iter() {
            if c != 0 {
                n += 1;
                if m == 0 {
                    m = c;
                }
            }
        }
        if n > 0 { n * 256 + m as u32 } else { 0 }
    };
    if regional.is_known(k) {
        let u = volume.uniform_at(k);
        if u != 0 {
            return 4096 * 256 + u as u32;
        }
        return volume.bricks.get(&k).map_or(0, |b| count(&b.cells));
    }
    if let Some(rle) = regional.stored.get(&k) {
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        decode_brick_rle(rle, &mut cells);
        return count(&cells);
    }
    design.get(&key).copied().unwrap_or(0)
}

/// A lattice calibrated on its design intact (`latticeCal`): read by the design's bricks in their order, then `seats`, solved, `needs`
/// and `frees` of what gave way; handed to each lattice of the same extent.
#[derive(Clone, Debug)]
pub struct LatticeCalibration {
    pub seat: Vec<u8>,
    pub need: Vec<f32>,
    pub free: Vec<u8>,
    /// The cells its intact design gave (the solve's answer, for the tests).
    pub gives: usize,
}

/// The calibration of a lattice of `dims` on `design` intact (`latticeOf`'s first part, run whole).
pub fn calibrate_design(dims: IVec3, design: &[(u32, u32)], rules: &StructureRules, density_scale: f64) -> (StructureNet, LatticeCalibration) {
    let map: FxHashMap<u32, u32> = design.iter().copied().collect();
    let keys: Vec<u32> = design.iter().map(|e| e.0).collect();
    let mut net = StructureNet::new(dims.to_array());
    net.read_keys(&keys, 0, keys.len(), &|k| map.get(&k).copied().unwrap_or(0), &rules.density, density_scale);
    net.seat = Some(net.seats());
    let gives = net.solve(rules);
    let cal = LatticeCalibration { seat: net.seat.clone().unwrap(), need: net.needs(&gives), free: net.frees(&gives), gives: gives.len() };
    (net, cal)
}

/// A regional object's first lattice (`latticeOf` for `o.regional`): read by the bricks of its design (in their order), then those it
/// knows or keeps edited that its design has not (by key: the oracle's in its sets' order), each as [`lattice_brick`] reads it; its
/// calibration handed to it when of the same extent.
pub fn regional_lattice(
    regional: &Regional,
    volume: &SparseVolume,
    design: &[(u32, u32)],
    calibration: Option<&LatticeCalibration>,
    rules: &StructureRules,
    density_scale: f64,
) -> StructureNet {
    let map: FxHashMap<u32, u32> = design.iter().copied().collect();
    let mut keys: Vec<u32> = design.iter().map(|e| e.0).collect();
    let mut more: Vec<u32> = regional.known.iter().map(|k| k.0).filter(|k| !map.contains_key(k)).collect();
    more.extend(regional.stored.keys().map(|k| k.0).filter(|k| !map.contains_key(k) && !regional.is_known(BrickKey(*k))));
    more.sort_unstable();
    keys.extend(more);
    let mut net = StructureNet::new(volume.dims.to_array());
    if let Some(c) = calibration.filter(|c| c.need.len() == net.fill.len()) {
        net.seat = Some(c.seat.clone());
        net.need = Some(c.need.clone());
        net.free = Some(c.free.clone());
    }
    net.read_keys(&keys, 0, keys.len(), &|k| lattice_brick(regional, volume, &map, k), &rules.density, density_scale);
    net
}

impl crate::world::VoxelWorld {
    /// Regional object `oid`'s lattice as its structure reads it (`latticeOf` for `o.regional`): its design's bricks read on all threads
    /// the first time (`designBricks`, kept), the lattice calibrated on them intact once (`latticeCal`), then read by them and the bricks
    /// it knows, nothing generated; `density_scale` the object's. `None` when it is not regional. The caller (the structure's step,
    /// `stepStructures`) asks for it at the object's first loss of matter (`lost_matter`), never at load.
    pub fn regional_lattice(&mut self, oid: ObjectId, rules: &StructureRules, density_scale: f64) -> Option<StructureNet> {
        let o = self.objects.get_mut(oid)?;
        let dims = o.volume.dims;
        let part = o.regional.as_deref_mut()?;
        let design = match &part.design {
            Some(d) => Arc::clone(d),
            None => {
                let d = Arc::new(design_bricks(part.regional.generator.as_ref(), dims, &all_chunks(dims)));
                part.design = Some(Arc::clone(&d));
                d
            }
        };
        if part.calibration.is_none() {
            part.calibration = Some(Arc::new(calibrate_design(dims, &design, rules, density_scale).1));
        }
        Some(regional_lattice(&part.regional, &o.volume, &design, part.calibration.as_deref(), rules, density_scale))
    }
}
