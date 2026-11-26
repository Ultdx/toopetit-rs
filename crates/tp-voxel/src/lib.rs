//! Core volumetric data structures for `toopetit-rs`:
//! - 16³ voxel bricks (`VOXEL = 0.01 m`, `BRICK = 16`, `CHUNK = 64`)
//! - Uniform bricks (zero 4096-byte storage)
//! - Copy-on-write pooled brick slab storage (`BrickSlabPool`) with atomic revisions
//! - `4³` sub-block occupancy bitmask (`u64`)
//! - Octahedral 2-byte normal encoding (per `2³` block = 1024 bytes/brick)
//! - RLE brick compression matching `test-voxel-engine/src/engine/voxel/volume.ts`

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use rustc_hash::FxHashMap;
use tp_math::IVec3;

pub const VOXEL: f64 = 0.01;
pub const VOXEL_F32: f32 = 0.01;
pub const BRICK: usize = 16;
pub const BRICK_CELLS: usize = BRICK * BRICK * BRICK; // 4096
pub const CHUNK: usize = 64;

/// Numeric key for a `16³` brick (10 bits per axis: 0..1024 per axis).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct BrickKey(pub u32);

impl BrickKey {
    #[inline]
    pub const fn new(bx: u32, by: u32, bz: u32) -> Self {
        Self((bx & 1023) | ((by & 1023) << 10) | ((bz & 1023) << 20))
    }

    #[inline]
    pub const fn coords(self) -> [u32; 3] {
        [self.0 & 1023, (self.0 >> 10) & 1023, self.0 >> 20]
    }
}

/// 16³ cell array (`x + 16 * y + 256 * z`), heap-allocated or pooled in slabs.
#[derive(Clone, Debug)]
pub struct Brick {
    pub cells: Box<[u8; BRICK_CELLS]>,
    pub revision: u32,
}

impl Default for Brick {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

impl Brick {
    #[inline]
    pub fn new_zeroed() -> Self {
        Self {
            cells: Box::new([0u8; BRICK_CELLS]),
            revision: 1,
        }
    }

    #[inline]
    pub fn new_filled(matter: u8) -> Self {
        Self {
            cells: Box::new([matter; BRICK_CELLS]),
            revision: 1,
        }
    }

    #[inline]
    pub const fn index(x: usize, y: usize, z: usize) -> usize {
        x + 16 * y + 256 * z
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> u8 {
        self.cells[Self::index(x, y, z)]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, matter: u8) {
        self.cells[Self::index(x, y, z)] = matter;
    }

    /// 64-bit occupancy mask of the 4×4×4 sub-blocks (each bit = one 4³ sub-block).
    /// Bit layout: `sx + 4 * sy + 16 * sz`.
    #[inline]
    pub fn occupancy_mask_4x4x4(&self) -> u64 {
        let mut mask = 0u64;
        let c = self.cells.as_slice();
        for sz in 0..4 {
            for sy in 0..4 {
                for sx in 0..4 {
                    let mut occ = 0u32;
                    let base = sx * 4 + 16 * (sy * 4) + 256 * (sz * 4);
                    for dz in 0..4 {
                        let z_off = base + dz * 256;
                        for dy in 0..4 {
                            let row = z_off + dy * 16;
                            // Load 4 adjacent bytes as a single u32.
                            let w = u32::from_ne_bytes([c[row], c[row + 1], c[row + 2], c[row + 3]]);
                            occ |= w;
                        }
                    }
                    if occ != 0 {
                        mask |= 1u64 << (sx + 4 * sy + 16 * sz);
                    }
                }
            }
        }
        mask
    }

    /// Count non-air voxels in this brick.
    #[inline]
    pub fn count_solid(&self) -> u32 {
        let mut n = 0u32;
        for &m in self.cells.iter() {
            n += (m != 0) as u32;
        }
        n
    }

    /// Returns `Some(m)` if all 4096 cells share the same material `m` (including `0` for empty).
    #[inline]
    pub fn uniform_material(&self) -> Option<u8> {
        let first = self.cells[0];
        if self.cells.iter().all(|&v| v == first) {
            Some(first)
        } else {
            None
        }
    }
}

/// Shared immutable brick handle for zero-copy simulation -> render & parallel reads.
#[derive(Clone, Debug)]
pub struct SharedBrick {
    pub cells: Arc<[u8; BRICK_CELLS]>,
    pub revision: u32,
}

/// Simple revisioned pool counter for tracking dirty bricks across threads.
#[derive(Default)]
pub struct RevisionClock {
    next: AtomicU32,
}

impl RevisionClock {
    pub fn bump(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }
}

/// Sparse volumetric grid of 16³ bricks with zero-storage uniform bricks.
#[derive(Clone, Debug)]
pub struct SparseVolume {
    pub dims: IVec3,
    pub bricks: FxHashMap<BrickKey, Brick>,
    pub uniform: FxHashMap<BrickKey, u8>,
    pub solid_count: u64,
}

impl SparseVolume {
    pub fn new(dims: IVec3) -> Self {
        Self {
            dims,
            bricks: FxHashMap::default(),
            uniform: FxHashMap::default(),
            solid_count: 0,
        }
    }

    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims.x || y >= self.dims.y || z >= self.dims.z {
            return 0;
        }
        let key = BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32);
        if let Some(&m) = self.uniform.get(&key) {
            return m;
        }
        if let Some(b) = self.bricks.get(&key) {
            return b.get((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
        }
        0
    }

    pub fn set_uniform(&mut self, key: BrickKey, matter: u8) {
        if matter == 0 {
            self.uniform.remove(&key);
            self.bricks.remove(&key);
            return;
        }
        self.bricks.remove(&key);
        self.uniform.insert(key, matter);
    }

    pub fn insert_brick(&mut self, key: BrickKey, brick: Brick, solid_cells: u32) {
        if solid_cells == 0 {
            return;
        }
        if solid_cells == BRICK_CELLS as u32 {
            if let Some(m) = brick.uniform_material() {
                self.set_uniform(key, m);
                self.solid_count += BRICK_CELLS as u64;
                return;
            }
        }
        self.uniform.remove(&key);
        self.bricks.insert(key, brick);
        self.solid_count += solid_cells as u64;
    }

    /// Deterministic FNV-1a 64-bit hash over all cells in `(z, y, x)` order (for exact oracle parity).
    pub fn fnv1a_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let nx = self.dims.x;
        let ny = self.dims.y;
        let nz = self.dims.z;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    h ^= self.get(x, y, z) as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }
}

/// Encode unit normal to two octahedral bytes in `1..=255` (`0` = no normal),
/// matching `brick-tree.ts:encodeNormal`.
#[inline]
pub fn encode_normal(x: f32, y: f32, z: f32) -> [u8; 2] {
    let l = x.abs() + y.abs() + z.abs();
    if l < 1e-6 {
        return [0, 0];
    }
    let mut u = x / l;
    let mut v = z / l;
    if y < 0.0 {
        let a = (1.0 - v.abs()) * if u < 0.0 { -1.0 } else { 1.0 };
        v = (1.0 - u.abs()) * if v < 0.0 { -1.0 } else { 1.0 };
        u = a;
    }
    let a = (1.0 + ((u * 0.5 + 0.5) * 254.0).round()) as u8;
    let b = (1.0 + ((v * 0.5 + 0.5) * 254.0).round()) as u8;
    [a, b]
}

/// Decode two octahedral bytes back into a unit normal, matching `brick-tree.ts:decodeNormal`.
#[inline]
pub fn decode_normal(a: u8, b: u8) -> [f32; 3] {
    if a == 0 && b == 0 {
        return [0.0, 0.0, 0.0];
    }
    let u = (a as f32 - 1.0) / 127.0 - 1.0;
    let v = (b as f32 - 1.0) / 127.0 - 1.0;
    let y = 1.0 - u.abs() - v.abs();
    let w = (-y).max(0.0);
    let x = u + if u >= 0.0 { -w } else { w };
    let z = v + if v >= 0.0 { -w } else { w };
    let l = (x * x + y * y + z * z).sqrt();
    let inv = if l > 0.0 { 1.0 / l } else { 1.0 };
    [x * inv, y * inv, z * inv]
}

/// RLE-encode a 4096-byte brick as pairs `[matter, run_len - 1]`, matching `volume.ts:encodeBrick`.
pub fn encode_brick_rle(cells: &[u8; BRICK_CELLS], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < BRICK_CELLS {
        let m = cells[i];
        let mut run = 1usize;
        while i + run < BRICK_CELLS && run < 256 && cells[i + run] == m {
            run += 1;
        }
        out.push(m);
        out.push((run - 1) as u8);
        i += run;
    }
}

/// RLE-decode `[matter, run_len - 1]` runs into a 4096-byte brick.
pub fn decode_brick_rle(runs: &[u8], out: &mut [u8; BRICK_CELLS]) {
    let mut at = 0usize;
    let mut i = 0usize;
    while i + 1 < runs.len() && at < BRICK_CELLS {
        let m = runs[i];
        let len = (runs[i + 1] as usize + 1).min(BRICK_CELLS - at);
        out[at..at + len].fill(m);
        at += len;
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_roundtrip() {
        let mut b = Brick::new_zeroed();
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    b.set(x, y, z, if y < 5 { 3 } else if x == z { 7 } else { 0 });
                }
            }
        }
        let mut enc = Vec::new();
        encode_brick_rle(&b.cells, &mut enc);
        let mut dec = [0u8; BRICK_CELLS];
        decode_brick_rle(&enc, &mut dec);
        assert_eq!(*b.cells, dec);
    }

    #[test]
    fn occupancy_mask_tracks_4x4x4_subblocks() {
        let mut b = Brick::new_zeroed();
        assert_eq!(b.occupancy_mask_4x4x4(), 0);
        b.set(0, 0, 0, 1);
        b.set(15, 15, 15, 2);
        b.set(4, 8, 12, 5);
        let expected = (1u64 << 0) | (1u64 << 63) | (1u64 << (1 + 4 * 2 + 16 * 3));
        assert_eq!(b.occupancy_mask_4x4x4(), expected);
    }

    #[test]
    fn octahedral_normal_roundtrip() {
        for v in [
            [0.0_f32, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.57735, 0.57735, 0.57735],
            [-0.4, -0.7, 0.5916],
        ] {
            let [a, b] = encode_normal(v[0], v[1], v[2]);
            let d = decode_normal(a, b);
            let dot = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
            assert!(dot > 0.999, "normal roundtrip dot={dot} for {v:?} -> {d:?}");
        }
    }
}
