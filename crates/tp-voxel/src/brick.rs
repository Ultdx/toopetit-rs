//! Fundamental `16³` voxel brick types, keys, occupancy masks, and `CellList`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tp_math::IVec3;

/// Voxel edge length in metres (1 cm).
pub const VOXEL: f64 = 0.01;
/// Single-precision voxel edge length in metres (1 cm).
pub const VOXEL_F32: f32 = 0.01;
/// Cells along each axis of a brick (`16`).
pub const BRICK: usize = 16;
/// Total cells in a brick (`16³ = 4096`).
pub const BRICK_CELLS: usize = BRICK * BRICK * BRICK;
/// Cells along each axis of a physics/persistence chunk (`64`).
pub const CHUNK: usize = 64;

/// Numeric key for a `16³` brick (10 bits per axis: `0..1024` per axis).
/// Bit layout: `bx | (by << 10) | (bz << 20)`, matching `volume.ts:brickKey`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct BrickKey(pub u32);

impl BrickKey {
    #[inline]
    pub const fn new(bx: u32, by: u32, bz: u32) -> Self {
        Self((bx & 1023) | ((by & 1023) << 10) | ((bz & 1023) << 20))
    }

    #[inline]
    pub const fn from_voxel(x: i32, y: i32, z: i32) -> Self {
        Self::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32)
    }

    #[inline]
    pub const fn coords(self) -> [u32; 3] {
        [self.0 & 1023, (self.0 >> 10) & 1023, self.0 >> 20]
    }

    #[inline]
    pub const fn bx(self) -> u32 {
        self.0 & 1023
    }

    #[inline]
    pub const fn by(self) -> u32 {
        (self.0 >> 10) & 1023
    }

    #[inline]
    pub const fn bz(self) -> u32 {
        self.0 >> 20
    }

    /// 64³ chunk key containing this 16³ brick.
    #[inline]
    pub const fn chunk_key(self) -> ChunkKey {
        ChunkKey::new(self.bx() >> 2, self.by() >> 2, self.bz() >> 2)
    }
}

/// Numeric key for a `64³` collision/persistence chunk (10 bits per axis).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct ChunkKey(pub u32);

impl ChunkKey {
    #[inline]
    pub const fn new(cx: u32, cy: u32, cz: u32) -> Self {
        Self((cx & 1023) | ((cy & 1023) << 10) | ((cz & 1023) << 20))
    }

    #[inline]
    pub const fn from_voxel(x: i32, y: i32, z: i32) -> Self {
        Self::new((x >> 6) as u32, (y >> 6) as u32, (z >> 6) as u32)
    }

    #[inline]
    pub const fn coords(self) -> [u32; 3] {
        [self.0 & 1023, (self.0 >> 10) & 1023, self.0 >> 20]
    }
}

/// A brick's cells, shared by every copy of its volume until one of them writes there: a volume read elsewhere (by the picture, a search beside the steps, a save) and
/// written here copies the bricks written alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cells(Arc<[u8; BRICK_CELLS]>);

impl Cells {
    /// Whether both are the same cells in memory, neither written since one was copied from the other.
    #[inline]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// A copy of one's own.
    #[inline]
    pub fn to_box(&self) -> Box<[u8; BRICK_CELLS]> {
        Box::new(*self.0)
    }
}

impl std::ops::Deref for Cells {
    type Target = [u8; BRICK_CELLS];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Cells {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

impl From<Box<[u8; BRICK_CELLS]>> for Cells {
    #[inline]
    fn from(cells: Box<[u8; BRICK_CELLS]>) -> Self {
        Self(Arc::from(cells))
    }
}

impl From<[u8; BRICK_CELLS]> for Cells {
    #[inline]
    fn from(cells: [u8; BRICK_CELLS]) -> Self {
        Self(Arc::new(cells))
    }
}

/// Dense `16³` cell array (`x + 16 * y + 256 * z`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Brick {
    pub cells: Cells,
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
            cells: [0u8; BRICK_CELLS].into(),
            revision: 1,
        }
    }

    #[inline]
    pub fn new_filled(matter: u8) -> Self {
        Self {
            cells: [matter; BRICK_CELLS].into(),
            revision: 1,
        }
    }

    #[inline]
    pub fn from_box(cells: impl Into<Cells>) -> Self {
        Self { cells: cells.into(), revision: 1 }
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

    #[inline]
    pub fn as_slice(&self) -> &[u8; BRICK_CELLS] {
        &self.cells
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8; BRICK_CELLS] {
        &mut self.cells
    }

    /// 64-bit occupancy mask of the `4×4×4` sub-blocks (each bit = one `4³` sub-block).
    /// Bit layout: `sx + 4 * sy + 16 * sz`, matching `brick-tree.ts:subblockMask`.
    #[inline]
    pub fn occupancy_mask_4x4x4(&self) -> u64 {
        subblock_mask_u64(&self.cells)
    }

    /// Count non-air voxels in this brick.
    #[inline]
    pub fn count_solid(&self) -> u32 {
        count_solid_cells(&self.cells)
    }

    /// Returns `Some(m)` if all 4096 cells share the same material `m` (including `0` for empty).
    #[inline]
    pub fn uniform_material(&self) -> Option<u8> {
        uniform_material_of(&self.cells)
    }
}

/// 64-bit sub-block occupancy mask for any `16³` brick slice, matching `brick-tree.ts:subblockMask`.
/// Each bit `sx + 4 * sy + 16 * sz` is set iff the corresponding `4³` sub-block contains any non-zero cell.
#[inline]
pub fn subblock_mask_u64(cells: &[u8; BRICK_CELLS]) -> u64 {
    // (the four rows of four layers that share their sub-blocks gathered first, then looked at once: cell by cell, a brick took as long to read as to send)
    let mut mask = 0u64;
    for (z, layers) in cells.as_chunks::<1024>().0.iter().enumerate() {
        let mut any = [0u128; 4];
        for (row, bytes) in layers.as_chunks::<16>().0.iter().enumerate() {
            any[(row >> 2) & 3] |= u128::from_le_bytes(*bytes);
        }
        for (y, any) in any.into_iter().enumerate() {
            for x in 0..4 {
                mask |= u64::from((any >> (32 * x)) as u32 != 0) << (x + 4 * y + 16 * z);
            }
        }
    }
    mask
}

/// Sub-block occupancy mask as `[lo, hi]` 32-bit words (GPU storage buffer layout).
#[inline]
pub fn subblock_mask(cells: &[u8; BRICK_CELLS]) -> [u32; 2] {
    let m = subblock_mask_u64(cells);
    [m as u32, (m >> 32) as u32]
}

/// Sub-blocks whose `3×3×3` sub-block neighbourhood (clamped to the brick) is entirely empty.
/// Rays in a clear sub-block skip the full `3×3×3` region in one step.
/// Matches `brick-tree.ts:clearAround`.
#[inline]
pub fn clear_around_u64(occ: u64) -> u64 {
    let mut dilated = [0u8; 64];
    for (i, d) in dilated.iter_mut().enumerate() {
        *d = ((occ >> i) & 1) as u8;
    }
    let mut spread = [0u8; 64];
    for (axis, step) in [(0usize, 1usize), (1, 4), (2, 16)] {
        let _ = axis;
        for i in 0..64 {
            let c = (i / step) & 3;
            let mut v = dilated[i];
            if c > 0 {
                v |= dilated[i - step];
            }
            if c < 3 {
                v |= dilated[i + step];
            }
            spread[i] = v;
        }
        dilated = spread;
    }
    let mut out = 0u64;
    for (i, &d) in dilated.iter().enumerate() {
        if d == 0 {
            out |= 1u64 << i;
        }
    }
    out
}

/// `[lo, hi]` 32-bit word form of [`clear_around_u64`], matching `brick-tree.ts:clearAround`.
#[inline]
pub fn clear_around(lo: u32, hi: u32) -> [u32; 2] {
    let m = clear_around_u64((lo as u64) | ((hi as u64) << 32));
    [m as u32, (m >> 32) as u32]
}

/// Count non-air cells in a `16³` slice.
#[inline]
pub fn count_solid_cells(cells: &[u8; BRICK_CELLS]) -> u32 {
    let mut n = 0u32;
    for &m in cells.iter() {
        n += (m != 0) as u32;
    }
    n
}

/// Returns `Some(m)` if every cell in `cells` equals `m`.
#[inline]
pub fn uniform_material_of(cells: &[u8; BRICK_CELLS]) -> Option<u8> {
    let first = cells[0];
    if cells.iter().all(|&v| v == first) {
        Some(first)
    } else {
        None
    }
}

/// Shared immutable brick handle for zero-copy simulation → render and parallel reads.
#[derive(Clone, Debug)]
pub struct SharedBrick {
    pub cells: Arc<[u8; BRICK_CELLS]>,
    pub revision: u32,
}

impl SharedBrick {
    pub fn from_brick(b: Brick) -> Self {
        Self {
            cells: b.cells.0,
            revision: b.revision,
        }
    }

    pub fn new_zeroed(revision: u32) -> Self {
        Self {
            cells: Arc::from(Box::new([0u8; BRICK_CELLS])),
            revision,
        }
    }

    pub fn new_filled(matter: u8, revision: u32) -> Self {
        Self {
            cells: Arc::from(Box::new([matter; BRICK_CELLS])),
            revision,
        }
    }

    /// Copy-on-write mutable access: clones only if another thread holds a reference.
    #[inline]
    pub fn make_mut(&mut self, new_revision: u32) -> &mut [u8; BRICK_CELLS] {
        self.revision = new_revision;
        Arc::make_mut(&mut self.cells)
    }
}

/// Lock-free monotonic revision counter for dirty brick tracking across threads.
#[derive(Default, Debug)]
pub struct RevisionClock {
    next: AtomicU32,
}

impl RevisionClock {
    #[inline]
    pub const fn new(start: u32) -> Self {
        Self {
            next: AtomicU32::new(start),
        }
    }

    #[inline]
    pub fn bump(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    #[inline]
    pub fn current(&self) -> u32 {
        self.next.load(Ordering::Relaxed)
    }
}

/// Growable flat list of voxel coordinates (island search seeds), matching `volume.ts:CellList`.
#[derive(Clone, Debug, Default)]
pub struct CellList {
    pub coords: Vec<IVec3>,
}

impl CellList {
    pub fn new() -> Self {
        Self { coords: Vec::new() }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            coords: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn push(&mut self, x: i32, y: i32, z: i32) {
        self.coords.push(IVec3::new(x, y, z));
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.coords.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.coords.clear();
    }

    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.coords.truncate(len);
    }

    /// Translate every coordinate by `(dx, dy, dz)` (when an object's voxel origin shifts).
    pub fn shift(&mut self, delta: IVec3) {
        for p in &mut self.coords {
            *p += delta;
        }
    }

    /// Inclusive min and exclusive max corner `[lo, hi)`, or `None` when empty.
    pub fn bounds(&self) -> Option<(IVec3, IVec3)> {
        let mut iter = self.coords.iter();
        let first = *iter.next()?;
        let mut lo = first;
        let mut hi = first;
        for &p in iter {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some((lo, hi + IVec3::ONE))
    }
}
