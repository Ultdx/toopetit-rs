//! Pooled copy-on-write brick storage and lock-free column revision directories.
//!
//! Replaces both `BrickArena` / `HeldMap` (JS GC pause mitigation) and
//! `SharedBricks` / `ColumnDirectory` (JS `SharedArrayBuffer` worker plumbing)
//! with safe native Rust reference-counted pooling and atomic counters.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::brick::{BRICK_CELLS, BrickKey};

/// Statistics reported by [`BrickSlabPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub allocations: usize,
    pub fresh: usize,
    pub recycled: usize,
    pub live: usize,
    pub cached: usize,
}

struct PoolInner {
    free_list: Mutex<Vec<Box<[u8; BRICK_CELLS]>>>,
    max_cached: usize,
    poison: bool,
    allocations: AtomicUsize,
    fresh: AtomicUsize,
    recycled: AtomicUsize,
    live: AtomicUsize,
}

impl PoolInner {
    fn recycle(&self, mut buf: Box<[u8; BRICK_CELLS]>) {
        self.live.fetch_sub(1, Ordering::Relaxed);
        if self.poison {
            buf.fill(0xee);
        }
        let mut free = self.free_list.lock().unwrap();
        if free.len() < self.max_cached {
            free.push(buf);
        }
    }
}

/// Thread-safe recycling pool for `16³` (`4096`-byte) voxel bricks.
///
/// Returned [`PooledBrick`] handles automatically return their buffer to the pool
/// when the last `Arc` drops, eliminating allocator churn during high-rate streaming
/// and terrain deformation.
#[derive(Clone)]
pub struct BrickSlabPool {
    inner: Arc<PoolInner>,
}

impl std::fmt::Debug for BrickSlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrickSlabPool")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for BrickSlabPool {
    fn default() -> Self {
        Self::new(4096, false)
    }
}

impl BrickSlabPool {
    /// Create a pool caching up to `max_cached` freed bricks (`4096 * max_cached` bytes cap).
    /// When `poison` is true (tests), recycled buffers are filled with `0xee` on drop.
    pub fn new(max_cached: usize, poison: bool) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                free_list: Mutex::new(Vec::with_capacity(max_cached.min(256))),
                max_cached,
                poison,
                allocations: AtomicUsize::new(0),
                fresh: AtomicUsize::new(0),
                recycled: AtomicUsize::new(0),
                live: AtomicUsize::new(0),
            }),
        }
    }

    /// Take a zero-initialized brick from the pool (reusing a freed buffer if available).
    pub fn take_zeroed(&self) -> PooledBrick {
        self.take_filled(0)
    }

    /// Take a brick initialized to `matter` from the pool.
    pub fn take_filled(&self, matter: u8) -> PooledBrick {
        let mut buf = self.take_uninit_raw();
        buf.fill(matter);
        PooledBrick {
            buf: Some(buf),
            pool: Arc::clone(&self.inner),
            revision: 1,
        }
    }

    /// Take a brick copied from `src`.
    pub fn take_copy(&self, src: &[u8; BRICK_CELLS], revision: u32) -> PooledBrick {
        let mut buf = self.take_uninit_raw();
        buf.copy_from_slice(src);
        PooledBrick {
            buf: Some(buf),
            pool: Arc::clone(&self.inner),
            revision,
        }
    }

    /// Take a pooled brick wrapped in `Arc` for zero-copy multi-thread sharing.
    pub fn take_shared(&self, src: &[u8; BRICK_CELLS], revision: u32) -> SharedPooledBrick {
        SharedPooledBrick {
            inner: Arc::new(self.take_copy(src, revision)),
        }
    }

    fn take_uninit_raw(&self) -> Box<[u8; BRICK_CELLS]> {
        self.inner.allocations.fetch_add(1, Ordering::Relaxed);
        self.inner.live.fetch_add(1, Ordering::Relaxed);
        let popped = self.inner.free_list.lock().unwrap().pop();
        match popped {
            Some(buf) => {
                self.inner.recycled.fetch_add(1, Ordering::Relaxed);
                buf
            }
            None => {
                self.inner.fresh.fetch_add(1, Ordering::Relaxed);
                Box::new([0u8; BRICK_CELLS])
            }
        }
    }

    /// Drop excess cached buffers down to `keep`.
    pub fn trim(&self, keep: usize) {
        let mut free = self.inner.free_list.lock().unwrap();
        if free.len() > keep {
            free.truncate(keep);
        }
    }

    pub fn stats(&self) -> PoolStats {
        let cached = self.inner.free_list.lock().unwrap().len();
        PoolStats {
            allocations: self.inner.allocations.load(Ordering::Relaxed),
            fresh: self.inner.fresh.load(Ordering::Relaxed),
            recycled: self.inner.recycled.load(Ordering::Relaxed),
            live: self.inner.live.load(Ordering::Relaxed),
            cached,
        }
    }
}

/// Owned `16³` brick backed by a [`BrickSlabPool`]; returns its buffer on `Drop`.
pub struct PooledBrick {
    buf: Option<Box<[u8; BRICK_CELLS]>>,
    pool: Arc<PoolInner>,
    pub revision: u32,
}

impl PooledBrick {
    #[inline]
    pub fn cells(&self) -> &[u8; BRICK_CELLS] {
        self.buf.as_ref().expect("PooledBrick buffer present")
    }

    #[inline]
    pub fn cells_mut(&mut self) -> &mut [u8; BRICK_CELLS] {
        self.buf.as_mut().expect("PooledBrick buffer present")
    }
}

impl Deref for PooledBrick {
    type Target = [u8; BRICK_CELLS];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.cells()
    }
}

impl DerefMut for PooledBrick {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.cells_mut()
    }
}

impl Drop for PooledBrick {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.recycle(buf);
        }
    }
}

/// Reference-counted copy-on-write handle to a [`PooledBrick`].
///
/// Cloning is a single atomic increment; calling [`make_mut`](Self::make_mut)
/// modifies in place when uniquely owned or clones into a pooled buffer otherwise.
#[derive(Clone)]
pub struct SharedPooledBrick {
    inner: Arc<PooledBrick>,
}

impl SharedPooledBrick {
    #[inline]
    pub fn cells(&self) -> &[u8; BRICK_CELLS] {
        self.inner.cells()
    }

    #[inline]
    pub fn revision(&self) -> u32 {
        self.inner.revision
    }

    /// Copy-on-write mutable access: mutates in place if refcount == 1, else copies into a pooled buffer.
    pub fn make_mut(&mut self, pool: &BrickSlabPool, new_revision: u32) -> &mut [u8; BRICK_CELLS] {
        if Arc::strong_count(&self.inner) != 1 || Arc::weak_count(&self.inner) != 0 {
            let fresh = pool.take_copy(self.inner.cells(), new_revision);
            self.inner = Arc::new(fresh);
        }
        let pb = Arc::get_mut(&mut self.inner).expect("Arc is uniquely owned");
        pb.revision = new_revision;
        pb.cells_mut()
    }
}

impl Deref for SharedPooledBrick {
    type Target = [u8; BRICK_CELLS];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.inner.cells()
    }
}

/// Lock-free per-brick revision & edited-flag table for a `4 × ny × 4` terrain column.
///
/// Mirrors the synchronization role of `shared-bricks.ts:ColumnDirectory` in native Rust:
/// a writer increments the brick counter after mutating a brick, allowing concurrent
/// readers (island searches, imprint tasks) to detect concurrent edits without locks.
pub struct ColumnDirectory {
    ny: usize,
    counters: Box<[AtomicU32]>,
    edited: Box<[AtomicBool]>,
}

impl ColumnDirectory {
    pub fn new(ny: usize) -> Self {
        let len = 16 * ny;
        Self {
            ny,
            counters: (0..len).map(|_| AtomicU32::new(0)).collect(),
            edited: (0..len).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    #[inline]
    pub const fn ny(&self) -> usize {
        self.ny
    }

    /// Index of brick `key` within a `4 × ny × 4` column, matching `shared-bricks.ts:dirIndex`.
    #[inline]
    pub fn index(&self, key: BrickKey) -> Option<usize> {
        let [bx, by, bz] = key.coords();
        if bx >= 4 || bz >= 4 || (by as usize) >= self.ny {
            return None;
        }
        Some((bx as usize) + 4 * (bz as usize) + 16 * (by as usize))
    }

    /// Increment write counter for `key` (release ordering so preceding writes become visible).
    #[inline]
    pub fn bump(&self, key: BrickKey) {
        if let Some(i) = self.index(key) {
            self.counters[i].fetch_add(1, Ordering::Release);
        }
    }

    /// Read write counter for `key` (acquire ordering).
    #[inline]
    pub fn counter(&self, key: BrickKey) -> u32 {
        self.index(key)
            .map(|i| self.counters[i].load(Ordering::Acquire))
            .unwrap_or(0)
    }

    /// Set or clear the edited flag for `key`, bumping its write counter when changed.
    #[inline]
    pub fn set_edited(&self, key: BrickKey, flag: bool) {
        if let Some(i) = self.index(key) {
            let prev = self.edited[i].swap(flag, Ordering::AcqRel);
            if prev != flag {
                self.counters[i].fetch_add(1, Ordering::Release);
            }
        }
    }

    #[inline]
    pub fn is_edited(&self, key: BrickKey) -> bool {
        self.index(key)
            .map(|i| self.edited[i].load(Ordering::Acquire))
            .unwrap_or(false)
    }

    /// Reset all edited flags to match `keys`, bumping counters on any changed entry.
    pub fn set_edited_all(&self, keys: impl IntoIterator<Item = BrickKey>) {
        for i in 0..self.edited.len() {
            if self.edited[i].swap(false, Ordering::AcqRel) {
                self.counters[i].fetch_add(1, Ordering::Release);
            }
        }
        for key in keys {
            self.set_edited(key, true);
        }
    }
}
