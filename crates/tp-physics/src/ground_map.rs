//! Lock-free seqlock-protected 16×16 ground tile map shared between the simulation thread (writer)
//! and an off-thread water runner (reader), matching `src/engine/physics/ground-map.ts` (Phase 29.5).
//!
//! - Writer fills a tile on demand (`ask`) and refreshes columns in place when terrain changes
//!   (`refresh`, never creating new tiles).
//! - Readers attach via [`GroundMap::attach`] and copy whole 256-column tiles (`copy`) or single
//!   columns (`column`) tear-free using per-slot sequence counters (odd while writing, even when
//!   consistent). Missing tiles are recorded in [`GroundMapReader::asked`].
//! - 100% safe Rust (zero `unsafe`) and `wasm32`-compatible.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, RwLock};

use rustc_hash::FxHashMap;

use crate::ordered::OrderedSet;
use crate::shallow::{Ground, TILE_SIDE, TileGround};

/// Source queried by the writer side of [`GroundMap`] to populate or refresh tiles
/// (`ground-map.ts:GroundSource`).
pub trait GroundMapSource {
    fn ground(&mut self, x: i32, z: i32) -> f64;
    fn soak(&mut self, _x: i32, _z: i32) -> f32 {
        0.0
    }
    fn sea(&mut self, _x: i32, _z: i32) -> bool {
        false
    }
    /// Optional bulk tile fill for a full 16×16 tile `(tx, tz)`. Returns `true` if filled in bulk.
    fn fill_tile(
        &mut self,
        _tx: i32,
        _tz: i32,
        _heights: &mut [f64; 256],
        _soaks: Option<&mut [f32; 256]>,
        _seas: Option<&mut [u8; 256]>,
    ) -> bool {
        false
    }
}

/// Adapter letting any [`Ground`] implementation act as a [`GroundMapSource`].
pub struct GroundSourceAdapter<'a, G: Ground + ?Sized>(pub &'a mut G);

impl<G: Ground + ?Sized> GroundMapSource for GroundSourceAdapter<'_, G> {
    #[inline]
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        self.0.ground(x, z)
    }

    #[inline]
    fn soak(&mut self, x: i32, z: i32) -> f32 {
        self.0.soak(x, z) as f32
    }

    #[inline]
    fn sea(&mut self, x: i32, z: i32) -> bool {
        self.0.sea_at(x, z).unwrap_or(false)
    }
}

struct GroundTileSlot {
    /// Seqlock counter: odd while writer updates the slot, even when consistent.
    seq: AtomicU32,
    heights: Box<[AtomicU64; 256]>,
    soaks: Box<[AtomicU32; 256]>,
    seas: Box<[AtomicU8; 256]>,
}

impl GroundTileSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            heights: Box::new(std::array::from_fn(|_| AtomicU64::new(0))),
            soaks: Box::new(std::array::from_fn(|_| AtomicU32::new(0))),
            seas: Box::new(std::array::from_fn(|_| AtomicU8::new(0))),
        }
    }

    fn copy(&self, ground: &mut [f64; 256], mut soak: Option<&mut [f32; 256]>, mut sea: Option<&mut [u8; 256]>) {
        loop {
            let s = self.seq.load(Ordering::Acquire);
            if (s & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            for i in 0..256 {
                ground[i] = f64::from_bits(self.heights[i].load(Ordering::Relaxed));
            }
            if let Some(sk) = soak.as_deref_mut() {
                for i in 0..256 {
                    sk[i] = f32::from_bits(self.soaks[i].load(Ordering::Relaxed));
                }
            }
            if let Some(se) = sea.as_deref_mut() {
                for i in 0..256 {
                    se[i] = self.seas[i].load(Ordering::Relaxed);
                }
            }
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) == s {
                return;
            }
        }
    }

    fn column(&self, i: usize) -> (f64, f32) {
        loop {
            let s = self.seq.load(Ordering::Acquire);
            if (s & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let g = f64::from_bits(self.heights[i].load(Ordering::Relaxed));
            let sk = f32::from_bits(self.soaks[i].load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) == s {
                return (g, sk);
            }
        }
    }

    #[inline]
    fn sea_at(&self, i: usize) -> bool {
        self.seas[i].load(Ordering::Relaxed) == 1
    }
}

struct GroundMapShared {
    holds_soak: bool,
    holds_sea: bool,
    capacity: AtomicUsize,
    size: AtomicUsize,
    grown: AtomicBool,
    table: RwLock<FxHashMap<(i32, i32), usize>>,
    slots: RwLock<Vec<Arc<GroundTileSlot>>>,
}

/// Writer-side shared 16×16 ground tile map (`ground-map.ts:GroundMap`).
pub struct GroundMap {
    shared: Arc<GroundMapShared>,
    /// Writer-local mirrors of slot handles to avoid lock contention during refresh/read.
    local_slots: Vec<Arc<GroundTileSlot>>,
    local_table: FxHashMap<(i32, i32), usize>,
}

/// Reader-side handle attached to a [`GroundMap`] (`GroundMap.attach`).
pub struct GroundMapReader {
    shared: Arc<GroundMapShared>,
    local_slots: Vec<Arc<GroundTileSlot>>,
    /// Tiles requested via [`Self::ask`] that were not yet filled by the writer.
    pub asked: OrderedSet<(i32, i32)>,
}

impl GroundMap {
    /// Create a new shared ground map with initial `capacity` (doubling automatically on growth).
    pub fn new(capacity: usize, holds_soak: bool, holds_sea: bool) -> Self {
        let cap = capacity.max(2);
        Self {
            shared: Arc::new(GroundMapShared {
                holds_soak,
                holds_sea,
                capacity: AtomicUsize::new(cap),
                size: AtomicUsize::new(0),
                grown: AtomicBool::new(false),
                table: RwLock::new(FxHashMap::default()),
                slots: RwLock::new(Vec::with_capacity(cap)),
            }),
            local_slots: Vec::with_capacity(cap),
            local_table: FxHashMap::default(),
        }
    }

    /// Create a reader handle sharing the same underlying atomic tiles (`GroundMap.attach`).
    pub fn attach(&self) -> GroundMapReader {
        GroundMapReader {
            shared: Arc::clone(&self.shared),
            local_slots: Vec::new(),
            asked: OrderedSet::default(),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity.load(Ordering::Acquire)
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.shared.size.load(Ordering::Acquire)
    }

    #[inline]
    pub fn holds_soak(&self) -> bool {
        self.shared.holds_soak
    }

    #[inline]
    pub fn holds_sea(&self) -> bool {
        self.shared.holds_sea
    }

    #[inline]
    pub fn grown(&self) -> bool {
        self.shared.grown.load(Ordering::Acquire)
    }

    pub fn clear_grown(&self) {
        self.shared.grown.store(false, Ordering::Release);
    }

    /// Return the slot index of tile `(tx, tz)`, or `None` if not present.
    #[inline]
    pub fn find(&self, tx: i32, tz: i32) -> Option<usize> {
        self.local_table.get(&(tx, tz)).copied()
    }

    /// Return the slot index of tile `(tx, tz)`, filling it from `source` if missing.
    pub fn ask<S: GroundMapSource + ?Sized>(&mut self, tx: i32, tz: i32, source: &mut S) -> usize {
        if let Some(&slot) = self.local_table.get(&(tx, tz)) {
            return slot;
        }
        let slot_idx = self.local_slots.len();
        let cap = self.shared.capacity.load(Ordering::Relaxed);
        if slot_idx >= cap {
            self.shared.capacity.store(cap * 2, Ordering::Release);
            self.shared.grown.store(true, Ordering::Release);
        }
        let slot = Arc::new(GroundTileSlot::new());
        Self::fill_slot(
            &slot,
            self.shared.holds_soak,
            self.shared.holds_sea,
            tx * 16,
            tx * 16 + 15,
            tz * 16,
            tz * 16 + 15,
            tx,
            tz,
            source,
        );
        self.local_slots.push(Arc::clone(&slot));
        self.local_table.insert((tx, tz), slot_idx);
        {
            let mut slots = self.shared.slots.write().unwrap();
            slots.push(slot);
        }
        {
            let mut table = self.shared.table.write().unwrap();
            table.insert((tx, tz), slot_idx);
        }
        self.shared.size.store(slot_idx + 1, Ordering::Release);
        slot_idx
    }

    /// Re-read columns `[x0..=x1] × [z0..=z1]` in any existing tiles overlapping the box
    /// (`ground-map.ts:refresh`). Never allocates new tiles.
    pub fn refresh<S: GroundMapSource + ?Sized>(
        &mut self,
        x0: i32,
        x1: i32,
        z0: i32,
        z1: i32,
        source: &mut S,
    ) {
        if x0 > x1 || z0 > z1 {
            return;
        }
        let holds_soak = self.shared.holds_soak;
        let holds_sea = self.shared.holds_sea;
        for tz in (z0 >> 4)..=(z1 >> 4) {
            for tx in (x0 >> 4)..=(x1 >> 4) {
                if let Some(&slot_idx) = self.local_table.get(&(tx, tz)) {
                    let slot = &self.local_slots[slot_idx];
                    Self::fill_slot(
                        slot,
                        holds_soak,
                        holds_sea,
                        x0.max(tx * 16),
                        x1.min(tx * 16 + 15),
                        z0.max(tz * 16),
                        z1.min(tz * 16 + 15),
                        tx,
                        tz,
                        source,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_slot<S: GroundMapSource + ?Sized>(
        slot: &GroundTileSlot,
        holds_soak: bool,
        holds_sea: bool,
        x0: i32,
        x1: i32,
        z0: i32,
        z1: i32,
        tx: i32,
        tz: i32,
        source: &mut S,
    ) {
        slot.seq.fetch_add(1, Ordering::AcqRel);
        if x1 - x0 == 15 && z1 - z0 == 15 {
            let mut heights = [0.0f64; 256];
            let mut soaks = [0.0f32; 256];
            let mut seas = [0u8; 256];
            let bulk = source.fill_tile(
                tx,
                tz,
                &mut heights,
                holds_soak.then_some(&mut soaks),
                holds_sea.then_some(&mut seas),
            );
            if bulk {
                for i in 0..256 {
                    slot.heights[i].store(heights[i].to_bits(), Ordering::Relaxed);
                    if holds_soak {
                        slot.soaks[i].store(soaks[i].to_bits(), Ordering::Relaxed);
                    }
                    if holds_sea {
                        slot.seas[i].store(seas[i], Ordering::Relaxed);
                    }
                }
                slot.seq.fetch_add(1, Ordering::Release);
                return;
            }
        }
        for z in z0..=z1 {
            for x in x0..=x1 {
                let i = (x - tx * 16) as usize + 16 * (z - tz * 16) as usize;
                slot.heights[i].store(source.ground(x, z).to_bits(), Ordering::Relaxed);
                if holds_soak {
                    slot.soaks[i].store(source.soak(x, z).to_bits(), Ordering::Relaxed);
                }
                if holds_sea {
                    slot.seas[i].store(if source.sea(x, z) { 1 } else { 0 }, Ordering::Relaxed);
                }
            }
        }
        slot.seq.fetch_add(1, Ordering::Release);
    }

    /// Tear-free copy of all 256 columns in `slot`.
    pub fn copy(
        &self,
        slot: usize,
        ground: &mut [f64; 256],
        soak: Option<&mut [f32; 256]>,
        sea: Option<&mut [u8; 256]>,
    ) {
        self.local_slots[slot].copy(ground, soak, sea);
    }

    /// Tear-free single-column read `(ground, soak)` from `slot`.
    #[inline]
    pub fn column(&self, slot: usize, i: usize) -> (f64, f32) {
        self.local_slots[slot].column(i)
    }

    /// Whether column `i` in `slot` belongs to the sea.
    #[inline]
    pub fn sea_at(&self, slot: usize, i: usize) -> bool {
        self.local_slots[slot].sea_at(i)
    }
}

impl GroundMapReader {
    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity.load(Ordering::Acquire)
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.shared.size.load(Ordering::Acquire)
    }

    #[inline]
    pub fn holds_soak(&self) -> bool {
        self.shared.holds_soak
    }

    #[inline]
    pub fn holds_sea(&self) -> bool {
        self.shared.holds_sea
    }

    /// Return the slot index of tile `(tx, tz)`, or `None` if not yet populated by the writer.
    pub fn find(&self, tx: i32, tz: i32) -> Option<usize> {
        self.shared.table.read().unwrap().get(&(tx, tz)).copied()
    }

    /// Return the slot index of tile `(tx, tz)`, or record `(tx, tz)` in `self.asked` and return `None`.
    pub fn ask(&mut self, tx: i32, tz: i32) -> Option<usize> {
        if let Some(s) = self.find(tx, tz) {
            Some(s)
        } else {
            self.asked.insert((tx, tz));
            None
        }
    }

    fn slot_ref(&mut self, slot: usize) -> &GroundTileSlot {
        if slot >= self.local_slots.len() {
            let guard = self.shared.slots.read().unwrap();
            let start = self.local_slots.len();
            self.local_slots.extend(guard[start..].iter().cloned());
        }
        &self.local_slots[slot]
    }

    /// Tear-free copy of all 256 columns in `slot`.
    pub fn copy(
        &mut self,
        slot: usize,
        ground: &mut [f64; 256],
        soak: Option<&mut [f32; 256]>,
        sea: Option<&mut [u8; 256]>,
    ) {
        self.slot_ref(slot).copy(ground, soak, sea);
    }

    /// Tear-free single-column read `(ground, soak)` from `slot`.
    pub fn column(&mut self, slot: usize, i: usize) -> (f64, f32) {
        self.slot_ref(slot).column(i)
    }

    /// Whether column `i` in `slot` belongs to the sea.
    pub fn sea_at(&mut self, slot: usize, i: usize) -> bool {
        self.slot_ref(slot).sea_at(i)
    }

    /// Drain all missing tiles requested since the last drain.
    pub fn take_asked(&mut self) -> Vec<(i32, i32)> {
        let out: Vec<(i32, i32)> = self.asked.iter().copied().collect();
        self.asked.clear();
        out
    }
}

/// [`Ground`] adapter over a writer [`GroundMap`] + [`GroundMapSource`] (single-thread or prefill
/// use: tiles are populated on demand through the map, matching `shallow.ts` with a writer map).
pub struct GroundMapWriterGround<'a, S: GroundMapSource + ?Sized> {
    pub map: &'a mut GroundMap,
    pub source: &'a mut S,
}

impl<S: GroundMapSource + ?Sized> Ground for GroundMapWriterGround<'_, S> {
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let slot = self.map.ask(tx, tz, self.source);
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.map.column(slot, i).0
    }

    fn soak(&mut self, x: i32, z: i32) -> f64 {
        if !self.map.holds_soak() {
            return 0.0;
        }
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let slot = self.map.ask(tx, tz, self.source);
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.map.column(slot, i).1 as f64
    }

    fn sea_at(&mut self, x: i32, z: i32) -> Option<bool> {
        if !self.map.holds_sea() {
            return None;
        }
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        let slot = self.map.ask(tx, tz, self.source);
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        Some(self.map.sea_at(slot, i))
    }

    fn fill_tile(
        &mut self,
        tx: i32,
        tz: i32,
        ground: &mut [f64; 256],
        soak: Option<&mut [f32; 256]>,
        sea: Option<&mut [u8; 256]>,
    ) -> TileGround {
        let slot = self.map.ask(tx, tz, self.source);
        self.map.copy(slot, ground, soak, sea);
        TileGround::Loaded(slot)
    }

    fn column_from_slot(&mut self, slot: usize, i: usize) -> Option<(f64, f32)> {
        Some(self.map.column(slot, i))
    }

    fn holds_sea(&self) -> bool {
        self.map.holds_sea()
    }
}

/// Wall height returned by an off-thread [`GroundMapReaderGround`] for missing tiles (`water-worker.ts:WALL`).
pub const READER_WALL_CELLS: f64 = 1e6;

/// [`Ground`] adapter over an off-thread [`GroundMapReader`] (`water-worker.ts:source`).
/// Missing tiles record themselves in `reader.asked` and return [`TileGround::Waiting`] / wall height.
pub struct GroundMapReaderGround<'a> {
    pub reader: &'a mut GroundMapReader,
    /// Optional ocean reach filter (`SeaMap::near`), preventing inland sea tile queries.
    pub sea_map: Option<&'a crate::shallow::SeaMap>,
    pub origin_xz: [f64; 2],
    pub cell: f64,
}

impl<'a> GroundMapReaderGround<'a> {
    pub fn new(reader: &'a mut GroundMapReader) -> Self {
        Self {
            reader,
            sea_map: None,
            origin_xz: [0.0, 0.0],
            cell: 0.08,
        }
    }

    fn slot(&mut self, x: i32, z: i32) -> Option<usize> {
        let tx = x.div_euclid(TILE_SIDE);
        let tz = z.div_euclid(TILE_SIDE);
        self.reader.ask(tx, tz)
    }
}

impl Ground for GroundMapReaderGround<'_> {
    fn ground(&mut self, x: i32, z: i32) -> f64 {
        let Some(slot) = self.slot(x, z) else {
            return READER_WALL_CELLS;
        };
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.reader.column(slot, i).0
    }

    fn soak(&mut self, x: i32, z: i32) -> f64 {
        if !self.reader.holds_soak() {
            return 0.0;
        }
        let Some(slot) = self.slot(x, z) else {
            return 0.0;
        };
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        self.reader.column(slot, i).1 as f64
    }

    fn sea_at(&mut self, x: i32, z: i32) -> Option<bool> {
        if !self.reader.holds_sea() {
            return None;
        }
        if let Some(map) = self.sea_map {
            let wx = self.origin_xz[0] + (x as f64 + 0.5) * self.cell;
            let wz = self.origin_xz[1] + (z as f64 + 0.5) * self.cell;
            if !map.near(wx, wz) {
                return Some(false);
            }
        }
        let Some(slot) = self.slot(x, z) else {
            return Some(false);
        };
        let i = (x.rem_euclid(TILE_SIDE) + 16 * z.rem_euclid(TILE_SIDE)) as usize;
        Some(self.reader.sea_at(slot, i))
    }

    fn fill_tile(
        &mut self,
        tx: i32,
        tz: i32,
        ground: &mut [f64; 256],
        soak: Option<&mut [f32; 256]>,
        sea: Option<&mut [u8; 256]>,
    ) -> TileGround {
        if let Some(slot) = self.reader.ask(tx, tz) {
            self.reader.copy(slot, ground, soak, sea);
            TileGround::Loaded(slot)
        } else {
            TileGround::Waiting
        }
    }

    fn column_from_slot(&mut self, slot: usize, i: usize) -> Option<(f64, f32)> {
        Some(self.reader.column(slot, i))
    }

    fn holds_sea(&self) -> bool {
        self.reader.holds_sea()
    }
}
