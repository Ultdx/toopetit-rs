//! Lock-free 16³-cell air block map shared between the simulation thread (writer) and an
//! off-thread water pocket runner (reader), matching `src/engine/physics/air-map.ts` (Phase 29.5).
//!
//! Each `16³` block stores 2 bits per water cell (`0 = unknown`, `1 = matter`, `2 = air`), packed
//! 16 X-cells per `AtomicU32` word (256 words = 1 KB per block). Every word is written whole so
//! cross-thread reads never tear. Missing blocks asked by a reader are recorded in
//! [`AirMapReader::asked`] and act as solid walls until the writer fills them.
//!
//! 100% safe Rust (zero `unsafe`) and `wasm32`-compatible.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use rustc_hash::FxHashMap;

use crate::ordered::OrderedSet;

const MATTER: u32 = 1;
const AIR: u32 = 2;

/// Source queried by the writer side of [`AirMap`] (`air-map.ts:AirSource`).
pub trait AirMapSource {
    /// Whether water cell `(x, y, z)` is air (`Some(true)`), solid matter (`Some(false)`),
    /// or unknown / unloaded column (`None`).
    fn air(&mut self, x: i32, y: i32, z: i32) -> Option<bool>;

    /// Optional bulk fill of box `[x0..=x1] × [y0..=y1] × [z0..=z1]` in `x`-fastest, then `z`,
    /// then `y` order (`0 = unknown`, `1 = matter`, `2 = air`). Returns `true` if filled in bulk.
    #[allow(clippy::too_many_arguments)]
    fn fill_box(
        &mut self,
        _x0: i32,
        _x1: i32,
        _y0: i32,
        _y1: i32,
        _z0: i32,
        _z1: i32,
        _out: &mut [u8],
    ) -> bool {
        false
    }

    /// Notification that block `(bx, by, bz)` was just populated.
    fn filled(&mut self, _bx: i32, _by: i32, _bz: i32) {}
}

struct AirBlockSlot {
    /// 256 words (`(z & 15) + 16 * (y & 15)`), each holding 16 2-bit cells along X.
    cells: Box<[AtomicU32; 256]>,
}

impl AirBlockSlot {
    fn new() -> Self {
        Self {
            cells: Box::new(std::array::from_fn(|_| AtomicU32::new(0))),
        }
    }

    #[inline]
    fn cell(&self, lx: usize, ly: usize, lz: usize) -> Option<bool> {
        let word = self.cells[lz + 16 * ly].load(Ordering::Acquire);
        let v = (word >> (lx * 2)) & 3;
        match v {
            0 => None,
            AIR => Some(true),
            _ => Some(false),
        }
    }
}

struct AirMapShared {
    capacity: AtomicUsize,
    size: AtomicUsize,
    grown: AtomicBool,
    table: RwLock<FxHashMap<(i32, i32, i32), usize>>,
    slots: RwLock<Vec<Arc<AirBlockSlot>>>,
}

/// Writer-side shared 16³ air block map (`air-map.ts:AirMap`).
pub struct AirMap {
    shared: Arc<AirMapShared>,
    local_slots: Vec<Arc<AirBlockSlot>>,
    local_table: FxHashMap<(i32, i32, i32), usize>,
    /// Per `(bx, bz)` column stack of `(by, slot)` for fast box refreshes.
    stacks: FxHashMap<(i32, i32), Vec<(i32, usize)>>,
    last: Option<(i32, i32, i32, usize)>,
    scratch: Vec<u8>,
}

/// Reader-side handle attached to an [`AirMap`] (`AirMap.attach`).
pub struct AirMapReader {
    shared: Arc<AirMapShared>,
    local_slots: Vec<Arc<AirBlockSlot>>,
    last: Option<(i32, i32, i32, usize)>,
    /// Missing blocks `(bx, by, bz)` requested via [`Self::air`] / [`Self::ask`].
    pub asked: OrderedSet<(i32, i32, i32)>,
}

impl AirMap {
    /// Create a new shared air map with initial `capacity` (doubling automatically on growth).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(2);
        Self {
            shared: Arc::new(AirMapShared {
                capacity: AtomicUsize::new(cap),
                size: AtomicUsize::new(0),
                grown: AtomicBool::new(false),
                table: RwLock::new(FxHashMap::default()),
                slots: RwLock::new(Vec::with_capacity(cap)),
            }),
            local_slots: Vec::with_capacity(cap),
            local_table: FxHashMap::default(),
            stacks: FxHashMap::default(),
            last: None,
            scratch: vec![0u8; 4096],
        }
    }

    /// Create a reader handle sharing the same underlying atomic blocks (`AirMap.attach`).
    pub fn attach(&self) -> AirMapReader {
        AirMapReader {
            shared: Arc::clone(&self.shared),
            local_slots: Vec::new(),
            last: None,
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
    pub fn grown(&self) -> bool {
        self.shared.grown.load(Ordering::Acquire)
    }

    pub fn clear_grown(&self) {
        self.shared.grown.store(false, Ordering::Release);
    }

    /// Return the slot index of block `(bx, by, bz)`, or `None` if not populated.
    #[inline]
    pub fn find(&self, bx: i32, by: i32, bz: i32) -> Option<usize> {
        self.local_table.get(&(bx, by, bz)).copied()
    }

    /// Query cell `(x, y, z)` on the writer side, populating its block on demand from `source`.
    pub fn air<S: AirMapSource + ?Sized>(&mut self, x: i32, y: i32, z: i32, source: &mut S) -> Option<bool> {
        let (bx, by, bz) = (x >> 4, y >> 4, z >> 4);
        let slot = match self.last {
            Some((lx, ly, lz, s)) if lx == bx && ly == by && lz == bz => s,
            _ => {
                let s = self.ask(bx, by, bz, source);
                self.last = Some((bx, by, bz, s));
                s
            }
        };
        self.local_slots[slot].cell((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)
    }

    /// Return the slot index of block `(bx, by, bz)`, filling it from `source` if missing.
    pub fn ask<S: AirMapSource + ?Sized>(&mut self, bx: i32, by: i32, bz: i32, source: &mut S) -> usize {
        if let Some(&slot) = self.local_table.get(&(bx, by, bz)) {
            return slot;
        }
        let slot_idx = self.local_slots.len();
        let cap = self.shared.capacity.load(Ordering::Relaxed);
        if slot_idx >= cap {
            self.shared.capacity.store(cap * 2, Ordering::Release);
            self.shared.grown.store(true, Ordering::Release);
        }
        let slot = Arc::new(AirBlockSlot::new());
        Self::write_block(
            &slot,
            &mut self.scratch,
            bx * 16,
            bx * 16 + 15,
            by * 16,
            by * 16 + 15,
            bz * 16,
            bz * 16 + 15,
            bx,
            by,
            bz,
            source,
        );
        self.local_slots.push(Arc::clone(&slot));
        self.local_table.insert((bx, by, bz), slot_idx);
        self.stacks.entry((bx, bz)).or_default().push((by, slot_idx));
        {
            let mut slots = self.shared.slots.write().unwrap();
            slots.push(slot);
        }
        {
            let mut table = self.shared.table.write().unwrap();
            table.insert((bx, by, bz), slot_idx);
        }
        self.shared.size.store(slot_idx + 1, Ordering::Release);
        source.filled(bx, by, bz);
        slot_idx
    }

    /// Re-read cells `[x0..=x1] × [y0..=y1] × [z0..=z1]` in any existing overlapping blocks
    /// (`air-map.ts:refresh`). Never allocates new blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh<S: AirMapSource + ?Sized>(
        &mut self,
        x0: i32,
        x1: i32,
        y0: i32,
        y1: i32,
        z0: i32,
        z1: i32,
        source: &mut S,
    ) {
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        for bz in (z0 >> 4)..=(z1 >> 4) {
            for bx in (x0 >> 4)..=(x1 >> 4) {
                let Some(stack) = self.stacks.get(&(bx, bz)) else {
                    continue;
                };
                for &(by, slot_idx) in stack {
                    if by * 16 > y1 || by * 16 + 15 < y0 {
                        continue;
                    }
                    let slot = &self.local_slots[slot_idx];
                    Self::write_block(
                        slot,
                        &mut self.scratch,
                        x0.max(bx * 16),
                        x1.min(bx * 16 + 15),
                        y0.max(by * 16),
                        y1.min(by * 16 + 15),
                        z0.max(bz * 16),
                        z1.min(bz * 16 + 15),
                        bx,
                        by,
                        bz,
                        source,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_block<S: AirMapSource + ?Sized>(
        slot: &AirBlockSlot,
        scratch: &mut [u8],
        x0: i32,
        x1: i32,
        y0: i32,
        y1: i32,
        z0: i32,
        z1: i32,
        bx: i32,
        by: i32,
        bz: i32,
        source: &mut S,
    ) {
        let use_box = source.fill_box(x0, x1, y0, y1, z0, z1, scratch);
        let mut idx = 0usize;
        for y in y0..=y1 {
            for z in z0..=z1 {
                let w = (z - bz * 16) as usize + 16 * (y - by * 16) as usize;
                let mut word = slot.cells[w].load(Ordering::Relaxed);
                for x in x0..=x1 {
                    let shift = ((x - bx * 16) as u32) * 2;
                    let v = if use_box {
                        (scratch[idx] as u32) & 3
                    } else {
                        match source.air(x, y, z) {
                            None => 0,
                            Some(true) => AIR,
                            Some(false) => MATTER,
                        }
                    };
                    word = (word & !(3u32 << shift)) | (v << shift);
                    idx += 1;
                }
                slot.cells[w].store(word, Ordering::Release);
            }
        }
    }
}

impl AirMapReader {
    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity.load(Ordering::Acquire)
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.shared.size.load(Ordering::Acquire)
    }

    /// Return the slot index of block `(bx, by, bz)`, or `None` if not populated by the writer.
    pub fn find(&self, bx: i32, by: i32, bz: i32) -> Option<usize> {
        self.shared.table.read().unwrap().get(&(bx, by, bz)).copied()
    }

    /// Return the slot index of block `(bx, by, bz)`, or record it in `self.asked` and return `None`.
    pub fn ask(&mut self, bx: i32, by: i32, bz: i32) -> Option<usize> {
        if let Some(s) = self.find(bx, by, bz) {
            Some(s)
        } else {
            self.asked.insert((bx, by, bz));
            None
        }
    }

    /// Query cell `(x, y, z)` from the shared air map (`air-map.ts:air`).
    /// Returns `None` if the cell is unknown or its block is not yet populated (recording the block
    /// in `self.asked`).
    pub fn air(&mut self, x: i32, y: i32, z: i32) -> Option<bool> {
        let (bx, by, bz) = (x >> 4, y >> 4, z >> 4);
        let slot = match self.last {
            Some((lx, ly, lz, s)) if lx == bx && ly == by && lz == bz => s,
            _ => {
                let s = self.ask(bx, by, bz)?;
                self.last = Some((bx, by, bz, s));
                s
            }
        };
        if slot >= self.local_slots.len() {
            let guard = self.shared.slots.read().unwrap();
            let start = self.local_slots.len();
            self.local_slots.extend(guard[start..].iter().cloned());
        }
        self.local_slots[slot].cell((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)
    }

    /// Drain all missing blocks requested since the last drain.
    pub fn take_asked(&mut self) -> Vec<(i32, i32, i32)> {
        let out: Vec<(i32, i32, i32)> = self.asked.iter().copied().collect();
        self.asked.clear();
        out
    }
}
