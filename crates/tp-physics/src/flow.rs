//! 3D cell-based water layer (`src/engine/physics/flow.ts`, phase 18): `FlowLayer`.
//!
//! Cells of side `cell` metres (0.08 m by default) stored in sparse `16³` blocks kept only where
//! there is water or cached solidity. Updated in rounds over active cells under a deterministic
//! cell-count budget (never milliseconds).
//!
//! Two modes matching the oracle bit-for-bit:
//! - [`FlowMode::Volume`] (18c): conservative cellular automaton in `f64` (`FULL = 1`, `SQUEEZE = 0.02`,
//!   `LEAST = 1e-4`, `MOST = 1`), moving water down, evening with the 4 horizontal neighbours, and
//!   pushing excess up under pressure; lakes laid at rest via [`FlowLayer::rest`] cost nothing.
//! - [`FlowMode::Source`] (18b): discrete 1..8 levels; sources never drain; falling water (`FALLING`)
//!   spreads sideways only once laid over solid matter or full water at rest.

use tp_math::js_round;

use crate::ordered::{OrderedMap, OrderedSet};

/// Cell flag bits matching `flow.ts:14-17`.
pub const FLOW_SOURCE: u8 = 1;
pub const FLOW_KNOWN: u8 = 2;
pub const FLOW_SOLID: u8 = 4;
pub const FLOW_FALLING: u8 = 8;

/// Volume model constants matching `flow.ts:20-23`.
pub const FLOW_FULL: f64 = 1.0;
pub const FLOW_SQUEEZE: f64 = 0.02;
pub const FLOW_LEAST: f64 = 1e-4;
pub const FLOW_MOST: f64 = 1.0;

/// Source model full cell level (`flow.ts:25`).
pub const FLOW_LEVELS: i32 = 8;

/// Flow simulation model (`flow.ts:FlowMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlowMode {
    #[default]
    Volume,
    Source,
}

/// One `16³` sparse block of water amounts (f64) and cell flags (u8).
#[derive(Clone)]
pub struct FlowBlock {
    pub amount: [f64; 4096],
    pub flags: [u8; 4096],
    pub wet: u32,
}

impl Default for FlowBlock {
    fn default() -> Self {
        Self {
            amount: [0.0; 4096],
            flags: [0; 4096],
            wet: 0,
        }
    }
}

/// Cumulative statistics matching `FlowLayer.stats`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlowStats {
    /// Total water in cell units (`m³ = amount * cell³`).
    pub amount: f64,
    /// Water dried below `FLOW_LEAST` in the volume model.
    pub lost: f64,
    pub rounds: u64,
    pub updated: u64,
    pub changed: u64,
}

#[inline]
pub const fn flow_block_key(bx: i32, by: i32, bz: i32) -> i64 {
    ((bx as i64 + 2048) * 4096 + (by as i64 + 2048)) * 4096 + (bz as i64 + 2048)
}

#[inline]
pub const fn flow_block_coords(k: i64) -> (i32, i32, i32) {
    let bz = (k & 0xFFF) as i32 - 2048;
    let r = k >> 12;
    let by = (r & 0xFFF) as i32 - 2048;
    let bx = (r >> 12) as i32 - 2048;
    (bx, by, bz)
}

#[inline]
pub const fn flow_cell_key(x: i32, y: i32, z: i32) -> i64 {
    ((x as i64 + 32768) * 65536 + (y as i64 + 32768)) * 65536 + (z as i64 + 32768)
}

#[inline]
pub const fn flow_cell_coords(k: i64) -> (i32, i32, i32) {
    let z = (k & 0xFFFF) as i32 - 32768;
    let r = k >> 16;
    let y = (r & 0xFFFF) as i32 - 32768;
    let x = (r >> 16) as i32 - 32768;
    (x, y, z)
}

#[inline]
const fn cell_index(x: i32, y: i32, z: i32) -> usize {
    ((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize
}

/// Equilibrium water in the lower cell of a vertical pair holding `total` between them (`flow.ts:stable`).
#[inline]
pub fn flow_stable(total: f64) -> f64 {
    if total <= FLOW_FULL {
        FLOW_FULL
    } else if total < 2.0 * FLOW_FULL + FLOW_SQUEEZE {
        (FLOW_FULL * FLOW_FULL + total * FLOW_SQUEEZE) / (FLOW_FULL + FLOW_SQUEEZE)
    } else {
        (total + FLOW_SQUEEZE) / 2.0
    }
}

/// 3D sparse cell water layer (`src/engine/physics/flow.ts:FlowLayer`).
#[derive(Clone)]
pub struct FlowLayer {
    pub mode: FlowMode,
    pub cell: f64,
    pub blocks: OrderedMap<i64, Box<FlowBlock>>,
    pub active: OrderedSet<i64>,
    pub stats: FlowStats,
}

impl Default for FlowLayer {
    fn default() -> Self {
        Self::new(FlowMode::Volume, 0.08)
    }
}

impl FlowLayer {
    pub fn new(mode: FlowMode, cell: f64) -> Self {
        Self {
            mode,
            cell,
            blocks: OrderedMap::default(),
            active: OrderedSet::default(),
            stats: FlowStats::default(),
        }
    }

    /// Equilibrium water held by a cell `depth` cells below the surface of still water (`FlowLayer.rest`).
    #[inline]
    pub fn rest(depth: i32) -> f64 {
        FLOW_FULL + (depth as f64) * FLOW_SQUEEZE
    }

    #[inline]
    fn block_ref(&self, x: i32, y: i32, z: i32) -> Option<&FlowBlock> {
        let k = flow_block_key(x >> 4, y >> 4, z >> 4);
        self.blocks.get(&k).map(|b| b.as_ref())
    }

    #[inline]
    fn block_mut(&mut self, x: i32, y: i32, z: i32) -> &mut FlowBlock {
        let k = flow_block_key(x >> 4, y >> 4, z >> 4);
        self.blocks.get_or_insert_with(k, || Box::new(FlowBlock::default())).as_mut()
    }

    /// Water in cell `(x, y, z)`: 0..1 (slightly more under pressure; `level / 8` in source mode).
    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> f64 {
        match self.block_ref(x, y, z) {
            Some(b) => b.amount[cell_index(x, y, z)],
            None => 0.0,
        }
    }

    /// Whether cell `(x, y, z)` is solid matter (cached in block flags until [`Self::forget`]).
    #[inline]
    pub fn solid<F>(&mut self, x: i32, y: i32, z: i32, solid_at: &mut F) -> bool
    where
        F: FnMut(i32, i32, i32) -> bool + ?Sized,
    {
        let i = cell_index(x, y, z);
        let b = self.block_mut(x, y, z);
        let f = b.flags[i];
        if (f & FLOW_KNOWN) != 0 {
            return (f & FLOW_SOLID) != 0;
        }
        let s = solid_at(x, y, z);
        b.flags[i] = f | FLOW_KNOWN | if s { FLOW_SOLID } else { 0 };
        s
    }

    /// Whether cell `(x, y, z)` is a permanent source in source mode.
    #[inline]
    pub fn is_source(&self, x: i32, y: i32, z: i32) -> bool {
        match self.block_ref(x, y, z) {
            Some(b) => (b.flags[cell_index(x, y, z)] & FLOW_SOURCE) != 0,
            None => false,
        }
    }

    #[inline]
    fn put(&mut self, x: i32, y: i32, z: i32, v: f64) {
        let i = cell_index(x, y, z);
        let b = self.block_mut(x, y, z);
        let old = b.amount[i];
        if old == v {
            return;
        }
        b.amount[i] = v;
        let dwet = (v > 0.0) as i32 - (old > 0.0) as i32;
        b.wet = (b.wet as i32 + dwet) as u32;
        self.stats.amount += v - old;
    }

    /// Set water in cell `(x, y, z)` (`source`: never-draining source in source mode) and wake it + its 6 neighbours.
    pub fn set(&mut self, x: i32, y: i32, z: i32, v: f64, source: bool) {
        let i = cell_index(x, y, z);
        {
            let b = self.block_mut(x, y, z);
            if source {
                b.flags[i] |= FLOW_SOURCE;
            } else {
                b.flags[i] &= !FLOW_SOURCE;
            }
        }
        self.put(x, y, z, v);
        self.wake(x, y, z);
    }

    /// Lay water at rest (e.g. a lake constructed by a scene): wakes nothing (`FlowLayer.place`).
    pub fn place(&mut self, x: i32, y: i32, z: i32, v: f64, source: bool) {
        if source {
            let i = cell_index(x, y, z);
            self.block_mut(x, y, z).flags[i] |= FLOW_SOURCE;
        }
        self.put(x, y, z, v);
    }

    /// Invalidate cached solidity at `(x, y, z)` after an edit and wake it + its 6 neighbours (`FlowLayer.forget`).
    pub fn forget(&mut self, x: i32, y: i32, z: i32) {
        let i = cell_index(x, y, z);
        self.block_mut(x, y, z).flags[i] &= !(FLOW_KNOWN | FLOW_SOLID);
        self.wake(x, y, z);
    }

    /// Wake cell `(x, y, z)` and its 6 face neighbours in exact oracle order (`FlowLayer.wake`).
    #[inline]
    pub fn wake(&mut self, x: i32, y: i32, z: i32) {
        self.active.insert(flow_cell_key(x, y, z));
        self.active.insert(flow_cell_key(x + 1, y, z));
        self.active.insert(flow_cell_key(x - 1, y, z));
        self.active.insert(flow_cell_key(x, y + 1, z));
        self.active.insert(flow_cell_key(x, y - 1, z));
        self.active.insert(flow_cell_key(x, y, z + 1));
        self.active.insert(flow_cell_key(x, y, z - 1));
    }

    /// Advance one deterministic round over the cells active at the start of the round, updating
    /// at most `budget` cells (`usize::MAX` for unbounded); remaining active cells are preserved
    /// in order for the next round. Returns the number of cells updated.
    pub fn step<F>(&mut self, budget: usize, solid_at: &mut F) -> usize
    where
        F: FnMut(i32, i32, i32) -> bool + ?Sized,
    {
        let list = self.active.to_vec();
        self.active.clear();
        let mut n = 0usize;
        for k in list {
            if n >= budget {
                self.active.insert(k);
                continue;
            }
            n += 1;
            let (x, y, z) = flow_cell_coords(k);
            let changed = match self.mode {
                FlowMode::Volume => self.flow_volume(x, y, z, solid_at),
                FlowMode::Source => self.flow_source(x, y, z, solid_at),
            };
            if changed {
                self.stats.changed += 1;
            }
        }
        self.stats.rounds += 1;
        self.stats.updated += n as u64;
        n
    }

    #[inline]
    fn move_water(&mut self, x: i32, y: i32, z: i32, u: i32, v: i32, w: i32, q: f64) {
        let cur = self.get(x, y, z);
        self.put(x, y, z, cur - q);
        let dst = self.get(u, v, w);
        self.put(u, v, w, dst + q);
        self.wake(u, v, w);
    }

    fn flow_volume<F>(&mut self, x: i32, y: i32, z: i32, solid_at: &mut F) -> bool
    where
        F: FnMut(i32, i32, i32) -> bool + ?Sized,
    {
        let mut m = self.get(x, y, z);
        if m <= 0.0 || self.solid(x, y, z, solid_at) {
            return false;
        }
        if m < FLOW_LEAST {
            self.stats.lost += m;
            self.put(x, y, z, 0.0);
            return true;
        }
        let start = m;
        // Down as far as it fits.
        if !self.solid(x, y - 1, z, solid_at) {
            let below = self.get(x, y - 1, z);
            let q = m.min(FLOW_MOST).min((flow_stable(m + below) - below).max(0.0));
            if q > FLOW_LEAST {
                self.move_water(x, y, z, x, y - 1, z, q);
                m -= q;
            }
        }
        // Evened with the 4 horizontal neighbours holding less.
        if m > FLOW_LEAST {
            for d in 0..4 {
                let u = match d {
                    0 => x + 1,
                    1 => x - 1,
                    _ => x,
                };
                let w = match d {
                    2 => z + 1,
                    3 => z - 1,
                    _ => z,
                };
                if self.solid(u, y, w, solid_at) {
                    continue;
                }
                let q = m.min((m - self.get(u, y, w)) / 4.0);
                if q > FLOW_LEAST {
                    self.move_water(x, y, z, u, y, w, q);
                    m -= q;
                }
            }
        }
        // Pressure: excess beyond equilibrium goes up.
        if m > FLOW_LEAST && !self.solid(x, y + 1, z, solid_at) {
            let above = self.get(x, y + 1, z);
            let q = m.min(FLOW_MOST).min(m - flow_stable(m + above));
            if q > FLOW_LEAST {
                self.move_water(x, y, z, x, y + 1, z, q);
                m -= q;
            }
        }
        if m != start {
            self.wake(x, y, z);
            true
        } else {
            false
        }
    }

    #[inline]
    fn level(&self, x: i32, y: i32, z: i32) -> i32 {
        js_round(self.get(x, y, z) * (FLOW_LEVELS as f64)) as i32
    }

    #[inline]
    fn falling(&self, x: i32, y: i32, z: i32) -> bool {
        match self.block_ref(x, y, z) {
            Some(b) => (b.flags[cell_index(x, y, z)] & FLOW_FALLING) != 0,
            None => false,
        }
    }

    fn flow_source<F>(&mut self, x: i32, y: i32, z: i32, solid_at: &mut F) -> bool
    where
        F: FnMut(i32, i32, i32) -> bool + ?Sized,
    {
        let old = self.level(x, y, z);
        let was = self.falling(x, y, z);
        let mut l = 0i32;
        let mut fall = false;
        if self.solid(x, y, z, solid_at) {
            l = 0;
        } else if self.is_source(x, y, z) {
            l = FLOW_LEVELS;
        } else if self.level(x, y + 1, z) > 0 {
            l = FLOW_LEVELS;
            fall = true;
        } else {
            for d in 0..4 {
                let u = match d {
                    0 => x + 1,
                    1 => x - 1,
                    _ => x,
                };
                let w = match d {
                    2 => z + 1,
                    3 => z - 1,
                    _ => z,
                };
                let n = self.level(u, y, w);
                if n > 1
                    && (self.solid(u, y - 1, w, solid_at)
                        || (self.level(u, y - 1, w) == FLOW_LEVELS && !self.falling(u, y - 1, w)))
                {
                    l = l.max(n - 1);
                }
            }
        }
        if l == old && fall == was {
            return false;
        }
        let i = cell_index(x, y, z);
        {
            let b = self.block_mut(x, y, z);
            if fall {
                b.flags[i] |= FLOW_FALLING;
            } else {
                b.flags[i] &= !FLOW_FALLING;
            }
        }
        self.put(x, y, z, (l as f64) / (FLOW_LEVELS as f64));
        self.wake(x, y, z);
        true
    }

    /// Iterate all wet cells `(x, y, z, amount)` in exact JS `Map` block insertion order (`FlowLayer.cells`).
    pub fn cells(&self) -> impl Iterator<Item = (i32, i32, i32, f64)> + '_ {
        self.blocks.iter().filter(|(_, b)| b.wet > 0).flat_map(|(&k, b)| {
            let (bx, by, bz) = flow_block_coords(k);
            let (x0, y0, z0) = (bx * 16, by * 16, bz * 16);
            b.amount.iter().enumerate().filter_map(move |(i, &a)| {
                if a > 0.0 {
                    Some((
                        x0 + (i & 15) as i32,
                        y0 + ((i >> 4) & 15) as i32,
                        z0 + (i >> 8) as i32,
                        a,
                    ))
                } else {
                    None
                }
            })
        })
    }
}
