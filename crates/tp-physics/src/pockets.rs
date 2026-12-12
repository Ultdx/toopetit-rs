//! Water under the rock (`pockets.ts`, phase 18): a cave opened under the sea or beside a flooded crater, as an implicit 3D body: its
//! cells (those of the shallow water, `cell` m) found by a search through the air under the columns' tops (the shallow water has the
//! rest) and under the level of the water that feeds it, from where it touches that water (an edit, a column arrived, a column just
//! wet); filled from the bottom (a level from its volume and its number of cells per layer, like a basin) at the rate its mouths let
//! through, taken from the shallow water's columns there (the sea's: without end). Never simulated cell by cell; drawn like a basin
//! (a level, tiles of columns with their lowest and highest cells). Pockets full and searched to their end are one body, all water.
//!
//! Exactly the oracle's: its keys as its numbers (a face's `cellKey * 4 + d` rounded as a double rounds it: near the origin the faces
//! of a cell are one key, as there), its `Map`s and `Set`s whose order shows in insertion order (the mouths summed, the cells
//! blocked searched again, the pockets touched joined).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::basins::{BasinMessage, BasinTileMessage, POCKET, js_max, js_min};
use crate::ordered::{OrderedMap, OrderedSet};

const G: f64 = 9.81;
const D4: [i32; 8] = [1, 0, -1, 0, 0, 1, 0, -1];
/// No exchange under this head (cells).
const HOLD: f64 = 0.05;
/// The full body's level (cells): over every cell, finite for the renderer's buffer.
pub const FULL: f64 = 1e6;

/// A cell's key (`pockets.ts:cellKey`: x, z on 20 bits, y on 13).
#[inline]
pub fn cell_key(x: i32, y: i32, z: i32) -> u64 {
    (((x as i64 + 524_288) * 1_048_576 + (z as i64 + 524_288)) * 8192 + (y as i64 + 4096)) as u64
}

/// A cell's coordinates from its key.
#[inline]
pub fn cell_of(k: u64) -> (i32, i32, i32) {
    let k = k as i64;
    let r = k.div_euclid(8192);
    ((r.div_euclid(1_048_576) - 524_288) as i32, (k.rem_euclid(8192) - 4096) as i32, (r.rem_euclid(1_048_576) - 524_288) as i32)
}

#[inline]
fn column_key(x: i32, z: i32) -> i64 {
    (x as i64 + 524_288) * 1_048_576 + (z as i64 + 524_288)
}

/// A face's key as the oracle's number: `cellKey * 4 + d` in a double (past 2^53 it rounds to 2 or 4).
#[inline]
fn face_key(x: i32, y: i32, z: i32, d: usize) -> u64 {
    ((cell_key(x, y, z) as f64) * 4.0 + d as f64).to_bits()
}

/// What a pocket asks of the world, in cells (`pockets.ts:PocketWorld`): whether a cell is air (`None`: not known, a column not
/// loaded: a wall), the top of a column's ground (the shallow water's, floored; NaN not known yet), the top of a column's water
/// (minus infinity dry: under `FEED` it feeds nothing), whether it is the sea's, and water taken from or given to a column.
pub trait PocketWorld {
    fn air_at(&mut self, x: i32, y: i32, z: i32) -> Option<bool>;
    fn ground(&mut self, x: i32, z: i32) -> f64;
    fn top(&mut self, x: i32, z: i32) -> f64;
    fn is_sea(&mut self, x: i32, z: i32) -> bool;
    fn take(&mut self, x: i32, z: i32, amount: f64);
    fn give(&mut self, x: i32, z: i32, amount: f64);
}

/// A pocket's openings on a column (`mouths`): the column, its faces, its lowest and highest cell, whether the sea's.
#[derive(Debug, Clone, Copy)]
pub struct Mouth {
    pub x: i32,
    pub z: i32,
    pub faces: f64,
    pub low: i32,
    pub high: i32,
    pub sea: bool,
}

/// A pocket's columns in a tile: those with cells, their lowest and highest cell (cells, the highest's top).
#[derive(Debug, Clone)]
pub struct PocketColumns {
    pub mask: [u32; 8],
    pub floor: Box<[f32; 256]>,
    pub roof: Box<[f32; 256]>,
}

/// A cave's water as another world has it (a server's, a save's): known by its lowest cell, its level there. Two worlds' searches do not
/// find the same cells in the same order (nor, for a while, as many): the levels are compared, never the volumes.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CaveWater {
    pub cell: [i32; 3],
    /// Its level and its water (cells, cells³), the highest level of what feeds it (cells).
    pub level: f64,
    pub volume: f64,
    pub source: f64,
    pub by_sea: bool,
}

/// A pocket (`pockets.ts:Pocket`).
#[derive(Debug, Clone)]
pub struct Pocket {
    pub id: usize,
    /// The highest level of the water that feeds it (cells): no cell over it.
    pub source: f64,
    /// Its cells in the order they joined it.
    pub cells: Vec<u64>,
    cell_set: FxHashSet<u64>,
    /// Its lowest cell (y, then z, then x).
    lowest: (i32, i32, i32),
    /// The cells to search (x, y, z each), a stack; each once (`queued`).
    pub frontier: Vec<i32>,
    queued: FxHashSet<u64>,
    /// Cells per layer (y), and the layers sorted with the cells under each, made again when cells were added.
    counts: FxHashMap<i32, f64>,
    layers: Option<Vec<i32>>,
    below: Vec<f64>,
    pub volume: f64,
    pub level: f64,
    /// Faces joining it to the water that feeds it (each a cell² of opening), the lowest of them (cells), the faces' keys.
    pub openings: u64,
    pub opening_y: f64,
    faces: FxHashSet<u64>,
    /// Its openings by column (the columns over their ground beside its cells, wet or dry), in the order they were found.
    pub mouths: OrderedMap<i64, Mouth>,
    /// Cells beside a column not loaded: searched again when columns arrive (`Pockets::retry`).
    pub blocked: OrderedSet<u64>,
    /// Fed by the sea, as a cave of the sea floor.
    pub by_sea: bool,
    /// Made from another world's ([`Pockets::set`]): it is not full while cells of it wait for their columns or their air.
    given: bool,
    /// Per tile: its columns with cells, their lowest and highest cell.
    pub columns: OrderedMap<(i32, i32), PocketColumns>,
    pub changed_tiles: OrderedSet<(i32, i32)>,
    pub sent: bool,
    pub sent_level: f64,
    /// The full body: pockets full and searched to their end, all water, its level over every cell (no surface drawn).
    pub flooded: bool,
}

/// The pockets' shared indexes (`owners`: cell → pocket id; `columnsUsed`: columns with cells).
#[derive(Debug, Clone, Default)]
struct Shared {
    owners: FxHashMap<u64, usize>,
    columns_used: FxHashSet<i64>,
}

impl Pocket {
    fn new(id: usize, source: f64) -> Self {
        Self {
            id,
            source,
            cells: Vec::new(),
            cell_set: FxHashSet::default(),
            lowest: (i32::MAX, 0, 0),
            frontier: Vec::new(),
            queued: FxHashSet::default(),
            counts: FxHashMap::default(),
            layers: None,
            below: Vec::new(),
            volume: 0.0,
            level: f64::NEG_INFINITY,
            openings: 0,
            opening_y: f64::INFINITY,
            faces: FxHashSet::default(),
            mouths: OrderedMap::default(),
            blocked: OrderedSet::default(),
            by_sea: false,
            given: false,
            columns: OrderedMap::default(),
            changed_tiles: OrderedSet::default(),
            sent: false,
            sent_level: f64::NAN,
            flooded: false,
        }
    }

    #[inline]
    pub fn has(&self, x: i32, y: i32, z: i32) -> bool {
        self.cell_set.contains(&cell_key(x, y, z))
    }

    fn add(&mut self, shared: &mut Shared, x: i32, y: i32, z: i32, search: bool) {
        let k = cell_key(x, y, z);
        if !self.cell_set.insert(k) {
            return;
        }
        self.cells.push(k);
        self.lowest = self.lowest.min((y, z, x));
        shared.owners.insert(k, self.id);
        shared.columns_used.insert(column_key(x, z));
        *self.counts.entry(y).or_insert(0.0) += 1.0;
        self.layers = None;
        if search {
            self.seek(x, y, z);
        }
        let i = ((x & 15) + 16 * (z & 15)) as usize;
        let c = self.columns.get_or_insert_with((x >> 4, z >> 4), || PocketColumns {
            mask: [0; 8],
            floor: Box::new([f32::INFINITY; 256]),
            roof: Box::new([f32::NEG_INFINITY; 256]),
        });
        c.mask[i >> 5] |= 1 << (i & 31);
        c.floor[i] = c.floor[i].min(y as f32);
        c.roof[i] = c.roof[i].max((y + 1) as f32);
        self.changed_tiles.insert((x >> 4, z >> 4));
    }

    /// A cell to search (again), unless it waits already.
    pub fn seek(&mut self, x: i32, y: i32, z: i32) {
        if self.queued.insert(cell_key(x, y, z)) {
            self.frontier.extend_from_slice(&[x, y, z]);
        }
    }

    /// Face `d` (0 to 3: +x, -x, +z, -z) of cell `(x, y, z)` open on column `(nx, nz)` (over its ground, wet or dry), counted once.
    fn open(&mut self, w: &mut dyn PocketWorld, x: i32, y: i32, z: i32, d: usize) {
        let k = face_key(x, y, z, d);
        if self.faces.contains(&k) {
            return;
        }
        let (nx, nz) = (x + D4[2 * d], z + D4[2 * d + 1]);
        let c = column_key(nx, nz);
        self.faces.insert(k);
        self.openings += 1;
        self.opening_y = js_min(self.opening_y, y as f64);
        let sea = w.is_sea(nx, nz);
        if let Some(m) = self.mouths.get_mut(&c) {
            m.faces += 1.0;
            m.low = m.low.min(y);
            m.high = m.high.max(y);
        } else {
            self.mouths.get_or_insert_with(c, || Mouth { x: nx, z: nz, faces: 1.0, low: y, high: y, sea });
        }
        self.source = js_max(self.source, w.top(nx, nz));
        if sea {
            self.by_sea = true;
        }
    }

    /// The search, `budget` cells at most (`pockets.ts:explore`): each cell's 6 neighbours that fit join it; a neighbour over its
    /// column's top in water that feeds it is a mouth; one of another pocket is a contact (`touched`: the two become one).
    fn explore(
        &mut self,
        w: &mut dyn PocketWorld,
        shared: &mut Shared,
        flooded: &FxHashMap<usize, bool>,
        budget: i64,
        limit: usize,
        touched: &mut OrderedSet<usize>,
    ) -> i64 {
        let mut n = 0i64;
        while !self.frontier.is_empty() && n < budget && self.cells.len() < limit {
            let z = self.frontier.pop().unwrap();
            let y = self.frontier.pop().unwrap();
            let x = self.frontier.pop().unwrap();
            self.queued.remove(&cell_key(x, y, z));
            n += 1;
            let mut stuck = false;
            for d in 0..6 {
                let nx = x + if d == 0 { 1 } else if d == 1 { -1 } else { 0 };
                let ny = y + if d == 2 { 1 } else if d == 3 { -1 } else { 0 };
                let nz = z + if d == 4 { 1 } else if d == 5 { -1 } else { 0 };
                if self.cell_set.contains(&cell_key(nx, ny, nz)) {
                    continue;
                }
                // (the full body's cells are water already: a wall to this one's search, never joined to a pocket still filling)
                if let Some(&other) = shared.owners.get(&cell_key(nx, ny, nz)) {
                    if other != self.id {
                        if !flooded.get(&other).copied().unwrap_or(false) && !self.flooded {
                            touched.insert(other);
                        }
                        continue;
                    }
                }
                let g = w.ground(nx, nz);
                // (its ground not known yet: like a column not loaded, searched again when it is)
                if g.is_nan() {
                    stuck = true;
                    continue;
                }
                if (ny as f64) < g {
                    if ny as f64 >= self.source {
                        continue;
                    }
                    match w.air_at(nx, ny, nz) {
                        Some(true) => self.add(shared, nx, ny, nz, true),
                        // (a column not loaded: this cell searched again when it arrives)
                        None => stuck = true,
                        Some(false) => {}
                    }
                } else if d != 2 && d != 3 {
                    self.open(w, x, y, z, if d < 2 { d } else { d - 2 });
                }
            }
            if stuck {
                self.blocked.insert(cell_key(x, y, z));
            }
        }
        n
    }

    /// Another pocket's cells, mouths, water and search joined to this one (they touch: one body of water).
    fn absorb(&mut self, shared: &mut Shared, o: &Pocket) {
        for &k in &o.cells {
            let (x, y, z) = cell_of(k);
            self.add(shared, x, y, z, false);
        }
        for c in o.frontier.chunks_exact(3) {
            self.seek(c[0], c[1], c[2]);
        }
        for &k in o.faces.iter() {
            if self.faces.insert(k) {
                self.openings += 1;
            }
        }
        for (&k, m) in o.mouths.iter() {
            if let Some(n) = self.mouths.get_mut(&k) {
                n.faces += m.faces;
                n.low = n.low.min(m.low);
                n.high = n.high.max(m.high);
            } else {
                self.mouths.get_or_insert_with(k, || *m);
            }
        }
        for &k in o.blocked.iter() {
            self.blocked.insert(k);
        }
        self.opening_y = js_min(self.opening_y, o.opening_y);
        self.source = js_max(self.source, o.source);
        self.by_sea |= o.by_sea;
        self.volume += o.volume;
        self.level = if self.flooded {
            FULL
        } else if self.volume > 0.0 {
            self.level_for(self.volume)
        } else {
            f64::NEG_INFINITY
        };
    }

    fn sort(&mut self) {
        if self.layers.is_some() {
            return;
        }
        let mut layers: Vec<i32> = self.counts.keys().copied().collect();
        layers.sort_unstable();
        self.below.clear();
        let mut s = 0.0;
        for y in &layers {
            self.below.push(s);
            s += self.counts[y];
        }
        self.layers = Some(layers);
    }

    #[inline]
    pub fn capacity(&self) -> f64 {
        self.cells.len() as f64
    }

    /// Its cells in the layer of its level (its lowest layer empty, its highest full), at least 1.
    pub fn area_at(&mut self) -> f64 {
        self.sort();
        let l = self.layers.as_ref().unwrap();
        let Some(&first) = l.first() else { return 1.0 };
        let mut y = first;
        for &k in l {
            if k as f64 <= self.level {
                y = k;
            }
        }
        self.counts.get(&y).copied().unwrap_or(1.0).max(1.0)
    }

    /// The volume (cells) under level `l` (cells).
    pub fn volume_at(&mut self, l: f64) -> f64 {
        self.sort();
        let mut v = 0.0;
        for y in self.layers.as_ref().unwrap() {
            if l <= *y as f64 {
                break;
            }
            v += self.counts[y] * js_min(1.0, l - *y as f64);
        }
        v
    }

    /// The level of volume `v` (cells): filled from the lowest layer up.
    pub fn level_for(&mut self, v: f64) -> f64 {
        self.sort();
        let l = self.layers.as_ref().unwrap();
        if l.is_empty() {
            return f64::NEG_INFINITY;
        }
        for (k, y) in l.iter().enumerate() {
            let c = self.counts[y];
            let top = self.below[k] + c;
            if v <= top {
                return *y as f64 + (v - self.below[k]) / c;
            }
        }
        (l[l.len() - 1] + 1) as f64
    }

    /// Its exchange over `dt` s through each column of its mouths (`pockets.ts:fill`; Torricelli, 0.6 for the contraction, the
    /// faces of that column): in where the water there is over the higher of its level and its lowest face (taken from the column,
    /// the sea's without end), out where its level is over the water there (or its ground, dry) and that face (given to the
    /// column: a cave drains). Air trapped: with no face over its water and over the water outside, it fills only to its highest
    /// face. What goes through a mouth never carries its column past the balance with the pocket. What came in less went out.
    fn fill(&mut self, w: &mut dyn PocketWorld, dt: f64, cell: f64) -> f64 {
        if self.mouths.is_empty() || self.flooded {
            return 0.0;
        }
        let k = (0.6 * cell * cell * dt) / cell.powf(3.0);
        let mut ins: Vec<(usize, f64)> = Vec::new();
        let mut outs: Vec<(usize, f64)> = Vec::new();
        let (mut inflow, mut outflow) = (0.0f64, 0.0f64);
        let mut vent = false;
        let mut high = f64::NEG_INFINITY;
        let area = self.area_at();
        let share = area / (area + self.mouths.len() as f64);
        let mouths: Vec<Mouth> = self.mouths.values().copied().collect();
        for (j, m) in mouths.iter().enumerate() {
            let top = w.top(m.x, m.z);
            let outside = if top > f64::NEG_INFINITY { top } else { w.ground(m.x, m.z) };
            let low = js_max(self.level, m.low as f64);
            high = js_max(high, (m.high + 1) as f64);
            if (m.high + 1) as f64 > self.level && outside <= m.high as f64 {
                vent = true;
            }
            // (a dead band of HOLD: near the balance, a little in through one face and out through another each step kept the water
            // outside awake)
            if top > low + HOLD {
                let q = js_min(k * m.faces * (2.0 * G * (top - low) * cell).sqrt(), if m.sea { f64::INFINITY } else { (top - low) * share });
                inflow += q;
                ins.push((j, q));
            } else if self.level > m.low as f64 && self.level > outside + HOLD {
                let q = js_min(
                    k * m.faces * (2.0 * G * (self.level - js_max(outside, m.low as f64)) * cell).sqrt(),
                    if m.sea { f64::INFINITY } else { (self.level - outside) * share },
                );
                outflow += q;
                outs.push((j, q));
            }
        }
        let room = (if vent { self.capacity() } else { js_min(self.capacity(), self.volume_at(high)) }) - self.volume;
        let fin = if inflow > 0.0 { js_max(0.0, js_min(1.0, (room + outflow) / inflow)) } else { 0.0 };
        let fout = if outflow > 0.0 { js_min(1.0, (self.volume + inflow * fin) / outflow) } else { 0.0 };
        // (nothing taken nor given when nothing moves: each wakes the water outside)
        if fin > 0.0 {
            for &(j, q) in &ins {
                w.take(mouths[j].x, mouths[j].z, q * fin);
            }
        }
        if fout > 0.0 {
            for &(j, q) in &outs {
                w.give(mouths[j].x, mouths[j].z, q * fout);
            }
        }
        let net = inflow * fin - outflow * fout;
        if net == 0.0 || net.is_nan() {
            return 0.0;
        }
        self.volume = js_max(0.0, self.volume + net);
        self.level = if self.volume > 0.0 { self.level_for(self.volume) } else { f64::NEG_INFINITY };
        net
    }
}

/// What the pockets hold (`Pockets.stats`): cells, water (cells³), cells searched at the last step.
#[derive(Debug, Clone, Copy, Default)]
pub struct PocketStats {
    pub cells: usize,
    pub volume: f64,
    pub searched: i64,
}

/// The pockets of a shallow water (`pockets.ts:Pockets`): made where water touches the air under the columns' tops (`probe`: an
/// edit's box, a column arrived, a column just wet), searched and filled each step; two that touch become one.
#[derive(Debug, Clone)]
pub struct Pockets {
    pub list: Vec<Pocket>,
    pub next: usize,
    /// Ids of pockets gone (joined to another) whose end is still to send; ids of pockets gone, sent, given again.
    pub gone: Vec<usize>,
    pub free: Vec<usize>,
    /// Cells searched per step, cells of a pocket at most.
    pub budget: i64,
    pub limit: usize,
    pub stats: PocketStats,
    shared: Shared,
    /// The full body's id.
    pub full: Option<usize>,
    ticks: u64,
}

impl Default for Pockets {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            next: 0,
            gone: Vec::new(),
            free: Vec::new(),
            budget: 8000,
            limit: 2_000_000,
            stats: PocketStats::default(),
            shared: Shared::default(),
            full: None,
            ticks: 0,
        }
    }
}

impl Pockets {
    #[inline]
    fn index_of(&self, id: usize) -> Option<usize> {
        self.list.iter().position(|p| p.id == id)
    }

    /// The pocket holding cell `(x, y, z)`.
    pub fn owner(&self, x: i32, y: i32, z: i32) -> Option<&Pocket> {
        let id = *self.shared.owners.get(&cell_key(x, y, z))?;
        self.index_of(id).map(|i| &self.list[i])
    }

    #[inline]
    fn owner_id(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        self.shared.owners.get(&cell_key(x, y, z)).copied()
    }

    fn make(&mut self, source: f64) -> usize {
        let id = self.free.pop().unwrap_or_else(|| {
            self.next += 1;
            self.next - 1
        });
        self.list.push(Pocket::new(id, source));
        id
    }

    /// Cells in `[x0, x1] × [y0, y1] × [z0, z1]` (`pockets.ts:probe`): air under its column's top beside a column of water, at a
    /// height in that water (a mouth: a pocket starts there, the mouths of one probe in one pocket), or beside a pocket's cells (it
    /// grows). Only the band between such a neighbour's ground and the top of its water (or of the column) is read.
    #[allow(clippy::too_many_arguments)]
    pub fn probe(&mut self, w: &mut dyn PocketWorld, x0: i32, x1: i32, y0: f64, y1: f64, z0: i32, z1: i32) {
        let mut fresh: Option<usize> = None;
        for z in z0 - 1..=z1 + 1 {
            for x in x0 - 1..=x1 + 1 {
                let mut grows = false;
                let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
                for d in 0..5 {
                    let (dx, dz) = if d < 4 { (D4[2 * d], D4[2 * d + 1]) } else { (0, 0) };
                    if self.shared.columns_used.contains(&column_key(x + dx, z + dz)) {
                        grows = true;
                    }
                }
                for d in 0..4 {
                    let t = w.top(x + D4[2 * d], z + D4[2 * d + 1]);
                    if t > f64::NEG_INFINITY {
                        low = js_min(low, w.ground(x + D4[2 * d], z + D4[2 * d + 1]));
                        high = js_max(high, t);
                    }
                }
                // (no box in height, a column just wet: only beside its water)
                if low == f64::INFINITY && (!grows || y0 < -1e8) {
                    continue;
                }
                let g = w.ground(x, z);
                let top = js_min(js_min(y1 + 1.0, g - 1.0), if grows { f64::INFINITY } else { high - 1.0 });
                let start = js_max(
                    y0 - 1.0,
                    if grows {
                        if low == f64::INFINITY { f64::NEG_INFINITY } else { js_min(low, g - 64.0) }
                    } else {
                        low
                    },
                );
                let mut yf = start;
                while yf <= top {
                    let y = yf as i32;
                    yf += 1.0;
                    // (a pocket's cell: searched again, the edit may have opened it on a column)
                    if grows {
                        if let Some(own) = self.owner_id(x, y, z) {
                            let i = self.index_of(own).unwrap();
                            self.list[i].seek(x, y, z);
                            continue;
                        }
                    }
                    if w.air_at(x, y, z) != Some(true) {
                        continue;
                    }
                    for d in 0..4 {
                        let (nx, nz) = (x + D4[2 * d], z + D4[2 * d + 1]);
                        if y as f64 >= w.ground(nx, nz) && (y as f64) < w.top(nx, nz) {
                            let id = match self.owner_id(x, y, z) {
                                Some(id) => id,
                                None => match fresh {
                                    Some(id) => id,
                                    None => {
                                        let t = w.top(nx, nz);
                                        let id = self.make(t);
                                        fresh = Some(id);
                                        id
                                    }
                                },
                            };
                            let i = self.index_of(id).unwrap();
                            let p = &mut self.list[i];
                            if !p.has(x, y, z) {
                                p.add(&mut self.shared, x, y, z, true);
                            }
                            p.open(w, x, y, z, d);
                        } else if grows {
                            if let Some(q) = self.owner_id(nx, y, nz) {
                                let i = self.index_of(q).unwrap();
                                if self.owner_id(x, y, z).is_none() && (y as f64) < self.list[i].source {
                                    self.list[i].add(&mut self.shared, x, y, z, true);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// A saved pocket: from one of its cells, its water and kind; its cells found again by its search (its level follows them).
    pub fn restore(&mut self, cell: [i32; 3], volume: f64, flooded: bool, by_sea: bool, source: f64) {
        let id = self.make(source);
        let i = self.list.len() - 1;
        let p = &mut self.list[i];
        p.volume = volume;
        p.by_sea = by_sea;
        p.flooded = flooded;
        p.add(&mut self.shared, cell[0], cell[1], cell[2], true);
        if flooded {
            p.level = FULL;
            self.full.get_or_insert(id);
        }
    }

    /// The caves' water as it is, for another world ([`Self::set`]); not the full body's, which each world makes itself of the sea. Each is
    /// known by its lowest cell or, rock put there since (a pocket keeps the cells it found), by the lowest of the first still `hollow`.
    pub fn waters(&self, mut hollow: impl FnMut(i32, i32, i32) -> bool) -> Vec<CaveWater> {
        let mut out = Vec::new();
        for p in self.list.iter().filter(|p| !p.flooded && !p.cells.is_empty()) {
            let (y, z, x) = p.lowest;
            let cell = if hollow(x, y, z) {
                Some((y, z, x))
            } else {
                let found = p.cells.iter().map(|&k| cell_of(k)).filter(|&(x, y, z)| hollow(x, y, z));
                found.take(1024).map(|(x, y, z)| (y, z, x)).min()
            };
            let Some((y, z, x)) = cell else { continue };
            out.push(CaveWater { cell: [x, y, z], level: js_max(p.level, f64::from(p.lowest.0)), volume: p.volume, source: p.source, by_sea: p.by_sea });
        }
        out.sort_unstable_by_key(|c| c.cell);
        out
    }

    /// The water of the cave at `c`'s cell as another world has it: its own cave there brought to that level, or one made anew there and
    /// searched from it (a cave closed since, which nothing feeds any more, would never be found).
    pub fn set(&mut self, c: &CaveWater) {
        let [x, y, z] = c.cell;
        match self.owner_id(x, y, z).and_then(|id| self.index_of(id)) {
            Some(i) => {
                let p = &mut self.list[i];
                if !p.flooded {
                    p.volume = p.volume_at(c.level);
                    p.level = if p.volume > 0.0 { c.level } else { f64::NEG_INFINITY };
                }
            }
            None if c.volume > 0.0 => {
                self.restore(c.cell, c.volume, false, c.by_sea, c.source);
                self.list.last_mut().expect("just made").given = true;
            }
            None => {}
        }
    }

    /// Columns arrived: the cells beside the ones not loaded searched again.
    pub fn retry(&mut self) {
        for p in self.list.iter_mut() {
            for k in p.blocked.to_vec() {
                let (x, y, z) = cell_of(k);
                p.seek(x, y, z);
            }
            p.blocked.clear();
        }
    }

    /// Two pockets that touch: one, the smaller's cells moved to the larger, flooded if either was, the other's id sent as gone.
    fn join(&mut self, a: usize, b: usize) {
        let (ia, ib) = (self.index_of(a).unwrap(), self.index_of(b).unwrap());
        let (keep, lose) = if self.list[ib].cells.len() > self.list[ia].cells.len() { (b, a) } else { (a, b) };
        let il = self.index_of(lose).unwrap();
        let lost = self.list.remove(il);
        let ik = self.index_of(keep).unwrap();
        if lost.flooded {
            self.list[ik].flooded = true;
            self.full = Some(keep);
        }
        self.list[ik].absorb(&mut self.shared, &lost);
        for &k in &lost.cells {
            self.shared.owners.insert(k, keep);
        }
        // (never sent: its id given again now)
        if lost.sent { self.gone.push(lost.id) } else { self.free.push(lost.id) }
    }

    /// A step (`pockets.ts:step`): each pocket searched (the budget shared in their order), joined to those it touches, filled; one
    /// full and searched to its end, fed by the sea or small, made one with the full body.
    pub fn step(&mut self, w: &mut dyn PocketWorld, dt: f64, cell: f64) {
        let mut left = self.budget;
        self.stats.searched = 0;
        self.ticks += 1;
        let ids: Vec<usize> = self.list.iter().map(|p| p.id).collect();
        for id in ids {
            let Some(i) = self.index_of(id) else { continue };
            let flooded: FxHashMap<usize, bool> = self.list.iter().map(|p| (p.id, p.flooded)).collect();
            let mut touched = OrderedSet::default();
            let p = &mut self.list[i];
            let n = p.explore(w, &mut self.shared, &flooded, left, self.limit, &mut touched);
            left -= n;
            self.stats.searched += n;
            // (found again after a save: its level follows its cells)
            if n > 0 && !p.flooded && p.volume > 0.0 {
                let v = js_min(p.volume, p.capacity());
                p.level = p.level_for(v);
            }
            for o in touched.to_vec() {
                if self.index_of(o).is_some() && self.index_of(id).is_some() {
                    self.join(id, o);
                }
            }
            let Some(i) = self.index_of(id) else { continue };
            // (more than 128 columns of mouths: every 4 steps, 4 times as long)
            let p = &mut self.list[i];
            if p.mouths.len() <= 128 {
                p.fill(w, dt, cell);
            } else if (self.ticks + p.id as u64) % 4 == 0 {
                p.fill(w, dt * 4.0, cell);
            }
            // (full and searched to its end, fed by the sea or small: one with the full body, all water for good)
            let searched = p.frontier.is_empty() && !(p.given && !p.blocked.is_empty());
            if !p.flooded && searched && p.volume >= p.capacity() && (p.by_sea || p.cells.len() <= 64) {
                match self.full {
                    None => {
                        p.flooded = true;
                        p.level = FULL;
                        self.full = Some(id);
                    }
                    Some(f) => self.join(f, id),
                }
            }
        }
        self.stats.cells = self.list.iter().map(|p| p.cells.len()).sum();
        self.stats.volume = self.list.iter().fold(0.0, |s, p| s + p.volume);
    }

    /// The pockets as basins for the page (`shallow.ts:takeBasins`' end): one joined to another sunk out of sight (its id given
    /// again), each with its columns, their lowest cells as grounds and their highest as roofs.
    pub(crate) fn take_messages(&mut self, all: bool, cell: f64, seen_m: f64, out: &mut Vec<BasinMessage>) {
        for id in std::mem::take(&mut self.gone) {
            out.push(BasinMessage { id: POCKET + id, level: -1e9, hollow: false, tiles: Vec::new() });
            self.free.push(id);
        }
        for p in self.list.iter_mut() {
            if p.id + POCKET > 255 {
                break;
            }
            let whole = all || !p.sent;
            let keys: Vec<(i32, i32)> = if whole { p.columns.keys().copied().collect() } else { p.changed_tiles.to_vec() };
            if !whole && keys.is_empty() && (p.level - p.sent_level).abs() * cell <= seen_m {
                continue;
            }
            let tiles = keys
                .iter()
                .map(|k| {
                    let c = p.columns.get(k).unwrap();
                    BasinTileMessage { key: *k, mask: c.mask, ground: c.floor.clone(), roof: Some(c.roof.clone()) }
                })
                .collect();
            out.push(BasinMessage { id: POCKET + p.id, level: if p.volume > 0.0 { p.level } else { -1e9 }, hollow: false, tiles });
            p.sent = true;
            p.sent_level = p.level;
            p.changed_tiles.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_the_oracles_numbers() {
        // (`cellKey(0, 0, 0)`, and its faces 0, 1 and 2 one number as a double, the oracle's: checked in Node)
        assert_eq!(cell_key(0, 0, 0), 4_503_603_922_341_888);
        assert_eq!(face_key(0, 0, 0, 1), face_key(0, 0, 0, 0));
        assert_eq!(face_key(0, 0, 0, 2), face_key(0, 0, 0, 0));
        assert_eq!(cell_of(cell_key(-37, 120, 4001)), (-37, 120, 4001));
    }
}
