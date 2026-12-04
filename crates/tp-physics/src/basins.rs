//! Lakes as basins (`shallow.ts:Basin`, `ShallowWater.addBasin`, `outlet`, `overflow`, `takeBasins`; phase 18.1): a region of
//! columns (a bit per column, per tile), one level and a finite volume (cells³), never simulated column by column. Its volume-level
//! relation comes from how many of its columns stand at each ground height (to 1/16 of a cell). The columns of its region inside
//! the tiles being simulated are kept at its level; what they give to or take from the columns around is charged to its volume. Its
//! water overflows by its pass (a weir's law) into the basin, the sea or the hollow its steepest descent reaches, the way between
//! not simulated unless tiles are at its pass.
//!
//! The oracle's `Map`s whose order shows (the region: the shore's ring and the heap's ties; the heights: `volumeAt`'s sum) are kept
//! in insertion order ([`OrderedMap`]).

use rustc_hash::FxHashSet;

use crate::ordered::{OrderedMap, OrderedSet};
use crate::shallow::{Ground, SEA, ShallowWater, WaterTile, col_index};

/// The most basins a layer holds (`shallow.ts:addBasin`: an index + 1 in a tile's `Uint8Array`).
pub const MAX_BASINS: usize = 255;
/// A basin's columns at most (`addBasin`'s `limit`).
pub const BASIN_LIMIT: usize = 4_000_000;
/// A pocket's id in the basins' messages (`shallow.ts:POCKET`): after the basins', under the renderer's 256 levels.
pub const POCKET: usize = 128;

/// Where a basin's water goes over its pass (`Basin.out`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outlet {
    /// Another basin (its index).
    Basin(usize),
    Sea,
    Away,
}

/// `Math.round`: halves up (`x - floor(x)` is exact for a double).
#[inline]
pub(crate) fn js_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

/// `Math.min` of two numbers (NaN when either is).
#[inline]
pub(crate) fn js_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// `Math.max` of two numbers (NaN when either is).
#[inline]
pub(crate) fn js_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// A lake as a basin (`shallow.ts:Basin`).
#[derive(Debug, Clone)]
pub struct Basin {
    pub id: usize,
    pub volume: f64,
    pub level: f64,
    /// Its columns by tile, a bit each, in the order its tiles were first reached.
    pub region: OrderedMap<(i32, i32), [u32; 8]>,
    /// How many of its columns stand at each ground height (cells, to 1/16), in the order the heights were first counted (a JS
    /// `Map` of numbers: a count gone to 0 stays).
    counts: Vec<(f64, f64)>,
    count_at: rustc_hash::FxHashMap<i64, usize>,
    /// Its heights with columns, sorted (`sorted`), made again when a count changed.
    sorted: Option<Vec<usize>>,
    /// For the page: its tiles whose ground changed, whether it was sent, its level then.
    pub changed_tiles: OrderedSet<(i32, i32)>,
    pub sent: bool,
    pub sent_level: f64,
    /// The column it was found from.
    pub seed: [i32; 2],
    /// Its overflow (`ShallowWater.outlet`): the level of its pass (cells, infinity: none found), the pass, where the water goes
    /// over it, the water poured into it (cells³ a second: a river feeding it from afar).
    pub spill: f64,
    pub pass: [i32; 2],
    pub out: Option<Outlet>,
    pub inflow: f64,
    pub linked: bool,
    /// A hollow on the way of an outlet, made a basin (a river's water, drawn as the river's).
    pub hollow: bool,
}

impl Basin {
    pub fn new(id: usize, seed: [i32; 2]) -> Self {
        Self {
            id,
            volume: 0.0,
            level: 0.0,
            region: OrderedMap::default(),
            counts: Vec::new(),
            count_at: Default::default(),
            sorted: None,
            changed_tiles: OrderedSet::default(),
            sent: false,
            sent_level: f64::NAN,
            seed,
            spill: f64::INFINITY,
            pass: [0, 0],
            out: None,
            inflow: 0.0,
            linked: false,
            hollow: false,
        }
    }

    /// Whether column `(x, z)` is of its region.
    #[inline]
    pub fn has(&self, x: i32, z: i32) -> bool {
        let i = col_index(x, z);
        self.region.get(&(x >> 4, z >> 4)).is_some_and(|m| m[i >> 5] & (1 << (i & 31)) != 0)
    }

    /// Column `(x, z)` added to its region (its height not counted).
    #[inline]
    pub(crate) fn add(&mut self, x: i32, z: i32) {
        let i = col_index(x, z);
        self.region.get_or_insert_with((x >> 4, z >> 4), || [0; 8])[i >> 5] |= 1 << (i & 31);
    }

    fn bump(&mut self, g: f64, by: f64) {
        let k = js_round(g * 16.0);
        let at = match self.count_at.get(&(k as i64)) {
            Some(&at) => at,
            None => {
                self.counts.push((k / 16.0, 0.0));
                self.count_at.insert(k as i64, self.counts.len() - 1);
                self.counts.len() - 1
            }
        };
        self.counts[at].1 += by;
    }

    /// A column of its region now on ground `g`, before on ground `was` (`None`: new).
    pub fn count(&mut self, g: f64, was: Option<f64>) {
        if let Some(was) = was.filter(|w| !w.is_nan()) {
            self.bump(was, -1.0);
        }
        self.bump(g, 1.0);
        self.sorted = None;
    }

    /// The water it holds up to level `l` (cells³): its heights summed in their order.
    pub fn volume_at(&self, l: f64) -> f64 {
        let mut v = 0.0;
        for &(g, n) in &self.counts {
            if g < l {
                v += n * (l - g);
            }
        }
        v
    }

    /// The level a volume makes over its grounds (their heights in order: the first interval where it fits).
    pub fn level_for(&mut self, volume: f64) -> f64 {
        if self.sorted.is_none() {
            let mut s: Vec<usize> = (0..self.counts.len()).filter(|&k| self.counts[k].1 > 0.0).collect();
            s.sort_by(|&a, &b| self.counts[a].0.total_cmp(&self.counts[b].0));
            self.sorted = Some(s);
        }
        let gs = self.sorted.as_ref().unwrap();
        let (mut n, mut sum) = (0.0f64, 0.0f64);
        for k in 0..gs.len() {
            let (g, c) = self.counts[gs[k]];
            n += c;
            sum += c * g;
            let next = if k + 1 < gs.len() { self.counts[gs[k + 1]].0 } else { f64::INFINITY };
            if n * next - sum > volume {
                return (volume + sum) / n;
            }
        }
        gs.first().map_or(0.0, |&k| self.counts[k].0)
    }

    /// Its columns counted at each height (the heights in their order; for the goldens).
    pub fn counts(&self) -> &[(f64, f64)] {
        &self.counts
    }

    /// How many columns its region holds.
    pub fn columns(&self) -> usize {
        self.region.values().map(|m| m.iter().map(|w| w.count_ones() as usize).sum::<usize>()).sum()
    }
}

/// A basin's columns in tile `t` (their index, their water at its level: the basin's own, not counted in the tiles' amount); the
/// tile drawn again (`shallow.ts:mark`).
pub(crate) fn mark(t: &mut WaterTile, key: (i32, i32), b: &Basin, changed: &mut FxHashSet<(i32, i32)>) {
    let Some(m) = b.region.get(&key) else { return };
    for i in 0..256 {
        if m[i >> 5] & (1 << (i & 31)) != 0 {
            t.basin[i] = (b.id + 1) as u8;
            t.depth[i] = (b.level - t.ground[i]).max(0.0);
        }
    }
    changed.insert(key);
}

/// A basin for the page (`BasinMessage`): its id (a pocket's [`POCKET`] + its id), level (cells), whether a hollow, and tiles of
/// its region (their columns, a bit each, and grounds in cells; a pocket's also its highest cells, `roof`).
#[derive(Debug, Clone)]
pub struct BasinMessage {
    pub id: usize,
    pub level: f64,
    pub hollow: bool,
    pub tiles: Vec<BasinTileMessage>,
}

#[derive(Debug, Clone)]
pub struct BasinTileMessage {
    pub key: (i32, i32),
    pub mask: [u32; 8],
    pub ground: Box<[f32; 256]>,
    pub roof: Option<Box<[f32; 256]>>,
}

/// The 4 neighbours of a column in the order the oracle visits them (`[[u + 1, w], [u - 1, w], [u, w + 1], [u, w - 1]]`).
#[inline]
fn around(x: i32, z: i32) -> [(i32, i32); 4] {
    [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)]
}

/// The outlet's binary heap by ground (`shallow.ts:outlet`'s `push`, `pop`): the oracle's sift, its ties broken as it breaks them.
struct Heap {
    g: Vec<f64>,
    x: Vec<i32>,
    z: Vec<i32>,
}

impl Heap {
    fn push(&mut self, g: f64, x: i32, z: i32) {
        let mut i = self.g.len();
        self.g.push(g);
        self.x.push(x);
        self.z.push(z);
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.g[p] <= g {
                break;
            }
            self.g[i] = self.g[p];
            self.x[i] = self.x[p];
            self.z[i] = self.z[p];
            i = p;
        }
        self.g[i] = g;
        self.x[i] = x;
        self.z[i] = z;
    }
    fn pop(&mut self) -> (f64, i32, i32) {
        let top = (self.g[0], self.x[0], self.z[0]);
        let g = self.g.pop().unwrap();
        let x = self.x.pop().unwrap();
        let z = self.z.pop().unwrap();
        let n = self.g.len();
        if n == 0 {
            return top;
        }
        let mut i = 0;
        loop {
            let mut c = 2 * i + 1;
            if c >= n {
                break;
            }
            if c + 1 < n && self.g[c + 1] < self.g[c] {
                c += 1;
            }
            if self.g[c] >= g {
                break;
            }
            self.g[i] = self.g[c];
            self.x[i] = self.x[c];
            self.z[i] = self.z[c];
            i = c;
        }
        self.g[i] = g;
        self.x[i] = x;
        self.z[i] = z;
        top
    }
}

impl ShallowWater {
    /// A lake as a basin (`shallow.ts:addBasin`): the columns reached from `(x, z)` under `level` (cells) through columns under it
    /// (at most `limit`), holding the water up to that level. Its index, or `None` when `(x, z)` is not under the level (or 255
    /// basins are made).
    pub fn add_basin<G: Ground + ?Sized>(&mut self, x: i32, z: i32, level: f64, limit: usize, ground: &mut G) -> Option<usize> {
        if !(ground.ground(x, z) < level) || self.basins.len() >= MAX_BASINS {
            return None;
        }
        let mut b = Basin::new(self.basins.len(), [x, z]);
        let mut queue: Vec<i32> = Vec::with_capacity(2048);
        let mut head = 0usize;
        b.add(x, z);
        b.count(ground.ground(x, z), None);
        queue.extend_from_slice(&[x, z]);
        let mut n = 1usize;
        while head < queue.len() && n < limit {
            let (u, w) = (queue[head], queue[head + 1]);
            head += 2;
            for (p, q) in around(u, w) {
                if b.has(p, q) {
                    continue;
                }
                let g = ground.ground(p, q);
                if !(g < level) {
                    continue;
                }
                b.add(p, q);
                b.count(g, None);
                queue.extend_from_slice(&[p, q]);
                n += 1;
            }
        }
        b.level = level;
        b.volume = b.volume_at(level);
        self.basins.push(b);
        let bi = self.basins.len() - 1;
        self.mark_all(bi);
        Some(bi)
    }

    /// Basin `bi`'s columns marked in every tile made.
    fn mark_all(&mut self, bi: usize) {
        let b = &self.basins[bi];
        for (&k, t) in self.tiles.iter_mut() {
            mark(t, k, b, &mut self.changed);
        }
    }

    /// The outlets not found yet ([`Self::outlet`]; those of the hollows they make too).
    pub fn link_basins<G: Ground + ?Sized>(&mut self, ground: &mut G) {
        let mut i = 0;
        while i < self.basins.len() {
            if !self.basins[i].linked {
                self.outlet(i, 150_000, ground);
            }
            i += 1;
        }
    }

    /// Lakes linked (`shallow.ts:overflow`, at the start of each step): each basin's water poured from afar, and over its pass sent
    /// where it goes by a weir's law (1.7 b H^1.5, b = 1 m), the way between not simulated; unless tiles are at its pass: woken, the
    /// 2.5D carries it. The outlets found at the first step (every basin of the scene made) and for each basin made after (a hollow
    /// made on an outlet's way has its own found in the same pass).
    pub(crate) fn overflow<G: Ground + ?Sized>(&mut self, dt: f64, ground: &mut G) {
        self.link_basins(ground);
        let c3 = self.config.cell.powf(3.0);
        for i in 0..self.basins.len() {
            {
                let b = &mut self.basins[i];
                if b.inflow != 0.0 && !b.inflow.is_nan() {
                    b.volume += b.inflow * dt;
                    self.stats.poured_cells += b.inflow * dt;
                    b.level = b.level_for(b.volume);
                }
                if b.out.is_none() || !(b.level > b.spill) {
                    continue;
                }
            }
            let pass = self.basins[i].pass;
            if self.tiles.contains_key(&(pass[0] >> 4, pass[1] >> 4)) {
                self.wake_col(pass[0], pass[1]);
                continue;
            }
            let b = &mut self.basins[i];
            let h = (b.level - b.spill) * self.config.cell;
            let v = js_min((1.7 * h * h.sqrt() * dt) / c3, b.volume - b.volume_at(b.spill));
            if !(v > 0.0) {
                continue;
            }
            b.volume -= v;
            b.level = b.level_for(b.volume);
            match b.out {
                Some(Outlet::Basin(o)) => {
                    let o = &mut self.basins[o];
                    o.volume += v;
                    o.level = o.level_for(o.volume);
                }
                Some(Outlet::Sea) => self.stats.sea_cells += v,
                _ => self.stats.away_cells += v,
            }
        }
    }

    /// A basin's outlet (`shallow.ts:outlet`): its depression up to its pass (a flood from its shore by the lowest ground first: the
    /// first column lower than the highest crossed is over the pass), its columns joined to its region (it fills them as it rises),
    /// then the steepest descent from there to where its water goes: another basin, the sea, else a hollow made a basin (its own
    /// outlet found in turn), away after 20 000 columns or `limit` columns of depression without a pass.
    fn outlet<G: Ground + ?Sized>(&mut self, bi: usize, limit: usize, ground: &mut G) {
        self.basins[bi].linked = true;
        let key = |x: i32, z: i32| (x as i64 + 1_048_576) * 2_097_152 + (z as i64 + 1_048_576);
        let mut seen: FxHashSet<i64> = FxHashSet::default();
        let mut heap = Heap { g: Vec::with_capacity(1024), x: Vec::with_capacity(1024), z: Vec::with_capacity(1024) };
        let ring = |x: i32, z: i32, b: &Basin, heap: &mut Heap, seen: &mut FxHashSet<i64>, ground: &mut G| {
            for (p, q) in around(x, z) {
                let k = key(p, q);
                if seen.contains(&k) || b.has(p, q) {
                    continue;
                }
                seen.insert(k);
                heap.push(ground.ground(p, q), p, q);
            }
        };
        // (the shore: the columns beside its region)
        {
            let b = &self.basins[bi];
            for (&(tx, tz), m) in b.region.iter() {
                for i in 0..256 {
                    if m[i >> 5] & (1 << (i & 31)) != 0 {
                        ring(tx * 16 + (i & 15) as i32, tz * 16 + (i >> 4) as i32, b, &mut heap, &mut seen, ground);
                    }
                }
            }
        }
        let mut water = self.basins[bi].level;
        let mut descent: Option<(i32, i32)> = None;
        self.basins[bi].pass = self.basins[bi].seed;
        // (over the pass once 25 cm under the highest ground crossed: a bump of the shore was taken for the pass)
        let mut band: Vec<(i32, i32, f64)> = Vec::new();
        let over = 0.25 / self.config.cell;
        while !heap.g.is_empty() && seen.len() < limit {
            let (g, x, z) = heap.pop();
            if g < water - over {
                descent = Some((x, z));
                break;
            }
            if g >= water {
                water = g;
                self.basins[bi].pass = [x, z];
            }
            band.push((x, z, g));
            ring(x, z, &self.basins[bi], &mut heap, &mut seen, ground);
        }
        let Some((mut x, mut z)) = descent else { return };
        {
            let b = &mut self.basins[bi];
            b.spill = water;
            // (its depression's columns under the pass: its region, filled as it rises)
            for &(u, w, g) in &band {
                if g < water {
                    b.add(u, w);
                    b.count(g, None);
                    b.changed_tiles.insert((u >> 4, w >> 4));
                }
            }
            b.sent = false;
        }
        self.mark_all(bi);
        // The steepest descent from over the pass.
        for _ in 0..20_000 {
            if let Some(other) = (0..self.basins.len()).find(|&o| o != bi && self.basins[o].has(x, z)) {
                // (a cycle, two hollows overflowing into each other: on to the sea, else away)
                let mut o = Some(other);
                let mut k = 0;
                while k < 256 {
                    let Some(oi) = o else { break };
                    match self.basins[oi].out {
                        Some(Outlet::Basin(next)) => o = if next == bi { None } else { Some(next) },
                        _ => k = 256,
                    }
                    k += 1;
                }
                self.basins[bi].out = Some(if o.is_some() {
                    Outlet::Basin(other)
                } else if self.sea_level_cells.is_some() {
                    Outlet::Sea
                } else {
                    Outlet::Away
                });
                return;
            }
            if let Some(sea) = self.sea_level_cells {
                let at_sea = match ground.sea_at(x, z) {
                    Some(s) => s,
                    None => ground.ground(x, z) < sea,
                };
                if at_sea {
                    self.basins[bi].out = Some(Outlet::Sea);
                    return;
                }
            }
            let g = ground.ground(x, z);
            // (the steepest: the drop over the step's length, a diagonal's divided by √2)
            let (mut best, mut bx, mut bz) = (0.0f64, x, z);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    let slope = (g - ground.ground(x + dx, z + dz)) / if dx != 0 && dz != 0 { std::f64::consts::SQRT_2 } else { 1.0 };
                    if slope > best {
                        best = slope;
                        bx = x + dx;
                        bz = z + dz;
                    }
                }
            }
            if bx == x && bz == z {
                // (a hollow: a basin from this column alone, its depression and outlet found in turn by the pass search; a flat
                // taken for a hollow and flooded at its height drowned the whole valley under it)
                let hollow = if self.basins.len() < 200 { self.add_basin(x, z, g + 0.01, 1, ground) } else { None };
                if let Some(h) = hollow {
                    self.basins[h].hollow = true;
                }
                self.basins[bi].out = Some(hollow.map_or(Outlet::Away, Outlet::Basin));
                return;
            }
            x = bx;
            z = bz;
        }
        self.basins[bi].out = Some(Outlet::Away);
    }

    /// The basins for the page (`shallow.ts:takeBasins`; `all`: everything again): a new one with all its tiles (their columns and
    /// grounds), then its level when it changed and the tiles whose ground changed; then the pockets as basins (their columns with
    /// cells, their lowest cells as grounds and their highest as roofs; one joined to another sunk out of sight, its id given again).
    pub fn take_basins<G: Ground + ?Sized>(&mut self, all: bool, ground: &mut G) -> Vec<BasinMessage> {
        let mut out = Vec::new();
        for b in self.basins.iter_mut() {
            let whole = all || !b.sent;
            let keys: Vec<(i32, i32)> = if whole { b.region.keys().copied().collect() } else { b.changed_tiles.to_vec() };
            // (its level sent again when it moved by more than `seen`; never sent: NaN, sent)
            if !whole && keys.is_empty() && (b.level - b.sent_level).abs() * self.config.cell <= self.seen_m {
                continue;
            }
            let tiles = keys
                .iter()
                .map(|&k| {
                    let m = *b.region.get(&k).unwrap();
                    let t = self.tiles.get(&k);
                    let mut g = Box::new([0.0f32; 256]);
                    for i in 0..256 {
                        if m[i >> 5] & (1 << (i & 31)) != 0 {
                            g[i] = match t {
                                Some(t) => t.ground[i] as f32,
                                None => ground.ground(k.0 * 16 + (i & 15) as i32, k.1 * 16 + (i >> 4) as i32) as f32,
                            };
                        }
                    }
                    BasinTileMessage { key: k, mask: m, ground: g, roof: None }
                })
                .collect();
            out.push(BasinMessage { id: b.id, level: b.level, hollow: b.hollow, tiles });
            b.sent = true;
            b.sent_level = b.level;
            b.changed_tiles.clear();
        }
        self.pockets.take_messages(all, self.config.cell, self.seen_m, &mut out);
        out
    }

    /// Whether column `(x, z)` is the sea's (`shallow.ts:seaColumn`; its tile made).
    pub fn sea_column<G: Ground + ?Sized>(&mut self, x: i32, z: i32, ground: &mut G) -> bool {
        self.ensure_tile(x >> 4, z >> 4, ground).basin[col_index(x, z)] == SEA
    }

    /// The top of a column's water (cells; `shallow.ts:top`), minus infinity under `FEED`: the sea's level for its columns, a
    /// basin's, else ground and depth (a column without its tile: dry, unless the sea's).
    pub fn top<G: Ground + ?Sized>(&mut self, x: i32, z: i32, ground: &mut G) -> f64 {
        let key = (x >> 4, z >> 4);
        if !self.tiles.contains_key(&key) {
            if self.sea_level_cells.is_some() && ground.sea_at(x, z) == Some(true) {
                self.ensure_tile(key.0, key.1, ground);
            } else {
                return f64::NEG_INFINITY;
            }
        }
        let t = &self.tiles[&key];
        let i = col_index(x, z);
        match t.basin[i] {
            SEA => self.sea_level_cells.unwrap_or(0.0),
            0 => {
                if t.depth[i] > crate::shallow::FEED {
                    t.ground[i] + t.depth[i]
                } else {
                    f64::NEG_INFINITY
                }
            }
            b => js_max(t.ground[i], self.basins[b as usize - 1].level),
        }
    }

    /// Water given to a column (a pocket draining; `shallow.ts:give`): to the sea without end, to a basin's volume, else the
    /// column's depth (its tiles woken).
    pub fn give<G: Ground + ?Sized>(&mut self, x: i32, z: i32, amount: f64, ground: &mut G) {
        let i = col_index(x, z);
        let b = self.ensure_tile(x >> 4, z >> 4, ground).basin[i];
        match b {
            SEA => self.stats.sea_cells += amount,
            0 => {
                self.tiles.get_mut(&(x >> 4, z >> 4)).unwrap().depth[i] += amount;
                self.stats.amount_cells += amount;
                self.wake_col(x, z);
            }
            b => {
                let b = &mut self.basins[b as usize - 1];
                b.volume += amount;
                b.level = b.level_for(b.volume);
            }
        }
    }

    /// Water taken from a column (a pocket's mouth; `shallow.ts:take`): the sea's without end, a basin's from its volume.
    pub fn take<G: Ground + ?Sized>(&mut self, x: i32, z: i32, amount: f64, ground: &mut G) {
        let i = col_index(x, z);
        let b = self.ensure_tile(x >> 4, z >> 4, ground).basin[i];
        match b {
            SEA => self.stats.sea_cells -= amount,
            0 => {
                let t = self.tiles.get_mut(&(x >> 4, z >> 4)).unwrap();
                let v = js_min(amount, t.depth[i]);
                t.depth[i] -= v;
                self.stats.amount_cells -= v;
                self.wake_col(x, z);
            }
            b => {
                let b = &mut self.basins[b as usize - 1];
                b.volume -= amount;
                b.level = b.level_for(b.volume);
            }
        }
    }
}
