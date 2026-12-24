//! The pieces cut off around removed cells, part of brick by part of brick (`volume.ts`: `brickParts`, `volumeParts`, `PartSearch`,
//! `partIslands`, `partCells`; `voxel-world.ts`: `partCount`, `partPiece`; phase 29.4).
//!
//! A brick's matter is split into its connected parts (6 neighbours), each with its cells' count and, per face, the face's cells as 256
//! bits: two parts of neighbouring bricks touch when their facing masks share a bit. The searches from each side of a cut go in turns,
//! 16 parts each, and stop when one side is left open (`finish_all`: every one to its end): the cost follows the bricks of the smaller
//! side, not its cells (a palm cut at its foot explored 130 000 cells by cells, its stump is some forty brick parts).
//!
//! A node is a brick's key times 65 536 plus a part's label (from 1). The order of the seeds, of their six neighbours, of the turns and
//! of the joins is the oracle's: it decides which side is left open.

use std::sync::{Arc, OnceLock};

use glam::IVec3;
use rustc_hash::FxHashMap;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

/// The connected parts of a brick's matter (`BrickParts`): a label per cell (0 air), their number, their cells' counts and their faces
/// (8 words at `(label − 1) · 48 + face · 8`, faces x−, x+, y−, y+, z−, z+; bit `u + 16 v`, u and v the two other axes in order).
#[derive(Debug, Clone)]
pub struct BrickParts {
    pub labels: Box<[u16; BRICK_CELLS]>,
    pub n: usize,
    pub counts: Vec<i32>,
    pub faces: Vec<u32>,
}

/// A brick of one matter: one part, every face whole (`FULL_PARTS`).
fn full_parts() -> Arc<BrickParts> {
    static FULL: OnceLock<Arc<BrickParts>> = OnceLock::new();
    Arc::clone(FULL.get_or_init(|| {
        Arc::new(BrickParts { labels: Box::new([1; BRICK_CELLS]), n: 1, counts: vec![4096], faces: vec![u32::MAX; 48] })
    }))
}

/// The 16 cells of a row that hold matter, a bit each.
#[inline]
fn row_bits(row: &[u8]) -> u16 {
    let half = |b: &[u8]| {
        let w = u64::from_le_bytes(b.try_into().unwrap());
        // (the high bit of each byte that is not 0, then the eight brought together)
        let set = (((w & 0x7f7f_7f7f_7f7f_7f7f) + 0x7f7f_7f7f_7f7f_7f7f) | w) & 0x8080_8080_8080_8080;
        ((set >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u16
    };
    half(&row[..8]) | half(&row[8..16]) << 8
}

/// The parts of a brick's cells (`brickParts`), labelled in the order of their first cell: run of cells by run of cells, each joined to those it touches in the rows
/// before (cell by cell, a tree cut through took 40 ms to read).
pub fn brick_parts(cells: &[u8; BRICK_CELLS]) -> BrickParts {
    // (a run: its row, its cells, the run it goes with: always one before it, so that a part's first run is its root)
    let mut runs: Vec<(u16, u16, u16)> = Vec::with_capacity(512);
    let mut first = [0u16; 257];
    fn root(runs: &mut [(u16, u16, u16)], mut i: u16) -> u16 {
        while runs[i as usize].2 != i {
            let up = runs[runs[i as usize].2 as usize].2;
            runs[i as usize].2 = up;
            i = up;
        }
        i
    }
    for row in 0..256usize {
        first[row] = runs.len() as u16;
        let mut bits = row_bits(&cells[16 * row..16 * row + 16]) as u32;
        while bits != 0 {
            let x = bits.trailing_zeros();
            let run = ((1u32 << (bits >> x).trailing_ones()) - 1) << x;
            bits &= !run;
            let me = runs.len() as u16;
            runs.push((row as u16, run as u16, me));
            for (ok, before) in [(row & 15 != 0, row.wrapping_sub(1)), (row >= 16, row.wrapping_sub(16))] {
                if !ok {
                    continue;
                }
                for k in first[before]..first[before + 1] {
                    if runs[k as usize].1 & run as u16 != 0 {
                        let (a, b) = (root(&mut runs, k), root(&mut runs, me));
                        runs[a.max(b) as usize].2 = a.min(b);
                    }
                }
            }
        }
        first[row + 1] = runs.len() as u16;
    }
    let mut labels = Box::new([0u16; BRICK_CELLS]);
    let mut counts: Vec<i32> = Vec::new();
    let mut faces: Vec<u32> = Vec::new();
    let mut label_of = vec![0u16; runs.len()];
    for i in 0..runs.len() {
        let (row, bits, _) = runs[i];
        let r = root(&mut runs, i as u16) as usize;
        if r == i {
            counts.push(0);
            faces.resize(counts.len() * 48, 0);
            label_of[i] = counts.len() as u16;
        }
        let l = label_of[r];
        let (row, x, n) = (row as usize, bits.trailing_zeros() as usize, bits.count_ones() as usize);
        labels[16 * row + x..16 * row + x + n].fill(l);
        counts[l as usize - 1] += n as i32;
        let faces = &mut faces[(l as usize - 1) * 48..];
        let (y, z) = (row & 15, row >> 4);
        if bits & 1 != 0 {
            faces[row >> 5] |= 1 << (row & 31);
        }
        if bits >> 15 != 0 {
            faces[8 + (row >> 5)] |= 1 << (row & 31);
        }
        for (on, face, line) in [(y == 0, 2, z), (y == 15, 3, z), (z == 0, 4, y), (z == 15, 5, y)] {
            if on {
                faces[face * 8 + (line >> 1)] |= u32::from(bits) << (16 * (line & 1));
            }
        }
    }
    BrickParts { labels, n: counts.len(), counts, faces }
}

/// The parts already read by one search, by brick (`memo`).
pub type PartsMemo = FxHashMap<u32, Option<Arc<BrickParts>>>;

/// The parts of brick `key` of `v` (`volumeParts`): a uniform brick one part, an absent one none.
pub fn volume_parts(v: &SparseVolume, key: BrickKey, memo: &mut PartsMemo) -> Option<Arc<BrickParts>> {
    if let Some(p) = memo.get(&key.0) {
        return p.clone();
    }
    let p = if v.uniform_at(key) != 0 {
        Some(full_parts())
    } else {
        v.bricks.get(&key).map(|b| Arc::new(brick_parts(&b.cells)))
    };
    memo.insert(key.0, p.clone());
    p
}

/// `f` of each of `items` on every thread (one on the web), `least` at a time, in their order.
pub fn on_threads<T: Sync, R: Send>(items: &[T], least: usize, f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        items.par_iter().with_min_len(least).map(f).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = least;
        items.iter().map(f).collect()
    }
}

/// The parts of every brick of `v`, read on every thread.
pub fn read_parts(v: &SparseVolume) -> PartsMemo {
    let bricks: Vec<_> = v.bricks.iter().collect();
    let parts = on_threads(&bricks, 8, |(_, b)| Arc::new(brick_parts(&b.cells)));
    let mut memo: PartsMemo = bricks.iter().zip(parts).map(|((k, _), p)| (k.0, Some(p))).collect();
    memo.extend(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| (e.0.0, Some(full_parts()))));
    memo
}

/// A node: a brick's key times 65 536 plus a part's label.
#[inline]
pub fn node_of(key: BrickKey, label: u16) -> u64 {
    key.0 as u64 * 65536 + label as u64
}

#[inline]
pub fn split(node: u64) -> (BrickKey, u16) {
    (BrickKey((node / 65536) as u32), (node % 65536) as u16)
}

/// The pieces a search found (`PartIslands`): each closed one's nodes, how many sides were left open, the parts explored.
#[derive(Debug, Clone, Default)]
pub struct PartIslands {
    pub closed: Vec<Vec<u64>>,
    pub open_count: usize,
    pub limited: bool,
    pub explored: usize,
}

struct Search {
    queue: Vec<u64>,
    head: usize,
    nodes: Vec<u64>,
    done: bool,
}

/// The search of `partIslands`, untimed (`PartSearch.step()` without its milliseconds).
pub struct PartSearch<'a> {
    volume: &'a SparseVolume,
    seeds: &'a [IVec3],
    pub memo: PartsMemo,
    finish_all: bool,
    limit: usize,
    explored: usize,
    owner: FxHashMap<u64, usize>,
    searches: Vec<Search>,
    parent: Vec<usize>,
}

/// The six neighbours of a removed cell, in the oracle's order (`AROUND`).
const AROUND: [IVec3; 6] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z];

impl<'a> PartSearch<'a> {
    pub fn new(volume: &'a SparseVolume, seeds: &'a [IVec3], finish_all: bool, limit: usize) -> Self {
        Self {
            volume,
            seeds,
            memo: PartsMemo::default(),
            finish_all,
            limit,
            explored: 0,
            owner: FxHashMap::default(),
            searches: Vec::new(),
            parent: Vec::new(),
        }
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            let g = self.parent[self.parent[i]];
            self.parent[i] = g;
            i = g;
        }
        i
    }

    /// Node `node` reached by search `i` (`None`: a new search from a seed).
    fn reach(&mut self, i: Option<usize>, node: u64) {
        let Some(&o) = self.owner.get(&node) else {
            let id = match i {
                Some(i) => i,
                None => {
                    let id = self.searches.len();
                    self.parent.push(id);
                    self.searches.push(Search { queue: Vec::new(), head: 0, nodes: Vec::new(), done: false });
                    id
                }
            };
            self.owner.insert(node, id);
            self.searches[id].queue.push(node);
            return;
        };
        let Some(i) = i else { return };
        let other = self.find(o);
        if other == i {
            return;
        }
        // (the other search joins this one: its nodes and the rest of its queue)
        self.parent[other] = i;
        let b = std::mem::replace(&mut self.searches[other], Search { queue: Vec::new(), head: 0, nodes: Vec::new(), done: true });
        let a = &mut self.searches[i];
        a.queue.extend_from_slice(&b.queue[b.head..]);
        a.nodes.extend_from_slice(&b.nodes);
    }

    /// The parts the sides left open have reached, once the search has run.
    pub fn open_nodes(&self) -> impl Iterator<Item = u64> + '_ {
        let open = self.searches.iter().enumerate().filter(|(i, s)| self.parent[*i] == *i && !s.done).map(|(_, s)| s);
        open.flat_map(|s| s.nodes.iter().chain(&s.queue[s.head..]).copied())
    }

    /// The search to its end (`step()`): its closed pieces and the sides left open.
    pub fn run(&mut self) -> PartIslands {
        let v = self.volume;
        let ex = (v.dims.x + 15) >> 4;
        let ey = (v.dims.y + 15) >> 4;
        let ez = (v.dims.z + 15) >> 4;
        // (the bricks last read: a cut's cells come side by side)
        let mut near: [(u32, Option<Arc<BrickParts>>); 8] = std::array::from_fn(|_| (u32::MAX, None));
        let mut last = u64::MAX;
        for r in 0..self.seeds.len() {
            let s = self.seeds[r];
            for d in AROUND {
                let p = s + d;
                if p.cmplt(IVec3::ZERO).any() || p.cmpge(v.dims).any() {
                    continue;
                }
                let key = BrickKey::from_voxel(p.x, p.y, p.z);
                let slot = &mut near[((key.0 ^ (key.0 >> 10) ^ (key.0 >> 20)) & 7) as usize];
                if slot.0 != key.0 {
                    *slot = (key.0, volume_parts(v, key, &mut self.memo));
                }
                let label = slot.1.as_ref().map_or(0, |b| b.labels[((p.x & 15) + 16 * (p.y & 15) + 256 * (p.z & 15)) as usize]);
                let node = node_of(key, label);
                if label != 0 && node != last {
                    last = node;
                    self.reach(None, node);
                }
            }
        }
        let mut active: Vec<usize> = (0..self.searches.len()).collect();
        let keep = if self.finish_all { 0 } else { 1 };
        while active.len() > keep {
            if self.explored > self.limit {
                return PartIslands { closed: Vec::new(), open_count: active.len(), limited: true, explored: self.explored };
            }
            for at in 0..active.len() {
                let i = active[at];
                if self.find(i) != i {
                    continue;
                }
                let mut budget = 0;
                while budget < 16 && self.searches[i].head < self.searches[i].queue.len() && self.find(i) == i {
                    budget += 1;
                    let s = &mut self.searches[i];
                    let node = s.queue[s.head];
                    s.head += 1;
                    s.nodes.push(node);
                    self.explored += 1;
                    let (key, label) = split(node);
                    let [bx, by, bz] = key.coords().map(|c| c as i32);
                    let mine = volume_parts(v, key, &mut self.memo).expect("a node's brick has parts");
                    let base = (label as usize - 1) * 48;
                    for f in 0..6usize {
                        let nx = bx + if f == 0 { -1 } else if f == 1 { 1 } else { 0 };
                        let ny = by + if f == 2 { -1 } else if f == 3 { 1 } else { 0 };
                        let nz = bz + if f == 4 { -1 } else if f == 5 { 1 } else { 0 };
                        if nx < 0 || ny < 0 || nz < 0 || nx >= ex || ny >= ey || nz >= ez {
                            continue;
                        }
                        let key2 = BrickKey::new(nx as u32, ny as u32, nz as u32);
                        let Some(theirs) = volume_parts(v, key2, &mut self.memo) else { continue };
                        let a = base + f * 8;
                        let g = f ^ 1;
                        for q in 0..theirs.n {
                            let b = q * 48 + g * 8;
                            if (0..8).any(|w| mine.faces[a + w] & theirs.faces[b + w] != 0) {
                                let root = self.find(i);
                                self.reach(Some(root), node_of(key2, q as u16 + 1));
                            }
                        }
                    }
                }
                if self.find(i) == i && self.searches[i].head >= self.searches[i].queue.len() {
                    self.searches[i].done = true;
                }
            }
            let mut next = Vec::with_capacity(active.len());
            for &i in &active {
                if self.find(i) == i && !self.searches[i].done {
                    next.push(i);
                }
            }
            active = next;
        }
        let mut closed = Vec::new();
        let mut open_count = 0;
        for i in 0..self.searches.len() {
            if self.find(i) != i {
                continue;
            }
            if self.searches[i].done {
                closed.push(std::mem::take(&mut self.searches[i].nodes));
            } else {
                open_count += 1;
            }
        }
        PartIslands { closed, open_count, limited: false, explored: self.explored }
    }
}

/// The cells of parts (`partCells`): `[x, y, z, matter]`, node by node, each brick's cells in order.
pub fn part_cells(v: &SparseVolume, nodes: &[u64], memo: &mut PartsMemo) -> Vec<[i32; 4]> {
    let mut out = Vec::new();
    for &node in nodes {
        let (key, label) = split(node);
        let [bx, by, bz] = key.coords().map(|c| c as i32 * 16);
        let u = v.uniform_at(key);
        let parts = volume_parts(v, key, memo).expect("a node's brick has parts");
        let cells = if u != 0 { None } else { v.bricks.get(&key).map(|b| &b.cells) };
        for i in 0..BRICK_CELLS {
            if parts.labels[i] == label {
                let m = if u != 0 { u } else { cells.map_or(0, |c| c[i]) };
                out.push([bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32, m as i32]);
            }
        }
    }
    out
}

/// The cells of parts counted (`partCount`).
pub fn part_count(v: &SparseVolume, nodes: &[u64], memo: &mut PartsMemo) -> usize {
    let mut n = 0;
    for &node in nodes {
        let (key, label) = split(node);
        n += if v.uniform_at(key) != 0 {
            4096
        } else {
            volume_parts(v, key, memo).map_or(0, |p| p.counts[label as usize - 1] as usize)
        };
    }
    n
}

/// The bricks of parts as a piece's volume (`partPiece`): its box on whole bricks (`lo`, voxels), a whole brick as it is, a shared one
/// its part's cells; its cells' count and first matter.
pub struct PartPiece {
    pub lo: IVec3,
    pub dims: IVec3,
    pub bricks: Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>,
    pub uniform: Vec<(BrickKey, u8)>,
    pub count: u64,
    pub material: u8,
}

pub fn part_piece(v: &SparseVolume, nodes: &[u64], memo: &mut PartsMemo) -> PartPiece {
    let mut lo = IVec3::splat(i32::MAX);
    let mut hi = IVec3::splat(i32::MIN);
    // (the bricks in the order their first node comes, each with its labels)
    let mut order: Vec<BrickKey> = Vec::new();
    let mut labels: FxHashMap<u32, Vec<u16>> = FxHashMap::default();
    for &n in nodes {
        let (key, label) = split(n);
        let b = IVec3::from_array(key.coords().map(|c| c as i32 * 16));
        let e = labels.entry(key.0).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        if !e.contains(&label) {
            e.push(label);
        }
        lo = lo.min(b);
        hi = hi.max(b + IVec3::splat(16));
    }
    let dims = hi - lo;
    let mut piece = PartPiece { lo, dims, bricks: Vec::new(), uniform: Vec::new(), count: 0, material: 0 };
    for key in order {
        let [bx, by, bz] = key.coords().map(|c| c as i32);
        let k2 = BrickKey::new((bx - lo.x / 16) as u32, (by - lo.y / 16) as u32, (bz - lo.z / 16) as u32);
        let u = v.uniform_at(key);
        if u != 0 {
            piece.uniform.push((k2, u));
            piece.count += 4096;
            if piece.material == 0 {
                piece.material = u;
            }
            continue;
        }
        let Some(b) = v.bricks.get(&key) else { continue };
        let p = volume_parts(v, key, memo).expect("a node's brick has parts");
        let set = &labels[&key.0];
        if set.len() == p.n {
            // (every part of it: the brick as it is, copied)
            piece.count += p.counts.iter().map(|&c| c as u64).sum::<u64>();
            if piece.material == 0 {
                piece.material = b.cells.iter().copied().find(|&m| m != 0).unwrap_or(0);
            }
            piece.bricks.push((k2, b.cells.to_box()));
            continue;
        }
        let mut take = vec![false; p.n + 1];
        for &k in set {
            take[k as usize] = true;
        }
        let mut mine = Box::new([0u8; BRICK_CELLS]);
        for i in 0..BRICK_CELLS {
            if take[p.labels[i] as usize] {
                mine[i] = b.cells[i];
                piece.count += 1;
                if piece.material == 0 {
                    piece.material = b.cells[i];
                }
            }
        }
        piece.bricks.push((k2, mine));
    }
    piece
}

/// `f` with each part of the six bricks around that touches part `node` of `v` by a face.
pub fn joined(v: &SparseVolume, node: u64, memo: &mut PartsMemo, mut f: impl FnMut(u64)) {
    let (key, label) = split(node);
    let Some(mine) = volume_parts(v, key, memo) else { return };
    let base = (label as usize - 1) * 48;
    let b = IVec3::from_array(key.coords().map(|c| c as i32));
    for (i, d) in AROUND.iter().enumerate() {
        if mine.faces[base + i * 8..base + i * 8 + 8].iter().all(|w| *w == 0) {
            continue;
        }
        let n = b + *d;
        if n.min_element() < 0 || n.max_element() > 1023 {
            continue;
        }
        let k2 = BrickKey::new(n.x as u32, n.y as u32, n.z as u32);
        let Some(theirs) = volume_parts(v, k2, memo) else { continue };
        let (a, g) = (base + i * 8, i ^ 1);
        for q in 0..theirs.n {
            let other = q * 48 + g * 8;
            if (0..8).any(|w| mine.faces[a + w] & theirs.faces[other + w] != 0) {
                f(node_of(k2, q as u16 + 1));
            }
        }
    }
}

/// Every connected part of a volume: the nodes of each, by the lowest key met.
pub fn all_parts(v: &SparseVolume, memo: &mut PartsMemo) -> Vec<Vec<u64>> {
    let mut keys: Vec<BrickKey> = v.bricks.keys().copied().chain(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| *e.0)).collect();
    keys.sort_unstable();
    let mut met: rustc_hash::FxHashSet<u64> = Default::default();
    let mut out = Vec::new();
    for key in keys {
        let Some(parts) = volume_parts(v, key, memo) else { continue };
        for label in 1..=parts.n as u16 {
            if !met.insert(node_of(key, label)) {
                continue;
            }
            let mut nodes = vec![node_of(key, label)];
            let mut at = 0;
            while at < nodes.len() {
                let node = nodes[at];
                at += 1;
                joined(v, node, memo, |n| {
                    if met.insert(n) {
                        nodes.push(n);
                    }
                });
            }
            out.push(nodes);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same parts cell by cell, as the oracle floods them.
    fn by_cells(cells: &[u8; BRICK_CELLS]) -> BrickParts {
        let mut labels = Box::new([0u16; BRICK_CELLS]);
        let mut stack: Vec<usize> = Vec::with_capacity(BRICK_CELLS);
        let mut counts: Vec<i32> = Vec::new();
        let mut n: u16 = 0;
        for i in 0..BRICK_CELLS {
            if cells[i] == 0 || labels[i] != 0 {
                continue;
            }
            n += 1;
            labels[i] = n;
            let mut count = 0;
            stack.push(i);
            while let Some(c) = stack.pop() {
                let (x, y, z) = (c & 15, (c >> 4) & 15, c >> 8);
                count += 1;
                for (ok, d) in [(x > 0, c.wrapping_sub(1)), (x < 15, c + 1), (y > 0, c.wrapping_sub(16)), (y < 15, c + 16), (z > 0, c.wrapping_sub(256)), (z < 15, c + 256)] {
                    if ok && cells[d] != 0 && labels[d] == 0 {
                        labels[d] = n;
                        stack.push(d);
                    }
                }
            }
            counts.push(count);
        }
        let mut faces = vec![0u32; n as usize * 48];
        let mut bit = |l: u16, f: usize, b: usize| faces[(l as usize - 1) * 48 + f * 8 + (b >> 5)] |= 1 << (b & 31);
        for i in 0..BRICK_CELLS {
            let l = labels[i];
            if l == 0 {
                continue;
            }
            let (x, y, z) = (i & 15, (i >> 4) & 15, i >> 8);
            if x == 0 {
                bit(l, 0, y + 16 * z);
            }
            if x == 15 {
                bit(l, 1, y + 16 * z);
            }
            if y == 0 {
                bit(l, 2, x + 16 * z);
            }
            if y == 15 {
                bit(l, 3, x + 16 * z);
            }
            if z == 0 {
                bit(l, 4, x + 16 * y);
            }
            if z == 15 {
                bit(l, 5, x + 16 * y);
            }
        }
        BrickParts { labels, n: n as usize, counts, faces }
    }

    #[test]
    fn the_runs_make_the_parts_the_cells_do() {
        let mut seed = 7u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for case in 0..400 {
            let mut cells = [0u8; BRICK_CELLS];
            // (from nearly empty to nearly full, then thick shapes, walls and rods)
            for (i, c) in cells.iter_mut().enumerate() {
                let (x, y, z) = (i & 15, (i >> 4) & 15, i >> 8);
                let full = match case % 4 {
                    0 => next() % 100 < case / 4,
                    1 => (x / 3 + y / 2 + z / 4 + case as usize) % 2 == 0 && next() % 8 != 0,
                    2 => (x + case as usize) % 5 == 0 || (y == 7 && next() % 2 == 0) || (z == 15 && x > 3),
                    _ => (x * x + y * y + z * z) as u32 % (case + 2) < case / 2,
                };
                *c = if full { 1 + (next() % 255) as u8 } else { 0 };
            }
            let (a, b) = (brick_parts(&cells), by_cells(&cells));
            assert_eq!((a.n, &a.counts, &a.faces, &a.labels[..]), (b.n, &b.counts, &b.faces, &b.labels[..]), "case {case}");
        }
        // (how long both take, turn about, over a brick of leaves and one of wood)
        for (name, full) in [("leaves", 30u32), ("wood", 100)] {
            let cells: [u8; BRICK_CELLS] = std::array::from_fn(|_| u8::from(next() % 100 < full));
            let time = |f: &dyn Fn(&[u8; BRICK_CELLS]) -> BrickParts| {
                let t = std::time::Instant::now();
                (0..300).for_each(|_| drop(std::hint::black_box(f(std::hint::black_box(&cells)))));
                t.elapsed().as_secs_f64() * 1e6 / 300.0
            };
            let [a, b, c, d] = [time(&by_cells), time(&brick_parts), time(&by_cells), time(&brick_parts)];
            println!("a brick of {name}: {a:.1} µs by cells, {b:.1} by runs, {c:.1}, {d:.1}");
        }
        for m in [0u8, 9] {
            let (a, b) = (brick_parts(&[m; BRICK_CELLS]), by_cells(&[m; BRICK_CELLS]));
            assert_eq!((a.n, &a.counts, &a.faces, &a.labels[..]), (b.n, &b.counts, &b.faces, &b.labels[..]));
        }
    }
}
