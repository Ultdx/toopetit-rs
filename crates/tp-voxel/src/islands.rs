//! The island search after cells are removed, bounded (`volume.ts:detachedIslands` with its `limit`, G5 and session 87): what a
//! regional object's search runs (a building of the big city, a player's construction), reading its volume through its bricks as they
//! are generated (`RegionalVolume.get`, `uniformAt`).
//!
//! One breadth-first search starts from each solid neighbour of the removed cells; searches that meet are merged. The work stops as soon
//! as a single search is still open: every finished one is a closed island, the open one the (possibly huge) rest of the object. Uniform
//! bricks are single nodes (always connected inside). `limit`: the items explored at most (a cell, or a uniform brick), looked at between
//! two searches too: past it nothing detaches this time ([`Islands::limited`]).

use rustc_hash::FxHashMap;
use tp_math::IVec3;

use crate::brick::{BRICK_CELLS, BrickKey};
use crate::volume::{Regional, SparseVolume};

/// What [`detached_islands_limited`] reads: a volume's cells and bricks (a regional one generating what it is asked).
pub trait IslandReader {
    fn dims(&self) -> IVec3;
    /// Cell `(x, y, z)`'s matter, 0 outside.
    fn get(&mut self, x: i32, y: i32, z: i32) -> u8;
    /// The matter of brick `key` when uniform, 0 otherwise (empty or detailed).
    fn uniform_at(&mut self, key: BrickKey) -> u8;
    /// The cells of brick `key` when detailed (read after [`uniform_at`](Self::uniform_at) on it).
    fn cells(&self, key: BrickKey) -> Option<&[u8; BRICK_CELLS]>;
}

impl IslandReader for SparseVolume {
    fn dims(&self) -> IVec3 {
        self.dims
    }
    fn get(&mut self, x: i32, y: i32, z: i32) -> u8 {
        SparseVolume::get(self, x, y, z)
    }
    fn uniform_at(&mut self, key: BrickKey) -> u8 {
        SparseVolume::uniform_at(self, key)
    }
    fn cells(&self, key: BrickKey) -> Option<&[u8; BRICK_CELLS]> {
        self.bricks.get(&key).map(|b| &*b.cells)
    }
}

/// A regional volume read by an island search: each brick generated as it is read (`RegionalVolume.get`, `uniformAt`).
pub struct RegionalReader<'a> {
    pub regional: &'a mut Regional,
    pub volume: &'a mut SparseVolume,
}

impl IslandReader for RegionalReader<'_> {
    fn dims(&self) -> IVec3 {
        self.volume.dims
    }
    fn get(&mut self, x: i32, y: i32, z: i32) -> u8 {
        self.regional.get(self.volume, x, y, z)
    }
    fn uniform_at(&mut self, key: BrickKey) -> u8 {
        self.regional.ensure(self.volume, key);
        self.volume.uniform_at(key)
    }
    fn cells(&self, key: BrickKey) -> Option<&[u8; BRICK_CELLS]> {
        self.volume.bricks.get(&key).map(|b| &*b.cells)
    }
}

/// The closed islands of a search (`Islands`): each a list of `[x, y, z, matter]` (voxels), the searches left open, and whether it
/// stopped at its limit (then nothing is closed).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Islands {
    pub closed: Vec<Vec<[i32; 4]>>,
    pub open_count: usize,
    pub limited: bool,
}

#[derive(Default)]
struct Search {
    // (flat: x, y, z, m per item; m < 0 a uniform brick of matter −m, x, y, z in bricks)
    queue: Vec<i32>,
    head: usize,
    entries: Vec<i32>,
    done: bool,
}

const OFFSETS: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

struct State {
    searches: Vec<Search>,
    parent: Vec<usize>,
    // (the search that reached a uniform brick, by its key)
    visited: FxHashMap<u32, usize>,
    // (the search + 1 that reached each cell of a brick, 0 none)
    owners: FxHashMap<u32, Box<[u32; BRICK_CELLS]>>,
}

#[inline]
fn brick_key(x: i32, y: i32, z: i32) -> u32 {
    (x as u32) | ((y as u32) << 10) | ((z as u32) << 20)
}

#[inline]
fn cell_index(x: i32, y: i32, z: i32) -> usize {
    ((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize
}

impl State {
    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    /// The search that reached item `(x, y, z, m)`, if any.
    fn owner_of(&self, x: i32, y: i32, z: i32, m: i32) -> Option<usize> {
        if m < 0 {
            return self.visited.get(&brick_key(x, y, z)).copied();
        }
        let o = self.owners.get(&brick_key(x >> 4, y >> 4, z >> 4)).map_or(0, |c| c[cell_index(x, y, z)]);
        (o != 0).then(|| o as usize - 1)
    }

    fn mark(&mut self, x: i32, y: i32, z: i32, m: i32, id: usize) {
        if m < 0 {
            self.visited.insert(brick_key(x, y, z), id);
        } else {
            self.owners.entry(brick_key(x >> 4, y >> 4, z >> 4)).or_insert_with(|| Box::new([0; BRICK_CELLS]))
                [cell_index(x, y, z)] = id as u32 + 1;
        }
    }

    /// Item `(x, y, z, m)` reached by search `i` (a new search when `None`): a cell of matter `m`, or a uniform brick of matter `−m`.
    fn reach(&mut self, i: Option<usize>, x: i32, y: i32, z: i32, m: i32) {
        let Some(owner) = self.owner_of(x, y, z, m) else {
            let id = i.unwrap_or(self.searches.len());
            if i.is_none() {
                self.parent.push(id);
                self.searches.push(Search::default());
            }
            self.mark(x, y, z, m, id);
            self.searches[id].queue.extend_from_slice(&[x, y, z, m]);
            return;
        };
        let Some(i) = i else { return };
        let other = self.find(owner);
        if other == i {
            return;
        }
        // (the other search merged into this one, the smaller arrays copied)
        self.parent[other] = i;
        let mut o = std::mem::take(&mut self.searches[other]);
        let s = &mut self.searches[i];
        if o.queue.len() - o.head > s.queue.len() - s.head {
            let q = std::mem::take(&mut s.queue);
            let h = s.head;
            s.queue = std::mem::take(&mut o.queue);
            s.head = o.head;
            s.queue.extend_from_slice(&q[h..]);
        } else {
            s.queue.extend_from_slice(&o.queue[o.head..]);
        }
        if o.entries.len() > s.entries.len() {
            o.entries.extend_from_slice(&s.entries);
            s.entries = std::mem::take(&mut o.entries);
        } else {
            s.entries.extend_from_slice(&o.entries);
        }
        // (the other's own flags stay: `done` as it was)
        self.searches[other].done = o.done;
    }
}

/// The islands cut off around the `removed` cells of the volume `v` reads (`detachedIslands(volume, removed, finishAll, null, limit)`):
/// every closed island when `finish_all`, else until a single search is left open; nothing past `limit` items explored.
pub fn detached_islands_limited(v: &mut impl IslandReader, removed: &[IVec3], finish_all: bool, limit: usize) -> Islands {
    let dims = v.dims();
    let (ex, ey, ez) = ((dims.x + 15) >> 4, (dims.y + 15) >> 4, (dims.z + 15) >> 4);
    let mut st = State { searches: Vec::new(), parent: Vec::new(), visited: FxHashMap::default(), owners: FxHashMap::default() };
    // (the matter of brick (bx, by, bz) when uniform, 0 when detailed, empty or outside)
    let whole = |v: &mut dyn FnMut(BrickKey) -> u8, bx: i32, by: i32, bz: i32| -> u8 {
        if bx >= 0 && by >= 0 && bz >= 0 && bx < ex && by < ey && bz < ez {
            v(BrickKey::new(bx as u32, by as u32, bz as u32))
        } else {
            0
        }
    };
    macro_rules! reach_voxel {
        ($i:expr, $x:expr, $y:expr, $z:expr, $m:expr) => {{
            let (x, y, z, m) = ($x, $y, $z, $m);
            let u = whole(&mut |k| v.uniform_at(k), x >> 4, y >> 4, z >> 4);
            if u != 0 { st.reach($i, x >> 4, y >> 4, z >> 4, -(u as i32)) } else { st.reach($i, x, y, z, m as i32) }
        }};
    }
    for r in removed {
        for o in OFFSETS {
            let (x, y, z) = (r.x + o[0], r.y + o[1], r.z + o[2]);
            let m = v.get(x, y, z);
            if m != 0 {
                reach_voxel!(None, x, y, z, m);
            }
        }
    }
    // Seeds touching each other are one piece: joined before exploring (the seeds line the removed region, a hole through a wall is
    // then one search and nothing to explore).
    let n = st.searches.len();
    for i in 0..n {
        let q = &st.searches[i].queue;
        if q.len() < 4 || q[3] < 0 {
            continue;
        }
        let (x, y, z) = (q[0], q[1], q[2]);
        for o in OFFSETS {
            let (xx, yy, zz) = (x + o[0], y + o[1], z + o[2]);
            let mm = v.get(xx, yy, zz);
            if mm == 0 {
                continue;
            }
            let u = whole(&mut |k| v.uniform_at(k), xx >> 4, yy >> 4, zz >> 4);
            let owner =
                if u != 0 { st.owner_of(xx >> 4, yy >> 4, zz >> 4, -(u as i32)) } else { st.owner_of(xx, yy, zz, mm as i32) };
            let Some(owner) = owner else { continue };
            let r = st.find(i);
            if st.find(owner) != r {
                if u != 0 {
                    st.reach(Some(r), xx >> 4, yy >> 4, zz >> 4, -(u as i32));
                } else {
                    st.reach(Some(r), xx, yy, zz, mm as i32);
                }
            }
        }
    }
    // Roots of the searches still open, compacted after every round.
    let mut active: Vec<usize> = (0..st.searches.len()).filter(|&i| !st.searches[i].done).collect();
    let mut explored = 0usize;
    while active.len() > if finish_all { 0 } else { 1 } {
        if explored > limit {
            return Islands { closed: Vec::new(), open_count: active.len(), limited: true };
        }
        for &i in &active {
            // (the limit looked at between two searches too)
            if explored > limit {
                return Islands { closed: Vec::new(), open_count: active.len(), limited: true };
            }
            if st.find(i) != i || st.searches[i].done {
                continue;
            }
            let mut budget = 0;
            while budget < 256 && st.searches[i].head < st.searches[i].queue.len() && st.find(i) == i {
                budget += 1;
                let s = &mut st.searches[i];
                let h = s.head;
                let (x, y, z, m) = (s.queue[h], s.queue[h + 1], s.queue[h + 2], s.queue[h + 3]);
                s.head += 4;
                s.entries.extend_from_slice(&[x, y, z, m]);
                explored += 1;
                if m > 0 {
                    for o in OFFSETS {
                        let (xx, yy, zz) = (x + o[0], y + o[1], z + o[2]);
                        let mm = v.get(xx, yy, zz);
                        if mm != 0 {
                            reach_voxel!(Some(i), xx, yy, zz, mm);
                        }
                    }
                } else {
                    // A uniform brick: the brick beside each face (one link when uniform), else the matter of its face cells against
                    // this one (all solid).
                    for o in OFFSETS {
                        let (dx, dy, dz) = (o[0], o[1], o[2]);
                        let (bx, by, bz) = (x + dx, y + dy, z + dz);
                        if bx < 0 || by < 0 || bz < 0 || bx >= ex || by >= ey || bz >= ez {
                            continue;
                        }
                        let u = whole(&mut |k| v.uniform_at(k), bx, by, bz);
                        if u != 0 {
                            st.reach(Some(i), bx, by, bz, -(u as i32));
                            continue;
                        }
                        let Some(cells) = v.cells(BrickKey::new(bx as u32, by as u32, bz as u32)) else { continue };
                        for p in 0..16 {
                            for q in 0..16 {
                                // (the face cell of the neighbour: the fixed axis on the side touching this brick)
                                let cx = if dx != 0 { if dx > 0 { 0 } else { 15 } } else { p };
                                let cy = if dy != 0 {
                                    if dy > 0 { 0 } else { 15 }
                                } else if dx != 0 {
                                    p
                                } else {
                                    q
                                };
                                let cz = if dz != 0 { if dz > 0 { 0 } else { 15 } } else { q };
                                let mm = cells[(cx + 16 * cy + 256 * cz) as usize];
                                if mm != 0 {
                                    st.reach(Some(i), bx * 16 + cx, by * 16 + cy, bz * 16 + cz, mm as i32);
                                }
                            }
                        }
                    }
                }
            }
            if st.find(i) == i && st.searches[i].head >= st.searches[i].queue.len() {
                let s = &mut st.searches[i];
                s.done = true;
                s.queue = Vec::new();
                s.head = 0;
            }
        }
        let mut next = Vec::with_capacity(active.len());
        for &i in &active {
            if st.find(i) == i && !st.searches[i].done {
                next.push(i);
            }
        }
        active = next;
    }
    let mut out = Islands::default();
    for i in 0..st.searches.len() {
        if st.find(i) != i {
            continue;
        }
        let s = &st.searches[i];
        if !s.done {
            out.open_count += 1;
            continue;
        }
        // Bricks back to their cells.
        let mut cells: Vec<[i32; 4]> = Vec::new();
        for e in s.entries.chunks_exact(4) {
            if e[3] > 0 {
                cells.push([e[0], e[1], e[2], e[3]]);
            } else {
                for c in 0..BRICK_CELLS as i32 {
                    cells.push([e[0] * 16 + (c & 15), e[1] * 16 + ((c >> 4) & 15), e[2] * 16 + (c >> 8), -e[3]]);
                }
            }
        }
        out.closed.push(cells);
    }
    out
}
