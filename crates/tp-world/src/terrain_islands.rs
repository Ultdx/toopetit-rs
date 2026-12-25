//! Terrain cut off by an edit falls (the oracle's `terrainIslands`, `volume.ts`, and `detachClosed`, `voxel-world.ts`): after a
//! dig, a shot or a crater, the matter beside what was taken is searched for what still holds to the ground; a piece that does not
//! (an overhang cut off, a slab of snow-covered ground dug under) is taken out of its columns and falls.
//!
//! Held (`terrain.ts:islandView`): a cell in its column's solid run from the bottom, under a column's base, in an unloaded column or
//! beyond `ISLAND_REACH` columns of the edit (invariant 7: never air). The search goes by bricks: one never edited is a single node, an
//! edited one a node for each connected part of its matter ([`terrain_islands`]). It has no limit: searched cell by cell and given up past
//! 262 144 of them, a large slab cut off all around stayed in the air.

use std::rc::Rc;
use std::sync::Arc;

use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_voxel::{BRICK_CELLS, BrickKey, NodeContent, SparseVolume};

use crate::taken::{Run, Taken};
use crate::terrain_stream::TerrainStream;

/// Columns around the edit's own that a search may cross (`islandView(o, 3)`: 7 × 7 columns).
pub const ISLAND_REACH: i32 = 3;
/// Unknown matter or bedrock: solid, held (`islandView`'s 255).
pub const HELD: u8 = 255;

const OFFSETS: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

/// A brick as a search reads it: one matter for all its cells ([`HELD`]: unknown), or each of them.
#[derive(Clone, Copy)]
pub enum Cells<'a> {
    All(u8),
    Each(&'a [u8; BRICK_CELLS]),
}

impl Cells<'_> {
    #[inline]
    pub(crate) fn at(&self, i: usize) -> u8 {
        match self {
            Self::All(m) => *m,
            Self::Each(c) => c[i],
        }
    }
}

/// The terrain as a search reads it, in bricks and voxels of the terrain's frame (`TerrainField.islandView`).
pub trait IslandView<'a> {
    fn cells(&mut self, b: IVec3) -> Cells<'a>;
    /// Whether brick `b` was edited since it was generated, or cut by a crater: split into its connected parts.
    fn edited(&mut self, b: IVec3) -> bool;
    /// Whether cell `p` is in its column's solid run from the bottom, or unknown.
    fn anchored(&mut self, p: IVec3) -> bool;
    /// Whether brick `b` holds matter of such a run, or is unknown.
    fn brick_anchored(&mut self, b: IVec3) -> bool;
}

/// The connected parts of an edited brick's matter (`labelTerrainBrick`): a label a cell, numbered in the order of their first cell, and
/// each part's lowest cell in each voxel column (those of part `l` at `from[l]..from[l + 1]`).
struct Parts {
    labels: Box<[u16; BRICK_CELLS]>,
    from: Vec<u32>,
    lows: Vec<u16>,
}

/// What labelling a brick works in, kept from one to the next: its runs of matter (2 048 at most, every other cell).
struct Runs {
    span: Box<[(u8, u8); 2048]>,
    eq: Box<[u16; 2048]>,
    number: Box<[u16; 2048]>,
    /// The last voxel column each part was seen in.
    seen: Box<[u16; BRICK_CELLS + 1]>,
}

impl Default for Runs {
    fn default() -> Self {
        Self { span: Box::new([(0, 0); 2048]), eq: Box::new([0; 2048]), number: Box::new([0; 2048]), seen: Box::new([0; BRICK_CELLS + 1]) }
    }
}

fn root(eq: &mut [u16; 2048], mut a: u16) -> u16 {
    while eq[a as usize] != a {
        eq[a as usize] = eq[eq[a as usize] as usize];
        a = eq[a as usize];
    }
    a
}

impl Parts {
    fn of(c: &Cells, w: &mut Runs) -> Self {
        let mut labels = Box::new([0u16; BRICK_CELLS]);
        let Cells::Each(c) = c else {
            labels.fill(1);
            return Self::lows(labels, 1, w);
        };
        // (by runs of matter along x, each joined to those of the rows before it in y and z that it overlaps)
        let (mut first, mut runs) = ([0usize; 257], 0usize);
        for r in 0..256usize {
            first[r] = runs;
            let row: &[u8; 16] = c[r << 4..(r << 4) + 16].try_into().unwrap();
            if u128::from_ne_bytes(*row) == 0 {
                continue;
            }
            let mut x = 0;
            while x < 16 {
                if row[x] == 0 {
                    x += 1;
                    continue;
                }
                let from = x;
                while x < 16 && row[x] != 0 {
                    x += 1;
                }
                w.span[runs] = (from as u8, x as u8);
                w.eq[runs] = runs as u16;
                let before = [if r & 15 != 0 { first[r - 1]..first[r] } else { 0..0 }, if r >= 16 { first[r - 16]..first[r - 15] } else { 0..0 }];
                for q in before.into_iter().flatten() {
                    if (w.span[q].0 as usize) < x && w.span[q].1 as usize > from {
                        let (ra, rb) = (root(&mut w.eq, q as u16), root(&mut w.eq, runs as u16));
                        w.eq[ra.max(rb) as usize] = ra.min(rb);
                    }
                }
                runs += 1;
            }
        }
        first[256] = runs;
        w.number[..runs].fill(0);
        let mut parts = 0u16;
        for r in 0..256usize {
            for q in first[r]..first[r + 1] {
                let n = &mut w.number[root(&mut w.eq, q as u16) as usize];
                if *n == 0 {
                    parts += 1;
                    *n = parts;
                }
                labels[(r << 4) + w.span[q].0 as usize..(r << 4) + w.span[q].1 as usize].fill(*n);
            }
        }
        Self::lows(labels, parts as usize, w)
    }

    fn lows(labels: Box<[u16; BRICK_CELLS]>, n: usize, w: &mut Runs) -> Self {
        // A connected brick has only one list. Stop each column at its first
        // solid voxel, even when a cavity separates two spans of the same part.
        if n == 1 {
            let mut lows = Vec::with_capacity(256);
            for xz in 0..256 {
                let base = (xz & 15) + 256 * (xz >> 4);
                if let Some(y) = (0..16).find(|&y| labels[base + 16 * y] != 0) {
                    lows.push((base + 16 * y) as u16);
                }
            }
            return Self { labels, from: vec![0, 0, lows.len() as u32], lows };
        }
        // (counted, then placed)
        let mut from = vec![0u32; n + 2];
        let each = |seen: &mut [u16], f: &mut dyn FnMut(usize, u16)| {
            seen[..=n].fill(u16::MAX);
            for xz in 0..256u16 {
                let base = ((xz & 15) + 256 * (xz >> 4)) as usize;
                let mut last = 0;
                for y in 0..16 {
                    let l = labels[base + 16 * y];
                    if l != last && l != 0 && seen[l as usize] != xz {
                        seen[l as usize] = xz;
                        f(l as usize, (base + 16 * y) as u16);
                    }
                    last = l;
                }
            }
        };
        each(&mut w.seen[..], &mut |l, _| from[l + 1] += 1);
        for l in 1..n + 2 {
            from[l] += from[l - 1];
        }
        let mut lows = vec![0u16; from[n + 1] as usize];
        let mut at = from.clone();
        each(&mut w.seen[..], &mut |l, c| {
            lows[at[l] as usize] = c;
            at[l] += 1;
        });
        Self { labels, from, lows }
    }
}

#[derive(Clone)]
struct Brick<'a> {
    cells: Cells<'a>,
    parts: Option<Rc<Parts>>,
}

#[derive(Default)]
struct Search {
    /// Nodes to explore: a brick and its part (0 the whole brick, never edited).
    queue: Vec<(IVec3, u16)>,
    head: usize,
    entries: Vec<(IVec3, u16)>,
    done: bool,
    held: bool,
}

/// A piece of the terrain cut off from its ground: its matter brick by brick (its own cells only).
pub struct Island {
    pub bricks: Vec<(IVec3, NodeContent)>,
    pub count: u64,
}

struct Searches<'v, 'a, V> {
    view: &'v mut V,
    bricks: FxHashMap<IVec3, Brick<'a>>,
    visited: FxHashMap<(IVec3, u16), usize>,
    searches: Vec<Search>,
    parent: Vec<usize>,
    runs: Runs,
    /// Whether a search is held: the others must then close or reach it.
    held: bool,
}

impl<'a, V: IslandView<'a>> Searches<'_, 'a, V> {
    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    fn brick(&mut self, b: IVec3) -> Brick<'a> {
        if let Some(k) = self.bricks.get(&b) {
            return k.clone();
        }
        let cells = self.view.cells(b);
        let edited = !matches!(cells, Cells::All(0 | HELD)) && self.view.edited(b);
        let k = Brick { cells, parts: edited.then(|| Rc::new(Parts::of(&cells, &mut self.runs))) };
        self.bricks.insert(b, k.clone());
        k
    }

    fn hold(&mut self, i: usize) {
        self.searches[i] = Search { done: true, held: true, ..Search::default() };
    }

    /// Node `(b, part)` reached by search `i` (a new one when `None`), queued the first time; whether search `i` is over (held).
    fn reach(&mut self, i: Option<usize>, b: IVec3, part: u16) -> bool {
        let Some(&owner) = self.visited.get(&(b, part)) else {
            let id = i.unwrap_or_else(|| {
                self.parent.push(self.searches.len());
                self.searches.push(Search::default());
                self.searches.len() - 1
            });
            self.visited.insert((b, part), id);
            let anchored = if part == 0 {
                self.view.brick_anchored(b)
            } else {
                let k = self.brick(b);
                let parts = k.parts.as_ref().unwrap();
                let (from, to) = (parts.from[part as usize] as usize, parts.from[part as usize + 1] as usize);
                parts.lows[from..to].iter().any(|&c| {
                    let c = i32::from(c);
                    self.view.anchored(b * 16 + IVec3::new(c & 15, (c >> 4) & 15, c >> 8))
                })
            };
            if anchored {
                self.hold(id);
                self.held = true;
                return true;
            }
            self.searches[id].queue.push((b, part));
            return false;
        };
        let Some(i) = i else { return false };
        let other = self.find(owner);
        if other == i {
            return false;
        }
        if self.searches[other].held {
            self.parent[i] = other;
            self.hold(i);
            return true;
        }
        // (the other search merged into this one)
        self.parent[other] = i;
        let o = std::mem::take(&mut self.searches[other]);
        let s = &mut self.searches[i];
        s.queue.extend_from_slice(&o.queue[o.head..]);
        s.entries.extend_from_slice(&o.entries);
        false
    }

    /// The next node of search `i` explored: through each face, where its matter touches matter.
    fn explore(&mut self, i: usize) {
        let s = &mut self.searches[i];
        let (at, part) = s.queue[s.head];
        s.head += 1;
        s.entries.push((at, part));
        let b = self.brick(at);
        for [dx, dy, dz] in OFFSETS {
            let next = at + IVec3::new(dx, dy, dz);
            let o = self.brick(next);
            if matches!(o.cells, Cells::All(0)) {
                continue;
            }
            // (this node's face: its cells at 15 toward +, at 0 toward −; the other brick's, the opposite)
            let stride: i32 = if dx != 0 { 1 } else if dy != 0 { 16 } else { 256 };
            let side = if dx + dy + dz > 0 { 15 } else { 0 };
            let (su, sv) = (if dx != 0 { 16 } else { 1 }, if dz != 0 { 16 } else { 256 });
            let mut last = 0;
            'face: for u in 0..16 {
                for v in 0..16 {
                    let c = side * stride + u * su + v * sv;
                    let q = (c + (15 - 2 * side) * stride) as usize;
                    let here = match (&b.parts, part) {
                        (Some(p), part) if part != 0 => p.labels[c as usize] == part,
                        _ => b.cells.at(c as usize) != 0,
                    };
                    if !here || o.cells.at(q) == 0 {
                        continue;
                    }
                    // (a whole brick on the other side needs one link, an edited one a link to each of its parts touched)
                    let Some(p) = &o.parts else {
                        if self.reach(Some(i), next, 0) {
                            return;
                        }
                        break 'face;
                    };
                    let p = p.labels[q];
                    if p == last {
                        continue;
                    }
                    last = p;
                    if self.reach(Some(i), next, p) {
                        return;
                    }
                }
            }
        }
    }
}

/// What the cells of a brick touch past its faces, in the order an edit takes them (`taken::brick_cells`): the face (its rank in
/// [`OFFSETS`]) and the neighbour's cell.
fn face_seeds() -> &'static [(usize, usize)] {
    static SEEDS: std::sync::OnceLock<Vec<(usize, usize)>> = std::sync::OnceLock::new();
    SEEDS.get_or_init(|| {
        let mut out = Vec::with_capacity(6 * 256);
        for c in crate::taken::brick_cells() {
            for (face, &d) in OFFSETS.iter().enumerate() {
                let p = c + IVec3::from_array(d);
                if p.cmplt(IVec3::ZERO).any() || p.cmpgt(IVec3::splat(15)).any() {
                    let q = p & IVec3::splat(15);
                    out.push((face, (q.x + 16 * q.y + 256 * q.z) as usize));
                }
            }
        }
        out
    })
}

impl<'a, V: IslandView<'a>> Searches<'_, 'a, V> {
    /// The edited bricks an edit's cells are in and those beside them, which the seeds all read, labelled side by side: half the search's
    /// time after a long cut. What a brick's parts are depends on its cells alone.
    fn label_ahead(&mut self, removed: &Taken) {
        let (mut met, mut last) = (FxHashSet::default(), IVec3::MAX);
        let mut list: Vec<(IVec3, Cells<'a>)> = Vec::new();
        let mut near = |s: &mut Self, at: IVec3| {
            for d in std::iter::once(IVec3::ZERO).chain(OFFSETS.map(IVec3::from_array)) {
                if met.insert(at + d) {
                    let cells = s.view.cells(at + d);
                    if matches!(cells, Cells::Each(_)) && s.view.edited(at + d) {
                        list.push((at + d, cells));
                    }
                }
            }
        };
        for run in removed.runs() {
            match run {
                Run::Whole(o) => near(self, o >> 4),
                Run::Cells(cells) => {
                    for &c in cells {
                        if c >> 4 != last {
                            last = c >> 4;
                            near(self, last);
                        }
                    }
                }
            }
        }
        // (a dig's few bricks: labelled as they are read)
        if list.len() < 64 {
            return;
        }
        // (rayon on the native targets only: the core crates build for wasm32)
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Parts> = {
            use rayon::prelude::*;
            list.par_iter().with_min_len(16).map_init(Runs::default, |w, (_, cells)| Parts::of(cells, w)).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Parts> = {
            let mut w = Runs::default();
            list.iter().map(|(_, cells)| Parts::of(cells, &mut w)).collect()
        };
        for ((at, cells), parts) in list.into_iter().zip(parts) {
            self.bricks.insert(at, Brick { cells, parts: Some(Rc::new(parts)) });
        }
    }

    /// A search started at the matter beside each of the `removed` cells.
    fn seed_cells(&mut self, removed: impl Iterator<Item = IVec3>, reached: &mut Option<(IVec3, u16)>) {
        // (the removed cells' brick and the last one read across a face)
        let (mut own, mut other) = (None::<(IVec3, Brick<'a>)>, None::<(IVec3, Brick<'a>)>);
        for r in removed {
            // Inside one brick, skip six coordinate conversions when no face touches matter.
            // Read the live brick, not membership in 'removed': a later edit may have refilled a cell.
            let local = r & IVec3::splat(15);
            if (local - IVec3::ONE).as_uvec3().max_element() < 14 {
                let at = r >> 4;
                if own.as_ref().is_none_or(|l| l.0 != at) {
                    own = Some((at, self.brick(at)));
                }
                let cells = own.as_ref().unwrap().1.cells;
                let i = tp_voxel::Brick::index(local.x as usize, local.y as usize, local.z as usize);
                if [1, 16, 256].into_iter().all(|d| cells.at(i - d) == 0 && cells.at(i + d) == 0) {
                    continue;
                }
            }
            for [dx, dy, dz] in OFFSETS {
                let p = r + IVec3::new(dx, dy, dz);
                let at: IVec3 = p >> 4;
                let near = if at == r >> 4 { &mut own } else { &mut other };
                if near.as_ref().is_none_or(|l| l.0 != at) {
                    *near = Some((at, self.brick(at)));
                }
                let b = &near.as_ref().unwrap().1;
                let c = ((p.x & 15) + 16 * (p.y & 15) + 256 * (p.z & 15)) as usize;
                if b.cells.at(c) == 0 {
                    continue;
                }
                let node = (at, b.parts.as_ref().map_or(0, |p| p.labels[c]));
                if *reached != Some(node) {
                    *reached = Some(node);
                    self.reach(None, node.0, node.1);
                }
            }
        }
    }

    /// The same beside the whole brick at `o`: at its faces alone, when nothing was laid in it since.
    fn seed_whole(&mut self, o: IVec3, reached: &mut Option<(IVec3, u16)>) {
        let at = o >> 4;
        if !matches!(self.brick(at).cells, Cells::All(0)) {
            return self.seed_cells(crate::taken::brick_cells().map(|c| o + c), reached);
        }
        let around = OFFSETS.map(|d| self.brick(at + IVec3::from_array(d)));
        if around.iter().all(|b| matches!(b.cells, Cells::All(0))) {
            return;
        }
        for &(face, c) in face_seeds() {
            let b = &around[face];
            if b.cells.at(c) == 0 {
                continue;
            }
            let node = (at + IVec3::from_array(OFFSETS[face]), b.parts.as_ref().map_or(0, |p| p.labels[c]));
            if *reached != Some(node) {
                *reached = Some(node);
                self.reach(None, node.0, node.1);
            }
        }
    }
}

/// The islands around the cells `removed` (`volume.ts:terrainIslands`). Searches start at the matter beside them, and those that meet are
/// merged; once one reaches held matter the others must close or reach it; with none held, the last one left open is the rest of the
/// terrain.
pub fn terrain_islands<'a, V: IslandView<'a>>(view: &mut V, removed: &Taken) -> Vec<Island> {
    let mut s = Searches {
        view,
        bricks: FxHashMap::default(),
        visited: FxHashMap::default(),
        searches: Vec::new(),
        parent: Vec::new(),
        runs: Runs::default(),
        held: false,
    };
    s.label_ahead(removed);
    // (the last node reached kept aside: the removed cells come brick by brick)
    let mut reached = None;
    for run in removed.runs() {
        match run {
            Run::Cells(cells) => s.seed_cells(cells.iter().copied(), &mut reached),
            Run::Whole(o) => s.seed_whole(o, &mut reached),
        }
    }
    let mut active: Vec<usize> = (0..s.searches.len()).filter(|&i| !s.searches[i].done).collect();
    while active.len() > usize::from(!s.held) {
        for &i in &active {
            if s.find(i) != i || s.searches[i].done {
                continue;
            }
            for _ in 0..64 {
                let e = &s.searches[i];
                if e.head >= e.queue.len() || e.held || s.parent[i] != i {
                    break;
                }
                s.explore(i);
            }
            let root = s.find(i) == i;
            let e = &mut s.searches[i];
            if !e.held && root && e.head >= e.queue.len() {
                e.done = true;
                e.queue = Vec::new();
                e.head = 0;
            }
        }
        active = active.into_iter().filter(|&i| s.parent[i] == i && !s.searches[i].done).collect();
    }
    let mut islands = Vec::new();
    for i in 0..s.searches.len() {
        if s.parent[i] != i || !s.searches[i].done || s.searches[i].held {
            continue;
        }
        let (mut bricks, mut count) = (Vec::new(), 0u64);
        for (at, part) in std::mem::take(&mut s.searches[i].entries) {
            let b = s.brick(at);
            match (b.cells, &b.parts) {
                (Cells::All(0 | HELD), _) => {}
                (Cells::All(m), _) => {
                    bricks.push((at, NodeContent::Uniform(m)));
                    count += BRICK_CELLS as u64;
                }
                (Cells::Each(c), parts) => {
                    let mut own = Box::new(*c);
                    if let Some(p) = parts {
                        for (m, &l) in own.iter_mut().zip(p.labels.iter()) {
                            *m = if l == part { *m } else { 0 };
                        }
                    }
                    count += own.iter().filter(|&&m| m != 0).count() as u64;
                    bricks.push((at, NodeContent::Detailed(own)));
                }
            }
        }
        islands.push(Island { bricks, count });
    }
    islands
}

/// A column as a search reads it: its matter, its base (voxels over the terrain's origin), its bricks edited since they were generated.
#[derive(Clone, Copy)]
pub struct ColumnRead<'a> {
    volume: &'a SparseVolume,
    base: i32,
    edited: &'a FxHashSet<BrickKey>,
}

/// Where a search reads the columns: the world's own, or those kept for one beside the steps.
pub trait Columns {
    fn column(&self, key: (i32, i32)) -> Option<ColumnRead<'_>>;
    fn craters(&self) -> &tp_scene::Craters;
}

impl Columns for TerrainStream {
    fn column(&self, key: (i32, i32)) -> Option<ColumnRead<'_>> {
        self.columns.get(&key).map(|c| ColumnRead { volume: &c.volume, base: c.y_min_cm, edited: &c.edited_bricks })
    }

    fn craters(&self) -> &tp_scene::Craters {
        &self.crater_field
    }
}

/// The column in the middle of what was taken, and how many around it a search may cross.
pub(crate) fn around(taken: &Taken) -> ((i32, i32), i32) {
    let side = crate::terrain_stream::COL_SIDE;
    let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
    for &c in &taken.cells {
        lo = lo.min(c);
        hi = hi.max(c);
    }
    for &(_, o) in &taken.whole {
        lo = lo.min(o);
        hi = hi.max(o + 15);
    }
    let mid = (lo + hi) / 2;
    ((mid.x.div_euclid(side), mid.z.div_euclid(side)), ISLAND_REACH + ((hi.x - lo.x).max(hi.z - lo.z) / 2 + side - 1) / side)
}

/// The columns a search may cross, as they are now: their bricks are shared, copied only where the world writes them meanwhile.
pub(crate) struct ColumnsKept {
    columns: FxHashMap<(i32, i32), (Arc<SparseVolume>, i32, FxHashSet<BrickKey>)>,
    craters: tp_scene::Craters,
}

impl ColumnsKept {
    pub(crate) fn of(terrain: &TerrainStream, centre: (i32, i32), reach: i32) -> Self {
        let around = (-reach..=reach).flat_map(|z| (-reach..=reach).map(move |x| (centre.0 + x, centre.1 + z)));
        let columns = around.filter_map(|k| terrain.columns.get(&k).map(|c| (k, (Arc::clone(&c.volume), c.y_min_cm, c.edited_bricks.clone())))).collect();
        Self { columns, craters: terrain.crater_field.clone() }
    }
}

impl Columns for ColumnsKept {
    fn column(&self, key: (i32, i32)) -> Option<ColumnRead<'_>> {
        self.columns.get(&key).map(|(volume, base, edited)| ColumnRead { volume, base: *base, edited })
    }

    fn craters(&self) -> &tp_scene::Craters {
        &self.craters
    }
}

/// The loaded columns as a search's view, around column `centre` (`reach` columns).
pub struct ColumnsView<'a, C = TerrainStream> {
    terrain: &'a C,
    centre: (i32, i32),
    reach: i32,
    /// Each voxel column's solid run from the bottom (voxels over the column's base), by brick column: their heights and the highest.
    runs: FxHashMap<(i32, i32), (Box<[i32; 256]>, i32)>,
}

impl<'a, C: Columns> ColumnsView<'a, C> {
    pub fn new(terrain: &'a C, centre: (i32, i32), reach: i32) -> Self {
        Self { terrain, centre, reach, runs: FxHashMap::default() }
    }

    /// The loaded column of brick column `(bx, bz)` within the reach.
    fn column(&self, bx: i32, bz: i32) -> Option<ColumnRead<'a>> {
        let (cx, cz) = (bx >> 2, bz >> 2);
        if (cx - self.centre.0).abs() > self.reach || (cz - self.centre.1).abs() > self.reach {
            return None;
        }
        self.terrain.column((cx, cz))
    }

    fn runs(&mut self, bx: i32, bz: i32) -> Option<(&(Box<[i32; 256]>, i32), i32)> {
        let col = self.column(bx, bz)?;
        let runs = self.runs.entry((bx, bz)).or_insert_with(|| {
            let runs = solid_runs(col.volume, (bx & 3) as u32, (bz & 3) as u32);
            let most = runs.iter().copied().max().unwrap_or(0);
            (runs, most)
        });
        Some((runs, col.base))
    }
}

impl<'a, C: Columns> IslandView<'a> for ColumnsView<'a, C> {
    fn cells(&mut self, b: IVec3) -> Cells<'a> {
        let Some(col) = self.column(b.x, b.z) else { return Cells::All(HELD) };
        let y = b.y - col.base.div_euclid(16);
        if y < 0 {
            return Cells::All(HELD);
        }
        if y * 16 >= col.volume.dims.y {
            return Cells::All(0);
        }
        let key = BrickKey::new((b.x & 3) as u32, y as u32, (b.z & 3) as u32);
        match col.volume.bricks.get(&key) {
            Some(k) => Cells::Each(&k.cells),
            None => Cells::All(col.volume.uniform_at(key)),
        }
    }

    fn edited(&mut self, b: IVec3) -> bool {
        let Some(col) = self.column(b.x, b.z) else { return false };
        let y = b.y - col.base.div_euclid(16);
        if y < 0 {
            return false;
        }
        if col.edited.contains(&BrickKey::new((b.x & 3) as u32, y as u32, (b.z & 3) as u32)) {
            return true;
        }
        let craters = self.terrain.craters();
        let lo = (b * 16).as_dvec3().to_array();
        !craters.is_empty() && craters.touch(lo, lo.map(|v| v + 16.0), None, 0) == tp_scene::ACROSS
    }

    fn anchored(&mut self, p: IVec3) -> bool {
        let Some((runs, base)) = self.runs(p.x >> 4, p.z >> 4) else { return true };
        p.y - base < runs.0[((p.x & 15) + 16 * (p.z & 15)) as usize]
    }

    fn brick_anchored(&mut self, b: IVec3) -> bool {
        let Some((runs, base)) = self.runs(b.x, b.z) else { return true };
        b.y * 16 - base < runs.1
    }
}

/// Resolve all 256 anchor heights together. A mixed but unbroken stratum
/// need not turn every uniform layer above it into 4096 map lookups.
fn solid_runs(v: &SparseVolume, bx: u32, bz: u32) -> Box<[i32; 256]> {
    let base = uniform_base(v, bx, bz);
    let mut runs = Box::new([v.dims.y; 256]);
    let (x, z) = (bx as i32 * 16, bz as i32 * 16);
    if x + 16 > v.dims.x || z + 16 > v.dims.z {
        for (i, r) in runs.iter_mut().enumerate() {
            *r = solid_run(v, x + (i as i32 & 15), z + (i as i32 >> 4), base);
        }
        return runs;
    }
    let mut open = 256;
    for by in base..(v.dims.y + 15) / 16 {
        let key = BrickKey::new(bx, by as u32, bz);
        let y = by * 16;
        let Some(brick) = v.bricks.get(&key) else {
            if v.uniform_at(key) != 0 {
                continue;
            }
            for r in runs.iter_mut() {
                *r = (*r).min(y);
            }
            break;
        };
        let height = (v.dims.y - y).min(16) as usize;
        for (xz, r) in runs.iter_mut().enumerate() {
            if *r != v.dims.y {
                continue;
            }
            let at = (xz & 15) + 256 * (xz >> 4);
            if let Some(d) = (0..height).find(|&d| brick.cells[at + 16 * d] == 0) {
                *r = y + d as i32;
                open -= 1;
            }
        }
        if open == 0 {
            break;
        }
    }
    runs
}

#[test]
fn anchor_heights_match_first_air_through_layers_edits_and_clipped_edges() {
    let mut v = SparseVolume::new(IVec3::new(31, 83, 16));
    let check = |v: &SparseVolume| {
        for bx in 0..2 {
            let base = uniform_base(v, bx, 0);
            let runs = solid_runs(v, bx, 0);
            for (i, &r) in runs.iter().enumerate() {
                assert_eq!(r, solid_run(v, bx as i32 * 16 + (i as i32 & 15), i as i32 >> 4, base));
            }
        }
    };
    check(&v);
    for by in 0..6 {
        for bx in 0..2 {
            v.set_uniform(BrickKey::new(bx, by, 0), 2);
        }
    }
    check(&v);
    v.set(3, 5, 6, 3);
    v.set(18, 8, 2, 4);
    check(&v);
    for i in 0..256 {
        v.set(i & 15, (i * 19) % 83, i >> 4, 0);
    }
    check(&v);
    v.replace_brick_uniform(BrickKey::new(0, 2, 0), 0);
    check(&v);
    v.replace_brick_uniform(BrickKey::new(0, 2, 0), 1);
    check(&v);
}

#[test]
fn one_part_keeps_the_first_support_per_column_in_order() {
    let mut labels = Box::new([0u16; BRICK_CELLS]);
    let mut expected = Vec::new();
    for xz in 0..256 {
        if xz % 7 != 0 {
            let first = (xz & 15) + 256 * (xz >> 4) + (xz % 13) * 16;
            expected.push(first as u16);
            labels[first] = 1;
            labels[first + 32] = 1;
        }
    }
    let p = Parts::lows(labels, 1, &mut Runs::default());
    assert_eq!(p.from, vec![0, 0, expected.len() as u32]);
    assert_eq!(p.lows, expected);
}

/// The uniform layers of matter from the bottom of brick column `(bx, bz)` of `v`.
pub fn uniform_base(v: &SparseVolume, bx: u32, bz: u32) -> i32 {
    let layers = (v.dims.y + 15) >> 4;
    (0..layers).find(|&by| v.uniform_at(BrickKey::new(bx, by as u32, bz)) == 0).unwrap_or(layers)
}

/// The height of the solid run from the bottom of voxel column `(x, z)` of `v`, its brick column's uniform base `base` (layers)
/// passed whole: then its cells up to its first air.
pub fn solid_run(v: &SparseVolume, x: i32, z: i32, base: i32) -> i32 {
    let mut y = base * 16;
    while y < v.dims.y {
        if v.get(x, y, z) == 0 {
            return y;
        }
        y += 1;
    }
    v.dims.y
}

/// Emit the surface of an edit in the order it was made, repeated writes too: the cells taken with a neighbour that was not. A bit a cell
/// in the bricks it met, whole bricks one entry: what it costs follows the edit's surface, never the box around it (a blade's, two
/// cuts far apart).
fn wake_surface(taken: &Taken, mut emit: impl FnMut(IVec3)) {
    const WHOLE: u32 = u32::MAX;
    const NONE: u32 = u32::MAX - 1;
    let mut index: FxHashMap<IVec3, u32> = FxHashMap::default();
    let mut rows: Vec<[u16; 256]> = Vec::new();
    for run in taken.runs() {
        match run {
            Run::Whole(o) => {
                index.insert(o >> 4, WHOLE);
            }
            Run::Cells(cells) => {
                let mut last = (IVec3::MAX, NONE);
                for &c in cells {
                    let b = c >> 4;
                    if last.0 != b {
                        let i = *index.entry(b).or_insert_with(|| {
                            rows.push([0; 256]);
                            rows.len() as u32 - 1
                        });
                        last = (b, i);
                    }
                    if last.1 != WHOLE {
                        rows[last.1 as usize][((c.y & 15) + 16 * (c.z & 15)) as usize] |= 1 << (c.x & 15);
                    }
                }
            }
        }
    }
    let row = |i: u32, r: usize| match i {
        WHOLE => u16::MAX,
        NONE => 0,
        _ => rows[i as usize][r],
    };
    // (a brick's cells taken with one of their six neighbours left, by rows)
    let edge = |b: IVec3| -> Option<[u16; 256]> {
        let of = |b: IVec3| index.get(&b).copied().unwrap_or(NONE);
        let own = of(b);
        let [px, nx, py, ny, pz, nz] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z].map(|d| of(b + d));
        if [own, px, nx, py, ny, pz, nz] == [WHOLE; 7] {
            return None;
        }
        Some(std::array::from_fn(|r| {
            let (y, z, m) = (r & 15, r >> 4, row(own, r));
            let left = (m << 1) | (row(nx, r) >> 15);
            let right = (m >> 1) | (row(px, r) << 15);
            let under = if y > 0 { row(own, r - 1) } else { row(ny, r + 15) };
            let over = if y < 15 { row(own, r + 1) } else { row(py, r - 15) };
            let before = if z > 0 { row(own, r - 16) } else { row(nz, r + 240) };
            let after = if z < 15 { row(own, r + 16) } else { row(pz, r - 240) };
            m & !(left & right & under & over & before & after)
        }))
    };
    // (a brick's edge told once: a box's cells go through its bricks a row at a time, sixteen cells at most)
    let mut edges: Vec<Option<[u16; 256]>> = vec![None; rows.len()];
    for run in taken.runs() {
        match run {
            Run::Whole(o) => {
                let Some(e) = edge(o >> 4) else { continue };
                for y in 0..16 {
                    for z in 0..16 {
                        let mut bits = e[(y + 16 * z) as usize];
                        while bits != 0 {
                            emit(o + IVec3::new(bits.trailing_zeros() as i32, y, z));
                            bits &= bits - 1;
                        }
                    }
                }
            }
            Run::Cells(cells) => {
                let mut last = (IVec3::MAX, NONE);
                let mut whole = None;
                for &c in cells {
                    let b = c >> 4;
                    if last.0 != b {
                        last = (b, index[&b]);
                        // (cells of a brick taken whole too, laid again between the two)
                        if last.1 == WHOLE {
                            whole = edge(b);
                        } else if edges[last.1 as usize].is_none() {
                            edges[last.1 as usize] = edge(b);
                        }
                    }
                    let e = if last.1 == WHOLE { &whole } else { &edges[last.1 as usize] };
                    if e.as_ref().is_some_and(|e| e[((c.y & 15) + 16 * (c.z & 15)) as usize] >> (c.x & 15) & 1 != 0) {
                        emit(c);
                    }
                }
            }
        }
    }
}

#[test]
fn removal_surface_preserves_order_across_holes_duplicates_and_distant_cuts() {
    let mut taken = Vec::new();
    for x in -18..20 {
        for y in -6..9 {
            for z in -2..2 {
                if (x + y + z) % 17 != 0 {
                    taken.push(IVec3::new(x, y, z));
                }
            }
        }
    }
    for cell in [taken[0], IVec3::splat(10_000_000)] {
        taken.push(cell);
        let set: rustc_hash::FxHashSet<IVec3> = taken.iter().copied().collect();
        let mut got = Vec::new();
        let want: Vec<_> = taken.iter().copied().filter(|c| {
            OFFSETS.iter().any(|&d| !set.contains(&(*c + IVec3::from_array(d))))
        }).collect();
        wake_surface(&Taken { cells: taken.clone(), whole: Vec::new() }, |c| got.push(c));
        assert_eq!(got, want);
    }
}

/// Whole bricks among cells, side by side, alone, met twice: the same surface in the same order as their cells one by one.
#[test]
fn whole_bricks_wake_what_their_cells_would() {
    let mut taken = Taken::default();
    for b in [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [7, 7, 7], [0, 0, 0]] {
        taken.whole.push((taken.cells.len(), IVec3::from_array(b) * 16));
        taken.cells.extend((0..40).map(|i| IVec3::from_array(b) * 16 + IVec3::new(16 + i % 5, i % 7, i % 16)));
    }
    let list = Taken { cells: taken.clone().into_cells(), whole: Vec::new() };
    let (mut got, mut want) = (Vec::new(), Vec::new());
    wake_surface(&taken, |c| got.push(c));
    wake_surface(&list, |c| want.push(c));
    assert_eq!(got, want);
    assert!(got.len() > 3000 && got.len() < list.cells.len() / 2);
}

impl crate::world::VoxelWorld {
    /// The terrain cut off by the edits since the last step, detached (`splitDisconnected` on the terrain's columns, then
    /// `detachClosed`): searched around the cells they took (`terrain_taken`), within `ISLAND_REACH` columns of their box.
    pub(crate) fn terrain_islands(&mut self) {
        self.stats.islands_ms = 0.0;
        let taken = std::mem::take(&mut self.terrain_taken);
        let beside = (self.cuts_beside || self.ground_beside) && !cfg!(target_arch = "wasm32");
        if taken.is_empty() && self.islands_beside.is_quiet() {
            return;
        }
        if self.granular_flow {
            // (its list looked up once a run of cells in a column)
            let relaxation = &mut self.granular.relaxation;
            let mut last = None;
            wake_surface(&taken, |c| {
                let column = (c.x >> 6, c.z >> 6);
                let list = match last {
                    Some((at, list)) if at == column => list,
                    _ => relaxation.track(None, column),
                };
                last = Some((column, list));
                relaxation.edit_in(list, c);
            });
        }
        let t0 = web_time::Instant::now();
        if beside || !self.islands_beside.is_quiet() {
            self.seek_islands_beside(taken, !beside);
        } else {
            self.seek_islands(&taken);
        }
        self.stats.islands_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    /// The islands around what was taken, looked for and detached in this step.
    pub(crate) fn seek_islands(&mut self, taken: &Taken) {
        let (centre, reach) = around(taken);
        let islands = terrain_islands(&mut ColumnsView::new(&self.terrain, centre, reach), taken);
        self.stats.islands += islands.len() as u64;
        for (i, island) in islands.into_iter().enumerate() {
            self.detach_terrain(i, island);
        }
    }

    /// An island of the terrain taken out of its columns and dropped (`detachClosed`, `flushFragments`): its sand as grains
    /// (`granular.scatter`), its soil and grass as clods (`granular.clods`), a small piece of anything as one grain (`RUBBLE_VOXELS`),
    /// the rest a body; the sand, soil and grass the grains have no room for one chunk, laid in the terrain where it comes to rest (the
    /// port's: a body of ground lay on the ground for good). Written and moved brick by brick. Not ported: decor's particles, the
    /// fragment budget.
    pub(crate) fn detach_terrain(&mut self, index: usize, island: Island) {
        use glam::DVec3;
        let origin = self.terrain.origin;
        let world_of = |p: IVec3| origin + p.as_dvec3() * tp_voxel::VOXEL;
        let mut parent = None;
        let mut touched: Vec<(i32, i32)> = Vec::new();
        for (at, content) in &island.bricks {
            let key = (at.x >> 2, at.z >> 2);
            let Some(col) = self.terrain.columns.get_mut(&key) else { continue };
            parent.get_or_insert(col.id);
            if !touched.contains(&key) {
                touched.push(key);
            }
            let k = BrickKey::new((at.x & 3) as u32, (at.y - col.y_min_cm.div_euclid(16)) as u32, (at.z & 3) as u32);
            let v = col.volume_mut();
            match content {
                NodeContent::Detailed(own) => {
                    let mut left = v.brick_data(k);
                    for (m, &o) in left.iter_mut().zip(own.iter()) {
                        *m = if o != 0 { 0 } else { *m };
                    }
                    v.replace_brick_cells(k, left, None);
                }
                _ => v.replace_brick_uniform(k, 0),
            }
        }
        for key in touched {
            self.terrain.mark_written(key);
        }
        let Some(parent) = parent else { return };

        // (its cells; whole bricks kept as they are when they fall whole as a body: neither grains nor clods)
        let table = &self.granular.table;
        let loose_of: [bool; 256] = std::array::from_fn(|m| table.is_granular(m as u8) || table.soft[m]);
        let loose = |m: u8| loose_of[m as usize];
        let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        let mut cells: Vec<[i32; 4]> = Vec::new();
        let mut whole: Vec<(IVec3, u8)> = Vec::new();
        for (at, content) in island.bricks {
            let o = at * 16;
            if let NodeContent::Uniform(m) = content {
                (lo, hi) = (lo.min(o), hi.max(o + 16));
                if !loose(m) {
                    whole.push((at, m));
                    continue;
                }
            }
            for i in 0..BRICK_CELLS as i32 {
                let m = match &content {
                    NodeContent::Detailed(c) => c[i as usize],
                    NodeContent::Uniform(m) => *m,
                    NodeContent::Empty => 0,
                };
                if m == 0 {
                    continue;
                }
                let p = o + IVec3::new(i & 15, (i >> 4) & 15, i >> 8);
                (lo, hi) = (lo.min(p), hi.max(p + 1));
                cells.push([p.x, p.y, p.z, i32::from(m)]);
            }
        }
        // (the water reads its ground there again; what rests on it is checked)
        let (wlo, whi) = (world_of(lo), world_of(hi));
        self.note_water_box(wlo - 0.1, whi + 0.1);
        self.support_regions
            .push(crate::supports::SupportRegion { support: crate::supports::RestsOn::Terrain, lo: wlo, hi: whi });

        // (sand as grains, soil and grass as clods, a small piece of anything as one grain: `throw_loose`, as a cut object's; soil and grass
        // never a body, `granular.clods`)
        let frame = tp_physics::ObjectFrame { position: origin, rotation: [0.0, 0.0, 0.0, 1.0] };
        let left = self.throw_loose(&tp_physics::granular_throw::GrainParent { frame, velocity: DVec3::ZERO }, cells);
        // (loose matter the grains had no room for: one chunk that flies and is laid in the terrain where it comes to rest, no body)
        let (soft, rest): (Vec<(IVec3, u8)>, Vec<(IVec3, u8)>) = left.into_iter().partition(|e| loose(e.1));
        if !soft.is_empty() {
            let (mut a, mut b) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
            for &(p, _) in &soft {
                (a, b) = (a.min(p), b.max(p));
            }
            let mut vol = SparseVolume::new(b - a + IVec3::ONE);
            for &(p, m) in &soft {
                let q = p - a;
                vol.set(q.x, q.y, q.z, m);
            }
            let name = format!("terrain_island_{}_{index}", self.tick);
            let id = self.spawn_flying_chunk(&name, vol, world_of(a), glam::DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO, None, false);
            self.objects[id].deposit = true;
        }
        if rest.is_empty() && whole.is_empty() {
            return;
        }
        let (mut rlo, mut rhi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        for &(p, _) in &rest {
            rlo = rlo.min(p);
            rhi = rhi.max(p);
        }
        for &(at, _) in &whole {
            rlo = rlo.min(at * 16);
            rhi = rhi.max(at * 16 + 15);
        }
        // (with whole bricks in it, its frame on theirs: they are set as they are)
        if !whole.is_empty() {
            rlo = (rlo >> 4) * 16;
        }
        let mut vol = SparseVolume::new(rhi - rlo + IVec3::ONE);
        for &(at, m) in &whole {
            let first: IVec3 = rlo >> 4;
            let b = at - first;
            vol.replace_brick_uniform(BrickKey::new(b.x as u32, b.y as u32, b.z as u32), m);
        }
        for &(p, m) in &rest {
            let q = p - rlo;
            vol.set(q.x, q.y, q.z, m);
        }
        let tick = self.tick;
        let name = format!("terrain_island_{tick}_{index}");
        self.add_fragment(parent, name, vol, world_of(rlo), glam::DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO);
    }
}
