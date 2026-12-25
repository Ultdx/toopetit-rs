//! Edits of the terrain in its render tree (`tree-lod.ts`: `EditStore`, `editColumns`, `flushEdits`, `applyEdits`,
//! `reduceLevels`, `write`, `override`, `nearEdit`, `cellsOf`).
//!
//! The terrain is drawn by its brick tree only, generated from the relief; the world's columns (physics, picking, edits)
//! are never drawn. A brick a column writes (dug, built, blasted, pressed) is sent here as a level-0 brick of the terrain's
//! frame: stored, written into the resident node there, and reduced into each ancestor up to the root (a crater shows from
//! afar at once), stopping at the first parent whose cells did not change. A node generated later takes its stored cells
//! when it arrives (`override_edited`), so the generator never brings an edit back. Craters come the same way: the world
//! carves them into its columns (it has no crater operation in the generator, unlike the oracle).
//!
//! A parent of an edit neither stored nor resident is made by the GPU generator with the others of its frame, and its edited children
//! are reduced into it when it arrives, then on up the levels (`deferParents`, `parentArrived`): a wheel pressing the ground 4 km away
//! froze a frame for 7 s, every level under the root made on the CPU with its forest. The same applies close to the eye:
//! a single missing parent can require an entire column of relief. Resident and previously edited parents
//! still reduce immediately. Pending parents read the latest child octants when they arrive.

use std::collections::VecDeque;
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::scatter::instance_cell;
use tp_voxel::{BRICK_CELLS, BrickTree, NodeCellsRef, NodeContent, ThinMode, reduce_octant, uniform_material_of};

use crate::tree_lod::{OCT, RenderTreeLod, TerrainRuntime};

/// Bricks reduced together (their shared parents reduced once), then the time looked at (the oracle's groups of 64: 256 at a
/// time overran the frame's 4 ms, 7.6 ms with a blast's parents generated here).
const EDIT_BATCH: usize = 64;

/// The parents made on the CPU in the edit's frame: up to this level, with the eye this near (metres).
const HERE_LEVEL: u8 = 3;
const HERE_M: f64 = 64.0;

/// Parents asked of the generator at once.
const PARENTS_ASKED: usize = 256;

type Cells = Box<[u8; BRICK_CELLS]>;

/// One bit per 4³ group in an edited brick. A normal reads one cell beyond its 2³ block, so also
/// mark a group if a change is within one cell of it. Two spare words in the normal job hold all
/// 64 bits. Only detailed, already generated bricks at the finest level need this comparison.
fn normal_groups(before: &[u8; BRICK_CELLS], after: &[u8; BRICK_CELLS]) -> u64 {
    let mut groups = 0u64;
    for z in 0..16usize {
        let mut plane = 0u64;
        for y in 0..16usize {
            let at = (z * 16 + y) * 16;
            if before[at..at + 16] == after[at..at + 16] {
                continue;
            }
            let mut row = 0u64;
            for x in 0..16usize {
                if (before[at + x] == 0) != (after[at + x] == 0) {
                    row |= 1 << (x.saturating_sub(1) / 4) | 1 << ((x + 1).min(15) / 4);
                }
            }
            plane |= (row << (y.saturating_sub(1) / 4 * 4)) | (row << ((y + 1).min(15) / 4 * 4));
        }
        groups |= (plane << (z.saturating_sub(1) / 4 * 16)) | (plane << ((z + 1).min(15) / 4 * 16));
    }
    groups
}

/// The neighbouring group's one-cell halo can cross a brick boundary. Project only the
/// touching groups onto our facing side, including combinations for edges and corners.
fn facing_groups(mut mask: u64, step: [i32; 3]) -> u64 {
    for (axis, low) in [0x1111_1111_1111_1111u64, 0x000f_000f_000f_000f, 0xffff].into_iter().enumerate() {
        let shift = 3 << (2 * axis);
        match step[axis] {
            1 => mask = (mask & low) << shift,
            -1 => mask = (mask >> shift) & low,
            _ => {}
        }
    }
    mask
}

/// Every edited brick of every level (`EditStore`), with the box of each level's (a node far from all of them is no edit's
/// neighbour without a look-up).
#[derive(Default)]
pub struct EditStore {
    levels: Vec<FxHashMap<[i32; 3], Cells>>,
    bounds: Vec<Option<[i32; 6]>>,
    live: Option<Box<LiveRows>>,
}

/// The generator keeps its immutable scene dictionary, even for requests already in flight.
/// Only edit ancestors built after an alias collision use native world bytes. Decode generated
/// input before reducing children, so an old leaf and a new material can share the same brick.
#[derive(Default)]
struct LiveRows {
    source: Vec<u8>,
    native: FxHashSet<(u8, [i32; 3])>,
}

impl EditStore {
    pub(crate) fn extend_palette(&mut self, len: usize, near: &[(u8, u8)], far: &[(u8, u8)]) {
        if self.live.is_some() || !near.iter().chain(far).any(|&(m, row)| m != row && usize::from(row) < len) {
            return;
        }
        let mut source: Vec<u8> = (0..=255).collect();
        for &(m, row) in near.iter().chain(far) {
            source[usize::from(row)] = m;
        }
        self.live = Some(Box::new(LiveRows { source, ..Default::default() }));
    }

    pub(crate) fn has_live_rows(&self) -> bool {
        self.live.is_some()
    }

    pub(crate) fn native(&self, k: u8, b: [i32; 3]) -> bool {
        k >= 2 && self.live.as_ref().is_some_and(|live| live.native.contains(&(k, b)))
    }

    pub(crate) fn generated_for_edit(&self, k: u8, cells: &mut [u8; BRICK_CELLS]) {
        if k >= 2 && let Some(live) = &self.live {
            for c in cells {
                *c = live.source[usize::from(*c)];
            }
        }
    }

    pub(crate) fn reduce_child(&self, parent: &mut Cells, o: usize, k: u8, b: [i32; 3]) {
        let Some(child) = self.get(k, b) else { return };
        if k >= 2 && self.live.is_some() && !self.native(k, b) {
            let mut original = Box::new(*child);
            self.generated_for_edit(k, &mut original);
            reduce_octant(parent, o, NodeCellsRef::Detailed(&original), ThinMode::Off);
        } else {
            reduce_octant(parent, o, NodeCellsRef::Detailed(child), ThinMode::Off);
        }
    }
    pub fn get(&self, k: u8, b: [i32; 3]) -> Option<&[u8; BRICK_CELLS]> {
        self.levels.get(k as usize)?.get(&b).map(|c| &**c)
    }

    pub fn has(&self, k: u8, b: [i32; 3]) -> bool {
        self.levels.get(k as usize).is_some_and(|m| m.contains_key(&b))
    }

    pub fn set(&mut self, k: u8, b: [i32; 3], cells: Cells) {
        if k >= 2 && let Some(live) = &mut self.live {
            live.native.insert((k, b));
        }
        let k = k as usize;
        if self.levels.len() <= k {
            self.levels.resize_with(k + 1, FxHashMap::default);
            self.bounds.resize(k + 1, None);
        }
        self.levels[k].insert(b, cells);
        let bb = self.bounds[k].get_or_insert([b[0], b[1], b[2], b[0], b[1], b[2]]);
        for a in 0..3 {
            bb[a] = bb[a].min(b[a]);
            bb[a + 3] = bb[a + 3].max(b[a]);
        }
    }

    /// The edited bricks of level `k`.
    pub fn level(&self, k: u8) -> impl Iterator<Item = &[i32; 3]> {
        self.levels.get(k as usize).into_iter().flat_map(|m| m.keys())
    }

    /// Is brick `b` of level `k` within `d` bricks of the box of that level's edits?
    pub fn near(&self, k: u8, b: [i32; 3], d: i32) -> bool {
        self.bounds.get(k as usize).copied().flatten().is_some_and(|bb| {
            (0..3).all(|a| b[a] >= bb[a] - d && b[a] <= bb[a + 3] + d)
        })
    }

    /// Is a stored edit within one brick of `(k, b)` (`nearEdit`)?
    pub fn has_within_one(&self, k: u8, b: [i32; 3]) -> bool {
        if !self.near(k, b, 1) {
            return false;
        }
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if self.has(k, [b[0] + dx, b[1] + dy, b[2] + dz]) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn len(&self) -> usize {
        self.levels.iter().map(|m| m.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.iter().all(|m| m.is_empty())
    }
}

/// The edits waiting to be applied (`TreeLod.editQueue`): the latest content of each brick, the nearest the eye first (a
/// blast's crater showed in strips over its frames, in the order its bricks came; `flushCraters` sorts its nodes so).
#[derive(Default)]
pub struct EditQueue {
    latest: FxHashMap<[i32; 3], NodeContent>,
    order: VecDeque<[i32; 3]>,
    sorted: bool,
    /// The eye of the last frame (metres).
    pub eye: [f64; 3],
    /// Every parent made on the CPU at once (`deferParents` false: comparisons).
    pub parents_here: bool,
    /// The parents the generator makes (`waitingParents`): their octants to reduce again; and those still to ask of it.
    parents: FxHashMap<(u8, [i32; 3]), u8>,
    asks: VecDeque<(u8, [i32; 3])>,
    /// Those of them made anew, whatever is stored of them: a scattered object leaves them (`unstamp`).
    anew: FxHashSet<(u8, [i32; 3])>,
    /// The bricks of level 0 asked so, as the generator makes them, until they are read (`pump_unstamps`).
    pub(crate) bare: FxHashMap<[i32; 3], Cells>,
    /// The nodes of level 1 with an edit's surface in them that no node of level 0 shows yet, the nearest first (`submit_edit_children`).
    pub(crate) fine: Vec<[i32; 3]>,
    fine_seen: FxHashSet<[i32; 3]>,
    /// The nodes whose children were asked so, not back yet, that were in no tree when they were.
    pub(crate) fine_sent: FxHashSet<(u8, [i32; 3])>,
}

impl EditQueue {
    pub fn len(&self) -> usize {
        self.latest.len()
    }

    pub fn is_empty(&self) -> bool {
        self.latest.is_empty()
    }

    /// Is every edit in the tree up to the root: none waiting, nor a parent of one?
    pub fn settled(&self) -> bool {
        self.latest.is_empty() && self.parents.is_empty()
    }

    /// Node `(k, b)` asked of the generator, to be stored as it makes it, its edited children reduced into it.
    pub(crate) fn ask_anew(&mut self, k: u8, b: [i32; 3]) {
        if self.anew.insert((k, b)) && self.parents.insert((k, b), self.parents.get(&(k, b)).copied().unwrap_or(0)).is_none() {
            self.asks.push_back((k, b));
        }
    }

    /// Is it still asked so?
    pub(crate) fn asked_anew(&self, k: u8, b: [i32; 3]) -> bool {
        self.anew.contains(&(k, b))
    }

    /// The next parents to ask of the generator, the finest first: a coarse one back before those under it has nothing to take from them.
    pub(crate) fn next_parents(&mut self) -> Vec<(u8, [i32; 3])> {
        let n = self.asks.len().min(PARENTS_ASKED);
        if n < self.asks.len() {
            self.asks.make_contiguous().sort_by_key(|a| a.0);
        }
        self.asks.drain(..n).collect()
    }

    /// Parents whose objects are still being made, or lost with their batch: asked again.
    pub(crate) fn ask_parents_again(&mut self, parents: impl IntoIterator<Item = (u8, [i32; 3])>) {
        self.asks.extend(parents);
    }

    /// Node `b` of level 1 has an edit's surface in it: its children wanted in the tree, with all that misses over them.
    fn wants_fine(&mut self, b: [i32; 3]) {
        if self.fine_seen.insert(b) {
            self.fine.push(b);
        }
    }

    /// Those that still want them, of [`Self::fine`].
    pub(crate) fn keep_fine(&mut self, fine: Vec<[i32; 3]>) {
        self.fine_seen = fine.iter().copied().collect();
        self.fine = fine;
    }

    /// Is an edit waiting in the bricks from `lo` to `hi` (excluded)?
    pub fn waits_within(&self, lo: [i32; 3], hi: [i32; 3]) -> bool {
        self.latest.keys().any(|b| (0..3).all(|a| b[a] >= lo[a] && b[a] < hi[a]))
    }
}

fn cells_from(content: NodeContent) -> Cells {
    match content {
        NodeContent::Empty => Box::new([0u8; BRICK_CELLS]),
        NodeContent::Uniform(m) => Box::new([m; BRICK_CELLS]),
        NodeContent::Detailed(c) => c,
    }
}

/// Visual edits are overlaid on the atlas upload only. The generator, parent reductions
/// and edit store always read the real cells, even after an eviction or a new dig.
#[derive(Default)]
pub(crate) struct TerrainAppearance {
    pub cells: FxHashMap<[i32; 3], Vec<(usize, u8)>>,
    pub refresh: FxHashSet<[i32; 3]>,
    /// A solid uniform node normally uses no atlas row. Its temporary row belongs
    /// here, separate from the detailed rows released by the brick tree.
    pub uniform: FxHashMap<usize, ([i32; 3], u32)>,
}

impl TerrainAppearance {
    fn replace(&mut self, cells: impl IntoIterator<Item = ([i32; 3], u8)>) {
        let mut next = FxHashMap::<_, Vec<_>>::default();
        for (c, entry) in cells {
            let b = c.map(|v| v.div_euclid(16));
            let [x, y, z] = c.map(|v| v.rem_euclid(16) as usize);
            next.entry(b).or_default().push((tp_voxel::brick::Brick::index(x, y, z), entry));
        }
        for (&b, v) in &next {
            if self.cells.get(&b) != Some(v) {
                self.refresh.insert(b);
            }
        }
        self.refresh.extend(self.cells.keys().filter(|b| !next.contains_key(*b)).copied());
        self.cells = next;
    }

    pub fn apply(&self, b: [i32; 3], cells: &mut [u8; BRICK_CELLS]) {
        if let Some(edits) = self.cells.get(&b) {
            for &(i, entry) in edits {
                if cells[i] != 0 {
                    cells[i] = entry;
                }
            }
        }
    }
}

impl RenderTreeLod {
    /// Replace the complete visual layer on resident centimetre terrain. Supply
    /// unique cells relative to the terrain origin, with a palette entry or 0
    /// to hide. An empty set restores the current terrain, including later edits.
    pub fn draw_terrain_cells(&mut self, cells: impl IntoIterator<Item = ([i32; 3], u8)>) {
        self.appearance.replace(cells);
    }

    /// Level-0 bricks of the terrain written by the world (`editColumns`): queued, the latest content of each kept, applied
    /// by `flush_terrain_edits`.
    pub fn queue_terrain_edits(&mut self, edits: Vec<([i32; 3], NodeContent)>) {
        self.walked_whole = None;
        for (b, content) in edits {
            if self.edit_queue.latest.insert(b, content).is_none() {
                self.edit_queue.order.push_back(b);
                self.edit_queue.sorted = false;
            }
        }
    }

    /// The queued edits applied for `ms` at most, `EDIT_BATCH` bricks at a time (`flushEdits`); returns the bricks still
    /// waiting.
    pub fn flush_terrain_edits(&mut self, ms: f64) -> usize {
        if self.edit_queue.is_empty() || self.terrain.is_none() {
            return self.edit_queue.len();
        }
        let start = Instant::now();
        if !self.edit_queue.sorted {
            let rt = self.terrain.as_ref().unwrap();
            let eye = [
                (self.edit_queue.eye[0] - rt.origin[0]) / 0.16 - 0.5,
                (self.edit_queue.eye[1] - rt.origin[1]) / 0.16 - 0.5,
                (self.edit_queue.eye[2] - rt.origin[2]) / 0.16 - 0.5,
            ];
            let d2 = |b: &[i32; 3]| (0..3).map(|a| (b[a] as f64 - eye[a]).powi(2)).sum::<f64>();
            // (by cubes of `EDIT_BATCH` bricks, the nearest first: a batch's bricks share their neighbours and their parents, read and written once)
            let cube = |b: &[i32; 3]| b.map(|c| c.div_euclid(4));
            self.edit_queue.order.make_contiguous().sort_by_cached_key(|b| (d2(&cube(b).map(|c| 4 * c + 2)) as u64, cube(b)));
            self.edit_queue.sorted = true;
        }
        // (those whose scattered objects are still being made: at a later frame)
        let mut late: Vec<[i32; 3]> = Vec::new();
        while !self.edit_queue.order.is_empty() {
            let mut batch: Vec<([i32; 3], Cells)> = Vec::with_capacity(EDIT_BATCH);
            while batch.len() < EDIT_BATCH && late.len() < EDIT_BATCH {
                let Some(b) = self.edit_queue.order.pop_front() else { break };
                if !self.stamps_ready(b) {
                    late.push(b);
                    continue;
                }
                if let Some(content) = self.edit_queue.latest.remove(&b) {
                    let mut cells = cells_from(content);
                    self.keep_stamped(b, &mut cells);
                    batch.push((b, cells));
                }
            }
            if batch.is_empty() {
                break;
            }
            self.edit_stats.0 += batch.len() as u64;
            for (b, cells) in &batch {
                if uniform_material_of(cells).is_none() && self.node_at(0, *b) == 0 {
                    self.edit_queue.wants_fine(b.map(|c| c.div_euclid(2)));
                }
            }
            self.reduce_levels(0, batch);
            if start.elapsed().as_secs_f64() * 1000.0 > ms {
                break;
            }
        }
        self.edit_queue.order.extend(late);
        let spent = start.elapsed().as_secs_f64() * 1000.0;
        self.edit_stats.1 += spent;
        self.edit_stats.3 = self.edit_stats.3.max(spent);
        self.edit_queue.len()
    }

    /// Are the scattered objects `keep_stamped` reads in edited brick `b` there? Far from the eye, those missing are made off the frame
    /// (a region placed and its trees built: 60 ms); near it they are at once.
    pub(crate) fn stamps_ready(&mut self, b: [i32; 3]) -> bool {
        if !self.detach_scatter || self.away(0, b) < HERE_M {
            return true;
        }
        let Some(rt) = self.terrain.as_mut() else { return true };
        let lo = b.map(|v| f64::from(v * 16));
        let hi = lo.map(|v| v + 16.0);
        if rt.spec.scatter.as_ref().is_none_or(|s| s.is_empty()) {
            return true;
        }
        if rt.ask_regions(&[(lo, hi, 0)], crate::tree_lod::Need::Now) {
            return false;
        }
        let keys: Vec<(usize, i32, bool)> = rt.job.instances_in(lo, hi).iter().map(|i| (i.rule_index, i.seed, false)).collect();
        keys.is_empty() || rt.job.warm_variants_detached(&keys)
    }

    /// Only the synchronous mode builds a missing parent in the frame. An existing or resident
    /// parent never needs generation. The explicit CPU comparison mode also covers distant edits.
    pub(crate) fn made_here(&self, k: u8, b: [i32; 3]) -> bool {
        self.edit_queue.parents_here || (!self.detach_scatter && k <= HERE_LEVEL && self.away(k, b) < HERE_M)
    }

    /// How far the eye is from brick `(k, b)` (metres).
    fn away(&self, k: u8, b: [i32; 3]) -> f64 {
        let Some(rt) = self.terrain.as_ref() else { return 0.0 };
        let size = (16u64 << k) as f64 * 0.01;
        let d2 = (0..3).map(|a| {
            let lo = rt.origin[a] + b[a] as f64 * size;
            (lo - self.edit_queue.eye[a]).max(self.edit_queue.eye[a] - lo - size).max(0.0).powi(2)
        });
        d2.sum::<f64>().sqrt()
    }

    /// The scattered objects still drawn with the terrain keep their matter in the air of an edited brick: the world's columns never held
    /// them (departs from the oracle, whose edited bricks lose it: a plant beside a crater was cut flat at the brick's border, its top in
    /// the air). Taken out since, an object leaves these cells too (`pump_unstamps`); told to leave, it has not yet.
    pub(crate) fn keep_stamped(&mut self, b: [i32; 3], cells: &mut Cells) {
        let Some(rt) = self.terrain.as_mut() else { return };
        if rt.spec.scatter.as_ref().is_none_or(|s| s.is_empty()) || !cells.contains(&0) {
            return;
        }
        let o = b.map(|v| v * 16);
        let (lo, hi) = (o.map(f64::from), o.map(|v| f64::from(v + 16)));
        let standing = rt.standing_within(crate::unstamp::STANDS * self.together_s, lo, hi);
        for inst in rt.job.instances_in(lo, hi).into_iter().chain(standing) {
            let Ok(v) = rt.job.variant_volume(inst.rule_index, inst.seed, false) else { continue };
            let lo = |a: usize| 0.max(inst.lo[a].floor() as i32 - 1 - o[a]);
            let hi = |a: usize| 16.min(inst.hi[a].ceil() as i32 + 1 - o[a]);
            for z in lo(2)..hi(2) {
                for y in lo(1)..hi(1) {
                    for x in lo(0)..hi(0) {
                        let c = &mut cells[(x + 16 * y + 256 * z) as usize];
                        if *c == 0 {
                            *c = instance_cell(&v, &inst, o[0] + x, o[1] + y, o[2] + z);
                        }
                    }
                }
            }
        }
    }

    /// Parents asked of the generator arrived (`parentArrived`), with the cells it made: their edited children's octants reduced into
    /// them (read from the store now: the latest), then on up the levels where that changed them.
    pub(crate) fn parents_arrived(&mut self, mut made: Vec<(u8, [i32; 3], Cells)>) {
        let start = Instant::now();
        // (the finest first, each level read only once those under it are up the tree: read all at once, a coarse parent was written back
        // over what a finer one of its batch had just reduced into it, and a far block showed holes)
        made.sort_by_key(|m| m.0);
        let mut made = made.into_iter().peekable();
        while let Some(k) = made.peek().map(|m| m.0) {
            let mut level: Vec<([i32; 3], Cells)> = Vec::new();
            while let Some((_, b, made)) = made.next_if(|m| m.0 == k) {
                let Some(octants) = self.edit_queue.parents.remove(&(k, b)) else { continue };
                let anew = self.edit_queue.anew.remove(&(k, b));
                // (one under it asked since it was sent: both again, that one first)
                if anew && k > 0 && OCT.iter().any(|d| self.edit_queue.asked_anew(k - 1, [2 * b[0] + d[0], 2 * b[1] + d[1], 2 * b[2] + d[2]])) {
                    self.edit_queue.anew.insert((k, b));
                    self.edit_queue.parents.insert((k, b), octants);
                    self.edit_queue.asks.push_back((k, b));
                    continue;
                }
                if k == 0 {
                    self.edit_queue.bare.insert(b, made);
                    continue;
                }
                // (stored or resident since it was asked: those cells; asked anew: what was made, all its edited children in it)
                let there = self.edits.has(k, b) || self.node_at(k, b) > 0;
                let mut made = made;
                if !there || anew {
                    self.edits.generated_for_edit(k, &mut made);
                }
                let before = if there { self.cells_of(k, b) } else { made.clone() };
                let mut cells = if anew { made } else { before.clone() };
                let reduced = if anew { 0xff } else { octants };
                for o in 0..8usize {
                    let child = [2 * b[0] + (o & 1) as i32, 2 * b[1] + ((o >> 1) & 1) as i32, 2 * b[2] + (o >> 2) as i32];
                    if reduced & (1 << o) != 0 {
                        self.edits.reduce_child(&mut cells, o, k - 1, child);
                    }
                }
                if changed_octants(&cells, &before, octants) {
                    level.push((b, cells));
                } else if anew {
                    self.store_edited(k, b, cells);
                }
            }
            if !level.is_empty() {
                self.reduce_levels(k, level);
            }
        }
        self.edit_stats.1 += start.elapsed().as_secs_f64() * 1000.0;
    }

    /// Bricks of level `k0` stored and written where resident, then each parent's octant holding them reduced again, level
    /// by level up to the root (`reduceLevels`), stopping at the first parent whose cells did not change.
    fn reduce_levels(&mut self, k0: u8, start: Vec<([i32; 3], Cells)>) {
        let Some(root_level) = self.terrain.as_ref().map(|t| t.root_level) else { return };
        let mut level = start;
        let mut k = k0;
        loop {
            for (b, cells) in &level {
                self.edits.set(k, *b, cells.clone());
                let id = self.node_at(k, *b);
                if id > 0 {
                    self.write_edited(id, cells.clone());
                }
            }
            // (their resident neighbours buried under the relief are not any more: seen from outside, a buried node has cells
            // 4 times coarser, the walls and floor of a deep crater showed blocks of 16 to 64 cm a few metres away.
            // Open a 2-brick margin ONLY at fine levels `k <= 1` so deep craters unbury rock right beneath the floor,
            // while keeping `±1` at coarse levels `k >= 2` so digging trenches never unburies huge underground bedrock volumes!)
            let pad = if k <= 1 { 2 } else { 1 };
            let mut seen: FxHashSet<[i32; 3]> = FxHashSet::default();
            for (b, _) in &level {
                for dz in -pad..=pad {
                    for dy in -pad..=pad {
                        for dx in -pad..=pad {
                            let n = [b[0] + dx, b[1] + dy, b[2] + dz];
                            if !seen.insert(n) {
                                continue;
                            }
                            let id = self.node_at(k, n);
                            if id > 0 && self.store.open[id] >= 2 {
                                self.store.open[id] = 1;
                                self.store.dirty.insert(id);
                            }
                        }
                    }
                }
            }
            if k >= root_level {
                break;
            }
            // Parents: the octant holding each child reduced again.
            let mut next: FxHashMap<[i32; 3], (Cells, Cells, u8)> = FxHashMap::default();
            for (b, cells) in &level {
                let p = [b[0].div_euclid(2), b[1].div_euclid(2), b[2].div_euclid(2)];
                let o = ((b[0] & 1) + 2 * (b[1] & 1) + 4 * (b[2] & 1)) as usize;
                if !next.contains_key(&p) {
                    let waiting = self.edit_queue.parents.get_mut(&(k + 1, p));
                    if let Some(octants) = waiting {
                        *octants |= 1 << o;
                        continue;
                    }
                    let here = self.made_here(k + 1, p);
                    if !here && !self.edits.has(k + 1, p) && self.node_at(k + 1, p) == 0 {
                        self.edit_queue.parents.insert((k + 1, p), 1 << o);
                        self.edit_queue.asks.push_back((k + 1, p));
                        // (and every one missing over it, at once: asked each when the one under it was back, a crater in deep rock was a trip to the
                        // card a level, before anything of it could be seen)
                        let (mut l, mut q) = (k + 2, p.map(|c| c.div_euclid(2)));
                        while l <= root_level && !self.edit_queue.parents.contains_key(&(l, q)) && !self.edits.has(l, q) && self.node_at(l, q) == 0 {
                            self.edit_queue.parents.insert((l, q), 0);
                            self.edit_queue.asks.push_back((l, q));
                            (l, q) = (l + 1, q.map(|c| c.div_euclid(2)));
                        }
                        continue;
                    }
                    let c = self.cells_of(k + 1, p);
                    next.insert(p, (c.clone(), c, 0));
                }
                let e = next.get_mut(&p).unwrap();
                reduce_octant(&mut e.0, o, NodeCellsRef::Detailed(cells), ThinMode::Off);
                e.2 |= 1 << o;
            }
            level = next
                .into_iter()
                .filter(|(_, (after, before, octants))| changed_octants(after, before, *octants))
                .map(|(p, (after, _, _))| (p, after))
                .collect();
            if level.is_empty() {
                break;
            }
            k += 1;
        }
    }

    /// Edited node `(k, b)` stored with `cells`, and written where it is resident.
    pub(crate) fn store_edited(&mut self, k: u8, b: [i32; 3], cells: Cells) {
        self.walked_whole = None;
        let id = self.node_at(k, b);
        if id > 0 {
            self.write_edited(id, cells.clone());
        }
        self.edits.set(k, b, cells);
    }

    /// A copy of the cells of node `(k, b)` (`cellsOf`): edited, resident, or from the CPU generator.
    fn cells_of(&mut self, k: u8, b: [i32; 3]) -> Cells {
        let mut cells = self.raw_cells(k, b);
        if !self.edits.native(k, b) {
            self.edits.generated_for_edit(k, &mut cells);
        }
        cells
    }

    fn raw_cells(&mut self, k: u8, b: [i32; 3]) -> Cells {
        if let Some(c) = self.edits.get(k, b) {
            return Box::new(*c);
        }
        let id = self.node_at(k, b);
        if id > 0 {
            let kind = self.store.kind[id];
            if kind < 0 {
                if let Some(c) = self.store.cells(id) {
                    return Box::new(c.into_owned());
                }
            }
            return Box::new([kind.max(0) as u8; BRICK_CELLS]);
        }
        let Some(rt) = self.terrain.as_mut() else { return Box::new([0u8; BRICK_CELLS]) };
        self.edit_stats.2 += 1;
        match rt.job.generate_node(k as u32, b[0], b[1], b[2], true) {
            Ok(g) => cells_from(g.content),
            Err(_) => Box::new([0u8; BRICK_CELLS]),
        }
    }

    /// Resident node `(k, b)` of the terrain (brick coordinates of level `k`), or 0 (`nodeAt`).
    pub fn node_at(&self, k: u8, b: [i32; 3]) -> usize {
        self.terrain.as_ref().map_or(0, |rt| match deepest_node(rt, &self.store, k, b) {
            (id, l) if l == k => id,
            _ => 0,
        })
    }

    /// The jobs use the final neighbourhood of the batch. With no original row we know
    /// nothing about the changes and rebuild from the cells, as for a new wall.
    pub(crate) fn normal_job_mask(&self, id: usize) -> u64 {
        let Some(&original) = self.normal_groups.get(&id) else { return u64::MAX };
        let Some(&(_, x, y, z)) = self.terrain.as_ref().and_then(|rt| rt.node_coords.get(&id)) else { return u64::MAX };
        let mut mask = original;
        for i in 0..27 {
            if i == 13 { continue; }
            let d = [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1];
            let b = [x + d[0], y + d[1], z + d[2]];
            if self.edits.has(0, b) {
                let other = self.normal_groups.get(&self.node_at(0, b)).copied().unwrap_or(u64::MAX);
                mask |= facing_groups(other, d);
            }
        }
        mask
    }

    /// Node `id` takes edited cells (`write`): uniform or a brick, open (its children, generated or not, must show the edit
    /// too), its normals made on the GPU once its row is sent (`gpuNormals`: from its cells and the tree around it).
    fn write_edited(&mut self, id: usize, cells: Cells) {
        let s = &mut self.store;
        let uniform = uniform_material_of(&cells);
        // Keep a generated row (or one already in the atlas) outside the edit. Older changes
        // stay marked so another edit before the GPU dispatch cannot lose the first one.
        let generated = self.pending_normals.contains_key(&id);
        let fine = self.terrain.as_ref().and_then(|rt| rt.node_coords.get(&id)).is_some_and(|p| p.0 == 0);
        let mut groups = u64::MAX;
        let resident = self.tree_rows.contains_key(&id) && (!s.modified.contains(&id) || self.normal_groups.contains_key(&id));
        if uniform.is_none() && fine && s.kind[id] < 0 && (generated || resident) {
            if let Some(old) = s.cells(id) {
                groups = normal_groups(&old, &cells);
            }
        }
        if groups == u64::MAX {
            self.normal_groups.remove(&id);
            self.pending_normals.remove(&id);
        } else {
            if let Some(data) = self.pending_normals.get_mut(&id) {
                data.truncate(1024); // the old surface planes are no longer valid
            }
            *self.normal_groups.entry(id).or_default() |= groups;
        }
        s.known.remove(&id);
        s.cover.remove(&id);
        s.normals.remove(&id);
        s.open[id] = 1;
        match uniform {
            Some(m) => {
                s.kind[id] = m as i32;
                s.put_cells(id, None);
                self.gpu_normal_ids.remove(&id);
            }
            None => {
                s.kind[id] = -1;
                s.put_cells(id, Some(cells));
                self.gpu_normal_ids.insert(id);
            }
        }
        s.modified.insert(id);
        s.dirty.insert(id);
        self.edited_first.push(id);
    }

    /// A node just arrived from the generator at `(k, b)` takes its stored cells if it has some (`override`), and is not buried
    /// next to an edit (a crater opens it).
    pub(crate) fn arrived_edited(&mut self, id: usize, k: u8, b: [i32; 3]) {
        if self.edits.is_empty() {
            return;
        }
        if let Some(c) = self.edits.get(k, b) {
            let cells = Box::new(*c);
            self.write_edited(id, cells);
        } else if self.store.open[id] >= 2 && self.near_edit(k, b) {
            self.store.open[id] = 1;
        }
    }

    /// Is a stored edit within two bricks of `(k, b)` (`nearEdit`, widened for deep blast craters)?
    pub fn near_edit(&self, k: u8, b: [i32; 3]) -> bool {
        if !self.edits.near(k, b, 2) {
            return false;
        }
        for dz in -2..=2 {
            for dy in -2..=2 {
                for dx in -2..=2 {
                    if self.edits.has(k, [b[0] + dx, b[1] + dy, b[2] + dz]) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// The resident node the deepest over node `(k, b)` of the terrain, down to itself, and its level; 0: none.
pub(crate) fn deepest_node(rt: &TerrainRuntime, store: &BrickTree, k: u8, b: [i32; 3]) -> (usize, u8) {
    let r = rt.root_level;
    if k > r {
        return (0, r);
    }
    let up = 1i32 << (r - k);
    let rc = [b[0].div_euclid(up), b[1].div_euclid(up), b[2].div_euclid(up)];
    let s = rt.slots;
    let slot = (rc[0].rem_euclid(s[0]) + s[0] * (rc[1].rem_euclid(s[1]) + s[1] * rc[2].rem_euclid(s[2]))) as usize;
    if rt.slot_coords.get(slot).copied().flatten() != Some(rc) {
        return (0, r);
    }
    let mut id = store.roots.get(slot).copied().unwrap_or(0);
    let mut l = r;
    while id > 0 && l > k {
        let first = store.child[id as usize];
        if first <= 0 {
            break;
        }
        let sh = 1i32 << (l - 1 - k);
        id = first + (b[0].div_euclid(sh) & 1) + 2 * (b[1].div_euclid(sh) & 1) + 4 * (b[2].div_euclid(sh) & 1);
        l -= 1;
    }
    (id.max(0) as usize, l)
}

/// Did any of the `octants` of `after` change from `before`?
fn changed_octants(after: &[u8; BRICK_CELLS], before: &[u8; BRICK_CELLS], octants: u8) -> bool {
    for o in 0..8usize {
        if octants & (1 << o) == 0 {
            continue;
        }
        let base = (o & 1) * 8 + ((o >> 1) & 1) * 128 + (o >> 2) * 2048;
        for z in 0..8 {
            for y in 0..8 {
                let row = base + 16 * y + 256 * z;
                if after[row..row + 8] != before[row..row + 8] {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appearance_is_a_reversible_copy_even_after_real_edits() {
        let mut a = TerrainAppearance::default();
        let b = [-2, 0, 1];
        // Last x, first y, second z. The next x falls in the next brick.
        let marks = [([-17, 0, 17], 7), ([-16, 0, 17], 0), ([-17, 1, 17], 8)];
        let mut base = [2; BRICK_CELLS];
        base[287] = 0;
        a.replace(marks);
        assert_eq!(a.refresh.len(), 2);
        assert!(a.refresh.contains(&b));
        a.refresh.clear();
        let mut staged = base;
        a.apply(b, &mut staged);
        assert_eq!((staged[271], staged[287]), (7, 0));
        assert_eq!(base[271], 2);
        // A uniform source can also have a temporary hole.
        let mut neighbour = [3; BRICK_CELLS];
        a.apply([-1, 0, 1], &mut neighbour);
        assert_eq!(neighbour[256], 0);
        assert_eq!(neighbour.iter().filter(|&&m| m == 0).count(), 1);
        // Switching to a packed source, a new excavation and a new material.
        let packed = tp_voxel::PackedCells::of(&base);
        let mut staged = packed.cells();
        a.apply(b, &mut staged);
        assert_eq!(staged[271], 7);
        assert_eq!(packed[271], 2);
        base[271] = 0;
        let mut staged = base;
        a.apply(b, &mut staged);
        assert_eq!(staged[271], 0);
        base[271] = 4;
        a.replace([]);
        assert_eq!(a.refresh.len(), 2);
        let mut staged = base;
        a.apply(b, &mut staged);
        assert_eq!(staged, base);
    }

    #[test]
    fn appearance_refreshes_only_the_affected_rows() {
        let mut a = TerrainAppearance::default();
        let marks: Vec<_> = (0..4096).map(|i| ([i % 64, 0, i / 64], 5)).collect();
        a.replace(marks.iter().copied());
        assert_eq!(a.refresh.len(), 16);
        a.refresh.clear();
        a.replace(marks.iter().copied());
        assert!(a.refresh.is_empty());
        a.replace(marks.iter().skip(1).copied());
        assert_eq!(a.refresh.len(), 1);
        assert!(a.refresh.contains(&[0; 3]));
        a.replace([]);
        assert_eq!(a.refresh.len(), 16);
        assert!(a.cells.is_empty());
    }

    #[test]
    fn every_cut_and_its_gradient_neighbours_get_fresh_normals() {
        let before = [1u8; BRICK_CELLS];
        assert_eq!(normal_groups(&before, &[2u8; BRICK_CELLS]), 0);
        let mut after = before;
        for cell in 0..BRICK_CELLS {
            let (x, y, z) = (cell % 16, cell / 16 % 16, cell / 256);
            let mut expected = 0u64;
            for k in z.saturating_sub(1)..=(z + 1).min(15) {
                for j in y.saturating_sub(1)..=(y + 1).min(15) {
                    for i in x.saturating_sub(1)..=(x + 1).min(15) {
                        expected |= 1 << (i / 4 + 4 * (j / 4) + 16 * (k / 4));
                    }
                }
            }
            after[cell] = 0;
            assert_eq!(normal_groups(&before, &after), expected);
            assert_eq!(normal_groups(&after, &before), expected);
            after[cell] = 1;
        }
    }

    #[test]
    fn changed_groups_cross_faces_edges_and_corners() {
        for i in 0..27 {
            let d = [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1];
            for g in 0..64 {
                let t = [g % 4 + 3 * d[0], g / 4 % 4 + 3 * d[1], g / 16 + 3 * d[2]];
                let expected = if t.iter().all(|v| (0..4).contains(v)) {
                    1u64 << (t[0] + 4 * t[1] + 16 * t[2])
                } else {
                    0
                };
                assert_eq!(facing_groups(1u64 << g, d), expected);
            }
        }
        crate::shaders::ShaderLibrary::validate_wgsl("normals", include_str!("../../../shaders/normals.wgsl")).unwrap();
    }

    #[test]
    fn a_shallow_cut_keeps_the_surrounding_plane() {
        // A 6% ramp, a spherical cut of radius 6 cells centred on four meeting bricks.
        let height = |x: f64, z: f64| 8.0 + 0.06 * (0.8 * (x - 16.0) + 0.6 * (z - 16.0));
        let offset = |v: usize| (v as f64 + 0.5 - 16.0).powi(2);
        let mut masks = [0u64; 4];
        for (i, mask) in masks.iter_mut().enumerate() {
            let mut before = [0u8; BRICK_CELLS];
            let mut after = before;
            for c in 0..BRICK_CELLS {
                let (x, y, z) = (16 * (i % 2) + c % 16, c / 16 % 16, 16 * (i / 2) + c / 256);
                before[c] = u8::from((y as f64) < height(x as f64, z as f64));
                if offset(x) + offset(y + 8) + offset(z) >= 36.0 {
                    after[c] = before[c];
                }
            }
            *mask = normal_groups(&before, &after);
        }
        let mut kept = 0;
        for x in 0..32 {
            for z in 0..32 {
                if offset(x) + offset(z) < 100.0 {
                    continue;
                }
                let y = height(x as f64, z as f64).ceil() as usize - 1;
                let group = x % 16 / 4 + 4 * (y / 4) + 16 * (z % 16 / 4);
                let mut mask = 0;
                for (i, m) in masks.iter().enumerate() {
                    let dx = (i % 2) as i32 - (x / 16) as i32;
                    let dz = (i / 2) as i32 - (z / 16) as i32;
                    mask |= facing_groups(*m, [dx, 0, dz]);
                }
                if mask & (1u64 << group) == 0 {
                    kept += 1;
                }
            }
        }
        // A full recomputation used to replace every one of these 708 surface samples.
        assert_eq!(kept, 704);
    }

    #[test]
    fn a_changed_octant_is_seen_and_an_unchanged_one_is_not() {
        let before = Box::new([3u8; BRICK_CELLS]);
        let mut after = before.clone();
        // (cell (9, 1, 1): octant 1)
        after[9 + 16 + 256] = 0;
        assert!(changed_octants(&after, &before, 1 << 1));
        assert!(!changed_octants(&after, &before, 0xff & !(1 << 1)));
    }

    #[test]
    fn the_store_knows_the_neighbours_of_its_edits() {
        let mut s = EditStore::default();
        s.set(2, [10, -3, 4], Box::new([1u8; BRICK_CELLS]));
        assert!(s.has(2, [10, -3, 4]));
        assert!(s.near(2, [11, -2, 5], 1));
        assert!(!s.near(2, [13, -3, 4], 1));
        assert!(!s.near(1, [10, -3, 4], 1));
    }
}
