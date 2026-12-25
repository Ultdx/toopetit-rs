//! The relaxation of granular and cohesive matter (`granular.ts`: `outside`, `collect`, `relax`, `check`, `crumble`): the cells around an
//! edit are checked, a pass every other step. Sand slides down to its angle of repose, matter with nothing under it falls as grains,
//! cohesive matter past its ledge or its roof's span crumbles.
//!
//! - A top grain is compared with the columns beside it: the drop D_k counted from the grain's own level, unstable at D_1 ≥ 2, D_2 ≥ 3,
//!   D_4 ≥ 4 or D_8 > 8 tan θ (Invariant #8).
//! - What is done a pass is counted (`RELAX_CHECKS` cells), never timed: the oracle's result with its clock frozen.
//! - The order of the checks decides what comes of them: the queues are the oracle's `Set`s (the order cells were added), filled brick by
//!   brick as its marks are flushed.

use std::collections::VecDeque;

use glam::{DVec3, IVec3};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::granular::{Grain, Granular, MAX_CLUMP, MAX_DROP, POUR_DROP, RELAX_CHECKS, REPOSE_BASE};
use crate::granular_throw::piece_side;
use crate::hollows::{Hollows, Look, Walk};
use crate::static_matter::ObjectId;

/// Cells of a layer crumbling together at most (`CRUMBLE_REGION`).
pub const CRUMBLE_REGION: usize = 256;
/// Columns of a roof come down as one block at most, and the cells above each (`COLLAPSE_REGION`, `COLLAPSE_DEPTH`).
pub const COLLAPSE_REGION: usize = 4096;
pub const COLLAPSE_DEPTH: i32 = 256;
/// A walk to a cell's supports goes cell by cell this far; further, past those known to have too little under them.
const NEAR: i32 = 8;
/// In a game's budget, the cells a check may write for one more of its count: a roof come down is a pass's work.
const WRITTEN_A_CHECK: usize = 32;
/// The same, the cells it may look at to find what holds a roof: under a wide one, a check looks at thousands.
const LOOKED_A_CHECK: u64 = 16;
/// The cells a check may look at in a game's budget before the search of a roof that comes down is left for the next pass, which goes on from there.
const LOOKED_MOST: u64 = 6_000;
/// Cells read again from what is kept of their columns, for one more of those looked at.
const KNOWN_A_LOOK: u64 = 32;
/// The cells of a roof a game's pass takes down (and those of the last block begun): the others found with them come down over the next ones.
const DOWN_A_PASS: usize = 4_096;
/// The roofs whose search is kept from pass to pass, the oldest let go.
const SEARCHES: usize = 4;
/// How far up a hollow is read, where a roof meets it.
const HOLLOW_MOST: i32 = 32;
/// Fewer cells than this: no block, crumbled as usual (`RUBBLE_LIMIT`).
pub const RUBBLE_LIMIT: usize = 512;
/// Reach of the relaxation around an edit from outside (`ZONE_MARGIN`, cells).
pub const ZONE_MARGIN: i32 = 24;
/// A game's falls as cells ([`Relaxation::cells_fall`]): onto matter this many cells under at most; deeper, they fly.
pub const FALL_MOST: i32 = 256;

const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
/// The ways across, each beside its opposite as in [`DIRS`]: a cell further is √2 of one.
const ACROSS: [(i32, i32); 4] = [(1, 1), (-1, -1), (1, -1), (-1, 1)];

/// Where grains lie: the terrain (`None`, its cells across its columns) or a static object (its cells).
pub type Space = Option<ObjectId>;

/// The matter the grains read and write (`Space`, for every space at once: a check in one may lay grains in another).
pub trait GrainWorld {
    /// Matter at a cell; 255: unknown, or another object's.
    fn get(&mut self, s: Space, x: i32, y: i32, z: i32) -> u8;
    /// Matter of the space itself at a cell.
    fn matter(&mut self, s: Space, x: i32, y: i32, z: i32) -> u8;
    /// The cells read empty by [`Self::get`] from (x, y − 1, z) down, counted from 1, `most` at most (`drop`'s run): what `get` gives
    /// cell by cell; a world may read a column brick by brick.
    fn drop_run(&mut self, s: Space, x: i32, y: i32, z: i32, most: i32) -> i32 {
        let mut d = 1;
        while d < most && self.get(s, x, y - d, z) == 0 {
            d += 1;
        }
        d
    }
    /// A cell written; false where it cannot be, or holds `m` already.
    fn set(&mut self, s: Space, x: i32, y: i32, z: i32, m: u8) -> bool;
    /// The cells with matter (or unknown) under a cell one after the other, `most` at most: what a roof's cell asks of each of those that could hold it.
    fn solid_run(&mut self, s: Space, x: i32, y: i32, z: i32, most: i32) -> i32 {
        (1..=most).take_while(|j| self.get(s, x, y - j, z) != 0).count() as i32
    }
    /// The world point of a cell's centre (`x` may lie between cells).
    fn world(&self, s: Space, x: f64, y: f64, z: f64) -> DVec3;
    /// Whether the space is still there, and holds matter that moves (`holdsGranular`).
    fn holds(&mut self, _s: Space) -> bool {
        true
    }
    /// Whether the space's own down is the world's, or near it: matter settles by the space's cells, and flies by the world's. In one that leans, what settling
    /// took off fell back where it was, without end. There, what is laid stays.
    fn upright(&self, _s: Space) -> bool {
        true
    }
    /// Whether the space is an object resting on a support: it never crumbles (`restsOn`).
    fn rests(&self, _s: Space) -> bool {
        false
    }
    /// The first cell of the terrain's column holding (`x`, `z`); `None` in an object: its roofs never come down as one block.
    fn column_base(&mut self, _s: Space, _x: i32, _z: i32) -> Option<IVec3> {
        None
    }
    /// The columns of the terrain (64 cells a side) others than the grains have written since this was last asked, or that came.
    fn written(&mut self) -> Vec<(i32, i32)> {
        Vec::new()
    }
    /// Whether a column holds the space's own matter alone, nothing of another object's nor a body's: what it holds changes by what is written there.
    fn alone(&mut self, _s: Space, _x: i32, _z: i32) -> bool {
        false
    }
    /// A grain about to fly: false to keep it out of the grains in flight (a test's record).
    fn spawned(&mut self, _g: &Grain) -> bool {
        true
    }
    /// Whether static matter holds a world point (`solidXYZ`; unknown: solid).
    fn solid(&mut self, p: DVec3) -> bool;
    /// One cell of matter `m` laid at a world point, in what holds it from below (`place`); `None` where it cannot be.
    fn place(&mut self, p: DVec3, m: u8) -> Option<(Space, IVec3)>;
    /// Whether what a grain landed on at `p` is not ready for it yet: it waits there at rest (`reading`).
    fn waits(&mut self, _p: DVec3) -> bool {
        false
    }
    /// Around a deposit at `p`: what is kept of the matter's tops there is out of date (`forgetTops`).
    fn laid_at(&mut self, _p: DVec3) {}
    /// The terrain's brick holding a point: its corners when it is empty; `None` without terrain (`emptyBrick`).
    fn empty_brick(&mut self, _p: DVec3) -> Option<Option<[DVec3; 2]>> {
        None
    }
    /// The highest top of the static matter over a box of x and z (`pathTop`); NaN without terrain, or where it is not loaded.
    fn top(&mut self, _lo: [f64; 2], _hi: [f64; 2]) -> f64 {
        f64::NAN
    }
    /// The boxes of the movable rigid bodies a grain may come to rest on (`movable`: fragments are transient).
    fn movable(&mut self) -> Vec<[DVec3; 2]> {
        Vec::new()
    }
    /// The dynamic body whose matter is at a point, and whether it is a transient fragment (`voxelBody`).
    fn body(&mut self, _p: DVec3) -> Option<(ObjectId, bool)> {
        None
    }
    /// The cells `ms` laid on a body around a point (`onBody`): how many.
    fn on_body(&mut self, _body: ObjectId, _p: DVec3, _ms: &[u8]) -> usize {
        0
    }
}

/// A set of cells as a JS `Set`: taken in the order they were added; a cell taken out, then added again, comes last.
#[derive(Default)]
pub(crate) struct Cells {
    order: VecDeque<(u64, u32)>,
    at: FxHashMap<u64, u32>,
    next: u32,
}

/// (24 bits for x and z, 16 for y: ± 83 km, ± 327 m)
fn key(x: i32, y: i32, z: i32) -> u64 {
    (((x + (1 << 23)) as u64 & 0xff_ffff) << 40) | (((z + (1 << 23)) as u64 & 0xff_ffff) << 16) | ((y + (1 << 15)) as u64 & 0xffff)
}

fn cell(k: u64) -> IVec3 {
    IVec3::new((k >> 40) as i32 - (1 << 23), (k & 0xffff) as i32 - (1 << 15), (k >> 16 & 0xff_ffff) as i32 - (1 << 23))
}

impl Cells {
    fn insert(&mut self, k: u64) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.at.entry(k) {
            e.insert(self.next);
            self.order.push_back((k, self.next));
            self.next = self.next.wrapping_add(1);
        }
    }

    fn remove(&mut self, k: u64) {
        self.at.remove(&k);
    }

    /// A cell just taken out, the first again.
    fn put_back(&mut self, k: u64) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.at.entry(k) {
            e.insert(self.next);
            self.order.push_front((k, self.next));
            self.next = self.next.wrapping_add(1);
        }
    }

    fn pop(&mut self) -> Option<u64> {
        while let Some((k, n)) = self.order.pop_front() {
            if self.at.get(&k) == Some(&n) {
                self.at.remove(&k);
                return Some(k);
            }
        }
        None
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().filter(|(k, n)| self.at.get(k) == Some(n)).map(|e| e.0)
    }
}

/// The cells of a brick marked to check, one bit each, in the order of a scan of the brick (x, then y, then z).
struct Marks {
    brick: IVec3,
    cells: [u64; 64],
}

/// The cells written in a column of the terrain or in an object since they were last collected (`VoxelObject.edited`), in the space's
/// cells; those past `mark` come from outside the relaxation.
struct Edits {
    space: Space,
    column: (i32, i32),
    cells: Vec<IVec3>,
    /// The first of them not collected yet.
    from: usize,
    mark: usize,
}

/// A settling deadline (`calm`): matter within `r` of `c` slides and crumbles no more from step `at` on.
#[derive(Debug, Clone, Copy)]
pub struct Calm {
    pub c: DVec3,
    pub r: f64,
    pub at: u64,
}

/// What the relaxation did since the start (`stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RelaxStats {
    pub moved: u64,
    /// Cells checked (`check`), and of them slid and crumbled.
    pub checks: u64,
    pub slid: u64,
    pub crumbled: u64,
    /// Cells of roofs come down as one block.
    pub collapsed: u64,
    /// Clumps and grains moved straight down as cells instead of flying ([`Relaxation::cells_fall`]).
    pub fell_as_cells: u64,
    /// Cells looked at to find what holds a roof (`held`): what it costs. Those read again from what is kept of their columns.
    pub looked: u64,
    pub known: u64,
    /// Passes that left the search of a roof to the next.
    pub left: u64,
}

/// The relaxation's state: the cells to check, where they may move, the edits not collected yet.
#[derive(Default)]
pub struct Relaxation {
    /// The cells with nothing under them, checked first, then the others; per space.
    queues: [Vec<(Space, Cells)>; 2],
    /// The 16³ cells of each space where grains may move.
    zones: FxHashMap<Space, FxHashSet<IVec3>>,
    edits: Vec<Edits>,
    edited: FxHashMap<(Space, (i32, i32)), usize>,
    marks: Vec<Marks>,
    marked: FxHashMap<IVec3, usize>,
    last: Option<(IVec3, usize)>,
    /// The cells of a roof seen to stand over nothing, or too little.
    hollows: Hollows,
    /// A roof that comes down is being searched: each walk begins by what is known of its line, from its first cell on.
    searching: bool,
    /// The count of cells looked at past which a check leaves its search to the next pass (a game's budget), and whether the last one did.
    looked_most: Option<u64>,
    left: bool,
    /// The roofs whose search, or whose fall, was left to the next pass.
    searches: Vec<Search>,
    /// Cells written since the start, for what a check costs.
    written: usize,
    pub calms: Vec<Calm>,
    /// The steps since the start: a pass every other one, the first direction a grain looks in turned by it.
    pub pass: u64,
    pub stats: RelaxStats,
    /// A game's budget a pass, counted (Invariant #8, never timed): the cells checked and the edited cells collected (`None`: the
    /// oracle's, `RELAX_CHECKS` checked and every edit collected). What is left waits for the next pass.
    pub budget: Option<(usize, usize)>,
    /// A game's: what the flow drops in the terrain (a clump with nothing under it, a grain poured off an edge) is moved straight down
    /// its column onto the matter under it, `FALL_MOST` cells at most, in its check, its cells stacked there for the slide to spread;
    /// over a body, deeper, or in an object it flies as the oracle's grains (off: the oracle's, every one flies, and what lands is laid
    /// as a heap over 5 × 5 columns: at a game's budget, in `dunes`' digs and blasts, 2 000 grains in the air and half the flow's cost).
    pub cells_fall: bool,
    /// A game's: a roof is held across x and z too, by supports as near (off: the oracle's, along x and z alone. Over the crossing of two galleries both follow a gallery and find
    /// none: the roof came down, its four corners 1.4 m away).
    pub across: bool,
    /// A game's: matter lower than the ceiling beside it hangs from the layer that goes on over both, by a ledge's depth at most (off: the oracle's, which asks of a cell's own
    /// layer alone. Where two vaults cross, or a low room meets a higher one, the lower ceiling finds the other's air at its side, and comes down).
    pub hangs: bool,
    /// A game's: a pass every step instead of every other one, its budget a step's (the work of a pass spread over both: what a step
    /// takes at most halved; the oracle's goldens, a pass every other step).
    pub every_step: bool,
}

/// A roof that comes down: the columns found with nothing to hold them around a cell of it, on its layer; then how high each goes, all of it still there; then their fall.
struct Search {
    space: Space,
    from: IVec3,
    region: Vec<(i32, i32)>,
    seen: FxHashSet<(i32, i32)>,
    /// Those of `region` whose neighbours were looked at; once it falls, those come down.
    done: usize,
    /// The cells of each that come down.
    high: Vec<i32>,
    /// Once it falls, the edge of its pieces (0: it does not yet), and the cell they are cut from.
    side: u8,
    base: IVec3,
}

impl Search {
    fn new(space: Space, from: IVec3) -> Self {
        Self { space, from, region: vec![(from.x, from.z)], seen: FxHashSet::from_iter([(from.x, from.z)]), done: 0, high: Vec::new(), side: 0, base: IVec3::ZERO }
    }
}

const URGENT: usize = 0;
const ACTIVE: usize = 1;

fn queue(q: &mut Vec<(Space, Cells)>, s: Space) -> &mut Cells {
    let i = q.iter().position(|e| e.0 == s).unwrap_or_else(|| {
        q.push((s, Cells::default()));
        q.len() - 1
    });
    &mut q[i].1
}

impl RelaxStats {
    /// What finding what holds the roofs has cost, in cells looked at.
    pub fn looks(&self) -> u64 {
        self.looked + self.known / KNOWN_A_LOOK
    }
}

impl Relaxation {
    fn keep(&mut self, f: Search) {
        if self.searches.len() >= SEARCHES {
            // (never one that is falling: its other half would hang)
            if let Some(i) = self.searches.iter().position(|f| f.side == 0) {
                self.searches.remove(i);
            }
        }
        self.searches.push(f);
    }

    /// A cell was laid by a grain in flight.
    pub(crate) fn laid(&mut self, s: Space, c: IVec3) {
        self.hollows.wrote(s, c.x, c.y, c.z, true);
    }

    /// Whether this check has looked at all the cells it may.
    fn looked_enough(&self) -> bool {
        self.looked_most.is_some_and(|most| self.stats.looks() > most)
    }

    /// The cells to check, as the next pass reads them.
    pub fn queued(&self) -> impl Iterator<Item = (Space, IVec3)> + '_ {
        self.queues.iter().flatten().flat_map(|(s, c)| c.iter().map(|k| (*s, cell(k))))
    }

    /// The cells with nothing under them queued, and the others.
    pub fn queued_count(&self) -> [usize; 2] {
        [URGENT, ACTIVE].map(|q| self.queues[q].iter().map(|e| e.1.at.len()).sum())
    }

    /// Whether cells are queued, or edits not collected yet (`busy`, the grains in flight aside).
    pub fn busy(&self) -> bool {
        self.queued_count() != [0, 0] || self.edits.iter().any(|e| !e.cells.is_empty())
    }

    /// The edits not collected yet and the zones forgotten: nothing will relax.
    pub fn forget(&mut self) {
        self.edits.clear();
        self.edited.clear();
        self.zones.clear();
        self.hollows.clear();
        self.searches.clear();
    }

    /// The list of the cells written in a column of the terrain, or in an object (`column` (0, 0)). The lists are collected in the order
    /// they were made, kept until nothing is left to settle.
    pub fn track(&mut self, s: Space, column: (i32, i32)) -> usize {
        let edits = &mut self.edits;
        *self.edited.entry((s, column)).or_insert_with(|| {
            edits.push(Edits { space: s, column, cells: Vec::new(), from: 0, mark: 0 });
            edits.len() - 1
        })
    }

    /// A cell written: what lies around it is checked at the next pass.
    pub fn edit(&mut self, s: Space, c: IVec3) {
        let i = self.track(s, if s.is_none() { (c.x >> 6, c.z >> 6) } else { (0, 0) });
        self.edits[i].cells.push(c);
    }

    /// Another cell written in the list [`track`](Self::track) gave.
    pub fn edit_in(&mut self, list: usize, c: IVec3) {
        self.edits[list].cells.push(c);
    }

    /// The 16³ cells of a space where grains may move: the box `lo`..`hi` and `margin` around it (`zone`).
    pub fn zone(&mut self, s: Space, lo: IVec3, hi: IVec3, margin: i32) {
        let set = self.zones.entry(s).or_default();
        for z in (lo.z - margin) >> 4..=(hi.z + margin) >> 4 {
            for y in (lo.y - margin) >> 4..=(hi.y + margin) >> 4 {
                for x in (lo.x - margin) >> 4..=(hi.x + margin) >> 4 {
                    set.insert(IVec3::new(x, y, z));
                }
            }
        }
    }

    fn mark(&mut self, x: i32, y: i32, z: i32) {
        let brick = IVec3::new(x >> 4, y >> 4, z >> 4);
        let i = match self.last {
            Some((b, i)) if b == brick => i,
            _ => {
                let marks = &mut self.marks;
                let i = *self.marked.entry(brick).or_insert_with(|| {
                    marks.push(Marks { brick, cells: [0; 64] });
                    marks.len() - 1
                });
                self.last = Some((brick, i));
                i
            }
        };
        let k = ((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize;
        self.marks[i].cells[k >> 6] |= 1 << (k & 63);
    }

    /// A settling deadline around `c` (radius `r`) from step `at` (`calm`).
    pub fn calm(&mut self, c: DVec3, r: f64, at: u64) {
        self.calms.push(Calm { c, r, at });
    }
}

impl Granular {
    /// A cell written by the grains themselves: its neighbours are checked again.
    fn write<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, m: u8) -> bool {
        let done = w.set(s, x, y, z, m);
        if done {
            self.relaxation.edit(s, IVec3::new(x, y, z));
            self.relaxation.hollows.wrote(s, x, y, z, m != 0);
            self.relaxation.written += 1;
        }
        done
    }

    /// The edits made since the last step's end (`outside`: commands, merges) open a zone around them.
    pub fn outside<W: GrainWorld + ?Sized>(&mut self, w: &mut W) {
        let r = &mut self.relaxation;
        let boxes: Vec<(Space, IVec3, IVec3)> = r
            .edits
            .iter()
            .filter(|e| e.cells.len() > e.mark && w.holds(e.space))
            .map(|e| {
                let new = &e.cells[e.mark..];
                let box_of = |a: (IVec3, IVec3), c: &IVec3| (a.0.min(*c), a.1.max(*c));
                let (lo, hi) = new.iter().fold((IVec3::MAX, IVec3::MIN), box_of);
                (e.space, lo, hi)
            })
            .collect();
        for (s, lo, hi) in boxes {
            r.zone(s, lo, hi, ZONE_MARGIN);
            r.hollows.forget(s, lo, hi);
        }
    }

    /// Whether this step relaxes (one in two, 30 Hz); the edits are collected then (`advance`).
    pub fn gather<W: GrainWorld + ?Sized>(&mut self, w: &mut W, tick: u64) -> bool {
        let r = &mut self.relaxation;
        r.pass += 1;
        if r.pass & 1 == 0 && !r.every_step {
            return false;
        }
        // (a deadline is kept 10 s past its step: a later dig there settles again)
        r.calms.retain(|k| tick < k.at + 600);
        self.collect(w);
        true
    }

    /// The pass itself (`relax`), then the zones closed when nothing is left to settle.
    pub fn settle<W: GrainWorld + ?Sized>(&mut self, w: &mut W, tick: u64) {
        let kept = self.relaxation.budget.is_some();
        let written = w.written();
        self.relaxation.hollows.forget_columns(&written);
        self.relaxation.hollows.begin(kept, |s, x, z| w.alone(s, x, z));
        self.relax(w, tick);
        self.relaxation.hollows.end();
        let r = &mut self.relaxation;
        // (a game's budget leaves edits to collect at the next pass: the zones kept for them; the oracle's clears them, its own writes
        // of the pass then read outside any zone)
        let pending = r.budget.is_some() && r.edits.iter().any(|e| !e.cells.is_empty());
        if self.grains.is_empty() && r.queues.iter().all(|q| q.is_empty()) && !pending {
            r.zones.clear();
            r.edits.retain(|e| !e.cells.is_empty());
            r.edited = r.edits.iter().enumerate().map(|(i, e)| ((e.space, e.column), i)).collect();
        }
    }

    /// The end of a step: what is edited from here on comes from outside.
    pub fn end_step(&mut self) {
        for e in &mut self.relaxation.edits {
            e.mark = e.cells.len();
        }
    }

    /// Every cell written wakes those that may now move (`collect`): itself, the cells below and above it, those beside all three.
    fn collect<W: GrainWorld + ?Sized>(&mut self, w: &mut W) {
        let mut room = self.relaxation.budget.map_or(usize::MAX, |b| b.1);
        for i in 0..self.relaxation.edits.len() {
            let s = self.relaxation.edits[i].space;
            // (past the pass's budget, its last cells wait for the next pass, where they are: moved to a list of their own at each pass, those of a
            // long gallery cost more than the pass)
            let e = &mut self.relaxation.edits[i];
            let mut cells = std::mem::take(&mut e.cells);
            let from = std::mem::take(&mut e.from);
            let to = from + (cells.len() - from).min(room);
            room -= to - from;
            if w.holds(s) && w.upright(s) {
                for (k, c) in cells[from..to].iter().enumerate() {
                    for y in c.y - 1..=c.y + 1 {
                        for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                            self.relaxation.mark(c.x + dx, y, c.z + dz);
                        }
                    }
                    // (the oracle's test, on its flat list of x, y, z: a flush at two of the multiples of 256 cells in four)
                    if (3 * (k + 1)) & 767 == 0 {
                        self.flush_marks(w, s);
                    }
                }
                self.flush_marks(w, s);
            }
            let e = &mut self.relaxation.edits[i];
            if to == cells.len() {
                cells.clear();
            } else if to > cells.len() / 2 {
                cells.drain(..to);
            } else {
                e.from = to;
            }
            (e.cells, e.mark) = (cells, e.from);
        }
    }

    /// The marked cells that may move queued (`flushMarks`), brick by brick in the order marked, their cells in the order of a scan.
    fn flush_marks<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space) {
        let mut marks = std::mem::take(&mut self.relaxation.marks);
        self.relaxation.marked.clear();
        self.relaxation.last = None;
        for m in &marks {
            if !self.relaxation.zones.get(&s).is_some_and(|z| z.contains(&m.brick)) {
                continue;
            }
            for (i, &word) in m.cells.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let k = ((i as i32) << 6) + bits.trailing_zeros() as i32;
                    bits &= bits - 1;
                    let (x, y, z) = (m.brick.x * 16 + (k & 15), m.brick.y * 16 + (k >> 4 & 15), m.brick.z * 16 + (k >> 8));
                    if !self.table.moves[w.matter(s, x, y, z) as usize] {
                        continue;
                    }
                    let under = w.get(s, x, y - 1, z);
                    if under != 0 && !self.may_move_on(w, s, x, y, z) {
                        continue;
                    }
                    queue(&mut self.relaxation.queues[if under == 0 { URGENT } else { ACTIVE }], s).insert(key(x, y, z));
                }
            }
        }
        marks.clear();
        self.relaxation.marks = marks;
    }

    /// Whether a cell with matter under it can move at all (`mayMoveOn`): sand free above or on three sides; cohesive matter as a needle,
    /// nothing above, one neighbour at most on its layer and under it.
    fn may_move_on<W: GrainWorld + ?Sized>(&self, w: &mut W, s: Space, x: i32, y: i32, z: i32) -> bool {
        let m = w.get(s, x, y, z);
        let above = w.get(s, x, y + 1, z);
        if self.table.is_granular(m) {
            return above == 0 || sides(w, s, x, y, z) <= 1;
        }
        above == 0 && sides(w, s, x, y, z) <= 1 && sides(w, s, x, y - 1, z) <= 1
    }

    /// At most `RELAX_CHECKS` cells checked (`relax`): those with nothing under them first.
    /// In play mode (`budget.is_some()`), interleaves a 30% share for `ACTIVE` slope relaxation alongside `URGENT`
    /// ceiling falls (so fallen sand spreads smoothly while a tunnel collapses) and weights expensive cohesive
    /// `crumble`/`held` checks so digging grass/soil trenches stays inside the 60 Hz step budget.
    fn relax<W: GrainWorld + ?Sized>(&mut self, w: &mut W, tick: u64) {
        let Some((total_budget, _)) = self.relaxation.budget else {
            // Oracle mode: exact deterministic drain of URGENT then ACTIVE up to RELAX_CHECKS.
            let mut budget = RELAX_CHECKS;
            for q in [URGENT, ACTIVE] {
                while let Some(s) = self.relaxation.queues[q].first().map(|e| e.0) {
                    while !self.relaxation.queues[q][0].1.at.is_empty() {
                        if budget == 0 {
                            return;
                        }
                        budget -= 1;
                        let Some(k) = self.relaxation.queues[q][0].1.pop() else { break };
                        let c = cell(k);
                        self.relaxation.stats.checks += 1;
                        if self.check(w, s, c.x, c.y, c.z, tick) {
                            self.relaxation.stats.moved += 1;
                        }
                    }
                    self.relaxation.queues[q].remove(0);
                }
            }
            return;
        };

        let left_before = self.relaxation.stats.left;
        let run_queue = |me: &mut Self, w: &mut W, q: usize, mut share: usize| -> usize {
            while share > 0 {
                let Some(s) = me.relaxation.queues[q].first().map(|e| e.0) else { break };
                while share > 0 && !me.relaxation.queues[q][0].1.at.is_empty() {
                    let Some(k) = me.relaxation.queues[q][0].1.pop() else { break };
                    let c = cell(k);
                    let m = w.get(s, c.x, c.y, c.z);
                    let cohesive = !me.table.is_granular(m) && me.table.overhang[m as usize] > 0;
                    me.relaxation.stats.checks += 1;
                    let (before, looked) = (me.relaxation.written, me.relaxation.stats.looks());
                    (me.relaxation.looked_most, me.relaxation.left) = (Some(looked + LOOKED_MOST), false);
                    let moved = me.check(w, s, c.x, c.y, c.z, tick);
                    me.relaxation.looked_most = None;
                    if me.relaxation.left {
                        me.relaxation.stats.left += 1;
                        me.relaxation.queues[q][0].1.put_back(k);
                        return 0;
                    }
                    let written = me.relaxation.written - before;
                    if moved {
                        me.relaxation.stats.moved += 1;
                    }
                    let cost = if cohesive { if moved { 20 + written / WRITTEN_A_CHECK } else { 4 } } else { 1 };
                    share = share.saturating_sub(cost + ((me.relaxation.stats.looks() - looked) / LOOKED_A_CHECK) as usize);
                }
                if me.relaxation.queues[q][0].1.at.is_empty() {
                    me.relaxation.queues[q].remove(0);
                }
            }
            share
        };

        let has_urgent = self.relaxation.queues[URGENT].iter().any(|e| !e.1.at.is_empty());
        let has_active = self.relaxation.queues[ACTIVE].iter().any(|e| !e.1.at.is_empty());
        // (a roof found whole goes on coming down before anything else, for what it writes)
        let before = self.relaxation.written;
        if let Some(i) = self.relaxation.searches.iter().position(|f| f.side > 0) {
            let f = self.relaxation.searches.remove(i);
            self.come_down(w, f, tick);
        }
        let total_budget = total_budget.saturating_sub((self.relaxation.written - before) / WRITTEN_A_CHECK);
        let mut left = total_budget;
        if has_urgent && has_active {
            let urgent_share = (total_budget * 7) / 10;
            let active_share = total_budget - urgent_share;
            let u_rem = run_queue(self, w, URGENT, urgent_share);
            let a_rem = run_queue(self, w, ACTIVE, active_share + u_rem);
            if a_rem > 0 && self.relaxation.stats.left == left_before {
                let _ = run_queue(self, w, URGENT, a_rem);
            }
        } else {
            left = run_queue(self, w, URGENT, left);
            if left > 0 {
                let _ = run_queue(self, w, ACTIVE, left);
            }
        }
    }

    /// Whether a cell is past a settling deadline (`calmed`): it may only fall.
    fn calmed<W: GrainWorld + ?Sized>(&self, w: &W, s: Space, x: i32, y: i32, z: i32, tick: u64) -> bool {
        if self.relaxation.calms.is_empty() {
            return false;
        }
        let p = w.world(s, f64::from(x), f64::from(y), f64::from(z));
        self.relaxation.calms.iter().any(|k| {
            let d = p - k.c;
            tick >= k.at && d.x * d.x + d.y * d.y + d.z * d.z < k.r * k.r
        })
    }

    /// The slide of an unstable top grain (`slide`): towards the deepest unstable direction, to the first column of the path at least two
    /// cells lower: its way, how far it is and how deep.
    fn slide<W: GrainWorld + ?Sized>(&self, w: &mut W, s: Space, x: i32, y: i32, z: i32, tan: f64) -> Option<(i32, i32, i32, i32)> {
        let mut best: Option<(i32, i32, i32, i32)> = None;
        let turn = (i64::from(x) * 7 + i64::from(z) * 13 + self.relaxation.pass as i64) & 3;
        for i in 0..4 {
            let (dx, dz) = DIRS[((i + turn) & 3) as usize];
            let (mut target, mut depth, mut unstable) = (0, 0, false);
            for k in 1..=REPOSE_BASE {
                let d = drop_at(w, s, x + dx * k, y, z + dz * k);
                // (no edge where something else of the world stands: an object's own cells tell nothing of it. What poured off there was in that matter at once, laid back
                // where it came from, and poured off again, for good)
                if d < 0 || (k == 1 && d > POUR_DROP && s.is_some() && beside_solid(w, s, x + dx, y, z + dz)) {
                    break;
                }
                if target == 0 && d >= 2 {
                    (target, depth) = (k, d);
                }
                if (k == 1 && d >= 2) || (k == 2 && d >= 3) || (k == 4 && d >= 4) || (k == REPOSE_BASE && f64::from(d) > f64::from(REPOSE_BASE) * tan) {
                    unstable = true;
                }
                if unstable && target != 0 {
                    break;
                }
            }
            if unstable && target != 0 && best.is_none_or(|b| depth > b.3) {
                best = Some((dx, dz, target, depth));
            }
        }
        best
    }

    /// One cell checked (`check`): it falls, slides, crumbles or stays; whether it moved. A sliding grain follows the slope down to where
    /// it rests within the same check.
    pub fn check<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, tick: u64) -> bool {
        let m = w.get(s, x, y, z);
        // (switched off by the game: it stays as it is)
        if self.table.off[m as usize] {
            return false;
        }
        let tan = f64::from(self.table.repose[m as usize]);
        if !(tan > 0.0) {
            // (past a settling deadline, only what has nothing under it or stands thin moves: slopes and ledges stay)
            let crumbled = self.table.overhang[m as usize] > 0
                && (sides(w, s, x, y, z) < 2 || !self.calmed(w, s, x, y, z, tick))
                && self.crumble(w, s, x, y, z, m, tick);
            self.relaxation.stats.crumbled += u64::from(crumbled);
            return crumbled;
        }
        if w.get(s, x, y - 1, z) == 0 {
            // (the grains above it fall with it, as one)
            let mut ms = vec![m];
            let mut k = y + 1;
            while ms.len() < MAX_CLUMP as usize {
                let c = w.get(s, x, k, z);
                if c == 0 || c == 255 || !self.table.is_granular(c) {
                    break;
                }
                ms.push(c);
                k += 1;
            }
            for k in 0..ms.len() as i32 {
                self.write(w, s, x, y + k, z, 0);
            }
            // In play mode (`cells_fall`), sand directly above a cavity has zero structural support:
            // extend `zones` upward above the falling clump so deep sand tunnels collapse all the way
            // to the dune surface instead of freezing at a 16 cm brick ceiling boundary.
            if self.relaxation.cells_fall {
                let set = self.relaxation.zones.entry(s).or_default();
                let (bx, bz) = (x >> 4, z >> 4);
                let top_y = y + ms.len() as i32;
                let (by0, by1) = (top_y >> 4, (top_y + 16) >> 4);
                for by in by0..=by1 {
                    set.insert(IVec3::new(bx, by, bz));
                    set.insert(IVec3::new(bx + 1, by, bz));
                    set.insert(IVec3::new(bx - 1, by, bz));
                    set.insert(IVec3::new(bx, by, bz + 1));
                    set.insert(IVec3::new(bx, by, bz - 1));
                }
            }
            // (a game's: straight down onto what is under it)
            if self.fall_as_cells(w, s, x, y, z, &ms) {
                return true;
            }
            let mut p = w.world(s, f64::from(x), f64::from(y), f64::from(z));
            p.y += (ms.len() - 1) as f64 * 0.005;
            self.spawn(w, p, DVec3::ZERO, ms, 0, 0, tick);
            return true;
        }
        let walled = sides(w, s, x, y, z) > 1;
        if walled && (self.calmed(w, s, x, y, z, tick) || w.get(s, x, y + 1, z) != 0) {
            return false;
        }
        let Some(first) = self.slide(w, s, x, y, z, tan) else { return false };
        self.relaxation.stats.slid += 1;
        self.write(w, s, x, y, z, 0);
        let (mut tx, mut ty, mut tz) = (x, y, z);
        let mut best = Some(first);
        for _ in 0..32 {
            let Some((dx, dz, k, depth)) = best else { break };
            if k == 1 && depth > POUR_DROP {
                // (over a deeper edge the grain pours off and falls)
                if self.fall_as_cells(w, s, tx + dx, ty, tz + dz, &[m]) {
                    return true;
                }
                let p = w.world(s, f64::from(tx + dx), f64::from(ty), f64::from(tz + dz));
                self.spawn(w, p, DVec3::new(f64::from(dx) * 0.2, 0.0, f64::from(dz) * 0.2), vec![m], 0, 0, tick);
                return true;
            }
            tx += dx * k;
            ty -= depth - 1;
            tz += dz * k;
            best = self.slide(w, s, tx, ty, tz, tan);
        }
        if self.write(w, s, tx, ty, tz, m) {
            return true;
        }
        self.write(w, s, x, y, z, m);
        false
    }

    /// A game's fall as cells ([`Relaxation::cells_fall`]): the cells `ms`, from (x, y, z) up, emptied there already,
    /// spread into a compact heap over the 5×5 footprint around the landing point `(x, base, z)` (matching ballistic
    /// grain deposits instead of stacking 27-voxel vertical needles); returns `false` if they should fly instead.
    fn fall_as_cells<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, ms: &[u8]) -> bool {
        if !self.relaxation.cells_fall || s.is_some() {
            return false;
        }
        // (the cells under it read empty down to `d`: a body's matter, unknown ground and another object read as held, not landed on)
        let d = w.drop_run(s, x, y, z, FALL_MOST + 1);
        if d > FALL_MOST || matches!(w.get(s, x, y - d, z), 0 | 255) {
            return false;
        }
        let base = y - d + 1;
        // Keep the landing brick and its horizontal neighbors in `zones` so fallen sand always relaxes into a smooth slope.
        {
            let set = self.relaxation.zones.entry(s).or_default();
            let (bx, by, bz) = (x >> 4, base >> 4, z >> 4);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    set.insert(IVec3::new(bx + dx, by, bz + dz));
                    set.insert(IVec3::new(bx + dx, by + 1, bz + dz));
                }
            }
        }
        if ms.len() <= 2 {
            let mut laid = 0;
            for (k, &c) in ms.iter().enumerate() {
                laid += usize::from(self.write(w, s, x, base + k as i32, z, c));
            }
            if laid < ms.len() {
                for k in 0..laid as i32 {
                    self.write(w, s, x, base + k, z, 0);
                }
                return false;
            }
            self.relaxation.stats.fell_as_cells += 1;
            return true;
        }
        // Compact 5×5 footprint ordered nearest-first (`dx*dx + dz*dz`).
        const FOOT: [(i32, i32); 25] = [
            (0, 0),
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
            (2, 0), (-2, 0), (0, 2), (0, -2),
            (2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (-1, 2), (1, -2), (-1, -2),
            (2, 2), (2, -2), (-2, 2), (-2, -2),
        ];
        // Find each column's supported landing level near `base`.
        let mut land = [i32::MAX; 25];
        for (i, &(ox, oz)) in FOOT.iter().enumerate() {
            let (px, pz) = (x + ox, z + oz);
            let mut py = base + 3;
            if w.get(s, px, py, pz) != 0 {
                continue;
            }
            let mut found = None;
            for _ in 0..10 {
                let under = w.get(s, px, py - 1, pz);
                if under != 0 {
                    if under != 255 {
                        found = Some(py);
                    }
                    break;
                }
                py -= 1;
            }
            if let Some(ly) = found {
                land[i] = ly;
            }
        }
        // Deposit each grain onto the lowest open column in the 5×5 heap (nearest tie-break), preventing spiky needles.
        let mut placed: Vec<(i32, i32, i32)> = Vec::with_capacity(ms.len());
        for &c in ms {
            let mut best: Option<(usize, i32)> = None;
            for i in 0..25 {
                let ly = land[i];
                if ly == i32::MAX {
                    continue;
                }
                let (px, pz) = (x + FOOT[i].0, z + FOOT[i].1);
                if w.get(s, px, ly, pz) != 0 {
                    land[i] = i32::MAX;
                    continue;
                }
                if best.is_none_or(|(_, by)| ly < by) {
                    best = Some((i, ly));
                }
            }
            let Some((bi, ly)) = best else { break };
            let (px, pz) = (x + FOOT[bi].0, z + FOOT[bi].1);
            if self.write(w, s, px, ly, pz, c) {
                placed.push((px, ly, pz));
                land[bi] = ly + 1;
            } else {
                land[bi] = i32::MAX;
            }
        }
        if placed.len() < ms.len() {
            for (px, py, pz) in placed {
                self.write(w, s, px, py, pz, 0);
            }
            return false;
        }
        self.relaxation.stats.fell_as_cells += 1;
        true
    }

    /// A cohesive cell with nothing under it falls unless its layer holds it (`crumble`); a needle crumbles from the top down to a stub.
    #[allow(clippy::too_many_arguments)]
    fn crumble<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, m: u8, tick: u64) -> bool {
        if w.rests(s) {
            return false;
        }
        let at = |w: &W, x: i32, y: i32, z: i32| w.world(s, f64::from(x), f64::from(y), f64::from(z));
        if w.get(s, x, y - 1, z) != 0 {
            if w.get(s, x, y + 1, z) != 0 || sides(w, s, x, y, z) > 1 || sides(w, s, x, y - 1, z) > 1 {
                return false;
            }
            self.write(w, s, x, y, z, 0);
            // (pushed off its stub, away from its neighbour)
            let dx = if w.get(s, x + 1, y, z) != 0 {
                -1
            } else if w.get(s, x - 1, y, z) != 0 {
                1
            } else {
                0
            };
            let dz = if dx != 0 {
                0
            } else if w.get(s, x, y, z + 1) != 0 {
                -1
            } else {
                1
            };
            let (p, q) = (at(w, x, y, z), at(w, x + dx, y, z + dz));
            let v = DVec3::new((q.x - p.x) * 40.0, 0.4, (q.z - p.z) * 40.0);
            self.spawn(w, p, v, vec![self.table.loose[m as usize]], 0, 0, tick);
            return true;
        }
        if self.held(w, s, x, y, z, m) {
            return false;
        }
        self.relaxation.searching = true;
        let from = IVec3::new(x, y, z);
        let kept = self.relaxation.searches.iter().position(|f| f.space == s && f.from == from && f.side == 0);
        let f = kept.map_or_else(|| Search::new(s, from), |i| self.relaxation.searches.remove(i));
        let fell = self.give_way(w, f, m, tick);
        self.relaxation.searching = false;
        fell
    }

    /// An unheld cell comes down with those around it; false when their search is left to the next pass.
    fn give_way<W: GrainWorld + ?Sized>(&mut self, w: &mut W, mut f: Search, m: u8, tick: u64) -> bool {
        let (s, y) = (f.space, f.from.y);
        // (the unheld cells around it on its layer fall with it, and with each the cells above it that its fall leaves unheld)
        self.spread(w, &mut f, CRUMBLE_REGION);
        let piece = self.table.piece[m as usize];
        if piece > 0 && f.region.len() >= CRUMBLE_REGION {
            match self.collapse(w, f, tick) {
                Ok(()) => return true,
                Err(back) => f = back,
            }
        }
        if self.relaxation.left {
            self.relaxation.keep(f);
            return false;
        }
        let region = f.region;
        // (matter breaking in pieces: blocks of `side`² columns cut every `side` layers, each a piece kept whole)
        let side = if piece > 0 { piece_side(piece, region.len() * piece as usize) } else { 4 };
        let mut blocks = Blocks::default();
        for &(cx, cz) in &region {
            let mut k = y;
            while k - y < MAX_CLUMP as i32 {
                let c = w.get(s, cx, k, cz);
                if !self.crumbles(c) || (k > y && self.held(w, s, cx, k, cz, c)) {
                    break;
                }
                let layer = if piece > 0 { (k - y) / i32::from(side) } else { 0 };
                let b = IVec3::new(cx.div_euclid(i32::from(side)), layer, cz.div_euclid(i32::from(side)));
                blocks.add(b, cx, k, cz, if piece > 0 { self.table.kept[c as usize] } else { self.table.loose[c as usize] });
                k += 1;
            }
            for j in y..k {
                self.write(w, s, cx, j, cz, 0);
            }
        }
        self.throw_blocks(w, s, blocks, if piece > 0 { side } else { 0 }, tick);
        true
    }

    /// Whether matter `c` crumbles (cohesive, known).
    fn crumbles(&self, c: u8) -> bool {
        c != 0 && c != 255 && self.table.overhang[c as usize] > 0
    }

    /// The unheld cells of its layer with nothing under them around those found, until it holds `most`; or as far as this check may look.
    fn spread<W: GrainWorld + ?Sized>(&mut self, w: &mut W, f: &mut Search, most: usize) {
        let (s, y) = (f.space, f.from.y);
        while f.done < f.region.len() && f.region.len() < most {
            let (x, z) = f.region[f.done];
            for (dx, dz) in DIRS {
                let (nx, nz) = (x + dx, z + dz);
                if f.seen.contains(&(nx, nz)) {
                    continue;
                }
                if self.relaxation.looked_enough() {
                    self.relaxation.left = true;
                    return;
                }
                f.seen.insert((nx, nz));
                let c = w.get(s, nx, y, nz);
                if !self.crumbles(c) || w.get(s, nx, y - 1, nz) != 0 || self.held(w, s, nx, y, nz, c) {
                    continue;
                }
                f.region.push((nx, nz));
            }
            f.done += 1;
        }
    }

    /// A roof come down at once (`collapse`, the terrain's only): the unheld cells of its layer and, in each of their columns, the cohesive matter above them up to air or a held
    /// cell (tested one layer in 4), all thrown as pieces. Given back when too little is found, or when a game's pass has looked enough.
    fn collapse<W: GrainWorld + ?Sized>(&mut self, w: &mut W, mut f: Search, tick: u64) -> Result<(), Search> {
        let Some(base) = w.column_base(f.space, f.region[0].0, f.region[0].1) else { return Err(f) };
        self.spread(w, &mut f, COLLAPSE_REGION);
        while !self.relaxation.left && f.high.len() < f.region.len() {
            if self.relaxation.looked_enough() {
                self.relaxation.left = true;
                break;
            }
            let high = self.unheld_over(w, f.space, f.region[f.high.len()], f.from.y);
            f.high.push(high);
        }
        let cells = f.high.iter().sum::<i32>() as usize;
        if self.relaxation.left || cells <= RUBBLE_LIMIT {
            return Err(f);
        }
        let m = w.get(f.space, f.region[0].0, f.from.y, f.region[0].1);
        let piece = self.table.piece[m as usize];
        (f.base, f.side, f.done) = (base, piece_side(if piece > 0 { piece } else { 4 }, cells), 0);
        if self.relaxation.budget.is_some() {
            // (block after block, for none to be cut in two)
            let d = i32::from(f.side);
            let mut all: Vec<_> = f.region.iter().copied().zip(f.high.iter().copied()).collect();
            all.sort_unstable_by_key(|(c, _)| ((c.0 - base.x).div_euclid(d), (c.1 - base.z).div_euclid(d), *c));
            (f.region, f.high) = all.into_iter().unzip();
        }
        self.come_down(w, f, tick);
        Ok(())
    }

    /// How many cells of a column come down from layer `y` on: its cohesive matter up to air or a held cell.
    fn unheld_over<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, (x, z): (i32, i32), y: i32) -> i32 {
        for k in 0..COLLAPSE_DEPTH {
            let c = w.get(s, x, y + k, z);
            if !self.crumbles(c) || (k > 0 && k % 4 == 0 && self.held(w, s, x, y + k, z, c)) {
                return k;
            }
        }
        COLLAPSE_DEPTH
    }

    /// The columns found come down, those a pass may take: the others wait for the next one.
    fn come_down<W: GrainWorld + ?Sized>(&mut self, w: &mut W, mut f: Search, tick: u64) {
        let (s, y, base, d) = (f.space, f.from.y, f.base, i32::from(f.side));
        let whole = self.relaxation.budget.is_none();
        let block = |c: (i32, i32)| ((c.0 - base.x).div_euclid(d), (c.1 - base.z).div_euclid(d));
        let mut blocks = Blocks::default();
        let mut cells = 0;
        while f.done < f.region.len() {
            let c = f.region[f.done];
            if !whole && cells >= DOWN_A_PASS && block(c) != block(f.region[f.done - 1]) {
                break;
            }
            // (put under it since it was found: it stands; taken out of it: what is left of it comes down)
            let stands = !whole && w.get(s, c.0, y - 1, c.1) != 0;
            for k in y..if stands { y } else { y + f.high[f.done] } {
                let m = w.get(s, c.0, k, c.1);
                if self.crumbles(m) {
                    self.write(w, s, c.0, k, c.1, 0);
                    blocks.add(IVec3::new(block(c).0, (k - y).div_euclid(d), block(c).1), c.0, k, c.1, self.table.kept[m as usize]);
                    cells += 1;
                }
            }
            f.done += 1;
        }
        self.throw_blocks(w, s, blocks, f.side, tick);
        self.relaxation.stats.collapsed += cells as u64;
        if f.done < f.region.len() {
            self.relaxation.searches.push(f);
        }
    }

    fn throw_blocks<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, blocks: Blocks, side: u8, tick: u64) {
        for b in blocks.list {
            let n = b.ms.len() as f64;
            let p = w.world(s, b.sum[0] / n, b.sum[1] / n, b.sum[2] / n);
            let piece = if b.ms.len() > 1 { side } else { 0 };
            self.spawn(w, p, DVec3::ZERO, b.ms, piece, 0, tick);
        }
    }

    /// Whether a cohesive cell is held through its own layer (`held`): along one direction to a cell standing on matter at least as deep
    /// as it is far, within its ledge; or along two opposite ones within its roof's span together. Unknown cells hold.
    ///
    /// Along x and z, as the oracle; a game's across too ([`Relaxation::across`]), where neither holds it, then in the layers over it ([`Relaxation::hangs`]).
    fn held<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, m: u8) -> bool {
        let top = y + i32::from(self.table.overhang[m as usize]);
        let (mut y, mut m) = (y, m);
        loop {
            let mut open = None;
            if self.held_along(w, s, x, y, z, m, &DIRS, |k| k, &mut open) || self.relaxation.across && self.held_along(w, s, x, y, z, m, &ACROSS, across, &mut open) {
                return true;
            }
            // (its layer ends at a hollow: the one that goes on over it, if this column reaches it)
            let Some((ox, oz)) = open.filter(|_| self.relaxation.hangs) else { return false };
            loop {
                y += 1;
                m = w.get(s, x, y, z);
                if y > top || !self.crumbles(m) {
                    return m == 255 && y <= top;
                }
                if w.get(s, ox, y, oz) != 0 {
                    break;
                }
            }
        }
    }

    /// The same along `ways` alone, two opposite ones after the other: `far` is how far the `k`-th cell of one is. `open`: where the first hollow met in this layer is.
    #[allow(clippy::too_many_arguments)]
    fn held_along<W: GrainWorld + ?Sized>(
        &mut self,
        w: &mut W,
        s: Space,
        x: i32,
        y: i32,
        z: i32,
        m: u8,
        ways: &[(i32, i32); 4],
        far: impl Fn(i32) -> i32,
        open: &mut Option<(i32, i32)>,
    ) -> bool {
        const WALKING: i32 = -1;
        const NONE: i32 = i32::MAX;
        let over = i32::from(self.table.overhang[m as usize]);
        let span = i32::from(self.table.span[m as usize]);
        let most = over.max(span);
        let mut dist = [WALKING; 4];
        let near = if self.relaxation.searching { 1 } else { NEAR };
        // Which cell each looks at next. They are taken the nearest first, the ways in their order at the same one: as the oracle's, which looks at one cell more each way in turn,
        // but for those known to have too little under them, which change nothing.
        let mut next = [1; 4];
        if near == 1 {
            next = std::array::from_fn(|d| self.relaxation.hollows.next(&Walk::new(s, [x, y, z], ways[d]), 1, most, over.min(1)));
        }
        while let Some(d) = (0..4).filter(|&d| dist[d] == WALKING).min_by_key(|&d| next[d]) {
            let (k, o) = (next[d], dist[d ^ 1]);
            let away = far(k);
            if away > most {
                break;
            }
            // (too far to hold alone, and the opposite side cannot make up the span with it: dropped)
            if away > over && (o == NONE || if o >= 0 { far(o) + away > span } else { 2 * away > span }) {
                dist[d] = NONE;
                continue;
            }
            let (px, pz) = (x + ways[d].0 * k, z + ways[d].1 * k);
            let needs = away.min(over);
            let look = self.look(w, s, px, y, pz, needs);
            if look == Look::Air {
                dist[d] = NONE;
                open.get_or_insert((px, pz));
                continue;
            }
            if let Look::Matter(under) = look {
                if under < needs {
                    next[d] = k + 1;
                    if k >= near {
                        let walk = Walk::new(s, [x, y, z], ways[d]);
                        self.relaxation.hollows.note(&walk, k, under);
                        next[d] = self.relaxation.hollows.next(&walk, k + 1, most, far(k + 1).min(over));
                    }
                    continue;
                }
            }
            dist[d] = k;
            if away <= over {
                self.holding(w, s, x, y, z, m, ways[d], k, 0);
                return true;
            }
            if o >= 0 && o != NONE && far(o) + away <= span {
                self.holding(w, s, x, y, z, m, ways[d], k, o);
                return true;
            }
        }
        false
    }

    /// What is at a cell, and under it, `needs` cells asked for: read, or as its column was.
    fn look<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, needs: i32) -> Look {
        if let Some(known) = self.relaxation.hollows.column(s, x, y, z, needs) {
            self.relaxation.stats.known += 1;
            return known;
        }
        self.relaxation.stats.looked += 1;
        let columns = &mut self.relaxation.hollows.columns;
        match w.get(s, x, y, z) {
            0 => {
                // (what hangs asks the next layers up: how far this hollow goes)
                let up = if self.relaxation.hangs { (1..=HOLLOW_MOST).take_while(|k| w.get(s, x, y + k, z) == 0).count() as i32 } else { 0 };
                columns.air(s, x, y, z, up);
                Look::Air
            }
            255 => Look::Unknown,
            _ => {
                let under = w.solid_run(s, x, y, z, needs);
                columns.matter(s, x, y, z, under, under >= needs);
                Look::Matter(under)
            }
        }
    }

    /// The cells of a held cell's layer between its supports (`k` cells away along `way`, `o` along the opposite one) leave the queues:
    /// held by the same supports, or nearer ones (`holding`).
    #[allow(clippy::too_many_arguments)]
    fn holding<W: GrainWorld + ?Sized>(&mut self, w: &mut W, s: Space, x: i32, y: i32, z: i32, m: u8, way: (i32, i32), k: i32, o: i32) {
        let at = [URGENT, ACTIVE].map(|q| self.relaxation.queues[q].iter().position(|e| e.0 == s && !e.1.at.is_empty()));
        if at == [None, None] {
            return;
        }
        for j in if o > 0 { 1 - o } else { 0 }..k {
            if j == 0 {
                continue;
            }
            let (px, pz) = (x + way.0 * j, z + way.1 * j);
            let k = key(px, y, pz);
            // (few of them wait, once the first held ones have taken out the others: asked before the matter is)
            let waits = [URGENT, ACTIVE].map(|q| at[q].filter(|&i| self.relaxation.queues[q][i].1.at.contains_key(&k)));
            if waits == [None, None] || w.get(s, px, y, pz) != m {
                continue;
            }
            for q in [URGENT, ACTIVE] {
                if let Some(i) = waits[q] {
                    self.relaxation.queues[q][i].1.remove(k);
                }
            }
        }
    }

}

/// How far the `k`-th cell across is (cells, rounded up).
fn across(k: i32) -> i32 {
    (f64::from(k) * std::f64::consts::SQRT_2).ceil() as i32
}

/// The blocks a crumbling region breaks into, in the order their first cell comes (a JS `Map`).
#[derive(Default)]
struct Blocks {
    at: FxHashMap<IVec3, usize>,
    list: Vec<Block>,
}

struct Block {
    ms: Vec<u8>,
    sum: [f64; 3],
}

impl Blocks {
    fn add(&mut self, b: IVec3, x: i32, y: i32, z: i32, m: u8) {
        let list = &mut self.list;
        let i = *self.at.entry(b).or_insert_with(|| {
            list.push(Block { ms: Vec::new(), sum: [0.0; 3] });
            list.len() - 1
        });
        let e = &mut self.list[i];
        e.ms.push(m);
        for (a, v) in [x, y, z].into_iter().enumerate() {
            e.sum[a] += f64::from(v);
        }
    }
}

/// Matter beside a cell on its layer (`sides`, 0 to 4).
fn sides<W: GrainWorld + ?Sized>(w: &mut W, s: Space, x: i32, y: i32, z: i32) -> u32 {
    DIRS.iter().map(|(dx, dz)| u32::from(w.get(s, x + dx, y, z + dz) != 0)).sum()
}

/// Whether static matter of the world, whatever holds it, is at a cell of a space.
fn beside_solid<W: GrainWorld + ?Sized>(w: &mut W, s: Space, x: i32, y: i32, z: i32) -> bool {
    let p = w.world(s, f64::from(x), f64::from(y), f64::from(z));
    w.solid(p)
}

/// The empty cells from (x, y, z) down to matter (`drop`: 1 at least), or -1 when it is solid.
fn drop_at<W: GrainWorld + ?Sized>(w: &mut W, s: Space, x: i32, y: i32, z: i32) -> i32 {
    if w.get(s, x, y, z) != 0 {
        return -1;
    }
    w.drop_run(s, x, y, z, MAX_DROP)
}
