//! Which cells of a layer stand over nothing, or over too little, as far as a pass of the relaxation has read them.
//!
//! A cell of a roof looks for its walls along the layer, past all the others of the roof that are as unheld as it is: hundreds of cells each way, and its neighbours the same
//! ones again. Those known to have nothing under them hold nobody up at any distance, and those with a little (what stays by the walls of a roof that comes down) nobody that asks
//! for more: they are passed 64 at a time.
//!
//! The oracle's passes each start knowing nothing. A game's keep what the ones before read, for a second: a roof too wide for one pass is searched over several. What the grains
//! write is told by [`Hollows::wrote`], what is written from outside by [`Hollows::forget`]; a body or an object that comes under a roof is seen once the second is over.

use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::granular_relax::Space;

/// Cells of a line in one part.
const PART: i32 = 512;

/// What a cell may have under it is known by these steps (cells): less than each.
const STEPS: [i32; 6] = [1, 8, 16, 32, 64, 96];
/// Passes what was read is kept for, and the parts kept at most (400 B each).
const KEPT: u32 = 60;
const MOST_PARTS: usize = 1 << 14;

/// A line of a layer: its space, its axis (x, z, then the two across), its height, where it is beside the others, and its part.
type Line = (Space, u8, i32, i32, i32);

/// A walk along a layer from one of its cells: its axis, its line, where on it it starts, and which way.
#[derive(Clone, Copy)]
pub(crate) struct Walk {
    space: Space,
    axis: u8,
    y: i32,
    line: i32,
    from: i32,
    up: bool,
}

impl Walk {
    /// From (x, y, z) by `way`, its two coordinates -1, 0 or 1.
    pub fn new(space: Space, [x, y, z]: [i32; 3], way: (i32, i32)) -> Self {
        let (axis, line, from, up) = match way {
            (a, 0) => (0, z, x, a > 0),
            (0, b) => (1, x, z, b > 0),
            (a, b) if a == b => (2, x - z, x, a > 0),
            (a, _) => (3, x + z, x, a > 0),
        };
        Self { space, axis, y, line, from, up }
    }

    fn at(&self, k: i32) -> i32 {
        if self.up { self.from + k } else { self.from - k }
    }

    fn part(&self, p: i32) -> Line {
        (self.space, self.axis, self.y, self.line, p.div_euclid(PART))
    }
}

/// A part's cells, a bit each: those with less matter under them than each of [`STEPS`].
#[derive(Default)]
struct Part {
    less: [[u64; (PART / 64) as usize]; STEPS.len()],
    /// When those past the first step were read ([`Hollows::raised`]).
    read: u32,
}

impl Part {
    fn clear(&mut self, i: usize) {
        self.less.iter_mut().for_each(|less| less[i >> 6] &= !(1 << (i & 63)));
    }
}

#[derive(Default)]
pub(crate) struct Hollows {
    lines: FxHashMap<Line, Part>,
    /// The layers they are of.
    layers: FxHashSet<(Space, i32)>,
    /// How often matter came within 96 cells under one of these layers: a cell of it may have more under it than was read.
    raised: u32,
    /// Within a pass.
    on: bool,
    /// The passes since the oldest was read.
    passes: u32,
}

impl Hollows {
    /// A pass begins, with what those before read if they are `kept`.
    pub fn begin(&mut self, kept: bool) {
        self.passes += 1;
        if !kept || self.passes > KEPT || self.lines.len() > MOST_PARTS {
            self.clear();
            self.passes = 0;
        }
        self.on = true;
    }

    pub fn end(&mut self) {
        self.on = false;
    }

    /// Nothing is known any more: what is written is no longer told.
    pub fn clear(&mut self) {
        self.lines.clear();
        self.layers.clear();
    }

    /// The cells of a box were written from outside: neither they nor those over them are known any more.
    pub fn forget(&mut self, space: Space, lo: IVec3, hi: IVec3) {
        let over = hi.y + STEPS[STEPS.len() - 1];
        if !self.layers.iter().any(|&(s, y)| s == space && (lo.y..=over).contains(&y)) {
            return;
        }
        for (&(s, axis, y, line, part), known) in &mut self.lines {
            if s != space || !(lo.y..=over).contains(&y) {
                continue;
            }
            // (where the line goes through the box, by the coordinate it is counted along)
            let (from, to) = match axis {
                0 if (lo.z..=hi.z).contains(&line) => (lo.x, hi.x),
                1 if (lo.x..=hi.x).contains(&line) => (lo.z, hi.z),
                2 => (lo.x.max(lo.z + line), hi.x.min(hi.z + line)),
                3 => (lo.x.max(line - hi.z), hi.x.min(line - lo.z)),
                _ => continue,
            };
            let first = part * PART;
            for i in (from - first).max(0)..=(to - first).min(PART - 1) {
                known.clear(i as usize);
            }
        }
    }

    /// The `k`-th cell of a walk has `under` cells of matter under it, no more.
    pub fn note(&mut self, walk: &Walk, k: i32, under: i32) {
        if self.on {
            let p = walk.at(k);
            let i = p.rem_euclid(PART) as usize;
            let part = self.lines.entry(walk.part(p)).or_insert_with(|| {
                self.layers.insert((walk.space, walk.y));
                Part::default()
            });
            if part.read != self.raised {
                part.read = self.raised;
                part.less[1..].fill(Default::default());
            }
            for (less, _) in part.less.iter_mut().zip(STEPS).filter(|(_, step)| *step > under) {
                less[i >> 6] |= 1 << (i & 63);
            }
        }
    }

    /// The first cell of a walk from its `k`-th on that is not known to have less than `needs` cells under it, or the first past its `most`-th.
    pub fn next(&self, walk: &Walk, mut k: i32, most: i32, needs: i32) -> i32 {
        let step = STEPS.iter().rposition(|&s| s <= needs).unwrap_or(0);
        while k <= most {
            let p = walk.at(k);
            let Some(part) = self.lines.get(&walk.part(p)) else { return k };
            let i = p.rem_euclid(PART) as usize;
            let less = &part.less[if part.read == self.raised { step } else { 0 }];
            let (word, bit) = (less[i >> 6], (i & 63) as u32);
            // (how many follow one another in this word, of those it has that way)
            let (run, left) = if walk.up { ((!word >> bit).trailing_zeros(), 64 - bit) } else { ((!word << (63 - bit)).leading_zeros(), bit + 1) };
            k += run.min(left) as i32;
            if run < left {
                return k;
            }
        }
        k
    }

    /// The cell (x, y, z) was written: it is no more known, nor those over it when it is `matter` now (taken away, they have less under them still).
    pub fn wrote(&mut self, space: Space, x: i32, y: i32, z: i32, matter: bool) {
        if self.lines.is_empty() {
            return;
        }
        if matter && self.layers.iter().any(|&(s, l)| s == space && (1..=STEPS[STEPS.len() - 1]).contains(&(l - y))) {
            self.raised = self.raised.wrapping_add(1);
        }
        for y in (y..=y + i32::from(matter)).filter(|&y| self.layers.contains(&(space, y))) {
            for way in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let walk = Walk::new(space, [x, y, z], way);
                if let Some(part) = self.lines.get_mut(&walk.part(walk.from)) {
                    part.clear(walk.from.rem_euclid(PART) as usize);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a plain map of cells, each way, over the parts' and the words' ends.
    #[test]
    fn a_walk_passes_what_is_known_and_no_more() {
        let (mut h, mut known) = (Hollows::default(), std::collections::HashMap::new());
        h.begin(false);
        let ways = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)];
        let mut seed = 7u32;
        let mut random = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        let axis = |w: usize| w / 2;
        for round in 0..400 {
            let (x, z, w) = (random(40) as i32 - 520, random(40) as i32 + 1000, random(8) as usize);
            let walk = Walk::new(None, [x, 5, z], ways[w]);
            let cell = |k: i32| (axis(w), x + ways[w].0 * k, z + ways[w].1 * k);
            for k in 1..random(700) as i32 {
                if random(50) > 0 {
                    // (mostly alike, as by a wall; a cell has one count of matter under it, read by whichever way)
                    let under = if random(9) > 0 { round / 40 } else { random(96) as i32 };
                    h.note(&walk, k, under);
                    known.insert(cell(k), under);
                }
            }
            for (from, needs) in [(1, 1), (2, 7), (63, 8), (64, 20), (65, 64), (300, 95), (300, 96), (9, 200)] {
                let less = STEPS.into_iter().filter(|&s| s <= needs).max().unwrap();
                let mut k = from;
                while k <= 650 && known.get(&cell(k)).is_some_and(|&under| under < less) {
                    k += 1;
                }
                assert_eq!(h.next(&walk, from, 650, needs).min(651), k, "round {round}, from {from} for {needs}, by {:?}", ways[w]);
            }
            // (a cell taken away; one written, or the one under it: what was read as a little is read again, what has nothing under it is not)
            let (_, wx, wz) = cell(random(600) as i32);
            let (matter, under) = (random(3) == 0, random(2) as i32);
            h.wrote(None, wx, 5 - i32::from(matter) * under, wz, matter);
            if matter && under == 1 {
                known.retain(|_, under| *under == 0);
            }
            for a in 0..4 {
                known.remove(&(a, wx, wz));
            }
            // (a box written from outside, in the layer or under it; one over it, or in another space, changes nothing)
            let (_, bx, bz) = cell(random(600) as i32);
            let (lo, y) = (IVec3::new(bx, 0, bz), [5, -90, -91, 6][random(4) as usize]);
            h.forget(None, IVec3::new(lo.x, y, lo.z), IVec3::new(lo.x + 30, y, lo.z + 20));
            if (-91..=5).contains(&y) {
                known.retain(|&(_, x, z), _| !((lo.x..=lo.x + 30).contains(&x) && (lo.z..=lo.z + 20).contains(&z)));
            }
            // (another pass goes on from there)
            h.end();
            h.begin(true);
            if h.lines.is_empty() {
                known.clear();
            }
        }
        h.end();
        h.begin(false);
        assert_eq!(h.next(&Walk::new(None, [0, 5, 0], (1, 0)), 9, 650, 96), 9, "nothing known of a pass whose own is not kept");
    }
}
