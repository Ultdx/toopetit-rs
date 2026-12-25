//! Which cells of a layer stand over nothing, or over too little, as far as a pass of the relaxation has read them.
//!
//! A cell of a roof looks for its walls along the layer, past all the others of the roof that are as unheld as it is: hundreds of cells each way, and its neighbours the same
//! ones again. Those known to have nothing under them hold nobody up at any distance, and those with a little (what stays by the walls of a roof that comes down) nobody that asks
//! for more: they are passed 64 at a time.

use rustc_hash::FxHashMap;

use crate::granular_relax::Space;

/// Cells of a line in one part.
const PART: i32 = 512;

/// What a cell may have under it is known by these steps (cells): less than each.
const STEPS: [i32; 6] = [1, 8, 16, 32, 64, 96];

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

#[derive(Default)]
pub(crate) struct Hollows {
    lines: FxHashMap<Line, Part>,
    /// How often matter came where there was none: a cell up to 96 over it may have more under it than was read.
    raised: u32,
    /// Kept within a pass only: between two, what comes from outside is not told here (an edit, a body that moves under a cell).
    on: bool,
}

impl Hollows {
    pub fn begin(&mut self) {
        self.lines.clear();
        self.on = true;
    }

    pub fn end(&mut self) {
        self.lines.clear();
        self.on = false;
    }

    /// The `k`-th cell of a walk has `under` cells of matter under it, no more.
    pub fn note(&mut self, walk: &Walk, k: i32, under: i32) {
        if self.on {
            let p = walk.at(k);
            let i = p.rem_euclid(PART) as usize;
            let part = self.lines.entry(walk.part(p)).or_default();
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
        self.raised = self.raised.wrapping_add(u32::from(matter));
        for y in y..=y + i32::from(matter) {
            for way in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let walk = Walk::new(space, [x, y, z], way);
                if let Some(part) = self.lines.get_mut(&walk.part(walk.from)) {
                    let i = walk.from.rem_euclid(PART) as usize;
                    part.less.iter_mut().for_each(|less| less[i >> 6] &= !(1 << (i & 63)));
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
        h.begin();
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
            let matter = random(3) == 0;
            h.wrote(None, wx, 5 - i32::from(matter) * random(2) as i32, wz, matter);
            if matter {
                known.retain(|_, under| *under == 0);
            }
            for a in 0..4 {
                known.remove(&(a, wx, wz));
            }
        }
        h.end();
        assert_eq!(h.next(&Walk::new(None, [0, 5, 0], (1, 0)), 9, 650, 96), 9, "nothing known between two passes");
    }
}
