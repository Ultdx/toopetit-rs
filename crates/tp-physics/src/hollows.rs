//! Which cells of a layer stand over nothing, as far as a pass of the relaxation has read them.
//!
//! A cell of a roof looks for its walls along the layer, past all the others of the roof that are as unheld as it is: hundreds of cells each way, and its neighbours the same
//! ones again. Those known to have nothing under them hold nobody up at any distance: they are passed 64 at a time.

use rustc_hash::FxHashMap;

use crate::granular_relax::Space;

/// Cells of a line in one part.
const PART: i32 = 512;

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

#[derive(Default)]
pub(crate) struct Hollows {
    lines: FxHashMap<Line, [u64; (PART / 64) as usize]>,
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

    /// The `k`-th cell of a walk has nothing under it.
    pub fn note(&mut self, walk: &Walk, k: i32) {
        if self.on {
            let p = walk.at(k);
            let i = p.rem_euclid(PART) as usize;
            self.lines.entry(walk.part(p)).or_default()[i >> 6] |= 1 << (i & 63);
        }
    }

    /// The first cell of a walk from its `k`-th on that is not known so, or the first past its `most`-th.
    pub fn next(&self, walk: &Walk, mut k: i32, most: i32) -> i32 {
        while k <= most {
            let p = walk.at(k);
            let Some(part) = self.lines.get(&walk.part(p)) else { return k };
            let i = p.rem_euclid(PART) as usize;
            let (word, bit) = (part[i >> 6], (i & 63) as u32);
            // (how many follow one another in this word, of those it has that way)
            let (run, left) = if walk.up { ((!word >> bit).trailing_zeros(), 64 - bit) } else { ((!word << (63 - bit)).leading_zeros(), bit + 1) };
            k += run.min(left) as i32;
            if run < left {
                return k;
            }
        }
        k
    }

    /// The cell (x, y, z) was written: it is no more known, nor the one over it.
    pub fn wrote(&mut self, space: Space, x: i32, y: i32, z: i32) {
        if self.lines.is_empty() {
            return;
        }
        for y in [y, y + 1] {
            for way in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let walk = Walk::new(space, [x, y, z], way);
                if let Some(part) = self.lines.get_mut(&walk.part(walk.from)) {
                    let i = walk.from.rem_euclid(PART) as usize;
                    part[i >> 6] &= !(1 << (i & 63));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a plain set of cells, each way, over the parts' and the words' ends.
    #[test]
    fn a_walk_passes_what_is_known_and_no_more() {
        let (mut h, mut known) = (Hollows::default(), std::collections::HashSet::new());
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
                    h.note(&walk, k);
                    known.insert(cell(k));
                }
            }
            for from in [1, 2, 63, 64, 65, 300] {
                let mut k = from;
                while k <= 650 && known.contains(&cell(k)) {
                    k += 1;
                }
                assert_eq!(h.next(&walk, from, 650).min(651), k, "round {round}, from {from}, by {:?}", ways[w]);
            }
            // (a cell written, or the one under it)
            let (_, wx, wz) = cell(random(600) as i32);
            h.wrote(None, wx, 5 - random(2) as i32, wz);
            for a in 0..4 {
                known.remove(&(a, wx, wz));
            }
        }
        h.end();
        assert_eq!(h.next(&Walk::new(None, [0, 5, 0], (1, 0)), 9, 650), 9, "nothing known between two passes");
    }
}
