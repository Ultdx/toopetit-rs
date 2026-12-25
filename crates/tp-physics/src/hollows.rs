//! Which cells of a layer stand over nothing, or over too little, as far as a pass of the relaxation has read them.
//!
//! A cell of a roof looks for its walls along the layer, past all the others of the roof that are as unheld as it is: hundreds of cells each way, and its neighbours the same
//! ones again. Those known to have nothing under them hold nobody up at any distance, and those with a little (what stays by the walls of a roof that comes down) nobody that asks
//! for more: they are passed 64 at a time.
//!
//! What each column holds around these layers is kept too ([`Columns`]): a roof that hangs asks it in layer after layer.
//!
//! The oracle's passes each start knowing nothing. A game's keep what the ones before read: a roof too wide for one pass is searched over hundreds of them. What the grains write
//! is told by [`Hollows::wrote`], what is written from outside by [`Hollows::forget`] and [`Hollows::forget_columns`]. A body or an object that comes under a roof tells nothing: every four seconds the columns with
//! any over them are read anew.

use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::granular_relax::Space;

/// Cells of a line in one part.
const PART: i32 = 512;

/// What a cell may have under it is known by these steps (cells): less than each.
const STEPS: [i32; 6] = [1, 8, 16, 32, 64, 96];
/// Passes what was read is kept for, and the parts kept at most (400 B each).
const KEPT: u32 = 120;
const MOST_PARTS: usize = 1 << 14;
/// The tiles of columns kept at most (2 KB each).
const MOST_TILES: usize = 1 << 13;

/// What is at a cell, and the cells of matter one after the other under it (as many as were asked for at the least, where it says as many).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    Air,
    /// Unknown, or another object's: it holds.
    Unknown,
    Matter(i32),
}

/// What a column holds around the layers looked at (cells over its tile's `at`): nothing from `air` up to `from`, matter from there to `to`. `deep`: there is more matter under
/// `from`, how much was not asked.
#[derive(Clone, Copy, Default)]
struct Run {
    known: bool,
    deep: bool,
    air: i16,
    from: i16,
    to: i16,
}

struct Tile {
    at: i32,
    runs: [Run; 256],
}

/// The columns of the roofs looked at, as last read.
#[derive(Default)]
pub(crate) struct Columns(FxHashMap<(Space, i32, i32), Box<Tile>>);

impl Columns {
    fn slot(x: i32, z: i32) -> usize {
        ((x & 15) | (z & 15) << 4) as usize
    }

    /// What is known of cell (x, y, z), `needs` cells under it asked for.
    pub fn known(&self, s: Space, x: i32, y: i32, z: i32, needs: i32) -> Option<Look> {
        let t = self.0.get(&(s, x >> 4, z >> 4))?;
        let r = t.runs[Self::slot(x, z)];
        let l = y - t.at;
        if !r.known || l < i32::from(r.air) || l > i32::from(r.to).max(i32::from(r.from) - 1) {
            return None;
        }
        let under = l - i32::from(r.from);
        if under < 0 {
            return Some(Look::Air);
        }
        (!r.deep || under >= needs).then_some(Look::Matter(under))
    }

    /// Cell (x, y, z) was read: nothing there nor in the `up` cells over it.
    pub fn air(&mut self, s: Space, x: i32, y: i32, z: i32, up: i32) {
        self.set(s, x, y, z, |_, l| Run { known: true, deep: false, air: l, from: l + up as i16 + 1, to: l + up as i16 });
    }

    /// Cell (x, y, z) was read: matter, over `under` more; `deep`: there may be more of it.
    pub fn matter(&mut self, s: Space, x: i32, y: i32, z: i32, under: i32, deep: bool) {
        self.set(s, x, y, z, |r, l| {
            let from = l - under as i16;
            // (what was known of the column goes on in it: the same run)
            let same = r.known && from <= r.to.max(r.from - 1) + 1 && l >= r.from;
            if !same {
                return Run { known: true, deep, air: if deep { from } else { from - 1 }, from, to: l };
            }
            if deep && !r.deep {
                return Run { to: r.to.max(l), ..r };
            }
            let lowest = from.min(r.from);
            Run { known: true, deep: deep && r.deep, air: if !r.deep { r.air } else if deep { lowest } else { from - 1 }, from: if deep { lowest } else { from }, to: r.to.max(l) }
        });
    }

    fn set(&mut self, s: Space, x: i32, y: i32, z: i32, run: impl FnOnce(Run, i16) -> Run) {
        let t = self.0.entry((s, x >> 4, z >> 4)).or_insert_with(|| Box::new(Tile { at: y, runs: [Run::default(); 256] }));
        // (a column of the world is far less high than this)
        if (y - t.at).abs() < 16_000 {
            let r = &mut t.runs[Self::slot(x, z)];
            *r = run(*r, (y - t.at) as i16);
        }
    }

    /// The cells `lo` to `hi` of a column were written: what is known around them is no more, what is over them or under them stays.
    fn wrote(&mut self, s: Space, x: i32, z: i32, lo: i32, hi: i32) {
        if let Some(t) = self.0.get_mut(&(s, x >> 4, z >> 4)) {
            let r = &mut t.runs[Self::slot(x, z)];
            r.known &= hi - t.at < i32::from(r.air) || lo - t.at > i32::from(r.to).max(i32::from(r.from) - 1);
        }
    }
}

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
    pub columns: Columns,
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
    /// A pass begins, with what those before read if they are `kept`. `alone`: whether nothing but the space's own matter may be at a column, which then tells what it becomes.
    pub fn begin(&mut self, kept: bool, mut alone: impl FnMut(Space, i32, i32) -> bool) {
        self.passes += 1;
        if !kept || self.columns.0.len() > MOST_TILES {
            self.clear();
            self.passes = 0;
        } else if self.passes > KEPT {
            self.columns.0.retain(|&(s, x, z), _| alone(s, x << 4, z << 4));
            self.clear_lines();
            self.passes = 0;
        }
        if self.lines.len() > MOST_PARTS {
            self.clear_lines();
        }
        self.on = true;
    }

    pub fn end(&mut self) {
        self.on = false;
    }

    /// What is known of a cell by its column ([`Columns::known`]), within a pass.
    pub fn column(&self, s: Space, x: i32, y: i32, z: i32, needs: i32) -> Option<Look> {
        self.on.then(|| self.columns.known(s, x, y, z, needs)).flatten()
    }

    /// Nothing is known any more: what is written is no longer told.
    pub fn clear(&mut self) {
        self.columns.0.clear();
        self.clear_lines();
    }

    fn clear_lines(&mut self) {
        self.lines.clear();
        self.layers.clear();
    }

    /// The cells of a box were written from outside: they are known no more, nor how much is under those over it.
    pub fn forget(&mut self, space: Space, lo: IVec3, hi: IVec3) {
        if self.columns.0.is_empty() && self.lines.is_empty() {
            return;
        }
        for tz in lo.z >> 4..=hi.z >> 4 {
            for tx in lo.x >> 4..=hi.x >> 4 {
                if !self.columns.0.contains_key(&(space, tx, tz)) {
                    continue;
                }
                for z in lo.z.max(tz << 4)..=hi.z.min(tz << 4 | 15) {
                    for x in lo.x.max(tx << 4)..=hi.x.min(tx << 4 | 15) {
                        self.columns.wrote(space, x, z, lo.y, hi.y);
                    }
                }
            }
        }
        // (the lines are read again from the columns, for little)
        let layers = |a: i32, b: i32| self.layers.iter().any(|&(s, y)| s == space && (a..=b).contains(&y));
        if layers(lo.y, hi.y + 1) {
            self.clear_lines();
        } else if layers(hi.y + 2, hi.y + STEPS[STEPS.len() - 1]) {
            self.raised = self.raised.wrapping_add(1);
        }
    }

    /// Whole columns of the terrain, 64 cells a side, were written or came by others than the grains: nothing is known of them any more.
    pub fn forget_columns(&mut self, columns: &[(i32, i32)]) {
        let known = self.columns.0.len();
        if known > 0 {
            for &(cx, cz) in columns {
                for i in 0..16 {
                    self.columns.0.remove(&(None, cx << 2 | i & 3, cz << 2 | i >> 2));
                }
            }
        }
        if self.columns.0.len() < known {
            self.clear_lines();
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
                // (nothing under it: less than any step)
                let none = part.less[0];
                part.less[1..].fill(none);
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
        self.columns.wrote(space, x, z, y, y);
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
        h.begin(false, |_, _, _| false);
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
                    // (what it was read as, until something is written)
                    h.note(&walk, k, *known.entry(cell(k)).or_insert(under));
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
            // (a box written from outside, in the layer or right under it: all is read again; further under it, what was read as a little is; one over it, or too far, changes nothing)
            let y = [5, 4, 3, -91, -92, 6][random(6) as usize];
            if random(8) == 0 {
                h.forget(None, IVec3::new(0, y, 0), IVec3::new(30, y, 20));
                match y {
                    4 | 5 => known.clear(),
                    -91 | 3 => known.retain(|_, under| *under == 0),
                    _ => {}
                }
            }
            // (another pass goes on from there)
            h.end();
            h.begin(true, |_, _, _| false);
            if h.lines.is_empty() {
                known.clear();
            }
        }
        h.end();
        h.begin(false, |_, _, _| false);
        assert_eq!(h.next(&Walk::new(None, [0, 5, 0], (1, 0)), 9, 650, 96), 9, "nothing known of a pass whose own is not kept");
    }

    /// Columns read at random layers, some written meanwhile: what is known of a cell is what is there.
    #[test]
    fn a_column_known_is_the_column() {
        let mut seed = 5u32;
        let mut random = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        let mut c = Columns::default();
        // (16 columns of 300 cells, in runs)
        let mut there = [[false; 300]; 16];
        for column in &mut there {
            let mut matter = false;
            for cell in column.iter_mut() {
                matter ^= random(20) == 0;
                *cell = matter;
            }
        }
        let (mut asked, mut answered, mut about) = (0, 0, [150; 16]);
        for _ in 0..200_000 {
            // (layer after layer, as a roof comes down; now and then another)
            let x = random(16) as i32;
            if random(64) == 0 {
                about[x as usize] = random(190) as i32 + 104;
            }
            let (y, needs) = (about[x as usize] + random(9) as i32 - 4, [1, 8, 40, 96][random(4) as usize]);
            let column = &there[x as usize];
            let under = |y: i32, most: i32| (1..=most).take_while(|k| column[(y - k) as usize]).count() as i32;
            asked += 1;
            if let Some(look) = c.known(None, x, y, 0, needs) {
                answered += 1;
                let is = if !column[y as usize] { Look::Air } else { Look::Matter(under(y, needs)) };
                let got = if let Look::Matter(u) = look { Look::Matter(u.min(needs)) } else { look };
                assert_eq!(got, is, "cell {y} of column {x}, {needs} asked under it");
            } else if column[y as usize] {
                let u = under(y, needs);
                c.matter(None, x, y, 0, u, u >= needs);
            } else {
                let up = (1..=random(96) as i32).take_while(|k| y + k < 300 && !column[(y + k) as usize]).count() as i32;
                c.air(None, x, y, 0, up);
            }
            if random(2_000) == 0 {
                let (x, y) = (random(16) as usize, random(300) as usize);
                there[x][y] ^= true;
                c.wrote(None, x as i32, 0, y as i32, y as i32);
            }
        }
        assert!(answered * 4 > asked, "{answered} answers of {asked}");
    }
}
