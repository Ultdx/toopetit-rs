//! Rows of the atlas that wait for something, in the order they came.

use crate::atlas::ATLAS_HEIGHT;

/// The rows of a layer of the atlas, whose places are made together.
const LAYER: usize = ATLAS_HEIGHT as usize;
/// No row.
const NONE: u32 = u32::MAX;

/// Where a row waits: the rows before and after it in its line, that line (`NOWHERE`'s: it does not wait), and what was told with it.
#[derive(Clone, Copy)]
struct Place {
    before: u32,
    after: u32,
    line: u32,
    told: u32,
}

const NOWHERE: Place = Place { before: NONE, after: NONE, line: NONE, told: 0 };

/// Rows of the atlas in lines, each row once. It holds those next to it in its line: one that comes, is taken or is given back touches those alone.
pub(crate) struct RowLines {
    /// Each row's place, by layer of the atlas: a new layer moves none of the others.
    places: Vec<Box<[Place; LAYER]>>,
    /// The first and the last of each line.
    ends: Vec<[u32; 2]>,
    /// How many wait in each, and in all.
    counts: Vec<usize>,
    all: usize,
}

impl RowLines {
    pub fn new(lines: usize) -> Self {
        Self { places: Vec::new(), ends: vec![[NONE; 2]; lines], counts: vec![0; lines], all: 0 }
    }

    fn place(&self, row: u32) -> Place {
        self.places.get(row as usize / LAYER).map_or(NOWHERE, |l| l[row as usize % LAYER])
    }

    fn place_mut(&mut self, row: u32) -> &mut Place {
        &mut self.places[row as usize / LAYER][row as usize % LAYER]
    }

    /// `row`, that waits in none, comes last in `line`; `told` comes back with it.
    pub fn push(&mut self, row: u32, line: usize, told: u32) {
        while self.places.len() <= row as usize / LAYER {
            self.places.push(Box::new([NOWHERE; LAYER]));
        }
        debug_assert!(self.line_of(row).is_none(), "row {row} waits already");
        let last = std::mem::replace(&mut self.ends[line][1], row);
        match last {
            NONE => self.ends[line][0] = row,
            _ => self.place_mut(last).after = row,
        }
        *self.place_mut(row) = Place { before: last, after: NONE, line: line as u32, told };
        self.counts[line] += 1;
        self.all += 1;
    }

    /// `row` leaves its line, if it is in one.
    pub fn remove(&mut self, row: u32) {
        let Some(k) = self.line_of(row) else { return };
        let Place { before, after, .. } = self.place(row);
        match before {
            NONE => self.ends[k][0] = after,
            _ => self.place_mut(before).after = after,
        }
        match after {
            NONE => self.ends[k][1] = before,
            _ => self.place_mut(after).before = before,
        }
        *self.place_mut(row) = NOWHERE;
        self.counts[k] -= 1;
        self.all -= 1;
    }

    /// The first of `line`, that leaves it, and what was told with it.
    pub fn pop(&mut self, line: usize) -> Option<(u32, u32)> {
        let row = self.ends[line][0];
        if row == NONE {
            return None;
        }
        let told = self.place(row).told;
        self.remove(row);
        Some((row, told))
    }

    fn line_of(&self, row: u32) -> Option<usize> {
        match self.place(row).line {
            NONE => None,
            k => Some(k as usize),
        }
    }

    /// What was told with `row`, if it waits.
    pub fn told(&self, row: u32) -> Option<u32> {
        let p = self.place(row);
        (p.line != NONE).then_some(p.told)
    }

    /// How many wait in `line`.
    pub fn count(&self, line: usize) -> usize {
        self.counts[line]
    }

    pub fn len(&self) -> usize {
        self.all
    }
}
