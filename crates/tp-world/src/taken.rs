//! What an edit took from a volume, in the order it went: cells one by one, or a whole brick at once.

use glam::IVec3;

/// The cells taken, each whole brick of one matter kept as one entry: what is looked for around them (the grains to wake, the islands to
/// drop) is at its faces alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    pub cells: Vec<IVec3>,
    /// How many of `cells` went before the brick, and its first cell.
    pub whole: Vec<(usize, IVec3)>,
}

/// A part of [`Taken`], in order.
pub(crate) enum Run<'a> {
    Cells(&'a [IVec3]),
    Whole(IVec3),
}

impl Taken {
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty() && self.whole.is_empty()
    }

    /// How many cells were taken.
    pub fn count(&self) -> u64 {
        self.cells.len() as u64 + self.whole.len() as u64 * tp_voxel::BRICK_CELLS as u64
    }

    pub(crate) fn runs(&self) -> impl Iterator<Item = Run<'_>> {
        let ends = self.whole.iter().map(|w| Some(*w)).chain(std::iter::once(None));
        let mut from = 0;
        ends.flat_map(move |w| {
            let to = w.map_or(self.cells.len(), |w| w.0);
            let cells = &self.cells[from..to];
            from = to;
            [(!cells.is_empty()).then_some(Run::Cells(cells)), w.map(|w| Run::Whole(w.1))].into_iter().flatten()
        })
    }

    /// `other`'s after these, moved by `by` (whole bricks of its frame are whole bricks of this one: `by` in bricks).
    pub(crate) fn append(&mut self, other: Taken, by: IVec3) {
        debug_assert!(other.whole.is_empty() || by & IVec3::splat(15) == IVec3::ZERO);
        let before = self.cells.len();
        self.whole.extend(other.whole.into_iter().map(|(n, at)| (before + n, at + by)));
        self.cells.extend(other.cells.into_iter().map(|c| c + by));
    }

    /// Every cell, one by one, in the order they went.
    pub fn into_cells(self) -> Vec<IVec3> {
        if self.whole.is_empty() {
            return self.cells;
        }
        let mut out = Vec::with_capacity(self.count() as usize);
        for run in self.runs() {
            match run {
                Run::Cells(c) => out.extend_from_slice(c),
                Run::Whole(at) => out.extend(brick_cells().map(|c| at + c)),
            }
        }
        out
    }
}

/// A brick's cells in the order an edit takes them: by layers, then rows.
pub(crate) fn brick_cells() -> impl Iterator<Item = IVec3> {
    (0..4096).map(|i| IVec3::new(i & 15, i >> 8, (i >> 4) & 15))
}
