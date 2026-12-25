//! The islands of the terrain looked for beside the steps (`VoxelWorld::ground_beside`, or `cuts_beside` with the trees), on a copy of the columns, while a trench goes on being dug: 9 to 33 ms a step for
//! twenty steps, the search in each going through the same bricks again.
//!
//! What is taken meanwhile joins nothing: an island found stays one, unless some of it was dug, or something was laid between it and the ground (a block, grains that
//! came to rest). So each is looked at once more before it falls ([`stands_apart`]); one that changed is looked for again, with what was taken since.

use std::sync::{Arc, Mutex, mpsc};

use glam::IVec3;
use rustc_hash::FxHashMap;
use tp_voxel::NodeContent;

use crate::taken::{Run, Taken};
use crate::terrain_islands::{Cells, ColumnsKept, ColumnsView, Island, IslandView, around, terrain_islands};
use crate::world::VoxelWorld;

/// The search under way, and what was taken since it began.
#[derive(Default)]
pub(crate) struct IslandsBeside {
    sought: Option<Sought>,
    waiting: Taken,
}

struct Sought {
    taken: Arc<Taken>,
    found: Mutex<mpsc::Receiver<Vec<Island>>>,
}

impl IslandsBeside {
    pub(crate) fn is_quiet(&self) -> bool {
        self.sought.is_none() && self.waiting.is_empty()
    }
}

/// A brick's matter by rows along x: bit `x` of `[y + 16 z]`.
type Rows = [u16; 256];

fn rows(cells: &Cells) -> Rows {
    match cells {
        Cells::All(0) => [0; 256],
        Cells::All(_) => [u16::MAX; 256],
        Cells::Each(c) => std::array::from_fn(|r| (0..16).fold(0, |m, x| m | u16::from(c[(r << 4) + x] != 0) << x)),
    }
}

/// Whether the island is there as it was found, and touches nothing else.
fn stands_apart<'a>(view: &mut impl IslandView<'a>, island: &Island) -> bool {
    let mut own: FxHashMap<IVec3, Rows> = FxHashMap::default();
    for (at, content) in &island.bricks {
        let now = view.cells(*at);
        let mine = match content {
            NodeContent::Empty => [0; 256],
            NodeContent::Uniform(m) if matches!(now, Cells::All(n) if n == *m) => [u16::MAX; 256],
            NodeContent::Uniform(_) => return false,
            NodeContent::Detailed(c) => {
                if (0..c.len()).any(|i| c[i] != 0 && now.at(i) != c[i]) {
                    return false;
                }
                rows(&Cells::Each(c))
            }
        };
        own.insert(*at, mine);
    }
    let mut rest = |b: IVec3| {
        let mine = own.get(&b);
        let mut there = rows(&view.cells(b));
        for (t, m) in there.iter_mut().zip(mine.into_iter().flatten()) {
            *t &= !m;
        }
        there
    };
    for (at, _) in &island.bricks {
        let (mine, here) = (&own[at], rest(*at));
        let around = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z].map(|d| rest(*at + d));
        let apart = (0..256usize).all(|r| {
            let (y, z, m) = (r & 15, r >> 4, mine[r]);
            let row = |inside: bool, k: usize, side: usize, over: usize| if inside { here[k] } else { around[side][over] };
            let beside = (here[r] << 1 | around[0][r] >> 15)
                | (here[r] >> 1 | around[1][r] << 15)
                | row(y > 0, r.wrapping_sub(1), 2, r | 15)
                | row(y < 15, r + 1, 3, r & !15)
                | row(z > 0, r.wrapping_sub(16), 4, r | 240)
                | row(z < 15, r + 16, 5, r & 15);
            m & beside == 0
        });
        if !apart {
            return false;
        }
    }
    true
}

impl VoxelWorld {
    /// What was taken since the last step looked at beside them; the islands found meanwhile detached. `wait`: all of them, now.
    pub(crate) fn seek_islands_beside(&mut self, taken: Taken, wait: bool) {
        self.islands_beside.waiting.append(taken, IVec3::ZERO);
        if let Some(mut s) = self.islands_beside.sought.take() {
            let found = s.found.get_mut().unwrap_or_else(|e| e.into_inner());
            match if wait { found.recv().map_err(|_| mpsc::TryRecvError::Disconnected) } else { found.try_recv() } {
                Ok(islands) => self.let_apart(&s.taken, islands),
                Err(mpsc::TryRecvError::Empty) => return self.islands_beside.sought = Some(s),
                // (its thread failed: in this step, then)
                Err(mpsc::TryRecvError::Disconnected) => self.seek_islands(&s.taken),
            }
        }
        if self.islands_beside.waiting.is_empty() {
            return;
        }
        let taken = Arc::new(std::mem::take(&mut self.islands_beside.waiting));
        if wait {
            return self.seek_islands(&taken);
        }
        let ((centre, reach), (told, found)) = (around(&taken), mpsc::channel());
        let (kept, seeds) = (ColumnsKept::of(&self.terrain, centre, reach), Arc::clone(&taken));
        crate::cut_resting::begin_beside(crate::cut_resting::Line::Ground, move || {
            drop(told.send(terrain_islands(&mut ColumnsView::new(&kept, centre, reach), &seeds)));
        });
        self.islands_beside.sought = Some(Sought { taken, found: found.into() });
    }

    /// The islands found around `taken` detached, where they are islands still; the others looked for again from the cuts beside them.
    fn let_apart(&mut self, taken: &Taken, islands: Vec<Island>) {
        let mut changed: Vec<(IVec3, IVec3)> = Vec::new();
        for (i, island) in islands.into_iter().enumerate() {
            let Some(&(first, _)) = island.bricks.first() else { continue };
            // (every column that is there; one that left holds)
            let mut view = ColumnsView::new(&self.terrain, (first.x >> 2, first.z >> 2), i32::MAX >> 4);
            if stands_apart(&mut view, &island) {
                self.stats.islands += 1;
                self.detach_terrain(i, island);
            } else {
                let at = island.bricks.iter().map(|b| b.0);
                let (lo, hi) = at.fold((first, first), |(lo, hi), b| (lo.min(b), hi.max(b)));
                changed.push((lo * 16 - 1, hi * 16 + 16));
            }
        }
        if changed.is_empty() {
            return;
        }
        let near = |lo: IVec3, hi: IVec3| changed.iter().any(|(a, b)| lo.cmple(*b).all() && hi.cmpge(*a).all());
        let mut again = Taken::default();
        for run in taken.runs() {
            match run {
                Run::Cells(cells) => again.cells.extend(cells.iter().copied().filter(|&c| near(c, c))),
                Run::Whole(o) if near(o, o + 15) => again.whole.push((again.cells.len(), o)),
                Run::Whole(_) => {}
            }
        }
        again.append(std::mem::take(&mut self.islands_beside.waiting), IVec3::ZERO);
        self.islands_beside.waiting = again;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bricks of a view given one by one: air anywhere else.
    struct Given(FxHashMap<IVec3, Box<[u8; 4096]>>);
    impl<'a> IslandView<'a> for &'a Given {
        fn cells(&mut self, b: IVec3) -> Cells<'a> {
            self.0.get(&b).map_or(Cells::All(0), |c| Cells::Each(c))
        }
        fn edited(&mut self, _: IVec3) -> bool {
            true
        }
        fn anchored(&mut self, _: IVec3) -> bool {
            false
        }
        fn brick_anchored(&mut self, _: IVec3) -> bool {
            false
        }
    }

    fn put(w: &mut Given, p: IVec3, m: u8) {
        let c = p & 15;
        w.0.entry(p >> 4).or_insert_with(|| Box::new([0; 4096]))[(c.x + 16 * c.y + 256 * c.z) as usize] = m;
    }

    /// An island across the corner of eight bricks: it stands apart, whatever lies two cells from it; not once a cell is laid against any of its faces, nor once one
    /// of its own is gone or is of another matter.
    #[test]
    fn an_island_touched_or_dug_since_is_told_from_one_that_stands_apart() {
        let mut w = Given(FxHashMap::default());
        let inside: Vec<IVec3> = (0..64).map(|i| IVec3::new(14 + i % 4, 14 + i / 4 % 4, 14 + i / 16)).collect();
        for &p in &inside {
            put(&mut w, p, 3);
        }
        let island = Island { bricks: w.0.iter().map(|(b, c)| (*b, NodeContent::Detailed(c.clone()))).collect(), count: 64 };
        assert_eq!(island.bricks.len(), 8);
        for i in 0..512 {
            let p = IVec3::new(12 + i % 8, 12 + i / 8 % 8, 12 + i / 64);
            let out = (IVec3::splat(14) - p).max(p - IVec3::splat(17)).max(IVec3::ZERO);
            if out.element_sum() >= 2 {
                put(&mut w, p, 7);
            }
        }
        assert!(stands_apart(&mut &w, &island), "what touches it by an edge or a corner holds nothing");
        for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
            for p in [IVec3::splat(15) - axis * 2, IVec3::splat(16) + axis * 2] {
                let mut touched = Given(w.0.clone());
                put(&mut touched, p, 7);
                assert!(!stands_apart(&mut &touched, &island), "touched at {p}");
            }
        }
        for m in [0, 4] {
            let mut dug = Given(w.0.clone());
            put(&mut dug, IVec3::splat(16), m);
            assert!(!stands_apart(&mut &dug, &island), "one of its cells is {m} now");
        }
    }
}
