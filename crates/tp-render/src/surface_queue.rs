//! The bricks whose smooth surface waits to be fitted to their cells (`surface_fit.wgsl`), a few an image: until then their cells are drawn square.

use std::collections::VecDeque;
use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;

/// The atlas's rows that wait, each by its turn, in two lines: the land's and the objects'. They were a set, taken in no order: while the land sent more an image than are fitted, a
/// brick of a small object waited for seconds, another of it not.
#[derive(Default)]
pub struct SurfaceQueue {
    /// Each row's line, and its turn there.
    waiting: FxHashMap<u32, (usize, u64)>,
    /// In the order they came, those given back since among them.
    lines: [VecDeque<(u32, u64)>; 2],
    /// How many wait in each.
    counts: [usize; 2],
    came: u64,
}

/// How many of a line may be given back ones, over as many as wait, before they are taken out of it.
const GIVEN_BACK: usize = 1024;

impl SurfaceQueue {
    /// The brick of `row`, an object's or the land's, has new cells. One that waits keeps its turn.
    pub fn insert(&mut self, row: u32, object: bool) {
        let Entry::Vacant(e) = self.waiting.entry(row) else { return };
        let k = usize::from(object);
        self.came += 1;
        e.insert((k, self.came));
        self.lines[k].push_back((row, self.came));
        self.counts[k] += 1;
        // (a scene that is not drawn smooth never takes any)
        if self.lines[k].len() > 2 * self.counts[k] + GIVEN_BACK {
            let waiting = &self.waiting;
            self.lines[k].retain(|&(row, turn)| waiting.get(&row) == Some(&(k, turn)));
        }
    }

    /// `row` was given back.
    pub fn remove(&mut self, row: u32) {
        if let Some((k, _)) = self.waiting.remove(&row) {
            self.counts[k] -= 1;
        }
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    pub fn waits(&self, row: u32) -> bool {
        self.waiting.contains_key(&row)
    }

    /// The next `most` at most, no longer waiting: in the order they came, half of them objects' and half the land's while both have as many, so that neither holds the other. What
    /// waits is not gone through: 44 000 do as one flies into a land.
    pub fn take(&mut self, most: usize) -> Vec<u32> {
        let [land, objects] = self.counts;
        let from_objects = objects.min((most / 2).max(most.saturating_sub(land)));
        let mut rows = Vec::with_capacity(most.min(land + objects));
        for (k, n) in [land.min(most - from_objects), from_objects].into_iter().enumerate() {
            let end = rows.len() + n;
            while rows.len() < end {
                let Some((row, turn)) = self.lines[k].pop_front() else { break };
                if self.waiting.get(&row) == Some(&(k, turn)) {
                    self.remove(row);
                    rows.push(row);
                }
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows that come and are given back, none ever taken (a scene not drawn smooth): the lines stay as short as what waits.
    #[test]
    fn what_was_given_back_does_not_pile_up() {
        let mut q = SurfaceQueue::default();
        for r in 0..100_000u32 {
            q.insert(r % 500, r % 3 == 0);
            q.remove((r + 250) % 500);
        }
        assert!(q.lines.iter().all(|l| l.len() <= 2 * 500 + GIVEN_BACK), "{:?}", q.lines.each_ref().map(VecDeque::len));
        let n = q.len();
        assert_eq!((q.counts[0] + q.counts[1], q.take(10_000).len()), (n, n));
        assert!(q.is_empty() && q.lines.iter().all(VecDeque::is_empty));
    }

    /// An object's bricks are fitted at the next image, however many of the land's wait and come; the land's in the order they came, half of each image at least.
    #[test]
    fn neither_an_object_nor_the_land_waits_for_the_other() {
        let mut q = SurfaceQueue::default();
        (0..1000).for_each(|r| q.insert(r, false));
        assert_eq!(q.take(8).iter().max(), Some(&7), "the first come");
        (5000..5003).for_each(|r| q.insert(r, true));
        let mut rows = q.take(8);
        rows.sort_unstable();
        assert_eq!(rows, [8, 9, 10, 11, 12, 5000, 5001, 5002]);
        (6000..7000).for_each(|r| q.insert(r, true));
        let rows = q.take(8);
        assert_eq!(rows.iter().filter(|&&r| r < 1000).count(), 4, "{rows:?}");
        // (told again, a brick keeps its turn; given back, it waits no more)
        q.insert(17, false);
        q.remove(18);
        let rows = q.take(8);
        assert!(rows.contains(&17) && !q.waits(18) && !rows.contains(&18), "{rows:?}");
        let left = q.take(10_000);
        assert!(q.is_empty() && left.len() == 1000 - 8 - 5 - 4 - 4 - 1 + 1000 - 4 - 4, "{}", left.len());
    }
}
