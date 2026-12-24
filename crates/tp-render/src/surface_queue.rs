//! The bricks whose smooth surface waits to be fitted to their cells (`surface_fit.wgsl`), a few an image: until then their cells are drawn square.

use rustc_hash::FxHashMap;

/// The atlas's rows that wait, each by its turn. They were a set, taken in no order: while the land sent more an image than are fitted, a brick of a small object
/// waited for seconds, another of it not.
#[derive(Default)]
pub struct SurfaceQueue {
    waiting: FxHashMap<u32, (bool, u64)>,
    came: u64,
}

impl SurfaceQueue {
    /// The brick of `row`, an object's or the land's, has new cells. One that waits keeps its turn.
    pub fn insert(&mut self, row: u32, object: bool) {
        self.came += 1;
        self.waiting.entry(row).or_insert((object, self.came)).0 = object;
    }

    /// `row` was given back.
    pub fn remove(&mut self, row: u32) {
        self.waiting.remove(&row);
    }

    pub fn clear(&mut self) {
        self.waiting.clear();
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

    /// The next `most` at most, no longer waiting: in the order they came, half of them objects' and half the land's while both have as many, so that neither holds the other.
    pub fn take(&mut self, most: usize) -> Vec<u32> {
        let mut of = [Vec::new(), Vec::new()];
        self.waiting.iter().for_each(|(&row, &(object, turn))| of[usize::from(object)].push((turn, row)));
        let [land, objects] = of.each_ref().map(Vec::len);
        let from_objects = objects.min((most / 2).max(most.saturating_sub(land)));
        let mut rows = Vec::with_capacity(most);
        for (list, n) in of.iter_mut().zip([land.min(most - from_objects), from_objects]) {
            if n < list.len() {
                list.select_nth_unstable(n);
            }
            rows.extend(list[..n].iter().map(|&(_, row)| row));
        }
        rows.iter().for_each(|r| self.remove(*r));
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
