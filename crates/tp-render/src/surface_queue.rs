//! The bricks whose smooth surface waits to be fitted to their cells (`surface_fit.wgsl`), a few an image: until then their cells are drawn square.

use crate::row_lines::RowLines;

/// The atlas's rows that wait, in two lines: the land's and the objects'. They were a set, taken in no order: while the land sent more an image than are fitted, a
/// brick of a small object waited for seconds, another of it not.
///
/// Those given back were once left in the line, and taken out of it all together when they were more than what waited: every row gone through in one image, 4 to 8 ms of it.
pub struct SurfaceQueue {
    lines: RowLines,
}

impl Default for SurfaceQueue {
    fn default() -> Self {
        Self { lines: RowLines::new(2) }
    }
}

impl SurfaceQueue {
    /// The brick of `row`, an object's or the land's, has new cells. One that waits keeps its turn.
    pub fn insert(&mut self, row: u32, object: bool) {
        if !self.waits(row) {
            self.lines.push(row, usize::from(object), 0);
        }
    }

    /// `row` was given back.
    pub fn remove(&mut self, row: u32) {
        self.lines.remove(row);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn waits(&self, row: u32) -> bool {
        self.lines.told(row).is_some()
    }

    /// The next `most` at most, no longer waiting: in the order they came, half of them objects' and half the land's while both have as many, so that neither holds the other. What
    /// waits is not gone through: 44 000 do as one flies into a land.
    pub fn take(&mut self, most: usize) -> Vec<u32> {
        let [land, objects] = [0, 1].map(|k| self.lines.count(k));
        let from_objects = objects.min((most / 2).max(most.saturating_sub(land)));
        let mut rows = Vec::with_capacity(most.min(land + objects));
        for (k, n) in [land.min(most - from_objects), from_objects].into_iter().enumerate() {
            rows.extend((0..n).filter_map(|_| self.lines.pop(k)).map(|(row, _)| row));
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::ATLAS_HEIGHT;

    /// Rows that come, are given back and are taken in any order, against a plain list of those that wait: the same are taken, in the same order.
    #[test]
    fn what_waits_is_taken_in_the_order_it_came() {
        let (mut q, mut plain) = (SurfaceQueue::default(), [Vec::<u32>::new(), Vec::new()]);
        let mut seed = 7u32;
        let mut next = |most: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % most
        };
        for turn in 0..30_000 {
            // (rows of the first layer of the atlas and of the third)
            let (n, object) = (next(1500), next(3) == 0);
            let row = if n < 750 { n } else { n + 2 * ATLAS_HEIGHT };
            match next(100) {
                0..=59 => {
                    if !plain.iter().any(|l| l.contains(&row)) {
                        plain[usize::from(object)].push(row);
                    }
                    q.insert(row, object);
                }
                60..=97 => {
                    plain.iter_mut().for_each(|l| l.retain(|r| *r != row));
                    q.remove(row);
                }
                _ => {
                    let most = next(40) as usize;
                    let [land, objects] = plain.each_ref().map(Vec::len);
                    let from_objects = objects.min((most / 2).max(most.saturating_sub(land)));
                    let mut want: Vec<u32> = plain[0].drain(..land.min(most - from_objects)).collect();
                    want.extend(plain[1].drain(..from_objects));
                    assert_eq!(q.take(most), want, "at {turn}");
                }
            }
            assert_eq!((q.len(), q.waits(row)), (plain[0].len() + plain[1].len(), plain.iter().any(|l| l.contains(&row))), "at {turn}");
        }
        let n = q.len();
        assert_eq!(q.take(10_000).len(), n);
        assert!(n > 100 && q.is_empty());
    }

    /// No call goes through all that waits: of 200 000 bricks, two are given back for each that comes. Each turn by its shortest of five times the same turns: the machine does something
    /// else at one or another of them.
    #[test]
    fn no_call_goes_through_all_that_waits() {
        let mut shortest: Vec<f64> = Vec::new();
        for _ in 0..5 {
            let mut q = SurfaceQueue::default();
            (0..200_000).for_each(|r| q.insert(r, false));
            for i in 0..90_000u32 {
                let at = std::time::Instant::now();
                q.remove(2 * i);
                q.remove(2 * i + 1);
                q.insert(200_000 + i, false);
                let ms = at.elapsed().as_secs_f64() * 1e3;
                match shortest.get_mut(i as usize) {
                    Some(s) => *s = s.min(ms),
                    None => shortest.push(ms),
                }
            }
            assert_eq!(q.len(), 200_000 - 90_000);
        }
        let longest = shortest.iter().fold(0.0, |a: f64, b| a.max(*b));
        println!("the longest turn: {longest:.3} ms");
        assert!(longest < 0.5, "a turn of {longest:.2} ms");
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
