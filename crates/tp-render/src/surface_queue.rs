//! The bricks whose smooth surface waits to be fitted to their cells (`surface_fit.wgsl`), a few an image: until then their cells are drawn square.

use crate::atlas::ATLAS_HEIGHT;

/// The rows of a layer of the atlas, whose places are made together.
const LAYER: usize = ATLAS_HEIGHT as usize;
/// No row.
const NONE: u32 = u32::MAX;

/// Where a row waits: the rows before and after it in its line, the objects' or the land's (none: it does not wait).
#[derive(Clone, Copy)]
struct Place {
    before: u32,
    after: u32,
    object: Option<bool>,
}

const NOWHERE: Place = Place { before: NONE, after: NONE, object: None };

/// The atlas's rows that wait, in two lines: the land's and the objects'. They were a set, taken in no order: while the land sent more an image than are fitted, a
/// brick of a small object waited for seconds, another of it not.
///
/// Each row holds those next to it in its line: one that comes, is taken or is given back touches those alone. Those given back were once left in the line, and taken out of it all
/// together when they were more than what waited: every row gone through in one image, 4 to 8 ms of it.
pub struct SurfaceQueue {
    /// Each row's place, by layer of the atlas: a new layer moves none of the others.
    places: Vec<Box<[Place; LAYER]>>,
    /// The first and the last of each line.
    ends: [[u32; 2]; 2],
    /// How many wait in each.
    counts: [usize; 2],
}

impl Default for SurfaceQueue {
    fn default() -> Self {
        Self { places: Vec::new(), ends: [[NONE; 2]; 2], counts: [0; 2] }
    }
}

impl SurfaceQueue {
    fn place(&self, row: u32) -> Place {
        self.places.get(row as usize / LAYER).map_or(NOWHERE, |l| l[row as usize % LAYER])
    }

    fn place_mut(&mut self, row: u32) -> &mut Place {
        &mut self.places[row as usize / LAYER][row as usize % LAYER]
    }

    /// The brick of `row`, an object's or the land's, has new cells. One that waits keeps its turn.
    pub fn insert(&mut self, row: u32, object: bool) {
        while self.places.len() <= row as usize / LAYER {
            self.places.push(Box::new([NOWHERE; LAYER]));
        }
        if self.waits(row) {
            return;
        }
        let k = usize::from(object);
        let last = std::mem::replace(&mut self.ends[k][1], row);
        match last {
            NONE => self.ends[k][0] = row,
            _ => self.place_mut(last).after = row,
        }
        *self.place_mut(row) = Place { before: last, after: NONE, object: Some(object) };
        self.counts[k] += 1;
    }

    /// `row` was given back.
    pub fn remove(&mut self, row: u32) {
        let Place { before, after, object: Some(object) } = self.place(row) else { return };
        let k = usize::from(object);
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
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        self.counts[0] + self.counts[1]
    }

    pub fn waits(&self, row: u32) -> bool {
        self.place(row).object.is_some()
    }

    /// The next `most` at most, no longer waiting: in the order they came, half of them objects' and half the land's while both have as many, so that neither holds the other. What
    /// waits is not gone through: 44 000 do as one flies into a land.
    pub fn take(&mut self, most: usize) -> Vec<u32> {
        let [land, objects] = self.counts;
        let from_objects = objects.min((most / 2).max(most.saturating_sub(land)));
        let mut rows = Vec::with_capacity(most.min(land + objects));
        for (k, n) in [land.min(most - from_objects), from_objects].into_iter().enumerate() {
            for _ in 0..n {
                let row = self.ends[k][0];
                self.remove(row);
                rows.push(row);
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
