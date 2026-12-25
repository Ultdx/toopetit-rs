//! The bricks of the ground whose contact shadow is still to be made (`normals.wgsl`: `occlusion`), a few an image: until then the ground is lit there as if nothing stood on it.

use crate::row_lines::RowLines;

/// The side of a cube of the land whose bricks wait together (cells of 1 cm): 512 bricks of the finest at the most.
const CUBE: f64 = 128.0;
/// The cubes with a line of their own, on each side about the eye: 41 m across, 20 m up. One further off shares that of one nearer.
const CUBES: [i32; 3] = [32, 16, 32];

/// The atlas's rows that wait, each with its node, in a line by cube of the land: those of the nearest cube are made first, in the order they came. They were one list, taken 32 an image off
/// its front: it kept the bricks given back since, which took their turn all the same, and an eye that walked had half a million of them before the ground it came to.
///
/// Nothing that waits is gone through as the eye moves: a brick keeps its cube. (Lines by how far each was, then by how far the eye had to go to be on it, were tried: the ground that had
/// come from afar had its turn late, or most of an image's looks went to put back what the eye had left behind.)
pub struct ContactQueue {
    lines: RowLines,
    /// The cubes about the eye's, the nearest first, and the place of each there, by its line were the eye's the first cube.
    around: Vec<[i32; 3]>,
    places: Vec<u16>,
    /// The eye's cube, and the place of the nearest that may hold one: those before it are looked at again once the eye is in another cube, or a brick has come there.
    eye: [i32; 3],
    next: usize,
}

impl Default for ContactQueue {
    fn default() -> Self {
        let sides = CUBES.map(|n| -n / 2..n / 2);
        let mut around: Vec<[i32; 3]> = vec![[0; 3]];
        for (a, side) in sides.into_iter().enumerate() {
            around = around.iter().flat_map(|&o| side.clone().map(move |c| std::array::from_fn(|b| if a == b { c } else { o[b] }))).collect();
        }
        around.sort_by_key(|o| o.iter().map(|c| c * c).sum::<i32>());
        let mut places = vec![0; around.len()];
        for (i, &o) in around.iter().enumerate() {
            places[line(o)] = i as u16;
        }
        Self { lines: RowLines::new(around.len()), around, places, eye: [0; 3], next: 0 }
    }
}

fn cube(at: [f64; 3]) -> [i32; 3] {
    at.map(|c| (c / CUBE).floor() as i32)
}

fn line(cube: [i32; 3]) -> usize {
    (0..3).fold(0, |k, a| k * CUBES[a] + cube[a].rem_euclid(CUBES[a])) as usize
}

impl ContactQueue {
    /// The brick of `row`, node `node` of the land, about `at` (cells), has new cells. One that waits keeps its turn.
    pub fn insert(&mut self, row: u32, node: usize, at: [f64; 3]) {
        if self.lines.told(row) == Some(node as u32) {
            return;
        }
        self.lines.remove(row);
        let at = cube(at);
        self.lines.push(row, line(at), node as u32);
        self.next = self.next.min(usize::from(self.places[line([0, 1, 2].map(|a| at[a] - self.eye[a]))]));
    }

    /// `row` was given back.
    pub fn remove(&mut self, row: u32) {
        self.lines.remove(row);
    }

    /// The next `most` at most, that wait no longer, the nearest to `eye` first: their rows and their nodes.
    pub fn take(&mut self, most: usize, eye: [f64; 3]) -> Vec<(u32, usize)> {
        if self.eye != cube(eye) {
            (self.eye, self.next) = (cube(eye), 0);
        }
        let most = most.min(self.len());
        let mut taken = Vec::with_capacity(most);
        while taken.len() < most
            && let Some(o) = self.around.get(self.next)
        {
            match self.lines.pop(line([0, 1, 2].map(|a| self.eye[a] + o[a]))) {
                Some((row, node)) => taken.push((row, node as usize)),
                None => self.next += 1,
            }
        }
        taken
    }

    pub fn waits(&self, row: u32) -> bool {
        self.lines.told(row).is_some()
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All that are made, the nearest cube first and in the order they came in each; one given back is not, one that comes back has its turn anew, and a row another node took is that one's.
    #[test]
    fn the_nearest_are_made_first_and_those_gone_never() {
        let mut q = ContactQueue::default();
        // (four cubes, 0, 5, 10 and 15 m away)
        let at = |row: u32| [f64::from(row % 4) * -500.0 - 10.0, 30.0, -20.0];
        (0..100).for_each(|row| q.insert(row, 1000 + row as usize, at(row)));
        q.remove(0);
        q.remove(4);
        q.insert(4, 7, at(4));
        q.insert(1, 9, at(1));
        q.insert(8, 1008, at(8));
        assert_eq!((q.len(), q.waits(0), q.waits(4)), (99, false, true));
        let mut made = q.take(30, at(0));
        // (one that comes nearer than those looked at last)
        q.insert(500, 5, at(0));
        assert_eq!(q.take(1, at(0)), [(500, 5)]);
        made.extend(q.take(1000, at(0)));
        let want: Vec<u32> = (8..100).step_by(4).chain([4]).chain((5..100).step_by(4)).chain([1]).chain((2..100).step_by(4)).chain((3..100).step_by(4)).collect();
        assert_eq!(made.iter().map(|m| m.0).collect::<Vec<_>>(), want);
        assert_eq!((made[23], made.iter().find(|m| m.0 == 1)), ((4, 7), Some(&(1, 9))));
        assert!(q.is_empty() && q.take(10, at(0)).is_empty());
    }

    /// Bricks every 2 cm along a way, each asked once the eye is 19 m from it and gone 20 m from it; an eye that goes along it, turns back, then goes on. Those made are at each image the
    /// nearest that wait, within two cubes.
    #[test]
    fn what_came_from_afar_is_made_as_the_eye_comes_to_it() {
        let mut q = ContactQueue::default();
        let at = |row: u32| f64::from(row) * 2.0 - 10_000.0;
        let (mut eye, mut asked, mut waits): (f64, u32, Vec<u32>) = (0.0, 4050, Vec::new());
        for image in 0..1500 {
            eye += if (300..400).contains(&image) { -12.0 } else { 12.0 };
            waits.retain(|&row| {
                let there = (at(row) - eye).abs() < 2000.0;
                if !there {
                    q.remove(row);
                }
                there
            });
            while at(asked) < eye + 1900.0 {
                q.insert(asked, asked as usize, [at(asked), 0.0, 0.0]);
                waits.push(asked);
                asked += 1;
            }
            let made = q.take(2, [eye, 0.0, 0.0]);
            assert_eq!(made.len(), 2);
            for (row, _) in made {
                let nearest = waits.iter().map(|&r| (at(r) - eye).abs()).fold(f64::MAX, f64::min);
                let far = (at(row) - eye).abs();
                assert!(far <= nearest + 2.0 * CUBE, "image {image}: one {:.1} m away, another waits {:.1} m away", far / 100.0, nearest / 100.0);
                waits.retain(|r| *r != row);
            }
        }
        assert_eq!(q.len(), waits.len());
    }
}
