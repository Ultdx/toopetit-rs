//! A blast's loose matter (`voxel-world.ts:blastLoose`): a share of the matter a crater removes is thrown as
//! grains (lumps of 27 cells and more, at most `LOOSE_GRAINS` a column) that fly, land and are laid again as matter, each cell as its
//! matter's loose one (stone and limestone gravel, grass soil; matters without one are never thrown: soil, sand and snow stay
//! dust). Before, a crater's matter left as particles only: nothing came down.

use glam::DVec3;
use tp_math::Mulberry32;
use tp_physics::granular::{Granular, GranularTable, MAX_GRAINS};

/// Grains a column's crater throws at most (`LOOSE_GRAINS`).
pub const LOOSE_GRAINS: usize = 1200;
/// Cells a column's crater throws at most (`LOOSE_CELLS`).
pub const LOOSE_CELLS: usize = 160_000;

/// The loose matter of one blast, gathered column by column as the crater is carved (the oracle's terrain columns are bodies of
/// their own, each its `blastLoose`, parts 1), then thrown.
pub struct LooseThrow {
    share: f64,
    has_loose: [bool; 256],
    loose: [u8; 256],
    /// Grains already in flight before the blast (`granular.grains.length`).
    flying: usize,
    /// The grains to throw: the mean of their cells, their matters, their group's index (the jitter's seed).
    pub throws: Vec<(DVec3, Vec<u8>, u32)>,
    /// Cells thrown.
    pub thrown: u64,
}

impl LooseThrow {
    pub fn new(share: f64, table: &GranularTable, flying: usize) -> Self {
        Self { share, has_loose: table.has_loose, loose: table.loose, flying, throws: Vec::new(), thrown: 0 }
    }

    /// One column's removed cells (`count`, `cell(i)` its i-th: world centre and matter, in the order carved): `left` of them,
    /// `share` of all, at most what the grains in flight leave room for and `LOOSE_CELLS`, in groups of `size` read from evenly
    /// spaced places of the list (`step`); each group's loose cells one grain.
    pub fn column(&mut self, count: usize, mut cell: impl FnMut(usize) -> (DVec3, u8)) {
        if !(self.share > 0.0) || count == 0 {
            return;
        }
        let room = (MAX_GRAINS as i64 - (self.flying + self.throws.len()) as i64 - 64).max(0) as usize * 27;
        let mut left = ((count as f64 * self.share.min(1.0)).round() as usize).min(room).min(LOOSE_CELLS);
        let size = 27usize.max(left.div_ceil(LOOSE_GRAINS));
        let groups = left.div_ceil(size);
        let step = count as f64 / groups.max(1) as f64;
        let mut g = 0usize;
        while g < groups && left > 0 {
            let start = (g as f64 * step).floor() as usize;
            let end = count.min(start + size);
            let (mut sum, mut ms) = (DVec3::ZERO, Vec::new());
            let mut i = start;
            while i < end && ms.len() < left {
                let (p, m) = cell(i);
                if self.has_loose[m as usize] {
                    sum += p;
                    ms.push(self.loose[m as usize]);
                }
                i += 1;
            }
            if !ms.is_empty() {
                left -= ms.len();
                self.thrown += ms.len() as u64;
                self.throws.push((sum / ms.len() as f64, ms, g as u32));
            }
            g += 1;
        }
    }

    /// The grains thrown (`throwGrain`): from the blast at `center` of `force`, toward the ground's free side `free`, each with the
    /// blast's noise (three draws of `rng` a grain, in order).
    pub fn launch(self, granular: &mut Granular, center: DVec3, force: f64, free: Option<DVec3>, rng: &mut Mulberry32, tick: u64) {
        for (p, ms, g) in self.throws {
            let noise = [rng.next_f64() - 0.5, rng.next_f64() - 0.5, rng.next_f64() - 0.5];
            granular.throw_grain(p, DVec3::ZERO, ms, Some(center), force, free, noise, g, 0, tick);
        }
    }
}
