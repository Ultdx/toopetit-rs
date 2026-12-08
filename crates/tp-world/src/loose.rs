//! A blast's loose matter (`voxel-world.ts:blastLoose`): a share of the matter a crater removes is thrown as
//! grains (lumps of 27 cells and more, at most `LOOSE_GRAINS` a column) that fly, land and are laid again as matter, each cell as its
//! matter's loose one (stone and limestone gravel, grass soil; matters without one are never thrown: soil, sand and snow stay
//! dust). Before, a crater's matter left as particles only: nothing came down.

use glam::DVec3;
use tp_math::Mulberry32;
use tp_physics::granular::{Granular, GranularTable, MAX_GRAINS};

/// Grains a column's crater throws at most (`LOOSE_GRAINS`, capped per column so multi-column blasts stay smooth).
pub const LOOSE_GRAINS: usize = 400;
/// Total grains a single explosion throws across all columns and objects (keeps 60 Hz during huge blasts).
pub const MAX_BLAST_GRAINS: usize = 1200;
/// Cells a column's crater throws at most (`LOOSE_CELLS`).
pub const LOOSE_CELLS: usize = 160_000;

/// The loose matter of one blast, gathered column by column as the crater is carved (the oracle's terrain columns are bodies of
/// their own, each its `blastLoose`, parts 1), then thrown.
pub struct LooseThrow {
    share: f64,
    throwable: [bool; 256],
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
        // Throw materials that break into loose matter (stone -> gravel, grass -> soil), granular
        // materials (sand, gravel, snow), and soft cohesive ground (soil, grass) so craters on
        // beaches, dunes, soil, snow, and rock all eject real matter that lands and builds up.
        let mut throwable = [false; 256];
        for i in 1..256 {
            throwable[i] = table.has_loose[i] || table.repose[i] > 0.0 || table.soft[i];
        }
        Self { share, throwable, loose: table.loose, flying, throws: Vec::new(), thrown: 0 }
    }

    /// One column's removed cells (`count`, `cell(i)` its i-th: world centre and matter, in the order carved): `left` of them,
    /// `share` of all, at most what the grains in flight leave room for and `LOOSE_CELLS`, in groups of `size` read from evenly
    /// spaced places of the list (`step`); each group's loose cells one grain.
    pub fn column(&mut self, count: usize, mut cell: impl FnMut(usize) -> (DVec3, u8)) {
        if !(self.share > 0.0) || count == 0 {
            return;
        }
        let blast_left = MAX_BLAST_GRAINS.saturating_sub(self.throws.len());
        if blast_left == 0 {
            return;
        }
        let room = ((MAX_GRAINS as i64 - (self.flying + self.throws.len()) as i64 - 64).max(0) as usize) * 27;
        let mut left = ((count as f64 * self.share.min(1.0)).round() as usize).min(room).min(LOOSE_CELLS);
        let grain_cap = LOOSE_GRAINS.min(blast_left).max(1);
        let size = 27usize.max(left.div_ceil(grain_cap));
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
                if self.throwable[m as usize] {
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

    /// Eject loose matter lumps from a blasted object's sampled removed cells (`sample_items`),
    /// scaled by `removed` cells so exploded objects also deposit matter onto terrain and objects.
    pub fn from_object_sample(&mut self, removed: u64, sample_items: &[(DVec3, u8)]) {
        if !(self.share > 0.0) || removed == 0 || sample_items.is_empty() {
            return;
        }
        let blast_left = MAX_BLAST_GRAINS.saturating_sub(self.throws.len()).min(80);
        let room = (MAX_GRAINS as i64 - (self.flying + self.throws.len()) as i64 - 64).max(0) as usize;
        let max_lumps = blast_left.min(room);
        if max_lumps == 0 {
            return;
        }
        let target_cells = ((removed as f64 * self.share.min(0.15)).round() as usize).min(max_lumps * 27);
        let lumps = (target_cells / 27).clamp(1, max_lumps).min(sample_items.len());
        let step = sample_items.len() as f64 / lumps as f64;
        for g in 0..lumps {
            let (p, m) = sample_items[((g as f64 * step) as usize).min(sample_items.len() - 1)];
            if m == 0 {
                continue;
            }
            let out_m = self.loose[m as usize];
            if out_m == 0 {
                continue;
            }
            let ms = vec![out_m; 27];
            self.thrown += ms.len() as u64;
            self.throws.push((p, ms, g as u32));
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
