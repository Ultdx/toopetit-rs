//! A blast's loose matter (`voxel-world.ts:blastLoose`, `granular.ts:deposit`): a share of the matter a crater removes is thrown as
//! grains (lumps of 27 cells and more, at most `LOOSE_GRAINS` a column) that fly, land and are laid again as matter, each cell as its
//! matter's loose one (stone and limestone gravel, grass soil; matters without one are never thrown: soil, sand and snow stay
//! dust). Before, a crater's matter left as particles only: nothing came down.

use glam::DVec3;
use tp_math::Mulberry32;
use tp_physics::granular::{GrainDeposit, Granular, GranularTable, MAX_GRAINS};

use crate::terrain_stream::{FitShape, GrownColumn, TerrainStream};
use tp_voxel::VOXEL as VOXEL_SIZE_M;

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

/// The cells of a heap around its landing cell (`HEAP`): 5 × 5 columns, the nearest first.
fn heap_foot() -> [(i32, i32); 25] {
    let mut foot = [(0, 0); 25];
    let mut k = 0;
    for z in -2..=2 {
        for x in -2..=2 {
            foot[k] = (x, z);
            k += 1;
        }
    }
    // (stable, as the oracle's `sort`: by the distance only, the order of their making kept)
    foot.sort_by_key(|&(x, z)| x * x + z * z);
    foot
}

/// Whether the terrain holds matter at world point `p` (an unloaded column generated; under a column's floor: matter).
fn solid(terrain: &mut TerrainStream, p: DVec3, tick: u64) -> bool {
    let (cx, cz) = terrain.col_coords(p.x, p.z);
    let col = terrain.ensure_column(cx, cz, tick);
    let o = col.world_origin();
    let l = ((p - o) / VOXEL_SIZE_M).floor();
    let d = col.volume.dims;
    let (x, y, z) = (l.x as i32, l.y as i32, l.z as i32);
    if y < 0 {
        return true;
    }
    if y >= d.y || x < 0 || z < 0 || x >= d.x || z >= d.z {
        return false;
    }
    col.volume.get(x, y, z) != 0
}

/// Matter `m` laid at world point `p` (its voxel); false where the column cannot hold it.
fn place(terrain: &mut TerrainStream, p: DVec3, m: u8, tick: u64) -> bool {
    let (cx, cz) = terrain.col_coords(p.x, p.z);
    let col = terrain.ensure_column(cx, cz, tick);
    let o = col.world_origin();
    let l = ((p - o) / VOXEL_SIZE_M).floor();
    let d = col.volume.dims;
    let (x, y, z) = (l.x as i32, l.y as i32, l.z as i32);
    if y < 0 || y >= d.y || x < 0 || z < 0 || x >= d.x || z >= d.z || col.volume.get(x, y, z) != 0 {
        return false;
    }
    col.volume_mut().set(x, y, z, m);
    terrain.mark_written((cx, cz));
    true
}

/// What a deposit did: cells laid, lost, and the columns grown for it (for the transactions).
#[derive(Default)]
pub struct Laid {
    pub laid: u64,
    pub lost: u64,
    pub grown: Vec<GrownColumn>,
}

/// A grain landed on the terrain laid as matter (`granular.ts:deposit`): risen out of matter that piled around it in flight, then a
/// compact heap over the 5 × 5 columns around where it landed, following the ground: each column's landing cell its first free
/// cell with matter under it within 8 cells, each cell to the lowest of them (the nearest on a tie), 6 cm over where it landed at
/// most. What the heap does not hold beside a void falls on from there (6 times at most); with no void, a new heap 6 cm higher (3
/// times); then lost.
pub fn deposit(terrain: &mut TerrainStream, granular: &mut Granular, dep: GrainDeposit, tick: u64, out: &mut Laid) {
    deposit_at(terrain, granular, dep.world_pos, &dep.matters, dep.material, dep.count as usize, dep.fell, 0, tick, out);
}

#[allow(clippy::too_many_arguments)]
fn deposit_at(
    terrain: &mut TerrainStream,
    granular: &mut Granular,
    p: DVec3,
    ms: &[u8],
    m: u8,
    n: usize,
    fell: u8,
    depth: u32,
    tick: u64,
    out: &mut Laid,
) {
    let matter = |k: usize| ms.get(k).copied().unwrap_or(m);
    let (bx, bz) = (p.x, p.z);
    let mut by = p.y;
    // (room for the heap: its columns grown over their tops, as `place`'s `fitUp`)
    out.grown.extend(terrain.fit(
        FitShape::Box { lo: DVec3::new(bx - 0.03, by - 0.1, bz - 0.03), hi: DVec3::new(bx + 0.03, by + 0.7, bz + 0.03) },
        true,
        tick,
    ));
    // (engulfed by matter that piled up around it in flight: risen to the first free level, 64 cm at most)
    let mut up = 0;
    while up < 64 && solid(terrain, DVec3::new(bx, by, bz), tick) {
        by += 0.01;
        up += 1;
    }
    let foot = heap_foot();
    let reach = if fell >= 1 { 100 } else { 8 };
    let mut land = [f64::NAN; 25];
    let mut fall: Option<usize> = None;
    for (i, &(ox, oz)) in foot.iter().enumerate() {
        let mut q = DVec3::new(bx + ox as f64 * 0.01, by, bz + oz as f64 * 0.01);
        if solid(terrain, q, tick) {
            continue;
        }
        let mut under = false;
        for _ in 0..reach {
            if solid(terrain, q - DVec3::new(0.0, 0.01, 0.0), tick) {
                under = true;
                break;
            }
            q.y -= 0.01;
        }
        under = under || solid(terrain, q - DVec3::new(0.0, 0.01, 0.0), tick);
        if under {
            land[i] = q.y;
        } else if fall.is_none() {
            fall = Some(i);
        }
    }
    let mut left = n;
    while left > 0 {
        let mut best: Option<usize> = None;
        for i in 0..25 {
            if land[i].is_nan() {
                continue;
            }
            if best.is_none_or(|b| land[i] < land[b] - 0.005) {
                best = Some(i);
            }
        }
        let Some(best) = best else { break };
        let low = land[best] + 0.005;
        for i in best..25 {
            if left == 0 {
                break;
            }
            if !(land[i] < low) {
                continue;
            }
            let (ox, oz) = foot[i];
            let (x, z, y) = (bx + ox as f64 * 0.01, bz + oz as f64 * 0.01, land[i]);
            if place(terrain, DVec3::new(x, y, z), matter(n - left), tick) {
                left -= 1;
                out.laid += 1;
            }
            let upp = DVec3::new(x, y + 0.01, z);
            land[i] = if upp.y > by + 0.055 || solid(terrain, upp, tick) { f64::NAN } else { upp.y };
        }
    }
    if left == 0 {
        return;
    }
    let rest: Vec<u8> = (n - left..n).map(matter).collect();
    if let (Some(f), true) = (fall, fell < 6) {
        // (beside a void: the rest falls on from there)
        let (ox, oz) = foot[f];
        granular.spawn_cells(DVec3::new(bx + ox as f64 * 0.01, by, bz + oz as f64 * 0.01), DVec3::ZERO, tick, rest[0], left as u32, 0, rest, fell + 1);
        return;
    }
    if depth < 3 {
        // (a heap full: the rest as a new heap on top of it)
        deposit_at(terrain, granular, DVec3::new(bx, by + 0.06, bz), &rest, rest[0], left, fell, depth + 1, tick, out);
        return;
    }
    out.lost += left as u64;
}
