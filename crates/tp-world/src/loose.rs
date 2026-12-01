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

/// What a deposit reads and writes (`granular.ts`'s `solidXYZ`, `place`, `spawn`): the terrain in the world, a grid in a test.
pub trait Ground {
    /// Whether matter holds world point `p`.
    fn solid(&mut self, p: DVec3) -> bool;
    /// Matter `m` laid at world point `p`; false where it cannot be.
    fn place(&mut self, p: DVec3, m: u8) -> bool;
    /// A grain of the cells `ms` falling on from `p` at rest, fallen `fell` times.
    fn spawn(&mut self, p: DVec3, ms: Vec<u8>, fell: u8);
}

/// The terrain as a deposit's ground (an unloaded column generated; under a column's floor: matter).
struct TerrainGround<'a> {
    terrain: &'a mut TerrainStream,
    granular: &'a mut Granular,
    tick: u64,
    /// The columns grown upwards for a cell laid over their top (`fitUp`).
    grown: Vec<GrownColumn>,
}

impl TerrainGround<'_> {
    fn voxel(&mut self, p: DVec3) -> ((i32, i32), i32, i32, i32, bool) {
        let (cx, cz) = self.terrain.col_coords(p.x, p.z);
        let col = self.terrain.ensure_column(cx, cz, self.tick);
        let l = ((p - col.world_origin()) / VOXEL_SIZE_M).floor();
        let d = col.volume.dims;
        let (x, y, z) = (l.x as i32, l.y as i32, l.z as i32);
        ((cx, cz), x, y, z, x >= 0 && z >= 0 && x < d.x && z < d.z && y < d.y)
    }
}

impl Ground for TerrainGround<'_> {
    fn solid(&mut self, p: DVec3) -> bool {
        let (key, x, y, z, inside) = self.voxel(p);
        if y < 0 {
            return true;
        }
        inside && self.terrain.columns[&key].volume.get(x, y, z) != 0
    }

    fn place(&mut self, p: DVec3, m: u8) -> bool {
        let (key, mut x, mut y, mut z, mut inside) = self.voxel(p);
        // (over its column's top: the column grown upwards to hold it, as the oracle's `Granular.set` does (`fitUp`, 16 cells
        // over it by whole blocks); grown before every deposit, a box 70 cm over where it landed, the columns of a blast's grains
        // were generated again a few hundred times, 1.5 ms each)
        let d = self.terrain.columns[&key].volume.dims;
        if !inside && y >= d.y && x >= 0 && z >= 0 && x < d.x && z < d.z {
            self.grown.extend(self.terrain.fit(FitShape::Box { lo: p, hi: p }, true, self.tick));
            (_, x, y, z, inside) = self.voxel(p);
        }
        if y < 0 || !inside {
            return false;
        }
        let col = self.terrain.columns.get_mut(&key).unwrap();
        if col.volume.get(x, y, z) != 0 {
            return false;
        }
        col.volume_mut().set(x, y, z, m);
        self.terrain.mark_written(key);
        true
    }

    fn spawn(&mut self, p: DVec3, ms: Vec<u8>, fell: u8) {
        let n = ms.len() as u32;
        self.granular.spawn_cells(p, DVec3::ZERO, self.tick, ms[0], n, 0, ms, fell);
    }
}

/// What a deposit did: cells laid, lost, and the columns grown for it (for the transactions).
#[derive(Default)]
pub struct Laid {
    pub laid: u64,
    pub lost: u64,
    pub grown: Vec<GrownColumn>,
}

/// A grain landed on the terrain laid as matter (`granular.ts:deposit`), a column grown upwards for a cell laid over its top (`fitUp`).
pub fn deposit(terrain: &mut TerrainStream, granular: &mut Granular, dep: GrainDeposit, tick: u64, out: &mut Laid) {
    let p = dep.world_pos;
    let ms = if dep.matters.is_empty() { vec![dep.material; dep.count as usize] } else { dep.matters };
    let mut ground = TerrainGround { terrain, granular, tick, grown: Vec::new() };
    let (laid, lost) = deposit_on(&mut ground, p, &ms, dep.fell);
    out.grown.append(&mut ground.grown);
    out.laid += laid;
    out.lost += lost;
}

/// Where a lump with nowhere to lie looks for room (`SPILL_R`, `SPILL_D`): 26 directions, level ones first, then upwards, then
/// downwards, at these distances (cells).
const SPILL_R: [f64; 14] = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0];

fn spill_dirs() -> Vec<[f64; 3]> {
    let mut d = Vec::with_capacity(26);
    for rank in [0.0, 1.0, -1.0] {
        for dz in -1..=1 {
            for dx in -1..=1 {
                if dx != 0 || dz != 0 || rank != 0.0 {
                    d.push([dx as f64, rank, dz as f64]);
                }
            }
        }
    }
    d
}

/// The heap of a grain of the cells `ms` landed at `p` (`granular.ts:deposit`), on any [`Ground`]: risen out of matter that piled
/// around it in flight to the first level where a column of its heap is free with matter under it; a compact heap over the 5 × 5
/// columns around, each column's landing cell its first free cell with matter under it within 8 cells (100 after a fall), each cell
/// to the lowest of them, the nearest on a tie, 6 cm over where it landed at most. What it does not hold: falls on beside a void (6
/// times at most); with no void and nothing laid, from the nearest free place around; else a new heap 6 cm higher (3 times); then
/// lost. Returns the cells laid and lost.
pub fn deposit_on(ground: &mut dyn Ground, p: DVec3, ms: &[u8], fell: u8) -> (u64, u64) {
    deposit_from(ground, p, ms, fell, 0)
}

fn deposit_from(ground: &mut dyn Ground, p: DVec3, ms: &[u8], fell: u8, depth: u32) -> (u64, u64) {
    let n = ms.len();
    if n == 0 {
        return (0, 0);
    }
    let (bx, bz) = (p.x, p.z);
    let mut by = p.y;
    let open = |ground: &mut dyn Ground, y: f64| {
        for z in -2..=2 {
            for x in -2..=2 {
                let (qx, qz) = (bx + x as f64 * 0.01, bz + z as f64 * 0.01);
                if !ground.solid(DVec3::new(qx, y, qz)) && ground.solid(DVec3::new(qx, y - 0.01, qz)) {
                    return true;
                }
            }
        }
        false
    };
    let mut up = 0;
    while up < 64 && ground.solid(DVec3::new(bx, by, bz)) && !open(ground, by) {
        by += 0.01;
        up += 1;
    }
    let foot = heap_foot();
    let reach = if fell >= 1 { 100 } else { 8 };
    let mut land = [f64::NAN; 25];
    let mut fall: Option<usize> = None;
    for (i, &(ox, oz)) in foot.iter().enumerate() {
        let mut q = DVec3::new(bx + ox as f64 * 0.01, by, bz + oz as f64 * 0.01);
        if ground.solid(q) {
            continue;
        }
        let mut under = false;
        for _ in 0..reach {
            if ground.solid(DVec3::new(q.x, q.y - 0.01, q.z)) {
                under = true;
                break;
            }
            q.y -= 0.01;
        }
        under = under || ground.solid(DVec3::new(q.x, q.y - 0.01, q.z));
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
            if land[i] == land[i] && best.is_none_or(|b| land[i] < land[b] - 0.005) {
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
            if ground.place(DVec3::new(x, y, z), ms[n - left]) {
                left -= 1;
            }
            let upp = DVec3::new(x, y + 0.01, z);
            land[i] = if upp.y > by + 0.055 || ground.solid(upp) { f64::NAN } else { upp.y };
        }
    }
    let laid = (n - left) as u64;
    if left == 0 {
        return (laid, 0);
    }
    let rest = &ms[n - left..];
    if let (Some(f), true) = (fall, fell < 6) {
        // (beside a void: the rest falls on from there)
        let (ox, oz) = foot[f];
        ground.spawn(DVec3::new(bx + ox as f64 * 0.01, by, bz + oz as f64 * 0.01), rest.to_vec(), fell + 1);
        return (laid, 0);
    }
    if fall.is_none() && (left == n || depth >= 3) && fell < 6 {
        // (nothing laid and no void beside it, or stacked three times for nothing: the nearest free place around)
        for r in SPILL_R {
            let r = r * 0.01;
            for d in spill_dirs() {
                let q = DVec3::new(bx + d[0] * r, by + d[1] * r, bz + d[2] * r);
                if ground.solid(q) {
                    continue;
                }
                ground.spawn(q, rest.to_vec(), fell + 1);
                return (laid, 0);
            }
        }
    }
    if depth < 3 {
        // (a heap full: the rest as a new heap on top of it)
        let (l, lost) = deposit_from(ground, DVec3::new(bx, by + 0.06, bz), rest, fell, depth + 1);
        return (laid + l, lost);
    }
    (laid, left as u64)
}
