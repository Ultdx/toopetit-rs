//! Terrain cut off by an edit falls (the oracle's `terrainIslands`, `volume.ts`, and `detachClosed`, `voxel-world.ts`): after a
//! dig, a shot or a crater, the matter beside what was taken is searched for what still holds to the ground; a piece that does not
//! (an overhang cut off, a slab of snow-covered ground dug under) is taken out of its columns and falls.
//!
//! Held (`terrain.ts`'s island view): a cell in its column's solid run from the bottom, under a column's base, in an unloaded column
//! or beyond `ISLAND_REACH` columns of the edit (invariant 7: never air). The oracle's search goes by bricks and parts of bricks;
//! this one by cells, bounded by `ISLAND_MOST` (a search that reaches it counts as held).

use glam::IVec3;
use rustc_hash::FxHashMap;
use tp_voxel::{BrickKey, SparseVolume};

use crate::terrain_stream::TerrainStream;

/// Columns around the edit's own that a search may cross (`islandView(o, 3)`: 7 × 7 columns).
pub const ISLAND_REACH: i32 = 3;
/// The cells of a search at most before it counts as held.
pub const ISLAND_MOST: usize = 262_144;

const FACES: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// The terrain as a search reads it, in voxels of the terrain's frame (from its origin, as the generator's).
pub trait IslandGround {
    /// The matter at `p`, `None` where it is held whatever it holds (an unloaded column, beyond the reach, under a column's base).
    fn at(&mut self, p: IVec3) -> Option<u8>;
    /// Whether `p` is in its column's solid run from the bottom (held).
    fn in_run(&mut self, p: IVec3) -> bool;
}

/// The cells of the pieces that no longer hold to the ground, around the cells `removed` (taken by an edit; its faces' neighbours
/// with matter are the searches' seeds). A search that meets a held cell, a cell of another search or `most` cells is held; a cell
/// met by an earlier search is never searched again.
pub fn find_islands(ground: &mut dyn IslandGround, removed: &[IVec3], most: usize) -> Vec<Vec<(IVec3, u8)>> {
    // (which search met each cell)
    let mut owner: FxHashMap<IVec3, u32> = FxHashMap::default();
    let mut islands = Vec::new();
    let mut next = 0u32;
    let mut queue: Vec<IVec3> = Vec::new();
    // (what was taken, as bits over its box: a crater's hundreds of thousands of cells, its inner neighbours passed over at once)
    let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
    for &r in removed {
        lo = lo.min(r);
        hi = hi.max(r);
    }
    let span = (hi - lo + IVec3::ONE).max(IVec3::ZERO);
    let mut taken = vec![0u64; ((span.x as usize * span.y as usize * span.z as usize) + 63) / 64];
    let bit = |p: IVec3| -> Option<usize> {
        let q = p - lo;
        (q.cmpge(IVec3::ZERO).all() && q.cmplt(span).all())
            .then(|| q.x as usize + span.x as usize * (q.y as usize + span.y as usize * q.z as usize))
    };
    for &r in removed {
        if let Some(i) = bit(r) {
            taken[i >> 6] |= 1 << (i & 63);
        }
    }
    for &r in removed {
        for f in FACES {
            let seed = r + f;
            if bit(seed).is_some_and(|i| taken[i >> 6] >> (i & 63) & 1 != 0) || owner.contains_key(&seed) {
                continue;
            }
            let Some(m) = ground.at(seed) else { continue };
            if m == 0 || ground.in_run(seed) {
                continue;
            }
            let id = next;
            next += 1;
            owner.insert(seed, id);
            queue.clear();
            queue.push(seed);
            let mut cells: Vec<(IVec3, u8)> = vec![(seed, m)];
            let mut held = false;
            'search: while let Some(c) = queue.pop() {
                for e in FACES {
                    let n = c + e;
                    if let Some(&o) = owner.get(&n) {
                        if o != id {
                            // (another search's cell: held with it, an island being closed whole)
                            held = true;
                            break 'search;
                        }
                        continue;
                    }
                    let Some(nm) = ground.at(n) else {
                        held = true;
                        break 'search;
                    };
                    if nm == 0 {
                        continue;
                    }
                    if ground.in_run(n) {
                        held = true;
                        break 'search;
                    }
                    owner.insert(n, id);
                    cells.push((n, nm));
                    queue.push(n);
                    if cells.len() > most {
                        held = true;
                        break 'search;
                    }
                }
            }
            if !held {
                islands.push(cells);
            }
        }
    }
    islands
}

/// The loaded columns as a search's ground, around column `centre` (`reach` columns).
pub struct ColumnsGround<'a> {
    pub terrain: &'a TerrainStream,
    pub centre: (i32, i32),
    pub reach: i32,
    /// Each voxel column's solid run from the bottom (voxels over the column's base), read once; and each brick column's uniform
    /// layers of matter from the bottom.
    runs: FxHashMap<(i32, i32), i32>,
    bases: FxHashMap<(i32, i32), i32>,
}

impl<'a> ColumnsGround<'a> {
    pub fn new(terrain: &'a TerrainStream, centre: (i32, i32), reach: i32) -> Self {
        Self { terrain, centre, reach, runs: FxHashMap::default(), bases: FxHashMap::default() }
    }
}

/// The uniform layers of matter from the bottom of brick column `(bx, bz)` of `v`.
pub fn uniform_base(v: &SparseVolume, bx: u32, bz: u32) -> i32 {
    let layers = (v.dims.y + 15) >> 4;
    (0..layers).find(|&by| v.uniform_at(BrickKey::new(bx, by as u32, bz)) == 0).unwrap_or(layers)
}

/// The height of the solid run from the bottom of voxel column `(x, z)` of `v`, its brick column's uniform base `base` (layers)
/// passed whole: then its cells up to its first air.
pub fn solid_run(v: &SparseVolume, x: i32, z: i32, base: i32) -> i32 {
    let mut y = base * 16;
    while y < v.dims.y {
        if v.get(x, y, z) == 0 {
            return y;
        }
        y += 1;
    }
    v.dims.y
}

impl IslandGround for ColumnsGround<'_> {
    fn at(&mut self, p: IVec3) -> Option<u8> {
        let side = crate::terrain_stream::COL_SIDE;
        let (cx, cz) = (p.x.div_euclid(side), p.z.div_euclid(side));
        if (cx - self.centre.0).abs() > self.reach || (cz - self.centre.1).abs() > self.reach {
            return None;
        }
        let col = self.terrain.columns.get(&(cx, cz))?;
        let ly = p.y - col.y_min_cm;
        if ly < 0 {
            return None;
        }
        if ly >= col.volume.dims.y {
            return Some(0);
        }
        Some(col.volume.get(p.x - cx * side, ly, p.z - cz * side))
    }

    fn in_run(&mut self, p: IVec3) -> bool {
        let side = crate::terrain_stream::COL_SIDE;
        let (cx, cz) = (p.x.div_euclid(side), p.z.div_euclid(side));
        let Some(col) = self.terrain.columns.get(&(cx, cz)) else { return true };
        let (lx, lz) = (p.x - cx * side, p.z - cz * side);
        let run = match self.runs.get(&(p.x, p.z)) {
            Some(&r) => r,
            None => {
                let base = *self
                    .bases
                    .entry((p.x >> 4, p.z >> 4))
                    .or_insert_with(|| uniform_base(&col.volume, (lx >> 4) as u32, (lz >> 4) as u32));
                let r = solid_run(&col.volume, lx, lz, base);
                self.runs.insert((p.x, p.z), r);
                r
            }
        };
        p.y - col.y_min_cm < run
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of cells over a floor at y < 0 (held), as a search's ground.
    struct Grid(FxHashMap<IVec3, u8>);

    impl IslandGround for Grid {
        fn at(&mut self, p: IVec3) -> Option<u8> {
            if p.y < 0 { None } else { Some(self.0.get(&p).copied().unwrap_or(0)) }
        }
        fn in_run(&mut self, p: IVec3) -> bool {
            // (the run: the cells from y = 0 up, unbroken)
            (0..=p.y).all(|y| self.0.contains_key(&IVec3::new(p.x, y, p.z)))
        }
    }

    /// An overhang cut from the wall that held it falls; one still joined by a cell does not; a pillar from the floor does not.
    #[test]
    fn an_overhang_cut_off_is_an_island_and_one_still_joined_is_not() {
        let mut g = Grid(FxHashMap::default());
        // (a wall at x = 0, 0..10 high, and a ledge from it at y = 8, x = 1..6)
        for y in 0..10 {
            g.0.insert(IVec3::new(0, y, 0), 3);
        }
        for x in 1..6 {
            g.0.insert(IVec3::new(x, 8, 0), 3);
        }
        // (the ledge's first cell taken: the rest of it hangs on nothing)
        g.0.remove(&IVec3::new(1, 8, 0));
        let islands = find_islands(&mut g, &[IVec3::new(1, 8, 0)], 1000);
        assert_eq!(islands.len(), 1);
        assert_eq!(islands[0].len(), 4);
        // (a ledge still joined: no island)
        let mut g2 = Grid(FxHashMap::default());
        for y in 0..10 {
            g2.0.insert(IVec3::new(0, y, 0), 3);
        }
        for x in 1..6 {
            g2.0.insert(IVec3::new(x, 8, 0), 3);
        }
        g2.0.remove(&IVec3::new(3, 8, 0));
        let islands = find_islands(&mut g2, &[IVec3::new(3, 8, 0)], 1000);
        assert_eq!(islands.len(), 1, "the far part (x 4..5) falls, the near part (x 1..2) holds to the wall");
        assert_eq!(islands[0].len(), 2);
        // (a search past its bound counts as held)
        let islands = find_islands(&mut g2, &[IVec3::new(3, 8, 0)], 1);
        assert!(islands.is_empty());
    }
}

impl crate::world::VoxelWorld {
    /// The terrain cut off by the edits since the last step, detached (`splitDisconnected` on the terrain's columns, then
    /// `detachClosed`): searched around the cells they took (`terrain_taken`), within `ISLAND_REACH` columns of their box.
    pub(crate) fn terrain_islands(&mut self) {
        if self.terrain_taken.is_empty() {
            return;
        }
        let taken = std::mem::take(&mut self.terrain_taken);
        let t0 = web_time::Instant::now();
        let side = crate::terrain_stream::COL_SIDE;
        let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        for &c in &taken {
            lo = lo.min(c);
            hi = hi.max(c);
        }
        let mid = (lo + hi) / 2;
        let centre = (mid.x.div_euclid(side), mid.z.div_euclid(side));
        let reach = ISLAND_REACH + ((hi.x - lo.x).max(hi.z - lo.z) / 2 + side - 1) / side;
        let islands = {
            let mut ground = ColumnsGround::new(&self.terrain, centre, reach);
            find_islands(&mut ground, &taken, ISLAND_MOST)
        };
        self.stats.islands += islands.len() as u64;
        for (i, cells) in islands.into_iter().enumerate() {
            self.detach_terrain(i, cells);
        }
        self.stats.islands_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    /// An island of the terrain taken out of its columns and dropped (`detachClosed`, `flushFragments`): its granular cells as
    /// grains (`granular.scatter`: clumps of `MAX_CLUMP` at most), the rest as rubble when small (`RUBBLE_VOXELS`), else a body.
    /// Not ported: soil's and grass's clods (a body here), decor's particles, the fragment budget.
    fn detach_terrain(&mut self, index: usize, cells: Vec<(IVec3, u8)>) {
        use glam::DVec3;
        let side = crate::terrain_stream::COL_SIDE;
        let origin = self.terrain.origin;
        let world_of = |p: IVec3| origin + p.as_dvec3() * tp_voxel::VOXEL;
        let mut parent = None;
        let mut touched: Vec<(i32, i32)> = Vec::new();
        let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        for &(p, _) in &cells {
            lo = lo.min(p);
            hi = hi.max(p);
            let key = (p.x.div_euclid(side), p.z.div_euclid(side));
            if let Some(col) = self.terrain.columns.get_mut(&key) {
                let ly = p.y - col.y_min_cm;
                col.volume_mut().set(p.x - key.0 * side, ly, p.z - key.1 * side, 0);
                parent.get_or_insert(col.id);
                if !touched.contains(&key) {
                    touched.push(key);
                }
            }
        }
        for key in touched {
            self.terrain.mark_written(key);
        }
        let Some(parent) = parent else { return };
        // (the water reads its ground there again; what rests on it is checked)
        let (wlo, whi) = (world_of(lo), world_of(hi + IVec3::ONE));
        self.note_water_edit((wlo + whi) * 0.5, ((whi - wlo) * 0.5).max_element() + 0.1);
        self.support_regions
            .push(crate::supports::SupportRegion { support: crate::supports::RestsOn::Terrain, lo: wlo, hi: whi });

        let (grains, rest): (Vec<(IVec3, u8)>, Vec<(IVec3, u8)>) =
            cells.into_iter().partition(|&(_, m)| self.granular.table.is_granular(m));
        let tick = self.tick;
        for clump in grains.chunks(tp_physics::MAX_CLUMP as usize) {
            if self.granular.grains.len() >= tp_physics::MAX_GRAINS {
                break;
            }
            let mid = clump.iter().map(|&(p, _)| p.as_dvec3() + DVec3::splat(0.5)).sum::<DVec3>() / clump.len() as f64;
            let ms: Vec<u8> = clump.iter().map(|&(_, m)| m).collect();
            self.granular.spawn_cells(origin + mid * tp_voxel::VOXEL, DVec3::ZERO, tick, ms[0], ms.len() as u32, 0, ms, 0);
        }
        if rest.is_empty() {
            return;
        }
        if rest.len() <= crate::world::RUBBLE_VOXELS {
            // (a grain a matter, laid where it lands)
            let mut by: Vec<(u8, DVec3, u32)> = Vec::new();
            for &(p, m) in &rest {
                let at = p.as_dvec3() + DVec3::splat(0.5);
                match by.iter_mut().find(|b| b.0 == m) {
                    Some(b) => {
                        b.1 += at;
                        b.2 += 1;
                    }
                    None => by.push((m, at, 1)),
                }
            }
            for (m, sum, n) in by {
                if self.granular.grains.len() + 1 < tp_physics::MAX_GRAINS {
                    self.granular.spawn_grain(origin + sum / n as f64 * tp_voxel::VOXEL, DVec3::ZERO, tick, m, n, 0);
                }
            }
            return;
        }
        let (mut rlo, mut rhi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        for &(p, _) in &rest {
            rlo = rlo.min(p);
            rhi = rhi.max(p);
        }
        let mut vol = SparseVolume::new(rhi - rlo + IVec3::ONE);
        for &(p, m) in &rest {
            let q = p - rlo;
            vol.set(q.x, q.y, q.z, m);
        }
        let name = format!("terrain_island_{tick}_{index}");
        self.add_fragment(parent, name, vol, world_of(rlo), glam::DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO);
    }
}
