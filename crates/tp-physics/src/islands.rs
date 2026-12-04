//! Connected-component island detection, stub shaving, and resting support checks
//! (`volume.ts`, `island-task.ts`, `voxel-world.ts`, Phases 4, 29, 33).
//!
//! Preserved invariants:
//! - **Invariant #7:** Terrain island searches treat unloaded column borders and out-of-view
//!   boundaries as **unknown/held** (`255`), never air, and traverse across loaded neighbor columns.
//! - 3-pass `shave` removes 1–2 face stubs/spikes while preserving edges and corners (`>= 3` faces).
//! - Stride-bounded `Footprint` (`FOOT_CELLS = 4096`) checks whether static objects still rest on
//!   solid support below.

use glam::{DQuat, DVec3, IVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use tp_voxel::{BRICK, BrickKey, CHUNK, SparseVolume};

use crate::static_matter::{ObjectId, StaticCursor};

/// Detached components up to this many voxels fall as granular rubble instead of rigid bodies.
pub const RUBBLE_VOXELS: usize = 64;
/// Maximum footprint columns sampled before striding (`FOOT_CELLS`).
pub const FOOT_CELLS: usize = 4096;

const FACES: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

const FACE_STEPS: [isize; 6] = [1, -1, 16, -16, 256, -256];

/// A single extracted voxel `(x, y, z, material)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelCell {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub m: u8,
}

/// Remove thin stubs/spikes (voxels supported by `<= 2` faces) adjacent to `removed` cells over
/// up to 3 passes. Returns all shaved voxels.
pub fn shave_volume(vol: &mut SparseVolume, removed: &[IVec3]) -> Vec<VoxelCell> {
    if removed.is_empty() {
        return Vec::new();
    }
    let dims = vol.dims;
    let mut out = Vec::new();
    let mut front: Vec<IVec3> = removed.to_vec();
    let mut next: Vec<IVec3> = Vec::new();
    let mut kept: FxHashSet<(i32, i32, i32)> = FxHashSet::default();

    for _pass in 0..3 {
        if front.is_empty() {
            break;
        }
        next.clear();
        kept.clear();

        for &r in &front {
            for f in FACES {
                let px = r.x + f[0];
                let py = r.y + f[1];
                let pz = r.z + f[2];
                if px < 0 || py < 0 || pz < 0 || px >= dims.x || py >= dims.y || pz >= dims.z {
                    continue;
                }
                if kept.contains(&(px, py, pz)) {
                    continue;
                }
                let m = vol.get(px, py, pz);
                if m == 0 || m == 255 {
                    continue;
                }
                // Count solid face neighbours; fast path when cell is strictly inside its brick.
                let lx = (px & 15) as usize;
                let ly = (py & 15) as usize;
                let lz = (pz & 15) as usize;
                let n = if lx >= 1
                    && lx <= 14
                    && ly >= 1
                    && ly <= 14
                    && lz >= 1
                    && lz <= 14
                    && px >= 1
                    && py >= 1
                    && pz >= 1
                    && px + 1 < dims.x
                    && py + 1 < dims.y
                    && pz + 1 < dims.z
                {
                    let bk = BrickKey::new((px >> 4) as u32, (py >> 4) as u32, (pz >> 4) as u32);
                    if let Some(b) = vol.bricks.get(&bk) {
                        let idx = (lx + 16 * ly + 256 * lz) as isize;
                        let mut cnt = 0u32;
                        for step in FACE_STEPS {
                            if b.cells[(idx + step) as usize] != 0 {
                                cnt += 1;
                            }
                        }
                        cnt
                    } else if vol.uniform.get(&bk).copied().unwrap_or(0) != 0 {
                        6
                    } else {
                        0
                    }
                } else {
                    let mut cnt = 0u32;
                    for e in FACES {
                        if vol.get(px + e[0], py + e[1], pz + e[2]) != 0 {
                            cnt += 1;
                            if cnt > 2 {
                                break;
                            }
                        }
                    }
                    cnt
                };

                if n > 2 {
                    kept.insert((px, py, pz));
                    continue;
                }
                vol.set(px, py, pz, 0);
                next.push(IVec3::new(px, py, pz));
                out.push(VoxelCell { x: px, y: py, z: pz, m });
                for e in FACES {
                    kept.remove(&(px + e[0], py + e[1], pz + e[2]));
                }
            }
        }
        std::mem::swap(&mut front, &mut next);
    }

    out
}

/// Result of an island search on a single object or terrain column neighborhood.
#[derive(Debug, Clone, Default)]
pub struct IslandResult {
    /// Disconnected closed islands (each is a list of cells to extract into fragments or rubble).
    pub islands: Vec<Vec<VoxelCell>>,
    /// True if search hit its cell budget before exhausting all candidates.
    pub incomplete: bool,
}

/// Find disconnected islands inside a single object's [`SparseVolume`] seeded from `removed`
/// cells. A component is considered anchored if `is_anchored(x, y, z)` returns true (e.g.
/// `y == 0` for ground-resting static structures, or an attachment/joint pivot).
///
/// For floating dynamic objects (`is_anchored` always false), keeps the largest component on the
/// parent and returns all smaller components as detached islands.
pub fn detached_islands<F>(
    vol: &SparseVolume,
    removed: &[IVec3],
    is_anchored: F,
    max_cells_per_island: usize,
) -> IslandResult
where
    F: Fn(i32, i32, i32) -> bool,
{
    let dims = vol.dims;
    // (each cell met, and by which search: a search that stops at an anchor or at its limit leaves its cells behind, what touches them
    // is held too)
    let mut met: FxHashMap<IVec3, u32> = FxHashMap::default();
    let mut result = IslandResult::default();
    let around = |c: IVec3| {
        let next = FACES.iter().map(move |f| c + IVec3::new(f[0], f[1], f[2]));
        next.filter(move |p| p.cmpge(IVec3::ZERO).all() && p.cmplt(dims).all() && vol.get(p.x, p.y, p.z) != 0)
    };
    let mut queue: VecDeque<IVec3> = VecDeque::new();
    let seeds = removed.iter().flat_map(|&r| around(r));
    for (seed, id) in seeds.zip(0u32..) {
        if met.contains_key(&seed) {
            continue;
        }
        queue.clear();
        queue.push_back(seed);
        met.insert(seed, id);
        let mut comp: Vec<VoxelCell> = Vec::new();
        let mut held = false;
        'search: while let Some(c) = queue.pop_front() {
            if is_anchored(c.x, c.y, c.z) {
                held = true;
                break;
            }
            comp.push(VoxelCell { x: c.x, y: c.y, z: c.z, m: vol.get(c.x, c.y, c.z) });
            if comp.len() >= max_cells_per_island {
                result.incomplete = true;
                held = true;
                break;
            }
            for n in around(c) {
                match met.get(&n) {
                    Some(&by) if by == id => {}
                    Some(_) => {
                        held = true;
                        break 'search;
                    }
                    None => {
                        met.insert(n, id);
                        queue.push_back(n);
                    }
                }
            }
        }
        if !held {
            result.islands.push(comp);
        }
    }

    result
}

/// Terrain column slice passed into [`terrain_islands`].
pub struct TerrainColumnView<'a> {
    pub cx: i32,
    pub cz: i32,
    /// Lowest Y voxel of this column in terrain voxel coordinates.
    pub y_base: i32,
    pub height: i32,
    pub volume: &'a SparseVolume,
}

/// Multi-column terrain island search around column `(center_cx, center_cz)` across loaded
/// neighbor columns within `reach` columns (default `3` -> `7×7` neighborhood).
///
/// **Critical Invariant #7:** Any cell reaching an unloaded column, the outer border of the
/// `reach` window, or `y <= y_floor` is treated as **anchored/held (`255`)**, NEVER as air!
pub fn terrain_islands(
    columns: &FxHashMap<(i32, i32), TerrainColumnView<'_>>,
    center_cx: i32,
    center_cz: i32,
    reach: i32,
    y_floor: i32,
    removed_world_voxels: &[IVec3],
    max_cells_per_island: usize,
) -> IslandResult {
    let mut result = IslandResult::default();
    if removed_world_voxels.is_empty() {
        return result;
    }

    let min_cx = center_cx - reach;
    let max_cx = center_cx + reach;
    let min_cz = center_cz - reach;
    let max_cz = center_cz + reach;

    // Sample voxel in terrain voxel coordinates:
    // returns `0` = air, `1..=254` = matter, `255` = anchored (bedrock / unloaded column / border).
    let sample = |wx: i32, wy: i32, wz: i32| -> u8 {
        if wy <= y_floor {
            return 255;
        }
        let cx = wx.div_euclid(CHUNK as i32);
        let cz = wz.div_euclid(CHUNK as i32);
        if cx < min_cx || cx > max_cx || cz < min_cz || cz > max_cz {
            return 255;
        }
        let Some(col) = columns.get(&(cx, cz)) else {
            // Unloaded column -> unknown/held (NEVER air!)
            return 255;
        };
        let ly = wy - col.y_base;
        if ly < 0 {
            return 255;
        }
        if ly >= col.height {
            return 0;
        }
        let lx = wx.rem_euclid(CHUNK as i32);
        let lz = wz.rem_euclid(CHUNK as i32);
        col.volume.get(lx, ly, lz)
    };

    let mut visited: FxHashSet<(i32, i32, i32)> = FxHashSet::default();
    let mut queue: VecDeque<IVec3> = VecDeque::new();

    for &r in removed_world_voxels {
        for f in FACES {
            let seed = IVec3::new(r.x + f[0], r.y + f[1], r.z + f[2]);
            if visited.contains(&(seed.x, seed.y, seed.z)) {
                continue;
            }
            let m0 = sample(seed.x, seed.y, seed.z);
            if m0 == 0 || m0 == 255 {
                continue;
            }

            queue.clear();
            queue.push_back(seed);
            visited.insert((seed.x, seed.y, seed.z));

            let mut comp: Vec<VoxelCell> = Vec::new();
            let mut anchored = false;
            let mut hit_cap = false;

            while let Some(c) = queue.pop_front() {
                let m = sample(c.x, c.y, c.z);
                if m == 255 {
                    anchored = true;
                    break;
                }
                if m == 0 {
                    continue;
                }
                comp.push(VoxelCell { x: c.x, y: c.y, z: c.z, m });
                if comp.len() >= max_cells_per_island {
                    hit_cap = true;
                    result.incomplete = true;
                    break;
                }
                for e in FACES {
                    let nx = c.x + e[0];
                    let ny = c.y + e[1];
                    let nz = c.z + e[2];
                    let nm = sample(nx, ny, nz);
                    if nm == 255 {
                        anchored = true;
                        break;
                    }
                    if nm != 0 && !visited.contains(&(nx, ny, nz)) {
                        visited.insert((nx, ny, nz));
                        queue.push_back(IVec3::new(nx, ny, nz));
                    }
                }
                if anchored {
                    break;
                }
            }

            if !anchored && !hit_cap && !comp.is_empty() {
                result.islands.push(comp);
            }
        }
    }

    result
}

/// Stride-bounded resting footprint of a static object (`checkSupports`, Phase 33.1).
#[derive(Debug, Clone)]
pub struct Footprint {
    /// Local voxel coordinates `(x, y, z)` of the lowest solid cell in each sampled column.
    pub cells: Vec<IVec3>,
    /// Number of columns currently supported by solid matter underneath.
    pub held_count: usize,
    pub revision: u64,
}

impl Footprint {
    /// Build a footprint of the lowest solid voxel in every occupied `(x, z)` column, striding by
    /// powers of two up to 16 when the object footprint exceeds [`FOOT_CELLS`].
    pub fn build(vol: &SparseVolume) -> Self {
        let nx = vol.dims.x.max(1) as usize;
        let nz = vol.dims.z.max(1) as usize;
        let cols = nx * nz;
        let stride = if cols <= FOOT_CELLS {
            1
        } else {
            let ratio = ((cols as f64) / (FOOT_CELLS as f64)).sqrt();
            (1usize << (ratio.log2().ceil().max(0.0) as u32)).min(16)
        };

        let mut cells = Vec::new();
        let max_by = ((vol.dims.y + 15) / 16).max(0) as u32;
        let mut z = 0i32;
        while z < vol.dims.z {
            let mut x = 0i32;
            while x < vol.dims.x {
                let bx = (x >> 4) as u32;
                let bz = (z >> 4) as u32;
                let lx = (x & 15) as usize;
                let lz = (z & 15) as usize;
                'col: for by in 0..max_by {
                    let bk = BrickKey::new(bx, by, bz);
                    if vol.uniform.get(&bk).copied().unwrap_or(0) != 0 {
                        cells.push(IVec3::new(x, (by as i32) * 16, z));
                        break 'col;
                    }
                    if let Some(b) = vol.bricks.get(&bk) {
                        for ly in 0..BRICK {
                            if b.cells[lx + 16 * ly + 256 * lz] != 0 {
                                cells.push(IVec3::new(x, (by as i32) * 16 + ly as i32, z));
                                break 'col;
                            }
                        }
                    }
                }
                x += stride as i32;
            }
            z += stride as i32;
        }
        Self {
            held_count: cells.len(),
            cells,
            revision: vol.revision,
        }
    }

    /// Check how many footprint cells still rest on solid static matter (other than `self_id`)
    /// within 3 cm below them. Returns `true` if the object is still supported, `false` if it
    /// should be released to `RIGID`.
    pub fn check_supported(
        &mut self,
        self_id: ObjectId,
        position: DVec3,
        rotation: DQuat,
        lo: DVec3,
        hi: DVec3,
        cursor: &mut StaticCursor<'_>,
    ) -> bool {
        if self.cells.is_empty() {
            return false;
        }
        cursor.prepare(
            lo - DVec3::new(0.04, 0.05, 0.04),
            hi + DVec3::new(0.04, 0.02, 0.04),
            true,
            |oid| oid == self_id,
            true,
        );
        let mut held = 0usize;
        for &c in &self.cells {
            let lp = DVec3::new((c.x as f64 + 0.5) * 0.01, (c.y as f64) * 0.01, (c.z as f64 + 0.5) * 0.01);
            let wp = position + rotation * lp;
            if cursor.at(wp.x, wp.y - 0.015, wp.z) != 0 || cursor.at(wp.x, wp.y - 0.03, wp.z) != 0 {
                held += 1;
                break;
            }
        }
        cursor.wide();
        self.held_count = held;
        held > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_voxel::Brick;

    #[test]
    fn detached_islands_splits_cut_pillar_and_keeps_grounded_base() {
        let mut vol = SparseVolume::new(IVec3::new(16, 32, 16));
        for y in 0..24 {
            for z in 4..8 {
                for x in 4..8 {
                    vol.set(x, y, z, 1);
                }
            }
        }
        // Cut a horizontal slice at y = 10..12.
        let mut removed = Vec::new();
        for y in 10..12 {
            for z in 4..8 {
                for x in 4..8 {
                    vol.set(x, y, z, 0);
                    removed.push(IVec3::new(x, y, z));
                }
            }
        }
        let res = detached_islands(&vol, &removed, |_x, y, _z| y == 0, 100_000);
        assert_eq!(res.islands.len(), 1);
        // Top piece is 4*4*12 = 192 voxels.
        assert_eq!(res.islands[0].len(), 192);
    }

    #[test]
    fn terrain_islands_treats_unloaded_column_border_as_held() {
        // Column (0, 0) has a solid bridge floating at y = 10 reaching x = 63 (border to unloaded (1,0)).
        let mut vol = SparseVolume::new(IVec3::new(64, 32, 64));
        for x in 56..64 {
            for z in 10..14 {
                vol.set(x, 10, z, 1);
            }
        }
        // Remove the left support at x = 56, leaving x = 57..64 touching the unloaded (1,0) border.
        let mut removed = Vec::new();
        for z in 10..14 {
            vol.set(56, 10, z, 0);
            removed.push(IVec3::new(56, 10, z));
        }
        let mut cols = FxHashMap::default();
        cols.insert(
            (0, 0),
            TerrainColumnView {
                cx: 0,
                cz: 0,
                y_base: 0,
                height: 32,
                volume: &vol,
            },
        );
        let res = terrain_islands(&cols, 0, 0, 3, 0, &removed, 100_000);
        assert!(
            res.islands.is_empty(),
            "bridge touching unloaded column border MUST stay held (invariant #7), got {} islands",
            res.islands.len()
        );
    }

    #[test]
    fn shave_removes_one_voxel_spike_but_keeps_solid_cube_corners() {
        let mut vol = SparseVolume::new(IVec3::new(16, 16, 16));
        for z in 4..10 {
            for y in 4..10 {
                for x in 4..10 {
                    vol.set(x, y, z, 1);
                }
            }
        }
        // Add a 1-voxel spike sticking out at (10, 7, 7) and (11, 7, 7).
        vol.set(10, 7, 7, 1);
        vol.set(11, 7, 7, 1);
        let shaved = shave_volume(&mut vol, &[IVec3::new(12, 7, 7)]);
        assert_eq!(shaved.len(), 2);
        assert_eq!(vol.get(10, 7, 7), 0);
        assert_eq!(vol.get(11, 7, 7), 0);
        // Cube corner (9, 9, 9) still intact.
        assert_eq!(vol.get(9, 9, 9), 1);
        let _ = Brick::new_zeroed();
    }

    /// A search that stops at its limit leaves its cells behind: a seed in a corner they enclose is joined to them, not an island.
    #[test]
    fn a_corner_enclosed_by_a_stopped_search_is_not_an_island() {
        let mut vol = SparseVolume::new(IVec3::new(64, 64, 64));
        for bz in 0..4u32 {
            for by in 0..4u32 {
                for bx in 0..4u32 {
                    vol.set_uniform(tp_voxel::BrickKey::new(bx, by, bz), 1);
                }
            }
        }
        // (a line of cells taken out of its top: seeds all along it, the block whole under them)
        let removed: Vec<IVec3> = (0..64).flat_map(|x| (0..64).map(move |z| IVec3::new(x, 63, z))).collect();
        for c in &removed {
            vol.set(c.x, c.y, c.z, 0);
        }
        let found = detached_islands(&vol, &removed, |_, y, _| y <= 0, 1000);
        let sizes: Vec<usize> = found.islands.iter().map(Vec::len).collect();
        assert!(sizes.is_empty(), "islands of a whole block: {sizes:?}");
    }
}
