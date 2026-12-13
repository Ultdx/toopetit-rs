//! Deterministic terrain chunk & brick-tree scatter job (`chunk/terrain.ts` `ChunkJob` parity).
//!
//! Handles surface placement (`place_on_surface`), `replace` carve hulls (`carve_ranges`),
//! column heightfield runs (`column_runs`), deterministic per-column and `around` scatter rules,
//! Phase 41.4 projected coverage reduction (`make_projection`, `project_cover`, `cover_scale`),
//! Phase 42.6 fine-level designs (`fine`), and brick-tree node structure/stamping.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::procedural::ReliefParts;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use tp_math::{
    DQuat, DVec3, IVec3, Mulberry32, first_random, hypot2, instance_threshold, js_cos, js_sin,
    yaw_dquat,
};
use tp_voxel::{
    BRICK_CELLS, BrickKey, GeneratedNode, NodeContent, Palette, SparseVolume, THIN_LEVEL,
    ThinMode, VOXEL, VoxelGenerator, halve_brick, halve_grid, thin_at,
};

use crate::craters::{ACROSS, Craters, INSIDE, OUTSIDE};
use crate::error::SceneError;
use crate::format::{LedgeSpec, PlaceMode, Prefab, ScatterRule, ScatteredModels, TerrainSpec};
use crate::procedural::{
    GeneratorContext, SharedSnow, TerrainGenerator, TerrainParams, create_generator,
    generator_default_size,
};

pub use tp_math::{instance_threshold as scatter_instance_threshold, segment_to_square, segment_within};

pub const CHUNK_SIZE: i32 = 64;
pub const CHUNK_METRES: f64 = CHUNK_SIZE as f64 * VOXEL;
pub const STAMP_MOST: u32 = 10;

/// The most regions a cache holds (whole, or of the coarse levels' rules).
const REGIONS_MOST: usize = 32_768;

/// A cache of regions over its size kept to half of it, the nearest to region (cx, cz): before (Session 39), cleared whole, every region
/// the batches still read was placed again.
fn trim_regions<K: Copy + Eq + std::hash::Hash>(map: &mut FxHashMap<K, Box<CachedRegion>>, at: impl Fn(&K) -> (i32, i32), cx: i32, cz: i32) {
    let mut far: Vec<(i64, K)> = map
        .keys()
        .map(|k| {
            let (x, z) = at(k);
            let (dx, dz) = ((x - cx) as i64, (z - cz) as i64);
            (dx * dx + dz * dz, *k)
        })
        .collect();
    let keep = REGIONS_MOST / 2;
    if far.len() <= keep {
        return;
    }
    far.select_nth_unstable_by_key(keep, |e| e.0);
    let gone: Vec<Box<CachedRegion>> = far[keep..].iter().filter_map(|(_, k)| map.remove(k)).collect();
    // (dropped on the background threads: 16 000 regions and their instances' names freed in the frame took 25 to 60 ms of it)
    #[cfg(not(target_arch = "wasm32"))]
    crate::background::spawn(move || drop(gone));
    #[cfg(target_arch = "wasm32")]
    drop(gone);
}

/// The key of the coarse regions that a level of least dimension `min_dim` reads: the least dimension of the rules it reads (those whose
/// largest reaches it), the same for every level that reads the same rules (Session 39: levels 4 to 7 kept a copy each of the same
/// trees' regions, and the cache of 32 768 was cleared every few batches in a wide view).
fn lod_key(max_dims: &[i32], min_dim: i32) -> i32 {
    max_dims.iter().copied().filter(|&d| d >= min_dim).min().unwrap_or(min_dim)
}

/// What one design of a rule of trees shows ([`TerrainChunkJob::tree_traits`]).
#[derive(Clone, Debug)]
pub struct TreeTraits {
    /// Its crown's palette entry.
    pub crown: u8,
    /// A conifer's: needles in its fronds.
    pub needles: bool,
    /// Its crown seen from above: the ground it covers (m²), its mean bottom and top, its widest (voxels).
    pub profile: [f64; 4],
    /// Its box (voxels).
    pub dims: [i32; 3],
}

/// A rule of trees as the far canopy draws it ([`TerrainChunkJob::canopy_rules`]).
#[derive(Clone, Debug)]
pub struct CanopyRule {
    pub rule_index: usize,
    /// Its crowns over a square metre of ground: its density (the scene's scale in) times its crown's footprint (m²).
    pub cover: f64,
    /// Its lowest and highest base, voxels over the terrain's origin (its `above` and `below`).
    pub base: [f64; 2],
    /// How deep its instances sink (voxels).
    pub sink: f64,
    /// Its crown's mean bottom and top over its base (voxels).
    pub crown: [f64; 2],
    /// Its crown's widest (voxels).
    pub width: f64,
    /// The zone it grows in (`false`) or keeps out of (`true`).
    pub zone: Option<(usize, bool)>,
    /// Its crown's palette entry.
    pub entry: u8,
    /// Its largest dimension (voxels).
    pub max_dim: i32,
}
pub const MAX_COLUMN: i32 = 16384 - CHUNK_SIZE;
pub const SCATTER_THIN: u32 = 7;
pub const SCATTER_COVER: u32 = 3;
pub const SCATTER_COVER_LEAST: u32 = 1;
pub const SCATTER_COVER_CELLS: u32 = 2;
pub const SCATTER_COVER_CORE: f64 = 0.5;
pub const SCATTER_MEMORY: f64 = 256.0;
pub const NEAR_LEVEL: u32 = 3;

const POINT_BASE: i32 = 65536;
const CHILD_BASE: i32 = 1 << 20;
const CHILD_REACH: f64 = 8.0;

#[inline]
fn mix_step(h: u32, x: i32) -> u32 {
    (h ^ (x as u32)).wrapping_mul(0x85eb_ca6b) ^ (h >> 13)
}

#[inline]
pub fn scatter_mix(values: &[i32]) -> u32 {
    let mut h = 0x9e37_79b9u32;
    for &x in values {
        h = mix_step(h, x);
    }
    h
}

#[inline]
pub fn cover_chance(ox: u8, oy: u8, oz: u8) -> u8 {
    ((2 * oy as u32 + ox as u32 + oz as u32 + 2) >> 2) as u8
}

/// Mask of light (`density < 100`) or bending materials kept by projected coverage reduction.
pub fn cover_entries(palette: &Palette) -> [u8; 256] {
    let mut out = [0u8; 256];
    for m in 1..palette.len().min(256) {
        if let Some(mat) = palette.material(m as u8) {
            if mat.density < 100.0 || mat.bends == Some(true) {
                out[m] = 1;
            }
        }
    }
    out
}

/// Pack per-cell coverage (`4096` bytes, 0..=15 sixteenths, 0 = whole) into `256` bytes (`2³` blocks).
pub fn cover_of_node(cells: &[u8; BRICK_CELLS], nib: &[u8; BRICK_CELLS]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for b in 0..512usize {
        let x = (b & 7) * 2;
        let y = ((b >> 3) & 7) * 2;
        let z = (b >> 6) * 2;
        let mut sum = 0u32;
        let mut n = 0u32;
        for o in 0..8usize {
            let i = x + (o & 1) + 16 * (y + ((o >> 1) & 1)) + 256 * (z + (o >> 2));
            if cells[i] == 0 {
                continue;
            }
            sum += if nib[i] != 0 { nib[i] as u32 } else { 16 };
            n += 1;
        }
        if n == 0 {
            continue;
        }
        let q = (2 * sum + n) / (2 * n);
        if q < 16 {
            out[b >> 1] |= (q.max(1) as u8) << (4 * (b & 1));
        }
    }
    out
}

/// Quantize a reduced grid's per-cell coverage (`0..=255`) into 4-bit nibbles (2 cells per byte).
pub fn cover_nibbles(cells: &[u8], coverage: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (cells.len() + 1) >> 1];
    for i in 0..cells.len() {
        if cells[i] == 0 {
            continue;
        }
        let q = ((coverage[i] as f64 * 16.0) / 255.0).round() as u32;
        if q < 16 {
            out[i >> 1] |= (q.max(1) as u8) << (4 * (i & 1));
        }
    }
    out
}

/// Stand an object on a surface by sampling center and corners (`placeOnSurface` parity).
pub fn place_on_surface<F>(
    dims: [i32; 3],
    position: &mut [f64; 3],
    rotation: DQuat,
    mut height_at: F,
    mode: PlaceMode,
    sink: f64,
) -> bool
where
    F: FnMut(f64, f64) -> Option<f64>,
{
    let sx = dims[0] as f64 * VOXEL;
    let sz = dims[2] as f64 * VOXEL;
    let pts: &[[f64; 2]] = match mode {
        PlaceMode::Centre => &[[0.5, 0.5]],
        PlaceMode::Highest | PlaceMode::Lowest => {
            &[[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        }
    };
    let mut found = false;
    let mut best = match mode {
        PlaceMode::Lowest => f64::INFINITY,
        PlaceMode::Highest | PlaceMode::Centre => f64::NEG_INFINITY,
    };
    for &[u, v] in pts {
        let w = rotation * DVec3::new(u * sx, 0.0, v * sz);
        let px = position[0] + w.x;
        let pz = position[2] + w.z;
        if let Some(h) = height_at(px, pz) {
            found = true;
            match mode {
                PlaceMode::Lowest => {
                    if h < best {
                        best = h;
                    }
                }
                PlaceMode::Highest | PlaceMode::Centre => {
                    if h > best {
                        best = h;
                    }
                }
            }
        }
    }
    if !found {
        return false;
    }
    position[1] = best - sink;
    true
}

/// An object placed with `replace` on terrain: its pose, dims, world AABB, and vertical hull.
#[derive(Debug, Clone)]
pub struct Carve {
    pub position: [f64; 3],
    pub rotation: DQuat,
    pub dims: [i32; 3],
    pub box_min: [f64; 3],
    pub box_max: [f64; 3],
    pub lo: Vec<i16>,
    pub hi: Vec<i16>,
}

/// Cleared `[lo, hi)` cell ranges per voxel column inside a block.
#[derive(Debug, Clone)]
pub struct CarveRanges {
    pub lo: Vec<i32>,
    pub hi: Vec<i32>,
}

/// Result of [`TerrainChunkJob::deeper`] (`ChunkJob.deeper`, session 47): new base and total height of the
/// deepened column, the newly generated lower brick layers over `[base, old_y_base)`, and the crater count known
/// when those layers were generated.
pub struct DeeperColumn {
    pub base: i32,
    pub height: i32,
    pub volume: SparseVolume,
    pub craters: usize,
}

/// A generator without the matter of the `replace` placements (`carved`: ranges from [`carve_ranges`], `nx` voxel columns a row).
pub struct Carved<'a, G: VoxelGenerator> {
    pub inner: &'a G,
    pub ranges: CarveRanges,
    pub nx: i32,
}

impl<G: VoxelGenerator> VoxelGenerator for Carved<'_, G> {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let i = (x + self.nx * z) as usize;
        if y >= self.ranges.lo[i] && y < self.ranges.hi[i] { 0 } else { self.inner.at(x, y, z) }
    }

    /// A brick crossed by a cleared range is mixed; the others are the inner generator's.
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        for z in lo.z..hi.z {
            for x in lo.x..hi.x {
                let i = (x + self.nx * z) as usize;
                if self.ranges.lo[i] < hi.y && self.ranges.hi[i] > lo.y {
                    return -1;
                }
            }
        }
        self.inner.classify(lo, hi)
    }

    /// The inner generator's cells, then those in a cleared range emptied.
    fn fill(&self, lo: IVec3, hi: IVec3, cells: &mut [u8; tp_voxel::BRICK_CELLS]) -> u32 {
        let mut n = self.inner.fill(lo, hi, cells);
        for z in lo.z..hi.z {
            for x in lo.x..hi.x {
                let i = (x + self.nx * z) as usize;
                let (a, b) = (self.ranges.lo[i].max(lo.y), self.ranges.hi[i].min(hi.y));
                for y in a..b {
                    let c = ((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize;
                    if cells[c] != 0 {
                        cells[c] = 0;
                        n -= 1;
                    }
                }
            }
        }
        n
    }
}

/// A generator with terrain craters carved out (`terrain.ts:cratered`, phase 14).
pub struct Cratered<'a, G: VoxelGenerator> {
    pub inner: &'a G,
    pub craters: &'a Craters,
    pub origin: [i32; 3],
    pub scale: i32,
}

impl<G: VoxelGenerator> VoxelGenerator for Cratered<'_, G> {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let m = self.inner.at(x, y, z);
        if m == 0 || self.craters.is_empty() {
            return m;
        }
        let o = self.origin;
        let s = self.scale;
        let bx = x & !15;
        let by = y & !15;
        let bz = z & !15;
        let mut list = Vec::new();
        self.craters.touch(
            [(o[0] + bx * s) as f64, (o[1] + by * s) as f64, (o[2] + bz * s) as f64],
            [(o[0] + (bx + 16) * s) as f64, (o[1] + (by + 16) * s) as f64, (o[2] + (bz + 16) * s) as f64],
            Some(&mut list),
            0,
        );
        if !list.is_empty()
            && self.craters.carved(o[0] + x * s, o[1] + y * s, o[2] + z * s, s, Some(m), &list)
        {
            0
        } else {
            m
        }
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let k = self.inner.classify(lo, hi);
        if k == 0 || self.craters.is_empty() {
            return k;
        }
        let o = self.origin;
        let s = self.scale;
        let t = self.craters.touch(
            [(o[0] + lo.x * s) as f64, (o[1] + lo.y * s) as f64, (o[2] + lo.z * s) as f64],
            [(o[0] + hi.x * s) as f64, (o[1] + hi.y * s) as f64, (o[2] + hi.z * s) as f64],
            None,
            0,
        );
        if t == INSIDE {
            0
        } else if t == ACROSS {
            -1
        } else {
            k
        }
    }

    fn fill(&self, lo: IVec3, hi: IVec3, cells: &mut [u8; tp_voxel::BRICK_CELLS]) -> u32 {
        let n = self.inner.fill(lo, hi, cells);
        if n == 0 || self.craters.is_empty() {
            return n;
        }
        let o = self.origin;
        let s = self.scale;
        let mut list = Vec::new();
        let t = self.craters.touch(
            [(o[0] + lo.x * s) as f64, (o[1] + lo.y * s) as f64, (o[2] + lo.z * s) as f64],
            [(o[0] + hi.x * s) as f64, (o[1] + hi.y * s) as f64, (o[2] + hi.z * s) as f64],
            Some(&mut list),
            0,
        );
        if t == OUTSIDE {
            return n;
        }
        let carved = self.craters.carve(
            cells,
            [o[0] + lo.x * s, o[1] + lo.y * s, o[2] + lo.z * s],
            s,
            &list,
            [
                0,
                (hi.x - lo.x) as usize,
                0,
                (hi.y - lo.y) as usize,
                0,
                (hi.z - lo.z) as usize,
            ],
        );
        n - carved as u32
    }
}

/// Compute cleared `[lo, hi)` vertical cell ranges for `replace` placements touching a block.
#[allow(clippy::too_many_arguments)]
pub fn carve_ranges(
    carves: &[Carve],
    origin: [f64; 3],
    ox: i32,
    oz: i32,
    nx: usize,
    nz: usize,
    s: i32,
    oy: i32,
) -> Option<CarveRanges> {
    let mut out: Option<CarveRanges> = None;
    let x0 = origin[0] + ox as f64 * VOXEL;
    let z0 = origin[2] + oz as f64 * VOXEL;
    let size_x = (nx as i32 * s) as f64 * VOXEL;
    let size_z = (nz as i32 * s) as f64 * VOXEL;
    let sf = s as f64;
    for c in carves {
        if c.box_max[0] < x0
            || c.box_min[0] > x0 + size_x
            || c.box_max[2] < z0
            || c.box_min[2] > z0 + size_z
        {
            continue;
        }
        let r = out.get_or_insert_with(|| CarveRanges {
            lo: vec![1 << 30; nx * nz],
            hi: vec![0; nx * nz],
        });
        let q = c.rotation;
        let cos = 1.0 - 2.0 * (q.y * q.y + q.x * q.x);
        let sin = 2.0 * (q.y * q.w - q.x * q.z);
        for z in 0..nz {
            for x in 0..nx {
                let dx = x0 + (x as f64 + 0.5) * sf * VOXEL - c.position[0];
                let dz = z0 + (z as f64 + 0.5) * sf * VOXEL - c.position[2];
                let lx = ((cos * dx - sin * dz) * 100.0).floor() as i32;
                let lz = ((sin * dx + cos * dz) * 100.0).floor() as i32;
                if lx < 0 || lz < 0 || lx >= c.dims[0] || lz >= c.dims[2] {
                    continue;
                }
                let k = (lx + c.dims[0] * lz) as usize;
                let bottom = c.lo[k] as i32;
                let top = c.hi[k] as i32;
                if bottom < 0 {
                    continue;
                }
                let base = (c.position[1] - origin[1]) * 100.0;
                let i = x + nx * z;
                let lo_c = ((base + bottom as f64).round() / sf).floor() as i32 - oy;
                let hi_c = ((base + top as f64).round() / sf).ceil() as i32 - oy;
                if lo_c < r.lo[i] {
                    r.lo[i] = lo_c;
                }
                if hi_c > r.hi[i] {
                    r.hi[i] = hi_c;
                }
            }
        }
    }
    out
}

/// Solid base run and top cell (+1) per voxel column of a level-0 terrain column.
#[derive(Debug, Clone)]
pub struct ColumnRuns {
    pub base: Vec<u16>,
    pub tops: Vec<u16>,
}

pub fn column_runs(v: &SparseVolume) -> ColumnRuns {
    let nx = v.dims.x as usize;
    let ny = v.dims.y as usize;
    let nz = v.dims.z as usize;
    let layers = (ny + 15) >> 4;
    let mut base = vec![0u16; nx * nz];
    let mut tops = vec![0u16; nx * nz];
    let nbx = (nx + 15) >> 4;
    let nbz = (nz + 15) >> 4;
    for bz in 0..nbz {
        for bx in 0..nbx {
            let mut floor = 0usize;
            while floor < layers
                && v.uniform_at(BrickKey::new(bx as u32, floor as u32, bz as u32)) != 0
            {
                floor += 1;
            }
            let mut ceil = layers as i32 - 1;
            while ceil >= floor as i32
                && !v.has_brick(BrickKey::new(bx as u32, ceil as u32, bz as u32))
            {
                ceil -= 1;
            }
            for z in 0..16usize {
                if bz * 16 + z >= nz {
                    break;
                }
                for x in 0..16usize {
                    if bx * 16 + x >= nx {
                        break;
                    }
                    let c0 = x + 256 * z;
                    let i = bx * 16 + x + nx * (bz * 16 + z);
                    let mut y = ny.min(floor * 16);
                    for by in floor..layers {
                        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                        let top = ny.min(by * 16 + 16);
                        if let Some(b) = v.bricks.get(&key) {
                            while y < top && b.cells[c0 + 16 * (y & 15)] != 0 {
                                y += 1;
                            }
                            if y < top {
                                break;
                            }
                        } else if v.uniform_at(key) != 0 {
                            y = top;
                        } else {
                            break;
                        }
                    }
                    base[i] = y as u16;
                    let mut t = 0usize;
                    let mut by = ceil;
                    while by >= 0 && t == 0 {
                        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                        if let Some(b) = v.bricks.get(&key) {
                            let y_start = 15.min(ny as i32 - 1 - by * 16);
                            for yy in (0..=y_start).rev() {
                                if b.cells[c0 + 16 * yy as usize] != 0 {
                                    t = (by * 16 + yy + 1) as usize;
                                    break;
                                }
                            }
                        } else if v.uniform_at(key) != 0 {
                            t = ny.min((by * 16 + 16) as usize);
                        }
                        by -= 1;
                    }
                    tops[i] = t as u16;
                }
            }
        }
    }
    ColumnRuns { base, tops }
}

// ============================================================================
// Scattered instances & variants
// ============================================================================

#[derive(Debug, Clone)]
pub struct ScatterInstance {
    pub rule_index: usize,
    pub index: i32,
    pub seed: i32,
    pub position: [f64; 3],
    pub rotation: DQuat,
    pub dims: [i32; 3],
}

#[derive(Debug, Clone)]
pub struct RegionInstance {
    pub id: String,
    pub rule_index: usize,
    pub col_x: i32,
    pub col_z: i32,
    pub index: i32,
    pub seed: i32,
    pub threshold: u8,
    pub position: [f64; 3],
    pub rotation: DQuat,
    pub dims: [i32; 3],
    /// Position in terrain voxels.
    pub p: [f64; 3],
    pub cos: f64,
    pub sin: f64,
    /// Bounding box in terrain voxels.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct VariantCells {
    pub dims: [usize; 3],
    pub cells: Vec<u8>,
    pub chance: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct VariantGrid {
    pub n: [usize; 3],
    pub a: Vec<u8>,
}

#[derive(Debug, Clone)]
struct Projection {
    o: Vec<u8>,
    entry: Vec<u8>,
    whole: [usize; 3],
}

struct VariantCacheEntry {
    dims: [i32; 3],
    volume: Option<Arc<SparseVolume>>,
    levels: FxHashMap<u32, VariantCells>,
    projections: FxHashMap<u32, Option<Projection>>,
    grid: Option<Arc<VariantGrid>>,
}

struct ClearingCache {
    boxes: Vec<[f64; 4]>,
    segments: Vec<f64>,
    bounds: [f64; 4],
}

const REGION_GRID_SIDE: usize = 16;
const REGION_GRID_CELLS: usize = REGION_GRID_SIDE * REGION_GRID_SIDE;

struct CachedRegion {
    lo: [f64; 3],
    hi: [f64; 3],
    inv_x: f64,
    inv_z: f64,
    items: Vec<RegionInstance>,
    /// Compressed-sparse-row offsets (`REGION_GRID_CELLS + 1`) into `grid_idx` over the region's
    /// `[lo.x..hi.x] × [lo.z..hi.z]` XZ footprint (includes tree overhang for exact recall).
    grid_off: [u32; REGION_GRID_CELLS + 1],
    grid_idx: Vec<u32>,
}

impl CachedRegion {
    /// Boxed (Session 39): held inline (its grid, 1 KB) in the caches, a cache that grew moved all of them, up to 35 MB in a frame.
    fn from_items(items: Vec<RegionInstance>) -> Box<Self> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for s in &items {
            for a in 0..3 {
                lo[a] = lo[a].min(s.lo[a]);
                hi[a] = hi[a].max(s.hi[a]);
            }
        }
        let mut grid_off = [0u32; REGION_GRID_CELLS + 1];
        if items.is_empty() {
            return Box::new(Self {
                lo,
                hi,
                inv_x: 0.0,
                inv_z: 0.0,
                items,
                grid_off,
                grid_idx: Vec::new(),
            });
        }
        let side_f = REGION_GRID_SIDE as f64;
        let max_cell = (REGION_GRID_SIDE - 1) as f64;
        let inv_x = side_f / (hi[0] - lo[0]).max(1.0);
        let inv_z = side_f / (hi[2] - lo[2]).max(1.0);
        let x0 = lo[0];
        let z0 = lo[2];

        let mut counts = [0u32; REGION_GRID_CELLS];
        for s in &items {
            let bx0 = ((s.lo[0] - x0) * inv_x).floor().clamp(0.0, max_cell) as usize;
            let bx1 = ((s.hi[0] - x0) * inv_x).floor().clamp(0.0, max_cell) as usize;
            let bz0 = ((s.lo[2] - z0) * inv_z).floor().clamp(0.0, max_cell) as usize;
            let bz1 = ((s.hi[2] - z0) * inv_z).floor().clamp(0.0, max_cell) as usize;
            for bz in bz0..=bz1 {
                let row = bz * REGION_GRID_SIDE;
                for bx in bx0..=bx1 {
                    counts[row + bx] += 1;
                }
            }
        }
        let mut total = 0u32;
        for c in 0..REGION_GRID_CELLS {
            grid_off[c] = total;
            total += counts[c];
        }
        grid_off[REGION_GRID_CELLS] = total;

        let mut cursor = [0u32; REGION_GRID_CELLS];
        cursor.copy_from_slice(&grid_off[..REGION_GRID_CELLS]);
        let mut grid_idx = vec![0u32; total as usize];
        for (i, s) in items.iter().enumerate() {
            let idx = i as u32;
            let bx0 = ((s.lo[0] - x0) * inv_x).floor().clamp(0.0, max_cell) as usize;
            let bx1 = ((s.hi[0] - x0) * inv_x).floor().clamp(0.0, max_cell) as usize;
            let bz0 = ((s.lo[2] - z0) * inv_z).floor().clamp(0.0, max_cell) as usize;
            let bz1 = ((s.hi[2] - z0) * inv_z).floor().clamp(0.0, max_cell) as usize;
            for bz in bz0..=bz1 {
                let row = bz * REGION_GRID_SIDE;
                for bx in bx0..=bx1 {
                    let pos = cursor[row + bx] as usize;
                    grid_idx[pos] = idx;
                    cursor[row + bx] = (pos + 1) as u32;
                }
            }
        }

        Box::new(Self {
            lo,
            hi,
            inv_x,
            inv_z,
            items,
            grid_off,
            grid_idx,
        })
    }

    #[inline]
    fn overlaps(&self, lo: [f64; 3], hi: [f64; 3]) -> bool {
        !self.items.is_empty()
            && self.lo[0] < hi[0]
            && self.hi[0] > lo[0]
            && self.lo[1] < hi[1]
            && self.hi[1] > lo[1]
            && self.lo[2] < hi[2]
            && self.hi[2] > lo[2]
    }

    /// Visit every instance in this region whose XZ cell bucket overlaps `[lo, hi]`, with exact
    /// deduplication and zero-overhead single-cell fast path for fine brick queries.
    #[inline]
    fn for_each_candidate(&self, lo: [f64; 3], hi: [f64; 3], mut f: impl FnMut(&RegionInstance)) {
        if !self.overlaps(lo, hi) {
            return;
        }
        let max_cell = (REGION_GRID_SIDE - 1) as f64;
        let bx0 = ((lo[0] - self.lo[0]) * self.inv_x).floor().clamp(0.0, max_cell) as usize;
        let bx1 = ((hi[0] - self.lo[0]) * self.inv_x).floor().clamp(0.0, max_cell) as usize;
        let bz0 = ((lo[2] - self.lo[2]) * self.inv_z).floor().clamp(0.0, max_cell) as usize;
        let bz1 = ((hi[2] - self.lo[2]) * self.inv_z).floor().clamp(0.0, max_cell) as usize;
        if bx0 == bx1 && bz0 == bz1 {
            let cell = bz0 * REGION_GRID_SIDE + bx0;
            let a = self.grid_off[cell] as usize;
            let b = self.grid_off[cell + 1] as usize;
            for &idx in &self.grid_idx[a..b] {
                f(&self.items[idx as usize]);
            }
            return;
        }
        let spanned = (bx1 - bx0 + 1) * (bz1 - bz0 + 1);
        if spanned > 24 {
            for s in &self.items {
                f(s);
            }
            return;
        }
        let mut picked: Vec<u32> = Vec::with_capacity(spanned * 16);
        for bz in bz0..=bz1 {
            let row = bz * REGION_GRID_SIDE;
            for bx in bx0..=bx1 {
                let cell = row + bx;
                let a = self.grid_off[cell] as usize;
                let b = self.grid_off[cell + 1] as usize;
                picked.extend_from_slice(&self.grid_idx[a..b]);
            }
        }
        picked.sort_unstable();
        picked.dedup();
        for idx in picked {
            f(&self.items[idx as usize]);
        }
    }
}

/// The scatter's regions of 16 × 16 columns to place: whole, and for a level's rules only (its least dimension, the rules kept).
#[derive(Default, Clone)]
pub struct RegionAsks {
    pub full: Vec<(i32, i32)>,
    pub lod: Vec<(i32, i32, i32, Vec<bool>)>,
}

impl RegionAsks {
    pub fn is_empty(&self) -> bool {
        self.full.is_empty() && self.lod.is_empty()
    }
}

/// Regions placed (`TerrainChunkJob::place_regions`): their objects.
#[derive(Default)]
pub struct PlacedRegions {
    // (their search grids made where they were placed, Session 39: made in the frame that took a large batch, 47 ms)
    full: Vec<((i32, i32), Box<CachedRegion>)>,
    lod: Vec<((i32, i32, i32), Box<CachedRegion>)>,
}

impl PlacedRegions {
    /// How many regions it holds.
    pub fn len(&self) -> usize {
        self.full.len() + self.lod.len()
    }

    pub fn is_empty(&self) -> bool {
        self.full.is_empty() && self.lod.is_empty()
    }

    /// At most `n` of its regions taken out of it, to be given to a job apart.
    pub fn take_part(&mut self, n: usize) -> PlacedRegions {
        let full_n = n.min(self.full.len());
        let full = self.full.split_off(self.full.len() - full_n);
        let lod_n = (n - full_n).min(self.lod.len());
        let lod = self.lod.split_off(self.lod.len() - lod_n);
        PlacedRegions { full, lod }
    }

    /// The regions placed: (rx, rz, least dimension), -1 for a whole one.
    pub fn keys(&self) -> impl Iterator<Item = (i32, i32, i32)> + '_ {
        self.full.iter().map(|(k, _)| (k.0, k.1, -1)).chain(self.lod.iter().map(|(k, _)| *k))
    }
}

/// Deterministic chunk & brick-tree generator job (`ChunkJob` parity).
/// A column at most this tall (voxels, `MAX_COLUMN`: its bricks' keys hold 1,024 layers, a block left).
pub const COLUMN_MOST: i32 = 16384 - CHUNK_SIZE;
/// The caves' floor is searched at cells of `2^CAVE_LEVEL` voxels, by sub-blocks of `CAVE_PROBE` voxels (`ChunkJob.caveLevel`,
/// `caveProbe`).
pub const CAVE_LEVEL: i32 = 2;
pub const CAVE_PROBE: i32 = 16;

pub struct TerrainChunkJob {
    pub spec: TerrainSpec,
    pub seed: i32,
    pub prefabs: FxHashMap<String, Prefab>,
    pub palette: Palette,
    pub exclusions: Vec<[f64; 4]>,
    pub carves: Vec<Carve>,
    pub craters: Craters,
    /// Shared live lying snow state (`ChunkJob.snow`, phase 32.4), read on every call by kept reliefs.
    pub snow: Arc<SharedSnow>,
    /// Deepest snow depth seen on this job (`ChunkJob.snowWas`), so melting scans up to where snow reached.
    pub snow_was: f64,
    pub inside: bool,
    pub unstamped: FxHashSet<String>,
    /// The scene's volumes, where a variant's is found when the renderer or the world made it first (each keeps its own cache: read once a
    /// variant). An empty one: this job's alone.
    pub volumes: crate::loader::VolumeCache,
    /// By rule: is its crown drawn in fronds near the eye? Its nodes of 1 and 2 cm then hold its wood alone (`set_bare`), in place of its
    /// `fine` design if it has one; a departure from the oracle, which mixes its fronds with its crowns. None by default.
    bare: Vec<bool>,
    /// By rule: optional `(orig, alias)` palette byte remapping applied to coarse crown voxels (`k >= 2`) and far canopy so
    /// renderer crown-hiding flags never erase non-fronded bushes/ferns sharing the same material name (`foliage`).
    crown_alias: Vec<Option<(u8, u8)>>,

    probe: Option<TerrainGenerator>,
    /// What tells its relief from another scene's, in what their jobs share (`ledge_near`).
    relief_key: u64,
    /// The sizes of the objects drawn so far, by rule and seed (`dims_of`; `None`: it cannot be made).
    dims_kept: std::sync::RwLock<FxHashMap<(usize, i32), Option<[i32; 3]>>>,
    /// The rules `instances` goes through while it changes the rest of the job.
    rules_kept: Option<Arc<Vec<ScatterRule>>>,
    reliefs: FxHashMap<(u32, i32, i32, bool), TerrainGenerator>,
    /// Each column's own relief at 1 cm (`ChunkJob.relief`), and the lowest block of a column's range that may hold a cave.
    column_reliefs: FxHashMap<(i32, i32), TerrainGenerator>,
    cave_floors: FxHashMap<(i32, i32, i32, i32), Option<i32>>,
    /// The terrain's zones, built by its first relief and given to the next (`GeneratorContext::zones`).
    parts: Option<ReliefParts>,
    params: Option<Arc<TerrainParams>>,
    variants: FxHashMap<(usize, i32), VariantCacheEntry>,
    anchors: FxHashMap<(usize, i32), Option<Vec<f32>>>,
    regions: FxHashMap<(i32, i32), Box<CachedRegion>>,
    lod_regions: FxHashMap<(i32, i32, i32), Box<CachedRegion>>,
    rule_max_dims_cache: Option<Vec<i32>>,
    parents: FxHashMap<(usize, i32, i32), Vec<ScatterInstance>>,
    clearings: Option<ClearingCache>,
    point_columns: Option<FxHashMap<(i32, i32), Vec<(usize, usize)>>>,
    scatter_reach: Option<f64>,
    /// What the variants' builds read, copied once (`variant_inputs`).
    variant_inputs: Option<Arc<VariantInputs>>,
    /// Each rule's trees as the far canopy and the default fronds read them (`tree_traits`), made once.
    tree_traits: Option<Arc<Vec<Option<TreeTraits>>>>,
    /// The times the regions' caches were cleared for holding too many (a bench's trace).
    pub region_clears: u64,
    /// The variants being built on a thread of their own (`warm_variants_detached`): their keys, and the reply.
    #[cfg(not(target_arch = "wasm32"))]
    variant_job: Option<Arc<std::sync::Mutex<Option<Vec<((usize, i32), VariantCacheEntry)>>>>>,
    /// Held by the threads making volumes (`volumes_ready`) until they are done.
    #[cfg(not(target_arch = "wasm32"))]
    volume_job: Option<Arc<()>>,
    /// The anchors being made on a thread of their own (`warm_anchors_detached`), and the reply.
    #[cfg(not(target_arch = "wasm32"))]
    anchor_job: Option<Arc<std::sync::Mutex<Option<Vec<AnchorsOf>>>>>,
}

/// A variant `(rule_index, seed)` and its crown's anchors (`None`: it has none).
#[cfg(not(target_arch = "wasm32"))]
type AnchorsOf = ((usize, i32), Option<Vec<f32>>);

impl TerrainChunkJob {
    pub fn new(
        spec: TerrainSpec,
        seed: i32,
        prefabs: FxHashMap<String, Prefab>,
        palette: Palette,
    ) -> Self {
        let floor_y = if spec.blocks.is_some() || spec.band.is_some() {
            16 - spec
                .blocks
                .as_ref()
                .and_then(|b| b.below)
                .map_or(0, |b| ((b + CHUNK_SIZE - 1) / CHUNK_SIZE).max(0) * CHUNK_SIZE)
        } else {
            0
        };
        let snow_matter = palette.material_index("snow").unwrap_or(0);
        Self {
            spec,
            seed,
            prefabs,
            palette,
            exclusions: Vec::new(),
            carves: Vec::new(),
            craters: Craters::new(floor_y),
            snow: Arc::new(SharedSnow::new(0.0, f64::NEG_INFINITY, snow_matter)),
            snow_was: 0.0,
            inside: false,
            unstamped: FxHashSet::default(),
            volumes: crate::loader::VolumeCache::default(),
            bare: Vec::new(),
            crown_alias: Vec::new(),
            probe: None,
            relief_key: 0,
            dims_kept: Default::default(),
            rules_kept: None,
            reliefs: FxHashMap::default(),
            column_reliefs: FxHashMap::default(),
            cave_floors: FxHashMap::default(),
            parts: None,
            params: None,
            variants: FxHashMap::default(),
            anchors: FxHashMap::default(),
            regions: FxHashMap::default(),
            lod_regions: FxHashMap::default(),
            rule_max_dims_cache: None,
            parents: FxHashMap::default(),
            clearings: None,
            point_columns: None,
            scatter_reach: None,
            variant_inputs: None,
            tree_traits: None,
            region_clears: 0,
            #[cfg(not(target_arch = "wasm32"))]
            variant_job: None,
            #[cfg(not(target_arch = "wasm32"))]
            volume_job: None,
            #[cfg(not(target_arch = "wasm32"))]
            anchor_job: None,
        }
    }

    #[inline]
    pub fn snow_depth(&self) -> f64 {
        self.snow.depth()
    }

    #[inline]
    pub fn snow_floor(&self) -> f64 {
        self.snow.floor()
    }

    #[inline]
    pub fn snow_matter(&self) -> u8 {
        self.snow.matter()
    }

    /// Update lying snow depth (cm), recording previous maximum in `snow_was`.
    pub fn set_snow_depth(&mut self, depth: f64) {
        self.snow_was = self.snow_was.max(self.snow.depth());
        self.snow.set_depth(depth);
    }

    /// Update lying snow floor (voxels from terrain origin, e.g. from sea level).
    pub fn set_snow_floor(&mut self, floor: f64) {
        self.snow.set_floor(floor);
    }

    /// Update lying snow depth (cm) and floor (voxels from terrain origin).
    pub fn set_snow(&mut self, depth: f64, floor: f64) {
        self.snow_was = self.snow_was.max(self.snow.depth());
        self.snow.set(depth, floor);
    }

    pub fn chunk_of(&self, x: f64, z: f64) -> (i32, i32) {
        let o = self.spec.origin;
        (
            ((x - o[0]) / CHUNK_METRES).floor() as i32,
            ((z - o[2]) / CHUNK_METRES).floor() as i32,
        )
    }

    pub fn in_extent(&self, cx: i32, cz: i32) -> bool {
        match &self.spec.extent {
            None => true,
            Some(e) => cx >= e.min[0] && cz >= e.min[1] && cx < e.max[0] && cz < e.max[1],
        }
    }

    pub fn across_extent(&self, k: u32, bx: i32, bz: i32) -> i32 {
        let Some(ref e) = self.spec.extent else {
            return 1;
        };
        let size = 16i64 << k;
        let x0 = bx as i64 * size;
        let z0 = bz as i64 * size;
        let ex0 = e.min[0] as i64 * CHUNK_SIZE as i64;
        let ez0 = e.min[1] as i64 * CHUNK_SIZE as i64;
        let ex1 = e.max[0] as i64 * CHUNK_SIZE as i64;
        let ez1 = e.max[1] as i64 * CHUNK_SIZE as i64;
        if x0 >= ex1 || z0 >= ez1 || x0 + size <= ex0 || z0 + size <= ez0 {
            0
        } else if x0 >= ex0 && z0 >= ez0 && x0 + size <= ex1 && z0 + size <= ez1 {
            1
        } else {
            -1
        }
    }

    /// Its terrain's params, read once (read again for each relief, its JSON was parsed and its grids copied with it).
    fn terrain_params(&mut self) -> Result<Arc<TerrainParams>, SceneError> {
        if let Some(tp) = &self.params {
            return Ok(Arc::clone(tp));
        }
        let val = Value::Object(self.spec.generator.params.clone());
        let mut tp: TerrainParams = serde_json::from_value(val)
            .map_err(|e| SceneError::validation(format!("terrain params invalid: {e}")))?;
        tp.apply_resolved_grids(&self.spec.resolved_grids);
        let tp = Arc::new(tp);
        self.params = Some(Arc::clone(&tp));
        Ok(tp)
    }

    fn ensure_probe(&mut self) -> Result<&TerrainGenerator, SceneError> {
        if self.probe.is_none() {
            self.relief_key = {
                let p = &self.spec.generator.params;
                let mut h = rustc_hash::FxHasher::default();
                (serde_json::to_string(p).unwrap_or_default(), self.seed, self.spec.origin.map(f64::to_bits)).hash(&mut h);
                h.finish()
            };
            // (held while it makes them: another job waits for them rather than making its own)
            let made = Arc::clone(&self.spec.made.parts);
            let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, parts)) = made.as_ref().filter(|(k, _)| *k == self.relief_key) {
                self.set_relief_parts(Some(parts.clone()));
            }
            let tp = self.terrain_params()?;
            let mut ctx = GeneratorContext::simple(
                self.seed,
                &self.palette,
                self.spec.material.as_deref().unwrap_or("sand"),
                &self.prefabs,
            );
            ctx.snow = Some(Arc::clone(&self.snow));
            ctx.resolved_grids = Some(&self.spec.resolved_grids);
            ctx.parts = self.parts.clone();
            let tg = TerrainGenerator::new(&tp, [CHUNK_SIZE, self.spec.height, CHUNK_SIZE], &ctx)?;
            self.keep_parts(&tg);
            *made = self.parts.as_ref().map(|p| (self.relief_key, p.for_another_thread()));
            self.probe = Some(tg);
        }
        Ok(self.probe.as_ref().unwrap())
    }

    /// The ledge nearest to a place drawn ([`find_ledge`]), looked for once by all the jobs of a scene.
    fn ledge_near(&self, l: &LedgeSpec, pick: u32, x: f64, z: f64) -> Option<([f64; 3], f64)> {
        /// Those kept, at most.
        const MOST: usize = 1 << 18;
        let probe = self.probe.as_ref()?;
        let mut h = rustc_hash::FxHasher::default();
        (self.relief_key, l.width.to_bits(), l.search.to_bits(), l.headroom.map(f64::to_bits)).hash(&mut h);
        let key = (h.finish(), x.to_bits(), z.to_bits(), pick);
        let found = || self.spec.made.ledges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = found().get(&key) {
            return *at;
        }
        // (its lock let go: two may look for the same one, and find it)
        let at = find_ledge(probe, self.spec.origin, l, pick, x, z);
        let mut all = found();
        if all.len() >= MOST {
            all.clear();
        }
        all.insert(key, at);
        at
    }

    pub fn tree_relief(&mut self, k: u32, cx: i32, cz: i32) -> Result<TerrainGenerator, SceneError> {
        let key = (k, cx, cz, self.inside);
        if let Some(g) = self.reliefs.get(&key) {
            return Ok(g.clone());
        }
        let s = 1i32 << k;
        let tp = self.terrain_params()?;
        let mut ctx = GeneratorContext::simple(
            self.seed,
            &self.palette,
            self.spec.material.as_deref().unwrap_or("sand"),
            &self.prefabs,
        );
        ctx.offset = [cx * CHUNK_SIZE * s, 0, cz * CHUNK_SIZE * s];
        ctx.scale = s;
        ctx.tree = true;
        ctx.inside = self.inside;
        ctx.snow = Some(Arc::clone(&self.snow));
        ctx.resolved_grids = Some(&self.spec.resolved_grids);
        ctx.parts = self.parts.clone();
        let tg = TerrainGenerator::new(&tp, [CHUNK_SIZE, 16, CHUNK_SIZE], &ctx)?;
        self.keep_parts(&tg);
        if self.reliefs.len() > 128 {
            self.reliefs.clear();
        }
        self.reliefs.insert(key, tg.clone());
        Ok(tg)
    }

    /// What its reliefs share (zones with their slopes made, rivers and their index, the height grid and its pyramids, the
    /// caves' field), once one relief was made ([`Self::warm_probe`]): given to another job of the same terrain
    /// ([`Self::set_relief_parts`]), its first relief costs what the next ones do (`test-landscape`: 125 ms, then 4.5).
    pub fn relief_parts(&self) -> Option<ReliefParts> {
        self.parts.clone()
    }

    /// Take the reliefs' shared parts of another job of the same terrain (its spec, seed and palette), maybe on another thread:
    /// the immutable ones only (`ReliefParts::for_another_thread`).
    pub fn set_relief_parts(&mut self, parts: Option<ReliefParts>) {
        if self.parts.is_none() {
            self.parts = parts.map(|p| p.for_another_thread());
        }
    }

    /// The parts of a relief it made kept for its next ones (those it was not given).
    fn keep_parts(&mut self, tg: &TerrainGenerator) {
        match &mut self.parts {
            None => self.parts = Some(tg.parts()),
            Some(p) => p.fill_from(&tg.parts()),
        }
    }

    /// Eagerly initialize the immutable surface/height probe so `&self` queries work without mutability.
    pub fn warm_probe(&mut self) -> Result<(), SceneError> {
        let _ = self.ensure_probe()?;
        Ok(())
    }

    /// Immutable generated surface height in world metres at `(x, z)` (requires [`Self::warm_probe`]).
    pub fn height_at_world(&self, x: f64, z: f64) -> Option<f64> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.probe.as_ref()?;
        let top = probe.height_at(wx, wz).ceil() as i32;
        if top > 0 {
            Some(o[1] + top as f64 * VOXEL)
        } else {
            None
        }
    }

    /// The highest generated matter in world metres at `(x, z)`, its displacement counted (requires [`Self::warm_probe`]); where none
    /// reaches, [`Self::height_at_world`].
    pub fn top_at_world(&self, x: f64, z: f64) -> Option<f64> {
        let o = self.spec.origin;
        let (wx, wz) = (((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor());
        let probe = self.probe.as_ref()?;
        if !probe.displaced_at(wx, wz) {
            return self.height_at_world(x, z);
        }
        let (cx, cz) = self.chunk_of(x, z);
        let top = probe.top_at(wx, wz).ceil() as i32;
        (self.in_extent(cx, cz) && top > 0).then(|| o[1] + top as f64 * VOXEL)
    }

    /// A world height no generated matter is over at `(x, z)`: [`Self::height_at_world`] where the relief is not displaced, else a bound of
    /// it (0.2 us, where [`Self::top_at_world`] takes 120 on a cliff).
    pub fn top_most_at_world(&self, x: f64, z: f64) -> Option<f64> {
        let o = self.spec.origin;
        let (wx, wz) = (((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor());
        let probe = self.probe.as_ref()?;
        if !probe.displaced_at(wx, wz) {
            return self.height_at_world(x, z);
        }
        let (cx, cz) = self.chunk_of(x, z);
        self.in_extent(cx, cz).then(|| o[1] + probe.top_most_at(wx, wz) * VOXEL)
    }

    /// What a ray reads of the relief at a world point: whether it holds it, and the height its column is surely empty down to (none
    /// outside the terrain). Its displacement is counted, its caves are not.
    pub fn relief_probe(&self, x: f64, y: f64, z: f64) -> Option<(bool, f64)> {
        let o = self.spec.origin;
        let (wx, wz) = (((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor());
        let probe = self.probe.as_ref()?;
        if !probe.displaced_at(wx, wz) {
            return self.height_at_world(x, z).map(|h| (y < h, h));
        }
        let (cx, cz) = self.chunk_of(x, z);
        self.in_extent(cx, cz).then(|| {
            let (full, down) = probe.displaced_probe(wx, ((y - o[1]) * 100.0).floor(), wz);
            (full, o[1] + down * VOXEL)
        })
    }

    /// Whether its relief has caves or hollows its heights do not tell ([`Self::warm_probe`]).
    pub fn has_hollow(&self) -> bool {
        self.probe.as_ref().is_none_or(|p| p.has_hollow())
    }

    /// Whether the generated relief holds a world point, its displacement counted (its caves are not).
    pub fn holds_at_world(&self, p: DVec3) -> bool {
        let o = self.spec.origin;
        let (wx, wz) = (((p.x - o[0]) * 100.0).floor(), ((p.z - o[2]) * 100.0).floor());
        match self.probe.as_ref() {
            Some(probe) if probe.displaced_at(wx, wz) => {
                let (cx, cz) = self.chunk_of(p.x, p.z);
                self.in_extent(cx, cz) && probe.displaced_solid(wx, ((p.y - o[1]) * 100.0).floor(), wz)
            }
            _ => self.height_at_world(p.x, p.z).is_some_and(|h| p.y < h),
        }
    }

    /// Immutable generated top surface palette entry at world `(x, z)` (requires [`Self::warm_probe`]).
    pub fn surface_at_world(&self, x: f64, z: f64) -> Option<u8> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.probe.as_ref()?;
        Some(probe.surface_at(wx, wz))
    }

    /// Immutable generated surface material probabilities `(entry, weight)` at world `(x, z)`.
    pub fn weights_at_world(&self, x: f64, z: f64, most: usize) -> Vec<(u8, f64)> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return Vec::new();
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        match self.probe.as_ref() {
            Some(probe) => probe.surface_weights(wx, wz, most),
            None => Vec::new(),
        }
    }

    /// Generated (unedited) surface height in world metres at `(x, z)`, or `None` outside extent.
    pub fn pristine_height(&mut self, x: f64, z: f64) -> Option<f64> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.ensure_probe().ok()?;
        let top = probe.height_at(wx, wz).ceil() as i32;
        if top > 0 {
            Some(o[1] + top as f64 * VOXEL)
        } else {
            None
        }
    }

    /// Generated top surface palette entry at world `(x, z)`.
    pub fn pristine_surface(&mut self, x: f64, z: f64) -> Option<u8> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.ensure_probe().ok()?;
        Some(probe.surface_at(wx, wz))
    }

    /// Generated top surface material probabilities `(entry, weight)` at world `(x, z)` (Phase 42.3).
    pub fn pristine_weights(&mut self, x: f64, z: f64, most: usize) -> Vec<(u8, f64)> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return Vec::new();
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        match self.ensure_probe() {
            Ok(probe) => probe.surface_weights(wx, wz, most),
            Err(_) => Vec::new(),
        }
    }

    pub fn excluded(&self, x: f64, z: f64) -> bool {
        self.exclusions
            .iter()
            .any(|b| x >= b[0] && x <= b[2] && z >= b[1] && z <= b[3])
    }

    fn ensure_clearings(&mut self) {
        if self.clearings.is_some() {
            return;
        }
        let Some(ref list) = self.spec.clearings else {
            return;
        };
        if list.is_empty() {
            return;
        }
        let mut boxes = Vec::new();
        let mut segments = Vec::new();
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for c in list {
            if let Some(b) = c.aabb {
                boxes.push(b);
                bounds[0] = bounds[0].min(b[0]);
                bounds[1] = bounds[1].min(b[1]);
                bounds[2] = bounds[2].max(b[2]);
                bounds[3] = bounds[3].max(b[3]);
            }
            if let Some(ref path) = c.path {
                if !path.is_empty() {
                    let n = path.len();
                    let h = c.width.unwrap_or(4.0) * 0.5;
                    let count = if c.r#loop == Some(true) { n } else { n - 1 };
                    for i in 0..count {
                        let p = &path[i];
                        let q = &path[(i + 1) % n];
                        segments.extend_from_slice(&[
                            p[0],
                            p[p.len() - 1],
                            q[0],
                            q[q.len() - 1],
                            h,
                        ]);
                    }
                    for p in path {
                        let pz = p[p.len() - 1];
                        bounds[0] = bounds[0].min(p[0] - h);
                        bounds[1] = bounds[1].min(pz - h);
                        bounds[2] = bounds[2].max(p[0] + h);
                        bounds[3] = bounds[3].max(pz + h);
                    }
                }
            }
        }
        self.clearings = Some(ClearingCache {
            boxes,
            segments,
            bounds,
        });
    }

    fn cleared_ro(&self, x: f64, z: f64, r: f64) -> bool {
        let Some(ref c) = self.clearings else {
            return false;
        };
        if x < c.bounds[0] - r
            || z < c.bounds[1] - r
            || x > c.bounds[2] + r
            || z > c.bounds[3] + r
        {
            return false;
        }
        for b in &c.boxes {
            if x >= b[0] - r && x <= b[2] + r && z >= b[1] - r && z <= b[3] + r {
                return true;
            }
        }
        let s = &c.segments;
        let mut i = 0;
        while i < s.len() {
            let ax = s[i];
            let az = s[i + 1];
            let dx = s[i + 2] - ax;
            let dz = s[i + 3] - az;
            let reach = s[i + 4] + r;
            let l2 = dx * dx + dz * dz;
            let t = if l2 > 0.0 {
                (((x - ax) * dx + (z - az) * dz) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ex = ax + t * dx - x;
            let ez = az + t * dz - z;
            if ex * ex + ez * ez <= reach * reach {
                return true;
            }
            i += 5;
        }
        false
    }

    pub fn cleared(&mut self, x: f64, z: f64, r: f64) -> bool {
        self.ensure_clearings();
        self.cleared_ro(x, z, r)
    }

    pub fn variant_count(&self, rule: &ScatterRule) -> u32 {
        rule.variants.unwrap_or(8)
    }

    pub fn instance_id(&self, rule_index: usize, cx: i32, cz: i32, i: i32) -> String {
        let name = self
            .spec
            .scatter
            .as_ref()
            .and_then(|s| s.get(rule_index))
            .and_then(|r| r.id.as_deref())
            .map_or_else(|| format!("s{rule_index}"), str::to_string);
        // (the oracle's `instanceId`: the terrain's id, the rule's or `s` and its index; a scattered object is named so, and
        // `unstamped` holds those names)
        format!("{}:{name}:{cx}:{cz}:{i}", self.spec.id)
    }

    /// [`Self::rule_dims`] of rule `r`, kept: asked for each place drawn, a prefab's is worked out from its nodes.
    fn dims_of(&self, r: usize, rule: &ScatterRule, seed: i32) -> Option<[i32; 3]> {
        if rule.dims.is_some() {
            return rule.dims;
        }
        let key = (r, seed);
        if let Some(d) = self.dims_kept.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return *d;
        }
        let d = self.rule_dims(rule, seed).ok();
        let mut kept = self.dims_kept.write().unwrap_or_else(|e| e.into_inner());
        // (a rule without variants has a seed for each of its objects)
        if kept.len() >= 4096 {
            kept.clear();
        }
        kept.insert(key, d);
        d
    }

    fn rule_dims(&self, rule: &ScatterRule, seed: i32) -> Result<[i32; 3], SceneError> {
        if let Some(d) = rule.dims {
            return Ok(d);
        }
        let (kind, params) = if let Some(ref pf) = rule.prefab {
            let mut m = serde_json::Map::new();
            m.insert("name".into(), Value::String(pf.clone()));
            if let Some(sc) = rule.scale {
                m.insert("scale".into(), Value::from(sc));
            }
            ("prefab".to_string(), m)
        } else if let Some(ref g) = rule.generator {
            (g.kind.clone(), g.params.clone())
        } else {
            return Err(SceneError::validation("scatter rule has no generator or prefab"));
        };
        let mut ctx = GeneratorContext::simple(
            seed,
            &self.palette,
            rule.material.as_deref().unwrap_or("wood"),
            &self.prefabs,
        );
        ctx.models = Some(&self.spec.models.0);
        generator_default_size(&kind, &params, &ctx)?
            .ok_or_else(|| SceneError::validation(format!("scatter rule '{kind}' requires dims")))
    }

    fn build_rule_generator(
        &self,
        rule: &ScatterRule,
        seed: i32,
        fine: bool,
    ) -> Result<(crate::procedural::BuiltGenerator, [i32; 3]), SceneError> {
        let dims = self.rule_dims(rule, seed)?;
        let (kind, params) = if fine {
            if let Some(ref f) = rule.fine {
                if let Some(ref pf) = f.prefab {
                    let mut m = serde_json::Map::new();
                    m.insert("name".into(), Value::String(pf.clone()));
                    if let Some(sc) = rule.scale {
                        m.insert("scale".into(), Value::from(sc));
                    }
                    ("prefab".to_string(), m)
                } else if let Some(ref g) = f.generator {
                    (g.kind.clone(), g.params.clone())
                } else {
                    return Err(SceneError::validation("fine rule requires prefab or generator"));
                }
            } else {
                return self.build_rule_generator(rule, seed, false);
            }
        } else if let Some(ref pf) = rule.prefab {
            let mut m = serde_json::Map::new();
            m.insert("name".into(), Value::String(pf.clone()));
            if let Some(sc) = rule.scale {
                m.insert("scale".into(), Value::from(sc));
            }
            ("prefab".to_string(), m)
        } else if let Some(ref g) = rule.generator {
            (g.kind.clone(), g.params.clone())
        } else {
            return Err(SceneError::validation("scatter rule has no generator or prefab"));
        };
        let mut ctx = GeneratorContext::simple(
            seed,
            &self.palette,
            rule.material.as_deref().unwrap_or("wood"),
            &self.prefabs,
        );
        ctx.models = Some(&self.spec.models.0);
        let gen_obj = create_generator(&kind, &params, dims, &ctx)?;
        Ok((gen_obj, dims))
    }

    fn ensure_point_columns(&mut self) {
        if self.point_columns.is_some() {
            return;
        }
        let mut map: FxHashMap<(i32, i32), Vec<(usize, usize)>> = FxHashMap::default();
        let o = self.spec.origin;
        if let Some(ref rules) = self.spec.scatter {
            for (r, rule) in rules.iter().enumerate() {
                if let Some(ref pts) = rule.points {
                    for (k, p) in pts.iter().enumerate() {
                        let cx = ((p[0] - o[0]) / CHUNK_METRES).floor() as i32;
                        let cz = ((p[1] - o[2]) / CHUNK_METRES).floor() as i32;
                        map.entry((cx, cz)).or_default().push((r, k));
                    }
                }
            }
        }
        self.point_columns = Some(map);
    }

    fn slope_within(&mut self, range: [f64; 2], x: f64, z: f64) -> bool {
        let Some(e) = self.pristine_height(x + 0.5, z) else {
            return false;
        };
        let Some(w) = self.pristine_height(x - 0.5, z) else {
            return false;
        };
        let Some(n) = self.pristine_height(x, z + 0.5) else {
            return false;
        };
        let Some(s) = self.pristine_height(x, z - 0.5) else {
            return false;
        };
        let deg = hypot2(e - w, n - s).atan().to_degrees();
        deg >= range[0] && deg <= range[1]
    }

    fn surface_on(&mut self, on: &[String], x: f64, z: f64) -> bool {
        let Some(m) = self.pristine_surface(x, z) else {
            return false;
        };
        let Some(mat) = self.palette.material(m) else {
            return false;
        };
        let id = mat.id.as_str();
        let matter_id = self
            .palette
            .material(self.palette.matter_of(m))
            .map_or(id, |x| x.id.as_str());
        on.iter().any(|e| e == id || e == matter_id)
    }

    fn clustered(
        &self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        i: i32,
        x: f64,
        z: f64,
    ) -> bool {
        let c = rule.cluster.as_ref().unwrap();
        let o = self.spec.origin;
        let fx = (x - o[0]) / c.scale;
        let fz = (z - o[2]) / c.scale;
        let ix = fx.floor() as i32;
        let iz = fz.floor() as i32;
        let tx = fx - ix as f64;
        let tz = fz - iz as f64;
        let sx = tx * tx * (3.0 - 2.0 * tx);
        let sz = tz * tz * (3.0 - 2.0 * tz);
        let at = |a: i32, b: i32| -> f64 {
            (scatter_mix(&[self.seed, r as i32 + 1, a, b, 0x5c1]) % 4096) as f64 / 4095.0
        };
        let f = (at(ix, iz) * (1.0 - sx) + at(ix + 1, iz) * sx) * (1.0 - sz)
            + (at(ix, iz + 1) * (1.0 - sx) + at(ix + 1, iz + 1) * sx) * sz;
        let t = c.threshold.unwrap_or(0.4);
        let keep = ((f - t) / (1.0 - t).max(1e-6))
            .clamp(0.0, 1.0)
            .powf(c.power.unwrap_or(1.0));
        let draw = (scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 53]) % 4096) as f64 / 4096.0;
        draw < keep
    }

    fn zoned(
        &mut self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        i: i32,
        x: f64,
        z: f64,
    ) -> bool {
        let o = self.spec.origin;
        let zid = rule.zone.as_deref().or(rule.outside.as_deref()).unwrap();
        let w = self
            .ensure_probe()
            .map(|p| p.zone_weight(zid, ((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()))
            .unwrap_or(0);
        let draw = (scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 31]) % 255) as u8;
        if rule.zone.is_some() {
            draw < w
        } else {
            draw >= w
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn place_one(
        &mut self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        i: i32,
        x: f64,
        z: f64,
        yaw: f64,
        out: &mut Vec<ScatterInstance>,
    ) {
        let o = self.spec.origin;
        if self.excluded(x, z) {
            return;
        }
        if (rule.zone.is_some() || rule.outside.is_some()) && !self.zoned(rule, r, cx, cz, i, x, z)
        {
            return;
        }
        let variants = self.variant_count(rule);
        let pick = scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 7]);
        let seed = if variants > 0 {
            (scatter_mix(&[self.seed, r as i32 + 1, 1000 + (pick % variants) as i32]) & 0x7fff_ffff)
                as i32
        } else {
            (pick & 0x7fff_ffff) as i32
        };
        let Some(dims) = self.dims_of(r, rule, seed) else {
            return;
        };
        let clear_r = 1.5f64.min(0.0025 * dims[0].max(dims[2]) as f64);
        if self.cleared(x, z, clear_r) {
            return;
        }
        let (mut x, mut z, mut yaw, mut foot) = (x, z, yaw, None);
        if let Some(l) = &rule.ledge {
            let Some((at, turned)) = self.ensure_probe().is_ok().then(|| self.ledge_near(l, pick, x, z)).flatten() else {
                return;
            };
            (x, z, yaw, foot) = (at[0], at[2], turned, Some(at[1]));
        }
        // (where the relief is displaced, its top costs more to find than its slope and its matter)
        let first = self.ensure_probe().ok().is_some_and(|p| p.displaced_at(((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()));
        if first {
            if rule.cluster.is_some() && !self.clustered(rule, r, cx, cz, i, x, z) {
                return;
            }
            if let Some(sl) = rule.slope {
                if !self.slope_within(sl, x, z) {
                    return;
                }
            }
            if let Some(ref on) = rule.on {
                if !self.surface_on(on, x, z) {
                    return;
                }
            }
        }
        let rotation = yaw_dquat(yaw);
        let half = rotation * DVec3::new(dims[0] as f64 * 0.005, 0.0, dims[2] as f64 * 0.005);
        let mut position = [x - half.x, 0.0, z - half.z];
        let placed = place_on_surface(
            dims,
            &mut position,
            rotation,
            |px, pz| if foot.is_some() { foot } else { self.standing_height(px, pz) },
            rule.place_mode.unwrap_or(PlaceMode::Centre),
            rule.sink.unwrap_or(0.0),
        );
        if !placed {
            return;
        }
        if let Ok(probe) = self.ensure_probe() {
            if probe.has_hollow() {
                let mut hollow = false;
                for [u, v] in [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                    let w = rotation
                        * DVec3::new(u * dims[0] as f64 * VOXEL, 0.0, v * dims[2] as f64 * VOXEL);
                    let wx = ((position[0] + w.x - o[0]) * 100.0).floor();
                    let wy = ((position[1] - o[1]) * 100.0).floor() - 3.0;
                    let wz = ((position[2] + w.z - o[2]) * 100.0).floor();
                    if probe.hollow_at(wx, wy, wz) {
                        hollow = true;
                        break;
                    }
                }
                if hollow {
                    return;
                }
            }
            if probe.built_at(((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()) {
                return;
            }
        }
        if let Some(below) = rule.below {
            if position[1] - o[1] > below {
                return;
            }
        }
        if let Some(above) = rule.above {
            if position[1] - o[1] < above {
                return;
            }
        }
        if !first {
            if let Some(sl) = rule.slope {
                if !self.slope_within(sl, x, z) {
                    return;
                }
            }
            if let Some(ref on) = rule.on {
                if !self.surface_on(on, x, z) {
                    return;
                }
            }
        }
        if !first && rule.cluster.is_some() && !self.clustered(rule, r, cx, cz, i, x, z) {
            return;
        }
        out.push(ScatterInstance {
            rule_index: r,
            index: i,
            seed,
            position,
            rotation,
            dims,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_rule(
        &mut self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        hash: u32,
        expected: f64,
        out: &mut Vec<ScatterInstance>,
    ) {
        let o = self.spec.origin;
        let mut rng = Mulberry32::new(hash as i32);
        let mut n = expected.floor() as i32;
        if rng.next_f64() < expected - n as f64 {
            n += 1;
        }
        for i in 0..n {
            let u = rng.next_f64();
            let v = rng.next_f64();
            let yaw = rule.yaw.unwrap_or_else(|| rng.next_f64() * 360.0);
            self.place_one(
                rule,
                r,
                cx,
                cz,
                i,
                o[0] + (cx as f64 + u) * CHUNK_METRES,
                o[2] + (cz as f64 + v) * CHUNK_METRES,
                yaw,
                out,
            );
        }
    }

    fn parents_of(&mut self, r: usize, cx: i32, cz: i32) -> Vec<ScatterInstance> {
        if let Some(list) = self.parents.get(&(r, cx, cz)) {
            return list.clone();
        }
        let rule = self.spec.scatter.as_ref().unwrap()[r].clone();
        let scale = self.spec.scatter_scale.unwrap_or(1.0);
        let expected = rule.density * scale * CHUNK_METRES * CHUNK_METRES;
        let base = scatter_mix(&[self.seed, r as i32 + 1]);
        let h = mix_step(mix_step(base, cx), cz);
        let mut list = Vec::new();
        if expected.floor() > 0.0 || first_random(h as i32) < expected - expected.floor() {
            self.scatter_rule(&rule, r, cx, cz, h, expected, &mut list);
        }
        if self.parents.len() > 8192 {
            self.parents.clear();
        }
        self.parents.insert((r, cx, cz), list.clone());
        list
    }

    fn around_rule(
        &mut self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        out: &mut Vec<ScatterInstance>,
    ) {
        let a = rule.around.as_ref().unwrap();
        let rules = self.spec.scatter.as_ref().unwrap();
        let Some(pr) = rules
            .iter()
            .position(|x| x.id.as_deref() == Some(a.rule.as_str()))
        else {
            return;
        };
        if pr == r || rules[pr].around.is_some() {
            return;
        }
        let r0 = a.radius[0].max(0.0);
        let r1 = a.radius[1].max(r0).min(CHILD_REACH);
        let reach = (r1 / CHUNK_METRES).ceil() as i32;
        let side = 2 * reach + 1;
        let o = self.spec.origin;
        let density = rule.density;
        let expected = rules[pr].density
            * self.spec.scatter_scale.unwrap_or(1.0)
            * CHUNK_METRES
            * CHUNK_METRES;
        let whole = expected.floor() as i32;
        let part = expected - whole as f64;
        let base = scatter_mix(&[self.seed, pr as i32 + 1]);
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                let px = cx + dx;
                let pz = cz + dz;
                let h = mix_step(mix_step(base, px), pz);
                if whole == 0 && !(first_random(h as i32) < part) {
                    continue;
                }
                let parents = self.parents_of(pr, px, pz);
                for p in parents {
                    if p.index >= 1024 {
                        continue;
                    }
                    let mut rng = Mulberry32::new(scatter_mix(&[
                        self.seed,
                        r as i32 + 1,
                        px,
                        pz,
                        p.index + 0x7a11,
                    ]) as i32);
                    let half = p.rotation
                        * DVec3::new(p.dims[0] as f64 * 0.005, 0.0, p.dims[2] as f64 * 0.005);
                    let mx = p.position[0] + half.x;
                    let mz = p.position[2] + half.z;
                    let mut n = density.floor() as i32;
                    if rng.next_f64() < density - n as f64 {
                        n += 1;
                    }
                    for k in 0..n.min(255) {
                        let angle = rng.next_f64() * 2.0 * std::f64::consts::PI;
                        let dist = r0 + (r1 - r0) * rng.next_f64().sqrt();
                        let yaw = rule.yaw.unwrap_or_else(|| rng.next_f64() * 360.0);
                        let x = mx + js_cos(angle) * dist;
                        let z = mz + js_sin(angle) * dist;
                        if ((x - o[0]) / CHUNK_METRES).floor() as i32 != cx
                            || ((z - o[2]) / CHUNK_METRES).floor() as i32 != cz
                        {
                            continue;
                        }
                        let idx = CHILD_BASE
                            + (((dz + reach) * side + (dx + reach)) * 1024 + p.index) * 256
                            + k;
                        self.place_one(rule, r, cx, cz, idx, x, z, yaw, out);
                    }
                }
            }
        }
    }

    /// All deterministic scattered instances of column `(cx, cz)`.
    pub fn instances(
        &mut self,
        cx: i32,
        cz: i32,
        only: Option<&[bool]>,
    ) -> Vec<ScatterInstance> {
        if self.spec.scatter.as_deref().is_none_or(|s| s.is_empty()) {
            return Vec::new();
        }
        // (its own copy, made once: fifty rules and their points, cloned for each column)
        let rules = match &self.rules_kept {
            Some(r) => Arc::clone(r),
            None => Arc::clone(self.rules_kept.insert(Arc::new(self.spec.scatter.clone().unwrap_or_default()))),
        };
        let scale = self.spec.scatter_scale.unwrap_or(1.0);
        let mut out = Vec::new();
        for (r, rule) in rules.iter().enumerate() {
            if let Some(mask) = only {
                if !mask.get(r).copied().unwrap_or(false) {
                    continue;
                }
            }
            if rule.around.is_some() {
                self.around_rule(rule, r, cx, cz, &mut out);
                continue;
            }
            let expected = rule.density * scale * CHUNK_METRES * CHUNK_METRES;
            let base = scatter_mix(&[self.seed, r as i32 + 1]);
            let h = mix_step(mix_step(base, cx), cz);
            let whole = expected.floor() as i32;
            let part = expected - whole as f64;
            if whole == 0 && !(first_random(h as i32) < part) {
                continue;
            }
            self.scatter_rule(rule, r, cx, cz, h, expected, &mut out);
        }
        self.ensure_point_columns();
        let pts = self
            .point_columns
            .as_ref()
            .and_then(|m| m.get(&(cx, cz)))
            .cloned();
        if let Some(list) = pts {
            for (r, k) in list {
                if let Some(mask) = only {
                    if !mask.get(r).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let rule = &rules[r];
                let p = &rule.points.as_ref().unwrap()[k];
                let i = POINT_BASE + k as i32;
                let variants = self.variant_count(rule);
                let pick = scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 7]);
                let seed = if variants > 0 {
                    (scatter_mix(&[self.seed, r as i32 + 1, 1000 + (pick % variants) as i32])
                        & 0x7fff_ffff) as i32
                } else {
                    (pick & 0x7fff_ffff) as i32
                };
                let Ok(dims) = self.rule_dims(rule, seed) else {
                    continue;
                };
                let (mut at, mut yaw, mut foot) = ([p[0], p[1]], p.get(2).copied().unwrap_or(0.0), None);
                if let Some(l) = &rule.ledge {
                    let Some((f, turned)) = self.ensure_probe().is_ok().then(|| self.ledge_near(l, pick, p[0], p[1])).flatten() else {
                        continue;
                    };
                    (at, yaw, foot) = ([f[0], f[2]], turned, Some(f[1]));
                }
                let rotation = yaw_dquat(yaw);
                let half =
                    rotation * DVec3::new(dims[0] as f64 * 0.005, 0.0, dims[2] as f64 * 0.005);
                let mut position = [at[0] - half.x, 0.0, at[1] - half.z];
                if !place_on_surface(
                    dims,
                    &mut position,
                    rotation,
                    |px, pz| if foot.is_some() { foot } else { self.standing_height(px, pz) },
                    rule.place_mode.unwrap_or(PlaceMode::Centre),
                    rule.sink.unwrap_or(0.0),
                ) {
                    continue;
                }
                position[1] += p.get(3).copied().unwrap_or(0.0);
                out.push(ScatterInstance {
                    rule_index: r,
                    index: i,
                    seed,
                    position,
                    rotation,
                    dims,
                });
            }
        }
        out
    }

    pub fn place_region(
        &mut self,
        rx: i32,
        rz: i32,
        only: Option<&[bool]>,
    ) -> Vec<RegionInstance> {
        let mut list = Vec::new();
        let o = self.spec.origin;
        for cz in (rz * 16)..(rz * 16 + 16) {
            for cx in (rx * 16)..(rx * 16 + 16) {
                if !self.in_extent(cx, cz) {
                    continue;
                }
                for s in self.instances(cx, cz, only) {
                    let snap = |v: f64, orig: f64| -> f64 {
                        let w = (v - orig) / VOXEL;
                        let r = w.round();
                        if (w - r).abs() < 1e-6 { r } else { w }
                    };
                    let p = [
                        snap(s.position[0], o[0]),
                        snap(s.position[1], o[1]),
                        snap(s.position[2], o[2]),
                    ];
                    let qy = s.rotation.y;
                    let qw = s.rotation.w;
                    let cos = 1.0 - 2.0 * qy * qy;
                    let sin = 2.0 * qy * qw;
                    let [dx, dy, dz] = [s.dims[0] as f64, s.dims[1] as f64, s.dims[2] as f64];
                    let xs = [0.0, cos * dx, sin * dz, cos * dx + sin * dz];
                    let zs = [0.0, -sin * dx, cos * dz, -sin * dx + cos * dz];
                    let min_x = xs.into_iter().fold(f64::INFINITY, f64::min);
                    let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    let min_z = zs.into_iter().fold(f64::INFINITY, f64::min);
                    let max_z = zs.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    let id = self.instance_id(s.rule_index, cx, cz, s.index);
                    let threshold = instance_threshold(s.rule_index as i32, cx, cz, s.index);
                    list.push(RegionInstance {
                        id,
                        rule_index: s.rule_index,
                        col_x: cx,
                        col_z: cz,
                        index: s.index,
                        seed: s.seed,
                        threshold,
                        position: s.position,
                        rotation: s.rotation,
                        dims: s.dims,
                        p,
                        cos,
                        sin,
                        lo: [p[0] + min_x, p[1], p[2] + min_z],
                        hi: [p[0] + max_x + 1.0, p[1] + dy, p[2] + max_z + 1.0],
                    });
                }
            }
        }
        list
    }

    pub fn instance_region(&mut self, rx: i32, rz: i32) -> Vec<RegionInstance> {
        if let Some(entry) = self.regions.get(&(rx, rz)) {
            return entry.items.clone();
        }
        let list = self.place_region(rx, rz, None);
        if self.regions.len() > REGIONS_MOST {
            trim_regions(&mut self.regions, |k| *k, rx, rz);
            self.region_clears += 1;
        }
        self.regions.insert((rx, rz), CachedRegion::from_items(list.clone()));
        list
    }

    /// Pre-build missing scatter variants `(rule_index, seed, want_fine)` in parallel on native
    /// targets (sequential on `wasm32`) and insert their `SparseVolume`, occupied-brick
    /// `VariantGrid`, and reduced `VariantCells` (`k = 2..=STAMP_MOST`) into the cache.
    pub fn warm_variants(&mut self, keys: &[(usize, i32, bool)]) {
        if self.spec.scatter.as_deref().is_none_or(|r| r.is_empty()) || keys.is_empty() {
            return;
        }
        let (missing_base, missing_fine) = self.variants_missing(keys);
        if missing_base.is_empty() && missing_fine.is_empty() {
            return;
        }
        let n_rules = self.spec.scatter.as_ref().map_or(0, |r| r.len());
        let inputs = self.variant_inputs();
        let inputs = &*inputs;
        let build_base = |r: usize, seed: i32| build_variant_base(inputs, r, seed);
        let build_fine = |r: usize, seed: i32| build_variant_fine(inputs, n_rules, r, seed);

        #[cfg(not(target_arch = "wasm32"))]
        let (built_base, built_fine): (Vec<_>, Vec<_>) = {
            use rayon::prelude::*;
            let b = missing_base
                .par_iter()
                .filter_map(|&(r, s)| build_base(r, s))
                .collect();
            let f = missing_fine
                .par_iter()
                .filter_map(|&(r, s)| build_fine(r, s))
                .collect();
            (b, f)
        };
        #[cfg(target_arch = "wasm32")]
        let (built_base, built_fine): (Vec<_>, Vec<_>) = (
            missing_base
                .iter()
                .filter_map(|&(r, s)| build_base(r, s))
                .collect(),
            missing_fine
                .iter()
                .filter_map(|&(r, s)| build_fine(r, s))
                .collect(),
        );

        for (k, entry) in built_base {
            self.variants.insert(k, entry);
        }
        for (k, entry) in built_fine {
            self.variants.insert(k, entry);
        }
    }

    /// The rules whose crowns are drawn in fronds near the eye (`bare`), before any node is made. Returns their crowns' entries by rule.
    pub fn set_bare(&mut self, bare: Vec<bool>) -> Vec<Option<u8>> {
        self.bare = bare;
        self.variant_inputs = None;
        let rules = self.spec.scatter.clone().unwrap_or_default();
        let crowns: Vec<Option<u8>> = rules
            .iter()
            .enumerate()
            .map(|(r, rule)| {
                let near = self.bare.get(r).copied().unwrap_or(false);
                near.then(|| self.build_rule_generator(rule, self.seed, false).ok().and_then(|(g, _)| g.crown())).flatten()
            })
            .collect();
        // (a rule without a crown of its own keeps its design)
        for (b, c) in self.bare.iter_mut().zip(&crowns) {
            *b &= c.is_some();
        }
        crowns
    }

    /// Remap fronded rules' coarse crown voxels (`orig -> alias`) so renderer crown flags stay isolated from
    /// non-fronded bushes/ferns that share the same material entry.
    pub fn set_crown_aliases(&mut self, aliases: Vec<Option<(u8, u8)>>) {
        self.crown_alias = aliases;
        self.variant_inputs = None;
        self.variants.clear();
    }

    /// What the far canopy and the default fronds read of each rule's trees (`None`: not a tree with a crown), from one design of each
    /// (its generator alone, no voxels), made once on the background threads.
    pub fn tree_traits(&mut self) -> Arc<Vec<Option<TreeTraits>>> {
        if let Some(t) = &self.tree_traits {
            return Arc::clone(t);
        }
        let rules = self.spec.scatter.clone().unwrap_or_default();
        let one = |r: usize| -> Option<TreeTraits> {
            let (built, dims) = self.build_rule_generator(&rules[r], self.seed, false).ok()?;
            Some(TreeTraits { crown: built.crown()?, needles: built.needles()?, profile: built.crown_profile()?, dims })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let all: Vec<Option<TreeTraits>> = {
            use rayon::prelude::*;
            crate::background::install(|| (0..rules.len()).into_par_iter().map(one).collect())
        };
        #[cfg(target_arch = "wasm32")]
        let all: Vec<Option<TreeTraits>> = (0..rules.len()).map(one).collect();
        let all = Arc::new(all);
        self.tree_traits = Some(Arc::clone(&all));
        all
    }

    /// The rules whose crowns the far canopy draws (the port's own, Session 39: nodes coarser than the stamping read no instance, and a
    /// forest seen to 14 km is millions of trees). A rule of trees placed by density gives the chance its crowns cover a column: its density
    /// times its crown's footprint, by its zone's weight there; its bases bounded as its instances' are, its crown's mean bottom and top
    /// over them.
    pub fn canopy_rules(&mut self) -> Vec<CanopyRule> {
        let traits = self.tree_traits();
        let Some(ref rules) = self.spec.scatter else {
            return Vec::new();
        };
        let scale = self.spec.scatter_scale.unwrap_or(1.0);
        let zones = self.probe.as_ref().map(|p| p.zones());
        let mut out = Vec::new();
        for (r, rule) in rules.iter().enumerate() {
            let Some(t) = traits.get(r).and_then(Option::as_ref) else {
                continue;
            };
            // (placed by points or around another rule's: not a forest's density)
            if rule.points.as_ref().is_some_and(|p| !p.is_empty()) || rule.around.is_some() || !(rule.density * scale > 0.0) {
                continue;
            }
            let zone = match (rule.zone.as_deref(), rule.outside.as_deref()) {
                (Some(z), _) => match zones.and_then(|m| m.index_of(z)) {
                    Some(k) => Some((k, false)),
                    // (no such zone: its weight 0 everywhere, none placed)
                    None => continue,
                },
                (None, Some(z)) => zones.and_then(|m| m.index_of(z)).map(|k| (k, true)),
                (None, None) => None,
            };
            let [area, bottom, top, width] = t.profile;
            // (a cluster keeps about half the share over its threshold)
            let kept = rule.cluster.as_ref().map_or(1.0, |c| 0.5 * (1.0 - c.threshold.unwrap_or(0.4)).clamp(0.0, 1.0));
            // (the ground its crowns cover as the stamping of level 7 draws them, where the canopy takes over: its cells of 1.28 m crowned
            // where a crown is in part, its footprint grown by its border, 4 × 0.9 × 1.28 m × its radius; measured on `mountains`' valley,
            // 15.4 % of the columns crowned at levels 5 and 6, 23.6 % at level 7, its footprint alone giving 12.4 %; with 0.75, the GPU's
            // level 8 crowned 21.1 % against level 7's 22.8 %, the image 2.5 % lighter past the seam)
            let seen = area + 4.0 * 0.9 * 1.28 * (area / std::f64::consts::PI).sqrt();
            let c = CanopyRule {
                rule_index: r,
                cover: rule.density * scale * seen * kept,
                base: [rule.above.map_or(-1e7, |a| (a * 100.0).floor()), rule.below.map_or(1e7, |b| (b * 100.0).ceil())],
                sink: (rule.sink.unwrap_or(0.0) * 100.0).ceil(),
                crown: [bottom.max(0.0), top.min(t.dims[1] as f64)],
                width,
                zone,
                entry: self.crown_alias.get(r).copied().flatten().map_or(t.crown, |(_, alias)| alias),
                max_dim: t.dims[0].max(t.dims[1]).max(t.dims[2]),
            };
            if c.cover > 0.0 && c.crown[0] < c.crown[1] {
                out.push(c);
            }
        }
        out
    }

    /// The fronds of a scene that gives no look of its own (`environment.foliage`): one shape a kind of crown, needles for a conifer's
    /// and leaves for the others, in its crown's colour, as `test-forest`'s are made from its palette (a leaf's 0.92 of it, its tip 1.3; a
    /// needle's 0.9, its tip 1.4); `None` without a tree. The port's own (Session 39): the oracle draws fronds only where a scene asks.
    pub fn default_foliage(&mut self) -> Option<crate::fronds::FoliageLook> {
        use crate::fronds::{FROND_SHAPES, FoliageLook, FrondShape, LeafKind};
        let traits = self.tree_traits();
        let rules = self.spec.scatter.as_ref()?;
        let mut shapes: Vec<FrondShape> = Vec::new();
        let mut kinds: Vec<(bool, [f64; 3])> = Vec::new();
        let mut map = rustc_hash::FxHashMap::default();
        for (r, rule) in rules.iter().enumerate() {
            let Some(t) = traits.get(r).and_then(Option::as_ref) else {
                continue;
            };
            let look = self.palette.look(self.palette.look_of(t.crown)).map_or([0.18, 0.32, 0.1], |l| l.color);
            // (the same kind and colour: the same shape; past the shapes' count, the nearest of the same kind)
            let near = |c: &[f64; 3]| (0..3).map(|a| (c[a] - look[a]).powi(2)).sum::<f64>();
            let at = match kinds.iter().position(|(n, c)| *n == t.needles && near(c) < 1e-6) {
                Some(i) => i,
                None if shapes.len() < FROND_SHAPES => {
                    let (k, tip, twig) = if t.needles { (0.9, 1.4, [0.12, 0.1, 0.06]) } else { (0.92, 1.3, [0.18, 0.13, 0.08]) };
                    let id = format!("{}-{}", if t.needles { "needles" } else { "leaves" }, shapes.len() + 1);
                    let shape = if t.needles {
                        FrondShape {
                            id,
                            twigs: Some(6),
                            fan: Some(0.6),
                            droop: Some(0.25),
                            leaves: Some(30),
                            length: Some(0.11),
                            width: Some(0.09),
                            angle: Some(55.0),
                            leaf: Some(LeafKind::Needle),
                            color: look.map(|v| (v * k).clamp(0.0, 1.0)),
                            tip: Some(look.map(|v| (v * tip).clamp(0.0, 1.0))),
                            twig: Some(twig),
                            size: Some(1.5),
                            planes: Some(2),
                            count: Some(3),
                            translucency: Some(0.25),
                            stiffness: Some(0.6),
                        }
                    } else {
                        FrondShape {
                            id,
                            twigs: Some(4),
                            fan: Some(0.7),
                            droop: Some(0.3),
                            leaves: Some(5),
                            length: Some(0.16),
                            width: Some(0.5),
                            angle: Some(45.0),
                            leaf: Some(LeafKind::Leaf),
                            color: look.map(|v| (v * k).clamp(0.0, 1.0)),
                            tip: Some(look.map(|v| (v * tip).clamp(0.0, 1.0))),
                            twig: Some(twig),
                            size: Some(1.6),
                            planes: Some(2),
                            count: Some(3),
                            translucency: Some(0.5),
                            stiffness: Some(0.45),
                        }
                    };
                    shapes.push(shape);
                    kinds.push((t.needles, look));
                    shapes.len() - 1
                }
                None => {
                    let same = |i: &usize| kinds[*i].0 == t.needles;
                    (0..kinds.len()).filter(same).min_by(|a, b| near(&kinds[*a].1).total_cmp(&near(&kinds[*b].1))).unwrap_or(0)
                }
            };
            let id = rule.id.clone().unwrap_or_else(|| r.to_string());
            map.insert(id, shapes[at].id.clone());
        }
        if shapes.is_empty() {
            return None;
        }
        Some(FoliageLook { shapes, rules: map, range: None, fade: None, sway: None, breeze: None, ao: None })
    }

    /// Has the rule a design of its own for the nodes of 1 and 2 cm?
    fn has_near_design(&self, rule_index: usize) -> bool {
        self.bare.get(rule_index).copied().unwrap_or(false) || self.spec.scatter.as_ref().is_some_and(|r| r[rule_index].fine.is_some())
    }

    /// What the variants' builds read, copied once (the spec, prefabs and palette do not change after the job is made; its
    /// exclusions, carves and craters, which do, are not read by them).
    fn variant_inputs(&mut self) -> Arc<VariantInputs> {
        if let Some(v) = &self.variant_inputs {
            return Arc::clone(v);
        }
        let mut cov_mask = cover_entries(&self.palette);
        for &(orig, alias) in self.crown_alias.iter().flatten() {
            cov_mask[alias as usize] = cov_mask[orig as usize];
        }
        let v = Arc::new(VariantInputs {
            spec: self.spec.clone(),
            prefabs: self.prefabs.clone(),
            palette: self.palette.clone(),
            cov_mask,
            cover_from: self.cover_from(),
            thin_max: self.spec.scatter_thin.unwrap_or(SCATTER_THIN),
            volumes: self.volumes.clone(),
            bare: self.bare.clone(),
            crown_alias: self.crown_alias.clone(),
        });
        self.variant_inputs = Some(Arc::clone(&v));
        v
    }

    /// The variants missing of `keys` (as `warm_variants`): the base designs and the fine ones.
    fn variants_missing(&self, keys: &[(usize, i32, bool)]) -> (Vec<(usize, i32)>, Vec<(usize, i32)>) {
        let Some(ref rules) = self.spec.scatter else {
            return (Vec::new(), Vec::new());
        };
        let n_rules = rules.len();
        let (mut base, mut fine) = (Vec::new(), Vec::new());
        let (mut seen_base, mut seen_fine) = (FxHashSet::default(), FxHashSet::default());
        for &(rule_index, seed, want_fine) in keys {
            if rule_index >= n_rules {
                continue;
            }
            let base_ready = self.variants.get(&(rule_index, seed)).is_some_and(|e| {
                e.volume.is_some() && e.grid.is_some() && e.levels.contains_key(&(1u32 << STAMP_MOST))
            });
            if !base_ready && seen_base.insert((rule_index, seed)) {
                base.push((rule_index, seed));
            }
            if want_fine && self.has_near_design(rule_index) {
                let fine_ready = self.variants.get(&(n_rules + rule_index, seed)).is_some_and(|e| e.volume.is_some());
                if !fine_ready && seen_fine.insert((rule_index, seed)) {
                    fine.push((rule_index, seed));
                }
            }
        }
        (base, fine)
    }

    /// The variants of `keys` ready, built on a thread of their own when missing (the oracle's generation workers build them):
    /// true once all are in the cache; false while they are built, the caller trying again at a later frame. A tree variant took
    /// 100 to 360 ms to build, which the frame that first met it waited for. On `wasm32`, built here (`warm_variants`).
    pub fn warm_variants_detached(&mut self, keys: &[(usize, i32, bool)]) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.warm_variants(keys);
            true
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            // (a reply arrived: into the cache)
            if let Some(slot) = &self.variant_job {
                let reply = slot.lock().map(|mut r| r.take()).unwrap_or_else(|mut e| e.get_mut().take());
                match reply {
                    Some(built) => {
                        for (k, entry) in built {
                            self.variants.insert(k, entry);
                        }
                        self.variant_job = None;
                    }
                    // (its thread gone without a reply)
                    None if Arc::strong_count(slot) == 1 => self.variant_job = None,
                    None => {}
                }
            }
            let (base, fine) = self.variants_missing(keys);
            if base.is_empty() && fine.is_empty() {
                return true;
            }
            // (one build at a time: these after it)
            if self.variant_job.is_some() {
                return false;
            }
            let inputs = self.variant_inputs();
            let n_rules = self.spec.scatter.as_ref().map_or(0, |r| r.len());
            let slot = Arc::new(std::sync::Mutex::new(None));
            let reply = Arc::clone(&slot);
            // (on the threads of what no frame waits for: on rayon's own pool, the physics' step waited behind the trees being built)
            crate::background::spawn(move || {
                use rayon::prelude::*;
                let mut built: Vec<_> = base.par_iter().filter_map(|&(r, s)| build_variant_base(&inputs, r, s)).collect();
                built.extend(fine.par_iter().filter_map(|&(r, s)| build_variant_fine(&inputs, n_rules, r, s)).collect::<Vec<_>>());
                if let Ok(mut r) = reply.lock() {
                    *r = Some(built);
                }
            });
            self.variant_job = Some(slot);
            false
        }
    }

    /// Are the volumes of variants `keys` made, by this job or by another of the scene's? The missing ones are made on threads of their
    /// own, false until they are (a tree's takes 100 to 800 ms, in the step that met it first). On `wasm32`, always true: made when read.
    pub fn volumes_ready(&mut self, keys: &[(usize, i32)]) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = keys;
            true
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            /// Volumes made at once, at most.
            const AT_ONCE: usize = 3;
            let held = |k: &(usize, i32)| self.variants.get(k).is_some_and(|e| e.volume.is_some()) || self.volumes.holds(&variant_name(k.0, k.1));
            let missing: rustc_hash::FxHashSet<(usize, i32)> = keys.iter().filter(|k| !held(k)).copied().collect();
            if missing.is_empty() {
                return true;
            }
            if self.volume_job.as_ref().is_some_and(|j| Arc::strong_count(j) > 1) {
                return false;
            }
            let inputs = self.variant_inputs();
            let busy = Arc::new(());
            for (r, seed) in missing.into_iter().take(AT_ONCE) {
                let (inputs, held) = (Arc::clone(&inputs), Arc::clone(&busy));
                std::thread::spawn(move || {
                    let _held = held;
                    let Some(rule) = inputs.spec.scatter.as_deref().and_then(|s| s.get(r)) else { return };
                    if let Ok((made, dims)) = build_rule_generator_static(rule, seed, false, &inputs.palette, &inputs.prefabs, &inputs.spec.models) {
                        let make = || SparseVolume::from_generator(IVec3::from_array(dims), &made, None);
                        inputs.volumes.get_or_make(&variant_name(r, seed), make);
                    }
                });
            }
            self.volume_job = Some(busy);
            false
        }
    }

    /// Build or fetch a variant's `1 cm` sparse volume.
    pub fn variant_volume(
        &mut self,
        rule_index: usize,
        seed: i32,
        fine: bool,
    ) -> Result<Arc<SparseVolume>, SceneError> {
        let rules = self
            .spec
            .scatter
            .as_ref()
            .ok_or_else(|| SceneError::validation("terrain has no scatter rules"))?;
        let near = fine && self.has_near_design(rule_index);
        let design_idx = if near { rules.len() + rule_index } else { rule_index };
        let key = (design_idx, seed);
        if let Some(entry) = self.variants.get(&key) {
            if let Some(ref v) = entry.volume {
                return Ok(Arc::clone(v));
            }
        }
        if near && self.bare.get(rule_index) == Some(&true) {
            let n_rules = rules.len();
            let inputs = self.variant_inputs();
            let (_, entry) = build_variant_fine(&inputs, n_rules, rule_index, seed).ok_or_else(|| SceneError::validation("a tree's near design failed"))?;
            let vol = entry.volume.clone().unwrap();
            self.variants.insert(key, entry);
            return Ok(vol);
        }
        let rule = rules[rule_index].clone();
        let (gen_obj, dims) = self.build_rule_generator(&rule, seed, fine)?;
        let vol = self
            .volumes
            .get_or_make(&variant_name(design_idx, seed), || SparseVolume::from_generator(IVec3::from_array(dims), &gen_obj, None));
        let entry = self.variants.entry(key).or_insert_with(|| VariantCacheEntry {
            dims,
            volume: None,
            levels: FxHashMap::default(),
            projections: FxHashMap::default(),
            grid: None,
        });
        entry.volume = Some(Arc::clone(&vol));
        Ok(vol)
    }

    /// Fetch crown frond anchors (`ANCHOR_WORDS = 12` floats each) for a tree variant (Phase 42.6).
    pub fn variant_anchors(&mut self, rule_index: usize, seed: i32) -> Option<Vec<f32>> {
        let key = (rule_index, seed);
        if let Some(a) = self.anchors.get(&key) {
            return a.clone();
        }
        let inputs = self.variant_inputs();
        let res = build_variant_anchors(&inputs, rule_index, seed);
        self.anchors.insert(key, res.clone());
        res
    }

    /// The anchors of variant `(rule_index, seed)` if they are made: `None` not yet, `Some(None)` the variant has none.
    pub fn anchors_held(&self, rule_index: usize, seed: i32) -> Option<Option<&[f32]>> {
        self.anchors.get(&(rule_index, seed)).map(|a| a.as_deref())
    }

    /// The anchors of `keys` made on a thread of their own (a variant's generator built without its voxels, a few ms each: the
    /// frame that first met a tree waited for them). True once all are held, false while they are made, the caller asking again at
    /// a later frame. On `wasm32`, one variant a call, here.
    pub fn warm_anchors_detached(&mut self, keys: &[(usize, i32)]) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(&(r, s)) = keys.iter().find(|k| !self.anchors.contains_key(k)) {
                self.variant_anchors(r, s);
            }
            keys.iter().all(|k| self.anchors.contains_key(k))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(slot) = &self.anchor_job {
                let reply = slot.lock().map(|mut r| r.take()).unwrap_or_else(|mut e| e.get_mut().take());
                match reply {
                    Some(made) => {
                        self.anchors.extend(made);
                        self.anchor_job = None;
                    }
                    // (its thread gone without a reply)
                    None if Arc::strong_count(slot) == 1 => self.anchor_job = None,
                    None => {}
                }
            }
            let mut missing: Vec<(usize, i32)> = keys.iter().copied().filter(|k| !self.anchors.contains_key(k)).collect();
            if missing.is_empty() {
                return true;
            }
            // (one thread at a time: these after it)
            if self.anchor_job.is_some() {
                return false;
            }
            missing.sort_unstable();
            missing.dedup();
            let inputs = self.variant_inputs();
            let slot = Arc::new(std::sync::Mutex::new(None));
            let reply = Arc::clone(&slot);
            std::thread::spawn(move || {
                let made: Vec<AnchorsOf> = missing.into_iter().map(|(r, s)| ((r, s), build_variant_anchors(&inputs, r, s))).collect();
                if let Ok(mut r) = reply.lock() {
                    *r = Some(made);
                }
            });
            self.anchor_job = Some(slot);
            false
        }
    }

    /// The scattered instances of the rules `want` whose foot is within `far` voxels of `(x, z)` (terrain voxels, horizontally), read
    /// from the regions already held (`GpuNodePool.table`: the tree's nodes there held them first). A region not held yet is placed
    /// here, `place` of them at most, the rules too small for `want` left out; returns how many are still missing.
    /// The exact test of `instances_in` (an occupied brick in the box) is not made: it builds the variants' volumes.
    pub fn instances_held(&mut self, x: f64, z: f64, far: f64, want: &[bool], place: usize, mut f: impl FnMut(&RegionInstance)) -> usize {
        let dims = self.rule_max_dims();
        let Some(least) = dims.iter().zip(want).filter(|&(_, &w)| w).map(|(&d, _)| d).min() else {
            return 0;
        };
        // (the regions held for the coarse levels leave out the rules under half a cell: `instances_for_batch`)
        let mut coarse: Vec<i32> = (4..=STAMP_MOST).map(|k| (1i32 << k) / 2).filter(|&d| d <= least).map(|d| lod_key(&dims, d)).collect();
        coarse.dedup();
        let span = (CHUNK_SIZE * 16) as f64;
        let at = |v: f64| (v / span).floor() as i32;
        let (mut placed, mut missing) = (0, 0);
        for rx in at(x - far)..=at(x + far) {
            for rz in at(z - far)..=at(z + far) {
                let mut key = coarse.iter().copied().find(|&d| self.lod_regions.contains_key(&(rx, rz, d)));
                if key.is_none() && !self.regions.contains_key(&(rx, rz)) {
                    if placed == place {
                        missing += 1;
                        continue;
                    }
                    placed += 1;
                    match coarse.last() {
                        Some(&d) => {
                            let mask: Vec<bool> = dims.iter().map(|&m| m >= d).collect();
                            let built = self.place_region(rx, rz, Some(&mask));
                            self.lod_regions.insert((rx, rz, d), CachedRegion::from_items(built));
                            key = Some(d);
                        }
                        None => {
                            let built = self.place_region(rx, rz, None);
                            self.regions.insert((rx, rz), CachedRegion::from_items(built));
                        }
                    }
                }
                let held = self.regions.get(&(rx, rz)).or_else(|| self.lod_regions.get(&(rx, rz, key?)));
                for s in held.iter().flat_map(|r| &r.items) {
                    if want.get(s.rule_index).copied().unwrap_or(false)
                        && hypot2(s.p[0] - x, s.p[2] - z) <= far
                        && !self.unstamped.contains(&s.id)
                    {
                        f(s);
                    }
                }
            }
        }
        missing
    }

    /// How far a scattered instance's matter reaches from its foot, at most (`instanceReach`, voxels).
    pub fn instance_reach(&mut self) -> f64 {
        if let Some(r) = self.scatter_reach {
            return r;
        }
        let mut reach = 0.0f64;
        if let Some(ref rules) = self.spec.scatter {
            for rule in rules {
                if let Ok(d) = self.rule_dims(rule, self.seed) {
                    reach = reach.max(hypot2(d[0] as f64, d[2] as f64));
                }
            }
        }
        self.scatter_reach = Some(reach);
        reach
    }

    /// Build or fetch a variant's occupied-brick boolean grid as a zero-copy shared `Arc`.
    pub fn variant_grid_arc(
        &mut self,
        rule_index: usize,
        seed: i32,
    ) -> Result<Arc<VariantGrid>, SceneError> {
        let key = (rule_index, seed);
        if let Some(g) = self.variants.get(&key).and_then(|e| e.grid.as_ref()) {
            return Ok(Arc::clone(g));
        }
        let vol = self.variant_volume(rule_index, seed, false)?;
        let n = [
            ((vol.dims.x + 15) >> 4) as usize,
            ((vol.dims.y + 15) >> 4) as usize,
            ((vol.dims.z + 15) >> 4) as usize,
        ];
        let mut a = vec![0u8; n[0] * n[1] * n[2]];
        for &bk in vol.bricks.keys() {
            let bx = bk.bx() as usize;
            let by = bk.by() as usize;
            let bz = bk.bz() as usize;
            a[bx + n[0] * (by + n[1] * bz)] = 1;
        }
        for (&bk, &m) in &vol.uniform {
            if m != 0 {
                let bx = bk.bx() as usize;
                let by = bk.by() as usize;
                let bz = bk.bz() as usize;
                a[bx + n[0] * (by + n[1] * bz)] = 1;
            }
        }
        let grid = Arc::new(VariantGrid { n, a });
        if let Some(e) = self.variants.get_mut(&key) {
            e.grid = Some(Arc::clone(&grid));
        }
        Ok(grid)
    }

    /// Build or fetch a variant's occupied-brick boolean grid.
    pub fn variant_grid(&mut self, rule_index: usize, seed: i32) -> Result<VariantGrid, SceneError> {
        self.variant_grid_arc(rule_index, seed)
            .map(|g| (*g).clone())
    }

    pub fn cover_from(&self) -> u32 {
        self.spec.scatter_cover.unwrap_or(SCATTER_COVER)
    }

    /// Reduced cells of size `s = 2^k` voxels for a variant (including Phase 41.4 projected coverage).
    pub fn variant_cells(
        &mut self,
        rule_index: usize,
        seed: i32,
        s: u32,
    ) -> Result<VariantCells, SceneError> {
        let key = (rule_index, seed);
        if let Some(c) = self.variants.get(&key).and_then(|e| e.levels.get(&s)) {
            return Ok(c.clone());
        }
        let k = s.trailing_zeros();
        if k <= 1 {
            let vol = self.variant_volume(rule_index, seed, false)?;
            let d = [
                ((vol.dims.x + 1) / 2) as usize,
                ((vol.dims.y + 1) / 2) as usize,
                ((vol.dims.z + 1) / 2) as usize,
            ];
            let mut cells = vec![0u8; d[0] * d[1] * d[2]];
            let mut half = [0u8; 512];
            for (&bk, b) in &vol.bricks {
                halve_brick(&b.cells, &mut half, thin_at(1), None);
                let (bx, by, bz) = (bk.bx() as usize, bk.by() as usize, bk.bz() as usize);
                for z in 0..8 {
                    for y in 0..8 {
                        for x in 0..8 {
                            let gx = bx * 8 + x;
                            let gy = by * 8 + y;
                            let gz = bz * 8 + z;
                            if gx < d[0] && gy < d[1] && gz < d[2] {
                                cells[gx + d[0] * (gy + d[1] * gz)] = half[x + 8 * (y + 8 * z)];
                            }
                        }
                    }
                }
            }
            for (&bk, &m) in &vol.uniform {
                if m == 0 {
                    continue;
                }
                let (bx, by, bz) = (bk.bx() as usize, bk.by() as usize, bk.bz() as usize);
                for z in 0..8 {
                    for y in 0..8 {
                        for x in 0..8 {
                            let gx = bx * 8 + x;
                            let gy = by * 8 + y;
                            let gz = bz * 8 + z;
                            if gx < d[0] && gy < d[1] && gz < d[2] {
                                cells[gx + d[0] * (gy + d[1] * gz)] = m;
                            }
                        }
                    }
                }
            }
            if let Some((orig, alias)) = self.crown_alias.get(rule_index).copied().flatten() {
                for c in &mut cells {
                    if *c == orig {
                        *c = alias;
                    }
                }
            }
            return Ok(VariantCells {
                dims: d,
                cells,
                chance: None,
            });
        }

        let finer = self.variant_cells(rule_index, seed, s / 2)?;
        let thin_max = self.spec.scatter_thin.unwrap_or(SCATTER_THIN);
        let thin = if k <= THIN_LEVEL as u32 {
            thin_at(k as u8)
        } else if k <= thin_max {
            ThinMode::Pair
        } else {
            ThinMode::Off
        };
        let mut cov_mask = cover_entries(&self.palette);
        for &(orig, alias) in self.crown_alias.iter().flatten() {
            cov_mask[alias as usize] = cov_mask[orig as usize];
        }
        let halved = halve_grid(
            &finer.cells,
            finer.dims,
            thin,
            Some(&cov_mask),
            k as i32,
            None,
            false,
        );
        let mut c = VariantCells {
            dims: halved.dims,
            cells: halved.cells,
            chance: None,
        };
        let cf = self.cover_from();
        if k == 2 && cf <= STAMP_MOST {
            let has_proj = self
                .variants
                .get(&key)
                .is_some_and(|e| e.projections.contains_key(&cf));
            if !has_proj {
                self.make_projection(rule_index, seed, cf, Some(&c));
            }
        }
        if k >= cf {
            self.project_cover(rule_index, seed, k, &mut c, &finer, &cov_mask);
        }
        if let Some(e) = self.variants.get_mut(&key) {
            e.levels.insert(s, c.clone());
        }
        Ok(c)
    }

    fn make_projection(
        &mut self,
        rule_index: usize,
        seed: i32,
        k: u32,
        given: Option<&VariantCells>,
    ) {
        let top = k.max(STAMP_MOST);
        let fine = match given {
            Some(g) => g.clone(),
            None => match self.variant_cells(rule_index, seed, 4) {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        let [x_dim, y_dim, z_dim] = fine.dims;
        let cells = &fine.cells;
        let mut ids = [0u8; 256];
        let mut entries = Vec::new();
        for &m in cells {
            if m != 0 && ids[m as usize] == 0 {
                entries.push(m);
                ids[m as usize] = entries.len() as u8;
            }
        }
        let key = (rule_index, seed);
        if entries.is_empty() {
            if let Some(e) = self.variants.get_mut(&key) {
                for j in k..=top {
                    e.projections.insert(j, None);
                }
            }
            return;
        }
        let mut sx = vec![0u8; y_dim * z_dim];
        let mut sy = vec![0u8; x_dim * z_dim];
        let mut sz = vec![0u8; x_dim * y_dim];
        let e0 = entries.len();
        let sh = k - 2;
        let r = 1usize << sh;
        let mut d = [
            (x_dim + r - 1) / r,
            (y_dim + r - 1) / r,
            (z_dim + r - 1) / r,
        ];
        let mut ax = vec![0u8; d[0] * y_dim * z_dim];
        let mut ay = vec![0u8; x_dim * d[1] * z_dim];
        let mut az = vec![0u8; x_dim * y_dim * d[2]];
        let mut hist = vec![0u32; d[0] * d[1] * d[2] * e0];
        let mut idx = 0;
        for z in 0..z_dim {
            for y in 0..y_dim {
                for x in 0..x_dim {
                    let m = cells[idx];
                    idx += 1;
                    if m == 0 {
                        continue;
                    }
                    let xk = x >> sh;
                    let yk = y >> sh;
                    let zk = z >> sh;
                    ax[xk + d[0] * (y + y_dim * z)] = 1;
                    ay[x + x_dim * (yk + d[1] * z)] = 1;
                    az[x + x_dim * (y + y_dim * zk)] = 1;
                    sx[y + y_dim * z] = 1;
                    sy[x + x_dim * z] = 1;
                    sz[x + x_dim * y] = 1;
                    hist[e0 * (xk + d[0] * (yk + d[1] * zk)) + (ids[m as usize] as usize - 1)] += 1;
                }
            }
        }
        let whole = [
            sx.iter().map(|&b| b as usize).sum(),
            sy.iter().map(|&b| b as usize).sum(),
            sz.iter().map(|&b| b as usize).sum(),
        ];

        for j in k..=top {
            let n = 1usize << (j - 2);
            let area = (n * n) as f64;
            let len = d[0] * d[1] * d[2];
            let mut o = vec![0u8; 3 * len];
            let mut entry = vec![0u8; len];
            let mut i = 0;
            for zk in 0..d[2] {
                for yk in 0..d[1] {
                    for xk in 0..d[0] {
                        let mut best = 0u8;
                        let mut most = 0u32;
                        for m in 0..e0 {
                            let h = hist[e0 * i + m];
                            if h > most {
                                most = h;
                                best = entries[m];
                            }
                        }
                        entry[i] = best;
                        if best != 0 {
                            let x0 = xk * n;
                            let y0 = yk * n;
                            let z0 = zk * n;
                            let x1 = x_dim.min(x0 + n);
                            let y1 = y_dim.min(y0 + n);
                            let z1 = z_dim.min(z0 + n);
                            let mut cx = 0u32;
                            let mut cy = 0u32;
                            let mut cz = 0u32;
                            for z in z0..z1 {
                                for y in y0..y1 {
                                    cx += ax[xk + d[0] * (y + y_dim * z)] as u32;
                                }
                            }
                            for z in z0..z1 {
                                for x in x0..x1 {
                                    cy += ay[x + x_dim * (yk + d[1] * z)] as u32;
                                }
                            }
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    cz += az[x + x_dim * (y + y_dim * zk)] as u32;
                                }
                            }
                            o[3 * i] = ((255.0 * cx as f64) / area).round() as u8;
                            o[3 * i + 1] = ((255.0 * cy as f64) / area).round() as u8;
                            o[3 * i + 2] = ((255.0 * cz as f64) / area).round() as u8;
                        }
                        i += 1;
                    }
                }
            }
            if let Some(e) = self.variants.get_mut(&key) {
                e.projections.insert(
                    j,
                    Some(Projection {
                        o,
                        entry,
                        whole,
                    }),
                );
            }
            if j == top {
                return;
            }
            let e_dims = [(d[0] + 1) / 2, (d[1] + 1) / 2, (d[2] + 1) / 2];
            let mut bx = vec![0u8; e_dims[0] * y_dim * z_dim];
            let mut by = vec![0u8; x_dim * e_dims[1] * z_dim];
            let mut bz = vec![0u8; x_dim * y_dim * e_dims[2]];
            let mut h2 = vec![0u32; e_dims[0] * e_dims[1] * e_dims[2] * e0];
            for q in 0..(y_dim * z_dim) {
                for x in 0..d[0] {
                    if ax[x + d[0] * q] != 0 {
                        bx[(x >> 1) + e_dims[0] * q] = 1;
                    }
                }
            }
            for z in 0..z_dim {
                for y in 0..d[1] {
                    for x in 0..x_dim {
                        if ay[x + x_dim * (y + d[1] * z)] != 0 {
                            by[x + x_dim * ((y >> 1) + e_dims[1] * z)] = 1;
                        }
                    }
                }
            }
            for z in 0..d[2] {
                for q in 0..(x_dim * y_dim) {
                    if az[q + x_dim * y_dim * z] != 0 {
                        bz[q + x_dim * y_dim * (z >> 1)] = 1;
                    }
                }
            }
            let mut ii = 0;
            for zk in 0..d[2] {
                for yk in 0..d[1] {
                    for xk in 0..d[0] {
                        let t = e0 * ((xk >> 1) + e_dims[0] * ((yk >> 1) + e_dims[1] * (zk >> 1)));
                        for m in 0..e0 {
                            h2[t + m] += hist[e0 * ii + m];
                        }
                        ii += 1;
                    }
                }
            }
            ax = bx;
            ay = by;
            az = bz;
            hist = h2;
            d = e_dims;
        }
    }

    fn project_cover(
        &mut self,
        rule_index: usize,
        seed: i32,
        k: u32,
        c: &mut VariantCells,
        finer: &VariantCells,
        light: &[u8; 256],
    ) {
        let key = (rule_index, seed);
        let has_proj = self
            .variants
            .get(&key)
            .is_some_and(|e| e.projections.contains_key(&k));
        if !has_proj {
            self.make_projection(rule_index, seed, k, None);
        }
        let (v_dims, proj) = {
            let Some(e) = self.variants.get_mut(&key) else {
                return;
            };
            (e.dims, e.projections.remove(&k).flatten())
        };
        let Some(p) = proj else {
            return;
        };
        let cell_size = (1u32 << k) as f64;
        if (v_dims[0].max(v_dims[2]) as f64)
            > self.spec.scatter_cover_cells.unwrap_or(SCATTER_COVER_CELLS) as f64 * cell_size
        {
            return;
        }
        let n = c.cells.len();
        let every = k > THIN_LEVEL as u32;
        let mut base = vec![0u8; n];
        let mut fixed = vec![0u8; n];
        for i in 0..n {
            let e = p.entry[i];
            if e == 0 {
                if c.cells[i] != 0 {
                    fixed[i] = 1;
                }
                continue;
            }
            if light[e as usize] == 0 && c.cells[i] != 0 && !every {
                fixed[i] = 1;
                continue;
            }
            let q = cover_chance(p.o[3 * i], p.o[3 * i + 1], p.o[3 * i + 2]);
            if q == 0 {
                c.cells[i] = 0;
                continue;
            }
            c.cells[i] = e;
            base[i] = q;
        }
        if (v_dims[0].max(v_dims[2]) as f64)
            >= self.spec.scatter_cover_core.unwrap_or(SCATTER_COVER_CORE) * cell_size
        {
            let mut core: Option<usize> = None;
            for i in 0..n {
                if base[i] != 0 && core.is_none_or(|best| base[i] > base[best]) {
                    core = Some(i);
                }
            }
            if let Some(ci) = core {
                fixed[ci] = 1;
                base[ci] = 0;
            }
        }
        let [dx, dy, dz] = c.dims;
        for z in 0..dz {
            for x in 0..dx {
                let mut above = 0u8;
                for y in (0..dy).rev() {
                    let i = x + dx * (y + dy * z);
                    if base[i] != 0 && light[c.cells[i] as usize] == 0 && base[i] < above {
                        if above == 255 {
                            fixed[i] = 1;
                            base[i] = 0;
                        } else {
                            base[i] = above;
                        }
                    }
                    if base[i] > above {
                        above = base[i];
                    }
                    if fixed[i] != 0 {
                        above = 255;
                    }
                }
            }
        }
        let below = drawn_silhouette(finer, (1u32 << (k - 3)) as f64);
        let want = [
            (p.whole[0] as f64).max(below[0]),
            (p.whole[1] as f64).max(below[1]),
            (p.whole[2] as f64).max(below[2]),
        ];
        let f = cover_scale(c.dims, &base, &fixed, (1u32 << (k - 2)) as f64, want);
        let mut chance = vec![255u8; n];
        let mut best = 0u8;
        for i in 0..n {
            if base[i] == 0 {
                continue;
            }
            let q = ((f * base[i] as f64).round() as i32).clamp(0, 255) as u8;
            if q == 0 {
                c.cells[i] = 0;
                continue;
            }
            if q < 255 {
                chance[i] = q;
                best = best.max(q);
            }
        }
        let least = self.spec.scatter_cover_least.unwrap_or(SCATTER_COVER_LEAST) as u8;
        if best != 0 && best < least {
            for i in 0..n {
                if chance[i] < 255 {
                    c.cells[i] = 0;
                    chance[i] = 255;
                }
            }
        }
        if chance.iter().any(|&q| q < 255) {
            c.chance = Some(chance);
        }
    }

    pub fn instance_touches(&mut self, inst: &RegionInstance, lo: [f64; 3], hi: [f64; 3]) -> bool {
        let Ok(g) = self.variant_grid_arc(inst.rule_index, inst.seed) else {
            return false;
        };
        let mut xs = [0.0f64; 4];
        let mut zs = [0.0f64; 4];
        let mut idx = 0;
        for &x in &[lo[0], hi[0]] {
            for &z in &[lo[2], hi[2]] {
                let dx = x - inst.p[0];
                let dz = z - inst.p[2];
                xs[idx] = inst.cos * dx - inst.sin * dz;
                zs[idx] = inst.sin * dx + inst.cos * dz;
                idx += 1;
            }
        }
        let min_x = xs.into_iter().fold(f64::INFINITY, f64::min);
        let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let min_z = zs.into_iter().fold(f64::INFINITY, f64::min);
        let max_z = zs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let bx0 = 0.max((min_x / 16.0).floor() as i32);
        let by0 = 0.max(((lo[1] - inst.p[1]) / 16.0).floor() as i32);
        let bz0 = 0.max((min_z / 16.0).floor() as i32);
        let bx1 = (((inst.dims[0] + 15) >> 4) - 1).min((max_x / 16.0).floor() as i32);
        let by1 = (((inst.dims[1] + 15) >> 4) - 1).min(((hi[1] - inst.p[1]) / 16.0).floor() as i32);
        let bz1 = (((inst.dims[2] + 15) >> 4) - 1).min((max_z / 16.0).floor() as i32);
        let [n0, n1, _] = g.n;
        for z in bz0..=bz1 {
            for y in by0..=by1 {
                for x in bx0..=bx1 {
                    if g.a[x as usize + n0 * (y as usize + n1 * z as usize)] != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Where a ray (terrain voxels, `dir` unit) meets the matter of instance `inst` within `end` voxels of `from`.
    pub fn instance_ray(&mut self, inst: &RegionInstance, from: [f64; 3], dir: [f64; 3], end: f64) -> Option<f64> {
        let (mut t0, mut t1) = (0.0f64, end);
        for a in 0..3 {
            if dir[a].abs() < 1e-12 {
                if from[a] < inst.lo[a] || from[a] > inst.hi[a] {
                    return None;
                }
                continue;
            }
            let (u, v) = ((inst.lo[a] - from[a]) / dir[a], (inst.hi[a] - from[a]) / dir[a]);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
        }
        if t0 > t1 {
            return None;
        }
        let volume = self.variant_volume(inst.rule_index, inst.seed, false).ok()?;
        let mut t = t0;
        while t <= t1 {
            let [x, y, z] = [0, 1, 2].map(|a| (from[a] + dir[a] * t).floor() as i32);
            if instance_cell(&volume, inst, x, y, z) != 0 {
                return Some(t);
            }
            t += 0.5;
        }
        None
    }

    /// The instance record of a scattered object stamped at `position`, `rotation` (world metres) with dimensions `dims`
    /// (`instanceOf`: as `instanceRegion` builds them; its column, index and threshold are not read by what uses it).
    #[allow(clippy::too_many_arguments)]
    pub fn instance_of(
        &self,
        id: &str,
        rule_index: usize,
        seed: i32,
        column: (i32, i32),
        position: [f64; 3],
        rotation: DQuat,
        dims: [i32; 3],
    ) -> RegionInstance {
        let o = self.spec.origin;
        let p = [(position[0] - o[0]) / 0.01, (position[1] - o[1]) / 0.01, (position[2] - o[2]) / 0.01];
        let (qy, qw) = (rotation.y, rotation.w);
        let cos = 1.0 - 2.0 * qy * qy;
        let sin = 2.0 * qy * qw;
        let (dx, dy, dz) = (dims[0] as f64, dims[1] as f64, dims[2] as f64);
        let xs = [0.0, cos * dx, sin * dz, cos * dx + sin * dz];
        let zs = [0.0, -sin * dx, cos * dz, -sin * dx + cos * dz];
        let min = |a: [f64; 4]| a.into_iter().fold(f64::INFINITY, f64::min);
        let max = |a: [f64; 4]| a.into_iter().fold(f64::NEG_INFINITY, f64::max);
        RegionInstance {
            id: id.to_string(),
            rule_index,
            col_x: column.0,
            col_z: column.1,
            index: 0,
            seed,
            threshold: 0,
            position,
            rotation,
            dims,
            p,
            cos,
            sin,
            lo: [p[0] + min(xs), p[1], p[2] + min(zs)],
            hi: [p[0] + max(xs) + 1.0, p[1] + dy, p[2] + max(zs) + 1.0],
        }
    }

    /// The level-0 bricks of the terrain (`[bx, by, bz]`) under the occupied bricks of instance `inst`'s variant, its rotated box per
    /// brick one voxel wider (`instanceBricks`): those its matter can reach (`TreeLod.unstamp`).
    pub fn instance_bricks(&mut self, inst: &RegionInstance) -> Result<Vec<[i32; 3]>, SceneError> {
        let v = self.variant_volume(inst.rule_index, inst.seed, false)?;
        let mut seen: FxHashSet<[i32; 3]> = FxHashSet::default();
        let mut out = Vec::new();
        let keys = v.bricks.keys().copied().chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| *k));
        for key in keys {
            let [bx, by, bz] = key.coords();
            let (mut x0, mut x1, mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for vx in [bx as f64 * 16.0, bx as f64 * 16.0 + 16.0] {
                for vz in [bz as f64 * 16.0, bz as f64 * 16.0 + 16.0] {
                    let x = inst.p[0] + inst.cos * vx + inst.sin * vz;
                    let z = inst.p[2] - inst.sin * vx + inst.cos * vz;
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    z0 = z0.min(z);
                    z1 = z1.max(z);
                }
            }
            let (xa, xb) = (((x0 - 1.0) / 16.0).floor() as i32, ((x1 + 1.0) / 16.0).floor() as i32);
            let ya = ((inst.p[1] + by as f64 * 16.0 - 1.0) / 16.0).floor() as i32;
            let yb = ((inst.p[1] + by as f64 * 16.0 + 17.0) / 16.0).floor() as i32;
            let (za, zb) = (((z0 - 1.0) / 16.0).floor() as i32, ((z1 + 1.0) / 16.0).floor() as i32);
            for z in za..=zb {
                for y in ya..=yb {
                    for x in xa..=xb {
                        if seen.insert([x, y, z]) {
                            out.push([x, y, z]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Return cached per-rule maximum voxel dimensions for coarse LOD filtering.
    pub fn rule_max_dims(&mut self) -> Vec<i32> {
        if let Some(ref c) = self.rule_max_dims_cache {
            return c.clone();
        }
        let dims = match self.spec.scatter {
            None => Vec::new(),
            Some(ref rules) => rules
                .iter()
                .map(|r| {
                    self.rule_dims(r, self.seed)
                        .map(|d| d[0].max(d[1]).max(d[2]))
                        .unwrap_or(64)
                })
                .collect(),
        };
        self.rule_max_dims_cache = Some(dims.clone());
        dims
    }

    /// Compute conservative vertical bands (`R.far[0..12]`, `terrain.ts:farBand`/`scatterBand` parity)
    /// for scatter rules omitted at each LOD level `k`, plus `(max_tall_voxels, max_sink_voxels)`.
    ///
    /// - Levels `k <= 3`: all scatter rules are stamped, so `bands[k] = None`.
    /// - Levels `4..=max_stamp_level`: rules with `max_dim < (1 << k) / 2` are omitted, so `bands[k]`
    ///   covers those omitted rules so `terrain_gen.wgsl` never classifies a node containing them as
    ///   surely empty (`st = 0`).
    /// - Levels `> max_stamp_level` and slot `11`: all scatter rules are omitted, so `bands[k]` covers
    ///   every active scatter rule.
    pub fn scatter_far_bands(&mut self, max_stamp_level: u8) -> ([Option<[f32; 4]>; 12], f64, f64) {
        let mut bands: [Option<[f32; 4]>; 12] = [None; 12];
        let Some(ref rules) = self.spec.scatter else {
            return (bands, 1600.0, 200.0);
        };
        if rules.is_empty() {
            return (bands, 1600.0, 200.0);
        }
        let scale = self.spec.scatter_scale.unwrap_or(1.0);
        struct RuleInfo {
            max_dim: i32,
            tall: f64,
            sink: f64,
            reach: f64,
            lo: f64,
            hi: f64,
        }
        let mut infos: Vec<RuleInfo> = Vec::new();
        let mut max_tall = 1600.0f64;
        let mut max_sink = 200.0f64;
        for rule in rules {
            let placed = rule.points.as_ref().is_some_and(|p| !p.is_empty());
            if !placed && !(rule.density * scale > 0.0) {
                continue;
            }
            let dims = self.rule_dims(rule, self.seed).unwrap_or([64, 64, 64]);
            let max_dim = dims[0].max(dims[1]).max(dims[2]);
            let mut lift = 0.0f64;
            let mut drop = 0.0f64;
            if let Some(ref pts) = rule.points {
                for p in pts {
                    if let Some(&l) = p.get(3) {
                        lift = lift.max((l * 100.0).ceil());
                        drop = drop.max((-l * 100.0).ceil());
                    }
                }
            }
            let tall = dims[1] as f64 + lift;
            let sink = (rule.sink.unwrap_or(0.0) * 100.0).ceil() + drop;
            let reach = ((dims[0] as f64).powi(2) + (dims[2] as f64).powi(2)).sqrt();
            let lo = if placed || rule.above.is_none() {
                -1e7
            } else {
                (rule.above.unwrap() * 100.0).floor() - 1.0
            };
            let hi = if placed || rule.below.is_none() {
                1e7
            } else {
                (rule.below.unwrap() * 100.0).ceil() + 1.0
            };
            max_tall = max_tall.max(tall);
            max_sink = max_sink.max(sink);
            infos.push(RuleInfo {
                max_dim,
                tall,
                sink,
                reach,
                lo,
                hi,
            });
        }
        if infos.is_empty() {
            return (bands, max_tall, max_sink);
        }

        for k in 0..12usize {
            let omit_all = k > max_stamp_level as usize || k == 11;
            let min_dim = if omit_all {
                i32::MAX
            } else if k <= 3 {
                0
            } else {
                (1i32 << k) / 2
            };
            if min_dim == 0 {
                continue;
            }
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut sink = 0.0f64;
            let mut tall = 0.0f64;
            let mut reach = 0.0f64;
            let mut any = false;
            for info in &infos {
                if !omit_all && info.max_dim >= min_dim {
                    continue;
                }
                any = true;
                lo = lo.min(info.lo);
                hi = hi.max(info.hi);
                sink = sink.max(info.sink);
                tall = tall.max(info.tall);
                reach = reach.max(info.reach);
            }
            if any && lo < hi {
                let half = if k < 11 { (1u64 << k) as f64 * 0.5 } else { 1024.0 };
                let reach_pad = if reach > half { (reach - half) * 0.75 } else { 0.0 };
                bands[k] = Some([
                    lo as f32,
                    hi as f32,
                    (sink + reach_pad + 1.0) as f32,
                    (tall + reach_pad + 1.0) as f32,
                ]);
            }
        }
        (bands, max_tall, max_sink)
    }

    /// The height an object stands at over (x, z): the relief's, where it is displaced its highest matter's.
    /// Where a plant stands at `(x, z)`: the relief's height, or what `stand_at` finds where it is displaced, looked for once by all the jobs
    /// of a scene.
    fn standing_height_ro(&self, x: f64, z: f64) -> Option<f64> {
        /// The heights a shard keeps at most (16 of them: 20 MB in all).
        const MOST: usize = 1 << 16;
        let o = self.spec.origin;
        let (wx, wz) = (((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor());
        let probe = self.probe.as_ref()?;
        if !probe.displaced_at(wx, wz) {
            return self.height_at_world(x, z);
        }
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let at = (wx as i32, wz as i32);
        let shard = &self.spec.made.stands[((at.0 >> 4) ^ (at.1 >> 4).wrapping_mul(7)) as usize & 15];
        let kept = || {
            let mut k = shard.lock().unwrap_or_else(|e| e.into_inner());
            if k.0 != self.relief_key {
                *k = (self.relief_key, FxHashMap::default());
            }
            k
        };
        let found = kept().1.get(&at).copied();
        let top = found.unwrap_or_else(|| {
            let top = probe.stand_at(wx, wz).ceil() as i32;
            let mut k = kept();
            if k.1.len() >= MOST {
                k.1.clear();
            }
            k.1.insert(at, top);
            top
        });
        (top > 0).then(|| o[1] + top as f64 * VOXEL)
    }

    fn standing_height(&mut self, x: f64, z: f64) -> Option<f64> {
        self.ensure_probe().ok()?;
        self.standing_height_ro(x, z)
    }

    /// Whether the terrain's displacement reaches a box of voxel columns (from its origin).
    pub fn displaced_over(&self, lo: [f64; 2], hi: [f64; 2]) -> bool {
        self.probe.as_ref().is_some_and(|p| p.displaced_over(lo[0], hi[0], lo[1], hi[1]))
    }

    fn pristine_height_ro(&self, x: f64, z: f64) -> Option<f64> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.probe.as_ref()?;
        let top = probe.height_at(wx, wz).ceil() as i32;
        if top > 0 {
            Some(o[1] + top as f64 * VOXEL)
        } else {
            None
        }
    }

    fn pristine_surface_ro(&self, x: f64, z: f64) -> Option<u8> {
        let o = self.spec.origin;
        let (cx, cz) = self.chunk_of(x, z);
        if !self.in_extent(cx, cz) {
            return None;
        }
        let wx = ((x - o[0]) * 100.0).floor();
        let wz = ((z - o[2]) * 100.0).floor();
        let probe = self.probe.as_ref()?;
        Some(probe.surface_at(wx, wz))
    }

    fn slope_within_ro(&self, range: [f64; 2], x: f64, z: f64) -> bool {
        let Some(e) = self.pristine_height_ro(x + 0.5, z) else {
            return false;
        };
        let Some(w) = self.pristine_height_ro(x - 0.5, z) else {
            return false;
        };
        let Some(n) = self.pristine_height_ro(x, z + 0.5) else {
            return false;
        };
        let Some(s) = self.pristine_height_ro(x, z - 0.5) else {
            return false;
        };
        let deg = hypot2(e - w, n - s).atan().to_degrees();
        deg >= range[0] && deg <= range[1]
    }

    fn surface_on_ro(&self, on: &[String], x: f64, z: f64) -> bool {
        let Some(m) = self.pristine_surface_ro(x, z) else {
            return false;
        };
        let Some(mat) = self.palette.material(m) else {
            return false;
        };
        let id = mat.id.as_str();
        let matter_id = self
            .palette
            .material(self.palette.matter_of(m))
            .map_or(id, |x| x.id.as_str());
        on.iter().any(|e| e == id || e == matter_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn place_one_ro(
        &self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        i: i32,
        x: f64,
        z: f64,
        yaw: f64,
        out: &mut Vec<ScatterInstance>,
    ) {
        let o = self.spec.origin;
        if self.excluded(x, z) {
            return;
        }
        if rule.zone.is_some() || rule.outside.is_some() {
            let zid = rule.zone.as_deref().or(rule.outside.as_deref()).unwrap();
            let w = self
                .probe
                .as_ref()
                .map(|p| p.zone_weight(zid, ((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()))
                .unwrap_or(0);
            let draw = (scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 31]) % 255) as u8;
            let ok = if rule.zone.is_some() { draw < w } else { draw >= w };
            if !ok {
                return;
            }
        }
        let variants = self.variant_count(rule);
        let pick = scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 7]);
        let seed = if variants > 0 {
            (scatter_mix(&[self.seed, r as i32 + 1, 1000 + (pick % variants) as i32]) & 0x7fff_ffff)
                as i32
        } else {
            (pick & 0x7fff_ffff) as i32
        };
        let Some(dims) = self.dims_of(r, rule, seed) else {
            return;
        };
        let clear_r = 1.5f64.min(0.0025 * dims[0].max(dims[2]) as f64);
        if self.cleared_ro(x, z, clear_r) {
            return;
        }
        let (mut x, mut z, mut yaw, mut foot) = (x, z, yaw, None);
        if let Some(l) = &rule.ledge {
            let Some((at, turned)) = self.ledge_near(l, pick, x, z) else {
                return;
            };
            (x, z, yaw, foot) = (at[0], at[2], turned, Some(at[1]));
        }
        // (where the relief is displaced, its top costs more to find than its slope and its matter)
        let first = self.probe.as_ref().is_some_and(|p| p.displaced_at(((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()));
        if first {
            if rule.cluster.is_some() && !self.clustered(rule, r, cx, cz, i, x, z) {
                return;
            }
            if let Some(sl) = rule.slope {
                if !self.slope_within_ro(sl, x, z) {
                    return;
                }
            }
            if let Some(ref on) = rule.on {
                if !self.surface_on_ro(on, x, z) {
                    return;
                }
            }
        }
        let rotation = yaw_dquat(yaw);
        let half = rotation * DVec3::new(dims[0] as f64 * 0.005, 0.0, dims[2] as f64 * 0.005);
        let mut position = [x - half.x, 0.0, z - half.z];
        let placed = place_on_surface(
            dims,
            &mut position,
            rotation,
            |px, pz| if foot.is_some() { foot } else { self.standing_height_ro(px, pz) },
            rule.place_mode.unwrap_or(PlaceMode::Centre),
            rule.sink.unwrap_or(0.0),
        );
        if !placed {
            return;
        }
        if let Some(probe) = self.probe.as_ref() {
            if probe.has_hollow() {
                let mut hollow = false;
                for [u, v] in [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                    let w = rotation
                        * DVec3::new(u * dims[0] as f64 * VOXEL, 0.0, v * dims[2] as f64 * VOXEL);
                    let wx = ((position[0] + w.x - o[0]) * 100.0).floor();
                    let wy = ((position[1] - o[1]) * 100.0).floor() - 3.0;
                    let wz = ((position[2] + w.z - o[2]) * 100.0).floor();
                    if probe.hollow_at(wx, wy, wz) {
                        hollow = true;
                        break;
                    }
                }
                if hollow {
                    return;
                }
            }
            if probe.built_at(((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor()) {
                return;
            }
        }
        if let Some(below) = rule.below {
            if position[1] - o[1] > below {
                return;
            }
        }
        if let Some(above) = rule.above {
            if position[1] - o[1] < above {
                return;
            }
        }
        if !first {
            if let Some(sl) = rule.slope {
                if !self.slope_within_ro(sl, x, z) {
                    return;
                }
            }
            if let Some(ref on) = rule.on {
                if !self.surface_on_ro(on, x, z) {
                    return;
                }
            }
        }
        if !first && rule.cluster.is_some() && !self.clustered(rule, r, cx, cz, i, x, z) {
            return;
        }
        out.push(ScatterInstance {
            rule_index: r,
            index: i,
            seed,
            position,
            rotation,
            dims,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_rule_ro(
        &self,
        rule: &ScatterRule,
        r: usize,
        cx: i32,
        cz: i32,
        hash: u32,
        expected: f64,
        out: &mut Vec<ScatterInstance>,
    ) {
        let o = self.spec.origin;
        let mut rng = Mulberry32::new(hash as i32);
        let mut n = expected.floor() as i32;
        if rng.next_f64() < expected - n as f64 {
            n += 1;
        }
        for i in 0..n {
            let u = rng.next_f64();
            let v = rng.next_f64();
            let yaw = rule.yaw.unwrap_or_else(|| rng.next_f64() * 360.0);
            self.place_one_ro(
                rule,
                r,
                cx,
                cz,
                i,
                o[0] + (cx as f64 + u) * CHUNK_METRES,
                o[2] + (cz as f64 + v) * CHUNK_METRES,
                yaw,
                out,
            );
        }
    }

    fn place_region_ro(&self, rx: i32, rz: i32, only: Option<&[bool]>) -> Vec<RegionInstance> {
        let Some(ref rules) = self.spec.scatter else {
            return Vec::new();
        };
        if rules.is_empty() {
            return Vec::new();
        }
        let scale = self.spec.scatter_scale.unwrap_or(1.0);
        let o = self.spec.origin;
        let mut local_parents: FxHashMap<(usize, i32, i32), Vec<ScatterInstance>> =
            FxHashMap::default();
        let mut list = Vec::new();
        let mut col_out = Vec::new();

        for cz in (rz * 16)..(rz * 16 + 16) {
            for cx in (rx * 16)..(rx * 16 + 16) {
                if !self.in_extent(cx, cz) {
                    continue;
                }
                col_out.clear();
                for (r, rule) in rules.iter().enumerate() {
                    if let Some(mask) = only {
                        if !mask.get(r).copied().unwrap_or(false) {
                            continue;
                        }
                    }
                    if let Some(ref a) = rule.around {
                        let Some(pr) = rules
                            .iter()
                            .position(|x| x.id.as_deref() == Some(a.rule.as_str()))
                        else {
                            continue;
                        };
                        if pr == r || rules[pr].around.is_some() {
                            continue;
                        }
                        let r0 = a.radius[0].max(0.0);
                        let r1 = a.radius[1].max(r0).min(CHILD_REACH);
                        let reach = (r1 / CHUNK_METRES).ceil() as i32;
                        let side = 2 * reach + 1;
                        let density = rule.density;
                        let expected = rules[pr].density * scale * CHUNK_METRES * CHUNK_METRES;
                        let whole = expected.floor() as i32;
                        let part = expected - whole as f64;
                        let base = scatter_mix(&[self.seed, pr as i32 + 1]);
                        for dz in -reach..=reach {
                            for dx in -reach..=reach {
                                let px = cx + dx;
                                let pz = cz + dz;
                                let h = mix_step(mix_step(base, px), pz);
                                if whole == 0 && !(first_random(h as i32) < part) {
                                    continue;
                                }
                                let parents =
                                    local_parents.entry((pr, px, pz)).or_insert_with(|| {
                                        let mut plist = Vec::new();
                                        if expected.floor() > 0.0
                                            || first_random(h as i32) < expected - expected.floor()
                                        {
                                            self.scatter_rule_ro(
                                                &rules[pr],
                                                pr,
                                                px,
                                                pz,
                                                h,
                                                expected,
                                                &mut plist,
                                            );
                                        }
                                        plist
                                    });
                                for p in parents.iter() {
                                    if p.index >= 1024 {
                                        continue;
                                    }
                                    let mut rng = Mulberry32::new(scatter_mix(&[
                                        self.seed,
                                        r as i32 + 1,
                                        px,
                                        pz,
                                        p.index + 0x7a11,
                                    ]) as i32);
                                    let half = p.rotation
                                        * DVec3::new(
                                            p.dims[0] as f64 * 0.005,
                                            0.0,
                                            p.dims[2] as f64 * 0.005,
                                        );
                                    let mx = p.position[0] + half.x;
                                    let mz = p.position[2] + half.z;
                                    let mut n = density.floor() as i32;
                                    if rng.next_f64() < density - n as f64 {
                                        n += 1;
                                    }
                                    for k in 0..n.min(255) {
                                        let angle = rng.next_f64() * 2.0 * std::f64::consts::PI;
                                        let dist = r0 + (r1 - r0) * rng.next_f64().sqrt();
                                        let yaw =
                                            rule.yaw.unwrap_or_else(|| rng.next_f64() * 360.0);
                                        let x = mx + js_cos(angle) * dist;
                                        let z = mz + js_sin(angle) * dist;
                                        if ((x - o[0]) / CHUNK_METRES).floor() as i32 != cx
                                            || ((z - o[2]) / CHUNK_METRES).floor() as i32 != cz
                                        {
                                            continue;
                                        }
                                        let idx = CHILD_BASE
                                            + (((dz + reach) * side + (dx + reach)) * 1024
                                                + p.index)
                                                * 256
                                            + k;
                                        self.place_one_ro(
                                            rule, r, cx, cz, idx, x, z, yaw, &mut col_out,
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let expected = rule.density * scale * CHUNK_METRES * CHUNK_METRES;
                    let base = scatter_mix(&[self.seed, r as i32 + 1]);
                    let h = mix_step(mix_step(base, cx), cz);
                    let whole = expected.floor() as i32;
                    let part = expected - whole as f64;
                    if whole == 0 && !(first_random(h as i32) < part) {
                        continue;
                    }
                    self.scatter_rule_ro(rule, r, cx, cz, h, expected, &mut col_out);
                }
                if let Some(pts) = self.point_columns.as_ref().and_then(|m| m.get(&(cx, cz))) {
                    for &(r, k) in pts {
                        if let Some(mask) = only {
                            if !mask.get(r).copied().unwrap_or(false) {
                                continue;
                            }
                        }
                        let rule = &rules[r];
                        let p = &rule.points.as_ref().unwrap()[k];
                        let i = POINT_BASE + k as i32;
                        let variants = self.variant_count(rule);
                        let pick = scatter_mix(&[self.seed, r as i32 + 1, cx, cz, i + 7]);
                        let seed = if variants > 0 {
                            (scatter_mix(&[
                                self.seed,
                                r as i32 + 1,
                                1000 + (pick % variants) as i32,
                            ]) & 0x7fff_ffff) as i32
                        } else {
                            (pick & 0x7fff_ffff) as i32
                        };
                        let Ok(dims) = self.rule_dims(rule, seed) else {
                            continue;
                        };
                        let (mut at, mut yaw, mut foot) = ([p[0], p[1]], p.get(2).copied().unwrap_or(0.0), None);
                        if let Some(l) = &rule.ledge {
                            let Some((f, turned)) = self.ledge_near(l, pick, p[0], p[1]) else {
                                continue;
                            };
                            (at, yaw, foot) = ([f[0], f[2]], turned, Some(f[1]));
                        }
                        let rotation = yaw_dquat(yaw);
                        let half = rotation
                            * DVec3::new(dims[0] as f64 * 0.005, 0.0, dims[2] as f64 * 0.005);
                        let mut position = [at[0] - half.x, 0.0, at[1] - half.z];
                        if !place_on_surface(
                            dims,
                            &mut position,
                            rotation,
                            |px, pz| if foot.is_some() { foot } else { self.standing_height_ro(px, pz) },
                            rule.place_mode.unwrap_or(PlaceMode::Centre),
                            rule.sink.unwrap_or(0.0),
                        ) {
                            continue;
                        }
                        position[1] += p.get(3).copied().unwrap_or(0.0);
                        col_out.push(ScatterInstance {
                            rule_index: r,
                            index: i,
                            seed,
                            position,
                            rotation,
                            dims,
                        });
                    }
                }
                for s in &col_out {
                    let snap = |v: f64, orig: f64| -> f64 {
                        let w = (v - orig) / VOXEL;
                        let r = w.round();
                        if (w - r).abs() < 1e-6 { r } else { w }
                    };
                    let p = [
                        snap(s.position[0], o[0]),
                        snap(s.position[1], o[1]),
                        snap(s.position[2], o[2]),
                    ];
                    let qy = s.rotation.y;
                    let qw = s.rotation.w;
                    let cos = 1.0 - 2.0 * qy * qy;
                    let sin = 2.0 * qy * qw;
                    let [dx, dy, dz] = [s.dims[0] as f64, s.dims[1] as f64, s.dims[2] as f64];
                    let xs = [0.0, cos * dx, sin * dz, cos * dx + sin * dz];
                    let zs = [0.0, -sin * dx, cos * dz, -sin * dx + cos * dz];
                    let min_x = xs.into_iter().fold(f64::INFINITY, f64::min);
                    let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    let min_z = zs.into_iter().fold(f64::INFINITY, f64::min);
                    let max_z = zs.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    let id = self.instance_id(s.rule_index, cx, cz, s.index);
                    let threshold = instance_threshold(s.rule_index as i32, cx, cz, s.index);
                    list.push(RegionInstance {
                        id,
                        rule_index: s.rule_index,
                        col_x: cx,
                        col_z: cz,
                        index: s.index,
                        seed: s.seed,
                        threshold,
                        position: s.position,
                        rotation: s.rotation,
                        dims: s.dims,
                        p,
                        cos,
                        sin,
                        lo: [p[0] + min_x, p[1], p[2] + min_z],
                        hi: [p[0] + max_x + 1.0, p[1] + dy, p[2] + max_z + 1.0],
                    });
                }
            }
        }
        list
    }

    /// Pre-populate all uncached scatter regions touched by a batch of `(lo, hi, min_dim)` LOD
    /// queries in parallel across CPU cores (`rayon` on native targets, sequential on `wasm32`).
    pub fn warm_regions_lod(&mut self, queries: &[([f64; 3], [f64; 3], i32)]) {
        let asks = self.regions_missing(queries);
        let placed = self.place_regions(&asks);
        self.take_regions(placed);
    }

    /// The regions those queries read that are not there yet.
    pub fn regions_missing(&mut self, queries: &[([f64; 3], [f64; 3], i32)]) -> RegionAsks {
        if queries.is_empty()
            || self.spec.scatter.as_deref().is_none_or(|s| s.is_empty())
        {
            return RegionAsks::default();
        }
        let max_dims = self.rule_max_dims();
        let n_rules = max_dims.len();
        let span = (CHUNK_SIZE * 16) as f64;

        let mut missing_full: Vec<(i32, i32)> = Vec::new();
        let mut seen_full = FxHashSet::default();
        let mut missing_lod: Vec<(i32, i32, i32, Vec<bool>)> = Vec::new();
        let mut seen_lod = FxHashSet::default();

        for &(lo, hi, asked_dim) in queries {
            // (the levels that read the same rules share their regions: keyed by the least of those rules' dimensions)
            let min_dim = lod_key(&max_dims, asked_dim);
            let mut mask = vec![false; n_rules];
            let mut reach = 0.0f64;
            let mut any = false;
            let mut all_rules = true;
            for i in 0..n_rules {
                if max_dims[i] >= min_dim {
                    mask[i] = true;
                    any = true;
                    reach = reach.max(max_dims[i] as f64 * 1.42);
                } else {
                    all_rules = false;
                }
            }
            if !any {
                continue;
            }
            let rz0 = ((lo[2] - reach) / span).floor() as i32;
            let rz1 = ((hi[2] + reach) / span).floor() as i32;
            let rx0 = ((lo[0] - reach) / span).floor() as i32;
            let rx1 = ((hi[0] + reach) / span).floor() as i32;
            for rz in rz0..=rz1 {
                for rx in rx0..=rx1 {
                    if self.regions.contains_key(&(rx, rz)) {
                        continue;
                    }
                    if all_rules {
                        if seen_full.insert((rx, rz)) {
                            missing_full.push((rx, rz));
                        }
                    } else if !self.lod_regions.contains_key(&(rx, rz, min_dim))
                        && seen_lod.insert((rx, rz, min_dim))
                    {
                        missing_lod.push((rx, rz, min_dim, mask.clone()));
                    }
                }
            }
        }
        RegionAsks { full: missing_full, lod: missing_lod }
    }

    /// Those regions placed, in parallel: by this job or another of the same terrain on a thread of its own (the same draws, the same
    /// objects), given back by [`Self::take_regions`].
    pub fn place_regions(&mut self, asks: &RegionAsks) -> PlacedRegions {
        let RegionAsks { full: missing_full, lod: missing_lod } = asks;
        if missing_full.is_empty() && missing_lod.is_empty() {
            return PlacedRegions::default();
        }
        let _ = self.warm_probe();
        self.ensure_clearings();
        self.ensure_point_columns();

        #[cfg(not(target_arch = "wasm32"))]
        let (built_full, built_lod): (Vec<_>, Vec<_>) = {
            use rayon::prelude::*;
            let bf = missing_full
                .par_iter()
                .map(|&(rx, rz)| ((rx, rz), CachedRegion::from_items(self.place_region_ro(rx, rz, None))))
                .collect();
            let bl = missing_lod
                .par_iter()
                .map(|(rx, rz, md, mask)| ((*rx, *rz, *md), CachedRegion::from_items(self.place_region_ro(*rx, *rz, Some(mask)))))
                .collect();
            (bf, bl)
        };
        #[cfg(target_arch = "wasm32")]
        let (built_full, built_lod): (Vec<_>, Vec<_>) = (
            missing_full
                .iter()
                .map(|&(rx, rz)| ((rx, rz), CachedRegion::from_items(self.place_region_ro(rx, rz, None))))
                .collect(),
            missing_lod
                .iter()
                .map(|(rx, rz, md, mask)| ((*rx, *rz, *md), CachedRegion::from_items(self.place_region_ro(*rx, *rz, Some(mask)))))
                .collect(),
        );

        PlacedRegions { full: built_full, lod: built_lod }
    }

    /// The regions placed kept where the queries read them.
    pub fn take_regions(&mut self, placed: PlacedRegions) {
        let PlacedRegions { full: built_full, lod: built_lod } = placed;
        // (trimmed around the regions arriving, which the batches asking for them read)
        let centre = |keys: &mut dyn Iterator<Item = (i32, i32)>| {
            let (mut n, mut x, mut z) = (0i64, 0i64, 0i64);
            for (a, b) in keys {
                n += 1;
                x += a as i64;
                z += b as i64;
            }
            ((x / n.max(1)) as i32, (z / n.max(1)) as i32)
        };
        if self.regions.len() + built_full.len() > REGIONS_MOST {
            let (cx, cz) = centre(&mut built_full.iter().map(|(k, _)| *k));
            trim_regions(&mut self.regions, |k| *k, cx, cz);
            self.region_clears += 1;
        }
        for (k, v) in built_full {
            self.regions.insert(k, v);
        }
        if self.lod_regions.len() + built_lod.len() > REGIONS_MOST {
            let (cx, cz) = centre(&mut built_lod.iter().map(|(k, _)| (k.0, k.1)));
            trim_regions(&mut self.lod_regions, |k| (k.0, k.1), cx, cz);
            self.region_clears += 1;
        }
        for (k, v) in built_lod {
            self.lod_regions.insert(k, v);
        }
    }

    /// The regions held, whole and of the coarse levels' rules.
    pub fn regions_held(&self) -> (usize, usize) {
        (self.regions.len(), self.lod_regions.len())
    }

    /// The instances that `instances_in_lod_each` gives, cloned; `exact_touch`: those with an occupied brick in the box alone.
    pub fn instances_in_lod(
        &mut self,
        lo: [f64; 3],
        hi: [f64; 3],
        min_dim: i32,
        exact_touch: bool,
    ) -> Vec<RegionInstance> {
        let mut candidates = Vec::new();
        self.instances_in_lod_each(lo, hi, min_dim, |s| candidates.push(s.clone()));
        if exact_touch && !candidates.is_empty() {
            candidates.retain(|s| self.instance_touches(s, lo, hi));
        }
        candidates
    }

    /// Coarse-aware scatter query: skips rules whose largest dimension is well below `min_dim`,
    /// borrows cached regions zero-copy with AABB early-out, and skips fine 1 cm `variant_grid`
    /// checks at coarse LODs; each instance given to `f`, never cloned (Session 39: the clones, a `String` each, took 6 to 8 ms of a frame
    /// generating 1 024 nodes).
    pub fn instances_in_lod_each(
        &mut self,
        lo: [f64; 3],
        hi: [f64; 3],
        min_dim: i32,
        mut f: impl FnMut(&RegionInstance),
    ) {
        let Some(ref rules) = self.spec.scatter else {
            return;
        };
        if rules.is_empty() {
            return;
        }
        let n_rules = rules.len();
        let max_dims = self.rule_max_dims();
        let min_dim = lod_key(&max_dims, min_dim);
        let mut mask = vec![false; n_rules];
        let mut reach = 0.0f64;
        for i in 0..n_rules {
            if max_dims[i] >= min_dim {
                mask[i] = true;
                reach = reach.max(max_dims[i] as f64 * 1.42);
            }
        }
        if !mask.iter().any(|&keep| keep) {
            return;
        }
        let span = (CHUNK_SIZE * 16) as f64;
        let rz0 = ((lo[2] - reach) / span).floor() as i32;
        let rz1 = ((hi[2] + reach) / span).floor() as i32;
        let rx0 = ((lo[0] - reach) / span).floor() as i32;
        let rx1 = ((hi[0] + reach) / span).floor() as i32;
        let all_rules = mask.iter().all(|&keep| keep);

        // Ensure any uncached regions touched by this query are populated once.
        for rz in rz0..=rz1 {
            for rx in rx0..=rx1 {
                if self.regions.contains_key(&(rx, rz)) {
                    continue;
                }
                if all_rules {
                    let built = self.place_region(rx, rz, None);
                    if self.regions.len() > REGIONS_MOST {
                        trim_regions(&mut self.regions, |k| *k, rx, rz);
                        self.region_clears += 1;
                    }
                    self.regions.insert((rx, rz), CachedRegion::from_items(built));
                } else if !self.lod_regions.contains_key(&(rx, rz, min_dim)) {
                    let built = self.place_region(rx, rz, Some(&mask));
                    if self.lod_regions.len() > REGIONS_MOST {
                        trim_regions(&mut self.lod_regions, |k| (k.0, k.1), rx, rz);
                        self.region_clears += 1;
                    }
                    self.lod_regions.insert((rx, rz, min_dim), CachedRegion::from_items(built));
                }
            }
        }

        // Zero-copy spatially indexed read over cached regions (16x16 XZ buckets -> ~15 items
        // tested per fine brick instead of scanning 5,000+ region instances).
        for rz in rz0..=rz1 {
            for rx in rx0..=rx1 {
                let (entry, filter_mask) = if let Some(full) = self.regions.get(&(rx, rz)) {
                    (full, !all_rules)
                } else if let Some(lod) = self.lod_regions.get(&(rx, rz, min_dim)) {
                    (lod, false)
                } else {
                    continue;
                };
                entry.for_each_candidate(lo, hi, |s| {
                    if filter_mask && !mask.get(s.rule_index).copied().unwrap_or(false) {
                        return;
                    }
                    if s.lo[0] < hi[0]
                        && s.hi[0] > lo[0]
                        && s.lo[1] < hi[1]
                        && s.hi[1] > lo[1]
                        && s.lo[2] < hi[2]
                        && s.hi[2] > lo[2]
                        && (self.unstamped.is_empty() || !self.unstamped.contains(&s.id))
                    {
                        f(s);
                    }
                });
            }
        }
    }

    pub fn instances_in(&mut self, lo: [f64; 3], hi: [f64; 3]) -> Vec<RegionInstance> {
        let reach = self.instance_reach();
        let span = (CHUNK_SIZE * 16) as f64;
        let rz0 = ((lo[2] - reach) / span).floor() as i32;
        let rz1 = ((hi[2] + reach) / span).floor() as i32;
        let rx0 = ((lo[0] - reach) / span).floor() as i32;
        let rx1 = ((hi[0] + reach) / span).floor() as i32;
        let mut out = Vec::new();
        for rz in rz0..=rz1 {
            for rx in rx0..=rx1 {
                if !self.regions.contains_key(&(rx, rz)) {
                    let built = self.place_region(rx, rz, None);
                    if self.regions.len() > REGIONS_MOST {
                        trim_regions(&mut self.regions, |k| *k, rx, rz);
                        self.region_clears += 1;
                    }
                    self.regions.insert((rx, rz), CachedRegion::from_items(built));
                }
                if let Some(entry) = self.regions.get(&(rx, rz)) {
                    entry.for_each_candidate(lo, hi, |s| {
                        if s.lo[0] < hi[0]
                            && s.hi[0] > lo[0]
                            && s.lo[1] < hi[1]
                            && s.hi[1] > lo[1]
                            && s.lo[2] < hi[2]
                            && s.hi[2] > lo[2]
                            && !self.unstamped.contains(&s.id)
                        {
                            out.push(s.clone());
                        }
                    });
                }
            }
        }
        if !out.is_empty() {
            out.retain(|s| self.instance_touches(s, lo, hi));
        }
        out
    }

    /// Conservative structure classification of brick-tree node `(k, bx, by, bz)`.
    pub fn node_structure(
        &mut self,
        k: u32,
        bx: i32,
        by: i32,
        bz: i32,
        outside: bool,
    ) -> Result<i32, SceneError> {
        let across = self.across_extent(k, bx, bz);
        if across == 0 {
            return Ok(0);
        }
        let cx = bx.div_euclid(4);
        let cz = bz.div_euclid(4);
        let x = (bx - 4 * cx) * 16;
        let z = (bz - 4 * cz) * 16;
        let relief = self.tree_relief(k, cx, cz)?;
        let (mut st, _span) = relief.surely_with_span(
            IVec3::new(x, by * 16, z),
            IVec3::new(x + 16, by * 16 + 16, z + 16),
            outside,
            true,
        );
        let size = (16i64 << k) as f64;
        let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
        let hi = [lo[0] + size, lo[1] + size, lo[2] + size];
        if st != 0 && !self.craters.is_empty() {
            let c = self.craters.touch(lo, hi, None, 0);
            if c == ACROSS {
                return Ok(-1);
            }
            if c == INSIDE {
                st = 0;
            }
        }
        if (st > 0 || st == -3) && across < 0 {
            return Ok(-1);
        }
        if (st >= 0 || st == -3) && !self.carves.is_empty() {
            let s = 1i32 << k;
            if let Some(c) = carve_ranges(
                &self.carves,
                self.spec.origin,
                cx * CHUNK_SIZE * s,
                cz * CHUNK_SIZE * s,
                CHUNK_SIZE as usize,
                CHUNK_SIZE as usize,
                s,
                0,
            ) {
                for zz in z..(z + 16) {
                    for xx in x..(x + 16) {
                        let i = (xx + CHUNK_SIZE * zz) as usize;
                        if c.lo[i] < by * 16 + 16 && c.hi[i] > by * 16 {
                            return Ok(-1);
                        }
                    }
                }
            }
        }
        if (st >= 0 || st == -3)
            && self.spec.scatter.as_ref().is_some_and(|s| !s.is_empty())
            && k <= STAMP_MOST
            && !self.instances_in(lo, hi).is_empty()
        {
            return Ok(-1);
        }
        Ok(st)
    }

    /// Column `(cx, cz)`'s own relief at 1 cm (`ChunkJob.relief`): its range, its caves' depth, the matter under it; a column made
    /// over any span of it by `with_offset`, the relief made once.
    pub fn column_relief(&mut self, cx: i32, cz: i32) -> Result<TerrainGenerator, SceneError> {
        if let Some(g) = self.column_reliefs.get(&(cx, cz)) {
            return Ok(g.clone());
        }
        let tp = self.terrain_params()?;
        let mut ctx = GeneratorContext::simple(
            self.seed,
            &self.palette,
            self.spec.material.as_deref().unwrap_or("sand"),
            &self.prefabs,
        );
        ctx.offset = [cx * CHUNK_SIZE, 0, cz * CHUNK_SIZE];
        ctx.snow = Some(Arc::clone(&self.snow));
        ctx.resolved_grids = Some(&self.spec.resolved_grids);
        ctx.parts = self.parts.clone();
        let tg = TerrainGenerator::new(&tp, [CHUNK_SIZE, 16, CHUNK_SIZE], &ctx)?;
        self.keep_parts(&tg);
        // (displaced, a relief holds 200 KB of its rock's table: those of a thread's columns under way, not of all it has made)
        if self.column_reliefs.len() > if tg.is_displaced() { 32 } else { 256 } {
            self.column_reliefs.clear();
        }
        self.column_reliefs.insert((cx, cz), tg.clone());
        Ok(tg)
    }

    /// The terrain's blocks (`spec.blocks`): a column's depth under its relief, its headroom over it, how far under the origin
    /// it may go (a multiple of a block); none without them.
    fn column_blocks(&self) -> Option<(i32, i32, i32)> {
        let b = self.spec.blocks.as_ref()?;
        let below = b.below.unwrap_or(0).max(0);
        Some((
            b.depth.unwrap_or(128),
            b.headroom.unwrap_or(64),
            (below + CHUNK_SIZE - 1) / CHUNK_SIZE * CHUNK_SIZE,
        ))
    }

    /// The lowest height (voxels) a `replace` placement carves into column `(cx, cz)`, if any.
    fn carved_low(&self, cx: i32, cz: i32) -> Option<i32> {
        if self.carves.is_empty() {
            return None;
        }
        let c = carve_ranges(&self.carves, self.spec.origin, cx * CHUNK_SIZE, cz * CHUNK_SIZE, CHUNK_SIZE as usize, CHUNK_SIZE as usize, 1, 0)?;
        c.lo.iter().zip(&c.hi).filter(|(lo, hi)| hi > lo).map(|(lo, _)| *lo).min()
    }

    /// Vertical extent `(base, height)` (voxels from the terrain's origin) of column `(cx, cz)` as generated (`ChunkJob.extent`): the
    /// whole terrain height without `blocks`; with them, whole 64³ blocks around its relief (its headroom over the highest, its
    /// depth under the lowest, under a placement carved into it) and down to the bottom of its caves (`MAX_COLUMN` at most, its
    /// top kept), never under the terrain's floor. A column grows beyond it when dug. `shallow`: as if it held no cave.
    pub fn column_extent(&mut self, cx: i32, cz: i32, shallow: bool) -> Result<(i32, i32), SceneError> {
        let Some((depth, headroom, below)) = self.column_blocks() else {
            return Ok((0, self.spec.height));
        };
        let relief = self.column_relief(cx, cz)?;
        let [lowest, highest] = relief.range();
        let low = self.carved_low(cx, cz).map_or(lowest, |c| lowest.min(c as f64));
        const B: i32 = CHUNK_SIZE;
        let snow_d = self.snow.depth();
        let snow = if snow_d > 0.0 { snow_d * 1.45 + 1.0 } else { 0.0 };
        let c1 = (((highest + headroom as f64 + snow) / B as f64).ceil() as i32).max(1);
        // (with caves, down to the lowest block that may hold one here, and a block of rock under it: every column down to the
        // caves' depth, cave or not, cost its blocks to generate and to collide; the caves' depth counts from the local surface)
        let reach = depth.max(relief.overhang_depth());
        let cave_depth = relief.depth();
        let deeper = if cave_depth > 0.0 { cave_depth + B as f64 } else { 0.0 };
        let deepest = ((low - (reach as f64).max(deeper)) / B as f64).floor() as i32;
        let caves = if cave_depth > 0.0 && !shallow {
            self.cave_floor(cx, cz, deepest, (low / B as f64).floor() as i32)?
        } else {
            None
        };
        let near = ((low - reach as f64) / B as f64).floor() as i32;
        let c0 = (-below / B)
            .max(deepest)
            .max(near.min(caves.map_or(i32::MAX, |c| c - 1)))
            .max(c1 - COLUMN_MOST / B);
        Ok((c0 * B, (c1 - c0) * B))
    }

    /// The lowest 64³ block (index, from the terrain's origin) of column `(cx, cz)` in `[from, to)` that may hold a cave, by the
    /// relief's sure bound (as for the tree's nodes, sure at every finer scale: never a cave left out), or none
    /// (`ChunkJob.caveFloor`): its own generator at cells of `2^CAVE_LEVEL` voxels, shared by the columns it covers (one per column at
    /// 1 cm cost more than the blocks it saved), probed by sub-blocks of `CAVE_PROBE`³ voxels. Kept per column.
    fn cave_floor(&mut self, cx: i32, cz: i32, from: i32, to: i32) -> Result<Option<i32>, SceneError> {
        if let Some(&f) = self.cave_floors.get(&(cx, cz, from, to)) {
            return Ok(f);
        }
        let s = 1i32 << CAVE_LEVEL;
        let rx = cx.div_euclid(s);
        let rz = cz.div_euclid(s);
        let inside = std::mem::replace(&mut self.inside, false);
        let g = self.tree_relief(CAVE_LEVEL as u32, rx, rz);
        self.inside = inside;
        let g = g?;
        let b = CHUNK_SIZE / s;
        let x0 = (cx - rx * s) * b;
        let z0 = (cz - rz * s) * b;
        let p = (CAVE_PROBE / s).max(1);
        let mut found = None;
        'search: for cy in from..to {
            for z in (z0..z0 + b).step_by(p as usize) {
                for y in (cy * b..cy * b + b).step_by(p as usize) {
                    for x in (x0..x0 + b).step_by(p as usize) {
                        if g.surely(IVec3::new(x, y, z), IVec3::new(x + p, y + p, z + p), false, false) <= 0 {
                            found = Some(cy);
                            break 'search;
                        }
                    }
                }
            }
        }
        if self.cave_floors.len() > 4096 {
            self.cave_floors.clear();
        }
        self.cave_floors.insert((cx, cz, from, to), found);
        Ok(found)
    }

    /// `(y, m)`: under voxel height `y` (from the terrain's origin) column `(cx, cz)` is all matter `m` as generated, without its
    /// craters (under its relief, soil and caves, under any placement carved into it), or none (`ChunkJob.under`): a column grows
    /// down there by uniform bricks, without its relief.
    pub fn column_under(&mut self, cx: i32, cz: i32) -> Result<Option<(i32, u8)>, SceneError> {
        let Some((y, m)) = self.column_relief(cx, cz)?.under_bound_col() else {
            return Ok(None);
        };
        Ok(Some((self.carved_low(cx, cz).map_or(y, |c| y.min(c)), m)))
    }

    /// Column `(cx, cz)` as generated over its extent (`column_extent`, whole or `shallow`): its base and its volume, its relief made once.
    pub fn generate_column_with_extent(
        &mut self,
        cx: i32,
        cz: i32,
        shallow: bool,
    ) -> Result<(i32, SparseVolume), SceneError> {
        let (base, height) = self.column_extent(cx, cz, shallow)?;
        let volume = self.generate_column_part(cx, cz, base, height)?;
        Ok((base, volume))
    }

    /// Column `(cx, cz)` as generated over its full extent (`column_extent`): its base and its volume, its relief made once.
    pub fn generate_column_whole(&mut self, cx: i32, cz: i32) -> Result<(i32, SparseVolume), SceneError> {
        self.generate_column_with_extent(cx, cz, false)
    }

    /// Lower layers a shallow column `(cx, cz)` over `[y_base, y_base + height)` gains when deepened to its full cave extent
    /// (`ChunkJob.deeper`, session 47). Returns `None` if already deep enough.
    pub fn deeper(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
    ) -> Result<Option<DeeperColumn>, SceneError> {
        let (b, h) = self.column_extent(cx, cz, false)?;
        let top = (b + h).max(y_base + height);
        let lo = b.min(y_base).max(top - COLUMN_MOST);
        if lo >= y_base {
            return Ok(None);
        }
        let total_h = top - lo;
        let from = ((total_h + 15) / 16).min((y_base - lo) >> 4);
        let volume = self.generate_column_layers(cx, cz, lo, total_h, Some([0, from]))?;
        Ok(Some(DeeperColumn {
            base: lo,
            height: total_h,
            volume,
            craters: self.craters.len(),
        }))
    }

    /// Column `(cx, cz)` over `[y_base, y_base + height)` (or brick layer slice `layers = Some([by0, by1))`)
    /// from its own relief (`column_relief`), with `replace` placement carves and terrain `craters` applied.
    pub fn generate_column_layers(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
        layers: Option<[i32; 2]>,
    ) -> Result<SparseVolume, SceneError> {
        let g = self.column_relief(cx, cz)?.with_offset(y_base, height);
        let dims = IVec3::new(CHUNK_SIZE, height, CHUNK_SIZE);
        let origin = [cx * CHUNK_SIZE, y_base, cz * CHUNK_SIZE];
        // (objects placed with `replace` empty their hull, `carved` of `ChunkJob.generator`: the cabin's floor free of sand)
        let ranges = if self.carves.is_empty() {
            None
        } else {
            carve_ranges(&self.carves, self.spec.origin, cx * CHUNK_SIZE, cz * CHUNK_SIZE, CHUNK_SIZE as usize, CHUNK_SIZE as usize, 1, y_base)
        };
        let has_craters = !self.craters.is_empty();
        Ok(match (ranges, has_craters) {
            (Some(ranges), false) => {
                SparseVolume::from_generator(dims, &Carved { inner: &g, ranges, nx: CHUNK_SIZE }, layers)
            }
            (None, false) => SparseVolume::from_generator(dims, &g, layers),
            (Some(ranges), true) => {
                let carved = Carved { inner: &g, ranges, nx: CHUNK_SIZE };
                let cratered = Cratered { inner: &carved, craters: &self.craters, origin, scale: 1 };
                SparseVolume::from_generator(dims, &cratered, layers)
            }
            (None, true) => {
                let cratered = Cratered { inner: &g, craters: &self.craters, origin, scale: 1 };
                SparseVolume::from_generator(dims, &cratered, layers)
            }
        })
    }

    /// Column `(cx, cz)` over `[y_base, y_base + height)` from its own relief (`column_relief`, kept: the layers a column gains when it
    /// grows cost their cells only), with `replace` placement carves and terrain `craters` applied.
    pub fn generate_column_part(&mut self, cx: i32, cz: i32, y_base: i32, height: i32) -> Result<SparseVolume, SceneError> {
        self.generate_column_layers(cx, cz, y_base, height, None)
    }

    /// Generate a single level-0 terrain column volume `(cx, cz)` over `[y_base, y_base + height)`.
    pub fn generate_column(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
    ) -> Result<SparseVolume, SceneError> {
        let tp = self.terrain_params()?;
        let mut ctx = GeneratorContext::simple(
            self.seed,
            &self.palette,
            self.spec.material.as_deref().unwrap_or("sand"),
            &self.prefabs,
        );
        ctx.offset = [cx * CHUNK_SIZE, y_base, cz * CHUNK_SIZE];
        ctx.snow = Some(Arc::clone(&self.snow));
        ctx.resolved_grids = Some(&self.spec.resolved_grids);
        ctx.parts = self.parts.clone();
        let tg = TerrainGenerator::new(&tp, [CHUNK_SIZE, height, CHUNK_SIZE], &ctx)?;
        self.keep_parts(&tg);
        Ok(SparseVolume::from_generator(
            IVec3::new(CHUNK_SIZE, height, CHUNK_SIZE),
            &tg,
            None,
        ))
    }

    /// Bricks of column `(cx, cz)` around its surface as the generator makes them now
    /// (`ChunkJob.snowBricks`, phase 32.4), from under the lowest relief sample to over the
    /// highest with current snow and `snow_was` headroom.
    pub fn snow_bricks(
        &mut self,
        cx: i32,
        cz: i32,
        y_base: i32,
        height: i32,
    ) -> Result<Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>, SceneError> {
        let g = self.column_relief(cx, cz)?.with_offset(y_base, height);
        let o = self.spec.origin;
        let x0 = o[0] + cx as f64 * CHUNK_METRES;
        let z0 = o[2] + cz as f64 * CHUNK_METRES;
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let mut z = 0;
        while z <= CHUNK_SIZE {
            let mut x = 0;
            while x <= CHUNK_SIZE {
                let h = (self
                    .pristine_height(x0 + x as f64 * VOXEL, z0 + z as f64 * VOXEL)
                    .unwrap_or(0.0)
                    - o[1])
                    * 100.0
                    - y_base as f64;
                low = low.min(h);
                high = high.max(h);
                x += 16;
            }
            z += 16;
        }
        // (displaced, its surface may be far from the map's: the column's own range)
        if g.displacement().is_some() {
            let [a, b] = g.range();
            low = low.min(a - y_base as f64);
            high = high.max(b - y_base as f64);
        }
        let depth = self.snow.depth();
        let by0 = (((low - 8.0) / 16.0).floor() as i32).max(0);
        let by1 = (((high + depth * 1.45 + 2.0 + (self.snow_was * 1.45 + 2.0)) / 16.0).floor()
            as i32)
            .min((height >> 4) - 1);
        let carve = if !self.carves.is_empty() {
            carve_ranges(
                &self.carves,
                o,
                cx * CHUNK_SIZE,
                cz * CHUNK_SIZE,
                CHUNK_SIZE as usize,
                CHUNK_SIZE as usize,
                1,
                y_base,
            )
        } else {
            None
        };
        let mut out = Vec::new();
        for by in by0..=by1 {
            for bz in 0..(CHUNK_SIZE >> 4) {
                for bx in 0..(CHUNK_SIZE >> 4) {
                    let lo = IVec3::new(bx * 16, by * 16, bz * 16);
                    let hi = IVec3::new(lo.x + 16, lo.y + 16, lo.z + 16);
                    let mut k = g.classify(lo, hi);
                    if let Some(ref c) = carve {
                        if k > 0 {
                            let mut cut = false;
                            'c: for zz in lo.z..hi.z {
                                for xx in lo.x..hi.x {
                                    let i = (xx + CHUNK_SIZE * zz) as usize;
                                    if c.lo[i] < hi.y && c.hi[i] > lo.y {
                                        cut = true;
                                        break 'c;
                                    }
                                }
                            }
                            if cut {
                                k = -1;
                            }
                        }
                    }
                    if k > 0 {
                        continue;
                    }
                    let mut b = Box::new([0u8; BRICK_CELLS]);
                    if k < 0 {
                        g.fill(lo, hi, &mut b);
                        if let Some(ref c) = carve {
                            for zz in lo.z..hi.z {
                                for xx in lo.x..hi.x {
                                    let i = (xx + CHUNK_SIZE * zz) as usize;
                                    let y0 = c.lo[i].max(lo.y);
                                    let y1 = c.hi[i].min(hi.y);
                                    for yy in y0..y1 {
                                        b[(xx & 15) as usize
                                            + 16 * (yy & 15) as usize
                                            + 256 * (zz & 15) as usize] = 0;
                                    }
                                }
                            }
                        }
                    }
                    out.push((BrickKey::new(bx as u32, by as u32, bz as u32), b));
                }
            }
        }
        Ok(out)
    }

    /// Generate brick-tree node `(k, bx, by, bz)` content and octahedral normals.
    pub fn generate_node(
        &mut self,
        k: u32,
        bx: i32,
        by: i32,
        bz: i32,
        stamps: bool,
    ) -> Result<GeneratedNode, SceneError> {
        let across = self.across_extent(k, bx, bz);
        if across == 0 {
            return Ok(GeneratedNode {
                content: NodeContent::Empty,
                normals: None,
            });
        }
        let cx = bx.div_euclid(4);
        let cz = bz.div_euclid(4);
        let x = (bx - 4 * cx) * 16;
        let z = (bz - 4 * cz) * 16;
        let layer = self.tree_relief(k, cx, cz)?.with_offset(by * 16, 16);
        let lo = IVec3::new(x, 0, z);
        let hi = IVec3::new(x + 16, 16, z + 16);
        // (`treeLayer`: the `replace` placements' hulls emptied, the cabin's floor kept free of sand, as the GPU's batches carve it)
        let carve = if self.carves.is_empty() {
            None
        } else {
            let s = 1i32 << k;
            carve_ranges(&self.carves, self.spec.origin, cx * CHUNK_SIZE * s, cz * CHUNK_SIZE * s, CHUNK_SIZE as usize, CHUNK_SIZE as usize, s, 0)
        };
        let content = |g: &dyn VoxelGenerator| {
            let kind = g.classify(lo, hi);
            let mut cells: Option<Box<[u8; BRICK_CELLS]>> = None;
            if kind < 0 {
                let mut b = Box::new([0u8; BRICK_CELLS]);
                if g.fill(lo, hi, &mut b) > 0 {
                    cells = Some(b);
                }
            }
            (kind, cells)
        };
        let (kind, mut cells) = match carve {
            Some(mut ranges) => {
                for v in ranges.lo.iter_mut().chain(ranges.hi.iter_mut()) {
                    *v -= by * 16;
                }
                content(&Carved { inner: &layer, ranges, nx: CHUNK_SIZE })
            }
            None => content(&layer),
        };
        let base_m = kind.max(0) as u8;
        if stamps
            && k <= STAMP_MOST
            && self.spec.scatter.as_ref().is_some_and(|s| !s.is_empty())
        {
            let s = 1u32 << k;
            let size = (16 * s) as f64;
            let nlo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let nhi = [nlo[0] + size, nlo[1] + size, nlo[2] + size];
            let insts = self.instances_in(nlo, nhi);
            for inst in insts {
                let fine_vol = if s < 4 {
                    Some(self.variant_volume(inst.rule_index, inst.seed, true)?)
                } else {
                    None
                };
                let coarse = if fine_vol.is_none() {
                    Some(self.variant_cells(inst.rule_index, inst.seed, s)?)
                } else {
                    None
                };
                let d = match (&fine_vol, &coarse) {
                    (Some(v), _) => [v.dims.x, v.dims.y, v.dims.z],
                    (_, Some(vc)) => [vc.dims[0] as i32, vc.dims[1] as i32, vc.dims[2] as i32],
                    _ => continue,
                };
                let sf = s as f64;
                let c0 = [
                    0.max(((inst.lo[0] - nlo[0]) / sf).floor() as i32 - 1),
                    0.max(((inst.lo[1] - nlo[1]) / sf).floor() as i32 - 1),
                    0.max(((inst.lo[2] - nlo[2]) / sf).floor() as i32 - 1),
                ];
                let c1 = [
                    16.min(((inst.hi[0] - nlo[0]) / sf).ceil() as i32 + 1),
                    16.min(((inst.hi[1] - nlo[1]) / sf).ceil() as i32 + 1),
                    16.min(((inst.hi[2] - nlo[2]) / sf).ceil() as i32 + 1),
                ];
                let kk = if fine_vol.is_some() { 1.0 } else { sf };
                for cz_i in c0[2]..c1[2] {
                    for cy_i in c0[1]..c1[1] {
                        for cx_i in c0[0]..c1[0] {
                            let dx = nlo[0] + (cx_i as f64 + 0.5) * sf - inst.p[0];
                            let dz = nlo[2] + (cz_i as f64 + 0.5) * sf - inst.p[2];
                            let vx = ((inst.cos * dx - inst.sin * dz) / kk).floor() as i32;
                            let vy = ((nlo[1] + (cy_i as f64 + 0.5) * sf - inst.p[1]) / kk).floor()
                                as i32;
                            let vz = ((inst.sin * dx + inst.cos * dz) / kk).floor() as i32;
                            if vx < 0 || vy < 0 || vz < 0 || vx >= d[0] || vy >= d[1] || vz >= d[2]
                            {
                                continue;
                            }
                            let m = if let Some(ref fv) = fine_vol {
                                fv.get(vx, vy, vz)
                            } else {
                                let vc = coarse.as_ref().unwrap();
                                let vi = vx as usize
                                    + vc.dims[0] * (vy as usize + vc.dims[1] * vz as usize);
                                let raw = vc.cells[vi];
                                if raw != 0
                                    && vc
                                        .chance
                                        .as_ref()
                                        .is_some_and(|ch| ch[vi] <= inst.threshold)
                                {
                                    0
                                } else {
                                    raw
                                }
                            };
                            if m == 0 {
                                continue;
                            }
                            let b = cells.get_or_insert_with(|| Box::new([base_m; BRICK_CELLS]));
                            b[(cx_i + 16 * cy_i + 256 * cz_i) as usize] = m;
                        }
                    }
                }
            }
        }
        let Some(b) = cells else {
            return Ok(GeneratedNode {
                content: if base_m == 0 {
                    NodeContent::Empty
                } else {
                    NodeContent::Uniform(base_m)
                },
                normals: None,
            });
        };
        let first = b[0];
        if b.iter().all(|&v| v == first) {
            return Ok(GeneratedNode {
                content: if first == 0 {
                    NodeContent::Empty
                } else {
                    NodeContent::Uniform(first)
                },
                normals: None,
            });
        }
        let normals = Box::new(layer.normals(lo, &b));
        Ok(GeneratedNode {
            content: NodeContent::Detailed(b),
            normals: Some(normals),
        })
    }
}

fn rule_dims_static(
    rule: &ScatterRule,
    seed: i32,
    palette: &Palette,
    prefabs: &FxHashMap<String, Prefab>,
    models: &ScatteredModels,
) -> Result<[i32; 3], SceneError> {
    if let Some(d) = rule.dims {
        return Ok(d);
    }
    let (kind, params) = if let Some(ref pf) = rule.prefab {
        let mut m = serde_json::Map::new();
        m.insert("name".into(), Value::String(pf.clone()));
        if let Some(sc) = rule.scale {
            m.insert("scale".into(), Value::from(sc));
        }
        ("prefab".to_string(), m)
    } else if let Some(ref g) = rule.generator {
        (g.kind.clone(), g.params.clone())
    } else {
        return Err(SceneError::validation("scatter rule has no generator or prefab"));
    };
    let mut ctx = GeneratorContext::simple(
        seed,
        palette,
        rule.material.as_deref().unwrap_or("wood"),
        prefabs,
    );
    ctx.models = Some(&models.0);
    generator_default_size(&kind, &params, &ctx)?
        .ok_or_else(|| SceneError::validation(format!("scatter rule '{kind}' requires dims")))
}

/// What a variant's build reads (`warm_variants`, and its thread: `warm_variants_detached`): the terrain's spec, its prefabs and
/// palette, copied once.
pub struct VariantInputs {
    spec: TerrainSpec,
    prefabs: FxHashMap<String, Prefab>,
    palette: Palette,
    cov_mask: [u8; 256],
    cover_from: u32,
    thin_max: u32,
    volumes: crate::loader::VolumeCache,
    bare: Vec<bool>,
    crown_alias: Vec<Option<(u8, u8)>>,
}

/// A variant's name among the scene's volumes (`design`: its rule, its fine design's past the rules').
fn variant_name(design: usize, seed: i32) -> String {
    format!("scatter:{design}:{seed}")
}

fn build_variant_base(inputs: &VariantInputs, rule_index: usize, seed: i32) -> Option<((usize, i32), VariantCacheEntry)> {
    let (spec, prefabs, palette, cov_mask, cf, thin_max) =
    (&inputs.spec, &inputs.prefabs, &inputs.palette, &inputs.cov_mask, inputs.cover_from, inputs.thin_max);
    let rules = spec.scatter.as_deref()?;
        let rule = rules.get(rule_index)?;
        let (gen_obj, dims) = build_rule_generator_static(rule, seed, false, palette, prefabs, &spec.models).ok()?;
        let vol = inputs
            .volumes
            .get_or_make(&variant_name(rule_index, seed), || SparseVolume::from_generator(IVec3::from_array(dims), &gen_obj, None));
        let grid = build_variant_grid(&vol);
        let mut levels = FxHashMap::default();
        let mut finer = build_level1_cells(&vol);
        if let Some((orig, alias)) = inputs.crown_alias.get(rule_index).copied().flatten() {
            for c in &mut finer.cells {
                if *c == orig {
                    *c = alias;
                }
            }
        }
        let mut projections: FxHashMap<u32, Option<Projection>> = FxHashMap::default();
        for k in 2..=STAMP_MOST {
            let thin = if k <= THIN_LEVEL as u32 {
                thin_at(k as u8)
            } else if k <= thin_max {
                ThinMode::Pair
            } else {
                ThinMode::Off
            };
            let halved = halve_grid(
                &finer.cells,
                finer.dims,
                thin,
                Some(&cov_mask),
                k as i32,
                None,
                false,
            );
            let mut c = VariantCells {
                dims: halved.dims,
                cells: halved.cells,
                chance: None,
            };
            if k == 2 && cf <= STAMP_MOST {
                projections = build_projections(&c, cf, cf.max(STAMP_MOST));
            }
            if k >= cf {
                let proj = projections.remove(&k).flatten();
                apply_project_cover(spec, dims, k, &mut c, &finer, &cov_mask, proj);
            }
            levels.insert(1u32 << k, c.clone());
            finer = c;
        }
        Some((
            (rule_index, seed),
            VariantCacheEntry {
                dims,
                volume: Some(vol),
                levels,
                projections: FxHashMap::default(),
                grid: Some(Arc::new(grid)),
            },
        ))
    }

/// Volume `v` without its cells of entry `m`.
fn without_matter(v: &SparseVolume, m: u8) -> SparseVolume {
    let mut out = SparseVolume::new(v.dims);
    for (&key, b) in &v.bricks {
        let mut cells = b.cells.clone();
        let mut left = false;
        for c in cells.iter_mut() {
            if *c == m {
                *c = 0;
            }
            left |= *c != 0;
        }
        if left {
            out.replace_brick_cells(key, cells, None);
        }
    }
    for (&key, &u) in &v.uniform {
        if u != 0 && u != m {
            out.replace_brick_uniform(key, u);
        }
    }
    out
}

/// A variant's crown anchors, from its generator alone (never its voxels).
fn build_variant_anchors(inputs: &VariantInputs, rule_index: usize, seed: i32) -> Option<Vec<f32>> {
    let rule = inputs.spec.scatter.as_deref()?.get(rule_index)?;
    let (generator, _) = build_rule_generator_static(rule, seed, false, &inputs.palette, &inputs.prefabs, &inputs.spec.models).ok()?;
    generator.anchors().map(|a| a.to_vec())
}

fn build_variant_fine(inputs: &VariantInputs, n_rules: usize, rule_index: usize, seed: i32) -> Option<((usize, i32), VariantCacheEntry)> {
    let (prefabs, palette) = (&inputs.prefabs, &inputs.palette);
    let rules = inputs.spec.scatter.as_deref()?;
        let rule = rules.get(rule_index)?;
        let bare = inputs.bare.get(rule_index).copied().unwrap_or(false);
        let (gen_obj, dims) = build_rule_generator_static(rule, seed, !bare, palette, prefabs, &inputs.spec.models).ok()?;
        let make = || SparseVolume::from_generator(IVec3::from_array(dims), &gen_obj, None);
        let vol = match gen_obj.crown().filter(|_| bare) {
            Some(crown) => Arc::new(without_matter(&inputs.volumes.get_or_make(&variant_name(rule_index, seed), make), crown)),
            None => inputs.volumes.get_or_make(&variant_name(n_rules + rule_index, seed), make),
        };
        Some((
            (n_rules + rule_index, seed),
            VariantCacheEntry {
                dims,
                volume: Some(vol),
                levels: FxHashMap::default(),
                projections: FxHashMap::default(),
                grid: None,
            },
        ))
    }

/// Whether a scatter rule's object can be made, as its variants will be: what is wrong with it is said when the scene loads, not left
/// out of the world without a word. (A generated tree's parameters are read when it grows: none is grown here.)
pub fn check_scatter_rule(rule: &ScatterRule, seed: i32, palette: &Palette, prefabs: &FxHashMap<String, Prefab>, models: &ScatteredModels) -> Result<(), SceneError> {
    rule_dims_static(rule, seed, palette, prefabs, models)?;
    for fine in [false, true] {
        let kind = if fine { rule.fine.as_ref().and_then(|f| f.generator.as_ref()) } else { rule.generator.as_ref() }.map(|g| g.kind.as_str());
        if kind != Some("tree") && (!fine || rule.fine.is_some()) {
            build_rule_generator_static(rule, seed, fine, palette, prefabs, models)?;
        }
    }
    Ok(())
}

/// The ledge nearest to a drawn place (`LedgeSpec`): its foot's world position and the yaw (degrees) that turns the object's x axis to the
/// side the ground falls away; none near enough. The places tried: the drawn one, then two rings about it, as `key` turns them.
fn find_ledge(probe: &TerrainGenerator, o: [f64; 3], l: &LedgeSpec, key: u32, x: f64, z: f64) -> Option<([f64; 3], f64)> {
    let vx = |x: f64, z: f64| (((x - o[0]) * 100.0).floor(), ((z - o[2]) * 100.0).floor());
    let (wx, wz) = vx(x, z);
    let map = probe.height_at(wx, wz) as i32;
    let reach = (l.search * 100.0).ceil() as i32;
    let room = (l.headroom.unwrap_or(1.0) * 100.0).ceil() as i32;
    let half = 0.5 * l.width;
    let turn = (key & 1023) as f64 * std::f64::consts::TAU / 1024.0;
    for k in 0..17 {
        let (r, a) = match k {
            0 => (0.0, 0.0),
            1..=8 => (0.5 * l.search, turn + k as f64 * std::f64::consts::FRAC_PI_4),
            _ => (l.search, turn + 0.4 + k as f64 * std::f64::consts::FRAC_PI_4),
        };
        let (px, pz) = (x + r * a.cos(), z + r * a.sin());
        let (wx, wz) = vx(px, pz);
        // (what is within its search of the place drawn, up and down as across)
        for y in probe.ledges_at(wx, wz, room, map - 2 * reach, map + 2 * reach) {
            let about = |far: f64, j: i32| {
                let (s, c) = (j as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                (vx(px + far * c, pz + far * s), c, s)
            };
            // (flat all about it: a side, then the opposite one, where most fail)
            let flat = [0, 4, 2, 6, 1, 5, 3, 7].iter().all(|&j| {
                let ((wx, wz), ..) = about(half, j);
                !probe.ledges_at(wx, wz, room / 2, y - 12, y + 12).is_empty()
            });
            if !flat {
                continue;
            }
            // (farther out: where it falls away)
            let mut out = [0.0, 0.0];
            for j in 0..8 {
                let ((wx, wz), c, s) = about(half + 0.6, j);
                let fall = probe.ledges_at(wx, wz, 20, y - 150, y + 60).first().map_or(150, |&h| y - h);
                out[0] += fall as f64 * c;
                out[1] += fall as f64 * s;
            }
            let yaw = if out == [0.0, 0.0] { turn.to_degrees() } else { (-out[1]).atan2(out[0]).to_degrees() };
            return Some(([px, o[1] + y as f64 * VOXEL, pz], yaw));
        }
    }
    None
}

fn build_rule_generator_static(
    rule: &ScatterRule,
    seed: i32,
    fine: bool,
    palette: &Palette,
    prefabs: &FxHashMap<String, Prefab>,
    models: &ScatteredModels,
) -> Result<(crate::procedural::BuiltGenerator, [i32; 3]), SceneError> {
    let dims = rule_dims_static(rule, seed, palette, prefabs, models)?;
    let (kind, params) = if fine {
        if let Some(ref f) = rule.fine {
            if let Some(ref pf) = f.prefab {
                let mut m = serde_json::Map::new();
                m.insert("name".into(), Value::String(pf.clone()));
                if let Some(sc) = rule.scale {
                    m.insert("scale".into(), Value::from(sc));
                }
                ("prefab".to_string(), m)
            } else if let Some(ref g) = f.generator {
                (g.kind.clone(), g.params.clone())
            } else {
                return Err(SceneError::validation("fine rule requires prefab or generator"));
            }
        } else {
            return build_rule_generator_static(rule, seed, false, palette, prefabs, models);
        }
    } else if let Some(ref pf) = rule.prefab {
        let mut m = serde_json::Map::new();
        m.insert("name".into(), Value::String(pf.clone()));
        if let Some(sc) = rule.scale {
            m.insert("scale".into(), Value::from(sc));
        }
        ("prefab".to_string(), m)
    } else if let Some(ref g) = rule.generator {
        (g.kind.clone(), g.params.clone())
    } else {
        return Err(SceneError::validation("scatter rule has no generator or prefab"));
    };
    let mut ctx = GeneratorContext::simple(
        seed,
        palette,
        rule.material.as_deref().unwrap_or("wood"),
        prefabs,
    );
    ctx.models = Some(&models.0);
    let gen_obj = create_generator(&kind, &params, dims, &ctx)?;
    Ok((gen_obj, dims))
}

fn build_variant_grid(vol: &SparseVolume) -> VariantGrid {
    let n = [
        ((vol.dims.x + 15) >> 4) as usize,
        ((vol.dims.y + 15) >> 4) as usize,
        ((vol.dims.z + 15) >> 4) as usize,
    ];
    let mut a = vec![0u8; n[0] * n[1] * n[2]];
    for &bk in vol.bricks.keys() {
        let bx = bk.bx() as usize;
        let by = bk.by() as usize;
        let bz = bk.bz() as usize;
        a[bx + n[0] * (by + n[1] * bz)] = 1;
    }
    for (&bk, &m) in &vol.uniform {
        if m != 0 {
            let bx = bk.bx() as usize;
            let by = bk.by() as usize;
            let bz = bk.bz() as usize;
            a[bx + n[0] * (by + n[1] * bz)] = 1;
        }
    }
    VariantGrid { n, a }
}

fn build_level1_cells(vol: &SparseVolume) -> VariantCells {
    let d = [
        ((vol.dims.x + 1) / 2) as usize,
        ((vol.dims.y + 1) / 2) as usize,
        ((vol.dims.z + 1) / 2) as usize,
    ];
    let mut cells = vec![0u8; d[0] * d[1] * d[2]];
    let mut half = [0u8; 512];
    for (&bk, b) in &vol.bricks {
        halve_brick(&b.cells, &mut half, thin_at(1), None);
        let (bx, by, bz) = (bk.bx() as usize, bk.by() as usize, bk.bz() as usize);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    let gx = bx * 8 + x;
                    let gy = by * 8 + y;
                    let gz = bz * 8 + z;
                    if gx < d[0] && gy < d[1] && gz < d[2] {
                        cells[gx + d[0] * (gy + d[1] * gz)] = half[x + 8 * (y + 8 * z)];
                    }
                }
            }
        }
    }
    for (&bk, &m) in &vol.uniform {
        if m == 0 {
            continue;
        }
        let (bx, by, bz) = (bk.bx() as usize, bk.by() as usize, bk.bz() as usize);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    let gx = bx * 8 + x;
                    let gy = by * 8 + y;
                    let gz = bz * 8 + z;
                    if gx < d[0] && gy < d[1] && gz < d[2] {
                        cells[gx + d[0] * (gy + d[1] * gz)] = m;
                    }
                }
            }
        }
    }
    VariantCells {
        dims: d,
        cells,
        chance: None,
    }
}

fn build_projections(fine: &VariantCells, k: u32, top: u32) -> FxHashMap<u32, Option<Projection>> {
    let mut out = FxHashMap::default();
    let [x_dim, y_dim, z_dim] = fine.dims;
    let cells = &fine.cells;
    let mut ids = [0u8; 256];
    let mut entries = Vec::new();
    for &m in cells {
        if m != 0 && ids[m as usize] == 0 {
            entries.push(m);
            ids[m as usize] = entries.len() as u8;
        }
    }
    if entries.is_empty() {
        for j in k..=top {
            out.insert(j, None);
        }
        return out;
    }
    let mut sx = vec![0u8; y_dim * z_dim];
    let mut sy = vec![0u8; x_dim * z_dim];
    let mut sz = vec![0u8; x_dim * y_dim];
    let e0 = entries.len();
    let sh = k - 2;
    let r = 1usize << sh;
    let mut d = [
        (x_dim + r - 1) / r,
        (y_dim + r - 1) / r,
        (z_dim + r - 1) / r,
    ];
    let mut ax = vec![0u8; d[0] * y_dim * z_dim];
    let mut ay = vec![0u8; x_dim * d[1] * z_dim];
    let mut az = vec![0u8; x_dim * y_dim * d[2]];
    let mut hist = vec![0u32; d[0] * d[1] * d[2] * e0];
    let mut idx = 0;
    for z in 0..z_dim {
        for y in 0..y_dim {
            for x in 0..x_dim {
                let m = cells[idx];
                idx += 1;
                if m == 0 {
                    continue;
                }
                let xk = x >> sh;
                let yk = y >> sh;
                let zk = z >> sh;
                ax[xk + d[0] * (y + y_dim * z)] = 1;
                ay[x + x_dim * (yk + d[1] * z)] = 1;
                az[x + x_dim * (y + y_dim * zk)] = 1;
                sx[y + y_dim * z] = 1;
                sy[x + x_dim * z] = 1;
                sz[x + x_dim * y] = 1;
                hist[e0 * (xk + d[0] * (yk + d[1] * zk)) + (ids[m as usize] as usize - 1)] += 1;
            }
        }
    }
    let whole = [
        sx.iter().map(|&b| b as usize).sum(),
        sy.iter().map(|&b| b as usize).sum(),
        sz.iter().map(|&b| b as usize).sum(),
    ];

    for j in k..=top {
        let n = 1usize << (j - 2);
        let area = (n * n) as f64;
        let len = d[0] * d[1] * d[2];
        let mut o = vec![0u8; 3 * len];
        let mut entry = vec![0u8; len];
        let mut i = 0;
        for zk in 0..d[2] {
            for yk in 0..d[1] {
                for xk in 0..d[0] {
                    let mut best = 0u8;
                    let mut most = 0u32;
                    for m in 0..e0 {
                        let h = hist[e0 * i + m];
                        if h > most {
                            most = h;
                            best = entries[m];
                        }
                    }
                    entry[i] = best;
                    if best != 0 {
                        let x0 = xk * n;
                        let y0 = yk * n;
                        let z0 = zk * n;
                        let x1 = x_dim.min(x0 + n);
                        let y1 = y_dim.min(y0 + n);
                        let z1 = z_dim.min(z0 + n);
                        let mut cx = 0u32;
                        let mut cy = 0u32;
                        let mut cz = 0u32;
                        for z in z0..z1 {
                            for y in y0..y1 {
                                cx += ax[xk + d[0] * (y + y_dim * z)] as u32;
                            }
                        }
                        for z in z0..z1 {
                            for x in x0..x1 {
                                cy += ay[x + x_dim * (yk + d[1] * z)] as u32;
                            }
                        }
                        for y in y0..y1 {
                            for x in x0..x1 {
                                cz += az[x + x_dim * (y + y_dim * zk)] as u32;
                            }
                        }
                        o[3 * i] = ((255.0 * cx as f64) / area).round() as u8;
                        o[3 * i + 1] = ((255.0 * cy as f64) / area).round() as u8;
                        o[3 * i + 2] = ((255.0 * cz as f64) / area).round() as u8;
                    }
                    i += 1;
                }
            }
        }
        out.insert(j, Some(Projection { o, entry, whole }));
        if j == top {
            break;
        }
        let e_dims = [(d[0] + 1) / 2, (d[1] + 1) / 2, (d[2] + 1) / 2];
        let mut bx = vec![0u8; e_dims[0] * y_dim * z_dim];
        let mut by = vec![0u8; x_dim * e_dims[1] * z_dim];
        let mut bz = vec![0u8; x_dim * y_dim * e_dims[2]];
        let mut h2 = vec![0u32; e_dims[0] * e_dims[1] * e_dims[2] * e0];
        for q in 0..(y_dim * z_dim) {
            for x in 0..d[0] {
                if ax[x + d[0] * q] != 0 {
                    bx[(x >> 1) + e_dims[0] * q] = 1;
                }
            }
        }
        for z in 0..z_dim {
            for y in 0..d[1] {
                for x in 0..x_dim {
                    if ay[x + x_dim * (y + d[1] * z)] != 0 {
                        by[x + x_dim * ((y >> 1) + e_dims[1] * z)] = 1;
                    }
                }
            }
        }
        for z in 0..d[2] {
            for q in 0..(x_dim * y_dim) {
                if az[q + x_dim * y_dim * z] != 0 {
                    bz[q + x_dim * y_dim * (z >> 1)] = 1;
                }
            }
        }
        let mut ii = 0;
        for zk in 0..d[2] {
            for yk in 0..d[1] {
                for xk in 0..d[0] {
                    let t = e0 * ((xk >> 1) + e_dims[0] * ((yk >> 1) + e_dims[1] * (zk >> 1)));
                    for m in 0..e0 {
                        h2[t + m] += hist[e0 * ii + m];
                    }
                    ii += 1;
                }
            }
        }
        ax = bx;
        ay = by;
        az = bz;
        hist = h2;
        d = e_dims;
    }
    out
}

fn apply_project_cover(
    spec: &TerrainSpec,
    v_dims: [i32; 3],
    k: u32,
    c: &mut VariantCells,
    finer: &VariantCells,
    light: &[u8; 256],
    proj: Option<Projection>,
) {
    let Some(p) = proj else {
        return;
    };
    let cell_size = (1u32 << k) as f64;
    if (v_dims[0].max(v_dims[2]) as f64)
        > spec.scatter_cover_cells.unwrap_or(SCATTER_COVER_CELLS) as f64 * cell_size
    {
        return;
    }
    let n = c.cells.len();
    let every = k > THIN_LEVEL as u32;
    let mut base = vec![0u8; n];
    let mut fixed = vec![0u8; n];
    for i in 0..n {
        let e = p.entry[i];
        if e == 0 {
            if c.cells[i] != 0 {
                fixed[i] = 1;
            }
            continue;
        }
        if light[e as usize] == 0 && c.cells[i] != 0 && !every {
            fixed[i] = 1;
            continue;
        }
        let q = cover_chance(p.o[3 * i], p.o[3 * i + 1], p.o[3 * i + 2]);
        if q == 0 {
            c.cells[i] = 0;
            continue;
        }
        c.cells[i] = e;
        base[i] = q;
    }
    if (v_dims[0].max(v_dims[2]) as f64)
        >= spec.scatter_cover_core.unwrap_or(SCATTER_COVER_CORE) * cell_size
    {
        let mut core: Option<usize> = None;
        for i in 0..n {
            if base[i] != 0 && core.is_none_or(|best| base[i] > base[best]) {
                core = Some(i);
            }
        }
        if let Some(ci) = core {
            fixed[ci] = 1;
            base[ci] = 0;
        }
    }
    let [dx, dy, dz] = c.dims;
    for z in 0..dz {
        for x in 0..dx {
            let mut above = 0u8;
            for y in (0..dy).rev() {
                let i = x + dx * (y + dy * z);
                if base[i] != 0 && light[c.cells[i] as usize] == 0 && base[i] < above {
                    if above == 255 {
                        fixed[i] = 1;
                        base[i] = 0;
                    } else {
                        base[i] = above;
                    }
                }
                if base[i] > above {
                    above = base[i];
                }
                if fixed[i] != 0 {
                    above = 255;
                }
            }
        }
    }
    let below = drawn_silhouette(finer, (1u32 << (k - 3)) as f64);
    let want = [
        (p.whole[0] as f64).max(below[0]),
        (p.whole[1] as f64).max(below[1]),
        (p.whole[2] as f64).max(below[2]),
    ];
    let f = cover_scale(c.dims, &base, &fixed, (1u32 << (k - 2)) as f64, want);
    let mut chance = vec![255u8; n];
    let mut best = 0u8;
    for i in 0..n {
        if base[i] == 0 {
            continue;
        }
        let q = ((f * base[i] as f64).round() as i32).clamp(0, 255) as u8;
        if q == 0 {
            c.cells[i] = 0;
            continue;
        }
        if q < 255 {
            chance[i] = q;
            best = best.max(q);
        }
    }
    let least = spec.scatter_cover_least.unwrap_or(SCATTER_COVER_LEAST) as u8;
    if best != 0 && best < least {
        for i in 0..n {
            if chance[i] < 255 {
                c.cells[i] = 0;
                chance[i] = 255;
            }
        }
    }
    if chance.iter().any(|&q| q < 255) {
        c.chance = Some(chance);
    }
}

fn drawn_silhouette(c: &VariantCells, r: f64) -> [f64; 3] {
    let [dx, dy, dz] = c.dims;
    let mut mx = vec![0u8; dy * dz];
    let mut my = vec![0u8; dx * dz];
    let mut mz = vec![0u8; dx * dy];
    let mut i = 0;
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                if c.cells[i] != 0 {
                    let q = c.chance.as_ref().map_or(255, |ch| ch[i]);
                    if q > mx[y + dy * z] {
                        mx[y + dy * z] = q;
                    }
                    if q > my[x + dx * z] {
                        my[x + dx * z] = q;
                    }
                    if q > mz[x + dx * y] {
                        mz[x + dx * y] = q;
                    }
                }
                i += 1;
            }
        }
    }
    let scale = (r * r) / 255.0;
    [
        mx.iter().map(|&v| v as f64).sum::<f64>() * scale,
        my.iter().map(|&v| v as f64).sum::<f64>() * scale,
        mz.iter().map(|&v| v as f64).sum::<f64>() * scale,
    ]
}

fn cover_scale(dims: [usize; 3], base: &[u8], fixed: &[u8], r: f64, want: [f64; 3]) -> f64 {
    let [dx, dy, dz] = dims;
    let mut list: Vec<(u16, usize, usize, usize)> = Vec::new();
    let mut i = 0;
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                if fixed[i] != 0 || base[i] != 0 {
                    list.push((
                        if fixed[i] != 0 { 256 } else { base[i] as u16 },
                        y + dy * z,
                        x + dx * z,
                        x + dx * y,
                    ));
                }
                i += 1;
            }
        }
    }
    let mut mx = vec![0.0f64; dy * dz];
    let mut my = vec![0.0f64; dx * dz];
    let mut mz = vec![0.0f64; dx * dy];
    let scale = (r * r) / 255.0;
    let mut seen = |f: f64| -> bool {
        mx.fill(0.0);
        my.fill(0.0);
        mz.fill(0.0);
        for &(v, ix, iy, iz) in &list {
            let q = if v == 256 {
                255.0
            } else {
                (f * v as f64).round().min(255.0)
            };
            if q == 0.0 {
                continue;
            }
            if q > mx[ix] {
                mx[ix] = q;
            }
            if q > my[iy] {
                my[iy] = q;
            }
            if q > mz[iz] {
                mz[iz] = q;
            }
        }
        mx.iter().sum::<f64>() * scale >= want[0]
            && my.iter().sum::<f64>() * scale >= want[1]
            && mz.iter().sum::<f64>() * scale >= want[2]
    };
    if !seen(255.0) {
        return 255.0;
    }
    let mut lo = 0.0;
    let mut hi = 255.0;
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if !seen(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Matter of instance `inst` (its variant `v`) at the centre of level-0 cell `(x, y, z)` of the terrain (voxels), 0 outside it
/// (`instanceCell`).
pub fn instance_cell(v: &SparseVolume, inst: &RegionInstance, x: i32, y: i32, z: i32) -> u8 {
    let d = v.dims;
    let dx = x as f64 + 0.5 - inst.p[0];
    let dz = z as f64 + 0.5 - inst.p[2];
    let vx = (inst.cos * dx - inst.sin * dz).floor() as i32;
    let vy = (y as f64 + 0.5 - inst.p[1]).floor() as i32;
    let vz = (inst.sin * dx + inst.cos * dz).floor() as i32;
    if vx < 0 || vy < 0 || vz < 0 || vx >= d.x || vy >= d.y || vz >= d.z { 0 } else { v.get(vx, vy, vz) }
}
