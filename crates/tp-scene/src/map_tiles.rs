//! A map of heights and zones read tile by tile: what a game gives (`GivenRelief`) in place of a map held whole (`HeightGrid::data`), where no
//! memory would hold it. The same readers (`grid_at`, `grid_range`, the zones') ask one or the other.
//!
//! **No lock at a reading:** a tile is made once, by who asks for it first (the others wait for that one), never changes, and is found by two
//! steps in tables that only ever fill (`OnceLock`). Nothing is let go yet: what was made stays as long as the map.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::error::SceneError;

/// Nodes a side of a tile, without its border.
pub const TILE_NODES: i32 = 1 << TILE_BITS;
const TILE_BITS: u32 = 6;
/// Nodes more on each side: those a spline reads about any node of the tile are in it.
pub const TILE_BORDER: i32 = 2;
/// Nodes a side of a tile's heights.
pub const TILE_SIDE: usize = (TILE_NODES + 2 * TILE_BORDER) as usize;
/// A zone's nodes are as many of the heights' apart.
pub const ZONE_STRIDE: i32 = 4;
/// Nodes a side of a tile's zone, the next tile's first ones with them.
pub const ZONE_SIDE: usize = (TILE_NODES / ZONE_STRIDE) as usize + 1;
const ZONE_BITS: u32 = 4;
/// Tiles a side of a table's page.
const PAGE: usize = 32;

/// Tile `(x, z)` of level `level`: its nodes `step << level` voxels apart, its first one `TILE_NODES` of these times `x` and `z` from the
/// relief's first corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileAt {
    pub level: u8,
    pub x: i32,
    pub z: i32,
}

/// What a relief gives of a tile.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReliefTile {
    /// `TILE_SIDE` by `TILE_SIDE` heights (voxels over the terrain's origin), row by row along x: `TILE_BORDER` nodes more on each side.
    pub heights: Vec<f32>,
    /// The zones that are somewhere in it, by their index in `GivenRelief::zones`, `ZONE_SIDE` by `ZONE_SIDE` weights each. One left out is
    /// nowhere in the tile, at any finer level either.
    pub zones: Vec<(u8, Vec<u8>)>,
    /// How far (voxels) a height read at the finest level may stand under this tile's surface, and over it. Nothing at level 0. Too small,
    /// what stands out of it is left undrawn; too large, more is made for nothing.
    pub slack: [f32; 2],
}

/// Heights and zones a game gives. Asked from several threads at once; the same question has the same answer, to the bit, on every machine.
pub trait GivenRelief: Send + Sync {
    /// What tells this relief from another.
    fn print(&self) -> u64;
    /// The finest step between two nodes (voxels).
    fn step(&self) -> i32;
    /// Its first and its last node (voxels from the terrain's origin, a whole number of steps apart).
    fn extent(&self) -> [[i32; 2]; 2];
    /// The zones it gives, by name.
    fn zones(&self) -> &[String] {
        &[]
    }
    /// Tile `at`. Asked past the extent too, where a tile goes over its edge: the surface going on.
    fn tile(&self, at: TileAt, out: &mut ReliefTile);
}

/// A relief given to a terrain (`TerrainSpec::give_relief`).
#[derive(Clone)]
pub struct Given(pub Arc<dyn GivenRelief>);

impl std::fmt::Debug for Given {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Given({:016x})", self.0.print())
    }
}

impl PartialEq for Given {
    fn eq(&self, o: &Self) -> bool {
        self.0.print() == o.0.print()
    }
}

/// A zone in a made tile: its nodes, then the least and the most of each block of 2, 4, 8 and 16 of them.
struct MadeZone {
    nodes: [u8; ZONE_SIDE * ZONE_SIDE],
    least: [u8; blocks(ZONE_BITS)],
    most: [u8; blocks(ZONE_BITS)],
}

struct MadeTile {
    heights: [f32; TILE_SIDE * TILE_SIDE],
    /// Level 0: the least and the most of each block of 2, 4 … 64 nodes, one level after the other. Above, of the whole tile, its slack taken
    /// off and added, first in each.
    least: [f32; blocks(TILE_BITS)],
    most: [f32; blocks(TILE_BITS)],
    /// Where each zone is in `zones`, `NONE` where it is nowhere in the tile.
    zone_at: Box<[u8]>,
    zones: Vec<MadeZone>,
}

const NONE: u8 = 255;

/// Blocks of every level of a square of `2^bits` nodes a side, from blocks of 2 nodes.
const fn blocks(bits: u32) -> usize {
    let (mut n, mut b) = (0, 0);
    while b < bits {
        n += 1 << (2 * b);
        b += 1;
    }
    n
}

/// Where the blocks of `2^level` nodes begin among them.
#[inline]
fn blocks_at(bits: u32, level: u32) -> usize {
    (1..level).map(|l| 1usize << (2 * (bits - l))).sum::<usize>()
}

type Page = Box<[OnceLock<Box<MadeTile>>]>;

struct Level {
    tiles: [i32; 2],
    pages: Box<[OnceLock<Page>]>,
    across: usize,
}

/// The tiles of a given relief, made as they are asked.
pub struct MapTiles {
    source: Arc<dyn GivenRelief>,
    /// The map's nodes along x and z.
    nodes: [i32; 2],
    zones: usize,
    levels: Vec<Level>,
    made: AtomicUsize,
}

impl std::fmt::Debug for MapTiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MapTiles({:016x}, {} by {} nodes, {} tiles made)", self.source.print(), self.nodes[0], self.nodes[1], self.made())
    }
}

impl MapTiles {
    pub fn new(source: Arc<dyn GivenRelief>) -> Result<Self, SceneError> {
        let (step, [lo, hi]) = (source.step() as i64, source.extent());
        if step < crate::heightmap::HEIGHTMAP_STEP as i64 || step > 256 {
            return Err(SceneError::validation(format!("a given relief's step: {step} voxels, expected 4 to 256")));
        }
        let mut nodes = [0i32; 2];
        for a in 0..2 {
            let long = hi[a] as i64 - lo[a] as i64;
            if long < step || long % step != 0 {
                return Err(SceneError::validation(format!("a given relief's extent: {} to {}, expected a whole number of steps of {step} voxels", lo[a], hi[a])));
            }
            nodes[a] = (long / step) as i32 + 1;
        }
        let zones = source.zones().len();
        if zones > crate::zones::MAX_ZONES {
            return Err(SceneError::validation(format!("a given relief's zones: {zones}, at most {}", crate::zones::MAX_ZONES)));
        }
        let mut levels = Vec::new();
        let mut tiles = nodes.map(|n| (n + TILE_NODES - 1) >> TILE_BITS);
        loop {
            let pages = tiles.map(|n| (n as usize).div_ceil(PAGE));
            levels.push(Level { tiles, pages: (0..pages[0] * pages[1]).map(|_| OnceLock::new()).collect(), across: pages[0] });
            if tiles == [1, 1] {
                break;
            }
            tiles = tiles.map(|n| (n + 1) >> 1);
        }
        Ok(Self { source, nodes, zones, levels, made: AtomicUsize::new(0) })
    }

    pub fn source(&self) -> &Arc<dyn GivenRelief> {
        &self.source
    }

    /// The map's nodes along x and z.
    pub fn nodes(&self) -> [i32; 2] {
        self.nodes
    }

    /// The tiles made so far.
    pub fn made(&self) -> usize {
        self.made.load(Ordering::Relaxed)
    }

    /// Tile `(x, z)` of a level: one of the map's.
    #[inline]
    fn tile(&self, level: usize, x: i32, z: i32) -> &MadeTile {
        let l = &self.levels[level];
        debug_assert!(x >= 0 && z >= 0 && x < l.tiles[0] && z < l.tiles[1], "tile {x}, {z} of level {level}");
        let (x, z) = (x as usize, z as usize);
        let page = l.pages[x / PAGE + l.across * (z / PAGE)].get_or_init(|| (0..PAGE * PAGE).map(|_| OnceLock::new()).collect());
        page[x % PAGE + PAGE * (z % PAGE)].get_or_init(|| self.make(TileAt { level: level as u8, x: x as i32, z: z as i32 }))
    }

    #[cold]
    fn make(&self, at: TileAt) -> Box<MadeTile> {
        self.made.fetch_add(1, Ordering::Relaxed);
        let mut t = ReliefTile::default();
        self.source.tile(at, &mut t);
        assert!(t.heights.len() == TILE_SIDE * TILE_SIDE, "a given relief's tile {at:?}: {} heights, expected {}", t.heights.len(), TILE_SIDE * TILE_SIDE);
        assert!(t.heights.iter().chain(&t.slack).all(|v| v.is_finite()), "a given relief's tile {at:?}: a height or a slack that is no number");
        let mut made = Box::new(MadeTile {
            heights: [0.0; TILE_SIDE * TILE_SIDE],
            least: [0.0; blocks(TILE_BITS)],
            most: [0.0; blocks(TILE_BITS)],
            zone_at: vec![NONE; self.zones].into(),
            zones: Vec::with_capacity(t.zones.len()),
        });
        made.heights.copy_from_slice(&t.heights);
        let h = &mut made.heights;
        let node = |i: i32, j: i32| (i + TILE_BORDER) as usize + TILE_SIDE * (j + TILE_BORDER) as usize;
        if at.level == 0 {
            // (past the map's last nodes, theirs: as a map held whole goes on)
            let last = [self.nodes[0] - 1 - at.x * TILE_NODES, self.nodes[1] - 1 - at.z * TILE_NODES];
            let first = [-at.x * TILE_NODES, -at.z * TILE_NODES];
            for j in -TILE_BORDER..TILE_NODES + TILE_BORDER {
                for i in -TILE_BORDER..TILE_NODES + TILE_BORDER {
                    let (ci, cj) = (i.clamp(first[0], last[0]), j.clamp(first[1], last[1]));
                    if (ci, cj) != (i, j) {
                        h[node(i, j)] = t.heights[node(ci, cj)];
                    }
                }
            }
            bounds_of(TILE_BITS, |i, j| h[node(i as i32, j as i32)], &mut made.least, &mut made.most, f32::min, f32::max);
        } else {
            // (over the next tile's first nodes: the surface between them and its last)
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for j in 0..=TILE_NODES {
                for i in 0..=TILE_NODES {
                    let v = h[node(i, j)];
                    (lo, hi) = (lo.min(v), hi.max(v));
                }
            }
            (made.least[0], made.most[0]) = (lo - t.slack[0].max(0.0), hi + t.slack[1].max(0.0));
        }
        for (k, nodes) in t.zones {
            assert!((k as usize) < self.zones && nodes.len() == ZONE_SIDE * ZONE_SIDE, "a given relief's tile {at:?}: zone {k}, {} weights", nodes.len());
            let mut z = MadeZone { nodes: [0; ZONE_SIDE * ZONE_SIDE], least: [0; blocks(ZONE_BITS)], most: [0; blocks(ZONE_BITS)] };
            z.nodes.copy_from_slice(&nodes);
            bounds_of(ZONE_BITS, |i, j| nodes[i + ZONE_SIDE * j], &mut z.least, &mut z.most, u8::min, u8::max);
            made.zone_at[k as usize] = made.zones.len() as u8;
            made.zones.push(z);
        }
        made
    }

    /// The heights of the tile that has node `(i, j)` of the finest level, one of the map's, and where it is among them: those up to
    /// `TILE_BORDER` nodes from it are around it, `TILE_SIDE` to a row.
    #[inline]
    pub(crate) fn around(&self, i: i32, j: i32) -> (&[f32; TILE_SIDE * TILE_SIDE], usize) {
        let t = self.tile(0, i >> TILE_BITS, j >> TILE_BITS);
        let at = ((i & (TILE_NODES - 1)) + TILE_BORDER) as usize + TILE_SIDE * ((j & (TILE_NODES - 1)) + TILE_BORDER) as usize;
        (&t.heights, at)
    }

    /// The least and the most of block `(i, j)` of `2^level` nodes a side of the finest level: those of its nodes up to a tile, of what may
    /// stand there above.
    pub(crate) fn block(&self, level: u32, i: i32, j: i32) -> [f32; 2] {
        if level == 0 {
            let (h, at) = self.around(i, j);
            return [h[at]; 2];
        }
        if level > TILE_BITS {
            let t = self.tile((level - TILE_BITS) as usize, i, j);
            return [t.least[0], t.most[0]];
        }
        let sh = TILE_BITS - level;
        let t = self.tile(0, i >> sh, j >> sh);
        let at = blocks_at(TILE_BITS, level) + (i & ((1 << sh) - 1)) as usize + ((j & ((1 << sh) - 1)) as usize) * (1 << sh);
        [t.least[at], t.most[at]]
    }

    /// Zone `k`'s weights at its nodes `(i, j)`, `(i + 1, j)`, `(i, j + 1)` and `(i + 1, j + 1)`, the first one of the map's.
    #[inline]
    pub(crate) fn zone_cell(&self, k: usize, i: i32, j: i32) -> [u8; 4] {
        let t = self.tile(0, i >> ZONE_BITS, j >> ZONE_BITS);
        let z = t.zone_at[k];
        if z == NONE {
            return [0; 4];
        }
        let n = &t.zones[z as usize].nodes;
        let at = (i & ((1 << ZONE_BITS) - 1)) as usize + ZONE_SIDE * (j & ((1 << ZONE_BITS) - 1)) as usize;
        [n[at], n[at + 1], n[at + ZONE_SIDE], n[at + ZONE_SIDE + 1]]
    }

    /// Zone `k`'s least and most over block `(i, j)` of `2^level` of its nodes a side: above a tile, nothing where it is nowhere, else anything.
    pub(crate) fn zone_block(&self, k: usize, level: u32, i: i32, j: i32) -> [u8; 2] {
        if level > ZONE_BITS {
            let t = self.tile((level - ZONE_BITS) as usize, i, j);
            return if t.zone_at[k] == NONE { [0, 0] } else { [0, 255] };
        }
        let sh = ZONE_BITS - level;
        let t = self.tile(0, i >> sh, j >> sh);
        let z = t.zone_at[k];
        if z == NONE {
            return [0, 0];
        }
        let (z, mask) = (&t.zones[z as usize], (1 << sh) - 1);
        let (x, y) = ((i & mask) as usize, (j & mask) as usize);
        if level == 0 {
            return [z.nodes[x + ZONE_SIDE * y]; 2];
        }
        let at = blocks_at(ZONE_BITS, level) + x + (y << sh);
        [z.least[at], z.most[at]]
    }
}

/// The least and the most of each block of 2, 4 … `2^bits` nodes a side of a square of `2^bits`, one level after the other.
fn bounds_of<T: Copy>(bits: u32, node: impl Fn(usize, usize) -> T, least: &mut [T], most: &mut [T], min: fn(T, T) -> T, max: fn(T, T) -> T) {
    for level in 1..=bits {
        let (at, from, side) = (blocks_at(bits, level), blocks_at(bits, level - 1), 1usize << (bits - level));
        for j in 0..side {
            for i in 0..side {
                let four = [(2 * i, 2 * j), (2 * i + 1, 2 * j), (2 * i, 2 * j + 1), (2 * i + 1, 2 * j + 1)];
                let of = |(x, y): (usize, usize)| if level == 1 { (node(x, y), node(x, y)) } else { (least[from + x + 2 * side * y], most[from + x + 2 * side * y]) };
                let (lo, hi) = four[1..].iter().fold(of(four[0]), |(lo, hi), &q| (min(lo, of(q).0), max(hi, of(q).1)));
                (least[at + i + side * j], most[at + i + side * j]) = (lo, hi);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blocks_of_a_tile_follow_each_other() {
        assert_eq!(blocks(TILE_BITS), 1365);
        assert_eq!((1..=TILE_BITS).map(|l| blocks_at(TILE_BITS, l)).collect::<Vec<_>>(), [0, 1024, 1280, 1344, 1360, 1364]);
        assert_eq!((1..=ZONE_BITS).map(|l| blocks_at(ZONE_BITS, l)).collect::<Vec<_>>(), [0, 64, 80, 84]);
    }
}
