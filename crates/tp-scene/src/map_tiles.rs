//! A map of heights and zones read tile by tile: what a game gives (`GivenRelief`) in place of a map held whole (`HeightGrid::data`), where no
//! memory would hold it. The same readers (`grid_at`, `grid_range`, the zones') ask one or the other.
//!
//! **No lock at a reading:** a tile is made once, by who asks for it first (the others wait for that one), never changes, and is found by two
//! steps in tables that only ever fill (`OnceLock`). Nothing is let go yet: what was made stays as long as the map.
//!
//! **Read as finely as it is seen:** what is made of cells of `s` voxels reads the level whose nodes are at most `COARSE * s` apart
//! (`MapTiles::level_for`), the same on the processor and on the card. Columns, bodies and questions read level 0.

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
/// Nodes at most as many cells apart, for cells larger than the finest step (two pixels where a cell is about one: a spline bends between).
const COARSE: i32 = 2;
/// How far a zone's weight at a finer level may stand from a coarser tile's at the same place: what `GivenRelief::tile` promises.
pub const ZONE_SLACK: i32 = 32;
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
    /// nowhere in the tile, at any finer level either. Where a finer level's weight stands more than `ZONE_SLACK` from this one's, the
    /// matter seen there may wait for the finer tile.
    pub zones: Vec<(u8, Vec<u8>)>,
    /// How far (voxels) a height read at any finer level may stand under this tile's surface, and over it. Nothing at level 0. Too small,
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
pub(crate) struct MadeZone {
    nodes: [u8; ZONE_SIDE * ZONE_SIDE],
    least: [u8; blocks(ZONE_BITS)],
    most: [u8; blocks(ZONE_BITS)],
}

impl MadeZone {
    pub(crate) fn new(nodes: &[u8]) -> Self {
        let mut z = Self { nodes: [0; ZONE_SIDE * ZONE_SIDE], least: [0; blocks(ZONE_BITS)], most: [0; blocks(ZONE_BITS)] };
        z.nodes.copy_from_slice(nodes);
        bounds_of(ZONE_BITS, |i, j| nodes[i + ZONE_SIDE * j], &mut z.least, &mut z.most, u8::min, u8::max);
        z
    }

    /// Told to stand between anything: what a finer level says of it is not known.
    pub(crate) fn unbound(mut self) -> Self {
        (self.least, self.most) = ([0; blocks(ZONE_BITS)], [255; blocks(ZONE_BITS)]);
        self
    }

    /// Its weights at the corners of cell `(i, j)`, counted from the map's first one.
    #[inline]
    pub(crate) fn cell(&self, i: i32, j: i32) -> [u8; 4] {
        let at = (i & ((1 << ZONE_BITS) - 1)) as usize + ZONE_SIDE * (j & ((1 << ZONE_BITS) - 1)) as usize;
        [self.nodes[at], self.nodes[at + 1], self.nodes[at + ZONE_SIDE], self.nodes[at + ZONE_SIDE + 1]]
    }

    /// The least and the most of its block `(i, j)` of `2^up` nodes a side, `up` at most a tile's.
    pub(crate) fn block(&self, up: u32, i: i32, j: i32) -> [u8; 2] {
        let sh = ZONE_BITS - up;
        let (x, y) = ((i & ((1 << sh) - 1)) as usize, (j & ((1 << sh) - 1)) as usize);
        if up == 0 {
            return [self.nodes[x + ZONE_SIDE * y]; 2];
        }
        let at = blocks_at(ZONE_BITS, up) + x + (y << sh);
        [self.least[at], self.most[at]]
    }

    /// As the card reads it (`ZONE_BYTES`); nothing where it is nowhere in the tile.
    pub(crate) fn send(zone: Option<&Self>, to: &mut Vec<u8>) {
        let end = to.len() + ZONE_BYTES;
        if let Some(z) = zone {
            for part in [&z.nodes[..], &z.least, &z.most, &[1]] {
                to.extend_from_slice(part);
            }
        }
        to.resize(end, 0);
    }
}

struct MadeTile {
    heights: [f32; TILE_SIDE * TILE_SIDE],
    /// The least and the most of each block of 2, 4 … 64 of its own nodes, one level after the other.
    least: [f32; blocks(TILE_BITS)],
    most: [f32; blocks(TILE_BITS)],
    slack: [f32; 2],
    /// What its surface and every finer one stand between, over the whole tile.
    whole: [f32; 2],
    /// Where each zone is in `zones`, `NONE` where it is nowhere in the tile.
    zone_at: Box<[u8]>,
    zones: Vec<MadeZone>,
}

const NONE: u8 = 255;

/// A tile's words on the card, its zones apart (`MapTiles::words`).
pub const TILE_WORDS: usize = TILE_SIDE * TILE_SIDE + 2 * blocks(TILE_BITS) + 2;
/// A zone's bytes there, the last one telling whether it is somewhere in the tile.
pub const ZONE_BYTES: usize = ZONE_SIDE * ZONE_SIDE + 2 * blocks(ZONE_BITS) + 1;

/// The tiles a node of the tree reads: `n` a side from `(x, z)` of a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeTiles {
    pub level: u32,
    pub at: [i32; 2],
    pub n: [i32; 2],
}

impl NodeTiles {
    pub fn iter(self) -> impl Iterator<Item = TileAt> {
        (0..self.n[0] * self.n[1]).map(move |k| TileAt { level: self.level as u8, x: self.at[0] + k % self.n[0], z: self.at[1] + k / self.n[0] })
    }
}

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

struct Level {
    /// The map's nodes at this level: its last ones on its edge or past it.
    nodes: [i32; 2],
    tiles: [i32; 2],
}

type Page<T> = Box<[OnceLock<Box<T>>]>;

/// What is made once of each tile of a map, every level's: found by two steps in tables that only ever fill.
pub(crate) struct Table<T> {
    /// By level, its pages and how many along x.
    levels: Vec<(Box<[OnceLock<Page<T>>]>, usize)>,
}

impl<T> Table<T> {
    fn new(levels: &[Level]) -> Self {
        let pages = |l: &Level| l.tiles.map(|n| (n as usize).div_ceil(PAGE));
        Self { levels: levels.iter().map(|l| ((0..pages(l)[0] * pages(l)[1]).map(|_| OnceLock::new()).collect(), pages(l)[0])).collect() }
    }

    /// What is made of tile `at`, here if it was not: `make` asks no other of this table.
    #[inline]
    pub(crate) fn get(&self, at: TileAt, make: impl FnOnce() -> Box<T>) -> &T {
        let (pages, across) = &self.levels[at.level as usize];
        let (x, z) = (at.x as usize, at.z as usize);
        let page = pages[x / PAGE + across * (z / PAGE)].get_or_init(|| (0..PAGE * PAGE).map(|_| OnceLock::new()).collect());
        page[x % PAGE + PAGE * (z % PAGE)].get_or_init(make)
    }

    /// Whether it is made, hence read without a wait.
    pub(crate) fn there(&self, at: TileAt) -> bool {
        let (pages, across) = &self.levels[at.level as usize];
        let (x, z) = (at.x as usize, at.z as usize);
        pages[x / PAGE + across * (z / PAGE)].get().is_some_and(|p| p[x % PAGE + PAGE * (z % PAGE)].get().is_some())
    }
}

/// The tiles of a given relief, made as they are asked.
pub struct MapTiles {
    source: Arc<dyn GivenRelief>,
    /// The map's nodes along x and z.
    nodes: [i32; 2],
    zones: usize,
    levels: Vec<Level>,
    tiles: Table<MadeTile>,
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
        let mut levels: Vec<Level> = Vec::new();
        while levels.last().is_none_or(|l| l.tiles != [1, 1]) {
            let nodes = nodes.map(|n| ((n - 1 + (1 << levels.len()) - 1) >> levels.len()) + 1);
            let tiles = nodes.map(|n| (n + TILE_NODES - 1) >> TILE_BITS);
            levels.push(Level { nodes, tiles });
        }
        Ok(Self { source, nodes, zones, tiles: Table::new(&levels), levels, made: AtomicUsize::new(0) })
    }

    /// A table for what else is made of each of its tiles.
    pub(crate) fn table<T>(&self) -> Table<T> {
        Table::new(&self.levels)
    }

    /// How many zones it gives.
    pub fn zones(&self) -> usize {
        self.zones
    }

    pub fn source(&self) -> &Arc<dyn GivenRelief> {
        &self.source
    }

    /// The map's nodes along x and z.
    pub fn nodes(&self) -> [i32; 2] {
        self.nodes
    }

    /// Its tiles, every level's together.
    pub fn tiles(&self) -> usize {
        self.levels.iter().map(|l| l.tiles[0] as usize * l.tiles[1] as usize).sum()
    }

    /// Its nodes at a level.
    pub fn nodes_at(&self, level: u32) -> [i32; 2] {
        self.levels[level as usize].nodes
    }

    /// Its levels.
    pub fn levels(&self) -> u32 {
        self.levels.len() as u32
    }

    /// The level read by what is made of cells of `s` voxels.
    pub fn level_for(&self, s: i32) -> u32 {
        let (step, most) = (self.source.step() as i64, COARSE as i64 * s as i64);
        (1..self.levels.len() as u32).take_while(|&l| step << l <= most).last().unwrap_or(0)
    }

    /// The tiles made so far.
    pub fn made(&self) -> usize {
        self.made.load(Ordering::Relaxed)
    }

    /// Tile `(x, z)` of a level: one of the map's.
    #[inline]
    fn tile(&self, level: usize, x: i32, z: i32) -> &MadeTile {
        debug_assert!(x >= 0 && z >= 0 && x < self.levels[level].tiles[0] && z < self.levels[level].tiles[1], "tile {x}, {z} of level {level}");
        let at = TileAt { level: level as u8, x, z };
        self.tiles.get(at, || self.make(at))
    }

    /// Whether a tile is made, hence read without a wait.
    pub fn ready(&self, at: TileAt) -> bool {
        self.tiles.there(at)
    }

    /// Tile `at` made here if it was not.
    pub fn prepare(&self, at: TileAt) {
        self.tile(at.level as usize, at.x, at.z);
    }

    /// Those tiles made now where they were not, on every thread.
    pub fn prepare_all(&self, tiles: impl Iterator<Item = TileAt>) {
        each(tiles.filter(|&t| !self.ready(t)).collect(), |t| self.prepare(t));
    }

    /// Whether zone `k` is somewhere in tile `at`.
    pub(crate) fn zone_in(&self, at: TileAt, k: usize) -> bool {
        self.tile(at.level as usize, at.x, at.z).zone_at[k] != NONE
    }

    /// Tile `at` as the card reads it (`TILE_WORDS` words, then `ZONE_BYTES` for each of the map's zones): its heights, the least then the
    /// most of its blocks, its slack; a zone's nodes then the least and the most of its blocks, nothing where it is nowhere. Made here if it
    /// was not.
    pub fn words(&self, at: TileAt, heights: &mut Vec<f32>, zones: &mut Vec<u8>) {
        let t = self.tile(at.level as usize, at.x, at.z);
        for part in [&t.heights[..], &t.least, &t.most, &t.slack] {
            heights.extend_from_slice(part);
        }
        for &z in &t.zone_at {
            MadeZone::send((z != NONE).then(|| &t.zones[z as usize]), zones);
        }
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
            slack: if at.level == 0 { [0.0; 2] } else { t.slack.map(|v| v.max(0.0)) },
            whole: [0.0; 2],
            zone_at: vec![NONE; self.zones].into(),
            zones: Vec::with_capacity(t.zones.len()),
        });
        made.heights.copy_from_slice(&t.heights);
        let h = &mut made.heights;
        let node = |i: i32, j: i32| (i + TILE_BORDER) as usize + TILE_SIDE * (j + TILE_BORDER) as usize;
        // (past the map's last nodes, theirs: as a map held whole goes on)
        let nodes = self.levels[at.level as usize].nodes;
        let last = [nodes[0] - 1 - at.x * TILE_NODES, nodes[1] - 1 - at.z * TILE_NODES];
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
        // (over the next tile's first nodes and the one before its own: those a spline reads within it)
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for j in -1..=TILE_NODES + 1 {
            for i in -1..=TILE_NODES + 1 {
                let v = h[node(i, j)];
                (lo, hi) = (lo.min(v), hi.max(v));
            }
        }
        made.whole = [lo - made.slack[0], hi + made.slack[1]];
        for (k, nodes) in t.zones {
            assert!((k as usize) < self.zones && nodes.len() == ZONE_SIDE * ZONE_SIDE, "a given relief's tile {at:?}: zone {k}, {} weights", nodes.len());
            made.zone_at[k as usize] = made.zones.len() as u8;
            made.zones.push(MadeZone::new(&nodes));
        }
        made
    }

    /// The heights of the tile that has node `(i, j)` of a level, one of the map's, and where it is among them: those up to `TILE_BORDER`
    /// nodes from it are around it, `TILE_SIDE` to a row.
    #[inline]
    pub(crate) fn around(&self, level: u32, i: i32, j: i32) -> (&[f32; TILE_SIDE * TILE_SIDE], usize) {
        let t = self.tile(level as usize, i >> TILE_BITS, j >> TILE_BITS);
        let at = ((i & (TILE_NODES - 1)) + TILE_BORDER) as usize + TILE_SIDE * ((j & (TILE_NODES - 1)) + TILE_BORDER) as usize;
        (&t.heights, at)
    }

    /// What the surface between nodes `a` and `b` of a level (some of the map's) stands between, at this level and at every finer one: from
    /// its tiles' own nodes over four of them a side, from coarser tiles beyond.
    pub(crate) fn range(&self, level: u32, a: [i32; 2], b: [i32; 2]) -> [f64; 2] {
        let mut up = 0;
        while (0..2).any(|k| (b[k] >> up) - (a[k] >> up) > if up < TILE_BITS { 1 } else { 3 }) {
            up += 1;
        }
        let (mut lo, mut hi, mut slack) = (f32::INFINITY, f32::NEG_INFINITY, [0.0f32; 2]);
        for j in (a[1] >> up)..=(b[1] >> up) {
            for i in (a[0] >> up)..=(b[0] >> up) {
                let [least, most] = if up > TILE_BITS {
                    self.tile((level + up - TILE_BITS) as usize, i, j).whole
                } else {
                    let sh = TILE_BITS - up;
                    let t = self.tile(level as usize, i >> sh, j >> sh);
                    slack = [slack[0].max(t.slack[0]), slack[1].max(t.slack[1])];
                    if up == 0 {
                        [t.heights[((i & (TILE_NODES - 1)) + TILE_BORDER) as usize + TILE_SIDE * ((j & (TILE_NODES - 1)) + TILE_BORDER) as usize]; 2]
                    } else {
                        let at = blocks_at(TILE_BITS, up) + (i & ((1 << sh) - 1)) as usize + ((j & ((1 << sh) - 1)) as usize) * (1 << sh);
                        [t.least[at], t.most[at]]
                    }
                };
                (lo, hi) = (lo.min(least), hi.max(most));
            }
        }
        [(lo - slack[0]) as f64, (hi + slack[1]) as f64]
    }

    /// Zone `k`'s weights at its nodes `(i, j)`, `(i + 1, j)`, `(i, j + 1)` and `(i + 1, j + 1)` of a level, the first one of the map's.
    #[inline]
    pub(crate) fn zone_cell(&self, level: u32, k: usize, i: i32, j: i32) -> [u8; 4] {
        let t = self.tile(level as usize, i >> ZONE_BITS, j >> ZONE_BITS);
        match t.zone_at[k] {
            NONE => [0; 4],
            z => t.zones[z as usize].cell(i, j),
        }
    }

    /// Zone `k`'s least and most over block `(i, j)` of `2^up` of its nodes a side of a level, at every finer one too: larger than a tile,
    /// nothing where it is nowhere, else anything.
    pub(crate) fn zone_block(&self, level: u32, k: usize, up: u32, i: i32, j: i32) -> [i32; 2] {
        if up > ZONE_BITS {
            return if self.zone_in(TileAt { level: (level + up - ZONE_BITS) as u8, x: i, z: j }, k) { [0, 255] } else { [0, 0] };
        }
        let sh = ZONE_BITS - up;
        let t = self.tile(level as usize, i >> sh, j >> sh);
        let z = t.zone_at[k];
        if z == NONE {
            return [0, 0];
        }
        let [lo, hi] = t.zones[z as usize].block(up, i, j);
        let slack = if level == 0 { 0 } else { ZONE_SLACK };
        [(lo as i32 - slack).max(0), (hi as i32 + slack).min(255)]
    }
}

/// `f` of each of them, on every thread.
pub(crate) fn each(of: Vec<TileAt>, f: impl Fn(TileAt) + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        of.into_par_iter().for_each(f);
    }
    #[cfg(target_arch = "wasm32")]
    of.into_iter().for_each(f);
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
    fn the_card_counts_its_tiles_the_same() {
        // (terrain_gen.wgsl: TILE_WORDS, TILE_ROW, 4624, 7354; 460, 289, 85)
        assert_eq!((TILE_WORDS, TILE_SIDE, TILE_SIDE * TILE_SIDE, TILE_WORDS - 2), (7356, 68, 4624, 7354));
        assert_eq!((ZONE_BYTES, ZONE_SIDE * ZONE_SIDE, blocks(ZONE_BITS)), (460, 289, 85));
        assert!((1..=TILE_BITS).all(|l| blocks_at(TILE_BITS, l) == (4096 - (1 << (2 * (7 - l)))) / 3));
        assert!((1..=ZONE_BITS).all(|l| blocks_at(ZONE_BITS, l) == (256 - (1 << (2 * (5 - l)))) / 3));
    }

    #[test]
    fn the_blocks_of_a_tile_follow_each_other() {
        assert_eq!(blocks(TILE_BITS), 1365);
        assert_eq!((1..=TILE_BITS).map(|l| blocks_at(TILE_BITS, l)).collect::<Vec<_>>(), [0, 1024, 1280, 1344, 1360, 1364]);
        assert_eq!((1..=ZONE_BITS).map(|l| blocks_at(ZONE_BITS, l)).collect::<Vec<_>>(), [0, 64, 80, 84]);
    }
}
