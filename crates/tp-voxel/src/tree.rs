//! Continuous per-pixel LOD brick tree (`BrickTree`), majority/thin/coverage reductions,
//! and conservative `4³` sub-block occupancy propagation, matching `brick-tree.ts`.

use std::sync::{Arc, OnceLock};

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::{DVec3, IVec3, cover_hash};

use crate::brick::{BRICK_CELLS, Brick, BrickKey, count_solid_cells, subblock_mask, uniform_material_of};
use crate::normals::NORMAL_BYTES;
use crate::volume::SparseVolume;

/// GPU node table stride (`i32`s per node: content, first_child, parent, level).
pub const NODE_INTS: usize = 4;
/// Default maximum cell angular size in pixels (at 890p reference height).
pub const TREE_DETAIL: f64 = 2.0;
/// Maximum LOD level keeping 2-3 sub-cell thin features.
pub const THIN_LEVEL: u8 = 5;
/// Maximum LOD level keeping 1-sub-cell slanted thin features (branches/rods).
pub const THIN_SINGLE: u8 = 3;
/// Maximum solid neighbour fraction in the `4³` shell around a `2³` block for thin retention.
pub const THIN_SHELL: f64 = 0.2;
/// Full cell coverage byte value.
pub const COVER_FULL: u8 = 255;

/// Thin-feature retention policy during reduction (`brick-tree.ts:thinAt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinMode {
    Off,
    Pair,
    Single,
}

#[inline]
pub const fn thin_at(k: u8) -> ThinMode {
    if k <= THIN_SINGLE {
        ThinMode::Single
    } else if k <= THIN_LEVEL {
        ThinMode::Pair
    } else {
        ThinMode::Off
    }
}

/// Content of a tree node: empty (`0`), uniform material, or detailed `16³` brick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeContent {
    Empty,
    Uniform(u8),
    Detailed(Box<[u8; BRICK_CELLS]>),
}

/// Borrowed view of a node's content for reduction functions.
#[derive(Clone, Copy, Debug)]
pub enum NodeCellsRef<'a> {
    Empty,
    Uniform(u8),
    Detailed(&'a [u8; BRICK_CELLS]),
}

impl NodeContent {
    #[inline]
    pub fn as_ref(&self) -> NodeCellsRef<'_> {
        match self {
            NodeContent::Empty => NodeCellsRef::Empty,
            NodeContent::Uniform(m) => NodeCellsRef::Uniform(*m),
            NodeContent::Detailed(b) => NodeCellsRef::Detailed(b),
        }
    }
}

/// Result returned by [`NodeSource::content`].
pub struct GeneratedNode {
    pub content: NodeContent,
    pub normals: Option<Box<[u8; NORMAL_BYTES]>>,
}

/// Provider of node structure and content for [`BrickTree::build`].
pub trait NodeSource {
    /// Structure classification for node `(k, bx, by, bz)`:
    /// - `>= 0`: guaranteed uniform (`0` empty, `m > 0` uniform material at all finer levels)
    /// - `-1`: mixed / unknown
    /// - `-2`: unknown and entirely buried under the relief
    fn structure(&self, k: u8, bx: i32, by: i32, bz: i32) -> i32;
    fn content(&self, k: u8, bx: i32, by: i32, bz: i32) -> GeneratedNode;
}

/// Count solid and in-bounds cells in the 56-cell shell of the `4³` box around
/// the `2³` block starting at `(x, y, z)` in grid `c` of shape `(dx, dy, dz)`.
#[inline]
fn shell_of(c: &[u8], dx: usize, dy: usize, dz: usize, x: usize, y: usize, z: usize) -> (u32, u32) {
    let mut known = 0u32;
    let mut full = 0u32;
    let xi = x as isize;
    let yi = y as isize;
    let zi = z as isize;
    let dxi = dx as isize;
    let dyi = dy as isize;
    let dzi = dz as isize;
    for k in -1..3isize {
        let zz = zi + k;
        if zz < 0 || zz >= dzi {
            continue;
        }
        for j in -1..3isize {
            let yy = yi + j;
            if yy < 0 || yy >= dyi {
                continue;
            }
            let inner = (k == 0 || k == 1) && (j == 0 || j == 1);
            let row = dx * (yy as usize + dy * (zz as usize));
            for i in -1..3isize {
                let xx = xi + i;
                if xx < 0 || xx >= dxi || (inner && (i == 0 || i == 1)) {
                    continue;
                }
                known += 1;
                if c[row + xx as usize] != 0 {
                    full += 1;
                }
            }
        }
    }
    (known, full)
}

/// Returns whether the `4³` shell around `(x, y, z)` holds at most `THIN_SHELL` solid fraction.
#[inline]
pub fn thin_around(c: &[u8], dx: usize, dy: usize, dz: usize, x: usize, y: usize, z: usize) -> bool {
    let (known, full) = shell_of(c, dx, dy, dz, x, y, z);
    (full as f64) <= THIN_SHELL * (known as f64)
}

/// Thin-part retention check matching `brick-tree.ts:keepsThin`.
#[inline]
pub fn keeps_thin(
    total: u8,
    single: bool,
    c: &[u8],
    dx: usize,
    dy: usize,
    dz: usize,
    x: usize,
    y: usize,
    z: usize,
) -> bool {
    if total < if single { 1 } else { 2 } {
        return false;
    }
    let (known, full) = shell_of(c, dx, dy, dz, x, y, z);
    (full as f64) <= THIN_SHELL * (known as f64) && (total >= 2 || full >= 2)
}

/// Majority reduction of a `2³` sub-cell block `(2x..2x+2, 2y..2y+2, 2z..2z+2)` in brick `c`,
/// matching `brick-tree.ts:majority`.
#[inline]
pub fn majority(c: &[u8; BRICK_CELLS], x: usize, y: usize, z: usize, thin: ThinMode) -> u8 {
    let mut mats = [0u8; 8];
    let mut counts = [0u8; 8];
    let mut n = 0usize;
    for d in 0..8usize {
        let v = c[2 * x + (d & 1) + 16 * (2 * y + ((d >> 1) & 1)) + 256 * (2 * z + (d >> 2))];
        if v == 0 {
            continue;
        }
        let mut j = 0;
        while j < n && mats[j] != v {
            j += 1;
        }
        if j == n {
            mats[n] = v;
            counts[n] = 0;
            n += 1;
        }
        counts[j] += 1;
    }
    let mut total = 0u8;
    let mut best = 0usize;
    for j in 0..n {
        total += counts[j];
        if counts[j] > counts[best] {
            best = j;
        }
    }
    if total >= 4 {
        return mats[best];
    }
    if thin != ThinMode::Off
        && keeps_thin(total, thin == ThinMode::Single, c, 16, 16, 16, 2 * x, 2 * y, 2 * z)
    {
        mats[best]
    } else {
        0
    }
}

/// Round half towards +∞ for non-negative `f64`, matching JavaScript `Math.round`.
#[inline]
fn js_round_u8(v: f64) -> u8 {
    (v + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// Result of [`halve_grid`].
#[derive(Clone, Debug)]
pub struct HalvedGrid {
    pub dims: [usize; 3],
    pub cells: Vec<u8>,
    pub coverage: Option<Vec<u8>>,
}

/// Halve a dense cell grid (`x` fastest) with majority + thin retention + optional stochastic
/// foliage coverage (`cover`) and tracked coverage (`with_cover`), bit-exact with `brick-tree.ts:halveGrid`.
pub fn halve_grid(
    c: &[u8],
    dims: [usize; 3],
    thin: ThinMode,
    cover: Option<&[u8; 256]>,
    k: i32,
    cover_in: Option<&[u8]>,
    with_cover: bool,
) -> HalvedGrid {
    let [dx, dy, dz] = dims;
    let d = [
        ((dx + 1) / 2).max(1),
        ((dy + 1) / 2).max(1),
        ((dz + 1) / 2).max(1),
    ];
    let len = d[0] * d[1] * d[2];
    let mut out = vec![0u8; len];
    let mut cov_out = if with_cover { Some(vec![0u8; len]) } else { None };
    let mut mats = [0u8; 8];
    let mut counts = [0u8; 8];

    for z in 0..d[2] {
        for y in 0..d[1] {
            for x in 0..d[0] {
                let mut n = 0usize;
                let mut sum = 0u32;
                for o in 0..8usize {
                    let xx = 2 * x + (o & 1);
                    let yy = 2 * y + ((o >> 1) & 1);
                    let zz = 2 * z + (o >> 2);
                    if xx >= dx || yy >= dy || zz >= dz {
                        continue;
                    }
                    let i = xx + dx * (yy + dy * zz);
                    let v = c[i];
                    if v == 0 {
                        continue;
                    }
                    if cov_out.is_some() {
                        sum += cover_in.map_or(COVER_FULL as u32, |ci| ci[i] as u32);
                    }
                    let mut j = 0;
                    while j < n && mats[j] != v {
                        j += 1;
                    }
                    if j == n {
                        mats[n] = v;
                        counts[n] = 0;
                        n += 1;
                    }
                    counts[j] += 1;
                }
                let mut total = 0u8;
                let mut best = 0usize;
                for j in 0..n {
                    total += counts[j];
                    if counts[j] > counts[best] {
                        best = j;
                    }
                }
                let at = x + d[0] * (y + d[1] * z);
                if total >= 4
                    || (thin != ThinMode::Off
                        && keeps_thin(total, thin == ThinMode::Single, c, dx, dy, dz, 2 * x, 2 * y, 2 * z))
                {
                    out[at] = mats[best];
                    if let Some(ref mut co) = cov_out {
                        co[at] = js_round_u8(sum as f64 / 8.0).max(1);
                    }
                } else if total > 0 {
                    if let Some(cov_mask) = cover {
                        if cov_mask[mats[best] as usize] != 0
                            && (cover_hash(x as i32, y as i32, z as i32, k) % 8) < (total as u32)
                        {
                            out[at] = mats[best];
                            if let Some(ref mut co) = cov_out {
                                co[at] = COVER_FULL;
                            }
                        }
                    }
                }
            }
        }
    }

    HalvedGrid {
        dims: d,
        cells: out,
        coverage: cov_out,
    }
}

/// Halve a single `16³` brick into `8³` (`512`) coarse cells (and optional coverage),
/// matching `brick-tree.ts:halveBrick`.
pub fn halve_brick(
    b: &[u8; BRICK_CELLS],
    out: &mut [u8; 512],
    thin: ThinMode,
    mut coverage: Option<&mut [u8; 512]>,
) {
    for z in 0..8usize {
        for y in 0..8usize {
            for x in 0..8usize {
                let at = x + 8 * (y + 8 * z);
                let m = majority(b, x, y, z, thin);
                out[at] = m;
                if let Some(ref mut cov) = coverage {
                    if m == 0 {
                        cov[at] = 0;
                    } else {
                        let mut n = 0u32;
                        for d in 0..8usize {
                            if b[2 * x + (d & 1) + 16 * (2 * y + ((d >> 1) & 1)) + 256 * (2 * z + (d >> 2))]
                                != 0
                            {
                                n += 1;
                            }
                        }
                        cov[at] = js_round_u8((n as f64 * COVER_FULL as f64) / 8.0).max(1);
                    }
                }
            }
        }
    }
}

/// Read packed 4-bit `2³`-block coverage for cell index `i` (`0..4096`), matching `brick-tree.ts:coverAt`.
#[inline]
pub fn cover_at(packed: Option<&[u8; 256]>, i: usize) -> u8 {
    let Some(p) = packed else {
        return COVER_FULL;
    };
    let b = ((i & 15) >> 1) | ((((i >> 4) & 15) >> 1) << 3) | (((i >> 8) >> 1) << 6);
    let q = (p[b >> 1] >> (4 * (b & 1))) & 15;
    if q != 0 { q * 16 } else { COVER_FULL }
}

/// Pack per-cell coverage (`4096` bytes) into `512` 4-bit `2³`-block nibbles (`256` bytes),
/// `0` meaning whole (`>= 15.5/16`) or empty, matching `brick-tree.ts:packCover`.
pub fn pack_cover(cells: &[u8; BRICK_CELLS], coverage: &[u8; BRICK_CELLS]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for b in 0..512usize {
        let x = (b & 7) * 2;
        let y = ((b >> 3) & 7) * 2;
        let z = (b >> 6) * 2;
        let mut n = 0u32;
        let mut sum = 0u32;
        for o in 0..8usize {
            let i = x + (o & 1) + 16 * (y + ((o >> 1) & 1)) + 256 * (z + (o >> 2));
            if cells[i] != 0 {
                n += 1;
                sum += coverage[i] as u32;
            }
        }
        if n == 0 {
            continue;
        }
        let q = js_round_u8((sum as f64 / n as f64 / COVER_FULL as f64) * 16.0);
        if q < 16 {
            out[b >> 1] |= q.max(1) << (4 * (b & 1));
        }
    }
    out
}

/// Reduce packed coverage from 8 child octants into parent's packed `256`-byte coverage
/// (`None` when all occupied blocks are whole), matching `brick-tree.ts:reduceCover`.
pub fn reduce_cover(
    kids: &[NodeCellsRef<'_>; 8],
    kid_cover: &[Option<&[u8; 256]>; 8],
    parent: &[u8; BRICK_CELLS],
) -> Option<[u8; 256]> {
    let mut cov = [0u8; BRICK_CELLS];
    for i in 0..BRICK_CELLS {
        if parent[i] == 0 {
            continue;
        }
        let x = i & 15;
        let y = (i >> 4) & 15;
        let z = i >> 8;
        let o = (x >> 3) | ((y >> 3) << 1) | ((z >> 3) << 2);
        match kids[o] {
            NodeCellsRef::Empty => cov[i] = 0,
            NodeCellsRef::Uniform(_) => cov[i] = COVER_FULL,
            NodeCellsRef::Detailed(c) => {
                let kc = kid_cover[o];
                let j = ((x & 7) << 1) + (((y & 7) << 1) << 4) + (((z & 7) << 1) << 8);
                let mut sum = 0u32;
                for d in 0..8usize {
                    let s = j + (d & 1) + ((d >> 1) & 1) * 16 + (d >> 2) * 256;
                    if c[s] != 0 {
                        sum += cover_at(kc, s) as u32;
                    }
                }
                cov[i] = js_round_u8(sum as f64 / 8.0).max(1);
            }
        }
    }
    let out = pack_cover(parent, &cov);
    if out.iter().any(|&v| v != 0) {
        Some(out)
    } else {
        None
    }
}

/// Reduce child octant `o` (`x + 2y + 4z`) into octant `o` of `parent`, matching `brick-tree.ts:reduceOctant`.
pub fn reduce_octant(parent: &mut [u8; BRICK_CELLS], o: usize, child: NodeCellsRef<'_>, thin: ThinMode) {
    let ox = (o & 1) * 8;
    let oy = ((o >> 1) & 1) * 8;
    let oz = (o >> 2) * 8;
    match child {
        NodeCellsRef::Empty => {
            for z in 0..8 {
                for y in 0..8 {
                    let row = ox + 16 * (oy + y) + 256 * (oz + z);
                    parent[row..row + 8].fill(0);
                }
            }
        }
        NodeCellsRef::Uniform(m) => {
            for z in 0..8 {
                for y in 0..8 {
                    let row = ox + 16 * (oy + y) + 256 * (oz + z);
                    parent[row..row + 8].fill(m);
                }
            }
        }
        NodeCellsRef::Detailed(c) => {
            for z in 0..8 {
                for y in 0..8 {
                    let mut i = 32 * y + 512 * z;
                    let mut out = ox + 16 * (oy + y) + 256 * (oz + z);
                    for x in 0..8 {
                        let v = c[i];
                        parent[out] = if v == c[i + 1]
                            && v == c[i + 16]
                            && v == c[i + 17]
                            && v == c[i + 256]
                            && v == c[i + 257]
                            && v == c[i + 272]
                            && v == c[i + 273]
                        {
                            v
                        } else {
                            majority(c, x, y, z, thin)
                        };
                        i += 2;
                        out += 1;
                    }
                }
            }
        }
    }
}

/// Collapse a detailed brick into `Empty` or `Uniform(m)` when all 4096 cells match.
pub fn uniform_of(cells: Box<[u8; BRICK_CELLS]>) -> NodeContent {
    match uniform_material_of(&cells) {
        Some(0) => NodeContent::Empty,
        Some(m) => NodeContent::Uniform(m),
        None => NodeContent::Detailed(cells),
    }
}

/// Majority reduction of 8 child nodes into a single parent node, matching `brick-tree.ts:reduceChildren`.
pub fn reduce_children(children: &[NodeCellsRef<'_>; 8], thin: ThinMode) -> NodeContent {
    match children[0] {
        NodeCellsRef::Empty => {
            if children.iter().all(|c| matches!(c, NodeCellsRef::Empty)) {
                return NodeContent::Empty;
            }
        }
        NodeCellsRef::Uniform(m0) => {
            if children.iter().all(|c| matches!(c, NodeCellsRef::Uniform(m) if *m == m0)) {
                return NodeContent::Uniform(m0);
            }
        }
        NodeCellsRef::Detailed(_) => {}
    }
    let mut out = Box::new([0u8; BRICK_CELLS]);
    for o in 0..8 {
        reduce_octant(&mut out, o, children[o], thin);
    }
    uniform_of(out)
}

/// Halve a [`SparseVolume`] by majority reduction of `2×2×2` bricks, matching `brick-tree.ts:halveVolume`.
pub fn halve_volume(v: &SparseVolume, thin: ThinMode) -> SparseVolume {
    let dims = IVec3::new(
        ((v.dims.x + 1) / 2).max(1),
        ((v.dims.y + 1) / 2).max(1),
        ((v.dims.z + 1) / 2).max(1),
    );
    let mut out = SparseVolume::new(dims);
    let mut parents: FxHashSet<BrickKey> = FxHashSet::default();
    for &key in v.bricks.keys().chain(v.uniform.keys()) {
        let [x, y, z] = key.coords();
        parents.insert(BrickKey::new(x >> 1, y >> 1, z >> 1));
    }
    for key in parents {
        let [px, py, pz] = key.coords();
        let kids: [NodeCellsRef<'_>; 8] = std::array::from_fn(|o| {
            let k = BrickKey::new(
                2 * px + (o as u32 & 1),
                2 * py + ((o as u32 >> 1) & 1),
                2 * pz + (o as u32 >> 2),
            );
            if let Some(b) = v.bricks.get(&k) {
                NodeCellsRef::Detailed(&b.cells)
            } else {
                let u = v.uniform_at(k);
                if u != 0 {
                    NodeCellsRef::Uniform(u)
                } else {
                    NodeCellsRef::Empty
                }
            }
        });
        match reduce_children(&kids, thin) {
            NodeContent::Empty => {}
            NodeContent::Uniform(m) => {
                out.uniform.insert(key, m);
                out.counts.insert(key, BRICK_CELLS as u32);
                out.solid_count += BRICK_CELLS as u64;
            }
            NodeContent::Detailed(cells) => {
                let n = count_solid_cells(&cells);
                out.bricks.insert(key, Brick::from_box(cells));
                out.counts.insert(key, n);
                out.solid_count += n as u64;
            }
        }
    }
    out.revision = 1;
    out
}

/// Precomputed GPU summary words attached to a node's brick (subblock mask + materials).
#[derive(Clone, Debug)]
pub struct KnownSummary {
    pub words: Vec<u32>,
    pub packed: Option<Vec<u32>>,
}

/// Exportable subtree snapshot for parallel builds (`merge` / `graft`).
#[derive(Clone, Debug)]
pub struct TreePart {
    pub count: usize,
    pub kind: Vec<i32>,
    pub child: Vec<i32>,
    pub parent: Vec<i32>,
    pub level: Vec<i32>,
    pub open: Vec<i32>,
    pub roots: Vec<i32>,
    pub bricks: Vec<(usize, Arc<[u8; BRICK_CELLS]>)>,
    pub normals: Vec<(usize, Box<[u8; NORMAL_BYTES]>)>,
}

/// Per-level node/brick counts reported by [`BrickTree::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelStats {
    pub nodes: usize,
    pub bricks: usize,
}

#[derive(Clone, Debug, Default)]
pub struct TreeStats {
    pub nodes: usize,
    pub bricks: usize,
    pub levels: FxHashMap<i32, LevelStats>,
}

/// A node's cells kept small: a byte for each of its 256 rows of 16 cells all alike, the other rows' cells on 1, 2 or 4 bits each for up to
/// 2, 4 or 16 matters among them, a byte each beyond. A relief's node, 4 KB, takes some 600 bytes.
#[derive(Debug, Clone)]
pub struct PackedCells {
    /// Its sub-blocks with matter ([`subblock_mask`]).
    pub mask: [u32; 2],
    /// The rows of several matters.
    mixed: [u64; 4],
    /// The bits of their cells.
    bits: u8,
    /// By row, its matter, or which of the rows of several matters it is; these matters (none on 8 bits); these rows.
    bytes: Box<[u8]>,
}

const ROWS: usize = BRICK_CELLS / 16;

impl PackedCells {
    pub fn of(cells: &[u8; BRICK_CELLS]) -> Self {
        let mut rows = [0u8; ROWS];
        let mut mixed = [0u64; 4];
        let mut n = 0usize;
        // (the matters of the mixed rows, and each one's place among them)
        let (mut at, mut list, mut matters) = ([u8::MAX; 256], [0u8; 16], 0usize);
        for (r, row) in cells.as_chunks::<16>().0.iter().enumerate() {
            if u128::from_ne_bytes(*row) == u128::from_ne_bytes([row[0]; 16]) {
                rows[r] = row[0];
                continue;
            }
            mixed[r >> 6] |= 1 << (r & 63);
            rows[r] = n as u8;
            n += 1;
            for &m in row {
                if matters <= 16 && at[m as usize] == u8::MAX {
                    if matters < 16 {
                        (at[m as usize], list[matters]) = (matters as u8, m);
                    }
                    matters += 1;
                }
            }
        }
        let bits = match matters {
            0..=2 => 1,
            3..=4 => 2,
            5..=16 => 4,
            _ => 8usize,
        };
        let named = if bits == 8 { 0 } else { 1 << bits };
        let mut bytes = vec![0u8; ROWS + named + n * 2 * bits].into_boxed_slice();
        bytes[..ROWS].copy_from_slice(&rows);
        bytes[ROWS..ROWS + named].copy_from_slice(&list[..named]);
        let mut out = bytes[ROWS + named..].chunks_exact_mut(2 * bits);
        for (_, row) in cells.as_chunks::<16>().0.iter().enumerate().filter(|(r, _)| mixed[r >> 6] >> (r & 63) & 1 != 0) {
            let out = out.next().expect("a place for each mixed row");
            if bits == 8 {
                out.copy_from_slice(row);
            } else {
                let packed = row.iter().enumerate().fold(0u64, |w, (i, &m)| w | u64::from(at[m as usize]) << (i * bits));
                out.copy_from_slice(&packed.to_le_bytes()[..2 * bits]);
            }
        }
        Self { mask: subblock_mask(cells), mixed, bits: bits as u8, bytes }
    }

    /// Its cells in their order, as those of an array.
    pub fn iter(&self) -> impl Iterator<Item = &u8> {
        (0..BRICK_CELLS).map(|i| &self[i])
    }

    /// Its cells as they were.
    pub fn cells(&self) -> Box<[u8; BRICK_CELLS]> {
        let mut out = Box::new([0u8; BRICK_CELLS]);
        for (r, row) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            if self.mixed[r >> 6] >> (r & 63) & 1 == 0 {
                *row = [self.bytes[r]; 16];
            } else {
                row.iter_mut().enumerate().for_each(|(i, c)| *c = self[16 * r + i]);
            }
        }
        out
    }

    /// The bytes it holds.
    pub fn size(&self) -> usize {
        self.bytes.len() + size_of::<Self>()
    }
}

/// Its cell `i`.
impl std::ops::Index<usize> for PackedCells {
    type Output = u8;
    fn index(&self, i: usize) -> &u8 {
        let r = i >> 4;
        if self.mixed[r >> 6] >> (r & 63) & 1 == 0 {
            return &self.bytes[r];
        }
        let (bits, row, x) = (self.bits as usize, self.bytes[r] as usize, i & 15);
        if bits == 8 {
            return &self.bytes[ROWS + 16 * row + x];
        }
        let named = 1usize << bits;
        let b = self.bytes[ROWS + named + row * 2 * bits + x * bits / 8];
        &self.bytes[ROWS + (b as usize >> (x * bits & 7) & (named - 1))]
    }
}

/// Continuous per-pixel LOD brick tree matching `brick-tree.ts:BrickTree`.
pub struct BrickTree {
    pub root_level: u8,
    pub grid: IVec3,
    pub origin: IVec3,
    pub kind: Vec<i32>,
    pub child: Vec<i32>,
    pub parent: Vec<i32>,
    pub level: Vec<i32>,
    pub open: Vec<i32>,
    pub stamp: Vec<u32>,
    pub free8: Vec<usize>,
    pub free1: Vec<usize>,
    pub dirty: FxHashSet<usize>,
    pub released: Vec<usize>,
    pub modified: FxHashSet<usize>,
    pub arrived: FxHashSet<usize>,
    pub landed: FxHashSet<usize>,
    pub hidden: FxHashSet<usize>,
    pub freed: Option<Vec<usize>>,
    pub count: usize,
    pub bricks: FxHashMap<usize, Arc<[u8; BRICK_CELLS]>>,
    /// The cells of nodes nothing writes any more, in place of `bricks` ([`Self::keep_packed`]).
    pub packed: FxHashMap<usize, PackedCells>,
    pub normals: FxHashMap<usize, Box<[u8; NORMAL_BYTES]>>,
    pub cover: FxHashMap<usize, Box<[u8; 256]>>,
    pub known: FxHashMap<usize, KnownSummary>,
    pub roots: Vec<i32>,
    /// Deferred build tasks emitted when `cut >= 0` in [`build`](Self::build): `(node_id, k, bx, by, bz)`.
    pub tasks: Vec<(usize, u8, i32, i32, i32)>,
}

/// The nodes a tree takes more at a time within what was reserved for it.
const TAKEN: usize = 4096;

impl BrickTree {
    pub fn new(root_level: u8, grid: IVec3, origin: IVec3) -> Self {
        let cap = 1024usize;
        let mut kind = vec![0i32; cap];
        let child = vec![0i32; cap];
        let mut parent = vec![0i32; cap];
        let level = vec![0i32; cap];
        let open = vec![0i32; cap];
        let stamp = vec![0u32; cap];
        // Node 0 is the sentinel empty node.
        kind[0] = 0;
        parent[0] = -1;
        let roots_len = (grid.x.max(0) * grid.y.max(0) * grid.z.max(0)) as usize;
        Self {
            root_level,
            grid,
            origin,
            kind,
            child,
            parent,
            level,
            open,
            stamp,
            free8: Vec::new(),
            free1: Vec::new(),
            dirty: FxHashSet::default(),
            released: Vec::new(),
            modified: FxHashSet::default(),
            arrived: FxHashSet::default(),
            landed: FxHashSet::default(),
            hidden: FxHashSet::default(),
            freed: None,
            count: 1,
            bricks: FxHashMap::default(),
            packed: FxHashMap::default(),
            normals: FxHashMap::default(),
            cover: FxHashMap::default(),
            known: FxHashMap::default(),
            roots: vec![0i32; roots_len],
            tasks: Vec::new(),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.kind.len()
    }

    /// Room for `nodes` nodes, and for the packed cells of `bricks` of them: until they are more, no table of the tree is made again, twice as large, and all it holds moved there.
    /// The memory is asked for, not written: a page of it is held once a node comes there, but for a byte an entry of the packed cells.
    pub fn reserve(&mut self, nodes: usize, bricks: usize) {
        for v in [&mut self.kind, &mut self.child, &mut self.parent, &mut self.level, &mut self.open] {
            v.reserve_exact(nodes.saturating_sub(v.len()));
        }
        self.stamp.reserve_exact(nodes.saturating_sub(self.stamp.len()));
        self.packed.reserve(bricks.saturating_sub(self.packed.len()));
    }

    /// Allocate `n` consecutive node slots (reusing `free8` / `free1` for `n == 8` / `n == 1`).
    pub fn alloc(&mut self, n: usize) -> usize {
        if n == 8 {
            if let Some(first) = self.free8.pop() {
                return first;
            }
        }
        if n == 1 {
            if let Some(id) = self.free1.pop() {
                return id;
            }
        }
        if self.count + n > self.kind.len() {
            let mut new_cap = self.kind.len().max(1024);
            while self.count + n > new_cap {
                let reserved = self.kind.capacity();
                new_cap = if new_cap < reserved { (new_cap + TAKEN).min(reserved) } else { new_cap * 2 };
            }
            self.kind.resize(new_cap, 0);
            self.child.resize(new_cap, 0);
            self.parent.resize(new_cap, 0);
            self.level.resize(new_cap, 0);
            self.open.resize(new_cap, 0);
            self.stamp.resize(new_cap, 0);
        }
        let first = self.count;
        self.count += n;
        first
    }

    /// Returns whether node `(k, bx, by, bz)` wants finer children for any eye in `eyes`.
    #[inline]
    pub fn splits(k: u8, bx: i32, by: i32, bz: i32, eyes: &[DVec3], detail: f64) -> bool {
        let cell = (1u64 << k) as f64;
        let size = 16.0 * cell;
        let x0 = (bx as f64) * size;
        let y0 = (by as f64) * size;
        let z0 = (bz as f64) * size;
        for eye in eyes {
            let dx = (x0 - eye.x).max(0.0).max(eye.x - x0 - size);
            let dy = (y0 - eye.y).max(0.0).max(eye.y - y0 - size);
            let dz = (z0 - eye.z).max(0.0).max(eye.z - z0 - size);
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if cell > dist * detail {
                return true;
            }
        }
        false
    }

    /// Build all (or selected `only`) roots from `source`, optionally deferring subtrees at level `cut`.
    pub fn build(
        &mut self,
        source: &dyn NodeSource,
        eyes: &[DVec3],
        detail: f64,
        only: Option<&[usize]>,
        cut: Option<u8>,
    ) {
        let gx = self.grid.x as usize;
        let gy = self.grid.y as usize;
        let ox = self.origin.x;
        let oy = self.origin.y;
        let oz = self.origin.z;
        let r_lvl = self.root_level;
        self.tasks.clear();

        let indices: Vec<usize> = match only {
            Some(slice) => slice.to_vec(),
            None => (0..self.roots.len()).collect(),
        };
        for i in indices {
            let x = (i % gx) as i32;
            let y = ((i / gx) % gy) as i32;
            let z = (i / (gx * gy)) as i32;
            let id = self.alloc(1);
            self.roots[i] = id as i32;
            self.fill_node(source, eyes, detail, cut, id, r_lvl, ox + x, oy + y, oz + z, -1);
        }
    }

    /// Build a standalone subtree rooted at node `1` (used for parallel `graft` tasks).
    pub fn build_node(
        &mut self,
        source: &dyn NodeSource,
        eyes: &[DVec3],
        detail: f64,
        k: u8,
        bx: i32,
        by: i32,
        bz: i32,
    ) {
        let id = self.alloc(1);
        self.fill_node(source, eyes, detail, None, id, k, bx, by, bz, -1);
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_node(
        &mut self,
        source: &dyn NodeSource,
        eyes: &[DVec3],
        detail: f64,
        cut: Option<u8>,
        id: usize,
        k: u8,
        bx: i32,
        by: i32,
        bz: i32,
        parent: i32,
    ) {
        self.level[id] = k as i32;
        self.parent[id] = parent;
        if cut == Some(k) && Self::splits(k, bx, by, bz, eyes, detail) {
            self.tasks.push((id, k, bx, by, bz));
            return;
        }
        let st = source.structure(k, bx, by, bz);
        self.open[id] = if st == -2 {
            2
        } else if st < 0 {
            1
        } else {
            0
        };
        if st >= 0 {
            self.kind[id] = st;
            return;
        }
        let generated = source.content(k, bx, by, bz);
        match generated.content {
            NodeContent::Empty => self.kind[id] = 0,
            NodeContent::Uniform(m) => self.kind[id] = m as i32,
            NodeContent::Detailed(cells) => {
                self.kind[id] = -1;
                self.bricks.insert(id, Arc::from(cells));
                if let Some(nrm) = generated.normals {
                    self.normals.insert(id, nrm);
                }
            }
        }
        if k > 0 && Self::splits(k, bx, by, bz, eyes, detail) {
            let first = self.alloc(8);
            self.child[id] = first as i32;
            for o in 0..8usize {
                self.fill_node(
                    source,
                    eyes,
                    detail,
                    cut,
                    first + o,
                    k - 1,
                    2 * bx + (o as i32 & 1),
                    2 * by + ((o as i32 >> 1) & 1),
                    2 * bz + (o as i32 >> 2),
                    id as i32,
                );
            }
        }
    }

    /// Export this tree's nodes and bricks as a [`TreePart`] for `merge` or `graft`.
    pub fn export(&self) -> TreePart {
        let mut bricks = Vec::with_capacity(self.bricks.len());
        let mut normals = Vec::with_capacity(self.normals.len());
        for (&id, b) in &self.bricks {
            bricks.push((id, b.clone()));
            if let Some(n) = self.normals.get(&id) {
                normals.push((id, n.clone()));
            }
        }
        TreePart {
            count: self.count,
            kind: self.kind[..self.count].to_vec(),
            child: self.child[..self.count].to_vec(),
            parent: self.parent[..self.count].to_vec(),
            level: self.level[..self.count].to_vec(),
            open: self.open[..self.count].to_vec(),
            roots: self.roots.clone(),
            bricks,
            normals,
        }
    }

    /// Append another tree built for disjoint roots (`export`), renumbering its nodes.
    pub fn merge(&mut self, part: TreePart) {
        if part.count <= 1 {
            return;
        }
        let shift = self.count - 1;
        let first = self.alloc(part.count - 1);
        for i in 1..part.count {
            let j = first + i - 1;
            self.kind[j] = part.kind[i];
            self.child[j] = if part.child[i] != 0 {
                part.child[i] + shift as i32
            } else {
                0
            };
            self.parent[j] = if part.parent[i] > 0 {
                part.parent[i] + shift as i32
            } else {
                part.parent[i]
            };
            self.level[j] = part.level[i];
            self.open[j] = part.open[i];
        }
        for (r, &root_id) in part.roots.iter().enumerate() {
            if root_id != 0 {
                self.roots[r] = root_id + shift as i32;
            }
        }
        for (id, b) in part.bricks {
            self.bricks.insert(id + shift, b);
        }
        for (id, n) in part.normals {
            self.normals.insert(id + shift, n);
        }
    }

    /// Attach node `1` of `part` (from `build_node`) onto existing slot `id`, appending its subtree.
    pub fn graft(&mut self, id: usize, part: TreePart) -> usize {
        let shift = self.count as isize - 2;
        let first = if part.count > 2 {
            self.alloc(part.count - 2)
        } else {
            self.count
        };
        let map = |i: usize| -> usize {
            if i == 1 {
                id
            } else {
                (i as isize + shift) as usize
            }
        };
        for i in 1..part.count {
            let j = map(i);
            self.kind[j] = part.kind[i];
            self.child[j] = if part.child[i] != 0 {
                map(part.child[i] as usize) as i32
            } else {
                0
            };
            if i > 1 {
                self.parent[j] = map(part.parent[i] as usize) as i32;
            }
            self.level[j] = part.level[i];
            self.open[j] = part.open[i];
        }
        for (pid, b) in part.bricks {
            self.bricks.insert(map(pid), b);
        }
        for (pid, n) in part.normals {
            self.normals.insert(map(pid), n);
        }
        first
    }

    /// Populate node `id` (streaming arrival from GPU/CPU pool), marking it dirty and arrived.
    #[allow(clippy::too_many_arguments)]
    pub fn set(
        &mut self,
        id: usize,
        k: u8,
        parent: i32,
        kind: i32,
        open: i32,
        cells: Option<Box<[u8; BRICK_CELLS]>>,
        normals: Option<Box<[u8; NORMAL_BYTES]>>,
        summary: Option<KnownSummary>,
    ) {
        if let (Some(_), Some(s)) = (&cells, summary) {
            self.known.insert(id, s);
        } else {
            self.known.remove(&id);
        }
        self.level[id] = k as i32;
        self.parent[id] = parent;
        self.kind[id] = kind;
        self.open[id] = open;
        self.child[id] = 0;
        if let Some(c) = cells {
            self.bricks.insert(id, Arc::from(c));
        }
        if let Some(n) = normals {
            self.normals.insert(id, n);
        }
        self.dirty.insert(id);
        self.arrived.insert(id);
    }

    /// The cells of node `id` (`None`: uniform, or no such node).
    pub fn cells(&self, id: usize) -> Option<std::borrow::Cow<'_, [u8; BRICK_CELLS]>> {
        use std::borrow::Cow;
        self.bricks.get(&id).map(|b| Cow::Borrowed(&**b)).or_else(|| self.packed.get(&id).map(|p| Cow::Owned(*p.cells())))
    }

    /// Cell `i` of node `id`, when it has cells of its own.
    pub fn cell(&self, id: usize, i: usize) -> Option<u8> {
        self.bricks.get(&id).map(|b| b[i]).or_else(|| self.packed.get(&id).map(|p| p[i]))
    }

    /// Node `id` takes `cells`, or none (uniform), in place of those it had.
    pub fn put_cells(&mut self, id: usize, cells: Option<Box<[u8; BRICK_CELLS]>>) {
        self.packed.remove(&id);
        match cells {
            Some(c) => self.bricks.insert(id, Arc::from(c)),
            None => self.bricks.remove(&id),
        };
    }

    /// Node `id` keeps `packed`, made of `of`, in place of its cells, when they are still those: what it held is returned.
    pub fn keep_packed(&mut self, id: usize, of: &Arc<[u8; BRICK_CELLS]>, packed: PackedCells) -> Option<Arc<[u8; BRICK_CELLS]>> {
        if !self.bricks.get(&id).is_some_and(|c| Arc::ptr_eq(c, of)) {
            return None;
        }
        self.packed.insert(id, packed);
        self.bricks.remove(&id)
    }

    /// Free the 8 children of `id` and their subtrees, leaving `id` showing its own cells.
    pub fn prune(&mut self, id: usize) {
        let first = self.child[id] as usize;
        if first == 0 {
            return;
        }
        for o in 0..8 {
            self.release(first + o);
        }
        self.free8.push(first);
        self.child[id] = 0;
        self.dirty.insert(id);
    }

    /// Free node `id`'s subtree and resources (does not return its own slot).
    pub fn release(&mut self, id: usize) {
        self.prune(id);
        if self.bricks.remove(&id).is_some() | self.packed.remove(&id).is_some() {
            self.released.push(id);
        }
        self.normals.remove(&id);
        self.cover.remove(&id);
        self.known.remove(&id);
        self.modified.remove(&id);
        self.kind[id] = 0;
        self.open[id] = 0;
        self.stamp[id] = self.stamp[id].wrapping_add(1);
        self.dirty.remove(&id);
        self.hidden.remove(&id);
        if let Some(ref mut freed) = self.freed {
            freed.push(id);
        }
    }

    /// Free a root node and return its single slot to `free1`.
    pub fn drop_root(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        self.release(id);
        self.free1.push(id);
    }

    /// Per-level node and brick counts.
    pub fn stats(&self) -> TreeStats {
        let mut levels: FxHashMap<i32, LevelStats> = FxHashMap::default();
        for i in 1..self.count {
            let entry = levels.entry(self.level[i]).or_default();
            entry.nodes += 1;
            if self.kind[i] < 0 {
                entry.bricks += 1;
            }
        }
        TreeStats {
            nodes: self.count,
            bricks: self.bricks.len() + self.packed.len(),
            levels,
        }
    }

    /// Pack the GPU node table (`4 × i32` per node):
    /// `[content (atlas_row + 1 | -material | 0), first_child, parent, level]`.
    pub fn pack(&self, rows: &FxHashMap<usize, i32>) -> Vec<i32> {
        let mut out = vec![0i32; self.count * NODE_INTS];
        for i in 0..self.count {
            let k = self.kind[i];
            out[i * 4] = if k < 0 {
                rows.get(&i).copied().unwrap_or(-1) + 1
            } else {
                -k
            };
            out[i * 4 + 1] = self.child[i];
            out[i * 4 + 2] = self.parent[i];
            out[i * 4 + 3] = self.level[i];
        }
        out
    }

    /// Material of voxel `(x, y, z)` at the finest level held by the tree (picking & tests).
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        let size = 16i32 << self.root_level;
        let rx = x.div_euclid(size) - self.origin.x;
        let ry = y.div_euclid(size) - self.origin.y;
        let rz = z.div_euclid(size) - self.origin.z;
        if rx < 0
            || ry < 0
            || rz < 0
            || rx >= self.grid.x
            || ry >= self.grid.y
            || rz >= self.grid.z
        {
            return 0;
        }
        let gx = self.grid.x as usize;
        let gy = self.grid.y as usize;
        let mut id = self.roots[rx as usize + gx * (ry as usize + gy * rz as usize)] as usize;
        loop {
            let k = self.level[id] as u32;
            let ch = self.child[id] as usize;
            if ch != 0 && k > 0 {
                let half = 8i32 << k;
                let o = (x.div_euclid(half) & 1)
                    + 2 * (y.div_euclid(half) & 1)
                    + 4 * (z.div_euclid(half) & 1);
                id = ch + o as usize;
                continue;
            }
            let kind = self.kind[id];
            if kind >= 0 {
                return kind as u8;
            }
            let cell = 1i32 << k;
            let cx = (x.div_euclid(cell) & 15) as usize;
            let cy = (y.div_euclid(cell) & 15) as usize;
            let cz = (z.div_euclid(cell) & 15) as usize;
            return self.cell(id, cx + 16 * cy + 256 * cz).expect("the cells of a node of matter");
        }
    }
}

struct OccupancyTables {
    quadrants: Box<[u8; 65536]>,
    placed: Box<[u32; 2 * 8 * 256]>,
}

fn occupancy_tables() -> &'static OccupancyTables {
    static TABLES: OnceLock<OccupancyTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut quadrants = Box::new([0u8; 65536]);
        for v in 1..65536usize {
            let mut q = 0u8;
            for i in 0..16usize {
                if (v & (1 << i)) != 0 {
                    q |= 1u8 << (((i & 3) >> 1) + 2 * ((i >> 2) >> 1));
                }
            }
            quadrants[v] = q;
        }
        let mut placed = Box::new([0u32; 2 * 8 * 256]);
        for o in 0..8usize {
            for q in 0..256usize {
                for d in 0..8usize {
                    if (q & (1 << d)) == 0 {
                        continue;
                    }
                    let p = (o & 1) * 2
                        + (d & 1)
                        + 4 * (((o >> 1) & 1) * 2 + ((d >> 1) & 1))
                        + 16 * ((o >> 2) * 2 + (d >> 2));
                    placed[2 * (256 * o + q) + (p >> 5)] |= 1u32 << (p & 31);
                }
            }
        }
        OccupancyTables { quadrants, placed }
    })
}

/// Conservative `4³` sub-block occupancy propagation up a [`BrickTree`], matching `brick-tree.ts:occupancy`.
///
/// `mask` and `own` store 2 `u32` words (`[lo, hi]`) per node index (`len >= 2 * tree.count`).
/// Updates `own` for every node in `ids`, propagates changes up to roots, and optionally
/// records modified node IDs into `changed`.
pub fn occupancy(
    t: &BrickTree,
    ids: impl IntoIterator<Item = usize>,
    mask: &mut [u32],
    own: &mut [u32],
    changed: Option<&mut FxHashSet<usize>>,
) {
    let mut queue: Vec<usize> = Vec::new();

    for id in ids {
        let k = t.kind[id];
        if k < 0 {
            let [lo, hi] = if let Some(s) = t.known.get(&id).filter(|s| s.words.len() >= 2) {
                [s.words[0], s.words[1]]
            } else if let Some(p) = t.packed.get(&id) {
                p.mask
            } else {
                subblock_mask(&t.bricks[&id])
            };
            own[2 * id] = lo;
            own[2 * id + 1] = hi;
        } else {
            let fill = if k > 0 { u32::MAX } else { 0 };
            own[2 * id] = fill;
            own[2 * id + 1] = fill;
        }
        queue.push(id);
    }
    raise_occupancy(t, queue, mask, own, changed);
}

/// The masks of the nodes of `queue` made from their own cells (`own`) and their children's masks, then those of the nodes over them,
/// while they change (the second half of [`occupancy`]).
pub fn raise_occupancy(
    t: &BrickTree,
    mut queue: Vec<usize>,
    mask: &mut [u32],
    own: &[u32],
    mut changed: Option<&mut FxHashSet<usize>>,
) {
    let tables = occupancy_tables();
    let mut waiting: FxHashSet<usize> = FxHashSet::default();
    let mut q_idx = 0usize;
    while q_idx < queue.len() {
        let id = queue[q_idx];
        q_idx += 1;
        waiting.remove(&id);
        let first = t.child[id] as usize;
        let mut lo = own[2 * id];
        let mut hi = own[2 * id + 1];
        if first != 0 {
            for o in 0..8usize {
                let c = first + o;
                let a = mask[2 * c];
                let b = mask[2 * c + 1];
                if a == 0 && b == 0 {
                    continue;
                }
                let q = (tables.quadrants[(a & 0xffff) as usize]
                    | tables.quadrants[(a >> 16) as usize]
                    | ((tables.quadrants[(b & 0xffff) as usize]
                        | tables.quadrants[(b >> 16) as usize])
                        << 4)) as usize;
                let at = 2 * (256 * o + q);
                lo |= tables.placed[at];
                hi |= tables.placed[at + 1];
            }
        }
        if lo == mask[2 * id] && hi == mask[2 * id + 1] {
            continue;
        }
        mask[2 * id] = lo;
        mask[2 * id + 1] = hi;
        if let Some(ref mut ch) = changed {
            ch.insert(id);
        }
        let p = t.parent[id];
        if p > 0 {
            let pu = p as usize;
            if waiting.insert(pu) {
                queue.push(pu);
            }
        }
    }
}
