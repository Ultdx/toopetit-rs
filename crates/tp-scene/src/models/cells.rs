//! A model's parts laid in one grid, its whole box: what is worked out across its joints (their overlap, its skin's weights, its cloth)
//! reads the cells of neighbouring parts together, then writes parts again.

use rustc_hash::FxHashMap;
use tp_voxel::BRICK_CELLS;

use super::{ModelData, ModelPartData, brick_key, gltf, to_base64};

/// The six neighbours of a cell.
pub(crate) const SIDES: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

/// A box of cells, dense: cell (x, y, z) at x + nx (y + ny z).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridBox {
    pub dims: [i32; 3],
}

impl GridBox {
    pub fn len(&self) -> usize {
        self.dims.iter().map(|&d| d.max(0) as usize).product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The index of cell `c`, none outside the box.
    #[inline]
    pub fn at(&self, c: [i32; 3]) -> Option<usize> {
        let [nx, ny, nz] = self.dims;
        (c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < nx && c[1] < ny && c[2] < nz).then(|| (c[0] + nx * (c[1] + ny * c[2])) as usize)
    }
    #[inline]
    pub fn cell(&self, k: usize) -> [i32; 3] {
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        [(k % nx) as i32, (k / nx % ny) as i32, (k / (nx * ny)) as i32]
    }
    /// The indices of the neighbours of cell `k` in the box.
    pub fn around(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let c = self.cell(k);
        SIDES.iter().filter_map(move |s| self.at([c[0] + s[0], c[1] + s[1], c[2] + s[2]]))
    }
}

/// The cells of a part of a model, at their place in the model's box: `f(cell of the model, colour)`.
pub fn each_cell(d: &ModelData, part: usize, mut f: impl FnMut([i32; 3], u8)) {
    let lo = d.parts[part].lo;
    for (&key, cells) in d.bricks(Some(part)) {
        let b = [(key & 1023) as i32 * 16 + lo[0], ((key >> 10) & 1023) as i32 * 16 + lo[1], (key >> 20) as i32 * 16 + lo[2]];
        for (i, &c) in cells.iter().enumerate() {
            if c != 0 {
                f([b[0] + (i & 15) as i32, b[1] + ((i >> 4) & 15) as i32, b[2] + (i >> 8) as i32], c);
            }
        }
    }
}

/// A model's cells in its box: each one's colour (0: none) and its part + 1. A cell several parts hold (their joint overlapped, by `joints.rs` or by
/// the game that made the model) is the one's whose own cells are the nearest through the matter: the joint's middle parts them.
pub struct ModelGrid {
    pub bounds: GridBox,
    pub cells: Vec<u8>,
    pub part: Vec<u8>,
}

impl ModelGrid {
    /// None for a model of more parts than a byte counts.
    pub fn of(d: &ModelData) -> Option<Self> {
        if d.parts.len() > 254 {
            return None;
        }
        let bounds = GridBox { dims: d.dims };
        let mut g = Self { bounds, cells: vec![0; bounds.len()], part: vec![0; bounds.len()] };
        // (the cells held by several: the parts that hold them, the first first)
        let mut held: FxHashMap<u32, Vec<u8>> = FxHashMap::default();
        for p in 0..d.parts.len() {
            each_cell(d, p, |c, colour| {
                let Some(k) = bounds.at(c) else { return };
                if g.part[k] == 0 {
                    (g.cells[k], g.part[k]) = (colour, p as u8 + 1);
                } else {
                    held.entry(k as u32).or_insert_with(|| vec![g.part[k]]).push(p as u8 + 1);
                }
            });
        }
        if !held.is_empty() {
            let mut left: Vec<u32> = held.keys().copied().collect();
            left.sort_unstable();
            // (a step from the cells told at each turn: those beside a part that holds them too)
            while !left.is_empty() {
                let told: Vec<(u32, u8)> = left
                    .iter()
                    .filter_map(|&k| {
                        let of = &held[&k];
                        let near = bounds.around(k as usize).filter(|&j| !held.contains_key(&(j as u32))).map(|j| g.part[j]);
                        Some((k, near.filter(|p| of.contains(p)).min_by_key(|p| of.iter().position(|q| q == p))?))
                    })
                    .collect();
                if told.is_empty() {
                    break;
                }
                for &(k, p) in &told {
                    g.part[k as usize] = p;
                    held.remove(&k);
                }
                left.retain(|k| held.contains_key(k));
            }
        }
        Some(g)
    }
}

/// A part made of the cells `cells` of the model's box (each with its colour), its box theirs; `of` gives its name, bone and parent.
pub fn pack_part(of: &ModelPartData, cells: &[([i32; 3], u8)]) -> ModelPartData {
    let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
    for (c, _) in cells {
        for a in 0..3 {
            lo[a] = lo[a].min(c[a]);
            hi[a] = hi[a].max(c[a]);
        }
    }
    if cells.is_empty() {
        (lo, hi) = (of.lo, of.lo.map(|v| v - 1));
    }
    let dims = [0, 1, 2].map(|a| hi[a] - lo[a] + 1);
    let mut bricks: FxHashMap<u32, Box<[u8; BRICK_CELLS]>> = FxHashMap::default();
    for (c, colour) in cells {
        let [x, y, z] = [0, 1, 2].map(|a| c[a] - lo[a]);
        let b = bricks.entry(brick_key(x >> 4, y >> 4, z >> 4)).or_insert_with(|| Box::new([0; BRICK_CELLS]));
        b[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize] = *colour;
    }
    let mut keys: Vec<u32> = bricks.keys().copied().collect();
    keys.sort_unstable();
    let mut count = 0;
    let bricks = keys
        .into_iter()
        .map(|k| {
            let b = &bricks[&k];
            count += b.iter().filter(|&&c| c != 0).count() as u64;
            let mut runs = Vec::new();
            tp_voxel::encode_brick_rle(b, &mut runs);
            (k, to_base64(&runs))
        })
        .collect();
    ModelPartData { name: of.name.clone(), bone: of.bone, parent: of.parent, lo, dims, count, bricks }
}

/// Each part's joint with its parent (its bone's head) in the cells of the model's box, from the skeleton's rest pose; none for a root, a
/// part without a bone.
pub fn pivots(d: &ModelData) -> Vec<Option<[f64; 3]>> {
    d.parts
        .iter()
        .map(|p| {
            let s = d.skeleton.as_ref()?;
            let bone = usize::try_from(p.bone).ok().and_then(|b| s.bones.get(b)).filter(|b| p.parent >= 0 && b.inverse_bind.len() == 16)?;
            let mut m = [0.0; 16];
            m.copy_from_slice(&bone.inverse_bind);
            let head = gltf::apply4(&gltf::invert4(&m), 0.0, 0.0, 0.0);
            let c = [0, 1, 2].map(|a| (head[a] * d.scale - d.origin[a]) / d.cell);
            c.iter().all(|v| v.is_finite()).then_some(c)
        })
        .collect()
}
