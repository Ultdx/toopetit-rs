//! Brick-classified voxel sources and compact `Matter` decompositions (Phase 21 SDK — `source.ts` parity).

use rustc_hash::FxHashMap;
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume, VoxelGenerator};

/// Maximum brick grid entries allowed in [`Matter`] (`128 MB` owner table cap).
pub const MAX_GRID: usize = 32 << 20;

/// Brick-aligned voxel query abstraction used by bounds, mass, footprint, and report checks.
pub trait VoxelSource {
    fn dims(&self) -> IVec3;

    /// Classify cell box `[lo, hi)`: `0` = empty, `m > 0` = uniform material `m`, `-1` = mixed/unknown.
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16;

    /// Read cells of brick `(bx, by, bz)` (`x + 16*y + 256*z`, zero outside bounds).
    fn brick(&mut self, bx: i32, by: i32, bz: i32) -> &[u8; BRICK_CELLS];
}

/// Source backed by any [`VoxelGenerator`] over `[offset, offset + dims)`, caching evaluated bricks.
pub struct GeneratorSource<'a> {
    gen_ref: &'a dyn VoxelGenerator,
    dims: IVec3,
    offset: IVec3,
    kept: FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>,
}

impl<'a> GeneratorSource<'a> {
    pub fn new(gen_ref: &'a dyn VoxelGenerator, dims: IVec3, offset: IVec3) -> Self {
        Self {
            gen_ref,
            dims,
            offset,
            kept: FxHashMap::default(),
        }
    }
}

impl VoxelSource for GeneratorSource<'_> {
    #[inline]
    fn dims(&self) -> IVec3 {
        self.dims
    }

    #[inline]
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        self.gen_ref.classify(lo + self.offset, hi + self.offset)
    }

    fn brick(&mut self, bx: i32, by: i32, bz: i32) -> &[u8; BRICK_CELLS] {
        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
        let gen_ref = self.gen_ref;
        let dims = self.dims;
        let offset = self.offset;
        self.kept.entry(key).or_insert_with(|| {
            let mut b = Box::new([0u8; BRICK_CELLS]);
            let lo = IVec3::new(bx * 16, by * 16, bz * 16);
            let hi = IVec3::new(
                dims.x.min(lo.x + 16),
                dims.y.min(lo.y + 16),
                dims.z.min(lo.z + 16),
            );
            gen_ref.fill(lo + offset, hi + offset, &mut b);
            b
        })
    }
}

/// Source backed by a materialized [`SparseVolume`].
pub struct VolumeSource<'a> {
    volume: &'a SparseVolume,
    zero: Box<[u8; BRICK_CELLS]>,
    uniform_cache: FxHashMap<u8, Box<[u8; BRICK_CELLS]>>,
}

impl<'a> VolumeSource<'a> {
    pub fn new(volume: &'a SparseVolume) -> Self {
        Self {
            volume,
            zero: Box::new([0u8; BRICK_CELLS]),
            uniform_cache: FxHashMap::default(),
        }
    }
}

impl VoxelSource for VolumeSource<'_> {
    #[inline]
    fn dims(&self) -> IVec3 {
        self.volume.dims
    }

    #[inline]
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        if hi.x - lo.x > 16 || hi.y - lo.y > 16 || hi.z - lo.z > 16 {
            return -1;
        }
        let key = BrickKey::new((lo.x >> 4) as u32, (lo.y >> 4) as u32, (lo.z >> 4) as u32);
        if self.volume.bricks.contains_key(&key) {
            -1
        } else {
            self.volume.uniform_at(key) as i16
        }
    }

    fn brick(&mut self, bx: i32, by: i32, bz: i32) -> &[u8; BRICK_CELLS] {
        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
        if let Some(b) = self.volume.bricks.get(&key) {
            return &b.cells;
        }
        let u = self.volume.uniform_at(key);
        if u == 0 {
            return &self.zero;
        }
        self.uniform_cache
            .entry(u)
            .or_insert_with(|| Box::new([u; BRICK_CELLS]))
    }
}

/// Brick-wise decomposition of an object into uniform boxes and detailed bricks.
pub struct Matter {
    pub dims: IVec3,
    /// Brick grid dimensions `[nx, ny, nz]`.
    pub n: [usize; 3],
    /// Per brick `(x + n[0] * (y + n[1] * z))`: `0` empty, `b + 1` uniform box `b`, `-(i + 1)` detailed brick `i`.
    pub owner: Vec<i32>,
    /// Uniform brick boxes `[bx0, by0, bz0, bx1, by1, bz1, material]`.
    pub boxes: Vec<[i32; 7]>,
    /// Linear brick index of each detailed brick.
    pub mixed: Vec<usize>,
    /// Detailed brick cell data, indexed parallel to `mixed`.
    pub cells: Vec<Box<[u8; BRICK_CELLS]>>,
}

impl Matter {
    #[inline]
    pub fn cell_at(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims.x || y >= self.dims.y || z >= self.dims.z {
            return 0;
        }
        let bx = (x >> 4) as usize;
        let by = (y >> 4) as usize;
        let bz = (z >> 4) as usize;
        let o = self.owner[bx + self.n[0] * (by + self.n[1] * bz)];
        if o > 0 {
            self.boxes[(o - 1) as usize][6] as u8
        } else if o < 0 {
            self.cells[(-o - 1) as usize]
                [(x & 15) as usize + 16 * ((y & 15) as usize + 16 * (z & 15) as usize)]
        } else {
            0
        }
    }
}

/// Decompose any [`VoxelSource`] into uniform boxes and detailed bricks under a detailed-brick budget.
pub fn matter_of(src: &mut dyn VoxelSource, budget: usize) -> Result<Matter, String> {
    let dims = src.dims();
    let n = [
        ((dims.x + 15) >> 4).max(0) as usize,
        ((dims.y + 15) >> 4).max(0) as usize,
        ((dims.z + 15) >> 4).max(0) as usize,
    ];
    let total = n[0].saturating_mul(n[1]).saturating_mul(n[2]);
    if total > MAX_GRID {
        return Err(format!("{total} bricks: grid exceeds maximum {MAX_GRID}"));
    }
    let mut owner = vec![0i32; total];
    let mut boxes: Vec<[i32; 7]> = Vec::new();
    let mut mixed: Vec<usize> = Vec::new();
    let mut stack: Vec<[usize; 6]> = vec![[0, 0, 0, n[0], n[1], n[2]]];
    while let Some(b) = stack.pop() {
        let lo = IVec3::new((b[0] * 16) as i32, (b[1] * 16) as i32, (b[2] * 16) as i32);
        let hi = IVec3::new(
            dims.x.min((b[3] * 16) as i32),
            dims.y.min((b[4] * 16) as i32),
            dims.z.min((b[5] * 16) as i32),
        );
        let c = src.classify(lo, hi);
        if c == 0 {
            continue;
        }
        if c > 0 {
            let id = (boxes.len() + 1) as i32;
            boxes.push([
                b[0] as i32,
                b[1] as i32,
                b[2] as i32,
                b[3] as i32,
                b[4] as i32,
                b[5] as i32,
                c as i32,
            ]);
            for z in b[2]..b[5] {
                for y in b[1]..b[4] {
                    for x in b[0]..b[3] {
                        owner[x + n[0] * (y + n[1] * z)] = id;
                    }
                }
            }
            continue;
        }
        if (b[3] - b[0]) + (b[4] - b[1]) + (b[5] - b[2]) == 3 {
            if mixed.len() >= budget {
                return Err(format!("exceeded budget of {budget} detailed bricks"));
            }
            let idx = b[0] + n[0] * (b[1] + n[1] * b[2]);
            mixed.push(idx);
            owner[idx] = -(mixed.len() as i32);
            continue;
        }
        let split = |lo_i: usize, hi_i: usize| -> ([usize; 3], usize) {
            if hi_i - lo_i > 1 {
                ([lo_i, (lo_i + hi_i) >> 1, hi_i], 2)
            } else {
                ([lo_i, hi_i, 0], 1)
            }
        };
        let (cx, nx_c) = split(b[0], b[3]);
        let (cy, ny_c) = split(b[1], b[4]);
        let (cz, nz_c) = split(b[2], b[5]);
        for i in 0..nx_c {
            for j in 0..ny_c {
                for k in 0..nz_c {
                    stack.push([cx[i], cy[j], cz[k], cx[i + 1], cy[j + 1], cz[k + 1]]);
                }
            }
        }
    }
    let mut cells = Vec::with_capacity(mixed.len());
    for &bi in &mixed {
        let bx = (bi % n[0]) as i32;
        let by = ((bi / n[0]) % n[1]) as i32;
        let bz = (bi / (n[0] * n[1])) as i32;
        cells.push(Box::new(*src.brick(bx, by, bz)));
    }
    Ok(Matter {
        dims,
        n,
        owner,
        boxes,
        mixed,
        cells,
    })
}

/// Decompose an existing [`SparseVolume`] directly into [`Matter`].
pub fn matter_of_volume(v: &SparseVolume, budget: usize) -> Result<Matter, String> {
    let n = [
        ((v.dims.x + 15) >> 4).max(0) as usize,
        ((v.dims.y + 15) >> 4).max(0) as usize,
        ((v.dims.z + 15) >> 4).max(0) as usize,
    ];
    let total = n[0].saturating_mul(n[1]).saturating_mul(n[2]);
    if total > MAX_GRID {
        return Err(format!("{total} bricks: grid exceeds maximum {MAX_GRID}"));
    }
    if v.bricks.len() > budget {
        return Err(format!("exceeded budget of {budget} detailed bricks"));
    }
    let mut owner = vec![0i32; total];
    let mut boxes = Vec::with_capacity(v.uniform.len());
    let mut mixed = Vec::with_capacity(v.bricks.len());
    let mut cells = Vec::with_capacity(v.bricks.len());
    for (&k, &m) in &v.uniform {
        if m == 0 {
            continue;
        }
        let x = k.bx() as usize;
        let y = k.by() as usize;
        let z = k.bz() as usize;
        boxes.push([
            x as i32,
            y as i32,
            z as i32,
            x as i32 + 1,
            y as i32 + 1,
            z as i32 + 1,
            m as i32,
        ]);
        owner[x + n[0] * (y + n[1] * z)] = boxes.len() as i32;
    }
    for (&k, b) in &v.bricks {
        let i = k.bx() as usize + n[0] * (k.by() as usize + n[1] * k.bz() as usize);
        mixed.push(i);
        cells.push(b.cells.to_box());
        owner[i] = -(mixed.len() as i32);
    }
    Ok(Matter {
        dims: v.dims,
        n,
        owner,
        boxes,
        mixed,
        cells,
    })
}
