//! Contact box generation (`greedy_boxes`, `exact_boxes`, `chunk_shapes`, `layer_shapes`)
//! and coplanar box merging (`merge_shapes`) with exact voxel mass, centre of mass,
//! and diagonal inertia tensor, matching `test-voxel-engine/src/engine/voxel/volume.ts`.

use rustc_hash::FxHashMap;
use tp_math::{DVec3, IVec3};

use crate::brick::{BRICK_CELLS, BrickKey, CHUNK};
use crate::volume::{SparseVolume, VoxelReader};

/// Axis-aligned voxel box `[min, max)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellBox {
    pub min: IVec3,
    pub max: IVec3,
}

/// Greedy-merged box with its material (or `1` when materials are merged) and optional material counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GreedyBox {
    pub min: IVec3,
    pub max: IVec3,
    pub material: u8,
    pub counts: Option<Box<[u32; 256]>>,
}

/// Physics collider box with exact voxel-integrated mass, centre of mass (metres),
/// and diagonal inertia tensor about `com` (kg·m²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub min: IVec3,
    pub max: IVec3,
    pub mass: f64,
    pub com: DVec3,
    pub inertia: DVec3,
}

/// Contact geometry for one `64³` chunk: optional 1 cm exact union (used by fluids),
/// physics LOD boxes with exact mass properties, and chosen LOD cell size in cm (`1..=8`).
#[derive(Clone, Debug)]
pub struct ChunkGeometry {
    pub exact: Option<Vec<CellBox>>,
    pub shapes: Vec<Shape>,
    pub cell: i32,
}

impl ChunkGeometry {
    pub fn empty() -> Self {
        Self {
            exact: Some(Vec::new()),
            shapes: Vec::new(),
            cell: 1,
        }
    }

    /// Return the exact 1 cm union, computing it lazily if not already built.
    pub fn exact_or_compute(&mut self, vol: &dyn VoxelReader, lo: IVec3, hi: IVec3) -> &[CellBox] {
        self.exact.get_or_insert_with(|| exact_boxes(vol, lo, hi))
    }
}

/// Greedy merge of equal non-zero values on a dense grid (`x + nx * (y + ny * z)`).
/// Consumes (zeroes) `a` in place. Matches `volume.ts:greedyGrid`.
pub fn greedy_grid(a: &mut [u8], dims: IVec3) -> Vec<GreedyBox> {
    let nx = dims.x.max(0) as usize;
    let ny = dims.y.max(0) as usize;
    let nz = dims.z.max(0) as usize;
    let mut boxes = Vec::new();
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);

    for z in 0..nz {
        for y in 0..ny {
            let mut x = 0usize;
            while x < nx {
                let i = idx(x, y, z);
                // Skip 4 zero cells at a time when possible.
                if x + 4 <= nx
                    && a[i] == 0
                    && a[i + 1] == 0
                    && a[i + 2] == 0
                    && a[i + 3] == 0
                {
                    x += 4;
                    continue;
                }
                let m = a[i];
                if m == 0 {
                    x += 1;
                    continue;
                }
                let mut ex = x + 1;
                while ex < nx && a[idx(ex, y, z)] == m {
                    ex += 1;
                }
                let mut ey = y + 1;
                'outer_y: while ey < ny {
                    let row = idx(0, ey, z);
                    for xx in x..ex {
                        if a[row + xx] != m {
                            break 'outer_y;
                        }
                    }
                    ey += 1;
                }
                let mut ez = z + 1;
                'outer_z: while ez < nz {
                    for yy in y..ey {
                        let row = idx(0, yy, ez);
                        for xx in x..ex {
                            if a[row + xx] != m {
                                break 'outer_z;
                            }
                        }
                    }
                    ez += 1;
                }
                for zz in z..ez {
                    for yy in y..ey {
                        let row = idx(0, yy, zz);
                        a[row + x..row + ex].fill(0);
                    }
                }
                boxes.push(GreedyBox {
                    min: IVec3::new(x as i32, y as i32, z as i32),
                    max: IVec3::new(ex as i32, ey as i32, ez as i32),
                    material: m,
                    counts: None,
                });
                x = ex;
            }
        }
    }
    boxes
}

/// Exact union of occupied voxels in `[lo, hi)`, optionally merging distinct materials
/// and tracking per-material counts inside each box. Matches `volume.ts:greedyBoxes`.
pub fn greedy_boxes(
    volume: &dyn VoxelReader,
    merge_materials: bool,
    lo: IVec3,
    hi: IVec3,
) -> Vec<GreedyBox> {
    let dims = hi - lo;
    if dims.x <= 0 || dims.y <= 0 || dims.z <= 0 {
        return Vec::new();
    }
    let nx = dims.x as usize;
    let ny = dims.y as usize;
    let mut a = volume.dense(lo, hi);
    let source = if merge_materials {
        let s = a.clone();
        for v in &mut a {
            *v = (*v != 0) as u8;
        }
        Some(s)
    } else {
        None
    };

    let mut raw = greedy_grid(&mut a, dims);
    for b in &mut raw {
        if let Some(ref src) = source {
            let mut counts = Box::new([0u32; 256]);
            for z in b.min.z..b.max.z {
                for y in b.min.y..b.max.y {
                    let row = nx * ((y as usize) + ny * (z as usize));
                    for x in b.min.x..b.max.x {
                        counts[src[row + x as usize] as usize] += 1;
                    }
                }
            }
            b.counts = Some(counts);
        }
        b.min += lo;
        b.max += lo;
    }
    raw
}

/// Exact 1 cm union of all occupied voxels in `[lo, hi)`, all materials merged.
pub fn exact_boxes(volume: &dyn VoxelReader, lo: IVec3, hi: IVec3) -> Vec<CellBox> {
    let dims = hi - lo;
    if dims.x <= 0 || dims.y <= 0 || dims.z <= 0 {
        return Vec::new();
    }
    let mut occ = volume.dense(lo, hi);
    for v in &mut occ {
        *v = (*v != 0) as u8;
    }
    greedy_grid(&mut occ, dims)
        .into_iter()
        .map(|b| CellBox {
            min: b.min + lo,
            max: b.max + lo,
        })
        .collect()
}

/// Fast single-box path for `budget <= 2` on a [`SparseVolume`]: reads brick-by-brick
/// without a dense copy, tightened to exact voxel extents. Matches `volume.ts:chunkBox`.
pub fn chunk_box_sparse(
    volume: &SparseVolume,
    lo: IVec3,
    hi: IVec3,
    mass_of: &impl Fn(u8) -> f64,
) -> ChunkGeometry {
    let mut weight = [f64::NAN; 256];
    let mut w = |m: u8| -> f64 {
        let v = weight[m as usize];
        if v.is_nan() {
            let computed = mass_of(m);
            weight[m as usize] = computed;
            computed
        } else {
            v
        }
    };

    let mut mass = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut qx = 0.0_f64;
    let mut qy = 0.0_f64;
    let mut qz = 0.0_f64;
    let mut x0 = i32::MAX;
    let mut y0 = i32::MAX;
    let mut z0 = i32::MAX;
    let mut x1 = i32::MIN;
    let mut y1 = i32::MIN;
    let mut z1 = i32::MIN;

    let mut add = |x: i32, y: i32, z: i32, k: f64| {
        let px = (x as f64 + 0.5) * 0.01;
        let py = (y as f64 + 0.5) * 0.01;
        let pz = (z as f64 + 0.5) * 0.01;
        mass += k;
        sx += k * px;
        sy += k * py;
        sz += k * pz;
        qx += k * px * px;
        qy += k * py * py;
        qz += k * pz * pz;
        x0 = x0.min(x);
        y0 = y0.min(y);
        z0 = z0.min(z);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
        z1 = z1.max(z + 1);
    };

    let bz0 = lo.z >> 4;
    let by0 = lo.y >> 4;
    let bx0 = lo.x >> 4;
    let mut bz = bz0;
    while bz * 16 < hi.z {
        let mut by = by0;
        while by * 16 < hi.y {
            let mut bx = bx0;
            while bx * 16 < hi.x {
                if bx >= 0 && by >= 0 && bz >= 0 {
                    let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                    if let Some(b) = volume.bricks.get(&key) {
                        for i in 0..BRICK_CELLS {
                            let m = b.cells[i];
                            if m != 0 {
                                let vx = bx * 16 + (i & 15) as i32;
                                let vy = by * 16 + ((i >> 4) & 15) as i32;
                                let vz = bz * 16 + (i >> 8) as i32;
                                if vx >= lo.x && vx < hi.x && vy >= lo.y && vy < hi.y && vz >= lo.z && vz < hi.z {
                                    add(vx, vy, vz, w(m));
                                }
                            }
                        }
                    } else {
                        let m = volume.uniform_at(key);
                        if m != 0 {
                            let km = w(m);
                            let xa = lo.x.max(bx * 16);
                            let xb = hi.x.min(bx * 16 + 16);
                            let ya = lo.y.max(by * 16);
                            let yb = hi.y.min(by * 16 + 16);
                            let za = lo.z.max(bz * 16);
                            let zb = hi.z.min(bz * 16 + 16);
                            for vz in za..zb {
                                for vy in ya..yb {
                                    for vx in xa..xb {
                                        add(vx, vy, vz, km);
                                    }
                                }
                            }
                        }
                    }
                }
                bx += 1;
            }
            by += 1;
        }
        bz += 1;
    }

    if x0 == i32::MAX {
        return ChunkGeometry {
            exact: None,
            shapes: Vec::new(),
            cell: 8,
        };
    }
    let com = if mass > 0.0 {
        DVec3::new(sx / mass, sy / mass, sz / mass)
    } else {
        DVec3::ZERO
    };
    let voxel_i = (mass * 1e-4) / 12.0;
    let m2x = (qx - mass * com.x * com.x).max(0.0) + voxel_i;
    let m2y = (qy - mass * com.y * com.y).max(0.0) + voxel_i;
    let m2z = (qz - mass * com.z * com.z).max(0.0) + voxel_i;
    ChunkGeometry {
        exact: None,
        shapes: vec![Shape {
            min: IVec3::new(x0, y0, z0),
            max: IVec3::new(x1, y1, z1),
            mass,
            com,
            inertia: DVec3::new(m2y + m2z, m2x + m2z, m2x + m2y),
        }],
        cell: 8,
    }
}

/// Adaptive-LOD contact geometry for a chunk `[lo, hi)` within `budget` boxes,
/// matching `volume.ts:chunkShapes`.
///
/// Chooses the finest cell size in `{1, 2, 3, 4, 6, 8}` cm whose greedy boxes fit
/// within `budget`, tightening every box to its actual voxels while preserving exact
/// total mass, centre of mass, and diagonal inertia.
pub fn chunk_shapes(
    volume: &dyn VoxelReader,
    lo: IVec3,
    hi: IVec3,
    budget: usize,
    mass_of: impl Fn(u8) -> f64,
    hint: i32,
) -> ChunkGeometry {
    let dims = hi - lo;
    if dims.x <= 0 || dims.y <= 0 || dims.z <= 0 {
        return ChunkGeometry::empty();
    }
    // Skip completely empty brick regions without copying dense memory.
    if volume.has_brick(BrickKey::default()).is_some() {
        let mut any = false;
        let mut bz = lo.z >> 4;
        'scan: while bz * 16 < hi.z {
            let mut by = lo.y >> 4;
            while by * 16 < hi.y {
                let mut bx = lo.x >> 4;
                while bx * 16 < hi.x {
                    if bx >= 0
                        && by >= 0
                        && bz >= 0
                        && volume.has_brick(BrickKey::new(bx as u32, by as u32, bz as u32)) == Some(true)
                    {
                        any = true;
                        break 'scan;
                    }
                    bx += 1;
                }
                by += 1;
            }
            bz += 1;
        }
        if !any {
            return ChunkGeometry::empty();
        }
    }

    let a = volume.dense(lo, hi);
    if !a.iter().any(|&v| v != 0) {
        return ChunkGeometry::empty();
    }

    let nx = dims.x as usize;
    let ny = dims.y as usize;
    let nz = dims.z as usize;

    let boxes_from_mass = |boxes: &[CellBox]| -> Vec<Shape> {
        let mut weight = [f64::NAN; 256];
        let mut shapes = Vec::with_capacity(boxes.len());
        for b in boxes {
            let mut mass = 0.0_f64;
            let mut x0 = i32::MAX;
            let mut y0 = i32::MAX;
            let mut z0 = i32::MAX;
            let mut x1 = i32::MIN;
            let mut y1 = i32::MIN;
            let mut z1 = i32::MIN;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut sz = 0.0_f64;
            let mut qx = 0.0_f64;
            let mut qy = 0.0_f64;
            let mut qz = 0.0_f64;
            for z in b.min.z..b.max.z {
                for y in b.min.y..b.max.y {
                    let row = nx * ((y - lo.y) as usize + ny * ((z - lo.z) as usize));
                    for x in b.min.x..b.max.x {
                        let m = a[row + (x - lo.x) as usize];
                        if m == 0 {
                            continue;
                        }
                        let mut w = weight[m as usize];
                        if w.is_nan() {
                            w = mass_of(m);
                            weight[m as usize] = w;
                        }
                        let px = (x as f64 + 0.5) * 0.01;
                        let py = (y as f64 + 0.5) * 0.01;
                        let pz = (z as f64 + 0.5) * 0.01;
                        mass += w;
                        sx += w * px;
                        sy += w * py;
                        sz += w * pz;
                        qx += w * px * px;
                        qy += w * py * py;
                        qz += w * pz * pz;
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        z0 = z0.min(z);
                        x1 = x1.max(x + 1);
                        y1 = y1.max(y + 1);
                        z1 = z1.max(z + 1);
                    }
                }
            }
            if x0 == i32::MAX {
                continue;
            }
            let com = if mass > 0.0 {
                DVec3::new(sx / mass, sy / mass, sz / mass)
            } else {
                DVec3::ZERO
            };
            let voxel_i = (mass * 1e-4) / 12.0;
            let m2x = (qx - mass * com.x * com.x).max(0.0) + voxel_i;
            let m2y = (qy - mass * com.y * com.y).max(0.0) + voxel_i;
            let m2z = (qz - mass * com.z * com.z).max(0.0) + voxel_i;
            shapes.push(Shape {
                min: IVec3::new(x0, y0, z0),
                max: IVec3::new(x1, y1, z1),
                mass,
                com,
                inertia: DVec3::new(m2y + m2z, m2x + m2z, m2x + m2y),
            });
        }
        shapes
    };

    if budget <= 2 {
        return ChunkGeometry {
            exact: None,
            shapes: boxes_from_mass(&[CellBox { min: lo, max: hi }]),
            cell: 8,
        };
    }

    let boxes_at = |cell: i32| -> Vec<CellBox> {
        let cu = cell as usize;
        let cx_n = (nx + cu - 1) / cu;
        let cy_n = (ny + cu - 1) / cu;
        let cz_n = (nz + cu - 1) / cu;
        let mut grid = vec![0u8; cx_n * cy_n * cz_n];
        if cu == 1 {
            for (g, &v) in grid.iter_mut().zip(a.iter()) {
                *g = (v != 0) as u8;
            }
        } else {
            let cx_lut: Vec<usize> = (0..nx).map(|x| x / cu).collect();
            for z in 0..nz {
                let gz = z / cu;
                for y in 0..ny {
                    let row = nx * (y + ny * z);
                    let at = cx_n * ((y / cu) + cy_n * gz);
                    for x in 0..nx {
                        if a[row + x] != 0 {
                            grid[at + cx_lut[x]] = 1;
                        }
                    }
                }
            }
        }
        greedy_grid(&mut grid, IVec3::new(cx_n as i32, cy_n as i32, cz_n as i32))
            .into_iter()
            .map(|b| CellBox {
                min: lo + b.min * cell,
                max: hi.min(lo + b.max * cell),
            })
            .collect()
    };

    let mut tried: FxHashMap<i32, Vec<CellBox>> = FxHashMap::default();
    let mut fits = |cell: i32| -> bool {
        let b = tried.entry(cell).or_insert_with(|| boxes_at(cell));
        b.len() <= budget
    };

    const SIZES: [i32; 6] = [1, 2, 3, 4, 6, 8];
    let cell = if let Some(from) = SIZES.iter().position(|&s| s == hint) {
        let mut chosen = 8;
        for &s in &SIZES[from..SIZES.len() - 1] {
            if fits(s) {
                chosen = s;
                break;
            }
        }
        chosen
    } else if fits(4) {
        if fits(2) {
            if fits(1) { 1 } else { 2 }
        } else if fits(3) {
            3
        } else {
            4
        }
    } else if fits(6) {
        6
    } else {
        8
    };

    let boxes = tried.remove(&cell).unwrap_or_else(|| boxes_at(cell));
    let shapes = boxes_from_mass(&boxes);
    let exact = if cell == 1 { Some(boxes) } else { None };
    ChunkGeometry { exact, shapes, cell }
}

/// Fast-path wrapper for [`SparseVolume`]: uses brick-wise [`chunk_box_sparse`] when `budget <= 2`.
pub fn chunk_shapes_sparse(
    volume: &SparseVolume,
    lo: IVec3,
    hi: IVec3,
    budget: usize,
    mass_of: impl Fn(u8) -> f64,
    hint: i32,
) -> ChunkGeometry {
    if budget <= 2 {
        return chunk_box_sparse(volume, lo, hi, &mass_of);
    }
    chunk_shapes(volume, lo, hi, budget, mass_of, hint)
}

/// Merge boxes that abut with identical cross-sections (e.g. across `64³` chunk borders),
/// combining mass properties exactly via the parallel-axis theorem. Matches `volume.ts:mergeShapes`.
pub fn merge_shapes(shapes: &[Shape]) -> Vec<Shape> {
    let mut list: Vec<Shape> = shapes.to_vec();
    let mut merged = true;
    while merged {
        merged = false;
        for a in 0..3usize {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            let mut groups: FxHashMap<[i32; 4], Vec<Shape>> = FxHashMap::default();
            for s in list.drain(..) {
                let mn = s.min.to_array();
                let mx = s.max.to_array();
                groups.entry([mn[b], mx[b], mn[c], mx[c]]).or_default().push(s);
            }
            for (_, mut group) in groups {
                group.sort_unstable_by_key(|s| s.min.to_array()[a]);
                let mut iter = group.into_iter();
                let mut current = match iter.next() {
                    Some(s) => s,
                    None => continue,
                };
                for s in iter {
                    if s.min.to_array()[a] != current.max.to_array()[a] {
                        list.push(current);
                        current = s;
                        continue;
                    }
                    let mass = current.mass + s.mass;
                    let com = if mass > 0.0 {
                        (current.com * current.mass + s.com * s.mass) / mass
                    } else {
                        current.com
                    };
                    let shift = |t: &Shape, k: usize| -> f64 {
                        let d1 = t.com.to_array()[(k + 1) % 3] - com.to_array()[(k + 1) % 3];
                        let d2 = t.com.to_array()[(k + 2) % 3] - com.to_array()[(k + 2) % 3];
                        t.mass * (d1 * d1 + d2 * d2)
                    };
                    let mut new_max = current.max.to_array();
                    new_max[a] = s.max.to_array()[a];
                    let ci = current.inertia.to_array();
                    let si = s.inertia.to_array();
                    let inertia = DVec3::new(
                        ci[0] + si[0] + shift(&current, 0) + shift(&s, 0),
                        ci[1] + si[1] + shift(&current, 1) + shift(&s, 1),
                        ci[2] + si[2] + shift(&current, 2) + shift(&s, 2),
                    );
                    current = Shape {
                        min: current.min,
                        max: IVec3::from_array(new_max),
                        mass,
                        com,
                        inertia,
                    };
                    merged = true;
                }
                list.push(current);
            }
        }
    }
    list
}

/// Contact boxes for overhangs / cave roofs / grains of a terrain column above its solid
/// base run (`base[x + nx * z]`) within `64³` chunk layer `cy`. Matches `volume.ts:layerShapes`.
pub fn layer_shapes(
    v: &SparseVolume,
    base: &[u16],
    tops: &[u16],
    cy: i32,
    budget: usize,
    mass_of: impl Fn(u8) -> f64,
    hint: i32,
) -> Option<ChunkGeometry> {
    let nx = v.dims.x;
    let ny = v.dims.y;
    let nz = v.dims.z;
    let y0 = cy * (CHUNK as i32);
    let y1 = ny.min(y0 + CHUNK as i32);
    let mut a = IVec3::new(nx, y1, nz);
    let mut b = IVec3::new(0, y0, 0);
    for z in 0..nz {
        for x in 0..nx {
            let i = (x + nx * z) as usize;
            let y = base[i] as i32;
            let t = tops[i] as i32;
            if t <= y || (y >> 6) > cy || ((t - 1) >> 6) < cy {
                continue;
            }
            a.x = a.x.min(x);
            a.z = a.z.min(z);
            b.x = b.x.max(x + 1);
            b.z = b.z.max(z + 1);
            a.y = a.y.min(y0.max(y));
            b.y = b.y.max(y1.min(t));
        }
    }
    if !(a.x < b.x && a.y < b.y && a.z < b.z) {
        return None;
    }

    struct MaskedLayer<'a> {
        v: &'a SparseVolume,
        base: &'a [u16],
    }

    impl VoxelReader for MaskedLayer<'_> {
        fn dims(&self) -> IVec3 {
            self.v.dims
        }
        fn get(&self, x: i32, y: i32, z: i32) -> u8 {
            if !self.v.inside(x, y, z) {
                return 0;
            }
            if y < self.base[(x + self.v.dims.x * z) as usize] as i32 {
                0
            } else {
                self.v.get(x, y, z)
            }
        }
        fn dense(&self, lo: IVec3, hi: IVec3) -> Vec<u8> {
            let mut d = self.v.dense(lo, hi);
            let n = hi - lo;
            let nx = n.x as usize;
            let ny = n.y as usize;
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let b_lim = hi.y.min(self.base[(x + self.v.dims.x * z) as usize] as i32);
                    for y in lo.y..b_lim {
                        let idx = (x - lo.x) as usize
                            + nx * ((y - lo.y) as usize + ny * (z - lo.z) as usize);
                        d[idx] = 0;
                    }
                }
            }
            d
        }
    }

    let masked = MaskedLayer { v, base };
    Some(chunk_shapes(&masked, a, b, budget, mass_of, hint))
}
