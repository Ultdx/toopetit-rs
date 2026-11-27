//! Exact occupied bounds (best-first binary heap search), center of mass, and ground footprint
//! (Phase 21 SDK — `bounds.ts` parity).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tp_math::{DQuat, DVec3, IVec3, transformed_bounds};
use tp_voxel::{BrickKey, Palette, SparseVolume, VOXEL, VoxelGenerator};

use crate::frames::Pose;
use crate::source::{GeneratorSource, VolumeSource, VoxelSource};

/// Axis-aligned half-open box `[lo, hi)` in voxel cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellBox {
    pub lo: [i32; 3],
    pub hi: [i32; 3],
}

/// Occupied bounds of an object in cells, local metres, oriented world box, and world AABB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub cells: CellBox,
    pub local_min: [f64; 3],
    pub local_max: [f64; 3],
    pub oriented_center: [f64; 3],
    pub oriented_half_extents: [f64; 3],
    pub oriented_rotation: DQuat,
    pub world_min: [f64; 3],
    pub world_max: [f64; 3],
}

/// Center of mass result in kg and metres (local and world frames).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CenterOfMass {
    pub mass: f64,
    pub local: [f64; 3],
    pub world: [f64; 3],
}

/// Object horizontal ground footprint metrics (metres / m²).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Footprint {
    pub area: f64,
    pub rect: [f64; 4],
    pub base: f64,
    pub contact: f64,
}

/// Filter selecting which non-empty materials count toward occupied bounds.
#[derive(Clone, Copy)]
pub enum PartFilter<'a> {
    All,
    Material(u8),
    Predicate(&'a dyn Fn(u8) -> bool),
}

impl PartFilter<'_> {
    #[inline]
    fn matches(&self, m: u8) -> bool {
        if m == 0 {
            return false;
        }
        match *self {
            PartFilter::All => true,
            PartFilter::Material(target) => m == target,
            PartFilter::Predicate(f) => f(m),
        }
    }
}

const STRIDE: [usize; 3] = [1, 16, 256];

/// Exact occupied cell bounds of any [`VoxelSource`] using best-first search over brick boxes.
pub fn source_bounds(src: &mut dyn VoxelSource, filter: PartFilter<'_>) -> Option<CellBox> {
    let dims = src.dims();
    if dims.x <= 0 || dims.y <= 0 || dims.z <= 0 {
        return None;
    }
    let n = [
        ((dims.x + 15) >> 4) as i32,
        ((dims.y + 15) >> 4) as i32,
        ((dims.z + 15) >> 4) as i32,
    ];
    let dims_a = [dims.x, dims.y, dims.z];
    let mut seen: FxHashMap<[i32; 6], i16> = FxHashMap::default();

    let cells_of = |b: [i32; 6]| -> ([i32; 3], [i32; 3]) {
        (
            [b[0] * 16, b[1] * 16, b[2] * 16],
            [
                dims_a[0].min(b[3] * 16),
                dims_a[1].min(b[4] * 16),
                dims_a[2].min(b[5] * 16),
            ],
        )
    };

    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];

    for a in 0..3usize {
        for side in [-1i32, 1i32] {
            let mut best = if side < 0 { i32::MAX } else { i32::MIN };
            let mut heap: BinaryHeap<Reverse<(i32, [i32; 6])>> = BinaryHeap::new();
            let root = [0, 0, 0, n[0], n[1], n[2]];
            let root_key = if side < 0 { root[a] } else { -root[a + 3] };
            heap.push(Reverse((root_key, root)));

            while let Some(Reverse((_, b))) = heap.pop() {
                let (clo, chi) = cells_of(b);
                if if side < 0 {
                    clo[a] >= best
                } else {
                    chi[a] <= best
                } {
                    break;
                }
                let c = *seen.entry(b).or_insert_with(|| {
                    let raw = src.classify(IVec3::from_array(clo), IVec3::from_array(chi));
                    if raw > 0 && !filter.matches(raw as u8) {
                        0
                    } else {
                        raw
                    }
                });
                if c == 0 {
                    continue;
                }
                if c > 0 {
                    best = if side < 0 {
                        best.min(clo[a])
                    } else {
                        best.max(chi[a])
                    };
                    continue;
                }
                if (b[3] - b[0]) + (b[4] - b[1]) + (b[5] - b[2]) == 3 {
                    let cells = src.brick(b[0], b[1], b[2]);
                    let span = [
                        (chi[0] - clo[0]) as usize,
                        (chi[1] - clo[1]) as usize,
                        (chi[2] - clo[2]) as usize,
                    ];
                    let u = (a + 1) % 3;
                    let w = (a + 2) % 3;
                    for s in 0..span[a] {
                        let layer = if side < 0 { s } else { span[a] - 1 - s };
                        let at = clo[a] + layer as i32;
                        if if side < 0 {
                            at >= best
                        } else {
                            at + 1 <= best
                        } {
                            break;
                        }
                        let mut found = false;
                        'layer_scan: for i in 0..span[u] {
                            let mut idx = layer * STRIDE[a] + i * STRIDE[u];
                            for _ in 0..span[w] {
                                if filter.matches(cells[idx]) {
                                    found = true;
                                    break 'layer_scan;
                                }
                                idx += STRIDE[w];
                            }
                        }
                        if found {
                            best = if side < 0 { at } else { at + 1 };
                            break;
                        }
                    }
                    continue;
                }
                let split = |l: i32, h: i32| -> ([i32; 3], usize) {
                    if h - l > 1 {
                        ([l, (l + h) >> 1, h], 2)
                    } else {
                        ([l, h, 0], 1)
                    }
                };
                let (cx, nx_c) = split(b[0], b[3]);
                let (cy, ny_c) = split(b[1], b[4]);
                let (cz, nz_c) = split(b[2], b[5]);
                for i in 0..nx_c {
                    for j in 0..ny_c {
                        for k in 0..nz_c {
                            let child = [cx[i], cy[j], cz[k], cx[i + 1], cy[j + 1], cz[k + 1]];
                            let key = if side < 0 { child[a] } else { -child[a + 3] };
                            heap.push(Reverse((key, child)));
                        }
                    }
                }
            }
            if side < 0 {
                lo[a] = best;
            } else {
                hi[a] = best;
            }
        }
    }

    if lo[0] < i32::MAX {
        Some(CellBox { lo, hi })
    } else {
        None
    }
}

/// Exact occupied cell bounds of a [`SparseVolume`] without scanning interior bricks.
pub fn volume_bounds(v: &SparseVolume, filter: PartFilter<'_>) -> Option<CellBox> {
    let mut list: Vec<([i32; 3], u8)> = Vec::with_capacity(v.bricks.len() + v.uniform.len());
    for &k in v.bricks.keys() {
        list.push(([k.bx() as i32, k.by() as i32, k.bz() as i32], 0));
    }
    for (&k, &m) in &v.uniform {
        if filter.matches(m) {
            list.push(([k.bx() as i32, k.by() as i32, k.bz() as i32], m));
        }
    }
    if list.is_empty() {
        return None;
    }
    let dims = [v.dims.x, v.dims.y, v.dims.z];
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for a in 0..3usize {
        for side in [-1i32, 1i32] {
            list.sort_by_key(|&(c, _)| side * -c[a]);
            let mut best = if side < 0 { i32::MAX } else { i32::MIN };
            for &(c, m) in &list {
                let base = c[a] * 16;
                if if side < 0 {
                    base >= best
                } else {
                    dims[a].min(base + 16) <= best
                } {
                    break;
                }
                if m != 0 {
                    best = if side < 0 {
                        best.min(base)
                    } else {
                        best.max(dims[a].min(base + 16))
                    };
                    continue;
                }
                let bk = BrickKey::new(c[0] as u32, c[1] as u32, c[2] as u32);
                let cells = &v.bricks[&bk].cells;
                for (i, &m2) in cells.iter().enumerate() {
                    if !filter.matches(m2) {
                        continue;
                    }
                    let local = match a {
                        0 => i & 15,
                        1 => (i >> 4) & 15,
                        _ => i >> 8,
                    } as i32;
                    let at = base + local;
                    best = if side < 0 {
                        best.min(at)
                    } else {
                        best.max(at + 1)
                    };
                }
            }
            if side < 0 {
                lo[a] = best;
            } else {
                hi[a] = best;
            }
        }
    }
    if lo[0] < i32::MAX {
        Some(CellBox { lo, hi })
    } else {
        None
    }
}

/// Exact occupied cells of a [`VoxelGenerator`] over `[offset, offset + dims)`.
pub fn generator_bounds(
    gen_ref: &dyn VoxelGenerator,
    dims: IVec3,
    filter: PartFilter<'_>,
    offset: IVec3,
) -> Option<CellBox> {
    let mut src = GeneratorSource::new(gen_ref, dims, offset);
    let b = source_bounds(&mut src, filter)?;
    Some(CellBox {
        lo: [b.lo[0] + offset.x, b.lo[1] + offset.y, b.lo[2] + offset.z],
        hi: [b.hi[0] + offset.x, b.hi[1] + offset.y, b.hi[2] + offset.z],
    })
}

/// Full local, oriented, and world bounds derived from occupied cells and a [`Pose`].
pub fn bounds_from_cells(cells: CellBox, pose: &Pose) -> Bounds {
    let min = [
        cells.lo[0] as f64 * VOXEL,
        cells.lo[1] as f64 * VOXEL,
        cells.lo[2] as f64 * VOXEL,
    ];
    let max = [
        cells.hi[0] as f64 * VOXEL,
        cells.hi[1] as f64 * VOXEL,
        cells.hi[2] as f64 * VOXEL,
    ];
    let wb = transformed_bounds(
        DVec3::from_array(min),
        DVec3::from_array(max),
        DVec3::from_array(pose.position),
        pose.rotation,
    );
    let mid = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    Bounds {
        cells,
        local_min: min,
        local_max: max,
        oriented_center: pose.local_to_world(mid),
        oriented_half_extents: [
            (max[0] - min[0]) * 0.5,
            (max[1] - min[1]) * 0.5,
            (max[2] - min[2]) * 0.5,
        ],
        oriented_rotation: pose.rotation,
        world_min: wb.min.to_array(),
        world_max: wb.max.to_array(),
    }
}

/// Occupied bounds of a materialized [`SparseVolume`] at `pose`.
pub fn occupied_bounds(
    v: &SparseVolume,
    pose: &Pose,
    filter: PartFilter<'_>,
) -> Option<Bounds> {
    let cells = volume_bounds(v, filter)?;
    Some(bounds_from_cells(cells, pose))
}

fn visit_source<F>(src: &mut dyn VoxelSource, mut on_box: F)
where
    F: FnMut([i32; 3], [i32; 3], u8),
{
    let dims = src.dims();
    let n = [
        ((dims.x + 15) >> 4).max(0),
        ((dims.y + 15) >> 4).max(0),
        ((dims.z + 15) >> 4).max(0),
    ];
    let mut stack = vec![[0, 0, 0, n[0], n[1], n[2]]];
    while let Some(b) = stack.pop() {
        let lo = [b[0] * 16, b[1] * 16, b[2] * 16];
        let hi = [
            dims.x.min(b[3] * 16),
            dims.y.min(b[4] * 16),
            dims.z.min(b[5] * 16),
        ];
        let c = src.classify(IVec3::from_array(lo), IVec3::from_array(hi));
        if c == 0 {
            continue;
        }
        if c > 0 {
            on_box(lo, hi, c as u8);
            continue;
        }
        if (b[3] - b[0]) + (b[4] - b[1]) + (b[5] - b[2]) == 3 {
            let cells = src.brick(b[0], b[1], b[2]);
            for z in lo[2]..hi[2] {
                for y in lo[1]..hi[1] {
                    for x in lo[0]..hi[0] {
                        let m =
                            cells[(x & 15) as usize + 16 * ((y & 15) as usize + 16 * (z & 15) as usize)];
                        if m != 0 {
                            on_box([x, y, z], [x + 1, y + 1, z + 1], m);
                        }
                    }
                }
            }
            continue;
        }
        let split = |l: i32, h: i32| -> ([i32; 3], usize) {
            if h - l > 1 {
                ([l, (l + h) >> 1, h], 2)
            } else {
                ([l, h, 0], 1)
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
}

/// Mass and center of mass of any [`VoxelSource`].
pub fn center_of_mass(
    src: &mut dyn VoxelSource,
    pose: &Pose,
    palette: &Palette,
    density_scale: f64,
) -> Option<CenterOfMass> {
    let k = 1e-6 * density_scale;
    let mut mass = 0.0f64;
    let mut sum = [0.0f64; 3];
    visit_source(src, |lo, hi, m| {
        let Some(mat) = palette.material(m) else {
            return;
        };
        let vol = (hi[0] - lo[0]) as f64 * (hi[1] - lo[1]) as f64 * (hi[2] - lo[2]) as f64;
        let w = vol * mat.density * k;
        mass += w;
        for a in 0..3 {
            sum[a] += w * (lo[a] + hi[a]) as f64 * 0.5;
        }
    });
    if !(mass > 0.0) {
        return None;
    }
    let local = [
        (sum[0] / mass) * VOXEL,
        (sum[1] / mass) * VOXEL,
        (sum[2] / mass) * VOXEL,
    ];
    Some(CenterOfMass {
        mass,
        local,
        world: pose.local_to_world(local),
    })
}

/// Mass and center of mass of a [`SparseVolume`].
pub fn center_of_mass_volume(
    v: &SparseVolume,
    pose: &Pose,
    palette: &Palette,
    density_scale: f64,
) -> Option<CenterOfMass> {
    let mut src = VolumeSource::new(v);
    center_of_mass(&mut src, pose, palette, density_scale)
}

/// Horizontal footprint of any [`VoxelSource`].
pub fn footprint(src: &mut dyn VoxelSource) -> Option<Footprint> {
    let dims = src.dims();
    let fine = (dims.x as i64) * (dims.z as i64) <= (64 << 20);
    let step = if fine { 1 } else { 16 };
    let nx = ((dims.x + step - 1) / step).max(1) as usize;
    let nz = ((dims.z + step - 1) / step).max(1) as usize;
    let mut low = vec![u16::MAX; nx * nz];
    visit_source(src, |lo, hi, _| {
        let y16 = lo[1].clamp(0, u16::MAX as i32 - 1) as u16;
        let zs = (lo[2] / step).max(0) as usize;
        let ze = ((hi[2] + step - 1) / step).min(nz as i32) as usize;
        let xs = (lo[0] / step).max(0) as usize;
        let xe = ((hi[0] + step - 1) / step).min(nx as i32) as usize;
        for z in zs..ze {
            for x in xs..xe {
                let idx = x + nx * z;
                if y16 < low[idx] {
                    low[idx] = y16;
                }
            }
        }
    });
    let mut n = 0usize;
    let mut base = u16::MAX;
    let mut rx0 = usize::MAX;
    let mut rz0 = usize::MAX;
    let mut rx1 = 0usize;
    let mut rz1 = 0usize;
    for z in 0..nz {
        for x in 0..nx {
            let y = low[x + nx * z];
            if y == u16::MAX {
                continue;
            }
            n += 1;
            if y < base {
                base = y;
            }
            rx0 = rx0.min(x);
            rz0 = rz0.min(z);
            rx1 = rx1.max(x + 1);
            rz1 = rz1.max(z + 1);
        }
    }
    if n == 0 {
        return None;
    }
    let contact = low.iter().filter(|&&y| y == base).count();
    let cell = step as f64 * VOXEL;
    Some(Footprint {
        area: n as f64 * cell * cell,
        rect: [
            rx0 as f64 * cell,
            rz0 as f64 * cell,
            (rx1 as f64 * cell).min(dims.x as f64 * VOXEL),
            (rz1 as f64 * cell).min(dims.z as f64 * VOXEL),
        ],
        base: base as f64 * VOXEL,
        contact: contact as f64 * cell * cell,
    })
}

/// Horizontal footprint of a [`SparseVolume`].
pub fn footprint_volume(v: &SparseVolume) -> Option<Footprint> {
    let mut src = VolumeSource::new(v);
    footprint(&mut src)
}
