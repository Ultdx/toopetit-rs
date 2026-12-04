//! World-level integration for GPU PBF particle water (`src/adapters/rapier/physics-world.ts`:
//! `fluidBoxes`, `fluidShapes`, `fluidWorldBoxes`, plus `VoxelWorld` scene fill & stepping).
//!
//! Computes exact 1 cm union boxes per `64³` chunk (cached per revision and world pose), terrain
//! heightfield strips + exact overhang boxes, and soft-body node colliders read straight from
//! Rapier, filtered strictly through the 16 cm liquid [`CellGrid`].

use glam::{DVec3, IVec3};
use rapier3d::prelude::{ColliderSet, RigidBodyHandle, RigidBodySet};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::SlotMap;
use tp_math::{CellGrid, hypot2};
use tp_physics::{
    ClusterVolume, FloatingOrigin, FluidBox, ObjectId, WATER_CELL_M, WaterGpuBackend,
};
use tp_scene::LoadedScene;
use tp_voxel::{
    BrickKey, CHUNK, CellBox, Shape, SparseVolume, VOXEL as VOXEL_SIZE_M, exact_boxes,
    greedy_grid, merge_shapes,
};

use crate::object::{Mode, VoxelObject};
use crate::terrain_stream::{COL_SIZE_M, TerrainColumn, TerrainStream};
use crate::world::VoxelWorld;

#[derive(Default)]
struct ObjectFluidCache {
    revision: u64,
    occupied_chunks: Vec<(i32, i32, i32)>,
    chunk_exact: FxHashMap<(i32, i32, i32), Vec<CellBox>>,
    merged_keys: Vec<(i32, i32, i32)>,
    merged_gen: u64,
    merged_shapes: Vec<CellBox>,
    world_pose: Option<([f64; 3], [f64; 4], Option<RigidBodyHandle>, u64)>,
    world_boxes: Vec<FluidBox>,
}

#[derive(Default)]
struct TerrainFluidCache {
    revision: u64,
    y_min_cm: i32,
    base: Vec<u16>,
    above_exact: Vec<CellBox>,
    region_key: Option<([i32; 3], [i32; 3])>,
    world_boxes: Vec<FluidBox>,
}

/// Per-world exact 1 cm fluid box cache (`physics-world.ts:fluidShapes` / `fluidWorldBoxes`).
#[derive(Default)]
pub struct FluidBoxCache {
    objects: FxHashMap<ObjectId, ObjectFluidCache>,
    terrain: FxHashMap<(i32, i32), TerrainFluidCache>,
}

impl FluidBoxCache {
    pub fn clear(&mut self) {
        self.objects.clear();
        self.terrain.clear();
    }

    /// Gather exact 1 cm world-space [`FluidBox`]es overlapping occupied cells of `cells` (`cell` m).
    #[allow(clippy::too_many_arguments)]
    pub fn gather(
        &mut self,
        cells: &CellGrid,
        cell: f64,
        objects: &SlotMap<ObjectId, VoxelObject>,
        terrain: &TerrainStream,
        origin: &FloatingOrigin,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
    ) -> Vec<FluidBox> {
        let g = cells.lo;
        let n = cells.dims;
        let x0 = g.x as f64 * cell;
        let y0 = g.y as f64 * cell;
        let z0 = g.z as f64 * cell;
        let x1 = (g.x + n.x) as f64 * cell;
        let y1 = (g.y + n.y) as f64 * cell;
        let z1 = (g.z + n.z) as f64 * cell;
        let region = ([x0, y0, z0], [x1, y1, z1]);

        let near = |a: [f64; 3], b: [f64; 3]| -> bool {
            !(b[0] < x0 || a[0] >= x1 || b[1] < y0 || a[1] >= y1 || b[2] < z0 || a[2] >= z1)
                && cells.any_cells(
                    (a[0] / cell).floor() as i32,
                    (a[1] / cell).floor() as i32,
                    (a[2] / cell).floor() as i32,
                    (b[0] / cell).floor() as i32,
                    (b[1] / cell).floor() as i32,
                    (b[2] / cell).floor() as i32,
                )
        };

        // Drop cache entries for removed objects / unloaded columns.
        if self.objects.len() > objects.len() + 32 {
            self.objects.retain(|oid, _| objects.contains_key(*oid));
        }
        if self.terrain.len() > terrain.columns.len() + 32 {
            self.terrain.retain(|k, _| terrain.columns.contains_key(k));
        }

        let mut boxes = Vec::new();

        // 1. Scene & dynamic objects (rigid, static, kinematic, soft).
        for (oid, obj) in objects {
            if matches!(obj.mode, Mode::Fluid | Mode::Debris) || obj.volume.solid_count == 0 {
                continue;
            }
            let (a, b) = obj.world_aabb();
            if !near(a.to_array(), b.to_array()) {
                continue;
            }

            if obj.mode == Mode::Soft {
                if let Some(body_handle) = obj.body {
                    if let Some(rb) = bodies.get(body_handle) {
                        for &ch in rb.colliders() {
                            if let Some(col) = colliders.get(ch) {
                                if let Some(cuboid) = col.shape().as_cuboid() {
                                    let wp = origin.rapier_to_world(col.translation());
                                    let rot = col.rotation();
                                    let he = cuboid.half_extents;
                                    let fb = FluidBox::from_obb(
                                        [wp.x, wp.y, wp.z],
                                        [he.x as f64, he.y as f64, he.z as f64],
                                        [rot.x as f64, rot.y as f64, rot.z as f64, rot.w as f64],
                                        Some(body_handle),
                                    );
                                    if near(fb.lo, fb.hi) {
                                        boxes.push(fb);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            let entry = self.objects.entry(oid).or_default();
            let world_boxes = object_world_boxes(entry, obj, region);
            for fb in world_boxes {
                if near(fb.lo, fb.hi) {
                    boxes.push(*fb);
                }
            }
        }

        // 2. Loaded level-0 terrain columns overlapping the fluid region.
        let cx0 = ((x0 - terrain.origin.x) / COL_SIZE_M).floor() as i32;
        let cx1 = ((x1 - terrain.origin.x) / COL_SIZE_M).floor() as i32;
        let cz0 = ((z0 - terrain.origin.z) / COL_SIZE_M).floor() as i32;
        let cz1 = ((z1 - terrain.origin.z) / COL_SIZE_M).floor() as i32;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let Some(col) = terrain.columns.get(&(cx, cz)) else {
                    continue;
                };
                if col.volume.solid_count == 0 {
                    continue;
                }
                let col_origin = col.world_origin();
                let col_hi = col_origin
                    + DVec3::new(
                        col.volume.dims.x as f64 * VOXEL_SIZE_M,
                        col.volume.dims.y as f64 * VOXEL_SIZE_M,
                        col.volume.dims.z as f64 * VOXEL_SIZE_M,
                    );
                if !near(col_origin.to_array(), col_hi.to_array()) {
                    continue;
                }
                let entry = self.terrain.entry((cx, cz)).or_default();
                let world_boxes = terrain_world_boxes(entry, col, region);
                for fb in world_boxes {
                    if near(fb.lo, fb.hi) {
                        boxes.push(*fb);
                    }
                }
            }
        }

        boxes
    }
}

fn merge_cell_boxes(list: &[CellBox]) -> Vec<CellBox> {
    if list.len() <= 1 {
        return list.to_vec();
    }
    let shapes: Vec<Shape> = list
        .iter()
        .map(|b| Shape {
            min: b.min,
            max: b.max,
            mass: 0.0,
            com: DVec3::ZERO,
            inertia: DVec3::ZERO,
        })
        .collect();
    merge_shapes(&shapes)
        .into_iter()
        .map(|s| CellBox { min: s.min, max: s.max })
        .collect()
}

fn object_world_boxes<'a>(
    cache: &'a mut ObjectFluidCache,
    obj: &VoxelObject,
    region: ([f64; 3], [f64; 3]),
) -> &'a [FluidBox] {
    let rev = obj.revision.wrapping_add(obj.volume.revision.rotate_left(17));
    if cache.revision != rev {
        cache.revision = rev;
        cache.chunk_exact.clear();
        cache.merged_keys.clear();
        cache.merged_shapes.clear();
        cache.merged_gen = cache.merged_gen.wrapping_add(1);
        cache.world_pose = None;
        cache.world_boxes.clear();

        let mut chunks: FxHashSet<(i32, i32, i32)> = FxHashSet::default();
        for key in obj.volume.bricks.keys() {
            let [bx, by, bz] = key.coords();
            chunks.insert(((bx >> 2) as i32, (by >> 2) as i32, (bz >> 2) as i32));
        }
        for (key, &m) in &obj.volume.uniform {
            if m != 0 {
                let [bx, by, bz] = key.coords();
                chunks.insert(((bx >> 2) as i32, (by >> 2) as i32, (bz >> 2) as i32));
            }
        }
        let mut sorted: Vec<(i32, i32, i32)> = chunks.into_iter().collect();
        sorted.sort_unstable();
        cache.occupied_chunks = sorted;
    }

    // Transform the 8 world region corners into local voxel space.
    let inv_q = obj.rotation.conjugate();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for c in 0..8 {
        let w = DVec3::new(
            if (c & 1) != 0 { region.1[0] } else { region.0[0] },
            if (c & 2) != 0 { region.1[1] } else { region.0[1] },
            if (c & 4) != 0 { region.1[2] } else { region.0[2] },
        );
        let l = (inv_q * (w - obj.position)) * 100.0;
        lo[0] = lo[0].min(l.x);
        lo[1] = lo[1].min(l.y);
        lo[2] = lo[2].min(l.z);
        hi[0] = hi[0].max(l.x);
        hi[1] = hi[1].max(l.y);
        hi[2] = hi[2].max(l.z);
    }

    let chunk_i = CHUNK as i32;
    let mut keys = Vec::new();
    for &(cx, cy, cz) in &cache.occupied_chunks {
        let cmin = [(cx * chunk_i) as f64, (cy * chunk_i) as f64, (cz * chunk_i) as f64];
        let cmax = [
            ((cx + 1) * chunk_i) as f64,
            ((cy + 1) * chunk_i) as f64,
            ((cz + 1) * chunk_i) as f64,
        ];
        if cmin[0] < hi[0]
            && cmax[0] > lo[0]
            && cmin[1] < hi[1]
            && cmax[1] > lo[1]
            && cmin[2] < hi[2]
            && cmax[2] > lo[2]
        {
            keys.push((cx, cy, cz));
        }
    }

    if keys != cache.merged_keys || cache.world_pose.is_none() {
        if keys != cache.merged_keys {
            let dims = obj.volume.dims;
            let mut raw = Vec::new();
            for &ck in &keys {
                let exact = cache.chunk_exact.entry(ck).or_insert_with(|| {
                    let clo = IVec3::new(ck.0 * chunk_i, ck.1 * chunk_i, ck.2 * chunk_i);
                    let chi = IVec3::new(
                        ((ck.0 + 1) * chunk_i).min(dims.x),
                        ((ck.1 + 1) * chunk_i).min(dims.y),
                        ((ck.2 + 1) * chunk_i).min(dims.z),
                    );
                    exact_boxes(obj.volume.as_ref(), clo, chi)
                });
                raw.extend_from_slice(exact);
            }
            cache.merged_shapes = merge_cell_boxes(&raw);
            cache.merged_keys = keys;
            cache.merged_gen = cache.merged_gen.wrapping_add(1);
        }
    }

    let pose = (
        obj.position.to_array(),
        [obj.rotation.x, obj.rotation.y, obj.rotation.z, obj.rotation.w],
        obj.body,
        cache.merged_gen,
    );
    if cache.world_pose == Some(pose) {
        return &cache.world_boxes;
    }

    let q = obj.rotation;
    let q_arr = [q.x, q.y, q.z, q.w];
    cache.world_boxes.clear();
    cache.world_boxes.reserve(cache.merged_shapes.len());
    for e in &cache.merged_shapes {
        let half = [
            (e.max.x - e.min.x) as f64 * 0.005,
            (e.max.y - e.min.y) as f64 * 0.005,
            (e.max.z - e.min.z) as f64 * 0.005,
        ];
        let local_center = DVec3::new(
            (e.min.x + e.max.x) as f64 * 0.005,
            (e.min.y + e.max.y) as f64 * 0.005,
            (e.min.z + e.max.z) as f64 * 0.005,
        );
        let center = obj.position + q * local_center;
        cache.world_boxes.push(FluidBox::from_obb(
            center.to_array(),
            half,
            q_arr,
            obj.body,
        ));
    }
    cache.world_pose = Some(pose);
    &cache.world_boxes
}

fn terrain_world_boxes<'a>(
    cache: &'a mut TerrainFluidCache,
    col: &TerrainColumn,
    region: ([f64; 3], [f64; 3]),
) -> &'a [FluidBox] {
    let rev = col.revision.wrapping_add(col.volume.revision.rotate_left(17));
    if cache.revision != rev || cache.y_min_cm != col.y_min_cm {
        let (base, above_exact) = compute_terrain_base_and_above(col.volume.as_ref());
        cache.revision = rev;
        cache.y_min_cm = col.y_min_cm;
        cache.base = base;
        cache.above_exact = above_exact;
        cache.region_key = None;
        cache.world_boxes.clear();
    }

    let p = col.world_origin();
    let dims = col.volume.dims;
    let lo = [
        ((region.0[0] - p.x) * 100.0).floor().max(0.0) as i32,
        ((region.0[1] - p.y) * 100.0).floor().max(0.0) as i32,
        ((region.0[2] - p.z) * 100.0).floor().max(0.0) as i32,
    ];
    let hi = [
        ((region.1[0] - p.x) * 100.0).ceil().min(dims.x as f64) as i32,
        ((region.1[1] - p.y) * 100.0).ceil().min(dims.y as f64) as i32,
        ((region.1[2] - p.z) * 100.0).ceil().min(dims.z as f64) as i32,
    ];
    let rkey = (lo, hi);
    if cache.region_key == Some(rkey) {
        return &cache.world_boxes;
    }

    let nx = dims.x as usize;
    let mut list = Vec::new();
    if lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2] {
        for z in lo[2]..hi[2] {
            let mut x = lo[0];
            while x < hi[0] {
                let h = hi[1].min(cache.base[x as usize + nx * z as usize] as i32);
                let mut x1 = x + 1;
                while x1 < hi[0]
                    && hi[1].min(cache.base[x1 as usize + nx * z as usize] as i32) == h
                {
                    x1 += 1;
                }
                if h > lo[1] {
                    list.push(CellBox {
                        min: IVec3::new(x, lo[1], z),
                        max: IVec3::new(x1, h, z + 1),
                    });
                }
                x = x1;
            }
        }
        for e in &cache.above_exact {
            if e.max.x > lo[0]
                && e.min.x < hi[0]
                && e.max.y > lo[1]
                && e.min.y < hi[1]
                && e.max.z > lo[2]
                && e.min.z < hi[2]
            {
                list.push(*e);
            }
        }
    }

    let merged = merge_cell_boxes(&list);
    cache.world_boxes.clear();
    cache.world_boxes.reserve(merged.len());
    for e in &merged {
        let half = [
            (e.max.x - e.min.x) as f64 * 0.005,
            (e.max.y - e.min.y) as f64 * 0.005,
            (e.max.z - e.min.z) as f64 * 0.005,
        ];
        let center = [
            p.x + (e.min.x + e.max.x) as f64 * 0.005,
            p.y + (e.min.y + e.max.y) as f64 * 0.005,
            p.z + (e.min.z + e.max.z) as f64 * 0.005,
        ];
        cache.world_boxes.push(FluidBox {
            center,
            half,
            rotation: [0.0, 0.0, 0.0, 1.0],
            extent: half,
            lo: [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
            hi: [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
            body: None,
        });
    }
    cache.region_key = Some(rkey);
    &cache.world_boxes
}

/// Compute contiguous solid run height from `y = 0` (`base`) plus exact 1 cm boxes of any solid
/// matter above that run (`above_exact`, overhangs/tunnel roofs).
fn compute_terrain_base_and_above(vol: &SparseVolume) -> (Vec<u16>, Vec<CellBox>) {
    let nx = vol.dims.x.max(0) as usize;
    let ny = vol.dims.y.max(0);
    let nz = vol.dims.z.max(0) as usize;
    let mut base = vec![0u16; nx * nz];
    if nx == 0 || ny == 0 || nz == 0 || vol.solid_count == 0 {
        return (base, Vec::new());
    }
    let layers = ((ny + 15) / 16) as u32;
    let bxn = (nx + 15) / 16;
    let bzn = (nz + 15) / 16;

    // Precompute bottom uniform solid run and top occupied brick per 16×16 brick column.
    let mut floor_by = vec![0u32; bxn * bzn];
    let mut ceil_by = vec![0u32; bxn * bzn];
    let mut has_any = vec![false; bxn * bzn];
    for bz in 0..bzn {
        for bx in 0..bxn {
            let idx = bx + bxn * bz;
            let mut by = 0u32;
            while by < layers && vol.uniform_at(BrickKey::new(bx as u32, by, bz as u32)) != 0 {
                by += 1;
            }
            floor_by[idx] = by;
            let mut top = layers;
            while top > 0 {
                let k = BrickKey::new(bx as u32, top - 1, bz as u32);
                if vol.bricks.contains_key(&k) || vol.uniform_at(k) != 0 {
                    break;
                }
                top -= 1;
            }
            if top > 0 {
                ceil_by[idx] = top - 1;
                has_any[idx] = true;
            }
        }
    }

    let mut min_above = ny;
    let mut max_above = 0i32;

    for z in 0..nz {
        let bz = z >> 4;
        let lz = z & 15;
        for x in 0..nx {
            let bx = x >> 4;
            let lx = x & 15;
            let bidx = bx + bxn * bz;
            if !has_any[bidx] {
                continue;
            }
            let c0 = lx + 256 * lz;
            // Walk up from floor_by to find contiguous solid run from y = 0.
            let mut run = (floor_by[bidx] as i32 * 16).min(ny);
            let mut by = floor_by[bidx];
            'run_up: while by <= ceil_by[bidx] && run < ny {
                let k = BrickKey::new(bx as u32, by, bz as u32);
                if let Some(b) = vol.bricks.get(&k) {
                    let y_lim = 16.min(ny - (by as i32 * 16)) as usize;
                    for ly in 0..y_lim {
                        if b.cells[c0 + 16 * ly] != 0 {
                            run = by as i32 * 16 + ly as i32 + 1;
                        } else {
                            break 'run_up;
                        }
                    }
                } else if vol.uniform_at(k) != 0 {
                    run = ((by as i32 + 1) * 16).min(ny);
                } else {
                    break 'run_up;
                }
                by += 1;
            }
            base[x + nx * z] = run as u16;

            // Check if any solid matter exists strictly above `run`.
            let top_max = ((ceil_by[bidx] as i32 + 1) * 16).min(ny);
            if run < top_max {
                let mut top_y = 0i32;
                'top_down: for tby in (0..=ceil_by[bidx]).rev() {
                    let y_base = tby as i32 * 16;
                    if y_base + 16 <= run {
                        break;
                    }
                    let k = BrickKey::new(bx as u32, tby, bz as u32);
                    if let Some(b) = vol.bricks.get(&k) {
                        let y_hi = (ny - y_base).min(16) - 1;
                        let y_lo = (run - y_base).max(0);
                        for ly in (y_lo..=y_hi).rev() {
                            if b.cells[c0 + 16 * (ly as usize)] != 0 {
                                top_y = y_base + ly + 1;
                                break 'top_down;
                            }
                        }
                    } else if vol.uniform_at(k) != 0 {
                        top_y = (y_base + 16).min(ny);
                        break 'top_down;
                    }
                }
                if top_y > run {
                    min_above = min_above.min(run);
                    max_above = max_above.max(top_y);
                }
            }
        }
    }

    if min_above >= max_above {
        return (base, Vec::new());
    }

    let ay = (max_above - min_above) as usize;
    let mut occ = vec![0u8; nx * ay * nz];
    let by0 = (min_above >> 4) as u32;
    let by1 = ((max_above - 1) >> 4) as u32;
    for bz in 0..bzn {
        for by in by0..=by1 {
            let yb = by as i32 * 16;
            for bx in 0..bxn {
                let k = BrickKey::new(bx as u32, by, bz as u32);
                let xb = bx * 16;
                let zb = bz * 16;
                if let Some(b) = vol.bricks.get(&k) {
                    for lz in 0..16 {
                        let z = zb + lz;
                        if z >= nz {
                            break;
                        }
                        for ly in 0..16 {
                            let y = yb + ly as i32;
                            if y < min_above || y >= max_above {
                                continue;
                            }
                            let oy = (y - min_above) as usize;
                            let row = nx * (oy + ay * z);
                            for lx in 0..16 {
                                let x = xb + lx;
                                if x >= nx {
                                    break;
                                }
                                if y >= base[x + nx * z] as i32
                                    && b.cells[lx + 16 * ly + 256 * lz] != 0
                                {
                                    occ[row + x] = 1;
                                }
                            }
                        }
                    }
                } else if vol.uniform_at(k) != 0 {
                    for lz in 0..16 {
                        let z = zb + lz;
                        if z >= nz {
                            break;
                        }
                        for ly in 0..16 {
                            let y = yb + ly as i32;
                            if y < min_above || y >= max_above {
                                continue;
                            }
                            let oy = (y - min_above) as usize;
                            let row = nx * (oy + ay * z);
                            for lx in 0..16 {
                                let x = xb + lx;
                                if x >= nx {
                                    break;
                                }
                                if y >= base[x + nx * z] as i32 {
                                    occ[row + x] = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let above_exact = greedy_grid(&mut occ, IVec3::new(nx as i32, ay as i32, nz as i32))
        .into_iter()
        .map(|b| CellBox {
            min: IVec3::new(b.min.x, b.min.y + min_above, b.min.z),
            max: IVec3::new(b.max.x, b.max.y + min_above, b.max.z),
        })
        .collect();
    (base, above_exact)
}

impl VoxelWorld {
    /// Attach or detach the asynchronous GPU compute backend for [`VoxelWorld::particle_water`].
    pub fn set_water_gpu(&mut self, gpu: Option<Box<dyn WaterGpuBackend>>) {
        if let Some(mut prev) = self.water_gpu.take() {
            prev.destroy();
        }
        self.water_gpu = gpu;
    }

    /// Whether a ready GPU compute backend is attached for particle water.
    pub fn has_water_gpu(&self) -> bool {
        self.water_gpu.as_deref().is_some_and(WaterGpuBackend::is_ready)
    }

    /// Block until any in-flight GPU particle-water batch completes and apply its results.
    pub fn settle_particle_water(&mut self) {
        if let Some(gpu) = self.water_gpu.as_deref_mut() {
            self.particle_water.settled(
                self.kill_y,
                &self.physics.origin,
                &mut self.physics.bodies,
                gpu,
            );
        }
    }

    /// Gather exact 1 cm world-space fluid collider boxes over occupied cells of `cells` (`cell` m).
    pub fn fluid_boxes_for(&mut self, cells: &CellGrid, cell: f64) -> Vec<FluidBox> {
        self.fluid_box_cache.gather(
            cells,
            cell,
            &self.objects,
            &self.terrain,
            &self.physics.origin,
            &self.physics.bodies,
            &self.physics.colliders,
        )
    }

    /// Populate [`VoxelWorld::particle_water`] from a scene's `fluids` list (`water.ts:129-141`).
    pub(crate) fn setup_particle_fluids(
        &mut self,
        loaded: &LoadedScene,
        ids: &FxHashMap<String, ObjectId>,
    ) {
        let Some(fluids) = loaded.description.fluids.as_ref() else {
            return;
        };
        for fill in fluids {
            if fill.kind != "water" {
                continue;
            }
            let Some(&oid) = ids.get(&fill.object) else {
                continue;
            };
            let Some(host) = self.objects.get(oid) else {
                continue;
            };
            let lo = fill.min.unwrap_or([0.0; 3]);
            let hi = fill.max.unwrap_or([0.0; 3]);
            let cyl = fill.cylinder.as_ref().and_then(|c| {
                (c.center.len() >= 2).then_some(([c.center[0], c.center[1]], c.radius))
            });
            self.particle_water
                .add_fill(host.position, host.rotation, lo, hi, cyl);
        }
    }

    /// Advance particle water one simulation step (`physics-world.ts:1692`, non-blocking unless
    /// `particle_water.blocking` is true).
    pub(crate) fn step_particle_water(&mut self, dt: f64) {
        if self.particle_water.particles.is_empty() && !self.particle_water.has_in_flight() {
            return;
        }
        // On streamed terrains, freeze particle water far from focus until its ground columns are loaded
        // (`voxel-world.ts:2547-2555`).
        if self.terrain.job_ro.is_some() {
            if let Some((lo, hi)) = self.particle_water.bounds {
                let dx = (lo[0] - self.focus.x).max(0.0).max(self.focus.x - hi[0]);
                let dz = (lo[2] - self.focus.z).max(0.0).max(self.focus.z - hi[2]);
                let d = hypot2(dx, dz);
                let radius = self.terrain.active_radius_cols as f64 * COL_SIZE_M;
                let margin = if self.particle_water.frozen { 0.0 } else { 8.0 };
                let near = d <= radius + margin;
                let cx0 = ((lo[0] - self.terrain.origin.x) / COL_SIZE_M).floor() as i32;
                let cx1 = ((hi[0] - self.terrain.origin.x) / COL_SIZE_M).floor() as i32;
                let cz0 = ((lo[2] - self.terrain.origin.z) / COL_SIZE_M).floor() as i32;
                let cz1 = ((hi[2] - self.terrain.origin.z) / COL_SIZE_M).floor() as i32;
                let mut loaded = near;
                'cols: for cz in cz0..=cz1 {
                    for cx in cx0..=cx1 {
                        if !self.terrain.columns.contains_key(&(cx, cz)) {
                            loaded = false;
                            break 'cols;
                        }
                    }
                }
                self.particle_water.frozen = !loaded;
            }
        }

        let kill_y = self.kill_y;
        let origin = &self.physics.origin;
        let bodies = &mut self.physics.bodies;
        let colliders = &self.physics.colliders;
        let objects = &self.objects;
        let terrain = &self.terrain;
        let cache = &mut self.fluid_box_cache;
        let gpu: Option<&mut (dyn WaterGpuBackend + '_)> = match self.water_gpu.as_mut() {
            Some(b) => Some(b.as_mut()),
            None => None,
        };

        self.particle_water
            .step(dt, kill_y, origin, bodies, gpu, |cells, _lo, _hi, bodies_ref| {
                cache.gather(cells, WATER_CELL_M, objects, terrain, origin, bodies_ref, colliders)
            });
    }

    /// Cached 64-voxel-aligned density iso-surface clusters for rendering [`VoxelWorld::particle_water`].
    /// Rebuilt only when `particle_water.revision` advances.
    pub fn particle_water_volumes(&mut self) -> &[ClusterVolume] {
        if self.particle_water.particles.is_empty() {
            self.particle_water_clusters.clear();
            self.particle_water_clusters_rev = self.particle_water.revision;
            return &self.particle_water_clusters;
        }
        if self.particle_water_clusters_rev != self.particle_water.revision
            || self.particle_water_clusters.is_empty()
        {
            let water_mat = self.palette.material_index("water").unwrap_or(10);
            self.particle_water_clusters = self.particle_water.render_volumes(water_mat);
            self.particle_water_clusters_rev = self.particle_water.revision;
        }
        &self.particle_water_clusters
    }
}
