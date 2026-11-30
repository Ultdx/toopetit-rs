//! Scene objects as brick trees (`object-trees.ts` & `planner.ts` BVH/meta parity).
//!
//! Compiles each [`BuiltObject`] from `tp-scene` into a bottom-up reduction pyramid inside the
//! shared [`BrickTree`], computes smooth octahedral brick normals, packs `objectSlots`
//! (`id | (level << 27)`), builds the flat BVH (`hierarchy`), populates the `10 × MAX_OBJECTS`
//! `Rgba32Float` object metadata texture, and computes per-`8×8`-tile nearest object distances for
//! `view_tile_compute.wgsl`.

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::{DQuat, DVec3};
use tp_scene::BuiltObject;
use tp_voxel::{
    BRICK_CELLS, BrickKey, BrickTree, NORMAL_BYTES, NodeCellsRef, NodeContent, Palette,
    SparseVolume, brick_normals, reduce_children, thin_at,
};

pub const MAX_OBJECTS: usize = 2048;
pub const TREE_ID: i32 = (MAX_OBJECTS - 1) as i32;
pub const META_TEXELS: u32 = 10;
const MAX_ENTRY_SLOTS: usize = 4096;

const OCT: [[u32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Point light attached to a scene object (explicit `light` or emissive glow).
#[derive(Clone, Debug)]
pub struct ScenePointLight {
    pub position: [f64; 3],
    pub color: [f32; 3],
    pub radius: f32,
}

/// Level `k >= 1` of an object's reduction pyramid.
struct ObjectLevel {
    bricks: FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>,
    uniform: FxHashMap<BrickKey, u8>,
    mixed: FxHashSet<BrickKey>,
    normals: FxHashMap<BrickKey, Option<Box<[u8; NORMAL_BYTES]>>>,
}

impl ObjectLevel {
    fn new() -> Self {
        Self {
            bricks: FxHashMap::default(),
            uniform: FxHashMap::default(),
            mixed: FxHashSet::default(),
            normals: FxHashMap::default(),
        }
    }
}

/// Per-object brick tree entry living inside the shared [`BrickTree`].
pub struct ObjectTreeEntry {
    pub id: String,
    pub volume: SparseVolume,
    pub dims: [i32; 3],
    pub position: [f64; 3],
    pub rotation: [f64; 4], // xyzw
    pub smooth_mode: i32,   // 1 all, 0 per-material, -1 none
    pub light: Option<ScenePointLight>,
    pub r_level: u8,
    levels: Vec<ObjectLevel>, // index 0 = level 1 .. index R-1 = level R
    level0_normals: FxHashMap<BrickKey, Option<Box<[u8; NORMAL_BYTES]>>>,
    pub root: usize,
    pub rg: u8,
    pub grid: [i32; 3],
    pub slots: Vec<i32>,
    pub slots_dirty: bool,
    pub occupied_lo: [f32; 3],
    pub occupied_hi: [f32; 3],
    last_eye: Option<[f64; 3]>,
}

impl ObjectTreeEntry {
    fn from_built(mut obj: BuiltObject, store: &mut BrickTree, palette: &Palette) -> Option<Self> {
        let vol = obj.materialize().clone();
        Self::from_volume(obj.id, vol, obj.position, obj.rotation, obj.smooth, store, palette)
    }

    pub fn from_volume(
        id: String,
        vol: SparseVolume,
        pos: [f64; 3],
        q: DQuat,
        smooth: Option<bool>,
        store: &mut BrickTree,
        palette: &Palette,
    ) -> Option<Self> {
        if vol.solid_count == 0 {
            return None;
        }
        let dims = [vol.dims.x, vol.dims.y, vol.dims.z];
        let max_dim = dims[0].max(dims[1]).max(dims[2]).max(1) as f64;
        let r_level = ((max_dim / 16.0).log2().ceil().max(0.0)) as u8;

        // Compute tight occupied bounds in local metres.
        let mut lo_v = [i32::MAX; 3];
        let mut hi_v = [i32::MIN; 3];
        for &key in vol.bricks.keys().chain(vol.uniform.keys()) {
            let [bx, by, bz] = key.coords();
            let c = [bx as i32 * 16, by as i32 * 16, bz as i32 * 16];
            for a in 0..3 {
                lo_v[a] = lo_v[a].min(c[a]);
                hi_v[a] = hi_v[a].max((c[a] + 16).min(dims[a]));
            }
        }
        if lo_v[0] > hi_v[0] {
            return None;
        }
        let occupied_lo = [lo_v[0] as f32 * 0.01, lo_v[1] as f32 * 0.01, lo_v[2] as f32 * 0.01];
        let occupied_hi = [hi_v[0] as f32 * 0.01, hi_v[1] as f32 * 0.01, hi_v[2] as f32 * 0.01];

        // Build bottom-up reduction pyramid levels 1..=r_level.
        let mut levels: Vec<ObjectLevel> = Vec::with_capacity(r_level as usize);
        let mut parent_keys: FxHashSet<BrickKey> = FxHashSet::default();
        for &key in vol.bricks.keys().chain(vol.uniform.keys()) {
            let [x, y, z] = key.coords();
            parent_keys.insert(BrickKey::new(x >> 1, y >> 1, z >> 1));
        }

        for k in 1..=r_level {
            let mut lvl = ObjectLevel::new();
            let thin = thin_at(k);
            let mut next_parents: FxHashSet<BrickKey> = FxHashSet::default();

            for &pkey in &parent_keys {
                let [px, py, pz] = pkey.coords();
                let mut any_mixed = false;
                let mut child_uniforms = [0u8; 8];
                let mut all_same_uniform = true;

                let kids_content: [NodeContent; 8] = std::array::from_fn(|o| {
                    let ck = BrickKey::new(2 * px + OCT[o][0], 2 * py + OCT[o][1], 2 * pz + OCT[o][2]);
                    if k == 1 {
                        if let Some(b) = vol.bricks.get(&ck) {
                            any_mixed = true;
                            all_same_uniform = false;
                            NodeContent::Detailed(b.cells.clone())
                        } else if let Some(&u) = vol.uniform.get(&ck) {
                            child_uniforms[o] = u;
                            if u != child_uniforms[0] {
                                all_same_uniform = false;
                            }
                            if u == 0 {
                                NodeContent::Empty
                            } else {
                                NodeContent::Uniform(u)
                            }
                        } else {
                            child_uniforms[o] = 0;
                            if child_uniforms[0] != 0 {
                                all_same_uniform = false;
                            }
                            NodeContent::Empty
                        }
                    } else {
                        let prev = &levels[(k - 2) as usize];
                        if prev.mixed.contains(&ck) {
                            any_mixed = true;
                        }
                        if let Some(b) = prev.bricks.get(&ck) {
                            any_mixed = true;
                            all_same_uniform = false;
                            NodeContent::Detailed(b.clone())
                        } else if let Some(&u) = prev.uniform.get(&ck) {
                            child_uniforms[o] = u;
                            if u != child_uniforms[0] {
                                all_same_uniform = false;
                            }
                            if u == 0 {
                                NodeContent::Empty
                            } else {
                                NodeContent::Uniform(u)
                            }
                        } else {
                            child_uniforms[o] = 0;
                            if child_uniforms[0] != 0 {
                                all_same_uniform = false;
                            }
                            NodeContent::Empty
                        }
                    }
                });

                let kids_ref: [NodeCellsRef<'_>; 8] = std::array::from_fn(|o| kids_content[o].as_ref());
                let reduced = reduce_children(&kids_ref, thin);
                let is_mixed = any_mixed || !all_same_uniform;

                match reduced {
                    NodeContent::Empty => {
                        if is_mixed {
                            lvl.uniform.insert(pkey, 0);
                            lvl.mixed.insert(pkey);
                        }
                    }
                    NodeContent::Uniform(m) => {
                        lvl.uniform.insert(pkey, m);
                        if is_mixed {
                            lvl.mixed.insert(pkey);
                        }
                    }
                    NodeContent::Detailed(cells) => {
                        lvl.bricks.insert(pkey, cells);
                        if is_mixed {
                            lvl.mixed.insert(pkey);
                        }
                    }
                }
                next_parents.insert(BrickKey::new(px >> 1, py >> 1, pz >> 1));
            }
            levels.push(lvl);
            parent_keys = next_parents;
        }

        // Smooth setting matching `planner.ts:smoothAll` (true = 1, false = -1, None = 1 by default).
        let smooth_mode = match smooth {
            Some(false) => -1,
            Some(true) | None => 1,
        };

        // Light from emissive material cells.
        let rot = [q.x, q.y, q.z, q.w];
        let light = detect_emissive_light(&vol, pos, q, palette);

        let mut entry = Self {
            id,
            volume: vol,
            dims,
            position: pos,
            rotation: rot,
            smooth_mode,
            light,
            r_level,
            levels,
            level0_normals: FxHashMap::default(),
            root: 0,
            rg: 0,
            grid: [1, 1, 1],
            slots: Vec::new(),
            slots_dirty: true,
            occupied_lo,
            occupied_hi,
            last_eye: None,
        };

        // Allocate root node in the shared BrickTree and assign its content.
        let root = store.alloc(1);
        store.level[root] = r_level as i32;
        store.parent[root] = -1;
        store.child[root] = 0;
        store.open[root] = 0;
        entry.root = root;
        entry.assign_node(store, root, r_level, BrickKey::new(0, 0, 0), palette);
        Some(entry)
    }

    fn is_exact(&self, k: u8, key: BrickKey) -> bool {
        if k == 0 {
            true
        } else {
            !self.levels[(k - 1) as usize].mixed.contains(&key)
        }
    }

    fn content_kind(&self, k: u8, key: BrickKey) -> Option<i32> {
        if k == 0 {
            if self.volume.bricks.contains_key(&key) {
                Some(-1)
            } else {
                self.volume.uniform.get(&key).map(|&m| m as i32)
            }
        } else {
            let lvl = &self.levels[(k - 1) as usize];
            if lvl.bricks.contains_key(&key) {
                Some(-1)
            } else {
                lvl.uniform.get(&key).map(|&m| m as i32)
            }
        }
    }

    fn cell_at(&self, k: u8, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        let bx = (x >> 4) as u32;
        let by = (y >> 4) as u32;
        let bz = (z >> 4) as u32;
        if bx >= 1024 || by >= 1024 || bz >= 1024 {
            return 0;
        }
        let key = BrickKey::new(bx, by, bz);
        let idx = ((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize;
        if k == 0 {
            if let Some(b) = self.volume.bricks.get(&key) {
                b.cells[idx]
            } else {
                self.volume.uniform.get(&key).copied().unwrap_or(0)
            }
        } else {
            let lvl = &self.levels[(k - 1) as usize];
            if let Some(b) = lvl.bricks.get(&key) {
                b[idx]
            } else {
                lvl.uniform.get(&key).copied().unwrap_or(0)
            }
        }
    }

    fn compute_brick_normals(&mut self, k: u8, key: BrickKey, palette: &Palette) -> Option<Box<[u8; NORMAL_BYTES]>> {
        if self.smooth_mode < 0 {
            return None;
        }
        if k == 0 {
            if let Some(cached) = self.level0_normals.get(&key) {
                return cached.clone();
            }
        } else if let Some(cached) = self.levels[(k - 1) as usize].normals.get(&key) {
            return cached.clone();
        }

        let cells = if k == 0 {
            self.volume.bricks.get(&key)?.cells.clone()
        } else {
            self.levels[(k - 1) as usize].bricks.get(&key)?.clone()
        };

        let smooth_all = self.smooth_mode > 0;
        let has_smooth = if smooth_all {
            cells.iter().any(|&m| m != 0)
        } else {
            cells
                .iter()
                .any(|&m| m != 0 && palette.material(m).is_some_and(|mat| mat.smooth == Some(true)))
        };
        if !has_smooth {
            if k == 0 {
                self.level0_normals.insert(key, None);
            } else {
                self.levels[(k - 1) as usize].normals.insert(key, None);
            }
            return None;
        }

        let [bx, by, bz] = key.coords();
        let ox = bx as i32 * 16;
        let oy = by as i32 * 16;
        let oz = bz as i32 * 16;
        let nrm = Box::new(brick_normals(
            &cells,
            |dx, dy, dz| self.cell_at(k, ox + dx, oy + dy, oz + dz) != 0,
            0xff,
            None,
            None,
            None,
        ));
        if k == 0 {
            self.level0_normals.insert(key, Some(nrm.clone()));
        } else {
            self.levels[(k - 1) as usize].normals.insert(key, Some(nrm.clone()));
        }
        Some(nrm)
    }

    fn assign_node(&mut self, store: &mut BrickTree, id: usize, k: u8, key: BrickKey, palette: &Palette) {
        let kind = self.content_kind(k, key).unwrap_or(0);
        store.kind[id] = kind;
        if kind >= 0 {
            store.bricks.remove(&id);
            store.normals.remove(&id);
        } else {
            let cells = if k == 0 {
                self.volume.bricks[&key].cells.clone()
            } else {
                self.levels[(k - 1) as usize].bricks[&key].clone()
            };
            store.bricks.insert(id, cells);
            if let Some(nrm) = self.compute_brick_normals(k, key, palette) {
                store.normals.insert(id, nrm);
            } else {
                store.normals.remove(&id);
            }
        }
        store.modified.insert(id);
        store.dirty.insert(id);
    }

    /// Select LOD nodes around `eye_local` (in object voxels) and populate/prune children in `store`.
    fn select(
        &mut self,
        store: &mut BrickTree,
        eye_local: [f64; 3],
        detail: f64,
        reach_voxels: f64,
        palette: &Palette,
    ) {
        let d_box = box_distance(eye_local, [0.0; 3], [self.dims[0] as f64, self.dims[1] as f64, self.dims[2] as f64]);
        if let Some(prev) = self.last_eye {
            let moved = ((eye_local[0] - prev[0]).powi(2)
                + (eye_local[1] - prev[1]).powi(2)
                + (eye_local[2] - prev[2]).powi(2))
            .sqrt();
            if moved <= (0.1 * d_box).max(16.0) {
                return;
            }
        }
        self.last_eye = Some(eye_local);

        let merge = 0.6;
        let mut stack: Vec<(usize, u8, u32, u32, u32)> = vec![(self.root, self.r_level, 0, 0, 0)];
        while let Some((id, k, bx, by, bz)) = stack.pop() {
            if k == 0 {
                continue;
            }
            let key = BrickKey::new(bx, by, bz);
            let cell = (1u64 << k) as f64;
            let size = 16.0 * cell;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let hi = [lo[0] + size, lo[1] + size, lo[2] + size];
            let d = (box_distance(eye_local, lo, hi) - reach_voxels).max(0.0);
            let exact = self.is_exact(k, key);
            let want = !exact && (detail <= 0.0 || cell > d * detail);
            let keep = !exact && (detail <= 0.0 || cell > d * detail * merge);

            if store.child[id] != 0 {
                if !keep {
                    store.prune(id);
                    if k > self.rg {
                        self.slots_dirty = true;
                    }
                    continue;
                }
            } else {
                if !want {
                    continue;
                }
                let first = store.alloc(8);
                store.child[id] = first as i32;
                store.dirty.insert(id);
                if k > self.rg {
                    self.slots_dirty = true;
                }
                for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                    let c = first + o;
                    store.level[c] = (k - 1) as i32;
                    store.parent[c] = id as i32;
                    store.child[c] = 0;
                    store.open[c] = 0;
                    let ck = BrickKey::new(2 * bx + ox, 2 * by + oy, 2 * bz + oz);
                    self.assign_node(store, c, k - 1, ck, palette);
                    store.landed.insert(c);
                }
            }
            let first = store.child[id] as usize;
            for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                stack.push((first + o, k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
            }
        }
    }

    /// Recompute `objectSlots` entry grid (`object-trees.ts:computeSlots` parity).
    fn compute_slots(&mut self, store: &BrickTree) {
        let cells_at = |k: u8| -> usize {
            let s = (16i32) << k;
            self.dims
                .iter()
                .map(|&n| ((n + s - 1) / s).max(1) as usize)
                .product()
        };
        let mut rg = 0u8;
        while rg < self.r_level && cells_at(rg) > MAX_ENTRY_SLOTS {
            rg += 1;
        }
        let size = 16i32 << rg;
        let g = [
            ((self.dims[0] + size - 1) / size).max(1),
            ((self.dims[1] + size - 1) / size).max(1),
            ((self.dims[2] + size - 1) / size).max(1),
        ];
        let mut out = vec![0i32; (g[0] * g[1] * g[2]) as usize];
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    let mut id = self.root;
                    let mut k = self.r_level;
                    while k > rg && store.child[id] != 0 && !store.hidden.contains(&id) {
                        let s = (k - 1 - rg) as i32;
                        id = store.child[id] as usize
                            + (((x >> s) & 1) + 2 * ((y >> s) & 1) + 4 * ((z >> s) & 1)) as usize;
                        k -= 1;
                    }
                    out[(x + g[0] * (y + g[1] * z)) as usize] = (id as i32) | ((k as i32) << 27);
                }
            }
        }
        self.rg = rg;
        self.grid = g;
        self.slots = out;
        self.slots_dirty = false;
    }
}

fn detect_emissive_light(
    vol: &SparseVolume,
    pos: [f64; 3],
    rot: DQuat,
    palette: &Palette,
) -> Option<ScenePointLight> {
    let mut sum_pos = DVec3::ZERO;
    let mut sum_col = [0.0f64; 3];
    let mut count = 0u64;

    for (&key, &m) in &vol.uniform {
        let l = palette.look(palette.look_of(m))?;
        let (em, intensity) = match (l.emission, l.intensity) {
            (Some(em), Some(i)) if i > 0.0 => (em, i),
            _ => continue,
        };
        let [bx, by, bz] = key.coords();
        let c = DVec3::new(bx as f64 * 16.0 + 8.0, by as f64 * 16.0 + 8.0, bz as f64 * 16.0 + 8.0);
        sum_pos += c * 4096.0;
        for a in 0..3 {
            sum_col[a] += em[a] * intensity * 4096.0;
        }
        count += 4096;
    }
    for (&key, brick) in &vol.bricks {
        let [bx, by, bz] = key.coords();
        for z in (0..16).step_by(2) {
            for y in (0..16).step_by(2) {
                for x in (0..16).step_by(2) {
                    let m = brick.cells[x + 16 * y + 256 * z];
                    if m == 0 {
                        continue;
                    }
                    let Some(l) = palette.look(palette.look_of(m)) else { continue };
                    let (Some(em), Some(intensity)) = (l.emission, l.intensity) else { continue };
                    if intensity <= 0.0 {
                        continue;
                    }
                    sum_pos += DVec3::new(
                        bx as f64 * 16.0 + x as f64 + 1.0,
                        by as f64 * 16.0 + y as f64 + 1.0,
                        bz as f64 * 16.0 + z as f64 + 1.0,
                    ) * 8.0;
                    for a in 0..3 {
                        sum_col[a] += em[a] * intensity * 8.0;
                    }
                    count += 8;
                }
            }
        }
    }
    if count == 0 {
        return None;
    }
    let local_m = (sum_pos / count as f64) * 0.01;
    let wp = DVec3::from_array(pos) + rot * local_m;
    let radius = (2.0 + 2.0 * ((count as f64) / 1000.0).cbrt()).min(16.0) as f32;
    Some(ScenePointLight {
        position: wp.to_array(),
        color: [
            (sum_col[0] / count as f64) as f32,
            (sum_col[1] / count as f64) as f32,
            (sum_col[2] / count as f64) as f32,
        ],
        radius,
    })
}

#[inline]
fn box_distance(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
    let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
    let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// GPU tables and BVH for all drawn voxel objects in a scene.
pub struct SceneObjectsGpu {
    pub entries: Vec<ObjectTreeEntry>,
    pub objects_tex: wgpu::Texture,
    pub hierarchy_tex: wgpu::Texture,
    pub slots_buf: wgpu::Buffer,
    slots_cap: usize,

    meta: Vec<f32>,
    bvh: Vec<f32>,
    bvh_bounds: Vec<f64>,
    bvh_index: Vec<usize>,
    slot_data: Vec<i32>,
    pub bvh_node_count: i32,
    pub version: u64,
}

impl SceneObjectsGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let objects_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-objects"),
            size: wgpu::Extent3d {
                width: META_TEXELS,
                height: MAX_OBJECTS as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hierarchy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tp-hierarchy"),
            size: wgpu::Extent3d {
                width: 2,
                height: (MAX_OBJECTS * 2) as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let slots_cap = 1024usize;
        let slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-object-slots"),
            size: (slots_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            entries: Vec::new(),
            objects_tex,
            hierarchy_tex,
            slots_buf,
            slots_cap,
            meta: vec![0.0; MAX_OBJECTS * (META_TEXELS as usize) * 4],
            bvh: vec![0.0; MAX_OBJECTS * 2 * 2 * 4],
            bvh_bounds: Vec::new(),
            bvh_index: Vec::new(),
            slot_data: vec![0; slots_cap],
            bvh_node_count: 0,
            version: 1,
        }
    }

    /// The objects taken out (the list cleared), for the caller to free where it likes: a large scene's (`ville`'s regional objects
    /// built whole) take tens of seconds to free.
    pub fn take(&mut self) -> Vec<ObjectTreeEntry> {
        let entries = std::mem::take(&mut self.entries);
        self.clear();
        entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bvh_node_count = 0;
        self.bvh_bounds.clear();
    }

    /// Compile `built` scene objects into brick trees inside `store`.
    pub fn load_built(
        &mut self,
        built: Vec<BuiltObject>,
        store: &mut BrickTree,
        palette: &Palette,
    ) {
        self.entries.clear();
        for obj in built.into_iter().take(MAX_OBJECTS - 1) {
            if let Some(entry) = ObjectTreeEntry::from_built(obj, store, palette) {
                self.entries.push(entry);
            }
        }
    }

    /// Update the world-space pose of an existing object entry without rebuilding its brick tree.
    pub fn sync_pose(&mut self, id: &str, position: [f64; 3], rotation: [f64; 4]) -> bool {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.position = position;
            e.rotation = rotation;
            return true;
        }
        false
    }

    /// Insert or replace a voxel object's brick tree from a live simulation [`SparseVolume`].
    pub fn upsert_volume(
        &mut self,
        id: String,
        vol: SparseVolume,
        position: [f64; 3],
        rotation: [f64; 4],
        smooth: Option<bool>,
        store: &mut BrickTree,
        palette: &Palette,
    ) -> bool {
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let entry_opt = ObjectTreeEntry::from_volume(id.clone(), vol, position, q, smooth, store, palette);
        if let Some(idx) = self.entries.iter().position(|e| e.id == id) {
            match entry_opt {
                Some(entry) => {
                    self.entries[idx] = entry;
                    true
                }
                None => {
                    self.entries.swap_remove(idx);
                    true
                }
            }
        } else if let Some(entry) = entry_opt {
            if self.entries.len() < MAX_OBJECTS - 1 {
                self.entries.push(entry);
                true
            } else {
                false
            }
        } else {
            false
        }
    }

    /// Remove a rendered object by ID.
    pub fn remove_by_id(&mut self, id: &str) -> bool {
        if let Some(idx) = self.entries.iter().position(|e| e.id == id) {
            self.entries.swap_remove(idx);
            true
        } else {
            false
        }
    }

    /// Collect point lights from all scene objects.
    pub fn collect_lights(&self) -> Vec<ScenePointLight> {
        self.entries
            .iter()
            .filter_map(|e| e.light.clone())
            .collect()
    }

    /// Update LOD selections, entry slots, object metadata texels 0..9, and flat BVH for `eye`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        store: &mut BrickTree,
        eye: [f64; 3],
        detail: f64,
        detail_reach_voxels: f64,
        palette: &Palette,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let n = self.entries.len();
        if n == 0 {
            self.bvh_node_count = 0;
            return;
        }

        // 1. Update object LOD selection & entry slots.
        let mut total_slots = 0usize;
        let mut slot_offsets = vec![0usize; n];
        let mut any_slots_dirty = false;
        let eye_v = DVec3::from_array(eye);

        for (i, e) in self.entries.iter_mut().enumerate() {
            let q = DQuat::from_xyzw(e.rotation[0], e.rotation[1], e.rotation[2], e.rotation[3]);
            let local_eye = (q.inverse() * (eye_v - DVec3::from_array(e.position))) * 100.0;
            e.select(store, local_eye.to_array(), detail, detail_reach_voxels, palette);
            if e.slots_dirty || e.slots.is_empty() {
                e.compute_slots(store);
                any_slots_dirty = true;
            }
            slot_offsets[i] = total_slots;
            total_slots += e.slots.len();
        }

        if any_slots_dirty || total_slots > self.slots_cap {
            if total_slots > self.slots_cap {
                self.slots_cap = total_slots.next_power_of_two().max(1024);
                self.slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tp-object-slots"),
                    size: (self.slots_cap * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.version += 1;
            }
            if self.slot_data.len() < total_slots {
                self.slot_data.resize(total_slots, 0);
            }
            for (i, e) in self.entries.iter().enumerate() {
                let off = slot_offsets[i];
                self.slot_data[off..off + e.slots.len()].copy_from_slice(&e.slots);
            }
            if total_slots > 0 {
                queue.write_buffer(
                    &self.slots_buf,
                    0,
                    bytemuck::cast_slice(&self.slot_data[..total_slots]),
                );
            }
        }

        // 2. Write object metadata texels 0..9 and world bounding boxes.
        self.bvh_bounds.resize(n * 6, 0.0);
        for (i, e) in self.entries.iter().enumerate() {
            let [x, y, z, w] = e.rotation;
            let r00 = 1.0 - 2.0 * (y * y + z * z);
            let r01 = 2.0 * (x * y - z * w);
            let r02 = 2.0 * (x * z + y * w);
            let r10 = 2.0 * (x * y + z * w);
            let r11 = 1.0 - 2.0 * (x * x + z * z);
            let r12 = 2.0 * (y * z - x * w);
            let r20 = 2.0 * (x * z - y * w);
            let r21 = 2.0 * (y * z + x * w);
            let r22 = 1.0 - 2.0 * (x * x + y * y);

            let lo = e.occupied_lo;
            let hi = e.occupied_hi;
            let cx = 0.5 * (lo[0] + hi[0]) as f64;
            let cy = 0.5 * (lo[1] + hi[1]) as f64;
            let cz = 0.5 * (lo[2] + hi[2]) as f64;
            let hx = 0.5 * (hi[0] - lo[0]) as f64;
            let hy = 0.5 * (hi[1] - lo[1]) as f64;
            let hz = 0.5 * (hi[2] - lo[2]) as f64;

            let wx = e.position[0] + r00 * cx + r01 * cy + r02 * cz;
            let wy = e.position[1] + r10 * cx + r11 * cy + r12 * cz;
            let wz = e.position[2] + r20 * cx + r21 * cy + r22 * cz;
            let ex = r00.abs() * hx + r01.abs() * hy + r02.abs() * hz;
            let ey = r10.abs() * hx + r11.abs() * hy + r12.abs() * hz;
            let ez = r20.abs() * hx + r21.abs() * hy + r22.abs() * hz;

            let j = i * 6;
            self.bvh_bounds[j] = wx - ex;
            self.bvh_bounds[j + 1] = wy - ey;
            self.bvh_bounds[j + 2] = wz - ez;
            self.bvh_bounds[j + 3] = wx + ex;
            self.bvh_bounds[j + 4] = wy + ey;
            self.bvh_bounds[j + 5] = wz + ez;

            let q = DQuat::from_xyzw(x, y, z, w);
            let local_eye = (q.inverse() * (eye_v - DVec3::from_array(e.position))) * 100.0;
            let b0 = local_eye.x.floor();
            let b1 = local_eye.y.floor();
            let b2 = local_eye.z.floor();

            let b = i * (META_TEXELS as usize) * 4;
            // Texel 0: grid.xyz, Rg
            self.meta[b] = e.grid[0] as f32;
            self.meta[b + 1] = e.grid[1] as f32;
            self.meta[b + 2] = e.grid[2] as f32;
            self.meta[b + 3] = e.rg as f32;
            // Texel 1: dims.xyz, recolor slot offset (0 = none)
            self.meta[b + 4] = e.dims[0] as f32;
            self.meta[b + 5] = e.dims[1] as f32;
            self.meta[b + 6] = e.dims[2] as f32;
            self.meta[b + 7] = 0.0;
            // Texel 2: rotation quaternion xyzw
            self.meta[b + 8] = x as f32;
            self.meta[b + 9] = y as f32;
            self.meta[b + 10] = z as f32;
            self.meta[b + 11] = w as f32;
            // Texel 3: renderOffset.xyz, stress/moving (0 = static/resting)
            self.meta[b + 12] = 0.0;
            self.meta[b + 13] = 0.0;
            self.meta[b + 14] = 0.0;
            self.meta[b + 15] = 0.0;
            // Texel 4: eye voxel integer part, root node id
            self.meta[b + 16] = b0 as f32;
            self.meta[b + 17] = b1 as f32;
            self.meta[b + 18] = b2 as f32;
            self.meta[b + 19] = e.root as f32;
            // Texel 5: occupied lo (m), R level
            self.meta[b + 20] = lo[0];
            self.meta[b + 21] = lo[1];
            self.meta[b + 22] = lo[2];
            self.meta[b + 23] = e.r_level as f32;
            // Texel 6: occupied hi (m), entry slot offset
            self.meta[b + 24] = hi[0];
            self.meta[b + 25] = hi[1];
            self.meta[b + 26] = hi[2];
            self.meta[b + 27] = slot_offsets[i] as f32;
            // Texel 7: eye fraction, smooth mode (1 all, 0 per-matter, -1 none)
            self.meta[b + 28] = (local_eye.x - b0) as f32;
            self.meta[b + 29] = (local_eye.y - b1) as f32;
            self.meta[b + 30] = (local_eye.z - b2) as f32;
            self.meta[b + 31] = e.smooth_mode as f32;
            // Texels 8..9: motion delta (static = 0)
            for k in 32..40 {
                self.meta[b + k] = 0.0;
            }
        }

        // Upload metadata rows `0..n`.
        let meta_stride = META_TEXELS * 16;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.objects_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.meta[..n * (META_TEXELS as usize) * 4]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(meta_stride),
                rows_per_image: Some(n as u32),
            },
            wgpu::Extent3d {
                width: META_TEXELS,
                height: n as u32,
                depth_or_array_layers: 1,
            },
        );

        // 3. Build flat median-split BVH (`hierarchy` width 2 × cursor rows).
        self.bvh_index.clear();
        self.bvh_index.extend(0..n);
        let mut cursor = 0usize;
        build_bvh_rec(
            0,
            n,
            &self.bvh_bounds,
            &mut self.bvh_index,
            &mut self.bvh,
            &mut cursor,
        );
        self.bvh_node_count = cursor as i32;
        if cursor > 0 {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.hierarchy_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&self.bvh[..cursor * 8]),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(32), // 2 texels × 16 B
                    rows_per_image: Some(cursor as u32),
                },
                wgpu::Extent3d {
                    width: 2,
                    height: cursor as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Compute nearest object box distance per `8×8` screen tile (`renderer.ts:objectTilesOf`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_object_tiles(
        &self,
        eye: [f64; 3],
        forward: [f64; 3],
        right: [f64; 3],
        up: [f64; 3],
        fov: f64,
        jitter: [f64; 2],
        width: u32,
        height: u32,
        out: &mut [f32],
    ) {
        out.fill(1e30);
        let n = self.entries.len();
        if n == 0 || self.bvh_node_count == 0 {
            return;
        }
        let across = width.div_ceil(8) as i32;
        let down = height.div_ceil(8) as i32;
        let w = width as f64;
        let h = height as f64;
        let kx = (0.5 * w) / (fov * (w / h));
        let ky = (0.5 * h) / fov;
        const NEAR: f64 = 1e-3;

        for i in 0..n {
            let j = i * 6;
            let bx = &self.bvh_bounds[j..j + 6];
            if eye[0] > bx[0] - 0.02
                && eye[0] < bx[3] + 0.02
                && eye[1] > bx[1] - 0.02
                && eye[1] < bx[4] + 0.02
                && eye[2] > bx[2] - 0.02
                && eye[2] < bx[5] + 0.02
            {
                out.fill(0.0);
                return;
            }
            let ax = (bx[0] - eye[0]).max(0.0).max(eye[0] - bx[3]);
            let ay = (bx[1] - eye[1]).max(0.0).max(eye[1] - bx[4]);
            let az = (bx[2] - eye[2]).max(0.0).max(eye[2] - bx[5]);
            let near = ((ax * ax + ay * ay + az * az).sqrt() - 1e-3).max(0.0) as f32;

            let mut corners = [[0.0f64; 3]; 8];
            let mut x0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y0 = f64::INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            for k in 0..8 {
                let px = bx[if k & 1 != 0 { 3 } else { 0 }] - eye[0];
                let py = bx[1 + if k & 2 != 0 { 3 } else { 0 }] - eye[1];
                let pz = bx[2 + if k & 4 != 0 { 3 } else { 0 }] - eye[2];
                let cw = px * forward[0] + py * forward[1] + pz * forward[2];
                let cu = px * right[0] + py * right[1] + pz * right[2];
                let cv = px * up[0] + py * up[1] + pz * up[2];
                corners[k] = [cu, cv, cw];
                if cw >= NEAR {
                    let sx = 0.5 * w + (kx * cu) / cw - jitter[0];
                    let sy = 0.5 * h - (ky * cv) / cw - jitter[1];
                    x0 = x0.min(sx);
                    x1 = x1.max(sx);
                    y0 = y0.min(sy);
                    y1 = y1.max(sy);
                }
            }
            for k in 0..8 {
                for bit in [1usize, 2, 4] {
                    let m = k | bit;
                    if m == k {
                        continue;
                    }
                    let wa = corners[k][2];
                    let wb = corners[m][2];
                    if (wa >= NEAR) == (wb >= NEAR) {
                        continue;
                    }
                    let t = (NEAR - wa) / (wb - wa);
                    let cu = corners[k][0] + t * (corners[m][0] - corners[k][0]);
                    let cv = corners[k][1] + t * (corners[m][1] - corners[k][1]);
                    let sx = 0.5 * w + (kx * cu) / NEAR - jitter[0];
                    let sy = 0.5 * h - (ky * cv) / NEAR - jitter[1];
                    x0 = x0.min(sx);
                    x1 = x1.max(sx);
                    y0 = y0.min(sy);
                    y1 = y1.max(sy);
                }
            }
            if x1 < x0 {
                continue;
            }
            let tx0 = (((x0 - 2.0) / 8.0).floor() as i32).max(0);
            let tx1 = (((x1 + 2.0) / 8.0).floor() as i32).min(across - 1);
            let ty0 = (((y0 - 2.0) / 8.0).floor() as i32).max(0);
            let ty1 = (((y1 + 2.0) / 8.0).floor() as i32).min(down - 1);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let tile = (tx + ty * across) as usize;
                    if near < out[tile] {
                        out[tile] = near;
                    }
                }
            }
        }
    }
}

fn build_bvh_rec(
    s: usize,
    t: usize,
    bounds: &[f64],
    idx: &mut [usize],
    bvh: &mut [f32],
    cursor: &mut usize,
) {
    let node = *cursor;
    *cursor += 1;
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut z0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut z1 = f64::NEG_INFINITY;
    for &i in &idx[s..t] {
        let j = i * 6;
        x0 = x0.min(bounds[j]);
        y0 = y0.min(bounds[j + 1]);
        z0 = z0.min(bounds[j + 2]);
        x1 = x1.max(bounds[j + 3]);
        y1 = y1.max(bounds[j + 4]);
        z1 = z1.max(bounds[j + 5]);
    }
    if t - s > 1 {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let dz = z1 - z0;
        let axis = if dx >= dy && dx >= dz {
            0
        } else if dy >= dz {
            1
        } else {
            2
        };
        idx[s..t].sort_by(|&a, &c| {
            let ca = bounds[a * 6 + axis] + bounds[a * 6 + 3 + axis];
            let cc = bounds[c * 6 + axis] + bounds[c * 6 + 3 + axis];
            ca.total_cmp(&cc)
        });
        let mid = s + ((t - s) >> 1);
        build_bvh_rec(s, mid, bounds, idx, bvh, cursor);
        build_bvh_rec(mid, t, bounds, idx, bvh, cursor);
    }
    let o = node * 8;
    bvh[o] = x0 as f32;
    bvh[o + 1] = y0 as f32;
    bvh[o + 2] = z0 as f32;
    bvh[o + 3] = *cursor as f32;
    bvh[o + 4] = x1 as f32;
    bvh[o + 5] = y1 as f32;
    bvh[o + 6] = z1 as f32;
    bvh[o + 7] = if t - s == 1 { idx[s] as f32 } else { -1.0 };
}
