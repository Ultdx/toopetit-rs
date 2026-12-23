//! Scene objects as brick trees (`object-trees.ts` & `planner.ts` BVH/meta parity).
//!
//! Compiles each [`BuiltObject`] from `tp-scene` into a bottom-up reduction pyramid inside the
//! shared [`BrickTree`], computes smooth octahedral brick normals, packs `objectSlots`
//! (`id | (level << 27)`), builds the flat BVH (`hierarchy`), populates the `10 × MAX_OBJECTS`
//! `Rgba32Float` object metadata texture, and computes per-`8×8`-tile nearest object distances for
//! `view_tile_compute.wgsl`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::{DQuat, DVec3, IVec3};
use tp_scene::BuiltObject;
use tp_voxel::{
    BRICK_CELLS, BrickKey, BrickTree, NORMAL_BYTES, NodeCellsRef, NodeContent, OwnLook, Palette,
    SparseVolume, VoxelGenerator, brick_normals, decode_brick_rle, encode_brick_vec, reduce_children, thin_at,
};

use crate::own::{OwnTables, RegionLayout, own_tables, write_region_map};
use crate::regional_trees::{
    ASKED, EVICT_KNOWN, RegionalEntry, SamplerPool, content_of, octant_holds, reduce, sample, uniform_of_cells, with_design,
    with_octants,
};

pub const MAX_OBJECTS: usize = 2048;
pub const TREE_ID: i32 = (MAX_OBJECTS - 1) as i32;
pub const META_TEXELS: u32 = 10;
const MAX_ENTRY_SLOTS: usize = 4096;

// Background scenery shares the atlas with volumes attached at runtime.
// Leave room for their roots, fine bricks and edits, even in scenes without
// a terrain tree. A page is the worst case for a single brick.
const LOCAL_RESERVE: usize = 1024;

fn scenery_room(rows: usize, pages: usize, pending: usize) -> usize {
    rows.min(pages).saturating_sub(pending).saturating_sub(LOCAL_RESERVE)
}

/// Rigid reprojection for the TAA pass. Keep the last *drawn* pose on the entry
/// itself, independent of slot packing, simulation rate and name reuse.
#[derive(Clone, Copy, Default)]
struct DrawnPose(Option<(DVec3, DQuat)>);

impl DrawnPose {
    /// Texels 8 and 9 convert a hit relative to the current eye into a point
    /// relative to the last eye. The fraction in 9.w belongs to the shadow passes.
    fn write(&mut self, row: &mut [f32], at: DVec3, rotation: DQuat, eye: DVec3, last_eye: Option<DVec3>) {
        row[13] = 0.0;
        row[32..39].fill(0.0);
        let previous = self.0.replace((at, rotation));
        let (Some((before, orientation)), Some(last_eye)) = (previous, last_eye) else { return };
        // A camera move alone uses the ordinary history path. In particular,
        // opposite quaternion signs describe the very same pose.
        if before == at && (orientation == rotation || orientation == -rotation) {
            return;
        }
        let delta = (orientation * rotation.conjugate()).normalize();
        if (before - at).length_squared() < 1e-12 && delta.xyz().length_squared() < 1e-14 {
            return;
        }
        // Subtract in f64 before converting to the eye-relative shader space.
        let shift = (before - last_eye) - delta * (at - eye);
        row[13] = 1.0;
        row[32..36].copy_from_slice(&delta.as_quat().to_array());
        row[36..39].copy_from_slice(&shift.as_vec3().to_array());
        row[39] += 1.0;
    }
}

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
    /// The light of its glowing cells, found when it was built: its position in the object's own metres, from its corner
    /// ([`SceneObjectsGpu::lights_now`] puts it where the object is).
    pub light: Option<ScenePointLight>,
    pub r_level: u8,
    levels: Vec<ObjectLevel>, // index 0 = level 1 .. index R-1 = level R
    level0_normals: FxHashMap<BrickKey, Option<Box<[u8; NORMAL_BYTES]>>>,
    /// While a selection walks (`select_until`): the nodes it gave detailed bricks whose normals are not made yet, made on all threads
    /// when it ends (one by one, a regional building's refinement after its load went at 40 bricks in a frame's 4 ms).
    deferred: Option<Vec<(usize, u8, BrickKey)>>,
    pub root: usize,
    pub rg: u8,
    pub grid: [i32; 3],
    pub slots: Vec<i32>,
    pub slots_dirty: bool,
    /// Set when `compute_slots` stopped early at a parent node temporarily in `store.hidden` so
    /// the next frame re-checks whether fine child rows have arrived.
    slots_had_hidden: bool,
    pub occupied_lo: [f32; 3],
    pub occupied_hi: [f32; 3],
    last_eye: Option<[f64; 3]>,
    last_band: u8,
    awaiting_room: bool,
    drawn_pose: DrawnPose,
    /// Its edits so far (`edit_bricks`).
    pub revision: u64,
    /// The entry of its crown, drawn in fronds near the eye: none of it in its bricks of 1 and 2 cm (`RenderOptions::near_crowns`).
    crown: Option<u8>,
    /// Dedicated alias entry used at coarse levels (`k >= 2`) so renderer crown flags never affect non-fronded bushes/ferns.
    crown_alias: Option<u8>,
    /// Not drawn yet: a scattered object whose own tree is not whole for the eye, the terrain's tree still showing it.
    pub(crate) hidden: bool,
    /// The scattered object whose place it takes, itself changed or a piece of it, while the terrain's tree still shows that one; and since when it waits
    /// for it ([`SwapWaits::place_s`] at most).
    in_place_of: Option<(String, Instant)>,
    /// A regional object's (`regional_trees.rs`): its nodes sampled where wanted, no pyramid built up front.
    pub regional: Option<Box<RegionalEntry>>,
    /// Its model's own palette, by rank (`own.rs`): its cells are that palette's (`tp_voxel::painted`).
    own: Option<usize>,
}

impl ObjectTreeEntry {
    /// Whether the image shows it: not while its tree is made, nor while what it takes the place of is still there.
    pub fn drawn(&self) -> bool {
        !self.hidden && self.in_place_of.is_none()
    }

    /// The tree of scene object `obj` made ready but for its root (on any thread): a regional object's root node sampled, another's
    /// pyramid built from its volume.
    fn prepare_built(mut obj: BuiltObject, serial: u64, palette: &Palette) -> Option<Self> {
        if obj.regional {
            let deltas = std::mem::take(&mut obj.deltas);
            let mut e = Self::prepare_regional(obj.id, obj.generator, obj.dims, obj.position, obj.rotation, obj.smooth, serial)?;
            // (its document's overrides: their bricks drawn as edited ones once its root is made, `create`'s `markEdited(rv.pending)`)
            if !deltas.is_empty() {
                let r = e.regional.as_deref_mut().unwrap();
                let mut by: FxHashMap<BrickKey, Vec<(i32, i32, i32, u8)>> = FxHashMap::default();
                for d in deltas {
                    by.entry(BrickKey::from_voxel(d.0, d.1, d.2)).or_default().push(d);
                }
                let dims = IVec3::from_array(e.dims);
                for (key, list) in by {
                    let mut cells = match tp_voxel::regional_brick(r.generator.as_ref(), dims, key, true) {
                        tp_voxel::RegionalBrick::Cells(c) => c,
                        _ => Box::new([0u8; BRICK_CELLS]),
                    };
                    for (x, y, z, m) in list {
                        cells[((x & 15) + 16 * (y & 15) + 256 * (z & 15)) as usize] = m;
                    }
                    r.overrides.push((key, crate::regional_trees::uniform_of_cells(cells)));
                }
            }
            return Some(e);
        }
        obj.materialize();
        let vol = obj.volume.take().unwrap();
        Self::prepare(obj.id, vol, obj.position, obj.rotation, obj.smooth, palette)
    }

    /// A regional object's tree (`ObjectTrees.create` for a regional volume): its root sampled from its document, nothing else.
    pub fn prepare_regional(
        id: String,
        generator: Arc<dyn VoxelGenerator + Send + Sync>,
        dims: [i32; 3],
        pos: [f64; 3],
        q: DQuat,
        smooth: Option<bool>,
        serial: u64,
    ) -> Option<Self> {
        let max_dim = dims[0].max(dims[1]).max(dims[2]).max(1) as f64;
        let r_level = ((max_dim / 16.0).log2().ceil().max(0.0)) as u8;
        let mut regional = Box::new(RegionalEntry::new(generator, serial, r_level));
        let root = sample(regional.generator.as_ref(), IVec3::from_array(dims), r_level, BrickKey::new(0, 0, 0));
        let mut volume = SparseVolume::new(IVec3::from_array(dims));
        let mut levels: Vec<ObjectLevel> = (0..r_level).map(|_| ObjectLevel::new()).collect();
        regional.known[r_level as usize].insert(BrickKey::new(0, 0, 0));
        // (nothing in its design, a player's construction: an empty root, its matter drawn from its edited bricks as they come)
        let (content, mixed) = content_of(root).unwrap_or((NodeContent::Empty, false));
        place_content(&mut volume, &mut levels, r_level, BrickKey::new(0, 0, 0), content, mixed);
        let smooth_mode = match smooth {
            Some(false) => -1,
            Some(true) | None => 1,
        };
        Some(Self {
            id,
            volume,
            dims,
            position: pos,
            rotation: [q.x, q.y, q.z, q.w],
            smooth_mode,
            light: None,
            r_level,
            levels,
            level0_normals: FxHashMap::default(),
            deferred: None,
            root: 0,
            rg: 0,
            grid: [1, 1, 1],
            slots: Vec::new(),
            slots_dirty: true,
            slots_had_hidden: false,
            occupied_lo: [0.0; 3],
            occupied_hi: [dims[0] as f32 * 0.01, dims[1] as f32 * 0.01, dims[2] as f32 * 0.01],
            last_eye: None,
            last_band: 0,
            awaiting_room: false,
            drawn_pose: DrawnPose::default(),
            revision: 0,
            crown: None,
            crown_alias: None,
            hidden: false,
            in_place_of: None,
            regional: Some(regional),
            own: None,
        })
    }

    /// Its root node made in `store` (`makeRoot`).
    fn install(&mut self, store: &mut BrickTree, palette: &Palette) {
        let root = store.alloc(1);
        store.level[root] = self.r_level as i32;
        store.parent[root] = -1;
        store.child[root] = 0;
        store.open[root] = 0;
        self.root = root;
        self.assign_node(store, root, self.r_level, BrickKey::new(0, 0, 0), palette);
    }

    /// The light of its glowing cells where it is now (none when nothing in it glows).
    pub fn light_now(&self) -> Option<ScenePointLight> {
        let l = self.light.as_ref()?;
        let [x, y, z, w] = self.rotation;
        let at = DVec3::from_array(self.position) + DQuat::from_xyzw(x, y, z, w) * DVec3::from_array(l.position);
        Some(ScenePointLight { position: at.to_array(), ..l.clone() })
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
        let mut entry = Self::prepare(id, vol, pos, q, smooth, palette)?;
        entry.install(store, palette);
        Some(entry)
    }

    /// The tree of volume `vol` made but for its root: its pyramid built bottom up (pure: on any thread).
    fn prepare(
        id: String,
        vol: SparseVolume,
        pos: [f64; 3],
        q: DQuat,
        smooth: Option<bool>,
        palette: &Palette,
    ) -> Option<Self> {
        if vol.solid_count == 0 {
            return None;
        }
        // (a model with a palette of its own: its colours in its cells)
        let (own, vol) = match tp_voxel::painted(&vol, palette) {
            Some((rank, v)) => (Some(rank), v),
            None => (None, vol),
        };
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
        let light = detect_emissive_light(&vol, palette, own);

        Some(Self {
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
            deferred: None,
            root: 0,
            rg: 0,
            grid: [1, 1, 1],
            slots: Vec::new(),
            slots_dirty: true,
            slots_had_hidden: false,
            occupied_lo,
            occupied_hi,
            last_eye: None,
            last_band: 0,
            awaiting_room: false,
            drawn_pose: DrawnPose::default(),
            revision: 0,
            crown: None,
            crown_alias: None,
            hidden: false,
            in_place_of: None,
            regional: None,
            own,
        })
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
        if let Some(cached) = self.normals_kept(k).get(&key) {
            return cached.clone();
        }
        let made = self.brick_normals_of(k, key, palette)?;
        self.normals_kept(k).insert(key, made.clone());
        made
    }

    /// The normals kept of level `k`'s bricks (`None`: a brick without any).
    fn normals_kept(&mut self, k: u8) -> &mut FxHashMap<BrickKey, Option<Box<[u8; NORMAL_BYTES]>>> {
        if k == 0 { &mut self.level0_normals } else { &mut self.levels[(k - 1) as usize].normals }
    }

    /// Every brick's normals from level `finest` up, on all threads (a tree's: 5,000 bricks, half a second on one).
    fn make_normals(&mut self, finest: u8, palette: &Palette) {
        use rayon::prelude::*;
        if self.smooth_mode < 0 || self.regional.is_some() {
            return;
        }
        for k in finest..=self.r_level {
            let keys: Vec<BrickKey> =
                if k == 0 { self.volume.bricks.keys().copied().collect() } else { self.levels[(k - 1) as usize].bricks.keys().copied().collect() };
            let made: Vec<_> = keys.into_par_iter().filter_map(|key| Some((key, self.brick_normals_of(k, key, palette)?))).collect();
            self.normals_kept(k).extend(made);
        }
    }

    /// The normals of the detailed nodes a selection from `eye_local` makes (`select_until`'s walk, its children wanted), those not kept
    /// yet made on all threads: the selection then finds them kept. A scene's first selection assigned them one by one on the render
    /// thread (`test-castle`'s 2.9 s, B2).
    fn make_wanted_normals(&mut self, eye_local: [f64; 3], detail: f64, reach_voxels: f64, palette: &Palette) {
        use rayon::prelude::*;
        if self.smooth_mode < 0 || self.regional.is_some() {
            return;
        }
        let mut wanted: Vec<(u8, BrickKey)> = Vec::new();
        let mut stack = vec![(self.r_level, 0u32, 0u32, 0u32)];
        while let Some((k, bx, by, bz)) = stack.pop() {
            let key = BrickKey::new(bx, by, bz);
            let kept = if k == 0 { &self.level0_normals } else { &self.levels[(k - 1) as usize].normals };
            if self.content_kind(k, key) == Some(-1) && !kept.contains_key(&key) {
                wanted.push((k, key));
            }
            if k == 0 {
                continue;
            }
            let cell = (1u64 << k) as f64;
            let size = 16.0 * cell;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let hi = [lo[0] + size, lo[1] + size, lo[2] + size];
            let d = (box_distance(eye_local, lo, hi) - reach_voxels).max(0.0);
            if self.is_exact(k, key) || !(detail <= 0.0 || cell > d * detail) {
                continue;
            }
            for &[ox, oy, oz] in OCT.iter() {
                stack.push((k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
            }
        }
        let made: Vec<_> = wanted.into_par_iter().filter_map(|(k, key)| Some((k, key, self.brick_normals_of(k, key, palette)?))).collect();
        for (k, key, n) in made {
            self.normals_kept(k).insert(key, n);
        }
    }

    /// The normals of brick `(k, key)` from its cells and those around it (`Some(None)`: no smooth matter), `None` when it has no cells.
    #[allow(clippy::type_complexity)]
    fn brick_normals_of(&self, k: u8, key: BrickKey, palette: &Palette) -> Option<Option<Box<[u8; NORMAL_BYTES]>>> {
        let cells = self.cells_shown(k, key)?;
        let cells = &*cells;
        let smooth_all = self.smooth_mode > 0;
        let has_smooth = if smooth_all {
            cells.iter().any(|&m| m != 0)
        } else {
            cells
                .iter()
                .any(|&m| m != 0 && palette.material(m).is_some_and(|mat| mat.smooth == Some(true)))
        };
        if !has_smooth {
            return Some(None);
        }

        let [bx, by, bz] = key.coords();
        let ox = bx as i32 * 16;
        let oy = by as i32 * 16;
        let oz = bz as i32 * 16;
        // (a regional object's neighbour not sampled yet: the brick's own border cell, never air: no seam along its bricks)
        let unknown = |x: i32, y: i32, z: i32| {
            self.regional.as_deref().is_some_and(|r| {
                x < 0 || y < 0 || z < 0 || !r.has(k, BrickKey::new((x >> 4) as u32, (y >> 4) as u32, (z >> 4) as u32))
            })
        };
        let nrm = Box::new(brick_normals(
            cells,
            |dx, dy, dz| {
                let (x, y, z) = (ox + dx, oy + dy, oz + dz);
                if (0..16).contains(&dx) && (0..16).contains(&dy) && (0..16).contains(&dz) || !unknown(x, y, z) {
                    return self.shown(k, self.cell_at(k, x, y, z)) != 0;
                }
                cells[(dx.clamp(0, 15) + 16 * dy.clamp(0, 15) + 256 * dz.clamp(0, 15)) as usize] != 0
            },
            0xff,
            None,
            None,
            None,
        ));
        Some(Some(nrm))
    }

    /// Entry `m` as level `k` draws it: a crown drawn in fronds is in none of the bricks of 1 and 2 cm,
    /// and uses its dedicated crown alias entry at coarse levels (`k >= 2`).
    fn shown(&self, k: u8, m: u8) -> u8 {
        if self.crown == Some(m) {
            if k <= 1 { 0 } else { self.crown_alias.unwrap_or(m) }
        } else {
            m
        }
    }

    /// The cells of brick `(k, key)` as they are drawn.
    fn cells_shown(&self, k: u8, key: BrickKey) -> Option<Cow<'_, Box<[u8; BRICK_CELLS]>>> {
        let cells = if k == 0 { &self.volume.bricks.get(&key)?.cells } else { self.levels[(k - 1) as usize].bricks.get(&key)? };
        if self.crown.is_none() || (k > 1 && self.crown_alias.is_none()) {
            return Some(Cow::Borrowed(cells));
        }
        let mut out = cells.clone();
        out.iter_mut().for_each(|m| *m = self.shown(k, *m));
        Some(Cow::Owned(out))
    }

    fn assign_node(&mut self, store: &mut BrickTree, id: usize, k: u8, key: BrickKey, palette: &Palette) {
        // (a regional brick given back while its node is still drawn (kept by the selection past the bricks' reach, a neighbour of an
        // edit drawn again): sampled again, or brought back edited, before it is read; never drawn as air)
        if k == 0 && self.regional.is_some() {
            self.regional_content(0, key);
        }
        // (a regional brick given back edited, and those around it its normals read: brought back first)
        if k == 0 && self.regional.as_deref().is_some_and(|r| !r.stored.is_empty()) {
            let [x, y, z] = key.coords();
            for n in 0..27u32 {
                let (nx, ny, nz) = ((x + n % 3).wrapping_sub(1), (y + (n / 3) % 3).wrapping_sub(1), (z + n / 9).wrapping_sub(1));
                if nx < 1024 && ny < 1024 && nz < 1024 {
                    self.regional_restore(BrickKey::new(nx, ny, nz));
                }
            }
        }
        let mut kind = self.content_kind(k, key).unwrap_or(0);
        if kind > 0 {
            kind = self.shown(k, kind as u8) as i32;
        }
        store.kind[id] = kind;
        // (`put_cells`: those packed since they were sent go with the cells they were made of. Left there, they were sent again in place of
        // the new ones: a hole dug in an object seen for a while showed its rock as it was)
        if kind >= 0 {
            store.put_cells(id, None);
            store.normals.remove(&id);
        } else {
            let cells = self.cells_shown(k, key).expect("a detailed brick has cells").into_owned();
            store.put_cells(id, Some(cells));
            // (a selection's walk: its normals made with the others it gives at its end, on all threads)
            if self.deferred.is_some() && self.smooth_mode >= 0 && !self.normals_kept(k).contains_key(&key) {
                store.normals.remove(&id);
                self.deferred.as_mut().unwrap().push((id, k, key));
            } else if let Some(nrm) = self.compute_brick_normals(k, key, palette) {
                store.normals.insert(id, nrm);
            } else {
                store.normals.remove(&id);
            }
        }
        store.modified.insert(id);
        store.dirty.insert(id);
    }

    /// Select LOD nodes around `eye_local` (in object voxels) and populate/prune children in `store`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn select(
        &mut self,
        store: &mut BrickTree,
        eye_local: [f64; 3],
        detail: f64,
        reach_voxels: f64,
        palette: &Palette,
        pool: Option<&SamplerPool>,
    ) {
        self.select_until(store, eye_local, detail, reach_voxels, palette, pool, None, &mut usize::MAX.clone(), &mut usize::MAX.clone());
    }

    /// Select LOD nodes around `eye_local` (in object voxels) and populate/prune children in `store`; children are added
    /// until `until`, the rest at a later call. Returns whether the tree is whole for this eye.
    #[allow(clippy::too_many_arguments)]
    fn select_until(
        &mut self,
        store: &mut BrickTree,
        eye_local: [f64; 3],
        detail: f64,
        reach_voxels: f64,
        palette: &Palette,
        pool: Option<&SamplerPool>,
        until: Option<Instant>,
        bricks: &mut usize,
        room: &mut usize,
    ) -> bool {
        let d_box = box_distance(eye_local, [0.0; 3], [self.dims[0] as f64, self.dims[1] as f64, self.dims[2] as f64]);
        // (a regional object whose children were waited for, or came: a pass again whatever the eye did)
        let short = self.regional.as_deref_mut().is_some_and(|r| std::mem::take(&mut r.short));
        // The camera can zoom or change its quality profile without moving.
        // Invalidate only when crossing a real cell-size boundary.
        let span = (d_box - reach_voxels).max(0.0) * detail;
        let band = (span.max(1.0).log2() as u8).min(self.r_level);
        // Don't walk a full tree on every frame at the limit. Prune as
        // usual when the eye moves, and retry even at rest once room returns.
        if self.awaiting_room && *room >= 8 {
            self.last_eye = None;
        }
        if let Some(prev) = self.last_eye.filter(|_| !short && self.last_band == band) {
            let moved = ((eye_local[0] - prev[0]).powi(2)
                + (eye_local[1] - prev[1]).powi(2)
                + (eye_local[2] - prev[2]).powi(2))
            .sqrt();
            if moved <= (0.1 * d_box).max(16.0) {
                return !self.awaiting_room;
            }
        }
        self.awaiting_room = false;
        self.last_eye = Some(eye_local);
        self.last_band = band;
        self.regional_evict(eye_local, detail, reach_voxels);
        self.deferred = Some(Vec::new());

        let merge = 0.6;
        // (the coarse nodes first: past the frame's time, the rest of it stays coarser until the next frame)
        let mut whole = true;
        let mut queue: VecDeque<(usize, u8, u32, u32, u32)> = VecDeque::from([(self.root, self.r_level, 0, 0, 0)]);
        while let Some((id, k, bx, by, bz)) = queue.pop_front() {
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
                if *room < 8 && (self.regional.is_some() || self.r_level > 5) {
                    self.awaiting_room = true;
                    whole = false;
                    continue;
                }
                if !whole || *bricks < 8 || until.is_some_and(|t| Instant::now() >= t) {
                    whole = false;
                    self.last_eye = None;
                    continue;
                }
                // (a regional object's children sampled by the samplers: the node waits for them, `ObjectTrees.ask`)
                if self.regional.is_some() {
                    if !self.regional_children(k, bx, by, bz, d, pool) {
                        continue;
                    }
                    self.regional.as_deref_mut().unwrap().grew = true;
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
                    let cost = (store.kind[c] < 0) as usize;
                    *bricks -= cost;
                    *room = room.saturating_sub(cost);
                    store.landed.insert(c);
                }
            }
            let first = store.child[id] as usize;
            for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                queue.push_back((first + o, k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
            }
        }
        self.make_deferred_normals(store, palette);
        whole
    }

    /// The normals of the bricks the selection's walk gave ([`Self::deferred`]), on all threads, as each node's assignment would have
    /// made them (its cells and those around it as the walk left them), kept and given to its node.
    fn make_deferred_normals(&mut self, store: &mut BrickTree, palette: &Palette) {
        let list = self.deferred.take().unwrap_or_default();
        if list.is_empty() {
            return;
        }
        use rayon::prelude::*;
        let made: Vec<_> = list.into_par_iter().map(|(id, k, key)| (id, k, key, self.brick_normals_of(k, key, palette))).collect();
        for (id, k, key, n) in made {
            let Some(n) = n else { continue };
            self.normals_kept(k).insert(key, n.clone());
            if store.kind[id] < 0 && store.bricks.contains_key(&id) {
                match n {
                    Some(nrm) => store.normals.insert(id, nrm),
                    None => store.normals.remove(&id),
                };
            }
        }
    }

    /// Does the image show it as fine as the eye wants, its nodes made and in the atlas? Else some of it shows as the large cells of a coarse node.
    pub fn whole(&self, store: &BrickTree) -> bool {
        self.last_eye.is_some() && !self.awaiting_room && self.staged(store)
    }

    /// Are all its nodes' bricks in the atlas (`staged`)?
    fn staged(&self, store: &BrickTree) -> bool {
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            if store.kind[id] < 0 && store.modified.contains(&id) {
                return false;
            }
            let c = store.child[id];
            if c > 0 {
                stack.extend(c as usize..c as usize + 8);
            }
        }
        true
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
        // (a ray that sees the crowns stops at their cells of 4 cm: none enters below)
        let mut rg = if self.crown.is_some() { 2.min(self.r_level) } else { 0 };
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
        let mut had_hidden = false;
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    let mut id = self.root;
                    let mut k = self.r_level;
                    while k > rg && store.child[id] != 0 {
                        if store.hidden.contains(&id) {
                            had_hidden = true;
                            break;
                        }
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
        self.slots_had_hidden = had_hidden;
    }
}

/// A node's content `c` placed at level `k` of a tree (`ObjectTrees.place`): level 0 in its volume, above in its level (`mixed`: its
/// subtree differs from it; `Empty` and mixed: nothing at this level but matter under it).
fn place_content(volume: &mut SparseVolume, levels: &mut [ObjectLevel], k: u8, key: BrickKey, c: NodeContent, mixed: bool) {
    if k == 0 {
        let old = volume.counts.remove(&key).unwrap_or(0) as u64;
        volume.solid_count = volume.solid_count.saturating_sub(old);
        volume.bricks.remove(&key);
        volume.uniform.remove(&key);
        match c {
            NodeContent::Empty => {}
            NodeContent::Uniform(m) => {
                volume.uniform.insert(key, m);
                volume.counts.insert(key, BRICK_CELLS as u32);
                volume.solid_count += BRICK_CELLS as u64;
            }
            NodeContent::Detailed(cells) => {
                let n = cells.iter().filter(|&&m| m != 0).count() as u32;
                if n > 0 {
                    volume.bricks.insert(key, tp_voxel::Brick::from_box(cells));
                    volume.counts.insert(key, n);
                    volume.solid_count += n as u64;
                }
            }
        }
        return;
    }
    let lvl = &mut levels[(k - 1) as usize];
    lvl.normals.remove(&key);
    match c {
        NodeContent::Detailed(cells) => {
            lvl.uniform.remove(&key);
            lvl.bricks.insert(key, cells);
        }
        NodeContent::Uniform(m) => {
            lvl.bricks.remove(&key);
            lvl.uniform.insert(key, m);
        }
        NodeContent::Empty => {
            lvl.bricks.remove(&key);
            lvl.uniform.insert(key, 0);
        }
    }
    if mixed {
        lvl.mixed.insert(key);
    } else {
        lvl.mixed.remove(&key);
    }
}

impl ObjectTreeEntry {
    /// Node `(k, key)`'s content as it is here, `None` when no matter is under it.
    fn content_here(&self, k: u8, key: BrickKey) -> Option<NodeContent> {
        if k == 0 {
            if let Some(b) = self.volume.bricks.get(&key) {
                return Some(NodeContent::Detailed(b.cells.clone()));
            }
            return self.volume.uniform.get(&key).map(|&m| NodeContent::Uniform(m));
        }
        let lvl = &self.levels[(k - 1) as usize];
        if let Some(b) = lvl.bricks.get(&key) {
            return Some(NodeContent::Detailed(b.clone()));
        }
        lvl.uniform.get(&key).map(|&m| if m == 0 { NodeContent::Empty } else { NodeContent::Uniform(m) })
    }

    /// Whether the 8 children at level `k - 1` of node `(k, bx, by, bz)` of a regional object are here (`ObjectTrees.ask`): those not
    /// known asked of the samplers (at most [`ASKED`] requests in flight, the nearest first: `d`, voxels), sampled on this thread
    /// without them; an edited one computed from its own children.
    fn regional_children(&mut self, k: u8, bx: u32, by: u32, bz: u32, d: f64, pool: Option<&SamplerPool>) -> bool {
        let dims = IVec3::from_array(self.dims);
        let r = self.regional.as_deref_mut().unwrap();
        let mut list: Vec<(u8, BrickKey)> = Vec::new();
        let mut waiting = false;
        let mut computed: Vec<BrickKey> = Vec::new();
        r.remote = pool.is_some();
        for &[ox, oy, oz] in OCT.iter() {
            let ck = BrickKey::new(2 * bx + ox, 2 * by + oy, 2 * bz + oz);
            if r.known[(k - 1) as usize].contains(&ck) {
                continue;
            }
            if r.edited[(k - 1) as usize].contains(&ck) {
                // (its design asked first: the node waits for it as for a child)
                if k > 1 && !r.design_ready(k - 1, ck) {
                    waiting = true;
                } else {
                    computed.push(ck);
                }
            } else if r.asked.contains(&(k - 1, ck)) {
                waiting = true;
            } else {
                list.push((k - 1, ck));
            }
        }
        if !list.is_empty() {
            match pool {
                Some(pool) if r.inflight < ASKED => {
                    for &n in &list {
                        r.asked.insert(n);
                    }
                    r.inflight += 1;
                    pool.ask(r.serial, &r.generator, dims, list, d);
                    waiting = true;
                }
                Some(_) => waiting = true,
                None => {
                    for (ck_k, ck) in list {
                        let node = sample(r.generator.as_ref(), dims, ck_k, ck);
                        r.known[ck_k as usize].insert(ck);
                        if let Some((c, mixed)) = content_of(node) {
                            place_content(&mut self.volume, &mut self.levels, ck_k, ck, c, mixed);
                        }
                    }
                }
            }
        }
        if let Some(pool) = pool {
            r.ask_designs(dims, pool);
        }
        // (waiting: a pass again when replies come, `receive`)
        if waiting {
            return false;
        }
        for ck in computed {
            if k - 1 > 0 {
                self.compute_regional(k - 1, ck);
            }
        }
        true
    }

    /// Nodes sampled by the samplers (`ObjectTrees.receive`): placed unless known or edited meanwhile.
    fn receive(&mut self, nodes: Vec<(u8, BrickKey, tp_voxel::SampledNode)>) {
        let r = self.regional.as_deref_mut().unwrap();
        r.inflight = r.inflight.saturating_sub(1);
        r.short = true;
        for (k, key, node) in nodes {
            r.asked.remove(&(k, key));
            // (the design of an edited node, `askDesigns`: kept for it, its edits made at the next frame)
            if r.design_asked.remove(&(k, key)) {
                r.design[k as usize].entry(key).or_insert_with(|| content_of(node).map_or(NodeContent::Empty, |(c, _)| c));
                continue;
            }
            if r.has(k, key) {
                continue;
            }
            r.known[k as usize].insert(key);
            r.received += 1;
            if let Some((c, mixed)) = content_of(node) {
                place_content(&mut self.volume, &mut self.levels, k, key, c, mixed);
            }
        }
    }

    /// Node `(k, key)` of a regional object here (`content`): sampled on this thread when not known, an edited one computed.
    fn regional_content(&mut self, k: u8, key: BrickKey) -> Option<NodeContent> {
        if k == 0 {
            self.regional_restore(key);
        }
        let dims = IVec3::from_array(self.dims);
        let r = self.regional.as_deref_mut().unwrap();
        if !r.has(k, key) {
            let node = sample(r.generator.as_ref(), dims, k, key);
            r.known[k as usize].insert(key);
            if let Some((c, mixed)) = content_of(node) {
                place_content(&mut self.volume, &mut self.levels, k, key, c, mixed);
            }
        } else if k > 0 && !r.known[k as usize].contains(&key) {
            self.compute_regional(k, key);
        }
        self.content_here(k, key)
    }

    /// A regional tree's level-0 bricks given back (`ObjectTrees.update`, `RegionalVolume.evict`): when it knows more than
    /// [`EVICT_KNOWN`], those beyond [`evict_reach`] of the eye (`eye`, in its voxels) dropped, sampled again when wanted, the edited
    /// ones kept compressed; the tree's nodes keep their own cells.
    fn regional_evict(&mut self, eye: [f64; 3], detail: f64, reach_voxels: f64) {
        let Some(r) = self.regional.as_deref_mut() else { return };
        if detail <= 0.0 || r.known[0].len() <= EVICT_KNOWN {
            return;
        }
        let reach = evict_reach(detail, reach_voxels);
        let far: Vec<BrickKey> = r.known[0]
            .iter()
            .copied()
            .filter(|k| {
                let lo = [k.bx() as f64 * 16.0, k.by() as f64 * 16.0, k.bz() as f64 * 16.0];
                box_distance(eye, lo, [lo[0] + 16.0, lo[1] + 16.0, lo[2] + 16.0]) >= reach
            })
            .collect();
        for key in far {
            if r.edited[0].contains(&key) {
                r.stored.insert(key, encode_brick_vec(&self.volume.brick_data(key)));
            }
            let c = self.volume.counts.remove(&key).unwrap_or(0) as u64;
            self.volume.solid_count = self.volume.solid_count.saturating_sub(c);
            self.volume.bricks.remove(&key);
            self.volume.uniform.remove(&key);
            r.known[0].remove(&key);
            self.level0_normals.remove(&key);
            r.evicted += 1;
        }
    }

    /// Level-0 brick `key` of a regional tree, given back edited, brought back from its runs (`RegionalVolume.ensure`).
    fn regional_restore(&mut self, key: BrickKey) {
        let Some(r) = self.regional.as_deref_mut() else { return };
        let Some(rle) = r.stored.remove(&key) else { return };
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        decode_brick_rle(&rle, &mut cells);
        r.known[0].insert(key);
        place_content(&mut self.volume, &mut self.levels, 0, key, uniform_of_cells(cells), false);
    }

    /// Level-0 bricks `keys` of a regional object edited (or holding deltas): their ancestors reduced from their children, never sampled
    /// again; a known one's design kept for [`with_design`] (`markEdited`).
    fn mark_edited(&mut self, keys: &[BrickKey]) {
        for &key in keys {
            let [mut x, mut y, mut z] = key.coords();
            for k in 1..=self.r_level {
                x >>= 1;
                y >>= 1;
                z >>= 1;
                let p = BrickKey::new(x, y, z);
                let r = self.regional.as_deref().unwrap();
                if r.edited[k as usize].contains(&p) {
                    break;
                }
                let known = r.known[k as usize].contains(&p);
                let before = known.then(|| self.content_here(k, p).unwrap_or(NodeContent::Empty));
                let r = self.regional.as_deref_mut().unwrap();
                r.edited[k as usize].insert(p);
                if let Some(c) = before {
                    r.design[k as usize].entry(p).or_insert(c);
                }
                r.known[k as usize].remove(&p);
            }
        }
    }

    /// Edited regional node `(k >= 1, key)` from its 8 children (`ObjectTrees.compute`): reduced, as its design shows it where the
    /// children still hold matter (`withDesign`), its children neither known nor edited taken from its design (their octants kept).
    /// Returns whether its content or exactness changed.
    fn compute_regional(&mut self, k: u8, key: BrickKey) -> bool {
        // (its design not here yet: as it was, until it comes)
        if !self.regional.as_deref_mut().unwrap().design_ready(k, key) {
            return false;
        }
        let dims = IVec3::from_array(self.dims);
        let pre = self.regional.as_deref().unwrap().design[k as usize].get(&key).cloned();
        let [px, py, pz] = key.coords();
        let mut kids: [NodeContent; 8] = std::array::from_fn(|_| NodeContent::Empty);
        let (mut any, mut exact, mut kept) = (false, true, 0u8);
        for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
            let ck = BrickKey::new(2 * px + ox, 2 * py + oy, 2 * pz + oz);
            if let Some(pre) = &pre {
                // (nor one edited whose own design is still asked for: its octant as this node's design shows it until then; the oracle
                // reads it as nothing, the octant gone meanwhile)
                let r = self.regional.as_deref_mut().unwrap();
                let here = r.known[(k - 1) as usize].contains(&ck)
                    || (r.edited[(k - 1) as usize].contains(&ck) && (k == 1 || r.design_ready(k - 1, ck)));
                if !here {
                    kept |= 1 << o;
                    exact = false;
                    if octant_holds(pre, o) {
                        any = true;
                    }
                    continue;
                }
            }
            let Some(c) = self.regional_content(k - 1, ck) else { continue };
            any = true;
            if matches!(c, NodeContent::Detailed(_)) || !self.is_exact(k - 1, ck) {
                exact = false;
            }
            kids[o] = c;
        }
        let before = self.content_here(k, key);
        let was_mixed = self.levels[(k - 1) as usize].mixed.contains(&key);
        self.regional.as_deref_mut().unwrap().known[k as usize].insert(key);
        if !any {
            let lvl = &mut self.levels[(k - 1) as usize];
            lvl.bricks.remove(&key);
            lvl.uniform.remove(&key);
            lvl.mixed.remove(&key);
            lvl.normals.remove(&key);
            // (one never drawn of its own, under an ancestor drawn whole, emptied: changed all the same, that ancestor drew its design's
            // matter there. The oracle's says unchanged, and the ancestor stays whole: a crisp cube of 32 or 64 cm in a blasted wall of
            // `fortress`, Yohan 05/12)
            let held = self.regional.as_deref().unwrap().design[k as usize].get(&key).is_some_and(|d| !matches!(d, NodeContent::Empty));
            return before.is_some() || held;
        }
        let mut red = reduce(&kids, k);
        let r = self.regional.as_deref_mut().unwrap();
        let design = match r.design[k as usize].get(&key) {
            Some(d) => d.clone(),
            None => {
                let d = content_of(sample(r.generator.as_ref(), dims, k, key)).map_or(NodeContent::Empty, |(c, _)| c);
                r.design[k as usize].insert(key, d.clone());
                d
            }
        };
        red = with_design(&design, &red, &kids);
        if kept != 0 {
            red = with_octants(&red, pre.as_ref().unwrap(), kept);
        }
        let mixed = !(exact && !matches!(red, NodeContent::Detailed(_)) && kids.iter().all(|c| *c == red));
        let changed = before.as_ref() != Some(&red) || mixed != was_mixed;
        place_content(&mut self.volume, &mut self.levels, k, key, red, mixed);
        changed
    }

    /// Node `(k, key)` of an object built from its volume reduced again from its 8 children, as `prepare` reduces it: true when its
    /// content or its being mixed changed; a node with no child left taken out of its level.
    fn reduce_at(&mut self, k: u8, key: BrickKey) -> bool {
        let [px, py, pz] = key.coords();
        let (mut any, mut any_mixed, mut all_same_uniform) = (false, false, true);
        let mut child_uniforms = [0u8; 8];
        let kids: [NodeContent; 8] = std::array::from_fn(|o| {
            let ck = BrickKey::new(2 * px + OCT[o][0], 2 * py + OCT[o][1], 2 * pz + OCT[o][2]);
            let (brick, uniform, mixed) = if k == 1 {
                (self.volume.bricks.get(&ck).map(|b| b.cells.clone()), self.volume.uniform.get(&ck).copied(), false)
            } else {
                let prev = &self.levels[(k - 2) as usize];
                (prev.bricks.get(&ck).cloned(), prev.uniform.get(&ck).copied(), prev.mixed.contains(&ck))
            };
            if mixed {
                any_mixed = true;
            }
            if let Some(b) = brick {
                any = true;
                any_mixed = true;
                all_same_uniform = false;
                NodeContent::Detailed(b)
            } else if let Some(u) = uniform {
                any = true;
                child_uniforms[o] = u;
                if u != child_uniforms[0] {
                    all_same_uniform = false;
                }
                if u == 0 { NodeContent::Empty } else { NodeContent::Uniform(u) }
            } else {
                child_uniforms[o] = 0;
                if child_uniforms[0] != 0 {
                    all_same_uniform = false;
                }
                NodeContent::Empty
            }
        });
        let before = (self.content_here(k, key), self.levels[(k - 1) as usize].mixed.contains(&key));
        let lvl = &mut self.levels[(k - 1) as usize];
        if !any {
            lvl.bricks.remove(&key);
            lvl.uniform.remove(&key);
            lvl.mixed.remove(&key);
            lvl.normals.remove(&key);
            return before.0.is_some() || before.1;
        }
        let kids_ref: [NodeCellsRef<'_>; 8] = std::array::from_fn(|o| kids[o].as_ref());
        let reduced = reduce_children(&kids_ref, thin_at(k));
        let mixed = any_mixed || !all_same_uniform;
        if matches!(reduced, NodeContent::Empty) && !mixed {
            lvl.bricks.remove(&key);
            lvl.uniform.remove(&key);
            lvl.mixed.remove(&key);
            lvl.normals.remove(&key);
            return before.0.is_some() || before.1;
        }
        // (as `content_here` reads it back: an empty mixed node is a uniform 0)
        let changed = before.0.as_ref() != Some(&reduced) || before.1 != mixed;
        place_content(&mut self.volume, &mut self.levels, k, key, reduced, mixed);
        changed
    }

    /// Level-0 bricks of an object built from its volume written again (`edits`: each one's content now, `None` where no matter is
    /// left): its pyramid reduced again over them and the resident nodes there assigned again (`ObjectTrees.editBricks`), never
    /// rebuilt: grains laid on a scattered bush of 1.4 M cells rebuilt its whole tree at each step, 30 to 50 ms a frame.
    fn edit_bricks(&mut self, edits: Vec<(BrickKey, Option<NodeContent>)>, store: &mut BrickTree, palette: &Palette) {
        let reach = 1u32 << self.r_level;
        self.revision += 1;
        let mut changed: FxHashSet<BrickKey> = FxHashSet::default();
        for (key, c) in edits {
            if key.bx() >= reach || key.by() >= reach || key.bz() >= reach {
                continue;
            }
            if let Some(c) = &c {
                // (its occupied box grown over a brick of matter outside it)
                if !matches!(c, NodeContent::Empty) {
                    let [bx, by, bz] = key.coords();
                    let lo = [bx as f32 * 0.16, by as f32 * 0.16, bz as f32 * 0.16];
                    for a in 0..3 {
                        let hi = (lo[a] + 0.16).min(self.dims[a] as f32 * 0.01);
                        if lo[a] < self.occupied_lo[a] || hi > self.occupied_hi[a] {
                            self.occupied_lo[a] = self.occupied_lo[a].min(lo[a]);
                            self.occupied_hi[a] = self.occupied_hi[a].max(hi);
                            self.slots_dirty = true;
                        }
                    }
                }
            }
            place_content(&mut self.volume, &mut self.levels, 0, key, c.unwrap_or(NodeContent::Empty), false);
            changed.insert(key);
        }
        for k in 0..=self.r_level {
            if changed.is_empty() {
                break;
            }
            if k > 0 {
                let parents: FxHashSet<BrickKey> =
                    changed.iter().map(|c| BrickKey::new(c.bx() >> 1, c.by() >> 1, c.bz() >> 1)).collect();
                changed = parents.into_iter().filter(|&p| self.reduce_at(k, p)).collect();
            }
            // (the normals around a changed node read its cells: made again)
            let mut around: FxHashSet<BrickKey> = FxHashSet::default();
            for key in &changed {
                let [x, y, z] = key.coords();
                for n in 0..27u32 {
                    let (nx, ny, nz) = ((x + n % 3).wrapping_sub(1), (y + (n / 3) % 3).wrapping_sub(1), (z + n / 9).wrapping_sub(1));
                    if nx < 1024 && ny < 1024 && nz < 1024 {
                        around.insert(BrickKey::new(nx, ny, nz));
                    }
                }
            }
            for &key in &around {
                if k == 0 {
                    self.level0_normals.remove(&key);
                } else {
                    self.levels[(k - 1) as usize].normals.remove(&key);
                }
            }
            for key in around {
                if let Some(id) = self.find(store, k, key) {
                    if changed.contains(&key) || store.kind[id] < 0 {
                        self.assign_node(store, id, k, key, palette);
                        // (of one matter until then, it has finer nodes to show now: selected again, though the eye stays where it is)
                        if k > 0 && store.kind[id] < 0 && store.child[id] == 0 {
                            self.last_eye = None;
                        }
                    }
                }
            }
        }
    }

    /// The resident node showing `(k, key)`, if any (`ObjectTrees.find`).
    fn find(&self, store: &BrickTree, k: u8, key: BrickKey) -> Option<usize> {
        let [bx, by, bz] = key.coords();
        let up = self.r_level.checked_sub(k)? as u32;
        if (bx >> up) != 0 || (by >> up) != 0 || (bz >> up) != 0 {
            return None;
        }
        let mut id = self.root;
        let mut j = self.r_level;
        while j > k {
            if store.child[id] == 0 {
                return None;
            }
            let s = (j - 1 - k) as u32;
            id = store.child[id] as usize + (((bx >> s) & 1) + 2 * ((by >> s) & 1) + 4 * ((bz >> s) & 1)) as usize;
            j -= 1;
        }
        Some(id)
    }

    /// The world's edited bricks of a regional object (`bricks`: level 0, as they are) drawn (`ObjectTrees.edit`): their ancestors
    /// computed again level by level (stopping where nothing changes), the normals around them forgotten, the nodes showing them
    /// assigned again.
    pub fn edit_regional(
        &mut self,
        bricks: Vec<(BrickKey, NodeContent)>,
        store: &mut BrickTree,
        palette: &Palette,
        pool: Option<&SamplerPool>,
    ) {
        if self.regional.is_none() || bricks.is_empty() {
            return;
        }
        // (bricks past its root's reach: an object grown past it, not drawn)
        let reach = 1u32 << self.r_level;
        let bricks: Vec<(BrickKey, NodeContent)> =
            bricks.into_iter().filter(|(k, _)| k.bx() < reach && k.by() < reach && k.bz() < reach).collect();
        let keys: Vec<BrickKey> = bricks.iter().map(|(k, _)| *k).collect();
        for (key, c) in bricks {
            let r = self.regional.as_deref_mut().unwrap();
            r.known[0].insert(key);
            r.edited[0].insert(key);
            r.stored.remove(&key);
            place_content(&mut self.volume, &mut self.levels, 0, key, c, false);
        }
        self.mark_edited(&keys);
        self.regional.as_deref_mut().unwrap().redo.extend(keys);
        self.redo_regional(store, palette, pool);
    }

    /// The edited bricks waiting drawn (`ObjectTrees.edit`): each as soon as the designs of the edited nodes on its path are here, the
    /// others asked of the samplers, the tree showing what it showed until they come (`redo`); all of them at once without samplers.
    fn redo_regional(&mut self, store: &mut BrickTree, palette: &Palette, pool: Option<&SamplerPool>) {
        let (dims, levels) = (IVec3::from_array(self.dims), self.r_level);
        let r = self.regional.as_deref_mut().unwrap();
        r.remote = pool.is_some();
        // (a node's answer once a call: its bricks share it)
        let mut seen: FxHashMap<(u8, BrickKey), bool> = FxHashMap::default();
        let mut changed: FxHashSet<BrickKey> = FxHashSet::default();
        for key in std::mem::take(&mut r.redo) {
            let [mut x, mut y, mut z] = key.coords();
            let mut ready = true;
            for k in 1..=levels {
                (x, y, z) = (x >> 1, y >> 1, z >> 1);
                let p = BrickKey::new(x, y, z);
                let here = match seen.get(&(k, p)) {
                    Some(&h) => h,
                    None => {
                        let h = !r.edited[k as usize].contains(&p) || r.design_ready(k, p);
                        seen.insert((k, p), h);
                        h
                    }
                };
                ready &= here;
            }
            if ready {
                changed.insert(key);
            } else {
                r.redo.insert(key);
            }
        }
        if let Some(pool) = pool {
            r.ask_designs(dims, pool);
        }
        for k in 0..=self.r_level {
            if changed.is_empty() {
                break;
            }
            if k > 0 {
                let parents: FxHashSet<BrickKey> =
                    changed.iter().map(|c| BrickKey::new(c.bx() >> 1, c.by() >> 1, c.bz() >> 1)).collect();
                changed = parents.into_iter().filter(|&p| self.compute_regional(k, p)).collect();
            }
            let mut around: FxHashSet<BrickKey> = FxHashSet::default();
            for key in &changed {
                let [x, y, z] = key.coords();
                for n in 0..27u32 {
                    let (nx, ny, nz) = ((x + n % 3).wrapping_sub(1), (y + (n / 3) % 3).wrapping_sub(1), (z + n / 9).wrapping_sub(1));
                    if nx < 1024 && ny < 1024 && nz < 1024 {
                        around.insert(BrickKey::new(nx, ny, nz));
                    }
                }
            }
            for &key in &around {
                if k == 0 {
                    self.level0_normals.remove(&key);
                } else {
                    self.levels[(k - 1) as usize].normals.remove(&key);
                }
            }
            for key in around {
                if let Some(id) = self.find(store, k, key) {
                    if changed.contains(&key) || store.kind[id] < 0 {
                        self.assign_node(store, id, k, key, palette);
                        // (of one matter until then, it has finer nodes to show now: selected again, though the eye stays where it is)
                        if k > 0 && store.kind[id] < 0 && store.child[id] == 0 {
                            self.last_eye = None;
                        }
                    }
                }
            }
        }
    }
}

/// The level-0 bricks of `new` that differ from `old`'s (their content now, `None` where `new` holds none): `update_volume`'s edits.
fn brick_edits(old: &SparseVolume, new: &SparseVolume) -> Vec<(BrickKey, Option<NodeContent>)> {
    let mut edits: Vec<(BrickKey, Option<NodeContent>)> = Vec::new();
    for (&key, b) in &new.bricks {
        if old.bricks.get(&key).is_none_or(|o| o.cells != b.cells) {
            edits.push((key, Some(NodeContent::Detailed(b.cells.clone()))));
        }
    }
    for (&key, &u) in &new.uniform {
        if old.uniform.get(&key) != Some(&u) {
            edits.push((key, Some(if u == 0 { NodeContent::Empty } else { NodeContent::Uniform(u) })));
        }
    }
    for &key in old.bricks.keys().chain(old.uniform.keys()) {
        if !new.bricks.contains_key(&key) && !new.uniform.contains_key(&key) {
            edits.push((key, None));
        }
    }
    edits
}

/// The light of a volume's glowing cells (their mean place, in the object's own metres from its corner, and mean colour), if any.
fn detect_emissive_light(vol: &SparseVolume, palette: &Palette, own: Option<usize>) -> Option<ScenePointLight> {
    let own = own.and_then(|k| palette.own().get(k)).map(|o| o.by_cell());
    let look_of = |m: u8| match own.and_then(|o| o[usize::from(m)]).map(|e| &e.look) {
        Some(OwnLook::Own(l)) => Some(l),
        Some(OwnLook::World(l)) => palette.look(*l),
        None => palette.look(palette.look_of(m)),
    };
    let mut sum_pos = DVec3::ZERO;
    let mut sum_col = [0.0f64; 3];
    let mut count = 0u64;

    for (&key, &m) in &vol.uniform {
        let l = look_of(m)?;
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
                    let Some(l) = look_of(m) else { continue };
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
    let radius = (2.0 + 2.0 * ((count as f64) / 1000.0).cbrt()).min(16.0) as f32;
    Some(ScenePointLight {
        position: local_m.to_array(),
        color: [
            (sum_col[0] / count as f64) as f32,
            (sum_col[1] / count as f64) as f32,
            (sum_col[2] / count as f64) as f32,
        ],
        radius,
    })
}

#[inline]
/// How far from the eye (voxels) a regional tree keeps its level-0 bricks: where its selection may want a level-1 node's children
/// (`2 / detail` from the node, less the renderer's detail reach `reach_voxels`), and two bricks more (a node's farthest child is 16√3
/// past it). The oracle's is `2 / detail + 16` (`ObjectTrees.update`, "twice the reach of level 0"), without its selection's detail
/// reach (3 m) nor that child. With it here, past 4 096 bricks known, the bricks a pass gave back there were asked again by the next
/// and given back again before they were drawn (a selection waiting on its samplers for ever); the oracle's own selection would seem to
/// do the same (not checked in it).
pub(crate) fn evict_reach(detail: f64, reach_voxels: f64) -> f64 {
    2.0 / detail + reach_voxels.max(0.0) + 32.0
}

fn box_distance(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
    let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
    let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// A scattered object of the world as the terrain's tree stamps it: its id (the generator's instance id), rule, seed and column, the
/// pose it was stamped at (world metres) and its dimensions (voxels).
#[derive(Clone, Debug)]
pub struct Stamped {
    pub id: String,
    pub rule: usize,
    pub seed: i32,
    pub column: (i32, i32),
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub dims: [i32; 3],
}

/// The distance told of a tile that goes with those of objects and has none (under "no box at all", over any object).
const NO_OBJECT: f32 = 1e28;
/// How long the image keeps what it shows of a scattered object that leaves the terrain's tree, at most (seconds). Counted in images, a tree cut stood whole for 3 s where a blow had
/// brought them down to ten a second. What takes its place is shown then as it is, in large cells if its fine ones are not there.
#[derive(Debug, Clone, Copy)]
pub struct SwapWaits {
    /// One that stands: until its own bricks are whole (an atlas without rows never has them).
    pub leave_s: f32,
    /// One that moves, and the pieces it was cut into.
    pub fall_s: f32,
    /// What takes its place, until it is gone from the terrain's tree.
    pub place_s: f32,
}

impl Default for SwapWaits {
    fn default() -> Self {
        Self { leave_s: 0.5, fall_s: 0.3, place_s: 1.5 }
    }
}

/// A scattered object at its first change: its tree made on a thread of its own, the terrain's tree showing it meanwhile.
struct Leaving {
    stamped: Stamped,
    made: Arc<Mutex<Option<Option<ObjectTreeEntry>>>>,
    built: Arc<SparseVolume>,
    /// Its volume and pose now (it may be cut again, or fall, while its tree is made).
    volume: Arc<SparseVolume>,
    position: [f64; 3],
    rotation: [f64; 4],
    moving: bool,
    drawn: bool,
    since: Instant,
}

/// GPU tables and BVH for all drawn voxel objects in a scene.
pub struct SceneObjectsGpu {
    pub entries: Vec<ObjectTreeEntry>,
    pub waits: SwapWaits,
    pub objects_tex: wgpu::Texture,
    pub hierarchy_tex: wgpu::Texture,
    pub slots_buf: wgpu::Buffer,
    slots_cap: usize,

    meta: Vec<f32>,
    bvh: Vec<f32>,
    bvh_bounds: Vec<f64>,
    bvh_index: Vec<usize>,
    slot_data: Vec<i32>,
    /// True whenever `entries` changes count or order (add/remove/swap_remove/replace/clear) so
    /// packed `slots_buf` is re-uploaded in lockstep with `meta`'s `slot_offsets`.
    slots_layout_dirty: bool,
    /// The models' own palettes, at the head of `slots_buf` ([`Self::set_palette`]), and whether they are written there.
    own: OwnTables,
    own_written: bool,
    /// The bytes that show another's look in every own table (`own_tables`), and the map of the terrain's regions.
    pub table_aliases: Vec<(u8, u8)>,
    pub region_layout: Option<RegionLayout>,
    pub bvh_node_count: i32,
    pub version: u64,
    /// The regional objects' samplers (made with the first one), the tag of the next regional tree.
    pool: Option<SamplerPool>,
    serial: u64,
    /// The scattered objects at their first change, by id, their own trees not drawn yet (`leave`), and those just drawn, to be taken
    /// out of the terrain's tree.
    leaving: FxHashMap<String, Leaving>,
    /// By scatter rule, the original entry of its crown when fronds stand for it near the eye.
    pub crowns: Vec<Option<u8>>,
    /// By scatter rule, the renderer-only alias entry flagged for `crownAir` (prevents hiding non-fronded bushes sharing `foliage`).
    pub crown_aliases: Vec<Option<u8>>,
    pub left: Vec<Stamped>,
    /// Those told to leave the terrain's tree, in it still ([`Self::have_left`]).
    on_their_way: Vec<Stamped>,
    /// What the trees may take of a frame to add nodes (ms): a tree of 16,000 nodes near the eye, a wall turned to.
    pub build_ms: f64,
    /// The bricks they may add (each takes the atlas 20 µs).
    pub build_bricks: usize,
    scenery_limit: Option<usize>,
    /// The detail and the fine reach (voxels) of the last update, and its eye.
    seen: ([f64; 3], f64, f64),
    /// World boxes (m) of the regional objects whose trees grew since they were taken: their sun shadows made again there
    /// (`TreeLod::sun_dirty_boxes`, as the terrain's nodes arriving).
    pub sun_boxes: Vec<[f32; 6]>,
    /// The bodies out of the sun's maps (`shadow_boxes.rs`): a fraction in their texel 9.w, the maps' pass leaves them out.
    pub unmapped: FxHashSet<String>,
    /// The objects the view's rays do not meet and every other ray does (`skins.rs`): in a tree of their own after the others' (a walk goes
    /// from one into the next; the view's stops before it, `P.scattering.w`: how many nodes it leaves out).
    pub unseen: FxHashSet<String>,
    pub unseen_nodes: i32,
    /// Of `unmapped`, the parts of the characters whose skin casts their shadow: 0.05 in their texel 9.w, no ray to the sun meets them.
    pub skin_shadowed: FxHashMap<String, f32>,
    /// Supplied only by an actual frame with valid temporal history.
    pub(crate) temporal_eye: Option<DVec3>,
    pub(crate) temporal_motion: bool,
}

// A newly attached local volume may be last in the array, behind a large
// regional tree that consumes the entire frame. Use the existing slot-offset
// scratch for a stable partition. Neither GPU slots nor object IDs move.
fn selection_order(entries: &[ObjectTreeEntry], eye: DVec3, limited: bool, out: &mut [usize]) {
    if !limited {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = i;
        }
        return;
    }
    let distance = |entry: &ObjectTreeEntry| {
        // (what an object cut waits for to leave the terrain's tree, whatever its size: first)
        if entry.in_place_of.is_some() {
            0.0
        } else if entry.regional.is_none() && entry.drawn() && entry.r_level <= 5 {
            DVec3::from_array(entry.position).distance_squared(eye)
        } else {
            f64::INFINITY
        }
    };
    // Finish the nearest parts first, then the rest of the local assembly.
    // These are scheduling bands only. The projected cell size is unchanged.
    let mut near = 0;
    let mut local = entries.iter().filter(|e| distance(e) <= 12.0 * 12.0).count();
    let mut back = entries.len();
    for (i, entry) in entries.iter().enumerate() {
        let d = distance(entry);
        if d <= 12.0 * 12.0 {
            out[near] = i;
            near += 1;
        } else if d <= 24.0 * 24.0 {
            out[local] = i;
            local += 1;
        } else {
            back -= 1;
            out[back] = i;
        }
    }
    out[local..].reverse();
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
            slots_layout_dirty: false,
            own: OwnTables::default(),
            own_written: false,
            table_aliases: Vec::new(),
            region_layout: None,
            bvh_node_count: 0,
            version: 1,
            pool: None,
            serial: 1,
            sun_boxes: Vec::new(),
            unmapped: FxHashSet::default(),
            unseen: FxHashSet::default(),
            unseen_nodes: 0,
            skin_shadowed: FxHashMap::default(),
            temporal_eye: None,
            temporal_motion: std::env::var_os("TP_TAA_MOTION").is_none_or(|value| value != "0"),
            leaving: FxHashMap::default(),
            waits: SwapWaits::default(),
            crowns: Vec::new(),
            crown_aliases: Vec::new(),
            left: Vec::new(),
            on_their_way: Vec::new(),
            build_ms: f64::INFINITY,
            build_bricks: usize::MAX,
            scenery_limit: None,
            seen: ([0.0; 3], 0.0, 0.0),
        }
    }

    /// The scene's palette, or a running world's that grew: its models' own palettes written again (`first_tile`: `own_tables`').
    pub fn set_palette(&mut self, palette: &Palette, first_tile: usize) {
        self.own = own_tables(palette, first_tile, &self.table_aliases, self.region_layout);
        self.own_written = false;
        self.slots_layout_dirty = true;
    }

    /// The terrain's regions, cell by cell (`RegionLayout`), now that they are known.
    pub fn set_region_map(&mut self, cells: &[u8]) {
        write_region_map(&mut self.own, cells);
        self.own_written = false;
        self.slots_layout_dirty = true;
    }

    /// The bytes of the own palettes' tables, their looks and the regions' map, at the head of the slots.
    pub fn own_bytes(&self) -> usize {
        4 * self.own.words.len()
    }

    /// The word of the regions' map's head in the slots, if the scene has regions.
    pub fn regions_at(&self) -> Option<usize> {
        self.own.regions.map(|r| r.0)
    }

    /// Where the regions' map starts from the eye (m), at this frame: what the shaders read it from.
    pub fn region_eye(&self, queue: &wgpu::Queue, eye: [f64; 3]) {
        let Some((head, r)) = self.own.regions else { return };
        if !self.own_written {
            return;
        }
        let from = [(r.lo[0] - eye[0]) as f32, (r.lo[1] - eye[2]) as f32];
        queue.write_buffer(&self.slots_buf, (4 * (head + 1)) as u64, bytemuck::cast_slice(&from));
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
        self.leaving.clear();
        self.left.clear();
        self.on_their_way.clear();
        self.bvh_node_count = 0;
        self.bvh_bounds.clear();
        self.slots_layout_dirty = true;
    }

    /// Compile `built` scene objects into brick trees inside `store`.
    pub fn load_built(
        &mut self,
        built: Vec<BuiltObject>,
        store: &mut BrickTree,
        palette: &Palette,
        cache: Option<&tp_scene::VolumeCache>,
    ) {
        use rayon::prelude::*;
        self.entries.clear();
        // (their volumes and pyramids made on all threads, a large volume in parts; a regional object's root sampled, nothing else)
        let mut built: Vec<BuiltObject> = built.into_iter().take(MAX_OBJECTS - 1).collect();
        let t = std::time::Instant::now();
        tp_scene::materialize_all(&mut built, cache);
        if std::env::var_os("TP_LOAD_TRACE").is_some() {
            eprintln!("    load_built volumes: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        if built.iter().any(|o| o.regional) && self.pool.is_none() {
            self.pool = SamplerPool::new();
        }
        let first = self.serial;
        self.serial += built.len() as u64;
        let made: Vec<Option<ObjectTreeEntry>> = built
            .into_par_iter()
            .enumerate()
            .map(|(i, obj)| ObjectTreeEntry::prepare_built(obj, first + i as u64, palette))
            .collect();
        for mut entry in made.into_iter().flatten() {
            entry.install(store, palette);
            if let Some(bricks) = entry.regional.as_deref_mut().map(|r| std::mem::take(&mut r.overrides)) {
                entry.edit_regional(bricks, store, palette, None);
            }
            self.entries.push(entry);
        }
        self.slots_layout_dirty = true;
    }

    /// A regional object made at run time (a player's construction, `create-structure/v1`): its tree's root sampled from `generator`,
    /// nothing else, its matter drawn from its edited bricks as they come ([`Self::edit_regional`]). False when `id` is drawn already
    /// or there is no room for it.
    #[allow(clippy::too_many_arguments)]
    pub fn add_regional(
        &mut self,
        id: String,
        generator: Arc<dyn VoxelGenerator + Send + Sync>,
        dims: [i32; 3],
        position: [f64; 3],
        rotation: [f64; 4],
        store: &mut BrickTree,
        palette: &Palette,
    ) -> bool {
        if self.entries.len() >= MAX_OBJECTS - 1 || self.entries.iter().any(|e| e.id == id) {
            return false;
        }
        if self.pool.is_none() {
            self.pool = SamplerPool::new();
        }
        let serial = self.serial;
        self.serial += 1;
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let Some(mut entry) = ObjectTreeEntry::prepare_regional(id, generator, dims, position, q, None, serial) else { return false };
        entry.install(store, palette);
        self.entries.push(entry);
        self.slots_layout_dirty = true;
        true
    }

    /// The world's edited bricks of regional object `id` drawn as they are (`bricks`: level 0, their content; `dims`: the object's
    /// now, grown on its positive sides by what was laid on it: its tree follows while its root still covers it, `arbregrandi`).
    pub fn edit_regional(
        &mut self,
        id: &str,
        bricks: Vec<(BrickKey, NodeContent)>,
        dims: [i32; 3],
        store: &mut BrickTree,
        palette: &Palette,
    ) -> bool {
        let Some(e) = self.entries.iter_mut().find(|e| e.id == id && e.regional.is_some()) else { return false };
        let side = 16i32 << e.r_level;
        if dims != e.dims && (0..3).all(|a| dims[a] >= e.dims[a] && dims[a] <= side) {
            e.dims = dims;
            e.volume.dims = IVec3::from_array(dims);
            e.occupied_hi = [dims[0] as f32 * 0.01, dims[1] as f32 * 0.01, dims[2] as f32 * 0.01];
            e.slots_dirty = true;
        }
        e.edit_regional(bricks, store, palette, self.pool.as_ref());
        true
    }

    /// Whether `id` is drawn as a regional object.
    pub fn is_regional(&self, id: &str) -> bool {
        self.entries.iter().any(|e| e.id == id && e.regional.is_some())
    }

    /// Regional nodes asked and not back yet (requests in flight).
    pub fn regional_busy(&self) -> usize {
        self.entries.iter().filter_map(|e| e.regional.as_deref()).map(|r| r.inflight).sum()
    }

    /// Regional nodes placed from the samplers since the scene's load.
    pub fn regional_received(&self) -> u64 {
        self.entries.iter().filter_map(|e| e.regional.as_deref()).map(|r| r.received).sum()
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
        let previous = self.entries.iter().position(|e| e.id == id);
        // Reject new IDs before allocating a root. Replacements still work at capacity.
        if previous.is_none() && self.entries.len() >= MAX_OBJECTS - 1 {
            return false;
        }
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let entry_opt = ObjectTreeEntry::from_volume(id.clone(), vol, position, q, smooth, store, palette);
        if let Some(idx) = previous {
            store.drop_root(self.entries[idx].root);
            self.slots_layout_dirty = true;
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
        } else if let Some(mut entry) = entry_opt {
            // (a piece of a scattered object the terrain's tree still shows, named after it: drawn once that one is not)
            let of = entry.id.split('#').next().unwrap_or_default();
            if self.leaving.contains_key(of) || self.on_their_way.iter().any(|o| o.id == of) {
                entry.in_place_of = Some((of.to_string(), Instant::now()));
            }
            self.entries.push(entry);
            self.slots_layout_dirty = true;
            true
        } else {
            false
        }
    }

    /// Object `id` drawn again from `vol` by its bricks that changed (compared with its own copy, brick by brick: a few ms for a
    /// bush of 1.4 M cells), its pose `position`, `rotation`: false (nothing done) when it is not drawn from a volume of the same
    /// size, which [`Self::upsert_volume`] then builds whole.
    pub fn update_volume(
        &mut self,
        id: &str,
        vol: &SparseVolume,
        position: [f64; 3],
        rotation: [f64; 4],
        store: &mut BrickTree,
        palette: &Palette,
    ) -> bool {
        let Some(e) = self.entries.iter_mut().find(|e| e.id == id && e.regional.is_none()) else { return false };
        if e.dims != [vol.dims.x, vol.dims.y, vol.dims.z] || vol.solid_count == 0 {
            return false;
        }
        let painted = tp_voxel::painted(vol, palette);
        if painted.as_ref().map(|p| p.0) != e.own {
            return false;
        }
        let edits = brick_edits(&e.volume, painted.as_ref().map_or(vol, |p| &p.1));
        e.position = position;
        e.rotation = rotation;
        if !edits.is_empty() {
            e.edit_bricks(edits, store, palette);
        }
        true
    }

    /// Scattered object `o` of the world changed (its volume and pose now; `moving`: it fell): its own tree is made on a thread, the
    /// terrain's tree showing it until it is whole for the eye, half a second at most when it moves. False once it is drawn
    /// as an object (`update_volume`, `sync_pose` then).
    pub fn leave(&mut self, o: &Stamped, volume: &Arc<SparseVolume>, position: [f64; 3], rotation: [f64; 4], moving: bool, palette: &Palette) -> bool {
        if let Some(l) = self.leaving.get_mut(&o.id) {
            l.volume = Arc::clone(volume);
            (l.position, l.rotation, l.moving) = (position, rotation, moving);
            return true;
        }
        if self.entries.iter().any(|e| e.id == o.id) {
            return false;
        }
        let made = Arc::new(Mutex::new(None));
        let (reply, vol, palette, id) = (Arc::clone(&made), Arc::clone(volume), palette.clone(), o.id.clone());
        let (eye, detail, reach) = self.seen;
        let q = DQuat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let crown = self.crowns.get(o.rule).copied().flatten();
        let crown_alias = self.crown_aliases.get(o.rule).copied().flatten();
        let build = move || {
            let local = (q.inverse() * (DVec3::from_array(eye) - DVec3::from_array(position))) * 100.0;
            let d = box_distance(local.to_array(), [0.0; 3], [vol.dims.x as f64, vol.dims.y as f64, vol.dims.z as f64]) - reach;
            let entry = ObjectTreeEntry::prepare(id, (*vol).clone(), position, q, None, &palette).map(|mut e| {
                // (the levels the eye wants, and one finer)
                e.crown = crown;
                e.crown_alias = crown_alias;
                let finest = (d.max(1.0) * detail).log2().floor() - 1.0;
                e.make_normals(finest.clamp(0.0, e.r_level as f64) as u8, &palette);
                e
            });
            if let Ok(mut r) = reply.lock() {
                *r = Some(entry);
            }
        };
        #[cfg(target_arch = "wasm32")]
        build();
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(build);
        self.leaving.insert(
            o.id.clone(),
            Leaving {
                stamped: o.clone(),
                made,
                built: Arc::clone(volume),
                volume: Arc::clone(volume),
                position,
                rotation,
                moving,
                drawn: false,
                since: Instant::now(),
            },
        );
        true
    }

    /// The scattered objects told to leave the terrain's tree (`left`, taken here); `stands`: whether it still shows one. What takes the place of those it shows no
    /// more is drawn from now on.
    pub(crate) fn have_left(&mut self, stands: impl Fn(&str) -> bool) -> Vec<Stamped> {
        let left = std::mem::take(&mut self.left);
        self.on_their_way.retain(|o| stands(&o.id));
        for e in &mut self.entries {
            let Some((id, since)) = &e.in_place_of else { continue };
            if since.elapsed().as_secs_f32() > self.waits.place_s || !(self.leaving.contains_key(id) || left.iter().chain(&self.on_their_way).any(|o| o.id == *id)) {
                e.in_place_of = None;
            }
        }
        self.on_their_way.extend(left.iter().cloned());
        left
    }

    /// Whether some object waits to take the place of a scattered one the terrain's tree still shows.
    pub(crate) fn swapping(&self) -> bool {
        self.entries.iter().any(|e| e.in_place_of.is_some())
    }

    /// Scattered objects whose own trees are not drawn yet.
    pub fn leaving(&self) -> usize {
        self.leaving.len()
    }

    /// The trees made by their threads put among the drawn objects, hidden until whole (`leave`).
    fn install_left(&mut self, store: &mut BrickTree, palette: &Palette) {
        let waits = self.waits;
        let mut gone = Vec::new();
        for (id, l) in &mut self.leaving {
            if l.drawn {
                let Some(e) = self.entries.iter_mut().find(|e| e.id == *id) else {
                    gone.push(id.clone());
                    continue;
                };
                (e.position, e.rotation) = (l.position, l.rotation);
                e.hidden &= l.since.elapsed().as_secs_f32() < if l.moving { waits.fall_s } else { waits.leave_s };
                if !Arc::ptr_eq(&l.built, &l.volume) {
                    let painted = tp_voxel::painted(&l.volume, palette);
                    let edits = brick_edits(&e.volume, painted.as_ref().map_or(&*l.volume, |p| &p.1));
                    e.edit_bricks(edits, store, palette);
                    l.built = Arc::clone(&l.volume);
                }
                continue;
            }
            let reply = l.made.lock().map(|mut r| r.take()).unwrap_or_else(|mut e| e.get_mut().take());
            match reply {
                Some(Some(mut e)) if self.entries.len() < MAX_OBJECTS - 1 => {
                    (e.position, e.rotation) = (l.position, l.rotation);
                    e.hidden = true;
                    e.in_place_of = Some((id.clone(), Instant::now()));
                    e.install(store, palette);
                    self.entries.push(e);
                    self.slots_layout_dirty = true;
                    l.drawn = true;
                }
                // (emptied, or no room for it: out of the terrain's tree, as it is out of the world)
                Some(_) => gone.push(id.clone()),
                None if Arc::strong_count(&l.made) == 1 => gone.push(id.clone()),
                None => {}
            }
        }
        for id in gone {
            if let Some(l) = self.leaving.remove(&id) {
                self.left.push(l.stamped);
            }
        }
    }

    /// Remove a rendered object by ID, its nodes given back to `store`.
    pub fn remove_by_id(&mut self, id: &str, store: &mut BrickTree) -> bool {
        if let Some(l) = self.leaving.remove(id) {
            self.left.push(l.stamped);
        }
        if let Some(idx) = self.entries.iter().position(|e| e.id == id) {
            store.drop_root(self.entries.swap_remove(idx).root);
            self.slots_layout_dirty = true;
            true
        } else {
            false
        }
    }

    /// The objects' lights where the objects are now (each with its object's id): a light of glowing cells moves with them.
    pub fn lights_now(&self) -> impl Iterator<Item = (&str, ScenePointLight)> + '_ {
        self.entries.iter().filter_map(|e| Some((e.id.as_str(), e.light_now()?)))
    }

    /// Update LOD selections, entry slots, object metadata texels 0..9, and flat BVH for `eye`.
    #[allow(clippy::too_many_arguments)]
    /// The normals the next selection from `eye` makes, made beforehand on all threads (the load's: the render thread then only places
    /// them).
    pub fn make_wanted_normals(&mut self, eye: [f64; 3], detail: f64, detail_reach_voxels: f64, palette: &Palette) {
        use rayon::prelude::*;
        let eye_v = DVec3::from_array(eye);
        self.entries.par_iter_mut().for_each(|e| {
            let q = DQuat::from_xyzw(e.rotation[0], e.rotation[1], e.rotation[2], e.rotation[3]);
            let local_eye = (q.inverse() * (eye_v - DVec3::from_array(e.position))) * 100.0;
            e.make_wanted_normals(local_eye.to_array(), detail, detail_reach_voxels, palette);
        });
    }

    pub(crate) fn note_room(&mut self, atlas: &crate::atlas::BrickAtlas) {
        let mut rows = atlas.rows_room();
        let mut pages = atlas.pages_left();
        if let Some(goal) = atlas.automatic {
            let (r, p, _, _) = crate::video_memory::room(goal, atlas.used_rows(), atlas.cell_occupancy().0);
            rows = rows.min(r);
            pages = pages.min(p);
        }
        self.scenery_limit = Some(rows.min(pages));
    }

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
        let temporal_eye = self.temporal_eye.take().filter(|_| self.temporal_motion);
        self.seen = (eye, detail, detail_reach_voxels);
        self.install_left(store, palette);
        let capacity = self.scenery_limit.take().unwrap_or(usize::MAX);
        let mut room = scenery_room(capacity, capacity, store.modified.len());
        let n = self.entries.len();
        self.unseen_nodes = 0;
        if n == 0 {
            self.bvh_node_count = 0;
            return;
        }
        let mut bricks = self.build_bricks;
        let until = self.build_ms.is_finite().then(|| Instant::now() + std::time::Duration::from_secs_f64(self.build_ms * 1e-3));

        // 1. Update object LOD selection & entry slots.
        let mut total_slots = self.own.words.len();
        let mut slot_offsets = vec![0usize; n];
        let mut any_slots_dirty = std::mem::take(&mut self.slots_layout_dirty);
        let eye_v = DVec3::from_array(eye);

        // (the regional nodes come back from the samplers, placed in their trees)
        if let Some(pool) = &self.pool {
            for reply in pool.replies() {
                if let Some(e) = self.entries.iter_mut().find(|e| e.regional.as_ref().is_some_and(|r| r.serial == reply.serial)) {
                    e.receive(reply.nodes);
                }
            }
        }
        let pool = self.pool.as_ref();
        selection_order(&self.entries, eye_v, until.is_some() || bricks != usize::MAX, &mut slot_offsets);
        for &i in &slot_offsets {
            let e = &mut self.entries[i];
            // (the edits whose designs came back drawn, their sun shadows made again)
            if e.regional.as_deref().is_some_and(|r| !r.redo.is_empty() && r.short) {
                e.redo_regional(store, palette, pool);
                e.regional.as_deref_mut().unwrap().grew = true;
            }
            let q = DQuat::from_xyzw(e.rotation[0], e.rotation[1], e.rotation[2], e.rotation[3]);
            let local_eye = (q.inverse() * (eye_v - DVec3::from_array(e.position))) * 100.0;
            // (its nodes of the last frame in the atlas, and none missing: drawn from now on)
            let staged = e.hidden && e.staged(store);
            let whole = e.select_until(store, local_eye.to_array(), detail, detail_reach_voxels, palette, pool, until, &mut bricks, &mut room);
            e.hidden &= !(whole && staged);
            if e.regional.as_deref_mut().is_some_and(|r| std::mem::take(&mut r.grew)) {
                let q = DQuat::from_xyzw(e.rotation[0], e.rotation[1], e.rotation[2], e.rotation[3]);
                let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
                for c in 0..8 {
                    let l = DVec3::new(
                        if c & 1 != 0 { e.dims[0] as f64 } else { 0.0 },
                        if c & 2 != 0 { e.dims[1] as f64 } else { 0.0 },
                        if c & 4 != 0 { e.dims[2] as f64 } else { 0.0 },
                    ) * 0.01;
                    let w = DVec3::from_array(e.position) + q * l;
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
                self.sun_boxes.push([lo.x as f32, lo.y as f32, lo.z as f32, hi.x as f32, hi.y as f32, hi.z as f32]);
            }
            if e.slots_dirty || e.slots.is_empty() || e.slots_had_hidden {
                e.compute_slots(store);
                any_slots_dirty = true;
            }
        }
        // Keep the packed layout stable when only the eye changed.
        for (i, e) in self.entries.iter().enumerate() {
            slot_offsets[i] = total_slots;
            total_slots += e.slots.len();
        }

        // (what is left of it whole, and the pieces cut off it too: else they show for a moment as the large cells of their coarsest nodes)
        let whole = |id: &str, l: &Leaving| {
            self.entries.iter().any(|e| e.id == id && !e.hidden)
                && (l.since.elapsed().as_secs_f32() >= self.waits.fall_s || self.entries.iter().filter(|e| e.id != id && e.in_place_of.as_ref().is_some_and(|o| o.0 == id)).all(|e| e.whole(store)))
        };
        let drawn: Vec<String> = self.leaving.iter().filter(|(id, l)| l.drawn && whole(id, l)).map(|(id, _)| id.clone()).collect();
        for id in drawn {
            if let Some(l) = self.leaving.remove(&id) {
                self.left.push(l.stamped);
            }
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
                self.own_written = false;
            }
            if self.slot_data.len() < total_slots {
                self.slot_data.resize(total_slots, 0);
            }
            // (the palettes once: the slots after them change as the eye moves)
            let slots = self.own.words.len();
            if !self.own_written && slots > 0 {
                queue.write_buffer(&self.slots_buf, 0, bytemuck::cast_slice(&self.own.words));
            }
            self.own_written = true;
            for (i, e) in self.entries.iter().enumerate() {
                let off = slot_offsets[i];
                self.slot_data[off..off + e.slots.len()].copy_from_slice(&e.slots);
            }
            if total_slots > slots {
                queue.write_buffer(
                    &self.slots_buf,
                    (slots * 4) as u64,
                    bytemuck::cast_slice(&self.slot_data[slots..total_slots]),
                );
            }
        }

        // 2. Write object metadata texels 0..9 and world bounding boxes.
        self.bvh_bounds.resize(n * 6, 0.0);
        for (i, e) in self.entries.iter_mut().enumerate() {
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

            // (one not drawn yet: an empty box far under it)
            let (wy, ex, ey, ez) = if !e.drawn() { (wy - 1000.0, 0.0, 0.0, 0.0) } else { (wy, ex, ey, ez) };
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
            // Texel 1: dims.xyz, the first word of its own palette's table + 1 (0: the world's)
            let own = e.own.and_then(|k| self.own.at.get(k));
            self.meta[b + 4] = e.dims[0] as f32;
            self.meta[b + 5] = e.dims[1] as f32;
            self.meta[b + 6] = e.dims[2] as f32;
            self.meta[b + 7] = own.map_or(0.0, |&at| (at + 1) as f32);
            // Texel 2: rotation quaternion xyzw
            self.meta[b + 8] = x as f32;
            self.meta[b + 9] = y as f32;
            self.meta[b + 10] = z as f32;
            self.meta[b + 11] = w as f32;
            // Texel 3: renderOffset.xyz, stress/moving (0 = static/resting)
            // (and whether its crown is air to the view's rays near the eye)
            self.meta[b + 12] = e.crown.is_some() as u8 as f32;
            // 3.y marks temporal motion independently of stress and lighting samples (3.w).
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
            self.meta[b + 39] = if self.unmapped.contains(&e.id) {
                self.skin_shadowed.get(&e.id).copied().unwrap_or(0.25)
            } else {
                0.0
            };
            e.drawn_pose.write(&mut self.meta[b..b + 40], DVec3::from_array(e.position), q, eye_v, temporal_eye);
            if !e.drawn() {
                e.drawn_pose = DrawnPose::default();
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
        // (those the view's rays leave out after the others, a tree of their own)
        let mut seen = n;
        if !self.unseen.is_empty() {
            let (entries, unseen) = (&self.entries, &self.unseen);
            self.bvh_index.sort_by_key(|&i| unseen.contains(&entries[i].id));
            seen = self.bvh_index.partition_point(|&i| !unseen.contains(&entries[i].id));
        }
        if seen > 0 {
            build_bvh_rec(0, seen, &self.bvh_bounds, &mut self.bvh_index, &mut self.bvh, &mut cursor);
        }
        if seen < n {
            let first = cursor;
            build_bvh_rec(seen, n, &self.bvh_bounds, &mut self.bvh_index, &mut self.bvh, &mut cursor);
            self.unseen_nodes = (cursor - first) as i32;
        }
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
        besides: &[[f64; 6]],
        out: &mut [f32],
    ) {
        out.fill(1e30);
        let n = if self.bvh_node_count == 0 { 0 } else { self.entries.len() };
        if n == 0 && besides.is_empty() {
            return;
        }
        let across = width.div_ceil(8) as i32;
        let down = height.div_ceil(8) as i32;
        let w = width as f64;
        let h = height as f64;
        let kx = (0.5 * w) / (fov * (w / h));
        let ky = (0.5 * h) / fov;
        const NEAR: f64 = 1e-3;

        // (`besides`: boxes whose tiles go with the objects', no object in them: as far as none)
        for i in 0..n + besides.len() {
            let bx = if i < n {
                if !self.unseen.is_empty() && self.unseen.contains(&self.entries[i].id) {
                    continue;
                }
                &self.bvh_bounds[i * 6..i * 6 + 6]
            } else {
                &besides[i - n][..]
            };
            if i >= n && (0..3).all(|k| eye[k] > bx[k] - 0.02 && eye[k] < bx[k + 3] + 0.02) {
                out.iter_mut().for_each(|d| *d = d.min(NO_OBJECT));
                continue;
            }
            if i < n && eye[0] > bx[0] - 0.02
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
            let near = if i < n { ((ax * ax + ay * ay + az * az).sqrt() - 1e-3).max(0.0) as f32 } else { NO_OBJECT };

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

#[cfg(test)]
mod temporal_motion {
    use super::*;

    #[test]
    fn translation_and_rotation_reproject_each_local_point_relative_to_both_eyes() {
        let eye = DVec3::new(1.0e8, -23.0, -3.0e8);
        let last_eye = eye + DVec3::new(0.13, -0.07, 0.05);
        let before = eye + DVec3::new(-0.2, 0.3, -18.0);
        let at = before + DVec3::new(0.25, 0.18, 0.1);
        let a = DQuat::from_rotation_y(0.6);
        let b = DQuat::from_rotation_x(-0.72) * a;
        let mut pose = DrawnPose::default();
        for shadow in [0.0, 0.03, 0.05, 0.25] {
            let mut row = [0.0_f32; 40];
            pose.write(&mut row, before, a, last_eye, None);
            row[39] = shadow;
            pose.write(&mut row, at, b, eye, Some(last_eye));
            assert_eq!(row[13], 1.0);
            assert_eq!(row[15], 0.0);
            assert!((row[39] - 1.0 - shadow).abs() < 1e-6);
            let d = glam::Quat::from_slice(&row[32..36]);
            let t = glam::Vec3::from_slice(&row[36..39]);
            for p in [DVec3::ZERO, DVec3::new(0.02, 0.5, 0.1), DVec3::X] {
                let current = ((at - eye) + b * p).as_vec3();
                let previous = (before - last_eye) + a * p;
                assert!(((d * current + t).as_dvec3() - previous).length() < 5e-6);
            }
        }
    }

    #[test]
    fn entry_replacement_camera_motion_and_opposite_signs_do_not_invent_motion() {
        let mut row = [0.0_f32; 40];
        let mut pose = DrawnPose::default();
        let q = DQuat::from_rotation_z(1.0);
        for (x, rotation, expected) in [(0.0, q, false), (0.25, q, true), (0.25, -q, false), (0.25, -q, false)] {
            row[39] = 0.25;
            pose.write(&mut row, DVec3::X * x, rotation, DVec3::Y, Some(DVec3::Z));
            assert_eq!(row[13] != 0.0, expected);
            if !expected {
                assert_eq!(&row[32..39], &[0.0; 7]);
                assert_eq!(row[39], 0.25);
            }
        }
        let mut replacement = DrawnPose::default();
        replacement.write(&mut row, DVec3::Y, q, DVec3::ZERO, Some(DVec3::ZERO));
        assert_eq!(row[13], 0.0);
    }

    #[test]
    fn motion_shaders_validate() {
        for (name, source) in [
            ("taa", include_str!("../../../shaders/taa.wgsl")),
            ("post_default", include_str!("../../../shaders/post_default.wgsl")),
            ("ray_phase42", include_str!("../../../shaders/ray_phase42.wgsl")),
            ("ray_phase42_toon", include_str!("../../../shaders/ray_phase42_toon.wgsl")),
        ] {
            crate::ShaderLibrary::validate_wgsl(name, source).unwrap();
        }
    }
}

#[cfg(test)]
mod brick_edit_tests {
    use super::*;

    struct Pattern;

    impl VoxelGenerator for Pattern {
        fn at(&self, x: i32, y: i32, z: i32) -> u8 {
            1 + ((x + y + z) % 3) as u8
        }
    }

    /// A background split can consume the last eight rows before a new
    /// rigid volume arrives. Exercise the real atlas and upload table.
    #[test]
    fn nine_rows_left_before_a_volume_change() {
        use crate::{atlas::BrickAtlas, tree_lod::RenderTreeLod};
        let Some(ctx) = crate::GpuContext::for_tests() else { return };
        let (device, queue) = (&ctx.device, &ctx.queue);
        let mut atlas = BrickAtlas::new(device);
        atlas.limit_automatic([32, 64]);
        let palette = Palette::new();
        let mut held = Vec::new();
        while atlas.rows_room() > 9 {
            held.push(atlas.alloc_row(device, queue).unwrap());
        }
        let mut lod = RenderTreeLod::new(device);
        let mut objs = SceneObjectsGpu::new(device);
        let pose = [0.0, 0.0, 0.0, 1.0];
        let sync = |objs: &mut SceneObjectsGpu, lod: &mut RenderTreeLod, atlas: &mut BrickAtlas, guard: bool| {
            if guard {
                objs.note_room(atlas);
            }
            objs.update(&mut lod.store, [-0.1, 0.0, 0.0], 0.001, 0.0, &palette, device, queue);
            lod.sync_nodes(device, queue, atlas, 0, true);
            atlas.flush(device, queue);
        };
        for guard in [false, true] {
            let mut scene = ObjectTreeEntry::prepare_regional(
                "scenery".into(), Arc::new(Pattern), [32; 3], [0.0; 3], DQuat::IDENTITY, Some(false), 0,
            ).unwrap();
            scene.install(&mut lod.store, &palette);
            let root = scene.root;
            objs.entries.push(scene);
            sync(&mut objs, &mut lod, &mut atlas, guard);
            assert_eq!(atlas.rows_room(), if guard { 8 } else { 0 });
            assert_ne!(lod.tree_table[root * 4], 0);
            for size in [9, 15, 10, 16] {
                let mut local = SparseVolume::new(IVec3::splat(size));
                local.set(size - 1, 2, 1, 1);
                assert!(objs.upsert_volume("part".into(), local, [0.0; 3], pose, None, &mut lod.store, &palette));
                sync(&mut objs, &mut lod, &mut atlas, guard);
                let node = objs.entries[1].root;
                let visible = lod.tree_table[node * 4] > 0;
                eprintln!("reserve={guard} size={size} published={visible} remaining={}", atlas.rows_room());
                assert_eq!(visible, guard);
                assert_eq!(lod.store.modified.contains(&node), !guard);
                assert_eq!(objs.entries[1].slots[0] as usize, node);
            }
            assert!(objs.remove_by_id("part", &mut lod.store));
            sync(&mut objs, &mut lod, &mut atlas, guard);
            if guard {
                assert_eq!(atlas.rows_room(), 8);
                for _ in 0..LOCAL_RESERVE {
                    atlas.release_row(held.pop().unwrap());
                }
                sync(&mut objs, &mut lod, &mut atlas, true);
                assert!(lod.tree_table[root * 4 + 1] > 0);
                assert_eq!(atlas.rows_room(), LOCAL_RESERVE);
            }
            assert!(objs.remove_by_id("scenery", &mut lod.store));
            sync(&mut objs, &mut lod, &mut atlas, guard);
            assert_eq!(atlas.used_rows(), held.len());
            assert!(lod.store.modified.is_empty());
        }
    }

    #[test]
    fn scenery_yields_to_local_replacements_and_resumes_at_a_fixed_eye() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut scene = ObjectTreeEntry::prepare_regional(
            "scenery".into(), Arc::new(Pattern), [32; 3], [0.0; 3], DQuat::IDENTITY, Some(false), 0,
        ).unwrap();
        scene.install(&mut store, &palette);
        let mut local = SparseVolume::new(IVec3::splat(32));
        local.set(1, 2, 3, 1);
        local.set(2, 2, 3, 2);
        let mut part = ObjectTreeEntry::from_volume("part".into(), local, [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        let eye = [-10.0, 0.0, 0.0];
        let pending = store.modified.len();
        let limit = LOCAL_RESERVE + pending + 7;
        let mut room = scenery_room(limit, usize::MAX, pending);
        assert_eq!(room, 7);
        assert_eq!(scenery_room(usize::MAX, limit, pending), 7);
        assert_eq!(scenery_room(0, 0, pending), 0);
        let mut frame = 64;
        for _ in 0..2 {
            assert!(!scene.select_until(&mut store, eye, 0.001, 0.0, &palette, None, None, &mut frame, &mut room));
            assert_eq!(store.child[scene.root], 0);
            assert!(scene.awaiting_room);
        }
        assert!(part.select_until(&mut store, eye, 0.001, 0.0, &palette, None, None, &mut frame, &mut room));
        assert_ne!(store.child[part.root], 0);
        assert_eq!((room, frame), (6, 63));
        room = 8;
        assert!(scene.select_until(&mut store, eye, 0.001, 0.0, &palette, None, None, &mut frame, &mut room));
        assert_ne!(store.child[scene.root], 0);
        assert!(!scene.awaiting_room);
        assert_eq!(room, 0);
    }

    #[test]
    fn late_close_volume_refines_before_distant_work_without_repacking_slots() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut make = |name: &str, x: f64| {
            let mut v = SparseVolume::new(IVec3::splat(32));
            v.set(2, 3, 5, 1);
            v.set(3, 3, 5, 2);
            ObjectTreeEntry::from_volume(name.into(), v, [x, 0.0, 0.0], DQuat::IDENTITY, None, &mut store, &palette).unwrap()
        };
        let mut objects = [make("far", 30.0), make("part", 18.0), make("near", 1.0)];
        let mut order = [0; 3];
        selection_order(&objects, DVec3::ZERO, false, &mut order);
        assert_eq!(order, [0, 1, 2]);
        selection_order(&objects, DVec3::ZERO, true, &mut order);
        assert_eq!(order, [2, 1, 0]);
        // A 0.5 mrad target requests 1 cm cells even at 30 m. Seven empty
        // children take no atlas row, but each new octet needs eight free.
        for pass in 0..3 {
            let mut bricks = 8;
            for i in order {
                let e = &mut objects[i];
                let local = [-e.position[0] * 100.0, 0.0, 0.0];
                e.select_until(&mut store, local, 0.0005, 0.0, &palette, None, None, &mut bricks, &mut usize::MAX.clone());
            }
            assert_eq!(bricks, 7);
            for (rank, i) in order.into_iter().enumerate() {
                let e = &objects[i];
                assert_eq!(store.child[e.root] != 0, rank <= pass);
                assert_eq!(e.last_eye.is_some(), rank <= pass);
            }
        }
        assert_eq!(objects[2].id, "near");
    }

    #[test]
    fn fixed_eye_can_gain_detail_after_a_profile_change() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut v = SparseVolume::new(IVec3::splat(32));
        v.set(2, 3, 5, 1);
        v.set(3, 3, 5, 2);
        let mut e = ObjectTreeEntry::from_volume("part".into(), v, [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        let eye = [-400.0, 0.0, 0.0];
        e.select(&mut store, eye, 0.008, 0.0, &palette, None);
        assert_eq!(store.child[e.root], 0);
        e.select(&mut store, eye, 0.002, 0.0, &palette, None);
        assert_ne!(store.child[e.root], 0);
    }

    /// A level's contents, sorted: its detailed bricks, its uniform ones, its mixed ones.
    #[allow(clippy::type_complexity)]
    fn level(l: &ObjectLevel) -> (Vec<(BrickKey, Vec<u8>)>, Vec<(BrickKey, u8)>, Vec<BrickKey>) {
        let mut b: Vec<(BrickKey, Vec<u8>)> = l.bricks.iter().map(|(k, c)| (*k, c.to_vec())).collect();
        let mut u: Vec<(BrickKey, u8)> = l.uniform.iter().map(|(k, m)| (*k, *m)).collect();
        let mut m: Vec<BrickKey> = l.mixed.iter().copied().collect();
        b.sort_by_key(|x| x.0.0);
        u.sort_by_key(|x| x.0.0);
        m.sort_by_key(|x| x.0);
        (b, u, m)
    }

    /// An object edited by the bricks that changed (`update_volume`: `brick_edits`, `edit_bricks`) holds the pyramid of the same
    /// object built whole from its final volume (`from_volume`), level for level: cells taken, cells added in a new brick, a
    /// uniform brick emptied, a uniform brick filled.
    /// The light of an object's glowing cells goes with the object: found where they are when it is built, then wherever its pose puts it.
    #[test]
    fn a_glowing_objects_light_moves_with_it() {
        // (a lamp's matter: the built-in light's glow, with a light's intensity as a scene's palette gives it)
        let mut palette = Palette::new();
        let draft = tp_voxel::MaterialDraft { id: "lamp".into(), base: Some("light".into()), intensity: Some(1.0), ..Default::default() };
        let light = palette.define_material(draft).unwrap();
        let wood = palette.material_index("wood").unwrap();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        // (a torch: a stick of wood, 4 x 5 x 4 cells of light on it, 22 to 27 cm up)
        let mut v = SparseVolume::new(IVec3::new(4, 27, 4));
        for y in 0..22 {
            v.set(1, y, 1, wood);
        }
        for (x, y, z) in (0..4).flat_map(|x| (22..27).flat_map(move |y| (0..4).map(move |z| (x, y, z)))) {
            v.set(x, y, z, light);
        }
        let mut e = ObjectTreeEntry::from_volume("torch".into(), v, [10.0, 2.0, -3.0], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        let l = e.light_now().expect("a glowing object's light");
        let at = DVec3::from_array(l.position);
        assert!((at.x - 10.02).abs() < 0.011 && (at.z + 2.98).abs() < 0.011 && at.y > 2.22 && at.y < 2.27, "{at}");
        // (moved and laid on its side: its flame 24 cm along its fall from where its foot is)
        let q = DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2);
        e.position = [20.0, 0.0, 5.0];
        e.rotation = [q.x, q.y, q.z, q.w];
        let moved = DVec3::from_array(e.light_now().unwrap().position);
        let want = DVec3::new(20.0, 0.0, 5.0) + q * (at - DVec3::new(10.0, 2.0, -3.0));
        assert!((moved - want).length() < 1e-9, "{moved} for {want}");
        assert!(moved.x > 20.2 && moved.y.abs() < 0.03, "{moved}");
    }

    #[test]
    fn an_object_edited_by_its_bricks_is_the_object_built_from_its_volume() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut v0 = SparseVolume::new(IVec3::new(100, 64, 80));
        for z in 0..80 {
            for x in 0..100 {
                let h = 20 + (x * 7 + z * 3) % 13;
                for y in 0..h {
                    v0.set(x, y, z, if y < 8 { 2 } else { 3 });
                }
            }
        }
        v0.set_uniform(BrickKey::new(5, 3, 4), 4);
        let mut a = ObjectTreeEntry::from_volume("a".into(), v0.clone(), [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        let mut v1 = v0.clone();
        // (a hole dug, grains laid in a brick over the top, a uniform brick emptied, another filled)
        for z in 30..50 {
            for y in 10..30 {
                for x in 40..60 {
                    if (x - 50) * (x - 50) + (y - 20) * (y - 20) + (z - 40) * (z - 40) < 100 {
                        v1.set(x, y, z, 0);
                    }
                }
            }
        }
        for x in 10..14 {
            v1.set(x, 50, 10, 5);
        }
        v1.set_uniform(BrickKey::new(5, 3, 4), 0);
        v1.set_uniform(BrickKey::new(0, 3, 0), 6);
        let edits = brick_edits(&a.volume, &v1);
        assert!(!edits.is_empty());
        a.edit_bricks(edits, &mut store, &palette);
        let b = ObjectTreeEntry::from_volume("b".into(), v1, [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        assert_eq!(a.levels.len(), b.levels.len());
        for k in 0..a.levels.len() {
            assert_eq!(level(&a.levels[k]), level(&b.levels[k]), "level {}", k + 1);
        }
        assert_eq!(a.volume.solid_count, b.volume.solid_count);
    }

    /// A hole dug in an object seen for a while, its nodes' cells sent and packed since: each node drawn has the cells the object has now, and the
    /// rock laid bare is drawn as finely as that of the same object built whole, from an eye that did not move.
    #[test]
    fn a_hole_dug_in_an_object_whose_cells_are_packed_is_drawn() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut v = SparseVolume::new(IVec3::new(128, 128, 96));
        for z in 0..6 {
            for y in 0..8 {
                for x in 0..8 {
                    v.set_uniform(BrickKey::new(x, y, z), 2);
                }
            }
        }
        let eye = [64.0, 64.0, 250.0];
        let drawn = |e: &ObjectTreeEntry, store: &BrickTree| {
            let (mut nodes, mut stack) = (Vec::new(), vec![(e.root, e.r_level, 0u32, 0u32, 0u32)]);
            while let Some((id, k, bx, by, bz)) = stack.pop() {
                let key = BrickKey::new(bx, by, bz);
                if store.kind[id] < 0 {
                    let cells: Vec<u8> = (0..BRICK_CELLS).map(|i| store.cell(id, i).expect("a detailed node's cells")).collect();
                    assert!(cells == e.cells_shown(k, key).unwrap().to_vec(), "node {k} {:?} shows other cells than the object's", key.coords());
                }
                nodes.push((k, key.coords(), store.kind[id]));
                let c = store.child[id];
                if c > 0 {
                    for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                        stack.push((c as usize + o, k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
                    }
                }
            }
            nodes.sort_unstable();
            nodes
        };
        let mut a = ObjectTreeEntry::from_volume("a".into(), v.clone(), [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
        a.select(&mut store, eye, 0.005, 0.0, &palette, None);
        // (a first hole, sent then packed as `pack_sent` does, then a second one across it)
        for (center, radius) in [([60, 60, 96], 20), ([70, 66, 90], 22)] {
            let ids: Vec<usize> = store.bricks.keys().copied().collect();
            for id in ids {
                let cells = Arc::clone(&store.bricks[&id]);
                let packed = tp_voxel::PackedCells::of(&cells);
                store.keep_packed(id, &cells, packed);
            }
            for (x, y, z) in (0..128).flat_map(|x| (0..128).flat_map(move |y| (0..96).map(move |z| (x, y, z)))) {
                let d: i32 = [x, y, z].iter().zip(center).map(|(v, c): (&i32, i32)| (v - c) * (v - c)).sum();
                if d < radius * radius {
                    v.set(x, y, z, 0);
                }
            }
            let edits = brick_edits(&a.volume, &v);
            assert!(edits.len() > 4);
            a.edit_bricks(edits, &mut store, &palette);
            a.select(&mut store, eye, 0.005, 0.0, &palette, None);
            let mut b = ObjectTreeEntry::from_volume("b".into(), v.clone(), [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
            b.select(&mut store, eye, 0.005, 0.0, &palette, None);
            let (now, whole) = (drawn(&a, &store), drawn(&b, &store));
            assert!(now.iter().filter(|n| n.0 == 0 && n.2 < 0).count() > 4, "its hole is seen by its finest bricks");
            assert_eq!(now, whole);
        }
    }

    /// The normals made first on all threads (`make_wanted_normals`, the load's) are those the selection from the same eye makes, no more,
    /// no fewer, the same bytes: the selection then makes none.
    #[test]
    fn the_normals_made_first_are_those_the_selection_makes() {
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut v = SparseVolume::new(IVec3::new(300, 64, 200));
        for z in 0..200 {
            for x in 0..300 {
                let h = 20 + (x * 7 + z * 3) % 13 + (x / 40) * 4;
                for y in 0..h.min(64) {
                    v.set(x, y, z, if y < 8 { 2 } else { 3 });
                }
            }
        }
        let kept = |e: &ObjectTreeEntry| {
            let mut all: Vec<(u8, u32, Option<Vec<u8>>)> = e.level0_normals.iter().map(|(k, n)| (0, k.0, n.as_ref().map(|n| n.to_vec()))).collect();
            for (i, l) in e.levels.iter().enumerate() {
                all.extend(l.normals.iter().map(|(k, n)| (i as u8 + 1, k.0, n.as_ref().map(|n| n.to_vec()))));
            }
            all.sort_by_key(|a| (a.0, a.1));
            all
        };
        for (eye, detail, reach) in [([50.0, 70.0, 40.0], 0.001, 300.0), ([-400.0, 30.0, 100.0], 0.002, 0.0), ([150.0, 200.0, 100.0], 0.0005, 100.0)] {
            let mut a = ObjectTreeEntry::from_volume("a".into(), v.clone(), [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
            let mut b = ObjectTreeEntry::from_volume("b".into(), v.clone(), [0.0; 3], DQuat::IDENTITY, None, &mut store, &palette).unwrap();
            // (the root's normals made by its install: the selection's from there)
            a.level0_normals.clear();
            a.levels.iter_mut().for_each(|l| l.normals.clear());
            a.make_wanted_normals(eye, detail, reach, &palette);
            let first = kept(&a);
            a.select(&mut store, eye, detail, reach, &palette, None);
            b.select(&mut store, eye, detail, reach, &palette, None);
            assert!(first.len() > 8, "{eye:?}: {} bricks' normals", first.len());
            assert_eq!(kept(&a), first, "{eye:?}: the selection made normals not made first");
            assert_eq!(first, kept(&b), "{eye:?}: the normals made first are not the selection's");
            // (b's made at the end of its walk, on all threads: each node drawn with its own)
            assert!(given(&a, &store) > 8 && given(&b, &store) > 8, "{eye:?}: too few detailed nodes");
        }
    }

    /// The detailed nodes of `e`'s tree in `store`, each checked to be given the normals kept for its brick.
    fn given(e: &ObjectTreeEntry, store: &BrickTree) -> usize {
        let mut n = 0;
        let mut stack = vec![(e.root, e.r_level, 0u32, 0u32, 0u32)];
        while let Some((id, k, bx, by, bz)) = stack.pop() {
            let key = BrickKey::new(bx, by, bz);
            if store.kind[id] < 0 {
                let kept = if k == 0 { &e.level0_normals } else { &e.levels[(k - 1) as usize].normals };
                let want = kept.get(&key).cloned().flatten().map(|n| n.to_vec());
                assert_eq!(store.normals.get(&id).map(|n| n.to_vec()), want, "node {k} {:?}", key.coords());
                n += 1;
            }
            let c = store.child[id];
            if c > 0 {
                for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                    stack.push((c as usize + o, k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
                }
            }
        }
        n
    }
}

#[cfg(test)]
mod regional_tests {
    use super::*;

    /// A rocket's hole in a building of `big-city` first edited from afar: the designs its nodes lack are asked of the samplers
    /// (`askDesigns`), the tree shows what it showed until they come, then the hole; no octant of a node outside it is ever lost.
    #[test]
    fn an_edit_waits_for_its_designs_and_loses_nothing_meanwhile() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            eprintln!("the oracle's scenes not found: skipped");
            return;
        }
        let loaded = tp_scene::load_scene("big-city", &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let b = tp_scene::build_scene_objects(&loaded).unwrap().into_iter().find(|o| o.id == "building-10").unwrap();
        let (g, dims, palette) = (b.generator.clone(), IVec3::from_array(b.dims), loaded.palette.clone());
        let pool = SamplerPool::new().unwrap();
        let hit = [776.0f64, 568.0, 8.0];
        const R: f64 = 200.0;
        for (i, (name, ez)) in [("8 m away", -800.0), ("60 m away", -6000.0), ("200 m away", -20000.0)].into_iter().enumerate() {
            let eye = [776.0, 400.0, ez];
            let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            let (pos, q) = (b.position, b.rotation);
            let mut e = ObjectTreeEntry::prepare_regional("b".into(), g.clone(), b.dims, pos, q, b.smooth, 1 + i as u64).unwrap();
            e.install(&mut store, &palette);
            let settle = |e: &mut ObjectTreeEntry, store: &mut BrickTree| {
                let t = std::time::Instant::now();
                loop {
                    for reply in pool.replies() {
                        if e.regional.as_deref().unwrap().serial == reply.serial {
                            e.receive(reply.nodes);
                        }
                    }
                    e.redo_regional(store, &palette, Some(&pool));
                    e.select(store, eye, 0.002, 300.0, &palette, Some(&pool));
                    let r = e.regional.as_deref().unwrap();
                    if r.inflight == 0 && !r.short && r.redo.is_empty() {
                        return;
                    }
                    assert!(t.elapsed().as_secs() < 60, "{name}: {} requests in flight, {} edits waiting", r.inflight, r.redo.len());
                    std::thread::yield_now();
                }
            };
            settle(&mut e, &mut store);
            let mut edits = Vec::new();
            for z in 0..14u32 {
                for y in 22..50u32 {
                    for x in 34..64u32 {
                        let key = BrickKey::new(x, y, z);
                        let tp_voxel::RegionalBrick::Cells(mut c) = tp_voxel::regional_brick(g.as_ref(), dims, key, true) else { continue };
                        let mut n = 0;
                        for (i, m) in c.iter_mut().enumerate() {
                            let p = [x as usize * 16 + (i & 15), y as usize * 16 + ((i >> 4) & 15), z as usize * 16 + (i >> 8)];
                            if *m != 0 && (0..3).map(|a| (p[a] as f64 - hit[a]).powi(2)).sum::<f64>() < R * R {
                                *m = 0;
                                n += 1;
                            }
                        }
                        if n > 0 {
                            edits.push((key, uniform_of_cells(c)));
                        }
                    }
                }
            }
            // (a twin edited at once, without samplers: the octants of the edited nodes it ends with)
            let mut ts = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            let mut twin = ObjectTreeEntry::prepare_regional("t".into(), g.clone(), b.dims, pos, q, b.smooth, 100).unwrap();
            twin.install(&mut ts, &palette);
            twin.edit_regional(edits.clone(), &mut ts, &palette, None);
            // (the octants its design fills and the twin ends with, held all along by the edited nodes drawn)
            let lost = |e: &ObjectTreeEntry| {
                let r = e.regional.as_deref().unwrap();
                let mut lost = Vec::new();
                for k in 1..=e.r_level {
                    for &key in r.edited[k as usize].iter().filter(|key| r.known[k as usize].contains(key)) {
                        let Some((d, _)) = content_of(sample(g.as_ref(), dims, k, key)) else { continue };
                        let have = e.content_here(k, key).unwrap_or(NodeContent::Empty);
                        let end = twin.content_here(k, key).unwrap_or(NodeContent::Empty);
                        lost.extend((0..8).filter(|&o| octant_holds(&d, o) && octant_holds(&end, o) && !octant_holds(&have, o)).map(|o| (k, key.coords(), o)));
                    }
                }
                lost
            };
            let (n, t) = (edits.len(), std::time::Instant::now());
            e.edit_regional(edits, &mut store, &palette, Some(&pool));
            let (first, waiting) = (t.elapsed().as_secs_f64() * 1e3, e.regional.as_deref().unwrap().redo.len());
            assert!(lost(&e).is_empty(), "{name}: octants lost at once: {:?}", lost(&e).len());
            let (mut worst, mut frames, t) = (0.0f64, 0, std::time::Instant::now());
            while !e.regional.as_deref().unwrap().redo.is_empty() {
                assert!(t.elapsed().as_secs() < 60, "{name}: the edit never drawn");
                let f = std::time::Instant::now();
                for reply in pool.replies() {
                    e.receive(reply.nodes);
                }
                e.redo_regional(&mut store, &palette, Some(&pool));
                worst = worst.max(f.elapsed().as_secs_f64() * 1e3);
                frames += 1;
                assert!(lost(&e).is_empty(), "{name}: octants lost while it waits: {:?}", lost(&e).len());
                std::thread::yield_now();
            }
            eprintln!("{name}: {n} bricks edited, {waiting} waiting; the edit {first:.1} ms, {frames} looks of {worst:.1} ms at most");
            settle(&mut e, &mut store);
            assert!(lost(&e).is_empty(), "{name}: octants lost: {:?}", lost(&e).len());
            let r = e.regional.as_deref().unwrap();
            assert!(r.design_asked.is_empty() && r.design_want.is_empty());
            assert_eq!(r.edited[0].len(), n, "every brick edited");
        }
    }

    /// A blast in a wall of `fortress` seen from 4 m, the eye standing still (Yohan, 05/12: a crisp coarse cube stayed in the hole): no
    /// node drawn with matter lies wholly inside the crater once the edit is drawn, frames going on as `tp-app`'s do.
    #[test]
    fn a_blasted_wall_keeps_no_coarse_node_in_its_hole_while_the_eye_stands_still() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            eprintln!("the oracle's scenes not found: skipped");
            return;
        }
        let loaded = tp_scene::load_scene("fortress", &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let f = tp_scene::build_scene_objects(&loaded).unwrap().into_iter().find(|o| o.id == "fortress").unwrap();
        let (g, dims, palette) = (f.generator.clone(), IVec3::from_array(f.dims), loaded.palette.clone());
        // (a wall: the first matter along +z through its middle, 2 m up; the blast 40 cm into it, 65 cm round, the eye 4 m out)
        let (x, y) = (dims.x / 2, 200);
        let z0 = (0..dims.z).find(|&z| g.at(x, y, z) != 0).expect("a wall");
        let eye = [x as f64, y as f64, z0 as f64 - 400.0];
        let (detail, reach) = (crate::tree_lod::DEFAULT_DETAIL_RAD, 300.0);
        let pool = SamplerPool::new().unwrap();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut e = ObjectTreeEntry::prepare_built(f, 1, &palette).unwrap();
        e.install(&mut store, &palette);
        // (frames as `ObjectTrees::update` makes them: the replies placed, the edits whose designs came drawn, the selection)
        let frames = |e: &mut ObjectTreeEntry, store: &mut BrickTree| {
            let t = std::time::Instant::now();
            loop {
                for reply in pool.replies() {
                    e.receive(reply.nodes);
                }
                if e.regional.as_deref().is_some_and(|r| !r.redo.is_empty() && r.short) {
                    e.redo_regional(store, &palette, Some(&pool));
                }
                e.select_until(store, eye, detail, reach, &palette, Some(&pool), None, &mut usize::MAX.clone(), &mut usize::MAX.clone());
                let r = e.regional.as_deref().unwrap();
                if r.inflight == 0 && !r.short && r.redo.is_empty() {
                    return;
                }
                assert!(t.elapsed().as_secs() < 60, "{} requests in flight, {} edits waiting", r.inflight, r.redo.len());
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        frames(&mut e, &mut store);
        // (the blast at the middle of the nearest leaf drawn as one matter, of 64 cm or more: the wall's inside, drawn whole, never
        // divided; 65 cm round)
        let mut leaves = vec![(e.root, e.r_level, BrickKey::new(0, 0, 0))];
        let mut best: Option<(f64, [f64; 3])> = None;
        while let Some((id, k, key)) = leaves.pop() {
            let size = (16u64 << k) as f64;
            let lo = key.coords().map(|v| v as f64 * size);
            if store.child[id] != 0 {
                let [bx, by, bz] = key.coords();
                leaves.extend(OCT.iter().enumerate().map(|(o, &[ox, oy, oz])| {
                    (store.child[id] as usize + o, k - 1, BrickKey::new(2 * bx + ox, 2 * by + oy, 2 * bz + oz))
                }));
            } else if k >= 2 && store.kind[id] > 0 {
                let mid = lo.map(|v| v + size * 0.5);
                let d = (0..3).map(|a| (mid[a] - eye[a]).powi(2)).sum::<f64>().sqrt();
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, mid));
                }
            }
        }
        let (d, c) = best.expect("a leaf of one matter near the eye");
        const R: f64 = 65.0;
        // (the leaves drawn with matter wholly inside the sphere)
        let inside = |e: &ObjectTreeEntry, store: &BrickTree| {
            let mut out = Vec::new();
            let mut stack = vec![(e.root, e.r_level, BrickKey::new(0, 0, 0))];
            while let Some((id, k, key)) = stack.pop() {
                let size = (16u64 << k) as f64;
                let lo = key.coords().map(|v| v as f64 * size);
                let far = (0..3).map(|a| (lo[a] - c[a]).abs().max((lo[a] + size - c[a]).abs()).powi(2)).sum::<f64>().sqrt();
                let near = (0..3).map(|a| (c[a] - c[a].clamp(lo[a], lo[a] + size)).powi(2)).sum::<f64>().sqrt();
                if near > R {
                    continue;
                }
                let first = store.child[id];
                if first == 0 {
                    if far < R && store.kind[id] != 0 {
                        out.push((k, key.coords(), store.kind[id]));
                    }
                    continue;
                }
                let [bx, by, bz] = key.coords();
                for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                    stack.push((first as usize + o, k - 1, BrickKey::new(2 * bx + ox, 2 * by + oy, 2 * bz + oz)));
                }
            }
            out
        };
        // (the blast: every level-0 brick it reaches, its cells within the sphere emptied)
        let mut edits = Vec::new();
        let (lo, hi) = (c.map(|v| ((v - R) / 16.0).floor() as u32), c.map(|v| ((v + R) / 16.0).floor() as u32));
        for bz in lo[2]..=hi[2] {
            for by in lo[1]..=hi[1] {
                for bx in lo[0]..=hi[0] {
                    let key = BrickKey::new(bx, by, bz);
                    let tp_voxel::RegionalBrick::Cells(mut cells) = tp_voxel::regional_brick(g.as_ref(), dims, key, true) else { continue };
                    let mut n = 0;
                    for (i, m) in cells.iter_mut().enumerate() {
                        let p = [bx as usize * 16 + (i & 15), by as usize * 16 + ((i >> 4) & 15), bz as usize * 16 + (i >> 8)];
                        if *m != 0 && (0..3).map(|a| (p[a] as f64 + 0.5 - c[a]).powi(2)).sum::<f64>() < R * R {
                            *m = 0;
                            n += 1;
                        }
                    }
                    if n > 0 {
                        edits.push((key, uniform_of_cells(cells)));
                    }
                }
            }
        }
        assert!(!edits.is_empty(), "the blast reaches the wall");
        // (the nodes of the tree, by level)
        let nodes = |e: &ObjectTreeEntry, store: &BrickTree| {
            let mut n = vec![0usize; e.r_level as usize + 1];
            let mut stack = vec![(e.root, e.r_level)];
            while let Some((id, k)) = stack.pop() {
                n[k as usize] += 1;
                if store.child[id] != 0 {
                    stack.extend((0..8).map(|o| (store.child[id] as usize + o, k - 1)));
                }
            }
            n
        };
        e.edit_regional(edits, &mut store, &palette, Some(&pool));
        frames(&mut e, &mut store);
        let left = inside(&e, &store);
        let still = nodes(&e, &store);
        // (the same eye, looked at afresh: what the selection wants after the edit)
        e.last_eye = None;
        frames(&mut e, &mut store);
        let fresh = nodes(&e, &store);
        eprintln!("the blast {d:.0} cm from the eye, at {c:?}; nodes by level, the eye still {still:?}, afresh {fresh:?}; inside: {left:?}");
        assert!(left.is_empty(), "{} nodes with matter inside the crater: {left:?}", left.len());
        assert_eq!(still, fresh, "the tree the eye standing still keeps is the one it wants after the edit");
    }

    /// Where the load of a regional object's tree goes (`cargo test --release -p tp-render --lib where_a_regional_load_goes -- --ignored
    /// --nocapture`, `TP_REGIONAL_SCENE`, default `fortress`): its tree settled from the scene's camera at `tp-app`'s detail, its requests
    /// answered as fast as the samplers go (no frame's budget), then each
    /// node it knows sampled again on one thread, by level.
    #[test]
    #[ignore]
    fn where_a_regional_load_goes() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let name = std::env::var("TP_REGIONAL_SCENE").unwrap_or_else(|_| "fortress".into());
        // (`tp-app`'s detail: half the default angle)
        let detail = crate::tree_lod::DEFAULT_DETAIL_RAD * 0.5;
        let loaded = tp_scene::load_scene(&name, &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let palette = loaded.palette.clone();
        let cam = crate::renderer::Camera::from_scene(&loaded, None);
        let t = std::time::Instant::now();
        let built: Vec<_> = tp_scene::build_scene_objects(&loaded).unwrap().into_iter().filter(|o| o.regional).collect();
        eprintln!("{name}: {} regional objects built in {:.1} ms", built.len(), t.elapsed().as_secs_f64() * 1e3);
        let pool = SamplerPool::new().unwrap();
        for (i, f) in built.into_iter().enumerate() {
            let (id, pos, q) = (f.id.clone(), DVec3::from_array(f.position), f.rotation);
            let eye = (q.inverse() * (DVec3::from_array(cam.eye) - pos) * 100.0).to_array();
            let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            let t = std::time::Instant::now();
            let mut e = ObjectTreeEntry::prepare_built(f, 1 + i as u64, &palette).unwrap();
            e.install(&mut store, &palette);
            let made = t.elapsed().as_secs_f64() * 1e3;
            let (t, mut frames) = (std::time::Instant::now(), 0);
            loop {
                for reply in pool.replies() {
                    e.receive(reply.nodes);
                }
                e.select(&mut store, eye, detail, 300.0, &palette, Some(&pool));
                frames += 1;
                let r = e.regional.as_deref().unwrap();
                if r.inflight == 0 && !r.short {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let settled = t.elapsed().as_secs_f64() * 1e3;
            let r = e.regional.as_deref().unwrap();
            let dims = IVec3::from_array(e.dims);
            let mut by_level = Vec::new();
            for k in 0..=e.r_level {
                let t = std::time::Instant::now();
                for &key in &r.known[k as usize] {
                    std::hint::black_box(sample(r.generator.as_ref(), dims, k, key));
                }
                by_level.push((k, r.known[k as usize].len(), t.elapsed().as_secs_f64() * 1e3));
            }
            eprintln!("{id}: root {made:.1} ms; settled in {settled:.0} ms, {frames} frames, {} nodes received", r.received);
            for (k, n, ms) in by_level {
                if n > 0 {
                    eprintln!("    level {k}: {n} nodes, {ms:.1} ms on one thread ({:.3} ms each)", ms / n as f64);
                }
            }
        }
    }

    /// Where the first selection of a scene's ordinary objects goes (B2: `test-castle`'s first upload, 2.9 s in `tp-app`): each object's
    /// first `select` from the scene's camera at `tp-app`'s detail (half the default angle, 3 m of fine reach), its detailed nodes, and
    /// what their normals cost on one thread. `cargo test --release -p tp-render --lib where_the_first_selection_goes -- --ignored
    /// --nocapture`, the scene in `TP_REGIONAL_SCENE` (default `test-castle`).
    #[test]
    #[ignore]
    fn where_the_first_selection_goes() {
        use rayon::prelude::*;
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let name = std::env::var("TP_REGIONAL_SCENE").unwrap_or_else(|_| "test-castle".into());
        let loaded = tp_scene::load_scene(&name, &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let palette = loaded.palette.clone();
        let cam = crate::renderer::Camera::from_scene(&loaded, None);
        let cache = tp_scene::VolumeCache::default();
        let (detail, reach) = (crate::tree_lod::DEFAULT_DETAIL_RAD * 0.5, 300.0);
        // (twice: the selection as it was, then with the normals of its bricks made first on all threads)
        for first in [false, true] {
            let mut built: Vec<_> = tp_scene::build_scene_objects(&loaded).unwrap().into_iter().filter(|o| !o.regional).collect();
            let t = std::time::Instant::now();
            tp_scene::materialize_all(&mut built, Some(&cache));
            let volumes = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            let mut made: Vec<ObjectTreeEntry> =
                built.into_par_iter().enumerate().filter_map(|(i, o)| ObjectTreeEntry::prepare_built(o, 1 + i as u64, &palette)).collect();
            let pyramids = t.elapsed().as_secs_f64() * 1e3;
            let local = |e: &ObjectTreeEntry| {
                let q = DQuat::from_xyzw(e.rotation[0], e.rotation[1], e.rotation[2], e.rotation[3]);
                (q.inverse() * (DVec3::from_array(cam.eye) - DVec3::from_array(e.position)) * 100.0).to_array()
            };
            let t = std::time::Instant::now();
            if first {
                made.par_iter_mut().for_each(|e| e.make_wanted_normals(local(e), detail, reach, &palette));
            }
            let normals_first = t.elapsed().as_secs_f64() * 1e3;
            let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            let (mut all, mut rows) = (0.0, Vec::new());
            for mut e in made {
                e.install(&mut store, &palette);
                let eye = local(&e);
                let kept = |e: &ObjectTreeEntry| e.level0_normals.len() + e.levels.iter().map(|l| l.normals.len()).sum::<usize>();
                let before = kept(&e);
                let t = std::time::Instant::now();
                e.select(&mut store, eye, detail, reach, &palette, None);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                // (made first: none made by the selection)
                assert!(!first || kept(&e) == before, "{}: {} bricks' normals made by the selection", e.id, kept(&e) - before);
                all += ms;
                // (its detailed nodes, and their normals made again on one thread)
                let (mut nodes, mut detailed, mut stack) = (0usize, Vec::new(), vec![(e.root, e.r_level, BrickKey::new(0, 0, 0))]);
                while let Some((id, k, key)) = stack.pop() {
                    nodes += 1;
                    if store.kind[id] < 0 {
                        detailed.push((k, key));
                    }
                    let c = store.child[id];
                    if c > 0 {
                        let [x, y, z] = key.coords();
                        for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                            stack.push((c as usize + o, k - 1, BrickKey::new(2 * x + ox, 2 * y + oy, 2 * z + oz)));
                        }
                    }
                }
                let t = std::time::Instant::now();
                for &(k, key) in &detailed {
                    std::hint::black_box(e.brick_normals_of(k, key, &palette));
                }
                let normals = t.elapsed().as_secs_f64() * 1e3;
                rows.push((ms, e.id.clone(), nodes, detailed.len(), normals));
            }
            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            let made_first = if first { " (normals made first)" } else { "" };
            eprintln!("{name}{made_first}: volumes {volumes:.0} ms, pyramids {pyramids:.0} ms, normals first {normals_first:.0} ms (all threads)");
            eprintln!("    first selection {all:.0} ms on one thread");
            for (ms, id, nodes, detailed, normals) in rows.iter().take(8) {
                eprintln!("    {id}: {ms:.0} ms, {nodes} nodes, {detailed} detailed; their normals {normals:.0} ms on one thread");
            }
        }
    }

    /// The game's blast (`tp-app`'s tool: 65 cm, force 1 600) in a wall of `fortress`, from 4, 15 and 40 m, the eye standing still: the
    /// world breaks the wall over its steps, each step's edits drawn at a frame as `tp-app` draws them. No node is left drawn with matter
    /// where the world has none.
    #[test]
    fn the_games_blast_in_a_fortress_wall_leaves_no_node_where_the_world_has_no_matter() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            eprintln!("the oracle's scenes not found: skipped");
            return;
        }
        let loaded = tp_scene::load_scene("fortress", &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let palette = loaded.palette.clone();
        let (detail, reach) = (crate::tree_lod::DEFAULT_DETAIL_RAD, 300.0);
        let pool = SamplerPool::new().unwrap();
        let mut stale_all = Vec::new();
        for (serial, back) in [(1u64, 4.0f64), (2, 15.0), (3, 40.0)] {
            let f = tp_scene::build_scene_objects(&loaded).unwrap().into_iter().find(|o| o.id == "fortress").unwrap();
            let (pos, q) = (DVec3::from_array(f.position), f.rotation);
            let mut w = tp_world::VoxelWorld::from_loaded_scene(&loaded);
            let oid = w.objects.iter().find(|(_, o)| o.name == "fortress").map(|(id, _)| id).unwrap();
            // (a wall: what a ray from the scene's camera meets on the fortress)
            let (lo, hi) = w.objects[oid].world_aabb();
            let mid = (lo + hi) * 0.5;
            let from = DVec3::new(mid.x, lo.y + 2.0, lo.z - back);
            let hit = w.raycast(from, DVec3::Z, back + 60.0).expect("the fortress's wall");
            let eye_w = hit.point - DVec3::Z * back;
            let eye = (q.inverse() * (eye_w - pos) * 100.0).to_array();
            w.focus = eye_w;
            let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            let mut e = ObjectTreeEntry::prepare_built(f, serial, &palette).unwrap();
            e.install(&mut store, &palette);
            let frame = |e: &mut ObjectTreeEntry, store: &mut BrickTree| {
                for reply in pool.replies() {
                    if e.regional.as_deref().unwrap().serial == reply.serial {
                        e.receive(reply.nodes);
                    }
                }
                if e.regional.as_deref().is_some_and(|r| !r.redo.is_empty() && r.short) {
                    e.redo_regional(store, &palette, Some(&pool));
                }
                e.select_until(store, eye, detail, reach, &palette, Some(&pool), None, &mut usize::MAX.clone(), &mut usize::MAX.clone());
            };
            let settle = |e: &mut ObjectTreeEntry, store: &mut BrickTree| {
                let t = std::time::Instant::now();
                loop {
                    frame(e, store);
                    let r = e.regional.as_deref().unwrap();
                    if r.inflight == 0 && !r.short && r.redo.is_empty() {
                        return;
                    }
                    assert!(t.elapsed().as_secs() < 60, "{back} m: {} requests in flight, {} edits waiting", r.inflight, r.redo.len());
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            };
            settle(&mut e, &mut store);
            w.apply_command(tp_world::Command::Explode { center: hit.point, radius_m: 0.65, force: 1600.0, ignite: false, seed: 7 });
            for _ in 0..180 {
                w.step(tp_world::FIXED_DT);
                for (id, keys) in w.take_regional_edits() {
                    if id == oid {
                        let bricks = w.brick_contents(oid, &keys);
                        e.edit_regional(bricks, &mut store, &palette, Some(&pool));
                    }
                }
                frame(&mut e, &mut store);
            }
            settle(&mut e, &mut store);
            // (the leaves drawn with matter within 3 m of the blast whose box holds none in the world: each of its bricks known empty, or
            // its design's classification empty)
            let o = &w.objects[oid];
            let part = o.regional.as_deref().unwrap();
            let c = (q.inverse() * (hit.point - pos) * 100.0).to_array();
            let mut reg = part.regional.clone();
            let mut stack = vec![(e.root, e.r_level, BrickKey::new(0, 0, 0))];
            let mut stale = Vec::new();
            while let Some((id, k, key)) = stack.pop() {
                let size = (16u64 << k) as f64;
                let lo = key.coords().map(|v| v as f64 * size);
                let near = (0..3).map(|a| (c[a] - c[a].clamp(lo[a], lo[a] + size)).powi(2)).sum::<f64>().sqrt();
                if near > 300.0 {
                    continue;
                }
                let first = store.child[id];
                if first != 0 {
                    let [bx, by, bz] = key.coords();
                    for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                        stack.push((first as usize + o, k - 1, BrickKey::new(2 * bx + ox, 2 * by + oy, 2 * bz + oz)));
                    }
                    continue;
                }
                if store.kind[id] == 0 {
                    continue;
                }
                let n = 1u32 << k;
                let [bx, by, bz] = key.coords().map(|v| v * n);
                let mut matter = false;
                'b: for z in bz..bz + n {
                    for y in by..by + n {
                        for x in bx..bx + n {
                            let b = BrickKey::new(x, y, z);
                            if (x * 16) as i32 >= e.dims[0] || (y * 16) as i32 >= e.dims[1] || (z * 16) as i32 >= e.dims[2] {
                                continue;
                            }
                            let holds = if reg.is_known(b) { o.volume.has_brick(b) } else { reg.may_hold(&o.volume, b) };
                            if holds {
                                matter = true;
                                break 'b;
                            }
                        }
                    }
                }
                if !matter {
                    stale.push((k, key.coords(), store.kind[id]));
                }
            }
            let r = e.regional.as_deref().unwrap();
            eprintln!(
                "{back} m: {} bricks edited; leaves with matter where the world has none: {stale:?}",
                r.edited[0].len()
            );
            stale_all.extend(stale.into_iter().map(|s| (back, s)));
        }
        assert!(stale_all.is_empty(), "{} nodes with matter where the world has none: {stale_all:?}", stale_all.len());
    }

    /// A player's construction (no design) edited before its tree exists, its bricks given back compressed and drawn from them: the same
    /// tree, cell for cell, as an ordinary volume of the same cells (the oracle's `structures.test.mjs`, "a structure edited before its
    /// tree exists").
    #[test]
    fn a_construction_draws_as_an_ordinary_volume_of_its_cells() {
        let dims = [1024, 512, 1024];
        let empty: Arc<dyn VoxelGenerator + Send + Sync> = Arc::new(tp_voxel::EmptyGenerator);
        let mut reg = tp_voxel::RegionalVolume::new(IVec3::from_array(dims), empty.clone(), std::iter::empty());
        let mut full = SparseVolume::new(IVec3::from_array(dims));
        for z in 90..110 {
            for y in 0..120 {
                for x in 200..400 {
                    reg.set(x, y, z, 19);
                    full.set(x, y, z, 19);
                }
            }
        }
        for z in 100..300 {
            for y in 0..6 {
                for x in 100..500 {
                    reg.set(x, y, z, 3);
                    full.set(x, y, z, 3);
                }
            }
        }
        // (compressed and read back, as after the focus left it)
        reg.evict(|_| false);
        let mut keys: Vec<BrickKey> = reg.regional.edited.iter().copied().collect();
        keys.sort_unstable();
        let bricks: Vec<(BrickKey, NodeContent)> = keys
            .iter()
            .map(|&k| {
                let mut cells = Box::new([0u8; BRICK_CELLS]);
                decode_brick_rle(&reg.regional.stored[&k], &mut cells);
                (k, uniform_of_cells(cells))
            })
            .collect();
        let palette = Palette::new();
        let eye = [700.0, 400.0, 900.0];
        let mut sa = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut a = ObjectTreeEntry::prepare_regional("s".into(), empty, dims, [0.0; 3], DQuat::IDENTITY, None, 1).unwrap();
        a.install(&mut sa, &palette);
        a.edit_regional(bricks, &mut sa, &palette, None);
        a.select(&mut sa, eye, 0.0025, 0.0, &palette, None);
        let mut sb = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut b = ObjectTreeEntry::from_volume("s".into(), full, [0.0; 3], DQuat::IDENTITY, None, &mut sb, &palette).unwrap();
        b.select(&mut sb, eye, 0.0025, 0.0, &palette, None);
        assert_eq!(a.r_level, b.r_level);
        let cell = |t: &BrickTree, mut id: usize, mut k: u8, x: i32, y: i32, z: i32| -> i32 {
            loop {
                if t.child[id] != 0 && k > 0 {
                    let o = ((x >> (k + 3)) & 1) + 2 * ((y >> (k + 3)) & 1) + 4 * ((z >> (k + 3)) & 1);
                    id = t.child[id] as usize + o as usize;
                    k -= 1;
                } else if t.kind[id] >= 0 {
                    return t.kind[id];
                } else {
                    return t.bricks[&id][(((x >> k) & 15) + 16 * ((y >> k) & 15) + 256 * ((z >> k) & 15)) as usize] as i32;
                }
            }
        };
        let mut wrong = 0;
        for z in (0..400).step_by(5) {
            for y in (0..200).step_by(4) {
                for x in (0..600).step_by(5) {
                    if cell(&sa, a.root, a.r_level, x, y, z) != cell(&sb, b.root, b.r_level, x, y, z) {
                        wrong += 1;
                    }
                }
            }
        }
        assert_eq!(wrong, 0, "cells drawn otherwise than the ordinary volume's");
        eprintln!("nodes: construction {}, ordinary {}", sa.count, sb.count);
        assert!(sa.count > 64 && sb.count > 64, "both trees refined near the eye: {} and {} nodes", sa.count, sb.count);
    }

    /// A regional tree gives back the level-0 bricks it sampled far from the eye (`ObjectTrees.update`: past 4 096 known, beyond
    /// `2 / detail + 16` voxels), its edited ones compressed: sampled again, or brought back as edited, when the eye comes back.
    #[test]
    fn a_regional_tree_gives_back_what_it_sampled_far_from_the_eye() {
        // (mixed matter everywhere under 128: every node has children)
        let g: Arc<dyn VoxelGenerator + Send + Sync> =
            Arc::new(tp_voxel::FnGenerator(|x: i32, y: i32, z: i32| if y < 128 && (x / 3 + y / 5 + z / 7) % 2 == 0 { 3 } else { 0 }));
        let dims = [1024, 128, 1024];
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut e = ObjectTreeEntry::prepare_regional("r".into(), g.clone(), dims, [0.0; 3], DQuat::IDENTITY, None, 1).unwrap();
        e.install(&mut store, &palette);
        let (a, b, detail) = ([100.0, 140.0, 100.0], [900.0, 140.0, 900.0], 0.005);
        e.select(&mut store, a, detail, 0.0, &palette, None);
        let r = e.regional.as_deref().unwrap();
        let near_a = r.known[0].len();
        assert!(near_a > EVICT_KNOWN, "{near_a} bricks sampled near the eye");
        assert_eq!(r.evicted, 0, "nothing given back while it knew fewer");
        // (a brick near the first eye edited by the world)
        let key = *r.known[0].iter().find(|&&k| e.volume.has_brick(k)).unwrap();
        e.edit_regional(vec![(key, NodeContent::Uniform(9))], &mut store, &palette, None);
        // The eye far away: what the first pass sampled is given back, the edited brick kept compressed.
        e.select(&mut store, b, detail, 0.0, &palette, None);
        let r = e.regional.as_deref().unwrap();
        assert!(r.evicted as usize >= near_a, "{} given back of {near_a}", r.evicted);
        assert!(!r.known[0].contains(&key) && r.stored.contains_key(&key) && r.edited[0].contains(&key));
        assert!(!e.volume.has_brick(key), "its cells out of the tree's volume");
        let reach = evict_reach(detail, 0.0);
        for k in r.known[0].iter() {
            let lo = [k.bx() as f64 * 16.0, k.by() as f64 * 16.0, k.bz() as f64 * 16.0];
            assert!(box_distance(b, lo, [lo[0] + 16.0, lo[1] + 16.0, lo[2] + 16.0]) < reach, "{:?} kept far from the eye", k.coords());
        }
        // Back near the first eye: the edited brick as the world wrote it, the others sampled again as the sampler gives them.
        e.select(&mut store, a, detail, 0.0, &palette, None);
        let r = e.regional.as_deref().unwrap();
        assert!(r.known[0].contains(&key) && !r.stored.contains_key(&key));
        assert_eq!(e.content_here(0, key), Some(NodeContent::Uniform(9)), "the edited brick brought back");
        let d = IVec3::from_array(dims);
        let mut checked = 0;
        for &k in r.known[0].iter().filter(|&&k| k != key).take(64) {
            let want = crate::regional_trees::content_of(sample(g.as_ref(), d, 0, k)).map(|(c, _)| c);
            assert_eq!(e.content_here(0, k).filter(|c| !matches!(c, NodeContent::Empty)), want.filter(|c| !matches!(c, NodeContent::Empty)));
            checked += 1;
        }
        assert!(checked > 0);
        // (the node showing the edited brick: its cells the world's)
        let id = e.find(&store, 0, key).expect("the edited brick drawn again");
        assert_eq!(store.kind[id], 9);
    }

    /// A level-0 node still drawn after its brick was given back (the selection keeps a node's children past the bricks' reach) and
    /// drawn again beside an edit: sampled again, never drawn as air.
    #[test]
    fn a_brick_given_back_but_still_drawn_stays_drawn_beside_an_edit() {
        let g: Arc<dyn VoxelGenerator + Send + Sync> =
            Arc::new(tp_voxel::FnGenerator(|x: i32, y: i32, z: i32| if y < 128 && (x / 3 + y / 5 + z / 7) % 2 == 0 { 3 } else { 0 }));
        let dims = [1024, 128, 1024];
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut e = ObjectTreeEntry::prepare_regional("r".into(), g.clone(), dims, [0.0; 3], DQuat::IDENTITY, None, 1).unwrap();
        e.install(&mut store, &palette);
        let detail = 0.005;
        e.select(&mut store, [100.0, 140.0, 100.0], detail, 0.0, &palette, None);
        assert!(e.regional.as_deref().unwrap().known[0].len() > EVICT_KNOWN);
        // (the eye 5 m along x: the first region's bricks past the reach given back, their nodes still kept)
        e.select(&mut store, [600.0, 140.0, 100.0], detail, 0.0, &palette, None);
        let r = e.regional.as_deref().unwrap();
        assert!(r.evicted > 0);
        let drawn: Vec<(BrickKey, usize)> = (0..64u32)
            .flat_map(|x| (0..8u32).flat_map(move |y| (0..64u32).map(move |z| BrickKey::new(x, y, z))))
            .filter(|k| !r.known[0].contains(k) && !r.edited[0].contains(k))
            .filter_map(|k| e.find(&store, 0, k).map(|id| (k, id)))
            .filter(|&(_, id)| store.kind[id] < 0)
            .collect();
        assert!(!drawn.is_empty(), "nodes drawn whose bricks were given back");
        let (key, id) = drawn[drawn.len() / 2];
        let before = store.bricks[&id].clone();
        // (its neighbour edited: the nodes around it drawn again)
        let n = BrickKey::new(key.bx() + 1, key.by(), key.bz());
        e.edit_regional(vec![(n, NodeContent::Uniform(9))], &mut store, &palette, None);
        let id = e.find(&store, 0, key).expect("still drawn");
        assert!(store.kind[id] < 0, "drawn again as air");
        assert_eq!(store.bricks[&id], before, "drawn again as the sampler gives it");
    }

    /// A keep of `test-castle` drawn as a regional object: its root sampled at load and nothing else, its nodes asked of the samplers
    /// as an eye comes near (each node placed the sampler's, `sample_node`: the oracle's to the cell, `regional_oracle.rs`), level-0
    /// bricks among them; a brick of it emptied by the world reduced up through its ancestors, the nodes showing them changed.
    #[test]
    fn a_regional_tree_samples_its_nodes_where_the_eye_wants_them() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            eprintln!("the oracle's scenes not found: skipped");
            return;
        }
        let loaded = tp_scene::load_scene("test-castle", &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let built = tp_scene::build_scene_objects(&loaded).unwrap();
        let keep = built.into_iter().find(|o| o.id == "keep-stones").unwrap();
        assert!(keep.regional);
        let (g, dims) = (keep.generator.clone(), keep.dims);
        let palette = loaded.palette.clone();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut e = ObjectTreeEntry::prepare_built(keep, 1, &palette).unwrap();
        e.install(&mut store, &palette);
        let r = e.regional.as_deref().unwrap();
        assert_eq!(r.known.iter().map(|k| k.len()).sum::<usize>(), 1, "its root alone at load");
        // (the eye at a corner of its top, 30 cm away: the nodes there wanted down to level 0)
        let eye = [-30.0, dims[1] as f64 + 30.0, -30.0];
        let pool = SamplerPool::new().unwrap();
        for _ in 0..2000 {
            for reply in pool.replies() {
                e.receive(reply.nodes);
            }
            e.select(&mut store, eye, 0.003, 0.0, &palette, Some(&pool));
            if e.regional.as_deref().unwrap().inflight == 0 && !e.regional.as_deref().unwrap().short {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let r = e.regional.as_deref().unwrap();
        assert_eq!(r.inflight, 0, "every request back");
        assert!(r.received > 64 && !r.known[0].is_empty(), "{} nodes received, {} bricks", r.received, r.known[0].len());
        let all: usize = (dims[0] as usize).div_ceil(16) * (dims[1] as usize).div_ceil(16) * (dims[2] as usize).div_ceil(16);
        assert!(r.known[0].len() * 10 < all, "{} of {all} bricks sampled", r.known[0].len());
        // (each node known the sampler's)
        let d = IVec3::from_array(dims);
        for k in 0..=e.r_level {
            for &key in r.known[k as usize].iter().take(40) {
                let want = crate::regional_trees::content_of(crate::regional_trees::sample(g.as_ref(), d, k, key)).map(|(c, _)| c);
                let have = e.content_here(k, key);
                assert_eq!(have.is_some(), want.is_some(), "level {k} {:?}", key.coords());
                if let (Some(h), Some(w)) = (have, want) {
                    assert!(h == w || (matches!(w, NodeContent::Empty) && matches!(h, NodeContent::Empty)), "level {k} {:?}", key.coords());
                }
            }
        }
        // An edit: a brick with matter emptied, its parent reduced again without it.
        let key = *r.known[0].iter().find(|&&k| e.volume.has_brick(k)).unwrap();
        let parent = BrickKey::new(key.bx() >> 1, key.by() >> 1, key.bz() >> 1);
        let before = e.content_here(1, parent);
        e.edit_regional(vec![(key, NodeContent::Empty)], &mut store, &palette, None);
        let r = e.regional.as_deref().unwrap();
        assert!(r.edited[0].contains(&key) && r.edited[1].contains(&parent) && r.known[1].contains(&parent));
        assert_eq!(e.content_here(0, key), None, "the brick emptied");
        assert_ne!(e.content_here(1, parent), before, "its parent reduced without it");
    }

    /// Removing an object via `swap_remove` shifts packed `slot_offsets` for remaining objects;
    /// `slots_layout_dirty` must be raised and `slot_data` repacked even when no surviving entry
    /// has `slots_dirty == true`.
    #[test]
    fn remove_by_id_marks_slots_layout_dirty_and_repacks_slots() {
        let Some(ctx) = crate::GpuContext::for_tests() else {
            return;
        };
        let palette = Palette::new();
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut objs = SceneObjectsGpu::new(&ctx.device);

        let make_box = |w: i32, h: i32, d: i32, m: u8| {
            let mut v = SparseVolume::new(IVec3::new(w, h, d));
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        v.set(x, y, z, m);
                    }
                }
            }
            v
        };

        assert!(objs.upsert_volume("a".into(), make_box(32, 32, 32, 1), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], None, &mut store, &palette));
        assert!(objs.upsert_volume("b".into(), make_box(16, 16, 16, 2), [2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], None, &mut store, &palette));
        assert!(objs.upsert_volume("c".into(), make_box(48, 48, 48, 3), [4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], None, &mut store, &palette));
        objs.update(&mut store, [0.0, 2.0, 6.0], 0.002, 300.0, &palette, &ctx.device, &ctx.queue);
        assert!(!objs.slots_layout_dirty);
        assert!(objs.entries.iter().all(|e| !e.slots_dirty));

        let c_slots_before = objs.entries.iter().find(|e| e.id == "c").unwrap().slots.clone();
        assert!(objs.remove_by_id("a", &mut store));
        assert!(objs.slots_layout_dirty, "remove_by_id must flag slots_layout_dirty");
        objs.update(&mut store, [0.0, 2.0, 6.0], 0.002, 300.0, &palette, &ctx.device, &ctx.queue);
        assert!(!objs.slots_layout_dirty);
        // After swap_remove(0), "c" moved to index 0 -> its slots must occupy `slot_data[0..len]`.
        assert_eq!(objs.entries[0].id, "c");
        assert_eq!(&objs.slot_data[..c_slots_before.len()], &c_slots_before[..]);
    }
}
