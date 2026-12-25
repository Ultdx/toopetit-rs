//! Continuous per-pixel LOD terrain brick tree (`tree-lod.ts` + `planner.ts:syncNodes` parity).
//!
//! Owns the shared [`BrickTree`] node store (shared by terrain and objects), toroidal terrain root
//! window, GPU node/mask/root/coord/asked buffers, and synchronous/batched terrain node generation
//! through [`GpuTerrainGen`] (with full scatter variant stamping and CPU fallback).

use std::collections::VecDeque;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use tp_math::IVec3;
use tp_scene::scatter::{VariantCells, VariantGrid};
use tp_scene::{Plant, Prefab, TerrainChunkJob, TerrainSpec};
use tp_voxel::{
    BRICK_CELLS, BrickTree, KnownSummary, NORMAL_BYTES, PackedCells, Palette, SparseVolume, brick_normals,
    clear_around, occupancy,
};

use crate::atlas::BrickAtlas;
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::shaders::ShaderLibrary;
use crate::terrain_edits::deepest_node;
use crate::terrain_gen::{
    GpuNodeCarve, GpuNodeInstance, GpuTerrainGen, NODE_NORMAL_BYTES, NearWords, near_words,
};

/// Hashed readback table size for nodes requested finer by view rays (`TREE_ASKED` in WGSL).
pub const TREE_ASKED_WORDS: usize = 16_384;
/// The atlas's rows the generator leaves for the nodes waiting for one (`planner.ts`: 256).
const EDIT_ROWS: usize = 256;
/// How long a parent whose scattered objects are being built is left before it is asked again.
const DEFER_MS: u128 = 100;
/// The bytes of near variants sent to the generator in a frame at most: a forest's at once froze the frame that entered it.
const PAGE_MOST: usize = 4 * 1024 * 1024;
/// The nodes whose cells are packed at once, at most, on the background threads, and those that take them in a frame.
const PACKED_AT_ONCE: usize = 4096;
const PACKED_A_FRAME: usize = 1024;
/// The coarsest level whose nodes stamp the scattered objects (cells of 1.28 m): past it the scatter's regions to place would be millions
/// for a view of 14 km, and the trees are drawn as their canopy instead (`RenderOptions::far_canopy`).
pub const STAMPED_MOST: u8 = 7;
/// How many times coarser the nodes out of the view are drawn at most, the atlas short of rows (`RenderTreeLod::unseen`), and how far
/// the eye's surroundings stay as they are (voxels): what a turn of the head shows at once.
const UNSEEN_COARSER: f64 = 4.0;
/// The ask and want queues' entries read a frame at most, past the warm-up.
const WANT_SCAN: usize = 4096;
/// The parents a frame leaves for later at most while it looks for those whose children can be made now, and how long one waits before its plants' places are
/// asked for again (they may have been let go meanwhile).
const LATE_MOST: usize = 256;
/// The time a frame looks for them at most.
const LOOK_FOR: std::time::Duration = std::time::Duration::from_micros(700);
const ASK_AGAIN_MS: u128 = 1000;
const UNSEEN_FROM: f64 = 400.0;
mod near;
mod priority;
mod turn;
/// Default angular threshold factor (`TREE_DETAIL = 2.0` pixels at 890p, 48 deg vertical FOV).
pub const DEFAULT_DETAIL_RAD: f64 = 0.002003; // 2 * tan(24 deg) / 890 * 2.0

pub(crate) const OCT: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Exact camera frustum used during initial `warm_up` so only visible screen nodes + a tight
/// turn bubble are refined (eliminating off-screen horizon scatter waste).
#[derive(Clone, Copy, Debug)]
pub struct WarmFrustum {
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub fov_x: f64,
    pub fov_y: f64,
    pub sec_x: f64,
    pub sec_y: f64,
}

impl WarmFrustum {
    pub fn new(right: [f64; 3], up: [f64; 3], tan_half_fov: f64, aspect: f64) -> Self {
        let fov_y = tan_half_fov * 1.15;
        let fov_x = fov_y * aspect.max(0.5);
        Self {
            right,
            up,
            fov_x,
            fov_y,
            sec_x: (1.0 + fov_x * fov_x).sqrt(),
            sec_y: (1.0 + fov_y * fov_y).sqrt(),
        }
    }
}

/// The carves of a batch as the generator reads them (`force`: the node unknown, generated).
#[allow(clippy::type_complexity)]
fn carve_refs(c: &Option<Vec<Option<([i32; 256], [i32; 256])>>>) -> Option<Vec<Option<GpuNodeCarve<'_>>>> {
    c.as_ref().map(|v| v.iter().map(|o| o.as_ref().map(|(lo, hi)| GpuNodeCarve { lo, hi, force: true })).collect())
}

/// A walk of the tree under way (`tree-lod.ts:startWalk`): the eye, forward and thresholds it began with, its stack (node, stamp,
/// level, brick; a node freed meanwhile passed over) and the leaves that wanted children so far.
struct TreeWalk {
    eye_v: [f64; 3],
    forward: [f64; 3],
    split2: f64,
    join2: f64,
    buried_f: f64,
    unseen: f64,
    view: Option<WarmFrustum>,
    stack: Vec<(usize, u32, u8, i32, i32, i32)>,
    wants: Vec<priority::Request>,
    /// It let some nodes go.
    pruned: bool,
}

/// A walk that found nothing to make and nothing to let go, seen from there with that detail, and when it ended.
pub(crate) struct WalkedWhole {
    at: Instant,
    eye_v: [f64; 3],
    forward: [f64; 3],
    detail: [f64; 4],
}

/// How long after it another begins, nothing having changed (s): what the rays ask for is no older, and what they ask for finer is sent before any walk.
const WALK_RESTS: f64 = 0.25;

impl WalkedWhole {
    /// Seen from there still: to a voxel, and a fifth of a degree.
    fn holds(&self, eye_v: [f64; 3], forward: [f64; 3], detail: [f64; 4]) -> bool {
        let near = (0..3).all(|a| (self.eye_v[a] - eye_v[a]).abs() < 1.0) && (0..3).map(|a| self.forward[a] * forward[a]).sum::<f64>() > 1.0 - 6e-6;
        near && self.detail == detail && self.at.elapsed().as_secs_f64() < WALK_RESTS
    }
}

/// Priority score matching `tree-lod.ts:wantKey`.
#[inline]
pub fn want_key(apparent: f64, d: f64, detail: f64, behind: bool, unseen: bool) -> f64 {
    let gross = apparent > 4.0 * detail;
    let key = if gross {
        1024.0 * apparent / detail.max(1e-6)
    } else if unseen {
        4096.0 / (64.0 + d) / 256.0
    } else {
        4096.0 / (64.0 + d)
    };
    if behind { key * 0.25 } else { key }
}

/// What sets the wants a step too coarse to the eye (cells over twice the detail asked) before those whose cells are hardly seen already: over any
/// key of these.
const SEEN_COARSE: f64 = 100.0;

/// The least key of the wants the eye sees in blocks, cells over four times the detail asked ([`want_key`]).
const SEEN_BLOCKS: f64 = 4.0 * 1024.0;

/// What waits for a region of plants to be placed, the most pressing first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Need {
    /// A node the eye sees in blocks, or an edit under way.
    Now,
    /// One it sees too coarse, by a step or two.
    Next,
    /// A node hardly seen.
    Soon,
    /// Nothing yet: asked ahead.
    Ahead,
}

/// [`want_key`], the wants that the eye sees too coarse first (over [`SEEN_COARSE`]).
fn want_first(apparent: f64, d: f64, detail: f64, behind: bool, unseen: bool) -> f64 {
    let key = want_key(apparent, d, detail, behind, unseen);
    if apparent > 2.0 * detail && !behind && !unseen && key < SEEN_COARSE { key + SEEN_COARSE } else { key }
}

/// A scattered plant a batch met (`instances_for_batch`), and where its corner is in the terrain's voxels.
type Hit = (Plant, [f64; 3]);

/// Per-brick GPU compute job (`row`, `level`, `origin_x/y/z` in tree voxels, `node_id`).
#[derive(Clone, Copy, Debug)]
pub struct BrickGpuJob {
    pub row: u32,
    pub level: i32,
    pub origin: [i32; 3],
    pub node_id: usize,
}

/// A box of the terrain's voxels, and the least dimension of the plants asked of it.
type PlantsAsked = ([f64; 3], [f64; 3], i32);

struct CachedGpuVariant {
    rule_index: usize,
    seed: i32,
    volume: Option<Arc<SparseVolume>>,
    normals: Option<Arc<FxHashMap<u32, [u8; NORMAL_BYTES]>>>,
    /// Its near part ready to be sent to the generator, made on its thread (taken when it is).
    near: Option<NearWords>,
    occupied: Option<VariantGrid>,
    full_dims: Option<[i32; 3]>,
    reduced_near: FxHashMap<u32, Arc<VariantCells>>,
    near_cpu_ready: bool,
    last_used: u64,
}

/// A node, the cells it had and these packed.
type PackedNode = (usize, Arc<[u8; BRICK_CELLS]>, PackedCells);

fn compute_volume_brick_normals(vol: &SparseVolume) -> FxHashMap<u32, [u8; NORMAL_BYTES]> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        let pairs: Vec<(u32, [u8; NORMAL_BYTES])> = vol
            .bricks
            .par_iter()
            .map(|(&bk, brick)| {
                let ox = bk.bx() as i32 * 16;
                let oy = bk.by() as i32 * 16;
                let oz = bk.bz() as i32 * 16;
                let nrm = brick_normals(
                    &brick.cells,
                    |x, y, z| vol.get(ox + x, oy + y, oz + z) != 0,
                    0xff,
                    None,
                    None,
                    None,
                );
                (bk.0, nrm)
            })
            .collect();
        pairs.into_iter().collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut map = FxHashMap::with_capacity_and_hasher(vol.bricks.len(), Default::default());
        for (&bk, brick) in &vol.bricks {
            let ox = bk.bx() as i32 * 16;
            let oy = bk.by() as i32 * 16;
            let oz = bk.bz() as i32 * 16;
            let nrm = brick_normals(
                &brick.cells,
                |x, y, z| vol.get(ox + x, oy + y, oz + z) != 0,
                0xff,
                None,
                None,
                None,
            );
            map.insert(bk.0, nrm);
        }
        map
    }
}

/// Active terrain generator + scatter variant state for the current scene.
pub struct TerrainRuntime {
    /// The last batch's scatter instances by part (ms): regions placed, instances found, variants built, near pages loaded.
    pub inst_parts: [f64; 4],
    /// The nodes a batch left for later since the last trace: their scatter regions not placed yet, their variants still built, their
    /// near parts not paged in; the tiles of a given relief they read not made yet.
    pub(crate) waits: [u64; 4],
    /// The `replace` placements' ranges of each level's 64 × 64 cells (`ChunkJob.treeCarves`' cache): 4,096 at most.
    carve_cache: FxHashMap<(u8, i32, i32), Option<tp_scene::scatter::CarveRanges>>,
    pub spec: TerrainSpec,
    pub origin: [f64; 3],
    pub smooth: bool,
    pub root_level: u8,
    pub slots: [i32; 3],
    pub corner: Option<[i32; 3]>,
    pub outside: bool,
    pub buried_factor: f64,
    pub job: TerrainChunkJob,
    /// The thread that places the scatter's regions while the world is drawn.
    #[cfg(not(target_arch = "wasm32"))]
    region_thread: Option<crate::region_thread::RegionThread>,
    pub gpu_gen: GpuTerrainGen,
    max_scatter_tall: f64,
    max_scatter_sink: f64,
    far_bands_tall: [f64; 12],
    variant_slots: FxHashMap<(usize, i32), u32>,
    variants_cache: Vec<CachedGpuVariant>,
    variant_clock: u64,
    /// A variant's brick normals (a smooth one's) and near part made on a thread of their own (`near_ready`), by slot: 60 ms, then 12 to
    /// 19, which the frame that first paged it waited for.
    #[allow(clippy::type_complexity)]
    normals_jobs: FxHashMap<u32, Arc<std::sync::Mutex<Option<(Option<Arc<FxHashMap<u32, [u8; NORMAL_BYTES]>>>, NearWords)>>>>,
    /// Absolute root coordinates held by each root slot (`None` = unpopulated).
    pub(crate) slot_coords: Vec<Option<[i32; 3]>>,
    /// Map from node id to `(level, bx, by, bz)` in terrain brick coordinates.
    pub(crate) node_coords: FxHashMap<usize, (u8, i32, i32, i32)>,
    /// Nodes requested finer by GPU view rays (`node_id -> last asked instant`, 2.0 s TTL matching `tree-lod.ts:503`).
    ray_asked: FxHashMap<usize, Instant>,
    /// The scattered objects being taken out of the tree (`unstamp.rs`).
    pub(crate) unstamping: Vec<crate::unstamp::Unstamping>,
    /// The boxes and the variants of those about to be ([`RenderTreeLod::foresee`]).
    pub(crate) foreseen: Vec<(([f64; 3], [f64; 3], i32), (usize, i32, bool))>,
    /// Those taken out of it so far, drawn as objects (their fronds go with them).
    pub left: Vec<crate::objects::Stamped>,
    /// The parents whose children they leave, the furthest first, and those sent to the generator (`submit_refresh`).
    pub(crate) refresh_queue: Vec<crate::unstamp::Refresh>,
    /// The refreshes sent, the oldest first, with the number of their batch.
    refresh_sent: VecDeque<(u64, Vec<crate::unstamp::Refresh>)>,
    /// Those sent since objects began to leave: their stamps, and the last batch each went with.
    pub(crate) refreshed: FxHashMap<usize, (u32, u64)>,
    /// The finest edited bricks made again since objects began to leave: how many had left by then.
    pub(crate) remade: FxHashMap<[i32; 3], usize>,
    /// The last batch sent for what changed was theirs, not the ground's (`submit_edit_children`).
    refreshed_last: bool,
    /// Current lying snow depth (cm) reflected by the terrain render tree (`TreeLod.snowDepth`).
    pub snow_depth: i32,
    /// Surface parents waiting for progressive snow refresh, sorted furthest-first so `pop()` gets nearest-first.
    pub(crate) snow_queue: Vec<(usize, u32, u8, [i32; 3], f64)>,
    /// Those of them a plant told to leave still stands in, until it has left.
    pub(crate) snow_held: Vec<(usize, u32, u8, [i32; 3], f64)>,
    /// Fine (`k <= 1`) nodes rewritten by snow, awaiting a contact-AO pass once the snow queue empties (`TreeLod.snowFine`).
    pub(crate) snow_fine: Vec<usize>,
    /// Last eye position in terrain voxels (`TreeLod.eyeNow`), used if `set_snow` is called without an eye.
    pub(crate) eye_v_now: [f64; 3],
}

impl TerrainRuntime {
    pub fn new(
        ctx: &GpuContext,
        shaders: &mut ShaderLibrary,
        spec: TerrainSpec,
        seed: i32,
        prefabs: FxHashMap<String, Prefab>,
        palette: Palette,
        exclusions: Vec<[f64; 4]>,
        carves: Vec<tp_scene::scatter::Carve>,
        view_m: f64,
    ) -> Result<Self, RenderError> {
        let origin = spec.origin;
        let smooth = spec.smooth.unwrap_or(true);
        let root_level = spec
            .tree
            .as_ref()
            .and_then(|t| t.root_level)
            .unwrap_or(8) as u8;
        let slots = spec
            .tree
            .as_ref()
            .and_then(|t| t.roots)
            .unwrap_or([16, 8, 16]);
        let (root_level, slots) = crate::far_view::root_window(root_level, slots, view_m);
        let mut gpu_gen = GpuTerrainGen::from_terrain_spec(ctx, shaders, &spec, seed, &palette)?;
        let mut job = TerrainChunkJob::new(spec.clone(), seed, prefabs, palette);
        // (the scene objects' footprints, kept clear of its scattered objects as the world's are: `TerrainField.exclude`)
        job.exclusions = exclusions;
        // (the objects placed with `replace`: the terrain under their hulls cleared, its nodes there unknown and carved on the GPU)
        job.carves = carves;
        let _ = job.warm_probe();
        let (far_bands, max_scatter_tall, max_scatter_sink) = job.scatter_far_bands(STAMPED_MOST);
        gpu_gen.set_far_bands(&far_bands);
        let mut far_bands_tall = [0.0f64; 12];
        for (k, band) in far_bands.iter().enumerate() {
            if let Some(b) = band {
                far_bands_tall[k] = b[3] as f64;
            }
        }
        let total_slots = (slots[0] * slots[1] * slots[2]) as usize;
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            region_thread: crate::region_thread::RegionThread::start(&job),
            inst_parts: [0.0; 4],
            waits: [0; 4],
            carve_cache: FxHashMap::default(),
            spec,
            origin,
            smooth,
            root_level,
            slots,
            corner: None,
            outside: true,
            buried_factor: 4.0,
            job,
            gpu_gen,
            max_scatter_tall,
            max_scatter_sink,
            far_bands_tall,
            variant_slots: FxHashMap::default(),
            variants_cache: Vec::new(),
            variant_clock: 0,
            normals_jobs: FxHashMap::default(),
            slot_coords: vec![None; total_slots],
            node_coords: FxHashMap::default(),
            ray_asked: FxHashMap::default(),
            unstamping: Vec::new(),
            foreseen: Vec::new(),
            left: Vec::new(),
            refresh_queue: Vec::new(),
            refresh_sent: VecDeque::new(),
            refreshed: FxHashMap::default(),
            refreshed_last: false,
            remade: FxHashMap::default(),
            snow_depth: 0,
            snow_queue: Vec::new(),
            snow_held: Vec::new(),
            snow_fine: Vec::new(),
            eye_v_now: [0.0; 3],
        })
    }

    #[inline]
    pub fn root_size_voxels(&self) -> i32 {
        16i32 << self.root_level
    }

    /// Whether the ground is read without a wait within `half` metres of world `(x, z)` on each side: a given relief's tiles there are made,
    /// else asked, and those 16 m farther. A frame that reads it place after place asks first, and reads it at another frame.
    pub fn ground_ready(&self, x: f64, z: f64, half: f64) -> bool {
        let at = [(x - self.origin[0]) * 100.0, (z - self.origin[2]) * 100.0];
        self.gpu_gen.fine_ready(at.map(|v| v - 100.0 * half), at.map(|v| v + 100.0 * half), 1_600.0)
    }

    /// World-space surface height `y` (metres) at `(x, z)`, if available.
    pub fn surface_at(&self, x: f64, z: f64) -> Option<f64> {
        self.job.height_at_world(x, z)
    }

    /// The lowest and the highest the map stands (voxels over the terrain's origin) over node `(bx, bz)` of level `k`: told by a given
    /// relief, read as coarsely as the node is; else `at` as many of its columns, its middle first, none where the terrain is not.
    fn map_over(&self, k: u8, bx: i32, bz: i32, at: usize) -> Option<[f64; 2]> {
        let size = (16i64 << k) as f64;
        let lo = [bx as f64 * size, bz as f64 * size];
        let world = |u: [f64; 2]| [0, 1].map(|a| self.origin[2 * a] + (lo[a] + u[a] * size) * 0.01);
        let [x, z] = world([0.5, 0.5]);
        if let Some(b) = self.job.given_bounds(1 << k, lo, [lo[0] + size, lo[1] + size]) {
            return self.job.in_extent_at(x, z).then_some(b);
        }
        let mut b = [f64::INFINITY, f64::NEG_INFINITY];
        for u in [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].into_iter().take(at) {
            let [x, z] = world(u);
            if let Some(hy) = self.surface_at(x, z) {
                let hv = (hy - self.origin[1]) * 100.0;
                b = [b[0].min(hv), b[1].max(hv)];
            }
        }
        b[0].is_finite().then_some(b)
    }

    /// Surface material palette entry at world `(x, z)`.
    pub fn surface_entry(&self, x: f64, z: f64) -> u8 {
        self.job.surface_at_world(x, z).unwrap_or(0)
    }

    /// Surface material blend weights `(entry, weight)` at world `(x, z)` (Phase 42.3).
    pub fn surface_weights(&self, x: f64, z: f64, most: usize) -> Vec<(u8, f64)> {
        self.job.weights_at_world(x, z, most)
    }

    /// Are nodes an unstamped object leaves still to be made again (`submit_refresh`)?
    pub(crate) fn refreshing(&self) -> bool {
        !self.refresh_queue.is_empty() || !self.refresh_sent.is_empty()
    }

    /// Returns `true` when an all-air (`kind == 0`), scatter-free generated node at level `k <= 7`
    /// lies strictly above the local relief + omitted-scatter ceiling so no finer child can ever
    /// hold solid matter. Prevents conservative relief padding (`undulation + mounds`) from
    /// subdividing tens of thousands of empty sky bricks and flooding `treeAsked`.
    pub(crate) fn is_provably_empty_sky(&self, k: u8, bx: i32, by: i32, bz: i32) -> bool {
        if k > 7 || self.gpu_gen.has_inclusions() {
            return false;
        }
        let s = (1u32 << k) as f64;
        let size = 16.0 * s;
        let lo_y = by as f64 * size;
        let Some([h_min, h_max]) = self.map_over(k, bx, bz, 5) else {
            return true;
        };
        let extra_tall = self.far_bands_tall[k as usize];
        let snow_depth = self.job.snow_depth();
        let snow_pad = if snow_depth > 0.0 {
            snow_depth * 1.45 + 4.0
        } else {
            0.0
        };
        let margin = (h_max - h_min) * 0.5 + 2.0 * s + 24.0 + extra_tall + snow_pad;
        lo_y > h_max + margin
    }

    /// Ensure scatter variant `(rule_index, seed)` has a stable slot with its far levels (`k=4..=10`)
    /// and occupied-brick grid incrementally registered in `GpuTerrainGen`'s persistent `statics_buf`.
    fn ensure_far_slot(&mut self, ctx: &GpuContext, rule_index: usize, seed: i32) -> u32 {
        // (one slot for all that have the same cells: two rules that scatter a model, or a rule's variants of it)
        let (rule_index, seed) = self.job.same_variant((rule_index, seed));
        if let Some(&existing) = self.variant_slots.get(&(rule_index, seed)) {
            return existing;
        }
        let slot = self.variants_cache.len() as u32;
        self.variant_slots.insert((rule_index, seed), slot);

        let grid = self.job.variant_grid(rule_index, seed).ok();
        let mut reduced_far = FxHashMap::default();
        for k in 4..=tp_scene::scatter::STAMP_MOST {
            if let Ok(vc) = self.job.variant_cells(rule_index, seed, 1u32 << k) {
                reduced_far.insert(k, vc);
            }
        }
        let full_dims = grid
            .as_ref()
            .map(|g| [g.n[0] as i32 * 16, g.n[1] as i32 * 16, g.n[2] as i32 * 16]);
        let _ = self.gpu_gen.register_far_variant(
            ctx,
            slot,
            full_dims,
            grid.as_ref(),
            &reduced_far,
        );
        self.variants_cache.push(CachedGpuVariant {
            rule_index,
            seed,
            volume: None,
            normals: None,
            near: None,
            occupied: grid,
            full_dims,
            reduced_near: FxHashMap::default(),
            near_cpu_ready: false,
            last_used: 0,
        });
        slot
    }

    /// Are a variant's nodes of 1 and 2 cm stamped with its own normals? (every rule but one that says no, as the object it becomes:
    /// `gpu-node-pool.ts`)
    fn smooth_rule(&self, rule_index: usize) -> bool {
        self.spec.scatter.as_deref().and_then(|s| s.get(rule_index)).is_some_and(|r| r.smooth != Some(false))
    }

    /// The near design of a variant and its levels 2 and 3 (the job's own, made already).
    fn near_parts(&mut self, slot: u32) -> Option<(Arc<SparseVolume>, FxHashMap<u32, Arc<VariantCells>>)> {
        let (rule, seed) = (self.variants_cache[slot as usize].rule_index, self.variants_cache[slot as usize].seed);
        let volume = self.job.variant_volume(rule, seed, true).ok()?;
        let mut reduced = FxHashMap::default();
        for k in [2u32, 3u32] {
            if let Ok(vc) = self.job.variant_cells(rule, seed, 1u32 << k) {
                reduced.insert(k, vc);
            }
        }
        Some((volume, reduced))
    }

    /// A near variant's CPU data (its fine volume, reduced cells, brick normals) made here: the warm-up's.
    fn prepare_near_cpu(&mut self, slot: u32) {
        let idx = slot as usize;
        if self.variants_cache[idx].near_cpu_ready {
            return;
        }
        let smooth = self.smooth_rule(self.variants_cache[idx].rule_index);
        let Some((volume, reduced)) = self.near_parts(slot) else { return };
        let entry = &mut self.variants_cache[idx];
        if entry.normals.is_none() && smooth {
            entry.normals = Some(Arc::new(compute_volume_brick_normals(&volume)));
        }
        entry.full_dims = Some([volume.dims.x, volume.dims.y, volume.dims.z]);
        entry.volume = Some(volume);
        entry.reduced_near = reduced;
        entry.near_cpu_ready = true;
    }

    /// Is a variant's near part ready to be sent? Made on a thread of its own once asked; false until it is.
    #[cfg(not(target_arch = "wasm32"))]
    fn near_ready(&mut self, slot: u32) -> bool {
        let idx = slot as usize;
        if self.variants_cache[idx].near.is_some() {
            return true;
        }
        if let Some(job) = self.normals_jobs.get(&slot) {
            let reply = job.lock().map(|mut r| r.take()).unwrap_or_else(|mut e| e.get_mut().take());
            match reply {
                Some((normals, near)) => {
                    self.normals_jobs.remove(&slot);
                    let entry = &mut self.variants_cache[idx];
                    entry.normals = normals;
                    entry.near = Some(near);
                    return true;
                }
                None if Arc::strong_count(job) > 1 => return false,
                // (its thread gone without a reply: begun again)
                None => {
                    self.normals_jobs.remove(&slot);
                }
            }
        }
        let smooth = self.smooth_rule(self.variants_cache[idx].rule_index);
        let Some((volume, reduced)) = self.near_parts(slot) else { return false };
        let entry = &self.variants_cache[idx];
        let (known, occupied) = (entry.normals.clone(), entry.occupied.clone());
        let job = Arc::new(std::sync::Mutex::new(None));
        let reply = Arc::clone(&job);
        tp_scene::background::spawn(move || {
            let normals = known.or_else(|| smooth.then(|| Arc::new(compute_volume_brick_normals(&volume))));
            let refs: FxHashMap<u32, &VariantCells> = reduced.iter().map(|(&k, v)| (k, &**v)).collect();
            let near = near_words(&volume, normals.as_deref(), occupied.as_ref(), &refs);
            if let Ok(mut r) = reply.lock() {
                *r = Some((normals, near));
            }
        });
        self.normals_jobs.insert(slot, job);
        false
    }

    /// Incrementally page in every near (`k <= 3`) variant needed by the current dispatch batch,
    /// pinning all `batch_pins` so NO variant in the batch is ever evicted mid-batch!
    /// Unpinned LRU variants are evicted first when over budget; if all resident variants are
    /// pinned, `statics_buf` grows GPU-to-GPU up to the adapter binding cap.
    /// Returns the variants not there yet (`wait` false): their near part made on a thread of its own, then sent a few megabytes a frame
    /// (`pump_near`).
    fn page_in_batch_near(&mut self, ctx: &GpuContext, batch_pins: &FxHashSet<u32>, wait: bool) -> FxHashSet<u32> {
        let mut late: FxHashSet<u32> = FxHashSet::default();
        if batch_pins.is_empty() {
            return late;
        }
        for &slot in batch_pins {
            if self.gpu_gen.is_near_paged(slot) {
                continue;
            }
            if wait || cfg!(target_arch = "wasm32") {
                self.prepare_near_cpu(slot);
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                late.insert(slot);
                if !self.gpu_gen.is_near_sending(slot) {
                    self.near_ready(slot);
                }
            }
        }
        self.variant_clock = self.variant_clock.wrapping_add(1);
        let clock = self.variant_clock;
        for &slot in batch_pins {
            if let Some(c) = self.variants_cache.get_mut(slot as usize) {
                c.last_used = clock;
            }
        }

        let hw_cap = self.gpu_gen.statics_max_bytes().saturating_sub(32 * 1024 * 1024);
        let soft_budget = ((self.spec.scatter_memory.unwrap_or(512.0) * 1024.0 * 1024.0) as usize)
            .min(hw_cap);

        let mut to_page: Vec<u32> = batch_pins
            .iter()
            .copied()
            .filter(|slot| !self.gpu_gen.is_near_paged(*slot))
            .filter(|slot| !late.contains(slot) || (!self.gpu_gen.is_near_sending(*slot) && self.variants_cache[*slot as usize].near.is_some()))
            .collect();
        to_page.sort_unstable();

        for slot in to_page {
            let idx = slot as usize;
            let live = late.contains(&slot);
            let need_bytes = match (&self.variants_cache[idx].near, self.variants_cache[idx].volume.as_deref()) {
                (Some(near), _) if live => near.bytes(),
                (_, Some(vol)) => {
                    let reduced_refs: FxHashMap<u32, &VariantCells> =
                        self.variants_cache[idx].reduced_near.iter().map(|(&k, v)| (k, &**v)).collect();
                    GpuTerrainGen::near_words_needed(vol, &reduced_refs) * 4
                }
                _ => continue,
            };

            // Evict least-recently-used unpinned slots while over soft budget.
            while self.gpu_gen.paged_near_bytes() + need_bytes > soft_budget {
                let victim = self
                    .variants_cache
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| {
                        let s = i as u32;
                        !batch_pins.contains(&s) && self.gpu_gen.is_near_paged(s)
                    })
                    .min_by_key(|&(_, c)| c.last_used)
                    .map(|(i, _)| i as u32);
                let Some(evict_slot) = victim else {
                    break;
                };
                self.gpu_gen.page_out_near(ctx, evict_slot);
            }

            // Try to page in; if fragmentation/room prevents fit, evict remaining unpinned LRU
            // slots one by one before falling back to GPU-to-GPU buffer growth.
            loop {
                let allow_grow = self.gpu_gen.paged_near_bytes() + need_bytes <= soft_budget;
                if live {
                    let Some(near) = self.variants_cache[idx].near.take() else { break };
                    match self.gpu_gen.begin_near(ctx, slot, near, allow_grow) {
                        Ok(()) => break,
                        Err(near) => self.variants_cache[idx].near = Some(near),
                    }
                }
                let c = &self.variants_cache[idx];
                let reduced_refs: FxHashMap<u32, &VariantCells> =
                    c.reduced_near.iter().map(|(&k, v)| (k, &**v)).collect();
                let paged = match c.volume.as_deref().filter(|_| !live) {
                    Some(vol) => self.gpu_gen.page_in_near(
                        ctx,
                        slot,
                        vol,
                        c.normals.as_deref(),
                        c.occupied.as_ref(),
                        &reduced_refs,
                        allow_grow,
                    ),
                    None => false,
                };
                if paged {
                    break;
                }
                let victim = self
                    .variants_cache
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| {
                        let s = i as u32;
                        !batch_pins.contains(&s) && self.gpu_gen.is_near_paged(s)
                    })
                    .min_by_key(|&(_, c)| c.last_used)
                    .map(|(i, _)| i as u32);
                if let Some(evict_slot) = victim {
                    self.gpu_gen.page_out_near(ctx, evict_slot);
                } else {
                    // All resident near variants are pinned by this single batch: allow growth up
                    // to the hardware binding limit so no tree in the batch stamps empty air.
                    if live {
                        if let Some(near) = self.variants_cache[idx].near.take() {
                            let _ = self.gpu_gen.begin_near(ctx, slot, near, true);
                        }
                        break;
                    }
                    let c = &self.variants_cache[idx];
                    if let Some(vol) = c.volume.as_deref() {
                        let reduced_refs: FxHashMap<u32, &VariantCells> =
                            c.reduced_near.iter().map(|(&k, v)| (k, &**v)).collect();
                        let _ = self.gpu_gen.page_in_near(
                            ctx,
                            slot,
                            vol,
                            c.normals.as_deref(),
                            c.occupied.as_ref(),
                            &reduced_refs,
                            true,
                        );
                    }
                    break;
                }
            }
        }
        late
    }

    /// Collect scatter instances for an entire batch of nodes `(k, bx, by, bz)`, pre-building any
    /// missing scatter variants in parallel across CPU threads and incrementally paging near
    /// variants into the persistent `statics_buf` with strict batch pinning.
    /// Each node's carve (`GpuNodePool.prepare`): the ranges `[lo, hi)` (cells of its level from the terrain's origin) of its 16 × 16
    /// columns where a `replace` placement's hull crosses it (the cabin's floor kept free of sand), none elsewhere; `None` without
    /// placements.
    #[allow(clippy::type_complexity)]
    fn node_carves(&mut self, nodes: &[(u8, i32, i32, i32)]) -> Option<Vec<Option<([i32; 256], [i32; 256])>>> {
        if self.job.carves.is_empty() {
            return None;
        }
        let (carves, origin) = (&self.job.carves, self.spec.origin);
        let mut out = Vec::with_capacity(nodes.len());
        for &(k, bx, by, bz) in nodes {
            let (cx, cz) = (bx.div_euclid(4), bz.div_euclid(4));
            if self.carve_cache.len() > 4096 {
                self.carve_cache.clear();
            }
            let c = self.carve_cache.entry((k, cx, cz)).or_insert_with(|| {
                let s = 1i32 << k;
                tp_scene::scatter::carve_ranges(carves, origin, cx * 64 * s, cz * 64 * s, 64, 64, s, 0)
            });
            let Some(c) = c.as_ref() else {
                out.push(None);
                continue;
            };
            let (ox, oz) = ((bx - 4 * cx) as usize, (bz - 4 * cz) as usize);
            let at = |x: usize, z: usize| ox * 16 + x + 64 * (oz * 16 + z);
            let crosses = (0..16).any(|z| (0..16).any(|x| c.lo[at(x, z)] < by * 16 + 16 && c.hi[at(x, z)] > by * 16));
            if !crosses {
                out.push(None);
                continue;
            }
            let (mut lo, mut hi) = ([0i32; 256], [0i32; 256]);
            for z in 0..16 {
                for x in 0..16 {
                    lo[x + 16 * z] = c.lo[at(x, z)];
                    hi[x + 16 * z] = c.hi[at(x, z)];
                }
            }
            out.push(Some((lo, hi)));
        }
        Some(out)
    }

    /// The scatter regions the children of these nodes will read asked of their thread now, before a batch asks for them (Session 39:
    /// a node too coarse where it stands will be refined; nearly every new parent of a turn waited once for its regions). Nodes coarser than
    /// the stamping read none.
    pub(crate) fn prefetch_regions(&mut self, nodes: &[(u8, i32, i32, i32)]) {
        let mut queries: Vec<([f64; 3], [f64; 3], i32)> = Vec::new();
        for &(k, bx, by, bz) in nodes {
            if k == 0 || k - 1 > STAMPED_MOST {
                continue;
            }
            let size = (16i64 << k) as f64;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let hi = [lo[0] + size, lo[1] + size, lo[2] + size];
            let ck = k - 1;
            queries.push((lo, hi, if ck <= 3 { 0 } else { (1i32 << ck) / 2 }));
        }
        if !queries.is_empty() {
            let _ = self.ask_regions(&queries, Need::Ahead);
        }
    }

    /// Whether the plants are placed on a thread apart (else by who asks, at once).
    fn places_apart(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.region_thread.is_some();
        #[cfg(target_arch = "wasm32")]
        false
    }

    /// Whether the regions' thread gave some back, taken into the job (false without the thread).
    pub(crate) fn regions_arrived(&mut self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = self.region_thread.as_mut() {
            if !t.take(&mut self.job) {
                self.region_thread = None;
                return false;
            }
            return t.arrived();
        }
        false
    }

    /// The regions those queries read asked of their thread, what it placed taken: true when some are still missing. (False without the
    /// thread: placed by the caller.) `need`: what waits for them.
    pub(crate) fn ask_regions(&mut self, queries: &[([f64; 3], [f64; 3], i32)], need: Need) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = self.region_thread.as_mut() {
            if t.take(&mut self.job) {
                let asks = self.job.regions_missing(queries);
                let missing = !asks.is_empty();
                let eye = [self.eye_v_now[0], self.eye_v_now[2]].map(|v| (v / f64::from(tp_scene::scatter::CHUNK_SIZE * 16)).floor() as i32);
                t.ask(asks, eye, need);
                return missing;
            }
            self.region_thread = None;
        }
        let _ = (queries, need);
        false
    }

    /// The scattered objects of each node of a batch. `wait`: their missing variants built here (the warm-up); else on a thread of
    /// their own, `None` for the nodes that meet them until they are (`warm_variants_detached`: asked again at a later frame, the
    /// others sent meanwhile). So too the nodes whose tiles of a given relief are not made yet.
    fn instances_for_batch(
        &mut self,
        ctx: &GpuContext,
        nodes: &[(u8, i32, i32, i32)],
        wait: bool,
    ) -> Vec<Option<Vec<GpuNodeInstance>>> {
        if wait {
            self.gpu_gen.make_tiles(nodes.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]));
        }
        let ready: Vec<bool> = nodes.iter().map(|&(k, x, y, z)| wait || self.gpu_gen.tiles_ready([k as i32, x, y, z])).collect();
        if ready.iter().all(|&r| r) {
            return self.instances_of_batch(ctx, nodes, wait);
        }
        self.waits[3] += ready.iter().filter(|&&r| !r).count() as u64;
        let there: Vec<(u8, i32, i32, i32)> = nodes.iter().zip(&ready).filter(|&(_, &r)| r).map(|(&n, _)| n).collect();
        let mut made = self.instances_of_batch(ctx, &there, wait).into_iter();
        ready.into_iter().map(|r| if r { made.next().flatten() } else { None }).collect()
    }

    /// The plants a node may have in it: its box, the least dimension of those drawn at its level. None where it has none, over or under them all.
    fn plants_asked(&mut self, (k, bx, by, bz): (u8, i32, i32, i32)) -> Option<PlantsAsked> {
        if k > STAMPED_MOST {
            return None;
        }
        let size = (16i64 << k) as f64;
        let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
        let hi = [lo[0] + size, lo[1] + size, lo[2] + size];
        let [h_min, h_max] = self.map_over(k, bx, bz, if k <= 3 { 1 } else { 5 })?;
        let slope_margin = if k <= 3 { size.max(64.0) * 1.5 } else { (h_max - h_min).max(size * 0.5) };
        // (a displaced relief: its surface may be far from the map's, over and under)
        let moved = self.job.displaced_over(1 << k, [lo[0], lo[2]], [hi[0], hi[2]]);
        if !moved && (lo[1] > h_max + self.max_scatter_tall + slope_margin || hi[1] < h_min - self.max_scatter_sink - slope_margin) {
            return None;
        }
        Some((lo, hi, if k <= 3 { 0 } else { (1i32 << k) / 2 }))
    }

    /// Whether a parent's children can be made now: the tiles they read there, and the places of their plants; else those that are not, for `ask_regions`
    /// (none: its tiles alone are waited for).
    fn children_ready(&mut self, (k, bx, by, bz): (u8, i32, i32, i32)) -> Result<(), Vec<PlantsAsked>> {
        let children = OCT.map(|[ox, oy, oz]| (k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
        // (each asked: those not there yet are made meanwhile)
        let tiles = children.iter().filter(|&&(k, x, y, z)| self.gpu_gen.tiles_ready([k as i32, x, y, z])).count();
        if tiles < 8 {
            self.waits[3] += 8 - tiles as u64;
            return Err(Vec::new());
        }
        // (all that any of them may read there: no need to ask which of them do)
        let size = (16i64 << k) as f64;
        let lo = [bx, by, bz].map(|b| b as f64 * size);
        if k - 1 > STAMPED_MOST || self.job.regions_there(lo, lo.map(|v| v + size), if k <= 4 { 0 } else { (1i32 << (k - 1)) / 2 }) {
            return Ok(());
        }
        let mut late = Vec::new();
        for c in children {
            if let Some((lo, hi, dim)) = self.plants_asked(c) {
                if !self.job.regions_there(lo, hi, dim) {
                    late.push((lo, hi, dim));
                }
            }
        }
        self.waits[0] += late.len() as u64;
        if late.is_empty() { Ok(()) } else { Err(late) }
    }

    fn instances_of_batch(
        &mut self,
        ctx: &GpuContext,
        nodes: &[(u8, i32, i32, i32)],
        wait: bool,
    ) -> Vec<Option<Vec<GpuNodeInstance>>> {
        if self.spec.scatter.as_deref().is_none_or(|s| s.is_empty()) {
            return vec![Some(Vec::new()); nodes.len()];
        }

        // Pass 1: fast vertical culling + batch region pre-warming across CPU cores.
        let mut active_nodes: Vec<(usize, u8, [f64; 3], [f64; 3], i32)> = Vec::new();
        let mut region_queries: Vec<([f64; 3], [f64; 3], i32)> = Vec::new();
        for (idx, &node) in nodes.iter().enumerate() {
            if let Some((lo, hi, min_dim)) = self.plants_asked(node) {
                active_nodes.push((idx, node.0, lo, hi, min_dim));
                region_queries.push((lo, hi, min_dim));
            }
        }

        if active_nodes.is_empty() {
            return vec![Some(Vec::new()); nodes.len()];
        }

        // The scatter regions not there yet: placed here during the warm-up, else on their thread, their nodes asked again later.
        let t0 = Instant::now();
        let placing = !wait && self.ask_regions(&region_queries, Need::Now);
        // A live region thread already checked the complete batch in ask_regions.
        if wait || !self.places_apart() {
            self.job.warm_regions_lod(&region_queries);
        }
        let mut late_nodes: Vec<usize> = Vec::new();
        self.inst_parts[0] = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();

        // Pass 2: collect AABB candidates from warmed regions and build missing variants in parallel.
        // (never whole, their names with them: cloned so, they took 6 to 8 ms of a frame generating 1 024 nodes)
        let mut raw_hits: Vec<(usize, u8, [f64; 3], [f64; 3], Vec<Hit>)> = Vec::with_capacity(active_nodes.len());
        let mut warm_keys: Vec<(usize, i32, bool)> = Vec::new();
        let mut warm_seen: FxHashSet<(usize, i32, bool)> = FxHashSet::default();
        let mut pending = active_nodes.as_slice();
        while let Some(&(idx, k, lo, hi, min_dim)) = pending.first() {
            // Complete fine octants share one scan. Tile misses, root lists and partial groups
            // keep their per-node fallback. Preserve warm-up order and all subsequent contact tests.
            let side = hi[0] - lo[0];
            let grouped = k <= 3 && pending.len() >= 8 && OCT.iter().zip(pending).all(|(off, n)| {
                n.1 == k && (0..3).all(|i| n.2[i] == lo[i] + side * f64::from(off[i]))
            }) && (!placing || self.job.regions_there(lo, pending[7].3, min_dim));
            let count = if grouped { 8 } else { 1 };
            let mut rows: [Vec<Hit>; 8] = Default::default();
            if grouped {
                self.job.instances_in_lod_octants(lo, pending[7].3, min_dim, |o, s, p| rows[o].push((*s, p)));
            } else if placing && !self.job.regions_there(lo, hi, min_dim) {
                late_nodes.push(idx);
            } else {
                self.job.instances_in_lod_each(lo, hi, min_dim, |s, p| rows[0].push((*s, p)));
            }
            for (&(idx, k, lo, hi, _), hits) in pending[..count].iter().zip(rows) {
                if hits.is_empty() { continue; }
                let need_near = k <= 3;
                for (h, _) in &hits {
                    if warm_seen.insert((h.rule(), h.seed, need_near)) {
                        warm_keys.push((h.rule(), h.seed, need_near));
                    }
                }
                raw_hits.push((idx, k, lo, hi, hits));
            }
            pending = &pending[count..];
        }

        self.inst_parts[1] = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut building = false;
        if !warm_keys.is_empty() {
            if wait {
                self.job.warm_variants(&warm_keys);
            } else {
                building = !self.job.warm_variants_detached(&warm_keys);
            }
        }
        self.inst_parts[2] = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();

        // Pass 3: exact occupied-brick filtering (k <= 3) + stable slot registration + batch pinning.
        let mut out: Vec<Option<Vec<GpuNodeInstance>>> = vec![Some(Vec::new()); nodes.len()];
        self.waits[0] += late_nodes.len() as u64;
        for idx in late_nodes {
            out[idx] = None;
        }
        let mut batch_pins: FxHashSet<u32> = FxHashSet::default();
        for (idx, k, lo, hi, hits) in raw_hits {
            if building {
                let keys: Vec<(usize, i32, bool)> = hits.iter().map(|(i, _)| (i.rule(), i.seed, k <= 3)).collect();
                if !self.job.warm_variants_detached(&keys) {
                    self.waits[1] += 1;
                    out[idx] = None;
                    continue;
                }
            }
            let exact_touch = k <= 3;
            let need_near = k <= 3;
            let mut node_insts = Vec::with_capacity(hits.len());
            for (inst, p) in hits {
                if exact_touch && !self.job.plant_touches(&inst, p, lo, hi) {
                    continue;
                }
                let slot = self.ensure_far_slot(ctx, inst.rule(), inst.seed);
                if need_near {
                    batch_pins.insert(slot);
                }
                let ([cos, sin], (lo, hi)) = (inst.cos_sin(), inst.bounds(p));
                node_insts.push(GpuNodeInstance {
                    slot,
                    position: p,
                    cos,
                    sin,
                    lo,
                    hi,
                    rule_index: inst.rule() as i32,
                    col_x: inst.col.0,
                    col_z: inst.col.1,
                    inst_index: inst.index,
                    lean: inst.lean,
                });
            }
            out[idx] = Some(node_insts);
        }
        // Page in all pinned near (`k <= 3`) variants together without ever evicting a pinned slot.
        let late = self.page_in_batch_near(ctx, &batch_pins, wait);
        if !late.is_empty() {
            for (o, node) in out.iter_mut().zip(nodes) {
                if node.0 <= 3 && o.as_ref().is_some_and(|l| l.iter().any(|i| late.contains(&i.slot))) {
                    self.waits[2] += 1;
                    *o = None;
                }
            }
        }
        self.inst_parts[3] = t0.elapsed().as_secs_f64() * 1000.0;
        out
    }
}

enum AskedReadState {
    Idle,
    PendingMap,
    Mapping(mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>),
}

struct AskedReadSlot {
    buf: wgpu::Buffer,
    state: AskedReadState,
}

enum PendingTerrainGen {
    Roots {
        entries: Vec<(usize, i32, i32, i32)>,
        corner: [i32; 3],
    },
    Children {
        parents: Vec<(usize, u32, u8, i32, i32, i32)>,
        inst_empty: Vec<bool>,
    },
    SnowRefresh {
        parents: Vec<(usize, u32, u8, i32, i32, i32)>,
        inst_empty: Vec<bool>,
    },
    /// The parents of edits far from the eye, which are in no node of the tree (`terrain_edits.rs`).
    EditParents(Vec<(u8, [i32; 3])>),
}

/// The high bit of a positive parent distinguishes native edit bytes. A negative root
/// sentinel is never climbed. Keep the time and all four flags in the fourth word intact.
fn gpu_parent(parent: i32, native: bool) -> i32 {
    if native { parent.max(0) | i32::MIN } else { parent }
}

/// Shared `BrickTree` manager + GPU node/mask/root buffers for terrain and objects.
pub struct RenderTreeLod {
    pub store: BrickTree,
    pub terrain: Option<TerrainRuntime>,

    pub tree_nodes_buf: wgpu::Buffer,
    pub tree_masks_buf: wgpu::Buffer,
    pub tree_roots_buf: wgpu::Buffer,
    pub tree_asked_buf: wgpu::Buffer,
    pub node_coords_buf: wgpu::Buffer,
    asked_ring: [AskedReadSlot; 2],
    asked_active: Option<usize>,
    /// The batches the generator has in flight, the oldest first, and the parents they make children for.
    pending_gen: VecDeque<PendingTerrainGen>,
    in_flight: FxHashSet<usize>,
    /// The batches sent so far and those taken in (they come back in order): what must wait for a batch sent before it waits until as
    /// many are done as were sent then.
    pub(crate) batches_sent: u64,
    pub(crate) batches_done: u64,
    /// Why the last image had fewer parents made than it may, and how many fewer (`take_short`).
    short: Option<(&'static str, usize)>,
    /// The parents whose scattered objects were still being built, and when: asked again `DEFER_MS` later.
    deferred: FxHashMap<usize, Instant>,
    /// The parents whose plants' places were asked for, and when.
    places_asked: FxHashMap<usize, (Instant, Vec<PlantsAsked>)>,
    /// When the last parents asked for edits were not ready (their objects still being built).
    edit_parents_at: Option<Instant>,
    /// The same of the nodes an edit's surface wants (`submit_edit_children`).
    edit_children_at: Option<Instant>,
    /// The leaves the last readback's rays wanted finer, the best last (as `want_queue`'s entries): sent before the walk's, whose
    /// queue is as old as the walk, a dozen frames in a forest.
    asked_queue: Vec<(f64, usize, u32, u8, i32, i32, i32)>,
    /// The parents a frame refines at most whose cells are hardly seen (under twice the detail asked): what the frame budget leaves them.
    pub fine_parents: usize,
    /// The parents a frame refines at most, whatever they are.
    pub most_parents: usize,
    /// What the selection reads of the last frame: the eye (voxels), the detail and its reach (voxels).
    sight: ([f64; 3], f64, f64),
    /// And where it looks.
    forward: [f64; 3],

    /// Oracle `TreeLod::press` atlas headroom pressure (`0..=2`): `0..=1` tightens pruning
    /// hysteresis (`merge` `0.6 -> 0.92`) to drop nodes left behind the camera first; `1..=2`
    /// relaxes detail up to `2x` so the atlas never saturates or deadlocks.
    pub pressure: f64,
    /// Extra coarsening only when the OS target fell below current occupancy.
    pub(crate) memory_scale: f64,
    over_target: bool,
    /// The atlas's first strain (0 to 1, not the oracle's), long before the pressure: the nodes out of the view drawn up to
    /// `UNSEEN_COARSER` times coarser, their rows given to what is seen.
    pub unseen: f64,
    near_retention: u8,
    near_reserve: f64,
    turn: turn::Turn,
    pub(crate) near_view: Option<WarmFrustum>,
    pressed_at: Option<Instant>,
    /// The nodes edits wrote, in the order written: given their rows before the other modified nodes (the oracle's `modified`, a
    /// `Set` in insertion order, the edited ones first; the port drained a hash set, a dig's nodes waiting behind any others).
    pub(crate) edited_first: Vec<usize>,
    /// The nodes whose cells the GPU has, not packed yet, the oldest first: kept as they were, 5 KB each, they were 1 GB of a wooded cliff's
    /// memory, read again only by an edit beside them.
    sent: VecDeque<usize>,
    /// Those being packed, and packed (their cells, then those packed), to be taken by their nodes; the cells let go since, freed by the
    /// next job.
    packing: Option<Arc<std::sync::Mutex<Option<Vec<PackedNode>>>>>,
    packed: Vec<PackedNode>,
    let_go: Vec<Arc<[u8; BRICK_CELLS]>>,
    /// The walk of the tree under way (`tree-lod.ts:step`): resumed every frame for `walk_ms` at most, from the eye where it began;
    /// at its end its wants sorted into `want_queue`, which the generator's batches take from until the next walk ends.
    walk: Option<TreeWalk>,
    /// The last walk, when it found all as it should be: [`WALK_RESTS`] until the next one, unless the eye moves or the ground is written meanwhile.
    pub(crate) walked_whole: Option<WalkedWhole>,
    /// The leaves that wanted children at the last walk's end, the best first (key, id, stamp, level, brick, urgent), `want_next`
    /// the next to send; one freed, split or closed meanwhile is passed over.
    want_queue: Vec<priority::Request>,
    want_next: usize,
    /// The next of them whose cells are hardly seen already (under [`SEEN_COARSE`]), taken beside the others.
    fine_next: usize,
    /// The walk's time a frame (ms, the oracle's `step(ms = 3)`): walked whole every frame, a forest's tree of a million nodes took
    /// 30 ms of every frame on its own.
    pub walk_ms: f64,
    /// Past the near bubble, the nodes no ray asked for refined anyway while this many times coarser than the view wants, whichever way
    /// the eye looks: a turn then shows them, and their forests, at once, the rays asking for the last levels (the port's own, Session 39;
    /// 0: the oracle's, only what the rays ask).
    pub coarse_ahead: f64,
    /// The children of a node the rays asked for, still too coarse where they stand, asked for in their turn as they arrive, as the rays
    /// would a readback later (the port's own, Session 39): a turn refines a level every batch, not every readback.
    pub follow_asks: bool,
    /// The regions the children of a node too coarse where it stands will read, asked of their thread as it arrives (Session 39).
    pub prefetch_regions: bool,
    /// The last frame's step by part (`StepParts`).
    pub step_parts: StepParts,
    /// The scatter's variants and normals built on threads of their own (false: in the frame that needs them, as before; a bench's
    /// A-B).
    pub detach_scatter: bool,
    /// How long one that may leave the tree waits at the most for those that share its nodes (seconds).
    pub together_s: f32,
    /// The atlas's rows free and still to grow (set by the renderer each frame): the generator is asked for no more children than
    /// they hold past a reserve (`planner.ts`: replies taken within `rows − 256 − modified`).
    pub rows_room: usize,
    cell_room: usize,

    gpu_node_cap: usize,
    /// What the tables that grow held at the most, and those that grew since they were told ([`Self::take_grown`]).
    tables_seen: [usize; 6],
    tables_grown: Vec<(&'static str, usize)>,
    gpu_roots_cap: usize,

    pub(crate) appearance: crate::terrain_edits::TerrainAppearance,
    pub tree_rows: FxHashMap<usize, u32>,
    pub tree_table: Vec<i32>,
    tree_mask: Vec<u32>,
    tree_own: Vec<u32>,
    tree_gpu_mask: Vec<u32>,
    /// The masks the view's rays read near the eye, without the crowns drawn in fronds.
    pub(crate) crowns: crate::crowns::CrownMasks,
    node_coords_cpu: Vec<i32>,
    dirty_nodes: FxHashSet<usize>,
    dirty_masks: FxHashSet<usize>,
    roots_dirty: bool,

    pub normal_jobs: Vec<BrickGpuJob>,
    pub contact: crate::contact_queue::ContactQueue,
    pub surface_rows: crate::surface_queue::SurfaceQueue,
    pub pending_normals: FxHashMap<usize, Vec<u8>>,
    /// World-space AABBs `[min_x, min_y, min_z, max_x, max_y, max_z]` (metres) of newly refined
    /// terrain nodes for incremental sun shadow map tile retracing (O.4 / O.6).
    pub sun_dirty_boxes: Vec<[f32; 6]>,

    /// Incremented whenever any GPU buffer is resized (signals `rayGroup` rebuild).
    pub version: u64,

    /// The terrain's edited bricks of every level (`terrain_edits.rs`), those waiting to be applied, the nodes written with
    /// edited cells whose normals the GPU makes once their rows are sent, and (bricks applied, ms, parents generated here, the
    /// longest frame's ms).
    pub edits: crate::terrain_edits::EditStore,
    pub edit_queue: crate::terrain_edits::EditQueue,
    pub(crate) gpu_normal_ids: FxHashSet<usize>,
    /// Resident edited nodes with usable relief normals, and the 4³ groups to replace in them.
    pub(crate) normal_groups: FxHashMap<usize, u64>,
    pub edit_stats: (u64, f64, u64, f64),
    /// The leaves the last readback's rays wanted finer: the image is as sharp as asked near 0 (the oracle's `imageNette`: 12).
    pub asked_coarse: usize,
    /// What the selection did, summed since the last `take_trace` (a bench's diagnostic of the refinement).
    pub trace: LodTrace,
}

/// The terrain tree's refinement, summed over frames: the rays' asks read back, the leaves wanting children and why the others
/// were left, the batches sent to the generator and the frames one was still in flight.
#[derive(Debug, Default, Clone, Copy)]
pub struct LodTrace {
    pub frames: u64,
    pub readbacks: u64,
    pub asked_ids: u64,
    pub asked_known: u64,
    pub leaves_coarse: u64,
    pub skipped_unasked: u64,
    pub wants: u64,
    pub wants_asked: u64,
    pub batches: u64,
    pub parents_sent: u64,
    pub busy_frames: u64,
    pub root_batches: u64,
    /// The parents asked again later, their children's objects not ready; those children by cause: regions, variants, near parts.
    pub deferred: u64,
    pub waits: [u64; 4],
    /// The children asked for as they arrived (`follow_asks`).
    pub followed: u64,
    /// The scatter's regions held (whole, of the coarse levels) and the times their caches were cleared, in all.
    pub regions: (usize, usize, u64),
    /// The harvest's time by part, summed (ms): the near parts paged in, the batch read back, its nodes taken into the tree; and the
    /// longest frame of it.
    pub harvest: [f64; 3],
    pub harvest_most: [f64; 3],
    /// The terrain's nodes of cells sent without their normals, and none asked of the GPU: 0. (Each of their steps of 1 cm would show its
    /// face, a dark line.)
    pub bare: u64,
}

/// The last frame's step of the terrain's tree, by part (ms): the batch harvested, the roots, the walk, the next batch's instances
/// and its submission.
#[derive(Default, Clone, Copy, Debug)]
pub struct StepParts {
    pub harvest: f64,
    pub roots: f64,
    pub walk: f64,
    pub instances: f64,
    pub submit: f64,
    /// The walk's end (its wants sorted) and what comes before the batch's instances (the regions arrived, the queues read).
    pub sort: f64,
    pub prelude: f64,
    /// Of the prelude, the regions taken from their thread.
    pub prelude_regions: f64,
    /// The frame's uploads by part (ms, set by the renderer): the objects' trees, the nodes' rows, the atlas's flush, the splat.
    pub objects: f64,
    pub nodes: f64,
    pub flush: f64,
    pub splat: f64,
}

impl RenderTreeLod {
    pub fn new(device: &wgpu::Device) -> Self {
        let store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let init_cap = store.capacity();
        let tree_nodes_buf = create_storage_buf(device, "tp-tree-nodes", (init_cap * 16) as u64, false);
        let tree_masks_buf = create_storage_buf(device, "tp-tree-masks", (init_cap * 16) as u64, false);
        let tree_roots_buf = create_storage_buf(device, "tp-tree-roots", 16, false);
        let tree_asked_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tp-tree-asked"),
            size: (TREE_ASKED_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mk_asked_read = |label: &str| AskedReadSlot {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (TREE_ASKED_WORDS * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: AskedReadState::Idle,
        };
        let asked_ring = [
            mk_asked_read("tp-tree-asked-read-0"),
            mk_asked_read("tp-tree-asked-read-1"),
        ];
        let node_coords_buf = create_storage_buf(device, "tp-node-coords", (init_cap * 16) as u64, false);

        Self {
            store,
            terrain: None,
            tree_nodes_buf,
            tree_masks_buf,
            tree_roots_buf,
            tree_asked_buf,
            node_coords_buf,
            asked_ring,
            asked_active: None,
            pending_gen: VecDeque::new(),
            in_flight: FxHashSet::default(),
            batches_sent: 0,
            batches_done: 0,
            short: None,
            deferred: FxHashMap::default(),
            places_asked: FxHashMap::default(),
            edit_parents_at: None,
            edit_children_at: None,
            asked_queue: Vec::new(),
            fine_parents: usize::MAX,
            most_parents: usize::MAX,
            sight: ([0.0; 3], 1.0, 0.0),
            forward: [0.0; 3],
            pressure: 0.0,
            memory_scale: 1.0,
            over_target: false,
            unseen: 0.0,
            near_retention: near::profile(),
            near_reserve: 0.0,
            turn: turn::Turn::default(),
            near_view: None,
            pressed_at: None,
            edited_first: Vec::new(),
            sent: VecDeque::new(),
            packing: None,
            packed: Vec::new(),
            let_go: Vec::new(),
            walk: None,
            walked_whole: None,
            want_queue: Vec::new(),
            want_next: 0,
            fine_next: 0,
            walk_ms: 3.0,
            coarse_ahead: 0.0,
            follow_asks: false,
            prefetch_regions: false,
            step_parts: StepParts::default(),
            detach_scatter: true,
            together_s: crate::unstamp::TOGETHER_S,
            rows_room: usize::MAX,
            cell_room: usize::MAX,
            gpu_node_cap: init_cap,
            tables_seen: [0; 6],
            tables_grown: Vec::new(),
            gpu_roots_cap: 4,
            appearance: Default::default(),
            tree_rows: FxHashMap::default(),
            tree_table: vec![0; init_cap * 4],
            tree_mask: vec![0; init_cap * 2],
            tree_own: vec![0; init_cap * 2],
            tree_gpu_mask: vec![0; init_cap * 4],
            crowns: Default::default(),
            node_coords_cpu: vec![-1; init_cap * 4],
            dirty_nodes: FxHashSet::default(),
            dirty_masks: FxHashSet::default(),
            roots_dirty: true,
            normal_jobs: Vec::new(),
            contact: Default::default(),
            surface_rows: Default::default(),
            pending_normals: FxHashMap::default(),
            sun_dirty_boxes: Vec::new(),
            version: 1,
            edits: Default::default(),
            edit_queue: Default::default(),
            gpu_normal_ids: FxHashSet::default(),
            normal_groups: FxHashMap::default(),
            edit_stats: (0, 0.0, 0, 0.0),
            asked_coarse: 0,
            trace: LodTrace::default(),
        }
    }

    /// The refinement's counters since the last call, and zero them.
    pub fn take_trace(&mut self) -> LodTrace {
        if let Some(rt) = self.terrain.as_mut() {
            self.trace.waits = std::mem::take(&mut rt.waits);
            let (whole, coarse) = rt.job.regions_held();
            self.trace.regions = (whole, coarse, rt.job.region_clears);
        }
        std::mem::take(&mut self.trace)
    }

    /// Reset node store and optional terrain runtime for a newly loaded scene.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_for_scene(
        &mut self,
        ctx: &GpuContext,
        shaders: &mut ShaderLibrary,
        atlas: &mut BrickAtlas,
        terrain_spec: Option<TerrainSpec>,
        seed: i32,
        prefabs: FxHashMap<String, Prefab>,
        palette: Palette,
        exclusions: Vec<[f64; 4]>,
        carves: Vec<tp_scene::scatter::Carve>,
        view_m: f64,
    ) -> Result<(), RenderError> {
        if let Some(ref mut rt) = self.terrain {
            rt.gpu_gen.cancel_pending_async(&ctx.device);
        }
        self.pending_gen.clear();
        self.in_flight.clear();
        self.batches_done = self.batches_sent;
        self.deferred.clear();
        self.places_asked.clear();
        self.asked_queue.clear();
        self.pressure = 0.0;
        self.memory_scale = 1.0;
        self.over_target = false;
        self.unseen = 0.0;
        self.near_reserve = 0.0;
        self.turn = turn::Turn::default();
        self.pressed_at = None;
        self.edited_first.clear();
        self.sent.clear();
        (self.packing, self.packed, self.let_go) = (None, Vec::new(), Vec::new());
        self.walk = None;
        self.walked_whole = None;
        self.want_queue.clear();
        (self.want_next, self.fine_next) = (0, 0);
        // (an atlas a scene before grew starts again at its first size: its rows and memory are the scene's, `ville` left 256 MB)
        if atlas.layers() > crate::atlas::INITIAL_ATLAS_LAYERS
            || atlas.data_bytes() > 64 << 20
        {
            let version = atlas.version;
            *atlas = BrickAtlas::new(&ctx.device);
            atlas.version = version + 1;
        } else {
            atlas.clear();
        }
        // (the tree before freed on a thread of its own)
        crate::drop_later(std::mem::replace(&mut self.store, BrickTree::new(0, IVec3::ONE, IVec3::ZERO)));
        self.appearance = Default::default();
        self.tree_rows.clear();
        self.dirty_nodes.clear();
        self.dirty_masks.clear();
        self.normal_jobs.clear();
        self.contact.clear();
        self.surface_rows.clear();
        self.pending_normals.clear();
        self.sun_dirty_boxes.clear();
        self.roots_dirty = true;
        self.edits = Default::default();
        self.edit_queue = Default::default();
        self.gpu_normal_ids.clear();
        self.normal_groups.clear();
        self.edit_stats = (0, 0.0, 0, 0.0);
        (self.tables_seen, self.tables_grown) = ([0; 6], Vec::new());

        if let Some(spec) = terrain_spec {
            let rt = TerrainRuntime::new(ctx, shaders, spec, seed, prefabs, palette, exclusions, carves, view_m)?;
            self.store = BrickTree::new(
                rt.root_level,
                IVec3::new(rt.slots[0], rt.slots[1], rt.slots[2]),
                IVec3::ZERO,
            );
            self.terrain = Some(rt);
        } else {
            self.store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
            self.terrain = None;
        }

        let cap = self.store.capacity();
        self.tree_table.clear();
        self.tree_table.resize(cap * 4, 0);
        self.tree_mask.clear();
        self.tree_mask.resize(cap * 2, 0);
        self.tree_own.clear();
        self.tree_own.resize(cap * 2, 0);
        self.tree_gpu_mask.clear();
        self.tree_gpu_mask.resize(cap * 4, 0);
        self.node_coords_cpu.clear();
        self.node_coords_cpu.resize(cap * 4, -1);
        self.ensure_gpu_buffers(&ctx.device);
        Ok(())
    }

    /// Debug: the finest leaf of the terrain tree whose box holds world point `p`: its level, box coordinates, kind,
    /// open flag and whether it is hidden (a probe for `tp-bench gpu --probe`).
    pub fn leaf_at(&self, p: [f64; 3]) -> Option<(u8, [i32; 3], i32, i32, bool)> {
        let rt = self.terrain.as_ref()?;
        let v = [(p[0] - rt.origin[0]) * 100.0, (p[1] - rt.origin[1]) * 100.0, (p[2] - rt.origin[2]) * 100.0];
        let mut best: Option<(u8, [i32; 3], i32, i32, bool)> = None;
        for (&id, &(k, bx, by, bz)) in &rt.node_coords {
            if id >= self.store.child.len() || self.store.child[id] != 0 {
                continue;
            }
            let size = 16.0 * (1u64 << k) as f64;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            if (0..3).all(|a| v[a] >= lo[a] && v[a] < lo[a] + size) && best.is_none_or(|b| k < b.0) {
                best = Some((k, [bx, by, bz], self.store.kind[id], self.store.open[id], self.store.hidden.contains(&id)));
            }
        }
        best
    }

    /// The finest cell the GPU's table shows at world point `p`: its level and matter (a ray stops there or above it). None without
    /// the root.
    pub fn shown_at(&self, p: [f64; 3]) -> Option<(u8, u8)> {
        self.shown_down_to(p, 0)
    }

    /// The same in the nodes of level `least` and over: what the fine light grid reads there, at 4 (`sky_grid.wgsl`: matterAt).
    pub fn shown_down_to(&self, p: [f64; 3], least: u8) -> Option<(u8, u8)> {
        let rt = self.terrain.as_ref()?;
        let v = [0, 1, 2].map(|a| ((p[a] - rt.origin[a]) * 100.0).floor() as i32);
        let (id, k, row) = self.displayed_down_to(rt, v, least)?;
        let at = v.map(|c| ((c >> k) & 15) as usize);
        let matter = if row < 0 { -row as u8 } else if row > 0 { self.store.cell(id, at[0] + 16 * at[1] + 256 * at[2])? } else { 0 };
        Some((k, matter))
    }

    /// The terrain's rows in the atlas (a bench's diagnostic): by level, those within `near_m` of `eye`, those before it in the
    /// view's cone (`half` radians around `forward`) and those out of it.
    pub fn census(&self, eye: [f64; 3], forward: [f64; 3], half: f64, near_m: f64) -> Vec<[usize; 3]> {
        let mut out = Vec::new();
        let Some(rt) = self.terrain.as_ref() else { return out };
        for id in self.tree_rows.keys() {
            let Some(&(k, bx, by, bz)) = rt.node_coords.get(id) else { continue };
            let side = 0.16 * (1u64 << k) as f64;
            let c = [bx, by, bz].map(|b| (b as f64 + 0.5) * side);
            let d = [0, 1, 2].map(|a| rt.origin[a] + c[a] - eye[a]);
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let dot = (d[0] * forward[0] + d[1] * forward[1] + d[2] * forward[2]) / l.max(1e-6);
            if out.len() <= k as usize {
                out.resize(k as usize + 1, [0; 3]);
            }
            let at = if l < near_m { 0 } else if dot > half.cos() || l < side { 1 } else { 2 };
            out[k as usize][at] += 1;
        }
        out
    }

    /// Record node IDs that GPU view rays wanted finer (2.0 s wall-clock TTL, matching `tree-lod.ts:503`).
    pub fn record_asked(&mut self, ids: &[u32], _frame: u32) {
        self.trace.readbacks += 1;
        if let Some(ref mut rt) = self.terrain {
            let now = Instant::now();
            // (those still leaves, the best first: what the image shows too coarse now)
            let store = &self.store;
            let (eye, detail, reach) = self.sight;
            let buried_most = if rt.outside { rt.buried_factor } else { 1.0 };
            let mut queue = std::mem::take(&mut self.asked_queue);
            queue.clear();
            for &id in ids {
                let id = id as usize;
                let Some(&(k, bx, by, bz)) = rt.node_coords.get(&id) else { continue };
                if k == 0 || store.child[id] != 0 || store.open[id] == 0 {
                    continue;
                }
                let cell = (1u64 << k) as f64;
                let size = 16.0 * cell;
                let d = [bx, by, bz]
                    .iter()
                    .zip(eye)
                    .map(|(&b, e)| (b as f64 * size - e).max(e - (b + 1) as f64 * size).max(0.0).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-3);
                let f = if store.open[id] == 2 { buried_most.min((d / 800.0).max(1.0)) } else { 1.0 };
                if cell / (d - reach).max(1e-3) / f > detail {
                    let mut key = want_first(cell / d / f, d, detail, false, false);
                    if store.open[id] == 1 {
                        key = self.turn.score(key, k, d, || {
                            let b = [bx, by, bz];
                            [0, 1, 2].map(|i| (f64::from(b[i]) + 0.5) * size - eye[i])
                        });
                    }
                    queue.push((key, id, store.stamp[id], k, bx, by, bz));
                }
            }
            queue.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            self.asked_coarse = queue.len();
            self.asked_queue = queue;
            for &id in ids {
                if id != 0 {
                    self.trace.asked_ids += 1;
                    if rt.node_coords.contains_key(&(id as usize)) {
                        self.trace.asked_known += 1;
                    }
                    rt.ray_asked.insert(id as usize, now);
                }
            }
            if rt.ray_asked.len() > 32_768 {
                rt.ray_asked
                    .retain(|_, &mut t| now.duration_since(t).as_millis() < 2000);
            }
        }
    }

    /// Encode a zero-stall copy of `tree_asked_buf` into an idle staging ring slot inside the
    /// main frame encoder.
    pub fn encode_asked_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.terrain.is_none() || self.asked_active.is_some() {
            return;
        }
        for idx in 0..self.asked_ring.len() {
            if matches!(self.asked_ring[idx].state, AskedReadState::Idle) {
                encoder.copy_buffer_to_buffer(
                    &self.tree_asked_buf,
                    0,
                    &self.asked_ring[idx].buf,
                    0,
                    (TREE_ASKED_WORDS * 4) as u64,
                );
                self.asked_ring[idx].state = AskedReadState::PendingMap;
                self.asked_active = Some(idx);
                break;
            }
        }
    }

    /// Start non-blocking `map_async` on any newly copied slot and harvest ready `tree_asked`
    /// readbacks without calling `device.poll(Wait)`.
    pub fn finish_asked_async(&mut self, device: &wgpu::Device, frame: u32) {
        if let Some(idx) = self.asked_active.take() {
            let slot = &mut self.asked_ring[idx];
            if matches!(slot.state, AskedReadState::PendingMap) {
                let (tx, rx) = mpsc::channel();
                slot.buf
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                slot.state = AskedReadState::Mapping(rx);
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let mut harvested: Vec<Vec<u32>> = Vec::new();
        for slot in &mut self.asked_ring {
            let ready = match &slot.state {
                AskedReadState::Mapping(rx) => match rx.try_recv() {
                    Ok(res) => Some(res),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => Some(Err(wgpu::BufferAsyncError)),
                },
                _ => None,
            };
            let Some(res) = ready else {
                continue;
            };
            if res.is_ok() {
                let view = slot.buf.slice(..).get_mapped_range();
                let ids: &[u32] = bytemuck::cast_slice(&view);
                harvested.push(ids.iter().copied().filter(|&id| id != 0).collect());
                drop(view);
                slot.buf.unmap();
            } else {
                slot.buf.unmap();
            }
            slot.state = AskedReadState::Idle;
        }
        for ids in harvested {
            self.record_asked(&ids, frame);
        }
    }

    /// Update atlas headroom pressure (`tree-lod.ts:press`: every 250 ms, `atlasLow` 0.06, `atlasHigh` 0.15).
    /// Under `low`, pressure rises by `0.1` per step (`0..=1` tightens `merge` `0.6 -> 0.92`,
    /// `1..=2` relaxes `detail` up to `2x`); above `high`, it eases back five times slower.
    pub fn press(&mut self, free_room: f64) {
        let now = Instant::now();
        if self
            .pressed_at
            .is_some_and(|t| now.duration_since(t).as_millis() < 250)
        {
            return;
        }
        self.pressed_at = Some(now);
        self.near_reserve = near::reserve(self.near_reserve, free_room, self.pressure);
        // (the rows behind the eye first: the whole image was drawn up to twice as coarse while half of the atlas held what is not seen)
        if free_room < 0.25 {
            self.unseen = (self.unseen + 0.1).min(1.0);
        } else if free_room > 0.40 {
            self.unseen = (self.unseen - 0.02).max(0.0);
        }
        if self.over_target {
            self.pressure = (self.pressure + 0.2).clamp(1.0, 2.0);
            if self.pressure >= 1.8 {
                self.memory_scale = (self.memory_scale + 0.125).min(4.0);
            }
        } else if free_room < 0.06 {
            self.pressure = (self.pressure + 0.1).min(2.0);
        } else if free_room > 0.15 {
            self.pressure = (self.pressure - 0.02).max(0.0);
            self.memory_scale = (self.memory_scale - 0.025).max(1.0);
        }
    }

    /// Effective angular detail threshold incorporating atlas strain (`pressure > 1`).
    #[inline]
    pub fn effective_detail(&self, base_detail: f64) -> f64 {
        base_detail * (1.0 + (self.pressure - 1.0).max(0.0)) * self.memory_scale
    }

    /// Set the snow floor elevation in terrain voxels (`sea.level` in terrain frame; `-inf` = no floor).
    pub fn set_snow_floor(&mut self, floor_voxels: f64) {
        if let Some(ref mut rt) = self.terrain {
            rt.job.set_snow_floor(floor_voxels);
            rt.gpu_gen
                .set_snow(rt.job.snow_depth() as f32, floor_voxels as f32);
        }
    }

    /// Current lying snow depth (cm) reflected in the terrain render tree.
    pub fn snow_depth(&self) -> i32 {
        self.terrain.as_ref().map_or(0, |rt| rt.snow_depth)
    }

    /// Number of surface parent nodes still queued for progressive snow refresh.
    pub fn snow_queue_len(&self) -> usize {
        self.terrain.as_ref().map_or(0, |rt| rt.snow_queue.len())
    }

    /// Update lying snow depth (cm) on the terrain generators and queue affected resident surface
    /// parents for progressive refresh (`tree-lod.ts:650-696`), nearest to the eye first.
    pub fn set_snow(&mut self, depth: i32, eye_m: Option<[f64; 3]>) {
        let Some(ref mut rt) = self.terrain else {
            return;
        };
        if depth == rt.snow_depth {
            return;
        }
        let was = rt.snow_depth;
        rt.snow_depth = depth;
        rt.job.set_snow_depth(depth as f64);
        rt.gpu_gen
            .set_snow(depth as f32, rt.job.snow_floor() as f32);
        rt.snow_queue.clear();
        rt.snow_held.clear();

        let eye_v = match eye_m {
            Some(em) => [
                (em[0] - rt.origin[0]) * 100.0,
                (em[1] - rt.origin[1]) * 100.0,
                (em[2] - rt.origin[2]) * 100.0,
            ],
            None => rt.eye_v_now,
        };
        let most = (depth.max(was) as f64) * 1.45 + 2.0;

        let mut stack: Vec<(usize, i32, i32, i32)> = Vec::new();
        for (sl, &root_id) in self.store.roots.iter().enumerate() {
            if root_id > 0 {
                if let Some([bx, by, bz]) = rt.slot_coords[sl] {
                    stack.push((root_id as usize, bx, by, bz));
                }
            }
        }
        let depth_f = depth as f64;
        let was_f = was as f64;
        while let Some((id, bx, by, bz)) = stack.pop() {
            let k = self.store.level[id];
            let first = self.store.child[id];
            if first <= 0 || k < 1 {
                continue;
            }
            let ku = k as u8;
            let first = first as usize;
            let size = (16i64 << ku) as f64;
            if let Some([least, v]) = rt.map_over(ku, bx, bz, 1) {
                let margin = size * 1.2 + most;
                let at = [bx as f64 * size, bz as f64 * size];
                let off = (by + 1) as f64 * size < least - margin || by as f64 * size > v + margin;
                if off && !rt.job.displaced_over(1 << ku, at, [at[0] + size, at[1] + size]) {
                    continue;
                }
            }
            let cell = (1i64 << (ku - 1)) as f64;
            if (depth > 0) != (was > 0)
                || (depth_f * 2.9 / cell).floor() != (was_f * 2.9 / cell).floor()
                || (depth_f * 1.1 / cell).floor() != (was_f * 1.1 / cell).floor()
            {
                let mut surface = false;
                for o in 0..8usize {
                    if self.store.open[first + o] < 2 {
                        surface = true;
                        break;
                    }
                }
                if surface {
                    let dx = (bx as f64 * size - eye_v[0])
                        .max(eye_v[0] - (bx + 1) as f64 * size)
                        .max(0.0);
                    let dy = (by as f64 * size - eye_v[1])
                        .max(eye_v[1] - (by + 1) as f64 * size)
                        .max(0.0);
                    let dz = (bz as f64 * size - eye_v[2])
                        .max(eye_v[2] - (bz + 1) as f64 * size)
                        .max(0.0);
                    let d = tp_math::hypot3(dx, dy, dz) / cell;
                    rt.snow_queue
                        .push((id, self.store.stamp[id], ku, [bx, by, bz], d));
                }
            }
            for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                let cid = first + o;
                if self.store.child[cid] > 0 {
                    stack.push((cid, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
                }
            }
        }
        // Furthest first so `pop()` gets the nearest parent first (`tree-lod.ts:694`).
        rt.snow_queue.sort_by(|a, b| b.4.total_cmp(&a.4));
    }

    /// Re-queue contact AO for fine (`k <= 1`) nodes rewritten by snow once the entire snow queue
    /// and any in-flight snow refresh batch have finished (`tree-lod.ts:takeOcclusion`, `planner.ts:2941`).
    pub fn queue_snow_occlusion(&mut self) -> usize {
        if self.pending_gen.iter().any(|p| matches!(p, PendingTerrainGen::SnowRefresh { .. })) {
            return 0;
        }
        let Some(ref mut rt) = self.terrain else {
            return 0;
        };
        if rt.snow_fine.is_empty() || !rt.snow_queue.is_empty() {
            return 0;
        }
        let list = std::mem::take(&mut rt.snow_fine);
        let mut queued = 0usize;
        for id in list {
            let Some(&row) = self.tree_rows.get(&id) else {
                continue;
            };
            let Some(&(k, bx, by, bz)) = rt.node_coords.get(&id) else {
                continue;
            };
            self.contact.insert(row, id, [bx, by, bz].map(|c| f64::from((2 * c + 1) << (k + 3))));
            queued += 1;
        }
        queued
    }

    /// Effective pruning hysteresis (`0.60` nominal, tightened up to `0.92` under atlas pressure).
    #[inline]
    pub fn effective_merge(&self) -> f64 {
        0.6 + (0.92 - 0.6) * self.pressure.min(1.0)
    }

    /// Non-blocking harvest of the oldest async GPU terrain generation batch when it is there (one a frame: its nodes take a
    /// millisecond or two to lay in the tree).
    fn harvest_pending_gen(&mut self, device: &wgpu::Device) -> Result<usize, RenderError> {
        let Some(ref mut rt) = self.terrain else {
            self.pending_gen.clear();
            return Ok(0);
        };
        let t_read = Instant::now();
        let Some(res) = rt.gpu_gen.try_harvest_nodes(device) else {
            return Ok(0);
        };
        let read = t_read.elapsed().as_secs_f64() * 1000.0;
        self.trace.harvest[1] += read;
        self.trace.harvest_most[1] = self.trace.harvest_most[1].max(read);
        let t_apply = Instant::now();
        let Some(pending) = self.pending_gen.pop_front() else {
            return Ok(0);
        };
        self.batches_done += 1;
        // (the refresh sent with this batch, if it was one; a batch that came back wrong is sent again)
        let refreshed = if rt.refresh_sent.front().is_some_and(|r| r.0 <= self.batches_done) { rt.refresh_sent.pop_front() } else { None };
        let out = match res {
            Ok(out) => out,
            // (a batch lost: its parents wanted again)
            Err(e) => {
                self.in_flight.clear();
                self.edit_queue.fine_sent.clear();
                if let Some((_, parents)) = refreshed {
                    rt.refresh_queue.extend(parents);
                }
                if let PendingTerrainGen::EditParents(parents) = pending {
                    self.edit_queue.ask_parents_again(parents);
                }
                return Err(e);
            }
        };
        let r_lvl = rt.root_level;
        let mut integrated = 0usize;
        // (the nodes arrived, which take their stored edits once all are in: `override`)
        let mut arrivals: Vec<(usize, u8, [i32; 3])> = Vec::new();
        let mut made: Vec<(u8, [i32; 3], Box<[u8; BRICK_CELLS]>)> = Vec::new();

        match pending {
            PendingTerrainGen::EditParents(parents) => {
                made.extend(parents.into_iter().enumerate().map(|(i, (k, b))| (k, b, generated_cells(&out, i))));
            }
            PendingTerrainGen::Roots { entries, corner } => {
                // (the window may have moved meanwhile: the roots still in it are kept)
                let (now, slots) = (rt.corner.unwrap_or(corner), rt.slots);
                for (i, (slot_idx, bx, by, bz)) in entries.into_iter().enumerate() {
                    let inside = [bx, by, bz].iter().zip(now).zip(slots).all(|((&b, c), n)| b >= c && b < c + n);
                    if !inside || rt.slot_coords[slot_idx].is_some() || self.store.roots[slot_idx] > 0 {
                        continue;
                    }
                    let id = self.store.alloc(1);
                    self.store.level[id] = r_lvl as i32;
                    self.store.parent[id] = -1;
                    self.store.child[id] = 0;
                    apply_generated_node(
                        &mut self.store,
                        &mut self.pending_normals,
                        id,
                        i,
                        &out,
                        true,
                    );
                    self.store.roots[slot_idx] = id as i32;
                    rt.slot_coords[slot_idx] = Some([bx, by, bz]);
                    rt.node_coords.insert(id, (r_lvl, bx, by, bz));
                    self.roots_dirty = true;
                    integrated += 1;
                    arrivals.push((id, r_lvl, [bx, by, bz]));
                }
            }
            PendingTerrainGen::Children { parents, inst_empty } => {
                let mut prefetch: Vec<(u8, i32, i32, i32)> = Vec::new();
                for (p_idx, (pid, p_stamp, k, bx, by, bz)) in parents.into_iter().enumerate() {
                    self.in_flight.remove(&pid);
                    // (one asked with its own parent's children, in the tree since)
                    let pid = if pid == UNPLACED {
                        self.edit_queue.fine_sent.remove(&(k, [bx, by, bz]));
                        match deepest_node(rt, &self.store, k, [bx, by, bz]) {
                            (id, l) if l == k && id > 0 => id,
                            _ => continue,
                        }
                    } else if pid >= self.store.stamp.len() || self.store.stamp[pid] != p_stamp {
                        continue;
                    } else {
                        pid
                    };
                    if self.store.child[pid] != 0 {
                        continue;
                    }
                    let first = self.store.alloc(8);
                    self.store.child[pid] = first as i32;
                    self.store.dirty.insert(pid);
                    let ck = k - 1;
                    for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                        let cid = first + o;
                        let cbx = 2 * bx + ox;
                        let cby = 2 * by + oy;
                        let cbz = 2 * bz + oz;
                        self.store.level[cid] = ck as i32;
                        self.store.parent[cid] = pid as i32;
                        self.store.child[cid] = 0;
                        apply_generated_node(
                            &mut self.store,
                            &mut self.pending_normals,
                            cid,
                            p_idx * 8 + o,
                            &out,
                            false,
                        );
                        if self.store.open[cid] == 1
                            && self.store.kind[cid] == 0
                            && inst_empty[p_idx * 8 + o]
                            && rt.is_provably_empty_sky(ck, cbx, cby, cbz)
                        {
                            self.store.open[cid] = 0;
                        }
                        rt.node_coords.insert(cid, (ck, cbx, cby, cbz));
                        arrivals.push((cid, ck, [cbx, cby, cbz]));
                    }
                    integrated += 8;
                    // (its children still too coarse where they stand: the regions their own children will read asked for now)
                    if self.prefetch_regions && ck > 0 && ck <= STAMPED_MOST + 1 {
                        let (eye, detail, reach) = self.sight;
                        let cell = (1u64 << ck) as f64;
                        let size = 16.0 * cell;
                        for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                            let cid = first + o;
                            if self.store.open[cid] != 1 || self.store.kind[cid] != 0 {
                                continue;
                            }
                            let b = [2 * bx + ox, 2 * by + oy, 2 * bz + oz];
                            let d = (0..3)
                                .map(|a| (b[a] as f64 * size - eye[a]).max(eye[a] - (b[a] + 1) as f64 * size).max(0.0).powi(2))
                                .sum::<f64>()
                                .sqrt()
                                .max(1e-3);
                            if cell / (d - reach).max(1e-3) > detail {
                                prefetch.push((ck, b[0], b[1], b[2]));
                            }
                        }
                    }
                    // (asked by the rays: its children still too coarse asked for as well, at its own asking's time)
                    if self.follow_asks && ck > 0 {
                        if let Some(&t_ask) = rt.ray_asked.get(&pid) {
                            let (eye, detail, reach) = self.sight;
                            let cell = (1u64 << ck) as f64;
                            let size = 16.0 * cell;
                            for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                                let cid = first + o;
                                // (a uniform, sure or buried one never: what the rays see of it asks)
                                if self.store.open[cid] != 1 || self.store.kind[cid] != 0 {
                                    continue;
                                }
                                let b = [2 * bx + ox, 2 * by + oy, 2 * bz + oz];
                                let d = (0..3)
                                    .map(|a| (b[a] as f64 * size - eye[a]).max(eye[a] - (b[a] + 1) as f64 * size).max(0.0).powi(2))
                                    .sum::<f64>()
                                    .sqrt()
                                    .max(1e-3);
                                if cell / (d - reach).max(1e-3) > detail {
                                    rt.ray_asked.insert(cid, t_ask);
                                    let key = want_first(cell / d, d, detail, false, false);
                                    let key = self.turn.score(key, ck, d, || {
                                        [0, 1, 2].map(|i| (f64::from(b[i]) + 0.5) * size - eye[i])
                                    });
                                    self.asked_queue.push((key, cid, self.store.stamp[cid], ck, b[0], b[1], b[2]));
                                    self.trace.followed += 1;
                                }
                            }
                        }
                    }
                }
                // (the queue the best last, as `record_asked` leaves it)
                if self.follow_asks {
                    self.asked_queue.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                }
                rt.prefetch_regions(&prefetch);
            }
            PendingTerrainGen::SnowRefresh { parents, inst_empty } => {
                integrated += apply_snow_refresh(
                    &mut self.store,
                    &mut self.pending_normals,
                    &self.edits,
                    rt,
                    &parents,
                    &inst_empty,
                    &out,
                    &mut self.sun_dirty_boxes,
                );
            }
        }
        for (id, k, b) in arrivals {
            self.arrived_edited(id, k, b);
        }
        if !made.is_empty() {
            self.parents_arrived(made);
        }
        let taken = t_apply.elapsed().as_secs_f64() * 1000.0;
        self.trace.harvest[2] += taken;
        self.trace.harvest_most[2] = self.trace.harvest_most[2].max(taken);
        Ok(integrated)
    }

    /// Why the last image had fewer parents made than its budget lets it, and how many fewer: `card`, the batches sent before still being made; `room`, the atlas has no more;
    /// `looks`, the time to look at them spent; `late`, `LATE_MOST` of them put off; `read`, `WANT_SCAN` of them read; `snow`, the snow's first; `fine`, those left are hardly seen,
    /// over their share; `queue`, none left; `designs`, the plants of those chosen still being made; `other`,
    /// none of these.
    pub fn take_short(&mut self) -> Option<(&'static str, usize)> {
        self.short.take()
    }

    /// What nodes were put off for since the last call: their plants' places, then their plants' designs (two ways), their tiles of a given relief; then the regions
    /// of plants still to be placed, and how many times those held were too many and half of them let go. For a game's record of its frames (`TP_FRAMES`): what a land that stays coarse waits for.
    pub fn take_waits(&mut self) -> ([u64; 4], usize, u64) {
        let Some(rt) = self.terrain.as_mut() else { return ([0; 4], 0, 0) };
        #[cfg(not(target_arch = "wasm32"))]
        let regions = rt.region_thread.as_ref().map_or(0, |t| t.waiting());
        #[cfg(target_arch = "wasm32")]
        let regions = 0;
        (std::mem::take(&mut rt.waits), regions, rt.job.region_clears)
    }

    /// The wants still waiting that the eye sees too coarse (over twice the detail asked): how late the world is on the walk.
    pub fn coarse_left(&self) -> usize {
        let walked = self.want_queue[self.want_next.min(self.want_queue.len())..].partition_point(|w| w.0 >= SEEN_COARSE);
        walked + self.asked_queue.len() - self.asked_queue.partition_point(|w| w.0 < SEEN_COARSE)
    }

    /// Advance terrain toroidal root window and generate/refine visible LOD nodes around `eye_m`.
    /// During live rendering (`warm_frustum.is_none()`), GPU generation runs completely asynchronously
    /// without ever stalling CPU on `device.poll(Wait)`. Returns the number of newly integrated nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn step_terrain(
        &mut self,
        ctx: &GpuContext,
        eye_m: [f64; 3],
        forward: [f64; 3],
        base_detail: f64,
        detail_reach_voxels: f64,
        max_gen_nodes: usize,
        _frame: u32,
        warm_frustum: Option<WarmFrustum>,
    ) -> Result<usize, RenderError> {
        let warm_up_mode = warm_frustum.is_some();
        if self.near_retention == 3 {
            self.turn.observe(Instant::now(), forward, if warm_up_mode { None } else { self.near_view });
        }
        self.edit_queue.eye = eye_m;
        self.trace.frames += 1;
        if !self.pending_gen.is_empty() {
            self.trace.busy_frames += 1;
        }
        let t_part = Instant::now();
        if let Some(rt) = self.terrain.as_mut().filter(|_| !warm_up_mode) {
            rt.gpu_gen.pump_near(ctx, PAGE_MOST);
        }
        let pumped = t_part.elapsed().as_secs_f64() * 1000.0;
        let mut generated = self.harvest_pending_gen(&ctx.device)?;
        self.step_parts = StepParts { harvest: t_part.elapsed().as_secs_f64() * 1000.0, ..StepParts::default() };
        self.trace.harvest[0] += pumped;
        self.trace.harvest_most[0] = self.trace.harvest_most[0].max(pumped);
        let t_part = Instant::now();
        if warm_up_mode && !self.pending_gen.is_empty() {
            if let Some(ref mut rt) = self.terrain {
                rt.gpu_gen.cancel_pending_async(&ctx.device);
            }
            for p in self.pending_gen.drain(..) {
                if let PendingTerrainGen::EditParents(parents) = p {
                    self.edit_queue.ask_parents_again(parents);
                }
            }
            self.in_flight.clear();
            self.edit_queue.fine_sent.clear();
            self.batches_done = self.batches_sent;
            if let Some(rt) = self.terrain.as_mut() {
                for (_, parents) in rt.refresh_sent.drain(..) {
                    rt.refresh_queue.extend(parents);
                }
            }
        }

        if !warm_up_mode {
            // (in turn, a batch comes back an image: the plants' first each time, the ground a blast opened stood in blocks until the last of them had left)
            let ground_first = self.terrain.as_ref().is_some_and(|rt| rt.refreshed_last);
            if ground_first {
                self.submit_edit_children(ctx)?;
            }
            self.submit_refresh(ctx)?;
            self.submit_edit_parents(ctx)?;
            if !ground_first {
                self.submit_edit_children(ctx)?;
            }
        }

        let detail = self.effective_detail(base_detail);
        let merge = self.effective_merge();

        let Some(ref mut rt) = self.terrain else {
            return Ok(generated);
        };

        let r_lvl = rt.root_level;
        let root_size = rt.root_size_voxels();
        let slots = rt.slots;
        let eye_v = [
            (eye_m[0] - rt.origin[0]) * 100.0,
            (eye_m[1] - rt.origin[1]) * 100.0,
            (eye_m[2] - rt.origin[2]) * 100.0,
        ];
        rt.eye_v_now = eye_v;
        self.sight = (eye_v, detail, detail_reach_voxels);
        self.forward = forward;

        // Determine if eye is above or below terrain surface (`outside`).
        // (a given relief's ground asked of the background threads before the eye is over it: told as before until it is there)
        if rt.ground_ready(eye_m[0], eye_m[2], 2.0) || warm_up_mode {
            let surf_v = rt
                .surface_at(eye_m[0], eye_m[2])
                .map(|y| (y - rt.origin[1]) * 100.0)
                .unwrap_or(f64::NAN);
            rt.outside = !surf_v.is_finite() || eye_v[1] > surf_v - 150.0;
        }

        // 1. Update toroidal root window corner centered on eye.
        let want_corner = [
            (eye_v[0] / root_size as f64).floor() as i32 - slots[0] / 2,
            (eye_v[1] / root_size as f64).floor() as i32 - slots[1] / 2,
            (eye_v[2] / root_size as f64).floor() as i32 - slots[2] / 2,
        ];

        let mut missing_roots: Vec<(usize, i32, i32, i32)> = Vec::new();
        let corner_changed = rt.corner != Some(want_corner);
        if corner_changed {
            rt.corner = Some(want_corner);
            self.roots_dirty = true;
        }
        let corner = rt.corner.unwrap();

        for rz in 0..slots[2] {
            let bz = corner[2] + rz;
            let sz = bz.rem_euclid(slots[2]);
            for ry in 0..slots[1] {
                let by = corner[1] + ry;
                let sy = by.rem_euclid(slots[1]);
                for rx in 0..slots[0] {
                    let bx = corner[0] + rx;
                    let sx = bx.rem_euclid(slots[0]);
                    let slot_idx = (sx + slots[0] * (sy + slots[1] * sz)) as usize;
                    if rt.slot_coords[slot_idx] != Some([bx, by, bz]) {
                        // Drop old root in this slot if occupied.
                        let old_id = self.store.roots[slot_idx];
                        if old_id > 0 {
                            drop_subtree_coords(&self.store, old_id as usize, &mut rt.node_coords);
                            self.store.drop_root(old_id as usize);
                            self.store.roots[slot_idx] = 0;
                            self.roots_dirty = true;
                        }
                        // (the slot empty until its new root arrives: left with its old coordinates, every batch of roots
                        // for it was thrown away as filled and asked again the next frame, and the tree refined nothing
                        // more once the eye had crossed into another root cell)
                        rt.slot_coords[slot_idx] = None;
                        missing_roots.push((slot_idx, bx, by, bz));
                    }
                }
            }
        }

        // 2. Generate missing roots nearest to eye (sync in warm_up, non-blocking async live).
        // (one batch of roots at a time: those missing are asked again each frame)
        let roots_in_flight = self.pending_gen.iter().any(|p| matches!(p, PendingTerrainGen::Roots { .. }));
        if !missing_roots.is_empty() && (warm_up_mode || (!roots_in_flight && rt.gpu_gen.can_submit())) {
            missing_roots.sort_by(|a, b| {
                let da = root_dist2(a.1, a.2, a.3, root_size, eye_v);
                let db = root_dist2(b.1, b.2, b.3, root_size, eye_v);
                da.total_cmp(&db)
            });
            if warm_up_mode {
                let root_cap = 2048usize;
                let total_to_gen = missing_roots.len();
                let mut offset = 0usize;
                while offset < total_to_gen {
                    let batch_n = (total_to_gen - offset).min(root_cap);
                    let batch = &missing_roots[offset..offset + batch_n];
                    let mut coords: Vec<[i32; 4]> = Vec::with_capacity(batch.len());
                    let mut node_keys: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(batch.len());
                    for &(_, bx, by, bz) in batch {
                        coords.push([r_lvl as i32, bx, by, bz]);
                        node_keys.push((r_lvl, bx, by, bz));
                    }
                    let insts: Vec<Vec<GpuNodeInstance>> =
                        rt.instances_for_batch(ctx, &node_keys, true).into_iter().map(Option::unwrap_or_default).collect();
                    let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
                    let carves = rt.node_carves(&node_keys);
                    let carve_refs = carve_refs(&carves);
                    let out = rt.gpu_gen.generate_nodes(
                        ctx,
                        &coords,
                        Some(&inst_refs),
                        carve_refs.as_deref(),
                        rt.outside,
                        None,
                    )?;
                    for (i, &(slot_idx, bx, by, bz)) in batch.iter().enumerate() {
                        let id = self.store.alloc(1);
                        self.store.level[id] = r_lvl as i32;
                        self.store.parent[id] = -1;
                        self.store.child[id] = 0;
                        apply_generated_node(
                            &mut self.store,
                            &mut self.pending_normals,
                            id,
                            i,
                            &out,
                            true,
                        );
                        self.store.roots[slot_idx] = id as i32;
                        rt.slot_coords[slot_idx] = Some([bx, by, bz]);
                        rt.node_coords.insert(id, (r_lvl, bx, by, bz));
                        self.roots_dirty = true;
                    }
                    generated += batch.len();
                    offset += batch_n;
                }
            } else {
                let root_cap = max_gen_nodes.clamp(128, 1024).min(rt.gpu_gen.batch_most());
                let asked: Vec<(usize, i32, i32, i32)> =
                    missing_roots.into_iter().take(root_cap).collect();
                let node_keys: Vec<(u8, i32, i32, i32)> = asked.iter().map(|&(_, bx, by, bz)| (r_lvl, bx, by, bz)).collect();
                // (those whose scattered objects are still built: at a later frame, never waited for)
                let found = rt.instances_for_batch(ctx, &node_keys, !self.detach_scatter);
                let mut batch: Vec<(usize, i32, i32, i32)> = Vec::with_capacity(asked.len());
                let mut insts: Vec<Vec<GpuNodeInstance>> = Vec::with_capacity(asked.len());
                for (e, list) in asked.into_iter().zip(found) {
                    if let Some(list) = list {
                        batch.push(e);
                        insts.push(list);
                    }
                }
                let coords: Vec<[i32; 4]> = batch.iter().map(|&(_, bx, by, bz)| [r_lvl as i32, bx, by, bz]).collect();
                let node_keys: Vec<(u8, i32, i32, i32)> = batch.iter().map(|&(_, bx, by, bz)| (r_lvl, bx, by, bz)).collect();
                let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
                let carves = rt.node_carves(&node_keys);
                let carve_refs = carve_refs(&carves);
                if !batch.is_empty() {
                    rt.gpu_gen.submit_nodes(
                        ctx,
                        &coords,
                        Some(&inst_refs),
                        carve_refs.as_deref(),
                        rt.outside,
                        None,
                    )?;
                    self.trace.root_batches += 1;
                    self.batches_sent += 1;
                    self.pending_gen.push_back(PendingTerrainGen::Roots {
                        entries: batch,
                        corner,
                    });
                }
            }
        }

        self.step_parts.roots = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_part = Instant::now();
        // 3. Select leaves wanting subdivision and internal nodes wanting pruning.
        let split2 = detail * detail;
        let join2 = (detail * merge) * (detail * merge);
        // Immediate 360-degree near bubble (`20 m` surface / `8 m` buried, matching `tree-lod.ts:290-291`)
        // keeps the foreground crisp without waiting for a `treeAsked` round-trip while moving or turning;
        // distant visible terrain (`20 m..horizon`) refines on-demand via `treeAsked` (2.0 s wall-clock TTL).
        let near2 = 2000.0 * 2000.0;
        let near_buried2 = 800.0 * 800.0;
        let warm_bubble2 = 1200.0 * 1200.0;
        let warm_near_prio2 = 2400.0 * 2400.0;
        let warm_mid_prio2 = 5500.0 * 5500.0;
        let buried_f = if rt.outside { rt.buried_factor } else { 1.0 };
        let now = Instant::now();

        // (the walk of the tree, `tree-lod.ts:step`: from the eye where it began, a few ms a frame; during the warm-up whole, at once)
        if warm_up_mode {
            self.walk = None;
        }
        let mut walk = match self.walk.take() {
            Some(w) => w,
            None => {
                let unseen = if warm_up_mode { 1.0 } else { 1.0 + (UNSEEN_COARSER - 1.0) * self.unseen };
                let view = if !warm_up_mode && self.near_retention > 0 && unseen > 1.0 { self.near_view } else { None };
                let mut w = TreeWalk { eye_v, forward, split2, join2, buried_f, unseen, view, stack: Vec::new(), wants: Vec::new(), pruned: false };
                // (begun again without end, it took up to `walk_ms` of every image, the eye still and all made)
                let still = !warm_up_mode && generated == 0 && self.pending_gen.is_empty() && self.asked_queue.is_empty();
                let rests = still && self.walked_whole.as_ref().is_some_and(|r| r.holds(eye_v, forward, [split2, join2, buried_f, unseen]));
                let roots = if rests { &[][..] } else { &self.store.roots[..] };
                for (slot_idx, &root_id) in roots.iter().enumerate() {
                    if root_id <= 0 {
                        continue;
                    }
                    if let Some([bx, by, bz]) = rt.slot_coords[slot_idx] {
                        let id = root_id as usize;
                        w.stack.push((id, self.store.stamp[id], r_lvl, bx, by, bz));
                    }
                }
                w
            }
        };
        let (weye, wfwd, split2, join2, buried_f) = (walk.eye_v, walk.forward, walk.split2, walk.join2, walk.buried_f);
        let started = Instant::now();
        let mut walked = 0usize;
        while let Some((id, stamp, k, bx, by, bz)) = walk.stack.pop() {
            // (a few ms a frame, the rest at the next: `step(ms)`)
            walked += 1;
            if !warm_up_mode && walked & 255 == 0 && started.elapsed().as_secs_f64() * 1000.0 > self.walk_ms {
                walk.stack.push((id, stamp, k, bx, by, bz));
                break;
            }
            // (freed meanwhile)
            if id >= self.store.stamp.len() || self.store.stamp[id] != stamp {
                continue;
            }
            let cell = (1u64 << k) as f64;
            let size = 16.0 * cell;
            let lo = [bx as f64 * size, by as f64 * size, bz as f64 * size];
            let dx = (lo[0] - weye[0]).max(0.0).max(weye[0] - lo[0] - size);
            let dy = (lo[1] - weye[1]).max(0.0).max(weye[1] - lo[1] - size);
            let dz = (lo[2] - weye[2]).max(0.0).max(weye[2] - lo[2] - size);
            let d2 = (dx * dx + dy * dy + dz * dz).max(1e-6);
            let d = d2.sqrt();
            let buried = self.store.open[id] == 2;
            let f = if buried {
                buried_f.min((d / 800.0).max(1.0))
            } else {
                1.0
            };
            let cc = [
                lo[0] + size * 0.5 - weye[0],
                lo[1] + size * 0.5 - weye[1],
                lo[2] + size * 0.5 - weye[2],
            ];
            let cc_len = (cc[0] * cc[0] + cc[1] * cc[1] + cc[2] * cc[2]).sqrt().max(1.0);
            let dot_fwd = (cc[0] * wfwd[0] + cc[1] * wfwd[1] + cc[2] * wfwd[2]) / cc_len;
            let behind = d2 > size * size && (dot_fwd < 0.25 || (d > 1000.0
                && walk.view.is_some_and(|v| near::outside(v, cc, dot_fwd * cc_len, size))));
            // (short of rows: out of the view as if that much farther, for its children to come as for them to go)
            let child = self.store.child[id];
            let profile = if buried || self.store.open[id] == 3 { 0 } else { self.near_retention };
            let g = near::factor(profile, d, behind, child != 0, walk.unseen, self.pressure, self.near_reserve);
            let lod_d = (d - detail_reach_voxels / g).max(1e-3);
            let r2 = (cell * cell) / (lod_d * lod_d) / (f * f * g * g);

            if child != 0 {
                if r2 < join2 {
                    // (merged where it stands, its subtree's rows released at `sync_nodes`)
                    if child > 0 {
                        for o in 0..8 {
                            drop_subtree_coords(&self.store, child as usize + o, &mut rt.node_coords);
                        }
                        self.store.prune(id);
                        walk.pruned = true;
                    }
                } else if k > 0 {
                    let first = child as usize;
                    for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                        let cid = first + o;
                        if self.store.child[cid] != 0 || self.store.open[cid] != 0 {
                            walk.stack.push((cid, self.store.stamp[cid], k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
                        }
                    }
                }
                continue;
            }

            if k == 0 || self.store.open[id] == 0 || r2 <= split2 {
                continue;
            }
            self.trace.leaves_coarse += 1;
            let soil = self.store.open[id] == 3;
            let seen_only = soil || self.store.kind[id] > 0;
            let near_limit = if buried { near_buried2 } else { near2 };
            let is_far = near::demand_only(self.near_retention, d, buried)
                || (d2 > near_limit && !(self.near_retention > 0 && !buried && self.store.kind[id] < 0
                    && near::anticipate(d, r2, split2, self.unseen, self.pressure)));
            let asked_recently = rt
                .ray_asked
                .get(&id)
                .is_some_and(|&t_ask| now.duration_since(t_ask).as_millis() < 2000);
            if let Some(wf) = warm_frustum {
                // During warm-up, skip buried soil (`open == 3`), and skip far uniform-solid nodes
                // (`kind > 0`) while still refining near (`<= 12 m`) uniform-but-open cliff boundary
                // bricks so coarse solid wedges never poke through steep Level-0 cliffs.
                if soil || (self.store.kind[id] > 0 && d2 > warm_bubble2) {
                    continue;
                }
                let in_bubble = d2 <= warm_bubble2;
                let in_frustum = if in_bubble {
                    true
                } else {
                    let rad = 0.87 * size;
                    let z = cc[0] * wfwd[0] + cc[1] * wfwd[1] + cc[2] * wfwd[2];
                    if z + rad <= 0.0 {
                        false
                    } else {
                        let x = cc[0] * wf.right[0] + cc[1] * wf.right[1] + cc[2] * wf.right[2];
                        let y = cc[0] * wf.up[0] + cc[1] * wf.up[1] + cc[2] * wf.up[2];
                        let zp = z.max(0.0);
                        x.abs() <= zp * wf.fov_x + rad * wf.sec_x
                            && y.abs() <= zp * wf.fov_y + rad * wf.sec_y
                    }
                };
                if !in_frustum {
                    continue;
                }
            } else if (seen_only || is_far) && !asked_recently {
                // (far, unasked: refined while `coarse_ahead` times coarser than wanted, a uniform or buried node never)
                let ahead = self.coarse_ahead;
                if seen_only || !(ahead > 1.0 && r2 > split2 * ahead * ahead) {
                    self.trace.skipped_unasked += 1;
                    continue;
                }
            }
            self.trace.wants += 1;
            if asked_recently {
                self.trace.wants_asked += 1;
            }

            // Exact `tree-lod.ts:514` parity: `want_key` uses true box distance `d` (NOT `lod_d = d - reach`),
            // so leaves within `detail_reach` behind the camera never get `apparent = cell / 1e-3`
            // (128M score) and starve visible coarse trees ahead of the eye!
            let apparent = cell / d / f;
            let urgent = warm_up_mode || asked_recently;
            let mut key = want_first(
                apparent,
                d,
                detail,
                behind,
                !warm_up_mode && !asked_recently,
            );
            if profile == 3 && asked_recently && !behind {
                key = self.turn.score(key, k, d, || cc);
            }
            // Fill interrupted surfaces at arm's reach before remote fine work.
            // Keep the coarse queue and its visible ray requests ahead of these.
            if profile > 0 && !urgent && d <= 500.0 && self.store.kind[id] < 0 {
                key = key.max(if behind { 40.0 } else { 80.0 } + 10.0 * (1.0 - d / 500.0));
            }
            if warm_up_mode {
                if !behind && d2 <= warm_near_prio2 {
                    key += 2e6;
                } else if !behind && d2 <= warm_mid_prio2 {
                    key += 1e6;
                } else if d2 <= warm_bubble2 {
                    key += 5e5;
                }
            }
            walk.wants.push((key, id, stamp, k, bx, by, bz, urgent));
        }
        self.step_parts.walk = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_part = Instant::now();
        if walk.stack.is_empty() {
            if walked > 0 {
                let found = walk.pruned || !walk.wants.is_empty();
                self.walked_whole = (!found).then(|| WalkedWhole { at: Instant::now(), eye_v: weye, forward: wfwd, detail: [split2, join2, buried_f, walk.unseen] });
            }
            // (its end: the wants the best first, sent from here as the generator frees up)
            priority::schedule(std::mem::take(&mut walk.wants), &mut self.want_queue);
            self.fine_next = self.want_queue.partition_point(|w| w.0 >= SEEN_COARSE);
            self.want_next = 0;
        } else {
            self.walk = Some(walk);
        }
        self.step_parts.sort = t_part.elapsed().as_secs_f64() * 1000.0;
        let t_prelude = Instant::now();

        // 4. Generate highest-priority leaves in one GPU batch (sync in warm_up, async live).
        // (no more parents than the atlas's room holds their 8 children past `EDIT_ROWS` rows and the nodes waiting for one: asked without
        // rows, a full atlas's children waited for them, their parents drawn instead)
        let leaf_budget = max_gen_nodes.min(rt.gpu_gen.batch_most());
        let room_parents = near::admission(self.rows_room, self.cell_room, self.store.modified.len(), self.in_flight.len());
        let max_parents = (leaf_budget / 8).max(1).min(room_parents).min(if warm_up_mode { usize::MAX } else { self.most_parents });
        let allowed = if warm_up_mode { 0 } else { (leaf_budget / 8).min(self.most_parents) };
        let mut why = if !rt.gpu_gen.can_submit() {
            "card"
        } else if room_parents < allowed {
            "room"
        } else {
            "other"
        };
        let mut wants: Vec<(f64, usize, u8, i32, i32, i32)> = Vec::new();
        let snow_waiting = !warm_up_mode && !rt.snow_queue.is_empty();
        if leaf_budget >= 8 && max_parents >= 1 && (warm_up_mode || rt.gpu_gen.can_submit()) {
            // (what the rays of the last readback want finer first, the best first; then the walk's, seen or not)
            // (Session 39: a parent left for its regions asked again as soon as some come back, not 100 ms later: nearly every new parent of
            // a turn waited once for its regions, 3 000 to 13 000 children a second)
            // (not all of them at each lot that comes, where those ready are looked for: thousands of far ones, the first of the queue, took every frame's looks)
            let t_regions = Instant::now();
            let choose = !warm_up_mode && self.detach_scatter && rt.places_apart();
            if rt.regions_arrived() && !choose {
                self.deferred.clear();
            }
            self.step_parts.prelude_regions = t_regions.elapsed().as_secs_f64() * 1000.0;
            self.deferred.retain(|_, t| now.duration_since(*t).as_millis() < DEFER_MS);
            let deferred = &self.deferred;
            let wanted = |store: &BrickTree, in_flight: &FxHashSet<usize>, id: usize, stamp: u32| {
                id < store.stamp.len()
                    && store.stamp[id] == stamp
                    && store.child[id] == 0
                    && store.open[id] != 0
                    && !in_flight.contains(&id)
                    && !deferred.contains_key(&id)
            };
            // (WANT_SCAN entries read a frame at most, the rest at the next: a queue the asks had mostly served took 22 to 29 ms to read
            // through in one frame, Session 39)
            let mut scanned = 0usize;
            // (those whose cells are hardly seen, `fine_parents` a frame at most: a walk asks for more of them than any card makes, and they took all its
            // time. Both queues have them last)
            let fine_most = if warm_up_mode { usize::MAX } else { self.fine_parents };
            let mut fine = 0usize;
            // (those whose plants are not placed yet, or whose tiles are not made, left for later and the next one looked at: the first of the queue are the
            // same from a frame to the next, and a batch of them alone was put off whole, those behind them ready)
            let mut late: Vec<usize> = Vec::new();
            let mut asks: [Vec<PlantsAsked>; 3] = Default::default();
            let places_asked = &mut self.places_asked;
            // (nor the nodes an object told to leave still stands in, finer once it has left: theirs would be made without it)
            let standing = if warm_up_mode { Vec::new() } else { rt.standing(crate::unstamp::STANDS * self.together_s) };
            let mut ready = |rt: &mut TerrainRuntime, late: &mut Vec<usize>, key: f64, id: usize, node: (u8, i32, i32, i32)| {
                if rt.stands_in(&standing, node.0, [node.1, node.2, node.3]) {
                    return false;
                }
                if !choose {
                    return true;
                }
                if t_prelude.elapsed() > LOOK_FOR {
                    // (no more time for it: those left are looked at by the next frames)
                    late.resize(LATE_MOST, id);
                    return false;
                }
                // (what it waited for last time still not there: nothing else of it is looked at)
                if let Some((t, missing)) = places_asked.get(&id) {
                    if now.duration_since(*t).as_millis() < ASK_AGAIN_MS && missing.iter().any(|&(lo, hi, dim)| !rt.job.regions_there(lo, hi, dim)) {
                        rt.waits[0] += missing.len() as u64;
                        late.push(id);
                        return false;
                    }
                }
                let Err(missing) = rt.children_ready(node) else { return true };
                late.push(id);
                if !missing.is_empty() {
                    asks[usize::from(key < SEEN_BLOCKS) + usize::from(key < SEEN_COARSE)].extend(missing.iter().copied());
                    places_asked.insert(id, (now, missing));
                }
                false
            };
            // (up to half of what a frame makes to those whose cells are hardly seen, the nearest first, while there are coarser ones too: behind all of a wide land's, the
            // trees 40 m away kept their blocks for ten seconds and more. Never over what the budget gives them: with few parents a frame, half of these was more than that, taken from
            // what the eye sees in blocks)
            let asked_fine = self.asked_queue.partition_point(|w| w.0 < SEEN_COARSE);
            let share = if warm_up_mode || asked_fine == self.asked_queue.len() && self.want_next >= self.want_queue.partition_point(|w| w.0 >= SEEN_COARSE) { 0 } else { (max_parents / 2).min(fine_most) };
            let mut from = asked_fine;
            while from > 0 && wants.len() < share && late.len() < LATE_MOST / 2 && scanned < WANT_SCAN / 2 {
                from -= 1;
                scanned += 1;
                let (key, id, stamp, k, bx, by, bz) = self.asked_queue[from];
                if wanted(&self.store, &self.in_flight, id, stamp) && ready(&mut *rt, &mut late, key, id, (k, bx, by, bz)) {
                    wants.push((key, id, k, bx, by, bz));
                }
            }
            self.asked_queue.drain(from..asked_fine);
            // (the walk's own never before the snow that waits, as below)
            while !snow_waiting && self.fine_next < self.want_queue.len() && wants.len() < share && late.len() < LATE_MOST / 2 && scanned < WANT_SCAN / 2 {
                scanned += 1;
                let (key, id, stamp, k, bx, by, bz, _) = self.want_queue[self.fine_next];
                self.fine_next += 1;
                if wanted(&self.store, &self.in_flight, id, stamp) && !wants.iter().any(|w| w.1 == id) && !late.contains(&id) && ready(&mut *rt, &mut late, key, id, (k, bx, by, bz)) {
                    wants.push((key, id, k, bx, by, bz));
                }
            }
            fine += wants.len();
            while !warm_up_mode && late.len() < LATE_MOST && wants.len() < max_parents && scanned < WANT_SCAN {
                if fine >= fine_most && self.asked_queue.last().is_some_and(|w| w.0 < SEEN_COARSE) {
                    break;
                }
                let Some((key, id, stamp, k, bx, by, bz)) = self.asked_queue.pop() else { break };
                scanned += 1;
                if wanted(&self.store, &self.in_flight, id, stamp) && !wants.iter().any(|w| w.1 == id) && ready(&mut *rt, &mut late, key, id, (k, bx, by, bz)) {
                    wants.push((key, id, k, bx, by, bz));
                    fine += usize::from(key < SEEN_COARSE);
                }
            }
            let sent: FxHashSet<usize> = wants.iter().map(|w| w.1).chain(late.iter().copied()).collect();
            // (the queue's next still wanting children: not freed, split or closed since the walk saw them;
            //  when snow refresh is queued, only urgent/asked leaves preempt progressive snow updates)
            while self.want_next < self.want_queue.len() && wants.len() < max_parents && late.len() < LATE_MOST && (warm_up_mode || scanned < WANT_SCAN) {
                scanned += 1;
                let (key, id, stamp, k, bx, by, bz, urgent) = self.want_queue[self.want_next];
                if snow_waiting && !urgent || key < SEEN_COARSE && fine >= fine_most {
                    break;
                }
                self.want_next += 1;
                if wanted(&self.store, &self.in_flight, id, stamp) && !sent.contains(&id) && ready(&mut *rt, &mut late, key, id, (k, bx, by, bz)) {
                    wants.push((key, id, k, bx, by, bz));
                    fine += usize::from(key < SEEN_COARSE);
                }
            }
            for (asks, need) in asks.iter().zip([Need::Now, Need::Next, Need::Soon]).filter(|(asks, _)| !asks.is_empty()) {
                let _ = rt.ask_regions(asks, need);
            }
            if wants.len() < max_parents {
                let next = self.want_queue.get(self.want_next);
                why = if t_prelude.elapsed() > LOOK_FOR && late.len() >= LATE_MOST {
                    "looks"
                } else if late.len() >= LATE_MOST {
                    "late"
                } else if scanned >= WANT_SCAN {
                    "read"
                } else if snow_waiting && next.is_some_and(|w| !w.7) {
                    "snow"
                } else if next.is_some() || !self.asked_queue.is_empty() {
                    if fine >= fine_most { "fine" } else { "other" }
                } else {
                    "queue"
                };
            }
            self.trace.deferred += late.len() as u64;
            self.deferred.extend(late.into_iter().map(|id| (id, now)));
            if self.places_asked.len() > 1 << 16 {
                self.places_asked.retain(|_, (t, _)| now.duration_since(*t).as_millis() < ASK_AGAIN_MS);
            }
        }
        self.short = (wants.len() < allowed).then_some((why, allowed.saturating_sub(wants.len())));
        if !wants.is_empty() {
            let mut node_keys: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(wants.len() * 8);
            for &(_, _, k, bx, by, bz) in &wants {
                for &[ox, oy, oz] in &OCT {
                    node_keys.push((k - 1, 2 * bx + ox, 2 * by + oy, 2 * bz + oz));
                }
            }
            self.step_parts.prelude = t_prelude.elapsed().as_secs_f64() * 1000.0;
            let t_inst = Instant::now();
            let found = rt.instances_for_batch(ctx, &node_keys, warm_up_mode || !self.detach_scatter);
            self.step_parts.instances = t_inst.elapsed().as_secs_f64() * 1000.0;
            // (the parents whose objects are still built on their thread: asked again a moment later, the others sent)
            let mut chosen: Vec<(f64, usize, u8, i32, i32, i32)> = Vec::with_capacity(wants.len());
            let mut insts: Vec<Vec<GpuNodeInstance>> = Vec::with_capacity(node_keys.len());
            let mut kept: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(node_keys.len());
            let mut found = found.into_iter();
            for (p, w) in wants.iter().enumerate() {
                let eight: Option<Vec<Vec<GpuNodeInstance>>> = found.by_ref().take(8).collect::<Vec<_>>().into_iter().collect();
                let Some(eight) = eight else {
                    self.trace.deferred += 1;
                    self.deferred.insert(w.1, now);
                    continue;
                };
                insts.extend(eight);
                kept.extend(&node_keys[p * 8..p * 8 + 8]);
                chosen.push(*w);
            }
            let node_keys = kept;
            let coords: Vec<[i32; 4]> = node_keys.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]).collect();
            let take_parents = chosen.len();
            if take_parents < wants.len() && allowed > 0 {
                // (told for what lacks most)
                let (dropped, before) = (wants.len() - take_parents, allowed.saturating_sub(wants.len()));
                self.short = Some((if dropped >= before { "designs" } else { why }, dropped + before));
            }
            if take_parents == 0 {
                return Ok(generated);
            }
            let t_submit = Instant::now();
            let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
            let carves = rt.node_carves(&node_keys);
            let carve_refs = carve_refs(&carves);

            if warm_up_mode {
                let out = rt.gpu_gen.generate_nodes(
                    ctx,
                    &coords,
                    Some(&inst_refs),
                    carve_refs.as_deref(),
                    rt.outside,
                    None,
                )?;
                for (p_idx, &(_, pid, k, bx, by, bz)) in chosen.iter().enumerate() {
                    if self.store.child[pid] != 0 {
                        continue;
                    }
                    let first = self.store.alloc(8);
                    self.store.child[pid] = first as i32;
                    self.store.dirty.insert(pid);
                    let ck = k - 1;
                    for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
                        let cid = first + o;
                        let cbx = 2 * bx + ox;
                        let cby = 2 * by + oy;
                        let cbz = 2 * bz + oz;
                        self.store.level[cid] = ck as i32;
                        self.store.parent[cid] = pid as i32;
                        self.store.child[cid] = 0;
                        apply_generated_node(
                            &mut self.store,
                            &mut self.pending_normals,
                            cid,
                            p_idx * 8 + o,
                            &out,
                            false,
                        );
                        if self.store.open[cid] == 1
                            && self.store.kind[cid] == 0
                            && insts[p_idx * 8 + o].is_empty()
                            && rt.is_provably_empty_sky(ck, cbx, cby, cbz)
                        {
                            self.store.open[cid] = 0;
                        }
                        rt.node_coords.insert(cid, (ck, cbx, cby, cbz));
                    }
                }
                generated += take_parents * 8;
            } else {
                rt.gpu_gen.submit_nodes(
                    ctx,
                    &coords,
                    Some(&inst_refs),
                    carve_refs.as_deref(),
                    rt.outside,
                    None,
                )?;
                self.trace.batches += 1;
                self.trace.parents_sent += take_parents as u64;
                let parents: Vec<(usize, u32, u8, i32, i32, i32)> = chosen
                    .iter()
                    .map(|&(_, pid, k, bx, by, bz)| (pid, self.store.stamp[pid], k, bx, by, bz))
                    .collect();
                let inst_empty: Vec<bool> = insts.iter().map(Vec::is_empty).collect();
                self.in_flight.extend(parents.iter().map(|p| p.0));
                self.batches_sent += 1;
                self.pending_gen.push_back(PendingTerrainGen::Children {
                    parents,
                    inst_empty,
                });
                self.step_parts.submit = t_submit.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 5. Progressive snow refresh (`tree-lod.ts:snowStep`): at most 24 parents per batch once
        //    normal root/leaf generation is idle, nearest to the eye first.
        let max_snow_parents = 24usize.min(room_parents);
        // (those a plant told to leave still stands in apart until it has left, made without it: in the queue, they held back what is only wanted finer)
        let standing = if warm_up_mode { Vec::new() } else { rt.standing(crate::unstamp::STANDS * self.together_s) };
        if !rt.snow_held.is_empty() {
            for p in std::mem::take(&mut rt.snow_held) {
                if rt.stands_in(&standing, p.2, p.3) { rt.snow_held.push(p) } else { rt.snow_queue.push(p) }
            }
        }
        if !rt.snow_queue.is_empty()
            && max_snow_parents >= 1
            && (warm_up_mode || self.pending_gen.is_empty())
        {
            let mut chosen: Vec<(usize, u32, u8, i32, i32, i32)> =
                Vec::with_capacity(max_snow_parents);
            while chosen.len() < max_snow_parents {
                let Some((pid, stamp, k, [bx, by, bz], _)) = rt.snow_queue.pop() else {
                    break;
                };
                if pid >= self.store.stamp.len()
                    || self.store.stamp[pid] != stamp
                    || self.store.level[pid] != k as i32
                    || self.store.child[pid] <= 0
                {
                    continue;
                }
                if rt.stands_in(&standing, k, [bx, by, bz]) {
                    rt.snow_held.push((pid, stamp, k, [bx, by, bz], 0.0));
                    continue;
                }
                chosen.push((pid, stamp, k, bx, by, bz));
            }
            if !chosen.is_empty() {
                let mut coords: Vec<[i32; 4]> = Vec::with_capacity(chosen.len() * 8);
                let mut node_keys: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(chosen.len() * 8);
                for &(_, _, k, bx, by, bz) in &chosen {
                    let ck = k - 1;
                    for &[ox, oy, oz] in &OCT {
                        let cbx = 2 * bx + ox;
                        let cby = 2 * by + oy;
                        let cbz = 2 * bz + oz;
                        coords.push([ck as i32, cbx, cby, cbz]);
                        node_keys.push((ck, cbx, cby, cbz));
                    }
                }
                let found = rt.instances_for_batch(ctx, &node_keys, warm_up_mode || !self.detach_scatter);
                let Some(insts) = found.into_iter().collect::<Option<Vec<Vec<GpuNodeInstance>>>>() else {
                    for &(pid, stamp, k, bx, by, bz) in chosen.iter().rev() {
                        rt.snow_queue.push((pid, stamp, k, [bx, by, bz], 0.0));
                    }
                    return Ok(generated);
                };
                let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
                let inst_empty: Vec<bool> = insts.iter().map(Vec::is_empty).collect();
                let carves = rt.node_carves(&node_keys);
                let carve_refs = carve_refs(&carves);
                if warm_up_mode {
                    let out = rt.gpu_gen.generate_nodes(
                        ctx,
                        &coords,
                        Some(&inst_refs),
                        carve_refs.as_deref(),
                        rt.outside,
                        None,
                    )?;
                    generated += apply_snow_refresh(
                        &mut self.store,
                        &mut self.pending_normals,
                        &self.edits,
                        rt,
                        &chosen,
                        &inst_empty,
                        &out,
                        &mut self.sun_dirty_boxes,
                    );
                } else {
                    rt.gpu_gen.submit_nodes(
                        ctx,
                        &coords,
                        Some(&inst_refs),
                        carve_refs.as_deref(),
                        rt.outside,
                        None,
                    )?;
                    self.trace.batches += 1;
                    self.trace.parents_sent += chosen.len() as u64;
                    self.batches_sent += 1;
                    self.pending_gen.push_back(PendingTerrainGen::SnowRefresh {
                        parents: chosen,
                        inst_empty,
                    });
                }
            }
        }

        Ok(generated)
    }

    /// Restage just the changed level-zero rows, using the current source each time.
    /// A mask that can only remove solid cells leaves tree occupancy conservative.
    fn stage_terrain_appearance(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, atlas: &mut BrickAtlas) {
        if self.appearance.cells.is_empty() && self.appearance.refresh.is_empty() && self.appearance.uniform.is_empty() {
            return;
        }
        // A uniform row can disappear without a tree release notification.
        let mut retired = Vec::new();
        for (&id, &(b, row)) in &self.appearance.uniform {
            let resident = self.node_at(0, b) == id;
            if !resident || self.store.kind[id] <= 0 || !self.appearance.cells.contains_key(&b) {
                retired.push(id);
                atlas.release_row(row);
                self.surface_rows.remove(row);
                if resident {
                    self.store.dirty.insert(id);
                }
            }
        }
        for id in retired {
            self.appearance.uniform.remove(&id);
        }
        if let Some(rt) = &self.terrain {
            for id in &self.store.dirty {
                if let Some(&(0, x, y, z)) = rt.node_coords.get(id) {
                    if self.appearance.cells.contains_key(&[x, y, z]) {
                        self.appearance.refresh.insert([x, y, z]);
                    }
                }
            }
        }
        if self.appearance.refresh.is_empty() {
            return;
        }
        for b in std::mem::take(&mut self.appearance.refresh) {
            let id = self.node_at(0, b);
            if id == 0 || self.store.kind[id] == 0 {
                continue;
            }
            let mut fresh = false;
            let (row, mut cells) = if self.store.kind[id] < 0 {
                let Some(&row) = self.tree_rows.get(&id) else { continue };
                let Some(source) = self.store.cells(id) else { continue };
                (row, source.into_owned())
            } else {
                if !self.appearance.cells.contains_key(&b) {
                    continue;
                }
                let row = if let Some(&(_, row)) = self.appearance.uniform.get(&id) {
                    row
                } else {
                    let Some(row) = atlas.alloc_row(device, queue) else {
                        self.appearance.refresh.insert(b);
                        continue;
                    };
                    fresh = true;
                    self.appearance.uniform.insert(id, (b, row));
                    self.store.dirty.insert(id);
                    atlas.stage_normals(row, None, None);
                    row
                };
                (row, [self.store.kind[id] as u8; tp_voxel::BRICK_CELLS])
            };
            self.appearance.apply(b, &mut cells);
            // The source's packed data and masks no longer describe the staged bytes.
            if !atlas.try_stage_brick(device, queue, row, &cells, None) {
                // (the card has no room for it: a row without cells of its own would show another brick's)
                if fresh {
                    self.appearance.uniform.remove(&id);
                    atlas.release_row(row);
                }
                self.appearance.refresh.insert(b);
                continue;
            }
            self.surface_rows.insert(row, false);
        }
    }

    /// Synchronize all modified/released/dirty `BrickTree` nodes into [`BrickAtlas`] and GPU buffers.
    pub fn sync_nodes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &mut BrickAtlas,
        frame: u32,
        instant_arrival: bool,
    ) {
        // 1. Release freed brick rows.
        let released: Vec<usize> = self.store.released.drain(..).collect();
        for id in released {
            self.normal_groups.remove(&id);
            if let Some(row) = self.tree_rows.remove(&id) {
                atlas.release_row(row);
                self.surface_rows.remove(row);
                self.contact.remove(row);
            }
            // (its number may be another node's by now, freed and given again in the rounds of a warm-up: that one's normals wait here. Freed, it
            // left `modified`; there again, it has arrived)
            if !self.store.modified.contains(&id) {
                self.pending_normals.remove(&id);
            }
        }

        // 2. Stage modified/new detailed bricks into atlas rows.
        // (the edited nodes first, in the order written, then the others)
        let mut modified: Vec<usize> = Vec::with_capacity(self.store.modified.len());
        for id in std::mem::take(&mut self.edited_first) {
            if self.store.modified.remove(&id) {
                modified.push(id);
            }
        }
        let edited = modified.len();
        modified.extend(self.store.modified.drain());
        // (a node no row could be found for waits for the next frame, as the oracle's (`planner.ts`): forgotten, its parent hid its
        // children and showed its coarse cells for good)
        let mut waiting: Vec<usize> = Vec::new();
        let corner = self.terrain.as_ref().and_then(|t| t.corner).unwrap_or([0; 3]);
        let root_size = self.terrain.as_ref().map_or(0, |t| t.root_size_voxels());
        for (n, id) in modified.into_iter().enumerate() {
            if self.store.kind[id] < 0 {
                let mut fresh = false;
                let row = match self.tree_rows.get(&id).copied() {
                    Some(r) => r,
                    None => {
                        fresh = true;
                        let Some(r) = atlas.alloc_row(device, queue) else {
                            waiting.push(id);
                            if n < edited {
                                self.edited_first.push(id);
                            }
                            continue;
                        };
                        // A newly allocated row has no previous occupant we can trust.
                        if !self.pending_normals.contains_key(&id) {
                            self.normal_groups.remove(&id);
                        }
                        self.tree_rows.insert(id, r);
                        self.store.dirty.insert(id);
                        let p = self.store.parent[id];
                        if p > 0 {
                            self.store.dirty.insert(p as usize);
                        }
                        r
                    }
                };
                if let Some(p) = self.store.packed.remove(&id) {
                    self.store.bricks.insert(id, Arc::from(p.cells()));
                }
                if let Some(brick) = self.store.bricks.get(&id) {
                    let known_entry = self.store.known.remove(&id);
                    let known_arg = known_entry
                        .as_ref()
                        .map(|k| (k.words.as_slice(), k.packed.as_deref()));
                    if !atlas.try_stage_brick(device, queue, row, brick, known_arg) {
                        // Other uploads can consume a page after admission, or the card has no more room: its row would show another brick's cells.
                        // Keep the last complete parent until the retry succeeds.
                        if fresh {
                            self.tree_rows.remove(&id);
                            atlas.release_row(row);
                        }
                        if let Some(summary) = known_entry {
                            self.store.known.insert(id, summary);
                        }
                        waiting.push(id);
                        if n < edited {
                            self.edited_first.push(id);
                        }
                        continue;
                    }

                    // An earlier attempt may have kept a row in the generator's dictionary.
                    if self.edits.has_live_rows() {
                        self.store.dirty.insert(id);
                    }
                    // Stage normals (prefer 1536-byte GPU-generated normals+surface, else 1024-byte CPU normals).
                    let cover = self.store.cover.get(&id).map(|b| &**b);
                    if let Some(nrm_surf) = self.pending_normals.remove(&id) {
                        atlas.stage_normals(row, Some(&nrm_surf), cover);
                    } else if let Some(nrm) = self.store.normals.get(&id) {
                        atlas.stage_normals(row, Some(&nrm[..]), cover);
                    } else if self.normal_groups.contains_key(&id) {
                        atlas.retain_normals(row);
                    } else {
                        self.trace.bare += u64::from(!self.gpu_normal_ids.contains(&id) && self.terrain.as_ref().is_some_and(|rt| rt.node_coords.contains_key(&id)));
                        atlas.stage_normals(row, None, cover);
                    }
                    let land = self.terrain.as_ref().is_some_and(|rt| rt.node_coords.contains_key(&id));
                    self.surface_rows.insert(row, !land);
                    self.sent.push_back(id);

                    // Queue GPU contact AO for terrain levels 0 and 1, and mark dirty box for sun shadow retracing.
                    if let Some(ref rt) = self.terrain {
                        if let Some(&(k, bx, by, bz)) = rt.node_coords.get(&id) {
                            if k == 0 && self.appearance.cells.contains_key(&[bx, by, bz]) {
                                self.appearance.refresh.insert([bx, by, bz]);
                            }
                            let side = 16i32 << k;
                            // (a node written with edited cells: its normals from its cells and the tree around it)
                            if self.gpu_normal_ids.remove(&id) {
                                self.normal_jobs.push(BrickGpuJob {
                                    row,
                                    level: k as i32,
                                    origin: [
                                        bx * side - corner[0] * root_size,
                                        by * side - corner[1] * root_size,
                                        bz * side - corner[2] * root_size,
                                    ],
                                    node_id: id,
                                });
                            }
                            let side_m = side as f64 * 0.01;
                            let x0 = (rt.origin[0] + bx as f64 * side_m) as f32;
                            let y0 = (rt.origin[1] + by as f64 * side_m) as f32;
                            let z0 = (rt.origin[2] + bz as f64 * side_m) as f32;
                            self.sun_dirty_boxes.push([
                                x0,
                                y0,
                                z0,
                                x0 + side_m as f32,
                                y0 + side_m as f32,
                                z0 + side_m as f32,
                            ]);
                            if k <= 1 {
                                self.contact.insert(row, id, [bx, by, bz].map(|c| f64::from((2 * c + 1) << (k + 3))));
                            }
                        }
                    }
                }
            } else if let Some(row) = self.tree_rows.remove(&id) {
                self.normal_groups.remove(&id);
                atlas.release_row(row);
                self.surface_rows.remove(row);
                self.contact.remove(row);
                self.pending_normals.remove(&id);
            }
        }
        self.store.modified.extend(waiting);
        self.stage_terrain_appearance(device, queue, atlas);
        self.pack_sent();

        // 3. Grow CPU & GPU node/mask tables if store capacity expanded.
        // (the card's twice as large each time, not reserved: they take no time to make, and are written whole again)
        let cap = self.store.capacity();
        let grown = cap > self.gpu_node_cap;
        if self.tree_table.len() < cap * 4 {
            self.tree_table.resize(cap * 4, 0);
            self.tree_mask.resize(cap * 2, 0);
            self.tree_own.resize(cap * 2, 0);
            self.tree_gpu_mask.resize(cap * 4, 0);
            self.node_coords_cpu.resize(cap * 4, -1);
        }
        self.ensure_gpu_buffers(device);

        // 4. Clear freed slots.
        if let Some(ref mut freed) = self.store.freed {
            for &id in freed.iter() {
                let at = id * 4;
                if at + 3 < self.tree_table.len() {
                    self.tree_table[at..at + 4].fill(0);
                    self.dirty_nodes.insert(id);
                    self.node_coords_cpu[at..at + 3].fill(0);
                    self.node_coords_cpu[at + 3] = -1;
                }
            }
            freed.clear();
        }

        // 5. Propagate conservative 4³ sub-block occupancy masks (`occupancy` + `clear_around`).
        let dirty_list: Vec<usize> = self.store.dirty.iter().copied().collect();
        occupancy(
            &self.store,
            dirty_list.iter().copied(),
            &mut self.tree_mask,
            &mut self.tree_own,
            Some(&mut self.dirty_masks),
        );
        // A row waiting for atlas space still shows the previous dictionary. Switch
        // the marker with its successful upload and before updating CPU frond masks.
        let live_rows = self.edits.has_live_rows();
        if live_rows {
            for &id in &dirty_list {
                let p = &mut self.tree_table[id * 4 + 2];
                let native = if self.store.modified.contains(&id) {
                    *p < -1
                } else {
                    self.terrain.as_ref().and_then(|rt| rt.node_coords.get(&id))
                        .is_some_and(|&(k, x, y, z)| self.edits.native(k, [x, y, z]))
                };
                *p = gpu_parent(self.store.parent[id], native);
            }
        }
        self.crowns.update(&self.store, &dirty_list, &self.tree_own, live_rows.then_some(&self.tree_table[..]));
        for &id in &self.dirty_masks {
            let lo = self.tree_mask[2 * id];
            let hi = self.tree_mask[2 * id + 1];
            let [ca, cb] = clear_around(lo, hi);
            let g = id * 4;
            self.tree_gpu_mask[g] = lo;
            self.tree_gpu_mask[g + 1] = hi;
            self.tree_gpu_mask[g + 2] = ca;
            self.tree_gpu_mask[g + 3] = cb;
        }

        // 6. Pack dirty node entries into `tree_table` (`vec4i`).
        for id in dirty_list {
            let k = self.store.kind[id];
            let at = id * 4;
            self.tree_table[at] = if k < 0 {
                self.tree_rows.get(&id).map_or(0, |&r| (r + 1) as i32)
            } else if let Some(&(_, row)) = self.appearance.uniform.get(&id) {
                (row + 1) as i32
            } else {
                -k
            };
            // (new children are met by the rays once every one with cells has its row, the ray staying on the parent meanwhile;
            // children already shown stay shown, `planner.ts`: hidden again at every change of the parent, a dig whose new nodes
            // found no row was drawn at the first ancestor holding one, cells of 32 to 64 cm in a full atlas)
            let mut shown = self.store.child[id];
            let mut hide = false;
            if shown != 0 && self.tree_table[at + 1] != shown {
                for o in 0..8usize {
                    let cid = shown as usize + o;
                    if self.store.kind[cid] < 0 && !self.tree_rows.contains_key(&cid) {
                        hide = true;
                        break;
                    }
                }
            }
            if hide {
                shown = 0;
                self.store.hidden.insert(id);
            } else {
                self.store.hidden.remove(&id);
            }
            self.tree_table[at + 1] = shown;
            if !live_rows {
                self.tree_table[at + 2] = self.store.parent[id];
            }
            let open_flag = if self.store.open[id] != 0 && self.store.child[id] == 0 {
                1i32 << 30
            } else {
                0
            };
            let buried_flag = if self.store.open[id] == 2 {
                1i32 << 29
            } else {
                0
            };
            self.tree_table[at + 3] =
                (self.tree_table[at + 3] & 0x0fff_ffff) | open_flag | buried_flag | if self.crowns.stops(id) { i32::MIN } else { 0 };
            self.dirty_nodes.insert(id);

            if let Some(ref rt) = self.terrain {
                if let Some(&(lv, bx, by, bz)) = rt.node_coords.get(&id) {
                    let soil = if self.store.open[id] == 3 { 64 } else { 0 };
                    self.node_coords_cpu[at] = bx;
                    self.node_coords_cpu[at + 1] = by;
                    self.node_coords_cpu[at + 2] = bz;
                    self.node_coords_cpu[at + 3] = (lv as i32) | soil;
                } else {
                    self.node_coords_cpu[at..at + 3].fill(0);
                    self.node_coords_cpu[at + 3] = -1;
                }
            }
        }
        self.store.dirty.clear();

        // 7. Stamp arrival frame on parents of arriving children and queue O.4 parent sun-map
        //    invalidation (covers both detailed and newly carved uniform-air children).
        let arrive_stamp = if instant_arrival {
            frame.wrapping_sub(64) & 0x0fff_ffff
        } else {
            frame & 0x0fff_ffff
        } as i32;
        let mut arrived_parents: FxHashSet<usize> = FxHashSet::default();
        for id in self.store.arrived.drain() {
            let p = self.store.parent[id];
            if p > 0 {
                let pu = p as usize;
                let at = pu * 4;
                self.tree_table[at + 3] =
                    (self.tree_table[at + 3] & !0x0fff_ffff) | arrive_stamp;
                self.dirty_nodes.insert(pu);
                arrived_parents.insert(pu);
            }
        }
        if let Some(ref rt) = self.terrain {
            for pu in arrived_parents {
                if let Some(&(k, bx, by, bz)) = rt.node_coords.get(&pu) {
                    let side_m = ((16i32 << k) as f64) * 0.01;
                    let x0 = (rt.origin[0] + bx as f64 * side_m) as f32;
                    let y0 = (rt.origin[1] + by as f64 * side_m) as f32;
                    let z0 = (rt.origin[2] + bz as f64 * side_m) as f32;
                    let s = side_m as f32;
                    self.sun_dirty_boxes.push([x0, y0, z0, x0 + s, y0 + s, z0 + s]);
                }
            }
        }
        let landed_stamp = (frame.wrapping_sub(64) & 0x0fff_ffff) as i32;
        for id in self.store.landed.drain() {
            let p = self.store.parent[id];
            if p > 0 {
                let at = (p as usize) * 4;
                self.tree_table[at + 3] =
                    (self.tree_table[at + 3] & !0x0fff_ffff) | landed_stamp;
                self.dirty_nodes.insert(p as usize);
            }
        }

        // 8. Upload node table, masks, coords, and roots to GPU (coalesced dirty ranges when `!grown`).
        if grown || !self.dirty_nodes.is_empty() {
            let count = self.store.count.max(1);
            if grown || self.dirty_nodes.len() * 4 >= count {
                queue.write_buffer(
                    &self.tree_nodes_buf,
                    0,
                    bytemuck::cast_slice(&self.tree_table[..count * 4]),
                );
                queue.write_buffer(
                    &self.node_coords_buf,
                    0,
                    bytemuck::cast_slice(&self.node_coords_cpu[..count * 4]),
                );
            } else {
                for (lo, hi) in coalesce_dirty_runs(&self.dirty_nodes, count) {
                    let byte_off = (lo * 16) as u64;
                    queue.write_buffer(
                        &self.tree_nodes_buf,
                        byte_off,
                        bytemuck::cast_slice(&self.tree_table[lo * 4..hi * 4]),
                    );
                    queue.write_buffer(
                        &self.node_coords_buf,
                        byte_off,
                        bytemuck::cast_slice(&self.node_coords_cpu[lo * 4..hi * 4]),
                    );
                }
            }
            self.dirty_nodes.clear();
        }
        if grown || !self.dirty_masks.is_empty() {
            let count = self.store.count.max(1);
            if grown || self.dirty_masks.len() * 4 >= count {
                queue.write_buffer(
                    &self.tree_masks_buf,
                    0,
                    bytemuck::cast_slice(&self.tree_gpu_mask[..count * 4]),
                );
            } else {
                for (lo, hi) in coalesce_dirty_runs(&self.dirty_masks, count) {
                    queue.write_buffer(
                        &self.tree_masks_buf,
                        (lo * 16) as u64,
                        bytemuck::cast_slice(&self.tree_gpu_mask[lo * 4..hi * 4]),
                    );
                }
            }
            self.dirty_masks.clear();
        }
        self.crowns.upload(queue, &self.tree_masks_buf, self.gpu_node_cap, self.store.count.max(1), grown);
        if self.roots_dirty {
            let rlen = self.store.roots.len().max(1);
            if rlen > self.gpu_roots_cap {
                self.gpu_roots_cap = rlen.next_power_of_two().max(16);
                self.tree_roots_buf = create_storage_buf(
                    device,
                    "tp-tree-roots",
                    (self.gpu_roots_cap * 4) as u64,
                    false,
                );
                self.version += 1;
            }
            if !self.store.roots.is_empty() {
                queue.write_buffer(
                    &self.tree_roots_buf,
                    0,
                    bytemuck::cast_slice(&self.store.roots),
                );
            }
            self.roots_dirty = false;
        }
        for (seen, (name, holds)) in self.tables_seen.iter_mut().zip(tables(&self.store, self.terrain.as_ref(), &self.tree_rows, atlas)) {
            if holds > *seen {
                if *seen > 0 {
                    self.tables_grown.push((name, holds));
                }
                *seen = holds;
            }
        }
    }

    /// The bricks of levels 0 and 1 less than `cells` from the eye: how many wait for their contact shadow, and how many there are.
    #[cfg(test)]
    pub(crate) fn contact_within(&self, cells: f64) -> (usize, usize) {
        let places = &self.terrain.as_ref().unwrap().node_coords;
        let near = |id: &usize| places.get(id).is_some_and(|&(k, x, y, z)| k <= 1 && away(self.sight.0, k, [x, y, z]) < cells);
        let rows: Vec<u32> = self.tree_rows.iter().filter(|(id, _)| near(id)).map(|(_, &row)| row).collect();
        (rows.iter().filter(|&&row| self.contact.waits(row)).count(), rows.len())
    }

    /// How many bricks of the ground wait for their contact shadow.
    pub fn contact_waits(&self) -> usize {
        self.contact.len()
    }

    /// The bricks whose contact shadow this image makes, `most` at the most: each where it is now in the window of the roots, which may have moved since it came.
    pub(crate) fn contact_jobs(&mut self, most: usize) -> Vec<BrickGpuJob> {
        let Some(rt) = self.terrain.as_ref() else { return Vec::new() };
        let (corner, root_size) = (rt.corner.unwrap_or([0; 3]), rt.root_size_voxels());
        // (on the screen first: those about a place before the eye)
        let from = std::array::from_fn(|a| self.sight.0[a] + self.forward[a] * CONTACT_BEFORE);
        let taken = self.contact.take(most, from);
        taken
            .into_iter()
            .filter(|(row, id)| self.tree_rows.get(id) == Some(row))
            .filter_map(|(row, node_id)| {
                let &(k, x, y, z) = rt.node_coords.get(&node_id)?;
                let b = [x, y, z];
                Some(BrickGpuJob { row, level: k as i32, origin: [0, 1, 2].map(|a| b[a] * (16 << k) - corner[a] * root_size), node_id })
            })
            .collect()
    }

    /// The tables made larger since the last call, all they held moved in one image, and what each holds now: the tree's nodes, their places, their packed cells, their rows, the
    /// atlas's layers and the megabytes of its cells. For a game's record of its frames (`TP_FRAMES`).
    pub fn take_grown(&mut self) -> Vec<(&'static str, usize)> {
        std::mem::take(&mut self.tables_grown)
    }

    /// The tables of the tree made, at a scene's load, for all that an atlas of `layers` lets it hold ([`ROWS_RESERVED`]): each was made again twice as large when the land had filled it,
    /// and all it held moved: 5 to 13 ms of one image, a few times in the first minutes of a walk.
    pub(crate) fn reserve(&mut self, layers: u32) {
        // (a page of a browser has no such memory to spare: its tables double as they fill)
        if cfg!(target_arch = "wasm32") {
            return;
        }
        let Some(rt) = self.terrain.as_mut() else { return };
        let most = (layers * crate::atlas::ATLAS_HEIGHT) as usize;
        let rows = ROWS_RESERVED.into_iter().rev().find(|&r| most >= r).unwrap_or(most);
        let nodes = rows * NODES_RESERVED[0] / NODES_RESERVED[1];
        self.store.reserve(nodes, rows);
        rt.node_coords.reserve(nodes.saturating_sub(rt.node_coords.len()));
        self.tree_rows.reserve(rows.saturating_sub(self.tree_rows.len()));
        for v in [&mut self.tree_table, &mut self.node_coords_cpu] {
            v.reserve_exact((nodes * 4).saturating_sub(v.len()));
        }
        for (v, n) in [(&mut self.tree_mask, 2), (&mut self.tree_own, 2), (&mut self.tree_gpu_mask, 4)] {
            v.reserve_exact((nodes * n).saturating_sub(v.len()));
        }
        self.crowns.reserve(nodes);
    }

    /// The entries of the crowns drawn in fronds near the eye, by scatter rule (a scene's load, before its nodes are sent).
    pub fn set_crowns(&mut self, device: &wgpu::Device, crowns: &[Option<u8>]) {
        self.crowns.set(crowns);
        self.gpu_node_cap = 0;
        self.ensure_gpu_buffers(device);
    }

    fn ensure_gpu_buffers(&mut self, device: &wgpu::Device) {
        let cap = self.store.capacity();
        if cap > self.gpu_node_cap {
            self.gpu_node_cap = cap.next_power_of_two().max(1024);
            let bytes = (self.gpu_node_cap * 16) as u64;
            self.tree_nodes_buf = create_storage_buf(device, "tp-tree-nodes", bytes, false);
            let masks = if self.crowns.on { 2 } else { 1 };
            self.tree_masks_buf = create_storage_buf(device, "tp-tree-masks", bytes * masks, false);
            self.node_coords_buf = create_storage_buf(device, "tp-node-coords", bytes, false);
            self.version += 1;
        }
    }

    /// Fill `GpuParams` brick tree fields (`tree_corner`, `tree_grid`, `tree_wrap`, `tree_eye`, `tree_eye_frac`).
    pub fn write_params(
        &self,
        params: &mut crate::params::GpuParams,
        eye_m: [f64; 3],
        detail: f64,
        detail_reach_m: f64,
        frame: u32,
    ) {
        let reach_v = (detail_reach_m.max(0.0) * 100.0).round() as i32;
        if let Some(ref rt) = self.terrain {
            let size = rt.root_size_voxels();
            let corner = rt.corner.unwrap_or([0, 0, 0]);
            params.tree_corner = [
                (rt.origin[0] + (corner[0] * size) as f64 * 0.01) as f32,
                (rt.origin[1] + (corner[1] * size) as f64 * 0.01) as f32,
                (rt.origin[2] + (corner[2] * size) as f64 * 0.01) as f32,
                if rt.corner.is_some() { 1.0 } else { 0.0 },
            ];
            params.tree_grid = [rt.slots[0], rt.slots[1], rt.slots[2], rt.root_level as i32];
            params.tree_wrap = [
                corner[0].rem_euclid(rt.slots[0]),
                corner[1].rem_euclid(rt.slots[1]),
                corner[2].rem_euclid(rt.slots[2]),
                reach_v,
            ];
            for a in 0..3 {
                let e = (eye_m[a] - rt.origin[a]) * 100.0 - (corner[a] * size) as f64;
                let ef = e.floor();
                params.tree_eye[a] = ef as i32;
                params.tree_eye_frac[a] = (e - ef) as f32;
            }
            params.tree_eye[3] = 0;
            params.tree_eye_frac[3] = if rt.outside { rt.buried_factor as f32 } else { 1.0 };
            params.tree_detail = self.effective_detail(detail) as f32;
            params.tree_smooth = if rt.smooth { 1 } else { 0 };
            params.tree_frame = (frame & 0x0fff_ffff) as i32;
        } else {
            params.tree_corner = [0.0, 0.0, 0.0, 0.0];
            params.tree_grid = [1, 1, 1, 0];
            params.tree_wrap = [0, 0, 0, reach_v];
            params.tree_eye = [0, 0, 0, 0];
            params.tree_eye_frac = [0.0, 0.0, 0.0, 1.0];
            params.tree_detail = self.effective_detail(detail) as f32;
            params.tree_smooth = 0;
            params.tree_frame = (frame & 0x0fff_ffff) as i32;
        }
    }

    /// Terrain eye voxel integer & fractional coordinates for lighting grids.
    pub fn terrain_eye_voxels(&self, eye_m: [f64; 3]) -> ([i32; 3], [f64; 3], [i32; 3], i32) {
        if let Some(ref rt) = self.terrain {
            let size = rt.root_size_voxels();
            let corner = rt.corner.unwrap_or([0, 0, 0]);
            let mut iv = [0i32; 3];
            let mut fv = [0.0f64; 3];
            for a in 0..3 {
                let e = (eye_m[a] - rt.origin[a]) * 100.0 - (corner[a] * size) as f64;
                let ef = e.floor();
                iv[a] = ef as i32;
                fv[a] = e - ef;
            }
            (iv, fv, corner, size)
        } else {
            ([0; 3], [0.0; 3], [0; 3], 0)
        }
    }
}

/// The cells of node `idx` of a batch.
fn generated_cells(out: &crate::terrain_gen::GpuGeneratedNodes, idx: usize) -> Box<[u8; BRICK_CELLS]> {
    let (st, slot) = (out.structure[idx], out.slot[idx]);
    if slot < 0 {
        // (uncertain, yet of one matter: the summary says which, see `apply_generated_node`)
        return Box::new([if st >= 0 { st as u8 } else { (out.summary[idx * 3 + 2] & 255) as u8 }; BRICK_CELLS]);
    }
    let s = slot as usize * BRICK_CELLS;
    let mut cells = Box::new([0u8; BRICK_CELLS]);
    cells.copy_from_slice(&out.cells[s..s + BRICK_CELLS]);
    cells
}

fn apply_generated_node(
    store: &mut BrickTree,
    pending_normals: &mut FxHashMap<usize, Vec<u8>>,
    id: usize,
    idx: usize,
    out: &crate::terrain_gen::GpuGeneratedNodes,
    is_root: bool,
) {
    let st = out.structure[idx];
    let slot = out.slot[idx];
    store.open[id] = match st {
        -1 => 1,
        -2 => 2,
        -3 => 3,
        _ => 0,
    };
    if slot >= 0 {
        let s = slot as usize;
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        cells.copy_from_slice(&out.cells[s * BRICK_CELLS..(s + 1) * BRICK_CELLS]);
        store.kind[id] = -1;
        store.put_cells(id, Some(cells));

        // Store 1536 bytes (1024 normals + 512 smooth surface) for atlas upload.
        let nrm_slice = &out.normals[s * NODE_NORMAL_BYTES..(s + 1) * NODE_NORMAL_BYTES];
        pending_normals.insert(id, nrm_slice.to_vec());

        let sum_words = out.summary[idx * 3..idx * 3 + 3].to_vec();
        let packed_words = out.packed[s * 256..(s + 1) * 256].to_vec();
        store.known.insert(
            id,
            KnownSummary {
                words: sum_words,
                packed: Some(packed_words),
            },
        );
    } else {
        // CRITICAL (gpu-node-pool.ts:1657-1658 parity): when `st < 0` (uncertain structure) yet
        // all 4096 generated cells share one material (`slot < 0`), `summary[idx*3 + 2] & 255`
        // holds that uniform material! Using `st.max(0)` would wrongly write `0` (empty air),
        // punching 16 cm holes into slopes and disabling `seen_only` pruning on underground bricks.
        let m = if st >= 0 {
            st
        } else {
            (out.summary[idx * 3 + 2] & 255) as i32
        };
        store.kind[id] = m;
        store.put_cells(id, None);
        store.normals.remove(&id);
        store.known.remove(&id);
        pending_normals.remove(&id);
    }
    store.modified.insert(id);
    store.dirty.insert(id);
    if !is_root {
        store.arrived.insert(id);
    }
}

/// How far before the eye the contact shadows are made first (cells of 1 cm).
const CONTACT_BEFORE: f64 = 200.0;

/// How far node `b` of level `k` is from the eye (cells of 1 cm).
#[cfg(test)]
fn away(eye: [f64; 3], k: u8, b: [i32; 3]) -> f64 {
    let size = f64::from(16i32 << k);
    (0..3).map(|a| (f64::from(b[a]) * size - eye[a]).max(eye[a] - f64::from(b[a] + 1) * size).max(0.0).powi(2)).sum::<f64>().sqrt()
}

/// The atlas's rows the tables of the tree are made for at a scene's load ([`RenderTreeLod::reserve`]): 96 layers, 74 MB of tables; 192 where the atlas may hold as many, 147 MB.
const ROWS_RESERVED: [usize; 2] = [96 * 2048, 192 * 2048];
/// And the nodes for these rows, 7 for 3: 1.8 to 2.1 were counted a row, and tables of a power of two hold no fewer for it.
const NODES_RESERVED: [usize; 2] = [7, 3];

/// What the tables that are made again to grow hold at the most ([`RenderTreeLod::take_grown`]).
fn tables(store: &BrickTree, rt: Option<&TerrainRuntime>, rows: &FxHashMap<usize, u32>, atlas: &BrickAtlas) -> [(&'static str, usize); 6] {
    [
        ("nodes", store.kind.capacity()),
        ("places", rt.map_or(0, |rt| rt.node_coords.capacity())),
        ("packed", store.packed.capacity()),
        ("rows", rows.capacity()),
        ("layers", atlas.layers() as usize),
        ("cells", atlas.data_bytes() >> 20),
    ]
}

/// Parents whose children `submit_refresh` sends at once (the generator's cap of 512 nodes a frame).
const REFRESH_PARENTS: usize = 64;

/// A node whose children were asked before it was in the tree itself: found by its place when they arrive.
const UNPLACED: usize = usize::MAX;

impl RenderTreeLod {
    /// The nodes an unstamped object leaves (`unstamp.rs`) sent to the generator, the nearest first, before the leaves wanting
    /// children: until they are back, it stands in them beside the one drawn as an object.
    fn submit_refresh(&mut self, ctx: &GpuContext) -> Result<(), RenderError> {
        let Some(rt) = self.terrain.as_mut() else { return Ok(()) };
        if !rt.gpu_gen.can_submit() {
            return Ok(());
        }
        // (an object told to leave is in no node made from now on, and what takes its place is drawn once it has left them: those it still stands in are made again after that.
        // Made again before, for one gone earlier, the image had it nowhere)
        let standing = rt.standing(crate::unstamp::STANDS * self.together_s);
        let (mut chosen, mut held): (Vec<crate::unstamp::Refresh>, Vec<_>) = Default::default();
        while chosen.len() < REFRESH_PARENTS {
            let Some(r) = rt.refresh_queue.pop() else { break };
            if self.store.stamp.get(r.0) == Some(&r.1) && self.store.child[r.0] > 0 {
                if rt.stands_in(&standing, r.2, r.3) { held.push(r) } else { chosen.push(r) }
            }
        }
        rt.refresh_queue.extend(held.into_iter().rev());
        if chosen.is_empty() {
            return Ok(());
        }
        let mut keys: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(chosen.len() * 8);
        for &(_, _, k, b, _) in &chosen {
            for d in &OCT {
                keys.push((k - 1, 2 * b[0] + d[0], 2 * b[1] + d[1], 2 * b[2] + d[2]));
            }
        }
        // (the parents whose trees or regions are still being made: put back, the others sent)
        let found = rt.instances_for_batch(ctx, &keys, !self.detach_scatter);
        let mut sent: Vec<crate::unstamp::Refresh> = Vec::with_capacity(chosen.len());
        let mut late: Vec<crate::unstamp::Refresh> = Vec::new();
        let mut insts: Vec<Vec<GpuNodeInstance>> = Vec::with_capacity(keys.len());
        let mut kept: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(keys.len());
        let mut found = found.into_iter();
        for (p, r) in chosen.into_iter().enumerate() {
            let eight: Option<Vec<Vec<GpuNodeInstance>>> = found.by_ref().take(8).collect::<Vec<_>>().into_iter().collect();
            match eight {
                Some(e) => {
                    insts.extend(e);
                    kept.extend(&keys[p * 8..p * 8 + 8]);
                    sent.push(r);
                }
                None => late.push(r),
            }
        }
        // (the furthest first: the nearest is taken from the end)
        rt.refresh_queue.extend(late.into_iter().rev());
        if sent.is_empty() {
            return Ok(());
        }
        let coords: Vec<[i32; 4]> = kept.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]).collect();
        let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
        let carves = rt.node_carves(&kept);
        let carve_refs = carve_refs(&carves);
        rt.gpu_gen.submit_nodes(ctx, &coords, Some(&inst_refs), carve_refs.as_deref(), rt.outside, None)?;
        self.trace.batches += 1;
        self.trace.parents_sent += sent.len() as u64;
        self.batches_sent += 1;
        self.pending_gen.push_back(PendingTerrainGen::SnowRefresh {
            parents: sent.iter().map(|&(id, stamp, k, b, _)| (id, stamp, k, b[0], b[1], b[2])).collect(),
            inst_empty: insts.iter().map(Vec::is_empty).collect(),
        });
        rt.refreshed_last = true;
        rt.refreshed.extend(sent.iter().map(|r| (r.0, (r.1, self.batches_sent))));
        rt.refresh_sent.push_back((self.batches_sent, sent));
        Ok(())
    }

    /// The parents that edits far from the eye wait for, sent to the generator, one batch at a time.
    fn submit_edit_parents(&mut self, ctx: &GpuContext) -> Result<(), RenderError> {
        let Some(rt) = self.terrain.as_mut() else { return Ok(()) };
        if !rt.gpu_gen.can_submit()
            || self.pending_gen.iter().any(|p| matches!(p, PendingTerrainGen::EditParents(_)))
            || self.edit_parents_at.is_some_and(|t| t.elapsed().as_millis() < DEFER_MS)
        {
            return Ok(());
        }
        self.edit_parents_at = None;
        let asked = self.edit_queue.next_parents();
        if asked.is_empty() {
            return Ok(());
        }
        let keys: Vec<(u8, i32, i32, i32)> = asked.iter().map(|&(k, b)| (k, b[0], b[1], b[2])).collect();
        let stands = crate::unstamp::STANDS * self.together_s;
        // (those whose trees or regions are still being made: asked again a moment later)
        let found = rt.with_standing(stands, |rt| rt.instances_for_batch(ctx, &keys, !self.detach_scatter));
        let mut sent: Vec<(u8, [i32; 3])> = Vec::with_capacity(asked.len());
        let mut insts: Vec<Vec<GpuNodeInstance>> = Vec::with_capacity(asked.len());
        let mut late: Vec<(u8, [i32; 3])> = Vec::new();
        for (p, list) in asked.into_iter().zip(found) {
            match list {
                Some(l) => {
                    insts.push(l);
                    sent.push(p);
                }
                None => late.push(p),
            }
        }
        if !late.is_empty() {
            self.edit_parents_at = Some(Instant::now());
            self.edit_queue.ask_parents_again(late);
        }
        if sent.is_empty() {
            return Ok(());
        }
        let keys: Vec<(u8, i32, i32, i32)> = sent.iter().map(|&(k, b)| (k, b[0], b[1], b[2])).collect();
        let coords: Vec<[i32; 4]> = keys.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]).collect();
        let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
        let carves = rt.node_carves(&keys);
        let carve_refs = carve_refs(&carves);
        rt.gpu_gen.submit_nodes(ctx, &coords, Some(&inst_refs), carve_refs.as_deref(), rt.outside, None)?;
        self.trace.batches += 1;
        self.batches_sent += 1;
        rt.leave_after(self.batches_sent, stands, &keys);
        self.pending_gen.push_back(PendingTerrainGen::EditParents(sent));
        Ok(())
    }

    /// The nodes down to the finest that show the surface of the edits near the eye, sent to the generator at once, the nearest first, each after the one over
    /// it. Asked a level at a time, each when the rays had seen the one before, a crater stood in blocks of 16 cm and more for a second.
    fn submit_edit_children(&mut self, ctx: &GpuContext) -> Result<(), RenderError> {
        let Some(rt) = self.terrain.as_mut() else { return Ok(()) };
        if self.edit_queue.fine.is_empty() || !rt.gpu_gen.can_submit() || self.edit_children_at.is_some_and(|t| t.elapsed().as_millis() < DEFER_MS) {
            return Ok(());
        }
        self.edit_children_at = None;
        let room = near::admission(self.rows_room, self.cell_room, self.store.modified.len(), self.in_flight.len());
        let most = (rt.gpu_gen.batch_most() / 8).min(room);
        let (eye, detail, reach) = self.sight;
        let wanted = |k: u8, b: [i32; 3]| {
            let cell = (1u64 << k) as f64;
            let size = 16.0 * cell;
            let d2 = (0..3).map(|a| (b[a] as f64 * size - eye[a]).max(eye[a] - (b[a] + 1) as f64 * size).max(0.0).powi(2)).sum::<f64>();
            cell / (d2.sqrt() - reach).max(1e-3) > detail
        };
        let mut chosen: Vec<(usize, u32, u8, i32, i32, i32)> = Vec::new();
        let mut keep: Vec<[i32; 3]> = Vec::new();
        for b in std::mem::take(&mut self.edit_queue.fine) {
            let (top, l) = deepest_node(rt, &self.store, 1, b);
            // (down to the finest wanted where it stands; there already, or none of them wanted: left to the walk)
            let low = (1..=l).find(|&k| wanted(k, b.map(|c| c.div_euclid(1 << (k - 1)))));
            let Some(low) = low.filter(|_| top != 0 && !(l == 1 && self.store.child[top] != 0)) else { continue };
            keep.push(b);
            if chosen.len() + usize::from(l) > most {
                continue;
            }
            for k in (low..=l).rev() {
                let at = b.map(|c| c.div_euclid(1 << (k - 1)));
                if k == l {
                    if self.in_flight.insert(top) {
                        chosen.push((top, self.store.stamp[top], k, at[0], at[1], at[2]));
                    }
                } else if self.edit_queue.fine_sent.insert((k, at)) {
                    chosen.push((UNPLACED, 0, k, at[0], at[1], at[2]));
                }
            }
        }
        self.edit_queue.keep_fine(keep);
        if chosen.is_empty() {
            return Ok(());
        }
        let keys: Vec<(u8, i32, i32, i32)> =
            chosen.iter().flat_map(|&(_, _, k, x, y, z)| OCT.iter().map(move |d| (k - 1, 2 * x + d[0], 2 * y + d[1], 2 * z + d[2]))).collect();
        let stands = crate::unstamp::STANDS * self.together_s;
        // (those whose trees or regions are still being made: asked again a moment later, with those under them)
        let found = rt.with_standing(stands, |rt| rt.instances_for_batch(ctx, &keys, !self.detach_scatter));
        let mut found = found.into_iter();
        let mut insts: Vec<Vec<GpuNodeInstance>> = Vec::with_capacity(keys.len());
        let mut kept: Vec<(u8, i32, i32, i32)> = Vec::with_capacity(keys.len());
        let mut parents = Vec::with_capacity(chosen.len());
        for (p, c) in chosen.into_iter().enumerate() {
            let eight: Option<Vec<Vec<GpuNodeInstance>>> = found.by_ref().take(8).collect::<Vec<_>>().into_iter().collect();
            if let Some(eight) = eight {
                insts.extend(eight);
                kept.extend(&keys[p * 8..p * 8 + 8]);
                parents.push(c);
            } else {
                self.edit_children_at = Some(Instant::now());
                if c.0 == UNPLACED {
                    self.edit_queue.fine_sent.remove(&(c.2, [c.3, c.4, c.5]));
                } else {
                    self.in_flight.remove(&c.0);
                }
            }
        }
        if parents.is_empty() {
            return Ok(());
        }
        let coords: Vec<[i32; 4]> = kept.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]).collect();
        let inst_refs: Vec<&[GpuNodeInstance]> = insts.iter().map(Vec::as_slice).collect();
        let carves = rt.node_carves(&kept);
        let carve_refs = carve_refs(&carves);
        rt.gpu_gen.submit_nodes(ctx, &coords, Some(&inst_refs), carve_refs.as_deref(), rt.outside, None)?;
        self.trace.batches += 1;
        self.trace.parents_sent += parents.len() as u64;
        self.batches_sent += 1;
        rt.leave_after(self.batches_sent, stands, &kept);
        rt.refreshed_last = false;
        self.pending_gen.push_back(PendingTerrainGen::Children { parents, inst_empty: insts.iter().map(Vec::is_empty).collect() });
        Ok(())
    }

    /// The cells of the nodes the GPU has, packed by a background thread, taken by their nodes a few at a time.
    fn pack_sent(&mut self) {
        for _ in 0..PACKED_A_FRAME {
            let Some((id, cells, packed)) = self.packed.pop() else { break };
            // (written since, or another node's by now: as it is)
            self.let_go.extend(self.store.keep_packed(id, &cells, packed));
        }
        if let Some(job) = &self.packing {
            let done = job.lock().unwrap_or_else(|e| e.into_inner()).take();
            match done {
                Some(list) => (self.packing, self.packed) = (None, list),
                None if Arc::strong_count(job) == 1 => self.packing = None,
                None => {}
            }
        }
        if self.packing.is_some() || !self.packed.is_empty() || self.sent.is_empty() {
            return;
        }
        let n = self.sent.len().min(PACKED_AT_ONCE);
        let store = &self.store;
        let list: Vec<_> = self.sent.drain(..n).filter(|id| !store.modified.contains(id)).filter_map(|id| Some((id, Arc::clone(store.bricks.get(&id)?)))).collect();
        let gone = std::mem::take(&mut self.let_go);
        let reply = Arc::new(std::sync::Mutex::new(None));
        let to = Arc::clone(&reply);
        let pack = move || {
            drop(gone);
            let made: Vec<PackedNode> = list.into_iter().map(|(id, c)| { let p = PackedCells::of(&c); (id, c, p) }).collect();
            *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        };
        #[cfg(not(target_arch = "wasm32"))]
        tp_scene::background::spawn(pack);
        #[cfg(target_arch = "wasm32")]
        pack();
        self.packing = Some(reply);
    }

    /// Terrain node `id` emptied for good, its subtree freed (nothing is left in it at any level).
    pub(crate) fn empty_node(&mut self, id: usize) {
        if self.store.child[id] > 0 {
            if let Some(rt) = self.terrain.as_mut() {
                for o in 0..8 {
                    drop_subtree_coords(&self.store, self.store.child[id] as usize + o, &mut rt.node_coords);
                }
            }
            self.store.prune(id);
        }
        let s = &mut self.store;
        s.put_cells(id, None);
        s.normals.remove(&id);
        s.cover.remove(&id);
        s.known.remove(&id);
        s.kind[id] = 0;
        s.open[id] = 0;
        s.modified.insert(id);
        s.dirty.insert(id);
        self.pending_normals.remove(&id);
    }
}

/// Apply an in-place snow refresh batch (`tree-lod.ts:852-880`): rewrites each parent's 8 children
/// without dropping their subtrees, skips edited bricks, and records `k <= 1` nodes for a final
/// contact-AO pass once the whole snow queue completes.
fn apply_snow_refresh(
    store: &mut BrickTree,
    pending_normals: &mut FxHashMap<usize, Vec<u8>>,
    edits: &crate::terrain_edits::EditStore,
    rt: &mut TerrainRuntime,
    parents: &[(usize, u32, u8, i32, i32, i32)],
    inst_empty: &[bool],
    out: &crate::terrain_gen::GpuGeneratedNodes,
    sun_boxes: &mut Vec<[f32; 6]>,
) -> usize {
    let mut integrated = 0usize;
    let has_edits = !edits.is_empty();
    for (p_idx, &(pid, p_stamp, k, bx, by, bz)) in parents.iter().enumerate() {
        if pid >= store.stamp.len()
            || store.stamp[pid] != p_stamp
            || store.child[pid] <= 0
        {
            continue;
        }
        let first = store.child[pid] as usize;
        let ck = k - 1;
        if k <= 2 {
            for o in 0..8usize {
                rt.snow_fine.push(first + o);
            }
        }
        for (o, &[ox, oy, oz]) in OCT.iter().enumerate() {
            let cid = first + o;
            let cbx = 2 * bx + ox;
            let cby = 2 * by + oy;
            let cbz = 2 * bz + oz;
            if edits.has(ck, [cbx, cby, cbz]) {
                continue;
            }
            let kept_child = store.child[cid];
            // (made again where it stands, no node arriving: its parent, down from the root, faded in again over it in blocks of metres)
            apply_generated_node(store, pending_normals, cid, p_idx * 8 + o, out, true);
            store.child[cid] = kept_child;
            if store.open[cid] == 1
                && store.kind[cid] == 0
                && inst_empty[p_idx * 8 + o]
                && rt.is_provably_empty_sky(ck, cbx, cby, cbz)
            {
                store.open[cid] = 0;
            }
            if store.open[cid] >= 2 && has_edits && edits.has_within_one(ck, [cbx, cby, cbz]) {
                store.open[cid] = 1;
            }
        }
        store.dirty.insert(pid);
        let side = (16i64 << k) as f64 * 0.01;
        let lo = [bx, by, bz].map(|v| v as f64 * side);
        let (lo, hi) = ([0, 1, 2].map(|a| (rt.origin[a] + lo[a]) as f32), [0, 1, 2].map(|a| (rt.origin[a] + lo[a] + side) as f32));
        sun_boxes.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);
        integrated += 8;
    }
    integrated
}

fn drop_subtree_coords(
    store: &BrickTree,
    root: usize,
    coords: &mut FxHashMap<usize, (u8, i32, i32, i32)>,
) {
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        coords.remove(&id);
        let c = store.child[id];
        if c > 0 {
            for o in 0..8usize {
                stack.push(c as usize + o);
            }
        }
    }
}

#[inline]
fn root_dist2(bx: i32, by: i32, bz: i32, root_size: i32, eye_v: [f64; 3]) -> f64 {
    let s = root_size as f64;
    let cx = (bx as f64 + 0.5) * s - eye_v[0];
    let cy = (by as f64 + 0.5) * s - eye_v[1];
    let cz = (bz as f64 + 0.5) * s - eye_v[2];
    cx * cx + cy * cy + cz * cz
}

pub(crate) fn coalesce_dirty_runs(dirty: &FxHashSet<usize>, count: usize) -> Vec<(usize, usize)> {
    let mut ids: Vec<usize> = dirty.iter().copied().filter(|&id| id < count).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    ids.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start = ids[0];
    let mut end = start + 1;
    for &id in &ids[1..] {
        if id <= end + 64 {
            end = id + 1;
        } else {
            runs.push((start, end));
            start = id;
            end = id + 1;
        }
    }
    runs.push((start, end));
    runs
}

fn create_storage_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    copy_src: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
#[path = "live_rows.rs"]
mod live_rows;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain_gen::GpuGeneratedNodes;

    /// The card's store of cells full, no more of it to be had: the bricks with no room wait for some, those that had one keep theirs. (Given a row all the same, they showed the
    /// cells of others, unless the memory was the engine's own to share out.)
    #[test]
    fn a_brick_the_card_has_no_room_for_waits() {
        let Some(ctx) = crate::GpuContext::for_tests() else { return };
        let (device, queue) = (&*ctx.device, &*ctx.queue);
        let mut atlas = BrickAtlas::new(device);
        atlas.limit(None, Some(0), device);
        let room = atlas.cell_occupancy().1 as usize / (tp_voxel::BRICK_CELLS + 1);
        let mut lod = RenderTreeLod::new(device);
        // (a brick of more matters than a short form holds: its cells whole)
        let whole = |k: usize| Box::new(std::array::from_fn(|i| 1 + ((i * 7 + k) % 251) as u8));
        let ids: Vec<usize> = (0..room + 64).map(|_| lod.store.alloc(1)).collect();
        for (k, &id) in ids.iter().enumerate() {
            lod.store.kind[id] = -1;
            lod.store.put_cells(id, Some(whole(k)));
            lod.store.modified.insert(id);
        }
        lod.sync_nodes(device, queue, &mut atlas, 0, true);
        let shown = ids.iter().filter(|id| lod.tree_rows.contains_key(*id)).count();
        let waits = ids.iter().filter(|id| lod.store.modified.contains(*id)).count();
        println!("room for {room} bricks or so: {shown} shown, {waits} waiting, {} MB held", atlas.cell_occupancy().0 >> 20);
        assert!(waits >= 40 && shown + waits == ids.len(), "{shown} shown, {waits} waiting of {}", ids.len());
        assert_eq!(atlas.cell_occupancy().0, shown * tp_voxel::BRICK_CELLS, "each brick shown has cells of its own");
        // (some leave: as many of those that waited come)
        for id in ids.iter().filter(|id| lod.tree_rows.contains_key(*id)).take(16).copied().collect::<Vec<_>>() {
            lod.store.release(id);
        }
        lod.sync_nodes(device, queue, &mut atlas, 1, true);
        assert_eq!(ids.iter().filter(|id| lod.store.modified.contains(*id)).count(), waits - 16);
    }

    /// Ground given another look for a while when the card's store of cells is full: it waits, shown as it was, and takes that look once there is room.
    #[test]
    fn a_look_the_card_has_no_room_for_waits() {
        let scenes = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            return;
        }
        let Some(ctx) = crate::GpuContext::for_tests() else { return };
        let (device, queue) = (&*ctx.device, &*ctx.queue);
        let target = crate::OffscreenTarget::new(device, 320, 180);
        let mut r = crate::VoxelRenderer::new(&ctx, crate::ShaderLibrary::default_dir(), target.format).expect("a renderer");
        let loaded = tp_scene::load_scene("test-river", &tp_scene::FsAssetSource::new(scenes)).expect("the scene");
        let mut cam = r.load_scene(&ctx, &loaded).expect("loaded");
        // (the eye 3 m from the ground, for its bricks at the centimetre)
        let mut world = tp_world::VoxelWorld::from_loaded_scene(&loaded);
        world.focus = glam::DVec3::from_array(cam.eye);
        for _ in 0..60 {
            world.step(tp_world::FIXED_DT);
        }
        let ahead = glam::DVec3::from_array(cam.forward());
        let at = world.raycast(world.focus, ahead, 60.0).expect("the ground before the eye").point;
        cam = crate::Camera::look_at((at - glam::DVec3::new(ahead.x, 0.0, ahead.z).normalize() * 2.2 + glam::DVec3::Y * 2.0).to_array(), at.to_array(), cam.fov_deg);
        r.options.detail_scale = 0.4;
        r.warm_up(&ctx, &cam, 320, 180, 8).expect("warm_up");
        // (two bricks at the centimetre, of a few matters each: with more of them, one takes more room)
        let few = |lod: &RenderTreeLod| -> Vec<[i32; 3]> {
            let rt = lod.terrain.as_ref().unwrap();
            let of = |id: &usize| lod.tree_rows.contains_key(id) && lod.store.cells(*id).is_some_and(|c| crate::atlas::brick_format(&c.into_owned()).size < 8);
            let mut found: Vec<_> = rt.node_coords.iter().filter(|(id, c)| c.0 == 0 && of(id)).map(|(_, c)| [c.1, c.2, c.3]).filter(|b| lod.node_at(0, *b) != 0).collect();
            found.sort_unstable();
            found
        };
        for _ in 0..300 {
            r.render_frame(&ctx, &cam, &target.view, 320, 180, 1.0).expect("a frame");
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            if few(&r.tree_lod).len() > 1 {
                break;
            }
        }
        let (lod, atlas) = (&mut r.tree_lod, &mut r.atlas);
        let levels = |lod: &RenderTreeLod| lod.terrain.as_ref().unwrap().node_coords.values().fold([0; 16], |mut n, c| (n[c.0 as usize] += 1, n).1);
        let found = few(lod);
        assert!(found.len() > 1, "no such bricks: {found:?}, by level {:?}", levels(lod));
        // (one of them made of one matter: it has no cells there any more)
        let (one, few) = (found[0], found[1]);
        lod.queue_terrain_edits(vec![(one, tp_voxel::NodeContent::Uniform(1))]);
        assert_eq!(lod.flush_terrain_edits(1e9), 0);
        lod.sync_nodes(device, queue, atlas, 1, true);
        assert_eq!(lod.store.kind[lod.node_at(0, one)], 1);
        // (the memory the player's own choice, not shared out by the engine)
        atlas.limit(None, Some(0), device);
        let many: [u8; tp_voxel::BRICK_CELLS] = std::array::from_fn(|i| 1 + (i % 251) as u8);
        let mut others = Vec::new();
        while let Some(row) = atlas.alloc_row(device, queue) {
            if !atlas.try_stage_brick(device, queue, row, &many, None) {
                atlas.release_row(row);
                break;
            }
            others.push(row);
        }
        let look = |b: [i32; 3]| (0..tp_voxel::BRICK_CELLS as i32).map(move |i| ([b[0] * 16 + (i & 15), b[1] * 16 + (i >> 4 & 15), b[2] * 16 + (i >> 8)], 1 + (i % 60) as u8));
        lod.draw_terrain_cells(look(one).chain(look(few)));
        lod.sync_nodes(device, queue, atlas, 2, true);
        let shown = |lod: &RenderTreeLod| lod.appearance.uniform.contains_key(&lod.node_at(0, one));
        let waits = |lod: &RenderTreeLod| [one, few].map(|b| lod.appearance.refresh.contains(&b));
        println!("{} bricks of others, {} MB held: {one:?} has a row: {}, waiting: {:?}", others.len(), atlas.cell_occupancy().0 >> 20, shown(lod), waits(lod));
        assert!(!shown(lod) && waits(lod) == [true; 2], "a row without cells of its own: {}, waiting: {:?}", shown(lod), waits(lod));
        // (some leave)
        others.drain(..64).for_each(|row| atlas.release_row(row));
        let before = atlas.cell_occupancy().0;
        lod.sync_nodes(device, queue, atlas, 3, true);
        assert!(shown(lod) && waits(lod) == [false; 2] && atlas.cell_occupancy().0 > before + tp_voxel::BRICK_CELLS, "{:?}", waits(lod));
    }

    #[test]
    #[ignore = "headless GPU diagnostic with TP_CANOPY_MASK=all"]
    fn canopy_distance_bands() {
        use serde_json::json;
        use tp_scene::{MemoryAssetSource, load_scene};
        assert_eq!(std::env::var("TP_CANOPY_MASK").as_deref(), Ok("all"));
        let mut scene: serde_json::Value = serde_json::from_str(include_str!("../../../scenes/test-plants.json")).unwrap();
        scene["models"].as_array_mut().unwrap().retain(|m| m["id"] == "young-pine");
        scene["environment"]["viewDistance"] = json!(20000);
        let t = &mut scene["terrain"];
        t["origin"] = json!([-2048, 0, -2048]);
        t["extent"] = json!({"min":[0,0],"max":[6400,6400]});
        t["generator"]["params"] = json!({
            "seed":9,"base":1375,"amplitude":0,"wavelength":1000,"warp":0,"roughness":3,"octaves":4,
            "surface":"p-heath","under":"stone","surfaceDepth":10,
            "zones":[{"id":"grove","polygon":[[0,0],[204800,0],[204800,409600],[0,409600]],"cell":1000}]
        });
        t["scatter"] = json!([{
            "id":"pine","name":"Pine","material":"pine-bark","generator":{"type":"model","params":{"model":"young-pine"}},
            "density":0.07,"placeMode":"centre","variants":1,"zone":"grove","scale":[1.5,1.5]
        }]);
        let mut source = MemoryAssetSource::new();
        source.insert_text("terrace.json", scene.to_string());
        source.insert_bytes("models/young-pine.vox.json.gz", include_bytes!("../../../scenes/models/young-pine.vox.json.gz").to_vec());
        let mut loaded = load_scene("terrace", &source).unwrap();
        loaded.description.objects.clear();
        let ctx = GpuContext::new_headless().unwrap();
        let target = crate::OffscreenTarget::new(&ctx.device, 960, 540);
        let mut r = crate::VoxelRenderer::new(&ctx, crate::ShaderLibrary::default_dir(), target.format).unwrap();
        r.options.far_canopy = true;
        r.options.default_fronds = false;
        r.options.view_distance_m = Some(20_000.);
        r.options.post.reconstruct_scale = 1.;
        r.options.budget.enabled = false;
        r.options.detail_scale = 1.;
        r.load_scene(&ctx, &loaded).unwrap();
        let view = |distance: f64| {
            let up = distance.min(3900.) * 0.85;
            let eye = [0., 13.75 + up, (distance * distance - up * up).sqrt()];
            crate::Camera::look_at(eye, [0., 13.75, 0.], 48.)
        };
        let mut total = [0usize; 7];
        let mut outside_total = 0;
        for distance in [19000., 16500., 12500., 7500., 3600.] {
            let mut bands = [0usize; 7];
            let camera = view(distance);
            let mut idle = 0;
            for step in 0..1600 {
                let frame = r.render_frame(&ctx, &camera, &target.view, 960, 540, 0.).unwrap();
                idle = if frame.generated_nodes == 0 { idle + 1 } else { 0 };
                if step >= 100 && idle >= 24 && frame.tree_nodes > 8192
                    && r.tree_lod.shown_at([0., 13., 0.]).is_some() { break; }
            }
            let image = target.read_rgba8(&ctx).unwrap();
            let (mut terrain, mut forest, mut outside) = (0usize, 0usize, 0usize);
            for (p, rgb) in image.chunks_exact(4).enumerate() {
                if rgb[..3] == [0, 0, 0] { continue; }
                terrain += 1;
                if rgb[0] == rgb[1] && rgb[1] == rgb[2] && rgb[0] < 254 { continue; }
                let bits = usize::from(rgb[0] > 250) * 4 + usize::from(rgb[1] > 250) * 2 + usize::from(rgb[2] > 250);
                let id = [1,3,2,6,4,5,7].iter().position(|&b| b == bits).unwrap();
                bands[id] += 1;
                forest += 1;
                outside += usize::from(p % 960 > 486);
            }
            println!("distance={distance} terrain={terrain} forest={forest} outside={outside} bands={bands:?}");
            for i in 0..7 { total[i] += bands[i]; }
            outside_total += outside;
            assert!(terrain > 100, "terrain missing at {distance}");
        }
        // Retreat across the already loaded terrace. Count first hits inside
        // a fixed rectangle well inside its wooded half. The ground projection
        // is exact at 13.75 m, approximate at the coarser quantised heights.
        let mut ratios = Vec::<f64>::new();
        let mut min_samples = usize::MAX;
        for i in 0..=220 {
            let distance = 3600. + 70. * f64::from(i);
            let camera = view(distance);
            r.render_frame(&ctx, &camera, &target.view, 960, 540, 0.).unwrap();
            let image = target.read_rgba8(&ctx).unwrap();
            let f = camera.forward();
            let up = camera.up();
            let scale = f64::from(camera.tan_half_fov()) / 270.;
            let mut samples = 0usize;
            let mut hits = 0usize;
            for y in 0..540 {
                let v = (269.5 - y as f64) * scale;
                let t = (13.75 - camera.eye[1]) / (f[1] + up[1] * v);
                if t <= 0. || (camera.eye[2] + t * (f[2] + up[2] * v)).abs() > 680. { continue; }
                for x in 0..480 {
                    let wx = (x as f64 - 479.5) * scale * t;
                    if !(-1650.0..=-300.0).contains(&wx) { continue; }
                    samples += 1;
                    let k = (y * 960 + x) * 4;
                    hits += usize::from(image[k] != image[k+1] || image[k+1] != image[k+2]);
                }
            }
            min_samples = min_samples.min(samples);
            assert!(samples > 0);
            let cover = hits as f64 / samples as f64;
            let level = r.tree_lod.shown_at([-975., 13., 0.]).map(|v| v.0);
            println!("flight step={i} distance={distance} level={level:?} hits={hits} samples={samples} cover={cover:.5}");
            ratios.push(cover);
        }
        let jump = ratios.windows(2).map(|p| (p[1]-p[0]).abs()).fold(0., f64::max);
        let empty = ratios.iter().filter(|&&c| c == 0.).count();
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        ratios.sort_by(f64::total_cmp);
        println!("summary bands={total:?} outside={outside_total} samples_min={min_samples} empty={empty} min={:.5} mean={mean:.5} max={:.5} jump={jump:.5}",
            ratios[0], ratios.last().unwrap());
        if crate::terrain_gen::hybrid_canopy() {
            assert!(total[1..6].iter().all(|&n| n > 0), "missing distance band {total:?}");
            assert_eq!(empty, 0);
            assert_eq!(outside_total, 0);
        }
    }

    /// The far canopy (Session 39): past level 7, a forest's nodes hold its crowns as the nodes of level 7 hold its stamped trees, on as
    /// much of the ground (no forest ending in a line where the stamping stops), and none without the option (the oracle's). So for a rule
    /// of two zones and one that scales its density.
    #[test]
    fn the_far_canopy_covers_the_ground_as_the_stamped_trees_do() {
        let scenes = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes.is_dir() {
            return;
        }
        let Some(ctx) = GpuContext::for_tests() else { return };
        let loaded = tp_scene::load_scene("mountains", &tp_scene::FsAssetSource::new(&scenes)).expect("load scene");
        // (the share of a level's columns over the valley whose crowns' entry stands in their air)
        let share = |loaded: &tp_scene::LoadedScene, canopy: bool, k: u8| -> f64 {
            let target = crate::OffscreenTarget::new(&ctx.device, 64, 64);
            let mut r = crate::VoxelRenderer::new(&ctx, crate::ShaderLibrary::default_dir(), target.format).expect("renderer");
            r.options.far_canopy = canopy;
            r.load_scene(&ctx, loaded).expect("load");
            // (the far canopy's crowns have an entry of their own, drawn as the trees' own)
            let far: Vec<u8> = r.far_crowns.iter().map(|c| c.1).collect();
            let rt = r.tree_lod.terrain.as_mut().unwrap();
            let crown = rt.job.tree_traits().iter().flatten().next().expect("a tree").crown;
            let size = 16i32 << k;
            // (a square of 160 m of the valley, its nodes from under the lowest ground to over the highest crown)
            let (x0, z0) = ([-384.0, -400.0][0] - rt.origin[0], -400.0 - rt.origin[2]);
            let at = |v: f64| (v * 100.0 / size as f64).floor() as i32;
            let (bx0, bz0, n) = (at(x0), at(z0), (16_000 / size).max(1));
            let (mut cols, mut crowned) = (0usize, 0usize);
            for bz in bz0..bz0 + n {
                for bx in bx0..bx0 + n {
                    let mid = [(bx as f64 + 0.5) * size as f64 * 0.01 + rt.origin[0], (bz as f64 + 0.5) * size as f64 * 0.01 + rt.origin[2]];
                    let Some(h) = rt.surface_at(mid[0], mid[1]) else { continue };
                    let by = (((h - rt.origin[1]) * 100.0) / size as f64).floor() as i32;
                    let keys: Vec<(u8, i32, i32, i32)> = (by - 1..=by + 2).map(|y| (k, bx, y, bz)).collect();
                    let insts = rt.instances_for_batch(&ctx, &keys, true);
                    let lists: Vec<Vec<GpuNodeInstance>> = insts.into_iter().map(Option::unwrap_or_default).collect();
                    let refs: Vec<&[GpuNodeInstance]> = lists.iter().map(Vec::as_slice).collect();
                    let coords: Vec<[i32; 4]> = keys.iter().map(|&(k, x, y, z)| [k as i32, x, y, z]).collect();
                    let out = rt.gpu_gen.generate_nodes(&ctx, &coords, Some(&refs), None, true, None).expect("generate");
                    let mut column = vec![false; 256];
                    for i in 0..keys.len() {
                        let cells = generated_cells(&out, i);
                        for (c, m) in cells.iter().enumerate() {
                            if *m == crown || (k > STAMPED_MOST && far.contains(m)) {
                                column[(c & 15) + 16 * (c >> 8)] = true;
                            }
                        }
                    }
                    cols += 256;
                    crowned += column.iter().filter(|&&c| c).count();
                }
            }
            crowned as f64 / cols.max(1) as f64
        };
        let stamped = share(&loaded, true, 7);
        let canopy = share(&loaded, true, 8);
        let none = share(&loaded, false, 8);
        eprintln!("crowned columns: level 7 stamped {stamped:.3}, level 8 canopy {canopy:.3}, level 8 without {none:.3}");
        assert!(stamped > 0.05, "a forest at level 7: {stamped}");
        assert_eq!(none, 0.0, "nothing past the stamping without the canopy");
        assert!(canopy > stamped * 0.5 && canopy < stamped * 2.0, "level 7 {stamped}, level 8 {canopy}");

        // (the valley in one zone, another far from it)
        let zoned = |outside: &str, share: [f64; 2]| {
            let mut s = loaded.clone();
            let t = s.description.terrain.as_mut().unwrap();
            let zones = serde_json::json!([
                { "id": "away", "box": [3000000, 3000000, 3010000, 3010000], "cell": 400 },
                { "id": "here", "box": [-400000, -400000, 400000, 400000], "cell": 1024 }
            ]);
            t.generator.params.insert("zones".into(), zones);
            for r in t.scatter.as_mut().unwrap() {
                (r.zone, r.outside) = (Some("here".into()), Some(outside.into()));
                r.density_zone = Some(serde_json::from_value(serde_json::json!({ "zone": "here", "share": share })).unwrap());
            }
            s
        };
        // (on the ground it grows on, and as steep: none where there is no such ground, all of them where there is no other)
        let grown = |on: Option<&[&str]>, slope: Option<[f64; 2]>| {
            let mut s = loaded.clone();
            for r in s.description.terrain.as_mut().unwrap().scatter.as_mut().unwrap() {
                (r.on, r.slope) = (on.map(|l| l.iter().map(|m| m.to_string()).collect()), slope);
            }
            share(&s, true, 8)
        };
        assert_eq!(grown(Some(&["water"]), None), 0.0, "on no such ground");
        assert_eq!(grown(None, Some([80.0, 90.0])), 0.0, "on walls alone");
        let anywhere = grown(None, None);
        let thin = zoned("away", [1.0, 0.3]);
        let (near, far) = (share(&thin, true, 7), share(&thin, true, 8));
        let shut = share(&zoned("here", [1.0, 1.0]), true, 8);
        assert!(anywhere > 0.05, "grown anywhere: {anywhere}");
        eprintln!("a third of them, by their zones: level 7 {near:.3}, level 8 {far:.3}; none where they keep out of: {shut:.3}");
        assert!(near < stamped * 0.6 && far < canopy * 0.6 && far > near * 0.5 && far < near * 2.0, "level 7 {near}, level 8 {far}");
        assert_eq!(shut, 0.0);
    }

    #[test]
    fn apply_generated_node_preserves_uniform_solid_matter() {
        let mut store = BrickTree::new(0, IVec3::ONE, IVec3::ZERO);
        let mut pending = FxHashMap::default();
        let id_solid = store.alloc(1);
        let id_sure = store.alloc(1);
        let id_air = store.alloc(1);
        let out = GpuGeneratedNodes {
            structure: vec![-1, 7, -1],
            slot: vec![-1, -1, -1],
            summary: vec![
                0xffff_ffff, 0xffff_ffff, 0x0505_0505, // uniform solid matter 5 despite st = -1
                0, 0, 0, // surely solid matter 7
                0, 0, 0, // uncertain air (all 0)
            ],
            cells: Vec::new(),
            normals: Vec::new(),
            packed: Vec::new(),
            cover: None,
            ms: 0.0,
        };
        apply_generated_node(&mut store, &mut pending, id_solid, 0, &out, false);
        apply_generated_node(&mut store, &mut pending, id_sure, 1, &out, false);
        apply_generated_node(&mut store, &mut pending, id_air, 2, &out, false);

        assert_eq!(store.kind[id_solid], 5);
        assert_eq!(store.open[id_solid], 1);
        assert_eq!(store.kind[id_sure], 7);
        assert_eq!(store.open[id_sure], 0);
        assert_eq!(store.kind[id_air], 0);
        assert_eq!(store.open[id_air], 1);
    }
}
