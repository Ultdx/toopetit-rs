//! GPU brick-tree terrain generator (`terrain-gen.ts` parity) running `shaders/terrain_gen.wgsl`
//! and `shaders/terrain_gen_inclusions.wgsl` on `wgpu 29`.
//!
//! Shares exact relief, river, zone, heightmap, curve, overhang, cave, crater, inclusion, and
//! scatter-variant binary layouts with `tp-scene` so CPU and GPU terrain generation stay bit-exact
//! (verified by `tp-bench gen-parity` at 0, 7, and 14 km).

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use rustc_hash::FxHashMap;
use tp_math::{Mulberry32, instance_threshold};
use tp_scene::craters::CRATER_HEAD;
use tp_scene::displacement::{DISPLACE_WORDS, MAX_DISPLACEMENTS, MAX_RECIPES, RECIPE_WORDS};
use tp_scene::inclusions::{MAX_INCLUSIONS, PART_WORDS, InclusionCache, Inclusions, parts_in, touch_mask};
use tp_scene::procedural::{
    MAX_RIVER_SEGMENTS, MAX_SURFACE_RULES, RIVER_STRIDE, RULE_WORDS, TerrainGenerator,
    TerrainParams, ToggleOr,
};
use tp_scene::relief_curves::{CURVE_POINTS, MAX_CURVES};
use tp_scene::scatter::{Carve, VariantCells, VariantGrid};
use tp_scene::zones::{ALL_ZONES, ZoneMaps};
use tp_scene::{Craters, GeneratorContext, TerrainSpec};
use tp_voxel::{Palette, SparseVolume};

use crate::card_tiles::CardTiles;
use crate::programs::Programs;
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::prune;
use crate::shaders::ShaderLibrary;

/// Output words per node in `out` storage buffer:
/// `[0..4]` structure & summary, `[4..1028]` cells (4096 B), `[1028..1284]` normals (1024 B),
/// `[1284..1540]` packed cells (1024 B), `[1540..1668]` smooth surface (512 B), `[1668..1732]` coverage (256 B).
pub const REC_WORDS: usize = 1732;
pub const REC_BYTES: usize = 4 * REC_WORDS;
/// Normal + smooth-surface byte stride per node (`1024 + 512`).
pub const NODE_NORMAL_BYTES: usize = 1536;
/// Words per variant brick in the `statics` buffer (`1024` cells + `256` normals).
pub const VARIANT_BRICK_WORDS: usize = 1280;
/// Maximum nodes dispatched in a single GPU batch (`2048`, scaled down when rivers exceed 128 segments).
pub const DEFAULT_BATCH_NODES: usize = 2048;
const BATCH_RIVERS: usize = 128;

// Exact word offsets in WGSL `struct Relief` (verified against naga reflection in unit tests).
const HEAD_OFF: usize = 88 + MAX_RIVER_SEGMENTS * RIVER_STRIDE + RULE_WORDS * MAX_SURFACE_RULES + 8 * ALL_ZONES;
const OV_OFF: usize = HEAD_OFF + 8 + 8 + 4 * MAX_CURVES + 2 * MAX_CURVES * CURVE_POINTS;
const FAR_OFF: usize = OV_OFF + 12;
/// The far canopy (`canopy`, `canopyRule`: Session 39), after the scatter's bands.
const CANOPY_OFF: usize = FAR_OFF + 48;
/// Its rules at most (three `vec4f` each).
pub const CANOPY_RULES: usize = 96;

/// A packaged default, with an explicit run-time choice for paired trials.
fn hybrid_enabled(request: Option<&str>, packaged: Option<&str>) -> bool {
    match request {
        Some("0") => false,
        Some("1") => true,
        _ => packaged == Some("1"),
    }
}

pub(crate) fn hybrid_canopy() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    let request = std::env::var("TP_CANOPY_HYBRID").ok();
    #[cfg(target_arch = "wasm32")]
    let request: Option<String> = None;
    hybrid_enabled(request.as_deref(), option_env!("TP_CANOPY_HYBRID"))
}

/// A private pair of diagnostic tags when available. With a full palette
/// keep the original generator bytes and record which ones are ambiguous.
#[derive(Default)]
pub(crate) struct CanopyDiagnostic {
    pub zone: Option<usize>,
    pub tags: Option<[u8; 2]>,
    pub selected: [u32; 8],
    pub other: [u32; 8],
}

impl CanopyDiagnostic {
    pub fn reset(&mut self, slots: &mut impl ExactSizeIterator<Item = u8>, active: bool) {
        let tags = (active && slots.len() >= 2).then(|| [slots.next().unwrap(), slots.next().unwrap()]);
        *self = Self { zone: self.zone, tags, ..Self::default() };
    }

    fn entries(&mut self, c: &tp_scene::scatter::CanopyRule, cell: f64) -> [u8; 2] {
        let selected = c.crown[1] - c.sink >= 0.75 * cell && (self.zone.is_none() || self.zone == c.zone);
        let entries = [c.entry, c.carpet];
        if let Some(tags) = self.tags {
            return if selected { tags } else { entries };
        }
        let bits = if selected { &mut self.selected } else { &mut self.other };
        for m in entries {
            bits[usize::from(m >> 5)] |= 1u32 << (m & 31);
        }
        entries
    }
}

/// Preserve the old coverage ordering when every rule fits. Otherwise first
/// reserve a representative of each zone among the taller crowns and among
/// the ground colours. Either group may use the other's unclaimed capacity.
fn canopy_order(rules: &[tp_scene::scatter::CanopyRule], cell: f64) -> Vec<&tp_scene::scatter::CanopyRule> {
    let mut ranked: Vec<_> = rules.iter().collect();
    ranked.sort_by(|a, b| b.cover.total_cmp(&a.cover));
    if ranked.len() <= CANOPY_RULES {
        return ranked;
    }
    let mut seen = rustc_hash::FxHashSet::default();
    let mut crowns = Vec::new();
    let mut ground = Vec::new();
    // Prefer a complete cell over a marginal one when both represent the same zone.
    ranked.sort_by_key(|r| r.crown[1] - r.sink < cell);
    for r in ranked {
        let tall = r.crown[1] - r.sink >= 0.75 * cell;
        let first = seen.insert((tall, r.zone));
        let group = if tall { &mut crowns } else { &mut ground };
        group.push((!first, r));
    }
    crowns.sort_by_key(|&(repeat, _)| repeat);
    ground.sort_by_key(|&(repeat, _)| repeat);
    let count = crowns.len().min((CANOPY_RULES * 3 / 4).max(CANOPY_RULES.saturating_sub(ground.len())));
    let rest = crowns.split_off(count);
    let tail = ground.split_off(CANOPY_RULES - count);
    crowns.into_iter().chain(ground).chain(rest).chain(tail).map(|(_, r)| r).collect()
}

/// The experiment shares a projected crown between compatible density rules.
/// Combining their optical depths preserves 1 - exp(-sum(cover) * weight).
/// A different soil, altitude, slope, exclusion or density response stays separate.
fn projected_crowns(
    rules: &[tp_scene::scatter::CanopyRule],
    cell: f64,
) -> (Vec<tp_scene::scatter::CanopyRule>, Vec<(usize, usize)>) {
    use tp_scene::scatter::CanopyRule;
    let mut ranked = canopy_order(rules, cell);
    let tall = |r: &CanopyRule| r.crown[1] - r.sink >= 0.75 * cell;
    ranked.sort_by_key(|r| !tall(r));
    let mut profiles: Vec<CanopyRule> = Vec::new();
    let mut shared = Vec::new();
    for r in ranked {
        // Keep the dominant species' look. Prefer sharing an identical look
        // before dropping any species in an over-subscribed forest.
        let same = |p: &CanopyRule| {
            tall(p) && p.zone == r.zone && p.outside == r.outside && p.density == r.density
                && p.base == r.base && p.slope == r.slope && p.on == r.on
                && p.in_water == r.in_water && p.sink == r.sink
        };
        if tall(r) && rules.len() > CANOPY_RULES {
            let at = profiles.iter().position(|p| same(p) && p.carpet == r.carpet)
                .or_else(|| (profiles.len() >= CANOPY_RULES * 3 / 4)
                    .then(|| profiles.iter().position(same)).flatten());
            if let Some(i) = at {
                let p = &mut profiles[i];
                let w = r.cover / (p.cover + r.cover);
                p.width += (r.width - p.width) * w;
                for k in 0..2 { p.crown[k] += (r.crown[k] - p.crown[k]) * w; }
                p.max_dim = p.max_dim.max(r.max_dim);
                p.cover += r.cover;
                shared.push((r.rule_index, p.rule_index));
                continue;
            }
        }
        profiles.push(r.clone());
    }
    (profiles, shared)
}

/// Width alone cannot make a flat ground cover a tall silhouette. Keep
/// the original small-plant cutoff for every finer, still stamped level.
fn canopy_dimension(r: &tp_scene::scatter::CanopyRule, cell: f64) -> f32 {
    (r.max_dim as f64).min((r.crown[1] - r.sink).max(0.25 * cell)) as f32
}

#[cfg(any(test, not(target_arch = "wasm32")))]
fn canopy_report(rules: &[&tp_scene::scatter::CanopyRule]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    writeln!(out, "canopy total={} kept={} limit={CANOPY_RULES}", rules.len(), rules.len().min(CANOPY_RULES)).unwrap();
    for (rank, c) in rules.iter().enumerate() {
        writeln!(
            out,
            "canopy rule={} rank={rank} kept={} zone={} outside={} entry={} palette={} cover={:.5} width={:.1} bottom={:.1} top={:.1} dim={}",
            c.rule_index, u8::from(rank < CANOPY_RULES), c.zone.map_or(-1, |k| k as i32), c.outside.map_or(-1, |k| k as i32),
            c.entry, c.carpet, c.cover, c.width, c.crown[0], c.crown[1], c.max_dim
        ).unwrap();
    }
    out
}

/// The first level whose stamping leaves the small plants out (`plants_asked`): their colour on the ground from there on.
const CARPETS_FROM: u32 = 5;
/// The relief's displacement (`dsp`, `dspFrame`, `dspRule`), after the far canopy.
const DSP_OFF: usize = CANOPY_OFF + 4 + 16 * CANOPY_RULES;
/// The map's shape, border and fine noise (`hm3`, `hm4`), after it.
const HM3_OFF: usize = DSP_OFF + 4 + RECIPE_WORDS * MAX_RECIPES + DISPLACE_WORDS * MAX_DISPLACEMENTS;
/// The relief's scales in three parts (`scales`, `farTimes`), after them.
const SCALES_OFF: usize = HM3_OFF + 8;
/// Those scales: 12, the mountains' 12 octaves, the caves' entrances', the snow's, the chambers' 4 and the tunnels' 2.
const FAR_SCALES: usize = 32;
/// The sine and cosine of each 64th of a turn (`turn`, `sinTurn`), after them.
const TURN_OFF: usize = SCALES_OFF + 4 * FAR_SCALES;
/// The dip of each surface rule's beds (`dips`), two scales a rule, after it.
const DIPS_OFF: usize = TURN_OFF + 128;
const RELIEF_BASE_WORDS: usize = DIPS_OFF + 8 * MAX_SURFACE_RULES;
/// Words of the table a displaced node's cells share (44 lanes by 30 rows for each of the two families, two to a word).
const DSP_TABLE: usize = 44 * 30;
/// Those of one whose cells may read the rules of several recipes: two of them at the largest, three or four as they mostly are. (With
/// what else a node keeps, 32 KB: the most some cards give a workgroup.)
const DSP_TABLE_SHARED: usize = 2400;
/// The recipes a node may read (`DSP_SIDES`).
const DSP_SIDES: usize = 4;
/// A batch's two timestamps.
const CLOCK_BYTES: u64 = 16;
/// The columns of a displaced node and their border (19 by 19).
const DSP_COLUMNS: usize = 361;
/// Nodes in a batch at most with a displacement: its cells cost more.
const DISPLACED_BATCH: usize = 1024;
const RELIEF_INC_WORDS: usize =
    RELIEF_BASE_WORDS + 4 + 4 * MAX_INCLUSIONS + 8 * MAX_INCLUSIONS + 8 + 8 * MAX_INCLUSIONS;

/// A scale in three parts whose sum is it to 46 bits: 11 significant bits, 11 more, the rest (`terrain_gen.wgsl`'s `farTimes`: a place of
/// 24 bits times one of the first two is exact in `f32`).
fn far_scale(s: f64) -> [f32; 3] {
    let top = |v: f64| f64::from_bits(v.to_bits() & !((1u64 << 42) - 1));
    let a = top(s);
    let b = top(s - a);
    [a as f32, b as f32, (s - a - b) as f32]
}

/// Variant data uploaded into the GPU `statics` buffer for scatter stamping.
pub struct GpuVariant<'a> {
    pub volume: Option<&'a SparseVolume>,
    pub occupied: Option<&'a VariantGrid>,
    pub full_dims: Option<[i32; 3]>,
    pub reduced: FxHashMap<u32, &'a VariantCells>,
    pub covers: FxHashMap<u32, &'a [u8]>,
    pub normals: Option<&'a FxHashMap<u32, [u8; 1024]>>,
}

/// Scatter instance placed in a node (16 floats matching `terrain-gen.ts` `NodeInstances`).
#[derive(Debug, Clone, Copy)]
pub struct GpuNodeInstance {
    pub slot: u32,
    pub position: [f64; 3],
    pub cos: f64,
    pub sin: f64,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub rule_index: i32,
    pub col_x: i32,
    pub col_z: i32,
    pub inst_index: i32,
    /// How it leans with the ground (`tp_scene::LEAN_UNIT`ths of the direction its upright points to, along x and z; `[0, 0]`: it does not).
    pub lean: [i16; 2],
}

/// Optional carve range for one node (`16×16` columns `[lo, hi)` in terrain voxels).
pub struct GpuNodeCarve<'a> {
    pub lo: &'a [i32; 256],
    pub hi: &'a [i32; 256],
    pub force: bool,
}

/// Per-node crater index list reaching that node.
pub struct GpuNodeCraters {
    pub list: Vec<usize>,
    pub inside: bool,
}

/// Output of one [`GpuTerrainGen::generate_nodes`] call.
pub struct GpuGeneratedNodes {
    /// Per node: `0` surely empty, `> 0` uniform material, `< 0` detailed (`-1` surface, `-2` buried cave, `-3` buried soil/inclusions).
    pub structure: Vec<i32>,
    /// Per node: dense slot index into `cells`/`normals`/`packed`, or `-1` if uniform/empty.
    pub slot: Vec<i32>,
    /// Per node: 3 summary words `[occ_lo, occ_hi, palette]`.
    pub summary: Vec<u32>,
    /// Detailed node voxel cells (`4096` bytes per dense slot).
    pub cells: Vec<u8>,
    /// Detailed node normals (`1024` B) + smooth surface (`512` B) = `1536` bytes per dense slot.
    pub normals: Vec<u8>,
    /// Detailed node palette-packed cells (`256` u32 words per dense slot).
    pub packed: Vec<u32>,
    /// Optional projected canopy coverage (`256` bytes per dense slot when `cover_on`).
    pub cover: Option<Vec<u8>>,
    /// Elapsed wall-clock time in milliseconds.
    pub ms: f64,
}

/// Of recipes' `frames` and all their `rules`, the first that moves walls: its frame, then the rules of its walls.
pub(crate) fn first_walls(frames: &[[i32; RECIPE_WORDS]], rules: &[[i32; DISPLACE_WORDS]]) -> Vec<[i32; DISPLACE_WORDS]> {
    let Some(frame) = frames.iter().find(|f| f[14] > 0) else { return Vec::new() };
    let (first, count) = (frame[13] as usize, frame[14] as usize);
    let head = std::array::from_fn(|k| if k < 13 { frame[k] } else { 0 });
    std::iter::once(head).chain(rules[first..first + count].iter().copied()).collect()
}

/// The fields of `struct Relief` that say what a scene has, and that nothing changes once its program is made, with their words: written as a
/// number in its text where they are nothing (`prune::tell`). Not the snow's, the canopy's nor the craters': they come and go.
const LEFT_OFF: [(&str, usize); 10] = [
    ("R.caves", 27),
    ("R.strataCount", 25),
    ("R.chOn", 40),
    ("R.tuOn", 44),
    ("R.enOn", 48),
    ("R.pyrOn", 72),
    ("R.riverN", 76),
    ("R.ruleCount", 86),
    ("R.cv.x", HEAD_OFF + 8),
    ("R.ov.x", OV_OFF),
];
/// The same, in `f32`.
const LEFT_OFF_PARTS: [(&str, usize); 5] = [("R.lee", 7), ("R.ripples", 9), ("R.mountains", 11), ("R.undulation", 77), ("R.mounds", 79)];
/// How a scene's map is read: written whatever it is.
const MAP_READ: [(&str, usize); 3] = [("R.hm2.y", HEAD_OFF + 5), ("R.hm3.x", HM3_OFF), ("R.hm3.y", HM3_OFF + 1)];

fn left_off(words: &[u32]) -> Vec<(&'static str, String)> {
    let nothing = |w: &(&str, usize)| words[w.1] == 0;
    (LEFT_OFF.into_iter().filter(nothing).map(|w| (w.0, "0".to_string())))
        .chain(LEFT_OFF_PARTS.into_iter().filter(nothing).map(|p| (p.0, "0.0".to_string())))
        .chain(MAP_READ.map(|(name, at)| (name, (words[at] as i32).to_string())))
        .collect()
}

/// A shader's text without the blocks `kept` refuses, each between a line `//#if <its name>` and a line `//#end`. The pipeline's constants turn
/// the same code off, but the driver goes through all of it before it drops it: 47 s for a displaced scene's first load, 27 without.
fn without_blocks(code: &str, kept: impl Fn(&str) -> bool) -> String {
    let mut out = String::with_capacity(code.len());
    let mut on = true;
    for line in code.lines() {
        match line.strip_prefix("//#") {
            Some(mark) => on = mark.strip_prefix("if ").is_none_or(|name| kept(name.trim())),
            None if on => {
                out.push_str(line);
                out.push('\n');
            }
            None => {}
        }
    }
    out
}

fn gradient_permutation(seed: i32) -> [u32; 512] {
    let mut perm = [0u32; 512];
    let mut rng = Mulberry32::new(seed.wrapping_mul(7919).wrapping_add(17));
    for i in 0..256 {
        perm[i] = i as u32;
    }
    for i in (1..256).rev() {
        let j = (rng.next_f64() * (i + 1) as f64).floor() as usize;
        perm.swap(i, j);
    }
    for i in 0..256 {
        perm[i + 256] = perm[i];
    }
    perm
}

fn align_words_4(words: usize) -> usize {
    words.div_ceil(4) * 4
}

/// A variant's near part as the generator reads it, its offsets counted from its own start (`begin_near` adds the place it is given):
/// made off the frame. A tree's took 12 to 19 ms to build and copy in the frame that first needed it.
pub struct NearWords {
    words: Vec<u32>,
    /// The words of its grid of bricks, at the start.
    grid: usize,
    desc: [u32; 12],
}

impl NearWords {
    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }
}

/// A variant being sent to the generator (`pump_near`): its place, the words sent of it.
struct NearSending {
    slot: u32,
    at: usize,
    sent: usize,
    near: NearWords,
}

/// Build a variant's near part: its 1 cm volume and normals, its levels 2 and 3 (`terrain-gen.ts:pageIn`).
pub fn near_words(
    volume: &SparseVolume,
    normals: Option<&FxHashMap<u32, [u8; 1024]>>,
    occupied: Option<&VariantGrid>,
    reduced_near: &FxHashMap<u32, &VariantCells>,
) -> NearWords {
    let need = GpuTerrainGen::near_words_needed(volume, reduced_near);
    let nx = ((volume.dims.x + 15) >> 4) as usize;
    let ny = ((volume.dims.y + 15) >> 4) as usize;
    let nz = ((volume.dims.z + 15) >> 4) as usize;
    let grid = nx * ny * nz;
    let mut words = vec![0u32; need];
    let mut o = grid;
    for (&bk, &m) in &volume.uniform {
        let idx = bk.bx() as usize + nx * (bk.by() as usize + ny * bk.bz() as usize);
        words[idx] = 0x8000_0000 | (m as u32);
    }
    for (&bk, b) in &volume.bricks {
        let idx = bk.bx() as usize + nx * (bk.by() as usize + ny * bk.bz() as usize);
        words[idx] = o as u32;
        let cell_dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words[o..o + 1024]);
        cell_dst.copy_from_slice(&*b.cells);
        if let Some(nbytes) = normals.and_then(|m| m.get(&bk.0)) {
            let norm_dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words[o + 1024..o + VARIANT_BRICK_WORDS]);
            norm_dst.copy_from_slice(nbytes);
        }
        o += VARIANT_BRICK_WORDS;
    }
    // (Phase 42.6: the outer bricks of the base design left empty by a `fine` shrunk-crown design marked uniform air, so that `touches`
    // agrees across coarse and fine levels)
    if let Some(occ) = occupied.filter(|occ| occ.n == [nx, ny, nz]) {
        for (i, &flag) in occ.a.iter().enumerate() {
            if flag != 0 && words[i] == 0 {
                words[i] = 0x8000_0000;
            }
        }
    }
    let mut desc = [0u32; 12];
    desc[0] = volume.dims.x as u32;
    desc[1] = volume.dims.y as u32;
    desc[2] = volume.dims.z as u32;
    for k in [2u32, 3u32] {
        let Some(r) = reduced_near.get(&k) else { continue };
        let start = o;
        let cell_words = r.cells.len().div_ceil(4);
        let cell_dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words[o..o + cell_words]);
        cell_dst[..r.cells.len()].copy_from_slice(&r.cells);
        o += cell_words;
        if let Some(ref ch) = r.chance {
            let ch_dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words[o..o + cell_words]);
            ch_dst[..ch.len()].copy_from_slice(ch);
            o += cell_words;
        }
        let at_d = 4 + 4 * (k - 2) as usize;
        desc[at_d] = r.dims[0] as u32;
        desc[at_d + 1] = r.dims[1] as u32;
        desc[at_d + 2] = r.dims[2] as u32;
        desc[at_d + 3] = start as u32 | if r.chance.is_some() { 0x8000_0000 } else { 0 };
    }
    NearWords { words, grid, desc }
}

/// Batches of nodes in flight at most: a window's frame waits for the GPU two frames behind, so one batch at a time came back every
/// third frame (the oracle keeps its requests going, `TreeLod.pump`).
pub const GEN_IN_FLIGHT: usize = 3;

struct PendingAsyncBatch {
    count: usize,
    read_buf: wgpu::Buffer,
    copy_bytes: u64,
    started: Instant,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// GPU compute generator for brick-tree terrain nodes (`terrain_gen.wgsl`).
pub struct GpuTerrainGen {
    params: Vec<u32>,
    caves: bool,
    has_inclusions: bool,
    batch_limit: usize,
    cover_on: bool,
    permutations: Vec<u32>,
    zones_cpu: ZoneMaps,
    inclusions_cpu: Option<Inclusions>,
    inc_cache: InclusionCache,
    inc_node_buf: Vec<i32>,
    inc_parts_buf: Vec<i32>,

    uniform_buf: wgpu::Buffer,
    statics_buf: wgpu::Buffer,
    zones_buf: wgpu::Buffer,
    heights_buf: wgpu::Buffer,
    /// A given relief's tiles, read in place of both.
    tiles: Option<CardTiles>,
    out_buf: Option<wgpu::Buffer>,
    corners_buf: Option<wgpu::Buffer>,
    read_buf: Option<wgpu::Buffer>,
    batch_buf: Option<(wgpu::Buffer, usize)>,
    out_capacity_nodes: usize,

    // Phase 41.6 incremental `statics` buffer paging (zero-rebuild near variant paging).
    statics_cap_words: usize,
    statics_max_words: usize,
    paged_initialized: bool,
    paged_max_slots: usize,
    /// The variants its scene's scatter rules may draw, at most: the table's slots.
    variants_most: usize,
    free_ranges: Vec<(usize, usize)>,
    far_descs: FxHashMap<u32, [u32; 4]>,
    near_allocs: FxHashMap<u32, (usize, usize)>,
    /// The near variants being sent, the oldest first (`begin_near`, `pump_near`).
    near_sending: Vec<NearSending>,

    // Non-blocking async GPU node generation: the batches in flight, the oldest first, and their readback buffers to use again.
    pending_async: VecDeque<PendingAsyncBatch>,
    /// What the card takes for a batch (two timestamps, resolved here, read with the batch), and how long their tick is (ns); none where it has no such thing.
    clock: Option<(wgpu::QuerySet, wgpu::Buffer, f64)>,
    read_spare: Vec<wgpu::Buffer>,
    /// The card's time for the last batch read back (ms), and its nodes.
    pub card_ms: f64,
    pub card_nodes: usize,

    bind_layout: wgpu::BindGroupLayout,
    main_pipeline: wgpu::ComputePipeline,
    corners_pipeline: wgpu::ComputePipeline,
}

impl GpuTerrainGen {
    /// Build a GPU terrain generator directly from a loaded `TerrainSpec`, scene seed, and `Palette`.
    pub fn from_terrain_spec(
        ctx: &GpuContext,
        shaders: &mut ShaderLibrary,
        spec: &TerrainSpec,
        scene_seed: i32,
        palette: &Palette,
    ) -> Result<Self, RenderError> {
        let mut params: TerrainParams = serde_json::from_value(serde_json::Value::Object(
            spec.generator.params.clone(),
        ))
        .map_err(|e| RenderError::Config(format!("invalid terrain generator params: {e}")))?;
        params.apply_resolved_grids(&spec.resolved_grids);
        let extent = spec.extent.as_ref().map(|e| (e.min, e.max));
        let leaning = spec.scatter.as_deref().unwrap_or(&[]).iter().any(|r| r.align.is_some_and(|a| a > 0.0));
        let mut made = Self::new(
            ctx,
            shaders,
            &params,
            scene_seed,
            palette,
            extent,
            spec.material.as_deref().unwrap_or("sand"),
            leaning,
        )?;
        // (a rule whose plants are each their own, `"variants": 0`, as many as a table of 40 KB more holds)
        let variants = spec.scatter.as_deref().unwrap_or(&[]).iter().map(|r| if r.variants == Some(0) { 256 } else { r.variants.unwrap_or(8) as usize });
        made.variants_most = variants.sum::<usize>().max(256);
        Ok(made)
    }

    /// The frame and the rules, as the generator reads them (`Displacements::words`), of the displaced relief's first recipe that moves walls; none
    /// where nothing does.
    pub(crate) fn displacement_words(&self) -> Vec<[i32; DISPLACE_WORDS]> {
        let word = |at: usize| self.params[DSP_OFF + 4 + at] as i32;
        let frames: Vec<[i32; RECIPE_WORDS]> = (0..self.params[DSP_OFF] as usize).map(|r| std::array::from_fn(|k| word(RECIPE_WORDS * r + k))).collect();
        let rules: Vec<[i32; DISPLACE_WORDS]> = (0..MAX_DISPLACEMENTS).map(|j| std::array::from_fn(|k| word(RECIPE_WORDS * MAX_RECIPES + DISPLACE_WORDS * j + k))).collect();
        first_walls(&frames, &rules)
    }

    /// Build a GPU terrain generator from parsed [`TerrainParams`] (`leaning`: some of the plants it stamps lean with the ground).
    pub fn new(
        ctx: &GpuContext,
        shaders: &mut ShaderLibrary,
        p: &TerrainParams,
        scene_seed: i32,
        palette: &Palette,
        extent: Option<([i32; 2], [i32; 2])>,
        fallback_material: &str,
        leaning: bool,
    ) -> Result<Self, RenderError> {
        let strata = p.strata.as_deref().unwrap_or(&[]);
        if strata.len() > 4 {
            return Err(RenderError::Config(
                "GPU terrain generator supports at most 4 strata".into(),
            ));
        }

        // Compile one tiny CPU TerrainGenerator instance to reuse exact slope-zone, rule, river,
        // heightmap, curve, overhang, and inclusion compilation from `tp-scene`.
        let empty_prefabs = rustc_hash::FxHashMap::default();
        let mut gctx = GeneratorContext::simple(scene_seed, palette, fallback_material, &empty_prefabs);
        gctx.tree = true;
        let compiled = TerrainGenerator::new(p, [1, 1, 1], &gctx)?;

        let incs_opt = compiled.inclusions().cloned();
        let has_inclusions = incs_opt.is_some();
        let total_words = if has_inclusions {
            RELIEF_INC_WORDS
        } else {
            RELIEF_BASE_WORDS
        };
        let mut words = vec![0u32; total_words];
        let set_f = |w: &mut [u32], idx: usize, v: f32| w[idx] = v.to_bits();
        let set_i = |w: &mut [u32], idx: usize, v: i32| w[idx] = v as u32;

        let mat_id = |id: &str| -> Result<i32, RenderError> {
            palette
                .material_index(id)
                .map(|m| m as i32)
                .map_err(|e| RenderError::Config(e.to_string()))
        };

        let s0 = p.seed.unwrap_or(scene_seed);
        let dir = p.direction.unwrap_or(0.6);
        let head_f = [
            p.base.unwrap_or(8.0) as f32,
            p.amplitude.unwrap_or(20.0) as f32,
            p.wavelength.unwrap_or(90.0) as f32,
            dir.cos() as f32,
            dir.sin() as f32,
            p.warp.unwrap_or(2.0) as f32,
            p.roughness.unwrap_or(6.0) as f32,
            p.lee.unwrap_or(0.0) as f32,
            p.phase.unwrap_or(0.0) as f32,
            p.ripples.unwrap_or(0.0) as f32,
            p.ripple_length.unwrap_or(12.0) as f32,
            p.mountains.unwrap_or(0.0) as f32,
            p.mountain_scale.unwrap_or(1600.0) as f32,
            p.surface_depth.unwrap_or(6.0) as f32,
            p.soil_depth.unwrap_or(40.0) as f32,
            p.steep.as_ref().map_or(0.0, |st| st.slope.unwrap_or(1.0)) as f32,
        ];
        for (k, &v) in head_f.iter().enumerate() {
            set_f(&mut words, k, v);
        }

        let surf_name = p.surface.as_deref().unwrap_or("sand");
        let surface = mat_id(surf_name)?;
        let under = mat_id(p.under.as_deref().unwrap_or(surf_name))?;
        let soil = match p.soil.as_deref() {
            Some(s) => mat_id(s)?,
            None => 0,
        };
        let steep_surface = match p.steep.as_ref() {
            Some(st) => mat_id(st.surface.as_deref().unwrap_or("stone"))?,
            None => 0,
        };
        let has_caves = p.caves.is_some();
        let head_i = [
            p.octaves.unwrap_or(4) as i32,
            p.mountain_octaves.unwrap_or(4) as i32,
            s0,
            s0.wrapping_add(101),
            s0.wrapping_add(202),
            surface,
            under,
            soil,
            steep_surface,
            strata.len() as i32,
            0,
            if has_caves { 1 } else { 0 },
        ];
        for (k, &v) in head_i.iter().enumerate() {
            set_i(&mut words, 16 + k, v);
        }

        for (k, st) in strata.iter().enumerate() {
            set_f(&mut words, 28 + k, st.up_to.map_or(f32::INFINITY, |v| v as f32));
            set_i(&mut words, 32 + k, mat_id(&st.surface)?);
        }

        if let Some((emin, emax)) = extent {
            set_i(&mut words, 53, 1);
            set_i(&mut words, 54, emin[0]);
            set_i(&mut words, 55, emin[1]);
            set_i(&mut words, 56, emax[0]);
            set_i(&mut words, 57, emax[1]);
        }

        if let Some(ref q) = p.pyramid {
            let pyr_f = [
                q.x as f32,
                q.z as f32,
                (q.base * 0.5) as f32,
                q.height as f32,
                q.top.unwrap_or(q.height) as f32,
                q.step as f32,
                q.y as f32,
            ];
            for (k, &v) in pyr_f.iter().enumerate() {
                set_f(&mut words, 64 + k, v);
            }
            set_i(&mut words, 72, 1);
            set_i(&mut words, 73, q.seed.unwrap_or(0));
            set_i(&mut words, 74, mat_id(q.material.as_deref().unwrap_or("limestone"))?);
        }

        // Rivers
        let river_segs = compiled.rivers().gpu_segments();
        let river_n = river_segs.len().min(MAX_RIVER_SEGMENTS);
        set_i(&mut words, 76, river_n as i32);
        let batch_limit = ((DEFAULT_BATCH_NODES * BATCH_RIVERS) / BATCH_RIVERS.max(river_n)).max(64);
        for (idx, seg) in river_segs.iter().take(river_n).enumerate() {
            let seg_words: &[u32] = bytemuck::cast_slice(std::slice::from_ref(seg));
            let base = 88 + idx * RIVER_STRIDE;
            words[base..base + RIVER_STRIDE].copy_from_slice(seg_words);
        }

        // The scales the relief multiplies a place by, as exact as f64 for the shader's `farTimes`.
        let set_far = |w: &mut [u32], at: usize, s: f64| far_scale(s).into_iter().enumerate().for_each(|(j, v)| set_f(w, at + j, v));
        {
            let wavelength = p.wavelength.unwrap_or(90.0);
            let ripple = p.ripple_length.unwrap_or(12.0);
            let swell = 1.0 / p.undulation_scale.unwrap_or(800.0);
            let mut scales = vec![
                1.0 / 48.0,
                dir.cos() / wavelength,
                dir.sin() / wavelength,
                1.0 / wavelength,
                2.3 / wavelength,
                swell * 0.5,
                swell,
                swell * 2.1,
                swell * 4.3,
                1.0 / p.mound_scale.unwrap_or(2400.0),
                dir.cos() / ripple,
                dir.sin() / ripple,
            ];
            let mut f = 1.0 / p.mountain_scale.unwrap_or(1600.0);
            while scales.len() < 24 {
                scales.push(f);
                f *= 2.1;
            }
            for (k, &s) in scales.iter().enumerate() {
                set_far(&mut words, SCALES_OFF + 4 * k, s);
            }
            set_far(&mut words, SCALES_OFF + 4 * 25, 1.0 / 600.0);
            for k in 0..64 {
                let a = std::f64::consts::TAU * k as f64 / 64.0;
                set_f(&mut words, TURN_OFF + 2 * k, a.sin() as f32);
                set_f(&mut words, TURN_OFF + 2 * k + 1, a.cos() as f32);
            }
        }

        // Medium-scale relief & snow
        set_f(&mut words, 77, p.undulation.unwrap_or(0.0) as f32);
        set_f(&mut words, 78, p.undulation_scale.unwrap_or(800.0) as f32);
        set_f(&mut words, 79, p.mounds.unwrap_or(0.0) as f32);
        set_f(&mut words, 80, p.mound_scale.unwrap_or(2400.0) as f32);
        set_f(&mut words, 81, 0.0); // snow depth
        set_f(&mut words, 82, -1e9); // snow floor
        set_i(&mut words, 83, mat_id("snow")?);
        let snow_slope = p
            .steep
            .as_ref()
            .map_or(2.0, |st| st.slope.unwrap_or(1.0) * st.snow.unwrap_or(2.0));
        set_f(&mut words, 84, snow_slope as f32);

        // Surface rules (Phase 39.8)
        let rules = compiled.rules();
        let rule_n = rules.len().min(MAX_SURFACE_RULES);
        set_i(&mut words, 86, rule_n as i32);
        let rules_off = 88 + MAX_RIVER_SEGMENTS * RIVER_STRIDE;
        for (idx, r) in rules.iter().take(rule_n).enumerate() {
            let gpu_r = r.to_gpu();
            let period = if r.flags & 256 != 0 { r.period } else { 1.0 };
            set_far(&mut words, DIPS_OFF + 8 * idx, r.dip_x / period);
            set_far(&mut words, DIPS_OFF + 8 * idx + 4, r.dip_z / period);
            let rw: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&gpu_r));
            let base = rules_off + idx * RULE_WORDS;
            words[base..base + RULE_WORDS].copy_from_slice(rw);
        }

        // Zones (Phase 39.8)
        let zones_cpu = compiled.zones().clone();
        let zone_n = zones_cpu.ids.len().min(ALL_ZONES);
        set_i(&mut words, 87, zone_n as i32);
        let zones_off = rules_off + RULE_WORDS * MAX_SURFACE_RULES;
        let head_words = zones_cpu.head_words();
        for (k, &w) in head_words.iter().take(8 * ALL_ZONES).enumerate() {
            set_i(&mut words, zones_off + k, w);
        }

        // Heightmap (Phase 39.8)
        let hm_data = compiled.height_grid().map(|g| {
            set_i(&mut words, HEAD_OFF, g.x0);
            set_i(&mut words, HEAD_OFF + 1, g.z0);
            set_i(&mut words, HEAD_OFF + 2, g.nx as i32);
            set_i(&mut words, HEAD_OFF + 3, g.nz as i32);
            set_i(&mut words, HEAD_OFF + 4, g.step);
            set_i(&mut words, HEAD_OFF + 5, if g.replace { 2 } else { 1 });
            set_i(&mut words, HEAD_OFF + 6, g.pyramid as i32);
            set_i(&mut words, HEAD_OFF + 7, g.slopes as i32);
            set_i(&mut words, HM3_OFF, g.shape as i32);
            set_i(&mut words, HM3_OFF + 1, g.border.is_some() as i32);
            let (to, fade) = g.border.unwrap_or((0.0, 1.0));
            for (k, v) in [to, fade, g.rough].into_iter().enumerate() {
                set_f(&mut words, HM3_OFF + 4 + k, v as f32);
            }
            g.data.as_slice()
        });

        // (a given relief: its tiles sent with the batches that read them)
        let reach = compiled.displacement().map_or(0, |d| d.reach());
        let tiles = compiled.parts().grid.and_then(|map| CardTiles::new(&ctx.device, &ctx.queue, map, reach, &zones_cpu));
        if let Some(t) = &tiles {
            let [at, n] = t.zone_words();
            set_i(&mut words, HEAD_OFF + 7, at);
            set_i(&mut words, HM3_OFF + 2, n);
        }

        // Relief curves (Phase 39.8)
        let curves = compiled.curves();
        let ch = HEAD_OFF + 8;
        set_i(&mut words, ch, curves.len().min(MAX_CURVES) as i32);
        for (k, c) in curves.iter().take(MAX_CURVES).enumerate() {
            set_i(&mut words, ch + 4 + 4 * k, c.xs.len() as i32);
            set_i(&mut words, ch + 4 + 4 * k + 1, c.zone);
            set_f(&mut words, ch + 4 + 4 * MAX_CURVES + k, c.period);
            for j in 0..c.xs.len().min(CURVE_POINTS) {
                let p_off = ch + 8 + 4 * MAX_CURVES + 2 * CURVE_POINTS * k + 2 * j;
                set_f(&mut words, p_off, c.xs[j]);
                set_f(&mut words, p_off + 1, c.ys[j]);
            }
        }

        // Overhangs (Phase 39.8)
        if let Some(ov) = compiled.overhangs() {
            let ov_vals = [
                1,
                ov.zone as i32,
                ov.top,
                ov.depth,
                ov.across,
                ov.up,
                ov.tq,
                ov.seed,
                ov.most,
                ov.octaves as i32,
                0,
                0,
            ];
            for (k, &v) in ov_vals.iter().enumerate() {
                set_i(&mut words, OV_OFF + k, v);
            }
        }

        // The relief displaced in volume (its zones' weights read as on the CPU)
        let displaced = compiled.displacement().is_some();
        let batch_limit = if displaced { batch_limit.min(DISPLACED_BATCH) } else { batch_limit };
        if let Some(rules) = compiled.displacement() {
            let (frames, all) = rules.words();
            set_i(&mut words, DSP_OFF, frames.len() as i32);
            set_i(&mut words, DSP_OFF + 1, rules.reach());
            for (k, &v) in frames.iter().flatten().enumerate() {
                set_i(&mut words, DSP_OFF + 4 + k, v);
            }
            for (k, &v) in all.iter().flatten().enumerate() {
                set_i(&mut words, DSP_OFF + 4 + RECIPE_WORDS * MAX_RECIPES + k, v);
            }
        }

        // Scatter far bands (default disabled: x >= y)
        for k in 0..12 {
            set_f(&mut words, FAR_OFF + 4 * k, 1.0);
            set_f(&mut words, FAR_OFF + 4 * k + 1, 0.0);
            set_f(&mut words, FAR_OFF + 4 * k + 2, 0.0);
            set_f(&mut words, FAR_OFF + 4 * k + 3, 0.0);
        }

        // Inclusions (Phase 40)
        if let Some(ref incs) = incs_opt {
            let at = RELIEF_BASE_WORDS;
            set_i(&mut words, at, 1);
            set_i(&mut words, at + 1, 0);
            set_i(&mut words, at + 2, incs.most);
            set_i(&mut words, at + 3, incs.list.len() as i32);
            for (k, c) in incs.list.iter().take(MAX_INCLUSIONS).enumerate() {
                set_i(&mut words, at + 4 + 4 * k, c.matters[0] as i32);
                set_i(&mut words, at + 4 + 4 * k + 1, c.rim as i32);
                set_i(&mut words, at + 4 + 4 * k + 2, if c.outcrop { 1 } else { 0 });
                set_i(&mut words, at + 4 + 4 * k + 3, c.most);
                for (mi, &m) in c.matters.iter().take(8).enumerate() {
                    set_i(&mut words, at + 4 + 12 * MAX_INCLUSIONS + 8 + 8 * k + mi, m as i32);
                }
                for m in 0..256 {
                    if c.hosts[m] != 0 {
                        words[at + 4 + 4 * MAX_INCLUSIONS + 8 * k + (m >> 5)] |= 1u32 << (m & 31);
                    }
                }
            }
            for m in 0..256 {
                if incs.hosts[m] != 0 {
                    words[at + 4 + 12 * MAX_INCLUSIONS + (m >> 5)] |= 1u32 << (m & 31);
                }
            }
        }

        // Caves + 8 gradient permutations
        let mut permutations = vec![0u32; 8 * 512];
        if let Some(ref c) = p.caves {
            let depth = c.depth.unwrap_or(600.0);
            let fade = (depth / 3.0).min(c.fade.unwrap_or(150.0));
            set_f(&mut words, 36, c.roof.unwrap_or(150.0) as f32);
            set_f(&mut words, 37, depth as f32);
            set_f(&mut words, 38, fade as f32);
            set_f(&mut words, 39, 1.2);

            match &c.chambers {
                Some(ToggleOr::Off(false)) => set_i(&mut words, 40, 0),
                other => {
                    let (scale, thresh, flat) = match other {
                        Some(ToggleOr::Config(cfg)) => (
                            cfg.scale.unwrap_or(2400.0),
                            cfg.threshold.unwrap_or(0.42),
                            cfg.flatten.unwrap_or(0.6),
                        ),
                        _ => (2400.0, 0.42, 0.6),
                    };
                    set_i(&mut words, 40, 1);
                    set_f(&mut words, 41, thresh as f32);
                    set_f(&mut words, 42, (1.0 / scale) as f32);
                    for (k, f) in [1.0, 2.1, 4.4, 9.3].into_iter().enumerate() {
                        set_far(&mut words, SCALES_OFF + 4 * (26 + k), f / scale);
                    }
                    set_f(&mut words, 43, (1.0 / (scale * flat)) as f32);
                }
            }
            match &c.tunnels {
                Some(ToggleOr::Off(false)) => set_i(&mut words, 44, 0),
                other => {
                    let (scale, width, flat) = match other {
                        Some(ToggleOr::Config(cfg)) => (
                            cfg.scale.unwrap_or(1500.0),
                            cfg.width.unwrap_or(0.075),
                            cfg.flatten.unwrap_or(0.75),
                        ),
                        _ => (1500.0, 0.075, 0.75),
                    };
                    set_i(&mut words, 44, 1);
                    set_f(&mut words, 45, width as f32);
                    set_f(&mut words, 46, (1.0 / scale) as f32);
                    for (k, f) in [3.2, 0.5].into_iter().enumerate() {
                        set_far(&mut words, SCALES_OFF + 4 * (30 + k), f / scale);
                    }
                    set_f(&mut words, 47, (1.0 / (scale * flat)) as f32);
                }
            }
            match &c.entrances {
                Some(ToggleOr::Off(false)) => set_i(&mut words, 48, 0),
                other => {
                    let (scale, thresh, ramp) = match other {
                        Some(ToggleOr::Config(cfg)) => (
                            cfg.scale.unwrap_or(3000.0),
                            cfg.threshold.unwrap_or(0.75),
                            cfg.ramp.unwrap_or(0.12),
                        ),
                        _ => (3000.0, 0.75, 0.12),
                    };
                    set_i(&mut words, 48, 1);
                    set_f(&mut words, 49, thresh as f32);
                    set_f(&mut words, 50, scale as f32);
                    set_far(&mut words, SCALES_OFF + 4 * 24, 1.0 / scale);
                    set_f(&mut words, 51, ramp as f32);
                }
            }
            set_i(&mut words, 52, s0.wrapping_add(304));
            let seeds = [
                s0.wrapping_add(301),
                s0.wrapping_add(311),
                s0.wrapping_add(321),
                s0.wrapping_add(331),
                s0.wrapping_add(302),
                s0.wrapping_add(303),
                s0.wrapping_add(307),
                s0.wrapping_add(306),
            ];
            for (k, &sk) in seeds.iter().enumerate() {
                let p_arr = gradient_permutation(sk);
                permutations[k * 512..(k + 1) * 512].copy_from_slice(&p_arr);
            }
        }

        words[63] = permutations.len() as u32; // descOff

        let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-relief-uniform"),
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let zones_padded_len = zones_cpu.bytes.len().max(4).div_ceil(4) * 4;
        let zones_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-zones"),
            size: zones_padded_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !zones_cpu.bytes.is_empty() {
            let mut zb = vec![0u8; zones_padded_len];
            zb[..zones_cpu.bytes.len()].copy_from_slice(&zones_cpu.bytes);
            ctx.queue.write_buffer(&zones_buf, 0, &zb);
        }

        let heights_len_bytes = hm_data.map_or(4, |d| (d.len() * 4).max(4));
        let heights_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-heights"),
            size: heights_len_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(d) = hm_data {
            ctx.queue
                .write_buffer(&heights_buf, 0, bytemuck::cast_slice(d));
        }

        // Initial statics buffer (permutations + 1 empty variant descriptor slot)
        let init_statics_words = permutations.len() + 40;
        let statics_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-statics"),
            size: (init_statics_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&statics_buf, 0, bytemuck::cast_slice(&permutations));

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain-gen-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_ro(1),
                    storage_rw(2),
                    storage_ro(3),
                    storage_rw(4),
                    storage_ro(5),
                    storage_ro(6),
                ],
            });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("terrain-gen-pl"),
                bind_group_layouts: &[Some(&bind_layout)],
                immediate_size: 0,
            });

        let shader_name = if has_inclusions {
            "terrain_gen_inclusions"
        } else {
            "terrain_gen"
        };
        // (the displacement's code left out of the shader where there is none: it slows every node)
        // (nor the slabs' where no recipe has any, nor the second recipe of a column where there is one that moves walls at most)
        let (movers, cracked): (Vec<usize>, bool) = compiled.displacement().map_or((Vec::new(), false), |d| (d.movers().collect(), d.cracks()));
        let (table, columns) = match movers[..] {
            [] if displaced => (1, DSP_COLUMNS),
            [] => (1, 1),
            [_] => (DSP_TABLE, DSP_COLUMNS),
            _ => (DSP_TABLE_SHARED, 2 * DSP_COLUMNS),
        };
        // (and that of the plants that lean)
        // (what this scene leaves off, told in the program's text: the driver would go through it all the same, prune.rs)
        let settled = [
            ("LEANING", leaning.to_string()),
            ("DISPLACED", displaced.to_string()),
            ("CRACKED", cracked.to_string()),
            ("TILED", tiles.is_some().to_string()),
            ("DIPS", compiled.rules().iter().any(|r| r.flags & 1024 != 0).to_string()),
            ("DSP_SIDES", if movers.len() > 1 { DSP_SIDES } else { 1 }.to_string()),
            ("DSP_ONLY", if let [one] = movers[..] { one as i32 } else { -1 }.to_string()),
            ("DSP_TAB", format!("{table}u")),
            ("DSP_COLS", format!("{columns}u")),
            ("DSP_CUTS", format!("{}u", if cracked { DSP_COLUMNS } else { 1 })),
        ];
        let code = without_blocks(&shaders.read_source(shader_name)?, |block| match block {
            "cracked" => cracked,
            "several" => movers.len() > 1,
            _ => movers.len() == 1,
        });
        let code = prune::tell(&prune::settle(&code, &settled), &left_off(&words));
        let module = &ShaderLibrary::compile_pruned(&ctx.device, shader_name, &code)?;
        let main_pipeline = ctx
            .device
            .compute_program(&wgpu::ComputePipelineDescriptor {
                label: Some("terrain-gen-main"),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let corners_pipeline =
            ctx.device
                .compute_program(&wgpu::ComputePipelineDescriptor {
                    label: Some("terrain-gen-corners"),
                    layout: Some(&pipeline_layout),
                    module,
                    entry_point: Some("cornersMain"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let statics_max_words = ((ctx
            .caps
            .max_storage_buffer_binding_size
            .min(ctx.caps.max_buffer_size) as usize)
            / 4)
            & !3;
        let statics_cap_words = align_words_4(permutations.len());

        Ok(Self {
            params: words,
            caves: has_caves,
            has_inclusions,
            batch_limit,
            cover_on: false,
            permutations,
            zones_cpu,
            inclusions_cpu: incs_opt,
            inc_cache: InclusionCache::new(),
            inc_node_buf: Vec::new(),
            inc_parts_buf: Vec::new(),
            uniform_buf,
            statics_buf,
            zones_buf,
            heights_buf,
            tiles,
            out_buf: None,
            corners_buf: None,
            read_buf: None,
            batch_buf: None,
            out_capacity_nodes: 0,
            statics_cap_words,
            statics_max_words,
            paged_initialized: false,
            paged_max_slots: 0,
            variants_most: 256,
            free_ranges: Vec::new(),
            far_descs: FxHashMap::default(),
            near_allocs: FxHashMap::default(),
            near_sending: Vec::new(),
            pending_async: VecDeque::new(),
            clock: ctx.caps.timestamp_query.then(|| {
                let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("terrain-gen-clock"), ty: wgpu::QueryType::Timestamp, count: 2 });
                let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain-gen-clock"),
                    size: CLOCK_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                (set, buf, ctx.caps.timestamp_period_ns as f64)
            }),
            read_spare: Vec::new(),
            card_ms: 0.0,
            card_nodes: 0,
            bind_layout,
            main_pipeline,
            corners_pipeline,
        })
    }

    /// The nodes a batch holds at most: what is sent beyond them is not made.
    #[inline]
    pub fn batch_most(&self) -> usize {
        self.batch_limit
    }

    pub fn has_inclusions(&self) -> bool {
        self.has_inclusions
    }

    pub fn set_snow(&mut self, depth: f32, floor: f32) {
        self.params[81] = depth.to_bits();
        self.params[82] = (if floor.is_finite() { floor } else { -1e9f32 }).to_bits();
    }

    pub fn set_far_bands(&mut self, bands: &[Option<[f32; 4]>; 12]) {
        for (k, band) in bands.iter().enumerate() {
            let v = band.unwrap_or([1.0, 0.0, 0.0, 0.0]);
            for j in 0..4 {
                self.params[FAR_OFF + 4 * k + j] = v[j].to_bits();
            }
        }
    }

    /// The far canopy (the port's own, Session 39): from level `from` on, the crowned rules drawn as their forest (`canopyAt` in
    /// `terrain_gen.wgsl`), up to `CANOPY_RULES` by zone, stature and coverage. None: the oracle's nodes, which
    /// draw no scattered object past the stamping. `water`: the zone of the land's fresh water, where those that are not `in_water` do not grow.
    pub fn set_canopy(&mut self, rules: &[tp_scene::scatter::CanopyRule], water: Option<u8>, from: u8) {
        self.set_canopy_debug(rules, water, from, None);
    }

    pub(crate) fn set_canopy_debug(
        &mut self,
        rules: &[tp_scene::scatter::CanopyRule],
        water: Option<u8>,
        from: u8,
        mut mask: Option<&mut CanopyDiagnostic>,
    ) {
        let cell = 2.0_f64.powi(i32::from(from));
        let hybrid = hybrid_canopy();
        let projected = hybrid.then(|| projected_crowns(rules, cell));
        let mut by_cover = match &projected {
            Some((profiles, _)) => profiles.iter().collect(),
            None => canopy_order(rules, cell),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var_os("TP_CANOPY_REPORT").is_some_and(|v| v == "1") {
            eprintln!("canopy-mode hybrid={} input={} first_level={from}", u8::from(hybrid), rules.len());
            if let Some((_, shared)) = &projected {
                for (member, profile) in shared {
                    eprintln!("canopy-member rule={member} profile={profile}");
                }
            }
            eprint!("{}", canopy_report(&by_cover));
        }
        by_cover.truncate(CANOPY_RULES);
        self.params[CANOPY_OFF] = by_cover.len() as u32;
        self.params[CANOPY_OFF + 1] = from as u32;
        // Negative first carpet level selects projected profiles without
        // changing the uniform layout or the baseline generator.
        self.params[CANOPY_OFF + 2] = if hybrid { CARPETS_FROM.wrapping_neg() } else { CARPETS_FROM };
        self.params[CANOPY_OFF + 3] = water.map_or(0, |k| k as u32 + 1);
        for (j, c) in by_cover.iter().enumerate() {
            // (alone, the zone it keeps out of is the first one's word with 256 over it; beside another, the tenth word)
            let zone = match (c.zone, c.outside) {
                (Some(k), _) => k as f32,
                (None, Some(k)) => k as f32 + 256.0,
                (None, None) => -1.0,
            };
            let outside = c.outside.filter(|_| c.zone.is_some()).map_or(0.0, |k| k as f32 + 1.0);
            let density = c.density.map_or(0.0, |(k, share)| {
                let [none, whole] = share.map(|s| (s.clamp(0.0, 1.0) * 255.0).round() as u32);
                (1 + (k as u32 | none << 8 | whole << 16)) as f32
            });
            // Classify only the profiles actually kept, after grouping.
            let [entry, carpet] = mask.as_deref_mut().map_or([c.entry, c.carpet], |d| d.entries(c, cell));
            let v = [
                c.cover as f32,
                c.base[0] as f32,
                c.base[1] as f32,
                c.sink as f32,
                c.crown[0] as f32,
                c.crown[1] as f32,
                zone,
                // (its crown's entry; 256 over it: it grows in the water too; its carpet's from the tenth bit on)
                (u32::from(entry) | u32::from(c.in_water) << 8 | u32::from(carpet) << 9) as f32,
                c.width as f32,
                canopy_dimension(c, cell),
                outside,
                density,
            ];
            for (w, x) in v.iter().enumerate() {
                self.params[CANOPY_OFF + 4 + 12 * j + w] = x.to_bits();
            }
            // (the ground it grows on: eight entries at most, four a word; its slope's ends, as the rise of a cell)
            let on = |w: usize| (0..4).map(|k| u32::from(c.on.get(4 * w + k).copied().unwrap_or(0)) << (8 * k)).sum::<u32>();
            let [least, most] = c.slope.map(|d| d.clamp(0.0, 89.5).to_radians().tan() as f32);
            for (w, x) in [on(0), on(1), least.to_bits(), most.to_bits()].into_iter().enumerate() {
                self.params[CANOPY_OFF + 4 + 12 * CANOPY_RULES + 4 * j + w] = x;
            }
        }
    }

    /// Upload scatter variants into the `statics` storage buffer (`terrain-gen.ts:setVariants` parity).
    pub fn set_variants(
        &mut self,
        ctx: &GpuContext,
        variants: &[Option<GpuVariant<'_>>],
        enable_coverage: bool,
    ) {
        let desc_at = self.permutations.len();
        let cover_on = enable_coverage
            && variants
                .iter()
                .any(|ov| ov.as_ref().is_some_and(|v| !v.covers.is_empty()));
        self.cover_on = cover_on;
        self.params[63] = desc_at as u32;
        self.params[85] = if cover_on { 1 } else { 0 };

        struct Plan {
            n: [usize; 3],
            grid: usize,
            bricks: usize,
            reduced: [Option<usize>; 9],
            end: usize,
        }
        let mut at = desc_at + 40 * variants.len().max(1);
        let mut plans: Vec<Option<Plan>> = Vec::with_capacity(variants.len());
        for ov in variants {
            let Some(v) = ov else {
                plans.push(None);
                continue;
            };
            let n = if let Some(vol) = v.volume {
                [
                    ((vol.dims.x + 15) >> 4) as usize,
                    ((vol.dims.y + 15) >> 4) as usize,
                    ((vol.dims.z + 15) >> 4) as usize,
                ]
            } else if let Some(occ) = v.occupied {
                occ.n
            } else {
                [0, 0, 0]
            };
            let grid = at;
            at += n[0] * n[1] * n[2];
            let bricks = at;
            if let Some(vol) = v.volume {
                at += VARIANT_BRICK_WORDS * vol.bricks.len();
            }
            let mut reduced = [None; 9];
            for k in 2u32..=10 {
                if let Some(r) = v.reduced.get(&k) {
                    reduced[(k - 2) as usize] = Some(at);
                    let cell_words = r.cells.len().div_ceil(4);
                    let cov_words = if cover_on { r.cells.len().div_ceil(8) } else { 0 };
                    let ch_words = if r.chance.is_some() {
                        r.cells.len().div_ceil(4)
                    } else {
                        0
                    };
                    at += cell_words + cov_words + ch_words;
                }
            }
            plans.push(Some(Plan {
                n,
                grid,
                bricks,
                reduced,
                end: at,
            }));
        }

        let total_words = align_words_4(at.max(4));
        self.statics_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-statics"),
            size: (total_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut head = vec![0u32; desc_at + 40 * variants.len().max(1)];
        head[..desc_at].copy_from_slice(&self.permutations);

        for (slot, (ov, op)) in variants.iter().zip(plans.iter()).enumerate() {
            let (Some(v), Some(p)) = (ov, op) else {
                continue;
            };
            let mut words = vec![0u32; p.end - p.grid];
            let [nx, ny, _] = p.n;
            let mut o = p.bricks;

            if let Some(vol) = v.volume {
                for (&bk, &m) in &vol.uniform {
                    let idx = bk.bx() as usize + nx * (bk.by() as usize + ny * bk.bz() as usize);
                    words[idx] = 0x8000_0000 | (m as u32);
                }
                for (&bk, b) in &vol.bricks {
                    let idx = bk.bx() as usize + nx * (bk.by() as usize + ny * bk.bz() as usize);
                    words[idx] = o as u32;
                    let dst_word = o - p.grid;
                    let cell_dst: &mut [u8] =
                        bytemuck::cast_slice_mut(&mut words[dst_word..dst_word + 1024]);
                    cell_dst.copy_from_slice(&*b.cells);
                    if let Some(norm_map) = v.normals {
                        if let Some(nbytes) = norm_map.get(&bk.0) {
                            let norm_dst: &mut [u8] = bytemuck::cast_slice_mut(
                                &mut words[dst_word + 1024..dst_word + VARIANT_BRICK_WORDS],
                            );
                            norm_dst.copy_from_slice(nbytes);
                        }
                    }
                    o += VARIANT_BRICK_WORDS;
                }
                if let Some(occ) = v.occupied {
                    for (i, &flag) in occ.a.iter().enumerate() {
                        if flag != 0 && words[i] == 0 {
                            words[i] = 0x8000_0000;
                        }
                    }
                }
            } else if let Some(occ) = v.occupied {
                for (i, &flag) in occ.a.iter().enumerate() {
                    if flag != 0 {
                        words[i] = 0x8000_0000;
                    }
                }
            }

            let d = desc_at + 40 * slot;
            if let Some(vol) = v.volume {
                head[d] = vol.dims.x as u32;
                head[d + 1] = vol.dims.y as u32;
                head[d + 2] = vol.dims.z as u32;
                head[d + 3] = p.grid as u32;
            } else if let Some(full) = v.full_dims {
                head[d] = full[0] as u32;
                head[d + 1] = full[1] as u32;
                head[d + 2] = full[2] as u32;
                head[d + 3] = p.grid as u32;
            }

            for k in 2u32..=10 {
                let Some(r) = v.reduced.get(&k) else {
                    continue;
                };
                let Some(w) = p.reduced[(k - 2) as usize] else {
                    continue;
                };
                let rel = w - p.grid;
                let cell_words = r.cells.len().div_ceil(4);
                let cell_dst: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut words[rel..rel + cell_words]);
                cell_dst[..r.cells.len()].copy_from_slice(&r.cells);
                let mut cur = rel + cell_words;
                if cover_on {
                    let cov_words = r.cells.len().div_ceil(8);
                    if let Some(cov) = v.covers.get(&k) {
                        let cov_dst: &mut [u8] =
                            bytemuck::cast_slice_mut(&mut words[cur..cur + cov_words]);
                        cov_dst[..cov.len()].copy_from_slice(cov);
                    }
                    cur += cov_words;
                }
                if let Some(ref ch) = r.chance {
                    let ch_words = r.cells.len().div_ceil(4);
                    let ch_dst: &mut [u8] =
                        bytemuck::cast_slice_mut(&mut words[cur..cur + ch_words]);
                    ch_dst[..ch.len()].copy_from_slice(ch);
                }
                let at_d = d + 4 + 4 * (k - 2) as usize;
                head[at_d] = r.dims[0] as u32;
                head[at_d + 1] = r.dims[1] as u32;
                head[at_d + 2] = r.dims[2] as u32;
                head[at_d + 3] = if r.chance.is_some() {
                    (w as u32) | 0x8000_0000
                } else {
                    w as u32
                };
            }

            if !words.is_empty() {
                ctx.queue.write_buffer(
                    &self.statics_buf,
                    (p.grid * 4) as u64,
                    bytemuck::cast_slice(&words),
                );
            }
        }
        ctx.queue
            .write_buffer(&self.statics_buf, 0, bytemuck::cast_slice(&head));
        self.statics_cap_words = total_words;
        self.paged_initialized = false;
        self.free_ranges.clear();
        self.far_descs.clear();
        self.near_allocs.clear();
        self.near_sending.clear();
    }

    /// Maximum byte size allowed for `statics_buf` on this GPU adapter.
    #[inline]
    pub fn statics_max_bytes(&self) -> usize {
        self.statics_max_words * 4
    }

    /// Total bytes currently occupied by paged-in near (`k = 0..=3`) variants in `statics_buf`.
    pub fn paged_near_bytes(&self) -> usize {
        self.near_allocs
            .values()
            .map(|&(a, b)| (b - a) * 4)
            .sum::<usize>()
            + self.near_sending.iter().map(|s| s.near.words.len() * 4).sum::<usize>()
    }

    #[inline]
    pub fn is_near_paged(&self, slot: u32) -> bool {
        self.near_allocs.contains_key(&slot)
    }

    /// Whether another batch can be sent now (`GEN_IN_FLIGHT`).
    #[inline]
    pub fn can_submit(&self) -> bool {
        self.pending_async.len() < GEN_IN_FLIGHT
    }

    /// Exact number of `u32` words needed to page in a variant's near data (`k = 0..=3`).
    pub fn near_words_needed(
        volume: &SparseVolume,
        reduced_near: &FxHashMap<u32, &VariantCells>,
    ) -> usize {
        let nx = ((volume.dims.x + 15) >> 4) as usize;
        let ny = ((volume.dims.y + 15) >> 4) as usize;
        let nz = ((volume.dims.z + 15) >> 4) as usize;
        let mut w = nx * ny * nz + VARIANT_BRICK_WORDS * volume.bricks.len();
        for k in [2u32, 3u32] {
            if let Some(r) = reduced_near.get(&k) {
                w += r.cells.len().div_ceil(4);
                if r.chance.is_some() {
                    w += r.cells.len().div_ceil(4);
                }
            }
        }
        align_words_4(w.max(4))
    }

    /// Initialize persistent paged `statics_buf` (Phase 41.6): `permutations` + fixed descriptor
    /// table (`max_slots` × 40 words) + a coalescing word free-list for far and near variant data.
    pub fn init_paged_statics(&mut self, ctx: &GpuContext, max_slots: usize, init_bytes: usize) {
        let desc_at = self.permutations.len();
        let max_slots = max_slots.max(64);
        let alloc_start = align_words_4(desc_at + 40 * max_slots);
        let init_words = align_words_4((init_bytes / 4).max(alloc_start + 65_536))
            .min(self.statics_max_words);
        let cap_words = init_words.max(alloc_start + 4096);

        self.cover_on = false;
        self.params[63] = desc_at as u32;
        self.params[85] = 0;

        self.statics_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-statics-paged"),
            size: (cap_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut head = vec![0u32; alloc_start];
        head[..desc_at].copy_from_slice(&self.permutations);
        ctx.queue
            .write_buffer(&self.statics_buf, 0, bytemuck::cast_slice(&head));

        self.statics_cap_words = cap_words;
        self.paged_initialized = true;
        self.paged_max_slots = max_slots;
        self.free_ranges.clear();
        self.free_ranges.push((alloc_start, cap_words));
        self.far_descs.clear();
        self.near_allocs.clear();
        self.near_sending.clear();
    }

    fn alloc_statics_words(
        &mut self,
        ctx: &GpuContext,
        need: usize,
        allow_grow: bool,
    ) -> Option<usize> {
        let need = align_words_4(need.max(4));
        if let Some(idx) = self.free_ranges.iter().position(|&(a, b)| b - a >= need) {
            let start = self.free_ranges[idx].0;
            self.free_ranges[idx].0 += need;
            if self.free_ranges[idx].0 == self.free_ranges[idx].1 {
                self.free_ranges.remove(idx);
            }
            return Some(start);
        }
        if !allow_grow {
            return None;
        }
        let old_words = self.statics_cap_words;
        let tail_free = self
            .free_ranges
            .last()
            .filter(|&&(_, b)| b == old_words)
            .map_or(0, |&(a, b)| b - a);
        let extra = need.saturating_sub(tail_free);
        let grow_by = extra.max(old_words / 2).max(4 * 1024 * 1024); // >= 16 MB step
        let new_words = align_words_4(old_words + grow_by).min(self.statics_max_words);
        if new_words < old_words + extra {
            return None;
        }
        let grown = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-statics-paged"),
            size: (new_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain-gen-statics-grow"),
            });
        enc.copy_buffer_to_buffer(
            &self.statics_buf,
            0,
            &grown,
            0,
            (old_words * 4) as u64,
        );
        ctx.queue.submit(Some(enc.finish()));
        self.statics_buf = grown;
        self.statics_cap_words = new_words;
        if let Some(last) = self.free_ranges.last_mut() {
            if last.1 == old_words {
                last.1 = new_words;
            } else {
                self.free_ranges.push((old_words, new_words));
            }
        } else {
            self.free_ranges.push((old_words, new_words));
        }
        self.alloc_statics_words(ctx, need, false)
    }

    fn free_statics_words(&mut self, range: (usize, usize)) {
        let mut idx = 0usize;
        while idx < self.free_ranges.len() && self.free_ranges[idx].0 < range.0 {
            idx += 1;
        }
        self.free_ranges.insert(idx, range);
        if idx + 1 < self.free_ranges.len()
            && self.free_ranges[idx].1 == self.free_ranges[idx + 1].0
        {
            self.free_ranges[idx].1 = self.free_ranges[idx + 1].1;
            self.free_ranges.remove(idx + 1);
        }
        if idx > 0 && self.free_ranges[idx - 1].1 == self.free_ranges[idx].0 {
            self.free_ranges[idx - 1].1 = self.free_ranges[idx].1;
            self.free_ranges.remove(idx);
        }
    }

    /// Incrementally register a new scatter variant's far data (`occupied` brick grid + `k = 4..=10`)
    /// into the persistent paged `statics_buf` without touching any other variant.
    pub fn register_far_variant(
        &mut self,
        ctx: &GpuContext,
        slot: u32,
        full_dims: Option<[i32; 3]>,
        occupied: Option<&VariantGrid>,
        reduced_far: &FxHashMap<u32, std::sync::Arc<VariantCells>>,
    ) -> bool {
        if !self.paged_initialized {
            self.init_paged_statics(ctx, self.variants_most, 32 * 1024 * 1024);
        }
        if (slot as usize) >= self.paged_max_slots {
            return false;
        }
        let occ_words = occupied.map_or(0, |g| g.n[0] * g.n[1] * g.n[2]);
        let mut need = occ_words;
        for k in 4u32..=10 {
            if let Some(r) = reduced_far.get(&k) {
                need += r.cells.len().div_ceil(4);
                if r.chance.is_some() {
                    need += r.cells.len().div_ceil(4);
                }
            }
        }
        let alloc_words = align_words_4(need.max(4));
        let Some(base) = self.alloc_statics_words(ctx, alloc_words, true) else {
            return false;
        };

        let mut words = vec![0u32; alloc_words];
        if let Some(occ) = occupied {
            for (i, &flag) in occ.a.iter().enumerate() {
                if flag != 0 {
                    words[i] = 0x8000_0000;
                }
            }
        }

        let mut desc = [0u32; 40];
        if let Some(fd) = full_dims {
            desc[0] = fd[0] as u32;
            desc[1] = fd[1] as u32;
            desc[2] = fd[2] as u32;
            desc[3] = base as u32;
        }
        self.far_descs.insert(slot, [desc[0], desc[1], desc[2], desc[3]]);

        let mut cur = occ_words;
        for k in 4u32..=10 {
            let Some(r) = reduced_far.get(&k) else {
                continue;
            };
            let w_abs = base + cur;
            let cell_words = r.cells.len().div_ceil(4);
            let cell_dst: &mut [u8] =
                bytemuck::cast_slice_mut(&mut words[cur..cur + cell_words]);
            cell_dst[..r.cells.len()].copy_from_slice(&r.cells);
            cur += cell_words;
            if let Some(ref ch) = r.chance {
                let ch_words = r.cells.len().div_ceil(4);
                let ch_dst: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut words[cur..cur + ch_words]);
                ch_dst[..ch.len()].copy_from_slice(ch);
                cur += ch_words;
            }
            let at_d = 4 + 4 * (k - 2) as usize;
            desc[at_d] = r.dims[0] as u32;
            desc[at_d + 1] = r.dims[1] as u32;
            desc[at_d + 2] = r.dims[2] as u32;
            desc[at_d + 3] = if r.chance.is_some() {
                (w_abs as u32) | 0x8000_0000
            } else {
                w_abs as u32
            };
        }

        let desc_at = self.permutations.len();
        ctx.queue.write_buffer(
            &self.statics_buf,
            (base * 4) as u64,
            bytemuck::cast_slice(&words),
        );
        ctx.queue.write_buffer(
            &self.statics_buf,
            ((desc_at + 40 * slot as usize) * 4) as u64,
            bytemuck::cast_slice(&desc),
        );
        true
    }

    /// Page in ONE variant's near data at once (`k = 0..=1` full 1 cm `SparseVolume` + brick normals + `k = 2..=3` reduced grids,
    /// `terrain-gen.ts:pageIn`): the warm-up's. Returns `false` if free space is insufficient (caller should evict an unpinned LRU slot).
    #[allow(clippy::too_many_arguments)]
    pub fn page_in_near(
        &mut self,
        ctx: &GpuContext,
        slot: u32,
        volume: &SparseVolume,
        normals: Option<&FxHashMap<u32, [u8; 1024]>>,
        occupied: Option<&VariantGrid>,
        reduced_near: &FxHashMap<u32, &VariantCells>,
        allow_grow: bool,
    ) -> bool {
        if self.near_allocs.contains_key(&slot) {
            return true;
        }
        let words = near_words(volume, normals, occupied, reduced_near);
        if self.begin_near(ctx, slot, words, allow_grow).is_err() {
            return false;
        }
        self.pump_near(ctx, usize::MAX);
        true
    }

    /// Whether a variant's near data is being sent (`begin_near`).
    pub fn is_near_sending(&self, slot: u32) -> bool {
        self.near_sending.iter().any(|s| s.slot == slot)
    }

    /// A variant's near data given its place and sent from here on by `pump_near`, a few megabytes a frame; given back when no room is
    /// found (`allow_grow` false) or the variant is past the table.
    pub fn begin_near(&mut self, ctx: &GpuContext, slot: u32, mut near: NearWords, allow_grow: bool) -> Result<(), NearWords> {
        if !self.paged_initialized || (slot as usize) >= self.paged_max_slots || self.near_allocs.contains_key(&slot) {
            return Err(near);
        }
        let need = near.words.len();
        let Some(at) = self.alloc_statics_words(ctx, need, allow_grow) else {
            return Err(near);
        };
        // (its offsets from its own start, now from the buffer's: the bricks of its grid, its two reduced levels)
        let base = at as u32;
        for w in &mut near.words[..near.grid] {
            if *w != 0 && *w & 0x8000_0000 == 0 {
                *w += base;
            }
        }
        near.desc[3] = base;
        for k in [2usize, 3] {
            let d = 4 + 4 * (k - 2) + 3;
            if near.desc[d - 3] != 0 {
                let w = near.desc[d];
                near.desc[d] = (w & 0x8000_0000) | ((w & 0x7fff_ffff) + base);
            }
        }
        self.near_sending.push(NearSending { slot, at, sent: 0, near });
        Ok(())
    }

    /// The variants begun sent for `bytes` at most: the generator reads one only once it is whole.
    pub fn pump_near(&mut self, ctx: &GpuContext, bytes: usize) {
        let mut left = bytes / 4;
        while left > 0 && !self.near_sending.is_empty() {
            let s = &mut self.near_sending[0];
            let n = (s.near.words.len() - s.sent).min(left);
            ctx.queue.write_buffer(
                &self.statics_buf,
                ((s.at + s.sent) * 4) as u64,
                bytemuck::cast_slice(&s.near.words[s.sent..s.sent + n]),
            );
            s.sent += n;
            left -= n;
            if s.sent == s.near.words.len() {
                let s = self.near_sending.remove(0);
                let desc_at = self.permutations.len();
                ctx.queue.write_buffer(
                    &self.statics_buf,
                    ((desc_at + 40 * s.slot as usize) * 4) as u64,
                    bytemuck::cast_slice(&s.near.desc),
                );
                self.near_allocs.insert(s.slot, (s.at, s.at + s.near.words.len()));
            }
        }
    }

    /// Release one variant's near allocation back into `statics_buf` free-list and restore its
    /// far descriptor (`terrain-gen.ts:pageOut`). Caller must ensure no async dispatch reading
    /// `slot` is currently in flight.
    pub fn page_out_near(&mut self, ctx: &GpuContext, slot: u32) {
        let Some(range) = self.near_allocs.remove(&slot) else {
            return;
        };
        let mut desc = [0u32; 12];
        if let Some(&far) = self.far_descs.get(&slot) {
            desc[..4].copy_from_slice(&far);
        }
        let desc_at = self.permutations.len();
        ctx.queue.write_buffer(
            &self.statics_buf,
            ((desc_at + 40 * slot as usize) * 4) as u64,
            bytemuck::cast_slice(&desc),
        );
        self.free_statics_words(range);
    }

    /// The map's heights and the zones' bytes the program reads: the scene's, or its given relief's tiles.
    fn map_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        self.tiles.as_ref().map_or((&self.heights_buf, &self.zones_buf), |t| (&t.heights_buf, &t.zones_buf))
    }

    /// The tiles of a given relief a batch reads, sent and told at the end of its words.
    fn put_tiles(&mut self, ctx: &GpuContext, nodes: &[[i32; 4]], batch: &mut Vec<u32>) -> Result<(), RenderError> {
        if let Some(t) = &mut self.tiles {
            self.params[HEAD_OFF + 6] = t.put(&ctx.device, &ctx.queue, nodes, batch)?;
        }
        Ok(())
    }

    /// Whether what a node reads of a given relief is made; asked of the background threads else.
    pub fn tiles_ready(&self, node: [i32; 4]) -> bool {
        self.tiles.as_ref().is_none_or(|t| t.ready(node))
    }

    /// Whether the finest tiles of a given relief are made over a box of voxel columns (`CardTiles::ready_over`).
    pub fn fine_ready(&self, lo: [f64; 2], hi: [f64; 2], ahead: f64) -> bool {
        self.tiles.as_ref().is_none_or(|t| t.ready_over(lo, hi, ahead))
    }

    /// What those nodes read of a given relief made now, on every thread.
    pub fn make_tiles(&self, nodes: impl Iterator<Item = [i32; 4]>) {
        if let Some(t) = &self.tiles {
            t.make(nodes);
        }
    }

    /// The tiles of a given relief sent to the card so far.
    pub fn tiles_sent(&self) -> usize {
        self.tiles.as_ref().map_or(0, |t| t.sent)
    }

    fn ensure_buffers(&mut self, ctx: &GpuContext, m: usize) {
        if self.out_capacity_nodes >= m && self.out_buf.is_some() {
            return;
        }
        let cap = m.max(64).next_power_of_two().min(self.batch_limit.max(m));
        self.out_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-out"),
            size: (cap * REC_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        self.corners_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-corners"),
            size: if self.caves {
                (cap * 1728 * 16) as u64
            } else {
                16
            },
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
        self.read_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-gen-readback"),
            size: (cap * REC_BYTES) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.out_capacity_nodes = cap;
    }

    /// Generate a batch of brick-tree nodes `[k, bx, by, bz]` on the GPU and read them back.
    pub fn generate_nodes(
        &mut self,
        ctx: &GpuContext,
        nodes: &[[i32; 4]],
        instances: Option<&[&[GpuNodeInstance]]>,
        carves: Option<&[Option<GpuNodeCarve<'_>>]>,
        outside: bool,
        craters: Option<(&[Option<GpuNodeCraters>], &Craters)>,
    ) -> Result<GpuGeneratedNodes, RenderError> {
        let t0 = std::time::Instant::now();
        let n = nodes.len();
        self.params[58] = if outside { 1 } else { 0 };

        let mut structure = vec![0i32; n];
        let mut summary = vec![0u32; n * 3];
        let mut slot = vec![-1i32; n];
        let mut cells_out = Vec::new();
        let mut normals_out = Vec::new();
        let mut packed_out = Vec::new();
        let mut cover_out = if self.cover_on { Some(Vec::new()) } else { None };
        let mut dense_count = 0i32;

        let mut at = 0usize;
        while at < n {
            let m = self.batch_limit.min(n - at);
            let (mut batch_words, offsets) =
                self.build_batch(nodes, at, m, instances, carves, craters);
            self.put_tiles(ctx, &nodes[at..at + m], &mut batch_words)?;

            self.params[26] = m as u32;
            self.params[60] = offsets[0];
            self.params[61] = offsets[1];
            self.params[62] = offsets[2];
            self.params[75] = offsets[3];
            self.params[59] = offsets[4];
            if self.has_inclusions {
                self.params[RELIEF_BASE_WORDS + 1] = offsets[5];
            }

            self.ensure_buffers(ctx, m);
            let need_bytes = (batch_words.len() * 4).max(16);
            let realloc = match &self.batch_buf {
                Some((_, cap)) => *cap < need_bytes,
                None => true,
            };
            if realloc {
                let alloc_bytes = need_bytes.next_power_of_two().max(4096);
                let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain-gen-batch"),
                    size: alloc_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.batch_buf = Some((buf, alloc_bytes));
            }
            let batch_buf = &self.batch_buf.as_ref().unwrap().0;
            ctx.queue
                .write_buffer(&self.uniform_buf, 0, bytemuck::cast_slice(&self.params));
            ctx.queue
                .write_buffer(batch_buf, 0, bytemuck::cast_slice(&batch_words));

            let out_buf = self.out_buf.as_ref().unwrap();
            let corners_buf = self.corners_buf.as_ref().unwrap();
            let read_buf = self.read_buf.as_ref().unwrap();

            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain-gen-bg"),
                layout: &self.bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: batch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.statics_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: corners_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.map_buffers().1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.map_buffers().0.as_entire_binding(),
                    },
                ],
            });

            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("terrain-gen-enc"),
                });
            let gx = (m as u32).min(65535);
            let gy = (m as u32).div_ceil(65535);
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tree-gen"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, &bg, &[]);
                cp.set_pipeline(&self.corners_pipeline);
                cp.dispatch_workgroups(gx, gy, 1);
                cp.set_pipeline(&self.main_pipeline);
                cp.dispatch_workgroups(gx, gy, 1);
            }
            let copy_bytes = (m * REC_BYTES) as u64;
            enc.copy_buffer_to_buffer(out_buf, 0, read_buf, 0, copy_bytes);
            ctx.queue.submit(Some(enc.finish()));

            let raw = ctx.map_and_read(read_buf, copy_bytes)?;
            let raw_words: &[u32] = bytemuck::cast_slice(&raw);

            for j in 0..m {
                let rec_w = j * REC_WORDS;
                let st = raw_words[rec_w] as i32;
                structure[at + j] = st;
                if st >= 0 {
                    continue;
                }
                let s_off = (at + j) * 3;
                summary[s_off] = raw_words[rec_w + 1];
                summary[s_off + 1] = raw_words[rec_w + 2];
                let pal = raw_words[rec_w + 3];
                summary[s_off + 2] = pal;
                if pal == 0xffff_ffff || pal != (pal & 255).wrapping_mul(0x0101_0101) {
                    slot[at + j] = dense_count;
                    dense_count += 1;
                    let rec_b = j * REC_BYTES;
                    cells_out.extend_from_slice(&raw[rec_b + 16..rec_b + 4112]);
                    normals_out.extend_from_slice(&raw[rec_b + 4112..rec_b + 5136]);
                    normals_out.extend_from_slice(&raw[rec_b + 6160..rec_b + 6672]);
                    packed_out.extend_from_slice(&raw_words[rec_w + 1284..rec_w + 1540]);
                    if let Some(ref mut cov) = cover_out {
                        cov.extend_from_slice(&raw[rec_b + 6672..rec_b + 6928]);
                    }
                }
            }

            at += m;
        }

        Ok(GpuGeneratedNodes {
            structure,
            slot,
            summary,
            cells: cells_out,
            normals: normals_out,
            packed: packed_out,
            cover: cover_out,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Submit one single GPU compute batch (`nodes.len() <= batch_limit`) asynchronously and arm
    /// a non-blocking `map_async` readback without calling `device.poll(Wait)`.
    /// Call [`Self::try_harvest_nodes`] on subsequent frames to retrieve the completed result.
    pub fn submit_nodes(
        &mut self,
        ctx: &GpuContext,
        nodes: &[[i32; 4]],
        instances: Option<&[&[GpuNodeInstance]]>,
        carves: Option<&[Option<GpuNodeCarve<'_>>]>,
        outside: bool,
        craters: Option<(&[Option<GpuNodeCraters>], &Craters)>,
    ) -> Result<(), RenderError> {
        debug_assert!(
            self.can_submit(),
            "submit_nodes called with GEN_IN_FLIGHT batches pending"
        );
        let m = nodes.len();
        if m == 0 {
            return Ok(());
        }
        let m = m.min(self.batch_limit);
        let t0 = Instant::now();
        self.params[58] = if outside { 1 } else { 0 };

        let (mut batch_words, offsets) = self.build_batch(nodes, 0, m, instances, carves, craters);
        self.put_tiles(ctx, &nodes[..m], &mut batch_words)?;
        self.params[26] = m as u32;
        self.params[60] = offsets[0];
        self.params[61] = offsets[1];
        self.params[62] = offsets[2];
        self.params[75] = offsets[3];
        self.params[59] = offsets[4];
        if self.has_inclusions {
            self.params[RELIEF_BASE_WORDS + 1] = offsets[5];
        }

        self.ensure_buffers(ctx, m);
        let need_bytes = (batch_words.len() * 4).max(16);
        let realloc = match &self.batch_buf {
            Some((_, cap)) => *cap < need_bytes,
            None => true,
        };
        if realloc {
            let alloc_bytes = need_bytes.next_power_of_two().max(4096);
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain-gen-batch"),
                size: alloc_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.batch_buf = Some((buf, alloc_bytes));
        }
        let batch_buf = &self.batch_buf.as_ref().unwrap().0;
        ctx.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::cast_slice(&self.params));
        ctx.queue
            .write_buffer(batch_buf, 0, bytemuck::cast_slice(&batch_words));

        let out_buf = self.out_buf.as_ref().unwrap();
        let corners_buf = self.corners_buf.as_ref().unwrap();
        let copy_bytes = (m * REC_BYTES) as u64;
        // (its own readback buffer, given back once read; the others are shared: each submission reads what was written before it)
        let read_buf = match self.read_spare.iter().position(|b| b.size() >= copy_bytes + CLOCK_BYTES) {
            Some(i) => self.read_spare.swap_remove(i),
            None => ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain-gen-readback-async"),
                size: (m.max(256).next_power_of_two() * REC_BYTES) as u64 + CLOCK_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain-gen-bg-async"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: batch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.statics_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: corners_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.map_buffers().1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.map_buffers().0.as_entire_binding(),
                },
            ],
        });

        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain-gen-enc-async"),
            });
        let gx = (m as u32).min(65535);
        let gy = (m as u32).div_ceil(65535);
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tree-gen"),
                timestamp_writes: self.clock.as_ref().map(|(set, ..)| wgpu::ComputePassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            cp.set_bind_group(0, &bg, &[]);
            cp.set_pipeline(&self.corners_pipeline);
            cp.dispatch_workgroups(gx, gy, 1);
            cp.set_pipeline(&self.main_pipeline);
            cp.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(out_buf, 0, &read_buf, 0, copy_bytes);
        if let Some((set, buf, _)) = &self.clock {
            enc.resolve_query_set(set, 0..2, buf, 0);
            enc.copy_buffer_to_buffer(buf, 0, &read_buf, copy_bytes, CLOCK_BYTES);
        }
        ctx.queue.submit(Some(enc.finish()));

        let (tx, rx) = mpsc::channel();
        read_buf
            .slice(0..copy_bytes + CLOCK_BYTES)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.pending_async.push_back(PendingAsyncBatch {
            count: m,
            read_buf,
            copy_bytes,
            started: t0,
            rx,
        });
        Ok(())
    }

    /// Non-blocking poll of the oldest in-flight [`Self::submit_nodes`] batch. Returns `None` while the
    /// GPU is still executing, or `Some(Ok(out))` as soon as its mapped readback is ready.
    pub fn try_harvest_nodes(
        &mut self,
        device: &wgpu::Device,
    ) -> Option<Result<GpuGeneratedNodes, RenderError>> {
        if self.pending_async.is_empty() {
            return None;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let ready = match self.pending_async.front()?.rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(wgpu::BufferAsyncError)),
        }?;
        let pending = self.pending_async.pop_front()?;
        let read_buf = pending.read_buf;
        if let Err(e) = ready {
            read_buf.unmap();
            return Some(Err(RenderError::BufferMap(format!("{e:?}"))));
        }

        if let Some((.., tick)) = &self.clock {
            let mapped = read_buf.slice(pending.copy_bytes..pending.copy_bytes + CLOCK_BYTES).get_mapped_range();
            let t: &[u64] = bytemuck::cast_slice(&mapped);
            self.card_ms = t[1].saturating_sub(t[0]) as f64 * tick * 1e-6;
            self.card_nodes = pending.count;
        }
        let slice = read_buf.slice(0..pending.copy_bytes);
        let mapped = slice.get_mapped_range();
        let raw: &[u8] = &mapped;
        let raw_words: &[u32] = bytemuck::cast_slice(raw);
        let m = pending.count;

        let mut structure = vec![0i32; m];
        let mut summary = vec![0u32; m * 3];
        let mut slot = vec![-1i32; m];
        let mut cells_out = Vec::new();
        let mut normals_out = Vec::new();
        let mut packed_out = Vec::new();
        let mut cover_out = if self.cover_on { Some(Vec::new()) } else { None };
        let mut dense_count = 0i32;

        for j in 0..m {
            let rec_w = j * REC_WORDS;
            let st = raw_words[rec_w] as i32;
            structure[j] = st;
            if st >= 0 {
                continue;
            }
            let s_off = j * 3;
            summary[s_off] = raw_words[rec_w + 1];
            summary[s_off + 1] = raw_words[rec_w + 2];
            let pal = raw_words[rec_w + 3];
            summary[s_off + 2] = pal;
            if pal == 0xffff_ffff || pal != (pal & 255).wrapping_mul(0x0101_0101) {
                slot[j] = dense_count;
                dense_count += 1;
                let rec_b = j * REC_BYTES;
                cells_out.extend_from_slice(&raw[rec_b + 16..rec_b + 4112]);
                normals_out.extend_from_slice(&raw[rec_b + 4112..rec_b + 5136]);
                normals_out.extend_from_slice(&raw[rec_b + 6160..rec_b + 6672]);
                packed_out.extend_from_slice(&raw_words[rec_w + 1284..rec_w + 1540]);
                if let Some(ref mut cov) = cover_out {
                    cov.extend_from_slice(&raw[rec_b + 6672..rec_b + 6928]);
                }
            }
        }
        drop(mapped);
        read_buf.unmap();
        self.read_spare.push(read_buf);

        Some(Ok(GpuGeneratedNodes {
            structure,
            slot,
            summary,
            cells: cells_out,
            normals: normals_out,
            packed: packed_out,
            cover: cover_out,
            ms: pending.started.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Block until any pending async batch finishes (used before scene reset or sync warm-up).
    pub fn cancel_pending_async(&mut self, device: &wgpu::Device) {
        if !self.pending_async.is_empty() {
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            while !self.pending_async.is_empty() && self.try_harvest_nodes(device).is_some() {}
        }
    }

    fn build_batch(
        &mut self,
        nodes: &[[i32; 4]],
        at: usize,
        m: usize,
        instances: Option<&[&[GpuNodeInstance]]>,
        carves: Option<&[Option<GpuNodeCarve<'_>>]>,
        craters: Option<(&[Option<GpuNodeCraters>], &Craters)>,
    ) -> (Vec<u32>, [u32; 6]) {
        let mut ni = 0usize;
        let mut nc = 0usize;
        let mut nl = 0usize;
        let mut crater_map: FxHashMap<usize, usize> = FxHashMap::default();
        let mut crater_order: Vec<usize> = Vec::new();

        for j in 0..m {
            if let Some(insts) = instances {
                ni += insts[at + j].len();
            }
            if let Some(cs) = carves {
                if cs[at + j].is_some() {
                    nc += 1;
                }
            }
            if let Some((node_craters, _)) = craters {
                if let Some(ref cr) = node_craters[at + j] {
                    for &k in &cr.list {
                        nl += 1;
                        if !crater_map.contains_key(&k) {
                            let idx = crater_order.len();
                            crater_map.insert(k, idx);
                            crater_order.push(k);
                        }
                    }
                }
            }
        }

        // Phase 40 inclusions per node
        let mut inc_first = vec![0u32; m];
        let mut inc_count = vec![0u32; m];
        let mut inc_flag = vec![0u32; m];
        self.inc_parts_buf.clear();
        let mut np = 0usize;
        if let Some(ref incs) = self.inclusions_cpu {
            for j in 0..m {
                let [k, bx, by, bz] = nodes[at + j];
                let s = 1i32 << k;
                let x0 = (bx * 16 * s) as f64;
                let y0 = (by * 16 * s) as f64;
                let z0 = (bz * 16 * s) as f64;
                let x1 = x0 + (16 * s) as f64;
                let y1 = y0 + (16 * s) as f64;
                let z1 = z0 + (16 * s) as f64;
                if s > incs.most {
                    inc_flag[j] = touch_mask(
                        incs,
                        &self.zones_cpu,
                        &mut self.inc_cache,
                        x0,
                        y0,
                        z0,
                        x1,
                        y1,
                        z1,
                    );
                    continue;
                }
                let sf = s as f64;
                let c = parts_in(
                    incs,
                    &self.zones_cpu,
                    &mut self.inc_cache,
                    s,
                    x0 - sf,
                    y0 - sf,
                    z0 - sf,
                    x1 + sf,
                    y1 + sf,
                    z1 + sf,
                    &mut self.inc_node_buf,
                    None,
                );
                // Compute touch mask from gathered parts + coarser inclusions
                let mut mask = 0u32;
                for (ji, ci) in incs.list.iter().enumerate() {
                    if s > ci.most {
                        if tp_scene::inclusions::inclusion_touches(
                            incs,
                            &self.zones_cpu,
                            &mut self.inc_cache,
                            ji,
                            x0,
                            y0,
                            z0,
                            x1,
                            y1,
                            z1,
                        ) {
                            mask |= 1u32 << ji;
                        }
                    }
                }
                let (bx0, by0, bz0) = ((2.0 * x0) as i32, (2.0 * y0) as i32, (2.0 * z0) as i32);
                let (bx1, by1, bz1) = ((2.0 * x1) as i32, (2.0 * y1) as i32, (2.0 * z1) as i32);
                for t in 0..c {
                    let o = PART_WORDS * t;
                    let w = self.inc_node_buf[o + 3] as u32;
                    let reach = ((w >> 13) & 8191) as i32;
                    let (px, py, pz) = (
                        self.inc_node_buf[o],
                        self.inc_node_buf[o + 1],
                        self.inc_node_buf[o + 2],
                    );
                    let dx = (bx0 - px).max(0).max(px - bx1);
                    let dy = (by0 - py).max(0).max(py - by1);
                    let dz = (bz0 - pz).max(0).max(pz - bz1);
                    if (dx as i64) * (dx as i64)
                        + (dy as i64) * (dy as i64)
                        + (dz as i64) * (dz as i64)
                        < (reach as i64) * (reach as i64)
                    {
                        mask |= 1u32 << ((w >> 26) & 7);
                    }
                }
                inc_flag[j] = mask;
                if c == 0 {
                    continue;
                }
                inc_first[j] = np as u32;
                inc_count[j] = c as u32;
                self.inc_parts_buf
                    .extend_from_slice(&self.inc_node_buf[..PART_WORDS * c]);
                np += c;
            }
        }

        let crater_words = CRATER_HEAD + 256;
        let info_off = 4 * m;
        let inst_off = info_off + 8 * m;
        let carve_off = inst_off + 16 * ni;
        let crater_off = carve_off + 512 * nc;
        let crater_rec = crater_off + nl;
        let inc_off = crater_rec + crater_words * crater_order.len();
        let total = (inc_off + PART_WORDS * np).max(4);
        let mut data = vec![0u32; total];

        // Pack crater records
        if let Some((_, table)) = craters {
            for (r, &k) in crater_order.iter().enumerate() {
                let c = table.list[k].center();
                let o = crater_rec + crater_words * r;
                data[o] = c[0] as u32;
                data[o + 1] = c[1] as u32;
                data[o + 2] = c[2] as u32;
                data[o + 3] = table.floor_y as u32;
                data[o + 4] = table.most[k] as u32;
                data[o + 5] = table.outer[k] as u32;
                if let Some(ref form) = table.forms[k] {
                    for (fi, &fv) in form.iter().enumerate() {
                        data[o + 6 + fi] = fv as u32;
                    }
                }
                for (mi, &rv) in table.reach[k].iter().enumerate() {
                    data[o + CRATER_HEAD + mi] = rv as u32;
                }
            }
        }

        // Pack nodes + info + instances + carves + crater lists
        let mut q = 0usize;
        let mut c_idx = 0usize;
        let mut l = 0usize;
        for j in 0..m {
            let nd = nodes[at + j];
            data[4 * j] = nd[0] as u32;
            data[4 * j + 1] = nd[1] as u32;
            data[4 * j + 2] = nd[2] as u32;
            data[4 * j + 3] = nd[3] as u32;

            let list = instances.map_or(&[][..], |ins| ins[at + j]);
            let carve = carves.and_then(|cs| cs[at + j].as_ref());
            let cr = craters.and_then(|(nc_slice, _)| nc_slice[at + j].as_ref());
            let across: &[usize] = cr.map_or(&[][..], |c| c.list.as_slice());

            let flags = (if carve.is_some_and(|cv| cv.force) { 1u32 } else { 0 })
                | (if cr.is_some_and(|c| c.inside) { 2u32 } else { 0 })
                | (inc_flag[j] << 8);
            let io = info_off + 8 * j;
            data[io] = q as u32;
            data[io + 1] = list.len() as u32;
            data[io + 2] = if carve.is_some() { c_idx as u32 } else { 0xffff_ffff };
            data[io + 3] = flags;
            data[io + 4] = l as u32;
            data[io + 5] = across.len() as u32;
            data[io + 6] = inc_first[j];
            data[io + 7] = inc_count[j];

            for &k in across {
                data[crater_off + l] = crater_map[&k] as u32;
                l += 1;
            }
            for inst in list {
                let o = inst_off + 16 * q;
                q += 1;
                let px = inst.position[0].floor() as i32;
                let py = inst.position[1].floor() as i32;
                let pz = inst.position[2].floor() as i32;
                data[o] = px as u32;
                data[o + 1] = py as u32;
                data[o + 2] = pz as u32;
                data[o + 3] = ((inst.position[0] - px as f64) as f32).to_bits();
                data[o + 4] = ((inst.position[1] - py as f64) as f32).to_bits();
                data[o + 5] = ((inst.position[2] - pz as f64) as f32).to_bits();
                data[o + 6] = (inst.cos as f32).to_bits();
                data[o + 7] = (inst.sin as f32).to_bits();
                data[o + 8] = ((inst.lo[0] - px as f64) as f32).to_bits();
                data[o + 9] = ((inst.lo[1] - py as f64) as f32).to_bits();
                data[o + 10] = ((inst.lo[2] - pz as f64) as f32).to_bits();
                data[o + 11] = ((inst.hi[0] - px as f64) as f32).to_bits();
                data[o + 12] = ((inst.hi[1] - py as f64) as f32).to_bits();
                data[o + 13] = ((inst.hi[2] - pz as f64) as f32).to_bits();
                data[o + 14] = inst.slot;
                // (its threshold's byte, then its lean's two counts, 12 bits each)
                let threshold = instance_threshold(inst.rule_index, inst.col_x, inst.col_z, inst.inst_index) as u32;
                let [lx, lz] = inst.lean.map(|v| v as i32 as u32 & 0xfff);
                data[o + 15] = threshold | lx << 8 | lz << 20;
            }
            if let Some(cv) = carve {
                let base = carve_off + 512 * c_idx;
                for k in 0..256 {
                    data[base + 2 * k] = cv.lo[k] as u32;
                    data[base + 2 * k + 1] = cv.hi[k] as u32;
                }
                c_idx += 1;
            }
        }
        if np > 0 {
            for (idx, &v) in self.inc_parts_buf.iter().enumerate() {
                data[inc_off + idx] = v as u32;
            }
        }

        (
            data,
            [
                info_off as u32,
                inst_off as u32,
                carve_off as u32,
                crater_off as u32,
                crater_rec as u32,
                inc_off as u32,
            ],
        )
    }
}

/// Helper to pack a `tp_scene::Carve` box into a [`GpuNodeCarve`] if needed.
pub fn carve_dummy_unused(_: &Carve) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scale in three parts for `farTimes`: the first two of 11 significant bits at most, their sum the scale to 46 bits.
    #[test]
    fn far_scales_split_exactly() {
        for s in [1.0 / 48.0, 0.6f64.cos() / 22_000.0, -(0.6f64.sin()) / 90.0, 2.1 / 800.0, 1.0 / 2400.0, 2.1f64.powi(9) / 1600.0] {
            let [a, b, c] = super::far_scale(s);
            for v in [a, b] {
                assert_eq!(v.to_bits() & 0x1fff, 0, "{s}: {v} has more than 11 bits");
            }
            assert!((a as f64 + b as f64 + c as f64 - s).abs() <= s.abs() * 2f64.powi(-45), "{s}");
        }
    }

    /// The generator's text stands with any of its blocks left out, and nothing of them is left then.
    #[test]
    fn the_generator_stands_without_its_blocks() {
        let shaders = ShaderLibrary::new(ShaderLibrary::default_dir());
        for name in ["terrain_gen", "terrain_gen_inclusions"] {
            let code = shaders.read_source(name).unwrap();
            let marks: Vec<&str> = code.lines().filter(|l| l.contains("//#")).collect();
            assert!(marks.len() > 10 && marks.chunks(2).all(|m| ["//#if cracked", "//#if one", "//#if several"].contains(&m[0]) && m[1] == "//#end"), "{marks:?}");
            for cracked in [false, true] {
                for (one, several) in [(false, false), (true, false), (false, true)] {
                    let left = without_blocks(&code, |b| match b {
                        "cracked" => cracked,
                        "one" => one,
                        _ => several,
                    });
                    ShaderLibrary::validate_wgsl(name, &left).unwrap_or_else(|e| panic!("{name}, cracked {cracked}, one {one}, several {several}: {e}"));
                    assert_eq!((left.contains("fn dspSlab("), left.contains("dspAside(w.b")), (cracked, several));
                }
            }
        }
    }

    /// A scene without a given relief pays nothing for its tiles: no function of theirs is left in its program, nor any variable.
    #[test]
    fn a_scene_without_tiles_has_nothing_of_them() {
        let shaders = ShaderLibrary::new(ShaderLibrary::default_dir());
        for name in ["terrain_gen", "terrain_gen_inclusions"] {
            let code = without_blocks(&shaders.read_source(name).unwrap(), |_| true);
            let left = |tiled: bool| -> Vec<String> {
                let m = prune::pruned(name, &prune::settle(&code, &[("TILED", tiled.to_string())])).unwrap();
                let named = m.functions.iter().filter_map(|(_, f)| f.name.clone()).chain(m.global_variables.iter().filter_map(|(_, v)| v.name.clone()));
                named.filter(|n| n.starts_with("tile")).collect()
            };
            assert_eq!(left(false), Vec::<String>::new(), "{name}");
            assert!(left(true).len() > 10, "{name}: {:?}", left(true));
        }
    }

    fn test_crown() -> tp_scene::scatter::CanopyRule {
        tp_scene::scatter::CanopyRule {
            rule_index: 7, cover: 0.2, base: [0., 1.], sink: 0., crown: [200., 400.], width: 250.,
            zone: Some(3), outside: None, density: None, entry: 45, carpet: 4, on: Vec::new(), slope: [0., 90.],
            max_dim: 400, in_water: false,
        }
    }

    #[test]
    fn hybrid_packaged_default_yields_to_an_explicit_choice() {
        assert!(!hybrid_enabled(None, None));
        assert!(hybrid_enabled(None, Some("1")));
        assert!(!hybrid_enabled(Some("0"), Some("1")));
        assert!(hybrid_enabled(Some("1"), Some("0")));
        assert!(hybrid_enabled(Some(""), Some("1")));
        assert!(!hybrid_enabled(Some("other"), None));
    }

    #[test]
    fn distance_mask_handles_full_palettes_and_scene_changes() {
        let mut d = CanopyDiagnostic::default();
        let mut free = vec![240, 241, 242].into_iter();
        d.reset(&mut free, false);
        assert!(d.tags.is_none());
        assert_eq!(free.len(), 3);
        d.reset(&mut free, true);
        let mut r = test_crown();
        assert_eq!(d.entries(&r, 256.), [240, 241]);
        for n in 0..=1 {
            let mut last = vec![254; n].into_iter();
            d.reset(&mut last, true);
            assert!(d.tags.is_none());
            assert_eq!(last.len(), n);
            assert_eq!(d.other, [0; 8]);
            r = test_crown();
            assert_eq!(d.entries(&r, 256.), [45, 4]);
            r.zone = Some(8);
            d.entries(&r, 256.);
            assert_eq!(d.other, [0; 8], "tall profiles in both zones count");
            assert_eq!(d.selected[0], 1 << 4);
            assert_eq!(d.selected[1], 1 << 13);
            r.crown = [10., 50.];
            r.entry = 255;
            d.entries(&r, 256.);
            assert_eq!(d.other[0], 1 << 4, "shared footprint");
            assert_eq!(d.other[7], 1 << 31);
            assert_eq!(d.other[1], 0);
        }
        d.zone = Some(9);
        d.reset(&mut free, true);
        d.entries(&test_crown(), 256.);
        assert_eq!(d.selected, [0; 8]);
        d.reset(&mut free, false);
        assert_eq!(d.other, [0; 8]);
    }

    #[test]
    fn overflow_reserves_silhouettes_and_ground_per_zone() {
        let mut rules = Vec::new();
        for i in 0..240 {
            let mut r = test_crown();
            r.rule_index = i;
            r.zone = Some(if i % 120 < 108 { 0 } else { i % 120 - 107 });
            if i < 120 {
                r.cover = 2.0;
                r.crown = [1., 8.];
            }
            rules.push(r);
        }
        let order = canopy_order(&rules, 256.);
        let kept = &order[..CANOPY_RULES];
        assert_eq!(kept.iter().filter(|r| r.rule_index >= 120).count(), CANOPY_RULES * 3 / 4);
        for zone in 0..=12 {
            for tall in [false, true] {
                assert!(kept.iter().any(|r| r.zone == Some(zone) && (r.rule_index >= 120) == tall));
            }
        }
        assert_eq!(canopy_dimension(&rules[0], 256.), 64.);
        assert_eq!(canopy_dimension(&rules[120], 256.), 400.);
        for subset in [&rules[..120], &rules[120..]] {
            let ranked = canopy_order(subset, 256.);
            assert_eq!(ranked.len(), 120);
            assert_eq!(ranked.iter().map(|r| r.rule_index).collect::<rustc_hash::FxHashSet<_>>().len(), 120);
        }
        assert_eq!(canopy_order(&rules[119..121], 256.)[0].rule_index, 119);
    }

    #[test]
    fn projected_crowns_preserve_rare_zones_and_optical_depth() {
        let rules: Vec<_> = (0..256).map(|i| {
            let mut r = test_crown();
            r.rule_index = i;
            r.zone = Some(i % 64);
            r.cover = 0.025;
            if i >= 192 { r.cover = 1.0; r.crown = [2., 12.]; }
            r
        }).collect();
        let (p, links) = projected_crowns(&rules, 256.);
        assert_eq!(links.len(), 128);
        for z in 0..64 {
            let c = p[..CANOPY_RULES].iter().find(|r| r.zone == Some(z) && r.crown[1] > 192.).unwrap();
            assert!((c.cover - 0.075).abs() < 1e-12);
            assert!(links.iter().filter(|l| l.1 == c.rule_index).count() == 2);
        }
        let mut restricted = rules;
        restricted[0].slope = [10., 35.];
        restricted[64].on = vec![19];
        let (p, _) = projected_crowns(&restricted, 256.);
        assert_eq!(p.iter().filter(|r| r.zone == Some(0) && r.crown[1] > 192.).count(), 3);
    }

    #[test]
    fn canopy_report_includes_overflow_and_the_source_index() {
        let c = test_crown();
        let report = canopy_report(&[&c; CANOPY_RULES + 1]);
        assert_eq!(report.lines().count(), CANOPY_RULES + 2);
        assert!(report.starts_with(&format!("canopy total={} kept={CANOPY_RULES} limit={CANOPY_RULES}", CANOPY_RULES + 1)));
        assert!(report.contains("canopy rule=7 rank=0 kept=1 zone=3 outside=-1 entry=45 palette=4 "));
        assert!(report.contains(&format!("canopy rule=7 rank={CANOPY_RULES} kept=0 ")));
    }

    #[test]
    fn distant_stands_reach_the_ground_without_raising_their_tops() {
        for shader in [include_str!("../../../shaders/terrain_gen.wgsl"), include_str!("../../../shaders/terrain_gen_inclusions.wgsl")] {
            assert!(shader.contains("let over = canopyOverlap(hv, lo, hi, c0, s);"));
            let body = shader.split_once("fn canopyOverlap(").unwrap().1.split_once('{').unwrap().1.split_once('}').unwrap().0;
            let fills = |cell: i32| {
                let code = format!(
                    "const hv = 234f; const lo = 675f; const hi = 951f; const c0 = {cell}f; const s = 256f; {}",
                    body.replace("return ", "const result: f32 = ")
                );
                let module = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                let init = module.constants.iter().find(|(_, c)| c.name.as_deref() == Some("result")).unwrap().1.init;
                let naga::Expression::Literal(naga::Literal::F32(value)) = module.global_expressions[init] else {
                    panic!("expected a constant scalar");
                };
                value > 128.0
            };
            assert_eq!([0, 256, 512, 768, 1024].map(fills), [false, true, true, true, false]);
        }
    }

    #[test]
    fn relief_uniform_offsets_match_wgsl_naga_reflection() {
        let dir = ShaderLibrary::default_dir();
        for (name, expected_words, has_inc) in [
            ("terrain_gen", RELIEF_BASE_WORDS, false),
            ("terrain_gen_inclusions", RELIEF_INC_WORDS, true),
        ] {
            let path = dir.join(format!("{name}.wgsl"));
            if !path.is_file() {
                continue;
            }
            let code = std::fs::read_to_string(&path).expect("read shader");
            let module = ShaderLibrary::validate_wgsl(name, &code).expect("validate shader");
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some("Relief"))
                .expect("Relief struct");
            let naga::TypeInner::Struct { ref members, span } = ty.inner else {
                panic!("Relief must be struct");
            };
            assert_eq!(span as usize, expected_words * 4, "{name}: Relief byte span mismatch");
            let off = |field: &str| -> usize {
                members
                    .iter()
                    .find(|m| m.name.as_deref() == Some(field))
                    .unwrap_or_else(|| panic!("{name}: missing field {field}"))
                    .offset as usize
                    / 4
            };
            assert_eq!(off("riverN"), 76);
            assert_eq!(off("river"), 88);
            assert_eq!(off("rules"), 88 + MAX_RIVER_SEGMENTS * RIVER_STRIDE);
            assert_eq!(
                off("zoneHead"),
                88 + MAX_RIVER_SEGMENTS * RIVER_STRIDE + RULE_WORDS * MAX_SURFACE_RULES
            );
            assert_eq!(off("hm"), HEAD_OFF);
            assert_eq!(off("cv"), HEAD_OFF + 8);
            assert_eq!(off("ov"), OV_OFF);
            assert_eq!(off("far"), FAR_OFF);
            assert_eq!(off("canopy"), CANOPY_OFF);
            assert_eq!(off("canopyRule"), CANOPY_OFF + 4);
            assert_eq!(off("dsp"), DSP_OFF);
            assert_eq!(off("dspFrame"), DSP_OFF + 4);
            assert_eq!(off("dspRule"), DSP_OFF + 4 + RECIPE_WORDS * MAX_RECIPES);
            assert_eq!(off("hm3"), HM3_OFF);
            assert_eq!(off("scales"), SCALES_OFF);
            assert_eq!(off("turn"), TURN_OFF);
            assert_eq!(off("dips"), DIPS_OFF);
            // (what is told in the text is read where it is written)
            for (name, at) in LEFT_OFF.into_iter().chain(LEFT_OFF_PARTS).chain(MAP_READ) {
                let (field, part) = name[2..].split_once('.').unwrap_or((&name[2..], "x"));
                assert_eq!(off(field) + "xyzw".find(part).unwrap(), at, "{name}");
            }
            if has_inc {
                assert_eq!(off("inc"), RELIEF_BASE_WORDS);
            }
        }
    }
}
