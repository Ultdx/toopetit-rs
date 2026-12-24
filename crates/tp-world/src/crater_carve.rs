//! Worker-thread brick crater carving (`voxel-world.ts:craterJob`, `craterHere`, `craterStepPool`,
//! `writeBricks`, `terrain.ts:carveColumn`, `stepBlasts` side-by-side multi-column carving).
//!
//! Wall bricks (`ACROSS`) are batched in groups of [`CARVE_BATCH`] (256 bricks = 1 MB) with a
//! per-brick checksum ([`brick_sum`]) and dispatched to generation worker threads ([`carve_bricks`]).
//! Bricks modified while in flight are detected by checksum mismatch and re-carved locally. Bricks
//! wholly inside the crater (`INSIDE`) are replaced with empty bricks at the end. Both the worker
//! pool path (`crater_step_pool`) and the local path (`crater_here`) produce identical cells,
//! removed counts, `edited_bricks`, and surface seed sets (`craters.test.mjs`).

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::{
    CARVE_BATCH, CarveResult, CarveTask, Craters, INSIDE, OUTSIDE, box_kind, brick_sum,
};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette, SparseVolume, VOXEL as VOXEL_SIZE_M};
use web_time::Instant;

use crate::terrain_stream::{COL_SIDE, CellSample, TerrainColumn};

/// All 1,352 cell indices on the 6 faces of a `16³` brick, in increasing `0..4096` order.
fn face_cells() -> &'static [u16] {
    static CELLS: OnceLock<Vec<u16>> = OnceLock::new();
    CELLS.get_or_init(|| {
        let mut out = Vec::with_capacity(1352);
        for i in 0..BRICK_CELLS {
            let x = i & 15;
            let y = (i >> 4) & 15;
            let z = i >> 8;
            if x == 0 || x == 15 || y == 0 || y == 15 || z == 0 || z == 15 {
                out.push(i as u16);
            }
        }
        out
    })
}

/// Inner-sphere skip descriptor for crater surface scans (`writeBricks` / `craterStepPool`'s `deep`):
/// removed cells whose 6 neighbours all lie inside the smallest material reach cannot border matter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeepSkip {
    pub c2: [f64; 3],
    pub d4: f64,
    pub floor: i32,
}

pub(crate) fn make_deep_skip(craters: &Craters, index: usize, base: [i32; 3]) -> Option<DeepSkip> {
    let inner = craters.inner[index];
    if !(inner > 0.0) {
        return None;
    }
    let r = inner.sqrt() - 2.0;
    if !(r > 0.0) {
        return None;
    }
    let c = craters.list[index].as_slice();
    Some(DeepSkip {
        c2: [
            2.0 * (c[0] - base[0] as f64),
            2.0 * (c[1] - base[1] as f64),
            2.0 * (c[2] - base[2] as f64),
        ],
        d4: r * r,
        floor: craters.floor_y - base[1],
    })
}

/// Content of a brick wholly removed by a crater (`INSIDE`), kept compactly for particle/loose sampling.
#[derive(Clone)]
pub enum InsideBrickContent {
    Uniform(u8),
    Detailed(Box<[u8; BRICK_CELLS]>),
}

#[derive(Clone)]
pub struct InsideRemovedBrick {
    pub x0: i32,
    pub y0: i32,
    pub z0: i32,
    pub count: u32,
    pub content: InsideBrickContent,
}

/// Compact summary of cells removed from one column by a crater (`VoxelList` equivalent).
#[derive(Clone, Default)]
pub struct RemovedCells {
    /// Exact total number of non-air cells removed.
    pub count: u64,
    /// Number of wall cells removed (represented 1-in-8 in `listed`).
    pub wall_count: u64,
    /// Sampled wall cells: `[x, y, z, matter]` in column-local voxel coordinates (1 in 8).
    pub listed: Vec<[i32; 4]>,
    /// Bricks wholly removed (`INSIDE`).
    pub inside_bricks: Vec<InsideRemovedBrick>,
}

impl RemovedCells {
    /// Feed removed cells into optional particle reservoir [`CellSample`] and [`crate::loose::LooseThrow`].
    pub fn feed_effects(
        &self,
        col_origin: DVec3,
        sample: Option<&mut CellSample>,
        loose: Option<&mut crate::loose::LooseThrow>,
    ) {
        if self.count == 0 || (sample.is_none() && loose.is_none()) {
            return;
        }
        // Precompute non-zero cell offsets for detailed inside bricks only when effects are requested.
        enum ResolvedInside {
            Uniform { x0: i32, y0: i32, z0: i32, mat: u8 },
            Detailed { x0: i32, y0: i32, z0: i32, cells: Vec<(u16, u8)> },
        }
        let mut ranges: Vec<(usize, usize, ResolvedInside)> =
            Vec::with_capacity(self.inside_bricks.len());
        let mut cursor = self.wall_count as usize;
        for b in &self.inside_bricks {
            if b.count == 0 {
                continue;
            }
            let start = cursor;
            let resolved = match &b.content {
                InsideBrickContent::Uniform(m) => {
                    cursor += BRICK_CELLS;
                    ResolvedInside::Uniform { x0: b.x0, y0: b.y0, z0: b.z0, mat: *m }
                }
                InsideBrickContent::Detailed(data) => {
                    let mut cells = Vec::with_capacity(b.count as usize);
                    for (j, &m) in data.iter().enumerate() {
                        if m != 0 {
                            cells.push((j as u16, m));
                        }
                    }
                    cursor += cells.len();
                    ResolvedInside::Detailed { x0: b.x0, y0: b.y0, z0: b.z0, cells }
                }
            };
            if cursor > start {
                ranges.push((start, cursor, resolved));
            }
        }
        let total = cursor;
        if total == 0 {
            return;
        }
        let wall_end = self.wall_count as usize;
        let ox = col_origin.x;
        let oy = col_origin.y;
        let oz = col_origin.z;
        let lookup = |idx: usize| -> (DVec3, u8) {
            if idx < wall_end && !self.listed.is_empty() {
                let s = self.listed[(idx >> 3).min(self.listed.len() - 1)];
                return (
                    DVec3::new(
                        ox + (s[0] as f64 + 0.5) * VOXEL_SIZE_M,
                        oy + (s[1] as f64 + 0.5) * VOXEL_SIZE_M,
                        oz + (s[2] as f64 + 0.5) * VOXEL_SIZE_M,
                    ),
                    s[3] as u8,
                );
            }
            let pos = ranges.partition_point(|r| r.1 <= idx);
            if let Some((start, _, res)) = ranges.get(pos) {
                let off = idx - *start;
                match res {
                    ResolvedInside::Uniform { x0, y0, z0, mat } => {
                        let j = off.min(BRICK_CELLS - 1);
                        let lx = x0 + (j & 15) as i32;
                        let ly = y0 + ((j >> 4) & 15) as i32;
                        let lz = z0 + (j >> 8) as i32;
                        return (
                            DVec3::new(
                                ox + (lx as f64 + 0.5) * VOXEL_SIZE_M,
                                oy + (ly as f64 + 0.5) * VOXEL_SIZE_M,
                                oz + (lz as f64 + 0.5) * VOXEL_SIZE_M,
                            ),
                            *mat,
                        );
                    }
                    ResolvedInside::Detailed { x0, y0, z0, cells } => {
                        if let Some(&(j, m)) = cells.get(off) {
                            let j = j as usize;
                            let lx = x0 + (j & 15) as i32;
                            let ly = y0 + ((j >> 4) & 15) as i32;
                            let lz = z0 + (j >> 8) as i32;
                            return (
                                DVec3::new(
                                    ox + (lx as f64 + 0.5) * VOXEL_SIZE_M,
                                    oy + (ly as f64 + 0.5) * VOXEL_SIZE_M,
                                    oz + (lz as f64 + 0.5) * VOXEL_SIZE_M,
                                ),
                                m,
                            );
                        }
                    }
                }
            }
            (col_origin, 0)
        };
        if let Some(s) = sample {
            s.offer(total, &lookup);
        }
        if let Some(l) = loose {
            l.column(total, &lookup);
        }
    }
}

enum BrickWrite {
    Empty {
        key: BrickKey,
        before_uniform: u8,
        before_cells: Option<Box<[u8; BRICK_CELLS]>>,
    },
    Cells {
        key: BrickKey,
        after: Box<[u8; BRICK_CELLS]>,
        before_uniform: u8,
        before_cells: Option<Box<[u8; BRICK_CELLS]>>,
        mass: f64,
        solid: u32,
    },
}

#[derive(Clone, Copy)]
enum NeighbourSide<'a> {
    Beyond,
    Empty,
    Uniform(u8),
    Cells(&'a [u8; BRICK_CELLS]),
}

impl NeighbourSide<'_> {
    #[inline]
    fn is_nonzero(self, idx: usize) -> bool {
        match self {
            Self::Beyond => true,
            Self::Empty => false,
            Self::Uniform(u) => u != 0,
            Self::Cells(b) => b[idx] != 0,
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }
}

#[inline]
fn brick_side(vol: &SparseVolume, ex: i32, ey: i32, ez: i32, x: i32, y: i32, z: i32) -> NeighbourSide<'_> {
    if x < 0 || y < 0 || z < 0 || x >= ex || y >= ey || z >= ez {
        return NeighbourSide::Beyond;
    }
    let k = BrickKey::new(x as u32, y as u32, z as u32);
    let u = vol.uniform_at(k);
    if u != 0 {
        return NeighbourSide::Uniform(u);
    }
    match vol.bricks.get(&k) {
        Some(b) => NeighbourSide::Cells(&b.cells),
        None => NeighbourSide::Empty,
    }
}

pub(crate) fn palette_densities(palette: &Palette) -> [f64; 256] {
    let mut d = [0.0f64; 256];
    for (i, m) in palette.materials().iter().enumerate().take(256) {
        d[i] = m.density;
    }
    d
}

/// Apply a batch of crater brick writes (`BrickWrite::Empty` and `BrickWrite::Cells`) into `col`
/// and scan the exact surface of removed cells (`voxel-world.ts:writeBricks`).
fn write_crater_bricks(
    col: &mut TerrainColumn,
    writes: Vec<BrickWrite>,
    made: &FxHashSet<BrickKey>,
    deep: Option<DeepSkip>,
    palette: &Palette,
    surface: &mut Vec<[i32; 3]>,
) -> bool {
    if writes.is_empty() {
        return false;
    }
    let density = palette_densities(palette);
    let mut done: Vec<BrickWrite> = Vec::with_capacity(writes.len());
    let mut any_changed = false;

    {
        let vol = Arc::make_mut(&mut col.volume);
        for w in writes {
            match w {
                BrickWrite::Empty { key, before_uniform, before_cells } => {
                    let (n, mass_delta) = if let Some(ref bc) = before_cells {
                        let mut n = 0u32;
                        let mut dm = 0.0f64;
                        for &m in bc.iter() {
                            if m != 0 {
                                n += 1;
                                dm -= density[m as usize];
                            }
                        }
                        (n, dm)
                    } else if before_uniform != 0 {
                        (BRICK_CELLS as u32, -(BRICK_CELLS as f64) * density[before_uniform as usize])
                    } else {
                        (0, 0.0)
                    };
                    if n == 0 {
                        continue;
                    }
                    vol.replace_brick_uniform(key, 0);
                    vol.dirty.remove(&key);
                    col.mass += mass_delta * 1e-6;
                    col.written.insert(key);
                    col.net_written.insert(key);
                    if !made.contains(&key) {
                        col.edited_bricks.insert(key);
                    }
                    any_changed = true;
                    done.push(BrickWrite::Empty { key, before_uniform, before_cells });
                }
                BrickWrite::Cells { key, after, before_uniform, before_cells, mass, solid } => {
                    vol.replace_brick_cells(key, after.clone(), Some(solid));
                    vol.dirty.remove(&key);
                    col.mass += mass * 1e-6;
                    col.written.insert(key);
                    col.net_written.insert(key);
                    if !made.contains(&key) {
                        col.edited_bricks.insert(key);
                    }
                    any_changed = true;
                    done.push(BrickWrite::Cells { key, after, before_uniform, before_cells, mass, solid });
                }
            }
        }
    }

    if !any_changed {
        return false;
    }
    col.edited = true;
    col.revision = col.revision.wrapping_add(1);

    // Surface scan after every brick in the batch is written (`voxel-world.ts:1085-1188`).
    let vol = &col.volume;
    let ex = (vol.dims.x + 15) >> 4;
    let ey = (vol.dims.y + 15) >> 4;
    let ez = (vol.dims.z + 15) >> 4;
    let faces = face_cells();

    for item in &done {
        let (key, is_empty) = match item {
            BrickWrite::Empty { key, .. } => (*key, true),
            BrickWrite::Cells { key, .. } => (*key, false),
        };
        let [cx_u, cy_u, cz_u] = key.coords();
        let (cx, cy, cz) = (cx_u as i32, cy_u as i32, cz_u as i32);
        let (bx, by, bz) = (cx * 16, cy * 16, cz * 16);
        let nxl = brick_side(vol, ex, ey, ez, cx - 1, cy, cz);
        let nxh = brick_side(vol, ex, ey, ez, cx + 1, cy, cz);
        let nyl = brick_side(vol, ex, ey, ez, cx, cy - 1, cz);
        let nyh = brick_side(vol, ex, ey, ez, cx, cy + 1, cz);
        let nzl = brick_side(vol, ex, ey, ez, cx, cy, cz - 1);
        let nzh = brick_side(vol, ex, ey, ez, cx, cy, cz + 1);

        if is_empty
            && nxl.is_empty()
            && nxh.is_empty()
            && nyl.is_empty()
            && nyh.is_empty()
            && nzl.is_empty()
            && nzh.is_empty()
        {
            continue;
        }
        if let Some(d) = deep {
            if by > d.floor {
                let mut far = 0.0f64;
                for (a, b_coord) in [(0, bx), (1, by), (2, bz)] {
                    let d0 = 2.0 * b_coord as f64 - d.c2[a];
                    let f = (-d0).max(d0 + 32.0);
                    far += f * f;
                }
                if far < d.d4 {
                    continue;
                }
            }
        }

        match item {
            BrickWrite::Empty { before_cells, .. } => {
                for &idx_u16 in faces {
                    let i = idx_u16 as usize;
                    if let Some(bc) = before_cells.as_deref() {
                        if bc[i] == 0 {
                            continue;
                        }
                    }
                    let x = (i & 15) as i32;
                    let y = ((i >> 4) & 15) as i32;
                    let z = (i >> 8) as i32;
                    if let Some(d) = deep {
                        if by + y > d.floor {
                            let dx = 2.0 * (bx + x) as f64 + 1.0 - d.c2[0];
                            let dy = 2.0 * (by + y) as f64 + 1.0 - d.c2[1];
                            let dz = 2.0 * (bz + z) as f64 + 1.0 - d.c2[2];
                            if dx * dx + dy * dy + dz * dz < d.d4 {
                                continue;
                            }
                        }
                    }
                    let edge = (x == 0 && nxl.is_nonzero(i + 15))
                        || (x == 15 && nxh.is_nonzero(i - 15))
                        || (y == 0 && nyl.is_nonzero(i + 240))
                        || (y == 15 && nyh.is_nonzero(i - 240))
                        || (z == 0 && nzl.is_nonzero(i + 3840))
                        || (z == 15 && nzh.is_nonzero(i - 3840));
                    if edge {
                        surface.push([bx + x, by + y, bz + z]);
                    }
                }
            }
            BrickWrite::Cells { after, before_uniform, before_cells, .. } => {
                let mut skip_from: i32 = -1;
                let mut skip_to: i32 = -1;
                let mut i = 0usize;
                while i < BRICK_CELLS {
                    let x = (i & 15) as i32;
                    if x == skip_from {
                        i += (skip_to - skip_from) as usize;
                        continue;
                    }
                    let y = ((i >> 4) & 15) as i32;
                    let z = (i >> 8) as i32;
                    if let Some(d) = deep {
                        if x == 0 {
                            skip_from = -1;
                            skip_to = -1;
                            if by + y > d.floor {
                                let dy = 2.0 * (by + y) as f64 + 1.0 - d.c2[1];
                                let dz = 2.0 * (bz + z) as f64 + 1.0 - d.c2[2];
                                let rest = d.d4 - dy * dy - dz * dz;
                                if rest > 0.0 {
                                    let h = rest.sqrt();
                                    let a = 1.max(((d.c2[0] - h - 1.0) * 0.5).ceil() as i32 - bx + 1);
                                    let b = 16.min(((d.c2[0] + h - 1.0) * 0.5).floor() as i32 - bx);
                                    if b > a {
                                        skip_from = a;
                                        skip_to = b;
                                    }
                                }
                            }
                            if skip_from == 0 {
                                i += skip_to as usize;
                                continue;
                            }
                        }
                    }
                    let m = after[i];
                    let prev = match before_cells.as_deref() {
                        Some(bc) => bc[i],
                        None => *before_uniform,
                    };
                    if m == 0 && prev != 0 {
                        let edge = (if x > 0 { after[i - 1] != 0 } else { nxl.is_nonzero(i + 15) })
                            || (if x < 15 { after[i + 1] != 0 } else { nxh.is_nonzero(i - 15) })
                            || (if y > 0 { after[i - 16] != 0 } else { nyl.is_nonzero(i + 240) })
                            || (if y < 15 { after[i + 16] != 0 } else { nyh.is_nonzero(i - 240) })
                            || (if z > 0 { after[i - 256] != 0 } else { nzl.is_nonzero(i + 3840) })
                            || (if z < 15 { after[i + 256] != 0 } else { nzh.is_nonzero(i - 3840) });
                        if edge {
                            surface.push([bx + x, by + y, bz + z]);
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    true
}

/// Active worker-pool state for a single column's [`CraterJob`] (`job.run` in `voxel-world.ts:1600`).
pub(crate) struct PoolRun {
    pub inside: Vec<BrickKey>,
    pub made: FxHashSet<BrickKey>,
    pub keys: Vec<BrickKey>,
    pub sums: Vec<i64>,
    pub cells: Vec<u8>,
    pub in_flight: FxHashMap<u64, (Vec<BrickKey>, Vec<i64>)>,
    pub arrived: VecDeque<(Vec<BrickKey>, Vec<i64>, Option<CarveResult>)>,
    pub retry: Vec<BrickKey>,
    pub faces: Vec<(BrickKey, Vec<i32>)>,
    pub wrote: bool,
    pub sent: bool,
    pub next_batch_id: u64,
}

impl PoolRun {
    fn new() -> Self {
        Self {
            inside: Vec::new(),
            made: FxHashSet::default(),
            keys: Vec::new(),
            sums: Vec::new(),
            cells: Vec::new(),
            in_flight: FxHashMap::default(),
            arrived: VecDeque::new(),
            retry: Vec::new(),
            faces: Vec::new(),
            wrote: false,
            sent: false,
            next_batch_id: 0,
        }
    }
}

/// Per-column crater carving state (`VoxelObject.craterJob` / `craterStepPool` / `craterHere`).
pub struct CraterJob {
    pub col_key: (i32, i32),
    pub crater_index: usize,
    pub base: [i32; 3],
    pub bricks: Vec<(f64, u32, u32, u32)>,
    pub next: usize,
    pub removed: RemovedCells,
    pub surface: Vec<[i32; 3]>,
    pub(crate) run: Option<PoolRun>,
    pub done: bool,
}

impl CraterJob {
    /// Build a crater job listing all candidate bricks of `col` touched by `craters.list[index]`
    /// (`voxel-world.ts:1560-1577`).
    pub fn new(col: &TerrainColumn, craters: &Craters, index: usize, nearest_first: bool) -> Self {
        let base = [col.cx * COL_SIDE, col.y_min_cm, col.cz * COL_SIDE];
        let s = craters.list[index].as_slice();
        let c = [
            s[0] - base[0] as f64,
            s[1] - base[1] as f64,
            s[2] - base[2] as f64,
        ];
        let reach = craters.outer[index].sqrt() * 0.5;
        let dims = [col.volume.dims.x, col.volume.dims.y, col.volume.dims.z];
        let mut lo = [0i32; 3];
        let mut hi = [0i32; 3];
        for a in 0..3 {
            lo[a] = 0.max((c[a] - reach).floor() as i32);
            hi[a] = dims[a].min((c[a] + reach).ceil() as i32 + 1);
        }
        let mut bricks = Vec::new();
        if lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2] {
            let r2 = reach * reach;
            for bz in (lo[2] >> 4)..=((hi[2] - 1) >> 4) {
                let ez = ((bz * 16) as f64 - c[2]).max(0.0).max(c[2] - (bz * 16 + 16) as f64);
                for by in (lo[1] >> 4)..=((hi[1] - 1) >> 4) {
                    let ey = ((by * 16) as f64 - c[1]).max(0.0).max(c[1] - (by * 16 + 16) as f64);
                    for bx in (lo[0] >> 4)..=((hi[0] - 1) >> 4) {
                        let ex = ((bx * 16) as f64 - c[0]).max(0.0).max(c[0] - (bx * 16 + 16) as f64);
                        let d2 = ex * ex + ey * ey + ez * ez;
                        if d2 < r2 {
                            bricks.push((d2, bx as u32, by as u32, bz as u32));
                        }
                    }
                }
            }
        }
        if nearest_first {
            bricks.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Self {
            col_key: (col.cx, col.cz),
            crater_index: index,
            base,
            bricks,
            next: 0,
            removed: RemovedCells::default(),
            surface: Vec::new(),
            run: None,
            done: false,
        }
    }

    /// Whether all wall-brick batches of this job have already been sent to workers.
    pub fn all_sent(&self) -> bool {
        self.run.as_ref().is_some_and(|r| r.sent)
    }

    /// Number of batches currently in flight on worker threads.
    pub fn waiting(&self) -> usize {
        self.run.as_ref().map_or(0, |r| r.in_flight.len())
    }

    /// Deliver one worker batch reply (`batch_id`) to this job.
    pub fn deliver_batch(&mut self, batch_id: u64, result: Option<CarveResult>) {
        if let Some(ref mut run) = self.run {
            if let Some((keys, sums)) = run.in_flight.remove(&batch_id) {
                run.arrived.push_back((keys, sums, result));
            }
        }
    }

    /// Carve this job locally on the calling thread for at most `budget_ms` (`voxel-world.ts:craterHere`).
    /// Returns `true` when complete.
    pub fn crater_here(
        &mut self,
        col: &mut TerrainColumn,
        craters: &Craters,
        palette: &Palette,
        budget_ms: f64,
    ) -> bool {
        if self.done {
            return true;
        }
        let start = Instant::now();
        let density = palette_densities(palette);
        let dims = [col.volume.dims.x, col.volume.dims.y, col.volume.dims.z];
        let one = [self.crater_index];
        let box_desc = &craters.boxes[self.crater_index];
        let mut list: Vec<BrickWrite> = Vec::new();
        let mut made: FxHashSet<BrickKey> = FxHashSet::default();
        let mut finished = true;

        while self.next < self.bricks.len() {
            let (_, bx, by, bz) = self.bricks[self.next];
            self.next += 1;
            let key = BrickKey::new(bx, by, bz);
            let u = col.volume.uniform_at(key);
            let has_b = u == 0 && col.volume.bricks.contains_key(&key);
            if u != 0 || has_b {
                let x0 = (bx as i32) * 16;
                let y0 = (by as i32) * 16;
                let z0 = (bz as i32) * 16;
                let lo = [self.base[0] + x0, self.base[1] + y0, self.base[2] + z0];
                let kind = box_kind(
                    box_desc,
                    lo[0] as f64,
                    lo[1] as f64,
                    lo[2] as f64,
                    (lo[0] + 16) as f64,
                    (lo[1] + 16) as f64,
                    (lo[2] + 16) as f64,
                    craters.floor_y as f64,
                );
                if kind != OUTSIDE {
                    if !col.edited_bricks.contains(&key) {
                        made.insert(key);
                    }
                    if kind == INSIDE && x0 + 16 <= dims[0] && y0 + 16 <= dims[1] && z0 + 16 <= dims[2] {
                        let (before_cells, count, content) = if u != 0 {
                            (None, BRICK_CELLS as u32, InsideBrickContent::Uniform(u))
                        } else {
                            let b = col.volume.bricks.get(&key).unwrap();
                            let c = col.volume.brick_count_ref(key);
                            (
                                Some(b.cells.to_box()),
                                c,
                                InsideBrickContent::Detailed(b.cells.to_box()),
                            )
                        };
                        self.removed.count += count as u64;
                        self.removed.inside_bricks.push(InsideRemovedBrick {
                            x0,
                            y0,
                            z0,
                            count,
                            content,
                        });
                        list.push(BrickWrite::Empty { key, before_uniform: u, before_cells });
                    } else {
                        let before_cells = if u != 0 {
                            None
                        } else {
                            col.volume.bricks.get(&key).map(|b| b.cells.to_box())
                        };
                        let mut after = match &before_cells {
                            Some(b) => b.clone(),
                            None => Box::new([u; BRICK_CELLS]),
                        };
                        let n = craters.carve(
                            &mut after,
                            lo,
                            1,
                            &one,
                            [
                                0,
                                16.min((dims[0] - x0) as usize),
                                0,
                                16.min((dims[1] - y0) as usize),
                                0,
                                16.min((dims[2] - z0) as usize),
                            ],
                        );
                        if n > 0 {
                            let mut mass = 0.0f64;
                            let mut k = 0usize;
                            for i in 0..BRICK_CELLS {
                                let was = match &before_cells {
                                    Some(bc) => bc[i],
                                    None => u,
                                };
                                if after[i] == was {
                                    continue;
                                }
                                mass -= density[was as usize];
                                if (k & 7) == 0 {
                                    self.removed.listed.push([
                                        x0 + (i & 15) as i32,
                                        y0 + ((i >> 4) & 15) as i32,
                                        z0 + (i >> 8) as i32,
                                        was as i32,
                                    ]);
                                }
                                k += 1;
                            }
                            self.removed.count += n as u64;
                            self.removed.wall_count += n as u64;
                            let prev_solid = if before_cells.is_some() {
                                col.volume.brick_count_ref(key)
                            } else {
                                BRICK_CELLS as u32
                            };
                            list.push(BrickWrite::Cells {
                                key,
                                after,
                                before_uniform: u,
                                before_cells,
                                mass,
                                solid: prev_solid.saturating_sub(n as u32),
                            });
                        } else {
                            made.remove(&key);
                        }
                    }
                }
            }
            if (self.next & 7) == 0 && budget_ms.is_finite() && start.elapsed().as_secs_f64() * 1000.0 > budget_ms {
                finished = false;
                break;
            }
        }

        if !list.is_empty() {
            let deep = make_deep_skip(craters, self.crater_index, self.base);
            write_crater_bricks(col, list, &made, deep, palette, &mut self.surface);
        }
        if finished {
            self.done = true;
        }
        finished
    }

    /// Advance this job using worker-dispatched batches (`CARVE_BATCH = 256`, checksummed with
    /// [`brick_sum`]), matching `voxel-world.ts:craterStepPool`.
    /// `dispatch` sends each wall-brick batch `(batch_id, CarveTask)` to worker threads (or a test
    /// runner); replies are handed back via [`Self::deliver_batch`]. Returns `true` when complete.
    pub fn crater_step_with(
        &mut self,
        col: &mut TerrainColumn,
        craters: &Craters,
        palette: &Palette,
        budget_ms: f64,
        mut dispatch: impl FnMut(u64, CarveTask),
    ) -> bool {
        if self.done {
            return true;
        }
        let start = Instant::now();
        let dims = [col.volume.dims.x, col.volume.dims.y, col.volume.dims.z];
        let centre = craters.list[self.crater_index].clone();
        let box_desc = &craters.boxes[self.crater_index];
        let run = self.run.get_or_insert_with(PoolRun::new);

        let flush_batch = |run: &mut PoolRun, dispatch: &mut dyn FnMut(u64, CarveTask)| {
            if run.keys.is_empty() {
                return;
            }
            let keys = std::mem::take(&mut run.keys);
            let sums = std::mem::take(&mut run.sums);
            let cells = std::mem::take(&mut run.cells);
            let batch_id = run.next_batch_id;
            run.next_batch_id += 1;
            let task = CarveTask {
                crater: centre.clone(),
                floor_y: craters.floor_y,
                base: self.base,
                keys: keys.clone(),
                cells,
            };
            run.in_flight.insert(batch_id, (keys, sums));
            dispatch(batch_id, task);
        };

        // 1. Sort candidate bricks into INSIDE vs wall (ACROSS) batches of CARVE_BATCH.
        while self.next < self.bricks.len() {
            let (_, bx, by, bz) = self.bricks[self.next];
            self.next += 1;
            let key = BrickKey::new(bx, by, bz);
            let u = col.volume.uniform_at(key);
            let b_ref = if u != 0 { None } else { col.volume.bricks.get(&key) };
            if u != 0 || b_ref.is_some() {
                let x0 = (bx as i32) * 16;
                let y0 = (by as i32) * 16;
                let z0 = (bz as i32) * 16;
                let lo = [self.base[0] + x0, self.base[1] + y0, self.base[2] + z0];
                let kind = box_kind(
                    box_desc,
                    lo[0] as f64,
                    lo[1] as f64,
                    lo[2] as f64,
                    (lo[0] + 16) as f64,
                    (lo[1] + 16) as f64,
                    (lo[2] + 16) as f64,
                    craters.floor_y as f64,
                );
                if kind != OUTSIDE {
                    if !col.edited_bricks.contains(&key) {
                        run.made.insert(key);
                    }
                    if kind == INSIDE && x0 + 16 <= dims[0] && y0 + 16 <= dims[1] && z0 + 16 <= dims[2] {
                        run.inside.push(key);
                    } else {
                        if run.cells.is_empty() {
                            run.cells.reserve(CARVE_BATCH * BRICK_CELLS);
                        }
                        let sum = match b_ref {
                            Some(b) => {
                                run.cells.extend_from_slice(&*b.cells);
                                brick_sum(Some(&b.cells), 0)
                            }
                            None => {
                                run.cells.resize(run.cells.len() + BRICK_CELLS, u);
                                brick_sum(None, u)
                            }
                        };
                        run.keys.push(key);
                        run.sums.push(sum);
                        if run.keys.len() == CARVE_BATCH {
                            flush_batch(run, &mut dispatch);
                        }
                    }
                }
            }
            if (self.next & 7) == 0 && budget_ms.is_finite() && start.elapsed().as_secs_f64() * 1000.0 > budget_ms {
                return false;
            }
        }
        flush_batch(run, &mut dispatch);
        run.sent = true;

        // 2. Swap in arrived wall-brick batches, verifying brickSum checksums.
        while let Some((keys, sums, res_opt)) = run.arrived.pop_front() {
            let Some(res) = res_opt else {
                run.retry.extend(keys);
                continue;
            };
            for (i, &key) in keys.iter().enumerate() {
                let u = col.volume.uniform_at(key);
                let cur_sum = if u != 0 {
                    brick_sum(None, u)
                } else {
                    match col.volume.bricks.get(&key) {
                        Some(b) => brick_sum(Some(&b.cells), 0),
                        None => brick_sum(None, 0),
                    }
                };
                if cur_sum != sums[i] {
                    run.retry.push(key);
                    continue;
                }
                let n = res.n[i];
                if n <= 0 {
                    continue;
                }
                let mut cells = Box::new([0u8; BRICK_CELLS]);
                cells.copy_from_slice(&res.cells[i * BRICK_CELLS..(i + 1) * BRICK_CELLS]);
                {
                    let vol = Arc::make_mut(&mut col.volume);
                    vol.replace_brick_cells(key, cells, Some(res.solid[i] as u32));
                    vol.dirty.remove(&key);
                }
                col.mass += res.mass[i] * 1e-6;
                col.written.insert(key);
                col.net_written.insert(key);
                if !run.made.contains(&key) {
                    col.edited_bricks.insert(key);
                }
                run.wrote = true;
                self.removed.count += n as u64;
                self.removed.wall_count += n as u64;
                let l0 = res.at[3 * i] as usize;
                let l1 = res.at[3 * (i + 1)] as usize;
                let mut k = l0;
                while k + 3 < l1 {
                    self.removed.listed.push([
                        res.listed[k],
                        res.listed[k + 1],
                        res.listed[k + 2],
                        res.listed[k + 3],
                    ]);
                    k += 4;
                }
                let s0 = res.at[3 * i + 1] as usize;
                let s1 = res.at[3 * (i + 1) + 1] as usize;
                let mut k = s0;
                while k + 2 < s1 {
                    self.surface.push([res.seeds[k], res.seeds[k + 1], res.seeds[k + 2]]);
                    k += 3;
                }
                let f0 = res.at[3 * i + 2] as usize;
                let f1 = res.at[3 * (i + 1) + 2] as usize;
                if f1 > f0 {
                    run.faces.push((key, res.faces[f0..f1].to_vec()));
                }
            }
            if budget_ms.is_finite() && start.elapsed().as_secs_f64() * 1000.0 > budget_ms {
                return false;
            }
        }

        if !run.in_flight.is_empty() {
            return false;
        }

        // 3. All worker batches back: re-carve modified bricks locally, empty INSIDE bricks, scan faces.
        let run = self.run.take().unwrap();
        if !run.retry.is_empty() {
            let retry_bricks: Vec<(f64, u32, u32, u32)> = run
                .retry
                .iter()
                .map(|k| {
                    let [bx, by, bz] = k.coords();
                    (0.0, bx, by, bz)
                })
                .collect();
            let mut sub = CraterJob {
                col_key: self.col_key,
                crater_index: self.crater_index,
                base: self.base,
                bricks: retry_bricks,
                next: 0,
                removed: RemovedCells::default(),
                surface: Vec::new(),
                run: None,
                done: false,
            };
            sub.crater_here(col, craters, palette, f64::INFINITY);
            self.removed.count += sub.removed.count;
            self.removed.wall_count += sub.removed.wall_count;
            self.removed.listed.extend(sub.removed.listed);
            self.removed.inside_bricks.extend(sub.removed.inside_bricks);
            self.surface.extend(sub.surface);
        }

        let deep = make_deep_skip(craters, self.crater_index, self.base);
        if !run.inside.is_empty() {
            let mut inside_writes = Vec::with_capacity(run.inside.len());
            for key in run.inside {
                let u = col.volume.uniform_at(key);
                let b_ref = if u != 0 { None } else { col.volume.bricks.get(&key) };
                if u == 0 && b_ref.is_none() {
                    continue;
                }
                let [bx, by, bz] = key.coords();
                let (x0, y0, z0) = ((bx as i32) * 16, (by as i32) * 16, (bz as i32) * 16);
                let (before_cells, count, content) = if u != 0 {
                    (None, BRICK_CELLS as u32, InsideBrickContent::Uniform(u))
                } else {
                    let b = b_ref.unwrap();
                    let c = col.volume.brick_count_ref(key);
                    (
                        Some(b.cells.to_box()),
                        c,
                        InsideBrickContent::Detailed(b.cells.to_box()),
                    )
                };
                self.removed.count += count as u64;
                self.removed.inside_bricks.push(InsideRemovedBrick {
                    x0,
                    y0,
                    z0,
                    count,
                    content,
                });
                inside_writes.push(BrickWrite::Empty { key, before_uniform: u, before_cells });
            }
            write_crater_bricks(col, inside_writes, &run.made, deep, palette, &mut self.surface);
        }

        // Scan deferred wall face cells against their final 6 neighbours (`voxel-world.ts:1704-1781`).
        if !run.faces.is_empty() {
            let vol = &col.volume;
            let ex = (vol.dims.x + 15) >> 4;
            let ey = (vol.dims.y + 15) >> 4;
            let ez = (vol.dims.z + 15) >> 4;
            for (key, face_list) in &run.faces {
                let [bx_u, by_u, bz_u] = key.coords();
                let (bx, by, bz) = (bx_u as i32, by_u as i32, bz_u as i32);
                let (x0, y0, z0) = (bx * 16, by * 16, bz * 16);
                if let Some(d) = deep {
                    if y0 > d.floor {
                        let mut far = 0.0f64;
                        for (a, coord) in [(0, x0), (1, y0), (2, z0)] {
                            let d0 = 2.0 * coord as f64 - d.c2[a];
                            let f = (-d0).max(d0 + 32.0);
                            far += f * f;
                        }
                        if far < d.d4 {
                            continue;
                        }
                    }
                }
                let nxl = brick_side(vol, ex, ey, ez, bx - 1, by, bz);
                let nxh = brick_side(vol, ex, ey, ez, bx + 1, by, bz);
                let nyl = brick_side(vol, ex, ey, ez, bx, by - 1, bz);
                let nyh = brick_side(vol, ex, ey, ez, bx, by + 1, bz);
                let nzl = brick_side(vol, ex, ey, ez, bx, by, bz - 1);
                let nzh = brick_side(vol, ex, ey, ez, bx, by, bz + 1);
                let mut row: i32 = -1;
                let mut ra: i32 = 0;
                let mut rb: i32 = 0;
                for &j_i32 in face_list {
                    let j = j_i32 as usize;
                    let x = (j & 15) as i32;
                    let y = ((j >> 4) & 15) as i32;
                    let z = (j >> 8) as i32;
                    if let Some(d) = deep {
                        if y0 + y > d.floor {
                            let r_idx = (j >> 4) as i32;
                            if r_idx != row {
                                row = r_idx;
                                let dy = 2.0 * (y0 + y) as f64 + 1.0 - d.c2[1];
                                let dz = 2.0 * (z0 + z) as f64 + 1.0 - d.c2[2];
                                let rest = d.d4 - dy * dy - dz * dz;
                                if rest > 0.0 {
                                    let h = rest.sqrt();
                                    ra = 1.max(((d.c2[0] - h - 1.0) * 0.5).ceil() as i32 - x0 + 1);
                                    rb = 16.min(((d.c2[0] + h - 1.0) * 0.5).floor() as i32 - x0);
                                } else {
                                    ra = 0;
                                    rb = 0;
                                }
                            }
                            if x >= ra && x < rb {
                                continue;
                            }
                        }
                    }
                    let edge = (x == 0 && nxl.is_nonzero(j + 15))
                        || (x == 15 && nxh.is_nonzero(j - 15))
                        || (y == 0 && nyl.is_nonzero(j + 240))
                        || (y == 15 && nyh.is_nonzero(j - 240))
                        || (z == 0 && nzl.is_nonzero(j + 3840))
                        || (z == 15 && nzh.is_nonzero(j - 3840));
                    if edge {
                        self.surface.push([x0 + x, y0 + y, z0 + z]);
                    }
                }
            }
        }

        if run.wrote {
            col.edited = true;
            col.revision = col.revision.wrapping_add(1);
        }
        self.done = true;
        true
    }
}

/// Compute total mass of a column's volume from its palette densities (`computeMass`).
pub fn column_mass(vol: &SparseVolume, palette: &Palette) -> f64 {
    let density = palette_densities(palette);
    let mut mass = 0.0f64;
    for &m in vol.uniform.values() {
        if m != 0 {
            mass += (BRICK_CELLS as f64) * density[m as usize];
        }
    }
    for b in vol.bricks.values() {
        for &m in b.cells.iter() {
            if m != 0 {
                mass += density[m as usize];
            }
        }
    }
    mass * 1e-6
}

/// Carve oracle craters `from..craters.len()` into an already-generated column's non-edited bricks
/// (`terrain.ts:carveColumn`, phase 14). Returns whether any brick changed.
pub fn carve_column_oracle(
    col: &mut TerrainColumn,
    craters: &Craters,
    from: usize,
    palette: &Palette,
) -> bool {
    if craters.len() <= from {
        return false;
    }
    let dims = col.volume.dims;
    let base = [col.cx * COL_SIDE, col.y_min_cm, col.cz * COL_SIDE];
    if craters.touch(
        [base[0] as f64, base[1] as f64, base[2] as f64],
        [(base[0] + COL_SIDE) as f64, (base[1] + dims.y) as f64, (base[2] + COL_SIDE) as f64],
        None,
        from,
    ) == OUTSIDE
    {
        return false;
    }
    let mut changed = false;
    let mut list = Vec::new();
    let ny_bricks = ((dims.y + 15) / 16) as u32;
    let vol = Arc::make_mut(&mut col.volume);
    for by in 0..ny_bricks {
        for bz in 0..(COL_SIDE / 16) as u32 {
            for bx in 0..(COL_SIDE / 16) as u32 {
                let key = BrickKey::new(bx, by, bz);
                if col.edited_bricks.contains(&key) {
                    continue;
                }
                let u = vol.uniform_at(key);
                let has_b = u == 0 && vol.bricks.contains_key(&key);
                if u == 0 && !has_b {
                    continue;
                }
                let lo = [base[0] + (bx as i32) * 16, base[1] + (by as i32) * 16, base[2] + (bz as i32) * 16];
                list.clear();
                let k = craters.touch(
                    [lo[0] as f64, lo[1] as f64, lo[2] as f64],
                    [(lo[0] + 16) as f64, (lo[1] + 16) as f64, (lo[2] + 16) as f64],
                    Some(&mut list),
                    from,
                );
                if k == INSIDE && (by as i32) * 16 + 16 <= dims.y {
                    vol.replace_brick_uniform(key, 0);
                    changed = true;
                } else if k != OUTSIDE {
                    let mut cells = if u != 0 {
                        Box::new([u; BRICK_CELLS])
                    } else {
                        vol.bricks.get(&key).unwrap().cells.to_box()
                    };
                    let max_y = 16.min((dims.y - (by as i32) * 16) as usize);
                    if craters.carve(&mut cells, lo, 1, &list, [0, 16, 0, max_y, 0, 16]) > 0 {
                        vol.replace_brick_cells(key, cells, None);
                        changed = true;
                    }
                }
            }
        }
    }
    if changed {
        vol.dirty.clear();
        col.mass = column_mass(vol, palette);
        col.revision = col.revision.wrapping_add(1);
    }
    changed
}

/// Active spread blast carving multiple columns side-by-side (`voxel-world.ts:blasts` / `stepBlasts`).
pub struct ActiveBlast {
    pub id: u64,
    pub crater_index: usize,
    pub jobs: Vec<CraterJob>,
    pub count: u64,
    pub surface: Vec<((i32, i32), [i32; 3])>,
    pub done: bool,
}
