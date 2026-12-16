//! Data-driven terrain heightmap grid (Phase 39.8 & 41.7): quadratic B-spline interpolation
//! centered around the nearest node (for exact flat tops in `f32`), plus min/max and slope
//! pyramids packed into a single `Vec<f32>` shared with GPU `terrain-gen`.

use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use tp_math::{Mulberry32, js_cos, js_sin};

use crate::error::SceneError;
use crate::map_tiles::{Given, GivenRelief, MapTiles, NodeTiles, TILE_NODES, TILE_SIDE, ZONE_STRIDE};

pub const HEIGHTMAP_NODES: usize = 1 << 24;
pub const HEIGHTMAP_STEP: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeightmapMode {
    #[default]
    Add,
    Replace,
}

/// How a height is read between the map's nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeightmapShape {
    /// A quadratic B-spline: no edge sharper than a step.
    #[default]
    Smooth,
    /// Straight between the nodes: its edges are the map's, along its axes.
    Linear,
    /// Two flat triangles a cell.
    Facets,
}

/// The land beyond a `replace` map: its height (voxels), reached `fade` voxels out from the map's edge (default 500).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightmapBorder {
    pub height: f64,
    #[serde(default)]
    pub fade: Option<f64>,
}

/// A rock needle stood on the map: steep sides, a few peaks (voxels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpireSpec {
    pub at: [f64; 2],
    /// How high its highest peak is over the ground it stands on, how wide its foot is.
    pub height: f64,
    pub width: f64,
    /// Its peaks, 1 to 8 (default 3): the others lower, about the first.
    #[serde(default)]
    pub peaks: Option<u32>,
    #[serde(default)]
    pub seed: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightmapSpec {
    pub origin: [i32; 2],
    pub step: i32,
    pub size: [usize; 2],
    #[serde(default)]
    pub heights: Option<Vec<f64>>,
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub mode: Option<HeightmapMode>,
    #[serde(default)]
    pub shape: Option<HeightmapShape>,
    /// In `replace` mode, the height beyond the map's edge (without it, the edge's goes on for ever).
    #[serde(default)]
    pub outside: Option<HeightmapBorder>,
    /// In `replace` mode, the fine noise over the map (voxels): what the terrain's `roughness` adds to the noises' relief.
    #[serde(default)]
    pub roughness: Option<f64>,
    /// Needles of rock stood on the map (its nodes hold them: a step of an eighth of their width at most tells their shape).
    #[serde(default)]
    pub spires: Option<Vec<SpireSpec>>,
    /// Populated by `load_scene` when `file` is loaded as little-endian `f32` values.
    #[serde(skip)]
    pub raw_f32: Option<Arc<[f32]>>,
    /// A relief the game gives in place of heights (`TerrainSpec::give_relief`).
    #[serde(skip)]
    pub given: Option<Given>,
}

/// Compiled heightmap + min/max pyramid + slope pyramid packed in a single `Vec<f32>`.
#[derive(Debug, Clone)]
pub struct HeightGrid {
    pub x0: i32,
    pub z0: i32,
    pub step: i32,
    pub nx: usize,
    pub nz: usize,
    pub replace: bool,
    pub data: Vec<f32>,
    pub pyramid: usize,
    pub slopes: usize,
    pub shape: HeightmapShape,
    /// The height beyond a `replace` map and how far out it is reached.
    pub border: Option<(f64, f64)>,
    /// The fine noise over a `replace` map.
    pub rough: f64,
    /// The map of a given relief, read tile by tile: `data` has nothing then.
    pub tiles: Option<Arc<MapTiles>>,
    /// The level of these tiles it reads: `step`, `nx` and `nz` are this level's.
    pub level: u32,
    /// How far its edge is from its first node (voxels): where its last one is, but for a coarse level's.
    pub long: [i32; 2],
}

impl HeightGrid {
    /// The grid read by what is made of cells of `s` voxels, where it is another one: a given relief's, coarser.
    pub fn at_scale(&self, s: i32) -> Option<HeightGrid> {
        let t = self.tiles.as_ref()?;
        let level = t.level_for(s);
        (level != self.level).then(|| self.at_level(level))
    }

    /// The grid of a given relief read at `level`.
    pub(crate) fn at_level(&self, level: u32) -> HeightGrid {
        let [nx, nz] = self.tiles.as_ref().expect("a given relief").nodes_at(level).map(|n| n as usize);
        HeightGrid { step: (self.step >> self.level) << level, nx, nz, level, ..self.clone() }
    }

    /// The tiles of a given relief that node `(x, z)` of `16 << k` voxels a side reads (its border's cells, the box its bounds are told over,
    /// `reach` voxels more for what the rock may be moved from, the zones' nodes about), whatever its height.
    pub fn node_tiles(&self, k: u32, x: i32, z: i32, reach: i32) -> Option<NodeTiles> {
        let s = 1i64 << k;
        let lo = [x, z].map(|b| (b as i64 * 16 - 2) * s - reach as i64 - 2);
        self.tiles_over(s as i32, lo, lo.map(|v| v + 20 * s + 2 * reach as i64 + 4))
    }

    /// The tiles of a given relief read over voxel columns `lo` to `hi` by what is made of cells of `s` voxels.
    pub fn tiles_over(&self, s: i32, lo: [i64; 2], hi: [i64; 2]) -> Option<NodeTiles> {
        let t = self.tiles.as_ref()?;
        let level = t.level_for(s);
        let step = ((self.step >> self.level) as i64) << level;
        let nodes = t.nodes_at(level);
        let mut of = NodeTiles { level, at: [0; 2], n: [0; 2] };
        for (a, first) in [self.x0, self.z0].into_iter().enumerate() {
            // (a zone's cell ends on a node it reads)
            let cell = step * ZONE_STRIDE as i64;
            let least = nearest_node(lo[a], first as i64, step) as i64 - 1;
            let most = (nearest_node(hi[a], first as i64, step) as i64 + 1).max(((hi[a] - first as i64).div_euclid(cell) + 1) * ZONE_STRIDE as i64);
            let tile = |n: i64| (n.clamp(0, nodes[a] as i64 - 1) as i32).div_euclid(TILE_NODES);
            of.at[a] = tile(least);
            of.n[a] = tile(most) - of.at[a] + 1;
        }
        Some(of)
    }
}

/// Needle `s` (the `k`th) raised on the map's nodes. Its peaks are cones, steep, a little round at the top, their outline drawn out of round;
/// in arithmetic that is the same on every machine (no power, no arc).
fn stand_spire(data: &mut [f32], spec: &HeightmapSpec, s: &SpireSpec, k: u32) {
    struct Peak {
        at: [f64; 2],
        high: f64,
        wide: f64,
        /// How much longer it is one way than the other, and which way.
        long: f64,
        way: [f64; 2],
        waves: [[f64; 2]; 3],
    }
    let mut rng = Mulberry32::new((s.seed.unwrap_or(1).wrapping_mul(0x9e37_79b1) ^ k) as i32);
    let mut turn = || {
        let a = rng.next_f64() * std::f64::consts::TAU;
        ([js_cos(a), js_sin(a)], rng.next_f64(), rng.next_f64())
    };
    let peaks: Vec<Peak> = (0..s.peaks.unwrap_or(3))
        .map(|n| {
            let (aside, far, drawn) = turn();
            let (way, long, _) = turn();
            // (the first in the middle, the others around it, lower)
            let (far, high, wide) = if n == 0 { (0.0, 1.0, 0.42) } else { (0.16 + 0.12 * far, 0.35 + 0.45 * drawn, 0.2 + 0.14 * far) };
            Peak {
                at: [s.at[0] + aside[0] * far * s.width, s.at[1] + aside[1] * far * s.width],
                high: high * s.height,
                wide: wide * s.width,
                long: 1.0 + 0.5 * long,
                way,
                waves: [turn().0, turn().0, turn().0],
            }
        })
        .collect();
    let [nx, nz] = spec.size;
    let nodes = |a: usize, n: usize| {
        let node = |v: f64| ((v - spec.origin[a] as f64) / spec.step as f64).clamp(-1.0, n as f64);
        (node(s.at[a] - s.width).floor().max(0.0) as usize)..((node(s.at[a] + s.width).ceil() + 1.0).max(0.0) as usize).min(n)
    };
    for j in nodes(1, nz) {
        for i in nodes(0, nx) {
            let p = [(spec.origin[0] + i as i32 * spec.step) as f64, (spec.origin[1] + j as i32 * spec.step) as f64];
            let mut most = 0.0f64;
            for c in &peaks {
                let d = [p[0] - c.at[0], p[1] - c.at[1]];
                let (a, b) = (d[0] * c.way[0] + d[1] * c.way[1], (d[1] * c.way[0] - d[0] * c.way[1]) * c.long);
                let r = (a * a + b * b).sqrt();
                if r >= 1.4 * c.wide {
                    continue;
                }
                // (its outline: three waves of 2, 3 and 5 lobes)
                let (x, y) = if r > 0.0 { (a / r, b / r) } else { (1.0, 0.0) };
                let mut lobes = [[x * x - y * y, 2.0 * x * y]; 3];
                lobes[1] = [lobes[0][0] * x - lobes[0][1] * y, lobes[0][1] * x + lobes[0][0] * y];
                lobes[2] = [lobes[1][0] * lobes[0][0] - lobes[1][1] * lobes[0][1], lobes[1][1] * lobes[0][0] + lobes[1][0] * lobes[0][1]];
                let out: f64 = lobes.iter().zip(&c.waves).zip([0.14, 0.11, 0.07]).map(|((l, w), by)| by * (l[0] * w[0] + l[1] * w[1])).sum();
                let t = r / (c.wide * (1.0 + out));
                if t < 1.0 {
                    most = most.max(c.high * (1.0 - t * t.sqrt().sqrt()));
                }
            }
            let v = &mut data[i + nx * j];
            *v = (*v as f64 + most) as f32;
        }
    }
}

/// [`build_height_grid`], the same one for all who ask for the same map of the same file (a world's, its renderer's, a mirror's in the same
/// program): compiled, a map of 7 million nodes is 84 MB.
pub fn shared_height_grid(spec: Option<&HeightmapSpec>) -> Result<Option<Arc<HeightGrid>>, SceneError> {
    type Kept = (Weak<[f32]>, HeightmapSpec, Weak<HeightGrid>);
    static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
    type KeptGiven = (Weak<dyn GivenRelief>, HeightmapSpec, Weak<HeightGrid>);
    static GIVEN: Mutex<Vec<KeptGiven>> = Mutex::new(Vec::new());
    let alike = |k: &HeightmapSpec, s: &HeightmapSpec| {
        (k.origin, k.step, k.size, k.scale, k.mode, k.shape, k.roughness) == (s.origin, s.step, s.size, s.scale, s.mode, s.shape, s.roughness)
            && format!("{:?}{:?}", k.outside, k.spires) == format!("{:?}{:?}", s.outside, s.spires)
    };
    // (a given relief: its tiles made once for all who read it)
    if let Some((s, given)) = spec.and_then(|s| Some((s, s.given.as_ref()?))) {
        let mut kept = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|(r, _, g)| r.strong_count() > 0 && g.strong_count() > 0);
        if let Some(g) = kept.iter().find(|(r, k, _)| std::ptr::addr_eq(r.as_ptr(), Arc::as_ptr(&given.0)) && alike(k, s)).and_then(|(_, _, g)| g.upgrade()) {
            return Ok(Some(g));
        }
        let Some(grid) = build_height_grid(spec)?.map(Arc::new) else { return Ok(None) };
        kept.push((Arc::downgrade(&given.0), HeightmapSpec { given: None, ..s.clone() }, Arc::downgrade(&grid)));
        return Ok(Some(grid));
    }
    let Some((s, raw)) = spec.and_then(|s| Some((s, s.raw_f32.as_ref()?))) else {
        return Ok(build_height_grid(spec)?.map(Arc::new));
    };
    let same = |k: &HeightmapSpec| alike(k, s);
    // (held while it is made: the next one waits for it rather than making its own)
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.retain(|(r, _, g)| r.strong_count() > 0 && g.strong_count() > 0);
    if let Some(g) = kept.iter().find(|(r, k, _)| std::ptr::addr_eq(r.as_ptr(), Arc::as_ptr(raw)) && same(k)).and_then(|(_, _, g)| g.upgrade()) {
        return Ok(Some(g));
    }
    let Some(grid) = build_height_grid(spec)?.map(Arc::new) else { return Ok(None) };
    kept.push((Arc::downgrade(raw), HeightmapSpec { raw_f32: None, ..s.clone() }, Arc::downgrade(&grid)));
    Ok(Some(grid))
}

/// Validate and compile a `HeightmapSpec` into a `HeightGrid`.
pub fn build_height_grid(spec: Option<&HeightmapSpec>) -> Result<Option<HeightGrid>, SceneError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    let w = "terrain.heightmap";
    if spec.step < HEIGHTMAP_STEP {
        return Err(SceneError::validation(format!(
            "{w}.step: expected integer >= {HEIGHTMAP_STEP} voxels"
        )));
    }
    let [nx, nz] = spec.size;
    if nx < 2 || nz < 2 {
        return Err(SceneError::validation(format!(
            "{w}.size: at least 2 nodes per axis"
        )));
    }
    if spec.given.is_none() && nx * nz > HEIGHTMAP_NODES {
        return Err(SceneError::validation(format!(
            "{w}: {nx} x {nz} nodes exceeds maximum {HEIGHTMAP_NODES}"
        )));
    }
    let scale = spec.scale.unwrap_or(1.0);
    if !scale.is_finite() {
        return Err(SceneError::validation(format!(
            "{w}.scale: expected finite number"
        )));
    }

    if let Some(given) = &spec.given {
        return given_grid(spec, given).map(Some);
    }

    let expected = nx * nz;
    let mut size = expected;
    let mut tiles = 0usize;
    let mut w2 = nx;
    let mut d2 = nz;
    while w2 > 1 || d2 > 1 {
        w2 = (w2 + 1) >> 1;
        d2 = (d2 + 1) >> 1;
        size += 2 * w2 * d2;
        tiles += w2 * d2;
    }
    let slopes = size;
    size += expected + tiles;
    let mut data = vec![0.0f32; size];

    if let Some(ref raw) = spec.raw_f32 {
        if raw.len() != expected || !raw.iter().all(|v| v.is_finite()) {
            return Err(SceneError::validation(format!(
                "{w}.heights: expected {expected} finite heights"
            )));
        }
        for i in 0..expected {
            data[i] = (raw[i] as f64 * scale) as f32;
        }
    } else if let Some(ref heights) = spec.heights {
        if heights.len() != expected || !heights.iter().all(|v| v.is_finite()) {
            return Err(SceneError::validation(format!(
                "{w}.heights: expected {expected} finite heights"
            )));
        }
        for i in 0..expected {
            data[i] = (heights[i] * scale) as f32;
        }
    } else if let Some(ref f) = spec.file {
        return Err(SceneError::validation(format!(
            "{w}.file: '{f}' not resolved (load through load_scene)"
        )));
    } else {
        return Err(SceneError::validation(format!(
            "{w}: heights or file is required"
        )));
    }

    for (k, s) in spec.spires.iter().flatten().enumerate() {
        let w = format!("{w}.spires[{k}]");
        if !(s.at.iter().all(|v| v.is_finite()) && (1.0..=20_000.0).contains(&s.height) && (8.0..=20_000.0).contains(&s.width)) {
            return Err(SceneError::validation(format!("{w}: a place, a height of 1..=20000 voxels, a width of 8..=20000")));
        }
        if !(1..=8).contains(&s.peaks.unwrap_or(3)) {
            return Err(SceneError::validation(format!("{w}.peaks: 1..=8")));
        }
        stand_spire(&mut data[..expected], spec, s, k as u32);
    }

    // Build min/max pyramid
    let mut at = expected;
    let mut from = 0usize;
    let mut from_max = 0usize;
    let mut w2 = nx;
    let mut d2 = nz;
    while w2 > 1 || d2 > 1 {
        let wn = (w2 + 1) >> 1;
        let dn = (d2 + 1) >> 1;
        let n = wn * dn;
        for t in 0..n {
            data[at + t] = f32::INFINITY;
            data[at + n + t] = f32::NEG_INFINITY;
        }
        for j in 0..d2 {
            for i in 0..w2 {
                let t = (i >> 1) + wn * (j >> 1);
                data[at + t] = data[at + t].min(data[from + i + w2 * j]);
                data[at + n + t] = data[at + n + t].max(data[from_max + i + w2 * j]);
            }
        }
        from = at;
        from_max = at + n;
        at += 2 * n;
        w2 = wn;
        d2 = dn;
    }

    // Build slope grid + max pyramid
    let added = spec.mode.unwrap_or(HeightmapMode::Add) != HeightmapMode::Replace;
    for j in 0..nz {
        for i in 0..nx {
            let v = data[i + nx * j];
            let mut m = 0.0f32;
            if i + 1 < nx {
                m = m.max((data[i + 1 + nx * j] - v).abs());
            }
            if j + 1 < nz {
                m = m.max((data[i + nx * (j + 1)] - v).abs());
            }
            if added && (i == 0 || j == 0 || i == nx - 1 || j == nz - 1) {
                m = m.max(v.abs());
            }
            data[slopes + i + nx * j] = m;
        }
    }
    at = slopes + expected;
    from = slopes;
    w2 = nx;
    d2 = nz;
    while w2 > 1 || d2 > 1 {
        let wn = (w2 + 1) >> 1;
        let dn = (d2 + 1) >> 1;
        for j in 0..d2 {
            for i in 0..w2 {
                let t = at + (i >> 1) + wn * (j >> 1);
                data[t] = data[t].max(data[from + i + w2 * j]);
            }
        }
        from = at;
        at += wn * dn;
        w2 = wn;
        d2 = dn;
    }

    if added && (spec.outside.is_some() || spec.roughness.is_some()) {
        return Err(SceneError::validation(format!("{w}: 'outside' and 'roughness' go with mode 'replace'")));
    }
    let (border, rough) = edge_and_noise(spec)?;

    Ok(Some(HeightGrid {
        shape: spec.shape.unwrap_or_default(),
        border,
        rough,
        tiles: None,
        level: 0,
        long: [nx, nz].map(|n| (n as i32 - 1) * spec.step),
        x0: spec.origin[0],
        z0: spec.origin[1],
        step: spec.step,
        nx,
        nz,
        replace: !added,
        data,
        pyramid: expected,
        slopes,
    }))
}

/// The border of a `replace` map (its height, how far out it is reached) and the fine noise over it, as the GPU holds them.
fn edge_and_noise(spec: &HeightmapSpec) -> Result<(Option<(f64, f64)>, f64), SceneError> {
    let w = "terrain.heightmap";
    let border = match &spec.outside {
        None => None,
        Some(b) => {
            let fade = b.fade.unwrap_or(500.0);
            if !(b.height.is_finite() && fade.is_finite() && fade >= 1.0) {
                return Err(SceneError::validation(format!("{w}.outside: a finite height, a fade of 1 voxel or more")));
            }
            Some((b.height as f32 as f64, fade as f32 as f64))
        }
    };
    let rough = spec.roughness.unwrap_or(0.0);
    if !(0.0..=1000.0).contains(&rough) {
        return Err(SceneError::validation(format!("{w}.roughness: 0..=1000 voxels")));
    }
    Ok((border, rough as f32 as f64))
}

/// The map of a relief the game gives: its nodes read from its tiles.
fn given_grid(spec: &HeightmapSpec, given: &Given) -> Result<HeightGrid, SceneError> {
    let w = "terrain.heightmap";
    if spec.mode != Some(HeightmapMode::Replace) {
        return Err(SceneError::validation(format!("{w}: a given relief goes with mode 'replace'")));
    }
    if spec.heights.is_some() || spec.file.is_some() || spec.raw_f32.is_some() || spec.scale.is_some() || spec.spires.is_some() {
        return Err(SceneError::validation(format!("{w}: a given relief has its own heights: no 'heights', 'file', 'scale' nor 'spires'")));
    }
    let tiles = MapTiles::new(Arc::clone(&given.0))?;
    let nodes = tiles.nodes().map(|n| n as usize);
    if given.0.extent()[0] != spec.origin || given.0.step() != spec.step || nodes != spec.size {
        return Err(SceneError::validation(format!("{w}: not the origin, the step and the size of the relief given")));
    }
    let (border, rough) = edge_and_noise(spec)?;
    Ok(HeightGrid {
        shape: spec.shape.unwrap_or_default(),
        border,
        rough,
        x0: spec.origin[0],
        z0: spec.origin[1],
        step: spec.step,
        nx: nodes[0],
        nz: nodes[1],
        replace: true,
        data: Vec::new(),
        pyramid: 0,
        slopes: 0,
        level: 0,
        long: tiles.nodes().map(|n| (n - 1) * spec.step),
        tiles: Some(Arc::new(tiles)),
    })
}

#[inline]
fn grid_node(g: &HeightGrid, i: i32, j: i32) -> f64 {
    let nx = g.nx as i32;
    let nz = g.nz as i32;
    let (ci, cj) = if i < 0 || j < 0 || i >= nx || j >= nz {
        if !g.replace {
            return 0.0;
        }
        (i.clamp(0, nx - 1), j.clamp(0, nz - 1))
    } else {
        (i, j)
    };
    match &g.tiles {
        None => g.data[ci as usize + g.nx * cj as usize] as f64,
        Some(t) => t.around(g.level, ci, cj, |h, at| h[at] as f64),
    }
}

#[inline]
fn nearest_node(w: i64, w0: i64, step: i64) -> i32 {
    (2 * (w - w0) + step).div_euclid(2 * step) as i32
}

/// The map's height at world voxel `(wx, wz)`: by its quadratic B-spline (exact on flat regions) or as its shape says, then beyond its
/// edge its border's.
#[inline]
pub fn grid_at(g: &HeightGrid, wx: f64, wz: f64) -> f64 {
    let h = match g.shape {
        HeightmapShape::Smooth => spline_at(g, wx, wz),
        shape => straight_at(g, wx, wz, shape == HeightmapShape::Facets),
    };
    match g.border {
        None => h,
        Some((to, fade)) => {
            let over = |w: f64, w0: i32, long: i32| (w0 as f64 - w).max(w - (w0 as f64 + long as f64)).max(0.0);
            let (dx, dz) = (over(wx, g.x0, g.long[0]), over(wz, g.z0, g.long[1]));
            if dx == 0.0 && dz == 0.0 {
                return h;
            }
            let t = ((dx * dx + dz * dz).sqrt() / fade).min(1.0);
            h + (to - h) * (t * t * (3.0 - 2.0 * t))
        }
    }
}

/// Straight between the map's nodes: along its axes, or over two flat triangles a cell, their shared side turned from a cell to the next.
fn straight_at(g: &HeightGrid, wx: f64, wz: f64, facets: bool) -> f64 {
    let ux = (wx - g.x0 as f64) / g.step as f64;
    let uz = (wz - g.z0 as f64) / g.step as f64;
    let (i, j) = (ux.floor() as i32, uz.floor() as i32);
    let (fx, fz) = (ux - i as f64, uz - j as f64);
    let (a, b, c, d) = match &g.tiles {
        // (the four in one tile)
        Some(t) if i >= 0 && j >= 0 && i < g.nx as i32 && j < g.nz as i32 => {
            t.around(g.level, i, j, |h, at| (h[at] as f64, h[at + 1] as f64, h[at + TILE_SIDE] as f64, h[at + TILE_SIDE + 1] as f64))
        }
        _ => (grid_node(g, i, j), grid_node(g, i + 1, j), grid_node(g, i, j + 1), grid_node(g, i + 1, j + 1)),
    };
    if !facets {
        let (p, q) = (a + (b - a) * fx, c + (d - c) * fx);
        return p + (q - p) * fz;
    }
    if (i + j) & 1 == 0 {
        // (its side from b to c)
        if fx + fz <= 1.0 { a + (b - a) * fx + (c - a) * fz } else { d + (c - d) * (1.0 - fx) + (b - d) * (1.0 - fz) }
    } else if fx >= fz {
        a + (b - a) * fx + (d - b) * fz
    } else {
        a + (d - c) * fx + (c - a) * fz
    }
}

#[inline]
fn spline_at(g: &HeightGrid, wx: f64, wz: f64) -> f64 {
    let ux = (wx - g.x0 as f64) / g.step as f64;
    let uz = (wz - g.z0 as f64) / g.step as f64;
    let i = (ux + 0.5).floor() as i32;
    let j = (uz + 0.5).floor() as i32;
    if !g.replace && (i + 1 < 0 || j + 1 < 0 || i - 1 >= g.nx as i32 || j - 1 >= g.nz as i32) {
        return 0.0;
    }
    match &g.tiles {
        // (the nine in one tile)
        Some(t) if i >= 0 && j >= 0 && i < g.nx as i32 && j < g.nz as i32 => {
            t.around(g.level, i, j, |h, at| spline(ux - i as f64, uz - j as f64, |di, dj| h[(at as i32 + di + TILE_SIDE as i32 * dj) as usize] as f64))
        }
        _ => spline(ux - i as f64, uz - j as f64, |di, dj| grid_node(g, i + di, j + dj)),
    }
}

/// The spline `(dx, dz)` away from a node, by the nine about it.
#[inline(always)]
fn spline(dx: f64, dz: f64, node: impl Fn(i32, i32) -> f64) -> f64 {
    let ax = 0.5 * (0.5 - dx) * (0.5 - dx);
    let bx = 0.75 - dx * dx;
    let cx = 0.5 * (0.5 + dx) * (0.5 + dx);
    let az = 0.5 * (0.5 - dz) * (0.5 - dz);
    let bz = 0.75 - dz * dz;
    let cz = 0.5 * (0.5 + dz) * (0.5 + dz);
    let c = node(0, 0);
    c + az * (ax * (node(-1, -1) - c) + bx * (node(0, -1) - c) + cx * (node(1, -1) - c))
        + bz * (ax * (node(-1, 0) - c) + cx * (node(1, 0) - c))
        + cz * (ax * (node(-1, 1) - c) + bx * (node(0, 1) - c) + cx * (node(1, 1) - c))
}

/// Conservative `[min, max, max_slope]` over voxel columns `[x0, x1] × [z0, z1]`. (A given relief's slope is not told: it is read of maps added
/// to the noises alone.)
pub fn grid_range(g: &HeightGrid, x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 3] {
    range_of(g, x0, x1, z0, z1, true)
}

/// [`grid_range`] of the surface this grid reads alone: of a given relief read coarsely, not of what its finer levels may have besides, which may stand
/// hundreds of metres away at the foot of a cliff.
pub fn grid_range_here(g: &HeightGrid, x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 3] {
    range_of(g, x0, x1, z0, z1, false)
}

fn range_of(g: &HeightGrid, x0: f64, x1: f64, z0: f64, z1: f64, finer: bool) -> [f64; 3] {
    let r0 = nearest_node(x0.floor() as i64, g.x0 as i64, g.step as i64) - 1;
    let r1 = nearest_node(x1.ceil() as i64, g.x0 as i64, g.step as i64) + 1;
    let q0 = nearest_node(z0.floor() as i64, g.z0 as i64, g.step as i64) - 1;
    let q1 = nearest_node(z1.ceil() as i64, g.z0 as i64, g.step as i64) + 1;
    let nx = g.nx as i32;
    let nz = g.nz as i32;
    if !g.replace && (r1 < 0 || q1 < 0 || r0 >= nx || q0 >= nz) {
        return [0.0, 0.0, 0.0];
    }
    let a0 = r0.clamp(0, nx - 1);
    let a1 = r1.clamp(0, nx - 1);
    let b0 = q0.clamp(0, nz - 1);
    let b1 = q1.clamp(0, nz - 1);
    if let Some(t) = &g.tiles {
        let [mn, mx] = past_the_edge(g, t.range(g.level, [a0, b0], [a1, b1], finer), x0, x1, z0, z1);
        return [mn, mx + g.rough, f64::INFINITY];
    }
    let mut lvl = 0u32;
    while (a1 >> lvl) - (a0 >> lvl) > 1 || (b1 >> lvl) - (b0 >> lvl) > 1 {
        lvl += 1;
    }
    let mut at = 0usize;
    let mut sl = g.slopes;
    let mut w = g.nx;
    let mut d = g.nz;
    let mut n = 0usize;
    if lvl > 0 {
        at = g.pyramid;
        sl += g.nx * g.nz;
        for l in 1..=lvl {
            w = (w + 1) >> 1;
            d = (d + 1) >> 1;
            if l < lvl {
                at += 2 * w * d;
                sl += w * d;
            }
        }
        n = w * d;
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut dm = 0.0f64;
    for j in (b0 >> lvl)..=(b1 >> lvl) {
        for i in (a0 >> lvl)..=(a1 >> lvl) {
            let idx = i as usize + w * j as usize;
            mn = mn.min(g.data[at + idx] as f64);
            mx = mx.max(g.data[at + n + idx] as f64);
            dm = dm.max(g.data[sl + idx] as f64);
        }
    }
    if !g.replace && (r0 < 0 || q0 < 0 || r1 >= nx || q1 >= nz) {
        mn = mn.min(0.0);
        mx = mx.max(0.0);
    }
    [mn, mx] = past_the_edge(g, [mn, mx], x0, x1, z0, z1);
    [mn, mx + g.rough, dm / g.step as f64]
}

/// The bounds of a box, its border's height with them where it goes past the map's edge.
fn past_the_edge(g: &HeightGrid, [mn, mx]: [f64; 2], x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 2] {
    match g.border {
        Some((to, _)) if x0 < g.x0 as f64 || z0 < g.z0 as f64 || x1 > (g.x0 + g.long[0]) as f64 || z1 > (g.z0 + g.long[1]) as f64 => {
            [mn.min(to), mx.max(to)]
        }
        _ => [mn, mx],
    }
}
