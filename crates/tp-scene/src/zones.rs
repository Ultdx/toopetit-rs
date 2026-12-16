//! Terrain zones (Phase 39.8 & 41.7): 2D signed-distance, grid, or slope masks rasterized into
//! compact `u8` grids with min/max pyramids for conservative node culling and GPU upload.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use tp_math::{hypot2, rule_hash};

use crate::guides::GuideTiles;
use crate::map_tiles::{MapTiles, ZONE_STRIDE};
use crate::error::SceneError;

/// Zones a scene may have.
pub const MAX_ZONES: usize = 64;
/// Those the displacement makes for itself at most, four a recipe, then all of them (the GPU's uniform holds as many).
const MADE_ZONES: usize = 4 * crate::displacement::MAX_RECIPES;
pub const ALL_ZONES: usize = MAX_ZONES + MADE_ZONES;
pub const ZONE_NODES: usize = 1 << 22;

/// Binary or inline normalized grid backing a `ZoneSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneGridSpec {
    pub origin: [i32; 2],
    pub size: [usize; 2],
    #[serde(default)]
    pub values: Option<Vec<f64>>,
    #[serde(default)]
    pub file: Option<String>,
    /// Populated by `load_scene` when `file` is resolved into raw `u8` bytes.
    #[serde(skip)]
    pub raw_bytes: Option<Arc<[u8]>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneSlopeSpec {
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub soft: Option<f64>,
    #[serde(default)]
    pub span: Option<f64>,
    /// How far the zone goes on past the ground that is this steep (voxels, 32 of its cells at most; default 0): the flats within a cliff
    /// less than twice as wide are in it, and its brink.
    #[serde(default)]
    pub grow: Option<f64>,
}

/// A band along a shore: the voxel columns within `within` voxels of the line where the relief crosses `level` (voxels over the terrain's
/// origin), on both sides, fading out over `soft` voxels more (default its zone's cell).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZoneShoreSpec {
    pub level: f64,
    pub within: f64,
    #[serde(default)]
    pub soft: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZoneSpec {
    pub id: String,
    #[serde(default, rename = "box")]
    pub box_: Option<[f64; 4]>,
    #[serde(default)]
    pub polygon: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub path: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub r#loop: Option<bool>,
    #[serde(default)]
    pub transition: Option<f64>,
    #[serde(default)]
    pub cell: Option<i32>,
    #[serde(default)]
    pub dither: Option<f64>,
    #[serde(default)]
    pub grid: Option<ZoneGridSpec>,
    /// Only where the relief is this steep, within its shape.
    #[serde(default)]
    pub slope: Option<ZoneSlopeSpec>,
    /// Only near the line where the relief crosses a level (the sea's shore), within its shape.
    #[serde(default)]
    pub shore: Option<ZoneShoreSpec>,
    /// Zones taken out of it (paths, landings): its weight times what each leaves.
    #[serde(default)]
    pub outside: Option<Vec<String>>,
}

// Custom serde rename for `box` field without breaking deny_unknown_fields:
// Wait: serde `#[serde(rename = "box")]` works directly! Let's use `ZoneSpec` with rename on `r#box`.

/// GPU-compatible 8-word header per zone (`2 × vec4<i32>` in `terrain-gen.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq, Eq)]
pub struct GpuZoneHead {
    pub x0: i32,
    pub z0: i32,
    pub nx: i32,
    pub nz: i32,
    pub cell: i32,
    pub offset: i32,
    pub dither_step: i32,
    pub pyramid_offset: i32,
}

const _: () = assert!(std::mem::size_of::<GpuZoneHead>() == 32);

#[derive(Debug, Clone)]
pub struct SlopeZoneEntry {
    pub index: usize,
    pub spec: ZoneSpec,
    /// Its shape's own weight at each node, but for a box, whose nodes are in or out of it.
    shape: Option<Vec<u8>>,
}

/// Compiled terrain zone grids and min/max pyramids (CPU + GPU shared layout).
#[derive(Debug, Clone, Default)]
pub struct ZoneMaps {
    pub ids: Vec<String>,
    pub slopes: Vec<SlopeZoneEntry>,
    pub slopes_made: bool,
    pub heads: Vec<GpuZoneHead>,
    /// (held once for the maps read at each scale)
    pub bytes: Arc<Vec<u8>>,
    /// The given relief whose zones are among these: their heads' `offset` is `-1 - ` their index in it, their weights in its tiles.
    pub given: Option<Arc<MapTiles>>,
    /// What the displacement makes of these zones for itself, counted after them.
    pub guides: Option<Arc<GuideTiles>>,
    /// The level of these tiles read: a column's place among their nodes is halved as many times, the cell of a head stays level 0's.
    pub level: u32,
}

impl ZoneMaps {
    pub fn empty() -> Self {
        Self {
            ids: Vec::new(),
            slopes: Vec::new(),
            slopes_made: true,
            heads: Vec::new(),
            bytes: Arc::default(),
            given: None,
            guides: None,
            level: 0,
        }
    }

    /// The zones of a given relief added to the scene's, its map's grid `g` read by tiles.
    pub fn give(&mut self, g: &crate::heightmap::HeightGrid) -> Result<(), SceneError> {
        let Some(tiles) = &g.tiles else { return Ok(()) };
        let names = tiles.source().zones();
        if self.ids.len() + names.len() > MAX_ZONES {
            return Err(SceneError::validation(format!("terrain.zones: at most {MAX_ZONES} zones allowed, the given relief's {} with them", names.len())));
        }
        let cell = ZONE_STRIDE * g.step;
        for (k, id) in names.iter().enumerate() {
            if id.is_empty() || self.index_of(id).is_some() {
                return Err(SceneError::validation(format!("terrain.zones: the given relief's zone '{id}' has no name, or the name of another")));
            }
            self.heads.push(GpuZoneHead {
                x0: g.x0,
                z0: g.z0,
                nx: (g.nx as i32 - 1) / ZONE_STRIDE + 1,
                nz: (g.nz as i32 - 1) / ZONE_STRIDE + 1,
                cell,
                offset: -1 - k as i32,
                dither_step: dither_step(None, cell),
                pyramid_offset: -1,
            });
            self.ids.push(id.clone());
        }
        self.given = Some(Arc::clone(tiles));
        Ok(())
    }

    /// The zones read with the map's grid `g`, where its level is another one than theirs.
    pub fn at_level_of(&self, g: &crate::heightmap::HeightGrid) -> Option<ZoneMaps> {
        (self.given.is_some() && g.level != self.level).then(|| {
            let mut maps = ZoneMaps { level: g.level, ..self.clone() };
            for h in maps.heads.iter_mut().filter(|h| h.offset < 0) {
                (h.nx, h.nz) = ((g.nx as i32 - 1) / ZONE_STRIDE + 1, (g.nz as i32 - 1) / ZONE_STRIDE + 1);
            }
            maps
        })
    }

    /// How many times a column's place is halved before it is looked for among zone `h`'s nodes.
    #[inline]
    fn halved(&self, h: &GpuZoneHead) -> u32 {
        if h.offset < 0 { self.level } else { 0 }
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.ids.iter().position(|s| s == id)
    }

    /// Raw `i32` header slice (`8` words per zone) for GPU upload.
    pub fn head_words(&self) -> &[i32] {
        bytemuck::cast_slice(&self.heads)
    }
}

fn signed_distance(s: &ZoneSpec, x: f64, z: f64) -> f64 {
    if let Some([x0, z0, x1, z1]) = s.box_ {
        let dx = (x0 - x).max(x - x1);
        let dz = (z0 - z).max(z - z1);
        let out = hypot2(dx.max(0.0), dz.max(0.0));
        return if out > 0.0 { out } else { dx.max(dz) };
    }
    let is_poly = s.polygon.is_some();
    let pts = s.polygon.as_deref().or(s.path.as_deref()).unwrap_or(&[]);
    let closed = is_poly || s.r#loop.unwrap_or(false);
    let n = pts.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    let mut best = f64::INFINITY;
    let mut inside = false;
    for i in 0..segs {
        let [ax, az] = pts[i];
        let [bx, bz] = pts[(i + 1) % n];
        let ex = bx - ax;
        let ez = bz - az;
        let l2 = ex * ex + ez * ez;
        let t = if l2 > 0.0 {
            (((x - ax) * ex + (z - az) * ez) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = hypot2(x - ax - t * ex, z - az - t * ez);
        if d < best {
            best = d;
        }
        if is_poly && ((az > z) != (bz > z)) && x < ax + ((z - az) * ex) / ez {
            inside = !inside;
        }
    }
    if is_poly {
        if inside { -best } else { best }
    } else {
        best - s.width.unwrap_or(0.0) * 0.5
    }
}

fn write_grid(bytes: &mut [u8], head: &GpuZoneHead, g: &[u8]) {
    let nx = head.nx as usize;
    let nz = head.nz as usize;
    let off = head.offset as usize;
    bytes[off..off + g.len()].copy_from_slice(g);
    let mut mn = g.to_vec();
    let mut mx = g.to_vec();
    let mut lw = nx;
    let mut ld = nz;
    let mut at = head.pyramid_offset as usize;
    while lw > 1 || ld > 1 {
        let w2 = (lw + 1) >> 1;
        let d2 = (ld + 1) >> 1;
        let mut a = vec![255u8; w2 * d2];
        let mut b = vec![0u8; w2 * d2];
        for j in 0..ld {
            for i in 0..lw {
                let t = (i >> 1) + w2 * (j >> 1);
                let idx = i + lw * j;
                a[t] = a[t].min(mn[idx]);
                b[t] = b[t].max(mx[idx]);
            }
        }
        let len = a.len();
        bytes[at..at + len].copy_from_slice(&a);
        bytes[at + len..at + 2 * len].copy_from_slice(&b);
        at += 2 * len;
        mn = a;
        mx = b;
        lw = w2;
        ld = d2;
    }
}

/// What a zone's `dither` (default 0.25) adds to its weight, times its cell's area, for each 256th of a column's draw.
fn dither_step(dither: Option<f64>, cell: i32) -> i32 {
    ((dither.unwrap_or(0.25) * 255.0 * (cell as f64) * (cell as f64)) / 256.0).round() as i32
}

/// Validate and build `ZoneMaps` from terrain `zones` specifications.
pub fn build_zone_maps(list: Option<&[ZoneSpec]>) -> Result<ZoneMaps, SceneError> {
    let Some(list) = list else {
        return Ok(ZoneMaps::empty());
    };
    if list.len() > MAX_ZONES {
        return Err(SceneError::validation(format!(
            "terrain.zones: at most {MAX_ZONES} zones allowed"
        )));
    }
    let mut grids: Vec<Option<Vec<u8>>> = Vec::with_capacity(list.len());
    let mut heads: Vec<GpuZoneHead> = Vec::with_capacity(list.len());
    let mut ids: Vec<String> = Vec::with_capacity(list.len());
    let mut seen = FxHashSet::default();
    let mut slopes: Vec<SlopeZoneEntry> = Vec::new();
    let mut offset = 0usize;

    for (k, s) in list.iter().enumerate() {
        let w = format!("terrain.zones[{k}]");
        if s.id.is_empty() {
            return Err(SceneError::validation(format!("{w}: id is required")));
        }
        if !seen.insert(s.id.as_str()) {
            return Err(SceneError::validation(format!(
                "{w}: duplicate zone id '{}'",
                s.id
            )));
        }
        let shapes = usize::from(s.box_.is_some())
            + usize::from(s.polygon.is_some())
            + usize::from(s.path.is_some())
            + usize::from(s.grid.is_some());
        if shapes != 1 {
            return Err(SceneError::validation(format!(
                "{w}: specify exactly one of box, polygon, path, or grid"
            )));
        }
        if let Some(ref q) = s.slope {
            if q.above.is_none() && q.below.is_none() {
                return Err(SceneError::validation(format!(
                    "{w}.slope: 'above' or 'below' is required"
                )));
            }
            for (name, val) in [
                ("above", q.above),
                ("below", q.below),
                ("soft", q.soft),
                ("span", q.span),
                ("grow", q.grow),
            ] {
                if let Some(v) = val {
                    if !v.is_finite() || v < 0.0 {
                        return Err(SceneError::validation(format!(
                            "{w}.slope.{name}: expected a non-negative finite number"
                        )));
                    }
                }
            }
        }
        if s.slope.as_ref().and_then(|q| q.grow).is_some_and(|v| v > 32.0 * s.cell.unwrap_or(50) as f64) {
            return Err(SceneError::validation(format!("{w}.slope.grow: 32 of its cells at most")));
        }
        if let Some(ref q) = s.shore {
            if s.slope.is_some() {
                return Err(SceneError::validation(format!("{w}: 'slope' or 'shore', not both")));
            }
            if !(q.level.is_finite() && q.within >= 0.0 && q.within.is_finite() && q.soft.is_none_or(|v| v.is_finite() && v > 0.0)) {
                return Err(SceneError::validation(format!("{w}.shore: a finite level, within 0 or more voxels, soft over 0")));
            }
        }
        let by_relief = s.slope.is_some() || s.shore.is_some();
        if let Some(ref g) = s.grid {
            if g.size[0] < 2 || g.size[1] < 2 {
                return Err(SceneError::validation(format!(
                    "{w}.grid.size: at least 2 nodes per axis"
                )));
            }
            let expected = g.size[0] * g.size[1];
            if let Some(ref raw) = g.raw_bytes {
                if raw.len() != expected {
                    return Err(SceneError::validation(format!(
                        "{w}.grid: expected {expected} bytes, got {}",
                        raw.len()
                    )));
                }
            } else if let Some(ref vals) = g.values {
                if vals.len() != expected
                    || !vals.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                {
                    return Err(SceneError::validation(format!(
                        "{w}.grid.values: expected {expected} values in 0..=1"
                    )));
                }
            } else if let Some(ref f) = g.file {
                return Err(SceneError::validation(format!(
                    "{w}.grid.file: '{f}' not resolved (load through load_scene)"
                )));
            } else {
                return Err(SceneError::validation(format!(
                    "{w}.grid: values or file required"
                )));
            }
        }
        if let Some([x0, z0, x1, z1]) = s.box_ {
            if !([x0, z0, x1, z1].iter().all(|v| v.is_finite()) && x1 > x0 && z1 > z0) {
                return Err(SceneError::validation(format!(
                    "{w}.box: expected [x0, z0, x1, z1] with x1 > x0 and z1 > z0"
                )));
            }
        }
        if let Some(ref poly) = s.polygon {
            if poly.len() < 3 || !poly.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                return Err(SceneError::validation(format!(
                    "{w}.polygon: at least 3 finite [x, z] points required"
                )));
            }
        }
        if let Some(ref path) = s.path {
            let width = s.width.unwrap_or(0.0);
            if path.len() < 2
                || !path.iter().all(|p| p[0].is_finite() && p[1].is_finite())
                || !(width.is_finite() && width > 0.0)
            {
                return Err(SceneError::validation(format!(
                    "{w}.path: at least 2 finite [x, z] points and positive width required"
                )));
            }
        }

        let t_width = s.transition.unwrap_or(200.0);
        let cell = s.cell.unwrap_or(50);
        if !(t_width.is_finite() && t_width > 0.0) {
            return Err(SceneError::validation(format!(
                "{w}.transition: expected positive width in voxels"
            )));
        }
        if !(4..=1024).contains(&cell) {
            return Err(SceneError::validation(format!(
                "{w}.cell: expected integer from 4 to 1024 voxels"
            )));
        }
        if let Some(d) = s.dither {
            if !(d.is_finite() && (0.0..=1.0).contains(&d)) {
                return Err(SceneError::validation(format!(
                    "{w}.dither: expected value in 0..=1"
                )));
            }
        }

        let (x0, z0, nx, nz) = if let Some(ref g) = s.grid {
            (g.origin[0], g.origin[1], g.size[0], g.size[1])
        } else {
            let (min_x, max_x, min_z, max_z) = if let Some([bx0, bz0, bx1, bz1]) = s.box_ {
                (bx0, bx1, bz0, bz1)
            } else {
                let pts = s.polygon.as_deref().or(s.path.as_deref()).unwrap();
                let mut mx0 = f64::INFINITY;
                let mut mx1 = f64::NEG_INFINITY;
                let mut mz0 = f64::INFINITY;
                let mut mz1 = f64::NEG_INFINITY;
                for &[px, pz] in pts {
                    mx0 = mx0.min(px);
                    mx1 = mx1.max(px);
                    mz0 = mz0.min(pz);
                    mz1 = mz1.max(pz);
                }
                (mx0, mx1, mz0, mz1)
            };
            let pad = if by_relief && s.box_.is_some() {
                0.0
            } else {
                t_width * 0.5 + s.width.unwrap_or(0.0) * 0.5 + cell as f64
            };
            let cf = cell as f64;
            let x0 = ((min_x - pad) / cf).floor() as i32 * cell;
            let z0 = ((min_z - pad) / cf).floor() as i32 * cell;
            let nx = (((max_x + pad - x0 as f64) / cf).ceil() as usize) + 1;
            let nz = (((max_z + pad - z0 as f64) / cf).ceil() as usize) + 1;
            (x0, z0, nx, nz)
        };

        if nx * nz > ZONE_NODES {
            return Err(SceneError::validation(format!(
                "{w}: grid has {nx} x {nz} nodes (max {ZONE_NODES}); increase cell size"
            )));
        }

        let own = if let Some(ref grid) = s.grid {
            if let Some(ref raw) = grid.raw_bytes {
                Some(raw.to_vec())
            } else {
                let vals = grid.values.as_ref().unwrap();
                Some(
                    vals.iter()
                        .map(|&v| (255.0 * v).round().clamp(0.0, 255.0) as u8)
                        .collect(),
                )
            }
        } else if by_relief && s.box_.is_some() {
            None
        } else {
            let mut buf = vec![0u8; nx * nz];
            for j in 0..nz {
                for i in 0..nx {
                    let sd = signed_distance(s, (x0 + i as i32 * cell) as f64, (z0 + j as i32 * cell) as f64);
                    let v = (255.0 * (0.5 - sd / t_width)).round().clamp(0.0, 255.0) as u8;
                    buf[i + nx * j] = v;
                }
            }
            Some(buf)
        };
        let g = if by_relief {
            slopes.push(SlopeZoneEntry {
                index: k,
                spec: s.clone(),
                shape: own,
            });
            None
        } else {
            own
        };

        let mut pyr_size = 0usize;
        let mut lw = nx;
        let mut ld = nz;
        while lw > 1 || ld > 1 {
            lw = (lw + 1) >> 1;
            ld = (ld + 1) >> 1;
            pyr_size += 2 * lw * ld;
        }
        let pyramid = (nx * nz + 3) & !3;
        let dither_step = dither_step(s.dither, cell);
        heads.push(GpuZoneHead {
            x0,
            z0,
            nx: nx as i32,
            nz: nz as i32,
            cell,
            offset: offset as i32,
            dither_step,
            pyramid_offset: (offset + pyramid) as i32,
        });
        grids.push(g);
        ids.push(s.id.clone());
        offset += pyramid + ((pyr_size + 3) & !3);
    }

    let mut bytes = vec![0u8; offset];
    for (k, g) in grids.into_iter().enumerate() {
        if let Some(buf) = g {
            write_grid(&mut bytes, &heads[k], &buf);
        }
    }
    let slopes_made = slopes.is_empty();
    let mut maps = ZoneMaps {
        ids,
        slopes,
        slopes_made,
        heads,
        bytes: Arc::new(bytes),
        given: None,
        guides: None,
        level: 0,
    };
    for (k, s) in list.iter().enumerate() {
        for id in s.outside.iter().flatten() {
            let w = format!("terrain.zones[{k}].outside");
            match list.iter().position(|o| o.id == *id) {
                None => return Err(SceneError::validation(format!("{w}: unknown zone '{id}'"))),
                Some(o) if o == k || list[o].slope.is_some() || list[o].shore.is_some() || list[o].outside.is_some() => {
                    return Err(SceneError::validation(format!("{w}: '{id}' must be a plain zone (no slope, no shore, no 'outside')")));
                }
                Some(_) => {}
            }
        }
        // (a zone by its slope: once it is made)
        if s.outside.is_some() && s.slope.is_none() && s.shore.is_none() {
            let head = maps.heads[k];
            let at = head.offset as usize;
            let mut g = maps.bytes[at..at + (head.nx * head.nz) as usize].to_vec();
            take_out(&maps, s, &head, &mut g);
            write_grid(Arc::make_mut(&mut maps.bytes).as_mut_slice(), &head, &g);
        }
    }
    Ok(maps)
}

/// A shore's band over a zone's nodes: each one's distance to the line between two nodes on either side of the level, as the two passes of
/// a chamfer give it (within 4 %).
/// `f` of each of `n` nodes of a zone's grid, in their order, on all threads: each reads the relief, millions of times for a landscape's.
pub(crate) fn each_node<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        (0..n).into_par_iter().with_min_len(512).map(|k| f(k)).collect()
    }
    #[cfg(target_arch = "wasm32")]
    (0..n).map(f).collect()
}

fn shore_band(head: &GpuZoneHead, q: &ZoneShoreSpec, height: impl Fn(f64, f64) -> f64 + Sync) -> Vec<u8> {
    let (nx, nz, cell) = (head.nx as usize, head.nz as usize, head.cell as f64);
    let h = each_node(nx * nz, |k| height(head.x0 as f64 + (k % nx) as f64 * cell, head.z0 as f64 + (k / nx) as f64 * cell) - q.level);
    let mut d = vec![f64::INFINITY; nx * nz];
    for k in 0..nx * nz {
        let (i, j) = (k % nx, k / nx);
        for (o, there) in [(k.wrapping_sub(1), i > 0), (k + 1, i + 1 < nx), (k.wrapping_sub(nx), j > 0), (k + nx, j + 1 < nz)] {
            if there && (h[k] < 0.0) != (h[o] < 0.0) {
                d[k] = d[k].min(cell * h[k].abs() / (h[k].abs() + h[o].abs()).max(1e-9));
            }
        }
    }
    let far = cell * std::f64::consts::SQRT_2;
    for back in [false, true] {
        for n in 0..nx * nz {
            let k = if back { nx * nz - 1 - n } else { n };
            let (i, j) = ((k % nx) as i32, (k / nx) as i32);
            for (di, dj, step) in [(-1, 0, cell), (0, -1, cell), (-1, -1, far), (1, -1, far)] {
                let (a, b) = if back { (i - di, j - dj) } else { (i + di, j + dj) };
                if a >= 0 && b >= 0 && (a as usize) < nx && (b as usize) < nz {
                    d[k] = d[k].min(d[a as usize + nx * b as usize] + step);
                }
            }
        }
    }
    let soft = q.soft.unwrap_or(cell);
    d.iter().map(|&d| (255.0 * (1.0 - (d - q.within) / soft).clamp(0.0, 1.0)).round() as u8).collect()
}

/// A zone of its own added to the maps: a grid of `nx` by `nz` nodes of `cell` voxels, its first at `(x0, z0)`.
#[allow(clippy::too_many_arguments)]
pub fn add_zone(maps: &mut ZoneMaps, id: &str, x0: i32, z0: i32, nx: i32, nz: i32, cell: i32, g: &[u8]) -> Result<(), SceneError> {
    debug_assert!(maps.heads.len() < ALL_ZONES);
    let nodes = (nx * nz) as usize;
    let mut pyramid = 0usize;
    let (mut w, mut d) = (nx as usize, nz as usize);
    while w > 1 || d > 1 {
        (w, d) = ((w + 1) >> 1, (d + 1) >> 1);
        pyramid += 2 * w * d;
    }
    let offset = maps.bytes.len();
    let own = (nodes + 3) & !3;
    let head = GpuZoneHead { x0, z0, nx, nz, cell, offset: offset as i32, dither_step: 0, pyramid_offset: (offset + own) as i32 };
    Arc::make_mut(&mut maps.bytes).resize(offset + own + ((pyramid + 3) & !3), 0);
    write_grid(Arc::make_mut(&mut maps.bytes).as_mut_slice(), &head, g);
    maps.heads.push(head);
    maps.ids.push(id.to_string());
    Ok(())
}

/// The most of a grid's nodes within `reach` of each (its cell's side the unit).
fn grown(v: &[f64], nx: usize, nz: usize, reach: f64) -> Vec<f64> {
    let r = reach.floor() as i32;
    let disc: Vec<(i32, i32)> = (-r..=r).flat_map(|j| (-r..=r).map(move |i| (i, j))).filter(|&(i, j)| ((i * i + j * j) as f64) <= reach * reach).collect();
    (0..nx * nz)
        .map(|k| {
            let (i, j) = ((k % nx) as i32, (k / nx) as i32);
            let near = disc.iter().map(|&(a, b)| (i + a, j + b)).filter(|&(a, b)| a >= 0 && b >= 0 && (a as usize) < nx && (b as usize) < nz);
            near.map(|(a, b)| v[a as usize + nx * b as usize]).fold(0.0, f64::max)
        })
        .collect()
}

/// The zones a zone names in `outside` taken out of its nodes.
fn take_out(maps: &ZoneMaps, s: &ZoneSpec, head: &GpuZoneHead, g: &mut [u8]) {
    for o in s.outside.iter().flatten().filter_map(|id| maps.index_of(id)) {
        for (k, v) in g.iter_mut().enumerate() {
            let (i, j) = (k as i32 % head.nx, k as i32 / head.nx);
            let t = zone_weight(maps, o, (head.x0 + i * head.cell) as f64, (head.z0 + j * head.cell) as f64) as i32;
            *v = ((*v as i32 * (255 - t) + 127) / 255) as u8;
        }
    }
}

/// Populate slope-based zones in two passes: curve-referenced zones read `before_curves`, others read `after_curves`.
pub fn make_slope_zones<F1, F2>(
    maps: &mut ZoneMaps,
    before_curves: F1,
    after_curves: F2,
    curve_read_zones: Option<&FxHashSet<usize>>,
) where
    F1: Fn(f64, f64) -> f64 + Sync,
    F2: Fn(f64, f64) -> f64 + Sync,
{
    if maps.slopes_made {
        return;
    }
    let slopes = maps.slopes.clone();
    let first: Vec<&SlopeZoneEntry> = slopes
        .iter()
        .filter(|z| curve_read_zones.is_none_or(|set| set.contains(&z.index)))
        .collect();
    let then: Vec<&SlopeZoneEntry> = slopes
        .iter()
        .filter(|z| curve_read_zones.is_some_and(|set| !set.contains(&z.index)))
        .collect();

    for (use_before, list) in [(true, first), (false, then)] {
        for entry in list {
            let k = entry.index;
            let head = maps.heads[k];
            let x0 = head.x0;
            let z0 = head.z0;
            let nx = head.nx as usize;
            let nz = head.nz as usize;
            let cell = head.cell;
            if let Some(q) = &entry.spec.shore {
                let height = |x: f64, z: f64| if use_before { before_curves(x, z) } else { after_curves(x, z) };
                let mut g = shore_band(&head, q, height);
                if let Some(shape) = &entry.shape {
                    g.iter_mut().zip(shape).for_each(|(v, &s)| *v = ((*v as u32 * s as u32 + 127) / 255) as u8);
                }
                take_out(maps, &entry.spec, &head, &mut g);
                write_grid(Arc::make_mut(&mut maps.bytes).as_mut_slice(), &head, &g);
                continue;
            }
            let q = entry.spec.slope.as_ref().unwrap();
            let d = q.span.unwrap_or(cell as f64);
            let soft = q.soft.unwrap_or(0.2).max(1e-9);
            let [bx0, bz0, bx1, bz1] = entry.spec.box_.unwrap_or([f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY]);
            let within = |i: usize, j: usize| {
                let (x, z) = ((x0 + i as i32 * cell) as f64, (z0 + j as i32 * cell) as f64);
                if x < bx0 || z < bz0 || x > bx1 || z > bz1 { 0 } else { entry.shape.as_ref().map_or(255, |s| s[i + nx * j]) }
            };
            let mut share = each_node(nx * nz, |k| {
                let (i, j) = (k % nx, k / nx);
                let x = (x0 + i as i32 * cell) as f64;
                let z = (z0 + j as i32 * cell) as f64;
                if within(i, j) == 0 {
                    return 0.0;
                }
                let sample = |sx: f64, sz: f64| {
                    if use_before {
                        before_curves(sx, sz)
                    } else {
                        after_curves(sx, sz)
                    }
                };
                let slope = (sample(x + d, z) - sample(x - d, z))
                    .abs()
                    .max((sample(x, z + d) - sample(x, z - d)).abs())
                    / (2.0 * d);
                let wa = match q.above {
                    Some(a) => ((slope - a) / soft + 0.5).clamp(0.0, 1.0),
                    None => 1.0,
                };
                let wb = match q.below {
                    Some(b) => ((b - slope) / soft + 0.5).clamp(0.0, 1.0),
                    None => 1.0,
                };
                wa * wb
            });
            if let Some(grow) = q.grow.filter(|&v| v > 0.0) {
                share = grown(&share, nx, nz, grow / cell as f64);
            }
            let mut g: Vec<u8> = (0..nx * nz).map(|k| (within(k % nx, k / nx) as f64 * share[k]).round() as u8).collect();
            take_out(maps, &entry.spec, &head, &mut g);
            write_grid(Arc::make_mut(&mut maps.bytes).as_mut_slice(), &head, &g);
        }
    }
    maps.slopes_made = true;
}

#[inline]
fn zone_node(maps: &ZoneMaps, at: usize, nx: i32, nz: i32, i: i32, j: i32) -> i64 {
    if i < 0 || j < 0 || i >= nx || j >= nz {
        0
    } else {
        maps.bytes[at + i as usize + nx as usize * j as usize] as i64
    }
}

/// The four nodes of cell `(i, j)` of a given relief's zone, 0 past its edge.
fn given_cell(maps: &ZoneMaps, h: &GpuZoneHead, i: i32, j: i32) -> [i64; 4] {
    let Some(t) = &maps.given else { return [0; 4] };
    let k = (-1 - h.offset) as usize;
    let cell = |i: i32, j: i32| match &maps.guides {
        Some(g) if k >= t.zones() => g.zone_cell(maps.level, k - t.zones(), i, j),
        _ => t.zone_cell(maps.level, k, i, j),
    };
    let inside = |i: i32, j: i32| i >= 0 && j >= 0 && i < h.nx && j < h.nz;
    if inside(i, j) && inside(i + 1, j + 1) {
        return cell(i, j).map(|v| v as i64);
    }
    [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)].map(|(i, j)| if inside(i, j) { cell(i, j)[0] as i64 } else { 0 })
}

/// Conservative `[min, max]` (`0..=255`) of zone `k` over voxel columns `[x0, x1] × [z0, z1]`.
pub fn zone_span(maps: &ZoneMaps, k: usize, x0: f64, x1: f64, z0: f64, z1: f64) -> [i32; 2] {
    let h = maps.heads[k];
    let c = h.cell as f64;
    let nx = h.nx;
    let nz = h.nz;
    let far = maps.halved(&h);
    let c = c * (1u64 << far) as f64;
    let i0 = ((x0 - h.x0 as f64) / c).floor() as i32;
    let i1 = ((x1 - h.x0 as f64) / c).floor() as i32 + 1;
    let j0 = ((z0 - h.z0 as f64) / c).floor() as i32;
    let j1 = ((z1 - h.z0 as f64) / c).floor() as i32 + 1;
    let a0 = i0.max(0);
    let a1 = i1.min(nx - 1);
    let b0 = j0.max(0);
    let b1 = j1.min(nz - 1);
    let mut mn = 0i32;
    let mut mx = 0i32;
    if a0 <= a1 && b0 <= b1 {
        let mut lvl = 0u32;
        while (a1 >> lvl) - (a0 >> lvl) > 1 || (b1 >> lvl) - (b0 >> lvl) > 1 {
            lvl += 1;
        }
        if let (Some(t), true) = (&maps.given, h.offset < 0) {
            let (mut least, mut most) = (255, 0);
            let k = (-1 - h.offset) as usize;
            for j in (b0 >> lvl)..=(b1 >> lvl) {
                for i in (a0 >> lvl)..=(a1 >> lvl) {
                    let [lo, hi] = match &maps.guides {
                        Some(g) if k >= t.zones() => g.zone_block(far, k - t.zones(), lvl, i, j),
                        _ => t.zone_block(far, k, lvl, i, j),
                    };
                    (least, most) = (least.min(lo), most.max(hi));
                }
            }
            return [if a0 > i0 || a1 < i1 || b0 > j0 || b1 < j1 { 0 } else { least }, most];
        }
        let mut at = h.offset as usize;
        let mut w = nx as usize;
        let mut d = nz as usize;
        let mut n = 0usize;
        if lvl > 0 {
            at = h.pyramid_offset as usize;
            for l in 1..=lvl {
                w = (w + 1) >> 1;
                d = (d + 1) >> 1;
                if l < lvl {
                    at += 2 * w * d;
                }
            }
            n = w * d;
        }
        mn = 255;
        for j in (b0 >> lvl)..=(b1 >> lvl) {
            for i in (a0 >> lvl)..=(a1 >> lvl) {
                let idx = at + i as usize + w * j as usize;
                mn = mn.min(maps.bytes[idx] as i32);
                mx = mx.max(maps.bytes[idx + n] as i32);
            }
        }
        if a0 > i0 || a1 < i1 || b0 > j0 || b1 < j1 {
            mn = 0;
        }
    }
    [mn, mx]
}

/// Conservative zone bound over `[x0, x1] × [z0, z1]`: `2` surely inside, `0` surely outside, `1` unknown.
pub fn zone_bound(maps: &ZoneMaps, k: usize, x0: f64, x1: f64, z0: f64, z1: f64) -> i32 {
    let [mn, mx] = zone_span(maps, k, x0, x1, z0, z1);
    let h = maps.heads[k];
    let cc = (h.cell as i64) * (h.cell as i64);
    let step = h.dither_step as i64;
    if (mn as i64) * cc - 128 * step >= 128 * cc {
        2
    } else if (mx as i64) * cc + 127 * step < 128 * cc {
        0
    } else {
        1
    }
}

#[inline]
fn zone_interp_raw(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> (i64, i64, i32, i32) {
    let h = maps.heads[k];
    let c = h.cell as i64;
    let ix = wx.floor() as i32;
    let iz = wz.floor() as i32;
    let far = maps.halved(&h);
    let rx = (ix as i64 - h.x0 as i64) >> far;
    let rz = (iz as i64 - h.z0 as i64) >> far;
    let gx = rx.div_euclid(c) as i32;
    let gz = rz.div_euclid(c) as i32;
    let fx = rx - gx as i64 * c;
    let fz = rz - gz as i64 * c;
    let nx = h.nx;
    let nz = h.nz;
    let [n00, n10, n01, n11] = if h.offset < 0 {
        given_cell(maps, &h, gx, gz)
    } else {
        let at = h.offset as usize;
        [
            zone_node(maps, at, nx, nz, gx, gz),
            zone_node(maps, at, nx, nz, gx + 1, gz),
            zone_node(maps, at, nx, nz, gx, gz + 1),
            zone_node(maps, at, nx, nz, gx + 1, gz + 1),
        ]
    };
    let a = n00 * (c - fx) + n10 * fx;
    let b = n01 * (c - fx) + n11 * fx;
    let v = a * (c - fz) + b * fz;
    (v, c * c, ix, iz)
}

/// Zone `k` at a voxel column in integers: its corners' bytes interpolated (0 to 255 times the cell's area), and that area.
#[inline]
pub fn zone_raw(maps: &ZoneMaps, k: usize, x: i32, z: i32) -> (i32, i32) {
    let (v, cc, _, _) = zone_interp_raw(maps, k, x as f64, z as f64);
    (v as i32, cc as i32)
}

/// Smooth zone value in `[0, 1]` without dither.
#[inline]
pub fn zone_value(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> f64 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    v as f64 / (255.0 * cc as f64)
}

/// Integer zone weight in `0..=255` (`floor(v / C^2)`).
#[inline]
pub fn zone_weight(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> u8 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    v.div_euclid(cc) as u8
}

/// Exact probability in `[0, 1]` that `in_zone` returns true under dithered hash draws.
#[inline]
pub fn zone_chance(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> f64 {
    let (v, cc, _, _) = zone_interp_raw(maps, k, wx, wz);
    let dither = maps.heads[k].dither_step as i64;
    if dither <= 0 {
        return if v >= 128 * cc { 1.0 } else { 0.0 };
    }
    let least = ((128 * cc - v) as f64 / dither as f64).ceil();
    (128.0 - least).clamp(0.0, 256.0) / 256.0
}

/// Dithered boolean membership test for zone `k` at world column `(wx, wz)`, exact with GPU WGSL.
#[inline]
pub fn in_zone(maps: &ZoneMaps, k: usize, wx: f64, wz: f64) -> bool {
    let (v, cc, ix, iz) = zone_interp_raw(maps, k, wx, wz);
    let d = ((rule_hash(ix, iz, 0x2f6b + k as i32) & 255) as i64) - 128;
    v + d * (maps.heads[k].dither_step as i64) >= 128 * cc
}
