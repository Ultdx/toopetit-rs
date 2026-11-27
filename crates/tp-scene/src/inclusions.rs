//! Volumetric terrain inclusions (Phase 40): blobs, veins, and specks of material embedded inside
//! host terrain materials using integer lattice hashing, exact between CPU and GPU `terrain-gen`.

use serde::{Deserialize, Serialize};

use crate::error::SceneError;
use crate::zones::{ZoneMaps, zone_span, zone_weight};

pub const MAX_INCLUSIONS: usize = 8;
pub const MAX_MATTERS: usize = 8;
pub const MAX_PARTS: usize = 32;
pub const MAX_REACH: i32 = 2047;
pub const MAX_NODE_PARTS: usize = 1024;
pub const MAX_BOX_CELLS: i64 = 64;
pub const PART_WORDS: usize = 4;

const KEPT: usize = 2048;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MatterOrList {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InclusionShape {
    #[default]
    Blob,
    Vein,
    Specks,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InclusionRimSpec {
    pub matter: String,
    pub width: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InclusionSpec {
    pub matter: MatterOrList,
    pub r#in: Vec<String>,
    pub spacing: i32,
    #[serde(default)]
    pub share: Option<f64>,
    #[serde(default)]
    pub altitude: Option<[i32; 2]>,
    #[serde(default)]
    pub zone: Option<String>,
    #[serde(default)]
    pub outside: Option<String>,
    #[serde(default)]
    pub shape: Option<InclusionShape>,
    #[serde(default)]
    pub size: Option<[i32; 2]>,
    #[serde(default)]
    pub parts: Option<i32>,
    #[serde(default)]
    pub spread: Option<i32>,
    #[serde(default)]
    pub length: Option<i32>,
    #[serde(default)]
    pub rim: Option<InclusionRimSpec>,
    #[serde(default)]
    pub outcrop: Option<bool>,
    #[serde(default)]
    pub most: Option<i32>,
    #[serde(default)]
    pub seed: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct CompiledInclusion {
    pub matters: Vec<u8>,
    pub rim: u8,
    pub rim_width: i32,
    pub hosts: [u8; 256],
    pub spacing: i32,
    pub share_q: u32,
    pub low: i64,
    pub high: i64,
    pub zone: i32,
    pub outside: bool,
    /// `0` = blob, `1` = vein, `2` = specks.
    pub shape: u8,
    pub rmin: i32,
    pub rmax: i32,
    pub parts: i32,
    pub spread: i32,
    pub step: i32,
    pub outcrop: bool,
    pub most: i32,
    pub seed: i32,
    pub reach: i32,
}

/// Thread-safe (`Send + Sync`) compiled inclusion list.
#[derive(Debug, Clone)]
pub struct Inclusions {
    pub list: Vec<CompiledInclusion>,
    pub hosts: [u8; 256],
    pub most: i32,
    pub outcrop: bool,
}

/// Per-thread / per-job direct-mapped site cache + scratch buffer (avoids locks across Rayon workers).
#[derive(Debug, Clone)]
pub struct InclusionCache {
    keys: Vec<[i32; 4]>,
    kept: Vec<i32>,
    site_scratch: Vec<i32>,
}

impl Default for InclusionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl InclusionCache {
    pub fn new() -> Self {
        Self {
            keys: vec![[i32::MAX; 4]; KEPT],
            kept: vec![0; KEPT * MAX_PARTS * PART_WORDS],
            site_scratch: Vec::with_capacity(MAX_PARTS * PART_WORDS),
        }
    }
}

/// 4-integer hash matching `inclusions.ts::incHash` and `terrain-gen.wgsl`.
#[inline]
pub fn inc_hash(a: i32, b: i32, c: i32, d: i32) -> u32 {
    let mut h = (a as u32)
        .wrapping_mul(0x9e37_79b1)
        ^ (b as u32).wrapping_mul(0x85eb_ca77)
        ^ (c as u32).wrapping_mul(0xc2b2_ae3d)
        ^ (d as u32).wrapping_mul(0x27d4_eb2f);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

#[inline]
fn draw(h: u32, shift: u32, n: i32) -> i32 {
    ((((h >> shift) & 1023) as i64 * (n as i64)) >> 10) as i32
}

/// Validate and compile terrain `inclusions` specifications.
pub fn build_inclusions<F>(
    list: Option<&[InclusionSpec]>,
    mut material: F,
    zones: &ZoneMaps,
) -> Result<Option<Inclusions>, SceneError>
where
    F: FnMut(&str) -> Result<u8, SceneError>,
{
    let Some(list) = list else {
        return Ok(None);
    };
    if list.len() > MAX_INCLUSIONS {
        return Err(SceneError::validation(format!(
            "terrain.inclusions: at most {MAX_INCLUSIONS} inclusions allowed"
        )));
    }
    if list.is_empty() {
        return Ok(None);
    }

    let mut hosts_all = [0u8; 256];
    let mut out = Vec::with_capacity(list.len());
    for (i, r) in list.iter().enumerate() {
        let w = format!("terrain.inclusions[{i}]");
        let matter_names: Vec<&str> = match &r.matter {
            MatterOrList::One(s) => vec![s.as_str()],
            MatterOrList::Many(v) => v.iter().map(String::as_str).collect(),
        };
        if matter_names.is_empty() || matter_names.len() > MAX_MATTERS {
            return Err(SceneError::validation(format!(
                "{w}.matter: expected 1 to {MAX_MATTERS} material ids"
            )));
        }
        if r.r#in.is_empty() {
            return Err(SceneError::validation(format!(
                "{w}.in: expected non-empty list of host materials"
            )));
        }
        if !(8..=65536).contains(&r.spacing) {
            return Err(SceneError::validation(format!(
                "{w}.spacing: expected integer from 8 to 65536 voxels"
            )));
        }
        let share = r.share.unwrap_or(0.5);
        if !(share.is_finite() && (0.0..=1.0).contains(&share)) {
            return Err(SceneError::validation(format!(
                "{w}.share: expected value in 0..=1"
            )));
        }
        let (low, high) = if let Some([lo, hi]) = r.altitude {
            if lo < -(1 << 30) || hi > (1 << 30) || hi <= lo {
                return Err(SceneError::validation(format!(
                    "{w}.altitude: expected [low, high] integers with low < high"
                )));
            }
            (lo as i64, hi as i64)
        } else {
            (i64::MIN / 4, i64::MAX / 4)
        };
        if r.zone.is_some() && r.outside.is_some() {
            return Err(SceneError::validation(format!(
                "{w}: specify either 'zone' or 'outside', not both"
            )));
        }
        let zid = r.zone.as_deref().or(r.outside.as_deref());
        let zone = match zid {
            None => -1,
            Some(id) => zones
                .index_of(id)
                .map(|idx| idx as i32)
                .ok_or_else(|| SceneError::validation(format!("{w}: unknown zone '{id}'")))?,
        };
        let shape_enum = r.shape.unwrap_or(InclusionShape::Blob);
        let shape: u8 = match shape_enum {
            InclusionShape::Blob => 0,
            InclusionShape::Vein => 1,
            InclusionShape::Specks => 2,
        };
        let default_size = match shape {
            0 => [20, 40],
            1 => [8, 14],
            _ => [2, 4],
        };
        let size = r.size.unwrap_or(default_size);
        if size[0] < 1 || size[0] > MAX_REACH || size[1] < size[0] || size[1] > MAX_REACH {
            return Err(SceneError::validation(format!(
                "{w}.size: expected [rmin, rmax] integers in 1..={MAX_REACH}"
            )));
        }
        let default_parts = match shape {
            0 => 5,
            1 => 8,
            _ => 12,
        };
        let parts = r.parts.unwrap_or(default_parts);
        let min_parts = if shape == 1 { 2 } else { 1 };
        if parts < min_parts || parts > MAX_PARTS as i32 {
            return Err(SceneError::validation(format!(
                "{w}.parts: expected {min_parts} to {MAX_PARTS} spheres"
            )));
        }
        let spread = r.spread.unwrap_or(if shape == 2 { 60 } else { size[1] });
        if !(0..=MAX_REACH).contains(&spread) {
            return Err(SceneError::validation(format!(
                "{w}.spread: expected integer in 0..={MAX_REACH}"
            )));
        }
        let length = r.length.unwrap_or(400);
        if shape == 1 && !(1..=2 * MAX_REACH).contains(&length) {
            return Err(SceneError::validation(format!(
                "{w}.length: expected integer in 1..={}",
                2 * MAX_REACH
            )));
        }
        let (rim, rim_width) = if let Some(ref rm) = r.rim {
            if !(1..=MAX_REACH).contains(&rm.width) {
                return Err(SceneError::validation(format!(
                    "{w}.rim.width: expected integer in 1..={MAX_REACH}"
                )));
            }
            (material(&rm.matter)?, rm.width)
        } else {
            (0, 0)
        };
        let most = r.most.unwrap_or(16);
        if !matches!(most, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(SceneError::validation(format!(
                "{w}.most: expected a power of two from 1 to 64"
            )));
        }
        let step = if shape == 1 { length / (parts - 1) } else { 0 };
        let reach = if shape == 1 {
            ((parts + 1) / 2) * step + (size[0] >> 1)
        } else {
            spread
        } + size[1]
            + rim_width;
        if reach > MAX_REACH {
            return Err(SceneError::validation(format!(
                "{w}: reach {reach} exceeds maximum {MAX_REACH}"
            )));
        }
        let across = ((16 * most + 2 * reach + r.spacing - 1) / r.spacing) as i64 + 1;
        if across * across * across * (parts as i64) > MAX_NODE_PARTS as i64 {
            return Err(SceneError::validation(format!(
                "{w}: up to {} spheres per coarse node (max {MAX_NODE_PARTS})",
                across * across * across * (parts as i64)
            )));
        }

        let mut hosts = [0u8; 256];
        for h in &r.r#in {
            let m = material(h)?;
            hosts[m as usize] = 1;
            hosts_all[m as usize] = 1;
        }
        let mut matters = Vec::with_capacity(matter_names.len());
        for m in matter_names {
            matters.push(material(m)?);
        }

        out.push(CompiledInclusion {
            matters,
            rim,
            rim_width,
            hosts,
            spacing: r.spacing,
            share_q: (share * 65536.0).round() as u32,
            low,
            high,
            zone,
            outside: r.outside.is_some(),
            shape,
            rmin: size[0],
            rmax: size[1],
            parts,
            spread,
            step,
            outcrop: r.outcrop.unwrap_or(false),
            most,
            seed: r.seed.unwrap_or(0),
            reach,
        });
    }

    let most = out.iter().map(|c| c.most).max().unwrap_or(0);
    let outcrop = out.iter().any(|c| c.outcrop);
    Ok(Some(Inclusions {
        list: out,
        hosts: hosts_all,
        most,
        outcrop,
    }))
}

fn make_site(
    incs: &Inclusions,
    zones: &ZoneMaps,
    j: usize,
    ix: i32,
    iy: i32,
    iz: i32,
    h: u32,
    out: &mut Vec<i32>,
) -> usize {
    let c = &incs.list[j];
    let g = c.spacing as u32;
    let p = inc_hash(ix, iy, iz, c.seed ^ 0x5bd1_e995_u32 as i32);
    let q = inc_hash(ix, iy, iz, c.seed ^ 0x1b87_3593_u32 as i32);
    let cx = ix as i64 * c.spacing as i64 + (p % g) as i64;
    let cy = iy as i64 * c.spacing as i64 + (q % g) as i64;
    let cz = iz as i64 * c.spacing as i64 + ((h >> 16) % g) as i64;
    if cy < c.low || cy >= c.high {
        return 0;
    }
    if c.zone >= 0 {
        let w = zone_weight(zones, c.zone as usize, cx as f64, cz as f64) as u32;
        let inside = ((q >> 16) % 255) < w;
        if inside == c.outside {
            return 0;
        }
    }
    let rim_w = c.rim_width;
    let (mut dx, mut dy, mut dz) = (0i32, 0i32, 0i32);
    if c.shape == 1 {
        let v = inc_hash(ix, iy, iz, c.seed ^ 0x68e3_1da4_u32 as i32);
        let a = v % 3;
        let sign = if (v & 0x10000) != 0 { -1 } else { 1 };
        let u = ((((v >> 2) & 255) as i32 - 128) * c.step).div_euclid(128);
        let w = ((((v >> 20) & 255) as i32 - 128) * c.step).div_euclid(128);
        let d = sign * c.step;
        match a {
            0 => { dx = d; dy = u; dz = w; }
            1 => { dx = u; dy = d; dz = w; }
            _ => { dx = u; dy = w; dz = d; }
        }
    }

    let start = out.len();
    for k in 0..c.parts {
        let a = inc_hash(k, iz, iy ^ ix, h as i32);
        let b = inc_hash(k, ix, iz ^ iy, p as i32);
        let (ox, oy, oz);
        let mut r = c.rmin + draw(b, 0, c.rmax - c.rmin + 1);
        if c.shape == 0 && k == 0 {
            r = c.rmax;
            ox = 0;
            oy = 0;
            oz = 0;
        } else if c.shape == 1 {
            let t = k - (c.parts >> 1);
            let j_jit = c.rmin >> 1;
            ox = t * dx + draw(a, 0, 2 * j_jit + 1) - j_jit;
            oy = t * dy + draw(a, 10, 2 * j_jit + 1) - j_jit;
            oz = t * dz + draw(a, 20, 2 * j_jit + 1) - j_jit;
        } else {
            let sp = c.spread;
            ox = draw(a, 0, 2 * sp + 1) - sp;
            oy = draw(a, 10, 2 * sp + 1) - sp;
            oz = draw(a, 20, 2 * sp + 1) - sp;
        }
        let matter_slot = draw(b, 10, c.matters.len() as i32) as u32;
        let packed = ((2 * r) as u32)
            | (((2 * (r + rim_w)) as u32) << 13)
            | ((j as u32) << 26)
            | (matter_slot << 29);
        out.push((2 * (cx + ox as i64)) as i32);
        out.push((2 * (cy + oy as i64)) as i32);
        out.push((2 * (cz + oz as i64)) as i32);
        out.push(packed as i32);
    }
    (out.len() - start) / PART_WORDS
}

fn site_parts_into(
    incs: &Inclusions,
    zones: &ZoneMaps,
    cache: &mut InclusionCache,
    j: usize,
    ix: i32,
    iy: i32,
    iz: i32,
) -> usize {
    cache.site_scratch.clear();
    let c = &incs.list[j];
    let h = inc_hash(ix, iy, iz, c.seed);
    if (h & 0xffff) >= c.share_q {
        return 0;
    }
    let slot = (((h >> 5) ^ (j as u32).wrapping_mul(397)) as usize) & (KEPT - 1);
    let key = cache.keys[slot];
    if key[0] == ix && key[1] == iy && key[2] == iz && (key[3] >> 8) == j as i32 {
        let count = (key[3] & 255) as usize;
        if count > 0 {
            let base = slot * MAX_PARTS * PART_WORDS;
            cache
                .site_scratch
                .extend_from_slice(&cache.kept[base..base + count * PART_WORDS]);
        }
        return count;
    }
    let count = make_site(incs, zones, j, ix, iy, iz, h, &mut cache.site_scratch);
    cache.keys[slot] = [ix, iy, iz, ((j as i32) << 8) | (count as i32)];
    if count > 0 {
        let base = slot * MAX_PARTS * PART_WORDS;
        cache.kept[base..base + count * PART_WORDS]
            .copy_from_slice(&cache.site_scratch[..count * PART_WORDS]);
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn lattice_range(
    c: &CompiledInclusion,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> Option<[i32; 6]> {
    let g = c.spacing as f64;
    let r = c.reach as f64;
    let i0 = ((x0 - r) / g).floor() as i32;
    let i1 = ((x1 - 1.0 + r) / g).floor() as i32;
    let mut j0 = ((y0 - r) / g).floor() as i32;
    let mut j1 = ((y1 - 1.0 + r) / g).floor() as i32;
    let k0 = ((z0 - r) / g).floor() as i32;
    let k1 = ((z1 - 1.0 + r) / g).floor() as i32;
    if c.low > i64::MIN / 8 {
        j0 = j0.max((c.low as f64 / g).floor() as i32);
    }
    if c.high < i64::MAX / 8 {
        j1 = j1.min(((c.high - 1) as f64 / g).floor() as i32);
    }
    if i0 <= i1 && j0 <= j1 && k0 <= k1 {
        Some([i0, i1, j0, j1, k0, k1])
    } else {
        None
    }
}

fn zone_none(zones: &ZoneMaps, c: &CompiledInclusion, x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
    if c.zone < 0 {
        return false;
    }
    let r = c.reach as f64;
    let [mn, mx] = zone_span(zones, c.zone as usize, x0 - r, x1 - 1.0 + r, z0 - r, z1 - 1.0 + r);
    if c.outside { mn >= 255 } else { mx <= 0 }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn meets(d: &[i32], o: usize, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64) -> bool {
    let r = (((d[o + 3] as u32) >> 13) & 8191) as f64;
    let px = d[o] as f64;
    let py = d[o + 1] as f64;
    let pz = d[o + 2] as f64;
    let dx = (2.0 * x0 - px).max(0.0).max(px - 2.0 * x1);
    let dy = (2.0 * y0 - py).max(0.0).max(py - 2.0 * y1);
    let dz = (2.0 * z0 - pz).max(0.0).max(pz - 2.0 * z1);
    dx * dx + dy * dy + dz * dz < r * r
}

/// Gather all inclusion spheres shown at scale `s` meeting `[x0, x1) × [y0, y1) × [z0, z1)`.
/// Returns sphere count (`out.len() / PART_WORDS`).
#[allow(clippy::too_many_arguments)]
pub fn parts_in(
    incs: &Inclusions,
    zones: &ZoneMaps,
    cache: &mut InclusionCache,
    s: i32,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    out: &mut Vec<i32>,
    host_filter: Option<u8>,
) -> usize {
    out.clear();
    for (j, c) in incs.list.iter().enumerate() {
        if s > c.most {
            continue;
        }
        if let Some(m) = host_filter {
            if c.hosts[m as usize] == 0 {
                continue;
            }
        }
        let Some([i0, i1, j0, j1, k0, k1]) = lattice_range(c, x0, y0, z0, x1, y1, z1) else {
            continue;
        };
        if zone_none(zones, c, x0, z0, x1, z1) {
            continue;
        }
        for iz in k0..=k1 {
            for iy in j0..=j1 {
                for ix in i0..=i1 {
                    let count = site_parts_into(incs, zones, cache, j, ix, iy, iz);
                    for t in 0..count {
                        let o = PART_WORDS * t;
                        if meets(&cache.site_scratch, o, x0, y0, z0, x1, y1, z1) {
                            out.extend_from_slice(&cache.site_scratch[o..o + PART_WORDS]);
                        }
                    }
                }
            }
        }
    }
    out.len() / PART_WORDS
}

#[allow(clippy::too_many_arguments)]
pub fn inclusion_touches(
    incs: &Inclusions,
    zones: &ZoneMaps,
    cache: &mut InclusionCache,
    j: usize,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> bool {
    let c = &incs.list[j];
    let Some([i0, i1, j0, j1, k0, k1]) = lattice_range(c, x0, y0, z0, x1, y1, z1) else {
        return false;
    };
    if zone_none(zones, c, x0, z0, x1, z1) {
        return false;
    }
    let cells = (i1 as i64 - i0 as i64 + 1)
        * (j1 as i64 - j0 as i64 + 1)
        * (k1 as i64 - k0 as i64 + 1);
    if cells > MAX_BOX_CELLS {
        return true;
    }
    for iz in k0..=k1 {
        for iy in j0..=j1 {
            for ix in i0..=i1 {
                let count = site_parts_into(incs, zones, cache, j, ix, iy, iz);
                for t in 0..count {
                    if meets(&cache.site_scratch, PART_WORDS * t, x0, y0, z0, x1, y1, z1) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn inclusions_touch(
    incs: &Inclusions,
    zones: &ZoneMaps,
    cache: &mut InclusionCache,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    host_filter: Option<u8>,
) -> bool {
    for j in 0..incs.list.len() {
        if let Some(m) = host_filter {
            if incs.list[j].hosts[m as usize] == 0 {
                continue;
            }
        }
        if inclusion_touches(incs, zones, cache, j, x0, y0, z0, x1, y1, z1) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn touch_mask(
    incs: &Inclusions,
    zones: &ZoneMaps,
    cache: &mut InclusionCache,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> u32 {
    let mut mask = 0u32;
    for j in 0..incs.list.len() {
        if inclusion_touches(incs, zones, cache, j, x0, y0, z0, x1, y1, z1) {
            mask |= 1u32 << j;
        }
    }
    mask
}

/// Evaluate inclusion replacement at doubled cell center `(px, py, pz)` for host `m0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn inclusion_at(
    incs: &Inclusions,
    parts: &[i32],
    n: usize,
    m0: u8,
    below: bool,
    px: i32,
    py: i32,
    pz: i32,
) -> u8 {
    let mut best: i32 = -1;
    for t in 0..n {
        let o = PART_WORDS * t;
        let w = parts[o + 3] as u32;
        let j = ((w >> 26) & 7) as usize;
        if best >= 0 && j as i32 != best {
            break;
        }
        let c = &incs.list[j];
        if (!below && !c.outcrop) || c.hosts[m0 as usize] == 0 {
            continue;
        }
        let reach = ((w >> 13) & 8191) as i64;
        let dx = px as i64 - parts[o] as i64;
        let dy = py as i64 - parts[o + 1] as i64;
        let dz = pz as i64 - parts[o + 2] as i64;
        if dx >= reach || dx <= -reach || dy >= reach || dy <= -reach || dz >= reach || dz <= -reach
        {
            continue;
        }
        let q = dx * dx + dy * dy + dz * dz;
        let r = (w & 8191) as i64;
        if q < r * r {
            return c.matters[(w >> 29) as usize];
        }
        if q < reach * reach {
            best = j as i32;
        }
    }
    if best >= 0 {
        incs.list[best as usize].rim
    } else {
        m0
    }
}
