//! Tiling & surface imperfections (Phase 39.5 & 39.11): deterministic integer-hashed rows/Voronoi
//! elements across `axes`, `surface`, and `axis` frames, plus pits, chips, cracks, lean, stains,
//! and worn edges. Thread-safe (`Send + Sync`, zero shared mutable globals).

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use tp_math::{js_cos, js_sin};
use tp_voxel::{FlawSettings, Palette, ScalarOrRange};

use crate::error::SceneError;

const H: usize = 12;
pub const FACE_DIRECTIONS: usize = H + 1;
const MOST_RULES: usize = 8;
const MOST_SHADES: usize = 8;

#[inline]
fn cos_dir(i: usize) -> f64 {
    js_cos((i as f64) * std::f64::consts::PI / H as f64)
}

#[inline]
fn sin_dir(i: usize) -> f64 {
    js_sin((i as f64) * std::f64::consts::PI / H as f64)
}

#[inline]
fn ts_dir(i: usize) -> f64 {
    let c = cos_dir(i);
    let s = sin_dir(i);
    let v = if s.abs() > c.abs() { -s } else { c };
    if v < 0.0 { -1.0 } else { 1.0 }
}

/// 4-integer hash matching `tiling.ts::hash4` bit-for-bit.
#[inline]
pub fn hash4(a: i32, b: i32, c: i32, d: i32) -> u32 {
    let mut h = ((a as u32) ^ 0x9e37_79b9).wrapping_mul(0x85eb_ca6b);
    h ^= (b as u32).wrapping_add(0x632b_e5ab).wrapping_mul(0xc2b2_ae35);
    h = (h ^ (h >> 13)).wrapping_mul(0x27d4_eb2f);
    h ^= (c as u32).wrapping_add(0x1656_67b1).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 15)).wrapping_mul(0xc2b2_ae35);
    h ^= (d as u32).wrapping_add(0x7f4a_7c15).wrapping_mul(0x27d4_eb2f);
    h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
    h ^ (h >> 13)
}

/// Depth + gradient + grain + face direction query interface supplied by the geometry compiler.
pub trait DepthField {
    /// Returns `(depth_cm, axis_of_max_grad, gx, gy, gz)` at voxel `(x, y, z)`.
    fn sample_depth(&self, x: i32, y: i32, z: i32) -> (f64, usize, f64, f64, f64);
    /// Axis of least change over the 16³ brick holding `(x, y, z)` (`0`=x, `1`=y, `2`=z).
    fn grain(&self, x: i32, y: i32, z: i32) -> usize;
    /// Snapped face direction (`0` horizontal, `1..=H` vertical at 15° steps) for the 16³ brick.
    fn dir(&self, x: i32, y: i32, z: i32) -> usize;
}

/// Compute snapped face direction from a 5×5×5 signed-distance lattice (`125` floats).
pub fn face_direction(d: &[f64; 125]) -> usize {
    let mut up = 0.0;
    let mut flat = 0.0;
    let mut c2 = 0.0;
    let mut s2 = 0.0;
    for k in 0..4 {
        for j in 0..4 {
            for i in 0..4 {
                let o = i + 5 * j + 25 * k;
                let gx = d[o + 1] + d[o + 6] + d[o + 26] + d[o + 31]
                    - d[o]
                    - d[o + 5]
                    - d[o + 25]
                    - d[o + 30];
                let gy = d[o + 5] + d[o + 6] + d[o + 30] + d[o + 31]
                    - d[o]
                    - d[o + 1]
                    - d[o + 25]
                    - d[o + 26];
                let gz = d[o + 25] + d[o + 26] + d[o + 30] + d[o + 31]
                    - d[o]
                    - d[o + 1]
                    - d[o + 5]
                    - d[o + 6];
                up += gy * gy;
                flat += gx * gx + gz * gz;
                c2 += gx * gx - gz * gz;
                s2 += 2.0 * gx * gz;
            }
        }
    }
    if up >= flat {
        return 0;
    }
    let mut a = s2.atan2(c2) * 0.5;
    if a < 0.0 {
        a += std::f64::consts::PI;
    }
    1 + (((a / (std::f64::consts::PI / H as f64)).round() as usize) % H)
}

#[derive(Debug, Clone)]
pub struct Lattice {
    pub m2: i32,
    pub q: i32,
    pub seed: i32,
    pub tag: i32,
    pub period: i32,
}

impl Lattice {
    pub fn new(lo: i32, hi: i32, seed: i32, tag: i32) -> Self {
        Self {
            m2: lo + hi,
            q: (hi - lo).div_euclid(4),
            seed,
            tag,
            period: 0,
        }
    }

    #[inline]
    pub fn at(&self, j: i32, k: i32) -> i32 {
        let b = (j as i64 * self.m2 as i64).div_euclid(2) as i32;
        let i = if self.period > 0 {
            j.rem_euclid(self.period)
        } else {
            j
        };
        if self.q > 0 {
            let span = (2 * self.q + 1) as u32;
            b + (hash4(self.seed, self.tag, k, i) % span) as i32 - self.q
        } else {
            b
        }
    }

    /// Returns `(index, lo, hi)` for coordinate `p` on line `k`.
    #[inline]
    pub fn find(&self, p: f64, k: i32) -> (i32, i32, i32) {
        let mut j = ((2.0 * p) / self.m2 as f64).floor() as i32;
        let mut a = self.at(j, k);
        while (a as f64) > p {
            j -= 1;
            a = self.at(j, k);
        }
        let mut b = self.at(j + 1, k);
        while (b as f64) <= p {
            a = b;
            j += 1;
            b = self.at(j + 1, k);
        }
        (j, a, b)
    }
}

#[derive(Debug, Clone)]
pub struct Sites {
    pub share: f64,
    pub r0: f64,
    pub r1: f64,
    pub d0: f64,
    pub d1: f64,
    pub g: i32,
    pub tag: i32,
}

#[derive(Debug, Clone)]
pub struct CrackConfig {
    pub share: f64,
    pub f0: f64,
    pub f1: f64,
    pub d0: f64,
    pub d1: f64,
    pub jag: f64,
    pub grain: bool,
    pub axis: i32,
    pub lips: f64,
    pub edge: u8,
    pub sites: Option<Sites>,
}

#[derive(Debug, Clone)]
pub struct LeanConfig {
    pub share: f64,
    pub most: f64,
}

#[derive(Debug, Clone)]
pub struct StainConfig {
    pub sites: Sites,
    pub entry: u8,
    pub thick: f64,
}

#[derive(Debug, Clone)]
pub struct WornConfig {
    pub width: f64,
    pub entry: u8,
}

#[derive(Debug, Clone)]
pub struct CompiledFlaws {
    pub seed: i32,
    pub pits: Option<Sites>,
    pub chips: Option<Sites>,
    pub cracks: Option<CrackConfig>,
    pub lean: Option<LeanConfig>,
    pub stains: Option<StainConfig>,
    pub worn: Option<WornConfig>,
    pub reach: f64,
    pub entries: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct TileRule {
    pub index: usize,
    pub only: u8,
    /// `0` = rows, `1` = cells
    pub layout: u8,
    /// `0` = axes, `1` = surface, `2` = axis
    pub frame: u8,
    pub courses: Lattice,
    pub along_x: [Lattice; 2],
    pub along_z: [Lattice; 2],
    pub bond: f64,
    pub turn: bool,
    pub j: i32,
    pub joint: u8,
    pub o: [i32; 3],
    pub shades: Vec<u8>,
    pub weights: Vec<f64>,
    pub seed: i32,
    pub joint_recess: f64,
    pub recess: [f64; 2],
    pub bevel: f64,
    pub thickness: Lattice,
    pub voids: [i32; 2],
    pub wall: i32,
    pub depth: f64,
    pub inner: u8,
    pub size: f64,
    pub size_u: f64,
    pub g_count: i32,
    pub centre: [f64; 2],
    pub u_turn: f64,
    pub flaws: Option<CompiledFlaws>,
    pub plain: bool,
}

#[derive(Debug, Clone)]
pub struct CompiledTiling {
    pub rules: [Option<usize>; 256],
    pub of: [Option<usize>; 256],
    pub list: Vec<TileRule>,
    pub reads: f64,
    pub faces: bool,
    pub carved: bool,
}

impl CompiledTiling {
    #[inline]
    pub fn rule_for(&self, m: u8) -> Option<&TileRule> {
        self.rules[m as usize].map(|idx| &self.list[idx])
    }

    #[inline]
    pub fn owner_of(&self, m: u8) -> Option<&TileRule> {
        self.of[m as usize].map(|idx| &self.list[idx])
    }
}

fn int_in(v: &Value, lo: i64, hi: i64) -> Option<i32> {
    let n = if let Some(i) = v.as_i64() {
        i
    } else {
        let f = v.as_f64()?;
        if !f.is_finite() || f.fract() != 0.0 {
            return None;
        }
        f as i64
    };
    if n >= lo && n <= hi { Some(n as i32) } else { None }
}

fn num_in(v: &Value, lo: f64, hi: f64) -> Option<f64> {
    let f = v.as_f64()?;
    if f.is_finite() && f >= lo && f <= hi {
        Some(f)
    } else {
        None
    }
}

fn parse_span(v: &Value) -> Option<[i32; 2]> {
    if let Some(n) = int_in(v, 2, 1024) {
        return Some([n, n]);
    }
    let arr = v.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let a = int_in(&arr[0], 2, 1024)?;
    let b = int_in(&arr[1], a as i64, 1024)?;
    Some([a, b])
}

fn span_of(v: Option<&Value>, default: i32) -> [i32; 2] {
    v.and_then(parse_span).unwrap_or([default, default])
}

fn parse_pair_ok(v: &Value, lo: f64, hi: f64) -> bool {
    if num_in(v, lo, hi).is_some() {
        return true;
    }
    let Some(arr) = v.as_array() else {
        return false;
    };
    if arr.len() != 2 {
        return false;
    }
    let Some(a) = num_in(&arr[0], lo, hi) else {
        return false;
    };
    num_in(&arr[1], a, hi).is_some()
}

fn pair_of(v: Option<&Value>, d: [f64; 2]) -> [f64; 2] {
    let Some(v) = v else { return d };
    if let Some(f) = v.as_f64() {
        return [f, f];
    }
    if let Some(arr) = v.as_array() {
        if arr.len() == 2 {
            return [
                arr[0].as_f64().unwrap_or(d[0]),
                arr[1].as_f64().unwrap_or(d[1]),
            ];
        }
    }
    d
}

fn resolve_mat_val(v: &Value, palette: &Palette) -> Result<u8, SceneError> {
    if let Some(s) = v.as_str() {
        palette
            .material_index(s)
            .map_err(|_| SceneError::UnknownMaterial(s.to_string()))
    } else if let Some(n) = int_in(v, 0, 255) {
        if palette.material(n as u8).is_some() {
            Ok(n as u8)
        } else {
            Err(SceneError::UnknownMaterial(n.to_string()))
        }
    } else {
        Err(SceneError::UnknownMaterial(v.to_string()))
    }
}

fn shade_list(v: Option<&Value>) -> Vec<(&Value, f64)> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|s| {
            if let Some(pair) = s.as_array() {
                (&pair[0], pair[1].as_f64().unwrap_or(1.0))
            } else {
                (s, 1.0)
            }
        })
        .collect()
}

fn flaw_entries_json(f: Option<&Value>, palette: &Palette) -> Result<Vec<u8>, SceneError> {
    let Some(f) = f else {
        return Ok(Vec::new());
    };
    if f.is_boolean() || f.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for val in [
        f.get("cracks").and_then(|c| c.get("edge")),
        f.get("stains").and_then(|s| s.get("entry")),
        f.get("worn").and_then(|w| w.get("entry")),
    ] {
        if let Some(v) = val {
            if !v.is_null() {
                out.push(resolve_mat_val(v, palette)?);
            }
        }
    }
    Ok(out)
}

const TILING_FIELDS: &[&str] = &[
    "only",
    "layout",
    "frame",
    "course",
    "length",
    "width",
    "bond",
    "turn",
    "joint",
    "jointMaterial",
    "offset",
    "shades",
    "seed",
    "jointRecess",
    "recess",
    "bevel",
    "size",
    "thickness",
    "centre",
    "radius",
    "voids",
    "wall",
    "depth",
    "inner",
    "flaws",
];

const FLAW_FIELDS: &[&str] = &["pits", "chips", "cracks", "lean", "stains", "worn", "seed"];

pub fn validate_flaws(
    f: &Value,
    where_path: &str,
    palette: Option<&Palette>,
    element: bool,
    only: Option<u8>,
) -> Result<(), SceneError> {
    if f == &Value::Bool(true) {
        if let (Some(pal), Some(m)) = (palette, only) {
            let base = pal.matter_of(m);
            if pal.material(base).and_then(|mat| mat.flaws.as_ref()).is_none() {
                return Err(SceneError::geometry(format!(
                    "{where_path}: material has no default flaws settings"
                )));
            }
        }
        return Ok(());
    }
    let obj = f.as_object().ok_or_else(|| {
        SceneError::geometry(format!(
            "{where_path}: expected true or {{ pits, chips, cracks, lean, stains, worn }}"
        ))
    })?;
    for k in obj.keys() {
        if !FLAW_FIELDS.contains(&k.as_str()) {
            return Err(SceneError::geometry(format!(
                "{where_path}.{k}: unknown field"
            )));
        }
    }
    if !obj.keys().any(|k| k != "seed") {
        return Err(SceneError::geometry(format!(
            "{where_path}: at least one flaw effect is required"
        )));
    }
    if let Some(sd) = obj.get("seed") {
        if int_in(sd, 0, i32::MAX as i64).is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.seed: expected non-negative integer"
            )));
        }
    }
    let effect_fields: &[(&str, &[&str])] = &[
        ("pits", &["share", "size", "depth"]),
        ("chips", &["share", "size", "depth"]),
        ("cracks", &["share", "length", "size", "depth", "jag", "along", "lips", "edge"]),
        ("lean", &["share", "most"]),
        ("stains", &["share", "size", "depth", "entry"]),
        ("worn", &["width", "entry"]),
    ];
    for &(k, allowed) in effect_fields {
        let Some(v) = obj.get(k) else { continue };
        let sub = v.as_object().ok_or_else(|| {
            SceneError::geometry(format!("{where_path}.{k}: expected object"))
        })?;
        for q in sub.keys() {
            if !allowed.contains(&q.as_str()) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.{k}.{q}: unknown field"
                )));
            }
        }
        if !element && matches!(k, "chips" | "lean" | "worn") {
            return Err(SceneError::geometry(format!(
                "{where_path}.{k}: only valid on tiling rule elements"
            )));
        }
        if k != "worn" && sub.get("share").and_then(|x| num_in(x, 0.0, 1.0)).is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.{k}.share: expected number in 0..=1"
            )));
        }
    }
    for k in ["pits", "chips"] {
        if let Some(v) = obj.get(k) {
            if !v.get("size").is_some_and(|x| parse_pair_ok(x, 0.5, 16.0)) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.{k}.size: expected 0.5..=16 cm"
                )));
            }
            if !v.get("depth").is_some_and(|x| parse_pair_ok(x, 0.2, 16.0)) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.{k}.depth: expected 0.2..=16 cm"
                )));
            }
        }
    }
    if let Some(c) = obj.get("cracks") {
        if !c.get("depth").is_some_and(|x| parse_pair_ok(x, 0.2, 32.0)) {
            return Err(SceneError::geometry(format!(
                "{where_path}.cracks.depth: expected 0.2..=32 cm"
            )));
        }
        if let Some(l) = c.get("length") {
            if !parse_pair_ok(l, 0.0, 1.0) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.cracks.length: expected 0..=1"
                )));
            }
        }
        if let Some(s) = c.get("size") {
            if !parse_pair_ok(s, 1.0, 128.0) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.cracks.size: expected 1..=128 cm"
                )));
            }
        }
        if let Some(j) = c.get("jag") {
            if num_in(j, 0.0, 4.0).is_none() {
                return Err(SceneError::geometry(format!(
                    "{where_path}.cracks.jag: expected 0..=4 cm"
                )));
            }
        }
        if let Some(a) = c.get("along") {
            let ok = match a.as_str() {
                Some("grain") => true,
                Some("x" | "y" | "z") if !element => true,
                _ => false,
            };
            if !ok {
                return Err(SceneError::geometry(format!(
                    "{where_path}.cracks.along: invalid direction"
                )));
            }
        }
        if let Some(lips) = c.get("lips") {
            if !element || num_in(lips, 0.0, 4.0).is_none() {
                return Err(SceneError::geometry(format!(
                    "{where_path}.cracks.lips: expected 0..=4 cm on tiling elements"
                )));
            }
        }
    }
    if let Some(l) = obj.get("lean") {
        if l.get("most").and_then(|x| num_in(x, 0.5, 8.0)).is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.lean.most: expected 0.5..=8 cm"
            )));
        }
    }
    if let Some(st) = obj.get("stains") {
        if !st.get("size").is_some_and(|x| parse_pair_ok(x, 0.5, 64.0)) {
            return Err(SceneError::geometry(format!(
                "{where_path}.stains.size: expected 0.5..=64 cm"
            )));
        }
        if let Some(d) = st.get("depth") {
            if num_in(d, 0.5, 8.0).is_none() {
                return Err(SceneError::geometry(format!(
                    "{where_path}.stains.depth: expected 0.5..=8 cm"
                )));
            }
        }
        if st.get("entry").is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.stains.entry: expected palette entry"
            )));
        }
    }
    if let Some(w) = obj.get("worn") {
        if w.get("width").and_then(|x| num_in(x, 0.5, 8.0)).is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.worn.width: expected 0.5..=8 cm"
            )));
        }
        if w.get("entry").is_none() {
            return Err(SceneError::geometry(format!(
                "{where_path}.worn.entry: expected palette entry"
            )));
        }
    }
    if let (Some(pal), Some(only_m)) = (palette, only) {
        let refs = [
            ("cracks.edge", obj.get("cracks").and_then(|c| c.get("edge"))),
            ("stains.entry", obj.get("stains").and_then(|s| s.get("entry"))),
            ("worn.entry", obj.get("worn").and_then(|w| w.get("entry"))),
        ];
        for (k, r) in refs {
            let Some(v) = r else { continue };
            if v.is_null() {
                continue;
            }
            let m = resolve_mat_val(v, pal)?;
            if pal.matter_of(m) != pal.matter_of(only_m) {
                return Err(SceneError::geometry(format!(
                    "{where_path}.{k}: entry must share physical matter with 'only'"
                )));
            }
            if m == only_m {
                return Err(SceneError::geometry(format!(
                    "{where_path}.{k}: entry must differ from 'only'"
                )));
            }
        }
    }
    Ok(())
}

pub fn validate_tiling_rule(
    r: &Value,
    idx: usize,
    palette: Option<&Palette>,
) -> Result<(), SceneError> {
    let w = format!(".tiling[{idx}]");
    let obj = r.as_object().ok_or_else(|| {
        SceneError::geometry(format!("{w}: expected tiling rule object"))
    })?;
    if !obj.contains_key("only") {
        return Err(SceneError::geometry(format!("{w}: 'only' is required")));
    }
    for k in obj.keys() {
        if !TILING_FIELDS.contains(&k.as_str()) {
            return Err(SceneError::geometry(format!("{w}.{k}: unknown field")));
        }
    }
    if let Some(l) = obj.get("layout") {
        if !matches!(l.as_str(), Some("rows" | "cells")) {
            return Err(SceneError::geometry(format!(
                "{w}.layout: expected 'rows' or 'cells'"
            )));
        }
    }
    if let Some(fr) = obj.get("frame") {
        if !matches!(fr.as_str(), Some("axes" | "surface" | "axis")) {
            return Err(SceneError::geometry(format!(
                "{w}.frame: expected 'axes', 'surface', or 'axis'"
            )));
        }
    }
    for k in ["course", "length", "width"] {
        if let Some(v) = obj.get(k) {
            if parse_span(v).is_none() {
                return Err(SceneError::geometry(format!(
                    "{w}.{k}: expected integer or [min, max] in 2..=1024"
                )));
            }
        }
    }
    let j_val = if let Some(jv) = obj.get("joint") {
        int_in(jv, 0, 64).ok_or_else(|| {
            SceneError::geometry(format!("{w}.joint: expected integer in 0..=64"))
        })?
    } else {
        1
    };
    for (k, d) in [("course", 8), ("length", 16), ("width", 8)] {
        if span_of(obj.get(k), d)[0] <= j_val {
            return Err(SceneError::geometry(format!(
                "{w}.{k}: must exceed joint width ({j_val} cm)"
            )));
        }
    }
    if let Some(b) = obj.get("bond") {
        if b.as_str() != Some("random") && num_in(b, 0.0, 1.0).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.bond: expected 0..=1 or 'random'"
            )));
        }
    }
    if let Some(t) = obj.get("turn") {
        if !t.is_boolean() {
            return Err(SceneError::geometry(format!("{w}.turn: expected boolean")));
        }
    }
    if let Some(off) = obj.get("offset") {
        let ok = off
            .as_array()
            .is_some_and(|a| a.len() == 3 && a.iter().all(|v| int_in(v, i32::MIN as i64, i32::MAX as i64).is_some()));
        if !ok {
            return Err(SceneError::geometry(format!(
                "{w}.offset: expected integer [x, y, z]"
            )));
        }
    }
    if let Some(sd) = obj.get("seed") {
        if int_in(sd, 0, i32::MAX as i64).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.seed: expected non-negative integer"
            )));
        }
    }
    if let Some(jr) = obj.get("jointRecess") {
        if num_in(jr, 0.0, 32.0).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.jointRecess: expected 0..=32 cm"
            )));
        }
    }
    if let Some(rec) = obj.get("recess") {
        if !parse_pair_ok(rec, 0.0, 32.0) {
            return Err(SceneError::geometry(format!(
                "{w}.recess: expected 0..=32 cm or [min, max]"
            )));
        }
    }
    if let Some(bev) = obj.get("bevel") {
        if num_in(bev, 0.0, 16.0).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.bevel: expected 0..=16 cm"
            )));
        }
    }
    let frame_str = obj.get("frame").and_then(Value::as_str).unwrap_or("axes");
    let layout_str = obj.get("layout").and_then(Value::as_str).unwrap_or("rows");
    if layout_str == "cells" && frame_str == "axes" {
        return Err(SceneError::geometry(format!(
            "{w}.layout: 'cells' requires frame 'surface' or 'axis'"
        )));
    }
    if let Some(sz) = obj.get("size") {
        if !int_in(sz, 4, 1024).is_some_and(|v| v > 2 * j_val) {
            return Err(SceneError::geometry(format!(
                "{w}.size: expected integer 4..=1024 exceeding 2*joint"
            )));
        }
    }
    if let Some(th) = obj.get("thickness") {
        if int_in(th, 2, 1024).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.thickness: expected integer 2..=1024"
            )));
        }
    }
    if frame_str == "axis" {
        let c_ok = obj.get("centre").and_then(Value::as_array).is_some_and(|a| {
            a.len() == 2 && a.iter().all(|v| v.as_f64().is_some_and(f64::is_finite))
        });
        if !c_ok {
            return Err(SceneError::geometry(format!(
                "{w}.centre: expected [x, z] axis coordinates"
            )));
        }
        if !obj
            .get("radius")
            .and_then(|v| num_in(v, 0.0, 16384.0))
            .is_some_and(|r| r > 0.0)
        {
            return Err(SceneError::geometry(format!(
                "{w}.radius: expected 0 < radius <= 16384"
            )));
        }
    } else if obj.contains_key("centre") || obj.contains_key("radius") {
        return Err(SceneError::geometry(format!(
            "{w}: 'centre' and 'radius' require frame 'axis'"
        )));
    }
    if let Some(vd) = obj.get("voids") {
        let ok = vd
            .as_array()
            .is_some_and(|a| a.len() == 2 && a.iter().all(|v| int_in(v, 1, 8).is_some()));
        if !ok || layout_str == "cells" || frame_str == "axes" {
            return Err(SceneError::geometry(format!(
                "{w}.voids: expected [across, up] in 1..=8 on rows + surface/axis frame"
            )));
        }
    }
    if let Some(wl) = obj.get("wall") {
        if int_in(wl, 1, 64).is_none() {
            return Err(SceneError::geometry(format!(
                "{w}.wall: expected integer 1..=64"
            )));
        }
    }
    let depth = if let Some(dp) = obj.get("depth") {
        num_in(dp, 0.0, 512.0).ok_or_else(|| {
            SceneError::geometry(format!("{w}.depth: expected 0..=512 cm"))
        })?
    } else {
        0.0
    };
    if depth > 0.0 && obj.get("inner").is_none_or(Value::is_null) {
        return Err(SceneError::geometry(format!(
            "{w}.inner: required when depth > 0"
        )));
    }
    if obj.contains_key("inner") && depth <= 0.0 {
        return Err(SceneError::geometry(format!(
            "{w}.inner: requires depth > 0"
        )));
    }
    if let Some(sh) = obj.get("shades") {
        let arr = sh.as_array().ok_or_else(|| {
            SceneError::geometry(format!("{w}.shades: expected 1 to {MOST_SHADES} materials"))
        })?;
        if arr.is_empty() || arr.len() > MOST_SHADES {
            return Err(SceneError::geometry(format!(
                "{w}.shades: expected 1 to {MOST_SHADES} materials"
            )));
        }
        for s in arr {
            let ok = s.is_string()
                || int_in(s, 0, 255).is_some()
                || s.as_array().is_some_and(|p| {
                    p.len() == 2
                        && (p[0].is_string() || int_in(&p[0], 0, 255).is_some())
                        && p[1].as_f64().is_some_and(|w| w.is_finite() && w > 0.0)
                });
            if !ok {
                return Err(SceneError::geometry(format!(
                    "{w}.shades: expected material ids or [material, weight > 0]"
                )));
            }
        }
    }
    let only_m = if let Some(pal) = palette {
        let m = resolve_mat_val(&obj["only"], pal)?;
        if let Some(jm) = obj.get("jointMaterial") {
            if !jm.is_null() {
                resolve_mat_val(jm, pal)?;
            }
        }
        if let Some(inn) = obj.get("inner") {
            resolve_mat_val(inn, pal)?;
        }
        for (s, _) in shade_list(obj.get("shades")) {
            resolve_mat_val(s, pal)?;
        }
        Some(m)
    } else {
        None
    };
    if let Some(fl) = obj.get("flaws") {
        validate_flaws(fl, &format!("{w}.flaws"), palette, true, only_m)?;
    }
    Ok(())
}

pub fn validate_tiling_rules(
    list: &[Value],
    masonry: &[Value],
    palette: &Palette,
) -> Result<(), SceneError> {
    if list.is_empty() || list.len() > MOST_RULES {
        return Err(SceneError::geometry(format!(
            ".tiling: expected 1 to {MOST_RULES} rules"
        )));
    }
    let mut owner: FxHashMap<u8, usize> = FxHashMap::default();
    let mut joints: FxHashSet<u8> = FxHashSet::default();
    let mut laid: FxHashSet<u8> = FxHashSet::default();
    for r in masonry {
        laid.insert(resolve_mat_val(&r["only"], palette)?);
        laid.insert(resolve_mat_val(&r["material"], palette)?);
    }
    let mut seen_only: FxHashSet<u8> = FxHashSet::default();
    for (i, r) in list.iter().enumerate() {
        if let Some(jm) = r.get("jointMaterial") {
            if !jm.is_null() {
                joints.insert(resolve_mat_val(jm, palette)?);
            }
        }
        let only = resolve_mat_val(&r["only"], palette)?;
        if laid.contains(&only) {
            return Err(SceneError::geometry(format!(
                ".tiling[{i}].only: already used by masonry"
            )));
        }
        if !seen_only.insert(only) {
            return Err(SceneError::geometry(format!(
                ".tiling[{i}].only: duplicate rule for material"
            )));
        }
        let mats: Vec<u8> = if r.get("shades").is_some() {
            let mut v = Vec::new();
            for (s, _) in shade_list(r.get("shades")) {
                v.push(resolve_mat_val(s, palette)?);
            }
            v
        } else {
            vec![only]
        };
        for m in mats {
            if owner.get(&m).is_some_and(|&prev| prev != i) || laid.contains(&m) {
                return Err(SceneError::geometry(format!(
                    ".tiling[{i}].shades: element material conflict"
                )));
            }
            owner.insert(m, i);
        }
        for m in flaw_entries_json(r.get("flaws"), palette)? {
            if owner.get(&m).is_some_and(|&prev| prev != i) || laid.contains(&m) {
                return Err(SceneError::geometry(format!(
                    ".tiling[{i}].flaws: flaw entry conflict"
                )));
            }
            owner.insert(m, i);
        }
    }
    for m in joints {
        if owner.contains_key(&m) {
            return Err(SceneError::geometry(
                ".tiling: joint material cannot also be an element material",
            ));
        }
    }
    for r in list {
        if let Some(inn) = r.get("inner") {
            let m = resolve_mat_val(inn, palette)?;
            if owner.contains_key(&m) {
                return Err(SceneError::geometry(
                    ".tiling: inner material cannot also be an element material",
                ));
            }
        }
    }
    Ok(())
}

pub fn validate_plain_flaws(
    map: &Value,
    tiling: &[Value],
    masonry: &[Value],
    palette: Option<&Palette>,
) -> Result<(), SceneError> {
    let obj = map.as_object().ok_or_else(|| {
        SceneError::geometry(".flaws: expected object { material: true | settings }")
    })?;
    if obj.is_empty() || obj.len() > MOST_RULES {
        return Err(SceneError::geometry(format!(
            ".flaws: expected 1 to {MOST_RULES} materials"
        )));
    }
    for (id, v) in obj {
        let only = if let Some(pal) = palette {
            Some(
                pal.material_index(id)
                    .map_err(|_| SceneError::UnknownMaterial(id.clone()))?,
            )
        } else {
            None
        };
        validate_flaws(v, &format!(".flaws.{id}"), palette, false, only)?;
    }
    let Some(pal) = palette else {
        return Ok(());
    };
    let mut taken: FxHashSet<u8> = FxHashSet::default();
    let mut owner: FxHashMap<u8, &str> = FxHashMap::default();
    for r in masonry {
        taken.insert(resolve_mat_val(&r["only"], pal)?);
        taken.insert(resolve_mat_val(&r["material"], pal)?);
    }
    for r in tiling {
        taken.insert(resolve_mat_val(&r["only"], pal)?);
        for (s, _) in shade_list(r.get("shades")) {
            taken.insert(resolve_mat_val(s, pal)?);
        }
        for m in flaw_entries_json(r.get("flaws"), pal)? {
            taken.insert(m);
        }
    }
    for (id, v) in obj {
        let m = pal.material_index(id).unwrap();
        if taken.contains(&m) {
            return Err(SceneError::geometry(format!(
                ".flaws.{id}: material already used by tiling or masonry"
            )));
        }
        let mut entries = vec![m];
        entries.extend(flaw_entries_json(Some(v), pal)?);
        for e in entries {
            if taken.contains(&e) || owner.get(&e).is_some_and(|&prev| prev != id.as_str()) {
                return Err(SceneError::geometry(format!(
                    ".flaws.{id}: palette entry conflict"
                )));
            }
            owner.insert(e, id.as_str());
        }
    }
    Ok(())
}

fn scalar_or_range_pair(sr: Option<ScalarOrRange>, d: [f64; 2]) -> [f64; 2] {
    match sr {
        None => d,
        Some(ScalarOrRange::Scalar(v)) => [v, v],
        Some(ScalarOrRange::Range([a, b])) => [a, b],
    }
}

fn compile_flaws_from_settings(
    s: &FlawSettings,
    palette: &Palette,
    seed: i32,
    element: bool,
) -> Result<CompiledFlaws, SceneError> {
    let make_sites = |share: f64, sz: [f64; 2], dep: [f64; 2], tag: i32| Sites {
        share,
        r0: sz[0],
        r1: sz[1],
        d0: dep[0],
        d1: dep[1],
        g: (2.0 * sz[1]).ceil().max(1.0) as i32,
        tag,
    };
    let pits = s.pits.as_ref().map(|p| {
        make_sites(
            p.share,
            scalar_or_range_pair(Some(p.size), [1.0, 1.0]),
            scalar_or_range_pair(Some(p.depth), [1.0, 1.0]),
            0x9175,
        )
    });
    let chips = if element {
        s.chips.as_ref().map(|p| {
            make_sites(
                p.share,
                scalar_or_range_pair(Some(p.size), [1.0, 1.0]),
                scalar_or_range_pair(Some(p.depth), [1.0, 1.0]),
                0xc419,
            )
        })
    } else {
        None
    };
    let mut entries = Vec::new();
    let cracks = if let Some(ref c) = s.cracks {
        let [f0, f1] = scalar_or_range_pair(c.length, [0.4, 1.0]);
        let [c0, c1] = scalar_or_range_pair(Some(c.depth), [1.0, 3.0]);
        let [z0, z1] = scalar_or_range_pair(c.size, [8.0, 24.0]);
        let edge = match &c.edge {
            Some(tp_voxel::EntryRef::Id(id)) => {
                let m = palette
                    .material_index(id)
                    .map_err(|_| SceneError::UnknownMaterial(id.clone()))?;
                entries.push(m);
                m
            }
            Some(tp_voxel::EntryRef::Index(i)) => {
                entries.push(*i);
                *i
            }
            None => 0,
        };
        let axis = match c.along.as_deref() {
            Some("x") => 0,
            Some("y") => 1,
            Some("z") => 2,
            Some("grain") => 3,
            _ => -1,
        };
        Some(CrackConfig {
            share: c.share,
            f0,
            f1,
            d0: c0,
            d1: c1,
            jag: c.jag.unwrap_or(1.0),
            grain: c.along.as_deref() == Some("grain"),
            axis,
            lips: if element { c.lips.unwrap_or(0.0) } else { 0.0 },
            edge,
            sites: if element {
                None
            } else {
                Some(Sites {
                    share: c.share,
                    r0: z0,
                    r1: z1,
                    d0: c0,
                    d1: c1,
                    g: (2.0 * (z1 + 1.0)).ceil() as i32,
                    tag: 0xc7ac,
                })
            },
        })
    } else {
        None
    };
    let lean = if element {
        s.lean.as_ref().map(|l| LeanConfig {
            share: l.share,
            most: l.most,
        })
    } else {
        None
    };
    let stains = if let Some(ref st) = s.stains {
        let entry = match &st.entry {
            tp_voxel::EntryRef::Id(id) => palette
                .material_index(id)
                .map_err(|_| SceneError::UnknownMaterial(id.clone()))?,
            tp_voxel::EntryRef::Index(i) => *i,
        };
        entries.push(entry);
        Some(StainConfig {
            sites: make_sites(
                st.share,
                scalar_or_range_pair(Some(st.size), [1.0, 1.0]),
                [1.0, 1.0],
                0x57a1,
            ),
            entry,
            thick: st.depth.unwrap_or(1.5),
        })
    } else {
        None
    };
    let worn = if element {
        if let Some(ref w) = s.worn {
            let entry = match &w.entry {
                tp_voxel::EntryRef::Id(id) => palette
                    .material_index(id)
                    .map_err(|_| SceneError::UnknownMaterial(id.clone()))?,
                tp_voxel::EntryRef::Index(i) => *i,
            };
            entries.push(entry);
            Some(WornConfig {
                width: w.width,
                entry,
            })
        } else {
            None
        }
    } else {
        None
    };

    let seed_eff = match s.seed {
        None => seed,
        Some(sv) => (hash4(seed, sv as i32, 0x3911, 2) & 0x7fff_ffff) as i32,
    };
    let reach = pits
        .as_ref()
        .map_or(0.0f64, |x| x.d1)
        .max(chips.as_ref().map_or(0.0, |x| x.d1))
        .max(cracks.as_ref().map_or(0.0, |x| x.d1))
        .max(stains.as_ref().map_or(0.0, |x| x.thick))
        .max(worn.as_ref().map_or(0.0, |x| x.width))
        + lean.as_ref().map_or(0.0, |x| x.most)
        + cracks.as_ref().map_or(0.0, |x| x.lips);

    Ok(CompiledFlaws {
        seed: seed_eff,
        pits,
        chips,
        cracks,
        lean,
        stains,
        worn,
        reach,
        entries,
    })
}

fn compile_flaws_json(
    f: &Value,
    only: u8,
    palette: &Palette,
    seed: i32,
    element: bool,
) -> Result<Option<CompiledFlaws>, SceneError> {
    if f == &Value::Bool(true) {
        let base = palette.matter_of(only);
        let Some(ref d) = palette.material(base).and_then(|m| m.flaws.as_ref()) else {
            return Ok(None);
        };
        return Ok(Some(compile_flaws_from_settings(d, palette, seed, element)?));
    }
    if f.is_null() || f == &Value::Bool(false) {
        return Ok(None);
    }
    let settings: FlawSettings = serde_json::from_value(f.clone())
        .map_err(|e| SceneError::geometry(format!("invalid flaws settings: {e}")))?;
    Ok(Some(compile_flaws_from_settings(
        &settings, palette, seed, element,
    )?))
}

pub fn compile_tiling(
    tiling_list: &[Value],
    plain_flaws: Option<&Value>,
    palette: &Palette,
    seed: i32,
) -> Result<CompiledTiling, SceneError> {
    let mut rules = [None; 256];
    let mut of = [None; 256];
    let mut list = Vec::new();
    let mut reads = 0.0f64;
    let mut faces = false;
    let mut carved = false;

    if let Some(obj) = plain_flaws.and_then(Value::as_object) {
        for (i, (id, f)) in obj.iter().enumerate() {
            let only = palette
                .material_index(id)
                .map_err(|_| SceneError::UnknownMaterial(id.clone()))?;
            let f_seed = (hash4(seed, 0x3911, i as i32, 0) & 0x7fff_ffff) as i32;
            let Some(flaws) = compile_flaws_json(f, only, palette, f_seed, false)? else {
                continue;
            };
            let reach = flaws.reach;
            let f_entries = flaws.entries.clone();
            let dummy = Lattice::new(2, 2, 0, 0);
            let idx = list.len();
            list.push(TileRule {
                index: MOST_RULES + i,
                only,
                layout: 0,
                frame: 0,
                courses: dummy.clone(),
                along_x: [dummy.clone(), dummy.clone()],
                along_z: [dummy.clone(), dummy.clone()],
                bond: 0.0,
                turn: false,
                j: 0,
                joint: 0,
                o: [0, 0, 0],
                shades: vec![only],
                weights: vec![1.0],
                seed: 0,
                joint_recess: 0.0,
                recess: [0.0, 0.0],
                bevel: 0.0,
                thickness: dummy,
                voids: [0, 0],
                wall: 0,
                depth: reach,
                inner: only,
                size: 0.0,
                size_u: 0.0,
                g_count: 0,
                centre: [0.0, 0.0],
                u_turn: 0.0,
                flaws: Some(flaws),
                plain: true,
            });
            reads = reads.max(reach);
            carved = true;
            rules[only as usize] = Some(idx);
            of[only as usize] = Some(idx);
            for m in f_entries {
                of[m as usize] = Some(idx);
            }
        }
    }

    for (index, r) in tiling_list.iter().enumerate() {
        let r_seed = r.get("seed").and_then(|v| int_in(v, 0, i32::MAX as i64)).unwrap_or(0);
        let s = (hash4(seed, index as i32, r_seed, 0x39) & 0x7fff_ffff) as i32;
        let c_span = span_of(r.get("course"), 8);
        let l_span = span_of(r.get("length"), 16);
        let w_span = span_of(r.get("width"), 8);
        let only = resolve_mat_val(&r["only"], palette)?;
        let sh_raw = shade_list(r.get("shades"));
        let mut shades = Vec::new();
        let mut weights = Vec::new();
        let mut total = 0.0;
        if sh_raw.is_empty() {
            shades.push(only);
            weights.push(1.0);
        } else {
            for (sv, w) in sh_raw {
                shades.push(resolve_mat_val(sv, palette)?);
                total += w;
                weights.push(total);
            }
            for w in &mut weights {
                *w /= total;
            }
        }
        let frame = match r.get("frame").and_then(Value::as_str) {
            Some("surface") => 1u8,
            Some("axis") => 2u8,
            _ => 0u8,
        };
        let layout = if r.get("layout").and_then(Value::as_str) == Some("cells") {
            1u8
        } else {
            0u8
        };
        let size = r.get("size").and_then(Value::as_f64).unwrap_or(30.0);
        let radius = r.get("radius").and_then(Value::as_f64).unwrap_or(0.0);
        let n = (((std::f64::consts::TAU * radius) / ((l_span[0] + l_span[1]) as f64 * 0.5)).round()
            as i32)
            .max(3);
        let period = if frame == 2 {
            if (n * (l_span[0] + l_span[1])) % 2 != 0 { n + 1 } else { n }
        } else {
            0
        };
        let g_count = if frame == 2 {
            (((std::f64::consts::TAU * radius) / size).round() as i32).max(3)
        } else {
            0
        };
        let joint = match r.get("jointMaterial") {
            Some(v) if !v.is_null() => resolve_mat_val(v, palette)?,
            _ => 0,
        };
        let inner = match r.get("inner") {
            Some(v) if !v.is_null() => resolve_mat_val(v, palette)?,
            _ => 0,
        };
        let o = r
            .get("offset")
            .and_then(Value::as_array)
            .map_or([0, 0, 0], |a| {
                [
                    a[0].as_i64().unwrap_or(0) as i32,
                    a[1].as_i64().unwrap_or(0) as i32,
                    a[2].as_i64().unwrap_or(0) as i32,
                ]
            });
        let recess = pair_of(r.get("recess"), [0.0, 0.0]);
        let joint_recess = r.get("jointRecess").and_then(Value::as_f64).unwrap_or(0.0);
        let bevel = r.get("bevel").and_then(Value::as_f64).unwrap_or(0.0);
        let depth = r.get("depth").and_then(Value::as_f64).unwrap_or(0.0);
        let thick_v = r.get("thickness").and_then(|v| int_in(v, 2, 1024)).unwrap_or(16);
        let voids = r
            .get("voids")
            .and_then(Value::as_array)
            .map_or([0, 0], |a| [a[0].as_i64().unwrap_or(0) as i32, a[1].as_i64().unwrap_or(0) as i32]);
        let centre = r
            .get("centre")
            .and_then(Value::as_array)
            .map_or([0.0, 0.0], |a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)]);
        let bond = match r.get("bond") {
            Some(v) if v.as_str() == Some("random") => -1.0,
            Some(v) => v.as_f64().unwrap_or(0.5),
            None => 0.5,
        };
        let flaws = match r.get("flaws") {
            Some(fl) => compile_flaws_json(
                fl,
                only,
                palette,
                (hash4(s, 0x3911, 0, 1) & 0x7fff_ffff) as i32,
                true,
            )?,
            None => None,
        };
        let mut along_x0 = Lattice::new(l_span[0], l_span[1], s, 2);
        if period > 0 {
            along_x0.period = period;
        }
        if frame == 1 {
            faces = true;
        }
        let flaw_reach = flaws.as_ref().map_or(0.0, |fl| recess[1] + fl.reach);
        reads = reads
            .max(joint_recess)
            .max(recess[1])
            .max(recess[1] + bevel)
            .max(depth)
            .max(flaw_reach);
        if joint_recess > 0.0 || recess[1] > 0.0 || bevel > 0.0 || flaws.is_some() {
            carved = true;
        }

        let f_entries = flaws.as_ref().map(|fl| fl.entries.clone()).unwrap_or_default();
        let shades_clone = shades.clone();
        let idx = list.len();
        list.push(TileRule {
            index,
            only,
            layout,
            frame,
            courses: Lattice::new(c_span[0], c_span[1], s, 1),
            along_x: [along_x0, Lattice::new(w_span[0], w_span[1], s, 3)],
            along_z: [
                Lattice::new(w_span[0], w_span[1], s, 4),
                Lattice::new(l_span[0], l_span[1], s, 5),
            ],
            bond,
            turn: r.get("turn").and_then(Value::as_bool).unwrap_or(false),
            j: r.get("joint").and_then(|v| int_in(v, 0, 64)).unwrap_or(1),
            joint,
            o,
            shades,
            weights,
            seed: s,
            joint_recess,
            recess,
            bevel,
            thickness: Lattice::new(thick_v, thick_v, s, 6),
            voids,
            wall: r.get("wall").and_then(|v| int_in(v, 1, 64)).unwrap_or(2),
            depth,
            inner,
            size,
            size_u: if g_count > 0 {
                (std::f64::consts::TAU * radius) / g_count as f64
            } else {
                size
            },
            g_count,
            centre,
            u_turn: if period > 0 {
                (period * (l_span[0] + l_span[1])) as f64 * 0.5
            } else {
                0.0
            },
            flaws,
            plain: false,
        });
        rules[only as usize] = Some(idx);
        of[only as usize] = Some(idx);
        for m in shades_clone {
            of[m as usize] = Some(idx);
        }
        for m in f_entries {
            of[m as usize] = Some(idx);
        }
    }

    Ok(CompiledTiling {
        rules,
        of,
        list,
        reads,
        faces,
        carved,
    })
}

#[derive(Default)]
struct ElemInfo {
    k: i32,
    ix: i32,
    iz: i32,
    y0: i32,
    y1: i32,
    x0: i32,
    x1: i32,
    z0: i32,
    z1: i32,
    joint: bool,
    dir: usize,
    cu: f64,
    cv: f64,
    ca: f64,
    edge: f64,
    hollow: bool,
    hu: f64,
    hv: f64,
    a0: i32,
    a1: i32,
    fu: f64,
    fv: f64,
    fa: f64,
}

#[inline]
fn shift_of(t: &TileRule, l: &Lattice, k: i32, tag: i32) -> i32 {
    let mean = ((l.m2 as f64 * 0.5).round() as i32).max(1);
    if t.bond < 0.0 {
        (hash4(t.seed, 20 + tag, k, 0) % (mean as u32)) as i32
    } else {
        (k as f64 * t.bond * (l.m2 as f64 * 0.5)).round() as i32
    }
}

#[inline]
fn in_channel(i: i32, lo: i32, hi: i32, n: i32, wall: i32) -> bool {
    let c = ((hi - lo - (n + 1) * wall).div_euclid(n)).max(1);
    let k = i - lo - (hi - lo - n * c - (n - 1) * wall).div_euclid(2);
    k >= 0 && k < n * (c + wall) - wall && k.rem_euclid(c + wall) < c && i < hi
}

fn element_of(t: &TileRule, x: i32, y: i32, z: i32, depth: Option<&dyn DepthField>) -> ElemInfo {
    let mut e = ElemInfo::default();
    if t.frame == 0 {
        let qy = (y - t.o[1]) as f64;
        let (k, cy0, cy1) = t.courses.find(qy, 0);
        let p = if t.turn { (k & 1) as usize } else { 0 };
        let lx = &t.along_x[p];
        let lz = &t.along_z[p];
        let sx = shift_of(t, lx, k, 0);
        let sz = shift_of(t, lz, k, 1);
        let qx = (x - t.o[0] - sx) as f64;
        let qz = (z - t.o[2] - sz) as f64;
        let (ix, cx0, cx1) = lx.find(qx, k);
        let (iz, cz0, cz1) = lz.find(qz, k);
        e.k = k;
        e.ix = ix;
        e.iz = iz;
        e.y0 = t.o[1] + cy0;
        e.y1 = t.o[1] + cy1;
        e.x0 = t.o[0] + sx + cx0;
        e.x1 = t.o[0] + sx + cx1;
        e.z0 = t.o[2] + sz + cz0;
        e.z1 = t.o[2] + sz + cz1;
        e.joint = y - e.y0 < t.j || x - e.x0 < t.j || z - e.z0 < t.j;
        return e;
    }

    if t.frame == 2 {
        let dx = x as f64 + 0.5 - t.centre[0];
        let dz = z as f64 + 0.5 - t.centre[1];
        let mut th = dz.atan2(dx);
        if th < 0.0 {
            th += std::f64::consts::TAU;
        }
        e.fu = if t.layout == 1 {
            (th / std::f64::consts::TAU) * t.g_count as f64 * t.size_u
        } else {
            (th / std::f64::consts::TAU) * t.u_turn
        };
        e.fv = y as f64 + 0.5 - t.o[1] as f64;
        e.fa = (dx * dx + dz * dz).sqrt();
        e.dir = 0;
    } else {
        let d = depth.map_or(0, |df| df.dir(x, y, z));
        let px = x as f64 + 0.5 - t.o[0] as f64;
        let py = y as f64 + 0.5 - t.o[1] as f64;
        let pz = z as f64 + 0.5 - t.o[2] as f64;
        e.dir = d;
        if d == 0 {
            e.fu = px;
            e.fv = pz;
            e.fa = py;
        } else {
            let c = cos_dir(d - 1);
            let s = sin_dir(d - 1);
            e.fu = ts_dir(d - 1) * (pz * c - px * s);
            e.fv = py;
            e.fa = px * c + pz * s;
        }
    }

    let (layer, a0, a1) = t.thickness.find(e.fa, 0);
    e.iz = layer;
    e.ca = (a0 + a1) as f64 * 0.5;
    e.a0 = a0;
    e.a1 = a1;

    if t.layout == 0 {
        let (k, v0, v1) = t.courses.find(e.fv, 0);
        let l = &t.along_x[0];
        let sh = shift_of(t, l, k, 0);
        let (j, llo, lhi) = l.find(e.fu - sh as f64, k);
        let u0 = (sh + llo) as f64;
        let u1 = (sh + lhi) as f64;
        e.k = k;
        e.ix = if l.period > 0 {
            j.rem_euclid(l.period)
        } else {
            j
        };
        e.joint = e.fv - (v0 as f64) < t.j as f64 || e.fu - u0 < t.j as f64;
        e.hollow = t.voids[0] > 0
            && !e.joint
            && in_channel((e.fa - a0 as f64).floor() as i32, 0, a1 - a0, t.voids[0], t.wall)
            && in_channel(
                (e.fv - v0 as f64).floor() as i32,
                t.j,
                v1 - v0,
                t.voids[1],
                t.wall,
            );
        e.edge = (e.fu - u0 - t.j as f64)
            .min(u1 - e.fu)
            .min(e.fv - v0 as f64 - t.j as f64)
            .min(v1 as f64 - e.fv)
            - 0.5;
        e.cu = if e.ix == j {
            sh as f64 + (llo + t.j + lhi) as f64 * 0.5
        } else {
            sh as f64 + (l.at(e.ix, k) + t.j + l.at(e.ix + 1, k)) as f64 * 0.5
        };
        e.cv = (v0 + t.j + v1) as f64 * 0.5;
        e.hu = (u1 - u0 - t.j as f64) * 0.5;
        e.hv = (v1 - v0 - t.j) as f64 * 0.5;
        return e;
    }

    // Voronoi cells layout
    let tag = (e.dir as i32) * 4096 + (layer & 4095);
    let ci = (e.fu / t.size_u).floor() as i32;
    let cj = (e.fv / t.size).floor() as i32;
    let p_turn = t.g_count as f64 * t.size_u;
    let seed_pos = |gi: i32, gj: i32| -> (f64, f64, f64) {
        let m = if t.g_count > 0 {
            gi.rem_euclid(t.g_count)
        } else {
            gi
        };
        let h = hash4(t.seed ^ 0xce11, tag, m, gj);
        let ju = 0.15 + (0.7 * (h & 0xffff) as f64) / 65536.0;
        let su = (gi as f64 + ju) * t.size_u;
        let sv = (gj as f64 + 0.15 + (0.7 * (h >> 16) as f64) / 65536.0) * t.size;
        (ju, su, sv)
    };
    let mut best = f64::INFINITY;
    let mut bi = 0;
    let mut bj = 0;
    let mut best_ju = 0.0;
    let mut best_su = 0.0;
    let mut best_sv = 0.0;
    for j in (cj - 1)..=(cj + 1) {
        for i in (ci - 1)..=(ci + 1) {
            let (ju, su, sv) = seed_pos(i, j);
            let mut du = su - e.fu;
            if p_turn != 0.0 {
                du -= p_turn * (du / p_turn).round();
            }
            let dv = sv - e.fv;
            let d2 = du * du + dv * dv;
            if d2 < best {
                best = d2;
                bi = i;
                bj = j;
                best_ju = ju;
                best_su = su;
                best_sv = sv;
            }
        }
    }
    let mut bu = best_su - e.fu;
    if p_turn != 0.0 {
        bu -= p_turn * (bu / p_turn).round();
    }
    let bv = best_sv - e.fv;
    let mut edge = f64::INFINITY;
    for j in (bj - 2)..=(bj + 2) {
        for i in (bi - 2)..=(bi + 2) {
            if i == bi && j == bj {
                continue;
            }
            let (_, su, sv) = seed_pos(i, j);
            let mut du = su - e.fu;
            if p_turn != 0.0 {
                du -= p_turn * (du / p_turn).round();
            }
            let dv = sv - e.fv;
            let eu = du - bu;
            let ev = dv - bv;
            let l = (eu * eu + ev * ev).sqrt();
            if l > 1e-9 {
                edge = edge.min((du * du + dv * dv - best) / (2.0 * l));
            }
        }
    }
    e.k = bj;
    e.ix = if t.g_count > 0 {
        bi.rem_euclid(t.g_count)
    } else {
        bi
    };
    e.joint = edge < t.j as f64 * 0.5;
    e.edge = edge - t.j as f64 * 0.5 - 0.5;
    e.cu = if t.g_count > 0 {
        (e.ix as f64 + best_ju) * t.size_u
    } else {
        best_su
    };
    e.cv = best_sv;
    e.hu = t.size_u * 0.5;
    e.hv = t.size * 0.5;
    e
}

#[inline]
fn shade_of(t: &TileRule, k: i32, i: i32, j: i32) -> u8 {
    if t.shades.len() == 1 {
        return t.shades[0];
    }
    let u = hash4(t.seed, k, i, j) as f64 / 4_294_967_296.0;
    for s in 0..t.weights.len() {
        if u < t.weights[s] {
            return t.shades[s];
        }
    }
    *t.shades.last().unwrap()
}

#[inline]
fn recess_of(t: &TileRule, e: &ElemInfo) -> f64 {
    if t.recess[0] == t.recess[1] {
        t.recess[0]
    } else {
        t.recess[0]
            + ((t.recess[1] - t.recess[0])
                * hash4(t.seed ^ 0x5eed, e.k, e.ix, e.iz) as f64)
                / 4_294_967_296.0
    }
}

#[inline]
fn element_key(t: &TileRule, e: &ElemInfo) -> i32 {
    if t.frame != 0 {
        (e.iz & 0xfff) | ((e.dir as i32) << 12)
    } else {
        e.iz
    }
}

struct SiteSample {
    x: f64,
    y: f64,
    z: f64,
    r: f64,
    d: f64,
    h: u32,
}

#[inline]
fn site_at(s: &Sites, seed: i32, i: i32, j: i32, k: i32) -> Option<SiteSample> {
    let h = hash4(seed ^ s.tag, i, j, k);
    if (h as f64) / 4_294_967_296.0 >= s.share {
        return None;
    }
    let a = hash4(seed ^ s.tag ^ 0x5a17e, i, j, k);
    let b = hash4(seed ^ s.tag ^ 0x2b0d5, i, j, k);
    Some(SiteSample {
        x: (i as f64 + (a & 0xffff) as f64 / 65536.0) * s.g as f64,
        y: (j as f64 + (a >> 16) as f64 / 65536.0) * s.g as f64,
        z: (k as f64 + (b & 0xffff) as f64 / 65536.0) * s.g as f64,
        r: s.r0 + (s.r1 - s.r0) * ((b >> 16) as f64 / 65536.0),
        d: s.d0 + (s.d1 - s.d0) * ((h & 0xffff) as f64 / 65536.0),
        h: a ^ b,
    })
}

fn bump_at(s: &Sites, seed: i32, px: f64, py: f64, pz: f64) -> (f64, f64) {
    let half = s.g as f64 * 0.5;
    let i0 = ((px - half) / s.g as f64).floor() as i32;
    let j0 = ((py - half) / s.g as f64).floor() as i32;
    let k0 = ((pz - half) / s.g as f64).floor() as i32;
    let mut best = 0.0;
    let mut best_d = 0.0;
    for c in 0..=1 {
        for b in 0..=1 {
            for a in 0..=1 {
                if let Some(st) = site_at(s, seed, i0 + a, j0 + b, k0 + c) {
                    let dx = px - st.x;
                    let dy = py - st.y;
                    let dz = pz - st.z;
                    let q = (dx * dx + dy * dy + dz * dz) / (st.r * st.r);
                    if q < 1.0 && 1.0 - q > best {
                        best = 1.0 - q;
                        best_d = st.d;
                    }
                }
            }
        }
    }
    (best, best_d)
}

fn sites_near(s: Option<&Sites>, seed: i32, lo: [i32; 3], hi: [i32; 3], pad: f64) -> bool {
    let Some(s) = s else {
        return false;
    };
    let h = s.g as f64 * 0.5;
    let gf = s.g as f64;
    let i0 = ((lo[0] as f64 + 0.5 - pad - h) / gf).floor() as i32;
    let i1 = ((hi[0] as f64 - 0.5 + pad + h) / gf).floor() as i32;
    let j0 = ((lo[1] as f64 + 0.5 - pad - h) / gf).floor() as i32;
    let j1 = ((hi[1] as f64 - 0.5 + pad + h) / gf).floor() as i32;
    let k0 = ((lo[2] as f64 + 0.5 - pad - h) / gf).floor() as i32;
    let k1 = ((hi[2] as f64 - 0.5 + pad + h) / gf).floor() as i32;
    let total = (i1 as i64 - i0 as i64 + 1)
        * (j1 as i64 - j0 as i64 + 1)
        * (k1 as i64 - k0 as i64 + 1);
    if total > 4096 {
        return true;
    }
    for k in k0..=k1 {
        for j in j0..=j1 {
            for i in i0..=i1 {
                if (hash4(seed ^ s.tag, i, j, k) as f64) / 4_294_967_296.0 < s.share {
                    return true;
                }
            }
        }
    }
    false
}

/// Conservative check whether box `[lo, hi)` of a plain-flawed material may hold any flaw.
pub fn flaws_near(t: &TileRule, lo: [i32; 3], hi: [i32; 3]) -> bool {
    let Some(ref f) = t.flaws else {
        return false;
    };
    sites_near(f.pits.as_ref(), f.seed, lo, hi, f.reach)
        || sites_near(
            f.stains.as_ref().map(|st| &st.sites),
            f.seed,
            lo,
            hi,
            f.reach,
        )
        || sites_near(
            f.cracks.as_ref().and_then(|c| c.sites.as_ref()),
            f.seed,
            lo,
            hi,
            0.0,
        )
}

#[derive(Default)]
struct CrackGeom {
    nu: f64,
    nv: f64,
    nx: f64,
    ny: f64,
    nz: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    o: f64,
    sigma: f64,
    end: f64,
    depth: f64,
    lips: f64,
    band: f64,
    key: i32,
}

fn draw_crack(t: &TileRule, f: &CompiledFlaws, e: &ElemInfo) -> Option<CrackGeom> {
    let c = f.cracks.as_ref()?;
    let ek = element_key(t, e);
    let h = hash4(f.seed ^ 0xc4ac, e.k, e.ix, ek);
    if (h as f64) / 4_294_967_296.0 >= c.share {
        return None;
    }
    let a = hash4(f.seed ^ 0x7a9e, e.k, e.ix, ek);
    let b = hash4(f.seed ^ 0x3b1d, e.k, e.ix, ek);
    let g = hash4(f.seed ^ 0x51d2, e.k, e.ix, ek);
    let u1 = (a & 0xffff) as f64 / 65536.0;
    let u3 = (b & 0xffff) as f64 / 65536.0;
    let u4 = (b >> 16) as f64 / 65536.0;
    let mut k = CrackGeom::default();
    let across;
    let t_span;
    if t.frame != 0 {
        let th = if c.grain {
            (if e.hu >= e.hv { std::f64::consts::FRAC_PI_2 } else { 0.0 }) + (u1 - 0.5) * 0.35
        } else {
            u1 * std::f64::consts::PI
        };
        k.nu = js_cos(th);
        k.nv = js_sin(th);
        across = (e.hu * k.nu).abs() + (e.hv * k.nv).abs();
        t_span = (e.hu * k.nv).abs() + (e.hv * k.nu).abs();
        k.band = 0.5 * (k.nu.abs() + k.nv.abs());
    } else {
        let hx = (e.x1 - e.x0 - t.j) as f64 * 0.5;
        let hy = (e.y1 - e.y0 - t.j) as f64 * 0.5;
        let hz = (e.z1 - e.z0 - t.j) as f64 * 0.5;
        let along_x = hx >= hz;
        let hl = if along_x { hx } else { hz };
        let hs = if along_x { hz } else { hx };
        let ph = if c.grain { (u1 - 0.5) * 0.3 } else { (u1 - 0.5) * 1.2 };
        let cp = js_cos(ph);
        let sp = js_sin(ph);
        let on_x = along_x != c.grain;
        k.nx = if on_x { cp } else { 0.0 };
        k.nz = if on_x { 0.0 } else { cp };
        k.ny = sp;
        if c.grain {
            k.tx = if along_x { 1.0 } else { 0.0 };
            k.tz = if along_x { 0.0 } else { 1.0 };
            k.ty = 0.0;
            across = (hs * cp).abs() + (hy * sp).abs();
            t_span = hl;
        } else {
            k.tx = if on_x { -sp } else { 0.0 };
            k.tz = if on_x { 0.0 } else { -sp };
            k.ty = cp;
            across = (hl * cp).abs() + (hy * sp).abs();
            t_span = (hy * cp).abs() + (hl * sp).abs();
        }
        k.band = 0.5 * (k.nx.abs() + k.ny.abs() + k.nz.abs());
    }
    k.o = (2.0 * u3 - 1.0) * 0.3 * across;
    k.sigma = if u4 < 0.5 { -1.0 } else { 1.0 };
    k.end = -t_span + 2.0 * t_span * (c.f0 + (c.f1 - c.f0) * ((g & 0xffff) as f64 / 65536.0));
    k.depth = c.d0 + (c.d1 - c.d0) * ((g >> 16) as f64 / 65536.0);
    k.lips = c.lips * ((h & 0xffff) as f64 / 65536.0);
    k.key = a as i32;
    Some(k)
}

#[inline]
fn jag_at(key: i32, t: f64) -> (f64, f64) {
    let i = t.floor() as i32;
    let r = t - i as f64;
    let a = hash4(key, i, 0x1a9, 3) as f64 / 4_294_967_296.0;
    let b = hash4(key, i + 1, 0x1a9, 3) as f64 / 4_294_967_296.0;
    let jd = (b - a) * 6.0 * r * (1.0 - r);
    (a + (b - a) * r * r * (3.0 - 2.0 * r), jd)
}

#[inline]
fn facing(nx: f64, ny: f64, nz: f64, gx: f64, gy: f64, gz: f64) -> bool {
    let g2 = gx * gx + gy * gy + gz * gz;
    let d = nx * gx + ny * gy + nz * gz;
    g2 == 0.0 || d * d < 0.36 * g2
}

#[allow(clippy::too_many_arguments)]
fn disc_at(
    c: &CrackConfig,
    st: &SiteSample,
    px: f64,
    py: f64,
    pz: f64,
    gx: f64,
    gy: f64,
    gz: f64,
    depth: &dyn DepthField,
) -> Option<(f64, f64, f64)> {
    let u1 = (st.h & 0xffff) as f64 / 65536.0;
    let u2 = (st.h >> 16) as f64 / 65536.0;
    let ax = if c.axis == 3 {
        depth.grain(st.x.floor() as i32, st.y.floor() as i32, st.z.floor() as i32) as i32
    } else {
        c.axis
    };
    let (nx, ny, nz) = if ax >= 0 {
        let th = std::f64::consts::TAU * u1;
        let ca = js_cos(th);
        let sa = js_sin(th);
        match ax {
            0 => (0.0, ca, sa),
            1 => (ca, 0.0, sa),
            _ => (ca, sa, 0.0),
        }
    } else {
        let w = 2.0 * u1 - 1.0;
        let q = (1.0 - w * w).sqrt();
        let ph = std::f64::consts::TAU * u2;
        (q * js_cos(ph), q * js_sin(ph), w)
    };
    let dx = px - st.x;
    let dy = py - st.y;
    let dz = pz - st.z;
    let s = dx * nx + dy * ny + dz * nz;
    let perp2 = dx * dx + dy * dy + dz * dz - s * s;
    if perp2 >= st.r * st.r || !facing(nx, ny, nz, gx, gy, gz) {
        return None;
    }
    let anx = nx.abs();
    let any = ny.abs();
    let anz = nz.abs();
    let a2 = if anx <= any && anx <= anz {
        0
    } else if any <= anz {
        1
    } else {
        2
    };
    let (ex, ey, ez) = match a2 {
        0 => (0.0, nz, -ny),
        1 => (-nz, 0.0, nx),
        _ => (ny, -nx, 0.0),
    };
    let el = {
        let l = (ex * ex + ey * ey + ez * ez).sqrt();
        if l == 0.0 { 1.0 } else { l }
    };
    let (jv, jd) = jag_at(st.h as i32, (dx * ex + dy * ey + dz * ez) / el / 3.0);
    let cs = (s + c.jag * (2.0 * jv - 1.0)).abs();
    let g2 = gx * gx + gy * gy + gz * gz;
    let ng = if g2 > 0.0 {
        (nx * gx + ny * gy + nz * gz) / g2.sqrt()
    } else {
        0.0
    };
    let cd = st
        .d
        .min((1.0 - ng * ng).max(0.0).sqrt() * (st.r - perp2.max(0.0).sqrt()));
    let band = 0.5
        * (anx + any + anz + ((2.0 * c.jag * jd.abs()) / 3.0) * ((ex.abs() + ey.abs() + ez.abs()) / el));
    Some((cs, cd, band))
}

#[allow(clippy::too_many_arguments)]
fn plain_crack(
    f: &CompiledFlaws,
    px: f64,
    py: f64,
    pz: f64,
    gx: f64,
    gy: f64,
    gz: f64,
    depth: &dyn DepthField,
    d: f64,
) -> Option<(f64, f64, f64)> {
    let c = f.cracks.as_ref()?;
    let s = c.sites.as_ref()?;
    let g2 = s.g as f64 * 0.5;
    let i0 = ((px - g2) / s.g as f64).floor() as i32;
    let j0 = ((py - g2) / s.g as f64).floor() as i32;
    let k0 = ((pz - g2) / s.g as f64).floor() as i32;
    let mut edge_hit = None;
    for n in 0..8 {
        if let Some(st) = site_at(s, f.seed, i0 + (n & 1), j0 + ((n >> 1) & 1), k0 + (n >> 2)) {
            if let Some((cs, cd, band)) = disc_at(c, &st, px, py, pz, gx, gy, gz, depth) {
                if d < cd {
                    if cs < band {
                        return Some((cs, cd, band));
                    }
                    if edge_hit.is_none() && cs < band + 1.0 {
                        edge_hit = Some((cs, cd, band));
                    }
                }
            }
        }
    }
    edge_hit
}

#[allow(clippy::too_many_arguments)]
fn flaw_cell(
    t: &TileRule,
    f: &CompiledFlaws,
    e: &ElemInfo,
    m: u8,
    x: i32,
    y: i32,
    z: i32,
    depth: &dyn DepthField,
) -> u8 {
    let (d0, axis, gx, gy, gz) = depth.sample_depth(x, y, z);
    let r = if t.plain { 0.0 } else { recess_of(t, e) };
    if d0 - r >= f.reach {
        return m;
    }
    let g2 = gx * gx + gy * gy + gz * gz;
    if g2 < 1.0 {
        return m;
    }
    let px = x as f64 + 0.5;
    let py = y as f64 + 0.5;
    let pz = z as f64 + 0.5;
    let d = d0 - r;
    let mut dv = d;
    let mut edge_dist = 1e9f64;
    let mut cut_vals: Option<(f64, f64, f64)> = None;
    let mut moved = false;

    if !t.plain {
        let gl = g2.sqrt();
        let (fx, fy, fz) = if t.frame == 2 {
            let dx = px - t.centre[0];
            let dz = pz - t.centre[1];
            let l = {
                let len = (dx * dx + dz * dz).sqrt();
                if len == 0.0 { 1.0 } else { len }
            };
            (dx / l, 0.0, dz / l)
        } else if t.frame == 1 {
            if e.dir == 0 {
                (0.0, 1.0, 0.0)
            } else {
                (cos_dir(e.dir - 1), 0.0, sin_dir(e.dir - 1))
            }
        } else {
            (
                if axis == 0 { 1.0 } else { 0.0 },
                if axis == 1 { 1.0 } else { 0.0 },
                if axis == 2 { 1.0 } else { 0.0 },
            )
        };
        let across = (gx * fx + gy * fy + gz * fz) / gl;
        let sideways = d0 * (1.0 - across * across).max(0.0).sqrt();
        let (mut lu, mut lv, mut lx, mut ly, mut lz) = (0.0, 0.0, 0.0, 0.0, 0.0);
        if t.frame != 0 {
            let ra = if across > 0.0 {
                e.a1 as f64 - e.fa
            } else {
                e.fa - e.a0 as f64
            };
            if ra + 0.5 < d0 || sideways > e.edge + 0.5 {
                return m;
            }
            edge_dist = e.edge;
            let p_turn = if t.layout == 1 {
                t.g_count as f64 * t.size_u
            } else {
                t.u_turn
            };
            lu = e.fu - e.cu;
            if p_turn != 0.0 {
                lu -= p_turn * (lu / p_turn).round();
            }
            lv = e.fv - e.cv;
        } else {
            let ex = if axis == 0 { 1e9 } else { (x - (e.x0 + t.j)).min(e.x1 - 1 - x) as f64 };
            let ey = if axis == 1 { 1e9 } else { (y - (e.y0 + t.j)).min(e.y1 - 1 - y) as f64 };
            let ez = if axis == 2 { 1e9 } else { (z - (e.z0 + t.j)).min(e.z1 - 1 - z) as f64 };
            edge_dist = ex.min(ey).min(ez);
            let ra = match axis {
                0 => (px - (e.x0 + t.j) as f64).min(e.x1 as f64 - px),
                1 => (py - (e.y0 + t.j) as f64).min(e.y1 as f64 - py),
                _ => (pz - (e.z0 + t.j) as f64).min(e.z1 as f64 - pz),
            };
            if ra + 0.5 < d0 || sideways > edge_dist + 0.5 {
                return m;
            }
            lx = px - (e.x0 + t.j + e.x1) as f64 * 0.5;
            ly = py - (e.y0 + t.j + e.y1) as f64 * 0.5;
            lz = pz - (e.z0 + t.j + e.z1) as f64 * 0.5;
        }

        let ek = element_key(t, e);
        if let Some(ref lean) = f.lean {
            if (hash4(f.seed ^ 0x1ea7, e.k, e.ix, ek) as f64) / 4_294_967_296.0 < lean.share {
                let u = (hash4(f.seed ^ 0x1eb8, e.k, e.ix, ek) & 0xffff) as f64 / 65536.0;
                let ramp = if t.frame != 0 {
                    let th = std::f64::consts::TAU * u;
                    let cu = js_cos(th);
                    let sv = js_sin(th);
                    let ext = (e.hu * cu).abs() + (e.hv * sv).abs();
                    if ext > 0.0 { 0.5 + (lu * cu + lv * sv) / (2.0 * ext) } else { 0.0 }
                } else {
                    let hy = (e.y1 - e.y0 - t.j) as f64 * 0.5;
                    if hy > 0.0 {
                        0.5 + (if u < 0.5 { -ly } else { ly }) / (2.0 * hy)
                    } else {
                        0.0
                    }
                };
                dv -= lean.most * ramp.clamp(0.0, 1.0);
                moved = true;
            }
        }

        if let Some(ref cr_cfg) = f.cracks {
            if let Some(cr) = draw_crack(t, f, e) {
                let s = if t.frame != 0 {
                    lu * cr.nu + lv * cr.nv - cr.o
                } else {
                    lx * cr.nx + ly * cr.ny + lz * cr.nz - cr.o
                };
                let a = cr.sigma
                    * if t.frame != 0 {
                        lv * cr.nu - lu * cr.nv
                    } else {
                        lx * cr.tx + ly * cr.ty + lz * cr.tz
                    };
                if s > 0.0 && cr.lips > 0.0 {
                    dv -= cr.lips;
                    moved = true;
                }
                let (nx, ny, nz, wx, wy, wz) = if t.frame != 0 {
                    let (ux, uz, vy, vz) = if t.frame == 2 {
                        let dx = px - t.centre[0];
                        let dz = pz - t.centre[1];
                        let l = {
                            let len = (dx * dx + dz * dz).sqrt();
                            if len == 0.0 { 1.0 } else { len }
                        };
                        let k_sc = (if t.layout == 1 {
                            t.g_count as f64 * t.size_u
                        } else {
                            t.u_turn
                        }) / (std::f64::consts::TAU * l);
                        ((-k_sc * dz) / l, (k_sc * dx) / l, 1.0, 0.0)
                    } else if e.dir != 0 {
                        let g = ts_dir(e.dir - 1);
                        (-g * sin_dir(e.dir - 1), g * cos_dir(e.dir - 1), 1.0, 0.0)
                    } else {
                        (1.0, 0.0, 0.0, 1.0)
                    };
                    (
                        cr.nu * ux,
                        cr.nv * vy,
                        cr.nu * uz + cr.nv * vz,
                        -cr.nv * ux,
                        cr.nu * vy,
                        cr.nu * vz - cr.nv * uz,
                    )
                } else {
                    (cr.nx, cr.ny, cr.nz, cr.tx, cr.ty, cr.tz)
                };
                let nl = {
                    let l = (nx * nx + ny * ny + nz * nz).sqrt();
                    if l == 0.0 { 1.0 } else { l }
                };
                if a < cr.end && facing(nx / nl, ny / nl, nz / nl, gx, gy, gz) {
                    let (jv, jd) = jag_at(cr.key, a / 3.0);
                    let j = cr_cfg.jag * (2.0 * jv - 1.0);
                    let cs = (s + j).abs();
                    let ng = if g2 > 0.0 {
                        (nx * gx + ny * gy + nz * gz) / (nl * g2.sqrt())
                    } else {
                        0.0
                    };
                    let cd = cr
                        .depth
                        .min((1.0 - ng * ng).max(0.0).sqrt() * (cr.end - a));
                    let band = 0.5
                        * (nx.abs()
                            + ny.abs()
                            + nz.abs()
                            + ((2.0 * cr_cfg.jag * jd.abs()) / 3.0)
                                * (wx.abs() + wy.abs() + wz.abs()));
                    cut_vals = Some((cs, cd, band));
                }
            }
        }
    } else if f.cracks.is_some() {
        let mut fx = gx;
        let mut fy = gy;
        let mut fz = gz;
        let gl = g2.sqrt();
        if d0 > 0.5 && gl > 0.0 {
            let (_, _, ngx, ngy, ngz) = depth.sample_depth(
                (px + (gx * d0) / gl).floor() as i32,
                (py + (gy * d0) / gl).floor() as i32,
                (pz + (gz * d0) / gl).floor() as i32,
            );
            fx = ngx;
            fy = ngy;
            fz = ngz;
        }
        cut_vals = plain_crack(f, px, py, pz, fx, fy, fz, depth, d);
    }

    if moved && dv < 0.0 {
        return 0;
    }
    if let Some((cs, cd, band)) = cut_vals {
        if d < cd && cs < band {
            return 0;
        }
    }

    let (mut sx, mut sy, mut sz) = (px, py, pz);
    if (f.chips.is_some() || f.pits.is_some() || f.stains.is_some()) && d0 > 0.0 {
        let gl = g2.sqrt();
        if gl > 0.0 {
            sx += (gx * d0) / gl;
            sy += (gy * d0) / gl;
            sz += (gz * d0) / gl;
        }
    }
    if let Some(ref chips) = f.chips {
        let (b, bd) = bump_at(chips, f.seed, sx, sy, sz);
        if b > 0.0 && d + edge_dist < bd * b {
            return 0;
        }
    }
    if let Some(ref pits) = f.pits {
        let (b, bd) = bump_at(pits, f.seed, sx, sy, sz);
        if b > 0.0 && d < bd * b {
            return 0;
        }
    }

    if let (Some((cs, cd, band)), Some(c)) = (cut_vals, &f.cracks) {
        if c.edge != 0 && d < cd && dv < 2.0 && cs < band + 1.0 {
            return c.edge;
        }
    }
    if let Some(ref worn) = f.worn {
        if edge_dist + dv
            < worn.width * (hash4(f.seed ^ 0x3047, e.k, e.ix, element_key(t, e)) as f64 / 4_294_967_296.0)
        {
            return worn.entry;
        }
    }
    if let Some(ref stains) = f.stains {
        if dv < stains.thick && bump_at(&stains.sites, f.seed, sx, sy, sz).0 > 0.0 {
            return stains.entry;
        }
    }
    m
}

/// Evaluate tiling + flaws at cell `(x, y, z)` for rule `t`.
pub fn tile_cell(t: &TileRule, x: i32, y: i32, z: i32, depth: Option<&dyn DepthField>) -> u8 {
    if t.depth > 0.0 {
        if let Some(df) = depth {
            if df.sample_depth(x, y, z).0 >= t.depth {
                return t.inner;
            }
        }
    }
    if t.plain {
        return match (&t.flaws, depth) {
            (Some(fl), Some(df)) => flaw_cell(t, fl, &ElemInfo::default(), t.only, x, y, z, df),
            _ => t.only,
        };
    }
    let e = element_of(t, x, y, z, depth);
    if e.joint {
        if t.joint_recess > 0.0 {
            if let Some(df) = depth {
                if df.sample_depth(x, y, z).0 < t.joint_recess {
                    return 0;
                }
            }
        }
        return t.joint;
    }
    if t.voids[0] > 0 && e.hollow {
        return 0;
    }
    let m = shade_of(t, e.k, e.ix, e.iz);
    let Some(df) = depth else {
        return m;
    };
    if t.recess[1] <= 0.0 && t.bevel <= 0.0 {
        return match &t.flaws {
            Some(fl) => flaw_cell(t, fl, &e, m, x, y, z, df),
            None => m,
        };
    }
    let (d, axis, _, _, _) = df.sample_depth(x, y, z);
    let r = recess_of(t, &e);
    if d < r {
        return 0;
    }
    if t.bevel > 0.0 && d - r < t.bevel {
        if t.frame != 0 {
            if d - r + e.edge < t.bevel {
                return 0;
            }
        } else {
            let ex = if axis == 0 { 1e9 } else { (x - (e.x0 + t.j)).min(e.x1 - 1 - x) as f64 };
            let ey = if axis == 1 { 1e9 } else { (y - (e.y0 + t.j)).min(e.y1 - 1 - y) as f64 };
            let ez = if axis == 2 { 1e9 } else { (z - (e.z0 + t.j)).min(e.z1 - 1 - z) as f64 };
            if d - r + ex.min(ey).min(ez) < t.bevel {
                return 0;
            }
        }
    }
    match &t.flaws {
        Some(fl) => flaw_cell(t, fl, &e, m, x, y, z, df),
        None => m,
    }
}

/// Element center `[cx, cy, cz]` and deterministic unit id for fracture-along-joints.
pub fn tile_unit(
    tiling: &CompiledTiling,
    x: i32,
    y: i32,
    z: i32,
    m: u8,
    depth: Option<&dyn DepthField>,
) -> Option<[f64; 4]> {
    let t = tiling.owner_of(m)?;
    if t.plain {
        return None;
    }
    let e = element_of(t, x, y, z, depth);
    if e.joint {
        return None;
    }
    let mut side = 0usize;
    let mut cu = e.cu;
    let mut cv = e.cv;
    let (mut bx, mut by, mut bz) = (0.0, 0.0, 0.0);
    if let Some(ref fl) = t.flaws {
        if let Some(cr) = draw_crack(t, fl, &e) {
            let s = if t.frame != 0 {
                let p_turn = if t.layout == 1 {
                    t.g_count as f64 * t.size_u
                } else {
                    t.u_turn
                };
                let mut lu = e.fu - e.cu;
                if p_turn != 0.0 {
                    lu -= p_turn * (lu / p_turn).round();
                }
                lu * cr.nu + (e.fv - e.cv) * cr.nv - cr.o
            } else {
                (x as f64 + 0.5 - (e.x0 + t.j + e.x1) as f64 * 0.5) * cr.nx
                    + (y as f64 + 0.5 - (e.y0 + t.j + e.y1) as f64 * 0.5) * cr.ny
                    + (z as f64 + 0.5 - (e.z0 + t.j + e.z1) as f64 * 0.5) * cr.nz
                    - cr.o
            };
            side = usize::from(s > 0.0);
            let off = cr.o + if side != 0 { 1.5 } else { -1.5 };
            if t.frame != 0 {
                cu += cr.nu * off;
                cv += cr.nv * off;
            } else {
                bx = cr.nx * off;
                by = cr.ny * off;
                bz = cr.nz * off;
            }
        }
    }
    let (ox, oy, oz) = if t.frame == 0 {
        (
            (e.x0 + t.j + e.x1) as f64 * 0.5 + bx,
            (e.y0 + t.j + e.y1) as f64 * 0.5 + by,
            (e.z0 + t.j + e.z1) as f64 * 0.5 + bz,
        )
    } else if t.frame == 2 {
        let th = if t.layout == 1 {
            cu / (t.g_count as f64 * t.size_u)
        } else {
            cu / t.u_turn
        };
        (
            t.centre[0] + e.ca * js_cos(std::f64::consts::TAU * th),
            t.o[1] as f64 + cv,
            t.centre[1] + e.ca * js_sin(std::f64::consts::TAU * th),
        )
    } else if e.dir == 0 {
        (t.o[0] as f64 + cu, t.o[1] as f64 + e.ca, t.o[2] as f64 + cv)
    } else {
        let c = cos_dir(e.dir - 1);
        let s = sin_dir(e.dir - 1);
        let g = ts_dir(e.dir - 1);
        (
            t.o[0] as f64 + e.ca * c - g * cu * s,
            t.o[1] as f64 + cv,
            t.o[2] as f64 + g * cu * c + e.ca * s,
        )
    };
    let tag = if t.frame == 0 {
        0
    } else if t.frame == 1 {
        1 + e.dir
    } else {
        15
    };
    let id = (((((256 + t.index + side * MOST_RULES) * 16 + tag) as f64) * 4096.0
        + (e.k & 4095) as f64)
        * 4096.0
        + (e.ix & 4095) as f64)
        * 4096.0
        + (e.iz & 4095) as f64;
    Some([ox, oy, oz, id])
}
