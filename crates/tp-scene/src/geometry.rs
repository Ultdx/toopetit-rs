//! Procedural `voxel-object` v1 validator and compiler (`geometry.ts` parity).
//!
//! Supports all 34 CSG, profile, sweep, array, SDF, field, and paint operations, plus `edits`,
//! `voxelOverrides`, `fill.mode = "surface"`, `blocky`, `masonry` (`solid` & `hollow`), `tiling`,
//! `flaws`, conservative brick-wise pruning (`classify` / `fill`), exact/Lipschitz `distance`,
//! `distance_within`, and `masonry_unit`. Fully thread-safe (`Send + Sync`).

use std::sync::{Arc, RwLock};

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tp_math::{IVec3, hypot2, hypot3, js_cos, js_sin};
use tp_voxel::{BRICK_CELLS, GeneratorView, Palette, VoxelGenerator};

use crate::curves::{sample_curve, transport_frames, validate_curve};
use crate::error::SceneError;
use crate::fields::{CompiledField, DistanceFn, compile_field, validate_field};
use crate::tiling::{
    CompiledTiling, DepthField, compile_tiling, face_direction, flaws_near, tile_cell, tile_unit,
    validate_plain_flaws, validate_tiling_rule, validate_tiling_rules,
};

pub const MAX_NODES: usize = 4096;
pub const MAX_DEPTH: usize = 64;
pub const MAX_DIM: i32 = 1024;
pub const MAX_DISTANCE_COPIES: i64 = 4096;
pub const MAX_OVERRIDES: usize = 262_144;
pub const MAX_TURN_DEG: f64 = 135.0;
pub const MAX_RING: usize = 1024;

const OPS: &[&str] = &[
    "box",
    "sphere",
    "ellipsoid",
    "cylinder",
    "cone",
    "union",
    "difference",
    "intersection",
    "instance",
    "clip",
    "repeat",
    "extrude",
    "revolve",
    "capsule",
    "torus",
    "roundedBox",
    "pyramid",
    "halfSpace",
    "wedge",
    "polyhedron",
    "sweep",
    "mirror",
    "radialArray",
    "pathArray",
    "symmetricDifference",
    "complement",
    "offset",
    "shell",
    "smoothUnion",
    "displace",
    "threshold",
    "paint",
    "paintByField",
    "paintByNormal",
];

/// Anchor point attached to a `voxel-object` document (Phase 21 SDK).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentAnchor {
    pub position: [f64; 3],
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub up: Option<[f64; 3]>,
}

/// Bounds of a `voxel-object` document (`min` must be `[0, 0, 0]`, `max` integer dims).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentBounds {
    pub min: [i32; 3],
    pub max: [i32; 3],
}

/// Single voxel override inside a `voxel-object` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelOverride {
    pub at: [i32; 3],
    #[serde(default)]
    pub set: Option<Value>,
    #[serde(default)]
    pub erase: Option<bool>,
    #[serde(default)]
    pub paint: Option<Value>,
}

/// `voxel-object` v1 document representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObjectDocument {
    pub format: String,
    pub version: u32,
    pub bounds: DocumentBounds,
    #[serde(default)]
    pub definitions: FxHashMap<String, Value>,
    pub root: Value,
    #[serde(default)]
    pub fill: Option<Value>,
    #[serde(default)]
    pub seed: Option<i32>,
    #[serde(default)]
    pub blocky: Option<bool>,
    #[serde(default)]
    pub masonry: Option<Value>,
    #[serde(default)]
    pub tiling: Option<Value>,
    #[serde(default)]
    pub flaws: Option<Value>,
    #[serde(default)]
    pub edits: Vec<Value>,
    #[serde(default)]
    pub anchors: FxHashMap<String, DocumentAnchor>,
    #[serde(default)]
    pub voxel_overrides: Vec<VoxelOverride>,
    #[serde(default)]
    pub cache: Option<Value>,
}

pub fn is_geometry_value(v: &Value) -> bool {
    v.get("format").and_then(Value::as_str) == Some("voxel-object")
}

/// Voxel dimensions of a document at uniform `scale`, rounded up.
pub fn geometry_size(doc: &ObjectDocument, scale: f64) -> [i32; 3] {
    [
        ((doc.bounds.max[0] as f64 * scale).ceil() as i32).max(1),
        ((doc.bounds.max[1] as f64 * scale).ceil() as i32).max(1),
        ((doc.bounds.max[2] as f64 * scale).ceil() as i32).max(1),
    ]
}

fn as_finite(v: &Value) -> Option<f64> {
    let f = v.as_f64()?;
    if f.is_finite() { Some(f) } else { None }
}

fn as_int(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    let f = v.as_f64()?;
    if f.is_finite() && f.fract() == 0.0 && f.abs() <= 9e15 {
        Some(f as i64)
    } else {
        None
    }
}

fn as_vec(v: &Value, n: usize) -> Option<Vec<f64>> {
    let arr = v.as_array()?;
    if arr.len() != n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for x in arr {
        out.push(as_finite(x)?);
    }
    Some(out)
}

fn as_vec3(v: &Value) -> Option<[f64; 3]> {
    let a = as_vec(v, 3)?;
    Some([a[0], a[1], a[2]])
}

fn as_vec2(v: &Value) -> Option<[f64; 2]> {
    let a = as_vec(v, 2)?;
    Some([a[0], a[1]])
}

fn resolve_mat_val(v: &Value, palette: &Palette) -> Result<u8, SceneError> {
    if let Some(s) = v.as_str() {
        palette
            .material_index(s)
            .map_err(|_| SceneError::UnknownMaterial(s.to_string()))
    } else if let Some(n) = as_int(v) {
        if (0..=255).contains(&n) && palette.material(n as u8).is_some() {
            Ok(n as u8)
        } else {
            Err(SceneError::UnknownMaterial(n.to_string()))
        }
    } else {
        Err(SceneError::UnknownMaterial(v.to_string()))
    }
}

#[derive(Debug, Clone)]
struct Profile {
    convex: bool,
    lo: [f64; 2],
    hi: [f64; 2],
    kind: ProfileKind,
}

#[derive(Debug, Clone)]
enum ProfileKind {
    Circle {
        center: [f64; 2],
        r: f64,
        r2: f64,
    },
    Polygon {
        ax: Vec<f64>,
        ay: Vec<f64>,
        bx: Vec<f64>,
        by: Vec<f64>,
    },
}

impl Profile {
    #[inline]
    fn inside(&self, x: f64, y: f64) -> bool {
        match &self.kind {
            ProfileKind::Circle { center, r2, .. } => {
                let dx = x - center[0];
                let dy = y - center[1];
                dx * dx + dy * dy <= *r2
            }
            ProfileKind::Polygon { ax, ay, bx, by } => {
                if x < self.lo[0] || y < self.lo[1] || x > self.hi[0] || y > self.hi[1] {
                    return false;
                }
                let mut odd = false;
                for i in 0..ax.len() {
                    if (ay[i] > y) != (by[i] > y)
                        && x < ((bx[i] - ax[i]) * (y - ay[i])) / (by[i] - ay[i]) + ax[i]
                    {
                        odd = !odd;
                    }
                }
                odd
            }
        }
    }

    #[inline]
    fn dist(&self, x: f64, y: f64) -> f64 {
        match &self.kind {
            ProfileKind::Circle { center, r, .. } => hypot2(x - center[0], y - center[1]) - r,
            ProfileKind::Polygon { ax, ay, bx, by } => {
                let mut d2 = f64::INFINITY;
                let mut odd = false;
                for i in 0..ax.len() {
                    let ex = bx[i] - ax[i];
                    let ey = by[i] - ay[i];
                    let px = x - ax[i];
                    let py = y - ay[i];
                    let l2 = ex * ex + ey * ey;
                    let t = if l2 > 0.0 {
                        ((px * ex + py * ey) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dx = px - t * ex;
                    let dy = py - t * ey;
                    d2 = d2.min(dx * dx + dy * dy);
                    if (ay[i] > y) != (by[i] > y) && x < (ex * (y - ay[i])) / ey + ax[i] {
                        odd = !odd;
                    }
                }
                if odd { -d2.sqrt() } else { d2.sqrt() }
            }
        }
    }
}

fn crosses(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> f64 {
        let v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }
    };
    orient(a, b, c) * orient(a, b, d) < 0.0 && orient(c, d, a) * orient(c, d, b) < 0.0
}

fn parse_profile(p: &Value, path: &str) -> Result<Profile, SceneError> {
    let obj = p
        .as_object()
        .ok_or_else(|| SceneError::geometry(format!("{path}: expected profile (polygon or circle)")))?;
    let op = obj.get("op").and_then(Value::as_str).unwrap_or("");
    if op == "circle" {
        let r = obj
            .get("radius")
            .and_then(as_finite)
            .filter(|&v| v > 0.0)
            .ok_or_else(|| SceneError::geometry(format!("{path}.radius: expected positive number")))?;
        let center = match obj.get("center") {
            None => [0.0, 0.0],
            Some(v) => as_vec2(v).ok_or_else(|| {
                SceneError::geometry(format!("{path}.center: expected [x, y]"))
            })?,
        };
        return Ok(Profile {
            convex: true,
            lo: [center[0] - r, center[1] - r],
            hi: [center[0] + r, center[1] + r],
            kind: ProfileKind::Circle {
                center,
                r,
                r2: r * r,
            },
        });
    }
    if op != "polygon" {
        return Err(SceneError::geometry(format!(
            "{path}.op: unknown profile op '{op}'"
        )));
    }
    let mut rings_raw: Vec<(&Value, String)> = vec![(
        obj.get("points").unwrap_or(&Value::Null),
        format!("{path}.points"),
    )];
    if let Some(holes) = obj.get("holes").and_then(Value::as_array) {
        for (i, h) in holes.iter().enumerate() {
            rings_raw.push((h, format!("{path}.holes[{i}]")));
        }
    }
    let mut rings: Vec<Vec<[f64; 2]>> = Vec::with_capacity(rings_raw.len());
    for (rv, where_p) in rings_raw {
        let arr = rv.as_array().ok_or_else(|| {
            SceneError::geometry(format!("{where_p}: expected 3 to {MAX_RING} [x, y] points"))
        })?;
        if arr.len() < 3 || arr.len() > MAX_RING {
            return Err(SceneError::geometry(format!(
                "{where_p}: expected 3 to {MAX_RING} [x, y] points"
            )));
        }
        let mut ring = Vec::with_capacity(arr.len());
        for q in arr {
            ring.push(as_vec2(q).ok_or_else(|| {
                SceneError::geometry(format!("{where_p}: expected finite [x, y] points"))
            })?);
        }
        rings.push(ring);
    }

    let mut edges: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for ring in &rings {
        for i in 0..ring.len() {
            edges.push((ring[i], ring[(i + 1) % ring.len()]));
        }
    }
    for i in 0..edges.len() {
        for j in (i + 1)..edges.len() {
            if crosses(edges[i].0, edges[i].1, edges[j].0, edges[j].1) {
                return Err(SceneError::geometry(format!(
                    "{path}: self-intersecting profile contour"
                )));
            }
        }
    }
    let ax: Vec<f64> = edges.iter().map(|e| e.0[0]).collect();
    let ay: Vec<f64> = edges.iter().map(|e| e.0[1]).collect();
    let bx: Vec<f64> = edges.iter().map(|e| e.1[0]).collect();
    let by: Vec<f64> = edges.iter().map(|e| e.1[1]).collect();
    let lo = [
        ax.iter().copied().fold(f64::INFINITY, f64::min),
        ay.iter().copied().fold(f64::INFINITY, f64::min),
    ];
    let hi = [
        ax.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ay.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    ];

    let mut sign = 0.0f64;
    let mut convex = rings.len() == 1;
    for i in 0..ax.len() {
        if !convex {
            break;
        }
        let j = (i + 1) % ax.len();
        let c = (bx[i] - ax[i]) * (by[j] - ay[j]) - (by[i] - ay[i]) * (bx[j] - ax[j]);
        let s = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 };
        if s != 0.0 && sign != 0.0 && s != sign {
            convex = false;
        }
        if s != 0.0 {
            sign = s;
        }
    }
    Ok(Profile {
        convex,
        lo,
        hi,
        kind: ProfileKind::Polygon { ax, ay, bx, by },
    })
}

fn parse_polyhedron(planes_val: &Value, path: &str) -> Result<(Vec<f64>, [f64; 3], [f64; 3]), SceneError> {
    let arr = planes_val.as_array().ok_or_else(|| {
        SceneError::geometry(format!("{path}: expected 4 to 64 planes [nx, ny, nz, d]"))
    })?;
    if arr.len() < 4 || arr.len() > 64 {
        return Err(SceneError::geometry(format!(
            "{path}: expected 4 to 64 planes [nx, ny, nz, d]"
        )));
    }
    let mut p_list: Vec<[f64; 4]> = Vec::with_capacity(arr.len());
    for pv in arr {
        let p = as_vec(pv, 4).ok_or_else(|| {
            SceneError::geometry(format!("{path}: expected [nx, ny, nz, d]"))
        })?;
        let l = hypot3(p[0], p[1], p[2]);
        if !(l > 0.0) {
            return Err(SceneError::geometry(format!(
                "{path}: plane normal must be non-zero"
            )));
        }
        p_list.push([p[0] / l, p[1] / l, p[2] / l, p[3] / l]);
    }
    let inside = |x: [f64; 3], eps: f64| {
        p_list
            .iter()
            .all(|p| p[0] * x[0] + p[1] * x[1] + p[2] * x[2] <= p[3] + eps)
    };
    for i in 0..p_list.len() {
        for j in (i + 1)..p_list.len() {
            let u = [
                p_list[i][1] * p_list[j][2] - p_list[i][2] * p_list[j][1],
                p_list[i][2] * p_list[j][0] - p_list[i][0] * p_list[j][2],
                p_list[i][0] * p_list[j][1] - p_list[i][1] * p_list[j][0],
            ];
            if hypot3(u[0], u[1], u[2]) < 1e-9 {
                continue;
            }
            for s in [1.0, -1.0] {
                if p_list
                    .iter()
                    .all(|p| s * (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) <= 1e-9)
                {
                    return Err(SceneError::geometry(format!("{path}: unbounded polyhedron")));
                }
            }
        }
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..p_list.len() {
        for j in (i + 1)..p_list.len() {
            for k in (j + 1)..p_list.len() {
                let (a, b, c) = (p_list[i], p_list[j], p_list[k]);
                let det = a[0] * (b[1] * c[2] - b[2] * c[1])
                    - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]);
                if det.abs() < 1e-9 {
                    continue;
                }
                let solve = |col: usize| -> f64 {
                    let mut m = [[a[0], a[1], a[2]], [b[0], b[1], b[2]], [c[0], c[1], c[2]]];
                    m[0][col] = a[3];
                    m[1][col] = b[3];
                    m[2][col] = c[3];
                    (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
                        / det
                };
                let x = [solve(0), solve(1), solve(2)];
                if !inside(x, 1e-6) {
                    continue;
                }
                for q in 0..3 {
                    lo[q] = lo[q].min(x[q]);
                    hi[q] = hi[q].max(x[q]);
                }
            }
        }
    }
    if !(lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2]) {
        return Err(SceneError::geometry(format!("{path}: empty or flat polyhedron")));
    }
    let flat: Vec<f64> = p_list.into_iter().flat_map(|p| p.into_iter()).collect();
    Ok((flat, lo, hi))
}

fn value_list(v: Option<&Value>) -> Vec<Value> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => arr.clone(),
        Some(one) => vec![one.clone()],
    }
}

/// Apply `doc.edits` onto `doc.root` in order to produce the combined design tree.
pub fn design_root(doc: &ObjectDocument) -> Value {
    let mut root = doc.root.clone();
    for e in &doc.edits {
        let op = e.get("op").and_then(Value::as_str).unwrap_or("");
        let mut shape = e["shape"].clone();
        if op != "paint" {
            if let Some(mat) = e.get("material") {
                if let Some(obj) = shape.as_object_mut() {
                    obj.insert("material".into(), mat.clone());
                }
            }
        }
        let mut m = Map::new();
        match op {
            "add" => {
                m.insert("op".into(), Value::String("union".into()));
                m.insert("children".into(), Value::Array(vec![root, shape]));
            }
            "subtract" => {
                m.insert("op".into(), Value::String("difference".into()));
                m.insert("base".into(), root);
                m.insert("subtract".into(), Value::Array(vec![shape]));
            }
            "intersect" => {
                m.insert("op".into(), Value::String("intersection".into()));
                m.insert("children".into(), Value::Array(vec![root, shape]));
            }
            _ => {
                m.insert("op".into(), Value::String("paint".into()));
                m.insert("material".into(), e["material"].clone());
                m.insert("child".into(), root);
                m.insert("region".into(), shape);
            }
        }
        root = Value::Object(m);
    }
    root
}

/// Validate a `voxel-object` v1 document with detailed English JSON-path error messages.
pub fn validate_geometry(
    doc: &ObjectDocument,
    where_name: &str,
    palette: Option<&Palette>,
) -> Result<(), SceneError> {
    let fail = |path: &str, msg: &str| SceneError::geometry(format!("{where_name}{path}: {msg}"));
    if doc.format != "voxel-object" {
        return Err(fail("", "expected format 'voxel-object'"));
    }
    if doc.version != 1 {
        return Err(fail(".version", "expected version 1"));
    }
    if doc.bounds.min != [0, 0, 0] {
        return Err(fail(".bounds.min", "expected [0, 0, 0]"));
    }
    if doc.bounds.max.iter().any(|&v| v <= 0 || v > MAX_DIM) {
        return Err(fail(".bounds.max", &format!("expected integers in 1..={MAX_DIM}")));
    }
    if let Some(ref c) = doc.cache {
        if !c.is_null() {
            return Err(fail(".cache", "expected null"));
        }
    }
    let fill_mode = doc
        .fill
        .as_ref()
        .and_then(|f| f.get("mode"))
        .and_then(Value::as_str);
    if doc.fill.is_some() && !matches!(fill_mode, Some("solid" | "surface")) {
        return Err(fail(".fill.mode", "expected 'solid' or 'surface'"));
    }
    let is_surface = fill_mode == Some("surface");

    let masonry_list = value_list(doc.masonry.as_ref());
    if doc.masonry.is_some() {
        if is_surface {
            return Err(fail(".masonry", "cannot be combined with fill.mode 'surface'"));
        }
        if masonry_list.is_empty() || masonry_list.len() > 8 {
            return Err(fail(".masonry", "expected 1 to 8 rules"));
        }
        for (i, r) in masonry_list.iter().enumerate() {
            let p = format!(".masonry[{i}]");
            if r.get("only").is_none() || r.get("material").is_none() {
                return Err(fail(&p, "'only' and 'material' are required"));
            }
            if let Some(k) = r.get("kind") {
                if !matches!(k.as_str(), Some("solid" | "hollow")) {
                    return Err(fail(&format!("{p}.kind"), "expected 'solid' or 'hollow'"));
                }
            }
            for k in ["course", "length", "joint", "depth", "wall"] {
                if let Some(v) = r.get(k) {
                    if !as_int(v).is_some_and(|n| (1..=256).contains(&n)) {
                        return Err(fail(&format!("{p}.{k}"), "expected integer in 1..=256"));
                    }
                }
            }
            if r.get("kind").and_then(Value::as_str) != Some("hollow") {
                let len = r.get("length").and_then(as_int).unwrap_or(16);
                if len % 2 != 0 {
                    return Err(fail(&format!("{p}.length"), "expected even brick length"));
                }
            }
            if let Some(off) = r.get("offset") {
                let ok = off
                    .as_array()
                    .is_some_and(|a| a.len() == 3 && a.iter().all(|v| as_int(v).is_some()));
                if !ok {
                    return Err(fail(&format!("{p}.offset"), "expected integer [x, y, z]"));
                }
            }
            if let Some(ch) = r.get("channels") {
                let ok = ch.as_array().is_some_and(|a| {
                    a.len() == 2 && a.iter().all(|v| as_int(v).is_some_and(|n| (1..=8).contains(&n)))
                });
                if !ok {
                    return Err(fail(&format!("{p}.channels"), "expected [across, up] in 1..=8"));
                }
            }
            if let Some(pal) = palette {
                resolve_mat_val(&r["only"], pal)?;
                resolve_mat_val(&r["material"], pal)?;
            }
        }
    }

    let tiling_list = value_list(doc.tiling.as_ref());
    if doc.tiling.is_some() {
        if is_surface {
            return Err(fail(".tiling", "cannot be combined with fill.mode 'surface'"));
        }
        for (i, r) in tiling_list.iter().enumerate() {
            validate_tiling_rule(r, i, palette)?;
        }
        if let Some(pal) = palette {
            validate_tiling_rules(&tiling_list, &masonry_list, pal)?;
        }
    }

    if let Some(ref fl) = doc.flaws {
        if is_surface {
            return Err(fail(".flaws", "cannot be combined with fill.mode 'surface'"));
        }
        validate_plain_flaws(fl, &tiling_list, &masonry_list, palette)?;
    }

    let mut count = 0usize;

    fn distance_check(
        n: &Value,
        p: &str,
        defs: &FxHashMap<String, Value>,
        seen: &[String],
    ) -> Result<(), SceneError> {
        let Some(obj) = n.as_object() else { return Ok(()) };
        let op = obj.get("op").and_then(Value::as_str).unwrap_or("");
        if op == "sweep" && obj.get("caps").and_then(Value::as_str) == Some("flat") {
            return Err(SceneError::geometry(format!(
                "{p}: flat-capped sweep tube has no signed distance (use caps 'round')"
            )));
        }
        if op == "repeat" {
            if let Some(cnt) = obj.get("count").and_then(Value::as_array) {
                let prod = cnt
                    .iter()
                    .filter_map(as_int)
                    .fold(1i64, |acc, v| acc.saturating_mul(v));
                if prod > MAX_DISTANCE_COPIES {
                    return Err(SceneError::geometry(format!(
                        "{p}: repeat exceeds {MAX_DISTANCE_COPIES} copies under a distance op"
                    )));
                }
            }
        }
        if op == "instance" {
            if let Some(r) = obj.get("ref").and_then(Value::as_str) {
                if !seen.iter().any(|s| s == r) {
                    if let Some(def) = defs.get(r) {
                        let mut next_seen = seen.to_vec();
                        next_seen.push(r.to_string());
                        return distance_check(def, &format!(".definitions.{r}"), defs, &next_seen);
                    }
                }
            }
        }
        for k in ["child", "base", "region", "of"] {
            if let Some(sub) = obj.get(k) {
                distance_check(sub, &format!("{p}.{k}"), defs, seen)?;
            }
        }
        for k in ["children", "subtract"] {
            if let Some(arr) = obj.get(k).and_then(Value::as_array) {
                for (i, c) in arr.iter().enumerate() {
                    distance_check(c, &format!("{p}.{k}[{i}]"), defs, seen)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        node: &Value,
        path: &str,
        depth: usize,
        stack: &[String],
        cut: bool,
        count: &mut usize,
        defs: &FxHashMap<String, Value>,
        palette: Option<&Palette>,
    ) -> Result<(), SceneError> {
        *count += 1;
        if *count > MAX_NODES {
            return Err(SceneError::geometry(format!(
                "{path}: exceeds {MAX_NODES} nodes"
            )));
        }
        if depth > MAX_DEPTH {
            return Err(SceneError::geometry(format!("{path}: tree too deep")));
        }
        let obj = node
            .as_object()
            .ok_or_else(|| SceneError::geometry(format!("{path}: expected node object")))?;
        let op = obj
            .get("op")
            .and_then(Value::as_str)
            .filter(|s| OPS.contains(s))
            .ok_or_else(|| {
                SceneError::geometry(format!(
                    "{path}.op: unknown operation {:?}",
                    obj.get("op")
                ))
            })?;
        if let (Some(mat), Some(pal)) = (obj.get("material"), palette) {
            resolve_mat_val(mat, pal).map_err(|e| {
                SceneError::geometry(format!("{path}.material: {e}"))
            })?;
        }
        if let Some(t) = obj.get("transform") {
            if let Some(pos) = t.get("position") {
                if as_vec3(pos).is_none() {
                    return Err(SceneError::geometry(format!(
                        "{path}.transform.position: expected [x, y, z]"
                    )));
                }
            }
            if let Some(rot) = t.get("rotation") {
                let ok = as_vec(rot, 4).is_some_and(|q| {
                    ((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt() - 1.0).abs()
                        <= 1e-3
                });
                if !ok {
                    return Err(SceneError::geometry(format!(
                        "{path}.transform.rotation: expected normalized quaternion"
                    )));
                }
            }
            if let Some(sc) = t.get("scale") {
                if !as_finite(sc).is_some_and(|v| v > 0.0) {
                    return Err(SceneError::geometry(format!(
                        "{path}.transform.scale: expected positive uniform scale"
                    )));
                }
            }
        }
        let pos_num = |k: &str| -> Result<f64, SceneError> {
            obj.get(k)
                .and_then(as_finite)
                .filter(|&v| v > 0.0)
                .ok_or_else(|| {
                    SceneError::geometry(format!("{path}.{k}: expected positive number"))
                })
        };
        let visit_dist = |sub: &Value, sub_path: &str, cnt: &mut usize| -> Result<(), SceneError> {
            visit(sub, sub_path, 1, &[], false, cnt, defs, palette)?;
            distance_check(sub, sub_path, defs, &[])
        };

        match op {
            "box" | "wedge" | "pyramid" => {
                if !obj
                    .get("size")
                    .and_then(as_vec3)
                    .is_some_and(|v| v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.size: expected positive [x, y, z]"
                    )));
                }
            }
            "sphere" => {
                pos_num("radius")?;
            }
            "ellipsoid" => {
                if !obj
                    .get("radii")
                    .and_then(as_vec3)
                    .is_some_and(|v| v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.radii: expected positive [rx, ry, rz]"
                    )));
                }
            }
            "cylinder" => {
                pos_num("radius")?;
                pos_num("height")?;
            }
            "cone" => {
                pos_num("radiusBottom")?;
                pos_num("height")?;
                if let Some(rt) = obj.get("radiusTop") {
                    if !as_finite(rt).is_some_and(|v| v >= 0.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.radiusTop: expected non-negative number"
                        )));
                    }
                }
            }
            "union" | "intersection" | "symmetricDifference" => {
                let min = if op == "symmetricDifference" { 2 } else { 1 };
                let arr = obj
                    .get("children")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() >= min)
                    .ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.children: expected at least {min} child node(s)"
                        ))
                    })?;
                let child_cut = op == "intersection";
                for (i, c) in arr.iter().enumerate() {
                    visit(
                        c,
                        &format!("{path}.children[{i}]"),
                        depth + 1,
                        stack,
                        child_cut,
                        count,
                        defs,
                        palette,
                    )?;
                }
            }
            "difference" => {
                visit(
                    obj.get("base").unwrap_or(&Value::Null),
                    &format!("{path}.base"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
                let arr = obj
                    .get("subtract")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.subtract: expected at least 1 node"
                        ))
                    })?;
                for (i, c) in arr.iter().enumerate() {
                    visit(
                        c,
                        &format!("{path}.subtract[{i}]"),
                        depth + 1,
                        stack,
                        true,
                        count,
                        defs,
                        palette,
                    )?;
                }
            }
            "extrude" => {
                parse_profile(obj.get("profile").unwrap_or(&Value::Null), &format!("{path}.profile"))?;
                pos_num("depth")?;
            }
            "revolve" => {
                let pr = parse_profile(
                    obj.get("profile").unwrap_or(&Value::Null),
                    &format!("{path}.profile"),
                )?;
                if pr.lo[0] < 0.0 {
                    return Err(SceneError::geometry(format!(
                        "{path}.profile: expected non-negative radii (x >= 0)"
                    )));
                }
                if let Some(a) = obj.get("angle") {
                    if !as_finite(a).is_some_and(|v| v > 0.0 && v <= 360.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.angle: expected 0 < angle <= 360 degrees"
                        )));
                    }
                }
            }
            "polyhedron" => {
                parse_polyhedron(obj.get("planes").unwrap_or(&Value::Null), &format!("{path}.planes"))?;
            }
            "sweep" => {
                let cv = obj.get("curve").unwrap_or(&Value::Null);
                validate_curve(cv, &format!("{path}.curve"), 0)?;
                let has_r = obj.contains_key("radius");
                let has_p = obj.contains_key("profile");
                if has_r == has_p {
                    return Err(SceneError::geometry(format!(
                        "{path}: specify exactly one of radius or profile"
                    )));
                }
                if has_r {
                    pos_num("radius")?;
                    if let Some(caps) = obj.get("caps") {
                        if !matches!(caps.as_str(), Some("round" | "flat")) {
                            return Err(SceneError::geometry(format!(
                                "{path}.caps: expected 'round' or 'flat'"
                            )));
                        }
                    }
                } else {
                    parse_profile(obj.get("profile").unwrap_or(&Value::Null), &format!("{path}.profile"))?;
                    if let Some(up) = obj.get("up") {
                        if !as_vec3(up).is_some_and(|u| hypot3(u[0], u[1], u[2]) > 0.0) {
                            return Err(SceneError::geometry(format!(
                                "{path}.up: expected non-zero [x, y, z]"
                            )));
                        }
                    }
                    let poly = sample_curve(cv)?;
                    let n = poly.points.len() / 3;
                    let limit = if poly.closed { n + 1 } else { n - 1 };
                    let cos_lim = js_cos(MAX_TURN_DEG.to_radians());
                    for i in 1..limit {
                        let a = i - 1;
                        let b = i % n;
                        let c = (i + 1) % n;
                        let u = [
                            poly.points[3 * b] - poly.points[3 * a],
                            poly.points[3 * b + 1] - poly.points[3 * a + 1],
                            poly.points[3 * b + 2] - poly.points[3 * a + 2],
                        ];
                        let v = [
                            poly.points[3 * c] - poly.points[3 * b],
                            poly.points[3 * c + 1] - poly.points[3 * b + 1],
                            poly.points[3 * c + 2] - poly.points[3 * b + 2],
                        ];
                        let cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
                            / (hypot3(u[0], u[1], u[2]) * hypot3(v[0], v[1], v[2]));
                        if cos < cos_lim {
                            return Err(SceneError::geometry(format!(
                                "{path}.curve: turn exceeds {MAX_TURN_DEG} degrees"
                            )));
                        }
                    }
                }
            }
            "mirror" => {
                if !obj
                    .get("normal")
                    .and_then(as_vec3)
                    .is_some_and(|v| hypot3(v[0], v[1], v[2]) > 0.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.normal: expected non-zero [x, y, z]"
                    )));
                }
                if let Some(o) = obj.get("offset") {
                    if as_finite(o).is_none() {
                        return Err(SceneError::geometry(format!(
                            "{path}.offset: expected finite number"
                        )));
                    }
                }
                *count += 1;
                if *count > MAX_NODES {
                    return Err(SceneError::geometry(format!("{path}: exceeds {MAX_NODES} nodes")));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "radialArray" => {
                let n = obj
                    .get("count")
                    .and_then(as_int)
                    .filter(|&v| (1..=1024).contains(&v))
                    .ok_or_else(|| {
                        SceneError::geometry(format!("{path}.count: expected integer 1..=1024"))
                    })?;
                if let Some(a) = obj.get("angle") {
                    if !as_finite(a).is_some_and(|v| v > 0.0 && v <= 360.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.angle: expected 0 < angle <= 360"
                        )));
                    }
                }
                // (its child is one, stood `count` times: a node, and one more every 64 copies)
                *count += 1 + n as usize / 64;
                if *count > MAX_NODES {
                    return Err(SceneError::geometry(format!("{path}: exceeds {MAX_NODES} nodes")));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "pathArray" => {
                let cv = obj.get("curve").unwrap_or(&Value::Null);
                validate_curve(cv, &format!("{path}.curve"), 0)?;
                let n = obj
                    .get("count")
                    .and_then(as_int)
                    .filter(|&v| (1..=1024).contains(&v))
                    .ok_or_else(|| {
                        SceneError::geometry(format!("{path}.count: expected integer 1..=1024"))
                    })?;
                if n < 2 && !sample_curve(cv)?.closed {
                    return Err(SceneError::geometry(format!(
                        "{path}.count: expected >= 2 on open curve"
                    )));
                }
                if let Some(up) = obj.get("up") {
                    if !as_vec3(up).is_some_and(|u| hypot3(u[0], u[1], u[2]) > 0.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.up: expected non-zero [x, y, z]"
                        )));
                    }
                }
                // (its child is one, stood `count` times: a node, and one more every 64 copies)
                *count += 1 + n as usize / 64;
                if *count > MAX_NODES {
                    return Err(SceneError::geometry(format!("{path}: exceeds {MAX_NODES} nodes")));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "complement" | "clip" => {
                let mn = obj.get("min").and_then(as_vec3);
                let mx = obj.get("max").and_then(as_vec3);
                match (mn, mx) {
                    (Some(a), Some(b)) if a[0] < b[0] && a[1] < b[1] && a[2] < b[2] => {}
                    _ => {
                        return Err(SceneError::geometry(format!(
                            "{path}: expected valid {{ min, max }} box"
                        )));
                    }
                }
                if op == "complement" && !obj.contains_key("material") {
                    return Err(SceneError::geometry(format!(
                        "{path}.material: explicit material required for complement"
                    )));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "offset" => {
                if !obj
                    .get("distance")
                    .and_then(as_finite)
                    .is_some_and(|v| v.abs() <= 1024.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.distance: expected -1024..=1024 cm"
                    )));
                }
                visit_dist(obj.get("child").unwrap_or(&Value::Null), &format!("{path}.child"), count)?;
            }
            "shell" => {
                if !obj
                    .get("thickness")
                    .and_then(as_finite)
                    .is_some_and(|v| v > 0.0 && v <= 1024.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.thickness: expected 0 < thickness <= 1024 cm"
                    )));
                }
                if let Some(side) = obj.get("side") {
                    if !matches!(side.as_str(), Some("inside" | "outside" | "center")) {
                        return Err(SceneError::geometry(format!(
                            "{path}.side: expected 'inside', 'outside', or 'center'"
                        )));
                    }
                }
                visit_dist(obj.get("child").unwrap_or(&Value::Null), &format!("{path}.child"), count)?;
            }
            "smoothUnion" => {
                if !obj
                    .get("radius")
                    .and_then(as_finite)
                    .is_some_and(|v| v > 0.0 && v <= 1024.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.radius: expected 0 < radius <= 1024 cm"
                    )));
                }
                let arr = obj
                    .get("children")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() >= 2)
                    .ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.children: expected at least 2 nodes"
                        ))
                    })?;
                for (i, c) in arr.iter().enumerate() {
                    visit_dist(c, &format!("{path}.children[{i}]"), count)?;
                }
            }
            "displace" => {
                validate_field(
                    obj.get("field").unwrap_or(&Value::Null),
                    &format!("{path}.field"),
                    &mut |v, p| visit_dist(v, p, count),
                    0,
                )?;
                visit_dist(obj.get("child").unwrap_or(&Value::Null), &format!("{path}.child"), count)?;
            }
            "threshold" => {
                validate_field(
                    obj.get("field").unwrap_or(&Value::Null),
                    &format!("{path}.field"),
                    &mut |v, p| visit_dist(v, p, count),
                    0,
                )?;
                if let Some(val) = obj.get("value") {
                    if as_finite(val).is_none() {
                        return Err(SceneError::geometry(format!(
                            "{path}.value: expected finite number"
                        )));
                    }
                }
                let mn = obj.get("min").and_then(as_vec3);
                let mx = obj.get("max").and_then(as_vec3);
                match (mn, mx) {
                    (Some(a), Some(b)) if a[0] < b[0] && a[1] < b[1] && a[2] < b[2] => {}
                    _ => {
                        return Err(SceneError::geometry(format!(
                            "{path}: expected valid {{ min, max }} box"
                        )));
                    }
                }
            }
            "paint" => {
                if !obj.contains_key("material") {
                    return Err(SceneError::geometry(format!(
                        "{path}.material: paint material required"
                    )));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
                visit(
                    obj.get("region").unwrap_or(&Value::Null),
                    &format!("{path}.region"),
                    depth + 1,
                    stack,
                    true,
                    count,
                    defs,
                    palette,
                )?;
            }
            "paintByField" => {
                validate_field(
                    obj.get("field").unwrap_or(&Value::Null),
                    &format!("{path}.field"),
                    &mut |v, p| visit_dist(v, p, count),
                    0,
                )?;
                let stops = obj
                    .get("stops")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty() && a.len() <= 16)
                    .ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.stops: expected 1 to 16 [upTo, material] stops"
                        ))
                    })?;
                let mut prev = f64::NEG_INFINITY;
                for (i, st) in stops.iter().enumerate() {
                    let pair = st.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.stops[{i}]: expected [upTo, material]"
                        ))
                    })?;
                    let up = as_finite(&pair[0]).filter(|&v| v > prev).ok_or_else(|| {
                        SceneError::geometry(format!(
                            "{path}.stops[{i}]: strictly increasing upTo values required"
                        ))
                    })?;
                    prev = up;
                    if let Some(pal) = palette {
                        resolve_mat_val(&pair[1], pal)?;
                    }
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "paintByNormal" => {
                if !obj.contains_key("material") {
                    return Err(SceneError::geometry(format!(
                        "{path}.material: paint material required"
                    )));
                }
                if let Some(dir) = obj.get("direction") {
                    if !as_vec3(dir).is_some_and(|v| hypot3(v[0], v[1], v[2]) > 0.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.direction: expected non-zero [x, y, z]"
                        )));
                    }
                }
                if let Some(ang) = obj.get("angle") {
                    if !as_finite(ang).is_some_and(|v| v > 0.0 && v <= 180.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.angle: expected 0 < angle <= 180"
                        )));
                    }
                }
                if let Some(dep) = obj.get("depth") {
                    if !as_finite(dep).is_some_and(|v| v > 0.0 && v <= 64.0) {
                        return Err(SceneError::geometry(format!(
                            "{path}.depth: expected 0 < depth <= 64 cm"
                        )));
                    }
                }
                visit_dist(obj.get("child").unwrap_or(&Value::Null), &format!("{path}.child"), count)?;
            }
            "capsule" => {
                let r = pos_num("radius")?;
                let h = pos_num("height")?;
                if h < 2.0 * r {
                    return Err(SceneError::geometry(format!(
                        "{path}.height: must be at least 2 * radius"
                    )));
                }
            }
            "torus" => {
                pos_num("radius")?;
                pos_num("tube")?;
            }
            "roundedBox" => {
                let sz = obj
                    .get("size")
                    .and_then(as_vec3)
                    .filter(|v| v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0)
                    .ok_or_else(|| {
                        SceneError::geometry(format!("{path}.size: expected positive [x, y, z]"))
                    })?;
                let max_r = sz[0].min(sz[1]).min(sz[2]) * 0.5;
                if !obj
                    .get("radius")
                    .and_then(as_finite)
                    .is_some_and(|r| r >= 0.0 && r <= max_r)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.radius: expected 0 <= radius <= min(size) / 2"
                    )));
                }
            }
            "halfSpace" => {
                if !cut {
                    return Err(SceneError::geometry(format!(
                        "{path}: halfSpace may only be used to cut (inside intersection or difference.subtract)"
                    )));
                }
                if !obj
                    .get("normal")
                    .and_then(as_vec3)
                    .is_some_and(|v| hypot3(v[0], v[1], v[2]) > 0.0)
                {
                    return Err(SceneError::geometry(format!(
                        "{path}.normal: expected non-zero [x, y, z]"
                    )));
                }
                if let Some(o) = obj.get("offset") {
                    if as_finite(o).is_none() {
                        return Err(SceneError::geometry(format!(
                            "{path}.offset: expected finite number"
                        )));
                    }
                }
            }
            "repeat" => {
                let cnt_ok = obj.get("count").and_then(Value::as_array).is_some_and(|a| {
                    a.len() == 3 && a.iter().all(|v| as_int(v).is_some_and(|n| (1..=1024).contains(&n)))
                });
                if !cnt_ok {
                    return Err(SceneError::geometry(format!(
                        "{path}.count: expected integer [nx, ny, nz] in 1..=1024"
                    )));
                }
                if obj.get("step").and_then(as_vec3).is_none() {
                    return Err(SceneError::geometry(format!(
                        "{path}.step: expected [sx, sy, sz]"
                    )));
                }
                visit(
                    obj.get("child").unwrap_or(&Value::Null),
                    &format!("{path}.child"),
                    depth + 1,
                    stack,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            "instance" => {
                let r = obj.get("ref").and_then(Value::as_str).ok_or_else(|| {
                    SceneError::geometry(format!("{path}.ref: expected definition name"))
                })?;
                let def = defs.get(r).ok_or_else(|| {
                    SceneError::geometry(format!("{path}.ref: unknown definition '{r}'"))
                })?;
                if stack.iter().any(|s| s == r) {
                    return Err(SceneError::geometry(format!(
                        "{path}.ref: circular reference involving '{r}'"
                    )));
                }
                let mut next = stack.to_vec();
                next.push(r.to_string());
                visit(
                    def,
                    &format!(".definitions.{r}"),
                    depth + 1,
                    &next,
                    false,
                    count,
                    defs,
                    palette,
                )?;
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    visit(&doc.root, ".root", 0, &[], false, &mut count, &doc.definitions, palette)?;

    if doc.tiling.is_some() || doc.flaws.is_some() {
        let needs_dist = doc.flaws.is_some()
            || tiling_list.iter().any(|r| {
                r.get("jointRecess").and_then(Value::as_f64).unwrap_or(0.0) > 0.0
                    || r.get("bevel").and_then(Value::as_f64).unwrap_or(0.0) > 0.0
                    || r.get("flaws").is_some()
                    || match r.get("recess") {
                        Some(Value::Array(a)) => a.get(1).and_then(Value::as_f64).unwrap_or(0.0) > 0.0,
                        Some(v) => v.as_f64().unwrap_or(0.0) > 0.0,
                        None => false,
                    }
            });
        if needs_dist {
            distance_check(&doc.root, ".root", &doc.definitions, &[])?;
        }
    }

    if doc.edits.len() > 256 {
        return Err(fail(".edits", "at most 256 edits allowed"));
    }
    for (i, e) in doc.edits.iter().enumerate() {
        let ep = format!(".edits[{i}]");
        let eop = e.get("op").and_then(Value::as_str).unwrap_or("");
        if !matches!(eop, "add" | "subtract" | "intersect" | "paint") {
            return Err(fail(&format!("{ep}.op"), "expected add, subtract, intersect, or paint"));
        }
        if eop == "paint" && e.get("material").is_none() {
            return Err(fail(&format!("{ep}.material"), "paint material required"));
        }
        if let (Some(mat), Some(pal)) = (e.get("material"), palette) {
            resolve_mat_val(mat, pal)?;
        }
        visit(
            e.get("shape").unwrap_or(&Value::Null),
            &format!("{ep}.shape"),
            1,
            &[],
            eop != "add",
            &mut count,
            &doc.definitions,
            palette,
        )?;
    }

    if doc.anchors.len() > 256 {
        return Err(fail(".anchors", "at most 256 anchors allowed"));
    }
    for (name, a) in &doc.anchors {
        let ap = format!(".anchors.{name}");
        let valid_name = !name.is_empty()
            && name.as_bytes()[0].is_ascii_lowercase()
                || (!name.is_empty() && name.as_bytes()[0].is_ascii_digit());
        let all_ok = valid_name
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if !all_ok {
            return Err(fail(&ap, "anchor name must match [a-z0-9][a-z0-9-]*"));
        }
        for k in 0..3 {
            if !a.position[k].is_finite()
                || a.position[k] < 0.0
                || a.position[k] > doc.bounds.max[k] as f64
            {
                return Err(fail(
                    &format!("{ap}.position"),
                    "anchor position must lie within document bounds",
                ));
            }
        }
        if let Some(ax) = a.axis {
            if !ax.iter().all(|v| v.is_finite()) || hypot3(ax[0], ax[1], ax[2]) <= 1e-9 {
                return Err(fail(&format!("{ap}.axis"), "expected non-zero [x, y, z]"));
            }
        }
        if let Some(up) = a.up {
            if !up.iter().all(|v| v.is_finite()) || hypot3(up[0], up[1], up[2]) <= 1e-9 {
                return Err(fail(&format!("{ap}.up"), "expected non-zero [x, y, z]"));
            }
        }
        if let (Some(ax), Some(up)) = (a.axis, a.up) {
            let n = hypot3(ax[0], ax[1], ax[2]) * hypot3(up[0], up[1], up[2]);
            let c = (ax[0] * up[0] + ax[1] * up[1] + ax[2] * up[2]) / n;
            if c.abs() > 0.999 {
                return Err(fail(&format!("{ap}.up"), "up must not be parallel to axis"));
            }
        }
    }

    if doc.voxel_overrides.len() > MAX_OVERRIDES {
        return Err(fail(
            ".voxelOverrides",
            &format!("at most {MAX_OVERRIDES} overrides allowed"),
        ));
    }
    let mut seen_ov = FxHashSet::default();
    for (i, ov) in doc.voxel_overrides.iter().enumerate() {
        let op = format!(".voxelOverrides[{i}]");
        for a in 0..3 {
            if ov.at[a] < 0 || ov.at[a] >= doc.bounds.max[a] {
                return Err(fail(&format!("{op}.at"), "voxel coordinate outside bounds"));
            }
        }
        let kinds = usize::from(ov.set.is_some())
            + usize::from(ov.erase.is_some())
            + usize::from(ov.paint.is_some());
        if kinds != 1 {
            return Err(fail(&op, "specify exactly one of set, erase, or paint"));
        }
        if ov.erase.is_some_and(|e| !e) {
            return Err(fail(&format!("{op}.erase"), "expected true"));
        }
        if let Some(pal) = palette {
            if let Some(mval) = ov.set.as_ref().or(ov.paint.as_ref()) {
                let idx = resolve_mat_val(mval, pal)?;
                if idx == 0 {
                    return Err(fail(&op, "expected non-air material (use erase: true for air)"));
                }
            }
        }
        if !seen_ov.insert(ov.at) {
            return Err(fail(&format!("{op}.at"), "duplicate override coordinate"));
        }
    }

    Ok(())
}

fn quat_to_mat3(q: [f64; 4]) -> [f64; 9] {
    let [x, y, z, w] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

#[derive(Clone)]
struct SweepData {
    tube: bool,
    flat: bool,
    r: f64,
    last: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    d: Vec<f64>,
    l2: Vec<f64>,
    ma: Vec<f64>,
    mb: Vec<f64>,
    u: Vec<f64>,
    n: Vec<f64>,
    profile: Option<Profile>,
    sl: Vec<f64>,
    sh: Vec<f64>,
    cand: Vec<usize>,
}

#[derive(Clone)]
enum NodeOp {
    Const,
    Box { size: [f64; 3] },
    Sphere { r2: f64 },
    Ellipsoid { inv: [f64; 3] },
    Cylinder { r2: f64, h: f64 },
    Cone { r0: f64, r1: f64, h: f64 },
    Capsule { r: f64, h: f64 },
    Torus { major: f64, t2: f64 },
    RoundedBox { size: [f64; 3], r: f64 },
    Pyramid { size: [f64; 3] },
    Wedge { size: [f64; 3] },
    HalfSpace { normal: [f64; 3], offset: f64 },
    Polyhedron { planes: Vec<f64> },
    Extrude { profile: Profile, depth: f64 },
    Revolve { profile: Profile, full: bool, turn: f64 },
    Sweep(Arc<SweepData>),
    Union { children: Vec<Arc<Node>> },
    Intersection { children: Vec<Arc<Node>> },
    Difference { base: Arc<Node>, subtract: Vec<Arc<Node>> },
    SymmetricDifference { children: Vec<Arc<Node>> },
    Instance { child: Arc<Node> },
    Clip { child: Arc<Node>, min: [f64; 3], max: [f64; 3] },
    Complement { child: Arc<Node>, min: [f64; 3], max: [f64; 3] },
    Repeat { child: Arc<Node>, count: [i32; 3], step: [f64; 3] },
    Offset { child: Arc<Node>, delta: f64 },
    Shell { child: Arc<Node>, t: f64, side: u8 },
    SmoothUnion { children: Vec<Arc<Node>>, k: f64 },
    Displace { child: Arc<Node>, field: CompiledField },
    Threshold { field: CompiledField, value: f64, min: [f64; 3], max: [f64; 3] },
    Paint { child: Arc<Node>, region: Arc<Node>, paint: u8 },
    PaintByField { child: Arc<Node>, field: CompiledField, stops: Vec<(f64, u8)> },
    PaintByNormal { child: Arc<Node>, paint: u8, dir: [f64; 3], cos: f64, depth: f64 },
}

#[derive(Clone)]
struct Node {
    op: NodeOp,
    m: u8,
    p: [f64; 3],
    s: f64,
    r: Option<[f64; 9]>,
    lo: [f64; 3],
    hi: [f64; 3],
    llo: [f64; 3],
    lhi: [f64; 3],
    lip: f64,
    grow: f64,
    tight: f64,
    plain: bool,
}

impl Node {
    fn constant(m: u8) -> Arc<Node> {
        Arc::new(Node {
            op: NodeOp::Const,
            m,
            p: [0.0; 3],
            s: 1.0,
            r: None,
            lo: [f64::NEG_INFINITY; 3],
            hi: [f64::INFINITY; 3],
            llo: [f64::NEG_INFINITY; 3],
            lhi: [f64::INFINITY; 3],
            lip: 1.0,
            grow: 1.0,
            tight: 0.0,
            plain: true,
        })
    }

    fn is_convex_leaf(&self) -> bool {
        match &self.op {
            NodeOp::Box { .. }
            | NodeOp::Sphere { .. }
            | NodeOp::Ellipsoid { .. }
            | NodeOp::Cylinder { .. }
            | NodeOp::Cone { .. }
            | NodeOp::Capsule { .. }
            | NodeOp::RoundedBox { .. }
            | NodeOp::Pyramid { .. }
            | NodeOp::HalfSpace { .. }
            | NodeOp::Wedge { .. }
            | NodeOp::Polyhedron { .. } => true,
            NodeOp::Extrude { profile, .. } => profile.convex,
            _ => false,
        }
    }
}

#[derive(Clone)]
enum Pruned {
    Uniform(u8),
    Tree(Arc<Node>),
}

impl Pruned {
    fn as_node(&self) -> Arc<Node> {
        match self {
            Pruned::Uniform(m) => Node::constant(*m),
            Pruned::Tree(n) => Arc::clone(n),
        }
    }
}

fn to_parent(p: [f64; 3], s: f64, rot: Option<[f64; 9]>, lo: [f64; 3], hi: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    if lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut olo = [f64::INFINITY; 3];
    let mut ohi = [f64::NEG_INFINITY; 3];
    for k in 0..8 {
        let c = [
            if (k & 1) != 0 { hi[0] } else { lo[0] } * s,
            if (k & 2) != 0 { hi[1] } else { lo[1] } * s,
            if (k & 4) != 0 { hi[2] } else { lo[2] } * s,
        ];
        let w = if let Some(m) = rot {
            [
                m[0] * c[0] + m[1] * c[1] + m[2] * c[2],
                m[3] * c[0] + m[4] * c[1] + m[5] * c[2],
                m[6] * c[0] + m[7] * c[1] + m[8] * c[2],
            ]
        } else {
            c
        };
        for a in 0..3 {
            olo[a] = olo[a].min(w[a] + p[a]);
            ohi[a] = ohi[a].max(w[a] + p[a]);
        }
    }
    (olo, ohi)
}

fn merge_bounds(list: &[Arc<Node>], intersect: bool) -> ([f64; 3], [f64; 3]) {
    let mut lo = if intersect { [f64::NEG_INFINITY; 3] } else { [f64::INFINITY; 3] };
    let mut hi = if intersect { [f64::INFINITY; 3] } else { [f64::NEG_INFINITY; 3] };
    for c in list {
        for a in 0..3 {
            if intersect {
                lo[a] = lo[a].max(c.lo[a]);
                hi[a] = hi[a].min(c.hi[a]);
            } else {
                lo[a] = lo[a].min(c.lo[a]);
                hi[a] = hi[a].max(c.hi[a]);
            }
        }
    }
    (lo, hi)
}

fn wrap_node(c: Arc<Node>, p: [f64; 3], r: Option<[f64; 9]>, node_count: &mut usize) -> Arc<Node> {
    *node_count += 1;
    let llo = c.lo;
    let lhi = c.hi;
    let (lo, hi) = to_parent(p, 1.0, r, llo, lhi);
    Arc::new(Node {
        m: c.m,
        p,
        s: 1.0,
        r,
        lo,
        hi,
        llo,
        lhi,
        lip: c.lip,
        grow: c.grow,
        tight: c.tight,
        plain: r.is_none() && p == [0.0; 3],
        op: NodeOp::Instance { child: c },
    })
}

#[inline]
fn box_gap2(c: &Node, x: f64, y: f64, z: f64) -> f64 {
    let gx = (c.lo[0] - x).max(x - c.hi[0]).max(0.0);
    let gy = (c.lo[1] - y).max(y - c.hi[1]).max(0.0);
    let gz = (c.lo[2] - z).max(z - c.hi[2]).max(0.0);
    gx * gx + gy * gy + gz * gz
}

#[inline]
fn box_dist(x: f64, y: f64, z: f64, lx: f64, ly: f64, lz: f64, hx: f64, hy: f64, hz: f64) -> f64 {
    let dx = (lx - x).max(x - hx);
    let dy = (ly - y).max(y - hy);
    let dz = (lz - z).max(z - hz);
    let ox = dx.max(0.0);
    let oy = dy.max(0.0);
    let oz = dz.max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt() + dx.max(dy).max(dz).min(0.0)
}

#[inline]
fn slab(d2: f64, dz: f64) -> f64 {
    let a = d2.max(0.0);
    let b = dz.max(0.0);
    (a * a + b * b).sqrt() + d2.max(dz).min(0.0)
}

fn smin<'a>(children: &'a [Arc<Node>], k: f64, x: f64, y: f64, z: f64) -> (f64, &'a Arc<Node>) {
    let mut d = f64::INFINITY;
    let mut best = f64::INFINITY;
    let mut near = &children[0];
    for c in children {
        let e = dist_node(c, x, y, z);
        if e < best {
            best = e;
            near = c;
        }
        if d.is_infinite() {
            d = e;
            continue;
        }
        let h = (k - (d - e).abs()).max(0.0) / k;
        d = d.min(e) - (h * h * k) * 0.25;
    }
    (d, near)
}

fn dist_node(n: &Node, x: f64, y: f64, z: f64) -> f64 {
    let mut qx = x - n.p[0];
    let mut qy = y - n.p[1];
    let mut qz = z - n.p[2];
    if let Some(rm) = n.r {
        let a = rm[0] * qx + rm[3] * qy + rm[6] * qz;
        let b = rm[1] * qx + rm[4] * qy + rm[7] * qz;
        let c = rm[2] * qx + rm[5] * qy + rm[8] * qz;
        qx = a;
        qy = b;
        qz = c;
    }
    if n.s != 1.0 {
        local_dist(n, qx / n.s, qy / n.s, qz / n.s) * n.s
    } else {
        local_dist(n, qx, qy, qz)
    }
}

fn local_dist(n: &Node, x: f64, y: f64, z: f64) -> f64 {
    match &n.op {
        NodeOp::Const => if n.m != 0 { -1e9 } else { f64::INFINITY },
        NodeOp::Box { size } => box_dist(x, y, z, 0.0, 0.0, 0.0, size[0], size[1], size[2]),
        NodeOp::Sphere { r2 } => (x * x + y * y + z * z).sqrt() - r2.sqrt(),
        NodeOp::Ellipsoid { inv } => {
            let u = x * inv[0];
            let v = y * inv[1];
            let w = z * inv[2];
            ((u * u + v * v + w * w).sqrt() - 1.0) / inv[0].max(inv[1]).max(inv[2])
        }
        NodeOp::Cylinder { r2, h } => slab(hypot2(x, z) - r2.sqrt(), (y - h * 0.5).abs() - h * 0.5),
        NodeOp::Cone { r0, r1, h } => {
            let hh = h * 0.5;
            let qx = hypot2(x, z);
            let qy = y - hh;
            let k2x = r1 - r0;
            let k2y = 2.0 * hh;
            let cax = qx - qx.min(if qy < 0.0 { *r0 } else { *r1 });
            let cay = qy.abs() - hh;
            let t = (((r1 - qx) * k2x + (hh - qy) * k2y) / (k2x * k2x + k2y * k2y)).clamp(0.0, 1.0);
            let cbx = qx - r1 + k2x * t;
            let cby = qy - hh + k2y * t;
            let sgn = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
            sgn * (cax * cax + cay * cay).min(cbx * cbx + cby * cby).sqrt()
        }
        NodeOp::Capsule { r, h } => {
            let cy = y.clamp(*r, h - r);
            (x * x + (y - cy) * (y - cy) + z * z).sqrt() - r
        }
        NodeOp::Torus { major, t2 } => hypot2(hypot2(x, z) - major, y) - t2.sqrt(),
        NodeOp::RoundedBox { size, r } => {
            box_dist(x, y, z, *r, *r, *r, size[0] - r, size[1] - r, size[2] - r) - r
        }
        NodeOp::Pyramid { size } => {
            let [sx, sy, sz] = *size;
            let ax = sx / (2.0 * sy);
            let az = sz / (2.0 * sy);
            let lx = hypot2(1.0, ax);
            let lz = hypot2(1.0, az);
            let cx = (x - sx * 0.5).abs();
            let cz = (z - sz * 0.5).abs();
            (-y)
                .max(y - sy)
                .max((cx - sx * 0.5 + ax * y) / lx)
                .max((cz - sz * 0.5 + az * y) / lz)
        }
        NodeOp::Wedge { size } => {
            let [sx, sy, sz] = *size;
            box_dist(x, y, z, 0.0, 0.0, 0.0, sx, sy, sz)
                .max((y * sz + z * sy - sy * sz) / hypot2(sy, sz))
        }
        NodeOp::Polyhedron { planes } => {
            let mut d = f64::NEG_INFINITY;
            let mut i = 0;
            while i < planes.len() {
                d = d.max(planes[i] * x + planes[i + 1] * y + planes[i + 2] * z - planes[i + 3]);
                i += 4;
            }
            d
        }
        NodeOp::HalfSpace { normal, offset } => {
            normal[0] * x + normal[1] * y + normal[2] * z - offset
        }
        NodeOp::Extrude { profile, depth } => {
            slab(profile.dist(x, y), (z - depth * 0.5).abs() - depth * 0.5)
        }
        NodeOp::Revolve { profile, full, turn } => {
            let d = profile.dist(hypot2(x, z), y);
            if *full {
                return d;
            }
            let h1 = -z;
            let h2 = -(x * js_sin(*turn) - z * js_cos(*turn));
            d.max(if *turn <= std::f64::consts::PI {
                h1.max(h2)
            } else {
                h1.min(h2)
            })
        }
        NodeOp::Sweep(sw) => {
            let mut d = f64::INFINITY;
            if sw.tube {
                for &i in &sw.cand {
                    let ax = x - sw.a[3 * i];
                    let ay = y - sw.a[3 * i + 1];
                    let az = z - sw.a[3 * i + 2];
                    let t = ((ax * sw.d[3 * i] + ay * sw.d[3 * i + 1] + az * sw.d[3 * i + 2])
                        / sw.l2[i])
                        .clamp(0.0, 1.0);
                    d = d.min(hypot3(
                        ax - t * sw.d[3 * i],
                        ay - t * sw.d[3 * i + 1],
                        az - t * sw.d[3 * i + 2],
                    ));
                }
                d - sw.r
            } else {
                let prof = sw.profile.as_ref().unwrap();
                for &i in &sw.cand {
                    let ax = x - sw.a[3 * i];
                    let ay = y - sw.a[3 * i + 1];
                    let az = z - sw.a[3 * i + 2];
                    let p2 = prof.dist(
                        ax * sw.u[3 * i] + ay * sw.u[3 * i + 1] + az * sw.u[3 * i + 2],
                        ax * sw.n[3 * i] + ay * sw.n[3 * i + 1] + az * sw.n[3 * i + 2],
                    );
                    let da = -(ax * sw.ma[3 * i] + ay * sw.ma[3 * i + 1] + az * sw.ma[3 * i + 2]);
                    let db = (x - sw.b[3 * i]) * sw.mb[3 * i]
                        + (y - sw.b[3 * i + 1]) * sw.mb[3 * i + 1]
                        + (z - sw.b[3 * i + 2]) * sw.mb[3 * i + 2];
                    d = d.min(p2.max(da).max(db));
                }
                d
            }
        }
        NodeOp::Union { children } => {
            let mut d = f64::INFINITY;
            let mut first = None;
            if children.len() >= 6 {
                let mut best = f64::INFINITY;
                for (i, c) in children.iter().enumerate() {
                    if c.tight <= 0.0 {
                        continue;
                    }
                    let g2 = box_gap2(c, x, y, z) / (c.tight * c.tight);
                    if g2 < best {
                        best = g2;
                        first = Some(i);
                    }
                }
                if let Some(fi) = first {
                    d = dist_node(&children[fi], x, y, z);
                }
            }
            for (i, c) in children.iter().enumerate() {
                if first == Some(i) {
                    continue;
                }
                if c.tight > 0.0 && d.is_finite() {
                    let g2 = box_gap2(c, x, y, z) / (c.tight * c.tight);
                    if g2 > 0.0 && (d <= 0.0 || g2 >= d * d) {
                        continue;
                    }
                }
                d = d.min(dist_node(c, x, y, z));
            }
            d
        }
        NodeOp::Intersection { children } => {
            let mut d = f64::NEG_INFINITY;
            for c in children {
                d = d.max(dist_node(c, x, y, z));
            }
            d
        }
        NodeOp::Difference { base, subtract } => {
            let mut d = dist_node(base, x, y, z);
            for c in subtract {
                if c.tight > 0.0 {
                    let g2 = box_gap2(c, x, y, z) / (c.tight * c.tight);
                    if g2 > 0.0 && (d >= 0.0 || g2 >= d * d) {
                        continue;
                    }
                }
                d = d.max(-dist_node(c, x, y, z));
            }
            d
        }
        NodeOp::Instance { child }
        | NodeOp::Paint { child, .. }
        | NodeOp::PaintByField { child, .. }
        | NodeOp::PaintByNormal { child, .. } => dist_node(child, x, y, z),
        NodeOp::Clip { child, min, max } => dist_node(child, x, y, z)
            .max(box_dist(x, y, z, min[0], min[1], min[2], max[0], max[1], max[2])),
        NodeOp::Complement { child, min, max } => (-dist_node(child, x, y, z))
            .max(box_dist(x, y, z, min[0], min[1], min[2], max[0], max[1], max[2])),
        NodeOp::Repeat { child, count, step } => {
            if child.tight <= 0.0 {
                let mut d = f64::INFINITY;
                for k in 0..count[2] {
                    for j in 0..count[1] {
                        for i in 0..count[0] {
                            d = d.min(dist_node(
                                child,
                                x - i as f64 * step[0],
                                y - j as f64 * step[1],
                                z - k as f64 * step[2],
                            ));
                        }
                    }
                }
                return d;
            }
            let q = [x, y, z];
            let mut first = [0i32; 3];
            for a in 0..3 {
                if step[a] != 0.0 {
                    first[a] = (((q[a] - (child.lo[a] + child.hi[a]) * 0.5) / step[a]).round()
                        as i32)
                        .clamp(0, count[a] - 1);
                }
            }
            let mut d = dist_node(
                child,
                x - first[0] as f64 * step[0],
                y - first[1] as f64 * step[1],
                z - first[2] as f64 * step[2],
            );
            let f = child.tight;
            let r = d.max(0.0) * f;
            let mut from = [0i32; 3];
            let mut to = [count[0] - 1, count[1] - 1, count[2] - 1];
            for a in 0..3 {
                let s = step[a];
                if s == 0.0 {
                    continue;
                }
                let u = (q[a] - child.hi[a] - r) / s;
                let v = (q[a] - child.lo[a] + r) / s;
                from[a] = (u.min(v).ceil() as i32).max(0);
                to[a] = (u.max(v).floor() as i32).min(count[a] - 1);
            }
            for k in from[2]..=to[2] {
                let pz = z - k as f64 * step[2];
                let gz = (child.lo[2] - pz).max(pz - child.hi[2]).max(0.0);
                for j in from[1]..=to[1] {
                    let py = y - j as f64 * step[1];
                    let gy = (child.lo[1] - py).max(py - child.hi[1]).max(0.0);
                    for i in from[0]..=to[0] {
                        if i == first[0] && j == first[1] && k == first[2] {
                            continue;
                        }
                        let px = x - i as f64 * step[0];
                        let gx = (child.lo[0] - px).max(px - child.hi[0]).max(0.0);
                        let g2 = gx * gx + gy * gy + gz * gz;
                        if g2 > 0.0 && (d <= 0.0 || g2 >= d * d * f * f) {
                            continue;
                        }
                        d = d.min(dist_node(child, px, py, pz));
                    }
                }
            }
            d
        }
        NodeOp::SymmetricDifference { children } => {
            let mut d = dist_node(&children[0], x, y, z);
            for c in &children[1..] {
                let e = dist_node(c, x, y, z);
                d = d.min(e).max(-d.max(e));
            }
            d
        }
        NodeOp::Offset { child, delta } => dist_node(child, x, y, z) - delta,
        NodeOp::Shell { child, t, side } => {
            let d = dist_node(child, x, y, z);
            match side {
                0 => d.max(-d - t),
                1 => (-d).max(d - t),
                _ => d.abs() - t * 0.5,
            }
        }
        NodeOp::SmoothUnion { children, k } => smin(children, *k, x, y, z).0,
        NodeOp::Displace { child, field } => dist_node(child, x, y, z) + field.eval(x, y, z),
        NodeOp::Threshold { field, value, min, max } => ((field.eval(x, y, z) - value)
            / field.lip.max(1e-9))
        .max(box_dist(x, y, z, min[0], min[1], min[2], max[0], max[1], max[2])),
    }
}

fn eval_node(n: &Node, x: f64, y: f64, z: f64) -> u8 {
    if x < n.lo[0] || y < n.lo[1] || z < n.lo[2] || x >= n.hi[0] || y >= n.hi[1] || z >= n.hi[2] {
        return 0;
    }
    let mut qx = x - n.p[0];
    let mut qy = y - n.p[1];
    let mut qz = z - n.p[2];
    if let Some(rm) = n.r {
        let a = rm[0] * qx + rm[3] * qy + rm[6] * qz;
        let b = rm[1] * qx + rm[4] * qy + rm[7] * qz;
        let c = rm[2] * qx + rm[5] * qy + rm[8] * qz;
        qx = a;
        qy = b;
        qz = c;
    }
    if n.s != 1.0 {
        qx /= n.s;
        qy /= n.s;
        qz /= n.s;
    }
    eval_local(n, qx, qy, qz)
}

fn eval_local(n: &Node, qx: f64, qy: f64, qz: f64) -> u8 {
    match &n.op {
        NodeOp::Const => n.m,
        NodeOp::Box { size } => {
            if qx >= 0.0 && qy >= 0.0 && qz >= 0.0 && qx < size[0] && qy < size[1] && qz < size[2] {
                n.m
            } else {
                0
            }
        }
        NodeOp::Sphere { r2 } => if qx * qx + qy * qy + qz * qz <= *r2 { n.m } else { 0 },
        NodeOp::Ellipsoid { inv } => {
            let u = qx * inv[0];
            let v = qy * inv[1];
            let w = qz * inv[2];
            if u * u + v * v + w * w <= 1.0 { n.m } else { 0 }
        }
        NodeOp::Cylinder { r2, h } => {
            if qy >= 0.0 && qy < *h && qx * qx + qz * qz <= *r2 { n.m } else { 0 }
        }
        NodeOp::Cone { r0, r1, h } => {
            if qy < 0.0 || qy >= *h {
                return 0;
            }
            let r = r0 + ((r1 - r0) * qy) / h;
            if qx * qx + qz * qz <= r * r { n.m } else { 0 }
        }
        NodeOp::Capsule { r, h } => {
            let y = qy.clamp(*r, h - r) - qy;
            if qx * qx + y * y + qz * qz <= r * r { n.m } else { 0 }
        }
        NodeOp::Torus { major, t2 } => {
            let d = hypot2(qx, qz) - major;
            if d * d + qy * qy <= *t2 { n.m } else { 0 }
        }
        NodeOp::RoundedBox { size, r } => {
            if qx < 0.0 || qy < 0.0 || qz < 0.0 || qx >= size[0] || qy >= size[1] || qz >= size[2] {
                return 0;
            }
            let dx = (r - qx).max(0.0).max(qx - (size[0] - r));
            let dy = (r - qy).max(0.0).max(qy - (size[1] - r));
            let dz = (r - qz).max(0.0).max(qz - (size[2] - r));
            if dx * dx + dy * dy + dz * dz <= r * r { n.m } else { 0 }
        }
        NodeOp::Pyramid { size } => {
            if qy < 0.0 || qy >= size[1] {
                return 0;
            }
            let f = 1.0 - qy / size[1];
            let hx = size[0] * 0.5 * f;
            let hz = size[2] * 0.5 * f;
            if (qx - size[0] * 0.5).abs() < hx && (qz - size[2] * 0.5).abs() < hz {
                n.m
            } else {
                0
            }
        }
        NodeOp::Wedge { size } => {
            if qx >= 0.0
                && qy >= 0.0
                && qz >= 0.0
                && qx < size[0]
                && qz < size[2]
                && qy < size[1] * (1.0 - qz / size[2])
            {
                n.m
            } else {
                0
            }
        }
        NodeOp::HalfSpace { normal, offset } => {
            if normal[0] * qx + normal[1] * qy + normal[2] * qz <= *offset { n.m } else { 0 }
        }
        NodeOp::Polyhedron { planes } => {
            let mut i = 0;
            while i < planes.len() {
                if planes[i] * qx + planes[i + 1] * qy + planes[i + 2] * qz > planes[i + 3] {
                    return 0;
                }
                i += 4;
            }
            n.m
        }
        NodeOp::Extrude { profile, depth } => {
            if qz >= 0.0 && qz < *depth && profile.inside(qx, qy) { n.m } else { 0 }
        }
        NodeOp::Revolve { profile, full, turn } => {
            if !*full {
                let mut a = qz.atan2(qx);
                if a < 0.0 {
                    a += std::f64::consts::TAU;
                }
                if a >= *turn {
                    return 0;
                }
            }
            if profile.inside(hypot2(qx, qz), qy) { n.m } else { 0 }
        }
        NodeOp::Sweep(sw) => {
            if sw.tube {
                let r2 = sw.r * sw.r;
                for &i in &sw.cand {
                    let ax = qx - sw.a[3 * i];
                    let ay = qy - sw.a[3 * i + 1];
                    let az = qz - sw.a[3 * i + 2];
                    let mut t = (ax * sw.d[3 * i] + ay * sw.d[3 * i + 1] + az * sw.d[3 * i + 2])
                        / sw.l2[i];
                    if sw.flat && ((i == 0 && t < 0.0) || (i == sw.last && t > 1.0)) {
                        continue;
                    }
                    t = t.clamp(0.0, 1.0);
                    let dx = ax - t * sw.d[3 * i];
                    let dy = ay - t * sw.d[3 * i + 1];
                    let dz = az - t * sw.d[3 * i + 2];
                    if dx * dx + dy * dy + dz * dz <= r2 {
                        return n.m;
                    }
                }
                0
            } else {
                let prof = sw.profile.as_ref().unwrap();
                for &i in &sw.cand {
                    let ax = qx - sw.a[3 * i];
                    let ay = qy - sw.a[3 * i + 1];
                    let az = qz - sw.a[3 * i + 2];
                    if ax * sw.ma[3 * i] + ay * sw.ma[3 * i + 1] + az * sw.ma[3 * i + 2] < 0.0 {
                        continue;
                    }
                    if (qx - sw.b[3 * i]) * sw.mb[3 * i]
                        + (qy - sw.b[3 * i + 1]) * sw.mb[3 * i + 1]
                        + (qz - sw.b[3 * i + 2]) * sw.mb[3 * i + 2]
                        >= 0.0
                    {
                        continue;
                    }
                    if prof.inside(
                        ax * sw.u[3 * i] + ay * sw.u[3 * i + 1] + az * sw.u[3 * i + 2],
                        ax * sw.n[3 * i] + ay * sw.n[3 * i + 1] + az * sw.n[3 * i + 2],
                    ) {
                        return n.m;
                    }
                }
                0
            }
        }
        NodeOp::Union { children } => {
            let mut m = 0u8;
            for c in children {
                let v = eval_node(c, qx, qy, qz);
                if v != 0 {
                    m = v;
                }
            }
            m
        }
        NodeOp::Intersection { children } => {
            let m = eval_node(&children[0], qx, qy, qz);
            if m == 0 {
                return 0;
            }
            for c in &children[1..] {
                if eval_node(c, qx, qy, qz) == 0 {
                    return 0;
                }
            }
            m
        }
        NodeOp::Difference { base, subtract } => {
            let m = eval_node(base, qx, qy, qz);
            if m == 0 {
                return 0;
            }
            for c in subtract {
                if eval_node(c, qx, qy, qz) != 0 {
                    return 0;
                }
            }
            m
        }
        NodeOp::SymmetricDifference { children } => {
            let mut k = 0usize;
            let mut m = 0u8;
            for c in children {
                let v = eval_node(c, qx, qy, qz);
                if v != 0 {
                    k += 1;
                    m = v;
                }
            }
            if (k & 1) != 0 { m } else { 0 }
        }
        NodeOp::Instance { child } => eval_node(child, qx, qy, qz),
        NodeOp::Clip { child, min, max } => {
            if qx < min[0] || qy < min[1] || qz < min[2] || qx >= max[0] || qy >= max[1] || qz >= max[2] {
                0
            } else {
                eval_node(child, qx, qy, qz)
            }
        }
        NodeOp::Complement { child, min, max } => {
            if qx < min[0] || qy < min[1] || qz < min[2] || qx >= max[0] || qy >= max[1] || qz >= max[2] {
                0
            } else if eval_node(child, qx, qy, qz) != 0 {
                0
            } else {
                n.m
            }
        }
        NodeOp::Repeat { child, count, step } => {
            let mut m = 0u8;
            let range = |a: usize, q: f64| -> (i32, i32) {
                let st = step[a];
                let cnt = count[a];
                if st == 0.0 {
                    return (0, cnt - 1);
                }
                if st > 0.0 {
                    (
                        (((q - child.hi[a]) / st).ceil() as i32).max(0),
                        (((q - child.lo[a]) / st).floor() as i32).min(cnt - 1),
                    )
                } else {
                    (
                        (((q - child.lo[a]) / st).ceil() as i32).max(0),
                        (((q - child.hi[a]) / st).floor() as i32).min(cnt - 1),
                    )
                }
            };
            let (x0, x1) = range(0, qx);
            let (y0, y1) = range(1, qy);
            let (z0, z1) = range(2, qz);
            for k in z0..=z1 {
                for j in y0..=y1 {
                    for i in x0..=x1 {
                        let v = eval_node(
                            child,
                            qx - i as f64 * step[0],
                            qy - j as f64 * step[1],
                            qz - k as f64 * step[2],
                        );
                        if v != 0 {
                            m = v;
                        }
                    }
                }
            }
            m
        }
        NodeOp::Offset { child, delta } => {
            if dist_node(child, qx, qy, qz) <= *delta {
                let v = eval_node(child, qx, qy, qz);
                if v != 0 { v } else { n.m }
            } else {
                0
            }
        }
        NodeOp::Shell { child, t, side } => {
            let d = dist_node(child, qx, qy, qz);
            let out = match side {
                0 => d > 0.0 || d <= -t,
                1 => d <= 0.0 || d > *t,
                _ => d.abs() > t * 0.5,
            };
            if out {
                0
            } else {
                let v = eval_node(child, qx, qy, qz);
                if v != 0 { v } else { n.m }
            }
        }
        NodeOp::SmoothUnion { children, k } => {
            let (d, near) = smin(children, *k, qx, qy, qz);
            if d <= 0.0 {
                let v = eval_node(near, qx, qy, qz);
                if v != 0 { v } else { near.m }
            } else {
                0
            }
        }
        NodeOp::Displace { child, field } => {
            let d = dist_node(child, qx, qy, qz);
            let e = 1e-9 * (1.0 + d.abs());
            if d + field.hi < -e {
                let v = eval_node(child, qx, qy, qz);
                return if v != 0 { v } else { n.m };
            }
            if d + field.lo > e {
                return 0;
            }
            if d + field.eval(qx, qy, qz) <= 0.0 {
                let v = eval_node(child, qx, qy, qz);
                if v != 0 { v } else { n.m }
            } else {
                0
            }
        }
        NodeOp::Threshold { field, value, min, max } => {
            if qx < min[0] || qy < min[1] || qz < min[2] || qx >= max[0] || qy >= max[1] || qz >= max[2] {
                0
            } else if field.eval(qx, qy, qz) <= *value {
                n.m
            } else {
                0
            }
        }
        NodeOp::Paint { child, region, paint } => {
            let m = eval_node(child, qx, qy, qz);
            if m != 0 && eval_node(region, qx, qy, qz) != 0 { *paint } else { m }
        }
        NodeOp::PaintByField { child, field, stops } => {
            let m = eval_node(child, qx, qy, qz);
            if m == 0 {
                return 0;
            }
            let v = field.eval(qx, qy, qz);
            for &(up, mat) in stops {
                if v <= up {
                    return mat;
                }
            }
            m
        }
        NodeOp::PaintByNormal { child, paint, dir, cos, depth } => {
            let m = eval_node(child, qx, qy, qz);
            if m == 0 || dist_node(child, qx, qy, qz) < -depth {
                return m;
            }
            let e = 0.5;
            let gx = dist_node(child, qx + e, qy, qz) - dist_node(child, qx - e, qy, qz);
            let gy = dist_node(child, qx, qy + e, qz) - dist_node(child, qx, qy - e, qz);
            let gz = dist_node(child, qx, qy, qz + e) - dist_node(child, qx, qy, qz - e);
            let l = hypot3(gx, gy, gz);
            if l > 0.0 && (gx * dir[0] + gy * dir[1] + gz * dir[2]) / l >= *cos {
                *paint
            } else {
                m
            }
        }
    }
}

fn leaf_outside(n: &Node, qlo: [f64; 3], qhi: [f64; 3], c: &[[f64; 3]; 8]) -> bool {
    for a in 0..3 {
        if qhi[a] < n.llo[a] || qlo[a] > n.lhi[a] {
            return true;
        }
    }
    let dx = qlo[0].max(0.0).max(-qhi[0]);
    let dy = qlo[1].max(0.0).max(-qhi[1]);
    let dz = qlo[2].max(0.0).max(-qhi[2]);
    let xz = dx * dx + dz * dz;
    match &n.op {
        NodeOp::Sphere { r2 } => xz + dy * dy > *r2,
        NodeOp::Cylinder { r2, .. } => xz > *r2,
        NodeOp::Capsule { r, h } => {
            let sy = (r - qhi[1]).max(0.0).max(qlo[1] - (h - r));
            xz + sy * sy > r * r
        }
        NodeOp::Ellipsoid { inv } => {
            let ex = dx * inv[0];
            let ey = dy * inv[1];
            let ez = dz * inv[2];
            ex * ex + ey * ey + ez * ez > 1.0
        }
        NodeOp::Cone { r0, r1, h } => {
            let t0 = (qlo[1] / h).clamp(0.0, 1.0);
            let t1 = (qhi[1] / h).clamp(0.0, 1.0);
            let r = (r0 + (r1 - r0) * t0).max(r0 + (r1 - r0) * t1);
            xz > r * r
        }
        NodeOp::Torus { major, t2 } => {
            if xz > n.lhi[0] * n.lhi[0] {
                return true;
            }
            let mut far = 0.0f64;
            for pt in c {
                far = far.max(pt[0] * pt[0] + pt[2] * pt[2]);
            }
            let inner = major - t2.sqrt();
            inner > 0.0 && far < inner * inner
        }
        NodeOp::Revolve { .. } => xz > n.lhi[0] * n.lhi[0],
        NodeOp::Pyramid { size } => {
            let [sx, sy, sz] = *size;
            for f in 0..4 {
                let all = c.iter().all(|pt| {
                    let x = pt[0] - sx * 0.5;
                    let z = pt[2] - sz * 0.5;
                    let w = 1.0 - pt[1] / sy;
                    let d = match f {
                        0 => x - sx * 0.5 * w,
                        1 => -x - sx * 0.5 * w,
                        2 => z - sz * 0.5 * w,
                        _ => -z - sz * 0.5 * w,
                    };
                    d >= 0.0
                });
                if all {
                    return true;
                }
            }
            false
        }
        NodeOp::HalfSpace { normal, offset } => {
            let min = c
                .iter()
                .map(|pt| normal[0] * pt[0] + normal[1] * pt[1] + normal[2] * pt[2])
                .fold(f64::INFINITY, f64::min);
            min > *offset
        }
        NodeOp::Wedge { size } => c.iter().all(|pt| pt[1] / size[1] + pt[2] / size[2] >= 1.0),
        NodeOp::Polyhedron { planes } => {
            let mut i = 0;
            while i < planes.len() {
                if c.iter().all(|pt| {
                    planes[i] * pt[0] + planes[i + 1] * pt[1] + planes[i + 2] * pt[2] > planes[i + 3]
                }) {
                    return true;
                }
                i += 4;
            }
            false
        }
        _ => false,
    }
}

#[inline]
fn lip_span(lip: f64, h: f64) -> f64 {
    if lip == 0.0 || h == 0.0 { 0.0 } else { lip * h }
}

fn clone_with_op(n: &Node, op: NodeOp) -> Arc<Node> {
    Arc::new(Node {
        op,
        m: n.m,
        p: n.p,
        s: n.s,
        r: n.r,
        lo: n.lo,
        hi: n.hi,
        llo: n.llo,
        lhi: n.lhi,
        lip: n.lip,
        grow: n.grow,
        tight: n.tight,
        plain: n.plain,
    })
}

fn bare(n: &Node, r: Pruned) -> Pruned {
    match r {
        Pruned::Uniform(m) => Pruned::Uniform(m),
        Pruned::Tree(child) => {
            if n.plain {
                Pruned::Tree(child)
            } else {
                Pruned::Tree(clone_with_op(n, NodeOp::Instance { child }))
            }
        }
    }
}

fn prune_node(n: &Arc<Node>, lo: [f64; 3], hi: [f64; 3]) -> Pruned {
    if matches!(n.op, NodeOp::Const) {
        return Pruned::Uniform(n.m);
    }
    for a in 0..3 {
        if hi[a] < n.lo[a] || lo[a] >= n.hi[a] {
            return Pruned::Uniform(0);
        }
    }
    let mut c = [[0.0f64; 3]; 8];
    let mut qlo = [f64::INFINITY; 3];
    let mut qhi = [f64::NEG_INFINITY; 3];
    if n.r.is_none() {
        for a in 0..3 {
            let mut u = lo[a] - n.p[a];
            let mut v = hi[a] - n.p[a];
            if n.s != 1.0 {
                u /= n.s;
                v /= n.s;
            }
            qlo[a] = u.min(v);
            qhi[a] = u.max(v);
        }
    } else {
        let rm = n.r.unwrap();
        for k in 0..8 {
            let mut x = (if (k & 1) != 0 { hi[0] } else { lo[0] }) - n.p[0];
            let mut y = (if (k & 2) != 0 { hi[1] } else { lo[1] }) - n.p[1];
            let mut z = (if (k & 4) != 0 { hi[2] } else { lo[2] }) - n.p[2];
            let a = rm[0] * x + rm[3] * y + rm[6] * z;
            let b = rm[1] * x + rm[4] * y + rm[7] * z;
            let cc = rm[2] * x + rm[5] * y + rm[8] * z;
            x = a;
            y = b;
            z = cc;
            if n.s != 1.0 {
                x /= n.s;
                y /= n.s;
                z /= n.s;
            }
            c[k] = [x, y, z];
            qlo[0] = qlo[0].min(x);
            qlo[1] = qlo[1].min(y);
            qlo[2] = qlo[2].min(z);
            qhi[0] = qhi[0].max(x);
            qhi[1] = qhi[1].max(y);
            qhi[2] = qhi[2].max(z);
        }
    }
    let fill_corners = |c: &mut [[f64; 3]; 8]| {
        if n.r.is_none() {
            for k in 0..8 {
                let mut x = (if (k & 1) != 0 { hi[0] } else { lo[0] }) - n.p[0];
                let mut y = (if (k & 2) != 0 { hi[1] } else { lo[1] }) - n.p[1];
                let mut z = (if (k & 4) != 0 { hi[2] } else { lo[2] }) - n.p[2];
                if n.s != 1.0 {
                    x /= n.s;
                    y /= n.s;
                    z /= n.s;
                }
                c[k] = [x, y, z];
            }
        }
    };

    match &n.op {
        NodeOp::Union { children } => {
            let mut out: Vec<Arc<Node>> = Vec::new();
            for ch in children {
                match prune_node(ch, qlo, qhi) {
                    Pruned::Uniform(0) => {}
                    Pruned::Uniform(m) => {
                        out.clear();
                        out.push(Node::constant(m));
                    }
                    Pruned::Tree(sub) => out.push(sub),
                }
            }
            if out.is_empty() {
                return Pruned::Uniform(0);
            }
            if out.len() == 1 && matches!(out[0].op, NodeOp::Const) {
                return Pruned::Uniform(out[0].m);
            }
            if out.len() == 1 && n.plain {
                return Pruned::Tree(out.pop().unwrap());
            }
            if out.len() == children.len()
                && out.iter().zip(children.iter()).all(|(a, b)| Arc::ptr_eq(a, b))
            {
                return Pruned::Tree(Arc::clone(n));
            }
            Pruned::Tree(clone_with_op(n, NodeOp::Union { children: out }))
        }
        NodeOp::Intersection { children } => {
            let mut rs = Vec::with_capacity(children.len());
            for ch in children {
                let r = prune_node(ch, qlo, qhi);
                if matches!(r, Pruned::Uniform(0)) {
                    return Pruned::Uniform(0);
                }
                rs.push(r);
            }
            let first = rs[0].clone();
            let rest: Vec<Arc<Node>> = rs
                .into_iter()
                .skip(1)
                .filter_map(|r| match r {
                    Pruned::Tree(t) => Some(t),
                    Pruned::Uniform(_) => None,
                })
                .collect();
            if rest.is_empty() {
                if let Pruned::Uniform(m) = first {
                    return Pruned::Uniform(m);
                }
            }
            let mut out = Vec::with_capacity(1 + rest.len());
            out.push(first.as_node());
            out.extend(rest);
            Pruned::Tree(clone_with_op(n, NodeOp::Intersection { children: out }))
        }
        NodeOp::Difference { base, subtract } => {
            let b = prune_node(base, qlo, qhi);
            if matches!(b, Pruned::Uniform(0)) {
                return Pruned::Uniform(0);
            }
            let mut subs = Vec::new();
            for ch in subtract {
                match prune_node(ch, qlo, qhi) {
                    Pruned::Uniform(0) => {}
                    Pruned::Uniform(_) => return Pruned::Uniform(0),
                    Pruned::Tree(t) => subs.push(t),
                }
            }
            if subs.is_empty() {
                if let Pruned::Uniform(m) = b {
                    return Pruned::Uniform(m);
                }
            }
            let b_node = b.as_node();
            if Arc::ptr_eq(&b_node, base)
                && subs.len() == subtract.len()
                && subs.iter().zip(subtract.iter()).all(|(a, b)| Arc::ptr_eq(a, b))
            {
                return Pruned::Tree(Arc::clone(n));
            }
            Pruned::Tree(clone_with_op(
                n,
                NodeOp::Difference {
                    base: b_node,
                    subtract: subs,
                },
            ))
        }
        NodeOp::Instance { child } => match prune_node(child, qlo, qhi) {
            Pruned::Uniform(m) => Pruned::Uniform(m),
            Pruned::Tree(r) => {
                if Arc::ptr_eq(&r, child) {
                    Pruned::Tree(Arc::clone(n))
                } else if n.plain {
                    Pruned::Tree(r)
                } else {
                    Pruned::Tree(clone_with_op(n, NodeOp::Instance { child: r }))
                }
            }
        },
        NodeOp::Clip { child, min, max } => {
            let mut clo = [0.0; 3];
            let mut chi = [0.0; 3];
            let mut inside = true;
            for a in 0..3 {
                if qhi[a] < min[a] || qlo[a] >= max[a] {
                    return Pruned::Uniform(0);
                }
                if qlo[a] < min[a] || qhi[a] >= max[a] {
                    inside = false;
                }
                clo[a] = qlo[a].max(min[a]);
                chi[a] = qhi[a].min(max[a]);
            }
            let r = prune_node(child, clo, chi);
            if matches!(r, Pruned::Uniform(0)) {
                return Pruned::Uniform(0);
            }
            if inside {
                if let Pruned::Uniform(m) = r {
                    return Pruned::Uniform(m);
                }
            }
            let rn = r.as_node();
            if Arc::ptr_eq(&rn, child) {
                Pruned::Tree(Arc::clone(n))
            } else {
                Pruned::Tree(clone_with_op(
                    n,
                    NodeOp::Clip {
                        child: rn,
                        min: *min,
                        max: *max,
                    },
                ))
            }
        }
        NodeOp::Offset { child, delta } => {
            let cx = (qlo[0] + qhi[0]) * 0.5;
            let cy = (qlo[1] + qhi[1]) * 0.5;
            let cz = (qlo[2] + qhi[2]) * 0.5;
            let w = lip_span(n.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            let d = dist_node(child, cx, cy, cz);
            if d - w > *delta {
                return Pruned::Uniform(0);
            }
            if d + w > *delta {
                return Pruned::Tree(Arc::clone(n));
            }
            match prune_node(child, qlo, qhi) {
                Pruned::Uniform(0) => Pruned::Uniform(n.m),
                Pruned::Uniform(m) => Pruned::Uniform(m),
                Pruned::Tree(_) => Pruned::Tree(Arc::clone(n)),
            }
        }
        NodeOp::Shell { child, t, side } => {
            let cx = (qlo[0] + qhi[0]) * 0.5;
            let cy = (qlo[1] + qhi[1]) * 0.5;
            let cz = (qlo[2] + qhi[2]) * 0.5;
            let w = lip_span(n.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            let d = dist_node(child, cx, cy, cz);
            let (empty, full) = match side {
                0 => (d - w > 0.0 || d + w <= -t, d - w > -t && d + w <= 0.0),
                1 => (d + w <= 0.0 || d - w > *t, d - w > 0.0 && d + w <= *t),
                _ => (d - w > t * 0.5 || d + w < -t * 0.5, d - w >= -t * 0.5 && d + w <= t * 0.5),
            };
            if empty {
                return Pruned::Uniform(0);
            }
            if !full {
                return Pruned::Tree(Arc::clone(n));
            }
            match prune_node(child, qlo, qhi) {
                Pruned::Uniform(0) => Pruned::Uniform(n.m),
                Pruned::Uniform(m) => Pruned::Uniform(m),
                Pruned::Tree(_) => Pruned::Tree(Arc::clone(n)),
            }
        }
        NodeOp::Displace { child, field } => {
            let cx = (qlo[0] + qhi[0]) * 0.5;
            let cy = (qlo[1] + qhi[1]) * 0.5;
            let cz = (qlo[2] + qhi[2]) * 0.5;
            let w = lip_span(n.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            let d = dist_node(child, cx, cy, cz) + field.eval(cx, cy, cz);
            if d - w > 0.0 {
                return Pruned::Uniform(0);
            }
            if d + w > 0.0 {
                return Pruned::Tree(Arc::clone(n));
            }
            match prune_node(child, qlo, qhi) {
                Pruned::Uniform(0) => Pruned::Uniform(n.m),
                Pruned::Uniform(m) => Pruned::Uniform(m),
                Pruned::Tree(_) => Pruned::Tree(Arc::clone(n)),
            }
        }
        NodeOp::SmoothUnion { children, k } => {
            let cx = (qlo[0] + qhi[0]) * 0.5;
            let cy = (qlo[1] + qhi[1]) * 0.5;
            let cz = (qlo[2] + qhi[2]) * 0.5;
            let w = lip_span(n.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            if smin(children, *k, cx, cy, cz).0 - w > 0.0 {
                Pruned::Uniform(0)
            } else {
                Pruned::Tree(Arc::clone(n))
            }
        }
        NodeOp::Threshold { field, value, min, max } => {
            let mut inside = true;
            for a in 0..3 {
                if qhi[a] < min[a] || qlo[a] >= max[a] {
                    return Pruned::Uniform(0);
                }
                if qlo[a] < min[a] || qhi[a] >= max[a] {
                    inside = false;
                }
            }
            let v = field.eval((qlo[0] + qhi[0]) * 0.5, (qlo[1] + qhi[1]) * 0.5, (qlo[2] + qhi[2]) * 0.5);
            let w = lip_span(field.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            if (v - w).max(field.lo) > *value {
                return Pruned::Uniform(0);
            }
            if inside && (v + w).min(field.hi) <= *value {
                Pruned::Uniform(n.m)
            } else {
                Pruned::Tree(Arc::clone(n))
            }
        }
        NodeOp::Paint { child, region, paint } => {
            let r = prune_node(child, qlo, qhi);
            if matches!(r, Pruned::Uniform(0)) {
                return Pruned::Uniform(0);
            }
            let g = prune_node(region, qlo, qhi);
            match g {
                Pruned::Uniform(0) => bare(n, r),
                Pruned::Uniform(_) => match r {
                    Pruned::Uniform(_) => Pruned::Uniform(*paint),
                    Pruned::Tree(ch) => Pruned::Tree(clone_with_op(
                        n,
                        NodeOp::Paint {
                            child: ch,
                            region: Node::constant(1),
                            paint: *paint,
                        },
                    )),
                },
                Pruned::Tree(rg) => Pruned::Tree(clone_with_op(
                    n,
                    NodeOp::Paint {
                        child: r.as_node(),
                        region: rg,
                        paint: *paint,
                    },
                )),
            }
        }
        NodeOp::PaintByField { child, field, stops } => {
            let r = prune_node(child, qlo, qhi);
            if matches!(r, Pruned::Uniform(0)) {
                return Pruned::Uniform(0);
            }
            let v = field.eval((qlo[0] + qhi[0]) * 0.5, (qlo[1] + qhi[1]) * 0.5, (qlo[2] + qhi[2]) * 0.5);
            let w = lip_span(field.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            let band = |x: f64| -> usize {
                let mut i = 0;
                while i < stops.len() && x > stops[i].0 {
                    i += 1;
                }
                i
            };
            let i0 = band((v - w).max(field.lo));
            let i1 = band((v + w).min(field.hi));
            if i0 != i1 {
                return Pruned::Tree(clone_with_op(
                    n,
                    NodeOp::PaintByField {
                        child: r.as_node(),
                        field: field.clone(),
                        stops: stops.clone(),
                    },
                ));
            }
            if i0 == stops.len() {
                return bare(n, r);
            }
            match r {
                Pruned::Uniform(_) => Pruned::Uniform(stops[i0].1),
                Pruned::Tree(ch) => Pruned::Tree(clone_with_op(
                    n,
                    NodeOp::Paint {
                        child: ch,
                        region: Node::constant(1),
                        paint: stops[i0].1,
                    },
                )),
            }
        }
        NodeOp::PaintByNormal { child, depth, .. } => {
            let r = prune_node(child, qlo, qhi);
            if matches!(r, Pruned::Uniform(0)) {
                return Pruned::Uniform(0);
            }
            let d = dist_node(child, (qlo[0] + qhi[0]) * 0.5, (qlo[1] + qhi[1]) * 0.5, (qlo[2] + qhi[2]) * 0.5);
            let w = lip_span(child.lip, hypot3(qhi[0] - qlo[0], qhi[1] - qlo[1], qhi[2] - qlo[2]) * 0.5);
            if d + w < -depth {
                bare(n, r)
            } else {
                Pruned::Tree(Arc::clone(n))
            }
        }
        NodeOp::Sweep(sw) => {
            let mut cand = Vec::new();
            for &i in &sw.cand {
                if qhi[0] >= sw.sl[3 * i]
                    && qlo[0] <= sw.sh[3 * i]
                    && qhi[1] >= sw.sl[3 * i + 1]
                    && qlo[1] <= sw.sh[3 * i + 1]
                    && qhi[2] >= sw.sl[3 * i + 2]
                    && qlo[2] <= sw.sh[3 * i + 2]
                {
                    cand.push(i);
                }
            }
            if cand.is_empty() {
                return Pruned::Uniform(0);
            }
            fill_corners(&mut c);
            if n.m != 0 && (sw.tube || sw.profile.as_ref().is_some_and(|p| p.convex)) {
                for &i in &cand {
                    let mut one_sw = (**sw).clone();
                    one_sw.cand = vec![i];
                    let one_node = clone_with_op(n, NodeOp::Sweep(Arc::new(one_sw)));
                    if c.iter().all(|pt| eval_local(&one_node, pt[0], pt[1], pt[2]) != 0) {
                        return Pruned::Uniform(n.m);
                    }
                }
            }
            let mut pruned_sw = (**sw).clone();
            pruned_sw.cand = cand;
            Pruned::Tree(clone_with_op(n, NodeOp::Sweep(Arc::new(pruned_sw))))
        }
        NodeOp::SymmetricDifference { children } => {
            let rs: Vec<Pruned> = children
                .iter()
                .map(|ch| prune_node(ch, qlo, qhi))
                .filter(|r| !matches!(r, Pruned::Uniform(0)))
                .collect();
            if rs.is_empty() {
                return Pruned::Uniform(0);
            }
            if rs.iter().all(|r| matches!(r, Pruned::Uniform(_))) {
                return if (rs.len() & 1) != 0 {
                    rs.last().unwrap().clone()
                } else {
                    Pruned::Uniform(0)
                };
            }
            let nodes: Vec<Arc<Node>> = rs.iter().map(Pruned::as_node).collect();
            Pruned::Tree(clone_with_op(n, NodeOp::SymmetricDifference { children: nodes }))
        }
        NodeOp::Complement { child, min, max } => {
            let mut clo = [0.0; 3];
            let mut chi = [0.0; 3];
            let mut inside = true;
            for a in 0..3 {
                if qhi[a] < min[a] || qlo[a] >= max[a] {
                    return Pruned::Uniform(0);
                }
                if qlo[a] < min[a] || qhi[a] >= max[a] {
                    inside = false;
                }
                clo[a] = qlo[a].max(min[a]);
                chi[a] = qhi[a].min(max[a]);
            }
            match prune_node(child, clo, chi) {
                Pruned::Uniform(m) if m > 0 => Pruned::Uniform(0),
                Pruned::Uniform(0) => {
                    if inside {
                        Pruned::Uniform(n.m)
                    } else {
                        Pruned::Tree(clone_with_op(
                            n,
                            NodeOp::Complement {
                                child: Node::constant(0),
                                min: *min,
                                max: *max,
                            },
                        ))
                    }
                }
                Pruned::Tree(r) => Pruned::Tree(clone_with_op(
                    n,
                    NodeOp::Complement {
                        child: r,
                        min: *min,
                        max: *max,
                    },
                )),
                _ => unreachable!(),
            }
        }
        NodeOp::Repeat { child, count, step } => {
            let range = |a: usize| -> (i32, i32) {
                let st = step[a];
                let cnt = count[a];
                if st == 0.0 {
                    return (0, cnt - 1);
                }
                if st > 0.0 {
                    (
                        (((qlo[a] - child.hi[a]) / st).ceil() as i32).max(0),
                        (((qhi[a] - child.lo[a]) / st).floor() as i32).min(cnt - 1),
                    )
                } else {
                    (
                        (((qhi[a] - child.lo[a]) / st).ceil() as i32).max(0),
                        (((qlo[a] - child.hi[a]) / st).floor() as i32).min(cnt - 1),
                    )
                }
            };
            let (x0, x1) = range(0);
            let (y0, y1) = range(1);
            let (z0, z1) = range(2);
            if x0 > x1 || y0 > y1 || z0 > z1 {
                return Pruned::Uniform(0);
            }
            let total = (x1 as i64 - x0 as i64 + 1)
                * (y1 as i64 - y0 as i64 + 1)
                * (z1 as i64 - z0 as i64 + 1);
            if total > 64 {
                return Pruned::Tree(Arc::clone(n));
            }
            let mut out: Vec<Arc<Node>> = Vec::new();
            for k in z0..=z1 {
                for j in y0..=y1 {
                    for i in x0..=x1 {
                        let off = [i as f64 * step[0], j as f64 * step[1], k as f64 * step[2]];
                        match prune_node(
                            child,
                            [qlo[0] - off[0], qlo[1] - off[1], qlo[2] - off[2]],
                            [qhi[0] - off[0], qhi[1] - off[1], qhi[2] - off[2]],
                        ) {
                            Pruned::Uniform(0) => {}
                            Pruned::Uniform(m) => {
                                out.clear();
                                out.push(Node::constant(m));
                            }
                            Pruned::Tree(r) => {
                                if off == [0.0; 3] {
                                    out.push(r);
                                } else {
                                    out.push(Arc::new(Node {
                                        op: NodeOp::Instance { child: r },
                                        m: n.m,
                                        p: off,
                                        s: 1.0,
                                        r: None,
                                        lo: [f64::NEG_INFINITY; 3],
                                        hi: [f64::INFINITY; 3],
                                        llo: [f64::NEG_INFINITY; 3],
                                        lhi: [f64::INFINITY; 3],
                                        lip: 1.0,
                                        grow: 1.0,
                                        tight: 0.0,
                                        plain: false,
                                    }));
                                }
                            }
                        }
                    }
                }
            }
            if out.is_empty() {
                Pruned::Uniform(0)
            } else if out.len() == 1 && matches!(out[0].op, NodeOp::Const) {
                Pruned::Uniform(out[0].m)
            } else {
                Pruned::Tree(clone_with_op(n, NodeOp::Union { children: out }))
            }
        }
        _ => {
            if n.r.is_none() {
                if let NodeOp::Box { size } = n.op {
                    if leaf_outside(n, qlo, qhi, &c) {
                        return Pruned::Uniform(0);
                    }
                    if n.m != 0 && (0..3).all(|a| qlo[a] >= 0.0 && qhi[a] < size[a]) {
                        return Pruned::Uniform(n.m);
                    }
                    return Pruned::Tree(Arc::clone(n));
                }
                fill_corners(&mut c);
            }
            if leaf_outside(n, qlo, qhi, &c) {
                return Pruned::Uniform(0);
            }
            if n.m != 0 && n.is_convex_leaf() && c.iter().all(|pt| eval_local(n, pt[0], pt[1], pt[2]) != 0) {
                return Pruned::Uniform(n.m);
            }
            Pruned::Tree(Arc::clone(n))
        }
    }
}

fn filled_pruned(r: &Pruned) -> bool {
    match r {
        Pruned::Uniform(m) => *m > 0,
        Pruned::Tree(n) => match &n.op {
            NodeOp::Const => n.m > 0,
            NodeOp::Union { children } => children.iter().any(|c| filled_pruned(&Pruned::Tree(Arc::clone(c)))),
            NodeOp::Instance { child } => filled_pruned(&Pruned::Tree(Arc::clone(child))),
            NodeOp::Intersection { children } => {
                children.iter().all(|c| filled_pruned(&Pruned::Tree(Arc::clone(c))))
            }
            _ => false,
        },
    }
}

#[derive(Debug, Clone)]
struct MasonryRule {
    m: u8,
    mortar: u8,
    hollow: bool,
    c: i32,
    l: i32,
    j: i32,
    o: [i32; 3],
    d: i32,
    air_t: Vec<u8>,
    air_y: Vec<u8>,
}

struct GeometryDepth<'a> {
    geom: &'a CompiledGeometry,
    /// The last brick's lattice: the cells of a brick read it without the geometry's lock (a laid cell read it up to three times
    /// through it, `test-castle`'s paved tower 7.8 s on one thread, B2).
    last: std::cell::RefCell<Option<((i32, i32, i32), Arc<[f64; 125]>)>>,
}

impl<'a> GeometryDepth<'a> {
    fn new(geom: &'a CompiledGeometry) -> Self {
        Self { geom, last: std::cell::RefCell::new(None) }
    }

    /// The lattice of the brick holding `(x, y, z)` (`CompiledGeometry::lattice_of`), the last one kept.
    fn lattice(&self, x: i32, y: i32, z: i32) -> Arc<[f64; 125]> {
        let key = (x >> 4, y >> 4, z >> 4);
        if let Some((k, d)) = self.last.borrow().as_ref() {
            if *k == key {
                return Arc::clone(d);
            }
        }
        let d = self.geom.lattice_of(x, y, z);
        *self.last.borrow_mut() = Some((key, Arc::clone(&d)));
        d
    }
}

impl<'a> DepthField for GeometryDepth<'a> {
    fn sample_depth(&self, x: i32, y: i32, z: i32) -> (f64, usize, f64, f64, f64) {
        let d = self.lattice(x, y, z);
        let fx = (x & 15) as f64 + 0.5;
        let fy = (y & 15) as f64 + 0.5;
        let fz = (z & 15) as f64 + 0.5;
        let i = ((x & 15) >> 2) as usize;
        let j = ((y & 15) >> 2) as usize;
        let k = ((z & 15) >> 2) as usize;
        let tx = (fx - (4 * i) as f64) * 0.25;
        let ty = (fy - (4 * j) as f64) * 0.25;
        let tz = (fz - (4 * k) as f64) * 0.25;
        let o = i + 5 * j + 25 * k;
        let (d000, d100, d010, d110) = (d[o], d[o + 1], d[o + 5], d[o + 6]);
        let (d001, d101, d011, d111) = (d[o + 25], d[o + 26], d[o + 30], d[o + 31]);
        let x00 = d000 + (d100 - d000) * tx;
        let x10 = d010 + (d110 - d010) * tx;
        let x01 = d001 + (d101 - d001) * tx;
        let x11 = d011 + (d111 - d011) * tx;
        let y0 = x00 + (x10 - x00) * ty;
        let y1 = x01 + (x11 - x01) * ty;
        let sx = (d100 - d000) * (1.0 - ty) * (1.0 - tz)
            + (d110 - d010) * ty * (1.0 - tz)
            + (d101 - d001) * (1.0 - ty) * tz
            + (d111 - d011) * ty * tz;
        let sy = (x10 - x00) * (1.0 - tz) + (x11 - x01) * tz;
        let sz = y1 - y0;
        let gx = sx.abs();
        let gy = sy.abs();
        let gz = sz.abs();
        let axis = if gx >= gy && gx >= gz { 0 } else if gy >= gz { 1 } else { 2 };
        (-(y0 + (y1 - y0) * tz), axis, sx, sy, sz)
    }

    fn grain(&self, x: i32, y: i32, z: i32) -> usize {
        let d = self.lattice(x, y, z);
        let (mut ax, mut ay, mut az) = (0.0, 0.0, 0.0);
        for k in 0..5 {
            for j in 0..5 {
                for i in 0..5 {
                    let o = i + 5 * j + 25 * k;
                    if i < 4 { ax += (d[o + 1] - d[o]).abs(); }
                    if j < 4 { ay += (d[o + 5] - d[o]).abs(); }
                    if k < 4 { az += (d[o + 25] - d[o]).abs(); }
                }
            }
        }
        if ax <= ay && ax <= az { 0 } else if ay <= az { 1 } else { 2 }
    }

    fn dir(&self, x: i32, y: i32, z: i32) -> usize {
        let key = (x >> 4, y >> 4, z >> 4);
        if let Some(&v) = self.geom.directions.read().unwrap().get(&key) {
            return v;
        }
        let d = self.lattice(x, y, z);
        let dir = face_direction(&d);
        let mut map = self.geom.directions.write().unwrap();
        if map.len() > 8192 {
            map.clear();
        }
        map.insert(key, dir);
        dir
    }
}

/// Compiled `voxel-object` v1 generator implementing [`VoxelGenerator`] (`Send + Sync`).
pub struct CompiledGeometry {
    root: Arc<Node>,
    dims: [i32; 3],
    scale: f64,
    inv_scale: f64,
    block_size: i32,
    surface: bool,
    masonry: [Option<MasonryRule>; 256],
    has_masonry: bool,
    tiling: Option<CompiledTiling>,
    has_tiling_rules: bool,
    pub carved: bool,
    pub nodes: usize,
    pub reads_seed: bool,
    pub extent: [[f64; 3]; 2],
    pub block_level: Option<u8>,
    lattices: RwLock<FxHashMap<(i32, i32, i32), Arc<[f64; 125]>>>,
    directions: RwLock<FxHashMap<(i32, i32, i32), usize>>,
    ways: RwLock<FxHashMap<(i32, i32, i32), u8>>,
}

impl CompiledGeometry {
    /// The same document with caches of its own (its lattices, directions, ways): a part of a large object made on another thread
    /// keeps them within it (invariant 13: shared behind their locks, sixteen threads made a tiled tower 6 times slower than one).
    pub fn fresh(&self) -> Self {
        Self {
            root: Arc::clone(&self.root),
            dims: self.dims,
            scale: self.scale,
            inv_scale: self.inv_scale,
            block_size: self.block_size,
            surface: self.surface,
            masonry: self.masonry.clone(),
            has_masonry: self.has_masonry,
            tiling: self.tiling.clone(),
            has_tiling_rules: self.has_tiling_rules,
            carved: self.carved,
            nodes: self.nodes,
            reads_seed: self.reads_seed,
            extent: self.extent,
            block_level: self.block_level,
            lattices: RwLock::new(FxHashMap::default()),
            directions: RwLock::new(FxHashMap::default()),
            ways: RwLock::new(FxHashMap::default()),
        }
    }

    #[inline]
    fn sample_coord(&self, v: i32) -> f64 {
        if self.block_size == 1 {
            (v as f64 + 0.5) * self.inv_scale
        } else {
            v.div_euclid(self.block_size) as f64 + 0.5
        }
    }

    #[inline]
    fn solid_at(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0;
        }
        eval_node(
            &self.root,
            self.sample_coord(x),
            self.sample_coord(y),
            self.sample_coord(z),
        )
    }

    /// Signed distance (voxels, negative inside) at continuous object-space voxel point `(x, y, z)`.
    pub fn distance(&self, x: f64, y: f64, z: f64) -> f64 {
        dist_node(&self.root, x * self.inv_scale, y * self.inv_scale, z * self.inv_scale) * self.scale
    }

    /// Distance function restricted to children within `reach` voxels of `[lo, hi)`.
    pub fn distance_within(&self, lo: [f64; 3], hi: [f64; 3], reach: f64) -> DistanceFn {
        let s = self.inv_scale;
        let scale = self.scale;
        let root = Arc::clone(&self.root);
        if let NodeOp::Union { ref children } = root.op {
            if root.plain && children.len() >= 16 {
                let r = reach * s;
                let kept: Vec<Arc<Node>> = children
                    .iter()
                    .filter(|c| {
                        if c.tight <= 0.0 {
                            return true;
                        }
                        let mut g2 = 0.0;
                        for a in 0..3 {
                            let g = (c.lo[a] - hi[a] * s).max(lo[a] * s - c.hi[a]).max(0.0);
                            g2 += g * g;
                        }
                        g2 < (r * c.tight) * (r * c.tight)
                    })
                    .cloned()
                    .collect();
                if kept.len() < children.len() {
                    let near = clone_with_op(&root, NodeOp::Union { children: kept });
                    return Arc::new(move |x, y, z| dist_node(&near, x * s, y * s, z * s) * scale);
                }
            }
        }
        Arc::new(move |x, y, z| dist_node(&root, x * s, y * s, z * s) * scale)
    }

    fn lattice_of(&self, x: i32, y: i32, z: i32) -> Arc<[f64; 125]> {
        let key = (x >> 4, y >> 4, z >> 4);
        if let Some(d) = self.lattices.read().unwrap().get(&key) {
            return Arc::clone(d);
        }
        let lo = [(key.0 * 16) as f64, (key.1 * 16) as f64, (key.2 * 16) as f64];
        let hi = [lo[0] + 16.0, lo[1] + 16.0, lo[2] + 16.0];
        let reach = self.tiling.as_ref().map_or(8.0, |t| {
            (t.reads + 8.0).max(if t.faces { 32.0 } else { 0.0 })
        });
        let near = self.distance_within(lo, hi, reach);
        let mut arr = [0.0f64; 125];
        for k in 0..5 {
            for j in 0..5 {
                for i in 0..5 {
                    arr[i + 5 * j + 25 * k] =
                        near(lo[0] + 4.0 * i as f64, lo[1] + 4.0 * j as f64, lo[2] + 4.0 * k as f64);
                }
            }
        }
        let arc = Arc::new(arr);
        let mut map = self.lattices.write().unwrap();
        if map.len() > 512 {
            map.clear();
        }
        map.insert(key, Arc::clone(&arc));
        arc
    }

    fn deep_box(&self, lo: [i32; 3], hi: [i32; 3], d: f64) -> bool {
        let brick = (lo[0] & 15) == 0 && (lo[1] & 15) == 0 && (lo[2] & 15) == 0;
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        if brick && size.iter().all(|&s| s <= 16) {
            let lat = self.lattice_of(lo[0], lo[1], lo[2]);
            return lat.iter().all(|&v| -v >= d);
        }
        let half = 0.5
            * ((size[0] as f64).powi(2) + (size[1] as f64).powi(2) + (size[2] as f64).powi(2))
                .sqrt();
        let margin = if brick && (0..3).all(|a| (size[a] & 15) == 0 || hi[a] == self.dims[a]) {
            0.0
        } else {
            28.0
        };
        let c = -dist_node(
            &self.root,
            (lo[0] + hi[0]) as f64 * 0.5 * self.inv_scale,
            (lo[1] + hi[1]) as f64 * 0.5 * self.inv_scale,
            (lo[2] + hi[2]) as f64 * 0.5 * self.inv_scale,
        ) * self.scale;
        c - self.root.lip * (half + margin) >= d
    }

    fn way_of(&self, x: i32, y: i32, z: i32) -> u8 {
        let key = (x >> 4, y >> 4, z >> 4);
        if let Some(&w) = self.ways.read().unwrap().get(&key) {
            return w;
        }
        let cx = key.0 * 16 + 8;
        let cy = key.1 * 16 + 8;
        let cz = key.2 * 16 + 8;
        let on = |px: i32, pz: i32| self.masonry[self.solid_at(px, cy, pz) as usize].is_some();
        let ax = on(cx - 24, cz) || on(cx + 24, cz);
        let az = on(cx, cz - 24) || on(cx, cz + 24);
        let w = if ax && !az { 1 } else if az && !ax { 2 } else { 0 };
        let mut map = self.ways.write().unwrap();
        if map.len() > 8192 {
            map.clear();
        }
        map.insert(key, w);
        w
    }

    fn lay(&self, r: &MasonryRule, x: i32, y: i32, z: i32) -> u8 {
        let qy = y - r.o[1];
        let row = qy.div_euclid(r.c);
        let yy = qy - row * r.c;
        if !r.hollow {
            if yy >= r.c - r.j {
                return r.mortar;
            }
            let lx = if (row & 1) != 0 { r.l >> 1 } else { r.l };
            let lz = if (row & 1) != 0 { r.l } else { r.l >> 1 };
            let qx = x - r.o[0] - 3;
            let qz = z - r.o[2] - 3;
            if qx.rem_euclid(lx) < r.j || qz.rem_euclid(lz) < r.j {
                return r.mortar;
            }
            return r.m;
        }
        if yy < r.j {
            return r.mortar;
        }
        let way = self.way_of(x, y, z);
        if way == 0 {
            return r.m;
        }
        let shift = if (row & 1) != 0 { r.l >> 1 } else { 0 };
        let a = (if way == 1 { x - r.o[0] } else { z - r.o[2] }) + shift;
        let t = if way == 1 { z - r.o[2] } else { x - r.o[0] };
        if a.rem_euclid(r.l) < r.j {
            return r.mortar;
        }
        let ti = t.rem_euclid(r.d) as usize;
        if r.air_t[ti] != 0 && r.air_y[yy as usize] != 0 {
            0
        } else {
            r.m
        }
    }

    /// Return `[cx, cy, cz, unit_id]` for a masonry brick or tiling element (used by fracture).
    pub fn masonry_unit(&self, x: i32, y: i32, z: i32, m: u8) -> Option<[f64; 4]> {
        if self.surface || (!self.has_masonry && !self.has_tiling_rules) {
            return None;
        }
        if let Some(ref r) = self.masonry[m as usize] {
            let qy = y - r.o[1];
            let row = qy.div_euclid(r.c);
            let yy = qy - row * r.c;
            let (way, u1, u2, ox, oy, oz) = if !r.hollow {
                if yy >= r.c - r.j {
                    return None;
                }
                let lx = if (row & 1) != 0 { r.l >> 1 } else { r.l };
                let lz = if (row & 1) != 0 { r.l } else { r.l >> 1 };
                let qx = x - r.o[0] - 3;
                let qz = z - r.o[2] - 3;
                let u1 = qx.div_euclid(lx);
                let u2 = qz.div_euclid(lz);
                if qx - u1 * lx < r.j || qz - u2 * lz < r.j {
                    return None;
                }
                (
                    3i32,
                    u1,
                    u2,
                    (r.o[0] + 3 + u1 * lx) as f64 + (lx + r.j) as f64 * 0.5,
                    (r.o[1] + row * r.c) as f64 + (r.c - r.j) as f64 * 0.5,
                    (r.o[2] + 3 + u2 * lz) as f64 + (lz + r.j) as f64 * 0.5,
                )
            } else {
                if yy < r.j {
                    return None;
                }
                let way = self.way_of(x, y, z);
                if way == 0 {
                    return None;
                }
                let shift = if (row & 1) != 0 { r.l >> 1 } else { 0 };
                let a = (if way == 1 { x - r.o[0] } else { z - r.o[2] }) + shift;
                let t = if way == 1 { z - r.o[2] } else { x - r.o[0] };
                let u1 = a.div_euclid(r.l);
                if a - u1 * r.l < r.j {
                    return None;
                }
                let u2 = t.div_euclid(r.d);
                let along = (u1 * r.l - shift) as f64
                    + (r.l + r.j) as f64 * 0.5
                    + (if way == 1 { r.o[0] } else { r.o[2] }) as f64;
                let across = (u2 * r.d) as f64
                    + r.d as f64 * 0.5
                    + (if way == 1 { r.o[2] } else { r.o[0] }) as f64;
                (
                    way as i32,
                    u1,
                    u2,
                    if way == 1 { along } else { across },
                    (r.o[1] + row * r.c) as f64 + (r.c + r.j) as f64 * 0.5,
                    if way == 1 { across } else { along },
                )
            };
            let id = (((((m as i32 * 8 + way) as f64) * 4096.0 + (row & 4095) as f64) * 4096.0
                + (u1 & 4095) as f64)
                * 4096.0)
                + (u2 & 4095) as f64;
            return Some([ox, oy, oz, id]);
        }
        if let Some(ref tiling) = self.tiling {
            let depth_ref = if tiling.reads > 0.0 || tiling.faces {
                Some(GeometryDepth::new(self))
            } else {
                None
            };
            let d_trait: Option<&dyn DepthField> = depth_ref.as_ref().map(|d| d as &dyn DepthField);
            return tile_unit(tiling, x, y, z, m, d_trait);
        }
        None
    }

    fn pruned_at(&self, n: &Arc<Node>, x0: i32, y0: i32, z0: i32, x1: i32, y1: i32, z1: i32) -> Pruned {
        if self.block_size == 1 {
            prune_node(
                n,
                [
                    (x0 as f64 + 0.5) * self.inv_scale,
                    (y0 as f64 + 0.5) * self.inv_scale,
                    (z0 as f64 + 0.5) * self.inv_scale,
                ],
                [
                    (x1 as f64 - 0.5) * self.inv_scale,
                    (y1 as f64 - 0.5) * self.inv_scale,
                    (z1 as f64 - 0.5) * self.inv_scale,
                ],
            )
        } else {
            prune_node(
                n,
                [
                    self.sample_coord(x0),
                    self.sample_coord(y0),
                    self.sample_coord(z0),
                ],
                [
                    self.sample_coord(x1 - 1),
                    self.sample_coord(y1 - 1),
                    self.sample_coord(z1 - 1),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_block(
        &self,
        r: &Pruned,
        x0: i32,
        y0: i32,
        z0: i32,
        x1: i32,
        y1: i32,
        z1: i32,
        buf: &mut [u8],
        ox: i32,
        oy: i32,
        oz: i32,
        sx: usize,
        sy: usize,
    ) -> usize {
        match r {
            Pruned::Uniform(0) => 0,
            Pruned::Uniform(m) => {
                for z in z0..z1 {
                    for y in y0..y1 {
                        let row = (x0 - ox) as usize
                            + sx * ((y - oy) as usize + sy * (z - oz) as usize);
                        let len = (x1 - x0) as usize;
                        buf[row..row + len].fill(*m);
                    }
                }
                ((x1 - x0) * (y1 - y0) * (z1 - z0)) as usize
            }
            Pruned::Tree(node) => {
                let lim = self.block_size.max(4);
                if x1 - x0 > lim || y1 - y0 > lim || z1 - z0 > lim {
                    let mx = if x1 - x0 > lim { x0 + ((x1 - x0 + 1) >> 1) } else { x1 };
                    let my = if y1 - y0 > lim { y0 + ((y1 - y0 + 1) >> 1) } else { y1 };
                    let mz = if z1 - z0 > lim { z0 + ((z1 - z0 + 1) >> 1) } else { z1 };
                    let mut c = 0usize;
                    let nk = if mz < z1 { 2 } else { 1 };
                    let nj = if my < y1 { 2 } else { 1 };
                    let ni = if mx < x1 { 2 } else { 1 };
                    for k in 0..nk {
                        let (za, zb) = if k == 0 { (z0, mz) } else { (mz, z1) };
                        for j in 0..nj {
                            let (ya, yb) = if j == 0 { (y0, my) } else { (my, y1) };
                            for i in 0..ni {
                                let (xa, xb) = if i == 0 { (x0, mx) } else { (mx, x1) };
                                let sub = self.pruned_at(node, xa, ya, za, xb, yb, zb);
                                c += self.fill_block(&sub, xa, ya, za, xb, yb, zb, buf, ox, oy, oz, sx, sy);
                            }
                        }
                    }
                    return c;
                }
                let mut c = 0usize;
                if self.block_size == 1 {
                    for z in z0..z1 {
                        let sz = self.sample_coord(z);
                        for y in y0..y1 {
                            let sy_c = self.sample_coord(y);
                            let row = sx * ((y - oy) as usize + sy * (z - oz) as usize);
                            for x in x0..x1 {
                                let m = eval_node(node, self.sample_coord(x), sy_c, sz);
                                if m != 0 {
                                    buf[(x - ox) as usize + row] = m;
                                    c += 1;
                                }
                            }
                        }
                    }
                } else {
                    let b = self.block_size;
                    let mut z = z0;
                    while z < z1 {
                        let zn = z1.min((z.div_euclid(b) + 1) * b);
                        let mut y = y0;
                        while y < y1 {
                            let yn = y1.min((y.div_euclid(b) + 1) * b);
                            let mut x = x0;
                            while x < x1 {
                                let xn = x1.min((x.div_euclid(b) + 1) * b);
                                let m = eval_node(
                                    node,
                                    self.sample_coord(x),
                                    self.sample_coord(y),
                                    self.sample_coord(z),
                                );
                                if m != 0 {
                                    for zz in z..zn {
                                        for yy in y..yn {
                                            let row = (x - ox) as usize
                                                + sx * ((yy - oy) as usize + sy * (zz - oz) as usize);
                                            buf[row..row + (xn - x) as usize].fill(m);
                                        }
                                    }
                                    c += ((xn - x) * (yn - y) * (zn - z)) as usize;
                                }
                                x = xn;
                            }
                            y = yn;
                        }
                        z = zn;
                    }
                }
                c
            }
        }
    }
}

impl CompiledGeometry {
    /// `masonView.classify`: plain classification `r` of `[lo, hi)` (a matter, `0` or `-1`) as the laid document says it: a matter
    /// whose bricks or tiles are laid there is mixed, a tiling's deep inside its inner matter.
    fn laid_class(&self, r: i16, lo: IVec3, hi: IVec3) -> i16 {
        if r <= 0 || (!self.has_masonry && self.tiling.is_none()) {
            return r;
        }
        let ru = r as u8;
        if let Some(ref tiling) = self.tiling {
            if let Some(t) = tiling.rule_for(ru) {
                if t.depth > 0.0
                    && (tiling.reads > 0.0 || tiling.faces)
                    && self.deep_box([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z], t.depth)
                {
                    return t.inner as i16;
                }
                if t.plain && !flaws_near(t, [lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]) {
                    return r;
                }
                return -1;
            }
        }
        if self.masonry[ru as usize].is_some() {
            -1
        } else {
            r
        }
    }

    /// Pruned node `n` narrowed to `[lo, hi)` (`prunedAt`; a surface document's grown by its halo of one cell).
    fn narrow(&self, n: &Pruned, lo: IVec3, hi: IVec3) -> Pruned {
        match n {
            Pruned::Uniform(m) => Pruned::Uniform(*m),
            Pruned::Tree(t) if self.surface => {
                self.pruned_at(t, lo.x - 1, lo.y - 1, lo.z - 1, hi.x + 1, hi.y + 1, hi.z + 1)
            }
            Pruned::Tree(t) => self.pruned_at(t, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z),
        }
    }
}

/// The document narrowed to a box (`geometry.ts:solidView`, `surfaceView`, with `masonView` over them): what a regional object's
/// coarse nodes are sampled from (`tp_voxel::sample_node`), the same answers as the whole document's within its box.
struct GeometryView<'a> {
    geom: &'a CompiledGeometry,
    node: Pruned,
}

impl GeneratorView for GeometryView<'_> {
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let g = self.geom;
        if g.surface {
            let r = g.narrow(&self.node, lo, hi);
            return if matches!(r, Pruned::Uniform(0)) || filled_pruned(&r) { 0 } else { -1 };
        }
        let r = match &self.node {
            Pruned::Uniform(m) => *m as i16,
            Pruned::Tree(t) => match g.pruned_at(t, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z) {
                Pruned::Uniform(m) => m as i16,
                Pruned::Tree(_) => -1,
            },
        };
        g.laid_class(r, lo, hi)
    }

    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let g = self.geom;
        // (a surface document's cell is its whole generator's; a solid one's its plain design, no masonry laid)
        if g.surface {
            return g.at(x, y, z);
        }
        match &self.node {
            Pruned::Uniform(m) => *m,
            Pruned::Tree(t) => eval_node(t, g.sample_coord(x), g.sample_coord(y), g.sample_coord(z)),
        }
    }

    fn within(&self, lo: IVec3, hi: IVec3) -> Box<dyn GeneratorView + '_> {
        Box::new(GeometryView { geom: self.geom, node: self.geom.narrow(&self.node, lo, hi) })
    }

    fn distance(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        let g = self.geom;
        if g.surface {
            return None;
        }
        Some(match &self.node {
            Pruned::Uniform(m) => {
                if *m != 0 {
                    -1.0
                } else {
                    f64::INFINITY
                }
            }
            Pruned::Tree(t) => dist_node(t, x * g.inv_scale, y * g.inv_scale, z * g.inv_scale) * g.scale,
        })
    }

    fn has_distance(&self) -> bool {
        !self.geom.surface
    }
}

impl VoxelGenerator for CompiledGeometry {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        if self.surface {
            let m = self.solid_at(x, y, z);
            if m != 0
                && !(self.solid_at(x - 1, y, z) != 0
                    && self.solid_at(x + 1, y, z) != 0
                    && self.solid_at(x, y - 1, z) != 0
                    && self.solid_at(x, y + 1, z) != 0
                    && self.solid_at(x, y, z - 1) != 0
                    && self.solid_at(x, y, z + 1) != 0)
            {
                m
            } else {
                0
            }
        } else if self.has_masonry || self.tiling.is_some() {
            let m = self.solid_at(x, y, z);
            if m == 0 {
                return 0;
            }
            if let Some(ref r) = self.masonry[m as usize] {
                return self.lay(r, x, y, z);
            }
            if let Some(ref tiling) = self.tiling {
                if let Some(t) = tiling.rule_for(m) {
                    let depth_ref = if tiling.reads > 0.0 || tiling.faces {
                        Some(GeometryDepth::new(self))
                    } else {
                        None
                    };
                    let d_trait: Option<&dyn DepthField> =
                        depth_ref.as_ref().map(|d| d as &dyn DepthField);
                    return tile_cell(t, x, y, z, d_trait);
                }
            }
            m
        } else {
            eval_node(
                &self.root,
                self.sample_coord(x),
                self.sample_coord(y),
                self.sample_coord(z),
            )
        }
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        if self.surface {
            let r = self.pruned_at(
                &self.root,
                lo.x - 1,
                lo.y - 1,
                lo.z - 1,
                hi.x + 1,
                hi.y + 1,
                hi.z + 1,
            );
            return if matches!(r, Pruned::Uniform(0)) || filled_pruned(&r) {
                0
            } else {
                -1
            };
        }
        let r = match self.pruned_at(&self.root, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z) {
            Pruned::Uniform(m) => m as i16,
            Pruned::Tree(_) => -1,
        };
        self.laid_class(r, lo, hi)
    }

    fn within(&self, lo: IVec3, hi: IVec3) -> Option<Box<dyn GeneratorView + '_>> {
        let root = Pruned::Tree(Arc::clone(&self.root));
        Some(Box::new(GeometryView { geom: self, node: self.narrow(&root, lo, hi) }))
    }

    fn signed_distance(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        Some(self.distance(x, y, z))
    }

    fn has_distance(&self) -> bool {
        true
    }

    fn block_level(&self) -> Option<u8> {
        self.block_level
    }

    fn fill(&self, lo: IVec3, hi: IVec3, out: &mut [u8; BRICK_CELLS]) -> u32 {
        if self.surface {
            let sx = (hi.x - lo.x + 2) as usize;
            let sy = (hi.y - lo.y + 2) as usize;
            let sz = (hi.z - lo.z + 2) as usize;
            let mut grid = vec![0u8; sx * sy * sz];
            let pr = self.pruned_at(
                &self.root,
                lo.x - 1,
                lo.y - 1,
                lo.z - 1,
                hi.x + 1,
                hi.y + 1,
                hi.z + 1,
            );
            self.fill_block(
                &pr,
                lo.x - 1,
                lo.y - 1,
                lo.z - 1,
                hi.x + 1,
                hi.y + 1,
                hi.z + 1,
                &mut grid,
                lo.x - 1,
                lo.y - 1,
                lo.z - 1,
                sx,
                sy,
            );
            let mut c = 0usize;
            for z in 1..(sz - 1) {
                for y in 1..(sy - 1) {
                    for x in 1..(sx - 1) {
                        let i = x + sx * (y + sy * z);
                        let m = grid[i];
                        if m == 0
                            || (grid[i - 1] != 0
                                && grid[i + 1] != 0
                                && grid[i - sx] != 0
                                && grid[i + sx] != 0
                                && grid[i - sx * sy] != 0
                                && grid[i + sx * sy] != 0)
                        {
                            continue;
                        }
                        let bx = ((lo.x + x as i32 - 1) & 15) as usize;
                        let by = ((lo.y + y as i32 - 1) & 15) as usize;
                        let bz = ((lo.z + z as i32 - 1) & 15) as usize;
                        out[bx + 16 * by + 256 * bz] = m;
                        c += 1;
                    }
                }
            }
            return c as u32;
        }

        let pr = self.pruned_at(&self.root, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z);
        let mut c = self.fill_block(
            &pr,
            lo.x,
            lo.y,
            lo.z,
            hi.x,
            hi.y,
            hi.z,
            out,
            lo.x & !15,
            lo.y & !15,
            lo.z & !15,
            16,
            16,
        );
        if !self.has_masonry && self.tiling.is_none() {
            return c as u32;
        }
        let depth_ref = self.tiling.as_ref().and_then(|t| {
            if t.reads > 0.0 || t.faces {
                Some(GeometryDepth::new(self))
            } else {
                None
            }
        });
        let d_trait: Option<&dyn DepthField> = depth_ref.as_ref().map(|d| d as &dyn DepthField);
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                for x in lo.x..hi.x {
                    let i = (x & 15) as usize + row;
                    let m = out[i];
                    if m == 0 {
                        continue;
                    }
                    let next = if let Some(ref r) = self.masonry[m as usize] {
                        self.lay(r, x, y, z)
                    } else if let Some(t) = self.tiling.as_ref().and_then(|tl| tl.rule_for(m)) {
                        tile_cell(t, x, y, z, d_trait)
                    } else {
                        continue;
                    };
                    if next != m {
                        out[i] = next;
                        if next == 0 {
                            c -= 1;
                        }
                    }
                }
            }
        }
        c as u32
    }
}

struct BuildCtx<'a> {
    defs: &'a FxHashMap<String, Value>,
    palette: &'a Palette,
    seed: i32,
    doc_seed: i32,
    reads_seed: bool,
    node_count: usize,
}

impl<'a> BuildCtx<'a> {
    fn mix(&mut self, k: i32) -> i32 {
        self.reads_seed = true;
        let h = (self.seed as u32).wrapping_mul(73_856_093)
            ^ (self.doc_seed as u32).wrapping_mul(19_349_663)
            ^ (k as u32).wrapping_mul(83_492_791);
        (h & 0x7fff_ffff) as i32
    }

    fn build(&mut self, node: &Value, inherited: u8) -> Result<Arc<Node>, SceneError> {
        let obj = node
            .as_object()
            .ok_or_else(|| SceneError::geometry("expected node object"))?;
        let m = match obj.get("material") {
            Some(mv) => resolve_mat_val(mv, self.palette)?,
            None => inherited,
        };
        let t = obj.get("transform");
        let p = t
            .and_then(|tr| tr.get("position"))
            .and_then(as_vec3)
            .unwrap_or([0.0; 3]);
        let s = t
            .and_then(|tr| tr.get("scale"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let rot = t
            .and_then(|tr| tr.get("rotation"))
            .and_then(|v| as_vec(v, 4))
            .map(|q| quat_to_mat3([q[0], q[1], q[2], q[3]]));
        let plain = rot.is_none() && s == 1.0 && p == [0.0; 3];
        self.node_count += 1;

        let op_name = obj.get("op").and_then(Value::as_str).unwrap_or("");
        let mut kids_for_bounds: Vec<Arc<Node>> = Vec::new();
        let (op, lo, hi, explicit_grow, extra_lip): (NodeOp, [f64; 3], [f64; 3], Option<f64>, Option<f64>) = match op_name {
            "box" => {
                let sz = as_vec3(&obj["size"]).unwrap();
                (NodeOp::Box { size: sz }, [0.0; 3], sz, None, None)
            }
            "sphere" => {
                let r = obj["radius"].as_f64().unwrap();
                (NodeOp::Sphere { r2: r * r }, [-r, -r, -r], [r, r, r], None, None)
            }
            "ellipsoid" => {
                let rad = as_vec3(&obj["radii"]).unwrap();
                let grow = rad[0].max(rad[1]).max(rad[2]) / rad[0].min(rad[1]).min(rad[2]);
                (
                    NodeOp::Ellipsoid { inv: [1.0 / rad[0], 1.0 / rad[1], 1.0 / rad[2]] },
                    [-rad[0], -rad[1], -rad[2]],
                    rad,
                    Some(grow),
                    None,
                )
            }
            "cylinder" => {
                let r = obj["radius"].as_f64().unwrap();
                let h = obj["height"].as_f64().unwrap();
                (NodeOp::Cylinder { r2: r * r, h }, [-r, 0.0, -r], [r, h, r], None, None)
            }
            "cone" => {
                let r0 = obj["radiusBottom"].as_f64().unwrap();
                let r1 = obj.get("radiusTop").and_then(Value::as_f64).unwrap_or(0.0);
                let h = obj["height"].as_f64().unwrap();
                let r = r0.max(r1);
                (NodeOp::Cone { r0, r1, h }, [-r, 0.0, -r], [r, h, r], None, None)
            }
            "capsule" => {
                let r = obj["radius"].as_f64().unwrap();
                let h = obj["height"].as_f64().unwrap();
                (NodeOp::Capsule { r, h }, [-r, 0.0, -r], [r, h, r], None, None)
            }
            "torus" => {
                let major = obj["radius"].as_f64().unwrap();
                let tube = obj["tube"].as_f64().unwrap();
                let e = major + tube;
                (NodeOp::Torus { major, t2: tube * tube }, [-e, -tube, -e], [e, tube, e], None, None)
            }
            "roundedBox" => {
                let sz = as_vec3(&obj["size"]).unwrap();
                let r = obj["radius"].as_f64().unwrap();
                (NodeOp::RoundedBox { size: sz, r }, [0.0; 3], sz, None, None)
            }
            "pyramid" => {
                let sz = as_vec3(&obj["size"]).unwrap();
                (NodeOp::Pyramid { size: sz }, [0.0; 3], sz, None, None)
            }
            "wedge" => {
                let sz = as_vec3(&obj["size"]).unwrap();
                (NodeOp::Wedge { size: sz }, [0.0; 3], sz, None, None)
            }
            "halfSpace" => {
                let nrm = as_vec3(&obj["normal"]).unwrap();
                let l = hypot3(nrm[0], nrm[1], nrm[2]);
                let off = obj.get("offset").and_then(Value::as_f64).unwrap_or(0.0) / l;
                (
                    NodeOp::HalfSpace {
                        normal: [nrm[0] / l, nrm[1] / l, nrm[2] / l],
                        offset: off,
                    },
                    [-1e7; 3],
                    [1e7; 3],
                    None,
                    None,
                )
            }
            "polyhedron" => {
                let (planes, lo, hi) = parse_polyhedron(&obj["planes"], "")?;
                (NodeOp::Polyhedron { planes }, lo, hi, None, None)
            }
            "extrude" => {
                let prof = parse_profile(&obj["profile"], "")?;
                let dep = obj["depth"].as_f64().unwrap();
                let lo = [prof.lo[0], prof.lo[1], 0.0];
                let hi = [prof.hi[0], prof.hi[1], dep];
                (NodeOp::Extrude { profile: prof, depth: dep }, lo, hi, None, None)
            }
            "revolve" => {
                let prof = parse_profile(&obj["profile"], "")?;
                let r = prof.hi[0];
                let ang = obj.get("angle").and_then(Value::as_f64).unwrap_or(360.0);
                let lo = [-r, prof.lo[1], -r];
                let hi = [r, prof.hi[1], r];
                (
                    NodeOp::Revolve {
                        profile: prof,
                        full: ang >= 360.0,
                        turn: ang.to_radians(),
                    },
                    lo,
                    hi,
                    None,
                    None,
                )
            }
            "sweep" => {
                let (sw, lo, hi) = build_sweep(obj)?;
                (NodeOp::Sweep(Arc::new(sw)), lo, hi, None, None)
            }
            "union" | "intersection" | "symmetricDifference" => {
                let mut children = Vec::new();
                for c in obj["children"].as_array().unwrap() {
                    children.push(self.build(c, m)?);
                }
                let (lo, hi) = merge_bounds(&children, op_name == "intersection");
                kids_for_bounds.extend(children.iter().cloned());
                let op = match op_name {
                    "union" => NodeOp::Union { children },
                    "intersection" => NodeOp::Intersection { children },
                    _ => NodeOp::SymmetricDifference { children },
                };
                (op, lo, hi, None, None)
            }
            "difference" => {
                let base = self.build(&obj["base"], m)?;
                let mut subtract = Vec::new();
                for c in obj["subtract"].as_array().unwrap() {
                    subtract.push(self.build(c, m)?);
                }
                let (lo, hi) = (base.lo, base.hi);
                kids_for_bounds.push(Arc::clone(&base));
                kids_for_bounds.extend(subtract.iter().cloned());
                (NodeOp::Difference { base, subtract }, lo, hi, None, None)
            }
            "instance" => {
                let r_name = obj["ref"].as_str().unwrap();
                let child = self.build(&self.defs[r_name], m)?;
                let (lo, hi) = (child.lo, child.hi);
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Instance { child }, lo, hi, None, None)
            }
            "clip" => {
                let child = self.build(&obj["child"], m)?;
                let min = as_vec3(&obj["min"]).unwrap();
                let max = as_vec3(&obj["max"]).unwrap();
                let lo = [child.lo[0].max(min[0]), child.lo[1].max(min[1]), child.lo[2].max(min[2])];
                let hi = [child.hi[0].min(max[0]), child.hi[1].min(max[1]), child.hi[2].min(max[2])];
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Clip { child, min, max }, lo, hi, None, None)
            }
            "complement" => {
                let child = self.build(&obj["child"], m)?;
                let min = as_vec3(&obj["min"]).unwrap();
                let max = as_vec3(&obj["max"]).unwrap();
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Complement { child, min, max }, min, max, None, None)
            }
            "mirror" => {
                let c = self.build(&obj["child"], m)?;
                let nrm = as_vec3(&obj["normal"]).unwrap();
                let l = hypot3(nrm[0], nrm[1], nrm[2]);
                let u = [nrm[0] / l, nrm[1] / l, nrm[2] / l];
                let d = obj.get("offset").and_then(Value::as_f64).unwrap_or(0.0) / l;
                let rm = [
                    1.0 - 2.0 * u[0] * u[0], -2.0 * u[0] * u[1], -2.0 * u[0] * u[2],
                    -2.0 * u[1] * u[0], 1.0 - 2.0 * u[1] * u[1], -2.0 * u[1] * u[2],
                    -2.0 * u[2] * u[0], -2.0 * u[2] * u[1], 1.0 - 2.0 * u[2] * u[2],
                ];
                let w = wrap_node(
                    Arc::clone(&c),
                    [2.0 * d * u[0], 2.0 * d * u[1], 2.0 * d * u[2]],
                    Some(rm),
                    &mut self.node_count,
                );
                let children = if obj.get("keep").and_then(Value::as_bool) == Some(false) {
                    vec![w]
                } else {
                    vec![c, w]
                };
                let (lo, hi) = merge_bounds(&children, false);
                kids_for_bounds.extend(children.iter().cloned());
                (NodeOp::Union { children }, lo, hi, None, None)
            }
            "radialArray" => {
                let c = self.build(&obj["child"], m)?;
                let cnt = obj["count"].as_i64().unwrap() as usize;
                let angle = obj.get("angle").and_then(Value::as_f64).unwrap_or(360.0);
                let step = if angle >= 360.0 {
                    360.0 / cnt as f64
                } else if cnt > 1 {
                    angle / (cnt - 1) as f64
                } else {
                    0.0
                };
                let mut children = Vec::with_capacity(cnt);
                for i in 0..cnt {
                    let a = (i as f64 * step).to_radians();
                    let co = js_cos(a);
                    let si = js_sin(a);
                    children.push(wrap_node(
                        Arc::clone(&c),
                        [0.0; 3],
                        Some([co, 0.0, -si, 0.0, 1.0, 0.0, si, 0.0, co]),
                        &mut self.node_count,
                    ));
                }
                let (lo, hi) = merge_bounds(&children, false);
                kids_for_bounds.extend(children.iter().cloned());
                (NodeOp::Union { children }, lo, hi, None, None)
            }
            "pathArray" => {
                let c = self.build(&obj["child"], m)?;
                let poly = sample_curve(&obj["curve"])?;
                let up = obj.get("up").and_then(as_vec3).unwrap_or([0.0, 1.0, 0.0]);
                let f_arr = transport_frames(&poly.points, poly.closed, up);
                let segs = f_arr.len() / 9;
                let np = poly.points.len() / 3;
                let mut cum = Vec::with_capacity(segs + 1);
                cum.push(0.0);
                for i in 0..segs {
                    let j = (i + 1) % np;
                    let len = hypot3(
                        poly.points[3 * j] - poly.points[3 * i],
                        poly.points[3 * j + 1] - poly.points[3 * i + 1],
                        poly.points[3 * j + 2] - poly.points[3 * i + 2],
                    );
                    cum.push(cum[i] + len);
                }
                let total_l = cum[segs];
                let cnt = obj["count"].as_i64().unwrap() as usize;
                let align = obj.get("align").and_then(Value::as_bool) != Some(false);
                let mut children = Vec::with_capacity(cnt);
                let mut k = 0usize;
                for i in 0..cnt {
                    let s_pos = if poly.closed {
                        (i as f64 * total_l) / cnt as f64
                    } else if cnt > 1 {
                        (i as f64 * total_l) / (cnt - 1) as f64
                    } else {
                        0.0
                    };
                    while k < segs - 1 && cum[k + 1] <= s_pos {
                        k += 1;
                    }
                    let frac = (s_pos - cum[k]) / (cum[k + 1] - cum[k]);
                    let j = (k + 1) % np;
                    let at = [
                        poly.points[3 * k] + frac * (poly.points[3 * j] - poly.points[3 * k]),
                        poly.points[3 * k + 1] + frac * (poly.points[3 * j + 1] - poly.points[3 * k + 1]),
                        poly.points[3 * k + 2] + frac * (poly.points[3 * j + 2] - poly.points[3 * k + 2]),
                    ];
                    let rm = if align {
                        let t_v = &f_arr[9 * k..9 * k + 3];
                        let n_v = &f_arr[9 * k + 3..9 * k + 6];
                        let u_v = &f_arr[9 * k + 6..9 * k + 9];
                        Some([t_v[0], n_v[0], -u_v[0], t_v[1], n_v[1], -u_v[1], t_v[2], n_v[2], -u_v[2]])
                    } else {
                        None
                    };
                    children.push(wrap_node(Arc::clone(&c), at, rm, &mut self.node_count));
                }
                let (lo, hi) = merge_bounds(&children, false);
                kids_for_bounds.extend(children.iter().cloned());
                (NodeOp::Union { children }, lo, hi, None, None)
            }
            "repeat" => {
                let child = self.build(&obj["child"], m)?;
                let cnt_arr = obj["count"].as_array().unwrap();
                let count = [
                    cnt_arr[0].as_i64().unwrap() as i32,
                    cnt_arr[1].as_i64().unwrap() as i32,
                    cnt_arr[2].as_i64().unwrap() as i32,
                ];
                let step = as_vec3(&obj["step"]).unwrap();
                let lo = [
                    child.lo[0] + 0.0f64.min((count[0] - 1) as f64 * step[0]),
                    child.lo[1] + 0.0f64.min((count[1] - 1) as f64 * step[1]),
                    child.lo[2] + 0.0f64.min((count[2] - 1) as f64 * step[2]),
                ];
                let hi = [
                    child.hi[0] + 0.0f64.max((count[0] - 1) as f64 * step[0]),
                    child.hi[1] + 0.0f64.max((count[1] - 1) as f64 * step[1]),
                    child.hi[2] + 0.0f64.max((count[2] - 1) as f64 * step[2]),
                ];
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Repeat { child, count, step }, lo, hi, None, None)
            }
            "offset" => {
                let child = self.build(&obj["child"], m)?;
                let delta = obj["distance"].as_f64().unwrap();
                let g = delta.max(0.0) * child.grow;
                let lo = [child.lo[0] - g, child.lo[1] - g, child.lo[2] - g];
                let hi = [child.hi[0] + g, child.hi[1] + g, child.hi[2] + g];
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Offset { child, delta }, lo, hi, None, None)
            }
            "shell" => {
                let child = self.build(&obj["child"], m)?;
                let t_val = obj["thickness"].as_f64().unwrap();
                let side = match obj.get("side").and_then(Value::as_str) {
                    Some("outside") => 1u8,
                    Some("center") => 2u8,
                    _ => 0u8,
                };
                let g = match side {
                    1 => t_val * child.grow,
                    2 => t_val * 0.5 * child.grow,
                    _ => 0.0,
                };
                let lo = [child.lo[0] - g, child.lo[1] - g, child.lo[2] - g];
                let hi = [child.hi[0] + g, child.hi[1] + g, child.hi[2] + g];
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Shell { child, t: t_val, side }, lo, hi, None, None)
            }
            "smoothUnion" => {
                let mut children = Vec::new();
                for c in obj["children"].as_array().unwrap() {
                    children.push(self.build(c, m)?);
                }
                let k = obj["radius"].as_f64().unwrap();
                let max_g = children.iter().map(|c| c.grow).fold(1.0f64, f64::max);
                let g = (k * 0.25) * max_g;
                let (mut lo, mut hi) = merge_bounds(&children, false);
                for a in 0..3 {
                    lo[a] -= g;
                    hi[a] += g;
                }
                kids_for_bounds.extend(children.iter().cloned());
                (NodeOp::SmoothUnion { children, k }, lo, hi, None, None)
            }
            "displace" => {
                let child = self.build(&obj["child"], m)?;
                let field = self.compile_field_val(&obj["field"], m)?;
                if !field.lo.is_finite() || !field.hi.is_finite() {
                    return Err(SceneError::geometry(
                        "displace field must be bounded (wrap position/distance with min/max)",
                    ));
                }
                let g = (-field.lo).max(0.0) * child.grow;
                let lo = [child.lo[0] - g, child.lo[1] - g, child.lo[2] - g];
                let hi = [child.hi[0] + g, child.hi[1] + g, child.hi[2] + g];
                let lip = child.lip + field.lip;
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Displace { child, field }, lo, hi, None, Some(lip))
            }
            "threshold" => {
                let field = self.compile_field_val(&obj["field"], m)?;
                let value = obj.get("value").and_then(Value::as_f64).unwrap_or(0.0);
                let min = as_vec3(&obj["min"]).unwrap();
                let max = as_vec3(&obj["max"]).unwrap();
                (NodeOp::Threshold { field, value, min, max }, min, max, None, Some(1.0))
            }
            "paint" => {
                let child = self.build(&obj["child"], inherited)?;
                let region = self.build(&obj["region"], inherited)?;
                let (lo, hi) = (child.lo, child.hi);
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::Paint { child, region, paint: m }, lo, hi, None, None)
            }
            "paintByField" => {
                let child = self.build(&obj["child"], inherited)?;
                let field = self.compile_field_val(&obj["field"], m)?;
                let mut stops = Vec::new();
                for st in obj["stops"].as_array().unwrap() {
                    let pair = st.as_array().unwrap();
                    stops.push((pair[0].as_f64().unwrap(), resolve_mat_val(&pair[1], self.palette)?));
                }
                let (lo, hi) = (child.lo, child.hi);
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::PaintByField { child, field, stops }, lo, hi, None, None)
            }
            "paintByNormal" => {
                let child = self.build(&obj["child"], inherited)?;
                let d = obj.get("direction").and_then(as_vec3).unwrap_or([0.0, 1.0, 0.0]);
                let l = hypot3(d[0], d[1], d[2]);
                let dir = [d[0] / l, d[1] / l, d[2] / l];
                let cos = js_cos(obj.get("angle").and_then(Value::as_f64).unwrap_or(45.0).to_radians());
                let depth = obj.get("depth").and_then(Value::as_f64).unwrap_or(2.0);
                let (lo, hi) = (child.lo, child.hi);
                kids_for_bounds.push(Arc::clone(&child));
                (NodeOp::PaintByNormal { child, paint: m, dir, cos, depth }, lo, hi, None, None)
            }
            other => return Err(SceneError::geometry(format!("unknown geometry op '{other}'"))),
        };

        let lip = extra_lip.unwrap_or_else(|| {
            if kids_for_bounds.is_empty() {
                1.0
            } else {
                kids_for_bounds.iter().map(|c| c.lip).fold(0.0f64, f64::max)
            }
        });
        let grow = explicit_grow.unwrap_or_else(|| {
            if kids_for_bounds.is_empty() || op_name == "threshold" {
                1.0
            } else {
                kids_for_bounds.iter().map(|c| c.grow).fold(0.0f64, f64::max)
            }
        });
        let tight = match &op {
            NodeOp::Box { .. }
            | NodeOp::Sphere { .. }
            | NodeOp::Cylinder { .. }
            | NodeOp::Cone { .. }
            | NodeOp::Capsule { .. }
            | NodeOp::Torus { .. }
            | NodeOp::RoundedBox { .. } => 1.0,
            NodeOp::Ellipsoid { .. } => grow,
            NodeOp::Union { children } => {
                if !children.is_empty() && children.iter().all(|c| c.tight > 0.0) {
                    children.iter().map(|c| c.tight).fold(0.0f64, f64::max)
                } else {
                    0.0
                }
            }
            NodeOp::Repeat { child, .. } | NodeOp::Instance { child } => child.tight,
            NodeOp::Difference { base, .. } => base.tight,
            _ => 0.0,
        };

        let (plo, phi) = to_parent(p, s, rot, lo, hi);
        Ok(Arc::new(Node {
            op,
            m,
            p,
            s,
            r: rot,
            lo: plo,
            hi: phi,
            llo: lo,
            lhi: hi,
            lip,
            grow,
            tight,
            plain,
        }))
    }

    fn compile_field_val(&mut self, f: &Value, m: u8) -> Result<CompiledField, SceneError> {
        // Two-pass closure borrowing workaround via recursive helper:
        fn inner(ctx: &mut BuildCtx<'_>, f: &Value, m: u8) -> Result<CompiledField, SceneError> {
            let op = f["op"].as_str().unwrap_or("");
            if op == "distance" {
                let n = ctx.build(&f["of"], m)?;
                let lip = n.lip;
                let df: DistanceFn = Arc::new(move |x, y, z| dist_node(&n, x, y, z));
                return compile_field(
                    f,
                    &mut |_| Ok((Arc::clone(&df), lip)),
                    &mut |k| ctx.mix(k),
                );
            }
            // Delegate non-distance / nested fields safely:
            let mut sub_dists: Vec<(DistanceFn, f64)> = Vec::new();
            fn gather_dists(
                ctx: &mut BuildCtx<'_>,
                f: &Value,
                m: u8,
                out: &mut Vec<(DistanceFn, f64)>,
            ) -> Result<(), SceneError> {
                match f["op"].as_str().unwrap_or("") {
                    "distance" => {
                        let n = ctx.build(&f["of"], m)?;
                        let lip = n.lip;
                        let df: DistanceFn = Arc::new(move |x, y, z| dist_node(&n, x, y, z));
                        out.push((df, lip));
                    }
                    "add" | "sub" | "mul" | "min" | "max" => {
                        gather_dists(ctx, &f["a"], m, out)?;
                        gather_dists(ctx, &f["b"], m, out)?;
                    }
                    "lerp" => {
                        gather_dists(ctx, &f["a"], m, out)?;
                        gather_dists(ctx, &f["b"], m, out)?;
                        gather_dists(ctx, &f["t"], m, out)?;
                    }
                    _ => {}
                }
                Ok(())
            }
            gather_dists(ctx, f, m, &mut sub_dists)?;
            let mut idx = 0usize;
            compile_field(
                f,
                &mut |_| {
                    let res = sub_dists[idx].clone();
                    idx += 1;
                    Ok(res)
                },
                &mut |k| ctx.mix(k),
            )
        }
        inner(self, f, m)
    }
}

fn build_sweep(obj: &Map<String, Value>) -> Result<(SweepData, [f64; 3], [f64; 3]), SceneError> {
    let poly = sample_curve(&obj["curve"])?;
    let np = poly.points.len() / 3;
    let segs = if poly.closed { np } else { np - 1 };
    let mut a = vec![0.0; 3 * segs];
    let mut b = vec![0.0; 3 * segs];
    let sl = vec![0.0; 3 * segs];
    let sh = vec![0.0; 3 * segs];
    for i in 0..segs {
        let j = (i + 1) % np;
        for ax in 0..3 {
            a[3 * i + ax] = poly.points[3 * i + ax];
            b[3 * i + ax] = poly.points[3 * j + ax];
        }
    }
    let mut sw = SweepData {
        tube: false,
        flat: false,
        r: 0.0,
        last: segs.saturating_sub(1),
        a,
        b,
        d: Vec::new(),
        l2: Vec::new(),
        ma: Vec::new(),
        mb: Vec::new(),
        u: Vec::new(),
        n: Vec::new(),
        profile: None,
        sl,
        sh,
        cand: (0..segs).collect(),
    };
    let grow: f64;
    if let Some(rad_val) = obj.get("radius") {
        let r = rad_val.as_f64().unwrap();
        let mut d = vec![0.0; 3 * segs];
        let mut l2 = vec![0.0; segs];
        for i in 0..segs {
            for ax in 0..3 {
                d[3 * i + ax] = sw.b[3 * i + ax] - sw.a[3 * i + ax];
            }
            l2[i] = d[3 * i].powi(2) + d[3 * i + 1].powi(2) + d[3 * i + 2].powi(2);
        }
        sw.tube = true;
        sw.r = r;
        sw.flat = obj.get("caps").and_then(Value::as_str) == Some("flat") && !poly.closed;
        sw.d = d;
        sw.l2 = l2;
        grow = r;
    } else {
        let up = obj.get("up").and_then(as_vec3).unwrap_or([0.0, 1.0, 0.0]);
        let f_arr = transport_frames(&poly.points, poly.closed, up);
        let prof = parse_profile(&obj["profile"], "")?;
        let mut ma = vec![0.0; 3 * segs];
        let mut mb = vec![0.0; 3 * segs];
        let mut u = vec![0.0; 3 * segs];
        let mut n = vec![0.0; 3 * segs];
        let t_of = |i: usize| [f_arr[9 * i], f_arr[9 * i + 1], f_arr[9 * i + 2]];
        for i in 0..segs {
            let t = t_of(i);
            let before = if i > 0 || poly.closed { t_of((i + segs - 1) % segs) } else { t };
            let after = if i < segs - 1 || poly.closed { t_of((i + 1) % segs) } else { t };
            let mitre = |q: [f64; 3]| -> [f64; 3] {
                let v = [t[0] + q[0], t[1] + q[1], t[2] + q[2]];
                let l = hypot3(v[0], v[1], v[2]);
                [v[0] / l, v[1] / l, v[2] / l]
            };
            let m_a = mitre(before);
            let m_b = mitre(after);
            for ax in 0..3 {
                ma[3 * i + ax] = m_a[ax];
                mb[3 * i + ax] = m_b[ax];
                n[3 * i + ax] = f_arr[9 * i + 3 + ax];
                u[3 * i + ax] = f_arr[9 * i + 6 + ax];
            }
        }
        for i in 0..segs {
            let t = t_of(i);
            for ax in 0..3 {
                sw.sl[3 * i + ax] = f64::INFINITY;
                sw.sh[3 * i + ax] = f64::NEG_INFINITY;
            }
            for &uu in &[prof.lo[0], prof.hi[0]] {
                for &vv in &[prof.lo[1], prof.hi[1]] {
                    let w = [
                        uu * u[3 * i] + vv * n[3 * i],
                        uu * u[3 * i + 1] + vv * n[3 * i + 1],
                        uu * u[3 * i + 2] + vv * n[3 * i + 2],
                    ];
                    let d_plane = |m_arr: &[f64], o: [f64; 3]| -> f64 {
                        (m_arr[3 * i] * (o[0] - w[0])
                            + m_arr[3 * i + 1] * (o[1] - w[1])
                            + m_arr[3 * i + 2] * (o[2] - w[2]))
                            / (m_arr[3 * i] * t[0]
                                + m_arr[3 * i + 1] * t[1]
                                + m_arr[3 * i + 2] * t[2])
                    };
                    let ab = [
                        sw.b[3 * i] - sw.a[3 * i],
                        sw.b[3 * i + 1] - sw.a[3 * i + 1],
                        sw.b[3 * i + 2] - sw.a[3 * i + 2],
                    ];
                    for s_val in [d_plane(&ma, [0.0; 3]), d_plane(&mb, ab)] {
                        for ax in 0..3 {
                            let x = sw.a[3 * i + ax] + w[ax] + s_val * t[ax];
                            sw.sl[3 * i + ax] = sw.sl[3 * i + ax].min(x);
                            sw.sh[3 * i + ax] = sw.sh[3 * i + ax].max(x);
                        }
                    }
                }
            }
        }
        sw.ma = ma;
        sw.mb = mb;
        sw.u = u;
        sw.n = n;
        sw.profile = Some(prof);
        grow = -1.0;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..segs {
        for ax in 0..3 {
            if grow >= 0.0 {
                sw.sl[3 * i + ax] = sw.a[3 * i + ax].min(sw.b[3 * i + ax]) - grow;
                sw.sh[3 * i + ax] = sw.a[3 * i + ax].max(sw.b[3 * i + ax]) + grow;
            }
            lo[ax] = lo[ax].min(sw.sl[3 * i + ax]);
            hi[ax] = hi[ax].max(sw.sh[3 * i + ax]);
        }
    }
    Ok((sw, lo, hi))
}

/// Compile a validated `ObjectDocument` into a `CompiledGeometry` (`VoxelGenerator`).
pub fn compile_geometry(
    doc: &ObjectDocument,
    palette: &Palette,
    fallback_material: u8,
    scale: f64,
    seed: i32,
    checked: bool,
) -> Result<CompiledGeometry, SceneError> {
    let mut ctx = BuildCtx {
        defs: &doc.definitions,
        palette,
        seed,
        doc_seed: doc.seed.unwrap_or(0),
        reads_seed: false,
        node_count: 0,
    };
    let root_json = design_root(doc);
    let root = ctx.build(&root_json, fallback_material)?;
    let max = doc.bounds.max;
    if checked
        && (root.lo.iter().any(|&v| v < -1e-6)
            || (0..3).any(|a| root.hi[a] > max[a] as f64 + 1e-6))
    {
        return Err(SceneError::geometry(format!(
            "geometry bounds [{:.2}, {:.2}, {:.2}]..[{:.2}, {:.2}, {:.2}] exceed document domain [0, 0, 0]..{:?} (add a clip)",
            root.lo[0], root.lo[1], root.lo[2], root.hi[0], root.hi[1], root.hi[2], max
        )));
    }

    let surface = doc
        .fill
        .as_ref()
        .and_then(|f| f.get("mode"))
        .and_then(Value::as_str)
        == Some("surface");
    let block_size = if doc.blocky == Some(true) && scale > 1.0 {
        scale.round() as i32
    } else {
        1
    };

    let mut masonry: [Option<MasonryRule>; 256] = std::array::from_fn(|_| None);
    let mut has_masonry = false;
    for r in value_list(doc.masonry.as_ref()) {
        let hollow = r.get("kind").and_then(Value::as_str) == Some("hollow");
        let c = r
            .get("course")
            .and_then(as_int)
            .unwrap_or(if hollow { 20 } else { 8 }) as i32;
        let j = r.get("joint").and_then(as_int).unwrap_or(1) as i32;
        let d = r.get("depth").and_then(as_int).unwrap_or(16) as i32;
        let wall = r.get("wall").and_then(as_int).unwrap_or(2) as i32;
        let spans = |lo: i32, hi: i32, n: i32| -> Vec<u8> {
            let mut table = vec![0u8; hi.max(0) as usize];
            if n <= 0 {
                return table;
            }
            let ch = ((hi - lo - (n + 1) * wall).div_euclid(n)).max(1);
            let start = lo + (hi - lo - n * ch - (n - 1) * wall).div_euclid(2);
            for k in 0..n {
                for i in (start + k * (ch + wall))..(start + k * (ch + wall) + ch) {
                    if i >= 0 && i < hi {
                        table[i as usize] = 1;
                    }
                }
            }
            table
        };
        let only = resolve_mat_val(&r["only"], palette)?;
        let mortar = resolve_mat_val(&r["material"], palette)?;
        let ch_arr = r.get("channels").and_then(Value::as_array);
        let ch0 = if hollow {
            ch_arr.and_then(|a| a.first()).and_then(as_int).unwrap_or(2) as i32
        } else {
            0
        };
        let ch1 = if hollow {
            ch_arr.and_then(|a| a.get(1)).and_then(as_int).unwrap_or(3) as i32
        } else {
            0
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
        masonry[only as usize] = Some(MasonryRule {
            m: only,
            mortar,
            hollow,
            c,
            l: r.get("length")
                .and_then(as_int)
                .unwrap_or(if hollow { 50 } else { 16 }) as i32,
            j,
            o,
            d,
            air_t: spans(0, d, ch0),
            air_y: spans(j, c, ch1),
        });
        has_masonry = true;
    }

    let tiling_list = value_list(doc.tiling.as_ref());
    let has_tiling_rules = !tiling_list.is_empty();
    let tiling = if doc.tiling.is_some() || doc.flaws.is_some() {
        let t_seed = ctx.mix(0x3905);
        Some(compile_tiling(&tiling_list, doc.flaws.as_ref(), palette, t_seed)?)
    } else {
        None
    };
    let laid = has_masonry || tiling.is_some();
    let carved = tiling.as_ref().is_some_and(|t| t.carved);
    let block_level = if block_size > 1 && !laid {
        Some([4u8, 3, 2, 1].into_iter().find(|&k| block_size % (1 << k) == 0).unwrap_or(0))
    } else {
        None
    };

    Ok(CompiledGeometry {
        extent: [root.lo, root.hi],
        root,
        dims: geometry_size(doc, scale),
        scale,
        inv_scale: 1.0 / scale,
        block_size,
        surface,
        masonry,
        has_masonry,
        tiling,
        has_tiling_rules,
        carved,
        nodes: ctx.node_count,
        reads_seed: ctx.reads_seed,
        block_level,
        lattices: RwLock::new(FxHashMap::default()),
        directions: RwLock::new(FxHashMap::default()),
        ways: RwLock::new(FxHashMap::default()),
    })
}
