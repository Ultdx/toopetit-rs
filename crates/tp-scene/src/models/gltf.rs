//! glTF 2.0 binary models (`.glb`, `models/gltf.ts`), ported verbatim: nodes (translation, rotation, scale or a matrix), triangle
//! meshes (positions, indices, texture coordinates, vertex colours, joints and weights), materials (base colour factor and texture),
//! PNG and JPEG images, skins (joints, inverse bind matrices) and animations (translation, rotation, scale; linear, step or the values
//! of a cubic spline). A mesh without skin is put in the model's space by its node's matrix; a skinned mesh stays in its bind space.
//! Matrices are 4 × 4, column-major. Numbers round to `f32` where the oracle stores them in a `Float32Array` (positions, attributes,
//! keys), stay `f64` where it keeps JSON numbers (node transforms, colour factors).

use serde_json::Value;

use crate::error::SceneError;

pub type Mat4 = [f64; 16];

/// `Math.hypot` as V8 computes it (its arguments over their largest, a Kahan sum of their squares): the oracle's numbers to the bit.
pub fn js_hypot(v: &[f64]) -> f64 {
    let mut max = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a == f64::INFINITY {
            return f64::INFINITY;
        }
        if a.is_nan() {
            return f64::NAN;
        }
        if a > max {
            max = a;
        }
    }
    if max == 0.0 {
        return 0.0;
    }
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for &x in v {
        let n = x.abs() / max;
        let s = n * n - c;
        let p = sum + s;
        c = p - sum - s;
        sum = p;
    }
    sum.sqrt() * max
}

/// `Math.round`: halves up.
#[inline]
pub fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

#[derive(Debug, Clone)]
pub struct GltfNode {
    pub name: String,
    pub parent: i32,
    pub children: Vec<usize>,
    pub t: [f64; 3],
    pub r: [f64; 4],
    pub s: [f64; 3],
}

/// A triangle mesh: per vertex its position (model or bind space), and when given its texture coordinates, colour (linear RGBA),
/// joints and weights; three vertices per triangle.
#[derive(Debug, Clone, Default)]
pub struct GltfMesh {
    pub positions: Vec<f32>,
    pub indices: Vec<u32>,
    pub uvs: Option<Vec<f32>>,
    pub colors: Option<Vec<f32>>,
    pub joints: Option<Vec<u16>>,
    pub weights: Option<Vec<f32>>,
    pub material: i32,
    pub skin: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GltfMaterial {
    pub name: String,
    pub color: Vec<f64>,
    pub texture: Option<usize>,
    /// Its opacity under which a sample is no matter (alpha masks).
    pub cutoff: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct GltfSkin {
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackPath {
    Translation,
    Rotation,
    Scale,
}

impl TrackPath {
    pub fn as_str(self) -> &'static str {
        match self {
            TrackPath::Translation => "translation",
            TrackPath::Rotation => "rotation",
            TrackPath::Scale => "scale",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "translation" => Some(TrackPath::Translation),
            "rotation" => Some(TrackPath::Rotation),
            "scale" => Some(TrackPath::Scale),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GltfChannel {
    pub node: usize,
    pub path: TrackPath,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
    pub step: bool,
}

#[derive(Debug, Clone)]
pub struct GltfClip {
    pub name: String,
    pub duration: f64,
    pub channels: Vec<GltfChannel>,
}

#[derive(Debug, Clone, Default)]
pub struct GltfModel {
    pub nodes: Vec<GltfNode>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub textures: Vec<Option<RgbaImage>>,
    pub skins: Vec<GltfSkin>,
    pub clips: Vec<GltfClip>,
}

pub fn trs(t: &[f64; 3], r: &[f64; 4], s: &[f64; 3]) -> Mat4 {
    let [x, y, z, w] = *r;
    let mut m = [0.0; 16];
    m[0] = (1.0 - 2.0 * (y * y + z * z)) * s[0];
    m[1] = 2.0 * (x * y + z * w) * s[0];
    m[2] = 2.0 * (x * z - y * w) * s[0];
    m[4] = 2.0 * (x * y - z * w) * s[1];
    m[5] = (1.0 - 2.0 * (x * x + z * z)) * s[1];
    m[6] = 2.0 * (y * z + x * w) * s[1];
    m[8] = 2.0 * (x * z + y * w) * s[2];
    m[9] = 2.0 * (y * z - x * w) * s[2];
    m[10] = (1.0 - 2.0 * (x * x + y * y)) * s[2];
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    m[15] = 1.0;
    m
}

pub const IDENTITY: Mat4 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

pub fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut m = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            m[4 * c + r] = a[r] * b[4 * c] + a[4 + r] * b[4 * c + 1] + a[8 + r] * b[4 * c + 2] + a[12 + r] * b[4 * c + 3];
        }
    }
    m
}

pub fn invert4(a: &Mat4) -> Mat4 {
    let [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = *a;
    let (b00, b01, b02, b03) = (a00 * a11 - a01 * a10, a00 * a12 - a02 * a10, a00 * a13 - a03 * a10, a01 * a12 - a02 * a11);
    let (b04, b05, b06, b07) = (a01 * a13 - a03 * a11, a02 * a13 - a03 * a12, a20 * a31 - a21 * a30, a20 * a32 - a22 * a30);
    let (b08, b09, b10, b11) = (a20 * a33 - a23 * a30, a21 * a32 - a22 * a31, a21 * a33 - a23 * a31, a22 * a33 - a23 * a32);
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    let k = if det != 0.0 { 1.0 / det } else { 0.0 };
    [
        (a11 * b11 - a12 * b10 + a13 * b09) * k,
        (a02 * b10 - a01 * b11 - a03 * b09) * k,
        (a31 * b05 - a32 * b04 + a33 * b03) * k,
        (a22 * b04 - a21 * b05 - a23 * b03) * k,
        (a12 * b08 - a10 * b11 - a13 * b07) * k,
        (a00 * b11 - a02 * b08 + a03 * b07) * k,
        (a32 * b02 - a30 * b05 - a33 * b01) * k,
        (a20 * b05 - a22 * b02 + a23 * b01) * k,
        (a10 * b10 - a11 * b08 + a13 * b06) * k,
        (a01 * b08 - a00 * b10 - a03 * b06) * k,
        (a30 * b04 - a31 * b02 + a33 * b00) * k,
        (a21 * b02 - a20 * b04 - a23 * b00) * k,
        (a11 * b07 - a10 * b09 - a12 * b06) * k,
        (a00 * b09 - a01 * b07 + a02 * b06) * k,
        (a31 * b01 - a30 * b03 - a32 * b00) * k,
        (a20 * b03 - a21 * b01 + a22 * b00) * k,
    ]
}

#[inline]
pub fn apply4(m: &Mat4, x: f64, y: f64, z: f64) -> [f64; 3] {
    [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]]
}

/// The rotation of a matrix without shear, as a quaternion (its columns normalised).
pub fn rotation_of(m: &Mat4) -> [f64; 4] {
    let or1 = |v: f64| if v == 0.0 || v.is_nan() { 1.0 } else { v };
    let sx = or1(js_hypot(&[m[0], m[1], m[2]]));
    let sy = or1(js_hypot(&[m[4], m[5], m[6]]));
    let sz = or1(js_hypot(&[m[8], m[9], m[10]]));
    let (r00, r10, r20) = (m[0] / sx, m[1] / sx, m[2] / sx);
    let (r01, r11, r21) = (m[4] / sy, m[5] / sy, m[6] / sy);
    let (r02, r12, r22) = (m[8] / sz, m[9] / sz, m[10] / sz);
    let t = r00 + r11 + r22;
    let q = if t > 0.0 {
        let s = 2.0 * (t + 1.0).sqrt();
        [(r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, s / 4.0]
    } else if r00 > r11 && r00 > r22 {
        let s = 2.0 * (1.0 + r00 - r11 - r22).sqrt();
        [s / 4.0, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s]
    } else if r11 > r22 {
        let s = 2.0 * (1.0 + r11 - r00 - r22).sqrt();
        [(r01 + r10) / s, s / 4.0, (r12 + r21) / s, (r02 - r20) / s]
    } else {
        let s = 2.0 * (1.0 + r22 - r00 - r11).sqrt();
        [(r02 + r20) / s, (r12 + r21) / s, s / 4.0, (r10 - r01) / s]
    };
    let l = or1(js_hypot(&q));
    q.map(|v| v / l)
}

fn bad(what: &str) -> SceneError {
    SceneError::validation(format!("model: {what}"))
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn nums<const N: usize>(v: Option<&Value>, default: [f64; N]) -> [f64; N] {
    let Some(a) = v.and_then(Value::as_array) else { return default };
    let mut out = default;
    for (k, x) in a.iter().take(N).enumerate() {
        out[k] = num(x).unwrap_or(f64::NAN);
    }
    out
}

/// An image's bytes decoded (PNG or JPEG, by its signature) to 8-bit RGBA.
pub fn decode_image(bytes: &[u8]) -> Result<RgbaImage, SceneError> {
    let png = bytes.starts_with(&[0x89, 0x50, 0x4e, 0x47]);
    let jpeg = bytes.starts_with(&[0xff, 0xd8]);
    if !png && !jpeg {
        return Err(SceneError::validation("image: PNG or JPEG expected"));
    }
    let im = image::load_from_memory(bytes).map_err(|e| SceneError::validation(format!("image: {e}")))?.to_rgba8();
    Ok(RgbaImage { width: im.width() as usize, height: im.height() as usize, data: im.into_raw() })
}

struct Accessor {
    values: Vec<f64>,
    size: usize,
    count: usize,
}

/// A `.glb` file parsed (its images decoded): nodes, meshes, materials, textures, skins, animations. `geometry` false: a file read for
/// its animations (no image decoded, no mesh).
pub fn parse_glb(bytes: &[u8], geometry: bool) -> Result<GltfModel, SceneError> {
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    if bytes.len() < 20 || u32_at(0) != 0x46546c67 || u32_at(4) != 2 {
        return Err(bad("binary glTF 2.0 (.glb) expected"));
    }
    let (mut json, mut bin): (Option<Value>, Option<&[u8]>) = (None, None);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let length = u32_at(at) as usize;
        let kind = u32_at(at + 4);
        let end = (at + 8 + length).min(bytes.len());
        let chunk = &bytes[at + 8..end];
        if kind == 0x4e4f534a {
            json = Some(serde_json::from_slice(chunk).map_err(|e| bad(&format!("JSON chunk: {e}")))?);
        } else if kind == 0x004e4942 {
            bin = Some(chunk);
        }
        at += 8 + length;
    }
    let json = json.ok_or_else(|| bad("JSON chunk missing"))?;
    let empty: Vec<Value> = Vec::new();
    let list = |k: &str| json.get(k).and_then(Value::as_array).unwrap_or(&empty);
    let view_of = |i: usize| -> Result<&[u8], SceneError> {
        let v = list("bufferViews").get(i).ok_or_else(|| bad("binary data missing (one buffer, in the .glb)"))?;
        if v.get("buffer").and_then(Value::as_u64).unwrap_or(0) != 0 {
            return Err(bad("binary data missing (one buffer, in the .glb)"));
        }
        let bin = bin.ok_or_else(|| bad("binary data missing (one buffer, in the .glb)"))?;
        let o = v.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let n = v.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
        bin.get(o..o + n).ok_or_else(|| bad("a buffer view out of its buffer"))
    };
    // An accessor's values (normalised integers scaled to 0..1 or -1..1), as doubles: each caller rounds them where the oracle's array
    // does (a Float32Array or an integer array).
    let accessor = |i: usize| -> Result<Accessor, SceneError> {
        let a = list("accessors").get(i).ok_or_else(|| bad(&format!("accessor {i} missing")))?;
        let size = match a.get("type").and_then(Value::as_str).unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => return Err(bad(&format!("accessor {i}: unknown type"))),
        };
        let count = a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
        let mut values = vec![0.0; count * size];
        let Some(bv) = a.get("bufferView").and_then(Value::as_u64).map(|b| b as usize) else {
            return Ok(Accessor { values, size, count });
        };
        let data = view_of(bv)?;
        let base = a.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let ct = a.get("componentType").and_then(Value::as_u64).unwrap_or(5126);
        let each = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            _ => 4,
        };
        let stride = list("bufferViews")[bv].get("byteStride").and_then(Value::as_u64).map_or(size * each, |s| s as usize);
        let norm = a.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        for k in 0..count {
            for c in 0..size {
                let o = base + k * stride + c * each;
                let b = data.get(o..o + each).ok_or_else(|| bad(&format!("accessor {i} out of its view")))?;
                let v = match ct {
                    5120 => {
                        let v = b[0] as i8 as f64;
                        if norm { (v / 127.0).max(-1.0) } else { v }
                    }
                    5121 => {
                        let v = b[0] as f64;
                        if norm { v / 255.0 } else { v }
                    }
                    5122 => {
                        let v = i16::from_le_bytes([b[0], b[1]]) as f64;
                        if norm { (v / 32767.0).max(-1.0) } else { v }
                    }
                    5123 => {
                        let v = u16::from_le_bytes([b[0], b[1]]) as f64;
                        if norm { v / 65535.0 } else { v }
                    }
                    5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
                    _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
                };
                values[k * size + c] = v;
            }
        }
        Ok(Accessor { values, size, count })
    };
    let floats = |a: &Accessor| -> Vec<f32> { a.values.iter().map(|&v| v as f32).collect() };
    let ints = |a: &Accessor| -> Vec<u32> { a.values.iter().map(|&v| v as u32).collect() };

    // Nodes and their matrices in the model's space.
    let jnodes = list("nodes");
    let mut nodes: Vec<GltfNode> = jnodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let (mut t, mut r, mut s) =
                (nums(n.get("translation"), [0.0; 3]), nums(n.get("rotation"), [0.0, 0.0, 0.0, 1.0]), nums(n.get("scale"), [1.0; 3]));
            if n.get("matrix").and_then(Value::as_array).is_some() {
                let m: Mat4 = nums(n.get("matrix"), [0.0; 16]);
                t = [m[12], m[13], m[14]];
                r = rotation_of(&m);
                s = [js_hypot(&[m[0], m[1], m[2]]), js_hypot(&[m[4], m[5], m[6]]), js_hypot(&[m[8], m[9], m[10]])];
            }
            let children = n
                .get("children")
                .and_then(Value::as_array)
                .map(|c| c.iter().filter_map(Value::as_u64).map(|c| c as usize).collect())
                .unwrap_or_default();
            let name = n.get("name").and_then(Value::as_str).map_or_else(|| format!("noeud-{i}"), str::to_string);
            GltfNode { name, parent: -1, children, t, r, s }
        })
        .collect();
    for i in 0..nodes.len() {
        for c in nodes[i].children.clone() {
            if let Some(n) = nodes.get_mut(c) {
                n.parent = i as i32;
            }
        }
    }
    let mut global: Vec<Option<Mat4>> = vec![None; nodes.len()];
    fn global_of(i: usize, nodes: &[GltfNode], global: &mut Vec<Option<Mat4>>) -> Mat4 {
        if let Some(m) = global[i] {
            return m;
        }
        let n = &nodes[i];
        let local = trs(&n.t, &n.r, &n.s);
        let m = if n.parent < 0 { local } else { mul4(&global_of(n.parent as usize, nodes, global), &local) };
        global[i] = Some(m);
        m
    }

    // Textures (images decoded), materials.
    let mut decoded: Vec<RgbaImage> = Vec::new();
    if geometry {
        for im in list("images") {
            let Some(bv) = im.get("bufferView").and_then(Value::as_u64) else {
                return Err(bad("external image not supported (images in the .glb)"));
            };
            decoded.push(decode_image(view_of(bv as usize)?)?);
        }
    }
    let textures: Vec<Option<RgbaImage>> = list("textures")
        .iter()
        .map(|t| t.get("source").and_then(Value::as_u64).and_then(|s| decoded.get(s as usize).cloned()))
        .collect();
    let materials: Vec<GltfMaterial> = list("materials")
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let pbr = m.get("pbrMetallicRoughness");
            let color = pbr
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|x| num(x).unwrap_or(f64::NAN)).collect())
                .unwrap_or_else(|| vec![1.0, 1.0, 1.0, 1.0]);
            let texture = pbr.and_then(|p| p.get("baseColorTexture")).and_then(|t| t.get("index")).and_then(Value::as_u64).map(|t| t as usize);
            let cutoff = match m.get("alphaMode").and_then(Value::as_str) {
                Some("MASK") => Some(m.get("alphaCutoff").and_then(Value::as_f64).unwrap_or(0.5)),
                Some("BLEND") => Some(0.5),
                _ => None,
            };
            let name = m.get("name").and_then(Value::as_str).map_or_else(|| format!("matiere-{i}"), str::to_string);
            GltfMaterial { name, color, texture, cutoff }
        })
        .collect();

    // Meshes: each triangle primitive of each node, in the model's space (skinned: its bind space).
    let mut meshes = Vec::new();
    if geometry {
        for (i, node) in jnodes.iter().enumerate() {
            let Some(mesh) = node.get("mesh").and_then(Value::as_u64) else { continue };
            let skin = node.get("skin").and_then(Value::as_u64).map(|s| s as usize);
            let m = if skin.is_none() { Some(global_of(i, &nodes, &mut global)) } else { None };
            let prims = list("meshes")
                .get(mesh as usize)
                .and_then(|m| m.get("primitives"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for p in &prims {
                if p.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                    continue;
                }
                let attr = |k: &str| p.get("attributes").and_then(|a| a.get(k)).and_then(Value::as_u64).map(|x| x as usize);
                let pos = accessor(attr("POSITION").ok_or_else(|| bad("a primitive without POSITION"))?)?;
                let mut positions = vec![0.0f32; pos.count * 3];
                for k in 0..pos.count {
                    let (x, y, z) = (pos.values[3 * k] as f32 as f64, pos.values[3 * k + 1] as f32 as f64, pos.values[3 * k + 2] as f32 as f64);
                    let v = match &m {
                        Some(m) => apply4(m, x, y, z),
                        None => [x, y, z],
                    };
                    positions[3 * k] = v[0] as f32;
                    positions[3 * k + 1] = v[1] as f32;
                    positions[3 * k + 2] = v[2] as f32;
                }
                let indices = match p.get("indices").and_then(Value::as_u64) {
                    Some(ix) => ints(&accessor(ix as usize)?),
                    None => (0..pos.count as u32).collect(),
                };
                let colors = match attr("COLOR_0") {
                    Some(ci) => {
                        let c = accessor(ci)?;
                        let mut out = vec![0.0f32; pos.count * 4];
                        for k in 0..pos.count {
                            for j in 0..4 {
                                out[4 * k + j] = if j < c.size { c.values.get(c.size * k + j).copied().unwrap_or(0.0) as f32 } else { 1.0 };
                            }
                        }
                        Some(out)
                    }
                    None => None,
                };
                meshes.push(GltfMesh {
                    positions,
                    indices,
                    uvs: attr("TEXCOORD_0").map(|u| accessor(u).map(|a| floats(&a))).transpose()?,
                    colors,
                    joints: attr("JOINTS_0").map(|j| accessor(j).map(|a| ints(&a).iter().map(|&v| v as u16).collect())).transpose()?,
                    weights: attr("WEIGHTS_0").map(|w| accessor(w).map(|a| floats(&a))).transpose()?,
                    material: p.get("material").and_then(Value::as_i64).unwrap_or(-1) as i32,
                    skin,
                });
            }
        }
    }
    let skins = list("skins")
        .iter()
        .map(|s| {
            let joints: Vec<usize> =
                s.get("joints").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|j| j as usize).collect()).unwrap_or_default();
            let ibm = s.get("inverseBindMatrices").and_then(Value::as_u64).map(|i| accessor(i as usize)).transpose()?;
            let inverse_bind = (0..joints.len())
                .map(|k| match &ibm {
                    Some(a) => {
                        let mut m = [0.0; 16];
                        for (c, v) in m.iter_mut().enumerate() {
                            *v = a.values.get(16 * k + c).copied().unwrap_or(0.0) as f32 as f64;
                        }
                        m
                    }
                    None => IDENTITY,
                })
                .collect();
            Ok(GltfSkin { joints, inverse_bind })
        })
        .collect::<Result<Vec<_>, SceneError>>()?;
    let clips = list("animations")
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let samplers = a.get("samplers").and_then(Value::as_array).unwrap_or(&empty);
            let mut channels = Vec::new();
            let mut duration = 0.0f64;
            for c in a.get("channels").and_then(Value::as_array).unwrap_or(&empty) {
                let target = c.get("target");
                let path = target.and_then(|t| t.get("path")).and_then(Value::as_str).and_then(TrackPath::parse);
                let (Some(node), Some(path)) = (target.and_then(|t| t.get("node")).and_then(Value::as_u64), path) else { continue };
                let Some(s) = c.get("sampler").and_then(Value::as_u64).and_then(|k| samplers.get(k as usize)) else { continue };
                let times = floats(&accessor(s.get("input").and_then(Value::as_u64).unwrap_or(0) as usize)?);
                let out = floats(&accessor(s.get("output").and_then(Value::as_u64).unwrap_or(0) as usize)?);
                let width = if path == TrackPath::Rotation { 4 } else { 3 };
                let interp = s.get("interpolation").and_then(Value::as_str).unwrap_or("LINEAR");
                let values = if interp == "CUBICSPLINE" {
                    (0..times.len() * width).map(|k| out.get((k / width) * 3 * width + width + (k % width)).copied().unwrap_or(0.0)).collect()
                } else {
                    out
                };
                duration = duration.max(times.last().map_or(0.0, |&t| t as f64));
                channels.push(GltfChannel { node: node as usize, path, times, values, step: interp == "STEP" });
            }
            let name = a.get("name").and_then(Value::as_str).map_or_else(|| format!("animation-{i}"), str::to_string);
            Ok(GltfClip { name, duration, channels })
        })
        .collect::<Result<Vec<_>, SceneError>>()?;
    let _ = &mut nodes;
    Ok(GltfModel { nodes, meshes, materials, textures, skins, clips })
}
