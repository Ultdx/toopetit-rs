//! FBX binary models (`models/fbx.ts`, Mixamo and others; versions 7.x), ported verbatim: read into the same model as glTF so that
//! voxelisation, the skeleton and the actors are the same. The tree of nodes (properties, arrays inflated on demand), the file's axes
//! and unit (GlobalSettings: converted to metres, Y up), models and their local transforms (translation, Euler rotation in its order,
//! pre- and post-rotations, pivots, offsets, scale), triangulated meshes (polygons as fans, texture coordinates, materials by polygon,
//! vertex colours read as linear, geometric transforms), one skin over every bone (clusters' weights, bind matrices), materials
//! (diffuse colour and texture, embedded PNG or JPEG images), animation stacks (curves sampled at their keys, bones' local transforms
//! decomposed). JavaScript's insertion order is kept wherever the oracle iterates a `Map` or an object; sines and cosines are V8's
//! (`tp_math::js_sin`, fdlibm's).

use std::cell::RefCell;
use std::io::Read;
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::gltf::{
    GltfChannel, GltfClip, GltfMaterial, GltfMesh, GltfModel, GltfNode, GltfSkin, IDENTITY, Mat4, RgbaImage, TrackPath, apply4, decode_image,
    invert4, js_hypot, mul4, rotation_of, trs,
};
use crate::error::SceneError;

#[derive(Clone, Debug)]
struct FbxArray {
    kind: u8,
    count: usize,
    start: usize,
    len: usize,
    compressed: bool,
}

#[derive(Clone, Debug)]
enum Prop {
    Num(f64),
    Bool(bool),
    Id(i64),
    Str(String),
    /// Raw bytes: their place in the file (its identity: a video's content, the same each time it is read).
    Raw(usize, usize),
    Array(FbxArray),
}

#[derive(Debug)]
struct FbxNode {
    name: String,
    props: Vec<Prop>,
    children: Vec<Rc<FbxNode>>,
}

fn bad(what: impl std::fmt::Display) -> SceneError {
    SceneError::validation(format!("FBX: {what}"))
}

/// The node tree of an FBX binary file (arrays left compressed).
fn read_tree(bytes: &[u8]) -> Result<Vec<Rc<FbxNode>>, SceneError> {
    const MAGIC: &[u8] = b"Kaydara FBX Binary  \0";
    if bytes.len() < 27 || &bytes[..21] != MAGIC {
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(64)]);
        if head.trim_start().starts_with(';') && head.contains("FBX") {
            return Err(bad("text format not supported (choose FBX Binary when exporting)"));
        }
        return Err(SceneError::validation("model: binary FBX expected"));
    }
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let version = u32_at(23);
    if version < 7000 {
        return Err(bad(format!("version {version} too old (7.0 or later)")));
    }
    let wide = version >= 7500;
    struct Cur<'a> {
        b: &'a [u8],
        at: usize,
        wide: bool,
    }
    impl Cur<'_> {
        fn take<const N: usize>(&mut self) -> Result<[u8; N], SceneError> {
            let s = self.b.get(self.at..self.at + N).ok_or_else(|| bad("truncated file"))?;
            self.at += N;
            Ok(s.try_into().unwrap())
        }
        fn u(&mut self) -> Result<usize, SceneError> {
            Ok(if self.wide { u64::from_le_bytes(self.take::<8>()?) as usize } else { u32::from_le_bytes(self.take::<4>()?) as usize })
        }
        fn node(&mut self) -> Result<Option<FbxNode>, SceneError> {
            let end = self.u()?;
            let count = self.u()?;
            self.u()?;
            let name_length = self.take::<1>()?[0] as usize;
            if end == 0 {
                return Ok(None);
            }
            let name = String::from_utf8_lossy(self.b.get(self.at..self.at + name_length).ok_or_else(|| bad("truncated file"))?).into_owned();
            self.at += name_length;
            let mut props = Vec::with_capacity(count);
            for _ in 0..count {
                let kind = self.take::<1>()?[0];
                props.push(match kind {
                    b'Y' => Prop::Num(i16::from_le_bytes(self.take::<2>()?) as f64),
                    b'C' => Prop::Bool(self.take::<1>()?[0] != 0),
                    b'I' => Prop::Num(i32::from_le_bytes(self.take::<4>()?) as f64),
                    b'F' => Prop::Num(f32::from_le_bytes(self.take::<4>()?) as f64),
                    b'D' => Prop::Num(f64::from_le_bytes(self.take::<8>()?)),
                    b'L' => Prop::Id(i64::from_le_bytes(self.take::<8>()?)),
                    b'S' | b'R' => {
                        let n = u32::from_le_bytes(self.take::<4>()?) as usize;
                        let start = self.at;
                        let data = self.b.get(start..start + n).ok_or_else(|| bad("truncated file"))?;
                        self.at += n;
                        if kind == b'S' { Prop::Str(String::from_utf8_lossy(data).into_owned()) } else { Prop::Raw(start, n) }
                    }
                    b'f' | b'd' | b'l' | b'i' | b'b' => {
                        let n = u32::from_le_bytes(self.take::<4>()?) as usize;
                        let encoding = u32::from_le_bytes(self.take::<4>()?);
                        let len = u32::from_le_bytes(self.take::<4>()?) as usize;
                        let start = self.at;
                        self.at += len;
                        Prop::Array(FbxArray { kind, count: n, start, len, compressed: encoding == 1 })
                    }
                    k => return Err(bad(format!("property of unknown type « {} »", k as char))),
                });
            }
            let mut children = Vec::new();
            while self.at < end {
                match self.node()? {
                    Some(c) => children.push(Rc::new(c)),
                    None => break,
                }
            }
            self.at = end;
            Ok(Some(FbxNode { name, props, children }))
        }
    }
    let mut c = Cur { b: bytes, at: 27, wide };
    let mut nodes = Vec::new();
    while c.at + 13 < bytes.len() {
        match c.node()? {
            Some(n) => nodes.push(Rc::new(n)),
            None => break,
        }
    }
    Ok(nodes)
}

/// An array's values (inflated once), as doubles: 64-bit integers as `Number` makes them, booleans as bytes.
struct Arrays<'a> {
    bytes: &'a [u8],
    cache: RefCell<FxHashMap<usize, Rc<Vec<f64>>>>,
}

impl Arrays<'_> {
    fn of(&self, a: &FbxArray) -> Result<Rc<Vec<f64>>, SceneError> {
        if let Some(v) = self.cache.borrow().get(&a.start) {
            return Ok(Rc::clone(v));
        }
        let src = self.bytes.get(a.start..a.start + a.len).ok_or_else(|| bad("truncated array"))?;
        let raw: Vec<u8> = if a.compressed {
            let mut out = Vec::new();
            flate2::read::ZlibDecoder::new(src).read_to_end(&mut out).map_err(|e| bad(format!("array: {e}")))?;
            out
        } else {
            src.to_vec()
        };
        let n = a.count;
        let get = |w: usize, k: usize| raw.get(k * w..k * w + w);
        let v: Vec<f64> = match a.kind {
            b'f' => (0..n).filter_map(|k| get(4, k).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)).collect(),
            b'd' => (0..n).filter_map(|k| get(8, k).map(|b| f64::from_le_bytes(b.try_into().unwrap()))).collect(),
            b'i' => (0..n).filter_map(|k| get(4, k).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f64)).collect(),
            b'l' => (0..n).filter_map(|k| get(8, k).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f64)).collect(),
            _ => (0..n).filter_map(|k| raw.get(k).map(|&b| b as f64)).collect(),
        };
        let v = Rc::new(v);
        self.cache.borrow_mut().insert(a.start, Rc::clone(&v));
        Ok(v)
    }
}

fn child<'a>(n: Option<&'a FbxNode>, name: &str) -> Option<&'a FbxNode> {
    n?.children.iter().find(|c| c.name == name).map(|c| c.as_ref())
}

/// `Number(v)`.
fn number(p: &Prop) -> f64 {
    match p {
        Prop::Num(v) => *v,
        Prop::Bool(b) => *b as u8 as f64,
        Prop::Id(i) => *i as f64,
        Prop::Str(s) => {
            let t = s.trim();
            if t.is_empty() { 0.0 } else { t.parse().unwrap_or(f64::NAN) }
        }
        _ => f64::NAN,
    }
}

/// `String(v)` (the strings, ids and numbers of a file's names and settings).
fn string(p: Option<&Prop>) -> String {
    match p {
        Some(Prop::Str(s)) => s.clone(),
        Some(Prop::Id(i)) => i.to_string(),
        Some(Prop::Num(v)) => {
            if v.fract() == 0.0 && v.abs() < 1e21 { format!("{}", *v as i64) } else { format!("{v}") }
        }
        Some(Prop::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}

fn id_of(p: Option<&Prop>) -> Option<i64> {
    match p? {
        Prop::Id(i) => Some(*i),
        Prop::Num(v) if v.fract() == 0.0 => Some(*v as i64),
        _ => None,
    }
}

const TICKS: f64 = 46186158000.0;
const DEG: f64 = std::f64::consts::PI / 180.0;
/// Euler orders of FBX (eEulerXYZ … eEulerZYX): the first letter turns first.
const ORDERS: [&str; 6] = ["XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX"];

fn translate(v: [f64; 3]) -> Mat4 {
    trs(&v, &[0.0, 0.0, 0.0, 1.0], &[1.0; 3])
}

fn euler(a: [f64; 3], order: f64) -> Mat4 {
    let mut m = IDENTITY;
    let o = if order >= 0.0 && order.fract() == 0.0 { ORDERS.get(order as usize).copied().unwrap_or("XYZ") } else { "XYZ" };
    for ch in o.bytes() {
        let i = (ch - b'X') as usize;
        let h = (a[i] * DEG) / 2.0;
        let mut q = [0.0, 0.0, 0.0, tp_math::js_cos(h)];
        q[i] = tp_math::js_sin(h);
        m = mul4(&trs(&[0.0; 3], &q, &[1.0; 3]), &m);
    }
    m
}

type Props = FxHashMap<String, Vec<Prop>>;

fn props70(n: Option<&FbxNode>) -> Props {
    let mut m = Props::default();
    if let Some(p) = child(n, "Properties70") {
        for c in &p.children {
            m.insert(string(c.props.first()), c.props.iter().skip(4).cloned().collect());
        }
    }
    m
}

fn vec3(p: &Props, name: &str, d: [f64; 3]) -> [f64; 3] {
    match p.get(name) {
        Some(v) if v.len() >= 3 => [number(&v[0]), number(&v[1]), number(&v[2])],
        _ => d,
    }
}

fn num(p: &Props, name: &str, d: f64) -> f64 {
    match p.get(name) {
        Some(v) if !v.is_empty() => number(&v[0]),
        _ => d,
    }
}

fn scaled(v: [f64; 3], k: f64) -> [f64; 3] {
    [v[0] * k, v[1] * k, v[2] * k]
}

/// A model's local matrix (FBX's: T · Roff · Rp · Rpre · R · Rpost⁻¹ · Rp⁻¹ · Soff · Sp · S · Sp⁻¹), lengths × k (metres).
fn local_matrix(p: &Props, t: [f64; 3], r: [f64; 3], s: [f64; 3], k: f64) -> Mat4 {
    let active = num(p, "RotationActive", 0.0) != 0.0;
    let order = if active { num(p, "RotationOrder", 0.0) } else { 0.0 };
    let rp = translate(scaled(vec3(p, "RotationPivot", [0.0; 3]), k));
    let sp = translate(scaled(vec3(p, "ScalingPivot", [0.0; 3]), k));
    let mut m = mul4(&translate(scaled(t, k)), &translate(scaled(vec3(p, "RotationOffset", [0.0; 3]), k)));
    m = mul4(&m, &rp);
    if active {
        m = mul4(&m, &euler(vec3(p, "PreRotation", [0.0; 3]), order));
    }
    m = mul4(&m, &euler(r, order));
    if active {
        m = mul4(&m, &invert4(&euler(vec3(p, "PostRotation", [0.0; 3]), order)));
    }
    m = mul4(&m, &invert4(&rp));
    m = mul4(&m, &translate(scaled(vec3(p, "ScalingOffset", [0.0; 3]), k)));
    mul4(&mul4(&mul4(&m, &sp), &trs(&[0.0; 3], &[0.0, 0.0, 0.0, 1.0], &s)), &invert4(&sp))
}

/// A matrix as translation, rotation, scale (a mirror on x).
fn decompose(m: &Mat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    let s = [
        js_hypot(&[m[0], m[1], m[2]]) * if det < 0.0 { -1.0 } else { 1.0 },
        js_hypot(&[m[4], m[5], m[6]]),
        js_hypot(&[m[8], m[9], m[10]]),
    ];
    let mut u = *m;
    if det < 0.0 {
        for v in u.iter_mut().take(3) {
            *v = -*v;
        }
    }
    ([m[12], m[13], m[14]], rotation_of(&u), s)
}

/// A file matrix (16 numbers, translation in 12…14) with its lengths × k.
fn file_matrix(a: &[f64], k: f64) -> Mat4 {
    let mut m = [0.0; 16];
    for (i, v) in a.iter().take(16).enumerate() {
        m[i] = *v;
    }
    for v in m.iter_mut().take(15).skip(12) {
        *v *= k;
    }
    m
}

/// An animation curve: key times (s), values, keys held to the next.
struct Curve {
    times: Vec<f64>,
    values: Vec<f64>,
    held: Vec<u8>,
}

fn curve_at(c: &Curve, t: f64) -> f64 {
    let (tt, n) = (&c.times, c.times.len());
    if t <= tt[0] {
        return c.values[0];
    }
    if t >= tt[n - 1] {
        return c.values[n - 1];
    }
    let (mut a, mut b) = (0usize, n - 1);
    while b - a > 1 {
        let m = (a + b) >> 1;
        if tt[m] <= t {
            a = m;
        } else {
            b = m;
        }
    }
    if c.held[a] != 0 { c.values[a] } else { c.values[a] + ((c.values[b] - c.values[a]) * (t - tt[a])) / (tt[b] - tt[a]) }
}

/// `name.split('\0')[0].replace(/^\w+::/, '')`.
fn bare_name(s: &str) -> String {
    let s = s.split('\0').next().unwrap_or("");
    if let Some(p) = s.find("::") {
        if p > 0 && s[..p].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
            return s[p + 2..].to_string();
        }
    }
    s.to_string()
}

/// `/diffuse|base.?colou?r|albedo|color_map/i`.
fn diffuse_like(prop: &str) -> bool {
    let l = prop.to_ascii_lowercase();
    if l.contains("diffuse") || l.contains("albedo") || l.contains("color_map") {
        return true;
    }
    let b = l.as_bytes();
    let colour_at = |i: usize| -> bool {
        let r = &b[i.min(b.len())..];
        r.starts_with(b"color") || r.starts_with(b"colour")
    };
    (0..b.len()).any(|i| b[i..].starts_with(b"base") && (colour_at(i + 4) || (i + 5 <= b.len() && colour_at(i + 5))))
}

/// `/^Transparen|Opacity/i`.
fn mask_like(prop: &str) -> bool {
    let l = prop.to_ascii_lowercase();
    l.starts_with("transparen") || l.contains("opacity")
}

/// An FBX binary file parsed into the model of glTF (its textures decoded): nodes under a root that turns the file's axes to Y up
/// (lengths in metres), one skin over its bones, meshes by material, clips (one per animation stack with curves). `geometry` false:
/// its nodes, skin and clips only.
pub fn parse_fbx(bytes: &[u8], geometry: bool) -> Result<GltfModel, SceneError> {
    let top = read_tree(bytes)?;
    let arrays = Arrays { bytes, cache: RefCell::new(FxHashMap::default()) };
    let section = |name: &str| top.iter().find(|n| n.name == name).map(|n| n.as_ref());
    let settings = props70(section("GlobalSettings"));
    let k = num(&settings, "UnitScaleFactor", 1.0) / 100.0;
    let (up, front, coord) = (num(&settings, "UpAxis", 1.0), num(&settings, "FrontAxis", 2.0), num(&settings, "CoordAxis", 0.0));
    let mut axes = [0.0f64; 16];
    // (the file's axes to ours: x its CoordAxis, y its UpAxis, z its FrontAxis, each with its sign)
    axes[(4.0 * coord) as usize] = num(&settings, "CoordAxisSign", 1.0);
    axes[(4.0 * up + 1.0) as usize] = num(&settings, "UpAxisSign", 1.0);
    axes[(4.0 * front + 2.0) as usize] = num(&settings, "FrontAxisSign", 1.0);
    axes[15] = 1.0;
    let objects: Vec<Rc<FbxNode>> = section("Objects").map(|o| o.children.clone()).unwrap_or_default();
    let mut by_id: FxHashMap<i64, Rc<FbxNode>> = FxHashMap::default();
    for o in &objects {
        if let Some(id) = id_of(o.props.first()) {
            by_id.insert(id, Rc::clone(o));
        }
    }
    // (connections: child → its parents, parent → its children, with the property of an OP link)
    let (mut ups, mut downs): (FxHashMap<i64, Vec<(i64, String)>>, FxHashMap<i64, Vec<(i64, String)>>) = Default::default();
    if let Some(conn) = section("Connections") {
        for c in &conn.children {
            if c.name != "C" {
                continue;
            }
            let (Some(a), Some(b)) = (id_of(c.props.get(1)), id_of(c.props.get(2))) else { continue };
            let prop = string(c.props.get(3));
            ups.entry(a).or_default().push((b, prop.clone()));
            downs.entry(b).or_default().push((a, prop));
        }
    }
    let id_of_node = |o: &FbxNode| id_of(o.props.first()).unwrap_or(i64::MIN);
    let name_of = |o: &FbxNode| bare_name(&string(o.props.get(1)));
    let class_of = |o: &FbxNode| string(o.props.get(2));
    let below = |o: &FbxNode, kind: &str| -> Vec<Rc<FbxNode>> {
        downs
            .get(&id_of_node(o))
            .map(|l| l.iter().filter_map(|(c, _)| by_id.get(c)).filter(|x| x.name == kind).cloned().collect())
            .unwrap_or_default()
    };
    let above = |o: &FbxNode, kind: &str| -> Vec<Rc<FbxNode>> {
        ups.get(&id_of_node(o))
            .map(|l| l.iter().filter_map(|(p, _)| by_id.get(p)).filter(|x| x.name == kind).cloned().collect())
            .unwrap_or_default()
    };
    let array = |n: Option<&FbxNode>, name: &str| -> Result<Option<Rc<Vec<f64>>>, SceneError> {
        match child(n, name).and_then(|c| c.props.first()) {
            Some(Prop::Array(a)) => arrays.of(a).map(Some),
            _ => Ok(None),
        }
    };
    // Models: nodes after the root (index 0), their local transforms at rest.
    let models: Vec<Rc<FbxNode>> = objects.iter().filter(|o| o.name == "Model").cloned().collect();
    let index: FxHashMap<i64, usize> = models.iter().enumerate().map(|(i, m)| (id_of_node(m), i + 1)).collect();
    let root = decompose(&axes);
    let mirror = root.2[0] < 0.0;
    let mut nodes: Vec<GltfNode> = vec![GltfNode { name: "fbx".into(), parent: -1, children: Vec::new(), t: [0.0; 3], r: root.1, s: root.2 }];
    let pm: Vec<Props> = models.iter().map(|m| props70(Some(m))).collect();
    let local: Vec<Mat4> = (0..models.len())
        .map(|i| {
            let p = &pm[i];
            local_matrix(p, vec3(p, "Lcl Translation", [0.0; 3]), vec3(p, "Lcl Rotation", [0.0; 3]), vec3(p, "Lcl Scaling", [1.0; 3]), k)
        })
        .collect();
    for (i, m) in models.iter().enumerate() {
        let d = decompose(&local[i]);
        let parent = above(m, "Model").first().map_or(0, |p| index[&id_of_node(p)]);
        nodes.push(GltfNode { name: name_of(m), parent: parent as i32, children: Vec::new(), t: d.0, r: d.1, s: d.2 });
    }
    for i in 1..nodes.len() {
        let p = nodes[i].parent as usize;
        nodes[p].children.push(i);
    }
    // (a model's matrix in the file's axes, in metres; times `axes`: ours)
    let mut file_global: Vec<Option<Mat4>> = vec![None; nodes.len()];
    fn global_of(n: usize, nodes: &[GltfNode], local: &[Mat4], memo: &mut Vec<Option<Mat4>>) -> Mat4 {
        if let Some(m) = memo[n] {
            return m;
        }
        let p = nodes[n].parent;
        let m = if p > 0 { mul4(&global_of(p as usize, nodes, local, memo), &local[n - 1]) } else { local[n - 1] };
        memo[n] = Some(m);
        m
    }
    let geometric = |p: &Props| -> Mat4 {
        mul4(
            &mul4(&translate(scaled(vec3(p, "GeometricTranslation", [0.0; 3]), k)), &euler(vec3(p, "GeometricRotation", [0.0; 3]), 0.0)),
            &trs(&[0.0; 3], &[0.0, 0.0, 0.0, 1.0], &vec3(p, "GeometricScaling", [1.0; 3])),
        )
    };
    // Bones: limb nodes, models a cluster links, and the models between two of them.
    let clusters: Vec<Rc<FbxNode>> = objects.iter().filter(|o| o.name == "Deformer" && class_of(o) == "Cluster").cloned().collect();
    let mut link_of: FxHashMap<i64, usize> = FxHashMap::default();
    let mut is_bone: Vec<usize> = Vec::new();
    let mut bone_set: FxHashSet<usize> = FxHashSet::default();
    let add_bone = |b: usize, list: &mut Vec<usize>, set: &mut FxHashSet<usize>| {
        if set.insert(b) {
            list.push(b);
        }
    };
    for c in &clusters {
        if let Some(m) = below(c, "Model").first() {
            let n = index[&id_of_node(m)];
            link_of.insert(id_of_node(c), n);
            add_bone(n, &mut is_bone, &mut bone_set);
        }
    }
    for (i, m) in models.iter().enumerate() {
        if class_of(m) == "LimbNode" {
            add_bone(i + 1, &mut is_bone, &mut bone_set);
        }
    }
    for b in is_bone.clone() {
        let mut chain = Vec::new();
        let mut p = nodes[b].parent;
        while p > 0 && !bone_set.contains(&(p as usize)) {
            chain.push(p as usize);
            p = nodes[p as usize].parent;
        }
        if p > 0 {
            for c in chain {
                add_bone(c, &mut is_bone, &mut bone_set);
            }
        }
    }
    let mut joints: Vec<usize> = is_bone.clone();
    joints.sort_unstable();
    let joint_of: FxHashMap<usize, usize> = joints.iter().enumerate().map(|(j, &n)| (n, j)).collect();
    let mut bind: FxHashMap<usize, Mat4> = FxHashMap::default();
    // (each bone's matrix at bind time: a cluster's TransformLink, else the bind pose's, else its rest)
    for pose in objects.iter().filter(|o| o.name == "Pose") {
        for pn in pose.children.iter().filter(|c| c.name == "PoseNode") {
            let n = id_of(child(Some(pn), "Node").and_then(|c| c.props.first())).and_then(|id| index.get(&id).copied());
            let m = array(Some(pn), "Matrix")?;
            if let (Some(n), Some(m)) = (n, m) {
                bind.entry(n).or_insert_with(|| file_matrix(&m, k));
            }
        }
    }
    for c in &clusters {
        let n = link_of.get(&id_of_node(c)).copied();
        if let (Some(n), Some(m)) = (n, array(Some(c), "TransformLink")?) {
            bind.insert(n, file_matrix(&m, k));
        }
    }
    let skin = GltfSkin {
        joints: joints.clone(),
        inverse_bind: joints
            .iter()
            .map(|&n| {
                let b = match bind.get(&n) {
                    Some(m) => *m,
                    None => global_of(n, &nodes, &local, &mut file_global),
                };
                invert4(&mul4(&axes, &b))
            })
            .collect(),
    };
    // Materials (their diffuse texture: an embedded PNG or JPEG; a video without content takes the one of the same file).
    let material_list: Vec<Rc<FbxNode>> = objects.iter().filter(|o| o.name == "Material").cloned().collect();
    let material_index: FxHashMap<i64, usize> = material_list.iter().enumerate().map(|(i, m)| (id_of_node(m), i)).collect();
    let videos: Vec<Rc<FbxNode>> = objects.iter().filter(|o| o.name == "Video").cloned().collect();
    let file_name = |o: &FbxNode| -> String {
        let f = child(Some(o), "RelativeFilename").or_else(|| child(Some(o), "Filename")).map(|c| string(c.props.first())).unwrap_or_default();
        f.rsplit(['\\', '/']).next().unwrap_or("").to_lowercase()
    };
    let content_of = |v: &FbxNode| -> Option<(usize, usize)> {
        match child(Some(v), "Content").and_then(|c| c.props.first()) {
            Some(Prop::Raw(s, n)) if *n > 0 => Some((*s, *n)),
            _ => None,
        }
    };
    let mut images: Vec<(usize, usize)> = Vec::new();
    let mut materials: Vec<GltfMaterial> = Vec::new();
    if geometry {
        for m in &material_list {
            let empty = Vec::new();
            let links = downs.get(&id_of_node(m)).unwrap_or(&empty);
            let texture_of = |test: &dyn Fn(&str) -> bool| -> Option<Rc<FbxNode>> {
                links.iter().filter_map(|(c, prop)| if test(prop) { by_id.get(c).cloned() } else { None }).find(|o| o.name == "Texture")
            };
            let diffuse = texture_of(&|p| p == "DiffuseColor").or_else(|| texture_of(&diffuse_like));
            let masked = texture_of(&mask_like).is_some();
            let mut texture: Option<usize> = None;
            if let Some(diffuse) = &diffuse {
                let video = below(diffuse, "Video").into_iter().next();
                let data = video.as_ref().and_then(|v| {
                    content_of(v).or_else(|| videos.iter().find_map(|x| if file_name(x) == file_name(v) { content_of(x) } else { None }))
                });
                let Some(data) = data else {
                    let named = video.as_ref().map_or_else(|| name_of(diffuse), |v| file_name(v));
                    return Err(bad(format!("the texture {named} is not embedded in the file (export with embedded media)")));
                };
                texture = Some(match images.iter().position(|x| *x == data) {
                    Some(i) => i,
                    None => {
                        images.push(data);
                        images.len() - 1
                    }
                });
            }
            let d = vec3(&props70(Some(m)), "DiffuseColor", [1.0; 3]);
            materials.push(GltfMaterial {
                name: name_of(m),
                color: if texture.is_none() { vec![d[0], d[1], d[2], 1.0] } else { vec![1.0; 4] },
                texture,
                cutoff: masked.then_some(0.5),
            });
        }
    }
    let textures: Vec<Option<RgbaImage>> =
        images.iter().map(|&(s, n)| decode_image(&bytes[s..s + n]).map(Some)).collect::<Result<_, _>>()?;
    // (a diffuse texture with transparent texels cuts its material at half opacity)
    for m in &mut materials {
        if let (Some(t), None) = (m.texture.and_then(|t| textures.get(t)).and_then(Option::as_ref), m.cutoff) {
            if t.data.iter().skip(3).step_by(4).any(|&a| a < 128) {
                m.cutoff = Some(0.5);
            }
        }
    }
    // Meshes: each mesh model's geometry triangulated (polygons as fans), split by material, its vertices per polygon corner.
    let mut meshes: Vec<GltfMesh> = Vec::new();
    for (i, m) in models.iter().enumerate() {
        if !geometry || class_of(m) != "Mesh" {
            continue;
        }
        let Some(g) = below(m, "Geometry").into_iter().next() else { continue };
        let (Some(verts), Some(polys)) = (array(Some(&g), "Vertices")?, array(Some(&g), "PolygonVertexIndex")?) else { continue };
        let n = i + 1;
        let count = verts.len() / 3;
        // (skinned: by its clusters, at bind time; else rigid, with its nearest bone above it if any)
        let skin_def = below(&g, "Deformer").into_iter().find(|d| class_of(d) == "Skin");
        let own: Vec<Rc<FbxNode>> = skin_def.map(|s| below(&s, "Deformer").into_iter().filter(|d| class_of(d) == "Cluster").collect()).unwrap_or_default();
        let mut jj = vec![0u16; count * 4];
        let mut ww = vec![0.0f32; count * 4];
        let place: Mat4;
        let mut skinned = false;
        if !own.is_empty() {
            let (t, l) = (array(Some(&own[0]), "Transform")?, array(Some(&own[0]), "TransformLink")?);
            let at_bind = match (t, l) {
                (Some(t), Some(l)) => mul4(&file_matrix(&l, k), &file_matrix(&t, k)),
                _ => global_of(n, &nodes, &local, &mut file_global),
            };
            place = mul4(&mul4(&axes, &at_bind), &geometric(&pm[i]));
            skinned = true;
            for c in &own {
                let j = link_of.get(&id_of_node(c)).and_then(|n| joint_of.get(n)).copied();
                let (ids, ws) = (array(Some(c), "Indexes")?, array(Some(c), "Weights")?);
                let (Some(j), Some(ids), Some(ws)) = (j, ids, ws) else { continue };
                for q in 0..ids.len() {
                    let (v, w) = (ids[q], ws.get(q).copied().unwrap_or(f64::NAN));
                    if v < 0.0 || v >= count as f64 || !(w > 0.0) {
                        continue;
                    }
                    let v = v as usize;
                    // (the four strongest weights of a vertex)
                    let mut slot = 0;
                    for s in 1..4 {
                        if ww[4 * v + s] < ww[4 * v + slot] {
                            slot = s;
                        }
                    }
                    if w > ww[4 * v + slot] as f64 {
                        ww[4 * v + slot] = w as f32;
                        jj[4 * v + slot] = j as u16;
                    }
                }
            }
            for v in 0..count {
                let sum = ww[4 * v] as f64 + ww[4 * v + 1] as f64 + ww[4 * v + 2] as f64 + ww[4 * v + 3] as f64;
                if sum > 0.0 {
                    for s in 0..4 {
                        ww[4 * v + s] = (ww[4 * v + s] as f64 / sum) as f32;
                    }
                }
            }
        } else {
            place = mul4(&mul4(&axes, &global_of(n, &nodes, &local, &mut file_global)), &geometric(&pm[i]));
            let mut rigid: i64 = -1;
            let mut p = nodes[n].parent;
            while p > 0 && rigid < 0 {
                rigid = joint_of.get(&(p as usize)).map_or(-1, |&j| j as i64);
                p = nodes[p as usize].parent;
            }
            if rigid >= 0 {
                skinned = true;
                for v in 0..count {
                    jj[4 * v] = rigid as u16;
                    ww[4 * v] = 1.0;
                }
            }
        }
        let mut points = vec![0.0f32; verts.len()];
        for v in 0..count {
            let p = apply4(&place, verts[3 * v] * k, verts[3 * v + 1] * k, verts[3 * v + 2] * k);
            points[3 * v] = p[0] as f32;
            points[3 * v + 1] = p[1] as f32;
            points[3 * v + 2] = p[2] as f32;
        }
        // Layers: texture coordinates (the current set, else the first), materials by polygon.
        let uv_set = pm[i].get("currentUVSet").and_then(|v| v.first()).map(|p| string(Some(p))).unwrap_or_default();
        let uv_layers: Vec<&FbxNode> = g.children.iter().filter(|c| c.name == "LayerElementUV").map(|c| c.as_ref()).collect();
        let named = |l: &FbxNode| child(Some(l), "Name").map_or_else(|| "undefined".to_string(), |c| string(c.props.first()));
        let uv_layer = uv_layers.iter().copied().find(|l| named(l) == uv_set).or_else(|| uv_layers.first().copied());
        let mat_layer = g.children.iter().find(|c| c.name == "LayerElementMaterial").map(|c| c.as_ref());
        let col_layer = g.children.iter().find(|c| c.name == "LayerElementColor").map(|c| c.as_ref());
        let mapping = |l: Option<&FbxNode>| child(l, "MappingInformationType").map(|c| string(c.props.first())).unwrap_or_default();
        let (uv, uv_index, mat_ids, col, col_index) = (
            array(uv_layer, "UV")?,
            array(uv_layer, "UVIndex")?,
            array(mat_layer, "Materials")?,
            array(col_layer, "Colors")?,
            array(col_layer, "ColorIndex")?,
        );
        let by_corner = |l: Option<&FbxNode>| !["ByVertice", "ByVertex", "ByControlPoint"].contains(&mapping(l).as_str());
        let direct = |l: Option<&FbxNode>| child(l, "ReferenceInformationType").map_or_else(|| "Direct".to_string(), |c| string(c.props.first())) == "Direct";
        let (uv_by_corner, uv_direct, col_by_corner, col_direct) = (by_corner(uv_layer), direct(uv_layer), by_corner(col_layer), direct(col_layer));
        let all_same = mapping(mat_layer) == "AllSame";
        let mine: Vec<Option<usize>> = below(m, "Material").iter().map(|x| material_index.get(&id_of_node(x)).copied()).collect();
        // (corners of each triangle, grouped by material, in the order the materials first come)
        let mut by_material: Vec<(f64, Vec<usize>)> = Vec::new();
        let (mut start, mut poly) = (0usize, 0usize);
        for c in 0..polys.len() {
            if polys[c] >= 0.0 {
                continue;
            }
            let slot = mat_ids.as_ref().map_or(0.0, |ids| ids.get(if all_same { 0 } else { poly }).copied().unwrap_or(0.0));
            let at = match by_material.iter().position(|(s, _)| *s == slot) {
                Some(at) => at,
                None => {
                    by_material.push((slot, Vec::new()));
                    by_material.len() - 1
                }
            };
            for q in start + 1..c {
                by_material[at].1.extend_from_slice(&[start, q, q + 1]);
            }
            start = c + 1;
            poly += 1;
        }
        for (slot, corners) in &by_material {
            let nv = corners.len();
            let mut positions = vec![0.0f32; nv * 3];
            let mut uvs = uv.as_ref().map(|_| vec![0.0f32; nv * 2]);
            let mut colors = col.as_ref().map(|_| vec![0.0f32; nv * 4]);
            let mut jv = skinned.then(|| vec![0u16; nv * 4]);
            let mut wv = skinned.then(|| vec![0.0f32; nv * 4]);
            let mut indices: Vec<u32> = (0..nv as u32).collect();
            let idx_at = |arr: &Option<Rc<Vec<f64>>>, direct: bool, at: usize| -> Option<usize> {
                if direct || arr.is_none() {
                    Some(at)
                } else {
                    let v = arr.as_ref()?.get(at).copied()?;
                    (v >= 0.0 && v.fract() == 0.0).then_some(v as usize)
                }
            };
            for (q, &corner) in corners.iter().enumerate() {
                let raw = polys[corner] as i64 as i32;
                let point = if raw < 0 { !raw } else { raw } as usize;
                positions[3 * q..3 * q + 3].copy_from_slice(&points[3 * point..3 * point + 3]);
                if let (Some(uvs), Some(uv)) = (uvs.as_mut(), uv.as_ref()) {
                    let at = if uv_by_corner { corner } else { point };
                    let (u0, u1) = match idx_at(&uv_index, uv_direct, at) {
                        Some(u) => (uv.get(2 * u).copied().unwrap_or(f64::NAN), uv.get(2 * u + 1).copied().unwrap_or(f64::NAN)),
                        None => (f64::NAN, f64::NAN),
                    };
                    uvs[2 * q] = u0 as f32;
                    uvs[2 * q + 1] = (1.0 - u1) as f32;
                }
                if let (Some(colors), Some(col)) = (colors.as_mut(), col.as_ref()) {
                    // (vertex colours read as linear RGBA, as glTF's)
                    let at = if col_by_corner { corner } else { point };
                    match idx_at(&col_index, col_direct, at) {
                        Some(c) => {
                            for a in 0..4 {
                                colors[4 * q + a] = col.get(4 * c + a).copied().unwrap_or(f64::NAN) as f32;
                            }
                        }
                        None => colors[4 * q..4 * q + 4].fill(f32::NAN),
                    }
                }
                if let (Some(jv), Some(wv)) = (jv.as_mut(), wv.as_mut()) {
                    jv[4 * q..4 * q + 4].copy_from_slice(&jj[4 * point..4 * point + 4]);
                    wv[4 * q..4 * q + 4].copy_from_slice(&ww[4 * point..4 * point + 4]);
                }
            }
            // (a mirrored file turns its faces round: the inside is found by their orientation)
            if mirror {
                for q in (0..nv).step_by(3) {
                    indices[q + 1] = (q + 2) as u32;
                    indices[q + 2] = (q + 1) as u32;
                }
            }
            let material = if *slot >= 0.0 && slot.fract() == 0.0 { mine.get(*slot as usize).copied().flatten() } else { None };
            meshes.push(GltfMesh {
                positions,
                indices,
                uvs,
                colors,
                joints: jv,
                weights: wv,
                material: material.map_or(-1, |m| m as i32),
                skin: skinned.then_some(0),
            });
        }
    }
    // Clips: each stack's first layer, its curves sampled at their keys, each animated bone's local transform decomposed.
    struct Entry {
        defaults: [f64; 3],
        curves: [Option<Curve>; 3],
    }
    let mut clips: Vec<GltfClip> = Vec::new();
    for stack in objects.iter().filter(|o| o.name == "AnimationStack") {
        let sp = props70(Some(stack));
        let (start, stop) = (num(&sp, "LocalStart", 0.0) / TICKS, num(&sp, "LocalStop", 0.0) / TICKS);
        let Some(layer) = below(stack, "AnimationLayer").into_iter().next() else { continue };
        // (per model, its curve nodes by property and their three curves, in the order they come)
        let mut animated: Vec<(usize, Vec<(String, Entry)>)> = Vec::new();
        let mut last = start;
        for cn in below(&layer, "AnimationCurveNode") {
            let target = ups
                .get(&id_of_node(&cn))
                .and_then(|l| l.iter().find(|(p, prop)| by_id.get(p).is_some_and(|x| x.name == "Model") && prop.starts_with("Lcl ")));
            let Some((tid, tprop)) = target else { continue };
            let Some(&n) = index.get(tid) else { continue };
            let cp = props70(Some(&cn));
            let mut curves: [Option<Curve>; 3] = [None, None, None];
            for (c, prop) in downs.get(&id_of_node(&cn)).cloned().unwrap_or_default() {
                let Some(axis) = ["d|X", "d|Y", "d|Z"].iter().position(|x| *x == prop) else { continue };
                let Some(node) = by_id.get(&c) else { continue };
                if node.name != "AnimationCurve" {
                    continue;
                }
                let (kt, kv, flags, refs) =
                    (array(Some(node), "KeyTime")?, array(Some(node), "KeyValueFloat")?, array(Some(node), "KeyAttrFlags")?, array(Some(node), "KeyAttrRefCount")?);
                let (Some(kt), Some(kv)) = (kt, kv) else { continue };
                if kt.is_empty() {
                    continue;
                }
                let times: Vec<f64> = kt.iter().map(|v| v / TICKS).collect();
                let mut held = vec![0u8; times.len()];
                if let (Some(flags), Some(refs)) = (flags, refs) {
                    let mut key = 0;
                    for a in 0..flags.len() {
                        let n = refs.get(a).copied().unwrap_or(0.0);
                        let mut r = 0.0;
                        while r < n && key < held.len() {
                            held[key] = ((flags[a] as i64 as i32) & 2 != 0) as u8;
                            key += 1;
                            r += 1.0;
                        }
                    }
                }
                last = last.max(times[times.len() - 1]);
                curves[axis] = Some(Curve { times, values: kv.to_vec(), held });
            }
            if curves.iter().all(Option::is_none) {
                continue;
            }
            let entry = Entry { defaults: [num(&cp, "d|X", 0.0), num(&cp, "d|Y", 0.0), num(&cp, "d|Z", 0.0)], curves };
            let at = match animated.iter().position(|(m, _)| *m == n) {
                Some(at) => at,
                None => {
                    animated.push((n, Vec::new()));
                    animated.len() - 1
                }
            };
            let props = &mut animated[at].1;
            match props.iter().position(|(p, _)| p == tprop) {
                Some(i) => props[i].1 = entry,
                None => props.push((tprop.clone(), entry)),
            }
        }
        if animated.is_empty() {
            continue;
        }
        let duration = 1e-6f64.max((if stop > start { stop } else { last }) - start);
        let mut channels: Vec<GltfChannel> = Vec::new();
        for (n, e) in &animated {
            let p = &pm[n - 1];
            let get = |name: &str| e.iter().find(|(x, _)| x == name).map(|(_, v)| v);
            let all: Vec<&Curve> = e.iter().flat_map(|(_, x)| x.curves.iter().flatten()).collect();
            let held = all.iter().all(|c| c.held.iter().all(|&h| h != 0));
            let mut keys: Vec<f64> = Vec::new();
            {
                let mut seen: FxHashSet<u64> = FxHashSet::default();
                for c in &all {
                    for &t in &c.times {
                        if seen.insert(t.to_bits()) {
                            keys.push(t);
                        }
                    }
                }
            }
            keys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let at = |prop: &str, d: [f64; 3], t: f64| -> [f64; 3] {
                match get(prop) {
                    Some(x) => [0, 1, 2].map(|a| x.curves[a].as_ref().map_or(x.defaults[a], |c| curve_at(c, t))),
                    None => d,
                }
            };
            let (t0, r0, s0) = (vec3(p, "Lcl Translation", [0.0; 3]), vec3(p, "Lcl Rotation", [0.0; 3]), vec3(p, "Lcl Scaling", [1.0; 3]));
            let pivot = vec3(p, "RotationPivot", [0.0; 3]).iter().any(|v| *v != 0.0 && !v.is_nan())
                || vec3(p, "RotationOffset", [0.0; 3]).iter().any(|v| *v != 0.0 && !v.is_nan());
            let mut paths: Vec<TrackPath> = Vec::new();
            if get("Lcl Translation").is_some() || (pivot && get("Lcl Rotation").is_some()) {
                paths.push(TrackPath::Translation);
            }
            if get("Lcl Rotation").is_some() {
                paths.push(TrackPath::Rotation);
            }
            if get("Lcl Scaling").is_some() {
                paths.push(TrackPath::Scale);
            }
            let times: Vec<f32> = keys.iter().map(|t| 0f64.max(t - start) as f32).collect();
            let mut out: Vec<Vec<f32>> = paths.iter().map(|p| vec![0.0f32; keys.len() * if *p == TrackPath::Rotation { 4 } else { 3 }]).collect();
            let mut prev: Option<[f64; 4]> = None;
            for (i, &t) in keys.iter().enumerate() {
                let (dt, mut dr, ds) = decompose(&local_matrix(p, at("Lcl Translation", t0, t), at("Lcl Rotation", r0, t), at("Lcl Scaling", s0, t), k));
                // (quaternions kept on one side from key to key)
                if let Some(pr) = prev {
                    if dr[0] * pr[0] + dr[1] * pr[1] + dr[2] * pr[2] + dr[3] * pr[3] < 0.0 {
                        dr = dr.map(|v| -v);
                    }
                }
                prev = Some(dr);
                for (j, path) in paths.iter().enumerate() {
                    match path {
                        TrackPath::Translation => out[j][i * 3..i * 3 + 3].copy_from_slice(&dt.map(|v| v as f32)),
                        TrackPath::Rotation => out[j][i * 4..i * 4 + 4].copy_from_slice(&dr.map(|v| v as f32)),
                        TrackPath::Scale => out[j][i * 3..i * 3 + 3].copy_from_slice(&ds.map(|v| v as f32)),
                    }
                }
            }
            for (j, path) in paths.iter().enumerate() {
                channels.push(GltfChannel { node: *n, path: *path, times: times.clone(), values: std::mem::take(&mut out[j]), step: held });
            }
        }
        clips.push(GltfClip { name: name_of(stack), duration, channels });
    }
    let skins = if joints.is_empty() { Vec::new() } else { vec![skin] };
    Ok(GltfModel { nodes, meshes, materials, textures, skins, clips })
}
