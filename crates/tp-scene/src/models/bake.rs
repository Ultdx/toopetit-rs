//! A model baked off line (`scripts/bake-model.mjs`, phases 37.3 and 38): a `.fbx` or `.glb` voxelised once into a `voxel-model/1` file,
//! gzipped, that a scene reads instead of its model (`models: [{ id, baked: "models/x.vox.json.gz" }]`). Its parts by bone, its skeleton
//! and the clips chosen (from its file or others, their walk taken off), its named anchors (a hat, a weapon's grip), its colour groups (the
//! palette's entries a game recolours together: by the parts they lie in, or by a mask over its texture), its clips made lighter. The
//! tool (`tools/tp-bake`) reads and writes the files; everything here takes bytes and gives bytes (no file system: Invariant of the core
//! crates). The oracle's flags, the same meaning: `--id`, `--out`, `--clips`, `--scale`, `--cell`, `--colors`, `--min-cells`, `--matter`,
//! `--interior`, `--anchors`, `--groups`, `--mask`, `--compress`. The port's own: `--skin` (the mesh's weights kept, `skin.rs`), `--round` (its
//! corners rounded), `--joints=overlap` (`joints.rs`), `--cloth=JSON` (a scene's `cloth` list, `cloth.rs`). `--setup` is a game's setup as data (`tp_voxel::Setup`, JSON: its matters,
//! looks and paints in their order), the palette the matters are checked against (the oracle's is the game's setup module).

use std::io::Write;

use rustc_hash::FxHashMap;
use serde_json::{Map, Value, json};
use tp_math::js_cos;

use super::gltf::{decode_image, js_hypot};
use super::voxelize::VoxelMask;
use super::skin::{SkinData, SkinOption};
use super::{InteriorSpec, JointsMode, ModelData, SceneClipSpec, SceneModelSpec, f32_base64, f32s, model_data, read_baked, to_fixed};
use crate::error::SceneError;

/// A bake's arguments, as the oracle's script reads them from its command line.
#[derive(Debug, Clone, Default)]
pub struct BakeArgs {
    /// The model's file (its folder: where its clips' files, its mask and, by default, its output are).
    pub file: String,
    pub id: String,
    /// The output (`--out`), `<id>.vox.json.gz` beside the model by default.
    pub out: Option<String>,
    pub spec: SceneModelSpec,
    /// `--anchors=name:part:x,y,z;…` (metres in the part, from its corner).
    pub anchors: Vec<(String, String, Vec<f64>)>,
    /// `--groups=name:part,part;name:*` (`None`: every colour no other group took).
    pub groups: Vec<(String, Option<Vec<String>>)>,
    /// `--mask=image.png:group=#rrggbb,…`: its image's file and its groups' names and colours.
    pub mask: Option<(String, Vec<(String, [u8; 3])>)>,
    /// `--compress=degrees,mm`.
    pub compress: Option<(f64, f64)>,
}

/// `Number(s)` of JavaScript, for the flags' numbers: blank is 0, what does not parse is NaN.
fn js_number(s: &str) -> f64 {
    let t = s.trim();
    if t.is_empty() {
        return 0.0;
    }
    match t {
        "Infinity" | "+Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        _ if t.chars().any(|c| c.is_ascii_alphabetic() && !matches!(c, 'e' | 'E')) => f64::NAN,
        _ => t.parse().unwrap_or(f64::NAN),
    }
}

/// The value of `--name=` (the first such argument), or `None`.
fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let head = format!("--{name}=");
    args.iter().find(|a| a.starts_with(&head)).map(|a| &a[head.len()..])
}

fn usage() -> SceneError {
    SceneError::validation(
        "usage: tp-bake <model.fbx|.glb> --id=name [--out=…] [--clips=name=file[:inPlace],…] [--anchors=name:part:x,y,z;…] \
         [--groups=name:parts;…] [--mask=image.png:group=#rrggbb,…] [--compress=degrees,mm] [--skin] [--round=0..1] [--joints=overlap] [--cloth=JSON]",
    )
}

/// The arguments of a bake read from its command line (the oracle's: the first argument not a flag is the model's file); its matters
/// checked against `palette` (the built-in one, or a game's: `--setup`, read by the tool).
pub fn parse_bake_args(args: &[String], palette: &tp_voxel::Palette) -> Result<BakeArgs, SceneError> {
    let file = args.iter().find(|a| !a.starts_with("--")).cloned().ok_or_else(usage)?;
    let id = flag(args, "id").unwrap_or_default().to_string();
    let b = id.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) || !b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-') {
        return Err(SceneError::validation("--id: a model's id (lower case letters, digits, -)"));
    }
    let clips: Vec<SceneClipSpec> = flag(args, "clips")
        .unwrap_or_default()
        .split(',')
        .filter(|c| !c.is_empty())
        .map(|c| {
            // (`c.split('=')`, `rest.split(':')`: the first two pieces of each)
            let mut kv = c.split('=');
            let name = kv.next().unwrap_or_default().to_string();
            let rest = kv.next().unwrap_or_default();
            let mut uo = rest.split(':');
            let url = uo.next().unwrap_or_default();
            let opt = uo.next();
            SceneClipSpec {
                name,
                url: (!url.is_empty()).then(|| url.to_string()),
                take: None,
                in_place: (opt == Some("inPlace")).then_some(true),
            }
        })
        .collect();
    let base = file.rsplit(['/', '\\']).next().unwrap_or(&file).to_string();
    let interior = flag(args, "interior").map(|inner| {
        let mut p = inner.split(':');
        let color = p.next().unwrap_or_default().split(',').map(js_number).collect();
        let matter = p.next().filter(|m| !m.is_empty()).map(str::to_string);
        let skin = p.next().filter(|s| !s.is_empty()).map(js_number);
        InteriorSpec { color: Some(color), matter, skin }
    });
    let mut spec = SceneModelSpec {
        id: id.clone(),
        url: Some(base),
        scale: Some(js_number(flag(args, "scale").unwrap_or("1"))),
        cell: Some(js_number(flag(args, "cell").unwrap_or("0.01"))),
        colors: Some(js_number(flag(args, "colors").unwrap_or("16"))),
        min_cells: Some(js_number(flag(args, "min-cells").unwrap_or("64"))),
        matter: Some(flag(args, "matter").unwrap_or("plastic").to_string()),
        clips: (!clips.is_empty()).then_some(clips),
        interior,
        ..Default::default()
    };
    let round = flag(args, "round").map(js_number).filter(|r| r.is_finite());
    if args.iter().any(|a| a == "--skin") || round.is_some() {
        spec.skin = Some(SkinOption::With(SkinData { round, ..SkinData::plain() }));
    }
    spec.joints = match flag(args, "joints") {
        None => None,
        Some("overlap") => Some(JointsMode::Overlap),
        Some("cut") => Some(JointsMode::Cut),
        Some(j) => return Err(SceneError::validation(format!("--joints: cut or overlap expected ({j})"))),
    };
    if let Some(c) = flag(args, "cloth") {
        spec.cloth = Some(serde_json::from_str(c).map_err(|e| SceneError::validation(format!("--cloth: {e}")))?);
    }
    // (its matters known: the built-in ones and the game's setup's)
    for m in [spec.matter.as_deref(), spec.interior.as_ref().and_then(|i| i.matter.as_deref())].into_iter().flatten() {
        if palette.material_index(m).is_err() {
            return Err(SceneError::validation(format!("unknown matter {m}: a game's matter is defined by its setup module (--setup=…)")));
        }
    }
    let anchors = flag(args, "anchors")
        .unwrap_or_default()
        .split(';')
        .filter(|a| !a.is_empty())
        .map(|a| {
            let mut p = a.split(':');
            let name = p.next().unwrap_or_default().to_string();
            let part = p.next().unwrap_or_default().to_string();
            let at = p.next().unwrap_or("0,0,0").split(',').map(js_number).collect();
            (name, part, at)
        })
        .collect();
    let groups = flag(args, "groups")
        .unwrap_or_default()
        .split(';')
        .filter(|g| !g.is_empty())
        .map(|g| {
            let mut p = g.split(':');
            let name = p.next().unwrap_or_default().to_string();
            let parts = p.next().ok_or_else(|| SceneError::validation(format!("--groups: {name}: its parts (or *) expected")))?;
            Ok((name, (parts != "*").then(|| parts.split(',').map(str::to_string).collect())))
        })
        .collect::<Result<Vec<_>, SceneError>>()?;
    let mask = match flag(args, "mask") {
        Some(m) => {
            let mut p = m.split(':');
            let image = p.next().unwrap_or_default().to_string();
            let list = p.next().unwrap_or_default();
            let mut pairs = Vec::new();
            for x in list.split(',').filter(|x| !x.is_empty()) {
                let mut kv = x.split('=');
                let (n, c) = (kv.next().unwrap_or_default(), kv.next().unwrap_or_default());
                let hex = |i: usize| u8::from_str_radix(&c[i..i + 2], 16).ok();
                let ok = !n.is_empty() && c.len() == 7 && c.starts_with('#') && c[1..].bytes().all(|b| b.is_ascii_hexdigit());
                match (ok, ok.then(|| (hex(1), hex(3), hex(5)))) {
                    (true, Some((Some(r), Some(g), Some(b)))) => pairs.push((n.to_string(), [r, g, b])),
                    _ => return Err(SceneError::validation("--mask=image.png:group=#rrggbb,… expected")),
                }
            }
            if pairs.is_empty() {
                return Err(SceneError::validation("--mask=image.png:group=#rrggbb,… expected"));
            }
            Some((image, pairs))
        }
        None => None,
    };
    let compress = flag(args, "compress").map(|c| {
        let mut p = c.split(',').map(js_number);
        let deg = p.next().unwrap_or(f64::NAN);
        let mm = p.next().unwrap_or(f64::NAN);
        (if deg.is_finite() { deg } else { 0.5 }, if mm.is_finite() { mm } else { 1.0 })
    });
    spec.id = id.clone();
    Ok(BakeArgs { file, id, out: flag(args, "out").map(str::to_string), spec, anchors, groups, mask, compress })
}

/// The number of keys of a model's clips before and after `compress_clips`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipKeys {
    pub before: usize,
    pub after: usize,
}

/// A model's clips made lighter (`compressClips`): on each track, the keys its neighbours' interpolation gives within `degrees` (a
/// rotation, as the poser interpolates: normalised linear) or `millimetres` (a translation, in the model's metres before its scale)
/// dropped, a track whose every key is its first kept as that one key.
pub fn compress_clips(d: &mut ModelData, degrees: f64, millimetres: f64) -> ClipKeys {
    let (mut before, mut after) = (0, 0);
    let cos_half = js_cos(degrees * std::f64::consts::PI / 360.0);
    let scale = if d.scale == 0.0 || d.scale.is_nan() { 1.0 } else { d.scale };
    let reach = (millimetres / 1000.0) / scale;
    let Some(s) = d.skeleton.as_mut() else { return ClipKeys { before, after } };
    for c in &mut s.clips {
        for t in &mut c.tracks {
            let tt: Vec<f64> = f32s(&t.times).into_iter().map(f64::from).collect();
            let vv: Vec<f64> = f32s(&t.values).into_iter().map(f64::from).collect();
            let n = tt.len();
            let w = if t.path == "rotation" { 4 } else { 3 };
            before += n;
            if n <= 2 || t.step {
                after += n;
                continue;
            }
            let near = |i: usize, j: usize, k: usize| -> bool {
                let f = (tt[k] - tt[i]) / 1e-9f64.max(tt[j] - tt[i]);
                if w == 4 {
                    let dt = vv[4 * i] * vv[4 * j] + vv[4 * i + 1] * vv[4 * j + 1] + vv[4 * i + 2] * vv[4 * j + 2] + vv[4 * i + 3] * vv[4 * j + 3];
                    let sg = if dt < 0.0 { -1.0 } else { 1.0 };
                    let q: [f64; 4] = [0, 1, 2, 3].map(|a| vv[4 * i + a] + (sg * vv[4 * j + a] - vv[4 * i + a]) * f);
                    let l = js_hypot(&q);
                    let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
                    let dot = ((q[0] * vv[4 * k] + q[1] * vv[4 * k + 1] + q[2] * vv[4 * k + 2] + q[3] * vv[4 * k + 3]) / l).abs();
                    return dot >= cos_half;
                }
                let mut e = 0.0;
                for a in 0..3 {
                    let x = vv[3 * i + a] + (vv[3 * j + a] - vv[3 * i + a]) * f - vv[3 * k + a];
                    e += x * x;
                }
                e.sqrt() <= reach
            };
            // (greedy: from each kept key, the farthest key whose span the interpolation holds)
            let mut keep = vec![0usize];
            let mut i = 0;
            while i < n - 1 {
                let mut j = i + 1;
                while j + 1 < n && (i + 1..=j).all(|k| near(i, j + 1, k)) {
                    j += 1;
                }
                keep.push(j);
                i = j;
            }
            // (constant: one key)
            let flat = keep.len() == 2
                && near(0, n - 1, n - 1)
                && (1..n).all(|k| (0..w).all(|a| (vv[w * k + a] - vv[a]).abs() < if w == 4 { 1.0 - cos_half } else { reach }));
            let kept = if flat { vec![0] } else { keep };
            let nt: Vec<f32> = kept.iter().map(|&k| tt[k] as f32).collect();
            let nv: Vec<f32> = kept.iter().flat_map(|&k| (0..w).map(move |a| (k, a))).map(|(k, a)| vv[k * w + a] as f32).collect();
            t.times = f32_base64(&nt);
            t.values = f32_base64(&nv);
            after += kept.len();
        }
    }
    ClipKeys { before, after }
}

/// A bake's result: the `voxel-model/1` file's JSON, its bytes (gzipped, as the oracle writes it), what the oracle's script prints.
#[derive(Debug)]
pub struct Baked {
    pub json: Value,
    pub bytes: Vec<u8>,
    pub summary: Value,
}

/// A model baked (`bake-model.mjs`): `read` gives a file of the model's folder by its name (the model's own, its clips', its mask);
/// `now` the time in milliseconds (the stats' `ms`: the tool's clock, a test's constant).
pub fn bake(a: &BakeArgs, read: &mut dyn FnMut(&str) -> Result<Vec<u8>, SceneError>, now: &dyn Fn() -> f64) -> Result<Baked, SceneError> {
    let t0 = now();
    let mut spec = a.spec.clone();
    if let Some((file, pairs)) = &a.mask {
        let image = decode_image(&read(file)?)?;
        spec.mask = Some(VoxelMask { width: image.width, height: image.height, data: image.data, labels: pairs.iter().map(|p| p.1).collect() });
    }
    let url = spec.url.clone().unwrap_or_default();
    let mut model = model_data(&read(&url)?, &spec, read)?;
    // (asked of the scene that reads it: its joints as they are cut, its skin's shares by bone)
    // (what would not be read as cloth is told now, not at the game's start)
    for c in spec.cloth.iter().flatten() {
        super::cloth::check(&model, c)?;
    }
    model.cloth = spec.cloth.clone();
    model.joints = spec.joints.filter(|j| *j != JointsMode::Cut);
    if let (Some(SkinOption::With(s)), Some(SkinOption::With(m))) = (&spec.skin, &mut model.skin) {
        m.round = s.round;
    }
    // Its anchors: a part by name, a point in metres in it (its cells written).
    let mut anchors = Map::new();
    for (name, part, at) in &a.anchors {
        if !model.parts.iter().any(|p| &p.name == part) {
            let names: Vec<&str> = model.parts.iter().map(|p| p.name.as_str()).collect();
            return Err(SceneError::validation(format!("--anchors: unknown part {part} ({})", names.join(", "))));
        }
        if at.len() != 3 || !at.iter().all(|v| v.is_finite()) {
            return Err(SceneError::validation(format!("--anchors: {name}, a point x,y,z in metres")));
        }
        anchors.insert(name.clone(), json!({ "part": part, "at": at.iter().map(|v| js_json(v / model.cell)).collect::<Vec<Value>>() }));
    }
    if !anchors.is_empty() {
        model.anchors = Some(Value::Object(anchors.clone()));
    }
    // (its clips lighter)
    let keys = a.compress.map(|(deg, mm)| compress_clips(&mut model, deg, mm));
    // Its colour groups: the mask's (the entries its labels gave them), then each colour given to the group whose parts hold most of its
    // cells, then `*` every colour no other group took.
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    let mask_names: Vec<&str> = a.mask.as_ref().map_or(Vec::new(), |m| m.1.iter().map(|p| p.0.as_str()).collect());
    if let (false, Some(labels)) = (mask_names.is_empty(), model.labels.as_ref()) {
        for (li, name) in mask_names.iter().enumerate() {
            let list = model.palette.iter().enumerate().filter(|(k, _)| labels.get(*k) == Some(&(li as i32))).map(|(_, e)| e.clone()).collect();
            set_group(&mut groups, name, list);
        }
    }
    model.labels = None;
    if !a.groups.is_empty() {
        let mut count: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); model.palette.len()];
        for pi in 0..model.parts.len() {
            for cells in model.bricks(Some(pi)).values() {
                for &c in cells.iter() {
                    if c != 0 {
                        if let Some(m) = count.get_mut(c as usize - 1) {
                            *m.entry(pi).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        let mut taken: Vec<bool> = vec![false; model.palette.len()];
        for (name, parts) in a.groups.iter().filter(|g| g.1.is_some()) {
            let parts = parts.as_ref().unwrap();
            let mut list = Vec::new();
            for (k, e) in model.palette.iter().enumerate() {
                let (mut mine, mut all) = (0u64, 0u64);
                for (&pi, &n) in &count[k] {
                    all += n;
                    if parts.iter().any(|p| *p == model.parts[pi].name) {
                        mine += n;
                    }
                }
                // (`mine > all / 2 && !taken.has(e) && taken.add(e)`: the entries' ids are their indices')
                if all > 0 && 2 * mine > all && !taken[k] {
                    taken[k] = true;
                    list.push(e.clone());
                }
            }
            set_group(&mut groups, name, list);
        }
        for (name, _) in a.groups.iter().filter(|g| g.1.is_none()) {
            let list = model.palette.iter().enumerate().filter(|(k, _)| !taken[*k]).map(|(_, e)| e.clone()).collect();
            set_group(&mut groups, name, list);
        }
    }
    let ms = now() - t0;
    if let Value::Object(st) = &mut model.stats {
        st.insert("ms".into(), js_json(to_fixed(ms, 1)));
    }
    let mut file = Map::new();
    file.insert("format".into(), json!("voxel-model/1"));
    file.insert("model".into(), serde_json::to_value(&model).map_err(|e| SceneError::validation(format!("model {}: {e}", a.id)))?);
    file.insert("matter".into(), json!(spec.matter.clone().unwrap_or_else(|| "plastic".into())));
    if let Some(m) = spec.interior.as_ref().and_then(|i| i.matter.clone()) {
        file.insert("interiorMatter".into(), json!(m));
    }
    if !a.groups.is_empty() || !mask_names.is_empty() {
        file.insert("groups".into(), Value::Object(groups.iter().map(|(k, v)| (k.clone(), json!(v))).collect()));
    }
    let json = Value::Object(file);
    let text = serde_json::to_vec(&json).map_err(|e| SceneError::validation(format!("model {}: {e}", a.id)))?;
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(&text).map_err(|e| SceneError::validation(format!("model {}: gzip: {e}", a.id)))?;
    let bytes = gz.finish().map_err(|e| SceneError::validation(format!("model {}: gzip: {e}", a.id)))?;
    // (read back as a scene reads it)
    read_baked(&bytes, &a.id)?;
    let clips: Vec<String> = model.skeleton.as_ref().map_or(Vec::new(), |s| s.clips.iter().map(|c| c.name.clone()).collect());
    let mut summary = json!({
        "kb": to_fixed(bytes.len() as f64 / 1024.0, 1),
        "parts": model.parts.len(),
        "cells": model.stats.get("cells").cloned().unwrap_or(Value::Null),
        "colors": model.palette.len(),
        "clips": clips,
        "anchors": anchors.keys().cloned().collect::<Vec<String>>(),
        "groups": groups.iter().map(|(k, v)| (k.clone(), json!(v.len()))).collect::<Map<String, Value>>(),
        "ms": ms.round(),
    });
    if let Some(k) = keys {
        summary["keys"] = json!({ "before": k.before, "after": k.after });
    }
    Ok(Baked { json, bytes, summary })
}

/// A group set as a JavaScript object's key is (`groups[name] = …`): a name given again keeps its place, its value the last.
fn set_group(groups: &mut Vec<(String, Vec<String>)>, name: &str, list: Vec<String>) {
    match groups.iter_mut().find(|g| g.0 == name) {
        Some(g) => g.1 = list,
        None => groups.push((name.to_string(), list)),
    }
}

/// A number as `JSON.stringify` writes it: a whole number without its `.0` (the oracle's `18`, not `18.0`), so that a value read back
/// (an anchor's point: kept as JSON) is the oracle's.
fn js_json(v: f64) -> Value {
    // (`-0` too: JavaScript writes it 0)
    if v.fract() == 0.0 && v.abs() < 9_007_199_254_740_992.0 { json!(v as i64) } else { json!(v) }
}
