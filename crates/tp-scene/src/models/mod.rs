//! Models from files (`engine/models/model.ts`, phases 24, 30, 37, 38): a model's data (`ModelData`: its voxels cut in parts by
//! bone, its palette of colours, its skeleton and clips) read from a baked `voxel-model/1` file, written into a scene as the oracle's
//! `resolveModels` does (its colours as palette entries, an object `model: id` made of the whole model, each actor's parts made
//! KINEMATIC objects `<actor>/<part>`), and the `model` generator that makes their voxels.
//!
//! The data is the oracle's JSON as it stands: a part's bricks are the oracle's brick runs (`encodeBrick`) in base64, a clip's tracks
//! its `Float32Array`s in base64. A model from a `.glb` or `.fbx` (its `url`) is not voxelised here yet: its objects and actors are
//! left out of the scene, which builds without them.

use std::io::Read;
use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, VoxelGenerator, decode_brick_rle};

use crate::asset::AssetSource;
use crate::error::SceneError;
use crate::format::{ScenePaintEntry, ScenePaletteItem, SceneDescription, SceneLookSpec, SceneObject};

/// A part of a model (`ModelPart`): a bone's cells, in their own box `lo..lo + dims` of the model's cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPartData {
    pub name: String,
    pub bone: i32,
    pub parent: i32,
    pub lo: [i32; 3],
    pub dims: [i32; 3],
    pub count: u64,
    /// `[brick key, cells' runs in base64]`: cells are the model's colour indices (1…), entries of `palette`.
    pub bricks: Vec<(u32, String)>,
}

/// A bone of a model's skeleton (`skeleton.ts:Bone`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoneData {
    pub name: String,
    /// Its parent bone, -1 for a root (whose node's ancestors outside the skin give the skeleton's `base`).
    pub parent: i32,
    pub t: [f64; 3],
    pub r: [f64; 4],
    pub s: [f64; 3],
    pub inverse_bind: Vec<f64>,
}

/// A track of a clip as stored: its keys' times and values, `Float32Array`s in base64.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackData {
    pub bone: i32,
    pub path: String,
    pub step: bool,
    pub times: String,
    pub values: String,
}

/// A clip of a model as stored (`pace`: the root's walk taken off by `inPlace`, m/s at the model's scale).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipData {
    pub name: String,
    pub duration: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace: Option<f64>,
    pub tracks: Vec<TrackData>,
}

/// A model's skeleton as stored: its bones, the matrix of its roots' parents (column-major), its clips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonJson {
    pub bones: Vec<BoneData>,
    pub base: Vec<f64>,
    pub clips: Vec<ClipData>,
}

/// A model's data (`model.ts:ModelData`), as the oracle writes it into a scene and a baked file.
#[derive(Debug, Serialize, Deserialize)]
pub struct ModelData {
    pub cell: f64,
    pub scale: f64,
    pub origin: [f64; 3],
    pub dims: [i32; 3],
    /// The palette entry of each colour (index k: cells of value k + 1).
    pub palette: Vec<String>,
    /// Each colour, linear RGB.
    pub colors: Vec<[f64; 3]>,
    /// The interior's colour index + 1 (its entry last, on the interior's matter), absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interior: Option<usize>,
    pub parts: Vec<ModelPartData>,
    pub skeleton: Option<SkeletonJson>,
    /// Each palette entry's group in the mask the model was baked with (-1: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<i32>>,
    #[serde(default)]
    pub stats: Value,
    /// Named points of its parts (a hat, a weapon's grip), in the part's cells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchors: Option<Value>,
    /// Its parts' bricks decoded (by part; the whole model last), made at their first read.
    #[serde(skip)]
    decoded: OnceLock<Vec<OnceLock<FxHashMap<u32, Box<[u8; BRICK_CELLS]>>>>>,
}

impl PartialEq for ModelData {
    fn eq(&self, o: &Self) -> bool {
        self.cell == o.cell
            && self.scale == o.scale
            && self.origin == o.origin
            && self.dims == o.dims
            && self.palette == o.palette
            && self.colors == o.colors
            && self.interior == o.interior
            && self.parts == o.parts
            && self.skeleton == o.skeleton
            && self.labels == o.labels
            && self.anchors == o.anchors
    }
}

impl ModelData {
    /// The bricks of a part (or of the whole model: `None`, every part's cells at their place in the model's box), decoded once,
    /// keyed in its own box.
    pub fn bricks(&self, part: Option<usize>) -> &FxHashMap<u32, Box<[u8; BRICK_CELLS]>> {
        let all = self.decoded.get_or_init(|| (0..=self.parts.len()).map(|_| OnceLock::new()).collect());
        let k = part.unwrap_or(self.parts.len());
        all[k].get_or_init(|| match part {
            Some(p) => self.parts[p]
                .bricks
                .iter()
                .map(|(key, runs)| {
                    let mut cells = Box::new([0u8; BRICK_CELLS]);
                    decode_brick_rle(&base64(runs), &mut cells);
                    (*key, cells)
                })
                .collect(),
            None => {
                let mut m: FxHashMap<u32, Box<[u8; BRICK_CELLS]>> = FxHashMap::default();
                for (p, part) in self.parts.iter().enumerate() {
                    for (&key, cells) in self.bricks(Some(p)) {
                        let (bx, by, bz) =
                            ((key & 1023) as i32 * 16 + part.lo[0], ((key >> 10) & 1023) as i32 * 16 + part.lo[1], (key >> 20) as i32 * 16 + part.lo[2]);
                        for (i, &c) in cells.iter().enumerate() {
                            if c == 0 {
                                continue;
                            }
                            let (x, y, z) = (bx + (i & 15) as i32, by + ((i >> 4) & 15) as i32, bz + (i >> 8) as i32);
                            let b = m.entry(brick_key(x >> 4, y >> 4, z >> 4)).or_insert_with(|| Box::new([0; BRICK_CELLS]));
                            b[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize] = c;
                        }
                    }
                }
                m
            }
        })
    }

    /// A cell of a part as drawn (its colour's index + 1, 0: empty), in the part's cells (`modelCell`).
    pub fn cell_of(&self, part: usize, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        self.bricks(Some(part))
            .get(&brick_key(x >> 4, y >> 4, z >> 4))
            .map_or(0, |b| b[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize])
    }

    /// The dims of a part (or of the whole model).
    pub fn part_dims(&self, part: Option<usize>) -> [i32; 3] {
        part.map_or(self.dims, |p| self.parts[p].dims)
    }
}

#[inline]
fn brick_key(bx: i32, by: i32, bz: i32) -> u32 {
    (bx as u32 & 1023) | ((by as u32 & 1023) << 10) | ((bz as u32 & 1023) << 20)
}

/// A `Float32Array` of a track, from its base64.
pub fn f32s(text: &str) -> Vec<f32> {
    base64(text).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Standard base64 (`btoa`/`atob`), its padding and anything outside its alphabet ignored.
pub fn base64(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

/// A model baked off line (`scripts/bake-model.mjs`, `voxel-model/1`): its data, its colour groups, the matters it was baked with.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BakedModel {
    pub format: String,
    pub model: ModelData,
    #[serde(default)]
    pub groups: Option<Value>,
    #[serde(default)]
    pub matter: Option<String>,
    #[serde(default)]
    pub interior_matter: Option<String>,
}

/// A baked model's bytes read (gunzipped when they are).
pub fn read_baked(bytes: &[u8], at: &str) -> Result<BakedModel, SceneError> {
    let text = if bytes.len() > 1 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut s = Vec::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_end(&mut s)
            .map_err(|e| SceneError::validation(format!("model {at}: gzip: {e}")))?;
        s
    } else {
        bytes.to_vec()
    };
    let d: BakedModel = serde_json::from_slice(&text)
        .map_err(|e| SceneError::validation(format!("model {at}: voxel-model/1 file expected ({e})")))?;
    if d.format != "voxel-model/1" || d.model.parts.is_empty() {
        return Err(SceneError::validation(format!("model {at}: voxel-model/1 file expected")));
    }
    Ok(d)
}

/// The voxels of a part of a model (or the whole of it): its colours mapped to their palette entries; classified by bricks (absent:
/// empty, present: unknown), filled by copying (`modelGenerator`).
pub struct ModelGenerator {
    data: Arc<ModelData>,
    part: Option<usize>,
    map: [u8; 256],
}

impl ModelGenerator {
    /// `entry`: a palette entry's index by its id.
    pub fn new(
        data: Arc<ModelData>,
        part: Option<usize>,
        mut entry: impl FnMut(&str) -> Result<u8, SceneError>,
    ) -> Result<Self, SceneError> {
        if part.is_some_and(|p| p >= data.parts.len()) {
            return Err(SceneError::validation(format!("model generator: no part {}", part.unwrap())));
        }
        let mut map = [0u8; 256];
        for (k, id) in data.palette.iter().enumerate().take(255) {
            map[k + 1] = entry(id)?;
        }
        Ok(Self { data, part, map })
    }

    pub fn dims(&self) -> [i32; 3] {
        self.data.part_dims(self.part)
    }
}

impl VoxelGenerator for ModelGenerator {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        self.data
            .bricks(self.part)
            .get(&brick_key(x >> 4, y >> 4, z >> 4))
            .map_or(0, |b| self.map[b[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize] as usize])
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let bricks = self.data.bricks(self.part);
        for z in lo.z.max(0) >> 4..=(hi.z - 1) >> 4 {
            for y in lo.y.max(0) >> 4..=(hi.y - 1) >> 4 {
                for x in lo.x.max(0) >> 4..=(hi.x - 1) >> 4 {
                    if bricks.contains_key(&brick_key(x, y, z)) {
                        return -1;
                    }
                }
            }
        }
        0
    }

    fn fill(&self, lo: IVec3, hi: IVec3, cells: &mut [u8; BRICK_CELLS]) -> u32 {
        let Some(b) = self.data.bricks(self.part).get(&brick_key(lo.x >> 4, lo.y >> 4, lo.z >> 4)) else { return 0 };
        let mut n = 0;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let i = ((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize;
                    let v = self.map[b[i] as usize];
                    if v != 0 {
                        cells[i] = v;
                        n += 1;
                    }
                }
            }
        }
        n
    }
}

/// A scene's model (`SceneModel`).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SceneModelSpec {
    id: String,
    #[serde(default)]
    baked: Option<String>,
    #[serde(default)]
    matter: Option<String>,
    #[serde(default)]
    interior: Option<InteriorSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct InteriorSpec {
    #[serde(default)]
    matter: Option<String>,
}

fn valid_model_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty() && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// `BAKED_URL`: a `.json` or `.json.gz` path beside the scene, never `..`.
fn valid_baked_path(p: &str) -> bool {
    let b = p.as_bytes();
    let lower = p.to_ascii_lowercase();
    !b.is_empty()
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || b"/ _.-".contains(c))
        && (lower.ends_with(".json") || lower.ends_with(".json.gz"))
        && !p.contains("..")
}

/// A scene's models read (`source`: its files) and written into it (`resolveModels`): their data (`model_data`), their colours as
/// entries of its palette (on their matter, plastic by default), an object `model: id` made the whole model, each actor's parts made
/// KINEMATIC objects `<actor>/<part>`. Models from a `.glb` or `.fbx` are not voxelised here yet: their objects and actors are left
/// out. Done once: a description already resolved is kept.
pub fn resolve_models(desc: &mut SceneDescription, source: &dyn AssetSource) -> Result<(), SceneError> {
    let Some(models) = desc.models.as_ref() else { return Ok(()) };
    if models.len() > 32 {
        return Err(SceneError::validation("scene: models is a list of 32 at most"));
    }
    let specs: Vec<SceneModelSpec> = models
        .iter()
        .map(|m| serde_json::from_value(m.clone()).map_err(|e| SceneError::validation(format!("model: {e}"))))
        .collect::<Result<_, _>>()?;
    let mut entries: Vec<ScenePaletteItem> = desc.palette.take().unwrap_or_default();
    let mut unread: Vec<String> = Vec::new();
    for spec in &specs {
        if !valid_model_id(&spec.id) || desc.model_data.contains_key(&spec.id) {
            return Err(SceneError::validation(format!("model: invalid or repeated id ({})", spec.id)));
        }
        let (data, matter, interior_matter) = match &spec.baked {
            Some(path) => {
                if !valid_baked_path(path) {
                    return Err(SceneError::validation(format!("model {}: invalid .json or .json.gz path ({path})", spec.id)));
                }
                let baked = read_baked(&source.read_bytes(path)?, &spec.id)?;
                // (its matters, the baked file's unless the scene's model says its own)
                let matter = spec.matter.clone().or(baked.matter);
                let interior = spec.interior.as_ref().and_then(|i| i.matter.clone()).or(baked.interior_matter);
                (baked.model, matter, interior)
            }
            None => {
                // (a .glb or .fbx: not voxelised here yet)
                unread.push(spec.id.clone());
                continue;
            }
        };
        let interior_matter = interior_matter.or_else(|| spec.interior.as_ref().and_then(|i| i.matter.clone()));
        for (k, id) in data.palette.iter().enumerate() {
            let known = entries.iter().any(|e| matches!(e, ScenePaletteItem::Inline(x) if &x.id == id) || matches!(e, ScenePaletteItem::Ref(x) if x == id));
            if known {
                continue;
            }
            let on = if Some(k + 1) == data.interior { interior_matter.clone() } else { None }.or(matter.clone()).unwrap_or_else(|| "plastic".into());
            let color = data.colors.get(k).copied().unwrap_or([0.5; 3]);
            entries.push(ScenePaletteItem::Inline(ScenePaintEntry {
                id: id.clone(),
                matter: on,
                look: SceneLookSpec::Inline(tp_voxel::LookDraft { color, ..Default::default() }),
            }));
        }
        desc.model_data.insert(spec.id.clone(), Arc::new(data));
    }
    desc.palette = (!entries.is_empty()).then_some(entries);

    // (an object of a model not read is left out, and so are an actor's of it: the rest of the scene builds)
    let mut objects = std::mem::take(&mut desc.objects);
    objects.retain(|o| o.model.as_ref().is_none_or(|m| !unread.contains(m)));
    for o in &mut objects {
        let Some(model) = o.model.clone() else { continue };
        let data = desc
            .model_data
            .get(&model)
            .ok_or_else(|| SceneError::validation(format!("object {}: unknown model {model}", o.id)))?;
        let mut params = Map::new();
        params.insert("model".into(), Value::String(model));
        o.generator = Some(crate::format::GeneratorSpec { kind: "model".into(), params });
        o.dims = Some(data.dims);
        if o.material.is_none() {
            o.material = data.palette.first().cloned();
        }
    }
    if let Some(actors) = desc.actors.as_mut() {
        actors.retain(|a| a.get("model").and_then(Value::as_str).is_none_or(|m| !unread.iter().any(|u| u == m)));
        for a in actors.iter() {
            let id = a.get("id").and_then(Value::as_str).unwrap_or_default();
            let model = a.get("model").and_then(Value::as_str).unwrap_or_default();
            let data = desc
                .model_data
                .get(model)
                .ok_or_else(|| SceneError::validation(format!("actor {id}: unknown model {model}")))?;
            if data.skeleton.is_none() {
                return Err(SceneError::validation(format!("actor {id}: the model {model} has no skeleton")));
            }
            for o in actor_part_specs(a, model, data)? {
                if !objects.iter().any(|x| x.id == o.id) {
                    objects.push(o);
                }
            }
        }
    }
    desc.objects = objects;
    Ok(())
}

/// The scene objects of an actor's parts (`actorPartSpecs`): one KINEMATIC object per part, `<actor>/<part>`, made of its model's part.
pub fn actor_part_specs(actor: &Value, model: &str, data: &ModelData) -> Result<Vec<SceneObject>, SceneError> {
    let id = actor.get("id").and_then(Value::as_str).unwrap_or_default();
    let position = actor.get("position").cloned().unwrap_or(Value::from(vec![0.0, 0.0, 0.0]));
    let budget = actor.get("boxBudget").and_then(Value::as_f64).filter(|b| *b != 0.0).map(|b| b as u64);
    data.parts
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let mut o = serde_json::json!({
                "id": format!("{id}/{}", p.name),
                "name": format!("{id} · {}", p.name),
                "mode": "KINEMATIC",
                "generator": { "type": "model", "params": { "model": model, "part": k } },
                "dims": p.dims,
                "position": position,
                "material": data.palette.first(),
                "actor": id,
            });
            if let Some(b) = budget {
                o["physics"] = serde_json::json!({ "boxBudget": b });
            }
            serde_json::from_value(o).map_err(|e| SceneError::validation(format!("actor {id}: {e}")))
        })
        .collect()
}
