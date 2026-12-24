//! Models from files (`engine/models/model.ts`, phases 24, 30, 37, 38): a model's data (`ModelData`: its voxels cut in parts by
//! bone, its palette of colours, its skeleton and clips) read from a baked `voxel-model/1` file, written into a scene as the oracle's
//! `resolveModels` does (its colours as palette entries, an object `model: id` made of the whole model, each actor's parts made
//! KINEMATIC objects `<actor>/<part>`), and the `model` generator that makes their voxels.
//!
//! The data is the oracle's JSON as it stands: a part's bricks are the oracle's brick runs (`encodeBrick`) in base64, a clip's tracks
//! its `Float32Array`s in base64. A model from a `.glb` or `.fbx` (its `url`) is voxelised here as the oracle's `modelData` does (`gltf`,
//! `fbx`, their images by `png` and `jpeg`); an `.fbx` file that is absent (Mixamo's, not redistributed) leaves its objects and actors
//! out of the scene, which builds without them.

pub mod bake;
pub mod cells;
pub mod cloth;
pub mod fbx;
pub mod feet;
pub mod gltf;
pub mod joints;
pub mod jpeg;
pub mod own;
pub mod png;
pub mod pose;
pub mod rig;
pub mod skeleton;
pub mod skin;
pub mod voxelize;

use std::io::Read;
use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tp_math::IVec3;
use tp_voxel::{BRICK_CELLS, PackedCells, VoxelGenerator, decode_brick_rle};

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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelData {
    /// The id its scene gives it: its own palette's, when it has one (`own.rs`).
    #[serde(skip)]
    pub id: String,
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
    pub skeleton: Option<rig::Rig>,
    /// Each palette entry's group in the mask the model was baked with (-1: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<i32>>,
    #[serde(default)]
    pub stats: Value,
    /// Named points of its parts (a hat, a weapon's grip), in the part's cells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchors: Option<Value>,
    /// How its parts meet (`overlap`: both hold the cells around their joint, `joints.rs`), absent once done.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joints: Option<JointsMode>,
    /// Its skin, bent over the joints of its parts when it is drawn (`skin.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin: Option<skin::SkinOption>,
    /// Its parts that are cloth, as its file says (`cloth.rs`), absent once taken out of its parts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloth: Option<Vec<cloth::ClothSpec>>,
    /// Its cloth, out of its parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub garments: Vec<cloth::Garment>,
    /// Its skin read, at its load or the first time it is asked for.
    #[serde(skip)]
    skin_cells: OnceLock<Option<Arc<skin::SkinCells>>>,
    /// Its parts' bricks decoded (by part; the whole model last), made at their first read.
    #[serde(skip)]
    decoded: OnceLock<Vec<OnceLock<FxHashMap<u32, PackedCells>>>>,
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
            && self.joints == o.joints
            && self.skin == o.skin
            && self.cloth == o.cloth
            && self.garments == o.garments
    }
}

/// How a model's rigid parts meet (`joints`): each cell to one part, or those around a joint to both (`joints.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JointsMode {
    Cut,
    Overlap,
}

impl ModelData {
    /// What was read of its bricks forgotten (its parts written again).
    pub(crate) fn forget_bricks(&mut self) {
        self.decoded = OnceLock::new();
    }

    /// Its options done once, at load: a scene's own (`spec`) over those of its file.
    pub fn prepare(&mut self, spec: &SceneModelSpec) -> Result<(), SceneError> {
        // (its cloth first: none of it is in the parts its skin and its joints are told from)
        if let Some(c) = spec.cloth.clone().or_else(|| self.cloth.clone()) {
            cloth::take_out(self, c)?;
        }
        self.cloth = None;
        let skin = match &spec.skin {
            Some(s) => s.over(self.skin.take()),
            None => self.skin.take().and_then(skin::SkinOption::data),
        };
        // (its skin before its joints overlap: the cut between two parts is where they meet, the cells held by both no longer say)
        if let Some(mut s) = skin {
            if let Some(cells) = skin::read(self, &s).map_err(|e| SceneError::validation(format!("model {}: {e}", spec.id)))? {
                if s.weights.is_none() {
                    (s.weights, s.near) = (Some(skin::write(self, &cells)), false);
                }
                self.skin_cells = OnceLock::from(Some(Arc::new(cells)));
                self.skin = Some(skin::SkinOption::With(s));
            }
        }
        if spec.joints.or(self.joints) == Some(JointsMode::Overlap) {
            joints::overlap(self);
        }
        self.joints = None;
        Ok(())
    }

    /// The shares its skin has in its file, if any (`skin::decode`).
    pub fn clone_skin_weights(&self) -> Option<String> {
        self.skin.clone()?.data()?.weights
    }

    /// Its skin's cells (`skin`), none for a model without one.
    pub fn skin_cells(&self) -> Option<Arc<skin::SkinCells>> {
        self.skin_cells.get_or_init(|| skin::read(self, &self.skin.clone()?.data()?).ok().flatten().map(Arc::new)).clone()
    }

    /// The bricks of a part (or of the whole model: `None`, every part's cells at their place in the model's box), decoded once,
    /// keyed in its own box. Kept packed: read once or twice, they stay as long as the model.
    pub fn bricks(&self, part: Option<usize>) -> &FxHashMap<u32, PackedCells> {
        let all = self.decoded.get_or_init(|| (0..=self.parts.len()).map(|_| OnceLock::new()).collect());
        let k = part.unwrap_or(self.parts.len());
        all[k].get_or_init(|| match part {
            Some(p) => self.parts[p]
                .bricks
                .iter()
                .map(|(key, runs)| {
                    let mut cells = Box::new([0u8; BRICK_CELLS]);
                    decode_brick_rle(&base64(runs), &mut cells);
                    (*key, PackedCells::of(&cells))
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
                cloth::lay_whole(self, &mut m);
                m.into_iter().map(|(k, c)| (k, PackedCells::of(&c))).collect()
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
    /// Resolve directly against the owning table for scenes and live actor imports.
    pub fn from_palette(data: Arc<ModelData>, part: Option<usize>, palette: &tp_voxel::Palette) -> Result<Self, SceneError> {
        if let Some(k) = part.filter(|&k| k >= data.parts.len()) {
            return Err(SceneError::validation(format!("model generator: no part {k}")));
        }
        let map = palette.model_entries(&data.id, &data.palette)?;
        Ok(Self { data, part, map })
    }

    /// `entry`: a palette entry's index by its id (a colour of the model's own palette: the entry its cells are in the world, asked by its whole
    /// name, `model:colour`).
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
            let own = (!data.id.is_empty()).then(|| entry(&format!("{}:{id}", data.id)).ok()).flatten();
            map[k + 1] = own.map_or_else(|| entry(id), Ok)?;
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
        let b = b.cells();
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
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneModelSpec {
    pub id: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub baked: Option<String>,
    #[serde(default)]
    pub clips: Option<Vec<SceneClipSpec>>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub cell: Option<f64>,
    #[serde(default)]
    pub matter: Option<String>,
    #[serde(default)]
    pub colors: Option<f64>,
    #[serde(default)]
    pub min_cells: Option<f64>,
    #[serde(default)]
    pub interior: Option<InteriorSpec>,
    /// How its parts meet at their joints (`"cut"`, `"overlap"`), else as its file says.
    #[serde(default)]
    pub joints: Option<JointsMode>,
    /// Its skin (`true`, `false`, `{ round, blend }`), else as its file says.
    #[serde(default)]
    pub skin: Option<skin::SkinOption>,
    /// Its parts that are cloth, else as its file says.
    #[serde(default)]
    pub cloth: Option<Vec<cloth::ClothSpec>>,
    /// A palette of its own (`own.rs`): the colours written here, the others as its file says. Absent: its colours are entries of the
    /// scene's palette while all of them fit there.
    #[serde(default)]
    pub palette: Option<Vec<ScenePaintEntry>>,
    /// A mask of colour groups (`mask`, a bake's only: `bake.rs`).
    #[serde(skip)]
    pub mask: Option<voxelize::VoxelMask>,
}

/// A clip of a model (`SceneClip`): its name in the scene, from the model's file or another (`url`), its take, its walk taken off.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneClipSpec {
    pub name: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub take: Option<String>,
    #[serde(default)]
    pub in_place: Option<bool>,
}

/// A model's interior (phase 30.4): the matter deeper than `skin` cells from the surface takes `color` (linear RGB).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct InteriorSpec {
    #[serde(default)]
    pub color: Option<Vec<f64>>,
    #[serde(default)]
    pub matter: Option<String>,
    #[serde(default)]
    pub skin: Option<f64>,
}

/// `MODEL_URL`: a `.glb` or `.fbx` path beside the scene (capitals and spaces too: Mixamo's file names), never `..`.
fn valid_model_path(p: &str) -> bool {
    let b = p.as_bytes();
    let lower = p.to_ascii_lowercase();
    !b.is_empty()
        && b[0].is_ascii_alphanumeric()
        && b[..b.len() - 4.min(b.len())].iter().all(|c| c.is_ascii_alphanumeric() || b"/ _-".contains(c))
        && (lower.ends_with(".glb") || lower.ends_with(".fbx"))
        && !p.contains("..")
}

/// A model file of either format, by its first bytes (`parseModel`; FBX: `Kaydara`, glTF: `glTF`).
pub fn parse_model(bytes: &[u8], geometry: bool) -> Result<gltf::GltfModel, SceneError> {
    if bytes.len() > 1 && bytes[0] == 0x4b && bytes[1] == 0x61 {
        return fbx::parse_fbx(bytes, geometry);
    }
    gltf::parse_glb(bytes, geometry)
}

/// A bone's name without its namespace (Mixamo: `mixamorig:Hips`).
fn bare(name: &str) -> &str {
    &name[name.rfind(':').map_or(0, |i| i + 1)..]
}

/// The clips a model's spec asks for (`pickClips`), from its own file or others, their channels on its nodes by name.
fn pick_clips(
    model: &gltf::GltfModel,
    spec: &SceneModelSpec,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, SceneError>,
) -> Result<Vec<gltf::GltfClip>, SceneError> {
    let mut files: FxHashMap<String, gltf::GltfModel> = FxHashMap::default();
    let mut node_of: FxHashMap<&str, usize> = FxHashMap::default();
    for (i, n) in model.nodes.iter().enumerate() {
        node_of.entry(bare(&n.name)).or_insert(i);
    }
    let mut out = Vec::new();
    for c in spec.clips.as_deref().unwrap_or_default() {
        let b = c.name.as_bytes();
        if b.is_empty() || !b[0].is_ascii_alphanumeric() || !b.iter().all(|x| x.is_ascii_alphanumeric() || *x == b'_' || *x == b'-') {
            return Err(SceneError::validation(format!("model {}: invalid clip name ({})", spec.id, c.name)));
        }
        if let Some(u) = &c.url {
            if !valid_model_path(u) {
                return Err(SceneError::validation(format!("model {}: invalid clip path ({u})", spec.id)));
            }
            if !files.contains_key(u) {
                let m = parse_model(&read(u)?, false)?;
                files.insert(u.clone(), m);
            }
        }
        let source = c.url.as_ref().map_or(model, |u| &files[u]);
        let clip = match &c.take {
            Some(t) => source.clips.iter().find(|x| &x.name == t),
            None => source.clips.iter().find(|x| !x.channels.is_empty()),
        };
        let where_ = c.url.as_deref().or(spec.url.as_deref()).unwrap_or_default();
        let clip = clip.ok_or_else(|| {
            SceneError::validation(format!("model {}: clip {} missing from {where_}", spec.id, c.take.as_deref().unwrap_or("")))
        })?;
        let channels: Vec<gltf::GltfChannel> = if c.url.is_none() {
            clip.channels.clone()
        } else {
            clip.channels
                .iter()
                .filter_map(|ch| node_of.get(bare(&source.nodes[ch.node].name)).map(|&n| gltf::GltfChannel { node: n, ..ch.clone() }))
                .collect()
        };
        if channels.is_empty() {
            return Err(SceneError::validation(format!("model {}: no bone of {where_} matches the model ({})", spec.id, c.name)));
        }
        out.push(gltf::GltfClip { name: c.name.clone(), duration: clip.duration, channels });
    }
    Ok(out)
}

/// A clip's walk taken off (`inPlace`): the translations of the bones that carry the body (no ancestor of theirs moved by the clip)
/// lose their horizontal drift from first key to last (in the model's space), linearly over time. Returns the drift's speed.
fn in_place(s: &mut skeleton::SkeletonData, clip: usize) -> f64 {
    let moved: rustc_hash::FxHashSet<usize> = s.clips[clip].tracks.iter().map(|t| t.bone).collect();
    let frame = |s: &skeleton::SkeletonData, i: i32| -> gltf::Mat4 {
        let mut chain = Vec::new();
        let mut p = i;
        while p >= 0 {
            chain.push(p as usize);
            p = s.bones[p as usize].parent;
        }
        let mut m = s.base;
        for &b in chain.iter().rev() {
            let bone = &s.bones[b];
            m = gltf::mul4(&m, &gltf::trs(&bone.t, &bone.r, &bone.s));
        }
        m
    };
    let mut pace = 0.0f64;
    for ti in 0..s.clips[clip].tracks.len() {
        let t = &s.clips[clip].tracks[ti];
        let mut free = t.path == gltf::TrackPath::Translation && t.times.len() > 1;
        let mut p = s.bones[t.bone].parent;
        while free && p >= 0 {
            free = !moved.contains(&(p as usize));
            p = s.bones[p as usize].parent;
        }
        if !free {
            continue;
        }
        let n = t.times.len();
        let t0 = t.times[0] as f64;
        let span = {
            let d = t.times[n - 1] as f64 - t0;
            if d == 0.0 || d.is_nan() { 1.0 } else { d }
        };
        let m = frame(s, s.bones[t.bone].parent);
        let back = gltf::invert4(&m);
        let v = &t.values;
        let a = gltf::apply4(&m, v[0] as f64, v[1] as f64, v[2] as f64);
        let b = gltf::apply4(&m, v[3 * n - 3] as f64, v[3 * n - 2] as f64, v[3 * n - 1] as f64);
        let o = gltf::apply4(&back, 0.0, 0.0, 0.0);
        let h = gltf::apply4(&back, b[0] - a[0], 0.0, b[2] - a[2]);
        let d = [h[0] - o[0], h[1] - o[1], h[2] - o[2]];
        pace = pace.max(gltf::js_hypot(&[b[0] - a[0], b[2] - a[2]]) / span);
        let t = &mut s.clips[clip].tracks[ti];
        for i in 0..n {
            let f = (t.times[i] as f64 - t0) / span;
            for c in 0..3 {
                t.values[3 * i + c] = (t.values[3 * i + c] as f64 - d[c] * f) as f32;
            }
        }
    }
    pace
}

/// A part's name in object ids: its bone's without namespace, other signs than letters, digits, `_` and `-` as `-`, unique.
fn part_names(names: &[String]) -> Vec<String> {
    let mut seen = rustc_hash::FxHashSet::default();
    names
        .iter()
        .map(|n| {
            let mut base: String = bare(n).chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '-' }).collect();
            if base.is_empty() {
                base = "part".into();
            }
            let mut name = base.clone();
            let mut k = 2;
            while seen.contains(&name) {
                name = format!("{base}-{k}");
                k += 1;
            }
            seen.insert(name.clone());
            name
        })
        .collect()
}

/// Standard base64 with its padding (`btoa`).
pub fn to_base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(A[(n >> 18) as usize & 63] as char);
        out.push(A[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    out
}

fn f32_base64(v: &[f32]) -> String {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    to_base64(&b)
}

/// `+x.toFixed(d)` (`tp_math::js_to_fixed`: a decimal tie rounded up, as JavaScript does; Rust's `{:.d}` rounds it to even).
fn to_fixed(x: f64, d: usize) -> f64 {
    tp_math::js_to_fixed(x, d)
}

/// A model file's data (`modelData`): parsed, its clips picked (their files read by `read`), voxelised (`cell` m, `scale`), cut in
/// parts (one per bone with `minCells` cells or more), its palette entries named after its id.
pub fn model_data(
    bytes: &[u8],
    spec: &SceneModelSpec,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, SceneError>,
) -> Result<ModelData, SceneError> {
    let mut model = parse_model(bytes, true)?;
    if spec.clips.is_some() {
        model.clips = pick_clips(&model, spec, read)?;
    }
    let scale = spec.scale.unwrap_or(1.0);
    let interior = match &spec.interior {
        Some(i) => {
            let c = i.color.as_deref().unwrap_or_default();
            if c.len() != 3 || c.iter().any(|v| !(0.0..=1.0).contains(v)) || i.skin.is_some_and(|s| s.fract() != 0.0 || !(1.0..=16.0).contains(&s)) {
                return Err(SceneError::validation(format!(
                    "model {}: interior {{ color [r, g, b] between 0 and 1, skin in cells (1 to 16), matter }} expected",
                    spec.id
                )));
            }
            Some(([c[0], c[1], c[2]], i.skin.unwrap_or(2.0)))
        }
        None => None,
    };
    // (the cloths named by a material of the file)
    let cloth_materials: Vec<(&cloth::ClothSpec, i32)> = spec
        .cloth
        .iter()
        .flatten()
        .filter_map(|c| Some((c, model.materials.iter().position(|m| m.name == c.part).filter(|_| !model.nodes.iter().any(|n| bare(&n.name) == c.part))? as i32)))
        .collect();
    let v = voxelize::voxelize(
        &model,
        &voxelize::VoxelizeOptions {
            cell: spec.cell.unwrap_or(0.01),
            scale,
            colors: spec.colors.unwrap_or(16.0) as usize,
            interior,
            mask: spec.mask.clone(),
            apart: cloth_materials.iter().map(|c| c.1).collect(),
            shares: spec.skin.as_ref().is_some_and(|s| *s != skin::SkinOption::On(false)),
        },
    )?;
    let mut skeleton = skeleton::skeleton_of(&model);
    let paces: Vec<Option<f64>> = match skeleton.as_mut() {
        Some(s) => (0..s.clips.len())
            .map(|i| {
                spec.clips
                    .as_ref()
                    .and_then(|c| c.get(i))
                    .and_then(|c| c.in_place)
                    .filter(|&p| p)
                    .map(|_| in_place(s, i) * scale)
            })
            .collect(),
        None => Vec::new(),
    };
    let parts = skeleton::parts_of(&v, skeleton.as_ref(), spec.min_cells.unwrap_or(64.0) as u32);
    let names = part_names(&parts.iter().map(|p| p.name.clone()).collect::<Vec<_>>());
    let palette = (0..v.palette.len())
        .map(|k| if k + 1 == v.interior { format!("{}-interior", spec.id) } else { format!("{}-c{k}", spec.id) })
        .collect();
    let parts_data = parts
        .iter()
        .zip(&names)
        .map(|(p, name)| {
            let mut bricks = Vec::new();
            let mut b = [0u8; BRICK_CELLS];
            let [dx, dy, dz] = p.dims;
            for bz in 0..(dz + 15) / 16 {
                for by in 0..(dy + 15) / 16 {
                    for bx in 0..(dx + 15) / 16 {
                        b.fill(0);
                        let mut any = false;
                        for z in 0..16.min(dz - bz * 16) {
                            for y in 0..16.min(dy - by * 16) {
                                for x in 0..16.min(dx - bx * 16) {
                                    let c = p.cells[(bx * 16 + x + dx * (by * 16 + y + dy * (bz * 16 + z))) as usize];
                                    if c != 0 {
                                        b[(x + 16 * (y + 16 * z)) as usize] = c;
                                        any = true;
                                    }
                                }
                            }
                        }
                        if any {
                            let mut runs = Vec::new();
                            tp_voxel::encode_brick_rle(&b, &mut runs);
                            bricks.push((brick_key(bx, by, bz), to_base64(&runs)));
                        }
                    }
                }
            }
            ModelPartData { name: name.clone(), bone: p.bone, parent: p.parent, lo: p.lo, dims: p.dims, count: p.count, bricks }
        })
        .collect();
    let skeleton = skeleton.map(|s| rig::Rig::from(SkeletonJson {
        bones: s
            .bones
            .iter()
            .map(|b| BoneData { name: b.name.clone(), parent: b.parent, t: b.t, r: b.r, s: b.s, inverse_bind: b.inverse_bind.to_vec() })
            .collect(),
        base: s.base.to_vec(),
        clips: s
            .clips
            .iter()
            .enumerate()
            .map(|(i, c)| ClipData {
                name: c.name.clone(),
                duration: c.duration,
                pace: paces.get(i).copied().flatten().map(|p| to_fixed(p, 4)),
                tracks: c
                    .tracks
                    .iter()
                    .map(|t| TrackData {
                        bone: t.bone as i32,
                        path: t.path.as_str().into(),
                        step: t.step,
                        times: f32_base64(&t.times),
                        values: f32_base64(&t.values),
                    })
                    .collect(),
            })
            .collect(),
    }));
    let cells: u64 = parts.iter().map(|p| p.count).sum();
    let mut data = ModelData {
        id: spec.id.clone(),
        cell: v.cell,
        scale,
        origin: v.origin,
        dims: v.dims,
        palette,
        colors: v.palette.iter().map(|c| c.map(|x| to_fixed(x, 5))).collect(),
        interior: (v.interior > 0).then_some(v.interior),
        parts: parts_data,
        skeleton,
        labels: v.labels.clone(),
        stats: serde_json::json!({ "triangles": v.triangles, "cells": cells, "parts": parts.len(), "open": v.open, "colorError": to_fixed(v.color_error, 2) }),
        anchors: None,
        joints: None,
        skin: v.shares.as_ref().map(|s| skin::SkinOption::With(skin::SkinData { weights: Some(skin::encode(s)), near: true, ..skin::SkinData::plain() })),
        cloth: None,
        garments: Vec::new(),
        skin_cells: OnceLock::new(),
        decoded: OnceLock::new(),
    };
    for (k, (c, _)) in cloth_materials.iter().enumerate() {
        let apart = v.apart.as_deref().unwrap_or_default();
        cloth::part_of_material(&mut data, c, &|i| apart.get(i) == Some(&(k as u8 + 1)))?;
    }
    Ok(data)
}

/// The same ASCII identifier in a scene and in `tp-bake --id`: [a-z0-9][a-z0-9_-]*.
fn valid_model_id(id: &str) -> bool {
    let mut bytes = id.bytes();
    let Some(first) = bytes.next() else { return false };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && bytes.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'_' | b'-'))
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
/// entries of its palette (on their matter, plastic by default) or of one of their own (`own.rs`), an object `model: id` made the whole model, each actor's parts made
/// KINEMATIC objects `<actor>/<part>`. A model from a `.glb` or `.fbx` is voxelised here (`model_data`); an absent `.fbx` file
/// leaves its objects and actors out. Done once: a description already resolved is kept.
pub fn resolve_models(desc: &mut SceneDescription, source: &dyn AssetSource) -> Result<(), SceneError> {
    resolve_models_on(desc, source, &tp_voxel::Palette::new())
}

/// [`resolve_models`] for a scene whose palette starts from `base` (a game's setup's: what it leaves room for).
pub fn resolve_models_on(desc: &mut SceneDescription, source: &dyn AssetSource, base: &tp_voxel::Palette) -> Result<(), SceneError> {
    let Some(models) = desc.models.as_ref() else { return Ok(()) };
    if models.len() > 256 {
        return Err(SceneError::validation("scene: models is a list of 256 at most"));
    }
    let specs: Vec<SceneModelSpec> = models
        .iter()
        .map(|m| serde_json::from_value(m.clone()).map_err(|e| SceneError::validation(format!("model: {e}"))))
        .collect::<Result<_, _>>()?;
    // A missing optional asset still owns its declared name.
    let mut ids = rustc_hash::FxHashSet::default();
    for spec in &specs {
        if !valid_model_id(&spec.id) || desc.model_data.contains_key(&spec.id) || !ids.insert(spec.id.as_str()) {
            return Err(SceneError::validation(format!("model: invalid or repeated id ({})", spec.id)));
        }
    }
    let entries: Vec<ScenePaletteItem> = desc.palette.take().unwrap_or_default();
    let stamped = own::stamped_models(desc);
    let mut unread: Vec<String> = Vec::new();
    let mut read: Vec<(String, ModelData)> = Vec::new();
    // (each model's colours as entries, and whether it asks for a palette of its own)
    let mut colours: Vec<(Vec<ScenePaintEntry>, bool)> = Vec::new();
    for spec in &specs {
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
                let url = spec.url.as_deref().unwrap_or_default();
                if !valid_model_path(url) {
                    return Err(SceneError::validation(format!("model {}: invalid .glb or .fbx path ({url})", spec.id)));
                }
                // (an FBX file that is not there (a game's Mixamo files are not redistributed: `scenes/models/local/`, git-ignored):
                // its objects and actors left out, the rest of the scene builds; the oracle refuses the scene)
                let bytes = match source.read_bytes(url) {
                    Ok(b) => b,
                    Err(SceneError::Asset { .. }) if url.to_ascii_lowercase().ends_with(".fbx") => {
                        unread.push(spec.id.clone());
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                let data = model_data(&bytes, spec, &mut |p| source.read_bytes(p))?;
                (data, spec.matter.clone(), spec.interior.as_ref().and_then(|i| i.matter.clone()))
            }
        };
        let interior_matter = interior_matter.or_else(|| spec.interior.as_ref().and_then(|i| i.matter.clone()));
        let asked = spec.palette.as_deref();
        if let Some(asked) = asked {
            own::check_colours(&spec.id, &data, asked)?;
            if stamped.contains(&spec.id) {
                return Err(SceneError::validation(format!(
                    "model {}: palette: a model scattered by the terrain, or made by a prefab, takes the scene's (its cells are the terrain's)",
                    spec.id
                )));
            }
        }
        if data.palette.len() > 255 || data.palette.iter().any(String::is_empty) {
            return Err(SceneError::validation(format!("model {}: invalid colour table", spec.id)));
        }
        let mut its = Vec::with_capacity(data.palette.len());
        for (k, id) in data.palette.iter().enumerate() {
            if let Some(e) = asked.and_then(|a| a.iter().find(|e| e.id == *id)) {
                its.push(e.clone());
                continue;
            }
            let on = if Some(k + 1) == data.interior { interior_matter.clone() } else { None }.or(matter.clone()).unwrap_or_else(|| "plastic".into());
            let color = data.colors.get(k).copied().unwrap_or([0.5; 3]);
            its.push(ScenePaintEntry {
                id: id.clone(),
                matter: on,
                look: SceneLookSpec::Inline(tp_voxel::LookDraft { color, ..Default::default() }),
            });
        }
        for (i, row) in its.iter().enumerate() {
            if its[..i].iter().any(|prev| prev.id == row.id && prev != row) {
                return Err(SceneError::validation(format!("model {}: conflicting definitions of {}", spec.id, row.id)));
            }
        }
        colours.push((its, asked.is_some()));
        let data = ModelData { id: spec.id.clone(), ..data };
        read.push((spec.id.clone(), data));
    }
    // (their colours the scene's entries, as the oracle has them, while they all fit; else each model not stamped in the terrain has its own)
    let name = |e: &ScenePaletteItem| match e {
        ScenePaletteItem::Inline(x) => x.id.clone(),
        ScenePaletteItem::Ref(x) => x.clone(),
    };
    let scenes: rustc_hash::FxHashSet<String> = entries.iter().map(name).collect();
    // Two files can reuse a local name for different looks. An explicit scene
    // override still wins. Otherwise isolate both owners, regardless of load order.
    let mut shared = rustc_hash::FxHashMap::<&str, &ScenePaintEntry>::default();
    let mut conflict = rustc_hash::FxHashSet::default();
    for (its, asked) in &colours {
        if *asked {
            continue;
        }
        for e in its.iter().filter(|e| !scenes.contains(&e.id)) {
            if shared.insert(&e.id, e).is_some_and(|prev| prev != e) {
                conflict.insert(e.id.as_str());
            }
        }
    }
    let mut stamped_names = rustc_hash::FxHashMap::<&str, &ScenePaintEntry>::default();
    let mut separate = vec![false; colours.len()];
    for (k, (its, _)) in colours.iter().enumerate() {
        for e in its.iter().filter(|e| conflict.contains(e.id.as_str())) {
            if !stamped.contains(&read[k].0) {
                separate[k] = true;
            } else if stamped_names.insert(&e.id, e).is_some_and(|prev| prev != e) {
                return Err(SceneError::validation(format!("different stamped model colours named {}", e.id)));
            }
        }
    }
    let with = |apart: &dyn Fn(usize) -> bool| {
        let mut all = entries.clone();
        for (k, (its, asked)) in colours.iter().enumerate() {
            for e in its.iter().filter(|_| !asked && !apart(k)) {
                if !all.iter().any(|x| name(x) == e.id) {
                    all.push(ScenePaletteItem::Inline(e.clone()));
                }
            }
        }
        all
    };
    let together = with(&|k| separate[k]);
    let fits = own::palette_holds(base, &together) && desc.terrain.as_ref().is_none_or(|terrain| {
        let Some(regions) = &terrain.palettes else { return true };
        let mut trial = base.clone();
        crate::loader::apply_paints(&together, &mut trial).is_ok()
            && own::apply_regions(regions, terrain.region_bytes.as_ref(), &mut trial).is_ok()
    });
    let apart = |k: usize| separate[k] || (!fits && !stamped.contains(&read[k].0));
    let all = if fits { together } else { with(&apart) };
    for (k, (its, asked)) in colours.iter().enumerate() {
        // (one whose colours are all the scene's takes nothing: as it was)
        if !asked && (!apart(k) || its.iter().all(|e| scenes.contains(&e.id))) {
            continue;
        }
        let written = specs.iter().find(|s| s.id == read[k].0).and_then(|s| s.palette.as_deref()).unwrap_or_default();
        let list = its.iter().map(|e| {
            let the_scenes = scenes.contains(&e.id) && !written.iter().any(|w| w.id == e.id);
            if the_scenes { ScenePaletteItem::Ref(e.id.clone()) } else { ScenePaletteItem::Inline(e.clone()) }
        });
        desc.own_palettes.push((read[k].0.clone(), list.collect()));
    }
    let entries = all;
    // (their cloth, their skins and their joints, a model a thread)
    let prepare = |(id, data): &mut (String, ModelData)| specs.iter().find(|s| s.id == *id).map_or(Ok(()), |s| data.prepare(s));
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        read.par_iter_mut().try_for_each(prepare)?;
    }
    #[cfg(target_arch = "wasm32")]
    read.iter_mut().try_for_each(prepare)?;
    // (outfits on one skeleton have it once)
    for k in 1..read.len() {
        let (known, next) = read.split_at_mut(k);
        if let Some(own) = next[0].1.skeleton.as_mut() {
            rig::Rig::share(own, known.iter().filter_map(|(_, d)| d.skeleton.as_ref()));
        }
    }
    desc.model_data.extend(read.into_iter().map(|(id, data)| (id, Arc::new(data))));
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
    // (what an object is nominally made of, by its whole name where its model's palette is its own)
    for o in &mut objects {
        let Some(model) = o.generator.as_ref().filter(|g| g.kind == "model").and_then(|g| g.params.get("model")?.as_str()) else { continue };
        let first = desc.model_data.get(model).and_then(|d| d.palette.first());
        if first == o.material.as_ref() && desc.own_palettes.iter().any(|p| p.0 == model) {
            o.material = first.map(|f| format!("{model}:{f}"));
        }
    }
    desc.objects = objects;
    Ok(())
}

/// A model read alone, to add to a world already running (`VoxelWorld::add_model`: `actor-spawn/v1` of a model its scene does not
/// declare): its data, the ragdoll its scene gives it, the entries it adds to the palette.
#[derive(Debug, Clone)]
pub struct AddedModel {
    pub id: String,
    pub data: Arc<ModelData>,
    pub ragdoll: Option<Value>,
    /// Its colours as entries: the world's palette takes them, or one of its own (`own`: it asks for one; else where they do not fit).
    pub palette: Vec<ScenePaletteItem>,
    pub own: bool,
}

/// Model `model` as scene `scene` declares it, read alone by [`resolve_models`] (none of the scene's other models, objects nor palette):
/// `None` when the scene does not declare it, or its files are not there (Mixamo's, never committed).
pub fn read_scene_model(scene: &str, model: &str, source: &dyn AssetSource) -> Result<Option<AddedModel>, SceneError> {
    let path = format!("{scene}.json");
    let text = match source.read_text(&path) {
        Ok(t) => t,
        Err(SceneError::Asset { .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut value: Value = serde_json::from_str(&text).map_err(|source| SceneError::Json { path: path.clone(), source })?;
    let mut matches = value["models"].as_array().into_iter().flatten().filter(|m| m["id"] == model);
    let Some(spec) = matches.next().cloned() else { return Ok(None) };
    if matches.next().is_some() {
        return Err(SceneError::validation(format!("model: invalid or repeated id ({model})")));
    }
    let ragdoll = spec.get("ragdoll").cloned();
    let o = value.as_object_mut().ok_or_else(|| SceneError::validation(format!("{scene}: an object expected")))?;
    o.insert("models".into(), Value::Array(vec![spec]));
    o.insert("objects".into(), Value::Array(Vec::new()));
    for k in ["actors", "palette", "imports", "terrain", "prefabs", "water"] {
        o.remove(k);
    }
    let mut desc: SceneDescription = serde_json::from_value(value).map_err(|source| SceneError::Json { path, source })?;
    resolve_models(&mut desc, source)?;
    let Some(data) = desc.model_data.remove(model) else { return Ok(None) };
    let own = desc.own_palettes.pop().map(|o| o.1);
    let private = own.is_some();
    let mut palette = own.or(desc.palette).unwrap_or_default();
    // A scene deduplicates common entries. A later import may need every local row again.
    if !private && palette.len() < data.palette.len() {
        palette = data.palette.iter().map(|name| {
            palette.iter().find(|row| match row {
                ScenePaletteItem::Inline(e) => &e.id == name,
                ScenePaletteItem::Ref(id) => id == name,
            }).cloned().ok_or_else(|| SceneError::validation(format!("model {model}: missing {name}")))
        }).collect::<Result<_, _>>()?;
    }
    Ok(Some(AddedModel { id: model.to_string(), data, ragdoll, palette, own: private }))
}

/// Where an actor's part stands when its world is built: its clip's first pose at its root and yaw (`Actors.add`).
pub fn actor_part_start(desc: &SceneDescription, actor: &str, g: &crate::format::GeneratorSpec) -> Option<([f64; 3], [f64; 4])> {
    if g.kind != "model" {
        return None;
    }
    let part = g.params.get("part").and_then(Value::as_u64)? as usize;
    let spec = desc.actors.as_deref()?.iter().find(|a| a.get("id").and_then(Value::as_str) == Some(actor))?;
    let data = desc.model_data.get(spec.get("model").and_then(Value::as_str)?)?;
    let num = |k: &str| spec.get(k).and_then(Value::as_f64);
    let position = spec.get("position").and_then(Value::as_array).map_or([0.0; 3], |a| [0, 1, 2].map(|k| a.get(k).and_then(Value::as_f64).unwrap_or(0.0)));
    // (a clip the model does not have: its first, as the oracle's)
    let known = spec
        .get("clip")
        .and_then(Value::as_str)
        .filter(|c| data.skeleton.as_ref().is_some_and(|s| s.clips.iter().any(|x| x.name == *c)));
    let poses = pose::sample_pose(data, known, 0.0, position, num("yaw").unwrap_or(0.0)).ok()?;
    poses.get(part).map(|(_, p, q)| (*p, *q))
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
