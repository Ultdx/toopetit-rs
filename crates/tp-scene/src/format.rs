//! Scene format `voxel-scene/1` data structures (`scene-format.ts` parity).
//!
//! Pure data definitions serialized from JSON scenes. All JSON field names and built-in enum
//! identifiers match the golden reference scenes verbatim so existing `.json` scenes load directly.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_voxel::LookSpec;

use crate::fronds::FoliageLook;
use crate::geometry::ObjectDocument;
use crate::light::{LightSpec, ToneSpec, WaterLookSpec};
use crate::prefab::PartsPrefab;
use crate::splat::SplatLook;
use crate::style::StyleChoice;
use crate::tufts::TuftLook;

/// Canonical scene format identifier.
pub const SCENE_FORMAT: &str = "voxel-scene/1";

/// Parameters of a named generator.
pub type GeneratorParams = serde_json::Map<String, Value>;

/// Generator reference in an object, terrain, scatter rule, or generator prefab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratorSpec {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub params: GeneratorParams,
}

/// Phase 41.6 named generator prefab (`{ generator: { type, params }, size: [x, y, z] }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratorPrefab {
    pub generator: GeneratorSpec,
    pub size: [i32; 3],
}

/// A prefab entry in `scene.prefabs` or an imported prefab library.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Prefab {
    /// Procedural `voxel-object` v1 document.
    Document(Box<ObjectDocument>),
    /// Phase 41.6 named generator + voxel size (e.g. tree archetypes).
    Generator(GeneratorPrefab),
    /// Geometric list of box/cylinder/cone/sphere/wedge parts.
    Parts(PartsPrefab),
}

impl Prefab {
    pub fn as_document(&self) -> Option<&ObjectDocument> {
        match self {
            Prefab::Document(doc) => Some(doc),
            _ => None,
        }
    }

    pub fn is_document(&self) -> bool {
        matches!(self, Prefab::Document(_))
    }

    pub fn is_generator(&self) -> bool {
        matches!(self, Prefab::Generator(_))
    }
}

/// Rigid-body / static / soft / kinematic simulation mode of a scene object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ObjectMode {
    #[default]
    Rigid,
    Static,
    Soft,
    Kinematic,
}

impl ObjectMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ObjectMode::Rigid => "RIGID",
            ObjectMode::Static => "STATIC",
            ObjectMode::Soft => "SOFT",
            ObjectMode::Kinematic => "KINEMATIC",
        }
    }
}

/// Surface sampling strategy for `placeOn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlaceMode {
    #[default]
    Highest,
    Lowest,
    Centre,
}

/// Overlap resolution strategy for `placeOn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Placement {
    #[default]
    Overlay,
    Replace,
    Preserve,
}

/// Physics settings on an object, terrain, or scatter rule.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhysicsSettings {
    #[serde(default)]
    pub box_budget: Option<u32>,
}

/// Anchor attachment specification (`attachTo`, Phase 21).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachToSpec {
    pub object: String,
    pub anchor: String,
    pub at: String,
}

/// A scene object specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneObject {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub mode: Option<ObjectMode>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub generator: Option<GeneratorSpec>,
    #[serde(default)]
    pub prefab: Option<String>,
    #[serde(default)]
    pub dims: Option<[i32; 3]>,
    pub position: [f64; 3],
    #[serde(default)]
    pub rotation: Option<[f64; 4]>,
    #[serde(default)]
    pub yaw: Option<f64>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub density_scale: Option<f64>,
    #[serde(default)]
    pub smooth: Option<bool>,
    #[serde(default)]
    pub structure: Option<bool>,
    #[serde(default)]
    pub physics: Option<PhysicsSettings>,
    #[serde(default)]
    pub place_on: Option<String>,
    #[serde(default)]
    pub place_mode: Option<PlaceMode>,
    #[serde(default)]
    pub sink: Option<f64>,
    #[serde(default)]
    pub placement: Option<Placement>,
    #[serde(default)]
    pub relative_to: Option<String>,
    #[serde(default)]
    pub regional: Option<bool>,
    #[serde(default)]
    pub motion: Option<Value>,
    #[serde(default)]
    pub vehicle: Option<Value>,
    #[serde(default)]
    pub velocity: Option<[f64; 3]>,
    #[serde(default)]
    pub attach_to: Option<AttachToSpec>,
}

/// Fine-level alternate design of a scatter rule (Phase 42.6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FineRuleSpec {
    #[serde(default)]
    pub prefab: Option<String>,
    #[serde(default)]
    pub generator: Option<GeneratorSpec>,
}

/// Clumping noise parameters for a scatter rule (Phase 42.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterSpec {
    pub scale: f64,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub power: Option<f64>,
}

/// Child scatter rule placed around instances of another rule (Phase 42.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AroundSpec {
    pub rule: String,
    pub radius: [f64; 2],
}

/// Deterministic terrain scatter rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScatterRule {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub generator: Option<GeneratorSpec>,
    #[serde(default)]
    pub prefab: Option<String>,
    #[serde(default)]
    pub dims: Option<[i32; 3]>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub density: f64,
    #[serde(default)]
    pub variants: Option<u32>,
    #[serde(default)]
    pub yaw: Option<f64>,
    #[serde(default)]
    pub place_mode: Option<PlaceMode>,
    #[serde(default)]
    pub sink: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub zone: Option<String>,
    #[serde(default)]
    pub outside: Option<String>,
    /// Sown in the fresh water the game gave its land too (`LoadedScene::give_fresh_water`): reeds, the pebbles of a bed. Kept out of it by default.
    #[serde(default)]
    pub in_water: Option<bool>,
    #[serde(default)]
    pub smooth: Option<bool>,
    /// One number: the size of its prefab. `[least, most]`: each of its variants drawn at a size of its own between them, whatever makes it.
    #[serde(default)]
    pub scale: Option<ScatterScale>,
    /// The colours its variants draw.
    #[serde(default)]
    pub tint: Option<ScatterTint>,
    /// What multiplies the `sway` of its plants' leaves in the wind, 0 to 4 (1): 0, they stand still, whatever other plants have the same matters.
    #[serde(default)]
    pub sway: Option<f64>,
    /// `false`: nothing bumps into its plants nor sees them in its way; `{"except": […]}`: into these matters of theirs.
    #[serde(default)]
    pub solid: Option<ScatterSolid>,
    /// The simple shape that stands for its plants' own where something meets them.
    #[serde(default)]
    pub collider: Option<ScatterCollider>,
    /// How far its plants lie along the ground's slope: 0 upright (the default), 1 laid on it.
    #[serde(default)]
    pub align: Option<f64>,
    /// A zone whose weight scales its density.
    #[serde(default)]
    pub density_zone: Option<DensityZone>,
    #[serde(default)]
    pub physics: Option<PhysicsSettings>,
    #[serde(default)]
    pub decor: Option<bool>,
    #[serde(default)]
    pub points: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub fine: Option<FineRuleSpec>,
    #[serde(default)]
    pub slope: Option<[f64; 2]>,
    #[serde(default)]
    pub on: Option<Vec<String>>,
    #[serde(default)]
    pub cluster: Option<ClusterSpec>,
    #[serde(default)]
    pub around: Option<AroundSpec>,
    /// Each one stood on a ledge near the place drawn for it, turned towards the drop.
    #[serde(default)]
    pub ledge: Option<LedgeSpec>,
}

/// A scatter rule's `scale`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "scale: expected a number (its prefab's size) or [least, most]")]
pub enum ScatterScale {
    Of(f64),
    Between([f64; 2]),
}

/// A scatter rule's `tint`: a number `t` (its colours from `1 - t` to `1 + t` times as light), or the two colours they are multiplied by at
/// the ends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "tint: expected a number in (0, 1) or {\"from\": [r, g, b], \"to\": [r, g, b], \"steps\": n, \"of\": [matters]}")]
pub enum ScatterTint {
    Shade(f64),
    Between(TintSpec),
}

/// The tints between two multipliers of a colour (linear red, green and blue), `steps` of them (3), for the matters or entries `of` its
/// plants (all they are made of).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TintSpec {
    pub from: [f64; 3],
    pub to: [f64; 3],
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub of: Option<Vec<String>>,
}

/// A scatter rule's `solid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "solid: expected true, false or {\"except\": [matters one goes through]}")]
pub enum ScatterSolid {
    All(bool),
    Except(SolidExcept),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolidExcept {
    pub except: Vec<String>,
}

/// A scatter rule's `collider`: `"none"`, or an upright cylinder at the foot of its trunk, `[radius, height]` in metres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "collider: expected \"none\" or {\"cylinder\": [radius, height]}")]
pub enum ScatterCollider {
    Named(NamedCollider),
    Cylinder(CylinderCollider),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NamedCollider {
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CylinderCollider {
    pub cylinder: [f64; 2],
}

/// The share of a scatter rule's density kept where a zone's weight is nothing and where it is whole (0 to 1, `[0, 1]` by default), in
/// proportion between: a wood that thins out into a heath, the heath's bushes coming in where it does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DensityZone {
    pub zone: String,
    #[serde(default)]
    pub share: Option<[f64; 2]>,
}

/// The tinted entries of a terrain's scatter rules, as the loader wrote them in the palette: by rule, by step, the entries changed and
/// what they become (no pair: their own colours). Shared, never written in a scene.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScatterTints(pub Arc<Vec<Vec<Vec<(u8, u8)>>>>);

/// Where a scatter rule's objects look for a ledge (metres): flat over `width` about their foot, within `search` of the place drawn, with
/// `headroom` of open air over it (default 1). The object's own x axis is turned to the side the ground falls away.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LedgeSpec {
    pub width: f64,
    pub search: f64,
    #[serde(default)]
    pub headroom: Option<f64>,
}

/// What was made of a terrain's spec once, shared by its copies, so by all the jobs of a scene: the renderer's, the world's, their threads'.
#[derive(Clone, Default)]
pub struct TerrainMade {
    /// The zones and the height grid of its first relief, by what they were made of (`TerrainChunkJob`'s `relief_key`): seconds on
    /// displaced cliffs, the world's made again after the renderer's.
    pub(crate) parts: Arc<std::sync::Mutex<Option<(u64, crate::procedural::ReliefParts)>>>,
    /// The ledges found so far for the places its rules draw, a millisecond or several each: by the relief and the ledge asked for, the
    /// place and its draw; the foot and the yaw, or that there is none.
    pub(crate) ledges: Arc<std::sync::Mutex<FxHashMap<LedgeKey, LedgeAt>>>,
    /// Where a plant would stand on the displaced columns looked at so far (`TerrainGenerator::stand_at`), by the relief they are of: some 50
    /// to 500 us each on a cliff, asked again for each scale a region of plants is drawn at and by the world.
    pub(crate) stands: Arc<[std::sync::Mutex<StandsOf>; 16]>,
}

/// The heights kept of a relief (its key), by voxel column.
pub(crate) type StandsOf = (u64, FxHashMap<(i32, i32), i32>);

pub(crate) type LedgeKey = (u64, u64, u64, u32);
pub(crate) type LedgeAt = Option<([f64; 3], f64)>;

impl std::fmt::Debug for TerrainMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TerrainMade")
    }
}

impl PartialEq for TerrainMade {
    fn eq(&self, _: &Self) -> bool {
        // (no part of what a terrain is)
        true
    }
}

/// The scene's models a terrain scatters (the `model` generator), by their ids: shared, never written in a scene.
#[derive(Debug, Clone, Default)]
pub struct ScatteredModels(pub Arc<FxHashMap<String, Arc<crate::models::ModelData>>>);

impl PartialEq for ScatteredModels {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Clearing where no scattered instances are placed (Phase 29).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Clearing {
    #[serde(default)]
    pub path: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub r#loop: Option<bool>,
    #[serde(default, rename = "box")]
    pub aabb: Option<[f64; 4]>,
}

/// Terrain vertical block stack settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainBlocks {
    #[serde(default)]
    pub depth: Option<i32>,
    #[serde(default)]
    pub headroom: Option<i32>,
    #[serde(default)]
    pub below: Option<i32>,
}

/// Legacy v3 band window settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainBand {
    #[serde(default)]
    pub depth: Option<i32>,
    #[serde(default)]
    pub headroom: Option<i32>,
}

/// Terrain column extent `[min, max)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainExtent {
    pub min: [i32; 2],
    pub max: [i32; 2],
}

/// Terrain streaming parameters.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainStream {
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub margin: Option<f64>,
    #[serde(default)]
    pub render: Option<f64>,
    #[serde(default)]
    pub keep_circuit: Option<f64>,
    #[serde(default)]
    pub circuit: Option<f64>,
}

/// Brick-tree LOD configuration for terrain.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainTree {
    #[serde(default)]
    pub root_level: Option<u32>,
    #[serde(default)]
    pub roots: Option<[i32; 3]>,
    #[serde(default)]
    pub detail: Option<f64>,
    #[serde(default)]
    pub near: Option<f64>,
}

/// Binary terrain grids loaded by `load_scene` (`heightmap.file` and `zones[].grid.file`), shared: a spec, its params and
/// each relief's params take them without a copy (copied, `test-landscape`'s tens of megabytes went with each column's relief,
/// and six threads made columns two and a half times slower than one).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResolvedGrids {
    pub heightmap: Option<Arc<[f32]>>,
    pub zone_grids: FxHashMap<String, Arc<[u8]>>,
    /// A relief the game gives (`TerrainSpec::give_relief`).
    pub given: Option<crate::map_tiles::Given>,
}

impl TerrainSpec {
    /// A relief the game gives in place of the scene's map, read tile by tile: its heights, and its zones beside the scene's. The scene's
    /// `heightmap` keeps its `shape`, its `outside` and its `roughness`.
    pub fn give_relief(&mut self, relief: Arc<dyn crate::map_tiles::GivenRelief>) -> Result<(), crate::error::SceneError> {
        let size = crate::map_tiles::MapTiles::new(Arc::clone(&relief))?.nodes();
        let of_scene: Vec<&str> = self.generator.params.get("zones").and_then(|z| z.as_array()).into_iter().flatten().filter_map(|z| z.get("id")?.as_str()).collect();
        for (i, rule) in self.scatter.iter().flatten().enumerate() {
            for zone in rule.zone.iter().chain(&rule.outside).chain(rule.density_zone.as_ref().map(|d| &d.zone)) {
                if !of_scene.contains(&zone.as_str()) && !relief.zones().contains(zone) {
                    let rule = rule.id.clone().unwrap_or_else(|| i.to_string());
                    return Err(crate::error::SceneError::validation(format!("terrain '{}', scatter[{rule}]: unknown terrain zone '{zone}'", self.id)));
                }
            }
        }
        let params = &mut self.generator.params;
        let mut map = serde_json::Map::new();
        for k in ["shape", "outside", "roughness"] {
            if let Some(v) = params.get("heightmap").and_then(|m| m.get(k)) {
                map.insert(k.into(), v.clone());
            }
        }
        map.insert("origin".into(), serde_json::json!(relief.extent()[0]));
        map.insert("step".into(), relief.step().into());
        map.insert("size".into(), serde_json::json!(size));
        map.insert("mode".into(), "replace".into());
        params.insert("heightmap".into(), map.into());
        self.resolved_grids.heightmap = None;
        self.land = Some(crate::map_tiles::Given(Arc::clone(&relief)));
        let relief = match &self.water {
            Some(w) => Arc::new(crate::fresh_water::Watered::new(relief, Arc::clone(w), [self.origin[0], self.origin[2]])) as Arc<dyn crate::map_tiles::GivenRelief>,
            None => relief,
        };
        self.resolved_grids.given = Some(crate::map_tiles::Given(relief));
        Ok(())
    }
}

/// Streamed terrain specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainSpec {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub smooth: Option<bool>,
    pub generator: GeneratorSpec,
    #[serde(default)]
    pub physics: Option<PhysicsSettings>,
    pub origin: [f64; 3],
    pub height: i32,
    #[serde(default)]
    pub blocks: Option<TerrainBlocks>,
    #[serde(default)]
    pub extent: Option<TerrainExtent>,
    #[serde(default)]
    pub stream: Option<TerrainStream>,
    #[serde(default)]
    pub tree: Option<TerrainTree>,
    #[serde(default)]
    pub band: Option<TerrainBand>,
    #[serde(default)]
    pub lod: Option<Value>,
    #[serde(default)]
    pub scatter: Option<Vec<ScatterRule>>,
    #[serde(default)]
    pub scatter_scale: Option<f64>,
    #[serde(default)]
    pub clearings: Option<Vec<Clearing>>,
    #[serde(default)]
    pub scatter_thin: Option<u32>,
    #[serde(default)]
    pub scatter_cover: Option<u32>,
    #[serde(default)]
    pub scatter_cover_least: Option<u32>,
    #[serde(default)]
    pub scatter_cover_cells: Option<u32>,
    #[serde(default)]
    pub scatter_cover_core: Option<f64>,
    #[serde(default)]
    pub scatter_memory: Option<f64>,
    #[serde(skip)]
    pub resolved_grids: ResolvedGrids,
    #[serde(skip)]
    pub models: ScatteredModels,
    #[serde(skip)]
    pub tints: ScatterTints,
    #[serde(skip)]
    pub made: TerrainMade,
    /// Its regions' palettes (`docs/architecture/palette.md`, step 2): in a zone, entries painted on a matter, with looks of their own.
    #[serde(default)]
    pub palettes: Option<Vec<RegionPaletteSpec>>,
    /// The byte each regional entry takes, by its name (`grass~0`, `leaves-clear~1`: its matter, what light does at it, its rank): past the
    /// scene's entries, and kept when a common entry or a regional one is added, for a save reads a cell's matter by its byte. None: they follow
    /// the scene's entries, moved by any one added before them.
    #[serde(default)]
    pub region_bytes: Option<std::collections::BTreeMap<String, u8>>,
    /// The fresh water the game gave its land (`LoadedScene::give_fresh_water`): no plant is sown in it but by a rule that is `in_water`.
    #[serde(skip)]
    pub water: Option<Arc<crate::fresh_water::WaterMap>>,
    /// The relief the game gave, as it gave it: `resolved_grids.given` has the water's zone with it.
    #[serde(skip)]
    pub land: Option<crate::map_tiles::Given>,
}

/// Structural attachment between two scene objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneAttachment {
    pub a: String,
    pub b: String,
    #[serde(default)]
    pub strength: Option<f64>,
    #[serde(default)]
    pub area: Option<f64>,
    #[serde(default)]
    pub support_a: Option<[f64; 3]>,
    #[serde(default)]
    pub support_b: Option<[f64; 3]>,
}

/// Owned serializable look reference or inline definition (`scene.palette[].look`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SceneLookSpec {
    Id(String),
    Index(u8),
    Inline(tp_voxel::LookDraft),
}

impl SceneLookSpec {
    pub fn as_look_spec(&self) -> LookSpec<'_> {
        match self {
            SceneLookSpec::Id(s) => LookSpec::Id(s.as_str()),
            SceneLookSpec::Index(i) => LookSpec::Index(*i),
            SceneLookSpec::Inline(d) => LookSpec::Inline(d.clone()),
        }
    }
}

/// Inline palette entry definition (`scene.palette[]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScenePaintEntry {
    pub id: String,
    pub matter: String,
    pub look: SceneLookSpec,
}

/// A region's palette: the entries its zone's rules and surfaces name, each painted on a matter (an entry of the scene) with a look of its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionPaletteSpec {
    pub zone: String,
    pub entries: Vec<ScenePaintEntry>,
}

/// Entry in `scene.palette`: either a library reference string or an inline paint definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScenePaletteItem {
    Ref(String),
    Inline(ScenePaintEntry),
}

/// Scene water configuration (Phase 18/23/27/30h).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneWater {
    #[serde(default)]
    pub sea: Option<SeaSpec>,
    #[serde(default)]
    pub lakes: Option<Vec<LakeSpec>>,
    #[serde(default)]
    pub cell: Option<f64>,
    #[serde(default)]
    pub manning: Option<f64>,
    #[serde(default)]
    pub infiltration: Option<f64>,
    #[serde(default)]
    pub sources: Option<Vec<WaterSourceSpec>>,
    #[serde(default)]
    pub drains: Option<Vec<WaterDrainSpec>>,
    #[serde(default)]
    pub rivers: Option<Vec<WaterRiverSpec>>,
    #[serde(default)]
    pub lava: Option<LavaSpec>,
    /// The colour of the clear water (the sea, the lakes), and of the rivers (`light.rs`).
    #[serde(default)]
    pub look: Option<WaterLookSpec>,
    #[serde(default)]
    pub river_look: Option<WaterLookSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeaSpec {
    pub level: f64,
    #[serde(default)]
    pub point: Option<[f64; 2]>,
    /// The foam at the foot of the rocks that stand in it, 0 (default) to 1.
    #[serde(default)]
    pub foam: Option<f64>,
    /// The ground it wets along its shore: darker (`docs/architecture/matters.md`).
    #[serde(default)]
    pub wet: Option<WetShoreSpec>,
}

/// The ground the sea keeps wet over its level, where its map has it (a hollow inland under that level stays dry).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct WetShoreSpec {
    /// How high it wets a wall (m), 0.05 to 10 (1); a third of it over flat ground.
    #[serde(default)]
    pub height: Option<f64>,
    /// How dark it makes it, 0 to 1 (0.7).
    #[serde(default)]
    pub strength: Option<f64>,
}

impl WetShoreSpec {
    /// What it may not ask for.
    pub fn check(&self) -> Result<(), String> {
        for (v, name, lo, hi) in [(self.height, "height", 0.05, 10.0), (self.strength, "strength", 0.0, 1.0)] {
            if let Some(v) = v.filter(|v| !(lo..=hi).contains(v)) {
                return Err(format!("wet.{name}: expected a number from {lo} to {hi}, got {v}"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LakeSpec {
    pub point: [f64; 2],
    pub level: f64,
    #[serde(default)]
    pub inflow: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaterSourceSpec {
    pub point: Vec<f64>,
    #[serde(default)]
    pub depth: Option<f64>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub rate: Option<f64>,
    #[serde(default)]
    pub jet: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaterDrainSpec {
    pub point: [f64; 2],
    #[serde(default)]
    pub rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaterRiverSpec {
    #[serde(default)]
    pub river: Option<usize>,
    #[serde(default)]
    pub depth: Option<f64>,
    #[serde(default)]
    pub rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LavaSpec {
    #[serde(default)]
    pub cell: Option<f64>,
    #[serde(default)]
    pub damping: Option<f64>,
    #[serde(default, rename = "yield")]
    pub yield_stress: Option<f64>,
    #[serde(default)]
    pub cool: Option<f64>,
    #[serde(default)]
    pub sources: Option<Vec<WaterSourceSpec>>,
}

/// Particle fluid volume attached to a container object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneFluid {
    #[serde(rename = "type")]
    pub kind: String,
    pub object: String,
    #[serde(default)]
    pub min: Option<[f64; 3]>,
    #[serde(default)]
    pub max: Option<[f64; 3]>,
    #[serde(default)]
    pub cylinder: Option<FluidCylinder>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FluidCylinder {
    pub center: Vec<f64>,
    pub radius: f64,
}

/// Target of a camera view: either an object ID or a world point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ViewTarget {
    Object(String),
    Point([f64; 3]),
}

/// Named camera viewpoint in a scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneView {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub accent: Option<String>,
    pub target: ViewTarget,
    #[serde(default)]
    pub distance: Option<f64>,
    #[serde(default)]
    pub yaw: Option<f64>,
    #[serde(default)]
    pub pitch: Option<f64>,
}

/// Interactive action exposed by a scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneAction {
    pub label: String,
    pub command: Value,
    #[serde(default)]
    pub toast: Option<String>,
}

/// Orbit camera initial state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraSpec {
    pub target: [f64; 3],
    pub distance: f64,
    pub yaw: f64,
    pub pitch: f64,
    #[serde(default)]
    pub max_distance: Option<f64>,
}

/// Walk-mode starting eye.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WalkSpec {
    pub eye: [f64; 3],
    #[serde(default)]
    pub label: Option<String>,
}

/// Player spawn point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayerSpec {
    pub spawn: [f64; 3],
}

/// `environment.smooth` union (`bool | number | "all"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SmoothSpec {
    Bool(bool),
    Level(u32),
    Mode(String),
}

/// `environment.colorBlend` union (`bool | "matter"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ColorBlendSpec {
    Bool(bool),
    Mode(String),
}

/// `environment.grass` union (`bool` | Phase 42.4 `TuftLook` | legacy grass settings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GrassSpec {
    Bool(bool),
    Tufts(Box<TuftLook>),
    Legacy(Value),
}

/// `environment.splat` union (`bool` | `SplatLook`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SplatSpec {
    Bool(bool),
    Custom(Box<SplatLook>),
}

/// Scene environment and rendering settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentSpec {
    #[serde(default)]
    pub sky: Option<[f64; 3]>,
    #[serde(default)]
    pub fog: Option<[f64; 3]>,
    #[serde(default)]
    pub fog_density: Option<f64>,
    #[serde(default)]
    pub far_distance: Option<f64>,
    #[serde(default)]
    pub view_distance: Option<f64>,
    #[serde(default)]
    pub fog_start: Option<f64>,
    #[serde(default)]
    pub smooth: Option<SmoothSpec>,
    #[serde(default)]
    pub smooth_planes: Option<bool>,
    #[serde(default)]
    pub fog_height: Option<f64>,
    #[serde(default)]
    pub fog_falloff: Option<f64>,
    #[serde(default)]
    pub fog_height_density: Option<f64>,
    #[serde(default)]
    pub scatter: Option<f64>,
    #[serde(default)]
    pub scatter_g: Option<f64>,
    #[serde(default)]
    pub haze: Option<f64>,
    #[serde(default)]
    pub weather: Option<Value>,
    #[serde(default)]
    pub grass: Option<GrassSpec>,
    #[serde(default)]
    pub foliage: Option<FoliageLook>,
    #[serde(default)]
    pub variation: Option<f64>,
    #[serde(default)]
    pub splat: Option<SplatSpec>,
    #[serde(default)]
    pub style: Option<StyleChoice>,
    #[serde(default)]
    pub color_blend: Option<ColorBlendSpec>,
    #[serde(default)]
    pub sun_map_world: Option<f64>,
    /// The strength and colours of the sun and of the sky, the sun's course (`light.rs`).
    #[serde(default)]
    pub light: Option<LightSpec>,
    /// The image's exposure and curve.
    #[serde(default)]
    pub tone: Option<ToneSpec>,
    #[serde(flatten)]
    pub extra: FxHashMap<String, Value>,
}

/// World-level physics and fracture settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSettings {
    #[serde(default)]
    pub kill_depth: Option<f64>,
    #[serde(default)]
    pub fragment_budget: Option<u32>,
    #[serde(default)]
    pub piece_boxes: Option<u32>,
    #[serde(default)]
    pub fracture_pieces: Option<u32>,
    #[serde(default)]
    pub fracture_bodies: Option<u32>,
    #[serde(default)]
    pub fracture_chunks: Option<u32>,
    #[serde(default)]
    pub blast_pieces: Option<u32>,
    #[serde(default)]
    pub blast_bodies: Option<u32>,
    #[serde(default)]
    pub crater_lean: Option<f64>,
    #[serde(default)]
    pub knock_spin: Option<f64>,
    #[serde(default)]
    pub speed_most: Option<f64>,
    #[serde(default)]
    pub spin_most: Option<f64>,
    #[serde(default)]
    pub regional_islands: Option<u32>,
    #[serde(default)]
    pub island_step: Option<f64>,
    #[serde(default)]
    pub regional_fractures: Option<u32>,
    #[serde(default)]
    pub blast_split: Option<u32>,
    #[serde(default)]
    pub fracture_boxes: Option<u32>,
    #[serde(default)]
    pub structure: Option<Value>,
    #[serde(default)]
    pub bounds: Option<Value>,
    #[serde(default)]
    pub settle: Option<Value>,
    #[serde(default)]
    pub granular: Option<bool>,
}

fn deserialize_opt_detail<'de, D>(de: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(de)?;
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        // Tolerates legacy indexed char maps (e.g. demo.json's `{ "0": "D", ... }`).
        Some(Value::Object(map)) => {
            let mut pairs: Vec<(usize, String)> = map
                .into_iter()
                .filter_map(|(k, v)| Some((k.parse::<usize>().ok()?, v.as_str()?.to_string())))
                .collect();
            pairs.sort_by_key(|(i, _)| *i);
            let joined: String = pairs.into_iter().map(|(_, s)| s).collect();
            Ok(Some(joined))
        }
        Some(other) => Ok(Some(other.to_string())),
    }
}

/// Complete `voxel-scene/1` description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneDescription {
    pub format: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_detail")]
    pub detail: Option<String>,
    pub seed: i32,
    #[serde(default)]
    pub imports: Option<Vec<String>>,
    #[serde(default)]
    pub prefabs: FxHashMap<String, Prefab>,
    #[serde(default)]
    pub world: Option<WorldSettings>,
    #[serde(default)]
    pub environment: Option<EnvironmentSpec>,
    #[serde(default)]
    pub camera: Option<CameraSpec>,
    #[serde(default)]
    pub walk: Option<WalkSpec>,
    #[serde(default)]
    pub player: Option<PlayerSpec>,
    #[serde(default)]
    pub terrain: Option<TerrainSpec>,
    pub objects: Vec<SceneObject>,
    #[serde(default)]
    pub attachments: Option<Vec<SceneAttachment>>,
    #[serde(default)]
    pub joints: Option<Vec<Value>>,
    #[serde(default)]
    pub palette: Option<Vec<ScenePaletteItem>>,
    #[serde(default)]
    pub fluids: Option<Vec<SceneFluid>>,
    #[serde(default)]
    pub water: Option<SceneWater>,
    /// The fresh water a game gives its land (`LoadedScene::give_fresh_water`).
    #[serde(skip)]
    pub fresh_water: Option<Arc<crate::fresh_water::FreshWater>>,
    #[serde(default)]
    pub models: Option<Vec<Value>>,
    /// Its models' data by id, read by `load_scene` (`models::resolve_models`).
    #[serde(skip)]
    pub model_data: FxHashMap<String, std::sync::Arc<crate::models::ModelData>>,
    /// Its models with a palette of their own, in order, each with its colours: the scene's entry of that name, or one of its own
    /// (`models::own`).
    #[serde(skip)]
    pub own_palettes: Vec<(String, Vec<ScenePaletteItem>)>,
    #[serde(default)]
    pub actors: Option<Vec<Value>>,
    #[serde(default)]
    pub views: Option<Vec<SceneView>>,
    #[serde(default)]
    pub actions: Option<Vec<SceneAction>>,
}

/// Imported prefab & palette library (`scenes/prefabs/*.json`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefabLibrary {
    #[serde(default)]
    pub prefabs: FxHashMap<String, Prefab>,
    #[serde(default)]
    pub palette: Vec<ScenePaintEntry>,
}

/// Entry of `scenes/index.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneEntry {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub detail: Option<String>,
}
