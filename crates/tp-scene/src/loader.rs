//! Scene loading, prefab/palette library resolution, binary grid loading, full `voxel-scene/1`
//! validation, object instantiation, anchor mating, and deterministic FNV-1a voxel fingerprinting
//! (`scene.ts` and `tests/scene-fingerprint.mjs` parity).

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use tp_math::{DQuat, DVec3, IVec3, hypot3, yaw_dquat};
use tp_voxel::{
    MaterialRef, Palette, SparseVolume, VOXEL, VerticalHull, VoxelGenerator, vertical_hull,
};

use crate::asset::AssetSource;
use crate::error::SceneError;
use crate::format::{
    GrassSpec, ObjectMode, PlaceMode, Placement, Prefab, PrefabLibrary, SCENE_FORMAT,
    SceneDescription, SceneEntry, SceneObject, ScenePaintEntry, ScenePaletteItem, TerrainSpec,
};
use crate::fronds::validate_foliage;
use crate::geometry::{ObjectDocument, validate_geometry};
use crate::light::{validate_light, validate_sea, validate_tone, validate_water_look};
use crate::procedural::{
    BuiltGenerator, GeneratorContext, create_generator, generator_default_size, is_known_generator,
    is_scalable_generator,
};
use crate::scatter::{TerrainChunkJob, place_on_surface};
use crate::style::validate_style;
use crate::tufts::validate_tufts;

/// Weather preset names accepted by `environment.weather.preset` (`weather.ts:WEATHER_PRESETS`).
pub const WEATHER_PRESETS: &[&str] = &[
    "clear",
    "hazy",
    "cloudy",
    "overcast",
    "grey",
    "drizzle",
    "rain",
    "shower",
    "downpour",
    "snow",
    "blizzard",
    "storm",
];

// ============================================================================
// Path & identifier validators (regex-free, zero extra deps)
// ============================================================================

fn is_valid_scene_id(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn is_valid_import_path(s: &str) -> bool {
    if s.contains("..") {
        return false;
    }
    let Some(stem) = s.strip_suffix(".json") else {
        return false;
    };
    let mut chars = stem.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '/' || c == '-')
}

fn is_valid_grid_path(s: &str) -> bool {
    if s.contains("..") {
        return false;
    }
    let Some(stem) = s.strip_suffix(".bin") else {
        return false;
    };
    let mut chars = stem.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == '/' || c == '-' || c == '.'
        })
}

// Imported model colours keep their model's spelling, including underscores.
fn is_valid_palette_id(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '+' | '-' | '_'))
}

fn is_valid_lower_id(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn finite4(v: [f64; 4]) -> bool {
    v.iter().all(|x| x.is_finite())
}

// ============================================================================
// Anchor frame & mating math (shared with tp-sdk)
// ============================================================================

/// A resolved anchor frame in metres (local or world space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorFrame {
    pub position: [f64; 3],
    pub axis: [f64; 3],
    pub up: [f64; 3],
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = hypot3(v[0], v[1], v[2]);
    if l > 0.0 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn up_of(axis: [f64; 3], up: Option<[f64; 3]>) -> [f64; 3] {
    let u = up.unwrap_or_else(|| {
        if axis[1].abs() > 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        }
    });
    let d = dot3(u, axis);
    let p = [u[0] - axis[0] * d, u[1] - axis[1] * d, u[2] - axis[2] * d];
    if hypot3(p[0], p[1], p[2]) > 1e-9 {
        normalize3(p)
    } else if axis[0].abs() < 0.9 {
        normalize3(cross3(axis, [1.0, 0.0, 0.0]))
    } else {
        normalize3(cross3(axis, [0.0, 0.0, 1.0]))
    }
}

/// Resolve all declared anchors of a `voxel-object` document into metres at `scale`.
pub fn document_anchors(doc: &ObjectDocument, scale: f64) -> FxHashMap<String, AnchorFrame> {
    let mut out = FxHashMap::default();
    for (name, a) in &doc.anchors {
        let axis = normalize3(a.axis.unwrap_or([0.0, 1.0, 0.0]));
        let up = up_of(axis, a.up.map(normalize3));
        out.insert(
            name.clone(),
            AnchorFrame {
                position: [
                    a.position[0] * scale * VOXEL,
                    a.position[1] * scale * VOXEL,
                    a.position[2] * scale * VOXEL,
                ],
                axis,
                up,
            },
        );
    }
    out
}

fn turn_frame(x: [f64; 3], y: [f64; 3], x2: [f64; 3], y2: [f64; 3]) -> DQuat {
    let z = cross3(x, y);
    let z2 = cross3(x2, y2);
    let mut m = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = x2[r] * x[c] + y2[r] * y[c] + z2[r] * z[c];
        }
    }
    let t = m[0][0] + m[1][1] + m[2][2];
    let q = if t > 0.0 {
        let s = 2.0 * (t + 1.0).sqrt();
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            s * 0.25,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = 2.0 * (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt();
        [
            s * 0.25,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = 2.0 * (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt();
        [
            (m[0][1] + m[1][0]) / s,
            s * 0.25,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = 2.0 * (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt();
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            s * 0.25,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    DQuat::from_xyzw(q[0], q[1], q[2], q[3]).normalize()
}

/// Compute `(position, rotation)` so that local anchor `mine` mates against world anchor `target`
/// (positions coincide, axes anti-parallel, ups aligned).
pub fn mate_pose(target: &AnchorFrame, mine: &AnchorFrame) -> ([f64; 3], DQuat) {
    let neg_axis = [-target.axis[0], -target.axis[1], -target.axis[2]];
    let rot = turn_frame(mine.axis, mine.up, neg_axis, target.up);
    let r_pos = rot * DVec3::from_array(mine.position);
    let pos = [
        target.position[0] - r_pos.x,
        target.position[1] - r_pos.y,
        target.position[2] - r_pos.z,
    ];
    (pos, rot)
}

// ============================================================================
// LoadedScene & Scene Loading
// ============================================================================

/// A fully resolved, validated scene paired with its own populated [`Palette`].
#[derive(Debug, Clone)]
pub struct LoadedScene {
    pub description: SceneDescription,
    pub palette: Palette,
    /// Its objects' volumes once made ([`materialize_all`]): the renderer's and the world's the same, made once.
    pub volumes: VolumeCache,
}

/// Scene objects' volumes by id, made once for whoever builds the scene's objects (shared by the clones of a [`LoadedScene`]).
/// Then a variant's reduced cells, and who is making volumes ([`materialize_all`]).
#[derive(Debug, Clone, Default)]
pub struct VolumeCache(Arc<std::sync::Mutex<FxHashMap<String, Arc<SparseVolume>>>>, Arc<std::sync::Mutex<FxHashMap<String, Arc<crate::scatter::VariantCells>>>>, Arc<std::sync::Mutex<()>>);

impl VolumeCache {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn holds(&self, id: &str) -> bool {
        self.0.lock().is_ok_and(|m| m.contains_key(id))
    }

    /// The volume of `id`, if it is made.
    pub(crate) fn held(&self, id: &str) -> Option<Arc<SparseVolume>> {
        self.0.lock().ok().and_then(|m| m.get(id).cloned())
    }

    /// A variant's reduced cells, if a job of the scene made them: each made them again, and held them, 22 MB a variant of a tree of 15 m.
    pub(crate) fn level(&self, id: &str) -> Option<Arc<crate::scatter::VariantCells>> {
        self.1.lock().ok().and_then(|m| m.get(id).cloned())
    }

    /// Those cells made, for the scene's other jobs (the first kept).
    pub(crate) fn keep_level(&self, id: String, cells: Arc<crate::scatter::VariantCells>) -> Arc<crate::scatter::VariantCells> {
        match self.1.lock() {
            Ok(mut m) => Arc::clone(m.entry(id).or_insert(cells)),
            Err(_) => cells,
        }
    }

    /// The volume of `id`, made by `make` the first time (outside the lock: two threads asking at once may both make it, the first kept).
    pub(crate) fn get_or_make(&self, id: &str, make: impl FnOnce() -> SparseVolume) -> Arc<SparseVolume> {
        if let Some(v) = self.held(id) {
            return v;
        }
        let made = Arc::new(make());
        match self.0.lock() {
            Ok(mut m) => Arc::clone(m.entry(id.to_string()).or_insert(made)),
            Err(_) => made,
        }
    }
}

/// Read `index.json` from an [`AssetSource`].
pub fn list_scenes(source: &dyn AssetSource) -> Result<Vec<SceneEntry>, SceneError> {
    let text = source.read_text("index.json")?;
    serde_json::from_str(&text).map_err(|source| SceneError::Json {
        path: "index.json".into(),
        source,
    })
}

/// Load, resolve imports & binary terrain grids, populate the scene palette, and validate a scene.
pub fn load_scene(id: &str, source: &dyn AssetSource) -> Result<LoadedScene, SceneError> {
    load_scene_with(id, source, Palette::new())
}

/// [`load_scene`] on a palette a game's setup already extended (`tp_voxel::Setup::palette`, `runSetup` before the scene): its matters
/// can be named by the scene and its models, its entries come before the scene's (their indices the same in every world of the game).
pub fn load_scene_with(id: &str, source: &dyn AssetSource, base: Palette) -> Result<LoadedScene, SceneError> {
    if !is_valid_scene_id(id) {
        return Err(SceneError::validation(format!("invalid scene id: '{id}'")));
    }
    let path = format!("{id}.json");
    let text = source.read_text(&path)?;
    // (through a JSON value first: a key given twice in an object keeps its last value, as `JSON.parse` does; a struct refuses it,
    // and Snowxel's hamlet has one)
    let value: Value = serde_json::from_str(&text).map_err(|source| SceneError::Json {
        path: path.clone(),
        source,
    })?;
    let mut desc: SceneDescription = serde_json::from_value(value).map_err(|source| SceneError::Json {
        path: path.clone(),
        source,
    })?;

    // Resolve imported prefab & palette libraries.
    let mut prefabs: FxHashMap<String, Prefab> = FxHashMap::default();
    let mut offered_palette: FxHashMap<String, ScenePaintEntry> = FxHashMap::default();
    if let Some(imports) = desc.imports.take() {
        for imp_path in imports {
            if !is_valid_import_path(&imp_path) {
                return Err(SceneError::validation(format!(
                    "invalid scene import path: '{imp_path}'"
                )));
            }
            let lib_text = source.read_text(&imp_path)?;
            let lib: PrefabLibrary =
                serde_json::from_str(&lib_text).map_err(|source| SceneError::Json {
                    path: imp_path.clone(),
                    source,
                })?;
            for (k, v) in lib.prefabs {
                prefabs.insert(k, v);
            }
            for entry in lib.palette {
                offered_palette.entry(entry.id.clone()).or_insert(entry);
            }
        }
    }
    for (k, v) in std::mem::take(&mut desc.prefabs) {
        prefabs.insert(k, v);
    }
    desc.prefabs = prefabs;
    desc.id = Some(id.to_string());

    // Resolve string palette references against imported libraries.
    if let Some(items) = desc.palette.take() {
        let mut resolved_items = Vec::with_capacity(items.len());
        for item in items {
            match item {
                ScenePaletteItem::Inline(entry) => {
                    resolved_items.push(ScenePaletteItem::Inline(entry));
                }
                ScenePaletteItem::Ref(ref_id) => {
                    let found = offered_palette.get(&ref_id).cloned().ok_or_else(|| {
                        SceneError::validation(format!(
                            "palette entry '{ref_id}' is not offered by any imported library"
                        ))
                    })?;
                    resolved_items.push(ScenePaletteItem::Inline(found));
                }
            }
        }
        desc.palette = Some(resolved_items);
    }

    // Resolve external binary terrain grids (`heightmap.file`, `zones[].grid.file`).
    resolve_grids(&mut desc, source)?;

    // Read the scene's models and write them into it: palette entries, objects, actors' parts.
    crate::models::resolve_models_on(&mut desc, source, &base)?;
    if let Some(t) = desc.terrain.as_mut().filter(|t| t.scatter.is_some()) {
        t.models = crate::format::ScatteredModels(std::sync::Arc::new(desc.model_data.clone()));
    }

    // Build an owned Palette and validate the scene against it.
    let mut palette = base;
    apply_scene_palette(&desc, &mut palette)?;
    if let Some(t) = desc.terrain.as_mut() {
        crate::plants::write_tints(t, desc.seed, &mut palette, &desc.prefabs)?;
    }
    validate_scene(&desc, &palette)?;

    Ok(LoadedScene {
        description: desc,
        palette,
        volumes: VolumeCache::default(),
    })
}

/// Resolve `heightmap.file` (little-endian `f32`) and `zones[].grid.file` (`u8`) beside the scene.
pub fn resolve_grids(
    desc: &mut SceneDescription,
    source: &dyn AssetSource,
) -> Result<(), SceneError> {
    let Some(ref mut terrain) = desc.terrain else {
        return Ok(());
    };
    let params = &terrain.generator.params;
    if let Some(hm) = params.get("heightmap").and_then(Value::as_object) {
        if hm.get("heights").is_none() {
            if let Some(file) = hm.get("file").and_then(Value::as_str) {
                if !is_valid_grid_path(file) {
                    return Err(SceneError::validation(format!(
                        "invalid terrain heightmap file path: '{file}'"
                    )));
                }
                let bytes = source.read_bytes(file)?;
                if bytes.len() % 4 != 0 {
                    return Err(SceneError::validation(format!(
                        "terrain heightmap.file '{file}': byte length must be a multiple of 4"
                    )));
                }
                let floats: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                terrain.resolved_grids.heightmap = Some(floats.into());
            }
        }
    }
    if let Some(zones) = params.get("zones").and_then(Value::as_array) {
        for z in zones {
            let Some(zobj) = z.as_object() else {
                continue;
            };
            let Some(zid) = zobj.get("id").and_then(Value::as_str) else {
                continue;
            };
            let Some(grid) = zobj.get("grid").and_then(Value::as_object) else {
                continue;
            };
            if grid.get("values").is_some() {
                continue;
            }
            if let Some(file) = grid.get("file").and_then(Value::as_str) {
                if !is_valid_grid_path(file) {
                    return Err(SceneError::validation(format!(
                        "invalid terrain zone grid file path: '{file}'"
                    )));
                }
                let bytes = source.read_bytes(file)?;
                terrain.resolved_grids.zone_grids.insert(zid.to_string(), bytes.into());
            }
        }
    }
    Ok(())
}

/// Register all scene palette entries into `palette` in deterministic order.
pub fn apply_scene_palette(
    desc: &SceneDescription,
    palette: &mut Palette,
) -> Result<(), SceneError> {
    if let Some(ref items) = desc.palette {
        if items.len() > crate::models::own::SCENE_ENTRIES {
            return Err(SceneError::validation(format!(
                "scene palette may contain at most 200 entries ({}: the scene's own and those of the models its terrain holds; the others have palettes of their own)",
                items.len()
            )));
        }
        apply_paints(items, palette)?;
    }
    if let Some(regions) = desc.terrain.as_ref().and_then(|t| t.palettes.as_deref()) {
        let pinned = desc.terrain.as_ref().and_then(|t| t.region_bytes.as_ref());
        crate::models::own::apply_regions(regions, pinned, palette)?;
    }
    for (id, colours) in &desc.own_palettes {
        let own = crate::models::own::own_palette(id, colours, palette)?;
        palette.put_own(own).map_err(|e| SceneError::validation(format!("model {id}: palette: {e}")))?;
    }
    Ok(())
}

/// Painted entries defined in `palette`, in their order (a scene's, or a model's added to a running world).
pub fn apply_paints(items: &[ScenePaletteItem], palette: &mut Palette) -> Result<(), SceneError> {
    for item in items {
        let entry = match item {
            ScenePaletteItem::Inline(e) => e,
            ScenePaletteItem::Ref(id) => {
                return Err(SceneError::validation(format!(
                    "unresolved palette reference '{id}'"
                )));
            }
        };
        if !is_valid_palette_id(&entry.id) {
            return Err(SceneError::validation(format!(
                "palette entry id must match [a-z0-9][a-z0-9+_-]*: '{}'",
                entry.id
            )));
        }
        palette
            .define_paint(
                MaterialRef::Id(&entry.matter),
                entry.look.as_look_spec(),
                Some(&entry.id),
            )
            .map_err(|e| {
                SceneError::validation(format!("palette '{}': {e}", entry.id))
            })?;
    }
    Ok(())
}

// ============================================================================
// Scene Validation (`validateScene` & `validateTerrain` parity)
// ============================================================================

/// Validate a resolved scene description against its populated palette.
pub fn validate_scene(desc: &SceneDescription, palette: &Palette) -> Result<(), SceneError> {
    if desc.format != SCENE_FORMAT {
        return Err(SceneError::validation(format!(
            "expected scene format '{SCENE_FORMAT}', got '{}'",
            desc.format
        )));
    }
    if desc.objects.is_empty() {
        return Err(SceneError::validation("scene has an empty objects list"));
    }

    if let Some(ref env) = desc.environment {
        if let Some(ref weather) = env.weather {
            let wobj = weather
                .as_object()
                .ok_or_else(|| SceneError::validation("environment.weather must be an object"))?;
            if let Some(events) = wobj.get("events") {
                if !events.is_array() {
                    return Err(SceneError::validation(
                        "environment.weather.events must be an array",
                    ));
                }
            }
            if let Some(preset) = wobj.get("preset") {
                let p = preset.as_str().ok_or_else(|| {
                    SceneError::validation("environment.weather.preset must be a string")
                })?;
                if !WEATHER_PRESETS.contains(&p) {
                    return Err(SceneError::validation(format!(
                        "environment.weather.preset: unknown preset '{p}'"
                    )));
                }
            }
        }
        if let Some(ref style) = env.style {
            validate_style(style).map_err(|e| SceneError::validation(format!("style: {e}")))?;
        }
        if let Some(GrassSpec::Tufts(ref tufts)) = env.grass {
            validate_tufts(tufts)
                .map_err(|e| SceneError::validation(format!("environment.grass: {e}")))?;
        }
        if let Some(ref foliage) = env.foliage {
            let scatter_ids: Vec<&str> = desc
                .terrain
                .as_ref()
                .and_then(|t| t.scatter.as_ref())
                .map(|list| list.iter().filter_map(|r| r.id.as_deref()).collect())
                .unwrap_or_default();
            validate_foliage(foliage, &scatter_ids)
                .map_err(|e| SceneError::validation(format!("environment.foliage: {e}")))?;
        }
        if let Some(ref light) = env.light {
            validate_light(light).map_err(|e| SceneError::validation(format!("environment.light: {e}")))?;
        }
        if let Some(ref tone) = env.tone {
            validate_tone(tone).map_err(|e| SceneError::validation(format!("environment.tone: {e}")))?;
        }
    }
    if let Some(ref water) = desc.water {
        if let Some(ref sea) = water.sea {
            validate_sea(sea).map_err(|e| SceneError::validation(format!("water.sea: {e}")))?;
            if let Some(ref wet) = sea.wet {
                wet.check().map_err(|e| SceneError::validation(format!("water.sea: {e}")))?;
            }
        }
        for (name, look) in [("look", &water.look), ("riverLook", &water.river_look)] {
            if let Some(look) = look {
                validate_water_look(look).map_err(|e| SceneError::validation(format!("water.{name}: {e}")))?;
            }
        }
    }

    // Validate every voxel-object document prefab.
    for (name, prefab) in &desc.prefabs {
        if let Prefab::Document(doc) = prefab {
            validate_geometry(doc, &format!("prefabs.{name}"), Some(palette))?;
        }
    }

    if let Some(ref terrain) = desc.terrain {
        validate_terrain(terrain, &desc.prefabs, palette)?;
    }

    let mut ids: FxHashSet<&str> = FxHashSet::default();
    let mut supports: FxHashSet<&str> = FxHashSet::default();
    if let Some(ref t) = desc.terrain {
        supports.insert(t.id.as_str());
    }
    let all_obj_ids: FxHashSet<&str> = desc.objects.iter().map(|o| o.id.as_str()).collect();

    for o in &desc.objects {
        let w = format!("object '{}'", o.id);
        if o.id.is_empty() || ids.contains(o.id.as_str()) {
            return Err(SceneError::validation(format!(
                "{w}: missing or duplicate id"
            )));
        }
        if o.id.contains(':') {
            return Err(SceneError::validation(format!(
                "{w}: ':' is reserved for internal objects"
            )));
        }
        if supports.contains(o.id.as_str()) {
            return Err(SceneError::validation(format!(
                "{w}: id collides with terrain"
            )));
        }
        ids.insert(o.id.as_str());
        supports.insert(o.id.as_str());

        // (a model's object carries the `model` generator `resolve_models` gave it)
        let resolved = o.generator.as_ref().is_some_and(|g| g.kind == "model");
        let sources = o.generator.is_some() as u8
            + o.prefab.is_some() as u8
            + (o.model.is_some() && !resolved) as u8;
        if sources != 1 {
            return Err(SceneError::validation(format!(
                "{w}: expected exactly one of generator, prefab, or model"
            )));
        }
        if let Some(ref pf) = o.prefab {
            if !desc.prefabs.contains_key(pf) {
                return Err(SceneError::UnknownPrefab(pf.clone()));
            }
        }
        if let Some(ref g) = o.generator {
            if !is_known_generator(&g.kind) {
                return Err(SceneError::UnknownGenerator(g.kind.clone()));
            }
        }
        if !finite3(o.position) {
            return Err(SceneError::validation(format!(
                "{w}: finite [x, y, z] position required"
            )));
        }
        if let Some(dims) = o.dims {
            if !dims.iter().all(|&n| (1..=1024).contains(&n)) {
                return Err(SceneError::validation(format!(
                    "{w}: dims must be integers in 1..=1024"
                )));
            }
        }
        if let Some(rot) = o.rotation {
            if !finite4(rot) {
                return Err(SceneError::validation(format!(
                    "{w}: finite [x, y, z, w] rotation required"
                )));
            }
        }
        let mode = o.mode.unwrap_or(ObjectMode::Rigid);
        if o.regional == Some(true) {
            let is_doc = o
                .prefab
                .as_deref()
                .and_then(|p| desc.prefabs.get(p))
                .is_some_and(Prefab::is_document);
            if mode != ObjectMode::Static || !is_doc {
                return Err(SceneError::validation(format!(
                    "{w}: regional is only valid for a STATIC voxel-object prefab"
                )));
            }
            if let Some(pl) = o.placement {
                if pl != Placement::Overlay {
                    return Err(SceneError::validation(format!(
                        "{w}: regional objects cannot use replace or preserve placement"
                    )));
                }
            }
        }
        if let Some(ref sup) = o.place_on {
            let is_terrain = desc.terrain.as_ref().is_some_and(|t| t.id == *sup);
            if !is_terrain && !all_obj_ids.contains(sup.as_str()) {
                return Err(SceneError::validation(format!(
                    "{w}: unknown placeOn support '{sup}'"
                )));
            }
        }
        if let Some(ref rel) = o.relative_to {
            if rel == &o.id || !ids.contains(rel.as_str()) {
                return Err(SceneError::validation(format!(
                    "{w}: relativeTo must reference an earlier object"
                )));
            }
            if o.place_on.is_some() {
                return Err(SceneError::validation(format!(
                    "{w}: relativeTo and placeOn are mutually exclusive"
                )));
            }
        }
        if o.placement.is_some() {
            if o.place_on.is_none() {
                return Err(SceneError::validation(format!(
                    "{w}: placement requires placeOn"
                )));
            }
            if let Some(rot) = o.rotation {
                if rot[0].abs() > 1e-6 || rot[2].abs() > 1e-6 {
                    return Err(SceneError::validation(format!(
                        "{w}: placement requires yaw-only rotation"
                    )));
                }
            }
        }
        if let Some(sc) = o.scale {
            if !(o.prefab.is_some() && sc.is_finite() && sc > 0.0 && sc <= 16.0) {
                return Err(SceneError::validation(format!(
                    "{w}: scale must be in (0, 16] and only used with prefab"
                )));
            }
        }
        if let Some(ref phys) = o.physics {
            if let Some(b) = phys.box_budget {
                if !(1..=4096).contains(&b) {
                    return Err(SceneError::validation(format!(
                        "{w}: physics.boxBudget must be in 1..=4096"
                    )));
                }
            }
        }
        if o.vehicle.is_some() && mode != ObjectMode::Rigid {
            return Err(SceneError::validation(format!(
                "{w}: vehicle is only valid for RIGID objects"
            )));
        }
        if let Some(vel) = o.velocity {
            if mode != ObjectMode::Rigid {
                return Err(SceneError::validation(format!(
                    "{w}: velocity is only valid for RIGID objects"
                )));
            }
            if !vel.iter().all(|v| v.is_finite() && v.abs() <= 400.0) {
                return Err(SceneError::validation(format!(
                    "{w}: velocity components must be within +-400 m/s"
                )));
            }
        }
        if o.motion.is_some() && mode != ObjectMode::Kinematic {
            return Err(SceneError::validation(format!(
                "{w}: motion is only valid for KINEMATIC objects"
            )));
        }
        if mode == ObjectMode::Kinematic && (o.placement.is_some() || o.regional == Some(true)) {
            return Err(SceneError::validation(format!(
                "{w}: KINEMATIC objects cannot have placement or regional"
            )));
        }
        if let Some(ref att) = o.attach_to {
            if att.object == o.id || !ids.contains(att.object.as_str()) {
                return Err(SceneError::validation(format!(
                    "{w}: attachTo.object must reference an earlier object"
                )));
            }
            if o.place_on.is_some() || o.relative_to.is_some() {
                return Err(SceneError::validation(format!(
                    "{w}: attachTo, placeOn, and relativeTo are mutually exclusive"
                )));
            }
            let target = desc.objects.iter().find(|p| p.id == att.object).unwrap();
            let target_doc = target
                .prefab
                .as_deref()
                .and_then(|p| desc.prefabs.get(p))
                .and_then(Prefab::as_document);
            let self_doc = o
                .prefab
                .as_deref()
                .and_then(|p| desc.prefabs.get(p))
                .and_then(Prefab::as_document);
            if !target_doc.is_some_and(|d| d.anchors.contains_key(&att.anchor)) {
                return Err(SceneError::validation(format!(
                    "{w}: target '{}' has no anchor '{}'",
                    att.object, att.anchor
                )));
            }
            if !self_doc.is_some_and(|d| d.anchors.contains_key(&att.at)) {
                return Err(SceneError::validation(format!(
                    "{w}: document has no anchor '{}'",
                    att.at
                )));
            }
        }
        let mat_id = o.material.as_deref().unwrap_or("steel");
        palette.material_index(MaterialRef::Id(mat_id))?;
    }

    for a in desc.attachments.as_deref().unwrap_or(&[]) {
        if !ids.contains(a.a.as_str()) || !ids.contains(a.b.as_str()) {
            return Err(SceneError::validation(format!(
                "attachment {} - {}: unknown object",
                a.a, a.b
            )));
        }
    }
    for f in desc.fluids.as_deref().unwrap_or(&[]) {
        if f.kind != "water" {
            return Err(SceneError::validation(format!(
                "unknown fluid type '{}'",
                f.kind
            )));
        }
        if !ids.contains(f.object.as_str()) {
            return Err(SceneError::validation(format!(
                "fluid references unknown object '{}'",
                f.object
            )));
        }
    }
    for v in desc.views.as_deref().unwrap_or(&[]) {
        if let crate::format::ViewTarget::Object(ref target) = v.target {
            if !ids.contains(target.as_str()) {
                return Err(SceneError::validation(format!(
                    "view '{}': unknown target object '{target}'",
                    v.id
                )));
            }
        }
    }

    Ok(())
}

pub fn validate_terrain(
    t: &TerrainSpec,
    prefabs: &FxHashMap<String, Prefab>,
    palette: &Palette,
) -> Result<(), SceneError> {
    let w = format!("terrain '{}'", t.id);
    if !is_valid_lower_id(&t.id) {
        return Err(SceneError::validation(format!(
            "{w}: lowercase identifier required"
        )));
    }
    if !is_known_generator(&t.generator.kind) {
        return Err(SceneError::UnknownGenerator(t.generator.kind.clone()));
    }
    if !is_scalable_generator(&t.generator.kind) {
        return Err(SceneError::validation(format!(
            "{w}: generator '{}' is not scalable for brick-tree LOD",
            t.generator.kind
        )));
    }
    if !finite3(t.origin) {
        return Err(SceneError::validation(format!(
            "{w}: finite [x, y, z] origin required"
        )));
    }
    if !(16..=4096).contains(&t.height) {
        return Err(SceneError::validation(format!(
            "{w}: height must be integer in 16..=4096"
        )));
    }
    if let Some(ref ext) = t.extent {
        if ext.min[0] >= ext.max[0] || ext.min[1] >= ext.max[1] {
            return Err(SceneError::validation(format!(
                "{w}: extent min must be strictly less than max"
            )));
        }
    }
    if let Some(ref band) = t.band {
        let d = band.depth.unwrap_or(0);
        let h = band.headroom.unwrap_or(0);
        if d < 0 || d >= t.height || h < 0 {
            return Err(SceneError::validation(format!(
                "{w}: invalid band depth/headroom"
            )));
        }
    }
    if let Some(ref blocks) = t.blocks {
        let d = blocks.depth.unwrap_or(0);
        let h = blocks.headroom.unwrap_or(0);
        if t.height % 64 != 0 || d < 0 || d >= t.height || h < 0 || h >= t.height {
            return Err(SceneError::validation(format!(
                "{w}: blocks requires height multiple of 64 and depth/headroom < height"
            )));
        }
    }
    let radius = t.stream.as_ref().and_then(|s| s.radius).unwrap_or(6.0);
    if !(radius.is_finite() && radius > 0.0 && radius <= 64.0) {
        return Err(SceneError::validation(format!(
            "{w}: stream.radius must be in (0, 64]"
        )));
    }
    palette.material_index(MaterialRef::Id(t.material.as_deref().unwrap_or("sand")))?;

    if let Some(sc) = t.scatter_scale {
        if !(sc.is_finite() && (0.0..=16.0).contains(&sc)) {
            return Err(SceneError::validation(format!(
                "{w}: scatterScale must be in 0..=16"
            )));
        }
    }
    if let Some(v) = t.scatter_thin {
        if !(3..=9).contains(&v) {
            return Err(SceneError::validation(format!(
                "{w}: scatterThin must be in 3..=9"
            )));
        }
    }
    if let Some(v) = t.scatter_cover {
        if !(3..=11).contains(&v) {
            return Err(SceneError::validation(format!(
                "{w}: scatterCover must be in 3..=11"
            )));
        }
    }
    if let Some(v) = t.scatter_cover_least {
        if !(1..=255).contains(&v) {
            return Err(SceneError::validation(format!(
                "{w}: scatterCoverLeast must be in 1..=255"
            )));
        }
    }
    if let Some(v) = t.scatter_cover_cells {
        if !(1..=16).contains(&v) {
            return Err(SceneError::validation(format!(
                "{w}: scatterCoverCells must be in 1..=16"
            )));
        }
    }
    if let Some(v) = t.scatter_cover_core {
        if !(v.is_finite() && (0.0..=4.0).contains(&v)) {
            return Err(SceneError::validation(format!(
                "{w}: scatterCoverCore must be in 0..=4"
            )));
        }
    }

    for (i, c) in t.clearings.as_deref().unwrap_or(&[]).iter().enumerate() {
        let cw = format!("{w}, clearing[{i}]");
        if let Some(b) = c.aabb {
            if !(finite4(b) && b[0] <= b[2] && b[1] <= b[3]) {
                return Err(SceneError::validation(format!(
                    "{cw}: box [x0, z0, x1, z1] invalid"
                )));
            }
        }
        if let Some(ref p) = c.path {
            if !(2..=4096).contains(&p.len())
                || !p
                    .iter()
                    .all(|pt| (pt.len() == 2 || pt.len() == 3) && pt.iter().all(|x| x.is_finite()))
            {
                return Err(SceneError::validation(format!(
                    "{cw}: path requires 2..=4096 finite points"
                )));
            }
        }
        if c.aabb.is_none() && c.path.is_none() {
            return Err(SceneError::validation(format!(
                "{cw}: box or path required"
            )));
        }
        if let Some(wd) = c.width {
            if !(wd.is_finite() && wd > 0.0 && wd <= 200.0) {
                return Err(SceneError::validation(format!(
                    "{cw}: width must be in (0, 200]"
                )));
            }
        }
    }

    let zone_ids: FxHashSet<&str> = t
        .generator
        .params
        .get("zones")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|z| z.get("id").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default();

    // (a map without heights waits for the relief a game gives, whose zones are told then: `TerrainSpec::give_relief`)
    let waits = t.generator.params.get("heightmap").is_some_and(|m| m.get("file").is_none() && m.get("heights").is_none());
    let scatter = t.scatter.as_deref().unwrap_or(&[]);
    for (i, rule) in scatter.iter().enumerate() {
        let rw = format!(
            "{w}, scatter[{}]",
            rule.id
                .as_deref()
                .map_or_else(|| i.to_string(), str::to_string)
        );
        if rule.generator.is_some() == rule.prefab.is_some() {
            return Err(SceneError::validation(format!(
                "{rw}: expected exactly one of generator or prefab"
            )));
        }
        let density = rule.density_zone.as_ref().map(|d| &d.zone);
        for zid in rule.zone.iter().chain(&rule.outside).chain(density) {
            if !waits && !zone_ids.contains(zid.as_str()) {
                return Err(SceneError::validation(format!(
                    "{rw}: unknown terrain zone '{zid}'"
                )));
            }
        }
        if rule.zone.is_some() && rule.zone == rule.outside {
            return Err(SceneError::validation(format!(
                "{rw}: zone and outside are the same: only its soft edge is left"
            )));
        }
        if let Some(ref pf) = rule.prefab {
            let p = prefabs
                .get(pf)
                .ok_or_else(|| SceneError::UnknownPrefab(pf.clone()))?;
            if let Prefab::Document(doc) = p {
                if !doc.voxel_overrides.is_empty() {
                    return Err(SceneError::validation(format!(
                        "{rw}: prefab '{pf}' with voxelOverrides cannot be scattered (scatter a model: generator {{ type: 'model' }})"
                    )));
                }
            }
        }
        if let Some(ref g) = rule.generator {
            if !is_known_generator(&g.kind) {
                return Err(SceneError::UnknownGenerator(g.kind.clone()));
            }
        }
        let model = rule.generator.as_ref().is_some_and(|g| g.kind == "model");
        if rule.prefab.is_none() && !(model && rule.dims.is_none()) {
            match rule.dims {
                Some(d) if d.iter().all(|&n| (1..=1024).contains(&n)) => {}
                _ => {
                    return Err(SceneError::validation(format!(
                        "{rw}: integer dims in 1..=1024 required"
                    )));
                }
            }
        }
        if !(rule.density.is_finite() && (0.0..=50.0).contains(&rule.density)) {
            return Err(SceneError::validation(format!(
                "{rw}: density must be in 0..=50 per m^2"
            )));
        }
        if let Some(ref pts) = rule.points {
            if pts.len() > 65536
                || !pts.iter().all(|p| {
                    (2..=4).contains(&p.len()) && p.iter().all(|x| x.is_finite())
                })
            {
                return Err(SceneError::validation(format!(
                    "{rw}: points must be up to 65536 arrays of 2..=4 finite numbers"
                )));
            }
        }
        if let Some(ref rid) = rule.id {
            if !is_valid_lower_id(rid) {
                return Err(SceneError::validation(format!(
                    "{rw}: lowercase identifier required"
                )));
            }
        }
        if let Some(ref fine) = rule.fine {
            if fine.generator.is_some() == fine.prefab.is_some() {
                return Err(SceneError::validation(format!(
                    "{rw}: fine requires exactly one of generator or prefab"
                )));
            }
            if let Some(ref pf) = fine.prefab {
                if !prefabs.contains_key(pf) {
                    return Err(SceneError::UnknownPrefab(pf.clone()));
                }
            }
            if let Some(ref g) = fine.generator {
                if !is_known_generator(&g.kind) {
                    return Err(SceneError::UnknownGenerator(g.kind.clone()));
                }
            }
        }
        if let Some(sl) = rule.slope {
            if !(sl[0].is_finite()
                && sl[1].is_finite()
                && sl[0] >= 0.0
                && sl[1] >= sl[0]
                && sl[1] <= 90.0)
            {
                return Err(SceneError::validation(format!(
                    "{rw}: slope must be [min, max] degrees in 0..=90"
                )));
            }
        }
        if let Some(ref on) = rule.on {
            if on.is_empty() {
                return Err(SceneError::validation(format!(
                    "{rw}: on must be a non-empty list of material/entry ids"
                )));
            }
        }
        crate::scatter::check_scatter_rule(rule, 0, palette, prefabs, &t.models)
            .map_err(|e| SceneError::validation(format!("{rw}: {e}")))?;
        if let Some(ref l) = rule.ledge {
            if !(l.width > 0.0 && l.width <= 10.0 && l.search >= 0.0 && l.search <= 20.0 && l.headroom.is_none_or(|h| h > 0.0 && h <= 20.0)) {
                return Err(SceneError::validation(format!("{rw}: ledge: width in (0, 10], search in 0..=20, headroom in (0, 20] metres")));
            }
        }
        if let Some(ref cl) = rule.cluster {
            if !(cl.scale.is_finite() && cl.scale > 0.0 && cl.scale <= 1000.0) {
                return Err(SceneError::validation(format!(
                    "{rw}: cluster.scale must be in (0, 1000]"
                )));
            }
            if let Some(th) = cl.threshold {
                if !(th.is_finite() && (0.0..1.0).contains(&th)) {
                    return Err(SceneError::validation(format!(
                        "{rw}: cluster.threshold must be in [0, 1)"
                    )));
                }
            }
            if let Some(pw) = cl.power {
                if !(pw.is_finite() && pw > 0.0 && pw <= 8.0) {
                    return Err(SceneError::validation(format!(
                        "{rw}: cluster.power must be in (0, 8]"
                    )));
                }
            }
        }
        if let Some(ref ar) = rule.around {
            let parent = scatter.iter().position(|x| x.id.as_deref() == Some(ar.rule.as_str()));
            match parent {
                Some(pi) if pi != i && scatter[pi].around.is_none() => {}
                _ => {
                    return Err(SceneError::validation(format!(
                        "{rw}: around.rule '{}' must reference another non-around rule",
                        ar.rule
                    )));
                }
            }
            if !(ar.radius[0].is_finite()
                && ar.radius[1].is_finite()
                && ar.radius[0] >= 0.0
                && ar.radius[1] >= ar.radius[0]
                && ar.radius[1] <= 8.0)
            {
                return Err(SceneError::validation(format!(
                    "{rw}: around.radius must be [min, max] in 0..=8 m"
                )));
            }
            if rule.points.is_some() {
                return Err(SceneError::validation(format!(
                    "{rw}: around and points are mutually exclusive"
                )));
            }
        }
        palette.material_index(MaterialRef::Id(rule.material.as_deref().unwrap_or("wood")))?;
    }

    Ok(())
}

// ============================================================================
// Object Instantiation & Deterministic Voxel Fingerprinting
// ============================================================================

/// Instantiate a single scene object's generator and voxel dimensions.
pub fn object_generator(
    desc: &SceneDescription,
    palette: &Palette,
    spec: &SceneObject,
) -> Result<(BuiltGenerator, String, [i32; 3]), SceneError> {
    let (kind, params) = if let Some(ref pf) = spec.prefab {
        let mut m = serde_json::Map::new();
        m.insert("name".into(), Value::String(pf.clone()));
        if let Some(s) = spec.scale {
            m.insert("scale".into(), Value::from(s));
        }
        ("prefab".to_string(), m)
    } else if let Some(ref g) = spec.generator {
        (g.kind.clone(), g.params.clone())
    } else {
        return Err(SceneError::validation(format!(
            "object '{}': model objects require Phase 4 model loader",
            spec.id
        )));
    };
    let obj_mat = spec.material.as_deref().unwrap_or("steel");
    let mut ctx = GeneratorContext::simple(desc.seed, palette, obj_mat, &desc.prefabs);
    ctx.models = Some(&desc.model_data);
    let dims = match spec.dims {
        Some(d) => d,
        None => generator_default_size(&kind, &params, &ctx)?.ok_or_else(|| {
            SceneError::validation(format!(
                "object '{}': dims required for generator '{kind}'",
                spec.id
            ))
        })?,
    };
    let compiled = create_generator(&kind, &params, dims, &ctx)?;
    Ok((compiled, kind, dims))
}

/// Materialized scene object produced by [`build_scene_objects`].
pub struct BuiltObject {
    pub id: String,
    pub name: String,
    pub mode: ObjectMode,
    pub material: u8,
    pub dims: [i32; 3],
    pub position: [f64; 3],
    pub rotation: DQuat,
    pub density_scale: f64,
    pub smooth: Option<bool>,
    pub regional: bool,
    pub rests_on: Option<String>,
    pub prefab: Option<String>,
    pub scale: f64,
    pub generator: Arc<BuiltGenerator>,
    pub volume: Option<SparseVolume>,
    /// What its volume is painted with: a model with a palette of its own (`models::own`).
    pub paint: Option<Arc<tp_voxel::Paint>>,
    pub hull: Option<VerticalHull>,
    /// Placed with `replace` on the terrain (`placeOn: terrain`): its hull carves the terrain's generator (`TerrainField.carve`).
    pub carves_terrain: bool,
    /// A regional object's document overrides (`voxelOverrides`, `(x, y, z, matter)`): applied as its bricks are generated, its
    /// volume never made whole (`RegionalVolume`'s deltas).
    pub deltas: Vec<(i32, i32, i32, u8)>,
}

impl BuiltObject {
    pub fn to_world(&self, local: [f64; 3]) -> [f64; 3] {
        let r = self.rotation * DVec3::from_array(local);
        [
            self.position[0] + r.x,
            self.position[1] + r.y,
            self.position[2] + r.z,
        ]
    }

    pub fn to_local(&self, world: [f64; 3]) -> [f64; 3] {
        let d = DVec3::new(
            world[0] - self.position[0],
            world[1] - self.position[1],
            world[2] - self.position[2],
        );
        let r = self.rotation.inverse() * d;
        [r.x, r.y, r.z]
    }

    pub fn materialize(&mut self) -> &SparseVolume {
        if self.volume.is_none() {
            let mut v = SparseVolume::from_generator(
                IVec3::from_array(self.dims),
                self.generator.as_ref(),
                None,
            );
            v.paint.clone_from(&self.paint);
            self.volume = Some(v);
        }
        self.volume.as_ref().unwrap()
    }

    pub fn get_voxel(&mut self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0;
        }
        // (a regional object: its design and overrides read, never its whole volume)
        if self.regional && self.volume.is_none() {
            if let Some(&(_, _, _, m)) = self.deltas.iter().rev().find(|d| d.0 == x && d.1 == y && d.2 == z) {
                return m;
            }
            return self.generator.at(x, y, z);
        }
        self.materialize().get(x, y, z)
    }

    fn surface_height(&mut self, x: f64, z: f64) -> Option<f64> {
        let local = self.to_local([x, 0.0, z]);
        let vx = (local[0] * 100.0).floor() as i32;
        let vz = (local[2] * 100.0).floor() as i32;
        if vx < 0 || vz < 0 || vx >= self.dims[0] || vz >= self.dims[2] {
            return None;
        }
        let ny = self.dims[1];
        for y in (0..ny).rev() {
            if self.get_voxel(vx, y, vz) != 0 {
                return Some(self.to_world([local[0], (y + 1) as f64 * VOXEL, local[2]])[1]);
            }
        }
        None
    }
}

struct ReplaceWrapper {
    inner: Arc<BuiltGenerator>,
    support_pos: [f64; 3],
    support_rot: DQuat,
    placed_pos: [f64; 3],
    placed_inv: DQuat,
    placed_dims: [i32; 3],
    hull: Arc<VerticalHull>,
}

impl VoxelGenerator for ReplaceWrapper {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let w = self.support_rot
            * DVec3::new(
                (x as f64 + 0.5) * VOXEL,
                (y as f64 + 0.5) * VOXEL,
                (z as f64 + 0.5) * VOXEL,
            )
            + DVec3::from_array(self.support_pos);
        let q = self.placed_inv * (w - DVec3::from_array(self.placed_pos));
        let qx = (q.x * 100.0).floor() as i32;
        let qy = (q.y * 100.0).floor() as i32;
        let qz = (q.z * 100.0).floor() as i32;
        if qx >= 0 && qz >= 0 && qx < self.placed_dims[0] && qz < self.placed_dims[2] {
            let k = (qx + self.placed_dims[0] * qz) as usize;
            let lo = self.hull.lo[k] as i32;
            let hi = self.hull.hi[k] as i32;
            if lo >= 0 && qy >= lo && qy < hi {
                return 0;
            }
        }
        self.inner.at(x, y, z)
    }
}

struct PreserveObjectWrapper {
    inner: Arc<BuiltGenerator>,
    obj_pos: [f64; 3],
    obj_rot: DQuat,
    sup_pos: [f64; 3],
    sup_inv: DQuat,
    sup_dims: [i32; 3],
    sup_vol: Arc<SparseVolume>,
}

impl VoxelGenerator for PreserveObjectWrapper {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let m = self.inner.at(x, y, z);
        if m == 0 {
            return 0;
        }
        let w = self.obj_rot
            * DVec3::new(
                (x as f64 + 0.5) * VOXEL,
                (y as f64 + 0.5) * VOXEL,
                (z as f64 + 0.5) * VOXEL,
            )
            + DVec3::from_array(self.obj_pos);
        let l = self.sup_inv * (w - DVec3::from_array(self.sup_pos));
        let sx = (l.x * 100.0).floor() as i32;
        let sy = (l.y * 100.0).floor() as i32;
        let sz = (l.z * 100.0).floor() as i32;
        if sx >= 0
            && sy >= 0
            && sz >= 0
            && sx < self.sup_dims[0]
            && sy < self.sup_dims[1]
            && sz < self.sup_dims[2]
            && self.sup_vol.get(sx, sy, sz) > 0
        {
            return 0;
        }
        m
    }
}

/// The volumes of `objects` made (`BuiltObject::materialize`) on all threads, a large one in parts of its bricks (the oracle's
/// generation workers, `generateObjects`: slices of brick layers); a regional object's never (generated where it is read).
/// With `cache` (the scene's [`LoadedScene::volumes`]): those made before copied, those made now kept there. Two threads that ask at once, the world made
/// beside the image: the second waits for the first's, else each made them all.
pub fn materialize_all(objects: &mut [BuiltObject], cache: Option<&VolumeCache>) {
    // (rayon on the native targets only: the core crates build for wasm32, AGENTS.md)
    #[cfg(not(target_arch = "wasm32"))]
    use rayon::prelude::*;
    #[cfg(not(target_arch = "wasm32"))]
    let threads = rayon::current_num_threads().max(1) as i32;
    #[cfg(target_arch = "wasm32")]
    let threads = 1;
    // (never from one of rayon's own threads: it may take up another's work while it waits, which would wait for it)
    #[cfg(not(target_arch = "wasm32"))]
    let _making = cache.filter(|_| rayon::current_thread_index().is_none()).map(|c| c.2.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    if let Some(c) = cache {
        let kept = c.0.lock().unwrap();
        for o in objects.iter_mut() {
            if !o.regional && o.volume.is_none() {
                if let Some(v) = kept.get(&o.id) {
                    o.volume = Some(SparseVolume::clone(v));
                }
            }
        }
    }
    // (each object's parts: brick boxes along its longest axis in bricks)
    let mut parts: Vec<(usize, IVec3, IVec3)> = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        if o.regional || o.volume.is_some() {
            continue;
        }
        let n = IVec3::new((o.dims[0] + 15) / 16, (o.dims[1] + 15) / 16, (o.dims[2] + 15) / 16);
        let a = if n.x >= n.y && n.x >= n.z { 0 } else if n.y >= n.z { 1 } else { 2 };
        let bricks = n.x as i64 * n.y as i64 * n.z as i64;
        let k = ((bricks / 512) as i32).clamp(1, (4 * threads).min(n[a].max(1)));
        for j in 0..k {
            let (mut b0, mut b1) = (IVec3::ZERO, n);
            b0[a] = n[a] * j / k;
            b1[a] = n[a] * (j + 1) / k;
            if b0[a] < b1[a] {
                parts.push((i, b0, b1));
            }
        }
    }
    let make = |&(i, b0, b1): &(usize, IVec3, IVec3)| {
        let o = &objects[i];
        // (each part its document's caches of its own: invariant 13)
        let own = o.generator.fresh();
        let g: &dyn VoxelGenerator = own.as_ref().map_or(o.generator.as_ref() as &dyn VoxelGenerator, |g| g);
        (i, SparseVolume::from_generator_bricks(IVec3::from_array(o.dims), g, b0, b1))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let made: Vec<(usize, SparseVolume)> = parts.par_iter().map(make).collect();
    #[cfg(target_arch = "wasm32")]
    let made: Vec<(usize, SparseVolume)> = parts.iter().map(make).collect();
    let mut fresh: Vec<usize> = Vec::new();
    for (i, part) in made {
        let o = &mut objects[i];
        match o.volume.as_mut() {
            Some(v) => v.absorb(part),
            None => {
                o.volume.insert(part).paint.clone_from(&o.paint);
                fresh.push(i);
            }
        }
    }
    if let Some(c) = cache {
        let mut kept = c.0.lock().unwrap();
        for i in fresh {
            let o = &objects[i];
            kept.insert(o.id.clone(), Arc::new(o.volume.clone().unwrap()));
        }
    }
}

/// Build and place all objects of a [`LoadedScene`], resolving `relativeTo`, `attachTo`,
/// `placeOn`, `placement`, and `voxelOverrides`.
/// The footprints the scattering keeps out of (`TerrainField.exclude`): each object's box from its dimensions and pose (its bounds,
/// not its voxels), 10 cm around, as `[x0, z0, x1, z1]`.
pub fn scatter_exclusions(objects: &[BuiltObject]) -> Vec<[f64; 4]> {
    objects
        .iter()
        .map(|o| {
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for k in 0..8 {
                let c = DVec3::new(
                    if k & 1 != 0 { o.dims[0] as f64 * 0.01 } else { 0.0 },
                    if k & 2 != 0 { o.dims[1] as f64 * 0.01 } else { 0.0 },
                    if k & 4 != 0 { o.dims[2] as f64 * 0.01 } else { 0.0 },
                );
                let w = DVec3::from_array(o.position) + o.rotation * c;
                for a in 0..3 {
                    lo[a] = lo[a].min(w[a]);
                    hi[a] = hi[a].max(w[a]);
                }
            }
            [lo[0] - 0.1, lo[2] - 0.1, hi[0] + 0.1, hi[2] + 0.1]
        })
        .collect()
}

/// The carves of the objects placed with `replace` on the terrain (`TerrainField.carve`): each its pose, dimensions, box in the world
/// (`o.bounds()`: its corners turned) and vertical hull.
pub fn terrain_carves(objects: &[BuiltObject]) -> Vec<crate::scatter::Carve> {
    objects
        .iter()
        .filter(|o| o.carves_terrain)
        .filter_map(|o| {
            let h = o.hull.as_ref()?;
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for k in 0..8 {
                let c = DVec3::new(
                    if k & 1 != 0 { o.dims[0] as f64 * 0.01 } else { 0.0 },
                    if k & 2 != 0 { o.dims[1] as f64 * 0.01 } else { 0.0 },
                    if k & 4 != 0 { o.dims[2] as f64 * 0.01 } else { 0.0 },
                );
                let w = DVec3::from_array(o.position) + o.rotation * c;
                for a in 0..3 {
                    lo[a] = lo[a].min(w[a]);
                    hi[a] = hi[a].max(w[a]);
                }
            }
            Some(crate::scatter::Carve {
                position: o.position,
                rotation: o.rotation,
                dims: o.dims,
                box_min: lo,
                box_max: hi,
                lo: h.lo.clone(),
                hi: h.hi.clone(),
            })
        })
        .collect()
}

/// The paint of an object made of a model (or of a part of one) whose palette is its own.
fn model_paint(desc: &SceneDescription, palette: &Palette, spec: &SceneObject) -> Option<Arc<tp_voxel::Paint>> {
    let g = spec.generator.as_ref().filter(|g| g.kind == "model")?;
    let data = desc.model_data.get(g.params.get("model")?.as_str()?)?;
    data.paint(g.params.get("part").and_then(Value::as_u64).map(|p| p as usize), palette)
}

pub fn build_scene_objects(scene: &LoadedScene) -> Result<Vec<BuiltObject>, SceneError> {
    let desc = &scene.description;
    let palette = &scene.palette;
    let mut terrain_job = desc.terrain.as_ref().map(|t| {
        TerrainChunkJob::new(t.clone(), desc.seed, desc.prefabs.clone(), palette.clone())
    });

    let mut objects: Vec<BuiltObject> = Vec::with_capacity(desc.objects.len());
    for spec in &desc.objects {
        let (compiled, _kind, dims) = object_generator(desc, palette, spec)?;
        let mat_id = spec.material.as_deref().unwrap_or("steel");
        let mat = palette.material_index(MaterialRef::Id(mat_id))?;
        let rotation = if let Some(r) = spec.rotation {
            DQuat::from_xyzw(r[0], r[1], r[2], r[3])
        } else if let Some(yaw) = spec.yaw {
            yaw_dquat(yaw)
        } else {
            DQuat::IDENTITY
        };
        let mut obj = BuiltObject {
            id: spec.id.clone(),
            name: spec.name.clone().unwrap_or_else(|| spec.id.clone()),
            mode: spec.mode.unwrap_or(ObjectMode::Rigid),
            material: mat,
            dims,
            position: spec.position,
            rotation,
            density_scale: spec.density_scale.unwrap_or(1.0),
            smooth: spec.smooth,
            regional: spec.regional.unwrap_or(false),
            rests_on: None,
            prefab: spec.prefab.clone(),
            scale: spec.scale.unwrap_or(1.0),
            generator: Arc::new(compiled),
            volume: None,
            paint: model_paint(desc, palette, spec),
            hull: None,
            carves_terrain: false,
            deltas: Vec::new(),
        };
        // (an actor's part: at its clip's first pose, as the oracle's actors place them when its world is built; drawn without a
        // world, they were stacked at its feet)
        if let (Some(actor), Some(g)) = (&spec.actor, &spec.generator) {
            if let Some((p, q)) = crate::models::actor_part_start(desc, actor, g) {
                obj.position = p;
                obj.rotation = DQuat::from_xyzw(q[0], q[1], q[2], q[3]);
            }
        }

        // Apply document voxelOverrides (scale 1 only).
        if let Some(doc) = spec
            .prefab
            .as_deref()
            .and_then(|p| desc.prefabs.get(p))
            .and_then(Prefab::as_document)
        {
            if !doc.voxel_overrides.is_empty() {
                if (obj.scale - 1.0).abs() > 1e-9 {
                    return Err(SceneError::validation(format!(
                        "object '{}': voxelOverrides are only supported at scale 1",
                        spec.id
                    )));
                }
                // (a regional object's: its deltas, applied as its bricks are generated)
                if obj.regional {
                    for ov in &doc.voxel_overrides {
                        let [x, y, z] = ov.at;
                        if x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2] {
                            continue;
                        }
                        let was = obj.get_voxel(x, y, z);
                        let m = if ov.erase == Some(true) {
                            0
                        } else if let Some(ref set_val) = ov.set {
                            resolve_val_material(set_val, palette)?
                        } else if let Some(ref paint_val) = ov.paint {
                            if was == 0 {
                                continue;
                            }
                            resolve_val_material(paint_val, palette)?
                        } else {
                            continue;
                        };
                        obj.deltas.push((x, y, z, m));
                    }
                } else {
                    obj.materialize();
                    let vol = obj.volume.as_mut().unwrap();
                    for ov in &doc.voxel_overrides {
                        let [x, y, z] = ov.at;
                        if x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2] {
                            continue;
                        }
                        if ov.erase == Some(true) {
                            vol.set(x, y, z, 0);
                        } else if let Some(ref set_val) = ov.set {
                            let m = resolve_val_material(set_val, palette)?;
                            vol.set(x, y, z, m);
                        } else if let Some(ref paint_val) = ov.paint {
                            if vol.get(x, y, z) != 0 {
                                let m = resolve_val_material(paint_val, palette)?;
                                vol.set(x, y, z, m);
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref rel_id) = spec.relative_to {
            let base = objects.iter().find(|o| o.id == *rel_id).ok_or_else(|| {
                SceneError::validation(format!(
                    "object '{}': relativeTo '{rel_id}' not found",
                    spec.id
                ))
            })?;
            obj.position = base.to_world(spec.position);
            obj.rotation = base.rotation * obj.rotation;
            if obj.mode == ObjectMode::Static {
                obj.rests_on = Some(rel_id.clone());
            }
        }

        if let Some(ref att) = spec.attach_to {
            let target = objects.iter().find(|o| o.id == att.object).ok_or_else(|| {
                SceneError::validation(format!(
                    "object '{}': attachTo target '{}' not found",
                    spec.id, att.object
                ))
            })?;
            let t_doc = target
                .prefab
                .as_deref()
                .and_then(|p| desc.prefabs.get(p))
                .and_then(Prefab::as_document)
                .unwrap();
            let s_doc = obj
                .prefab
                .as_deref()
                .and_then(|p| desc.prefabs.get(p))
                .and_then(Prefab::as_document)
                .unwrap();
            let t_local = document_anchors(t_doc, target.scale)[&att.anchor];
            let t_axis = target.rotation * DVec3::from_array(t_local.axis);
            let t_up = target.rotation * DVec3::from_array(t_local.up);
            let t_world = AnchorFrame {
                position: target.to_world(t_local.position),
                axis: [t_axis.x, t_axis.y, t_axis.z],
                up: [t_up.x, t_up.y, t_up.z],
            };
            let s_local = document_anchors(s_doc, obj.scale)[&att.at];
            let (pos, rot) = mate_pose(&t_world, &s_local);
            obj.position = pos;
            obj.rotation = rot;
        }

        if let Some(ref sup_id) = spec.place_on {
            let mode = spec.place_mode.unwrap_or(PlaceMode::Highest);
            let sink = spec.sink.unwrap_or(0.0);
            let sup_idx = objects.iter().position(|o| o.id == *sup_id);
            let ok = if let Some(si) = sup_idx {
                let sup = &mut objects[si];
                place_on_surface(
                    obj.dims,
                    &mut obj.position,
                    obj.rotation,
                    |x, z| sup.surface_height(x, z),
                    mode,
                    sink,
                )
            } else if let Some(ref mut tj) = terrain_job {
                place_on_surface(
                    obj.dims,
                    &mut obj.position,
                    obj.rotation,
                    |x, z| tj.pristine_height(x, z),
                    mode,
                    sink,
                )
            } else {
                false
            };
            if !ok {
                return Err(SceneError::validation(format!(
                    "object '{}': outside support '{sup_id}'",
                    spec.id
                )));
            }
            if obj.mode == ObjectMode::Static {
                obj.rests_on = Some(sup_id.clone());
            }
            if let Some(pl) = spec.placement {
                match pl {
                    Placement::Overlay => {}
                    Placement::Replace => {
                        let hull = vertical_hull(obj.materialize());
                        if let Some(si) = sup_idx {
                            let hull_arc = Arc::new(hull.clone());
                            let sup = &mut objects[si];
                            let wrapped = ReplaceWrapper {
                                inner: Arc::clone(&sup.generator),
                                support_pos: sup.position,
                                support_rot: sup.rotation,
                                placed_pos: obj.position,
                                placed_inv: obj.rotation.inverse(),
                                placed_dims: obj.dims,
                                hull: hull_arc,
                            };
                            sup.generator = Arc::new(BuiltGenerator::Custom(Arc::new(wrapped)));
                            sup.volume = None;
                        }
                        obj.carves_terrain = sup_idx.is_none();
                        obj.hull = Some(hull);
                    }
                    Placement::Preserve => {
                        if let Some(si) = sup_idx {
                            let sup = &mut objects[si];
                            let sup_vol = Arc::new(sup.materialize().clone());
                            let wrapped = PreserveObjectWrapper {
                                inner: Arc::clone(&obj.generator),
                                obj_pos: obj.position,
                                obj_rot: obj.rotation,
                                sup_pos: sup.position,
                                sup_inv: sup.rotation.inverse(),
                                sup_dims: sup.dims,
                                sup_vol,
                            };
                            obj.generator = Arc::new(BuiltGenerator::Custom(Arc::new(wrapped)));
                            obj.volume = None;
                        }
                    }
                }
            }
        }

        objects.push(obj);
    }

    Ok(objects)
}

fn resolve_val_material(val: &Value, palette: &Palette) -> Result<u8, SceneError> {
    if let Some(s) = val.as_str() {
        palette
            .material_index(MaterialRef::Id(s))
            .map_err(SceneError::from)
    } else if let Some(n) = val.as_u64() {
        palette
            .material_index(MaterialRef::Index(n as u8))
            .map_err(SceneError::from)
    } else {
        Err(SceneError::validation(
            "voxel override material must be string id or integer index",
        ))
    }
}

/// Exact FNV-1a 32-bit voxel fingerprint matching `tests/scene-fingerprint.mjs` (`lab` == `"aeb5e64f"`).
pub fn scene_fingerprint(objects: &mut [BuiltObject]) -> String {
    let mut h: u32 = 0x811c_9dc5;
    let mix = |h: &mut u32, v: i32| {
        *h ^= v as u32;
        *h = h.wrapping_mul(16_777_619);
    };
    let mix_str = |h: &mut u32, s: &str| {
        for cu in s.encode_utf16() {
            mix(h, cu as i32);
        }
    };

    let mut order: Vec<usize> = (0..objects.len()).collect();
    order.sort_by(|&a, &b| objects[a].id.cmp(&objects[b].id));

    for idx in order {
        let o = &mut objects[idx];
        mix_str(&mut h, &o.id);
        mix_str(&mut h, o.mode.as_str());
        mix(&mut h, o.material as i32);
        for d in o.dims {
            mix(&mut h, d);
        }
        for p in o.position {
            // JS Math.round(x) = floor(x + 0.5)
            mix(&mut h, (p * 1e4 + 0.5).floor() as i32);
        }
        mix(&mut h, (o.density_scale * 1e4 + 0.5).floor() as i32);

        let dims0 = o.dims[0];
        let dims1 = o.dims[1];
        let mut entries = o.materialize().entries();
        entries.sort_by(|a, b| a.2.cmp(&b.2).then(a.1.cmp(&b.1)).then(a.0.cmp(&b.0)));
        for (x, y, z, m) in entries {
            mix(&mut h, x + dims0 * (y + dims1 * z));
            mix(&mut h, m as i32);
        }
    }
    format!("{h:x}")
}
