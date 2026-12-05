//! A scene's vehicle read alone ([`read_scene_vehicle`]), for a world of another scene (a game's garage, `tp-app`'s Actors & Vehicles
//! panel): its object and the parts placed relative to it (wheels, tracks, propeller), built as the scene builds them, on the palette of
//! the world that will take it (its own entries added after the world's, as `load_scene_with` adds a scene's after a game's setup): its
//! volumes' bytes are then the world's own.

use serde_json::Value;
use tp_voxel::Palette;

use crate::asset::AssetSource;
use crate::error::SceneError;
use crate::loader::{BuiltObject, build_scene_objects, load_scene_with, materialize_all};

/// A vehicle as one scene declares it, ready for another world.
pub struct VehicleKit {
    /// Its object's id in its scene, and the scene's.
    pub id: String,
    pub scene: String,
    /// Its `vehicle` spec, as written.
    pub spec: Value,
    /// Its object first, then its parts, built (volumes made) where its scene places them.
    pub objects: Vec<BuiltObject>,
    /// The palette it was built on (the world's), grown by its scene's entries.
    pub palette: Palette,
}

/// A vehicle a scene of the folder declares (`scene_vehicles`): its scene, its object's id and name, its prefab, its kind (`wheels`,
/// `tracks`, `plane`; a plane without wheels is a boat).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleEntry {
    pub scene: String,
    pub id: String,
    pub name: String,
    pub prefab: Option<String>,
    pub kind: String,
}

/// The vehicles of the folder's scenes (those of its `index.json`), each kind once: the first scene's (by its name and prefab).
pub fn scene_vehicles(source: &dyn AssetSource) -> Vec<VehicleEntry> {
    let mut out: Vec<VehicleEntry> = Vec::new();
    for e in crate::loader::list_scenes(source).unwrap_or_default() {
        let Ok(text) = source.read_text(&format!("{}.json", e.id)) else { continue };
        let Ok(value) = serde_json::from_str::<Value>(&text) else { continue };
        for o in value["objects"].as_array().into_iter().flatten() {
            let Some(v) = o.get("vehicle") else { continue };
            let text = |k: &str| o[k].as_str().map(str::to_string);
            let (Some(id), prefab) = (text("id"), text("prefab")) else { continue };
            let name = text("name").unwrap_or_else(|| id.clone());
            let wheels = v["wheels"].as_array().is_some_and(|w| !w.is_empty());
            let kind = match v["type"].as_str().unwrap_or("wheels") {
                "plane" if !wheels => "boat".to_string(),
                k => k.to_string(),
            };
            if !out.iter().any(|x| x.name == name && x.prefab == prefab) {
                out.push(VehicleEntry { scene: e.id.clone(), id, name, prefab, kind });
            }
        }
    }
    out
}

/// The id of the piece of scene a kit is read from (never a scene of the folder: its name holds a character scene ids do not).
const PIECE: &str = "vehicle-kit";

/// A source serving one more scene, `<PIECE>.json`, over another.
struct WithPiece<'a> {
    text: String,
    inner: &'a dyn AssetSource,
}

impl AssetSource for WithPiece<'_> {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        if path == format!("{PIECE}.json") { Ok(self.text.clone()) } else { self.inner.read_text(path) }
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.inner.read_bytes(path)
    }
}

/// Vehicle `vehicle` as scene `scene` declares it (an object with a `vehicle` spec), its parts with it (the objects placed relative to
/// it, and to them), built on `base` (the palette of the world it is for). `None` when the scene has no such vehicle.
pub fn read_scene_vehicle(scene: &str, vehicle: &str, source: &dyn AssetSource, base: Palette) -> Result<Option<VehicleKit>, SceneError> {
    let path = format!("{scene}.json");
    let text = match source.read_text(&path) {
        Ok(t) => t,
        Err(SceneError::Asset { .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut value: Value = serde_json::from_str(&text).map_err(|source| SceneError::Json { path: path.clone(), source })?;
    let objects = value["objects"].as_array().cloned().unwrap_or_default();
    let Some(spec) = objects.iter().find(|o| o["id"] == vehicle).and_then(|o| o.get("vehicle")).cloned() else { return Ok(None) };
    // (its parts: placed relative to it, or to one of them)
    let mut kept: Vec<Value> = Vec::new();
    let mut ids = vec![vehicle.to_string()];
    let mut i = 0;
    while i < ids.len() {
        for o in &objects {
            let id = o["id"].as_str().unwrap_or_default();
            let of = if i == 0 && id == vehicle { true } else { o["relativeTo"].as_str() == Some(ids[i].as_str()) };
            if of && !kept.iter().any(|k| k["id"] == o["id"]) {
                kept.push(o.clone());
                if id != vehicle {
                    ids.push(id.to_string());
                }
            }
        }
        i += 1;
    }
    let o = value.as_object_mut().ok_or_else(|| SceneError::validation(format!("{scene}: an object expected")))?;
    o.insert("objects".into(), Value::Array(kept));
    for k in ["terrain", "water", "actors", "models", "views", "walk", "zones", "machines", "joints", "rules", "ocean", "sea"] {
        o.remove(k);
    }
    let piece = WithPiece { text: serde_json::to_string(&value).map_err(|source| SceneError::Json { path: path.clone(), source })?, inner: source };
    let loaded = load_scene_with(PIECE, &piece, base)?;
    let mut built = build_scene_objects(&loaded)?;
    materialize_all(&mut built, Some(&loaded.volumes));
    for b in &mut built {
        b.materialize();
    }
    // (the vehicle first, then its parts as its scene lists them)
    built.sort_by_key(|b| b.id != vehicle);
    Ok(Some(VehicleKit { id: vehicle.to_string(), scene: scene.to_string(), spec, objects: built, palette: loaded.palette }))
}
