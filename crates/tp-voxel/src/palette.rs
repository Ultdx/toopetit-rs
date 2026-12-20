//! Owned per-world material & look [`Palette`] registry (no global mutable state).
//!
//! Preserves exact semantics of `materials.ts`: built-in indices `0..37`, up to `255`
//! entries and `255` looks, `define_look`, `define_paint`, `define_material`,
//! snapshot/restore via [`PaletteState`], and checkpoint/reset via [`PaletteMark`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::close::{LookCut, LookGrain, LookWear, validate_close};
use crate::materials::{
    BUILT_IN, BlendMode, BurnSpec, CrumbleSpec, FlawSettings, FractureSpec, GranularSpec,
    ImprintSpec, Look, LookLayer, LookSurface, MAX_ENTRIES, MAX_LOOKS, Material,
    builtin_materials_and_looks, validate_layers, validate_surface,
};
use crate::paint::{OwnEntry, OwnLook, OwnPalette};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PaletteError {
    #[error("unknown material: {0}")]
    UnknownMaterial(String),
    #[error("unknown look: {0}")]
    UnknownLook(String),
    #[error("palette full: at most {MAX_ENTRIES} non-air entries (1-byte cells)")]
    PaletteFull,
    #[error("too many looks: at most {MAX_LOOKS} looks")]
    LooksFull,
    #[error("cannot paint onto air (matter 0)")]
    PaintOnAir,
    #[error("look `{0}` is already defined differently")]
    LookConflict(String),
    #[error("palette entry `{0}` is already defined differently")]
    EntryConflict(String),
    #[error("material `{0}` is already defined differently")]
    MaterialConflict(String),
    #[error("invalid material id `{0}`")]
    InvalidMaterialId(String),
    #[error("invalid look `{id}`: {reason}")]
    InvalidLook { id: String, reason: String },
    #[error("invalid material `{id}`: {reason}")]
    InvalidMaterial { id: String, reason: String },
    #[error("invalid palette state: {0}")]
    InvalidState(String),
    #[error("incompatible palette: {0}")]
    IncompatibleState(String),
    #[error("`{id}` has {colours} colours: {most} at most beside the world's matters")]
    OwnFull { id: String, colours: usize, most: usize },
    #[error("the own palette `{0}` is already defined differently")]
    OwnConflict(String),
}

/// Reference to a material by ID or palette index.
#[derive(Clone, Copy, Debug)]
pub enum MaterialRef<'a> {
    Id(&'a str),
    Index(u8),
}

impl<'a> From<&'a str> for MaterialRef<'a> {
    fn from(s: &'a str) -> Self {
        MaterialRef::Id(s)
    }
}

impl<'a> From<&'a String> for MaterialRef<'a> {
    fn from(s: &'a String) -> Self {
        MaterialRef::Id(s.as_str())
    }
}

impl From<u8> for MaterialRef<'_> {
    fn from(i: u8) -> Self {
        MaterialRef::Index(i)
    }
}

/// Reference or inline specification for defining/resolving a [`Look`].
#[derive(Clone, Debug)]
pub enum LookSpec<'a> {
    Id(&'a str),
    Index(u8),
    Inline(LookDraft),
}

impl<'a> From<&'a str> for LookSpec<'a> {
    fn from(s: &'a str) -> Self {
        LookSpec::Id(s)
    }
}

impl From<u8> for LookSpec<'_> {
    fn from(i: u8) -> Self {
        LookSpec::Index(i)
    }
}

impl From<LookDraft> for LookSpec<'_> {
    fn from(d: LookDraft) -> Self {
        LookSpec::Inline(d)
    }
}

/// Inline look definition passed to [`Palette::define_look`] or [`Palette::define_paint`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LookDraft {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub color: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sway: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<BlendMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<LookLayer>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<LookSurface>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translucency: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wear: Option<LookWear>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<LookGrain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<LookCut>,
}

impl LookDraft {
    pub fn color(rgb: [f64; 3]) -> Self {
        Self {
            color: rgb,
            ..Default::default()
        }
    }

    pub fn into_look(self, fallback_id: String) -> Look {
        Look {
            id: self.id.unwrap_or(fallback_id),
            name: self.name,
            color: self.color,
            smooth: self.smooth,
            roughness: self.roughness,
            metallic: self.metallic,
            opacity: self.opacity,
            tint: self.tint,
            emission: self.emission,
            intensity: self.intensity,
            variation: self.variation,
            sway: self.sway,
            outline: self.outline,
            blend: self.blend,
            layers: self.layers,
            surface: self.surface,
            translucency: self.translucency,
            wear: self.wear,
            grain: self.grain,
            cut: self.cut,
        }
    }
}

/// Custom physical material definition passed to [`Palette::define_material`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaterialDraft {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elasticity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plasticity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensile: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compliance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape_compliance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restitution: Option<f64>,
    /// Its friction against what it touches (Coulomb's, the two's mean); else [`crate::materials::default_friction`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viscosity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bends: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brittle: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub break_speed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splinter: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splinter_work: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tear: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granular: Option<GranularSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crumble: Option<CrumbleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loose: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imprint: Option<ImprintSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burn: Option<BurnSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fracture: Option<FractureSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flaws: Option<FlawSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sway: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<BlendMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<LookLayer>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<LookSurface>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translucency: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wear: Option<LookWear>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<LookGrain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<LookCut>,
}

/// Serializable delta beyond the 37 built-in entries, for saves and network sync.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PaletteState {
    pub looks: Vec<(usize, Look)>,
    pub entries: Vec<(usize, String, u8, u8, Option<Material>)>,
    /// The models' own palettes, in their order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own: Vec<OwnPalette>,
}

/// Checkpoint of palette sizes for [`Palette::reset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaletteMark {
    pub entries: usize,
    pub looks: usize,
    /// Occupied terrain reservations, including paints reusing an existing look.
    pub claimed_terrain: [u64; 4],
}

impl Default for PaletteMark {
    fn default() -> Self {
        Self {
            entries: BUILT_IN,
            looks: BUILT_IN,
            claimed_terrain: [0; 4],
        }
    }
}

/// Owned palette holding all active materials (`0..=255`) and looks (`0..255`), and the models' own palettes beside them (`paint.rs`).
#[derive(Clone, Debug)]
pub struct Palette {
    materials: Vec<Material>,
    looks: Vec<Look>,
    own: Vec<Arc<OwnPalette>>,
    /// Reservations created by the terrain loader, never inferred from user-defined names.
    terrain_gaps: Vec<(u8, u8)>,
    version: u64,
}

impl Default for Palette {
    fn default() -> Self {
        Self::new()
    }
}

impl Palette {
    pub fn new() -> Self {
        let (materials, looks) = builtin_materials_and_looks();
        Self {
            materials,
            looks,
            own: Vec::new(),
            terrain_gaps: Vec::new(),
            version: 0,
        }
    }

    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    #[inline]
    pub fn looks(&self) -> &[Look] {
        &self.looks
    }

    #[inline]
    pub fn material(&self, index: u8) -> Option<&Material> {
        self.materials.get(index as usize)
    }

    #[inline]
    pub fn look(&self, index: u8) -> Option<&Look> {
        self.looks.get(index as usize)
    }

    #[inline]
    pub fn has_grown(&self) -> bool {
        self.materials.len() > BUILT_IN || self.looks.len() > BUILT_IN
    }

    /// Strict name lookup in the world table. Model and region colour names are local.
    pub fn world_entry(&self, id: &str) -> Option<u8> {
        self.materials.iter().position(|m| m.id == id).map(|i| i as u8)
    }

    /// Physical matter index for a palette entry (falls back to `entry` if out of range).
    #[inline]
    pub fn matter_of(&self, entry: u8) -> u8 {
        self.materials
            .get(entry as usize)
            .map_or(entry, |m| m.matter)
    }

    /// Visual look index for a palette entry (falls back to `entry` if out of range).
    #[inline]
    pub fn look_of(&self, entry: u8) -> u8 {
        self.materials.get(entry as usize).map_or(entry, |m| m.look)
    }

    /// Resolve a material ID or numeric index to its palette byte (`0..=255`).
    pub fn material_index<'a>(&self, r: impl Into<MaterialRef<'a>>) -> Result<u8, PaletteError> {
        self.material_index_ref(r.into())
    }

    pub fn material_index_ref(&self, r: MaterialRef<'_>) -> Result<u8, PaletteError> {
        match r {
            MaterialRef::Index(i) => {
                if (i as usize) < self.materials.len() {
                    Ok(i)
                } else {
                    Err(PaletteError::UnknownMaterial(i.to_string()))
                }
            }
            MaterialRef::Id(id) => self
                .world_entry(id)
                // (a model's own colour: the entry its cells are in the world, `model:colour` where two models have one of that name)
                .or_else(|| self.own_colour(id).map(|e| e.matter))
                .ok_or_else(|| PaletteError::UnknownMaterial(id.to_owned())),
        }
    }

    /// Strict material rows for a file's colour order. Model colours are looked up only in that
    /// model. In particular a global name containing a colon cannot shadow a private colour.
    pub fn model_entries(&self, id: &str, names: &[String]) -> Result<[u8; 256], PaletteError> {
        let invalid = || PaletteError::InvalidState(format!("model {id}: palette does not match model colours"));
        let own = self.own_of(id);
        if names.len() > 255 || own.is_some_and(|o| o.is_region() || !o.entries.iter().map(|e| &e.id).eq(names.iter())) {
            return Err(invalid());
        }
        let mut rows = [0; 256];
        for (k, name) in names.iter().enumerate() {
            rows[k + 1] = match own {
                Some(o) => o.entries[k].matter,
                None => self.world_entry(name).filter(|m| *m != 0).ok_or_else(invalid)?,
            };
        }
        Ok(rows)
    }

    /// The models' own palettes, in the order they came.
    #[inline]
    pub fn own(&self) -> &[Arc<OwnPalette>] {
        &self.own
    }

    /// The own palette of model `id`, `None` when its colours are entries of this one.
    pub fn own_of(&self, id: &str) -> Option<&OwnPalette> {
        self.own.iter().find(|o| o.id == id).map(|o| &**o)
    }

    /// A model's own colour by its id: `colour` (the first model's that has it) or `model:colour`.
    pub fn own_colour(&self, id: &str) -> Option<&OwnEntry> {
        match id.split_once(':') {
            Some((model, colour)) => self.own_of(model)?.entries.iter().find(|e| e.id == colour),
            None => self.own.iter().find_map(|o| o.entries.iter().find(|e| e.id == id)),
        }
    }

    /// The colours a model's own palette may have beside this one's matters.
    pub fn own_most(&self) -> usize {
        256 - BUILT_IN - self.materials.iter().enumerate().skip(BUILT_IN).filter(|(i, m)| m.matter as usize == *i).count()
    }

    /// A colour of an own palette: painted on `matter` (its cells in the world), showing `look`, an inline one its alone (none of this
    /// palette's is taken).
    pub fn own_entry(&self, id: &str, matter: MaterialRef<'_>, look: LookSpec<'_>) -> Result<OwnEntry, PaletteError> {
        let matter = self.matter_of(self.material_index_ref(matter)?);
        let look = match look {
            LookSpec::Id(l) => OwnLook::World(self.look_index_ref(LookRef::Id(l))?),
            LookSpec::Index(l) => OwnLook::World(self.look_index_ref(LookRef::Index(l))?),
            LookSpec::Inline(d) => {
                check_draft(&d)?;
                OwnLook::Own(d.into_look(id.to_owned()))
            }
        };
        Ok(OwnEntry { id: id.to_owned(), matter, look })
    }

    /// A colour that is an entry of this palette in an own one: its cells stay that entry, it shows its look.
    pub fn entry_as_own(&self, entry: u8) -> OwnEntry {
        OwnEntry {
            id: self.material(entry).map_or_else(String::new, |m| m.id.clone()),
            matter: entry,
            look: OwnLook::World(self.look_of(entry)),
        }
    }

    /// A model's own palette kept beside this one, which gives it nothing: its rank. One known already is refused when it is another.
    pub fn put_own(&mut self, own: OwnPalette) -> Result<usize, PaletteError> {
        let most = self.own_most();
        if own.entries.len() > most {
            return Err(PaletteError::OwnFull { id: own.id, colours: own.entries.len(), most });
        }
        if own.entries.iter().any(|e| e.matter == 0) {
            return Err(PaletteError::PaintOnAir);
        }
        if let Some(k) = self.own.iter().position(|o| o.id == own.id) {
            return if self.own[k].entries == own.entries && (own.cells.is_empty() || self.own[k].cells == own.cells) {
                Ok(k)
            } else {
                Err(PaletteError::OwnConflict(own.id))
            };
        }
        // (another world's come with their places: the same in every picture of it)
        let mut own = own;
        if own.entries.iter().any(|e| self.material(e.matter).is_none() || matches!(e.look, OwnLook::World(l) if self.look(l).is_none())) {
            return Err(PaletteError::InvalidState(format!("unresolved entry in own palette {}", own.id)));
        }
        for (k, entry) in own.entries.iter().enumerate() {
            if entry.id.is_empty() || own.entries[..k].iter().any(|e| e.id == entry.id && e != entry) {
                return Err(PaletteError::InvalidState(format!("invalid or conflicting colour {} in {}", entry.id, own.id)));
            }
        }
        // Older files omit the entire map. A partial map is never safe to infer.
        if own.cells.is_empty() && !own.is_region() {
            own.cells = self.cells_for(&own.entries);
        }
        if own.cells.len() != own.entries.len() {
            return Err(PaletteError::InvalidState(format!("incomplete cell map for {}", own.id)));
        }
        let mut used = [false; 256];
        for (&cell, entry) in own.cells.iter().zip(&own.entries) {
            if usize::from(cell) < BUILT_IN || std::mem::replace(&mut used[cell as usize], true)
                || self.material(cell).is_some_and(|m| m.matter == cell)
                || (own.is_region() && cell != entry.matter)
            {
                return Err(PaletteError::InvalidState(format!("invalid or repeated cell {cell} in {}", own.id)));
            }
        }
        self.own.push(Arc::new(own));
        self.version += 1;
        Ok(self.own.len() - 1)
    }

    pub fn look_index_ref(&self, id_or_idx: LookRef<'_>) -> Result<u8, PaletteError> {
        match id_or_idx {
            LookRef::Index(i) => {
                if (i as usize) < self.looks.len() {
                    Ok(i)
                } else {
                    Err(PaletteError::UnknownLook(i.to_string()))
                }
            }
            LookRef::Id(id) => self
                .looks
                .iter()
                .position(|l| l.id == id)
                .map(|i| i as u8)
                .ok_or_else(|| PaletteError::UnknownLook(id.to_owned())),
        }
    }

    /// Define or resolve a look, matching `materials.ts:defineLook`.
    pub fn define_look(&mut self, spec: LookSpec<'_>) -> Result<u8, PaletteError> {
        match spec {
            LookSpec::Id(id) => self.look_index_ref(LookRef::Id(id)),
            LookSpec::Index(idx) => self.look_index_ref(LookRef::Index(idx)),
            LookSpec::Inline(draft) => {
                check_draft(&draft)?;

                let candidate = draft.into_look(format!("look-{}", self.looks.len()));
                if let Err(reason) = validate_close(&candidate) {
                    return Err(PaletteError::InvalidLook { id: candidate.id, reason });
                }
                let explicit_id = !candidate.id.starts_with("look-")
                    || self.looks.iter().any(|l| l.id == candidate.id);

                if explicit_id {
                    if let Some(i) = self.looks.iter().position(|l| l.id == candidate.id) {
                        if !self.looks[i].same_appearance(&candidate) {
                            return Err(PaletteError::LookConflict(candidate.id));
                        }
                        return Ok(i as u8);
                    }
                } else if let Some(i) = self
                    .looks
                    .iter()
                    .position(|l| l.same_appearance(&candidate))
                {
                    return Ok(i as u8);
                }

                if self.looks.len() >= MAX_LOOKS {
                    return Err(PaletteError::LooksFull);
                }
                let idx = self.looks.len() as u8;
                self.looks.push(candidate);
                self.version += 1;
                Ok(idx)
            }
        }
    }

    /// A growing world may share a model row only when the rays still read the same light bits.
    fn check_growth(&self, light: Option<u32>) -> Result<(), PaletteError> {
        let row = u8::try_from(self.len()).map_err(|_| PaletteError::PaletteFull)?;
        if let Some(owner) = self.own.iter().find(|o| o.cells.contains(&row))
            && light != Some(self.light_of(row))
        {
            return Err(PaletteError::IncompatibleState(format!("entry {row} conflicts with the light or matter of {}", owner.id)));
        }
        Ok(())
    }

    /// Reserve a placeholder before a pinned regional row. Only the terrain loader creates these.
    pub fn reserve_terrain_gap(&mut self, matter: u8) -> Result<u8, PaletteError> {
        let row = u8::try_from(self.len()).map_err(|_| PaletteError::PaletteFull)?;
        let id = format!("gap~{row}");
        if self.world_entry(&id).is_some() {
            return Err(PaletteError::EntryConflict(id));
        }
        let base = self.matter_of(self.material_index_ref(MaterialRef::Index(matter))?);
        self.define_paint(MaterialRef::Index(base), LookSpec::Index(self.look_of(base)), Some(&id))?;
        self.terrain_gaps.push((row, base));
        Ok(row)
    }

    fn unclaimed_gap(&self, row: u8) -> bool {
        self.terrain_gaps.iter().any(|&(i, _)| i == row)
            && self.materials[row as usize].id == format!("gap~{row}")
            && !self.own.iter().any(|o| o.cells.contains(&row) || o.entries.iter().any(|e| e.matter == row))
    }

    fn next_row(&self, light: Option<u32>, terrain: bool) -> Result<u8, PaletteError> {
        match self.check_growth(light) {
            Ok(()) => Ok(self.len() as u8),
            Err(err) if terrain => self.terrain_gaps.iter().map(|&(i, _)| i).find(|&i| self.unclaimed_gap(i)).ok_or(err),
            Err(err) => Err(err),
        }
    }

    fn install_row(&mut self, idx: u8, entry: Material) {
        if usize::from(idx) == self.len() {
            self.materials.push(entry);
        } else {
            debug_assert!(self.unclaimed_gap(idx));
            self.materials[usize::from(idx)] = entry;
        }
        self.version += 1;
    }

    /// Like `define_paint`, with explicit permission to fill an unused terrain reservation
    /// if appending is impossible. A failed request leaves the palette unchanged.
    pub fn define_terrain_paint(&mut self, matter: MaterialRef<'_>, look: LookSpec<'_>, id: &str) -> Result<u8, PaletteError> {
        if id.is_empty() || id.starts_with("gap~") {
            return Err(PaletteError::InvalidMaterialId(id.to_owned()));
        }
        self.paint_entry(matter, look, Some(id), true)
    }

    /// Define or resolve a painted entry combining physical `matter` with visual `look`,
    /// without creating a new physical material. Matches `materials.ts:definePaint`.
    pub fn define_paint(
        &mut self,
        matter: MaterialRef<'_>,
        look: LookSpec<'_>,
        id: Option<&str>,
    ) -> Result<u8, PaletteError> {
        self.paint_entry(matter, look, id, false)
    }

    fn paint_entry(&mut self, matter: MaterialRef<'_>, look: LookSpec<'_>, id: Option<&str>, terrain: bool) -> Result<u8, PaletteError> {
        let m_idx = self.matter_of(self.material_index_ref(matter)?);
        let (looks, version) = (self.looks.len(), self.version);
        let l_idx = self.define_look(look)?;
        let result = self.place_paint(m_idx, l_idx, id, terrain);
        if result.is_err() {
            self.looks.truncate(looks);
            self.version = version;
        }
        result
    }

    fn place_paint(&mut self, m_idx: u8, l_idx: u8, id: Option<&str>, terrain: bool) -> Result<u8, PaletteError> {
        if m_idx == 0 {
            return Err(PaletteError::PaintOnAir);
        }
        if let Some(explicit_id) = id {
            if let Some(i) = self.materials.iter().position(|e| e.id == explicit_id) {
                if self.materials[i].matter != m_idx || self.materials[i].look != l_idx {
                    return Err(PaletteError::EntryConflict(explicit_id.to_owned()));
                }
                return Ok(i as u8);
            }
        } else if let Some(i) = self
            .materials
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, e)| e.matter == m_idx && e.look == l_idx)
            .map(|(i, _)| i)
        {
            return Ok(i as u8);
        }

        let base = &self.materials[m_idx as usize];
        let l = &self.looks[l_idx as usize];
        let idx = self.next_row(Some(l.light(&base.id)), terrain)?;
        let entry_id = id.map(str::to_owned).unwrap_or_else(|| format!("{}+{}", base.id, l.id));
        self.install_row(idx, self.paint_row(m_idx, l_idx, entry_id));
        Ok(idx)
    }

    fn paint_row(&self, m_idx: u8, l_idx: u8, entry_id: String) -> Material {
        let base = self.materials[m_idx as usize].clone();
        let l = self.looks[l_idx as usize].clone();
        let look_name = l.name.as_deref().unwrap_or(&l.id);
        let entry_name = format!("{} ({})", base.name, look_name);

        let mut entry = base;
        entry.apply_look_fields(&l);
        entry.id = entry_id;
        entry.name = entry_name;
        entry.matter = m_idx;
        entry.look = l_idx;

        entry
    }

    /// A painted entry of `matter` showing `look`, a look given whole (a region's, `apply_regions`): one of the same appearance if there is.
    pub fn define_paint_look(&mut self, matter: MaterialRef<'_>, look: Look, id: &str) -> Result<u8, PaletteError> {
        let (looks, version) = (self.looks.len(), self.version);
        let l = match self.looks.iter().position(|x| x.same_appearance(&look)) {
            Some(i) => i as u8,
            None => {
                if self.looks.len() >= MAX_LOOKS {
                    return Err(PaletteError::LooksFull);
                }
                let mut look = look;
                look.id = format!("{id}-look");
                self.looks.push(look);
                self.version += 1;
                (self.looks.len() - 1) as u8
            }
        };
        let result = self.define_paint(matter, LookSpec::Index(l), Some(id));
        if result.is_err() {
            self.looks.truncate(looks);
            self.version = version;
        }
        result
    }

    /// Define a custom physical material (optionally inheriting fields from `spec.base`),
    /// matching `materials.ts:defineMaterial`.
    pub fn define_material(&mut self, spec: MaterialDraft) -> Result<u8, PaletteError> {
        self.material_entry(spec, false)
    }

    /// Like `define_material`, with the same opt-in reservations as `define_terrain_paint`.
    pub fn define_terrain_material(&mut self, spec: MaterialDraft) -> Result<u8, PaletteError> {
        self.material_entry(spec, true)
    }

    fn material_entry(&mut self, spec: MaterialDraft, terrain: bool) -> Result<u8, PaletteError> {
        if !is_valid_material_id(&spec.id) {
            return Err(PaletteError::InvalidMaterialId(spec.id));
        }
        let mut m = if let Some(ref base_id) = spec.base {
            let base_idx = self.matter_of(self.material_index_ref(MaterialRef::Id(base_id))?);
            self.materials[base_idx as usize].clone()
        } else {
            Material {
                id: spec.id.clone(),
                name: spec.id.clone(),
                color: spec.color.unwrap_or([f64::NAN; 3]),
                density: spec.density.unwrap_or(f64::NAN),
                strength: spec.strength.unwrap_or(f64::NAN),
                hardness: spec.hardness.unwrap_or(f64::NAN),
                elasticity: None,
                plasticity: None,
                tensile: None,
                compliance: None,
                shape_compliance: None,
                damping_ratio: None,
                restitution: None,
                friction: None,
                viscosity: None,
                smooth: None,
                bends: None,
                brittle: None,
                break_speed: None,
                splinter: None,
                splinter_work: None,
                tear: None,
                granular: None,
                crumble: None,
                loose: None,
                imprint: None,
                burn: None,
                fracture: None,
                flaws: None,
                sway: None,
                variation: None,
                outline: None,
                blend: None,
                roughness: None,
                metallic: None,
                opacity: None,
                tint: None,
                emission: None,
                intensity: None,
                layers: None,
                surface: None,
                translucency: None,
                wear: None,
                grain: None,
                cut: None,
                matter: 0,
                look: 0,
            }
        };

        m.id = spec.id.clone();
        m.name = spec.name.unwrap_or_else(|| spec.id.clone());
        if let Some(v) = spec.color { m.color = v; }
        if let Some(v) = spec.density { m.density = v; }
        if let Some(v) = spec.strength { m.strength = v; }
        if let Some(v) = spec.hardness { m.hardness = v; }
        if spec.elasticity.is_some() { m.elasticity = spec.elasticity; }
        if spec.plasticity.is_some() { m.plasticity = spec.plasticity; }
        if spec.tensile.is_some() { m.tensile = spec.tensile; }
        if spec.compliance.is_some() { m.compliance = spec.compliance; }
        if spec.shape_compliance.is_some() { m.shape_compliance = spec.shape_compliance; }
        if spec.damping_ratio.is_some() { m.damping_ratio = spec.damping_ratio; }
        if spec.restitution.is_some() { m.restitution = spec.restitution; }
        if spec.friction.is_some() { m.friction = spec.friction; }
        if spec.viscosity.is_some() { m.viscosity = spec.viscosity; }
        if spec.smooth.is_some() { m.smooth = spec.smooth; }
        if spec.bends.is_some() { m.bends = spec.bends; }
        if spec.brittle.is_some() { m.brittle = spec.brittle; }
        if spec.break_speed.is_some() { m.break_speed = spec.break_speed; }
        if spec.splinter.is_some() { m.splinter = spec.splinter; }
        if spec.splinter_work.is_some() { m.splinter_work = spec.splinter_work; }
        if spec.tear.is_some() { m.tear = spec.tear; }
        if spec.granular.is_some() { m.granular = spec.granular; }
        if spec.crumble.is_some() { m.crumble = spec.crumble; }
        if spec.loose.is_some() { m.loose = spec.loose; }
        if spec.imprint.is_some() { m.imprint = spec.imprint; }
        if spec.burn.is_some() { m.burn = spec.burn; }
        if spec.fracture.is_some() { m.fracture = spec.fracture; }
        if spec.flaws.is_some() { m.flaws = spec.flaws; }
        if spec.sway.is_some() { m.sway = spec.sway; }
        if spec.variation.is_some() { m.variation = spec.variation; }
        if spec.outline.is_some() { m.outline = spec.outline; }
        if spec.blend.is_some() { m.blend = spec.blend; }
        if spec.roughness.is_some() { m.roughness = spec.roughness; }
        if spec.metallic.is_some() { m.metallic = spec.metallic; }
        if spec.opacity.is_some() { m.opacity = spec.opacity; }
        if spec.tint.is_some() { m.tint = spec.tint; }
        if spec.emission.is_some() { m.emission = spec.emission; }
        if spec.intensity.is_some() { m.intensity = spec.intensity; }
        if spec.layers.is_some() { m.layers = spec.layers; }
        if spec.surface.is_some() { m.surface = spec.surface; }
        if spec.translucency.is_some() { m.translucency = spec.translucency; }
        if spec.wear.is_some() { m.wear = spec.wear; }
        if spec.grain.is_some() { m.grain = spec.grain; }
        if spec.cut.is_some() { m.cut = spec.cut; }

        if !m.color.iter().all(|v| v.is_finite()) {
            return Err(PaletteError::InvalidMaterial {
                id: m.id,
                reason: "finite color [r, g, b] required".into(),
            });
        }
        for (fname, val) in [
            ("density", m.density),
            ("strength", m.strength),
            ("hardness", m.hardness),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(PaletteError::InvalidMaterial {
                    id: m.id,
                    reason: format!("non-negative finite `{fname}` required"),
                });
            }
        }
        if let Some(ref layers) = m.layers {
            if let Err(reason) = validate_layers(layers) {
                return Err(PaletteError::InvalidMaterial { id: m.id, reason });
            }
        }
        if let Some(ref surface) = m.surface {
            if let Err(reason) = validate_surface(surface) {
                return Err(PaletteError::InvalidMaterial { id: m.id, reason });
            }
        }
        if let Err(reason) = validate_close(&m.to_look()) {
            return Err(PaletteError::InvalidMaterial { id: m.id, reason });
        }
        for (field, referenced) in [
            ("loose", m.loose.as_deref()),
            ("imprint.packed", m.imprint.as_ref().and_then(|im| im.packed.as_deref())),
            ("burn.rest", m.burn.as_ref().and_then(|b| b.rest.as_deref())),
        ] {
            if let Some(target) = referenced {
                if target != m.id && !self.materials.iter().any(|x| x.id == target) {
                    return Err(PaletteError::InvalidMaterial {
                        id: m.id,
                        reason: format!("`{field}` references `{target}`, which must be defined first"),
                    });
                }
            }
        }

        if let Some(known) = self.materials.iter().position(|x| x.id == m.id) {
            let existing = &self.materials[known];
            let mut cmp = m;
            cmp.matter = existing.matter;
            cmp.look = existing.look;
            if existing.matter as usize != known || *existing != cmp {
                return Err(PaletteError::MaterialConflict(cmp.id));
            }
            return Ok(known as u8);
        }

        let mat_idx = self.next_row(None, terrain)?;
        if self.looks.len() >= MAX_LOOKS {
            return Err(PaletteError::LooksFull);
        }
        if terrain && self.looks.iter().any(|l| l.id == m.id) {
            return Err(PaletteError::LookConflict(m.id));
        }
        let look_idx = self.looks.len() as u8;
        m.matter = mat_idx;
        m.look = look_idx;
        self.looks.push(m.to_look());
        self.install_row(mat_idx, m);
        Ok(mat_idx)
    }

    /// Snapshot all non-built-in looks and entries for serialization or syncing another thread.
    pub fn state(&self) -> PaletteState {
        let looks = self.looks[BUILT_IN..]
            .iter()
            .enumerate()
            .map(|(k, l)| (BUILT_IN + k, l.clone()))
            .collect();
        let entries = self.materials[BUILT_IN..]
            .iter()
            .enumerate()
            .map(|(k, e)| {
                let idx = BUILT_IN + k;
                let own = if e.matter as usize == idx {
                    Some(e.clone())
                } else {
                    None
                };
                (idx, e.id.clone(), e.matter, e.look, own)
            })
            .collect();
        PaletteState { looks, entries, own: self.own.iter().map(|o| OwnPalette::clone(o)).collect() }
    }

    /// Apply a [`PaletteState`] in order, refusing conflicting indices, matching `materials.ts:applyPalette`.
    pub fn apply_state(&mut self, state: &PaletteState) -> Result<(), PaletteError> {
        // A bad tail must not leave the prefix installed. Validation is off the frame path.
        let mut next = self.clone();
        next.append_state(state)?;
        *self = next;
        Ok(())
    }

    fn append_state(&mut self, state: &PaletteState) -> Result<(), PaletteError> {
        let mut seen = [false; 256];
        for (i, l) in &state.looks {
            if *i < BUILT_IN || *i >= MAX_LOOKS || std::mem::replace(&mut seen[*i], true) {
                return Err(PaletteError::InvalidState(format!("invalid look index {i}")));
            }
            if *i < self.looks.len() {
                if self.looks[*i] != *l {
                    return Err(PaletteError::IncompatibleState(format!("different look at {i} ({})", l.id)));
                }
                continue;
            }
            if *i != self.looks.len() {
                return Err(PaletteError::InvalidState(format!(
                    "incomplete palette: expected look {}, got {i}",
                    self.looks.len()
                )));
            }
            let draft = LookDraft {
                id: Some(l.id.clone()),
                name: l.name.clone(),
                color: l.color,
                smooth: l.smooth,
                roughness: l.roughness,
                metallic: l.metallic,
                opacity: l.opacity,
                tint: l.tint,
                emission: l.emission,
                intensity: l.intensity,
                variation: l.variation,
                sway: l.sway,
                outline: l.outline,
                blend: l.blend.clone(),
                layers: l.layers.clone(),
                surface: l.surface,
                translucency: l.translucency,
                wear: l.wear,
                grain: l.grain,
                cut: l.cut,
            };
            let assigned = self.define_look(LookSpec::Inline(draft))?;
            if assigned as usize != *i {
                return Err(PaletteError::IncompatibleState(format!(
                    "look `{}` already exists at index {assigned}",
                    l.id
                )));
            }
        }

        seen.fill(false);
        // States are sorted by byte. A gap paint can precede its newly appended matter.
        let mut reserved_paints = Vec::new();
        for (i, id, matter, look, own) in &state.entries {
            if *i < BUILT_IN || *i > MAX_ENTRIES || std::mem::replace(&mut seen[*i], true) {
                return Err(PaletteError::InvalidState(format!("invalid entry index {i}")));
            }
            if *i < self.materials.len() {
                let row = *i as u8;
                if self.materials[*i].id != *id && self.unclaimed_gap(row) {
                    if id.is_empty() || id.starts_with("gap~") || self.world_entry(id).is_some() {
                        return Err(PaletteError::EntryConflict(id.clone()));
                    }
                    let appearance = self.look(*look).ok_or_else(|| PaletteError::UnknownLook(look.to_string()))?;
                    if let Some(m) = own {
                        if !is_valid_material_id(id) || m.id != *id || m.matter != row || *matter != row
                            || m.look != *look || m.to_look() != *appearance || !m.density.is_finite()
                        {
                            return Err(PaletteError::InvalidState(format!("invalid material at {row}")));
                        }
                        self.install_row(row, m.clone());
                    } else {
                        reserved_paints.push((row, *matter, *look, id));
                    }
                    continue;
                }
                let current = &self.materials[*i];
                if current.id != *id || current.matter != *matter || current.look != *look
                    || (*i == usize::from(*matter)) != own.is_some() || own.as_ref().is_some_and(|m| m != current)
                {
                    return Err(PaletteError::IncompatibleState(format!("different entry at {i} ({id})")));
                }
                continue;
            }
            if *i != self.materials.len() {
                return Err(PaletteError::InvalidState(format!(
                    "incomplete palette: expected entry {}, got {i}",
                    self.materials.len()
                )));
            }
            if self.world_entry(id).is_some() {
                return Err(PaletteError::EntryConflict(id.clone()));
            }
            if let Some(mat) = own {
                self.check_growth(None)?;
                if mat.id != *id || mat.matter != *matter || *i != usize::from(*matter) || mat.look != *look
                    || !mat.density.is_finite() || !mat.color.iter().all(|v| v.is_finite())
                {
                    return Err(PaletteError::InvalidState(format!("invalid material `{id}`")));
                }
                let l_idx = self.look_index_ref(LookRef::Index(*look))?;
                let mut entry = mat.clone();
                entry.matter = *i as u8;
                entry.look = l_idx;
                self.materials.push(entry);
                self.version += 1;
            } else {
                let assigned = self.define_paint(MaterialRef::Index(*matter), LookSpec::Index(*look), Some(id))?;
                if usize::from(assigned) != *i || self.matter_of(assigned) != *matter {
                    return Err(PaletteError::InvalidState(format!("inconsistent entry {i} ({id})")));
                }
            }
        }
        for (row, matter, look, id) in reserved_paints {
            if matter == 0 || !self.material(matter).is_some_and(|m| m.matter == matter) {
                return Err(PaletteError::InvalidState(format!("invalid paint at {row}")));
            }
            if self.world_entry(id).is_some() {
                return Err(PaletteError::EntryConflict(id.clone()));
            }
            self.install_row(row, self.paint_row(matter, look, id.clone()));
        }
        for (k, own) in state.own.iter().enumerate() {
            if self.own.get(k).is_some_and(|o| o.id != own.id) {
                return Err(PaletteError::IncompatibleState(format!("own palette {k} is `{}`, not `{}`", self.own[k].id, own.id)));
            }
            if self.put_own(own.clone())? != k {
                return Err(PaletteError::InvalidState(format!("repeated own palette {}", own.id)));
            }
        }
        Ok(())
    }

    pub fn mark(&self) -> PaletteMark {
        let mut claimed_terrain = [0; 4];
        for &(row, _) in &self.terrain_gaps {
            if !self.materials[usize::from(row)].id.starts_with("gap~") {
                claimed_terrain[usize::from(row / 64)] |= 1u64 << (row % 64);
            }
        }
        PaletteMark { entries: self.materials.len(), looks: self.looks.len(), claimed_terrain }
    }

    /// Restore the rows reserved at `mark` and truncate both tables (never below `BUILT_IN`).
    pub fn reset(&mut self, mark: PaletteMark) {
        let entries = mark.entries.clamp(BUILT_IN, self.materials.len());
        let looks = mark.looks.clamp(BUILT_IN, self.looks.len());
        if self.materials.len() == entries && self.looks.len() == looks && self.mark().claimed_terrain == mark.claimed_terrain {
            return;
        }
        self.materials.truncate(entries);
        self.looks.truncate(looks);
        self.terrain_gaps.retain(|&(row, _)| usize::from(row) < entries);
        for &(row, base) in &self.terrain_gaps {
            let at = usize::from(row);
            if mark.claimed_terrain[at / 64] & (1u64 << (at % 64)) == 0
                || usize::from(self.materials[at].look) >= looks || usize::from(self.materials[at].matter) >= entries
            {
                self.materials[at] = self.paint_row(base, self.look_of(base), format!("gap~{row}"));
            }
        }
        self.own.retain(|o| o.entries.iter().all(|e| usize::from(e.matter) < entries && !matches!(e.look, OwnLook::World(l) if usize::from(l) >= looks)));
        self.version += 1;
    }

    /// 256-entry lookup table marking light/bending entries whose coverage is retained
    /// stochastically during LOD reductions (`density < 100 || bends`), matching `terrain.ts:coverEntries`.
    pub fn cover_entries(&self) -> [u8; 256] {
        let mut out = [0u8; 256];
        for (i, m) in self.materials.iter().enumerate().skip(1).take(255) {
            if m.density < 100.0 || m.bends == Some(true) {
                out[i] = 1;
            }
        }
        out
    }
}

/// Reference to a look by ID or index.
#[derive(Clone, Copy, Debug)]
pub enum LookRef<'a> {
    Id(&'a str),
    Index(u8),
}

/// What an inline look may not be.
fn check_draft(draft: &LookDraft) -> Result<(), PaletteError> {
    let no = |reason: String| Err(PaletteError::InvalidLook { id: draft.id.clone().unwrap_or_default(), reason });
    if !draft.color.iter().all(|v| v.is_finite()) {
        return no("finite color [r, g, b] required".into());
    }
    if matches!(&draft.blend, Some(BlendMode::Group(g)) if g.is_empty()) {
        return no("blend group name must be non-empty".into());
    }
    if let Some(Err(reason)) = draft.layers.as_deref().map(validate_layers) {
        return no(reason);
    }
    if let Some(Err(reason)) = draft.surface.as_ref().map(validate_surface) {
        return no(reason);
    }
    Ok(())
}

fn is_valid_material_id(id: &str) -> bool {
    let mut bytes = id.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
