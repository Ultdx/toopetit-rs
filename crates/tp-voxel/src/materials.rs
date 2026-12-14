//! Built-in physical materials (`0..37`), visual looks (`Look`), procedural pattern
//! layers (`LookLayer`, `LayerMask`), and default surface flaw specifications (`FlawSettings`).
//!
//! Indices `0..37` match `test-voxel-engine/src/engine/voxel/materials.ts` exactly so
//! `voxel-scene/1` files and persisted voxel bricks remain 100% compatible.

use serde::{Deserialize, Serialize};

use crate::close::{CurveRamp, LookCut, LookGrain, LookWear};

/// Maximum number of non-air palette entries (`1..=255`, since voxel cells are `u8` with `0` = air).
pub const MAX_ENTRIES: usize = 255;
/// Maximum number of looks (`0..255`).
pub const MAX_LOOKS: usize = 255;
/// Maximum pattern layers per look (GPU shader uniform limit).
pub const LAYER_MOST: usize = 3;
/// Maximum octaves per pattern layer.
pub const LAYER_OCTAVES: u32 = 4;
/// Number of built-in materials & looks (`0..37`).
pub const BUILT_IN: usize = 37;

/// Granular flow specification (angle of repose in degrees).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GranularSpec {
    pub repose: f64,
}

/// Cohesive crumbling specification when edits remove support.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrumbleSpec {
    pub overhang: i32,
    pub span: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub piece: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<bool>,
}

/// Bekker pressure-sinkage specification for footprints and tyre ruts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImprintSpec {
    pub depth: f64,
    pub pressure: f64,
    pub n: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim: Option<f64>,
    #[serde(default, rename = "yield", skip_serializing_if = "Option::is_none")]
    pub yield_pressure: Option<f64>,
}

/// Combustion parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BurnSpec {
    pub ignite: f64,
    pub time: f64,
    pub heat: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest: Option<String>,
}

/// Block fracture specification for masonry/rock/concrete destruction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FractureSpec {
    pub speed: f64,
    pub energy: f64,
    pub piece: [f64; 2],
    pub reach: f64,
    pub dust: f64,
    pub span: f64,
    pub core: f64,
}

/// Scalar or `[min, max]` range used by procedural flaw settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScalarOrRange {
    Scalar(f64),
    Range([f64; 2]),
}

/// Material or palette entry reference by string ID or numeric index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EntryRef {
    Id(String),
    Index(u8),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlawPitsSpec {
    pub share: f64,
    pub size: ScalarOrRange,
    pub depth: ScalarOrRange,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlawCracksSpec {
    pub share: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<ScalarOrRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<ScalarOrRange>,
    pub depth: ScalarOrRange,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jag: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub along: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lips: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<EntryRef>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlawLeanSpec {
    pub share: f64,
    pub most: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlawStainsSpec {
    pub share: f64,
    pub size: ScalarOrRange,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<f64>,
    pub entry: EntryRef,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlawWornSpec {
    pub width: f64,
    pub entry: EntryRef,
}

/// Procedural surface imperfections applied when a tiling rule enables `flaws: true`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FlawSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pits: Option<FlawPitsSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chips: Option<FlawPitsSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cracks: Option<FlawCracksSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lean: Option<FlawLeanSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stains: Option<FlawStainsSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worn: Option<FlawWornSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i32>,
}

/// Colour blending policy across neighbouring cells.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BlendMode {
    Flag(bool),
    Group(String),
}

/// Noise family for a procedural look pattern layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerNoise {
    Fractal,
    Ridged,
    Cells,
}

/// Underlying noise basis for `fractal` and `ridged` pattern layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerBasis {
    Value,
    Gradient,
}

/// Baked tile specification for a look's pattern layers (`materials.ts:LookSurface`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookSurface {
    /// Tile side length in metres (`0.25..=64.0`).
    pub size: f64,
}

/// Validate a look's baked surface tile specification (`materials.ts:surfaceProblem`).
pub fn validate_surface(surface: &LookSurface) -> Result<(), String> {
    if !surface.size.is_finite() || surface.size < 0.25 || surface.size > 64.0 {
        return Err("surface.size: expected value in 0.25..=64 m".into());
    }
    Ok(())
}

/// Scale of a pattern layer in metres (uniform scalar or per-axis `[x, y, z]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayerScale {
    Uniform(f64),
    Axes([f64; 3]),
}

impl LayerScale {
    #[inline]
    pub fn as_axes(self) -> [f64; 3] {
        match self {
            LayerScale::Uniform(s) => [s, s, s],
            LayerScale::Axes(a) => a,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ramp {
    pub from: f64,
    pub to: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacingRamp {
    pub axis: [f64; 3],
    pub from: f64,
    pub to: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightRamp {
    pub from: f64,
    pub to: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerRefRamp {
    pub index: usize,
    pub from: f64,
    pub to: f64,
}

/// Spatial mask controlling where a [`LookLayer`] appears.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerMask {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing: Option<FacingRamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky: Option<Ramp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<HeightRamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<Ramp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<LayerRefRamp>,
    /// By the turn of the surface (`LookWear::reach` around the point): edges, or hollows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve: Option<CurveRamp>,
}

/// Procedural surface pattern layer evaluated in world/object space in the shader.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LookLayer {
    pub noise: LayerNoise,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<LayerBasis>,
    pub scale: LayerScale,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub octaves: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_amount: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_shade: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_warp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_vary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crevice: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<LayerMask>,
}

/// Visual appearance separated from physical matter (`materials.ts:Look`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Look {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Linear RGB albedo.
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
    /// The share of the sun's light that comes through its matter, 0 (none) to 1: leaves seen against the light.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translucency: Option<f64>,
    /// Its edges paler, its hollows darker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wear: Option<LookWear>,
    /// Its relief finer than a voxel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<LookGrain>,
    /// What it shows of the way a displaced rock is cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<LookCut>,
}

impl Look {
    /// Compare only visual look fields (ignoring `id` and `name`), matching `materials.ts:sameLook`.
    pub fn same_appearance(&self, other: &Look) -> bool {
        self.color == other.color
            && self.smooth == other.smooth
            && self.roughness == other.roughness
            && self.metallic == other.metallic
            && self.opacity == other.opacity
            && self.tint == other.tint
            && self.emission == other.emission
            && self.intensity == other.intensity
            && self.variation == other.variation
            && self.sway == other.sway
            && self.outline == other.outline
            && self.blend == other.blend
            && self.layers == other.layers
            && self.surface == other.surface
            && self.translucency == other.translucency
            && self.wear == other.wear
            && self.grain == other.grain
            && self.cut == other.cut
    }
}

/// Complete palette entry combining physical matter properties and resolved look fields.
/// SI units: density in kg/m³, strength in Pa, hardness in `[0, 1]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Material {
    pub id: String,
    pub name: String,
    /// Linear RGB albedo.
    pub color: [f64; 3],
    pub density: f64,
    pub strength: f64,
    pub hardness: f64,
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
    /// Its friction against what it touches (Coulomb's, the two's mean: Rapier's `Average`); else [`default_friction`] of its matter.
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
    /// The share of the sun's light that comes through its matter, 0 (none) to 1: leaves seen against the light.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translucency: Option<f64>,
    /// Its edges paler, its hollows darker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wear: Option<LookWear>,
    /// Its relief finer than a voxel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<LookGrain>,
    /// What it shows of the way a displaced rock is cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<LookCut>,
    /// Physical matter index (its own index for base materials; `26` for built-in paints).
    pub matter: u8,
    /// Visual look index.
    pub look: u8,
}

impl Material {
    pub fn to_look(&self) -> Look {
        Look {
            id: self.id.clone(),
            name: Some(self.name.clone()),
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
            blend: self.blend.clone(),
            layers: self.layers.clone(),
            surface: self.surface,
            translucency: self.translucency,
            wear: self.wear,
            grain: self.grain,
            cut: self.cut,
        }
    }

    /// Overwrite all visual look fields from `look`, keeping physical properties intact.
    pub fn apply_look_fields(&mut self, look: &Look) {
        self.color = look.color;
        self.smooth = look.smooth;
        self.roughness = look.roughness;
        self.metallic = look.metallic;
        self.opacity = look.opacity;
        self.tint = look.tint;
        self.emission = look.emission;
        self.intensity = look.intensity;
        self.variation = look.variation;
        self.sway = look.sway;
        self.outline = look.outline;
        self.blend = look.blend.clone();
        self.layers = look.layers.clone();
        self.surface = look.surface;
        self.translucency = look.translucency;
        self.wear = look.wear;
        self.grain = look.grain;
        self.cut = look.cut;
    }

    fn base(id: &str, name: &str, color: [f64; 3], density: f64, strength: f64, hardness: f64) -> Self {
        Self {
            id: id.to_owned(),
            name: name.to_owned(),
            color,
            density,
            strength,
            hardness,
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
    }

    fn with_mech(mut self, e: f64, p: f64, t: f64, c: f64) -> Self {
        self.elasticity = Some(e);
        self.plasticity = Some(p);
        self.tensile = Some(t);
        self.compliance = Some(c);
        self
    }
}

/// Validate a look's pattern layers (`LookLayer` list), returning `Err(english_message)` on invalid input.
pub fn validate_layers(layers: &[LookLayer]) -> Result<(), String> {
    if layers.len() > LAYER_MOST {
        return Err(format!("layers: at most {LAYER_MOST} layers allowed"));
    }
    let fin = |v: f64, lo: f64, hi: f64| v.is_finite() && v >= lo && v <= hi;
    let check_ramp = |r: Ramp, w: &str, name: &str| -> Result<(), String> {
        if !r.from.is_finite() || !r.to.is_finite() || r.from == r.to {
            Err(format!("{w}.mask.{name}: distinct finite `from` and `to` required"))
        } else {
            Ok(())
        }
    };

    for (i, l) in layers.iter().enumerate() {
        let w = format!("layers[{i}]");
        let axes = l.scale.as_axes();
        if !axes.iter().all(|&v| fin(v, 0.001, 1000.0)) {
            return Err(format!("{w}.scale: expected value(s) in 0.001..=1000 m"));
        }
        if let Some(oct) = l.octaves {
            if oct < 1 || oct > LAYER_OCTAVES {
                return Err(format!("{w}.octaves: expected integer in 1..={LAYER_OCTAVES}"));
            }
        }
        if let Some(warp) = l.warp {
            if !fin(warp, 0.0, 100.0) {
                return Err(format!("{w}.warp: expected value in 0..=100 m"));
            }
        }
        if l.basis.is_some() && l.noise == LayerNoise::Cells {
            return Err(format!("{w}.basis: only valid for `fractal` or `ridged`"));
        }
        if let Some(col) = l.color {
            if !col.iter().all(|&v| fin(v, 0.0, 64.0)) {
                return Err(format!("{w}.color: expected [r, g, b] in 0..=64"));
            }
        }
        if let Some(low) = l.low {
            if !low.iter().all(|&v| fin(v, 0.0, 64.0)) {
                return Err(format!("{w}.low: expected [r, g, b] in 0..=64"));
            }
        }
        if let Some(amt) = l.amount {
            if !fin(amt, 0.0, 4.0) {
                return Err(format!("{w}.amount: expected value in 0..=4"));
            }
        }
        if let Some(la) = l.low_amount {
            if !fin(la, 0.0, 4.0) {
                return Err(format!("{w}.lowAmount: expected value in 0..=4"));
            }
            if l.low.is_none() {
                return Err(format!("{w}.lowAmount: requires `low`"));
            }
        }
        if let Some(edge) = l.edge {
            if !fin(edge, 0.0, 1.0) {
                return Err(format!("{w}.edge: expected value in 0..=1"));
            }
        }
        if let Some(es) = l.edge_shade {
            if !fin(es, 0.0, 1.0) {
                return Err(format!("{w}.edgeShade: expected value in 0..=1"));
            }
        }
        if let Some(ew) = l.edge_warp {
            if !fin(ew, 0.0, 1.0) {
                return Err(format!("{w}.edgeWarp: expected value in 0..=1"));
            }
            if l.noise != LayerNoise::Cells {
                return Err(format!("{w}.edgeWarp: only valid for `cells`"));
            }
        }
        if let Some(ev) = l.edge_vary {
            if !fin(ev, 0.0, 1.0) {
                return Err(format!("{w}.edgeVary: expected value in 0..=1"));
            }
            if l.noise != LayerNoise::Cells {
                return Err(format!("{w}.edgeVary: only valid for `cells`"));
            }
        }
        if let Some(cr) = l.crevice {
            if !fin(cr, 0.0, 1.0) {
                return Err(format!("{w}.crevice: expected value in 0..=1"));
            }
        }
        if let Some(r) = l.roughness {
            if !fin(r, -1.0, 1.0) {
                return Err(format!("{w}.roughness: expected value in -1..=1"));
            }
        }
        if let Some(seed) = l.seed {
            if seed >= 65536 {
                return Err(format!("{w}.seed: expected integer in 0..=65535"));
            }
        }
        if let Some(bump) = l.bump {
            if !fin(bump, 0.0, 20.0) {
                return Err(format!("{w}.bump: expected value in 0..=20 cm"));
            }
        }
        if let Some(ref m) = l.mask {
            if let Some(f) = m.facing {
                check_ramp(Ramp { from: f.from, to: f.to }, &w, "facing")?;
                let len = (f.axis[0] * f.axis[0] + f.axis[1] * f.axis[1] + f.axis[2] * f.axis[2]).sqrt();
                if !f.axis.iter().all(|v| v.is_finite()) || len <= 1e-6 {
                    return Err(format!("{w}.mask.facing.axis: non-zero finite [x, y, z] required"));
                }
            }
            if let Some(r) = m.sky {
                check_ramp(r, &w, "sky")?;
            }
            if let Some(h) = m.height {
                check_ramp(Ramp { from: h.from, to: h.to }, &w, "height")?;
            }
            if let Some(r) = m.distance {
                check_ramp(r, &w, "distance")?;
            }
            if let Some(lr) = m.layer {
                check_ramp(Ramp { from: lr.from, to: lr.to }, &w, "layer")?;
                if lr.index >= i {
                    return Err(format!(
                        "{w}.mask.layer.index: must reference an earlier layer (0..{i})"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Construct the 37 built-in materials (`0..37`) and their corresponding built-in looks.
/// Indices are frozen to maintain exact compatibility with `voxel-scene/1` scenes and saves.
/// The oracle's one friction for every contact (`setFriction(.65)`).
pub const ORACLE_FRICTION: f64 = 0.65;

/// A matter's friction by its id where its material gives none: what grips (grass, soil, foliage, rubber) more than the oracle's 0.65,
/// what slides (snow, metals, glass, water) less; any other matter the oracle's.
pub fn default_friction(id: &str) -> f64 {
    match id {
        "rubber" => 1.0,
        "grass" | "soil" | "foliage" | "stem" | "petal" | "cactus" | "moss" => 0.9,
        "gravel" | "ash" | "cloth" => 0.8,
        "sand" | "concrete" | "brick" | "stone" | "limestone" | "terracotta" => 0.75,
        "wood" => 0.65,
        "plastic" | "pcb" => 0.5,
        "steel" | "copper" | "aluminium" | "porcelain" => 0.45,
        "glass" | "mirror" => 0.4,
        "snow" => 0.3,
        "water" => 0.1,
        _ => ORACLE_FRICTION,
    }
}

pub fn builtin_materials_and_looks() -> (Vec<Material>, Vec<Look>) {
    let mut mats = Vec::with_capacity(BUILT_IN);

    // 0: air
    mats.push(Material::base("air", "Air", [0.0, 0.0, 0.0], 0.0, 0.0, 0.0));

    // 1: steel
    let mut m = Material::base("steel", "Steel", [0.26, 0.33, 0.4], 7850.0, 250e6, 0.9)
        .with_mech(0.01, 0.12, 0.18, 1e-9);
    m.tear = Some(20.0);
    m.roughness = Some(0.35);
    m.metallic = Some(1.0);
    mats.push(m);

    // 2: plastic
    let mut m = Material::base("plastic", "Plastic", [0.045, 0.065, 0.085], 1100.0, 45e6, 0.35)
        .with_mech(0.08, 0.2, 0.25, 1e-6);
    m.roughness = Some(0.4);
    m.burn = Some(BurnSpec { ignite: 0.35, time: 8.0, heat: 0.8, rest: Some("ash".into()) });
    mats.push(m);

    // 3: wood
    let mut m = Material::base("wood", "Wood", [0.38, 0.19, 0.08], 650.0, 35e6, 0.45)
        .with_mech(0.03, 0.02, 0.15, 1e-7);
    m.splinter = Some(6.0);
    m.splinter_work = Some(1100.0);
    m.variation = Some(0.25);
    m.burn = Some(BurnSpec { ignite: 0.45, time: 12.0, heat: 1.0, rest: Some("ash".into()) });
    m.flaws = Some(FlawSettings {
        cracks: Some(FlawCracksSpec {
            share: 0.3,
            length: Some(ScalarOrRange::Range([0.4, 1.0])),
            size: Some(ScalarOrRange::Range([16.0, 40.0])),
            depth: ScalarOrRange::Range([1.0, 2.5]),
            jag: Some(0.5),
            along: Some("grain".into()),
            lips: None,
            edge: None,
        }),
        ..Default::default()
    });
    mats.push(m);

    // 4: pcb
    let mut m = Material::base("pcb", "Circuit Board", [0.045, 0.32, 0.17], 1850.0, 18e6, 0.25)
        .with_mech(0.01, 0.01, 0.12, 1e-7);
    m.roughness = Some(0.5);
    mats.push(m);

    // 5: rubber
    let mut m = Material::base("rubber", "Rubber", [0.95, 0.19, 0.04], 1100.0, 12e6, 0.12)
        .with_mech(0.92, 0.08, 0.85, 2e-6);
    m.shape_compliance = Some(1.2e-3);
    m.damping_ratio = Some(0.2);
    m.restitution = Some(0.7);
    m.roughness = Some(0.9);
    m.burn = Some(BurnSpec { ignite: 0.2, time: 14.0, heat: 0.8, rest: Some("ash".into()) });
    mats.push(m);

    // 6: copper
    let mut m = Material::base("copper", "Copper", [0.8, 0.38, 0.1], 8960.0, 70e6, 0.5)
        .with_mech(0.03, 0.4, 0.32, 1e-7);
    m.roughness = Some(0.3);
    m.metallic = Some(1.0);
    mats.push(m);

    // 7: foam
    let mut m = Material::base("foam", "Fabric / Foam", [0.31, 0.24, 0.65], 80.0, 120e3, 0.06)
        .with_mech(0.72, 0.16, 0.65, 8e-6);
    m.shape_compliance = Some(0.02);
    m.damping_ratio = Some(1.2);
    m.restitution = Some(0.05);
    m.burn = Some(BurnSpec { ignite: 0.7, time: 3.0, heat: 0.7, rest: None });
    mats.push(m);

    // 8: aluminium
    let mut m = Material::base("aluminium", "Aluminium", [0.5, 0.6, 0.67], 2700.0, 100e6, 0.6)
        .with_mech(0.02, 0.3, 0.2, 1e-8);
    m.tear = Some(14.0);
    m.roughness = Some(0.3);
    m.metallic = Some(1.0);
    mats.push(m);

    // 9: porcelain
    let mut m = Material::base("porcelain", "Porcelain", [0.81, 0.82, 0.73], 2400.0, 4e6, 0.22)
        .with_mech(0.01, 0.0, 0.025, 1e-9);
    m.brittle = Some(true);
    m.break_speed = Some(2.5);
    m.roughness = Some(0.12);
    mats.push(m);

    // 10: water
    let mut m = Material::base("water", "Water", [0.035, 0.32, 0.43], 1000.0, 0.0, 0.0);
    m.viscosity = Some(0.035);
    m.smooth = Some(true);
    m.roughness = Some(0.05);
    m.opacity = Some(0.25);
    m.tint = Some([0.55, 0.8, 0.85]);
    mats.push(m);

    // 11: mirror
    let mut m = Material::base("mirror", "Mirror", [0.84, 0.91, 0.93], 2500.0, 6e6, 0.18)
        .with_mech(0.0, 0.0, 0.025, 1e-9);
    m.brittle = Some(true);
    m.break_speed = Some(2.0);
    m.roughness = Some(0.02);
    m.metallic = Some(1.0);
    mats.push(m);

    // 12: concrete
    let mut m = Material::base("concrete", "Concrete", [0.19, 0.235, 0.26], 2300.0, 25e6, 0.75)
        .with_mech(0.0, 0.0, 0.03, 1e-9);
    m.fracture = Some(FractureSpec {
        speed: 4.0,
        energy: 20e3,
        piece: [20.0, 50.0],
        reach: 1.7,
        dust: 0.1,
        span: 450.0,
        core: 0.5,
    });
    m.flaws = Some(FlawSettings {
        pits: Some(FlawPitsSpec {
            share: 0.6,
            size: ScalarOrRange::Range([1.0, 2.0]),
            depth: ScalarOrRange::Range([1.2, 2.5]),
        }),
        ..Default::default()
    });
    mats.push(m);

    // 13: light
    let mut m = Material::base("light", "Light", [1.0, 0.84, 0.59], 1200.0, 8e6, 0.2)
        .with_mech(0.0, 0.0, 0.03, 1e-9);
    m.emission = Some([1.8, 1.5, 1.1]);
    mats.push(m);

    // 14: terracotta
    let mut m = Material::base("terracotta", "Terracotta", [0.66, 0.3, 0.17], 1900.0, 5e6, 0.3)
        .with_mech(0.0, 0.0, 0.03, 1e-9);
    m.brittle = Some(true);
    m.break_speed = Some(3.0);
    mats.push(m);

    // 15: soil
    let mut m = Material::base("soil", "Soil", [0.2, 0.13, 0.08], 1100.0, 5e4, 0.04)
        .with_mech(0.0, 0.5, 0.2, 1e-6);
    m.smooth = Some(true);
    m.crumble = Some(CrumbleSpec { overhang: 4, span: 120, piece: Some(3), keep: None });
    m.imprint = Some(ImprintSpec {
        depth: 0.01,
        pressure: 30000.0,
        n: 0.8,
        max: Some(0.2),
        packed: None,
        rim: Some(0.4),
        yield_pressure: None,
    });
    m.variation = Some(0.5);
    mats.push(m);

    // 16: foliage
    let mut m = Material::base("foliage", "Foliage", [0.16, 0.44, 0.14], 40.0, 2e6, 0.05)
        .with_mech(0.3, 0.1, 0.3, 1e-6);
    m.smooth = Some(true);
    m.variation = Some(0.5);
    m.sway = Some(0.8);
    m.burn = Some(BurnSpec { ignite: 1.0, time: 2.5, heat: 1.0, rest: None });
    mats.push(m);

    // 17: stem
    let mut m = Material::base("stem", "Stem", [0.33, 0.42, 0.13], 800.0, 8e6, 0.15)
        .with_mech(0.2, 0.1, 0.2, 1e-7);
    m.bends = Some(true);
    m.burn = Some(BurnSpec { ignite: 0.9, time: 2.5, heat: 0.7, rest: None });
    mats.push(m);

    // 18: sand
    let mut m = Material::base("sand", "Sand", [0.83, 0.69, 0.45], 1600.0, 2e4, 0.03)
        .with_mech(0.0, 0.6, 0.05, 1e-6);
    m.smooth = Some(true);
    m.granular = Some(GranularSpec { repose: 34.0 });
    m.imprint = Some(ImprintSpec {
        depth: 0.018,
        pressure: 30000.0,
        n: 1.1,
        max: Some(0.25),
        packed: None,
        rim: Some(0.5),
        yield_pressure: None,
    });
    m.variation = Some(0.3);
    mats.push(m);

    // 19: stone
    let mut m = Material::base("stone", "Stone", [0.46, 0.44, 0.41], 2600.0, 60e6, 0.8)
        .with_mech(0.0, 0.0, 0.04, 1e-9);
    m.crumble = Some(CrumbleSpec { overhang: 96, span: 800, piece: Some(4), keep: Some(true) });
    m.loose = Some("gravel".into());
    m.fracture = Some(FractureSpec {
        speed: 5.0,
        energy: 30e3,
        piece: [20.0, 50.0],
        reach: 1.5,
        dust: 0.1,
        span: 350.0,
        core: 0.5,
    });
    m.flaws = Some(FlawSettings {
        chips: Some(FlawPitsSpec {
            share: 0.8,
            size: ScalarOrRange::Range([1.5, 3.0]),
            depth: ScalarOrRange::Range([1.0, 2.5]),
        }),
        cracks: Some(FlawCracksSpec {
            share: 0.15,
            length: Some(ScalarOrRange::Range([0.35, 0.9])),
            size: Some(ScalarOrRange::Range([10.0, 24.0])),
            depth: ScalarOrRange::Range([1.5, 4.0]),
            jag: Some(1.0),
            along: None,
            lips: None,
            edge: None,
        }),
        pits: Some(FlawPitsSpec {
            share: 0.3,
            size: ScalarOrRange::Range([1.0, 1.8]),
            depth: ScalarOrRange::Range([1.0, 2.0]),
        }),
        ..Default::default()
    });
    mats.push(m);

    // 20: snow
    let mut m = Material::base("snow", "Snow", [0.88, 0.91, 0.95], 400.0, 1e4, 0.02)
        .with_mech(0.0, 0.7, 0.02, 1e-6);
    m.smooth = Some(true);
    m.granular = Some(GranularSpec { repose: 40.0 });
    m.imprint = Some(ImprintSpec {
        depth: 0.04,
        pressure: 30000.0,
        n: 1.4,
        max: Some(0.45),
        packed: Some("packed-snow".into()),
        rim: None,
        yield_pressure: None,
    });
    m.roughness = Some(0.6);
    m.variation = Some(0.06);
    mats.push(m);

    // 21: grass
    let mut m = Material::base("grass", "Grass", [0.3, 0.45, 0.16], 1300.0, 6e4, 0.05)
        .with_mech(0.0, 0.4, 0.2, 1e-6);
    m.smooth = Some(true);
    m.crumble = Some(CrumbleSpec { overhang: 4, span: 120, piece: Some(3), keep: None });
    m.loose = Some("soil".into());
    m.imprint = Some(ImprintSpec {
        depth: 0.005,
        pressure: 30000.0,
        n: 0.8,
        max: Some(0.12),
        packed: Some("soil".into()),
        rim: Some(0.3),
        yield_pressure: None,
    });
    m.variation = Some(0.85);
    m.burn = Some(BurnSpec { ignite: 0.9, time: 3.0, heat: 0.7, rest: Some("ash".into()) });
    mats.push(m);

    // 22: limestone
    let mut m = Material::base("limestone", "Limestone", [0.74, 0.64, 0.47], 2400.0, 40e6, 0.6)
        .with_mech(0.0, 0.0, 0.04, 1e-9);
    m.crumble = Some(CrumbleSpec { overhang: 96, span: 800, piece: Some(4), keep: Some(true) });
    m.loose = Some("gravel".into());
    m.fracture = Some(FractureSpec {
        speed: 5.0,
        energy: 25e3,
        piece: [20.0, 50.0],
        reach: 1.6,
        dust: 0.1,
        span: 350.0,
        core: 0.5,
    });
    m.flaws = Some(FlawSettings {
        chips: Some(FlawPitsSpec {
            share: 0.8,
            size: ScalarOrRange::Range([1.5, 3.0]),
            depth: ScalarOrRange::Range([1.0, 2.5]),
        }),
        cracks: Some(FlawCracksSpec {
            share: 0.15,
            length: Some(ScalarOrRange::Range([0.35, 0.9])),
            size: Some(ScalarOrRange::Range([10.0, 24.0])),
            depth: ScalarOrRange::Range([1.5, 4.0]),
            jag: Some(1.0),
            along: None,
            lips: None,
            edge: None,
        }),
        pits: Some(FlawPitsSpec {
            share: 0.4,
            size: ScalarOrRange::Range([1.0, 1.8]),
            depth: ScalarOrRange::Range([1.0, 2.0]),
        }),
        ..Default::default()
    });
    mats.push(m);

    // 23: petal
    let mut m = Material::base("petal", "Petal", [0.82, 0.18, 0.22], 300.0, 1e5, 0.01)
        .with_mech(0.2, 0.2, 0.2, 1e-6);
    m.bends = Some(true);
    m.burn = Some(BurnSpec { ignite: 1.0, time: 1.5, heat: 0.5, rest: None });
    mats.push(m);

    // 24: cactus
    let mut m = Material::base("cactus", "Cactus", [0.2, 0.38, 0.18], 900.0, 3e6, 0.1)
        .with_mech(0.2, 0.1, 0.3, 1e-7);
    m.smooth = Some(true);
    mats.push(m);

    // 25: cloth
    let mut m = Material::base("cloth", "Cloth", [0.62, 0.22, 0.16], 400.0, 5e5, 0.02)
        .with_mech(0.3, 0.3, 0.5, 1e-6);
    m.burn = Some(BurnSpec { ignite: 0.9, time: 3.0, heat: 0.7, rest: None });
    mats.push(m);

    // 26..31: built-in paints (all share physical matter = 26 `paint-white`)
    let paints = [
        ("paint-white", "White Paint", [0.8, 0.8, 0.77]),
        ("paint-black", "Black Paint", [0.02, 0.02, 0.022]),
        ("paint-red", "Red Paint", [0.62, 0.035, 0.03]),
        ("paint-yellow", "Yellow Paint", [0.85, 0.58, 0.05]),
        ("paint-green", "Green Paint", [0.05, 0.33, 0.07]),
        ("paint-blue", "Blue Paint", [0.03, 0.11, 0.52]),
    ];
    for (id, name, color) in paints {
        mats.push(
            Material::base(id, name, color, 1400.0, 20e6, 0.3)
                .with_mech(0.02, 0.05, 0.1, 1e-7),
        );
    }

    // 32: gravel
    let mut m = Material::base("gravel", "Gravel", [0.34, 0.32, 0.3], 1700.0, 3e4, 0.06)
        .with_mech(0.0, 0.5, 0.02, 1e-6);
    m.granular = Some(GranularSpec { repose: 38.0 });
    m.imprint = Some(ImprintSpec {
        depth: 0.008,
        pressure: 30000.0,
        n: 1.0,
        max: Some(0.1),
        packed: None,
        rim: Some(0.3),
        yield_pressure: None,
    });
    mats.push(m);

    // 33: packed-snow
    let mut m = Material::base("packed-snow", "Packed Snow", [0.64, 0.71, 0.82], 560.0, 3e4, 0.03)
        .with_mech(0.0, 0.6, 0.05, 1e-6);
    m.smooth = Some(true);
    m.roughness = Some(0.45);
    m.imprint = Some(ImprintSpec {
        depth: 0.005,
        pressure: 30000.0,
        n: 1.4,
        max: Some(0.12),
        packed: None,
        rim: None,
        yield_pressure: Some(150000.0),
    });
    mats.push(m);

    // 34: glass
    let mut m = Material::base("glass", "Glass", [0.75, 0.84, 0.86], 2500.0, 7e6, 0.2)
        .with_mech(0.0, 0.0, 0.02, 1e-9);
    m.brittle = Some(true);
    m.break_speed = Some(3.0);
    mats.push(m);

    // 35: ash
    let mut m = Material::base("ash", "Ash", [0.16, 0.155, 0.15], 500.0, 1e4, 0.02)
        .with_mech(0.0, 0.2, 0.001, 1e-6);
    m.smooth = Some(true);
    mats.push(m);

    // 36: brick
    let mut m = Material::base("brick", "Brick", [0.52, 0.2, 0.13], 1900.0, 15e6, 0.5)
        .with_mech(0.0, 0.0, 0.03, 1e-9);
    m.roughness = Some(0.85);
    m.variation = Some(0.35);
    m.fracture = Some(FractureSpec {
        speed: 3.0,
        energy: 8e3,
        piece: [10.0, 30.0],
        reach: 1.8,
        dust: 0.1,
        span: 250.0,
        core: 0.5,
    });
    m.flaws = Some(FlawSettings {
        chips: Some(FlawPitsSpec {
            share: 0.7,
            size: ScalarOrRange::Range([1.0, 2.5]),
            depth: ScalarOrRange::Range([0.8, 2.0]),
        }),
        ..Default::default()
    });
    mats.push(m);

    debug_assert_eq!(mats.len(), BUILT_IN);

    let paint_white_idx = mats.iter().position(|x| x.id == "paint-white").unwrap() as u8;
    let mut looks = Vec::with_capacity(BUILT_IN);
    for (i, m) in mats.iter_mut().enumerate() {
        let idx = i as u8;
        m.look = idx;
        m.matter = if m.id.starts_with("paint-") {
            paint_white_idx
        } else {
            idx
        };
        looks.push(m.to_look());
    }

    (mats, looks)
}
