//! Built-in procedural voxel generators (`procedural.ts` parity).
//!
//! Includes `solid`, `superellipsoid`, `vase`, `pot`, `wire`, `tiled-floor`, `panelled-wall`,
//! `lit-ceiling`, `plant`, `tree` (Phases 41.6, 42.5, 42.6 with crown frond anchors), and
//! `terrain` (dunes, lee slip faces, wind ripples, undulations, mounds, ridged mountains,
//! heightmaps, relief curves, rivers/levees, pyramids, zones, surface/soil/under/cell rules,
//! 3D overhangs, volumetric inclusions, quadratic B-spline caves, and lying snow).
//!
//! All compiled generators are `Send + Sync` with zero global mutable scratch buffers.

use std::cell::RefCell;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use bytemuck::{Pod, Zeroable};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_math::{IVec3, Mulberry32, hypot2, hypot3, js_cos, js_sin, rule_hash};
use tp_voxel::{BRICK_CELLS, MaterialRef, Palette, VoxelGenerator, encode_normal};

use crate::error::SceneError;
use crate::format::{GeneratorParams, Prefab, ResolvedGrids};
use crate::geometry::{CompiledGeometry, compile_geometry, geometry_size};
use crate::displacement::{
    DisplacedBlock, DisplacedColumns, DisplacementSpecs, Displacements, HeightField, HeightTile, LaneRuns, ReliefSource, TILE, build_displacements, make_guides,
};
use crate::heightmap::{HeightGrid, HeightmapSpec, shared_height_grid, grid_at, grid_range, grid_range_here};
use crate::inclusions::{
    InclusionCache, InclusionSpec, Inclusions, PART_WORDS, build_inclusions, inclusion_at,
    inclusions_touch, parts_in,
};
use crate::prefab::{CompiledPrefab, compile_prefab, prefab_size, scale_prefab};
use crate::relief_curves::{CurveSpec, ReliefCurve, build_relief_curves, curves_at, curves_bound};
use crate::zones::{
    ZoneMaps, ZoneSpec, build_zone_maps, in_zone, make_slope_zones, zone_bound, zone_chance,
    zone_span, zone_weight,
};

pub use crate::fronds::ANCHOR_WORDS;

/// Built-in generator type names recognized by validation and compilation.
pub const BUILT_IN_GENERATORS: &[&str] = &[
    "solid",
    "superellipsoid",
    "vase",
    "pot",
    "wire",
    "plant",
    "tiled-floor",
    "panelled-wall",
    "lit-ceiling",
    "tree",
    "terrain",
    "prefab",
    "model",
];

pub fn is_known_generator(kind: &str) -> bool {
    BUILT_IN_GENERATORS.contains(&kind)
}

pub fn is_scalable_generator(kind: &str) -> bool {
    kind == "terrain"
}

/// Lying snow cover state passed to terrain generation (Phase 32.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowCover {
    pub depth: f64,
    pub floor: f64,
    pub matter: u8,
}

/// Shared live lying-snow state read on every call by kept terrain generators
/// (`ChunkJob.snow`, Phase 32.4). Never copied into a generator by value: changing
/// `depth` or `floor` immediately takes effect on every cached relief.
#[derive(Debug)]
pub struct SharedSnow {
    depth_bits: AtomicU64,
    floor_bits: AtomicU64,
    matter: u8,
}

impl SharedSnow {
    pub fn new(depth: f64, floor: f64, matter: u8) -> Self {
        Self {
            depth_bits: AtomicU64::new(depth.to_bits()),
            floor_bits: AtomicU64::new(floor.to_bits()),
            matter,
        }
    }

    pub fn from_cover(cover: SnowCover) -> Self {
        Self::new(cover.depth, cover.floor, cover.matter)
    }

    #[inline]
    pub fn depth(&self) -> f64 {
        f64::from_bits(self.depth_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn floor(&self) -> f64 {
        f64::from_bits(self.floor_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn floor_bits(&self) -> u64 {
        self.floor_bits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn matter(&self) -> u8 {
        self.matter
    }

    #[inline]
    pub fn set_depth(&self, depth: f64) {
        self.depth_bits.store(depth.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_floor(&self, floor: f64) {
        self.floor_bits.store(floor.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set(&self, depth: f64, floor: f64) {
        self.set_depth(depth);
        self.set_floor(floor);
    }

    #[inline]
    pub fn cover(&self) -> SnowCover {
        SnowCover {
            depth: self.depth(),
            floor: self.floor(),
            matter: self.matter,
        }
    }
}

/// Context passed when creating a procedural generator.
pub struct GeneratorContext<'a> {
    pub seed: i32,
    pub palette: &'a Palette,
    pub object_material: &'a str,
    pub prefabs: &'a FxHashMap<String, Prefab>,
    pub offset: [i32; 3],
    pub scale: i32,
    /// The scale a given relief is read at, where it is coarser than `scale` (`HeightGrid::at_scale`).
    pub read: i32,
    pub tree: bool,
    pub inside: bool,
    pub snow: Option<Arc<SharedSnow>>,
    pub resolved_grids: Option<&'a ResolvedGrids>,
    /// What a relief of the same params built and this one takes as it is (`TerrainGenerator::parts`).
    pub parts: Option<ReliefParts>,
    /// The scene's models' data, for the `model` generator.
    pub models: Option<&'a FxHashMap<String, Arc<crate::models::ModelData>>>,
}

/// What a terrain relief builds from its params alone, shared by the next reliefs of the same params (the oracle builds them
/// once per thread: `makeSlopeZones`, the rivers' index, the height grid): built again for each column, the zones (their
/// slopes made) and the height grid (its pyramids) took 125 ms of a `test-landscape` column's 130. The rivers and the caves'
/// field keep caches behind locks (their cells' index, the caves' lattice corners): they stay within a thread
/// ([`Self::for_another_thread`]); shared by six, the caves' lock made each column 8 times slower than on one thread.
#[derive(Clone)]
pub struct ReliefParts {
    pub zones: Arc<ZoneMaps>,
    pub rivers: Option<Arc<RiverSet>>,
    pub grid: Option<Arc<HeightGrid>>,
    pub cave: Option<Arc<CaveField>>,
    /// The relief read every few voxels, for its displacement: kept within a thread, as the caves' lattice.
    pub heights: Option<Arc<HeightTiles>>,
}

/// The relief's tiles read so far, by the size of their cells and their place.
pub type HeightTiles = Mutex<(FxHashMap<(i32, i32, i32), Arc<HeightTile>>, LaneRuns)>;

impl ReliefParts {
    /// The parts another thread may share: the immutable ones (its zones and height grid); it builds its rivers and caves
    /// once, at its first relief.
    pub fn for_another_thread(&self) -> Self {
        Self { zones: Arc::clone(&self.zones), rivers: None, grid: self.grid.clone(), cave: None, heights: None }
    }

    /// Fill in what it lacks from the parts of a relief made with it (the rivers and caves a thread built).
    pub fn fill_from(&mut self, made: &ReliefParts) {
        if self.rivers.is_none() {
            self.rivers = made.rivers.clone();
        }
        if self.cave.is_none() {
            self.cave = made.cave.clone();
        }
        if self.heights.is_none() {
            self.heights = made.heights.clone();
        }
    }
}

impl<'a> GeneratorContext<'a> {
    pub fn simple(
        seed: i32,
        palette: &'a Palette,
        object_material: &'a str,
        prefabs: &'a FxHashMap<String, Prefab>,
    ) -> Self {
        Self {
            seed,
            palette,
            object_material,
            prefabs,
            offset: [0, 0, 0],
            scale: 1,
            read: 1,
            tree: false,
            inside: false,
            snow: None,
            resolved_grids: None,
            parts: None,
            models: None,
        }
    }

    pub fn resolve_material(&self, id: &str) -> Result<u8, SceneError> {
        self.palette
            .material_index(MaterialRef::Id(id))
            .map_err(SceneError::from)
    }
}

// ============================================================================
// Unified BuiltGenerator wrapper
// ============================================================================

/// Any built-in or compiled voxel generator, uniformly `Send + Sync`.
pub enum BuiltGenerator {
    Solid(SolidGenerator),
    Superellipsoid(SuperellipsoidGenerator),
    Vase(VaseGenerator),
    Pot(PotGenerator),
    Wire(WireGenerator),
    TiledFloor(TiledFloorGenerator),
    PanelledWall(PanelledWallGenerator),
    LitCeiling(LitCeilingGenerator),
    Plant(PlantGenerator),
    Tree(TreeGenerator),
    Terrain(TerrainGenerator),
    Prefab(CompiledPrefab),
    Geometry(CompiledGeometry),
    Custom(Arc<dyn VoxelGenerator + Send + Sync>),
}

impl BuiltGenerator {
    pub fn anchors(&self) -> Option<&[f32]> {
        match self {
            BuiltGenerator::Tree(t) => t.anchors.as_deref(),
            _ => None,
        }
    }

    /// The palette entry of a tree's crown.
    pub fn crown(&self) -> Option<u8> {
        match self {
            BuiltGenerator::Tree(t) => Some(t.foliage),
            _ => None,
        }
    }

    /// Whether a tree's crown is of needles (a conifer's).
    pub fn needles(&self) -> Option<bool> {
        match self {
            BuiltGenerator::Tree(t) => Some(t.needles),
            _ => None,
        }
    }

    /// A tree's crown seen from above ([`TreeGenerator::crown_profile`]).
    pub fn crown_profile(&self) -> Option<[f64; 4]> {
        match self {
            BuiltGenerator::Tree(t) => t.crown_profile(),
            _ => None,
        }
    }

    pub fn distance(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        match self {
            BuiltGenerator::Superellipsoid(g) => Some(g.distance(x, y, z)),
            BuiltGenerator::Geometry(g) => Some(g.distance(x, y, z)),
            _ => None,
        }
    }

    pub fn as_terrain(&self) -> Option<&TerrainGenerator> {
        match self {
            BuiltGenerator::Terrain(t) => Some(t),
            _ => None,
        }
    }

    /// A copy with caches of its own for another thread (a compiled document's: [`CompiledGeometry::fresh`]), `None` for a
    /// generator without caches behind locks.
    pub fn fresh(&self) -> Option<BuiltGenerator> {
        match self {
            BuiltGenerator::Geometry(g) => Some(BuiltGenerator::Geometry(g.fresh())),
            _ => None,
        }
    }

    pub fn as_geometry(&self) -> Option<&CompiledGeometry> {
        match self {
            BuiltGenerator::Geometry(g) => Some(g),
            _ => None,
        }
    }
}

impl VoxelGenerator for BuiltGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        match self {
            BuiltGenerator::Solid(g) => g.at(x, y, z),
            BuiltGenerator::Superellipsoid(g) => g.at(x, y, z),
            BuiltGenerator::Vase(g) => g.at(x, y, z),
            BuiltGenerator::Pot(g) => g.at(x, y, z),
            BuiltGenerator::Wire(g) => g.at(x, y, z),
            BuiltGenerator::TiledFloor(g) => g.at(x, y, z),
            BuiltGenerator::PanelledWall(g) => g.at(x, y, z),
            BuiltGenerator::LitCeiling(g) => g.at(x, y, z),
            BuiltGenerator::Plant(g) => g.at(x, y, z),
            BuiltGenerator::Tree(g) => g.at(x, y, z),
            BuiltGenerator::Terrain(g) => g.at(x, y, z),
            BuiltGenerator::Prefab(g) => g.at(x, y, z),
            BuiltGenerator::Geometry(g) => g.at(x, y, z),
            BuiltGenerator::Custom(g) => g.at(x, y, z),
        }
    }

    #[inline]
    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        match self {
            BuiltGenerator::Solid(g) => g.classify(lo, hi),
            BuiltGenerator::Tree(g) => g.classify(lo, hi),
            BuiltGenerator::Terrain(g) => g.classify(lo, hi),
            BuiltGenerator::Prefab(g) => g.classify(lo, hi),
            BuiltGenerator::Geometry(g) => g.classify(lo, hi),
            BuiltGenerator::Custom(g) => g.classify(lo, hi),
            _ => -1,
        }
    }

    fn for_another_thread(&self) -> Option<Box<dyn VoxelGenerator + Send + Sync>> {
        self.fresh().map(|g| Box::new(g) as _)
    }

    fn within(&self, lo: IVec3, hi: IVec3) -> Option<Box<dyn tp_voxel::GeneratorView + '_>> {
        match self {
            BuiltGenerator::Geometry(g) => g.within(lo, hi),
            BuiltGenerator::Custom(g) => g.within(lo, hi),
            _ => None,
        }
    }

    fn signed_distance(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        match self {
            BuiltGenerator::Custom(g) => g.signed_distance(x, y, z),
            _ => self.distance(x, y, z),
        }
    }

    fn has_distance(&self) -> bool {
        match self {
            BuiltGenerator::Superellipsoid(_) | BuiltGenerator::Geometry(_) => true,
            BuiltGenerator::Custom(g) => g.has_distance(),
            _ => false,
        }
    }

    fn block_level(&self) -> Option<u8> {
        match self {
            BuiltGenerator::Geometry(g) => g.block_level,
            BuiltGenerator::Custom(g) => g.block_level(),
            _ => None,
        }
    }

    #[inline]
    fn fill(&self, lo: IVec3, hi: IVec3, brick: &mut [u8; BRICK_CELLS]) -> u32 {
        match self {
            BuiltGenerator::Tree(g) => g.fill(lo, hi, brick),
            BuiltGenerator::Terrain(g) => g.fill(lo, hi, brick),
            BuiltGenerator::Prefab(g) => g.fill(lo, hi, brick),
            BuiltGenerator::Geometry(g) => g.fill(lo, hi, brick),
            BuiltGenerator::Custom(g) => g.fill(lo, hi, brick),
            _ => {
                let mut n = 0u32;
                for z in lo.z..hi.z {
                    for y in lo.y..hi.y {
                        let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                        for x in lo.x..hi.x {
                            let m = self.at(x, y, z);
                            if m != 0 {
                                brick[row + (x & 15) as usize] = m;
                                n += 1;
                            }
                        }
                    }
                }
                n
            }
        }
    }
}

/// Resolve the default voxel dimensions of a generator spec if it defines one (prefabs, models).
pub fn generator_default_size(
    kind: &str,
    params: &GeneratorParams,
    ctx: &GeneratorContext<'_>,
) -> Result<Option<[i32; 3]>, SceneError> {
    if kind == "model" {
        let id = params.get("model").and_then(Value::as_str).ok_or_else(|| SceneError::validation("model generator requires 'model'"))?;
        let data = ctx.models.and_then(|m| m.get(id)).ok_or_else(|| SceneError::validation(format!("model generator: unknown model '{id}'")))?;
        let part = params.get("part").and_then(Value::as_u64).map(|p| p as usize);
        return crate::models::ModelGenerator::from_palette(Arc::clone(data), part, ctx.palette).map(|g| Some(g.dims()));
    }
    if kind != "prefab" {
        return Ok(None);
    }
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| SceneError::validation("prefab generator requires 'name'"))?;
    let scale = params.get("scale").and_then(Value::as_f64);
    let prefab = ctx
        .prefabs
        .get(name)
        .ok_or_else(|| SceneError::UnknownPrefab(name.to_string()))?;
    let dims = match prefab {
        Prefab::Document(doc) => geometry_size(doc, scale.unwrap_or(1.0)),
        Prefab::Generator(gp) => {
            let s = scale.unwrap_or(1.0);
            [
                ((gp.size[0] as f64 * s).round() as i32).max(1),
                ((gp.size[1] as f64 * s).round() as i32).max(1),
                ((gp.size[2] as f64 * s).round() as i32).max(1),
            ]
        }
        Prefab::Parts(parts) => prefab_size(&scale_prefab(parts, scale.unwrap_or(1.0)))?,
    };
    Ok(Some(dims))
}

/// Instantiate any built-in generator by type name.
pub fn create_generator(
    kind: &str,
    params: &GeneratorParams,
    dims: [i32; 3],
    ctx: &GeneratorContext<'_>,
) -> Result<BuiltGenerator, SceneError> {
    let val = Value::Object(params.clone());
    match kind {
        "model" => {
            let id = params
                .get("model")
                .and_then(Value::as_str)
                .ok_or_else(|| SceneError::validation("model generator requires 'model'"))?;
            let data = ctx
                .models
                .and_then(|m| m.get(id))
                .ok_or_else(|| SceneError::validation(format!("model generator: unknown model '{id}'")))?;
            let part = params.get("part").and_then(Value::as_u64).map(|p| p as usize);
            let g = crate::models::ModelGenerator::from_palette(Arc::clone(data), part, ctx.palette)?;
            Ok(BuiltGenerator::Custom(Arc::new(g)))
        }
        "prefab" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| SceneError::validation("prefab generator requires 'name'"))?;
            let scale = params.get("scale").and_then(Value::as_f64);
            let prefab = ctx
                .prefabs
                .get(name)
                .ok_or_else(|| SceneError::UnknownPrefab(name.to_string()))?;
            match prefab {
                Prefab::Document(doc) => {
                    let fallback = ctx.resolve_material(ctx.object_material)?;
                    Ok(BuiltGenerator::Geometry(compile_geometry(
                        doc,
                        ctx.palette,
                        fallback,
                        scale.unwrap_or(1.0),
                        ctx.seed,
                        true,
                    )?))
                }
                Prefab::Generator(gp) => {
                    if gp.generator.kind == "prefab" {
                        return Err(SceneError::validation(format!(
                            "prefab '{name}': a generator prefab cannot reference 'prefab'"
                        )));
                    }
                    create_generator(&gp.generator.kind, &gp.generator.params, dims, ctx)
                }
                Prefab::Parts(parts) => {
                    let scaled = scale_prefab(parts, scale.unwrap_or(1.0));
                    let compiled = compile_prefab(&scaled, |id| ctx.resolve_material(id))?;
                    Ok(BuiltGenerator::Prefab(compiled))
                }
            }
        }
        "solid" => {
            let m_id = params
                .get("material")
                .and_then(Value::as_str)
                .unwrap_or(ctx.object_material);
            let m = ctx.resolve_material(m_id)?;
            Ok(BuiltGenerator::Solid(SolidGenerator { material: m }))
        }
        "superellipsoid" => {
            let m_id = params
                .get("material")
                .and_then(Value::as_str)
                .unwrap_or(ctx.object_material);
            let m = ctx.resolve_material(m_id)?;
            let exponent = params.get("exponent").and_then(Value::as_f64).unwrap_or(4.0);
            let threshold = params
                .get("threshold")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            Ok(BuiltGenerator::Superellipsoid(SuperellipsoidGenerator {
                material: m,
                dims,
                exponent,
                threshold,
            }))
        }
        "vase" => {
            let m_id = params
                .get("material")
                .and_then(Value::as_str)
                .unwrap_or(ctx.object_material);
            let m = ctx.resolve_material(m_id)?;
            Ok(BuiltGenerator::Vase(VaseGenerator {
                material: m,
                dims,
                radius: params.get("radius").and_then(Value::as_f64).unwrap_or(12.0),
                bulge: params.get("bulge").and_then(Value::as_f64).unwrap_or(2.0),
                wall: params.get("wall").and_then(Value::as_f64).unwrap_or(2.0),
                bottom: params.get("bottom").and_then(Value::as_f64).unwrap_or(3.0),
            }))
        }
        "pot" => {
            let m_id = params
                .get("material")
                .and_then(Value::as_str)
                .unwrap_or(ctx.object_material);
            let m = ctx.resolve_material(m_id)?;
            let fill = match params.get("fill").and_then(Value::as_str) {
                Some(id) => ctx.resolve_material(id)?,
                None => 0,
            };
            Ok(BuiltGenerator::Pot(PotGenerator {
                material: m,
                fill,
                dims,
                radius: params.get("radius").and_then(Value::as_f64).unwrap_or(12.0),
                flare: params.get("flare").and_then(Value::as_f64).unwrap_or(5.0),
                rim: params.get("rim").and_then(Value::as_f64).unwrap_or(1.5),
                rim_height: params
                    .get("rimHeight")
                    .and_then(Value::as_f64)
                    .unwrap_or(3.0),
                wall: params.get("wall").and_then(Value::as_f64).unwrap_or(2.0),
                bottom: params.get("bottom").and_then(Value::as_f64).unwrap_or(3.0),
                gap: params.get("gap").and_then(Value::as_f64).unwrap_or(4.0),
            }))
        }
        "wire" => {
            let m_id = params
                .get("material")
                .and_then(Value::as_str)
                .unwrap_or(ctx.object_material);
            let m = ctx.resolve_material(m_id)?;
            Ok(BuiltGenerator::Wire(WireGenerator {
                material: m,
                offset: params.get("offset").and_then(Value::as_f64).unwrap_or(2.0),
                amplitude: params
                    .get("amplitude")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.5),
                frequency: params
                    .get("frequency")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.18),
                half_width: params
                    .get("halfWidth")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.3),
                z_min: params.get("zMin").and_then(Value::as_i64).unwrap_or(2) as i32,
                z_max: params.get("zMax").and_then(Value::as_i64).unwrap_or(4) as i32,
            }))
        }
        "tiled-floor" => {
            let base = ctx.resolve_material(
                params
                    .get("base")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("tiled-floor requires 'base'"))?,
            )?;
            let tile = ctx.resolve_material(
                params
                    .get("tile")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("tiled-floor requires 'tile'"))?,
            )?;
            let joint = ctx.resolve_material(
                params
                    .get("joint")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("tiled-floor requires 'joint'"))?,
            )?;
            let base_height = params
                .get("baseHeight")
                .and_then(Value::as_i64)
                .unwrap_or(3) as i32;
            let spacing = params.get("spacing").and_then(Value::as_i64).unwrap_or(50) as i32;
            Ok(BuiltGenerator::TiledFloor(TiledFloorGenerator {
                base,
                tile,
                joint,
                base_height,
                spacing: spacing.max(1),
            }))
        }
        "panelled-wall" => {
            let panel = ctx.resolve_material(
                params
                    .get("panel")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("panelled-wall requires 'panel'"))?,
            )?;
            let frame = ctx.resolve_material(
                params
                    .get("frame")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("panelled-wall requires 'frame'"))?,
            )?;
            Ok(BuiltGenerator::PanelledWall(PanelledWallGenerator {
                panel,
                frame,
                spacing_x: params
                    .get("spacingX")
                    .and_then(Value::as_i64)
                    .unwrap_or(100)
                    .max(1) as i32,
                frame_width: params
                    .get("frameWidth")
                    .and_then(Value::as_i64)
                    .unwrap_or(2) as i32,
                spacing_y: params
                    .get("spacingY")
                    .and_then(Value::as_i64)
                    .unwrap_or(50)
                    .max(1) as i32,
                line_height: params
                    .get("lineHeight")
                    .and_then(Value::as_i64)
                    .unwrap_or(1) as i32,
            }))
        }
        "lit-ceiling" => {
            let base = ctx.resolve_material(
                params
                    .get("base")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("lit-ceiling requires 'base'"))?,
            )?;
            let light = ctx.resolve_material(
                params
                    .get("light")
                    .and_then(Value::as_str)
                    .ok_or_else(|| SceneError::validation("lit-ceiling requires 'light'"))?,
            )?;
            let read_pair = |key: &str, def: [i32; 2]| -> [i32; 2] {
                params
                    .get(key)
                    .and_then(Value::as_array)
                    .filter(|a| a.len() >= 2)
                    .map_or(def, |a| {
                        [
                            a[0].as_i64().unwrap_or(def[0] as i64) as i32,
                            a[1].as_i64().unwrap_or(def[1] as i64) as i32,
                        ]
                    })
            };
            let p = read_pair("period", [160, 180]);
            Ok(BuiltGenerator::LitCeiling(LitCeilingGenerator {
                base,
                light,
                period: [p[0].max(1), p[1].max(1)],
                from: read_pair("from", [35, 40]),
                to: read_pair("to", [105, 100]),
            }))
        }
        "plant" => {
            let stem_id = params.get("stem").and_then(Value::as_str).unwrap_or("stem");
            let leaf_id = params
                .get("leaves")
                .and_then(Value::as_str)
                .unwrap_or("foliage");
            let seed = params.get("seed").and_then(Value::as_i64).unwrap_or(4217) as i32;
            let stem_mat = ctx.resolve_material(stem_id)?;
            let leaf_mat = ctx.resolve_material(leaf_id)?;
            Ok(BuiltGenerator::Plant(PlantGenerator::new(
                dims, stem_mat, leaf_mat, seed,
            )))
        }
        "tree" => {
            let tp: TreeParams = serde_json::from_value(val).map_err(|e| {
                SceneError::validation(format!("tree generator params invalid: {e}"))
            })?;
            Ok(BuiltGenerator::Tree(TreeGenerator::new(&tp, dims, ctx)?))
        }
        "terrain" => {
            let mut tp: TerrainParams = serde_json::from_value(val).map_err(|e| {
                SceneError::validation(format!("terrain generator params invalid: {e}"))
            })?;
            if let Some(grids) = ctx.resolved_grids {
                tp.apply_resolved_grids(grids);
            }
            Ok(BuiltGenerator::Terrain(TerrainGenerator::new(
                &tp, dims, ctx,
            )?))
        }
        other => Err(SceneError::UnknownGenerator(other.to_string())),
    }
}

// ============================================================================
// Simple shape generators
// ============================================================================

#[derive(Debug, Clone)]
pub struct SolidGenerator {
    pub material: u8,
}

impl VoxelGenerator for SolidGenerator {
    #[inline]
    fn at(&self, _x: i32, _y: i32, _z: i32) -> u8 {
        self.material
    }
    #[inline]
    fn classify(&self, _lo: IVec3, _hi: IVec3) -> i16 {
        self.material as i16
    }
}

#[derive(Debug, Clone)]
pub struct SuperellipsoidGenerator {
    pub material: u8,
    pub dims: [i32; 3],
    pub exponent: f64,
    pub threshold: f64,
}

impl SuperellipsoidGenerator {
    #[inline]
    pub fn distance(&self, x: f64, y: f64, z: f64) -> f64 {
        let h = [
            self.dims[0] as f64 * 0.5,
            self.dims[1] as f64 * 0.5,
            self.dims[2] as f64 * 0.5,
        ];
        let u = [(x - h[0]) / h[0], (y - h[1]) / h[1], (z - h[2]) / h[2]];
        let e = self.exponent;
        let f = u[0].abs().powf(e) + u[1].abs().powf(e) + u[2].abs().powf(e) - self.threshold;
        let gx = e * u[0].abs().powf(e - 1.0) / h[0];
        let gy = e * u[1].abs().powf(e - 1.0) / h[1];
        let gz = e * u[2].abs().powf(e - 1.0) / h[2];
        let g = hypot3(gx, gy, gz);
        if g > 1e-9 {
            f / g
        } else {
            -h[0].min(h[1]).min(h[2])
        }
    }
}

impl VoxelGenerator for SuperellipsoidGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let hx = self.dims[0] as f64 * 0.5;
        let hy = self.dims[1] as f64 * 0.5;
        let hz = self.dims[2] as f64 * 0.5;
        let e = self.exponent;
        let v = ((x as f64 + 0.5 - hx) / hx).abs().powf(e)
            + ((y as f64 + 0.5 - hy) / hy).abs().powf(e)
            + ((z as f64 + 0.5 - hz) / hz).abs().powf(e);
        if v < self.threshold { self.material } else { 0 }
    }
}

#[derive(Debug, Clone)]
pub struct VaseGenerator {
    pub material: u8,
    pub dims: [i32; 3],
    pub radius: f64,
    pub bulge: f64,
    pub wall: f64,
    pub bottom: f64,
}

impl VoxelGenerator for VaseGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let r = hypot2(
            x as f64 + 0.5 - self.dims[0] as f64 * 0.5,
            z as f64 + 0.5 - self.dims[2] as f64 * 0.5,
        );
        let outer = self.radius + self.bulge * js_sin((y as f64 / self.dims[1] as f64) * PI);
        if r < outer && (r > outer - self.wall || (y as f64) < self.bottom) {
            self.material
        } else {
            0
        }
    }
}

#[derive(Debug, Clone)]
pub struct PotGenerator {
    pub material: u8,
    pub fill: u8,
    pub dims: [i32; 3],
    pub radius: f64,
    pub flare: f64,
    pub rim: f64,
    pub rim_height: f64,
    pub wall: f64,
    pub bottom: f64,
    pub gap: f64,
}

impl VoxelGenerator for PotGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let ny = self.dims[1] as f64;
        let yf = y as f64;
        let r = hypot2(
            x as f64 + 0.5 - self.dims[0] as f64 * 0.5,
            z as f64 + 0.5 - self.dims[2] as f64 * 0.5,
        );
        let outer = self.radius
            + (self.flare * yf) / (ny - 1.0)
            + if yf >= ny - self.rim_height {
                self.rim
            } else {
                0.0
            };
        if r >= outer {
            return 0;
        }
        if yf < self.bottom || r > outer - self.wall {
            return self.material;
        }
        if yf < ny - self.gap { self.fill } else { 0 }
    }
}

#[derive(Debug, Clone)]
pub struct WireGenerator {
    pub material: u8,
    pub offset: f64,
    pub amplitude: f64,
    pub frequency: f64,
    pub half_width: f64,
    pub z_min: i32,
    pub z_max: i32,
}

impl VoxelGenerator for WireGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        if (x as f64 - (self.offset + js_sin(y as f64 * self.frequency) * self.amplitude)).abs()
            < self.half_width
            && z >= self.z_min
            && z <= self.z_max
        {
            self.material
        } else {
            0
        }
    }
}

#[derive(Debug, Clone)]
pub struct TiledFloorGenerator {
    pub base: u8,
    pub tile: u8,
    pub joint: u8,
    pub base_height: i32,
    pub spacing: i32,
}

impl VoxelGenerator for TiledFloorGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        if y < self.base_height {
            self.base
        } else if x % self.spacing == 0 || z % self.spacing == 0 {
            self.joint
        } else {
            self.tile
        }
    }
}

#[derive(Debug, Clone)]
pub struct PanelledWallGenerator {
    pub panel: u8,
    pub frame: u8,
    pub spacing_x: i32,
    pub frame_width: i32,
    pub spacing_y: i32,
    pub line_height: i32,
}

impl VoxelGenerator for PanelledWallGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, _z: i32) -> u8 {
        if x % self.spacing_x < self.frame_width || y % self.spacing_y < self.line_height {
            self.frame
        } else {
            self.panel
        }
    }
}

#[derive(Debug, Clone)]
pub struct LitCeilingGenerator {
    pub base: u8,
    pub light: u8,
    pub period: [i32; 2],
    pub from: [i32; 2],
    pub to: [i32; 2],
}

impl VoxelGenerator for LitCeilingGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let u = x % self.period[0];
        let v = z % self.period[1];
        if u > self.from[0] && u < self.to[0] && v > self.from[1] && v < self.to[1] && y == 0 {
            self.light
        } else {
            self.base
        }
    }
}

#[derive(Debug, Clone)]
struct PlantStem {
    a: [f64; 3],
    b: [f64; 3],
    r2: f64,
}

#[derive(Debug, Clone)]
struct PlantLeaf {
    c: [f64; 3],
    l: [f64; 3],
    w: [f64; 3],
    n: [f64; 3],
    a: f64,
    b: f64,
    t: f64,
}

#[derive(Debug, Clone)]
pub struct PlantGenerator {
    stem_mat: u8,
    leaf_mat: u8,
    stems: Vec<PlantStem>,
    leaves: Vec<PlantLeaf>,
}

impl PlantGenerator {
    pub fn new(dims: [i32; 3], stem_mat: u8, leaf_mat: u8, seed: i32) -> Self {
        let [nx, ny, nz] = [dims[0] as f64, dims[1] as f64, dims[2] as f64];
        let mut rng = Mulberry32::new(seed);
        let mut stems = Vec::new();
        let mut leaves = Vec::new();
        let base = [nx * 0.5, 0.0, nz * 0.5];
        let top = [nx * 0.5 + 4.0, ny * 0.72, nz * 0.5 - 3.0];
        let lerp_pt = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let mut previous = base;
        for i in 1..=4 {
            let t = i as f64 / 4.0;
            let p = lerp_pt(base, top, t);
            let s = js_sin(t * PI) * 3.0;
            let q = [p[0] - s, p[1], p[2] + s];
            let r = 1.7 - t * 0.6;
            stems.push(PlantStem {
                a: previous,
                b: q,
                r2: r * r,
            });
            previous = q;
        }
        let mut add_leaf = |rng: &mut Mulberry32, at: [f64; 3], dir: [f64; 3]| {
            let len = hypot3(dir[0], dir[1], dir[2]);
            let l = [dir[0] / len, dir[1] / len, dir[2] / len];
            let side = [-l[2], 0.0, l[0]];
            let sl = hypot3(side[0], side[1], side[2]);
            let sl = if sl == 0.0 { 1.0 } else { sl };
            let w = [side[0] / sl, side[1] / sl, side[2] / sl];
            let n = [
                l[1] * w[2] - l[2] * w[1],
                l[2] * w[0] - l[0] * w[2],
                l[0] * w[1] - l[1] * w[0],
            ];
            let size = 9.0 + rng.next_f64() * 4.0;
            leaves.push(PlantLeaf {
                c: [
                    at[0] + l[0] * size * 0.8,
                    at[1] + l[1] * size * 0.8,
                    at[2] + l[2] * size * 0.8,
                ],
                l,
                w,
                n,
                a: size,
                b: size * 0.5,
                t: 1.0,
            });
        };
        for i in 0..9 {
            let h = 0.22 + (0.72 * i as f64) / 8.0;
            let from = lerp_pt(base, top, h);
            let angle = i as f64 * 2.4 + rng.next_f64() * 0.6;
            let length = 12.0 + rng.next_f64() * 10.0;
            let dir = [js_cos(angle), 0.55 + rng.next_f64() * 0.5, js_sin(angle)];
            let len = hypot3(dir[0], dir[1], dir[2]);
            let end = [
                from[0] + (dir[0] / len) * length,
                from[1] + (dir[1] / len) * length,
                from[2] + (dir[2] / len) * length,
            ];
            stems.push(PlantStem {
                a: from,
                b: end,
                r2: 0.9 * 0.9,
            });
            add_leaf(&mut rng, end, [dir[0], dir[1] * 0.4, dir[2]]);
        }
        for i in 0..3 {
            let angle = i as f64 * 2.1 + 0.7;
            add_leaf(&mut rng, top, [js_cos(angle), 0.9, js_sin(angle)]);
        }
        Self {
            stem_mat,
            leaf_mat,
            stems,
            leaves,
        }
    }
}

impl VoxelGenerator for PlantGenerator {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let q = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
        for f in &self.leaves {
            let d = [q[0] - f.c[0], q[1] - f.c[1], q[2] - f.c[2]];
            let u = (d[0] * f.l[0] + d[1] * f.l[1] + d[2] * f.l[2]) / f.a;
            let v = (d[0] * f.w[0] + d[1] * f.w[1] + d[2] * f.w[2]) / f.b;
            let w = (d[0] * f.n[0] + d[1] * f.n[1] + d[2] * f.n[2]) / f.t;
            if u * u + v * v + w * w <= 1.0 {
                return self.leaf_mat;
            }
        }
        for s in &self.stems {
            let ab = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
            let ap = [q[0] - s.a[0], q[1] - s.a[1], q[2] - s.a[2]];
            let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0);
            let rx = ap[0] - ab[0] * t;
            let ry = ap[1] - ab[1] * t;
            let rz = ap[2] - ab[2] * t;
            if rx * rx + ry * ry + rz * rz <= s.r2 {
                return self.stem_mat;
            }
        }
        0
    }
}

// ============================================================================
// Noise primitives (exact parity with procedural.ts)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ValueNoise2 {
    seed: i32,
}

impl ValueNoise2 {
    #[inline]
    pub fn new(seed: i32) -> Self {
        Self { seed }
    }

    #[inline]
    fn hash(&self, x: i32, z: i32) -> f64 {
        let mut h = tp_math::js_lattice_mix2(x, z, self.seed);
        h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
        ((h ^ ((h as u32) >> 16) as i32) as u32) as f64 / 4_294_967_296.0
    }

    #[inline]
    pub fn sample(&self, x: f64, z: f64) -> f64 {
        let x0 = x.floor() as i32;
        let z0 = z.floor() as i32;
        let fx = x - x0 as f64;
        let fz = z - z0 as f64;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sz = fz * fz * (3.0 - 2.0 * fz);
        let h00 = self.hash(x0, z0);
        let a = h00 + (self.hash(x0 + 1, z0) - h00) * sx;
        let h01 = self.hash(x0, z0 + 1);
        let b = h01 + (self.hash(x0 + 1, z0 + 1) - h01) * sx;
        a + (b - a) * sz
    }

    #[inline]
    pub fn max_over(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> f64 {
        let mut m = 0.0f64;
        let ix0 = x0.floor() as i32;
        let ix1 = x1.floor() as i32 + 1;
        let iz0 = z0.floor() as i32;
        let iz1 = z1.floor() as i32 + 1;
        for z in iz0..=iz1 {
            for x in ix0..=ix1 {
                m = m.max(self.hash(x, z));
            }
        }
        m
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ValueNoise3 {
    seed: i32,
}

impl ValueNoise3 {
    #[inline]
    pub fn new(seed: i32) -> Self {
        Self { seed }
    }

    #[inline]
    fn hash(&self, x: i32, y: i32, z: i32) -> f64 {
        let mut h = tp_math::js_lattice_mix(x, y, z, self.seed);
        h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
        ((h ^ ((h as u32) >> 16) as i32) as u32) as f64 / 4_294_967_296.0
    }

    #[inline]
    pub fn smooth(t: f64) -> f64 {
        t * t * (3.0 - 2.0 * t)
    }

    #[inline]
    pub fn column(&self, i: i32, y0: i32, z0: i32, sy: f64, sz: f64) -> f64 {
        let h00 = self.hash(i, y0, z0);
        let a = h00 + (self.hash(i, y0 + 1, z0) - h00) * sy;
        let h01 = self.hash(i, y0, z0 + 1);
        let b = h01 + (self.hash(i, y0 + 1, z0 + 1) - h01) * sy;
        a + (b - a) * sz
    }

    #[inline]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let z0 = z.floor() as i32;
        let sy = Self::smooth(y - y0 as f64);
        let sz = Self::smooth(z - z0 as f64);
        let a = self.column(x0, y0, z0, sy, sz);
        a + (self.column(x0 + 1, y0, z0, sy, sz) - a) * Self::smooth(x - x0 as f64)
    }
}

const GRADIENT_SLOPE: f64 = 3.0;
const NOISE_BOUND: f64 = 1.1;

const GX: [i8; 16] = [1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0];
const GY: [i8; 16] = [1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1];
const GZ: [i8; 16] = [0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1];

/// Improved 3D Perlin gradient noise (`gradientNoise3` parity).
#[derive(Debug, Clone)]
pub struct GradientNoise3 {
    perm: [u8; 512],
}

impl GradientNoise3 {
    pub fn new(seed: i32) -> Self {
        let mut perm = [0u8; 512];
        let mut rng = Mulberry32::new(seed.wrapping_mul(7919).wrapping_add(17));
        for i in 0..256 {
            perm[i] = i as u8;
        }
        for i in (1..256).rev() {
            let j = (rng.next_f64() * (i + 1) as f64).floor() as usize;
            perm.swap(i, j);
        }
        for i in 0..256 {
            perm[i + 256] = perm[i];
        }
        Self { perm }
    }

    #[inline]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let x0 = x.floor();
        let y0 = y.floor();
        let z0 = z.floor();
        let fx = x - x0;
        let fy = y - y0;
        let fz = z - z0;
        let xi = (x0 as i32 & 255) as usize;
        let yi = (y0 as i32 & 255) as usize;
        let zi = (z0 as i32 & 255) as usize;
        let u = fx * fx * (3.0 - 2.0 * fx);
        let v = fy * fy * (3.0 - 2.0 * fy);
        let w = fz * fz * (3.0 - 2.0 * fz);
        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;

        let grad = |idx: usize, dx: f64, dy: f64, dz: f64| -> f64 {
            let h = (p[idx] & 15) as usize;
            GX[h] as f64 * dx + GY[h] as f64 * dy + GZ[h] as f64 * dz
        };
        let g000 = grad(aa, fx, fy, fz);
        let g100 = grad(ba, fx - 1.0, fy, fz);
        let g010 = grad(ab, fx, fy - 1.0, fz);
        let g110 = grad(bb, fx - 1.0, fy - 1.0, fz);
        let g001 = grad(aa + 1, fx, fy, fz - 1.0);
        let g101 = grad(ba + 1, fx - 1.0, fy, fz - 1.0);
        let g011 = grad(ab + 1, fx, fy - 1.0, fz - 1.0);
        let g111 = grad(bb + 1, fx - 1.0, fy - 1.0, fz - 1.0);

        let a0 = g000 + (g100 - g000) * u;
        let a1 = g010 + (g110 - g010) * u;
        let a2 = g001 + (g101 - g001) * u;
        let a3 = g011 + (g111 - g011) * u;
        let b0 = a0 + (a1 - a0) * v;
        let b1 = a2 + (a3 - a2) * v;
        b0 + (b1 - b0) * w
    }
}

// ============================================================================
// Tree generator (Phases 41.6, 42.5, 42.6)
// ============================================================================

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeParams {
    #[serde(default)]
    pub trunk: Option<String>,
    /// Optional inner pale sapwood material for sliced cross-sections (growth rings).
    #[serde(default)]
    pub sapwood: Option<String>,
    /// Optional inner warm heartwood material for sliced cross-sections (growth rings).
    #[serde(default)]
    pub heartwood: Option<String>,
    #[serde(default)]
    pub foliage: Option<String>,
    #[serde(default)]
    pub seed: Option<i32>,
    #[serde(default)]
    pub depth: Option<u32>,
    #[serde(default)]
    pub trunk_radius: Option<f64>,
    #[serde(default)]
    pub crown: Option<f64>,
    #[serde(default)]
    pub trunk_share: Option<f64>,
    #[serde(default)]
    pub branches: Option<[i32; 2]>,
    #[serde(default)]
    pub spread: Option<f64>,
    #[serde(default)]
    pub rise: Option<f64>,
    #[serde(default)]
    pub droop: Option<f64>,
    #[serde(default)]
    pub length_ratio: Option<f64>,
    #[serde(default)]
    pub clusters: Option<[i32; 2]>,
    #[serde(default)]
    pub flatness: Option<f64>,
    #[serde(default)]
    pub taper: Option<f64>,
    #[serde(default)]
    pub inner: Option<u32>,
    #[serde(default)]
    pub bend: Option<f64>,
    #[serde(default)]
    pub wander: Option<f64>,
    #[serde(default)]
    pub flare: Option<f64>,
    #[serde(default)]
    pub flare_height: Option<f64>,
    #[serde(default)]
    pub roots: Option<[i32; 2]>,
    #[serde(default)]
    pub root_length: Option<f64>,
    #[serde(default)]
    pub stems: Option<[i32; 2]>,
    #[serde(default)]
    pub stem_lean: Option<f64>,
    #[serde(default)]
    pub leader: Option<bool>,
    #[serde(default)]
    pub whorls: Option<[i32; 2]>,
    #[serde(default)]
    pub whorl_from: Option<f64>,
    #[serde(default)]
    pub whorl_branches: Option<[i32; 2]>,
    #[serde(default)]
    pub whorl_length: Option<[f64; 2]>,
    #[serde(default)]
    pub whorl_tilt: Option<[f64; 2]>,
    #[serde(default)]
    pub whorl_curve: Option<f64>,
    #[serde(default)]
    pub asymmetry: Option<f64>,
    #[serde(default)]
    pub pads: Option<[i32; 2]>,
    #[serde(default)]
    pub pad_from: Option<f64>,
    #[serde(default)]
    pub pad_size: Option<f64>,
    #[serde(default)]
    pub spire: Option<f64>,
    #[serde(default)]
    pub stubs: Option<[i32; 2]>,
    #[serde(default)]
    pub bare: Option<bool>,
    #[serde(default)]
    pub cut: Option<f64>,
    #[serde(default)]
    pub lie: Option<bool>,
    #[serde(default)]
    pub core: Option<f64>,
}

const TREE_CHAIN: usize = 4;
const LEADER_CHAIN: usize = 8;
const TREE_LUMP: f64 = 0.18;

#[derive(Debug, Clone, Copy)]
struct TreeSphere {
    c: [f64; 3],
    r: f64,
    ry: f64,
}

#[derive(Debug, Clone, Copy)]
struct TreeCapsule {
    a: [f64; 3],
    b: [f64; 3],
    r0: f64,
    r1: f64,
}

#[derive(Debug, Clone, Default)]
struct TreeBin {
    spheres: Vec<usize>,
    capsules: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct TreeGenerator {
    wood: u8,
    sapwood: Option<u8>,
    heartwood: Option<u8>,
    foliage: u8,
    cut_axis: usize,
    cut_y: Option<i32>,
    bx: i32,
    by: i32,
    spheres: Vec<TreeSphere>,
    capsules: Vec<TreeCapsule>,
    bins: FxHashMap<i32, TreeBin>,
    lump_scale: f64,
    noise: ValueNoise3,
    pub anchors: Option<Vec<f32>>,
    /// A conifer's (its leader and whorls): needles in its fronds.
    pub needles: bool,
}

#[derive(Clone)]
enum BranchOff {
    None,
    Trunk { wander: f64, ny: f64, waves: [f64; 2] },
    Bend { w: [f64; 3] },
    Whorl { sway: Option<[f64; 3]>, lift: f64 },
}

impl BranchOff {
    fn eval(&self, t: f64) -> [f64; 3] {
        match *self {
            BranchOff::None => [0.0, 0.0, 0.0],
            BranchOff::Trunk { wander, ny, waves } => [
                wander * ny * (js_sin(t * 4.1 + waves[0]) - js_sin(waves[0])),
                0.0,
                wander * ny * (js_sin(t * 5.3 + waves[1]) - js_sin(waves[1])),
            ],
            BranchOff::Bend { w } => {
                let k = 4.0 * t * (1.0 - t);
                [w[0] * k, w[1] * k, w[2] * k]
            }
            BranchOff::Whorl { sway, lift } => {
                let o = match sway {
                    Some(w) => {
                        let k = 4.0 * t * (1.0 - t);
                        [w[0] * k, w[1] * k, w[2] * k]
                    }
                    None => [0.0, 0.0, 0.0],
                };
                [o[0], o[1] + lift * t * t, o[2]]
            }
        }
    }

    fn is_some(&self) -> bool {
        !matches!(self, BranchOff::None)
    }
}

impl TreeGenerator {
    pub fn new(
        p: &TreeParams,
        size: [i32; 3],
        ctx: &GeneratorContext<'_>,
    ) -> Result<Self, SceneError> {
        let lie = p.lie.unwrap_or(false);
        let dims = if lie {
            [size[1], size[0], size[2]]
        } else {
            size
        };
        let [nx, ny, nz] = [dims[0] as f64, dims[1] as f64, dims[2] as f64];
        let wood = ctx.resolve_material(p.trunk.as_deref().unwrap_or("wood"))?;
        let sapwood = p.sapwood.as_deref().map(|m| ctx.resolve_material(m)).transpose()?;
        let heartwood = p.heartwood.as_deref().map(|m| ctx.resolve_material(m)).transpose()?;
        let foliage = ctx.resolve_material(p.foliage.as_deref().unwrap_or("foliage"))?;
        let tree_seed = p.seed.unwrap_or(ctx.seed);
        let mut rng = Mulberry32::new(tree_seed);
        let mut extra = Mulberry32::new(((tree_seed as u32) ^ 0x2a5f_3c1d) as i32);
        let depth = p.depth.unwrap_or(3);
        let trunk_radius = p.trunk_radius.unwrap_or_else(|| 2.0f64.max(ny / 45.0));
        let crown = p.crown.unwrap_or(ny / 13.0);
        let [few, most] = p.branches.unwrap_or([2, 3]);
        let spread = p.spread.unwrap_or(1.0);
        let rise = p.rise.unwrap_or(0.35);
        let droop = p.droop.unwrap_or(0.0);
        let ratio = p.length_ratio.unwrap_or(0.62);
        let [c_few, c_most] = p.clusters.unwrap_or([3, 5]);
        let flat = p.flatness.unwrap_or(0.6);
        let taper = p.taper.unwrap_or(0.0);
        let bend = p.bend.unwrap_or(0.0);
        let wander = p.wander.unwrap_or(0.0);
        let bare = p.bare.unwrap_or(false) || lie;
        let ca = if lie { 0 } else { 1 };
        let cut_y = match p.cut {
            Some(c) if c != 0.0 => Some((c * size[ca] as f64).round() as i32),
            _ => None,
        };
        let base = [nx * 0.5, 0.0, nz * 0.5];
        let inner = p.inner.unwrap_or(0);

        let mut tips: Vec<[f64; 3]> = Vec::new();
        let mut tip_dirs: Vec<[f64; 3]> = Vec::new();
        let mut tip_caps: Vec<usize> = Vec::new();
        let mut inners: Vec<([f64; 3], [f64; 3], usize)> = Vec::new();
        let mut branches: Vec<TreeCapsule> = Vec::new();

        struct PadBranch {
            from: [f64; 3],
            dir: [f64; 3],
            length: f64,
            off: BranchOff,
            cap: usize,
        }
        let mut pad_branches: Vec<PadBranch> = Vec::new();

        let trunk_off = if wander != 0.0 {
            let w0 = extra.next_f64() * 6.283;
            let w1 = extra.next_f64() * 6.283;
            BranchOff::Trunk {
                wander,
                ny,
                waves: [w0, w1],
            }
        } else {
            BranchOff::None
        };

        let make_bend = |dir: [f64; 3], length: f64, extra: &mut Mulberry32| -> [f64; 3] {
            let a = if dir[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let u = [
                dir[1] * a[2] - dir[2] * a[1],
                dir[2] * a[0] - dir[0] * a[2],
                dir[0] * a[1] - dir[1] * a[0],
            ];
            let ul = hypot3(u[0], u[1], u[2]);
            let v = [
                dir[1] * u[2] - dir[2] * u[1],
                dir[2] * u[0] - dir[0] * u[2],
                dir[0] * u[1] - dir[1] * u[0],
            ];
            let phi = extra.next_f64() * 6.283;
            let c = (js_cos(phi) * bend * length) / ul;
            let s = (js_sin(phi) * bend * length) / ul;
            [
                u[0] * c + v[0] * s,
                u[1] * c + v[1] * s,
                u[2] * c + v[2] * s,
            ]
        };

        let push_chain = |branches: &mut Vec<TreeCapsule>,
                          from: [f64; 3],
                          dir: [f64; 3],
                          length: f64,
                          r0: f64,
                          r1: f64,
                          off: &BranchOff,
                          steps: usize|
         -> [f64; 3] {
            if !off.is_some() {
                let end = [
                    from[0] + dir[0] * length,
                    from[1] + dir[1] * length,
                    from[2] + dir[2] * length,
                ];
                branches.push(TreeCapsule {
                    a: from,
                    b: end,
                    r0,
                    r1,
                });
                return end;
            }
            let mut a = from;
            for i in 1..=steps {
                let t = i as f64 / steps as f64;
                let o = off.eval(t);
                let b = [
                    from[0] + dir[0] * length * t + o[0],
                    from[1] + dir[1] * length * t + o[1],
                    from[2] + dir[2] * length * t + o[2],
                ];
                branches.push(TreeCapsule {
                    a,
                    b,
                    r0: r0 + (r1 - r0) * ((i - 1) as f64 / steps as f64),
                    r1: r0 + (r1 - r0) * t,
                });
                a = b;
            }
            a
        };

        let ints = |[a, b]: [i32; 2], extra: &mut Mulberry32| -> i32 {
            a + (extra.next_f64() * (b - a + 1) as f64).floor() as i32
        };

        struct GrowCtx<'a> {
            depth: u32,
            few: i32,
            most: i32,
            spread: f64,
            rise: f64,
            droop: f64,
            ratio: f64,
            bend: f64,
            inner: u32,
            trunk_off: &'a BranchOff,
            rng: &'a mut Mulberry32,
            extra: &'a mut Mulberry32,
            branches: &'a mut Vec<TreeCapsule>,
            tips: &'a mut Vec<[f64; 3]>,
            tip_dirs: &'a mut Vec<[f64; 3]>,
            tip_caps: &'a mut Vec<usize>,
            inners: &'a mut Vec<([f64; 3], [f64; 3], usize)>,
        }

        fn grow(
            g: &mut GrowCtx<'_>,
            from: [f64; 3],
            dir: [f64; 3],
            length: f64,
            radius: f64,
            level: u32,
        ) {
            let off = if level == 0 {
                g.trunk_off.clone()
            } else if g.bend != 0.0 {
                let a = if dir[1].abs() < 0.9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let u = [
                    dir[1] * a[2] - dir[2] * a[1],
                    dir[2] * a[0] - dir[0] * a[2],
                    dir[0] * a[1] - dir[1] * a[0],
                ];
                let ul = hypot3(u[0], u[1], u[2]);
                let v = [
                    dir[1] * u[2] - dir[2] * u[1],
                    dir[2] * u[0] - dir[0] * u[2],
                    dir[0] * u[1] - dir[1] * u[0],
                ];
                let phi = g.extra.next_f64() * 6.283;
                let c = (js_cos(phi) * g.bend * length) / ul;
                let s = (js_sin(phi) * g.bend * length) / ul;
                BranchOff::Bend {
                    w: [
                        u[0] * c + v[0] * s,
                        u[1] * c + v[1] * s,
                        u[2] * c + v[2] * s,
                    ],
                }
            } else {
                BranchOff::None
            };
            let end = if !off.is_some() {
                let e = [
                    from[0] + dir[0] * length,
                    from[1] + dir[1] * length,
                    from[2] + dir[2] * length,
                ];
                g.branches.push(TreeCapsule {
                    a: from,
                    b: e,
                    r0: radius,
                    r1: radius * 0.65,
                });
                e
            } else {
                let r1 = radius * 0.65;
                let mut a = from;
                for i in 1..=TREE_CHAIN {
                    let t = i as f64 / TREE_CHAIN as f64;
                    let o = off.eval(t);
                    let b = [
                        from[0] + dir[0] * length * t + o[0],
                        from[1] + dir[1] * length * t + o[1],
                        from[2] + dir[2] * length * t + o[2],
                    ];
                    g.branches.push(TreeCapsule {
                        a,
                        b,
                        r0: radius + (r1 - radius) * ((i - 1) as f64 / TREE_CHAIN as f64),
                        r1: radius + (r1 - radius) * t,
                    });
                    a = b;
                }
                a
            };
            if level >= g.depth {
                g.tips.push(end);
                g.tip_dirs.push(dir);
                g.tip_caps.push(g.branches.len() - 1);
                return;
            }
            if g.inner > 0 && level >= g.depth.saturating_sub(g.inner) {
                g.inners.push((end, dir, g.branches.len() - 1));
            }
            let children = g.few + (g.rng.next_f64() * (g.most - g.few + 1) as f64).floor() as i32;
            for i in 0..children {
                let turn = (i as f64 / children as f64) * PI * 2.0 + g.rng.next_f64() * 1.2;
                let tilt = g.spread * (0.5 + g.rng.next_f64() * 0.5);
                let d = [
                    dir[0] * 0.5 + js_cos(turn) * tilt,
                    dir[1] * 0.8 + g.rise - g.droop * level as f64,
                    dir[2] * 0.5 + js_sin(turn) * tilt,
                ];
                let len = hypot3(d[0], d[1], d[2]);
                let child_len = length * (g.ratio + g.rng.next_f64() * 0.15);
                grow(
                    g,
                    end,
                    [d[0] / len, d[1] / len, d[2] / len],
                    child_len,
                    radius * 0.62,
                    level + 1,
                );
            }
        }

        if p.leader.unwrap_or(false) {
            let top = ny * p.trunk_share.unwrap_or(0.96);
            let r_top = 0.8f64.max(trunk_radius * 0.12);
            let radius_at = |h: f64| trunk_radius + ((r_top - trunk_radius) * h) / top;
            let leader_at = |h: f64| -> [f64; 3] {
                let o = trunk_off.eval(h / top);
                [base[0] + o[0], h, base[2] + o[2]]
            };
            push_chain(
                &mut branches,
                base,
                [0.0, 1.0, 0.0],
                top,
                trunk_radius,
                r_top,
                &trunk_off,
                LEADER_CHAIN,
            );
            let n = ints(p.whorls.unwrap_or([10, 14]), &mut extra);
            let from = p.whorl_from.unwrap_or(0.15) * top;
            let span = top * 0.97 - from;
            let [l0, l1] = p.whorl_length.unwrap_or([0.25, 0.05]);
            let [s0, s1] = p.whorl_tilt.unwrap_or([-0.3, 0.2]);
            let curve = p.whorl_curve.unwrap_or(0.0);
            let asym = p.asymmetry.unwrap_or(0.0);
            let side = extra.next_f64() * 6.283;
            for i in 0..n {
                let t = if n > 1 {
                    i as f64 / (n - 1) as f64
                } else {
                    1.0
                };
                let h = from
                    + span
                        * (t + ((extra.next_f64() - 0.5) * 0.5) / 1.0f64.max((n - 1) as f64))
                            .clamp(0.0, 1.0);
                let k = ints(p.whorl_branches.unwrap_or([4, 6]), &mut extra);
                let spin = extra.next_f64() * 6.283;
                let at = leader_at(h);
                let rb = 0.8f64.max(radius_at(h) * 0.45);
                for j in 0..k {
                    let a = spin
                        + (j as f64 / k as f64) * 6.283
                        + ((extra.next_f64() - 0.5) * 3.1416) / k as f64;
                    let length = ny
                        * (l0 + (l1 - l0) * t)
                        * (0.8 + 0.4 * extra.next_f64())
                        * 0.2f64.max(1.0 + asym * js_cos(a - side));
                    let slope = s0 + (s1 - s0) * t + (extra.next_f64() - 0.5) * 0.15;
                    let dl = hypot2(1.0, slope);
                    let dir = [js_cos(a) / dl, slope / dl, js_sin(a) / dl];
                    let lift = curve * length;
                    let sway = if bend != 0.0 {
                        Some(make_bend(dir, length, &mut extra))
                    } else {
                        None
                    };
                    let off = if lift != 0.0 || sway.is_some() {
                        BranchOff::Whorl { sway, lift }
                    } else {
                        BranchOff::None
                    };
                    push_chain(
                        &mut branches,
                        at,
                        dir,
                        length,
                        rb,
                        0.6f64.max(rb * 0.35),
                        &off,
                        TREE_CHAIN,
                    );
                    let cap = branches.len() - if off.is_some() { TREE_CHAIN } else { 1 };
                    pad_branches.push(PadBranch {
                        from: at,
                        dir,
                        length,
                        off,
                        cap,
                    });
                }
            }
            if let Some(stubs) = p.stubs {
                let k = ints(stubs, &mut extra);
                for _ in 0..k {
                    let h = from * (0.15 + 0.8 * extra.next_f64());
                    let a = extra.next_f64() * 6.283;
                    let slope = -0.15 + extra.next_f64() * 0.2;
                    let length = ny * l0 * 0.12 * (0.6 + 0.8 * extra.next_f64());
                    let dl = hypot2(1.0, slope);
                    push_chain(
                        &mut branches,
                        leader_at(h),
                        [js_cos(a) / dl, slope / dl, js_sin(a) / dl],
                        length,
                        0.8f64.max(radius_at(h) * 0.3),
                        0.6,
                        &BranchOff::None,
                        TREE_CHAIN,
                    );
                }
            }
            tips.push(leader_at(top));
            tip_dirs.push([0.0, 1.0, 0.0]);
            tip_caps.push(if trunk_off.is_some() {
                LEADER_CHAIN - 1
            } else {
                0
            });
        } else if let Some(stems_range) = p.stems {
            let k = ints(stems_range, &mut extra);
            let lean = p.stem_lean.unwrap_or(0.35);
            let share = p.trunk_share.unwrap_or(0.38);
            for i in 0..k {
                let a = (i as f64 / k as f64) * PI * 2.0 + extra.next_f64() * 1.2;
                let s = lean * (0.6 + 0.8 * extra.next_f64());
                let len = hypot2(s, 1.0);
                let length = ny * share * (0.75 + 0.25 * extra.next_f64());
                let mut gctx = GrowCtx {
                    depth,
                    few,
                    most,
                    spread,
                    rise,
                    droop,
                    ratio,
                    bend,
                    inner,
                    trunk_off: &trunk_off,
                    rng: &mut rng,
                    extra: &mut extra,
                    branches: &mut branches,
                    tips: &mut tips,
                    tip_dirs: &mut tip_dirs,
                    tip_caps: &mut tip_caps,
                    inners: &mut inners,
                };
                grow(
                    &mut gctx,
                    base,
                    [(js_cos(a) * s) / len, 1.0 / len, (js_sin(a) * s) / len],
                    length,
                    trunk_radius * 0.7,
                    0,
                );
            }
        } else {
            let share = p.trunk_share.unwrap_or(0.38);
            let mut gctx = GrowCtx {
                depth,
                few,
                most,
                spread,
                rise,
                droop,
                ratio,
                bend,
                inner,
                trunk_off: &trunk_off,
                rng: &mut rng,
                extra: &mut extra,
                branches: &mut branches,
                tips: &mut tips,
                tip_dirs: &mut tip_dirs,
                tip_caps: &mut tip_caps,
                inners: &mut inners,
            };
            grow(&mut gctx, base, [0.0, 1.0, 0.0], ny * share, trunk_radius, 0);
        }

        if let Some(flare) = p.flare {
            if flare != 0.0 {
                branches.push(TreeCapsule {
                    a: base,
                    b: [
                        base[0],
                        p.flare_height.unwrap_or(3.0 * trunk_radius),
                        base[2],
                    ],
                    r0: trunk_radius * (1.0 + flare),
                    r1: trunk_radius,
                });
            }
        }
        if let Some(roots) = p.roots {
            let k = ints(roots, &mut extra);
            let rl = p.root_length.unwrap_or(3.0);
            for i in 0..k {
                let a = (i as f64 / k as f64) * 6.283 + extra.next_f64() * 0.8;
                let reach = trunk_radius * rl * (0.7 + 0.6 * extra.next_f64());
                let (c, s) = (js_cos(a), js_sin(a));
                branches.push(TreeCapsule {
                    a: [
                        base[0] + c * trunk_radius * 0.5,
                        trunk_radius * 1.4,
                        base[2] + s * trunk_radius * 0.5,
                    ],
                    b: [
                        base[0] + c * reach,
                        -trunk_radius * 0.6,
                        base[2] + s * reach,
                    ],
                    r0: trunk_radius * 0.5,
                    r1: 1.0f64.max(trunk_radius * 0.15),
                });
            }
        }

        struct HeldAnchor {
            sphere_idx: usize,
            dir: [f64; 3],
            kind: f32,
            cap: usize,
            t: f64,
        }

        let mut spheres: Vec<TreeSphere> = Vec::new();
        let mut held: Vec<HeldAnchor> = Vec::new();

        for i in 0..tips.len() {
            let tip = tips[i];
            if p.leader.unwrap_or(false) {
                let r = 3.0f64.max(
                    ny * p.whorl_length.unwrap_or([0.25, 0.05])[1]
                        * p.pad_size.unwrap_or(0.3)
                        * 1.4,
                );
                let sp = TreeSphere {
                    c: tip,
                    r,
                    ry: r * p.spire.unwrap_or(1.5),
                };
                let idx = spheres.len();
                spheres.push(sp);
                held.push(HeldAnchor {
                    sphere_idx: idx,
                    dir: tip_dirs[i],
                    kind: 1.0,
                    cap: tip_caps[i],
                    t: 1.0,
                });
                continue;
            }
            let r = crown * (0.75 + rng.next_f64() * 0.5)
                * (1.0 - taper * (tip[1] / ny).clamp(0.0, 1.0));
            let n = c_few + (rng.next_f64() * (c_most - c_few + 1) as f64).floor() as i32;
            let idx = spheres.len();
            spheres.push(TreeSphere {
                c: tip,
                r: r * 0.85,
                ry: r * flat,
            });
            held.push(HeldAnchor {
                sphere_idx: idx,
                dir: tip_dirs[i],
                kind: 0.0,
                cap: tip_caps[i],
                t: 1.0,
            });
            for j in 0..(n - 1) {
                let turn = (j as f64 / (n - 1) as f64) * PI * 2.0 + rng.next_f64() * 1.5;
                let out = r * (0.35 + rng.next_f64() * 0.3);
                let rr = r * (0.5 + rng.next_f64() * 0.25);
                let cy = tip[1] + r * (rng.next_f64() * 0.5 - 0.15);
                let flat_r = rr * (flat + rng.next_f64() * 0.2);
                spheres.push(TreeSphere {
                    c: [tip[0] + js_cos(turn) * out, cy, tip[2] + js_sin(turn) * out],
                    r: rr,
                    ry: flat_r,
                });
            }
        }

        for &(end, dir, cap) in &inners {
            let r = crown
                * (0.55 + extra.next_f64() * 0.35)
                * (1.0 - taper * (end[1] / ny).clamp(0.0, 1.0));
            let n = c_few + (extra.next_f64() * (c_most - c_few + 1) as f64).floor() as i32 - 1;
            let idx = spheres.len();
            spheres.push(TreeSphere {
                c: end,
                r: r * 0.85,
                ry: r * flat,
            });
            held.push(HeldAnchor {
                sphere_idx: idx,
                dir,
                kind: 0.0,
                cap,
                t: 1.0,
            });
            for j in 0..(n - 1) {
                let turn = (j as f64 / 1.0f64.max((n - 1) as f64)) * PI * 2.0
                    + extra.next_f64() * 1.5;
                let out = r * (0.35 + extra.next_f64() * 0.3);
                let rr = r * (0.5 + extra.next_f64() * 0.25);
                let cy = end[1] + r * (extra.next_f64() * 0.5 - 0.15);
                let flat_r = rr * (flat + extra.next_f64() * 0.2);
                spheres.push(TreeSphere {
                    c: [end[0] + js_cos(turn) * out, cy, end[2] + js_sin(turn) * out],
                    r: rr,
                    ry: flat_r,
                });
            }
        }

        if p.leader.unwrap_or(false) {
            let pad_from = p.pad_from.unwrap_or(0.3);
            let pad_size = p.pad_size.unwrap_or(0.3);
            for b in &pad_branches {
                let m = ints(p.pads.unwrap_or([3, 5]), &mut extra);
                for q in 0..m {
                    let s = (pad_from
                        + ((1.0 - pad_from) * (q as f64 + 0.3 + 0.4 * extra.next_f64()))
                            / m as f64)
                        .min(1.0);
                    let o = b.off.eval(s);
                    let r = 3.0f64.max(pad_size * b.length * (0.8 + 0.4 * extra.next_f64()));
                    let ry = r * flat * (0.85 + 0.3 * extra.next_f64());
                    let c = [
                        b.from[0] + b.dir[0] * b.length * s + o[0],
                        b.from[1] + b.dir[1] * b.length * s + o[1] + ry * 0.25,
                        b.from[2] + b.dir[2] * b.length * s + o[2],
                    ];
                    let along = if b.off.is_some() {
                        s * TREE_CHAIN as f64
                    } else {
                        s
                    };
                    let k = if b.off.is_some() {
                        (TREE_CHAIN - 1).min(along.floor() as usize)
                    } else {
                        0
                    };
                    let idx = spheres.len();
                    spheres.push(TreeSphere { c, r, ry });
                    held.push(HeldAnchor {
                        sphere_idx: idx,
                        dir: b.dir,
                        kind: 1.0,
                        cap: b.cap + k,
                        t: along - k as f64,
                    });
                }
            }
        }

        let tints: Vec<f64> = (0..held.len()).map(|_| extra.next_f64()).collect();
        let mut capsules: Vec<TreeCapsule> = branches
            .into_iter()
            .map(|c| TreeCapsule {
                a: c.a,
                b: c.b,
                r0: c.r0,
                r1: 0.6f64.max(c.r1),
            })
            .collect();
        let lump_scale = 3.0 / 3.0f64.max(crown);
        let noise_seed = p.seed.unwrap_or(if ctx.seed != 0 { ctx.seed } else { 1 });
        let noise = ValueNoise3::new(noise_seed);

        let mut fit = 1.0f64;
        let mut room = |pt: [f64; 3], r: f64| {
            for a in [0usize, 2usize] {
                let half = dims[a] as f64 * 0.5 - 1.0;
                let d = (pt[a] - dims[a] as f64 * 0.5).abs() + r;
                if d > half {
                    fit = fit.min(half / d);
                }
            }
            if cut_y.is_none() && pt[1] + r > ny - 1.0 {
                fit = fit.min((ny - 1.0) / (pt[1] + r));
            }
        };
        for sp in &spheres {
            room(sp.c, sp.r.max(sp.ry) * (1.0 + TREE_LUMP));
        }
        for c in &capsules {
            room(c.a, c.r0);
            room(c.b, c.r1);
        }
        if fit < 1.0 {
            let shrink = |pt: [f64; 3]| -> [f64; 3] {
                [
                    nx * 0.5 + (pt[0] - nx * 0.5) * fit,
                    pt[1] * fit,
                    nz * 0.5 + (pt[2] - nz * 0.5) * fit,
                ]
            };
            for sp in &mut spheres {
                sp.c = shrink(sp.c);
                sp.r *= fit;
                sp.ry *= fit;
            }
            for c in &mut capsules {
                c.a = shrink(c.a);
                c.b = shrink(c.b);
                c.r0 = 1.0f64.max(c.r0 * fit);
                c.r1 = 0.6f64.max(c.r1 * fit);
            }
        }

        // Preserve fitted anchor spheres before bare/core modifies rendered spheres.
        let anchor_spheres: Vec<TreeSphere> = held.iter().map(|h| spheres[h.sphere_idx]).collect();

        if bare {
            spheres.clear();
        } else if let Some(core) = p.core {
            if core < 1.0 {
                let f = core.max(0.0);
                for sp in &mut spheres {
                    sp.r *= f;
                    sp.ry *= f;
                }
            }
        }
        if lie {
            for c in &mut capsules {
                c.a = [c.a[1], c.a[0], c.a[2]];
                c.b = [c.b[1], c.b[0], c.b[2]];
            }
        }

        let [sx, sy, sz] = size;
        let bx = (sx + 15) >> 4;
        let by = (sy + 15) >> 4;
        let bz = (sz + 15) >> 4;
        let mut bins: FxHashMap<i32, TreeBin> = FxHashMap::default();
        let mut bin_item = |lo: [f64; 3], hi: [f64; 3], idx: usize, is_sphere: bool| {
            let z0 = 0.max((lo[2] / 16.0).floor() as i32);
            let z1 = (bz - 1).min((hi[2] / 16.0).floor() as i32);
            let y0 = 0.max((lo[1] / 16.0).floor() as i32);
            let y1 = (by - 1).min((hi[1] / 16.0).floor() as i32);
            let x0 = 0.max((lo[0] / 16.0).floor() as i32);
            let x1 = (bx - 1).min((hi[0] / 16.0).floor() as i32);
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let k = x + bx * (y + by * z);
                        let e = bins.entry(k).or_default();
                        if is_sphere {
                            e.spheres.push(idx);
                        } else {
                            e.capsules.push(idx);
                        }
                    }
                }
            }
        };
        for (idx, sp) in spheres.iter().enumerate() {
            let ex = sp.r * (1.0 + TREE_LUMP) + 1.0;
            let ey = sp.ry * (1.0 + TREE_LUMP) + 1.0;
            bin_item(
                [sp.c[0] - ex, sp.c[1] - ey, sp.c[2] - ex],
                [sp.c[0] + ex, sp.c[1] + ey, sp.c[2] + ex],
                idx,
                true,
            );
        }
        for (idx, c) in capsules.iter().enumerate() {
            let r = c.r0.max(c.r1) + 1.0;
            bin_item(
                [
                    c.a[0].min(c.b[0]) - r,
                    c.a[1].min(c.b[1]) - r,
                    c.a[2].min(c.b[2]) - r,
                ],
                [
                    c.a[0].max(c.b[0]) + r,
                    c.a[1].max(c.b[1]) + r,
                    c.a[2].max(c.b[2]) + r,
                ],
                idx,
                false,
            );
        }

        let kept: Vec<usize> = if lie {
            Vec::new()
        } else {
            (0..held.len())
                .filter(|&i| cut_y.is_none_or(|cy| anchor_spheres[i].c[1] < cy as f64))
                .collect()
        };
        let anchors = if kept.is_empty() {
            None
        } else {
            let mut out = vec![0.0f32; kept.len() * ANCHOR_WORDS];
            for (j, &i) in kept.iter().enumerate() {
                let h = &held[i];
                let sp = anchor_spheres[i];
                let cap = capsules[h.cap];
                let o = j * ANCHOR_WORDS;
                out[o] = sp.c[0] as f32;
                out[o + 1] = sp.c[1] as f32;
                out[o + 2] = sp.c[2] as f32;
                out[o + 3] = h.dir[0] as f32;
                out[o + 4] = h.dir[1] as f32;
                out[o + 5] = h.dir[2] as f32;
                out[o + 6] = sp.r as f32;
                out[o + 7] = tints[i] as f32;
                out[o + 8] = h.kind;
                let mut cell = [
                    cap.a[0].floor() as i32,
                    cap.a[1].floor() as i32,
                    cap.a[2].floor() as i32,
                ];
                for k in 0..16 {
                    let t = (h.t - k as f64 * 0.07).max(0.0);
                    let q = [
                        (cap.a[0] + (cap.b[0] - cap.a[0]) * t).floor() as i32,
                        (cap.a[1] + (cap.b[1] - cap.a[1]) * t).floor() as i32,
                        (cap.a[2] + (cap.b[2] - cap.a[2]) * t).floor() as i32,
                    ];
                    if cut_y.is_none_or(|cy| q[1] < cy) && Self::in_capsule(cap, q[0], q[1], q[2]) {
                        cell = q;
                        break;
                    }
                }
                out[o + 9] = cell[0] as f32;
                out[o + 10] = cell[1] as f32;
                out[o + 11] = cell[2] as f32;
            }
            Some(out)
        };

        Ok(Self {
            wood,
            sapwood,
            heartwood,
            foliage,
            cut_axis: ca,
            cut_y,
            bx,
            by,
            spheres,
            capsules,
            bins,
            lump_scale,
            noise,
            anchors,
            needles: p.leader.unwrap_or(false),
        })
    }

    /// Its crown seen from above, for the far canopy (the port's own, Session 39): the ground its spheres cover (m²), their mean bottom
    /// and top over that ground and the widest of them across (voxels over and along its box). `None` without a crown.
    pub fn crown_profile(&self) -> Option<[f64; 4]> {
        if self.spheres.is_empty() {
            return None;
        }
        // (columns of 8 voxels, each sphere over the columns of its square only)
        const STEP: f64 = 8.0;
        let (mut x0, mut x1, mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for sp in &self.spheres {
            x0 = x0.min(sp.c[0] - sp.r);
            x1 = x1.max(sp.c[0] + sp.r);
            z0 = z0.min(sp.c[2] - sp.r);
            z1 = z1.max(sp.c[2] + sp.r);
        }
        let nx = ((x1 - x0) / STEP).ceil().max(1.0) as usize;
        let nz = ((z1 - z0) / STEP).ceil().max(1.0) as usize;
        let mut lo = vec![f64::INFINITY; nx * nz];
        let mut hi = vec![f64::NEG_INFINITY; nx * nz];
        for sp in &self.spheres {
            if sp.r <= 0.0 || sp.ry <= 0.0 {
                continue;
            }
            let i0 = ((sp.c[0] - sp.r - x0) / STEP).floor().max(0.0) as usize;
            let i1 = (((sp.c[0] + sp.r - x0) / STEP).ceil() as usize).min(nx);
            let j0 = ((sp.c[2] - sp.r - z0) / STEP).floor().max(0.0) as usize;
            let j1 = (((sp.c[2] + sp.r - z0) / STEP).ceil() as usize).min(nz);
            for j in j0..j1 {
                let dz = z0 + (j as f64 + 0.5) * STEP - sp.c[2];
                for i in i0..i1 {
                    let dx = x0 + (i as f64 + 0.5) * STEP - sp.c[0];
                    let d = (dx * dx + dz * dz) / (sp.r * sp.r);
                    if d < 1.0 {
                        let h = sp.ry * (1.0 - d).sqrt();
                        let at = i + nx * j;
                        lo[at] = lo[at].min(sp.c[1] - h);
                        hi[at] = hi[at].max(sp.c[1] + h);
                    }
                }
            }
        }
        let (mut n, mut lo_sum, mut hi_sum) = (0usize, 0.0, 0.0);
        for (l, h) in lo.iter().zip(&hi) {
            if l < h {
                n += 1;
                lo_sum += l;
                hi_sum += h;
            }
        }
        if n == 0 {
            return None;
        }
        let width = (x1 - x0).max(z1 - z0);
        Some([n as f64 * STEP * STEP * 1e-4, lo_sum / n as f64, hi_sum / n as f64, width])
    }

    #[inline]
    fn depth2(sp: TreeSphere, x: i32, y: i32, z: i32) -> f64 {
        let dx = x as f64 + 0.5 - sp.c[0];
        let dy = y as f64 + 0.5 - sp.c[1];
        let dz = z as f64 + 0.5 - sp.c[2];
        (dx * dx + dz * dz) / (sp.r * sp.r) + (dy * dy) / (sp.ry * sp.ry)
    }

    #[inline]
    fn lumpy(d: f64, n: f64) -> bool {
        let k = 1.0 + TREE_LUMP * (2.0 * n - 1.0);
        d <= k * k
    }

    #[inline]
    fn in_sphere(&self, sp: TreeSphere, x: i32, y: i32, z: i32) -> bool {
        let d = Self::depth2(sp, x, y, z);
        let lo = (1.0 - TREE_LUMP) * (1.0 - TREE_LUMP);
        if d <= lo {
            return true;
        }
        let hi = (1.0 + TREE_LUMP) * (1.0 + TREE_LUMP);
        d <= hi
            && Self::lumpy(
                d,
                self.noise.sample(
                    (x as f64 + 0.5) * self.lump_scale,
                    (y as f64 + 0.5) * self.lump_scale,
                    (z as f64 + 0.5) * self.lump_scale,
                ),
            )
    }

    #[inline]
    fn in_capsule(c: TreeCapsule, x: i32, y: i32, z: i32) -> bool {
        let ab0 = c.b[0] - c.a[0];
        let ab1 = c.b[1] - c.a[1];
        let ab2 = c.b[2] - c.a[2];
        let mut len2 = ab0 * ab0 + ab1 * ab1 + ab2 * ab2;
        if len2 == 0.0 {
            len2 = 1.0;
        }
        let q0 = x as f64 + 0.5 - c.a[0];
        let q1 = y as f64 + 0.5 - c.a[1];
        let q2 = z as f64 + 0.5 - c.a[2];
        let t = ((q0 * ab0 + q1 * ab1 + q2 * ab2) / len2).clamp(0.0, 1.0);
        let r = c.r0 + (c.r1 - c.r0) * t;
        let rx = q0 - ab0 * t;
        let ry = q1 - ab1 * t;
        let rz = q2 - ab2 * t;
        rx * rx + ry * ry + rz * rz <= r * r
    }

    /// Resolve wood material inside a trunk/branch capsule: returns outer bark plus concentric
    /// annual growth rings (sapwood, heartwood, central pith) when `sapwood`/`heartwood` are set.
    #[inline]
    fn wood_at(&self, c: TreeCapsule, x: i32, y: i32, z: i32) -> Option<u8> {
        let ab0 = c.b[0] - c.a[0];
        let ab1 = c.b[1] - c.a[1];
        let ab2 = c.b[2] - c.a[2];
        let mut len2 = ab0 * ab0 + ab1 * ab1 + ab2 * ab2;
        if len2 == 0.0 {
            len2 = 1.0;
        }
        let q0 = x as f64 + 0.5 - c.a[0];
        let q1 = y as f64 + 0.5 - c.a[1];
        let q2 = z as f64 + 0.5 - c.a[2];
        let t = ((q0 * ab0 + q1 * ab1 + q2 * ab2) / len2).clamp(0.0, 1.0);
        let r = c.r0 + (c.r1 - c.r0) * t;
        let rx = q0 - ab0 * t;
        let ry = q1 - ab1 * t;
        let rz = q2 - ab2 * t;
        let dist2 = rx * rx + ry * ry + rz * rz;
        if dist2 > r * r {
            return None;
        }
        if (self.sapwood.is_none() && self.heartwood.is_none()) || r < 5.0 {
            return Some(self.wood);
        }
        let sap = self.sapwood.unwrap_or(self.wood);
        let heart = self.heartwood.unwrap_or(sap);
        let dist = dist2.sqrt();
        let ang = rz.atan2(rx);
        let bark = (r * 0.14).clamp(1.8, 2.8) + 0.35 * (ang * 12.0 + y as f64 * 0.06).sin();
        if dist >= r - bark {
            return Some(self.wood);
        }
        let wobble = 0.65 * (ang * 3.0 + y as f64 * 0.02).sin() + 0.35 * (ang * 5.0 - y as f64 * 0.015).cos();
        let ring_r = (dist + wobble).max(0.0);
        if ring_r < 2.2 {
            return Some(self.wood);
        }
        let inner_r = (r - bark).max(3.0);
        let phase = (ring_r / 2.6).fract();
        if ring_r < inner_r * 0.56 {
            // Warm heartwood core with darker annual ring lines
            if phase < 0.28 { Some(self.wood) } else { Some(heart) }
        } else {
            // Pale sapwood outer rings with amber-brown growth rings
            if phase < 0.30 { Some(heart) } else { Some(sap) }
        }
    }
}

impl VoxelGenerator for TreeGenerator {
    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        if let Some(cy) = self.cut_y {
            let coord = if self.cut_axis == 1 { y } else { x };
            if coord >= cy {
                return 0;
            }
        }
        let k = (x >> 4) + self.bx * ((y >> 4) + self.by * (z >> 4));
        let Some(e) = self.bins.get(&k) else {
            return 0;
        };
        for &ci in &e.capsules {
            if let Some(m) = self.wood_at(self.capsules[ci], x, y, z) {
                return m;
            }
        }
        for &si in &e.spheres {
            if self.in_sphere(self.spheres[si], x, y, z) {
                return self.foliage;
            }
        }
        0
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let k = (lo.x >> 4) + self.bx * ((lo.y >> 4) + self.by * (lo.z >> 4));
        let Some(e) = self.bins.get(&k) else {
            return 0;
        };
        if let Some(cy) = self.cut_y {
            let lo_c = if self.cut_axis == 1 { lo.y } else { lo.x };
            let hi_c = if self.cut_axis == 1 { hi.y } else { hi.x };
            if lo_c >= cy {
                return 0;
            }
            if hi_c > cy {
                return -1;
            }
        }
        if !e.capsules.is_empty() {
            return -1;
        }
        for &si in &e.spheres {
            let sp = self.spheres[si];
            let a = sp.r * (1.0 - TREE_LUMP) - 1.0;
            let b = sp.ry * (1.0 - TREE_LUMP) - 1.0;
            if !(a > 0.0 && b > 0.0) {
                continue;
            }
            let mut all = true;
            for corner in 0..8 {
                let px = if corner & 1 != 0 { hi.x } else { lo.x } as f64;
                let py = if corner & 2 != 0 { hi.y } else { lo.y } as f64;
                let pz = if corner & 4 != 0 { hi.z } else { lo.z } as f64;
                let v = ((px - sp.c[0]).powi(2) + (pz - sp.c[2]).powi(2)) / (a * a)
                    + (py - sp.c[1]).powi(2) / (b * b);
                if v > 1.0 {
                    all = false;
                    break;
                }
            }
            if all {
                return self.foliage as i16;
            }
        }
        -1
    }

    fn fill(&self, lo: IVec3, mut hi: IVec3, b: &mut [u8; BRICK_CELLS]) -> u32 {
        let k = (lo.x >> 4) + self.bx * ((lo.y >> 4) + self.by * (lo.z >> 4));
        let Some(e) = self.bins.get(&k) else {
            return 0;
        };
        if let Some(cy) = self.cut_y {
            if self.cut_axis == 1 {
                if lo.y >= cy {
                    return 0;
                }
                if hi.y > cy {
                    hi.y = cy;
                }
            } else {
                if lo.x >= cy {
                    return 0;
                }
                if hi.x > cy {
                    hi.x = cy;
                }
            }
        }
        let mut n = 0u32;
        let lo_lump = (1.0 - TREE_LUMP) * (1.0 - TREE_LUMP);
        let hi_lump = (1.0 + TREE_LUMP) * (1.0 + TREE_LUMP);
        for &si in &e.spheres {
            let sp = self.spheres[si];
            let r = sp.r * (1.0 + TREE_LUMP);
            let ry = sp.ry * (1.0 + TREE_LUMP);
            let z0 = lo.z.max((sp.c[2] - r).floor() as i32);
            let z1 = hi.z.min((sp.c[2] + r).ceil() as i32 + 1);
            let y0_b = lo.y.max((sp.c[1] - ry).floor() as i32);
            let y1_b = hi.y.min((sp.c[1] + ry).ceil() as i32 + 1);
            for z in z0..z1 {
                let zz = (z as f64 + 0.5) * self.lump_scale;
                let iz0 = zz.floor() as i32;
                let sz = ValueNoise3::smooth(zz - iz0 as f64);
                let dz_n = (z as f64 + 0.5 - sp.c[2]) / r;
                let dz2 = dz_n * dz_n;
                for y in y0_b..y1_b {
                    let dy_n = (y as f64 + 0.5 - sp.c[1]) / ry;
                    let d2 = 1.0 - dy_n * dy_n - dz2;
                    if d2 < 0.0 {
                        continue;
                    }
                    let w = r * d2.sqrt();
                    let row = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                    let yy = (y as f64 + 0.5) * self.lump_scale;
                    let iy0 = yy.floor() as i32;
                    let sy = ValueNoise3::smooth(yy - iy0 as f64);
                    let mut line: Option<i32> = None;
                    let mut n0 = 0.0;
                    let mut n1 = 0.0;
                    let x0 = lo.x.max((sp.c[0] - w - 0.5).floor() as i32);
                    let x1 = hi.x.min((sp.c[0] + w).ceil() as i32 + 1);
                    for x in x0..x1 {
                        let idx = (x & 15) as usize + row;
                        if b[idx] != 0 {
                            continue;
                        }
                        let d = Self::depth2(sp, x, y, z);
                        if d > hi_lump {
                            continue;
                        }
                        if d > lo_lump {
                            let xx = (x as f64 + 0.5) * self.lump_scale;
                            let ix = xx.floor() as i32;
                            if line != Some(ix) {
                                line = Some(ix);
                                n0 = self.noise.column(ix, iy0, iz0, sy, sz);
                                n1 = self.noise.column(ix + 1, iy0, iz0, sy, sz);
                            }
                            if !Self::lumpy(d, n0 + (n1 - n0) * ValueNoise3::smooth(xx - ix as f64))
                            {
                                continue;
                            }
                        }
                        b[idx] = self.foliage;
                        n += 1;
                    }
                }
            }
        }
        for &ci in &e.capsules {
            let cap = self.capsules[ci];
            let r = cap.r0.max(cap.r1);
            let z0 = lo.z.max((cap.a[2].min(cap.b[2]) - r).floor() as i32);
            let z1 = hi.z.min((cap.a[2].max(cap.b[2]) + r).ceil() as i32 + 1);
            let y0 = lo.y.max((cap.a[1].min(cap.b[1]) - r).floor() as i32);
            let y1 = hi.y.min((cap.a[1].max(cap.b[1]) + r).ceil() as i32 + 1);
            let x0 = lo.x.max((cap.a[0].min(cap.b[0]) - r).floor() as i32);
            let x1 = hi.x.min((cap.a[0].max(cap.b[0]) + r).ceil() as i32 + 1);
            for z in z0..z1 {
                for y in y0..y1 {
                    for x in x0..x1 {
                        if let Some(m) = self.wood_at(cap, x, y, z) {
                            let idx = (x & 15) as usize
                                + 16 * (y & 15) as usize
                                + 256 * (z & 15) as usize;
                            if b[idx] == 0 {
                                n += 1;
                            }
                            b[idx] = m;
                        }
                    }
                }
            }
        }
        n
    }
}

// ============================================================================
// Terrain: Rivers, Surface Rules, Overhangs, Caves, Pyramid
// ============================================================================

pub const RIVER_STRIDE: usize = 16;
pub const MAX_RIVER_SEGMENTS: usize = 512;
const RIVER_CELL: f64 = 2048.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RiverParams {
    pub points: Vec<[f64; 3]>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub bank: Option<f64>,
    #[serde(default)]
    pub bed: Option<String>,
    #[serde(default)]
    pub levee: Option<f64>,
    #[serde(default)]
    pub crest: Option<f64>,
}

/// GPU-ready 16-float (`4 × vec4<f32>`) river segment record (`terrain-gen.wgsl`): its first point in whole voxels (exact in `f32` to 2^24)
/// and their parts in `part` (16 bits each, x the low ones), its second from the first.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq)]
pub struct GpuRiverSegment {
    pub x0: f32,
    pub z0: f32,
    pub y0: f32,
    pub half_width: f32,
    pub dx: f32,
    pub dz: f32,
    pub y1: f32,
    pub bank: f32,
    pub prev_x: f32,
    pub prev_z: f32,
    pub next_x: f32,
    pub next_z: f32,
    pub levee: f32,
    pub crest: f32,
    pub bed: f32,
    pub part: u32,
}

const _: () = assert!(std::mem::size_of::<GpuRiverSegment>() == 64);

#[derive(Debug, Clone)]
struct RiverCell {
    order: Vec<usize>,
    low: Vec<f64>,
    top: Vec<f64>,
    levees: Vec<usize>,
}

/// Thread-safe river segment store with lazy 2048-voxel spatial index.
#[derive(Debug)]
pub struct RiverSet {
    pub segs: Vec<f64>,
    cells: RwLock<FxHashMap<(i32, i32), Arc<RiverCell>>>,
}

impl RiverSet {
    pub fn build<F>(
        rivers: Option<&[RiverParams]>,
        mut material: F,
    ) -> Result<Self, SceneError>
    where
        F: FnMut(&str) -> Result<u8, SceneError>,
    {
        let mut out = Vec::new();
        for r in rivers.unwrap_or(&[]) {
            let pts = &r.points;
            let dir = |k: usize| -> [f64; 2] {
                let dx = pts[k + 1][0] - pts[k][0];
                let dz = pts[k + 1][1] - pts[k][1];
                let l = hypot2(dx, dz);
                if l > 0.0 { [dx / l, dz / l] } else { [0.0, 0.0] }
            };
            let bed = material(r.bed.as_deref().unwrap_or("gravel"))? as f64;
            for k in 1..pts.len() {
                let a = pts[k - 1];
                let b = pts[k];
                let prev = if k > 1 { dir(k - 2) } else { [0.0, 0.0] };
                let next = if k + 1 < pts.len() { dir(k) } else { [0.0, 0.0] };
                out.extend_from_slice(&[
                    a[0],
                    a[1],
                    a[2],
                    r.width.unwrap_or(200.0) * 0.5,
                    b[0],
                    b[1],
                    b[2],
                    r.bank.unwrap_or(0.6),
                    prev[0],
                    prev[1],
                    next[0],
                    next[1],
                    r.levee.unwrap_or(0.0),
                    r.crest.unwrap_or(50.0),
                    bed,
                    0.0,
                ]);
            }
        }
        if out.len() > MAX_RIVER_SEGMENTS * RIVER_STRIDE {
            return Err(SceneError::validation(format!(
                "terrain.rivers: at most {MAX_RIVER_SEGMENTS} river segments allowed"
            )));
        }
        Ok(Self {
            segs: out,
            cells: RwLock::new(FxHashMap::default()),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.segs.is_empty()
    }

    pub fn gpu_segments(&self) -> Vec<GpuRiverSegment> {
        self.segs
            .chunks_exact(RIVER_STRIDE)
            .map(|s| GpuRiverSegment {
                x0: s[0].floor() as f32,
                z0: s[1].floor() as f32,
                y0: s[2] as f32,
                half_width: s[3] as f32,
                dx: (s[4] - s[0]) as f32,
                dz: (s[5] - s[1]) as f32,
                y1: s[6] as f32,
                bank: s[7] as f32,
                prev_x: s[8] as f32,
                prev_z: s[9] as f32,
                next_x: s[10] as f32,
                next_z: s[11] as f32,
                levee: s[12] as f32,
                crest: s[13] as f32,
                bed: s[14] as f32,
                part: ((s[0] - s[0].floor()) * 65536.0) as u32 | (((s[1] - s[1].floor()) * 65536.0) as u32) << 16,
            })
            .collect()
    }

    fn get_cell(&self, cx: i32, cz: i32) -> Arc<RiverCell> {
        if let Some(c) = self.cells.read().unwrap().get(&(cx, cz)) {
            return Arc::clone(c);
        }
        let seg = &self.segs;
        let x0 = cx as f64 * RIVER_CELL;
        let z0 = cz as f64 * RIVER_CELL;
        let x1 = x0 + RIVER_CELL;
        let z1 = z0 + RIVER_CELL;
        let n = seg.len() / RIVER_STRIDE;
        let mut lows = vec![0.0f64; n];
        let mut tops = vec![0.0f64; n];
        for j in 0..n {
            let k = j * RIVER_STRIDE;
            let dx = 0.0f64
                .max(seg[k].min(seg[k + 4]) - x1)
                .max(x0 - seg[k].max(seg[k + 4]));
            let dz = 0.0f64
                .max(seg[k + 1].min(seg[k + 5]) - z1)
                .max(z0 - seg[k + 1].max(seg[k + 5]));
            let out = 0.0f64.max((dx * dx + dz * dz).sqrt() - seg[k + 3]);
            let bank = seg[k + 7];
            let lev = seg[k + 12];
            lows[j] = seg[k + 2].min(seg[k + 6]) + out * bank - 1e-3;
            tops[j] = if lev != 0.0 {
                seg[k + 2].max(seg[k + 6])
                    + lev
                    - 0.0f64.max(out - lev / bank.max(1e-3) - seg[k + 13]) * bank
                    + 1e-3
            } else {
                f64::NEG_INFINITY
            };
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| lows[a].total_cmp(&lows[b]));
        let low: Vec<f64> = order.iter().map(|&j| lows[j]).collect();
        let top: Vec<f64> = order.iter().map(|&j| tops[j]).collect();
        let levees: Vec<usize> = (0..n)
            .filter(|&i| top[i] > f64::NEG_INFINITY)
            .collect();
        let cell = Arc::new(RiverCell {
            order: order.into_iter().map(|j| j * RIVER_STRIDE).collect(),
            low,
            top,
            levees,
        });
        let mut map = self.cells.write().unwrap();
        if map.len() >= 4096 {
            map.clear();
        }
        map.insert((cx, cz), Arc::clone(&cell));
        cell
    }

    pub fn relief(&self, h: f64, wx: f64, wz: f64) -> f64 {
        if self.segs.len() <= 8 * RIVER_STRIDE {
            return river_relief_all(&self.segs, h, wx, wz);
        }
        let cell = self.get_cell(
            (wx / RIVER_CELL).floor() as i32,
            (wz / RIVER_CELL).floor() as i32,
        );
        let mut c_best = f64::INFINITY;
        let mut e_best = f64::NEG_INFINITY;
        for &i in &cell.levees {
            if cell.top[i] <= h {
                continue;
            }
            if let Some((c, e)) = river_bank(&self.segs, cell.order[i], wx, wz) {
                if c < c_best {
                    c_best = c;
                }
                if e > e_best {
                    e_best = e;
                }
            }
        }
        let t = h.max(e_best);
        for i in 0..cell.order.len() {
            if cell.low[i] >= c_best.min(t) {
                break;
            }
            if cell.top[i] > h {
                continue;
            }
            if let Some((c, _)) = river_bank(&self.segs, cell.order[i], wx, wz) {
                if c < c_best {
                    c_best = c;
                }
            }
        }
        c_best.min(h.max(e_best))
    }
}

#[inline]
fn river_place(seg: &[f64], k: usize, wx: f64, wz: f64) -> Option<(f64, f64)> {
    let ax = seg[k];
    let az = seg[k + 1];
    let dx = seg[k + 4] - ax;
    let dz = seg[k + 5] - az;
    let l2 = dx * dx + dz * dz;
    let mut t = if l2 > 0.0 {
        ((wx - ax) * dx + (wz - az) * dz) / l2
    } else {
        0.0
    };
    if t < 0.0 {
        if (wx - ax) * seg[k + 8] + (wz - az) * seg[k + 9] < 0.0 {
            return None;
        }
        t = 0.0;
    } else if t > 1.0 {
        if (wx - seg[k + 4]) * seg[k + 10] + (wz - seg[k + 5]) * seg[k + 11] > 0.0 {
            return None;
        }
        t = 1.0;
    }
    let ex = wx - (ax + t * dx);
    let ez = wz - (az + t * dz);
    Some((t, (ex * ex + ez * ez).sqrt() - seg[k + 3]))
}

#[inline]
fn river_bank(seg: &[f64], k: usize, wx: f64, wz: f64) -> Option<(f64, f64)> {
    let (t, d) = river_place(seg, k, wx, wz)?;
    let y = seg[k + 2] + t * (seg[k + 6] - seg[k + 2]);
    let bank = seg[k + 7];
    let lev = seg[k + 12];
    let e = if lev != 0.0 {
        if d <= 0.0 {
            y
        } else {
            y + lev - 0.0f64.max(d - lev / bank.max(1e-3) - seg[k + 13]) * bank
        }
    } else {
        f64::NEG_INFINITY
    };
    let c = y + if d > 0.0 { d * bank } else { 0.0 };
    Some((c, e))
}

pub fn river_relief_all(seg: &[f64], h: f64, wx: f64, wz: f64) -> f64 {
    let mut c_best = f64::INFINITY;
    let mut e_best = f64::NEG_INFINITY;
    let mut k = 0;
    while k < seg.len() {
        if let Some((c, e)) = river_bank(seg, k, wx, wz) {
            if c < c_best {
                c_best = c;
            }
            if e > e_best {
                e_best = e;
            }
        }
        k += RIVER_STRIDE;
    }
    c_best.min(h.max(e_best))
}

pub fn river_matter(seg: &[f64], wx: f64, wz: f64, margin: f64) -> u8 {
    let mut best = f64::INFINITY;
    let mut m = 0u8;
    let mut k = 0;
    while k < seg.len() {
        if let Some((_, d)) = river_place(seg, k, wx, wz) {
            if d <= margin && d < best {
                best = d;
                let bed = seg[k + 14] as u8;
                m = if bed != 0 { bed } else { 1 };
            }
        }
        k += RIVER_STRIDE;
    }
    m
}

pub fn river_near(seg: &[f64], x0: f64, z0: f64, x1: f64, z1: f64, margin: f64) -> Vec<f64> {
    let count = seg.len() / RIVER_STRIDE;
    let mut out = Vec::new();
    for j in 0..count {
        let k = j * RIVER_STRIDE;
        let dx = 0.0f64
            .max(seg[k].min(seg[k + 4]) - x1)
            .max(x0 - seg[k].max(seg[k + 4]));
        let dz = 0.0f64
            .max(seg[k + 1].min(seg[k + 5]) - z1)
            .max(z0 - seg[k + 1].max(seg[k + 5]));
        if (dx * dx + dz * dz).sqrt() - seg[k + 3] <= margin + 1e-3 {
            out.extend_from_slice(&seg[k..k + RIVER_STRIDE]);
        }
    }
    out
}

pub fn river_low(seg: &[f64], x0: f64, z0: f64, x1: f64, z1: f64, top: f64) -> f64 {
    let mut low = f64::INFINITY;
    let mut k = 0;
    while k < seg.len() {
        let y = seg[k + 2].min(seg[k + 6]);
        let reach = seg[k + 3] + 0.0f64.max(top - y) / seg[k + 7].max(1e-3);
        if seg[k].min(seg[k + 4]) - reach <= x1
            && seg[k].max(seg[k + 4]) + reach >= x0
            && seg[k + 1].min(seg[k + 5]) - reach <= z1
            && seg[k + 1].max(seg[k + 5]) + reach >= z0
        {
            low = low.min(y);
        }
        k += RIVER_STRIDE;
    }
    low
}

pub fn river_high(seg: &[f64], x0: f64, z0: f64, x1: f64, z1: f64, bottom: f64) -> f64 {
    let mut high = f64::NEG_INFINITY;
    let mut k = 0;
    while k < seg.len() {
        let lev = seg[k + 12];
        if lev != 0.0 {
            let bank = seg[k + 7].max(1e-3);
            let y = seg[k + 2].max(seg[k + 6]) + lev;
            if y > bottom {
                let reach = seg[k + 3] + lev / bank + seg[k + 13] + (y - bottom) / bank;
                if seg[k].min(seg[k + 4]) - reach <= x1
                    && seg[k].max(seg[k + 4]) + reach >= x0
                    && seg[k + 1].min(seg[k + 5]) - reach <= z1
                    && seg[k + 1].max(seg[k + 5]) + reach >= z0
                {
                    high = high.max(y);
                }
            }
        }
        k += RIVER_STRIDE;
    }
    high
}

// ============================================================================
// Surface Rules (Phase 39.8 & 42.3)
// ============================================================================

pub const MAX_SURFACE_RULES: usize = 64;
pub const MAX_CELL_RULES: usize = 8;
pub const RULE_WORDS: usize = 24;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleNoiseSpec {
    pub size: i32,
    pub above: f64,
    #[serde(default)]
    pub dither: Option<f64>,
    #[serde(default)]
    pub seed: Option<i32>,
    /// How far its patches are bent off its lattice's axes, 0 (default: their sides may show along them) to 1.
    #[serde(default)]
    pub warp: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleWaveSpec {
    pub size: i32,
    pub amplitude: f64,
    #[serde(default)]
    pub seed: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SurfaceRuleSpec {
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub soil: Option<String>,
    #[serde(default)]
    pub soil_depth: Option<f64>,
    #[serde(default)]
    pub under: Option<String>,
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub slope_above: Option<f64>,
    #[serde(default)]
    pub slope_below: Option<f64>,
    #[serde(default)]
    pub noise: Option<RuleNoiseSpec>,
    #[serde(default)]
    pub zone: Option<String>,
    #[serde(default)]
    pub outside: Option<String>,
    #[serde(default)]
    pub wave: Option<RuleWaveSpec>,
    #[serde(default)]
    pub period: Option<f64>,
    #[serde(default)]
    pub irregular: Option<f64>,
    #[serde(default)]
    pub dip: Option<[f64; 2]>,
    #[serde(default)]
    pub cells: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct SurfaceRule {
    pub m: u8,
    pub soil: u8,
    pub soil_depth: f64,
    pub under: u8,
    pub flags: u32,
    pub above: f64,
    pub below: f64,
    pub slope_above: f64,
    pub slope_below: f64,
    pub size: i32,
    pub threshold: i64,
    pub dither: i64,
    pub seed: i32,
    /// How far its noise's place is moved at most (voxels), as two noises of half its size say.
    pub warp: i32,
    pub zone: i32,
    pub wave_size: i32,
    pub wave_amplitude: f64,
    pub wave_seed: i32,
    pub period: f64,
    pub irregular: f64,
    pub lens_size: i32,
    pub dip_x: f64,
    pub dip_z: f64,
}

/// GPU-ready 24-word (`6 × vec4<i32>`) surface rule (`terrain-gen.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq, Eq)]
pub struct GpuSurfaceRule {
    pub words: [u32; RULE_WORDS],
}

const _: () = assert!(std::mem::size_of::<GpuSurfaceRule>() == 96);

impl SurfaceRule {
    pub fn to_gpu(&self) -> GpuSurfaceRule {
        let mut w = [0u32; RULE_WORDS];
        w[0] = self.flags;
        w[1] = self.m as u32;
        w[2] = (self.above as f32).to_bits();
        w[3] = (self.below as f32).to_bits();
        w[4] = (self.slope_above as f32).to_bits();
        w[5] = (self.slope_below as f32).to_bits();
        w[6] = self.size as u32;
        w[7] = (self.threshold as i32) as u32;
        w[8] = (self.dither as i32) as u32;
        w[9] = self.seed as u32;
        w[10] = self.zone as u32;
        w[11] = self.warp as u32;
        w[12] = self.soil as u32;
        w[13] = self.under as u32;
        w[14] = (self.soil_depth as f32).to_bits();
        w[16] = self.wave_size as u32;
        w[17] = (self.wave_amplitude as f32).to_bits();
        w[18] = self.wave_seed as u32;
        w[19] = (self.period as f32).to_bits();
        w[20] = (self.irregular as f32).to_bits();
        w[21] = self.lens_size as u32;
        w[22] = (self.dip_x as f32).to_bits();
        w[23] = (self.dip_z as f32).to_bits();
        GpuSurfaceRule { words: w }
    }
}

pub fn build_surface_rules<F>(
    list: Option<&[SurfaceRuleSpec]>,
    mut material: F,
    zones: &ZoneMaps,
    default_soil_depth: f64,
) -> Result<Vec<SurfaceRule>, SceneError>
where
    F: FnMut(&str) -> Result<u8, SceneError>,
{
    let Some(list) = list else {
        return Ok(Vec::new());
    };
    if list.len() > MAX_SURFACE_RULES {
        return Err(SceneError::validation(format!(
            "terrain.rules: at most {MAX_SURFACE_RULES} rules allowed"
        )));
    }
    if list.iter().filter(|r| r.cells == Some(true)).count() > MAX_CELL_RULES {
        return Err(SceneError::validation(format!(
            "terrain.rules: at most {MAX_CELL_RULES} 'cells' rules allowed"
        )));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, r) in list.iter().enumerate() {
        let w = format!("terrain.rules[{i}]");
        if let Some(cells) = r.cells {
            if !(cells
                && r.under.is_some()
                && r.surface.is_none()
                && r.soil.is_none()
                && (r.above.is_some() || r.below.is_some()))
            {
                return Err(SceneError::validation(format!(
                    "{w}.cells: must be true with only 'under' and 'above' or 'below'"
                )));
            }
        }
        if r.surface.is_none() && r.soil.is_none() && r.under.is_none() {
            return Err(SceneError::validation(format!(
                "{w}: expected 'surface', 'soil', or 'under'"
            )));
        }
        if let Some(sd) = r.soil_depth {
            if !(r.soil.is_some() && sd.is_finite() && sd > 0.0) {
                return Err(SceneError::validation(format!(
                    "{w}.soilDepth: positive depth in voxels required with 'soil'"
                )));
            }
        }
        if r.zone.is_some() && r.outside.is_some() {
            return Err(SceneError::validation(format!(
                "{w}: 'zone' or 'outside', not both"
            )));
        }
        let zone = match r.zone.as_deref().or(r.outside.as_deref()) {
            None => -1,
            Some(zid) => zones
                .index_of(zid)
                .map(|idx| idx as i32)
                .ok_or_else(|| SceneError::validation(format!("{w}: unknown zone '{zid}'")))?,
        };
        for (k, v) in [
            ("above", r.above),
            ("below", r.below),
            ("slopeAbove", r.slope_above),
            ("slopeBelow", r.slope_below),
        ] {
            if let Some(x) = v {
                if !x.is_finite() {
                    return Err(SceneError::validation(format!(
                        "{w}.{k}: expected finite number"
                    )));
                }
            }
        }
        if let Some(ref n) = r.noise {
            if !(2..=RULE_SIZE_MOST).contains(&n.size) {
                return Err(SceneError::validation(format!(
                    "{w}.noise.size: integer from 2 to {RULE_SIZE_MOST} voxels"
                )));
            }
            if n.warp.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
                return Err(SceneError::validation(format!("{w}.noise.warp: expected value in 0..=1")));
            }
            if !(n.above.is_finite() && (0.0..=1.0).contains(&n.above)) {
                return Err(SceneError::validation(format!(
                    "{w}.noise.above: expected value in 0..=1"
                )));
            }
            if let Some(d) = n.dither {
                if !(d.is_finite() && (0.0..=1.0).contains(&d)) {
                    return Err(SceneError::validation(format!(
                        "{w}.noise.dither: expected value in 0..=1"
                    )));
                }
            }
        }
        if let Some(ref v) = r.wave {
            if !(2..=RULE_SIZE_MOST).contains(&v.size) {
                return Err(SceneError::validation(format!(
                    "{w}.wave.size: integer from 2 to {RULE_SIZE_MOST} voxels"
                )));
            }
            if !(v.amplitude.is_finite() && v.amplitude >= 0.0) {
                return Err(SceneError::validation(format!(
                    "{w}.wave.amplitude: expected non-negative voxels"
                )));
            }
        }
        if (r.wave.is_some() || r.period.is_some()) && r.above.is_none() && r.below.is_none() {
            return Err(SceneError::validation(format!(
                "{w}: 'wave' and 'period' require 'above' or 'below'"
            )));
        }
        if let Some(period) = r.period {
            if !(period.is_finite() && period > 0.0) {
                return Err(SceneError::validation(format!(
                    "{w}.period: expected positive period in voxels"
                )));
            }
        }
        if let Some(irreg) = r.irregular {
            if !(irreg.is_finite()
                && (0.0..=1.0).contains(&irreg)
                && r.period.is_some()
                && r.above.is_some()
                && r.below.is_some())
            {
                return Err(SceneError::validation(format!(
                    "{w}.irregular: 0..=1 required with 'period', 'above', and 'below'"
                )));
            }
        }
        if let Some(dip) = r.dip {
            if !(dip[0].is_finite()
                && dip[1].is_finite()
                && (r.above.is_some() || r.below.is_some()))
            {
                return Err(SceneError::validation(format!(
                    "{w}.dip: [dx, dz] required with 'above' or 'below'"
                )));
            }
        }
        let g = r.noise.as_ref().map_or(0, |n| n.size);
        let cell = (g >> lattice_shift(g)) as f64;
        let range = 255.0 * cell * cell;
        let m = match &r.surface {
            Some(s) => material(s)?,
            None => 0,
        };
        let soil = match &r.soil {
            Some(s) => material(s)?,
            None => 0,
        };
        let under = match &r.under {
            Some(s) => material(s)?,
            None => 0,
        };
        let flags = (if r.above.is_some() { 1 } else { 0 })
            | (if r.below.is_some() { 2 } else { 0 })
            | (if r.slope_above.is_some() { 4 } else { 0 })
            | (if r.slope_below.is_some() { 8 } else { 0 })
            | (if r.noise.is_some() { 16 } else { 0 })
            | (if r.zone.is_some() { 32 } else { 0 })
            | (if r.outside.is_some() { 64 } else { 0 })
            | (if r.wave.is_some() { 128 } else { 0 })
            | (if r.period.is_some() { 256 } else { 0 })
            | (if r.irregular.is_some_and(|x| x != 0.0) {
                512
            } else {
                0
            })
            | (if r.dip.is_some() { 1024 } else { 0 })
            | (if r.cells == Some(true) { 2048 } else { 0 });
        let lens_size = match &r.wave {
            Some(v) => v.size,
            None => ((r.period.unwrap_or(0.0) * 8.0).round() as i32).clamp(2, 1024),
        };
        out.push(SurfaceRule {
            m,
            soil,
            soil_depth: r.soil_depth.unwrap_or(default_soil_depth),
            under,
            flags,
            above: r.above.unwrap_or(0.0),
            below: r.below.unwrap_or(0.0),
            slope_above: r.slope_above.unwrap_or(0.0),
            slope_below: r.slope_below.unwrap_or(0.0),
            size: g,
            threshold: r
                .noise
                .as_ref()
                .map_or(0, |n| (n.above * range).round() as i64),
            dither: r
                .noise
                .as_ref()
                .map_or(0, |n| ((n.dither.unwrap_or(0.0) * range) / 256.0).round() as i64),
            seed: r.noise.as_ref().and_then(|n| n.seed).unwrap_or(0),
            warp: r.noise.as_ref().map_or(0, |n| (n.warp.unwrap_or(0.0) * 0.5 * n.size as f64).round() as i32),
            zone,
            wave_size: r.wave.as_ref().map_or(0, |v| v.size),
            wave_amplitude: r.wave.as_ref().map_or(0.0, |v| (v.amplitude as f32) as f64),
            wave_seed: r.wave.as_ref().and_then(|v| v.seed).unwrap_or(0),
            period: r.period.map_or(0.0, |p| (p as f32) as f64),
            irregular: (r.irregular.unwrap_or(0.0) as f32) as f64,
            lens_size,
            dip_x: (r.dip.map_or(0.0, |d| d[0]) as f32) as f64,
            dip_z: (r.dip.map_or(0.0, |d| d[1]) as f32) as f64,
        });
    }
    Ok(out)
}

/// The largest lattice of a rule's noise or wave (voxels).
pub const RULE_SIZE_MOST: i32 = 16384;

/// How many times a lattice is halved to be read in 32 bits: over 1 024 voxels, its places are read every 2, 4... voxels.
#[inline]
fn lattice_shift(g: i32) -> u32 {
    let mut k = 0;
    while (g >> k) > 1024 {
        k += 1;
    }
    k
}

/// A rule's noise at a voxel column, 0 to 255 times its cell's area: its lattice's corners interpolated in integers, its place moved by
/// its warp.
fn rule_noise(r: &SurfaceRule, ix: i32, iz: i32) -> i64 {
    let at = |x: i32, z: i32, g: i32, seed: i32| -> i64 {
        let (cx, cz) = (x.div_euclid(g), z.div_euclid(g));
        let (fx, fz, g64) = ((x - cx * g) as i64, (z - cz * g) as i64, g as i64);
        let c = |di: i32, dj: i32| (rule_hash(cx + di, cz + dj, seed) & 255) as i64;
        let a = c(0, 0) * (g64 - fx) + c(1, 0) * fx;
        let b = c(0, 1) * (g64 - fx) + c(1, 1) * fx;
        a * (g64 - fz) + b * fz
    };
    let k = lattice_shift(r.size);
    let (mut x, mut z) = (ix, iz);
    if r.warp != 0 {
        let g = (r.size >> (k + 1)).max(1);
        let area = (g * g) as i64;
        let (px, pz) = (ix >> k, iz >> k);
        x += ((at(px, pz, g, r.seed ^ 0x3c6e_f372) / area - 128) as i32 * r.warp) >> 7;
        z += ((at(px, pz, g, r.seed ^ 0x5be0_cd19) / area - 128) as i32 * r.warp) >> 7;
    }
    at(x >> k, z >> k, r.size >> k, r.seed)
}

#[inline]
pub fn wave_field(g: i32, s: i32, wx: f64, wz: f64) -> f64 {
    let k = lattice_shift(g);
    let g = g >> k;
    let ix = wx.floor() as i32 >> k;
    let iz = wz.floor() as i32 >> k;
    let cx = ix.div_euclid(g);
    let cz = iz.div_euclid(g);
    let fx = (ix - cx * g) as i64;
    let fz = (iz - cz * g) as i64;
    let g64 = g as i64;
    let c00 = (rule_hash(cx, cz, s) & 255) as i64;
    let c10 = (rule_hash(cx + 1, cz, s) & 255) as i64;
    let c01 = (rule_hash(cx, cz + 1, s) & 255) as i64;
    let c11 = (rule_hash(cx + 1, cz + 1, s) & 255) as i64;
    let v = (c00 * (g64 - fx) + c10 * fx) * (g64 - fz) + (c01 * (g64 - fx) + c11 * fx) * fz;
    v as f64 / (127.5 * (g as f64) * (g as f64)) - 1.0
}

#[inline]
pub fn rule_wave(r: &SurfaceRule, wx: f64, wz: f64) -> f64 {
    r.wave_amplitude * wave_field(r.wave_size, r.wave_seed ^ 0x27d4_eb2f, wx, wz)
}

#[inline]
pub fn altitude_shift(r: &SurfaceRule, wx: f64, wz: f64) -> f64 {
    let mut a = 0.0;
    if r.flags & 128 != 0 {
        a += rule_wave(r, wx, wz);
    }
    if r.flags & 1024 != 0 {
        a += r.dip_x * wx + r.dip_z * wz;
    }
    a
}

#[inline]
pub fn band_of(r: &SurfaceRule, k: i32, wx: f64, wz: f64) -> [f64; 2] {
    let lo = r.above;
    let hi = r.below;
    let s = r.wave_seed ^ 0x1656_67b1;
    let u = (rule_hash(k, 17, s) & 1023) as f64 / 1023.0 - 0.5;
    let t = (rule_hash(k, 29, s) & 1023) as f64 / 1023.0 - 0.5;
    let th = hi - lo;
    let l = (r.irregular
        * th
        * wave_field(r.lens_size, s ^ k.wrapping_mul(0x2c1b_3c6d), wx, wz))
        * 0.5;
    let moved = lo + u * r.irregular * r.period;
    [moved + l, moved + th * (1.0 + 2.0 * t * r.irregular) - l]
}

#[inline]
pub fn altitude_in(r: &SurfaceRule, mut a: f64, wx: f64, wz: f64) -> bool {
    let mut lo = r.above;
    let mut hi = r.below;
    if r.flags & 256 != 0 {
        let k = (a / r.period).floor();
        a -= r.period * k;
        if r.flags & 512 != 0 {
            let b = band_of(r, k as i32, wx, wz);
            lo = b[0];
            hi = b[1];
        }
    }
    if r.flags & 1 != 0 && !(a >= lo) {
        return false;
    }
    if r.flags & 2 != 0 && !(a < hi) {
        return false;
    }
    true
}

pub fn surface_rule_holds(
    r: &SurfaceRule,
    h: f64,
    slope: f64,
    wx: f64,
    wz: f64,
    zones: &ZoneMaps,
    check_altitude: bool,
) -> bool {
    if r.flags & 4 != 0 && !(slope > r.slope_above) {
        return false;
    }
    if r.flags & 8 != 0 && !(slope <= r.slope_below) {
        return false;
    }
    if r.flags & 3 != 0
        && check_altitude
        && !altitude_in(r, h + altitude_shift(r, wx, wz), wx, wz)
    {
        return false;
    }
    if r.flags & 16 != 0 {
        let ix = wx.floor() as i32;
        let iz = wz.floor() as i32;
        let v = rule_noise(r, ix, iz);
        let d = (rule_hash(ix, iz, r.seed ^ 0x5bd1_e995_u32 as i32) & 255) as i64 - 128;
        if !(v + d * r.dither >= r.threshold) {
            return false;
        }
    }
    if r.flags & 96 != 0 {
        let inside = in_zone(zones, r.zone as usize, wx, wz);
        if if r.flags & 32 != 0 { !inside } else { inside } {
            return false;
        }
    }
    true
}

pub fn surface_rule_chance(
    r: &SurfaceRule,
    h: f64,
    slope: f64,
    wx: f64,
    wz: f64,
    zones: &ZoneMaps,
) -> f64 {
    if r.flags & 4 != 0 && !(slope > r.slope_above) {
        return 0.0;
    }
    if r.flags & 8 != 0 && !(slope <= r.slope_below) {
        return 0.0;
    }
    if r.flags & 3 != 0 && !altitude_in(r, h + altitude_shift(r, wx, wz), wx, wz) {
        return 0.0;
    }
    let mut p = 1.0;
    if r.flags & 16 != 0 {
        let v = rule_noise(r, wx.floor() as i32, wz.floor() as i32);
        p *= if r.dither > 0 {
            (128.0 - ((r.threshold - v) as f64 / r.dither as f64).ceil()).clamp(0.0, 256.0) / 256.0
        } else if v >= r.threshold {
            1.0
        } else {
            0.0
        };
    }
    if r.flags & 96 != 0 {
        let inside = zone_chance(zones, r.zone as usize, wx, wz);
        p *= if r.flags & 32 != 0 {
            inside
        } else {
            1.0 - inside
        };
    }
    p
}

#[allow(clippy::too_many_arguments)]
pub fn rule_bound(
    r: &SurfaceRule,
    h_lo: f64,
    h_hi: f64,
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
    zones: &ZoneMaps,
    a_lo: f64,
    a_hi: f64,
) -> i32 {
    let mut b = 2;
    let cells = r.flags & 2048 != 0;
    let mut lo = if cells { a_lo } else { h_lo };
    let mut hi = if cells { a_hi } else { h_hi };
    if r.flags & 128 != 0 {
        lo -= r.wave_amplitude;
        hi += r.wave_amplitude;
    }
    if r.flags & 1024 != 0 {
        lo += (r.dip_x * x0).min(r.dip_x * x1) + (r.dip_z * z0).min(r.dip_z * z1);
        hi += (r.dip_x * x0).max(r.dip_x * x1) + (r.dip_z * z0).max(r.dip_z * z1);
    }
    if r.flags & 3 != 0 && r.flags & 256 != 0 {
        b = 1;
    } else {
        if r.flags & 1 != 0 {
            if hi < r.above {
                return 0;
            }
            if !(lo >= r.above) {
                b = 1;
            }
        }
        if r.flags & 2 != 0 {
            if lo >= r.below {
                return 0;
            }
            if !(hi < r.below) {
                b = 1;
            }
        }
    }
    if r.flags & 28 != 0 {
        b = 1;
    }
    if r.flags & 96 != 0 {
        let z = zone_bound(zones, r.zone as usize, x0, x1, z0, z1);
        if z == (if r.flags & 32 != 0 { 0 } else { 2 }) {
            return 0;
        }
        if z == 1 {
            b = 1;
        }
    }
    b
}

#[allow(clippy::too_many_arguments)]
pub fn under_bound(
    rules: &[SurfaceRule],
    under: u8,
    h_lo: f64,
    h_hi: f64,
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
    zones: &ZoneMaps,
    a_lo: f64,
    a_hi: f64,
) -> i32 {
    let mut one: i32 = -1;
    for r in rules {
        if r.under == 0 {
            continue;
        }
        let b = rule_bound(r, h_lo, h_hi, x0, x1, z0, z1, zones, a_lo, a_hi);
        if b == 0 {
            continue;
        }
        if one < 0 {
            one = r.under as i32;
        } else if one != r.under as i32 {
            return -1;
        }
        if b == 2 {
            return one;
        }
    }
    if one < 0 || one == under as i32 {
        under as i32
    } else {
        -1
    }
}

// ============================================================================
// Overhangs (Phase 39.8)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverhangSpec {
    pub zone: String,
    #[serde(default)]
    pub top: Option<i32>,
    #[serde(default)]
    pub depth: Option<i32>,
    #[serde(default)]
    pub size: Option<[i32; 2]>,
    #[serde(default)]
    pub octaves: Option<usize>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub seed: Option<i32>,
    #[serde(default)]
    pub most: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct Overhangs {
    pub zone: usize,
    pub top: i32,
    pub depth: i32,
    pub across: i32,
    pub up: i32,
    pub octaves: usize,
    pub tq: i32,
    pub seed: i32,
    pub most: i32,
}

#[derive(Debug, Clone)]
struct OverhangOctaveCache {
    cx: i32,
    cy: i32,
    cz: i32,
    valid: bool,
    h: [i64; 8],
    fx: i64,
    fz: i64,
    a: i64,
    b: i64,
}

impl Default for OverhangOctaveCache {
    fn default() -> Self {
        Self {
            cx: 0,
            cy: 0,
            cz: 0,
            valid: false,
            h: [0; 8],
            fx: -1,
            fz: -1,
            a: 0,
            b: 0,
        }
    }
}

pub fn build_overhangs(
    spec: Option<&OverhangSpec>,
    zones: &ZoneMaps,
) -> Result<Option<Overhangs>, SceneError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    let w = "terrain.overhangs";
    let zone = zones
        .index_of(&spec.zone)
        .ok_or_else(|| SceneError::validation(format!("{w}: unknown zone '{}'", spec.zone)))?;
    let top = spec.top.unwrap_or(0);
    let depth = spec.depth.unwrap_or(150);
    let size = spec.size.unwrap_or([300, 40]);
    let octaves = spec.octaves.unwrap_or(2);
    let threshold = spec.threshold.unwrap_or(0.55);
    let seed = spec.seed.unwrap_or(0);
    let most = spec.most.unwrap_or(16);
    if !(0..=4096).contains(&top) {
        return Err(SceneError::validation(format!("{w}.top: 0..=4096 voxels")));
    }
    if !(top..=4096).contains(&depth) {
        return Err(SceneError::validation(format!(
            "{w}.depth: {top}..=4096 voxels"
        )));
    }
    if !(2..=65536).contains(&size[0]) || !(2..=65536).contains(&size[1]) {
        return Err(SceneError::validation(format!(
            "{w}.size: [across, up] in 2..=65536 voxels"
        )));
    }
    if !(1..=3).contains(&octaves) {
        return Err(SceneError::validation(format!("{w}.octaves: 1..=3")));
    }
    if !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)) {
        return Err(SceneError::validation(format!("{w}.threshold: 0..=1")));
    }
    if ![1, 2, 4, 8, 16, 32, 64].contains(&most) {
        return Err(SceneError::validation(format!(
            "{w}.most: power of two in 1..=64"
        )));
    }
    Ok(Some(Overhangs {
        zone,
        top,
        depth,
        across: size[0],
        up: size[1],
        octaves,
        tq: (threshold * 127.0).round() as i32,
        seed,
        most,
    }))
}

#[inline]
fn overhang_lattice(
    g: i32,
    v: i32,
    seed: i32,
    ix: i32,
    iy: i32,
    iz: i32,
    cache: Option<&mut OverhangOctaveCache>,
) -> i32 {
    let cx = ix.div_euclid(g);
    let cy = iy.div_euclid(v);
    let cz = iz.div_euclid(g);
    let fx = (((ix - cx * g) as i64) * 128) / g as i64;
    let fy = (((iy - cy * v) as i64) * 128) / v as i64;
    let fz = (((iz - cz * g) as i64) * 128) / g as i64;

    if let Some(c) = cache {
        if !(c.valid && c.cx == cx && c.cy == cy && c.cz == cz) {
            let s0 = seed ^ cy.wrapping_mul(0x27d4_eb2f);
            let s1 = seed ^ (cy + 1).wrapping_mul(0x27d4_eb2f);
            c.cx = cx;
            c.cy = cy;
            c.cz = cz;
            c.valid = true;
            c.fx = -1;
            c.h = [
                (rule_hash(cx, cz, s0) & 127) as i64,
                (rule_hash(cx + 1, cz, s0) & 127) as i64,
                (rule_hash(cx, cz + 1, s0) & 127) as i64,
                (rule_hash(cx + 1, cz + 1, s0) & 127) as i64,
                (rule_hash(cx, cz, s1) & 127) as i64,
                (rule_hash(cx + 1, cz, s1) & 127) as i64,
                (rule_hash(cx, cz + 1, s1) & 127) as i64,
                (rule_hash(cx + 1, cz + 1, s1) & 127) as i64,
            ];
        }
        if c.fx != fx || c.fz != fz {
            c.fx = fx;
            c.fz = fz;
            c.a = c.h[0] * (128 - fx) * (128 - fz)
                + c.h[1] * fx * (128 - fz)
                + c.h[2] * (128 - fx) * fz
                + c.h[3] * fx * fz;
            c.b = c.h[4] * (128 - fx) * (128 - fz)
                + c.h[5] * fx * (128 - fz)
                + c.h[6] * (128 - fx) * fz
                + c.h[7] * fx * fz;
        }
        ((c.a * (128 - fy) + c.b * fy) >> 21) as i32
    } else {
        let s0 = seed ^ cy.wrapping_mul(0x27d4_eb2f);
        let s1 = seed ^ (cy + 1).wrapping_mul(0x27d4_eb2f);
        let h0 = (rule_hash(cx, cz, s0) & 127) as i64;
        let h1 = (rule_hash(cx + 1, cz, s0) & 127) as i64;
        let h2 = (rule_hash(cx, cz + 1, s0) & 127) as i64;
        let h3 = (rule_hash(cx + 1, cz + 1, s0) & 127) as i64;
        let h4 = (rule_hash(cx, cz, s1) & 127) as i64;
        let h5 = (rule_hash(cx + 1, cz, s1) & 127) as i64;
        let h6 = (rule_hash(cx, cz + 1, s1) & 127) as i64;
        let h7 = (rule_hash(cx + 1, cz + 1, s1) & 127) as i64;
        let a = h0 * (128 - fx) * (128 - fz)
            + h1 * fx * (128 - fz)
            + h2 * (128 - fx) * fz
            + h3 * fx * fz;
        let b = h4 * (128 - fx) * (128 - fz)
            + h5 * fx * (128 - fz)
            + h6 * (128 - fx) * fz
            + h7 * fx * fz;
        ((a * (128 - fy) + b * fy) >> 21) as i32
    }
}

pub fn overhang_noise(o: &Overhangs, ix: i32, iy: i32, iz: i32) -> i32 {
    let mut v = 0;
    let mut w = 0;
    for k in 0..o.octaves {
        let g = 1 << (o.octaves - 1 - k);
        v += g
            * overhang_lattice(
                (o.across >> k).max(1),
                (o.up >> k).max(1),
                o.seed ^ ((k as i32 + 1).wrapping_mul(0x1656_67b1)),
                ix,
                iy,
                iz,
                None,
            );
        w += g;
    }
    v / w
}

fn overhang_noise_cached(
    o: &Overhangs,
    ix: i32,
    iy: i32,
    iz: i32,
    caches: &mut [OverhangOctaveCache; 3],
) -> i32 {
    let mut v = 0;
    let mut w = 0;
    for k in 0..o.octaves {
        let g = 1 << (o.octaves - 1 - k);
        v += g
            * overhang_lattice(
                (o.across >> k).max(1),
                (o.up >> k).max(1),
                o.seed ^ ((k as i32 + 1).wrapping_mul(0x1656_67b1)),
                ix,
                iy,
                iz,
                Some(&mut caches[k]),
            );
        w += g;
    }
    v / w
}

#[inline]
pub fn overhang_carves(
    o: &Overhangs,
    w8: u8,
    d: i32,
    s: i32,
    ix: i32,
    iy: i32,
    iz: i32,
) -> bool {
    let t = d * s;
    if w8 == 0 || t < o.top || t > o.depth {
        return false;
    }
    overhang_noise(o, ix, iy, iz) * 255 > o.tq * 255 + (255 - w8 as i32) * (127 - o.tq)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn overhang_carves_cached(
    o: &Overhangs,
    w8: u8,
    d: i32,
    s: i32,
    ix: i32,
    iy: i32,
    iz: i32,
    caches: &mut [OverhangOctaveCache; 3],
) -> bool {
    let t = d * s;
    if w8 == 0 || t < o.top || t > o.depth {
        return false;
    }
    overhang_noise_cached(o, ix, iy, iz, caches) * 255
        > o.tq * 255 + (255 - w8 as i32) * (127 - o.tq)
}

// ============================================================================
// Caves (Quadratic B-spline 3D Perlin noise, exact parity with procedural.ts)
// ============================================================================

const CAVE_STEP: i32 = 8;
const CLOSED_MARGIN: f64 = 2000.0;
const FIELD_MARGIN: f64 = 1e-9;

fn spline8_table() -> &'static [f64; 24] {
    static TABLE: OnceLock<[f64; 24]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = [0.0f64; 24];
        for u in 0..8 {
            let t = u as f64 / 8.0;
            out[u * 3] = 0.5 * (1.0 - t) * (1.0 - t);
            out[u * 3 + 1] = 0.5 + t * (1.0 - t);
            out[u * 3 + 2] = 0.5 * t * t;
        }
        out
    })
}

fn cave_weights_table() -> &'static Vec<f64> {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let s = CAVE_STEP as usize;
        let w = |t: f64| [0.5 * (1.0 - t) * (1.0 - t), 0.5 + t * (1.0 - t), 0.5 * t * t];
        let mut out = vec![0.0f64; s * s * s * 27];
        for v in 0..(s * s * s) {
            let a = w((v % s) as f64 / s as f64);
            let b = w(((v / s) % s) as f64 / s as f64);
            let c = w((v / (s * s)) as f64 / s as f64);
            for n in 0..27 {
                out[v * 27 + n] = a[n % 3] * b[(n / 3) % 3] * c[n / 9];
            }
        }
        out
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToggleOr<T> {
    Off(bool),
    Config(T),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChambersSpec {
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub flatten: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TunnelsSpec {
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub flatten: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EntrancesSpec {
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub ramp: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CaveParams {
    #[serde(default)]
    pub chambers: Option<ToggleOr<ChambersSpec>>,
    #[serde(default)]
    pub tunnels: Option<ToggleOr<TunnelsSpec>>,
    #[serde(default)]
    pub entrances: Option<ToggleOr<EntrancesSpec>>,
    #[serde(default)]
    pub roof: Option<f64>,
    #[serde(default)]
    pub depth: Option<f64>,
    #[serde(default)]
    pub fade: Option<f64>,
}

#[derive(Debug, Clone)]
struct ChamberCfg {
    threshold: f64,
    cx: f64,
    cy: f64,
}

#[derive(Debug, Clone)]
struct TunnelCfg {
    width: f64,
    widest: f64,
    tx: f64,
    ty: f64,
}

#[derive(Debug, Clone)]
struct EntranceCfg {
    scale: f64,
    threshold: f64,
    ramp: f64,
}

/// Thread-safe cave field (`Send + Sync`), with zero mutable aliasing on evaluation.
#[derive(Debug)]
pub struct CaveField {
    ch: Option<ChamberCfg>,
    tu: Option<TunnelCfg>,
    en: Option<EntranceCfg>,
    octaves: [f64; 4],
    freqs: [f64; 4],
    rest: [f64; 4],
    nc: [GradientNoise3; 4],
    na: GradientNoise3,
    nb: GradientNoise3,
    nwig: GradientNoise3,
    nw: GradientNoise3,
    ne: ValueNoise2,
    pub roof: f64,
    pub depth: f64,
    fade: f64,
    k_lift: f64,
    slope_c: f64,
    slope_t: f64,
    cache: RwLock<FxHashMap<(i32, i32, i32), [f64; 4]>>,
}

/// Stack-owned scratch buffer for evaluating one 8³ cave lattice block.
struct CaveBlockScratch {
    cell: [f64; 108],
    fields: [f64; 4 * 512],
}

impl CaveBlockScratch {
    fn new() -> Self {
        Self {
            cell: [0.0; 108],
            fields: [0.0; 4 * 512],
        }
    }
}

impl CaveField {
    pub fn new(c: &CaveParams, seed: i32) -> Self {
        let ch = match &c.chambers {
            Some(ToggleOr::Off(false)) => None,
            Some(ToggleOr::Config(cfg)) => {
                let scale = cfg.scale.unwrap_or(2400.0);
                let flatten = cfg.flatten.unwrap_or(0.6);
                Some(ChamberCfg {
                    threshold: cfg.threshold.unwrap_or(0.42),
                    cx: 1.0 / scale,
                    cy: 1.0 / (scale * flatten),
                })
            }
            _ => Some(ChamberCfg {
                threshold: 0.42,
                cx: 1.0 / 2400.0,
                cy: 1.0 / (2400.0 * 0.6),
            }),
        };
        let tu = match &c.tunnels {
            Some(ToggleOr::Off(false)) => None,
            Some(ToggleOr::Config(cfg)) => {
                let scale = cfg.scale.unwrap_or(1500.0);
                let width = cfg.width.unwrap_or(0.075);
                let flatten = cfg.flatten.unwrap_or(0.75);
                Some(TunnelCfg {
                    width,
                    widest: width * 1.45,
                    tx: 1.0 / scale,
                    ty: 1.0 / (scale * flatten),
                })
            }
            _ => Some(TunnelCfg {
                width: 0.075,
                widest: 0.075 * 1.45,
                tx: 1.0 / 1500.0,
                ty: 1.0 / (1500.0 * 0.75),
            }),
        };
        let en = match &c.entrances {
            Some(ToggleOr::Off(false)) => None,
            Some(ToggleOr::Config(cfg)) => Some(EntranceCfg {
                scale: cfg.scale.unwrap_or(3000.0),
                threshold: cfg.threshold.unwrap_or(0.75),
                ramp: cfg.ramp.unwrap_or(0.12),
            }),
            _ => Some(EntranceCfg {
                scale: 3000.0,
                threshold: 0.75,
                ramp: 0.12,
            }),
        };
        let octaves = [1.0, 0.5, 0.25, 0.12];
        let freqs = [1.0, 2.1, 4.4, 9.3];
        let mut rest = [0.0; 4];
        for i in 0..4 {
            let mut sum = 0.0;
            for j in (i + 1)..4 {
                sum += octaves[j];
            }
            rest[i] = NOISE_BOUND * sum;
        }
        let roof = c.roof.unwrap_or(150.0);
        let depth = c.depth.unwrap_or(600.0);
        let fade = (depth / 3.0).min(c.fade.unwrap_or(150.0));
        let slope_c: f64 = octaves.iter().zip(freqs.iter()).map(|(w, f)| w * f).sum();
        Self {
            ch,
            tu,
            en,
            octaves,
            freqs,
            rest,
            nc: [
                GradientNoise3::new(seed + 301),
                GradientNoise3::new(seed + 311),
                GradientNoise3::new(seed + 321),
                GradientNoise3::new(seed + 331),
            ],
            na: GradientNoise3::new(seed + 302),
            nb: GradientNoise3::new(seed + 303),
            nwig: GradientNoise3::new(seed + 307),
            nw: GradientNoise3::new(seed + 306),
            ne: ValueNoise2::new(seed + 304),
            roof,
            depth,
            fade,
            k_lift: 1.2,
            slope_c,
            slope_t: 1.0 + 0.25 * 3.2,
            cache: RwLock::new(FxHashMap::default()),
        }
    }

    #[inline]
    fn sample_raw(&self, x: f64, y: f64, z: f64) -> [f64; 4] {
        let mut out = [0.0; 4];
        if let Some(ref ch) = self.ch {
            let mut v = 0.0;
            for i in 0..4 {
                let f = self.freqs[i];
                v += self.octaves[i] * self.nc[i].sample(x * ch.cx * f, y * ch.cy * f, z * ch.cx * f);
            }
            out[0] = v;
        }
        if let Some(ref tu) = self.tu {
            let wig = 0.25 * self.nwig.sample(x * tu.tx * 3.2, y * tu.ty * 3.2, z * tu.tx * 3.2);
            out[1] = self.na.sample(x * tu.tx, y * tu.ty, z * tu.tx) + wig;
            out[2] = self.nb.sample(x * tu.tx, y * tu.ty, z * tu.tx) - wig;
            out[3] = tu.width
                * (0.55
                    + 0.9
                        * (0.5
                            + 0.6 * self.nw.sample(x * tu.tx * 0.5, y * tu.ty * 0.5, z * tu.tx * 0.5))
                            .clamp(0.0, 1.0));
        }
        out
    }

    #[inline]
    fn corner(&self, i: i32, j: i32, k: i32) -> [f64; 4] {
        if let Some(&v) = self.cache.read().unwrap().get(&(i, j, k)) {
            return v;
        }
        let g = CAVE_STEP as f64;
        let v = self.sample_raw(i as f64 * g, j as f64 * g, k as f64 * g);
        let mut map = self.cache.write().unwrap();
        if map.len() > 65_536 {
            map.clear();
        }
        map.insert((i, j, k), v);
        v
    }

    fn load_cell(&self, i: i32, j: i32, k: i32, cell: &mut [f64; 108]) {
        for n in 0..27 {
            let v = self.corner(
                i - 1 + (n % 3) as i32,
                j - 1 + ((n / 3) % 3) as i32,
                k - 1 + (n / 9) as i32,
            );
            cell[n * 4..n * 4 + 4].copy_from_slice(&v);
        }
    }

    #[inline]
    fn weights(t: f64) -> [f64; 3] {
        [0.5 * (1.0 - t) * (1.0 - t), 0.5 + t * (1.0 - t), 0.5 * t * t]
    }

    fn blend_cell(cell: &[f64; 108], u: f64, v: f64, w: f64) -> [f64; 4] {
        let wx = Self::weights(u);
        let wy = Self::weights(v);
        let wz = Self::weights(w);
        let mut out = [0.0; 4];
        for n in 0..27 {
            let a = wx[n % 3] * wy[(n / 3) % 3] * wz[n / 9];
            let o = n * 4;
            out[0] += a * cell[o];
            out[1] += a * cell[o + 1];
            out[2] += a * cell[o + 2];
            out[3] += a * cell[o + 3];
        }
        out
    }

    fn block_fields(&self, scratch: &mut CaveBlockScratch) {
        let s8 = spline8_table();
        let mut pass_x = [0.0f64; 72];
        let mut pass_y = [0.0f64; 192];
        let start = if self.ch.is_some() { 0 } else { 1 };
        let end = if self.tu.is_some() { 4 } else { 1 };
        for o in start..end {
            for q in 0..9 {
                for u in 0..8 {
                    let c = q * 12 + o;
                    pass_x[q * 8 + u] = s8[u * 3] * scratch.cell[c]
                        + s8[u * 3 + 1] * scratch.cell[c + 4]
                        + s8[u * 3 + 2] * scratch.cell[c + 8];
                }
            }
            for c in 0..3 {
                for v in 0..8 {
                    let w0 = s8[v * 3];
                    let w1 = s8[v * 3 + 1];
                    let w2 = s8[v * 3 + 2];
                    let r = c * 24;
                    for u in 0..8 {
                        pass_y[c * 64 + v * 8 + u] =
                            w0 * pass_x[r + u] + w1 * pass_x[r + 8 + u] + w2 * pass_x[r + 16 + u];
                    }
                }
            }
            let mut f = o * 512;
            for w in 0..8 {
                let w0 = s8[w * 3];
                let w1 = s8[w * 3 + 1];
                let w2 = s8[w * 3 + 2];
                for q in 0..64 {
                    scratch.fields[f] =
                        w0 * pass_y[q] + w1 * pass_y[64 + q] + w2 * pass_y[128 + q];
                    f += 1;
                }
            }
        }
    }

    #[inline]
    fn at4(cell: &[f64; 108], v: usize, o: usize) -> f64 {
        let cw = cave_weights_table();
        let q = v * 27;
        let mut r = 0.0;
        for n in 0..27 {
            r += cw[q + n] * cell[n * 4 + o];
        }
        r
    }

    #[inline]
    fn in_quarter(&self, cell: &[f64; 108], v: usize, l: f64) -> bool {
        if let Some(ref ch) = self.ch {
            if Self::at4(cell, v, 0) - l > ch.threshold {
                return true;
            }
        }
        if self.tu.is_none() || l >= 1.0 {
            return false;
        }
        let wd = Self::at4(cell, v, 3) * (1.0 - l);
        let a = Self::at4(cell, v, 1);
        if a <= -wd || a >= wd {
            return false;
        }
        let b = Self::at4(cell, v, 2);
        b > -wd && b < wd
    }

    #[inline]
    fn in_block(&self, scratch: &CaveBlockScratch, v: usize, l: f64) -> bool {
        if let Some(ref ch) = self.ch {
            let d = scratch.fields[v] - l - ch.threshold;
            if d > FIELD_MARGIN {
                return true;
            }
            if d >= -FIELD_MARGIN {
                return self.in_quarter(&scratch.cell, v, l);
            }
        }
        if self.tu.is_none() || l >= 1.0 {
            return false;
        }
        let wd = scratch.fields[1536 + v] * (1.0 - l);
        let a = scratch.fields[512 + v];
        let b = scratch.fields[1024 + v];
        if (a.abs() - wd).abs() <= FIELD_MARGIN || (b.abs() - wd).abs() <= FIELD_MARGIN {
            return self.in_quarter(&scratch.cell, v, l);
        }
        a > -wd && a < wd && b > -wd && b < wd
    }

    fn in_cell(&self, cell: &[f64; 108], u: f64, v: f64, w: f64, l: f64) -> bool {
        let wx = Self::weights(u);
        let wy = Self::weights(v);
        let wz = Self::weights(w);
        let mut bw = [0.0f64; 27];
        for n in 0..27 {
            bw[n] = wx[n % 3] * wy[(n / 3) % 3] * wz[n / 9];
        }
        let field = |o: usize| -> f64 {
            let mut r = 0.0;
            for n in 0..27 {
                r += bw[n] * cell[n * 4 + o];
            }
            r
        };
        if let Some(ref ch) = self.ch {
            if field(0) - l > ch.threshold {
                return true;
            }
        }
        let Some(ref tu) = self.tu else {
            return false;
        };
        if l >= 1.0 {
            return false;
        }
        let a = field(1);
        if a.abs() >= tu.widest * (1.0 - l) {
            return false;
        }
        let b = field(2);
        if b.abs() >= tu.widest * (1.0 - l) {
            return false;
        }
        let wd = field(3) * (1.0 - l);
        a > -wd && a < wd && b > -wd && b < wd
    }

    pub fn test_point(&self, x: f64, y: f64, z: f64, l: f64) -> bool {
        if let Some(ref ch) = self.ch {
            let mut v = 0.0;
            for i in 0..4 {
                let f = self.freqs[i];
                v += self.octaves[i]
                    * self.nc[i].sample(x * ch.cx * f, y * ch.cy * f, z * ch.cx * f);
                if v - self.rest[i] - l > ch.threshold {
                    return true;
                }
                if v + self.rest[i] - l <= ch.threshold {
                    break;
                }
            }
        }
        let Some(ref tu) = self.tu else {
            return false;
        };
        if l >= 1.0 {
            return false;
        }
        let wig = 0.25 * self.nwig.sample(x * tu.tx * 3.2, y * tu.ty * 3.2, z * tu.tx * 3.2);
        let a = self.na.sample(x * tu.tx, y * tu.ty, z * tu.tx) + wig;
        if a.abs() >= tu.widest * (1.0 - l) {
            return false;
        }
        let b = self.nb.sample(x * tu.tx, y * tu.ty, z * tu.tx) - wig;
        if b.abs() >= tu.widest * (1.0 - l) {
            return false;
        }
        let wd = tu.width
            * (0.55
                + 0.9
                    * (0.5
                        + 0.6 * self.nw.sample(x * tu.tx * 0.5, y * tu.ty * 0.5, z * tu.tx * 0.5))
                        .clamp(0.0, 1.0))
            * (1.0 - l);
        a > -wd && a < wd && b > -wd && b < wd
    }

    pub fn test(&self, x: f64, y: f64, z: f64, l: f64) -> bool {
        let g = CAVE_STEP as f64;
        let fx = x / g;
        let fy = y / g;
        let fz = z / g;
        let i = fx.floor() as i32;
        let j = fy.floor() as i32;
        let k = fz.floor() as i32;
        let mut cell = [0.0; 108];
        self.load_cell(i, j, k, &mut cell);
        self.in_cell(&cell, fx - i as f64, fy - j as f64, fz - k as f64, l)
    }

    fn judge(&self, range: &[f64; 8], lo: f64, hi: f64) -> i32 {
        let mut some = false;
        if let Some(ref ch) = self.ch {
            if range[0] - hi > ch.threshold {
                return 1;
            }
            if range[1] - lo > ch.threshold {
                some = true;
            }
        }
        if self.tu.is_some() && lo < 1.0 {
            let an = range[2];
            let ax = range[3];
            let bn = range[4];
            let bx = range[5];
            let wn = range[6];
            let wx = range[7];
            let wmax = wx * (1.0 - lo);
            let wmin = wn * (1.0 - hi).max(0.0);
            if (-an).max(ax) < wmin && (-bn).max(bx) < wmin {
                return 1;
            }
            if an < wmax && ax > -wmax && bn < wmax && bx > -wmax {
                some = true;
            }
        }
        if some { -1 } else { 0 }
    }

    fn decide_loaded(&self, cell: &[f64; 108], lo: f64, hi: f64) -> i32 {
        let mut range = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for n in 0..27 {
            let o = n * 4;
            for c in 0..4 {
                let v = cell[o + c];
                if v < range[2 * c] {
                    range[2 * c] = v;
                }
                if v > range[2 * c + 1] {
                    range[2 * c + 1] = v;
                }
            }
        }
        self.judge(&range, lo, hi)
    }

    fn decide_cells(&self, i: i32, j: i32, k: i32, n: i32, lo: f64, hi: f64) -> i32 {
        let mut range = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for c in (k - 1)..=(k + n) {
            for b in (j - 1)..=(j + n) {
                for a in (i - 1)..=(i + n) {
                    let v = self.corner(a, b, c);
                    for q in 0..4 {
                        if v[q] < range[2 * q] {
                            range[2 * q] = v[q];
                        }
                        if v[q] > range[2 * q + 1] {
                            range[2 * q + 1] = v[q];
                        }
                    }
                }
            }
        }
        self.judge(&range, lo, hi)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bound(
        &self,
        x: f64,
        y: f64,
        z: f64,
        hx: f64,
        hy: f64,
        hz: f64,
        lo: f64,
        hi: f64,
    ) -> i32 {
        let g = CAVE_STEP as f64;
        let fx = x / g;
        let fy = y / g;
        let fz = z / g;
        let i = fx.floor() as i32;
        let j = fy.floor() as i32;
        let k = fz.floor() as i32;
        let mut cell = [0.0; 108];
        self.load_cell(i, j, k, &mut cell);
        let m = Self::blend_cell(&cell, fx - i as f64, fy - j as f64, fz - k as f64);
        let mut some = false;
        if let Some(ref ch) = self.ch {
            let d = GRADIENT_SLOPE * self.slope_c * ((hx + hz) * ch.cx + hy * ch.cy);
            if m[0] - d - hi > ch.threshold {
                return 1;
            }
            if m[0] + d - lo > ch.threshold {
                some = true;
            }
        }
        if let Some(ref tu) = self.tu {
            if lo < 1.0 {
                let d = GRADIENT_SLOPE * self.slope_t * ((hx + hz) * tu.tx + hy * tu.ty);
                let dw = tu.width * 0.54 * GRADIENT_SLOPE * 0.5 * ((hx + hz) * tu.tx + hy * tu.ty);
                let wc = m[3];
                let wmax = (wc + dw) * (1.0 - lo);
                let wmin = ((wc - dw) * (1.0 - hi)).max(0.0);
                let a = m[1].abs();
                let b = m[2].abs();
                if a + d < wmin && b + d < wmin {
                    return 1;
                }
                if a - d < wmax && b - d < wmax {
                    some = true;
                }
            }
        }
        if some { -1 } else { 0 }
    }

    #[inline]
    fn top(&self, t: f64) -> f64 {
        if t >= self.roof {
            0.0
        } else {
            let u = 1.0 - t / self.roof;
            u * u
        }
    }

    #[inline]
    fn bottom(&self, t: f64) -> f64 {
        if t <= self.depth - self.fade {
            0.0
        } else {
            let u = (t - self.depth + self.fade) / self.fade;
            u * u
        }
    }

    #[inline]
    pub fn lift(&self, t: f64, f: f64) -> f64 {
        self.k_lift * (f * self.top(t) + self.bottom(t))
    }

    #[inline]
    pub fn lift_low(&self, t0: f64, t1: f64, f0: f64) -> f64 {
        self.k_lift * (f0 * self.top(t1.min(self.depth)) + self.bottom(t0.max(0.0)))
    }

    #[inline]
    pub fn lift_high(&self, t0: f64, t1: f64, f1: f64) -> f64 {
        self.k_lift * (f1 * self.top(t0.max(0.0)) + self.bottom(t1.min(self.depth)))
    }

    #[inline]
    pub fn roof_at(&self, x: f64, z: f64) -> f64 {
        match &self.en {
            None => 1.0,
            Some(en) => {
                ((en.threshold - self.ne.sample(x / en.scale, z / en.scale)) / en.ramp)
                    .clamp(0.0, 1.0)
            }
        }
    }

    #[inline]
    pub fn closed_over(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
        match &self.en {
            None => true,
            Some(en) => {
                self.ne
                    .max_over(x0 / en.scale, z0 / en.scale, x1 / en.scale, z1 / en.scale)
                    <= en.threshold - en.ramp
            }
        }
    }
}

// ============================================================================
// Pyramid
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PyramidParams {
    pub x: f64,
    pub z: f64,
    pub base: f64,
    pub height: f64,
    #[serde(default)]
    pub top: Option<f64>,
    pub step: f64,
    pub y: f64,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub seed: Option<i32>,
}

#[inline]
fn structure_hash(x: i32, z: i32, seed: i32) -> f64 {
    let mut h = tp_math::js_lattice_mix2(x, z, seed);
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    ((h ^ ((h as u32) >> 16) as i32) as u32) as f64 / 4_294_967_296.0
}

#[inline]
pub fn pyramid_at(q: &PyramidParams, wx: f64, wz: f64) -> f64 {
    let d = (wx - q.x).abs().max((wz - q.z).abs());
    let half = q.base * 0.5;
    if d >= half {
        return f64::NEG_INFINITY;
    }
    let mut c = ((q.height * (1.0 - d / half)) / q.step).floor() as i32;
    if c > 0
        && structure_hash(
            (wx / 130.0).floor() as i32 + 7919 * c,
            (wz / 130.0).floor() as i32,
            q.seed.unwrap_or(0),
        ) < 0.12
    {
        c -= 1;
    }
    q.y + q.top.unwrap_or(q.height).min(c as f64 * q.step)
}

// ============================================================================
// TerrainParams & TerrainGenerator
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StratumSpec {
    #[serde(default)]
    pub up_to: Option<f64>,
    pub surface: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SteepSpec {
    #[serde(default)]
    pub slope: Option<f64>,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub snow: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerrainParams {
    #[serde(default)]
    pub seed: Option<i32>,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub under: Option<String>,
    #[serde(default)]
    pub surface_depth: Option<f64>,
    #[serde(default)]
    pub base: Option<f64>,
    #[serde(default)]
    pub amplitude: Option<f64>,
    #[serde(default)]
    pub wavelength: Option<f64>,
    #[serde(default)]
    pub direction: Option<f64>,
    #[serde(default)]
    pub warp: Option<f64>,
    #[serde(default)]
    pub roughness: Option<f64>,
    #[serde(default)]
    pub octaves: Option<usize>,
    #[serde(default)]
    pub mountains: Option<f64>,
    #[serde(default)]
    pub mountain_scale: Option<f64>,
    #[serde(default)]
    pub mountain_octaves: Option<usize>,
    #[serde(default)]
    pub lee: Option<f64>,
    #[serde(default)]
    pub phase: Option<f64>,
    #[serde(default)]
    pub ripples: Option<f64>,
    #[serde(default)]
    pub ripple_length: Option<f64>,
    #[serde(default)]
    pub undulation: Option<f64>,
    #[serde(default)]
    pub undulation_scale: Option<f64>,
    #[serde(default)]
    pub mounds: Option<f64>,
    #[serde(default)]
    pub mound_scale: Option<f64>,
    #[serde(default)]
    pub strata: Option<Vec<StratumSpec>>,
    #[serde(default)]
    pub rules: Option<Vec<SurfaceRuleSpec>>,
    #[serde(default)]
    pub zones: Option<Vec<ZoneSpec>>,
    #[serde(default)]
    pub heightmap: Option<HeightmapSpec>,
    #[serde(default)]
    pub curves: Option<Vec<CurveSpec>>,
    #[serde(default)]
    pub overhangs: Option<OverhangSpec>,
    /// The relief's fissures, ledges and overhangs in volume (`crate::displacement`): a recipe, or a list of them, each with its zone.
    #[serde(default)]
    pub displacement: Option<DisplacementSpecs>,
    #[serde(default)]
    pub inclusions: Option<Vec<InclusionSpec>>,
    #[serde(default)]
    pub steep: Option<SteepSpec>,
    #[serde(default)]
    pub soil: Option<String>,
    #[serde(default)]
    pub soil_depth: Option<f64>,
    #[serde(default)]
    pub caves: Option<CaveParams>,
    #[serde(default)]
    pub pyramid: Option<PyramidParams>,
    #[serde(default)]
    pub rivers: Option<Vec<RiverParams>>,
}

impl TerrainParams {
    pub fn apply_resolved_grids(&mut self, grids: &ResolvedGrids) {
        if let Some(ref mut hm) = self.heightmap {
            hm.given.clone_from(&grids.given);
            if hm.heights.is_none() && hm.raw_f32.is_none() && hm.given.is_none() {
                if let Some(ref raw) = grids.heightmap {
                    hm.raw_f32 = Some(Arc::clone(raw));
                }
            }
        }
        if let Some(ref mut zones) = self.zones {
            for z in zones {
                if let Some(ref mut g) = z.grid {
                    if g.values.is_none() && g.raw_bytes.is_none() {
                        if let Some(ref raw) = grids.zone_grids.get(&z.id) {
                            g.raw_bytes = Some(Arc::clone(raw));
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CompiledStratum {
    up_to: f64,
    surface: u8,
}

#[derive(Debug, Clone, Copy)]
struct CompiledSteep {
    slope: f64,
    surface: u8,
    snow: f64,
}

/// The noise of the relief's `roughness`, over a map that takes its place.
#[inline]
fn fine_noise(noise: &ValueNoise2, octaves: usize, rough: f64, wx: f64, wz: f64) -> f64 {
    if rough == 0.0 {
        return 0.0;
    }
    let (mut fbm, mut scale, mut weight) = (0.0, 1.0 / 48.0, 0.5);
    for _ in 0..octaves {
        fbm += noise.sample(wx * scale, wz * scale) * weight;
        scale *= 2.0;
        weight *= 0.5;
    }
    rough * fbm
}

/// Shared immutable relief state across vertical `with_offset` slices of one terrain block.
struct TerrainShared {
    nx: usize,
    nz: usize,
    w: usize,
    ox: i32,
    oz: i32,
    s: i32,
    tree: bool,
    surface: u8,
    under: u8,
    soil: u8,
    surface_depth: f64,
    soil_depth: f64,
    soil_most: f64,
    // Relief parameters for exact point evaluation (heightAt / surfaceAt / surfaceWeights)
    noise: ValueNoise2,
    ridges: ValueNoise2,
    bends: ValueNoise2,
    swells: Option<ValueNoise2>,
    drifts: Option<ValueNoise2>,
    base: f64,
    amplitude: f64,
    wavelength: f64,
    cos: f64,
    sin: f64,
    warp: f64,
    roughness: f64,
    octaves: usize,
    mountains: f64,
    mountain_scale: f64,
    mountain_octaves: usize,
    lee: f64,
    phase: f64,
    ripples: f64,
    ripple_length: f64,
    undulation: f64,
    undulation_scale: f64,
    mounds: f64,
    mound_scale: f64,
    // Compiled sub-features
    strata: Vec<CompiledStratum>,
    steep: Option<CompiledSteep>,
    zones: Arc<ZoneMaps>,
    rules: Vec<SurfaceRule>,
    gives: Vec<u8>,
    later: Vec<u8>,
    cell_rules: Vec<SurfaceRule>,
    cell_bit: Vec<u8>,
    has_under_rules: bool,
    sloped: bool,
    layered: bool,
    varied: bool,
    overhangs: Option<Overhangs>,
    over_here: bool,
    over_some: bool,
    over_w: Vec<u8>,
    displacement: Option<Displacements>,
    /// Its surface over this block's columns and their border, or none where it moves none of them.
    displaced: Option<DisplacedColumns>,
    height_tiles: Option<Arc<HeightTiles>>,
    inclusions: Option<Inclusions>,
    inc_here: bool,
    pyramid: Option<(PyramidParams, u8)>,
    rivers: Arc<RiverSet>,
    beds: Vec<f64>,
    grid: Option<Arc<HeightGrid>>,
    /// The finest level's zones and grid, where a given relief is read more coarsely: what the next reliefs take (`parts`).
    finest: Option<(Arc<ZoneMaps>, Arc<HeightGrid>)>,
    replaced: bool,
    curves: Vec<ReliefCurve>,
    cave: Option<Arc<CaveField>>,
    caving: bool,
    closed_skip: bool,
    lying: Option<Arc<SharedSnow>>,
    // Sampled grids
    heights: Vec<f32>,
    raws: Option<Vec<f32>>,
    built: Option<Vec<u8>>,
    built_here: bool,
    tops: Vec<u8>,
    soils: Option<Vec<u8>>,
    depths: Option<Vec<f64>>,
    unders: Option<Vec<u8>>,
    cell_masks: Option<Vec<u8>>,
    fracs: Vec<f32>,
    snow_shares_fast: OnceLock<(u64, Vec<f32>)>,
    snow_shares_slow: Mutex<Option<(u64, Arc<Vec<f32>>)>>,
    lowest: f64,
    highest: f64,
    solid_under: Option<(i32, u8)>,
}

impl TerrainShared {
    /// The zones the inclusions are told by: the finest, at every scale, as what they are does not change with it.
    fn inclusion_zones(&self) -> &ZoneMaps {
        self.finest.as_ref().map_or(&self.zones, |f| &f.0)
    }

    #[inline]
    fn base_at(&self, wx: f64, wz: f64) -> f64 {
        if self.replaced {
            let grid = self.grid.as_ref().unwrap();
            return grid_at(grid, wx, wz) + fine_noise(&self.noise, self.octaves, grid.rough, wx, wz);
        }
        let mut fbm = 0.0;
        let mut scale = 1.0 / 48.0;
        let mut weight = 0.5;
        for _ in 0..self.octaves {
            fbm += self.noise.sample(wx * scale, wz * scale) * weight;
            scale *= 2.0;
            weight *= 0.5;
        }
        let u = wx * self.cos + wz * self.sin;
        let dune = if self.lee != 0.0 {
            let f = 1.0 / self.wavelength;
            let bend = self.bends.sample(wx * f, wz * f)
                + 0.5 * self.bends.sample(wx * f * 2.3, wz * f * 2.3);
            let mut t = (u / self.wavelength + bend * self.warp * 0.25 + self.phase) % 1.0;
            if t < 0.0 {
                t += 1.0;
            }
            if t < 1.0 - self.lee {
                let s = t / (1.0 - self.lee);
                s * s * (3.0 - 2.0 * s)
            } else {
                1.0 - (t - (1.0 - self.lee)) / self.lee
            }
        } else {
            let d = 0.5 + 0.5 * js_sin((u / self.wavelength) * PI * 2.0 + fbm * self.warp * PI);
            d * d
        };
        let mut h = self.base + self.amplitude * dune + self.roughness * fbm;
        if let Some(swells) = self.swells {
            if self.undulation != 0.0 {
                let f = 1.0 / self.undulation_scale;
                let warped =
                    swells.sample(wx * f * 0.5, wz * f * 0.5) * self.undulation_scale * 0.8;
                let qx = wx + warped;
                let qz = wz - warped;
                h += self.undulation
                    * (swells.sample(qx * f, qz * f) * 0.57
                        + swells.sample(qx * f * 2.1, qz * f * 2.1) * 0.29
                        + swells.sample(qx * f * 4.3, qz * f * 4.3) * 0.14);
            }
            if self.mounds != 0.0 {
                let n = swells.sample(wx / self.mound_scale + 37.0, wz / self.mound_scale + 11.0);
                let up = ((n - 0.6) / 0.25).clamp(0.0, 1.0);
                let down = ((0.4 - n) / 0.25).clamp(0.0, 1.0);
                h += self.mounds * (up * up * (3.0 - 2.0 * up) - down * down * (3.0 - 2.0 * down) * 0.6);
            }
        }
        if self.ripples != 0.0 {
            h += self.ripples * (0.5 + 0.5 * js_sin((u / self.ripple_length) * PI * 2.0 + fbm * 9.0));
        }
        if self.mountains != 0.0 {
            let mut r = 0.0;
            let mut f = 1.0 / self.mountain_scale;
            let mut w = 0.6;
            for _ in 0..self.mountain_octaves {
                let ridge = 1.0 - (2.0 * self.ridges.sample(wx * f, wz * f) - 1.0).abs();
                r += ridge * ridge * w;
                f *= 2.1;
                w *= 0.45;
            }
            h += self.mountains * r * r;
        }
        if let Some(ref grid) = self.grid {
            h += grid_at(grid, wx, wz);
        }
        h
    }

    #[inline]
    fn finish_relief(&self, mut h: f64, wx: f64, wz: f64) -> f64 {
        if !self.curves.is_empty() {
            h = curves_at(&self.curves, &self.zones, h, wx, wz);
        }
        if !self.rivers.is_empty() {
            h = self.rivers.relief(h, wx, wz);
        }
        h
    }

    #[inline]
    fn relief_at(&self, wx: f64, wz: f64) -> f64 {
        self.finish_relief(self.base_at(wx, wz), wx, wz)
    }

    #[inline]
    fn raw_height_at(&self, wx: f64, wz: f64) -> f64 {
        let r = self.relief_at(wx, wz);
        if let Some((ref pyr, _)) = self.pyramid {
            r.max(pyramid_at(pyr, wx, wz))
        } else {
            r
        }
    }

    fn eval_layer_rules(
        &self,
        h: f64,
        slope: f64,
        wx: f64,
        wz: f64,
    ) -> (u8, u8, f64, u8, u8) {
        let (mut r_top, mut r_soil, mut r_depth, mut r_under, mut r_cells) = (0u8, 0u8, 0.0, 0u8, 0u8);
        let mut want = 7u8;
        for j in 0..self.rules.len() {
            if want & self.later[j] == 0 {
                break;
            }
            let g = self.gives[j] & want;
            let r = &self.rules[j];
            if self.cell_bit[j] != 0 {
                if g != 0 && surface_rule_holds(r, h, slope, wx, wz, &self.zones, false) {
                    r_cells |= self.cell_bit[j];
                }
                continue;
            }
            if g == 0 || !surface_rule_holds(r, h, slope, wx, wz, &self.zones, true) {
                continue;
            }
            if g & 1 != 0 {
                r_top = r.m;
            }
            if g & 2 != 0 {
                r_soil = r.soil;
                r_depth = r.soil_depth;
            }
            if g & 4 != 0 {
                r_under = r.under;
            }
            want &= !g;
        }
        (r_top, r_soil, r_depth, r_under, r_cells)
    }

    fn eval_surface_rule(
        &self,
        h: f64,
        slope: f64,
        wx: f64,
        wz: f64,
        beds: &[f64],
        is_built: bool,
    ) -> (u8, u8, f64, u8, u8) {
        let mut m = self.surface;
        let (r_top, r_soil, r_depth, r_under, r_cells) = if !self.rules.is_empty() {
            self.eval_layer_rules(h, slope, wx, wz)
        } else {
            (0, 0, 0.0, 0, 0)
        };
        if r_top != 0 {
            m = r_top;
        } else {
            for l in &self.strata {
                if h < l.up_to {
                    m = l.surface;
                    break;
                }
            }
            if let Some(st) = self.steep {
                if slope > st.slope {
                    m = st.surface;
                }
            }
        }
        if !beds.is_empty() {
            let bm = river_matter(beds, wx, wz, 0.0);
            if bm != 0 {
                m = bm;
            }
        }
        if is_built {
            if let Some((_, pm)) = self.pyramid {
                m = pm;
            }
        }
        (m, r_soil, r_depth, r_under, r_cells)
    }

    #[inline]
    fn snow_share(&self, x: i32, z: i32) -> f64 {
        let sf = self.s as f64;
        0.55 + 0.9
            * self
                .drifts
                .unwrap()
                .sample(
                    (self.ox as f64 + (x as f64 + 0.5) * sf - 0.5) / 600.0,
                    (self.oz as f64 + (z as f64 + 0.5) * sf - 0.5) / 600.0,
                )
    }

    fn compute_snow_shares(&self, floor: f64) -> Vec<f32> {
        let mut shares = vec![0.0f32; self.nx * self.nz];
        let half = (self.s - 1) >> 1;
        let sf = self.s as f64;
        for z in 0..self.nz {
            for x in 0..self.nx {
                let i = x + 1 + self.w * (z + 1);
                let h = self.heights[i] as f64;
                let slope = if self.steep.is_some() {
                    let hx = (self.heights[i + 1] as f64 - self.heights[i - 1] as f64).abs();
                    let hz =
                        (self.heights[i + self.w] as f64 - self.heights[i - self.w] as f64).abs();
                    hx.max(hz) * 0.5
                } else {
                    0.0
                };
                let holed = {
                    let mut is_hole = false;
                    if self.over_here && self.over_w[i] > 0 {
                        let top = h.ceil() as i32 - 1;
                        if overhang_carves(
                            self.overhangs.as_ref().unwrap(),
                            self.over_w[i],
                            0,
                            self.s,
                            self.ox + x as i32 * self.s + half,
                            top * self.s + half,
                            self.oz + z as i32 * self.s + half,
                        ) {
                            is_hole = true;
                        }
                    }
                    if !is_hole && self.caving {
                        if let Some(ref cv) = self.cave {
                            let f = self.fracs[x + self.nx * z] as f64;
                            let top = h.ceil() as i32 - 1;
                            let t = (h - top as f64) * sf;
                            if t > 0.0
                                && t <= cv.depth
                                && !(self.closed_skip && f >= 1.0)
                            {
                                is_hole = cv.test_point(
                                    self.ox as f64 + (x as f64 + 0.5) * sf - 0.5,
                                    (top as f64 + 0.5) * sf - 0.5,
                                    self.oz as f64 + (z as f64 + 0.5) * sf - 0.5,
                                    cv.lift(t, f),
                                );
                            }
                        }
                    }
                    is_hole
                };
                let steep_drop = self.steep.is_some_and(|st| slope > st.snow);
                shares[x + self.nx * z] = if steep_drop || h * sf < floor || holed {
                    0.0
                } else {
                    self.snow_share(x as i32, z as i32) as f32
                };
            }
        }
        shares
    }

    #[inline]
    fn snow_share_at(&self, c: usize, floor: f64, floor_bits: u64) -> f64 {
        if let Some((fb, shares)) = self.snow_shares_fast.get() {
            if *fb == floor_bits {
                return shares[c] as f64;
            }
        } else {
            let shares = self.compute_snow_shares(floor);
            let (fb, shares) = self.snow_shares_fast.get_or_init(|| (floor_bits, shares));
            if *fb == floor_bits {
                return shares[c] as f64;
            }
        }
        let mut guard = self.snow_shares_slow.lock().unwrap();
        if guard.as_ref().is_none_or(|(fb, _)| *fb != floor_bits) {
            *guard = Some((floor_bits, Arc::new(self.compute_snow_shares(floor))));
        }
        guard.as_ref().unwrap().1[c] as f64
    }

    #[inline]
    fn snow_cells(&self, c: usize) -> f64 {
        let Some(ref lying) = self.lying else {
            return 0.0;
        };
        let depth = lying.depth();
        if depth <= 0.0 {
            return 0.0;
        }
        let share = self.snow_share_at(c, lying.floor(), lying.floor_bits());
        (depth * share) / self.s as f64
    }

    #[inline]
    fn snow_top(&self) -> f64 {
        match self.lying.as_ref() {
            Some(lying) => {
                let depth = lying.depth();
                if depth > 0.0 {
                    (depth * 1.45) / self.s as f64 + 1.0
                } else {
                    0.0
                }
            }
            None => 0.0,
        }
    }

    #[inline]
    fn built_at_col(&self, k: usize) -> bool {
        if let Some(ref b) = self.built {
            b[(k % self.nx) + 1 + self.w * ((k / self.nx) + 1)] == 1
        } else {
            false
        }
    }

    fn cell_run(&self, k: usize, ay: i32) -> (u8, i32) {
        let mask = self.cell_masks.as_ref().map_or(0, |m| m[k]);
        let sf = self.s as f64;
        let mut d_min = f64::INFINITY;
        if mask != 0 {
            let wx = self.ox as f64 + ((k % self.nx) as f64 + 0.5) * sf - 0.5;
            let wz = self.oz as f64 + ((k / self.nx) as f64 + 0.5) * sf - 0.5;
            let a = (ay as f64 + 0.5) * sf;
            for (b, r) in self.cell_rules.iter().enumerate() {
                if mask & (1u8 << b) == 0 {
                    continue;
                }
                let o = altitude_shift(r, wx, wz);
                let mut al = a + o;
                let mut lo = r.above;
                let mut hi = r.below;
                if r.flags & 256 != 0 {
                    let q = (al / r.period).floor();
                    al -= r.period * q;
                    if r.flags & 512 != 0 {
                        let band = band_of(r, q as i32, wx, wz);
                        lo = band[0];
                        hi = band[1];
                    }
                }
                let mut d = if r.flags & 1 != 0 && al < lo {
                    lo - al
                } else if r.flags & 2 != 0 && al < hi {
                    hi - al
                } else {
                    f64::INFINITY
                };
                if r.flags & 256 != 0 {
                    d = d.min(r.period - al);
                }
                if d < d_min {
                    d_min = d;
                }
                if r.flags & 1 != 0 && !(al >= lo) {
                    continue;
                }
                if r.flags & 2 != 0 && !(al < hi) {
                    continue;
                }
                let run = ((d_min / sf).ceil() as i32 - 1).max(1);
                return (r.under, run);
            }
        }
        let run = if d_min.is_finite() {
            ((d_min / sf).ceil() as i32 - 1).max(1)
        } else {
            i32::MAX / 2
        };
        let u = self.unders.as_ref().map_or(self.under, |v| v[k]);
        (u, run)
    }

    /// The tops of the columns whose ground alone is cut: a slab two voxels over the ground or more is bare rock, its sides with it; one cut
    /// below the surface's layer, `depth` voxels deep, shows what lies there. Told by the cut itself, whole slabs at a time: cell by cell, the
    /// steps of the slab against those of the ground drew stripes over it.
    fn bare_slabs(&mut self, depth: f64) {
        let Some(displaced) = self.displaced.take_if(|m| m.cracked()) else { return };
        for c in 0..self.nx * self.nz {
            let k = (c % self.nx) + 1 + self.w * ((c / self.nx) + 1);
            let Some(cut) = displaced.level(k).map(|v| v as f64 / 16.0).filter(|&v| v < -2.0 || v > depth - 1.0) else { continue };
            let soil = self.soils.as_ref().map_or(0, |v| v[c]);
            self.tops[c] = if cut > 0.0 && soil != 0 && cut / (self.s as f64) < self.depths.as_ref().unwrap()[c] {
                soil
            } else {
                self.under_at(c, (self.heights[k] as f64).floor() as i32)
            };
        }
        self.displaced = Some(displaced);
    }

    /// [`ADDED_SURFACE`] in cells of this level.
    #[inline]
    fn added_surface(&self) -> f64 {
        ADDED_SURFACE / self.s as f64
    }

    /// The matter of cell `y` (`ay` from the terrain's origin) the displacement adds over the relief of column `k`, `h` high: its surface for
    /// [`ADDED_SURFACE`] voxels, then the rock under its layers, or where the ground alone is cut what its slab is made of.
    #[inline]
    fn added_at(&self, k: usize, y: i32, h: f64, ay: i32) -> u8 {
        if (y as f64) < h + self.added_surface() || self.displaced.as_ref().is_some_and(|m| m.level((k % self.nx) + 1 + self.w * ((k / self.nx) + 1)).is_some()) {
            return self.tops[k];
        }
        self.under_at(k, ay)
    }

    /// The rock of column `k` at a cell.
    #[inline]
    fn under_at(&self, k: usize, ay: i32) -> u8 {
        if self.cell_masks.is_some() {
            self.cell_run(k, ay).0
        } else {
            self.unders.as_ref().map_or(self.under, |u| u[k])
        }
    }

    /// The displaced surface of column `k` of the block, where the displacement reaches it.
    #[inline]
    fn edges(&self, k: usize) -> Option<&[i32]> {
        self.displaced.as_ref()?.edges((k % self.nx) + 1 + self.w * ((k / self.nx) + 1))
    }

    #[inline]
    fn matter_at(&self, k: usize, y: i32, h: f64, ay: i32) -> u8 {
        if self.built_here && self.built_at_col(k) {
            return self.pyramid.as_ref().unwrap().1;
        }
        let yf = y as f64;
        if yf >= h - self.surface_depth {
            self.tops[k]
        } else if self.layered {
            let sc = self.soils.as_ref().unwrap()[k];
            if sc != 0 && yf >= h - self.depths.as_ref().unwrap()[k] {
                sc
            } else if self.cell_masks.is_some() {
                self.cell_run(k, ay).0
            } else {
                self.unders.as_ref().unwrap()[k]
            }
        } else if yf >= h - self.soil_depth && self.tops[k] == self.surface {
            self.soil
        } else {
            self.under
        }
    }
}

/// A voxel column where the relief is displaced ([`TerrainGenerator::displaced_column`]).
#[derive(Clone, Copy, Debug)]
pub struct DisplacedColumn {
    at: [i32; 2],
    weights: crate::displacement::Weights,
    /// All matter a voxel under this, and none over `top`: the bounds of what it may be drawn from.
    lo: f64,
    top: f64,
}

impl DisplacedColumn {
    /// What its bounds tell of a voxel, as [`TerrainGenerator::displaced_probe`] does: the same for a thousand steps of a ray.
    pub fn told(&self, wy: f64) -> Option<(bool, f64)> {
        if wy > self.top {
            return Some((false, self.top));
        }
        (wy < self.lo - 1.0).then(|| (true, wy - 1.0))
    }
}

/// The relief as its displacement reads it: around a block of columns from its tiles, its heights kept by place (many cells are
/// drawn to one column); alone for a query.
struct DisplacedRelief<'a> {
    shared: &'a TerrainShared,
    field: Option<HeightField>,
    heights: RefCell<Vec<(i64, f64)>>,
}

/// How far over the relief what the displacement adds is still its surface (voxels): a column it lifts by one on gentle ground drew a line of
/// the rock under it, each step of a beach a stripe.
const ADDED_SURFACE: f64 = 2.0;

/// What has no height kept.
const NO_HEIGHT: i64 = i64::MIN;

impl<'a> DisplacedRelief<'a> {
    fn alone(shared: &'a TerrainShared) -> Self {
        Self { shared, field: None, heights: RefCell::new(vec![(NO_HEIGHT, 0.0); 16]) }
    }

    fn around(shared: &'a TerrainShared, rules: &Displacements, tiles: &HeightTiles, block: &DisplacedBlock<'_>) -> Self {
        let &DisplacedBlock { w, d, s, x0, z0, .. } = block;
        let g = 4 * s;
        let side = TILE * g;
        let (ex, ez) = ((x0 + w as i32) * s, (z0 + d as i32) * s);
        let reach = rules.reach_over((x0 * s) as f64, ex as f64, (z0 * s) as f64, ez as f64).unwrap_or(0) + 2 * s + 2;
        let t0 = [(x0 * s - reach).div_euclid(side), (z0 * s - reach).div_euclid(side)];
        let n = [(ex + reach).div_euclid(side) - t0[0] + 1, (ez + reach).div_euclid(side) - t0[1] + 1];
        let mut relief = Self { shared, field: None, heights: RefCell::new(vec![(NO_HEIGHT, 0.0); 1 << 12]) };
        let fine = relief.fine(g as f64);
        let mut kept = tiles.lock().unwrap();
        let kept = &mut kept.0;
        if kept.len() > 2048 {
            kept.clear();
        }
        let coarse = shared.grid.as_ref().is_some_and(|m| g > m.step);
        let tiles = (0..n[0] * n[1])
            .map(|k| {
                let (tx, tz) = (t0[0] + k % n[0], t0[1] + k / n[0]);
                Arc::clone(kept.entry((g, tx, tz)).or_insert_with(|| {
                    Arc::new(HeightTile::read(tx, tz, g, fine, |x, z| shared.relief_at(x, z).max(0.0), |x, z| {
                        // (cells larger than the map's: what its own nodes say)
                        coarse.then(|| relief.bounds(x, x + g as f64, z, z + g as f64))
                    }))
                }))
            })
            .collect();
        relief.field = Some(HeightField { g, t0, n, tiles });
        relief
    }

    /// How far the relief's finest waves may take it from the plane of a cell of `g` voxels, beyond what its nodes' bends tell.
    fn fine(&self, g: f64) -> f64 {
        let sh = self.shared;
        let part = |length: f64| (1.5 * (g / length) * (g / length)).min(1.0);
        let mut e = 0.0;
        let rough = if sh.replaced { sh.grid.as_ref().map_or(0.0, |g| g.rough) } else { sh.roughness.abs() };
        for o in 0..sh.octaves {
            let k = (1u64 << o.min(40)) as f64;
            e += rough * 0.5 / k * part(48.0 / k);
        }
        if sh.replaced {
            return e * self.steepest();
        }
        if sh.ripples != 0.0 {
            e += sh.ripples.abs() * part(sh.ripple_length);
        }
        if sh.undulation != 0.0 {
            e += sh.undulation.abs() * (0.14 * part(sh.undulation_scale / 4.3) + 0.29 * part(sh.undulation_scale / 2.1) + 0.57 * part(sh.undulation_scale));
        }
        if sh.mounds != 0.0 {
            e += sh.mounds.abs() * part(0.25 * sh.mound_scale);
        }
        if sh.mountains != 0.0 {
            let (mut f, mut w) = (1.0 / sh.mountain_scale, 0.6);
            for _ in 0..sh.mountain_octaves {
                e += 2.2 * sh.mountains.abs() * w * part(1.0 / f);
                f *= 2.1;
                w *= 0.45;
            }
        }
        e * self.steepest()
    }

    /// How much the relief's curves may stretch what goes through them.
    fn steepest(&self) -> f64 {
        self.shared.curves.iter().fold(1.0f64, |m, c| {
            m * (1..c.xs.len()).fold(1.0f64, |m, i| m.max(((c.ys[i] - c.ys[i - 1]) / (c.xs[i] - c.xs[i - 1])) as f64))
        })
    }

    /// Bounds over a box by its samples (9 by 9) and what the relief may do between them.
    fn sampled(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 2] {
        const N: usize = 9;
        let sh = self.shared;
        let mut v = [[0.0f64; N]; N];
        let (mut lo, mut hi, mut step) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
        let at = |a: f64, b: f64, k: usize| a + (b - a) * k as f64 / (N - 1) as f64;
        for j in 0..N {
            for i in 0..N {
                let h = sh.relief_at(at(x0, x1, i), at(z0, z1, j));
                v[j][i] = h;
                lo = lo.min(h);
                hi = hi.max(h);
                if i > 0 {
                    step = step.max((h - v[j][i - 1]).abs());
                }
                if j > 0 {
                    step = step.max((h - v[j - 1][i]).abs());
                }
            }
        }
        let pad = step + self.fine((x1 - x0).max(z1 - z0) / (N - 1) as f64) + 1.0;
        [lo - pad, hi + pad]
    }

    /// Bounds over a box of voxel columns, from the map's own when it gives the relief alone; of a given relief, for every finer level too.
    fn bounds(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 2] {
        self.bounds_by(grid_range, x0, x1, z0, z1)
    }

    fn bounds_by(&self, range: fn(&HeightGrid, f64, f64, f64, f64) -> [f64; 3], x0: f64, x1: f64, z0: f64, z1: f64) -> [f64; 2] {
        let sh = self.shared;
        let [mut lo, mut hi] = match &sh.grid {
            Some(grid) if sh.replaced => {
                let g = range(grid, x0, x1, z0, z1);
                if sh.curves.is_empty() { [g[0], g[1]] } else { curves_bound(&sh.curves, &sh.zones, g[0], g[1], x0, x1, z0, z1) }
            }
            _ => return self.sampled(x0, x1, z0, z1).map(|v| v.max(0.0)),
        };
        if !sh.rivers.is_empty() {
            let top = hi;
            lo = lo.min(river_low(&sh.rivers.segs, x0, z0, x1, z1, top));
            hi = hi.max(river_high(&sh.rivers.segs, x0, z0, x1, z1, top));
        }
        [lo.max(0.0), hi.max(0.0)]
    }
}

impl ReliefSource for DisplacedRelief<'_> {
    fn height(&self, x: i32, z: i32) -> f64 {
        let key = ((x as i64) << 32) ^ (z as i64 & 0xffff_ffff);
        let mut kept = self.heights.borrow_mut();
        let slot = ((x as u32).wrapping_mul(0x9e37_79b1) ^ (z as u32).wrapping_mul(0x85eb_ca77)) as usize >> 12 & (kept.len() - 1);
        if kept[slot].0 != key {
            kept[slot] = (key, self.shared.relief_at(x as f64 / 16.0, z as f64 / 16.0).max(0.0));
        }
        kept[slot].1
    }

    #[inline]
    fn under(&self, x: i32, y: f64, z: i32) -> bool {
        if let Some((h, off)) = self.field.as_ref().and_then(|f| f.near(x, z)) {
            if y < h - off {
                return true;
            }
            if y >= h + off {
                return false;
            }
        }
        y < self.height(x, z)
    }

    fn span(&self, x: [i64; 2], z: [i64; 2]) -> [f64; 2] {
        // (of what is read here alone: a column searched, its cells filled, by the heights it has at this level)
        self.field.as_ref().and_then(|f| f.span(x, z)).unwrap_or_else(|| self.bounds_by(grid_range_here, x[0] as f64, x[1] as f64, z[0] as f64, z[1] as f64))
    }
}

/// The bricks of a tile of 16 by 16 columns that the displacement changed, up from its first.
#[derive(Clone)]
struct MovedRows {
    /// The cells where the relief may be changed (lowest, highest), from the generator's base.
    span: [i32; 2],
    /// The first brick (its height in bricks), and whether each is all matter (1), all empty (0) or either (-1).
    first: i32,
    rows: Vec<i8>,
}

impl MovedRows {
    /// Those of a tile's columns: the edges of each (none: the relief's own) and the relief's top there, from the terrain's; `oy`: the
    /// generator's base. None when no column is displaced.
    fn of<'a>(columns: impl Iterator<Item = (Option<&'a [i32]>, i32)> + Clone, oy: i32) -> Option<Self> {
        let mut span = [i32::MAX, i32::MIN];
        for (e, top) in columns.clone() {
            if let Some(e) = e {
                span = [span[0].min(e[0].min(top) - oy), span[1].max(e[e.len() - 1].max(top) - oy)];
            }
        }
        if span[0] > span[1] {
            return None;
        }
        let first = span[0] >> 4;
        let n = ((span[1] >> 4) - first + 1) as usize;
        // (how many columns are all matter over each brick, how many all empty: what changes from a brick to the next)
        let (mut full, mut none) = (vec![0i32; n + 1], vec![0i32; n + 1]);
        let mut all = 0;
        for (e, top) in columns {
            all += 1;
            let own = [top];
            let mut from = i32::MIN;
            for (k, &end) in e.unwrap_or(&own).iter().chain([&i32::MAX]).enumerate() {
                // (a run of matter, then one of air...: the whole bricks in it)
                let a = if from == i32::MIN { 0 } else { (((from - oy + 15) >> 4) - first).clamp(0, n as i32) };
                let b = if end == i32::MAX { n as i32 } else { (((end - oy) >> 4) - first).clamp(0, n as i32) };
                if b > a {
                    let of = if k & 1 == 0 { &mut full } else { &mut none };
                    of[a as usize] += 1;
                    of[b as usize] -= 1;
                }
                from = end;
            }
        }
        let (mut f, mut e) = (0, 0);
        let rows = (0..n)
            .map(|k| {
                (f, e) = (f + full[k], e + none[k]);
                if f == all { 1 } else if e == all { 0 } else { -1 }
            })
            .collect();
        Some(Self { span, first, rows })
    }
}

/// Compiled thread-safe (`Send + Sync`) terrain generator for columns and brick-tree nodes.
#[derive(Clone)]
pub struct TerrainGenerator {
    shared: Arc<TerrainShared>,
    pub y_base: i32,
    pub height: i32,
    bx: usize,
    column: Vec<f32>,
    low: Vec<f32>,
    high: Vec<f32>,
    plain: Vec<u8>,
    top_b: Option<Vec<i16>>,
    soil_b: Option<Vec<i16>>,
    under_b: Option<Vec<i16>>,
    bot_lo: Option<Vec<f64>>,
    bot_hi: Option<Vec<f64>>,
    built_b: Vec<u8>,
    over_lo_b: Option<Vec<f64>>,
    over_hi_b: Option<Vec<f64>>,
    /// Per 16 by 16 tile, where the displacement changed the relief, none when it did not.
    moved_b: Option<Vec<Option<MovedRows>>>,
    rel: Vec<f32>,
}

impl TerrainGenerator {
    pub fn new(
        p: &TerrainParams,
        dims: [i32; 3],
        ctx: &GeneratorContext<'_>,
    ) -> Result<Self, SceneError> {
        let nx = dims[0].max(1) as usize;
        let ny = dims[1].max(1);
        let nz = dims[2].max(1) as usize;
        let s = ctx.scale.max(1);
        let sf = s as f64;
        let surface = ctx.resolve_material(p.surface.as_deref().unwrap_or("sand"))?;
        let under = ctx.resolve_material(
            p.under
                .as_deref()
                .or(p.surface.as_deref())
                .unwrap_or("sand"),
        )?;
        let surface_depth = 1.0f64.max(p.surface_depth.unwrap_or(6.0) / sf);
        let seed = p.seed.unwrap_or(ctx.seed);
        let noise = ValueNoise2::new(seed);
        let ridges = ValueNoise2::new(seed + 101);
        let bends = ValueNoise2::new(seed + 202);
        let undulation = p.undulation.unwrap_or(0.0);
        let mounds = p.mounds.unwrap_or(0.0);
        let swells = if undulation != 0.0 || mounds != 0.0 {
            Some(ValueNoise2::new(seed + 303))
        } else {
            None
        };
        let lying = ctx.snow.clone();
        let drifts = lying.as_ref().map(|_| ValueNoise2::new(seed + 404));

        let mut strata = Vec::new();
        for l in p.strata.as_deref().unwrap_or(&[]) {
            strata.push(CompiledStratum {
                up_to: l.up_to.unwrap_or(f64::INFINITY),
                surface: ctx.resolve_material(&l.surface)?,
            });
        }
        let steep = match &p.steep {
            None => None,
            Some(st) => {
                let sl = st.slope.unwrap_or(1.0);
                Some(CompiledSteep {
                    slope: sl,
                    surface: ctx.resolve_material(st.surface.as_deref().unwrap_or("stone"))?,
                    snow: sl * st.snow.unwrap_or(2.0),
                })
            }
        };

        let kept = ctx.parts.as_ref();
        let grid = match kept {
            Some(k) => k.grid.clone(),
            None => shared_height_grid(p.heightmap.as_ref())?,
        };
        let mut zones: Arc<ZoneMaps> = match kept {
            Some(k) => Arc::clone(&k.zones),
            None => {
                let mut maps = build_zone_maps(p.zones.as_deref())?;
                if let Some(g) = &grid {
                    maps.give(g)?;
                }
                Arc::new(maps)
            }
        };
        let rules = build_surface_rules(
            p.rules.as_deref(),
            |id| ctx.resolve_material(id),
            &zones,
            p.soil_depth.unwrap_or(40.0),
        )?;
        let overhangs = build_overhangs(p.overhangs.as_ref(), &zones)?;
        let pyramid = match &p.pyramid {
            None => None,
            Some(pyr) => {
                let pm = ctx.resolve_material(pyr.material.as_deref().unwrap_or("limestone"))?;
                Some((pyr.clone(), pm))
            }
        };
        let rivers = match kept.and_then(|k| k.rivers.as_ref()) {
            Some(r) => Arc::clone(r),
            None => Arc::new(RiverSet::build(p.rivers.as_deref(), |id| ctx.resolve_material(id))?),
        };
        let replaced = grid.as_ref().is_some_and(|g| g.replace);
        let curves = build_relief_curves(p.curves.as_deref(), &zones)?;

        let direction = p.direction.unwrap_or(0.6);
        let base = p.base.unwrap_or(8.0);
        let amplitude = p.amplitude.unwrap_or(20.0);
        let wavelength = p.wavelength.unwrap_or(90.0);
        let warp = p.warp.unwrap_or(2.0);
        let roughness = p.roughness.unwrap_or(6.0);
        let octaves = p.octaves.unwrap_or(4);
        let mountains = p.mountains.unwrap_or(0.0);
        let mountain_scale = p.mountain_scale.unwrap_or(1600.0);
        let mountain_octaves = p.mountain_octaves.unwrap_or(4);
        let lee = p.lee.unwrap_or(0.0);
        let phase = p.phase.unwrap_or(0.0);
        let ripples = p.ripples.unwrap_or(0.0);
        let ripple_length = p.ripple_length.unwrap_or(12.0);
        let undulation_scale = p.undulation_scale.unwrap_or(800.0);
        let mound_scale = p.mound_scale.unwrap_or(2400.0);
        let (cos, sin) = (js_cos(direction), js_sin(direction));

        let base_by = |grid: Option<&HeightGrid>, wx: f64, wz: f64| -> f64 {
            if replaced {
                let grid = grid.unwrap();
                return grid_at(grid, wx, wz) + fine_noise(&noise, octaves, grid.rough, wx, wz);
            }
            let mut fbm = 0.0;
            let mut scale = 1.0 / 48.0;
            let mut weight = 0.5;
            for _ in 0..octaves {
                fbm += noise.sample(wx * scale, wz * scale) * weight;
                scale *= 2.0;
                weight *= 0.5;
            }
            let u = wx * cos + wz * sin;
            let dune = if lee != 0.0 {
                let f = 1.0 / wavelength;
                let bend = bends.sample(wx * f, wz * f)
                    + 0.5 * bends.sample(wx * f * 2.3, wz * f * 2.3);
                let mut t = (u / wavelength + bend * warp * 0.25 + phase) % 1.0;
                if t < 0.0 {
                    t += 1.0;
                }
                if t < 1.0 - lee {
                    let s = t / (1.0 - lee);
                    s * s * (3.0 - 2.0 * s)
                } else {
                    1.0 - (t - (1.0 - lee)) / lee
                }
            } else {
                let d = 0.5 + 0.5 * js_sin((u / wavelength) * PI * 2.0 + fbm * warp * PI);
                d * d
            };
            let mut h = base + amplitude * dune + roughness * fbm;
            if let Some(sw) = swells {
                if undulation != 0.0 {
                    let f = 1.0 / undulation_scale;
                    let warped = sw.sample(wx * f * 0.5, wz * f * 0.5) * undulation_scale * 0.8;
                    let qx = wx + warped;
                    let qz = wz - warped;
                    h += undulation
                        * (sw.sample(qx * f, qz * f) * 0.57
                            + sw.sample(qx * f * 2.1, qz * f * 2.1) * 0.29
                            + sw.sample(qx * f * 4.3, qz * f * 4.3) * 0.14);
                }
                if mounds != 0.0 {
                    let n = sw.sample(wx / mound_scale + 37.0, wz / mound_scale + 11.0);
                    let up = ((n - 0.6) / 0.25).clamp(0.0, 1.0);
                    let down = ((0.4 - n) / 0.25).clamp(0.0, 1.0);
                    h += mounds
                        * (up * up * (3.0 - 2.0 * up) - down * down * (3.0 - 2.0 * down) * 0.6);
                }
            }
            if ripples != 0.0 {
                h += ripples * (0.5 + 0.5 * js_sin((u / ripple_length) * PI * 2.0 + fbm * 9.0));
            }
            if mountains != 0.0 {
                let mut r = 0.0;
                let mut f = 1.0 / mountain_scale;
                let mut w = 0.6;
                for _ in 0..mountain_octaves {
                    let ridge = 1.0 - (2.0 * ridges.sample(wx * f, wz * f) - 1.0).abs();
                    r += ridge * ridge * w;
                    f *= 2.1;
                    w *= 0.45;
                }
                h += mountains * r * r;
            }
            if let Some(g) = grid {
                h += grid_at(g, wx, wz);
            }
            h
        };

        // (the zones made of the relief, once for all of a terrain's columns)
        if !zones.slopes_made || (kept.is_none() && p.displacement.is_some()) {
            let curve_zones: FxHashSet<usize> = curves
                .iter()
                .filter_map(|c| (c.zone >= 0).then_some(c.zone as usize))
                .collect();
            let zones_snap = zones.clone();
            let base_at_fn = |wx: f64, wz: f64| -> f64 { base_by(grid.as_deref(), wx, wz) };
            let after_fn = |wx: f64, wz: f64| -> f64 {
                let mut h = base_at_fn(wx, wz);
                if !curves.is_empty() {
                    h = curves_at(&curves, &zones_snap, h, wx, wz);
                }
                if !rivers.is_empty() {
                    h = rivers.relief(h, wx, wz);
                }
                h
            };
            make_slope_zones(Arc::make_mut(&mut zones), base_at_fn, after_fn, Some(&curve_zones));
            if let Some(spec) = &p.displacement {
                // (what is wrong in it told first: its zones cost a second)
                build_displacements(Some(spec), &zones)?;
                make_guides(spec, Arc::make_mut(&mut zones), grid.as_deref(), after_fn)?;
            }
        }

        // (a given relief read as finely as this scale sees it: the same readers over another level)
        let mut grid = grid;
        let coarse = grid.as_ref().and_then(|g| g.at_scale(s.max(ctx.read))).map(Arc::new);
        let finest = coarse.map(|g| {
            let maps = zones.at_level_of(&g).map_or_else(|| Arc::clone(&zones), Arc::new);
            (std::mem::replace(&mut zones, maps), grid.replace(g).unwrap())
        });
        let base_at_fn = |wx: f64, wz: f64| -> f64 { base_by(grid.as_deref(), wx, wz) };

        let displacement = build_displacements(p.displacement.as_ref(), &zones)?;
        let inclusions = build_inclusions(
            p.inclusions.as_deref(),
            |id| ctx.resolve_material(id),
            &zones,
        )?;
        let inc_here = inclusions.as_ref().is_some_and(|inc| s <= inc.most);

        let soil = match &p.soil {
            Some(id) => ctx.resolve_material(id)?,
            None => 0,
        };
        let soil_depth = if soil != 0 {
            surface_depth.max(p.soil_depth.unwrap_or(40.0) / sf)
        } else {
            surface_depth
        };
        let soil_most = rules
            .iter()
            .fold(soil_depth, |d, r| if r.soil != 0 { d.max(r.soil_depth / sf) } else { d });

        let gives: Vec<u8> = rules
            .iter()
            .map(|r| {
                (if r.m != 0 { 1 } else { 0 })
                    | (if r.soil != 0 { 2 } else { 0 })
                    | (if r.under != 0 { 4 } else { 0 })
            })
            .collect();
        let mut later = vec![0u8; rules.len()];
        let mut acc = 0u8;
        for j in (0..rules.len()).rev() {
            acc |= gives[j];
            later[j] = acc;
        }
        let mut cell_rules = Vec::new();
        let mut cell_bit = vec![0u8; rules.len()];
        for (j, r) in rules.iter().enumerate() {
            if r.flags & 2048 != 0 {
                let bit = 1u8 << cell_rules.len();
                cell_bit[j] = bit;
                cell_rules.push(r.clone());
            }
        }
        let has_under_rules = rules.iter().any(|r| r.under != 0);
        let sloped = steep.is_some() || rules.iter().any(|r| r.flags & 12 != 0);
        // (slabs show the layers they are cut through: column by column)
        let layered = rules.iter().any(|r| r.soil != 0 || r.under != 0) || (soil != 0 && displacement.as_ref().is_some_and(Displacements::cracks));
        let varied = !strata.is_empty()
            || steep.is_some()
            || pyramid.is_some()
            || !rivers.is_empty()
            || !rules.is_empty()
            || layered;

        let [ox, oy_init, oz] = ctx.offset;
        let w = nx + 2;
        let mut heights = vec![0.0f32; w * (nz + 2)];
        let mut raws = if curves.is_empty() {
            None
        } else {
            Some(vec![0.0f32; w * (nz + 2)])
        };
        let mut built = pyramid.as_ref().map(|_| vec![0u8; w * (nz + 2)]);
        let mut lowest = f64::INFINITY;
        let mut highest = f64::NEG_INFINITY;

        for z in -1..=(nz as i32) {
            for x in -1..=(nx as i32) {
                let wx = ox as f64 + (x as f64 + 0.5) * sf - 0.5;
                let wz = oz as f64 + (z as f64 + 0.5) * sf - 0.5;
                let b = base_at_fn(wx, wz);
                let mut r = b;
                if !curves.is_empty() {
                    r = curves_at(&curves, &zones, r, wx, wz);
                }
                if !rivers.is_empty() {
                    r = rivers.relief(r, wx, wz);
                }
                let q = match &pyramid {
                    Some((pyr, _)) => pyramid_at(pyr, wx, wz),
                    None => f64::NEG_INFINITY,
                };
                let h = 0.0f64.max(r.max(q) / sf);
                let idx = (x + 1) as usize + w * (z + 1) as usize;
                if let Some(ref mut blt) = built {
                    if q >= r {
                        blt[idx] = 1;
                    }
                }
                heights[idx] = h as f32;
                if let Some(ref mut rw) = raws {
                    rw[idx] = (b / sf) as f32;
                }
                if x >= 0 && z >= 0 && (x as usize) < nx && (z as usize) < nz {
                    lowest = lowest.min(h);
                    highest = highest.max(h);
                }
            }
        }

        let beds = if !rivers.is_empty() {
            river_near(
                &rivers.segs,
                (ox - s) as f64,
                (oz - s) as f64,
                (ox + (nx as i32 + 1) * s) as f64,
                (oz + (nz as i32 + 1) * s) as f64,
                0.0,
            )
        } else {
            Vec::new()
        };

        let over_here = overhangs.as_ref().is_some_and(|o| s <= o.most);
        let mut over_w = if over_here {
            vec![0u8; w * (nz + 2)]
        } else {
            Vec::new()
        };
        let mut over_some = false;
        if over_here {
            let oz_id = overhangs.as_ref().unwrap().zone;
            for z in -1..=(nz as i32) {
                for x in -1..=(nx as i32) {
                    let wx = ox as f64 + (x as f64 + 0.5) * sf - 0.5;
                    let wz = oz as f64 + (z as f64 + 0.5) * sf - 0.5;
                    let wt = zone_weight(&zones, oz_id, wx, wz);
                    over_w[(x + 1) as usize + w * (z + 1) as usize] = wt;
                    if wt > 0 {
                        over_some = true;
                    }
                }
            }
        }

        let cave = match kept.and_then(|k| k.cave.as_ref()) {
            Some(c) => Some(Arc::clone(c)),
            None => p.caves.as_ref().map(|cp| Arc::new(CaveField::new(cp, seed))),
        };
        let closed_skip = s > 1 && !ctx.inside;
        let mut caving = cave.is_some() && (s <= 4 || (ctx.tree && s <= 16));
        let mut fracs = if cave.is_some() {
            vec![0.0f32; nx * nz]
        } else {
            Vec::new()
        };
        if caving {
            let cv = cave.as_ref().unwrap();
            let mut open = s == 1 || ctx.inside;
            for z in 0..nz {
                for x in 0..nx {
                    let f = cv.roof_at(
                        ox as f64 + (x as f64 + 0.5) * sf - 0.5,
                        oz as f64 + (z as f64 + 0.5) * sf - 0.5,
                    );
                    fracs[x + nx * z] = f as f32;
                    if f < 1.0 {
                        open = true;
                    }
                }
            }
            caving = open;
        }

        let built_here = built.as_ref().is_some_and(|b| b.contains(&1));
        let has_cell_rules = !cell_rules.is_empty();

        let mut shared = TerrainShared {
            nx,
            nz,
            w,
            ox,
            oz,
            s,
            tree: ctx.tree,
            surface,
            under,
            soil,
            surface_depth,
            soil_depth,
            soil_most,
            noise,
            ridges,
            bends,
            swells,
            drifts,
            base,
            amplitude,
            wavelength,
            cos,
            sin,
            warp,
            roughness,
            octaves,
            mountains,
            mountain_scale,
            mountain_octaves,
            lee,
            phase,
            ripples,
            ripple_length,
            undulation,
            undulation_scale,
            mounds,
            mound_scale,
            strata,
            steep,
            zones,
            rules,
            gives,
            later,
            cell_rules,
            cell_bit,
            has_under_rules,
            sloped,
            layered,
            varied,
            overhangs,
            over_here,
            over_some,
            over_w,
            displacement,
            displaced: None,
            height_tiles: None,
            inclusions,
            inc_here,
            pyramid,
            rivers,
            beds,
            grid,
            finest,
            replaced,
            curves,
            cave,
            caving,
            closed_skip,
            lying,
            heights,
            raws,
            built,
            built_here,
            tops: vec![surface; nx * nz],
            soils: if layered { Some(vec![0u8; nx * nz]) } else { None },
            depths: if layered {
                Some(vec![0.0f64; nx * nz])
            } else {
                None
            },
            unders: if layered {
                Some(vec![under; nx * nz])
            } else {
                None
            },
            cell_masks: if has_cell_rules {
                Some(vec![0u8; nx * nz])
            } else {
                None
            },
            fracs,
            snow_shares_fast: OnceLock::new(),
            snow_shares_slow: Mutex::new(None),
            lowest,
            highest,
            solid_under: None,
        };

        if shared.varied {
            let beds_copy = shared.beds.clone();
            for z in 0..nz {
                for x in 0..nx {
                    let i = x + 1 + w * (z + 1);
                    let slope = if shared.sloped {
                        let hx = (shared.heights[i + 1] as f64 - shared.heights[i - 1] as f64).abs();
                        let hz = (shared.heights[i + w] as f64 - shared.heights[i - w] as f64).abs();
                        hx.max(hz) * 0.5
                    } else {
                        0.0
                    };
                    let wx = ox as f64 + (x as f64 + 0.5) * sf - 0.5;
                    let wz = oz as f64 + (z as f64 + 0.5) * sf - 0.5;
                    let is_built = shared.built.as_ref().is_some_and(|b| b[i] != 0);
                    let (top_m, r_soil, r_depth, r_under, r_cells) = shared.eval_surface_rule(
                        shared.heights[i] as f64 * sf,
                        slope,
                        wx,
                        wz,
                        &beds_copy,
                        is_built,
                    );
                    let c = x + nx * z;
                    shared.tops[c] = top_m;
                    if shared.layered {
                        let m = if r_soil != 0 {
                            r_soil
                        } else if shared.soil != 0 && top_m == shared.surface {
                            shared.soil
                        } else {
                            0
                        };
                        shared.soils.as_mut().unwrap()[c] = m;
                        shared.depths.as_mut().unwrap()[c] = if m != 0 {
                            if r_soil != 0 {
                                shared.surface_depth.max(r_depth / sf)
                            } else {
                                shared.soil_depth
                            }
                        } else {
                            shared.surface_depth
                        };
                        if r_under != 0 {
                            shared.unders.as_mut().unwrap()[c] = r_under;
                        }
                    }
                    if let Some(ref mut cm) = shared.cell_masks {
                        cm[c] = r_cells;
                    }
                }
            }
        }

        // (`snow_shares` is computed lazily on first snow read so kept generators follow live depth/floor changes.)

        // (what reads a given relief coarsely is asked of places, never of its block)
        if let Some(rules) = shared.displacement.as_ref().filter(|_| ctx.read == 1) {
            let tiles = kept.and_then(|k| k.heights.clone()).unwrap_or_default();
            let (made, low, high) = {
                let block = DisplacedBlock {
                    w,
                    d: nz + 2,
                    s,
                    x0: ox.div_euclid(s) - 1,
                    z0: oz.div_euclid(s) - 1,
                    kept: shared.built.as_deref(),
                };
                let (mut low, mut high) = (shared.lowest, shared.highest);
                let relief = DisplacedRelief::around(&shared, rules, &tiles, &block);
                let made = DisplacedColumns::build(rules, &relief, &block, &mut tiles.lock().unwrap().1).inspect(|m| {
                    for z in 0..nz {
                        for x in 0..nx {
                            if let Some(e) = m.edges(x + 1 + w * (z + 1)) {
                                low = low.min(e[0] as f64);
                                high = high.max(e[e.len() - 1] as f64);
                            }
                        }
                    }
                });
                (made, low, high)
            };
            shared.height_tiles = Some(tiles);
            shared.displaced = made;
            shared.bare_slabs(p.surface_depth.unwrap_or(6.0).max(1.0));
            shared.lowest = low;
            shared.highest = high;
        }

        let one_under: i32 = if shared
            .cell_masks
            .as_ref()
            .is_some_and(|cm| cm.iter().any(|&m| m != 0))
        {
            -1
        } else if let Some(ref u) = shared.unders {
            if u.iter().all(|&m| m == u[0]) {
                u[0] as i32
            } else {
                -1
            }
        } else {
            shared.under as i32
        };
        shared.solid_under = if shared.built_here || one_under < 0 {
            None
        } else {
            let max_d = shared
                .surface_depth
                .max(shared.soil_most)
                .max(shared.cave.as_ref().map_or(0.0, |c| c.depth / sf))
                .max(if shared.over_here {
                    shared.overhangs.as_ref().unwrap().depth as f64 / sf + 1.0
                } else {
                    0.0
                });
            Some(((shared.lowest - max_d).floor() as i32 - 1, one_under as u8))
        };

        let shared = Arc::new(shared);
        Ok(Self::from_shared(shared, oy_init, ny))
    }

    fn from_shared(shared: Arc<TerrainShared>, oy: i32, n: i32) -> Self {
        let nx = shared.nx;
        let nz = shared.nz;
        let w = shared.w;
        let sf = shared.s as f64;
        let mut column = vec![0.0f32; nx * nz];
        for z in 0..nz {
            for x in 0..nx {
                let h = shared.heights[x + 1 + w * (z + 1)] as f64;
                let v = if shared.tree {
                    h
                } else {
                    h.min((oy + n - 1) as f64)
                };
                column[x + nx * z] = (v - oy as f64) as f32;
            }
        }
        let bx = (nx + 15) >> 4;
        let bz = (nz + 15) >> 4;
        let mut low = vec![f32::INFINITY; bx * bz];
        let mut high = vec![f32::NEG_INFINITY; bx * bz];
        let mut plain = vec![1u8; bx * bz];
        let mut top_b = if shared.layered {
            Some(vec![-2i16; bx * bz])
        } else {
            None
        };
        let mut soil_b = if shared.layered {
            Some(vec![-2i16; bx * bz])
        } else {
            None
        };
        let mut under_b = if shared.layered {
            Some(vec![-2i16; bx * bz])
        } else {
            None
        };
        let mut bot_lo = if shared.layered {
            Some(vec![f64::INFINITY; bx * bz])
        } else {
            None
        };
        let mut bot_hi = if shared.layered {
            Some(vec![f64::NEG_INFINITY; bx * bz])
        } else {
            None
        };
        let mut built_b = vec![0u8; bx * bz];
        let mut over_lo_b = if shared.over_some {
            Some(vec![f64::INFINITY; bx * bz])
        } else {
            None
        };
        let mut over_hi_b = if shared.over_some {
            Some(vec![f64::NEG_INFINITY; bx * bz])
        } else {
            None
        };

        for z in 0..nz {
            for x in 0..nx {
                let i = (x >> 4) + bx * (z >> 4);
                let c = x + nx * z;
                let h = column[c];
                if h < low[i] {
                    low[i] = h;
                }
                if h > high[i] {
                    high[i] = h;
                }
                if let (Some(ol), Some(oh)) = (over_lo_b.as_mut(), over_hi_b.as_mut()) {
                    if shared.over_w[x + 1 + w * (z + 1)] > 0 {
                        let o = shared.overhangs.as_ref().unwrap();
                        let top_c = (shared.heights[x + 1 + w * (z + 1)] as f64).ceil() as i32
                            - 1
                            - oy;
                        let lo_o = top_c as f64 - (o.depth as f64 / sf).floor();
                        let hi_o = top_c as f64 - (o.top as f64 / sf).ceil();
                        ol[i] = ol[i].min(lo_o);
                        oh[i] = oh[i].max(hi_o);
                    }
                }
                if !shared.layered {
                    if shared.tops[c] != shared.surface {
                        plain[i] = 0;
                    }
                } else {
                    let tb = top_b.as_mut().unwrap();
                    let sb = soil_b.as_mut().unwrap();
                    let ub = under_b.as_mut().unwrap();
                    let tc = shared.tops[c] as i16;
                    let sc = shared.soils.as_ref().unwrap()[c] as i16;
                    let uc = shared.unders.as_ref().unwrap()[c] as i16;
                    tb[i] = if tb[i] == -2 || tb[i] == tc { tc } else { -1 };
                    sb[i] = if sb[i] == -2 || sb[i] == sc { sc } else { -1 };
                    let has_cm = shared.cell_masks.as_ref().is_some_and(|cm| cm[c] != 0);
                    ub[i] = if has_cm {
                        -1
                    } else if ub[i] == -2 || ub[i] == uc {
                        uc
                    } else {
                        -1
                    };
                    let d = shared.depths.as_ref().unwrap()[c];
                    let b_val = h as f64 - d;
                    bot_lo.as_mut().unwrap()[i] = bot_lo.as_ref().unwrap()[i].min(b_val);
                    bot_hi.as_mut().unwrap()[i] = bot_hi.as_ref().unwrap()[i].max(b_val);
                }
                if let Some(ref blt) = shared.built {
                    let bv = if blt[x + 1 + w * (z + 1)] != 0 { 1 } else { 0 };
                    let first = (x & 15) == 0 && (z & 15) == 0;
                    built_b[i] = if first {
                        bv
                    } else if built_b[i] == bv {
                        bv
                    } else {
                        2
                    };
                }
            }
        }

        let moved_b = shared.displaced.as_ref().map(|m| {
            (0..bx * bz)
                .map(|t| {
                    let (x0, z0) = (16 * (t % bx), 16 * (t / bx));
                    let of = |x: usize, z: usize| x + 1 + w * (z + 1);
                    let columns = (z0..(z0 + 16).min(nz)).flat_map(|z| (x0..(x0 + 16).min(nx)).map(move |x| of(x, z)));
                    MovedRows::of(columns.map(|k| (m.edges(k), (shared.heights[k] as f64).ceil() as i32)), oy)
                })
                .collect()
        });

        let mut rel = if shared.caving {
            vec![0.0f32; nx * nz]
        } else {
            Vec::new()
        };
        if shared.caving {
            for z in 0..nz {
                for x in 0..nx {
                    rel[x + nx * z] = (shared.heights[x + 1 + w * (z + 1)] as f64 - oy as f64) as f32;
                }
            }
        }

        Self {
            shared,
            y_base: oy,
            height: n,
            bx,
            column,
            low,
            high,
            plain,
            top_b,
            soil_b,
            under_b,
            bot_lo,
            bot_hi,
            built_b,
            over_lo_b,
            over_hi_b,
            moved_b,
            rel,
        }
    }

    pub fn with_offset(&self, oy: i32, n: i32) -> Self {
        Self::from_shared(Arc::clone(&self.shared), oy, n)
    }

    pub fn range(&self) -> [f64; 2] {
        [self.shared.lowest, self.shared.highest]
    }

    pub fn depth(&self) -> f64 {
        self.shared
            .cave
            .as_ref()
            .map_or(0.0, |c| c.depth / self.shared.s as f64)
    }

    pub fn overhang_depth(&self) -> i32 {
        self.shared.overhangs.as_ref().map_or(0, |o| o.depth)
    }

    pub fn under_bound_col(&self) -> Option<(i32, u8)> {
        self.shared.solid_under
    }

    pub fn zones(&self) -> &ZoneMaps {
        &self.shared.zones
    }

    /// What it built from its params alone, for the next relief of the same params (`GeneratorContext::parts`).
    pub fn parts(&self) -> ReliefParts {
        ReliefParts {
            zones: Arc::clone(self.shared.finest.as_ref().map_or(&self.shared.zones, |f| &f.0)),
            rivers: Some(Arc::clone(&self.shared.rivers)),
            grid: self.shared.finest.as_ref().map(|f| Arc::clone(&f.1)).or_else(|| self.shared.grid.clone()),
            cave: self.shared.cave.clone(),
            heights: self.shared.height_tiles.clone(),
        }
    }

    pub fn rules(&self) -> &[SurfaceRule] {
        &self.shared.rules
    }

    pub fn rivers(&self) -> &RiverSet {
        &self.shared.rivers
    }

    pub fn height_grid(&self) -> Option<&HeightGrid> {
        self.shared.grid.as_deref()
    }

    /// What the relief of a given map stands between over voxel columns `[x0, x1]` by `[z0, z1]`, at the level it is read and at every finer
    /// one (its displacement apart); none for another relief.
    pub fn given_bounds(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Option<[f64; 2]> {
        self.shared.grid.as_ref()?.tiles.as_ref()?;
        Some(DisplacedRelief::alone(&self.shared).bounds(x0, x1, z0, z1))
    }

    /// Given bounds can reject a probe only when they cover the complete raw height.
    pub(crate) fn bounded_by_given_relief(&self) -> bool {
        self.shared.replaced && self.shared.pyramid.is_none()
    }

    pub fn curves(&self) -> &[ReliefCurve] {
        &self.shared.curves
    }

    pub fn overhangs(&self) -> Option<&Overhangs> {
        self.shared.overhangs.as_ref()
    }

    pub fn inclusions(&self) -> Option<&Inclusions> {
        self.shared.inclusions.as_ref()
    }

    pub fn displacement(&self) -> Option<&Displacements> {
        self.shared.displacement.as_ref()
    }

    /// The highest matter at a voxel column, its displacement included (`height_at` is the map's height, which the displacement
    /// starts from): the lower side of the first empty voxel over it.
    pub fn top_at(&self, wx: f64, wz: f64) -> f64 {
        let h = self.height_at(wx, wz);
        let sh = &self.shared;
        let Some(rules) = &sh.displacement else { return h };
        let Some(weights) = rules.weights(wx as i32, wz as i32) else { return h };
        let relief = DisplacedRelief::alone(sh);
        let at = [wx as i32, wz as i32];
        if let Some(h) = rules.level(&relief, at, &weights) {
            return h.ceil();
        }
        let [lo, hi] = rules.bounds(&relief, at, &weights);
        // (down from the highest it may be, four voxels at a time, then to the voxel)
        let (top, floor) = (hi.ceil() as i32 + 1, (lo.floor() as i32 - 4).max(0));
        let mut y = top;
        'down: while y > floor {
            let full: [bool; 16] = rules.solids(&relief, at, &weights, y - 60, 4);
            for k in (0..16).rev() {
                if y <= floor || full[k] {
                    break 'down;
                }
                y -= 4;
            }
        }
        let mut cells = rules.cells(&relief, at, &weights);
        let mut full = |y: i32| cells.solid(y);
        while y < top && full(y + 1) {
            y += 1;
        }
        (y + 1).max(0) as f64
    }

    /// Where a plant stands on a column: its highest matter at least 8 voxels thick. `top_at` but for a flake, several times as fast.
    pub fn stand_at(&self, wx: f64, wz: f64) -> f64 {
        let sh = &self.shared;
        let Some((rules, weights)) = sh.displacement.as_ref().and_then(|d| Some((d, d.weights(wx as i32, wz as i32)?))) else {
            return self.height_at(wx, wz);
        };
        let relief = DisplacedRelief::alone(sh);
        let at = [wx as i32, wz as i32];
        let mut cells = rules.cells(&relief, at, &weights);
        let mut full = |y: i32| cells.solid(y);
        let [lo, hi] = rules.bounds(&relief, at, &weights);
        const BY: i32 = 8;
        let (mut y, floor) = (hi.ceil() as i32 + 1, (lo.floor() as i32).max(0));
        while y > floor {
            let told: [bool; 16] = rules.solids_about(&relief, at, &weights, y - 15 * BY, BY);
            for on in told.into_iter().rev() {
                if y <= floor {
                    break;
                }
                if on {
                    let mut top = y;
                    if full(y) {
                        while top < y + 2 * BY && full(top + 1) {
                            top += 1;
                        }
                    } else {
                        while top > y - 4 && !full(top) {
                            top -= 1;
                        }
                    }
                    if full(top) && full(top - 3) && full(top - 7) {
                        return (top + 1) as f64;
                    }
                }
                y -= BY;
            }
        }
        // (all matter from there down: the surface between the last two looked at)
        let mut top = floor;
        while top < floor + BY && full(top + 1) {
            top += 1;
        }
        (top + 1) as f64
    }

    /// [`stand_at`](Self::stand_at) to eight voxels or so, for what is drawn in cells of sixteen or more: a third of its time.
    /// None where nothing is displaced.
    pub fn stand_about(&self, wx: f64, wz: f64) -> Option<f64> {
        let sh = &self.shared;
        let rules = sh.displacement.as_ref()?;
        let weights = rules.weights(wx as i32, wz as i32)?;
        let relief = DisplacedRelief::alone(sh);
        let at = [wx as i32, wz as i32];
        let [lo, hi] = rules.bounds(&relief, at, &weights);
        const BY: i32 = 8;
        let (mut y, floor) = (hi.ceil() as i32 + 1, (lo.floor() as i32).max(0));
        // (two of them in a row: not a flake)
        let mut over = None;
        while y > floor {
            let told: [bool; 16] = rules.solids_about(&relief, at, &weights, y - 15 * BY, BY);
            for on in told.into_iter().rev() {
                if y <= floor {
                    break;
                }
                match over {
                    Some(top) if on => return Some(f64::from(top + BY / 2)),
                    _ => over = on.then_some(y),
                }
                y -= BY;
            }
        }
        Some(f64::from(over.map_or(floor, |top| top + BY / 2)))
    }

    /// The heights a column may be stood on within `[lo, hi]`, the highest first: the lower side of each empty part of it at least
    /// `headroom` voxels high, over matter at least 8 voxels thick.
    pub fn ledges_at(&self, wx: f64, wz: f64, headroom: i32, lo: i32, hi: i32) -> Vec<i32> {
        let h = self.height_at(wx, wz);
        let sh = &self.shared;
        let Some((rules, weights)) = sh.displacement.as_ref().and_then(|d| Some((d, d.weights(wx as i32, wz as i32)?))) else {
            let top = h.ceil() as i32;
            return if (lo..=hi).contains(&top) { vec![top] } else { Vec::new() };
        };
        let relief = DisplacedRelief::alone(sh);
        let at = [wx as i32, wz as i32];
        let mut cells = rules.cells(&relief, at, &weights);
        let mut full = |y: i32| cells.solid(y);
        let mut out = Vec::new();
        let [least, most] = rules.bounds(&relief, at, &weights);
        // (down from over the span, eight voxels at a time, as thick as what it may be stood on is, then to the voxel; all air over what it may
        // be drawn from, all matter under)
        const BY: i32 = 8;
        let mut y = hi + headroom + BY;
        let mut roof = y + BY;
        while y >= lo - BY {
            let from = y - 15 * BY;
            let told: [bool; 16] = if from as f64 > most { [false; 16] } else if (y as f64) < least { [true; 16] } else { rules.solids_about(&relief, at, &weights, from, BY) };
            for on in told.into_iter().rev() {
                if y < lo - BY {
                    break;
                }
                if on {
                    if roof - y - BY >= headroom - BY + 1 && y <= hi {
                        let mut top = y;
                        if full(y) {
                            while top < y + 2 * BY && full(top + 1) {
                                top += 1;
                            }
                        } else {
                            while top > y - 4 && !full(top) {
                                top -= 1;
                            }
                        }
                        // (not on a flake: matter for 8 voxels under it)
                        if (lo..=hi).contains(&(top + 1)) && full(top) && full(top - 3) && full(top - 7) {
                            out.push(top + 1);
                        }
                    }
                    roof = y;
                }
                y -= BY;
            }
            // (all matter from here down: nothing more to stand on)
            if (y as f64) < least && roof == y + BY {
                break;
            }
        }
        out
    }

    /// A height no generated matter of a voxel column is over, for one look a step: its own where it is not displaced.
    pub fn top_most_at(&self, wx: f64, wz: f64) -> f64 {
        let sh = &self.shared;
        match sh.displacement.as_ref().and_then(|r| Some((r, r.weights(wx as i32, wz as i32)?))) {
            Some((rules, w)) => rules.bounds(&DisplacedRelief::alone(sh), [wx as i32, wz as i32], &w)[1].ceil() + 1.0,
            None => self.height_at(wx, wz),
        }
    }

    /// Whether it has a displacement, wherever that reaches.
    pub fn is_displaced(&self) -> bool {
        self.shared.displacement.is_some()
    }

    /// Whether the displacement reaches a box of voxel columns.
    pub fn displaced_over(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> bool {
        self.shared.displacement.as_ref().is_some_and(|d| d.reach_over(x0, x1, z0, z1).is_some())
    }

    /// Whether the displacement may have moved the relief at a voxel column.
    pub fn displaced_at(&self, wx: f64, wz: f64) -> bool {
        self.shared.displacement.as_ref().is_some_and(|d| d.weights(wx as i32, wz as i32).is_some())
    }

    /// Whether a voxel of the relief is matter, its displacement counted, and the height down to which its column is surely empty when it
    /// is not (a voxel lower at least): for a ray down it.
    pub fn displaced_probe(&self, wx: f64, wy: f64, wz: f64) -> (bool, f64) {
        let Some(column) = self.displaced_column(wx, wz) else {
            let h = self.height_at(wx, wz);
            return (wy < h, h);
        };
        column.told(wy).unwrap_or_else(|| {
            let sh = &self.shared;
            let full = sh.displacement.as_ref().is_some_and(|d| d.solid(&DisplacedRelief::alone(sh), [column.at[0], wy as i32, column.at[1]], &column.weights));
            (full, wy - 1.0)
        })
    }

    /// What the cells of a voxel column share where the relief is displaced (none where it is not).
    pub fn displaced_column(&self, wx: f64, wz: f64) -> Option<DisplacedColumn> {
        let sh = &self.shared;
        let rules = sh.displacement.as_ref()?;
        let at = [wx as i32, wz as i32];
        let weights = rules.weights(at[0], at[1])?;
        let [lo, hi] = rules.bounds(&DisplacedRelief::alone(sh), at, &weights);
        Some(DisplacedColumn { at, weights, lo, top: hi.ceil() + 1.0 })
    }

    /// Which of 16 voxels of such a column are matter from `y` up, a bit each, where its bounds do not tell ([`DisplacedColumn::told`]): little more than one of them alone.
    pub fn displaced_cells(&self, column: &DisplacedColumn, y: i32) -> u16 {
        let sh = &self.shared;
        let Some(rules) = &sh.displacement else { return 0 };
        let relief = DisplacedRelief::alone(sh);
        (0..2).fold(0, |bits, odd| {
            let full: [bool; 8] = rules.solids(&relief, column.at, &column.weights, y + odd, 2);
            full.into_iter().enumerate().fold(bits, |bits, (k, full)| bits | u16::from(full) << (2 * k + odd as usize))
        })
    }

    /// Whether a voxel of the relief is matter, its displacement counted (caves and overhangs are not).
    pub fn displaced_solid(&self, wx: f64, wy: f64, wz: f64) -> bool {
        let sh = &self.shared;
        let h = self.height_at(wx, wz);
        let Some((rules, weights)) = sh.displacement.as_ref().and_then(|d| Some((d, d.weights(wx as i32, wz as i32)?))) else { return wy < h };
        rules.solid(&DisplacedRelief::alone(sh), [wx as i32, wy as i32, wz as i32], &weights)
    }

    pub fn has_hollow(&self) -> bool {
        self.shared.cave.is_some() || self.shared.overhangs.is_some()
    }

    #[inline]
    pub fn height_at(&self, wx: f64, wz: f64) -> f64 {
        self.shared.raw_height_at(wx, wz).max(0.0)
    }

    #[inline]
    pub fn zone_weight(&self, id: &str, wx: f64, wz: f64) -> u8 {
        match self.shared.zones.index_of(id) {
            Some(k) => zone_weight(&self.shared.zones, k, wx, wz),
            None => 0,
        }
    }

    #[inline]
    pub fn built_at(&self, wx: f64, wz: f64) -> bool {
        let on_pyr = self
            .shared
            .pyramid
            .as_ref()
            .is_some_and(|(pyr, _)| pyramid_at(pyr, wx, wz) >= self.shared.relief_at(wx, wz));
        let in_river =
            !self.shared.rivers.is_empty() && river_matter(&self.shared.rivers.segs, wx, wz, 100.0) > 0;
        on_pyr || in_river
    }

    pub fn hollow_at(&self, wx: f64, wy: f64, wz: f64) -> bool {
        if let Some(ref over) = self.shared.overhangs {
            let w = zone_weight(&self.shared.zones, over.zone, wx, wz);
            if w > 0 {
                let top = self.height_at(wx, wz).ceil() as i32 - 1;
                if overhang_carves(
                    over,
                    w,
                    top - wy.floor() as i32,
                    1,
                    wx.floor() as i32,
                    wy.floor() as i32,
                    wz.floor() as i32,
                ) {
                    return true;
                }
            }
        }
        let Some(ref cv) = self.shared.cave else {
            return false;
        };
        let f = cv.roof_at(wx, wz);
        if f >= 1.0 {
            return false;
        }
        let t = self.height_at(wx, wz) - wy;
        t > 0.0 && t <= cv.depth && cv.test(wx, wy, wz, cv.lift(t, f))
    }

    pub fn surface_at(&self, wx: f64, wz: f64) -> u8 {
        let sh = &self.shared;
        let sf = sh.s as f64;
        let cell = |x: f64, z: f64| (sh.raw_height_at(x, z) / sf).max(0.0);
        let h_cell = cell(wx, wz);
        let slope = if sh.sloped {
            let hx = (cell(wx + sf, wz) - cell(wx - sf, wz)).abs();
            let hz = (cell(wx, wz + sf) - cell(wx, wz - sf)).abs();
            hx.max(hz) * 0.5
        } else {
            0.0
        };
        let is_built = sh
            .pyramid
            .as_ref()
            .is_some_and(|(pyr, _)| pyramid_at(pyr, wx, wz) >= sh.relief_at(wx, wz));
        let (m, _, _, _, _) =
            sh.eval_surface_rule(h_cell * sf, slope, wx, wz, &sh.rivers.segs, is_built);
        if let Some(ref incs) = sh.inclusions {
            if incs.outcrop && sh.s <= incs.most && incs.hosts[m as usize] != 0 {
                let top = h_cell.ceil() as i32 - 1;
                let x0 = (2.0 * wx + 1.0 - sf) * 0.5;
                let z0 = (2.0 * wz + 1.0 - sf) * 0.5;
                let mut cache = InclusionCache::new();
                let mut parts = Vec::new();
                let n = parts_in(
                    incs,
                    sh.inclusion_zones(),
                    &mut cache,
                    sh.s,
                    x0,
                    (top * sh.s) as f64,
                    z0,
                    x0 + sf,
                    ((top + 1) * sh.s) as f64,
                    z0 + sf,
                    &mut parts,
                    None,
                );
                if n > 0 {
                    return inclusion_at(
                        incs,
                        &parts,
                        n,
                        m,
                        false,
                        (2.0 * wx + 1.0) as i32,
                        2 * top * sh.s + sh.s,
                        (2.0 * wz + 1.0) as i32,
                    );
                }
            }
        }
        m
    }

    /// Top-3 surface entries and probabilities `(entry, weight)` at `(wx, wz)` (Phase 42.3).
    pub fn surface_weights(&self, wx: f64, wz: f64, most: usize) -> Vec<(u8, f64)> {
        let sh = &self.shared;
        let sf = sh.s as f64;
        let cell = |x: f64, z: f64| (sh.raw_height_at(x, z) / sf).max(0.0);
        let h_cell = cell(wx, wz);
        let slope = if sh.sloped {
            let hx = (cell(wx + sf, wz) - cell(wx - sf, wz)).abs();
            let hz = (cell(wx, wz + sf) - cell(wx, wz - sf)).abs();
            hx.max(hz) * 0.5
        } else {
            0.0
        };
        let h = h_cell * sf;
        let is_built = sh
            .pyramid
            .as_ref()
            .is_some_and(|(pyr, _)| pyramid_at(pyr, wx, wz) >= sh.relief_at(wx, wz));
        let bed = if !sh.rivers.is_empty() {
            river_matter(&sh.rivers.segs, wx, wz, 0.0)
        } else {
            0
        };
        let mut out: Vec<(u8, f64)> = Vec::with_capacity(8);
        let add = |out: &mut Vec<(u8, f64)>, m: u8, w: f64| {
            if !(w > 0.0) {
                return;
            }
            for item in out.iter_mut() {
                if item.0 == m {
                    item.1 += w;
                    return;
                }
            }
            if out.len() < 16 {
                out.push((m, w));
            }
        };
        if is_built {
            add(&mut out, sh.pyramid.as_ref().unwrap().1, 1.0);
        } else if bed != 0 {
            add(&mut out, bed, 1.0);
        } else {
            let mut rest = 1.0;
            for j in 0..sh.rules.len() {
                if rest <= 0.0 {
                    break;
                }
                if sh.gives[j] & 1 == 0 || sh.cell_bit[j] != 0 {
                    continue;
                }
                let p = surface_rule_chance(&sh.rules[j], h, slope, wx, wz, &sh.zones);
                add(&mut out, sh.rules[j].m, rest * p);
                rest *= 1.0 - p;
            }
            let mut m = sh.surface;
            for l in &sh.strata {
                if h < l.up_to {
                    m = l.surface;
                    break;
                }
            }
            if let Some(st) = sh.steep {
                if slope > st.slope {
                    m = st.surface;
                }
            }
            add(&mut out, m, rest);
        }
        // Insertion sort descending by weight
        for i in 1..out.len() {
            let mut k = i;
            while k > 0 && out[k].1 > out[k - 1].1 {
                out.swap(k, k - 1);
                k -= 1;
            }
        }
        if out.len() > most && most > 0 {
            let extra: f64 = out[most..].iter().map(|&(_, w)| w).sum();
            out[0].1 += extra;
            out.truncate(most);
        }
        out
    }

    #[inline]
    fn top_cell(&self, x: i32, z: i32) -> i32 {
        let w = self.shared.w as i32;
        (self.shared.heights[(x + 1 + w * (z + 1)) as usize] as f64).ceil() as i32 - 1 - self.y_base
    }

    #[inline]
    fn over_at(&self, x: i32, y: i32, z: i32, wt: u8) -> bool {
        let sh = &self.shared;
        let half = (sh.s - 1) >> 1;
        overhang_carves(
            sh.overhangs.as_ref().unwrap(),
            wt,
            self.top_cell(x, z) - y,
            sh.s,
            sh.ox + x * sh.s + half,
            (self.y_base + y) * sh.s + half,
            sh.oz + z * sh.s + half,
        )
    }

    #[inline]
    fn hollow_cell(&self, k: usize, x: i32, y: i32, z: i32) -> bool {
        let sh = &self.shared;
        let cv = sh.cave.as_ref().unwrap();
        let sf = sh.s as f64;
        let t = (self.rel[k] as f64 - y as f64) * sf;
        let f = sh.fracs[k] as f64;
        if t <= 0.0 || t > cv.depth || (sh.closed_skip && f >= 1.0) {
            return false;
        }
        let wx = sh.ox as f64 + (x as f64 + 0.5) * sf - 0.5;
        let wy = (self.y_base as f64 + y as f64 + 0.5) * sf - 0.5;
        let wz = sh.oz as f64 + (z as f64 + 0.5) * sf - 0.5;
        let l = cv.lift(t, f);
        if sh.tree && sh.s >= CAVE_STEP {
            cv.test_point(wx, wy, wz, l)
        } else {
            cv.test(wx, wy, wz, l)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cave_box(
        &self,
        x0: i32,
        x1: i32,
        y0: i32,
        y1: i32,
        z0: i32,
        z1: i32,
        scratch: Option<&mut CaveBlockScratch>,
    ) -> i32 {
        let sh = &self.shared;
        let cv = sh.cave.as_ref().unwrap();
        let sf = sh.s as f64;
        let nx = sh.nx as i32;
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut f_min = f64::INFINITY;
        let mut f_max = f64::NEG_INFINITY;
        for z in z0..z1 {
            for x in x0..x1 {
                let k = (x + nx * z) as usize;
                let r = self.rel[k] as f64;
                let f = sh.fracs[k] as f64;
                if r < h_min {
                    h_min = r;
                }
                if r > h_max {
                    h_max = r;
                }
                if f < f_min {
                    f_min = f;
                }
                if f > f_max {
                    f_max = f;
                }
            }
        }
        let t0 = (h_min - (y1 - 1) as f64) * sf;
        let t1 = (h_max - y0 as f64) * sf;
        if t1 <= 0.0 || t0 > cv.depth || (sh.closed_skip && f_min >= 1.0) {
            return 0;
        }
        let lo = cv.lift_low(t0, t1, f_min);
        let hi_raw = cv.lift_high(t0, t1, f_max);
        let hi = if sh.closed_skip && f_max >= 1.0 {
            f64::INFINITY
        } else {
            hi_raw
        };
        let aligned = sh.s == 1
            && sh.ox % CAVE_STEP == 0
            && self.y_base % CAVE_STEP == 0
            && sh.oz % CAVE_STEP == 0;
        let k = if aligned
            && x1 - x0 == CAVE_STEP
            && y1 - y0 == CAVE_STEP
            && z1 - z0 == CAVE_STEP
            && x0 % CAVE_STEP == 0
            && y0 % CAVE_STEP == 0
            && z0 % CAVE_STEP == 0
        {
            if let Some(sc) = scratch {
                cv.load_cell(
                    (sh.ox + x0).div_euclid(CAVE_STEP),
                    (self.y_base + y0).div_euclid(CAVE_STEP),
                    (sh.oz + z0).div_euclid(CAVE_STEP),
                    &mut sc.cell,
                );
                cv.decide_loaded(&sc.cell, lo, hi)
            } else {
                let mut cell = [0.0; 108];
                cv.load_cell(
                    (sh.ox + x0).div_euclid(CAVE_STEP),
                    (self.y_base + y0).div_euclid(CAVE_STEP),
                    (sh.oz + z0).div_euclid(CAVE_STEP),
                    &mut cell,
                );
                cv.decide_loaded(&cell, lo, hi)
            }
        } else if aligned
            && x0 % CAVE_STEP == 0
            && y0 % CAVE_STEP == 0
            && z0 % CAVE_STEP == 0
            && x1 - x0 == 16
            && y1 - y0 == 16
            && z1 - z0 == 16
        {
            cv.decide_cells(
                (sh.ox + x0).div_euclid(CAVE_STEP),
                (self.y_base + y0).div_euclid(CAVE_STEP),
                (sh.oz + z0).div_euclid(CAVE_STEP),
                16 / CAVE_STEP,
                lo,
                hi,
            )
        } else {
            cv.bound(
                sh.ox as f64 + ((x0 + x1) as f64 * 0.5) * sf - 0.5,
                self.y_base as f64 * sf + ((y0 + y1) as f64 * 0.5) * sf - 0.5,
                sh.oz as f64 + ((z0 + z1) as f64 * 0.5) * sf - 0.5,
                ((x1 - x0) as f64 * 0.5) * sf,
                ((y1 - y0) as f64 * 0.5) * sf,
                ((z1 - z0) as f64 * 0.5) * sf,
                lo,
                hi,
            )
        };
        if k == 1 && !(t0 > 0.0 && t1 <= cv.depth && !(sh.closed_skip && f_max >= 1.0)) {
            -1
        } else {
            k
        }
    }

    pub fn solid_at(&self, x: i32, y: i32, z: i32) -> bool {
        let sh = &self.shared;
        let w = sh.w as i32;
        let idx = (x + 1 + w * (z + 1)) as usize;
        let h = sh.heights[idx] as f64 - self.y_base as f64;
        let sf = sh.s as f64;
        if let Some(e) = sh.displaced.as_ref().and_then(|m| m.edges(idx)) {
            let ay = y + self.y_base;
            if e.iter().take_while(|&&at| at <= ay).count() & 1 != 0 {
                let top = e[e.len() - 1];
                return ay >= top
                    && sh.lying.as_ref().is_some_and(|l| {
                        let d = l.depth();
                        d > 0.0 && (ay as f64) < top as f64 + (d * sh.snow_share(x, z)) / sf
                    });
            }
            if (y as f64) >= h {
                return true;
            }
        } else if (y as f64) >= h {
            return sh.lying.as_ref().is_some_and(|l| {
                let d = l.depth();
                d > 0.0 && (y as f64) < h + (d * sh.snow_share(x, z)) / sf
            });
        }
        if sh.over_some {
            let wt = sh.over_w[idx];
            if wt > 0 && self.over_at(x, y, z, wt) {
                return false;
            }
        }
        if !sh.caving {
            return true;
        }
        let cv = sh.cave.as_ref().unwrap();
        let t = (h - y as f64) * sf;
        if t <= 0.0 || t > cv.depth {
            return true;
        }
        let f = if x >= 0 && z >= 0 && (x as usize) < sh.nx && (z as usize) < sh.nz {
            sh.fracs[x as usize + sh.nx * z as usize] as f64
        } else {
            cv.roof_at(
                sh.ox as f64 + (x as f64 + 0.5) * sf - 0.5,
                sh.oz as f64 + (z as f64 + 0.5) * sf - 0.5,
            )
        };
        if sh.closed_skip && f >= 1.0 {
            return true;
        }
        let wx = sh.ox as f64 + (x as f64 + 0.5) * sf - 0.5;
        let wy = (self.y_base as f64 + y as f64 + 0.5) * sf - 0.5;
        let wz = sh.oz as f64 + (z as f64 + 0.5) * sf - 0.5;
        let l = cv.lift(t, f);
        if sh.tree && sh.s >= CAVE_STEP {
            !cv.test_point(wx, wy, wz, l)
        } else {
            !cv.test(wx, wy, wz, l)
        }
    }

    /// The way out of a slab's ground about a block of 2³ cells of a brick, from its columns' heights two cells around (`dspLevel` in the
    /// shader). Three rows of them, and no step counted over six cells: read across one row, the sides of a slab at an angle to the voxels
    /// turned with each of their steps, a comb.
    fn level_normal(&self, m: &DisplacedColumns, lo: IVec3, block: [i32; 3]) -> [f64; 3] {
        let sh = &self.shared;
        let y = (lo.y + 2 * block[1] + 1) as f64;
        let top = |i: i32, j: i32| {
            let (x, z) = ((2 * block[0] + 1 + i).clamp(-1, 16), (2 * block[2] + 1 + j).clamp(-1, 16));
            let k = (lo.x + x + 1 + sh.w as i32 * (lo.z + z + 1)) as usize;
            sh.heights[k] as f64 - self.y_base as f64 - m.cut(k) as f64 / (16 * sh.s) as f64
        };
        let over = |i: i32, j: i32| (y - top(i, j)).clamp(-6.0, 6.0);
        let (mut gx, mut gz) = (0.0, 0.0);
        for (j, share) in [(-2, 0.25), (0, 0.5), (2, 0.25)] {
            gx += share * (over(2, j) - over(-2, j));
            gz += share * (over(j, 2) - over(j, -2));
        }
        // (upright down its sides)
        let gy = 4.0 * (1.0 - (top(0, 0) - y - 1.0) / 8.0).clamp(0.15, 1.0);
        let l = hypot3(gx, gy, gz);
        [gx / l, gy / l, gz / l]
    }

    /// Compute octahedral normals (1024 B) for a brick `[lo, hi)` holding `b`.
    pub fn normals(&self, lo: IVec3, b: &[u8; BRICK_CELLS]) -> [u8; 1024] {
        let sh = &self.shared;
        let w = sh.w as i32;
        let mut out = [0u8; 1024];
        let mut sum = [0.0f32; 512 * 3];
        let mut apron = [2u8; 18 * 18 * 18];

        let h_at = |x: i32, z: i32| -> f64 {
            sh.heights[(lo.x + x + 1 + w * (lo.z + z + 1)) as usize] as f64 - self.y_base as f64
        };
        let occ = |apron: &mut [u8; 18 * 18 * 18], x: i32, y: i32, z: i32| -> u8 {
            let i = (x + 1 + 18 * (y + 1 + 18 * (z + 1))) as usize;
            let mut v = apron[i];
            if v == 2 {
                v = if (0..16).contains(&x) && (0..16).contains(&y) && (0..16).contains(&z) {
                    if b[(x + 16 * y + 256 * z) as usize] != 0 {
                        1
                    } else {
                        0
                    }
                } else if self.solid_at(lo.x + x, lo.y + y, lo.z + z) {
                    1
                } else {
                    0
                };
                apron[i] = v;
            }
            v
        };

        let displaced = sh.displaced.as_ref().and(sh.displacement.as_ref()).map(|rules| (rules, DisplacedRelief::alone(sh)));
        let mut planes: Vec<Option<Option<Option<[f64; 3]>>>> = if displaced.is_some() { vec![None; 512] } else { Vec::new() };
        // (by block, the way out of the cells about its own, and whether one of these took the plane: `PLANE_TRUE`)
        let mut around = vec![([0.0f32; 3], false); planes.len()];
        const AROUND: [(i32, i32); 5] = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
        let at_column = |x: i32, z: i32| (x + 1 + w * (z + 1)) as usize;
        for z in 0..16i32 {
            for x in 0..16i32 {
                let mut y0 = 0i32;
                let mut y1 = 16i32;
                let moved = sh.displaced.as_ref().is_some_and(|m| {
                    AROUND.iter().any(|&(dx, dz)| m.moved((lo.x + x + dx + 1 + w * (lo.z + z + dz + 1)) as usize))
                });
                if !sh.caving && !moved {
                    let h = h_at(x, z);
                    let mn = h
                        .min(h_at(x - 1, z))
                        .min(h_at(x + 1, z))
                        .min(h_at(x, z - 1))
                        .min(h_at(x, z + 1));
                    y0 = 0.max((mn - lo.y as f64).floor() as i32 - 1);
                    y1 = 16.min((h - lo.y as f64).ceil() as i32 + 1);
                    if sh.over_some {
                        let o = sh.overhangs.as_ref().unwrap();
                        let sf = sh.s as f64;
                        for (dx, dz) in AROUND {
                            let gx = lo.x + x + dx;
                            let gz = lo.z + z + dz;
                            if sh.over_w[(gx + 1 + w * (gz + 1)) as usize] > 0 {
                                let lo_o = self.top_cell(gx, gz) - (o.depth as f64 / sf).floor() as i32;
                                y0 = 0.max(y0.min(lo_o - lo.y - 1));
                            }
                        }
                    }
                }
                for y in y0..y1 {
                    if b[(x + 16 * y + 256 * z) as usize] == 0 {
                        continue;
                    }
                    let ex = occ(&mut apron, x + 1, y, z) == 0;
                    let wx = occ(&mut apron, x - 1, y, z) == 0;
                    let up = occ(&mut apron, x, y + 1, z) == 0;
                    let dn = occ(&mut apron, x, y - 1, z) == 0;
                    let nz = occ(&mut apron, x, y, z + 1) == 0;
                    let sz = occ(&mut apron, x, y, z - 1) == 0;
                    if !(ex || wx || up || dn || nz || sz) {
                        continue;
                    }
                    let yy = (lo.y + y) as f64;
                    let hollow_side = (sh.caving || sh.over_here || moved)
                        && ((moved && yy >= h_at(x, z))
                            || (ex && yy < h_at(x + 1, z))
                            || (wx && yy < h_at(x - 1, z))
                            || (up && yy + 1.0 < h_at(x, z))
                            || (dn && yy - 1.0 < h_at(x, z))
                            || (nz && yy < h_at(x, z + 1))
                            || (sz && yy < h_at(x, z - 1)));
                    let (mut gx, mut gy, mut gz) = (0.0f64, 0.0f64, 0.0f64);
                    // (the displaced surface's plane about its block of 2³ cells, where the rules act: read once)
                    let plane = displaced.as_ref().filter(|_| moved).and_then(|(rules, relief)| {
                        let block = [x >> 1, y >> 1, z >> 1];
                        if let Some(m) = sh.displaced.as_ref().filter(|m| m.level(at_column(lo.x + 2 * block[0] + 1, lo.z + 2 * block[2] + 1)).is_some()) {
                            return *planes[(block[0] + 8 * block[1] + 64 * block[2]) as usize].get_or_insert_with(|| Some(Some(self.level_normal(m, lo, block))));
                        }
                        let corner = [sh.ox + (lo.x + 2 * block[0] + 1) * sh.s, (self.y_base + lo.y + 2 * block[1] + 1) * sh.s, sh.oz + (lo.z + 2 * block[2] + 1) * sh.s];
                        *planes[(block[0] + 8 * block[1] + 64 * block[2]) as usize]
                            .get_or_insert_with(|| rules.weights_at(corner[0], corner[2], sh.s).map(|_| rules.normal(relief, corner, sh.s)))
                    });
                    if !hollow_side && plane.is_none() {
                        gx = -(h_at(x + 1, z) - h_at(x - 1, z)) * 0.5;
                        gy = 1.0;
                        gz = -(h_at(x, z + 1) - h_at(x, z - 1)) * 0.5;
                    } else {
                        // (not for a cell open to a side that plane does not face: a fissure's far wall)
                        let mut told = false;
                        if let Some(Some(n)) = plane {
                            let open = [(ex, wx), (up, dn), (nz, sz)].map(|(a, b)| a as i32 as f64 - b as i32 as f64);
                            if open == [0.0; 3] || n[0] * open[0] + n[1] * open[1] + n[2] * open[2] > 0.0 {
                                (gx, gy, gz) = (n[0], n[1], n[2]);
                                told = true;
                            }
                        }
                        let mut near = [0.0f64; 3];
                        for dz in -1..=1 {
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    if (dx == 0 && dy == 0 && dz == 0)
                                        || occ(&mut apron, x + dx, y + dy, z + dz) == 0
                                    {
                                        continue;
                                    }
                                    let d = (dx * dx + dy * dy + dz * dz) as f64;
                                    near[0] -= dx as f64 / d;
                                    near[1] -= dy as f64 / d;
                                    near[2] -= dz as f64 / d;
                                }
                            }
                        }
                        if !told {
                            [gx, gy, gz] = near;
                        }
                        if let Some((way, planed)) = around.get_mut(((x >> 1) + 8 * (y >> 1) + 64 * (z >> 1)) as usize) {
                            let l = hypot3(near[0], near[1], near[2]);
                            if l > 1e-4 {
                                (0..3).for_each(|a| way[a] += (near[a] / l) as f32);
                            }
                            *planed |= told;
                        }
                    }
                    let l = hypot3(gx, gy, gz);
                    if l < 1e-6 {
                        continue;
                    }
                    let j = 3 * (((x >> 1) + 8 * (y >> 1) + 64 * (z >> 1)) as usize);
                    sum[j] += (gx / l) as f32;
                    sum[j + 1] += (gy / l) as f32;
                    sum[j + 2] += (gz / l) as f32;
                }
            }
        }
        for (j, (way, _)) in around.iter().enumerate().filter(|a| a.1.1) {
            let Some(Some(Some(n))) = planes[j] else { continue };
            // (not a ground cut from above: its plane is read wide enough, `level_normal`)
            let column = at_column(lo.x + 2 * (j as i32 & 7) + 1, lo.z + 2 * (j as i32 >> 6) + 1);
            let l = hypot3(way[0] as f64, way[1] as f64, way[2] as f64);
            let same = (0..3).map(|a| way[a] as f64 * n[a]).sum::<f64>();
            if l > 1e-4 && same < crate::displacement::PLANE_TRUE * l && sh.displaced.as_ref().is_some_and(|m| m.level(column).is_none()) {
                sum[3 * j..3 * j + 3].copy_from_slice(way);
            }
        }
        for j in 0..512 {
            let [b0, b1] = encode_normal(sum[3 * j], sum[3 * j + 1], sum[3 * j + 2]);
            out[2 * j] = b0;
            out[2 * j + 1] = b1;
        }
        out
    }

    /// Conservative brick-tree node classification returning `(status, span)`.
    /// Status: `0` = empty, `> 0` = uniform material, `-1` = unknown, `-2` = buried cave, `-3` = buried soil/inclusions.
    pub fn surely_with_span(
        &self,
        lo: IVec3,
        hi: IVec3,
        outside: bool,
        inclusions: bool,
    ) -> (i32, [f64; 2]) {
        let sh = &self.shared;
        let w = sh.w as i32;
        let sf = sh.s as f64;
        let over_x0 = (sh.ox + lo.x * sh.s) as f64;
        let over_x1 = (sh.ox + hi.x * sh.s - 1) as f64;
        let over_z0 = (sh.oz + lo.z * sh.s) as f64;
        let over_z1 = (sh.oz + hi.z * sh.s - 1) as f64;
        let over_reach = |y1: f64, floor: f64| -> bool {
            let Some(ref o) = sh.overhangs else {
                return false;
            };
            y1 > floor - o.depth as f64 / sf - 2.0
                && zone_span(&sh.zones, o.zone, over_x0, over_x1, over_z0, over_z1)[1] > 0
        };

        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut step = 0.0f64;
        let mut built_n = 0usize;
        let mut total = 0usize;
        let x0 = (-1).max(lo.x - 1);
        let x1 = (sh.nx as i32).min(hi.x);
        let z0 = (-1).max(lo.z - 1);
        let z1 = (sh.nz as i32).min(hi.z);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let i = (x + 1 + w * (z + 1)) as usize;
                let h = sh.heights[i] as f64;
                total += 1;
                if sh.built.as_ref().is_some_and(|b| b[i] != 0) {
                    built_n += 1;
                }
                if h < h_min {
                    h_min = h;
                }
                if h > h_max {
                    h_max = h;
                }
                if x < x1 {
                    step = step.max((sh.heights[i + 1] as f64 - h).abs());
                }
                if z < z1 {
                    step = step.max((sh.heights[i + sh.w] as f64 - h).abs());
                }
            }
        }
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        let mut r_step = 0.0f64;
        if let Some(ref raws) = sh.raws {
            for z in z0..=z1 {
                for x in x0..=x1 {
                    let i = (x + 1 + w * (z + 1)) as usize;
                    let h = raws[i] as f64;
                    if h < r_min {
                        r_min = h;
                    }
                    if h > r_max {
                        r_max = h;
                    }
                    if x < x1 {
                        r_step = r_step.max((raws[i + 1] as f64 - h).abs());
                    }
                    if z < z1 {
                        r_step = r_step.max((raws[i + sh.w] as f64 - h).abs());
                    }
                }
            }
        }
        let gx0 = sh.ox as f64 + (x0 as f64 - 0.5) * sf - 0.5;
        let gx1 = sh.ox as f64 + (x1 as f64 + 1.5) * sf - 0.5;
        let gz0 = sh.oz as f64 + (z0 as f64 - 0.5) * sf - 0.5;
        let gz1 = sh.oz as f64 + (z1 as f64 + 1.5) * sf - 0.5;
        if let Some(ref grid) = sh.grid {
            let gs = grid_range(grid, gx0, gx1, gz0, gz1);
            let gw = 2.0 * ((gs[1] - gs[0]) / sf).min(gs[2]);
            if sh.raws.is_some() {
                if sh.replaced {
                    r_min = r_min.min(gs[0] / sf);
                    r_max = r_max.max(gs[1] / sf);
                } else {
                    r_min -= gw;
                    r_max += gw;
                }
            } else if sh.replaced {
                h_min = h_min.min(gs[0] / sf);
                h_max = h_max.max(gs[1] / sf);
            } else {
                h_min -= gw;
                h_max += gw;
            }
        }
        if sh.raws.is_some() {
            let pre = r_step
                + if sh.replaced {
                    0.0
                } else {
                    sh.roughness + sh.ripples + sh.undulation + sh.mounds
                } / sf;
            let cs = curves_bound(
                &sh.curves,
                &sh.zones,
                (r_min - pre) * sf,
                (r_max + pre) * sf,
                gx0,
                gx1,
                gz0,
                gz1,
            );
            h_min = h_min.min(cs[0] / sf);
            h_max = h_max.max(cs[1] / sf);
        }
        if !sh.rivers.is_empty() {
            let top = h_max;
            h_min = h_min.min(river_low(&sh.rivers.segs, gx0, gz0, gx1, gz1, top * sf) / sf);
            h_max = h_max.max(river_high(&sh.rivers.segs, gx0, gz0, gx1, gz1, top * sf) / sf);
        }
        // (the relief it may be drawn from, its reach around, at every scale: a node is sure at every finer one)
        if let Some(rules) = &sh.displacement {
            if let Some(a) = rules.reach_over(over_x0, over_x1, over_z0, over_z1) {
                let a = a as f64;
                let [lo, hi] = DisplacedRelief::alone(sh).bounds(gx0 - a, gx1 + a, gz0 - a, gz1 + a);
                let [down, up] = rules.cuts_over(over_x0, over_x1, over_z0, over_z1);
                h_min = h_min.min((lo - down as f64 - 1.0) / sf);
                h_max = h_max.max((hi + up as f64 + 1.0) / sf);
            }
        }
        let pad = (if sh.raws.is_some() && sh.pyramid.is_none() {
            0.0
        } else {
            step
        }) + ((if sh.replaced || sh.raws.is_some() {
            0.0
        } else {
            sh.roughness + sh.ripples + sh.undulation + sh.mounds
        }) + 2.0)
            / sf
            + 1.0
            + sh.snow_top();
        let y0 = (self.y_base + lo.y) as f64;
        let y1 = (self.y_base + hi.y) as f64;
        let span = [h_min - pad, h_max + pad];

        let mut res = if y0 >= h_max + pad {
            0
        } else if y1 > h_min - pad - sh.soil_most {
            if y1 > h_min - pad || built_n > 0 || over_reach(y1, h_min - pad) {
                -1
            } else if let Some(ref cv) = sh.cave {
                let t0 = (h_min - pad - y1) * sf;
                let t1 = (h_max + pad - y0) * sf;
                if t0 > cv.depth {
                    -3
                } else {
                    let l = cv.lift_low(t0.max(0.0), t1, 0.0);
                    let h = cv.lift_high(t0.max(0.0), t1, 1.0);
                    if cv.bound(
                        sh.ox as f64 + ((lo.x + hi.x) as f64 * 0.5) * sf - 0.5,
                        ((y0 + y1) * 0.5) * sf - 0.5,
                        sh.oz as f64 + ((lo.z + hi.z) as f64 * 0.5) * sf - 0.5,
                        ((hi.x - lo.x) as f64 * 0.5) * sf,
                        ((y1 - y0) * 0.5) * sf,
                        ((hi.z - lo.z) as f64 * 0.5) * sf,
                        l,
                        h,
                    ) == 0
                    {
                        -3
                    } else {
                        -1
                    }
                }
            } else {
                -3
            }
        } else {
            let ground = if built_n == 0 && sh.has_under_rules {
                under_bound(
                    &sh.rules,
                    sh.under,
                    (h_min - pad) * sf,
                    (h_max + pad) * sf,
                    over_x0,
                    over_x1,
                    over_z0,
                    over_z1,
                    &sh.zones,
                    y0 * sf,
                    y1 * sf,
                )
            } else {
                sh.under as i32
            };
            let deep = if built_n == 0 {
                ground
            } else if built_n == total {
                sh.pyramid.as_ref().unwrap().1 as i32
            } else {
                -1
            };
            let sure = if built_n == 0 && ground < 0 { -3 } else { deep };
            if over_reach(y1, h_min - pad) {
                -1
            } else if sh.cave.is_none() || (deep < 0 && sure == deep) {
                sure
            } else {
                let cv = sh.cave.as_ref().unwrap();
                let t0 = (h_min - pad - y1) * sf;
                let t1 = (h_max + pad - y0) * sf;
                if t0 > cv.depth {
                    sure
                } else {
                    let l = cv.lift_low(t0.max(0.0), t1, 0.0);
                    let h = cv.lift_high(t0.max(0.0), t1, 1.0);
                    let k = cv.bound(
                        sh.ox as f64 + ((lo.x + hi.x) as f64 * 0.5) * sf - 0.5,
                        ((y0 + y1) * 0.5) * sf - 0.5,
                        sh.oz as f64 + ((lo.z + hi.z) as f64 * 0.5) * sf - 0.5,
                        ((hi.x - lo.x) as f64 * 0.5) * sf,
                        ((y1 - y0) * 0.5) * sf,
                        ((hi.z - lo.z) as f64 * 0.5) * sf,
                        l,
                        h,
                    );
                    if k == 0 {
                        sure
                    } else if outside
                        && cv.closed_over(
                            (sh.ox + lo.x * sh.s) as f64 - CLOSED_MARGIN,
                            (sh.oz + lo.z * sh.s) as f64 - CLOSED_MARGIN,
                            (sh.ox + hi.x * sh.s) as f64 + CLOSED_MARGIN,
                            (sh.oz + hi.z * sh.s) as f64 + CLOSED_MARGIN,
                        )
                    {
                        sure
                    } else {
                        -2
                    }
                }
            }
        };

        if res > 0 && inclusions {
            if let Some(ref incs) = sh.inclusions {
                if incs.hosts[res as usize] != 0 {
                    let mut cache = InclusionCache::new();
                    if inclusions_touch(
                        incs,
                        sh.inclusion_zones(),
                        &mut cache,
                        (sh.ox + lo.x * sh.s) as f64,
                        ((self.y_base + lo.y) * sh.s) as f64,
                        (sh.oz + lo.z * sh.s) as f64,
                        (sh.ox + hi.x * sh.s) as f64,
                        ((self.y_base + hi.y) * sh.s) as f64,
                        (sh.oz + hi.z * sh.s) as f64,
                        Some(res as u8),
                    ) {
                        res = -3;
                    }
                }
            }
        }
        (res, span)
    }

    pub fn surely(&self, lo: IVec3, hi: IVec3, outside: bool, inclusions: bool) -> i32 {
        self.surely_with_span(lo, hi, outside, inclusions).0
    }

    /// A brick where the displacement changed the relief: all empty, all of the rock under the relief's layers (where it is wholly over the
    /// relief, or wholly under its layers), or either (-1). `i`: its tile.
    fn classify_moved(&self, m: &MovedRows, i: usize, lo: IVec3, hi: IVec3) -> i32 {
        let sh = &self.shared;
        if hi.y - lo.y > 16 || lo.y & 15 != 0 || sh.caving || sh.over_some || sh.cell_masks.is_some() || sh.built_here {
            return -1;
        }
        match m.rows.get(((lo.y >> 4) - m.first) as usize) {
            Some(0) if sh.snow_top() <= 0.0 => 0,
            Some(1) => {
                let top = (hi.y - 1) as f64;
                let (under, bottom) = if sh.layered {
                    (self.under_b.as_ref().unwrap()[i] as i32, self.bot_lo.as_ref().unwrap()[i])
                } else {
                    (sh.under as i32, self.low[i] as f64 - sh.soil_depth)
                };
                if under > 0 && (lo.y as f64 >= self.high[i] as f64 + sh.added_surface() || top < bottom) { under } else { -1 }
            }
            _ => -1,
        }
    }

    fn classify0(&self, lo: IVec3, hi: IVec3) -> i32 {
        let sh = &self.shared;
        let i = ((lo.x >> 4) as usize) + self.bx * ((lo.z >> 4) as usize);
        let top = (hi.y - 1) as f64;
        let lo_y = lo.y as f64;
        let hi_f = self.high[i] as f64;
        let lo_f = self.low[i] as f64;
        if let Some(m) = self.moved_b.as_ref().and_then(|m| m[i].as_ref()) {
            if hi.y >= m.span[0] && lo_y < m.span[1] as f64 + sh.snow_top() {
                return self.classify_moved(m, i, lo, hi);
            }
        }
        if lo_y >= hi_f {
            return if lo_y < hi_f + sh.snow_top() { -1 } else { 0 };
        }
        if sh.caving {
            let k = self.cave_box(lo.x, hi.x, lo.y, hi.y, lo.z, hi.z, None);
            if k == 1 {
                return 0;
            }
            if k != 0 {
                return -1;
            }
        }
        if let (Some(ol), Some(oh)) = (self.over_lo_b.as_ref(), self.over_hi_b.as_ref()) {
            if ol[i] <= top && lo_y <= oh[i] {
                return -1;
            }
        }
        let snow_pad = if sh.lying.as_ref().is_some_and(|l| l.depth() > 0.0) {
            1.0
        } else {
            0.0
        };
        if top >= lo_f - snow_pad {
            return -1;
        }
        if sh.built.is_some() && self.built_b[i] != 0 {
            return if self.built_b[i] == 1 {
                sh.pyramid.as_ref().unwrap().1 as i32
            } else {
                -1
            };
        }
        if !sh.layered {
            if top < lo_f - sh.soil_depth {
                return sh.under as i32;
            }
            if sh.surface == sh.under && sh.soil == 0 && !sh.varied {
                return sh.under as i32;
            }
            if top < lo_f - sh.surface_depth {
                return if sh.soil != 0 && self.plain[i] != 0 && lo_y >= hi_f - sh.soil_depth {
                    sh.soil as i32
                } else if sh.soil != 0 {
                    -1
                } else {
                    sh.under as i32
                };
            }
            return if self.plain[i] != 0 && lo_y >= hi_f - sh.surface_depth {
                sh.surface as i32
            } else {
                -1
            };
        }
        if top < self.bot_lo.as_ref().unwrap()[i] {
            return self.under_b.as_ref().unwrap()[i] as i32;
        }
        if top < lo_f - sh.surface_depth {
            let sb = self.soil_b.as_ref().unwrap()[i];
            return if sb > 0 && lo_y >= self.bot_hi.as_ref().unwrap()[i] {
                sb as i32
            } else {
                -1
            };
        }
        let tb = self.top_b.as_ref().unwrap()[i];
        if tb >= 0 && lo_y >= hi_f - sh.surface_depth {
            tb as i32
        } else {
            -1
        }
    }

    fn apply_inclusions_fill(&self, lo: IVec3, hi: IVec3, b: &mut [u8; BRICK_CELLS], parts: &[i32], n: usize) {
        let sh = &self.shared;
        let incs = sh.inclusions.as_ref().unwrap();
        let s2 = 2 * sh.s;
        let mut xa = hi.x;
        let mut xb = lo.x - 1;
        let mut ya = hi.y;
        let mut yb = lo.y - 1;
        let mut za = hi.z;
        let mut zb = lo.z - 1;
        for t in 0..n {
            let o = PART_WORDS * t;
            let reach = ((parts[o + 3] as u32 >> 13) & 8191) as i32;
            xa = xa.min((parts[o] - reach - sh.s - 2 * sh.ox).div_euclid(s2));
            xb = xb.max((parts[o] + reach - sh.s - 2 * sh.ox + s2 - 1).div_euclid(s2));
            ya = ya.min((parts[o + 1] - reach - sh.s - 2 * self.y_base * sh.s).div_euclid(s2));
            yb = yb.max(
                (parts[o + 1] + reach - sh.s - 2 * self.y_base * sh.s + s2 - 1).div_euclid(s2),
            );
            za = za.min((parts[o + 2] - reach - sh.s - 2 * sh.oz).div_euclid(s2));
            zb = zb.max((parts[o + 2] + reach - sh.s - 2 * sh.oz + s2 - 1).div_euclid(s2));
        }
        xa = xa.max(lo.x);
        xb = xb.min(hi.x - 1);
        ya = ya.max(lo.y);
        yb = yb.min(hi.y - 1);
        za = za.max(lo.z);
        zb = zb.min(hi.z - 1);
        for z in za..=zb {
            for x in xa..=xb {
                let ys = self.column[x as usize + sh.nx * z as usize] as f64 - sh.surface_depth;
                let px = 2 * (sh.ox + x * sh.s) + sh.s;
                let pz = 2 * (sh.oz + z * sh.s) + sh.s;
                for y in ya..=yb {
                    let i = (x & 15) as usize + 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                    let m0 = b[i];
                    if m0 == 0 || incs.hosts[m0 as usize] == 0 {
                        continue;
                    }
                    b[i] = inclusion_at(
                        incs,
                        parts,
                        n,
                        m0,
                        (y as f64) < ys,
                        px,
                        2 * (self.y_base + y) * sh.s + sh.s,
                        pz,
                    );
                }
            }
        }
    }
}

impl VoxelGenerator for TerrainGenerator {
    fn at(&self, x: i32, y: i32, z: i32) -> u8 {
        let sh = &self.shared;
        let k = x as usize + sh.nx * z as usize;
        let h = self.column[k] as f64;
        let yf = y as f64;
        if let Some(e) = sh.edges(k) {
            let ay = self.y_base + y;
            if e.iter().take_while(|&&at| at <= ay).count() & 1 != 0 {
                let top = e[e.len() - 1];
                return match &sh.lying {
                    Some(lying) if ay >= top && (ay as f64) < top as f64 + sh.snow_cells(k) => lying.matter(),
                    _ => 0,
                };
            }
            if yf >= h {
                return sh.added_at(k, y, h, ay);
            }
        } else if yf >= h {
            return if let Some(ref lying) = sh.lying {
                if yf < h + sh.snow_cells(k) {
                    lying.matter()
                } else {
                    0
                }
            } else {
                0
            };
        }
        if sh.caving && self.hollow_cell(k, x, y, z) {
            return 0;
        }
        if sh.over_some {
            let wt = sh.over_w[(x + 1 + sh.w as i32 * (z + 1)) as usize];
            if wt > 0 && self.over_at(x, y, z, wt) {
                return 0;
            }
        }
        if let Some(ref lying) = sh.lying {
            if y == h.ceil() as i32 - 1 && sh.edges(k).is_none() {
                let t = sh.snow_cells(k);
                if t > 0.0 && (h + t).ceil() == h.ceil() {
                    return lying.matter();
                }
            }
        }
        let m0 = sh.matter_at(k, y, h, self.y_base + y);
        if sh.inc_here {
            let incs = sh.inclusions.as_ref().unwrap();
            if incs.hosts[m0 as usize] != 0 {
                let bx0 = x & !15;
                let by0 = y & !15;
                let bz0 = z & !15;
                let mut cache = InclusionCache::new();
                let mut parts = Vec::new();
                let n = parts_in(
                    incs,
                    sh.inclusion_zones(),
                    &mut cache,
                    sh.s,
                    (sh.ox + bx0 * sh.s) as f64,
                    ((self.y_base + by0) * sh.s) as f64,
                    (sh.oz + bz0 * sh.s) as f64,
                    (sh.ox + (bx0 + 16) * sh.s) as f64,
                    ((self.y_base + by0 + 16) * sh.s) as f64,
                    (sh.oz + (bz0 + 16) * sh.s) as f64,
                    &mut parts,
                    None,
                );
                if n > 0 {
                    return inclusion_at(
                        incs,
                        &parts,
                        n,
                        m0,
                        yf < h - sh.surface_depth,
                        2 * (sh.ox + x * sh.s) + sh.s,
                        2 * (self.y_base + y) * sh.s + sh.s,
                        2 * (sh.oz + z * sh.s) + sh.s,
                    );
                }
            }
        }
        m0
    }

    fn classify(&self, lo: IVec3, hi: IVec3) -> i16 {
        let k = self.classify0(lo, hi);
        let sh = &self.shared;
        if sh.inc_here && k > 0 {
            let incs = sh.inclusions.as_ref().unwrap();
            if incs.hosts[k as usize] != 0 {
                let mut cache = InclusionCache::new();
                let mut parts = Vec::new();
                let n = parts_in(
                    incs,
                    sh.inclusion_zones(),
                    &mut cache,
                    sh.s,
                    (sh.ox + lo.x * sh.s) as f64,
                    ((self.y_base + lo.y) * sh.s) as f64,
                    (sh.oz + lo.z * sh.s) as f64,
                    (sh.ox + hi.x * sh.s) as f64,
                    ((self.y_base + hi.y) * sh.s) as f64,
                    (sh.oz + hi.z * sh.s) as f64,
                    &mut parts,
                    Some(k as u8),
                );
                if n > 0 {
                    return -1;
                }
            }
        }
        k as i16
    }

    fn fill(&self, lo: IVec3, hi: IVec3, b: &mut [u8; BRICK_CELLS]) -> u32 {
        let sh = &self.shared;
        let sf = sh.s as f64;
        // Fast path: uniform brick modified only by inclusions.
        if sh.inc_here {
            let k0 = self.classify0(lo, hi);
            if k0 > 0 {
                let m = k0 as u8;
                let incs = sh.inclusions.as_ref().unwrap();
                if incs.hosts[m as usize] != 0 {
                    let dx = (hi.x - lo.x) as usize;
                    for z in lo.z..hi.z {
                        for y in lo.y..hi.y {
                            let start =
                                (lo.x & 15) as usize + 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                            b[start..start + dx].fill(m);
                        }
                    }
                    let mut cache = InclusionCache::new();
                    let mut parts = Vec::new();
                    let n = parts_in(
                        incs,
                        sh.inclusion_zones(),
                        &mut cache,
                        sh.s,
                        (sh.ox + lo.x * sh.s) as f64,
                        ((self.y_base + lo.y) * sh.s) as f64,
                        (sh.oz + lo.z * sh.s) as f64,
                        (sh.ox + hi.x * sh.s) as f64,
                        ((self.y_base + hi.y) * sh.s) as f64,
                        (sh.oz + hi.z * sh.s) as f64,
                        &mut parts,
                        Some(m),
                    );
                    if n > 0 {
                        self.apply_inclusions_fill(lo, hi, b, &parts, n);
                    }
                    return ((hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z)) as u32;
                }
            }
        }

        let aligned = sh.s == 1
            && sh.ox % CAVE_STEP == 0
            && self.y_base % CAVE_STEP == 0
            && sh.oz % CAVE_STEP == 0;
        let mut scratch = if sh.caving {
            Some(CaveBlockScratch::new())
        } else {
            None
        };
        let mut n = 0u32;

        let mut z0 = lo.z;
        while z0 < hi.z {
            let z1 = (z0 + CAVE_STEP).min(hi.z);
            let mut y0 = lo.y;
            while y0 < hi.y {
                let y1 = (y0 + CAVE_STEP).min(hi.y);
                let mut x0 = lo.x;
                while x0 < hi.x {
                    let x1 = (x0 + CAVE_STEP).min(hi.x);
                    let k = if sh.caving {
                        self.cave_box(x0, x1, y0, y1, z0, z1, scratch.as_mut())
                    } else {
                        0
                    };
                    if k == 1 {
                        x0 += CAVE_STEP;
                        continue;
                    }
                    let lattice = k == -1
                        && aligned
                        && x1 - x0 == CAVE_STEP
                        && y1 - y0 == CAVE_STEP
                        && z1 - z0 == CAVE_STEP;
                    if lattice {
                        sh.cave
                            .as_ref()
                            .unwrap()
                            .block_fields(scratch.as_mut().unwrap());
                    }
                    if k == 0 {
                        let mut bot = f64::INFINITY;
                        let mut some = false;
                        let mut u: i32 = sh.under as i32;
                        if !sh.layered {
                            for z in z0..z1 {
                                for x in x0..x1 {
                                    let c = x as usize + sh.nx * z as usize;
                                    bot = bot.min(self.column[c] as f64);
                                    if sh.built_here && sh.built_at_col(c) {
                                        some = true;
                                    }
                                }
                            }
                            bot -= sh.soil_depth;
                        } else {
                            u = -2;
                            for z in z0..z1 {
                                for x in x0..x1 {
                                    let c = x as usize + sh.nx * z as usize;
                                    bot = bot
                                        .min(self.column[c] as f64 - sh.depths.as_ref().unwrap()[c]);
                                    if sh.built_here && sh.built_at_col(c) {
                                        some = true;
                                    }
                                    let has_cm = sh.cell_masks.as_ref().is_some_and(|cm| cm[c] != 0);
                                    let uc = sh.unders.as_ref().unwrap()[c] as i32;
                                    u = if has_cm {
                                        -1
                                    } else if u == -2 || u == uc {
                                        uc
                                    } else {
                                        -1
                                    };
                                }
                            }
                        }
                        if ((y1 - 1) as f64) < bot && !some && u >= 0 {
                            let fill_m = u as u8;
                            let dx = (x1 - x0) as usize;
                            for z in z0..z1 {
                                for y in y0..y1 {
                                    let r = 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                                    let start = r + (x0 & 15) as usize;
                                    b[start..start + dx].fill(fill_m);
                                }
                            }
                            n += ((x1 - x0) * (y1 - y0) * (z1 - z0)) as u32;
                            x0 += CAVE_STEP;
                            continue;
                        }
                    }

                    for z in z0..z1 {
                        for x in x0..x1 {
                            let c = x as usize + sh.nx * z as usize;
                            let h = self.column[c] as f64;
                            let top = sh.tops[c];
                            let sc = if sh.layered {
                                sh.soils.as_ref().unwrap()[c]
                            } else if top == sh.surface {
                                sh.soil
                            } else {
                                0
                            };
                            let uc = if sh.layered {
                                sh.unders.as_ref().unwrap()[c]
                            } else {
                                sh.under
                            };
                            let ys = h - sh.surface_depth;
                            let yl = if sc != 0 {
                                h - if sh.layered {
                                    sh.depths.as_ref().unwrap()[c]
                                } else {
                                    sh.soil_depth
                                }
                            } else {
                                f64::INFINITY
                            };
                            let pyr = sh.built_here && sh.built_at_col(c);
                            let by_cells = sh.cell_masks.as_ref().is_some_and(|cm| cm[c] != 0);
                            if k == 0 && !pyr {
                                let mut i = (x & 15) as usize
                                    + 16 * (y0 & 15) as usize
                                    + 256 * (z & 15) as usize;
                                let mut y = y0;
                                if by_cells {
                                    while y < y1
                                        && (y as f64) < h
                                        && (y as f64) < ys
                                        && (y as f64) < yl
                                    {
                                        let (m, run) = sh.cell_run(c, self.y_base + y);
                                        let mut j = 0;
                                        while j < run
                                            && y < y1
                                            && (y as f64) < h
                                            && (y as f64) < ys
                                            && (y as f64) < yl
                                        {
                                            b[i] = m;
                                            j += 1;
                                            y += 1;
                                            i += 16;
                                        }
                                    }
                                }
                                while y < y1 && (y as f64) < h {
                                    let yf = y as f64;
                                    b[i] = if yf >= ys {
                                        top
                                    } else if yf >= yl {
                                        sc
                                    } else if by_cells {
                                        sh.cell_run(c, self.y_base + y).0
                                    } else {
                                        uc
                                    };
                                    y += 1;
                                    i += 16;
                                }
                                n += (y - y0) as u32;
                                continue;
                            }
                            let mut y = y0;
                            while y < y1 && (y as f64) < h {
                                if k != 0 {
                                    let is_cave = if lattice {
                                        let cv = sh.cave.as_ref().unwrap();
                                        let t = (self.rel[c] as f64 - y as f64) * sf;
                                        if t > 0.0 && t <= cv.depth {
                                            let v_idx = (x - x0) as usize
                                                + CAVE_STEP as usize
                                                    * ((y - y0) as usize
                                                        + CAVE_STEP as usize * (z - z0) as usize);
                                            cv.in_block(
                                                scratch.as_ref().unwrap(),
                                                v_idx,
                                                cv.lift(t, sh.fracs[c] as f64),
                                            )
                                        } else {
                                            false
                                        }
                                    } else {
                                        self.hollow_cell(c, x, y, z)
                                    };
                                    if is_cave {
                                        y += 1;
                                        continue;
                                    }
                                }
                                let yf = y as f64;
                                let idx = (x & 15) as usize
                                    + 16 * (y & 15) as usize
                                    + 256 * (z & 15) as usize;
                                b[idx] = if pyr {
                                    sh.pyramid.as_ref().unwrap().1
                                } else if yf >= ys {
                                    top
                                } else if yf >= yl {
                                    sc
                                } else if by_cells {
                                    sh.cell_run(c, self.y_base + y).0
                                } else {
                                    uc
                                };
                                n += 1;
                                y += 1;
                            }
                        }
                    }
                    x0 += CAVE_STEP;
                }
                y0 += CAVE_STEP;
            }
            z0 += CAVE_STEP;
        }

        // The displacement: what it takes away of the relief, what it adds over it.
        if sh.displaced.is_some() {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let c = x as usize + sh.nx * z as usize;
                    let Some(e) = sh.edges(c) else { continue };
                    // (the relief's first empty cell)
                    let h = (self.column[c] as f64).ceil().clamp(lo.y as f64, hi.y as f64) as i32;
                    let at = |y: i32| (x & 15) as usize + 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                    let mut k = e.partition_point(|&at| at <= self.y_base + lo.y);
                    let mut y = lo.y;
                    while y < hi.y {
                        let end = e.get(k).map_or(hi.y, |&at| (at - self.y_base).min(hi.y));
                        if k & 1 != 0 {
                            for y in y..end.min(h) {
                                let b = &mut b[at(y)];
                                n -= (*b != 0) as u32;
                                *b = 0;
                            }
                        } else {
                            for y in y.max(h)..end {
                                if b[at(y)] == 0 {
                                    b[at(y)] = sh.added_at(c, y, self.column[c] as f64, self.y_base + y);
                                    n += 1;
                                }
                            }
                        }
                        y = end;
                        k += 1;
                    }
                }
            }
        }

        if sh.inc_here {
            let incs = sh.inclusions.as_ref().unwrap();
            let mut cache = InclusionCache::new();
            let mut parts = Vec::new();
            let np = parts_in(
                incs,
                sh.inclusion_zones(),
                &mut cache,
                sh.s,
                (sh.ox + lo.x * sh.s) as f64,
                ((self.y_base + lo.y) * sh.s) as f64,
                (sh.oz + lo.z * sh.s) as f64,
                (sh.ox + hi.x * sh.s) as f64,
                ((self.y_base + hi.y) * sh.s) as f64,
                (sh.oz + hi.z * sh.s) as f64,
                &mut parts,
                None,
            );
            if np > 0 {
                self.apply_inclusions_fill(lo, hi, b, &parts, np);
            }
        }

        if sh.over_some {
            let o = sh.overhangs.as_ref().unwrap();
            let half = (sh.s - 1) >> 1;
            let w = sh.w as i32;
            let mut caches: [OverhangOctaveCache; 3] = Default::default();
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let wt = sh.over_w[(x + 1 + w * (z + 1)) as usize];
                    if wt == 0 {
                        continue;
                    }
                    let tc = self.top_cell(x, z);
                    let o_lo = tc - (o.depth as f64 / sf).floor() as i32;
                    let o_hi = tc - (o.top as f64 / sf).ceil() as i32;
                    let y_start = lo.y.max(o_lo);
                    let y_end = hi.y.min(o_hi + 1);
                    for y in y_start..y_end {
                        let i =
                            (x & 15) as usize + 16 * (y & 15) as usize + 256 * (z & 15) as usize;
                        if b[i] != 0
                            && overhang_carves_cached(
                                o,
                                wt,
                                tc - y,
                                sh.s,
                                sh.ox + x * sh.s + half,
                                (self.y_base + y) * sh.s + half,
                                sh.oz + z * sh.s + half,
                                &mut caches,
                            )
                        {
                            b[i] = 0;
                            n -= 1;
                        }
                    }
                }
            }
        }

        if let Some(ref lying) = sh.lying {
            let depth = lying.depth();
            if depth > 0.0 {
                let matter = lying.matter();
                let floor = lying.floor();
                let floor_bits = lying.floor_bits();
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let c = x as usize + sh.nx * z as usize;
                        let h = match sh.edges(c) {
                            Some(e) => (e[e.len() - 1] - self.y_base) as f64,
                            None => self.column[c] as f64,
                        };
                        let t = (depth * sh.snow_share_at(c, floor, floor_bits)) / sf;
                        if t <= 0.0 {
                            continue;
                        }
                        let y_start = lo.y.max(h.ceil() as i32);
                        let y_end = hi.y.min((h + t).ceil() as i32);
                        for y in y_start..y_end {
                            let i = (x & 15) as usize
                                + 16 * (y & 15) as usize
                                + 256 * (z & 15) as usize;
                            b[i] = matter;
                            n += 1;
                        }
                        let y_top = h.ceil() as i32 - 1;
                        if (h + t).ceil() == h.ceil() && y_top >= lo.y && y_top < hi.y {
                            let i = (x & 15) as usize
                                + 16 * (y_top & 15) as usize
                                + 256 * (z & 15) as usize;
                            if b[i] != 0 {
                                b[i] = matter;
                            }
                        }
                    }
                }
            }
        }

        n
    }
}

/// Compile terrain inclusions after making any slope zones from the terrain relief.
pub fn terrain_inclusions(
    p: &TerrainParams,
    palette: &Palette,
    seed: i32,
) -> Result<Option<Inclusions>, SceneError> {
    if p.inclusions.is_none() {
        return Ok(None);
    }
    let empty_prefabs = FxHashMap::default();
    let mut ctx = GeneratorContext::simple(seed, palette, "sand", &empty_prefabs);
    ctx.tree = true;
    let tg = TerrainGenerator::new(p, [1, 1, 1], &ctx)?;
    Ok(tg.inclusions().cloned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A river's points as the card has them, many kilometres from the origin: whole voxels, their parts apart, the second from the first.
    #[test]
    fn far_river_points_keep_their_parts() {
        let points = vec![[1_600_000.625, -1_638_400.375, 900.0], [1_600_512.25, -1_638_100.5, 850.0]];
        let river = RiverParams { points: points.clone(), width: None, bank: None, bed: None, levee: None, crest: None };
        let set = RiverSet::build(Some(&[river]), |_| Ok(1)).unwrap();
        let s = set.gpu_segments()[0];
        let part = |v: u32| v as f64 / 65_536.0;
        let first = [s.x0 as f64 + part(s.part & 0xffff), s.z0 as f64 + part(s.part >> 16)];
        for k in 0..2 {
            assert!((first[k] - points[0][k]).abs() < 2e-5, "{first:?}");
            assert!((first[k] + [s.dx, s.dz][k] as f64 - points[1][k]).abs() < 1e-4);
        }
    }
}
