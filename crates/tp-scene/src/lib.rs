//! OS-agnostic scene format, loader, validator, procedural generators, and terrain scatter
//! for `toopetit-rs` (`wasm32`-ready).

#[cfg(not(target_arch = "wasm32"))]
pub mod background;
pub mod asset;
pub mod craters;
pub mod curves;
pub mod displacement;
pub mod error;
pub mod fields;
pub mod format;
pub mod fresh_water;
pub mod fronds;
pub mod geometry;
pub mod guides;
pub mod heightmap;
pub mod inclusions;
pub mod light;
pub mod loader;
pub mod map_tiles;
pub mod models;
pub mod plants;
pub mod prefab;
pub mod procedural;
pub mod relief_curves;
pub mod scatter;
pub mod splat;
pub mod style;
mod tile_table;
pub mod tiling;
pub mod tufts;
pub mod vehicles;
pub mod weather;
pub mod zones;

pub use asset::{AssetSource, MemoryAssetSource};
#[cfg(not(target_arch = "wasm32"))]
pub use asset::FsAssetSource;

pub use craters::{
    ACROSS, CARVE_BATCH, CarveResult, CarveTask, Crater, CraterForm, CraterShape, Craters, INSIDE,
    OUTSIDE, box_kind, brick_sum, carve_bricks, make_crater, reach_of,
};
pub use error::SceneError;
pub use format::{
    AroundSpec, AttachToSpec, CameraSpec, Clearing, ClusterSpec, ColorBlendSpec, EnvironmentSpec,
    FineRuleSpec, GeneratorParams, GeneratorPrefab, GeneratorSpec, GrassSpec, ObjectMode,
    PhysicsSettings, PlaceMode, Placement, PlayerSpec, Prefab, PrefabLibrary, ResolvedGrids,
    SCENE_FORMAT, SceneAction, SceneAttachment, SceneDescription, SceneEntry, SceneFluid,
    SceneObject, ScenePaintEntry, ScenePaletteItem, SceneView, SceneWater, SmoothSpec, SplatSpec,
    TerrainSpec, ViewTarget, WalkSpec, WorldSettings,
};
pub use fronds::{
    ANCHOR_WORDS, FOLIAGE_DEFAULTS, FOLIAGE_ROWS, FROND_SHAPES, FROND_TILE, FoliageLook,
    FoliageTables, FrondShape, LeafKind, draw_frond, foliage_seed, foliage_tables, pack_anchors,
    validate_foliage,
};
pub use geometry::{
    CompiledGeometry, DocumentAnchor, DocumentBounds, ObjectDocument, VoxelOverride,
    compile_geometry, design_root, geometry_size, validate_geometry,
};
pub use fresh_water::{FreshWater, Lake, River, WaterMap};
pub use map_tiles::{Given, GivenRelief, MapTiles, NodeTiles, ReliefTile, TILE_BORDER, TILE_NODES, TILE_SIDE, TILE_WORDS, TileAt, ZONE_BYTES, ZONE_SIDE, ZONE_SLACK, ZONE_STRIDE};
pub use heightmap::{HeightGrid, HeightmapMode, HeightmapSpec, build_height_grid, grid_at, grid_range, shared_height_grid};
pub use inclusions::{
    CompiledInclusion, InclusionCache, InclusionShape, InclusionSpec, Inclusions, PART_WORDS,
    build_inclusions, inclusion_at, inclusions_touch, parts_in,
};
pub use light::{SceneLight, SceneTone, ToneCurve, WaterLook};
pub use loader::{
    AnchorFrame, BuiltObject, LoadedScene, VolumeCache, WEATHER_PRESETS, apply_paints, apply_scene_palette,
    build_scene_objects, document_anchors, materialize_all, scatter_exclusions, terrain_carves, list_scenes, load_scene, load_scene_with, mate_pose,
    object_generator,
    resolve_grids, scene_fingerprint, validate_scene, validate_terrain,
};
pub use plants::{Contact, ContactRule};
pub use prefab::{CompiledPrefab, Part, PartAxis, PartRepeat, PartShape, PartsPrefab, compile_prefab, prefab_size, scale_prefab};
pub use procedural::{
    BUILT_IN_GENERATORS, BuiltGenerator, CaveField, CaveParams, GeneratorContext, GpuRiverSegment,
    GpuSurfaceRule, OverhangSpec, Overhangs, PyramidParams, RIVER_STRIDE, RULE_WORDS, RiverParams,
    ReliefParts, RiverSet, SharedSnow, SnowCover, SurfaceRule, SurfaceRuleSpec, TerrainGenerator, TerrainParams,
    TreeGenerator, TreeParams, create_generator, generator_default_size, is_known_generator,
    is_scalable_generator, pyramid_at, terrain_inclusions,
};
pub use relief_curves::{CurveSpec, ReliefCurve, build_relief_curves, curve_at, curves_at, curves_bound};
pub use scatter::{
    CHUNK_METRES, CHUNK_SIZE, Carve, CarveRanges, ColumnRuns, Cratered, DeeperColumn, LEAN_UNIT, MAX_COLUMN,
    Plant, RegionInstance, STAMP_MOST, ScatterInstance, TerrainChunkJob, Turn, Unstamped, VariantCells, VariantGrid,
    carve_ranges, column_runs, cover_chance, cover_entries, cover_nibbles, cover_of_node,
    place_on_surface, scatter_mix,
};
pub use splat::{SplatHalo, SplatLook, SplatMap, SplatShore};
pub use style::{
    ImageStyle, PaletteChoice, StyleChoice, StyleOverride, bayer, is_valid_preset, named_palette,
    neutral_style, oklab, palette_colors, quantize, resolve_style, validate_style,
};
pub use tufts::{
    DrawnTile, TUFT_CELL, TUFT_DEFAULTS, TUFT_NONE, TUFT_PROFILES, TUFT_ROWS, TUFT_SPECIES,
    TUFT_TILE, TileCanvas, TuftHeads, TuftLook, TuftMap, TuftProfile, TuftSpecies, TuftTables,
    draw_tuft, linear_to_srgb_u8, srgb_u8_to_linear, tile_rand, tuft_mips, tuft_tables,
    validate_tufts,
};
pub use zones::{
    GpuZoneHead, ZoneGridSpec, ZoneMaps, ZoneSlopeSpec, ZoneSpec, build_zone_maps, in_zone,
    make_slope_zones, zone_bound, zone_chance, zone_span, zone_value, zone_weight,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tp_math::IVec3;
    use tp_voxel::{Palette, SparseVolume};

    #[test]
    fn memory_scene_load_and_validate() {
        let mut src = MemoryAssetSource::new();
        src.insert_text(
            "minimal.json",
            r#"{
              "format": "voxel-scene/1",
              "seed": 42,
              "objects": [
                {
                  "id": "block",
                  "mode": "STATIC",
                  "material": "stone",
                  "generator": { "type": "solid", "params": { "material": "stone" } },
                  "dims": [16, 16, 16],
                  "position": [0, 0, 0]
                }
              ]
            }"#,
        );
        let loaded = load_scene("minimal", &src).expect("minimal scene loads");
        let mut objs = build_scene_objects(&loaded).expect("objects build");
        assert_eq!(objs.len(), 1);
        assert_eq!(objs[0].materialize().solid_count, 4096);
    }

    #[test]
    fn tree_generator_produces_wood_foliage_and_anchors() {
        let palette = Palette::new();
        let prefabs = rustc_hash::FxHashMap::default();
        let ctx = GeneratorContext::simple(7, &palette, "wood", &prefabs);
        let tp = TreeParams {
            leader: Some(true),
            ..Default::default()
        };
        let tree = TreeGenerator::new(&tp, [128, 256, 128], &ctx).expect("tree builds");
        assert!(tree.anchors.as_ref().is_some_and(|a| !a.is_empty()));
        let vol = SparseVolume::from_generator(IVec3::new(128, 256, 128), &tree, None);
        assert!(vol.solid_count > 1000);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oracle_lab_fingerprint_matches_exact_aeb5e64f() {
        let scenes_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes_dir.exists() {
            return;
        }
        let src = FsAssetSource::new(scenes_dir);
        let loaded = load_scene("lab", &src).expect("lab scene loads");
        let mut objs = build_scene_objects(&loaded).expect("lab objects build");
        let fp = scene_fingerprint(&mut objs);
        assert_eq!(fp, "aeb5e64f", "lab voxel fingerprint must match TS oracle");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oracle_all_26_scenes_load_and_validate() {
        let scenes_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes_dir.exists() {
            return;
        }
        let src = FsAssetSource::new(scenes_dir);
        let entries = list_scenes(&src).expect("index.json loads");
        assert!(entries.len() >= 25, "expected >= 25 oracle scenes, got {}", entries.len());
        for entry in &entries {
            load_scene(&entry.id, &src).unwrap_or_else(|e| {
                panic!("oracle scene '{}' failed to load/validate: {e}", entry.id);
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oracle_dunes_column_matches_reference() {
        let scenes_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        if !scenes_dir.exists() {
            return;
        }
        let src = FsAssetSource::new(scenes_dir);
        let loaded = load_scene("dunes", &src).expect("dunes loads");
        let t = loaded.description.terrain.clone().expect("dunes has terrain");
        let mut job = TerrainChunkJob::new(
            t,
            loaded.description.seed,
            loaded.description.prefabs.clone(),
            loaded.palette.clone(),
        );
        let vol = job.generate_column(0, 0, 0, 256).expect("dunes column (0,0)");
        assert!(vol.solid_count > 0);
        let node = job.generate_node(0, 0, 0, 0, true).expect("dunes tree node");
        assert!(!matches!(node.content, tp_voxel::NodeContent::Empty));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oracle_demo_and_world_scenes_load_and_validate() {
        let demo_dir = std::path::Path::new(
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/exploration-demo/scenes"),
        );
        if !demo_dir.exists() {
            return;
        }
        let src = FsAssetSource::new(demo_dir);
        for id in ["world", "demo", "demo-load"] {
            let loaded = load_scene(id, &src).unwrap_or_else(|e| {
                panic!("demo oracle scene '{id}' failed to load/validate: {e}");
            });
            assert!(loaded.description.terrain.is_some(), "{id} should have terrain");
            // (with Mixamo's files on this computer, Erika read from her FBX: her actors' parts are objects of the scene)
            if demo_dir.join("models/local/erika-archer.fbx").is_file() && id != "world" {
                let d = &loaded.description;
                let erika = d.model_data.get("erika").expect("Erika read from her FBX");
                let actors = d.actors.as_ref().map_or(0, |a| a.len());
                let parts = d.objects.iter().filter(|o| o.id.contains('/') && o.mode.map(|m| m.as_str()) == Some("KINEMATIC")).count();
                assert!(actors > 0 && parts >= erika.parts.len(), "{id}: {actors} actors, {parts} parts");
                eprintln!("{id}: {actors} actors, {parts} parts, Erika {} parts", erika.parts.len());
            }
        }
    }
}
