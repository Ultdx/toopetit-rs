//! Geometry SDK for `toopetit-rs` (Phase 21 — `engine/sdk/` parity).
//!
//! Provides unit conversion, coordinate frame poses, brick-classified sources, exact best-first
//! occupied bounds, center of mass, footprints, named document anchors & mating, and structured
//! `voxel-report/1` diagnostics. Fully OS-agnostic (`wasm32`-ready).

pub mod anchors;
pub mod bounds;
pub mod frames;
pub mod game;
pub mod report;
pub mod source;
pub mod units;

pub use anchors::{
    Anchor, AnchorGap, AnchorRef, PlacedAnchor, attach_gap, document_anchors, mate_pose,
    placed_anchors,
};
pub use bounds::{
    Bounds, CellBox, CenterOfMass, Footprint, PartFilter, bounds_from_cells, center_of_mass,
    center_of_mass_volume, footprint, footprint_volume, generator_bounds, occupied_bounds,
    source_bounds, volume_bounds,
};
pub use frames::{Pose, compose_pose, relative_pose, yaw};
pub use report::{
    Fix, FixSet, Issue, IssueKind, REPORT_FORMAT, Report, ReportOptions, Severity, SeverityCounts,
    WorldBox, report_document, report_object, report_scene_objects,
};
pub use source::{
    GeneratorSource, MAX_GRID, Matter, VolumeSource, VoxelSource, matter_of, matter_of_volume,
};
pub use units::{
    Unit, VOXEL_SIZE, cell_centre, cell_of, convert, convert_vec3, to_centimeters, to_meters,
    to_voxels,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tp_math::{DQuat, DVec3, IVec3};
    use tp_scene::{
        MemoryAssetSource, ObjectDocument, build_scene_objects, compile_geometry, load_scene,
    };
    use tp_voxel::{Palette, SparseVolume, VoxelGenerator};

    fn parse_doc(val: serde_json::Value) -> ObjectDocument {
        serde_json::from_value(val).expect("valid ObjectDocument JSON")
    }

    #[test]
    fn generator_bounds_matches_bruteforce_scan() {
        let palette = Palette::new();
        let doc = parse_doc(json!({
            "format": "voxel-object",
            "version": 1,
            "bounds": { "min": [0, 0, 0], "max": [64, 48, 64] },
            "root": {
                "op": "union",
                "children": [
                    { "op": "box", "size": [20, 14, 18], "material": "stone", "transform": { "position": [7, 5, 9] } },
                    { "op": "sphere", "radius": 8, "material": "wood", "transform": { "position": [44, 31, 46] } }
                ]
            }
        }));
        let stone = palette.material_index("stone").unwrap();
        let compiled = compile_geometry(&doc, &palette, stone, 1.0, 0, true).unwrap();
        let dims = IVec3::new(64, 48, 64);
        let fast = generator_bounds(&compiled, dims, PartFilter::All, IVec3::ZERO).unwrap();

        // Brute-force scan ground truth.
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    if compiled.at(x, y, z) != 0 {
                        lo[0] = lo[0].min(x);
                        lo[1] = lo[1].min(y);
                        lo[2] = lo[2].min(z);
                        hi[0] = hi[0].max(x + 1);
                        hi[1] = hi[1].max(y + 1);
                        hi[2] = hi[2].max(z + 1);
                    }
                }
            }
        }
        assert_eq!(fast, CellBox { lo, hi });

        // Material-filtered bounds also match volume_bounds.
        let wood = palette.material_index("wood").unwrap();
        let vol = SparseVolume::from_generator(dims, &compiled, None);
        let fast_wood = generator_bounds(&compiled, dims, PartFilter::Material(wood), IVec3::ZERO);
        let vol_wood = volume_bounds(&vol, PartFilter::Material(wood));
        assert_eq!(fast_wood, vol_wood);
    }

    #[test]
    fn mate_pose_achieves_zero_gap_180_axes_0_ups() {
        let target = Anchor {
            position: [3.2, 1.5, -2.7],
            axis: DVec3::new(0.6, 0.8, 0.0).normalize().to_array(),
            up: DVec3::new(-0.8, 0.6, 0.0).normalize().to_array(),
        };
        let mine = Anchor {
            position: [0.4, 0.25, 0.15],
            axis: [0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0],
        };
        let pose = mate_pose(&target, &mine);
        let mated = Anchor {
            position: pose.local_to_world(mine.position),
            axis: pose.direction_to_world(mine.axis),
            up: pose.direction_to_world(mine.up),
        };
        let gap = attach_gap(&target, &mated);
        assert!(gap.distance < 1e-12, "distance gap: {}", gap.distance);
        assert!((gap.axes - 180.0).abs() < 1e-9, "axes gap: {}", gap.axes);
        assert!(gap.ups.abs() < 1e-9, "ups gap: {}", gap.ups);
    }

    #[test]
    fn report_document_detects_overflow_detached_thin_and_bad_anchor() {
        let palette = Palette::new();
        let doc = parse_doc(json!({
            "format": "voxel-object",
            "version": 1,
            "bounds": { "min": [0, 0, 0], "max": [32, 32, 32] },
            "anchors": {
                "bad": { "position": [10, 26, 10], "axis": [0, 1, 0] }
            },
            "root": {
                "op": "union",
                "children": [
                    { "op": "box", "size": [20, 10, 20], "material": "stone", "transform": { "position": [0, 0, 0] } },
                    { "op": "box", "size": [10, 1, 10], "material": "stone", "transform": { "position": [5, 16, 5] } },
                    { "op": "box", "size": [10, 6, 10], "material": "stone", "transform": { "position": [28, 0, 0] } }
                ]
            }
        }));
        let rep = report_document(&doc, &palette, ReportOptions::default());
        assert_eq!(rep.format, REPORT_FORMAT);
        assert!(!rep.ok);
        let kinds: Vec<IssueKind> = rep.issues.iter().map(|i| i.kind).collect();
        assert!(kinds.contains(&IssueKind::Overflow), "expected overflow in {kinds:?}");
        assert!(kinds.contains(&IssueKind::Detached), "expected detached in {kinds:?}");
        assert!(kinds.contains(&IssueKind::Thin), "expected thin in {kinds:?}");
        assert!(kinds.contains(&IssueKind::Anchor), "expected anchor in {kinds:?}");
        assert!(kinds.contains(&IssueKind::Cost), "expected cost in {kinds:?}");
    }

    #[test]
    fn report_scene_objects_detects_overlap_and_floating() {
        let mut src = MemoryAssetSource::new();
        src.insert_text(
            "test.json",
            r#"{
              "format": "voxel-scene/1",
              "seed": 1,
              "objects": [
                {
                  "id": "a",
                  "mode": "STATIC",
                  "material": "stone",
                  "generator": { "type": "solid", "params": { "material": "stone" } },
                  "dims": [20, 20, 20],
                  "position": [0, 0, 0]
                },
                {
                  "id": "b",
                  "mode": "RIGID",
                  "material": "wood",
                  "generator": { "type": "solid", "params": { "material": "wood" } },
                  "dims": [20, 20, 20],
                  "position": [0.1, 0, 0]
                },
                {
                  "id": "c",
                  "mode": "STATIC",
                  "material": "stone",
                  "generator": { "type": "solid", "params": { "material": "stone" } },
                  "dims": [20, 20, 20],
                  "position": [0, 0.5, 0]
                }
              ]
            }"#,
        );
        let loaded = load_scene("test", &src).unwrap();
        let mut objs = build_scene_objects(&loaded).unwrap();
        let rep = report_scene_objects(
            &mut objs,
            Some(&loaded.description),
            None::<fn(f64, f64) -> Option<f64>>,
            ReportOptions::default(),
        );
        let kinds: Vec<IssueKind> = rep.issues.iter().map(|i| i.kind).collect();
        assert!(kinds.contains(&IssueKind::Overlap), "expected overlap: {:?}", rep.issues);
        assert!(kinds.contains(&IssueKind::Floating), "expected floating: {:?}", rep.issues);
        let ov = rep.issues.iter().find(|i| i.kind == IssueKind::Overlap).unwrap();
        assert!(ov.fix.as_ref().and_then(|f| f.move_by).is_some());
        let fl = rep.issues.iter().find(|i| i.kind == IssueKind::Floating).unwrap();
        assert!((fl.amount.unwrap() - 30.0).abs() < 1e-3);
        let _ = DQuat::IDENTITY;
    }
}
