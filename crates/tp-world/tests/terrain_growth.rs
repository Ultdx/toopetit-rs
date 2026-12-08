//! Columns grow where a command reaches (`terrain.ts:fit`): a dig keeps a block of matter under its deepest cell, an addition
//! near the top gains a block of air over it. Before, a column spanned 1.28 m under its relief to 0.96 m over it, and a dig stopped
//! at its floor while an addition over its top was lost.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::NodeContent;
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

const DT: f64 = 1.0 / 60.0;

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes_dir)).unwrap();
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn ray_down(w: &VoxelWorld, x: f64, z: f64, from: f64) -> f64 {
    w.raycast(DVec3::new(x, from, z), DVec3::NEG_Y, 40.0).map(|h| h.point.y).unwrap_or(f64::NEG_INFINITY)
}

#[test]
fn a_dig_goes_down_past_its_column_and_an_addition_over_its_top() {
    let Some(mut w) = world("mountains") else { return };
    let (x, z) = (0.94, 3.56);
    let g0 = w.terrain.ground_height_m(x, z);
    // Ten digs of 0.4 m, each at the floor the last one left: 4 m down (the column held 1.3 m).
    for _ in 0..10 {
        let g = ray_down(&w, x, z, g0 + 2.0);
        w.apply_command(Command::Dig { center: DVec3::new(x, g, z), radius_m: 0.4, material: None });
        for _ in 0..3 {
            w.step(DT);
        }
    }
    let floor = ray_down(&w, x, z, g0 + 2.0);
    assert!(floor < g0 - 3.5, "the floor of ten digs at {floor:.2} m, the ground at {g0:.2} m");
    // (the bricks of the deepest dig sent to the renderer at their height in the terrain's frame)
    let o = w.terrain.origin;
    let edits = w.take_terrain_edits();
    let at = [((x - o.x) / 0.16).floor() as i32, ((floor + 0.05 - o.y) / 0.16).floor() as i32, ((z - o.z) / 0.16).floor() as i32];
    let brick = edits.iter().find(|(b, _)| *b == at).expect("the brick over the deepest floor among the edits");
    assert!(!matches!(brick.1, NodeContent::Uniform(_)), "the brick over the floor holds air");

    // An addition 2 m over the ground (the column's top was 0.96 m over its relief): kept.
    let top = DVec3::new(x + 1.5, g0 + 2.0, z);
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: [top.x, top.y, top.z], max: [top.x + 0.2, top.y + 0.2, top.z + 0.2] },
        op: ModifyOp::Add,
        material: 1,
        only_materials: None,
        undo: UndoMode::None,
        targets: None,
    });
    for _ in 0..3 {
        w.step(DT);
    }
    let hit = ray_down(&w, top.x + 0.1, top.z + 0.1, top.y + 1.0);
    assert!((hit - (top.y + 0.2)).abs() < 0.03, "the block added over the column's top met at {hit:.2} m");
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None, "the static matter's view of the grown columns");
}

#[test]
fn an_undo_after_a_column_grew_restores_its_cells_where_they_were() {
    let Some(mut w) = world("mountains") else { return };
    let (x, z) = (0.94, 3.56);
    let g0 = w.terrain.ground_height_m(x, z);
    // A shallow dig kept for undo, then a deep one under it that grows the column down.
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Sphere { center: [x, g0, z], radius_m: 0.3 },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::Strict,
        targets: None,
    });
    for _ in 0..3 {
        w.step(DT);
    }
    let after_dig = ray_down(&w, x, z, g0 + 2.0);
    let (cx, cz) = w.terrain.col_coords(x, z);
    let base = w.terrain.columns[&(cx, cz)].y_min_cm;
    // (without a transaction of its own: `Dig` keeps one, and the undo would take it back first)
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Sphere { center: [x + 0.32, g0 - 1.5, z], radius_m: 0.3 },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::None,
        targets: None,
    });
    assert!(w.terrain.columns[&(cx, cz)].y_min_cm < base, "the column grew down");
    for _ in 0..3 {
        w.step(DT);
    }
    let outcome = w.apply_command(Command::Undo { mode: UndoMode::Live });
    assert!(!matches!(outcome, CommandOutcome::Refused(_)), "the undo refused: {outcome:?}");
    for _ in 0..3 {
        w.step(DT);
    }
    let restored = ray_down(&w, x, z, g0 + 2.0);
    assert!(after_dig < g0 - 0.2, "the dig went {:.2} m down", g0 - after_dig);
    assert!((restored - g0).abs() < 0.03, "the ground back at {restored:.2} m, it was at {g0:.2} m");
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None, "the static matter's view after the undo");
}
