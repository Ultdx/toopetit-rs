//! The terrain's written bricks the world hands to the renderer (`take_terrain_edits`): its render tree draws the terrain,
//! never the columns, so a hole dug or blasted shows only through them.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::NodeContent;
use tp_world::{COL_SIZE_M, Command, VoxelWorld};

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes_dir)).unwrap();
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

#[test]
fn a_dig_and_a_blast_hand_their_bricks_to_the_renderer_once() {
    let Some(mut w) = world("dunes") else { return };
    assert!(w.take_terrain_edits().is_empty(), "columns as generated are nothing to draw again");
    let ground = w.terrain.ground_height_m(0.9, 0.9);
    w.apply_command(Command::Dig { center: DVec3::new(0.9, ground, 0.9), radius_m: 0.3, material: None });
    let edits = w.take_terrain_edits();
    assert!(!edits.is_empty(), "a dig sends its bricks");
    // (in the terrain's frame: the brick under the dig's centre among them, emptied there)
    let o = w.terrain.origin;
    let at = [
        ((0.9 - o.x) / 0.16).floor() as i32,
        ((ground - 0.05 - o.y) / 0.16).floor() as i32,
        ((0.9 - o.z) / 0.16).floor() as i32,
    ];
    let brick = edits.iter().find(|(b, _)| *b == at).expect("the brick under the dig's centre");
    let local = |v: f64, o: f64, b: i32| (((v - o) / 0.01).floor() as i32 - b * 16) as usize;
    let cell = local(0.9, o.x, at[0]) + 16 * local(ground - 0.05, o.y, at[1]) + 256 * local(0.9, o.z, at[2]);
    match &brick.1 {
        NodeContent::Detailed(c) => assert_eq!(c[cell], 0, "the dug cell is air"),
        NodeContent::Empty => {}
        NodeContent::Uniform(m) => panic!("a dug brick of matter {m}"),
    }
    assert!(w.take_terrain_edits().is_empty(), "taken once");

    // A blast where no column is loaded yet: the columns it loads are carved by it, and their bricks sent all the same.
    let far = 40.0 * COL_SIZE_M;
    let fground = w.terrain.ground_height_m(far, far);
    w.apply_command(Command::Explode { center: DVec3::new(far, fground, far), radius_m: 1.0, force: 800.0, ignite: false, seed: 3 });
    let blast = w.take_terrain_edits();
    assert!(blast.len() > 50, "a blast in columns it loads sent {} bricks", blast.len());
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None, "the static matter's view of the columns after a dig and a blast");
}

#[test]
fn mountains_columns_hold_their_relief() {
    let Some(w) = world("mountains") else { return };
    // (their bases 1.28 m under the relief: capped at 64 cm under the terrain's origin, 16 m under this relief, they held
    // none of it)
    let (cx, cz) = w.terrain.col_coords(0.94, 3.56);
    let mut w = w;
    let col = w.terrain.ensure_column(cx, cz, 0);
    let bottom = col.world_origin().y;
    let top = bottom + col.volume.dims.y as f64 * 0.01;
    let relief = w.terrain.job_ro.as_ref().unwrap().height_at_world(0.94, 3.56).unwrap();
    assert!(bottom < relief && relief < top, "column from {bottom:.2} to {top:.2} m, relief at {relief:.2} m");
}
