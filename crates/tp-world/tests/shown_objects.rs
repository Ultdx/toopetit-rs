//! What is made for a world's own view alone (a tool in a hand, `add_held_object`) is no matter of it: neither a cut nor a blast that names no target takes any of it.
//! Its cells taken on one side of the network alone, the others would never have seen it; a large one was compared cell by cell with each cut beside it.

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;
use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn block(w: &VoxelWorld) -> SparseVolume {
    let m = w.palette.material_index("limestone").unwrap();
    let mut v = SparseVolume::new(IVec3::splat(32));
    for k in 0..32 * 32 * 32 {
        v.set(k & 31, k >> 5 & 31, k >> 10, m);
    }
    v
}

#[test]
fn a_cut_and_a_blast_leave_what_is_made_for_the_view_alone() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-materials", &FsAssetSource::new(scenes)).unwrap());
    let at = DVec3::new(0.0, w.terrain.ground_height_m(0.0, 0.0) + 3.0, 0.0);
    let shown = w.add_held_object("shown", block(&w), at, DQuat::IDENTITY);
    let beside = w.add_object("beside", tp_world::Mode::Static, block(&w), at + DVec3::X * 0.4, DQuat::IDENTITY);
    let whole = w.objects[shown].volume.solid_count;
    let cut = |targets| Command::ModifyVolume {
        shape: ModifyShape::Box { min: (at + 0.1).to_array(), max: (at + DVec3::new(0.6, 0.2, 0.2)).to_array() },
        op: ModifyOp::Remove,
        material: 0,
        targets,
        only_materials: None,
        undo: UndoMode::None,
    };
    w.apply_command(cut(None));
    assert_eq!(w.objects[shown].volume.solid_count, whole, "a cut that names nothing");
    assert!(w.objects[beside].volume.solid_count < whole, "the matter beside it is cut");
    w.apply_command(Command::Explode { center: at + 0.16, radius_m: 1.0, force: 900.0, ignite: false, seed: 5 });
    (0..30).for_each(|_| drop(w.step(FIXED_DT)));
    assert_eq!(w.objects[shown].volume.solid_count, whole, "a blast");
    // (its game may still cut it, by its name)
    w.apply_command(cut(Some(vec![shown])));
    assert!(w.objects[shown].volume.solid_count < whole, "a cut that names it");
}
