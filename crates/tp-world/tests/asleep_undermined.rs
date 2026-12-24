//! A body asleep comes down once what is under it is taken: the ground dug, the object it lies on cut. It stays, asleep, when matter goes beside it.

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn block(w: &mut VoxelWorld, name: &str, size: [i32; 3], at: DVec3, on: Option<RestsOn>) -> ObjectId {
    let m = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new(IVec3::from_array(size));
    (0..size.iter().product::<i32>()).for_each(|k| v.set(k % size[0], k / size[0] % size[1], k / (size[0] * size[1]), m));
    let id = w.add_object(name, if on.is_some() { Mode::Static } else { Mode::Rigid }, v, at, DQuat::IDENTITY);
    w.objects[id].rests_on = on;
    id
}

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

fn take(w: &mut VoxelWorld, lo: DVec3, hi: DVec3, targets: Option<Vec<ObjectId>>) -> u64 {
    let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
    match w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets }) {
        CommandOutcome::Modify(r) => r.cells_changed,
        _ => 0,
    }
}

fn asleep(w: &VoxelWorld, id: ObjectId) -> bool {
    w.objects[id].body.and_then(|h| w.physics.body_pose(h)).is_some_and(|b| b.4)
}

/// A world, and a clear place of its ground.
fn world() -> (VoxelWorld, DVec3) {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-crash", &FsAssetSource::new(dir)).unwrap());
    w.step(FIXED_DT);
    let y = w.terrain.ground_height_m(0.0, 14.0);
    (w, DVec3::new(0.0, y, 14.0))
}

#[test]
fn a_body_asleep_falls_once_the_ground_is_dug_from_under_it() {
    let (mut w, at) = world();
    let pot = block(&mut w, "pot", [20, 20, 20], at + DVec3::new(-0.1, 0.01, -0.1), None);
    steps(&mut w, 300);
    let y = w.objects[pot].position.y;
    assert!(asleep(&w, pot) && (y - at.y).abs() < 0.03, "{:.3}", y - at.y);
    // (beside it, it sleeps on)
    assert!(take(&mut w, at + DVec3::new(0.4, -0.3, -0.2), at + DVec3::new(0.8, 0.1, 0.2), None) > 0);
    steps(&mut w, 2);
    assert!(asleep(&w, pot), "woken by a hole 30 cm away");
    assert!(take(&mut w, at + DVec3::new(-0.3, -0.5, -0.3), at + DVec3::new(0.3, 0.0, 0.3), None) > 0);
    steps(&mut w, 120);
    assert!(w.objects[pot].position.y < y - 0.3, "{:.2} m lower, over a hole of 50 cm", y - w.objects[pot].position.y);
}

#[test]
fn a_body_asleep_falls_once_what_it_lies_on_is_cut_from_under_it() {
    let (mut w, at) = world();
    let table = block(&mut w, "table", [120, 60, 60], at + DVec3::new(-0.6, 0.0, -0.3), Some(RestsOn::Terrain));
    let pot = block(&mut w, "pot", [20, 20, 20], at + DVec3::new(0.3, 0.61, -0.1), None);
    steps(&mut w, 300);
    let y = w.objects[pot].position.y;
    assert!(asleep(&w, pot) && y > at.y + 0.55);
    // (its top taken on the pot's side, 30 cm deep: it stands on)
    assert!(take(&mut w, at + DVec3::new(0.1, 0.3, -0.4), at + DVec3::new(0.7, 0.6, 0.4), Some(vec![table])) > 0);
    steps(&mut w, 120);
    assert_eq!(w.objects[table].mode, Mode::Static);
    assert!(w.objects[pot].position.y < y - 0.2, "{:.2} m lower", y - w.objects[pot].position.y);
}

/// A stack: the ground dug from under the stand, the stand falls, and what slept on it with it.
#[test]
fn a_body_asleep_falls_with_what_it_lies_on() {
    let (mut w, at) = world();
    block(&mut w, "stand", [40, 60, 40], at + DVec3::new(-0.2, 0.0, -0.2), Some(RestsOn::Terrain));
    let pot = block(&mut w, "pot", [20, 20, 20], at + DVec3::new(-0.1, 0.61, -0.1), None);
    steps(&mut w, 300);
    let y = w.objects[pot].position.y;
    assert!(asleep(&w, pot) && y > at.y + 0.55);
    assert!(take(&mut w, at + DVec3::new(-0.5, -0.5, -0.5), at + DVec3::new(0.5, 0.0, 0.5), None) > 0);
    steps(&mut w, 120);
    assert!(w.objects[pot].position.y < y - 0.3, "{:.2} m lower, over a hole of 50 cm", y - w.objects[pot].position.y);
}
