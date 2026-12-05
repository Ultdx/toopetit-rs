//! A blast's chunks at rest are static matter on what holds them (Yohan, 5/12: after a wall was blasted, pieces hung in the air beside
//! it, and the pieces of a collapse could be neither dug nor blasted): a ray meets them, and what they lie on taken away, they fall again.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::{Palette, SparseVolume};
use tp_world::supports::RestsOn;
use tp_world::{Command, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld, WorldHitTarget};

fn block(w: &VoxelWorld, dims: IVec3, matter: &str) -> SparseVolume {
    let m = w.palette.material_index(matter).unwrap();
    let mut v = SparseVolume::new(dims);
    for z in 0..dims.z {
        for y in 0..dims.y {
            for x in 0..dims.x {
                v.set(x, y, z, m);
            }
        }
    }
    v
}

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

/// The blast's chunks at rest (no body, not flying) whose lowest point is over `y`.
fn chunks_over(w: &VoxelWorld, y: f64) -> Vec<String> {
    let flying: Vec<ObjectId> = w.flying_chunks.iter().map(|c| c.object).collect();
    w.objects
        .iter()
        .filter(|(id, o)| o.name.starts_with("block#") && o.body.is_none() && o.volume.solid_count > 0 && !flying.contains(id))
        .filter(|(_, o)| o.world_aabb().0.y > y)
        .map(|(_, o)| format!("{} {:?} ({} cells) at {:.2}", o.name, o.mode, o.volume.solid_count, o.world_aabb().0))
        .collect()
}

#[test]
fn chunks_at_rest_fall_again_when_what_holds_them_goes() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    // (a wooden floor 6 × 6 m, 1.2 m over the ground, fixed: it does not break into blocks; a brick block on it)
    let shelf_volume = block(&w, IVec3::new(600, 10, 600), "wood");
    let shelf = w.add_object("shelf", Mode::Static, shelf_volume, DVec3::new(-3.0, ground + 1.2, -3.0), DQuat::IDENTITY);
    let brick = block(&w, IVec3::new(64, 64, 64), "brick");
    let top = ground + 1.3;
    let b = w.add_object("block", Mode::Static, brick, DVec3::new(-0.32, top, -0.32), DQuat::IDENTITY);
    w.objects[b].rests_on = Some(RestsOn::Object(shelf));
    w.refresh_statics();
    steps(&mut w, 10);
    w.apply_command(Command::Explode { center: DVec3::new(0.0, top + 0.32, 0.0), radius_m: 0.65, force: 300.0, ignite: false, seed: 5 });
    steps(&mut w, 600);
    assert!(w.flying_chunks.is_empty(), "{} chunks still flying 10 s after the blast", w.flying_chunks.len());
    let on_shelf: Vec<ObjectId> = w
        .objects
        .iter()
        .filter(|(_, o)| o.fragment && o.body.is_none() && o.world_aabb().0.y > top - 0.05)
        .map(|(id, _)| id)
        .collect();
    if on_shelf.is_empty() {
        for o in w.objects.values() {
            eprintln!("{} {:?} {} cells at {:.2} body {} fragment {}", o.name, o.mode, o.volume.solid_count, o.world_aabb().0, o.body.is_some(), o.fragment);
        }
    }
    assert!(!on_shelf.is_empty(), "no chunk came to rest on the shelf");
    // (at rest, static: a ray meets them)
    let o = &w.objects[on_shelf[0]];
    assert_eq!(o.mode, Mode::Static, "a chunk at rest is static matter");
    let (lo, hi) = o.world_aabb();
    let hit = w.raycast(DVec3::new((lo.x + hi.x) * 0.5, hi.y + 1.0, (lo.z + hi.z) * 0.5), DVec3::NEG_Y, 2.0).expect("a ray down meets it");
    assert!(matches!(hit.target, WorldHitTarget::StaticObject(id) if id == on_shelf[0]), "the ray met {:?}", hit.target);
    // (the floor taken away under them, it alone: they fall to the ground)
    let shape = ModifyShape::Box { min: [-3.1, ground + 1.19, -3.1], max: [3.1, ground + 1.31, 3.1] };
    let undo = UndoMode::Live;
    w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo, targets: Some(vec![shelf]) });
    steps(&mut w, 600);
    let high = chunks_over(&w, ground + 0.5);
    assert!(high.is_empty(), "chunks left up there once the floor under them was dug away: {high:#?}");
}
