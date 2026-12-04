//! Moving objects cut and sliced in the world (`cut_body.rs`): each piece a body of its own, with the matter, the mass and the motion it
//! had; held, cut and sliced again.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::{Palette, SparseVolume};
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

/// A flat ground and a block of `matter` standing on it.
fn world(dims: [i32; 3], matter: &str, mode: Mode, lift: f64) -> (VoxelWorld, ObjectId, f64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let m = w.palette.material_index(matter).unwrap();
    let mut v = SparseVolume::new(IVec3::from_array(dims));
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                v.set(x, y, z, m);
            }
        }
    }
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    let corner = DVec3::new(f64::from(dims[0]) * -0.005, ground + lift, f64::from(dims[2]) * -0.005);
    let id = w.add_object("block", mode, v, corner, DQuat::IDENTITY);
    w.refresh_statics();
    (w, id, ground)
}

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

fn body_mass(w: &VoxelWorld, id: ObjectId) -> f64 {
    f64::from(w.physics.bodies[w.objects[id].body.expect("a body")].mass())
}

fn cells(w: &VoxelWorld, ids: &[ObjectId]) -> u64 {
    ids.iter().map(|&id| w.objects[id].volume.solid_count).sum()
}

fn sliced(w: &mut VoxelWorld, id: ObjectId, point: DVec3, normal: DVec3) -> Vec<ObjectId> {
    match w.apply_command(Command::Slice { object: id, point, normal, apart_mps: 0.2 }) {
        CommandOutcome::Sliced(r) => r.pieces,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_body_is_sliced_again_and_again_without_losing_anything() {
    let (mut w, id, ground) = world([60, 30, 40], "wood", Mode::Rigid, 0.0);
    steps(&mut w, 30);
    let (count, mass) = (cells(&w, &[id]), body_mass(&w, id));
    let middle = DVec3::new(0.02, ground + 0.15, 0.0);
    let mut pieces = sliced(&mut w, id, middle, DVec3::new(1.0, 0.2, 0.1));
    assert_eq!(pieces.len(), 2);
    for round in 0..2 {
        // (the same cells and the same mass, in bodies of their own names)
        assert_eq!(cells(&w, &pieces), count, "round {round}");
        let total: f64 = pieces.iter().map(|&p| body_mass(&w, p)).sum();
        assert!((total - mass).abs() < 1e-3 * mass, "round {round}: {total} kg of {mass}");
        let mut names: Vec<_> = pieces.iter().map(|&p| w.objects[p].name.clone()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), pieces.len(), "each piece its own name");
        steps(&mut w, 120);
        let mut next = Vec::new();
        for &p in &pieces {
            let (lo, hi) = w.objects[p].world_aabb();
            assert!(lo.y > ground - 0.02, "a piece in the ground: {lo:?}");
            next.extend(sliced(&mut w, p, (lo + hi) * 0.5, DVec3::new(0.1, 0.3, 1.0)));
        }
        assert!(next.len() >= 2 * pieces.len(), "each piece sliced again");
        pieces = next;
    }
    assert_eq!(cells(&w, &pieces), count);
}

#[test]
fn a_resting_static_object_becomes_pieces_that_can_be_held() {
    let (mut w, id, ground) = world([40, 20, 20], "wood", Mode::Static, 0.0);
    w.objects.get_mut(id).unwrap().rests_on = Some(RestsOn::Terrain);
    steps(&mut w, 5);
    let count = cells(&w, &[id]);
    // (both halves still stand on the ground)
    let pieces = sliced(&mut w, id, DVec3::new(0.0, ground + 0.1, 0.0), DVec3::X);
    assert_eq!((pieces.len(), cells(&w, &pieces)), (2, count));
    steps(&mut w, 60);
    for &p in &pieces {
        assert_eq!(w.objects[p].mode, Mode::Rigid);
        let (lo, hi) = w.objects[p].world_aabb();
        assert!((lo.y - ground).abs() < 0.02 && hi.y < ground + 0.35, "it stands: {lo:?} {hi:?}");
    }
    // (each lifted away from the other)
    for (p, way) in [(pieces[0], -1.0), (pieces[1], 1.0)] {
        let (lo, hi) = w.objects[p].world_aabb();
        let target = (lo + hi) * 0.5 + DVec3::new(way * 0.6, 1.0, 0.0);
        let grab = Command::GrabStart { object: p, local_point: DVec3::new(0.05, 0.1, 0.1), target, max_force: 900.0 };
        assert!(matches!(w.apply_command(grab), CommandOutcome::Ok));
        steps(&mut w, 60);
        assert!(w.objects[p].world_aabb().0.y > ground + 0.2, "held, it rises");
        w.apply_command(Command::GrabRelease);
    }
}

#[test]
fn a_held_point_goes_with_its_piece() {
    let (mut w, id, ground) = world([60, 10, 10], "wood", Mode::Rigid, 0.0);
    steps(&mut w, 10);
    // (held by its short end; the cut leaves that end the smaller piece)
    let at = DVec3::new(0.55, 0.05, 0.05);
    w.apply_command(Command::GrabStart { object: id, local_point: at, target: DVec3::new(0.25, ground + 0.6, 0.0), max_force: 900.0 });
    let pieces = sliced(&mut w, id, DVec3::new(0.1, ground + 0.05, 0.0), DVec3::X);
    let small = pieces[1];
    assert!(w.objects[small].volume.solid_count < w.objects[id].volume.solid_count);
    let g = w.physics.grabs.values().next().unwrap();
    assert_eq!((g.object, Some(g.body)), (small, w.objects[small].body));
    steps(&mut w, 90);
    assert!(w.objects[small].world_aabb().0.y > ground + 0.3, "the held piece rises");
    assert!(w.objects[id].world_aabb().0.y < ground + 0.1, "the other stays");
}

#[test]
fn a_sawn_plank_is_two_bodies_with_the_planks_motion() {
    let (mut w, id, _) = world([100, 6, 20], "wood", Mode::Rigid, 2.0);
    // (moving along z and turning about y)
    w.apply_command(Command::SetVelocity { object: id, linear: DVec3::new(0.0, 0.0, 1.0), angular: Some(DVec3::new(0.0, 2.0, 0.0)) });
    steps(&mut w, 1);
    let (before, mass) = (cells(&w, &[id]), body_mass(&w, id));
    let o = &w.objects[id];
    let middle = o.position + o.rotation * DVec3::new(0.5, 0.03, 0.1);
    let saw = ModifyShape::Blade { center: middle.to_array(), normal: (o.rotation * DVec3::X).to_array(), half_width_m: 0.5, half_thickness_m: 0.01 };
    let op = Command::ModifyVolume { shape: saw, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: Some(vec![id]) };
    let CommandOutcome::Modify(r) = w.apply_command(op) else { panic!() };
    steps(&mut w, 1);
    let halves: Vec<ObjectId> = w.objects.iter().filter(|(_, o)| o.mode == Mode::Rigid).map(|(id, _)| id).collect();
    assert_eq!(halves.len(), 2, "two bodies");
    assert_eq!(cells(&w, &halves) + r.cells_changed, before);
    let total: f64 = halves.iter().map(|&h| body_mass(&w, h)).sum();
    let want = mass * cells(&w, &halves) as f64 / before as f64;
    assert!((total - want).abs() < 1e-3 * mass, "{total} kg, {want} wanted");
    // (they turn as the plank did: their middles move apart along z by the spin times their distance, whatever the body each is)
    let pose = |id: ObjectId| {
        let rb = &w.physics.bodies[w.objects[id].body.unwrap()];
        let (c, v, a) = (rb.center_of_mass(), rb.linvel(), rb.angvel());
        (DVec3::new(c.x as f64, c.y as f64, c.z as f64), DVec3::new(v.x as f64, v.y as f64, v.z as f64), DVec3::new(a.x as f64, a.y as f64, a.z as f64))
    };
    let ((ca, va, wa), (cb, vb, wb)) = (pose(halves[0]), pose(halves[1]));
    assert!((wa - wb).length() < 0.1 && (wa.y - 2.0).abs() < 0.2, "their spins {wa:?} {wb:?}");
    assert!((va - vb - wa.cross(ca - cb)).length() < 0.05, "{:?} against {:?}", va - vb, wa.cross(ca - cb));
    // (and the piece that fell is cut again)
    steps(&mut w, 200);
    let (lo, hi) = w.objects[halves[1]].world_aabb();
    let dig = Command::Dig { center: (lo + hi) * 0.5, radius_m: 0.16, material: None };
    w.apply_command(dig);
    steps(&mut w, 2);
    assert!(w.objects.values().filter(|o| o.mode == Mode::Rigid).count() > 2, "cut again");
}

#[test]
fn what_cannot_move_is_not_sliced() {
    let (mut w, id, ground) = world([40, 20, 20], "concrete", Mode::Static, 0.0);
    w.enable_structure(id);
    let cut = Command::Slice { object: id, point: DVec3::new(0.0, ground + 0.1, 0.0), normal: DVec3::X, apart_mps: 0.0 };
    assert!(matches!(w.apply_command(cut), CommandOutcome::Refused(_)), "a bearing structure");
    let (mut w, id, ground) = world([40, 20, 20], "wood", Mode::Rigid, 0.0);
    let miss = Command::Slice { object: id, point: DVec3::new(5.0, ground, 0.0), normal: DVec3::X, apart_mps: 0.0 };
    assert!(matches!(w.apply_command(miss), CommandOutcome::Refused(_)), "a plane that misses it");
}
