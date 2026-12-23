//! Moving objects cut and sliced in the world (`cut_body.rs`): each piece a body of its own, with the matter, the mass and the motion it
//! had; held, cut and sliced again.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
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

fn awake(w: &VoxelWorld) -> usize {
    w.objects.values().filter(|o| o.body.and_then(|h| w.physics.body_pose(h)).is_some_and(|p| !p.4)).count()
}

fn cells(w: &VoxelWorld, ids: &[ObjectId]) -> u64 {
    ids.iter().map(|&id| w.objects[id].volume.solid_count).sum()
}

fn sliced(w: &mut VoxelWorld, id: ObjectId, point: DVec3, normal: DVec3) -> Vec<ObjectId> {
    sliced_at(w, id, point, normal, 0.2)
}

fn sliced_at(w: &mut VoxelWorld, id: ObjectId, point: DVec3, normal: DVec3, apart_mps: f64) -> Vec<ObjectId> {
    match w.apply_command(Command::Slice { object: id, point, normal, apart_mps }) {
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
        // (a body, or at rest frozen where it stands: held, a body again)
        assert!(matches!(w.objects[p].mode, Mode::Rigid | Mode::Static), "{:?}", w.objects[p].mode);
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
    // (and the piece that fell is cut again, at rest by then: both its ends lie on the ground, none falls)
    steps(&mut w, 200);
    assert_eq!(awake(&w), 0);
    let there = cells(&w, &halves);
    let (lo, hi) = w.objects[halves[1]].world_aabb();
    let dig = Command::Dig { center: (lo + hi) * 0.5, radius_m: 0.16, material: None };
    w.apply_command(dig);
    steps(&mut w, 2);
    assert!(cells(&w, &halves) + 1000 < there, "cut again");
    assert_eq!(awake(&w), 0);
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
    // (a room's wall, resting on nothing: met behind what one aims at; what is too large to be cut at once)
    for (dims, mode, rests) in [([40, 20, 20], Mode::Static, None), ([320, 100, 100], Mode::Rigid, None), ([320, 100, 100], Mode::Static, Some(RestsOn::Terrain))] {
        let (mut w, id, ground) = world(dims, "wood", mode, 0.0);
        w.objects.get_mut(id).unwrap().rests_on = rests;
        let cut = Command::Slice { object: id, point: DVec3::new(0.0, ground + 0.1, 0.0), normal: DVec3::X, apart_mps: 0.0 };
        assert!(matches!(w.apply_command(cut), CommandOutcome::Refused(_)), "{dims:?} {mode:?}");
    }
}

/// The cells of the block and of every piece of it.
fn all_cells(w: &VoxelWorld) -> u64 {
    w.objects.values().filter(|o| o.name.starts_with("block")).map(|o| o.volume.solid_count).sum()
}

fn blocks(w: &VoxelWorld) -> usize {
    w.objects.values().filter(|o| o.name.starts_with("block")).count()
}

fn undo(w: &mut VoxelWorld) -> CommandOutcome {
    w.apply_command(Command::Undo { mode: UndoMode::Live })
}

#[test]
fn a_slice_undone_is_whole_again() {
    for mode in [Mode::Rigid, Mode::Static] {
        let (mut w, id, ground) = world([60, 30, 40], "wood", mode, 0.0);
        if mode == Mode::Static {
            w.objects.get_mut(id).unwrap().rests_on = Some(RestsOn::Terrain);
        }
        steps(&mut w, 30);
        let (count, at) = (all_cells(&w), w.objects[id].position);
        let middle = DVec3::new(0.02, ground + 0.15, 0.0);
        let pieces = sliced(&mut w, id, middle, DVec3::new(1.0, 1.0, 0.1));
        // (one of them sliced again, both slices undone one after the other)
        steps(&mut w, 60);
        let (lo, hi) = w.objects[pieces[1]].world_aabb();
        sliced(&mut w, pieces[1], (lo + hi) * 0.5, DVec3::Z);
        steps(&mut w, 30);
        assert_eq!((blocks(&w), all_cells(&w)), (3, count));
        assert!(matches!(undo(&mut w), CommandOutcome::Undone(_)));
        assert_eq!((blocks(&w), all_cells(&w)), (2, count));
        steps(&mut w, 30);
        assert!(matches!(undo(&mut w), CommandOutcome::Undone(_)));
        assert_eq!((blocks(&w), all_cells(&w)), (1, count), "{mode:?}");
        let o = &w.objects[id];
        assert!(o.mode == mode && o.position == at && o.body.is_some() == (mode == Mode::Rigid), "{mode:?} as it was");
        steps(&mut w, 60);
        assert!((w.objects[id].position - at).length() < 0.02, "it stays where it stood: {:?}, {at:?}", w.objects[id].position);
        // (made again, and undone again)
        assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
        assert_eq!((blocks(&w), all_cells(&w)), (2, count));
        steps(&mut w, 30);
        assert!(matches!(undo(&mut w), CommandOutcome::Undone(_)));
        assert_eq!((blocks(&w), all_cells(&w)), (1, count));
    }
}

#[test]
fn an_undo_never_doubles_matter() {
    let (mut w, id, ground) = world([60, 30, 40], "wood", Mode::Rigid, 0.0);
    steps(&mut w, 10);
    let count = all_cells(&w);
    let dig = |w: &mut VoxelWorld, center: DVec3, id, undo| {
        let shape = ModifyShape::Sphere { center: center.to_array(), radius_m: 0.06 };
        match w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo, targets: Some(vec![id]) }) {
            CommandOutcome::Modify(r) => r.cells_changed,
            other => panic!("{other:?}"),
        }
    };
    // (a hole, the slice through its brick, a piece dug for good: the slice stays, the hole is filled, nothing twice)
    let middle = DVec3::new(0.02, ground + 0.15, 0.0);
    let hole = dig(&mut w, DVec3::new(0.02, ground + 0.3, 0.0), id, UndoMode::Live);
    steps(&mut w, 2);
    let pieces = sliced(&mut w, id, middle, DVec3::X);
    let (lo, hi) = w.objects[pieces[1]].world_aabb();
    let dug = dig(&mut w, (lo + hi) * 0.5, pieces[1], UndoMode::None);
    assert!(hole > 100 && dug > 100);
    steps(&mut w, 2);
    assert!(matches!(undo(&mut w), CommandOutcome::Refused(_)), "a piece has changed");
    assert_eq!((blocks(&w), all_cells(&w)), (2, count - hole - dug));
    assert!(matches!(undo(&mut w), CommandOutcome::Undone(_)), "the hole before it");
    assert_eq!((blocks(&w), all_cells(&w)), (2, count - dug));

    // (a plank sawn through: its undo fills the saw's way only, the half that left keeps its matter)
    let (mut w, id, _) = world([100, 6, 20], "wood", Mode::Rigid, 0.0);
    steps(&mut w, 1);
    let count = all_cells(&w);
    let o = &w.objects[id];
    let middle = o.position + o.rotation * DVec3::new(0.5, 0.03, 0.1);
    let saw = ModifyShape::Blade { center: middle.to_array(), normal: (o.rotation * DVec3::X).to_array(), half_width_m: 0.5, half_thickness_m: 0.01 };
    w.apply_command(Command::ModifyVolume { shape: saw, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::Live, targets: Some(vec![id]) });
    steps(&mut w, 2);
    assert_eq!(blocks(&w), 2);
    assert!(all_cells(&w) < count);
    assert!(matches!(undo(&mut w), CommandOutcome::Undone(_)));
    assert_eq!((blocks(&w), all_cells(&w)), (2, count));
}

/// The lab's table, its legs free on the floor: the vase on it sliced, all come to rest, it stood on nothing (`PhysicsEngine::hold_dozing`).
#[test]
fn a_table_stays_up_once_all_on_it_rests() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");
    if !std::path::Path::new(dir).is_dir() {
        return;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("lab", &FsAssetSource::new(dir)).unwrap());
    steps(&mut w, 294);
    let find = |n: &str| w.objects.iter().find(|(_, o)| o.name == n).map(|(id, _)| id).unwrap();
    let (vase, table) = (find("vase"), find("table"));
    let (lo, hi) = w.objects[vase].world_aabb();
    // (where this one fell, as the Slice tool cuts: along a line lying down on the screen, from 1.2 m)
    let fwd = DVec3::new(-0.35, -0.35, -1.1).normalize();
    let right = fwd.cross(DVec3::Y).normalize();
    let (sin, cos) = std::f64::consts::FRAC_PI_2.sin_cos();
    let pieces = sliced_at(&mut w, vase, (lo + hi) * 0.5 - fwd * 0.12, right * cos + right.cross(fwd) * sin, 0.4);
    assert_eq!(pieces.len(), 2);
    let stands = w.objects[table].position.y;
    for i in 0..420 {
        steps(&mut w, 1);
        let y = w.objects[table].position.y;
        assert!((y - stands).abs() < 0.01, "the table at {y:.3} m, {stands:.3} before, {i} steps after");
    }
    assert_eq!(w.physics.stats.awake_bodies, 0, "all at rest");
}

/// Thirty teeth sawn off a comb at once, moving or standing: as many bodies as the world bears, the others rubble, each piece its own name,
/// nothing lost.
#[test]
fn pieces_past_the_worlds_budget_are_rubble() {
    for mode in [Mode::Rigid, Mode::Static] {
        let (mut w, id, _) = world([300, 10, 10], "wood", mode, 0.0);
        let wood = w.objects[id].volume.get(0, 0, 0);
        let mut comb = SparseVolume::new(IVec3::new(300, 22, 10));
        for z in 0..10 {
            for x in 0..300 {
                for y in (0..22).filter(|&y| y < 10 || x % 10 < 4) {
                    comb.set(x, y, z, wood);
                }
            }
        }
        let o = &w.objects[id];
        let (at, turn) = (o.position, o.rotation);
        w.remove_object(id);
        let id = w.add_object("block", mode, comb, at, turn);
        if mode == Mode::Static {
            w.objects.get_mut(id).unwrap().rests_on = Some(RestsOn::Terrain);
        }
        w.refresh_statics();
        steps(&mut w, 2);
        let count = all_cells(&w);
        let o = &w.objects[id];
        let (a, b) = (o.position + o.rotation * DVec3::new(-0.01, 0.1, -0.01), o.position + o.rotation * DVec3::new(3.01, 0.12, 0.11));
        let saw = ModifyShape::Box { min: a.min(b).to_array(), max: a.max(b).to_array() };
        let op = Command::ModifyVolume { shape: saw, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: Some(vec![id]) };
        let CommandOutcome::Modify(r) = w.apply_command(op) else { panic!() };
        steps(&mut w, 3);
        let bodies = w.objects.values().filter(|o| o.fragment && o.body.is_some()).count();
        let flying: u64 = w.granular.grains.iter().map(|g| u64::from(g.count)).sum();
        println!("{mode:?}: {bodies} bodies, {} grains of {flying} cells, {} removed", w.granular.grains.len(), r.cells_changed);
        assert_eq!(bodies, w.fractures.settings.budget, "{mode:?}");
        assert_eq!(all_cells(&w) + flying + r.cells_changed, count, "{mode:?}: nothing lost");
        let mut names: Vec<_> = w.objects.values().map(|o| o.name.clone()).collect();
        let all = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), all, "{mode:?}: each its own name");
    }
}

/// A piece cut free lying upside down comes to rest and freezes where it lies, as one standing does: its footprint is the side that faces
/// the ground (a tree felled crown first lay with its foot in the air, read for its support, and trembled there for good).
#[test]
fn a_piece_lying_upside_down_freezes_where_it_rests() {
    for turned in [false, true] {
        let mut w = VoxelWorld::new_empty(Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let wood = w.palette.material_index("wood").unwrap();
        let (dx, dy, dz) = (40, 20, 40);
        let mut v = SparseVolume::new(IVec3::new(dx, dy, dz));
        for z in 0..dz {
            for y in 0..dy {
                for x in 0..dx {
                    v.set(x, y, z, wood);
                }
            }
        }
        let ground = w.terrain.ground_height_m(0.0, 0.0);
        // (turned half a turn about x: its cells go down and back from its corner)
        let (rot, corner) = if turned {
            (DQuat::from_rotation_x(std::f64::consts::PI), DVec3::new(-0.2, ground + 0.201, 0.2))
        } else {
            (DQuat::IDENTITY, DVec3::new(-0.2, ground + 0.001, -0.2))
        };
        let id = w.add_object("piece", Mode::Rigid, v, corner, rot);
        w.objects[id].freed = Some(0);
        let mut frozen = None;
        for s in 0..900 {
            w.step(FIXED_DT);
            if w.objects[id].mode == Mode::Static {
                frozen = Some(s);
                break;
            }
        }
        let o = &w.objects[id];
        println!("turned {turned}: frozen at step {frozen:?}, at {:.3}", o.position);
        assert!(frozen.is_some(), "turned {turned}: never frozen, {:?} at {:.3}", o.mode, o.position);
    }
}
