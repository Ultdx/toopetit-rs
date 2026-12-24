//! Objects put down together, taken out and put back (`PlaceGroup`, `RemoveObject`), and what a ray meets of them (`raycast_past`).

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use serde_json::json;
use tp_scene::{FsAssetSource, PartsPrefab, load_scene};
use tp_physics::ObjectId;
use tp_voxel::SparseVolume;
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, PlaceRequest, UndoMode, VoxelWorld, WorldHitTarget};

fn world() -> VoxelWorld {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-crash", &FsAssetSource::new(dir)).unwrap());
    w.step(FIXED_DT);
    w
}

fn request(point: DVec3, size: [i32; 3], material: &str) -> PlaceRequest {
    PlaceRequest {
        point,
        prefab: serde_json::from_value::<PartsPrefab>(json!({ "parts": [{ "at": [0, 0, 0], "size": size, "material": material }] })).unwrap(),
        design: None,
        material: None,
        light: None,
        yaw: 0.0,
        name: Some("Plank".into()),
        object: None,
        dry_run: false,
        clear: true,
    }
}

/// A clear place of the scene's ground.
fn ground(w: &VoxelWorld) -> DVec3 {
    let at = DVec3::new(0.0, 0.0, 14.0);
    DVec3::new(at.x, w.terrain.ground_height_m(at.x, at.z) + 0.01, at.z)
}

#[test]
fn a_footbridge_is_put_down_whole_and_undone_at_once() {
    let mut w = world();
    let at = ground(&w);
    let before = w.objects.len();
    // (two beams of 8 m and 20 planks over them)
    let mut parts: Vec<PlaceRequest> = [-0.5, 0.5].iter().map(|&z| request(at + DVec3::new(0.0, 0.0, z), [800, 12, 12], "wood")).collect();
    parts.extend((0..20).map(|k| request(at + DVec3::new(-3.8 + 0.4 * k as f64, 0.13, 0.0), [34, 4, 130], "wood")));
    let CommandOutcome::PlacedGroup(made) = w.apply_command(Command::PlaceGroup { requests: parts.clone(), undo: UndoMode::Live }) else { panic!("not a group's answer") };
    assert!(made.len() == 22 && made.iter().all(|m| m.ok && m.object.is_some()), "{made:?}");
    assert_eq!(w.objects.len(), before + 22);
    // (the same again: its place is taken, none of it is put down)
    let CommandOutcome::PlacedGroup(again) = w.apply_command(Command::PlaceGroup { requests: parts.clone(), undo: UndoMode::Live }) else { panic!() };
    assert!(again.iter().any(|m| !m.ok) && again.iter().all(|m| m.object.is_none()), "{again:?}");
    assert_eq!(w.objects.len(), before + 22);
    assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
    assert_eq!(w.objects.len(), before, "undone together");
    assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
    assert_eq!(w.objects.len(), before + 22, "and put back together");
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
    assert_eq!(w.objects.len(), before);
}

#[test]
fn an_object_is_taken_out_and_put_back() {
    let mut w = world();
    let at = ground(&w);
    let CommandOutcome::Placed(p) = w.apply_command(Command::Place(Box::new(request(at, [60, 40, 60], "brick")))) else { panic!() };
    let id = p.object.unwrap();
    let (name, cells) = (w.objects[id].name.clone(), w.objects[id].volume.solid_count);
    w.step(FIXED_DT);
    assert!(matches!(w.apply_command(Command::RemoveObject { object: id, undo: UndoMode::Live }), CommandOutcome::Ok));
    assert!(!w.objects.values().any(|o| o.name == name), "nothing of it left");
    w.step(FIXED_DT);
    let down = w.raycast(at + DVec3::Y * 2.0, DVec3::NEG_Y, 4.0).unwrap();
    assert!(matches!(down.target, WorldHitTarget::Terrain { .. }), "{down:?}");
    w.apply_command(Command::Undo { mode: UndoMode::Live });
    let back = w.objects.values().find(|o| o.name == name).expect("put back");
    assert!(back.volume.solid_count == cells && back.label.as_deref() == Some("Plank") && back.rests_on.is_some());
    // (a character's part is not an object to take)
    assert!(matches!(w.apply_command(Command::RemoveObject { object: id, undo: UndoMode::None }), CommandOutcome::Refused(_)), "its old handle is gone");
}

#[test]
fn a_ray_tells_a_bodys_matter_and_passes_what_it_is_told_to() {
    let mut w = world();
    let at = ground(&w);
    let brick = w.palette.material_index("brick").unwrap();
    let wood = w.palette.material_index("wood").unwrap();
    // (a fallen piece: half brick, half wood)
    let mut v = SparseVolume::new(IVec3::new(40, 40, 40));
    for k in 0..64000 {
        let (x, y, z) = (k % 40, (k / 40) % 40, k / 1600);
        v.set(x, y, z, if x < 20 { brick } else { wood });
    }
    let body = w.add_object("piece", Mode::Rigid, v, at + DVec3::new(-0.2, 0.0, -0.2), DQuat::IDENTITY);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let cast = |w: &VoxelWorld, x: f64, past: &[&str]| w.raycast_past(at + DVec3::new(x, 2.0, 0.0), DVec3::NEG_Y, 4.0, past).unwrap();
    for (x, matter) in [(-0.1, brick), (0.1, wood)] {
        let h = cast(&w, x, &[]);
        assert!(matches!(h.target, WorldHitTarget::DynamicBody(o) if o == body), "{h:?}");
        assert_eq!(h.material, matter, "at {x}");
        assert!(matches!(cast(&w, x, &["piece"]).target, WorldHitTarget::Terrain { .. }));
    }
}

/// A block of `size` cells of `material`, its lowest corner `at` from the ground's clear place, standing on `on` (none: a body).
fn block(w: &mut VoxelWorld, name: &str, size: [i32; 3], material: &str, at: DVec3, on: Option<RestsOn>) -> ObjectId {
    let m = w.palette.material_index(material).unwrap();
    let mut v = SparseVolume::new(IVec3::from_array(size));
    for k in 0..size.iter().product::<i32>() {
        v.set(k % size[0], k / size[0] % size[1], k / (size[0] * size[1]), m);
    }
    let corner = ground(w) + at;
    let id = w.add_object(name, if on.is_some() { Mode::Static } else { Mode::Rigid }, v, corner, DQuat::IDENTITY);
    w.objects[id].rests_on = on;
    id
}

/// A table, a crate on it and another on that one, a pot asleep beside them.
fn laid_table(w: &mut VoxelWorld) -> (ObjectId, [ObjectId; 3]) {
    let table = block(w, "table", [120, 60, 80], "wood", DVec3::new(-0.6, 0.0, -0.4), Some(RestsOn::Terrain));
    let low = block(w, "low", [40, 20, 40], "brick", DVec3::new(-0.5, 0.6, -0.2), Some(RestsOn::Object(table)));
    let high = block(w, "high", [30, 20, 30], "brick", DVec3::new(-0.45, 0.8, -0.15), Some(RestsOn::Object(low)));
    let pot = block(w, "pot", [20, 20, 20], "stone", DVec3::new(0.2, 0.61, -0.1), None);
    steps(w, 300);
    assert!(w.objects[pot].body.and_then(|h| w.physics.body_pose(h)).is_some_and(|b| b.4), "the pot sleeps");
    assert!(heights(w, [low, high, pot]).iter().all(|&y| y > 0.55), "{:?}", heights(w, [low, high, pot]));
    (table, [low, high, pot])
}

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

/// How high the lowest of each is over the ground's clear place (m).
fn heights(w: &VoxelWorld, ids: [ObjectId; 3]) -> [f64; 3] {
    ids.map(|id| w.objects[id].world_aabb().0.y - ground(w).y)
}

#[test]
fn what_an_object_bore_comes_down_once_it_is_taken_out() {
    let mut w = world();
    let (table, on_it) = laid_table(&mut w);
    assert!(matches!(w.apply_command(Command::RemoveObject { object: table, undo: UndoMode::None }), CommandOutcome::Ok));
    steps(&mut w, 300);
    let [low, high, pot] = heights(&w, on_it);
    assert!(low < 0.1 && high < 0.3 && pot < 0.1, "the crates {low:.2} and {high:.2} m over the ground, the pot {pot:.2}");
}

/// Taken out and put back before the world moved, an object bears what it bore; undone again, what it bore comes down.
#[test]
fn what_an_object_bore_stays_when_it_is_put_back_at_once() {
    let mut w = world();
    let (table, on_it) = laid_table(&mut w);
    let before = heights(&w, on_it);
    w.apply_command(Command::RemoveObject { object: table, undo: UndoMode::Live });
    assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
    steps(&mut w, 120);
    let after = heights(&w, on_it);
    assert!((0..3).all(|k| (before[k] - after[k]).abs() < 0.01), "{before:.3?} before, {after:.3?} after");
    assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
    assert!(!w.objects.values().any(|o| o.name == "table"));
    steps(&mut w, 300);
    let [low, high, pot] = heights(&w, on_it);
    assert!(low < 0.1 && high < 0.3 && pot < 0.1, "the crates {low:.2} and {high:.2} m over the ground, the pot {pot:.2}");
}

/// A volume of `side` bricks a side, each of its bricks its own cells (one brick's, shared).
fn detailed(side: u32) -> SparseVolume {
    let mut brick = tp_voxel::Brick::new_filled(1);
    brick.set(3, 3, 3, 2);
    let mut v = SparseVolume::new(IVec3::splat(side as i32 * 16));
    for i in 0..side * side * side {
        v.insert_brick(tp_voxel::BrickKey::new(i % side, i / side % side, i / side / side), brick.clone(), 4096);
    }
    v
}

#[test]
fn the_log_holds_as_many_objects_taken_out_as_it_says() {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let held = |w: &VoxelWorld| -> usize {
        w.transactions.undo_stack.iter().filter_map(|e| e.objects.as_ref()).flat_map(|o| &o.gone).map(|o| o.volume.bricks.len() * tp_voxel::BRICK_CELLS).sum()
    };
    let most = tp_world::transactions::MAX_LOG_BYTES;
    // (40 of 4 MB)
    for k in 0..40 {
        let id = w.add_object("thing", Mode::Static, detailed(10), DVec3::X * 2.0 * f64::from(k), DQuat::IDENTITY);
        w.apply_command(Command::RemoveObject { object: id, undo: UndoMode::Live });
    }
    let (n, bytes) = (w.transactions.undo_stack.len(), held(&w));
    println!("{n} edits kept, {} MB of objects, {} MB told", bytes >> 20, w.transactions.total_bytes >> 20);
    assert!(bytes <= most && bytes > most / 2, "{} MB held of {} MB at most", bytes >> 20, most >> 20);
    assert!((bytes..bytes + 1024 * n).contains(&w.transactions.total_bytes), "{} told, {bytes} held", w.transactions.total_bytes);
    // (undone and done again, told as before)
    for _ in 0..5 {
        assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
    }
    assert!((held(&w)..held(&w) + 1024 * n).contains(&w.transactions.total_bytes));
    for _ in 0..5 {
        assert!(matches!(w.apply_command(Command::Redo), CommandOutcome::Redone(_)));
    }
    assert!((held(&w)..held(&w) + 1024 * n).contains(&w.transactions.total_bytes) && held(&w) == bytes);
    // (one larger than the log: it alone is kept, and comes back)
    let id = w.add_object("great", Mode::Static, detailed(26), DVec3::ZERO, DQuat::IDENTITY);
    w.apply_command(Command::RemoveObject { object: id, undo: UndoMode::Live });
    assert_eq!(w.transactions.undo_stack.len(), 1);
    assert!(matches!(w.apply_command(Command::Undo { mode: UndoMode::Live }), CommandOutcome::Undone(_)));
    assert!(w.objects.values().any(|o| o.name == "great"));
}

#[test]
fn a_block_is_whole_bricks_and_its_edges_cell_for_cell() {
    let block = |dims_cm: [i32; 3], material: u8, mode: Mode| Command::AddBlock { name: "block".into(), origin: DVec3::Y * 3.0, rotation: DQuat::IDENTITY, dims_cm, material, mode, undo: UndoMode::None };
    let mut detailed: Vec<String> = Vec::new();
    for (dims, m) in [([1, 1, 1], 1), ([16, 16, 16], 3), ([17, 1, 33], 2), ([40, 30, 50], 1), ([100, 16, 7], 200), ([0, -3, 5], 1), ([32, 32, 20], 0), ([64, 48, 80], 4)] {
        for mode in [Mode::Static, Mode::Rigid] {
            let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
            let CommandOutcome::Spawned(id) = w.apply_command(block(dims, m, mode)) else { panic!("{dims:?} not made") };
            let size = IVec3::from_array(dims).max(IVec3::ONE);
            let mut each = SparseVolume::new(size);
            for i in 0..size.x * size.y * size.z {
                each.set(i % size.x, i / size.x % size.y, i / size.x / size.y, m);
            }
            let v = &w.objects[id].volume;
            assert!(v.dims == size && v.solid_count == each.solid_count, "{dims:?}: {} cells for {}", v.solid_count, each.solid_count);
            assert_eq!(v.dense_all(), each.dense_all(), "{dims:?}");
            assert_eq!(v.counts, each.counts, "{dims:?}");
            let whole = if m == 0 { 0 } else { (size / 16).element_product() as usize };
            if v.uniform.len() != whole {
                detailed.push(format!("{dims:?}: {} bricks of {whole} whole", v.uniform.len()));
            }
            // (as a body: the same mass, the same boxes)
            if mode == Mode::Rigid && m != 0 {
                let other = w.add_object("each", mode, each, DVec3::Y * 3.0, DQuat::IDENTITY);
                let body = |k| {
                    let rb = &w.physics.bodies[w.objects[k].body.unwrap()];
                    (rb.mass(), rb.colliders().len(), rb.center_of_mass() - rb.translation())
                };
                assert_eq!(body(id), body(other), "{dims:?}");
            }
            w.refresh_statics();
            assert_eq!(w.static_view_problem(), None);
        }
    }
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let t = std::time::Instant::now();
    w.apply_command(block([400, 400, 400], 1, Mode::Static));
    println!("a block of 4 m: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = std::time::Instant::now();
    w.apply_command(block([400, 400, 400], 1, Mode::Rigid));
    println!("falling: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert!(detailed.is_empty(), "{detailed:#?}");
}
