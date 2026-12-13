//! Objects put down together, taken out and put back (`PlaceGroup`, `RemoveObject`), and what a ray meets of them (`raycast_past`).

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use serde_json::json;
use tp_scene::{FsAssetSource, PartsPrefab, load_scene};
use tp_voxel::SparseVolume;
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
