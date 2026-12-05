//! The game SDK's torches (`tp_sdk::game::torches`): put down where the aim meets the ground or a wall, lit at once by the light the
//! object carries, refused under a ceiling, cleared.

use glam::{DQuat, DVec3};
use tp_sdk::game::torches::{TorchLook, clear_torches, place_torch, torch_request};
use tp_voxel::Palette;
use tp_world::{Command, CommandOutcome, Mode, UndoMode, VoxelWorld};

/// A flat ground (`new_empty`), its columns around the origin loaded; a stone wall from x = 1 m to 1.2 m, 1 m high, and a slab 2 m up.
fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    for cz in -2..=1 {
        for cx in -2..=1 {
            w.terrain.ensure_column(cx, cz, 0);
        }
    }
    let stone = w.palette.material_index("stone").unwrap();
    for (name, origin, dims_cm) in [("wall", DVec3::new(1.0, 0.0, -0.5), [20, 100, 100]), ("slab", DVec3::new(-0.5, 2.0, -0.5), [100, 20, 100])] {
        let block = Command::AddBlock { name: name.into(), origin, rotation: DQuat::IDENTITY, dims_cm, material: stone, mode: Mode::Static, undo: UndoMode::None };
        assert!(matches!(w.apply_command(block), CommandOutcome::Spawned(_)));
    }
    w.refresh_statics();
    w
}

#[test]
fn a_torch_stands_where_the_aim_meets_the_ground_and_carries_its_light() {
    let mut w = world();
    let hit = w.raycast(DVec3::new(0.3, 1.5, 0.3), DVec3::NEG_Y, 10.0).expect("the ground");
    let look = TorchLook { radius_m: 6.0, warmth: 1.0 };
    let oid = place_torch(&mut w, &hit, &look).expect("a torch on the ground");
    let lights: Vec<_> = w.objects[oid].world_lights().collect();
    assert_eq!(lights.len(), 1, "one light");
    let (at, color, radius) = lights[0];
    // (its flame 24.5 cm over the point: the stick 22 cm, half the flame's 5)
    assert!((at - (hit.point + DVec3::new(0.0, 0.245, 0.0))).length() < 0.011, "the light at {at} over {}", hit.point);
    assert_eq!(radius, 6.0);
    assert!(color.x > color.y && color.y > color.z, "a warm light: {color}");
    // (it stays where it was put, its light with it)
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    let (still, ..) = w.objects[oid].world_lights().next().unwrap();
    assert!((still - at).length() < 1e-6, "{still} for {at}");
    let mut ids = vec![oid];
    assert_eq!(clear_torches(&mut w, &mut ids), 1);
    assert!(!w.objects.contains_key(oid) && ids.is_empty());
}

#[test]
fn a_torch_hangs_out_from_a_wall_and_none_goes_under_a_ceiling() {
    let mut w = world();
    let look = TorchLook::default();
    let wall = w.raycast(DVec3::new(0.0, 0.5, 0.0), DVec3::X, 5.0).expect("the wall");
    assert!(wall.normal.x < -0.9, "the wall's face: {}", wall.normal);
    let r = torch_request(&w, &wall, &look).expect("a wall torch");
    assert_eq!(r.object.as_deref(), Some("wall"), "it rests on the wall");
    // (off the wall by half its width and a centimetre, its flame at the point)
    assert!((r.point.x - 0.97).abs() < 0.005 && (r.point.y - 0.28).abs() < 0.011, "{}", r.point);
    let oid = place_torch(&mut w, &wall, &look).expect("a torch on the wall");
    let (at, ..) = w.objects[oid].world_lights().next().unwrap();
    assert!((at.y - 0.525).abs() < 0.011 && at.x < 1.0, "its flame by the point: {at}");
    let ceiling = w.raycast(DVec3::new(0.0, 1.5, 0.0), DVec3::Y, 5.0).expect("the slab");
    assert!(torch_request(&w, &ceiling, &look).is_none());
    assert!(place_torch(&mut w, &ceiling, &look).is_err());
}

#[test]
fn a_torchs_warmth_goes_from_a_white_light_to_a_flame() {
    let white = TorchLook { radius_m: 4.0, warmth: 0.0 }.color();
    let flame = TorchLook { radius_m: 4.0, warmth: 1.0 }.color();
    assert!(white[0] - white[2] < 0.2, "{white:?}");
    assert!(flame[0] > 1.5 * flame[1] && flame[1] > 2.0 * flame[2], "{flame:?}");
}
