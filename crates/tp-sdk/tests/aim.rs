//! What the player aims at (`tp_sdk::game::aim`): the view as it is drawn, a wall pulling it in; a corner that hides the place from the
//! character and not from the view over its shoulder; the character's own body and its tool never met.

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_scene::FsAssetSource;
use tp_scene::models::read_scene_model;
use tp_sdk::game::aim::{aim, eyes_of, sight};
use tp_sdk::game::camera::CameraRig;
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::held::{HeldKind, hold_tool};
use tp_sdk::game::input::View;
use tp_sdk::game::torches::TorchLook;
use tp_voxel::{Palette, SparseVolume};
use tp_world::{FIXED_DT, Mode, VoxelWorld, WorldHitTarget};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// A bare world, a character at its origin, a pickaxe in hand.
fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    for cz in -16..16 {
        for cx in -16..16 {
            w.terrain.ensure_column(cx, cz, 0);
        }
    }
    w.refresh_statics();
    assert!(Path::new(SCENES).is_dir());
    let m = read_scene_model("test-models", "human", &FsAssetSource::new(SCENES)).unwrap().unwrap();
    w.add_model(&m).unwrap();
    spawn_character(&mut w, "hero", "human", None, DVec3::new(0.0, 0.02, 0.0), 180.0).unwrap();
    hold_tool(&mut w, "hero", HeldKind::Pickaxe, None, &TorchLook::default()).unwrap();
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    w
}

struct Solid(u8);

impl tp_voxel::VoxelGenerator for Solid {
    fn at(&self, _: i32, _: i32, _: i32) -> u8 {
        self.0
    }
}

/// A static block of stone `size` m from its lower corner `at`.
fn block(w: &mut VoxelWorld, name: &str, at: DVec3, size: DVec3) {
    let stone = w.palette.material_index("stone").unwrap();
    let v = SparseVolume::from_generator((size * 100.0).round().as_ivec3(), &Solid(stone), None);
    w.add_object(name, Mode::Static, v, at, DQuat::IDENTITY);
    w.step(FIXED_DT);
}

/// The view over the shoulder, looking along −z and down by `pitch`.
fn view(w: &VoxelWorld, yaw: f64, pitch: f64) -> View {
    CameraRig::default().view(w, "hero", DVec3::new(0.0, 0.02, 0.0), yaw, pitch, 1.0)
}

#[test]
fn the_tools_ray_ends_where_the_view_looks() {
    let mut w = world();
    for (yaw, pitch) in [(0.0, -0.5), (0.4, -0.3), (2.0, -0.7), (-1.2, -0.25)] {
        let v = view(&w, yaw, pitch);
        let s = sight(&w, &v, Some("hero"), 40.0, &[]).unwrap();
        assert!(s.clear && matches!(s.hit.target, WorldHitTarget::Terrain { .. }), "{s:?}");
        let a = aim(&mut w, &v, Some("hero"), 12.0);
        let h = w.raycast(a.from, a.dir, a.reach).expect("the ground");
        assert!(h.point.distance(s.hit.point) < 0.03, "{} against {}", h.point, s.hit.point);
        assert!(a.from.distance(eyes_of(&w, "hero").unwrap()) < 0.8 && a.reach <= 12.0);
        // (out of its reach: not within it)
        assert!(!s.within(s.distance - 0.1) && s.within(s.distance + 0.1));
    }
}

#[test]
fn a_wall_behind_the_character_hides_nothing_before_it() {
    let mut w = world();
    // (a wall 60 cm behind it, a low block 80 cm before it: the eye held at a few decimetres, not at 2.8 m)
    block(&mut w, "wall", DVec3::new(-3.0, 0.0, 0.6), DVec3::new(6.0, 4.0, 0.2));
    block(&mut w, "crate", DVec3::new(-1.0, 0.0, -1.3), DVec3::new(2.4, 1.2, 0.5));
    let v = view(&w, 0.0, -0.35);
    let head = DVec3::new(0.42, 1.44, 0.0);
    assert!(v.eye.distance(head) < 0.9, "pulled in: {}", v.eye);
    let s = sight(&w, &v, Some("hero"), 20.0, &[]).unwrap();
    let WorldHitTarget::StaticObject(o) = s.hit.target else { panic!("{s:?}") };
    assert!(w.objects[o].name == "crate" && s.clear);
    let a = aim(&mut w, &v, Some("hero"), 4.0);
    let h = w.raycast(a.from, a.dir, a.reach).unwrap();
    assert!(h.point.distance(s.hit.point) < 0.03, "{} against {}", h.point, s.hit.point);
    // (the view's ray moved ahead by the camera's distance, as the demo did: past the crate)
    let moved = w.raycast(v.eye + v.forward() * 2.8, v.forward(), 8.0);
    assert!(moved.is_none_or(|h| h.point.distance(s.hit.point) > 0.5));
}

#[test]
fn a_corner_hides_from_the_character_what_its_shoulder_sees() {
    let mut w = world();
    // (a post before its face; the view passes it on the right)
    block(&mut w, "post", DVec3::new(-0.45, 0.0, -0.9), DVec3::new(0.55, 2.4, 0.2));
    block(&mut w, "target", DVec3::new(-1.5, 0.0, -4.0), DVec3::new(4.0, 3.0, 0.2));
    let v = view(&w, -0.08, 0.0);
    let s = sight(&w, &v, Some("hero"), 20.0, &[]).unwrap();
    let name = |w: &VoxelWorld, t: &WorldHitTarget| match t {
        WorldHitTarget::StaticObject(o) => w.objects[*o].name.clone(),
        t => format!("{t:?}"),
    };
    assert_eq!(name(&w, &s.hit.target), "target");
    assert!(!s.clear && !s.within(20.0), "hidden from the character: {s:?}");
    let a = aim(&mut w, &v, Some("hero"), 8.0);
    let h = w.raycast(a.from, a.dir, a.reach).unwrap();
    assert_eq!(name(&w, &h.target), "post", "its tool meets the post");
    // (past what is told: the post ignored)
    assert!(sight(&w, &v, Some("hero"), 20.0, &["post"]).unwrap().clear);
    // (no character: the view's own ray)
    let free = aim(&mut w, &v, None, 8.0);
    assert!(free.from == v.eye && free.reach == 8.0 && sight(&w, &v, None, 20.0, &[]).unwrap().clear);
}
