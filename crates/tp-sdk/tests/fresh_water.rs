//! The fresh water a game gives its land (`LoadedScene::give_fresh_water`): its level where it is and nowhere else, as wide and as deep as it says; swum in, its
//! bank left; what is wrong with it refused. On the beach of `scenes/test-shore.json` (its ground at 2 m, west of x = 0).

use std::path::Path;

use glam::DVec3;
use tp_physics::{Medium, Swim};
use tp_scene::{FreshWater, FsAssetSource, Lake, LoadedScene, River, load_scene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_world::{FIXED_DT, VoxelWorld};

fn shore() -> LoadedScene {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    load_scene("test-shore", &source).unwrap()
}

/// A river along z at x = -12, 4 m wide then 8, its level from 5 m down to 4; a pool shaped as an L at 3.5 m, between x = -6 and -1, z = -8 and 8.
fn water() -> FreshWater {
    FreshWater {
        rivers: vec![River { points: vec![[-12.0, -20.0, 5.0, 2.0], [-12.0, 0.0, 4.0, 4.0], [-12.0, 20.0, 4.0, 4.0]] }],
        lakes: vec![Lake { contour: vec![[-6.0, -8.0], [-1.0, -8.0], [-1.0, 8.0], [-3.0, 8.0], [-3.0, 0.0], [-6.0, 0.0]], level: 3.5 }],
    }
}

fn world(water: FreshWater) -> VoxelWorld {
    let mut loaded = shore();
    loaded.give_fresh_water(water).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    w.play_water(&loaded, tp_world::WATER_SPEED);
    w.focus = DVec3::new(-10.0, 2.0, 0.0);
    w.terrain.preload_around(w.focus, 0, 64);
    w.refresh_statics();
    w
}

#[test]
fn it_stands_where_it_is_given_and_nowhere_else() {
    let w = world(water());
    let at = |x: f64, z: f64| w.water_level_at(x, z, None);
    // (straight from a point to the next: its level, its width)
    for (z, level, half) in [(-20.0, 5.0, 2.0), (-10.0, 4.5, 3.0), (0.0, 4.0, 4.0), (13.0, 4.0, 4.0)] {
        assert!(at(-12.0, z).is_some_and(|l| (l - level).abs() < 1e-9), "at z = {z}: {:?}", at(-12.0, z));
        for side in [-1.0, 1.0] {
            assert!(at(-12.0 + side * (half - 0.02), z).is_some() && at(-12.0 + side * (half + 0.02), z).is_none(), "its edge at z = {z}");
        }
    }
    for (x, z, held) in [(-5.0, -4.0, true), (-2.0, 4.0, true), (-5.0, 4.0, false), (-0.9, -4.0, false), (-3.5, 0.1, false)] {
        assert_eq!(at(x, z), held.then_some(3.5), "the pool at {x}, {z}");
    }
    // (its strips as drawn: what the pool covers, to a strip's width)
    let strips: f64 = w.standing_rivers().unwrap().segments().iter().filter(|s| s[7] < 0.0).map(|s| f64::from((s[4] - s[0]) * 2.0 * (s[3] - 0.02))).sum();
    assert!((strips - (5.0 * 8.0 + 2.0 * 8.0)).abs() < 0.1, "{strips} m2 drawn");
}

#[test]
fn it_is_swum_in_and_left_by_its_bank() {
    let mut w = world(water());
    let swim = Swim { depth: 1.25, surface: 1.3, under: 1.1, sprint: 2.0 };
    let y = w.terrain.ground_height_m(-17.5, 0.0);
    spawn_character(&mut w, "hero", "human", None, DVec3::new(-17.5, y + 0.05, 4.0), 0.0).unwrap();
    let mut c = CharacterController::new("hero");
    (c.hoist, c.swim) = (Some(2.2), Some(swim));
    let mut was = Vec::new();
    // (toward +x, across the river: 2 m over the beach)
    let ahead = Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() };
    for _ in 0..60 * 14 {
        c.before_step(&mut w, &ahead).unwrap();
        w.step(FIXED_DT);
        let s = character_state(&w, "hero").unwrap();
        if was.last() != Some(&s.medium) {
            was.push(s.medium);
        }
        if s.feet.x > -7.4 {
            break;
        }
    }
    // (out of it, down to the beach: its water ends there, 2 m over it)
    for _ in 0..60 {
        c.before_step(&mut w, &Controls::default()).unwrap();
        w.step(FIXED_DT);
    }
    let s = character_state(&w, "hero").unwrap();
    assert!(was.contains(&Medium::Swimming) && s.grounded && s.feet.x > -7.4 && (s.feet.y - w.terrain.ground_height_m(s.feet.x, s.feet.z)).abs() < 0.05, "{was:?}, {s:?}");
}

#[test]
fn what_is_wrong_with_it_is_refused() {
    let river = |p: Vec<[f64; 4]>| FreshWater { rivers: vec![River { points: p }], lakes: Vec::new() };
    let pool = |contour: Vec<[f64; 2]>, level: f64| FreshWater { rivers: Vec::new(), lakes: vec![Lake { contour, level }] };
    let a = [0.0, 0.0, 1.0, 2.0];
    for (wrong, why) in [
        (river(vec![a]), "river 0: two points"),
        (river(vec![a, [1.0, 0.0, f64::NAN, 2.0]]), "river 0"),
        (river(vec![a, [1.0, 0.0, 1.0, 0.0]]), "half a width"),
        (pool(vec![[0.0, 0.0], [1.0, 0.0]], 1.0), "lake 0"),
        (pool(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], f64::INFINITY), "lake 0: a level"),
    ] {
        let mut loaded = shore();
        let said = loaded.give_fresh_water(wrong).unwrap_err().to_string();
        assert!(said.contains(why), "{said}");
        assert!(loaded.description.fresh_water.is_none());
    }
}
