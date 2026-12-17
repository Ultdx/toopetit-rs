//! A character the player walks, off the ground (`hoist`, `climb`, `swim`) in a world of terrain, objects and sea (`scenes/test-shore.json`):
//! over a block, up a cliff and no higher than it may, out to sea, under it, out by the quay; and what is asked wrongly, refused.

use std::path::Path;

use glam::{DQuat, DVec3};
use serde_json::json;
use tp_physics::{Medium, Swim};
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::character::{CharacterController, CharacterState, ClimbLimits, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, UndoMode, VoxelWorld};

const SWIM: Swim = Swim { depth: 1.25, surface: 1.3, under: 1.1, sprint: 2.0 };

struct Play {
    w: VoxelWorld,
    ctl: CharacterController,
    was: Vec<Medium>,
}

impl Play {
    fn at(at: [f64; 2]) -> Self {
        Self::among(at, None, &[])
    }
    /// At `at`, its feet at `y` (none: on the ground), among blocks of stone: where each begins (world m) and how large it is (cm).
    fn among(at: [f64; 2], y: Option<f64>, blocks: &[(DVec3, [i32; 3])]) -> Self {
        let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
        let loaded = load_scene("test-shore", &source).unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.play_water(&loaded, tp_world::WATER_SPEED);
        let mut p = Self { w, ctl: CharacterController::new("hero"), was: Vec::new() };
        p.follow(DVec3::new(at[0], 2.0, at[1]));
        let stone = p.w.palette.material_index("stone").unwrap();
        for &(origin, dims_cm) in blocks {
            let block = Command::AddBlock { name: "block".into(), origin, rotation: DQuat::IDENTITY, dims_cm, material: stone, mode: Mode::Static, undo: UndoMode::None };
            assert!(matches!(p.w.apply_command(block), CommandOutcome::Spawned(_)));
        }
        p.w.refresh_statics();
        let y = y.unwrap_or_else(|| p.w.terrain.ground_height_m(at[0], at[1]));
        spawn_character(&mut p.w, "hero", "human", None, DVec3::new(at[0], y + 0.05, at[1]), 0.0).unwrap();
        (p.ctl.hoist, p.ctl.climb, p.ctl.swim) = (Some(2.2), Some(ClimbLimits { pace: 0.9, most: Some(6.0) }), Some(SWIM));
        p.run(&Controls::default(), 0.5);
        p.was = vec![p.state().medium];
        p
    }
    fn follow(&mut self, at: DVec3) {
        self.w.focus = at;
        self.w.terrain.preload_around(at, 0, 64);
    }
    fn state(&self) -> CharacterState {
        character_state(&self.w, "hero").unwrap()
    }
    /// So controlled until it stands at least `high`, `seconds` at most.
    fn up_to(&mut self, c: &Controls, high: f64, seconds: f64) -> CharacterState {
        for _ in 0..(seconds * 60.0) as i32 {
            let s = self.run(c, 1.01 / 60.0);
            if s.grounded && s.feet.y > high {
                break;
            }
        }
        self.state()
    }
    fn run(&mut self, c: &Controls, seconds: f64) -> CharacterState {
        for _ in 0..(seconds * 60.0) as i32 {
            self.ctl.before_step(&mut self.w, c).unwrap();
            self.w.step(FIXED_DT);
            self.ctl.after_step(&self.w);
            let s = self.state();
            self.w.focus = s.feet;
            if self.was.last() != Some(&s.medium) {
                self.was.push(s.medium);
            }
        }
        self.state()
    }
}

/// Forward, the view toward +x (`1.0`) or -x.
fn toward(x: f64) -> Controls {
    Controls { forward: 1.0, yaw: x * std::f64::consts::FRAC_PI_2, ..Default::default() }
}

#[test]
fn a_character_hauls_itself_onto_a_block_and_climbs_a_cliff_as_high_as_it_may() {
    // (the block: 1.5 m over the beach, its side at x = -14)
    let mut p = Play::at([-16.0, 10.0]);
    let s = p.run(&toward(1.0), 2.1);
    assert!(s.medium == Medium::Ground && s.grounded && (s.feet.y - 3.5).abs() < 0.03 && s.feet.x > -14.0 && s.feet.x < -12.0, "on the block: {s:?}, {:?}", p.was);
    assert_eq!(p.was, [Medium::Ground, Medium::Hoisting, Medium::Ground]);

    // (the cliff: 9 m, its side at x = -21)
    let mut p = Play::at([-18.0, 0.0]);
    let s = p.run(&toward(-1.0), 5.0);
    assert!(s.medium == Medium::Climbing && !s.grounded && s.feet.y > 4.0 && s.wall.is_some_and(|n| n[0] > 0.99) && (s.vy - 0.9).abs() < 0.05, "{s:?}, {:?}", p.was);
    assert!((s.heading - 270.0).abs() < 3.0, "its face to the cliff: {}", s.heading);
    let held = p.run(&Controls::default(), 1.0);
    assert!((held.feet - s.feet).length() < 0.05 && held.medium == Medium::Climbing, "it holds: {held:?}");
    let top = p.run(&toward(-1.0), 6.0);
    assert!((top.feet.y - 8.0).abs() < 0.06 && top.medium == Medium::Climbing, "6 m over the beach: {top:?}");
    // (no strength left: its climb taken, it falls; a ledge within its reach it can still take)
    p.ctl.climb = None;
    let s = p.run(&Controls::default(), 2.0);
    assert!(s.grounded && s.medium == Medium::Ground && (s.feet.y - 2.0).abs() < 0.05, "{s:?}, {:?}", p.was);
    // (higher than it: over the top)
    p.ctl.climb = Some(ClimbLimits { pace: 2.0, most: None });
    let s = p.up_to(&toward(-1.0), 10.0, 8.0);
    assert!(s.grounded && (s.feet.y - 10.9).abs() < 0.05, "over the cliff: {s:?}, {:?}", p.was);
}

#[test]
fn a_character_swims_dives_and_leaves_the_water_by_the_quay() {
    let mut p = Play::at([2.0, 0.0]);
    let s = p.run(&toward(1.0), 10.0);
    assert!(s.medium == Medium::Swimming && !s.grounded, "{s:?}, {:?}", p.was);
    assert!(s.head_depth.is_some_and(|d| (d + 0.45).abs() < 0.25), "its head out: {s:?}");
    assert!(p.was == [Medium::Ground, Medium::Swimming], "no going to and fro: {:?}", p.was);
    let from = s.feet.x;
    let fast = p.run(&Controls { sprint: true, ..toward(1.0) }, 1.0);
    assert!((fast.feet.x - from - 2.0).abs() < 0.1, "{} m in a second", fast.feet.x - from);
    // (under water by the key that crouches on land, and up by the one that jumps)
    let down = p.run(&Controls { crouch: true, ..Default::default() }, 2.0);
    assert!(down.medium == Medium::Diving && down.head_depth.is_some_and(|d| d > 0.8) && down.vy < -0.9 && down.height == 1.7, "{down:?}");
    let kept = p.run(&Controls::default(), 2.0);
    assert!((kept.feet.y - down.feet.y).abs() < 0.3 && kept.medium == Medium::Diving, "{down:?} then {kept:?}");
    let up = p.run(&Controls { jump: true, ..Default::default() }, 4.0);
    assert!(up.medium == Medium::Swimming, "{up:?}");
    // (made to sink, whatever is asked)
    p.ctl.rise = Some(-1.0);
    let sunk = p.run(&Controls { jump: true, ..Default::default() }, 2.0);
    assert!(sunk.medium == Medium::Diving, "{sunk:?}");
    p.ctl.rise = None;
    p.run(&Controls { jump: true, ..Default::default() }, 5.0);
    // (the quay: half a metre over the sea, from x = 26)
    let s = p.up_to(&toward(1.0), 0.4, 14.0);
    assert!(s.grounded && (s.feet.y - 0.5).abs() < 0.04 && s.feet.x > 26.0, "on the quay: {s:?}, {:?}", p.was);
    assert!(p.was.contains(&Medium::Hoisting) && s.head_depth.is_none_or(|d| d < 0.0));
}

#[test]
fn a_character_given_none_of_it_walks_as_before() {
    let mut p = Play::at([-18.0, 0.0]);
    (p.ctl.hoist, p.ctl.climb, p.ctl.swim) = (None, None, None);
    let s = p.run(&toward(-1.0), 4.0);
    assert!(s.grounded && (s.feet.y - 2.0).abs() < 0.05 && p.was == [Medium::Ground], "{s:?}, {:?}", p.was);
    let mut p = Play::at([4.0, 0.0]);
    (p.ctl.hoist, p.ctl.climb, p.ctl.swim) = (None, None, None);
    let s = p.run(&toward(1.0), 4.0);
    assert!(s.medium == Medium::Ground && s.feet.y < -3.0 && s.head_depth.is_some_and(|d| d > 1.0), "on the bottom: {s:?}");
}

#[test]
fn what_is_asked_wrongly_is_refused_and_changes_nothing() {
    let mut p = Play::at([-16.0, 0.0]);
    for (wrong, what) in [
        (json!({ "hoist": 40 }), "hoist"),
        (json!({ "climb": { "most": 3 } }), "climb.pace"),
        (json!({ "swim": { "depth": 9, "surface": 1 } }), "swim.depth"),
        (json!({ "hoist": 1.0, "swim": { "surface": "fast" } }), "swim.surface"),
    ] {
        let mut c = wrong.clone();
        (c["type"], c["id"]) = (json!("actor/v1"), json!("hero"));
        let CommandOutcome::Refused(why) = p.w.apply_command(Command::ModelActor(c)) else { panic!("{wrong} taken") };
        assert!(why.contains(what), "{why}");
    }
    let a = p.w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
    assert_eq!((a.moves.hoist, a.moves.swim), (Some(2.2), Some(SWIM)));
}

/// What a step costs on foot, against a wall with nothing to hold, up a cliff and in the sea: `cargo test --release -p tp-sdk --test moves -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn what_a_step_costs() {
    for (what, at, x, after, climbs) in [("walking", [-18.0, 4.0], 1.0, 0.2, true), ("against a wall", [-18.0, 0.0], -1.0, 1.5, false), ("climbing", [-18.0, 0.0], -1.0, 1.5, true), ("swimming", [12.0, 0.0], 1.0, 2.0, true)] {
        let mut p = Play::at(at);
        if !climbs {
            (p.ctl.hoist, p.ctl.climb) = (Some(1.0), None);
        }
        p.run(&toward(x), after);
        let n = 120;
        let began = std::time::Instant::now();
        for _ in 0..n {
            p.ctl.before_step(&mut p.w, &toward(x)).unwrap();
            p.w.step(FIXED_DT);
        }
        println!("{what}: {:.3} ms a step of the world, {:?}", began.elapsed().as_secs_f64() * 1000.0 / n as f64, p.state().medium);
    }
}

/// A thin wall higher than it hauls itself onto, the floor under it another object: climbed, then gone over, the floor behind it seen from up there.
#[test]
fn a_thin_wall_on_a_floor_of_its_own_is_gone_over() {
    let floor = DVec3::new(-20.0, 60.0, 0.0);
    let blocks = [(floor - DVec3::new(1.5, 0.2, 1.5), [300, 20, 300]), (floor - DVec3::Z * 1.5, [4, 300, 300])];
    let mut p = Play::among([floor.x - 0.8, 0.0], Some(floor.y), &blocks);
    p.ctl.climb = Some(ClimbLimits { pace: 0.9, most: Some(2.3) });
    for _ in 0..360 {
        p.run(&toward(1.0), 1.01 / 60.0);
        if p.state().feet.x > floor.x + 0.5 {
            break;
        }
    }
    let s = p.state();
    assert!(s.feet.x > floor.x + 0.5 && s.feet.y > floor.y - 0.1 && p.was.contains(&Medium::Climbing), "at {}, {:?}", s.feet - floor, p.was);
}
