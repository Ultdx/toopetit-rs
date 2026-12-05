//! The game SDK's tools, weather and events on a bare world: dig, build, blast and torch along an aim, undo; a dig's and a blast's size
//! within its limits; a named weather set in; a storm's lightning told with its thunder's delay.

use glam::DVec3;
use tp_sdk::game::events::{EventPump, GameEvent, SOUND_SPEED};
use tp_sdk::game::tools::{Aim, BLAST_RADIUS, DIG_RADIUS, Hotbar, Tool, ToolOutcome, undo, use_tool};
use tp_sdk::game::torches::TorchLook;
use tp_sdk::game::weather::{add_weather, set_weather, weather_at};
use tp_voxel::Palette;
use tp_world::{FIXED_DT, VoxelWorld, WeatherPreset};

/// A flat ground (`new_empty`), its columns around the origin loaded.
fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    for cz in -2..=1 {
        for cx in -2..=1 {
            w.terrain.ensure_column(cx, cz, 0);
        }
    }
    w.refresh_statics();
    w
}

#[test]
fn the_tools_dig_build_blast_and_put_torches_down_along_an_aim() {
    let mut w = world();
    let down = Aim { from: DVec3::new(0.3, 2.0, 0.3), dir: DVec3::NEG_Y, reach: 10.0 };
    let changed = |o: ToolOutcome| match o {
        ToolOutcome::Changed(n) => n,
        o => panic!("{o:?}"),
    };
    assert!(changed(use_tool(&mut w, &Tool::Dig { radius: 0.3 }, &down, 1)) > 1000, "a hole dug");
    assert!(undo(&mut w).is_ok(), "the hole undone");
    let built = changed(use_tool(&mut w, &Tool::Build { material: "stone".into(), radius: 0.25 }, &down, 2));
    assert!(built > 1000, "a ball of stone built: {built}");
    match use_tool(&mut w, &Tool::Build { material: "no-such-matter".into(), radius: 0.25 }, &down, 3) {
        ToolOutcome::Refused(_) => {}
        o => panic!("{o:?}"),
    }
    let side = Aim { from: DVec3::new(-1.5, 0.5, -1.5), dir: DVec3::new(1.0, -0.5, 1.0).normalize(), reach: 10.0 };
    match use_tool(&mut w, &Tool::Explode { radius: 0.5, force: 1200.0 }, &side, 4) {
        ToolOutcome::Blast(GameEvent::Blast { cells, radius, .. }) => assert!(cells > 1000 && radius == 0.5, "{cells}"),
        o => panic!("{o:?}"),
    }
    // (on flat ground, away from the ball and the crater: on the ball's round top the place is taken)
    let flat = Aim { from: DVec3::new(1.0, 2.0, -1.0), ..down };
    match use_tool(&mut w, &Tool::Torch(TorchLook::default()), &flat, 5) {
        ToolOutcome::Torch(oid) => assert_eq!(w.objects[oid].lights.len(), 1),
        o => panic!("{o:?}"),
    }
    let up = Aim { dir: DVec3::Y, ..down };
    assert_eq!(use_tool(&mut w, &Tool::Dig { radius: 0.3 }, &up, 6), ToolOutcome::Nothing, "the sky");
    let mut bar = Hotbar::default();
    assert!(bar.hold(2) && bar.tool().map(Tool::name) == Some("Explode"));
    assert!(!bar.hold(20));
}

#[test]
fn a_digs_and_a_blasts_size_is_set_within_its_limits() {
    let mut dig = Tool::Dig { radius: 0.3 };
    assert_eq!(dig.set_size(100.0), Some(DIG_RADIUS.most));
    assert_eq!(dig.set_size(0.0), Some(DIG_RADIUS.least));
    assert_eq!(dig.size(), Some(DIG_RADIUS.least));
    assert_eq!(Tool::Slice.set_size(1.0), None, "a tool without a size");
    assert_eq!(Tool::Build { material: "stone".into(), radius: 0.25 }.size(), None, "a size the player does not set");
    let mut bar = Hotbar::default();
    assert_eq!(bar.tool().and_then(Tool::size), Some(DIG_RADIUS.default));
    assert_eq!(bar.scale_size(2.0), Some(DIG_RADIUS.default * 2.0));
    assert!(bar.hold(2) && bar.tool().and_then(Tool::size) == Some(BLAST_RADIUS.default));
    assert_eq!(bar.scale_size(1e3), Some(BLAST_RADIUS.most));
    assert!(bar.hold(4) && bar.scale_size(2.0).is_none(), "the slice has none");
    // (a size set past the limits in the tool's own value is held within them when used: a 1 mm dig digs a 5 cm ball, a blast of
    // 0.1 mm is a blast of 10 cm)
    let mut w = world();
    let down = Aim { from: DVec3::new(0.3, 2.0, 0.3), dir: DVec3::NEG_Y, reach: 10.0 };
    match use_tool(&mut w, &Tool::Dig { radius: 0.001 }, &down, 1) {
        ToolOutcome::Changed(n) => assert!(n > 100, "a half ball of 5 cm: {n} cells"),
        o => panic!("{o:?}"),
    }
    let aside = Aim { from: DVec3::new(-1.0, 2.0, -1.0), ..down };
    match use_tool(&mut w, &Tool::Explode { radius: 1e-4, force: 1200.0 }, &aside, 2) {
        ToolOutcome::Blast(GameEvent::Blast { radius, .. }) => assert_eq!(radius, BLAST_RADIUS.least),
        o => panic!("{o:?}"),
    }
}

#[test]
fn a_storms_lightning_is_told_with_its_thunders_delay() {
    let mut w = world();
    set_weather(&mut w, WeatherPreset::Rain).unwrap();
    for _ in 0..300 {
        w.step(FIXED_DT);
    }
    assert!(weather_at(&w, DVec3::ZERO).rain > 0.3, "it rains after 5 s");
    let storm: tp_scene::weather::WeatherEvent =
        serde_json::from_value(serde_json::json!({ "fade": 0, "storm": 1, "lightning": { "rate": 6 } })).unwrap();
    add_weather(&mut w, storm, false).unwrap();
    let listener = DVec3::new(0.0, 1.6, 0.0);
    let mut pump = EventPump::new();
    assert!(pump.take(&mut w, listener).is_empty(), "nothing before the first call's time");
    for _ in 0..240 {
        w.step(FIXED_DT);
    }
    let flashes: Vec<GameEvent> = pump.take(&mut w, listener).into_iter().filter(|e| matches!(e, GameEvent::Lightning { .. })).collect();
    assert!(!flashes.is_empty(), "4 s of a storm of 6 flashes a second");
    for f in &flashes {
        let GameEvent::Lightning { point, distance, thunder_in, .. } = f else { unreachable!() };
        assert!((point.distance(listener) - distance).abs() < 1e-9);
        assert!((thunder_in - distance / SOUND_SPEED).abs() < 1e-9);
    }
    assert!(pump.take(&mut w, listener).iter().all(|e| !matches!(e, GameEvent::Lightning { .. })), "each flash told once");
}
