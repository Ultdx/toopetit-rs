//! What players do to each other and to the world, seen alike by all, one who comes after too: the weather in every parameter and the
//! hour, furniture put down, a machine's motor, a player knocked down, hurt and up again, clips and paces.

mod common;

use common::{Game, scene};
use glam::DVec3;
use serde_json::json;
use tp_scene::FsAssetSource;
use tp_scene::weather::{WeatherEvent, WeatherFields, WeatherFront, WeatherLightning};
use tp_sdk::game::characters::{character_model, set_limp, spawn_character};
use tp_world::{Command, PlaceLight, PlaceRequest, VoxelWorld, WeatherCommand, WeatherPreset};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

/// The whole sky of `w` at time `t`: its state here and there, its sea, its snow, the bolts of the minute before.
fn sky(w: &VoxelWorld, t: f64) -> String {
    let s = &mut w.scene_weather.clone();
    let at: Vec<String> = [[0.0, 0.0], [350.0, -120.0], [-4000.0, 2500.0]].iter().map(|p| format!("{:?}", s.state_at(p[0], p[1], t))).collect();
    format!("{:?} {at:?} {:?} {} {:?} {}", s.state(t), s.sea(t), s.snow_depth(t), w.sun_hour, w.pace.time_scale)
}

#[test]
fn the_weather_in_every_parameter_and_the_hour_are_every_players() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.server.options.allow_time_scale = true;
    let at = g.server_world.focus;
    for _ in 0..2 {
        g.join(&loaded, id, at);
    }
    let every = |a: f64| WeatherFields {
        clouds: Some(a),
        storm: Some(a * 0.7),
        rain: Some(a * 0.5),
        snow: Some(a * 0.3),
        wind: Some(3.0 + a * 20.0),
        wind_dir: Some(a * 6.0),
        sea: Some(a * 4.0),
        gust: Some(a * 0.8),
        lying: Some(a * 12.0),
        ..Default::default()
    };
    let front = WeatherFront { dir: Some(0.7), speed: Some(22.0), from: Some([-3000.0, 400.0]), ahead: Some(900.0), behind: Some(4000.0), ..Default::default() };
    let bolts = WeatherLightning { rate: Some(2.0), ground: Some(0.5), radius: Some(1.2), length: Some(9000.0), ..Default::default() };
    let weathers = [
        WeatherPreset::Storm.command_at([at.x, at.z], true),
        WeatherPreset::Blizzard.command_at([at.x, at.z], false),
        WeatherCommand { event: Some(WeatherEvent { fade: Some(2.0), fields: every(0.8), ..Default::default() }), clear: false, drop_fronts: false },
        WeatherCommand {
            event: Some(WeatherEvent { fade: Some(5.0), fields: every(0.35), front: Some(front), lightning: Some(bolts), ..Default::default() }),
            clear: false,
            drop_fronts: true,
        },
        WeatherPreset::Clear.command_at([at.x, at.z], false),
    ];
    let mut skies = std::collections::HashSet::new();
    for (k, c) in weathers.into_iter().enumerate() {
        g.clients[k % 2].1.apply_command(Command::Weather(c));
        g.clients[(k + 1) % 2].1.apply_command(Command::SunHour { hour: (k != 4).then_some(5.0 + k as f32 * 3.5) });
        g.step(40);
        if k == 3 {
            g.join(&loaded, id, at);
            g.step(10);
        }
        for ahead in [0.0, 1.0, 30.0, 400.0] {
            let t = g.server_world.weather_time() + ahead;
            let mine = sky(&g.server_world, t);
            for (i, (_, w)) in g.clients.iter().enumerate() {
                assert_eq!(sky(w, t), mine, "weather {k}, {ahead} s ahead, client {i}");
            }
            skies.insert(mine);
        }
    }
    assert!(skies.len() > 12, "the weathers differ: {}", skies.len());
    // (the time slowed by one: slowed for all)
    g.clients[0].1.apply_command(Command::SetTimeScale { scale: 0.5 });
    g.step(12);
    assert_eq!(g.server_world.pace.target_scale, 0.5);
    assert!(g.clients.iter().all(|(_, w)| w.pace.time_scale == g.server_world.pace.time_scale));
    // (the same clock: the bolts, the waves and the clouds are at the same place at the same time)
    for (_, w) in &g.clients {
        assert!(w.tick.abs_diff(g.server_world.tick) <= 4, "{} {}", w.tick, g.server_world.tick);
        assert!((w.weather_time() - w.tick as f64 * tp_world::FIXED_DT).abs() < 1e-6);
    }
}

#[test]
fn furniture_put_down_and_a_machines_motor_are_every_players() {
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let car = g.server_world.objects.values().find(|o| o.name == "car").map(|o| o.position).unwrap();
    g.server_world.focus = car;
    for _ in 0..2 {
        g.join(&loaded, id, car);
    }
    g.step(60);
    let text = std::fs::read_to_string(format!("{SCENES}/prefabs/furniture.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let list = value.get("prefabs").unwrap_or(&value).as_object().unwrap().clone();
    let mut put = 0;
    for (k, (name, prefab)) in list.iter().enumerate() {
        let Ok(prefab) = serde_json::from_value::<tp_scene::ObjectDocument>(prefab.clone()) else { continue };
        let at = car + DVec3::new(-4.0 + (k % 5) as f64 * 2.2, 0.0, 5.0 + (k / 5) as f64 * 2.2);
        let y = g.server_world.terrain.ground_height_m(at.x, at.z);
        let light = (name == "lantern").then_some(PlaceLight::default());
        let request = PlaceRequest {
            point: DVec3::new(at.x, y, at.z),
            prefab: tp_scene::PartsPrefab { size: None, parts: Vec::new() },
            design: Some(Box::new(prefab)),
            material: None,
            light,
            yaw: 30.0 * k as f64,
            name: Some(format!("my-{name}")),
            object: None,
            dry_run: false,
            clear: false,
        };
        g.clients[k % 2].1.apply_command(Command::Place(Box::new(request)));
        put += 1;
    }
    assert!(put >= 8, "{put} pieces");
    g.step(60);
    g.join(&loaded, id, car);
    g.step(60);
    let placed: Vec<_> = g.server_world.objects.values().filter(|o| o.name.starts_with("placed-")).collect();
    assert_eq!(placed.len(), put, "{:?}", g.clients.iter().map(|c| &c.0.replies).collect::<Vec<_>>());
    for o in &placed {
        for (i, (_, w)) in g.clients.iter().enumerate() {
            let shown = format!("{}__0", o.name);
            let m = w.objects.values().find(|m| m.name == shown).unwrap_or_else(|| panic!("client {i}: no {shown}"));
            assert_eq!(m.volume.solid_count, o.volume.solid_count, "{shown}");
            assert!(m.position.distance(o.position) < 0.002 && m.lights.len() == o.lights.len() && m.label == o.label, "{shown}");
        }
    }
    // (one dug under by the other player falls, seen falling and lying by all)
    let crate_ = placed.iter().find(|o| o.label.as_deref().is_some_and(|l| l.contains("my-crate"))).or(placed.first()).unwrap();
    let (name, at, dims) = (crate_.name.clone(), crate_.position, crate_.volume.dims.as_dvec3() * 0.005);
    let q = crate_.rotation;
    let was = at.y;
    let c = at + q * DVec3::new(dims.x, 0.0, dims.z);
    let shape = tp_world::ModifyShape::Box { min: [c.x - 0.7, c.y - 0.6, c.z - 0.7], max: [c.x + 0.7, c.y - 0.001, c.z + 0.7] };
    let (op, undo) = (tp_world::ModifyOp::Remove, tp_world::UndoMode::Live);
    g.clients[1].1.apply_command(Command::ModifyVolume { shape, op, material: 0, only_materials: None, undo, targets: None });
    g.step(240);
    let find = |w: &VoxelWorld, n: &str| w.objects.values().find(|o| o.name == n).map(|o| o.position);
    println!(
        "dug under {name}: the ground at {:.2}, {:?}",
        g.server_world.terrain.column_surface(at.x + 0.2, at.z + 0.2).map_or(0.0, |s| s.0),
        g.server_world.objects.values().find(|o| o.name == name).map(|o| (o.mode, o.volume.solid_count, o.rests_on))
    );
    let Some(now) = find(&g.server_world, &name) else { return println!("{name} laid in the ground") };
    assert!(now.y < was - 0.1, "it fell: {was} to {}", now.y);
    for (i, (_, w)) in g.clients.iter().enumerate() {
        let there = find(w, &format!("{name}__0")).unwrap();
        assert!(there.distance(now) < 0.02, "client {i}: {there:?} for {now:?}");
    }
}

#[test]
fn a_player_knocked_down_by_another_lies_and_stands_up_alike_for_all() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.lag = 3;
    let dir = FsAssetSource::new(SCENES);
    character_model(&mut g.server_world, &[&dir]).unwrap();
    let at = g.server_world.focus;
    for i in 0..2 {
        g.join(&loaded, id, at);
        let (c, w) = &mut g.clients[i];
        let (p, yaw) = c.welcome.as_ref().unwrap().spawn.unwrap();
        let (m, clip, _) = character_model(w, &[&dir]).unwrap();
        spawn_character(w, "player", m, Some(clip), DVec3::from_array(p), yaw).unwrap();
        g.step(40);
    }
    g.step(60);
    let state = |w: &VoxelWorld, id: &str| {
        let there: Vec<&str> = w.model_actors.list.iter().map(|a| a.id.as_str()).collect();
        let a = &w.model_actors.list[w.model_actors.index_of(id).unwrap_or_else(|| panic!("no {id} among {there:?}"))];
        let hips = w.objects[a.parts[0]].position;
        (a.ragdoll, DVec3::from_array(a.p), hips, a.clip)
    };
    for w in std::iter::once(&g.server_world).chain(g.clients.iter().map(|c| &c.1)) {
        println!("{:?}", w.model_actors.list.iter().map(|a| (a.id.as_str(), a.p)).collect::<Vec<_>>());
    }
    // (the second knocks the first down)
    set_limp(&mut g.clients[1].1, "player__1", true, DVec3::new(90.0, 60.0, 0.0)).unwrap();
    g.step(150);
    // (come to rest, as long as its model takes to: a round one rolls on down the slope, and a client sees it where it was a moment before)
    for _ in 0..60 {
        let before = state(&g.server_world, "player__1").2;
        g.step(15);
        if state(&g.server_world, "player__1").2.distance(before) < 0.005 {
            break;
        }
    }
    g.step(15);
    let server = state(&g.server_world, "player__1");
    assert!(server.0, "down on the server");
    let mine = state(&g.clients[0].1, "player");
    let others = state(&g.clients[1].1, "player__1");
    assert!(mine.0 && others.0, "down for both");
    assert!(mine.2.distance(server.2) < 0.06 && others.2.distance(server.2) < 0.06, "where it lies: {server:?} {mine:?} {others:?}");
    // (he may not walk another's character, nor take it away)
    g.clients[1].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player__1", "move": [1.0, 0.0], "pace": 3.0 })));
    g.clients[1].1.apply_command(Command::ModelActor(json!({ "type": "actor-remove/v1", "id": "player__1" })));
    g.step(20);
    assert_eq!(g.clients[1].0.replies.iter().filter(|r| r.1.contains("another player's")).count(), 2, "{:?}", g.clients[1].0.replies);
    assert!(g.server_world.model_actors.index_of("player__1").is_some());
    // (it stands up again: for all, and walks on, foreseen again)
    set_limp(&mut g.clients[0].1, "player", false, DVec3::ZERO).unwrap();
    g.step(90);
    for (w, id) in [(&g.server_world, "player__1"), (&g.clients[0].1, "player")] {
        assert!(!state(w, id).0, "{id} up");
    }
    g.clients[0].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player", "move": [0.0, 1.0], "pace": 2.0 })));
    g.step(60);
    g.clients[0].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player", "move": null })));
    g.step(60);
    let (server, mine, others) = (state(&g.server_world, "player__1"), state(&g.clients[0].1, "player"), state(&g.clients[1].1, "player__1"));
    println!("after its walk: {server:?} {mine:?} {others:?}");
    assert!(mine.1.distance(server.1) < 0.05, "its own: {:?} for {:?}", mine.1, server.1);
    assert!(others.1.distance(server.1) < 0.1, "the other's sight of it: {:?} for {:?}", others.1, server.1);
    assert_eq!((mine.3, others.3), (server.3, server.3), "the same clip");
    // (an arm cut off: gone limp alone, for all and for one who comes then)
    let arm = {
        let a = &g.server_world.model_actors.list[g.server_world.model_actors.index_of("player__1").unwrap()];
        a.data.parts.iter().map(|p| p.name.clone()).find(|n| n.to_lowercase().contains("arm") && n.to_lowercase().contains('l')).expect("an arm")
    };
    g.clients[1].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player__1", "sever": arm })));
    g.step(90);
    g.join(&loaded, id, at);
    g.step(60);
    let limbs = |w: &VoxelWorld, id: &str| w.actor_state(w.model_actors.index_of(id).unwrap()).unwrap().limbs;
    let server = limbs(&g.server_world, "player__1");
    assert!(server[1] != 0, "{arm} cut");
    for (i, id) in ["player", "player__1", "player__1"].into_iter().enumerate() {
        assert_eq!(limbs(&g.clients[i].1, id), server, "client {i}");
        let (a, b) = (&g.server_world, &g.clients[i].1);
        let (pa, pb) = (&a.model_actors.list[a.model_actors.index_of("player__1").unwrap()], &b.model_actors.list[b.model_actors.index_of(id).unwrap()]);
        for (k, (x, y)) in pa.parts.iter().zip(&pb.parts).enumerate().filter(|(k, _)| pa.limp[*k]) {
            let d = a.objects[*x].position.distance(b.objects[*y].position);
            let same: Vec<_> = b.objects.iter().filter(|(_, o)| o.name == b.objects[*y].name).map(|(id, o)| (g.clients[i].0.handle_of(id), o.position, o.volume.solid_count)).collect();
            assert!(d < 0.05, "client {i}: limp part {k} {d} m off, {:?}: {same:?} for {:?}", b.objects[*y].name, a.objects[*x].position);
        }
    }
}

#[test]
fn a_connection_that_says_nothing_or_nonsense_is_closed_and_the_others_play_on() {
    use tp_net::Connection;
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.server.options.limits.hello_s = 1.5;
    let at = g.server_world.focus;
    g.join(&loaded, id, at);
    let mut silent = g.hub.connect();
    // (a pinger that never says who it is; a frame that is not one; one over the size a client may send)
    let mut garbage = g.hub.connect();
    garbage.send(vec![1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    let mut huge = g.hub.connect();
    huge.send(vec![0; tp_net::protocol::CLIENT_FRAME_MOST + 1]);
    g.step(5);
    assert!(silent.is_open(), "closed before its time");
    assert!(!huge.is_open(), "a frame over the most taken");
    let t = std::time::Instant::now();
    while t.elapsed().as_secs_f64() < 1.7 {
        g.step(1);
    }
    g.step(2);
    assert!(!silent.is_open() && !garbage.is_open());
    assert_eq!(g.server.players().len(), 1, "the player joined plays on");
    assert!(g.clients[0].0.problem.is_none());
    silent.close("");
}

#[test]
fn a_group_put_down_by_one_is_taken_out_by_another() {
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let car = g.server_world.objects.values().find(|o| o.name == "car").map(|o| o.position).unwrap();
    g.server_world.focus = car;
    for _ in 0..2 {
        g.join(&loaded, id, car);
    }
    g.step(60);
    let at = car + DVec3::new(-3.0, 0.0, 6.0);
    let y = g.server_world.terrain.ground_height_m(at.x, at.z) + 0.02;
    let plank = serde_json::json!({ "parts": [{ "at": [0, 0, 0], "size": [400, 6, 20], "material": "wood" }] });
    let requests: Vec<PlaceRequest> = (0..5)
        .map(|k| PlaceRequest {
            point: DVec3::new(at.x, y + 0.2, at.z + 0.25 * k as f64),
            prefab: serde_json::from_value(plank.clone()).unwrap(),
            design: None,
            material: None,
            light: None,
            yaw: 0.0,
            name: Some(format!("plank-{k}")),
            object: None,
            dry_run: false,
            clear: false,
        })
        .collect();
    g.clients[0].1.apply_command(Command::PlaceGroup { requests, undo: tp_world::UndoMode::Live });
    g.step(40);
    let count = |w: &VoxelWorld| w.objects.values().filter(|o| o.label.as_deref().is_some_and(|l| l.starts_with("plank-"))).count();
    assert_eq!((count(&g.server_world), count(&g.clients[0].1), count(&g.clients[1].1)), (5, 5, 5));
    // (the second player takes one, the first undoes what is left of his)
    let one = g.clients[1].1.objects.iter().find(|(_, o)| o.label.as_deref().is_some_and(|l| l.starts_with("plank-2"))).map(|(k, _)| k).unwrap();
    g.clients[1].1.apply_command(Command::RemoveObject { object: one, undo: tp_world::UndoMode::Live });
    g.step(40);
    assert_eq!((count(&g.server_world), count(&g.clients[0].1), count(&g.clients[1].1)), (4, 4, 4));
    g.clients[0].1.apply_command(Command::Undo { mode: tp_world::UndoMode::Live });
    g.step(40);
    assert_eq!((count(&g.server_world), count(&g.clients[0].1), count(&g.clients[1].1)), (0, 0, 0));
}

/// Rules that answer each player's question to that player alone, and tell everyone of it.
struct Answers;

impl tp_world::StepRules for Answers {
    fn on_action(&mut self, ctx: &mut tp_world::StepContext<'_>, a: &tp_world::StepAction) {
        ctx.send(&a.player, json!({ "answer": a.data }));
        ctx.emit(json!({ "asked": a.data }));
    }
}

#[test]
fn a_rules_event_for_one_player_reaches_that_one_the_host_too() {
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.server.options.host = Some("host".into());
    g.server_world.set_rules(Box::new(Answers));
    let at = g.server_world.focus;
    for _ in 0..2 {
        g.join(&loaded, id, at);
    }
    g.step(10);
    let mut pumps: Vec<tp_sdk::game::events::EventPump> = (0..3).map(|_| Default::default()).collect();
    let mut told = vec![Vec::new(); 3];
    g.server_world.action("ask", json!("host"), "", None);
    g.clients[0].1.action("ask", json!("first"), "", None);
    for _ in 0..30 {
        g.step(1);
        for (k, p) in pumps.iter_mut().enumerate() {
            let w = if k == 0 { &mut g.server_world } else { &mut g.clients[k - 1].1 };
            told[k].extend(p.take(w, at).into_iter().filter_map(|e| match e {
                tp_sdk::game::events::GameEvent::Rule(v) => Some(v.to_string()),
                _ => None,
            }));
        }
    }
    for t in &mut told {
        t.sort();
    }
    let all = [r#"{"asked":"first"}"#, r#"{"asked":"host"}"#].map(String::from);
    let with = |own: &str| [&[format!(r#"{{"answer":"{own}"}}"#)][..], &all[..]].concat();
    assert_eq!(told, [with("host"), with("first"), all.to_vec()]);
}

/// A player's aim over the bones it names turns them alike for every player, and its end puts them back: the names went nowhere, and an aim
/// turned nothing on the others' machines.
#[test]
fn a_players_aim_turns_its_bones_alike_for_all() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let dir = FsAssetSource::new(SCENES);
    character_model(&mut g.server_world, &[&dir]).unwrap();
    let at = g.server_world.focus;
    for i in 0..2 {
        g.join(&loaded, id, at);
        let (c, w) = &mut g.clients[i];
        let (p, yaw) = c.welcome.as_ref().unwrap().spawn.unwrap();
        let (m, clip, _) = character_model(w, &[&dir]).unwrap();
        spawn_character(w, "player", m, Some(clip), DVec3::from_array(p), yaw).unwrap();
        g.step(40);
    }
    g.step(60);
    // (the turns of the first player's parts, as each machine has them, by the name of each part's object)
    let parts = |w: &VoxelWorld, id: &str| {
        let a = &w.model_actors.list[w.model_actors.index_of(id).unwrap()];
        a.parts.iter().map(|&o| w.objects[o].rotation).collect::<Vec<_>>()
    };
    let most = |a: &[glam::DQuat], b: &[glam::DQuat]| a.iter().zip(b).map(|(x, y)| x.angle_between(*y).to_degrees()).fold(0.0, f64::max);
    let before = parts(&g.server_world, "player__1");
    let spine = {
        let a = &g.server_world.model_actors.list[g.server_world.model_actors.index_of("player__1").unwrap()];
        a.skeleton.as_ref().unwrap().bones.iter().map(|b| b.name.rsplit(':').next().unwrap().to_string()).filter(|n| n.to_lowercase().starts_with("spine") || n.eq_ignore_ascii_case("chest")).collect::<Vec<_>>()
    };
    g.clients[0].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player", "aim": { "yaw": 30, "pitch": -20, "bones": spine } })));
    g.step(30);
    let (server, other) = (parts(&g.server_world, "player__1"), parts(&g.clients[1].1, "player__1"));
    println!("aimed over {spine:?}: {:.1} degrees on the server from before, {:.1} between it and the other player's", most(&before, &server), most(&server, &other));
    assert!(most(&before, &server) > 15.0, "the aim turned nothing on the server");
    assert!(most(&server, &other) < 4.0, "the other player sees it turned otherwise");
    g.clients[0].1.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "player", "aim": null })));
    g.step(30);
    let (server, other) = (parts(&g.server_world, "player__1"), parts(&g.clients[1].1, "player__1"));
    println!("its aim taken away: {:.1} degrees from before, {:.1} between the two", most(&before, &server), most(&server, &other));
    // (as it was but for its idle clip's breath)
    assert!(most(&before, &server) < 12.0 && most(&server, &other) < 4.0);
}
