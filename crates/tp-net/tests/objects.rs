//! The objects and the actors of a server in its clients' mirrors: a table blown up by a client's command, its fragments born on the
//! server and sent whole, where they came to rest the same; the scene's actors walking their paths, and a client's own character
//! spawned by the game's SDK, walked by its controls on the server and seen where the server has it.

mod common;

use common::*;
use glam::DVec3;
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_world::{Command, Mode};

#[test]
fn a_blasts_fragments_reach_the_client_whole_and_rest_where_the_servers_rest() {
    let id = "lab";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let focus = DVec3::new(0.15, 0.85, 0.0);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.step(20);
    let table = g.server_world.objects.values().find(|o| o.name == "table").map(|o| o.position + DVec3::new(0.6, 0.02, 0.3)).unwrap();
    g.clients[0].1.apply_command(Command::Explode { center: table, radius_m: 0.25, force: 40.0, ignite: false, seed: 7 });
    g.step(600);
    let sw = &g.server_world;
    let cw = &g.clients[0].1;
    let fragments: Vec<_> = sw.objects.values().filter(|o| o.fragment).collect();
    println!("server: {} objects, {} fragments; client {} objects; {:?}", sw.objects.len(), fragments.len(), cw.objects.len(), g.clients[0].0.stats);
    let initial = tp_world::VoxelWorld::from_loaded_scene(&loaded);
    let table0 = initial.objects.values().find(|o| o.name == "table").unwrap().volume.solid_count;
    let table1 = sw.objects.values().find(|o| o.name == "table").map_or(0, |o| o.volume.solid_count);
    println!("the table: {table0} cells, {table1} after the blast");
    assert!(table1 < table0 || !fragments.is_empty(), "the blast broke the table");
    let mut checked = 0;
    for o in sw.objects.values() {
        if o.mode == Mode::Soft {
            continue;
        }
        let Some(c) = cw.objects.values().find(|c| c.name == o.name) else {
            panic!("the client lacks {} ({:?}, {} cells)", o.name, o.mode, o.volume.solid_count);
        };
        assert_eq!(c.volume.solid_count, o.volume.solid_count, "{}'s cells", o.name);
        let d = c.position.distance(o.position);
        assert!(d < 0.01, "{} at {:?} on the client, {:?} on the server ({d} m)", o.name, c.position, o.position);
        let angle = c.rotation.angle_between(o.rotation);
        assert!(angle < 0.01, "{} turned {angle} rad from the server's", o.name);
        checked += 1;
    }
    println!("{checked} objects the same");
    assert!(checked > fragments.len());
}

#[test]
fn the_scenes_actors_and_a_clients_character_move_where_the_server_has_them() {
    let id = "test-models";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let focus = DVec3::new(0.0, 1.0, 4.0);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.step(10);
    // (the client's character, as a game spawns it: made at once in its mirror, sent to the server, the server's own `player__1`)
    {
        let (_, cw) = &mut g.clients[0];
        spawn_character(cw, "player", "human", Some("idle"), DVec3::new(0.0, 0.0, 4.0), 0.0).expect("spawned in the mirror");
    }
    g.step(10);
    println!("replies {:?}; server actors {:?}", g.clients[0].0.replies, g.server_world.model_actors.list.iter().map(|a| a.id.clone()).collect::<Vec<_>>());
    assert!(g.server_world.model_actors.index_of("player__1").is_some(), "the server made the client's character as its own");
    // (walked forward for a second by the SDK's controller: its commands go to the server)
    let mut ch = CharacterController::new("player");
    let walk = Controls { forward: 1.0, ..Default::default() };
    for _ in 0..90 {
        let (_, cw) = &mut g.clients[0];
        ch.before_step(cw, &walk).expect("its character");
        g.step(1);
        ch.after_step(&g.clients[0].1);
    }
    let idle = Controls::default();
    // (the scene's walkers as the server had them at each of the last steps: the client draws the others a little behind)
    let mut history: Vec<(String, DVec3)> = Vec::new();
    for _ in 0..40 {
        let (_, cw) = &mut g.clients[0];
        ch.before_step(cw, &idle).expect("its character");
        g.step(1);
        for id in ["walker", "runner", "immobile"] {
            history.push((id.to_string(), character_state(&g.server_world, id).unwrap().feet));
        }
    }
    let server = character_state(&g.server_world, "player__1").unwrap();
    let client = character_state(&g.clients[0].1, "player").unwrap();
    println!("server feet {:?}, client feet {:?}", server.feet, client.feet);
    assert!(server.feet.distance(DVec3::new(0.0, 0.0, 4.0)) > 1.0, "it walked on the server: {:?}", server.feet);
    assert!(client.feet.distance(server.feet) < 0.05, "the client sees it where the server has it");
    // (its parts drawn where the server has them)
    let si = g.server_world.model_actors.index_of("player__1").unwrap();
    let ci = g.clients[0].1.model_actors.index_of("player").unwrap();
    let (sa, ca) = (&g.server_world.model_actors.list[si], &g.clients[0].1.model_actors.list[ci]);
    for (sp, cp) in sa.parts.iter().zip(&ca.parts) {
        let (so, co) = (&g.server_world.objects[*sp], &g.clients[0].1.objects[*cp]);
        assert!(so.position.distance(co.position) < 0.02, "part {}: {:?} / {:?}", so.name, so.position, co.position);
    }
    // (the scene's walkers: where the server had them at one of its last 15 steps, the interpolation's delay; within 3 cm of it)
    println!("the interpolation's delay: {:.0} ms", g.clients[0].0.delay_ms());
    for id in ["walker", "runner", "immobile"] {
        let c = character_state(&g.clients[0].1, id).unwrap().feet;
        let near = history.iter().rev().take(45).filter(|(i, _)| i == id).map(|(_, p)| p.distance(c)).fold(f64::INFINITY, f64::min);
        assert!(near < 0.03, "{id} at {c:?}: {near} m from where the server had it lately");
    }
}

#[test]
fn a_clients_construction_is_built_on_the_server_and_seen_by_another() {
    use tp_sdk::game::construction::Construction;
    use tp_world::{ModifyOp, ModifyShape, UndoMode};
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let (x, z) = (3.0, 2.0);
    let y = g.server_world.terrain.ground_height_m(x, z);
    let focus = DVec3::new(x, y + 1.6, z);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.join(&loaded, id, focus);
    g.step(20);
    // (the first client's construction: made in its mirror at once, its blocks sent as commands on it)
    let k = {
        let (_, cw) = &mut g.clients[0];
        let stone = cw.palette.material_index("stone").unwrap();
        let k = Construction::new(cw, None, DVec3::new(x, y + 1.0, z), "stone").expect("made in the mirror");
        for i in 0..3 {
            let lo = DVec3::new(x + i as f64 * 0.5, y + 0.5, z);
            let shape = ModifyShape::Box { min: lo.to_array(), max: (lo + DVec3::splat(0.5)).to_array() };
            cw.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Add, material: stone, only_materials: None, undo: UndoMode::Live, targets: Some(vec![k.object]) });
        }
        k
    };
    g.step(60);
    let own = g.clients[0].1.objects[k.object].name.clone();
    let server_name = format!("{own}__1");
    let s = g.server_world.objects.values().find(|o| o.name == server_name).expect("the server's construction, the player's");
    let edited = |o: &tp_world::VoxelObject| {
        let p = o.regional.as_deref().unwrap();
        let mut v = p.regional.edited_bricks(&o.volume, None);
        v.sort_unstable_by_key(|(k, _)| k.0);
        v
    };
    let truth = edited(s);
    println!("{server_name}: {} edited bricks, {} cells", truth.len(), s.volume.solid_count);
    assert!(!truth.is_empty());
    let mine = g.clients[0].1.objects.values().find(|o| o.name == own).unwrap();
    assert_eq!(edited(mine), truth, "the builder's construction as the server's");
    let other = g.clients[1].1.objects.values().find(|o| o.name == server_name).expect("the other client made it");
    assert_eq!(edited(other), truth, "the other's construction as the server's");
}

#[test]
fn a_listen_servers_host_and_a_client_each_keep_their_own_character() {
    let id = "test-models";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.server.options.host = Some("host".into());
    let focus = DVec3::new(0.0, 1.0, 4.0);
    g.server_world.focus = focus;
    // (the host's character, made on the server's world by its own game: `player`)
    spawn_character(&mut g.server_world, "player", "human", Some("idle"), DVec3::new(-2.0, 0.0, 4.0), 0.0).unwrap();
    g.join(&loaded, id, focus);
    {
        let (_, cw) = &mut g.clients[0];
        spawn_character(cw, "player", "human", Some("idle"), DVec3::new(2.0, 0.0, 4.0), 0.0).unwrap();
    }
    g.step(30);
    let cw = &g.clients[0].1;
    println!("client actors {:?}; server actors {:?}", cw.model_actors.list.iter().map(|a| (a.id.clone(), a.p)).collect::<Vec<_>>(), g.server_world.model_actors.list.iter().map(|a| (a.id.clone(), a.p)).collect::<Vec<_>>());
    let mine = character_state(cw, "player").unwrap();
    let host = character_state(cw, "player__0").expect("the host's character, as the client sees it");
    println!("client: its own at {:?}, the host's at {:?}; players {:?}", mine.feet, host.feet, g.clients[0].0.players);
    assert!(mine.feet.distance(DVec3::new(2.0, 0.0, 4.0)) < 0.3, "its own where it made it: {:?}", mine.feet);
    assert!(host.feet.distance(DVec3::new(-2.0, 0.0, 4.0)) < 0.3, "the host's where the host made it: {:?}", host.feet);
    let server_mine = character_state(&g.server_world, "player__1").unwrap();
    assert!(server_mine.feet.distance(mine.feet) < 0.05);
    assert_eq!(g.clients[0].0.players.len(), 2, "the host and the client");
}

#[test]
fn public_states_the_hour_and_the_others_blasts_reach_every_player() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let (x, z) = (-0.87, 0.55);
    let y = g.server_world.terrain.ground_height_m(x, z);
    let focus = DVec3::new(x, y + 1.6, z);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.join(&loaded, id, focus);
    g.step(10);
    g.clients[0].0.set_public(serde_json::json!({ "tool": "axe", "swings": 3 }));
    g.clients[0].1.apply_command(Command::SunHour { hour: Some(19.5) });
    g.clients[0].1.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.5, force: 40.0, ignite: false, seed: 3 });
    g.step(20);
    assert_eq!(g.server.public_of(1).and_then(|v| v.get("tool")).and_then(|t| t.as_str()), Some("axe"));
    assert_eq!(g.clients[1].0.publics.get(&1).and_then(|v| v.get("swings")).and_then(|s| s.as_u64()), Some(3), "the other sees its state");
    assert!(!g.clients[0].0.publics.contains_key(&1), "its own state is not sent back to it");
    assert_eq!(g.server_world.sun_hour, Some(19.5));
    assert_eq!(g.clients[1].1.sun_hour, Some(19.5), "the hour is the world's");
    let theirs = g.clients[1].1.take_blast_notices();
    assert_eq!(theirs.len(), 1, "the other is told of the blast: {theirs:?}");
    assert!(g.clients[0].1.take_blast_notices().is_empty(), "its author is not (its tool showed it)");
}

#[test]
fn a_client_takes_a_body_its_mirror_has_no_physics_for() {
    use tp_sdk::game::grab::grab;
    use tp_sdk::game::tools::Aim;
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let car = g.server_world.objects.values().find(|o| o.name == "car").map(|o| o.world_aabb()).expect("the car");
    let top = (car.0 + car.1) * 0.5 + DVec3::Y * 3.0;
    g.server_world.focus = top;
    g.join(&loaded, id, top);
    g.step(30);
    let cw = &mut g.clients[0].1;
    let hit = cw.raycast(top, -DVec3::Y, 6.0).expect("the ray meets the car");
    assert!(matches!(hit.target, tp_world::WorldHitTarget::DynamicBody(_)), "a body on the client: {:?}", hit.target);
    let held = grab(cw, &Aim { from: top, dir: -DVec3::Y, reach: 6.0 }).expect("taken");
    g.step(4);
    assert!(g.server_world.physics.grabs.contains_key("p1"), "the server holds it for the client");
    let cw = &mut g.clients[0].1;
    held.release(cw, DVec3::Y, 0.0);
    g.step(4);
    assert!(!g.server_world.physics.grabs.contains_key("p1"));
}

#[test]
fn a_tree_cut_by_a_client_is_one_object_everywhere_out_of_the_terrains_tree() {
    let id = "test-forest";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let eye = DVec3::new(137.96, 31.61, 162.45);
    g.server_world.focus = eye;
    g.join(&loaded, id, eye);
    g.step(90);
    // (the nearest tree the client has, cut at its foot by the client's dig)
    let cw = &g.clients[0].1;
    let (name, foot) = cw
        .objects
        .values()
        .filter(|o| o.scatter.is_some_and(|s| s.intact(o)) && o.volume.solid_count > 20_000)
        .map(|o| {
            let (a, b) = o.world_aabb();
            (o.name.clone(), DVec3::new((a.x + b.x) * 0.5, a.y + 0.4, (a.z + b.z) * 0.5))
        })
        .min_by(|a, b| a.1.distance(eye).total_cmp(&b.1.distance(eye)))
        .expect("a tree near the client");
    println!("cutting {name} at {foot:?}");
    g.clients[0].1.apply_command(Command::Dig { center: foot, radius_m: 0.35, material: None });
    // (felled: it falls, then lies; the client draws it a state's interval behind while it falls)
    g.step(600);
    let check = |g: &Game, w: &tp_world::VoxelWorld, who: &str| {
        let s = g.server_world.objects.values().find(|o| o.name == name).expect("the server's tree");
        assert!(!s.scatter.unwrap().intact(s), "the server's tree was cut");
        let same: Vec<&tp_world::VoxelObject> = w.objects.values().filter(|o| o.name == name).collect();
        assert_eq!(same.len(), 1, "{who}: one {name}");
        let o = same[0];
        let mark = o.scatter.expect("still a scattered object (the terrain's tree leaves it out)");
        assert!(!mark.intact(o), "{who}: drawn as changed");
        assert_eq!(o.volume.solid_count, s.volume.solid_count, "{who}: its cells");
        assert!(o.position.distance(s.position) < 0.02, "{who}: at {:?}, the server's at {:?} ({:?})", o.position, s.position, s.mode);
    };
    check(&g, &g.clients[0].1, "the cutter");
    g.join(&loaded, id, eye);
    g.step(120);
    check(&g, &g.clients[1].1, "a client arrived later");
}

#[test]
fn a_client_adds_the_servers_models_first_or_is_sent_those_it_lacks() {
    use tp_sdk::game::characters::{add_models, character_model};
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let engine = tp_scene::FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut g = Game::new(&loaded, id);
    // (the server's game adds the characters' model it finds first)
    let (m, ..) = character_model(&mut g.server_world, &[&engine]).expect("a model");
    g.join(&loaded, id, DVec3::new(0.0, 5.0, 0.0));
    g.join(&loaded, id, DVec3::new(0.0, 5.0, 0.0));
    let models = g.clients[0].0.welcome.as_ref().unwrap().models.clone();
    assert_eq!(models, vec![m.to_string()], "the welcome names the server's model");
    // (the first client adds them before its game, as `tp-game` does; the second does not)
    assert!(add_models(&mut g.clients[0].1, &models, &[&engine]), "its palette grew");
    g.step(10);
    assert_eq!(g.clients[0].0.problem, None, "the same palette as the server's");
    // (the second's palette grown by the server's, the model asked of it: its character made of it)
    assert_eq!(tp_net::protocol::palette_print(&g.clients[1].1.palette), tp_net::protocol::palette_print(&g.server_world.palette));
    let ready = |g: &mut Game| {
        let (c, w) = &mut g.clients[1];
        c.models_ready(w)
    };
    assert!(!ready(&mut g), "{m}: not on its computer");
    let before = g.clients[1].0.stats.bytes_in;
    g.step(60);
    assert!(ready(&mut g), "{m}: sent");
    println!("{m}: {} KB sent", (g.clients[1].0.stats.bytes_in - before) / 1024);
    tp_sdk::game::characters::spawn_character(&mut g.clients[1].1, "player", m, None, DVec3::new(0.0, 12.0, 0.0), 0.0).expect("made here");
    g.step(60);
    assert!(g.server_world.model_actors.index_of("player__2").is_some() && g.clients[0].1.model_actors.index_of("player__2").is_some());
    assert_eq!(g.clients[1].0.problem, None);
}

#[test]
fn a_client_drives_a_scene_vehicle_the_server_moves() {
    use tp_sdk::game::vehicle::{Pilot, nearest_vehicle};
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let start = g.server_world.objects.values().find(|o| o.name == "car").map(|o| o.position).expect("the car");
    g.server_world.focus = start;
    g.join(&loaded, id, start + DVec3::Y * 2.0);
    g.step(60);
    let mut pilot = {
        let cw = &mut g.clients[0].1;
        let v = nearest_vehicle(cw, start, 8.0).expect("the car near");
        Pilot::enter(cw, v, None).expect("in the car")
    };
    let throttle = Controls { forward: 1.0, ..Default::default() };
    for _ in 0..180 {
        let (_, cw) = &mut g.clients[0];
        pilot.before_step(cw, &throttle, tp_world::FIXED_DT).expect("driving");
        g.step(1);
        pilot.after_step(&mut g.clients[0].1);
    }
    let server = g.server_world.objects.values().find(|o| o.name == "car").unwrap().position;
    let client = g.clients[0].1.objects.values().find(|o| o.name == "car").unwrap().position;
    println!("the car: from {start:?} to {server:?} on the server, {client:?} on the client");
    assert!(server.distance(start) > 2.0, "the server's car moved");
    assert!(client.distance(server) < 0.5, "the client's where the server has it now");
    let _ = pilot.leave(&mut g.clients[0].1);
}

/// A body the server holds until its ground is loaded is still for its clients too, where the server has it, then goes on and lies where the server's does.
/// (A client has what the server's own side adds under a name of its own: `slab__0`.)
#[test]
fn a_body_that_waits_for_its_ground_waits_for_the_client_too() {
    let id = "test-cliffs";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.join(&loaded, id, DVec3::ZERO);
    g.step(20);
    let w = &mut g.server_world;
    let stone = w.palette.material_index("stone").unwrap();
    let mut v = tp_voxel::SparseVolume::new([80, 20, 60].into());
    (0..80 * 20 * 60).for_each(|i| v.set(i % 80, i / 80 % 20, i / 1600, stone));
    let top = w.relief_top(DVec3::new(20.0, 0.0, -20.0), DVec3::new(20.8, 0.0, -19.4), DVec3::ZERO);
    let at = DVec3::new(20.0, top + 0.1, -20.0);
    let oid = w.add_object("slab", Mode::Rigid, v, at, glam::DQuat::IDENTITY);
    w.apply_command(Command::SetVelocity { object: oid, linear: DVec3::new(1.0, 0.0, 0.0), angular: None });
    let mut waited = 0;
    for _ in 0..900 {
        g.step(1);
        if g.server_world.stats.waiting > 0 {
            waited += 1;
            assert_eq!(g.server_world.objects[oid].velocity, DVec3::ZERO);
            if let Some(c) = g.clients[0].1.objects.values().find(|c| c.name.starts_with("slab")) {
                assert!(c.position.distance(at) < 0.01 && c.velocity.length() < 1e-6, "the client has it at {:?}, {:?} m/s", c.position, c.velocity);
            }
        }
    }
    assert!(waited > 0, "it waited for its ground");
    let (s, c) = (g.server_world.objects[oid].position, g.clients[0].1.objects.values().find(|c| c.name.starts_with("slab")).expect("on the client").position);
    println!("waited {waited} steps; at {s:.2?} on the server, {c:.2?} on the client");
    assert!(s.distance(at) > 0.02 && s.distance(c) < 0.01, "{s:?} on the server, {c:?} on the client");
}
