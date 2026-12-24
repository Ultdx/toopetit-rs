//! A world saved, its server stopped, made again from its scene and its save: the same terrain, objects, vehicles, water, weather and
//! players, on the server and for those who come to it then; only what changed written again.

mod common;

use std::sync::Arc;

use common::{Game, differing_columns, scene};
use glam::DVec3;
use tp_net::{MemoryStore, vehicle_kits};
use tp_physics::{ObjectId, ShallowWater};
use tp_scene::FsAssetSource;
use tp_sdk::game::characters::{character_model, spawn_character};
use tp_world::{Command, VoxelWorld};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");
const ALICE: &str = "alice's secret, long enough to be one";

fn cells(w: &VoxelWorld) -> u64 {
    w.objects.values().map(|o| o.volume.solid_count).sum()
}

fn named(w: &VoxelWorld, name: &str) -> Option<ObjectId> {
    w.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id)
}

/// Each object's name, cells and middle of `a` found in `b` (the visual ones and the actors' parts left out): those that are not.
fn differing_objects(a: &VoxelWorld, b: &VoxelWorld, near: f64, shown: impl Fn(&str) -> String) -> Vec<String> {
    let centre = |o: &tp_world::VoxelObject| o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005);
    let mut left: Vec<(&str, u64, DVec3)> = b.objects.values().map(|o| (o.name.as_str(), o.volume.solid_count, centre(o))).collect();
    let mut out = Vec::new();
    for (id, o) in &a.objects {
        if a.visual_objects.contains(&id) || a.model_actors.part_of.contains_key(&id) || o.scatter.is_some_and(|m| m.intact(o)) {
            continue;
        }
        let name = shown(&o.name);
        let found = left.iter().position(|(n, c, p)| *n == name && *c == o.volume.solid_count && p.distance(centre(o)) < near);
        match found {
            Some(i) => drop(left.swap_remove(i)),
            None => {
                let same: Vec<_> = left.iter().filter(|l| l.0 == name).map(|l| (l.1, l.2)).collect();
                out.push(format!("{name}: {} cells at {:.2?}, there {same:?}", o.volume.solid_count, centre(o)));
            }
        }
    }
    out
}

#[test]
fn a_world_stopped_and_started_again_is_as_it_was_left_for_everyone() {
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    let dir = FsAssetSource::new(SCENES);
    g.server_world.vehicle_kits = Some(vehicle_kits(vec![Arc::new(FsAssetSource::new(SCENES))]));
    character_model(&mut g.server_world, &[&dir]).expect("a model");
    let car = named(&g.server_world, "car").map(|o| g.server_world.objects[o].position).unwrap();
    g.server_world.focus = car;
    g.join_as(&loaded, id, car + DVec3::Y * 2.0, ALICE);
    character_model(&mut g.clients[0].1, &[&dir]).unwrap();
    let start = g.clients[0].0.welcome.as_ref().unwrap().clone();
    assert!(!start.returning && start.spawn.is_some(), "{start:?}");
    let feet = DVec3::from_array(start.spawn.unwrap().0);
    g.step(180);

    let ground = car + DVec3::new(-5.0, 0.0, 4.0);
    let y = g.server_world.terrain.ground_height_m(ground.x, ground.z);

    // (a player plays: a crater, a trench, a box, a block built, a vehicle added, the car moved, the weather, the hour, a spring)
    let w = &mut g.clients[0].1;
    let model = tp_world::ACTOR_TOOL_MODELS.iter().find(|(m, ..)| w.knows_model(m)).unwrap().0;
    spawn_character(w, "player", model, None, feet, 90.0).unwrap();
    let at = DVec3::new(ground.x, y, ground.z);
    w.apply_command(Command::Explode { center: at, radius_m: 0.9, force: 1600.0, ignite: false, seed: 11 });
    w.apply_command(Command::Dig { center: at + DVec3::new(3.0, 0.0, 0.0), radius_m: 0.4, material: None });
    let stone = w.palette.material_index("stone").unwrap();
    w.apply_command(Command::AddBlock {
        name: "crate".into(),
        origin: at + DVec3::new(0.0, 1.5, 5.0),
        rotation: glam::DQuat::from_rotation_y(0.3),
        dims_cm: [40, 40, 40],
        material: stone,
        mode: tp_world::Mode::Rigid,
        undo: tp_world::UndoMode::None,
    });
    let mut wall = tp_sdk::game::construction::Construction::new(w, None, at + DVec3::new(4.0, 0.2, 5.0), "stone").unwrap();
    let _ = &mut wall;
    let aim = tp_sdk::game::tools::Aim { from: at + DVec3::new(4.0, 2.5, 5.0), dir: DVec3::NEG_Y, reach: 6.0 };
    wall.place_block(w, &aim, 0.3, "stone").expect("a block");
    w.apply_command(Command::AddVehicle { scene: id.into(), vehicle: "car".into(), name: Some("taxi".into()), near: car + DVec3::new(0.0, 0.0, 14.0), heading: 45.0 });
    let e = w.focus;
    w.apply_command(Command::Weather(tp_world::WeatherPreset::Rain.command_at([e.x, e.z], false)));
    w.apply_command(Command::SunHour { hour: Some(20.25) });
    let spring = at + DVec3::new(0.0, 0.0, -3.0);
    w.apply_command(Command::WaterFlow { wx: spring.x, wz: spring.z, rate_l_per_s: 12.0, drain: false });
    g.clients[0].0.keep(serde_json::json!({ "slot": 4 }));
    g.step(30);
    let car_id = g.server_world.vehicle_named("car").unwrap();
    let drive = tp_physics::VehicleCommand { throttle: Some(1.0), ..Default::default() };
    g.clients[0].1.apply_command(Command::Vehicle { vehicle_id: car_id, command: drive });
    g.step(90);
    let stop = tp_physics::VehicleCommand { throttle: Some(0.0), brake: Some(1.0), ..Default::default() };
    g.clients[0].1.apply_command(Command::Vehicle { vehicle_id: car_id, command: stop });
    g.settle(1800);
    g.step(240);

    let first = g.save(&mut saver);
    println!("first save: {first:?}");
    let again = g.save(&mut saver);
    println!("again at once: {again:?}");
    assert!(again.written < 12 && again.bytes < first.bytes / 4, "only what changed: {again:?}");
    g.step(60);
    let later = g.save(&mut saver);
    println!("a second later: {later:?}");
    let before = g.server_world;
    let alice = before.model_actors.index_of("player__1").map(|i| DVec3::from_array(before.model_actors.list[i].p)).unwrap();

    // (another process: the world from its scene, then its save)
    let (mut g, mut saver, problems) = Game::open(&loaded, id, &store);
    assert_eq!(problems, Vec::<String>::new());
    let w = &g.server_world;
    assert_eq!(w.tick, before.tick);
    assert_eq!(w.sun_hour, Some(20.25));
    assert_eq!(w.scene_weather.events, before.scene_weather.events);
    assert_eq!(tp_net::protocol::palette_print(&w.palette), tp_net::protocol::palette_print(&before.palette));
    let (bad, shared) = differing_columns(&before, w);
    assert!(shared > 30 && bad.is_empty(), "{shared} columns shared, {} differ: {:?}", bad.len(), &bad[..bad.len().min(6)]);
    let off = differing_objects(&before, w, 0.02, str::to_string);
    assert!(off.is_empty(), "{} objects differ: {:#?}", off.len(), &off[..off.len().min(8)]);
    assert_eq!(cells_without_actors(w), cells_without_actors(&before));
    assert_eq!(w.vehicle_ids.len(), before.vehicle_ids.len());
    assert_eq!(w.vehicle_named("taxi__1"), before.vehicle_named("taxi__1"));
    assert!(w.model_actors.index_of("player__1").is_none(), "a player's character comes with its player");

    // (its water's thread has it at its first steps)
    g.step(8);
    let wet = |w: &VoxelWorld| w.water.tiles.values().map(|t| u64::from(ShallowWater::tile_sum(t, w.water.config.cell)[0])).sum::<u64>();
    println!("the water: {} mm before, {} after", wet(&before), wet(&g.server_world));
    assert!(wet(&g.server_world).abs_diff(wet(&before)) * 3 <= wet(&before), "its water");
    // (it runs on: nothing jumps)
    g.step(112);
    let off = differing_objects(&before, &g.server_world, 0.05, str::to_string);
    assert!(off.is_empty(), "two seconds on, {} objects moved: {:#?}", off.len(), &off[..off.len().min(8)]);
    // (who comes back starts where it left with what its game kept; a newcomer has another's number and another place)
    g.join_as(&loaded, id, alice, ALICE);
    let w = g.clients[0].0.welcome.as_ref().unwrap().clone();
    assert!(w.returning && w.kept["slot"] == 4, "{w:?}");
    assert!(w.handle > 1, "a number of its own: {}", w.handle);
    let back = DVec3::from_array(w.spawn.unwrap().0);
    assert!(back.distance(alice) < 1.5, "back at {back:?}, left at {alice:?}");
    g.join_as(&loaded, id, alice, "another's secret, as long as it");
    let n = g.clients[1].0.welcome.as_ref().unwrap().clone();
    assert!(!n.returning && n.spawn.is_some());
    g.step(120);
    g.server.publish_now(&mut g.server_world);
    for i in 0..2 {
        let (c, w) = &mut g.clients[i];
        c.pump(w);
        assert!(c.caught_up);
        let (bad, shared) = differing_columns(&g.server_world, w);
        assert!(shared > 30 && bad.is_empty(), "client {i}: {shared} columns shared, {} differ: {:?}\n{}", bad.len(), &bad[..bad.len().min(6)], common::explain(&g.server_world, w, &bad));
        let hosts = |n: &str| if tp_net::wire::is_owned(n) || w.objects.values().any(|o| o.name == n) { n.to_string() } else { format!("{n}__0") };
        let off = differing_objects(&g.server_world, w, 0.05, hosts);
        // (those farther than what a client is sent are left to it)
        let off: Vec<String> = off.into_iter().filter(|o| !o.starts_with("airplane")).collect();
        assert!(off.is_empty(), "client {i}: {} objects differ: {:#?}", off.len(), &off[..off.len().min(8)]);
        assert!(w.vehicle_named("taxi__1").is_some(), "client {i}: the vehicle added");
        assert_eq!(w.sun_hour, Some(20.25));
    }
    let stats = g.save(&mut saver);
    println!("saved by the second server: {stats:?}");
}

/// The cells of the world's objects, its actors' apart.
fn cells_without_actors(w: &VoxelWorld) -> u64 {
    let parts: u64 = w.model_actors.part_of.keys().filter_map(|o| w.objects.get(*o)).map(|o| o.volume.solid_count).sum();
    cells(w) - parts
}

#[test]
fn what_the_scene_made_and_is_no_more_is_gone_for_one_who_comes_after_and_after_a_load() {
    let id = "lab";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    g.server_world.particle_water.blocking = true;
    let here = DVec3::new(1.0, 1.5, 1.5);
    g.join(&loaded, id, here);
    g.step(60);
    // (the vase broken to pieces, the cushion taken away by the server's rules)
    let vase = named(&g.clients[0].1, "vase").unwrap();
    let at = g.clients[0].1.objects[vase].position + DVec3::splat(0.15);
    g.clients[0].1.apply_command(Command::Explode { center: at, radius_m: 0.3, force: 400.0, ignite: false, seed: 3 });
    let cushion = named(&g.server_world, "cushion").unwrap();
    g.server_world.remove_object(cushion);
    g.settle(1200);
    g.join(&loaded, id, here);
    g.step(120);
    let gone = |w: &VoxelWorld, what: &str| {
        assert!(named(w, "cushion").is_none(), "{what}: the cushion");
        assert_eq!(named(w, "vase").is_some(), named(&g.server_world, "vase").is_some(), "{what}: the vase");
    };
    gone(&g.clients[0].1, "one there");
    gone(&g.clients[1].1, "one who came after");
    g.save(&mut saver);
    let before = g.server_world;
    let (mut g, _, problems) = Game::open(&loaded, id, &store);
    assert_eq!(problems, Vec::<String>::new());
    let off = differing_objects(&before, &g.server_world, 0.02, str::to_string);
    assert!(off.is_empty(), "{off:#?}");
    let mean = |w: &VoxelWorld| w.particle_water.mean_y().unwrap();
    assert!((mean(&before) - mean(&g.server_world)).abs() < 0.01, "the vase's water where it ran");
    g.join(&loaded, id, here);
    g.step(120);
    assert!(named(&g.clients[0].1, "cushion").is_none());
    let lattice = |w: &VoxelWorld| w.objects[named(w, "rubber").unwrap()].soft.as_ref().unwrap().largest();
    assert!((lattice(&before) - lattice(&g.clients[0].1)).abs() < 0.004, "{} {}", lattice(&before), lattice(&g.clients[0].1));
}

#[test]
fn players_start_apart_on_clear_ground_and_one_come_back_takes_its_place() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let dir = FsAssetSource::new(SCENES);
    let (m, ..) = character_model(&mut g.server_world, &[&dir]).unwrap();
    let at = g.server_world.focus;
    // (a pit where the first would stand)
    let pit = g.server_world.spawn_place(at, 1.5, 24.0).expect("a place");
    g.server_world.apply_command(Command::Explode { center: pit, radius_m: 1.2, force: 1600.0, ignite: false, seed: 1 });
    g.settle(1200);
    let mut places: Vec<DVec3> = Vec::new();
    for i in 0..5 {
        g.join_as(&loaded, id, at, &format!("the secret of player number {i}"));
        let (c, w) = &mut g.clients[i];
        let (p, yaw) = c.welcome.as_ref().unwrap().spawn.expect("a place");
        character_model(w, &[&dir]).unwrap();
        let p = DVec3::from_array(p);
        assert!(places.iter().all(|q| q.distance(p) > 1.4), "player {i} at {p:?} among {places:?}");
        spawn_character(w, "player", m, None, p, yaw).unwrap();
        places.push(p);
        g.step(40);
    }
    g.step(60);
    for (i, p) in places.iter().enumerate() {
        let a = g.server_world.model_actors.index_of(&format!("player__{}", i + 1)).expect("there");
        let stands = DVec3::from_array(g.server_world.model_actors.list[a].p);
        assert!(stands.distance(*p) < 0.6, "player {i} stands at {stands:?}, told {p:?}");
    }
    // (the same secret while its player plays: a guest; its connection lost: its own again)
    g.join_as(&loaded, id, at, "the secret of player number 2");
    assert!(!g.clients[5].0.welcome.as_ref().unwrap().returning, "another instance is a guest");
    g.clients[2].0.close();
    g.step(10);
    assert!(g.server_world.model_actors.index_of("player__3").is_none(), "gone");
    g.join_as(&loaded, id, at, "the secret of player number 2");
    let w = g.clients[6].0.welcome.as_ref().unwrap();
    assert!(w.returning, "{w:?}");
    assert!(DVec3::from_array(w.spawn.unwrap().0).distance(places[2]) < 1.6, "{w:?} for {:?}", places[2]);
}

/// The records `store` holds.
fn records(store: &MemoryStore) -> std::collections::BTreeMap<String, Vec<u8>> {
    store.0.lock().unwrap().clone()
}

/// The keys of the records of `kinds` that `b` has not as `a` has them, gone or new ones too.
fn changed(a: &MemoryStore, b: &std::collections::BTreeMap<String, Vec<u8>>, kinds: &[&str]) -> Vec<String> {
    let now = records(a);
    let mut out: Vec<String> = now.iter().filter(|(k, v)| b.get(*k) != Some(*v)).map(|(k, _)| k.clone()).collect();
    out.extend(b.keys().filter(|k| !now.contains_key(*k)).cloned());
    out.retain(|k| kinds.iter().any(|p| k.starts_with(p)));
    out.sort_unstable();
    out
}

/// A world dug along a line, with 24 crates beside, each at rest on a block of its own, saved at rest: the dug line's beginning.
fn dug_and_dropped(g: &mut Game) -> DVec3 {
    let w = &mut g.server_world;
    let at = w.focus;
    let on = |w: &VoxelWorld, p: DVec3| DVec3::new(p.x, w.terrain.ground_height_m(p.x, p.z), p.z);
    for i in 0..60 {
        let p = on(w, at + DVec3::new(f64::from(i % 20) * 0.45, 0.0, 0.0)) - DVec3::Y * 0.35 * f64::from(i / 20);
        w.apply_command(Command::Dig { center: p, radius_m: 0.5, material: None });
    }
    let stone = w.palette.material_index("stone").unwrap();
    for i in 0..24 {
        let origin = on(w, at + DVec3::new(f64::from(i % 8), 0.0, 2.5 + f64::from(i / 8))) + DVec3::Y * 0.6;
        let blocks = [("block", origin, 48, tp_world::Mode::Static), ("crate", origin + DVec3::new(0.08, 0.5, 0.08), 32, tp_world::Mode::Rigid)];
        for (name, origin, side, mode) in blocks {
            w.apply_command(Command::AddBlock {
                name: format!("{name} {i}"),
                origin,
                rotation: glam::DQuat::IDENTITY,
                dims_cm: [side; 3],
                material: stone,
                mode,
                undo: tp_world::UndoMode::None,
            });
        }
    }
    g.settle(1800);
    // (until every crate sleeps)
    for i in 0.. {
        assert!(i < 100, "a crate never rests");
        g.step(60);
        let w = &g.server_world;
        let asleep = |o: &tp_world::VoxelObject| o.body.and_then(|h| w.physics.body_pose(h)).is_some_and(|b| b.4);
        if w.objects.values().filter(|o| o.name.starts_with("crate ")).all(asleep) {
            break;
        }
    }
    at
}

/// What a world was read from is known as written: its next save writes what changed since alone, its columns come in meanwhile or not.
#[test]
fn what_was_just_read_is_not_written_again() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    let at = dug_and_dropped(&mut g);
    // (and a last crate, saved as it falls)
    let material = g.server_world.palette.material_index("stone").unwrap();
    g.server_world.apply_command(Command::AddBlock {
        name: "falling".into(),
        origin: at + DVec3::new(-5.0, 6.0, 3.0),
        rotation: glam::DQuat::IDENTITY,
        dims_cm: [32; 3],
        material,
        mode: tp_world::Mode::Rigid,
        undo: tp_world::UndoMode::None,
    });
    g.step(5);
    let first = g.save(&mut saver);
    let crates: Vec<_> = g.server_world.objects.values().filter(|o| o.name.starts_with("crate ")).map(|o| (o.name.clone(), o.position, o.rotation)).collect();
    let before = records(&store);
    let count = |k: &str| before.keys().filter(|r| r.starts_with(k)).count();
    println!("first save: {first:?}, {} columns, {} objects, {} of water", count("col/"), count("obj/"), count("water/"));
    assert!(count("col/") >= 12 && count("obj/") >= 24, "{:?}", before.keys());

    let t = std::time::Instant::now();
    let (mut g, mut saver, problems) = Game::open(&loaded, id, &store);
    assert_eq!(problems, Vec::<String>::new());
    println!("opened in {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
    g.step(300);
    let next = g.save(&mut saver);
    println!("the save after: {next:?}, {:?}", changed(&store, &before, &[""]));
    let wrote = changed(&store, &before, &["col/", "obj/", "part/", "gone", "craters"]);
    let key = |name: &str| before.iter().find(|(_, v)| String::from_utf8_lossy(v).contains(&format!("\"name\":\"{name}\""))).expect("saved").0.clone();
    assert!(wrote.contains(&key("falling")), "awake when it was saved: {wrote:?}");
    // (a body asleep may shift a little as it is read back: written then, by what its corners moved)
    let (mut still, mut shifted) = (0, 0);
    for (name, p, q) in &crates {
        let o = g.server_world.objects.values().find(|o| o.name == *name).expect("there");
        let corner = |i: i32| DVec3::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2)) * 0.32;
        let moved = (0..8).map(|i| (o.position + o.rotation * corner(i)).distance(*p + *q * corner(i))).fold(0.0, f64::max);
        let written = wrote.contains(&key(name));
        assert!(!(moved < 2e-5 && written || moved > 1e-4 && !written), "{name}: {:.3} mm, written: {written}", moved * 1000.0);
        still += usize::from(moved < 2e-5);
        if written {
            println!("{name} shifted by {:.2} mm", moved * 1000.0);
            shifted += 1;
        }
    }
    assert!(still >= 16, "{still} crates of {} stayed", crates.len());
    assert_eq!(wrote.len(), 1 + shifted, "{wrote:?}");

    // (dug again: that column's record alone)
    let before = records(&store);
    let y = g.server_world.terrain.ground_height_m(at.x + 1.6, at.z - 4.16);
    let dug = g.server_world.terrain.col_coords(at.x + 1.6, at.z - 4.16);
    g.server_world.apply_command(Command::Dig { center: DVec3::new(at.x + 1.6, y, at.z - 4.16), radius_m: 0.05, material: None });
    g.save(&mut saver);
    let wrote = changed(&store, &before, &["col/", "obj/", "part/"]);
    assert!(wrote.contains(&format!("col/{},{}", dug.0, dug.1)) && wrote.len() <= 4, "{wrote:?}");
}

/// What moves less than the save looks at is written once it is that far from where it was written, not from where it was last seen.
#[test]
fn what_creeps_is_written_once_it_is_away_from_its_record() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    let origin = g.server_world.focus + DVec3::Y * 3.0;
    let material = g.server_world.palette.material_index("stone").unwrap();
    g.server_world.apply_command(Command::AddBlock {
        name: "ledge".into(),
        origin,
        rotation: glam::DQuat::IDENTITY,
        dims_cm: [32, 32, 32],
        material,
        mode: tp_world::Mode::Static,
        undo: tp_world::UndoMode::None,
    });
    g.save(&mut saver);
    let ledge = g.server_world.objects.iter().find(|(_, o)| o.name == "ledge").unwrap().0;
    let mut wrote = Vec::new();
    for _ in 0..6 {
        let before = records(&store);
        g.server_world.objects[ledge].position.x += 6e-5;
        g.save(&mut saver);
        wrote.push(changed(&store, &before, &["obj/"]).len());
    }
    assert_eq!(wrote, [0, 1, 0, 1, 0, 1]);
}

/// A record as an older version wrote it, a field it had not left out, is written again as this one does by the next save, once.
#[test]
fn a_record_of_an_older_version_is_written_again_once() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    dug_and_dropped(&mut g);
    g.save(&mut saver);
    let new = records(&store);
    let key = new.keys().find(|k| k.starts_with("obj/")).unwrap().clone();
    // (its first part: its length, 7 bits a byte, the low ones first, then its text)
    let old = {
        let v = &new[&key];
        let n = v.iter().position(|b| b & 128 == 0).unwrap() + 1;
        let len = v[..n].iter().enumerate().fold(0usize, |s, (i, b)| s | (usize::from(b & 127) << (7 * i)));
        let text = String::from_utf8(v[n..n + len].to_vec()).unwrap();
        let field = "\"structure\":false,";
        assert!(text.contains(field), "{text}");
        let text = text.replacen(field, "", 1);
        let (mut out, mut left) = (Vec::new(), text.len());
        while left > 127 {
            out.push((left & 127) as u8 | 128);
            left >>= 7;
        }
        out.push(left as u8);
        out.extend_from_slice(text.as_bytes());
        out.extend_from_slice(&v[n + len..]);
        out
    };
    store.0.lock().unwrap().insert(key.clone(), old);
    for (written, when) in [(vec![key.clone()], "the first"), (Vec::new(), "the one after")] {
        let was = records(&store);
        let (mut g, mut saver, problems) = Game::open(&loaded, id, &store);
        assert_eq!(problems, Vec::<String>::new());
        g.save(&mut saver);
        assert_eq!(changed(&store, &was, &["col/", "obj/"]), written, "{when}");
        assert!(String::from_utf8_lossy(&store.0.lock().unwrap()[&key]).contains("\"structure\":false,"), "{when}: as this version writes it");
        g.step(1);
    }
}

/// A save written while dug columns are on their way back holds their edits all the same.
#[test]
fn a_save_holds_the_columns_on_their_way() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    let at = dug_and_dropped(&mut g);
    g.save(&mut saver);
    let before = records(&store);
    let w = &mut g.server_world;
    let middle = at + DVec3::X * 4.5;
    let near = |k: &(i32, i32)| w.terrain.distance_to_col(k.0, k.1, middle) < 5.0;
    let dug: Vec<(i32, i32)> = w.terrain.columns.iter().filter(|c| !c.1.edited_bricks.is_empty() && near(c.0)).map(|c| *c.0).collect();
    for k in &dug {
        w.terrain.unload_column(*k);
    }
    let (mut waited, mut n) = (0, 0);
    while dug.iter().any(|k| !g.server_world.terrain.columns.contains_key(k)) {
        assert!(n < 2000, "{} never came back", dug.len());
        n += 1;
        let tick = g.server_world.tick + n;
        g.server_world.terrain.stream_around(middle, tick, 8);
        waited += usize::from(g.server_world.terrain.columns_waiting() > 0);
        g.save(&mut saver);
        assert_eq!(changed(&store, &before, &["col/"]), Vec::<String>::new(), "after {n} steps");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    println!("{} columns dug back after {n} steps, {waited} saves with some on their way", dug.len());
    assert!(waited > 0);
}
