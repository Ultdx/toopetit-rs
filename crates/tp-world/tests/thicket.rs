//! Plants one walks through (`solid`, `collider` of a scatter rule): a walker, a car, a crate and a sight ray go through a bush and are
//! stopped by a trunk; digging, blasts and whoever asks for all there is still find the bush; what is cut stands by its cells. On the
//! models of `scenes/test-plants.json`.
//!
//! What a walk through a thicket costs, its plants solid then not, in turn (an idle machine):
//! `cargo test --release -p tp-world --test thicket -- --ignored --nocapture`, `SCENES=<dir> SCENE=<id> FROM=<x,z> TO=<x,z>`; for a scene
//! written before these options, `SOFT=<start of the ids of its rules to go through>` and `TRUNKS=<those to stand for by a cylinder>`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{DQuat, DVec3, IVec3};
use serde_json::{Value, json};
use tp_physics::{ObjectId, StaticCursor, WalkerQueries, WalkerState, sweep_box, walk_step, walker_area};
use tp_scene::{FsAssetSource, MemoryAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, Mode, QueryFilter, VoxelWorld, WorldHitTarget, WorldQueries};

fn scenes() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")
}

/// Scene `id` with these plants alone, their models with them.
fn world_with(id: &str, rules: Value) -> VoxelWorld {
    world_of(id, rules, false)
}

/// [`world_with`]; `hard`: the bushes' leaves are of wood. (Leaves light as they are stop neither a walker nor a body, only their stems do.)
fn world_of(id: &str, rules: Value, hard: bool) -> VoxelWorld {
    let read = |id: &str| -> Value { serde_json::from_str(&std::fs::read_to_string(scenes().join(format!("{id}.json"))).unwrap()).unwrap() };
    let (mut scene, plants) = (read(id), read("test-plants"));
    scene["terrain"]["scatter"] = rules;
    if id != "test-plants" {
        scene["models"] = plants["models"].clone();
        let own = scene["palette"].as_array().cloned().unwrap_or_default();
        scene["palette"] = own.into_iter().chain(plants["palette"].as_array().unwrap().iter().cloned()).collect();
    }
    for e in scene["palette"].as_array_mut().unwrap().iter_mut().filter(|e| hard && e["id"].as_str().unwrap().starts_with("mastic")) {
        e["matter"] = json!("wood");
    }
    let mut source = MemoryAssetSource::new();
    source.insert_bytes("thicket.json", scene.to_string().into_bytes());
    for m in ["mastic", "young-pine", "fescue", "pebbles"] {
        let file = format!("models/{m}.vox.json.gz");
        source.insert_bytes(&file, std::fs::read(scenes().join(&file)).unwrap());
    }
    VoxelWorld::from_loaded_scene(&load_scene("thicket", &source).unwrap())
}

/// A rule of `model` at these places, with these options.
fn planted(id: &str, model: &str, points: &[[f64; 2]], options: Value) -> Value {
    let mut r = json!({ "id": id, "generator": { "type": "model", "params": { "model": model } }, "variants": 1, "placeMode": "centre", "points": points });
    r.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
    r
}

/// The ground of `test-plants` about (x, z) loaded, its plants with it.
fn load(w: &mut VoxelWorld, x: f64, z: f64) {
    w.focus = DVec3::new(x, w.terrain.ground_height_m(x, z), z);
    let at = w.focus;
    w.terrain.preload_around(at, 0, 400);
    w.step(FIXED_DT);
}

fn plant(w: &VoxelWorld, rule: &str) -> ObjectId {
    w.objects.iter().find(|(_, o)| o.name.contains(&format!(":{rule}:"))).expect("the plant").0
}

struct Ground<'a>(StaticCursor<'a>);

impl WalkerQueries for Ground<'_> {
    fn area(&mut self, w: &WalkerState, dt: f64) -> bool {
        let (lo, hi) = walker_area(w, dt);
        self.0.prepare(lo, hi, true, |_| false, true);
        self.0.relief_only(lo, hi)
    }
    fn sweep_clear(&mut self, w: &WalkerState, axis: usize, d: f64) -> bool {
        let (lo, hi) = sweep_box(w, axis, d);
        self.0.clear(lo, hi)
    }
    fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
        statics.then(|| self.0.ray(o, d, length, false).map(|h| h.t)).flatten()
    }
}

/// Where a walker that leaves `from` along x at 2 m/s is after `s` seconds.
fn walk(w: &VoxelWorld, from: [f64; 2], s: f64) -> DVec3 {
    let mut ground = Ground(w.static_matter.cursor());
    let mut body = WalkerState::new(DVec3::new(from[0], w.terrain.ground_height_m(from[0], from[1]) + 0.05, from[1]), 0.22, 1.7, 0.35, 1.1);
    (body.input.move_xz, body.input.speed) = ([1.0, 0.0], 2.0);
    for _ in 0..(s / FIXED_DT) as usize {
        walk_step(&mut body, &mut ground, FIXED_DT);
    }
    body.position
}

const BUSH: [f64; 2] = [-40.0, 60.0];
const PINE: [f64; 2] = [-40.0, 64.0];

#[test]
fn one_goes_through_a_bush_and_is_stopped_by_a_trunk() {
    let grown = |bush: Value, pine: Value| {
        let mut w = world_of("test-plants", json!([planted("bush", "mastic", &[BUSH], bush), planted("pine", "young-pine", &[PINE], pine)]), true);
        load(&mut w, BUSH[0], 62.0);
        w
    };
    let solid = grown(json!({}), json!({}));
    let w = grown(json!({ "solid": false }), json!({ "collider": { "cylinder": [0.15, 1.8] } }));
    let (start, past) = (BUSH[0] - 1.5, BUSH[0] + 1.0);
    let held = walk(&solid, [start, BUSH[1]], 1.5);
    assert!(held.x < BUSH[0], "a hard bush stops a walker: {held:?}");
    let through = walk(&w, [start, BUSH[1]], 1.5);
    assert!(through.x > past, "{through:?}");
    let at_trunk = walk(&w, [PINE[0] - 1.5, PINE[1]], 1.5);
    assert!((at_trunk.x - (PINE[0] - 0.15 - 0.22)).abs() < 0.12, "stopped by the trunk: {at_trunk:?}");
    // (under its low boughs and over its roots: 25 cm from its trunk)
    let beside = walk(&w, [PINE[0] - 1.5, PINE[1] + 0.45], 1.5);
    assert!(beside.x > PINE[0] + 0.8, "beside the trunk: {beside:?}");

    // (a sight ray, and one that asks for all there is)
    let (bush, pine) = (plant(&w, "bush"), plant(&w, "pine"));
    let eye = |at: [f64; 2], up: f64| DVec3::new(at[0] - 3.0, w.terrain.ground_height_m(at[0], at[1]) + up, at[1]);
    let of = |h: Option<tp_world::WorldRayHit>| h.map(|h| h.target);
    assert!(of(w.raycast(eye(BUSH, 0.35), DVec3::X, 5.0)).is_none());
    assert!(matches!(of(w.raycast_whole(eye(BUSH, 0.35), DVec3::X, 5.0, &[])), Some(WorldHitTarget::StaticObject(o)) if o == bush));
    assert!(of(w.raycast_whole(eye(BUSH, 0.35), DVec3::X, 5.0, &[&w.objects[bush].name])).is_none());
    let hit = w.raycast(eye(PINE, 1.0), DVec3::X, 5.0).expect("the trunk");
    assert!(matches!(hit.target, WorldHitTarget::StaticObject(o) if o == pine) && (hit.distance_m - 2.85).abs() < 0.1, "{hit:?}");
    assert!(of(w.raycast(eye(PINE, 2.4), DVec3::X, 5.0)).is_none(), "over its cylinder, its boughs do not stop it");
    assert!(of(w.raycast_whole(eye(PINE, 2.4), DVec3::X, 5.0, &[])).is_some());
    let q = WorldQueries::new(&w);
    let all = QueryFilter { whole: true, ..Default::default() };
    let box_at = |at: [f64; 2]| {
        let y = w.terrain.ground_height_m(at[0], at[1]);
        (DVec3::new(at[0] - 0.3, y + 0.25, at[1] - 0.3), DVec3::new(at[0] + 0.3, y + 0.65, at[1] + 0.3))
    };
    let (lo, hi) = box_at(BUSH);
    assert_eq!((q.box_free(lo, hi, &QueryFilter::default()), q.box_free(lo, hi, &all)), (Ok(true), Ok(false)), "room to put something down");
    let (lo, hi) = box_at(PINE);
    assert_eq!(q.box_free(lo, hi, &QueryFilter::default()), Ok(false));
    let named = q.ray(eye(BUSH, 0.35), DVec3::X, 5.0, &all).unwrap().unwrap();
    assert_eq!(named.object.as_deref(), Some(w.objects[bush].name.as_str()));
    assert!(w.objects[bush].lets_through() && !w.objects[pine].lets_through());
}

/// A crate let fall on a bush one goes through lies on the ground; on a hard one, on it.
#[test]
fn a_body_falls_through_a_bush() {
    let rest = |bush: Value| {
        let mut w = world_of("test-plants", json!([planted("bush", "mastic", &[BUSH], bush)]), true);
        load(&mut w, BUSH[0], BUSH[1]);
        let ground = w.terrain.ground_height_m(BUSH[0], BUSH[1]);
        let wood = w.palette.material_index("wood").unwrap();
        let origin = DVec3::new(BUSH[0] - 0.15, ground + 1.2, BUSH[1] - 0.15);
        w.apply_command(Command::AddBlock { name: "let-fall".into(), origin, rotation: DQuat::IDENTITY, dims_cm: [30, 30, 30], material: wood, mode: Mode::Rigid, undo: tp_world::UndoMode::None });
        for _ in 0..180 {
            w.step(FIXED_DT);
        }
        let o = w.objects.values().find(|o| o.name == "let-fall").expect("the crate");
        let middle = o.position + o.rotation * DVec3::splat(0.15);
        assert!((middle.x - BUSH[0]).hypot(middle.z - BUSH[1]) < 1.5, "{middle:?}");
        middle.y - w.terrain.ground_height_m(middle.x, middle.z)
    };
    let (through, held) = (rest(json!({ "solid": false })), rest(json!({})));
    println!("the middle of a crate let fall on a bush rests {:.2} m over the ground, {:.2} when the bush is solid", through, held);
    assert!(through < 0.3 && held > through + 0.1);
}

/// What digs, cuts and blasts finds the cells; what is left of a plant keeps its rule, or stands by its cells where a shape stood for it.
#[test]
fn a_plant_is_dug_cut_and_blasted_by_its_cells() {
    let mut w = world_with(
        "test-plants",
        json!([
            planted("bush", "mastic", &[BUSH], json!({ "solid": false })),
            planted("woody", "mastic", &[[-36.0, 60.0]], json!({ "solid": { "except": ["foliage"] } })),
            planted("pine", "young-pine", &[PINE], json!({ "collider": { "cylinder": [0.3, 1.8] } }))
        ]),
    );
    load(&mut w, BUSH[0], 62.0);
    let cells = |w: &VoxelWorld, id: ObjectId| w.objects.get(id).map_or(0, |o| o.volume.solid_count);
    let (bush, woody, pine) = (plant(&w, "bush"), plant(&w, "woody"), plant(&w, "pine"));
    let at = |w: &VoxelWorld, p: [f64; 2], up: f64| DVec3::new(p[0], w.terrain.ground_height_m(p[0], p[1]) + up, p[1]);
    for (id, p) in [(bush, BUSH), (woody, [-36.0, 60.0])] {
        let before = cells(&w, id);
        let center = at(&w, p, 0.5) + DVec3::X * 0.25;
        w.apply_command(Command::Dig { center, radius_m: 0.2, material: None });
        for _ in 0..4 {
            w.step(FIXED_DT);
        }
        assert!(cells(&w, id) < before, "dug: {} of {before}", cells(&w, id));
    }
    assert!(w.objects[bush].lets_through(), "what is left of it still lets one through");
    assert!(w.raycast(at(&w, BUSH, 0.35) - DVec3::X * 3.0, DVec3::X, 5.0).is_none());
    // (what is left of the other: its stems alone)
    let hit = w.raycast(at(&w, [-36.0, 60.0], 0.12) - DVec3::X * 2.0, DVec3::X, 3.0).expect("its stems at their foot");
    assert_eq!(hit.material, w.palette.material_index("plant-bark").unwrap());

    // (the pine cut through a metre up: its top falls, its stump stands by its cells)
    let ray = |w: &VoxelWorld, up: f64| w.raycast(at(w, PINE, up) - DVec3::X * 2.0, DVec3::X, 4.0).map(|h| h.distance_m);
    assert!((ray(&w, 0.5).unwrap() - 1.7).abs() < 0.05, "its cylinder");
    let center = at(&w, PINE, 1.0);
    w.apply_command(Command::Dig { center, radius_m: 0.25, material: None });
    for _ in 0..90 {
        w.step(FIXED_DT);
    }
    let falling = w.objects.values().filter(|o| o.mode == Mode::Rigid && o.volume.solid_count > 2000).count();
    assert!(falling >= 1 || w.objects.get(pine).is_none_or(|o| o.mode == Mode::Rigid), "its top fell");
    // (what fell out of the way: it lies about the stump, told by its boxes while it moves)
    let fell: Vec<ObjectId> = w.objects.iter().filter(|(_, o)| o.mode == Mode::Rigid).map(|(id, _)| id).collect();
    fell.into_iter().for_each(|id| w.remove_object(id));
    let stump = ray(&w, 0.5).expect("its stump");
    assert!(stump > 1.85 && stump < 2.1, "the stump is its wood, not the cylinder: {stump}");

    let before = cells(&w, bush);
    let center = at(&w, BUSH, 0.4);
    w.apply_command(Command::Explode { center, radius_m: 0.5, force: 900.0, ignite: false, seed: 3 });
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    assert!(cells(&w, bush) * 2 < before, "blasted: {} of {before}", cells(&w, bush));
}

/// A car drives through a row of bushes as if none were there, its wheels too, and stops at a pine.
#[test]
fn a_car_goes_through_bushes_and_stops_at_a_trunk() {
    let drive = |points: &[[f64; 2]], model: &str, options: Value| -> Vec<DVec3> {
        let rules = if points.is_empty() { json!([]) } else { json!([planted("row", model, points, options)]) };
        let mut w = world_with("test-vehicles", rules);
        let car = w.vehicle_named("car").expect("the car");
        let oid = w.vehicles[w.vehicle_ids.iter().position(|&v| v == car).unwrap()].id;
        w.focus = w.objects[oid].position;
        let start = w.focus;
        w.terrain.preload_around(start, 0, 256);
        let mut way = Vec::new();
        for i in 0..240 {
            if i == 60 {
                w.apply_command(Command::Vehicle { vehicle_id: car, command: tp_physics::VehicleCommand { throttle: Some(1.0), ..Default::default() } });
            }
            let o = &w.objects[oid];
            way.push(o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005));
            w.focus = way[i];
            w.step(FIXED_DT);
        }
        way
    };
    let free = drive(&[], "mastic", json!({}));
    let (from, to) = (free[60], free[239]);
    let (run, along) = (from.distance(to), (to - from).normalize());
    assert!(run > 12.0, "{run}");
    let on = |m: f64| (from + along * m).to_array();
    let row: Vec<[f64; 2]> = (0..8).map(|k| on(6.0 + 0.6 * k as f64)).map(|p| [p[0], p[2]]).collect();
    let through = drive(&row, "mastic", json!({ "solid": false }));
    assert!(through[239].distance(to) < 0.02, "through eight bushes: {:?}, without them {to:?}", through[239]);
    let solid = drive(&row, "mastic", json!({}));
    println!("after 3 s the car is {run:.2} m away, {:.2} through solid bushes", solid[239].distance(from));
    let p = on(9.0);
    let stopped = drive(&[[p[0], p[2]]], "young-pine", json!({ "collider": { "cylinder": [0.25, 2.0] } }));
    assert!(stopped[239].distance(from) < 8.5, "stopped by a pine 9 m away: {:.2}", stopped[239].distance(from));
}

/// A column that comes with the threads brings its plants with their contacts made; the static matter holds them apart.
#[test]
fn contacts_come_with_the_columns() {
    let loaded = load_scene("test-plants", &FsAssetSource::new(scenes())).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    w.terrain.start_pool(2);
    w.focus = DVec3::new(30.0, w.terrain.ground_height_m(30.0, -20.0), -20.0);
    let start = Instant::now();
    let count = |w: &VoxelWorld, rule: &str| w.objects.values().filter(|o| o.scatter.is_some() && o.name.contains(rule)).count();
    while start.elapsed().as_secs() < 60 && (count(&w, ":mastic:") < 8 || count(&w, ":pine:") < 3) {
        w.step(FIXED_DT);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    w.step(FIXED_DT);
    println!("{} bushes, {} pines after {:.1} s", count(&w, ":mastic:"), count(&w, ":pine:"), start.elapsed().as_secs_f64());
    let solids: std::collections::HashMap<ObjectId, IVec3> = w.static_matter.objects.iter().map(|o| (o.id, (o.volume.dims))).collect();
    for (id, o) in w.objects.iter().filter(|(_, o)| o.scatter.is_some()) {
        let through = [":mastic:", ":fescue:", ":pebbles:"].iter().any(|r| o.name.contains(r));
        assert_eq!(!solids.contains_key(&id), through, "{}", o.name);
        assert_eq!(o.lets_through(), through, "{}", o.name);
    }
    let pine = w.static_matter.objects.iter().find(|e| w.objects[e.id].name.contains(":pine:")).expect("a pine");
    assert!(pine.volume.solid_count * 2 < w.objects[pine.id].volume.solid_count * 3);
    assert!(pine.hi.x - pine.lo.x < 1.0, "its box is its cylinder's: {:?}", pine.hi - pine.lo);
}

/// Two rules that scatter one model, the first one's plants far off: the second's come with their columns all the same. (The volume they share was made
/// under the name of the rule that asked and awaited under the other's: every column stayed without its plants.)
#[test]
fn two_rules_of_one_model_both_grow() {
    let rules = json!([
        planted("there", "mastic", &[[400.0, 400.0]], json!({})),
        planted("here", "mastic", &[[30.0, -20.0], [33.0, -18.0]], json!({ "solid": false })),
        planted("pole", "mastic", &[[27.0, -22.0]], json!({ "collider": { "cylinder": [0.1, 1.0] } })),
    ]);
    let mut w = world_with("test-plants", rules);
    w.terrain.start_pool(2);
    w.focus = DVec3::new(30.0, w.terrain.ground_height_m(30.0, -20.0), -20.0);
    let start = Instant::now();
    let grown = |w: &VoxelWorld, rule: &str| w.objects.values().filter(|o| o.name.contains(rule)).count();
    while start.elapsed().as_secs() < 30 && !(grown(&w, ":here:") == 2 && grown(&w, ":pole:") == 1 && w.terrain.arrived.is_empty() && w.terrain.columns_waiting() == 0) {
        w.step(FIXED_DT);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!((grown(&w, ":here:"), grown(&w, ":pole:"), w.terrain.arrived.len()), (2, 1, 0));
    assert_eq!(grown(&w, ":there:"), 0);
}

fn env(name: &str, otherwise: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| otherwise.into())
}

/// A walk of `test-plants`' wood with its plants solid (what every plant was), then as the scene has them, in turn, three times each: what a
/// step takes of the world, of the walker, of sight rays about it, what the static matter keeps. The walker is put on its way at each step,
/// whatever held it: both walk the same, and the share of the steps where it was held is told.
#[test]
#[ignore]
fn a_walk_through_a_thicket() {
    let dir = env("SCENES", scenes().to_str().unwrap());
    let id = env("SCENE", "test-plants");
    let pair = |name: &str, otherwise: &str| -> [f64; 2] {
        let v: Vec<f64> = env(name, otherwise).split(',').map(|x| x.parse().unwrap()).collect();
        [v[0], v[1]]
    };
    let (from, to) = (pair("FROM", "-10,-40"), pair("TO", "60,-20"));
    let mut loaded = load_scene(&id, &FsAssetSource::new(&dir)).unwrap();
    let (soft, trunks) = (env("SOFT", "\0"), env("TRUNKS", "\0"));
    for r in loaded.description.terrain.as_mut().unwrap().scatter.as_mut().unwrap() {
        let id = r.id.clone().unwrap_or_default();
        if id.starts_with(&soft) {
            r.solid = Some(serde_json::from_value(json!(false)).unwrap());
        } else if id.starts_with(&trunks) {
            r.collider = Some(serde_json::from_value(json!({ "cylinder": [0.12, 1.5] })).unwrap());
        }
    }
    let mut solid = loaded.clone();
    for r in solid.description.terrain.as_mut().unwrap().scatter.as_mut().unwrap() {
        (r.solid, r.collider) = (None, None);
    }
    println!("{:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}", "", "plants", "in matter", "step ms", "columns", "its plants", "statics", "walker us", "ray us", "held");
    for _ in 0..3 {
        for (what, scene) in [("solid", &solid), ("as asked", &loaded)] {
            let mut w = VoxelWorld::from_loaded_scene(scene);
            let way = DVec3::new(to[0] - from[0], 0.0, to[1] - from[1]).normalize();
            let length = (to[0] - from[0]).hypot(to[1] - from[1]);
            let y = w.terrain.ground_height_m(from[0], from[1]);
            let mut body = WalkerState::new(DVec3::new(from[0], y + 0.05, from[1]), 0.22, 1.7, 0.35, 1.1);
            (body.input.move_xz, body.input.speed) = ([way.x, way.z], 2.5);
            let mut parts = [0.0; 3];
            let (mut step, mut walker, mut rays, mut held, mut n, mut plants, mut kept) = (0.0, 0.0, 0.0, 0, 0, 0, 0);
            for i in 0..(length / 2.5 / FIXED_DT) as usize {
                let on = DVec3::new(from[0], 0.0, from[1]) + way * (2.5 * FIXED_DT * i as f64);
                body.position = DVec3::new(on.x, w.terrain.ground_height_m(on.x, on.z) + 0.02, on.z);
                (body.vy, body.grounded) = (0.0, true);
                w.focus = body.position;
                let (at, tick) = (w.focus, w.tick);
                w.terrain.preload_around(at, tick, 400);
                let t = Instant::now();
                w.step(FIXED_DT);
                step += t.elapsed().as_secs_f64();
                for (p, ms) in parts.iter_mut().zip([w.stats.stream_ms, w.stats.scatter_ms, w.stats.statics_ms]) {
                    *p += ms * 1e-3;
                }
                w.refresh_statics();
                let mut ground = Ground(w.static_matter.cursor());
                let t = Instant::now();
                walk_step(&mut body, &mut ground, FIXED_DT);
                walker += t.elapsed().as_secs_f64();
                held += ((body.position.x - on.x).hypot(body.position.z - on.z) < 1.25 * FIXED_DT) as usize;
                let t = Instant::now();
                for k in 0..8 {
                    let a = (i * 8 + k) as f64 * 2.399;
                    std::hint::black_box(w.raycast(body.position + DVec3::Y * 1.6, DVec3::new(a.cos(), -0.12, a.sin()).normalize(), 8.0));
                }
                rays += t.elapsed().as_secs_f64();
                n += 1;
                plants = plants.max(w.objects.values().filter(|o| o.scatter.is_some()).count());
                kept = kept.max(w.static_matter.objects.len());
            }
            let each = |s: f64, by: f64| s / n as f64 * by;
            println!(
                "{what:>8} {plants:>8} {kept:>9} {:>9.2} {:>9.2} {:>10.2} {:>9.2} {:>9.1} {:>9.1} {:>7.0} %",
                each(step, 1e3),
                each(parts[0], 1e3),
                each(parts[1], 1e3),
                each(parts[2], 1e3),
                each(walker, 1e6),
                each(rays, 1e6) / 8.0,
                100.0 * held as f64 / n as f64,
            );
        }
    }
}
