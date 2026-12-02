//! The model actors through the world's own paths, where no golden reaches (the oracle's world without physics has no walking body, no
//! limp body, no Rapier joint): a jump, a ragdoll falling on the floor and standing up again, a revive, a ray picking an animated part,
//! a dig through the world's ray cutting a forearm off, a blast on an actor. test-models: its floor's top at y = 0.

use std::path::Path;

use glam::DVec3;
use serde_json::json;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, Mode, VoxelWorld, WorldHitTarget};

fn world() -> Option<VoxelWorld> {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    Some(VoxelWorld::from_loaded_scene(&load_scene("test-models", &FsAssetSource::new(dir)).unwrap()))
}
fn act(w: &mut VoxelWorld, c: serde_json::Value) {
    let mut c = c;
    c["type"] = json!("actor/v1");
    let r = w.apply_command(Command::ModelActor(c.clone()));
    assert!(matches!(r, tp_world::CommandOutcome::Ok), "{c}: {r:?}");
}
fn actor<'a>(w: &'a VoxelWorld, id: &str) -> &'a tp_world::model_actors::ModelActor {
    w.model_actors.list.iter().find(|a| a.id == id).unwrap()
}

#[test]
fn a_standing_actor_jumps_and_lands() {
    let Some(mut w) = world() else { return };
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let y0 = actor(&w, "immobile").p[1];
    act(&mut w, json!({ "id": "immobile", "jump": true }));
    let mut top = y0;
    for _ in 0..120 {
        w.step(FIXED_DT);
        top = top.max(actor(&w, "immobile").p[1]);
    }
    let a = actor(&w, "immobile");
    eprintln!("jumped from {y0:.3} m to {top:.3} m, back at {:.3} m", a.p[1]);
    assert!(top > y0 + 0.2, "its root rose with its body");
    assert!(a.p[1].abs() < 0.08, "it landed on the floor");
}

#[test]
fn a_ragdoll_falls_on_the_floor_and_stands_up() {
    let Some(mut w) = world() else { return };
    for _ in 0..20 {
        w.step(FIXED_DT);
    }
    act(&mut w, json!({ "id": "walker", "ragdoll": true, "impulse": [0, 20, 60] }));
    let a = actor(&w, "walker");
    assert!(a.ragdoll && a.limp.iter().all(|&l| l));
    assert_eq!(w.model_actors.joints.iter().filter(|j| j.id.starts_with("walker:")).count(), 10, "a ball joint per part but its hips");
    for _ in 0..240 {
        w.step(FIXED_DT);
    }
    let a = actor(&w, "walker");
    let parts: Vec<_> = a.parts.iter().map(|&o| &w.objects[o]).collect();
    let built = w.model_actors.joints.iter().filter(|j| j.id.starts_with("walker:") && j.built.is_some()).count();
    // (each part's lowest corner: the floor holds them, the joints hold them together)
    let lowest = parts.iter().map(|o| o.world_aabb().0.y).fold(f64::INFINITY, f64::min);
    let hips = parts[0].position;
    let spread = parts.iter().map(|o| (o.position - hips).length()).fold(0.0, f64::max);
    eprintln!("after 4 s limp: {built} joints built, its lowest at {lowest:.3} m, its parts within {spread:.2} m of its hips at {hips:?}");
    assert!(parts.iter().all(|o| o.mode == Mode::Rigid && o.body.is_some()));
    assert_eq!(built, 10);
    assert!(lowest > -0.1, "on the floor, not through it");
    assert!(spread < 1.5, "held together by its joints");
    assert!(hips.y < 0.5, "lying down");
    // (up again where it lies)
    act(&mut w, json!({ "id": "walker", "stand": { "clip": "idle" } }));
    let a = actor(&w, "walker");
    assert!(!a.ragdoll && a.limp.iter().all(|&l| !l));
    assert!((a.p[0] - hips.x).abs() < 0.3 && (a.p[2] - hips.z).abs() < 0.3, "where its hips were");
    assert!(a.p[1].abs() < 0.05, "its feet on the floor: {}", a.p[1]);
    assert_eq!(w.model_actors.joints.iter().filter(|j| j.id.starts_with("walker:")).count(), 0);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let a = actor(&w, "walker");
    assert!(a.parts.iter().all(|&o| w.objects[o].mode == Mode::Kinematic && w.objects[o].body.is_none()));
    let head = &w.objects[a.parts[8]];
    assert!(head.position.y > 1.2, "its head up again: {}", head.position.y);
}

#[test]
fn a_cut_actor_revived_is_whole() {
    let Some(mut w) = world() else { return };
    w.step(FIXED_DT);
    let k = actor(&w, "immobile").part_index("upperArmL").unwrap();
    let oid = actor(&w, "immobile").parts[k];
    let count = w.objects[oid].volume.solid_count;
    let cells: Vec<glam::IVec3> = (0..30).flat_map(|x| (14..18).flat_map(move |y| (0..30).map(move |z| glam::IVec3::new(x, y, z)))).collect();
    assert!(w.take_cells(oid, &cells) > 100);
    w.step(FIXED_DT);
    assert!(actor(&w, "immobile").severed.len() == 1, "its forearm cut off: {:?}", actor(&w, "immobile").severed);
    act(&mut w, json!({ "id": "immobile", "revive": { "position": [0.5, 0, -2], "yaw": 90 } }));
    let a = actor(&w, "immobile");
    assert_eq!(w.objects[oid].volume.solid_count, count, "its arm whole again");
    assert!(!a.ragdoll && a.limp.iter().all(|&l| !l) && a.severed.is_empty() && a.cut.iter().all(|&c| !c));
    assert_eq!((a.p, a.yaw), ([0.5, 0.0, -2.0], 90.0));
    assert_eq!(w.model_actors.list.last().unwrap().id, "immobile", "made again last, as a spawned actor");
    w.step(FIXED_DT);
    assert!(w.model_actors.joints.iter().all(|j| !j.id.starts_with("immobile:")));
}

#[test]
fn the_worlds_ray_meets_an_animated_part_and_a_dig_there_cuts_a_forearm() {
    let Some(mut w) = world() else { return };
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    // (the immobile actor's left elbow: its forearm's bone head, in the world)
    let a = actor(&w, "immobile");
    let k = a.part_index("foreArmL").unwrap();
    let fore = &w.objects[a.parts[k]];
    let h = &a.joints.heads[3 * k..3 * k + 3];
    let elbow = fore.position + fore.rotation * (DVec3::new(h[0], h[1], h[2]) * 0.01);
    let eye = elbow + DVec3::new(1.5, 0.2, 0.0);
    let hit = w.raycast(eye, elbow - eye, 5.0).expect("the ray meets the arm");
    eprintln!("ray hit {:?} at {:.3} m, {:?}", hit.target, hit.distance_m, hit.point);
    let WorldHitTarget::ActorPart(o) = hit.target else { panic!("an animated part: {:?}", hit.target) };
    assert!(w.objects[o].name.starts_with("immobile/"));
    w.apply_command(Command::Dig { center: elbow, radius_m: 0.07, material: None });
    w.step(FIXED_DT);
    let a = actor(&w, "immobile");
    eprintln!("severed: {:?}", a.severed);
    assert!(a.severed.iter().any(|e| e.part == "immobile/foreArmL"), "its forearm severed");
    assert!(a.limp[k] && !a.ragdoll, "the forearm limp alone, the rest animated");
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let fore = &w.objects[actor(&w, "immobile").parts[k]];
    assert!(fore.body.is_some() && fore.world_aabb().0.y < 0.3, "the forearm fell to the floor: {:?}", fore.world_aabb().0);
}

#[test]
fn a_blast_on_an_actor_carves_its_parts_and_it_goes_limp() {
    let Some(mut w) = world() else { return };
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let chest = {
        let a = actor(&w, "immobile");
        let o = &w.objects[a.parts[3]];
        let d = o.volume.dims;
        o.position + o.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005)
    };
    let before: u64 = actor(&w, "immobile").parts.iter().map(|&o| w.objects[o].volume.solid_count).sum();
    w.apply_command(Command::Explode { center: chest + DVec3::new(0.0, 0.0, 0.12), radius_m: 0.25, force: 400.0, ignite: false, seed: 1 });
    w.step(FIXED_DT);
    let a = actor(&w, "immobile");
    let after: u64 = a.parts.iter().map(|&o| w.objects[o].volume.solid_count).sum();
    eprintln!("cells {before} -> {after}, severed {:?}", a.severed.iter().map(|e| (&e.part, e.whole)).collect::<Vec<_>>());
    assert!(after < before, "its parts carved");
    assert!(!a.severed.is_empty(), "a joint cut");
}

#[test]
fn a_ragdoll_thrown_off_the_floor_is_not_made_again_under_the_world() {
    let Some(mut w) = world() else { return };
    w.step(FIXED_DT);
    // (test-models' slab ends at z = -5: the idle actor at z = -2.5 thrown over its edge)
    act(&mut w, json!({ "id": "immobile", "ragdoll": true, "impulse": [0, 40, -900] }));
    for _ in 0..300 {
        w.step(FIXED_DT);
    }
    let a = actor(&w, "immobile");
    let fallen = a.parts.iter().filter(|&&o| w.objects[o].body.is_none()).count();
    let bodies = w.physics.bodies.len();
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    eprintln!("{fallen} of 11 parts without a body under the world (kill_y {:.2}), {bodies} bodies then {}", w.kill_y, w.physics.bodies.len());
    assert_eq!(fallen, 11, "every part fell under the world");
    assert_eq!(w.physics.bodies.len(), bodies, "none made again");
}

#[test]
fn a_limp_part_carved_gets_its_new_volume_in_the_physics() {
    let Some(mut w) = world() else { return };
    w.step(FIXED_DT);
    act(&mut w, json!({ "id": "immobile", "ragdoll": true }));
    w.step(FIXED_DT);
    let k = actor(&w, "immobile").part_index("spine1").unwrap();
    let oid = actor(&w, "immobile").parts[k];
    let h0 = w.objects[oid].body.expect("a body once limp");
    let cells: Vec<glam::IVec3> = (0..50).flat_map(|x| (20..43).flat_map(move |y| (0..30).map(move |z| glam::IVec3::new(x, y, z)))).collect();
    assert!(w.take_cells(oid, &cells) > 1000);
    w.step(FIXED_DT);
    let h1 = w.objects[oid].body.expect("a body still");
    assert_ne!(h0, h1, "its body made again from its new volume");
    let joints = w.model_actors.joints.iter().filter(|j| (j.a == oid || j.b == oid) && j.built.is_some_and(|b| b.h1 == h1 || b.h2 == h1)).count();
    eprintln!("spine1 carved: body {h0:?} -> {h1:?}, {joints} joints on the new body");
    assert!(joints >= 1, "its joints built again on it");
}

#[test]
fn a_walking_actors_capsule_resizes_in_place_and_waits_for_overhead_room() {
    let Some(mut w) = world() else { return };
    // Let walker spawn its walking character on the floor.
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    // Stop walker in place so it stays directly under the ceiling slab we place above it.
    act(&mut w, json!({ "id": "walker", "path": null }));
    let body_handle = actor(&w, "walker").body.as_ref().expect("walking body").body;
    let feet = actor(&w, "walker").body.as_ref().unwrap().state.position;
    assert!((actor(&w, "walker").body.as_ref().unwrap().state.height - 1.7).abs() < 1e-9);

    // Crouch immediately in place on the same Rapier body.
    act(&mut w, json!({ "id": "walker", "capsule": { "height": 1.0, "radius": 0.2 } }));
    let b = actor(&w, "walker").body.as_ref().unwrap();
    assert_eq!(b.body, body_handle, "resized in place on the same body");
    assert!((b.state.height - 1.0).abs() < 1e-9);
    assert!((b.state.radius - 0.2).abs() < 1e-9);

    // Place a static concrete ceiling right over its crouched head at y = feet.y + 1.30 m.
    let mat = w.palette.material_index("concrete").unwrap();
    let ceil_origin = DVec3::new(feet.x - 0.5, feet.y + 1.30, feet.z - 0.5);
    let ceil_id = match w.apply_command(Command::CreateStructure {
        name: "low-ceiling".into(),
        origin: ceil_origin,
        rotation: glam::DQuat::IDENTITY,
        dims_cm: [100, 12, 100],
        material: mat,
        mode: Mode::Static,
        undo: tp_world::UndoMode::None,
    }) {
        tp_world::CommandOutcome::Spawned(id) => id,
        other => panic!("expected Spawned: {other:?}"),
    };
    w.refresh_statics();

    // Ask to stand back up to default 1.7 m: overhead rays must block growth.
    act(&mut w, json!({ "id": "walker", "capsule": null }));
    for _ in 0..5 {
        w.step(FIXED_DT);
    }
    let b = actor(&w, "walker").body.as_ref().unwrap();
    assert_eq!(b.body, body_handle);
    assert!((b.state.height - 1.0).abs() < 1e-9, "blocked under ceiling: height = {}", b.state.height);

    // Remove the ceiling and step: the capsule retries automatically and grows back to 1.7 m in place.
    w.remove_object(ceil_id);
    w.step(FIXED_DT);
    let b = actor(&w, "walker").body.as_ref().unwrap();
    assert_eq!(b.body, body_handle, "still the same body after standing up");
    assert!((b.state.height - 1.7).abs() < 1e-9, "stood back up to 1.7 m: {}", b.state.height);
    assert!((b.state.radius - 0.22).abs() < 1e-9, "radius restored to 0.22 m: {}", b.state.radius);
}

#[test]
fn step_rules_observe_actor_hits_and_runtime_spawn_remove() {
    use std::sync::{Arc, Mutex};
    use tp_world::{ActorHit, HitKind, StepContext, StepRules};

    let Some(mut w) = world() else { return };
    let seen = Arc::new(Mutex::new(Vec::<Vec<ActorHit>>::new()));
    struct HitWatcher(Arc<Mutex<Vec<Vec<ActorHit>>>>);
    impl StepRules for HitWatcher {
        fn on_start(&mut self, ctx: &mut StepContext<'_>) {
            let r = ctx.command(Command::ModelActor(json!({
                "type": "actor-spawn/v1", "id": "bot", "model": "human", "position": [0.8, 0, -1.5], "clip": "idle"
            })));
            assert!(matches!(r, tp_world::CommandOutcome::Ok));
        }
        fn on_step(&mut self, ctx: &mut StepContext<'_>) {
            self.0.lock().unwrap().push(ctx.hits().to_vec());
            if ctx.tick() == 3 {
                let r = ctx.command(Command::ModelActor(json!({ "type": "actor-remove/v1", "id": "bot" })));
                assert!(matches!(r, tp_world::CommandOutcome::Ok));
            }
        }
    }
    w.set_rules(Box::new(HitWatcher(Arc::clone(&seen))));
    w.step(FIXED_DT);
    assert!(w.model_actors.list.iter().any(|a| a.id == "bot"), "spawned by on_start");

    // Push the spawned bot's head before tick 2: rules must observe it on tick 2 and see empty hits on tick 3.
    let head = w.objects.iter().find(|(_, o)| o.name == "bot/head").map(|(id, _)| id).unwrap();
    let pt = w.objects[head].position;
    w.apply_command(Command::Push { object: head, impulse: DVec3::X, point: Some(pt) });
    w.step(FIXED_DT);
    w.step(FIXED_DT);
    assert!(w.model_actors.list.iter().all(|a| a.id != "bot"), "removed on tick 3");

    let log = seen.lock().unwrap();
    assert_eq!(log.len(), 3);
    assert!(log[0].is_empty());
    assert_eq!(log[1].len(), 1);
    assert_eq!(log[1][0].actor, "bot");
    assert_eq!(log[1][0].part, "head");
    assert_eq!(log[1][0].kind, HitKind::Push);
    assert!(log[2].is_empty(), "step_hits cleared after each rules step");
}
