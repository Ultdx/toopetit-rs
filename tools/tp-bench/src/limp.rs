//! `tp-bench limp`: the physics after an actor goes limp, through the world (`VoxelWorld`, the model actors, Rapier 0.36), as the
//! oracle's two benches measure it (Rapier 0.17: its poses cannot match to the bit, its behaviour is compared):
//! - the plate (`tests/ragdoll-bench.mjs`): N humanoids of test-models standing in a grid on its floor (its statue and its own actors
//!   away), each turned by 37°, all gone limp at once with a small push forward (15 N·s along +z); second by second the ms of the step,
//!   then when each comes to rest (its parts under 1 cm/s, the velocity at each part's corner as the oracle's objects have it) and sleeps,
//!   the largest speed of a part once all sleep, the speeds tamed (`too_fast`) and the ball joints' stops opened near a half turn.
//! - the ground (`tests/ragdoll-ground-bench.mjs`, `--scene=demo-load`): one actor of a scene gone limp where it stands on the scene's own
//!   terrain (no other object, scatter, water nor game), then second by second its parts awake, their largest speed, how far its parts
//!   still moved (mm), the ms of the step.
//!   tp-bench limp [--n=20] [--seconds=8] [--scenes=dir]
//!   tp-bench limp --scene=demo-load [--scenes=…/examples/demo-game-toopetitcraft/scenes] [--actor=runner-woman] [--at=-116.68,4.30,15]
//!     [--seconds=20]

use std::path::PathBuf;
use std::process::ExitCode;

use glam::DVec3;
use serde_json::json;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};
use std::time::Instant;

use crate::flag_value;

const ORACLE_SCENES: &str = "C:/Development/Projects/test-voxel-engine/scenes";
const DEMO_SCENES: &str = "C:/Development/Projects/test-voxel-engine/examples/demo-game-toopetitcraft/scenes";

/// A part's speed at its corner (the oracle's `o.velocity`: its body's velocity at the object's position), its body asleep or not.
fn part_state(w: &VoxelWorld, o: tp_physics::ObjectId) -> Option<(f64, bool, DVec3)> {
    let x = w.objects.get(o)?;
    let rb = w.physics.bodies.get(x.body?)?;
    let com = w.physics.origin.rapier_to_world(rb.center_of_mass());
    let (v, a) = (rb.linvel(), rb.angvel());
    let (v, a) = (DVec3::new(v.x as f64, v.y as f64, v.z as f64), DVec3::new(a.x as f64, a.y as f64, a.z as f64));
    Some(((v + a.cross(x.position - com)).length(), rb.is_sleeping(), x.position))
}

pub fn run(args: &[String]) -> ExitCode {
    if flag_value(args, "scene").is_some() { ground(args) } else { plate(args) }
}

/// One setting of the physics changed alone, to see what keeps a limp actor moving: `--no-self` (none of an actor's parts touches another),
/// `--iterations=n`, `--pgs=n`, `--stabilization=n`, `--no-recycle`, `--no-cluster`, `--warm-joints`, `--bias-friction`, `--prediction=m`,
/// `--no-keep` (the contacts' proxies written again at each step, `VoxelContacts::keep_proxies`), `--allowed=m`; `--extra=n` (the limp parts' bodies alone solved n times more, [`extra`]).
fn settings(args: &[String], w: &mut VoxelWorld) {
    let num = |name: &str| flag_value(args, name).and_then(|v| v.parse::<f64>().ok());
    let p = &mut w.physics.params;
    if let Some(x) = num("iterations") {
        p.num_solver_iterations = x as usize;
    }
    if let Some(x) = num("pgs") {
        p.num_internal_pgs_iterations = x as usize;
    }
    if let Some(x) = num("stabilization") {
        p.num_internal_stabilization_iterations = x as usize;
    }
    if let Some(x) = num("prediction") {
        p.normalized_prediction_distance = x as f32;
    }
    if let Some(x) = num("allowed") {
        p.normalized_allowed_linear_error = x as f32;
    }
    w.physics.contacts.keep_proxies &= !crate::has_flag(args, "no-keep");
    let p = &mut w.physics.params;
    p.contact_recycling &= !crate::has_flag(args, "no-recycle");
    p.contact_clustering &= !crate::has_flag(args, "no-cluster");
    p.warmstart_joints |= crate::has_flag(args, "warm-joints");
    p.friction_in_bias_pass |= crate::has_flag(args, "bias-friction");
    if crate::has_flag(args, "no-self") {
        for m in w.physics.filter_meta.values_mut().filter(|m| m.actor_id.is_some()) {
            m.actor_apart = true;
        }
    }
}

/// `--extra=n`: the limp parts' bodies solved n times more at each step (Rapier's per-body iterations), the other bodies as they are.
fn extra(args: &[String], w: &mut VoxelWorld, parts: &[Vec<tp_physics::ObjectId>]) {
    let Some(n) = flag_value(args, "extra").and_then(|v| v.parse::<usize>().ok()) else { return };
    for &o in parts.iter().flatten() {
        if let Some(rb) = w.objects[o].body.and_then(|h| w.physics.bodies.get_mut(h)) {
            rb.set_additional_solver_iterations(n);
        }
    }
}

/// A part's state before a step, for `--kicks`.
struct Before {
    part: tp_physics::ObjectId,
    energy: f64,
    v: DVec3,
    w: DVec3,
    contacts: usize,
    normal: DVec3,
    slept: bool,
}

/// The static contacts of body `h` at the last step: how many, their mean normal, the deepest (m; a gap negative).
fn ground_contacts(w: &VoxelWorld, h: rapier3d::prelude::RigidBodyHandle) -> (usize, DVec3, f64) {
    let Some(l) = w.physics.contacts.last.get(&h) else { return (0, DVec3::ZERO, 0.0) };
    let n = l.samples.iter().fold(DVec3::ZERO, |s, c| s + c.normal) / l.samples.len().max(1) as f64;
    (l.samples.len(), n, l.samples.iter().fold(f64::NEG_INFINITY, |d, c| d.max(c.depth)))
}

fn before(w: &VoxelWorld, parts: &[Vec<tp_physics::ObjectId>]) -> Vec<Before> {
    parts
        .iter()
        .flatten()
        .filter_map(|&part| {
            let h = w.objects[part].body?;
            let rb = w.physics.bodies.get(h)?;
            let (v, a) = (rb.linvel(), rb.angvel());
            let (contacts, normal, _) = ground_contacts(w, h);
            Some(Before { part, energy: rb.kinetic_energy() as f64, v: DVec3::new(v.x as f64, v.y as f64, v.z as f64), w: DVec3::new(a.x as f64, a.y as f64, a.z as f64), contacts, normal, slept: rb.is_sleeping() })
        })
        .collect()
}

/// `--kicks`: a part that was slow gains energy in one step (over `--gain` mJ, 5 by default): the step, what it gained, its static contacts
/// before and after, the other parts it touches (the deepest overlap, mm). `most` lines in all.
fn kicks(args: &[String], w: &VoxelWorld, was: &[Before], step: usize, most: &mut usize) {
    let gain = flag_value(args, "gain").and_then(|v| v.parse::<f64>().ok()).unwrap_or(5.0);
    // (how many parts were asleep before the step, and after)
    let slept = was.iter().filter(|b| b.slept).count();
    let sleeping = was.iter().filter(|b| w.objects[b.part].body.and_then(|h| w.physics.bodies.get(h)).is_some_and(|r| r.is_sleeping())).count();
    for b in was {
        let Some(h) = w.objects[b.part].body else { continue };
        let Some(rb) = w.physics.bodies.get(h) else { continue };
        let more = (rb.kinetic_energy() as f64 - b.energy) * 1000.0;
        if more < gain || b.energy * 1000.0 > 60.0 || *most == 0 {
            continue;
        }
        *most -= 1;
        let (v, a) = (rb.linvel(), rb.angvel());
        let (dv, dw) = (DVec3::new(v.x as f64, v.y as f64, v.z as f64) - b.v, DVec3::new(a.x as f64, a.y as f64, a.z as f64) - b.w);
        let (n, normal, deep) = ground_contacts(w, h);
        let mut others = Vec::new();
        for &c in rb.colliders() {
            for pair in w.physics.narrow_phase.contact_pairs_with(c) {
                let o = if pair.collider1 == c { pair.collider2 } else { pair.collider1 };
                let Some(&id) = w.physics.collider_objects.get(&o) else { continue };
                let deepest = pair.manifolds().iter().flat_map(|m| m.points.iter()).map(|p| p.dist as f64).fold(f64::INFINITY, f64::min);
                if deepest < 0.002 {
                    others.push(format!("{} {:.1}", w.objects[id].name.rsplit('/').next().unwrap_or(""), -deepest * 1000.0));
                }
            }
        }
        println!(
            "    step {step} ({:.2} s) {}: was {}, asleep {slept} -> {sleeping}: +{more:.0} mJ, dv [{:.2} {:.2} {:.2}] dw {:.1}; ground {} -> {n} contacts, normal [{:.2} {:.2} {:.2}] -> [{:.2} {:.2} {:.2}], deepest {:.1} mm; touches [{}]",
            step as f64 / 60.0, w.objects[b.part].name, if b.slept { "asleep" } else { "awake" }, dv.x, dv.y, dv.z, dw.length(), b.contacts, b.normal.x, b.normal.y, b.normal.z, normal.x, normal.y, normal.z, deep * 1000.0, others.join(", ")
        );
    }
}

/// `--trace`: at a second, the actors' kinetic energy (mJ), their parts awake, those with static contacts, the fastest part.
fn trace(w: &VoxelWorld, parts: &[Vec<tp_physics::ObjectId>], s: usize) {
    let (mut energy, mut awake, mut grounded, mut fastest) = (0.0f64, 0, 0, (0.0f64, String::new()));
    for &o in parts.iter().flatten() {
        let Some(h) = w.objects[o].body else { continue };
        let Some(rb) = w.physics.bodies.get(h) else { continue };
        energy += rb.kinetic_energy() as f64;
        awake += usize::from(!rb.is_sleeping());
        grounded += usize::from(w.physics.contacts.enabled_count.get(&h).is_some_and(|&n| n > 0));
        let v = part_state(w, o).map_or(0.0, |x| x.0);
        if v > fastest.0 {
            fastest = (v, w.objects[o].name.clone());
        }
    }
    println!("    {:>2} s: energy {:>9.3} mJ, awake {awake}, on the ground {grounded}, fastest {} {:.3} m/s", s / 60, energy * 1000.0, fastest.1, fastest.0);
}

fn plate(args: &[String]) -> ExitCode {
    let n: usize = flag_value(args, "n").and_then(|v| v.parse().ok()).unwrap_or(20);
    let seconds: f64 = flag_value(args, "seconds").and_then(|v| v.parse().ok()).unwrap_or(8.0);
    let dir = PathBuf::from(flag_value(args, "scenes").unwrap_or(ORACLE_SCENES));
    let Ok(mut loaded) = load_scene("test-models", &FsAssetSource::new(&dir)) else {
        eprintln!("test-models not found in {}", dir.display());
        return ExitCode::FAILURE;
    };
    loaded.description.objects.retain(|o| o.actor.is_none() && o.id != "statue");
    loaded.description.actors = Some(Vec::new());
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let side = (n as f64).sqrt().ceil() as usize;
    let ids: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
    for (i, id) in ids.iter().enumerate() {
        let p = [(i % side) as f64 * 1.1 - side as f64 * 0.55, 0.0, (i / side) as f64 * 1.1 - side as f64 * 0.55];
        let c = json!({ "type": "actor-spawn/v1", "id": id, "model": "human", "position": p, "yaw": (i * 37) % 360, "clip": "idle" });
        if let CommandOutcome::Refused(e) = w.apply_command(Command::ModelActor(c)) {
            eprintln!("{id}: {e}");
            return ExitCode::FAILURE;
        }
    }
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    for id in &ids {
        w.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": id, "ragdoll": true, "impulse": [0, 0, 15] })));
    }
    settings(args, &mut w);
    let parts: Vec<Vec<tp_physics::ObjectId>> = ids.iter().map(|id| w.model_actors.list.iter().find(|a| a.id == *id).unwrap().parts.clone()).collect();
    let (mut rest, mut asleep) = (vec![None; n], vec![None; n]);
    let (mut worst, mut per_second) = (0.0f64, Vec::new());
    let mut ms = Vec::new();
    let steps = (seconds * 60.0) as usize;
    let (tamed0, opened0) = (w.physics.stats.too_fast, w.physics.stats.half_turns_opened);
    let watch = crate::has_flag(args, "kicks");
    let mut lines = flag_value(args, "lines").and_then(|v| v.parse().ok()).unwrap_or(25usize);
    for s in 0..steps {
        let was = if watch && s > 180 { before(&w, &parts) } else { Vec::new() };
        let t = Instant::now();
        w.step(FIXED_DT);
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        if watch && s > 180 {
            kicks(args, &w, &was, s + 1, &mut lines);
        }
        // (their bodies are made in the first step)
        if s == 0 {
            extra(args, &mut w, &parts);
        }
        ms.push(dt);
        worst = worst.max(dt);
        for (k, list) in parts.iter().enumerate() {
            let states: Vec<_> = list.iter().filter_map(|&o| part_state(&w, o)).collect();
            if rest[k].is_none() && states.iter().all(|s| s.0 < 0.01) {
                rest[k] = Some((s + 1) as f64 / 60.0);
            }
            if asleep[k].is_none() && states.iter().all(|s| s.1) {
                asleep[k] = Some((s + 1) as f64 / 60.0);
            }
        }
        if (s + 1) % 60 == 0 {
            per_second.push(ms.iter().sum::<f64>() / ms.len() as f64);
            ms.clear();
            if crate::has_flag(args, "trace") {
                trace(&w, &parts, s + 1);
            }
        }
    }
    let trembling = parts.iter().flatten().filter_map(|&o| part_state(&w, o)).map(|s| s.0).fold(0.0f64, f64::max);
    // (the oracle's quantiles: over the actors that came to it, `v[floor(f (n - 1))]`)
    let fmt = |v: &[Option<f64>]| {
        let mut x: Vec<f64> = v.iter().flatten().copied().collect();
        x.sort_by(|a, b| a.total_cmp(b));
        let q = |f: f64| x.get((f * (x.len().max(1) - 1) as f64).floor() as usize).copied().unwrap_or(f64::NAN);
        format!("{}/{} (p50 {:.2} s, max {:.2} s)", x.len(), v.len(), q(0.5), q(1.0))
    };
    // (a part whose centre of matter is under the floor's top: through it)
    let under = parts
        .iter()
        .flatten()
        .filter(|&&o| {
            let x = &w.objects[o];
            let d = x.volume.dims;
            (x.position + x.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005)).y < -0.02
        })
        .count();
    println!("limp plate: {n} humanoids, {seconds} s");
    println!("  ms a step, second by second: {}", per_second.iter().map(|m| format!("{m:.2}")).collect::<Vec<_>>().join(" "));
    println!("  worst step {worst:.1} ms; bodies {}, joints {}", w.physics.bodies.len(), w.physics.impulse_joints.len());
    println!("  at rest (parts < 1 cm/s): {}", fmt(&rest));
    println!("  asleep: {}", fmt(&asleep));
    println!("  largest part speed at the end: {trembling:.4} m/s; parts under the floor: {under}");
    println!("  tamed (too fast): {}, half turns opened: {}", w.physics.stats.too_fast - tamed0, w.physics.stats.half_turns_opened - opened0);
    // (`--detail`: the parts still awake, their speed, spin and height)
    if crate::has_flag(args, "detail") {
        for (k, list) in parts.iter().enumerate() {
            for &o in list {
                let Some((s, false, p)) = part_state(&w, o) else { continue };
                let x = &w.objects[o];
                let (a, still) = x.body.and_then(|h| w.physics.bodies.get(h)).map_or((0.0, 0.0), |b| (b.angvel().length() as f64, b.activation().time_since_can_sleep));
                println!("    awake {} {}: {s:.3} m/s, {a:.2} rad/s, y {:.3}, {still:.2} s at rest for Rapier (0.5 to sleep)", ids[k], x.name, p.y);
            }
        }
    }
    ExitCode::SUCCESS
}

fn ground(args: &[String]) -> ExitCode {
    let scene = flag_value(args, "scene").unwrap_or("demo-load");
    let actor = flag_value(args, "actor").unwrap_or("runner-woman");
    let seconds: f64 = flag_value(args, "seconds").and_then(|v| v.parse().ok()).unwrap_or(20.0);
    let at: Vec<f64> = flag_value(args, "at").unwrap_or("-116.68,4.30,15").split(',').filter_map(|v| v.parse().ok()).collect();
    let dir = PathBuf::from(flag_value(args, "scenes").unwrap_or(DEMO_SCENES));
    let Ok(mut loaded) = load_scene(scene, &FsAssetSource::new(&dir)) else {
        eprintln!("{scene} not found in {}", dir.display());
        return ExitCode::FAILURE;
    };
    let d = &mut loaded.description;
    // (the actor alone on the relief: no other object, no scatter, no water, no game)
    let Some(mut spec) = d.actors.iter().flatten().find(|a| a["id"] == actor).cloned() else {
        eprintln!("actor {actor} not in {scene}");
        return ExitCode::FAILURE;
    };
    spec["position"] = json!(at);
    d.actors = Some(vec![spec]);
    d.objects.retain(|o| o.actor.as_deref() == Some(actor));
    if let Some(t) = d.terrain.as_mut() {
        t.scatter = Some(Vec::new());
        t.clearings = Some(Vec::new());
    }
    d.water = None;
    let t0 = Instant::now();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let at = DVec3::new(at[0], at[1], at[2]);
    w.focus = at;
    // (its columns loaded first, as the oracle's `stream([at], { all: true })`)
    while w.terrain.preload_around(at, 0, 512) > 0 {}
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    let parts = w.model_actors.list.iter().find(|a| a.id == actor).unwrap().parts.clone();
    w.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": actor, "ragdoll": true, "impulse": [0, 0, 15] })));
    println!("limp on the ground: {actor} of {scene} at {at:?}, ready in {:.1} s; {} parts, {} columns", t0.elapsed().as_secs_f64(), parts.len(), w.terrain.columns.len());
    let mut last: Vec<DVec3> = parts.iter().map(|&o| w.objects[o].position).collect();
    let (mut ms, mut asleep_at) = (Vec::new(), None);
    settings(args, &mut w);
    let grouped = vec![parts.clone()];
    for s in 0..(seconds * 60.0) as usize {
        let t = Instant::now();
        w.step(FIXED_DT);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        if s == 0 {
            extra(args, &mut w, &grouped);
        }
        if (s + 1) % 60 == 0 {
            let states: Vec<_> = parts.iter().map(|&o| part_state(&w, o)).collect();
            let awake = states.iter().flatten().filter(|s| !s.1).count();
            let fastest = states.iter().flatten().filter(|s| !s.1).map(|s| s.0).fold(0.0f64, f64::max);
            let moved = parts.iter().zip(&last).map(|(&o, a)| (w.objects[o].position - *a).length()).fold(0.0f64, f64::max);
            last = parts.iter().map(|&o| w.objects[o].position).collect();
            if awake == 0 {
                asleep_at.get_or_insert((s + 1) as f64 / 60.0);
            } else {
                asleep_at = None;
            }
            println!(
                "  {:>4.0} s: {:.2} ms a step, {awake}/{} parts awake, fastest {fastest:.3} m/s, moved {:.1} mm",
                (s + 1) as f64 / 60.0,
                ms.iter().sum::<f64>() / ms.len() as f64,
                parts.len(),
                moved * 1000.0
            );
            ms.clear();
        }
    }
    println!("  asleep from: {}", asleep_at.map_or("never".to_string(), |t| format!("{t:.0} s")));
    println!("  tamed (too fast): {}, half turns opened: {}", w.physics.stats.too_fast, w.physics.stats.half_turns_opened);
    ExitCode::SUCCESS
}
