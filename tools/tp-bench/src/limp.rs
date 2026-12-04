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
    let parts: Vec<Vec<tp_physics::ObjectId>> = ids.iter().map(|id| w.model_actors.list.iter().find(|a| a.id == *id).unwrap().parts.clone()).collect();
    let (mut rest, mut asleep) = (vec![None; n], vec![None; n]);
    let (mut worst, mut per_second) = (0.0f64, Vec::new());
    let mut ms = Vec::new();
    let steps = (seconds * 60.0) as usize;
    let (tamed0, opened0) = (w.physics.stats.too_fast, w.physics.stats.half_turns_opened);
    for s in 0..steps {
        let t = Instant::now();
        w.step(FIXED_DT);
        let dt = t.elapsed().as_secs_f64() * 1000.0;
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
                let a = x.body.and_then(|h| w.physics.bodies.get(h)).map_or(0.0, |b| b.angvel().length() as f64);
                println!("    awake {} {}: {s:.3} m/s, {a:.2} rad/s, y {:.3}", ids[k], x.name, p.y);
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
    for s in 0..(seconds * 60.0) as usize {
        let t = Instant::now();
        w.step(FIXED_DT);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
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
