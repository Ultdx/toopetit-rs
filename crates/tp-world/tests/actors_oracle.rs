//! The model actors (`model_actors.rs`, `actor_parts.rs`) against the oracle's (`tools/oracle/dump_actors.mjs`, test-models without
//! physics: paths and moves walked straight, `bodies` off): `actor/v1` over 360 steps (each actor's state and parts' poses), the instant
//! an actor goes limp (its parts, their velocities and masses, its joints), cells cut from its parts (the pieces, the limbs severed, the
//! joints after), and rays picking its parts.

use std::path::Path;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_world::model_actors::{ActorHit, HitKind, ModelActor};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, VoxelWorld};

fn scene() -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    Some(load_scene("test-models", &FsAssetSource::new(dir)).unwrap())
}
fn world(scene: &LoadedScene) -> VoxelWorld {
    let mut w = VoxelWorld::from_loaded_scene(scene);
    w.model_actors.bodies = false;
    w
}
fn golden(name: &str) -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/actors").join(name);
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// The largest difference seen of each kind, and the first beyond its bound.
#[derive(Default)]
struct Worst {
    kinds: Vec<(String, f64)>,
    first: Option<String>,
}
impl Worst {
    fn num(&mut self, kind: &str, port: f64, oracle: &Value, at: &str) {
        let o = oracle.as_f64().unwrap_or(f64::NAN);
        let d = if port.is_nan() && o.is_nan() { 0.0 } else { (port - o).abs() };
        let d = if d.is_nan() { f64::INFINITY } else { d };
        match self.kinds.iter_mut().find(|k| k.0 == kind) {
            Some(k) => k.1 = k.1.max(d),
            None => self.kinds.push((kind.to_string(), d)),
        }
        if d > 1e-12 && self.first.is_none() {
            self.first = Some(format!("{at} {kind}: port {port} oracle {o}"));
        }
    }
    fn nums(&mut self, kind: &str, port: &[f64], oracle: &Value, at: &str) {
        let o = oracle.as_array().cloned().unwrap_or_default();
        if o.len() != port.len() {
            self.fail(format!("{at} {kind}: {} numbers, the oracle's {}", port.len(), o.len()));
            return;
        }
        for (k, x) in port.iter().enumerate() {
            self.num(kind, *x, &o[k], &format!("{at}[{k}]"));
        }
    }
    fn same<T: PartialEq + std::fmt::Debug>(&mut self, kind: &str, port: T, oracle: T, at: &str) {
        if port != oracle {
            self.fail(format!("{at} {kind}: port {port:?} oracle {oracle:?}"));
        }
    }
    fn fail(&mut self, s: String) {
        if self.first.is_none() {
            self.first = Some(s);
        }
    }
    fn report(&self, what: &str) {
        eprintln!("{what}: {}", self.kinds.iter().map(|(k, d)| format!("{k} {d:e}")).collect::<Vec<_>>().join(", "));
        assert!(self.first.is_none(), "{what}: {}", self.first.as_deref().unwrap_or_default());
    }
}
fn opt(x: f64) -> Value {
    if x.is_nan() { Value::Null } else { Value::from(x) }
}
fn poses_of(a: &ModelActor) -> Vec<f64> {
    a.poses.iter().flat_map(|(p, q)| p.iter().chain(q.iter()).copied().collect::<Vec<_>>()).collect()
}

fn actor_state(wst: &mut Worst, a: &ModelActor, g: &Value, at: &str) {
    wst.nums("root", &a.p, &g["p"], at);
    wst.num("yaw", a.yaw, &g["yaw"], at);
    wst.same("clip", a.clip as u64, g["clip"].as_u64().unwrap(), at);
    wst.num("time", a.time, &g["time"], at);
    wst.num("speed", a.speed, &g["speed"], at);
    wst.same("from", a.from as i64, g["from"].as_i64().unwrap(), at);
    wst.num("fromTime", a.from_time, &g["fromTime"], at);
    wst.num("fade", a.fade, &g["fade"], at);
    wst.num("fadeLeft", a.fade_left, &g["fadeLeft"], at);
    wst.same("then", a.then as i64, g["then"].as_i64().unwrap(), at);
    wst.num("thenFade", a.then_fade, &g["thenFade"], at);
    wst.num("face", a.face, &opt(g["face"].as_f64().unwrap_or(f64::NAN)), at);
    wst.num("heading", a.heading, &opt(g["heading"].as_f64().unwrap_or(f64::NAN)), at);
    match (a.mv, g["move"].as_array()) {
        (Some(m), Some(_)) => wst.nums("move", &m, &g["move"], at),
        (None, None) => {}
        (m, _) => wst.fail(format!("{at} move: port {m:?} oracle {}", g["move"])),
    }
    wst.num("movePace", a.move_pace, &g["movePace"], at);
    wst.same("leg", a.leg as u64, g["leg"].as_u64().unwrap(), at);
    match (a.aim, g["aim"].as_array()) {
        (Some(m), Some(_)) => wst.nums("aim", &m, &g["aim"], at),
        (None, None) => {}
        (m, _) => wst.fail(format!("{at} aim: port {m:?} oracle {}", g["aim"])),
    }
    wst.same("ragdoll", a.ragdoll, g["ragdoll"].as_bool().unwrap(), at);
    let flat: Vec<Value> = g["poses"].as_array().unwrap().iter().flat_map(|x| x.as_array().unwrap().clone()).collect();
    wst.nums("poses", &poses_of(a), &Value::from(flat), at);
}

#[test]
fn actor_commands_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = golden("commands.json");
    let far = &g["far"];
    let (far_from, far_to) = (far[0].as_u64().unwrap(), far[1].as_u64().unwrap());
    let far_at = glam::DVec3::new(far[2][0].as_f64().unwrap(), far[2][1].as_f64().unwrap(), far[2][2].as_f64().unwrap());
    let near_at = w.focus;
    let commands = g["commands"].as_array().unwrap();
    let frames = g["frames"].as_array().unwrap();
    let mut wst = Worst::default();
    let (mut ci, mut fi) = (0, 0);
    for i in 1..=360u64 {
        if i == far_from {
            w.focus = far_at;
        }
        if i == far_to {
            w.focus = near_at;
        }
        w.step(FIXED_DT);
        while ci < commands.len() && commands[ci]["after"].as_u64() == Some(i) {
            w.apply_command(Command::ModelActor(commands[ci]["command"].clone()));
            ci += 1;
        }
        if fi < frames.len() && frames[fi]["step"].as_u64() == Some(i) {
            for ga in frames[fi]["actors"].as_array().unwrap() {
                let a = w.model_actors.list.iter().find(|a| a.id == ga["id"].as_str().unwrap()).unwrap();
                actor_state(&mut wst, a, ga, &format!("step {i} {}", a.id));
            }
            fi += 1;
        }
    }
    assert_eq!(fi, frames.len());
    wst.report("actor/v1 over 360 steps");
}

/// A part's and a joint's state against the oracle's at a moment.
fn limp_state(wst: &mut Worst, w: &VoxelWorld, a: &ModelActor, g: &Value, at: &str, settled: &[bool]) {
    limp_state_named(wst, w, a, g, at, settled, &Default::default());
}
/// The same, the oracle's pieces known by the port's names (`renamed`: oracle id → port name).
fn limp_state_named(
    wst: &mut Worst,
    w: &VoxelWorld,
    a: &ModelActor,
    g: &Value,
    at: &str,
    settled: &[bool],
    renamed: &std::collections::HashMap<String, String>,
) {
    let oracle_name = |v: &Value| {
        let n = v.as_str().unwrap().to_string();
        renamed.get(&n).cloned().unwrap_or(n)
    };
    actor_state(wst, a, &g["actor"], at);
    let limp: Vec<u64> = (0..a.parts.len()).filter(|&k| a.limp[k]).map(|k| k as u64).collect();
    let cut: Vec<u64> = (0..a.parts.len()).filter(|&k| a.cut[k]).map(|k| k as u64).collect();
    wst.same("limp", limp, g["limp"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>(), at);
    wst.same("cut", cut, g["cut"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>(), at);
    let sev: Vec<(u64, String, Vec<String>, bool)> = a.severed.iter().map(|e| (e.tick, e.part.clone(), e.parts.clone(), e.whole)).collect();
    let gsev: Vec<(u64, String, Vec<String>, bool)> = g["severed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["tick"].as_u64().unwrap(),
                e["part"].as_str().unwrap().to_string(),
                e["parts"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect(),
                e["whole"].as_bool().unwrap(),
            )
        })
        .collect();
    wst.same("severed", sev, gsev, at);
    wst.same("follow", a.follow as i64, g["follow"].as_i64().unwrap(), at);
    wst.same("aligned", a.aligned, g["aligned"].as_bool().unwrap(), at);
    match (a.upright, g["upright"].is_null()) {
        (None, true) => {}
        (Some(u), false) => {
            wst.same("upright part", u.part as u64, g["upright"]["part"].as_u64().unwrap(), at);
            wst.num("upright", u.stiffness, &g["upright"]["stiffness"], at);
            wst.num("upright", u.damping, &g["upright"]["damping"], at);
        }
        (u, _) => wst.fail(format!("{at} upright: port {u:?} oracle {}", g["upright"])),
    }
    let name = |o| w.objects.get(o).map_or_else(String::new, |x| x.name.clone());
    for (k, gp) in g["parts"].as_array().unwrap().iter().enumerate() {
        let o = &w.objects[a.parts[k]];
        let at = format!("{at} part {}", gp["id"].as_str().unwrap());
        wst.same("id", o.name.as_str(), gp["id"].as_str().unwrap(), &at);
        wst.same("mode", if o.mode == Mode::Rigid { "RIGID" } else { "KINEMATIC" }, gp["mode"].as_str().unwrap(), &at);
        wst.same("carried", !a.limp[k], gp["carried"].as_bool().unwrap(), &at);
        wst.same("drive", a.drives[k].is_some(), gp["drive"].as_bool().unwrap(), &at);
        if !settled[k] {
            wst.nums("part pose", &[o.position.x, o.position.y, o.position.z], &gp["p"], &at);
            wst.nums("part pose", &[o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w], &gp["q"], &at);
            wst.nums("velocity", &o.velocity.to_array(), &gp["v"], &at);
            wst.nums("spin", &o.angular_velocity.to_array(), &gp["w"], &at);
        }
        let m = gp["mass"].as_f64().unwrap();
        wst.num("mass (relative)", (o.mass - m) / m + 1.0, &Value::from(1.0), &at);
        let mut glued: Vec<String> = w.physics.filter_meta.get(&a.parts[k]).map_or_else(Vec::new, |f| f.actor_glued.iter().map(|&x| name(x)).collect());
        glued.sort();
        wst.same("glued", glued, gp["glued"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), &at);
        wst.same("apart", w.physics.filter_meta.get(&a.parts[k]).is_some_and(|f| f.actor_apart), gp["apart"].as_bool().unwrap(), &at);
    }
    let prefix = format!("{}:", a.id);
    let joints: Vec<_> = w.model_actors.joints.iter().filter(|j| j.id.starts_with(&prefix)).collect();
    let gj = g["joints"].as_array().unwrap();
    wst.same("joints", joints.iter().map(|j| j.id.clone()).collect::<Vec<_>>(), gj.iter().map(|j| j["id"].as_str().unwrap().to_string()).collect::<Vec<_>>(), at);
    for (j, gj) in joints.iter().zip(gj) {
        let at = format!("{at} joint {}", j.id);
        wst.same("a", name(j.a), oracle_name(&gj["a"]), &at);
        wst.same("b", name(j.b), oracle_name(&gj["b"]), &at);
        wst.nums("pivot", &j.pivot, &gj["pivot"], &at);
        match (&j.stops, gj["stops"].as_array()) {
            (Some(s), Some(_)) => wst.nums("stops", s, &gj["stops"], &at),
            (None, None) => {}
            (s, _) => wst.fail(format!("{at} stops: port {s:?} oracle {}", gj["stops"])),
        }
        match (j.tone_spec, gj["tone"].is_null()) {
            (Some(t), false) => wst.nums("tone", &t, &Value::from(vec![gj["tone"]["stiffness"].clone(), gj["tone"]["damping"].clone()]), &at),
            (None, true) => {}
            (t, _) => wst.fail(format!("{at} tone: port {t:?} oracle {}", gj["tone"])),
        }
        wst.same("zero", j.aligned, gj["zero"].as_str() == Some("aligned"), &at);
        match (j.hinge, gj["hinge"].as_array()) {
            (Some(h), Some(_)) => wst.nums("hinge", &h, &gj["hinge"], &at),
            (None, None) => {}
            (h, _) => wst.fail(format!("{at} hinge: port {h:?} oracle {}", gj["hinge"])),
        }
        let rest = |p: &([f64; 3], [f64; 4])| p.0.iter().chain(p.1.iter()).copied().collect::<Vec<f64>>();
        wst.nums("rest", &rest(&j.rest_a), &gj["restA"], &at);
        wst.nums("rest", &rest(&j.rest_b), &gj["restB"], &at);
        let gt = &gj["toneNow"];
        let gtone = (!gt.is_null()).then(|| [gt.get("stiffness").and_then(Value::as_f64), gt.get("damping").and_then(Value::as_f64)]);
        wst.same("toneNow", j.tone, gtone, &at);
        match (j.aim, gj["aim"].as_array()) {
            (Some(q), Some(_)) => wst.nums("aim", &q, &gj["aim"], &at),
            (None, None) => {}
            (q, _) => wst.fail(format!("{at} aim: port {q:?} oracle {}", gj["aim"])),
        }
        wst.same("toneRevision", j.tone_revision, gj["toneRevision"].as_u64(), &at);
    }
}

fn spec_edit(scene: &mut LoadedScene, spec: &Value) {
    for a in scene.description.actors.iter_mut().flatten() {
        if a["id"] == "immobile" {
            a["ragdoll"] = spec.clone();
        }
    }
}

#[test]
fn an_actor_goes_limp_as_the_oracles() {
    let Some(base) = scene() else { return };
    let g = golden("limp.json");
    let mut wst = Worst::default();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut s = base.clone();
        if !case["spec"].is_null() {
            spec_edit(&mut s, &case["spec"]);
        }
        let mut w = world(&s);
        for _ in 0..case["steps"].as_u64().unwrap() {
            w.step(FIXED_DT);
        }
        // (the model's joints in its parts' cells: once)
        let a0 = &w.model_actors.list[0];
        let m = &case["model"];
        wst.nums("heads", &a0.joints.heads, &m["heads"], &format!("{name} model"));
        wst.nums("pivots", &a0.joints.pivots, &m["pivots"], &format!("{name} model"));
        wst.same("reach", a0.joints.reach.iter().map(|&r| r as i64).collect::<Vec<_>>(), m["reach"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect::<Vec<_>>(), &format!("{name} model"));
        // (a limp part moves under the port's physics once a step has run, the oracle's never: its pose compared at the step it goes limp)
        let mut settled: std::collections::HashMap<String, Vec<bool>> = Default::default();
        for (mi, moment) in case["moments"].as_array().unwrap().iter().enumerate() {
            let after = &moment["after"];
            if let Some(n) = after.get("steps").and_then(Value::as_u64) {
                for _ in 0..n {
                    w.step(FIXED_DT);
                }
                for (id, s) in settled.iter_mut() {
                    let a = w.model_actors.list.iter().find(|a| &a.id == id).unwrap();
                    for (k, x) in s.iter_mut().enumerate() {
                        *x |= a.limp[k];
                    }
                }
            } else {
                for c in after.as_array().unwrap() {
                    let mut c = c.clone();
                    c["type"] = Value::from("actor/v1");
                    w.apply_command(Command::ModelActor(c));
                }
            }
            for ga in moment["actors"].as_array().unwrap() {
                let id = ga["actor"]["id"].as_str().unwrap();
                let a = w.model_actors.list.iter().find(|a| a.id == id).unwrap();
                let s = settled.entry(id.to_string()).or_insert_with(|| vec![false; a.parts.len()]).clone();
                limp_state(&mut wst, &w, a, ga, &format!("{name} moment {mi}"), &s);
            }
        }
    }
    wst.report("limp moments");
}

#[test]
fn an_actors_cut_parts_as_the_oracles() {
    let Some(s) = scene() else { return };
    let g = golden("cuts.json");
    let mut wst = Worst::default();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut w = world(&s);
        for _ in 0..case["steps"].as_u64().unwrap() {
            w.step(FIXED_DT);
        }
        for c in case["before"].as_array().into_iter().flatten() {
            let mut c = c.clone();
            c["type"] = Value::from("actor/v1");
            w.apply_command(Command::ModelActor(c));
        }
        let ai = w.model_actors.index_of(case["actor"].as_str().unwrap()).unwrap();
        let before: std::collections::HashSet<_> = w.objects.keys().collect();
        for r in case["removed"].as_array().unwrap() {
            let part = r["part"].as_str().unwrap();
            let k = w.model_actors.list[ai].parts.iter().position(|&o| w.objects[o].name == part).unwrap();
            let oid = w.model_actors.list[ai].parts[k];
            let b: Vec<i32> = r["box"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
            let d = w.objects[oid].volume.dims;
            let mut cells = Vec::new();
            for z in b[2].max(0)..b[5].min(d.z) {
                for y in b[1].max(0)..b[4].min(d.y) {
                    for x in b[0].max(0)..b[3].min(d.x) {
                        cells.push(IVec3::new(x, y, z));
                    }
                }
            }
            let n = w.take_cells(oid, &cells);
            wst.same("cells taken", n as u64, r["cells"].as_u64().unwrap(), &format!("{name} {part}"));
        }
        w.split_actor_parts();
        let split = &case["split"];
        let a = &w.model_actors.list[ai];
        for (k, gp) in split["parts"].as_array().unwrap().iter().enumerate() {
            let o = &w.objects[a.parts[k]];
            let at = format!("{name} split {}", o.name);
            wst.same("count", o.volume.solid_count, gp["count"].as_u64().unwrap(), &at);
            wst.same("hash", cells_hash(&o.volume), gp["hash"].as_str().unwrap().to_string(), &at);
        }
        let made: Vec<_> = w.objects.iter().filter(|(id, _)| !before.contains(id)).map(|(_, o)| o).collect();
        let gm = split["made"].as_array().unwrap();
        wst.same("pieces", made.len(), gm.len(), &format!("{name} split"));
        let mut renamed = std::collections::HashMap::new();
        for gp in gm {
            let at = format!("{name} piece {}", gp["id"].as_str().unwrap());
            let Some(o) = made.iter().find(|o| cells_hash(&o.volume) == gp["hash"].as_str().unwrap()) else {
                wst.fail(format!("{at}: no piece of these cells ({} of them)", gp["count"]));
                continue;
            };
            let piece = w.model_actors.pieces.iter().find(|p| p.object == o.id).unwrap();
            renamed.insert(gp["id"].as_str().unwrap().to_string(), o.name.clone());
            wst.same("parent", w.objects[piece.parent].name.clone(), gp["parentId"].as_str().unwrap().to_string(), &at);
            wst.nums("cutAt", &piece.cut_at.map(|x| x as f64), &gp["cutAt"], &at);
            wst.nums("piece pose", &o.position.to_array(), &gp["p"], &at);
            wst.nums("piece pose", &[o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w], &gp["q"], &at);
            wst.nums("piece velocity", &o.velocity.to_array(), &gp["v"], &at);
            wst.nums("piece spin", &o.angular_velocity.to_array(), &gp["w"], &at);
            wst.nums("piece dims", &[o.volume.dims.x as f64, o.volume.dims.y as f64, o.volume.dims.z as f64], &gp["dims"], &at);
            let m = gp["mass"].as_f64().unwrap();
            wst.num("mass (relative)", (o.mass - m) / m + 1.0, &Value::from(1.0), &at);
        }
        w.step(FIXED_DT);
        let a = &w.model_actors.list[ai];
        let after = &case["after"];
        // (the limp parts move under the port's physics in that step: their poses not compared)
        let settled: Vec<bool> = a.limp.clone();
        let mut after_only = after.clone();
        after_only["actor"] = after["actor"].clone();
        limp_state_named(&mut wst, &w, a, &after_only, &format!("{name} after"), &settled, &renamed);
    }
    wst.report("cut parts");
}

/// FNV-1a 64 of a volume's cells sorted by z, then y, then x (x, y, z, matter each as little-endian `i32`).
fn cells_hash(v: &tp_voxel::SparseVolume) -> String {
    let mut cells = Vec::new();
    v.each(|x, y, z, m| cells.push([x, y, z, m as i32]));
    cells.sort_by_key(|c| (c[2], c[1], c[0]));
    let mut h: u64 = 0xcbf29ce484222325;
    for c in cells {
        for x in c {
            for b in x.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    format!("{h:x}")
}

#[test]
fn rays_pick_an_actors_parts_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = golden("picks.json");
    for _ in 0..g["steps"].as_u64().unwrap() {
        w.step(FIXED_DT);
    }
    let mut wst = Worst::default();
    for (i, r) in g["rays"].as_array().unwrap().iter().enumerate() {
        let v = |x: &Value| [x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap()];
        let hit = w.model_actors.pick(&w.objects, v(&r["ro"]), v(&r["rd"]), 30.0);
        let at = format!("ray {i}");
        match (hit, r["hit"].is_null()) {
            (None, true) => {}
            (Some(h), false) => {
                let gh = &r["hit"];
                wst.same("part", w.objects[h.object].name.clone(), gh["object"].as_str().unwrap().to_string(), &at);
                wst.num("t", h.t, &gh["t"], &at);
                wst.nums("point", &h.point, &gh["point"], &at);
                wst.nums("local", &h.local, &gh["local"], &at);
                wst.nums("voxel", &h.voxel.map(|x| x as f64), &gh["voxel"], &at);
                wst.same("material", h.material as u64, gh["material"].as_u64().unwrap(), &at);
            }
            (h, _) => wst.fail(format!("{at}: port {:?} oracle {}", h.map(|h| h.object), r["hit"])),
        }
    }
    wst.report("picks");
}

/// Mixamo's Erika in the oracle's test-mixamo (22 parts, her bones namespaced: the aim's default bones by their bare names), on this
/// computer only (`tests/data/local/actors-erika.json`, git-ignored as her files): clips faded, a clip played once, an aim, a heading, a
/// forearm severed, a ragdoll; skipped without her.
#[test]
fn erikas_actors_as_the_oracles() {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/local/actors-erika.json");
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !local.is_file() || !dir.join("models/local/erika-archer.fbx").is_file() {
        eprintln!("Erika (Mixamo, local only) not found: skipped");
        return;
    }
    let g: Value = serde_json::from_str(&std::fs::read_to_string(local).unwrap()).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-mixamo", &FsAssetSource::new(dir)).unwrap());
    w.model_actors.bodies = false;
    let mut wst = Worst::default();
    let (mut fi, mut li) = (0, 0);
    let (frames, limp) = (g["frames"].as_array().unwrap(), g["limp"].as_array().unwrap());
    for i in 1..=120u64 {
        w.step(FIXED_DT);
        for c in g["schedule"][i.to_string()].as_array().into_iter().flatten() {
            let mut c = c.clone();
            c["type"] = Value::from("actor/v1");
            w.apply_command(Command::ModelActor(c.clone()));
            if c.get("sever").is_some() || c.get("ragdoll").is_some() {
                let a = w.model_actors.list.iter().find(|a| a.id == c["id"].as_str().unwrap()).unwrap();
                limp_state(&mut wst, &w, a, &limp[li]["state"], &format!("erika step {i} {}", a.id), &vec![false; a.parts.len()]);
                li += 1;
            }
        }
        if fi < frames.len() && frames[fi]["step"].as_u64() == Some(i) {
            for ga in frames[fi]["actors"].as_array().unwrap() {
                let a = w.model_actors.list.iter().find(|a| a.id == ga["id"].as_str().unwrap()).unwrap();
                // (a limp actor's parts move under the port's physics: its root and clip compared, its poses as last computed)
                actor_state(&mut wst, a, ga, &format!("erika step {i} {}", a.id));
            }
            fi += 1;
        }
    }
    assert_eq!((fi, li), (frames.len(), limp.len()));
    wst.report("Erika's actors");
}

fn check_hits(wst: &mut Worst, port: &[ActorHit], oracle: &Value, at: &str) {
    let g = oracle.as_array().unwrap();
    wst.same("hits len", port.len(), g.len(), at);
    for (i, (h, gh)) in port.iter().zip(g).enumerate() {
        let a = format!("{at} hit[{i}]");
        wst.same("tick", h.tick, gh["tick"].as_u64().unwrap(), &a);
        wst.same("actor", h.actor.as_str(), gh["actor"].as_str().unwrap(), &a);
        wst.same("part", h.part.as_str(), gh["part"].as_str().unwrap(), &a);
        let kind = match h.kind {
            HitKind::Dig => "dig",
            HitKind::Shoot => "shoot",
            HitKind::Explode => "explode",
            HitKind::Push => "push",
        };
        wst.same("kind", kind, gh["kind"].as_str().unwrap(), &a);
        wst.nums("point", &h.point, &gh["point"], &a);
        wst.nums("local", &h.local, &gh["local"], &a);
        wst.same("cells", h.cells, gh["cells"].as_u64().unwrap(), &a);
    }
}

fn v3(x: &Value) -> DVec3 {
    DVec3::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap())
}

fn find_part_oid(w: &VoxelWorld, name: &str) -> tp_physics::ObjectId {
    w.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id).unwrap_or_else(|| panic!("missing part {name}"))
}

#[test]
fn actor_spawn_and_remove_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("runtime.json")["spawnRemove"];
    let mut wst = Worst::default();
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    for (i, b) in g["bad"].as_array().unwrap().iter().enumerate() {
        let mut cmd = b["command"].clone();
        // JSON serialized NaN as null in the golden; both are non-finite and must be refused.
        let r = w.apply_command(Command::ModelActor(cmd.take()));
        wst.same("bad refused", matches!(r, CommandOutcome::Refused(_)), !b["ok"].as_bool().unwrap(), &format!("bad[{i}]"));
    }
    // Duplicate id returns 0 (Ok, no new actor).
    let before_n = w.model_actors.list.len();
    let dup = w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-spawn/v1", "id": "walker", "model": "human", "position": [0, 0, 0] })));
    assert!(matches!(dup, CommandOutcome::Ok));
    wst.same("dup count", w.model_actors.list.len(), before_n, "dup");
    assert!(w.model_actors.take_changes(false).spawned.is_empty());

    // Spawn guest
    let r1 = w.apply_command(Command::ModelActor(g["spec1"].clone()));
    assert!(matches!(r1, CommandOutcome::Ok), "{r1:?}");
    let gi = &g["guestInit"];
    let guest = w.model_actors.list.iter().find(|a| a.id == "guest").unwrap();
    actor_state(&mut wst, guest, &gi["actor"], "guest init");
    let gcap = &gi["capsule"];
    wst.nums("guest capsule", &guest.capsule.unwrap(), &serde_json::json!([gcap["height"], gcap["radius"]]), "guest init");
    for (k, gp) in gi["parts"].as_array().unwrap().iter().enumerate() {
        let o = &w.objects[guest.parts[k]];
        let at = format!("guest part {}", gp["id"].as_str().unwrap());
        wst.same("id", o.name.as_str(), gp["id"].as_str().unwrap(), &at);
        wst.nums("dims", &[o.volume.dims.x as f64, o.volume.dims.y as f64, o.volume.dims.z as f64], &gp["dims"], &at);
        wst.same("count", o.volume.solid_count, gp["count"].as_u64().unwrap(), &at);
        wst.same("hash", cells_hash(&o.volume), gp["hash"].as_str().unwrap().to_string(), &at);
        let m = gp["mass"].as_f64().unwrap();
        wst.num("mass (relative)", (o.mass - m) / m + 1.0, &Value::from(1.0), &at);
    }
    let ch1 = w.model_actors.take_changes(false);
    wst.same("changes1 spawned", ch1.spawned, gi["changes1"]["spawned"].as_array().cloned().unwrap(), "changes1");
    assert!(ch1.despawned.is_empty());
    let ch1_empty = w.model_actors.take_changes(false);
    assert!(ch1_empty.spawned.is_empty() && ch1_empty.despawned.is_empty());

    for _ in 0..15 {
        w.step(FIXED_DT);
    }
    let r2 = w.apply_command(Command::ModelActor(g["spec2"].clone()));
    assert!(matches!(r2, CommandOutcome::Ok), "{r2:?}");
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let br = &g["beforeRemove"];
    wst.same("tick", w.tick, br["tick"].as_u64().unwrap(), "beforeRemove");
    actor_state(&mut wst, w.model_actors.list.iter().find(|a| a.id == "guest").unwrap(), &br["guest"], "beforeRemove guest");
    actor_state(&mut wst, w.model_actors.list.iter().find(|a| a.id == "guest2").unwrap(), &br["guest2"], "beforeRemove guest2");
    wst.same("actorIds", w.model_actors.list.iter().map(|a| a.id.clone()).collect::<Vec<_>>(), br["actorIds"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), "beforeRemove");
    wst.same("objectCount", w.objects.len() as u64, br["objectCount"].as_u64().unwrap(), "beforeRemove");

    // Make guest limp (10 joints), then remove scene actor "immobile" and spawned actor "guest"
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "guest", "ragdoll": true })));
    let ar = &g["afterRemove"];
    wst.same("guest joints before", w.model_actors.joints.iter().filter(|j| j.id.starts_with("guest:")).count() as u64, ar["guestJointsBefore"].as_u64().unwrap(), "afterRemove");
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": "immobile" })));
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": "immobile" })));
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": "guest" })));
    let inc = w.model_actors.take_changes(false);
    let full = w.model_actors.take_changes(true);
    wst.same("inc spawned", inc.spawned, ar["changesInc"]["spawned"].as_array().cloned().unwrap(), "inc");
    wst.same("inc despawned", inc.despawned, ar["changesInc"]["despawned"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), "inc");
    wst.same("full spawned", full.spawned, ar["changesFull"]["spawned"].as_array().cloned().unwrap(), "full");
    wst.same("full despawned", full.despawned, ar["changesFull"]["despawned"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), "full");
    for _ in 0..5 {
        w.step(FIXED_DT);
    }
    wst.same("actorIds after", w.model_actors.list.iter().map(|a| a.id.clone()).collect::<Vec<_>>(), ar["actorIds"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), "afterRemove");
    wst.same("objectCount after", w.objects.len() as u64, ar["objectCount"].as_u64().unwrap(), "afterRemove");
    wst.same("jointCount after", w.model_actors.joints.len() as u64, ar["jointCount"].as_u64().unwrap(), "afterRemove");
    for ga in ar["actors"].as_array().unwrap() {
        let a = w.model_actors.list.iter().find(|a| a.id == ga["id"].as_str().unwrap()).unwrap();
        actor_state(&mut wst, a, ga, &format!("afterRemove {}", a.id));
    }
    wst.report("actor spawn/remove");
}

#[test]
fn actor_capsule_commands_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("runtime.json")["capsule"];
    let mut wst = Worst::default();
    for (i, st) in g["steps"].as_array().unwrap().iter().enumerate() {
        let at = format!("capsule[{i}]");
        let r = w.apply_command(Command::ModelActor(st["command"].clone()));
        wst.same("ok", matches!(r, CommandOutcome::Ok), st["ok"].as_bool().unwrap(), &at);
        let a = w.model_actors.list.iter().find(|a| a.id == "immobile").unwrap();
        match (a.capsule, st["capsule"].is_null()) {
            (None, true) => {}
            (Some(c), false) => wst.nums("capsule", &c, &serde_json::json!([st["capsule"]["height"], st["capsule"]["radius"]]), &at),
            (c, _) => wst.fail(format!("{at} capsule: port {c:?} oracle {}", st["capsule"])),
        }
        match (a.made.get("capsule"), st["madeCapsule"].is_null()) {
            (None, true) => {}
            (Some(mc), false) => {
                wst.num("madeCapsule.height", mc["height"].as_f64().unwrap(), &st["madeCapsule"]["height"], &at);
                wst.num("madeCapsule.radius", mc["radius"].as_f64().unwrap(), &st["madeCapsule"]["radius"], &at);
            }
            (mc, _) => wst.fail(format!("{at} madeCapsule: port {mc:?} oracle {}", st["madeCapsule"])),
        }
    }
    wst.report("actor capsule");
}

#[test]
fn actor_hits_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("runtime.json")["hits"];
    let mut wst = Worst::default();
    for _ in 0..20 {
        w.step(FIXED_DT);
    }
    let head = find_part_oid(&w, "immobile/head");
    let head_pt = v3(&g["headPt"]);
    w.apply_command(Command::Push { object: head, impulse: DVec3::new(1.0, 0.0, 0.0), point: Some(head_pt) });
    w.apply_command(Command::PushSilent { object: head, impulse: DVec3::new(1.0, 0.0, 0.0), point: Some(head_pt) });

    let fore = find_part_oid(&w, "immobile/foreArmL");
    let dig_cells = w.dig_part_at(fore, v3(&g["elbowPt"]), v3(&g["elbowLocal"]), 0.07, 3.0, None);
    wst.same("digCells", dig_cells, g["digCells"].as_u64().unwrap(), "hits dig");

    let sp = find_part_oid(&w, "walker/spine1");
    let shoot_rep = w.bullet_hit_at(v3(&g["spPt"]), DVec3::NEG_Z, 0.05, 3.4, 0.5, Some(sp), Some(v3(&g["spLocal"])), None);
    wst.same("shootCells", shoot_rep.cells_changed, g["shootCells"].as_u64().unwrap(), "hits shoot");

    let exp_rep = w.explode_at(v3(&g["hipsPt"]), 0.3, 300.0, false, 1, None);
    wst.same("explodeCells", exp_rep.object_cells_removed, g["explodeCells"].as_u64().unwrap(), "hits explode");

    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "immobile", "ragdoll": true })));
    w.apply_command(Command::Push { object: head, impulse: DVec3::new(2.0, 0.0, 0.0), point: Some(head_pt) });

    check_hits(&mut wst, &w.model_actors.actor_hits, &g["recorded"], "actorHits");
    check_hits(&mut wst, &w.model_actors.step_hits, &g["stepRecorded"], "stepHits");
    wst.same("dropped0", w.model_actors.hits_dropped, g["dropped0"].as_u64().unwrap(), "hits");

    // 256-cap & hitsDropped check
    let _ = w.take_actor_hits();
    w.model_actors.step_hits.clear();
    w.model_actors.hits_dropped = 0;
    for _ in 0..260 {
        w.apply_command(Command::Push { object: head, impulse: DVec3::new(0.1, 0.0, 0.0), point: Some(head_pt) });
    }
    wst.same("capLen", w.model_actors.actor_hits.len() as u64, g["capLen"].as_u64().unwrap(), "cap");
    wst.same("capStepLen", w.model_actors.step_hits.len() as u64, g["capStepLen"].as_u64().unwrap(), "cap");
    wst.same("capDropped", w.model_actors.hits_dropped, g["capDropped"].as_u64().unwrap(), "cap");
    wst.report("actor hits");
}

#[test]
fn actor_aimed_commands_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("runtime.json")["aimed"];
    let mut wst = Worst::default();
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "runner", "move": [1, 0], "pace": 3.0 })));
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "walker", "clip": "run" })));
    for i in 1..=25u64 {
        if i == 10 {
            w.focus = DVec3::new(100.0, 0.0, 100.0);
        }
        w.step(FIXED_DT);
    }
    // poseSeen probes (integer, fractional, while far, too-old)
    for (i, pr) in g["seenProbes"].as_array().unwrap().iter().enumerate() {
        let oid = find_part_oid(&w, pr["object"].as_str().unwrap());
        let tick = pr["tick"].as_f64().unwrap();
        let seen = w.pose_seen(oid, Some(tick));
        let at = format!("probe[{i}] {}@{tick}", pr["object"].as_str().unwrap());
        match (seen, pr["pose"].is_null()) {
            (None, true) => {}
            (Some((p, q)), false) => wst.nums("poseSeen", &[p[0], p[1], p[2], q[0], q[1], q[2], q[3]], &pr["pose"], &at),
            (s, _) => wst.fail(format!("{at}: port {s:?} oracle {}", pr["pose"])),
        }
    }

    let fore = find_part_oid(&w, "runner/foreArmL");
    let elbow_local = v3(&g["elbowLocal125"]);
    let elbow_world = v3(&g["elbowWorld125"]);
    let reached = w.reach_actor(fore, elbow_local.to_array(), 0.1, elbow_world.to_array(), Some(12.5));
    let greach = g["reach125"].as_array().unwrap();
    wst.same("reach125 len", reached.len(), greach.len(), "reach125");
    for (i, ((oid, l), gr)) in reached.iter().zip(greach).enumerate() {
        let at = format!("reach125[{i}]");
        wst.same("object", w.objects[*oid].name.as_str(), gr["object"].as_str().unwrap(), &at);
        wst.nums("local", l, &gr["local"], &at);
    }

    // Aimed dig at tick 12.5
    let _ = w.take_actor_hits();
    let dig_out = w.apply_command(Command::Aimed {
        tick: 12.5,
        object: Some(fore),
        local: Some(elbow_local),
        energy: Some(3.0),
        command: Box::new(Command::Dig { center: elbow_world, radius_m: 0.1, material: None }),
    });
    let CommandOutcome::Modify(dig_rep) = dig_out else { panic!("expected Modify: {dig_out:?}") };
    wst.same("aimed digCells", dig_rep.cells_changed, g["digCells"].as_u64().unwrap(), "aimed dig");
    check_hits(&mut wst, &w.take_actor_hits(), &g["digHits"], "aimed dig");
    for gp in g["digParts"].as_array().unwrap() {
        let oid = find_part_oid(&w, gp["id"].as_str().unwrap());
        let o = &w.objects[oid];
        let at = format!("aimed dig part {}", gp["id"].as_str().unwrap());
        wst.same("count", o.volume.solid_count, gp["count"].as_u64().unwrap(), &at);
        wst.same("hash", cells_hash(&o.volume), gp["hash"].as_str().unwrap().to_string(), &at);
    }

    // Aimed shoot at tick 15.25 on walker/head (while far!)
    let wk_head = find_part_oid(&w, "walker/head");
    let shoot_out = w.apply_command(Command::Aimed {
        tick: 15.25,
        object: Some(wk_head),
        local: Some(v3(&g["hLocal"])),
        energy: None,
        command: Box::new(Command::Bullet {
            point: v3(&g["hWorld"]),
            direction: DVec3::NEG_Z,
            radius_m: 0.06,
            energy: 3.4,
            impulse: 0.4,
            object: Some(wk_head),
        }),
    });
    let CommandOutcome::Modify(shoot_rep) = shoot_out else { panic!("expected Modify: {shoot_out:?}") };
    wst.same("aimed shootCells", shoot_rep.cells_changed, g["shootCells"].as_u64().unwrap(), "aimed shoot");
    check_hits(&mut wst, &w.take_actor_hits(), &g["shootHits"], "aimed shoot");
    let sp = &g["shootPart"];
    wst.same("shoot count", w.objects[wk_head].volume.solid_count, sp["count"].as_u64().unwrap(), "aimed shoot");
    wst.same("shoot hash", cells_hash(&w.objects[wk_head].volume), sp["hash"].as_str().unwrap().to_string(), "aimed shoot");

    // Aimed explode at tick 14.0 on runner's hips
    let exp_out = w.apply_command(Command::Aimed {
        tick: 14.0,
        object: None,
        local: None,
        energy: None,
        command: Box::new(Command::Explode {
            center: v3(&g["hipsWorld14"]),
            radius_m: 0.35,
            force: 300.0,
            ignite: false,
            seed: 1,
        }),
    });
    let CommandOutcome::Explode(exp_rep) = exp_out else { panic!("expected Explode: {exp_out:?}") };
    wst.same("aimed explodeCells", exp_rep.object_cells_removed, g["explodeCells"].as_u64().unwrap(), "aimed explode");
    check_hits(&mut wst, &w.take_actor_hits(), &g["explodeHits"], "aimed explode");
    for gp in g["explodeParts"].as_array().unwrap() {
        let oid = find_part_oid(&w, gp["id"].as_str().unwrap());
        let o = &w.objects[oid];
        let at = format!("aimed explode part {}", gp["id"].as_str().unwrap());
        wst.same("count", o.volume.solid_count, gp["count"].as_u64().unwrap(), &at);
        wst.same("hash", cells_hash(&o.volume), gp["hash"].as_str().unwrap().to_string(), &at);
    }

    // Past ring overflow + limp poseSeen === None
    for _ in 0..25 {
        w.step(FIXED_DT);
    }
    wst.same("oldPose", w.pose_seen(fore, Some(12.0)).is_none(), g["oldPose"].is_null(), "oldPose");
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "runner", "ragdoll": true })));
    wst.same("limpPose", w.pose_seen(fore, Some(45.0)).is_none(), g["limpPose"].is_null(), "limpPose");
    wst.report("aimed commands");
}

// ---- rules.json (`tools/oracle/dump_actor_rules.mjs`): the queries' animated parts, carried actors, the rules' hits

fn actors_filter(v: Option<&Value>) -> tp_world::ActorsFilter {
    match v {
        Some(Value::Bool(true)) => tp_world::ActorsFilter::All,
        Some(Value::Array(a)) => tp_world::ActorsFilter::Only(a.iter().map(|x| x.as_str().unwrap().to_string()).collect()),
        _ => tp_world::ActorsFilter::None,
    }
}
fn query_filter(v: &Value) -> tp_world::QueryFilter {
    let strings = |k: &str| v.get(k).and_then(Value::as_array).map_or(Vec::new(), |a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect());
    tp_world::QueryFilter {
        terrain: v.get("terrain").and_then(Value::as_bool),
        statics: v.get("statics").and_then(Value::as_bool),
        bodies: v.get("bodies").and_then(Value::as_bool),
        matters: strings("matters"),
        ignore: strings("ignore"),
        relief: v.get("relief").and_then(Value::as_bool).unwrap_or(false),
        actors: actors_filter(v.get("actors")),
        ignore_actors: actors_filter(v.get("ignoreActors")),
        ..Default::default()
    }
}

/// Rays toward the actors' parts (animated, and a limp actor's) with each filter of phase 38, and free boxes about them, against the
/// oracle's: a hit's numbers within 1e-9, its object, matter, actor, part the same, its point in the part within 1e-9.
#[test]
fn queries_meet_the_actors_parts_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("rules.json")["queries"];
    for _ in 0..g["steps"].as_u64().unwrap() {
        w.step(FIXED_DT);
    }
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "runner", "ragdoll": true })));
    let q = tp_world::WorldQueries::new(&w);
    let mut wst = Worst::default();
    let (mut met, mut parts) = (0, 0);
    for (i, e) in g["list"].as_array().unwrap().iter().enumerate() {
        let a = &e["args"];
        let at = format!("query {i} {} {}", e["kind"], a[a.as_array().unwrap().len() - 1]);
        match e["kind"].as_str().unwrap() {
            "ray" => {
                let r = q.ray(v3(&a[0]), v3(&a[1]), a[2].as_f64().unwrap(), &query_filter(&a[3]));
                match (r, &e["answer"]) {
                    (Ok(None), Value::Null) => {}
                    (Ok(Some(h)), o @ Value::Object(_)) => {
                        met += 1;
                        wst.num("t", h.t, &o["t"], &at);
                        wst.nums("point", &h.point.to_array(), &o["point"], &at);
                        wst.nums("normal", &h.normal.to_array(), &o["normal"], &at);
                        wst.same("object", h.object.as_deref(), o["object"].as_str(), &at);
                        wst.same("matter", h.matter as u64, o["matter"].as_u64().unwrap(), &at);
                        wst.same("actor", h.actor.as_deref(), o.get("actor").and_then(Value::as_str), &at);
                        wst.same("part", h.part.as_deref(), o.get("part").and_then(Value::as_str), &at);
                        match (h.local, o.get("local")) {
                            (Some(l), Some(gl)) => {
                                parts += 1;
                                wst.nums("local", &l.to_array(), gl, &at);
                            }
                            (None, None) => {}
                            (l, gl) => wst.fail(format!("{at} local: port {l:?} oracle {gl:?}")),
                        }
                    }
                    (r, o) => wst.fail(format!("{at}: port {r:?} oracle {o}")),
                }
            }
            "boxFree" => {
                let r = q.box_free(v3(&a[0]), v3(&a[1]), &query_filter(&a[2]));
                wst.same("free", r.ok(), e["answer"].as_bool(), &at);
            }
            k => panic!("{k}"),
        }
    }
    eprintln!("{met} rays met something, {parts} of them an actor's part");
    assert!(parts > 50);
    wst.report("queries with actors");
}

/// Actors carried by two players' walking characters (`player`): their roots on the characters' feet a step behind, turned to their
/// way or to a heading, let go, one gone limp (carried no more); who may bind an actor; an animated actor's `touching` (its legs when
/// its carrier is on the ground). The port's players are the physics' characters, `""` the first, then by their number.
#[test]
fn carried_actors_as_the_oracles() {
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("rules.json")["carried"];
    let mut feet = [[0.4f64, 0.0, -0.6], [-1.2, 0.0, 0.8]];
    for f in feet {
        let c = tp_physics::Character::spawn(&mut w.physics.bodies, &mut w.physics.colliders, &w.physics.origin, DVec3::from_array(f), 0.22, 1.7, 0.35, 1.1, false);
        w.physics.characters.push(c);
    }
    let answers = g["answers"].as_array().unwrap();
    let frames = g["frames"].as_array().unwrap();
    let (mut ai, mut fi) = (0, 0);
    let mut wst = Worst::default();
    for i in 1..=120u64 {
        // (the characters walk before the step, as the oracle's dump moves them)
        if i < 60 {
            feet[0][0] += 0.02;
            feet[0][2] += 0.01;
        } else {
            feet[0][0] -= 0.005;
            feet[0][2] += 0.03;
        }
        feet[1][0] += 0.03;
        feet[1][2] -= if i < 50 { 0.0 } else { 0.02 };
        for (k, c) in w.physics.characters.iter_mut().enumerate() {
            c.state.position = DVec3::from_array(feet[k]);
            c.state.grounded = k == 0 || i % 20 < 10;
        }
        w.step(FIXED_DT);
        while ai < answers.len() && answers[ai]["after"].as_u64() == Some(i) {
            let e = &answers[ai];
            w.model_actors.command_player = e.get("by").and_then(Value::as_str).map(str::to_string);
            let r = w.apply_command(Command::ModelActor(e["command"].clone()));
            w.model_actors.command_player = None;
            let at = format!("answer {ai} {}", e["command"]);
            wst.same("refused", matches!(r, CommandOutcome::Refused(_)), e.get("refused").is_some(), &at);
            if let Some(c) = e.get("carrier") {
                let id = e["command"]["id"].as_str().unwrap();
                let a = w.model_actors.list.iter().find(|a| a.id == id).unwrap();
                wst.same("carrier", a.carrier.as_deref(), c.as_str(), &at);
            }
            ai += 1;
        }
        if fi < frames.len() && frames[fi]["step"].as_u64() == Some(i) {
            for ga in frames[fi]["actors"].as_array().unwrap() {
                let id = ga["id"].as_str().unwrap();
                let at = format!("step {i} {id}");
                let a = w.model_actors.list.iter().find(|a| a.id == id).unwrap();
                wst.nums("root", &a.p, &ga["p"], &at);
                wst.num("yaw", a.yaw, &ga["yaw"], &at);
                wst.same("carrier", a.carrier.as_deref(), ga["carrier"].as_str(), &at);
                wst.same("ragdoll", a.ragdoll, ga["ragdoll"].as_bool().unwrap(), &at);
                // (a limp actor's parts touch by their bodies: the oracle's dump has none, the port's lie on the floor)
                if !a.ragdoll {
                    let t: Vec<String> = ga["touching"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
                    wst.same("touching", w.model_actors.touching(id, &w.objects, &w.physics), t, &at);
                }
            }
            fi += 1;
        }
    }
    assert_eq!((ai, fi), (answers.len(), frames.len()));
    wst.report("carried actors");
}

/// The rules' `ctx.hits()` at each step against the oracle's `RulesRunner`: the hits of the commands given between the steps (a push, a
/// push with `hit: false`, a shot, a blast, a limp actor pushed), read once at the next step; the rules' own push gone before they read.
#[test]
fn rules_read_the_hits_as_the_oracles() {
    use std::sync::{Arc, Mutex};
    struct Seen(Arc<Mutex<Vec<(u64, Vec<ActorHit>)>>>, Option<tp_physics::ObjectId>);
    impl tp_world::StepRules for Seen {
        fn on_step(&mut self, ctx: &mut tp_world::StepContext<'_>) {
            self.0.lock().unwrap().push((ctx.tick(), ctx.hits().to_vec()));
            if ctx.tick() == 25 {
                let head = self.1.unwrap();
                let o = &ctx.world().objects[head];
                let pt = o.position + o.rotation * (glam::DVec3::new(o.volume.dims.x as f64, o.volume.dims.y as f64, o.volume.dims.z as f64) * 0.005);
                ctx.command(Command::Push { object: head, impulse: DVec3::new(0.5, 0.0, 0.0), point: Some(pt) });
            }
        }
    }
    let Some(s) = scene() else { return };
    let mut w = world(&s);
    let g = &golden("rules.json")["hits"];
    let seen = Arc::new(Mutex::new(Vec::new()));
    let walker_head = find_part_oid(&w, "walker/head");
    w.set_rules(Box::new(Seen(Arc::clone(&seen), Some(walker_head))));
    let given = g["given"].as_array().unwrap();
    for i in 1..=40u64 {
        w.step(FIXED_DT);
        for e in given.iter().filter(|e| e["after"].as_u64() == Some(i)) {
            let object = find_part_oid(&w, e["object"].as_str().unwrap());
            let point = v3(&e["point"]);
            match e["kind"].as_str().unwrap() {
                "push" => {
                    w.apply_command(Command::Push { object, impulse: DVec3::new(1.0, 0.0, 0.0), point: Some(point) });
                    w.apply_command(Command::PushSilent { object, impulse: DVec3::new(1.0, 0.0, 0.0), point: Some(point) });
                }
                "shoot" => {
                    let r = w.bullet_hit_at(point, DVec3::NEG_Z, 0.05, 3.4, 0.5, Some(object), Some(v3(&e["local"])), None);
                    assert_eq!(r.cells_changed, e["cells"].as_u64().unwrap());
                }
                "explode" => {
                    w.explode_at(point, 0.3, 300.0, false, 1, None);
                }
                "limp push" => {
                    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "immobile", "ragdoll": true })));
                    w.apply_command(Command::Push { object, impulse: DVec3::new(2.0, 0.0, 0.0), point: Some(point) });
                }
                k => panic!("{k}"),
            }
        }
    }
    let mut wst = Worst::default();
    let port: Vec<(u64, Vec<ActorHit>)> = seen.lock().unwrap().iter().filter(|(t, h)| !h.is_empty() || *t == 26).cloned().collect();
    let oracle = g["seen"].as_array().unwrap();
    wst.same("steps with hits", port.iter().map(|x| x.0).collect::<Vec<_>>(), oracle.iter().map(|x| x["tick"].as_u64().unwrap()).collect::<Vec<_>>(), "rules");
    for ((t, h), o) in port.iter().zip(oracle) {
        check_hits(&mut wst, h, &o["hits"], &format!("rules at {t}"));
    }
    wst.report("rules' hits");
}

/// `vehicle/v1`'s `seat` against the oracle's (`Vehicles.seat`, `Actors.ride`, `seatAt`): a cart with three seats added to test-models,
/// seats taken, refused, exchanged and left by actors and by a player that is no actor; each answer (its seat, where it is, the exit the
/// queries find, the other of an exchange), the riders after, each actor's seat, root and heading at once and two steps later. The cart
/// held where it is put (its body fixed, its pose not read back from it), as the oracle's world without physics leaves it.
#[test]
fn seats_taken_and_left_as_the_oracles() {
    let Some(mut s) = scene() else { return };
    let g = &golden("rules.json")["seats"];
    s.description.objects.push(serde_json::from_value(g["cart"].clone()).unwrap());
    let mut w = world(&s);
    let cart = w.objects.iter().find(|(_, o)| o.name == "cart").map(|(id, _)| id).unwrap();
    // (its body fixed and its object no longer read back from it: its pose the one put, to the bit)
    let body = w.objects[cart].body.take().unwrap();
    w.physics.bodies[body].set_body_type(rapier3d::prelude::RigidBodyType::Fixed, true);
    assert_eq!(w.vehicles.len(), 1, "the cart is a vehicle");
    for _ in 0..10 {
        w.step(FIXED_DT);
    }
    let mut wst = Worst::default();
    let opt3 = |v: &Value| v.as_array().map(|_| v3(v));
    let same3 = |wst: &mut Worst, kind: &str, p: Option<DVec3>, o: &Value, at: &str| match (p, opt3(o)) {
        (Some(p), Some(_)) => wst.nums(kind, &p.to_array(), o, at),
        (None, None) => {}
        (p, _) => wst.fail(format!("{at} {kind}: port {p:?} oracle {o}")),
    };
    let actors = |wst: &mut Worst, w: &VoxelWorld, g: &Value, at: &str| {
        for ga in g.as_array().unwrap() {
            let id = ga["id"].as_str().unwrap();
            let a = w.model_actors.list.iter().find(|a| a.id == id).unwrap();
            let at = format!("{at} {id}");
            let riding = a.riding.as_ref().map(|(v, s)| vec![v.clone(), s.clone()]);
            let want = ga["riding"].as_array().map(|r| r.iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>());
            wst.same("riding", riding, want, &at);
            wst.nums("root", &a.p, &ga["p"], &at);
            wst.num("yaw", a.yaw, &ga["yaw"], &at);
        }
    };
    for (k, e) in g["list"].as_array().unwrap().iter().enumerate() {
        let c = &e["command"]["seat"];
        let size = &c["size"];
        let r = tp_world::SeatRequest {
            vehicle: "cart".into(),
            seat: c["id"].as_str().map(str::to_string),
            who: c["who"].as_str().unwrap().to_string(),
            swap: c["swap"].as_bool().unwrap_or(false),
            radius: size["radius"].as_f64(),
            height: size["height"].as_f64(),
        };
        let at = format!("seat {k} {c}");
        match (w.apply_command(Command::VehicleSeat(r)), e.get("ok")) {
            (CommandOutcome::Seated(a), Some(o)) => {
                wst.same("seat", a.seat.as_deref(), o["seat"].as_str(), &at);
                wst.same("taken", a.taken, o["taken"].as_bool().unwrap(), &at);
                same3(&mut wst, "at", a.at, &o["at"], &at);
                same3(&mut wst, "exit", a.exit, &o["exit"], &at);
                match (&a.swapped, o.get("swapped")) {
                    (Some(sw), Some(os)) => {
                        wst.same("swapped.who", sw.who.as_str(), os["who"].as_str().unwrap(), &at);
                        wst.same("swapped.seat", sw.seat.as_deref(), os["seat"].as_str(), &at);
                        same3(&mut wst, "swapped.at", sw.at, &os["at"], &at);
                        same3(&mut wst, "swapped.exit", sw.exit, &os["exit"], &at);
                    }
                    (None, None) => {}
                    (sw, os) => wst.fail(format!("{at} swapped: port {sw:?} oracle {os:?}")),
                }
            }
            (CommandOutcome::Refused(_), None) => assert!(e.get("refused").is_some()),
            (r, o) => wst.fail(format!("{at}: port {r:?} oracle {o:?}")),
        }
        let riders: Vec<Vec<String>> = w.vehicles[0].riders.iter().map(|(s, r)| vec![s.clone(), r.clone()]).collect();
        let want: Vec<Vec<String>> = serde_json::from_value(e["riders"].clone()).unwrap();
        wst.same("riders", riders, want, &at);
        actors(&mut wst, &w, &e["after"], &format!("{at} after"));
        w.step(FIXED_DT);
        w.step(FIXED_DT);
        actors(&mut wst, &w, &e["stepped"], &format!("{at} stepped"));
    }
    let unknown = tp_world::SeatRequest { vehicle: "wagon".into(), seat: Some("driver".into()), who: "walker".into(), ..Default::default() };
    assert!(matches!(w.apply_command(Command::VehicleSeat(unknown)), CommandOutcome::Refused(_)) && g["unknown"].get("refused").is_some());
    wst.report("seats");
}
