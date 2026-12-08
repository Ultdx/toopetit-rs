//! A game's rules of each step as the oracle's (`step-rules.ts`, `RulesRunner`): golden `tools/oracle/dump_step_rules.mjs`
//! (`tests/data/step-rules/`). Rules that record each call as an event with a random number: `on_start` once before the first step, the
//! actions in their order before `on_step`, the random numbers from the scene's seed (xorshift32), the actions' bounds (an empty name or
//! one past 64 UTF-16 units dropped, a step at most 32 back and never ahead, the oldest dropped past 256 waiting), an event sent to one
//! player. Two scenes, two seeds; the world's tick set by hand between the rules' steps, as the dump does.

use std::path::Path;

use serde_json::{Value, json};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{StepAction, StepContext, StepRules, VoxelWorld};

struct Recorder;

impl StepRules for Recorder {
    fn on_start(&mut self, ctx: &mut StepContext<'_>) {
        let r = ctx.random();
        ctx.emit(json!({ "kind": "start", "tick": ctx.tick(), "r": r }));
    }
    fn on_action(&mut self, ctx: &mut StepContext<'_>, a: &StepAction) {
        let r = ctx.random();
        ctx.emit(json!({ "kind": "action", "name": a.name, "data": a.data, "player": a.player, "at": a.tick, "tick": ctx.tick(), "r": r }));
        if a.name == "whisper" {
            let r = ctx.random();
            ctx.send(&a.player, json!({ "kind": "whispered", "tick": ctx.tick(), "r": r }));
        }
    }
    fn on_step(&mut self, ctx: &mut StepContext<'_>) {
        let r = [ctx.random(), ctx.random(), ctx.random()];
        ctx.emit(json!({ "kind": "step", "tick": ctx.tick(), "r": r }));
    }
}

/// Two JSON values equal, numbers as doubles (the oracle writes 1, the port 1.0 where a field is a double).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w))),
        _ => a == b,
    }
}

#[test]
fn step_rules_run_as_the_oracles() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/step-rules");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("step-rules.json")).unwrap()).unwrap();
    let script = golden["script"].as_array().unwrap();
    let mut problems = Vec::new();
    for case in golden["cases"].as_array().unwrap() {
        let scene = case["scene"].as_str().unwrap();
        let loaded = load_scene(scene, &FsAssetSource::new(scenes)).unwrap();
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        assert_eq!(w.seed as i64, case["seed"].as_i64().unwrap(), "{scene}: the world's seed");
        w.set_rules(Box::new(Recorder));
        for (k, (step, want)) in script.iter().zip(case["steps"].as_array().unwrap()).enumerate() {
            w.tick = step[0].as_u64().unwrap();
            for a in step[1].as_array().unwrap() {
                w.action(a[0].as_str().unwrap(), a[1].clone(), a[2].as_str().unwrap(), a[3].as_u64());
            }
            w.rules_step();
            let events = Value::Array(w.take_events());
            let sent = Value::Array(w.take_sent().into_iter().map(|(p, e)| json!([p, e])).collect());
            if !same(&events, &want["events"]) {
                problems.push(format!("{scene}, step {k}: {} events, the oracle's {}", events.as_array().unwrap().len(), want["events"].as_array().unwrap().len()));
                for (i, (p, q)) in events.as_array().unwrap().iter().zip(want["events"].as_array().unwrap()).enumerate() {
                    if !same(p, q) {
                        problems.push(format!("  event {i}: {p} against {q}"));
                        break;
                    }
                }
            }
            if !same(&sent, &want["sent"]) {
                problems.push(format!("{scene}, step {k}: sent {sent} against {}", want["sent"]));
            }
        }
    }
    assert!(problems.is_empty(), "{:#?}", problems);
}
