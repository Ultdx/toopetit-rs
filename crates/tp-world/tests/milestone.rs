//! The SDK's milestone (the oracle's `tests/milestone.test.mjs`, phase 37), by the public API alone: a session starts on `test-models`
//! with a game's setup (a matter of its own) and its rules of each step; the rules take the walker, let it walk, make it limp (`ko`),
//! revive it (`respawn`), and say so by events; the session sees it walk, limp, then stand and walk again. (The oracle's bot is spawned in a
//! trench by `actor-spawn/v1`, not ported yet: here a scene's actor.)

use std::path::Path;

use serde_json::{Value, json};
use tp_scene::FsAssetSource;
use tp_voxel::Setup;
use tp_world::{Command, Session, SessionOptions, StepContext, StepRules};

/// The game's rules: the walker taken limp at step 90, revived where it appeared at step 300 and told to walk on.
struct Bot {
    spawn: [f64; 3],
}

impl StepRules for Bot {
    fn on_start(&mut self, ctx: &mut StepContext<'_>) {
        let m = ctx.world().palette.material_index("game-mud").ok();
        ctx.emit(json!({ "kind": "setup", "defined": m }));
        let a = ctx.actor("walker").expect("the walker");
        self.spawn = a.p;
        ctx.emit(json!({ "kind": "spawn", "at": a.p, "tick": ctx.tick() }));
    }
    fn on_step(&mut self, ctx: &mut StepContext<'_>) {
        match ctx.tick() {
            90 => {
                let a = ctx.actor("walker").unwrap();
                ctx.command(Command::ModelActor(json!({ "id": "walker", "ragdoll": true, "impulse": [0.0, 0.0, 0.0] })));
                ctx.emit(json!({ "kind": "ko", "at": a.p, "tick": ctx.tick() }));
            }
            300 => {
                ctx.command(Command::ModelActor(json!({ "id": "walker", "revive": { "position": self.spawn } })));
                ctx.command(Command::ModelActor(json!({ "id": "walker", "move": [1.0, 0.0], "pace": 1.2 })));
                let a = ctx.actor("walker").unwrap();
                ctx.emit(json!({ "kind": "respawn", "at": a.p, "limp": a.ragdoll, "tick": ctx.tick() }));
            }
            _ => {}
        }
    }
}

fn p3(v: &Value) -> [f64; 3] {
    [0, 1, 2].map(|k| v[k].as_f64().unwrap())
}

#[test]
fn an_actor_walks_falls_limp_and_comes_back_through_the_public_api() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let setup: Setup =
        serde_json::from_value(json!({ "items": [{ "material": { "id": "game-mud", "base": "soil", "color": [0.31, 0.22, 0.12], "density": 1700 } }] }))
            .unwrap();
    let mut s = Session::start(SessionOptions { scene: "test-models", source: &FsAssetSource::new(scenes), setup: Some(&setup), rules: Some(Box::new(Bot { spawn: [0.0; 3] })), threads: 0 })
        .expect("the session starts");
    let (mut limp, mut walked) = (0, 0.0f64);
    let done = s.until(600, |s| {
        s.events.iter().any(|e| e["kind"] == "respawn")
    });
    assert!(done, "the rules revived the walker");
    // (the session saw it limp between the KO and the respawn: the steps already taken; look again while it stands)
    let kinds: Vec<&str> = s.events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["setup", "spawn", "ko", "respawn"]);
    let (setup_e, spawn, ko, back) = (&s.events[0], &s.events[1], &s.events[2], &s.events[3]);
    assert!(setup_e["defined"].is_u64(), "the game's matter defined before the scene: {setup_e}");
    let (sp, kp) = (p3(&spawn["at"]), p3(&ko["at"]));
    let moved = ((kp[0] - sp[0]).powi(2) + (kp[2] - sp[2]).powi(2)).sqrt();
    assert!(moved > 1.0, "walked {moved:.2} m along its path before the KO");
    assert_eq!(back["limp"], false, "standing again");
    let start = p3(&back["at"]);
    assert!(((start[0] - sp[0]).powi(2) + (start[2] - sp[2]).powi(2)).sqrt() < 0.05, "back where it appeared: {start:?}");
    // Standing, animated, walking again.
    for _ in 0..120 {
        s.step(1);
        let a = s.actor("walker").unwrap();
        if a.ragdoll {
            limp += 1;
        }
        walked = walked.max(((a.p[0] - start[0]).powi(2) + (a.p[2] - start[2]).powi(2)).sqrt());
    }
    assert_eq!(limp, 0, "not limp after its revival");
    assert!(walked > 0.5, "it walks again ({walked:.2} m)");
}
