//! A character that goes over low obstacles without stopping (`CharacterController::traverse`), on the course (`scenes/test-obstacles.json`): steps and low
//! walls of 40 to 60 cm, walking and running, from both sides, straight and at 30 degrees; its pace kept, its feet put down and not slipping, none of them in
//! the matter. `cargo test --release -p tp-sdk --test stride -- --nocapture` tells what each took, as it goes over them today (`hoist` alone) and so.

use std::path::Path;

use glam::DVec3;
use tp_physics::{Medium, Traverse};
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_sdk::game::character::{CharacterController, CharacterState, character_state, low_obstacles};
use tp_sdk::game::characters::{remove_character, spawn_character};
use tp_sdk::game::input::Controls;
use tp_world::{FIXED_DT, VoxelWorld};

struct Low {
    id: String,
    lo: DVec3,
    hi: DVec3,
}

fn course() -> (LoadedScene, Vec<Low>) {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let loaded = load_scene("test-obstacles", &source).unwrap();
    let low = loaded.description.objects.iter().filter(|o| o.id.starts_with("wall-low-") || ["step-40", "step-50", "step-60"].contains(&o.id.as_str())).map(|o| {
        let lo = DVec3::from_array(o.position);
        Low { id: o.id.clone(), lo, hi: lo + DVec3::from_array(o.dims.unwrap().map(f64::from)) * 0.01 }
    });
    let low: Vec<Low> = low.collect();
    assert_eq!(low.len(), 9);
    (loaded, low)
}

/// How high its ankles are over its soles, standing (m).
fn standing(w: &mut VoxelWorld) -> f64 {
    w.focus = DVec3::ZERO;
    w.refresh_statics();
    spawn_character(w, "hero", "human", Some("idle"), DVec3::new(0.0, 0.02, 2.0), 0.0).unwrap();
    let mut c = CharacterController::new("hero");
    for _ in 0..60 {
        c.before_step(w, &Controls::default()).unwrap();
        w.step(FIXED_DT);
    }
    let a = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
    let high = a.ankles().iter().map(|a| a.y).sum::<f64>() / 2.0 - a.p[1];
    remove_character(w, "hero");
    high
}

/// What a walk over an obstacle gave, at each step: the character, its ankles.
fn over(w: &mut VoxelWorld, o: &Low, from: f64, turned: f64, pace: f64, traverse: Vec<Traverse>) -> (Vec<(CharacterState, Vec<DVec3>)>, [f64; 2]) {
    let middle = (o.lo + o.hi) * 0.5;
    // (toward its middle, from 2 m before its face)
    let way = [turned.to_radians().sin(), -from * turned.to_radians().cos()];
    let back = ((o.hi.z - o.lo.z) / 2.0 + 2.0) / turned.to_radians().cos();
    let start = DVec3::new(middle.x - way[0] * back, 0.02, middle.z - way[1] * back);
    w.focus = middle;
    w.refresh_statics();
    spawn_character(w, "hero", "human", Some("idle"), start, way[0].atan2(way[1]).to_degrees()).unwrap();
    let mut c = CharacterController::new("hero");
    (c.hoist, c.traverse, c.paces.run) = (Some(2.2), traverse, pace);
    let controls = Controls { forward: 1.0, yaw: way[0].atan2(-way[1]), ..Default::default() };
    let mut all = Vec::new();
    for _ in 0..((2.0 * back + 1.0) / pace * 1.6 * 60.0) as usize + 90 {
        c.before_step(w, &controls).unwrap();
        w.step(FIXED_DT);
        c.after_step(w);
        let a = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
        all.push((character_state(w, "hero").unwrap(), a.ankles()));
        let gone = all.last().map(|(s, _)| (s.feet.x - middle.x) * way[0] + (s.feet.z - middle.z) * way[1]).unwrap();
        if gone > back - 0.6 {
            break;
        }
    }
    remove_character(w, "hero");
    (all, way)
}

#[test]
fn low_obstacles_are_gone_over_in_the_stride() {
    let (loaded, low) = course();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let sole = standing(&mut w);
    let mut wrong = Vec::new();
    for pace in [1.5, 4.2] {
        println!("\nat {pace} m/s: how much of its pace it keeps from 1 m before to 1 m after, as it does today, then in its stride; its feet");
        for o in &low {
            for (from, turned) in [(1.0, 0.0), (-1.0, 0.0), (1.0, 30.0), (-1.0, -30.0)] {
                let what = format!("{} from {from}, {turned} degrees, {pace} m/s", o.id);
                let middle = (o.lo + o.hi) * 0.5;
                let kept = |all: &[(CharacterState, Vec<DVec3>)], way: [f64; 2]| {
                    let half = (o.hi.z - o.lo.z) / 2.0 / way[1].abs();
                    // (onto a deep step: about its face; over a wall: about its middle)
                    let at = if half > 0.5 { -half } else { 0.0 };
                    let steps = all.iter().filter(|(s, _)| ((s.feet.x - middle.x) * way[0] + (s.feet.z - middle.z) * way[1] - at).abs() < 1.0).count();
                    2.0 / pace / (steps as f64 * FIXED_DT)
                };
                let (today, way) = over(&mut w, o, from, turned, pace, Vec::new());
                let (now, _) = over(&mut w, o, from, turned, pace, low_obstacles());
                let crossed = now.iter().any(|(s, _)| s.medium == Medium::Crossing);
                if !crossed || now.iter().any(|(s, _)| s.medium == Medium::Hoisting) {
                    wrong.push(format!("{what}: not in its stride"));
                    continue;
                }
                // Its feet: how deep their soles go in it, and how far one that stands slips (at the height of the ground or of its top, going neither up nor down).
                let (mut deep, mut slips, mut swift, mut own, mut lead) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0);
                let mut stood: [Option<DVec3>; 2] = [None; 2];
                // (until its legs are its clip's again: it goes down the far side of a step as ever)
                let last = now.iter().rposition(|(s, _)| s.cross.is_some()).unwrap() + 12;
                for (k, (s, ankles)) in now.iter().enumerate().take(last).skip(1) {
                    lead += usize::from(s.cross.is_some());
                    for (i, a) in ankles.iter().enumerate() {
                        for along in [-0.06, 0.0, 0.14] {
                            let p = *a + DVec3::new(way[0], 0.0, way[1]) * along - DVec3::Y * sole;
                            let within = [p.x - o.lo.x, o.hi.x - p.x, p.z - o.lo.z, o.hi.z - p.z, o.hi.y - p.y].into_iter().fold(f64::INFINITY, f64::min);
                            deep = deep.max(within);
                            if within > 0.015 && std::env::var("TRACE").is_ok_and(|t| what.starts_with(&t)) {
                                println!("    DEEP {:.1} foot {i} point {along} at {:.2} {:.2}, share {:?}", within * 100.0, (a.x - middle.x) * way[0] + (a.z - middle.z) * way[1], a.y - sole, s.cross.map(|c| c.share()));
                            }
                        }
                        let on = [0.0, o.hi.y].into_iter().any(|h| (a.y - sole - h).abs() < 0.015) && (a.y - now[k - 1].1[i].y).abs() < 0.004;
                        let fast = (*a - now[k - 1].1[i]).length() / FIXED_DT;
                        if s.cross.is_some() && now[k - 1].0.cross.is_some() {
                            swift = swift.max(fast);
                        } else if k > 30 {
                            own = own.max(fast);
                        }
                        stood[i] = (on && s.cross.is_some_and(|c| c.share() > 0.15)).then(|| stood[i].unwrap_or(*a));
                        slips = stood[i].map_or(slips, |at| slips.max((*a - at).with_y(0.0).length()));
                    }
                    if std::env::var("TRACE").is_ok_and(|t| what.starts_with(&t)) && s.cross.is_some() {
                        let along = |a: &DVec3| (a.x - middle.x) * way[0] + (a.z - middle.z) * way[1];
                        println!("    {:.2} body {:.2} {:.2}; {:.2} {:.2} {}; {:.2} {:.2} {}", s.cross.unwrap().share(), along(&s.feet), s.feet.y, along(&ankles[0]), ankles[0].y - sole, stood[0].is_some(), along(&ankles[1]), ankles[1].y - sole, stood[1].is_some());
                    }
                }
                let [was, is] = [kept(&today, way), kept(&now, way)];
                println!("  {:17} {from:4} {turned:4}: {was:.2} then {is:.2}; {lead} steps over it, its soles {:.1} cm in it, slipping by {:.1}, {swift:.1} m/s at most, {own:.1} in its clip", o.id, deep * 100.0, slips * 100.0);
                if is < 0.66 {
                    wrong.push(format!("{what}: {is:.2} of its pace kept"));
                }
                if deep > 0.02 {
                    wrong.push(format!("{what}: its soles {:.1} cm in it", deep * 100.0));
                }
                // (no leap of a foot from a place to another)
                if swift > (4.0 + 2.2 * pace).max(own) {
                    wrong.push(format!("{what}: a foot at {swift:.1} m/s"));
                }
                if slips > 0.02 {
                    wrong.push(format!("{what}: its feet slip by {:.1} cm", slips * 100.0));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
