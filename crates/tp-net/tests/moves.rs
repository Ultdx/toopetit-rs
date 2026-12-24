//! A client's own character off the ground (`scenes/test-shore.json`): over a block, up a cliff, in the sea; foreseen on its computer where its server
//! has it, whatever the frames take to come, and told to another client as it is.

mod common;

use common::*;
use glam::DVec3;
use tp_physics::{Medium, Swim};
use tp_sdk::game::character::{CharacterController, ClimbLimits, character_state, low_obstacles};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_world::VoxelWorld;

/// A character from `at` going toward +x or -x for `seconds`, its frames `lag` steps on their way: the mediums its server had it in, those its
/// own client and the other one saw, how far its client was off at most once it had begun (m), and what its foresight was corrected by (m).
fn goes(at: [f64; 2], x: f64, seconds: usize, lag: u64) -> Option<([Vec<Medium>; 3], f64, f64)> {
    sent("test-shore", at, x * std::f64::consts::FRAC_PI_2, seconds, lag).map(|(was, worst, corrected, _)| (was, worst, corrected))
}

/// That in scene `id`, its way `yaw`; and how far from where its foot is put down on what it goes over, or past it, the
/// other client ever has one, at most (m).
fn sent(id: &str, at: [f64; 2], yaw: f64, seconds: usize, lag: u64) -> Option<([Vec<Medium>; 3], f64, f64, f64)> {
    let loaded = scene(id)?;
    let mut g = Game::playing(&loaded, id);
    g.lag = lag;
    let focus = DVec3::new(at[0], 2.0, at[1]);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.join(&loaded, id, focus);
    g.step(20);
    let y = g.server_world.terrain.ground_height_m(at[0], at[1]);
    spawn_character(&mut g.clients[0].1, "player", "human", Some("idle"), DVec3::new(at[0], y + 0.02, at[1]), 0.0).expect("spawned in the mirror");
    let mut ch = CharacterController::new("player");
    (ch.hoist, ch.traverse) = (Some(2.2), low_obstacles());
    ch.climb = Some(ClimbLimits { pace: 0.9, most: Some(6.0) });
    ch.swim = Some(Swim { depth: 1.25, surface: 1.3, under: 1.1, sprint: 2.0 });
    let mut was: [Vec<Medium>; 3] = Default::default();
    let (mut worst, mut past) = (0.0f64, std::collections::VecDeque::new());
    let (mut stood, mut last, mut seen, mut still) = (Vec::new(), Vec::new(), Vec::<DVec3>::new(), [0; 2]);
    // (and the time the last of it takes to come)
    for k in 0..(1 + seconds) * 60 + 5 * lag as usize {
        let c = if k < 60 { Controls::default() } else { Controls { forward: 1.0, yaw, ..Default::default() } };
        ch.before_step(&mut g.clients[0].1, &c).expect("its character");
        g.step(1);
        ch.after_step(&g.clients[0].1);
        if k < 30 {
            continue;
        }
        let of = [(&g.server_world, "player__1"), (&g.clients[0].1, "player"), (&g.clients[1].1, "player__1")].map(|(w, id)| character_state(w, id));
        for (was, s) in was.iter_mut().zip(&of) {
            let m = s.as_ref().expect("there for each of them").medium;
            if was.last() != Some(&m) {
                was.push(m);
            }
        }
        // (the client is ahead of its server by the steps its commands take to come, and some)
        past.push_back(of[1].as_ref().unwrap().feet);
        if past.len() > lag as usize + 8 {
            past.pop_front();
        }
        // (where its first foot is put, on it or past it, on its own computer; and all the places the other has its feet in. The foot that stands before it is
        // where it was as each saw it begin: some centimetres apart)
        let ankles = |w: &VoxelWorld, id: &str| w.model_actors.list.iter().find(|a| a.id == id).unwrap().ankles();
        let own = ankles(&g.clients[0].1, "player");
        if of[1].as_ref().unwrap().cross.is_some_and(|c| c.share() > 0.6) {
            // (there for four steps at least: not one that only slows as it comes down)
            for (i, (a, b)) in own.iter().zip(&last).enumerate() {
                still[i] = if a.distance(*b) < 0.004 { still[i] + 1 } else { 0 };
                stood.extend((still[i] >= 4).then_some(*a));
            }
        }
        last = own;
        seen.extend(ankles(&g.clients[1].1, "player__1"));
        let server = of[0].as_ref().unwrap().feet;
        worst = worst.max(past.iter().map(|p| p.distance(server)).fold(f64::INFINITY, f64::min));
    }
    // (its feet put on the ground by each of them: asked for once the server had told of it)
    for (w, id) in [(&g.server_world, "player__1"), (&g.clients[0].1, "player"), (&g.clients[1].1, "player__1")] {
        assert!(w.model_actors.list.iter().find(|a| a.id == id).unwrap().footing.is_some(), "{id}'s feet");
    }
    let apart = stood.iter().map(|s: &DVec3| seen.iter().map(|p| p.distance(*s)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    let m = g.clients[0].1.mirror.as_ref().unwrap();
    println!("{} places stood in; from {at:?}", stood.len());
    println!("from {at:?}, {lag} steps of lag: {was:?}, {worst:.3} m off at most, {} corrections of {:.3} m together", m.corrections, m.corrected_m);
    Some((was, worst, m.corrected_m, apart))
}

#[test]
fn a_clients_character_climbs_where_its_server_has_it() {
    for lag in [0, 5] {
        let Some((was, worst, corrected)) = goes([-18.0, 0.0], -1.0, 5, lag) else { return };
        for (w, who) in was.iter().zip(["the server", "its client", "another client"]) {
            assert_eq!(w[..], [Medium::Ground, Medium::Climbing], "{who}, {lag} steps of lag");
        }
        assert!(worst < 0.05 && corrected < 0.3, "{worst} m off, {corrected} m of corrections");
    }
}

/// Onto a step of 50 cm and over a wall as high (`scenes/test-obstacles.json`), running: told to another client with where it goes over it, its feet there as on
/// its own computer.
#[test]
fn a_clients_character_goes_over_a_low_obstacle_as_its_server_has_it() {
    for (at, what) in [([4.0, -3.4], "a step"), ([-6.0, -21.8], "a wall")] {
        for lag in [0, 5] {
            let Some((was, worst, corrected, apart)) = sent("test-obstacles", at, 0.0, 1, lag) else { return };
            for (w, who) in was.iter().zip(["the server", "its client", "another client"]) {
                assert!(w.starts_with(&[Medium::Ground, Medium::Crossing, Medium::Ground]) && !w.contains(&Medium::Hoisting), "{what}, {who}, {lag} steps of lag: {w:?}");
            }
            println!("{what}, {lag} steps of lag: {worst:.3} m off, {corrected:.3} m of corrections, the other has its foot {apart:.3} m from where it is put");
            assert!(worst < 0.08 && corrected < 0.3 && apart < 0.03, "{what}: {worst} m off, {corrected} m of corrections, its feet {apart} m from those it has");
        }
    }
}

#[test]
fn a_clients_character_hauls_itself_up_where_its_server_has_it() {
    for lag in [0, 5] {
        let Some((was, worst, corrected)) = goes([-16.0, 10.0], 1.0, 3, lag) else { return };
        for (w, who) in was.iter().zip(["the server", "its client", "another client"]) {
            assert_eq!(w[..3], [Medium::Ground, Medium::Hoisting, Medium::Ground], "{who}, {lag} steps of lag");
        }
        assert!(worst < 0.08 && corrected < 0.4, "{worst} m off, {corrected} m of corrections");
    }
}

#[test]
fn a_clients_character_swims_where_its_server_has_it() {
    for lag in [0, 5] {
        let Some((was, worst, corrected)) = goes([3.0, 0.0], 1.0, 8, lag) else { return };
        for (w, who) in was.iter().zip(["the server", "its client", "another client"]) {
            assert_eq!(w[..], [Medium::Ground, Medium::Swimming], "{who}, {lag} steps of lag");
        }
        // (each world has the swell of its own step: a centimetre or two between them, put right as it goes)
        assert!(worst < 0.15 && corrected < 1.5, "{worst} m off, {corrected} m of corrections");
    }
}

/// A client's machine takes four steps' time for one in three: another player who walks is drawn going on, never back.
#[test]
fn another_player_is_never_drawn_going_back() {
    let Some(loaded) = scene("test-shore") else { return };
    let mut g = Game::playing(&loaded, "test-shore");
    let at = DVec3::new(-6.0, 2.0, 0.0);
    g.server_world.focus = at;
    g.join(&loaded, "test-shore", at);
    g.join(&loaded, "test-shore", at);
    g.step(20);
    let y = g.server_world.terrain.ground_height_m(at.x, at.z);
    spawn_character(&mut g.clients[0].1, "player", "human", Some("idle"), DVec3::new(at.x, y + 0.02, at.z), 0.0).expect("spawned in the mirror");
    let mut ch = CharacterController::new("player");
    let (mut seen, mut back) = (Vec::new(), 0.0f64);
    for k in 0..150 {
        let c = if k < 30 { Controls::default() } else { Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() } };
        ch.before_step(&mut g.clients[0].1, &c).expect("its character");
        if k % 3 == 0 {
            g.late += 0.05;
        }
        g.step(1);
        ch.after_step(&g.clients[0].1);
        if k > 60 {
            let x = character_state(&g.clients[1].1, "player__1").expect("there").feet.x;
            back = back.max(seen.last().map_or(0.0, |was| was - x));
            seen.push(x);
        }
    }
    let gone = seen[seen.len() - 1] - seen[0];
    println!("another player gone {gone:.2} m, back by {:.1} cm at most", back * 100.0);
    assert!(gone > 1.0, "it walks: {gone} m");
    assert!(back < 0.005, "back by {back} m");
}
