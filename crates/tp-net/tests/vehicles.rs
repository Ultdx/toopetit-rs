//! The vehicles with others: made while the world runs, driven by their clients with latency, left by one that goes, one driver each.

mod common;

use std::sync::Arc;

use common::{Game, scene};
use glam::DVec3;
use tp_net::vehicle_kits;
use tp_scene::FsAssetSource;
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_sdk::game::vehicle::{Pilot, nearest_vehicle};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

const SCENES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

fn centre(w: &VoxelWorld, name: &str) -> Option<DVec3> {
    w.objects.values().find(|o| o.name == name).map(|o| o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005))
}

/// A server of `test-vehicles` whose world reads the vehicles of every scene, `n` clients near its car.
fn vehicles_game(n: usize, lag: u64) -> Option<(Game, tp_scene::LoadedScene, DVec3)> {
    let id = "test-vehicles";
    let loaded = scene(id)?;
    let mut g = Game::new(&loaded, id);
    g.lag = lag;
    g.server_world.vehicle_kits = Some(vehicle_kits(vec![Arc::new(FsAssetSource::new(SCENES))]));
    let start = centre(&g.server_world, "car").expect("the car");
    g.server_world.focus = start;
    for _ in 0..n {
        g.join(&loaded, id, start + DVec3::Y * 2.0);
    }
    g.step(60);
    Some((g, loaded, start))
}

/// The vehicle driven drawn against where the server has it at the step its commands given now take effect: the centre (m, median and
/// p90), the heading (degrees).
fn foresight(parts: Option<u8>, vehicle: &str, lag: u64) -> Option<[f64; 4]> {
    let (mut g, _, _) = vehicles_game(1, lag)?;
    let at = centre(&g.server_world, vehicle)?;
    g.clients[0].1.focus = at + DVec3::Y * 2.0;
    g.step(60);
    let mut pilot = {
        let cw = &mut g.clients[0].1;
        let v = nearest_vehicle(cw, at, 3.0).expect("near");
        assert_eq!(v.name, vehicle);
        Pilot::enter(cw, v, None).expect("in")
    };
    let (mut server, mut client): (Vec<(u64, DVec3, f64)>, Vec<(f64, DVec3, f64)>) = Default::default();
    let heading = |w: &VoxelWorld| {
        let o = w.objects.values().find(|o| o.name == vehicle).unwrap();
        let f = o.rotation * DVec3::Z;
        f.x.atan2(f.z).to_degrees()
    };
    for i in 0..540u32 {
        let c = match i {
            0..=149 => Controls { forward: 1.0, ..Default::default() },
            150..=239 => Controls { forward: 1.0, right: 1.0, ..Default::default() },
            240..=299 => Controls { forward: 1.0, right: -1.0, ..Default::default() },
            300..=359 => Controls { forward: 0.4, ..Default::default() },
            360..=449 => Controls { right: 0.6, jump: true, ..Default::default() },
            _ => Controls { forward: -1.0, right: -0.5, ..Default::default() },
        };
        {
            let (c0, cw) = &mut g.clients[0];
            c0.drive.parts = parts;
            pilot.before_step(cw, &c, FIXED_DT).expect("driving");
        }
        g.step(1);
        server.push((g.server_world.tick, centre(&g.server_world, vehicle).unwrap(), heading(&g.server_world)));
        // (posed at the pump, before the mirror's step: at its step before)
        let (nc, cw) = &g.clients[0];
        if let Some(l) = nc.command_lag() {
            client.push((cw.tick as f64 - 1.0 + l, centre(cw, vehicle).unwrap(), heading(cw)));
        }
    }
    g.step(30);
    let mut off = Vec::new();
    let mut turned = Vec::new();
    for (t, p, h) in client.iter().skip(60) {
        let Some((_, sp, sh)) = server.iter().find(|s| s.0 as f64 == t.round()) else { continue };
        if std::env::var_os("TP_FORESIGHT_TRACE").is_some() && parts.is_none() && off.len() % 12 == 0 {
            let f = DVec3::new(sh.to_radians().sin(), 0.0, sh.to_radians().cos());
            let d = *p - *sp;
            let before = server.iter().find(|s| s.0 as f64 == t.round() - 1.0).map_or(*sp, |s| s.1);
            println!("step {t}: ahead {:.3} side {:.3} up {:.3} turn {:.2}; a step {:.3}", d.dot(f), d.dot(f.cross(DVec3::Y)), d.y, h - sh, sp.distance(before));
        }
        off.push(p.distance(*sp));
        turned.push(((h - sh + 540.0).rem_euclid(360.0) - 180.0).abs());
    }
    assert!(off.len() > 200, "{} compared", off.len());
    off.sort_by(f64::total_cmp);
    turned.sort_by(f64::total_cmp);
    let q = |l: &[f64], f: f64| l[((l.len() - 1) as f64 * f) as usize];
    Some([q(&off, 0.5), q(&off, 0.9), q(&turned, 0.5), q(&turned, 0.9)])
}

#[test]
fn the_vehicle_driven_is_drawn_where_the_server_will_have_it() {
    for (vehicle, most) in [("car", 0.15), ("tank", 0.18)] {
        let variants: Vec<Option<u8>> = match std::env::var_os("TP_FORESIGHT_VARIANTS") {
            Some(_) => [0, 2, 4, 6, 8, 12, 13, 14, 15].into_iter().map(Some).chain([None]).collect(),
            None => vec![Some(0), None],
        };
        for parts in variants {
            let Some(m) = foresight(parts, vehicle, 6) else { return };
            println!(
                "{vehicle}, 100 ms each way, parts {parts:?}: centre {:.1} cm median, {:.1} cm p90; heading {:.2}° median, {:.2}° p90",
                m[0] * 100.0,
                m[1] * 100.0,
                m[2],
                m[3]
            );
            if parts.is_none() {
                assert!(m[1] < most, "{vehicle}: {m:?}");
            }
        }
    }
}

#[test]
fn a_vehicle_a_client_adds_is_every_players() {
    let Some((mut g, loaded, start)) = vehicles_game(2, 0) else { return };
    let near = start + DVec3::new(9.0, 0.0, 0.0);
    let add = Command::AddVehicle { scene: "test-vehicles".into(), vehicle: "car".into(), name: Some("taxi".into()), near, heading: 90.0 };
    assert!(matches!(g.clients[0].1.apply_command(add), CommandOutcome::Sent));
    g.step(90);
    let on_server = centre(&g.server_world, "taxi__1").expect("made on the server, the client's");
    // (its owner sees its name, the other its name with its number; each has it as a vehicle of the server's number)
    let names = ["taxi", "taxi__1"];
    g.join(&loaded, "test-vehicles", start + DVec3::Y * 2.0);
    g.step(60);
    let id = g.server_world.vehicle_named("taxi__1").unwrap();
    for (i, name) in [names[0], names[1], names[1]].into_iter().enumerate() {
        let w = &g.clients[i].1;
        assert!(centre(w, name).expect("there").distance(on_server) < 0.05, "client {i}");
        assert_eq!(w.vehicle_named(name), Some(id), "client {i}: a vehicle there");
        let v = &w.vehicles[w.vehicle_ids.iter().position(|v| *v == id).unwrap()];
        assert!(v.parts.len() >= 4, "its wheels");
        // (its wheels on it: each under the chassis' box, near the server's)
        for p in &v.parts {
            let mine = &w.objects[p.object];
            let there = g.server_world.objects.values().find(|o| o.name == mine.name.replace("taxi/", "taxi__1/")).expect("the same part");
            assert!(mine.position.distance(there.position) < 0.06, "client {i}: {} {:?} {:?}", mine.name, mine.position, there.position);
        }
    }
    // (the other drives it: the one who made it may not while it does)
    let mut pilot = {
        let cw = &mut g.clients[1].1;
        let v = nearest_vehicle(cw, on_server, 2.0).expect("the taxi near");
        Pilot::enter(cw, v, None).unwrap()
    };
    for _ in 0..120 {
        pilot.before_step(&mut g.clients[1].1, &Controls { forward: 1.0, ..Default::default() }, FIXED_DT).unwrap();
        g.step(1);
    }
    let gone = centre(&g.server_world, "taxi__1").unwrap().distance(on_server);
    assert!(gone > 2.0, "driven {gone} m");
    let stop = tp_physics::VehicleCommand { brake: Some(1.0), ..Default::default() };
    g.clients[0].1.apply_command(Command::Vehicle { vehicle_id: id, command: stop });
    g.step(12);
    assert!(g.clients[0].0.replies.iter().any(|(_, why)| why.contains("another player drives it")), "{:?}", g.clients[0].0.replies);
    // (taken away: gone everywhere)
    for _ in 0..70 {
        g.step(1);
    }
    g.clients[1].1.apply_command(Command::RemoveVehicle { name: "taxi__1".into() });
    g.step(20);
    assert!(centre(&g.server_world, "taxi__1").is_none());
    for (i, name) in names.into_iter().enumerate() {
        assert!(centre(&g.clients[i].1, name).is_none() && g.clients[i].1.vehicle_named(name).is_none(), "client {i}");
    }
}

#[test]
fn a_driver_rides_for_everyone_holds_its_wheel_and_leaves_a_braked_car() {
    let Some((mut g, _, start)) = vehicles_game(2, 3) else { return };
    let Some(model) = ["humanoid"].into_iter().find(|m| g.server_world.knows_model(m)) else {
        // (the scene without characters: its own humanoid added on every side alike)
        let dir = FsAssetSource::new(SCENES);
        for w in std::iter::once(&mut g.server_world).chain(g.clients.iter_mut().map(|c| &mut c.1)) {
            tp_sdk::game::characters::character_model(w, &[&dir]).expect("a character's model");
        }
        return drive_and_leave(g, start);
    };
    let _ = model;
    drive_and_leave(g, start)
}

fn drive_and_leave(mut g: Game, start: DVec3) {
    let dir = FsAssetSource::new(SCENES);
    for i in 0..2 {
        let w = &mut g.clients[i].1;
        let (m, clip, _) = tp_sdk::game::characters::character_model(w, &[&dir]).unwrap();
        spawn_character(w, "player", m, Some(clip), start + DVec3::new(3.0, 0.5, i as f64 * 2.0 - 1.0), 0.0).expect("spawned");
    }
    g.step(60);
    let mut pilot = {
        let cw = &mut g.clients[0].1;
        let v = nearest_vehicle(cw, start, 3.0).unwrap();
        Pilot::enter(cw, v, Some("player")).expect("in the car")
    };
    let mut worst: f64 = 0.0;
    for k in 0..180 {
        pilot.before_step(&mut g.clients[0].1, &Controls { forward: 1.0, ..Default::default() }, FIXED_DT).expect("driving");
        g.step(1);
        if k > 30 {
            // (the driver on its seat where the car is drawn, on its own screen and on the other's)
            for (i, who) in ["player", "player__1"].into_iter().enumerate() {
                let w = &g.clients[i].1;
                let a = &w.model_actors.list[w.model_actors.index_of(who).expect("there")];
                let riding = a.riding.clone().unwrap_or_else(|| panic!("client {i}: {who} rides at step {k}"));
                let v = w.vehicles.iter().find(|v| w.objects[v.id].name == riding.0).unwrap();
                let (o, seat) = (&w.objects[v.id], v.spec.seats.iter().find(|s| s.id == riding.1).unwrap());
                worst = worst.max(DVec3::from_array(a.p).distance(o.position + o.rotation * DVec3::from_array(seat.at)));
            }
        }
    }
    assert!(worst < 1e-6, "the driver off its seat by {worst} m");
    // (the other may not take the seat nor the wheel)
    let other = {
        let cw = &mut g.clients[1].1;
        let at = centre(cw, "car").unwrap();
        let v = nearest_vehicle(cw, at, 3.0).unwrap();
        Pilot::enter(cw, v, None).unwrap()
    };
    g.clients[1].1.apply_command(Command::Vehicle { vehicle_id: other.vehicle.id, command: tp_physics::VehicleCommand { brake: Some(1.0), ..Default::default() } });
    g.step(12);
    assert!(g.clients[1].0.replies.iter().any(|(_, why)| why.contains("another player drives it")), "{:?}", g.clients[1].0.replies);
    // (the driver's connection lost: the car braked and free, its driver gone for the other)
    g.clients[0].0.close();
    g.clients.remove(0);
    g.step(240);
    let car = g.server_world.objects.values().find(|o| o.name == "car").unwrap();
    assert!(car.velocity.length() < 0.2, "the car stopped: {}", car.velocity.length());
    assert!(g.server_world.model_actors.index_of("player__1").is_none());
    assert!(g.server_world.vehicles.iter().all(|v| v.riders.is_empty()), "its seat free");
    let w = &g.clients[0].1;
    assert!(w.model_actors.index_of("player__1").is_none(), "gone for the other");
    assert!(w.vehicles.iter().all(|v| v.riders.is_empty()), "free for the other");
}
