//! The bounds of what a server takes and tells: the size of a command, who a player is, a great fire beside a client.

mod common;

use common::{Game, scene};
use glam::{DQuat, DVec3};
use tp_world::{Command, FIXED_DT, Mode, UndoMode, VoxelWorld};

fn block(dims_cm: [i32; 3], origin: DVec3, material: u8) -> Command {
    Command::AddBlock { name: "a block".into(), origin, rotation: DQuat::IDENTITY, dims_cm, material, mode: Mode::Static, undo: UndoMode::None }
}

#[test]
fn a_command_too_large_is_refused_and_a_large_one_is_not() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let at = g.server_world.focus;
    g.join(&loaded, id, at);
    g.step(20);
    let stone = g.server_world.palette.material_index("stone").expect("stone");
    let (objects, craters) = (g.server_world.objects.len(), g.server_world.terrain.crater_field.list.len());
    for c in [
        block([3000, 3000, 3000], at, stone),
        block([i32::MAX, 1, 1], at, stone),
        Command::Dig { center: at, radius_m: 1e9, material: None },
        Command::Dig { center: at, radius_m: f64::INFINITY, material: Some(stone) },
        Command::Explode { center: at, radius_m: 400.0, force: 1e9, ignite: false, seed: 1 },
        Command::Explode { center: at, radius_m: f64::NAN, force: 1.0, ignite: false, seed: 1 },
    ] {
        g.clients[0].1.apply_command(c);
        g.step(6);
    }
    assert_eq!(g.server_world.objects.len(), objects, "no block made");
    assert_eq!(g.server_world.terrain.crater_field.list.len(), craters, "no crater made");
    assert!(g.clients[0].0.is_open(), "a command refused, not a player sent away");
    // (as large as a game's largest)
    let t = std::time::Instant::now();
    g.clients[0].1.apply_command(Command::Explode { center: at, radius_m: 3.0, force: 2000.0, ignite: false, seed: 1 });
    g.clients[0].1.apply_command(block([400, 200, 400], at + DVec3::Y * 12.0, stone));
    g.step(6);
    println!("a crater of 3 m and a block of 4 m: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    assert_eq!(g.server_world.terrain.crater_field.list.len(), craters + 1);
    assert!(g.server_world.objects.values().any(|o| o.name.starts_with("a block")));
}

#[test]
fn a_block_beyond_all_measure_is_refused_in_ones_own_world_too() {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let n = w.objects.len();
    w.apply_command(block([5000, 5000, 5000], DVec3::ZERO, 1));
    assert_eq!(w.objects.len(), n);
}

#[test]
fn who_a_player_is_is_told_by_its_transport_or_by_its_own_secret() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let at = g.server_world.focus;
    for (k, secret) in ["steam:76561190000000001", "a secret of some length: mine"].into_iter().enumerate() {
        g.join_as(&loaded, id, at, secret);
        g.step(20);
        g.clients[2 * k].0.close();
        g.step(10);
        g.join_as(&loaded, id, at, secret);
        assert_eq!(g.clients[2 * k + 1].0.welcome.as_ref().unwrap().returning, k == 1, "{secret}");
    }
}

#[test]
fn one_beside_a_great_fire_is_still_told_of_the_rest() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let at = g.server_world.focus;
    let wood = g.server_world.palette.material_index("wood").expect("wood");
    for k in 0..6 {
        g.server_world.apply_command(block([400, 60, 400], at + DVec3::new(0.0, 6.0 + f64::from(k), 0.0), wood));
    }
    g.join(&loaded, id, at);
    g.step(200);
    g.server_world.apply_command(Command::Ignite { center: at + DVec3::new(2.0, 8.0, 2.0), radius_m: 8.0 });
    g.step(30);
    let fires = g.server_world.fire_records().len() / 4;
    let shown = g.clients[0].1.fire_records().len() / 4;
    println!("{fires} bricks burn, {shown} told");
    assert!(fires > 1500 && shown > 60 && shown <= 256, "{fires} burn, {shown} told");
    let stone = g.server_world.palette.material_index("stone").unwrap();
    g.server_world.apply_command(block([30, 30, 30], at + DVec3::Y * 2.0, stone));
    let mut steps = 0;
    while !g.clients[0].1.objects.values().any(|o| o.volume.dims == glam::IVec3::splat(30)) && steps < 600 {
        g.step(1);
        steps += 1;
    }
    println!("a block made then is there after {steps} steps, {} bytes waiting", g.server.waiting());
    assert!(steps < 60, "{steps} steps");
}

/// Client 0's command `c` given, the game stepped until its server takes it: whether it answered no, before any step on what it did.
fn refused(g: &mut Game, c: Command) -> bool {
    let (taken, no) = (g.server.stats.commands, g.server.stats.refused);
    g.clients[0].1.apply_command(c);
    for _ in 0..30 {
        g.clock.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (client, world) = &mut g.clients[0];
        client.pump(world);
        world.step(FIXED_DT);
        g.server.receive(&mut g.server_world);
        g.server.before_step(&mut g.server_world);
        if g.server.stats.refused > no || g.server.stats.commands > taken {
            return g.server.stats.refused > no;
        }
        g.server_world.step(FIXED_DT);
        g.server.publish(&mut g.server_world);
    }
    panic!("a command the server never took");
}

#[test]
fn the_numbers_of_a_command_are_checked() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let at = g.server_world.focus;
    let stone = g.server_world.palette.material_index("stone").expect("stone");
    let small = |origin: DVec3, rotation: DQuat| Command::AddBlock { name: "small".into(), origin, rotation, dims_cm: [20; 3], material: stone, mode: Mode::Rigid, undo: UndoMode::None };
    let tp_world::CommandOutcome::Spawned(body) = g.server_world.apply_command(small(at + DVec3::Y * 2.0, DQuat::IDENTITY)) else { panic!("no body") };
    g.join(&loaded, id, at);
    g.step(40);
    let object = g.clients[0].1.objects.iter().find(|(_, o)| o.name.starts_with("small")).map(|(id, _)| id).expect("the body, told");
    // (what a game sends)
    assert!(!refused(&mut g, Command::SetVelocity { object, linear: DVec3::Y * 2.0, angular: Some(DVec3::X) }));
    assert!(!refused(&mut g, Command::Push { object, impulse: DVec3::X, point: None }));
    let far = |v: f64| at + DVec3::new(v, 0.0, 0.0);
    let mut taken: Vec<String> = Vec::new();
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e39, 1e300] {
        let turned = DQuat::from_xyzw(0.0, v, 0.0, 1.0);
        for c in [
            Command::SetVelocity { object, linear: DVec3::X * v, angular: None },
            Command::SetVelocity { object, linear: DVec3::ZERO, angular: Some(DVec3::Y * v) },
            Command::Velocity { bodies: vec![tp_world::VelocityBody { object, linear: Some(DVec3::X * v), angular: None }], contacts: None },
            Command::Push { object, impulse: DVec3::X * v, point: None },
            Command::Push { object, impulse: DVec3::X, point: Some(far(v)) },
            Command::PushSilent { object, impulse: DVec3::X * v, point: None },
            Command::SetPose { object, position: far(v), rotation: DQuat::IDENTITY },
            Command::SetPose { object, position: at, rotation: turned },
            Command::GrabStart { object, local_point: DVec3::ZERO, target: far(v), max_force: 100.0 },
            Command::GrabStart { object, local_point: DVec3::X * v, target: at, max_force: 100.0 },
            Command::GrabMove { target: far(v) },
            Command::Slice { object, point: far(v), normal: DVec3::X, apart_mps: 1.0 },
            Command::Slice { object, point: at, normal: DVec3::X * v, apart_mps: 1.0 },
            Command::Shoot { origin: far(v), dir: DVec3::X, speed_mps: 1.0, radius_m: 0.05, material: stone },
            small(far(v), DQuat::IDENTITY),
            small(at, turned),
            Command::WaterPour { wx: at.x, wz: at.z, volume_m3: v },
            Command::Ignite { center: far(v), radius_m: 1.0 },
            Command::Aimed { tick: v, object: None, local: None, energy: None, command: Box::new(Command::Bullet { point: at, direction: DVec3::X, radius_m: 0.05, energy: 1.0, impulse: 1.0, object: None }) },
            Command::Dig { center: far(v), radius_m: 0.3, material: None },
            Command::Explode { center: far(v), radius_m: 0.3, force: 10.0, ignite: false, seed: 1 },
        ] {
            let name = format!("{c:?}");
            if !refused(&mut g, c) {
                taken.push(name.chars().take(150).collect());
            }
            // (what one that was taken did is not stepped on)
            let w = &mut g.server_world;
            w.physics.grabs.clear();
            let made: Vec<_> = w.objects.iter().filter(|(k, o)| *k != body && o.body.is_some() && (o.name.starts_with("small") || o.name.starts_with("projectile"))).map(|(k, _)| k).collect();
            made.into_iter().for_each(|k| w.remove_object(k));
            w.apply_command(Command::SetPose { object: body, position: at + DVec3::Y * 2.0, rotation: DQuat::IDENTITY });
            w.apply_command(Command::SetVelocity { object: body, linear: DVec3::ZERO, angular: Some(DVec3::ZERO) });
            if !g.server_world.objects.contains_key(body) {
                panic!("{} taken, the last cut the body: {taken:#?}", taken.len());
            }
        }
    }
    let still = Command::SetPose { object, position: at, rotation: DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0) };
    if !refused(&mut g, still) {
        taken.push("a turn of no length".into());
    }
    assert!(taken.is_empty(), "{} taken: {taken:#?}", taken.len());
    assert!(g.clients[0].0.is_open(), "a command refused, not a player sent away");
}

#[cfg(feature = "quic")]
#[test]
fn a_client_not_let_in_reads_why_on_quic() {
    use std::time::{Duration, Instant};
    let mut world = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let mut server = tp_net::NetServer::new(tp_net::ServerOptions { log: false, ..tp_net::ServerOptions::new("a scene") });
    let l = tp_net::quic::QuicListener::bind("127.0.0.1:0").expect("bound");
    let addr = l.local_addr().to_string();
    server.listen(Box::new(l));
    server.start(&mut world);
    let mut said: Vec<String> = Vec::new();
    for _ in 0..20 {
        let conn = tp_net::quic::QuicConnection::connect(&addr, Duration::from_secs(5)).expect("connected");
        let mut c = tp_net::NetClient::connect(Box::new(conn), &tp_net::ClientOptions { nickname: "bot".into(), scene: Some("another".into()), token: String::new() });
        let t = Instant::now();
        said.push(loop {
            server.receive(&mut world);
            match c.poll_welcome() {
                Err(why) => break why,
                Ok(w) => assert!(w.is_none() && t.elapsed().as_secs() < 10, "let in, or no answer"),
            }
            std::thread::sleep(Duration::from_millis(1));
        });
    }
    let told = said.iter().filter(|w| w.contains("this server plays scene 'a scene'")).count();
    println!("{told} of {} read why; else: {:?}", said.len(), said.iter().find(|w| !w.contains("scene")));
    assert_eq!(told, said.len());
}
