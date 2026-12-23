//! The bounds of what a server takes and tells: the size of a command, who a player is, a great fire beside a client.

mod common;

use common::{Game, scene};
use glam::{DQuat, DVec3};
use tp_world::{Command, Mode, UndoMode, VoxelWorld};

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
