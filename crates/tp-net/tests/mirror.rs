//! A client's mirror against its server (`net-mirror.test.mjs`): a server's world and clients' worlds made from the same scene, linked
//! in memory; a client's blast and dig applied by the server, then every column both hold the same cell for cell (the client carved
//! the craters itself and was sent the edited bricks), a client that arrives later too; the objects the server made, the same.

mod common;

use common::*;
use glam::DVec3;
use tp_voxel::BrickKey;
use tp_world::Command;

#[test]
fn a_clients_mirror_holds_the_servers_cells_after_a_blast_a_dig_and_a_late_join() {
    let id = "test-river";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let (x, z) = (-0.87, 0.55);
    let y = g.server_world.terrain.ground_height_m(x, z);
    let focus = DVec3::new(x, y + 1.6, z);
    g.server_world.focus = focus;
    g.join(&loaded, id, focus);
    g.step(30);

    // (the client's blast and dig: its commands go to the server, nothing is carved on the client before the server's crater comes)
    let (_, cw) = &mut g.clients[0];
    let before = cw.terrain.crater_field.len();
    cw.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.8, force: 70.0, ignite: false, seed: 31 });
    cw.apply_command(Command::Dig { center: DVec3::new(x + 2.5, y, z), radius_m: 0.4, material: None });
    assert_eq!(g.clients[0].1.terrain.crater_field.len(), before, "the client carved nothing itself");
    let steps = g.settle(1200);
    println!("grains {} blasts {}", g.server_world.granular.grains.len(), g.server_world.terrain.active_blasts.len());
    println!("blast carved and grains down in {steps} steps; server stats {:?}", g.server.stats);
    assert!(g.server_world.terrain.crater_field.len() > before, "the server's crater");
    assert_eq!(g.clients[0].1.terrain.crater_field.len(), g.server_world.terrain.crater_field.len(), "the client got the craters");
    assert!(g.server.stats.commands >= 2, "the commands reached the server");

    let (bad, shared) = differing_columns(&g.server_world, &g.clients[0].1);
    println!("columns shared {shared}, differing {}: {:?}", bad.len(), &bad[..bad.len().min(12)]);
    assert!(shared > 20, "columns shared: {shared}");
    for (key, _) in bad.iter().take(4) {
        let (sa, ca) = (column_cells(&g.server_world, *key), column_cells(&g.clients[0].1, *key));
        let scol = &g.server_world.terrain.columns[key];
        let ccol = &g.clients[0].1.terrain.columns[key];
        println!("column {key:?}: server base {} dims {}, client base {} dims {}", scol.y_min_cm, scol.volume.dims.y, ccol.y_min_cm, ccol.volume.dims.y);
        let by0 = scol.y_min_cm.div_euclid(16);
        for (at, cells) in &sa {
            if ca.get(at) != Some(cells) {
                let k = BrickKey::new(at[0] as u32, (at[1] - by0) as u32, at[2] as u32);
                let n = |c: &Vec<u8>| c.iter().filter(|&&m| m != 0).count();
                let diff = ca.get(at).map(|c| c.iter().zip(cells).filter(|(a, b)| a != b).count());
                println!("  {at:?}: server {} cells (edited {}), client {:?} cells, differing {:?}", n(cells), scol.edited_bricks.contains(&k), ca.get(at).map(n), diff);
            }
        }
        for at in ca.keys().filter(|a| !sa.contains_key(*a)) {
            println!("  {at:?}: only the client's");
        }
    }
    assert!(bad.is_empty(), "columns differ: {bad:?}");
    assert_eq!(g.clients[0].1.static_view_problem(), None, "the mirror's static matter");

    // (a client that arrives later: the craters and the edited bricks, the same cells)
    g.join(&loaded, id, focus);
    g.step(90);
    // (its renderer told of the crater's bricks and the edited ones: it was never there when they were carved)
    let edits = g.clients[1].1.take_terrain_edits();
    let near = edits.iter().filter(|(b, _)| {
        let o = g.clients[1].1.terrain.origin;
        let p = o + DVec3::new(f64::from(b[0]) * 0.16, f64::from(b[1]) * 0.16, f64::from(b[2]) * 0.16);
        DVec3::new(p.x - x, 0.0, p.z - z).length() < 1.5
    });
    let near = near.count();
    println!("late client: {} bricks to draw, {near} of them within 1.5 m of the blast", edits.len());
    assert!(near > 50, "the late client draws the crater: {near} bricks near it");
    let (bad, shared) = differing_columns(&g.server_world, &g.clients[1].1);
    println!("late client: columns shared {shared}, differing {}: {:?}", bad.len(), &bad[..bad.len().min(12)]);
    assert!(shared > 20 && bad.is_empty(), "the late client's columns: {shared} shared, {bad:?} differ");
    let c = &g.clients[1].0;
    println!("late client received {:?}", c.stats);
    assert_eq!(c.players.len(), 2, "two players: {:?}", c.players);
}

#[test]
fn a_crater_and_a_wall_show_from_afar() {
    let id = "test-vehicles";
    let Some(loaded) = common::scene(id) else { return };
    let mut g = common::Game::new(&loaded, id);
    let at = g.server_world.focus;
    // (one player 400 m away, who keeps the ground loaded there by standing at it)
    g.join(&loaded, id, at + glam::DVec3::new(0.0, 0.0, 400.0));
    g.join(&loaded, id, at);
    g.step(30);
    let y = g.server_world.terrain.ground_height_m(at.x, at.z);
    let center = glam::DVec3::new(at.x, y, at.z);
    g.clients[1].1.apply_command(tp_world::Command::Explode { center, radius_m: 1.5, force: 1600.0, ignite: false, seed: 4 });
    let stone = g.server_world.palette.material_index("stone").unwrap();
    let wall = tp_world::ModifyShape::Box { min: [at.x + 3.0, y - 0.2, at.z - 2.0], max: [at.x + 3.4, y + 2.4, at.z + 2.0] };
    let (op, undo) = (tp_world::ModifyOp::Add, tp_world::UndoMode::Live);
    g.clients[1].1.apply_command(tp_world::Command::ModifyVolume { shape: wall, op, material: stone, only_materials: None, undo, targets: None });
    g.settle(1200);
    g.step(420);
    let (held, missing) = far_bricks(&g.server_world, &g.clients[0].1, at, 400.0);
    println!("the far one holds {held} bricks of it, unloaded there; not as the server's: {missing:?}");
    assert!(held > 500 && missing.is_empty(), "{held}, {missing:?}");
    assert_eq!(g.clients[0].1.terrain.crater_field.list.len(), g.server_world.terrain.crater_field.list.len());
}

/// The server's edited bricks within 10 m of `at` that `far`, `away` metres off and without those columns loaded, keeps the same, in the
/// columns edited enough to show from there (60 m a brick's side: `server.rs`, with a margin for where it looks); and where some are not.
fn far_bricks(server: &tp_world::VoxelWorld, far: &tp_world::VoxelWorld, at: glam::DVec3, away: f64) -> (usize, Vec<((i32, i32), usize)>) {
    let least = ((away + 10.0) / 60.0).powi(2);
    let (mut held, mut missing) = (0, Vec::new());
    for (key, c) in &server.terrain.columns {
        let center = c.world_origin() + glam::DVec3::new(0.32, 0.0, 0.32);
        if (c.edited_bricks.len() as f64) < least || (center.x - at.x).hypot(center.z - at.z) > 10.0 {
            continue;
        }
        let same = far_column(far, *key, c);
        held += same;
        if same < c.edited_bricks.len() {
            missing.push((*key, c.edited_bricks.len() - same));
        }
    }
    (held, missing)
}

fn far_column(far: &tp_world::VoxelWorld, key: (i32, i32), c: &tp_world::terrain_stream::TerrainColumn) -> usize {
    let Some(kept) = far.terrain.stored.get(&key) else { return 0 };
    let by0 = c.y_min_cm.div_euclid(16);
    let same = |k: &BrickKey| {
        let [x, y, z] = k.coords();
        let runs = tp_voxel::encode_brick_vec(&c.volume.brick_data(*k));
        kept.bricks.iter().any(|b| b.at == [x as i32, by0 + y as i32, z as i32] && b.runs == runs)
    };
    c.edited_bricks.iter().filter(|k| same(k)).count()
}

#[test]
fn a_player_gone_far_and_back_finds_what_changed_behind_it() {
    let id = "test-vehicles";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    let at = g.server_world.focus;
    g.join(&loaded, id, at);
    g.join(&loaded, id, at);
    g.step(30);
    let ground = DVec3::new(at.x, g.server_world.terrain.ground_height_m(at.x, at.z), at.z);
    let dig = |g: &mut Game, who: usize, x: f64, z: f64| {
        let center = ground + DVec3::new(x, 0.0, z);
        g.clients[who].1.apply_command(Command::Dig { center, radius_m: 0.6, material: None });
    };
    // (a hole it made itself before it left: those columns were sent it change by change)
    dig(&mut g, 0, 1.0, 1.0);
    g.settle(1200);
    // how far it goes, the steps between the last change and its return: told from afar once quiet, then nothing more due; back before it
    // was quiet; past what shows from afar
    for (round, (away, rest)) in [(300.0, 420), (300.0, 20), (1200.0, 420)].into_iter().enumerate() {
        g.clients[0].1.focus = at + DVec3::new(0.0, 0.0, away);
        g.step(180);
        assert!(!g.clients[0].1.terrain.columns.contains_key(&g.server_world.terrain.col_coords(at.x, at.z)), "it left");
        let x = round as f64 * 0.9;
        dig(&mut g, 1, 1.3 + x, 1.2);
        dig(&mut g, 1, -2.0 - x, 0.5);
        let center = ground + DVec3::new(4.0 + x, 0.0, -3.0);
        g.clients[1].1.apply_command(Command::Explode { center, radius_m: 0.8, force: 90.0, ignite: false, seed: 7 + round as u64 as u32 });
        if rest > 100 {
            g.settle(1200);
        }
        g.step(rest);
        if round == 0 {
            let (held, missing) = far_bricks(&g.server_world, &g.clients[0].1, at, away);
            println!("from {away} m: {held} bricks held, not as the server's {missing:?}");
            assert!(held > 200 && missing.is_empty(), "{held}, {missing:?}");
        }
        g.clients[0].1.focus = at;
        let start = std::time::Instant::now();
        while g.clients[0].1.terrain.columns.len() < 400 || start.elapsed().as_secs_f64() < 1.0 {
            assert!(start.elapsed().as_secs() < 60, "{} columns only", g.clients[0].1.terrain.columns.len());
            g.step(1);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        g.settle(1200);
        g.step(30);
        for i in 0..2 {
            let (bad, shared) = differing_columns(&g.server_world, &g.clients[i].1);
            println!("round {round} ({away} m, {rest} steps), client {i}: {shared} columns shared, {} differ", bad.len());
            assert!(shared > 300, "{shared}");
            assert!(bad.is_empty(), "round {round}, client {i}: {}", explain(&g.server_world, &g.clients[i].1, &bad));
        }
    }
}
