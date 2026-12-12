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
