//! The relief displaced in volume is never sent: a server's world and its clients' make the same columns, cell for cell, then carve the same
//! craters in them.

mod common;

use common::{Game, differing_columns, explain, scene};
use glam::DVec3;
use tp_world::Command;

#[test]
fn cliffs_are_the_same_for_the_server_and_its_clients() {
    let id = "test-cliffs";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    // (on the cliff's side: 15 m from the shore, the sea 12 m below)
    let at = DVec3::new(15.0, g.server_world.terrain.ground_height_m(15.0, 2.0) + 1.6, 2.0);
    g.server_world.focus = at;
    for _ in 0..2 {
        g.join(&loaded, id, at);
    }
    g.step(30);
    let shared = |g: &Game| {
        let mut least = usize::MAX;
        for (k, (_, w)) in g.clients.iter().enumerate() {
            let (bad, n) = differing_columns(&g.server_world, w);
            assert!(bad.is_empty(), "client {k}: {} of {n} columns differ\n{}", bad.len(), explain(&g.server_world, w, &bad));
            least = least.min(n);
        }
        least
    };
    assert!(shared(&g) > 200, "{} columns", shared(&g));
    let wall = g.server_world.raycast(at + DVec3::Y * 4.0, DVec3::NEG_Y, 12.0).expect("the cliff").point;
    g.clients[0].1.apply_command(Command::Explode { center: wall, radius_m: 0.6, force: 1600.0, ignite: false, seed: 5 });
    g.settle(600);
    shared(&g);
}
