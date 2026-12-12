//! Soft matter with others: hit, held and dug by a client, its deformation the server's on every screen, sent once when it rests.

mod common;

use common::{Game, scene};
use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{Command, VoxelWorld};

fn named(w: &VoxelWorld, name: &str) -> ObjectId {
    w.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id).expect("there")
}

fn middle(w: &VoxelWorld, name: &str) -> DVec3 {
    let o = &w.objects[named(w, name)];
    o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005)
}

fn lattice(w: &VoxelWorld, name: &str) -> Vec<DVec3> {
    let s = w.objects[named(w, name)].soft.as_ref().expect("soft");
    s.nodes.iter().filter(|n| n.mass > 0.0).map(|n| n.p - n.rest).collect()
}

fn largest(l: &[DVec3]) -> f64 {
    l.iter().map(|d| d.length()).fold(0.0, f64::max)
}

#[test]
fn a_soft_block_hit_held_and_dug_by_a_client_deforms_alike_everywhere() {
    let id = "lab";
    let Some(loaded) = scene(id) else { return };
    let mut g = Game::new(&loaded, id);
    g.server_world.focus = DVec3::new(0.0, 1.0, 1.0);
    for _ in 0..2 {
        g.join(&loaded, id, DVec3::new(0.0, 1.5, 1.5));
    }
    // (dropped on the table: squashed by its landing, then at rest)
    let mut squashed: f64 = 0.0;
    for _ in 0..240 {
        g.step(1);
        squashed = squashed.max(largest(&lattice(&g.server_world, "rubber")));
    }
    println!("landed: {:.1} mm at most, {:.1} mm at rest", squashed * 1000.0, largest(&lattice(&g.server_world, "rubber")) * 1000.0);
    g.step(180);
    let o = named(&g.server_world, "rubber");
    let body = g.server_world.objects[o].body.unwrap();
    assert!(g.server_world.physics.bodies[body].is_sleeping(), "asleep once calm");
    let same = |g: &Game, what: &str| {
        let server = lattice(&g.server_world, "rubber");
        for (i, (_, w)) in g.clients.iter().enumerate() {
            let mine = lattice(w, "rubber");
            assert_eq!(mine.len(), server.len(), "{what}: client {i}");
            let off = mine.iter().zip(&server).map(|(a, b)| a.distance(*b)).fold(0.0, f64::max);
            assert!(off < 0.0021, "{what}: client {i} {:.2} mm off", off * 1000.0);
        }
    };
    same(&g, "at rest");
    // (at rest nothing more is sent of it)
    let before = g.server.stats.bytes_by_section.get(&tp_net::protocol::server_tag::SOFT).copied().unwrap_or(0);
    g.step(60);
    let after = g.server.stats.bytes_by_section.get(&tp_net::protocol::server_tag::SOFT).copied().unwrap_or(0);
    assert!(after - before < 200, "{} bytes at rest", after - before);
    // (hit by a client's bullet: dented there, then back)
    let top = {
        let o = &g.clients[0].1.objects[named(&g.clients[0].1, "rubber")];
        o.position + o.rotation * (o.volume.dims.as_dvec3() * DVec3::new(0.005, 0.01, 0.005))
    };
    let object = named(&g.clients[0].1, "rubber");
    g.clients[0].1.apply_command(Command::Push { object, impulse: DVec3::new(0.0, -60.0, 0.0), point: Some(top) });
    let (mut dent, mut seen) = (0.0f64, 0.0f64);
    for _ in 0..40 {
        g.step(1);
        dent = dent.max(largest(&lattice(&g.server_world, "rubber")));
        seen = seen.max(largest(&lattice(&g.clients[1].1, "rubber")));
    }
    println!("hit: {:.1} mm on the server, {:.1} mm on the other's screen", dent * 1000.0, seen * 1000.0);
    assert!(dent > 0.004, "dented: {dent}");
    assert!(seen > dent * 0.6, "seen dented: {seen} of {dent}");
    // (held by one client, refused to the other)
    g.step(120);
    let local = DVec3::new(0.18, 0.3, 0.17);
    let was = middle(&g.server_world, "rubber");
    println!("it lies at {was:?}");
    let top = { let o = &g.clients[0].1.objects[object]; o.position + o.rotation * local };
    g.clients[0].1.apply_command(Command::GrabStart { object, local_point: local, target: top + DVec3::Y * 0.3, max_force: 900.0 });
    g.step(30);
    let other = named(&g.clients[1].1, "rubber");
    g.clients[1].1.apply_command(Command::GrabStart { object: other, local_point: local, target: top, max_force: 900.0 });
    g.step(90);
    assert!(g.clients[1].0.replies.iter().any(|r| r.1.contains("Another player holds it")), "{:?}", g.clients[1].0.replies);
    let (sy, cy) = (middle(&g.server_world, "rubber"), middle(&g.clients[1].1, "rubber"));
    println!("held: {sy:?}, the other sees {cy:?}");
    assert!(sy.y > was.y + 0.1, "lifted: {was} to {sy}");
    assert!(sy.distance(cy) < 0.03, "seen lifted: {cy}");
    g.clients[0].1.apply_command(Command::GrabRelease);
    g.step(300);
    // (dug: the same cells, its lattice with them)
    let o = named(&g.clients[0].1, "rubber");
    let at = { let o = &g.clients[0].1.objects[o]; o.position + o.rotation * DVec3::new(0.05, 0.3, 0.05) };
    let cells = g.server_world.objects[named(&g.server_world, "rubber")].volume.solid_count;
    g.clients[0].1.apply_command(Command::Dig { center: at, radius_m: 0.12, material: None });
    g.step(240);
    let left = g.server_world.objects[named(&g.server_world, "rubber")].volume.solid_count;
    assert!(left < cells, "dug");
    for (_, w) in &g.clients {
        assert_eq!(w.objects[named(w, "rubber")].volume.solid_count, left);
    }
    let s = &g.server_world.objects[named(&g.server_world, "rubber")];
    let mass = s.body.and_then(|h| g.server_world.physics.bodies.get(h)).map(|b| f64::from(b.mass())).unwrap();
    let nodes: f64 = s.soft.as_ref().unwrap().nodes.iter().map(|n| n.mass).sum();
    assert!((mass - nodes).abs() < 1e-3 * nodes, "its body's mass its cells': {mass} against {nodes}");
    same(&g, "dug");
}
