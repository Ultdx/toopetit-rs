//! The plants of `test-plants` (sizes, tints, leaning, what one goes through) are the same on a server and at its clients without a word
//! sent of them; one dug, one felled, one blasted are the same for who was there, who comes later, and once the world is saved and opened again.

mod common;

use std::collections::BTreeMap;

use common::{Game, scene};
use glam::DVec3;
use tp_world::{Command, VoxelWorld};

/// The plants of a world that are as they grew: by name, their pose, box, cells, and whether one goes through.
fn grown(w: &VoxelWorld) -> BTreeMap<String, (DVec3, glam::DQuat, glam::IVec3, u64, bool)> {
    let all = w.objects.values().filter(|o| o.scatter.is_some_and(|s| s.intact(o)));
    all.map(|o| (o.name.clone(), (o.position, o.rotation, o.volume.dims, o.volume.fnv1a_hash(), o.lets_through()))).collect()
}

/// Those that were changed: their cells, and whether one goes through.
fn changed(w: &VoxelWorld) -> BTreeMap<String, (u64, bool)> {
    let all = w.objects.values().filter(|o| o.scatter.is_some_and(|s| !s.intact(o)));
    all.map(|o| (o.name.clone(), (o.volume.solid_count, o.lets_through()))).collect()
}

/// Steps until the plants about the first client are there for it and for the server (their columns made by threads of their own, for as long as those take: on a busy machine
/// 2,400 steps went by before half of them were there).
fn come(g: &mut Game) {
    let begun = std::time::Instant::now();
    while begun.elapsed().as_secs() < 120 {
        g.step(60);
        let n = grown(&g.server_world).len();
        if n > 120 && grown(&g.clients[0].1).len() >= n {
            return;
        }
    }
}

#[test]
fn plants_are_the_same_for_everyone_and_kept() {
    let id = "test-plants";
    let Some(loaded) = scene(id) else { return };
    let store = tp_net::MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, id, &store);
    // (where the wood thins out into the heath: bushes, pines, and grass laid along the slope)
    let at = DVec3::new(-20.0, g.server_world.terrain.ground_height_m(-20.0, -40.0) + 1.6, -40.0);
    g.server_world.focus = at;
    g.join(&loaded, id, at);
    come(&mut g);
    let same = |a: &VoxelWorld, b: &VoxelWorld, who: &str| {
        let (a, b) = (grown(a), grown(b));
        let shared: Vec<&String> = a.keys().filter(|n| b.contains_key(*n)).collect();
        for n in &shared {
            assert_eq!(a[*n], b[*n], "{who}: {n}");
        }
        shared.len()
    };
    let n = same(&g.server_world, &g.clients[0].1, "a client");
    let leaning = grown(&g.server_world).values().filter(|p| p.1.x != 0.0).count();
    let sizes: std::collections::BTreeSet<_> = grown(&g.server_world).iter().filter(|p| p.0.contains(":mastic:")).map(|p| p.1.2.to_array()).collect();
    println!("{n} plants alike, {leaning} leaning, bushes of {} sizes", sizes.len());
    assert!(n > 60 && leaning > 10 && sizes.len() > 3);

    // (the client digs one bush, blasts another, fells a pine)
    let near = |w: &VoxelWorld, rule: &str, k: usize| {
        let mut all: Vec<(String, DVec3, f64)> = w
            .objects
            .values()
            .filter(|o| o.scatter.is_some_and(|s| s.intact(o)) && o.name.contains(rule))
            .map(|o| {
                let d = o.volume.dims.as_dvec3() * 0.005;
                (o.name.clone(), o.position + o.rotation * DVec3::new(d.x, 0.0, d.z), 2.0 * d.y)
            })
            .collect();
        all.sort_by(|a, b| a.1.distance(at).total_cmp(&b.1.distance(at)));
        all.swap_remove(k)
    };
    let (dug, blasted, felled) = (near(&g.clients[0].1, ":mastic:", 0), near(&g.clients[0].1, ":mastic:", 6), near(&g.clients[0].1, ":pine:", 0));
    let w = &mut g.clients[0].1;
    w.apply_command(Command::Dig { center: dug.1 + DVec3::Y * 0.6 * dug.2, radius_m: 0.18, material: None });
    w.apply_command(Command::Explode { center: blasted.1 + DVec3::Y * 0.3, radius_m: 0.4, force: 700.0, ignite: false, seed: 4 });
    w.apply_command(Command::Dig { center: felled.1 + DVec3::Y * 0.8, radius_m: 0.3, material: None });
    g.settle(900);
    g.step(300);
    let server = changed(&g.server_world);
    assert!(server.contains_key(&dug.0) && server.len() >= 2, "{:?}", server.keys());
    assert!(server[&dug.0].1, "what is left of a bush still lets one through");
    let agree = |g: &Game, w: &VoxelWorld, who: &str| {
        let (a, b) = (changed(&g.server_world), changed(w));
        for (n, o) in &a {
            assert_eq!(b.get(n), Some(o), "{who}: {n}");
        }
        same(&g.server_world, w, who);
    };
    agree(&g, &g.clients[0].1, "who was there");
    g.join(&loaded, id, at);
    g.step(900);
    agree(&g, &g.clients[1].1, "who comes later");

    // (saved, and opened by another process)
    g.save(&mut saver);
    let before = changed(&g.server_world);
    let all = grown(&g.server_world);
    let (mut g, ..) = Game::open(&loaded, id, &store);
    g.server_world.focus = at;
    g.join(&loaded, id, at);
    come(&mut g);
    for (n, o) in &before {
        assert_eq!(changed(&g.server_world).get(n), Some(o), "opened again: {n}");
    }
    agree(&g, &g.clients[0].1, "who comes to it then");
    let again = grown(&g.server_world);
    assert!(again.iter().filter(|(n, p)| all.get(*n) == Some(*p)).count() > 60);
    assert!(before.keys().all(|n| !again.contains_key(n)));
}
