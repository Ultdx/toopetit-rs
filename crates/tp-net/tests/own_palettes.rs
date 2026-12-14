//! Models whose palette is their own (`docs/architecture/palette.md`), on a server, for a client there from the start, for one who comes after,
//! and once the world is saved and opened again: the same cells, painted the same.

mod common;

use common::{Game, scene};
use glam::{DVec3, IVec3};
use tp_net::MemoryStore;
use tp_physics::ObjectId;
use tp_scene::FsAssetSource;
use tp_scene::models::read_scene_model;
use tp_world::{Command, VoxelWorld};

const ID: &str = "test-palettes";

fn named(w: &VoxelWorld, name: &str) -> Option<ObjectId> {
    w.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id)
}

/// What each painted object of `w` shows, whatever its name: its model, its part, its corner there, a sum of its cells and their colours.
fn shown(w: &VoxelWorld) -> Vec<(String, Option<usize>, [i32; 3], u64, u64)> {
    let mut out: Vec<_> = w
        .objects
        .values()
        .filter(|o| o.volume.solid_count > 0)
        .filter_map(|o| {
            let p = o.volume.paint.as_ref()?;
            let mut sum = 0u64;
            o.volume.each(|x, y, z, m| {
                let l = o.look_at(&w.palette, IVec3::new(x, y, z)).unwrap();
                let colour = l.color.iter().fold(u64::from(m), |h, c| h.wrapping_mul(1_000_003) ^ c.to_bits());
                sum = sum.wrapping_add(colour.wrapping_mul((x + 1024 * (y + 1024 * z)) as u64 | 1));
            });
            Some((p.colours.palette().to_string(), p.colours.part(), p.at.to_array(), o.volume.solid_count, sum))
        })
        .collect();
    out.sort();
    out
}

#[test]
fn painted_the_same_for_everyone_and_after_a_save() {
    let Some(loaded) = scene(ID) else { return };
    let store = MemoryStore::default();
    let (mut g, mut saver, _) = Game::open(&loaded, ID, &store);
    g.join(&loaded, ID, DVec3::new(0.0, 1.0, 4.0));
    g.step(30);
    let before = shown(&g.server_world);
    assert_eq!(shown(&g.clients[0].1), before);

    // The statue blown up, a head cut through, an arm off.
    let w = &mut g.server_world;
    let (lo, hi) = w.objects[named(w, "statue").unwrap()].world_aabb();
    let middle = (lo + hi) * 0.5;
    w.apply_command(Command::Explode { center: middle, radius_m: 0.45, force: 700.0, ignite: false, seed: 3 });
    let head = named(w, "p-checked/head").unwrap();
    let d = w.objects[head].volume.dims;
    let cut: Vec<IVec3> = (0..d.x * d.z).map(|i| IVec3::new(i % d.x, d.y / 2, i / d.x)).collect();
    assert!(w.take_cells(head, &cut) > 100);
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor/v1", "id": "p-crimson", "sever": "foreArmL" })));
    g.step(150);
    g.settle(600);
    let now = shown(&g.server_world);
    assert!(now.len() > before.len(), "{} painted objects, then {}", before.len(), now.len());
    assert_ne!(now, before);
    assert_eq!(shown(&g.clients[0].1), now);

    // One who comes after.
    g.join(&loaded, ID, DVec3::new(0.0, 1.0, 4.0));
    g.step(120);
    assert_eq!(shown(&g.clients[1].1), shown(&g.server_world));
    assert!(g.clients.iter().all(|c| c.0.problem.is_none()));

    // Saved, opened again, joined.
    let now = shown(&g.server_world);
    g.save(&mut saver);
    drop(g);
    let (mut g, _, problems) = Game::open(&loaded, ID, &store);
    assert!(problems.is_empty(), "{problems:?}");
    assert_eq!(shown(&g.server_world), now);
    g.join(&loaded, ID, DVec3::new(0.0, 1.0, 4.0));
    g.step(120);
    assert_eq!(shown(&g.clients[0].1), shown(&g.server_world));
}

#[test]
fn a_model_added_while_the_world_runs_reaches_one_who_lacks_it() {
    let Some(loaded) = scene(ID) else { return };
    let mut g = Game::new(&loaded, ID);
    g.join(&loaded, ID, DVec3::new(0.0, 1.0, 4.0));
    let source = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut model = read_scene_model("test-models", "human", &source).unwrap().unwrap();
    // (known by another name than the scene's own `human`: the client's computer has no such model)
    model.id = "stranger".into();
    let w = &mut g.server_world;
    assert!(w.add_model(&model).unwrap());
    assert_eq!(w.palette.len(), 237);
    w.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-spawn/v1", "id": "newcomer", "model": "stranger", "position": [3, 0, 3] })));
    g.step(200);
    let c = &g.clients[0].1;
    assert!(c.knows_model("stranger"));
    assert_eq!(c.palette.own().len(), 12);
    assert!(shown(c).iter().filter(|s| s.0 == "stranger").count() >= 10);
    assert_eq!(shown(c), shown(&g.server_world));
}
