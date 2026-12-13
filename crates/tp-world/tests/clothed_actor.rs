//! A character's cloth is an appearance alone (`tp_scene::models::cloth`): the world has no object of it, no ray, blow or limp body meets it, a
//! save and another machine are told of the model only.

use std::path::Path;

use glam::DVec3;
use serde_json::json;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld, WorldHitTarget};

fn world() -> VoxelWorld {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-cloth", &FsAssetSource::new(dir)).unwrap());
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    w
}

#[test]
fn no_object_of_the_world_is_cloth() {
    let w = world();
    let a = w.model_actors.list.iter().find(|a| a.id == "walker").unwrap();
    assert_eq!(a.data.garments.len(), 2);
    assert_eq!((a.parts.len(), a.data.parts.len()), (11, 11));
    assert!(w.objects.iter().all(|(_, o)| !o.name.ends_with("/skirt") && !o.name.ends_with("/cape")));
}

/// A shot through the cape, between the arms and the legs: it goes on to the ground behind, as if it were not there.
#[test]
fn no_ray_meets_it() {
    let w = world();
    let a = w.model_actors.list.iter().find(|a| a.id == "crouched").unwrap();
    let back = a.data.parts.iter().position(|p| p.name == "spine1").unwrap();
    let cape = &a.data.garments.iter().find(|g| g.cells.name == "cape").unwrap().cells;
    // (the middle of the cape's foot, as the part that carries it has it: in the open, behind the legs)
    let o = &w.objects[a.parts[back]];
    let lo = a.data.parts[back].lo;
    let mut met = 0;
    for x in [0.2, 0.35, 0.5, 0.65, 0.8] {
        let c = [cape.lo[0] as f64 + x * cape.dims[0] as f64, (cape.lo[1] + 4) as f64, cape.lo[2] as f64];
        let p = o.position + o.rotation * (DVec3::new(c[0] - lo[0] as f64, c[1] - lo[1] as f64, c[2] - lo[2] as f64) * 0.01);
        for way in [DVec3::X, DVec3::Z, DVec3::new(0.7, -0.7, 0.0)] {
            let hit = w.raycast(p - way * 0.02, way, 0.04);
            met += usize::from(hit.is_some_and(|h| !matches!(h.target, WorldHitTarget::Terrain { .. })));
        }
    }
    assert_eq!(met, 0, "something of it is met");
}

/// Limp, struck, up again: what it wears changes nothing of it.
#[test]
fn a_dressed_actor_falls_as_one_undressed() {
    let mut w = world();
    let count = w.objects.iter().count();
    let r = w.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": "walker", "ragdoll": true, "impulse": [0, 20, 60] })));
    assert!(matches!(r, CommandOutcome::Ok), "{r:?}");
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    let a = w.model_actors.list.iter().find(|a| a.id == "walker").unwrap();
    assert!(a.limp.iter().all(|&l| l) && a.cut.iter().all(|&c| !c));
    assert_eq!(w.objects.iter().count(), count, "no piece of it on the ground");
}
