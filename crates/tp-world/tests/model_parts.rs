//! The actors of a model share its parts' cells (`tp_world::ModelParts`): made once, at the first or ahead of it, copied for the one that is written.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use tp_scene::FsAssetSource;
use tp_scene::models::{AddedModel, read_scene_model};
use tp_voxel::{LookDraft, LookSpec, MaterialRef, Palette, SparseVolume};
use tp_world::{Command, CommandOutcome, FIXED_DT, ModelParts, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn human() -> AddedModel {
    read_scene_model("test-models", "human", &FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")))).unwrap().unwrap()
}

fn spawn(w: &mut VoxelWorld, id: &str, x: f64) -> f64 {
    let t = Instant::now();
    let c = json!({ "type": "actor-spawn/v1", "id": id, "model": "human", "position": [x, 0, 0] });
    let r = w.apply_command(Command::ModelActor(c));
    assert!(matches!(r, CommandOutcome::Ok), "{r:?}");
    t.elapsed().as_secs_f64() * 1000.0
}

/// The cells of `actor`'s parts, in its model's order.
fn parts(w: &VoxelWorld, actor: &str) -> Vec<Arc<SparseVolume>> {
    let a = w.model_actors.list.iter().find(|a| a.id == actor).unwrap();
    a.parts.iter().map(|&o| Arc::clone(&w.objects[o].volume)).collect()
}

fn cells(v: &SparseVolume) -> Vec<(i32, i32, i32, u8)> {
    let mut out = Vec::new();
    v.each(|x, y, z, m| out.push((x, y, z, m)));
    out
}

#[test]
fn the_actors_of_a_model_share_its_parts() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    assert!(w.add_model(&human()).unwrap());
    let (first, second) = (spawn(&mut w, "a", 0.0), spawn(&mut w, "b", 3.0));
    let (a, b) = (parts(&w, "a"), parts(&w, "b"));
    println!("{} parts: {first:.2} ms for the first, {second:.2} for the second", a.len());
    assert!(a.len() > 5 && a.iter().zip(&b).all(|(a, b)| Arc::ptr_eq(a, b)), "the same cells");
    let mass = |w: &VoxelWorld, k: usize| w.model_actors.list[k].parts.iter().map(|&o| w.objects[o].mass).collect::<Vec<_>>();
    assert!(mass(&w, 0) == mass(&w, 1) && mass(&w, 0).iter().all(|m| *m > 0.0));
    for _ in 0..30 {
        w.step(FIXED_DT);
    }

    // One is cut into: the other keeps its cells, and so does the next to appear.
    let whole: Vec<_> = a.iter().map(|v| cells(v)).collect();
    let o = w.model_actors.list[0].parts[0];
    let middle = w.objects[o].position + w.objects[o].rotation * (w.objects[o].volume.dims.as_dvec3() * 0.005);
    let r = w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Sphere { center: middle.to_array(), radius_m: 0.08 },
        op: ModifyOp::Remove,
        material: 0,
        targets: None,
        only_materials: None,
        undo: UndoMode::None,
    });
    assert!(matches!(&r, CommandOutcome::Modify(m) if m.cells_changed > 100), "{r:?}");
    let _ = spawn(&mut w, "c", 6.0);
    let (hurt, b, c) = (parts(&w, "a"), parts(&w, "b"), parts(&w, "c"));
    assert!(hurt.iter().zip(&whole).any(|(v, was)| cells(v) != *was), "the one that was cut");
    for other in [b, c] {
        assert!(other.iter().zip(&whole).all(|(v, was)| cells(v) == *was), "the others are whole");
    }

    // Limp, then up again: whole, as its model is, its parts not made again.
    let act = |w: &mut VoxelWorld, c: serde_json::Value| {
        let t = Instant::now();
        let r = w.apply_command(Command::ModelActor(c));
        assert!(matches!(r, CommandOutcome::Ok), "{r:?}");
        t.elapsed().as_secs_f64() * 1000.0
    };
    act(&mut w, json!({ "type": "actor/v1", "id": "a", "ragdoll": true }));
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    let ms = act(&mut w, json!({ "type": "actor/v1", "id": "a", "stand": { "blend": 0.3 } }));
    println!("up again in {ms:.2} ms");
    let of = |id: &str| w.model_actors.list.iter().find(|a| a.id == id).unwrap().parts.iter().map(|&o| w.objects[o].mass).collect::<Vec<_>>();
    assert!(parts(&w, "a").iter().zip(&parts(&w, "b")).all(|(a, b)| Arc::ptr_eq(a, b)) && of("a") == of("b"));
}

#[test]
fn a_models_parts_are_made_ahead_of_its_first_actor() {
    let model = human();
    let mut w = VoxelWorld::new_empty(Palette::new());
    assert!(w.prepare_model("human").is_err());
    assert!(w.add_model(&model).unwrap());
    // (on another thread, the world going on)
    let (data, palette) = (Arc::clone(&w.model_actors.model_data["human"]), w.palette.clone());
    let made = std::thread::spawn(move || ModelParts::of(&data, &palette).unwrap()).join().unwrap();
    w.model_actors.keep_parts("human", made);
    let ms = spawn(&mut w, "a", 0.0);
    println!("made ahead: {ms:.2} ms for the first");

    // (as they are made in a world that had none ahead)
    let mut other = VoxelWorld::new_empty(Palette::new());
    assert!(other.add_model(&model).unwrap());
    let _ = spawn(&mut other, "a", 0.0);
    let (a, b) = (parts(&w, "a"), parts(&other, "a"));
    assert!(a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| cells(a) == cells(b)));

    // Those of other colours are not taken: made with a palette whose entries are elsewhere, they are made again.
    let mut p = Palette::new();
    for k in 0..7 {
        p.define_paint(MaterialRef::Id("stone"), LookSpec::Inline(LookDraft::color([0.1 * f64::from(k), 0.4, 0.4])), Some(&format!("s-{k}"))).unwrap();
    }
    let mut shifted = VoxelWorld::new_empty(p);
    assert!(shifted.add_model(&model).unwrap());
    let theirs = ModelParts::of(&shifted.model_actors.model_data["human"], &w.palette).unwrap();
    shifted.model_actors.keep_parts("human", theirs);
    let _ = spawn(&mut shifted, "a", 0.0);
    let own = |w: &VoxelWorld, v: &SparseVolume| cells(v).iter().map(|c| w.palette.material(c.3).unwrap().id.clone()).collect::<Vec<_>>();
    let c = parts(&shifted, "a");
    assert!(a.iter().zip(&c).all(|(a, c)| own(&w, a) == own(&shifted, c)), "the entries of its own world");
    assert_ne!(cells(&a[0]), cells(&c[0]), "the two palettes differ");
}
