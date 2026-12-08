//! A regional object's island searches in the world (`regional.rs`, `split_regional`): bounded (`detachedIslands(…, limit)`), reading its
//! bricks as they are generated. On `test-castle`'s keep: a shell cut around a small block of its wall cuts that block off (it falls, the
//! keep stays); a dig of thousands of cells is not searched (`islandsSkipped`: more seeds than an eighth of `world.regionalIslands`).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_physics::ObjectId;
use tp_world::{Command, ModifyOp, ModifyShape, UndoMode, VoxelWorld, WorldHitTarget};

const FIXED_DT: f64 = 1.0 / 60.0;

fn castle() -> Option<(VoxelWorld, ObjectId)> {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let loaded = load_scene("test-castle", &FsAssetSource::new(scenes)).unwrap();
    let w = VoxelWorld::from_loaded_scene(&loaded);
    let keep = w.objects.iter().find(|(_, o)| o.name == "keep-stones").map(|(id, _)| id).unwrap();
    Some((w, keep))
}

/// A point 6 cm inside the keep's wall at mid-height, its face's normal (a ray from outside toward its middle).
fn in_wall(w: &mut VoxelWorld, keep: ObjectId) -> DVec3 {
    let (lo, hi) = w.objects[keep].world_aabb();
    let mid = (lo + hi) * 0.5;
    let from = DVec3::new(lo.x - 3.0, mid.y, mid.z);
    let hit = w.raycast(from, DVec3::X, 20.0).expect("the keep's wall");
    assert!(matches!(hit.target, WorldHitTarget::StaticObject(id) if id == keep), "{:?}", hit.target);
    hit.point + DVec3::X * 0.06
}

fn remove_box(w: &mut VoxelWorld, lo: DVec3, hi: DVec3) {
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: lo.to_array(), max: hi.to_array() },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::None,
        targets: None,
    });
}

fn cell(w: &VoxelWorld, keep: ObjectId, p: DVec3) -> u8 {
    let o = &w.objects[keep];
    let l = o.rotation.conjugate() * (p - o.position) * 100.0;
    o.volume.get(l.x.floor() as i32, l.y.floor() as i32, l.z.floor() as i32)
}

#[test]
fn a_block_cut_off_a_regional_wall_falls() {
    let Some((mut w, keep)) = castle() else { return };
    for _ in 0..2 {
        w.step(FIXED_DT);
    }
    let c = in_wall(&mut w, keep);
    // (a shell 2 cm thick around a block of 8 cm: its six sides cut)
    let (a, b) = (0.04, 0.06);
    let s = |x: f64, y: f64, z: f64| c + DVec3::new(x, y, z);
    for (lo, hi) in [
        (s(-b, -b, -b), s(b, -a, b)),
        (s(-b, a, -b), s(b, b, b)),
        (s(-b, -a, -b), s(-a, a, b)),
        (s(a, -a, -b), s(b, a, b)),
        (s(-a, -a, -b), s(a, a, -a)),
        (s(-a, -a, a), s(a, a, b)),
    ] {
        remove_box(&mut w, lo, hi);
    }
    let held = cell(&w, keep, c);
    assert_ne!(held, 0, "the block's middle holds matter before the step");
    let before = w.objects.len();
    let made = w.objects[keep].regional.as_deref().unwrap().generated;
    w.step(FIXED_DT);
    let part = w.objects[keep].regional.as_deref().unwrap();
    let made = part.generated - made;
    eprintln!("islands: {:?}, objects {before} -> {}, grains {}, {made} bricks made", part.islands, w.objects.len(), w.granular.grains.len());
    // (its footing, what the block is looked at against, read in its design: 2 760 bricks made for it, a step of 1.6 s)
    assert!(made < 200, "{made} bricks made to see the block fall");
    assert_eq!(part.islands[0], 1, "one search");
    assert_eq!(part.islands[1] + part.islands[2], 0, "neither limited nor skipped");
    assert!(part.islands[3] >= 1, "the block cut off");
    assert_eq!(cell(&w, keep, c), 0, "the block out of the keep");
    assert!(w.objects.len() > before || !w.granular.grains.is_empty(), "the block falls (a body, or rubble)");
    assert!(w.objects[keep].volume.solid_count > 100_000, "the keep stays");
}

/// Cells cut from a regional object after its pass of the step (the fire's, a rule's command) wait for its next one: the resting
/// objects' pass, unbounded, leaves them.
#[test]
fn a_regional_objects_cut_waits_for_its_own_pass() {
    let Some((mut w, keep)) = castle() else { return };
    w.step(FIXED_DT);
    let c = in_wall(&mut w, keep);
    let o = &w.objects[keep];
    let l = o.rotation.conjugate() * (c - o.position) * 100.0;
    let cell = glam::IVec3::new(l.x.floor() as i32, l.y.floor() as i32, l.z.floor() as i32);
    w.objects[keep].removed.push(cell);
    w.split_cut_objects();
    assert_eq!(w.objects[keep].removed, vec![cell], "left for its own pass");
    w.step(FIXED_DT);
    let part = w.objects[keep].regional.as_deref().unwrap();
    assert!(w.objects[keep].removed.is_empty() && part.islands[0] == 1, "searched by its own pass: {:?}", part.islands);
}

#[test]
fn a_regional_cut_of_many_seeds_is_not_searched() {
    let Some((mut w, keep)) = castle() else { return };
    w.step(FIXED_DT);
    let c = in_wall(&mut w, keep);
    // (20 cm of the wall dug out: tens of thousands of cells, their seeds far past 16 384 / 8)
    remove_box(&mut w, c - DVec3::splat(0.1), c + DVec3::splat(0.1));
    let before = w.objects.len();
    w.step(FIXED_DT);
    let part = w.objects[keep].regional.as_deref().unwrap();
    eprintln!("islands: {:?}", part.islands);
    assert_eq!(part.islands, [0, 0, 1, 0], "skipped, nothing searched");
    assert_eq!(w.objects.len(), before, "nothing cut off");
}
