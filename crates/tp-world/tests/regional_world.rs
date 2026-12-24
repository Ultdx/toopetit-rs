//! Regional objects in the world (`regional.rs`): `test-castle`'s keeps loaded without their volume (generated where read), a body
//! resting on a keep far from the focus on the bricks generated around it, picking through the design, a dig an edit (the truth,
//! drawn as it is), what is given back when the focus leaves.

use std::path::Path;
use std::time::Instant;

use glam::{DQuat, DVec3, IVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;
use tp_world::{Command, Mode, VoxelWorld, WorldHitTarget};

const FIXED_DT: f64 = 1.0 / 60.0;

fn castle() -> Option<VoxelWorld> {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    let loaded = load_scene("test-castle", &FsAssetSource::new(scenes)).unwrap();
    let t = Instant::now();
    let w = VoxelWorld::from_loaded_scene(&loaded);
    eprintln!("test-castle's world in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    Some(w)
}

#[test]
fn a_regional_keep_is_generated_where_it_is_read() {
    let Some(mut w) = castle() else { return };
    let keep = w.objects.iter().find(|(_, o)| o.name == "keep-stones").map(|(id, _)| id).unwrap();
    let (lo, hi) = w.objects[keep].world_aabb();
    let bricks = {
        let d = w.objects[keep].volume.dims;
        ((d.x + 15) / 16 * (d.y + 15) / 16 * (d.z + 15) / 16) as usize
    };
    assert!(w.objects[keep].regional.is_some());
    assert!(w.objects[keep].regional.as_ref().unwrap().regional.known.is_empty(), "nothing generated at load");
    for _ in 0..3 {
        w.step(FIXED_DT);
    }

    // Picking: rays down over it hit it (a hollow keep: some reach the ground inside), read through its design (nothing generated).
    let mut found = None;
    'search: for i in 1..13 {
        for j in 1..13 {
            let top = DVec3::new(lo.x + (hi.x - lo.x) * i as f64 / 13.0, hi.y + 5.0, lo.z + (hi.z - lo.z) * j as f64 / 13.0);
            if let Some(h) = w.raycast(top, DVec3::NEG_Y, 30.0) {
                if matches!(h.target, WorldHitTarget::StaticObject(id) if id == keep) && h.point.y > lo.y + 1.0 {
                    found = Some(h);
                    break 'search;
                }
            }
        }
    }
    let hit = found.expect("the keep under a ray");
    let c = hit.point;
    let known = w.objects[keep].regional.as_ref().unwrap().regional.known.len();
    eprintln!("the keep hit at {:.2} m ({:?}), {known} of its {bricks} bricks generated", hit.point.y, hit.normal);

    // A body dropped on it, far from the focus: it lands on the bricks generated around it and rests there.
    w.focus = DVec3::new(lo.x - 40.0, w.terrain.ground_height_m(lo.x - 40.0, lo.z) + 1.7, lo.z);
    let stone = w.palette.material_index("stone").unwrap_or(1);
    let mut cube = SparseVolume::new(IVec3::new(20, 20, 20));
    for z in 0..20 {
        for y in 0..20 {
            for x in 0..20 {
                cube.set(x, y, z, stone);
            }
        }
    }
    let body = w.add_object("box", Mode::Rigid, cube, DVec3::new(c.x - 0.1, hit.point.y + 1.0, c.z - 0.1), DQuat::IDENTITY);
    for _ in 0..240 {
        w.step(FIXED_DT);
    }
    let p = w.objects[body].position;
    let generated = w.objects[keep].regional.as_ref().unwrap().regional.known.len();
    eprintln!("the box at {:.3} m over the keep's top at {:.3} m, {generated} of {bricks} bricks generated", p.y, hit.point.y);
    assert!((p.y - hit.point.y).abs() < 0.05, "the box rests on the keep: {:.3} against {:.3}", p.y, hit.point.y);
    assert!(generated > 0 && generated * 20 < bricks, "{generated} bricks generated of {bricks}");

    // A dig into it: an edit, the truth from now on, drawn as it is; nothing generated beyond its box.
    let side = DVec3::new(lo.x - 3.0, lo.y + 2.0, (lo.z + hi.z) * 0.5);
    let wall = w.raycast(side, DVec3::X, 10.0).expect("the keep's wall");
    assert!(matches!(wall.target, WorldHitTarget::StaticObject(id) if id == keep));
    w.apply_command(Command::Dig { center: wall.point, radius_m: 0.3, material: None });
    w.step(FIXED_DT);
    let edits = w.take_regional_edits();
    let mine: Vec<_> = edits.iter().filter(|(id, _)| *id == keep).collect();
    assert!(!mine.is_empty() && !mine[0].1.is_empty(), "the dig's bricks edited");
    let part = w.objects[keep].regional.as_ref().unwrap();
    assert!(!part.regional.edited.is_empty());
    let o = &w.objects[keep];
    let q = o.rotation.conjugate() * (wall.point + DVec3::X * 0.1 - o.position) * 100.0;
    let at = part.regional.peek(&o.volume, q.x as i32, q.y as i32, q.z as i32);
    assert_eq!(at, 0, "the dig's middle is empty");
    let again = w.raycast(side, DVec3::X, 10.0).expect("the keep's wall behind the hole");
    assert!(again.distance_m > wall.distance_m + 0.1, "the ray goes into the hole: {:.2} against {:.2}", again.distance_m, wall.distance_m);
    assert_eq!(w.objects.values().filter(|o| o.mode == Mode::Rigid).count(), 1, "nothing cut off the keep");

    // The focus on it, then far away: when its chunks change, the bricks out of them are given back (`regionalFocus`, as the oracle's:
    // only then), the generated ones dropped, the edited ones kept compressed.
    let edited = part.regional.edited.len();
    w.remove_object(body);
    w.focus = (lo + hi) * 0.5;
    w.step(FIXED_DT);
    w.focus = DVec3::new(lo.x + 200.0, w.focus.y, lo.z + 200.0);
    w.step(FIXED_DT);
    let part = w.objects[keep].regional.as_ref().unwrap();
    eprintln!("after the focus left: {} known, {} stored, {} edited", part.regional.known.len(), part.regional.stored.len(), edited);
    assert!(part.regional.known.is_empty(), "{} bricks kept", part.regional.known.len());
    assert_eq!(part.regional.stored.len() + part.regional.known.iter().filter(|k| part.regional.edited.contains(k)).count(), edited);
    let o = &w.objects[keep];
    assert_eq!(part.regional.peek(&o.volume, q.x as i32, q.y as i32, q.z as i32), 0, "the hole kept");
}

/// Every regional building stands at its first support check, read without keeping a brick of it.
#[test]
fn regional_buildings_stand_at_their_first_check() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        return;
    }
    for name in ["test-castle", "big-city"] {
        let mut w = VoxelWorld::from_loaded_scene(&load_scene(name, &FsAssetSource::new(scenes)).unwrap());
        w.step(FIXED_DT);
        for id in w.regional_ids() {
            let before = w.objects[id].regional.as_deref().unwrap().generated;
            let t = Instant::now();
            let stands = w.supported(id, None);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let o = &w.objects[id];
            let (held, cells) = o.footprint.as_ref().map_or((0, 0), |f| (f.count, f.cells.len()));
            let made = o.regional.as_deref().unwrap().generated - before;
            eprintln!("{name} {}: on {:?}, stands {stands} by {held} of {cells} cells, {ms:.1} ms", o.name, o.rests_on);
            assert!(stands && made == 0, "{name} {}: {made} bricks made", o.name);
        }
    }
}

/// A body flying by one side of a keep, the focus moving along the other: the bricks around the body are made once, not given back and
/// made again at each step (20 000 a step by a tower of `big-city`).
#[test]
fn the_bricks_around_a_body_stay_while_the_focus_moves() {
    let Some(mut w) = castle() else { return };
    let keep = w.objects.iter().find(|(_, o)| o.name == "keep-masonry").map(|(id, _)| id).unwrap();
    let (lo, hi) = w.objects[keep].world_aabb();
    let radius = w.objects[keep].regional.as_deref().unwrap().radius;
    let stone = w.palette.material_index("stone").unwrap_or(1);
    let plank = SparseVolume::from_generator(IVec3::new(100, 20, 100), &tp_voxel::FnGenerator(move |_, _, _| stone), None);
    w.focus = DVec3::new(hi.x + radius - 1.5, lo.y + 2.0, lo.z - 3.0);
    let body = w.add_object("plank", Mode::Rigid, plank, DVec3::new(lo.x - 1.05, lo.y + 2.0, (lo.z + hi.z) * 0.5), DQuat::IDENTITY);
    w.step(FIXED_DT);
    // (up along the wall's face)
    let h = w.objects[body].body.unwrap();
    w.physics.bodies.get_mut(h).unwrap().set_linvel(rapier3d::prelude::Vector::new(0.0, 6.0, 0.0), true);
    let (mut seen, mut moves) = (std::collections::HashSet::new(), 0);
    let mut active = Default::default();
    for _ in 0..20 {
        let part = w.objects[keep].regional.as_deref().unwrap();
        seen.extend(part.regional.known.iter().copied());
        moves += usize::from(part.active != active);
        active = part.active.clone();
        w.focus.z += 0.3;
        w.step(FIXED_DT);
    }
    let part = w.objects[keep].regional.as_deref().unwrap();
    seen.extend(part.regional.known.iter().copied());
    eprintln!("{} bricks made around the plank, {} different ones; the focus' chunks changed {moves} times", part.generated, seen.len());
    assert!(seen.len() > 50 && moves > 5, "the plank is by the wall, the focus moves along the other");
    assert_eq!(part.generated as usize, seen.len(), "each brick made once");
}

/// A grain dropped on a keep far from the focus and from any body: the keep's bricks around it are generated as it falls (grains in
/// flight read the static matter too), it lands on the keep's top and is laid into it (the keep grown upward to take its heap, as
/// the oracle's `extend`), nothing written into a brick not generated.
#[test]
fn a_grain_lands_on_a_regional_keep() {
    let Some(mut w) = castle() else { return };
    let keep = w.objects.iter().find(|(_, o)| o.name == "keep-stones").map(|(id, _)| id).unwrap();
    let (lo, hi) = w.objects[keep].world_aabb();
    w.focus = DVec3::new(lo.x - 40.0, w.terrain.ground_height_m(lo.x - 40.0, lo.z) + 1.7, lo.z);
    for _ in 0..3 {
        w.step(FIXED_DT);
    }
    // (a wall's top under a ray, read through the design: nothing generated yet)
    let top = DVec3::new(lo.x + 0.3, hi.y + 5.0, (lo.z + hi.z) * 0.5);
    let hit = w.raycast(top, DVec3::NEG_Y, 30.0).expect("the keep's wall under the ray");
    assert!(matches!(hit.target, WorldHitTarget::StaticObject(id) if id == keep), "{:?}", hit.target);
    let stone = w.palette.material_index("stone").unwrap_or(1);
    let laid = w.loose_laid;
    w.granular.spawn_grain(DVec3::new(hit.point.x, hit.point.y + 1.5, hit.point.z), DVec3::ZERO, w.tick, stone, 20, 0);
    for _ in 0..240 {
        w.step(FIXED_DT);
    }
    assert!(w.granular.grains.is_empty(), "the grain laid");
    assert_eq!(w.loose_laid - laid, 20, "its 20 cells laid ({} lost)", w.loose_lost);
    let o = &w.objects[keep];
    let part = o.regional.as_ref().unwrap();
    assert_eq!(part.unknown_writes, 0, "nothing written into a brick not generated");
    // (its heap on the wall's top: cells over the surface around where it fell, the design's air)
    let q = o.rotation.conjugate() * (hit.point - o.position) * 100.0;
    let (x0, s, z0) = (q.x.floor() as i32, q.y.round() as i32, q.z.floor() as i32);
    let mut heap = 0;
    for y in s..s + 10 {
        for z in z0 - 16..=z0 + 16 {
            for x in x0 - 16..=x0 + 16 {
                if part.regional.peek(&o.volume, x, y, z) != 0 && part.regional.generator.at(x, y, z) == 0 {
                    heap += 1;
                }
            }
        }
    }
    assert_eq!(heap, 20, "its 20 cells on the wall's top");
}

/// Each command read every static object again as soon as one before it, in the same step, had changed one, in a world with a regional object anywhere: 10 ms each, in a large world.
#[test]
fn a_cut_away_from_a_keep_does_not_read_every_object_at_each_command() {
    let Some(mut w) = castle() else { return };
    let keep = w.objects.iter().find(|(_, o)| o.name == "keep-stones").map(|(id, _)| id).unwrap();
    let (lo, hi) = w.objects[keep].world_aabb();
    let (x, z) = (lo.x - 60.0, lo.z);
    let y = w.terrain.ground_height_m(x, z);
    w.focus = DVec3::new(x, y + 1.7, z);
    let stone = w.palette.material_index("stone").unwrap_or(1);
    let mut wall = SparseVolume::new(IVec3::new(300, 60, 30));
    (0..300).for_each(|x| (0..60).for_each(|y| (0..30).for_each(|z| wall.set(x, y, z, stone))));
    let wall = w.add_object("wall", Mode::Static, wall, DVec3::new(x, y, z), DQuat::IDENTITY);
    for _ in 0..3 {
        w.step(FIXED_DT);
    }
    let (cells, before) = (w.objects[wall].volume.solid_count, w.static_matter.reads);
    for k in 0..10 {
        w.apply_command(Command::Dig { center: DVec3::new(x + 0.3 + 0.25 * f64::from(k), y + 0.6, z + 0.15), radius_m: 0.08, energy_j: 5000.0, impulse: DVec3::ZERO });
    }
    let (dug, reads) = (cells - w.objects[wall].volume.solid_count, w.static_matter.reads - before);
    eprintln!("{dug} cells dug by ten commands, every static object read {reads} times");
    assert!(dug > 1000 && reads == 0, "{dug} cells dug, {reads} reads");
    w.step(FIXED_DT);
    assert!(w.static_matter.reads > before && w.static_matter.objects.iter().any(|o| o.id == wall), "read again at the step");
    // (on the keep itself its bricks are made first: the command finds them)
    let at = DVec3::new(0.5 * (lo.x + hi.x), lo.y + 0.5, 0.5 * (lo.z + hi.z));
    let known = |w: &VoxelWorld| w.objects[keep].regional.as_ref().unwrap().regional.known.len();
    let few = known(&w);
    w.apply_command(Command::Dig { center: at, radius_m: 1.0, energy_j: 5000.0, impulse: DVec3::ZERO });
    assert!(known(&w) >= few && !w.static_matter.objects.is_empty(), "the static matter is there after it");
}
