//! What a cut leaves: the leaves drawn apart go with the branch they dress and hold nothing up, and all of it comes to rest. Counted, never timed.

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::{Palette, SparseVolume};
use tp_world::supports::RestsOn;
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

fn cut(w: &mut VoxelWorld, lo: DVec3, hi: DVec3, targets: Option<Vec<ObjectId>>) -> u64 {
    let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
    let undo = UndoMode::None;
    match w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo, targets }) {
        CommandOutcome::Modify(r) => r.cells_changed,
        _ => 0,
    }
}

fn awake(w: &VoxelWorld) -> usize {
    w.objects.values().filter(|o| o.mode == Mode::Rigid && o.body.and_then(|h| w.physics.body_pose(h)).is_some_and(|p| !p.4)).count()
}

/// A trunk 3 m high, a bough 1.2 m long out of it 1.5 m up, and leaves apart from it: four rows under and over it, 3 cells from it, none touching anything.
fn sapling(w: &mut VoxelWorld) -> (ObjectId, DVec3) {
    let dims = [150, 300, 40];
    let wood = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new(dims.into());
    let mut fill = |lo: [i32; 3], hi: [i32; 3]| {
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    v.set(x, y, z, wood);
                }
            }
        }
    };
    fill([0, 0, 15], [12, 300, 27]);
    fill([12, 150, 17], [130, 158, 25]);
    for x in (20..124).step_by(8) {
        fill([x, 143, 18], [x + 5, 147, 23]);
        fill([x, 161, 18], [x + 5, 165, 23]);
    }
    let (x, z) = (0.31, 0.47);
    let at = DVec3::new(x, w.terrain.ground_height_m(x, z), z);
    let id = w.add_object("sapling", Mode::Static, v, at, DQuat::IDENTITY);
    w.objects[id].rests_on = Some(RestsOn::Terrain);
    w.refresh_statics();
    (id, at)
}

#[test]
fn a_sawn_bough_falls_with_its_leaves_and_never_hangs_on_them() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let (id, at) = sapling(&mut w);
    let whole = w.objects[id].volume.solid_count;
    let gone = cut(&mut w, at + DVec3::new(0.14, 1.4, 0.0), at + DVec3::new(0.18, 1.7, 0.4), Some(vec![id]));
    assert_eq!(gone, 4 * 8 * 8);
    for _ in 0..4 {
        w.step(FIXED_DT);
    }
    // (the trunk and the bough's stump stand, and nothing past the cut)
    let left = &w.objects[id];
    assert_eq!(left.mode, Mode::Static);
    assert_eq!(left.volume.solid_count, 12 * 300 * 12 + 2 * 8 * 8, "of {whole}");
    let pieces: Vec<ObjectId> = w.objects.iter().filter(|(k, o)| *k != id && o.name.starts_with("sapling")).map(|(k, _)| k).collect();
    let fallen: u64 = pieces.iter().map(|k| w.objects[*k].volume.solid_count).sum();
    assert_eq!(fallen, whole - gone - w.objects[id].volume.solid_count, "in {} pieces", pieces.len());
    assert_eq!(pieces.len(), 1, "the bough and its leaves are one body");
    for _ in 0..60 * 12 {
        w.step(FIXED_DT);
    }
    assert_eq!(awake(&w), 0);
}

/// Six long blows through the pines and bushes of `test-plants`, whose leaves are drawn apart, a second and a half between them; then twenty seconds.
#[test]
fn a_grove_cut_again_and_again_comes_to_rest() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let scene = load_scene("test-plants", &FsAssetSource::new(scenes)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.focus = DVec3::from_array(scene.description.camera.as_ref().unwrap().target);
    w.terrain.stream_radius = 10.0;
    let (mut last, mut still) = (0, 0);
    for _ in 0..1200 {
        w.step(FIXED_DT);
        still = if w.terrain.columns.len() == last { still + 1 } else { 0 };
        last = w.terrain.columns.len();
        if still > 90 {
            break;
        }
    }
    let mut trees: Vec<(DVec3, u64)> = w
        .objects
        .values()
        .filter(|o| o.scatter.is_some() && o.volume.solid_count > 60_000)
        .map(|o| {
            let (lo, hi) = o.world_aabb();
            (DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5), o.volume.solid_count)
        })
        .collect();
    trees.sort_by(|a, b| a.0.distance_squared(w.focus).total_cmp(&b.0.distance_squared(w.focus)));
    assert!(trees.len() >= 3, "{} trees", trees.len());
    let before = w.objects.len();
    for (k, (p, _)) in trees.iter().take(3).cycle().take(6).enumerate() {
        // (through the trunk, then beside it, a hand's width of matter gone from the foot to the top)
        let aside = if k < 3 { 0.0 } else { 0.6 };
        for i in -30..30 {
            let c = *p + DVec3::new(f64::from(i) * 0.1, 0.0, aside);
            let near: Vec<ObjectId> = w
                .objects
                .iter()
                .filter(|(_, o)| {
                    let (lo, hi) = o.world_aabb();
                    lo.x < c.x + 0.05 && hi.x > c.x - 0.05 && lo.z < c.z + 0.18 && hi.z > c.z - 0.18
                })
                .map(|(id, _)| id)
                .collect();
            cut(&mut w, c - DVec3::new(0.05, 0.3, 0.18), c + DVec3::new(0.05, 13.0, 0.18), Some(near));
        }
        for _ in 0..90 {
            w.step(FIXED_DT);
        }
    }
    let bodies = w.objects.values().filter(|o| o.mode == Mode::Rigid).count();
    let boxes: Vec<usize> = w.objects.values().filter(|o| o.mode == Mode::Rigid).filter_map(|o| Some(w.physics.bodies.get(o.body?)?.colliders().len())).collect();
    println!("boxes of the bodies at the last blow: {boxes:?}");
    assert!(boxes.iter().all(|n| *n <= 48), "a piece of too many boxes: {boxes:?}");
    assert!(w.objects.len() > before + 10, "{} pieces", w.objects.len() - before);
    for _ in 0..60 * 20 {
        w.step(FIXED_DT);
    }
    println!("{} pieces, {bodies} bodies at the last blow, {} awake at the end", w.objects.len() - before, awake(&w));
    assert!(awake(&w) <= 2, "{} still awake of {bodies}", awake(&w));
    // (and no step makes contacts any more, or almost)
    let looked: u64 = (0..60).map(|_| {
        w.step(FIXED_DT);
        w.stats.physics.awake_bodies as u64
    }).sum();
    assert!(looked <= 180, "{looked} bodies looked at in a second");
}

/// A trunk at rest half in the ground, let go: pushed out of it, it lies on it. Its points were all too deep to be held, and it fell through the world.
#[test]
fn a_trunk_let_go_half_in_the_ground_comes_out_of_it() {
    for deep in [0.04, 0.12, 0.25] {
        let mut w = VoxelWorld::new_empty(Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let wood = w.palette.material_index("wood").unwrap();
        let mut v = SparseVolume::new([160, 30, 30].into());
        for i in 0..160 * 30 * 30 {
            v.set(i % 160, i / 160 % 30, i / 4800, wood);
        }
        let ground = w.terrain.ground_height_m(0.0, 0.0);
        let id = w.add_object("trunk", Mode::Rigid, v, DVec3::new(-0.8, ground - deep, -0.15), DQuat::IDENTITY);
        let mut lowest = f64::INFINITY;
        for _ in 0..60 * 5 {
            w.step(FIXED_DT);
            lowest = lowest.min(w.objects[id].world_aabb().0.y - ground);
        }
        let (lo, _) = w.objects[id].world_aabb();
        println!("{deep} m in the ground: {:.3} m over it at the end, {lowest:.3} at the lowest", lo.y - ground);
        assert!((-0.06..0.05).contains(&(lo.y - ground)) && lowest > -deep - 0.05, "{deep}: {lowest} then {}", lo.y - ground);
    }
}

/// The bough sawn off as [`a_sawn_bough_falls_with_its_leaves_and_never_hangs_on_them`]'s.
fn sawn(least_piece: usize) -> (VoxelWorld, Vec<ObjectId>) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.least_piece = least_piece;
    let (id, at) = sapling(&mut w);
    cut(&mut w, at + DVec3::new(0.14, 1.4, 0.0), at + DVec3::new(0.18, 1.7, 0.4), Some(vec![id]));
    for _ in 0..4 {
        w.step(FIXED_DT);
    }
    let pieces = w.objects.iter().filter(|(k, o)| *k != id && o.name.starts_with("sapling")).map(|(k, _)| k).collect();
    (w, pieces)
}

/// Under the game's own size a piece is grains, one a matter, laid where they fall: never a body.
#[test]
fn a_piece_under_the_games_size_is_grains() {
    let (w, pieces) = sawn(0);
    let cells = w.objects[pieces[0]].volume.solid_count as usize;
    assert_eq!((pieces.len(), w.granular.grains.len()), (1, 0));
    assert_eq!(sawn(cells - 1).1.len(), 1, "one cell over it");
    let (w, pieces) = sawn(cells);
    assert_eq!((pieces.len(), w.granular.grains.len()), (0, 1), "of {cells} cells");
}

/// A piece saved in its fall comes to rest where it is loaded: nothing says when it was made, and it was looked at no more.
#[test]
fn a_piece_saved_in_its_fall_rests_once_loaded() {
    let (w, pieces) = sawn(0);
    let saved = w.save_object(pieces[0], true).unwrap();
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let id = w.load_object(&saved).unwrap();
    assert_eq!(w.objects[id].mode, Mode::Rigid);
    for _ in 0..60 * 12 {
        w.step(FIXED_DT);
    }
    assert_eq!((w.objects[id].mode, awake(&w)), (Mode::Static, 0));
}

/// A hoop of leaves cut free over a post that stands in its middle, or about a stump: its few boxes fill the hoop, and it does not stay up there on them, none of its
/// leaves on anything. (About a stump: leaves up to 9 cm from it, all of them to the side, were taken for what lies on it.)
#[test]
fn a_piece_never_lies_on_the_air_in_its_boxes() {
    let mut wrong = 0;
    // (the last ones flare at 70 degrees: a hoop lies on those where they are as wide as it is, not above, its rim beside them)
    for (off, r, foot) in [(0.25, 0.03, 0.0), (0.0, 0.40, 0.0), (0.0, 0.43, 0.0), (0.0, 0.46, 0.0), (0.0, 0.47, 0.0), (0.0, 0.475, 0.0), (0.0, 0.30, 0.36), (0.03, 0.33, 0.36), (0.0, 0.35, 0.3), (0.06, 0.2, 0.36), (0.02, 0.38, 0.3), (0.05, 0.36, 0.26), (0.08, 0.3, 0.28), (0.04, 0.4, 0.2), (0.1, 0.34, 0.3), (0.0, 0.42, 0.24)] {
        let (w, id, ground) = hoop_laid(off, r, foot);
        let (lo, awake) = (w.objects[id].world_aabb().0.y - ground, awake(&w));
        let there = if foot > 0.0 { 1.1 - (0.5 - r) / foot + 0.05 } else { 0.3 };
        println!("a post of {r} m, {foot} wider a metre, {off} m from its middle: the hoop ends {lo:.2} m over the ground ({there:.2} at the most), {awake} awake");
        wrong += usize::from(lo > there || awake > 0);
        if foot > 0.0 && w.objects[id].mode == Mode::Static {
            // (what bears it is under one of its leaves: 2 cm aside at the most, within 5 cm)
            let (o, post) = (&w.objects[id], w.objects.values().find(|o| o.name == "post").unwrap());
            let leaves = (0..120 * 8 * 120).map(|i| glam::IVec3::new(i % 120, i / 120 % 8, i / 960)).filter(|c| o.volume.get(c.x, c.y, c.z) != 0);
            let least = leaves
                .filter_map(|c| {
                    let p = o.position + o.rotation * ((c.as_dvec3() + 0.5) * 0.01);
                    let at = ((p - post.position) * 100.0).floor().as_ivec3();
                    (0..11 * 11 * 7).map(|i| glam::IVec3::new(i % 11 - 5, i / 121 - 6, i / 11 % 11 - 5)).filter(|d| post.volume.get(at.x + d.x, at.y + d.y, at.z + d.z) != 0).map(|d| d.x * d.x + d.z * d.z).min()
                })
                .min();
            println!("    held {:.1} cm aside", least.map_or(f64::NAN, |d| f64::from(d).sqrt()));
            wrong += usize::from(least.is_none_or(|d| d > 8));
        }
    }
    assert_eq!(wrong, 0);
}

/// A hoop laid over a post of radius `r` at its top, wider by `foot` for each metre down, `off` from its middle: its world 15 s later, the hoop, the ground's height.
fn hoop_laid(off: f64, r: f64, foot: f64) -> (VoxelWorld, ObjectId, f64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let (wood, leaf) = (w.palette.material_index("wood").unwrap(), w.palette.material_index("foliage").unwrap());
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    let wide = r + 1.2 * foot;
    let side = (200.0 * wide).round() as i32;
    let mut post = SparseVolume::new([side, 120, side].into());
    for (x, z) in (0..side * side).map(|i| (i % side, i / side)) {
        let from = (f64::from(2 * x + 1 - side)).hypot(f64::from(2 * z + 1 - side)) * 0.005;
        (0..120).filter(|y| from <= r + foot * (1.2 - 0.01 * f64::from(*y))).for_each(|y| post.set(x, y, z, wood));
    }
    let post = w.add_object("post", Mode::Static, post, DVec3::new(-wide, ground - 0.1, -wide), DQuat::IDENTITY);
    w.objects[post].rests_on = Some(RestsOn::Terrain);
    // (a hoop 1.2 m wide, a leaf in four, 50 cm from its middle to its rim)
    let mut v = SparseVolume::new([120, 60, 120].into());
    for (x, z) in (0..120 * 120).map(|i| (i % 120, i / 120)) {
        let r = (f64::from(x) - 59.5).hypot(f64::from(z) - 59.5);
        for y in 0..8 {
            if (50.0..59.0).contains(&r) && (x + y + z) % 4 == 0 {
                v.set(x, y, z, leaf);
            }
        }
    }
    let id = w.add_object("hoop", Mode::Rigid, v, DVec3::new(-0.6 - off, ground + 1.2, -0.6), DQuat::IDENTITY);
    w.refresh_statics();
    // (as a piece cut off, saved in its fall)
    let mut saved = w.save_object(id, true).unwrap();
    saved.fragment = true;
    w.remove_object(id);
    let id = w.load_object(&saved).unwrap();
    for _ in 0..60 * 15 {
        w.step(FIXED_DT);
    }
    (w, id, ground)
}

/// A piece held by what it touches, not by its lowest cells, saved and loaded: it is held as it was, and matter taken near it does not let it go.
#[test]
fn a_piece_held_by_its_side_is_still_held_once_loaded() {
    let (mut w, id, ground) = hoop_laid(0.0, 0.3, 0.36);
    let o = &w.objects[id];
    let (at, on) = (o.position, o.rests_on);
    assert!(o.mode == Mode::Static && at.y > ground + 0.4 && on.is_some(), "it lies on the post: {:?} at {at}, on {on:?}", o.mode);
    let saved = w.save_object(id, true).unwrap();
    let saved: tp_world::saved::ObjectSave = {
        let bricks = saved.bricks.clone();
        let told = serde_json::to_vec(&saved).unwrap();
        tp_world::saved::ObjectSave { bricks, ..serde_json::from_slice(&told).unwrap() }
    };
    let rests = saved.rests_on.clone().unwrap();
    let mut load = |id: ObjectId, saved: &tp_world::saved::ObjectSave| {
        w.remove_object(id);
        let id = w.load_object(saved).unwrap();
        w.load_rests(&[(id, rests.clone())]);
        (w.supported(id, None), id)
    };
    // (an older save, which does not say where: looked for under its lowest cells, where nothing is)
    let (held, id) = load(id, &tp_world::saved::ObjectSave { feet: Vec::new(), ..saved.clone() });
    assert!(!held);
    let (held, id) = load(id, &saved);
    assert!(held, "held once loaded");
    w.apply_command(Command::Dig { center: DVec3::new(0.62, ground + 0.02, 0.0), radius_m: 0.1, material: None });
    // (on the post itself, away from the hoop: what rests on it is looked at)
    w.apply_command(Command::Dig { center: DVec3::new(0.0, ground + 1.1, 0.0), radius_m: 0.1, material: None });
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    let o = &w.objects[id];
    assert!(o.mode == Mode::Static && o.position.distance(at) < 1e-6, "{:?}, moved by {:.3} m", o.mode, o.position.distance(at));
}

/// Loose matter poured on a trunk that lies as it fell, at any slant: what stays on it is laid once, and nothing is written any more. (Settled by the trunk's
/// cells and falling by the world's, it was written at each step from 30 degrees on.)
#[test]
fn what_is_poured_on_a_lying_trunk_comes_to_rest() {
    let mut endless = Vec::new();
    for (tilt, turn) in [(0.0, 0.0), (7.0, 20.0), (13.0, 45.0), (17.0, 10.0), (30.0, 0.0), (45.0, 25.0), (64.0, 70.0), (90.0, 0.0), (90.0, 33.0), (135.0, 15.0), (180.0, 0.0)] {
        let mut w = VoxelWorld::new_empty(Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        w.granular_flow = true;
        let [wood, sand] = ["wood", "sand"].map(|m| w.palette.material_index(m).unwrap());
        let mut v = SparseVolume::new([40, 200, 40].into());
        for z in 0..40 {
            for y in 0..200 {
                for x in 0..40 {
                    // (a bark of ridges, as a tree's)
                    if (x / 3 + z / 3) % 2 == 0 || (4..36).contains(&x) && (4..36).contains(&z) {
                        v.set(x, y, z, wood);
                    }
                }
            }
        }
        let spin = DQuat::from_rotation_y(f64::to_radians(turn)) * DQuat::from_rotation_z(f64::to_radians(tilt));
        let middle = DVec3::new(0.31, w.terrain.ground_height_m(0.31, 0.47) + 1.1, 0.47);
        let id = w.add_object("trunk", Mode::Static, v, middle - spin * DVec3::new(0.2, 1.0, 0.2), spin);
        w.objects[id].rests_on = Some(RestsOn::Terrain);
        w.refresh_statics();
        for k in 0..12 {
            let at = middle + DVec3::new(f64::from(k % 4) * 0.13 - 0.2, 1.3 + f64::from(k) * 0.05, f64::from(k % 3) * 0.13 - 0.13);
            w.granular.spawn_grain(at, DVec3::ZERO, w.tick, sand, 20, 0);
        }
        for _ in 0..60 * 10 {
            w.step(FIXED_DT);
        }
        let mut writes = 0;
        let (mut trunk, mut columns) = (w.objects[id].volume.revision, w.terrain.columns.values().map(|c| c.revision).sum::<u64>());
        for _ in 0..120 {
            w.step(FIXED_DT);
            let now = (w.objects[id].volume.revision, w.terrain.columns.values().map(|c| c.revision).sum::<u64>());
            writes += usize::from(now != (trunk, columns));
            (trunk, columns) = now;
        }
        let laid = w.objects[id].volume.entries().iter().filter(|e| e.3 == sand).count();
        println!("{tilt:>4} degrees: {laid} cells on the trunk, {} grains in flight, written in {writes} steps of 120", w.granular.grains.len());
        if writes > 0 || !w.granular.grains.is_empty() {
            endless.push((tilt, turn));
        }
    }
    assert!(endless.is_empty(), "written without end at {endless:?} (degrees, its lean and its turn)");
}

/// A piece at rest on loose matter that falls from under it comes down with it: no blow took that matter, so nobody looked at what it held.
#[test]
fn a_piece_comes_down_with_the_sand_that_falls_from_under_it() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = true;
    let [wood, sand] = ["wood", "sand"].map(|m| w.palette.material_index(m).unwrap());
    let ground = w.terrain.ground_height_m(0.31, 0.47);
    // (a ball of sand of 30 cm, steep at its rim: it slides to a cone)
    w.apply_command(Command::Dig { center: DVec3::new(0.31, ground + 0.25, 0.47), radius_m: 0.3, material: Some(sand) });
    let top = w.terrain.ground_height_m(0.31, 0.47);
    assert!(top > ground + 0.4, "the ball stands: {top} over {ground}");
    let mut v = SparseVolume::new([60, 4, 20].into());
    for i in 0..60 * 4 * 20 {
        v.set(i % 60, i / 60 % 4, i / 240, wood);
    }
    let id = w.add_object("plank", Mode::Static, v, DVec3::new(0.01, top, 0.37), DQuat::IDENTITY);
    w.objects[id].rests_on = Some(RestsOn::Terrain);
    w.refresh_statics();
    assert!(w.supported(id, None), "it lies on the ball");
    // (a tunnel through its foot, 24 cm wide and 20 high, the plank's own width over it: its roof, held on both sides, falls grain by grain)
    cut(&mut w, DVec3::new(-0.3, ground - 0.02, 0.35), DVec3::new(0.9, ground + 0.2, 0.59), None);
    for _ in 0..60 * 12 {
        w.step(FIXED_DT);
    }
    let o = &w.objects[id];
    // (under each of its cells, the ground: the nearest)
    let gap = (0..60 * 20).map(|i| o.position + o.rotation * DVec3::new(f64::from(i % 60) * 0.01 + 0.005, 0.0, f64::from(i / 60) * 0.01 + 0.005)).map(|p| p.y - w.terrain.ground_height_m(p.x, p.z)).fold(f64::INFINITY, f64::min);
    println!("the sand is {:.2} m high now, the plank {:.2} m over the ground at its lowest, {:?}", w.terrain.ground_height_m(0.31, 0.47) - ground, gap, o.mode);
    assert!(gap < 0.05, "it hangs {gap} m over the sand");
}

/// A trunk that lies on its leaves alone, none of them touching it, stays where it lies when a slice is sawn off its end: the saw took nothing of what holds it.
#[test]
fn a_trunk_lying_on_its_leaves_stays_when_its_end_is_sawn_off() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let wood = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new([200, 32, 40].into());
    let mut fill = |lo: [i32; 3], hi: [i32; 3]| {
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    v.set(x, y, z, wood);
                }
            }
        }
    };
    fill([0, 10, 14], [200, 22, 26]);
    for x in (20..180).step_by(16) {
        fill([x, 0, 17], [x + 5, 7, 22]);
    }
    let at = DVec3::new(-0.9, w.terrain.ground_height_m(0.31, 0.47), 0.3);
    let id = w.add_object("trunk", Mode::Static, v, at, DQuat::IDENTITY);
    w.objects[id].rests_on = Some(RestsOn::Terrain);
    w.refresh_statics();
    assert!(w.supported(id, None));
    for (n, x) in [0.12, 0.3].into_iter().enumerate() {
        let gone = cut(&mut w, at + DVec3::new(x, 0.0, 0.0), at + DVec3::new(x + 0.02, 0.4, 0.4), Some(vec![id]));
        assert!(gone >= 2 * 12 * 12, "{gone} cells sawn");
        for _ in 0..60 * 3 {
            w.step(FIXED_DT);
        }
        let o = &w.objects[id];
        println!("cut {n}: {:?}, moved by {:.2} m, {} cells left", o.mode, o.position.distance(at), o.volume.solid_count);
        assert!(o.mode == Mode::Static && o.position == at, "cut {n}: it fell by {} m", at.y - o.position.y);
    }
}

/// A column made deeper under something, left, then loaded again without that layer: what lies there is under its bottom, where the ground goes on, and is held.
#[test]
fn what_lies_under_the_bottom_of_a_column_loaded_again_is_held() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 2;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    let (bottom, ground) = (w.terrain.columns[&(0, 0)].world_origin().y, w.terrain.ground_height_m(0.2, 0.2));
    let stone = w.palette.material_index("stone").unwrap();
    let mut laid = |low: f64| {
        let origin = DVec3::new(0.1, low, 0.1);
        let block = Command::AddBlock { name: "laid".into(), origin, rotation: DQuat::IDENTITY, dims_cm: [20, 20, 20], material: stone, mode: Mode::Static, undo: UndoMode::None };
        let CommandOutcome::Spawned(id) = w.apply_command(block) else { panic!("a block at {low}") };
        w.objects[id].rests_on = Some(RestsOn::Terrain);
        w.supported(id, None)
    };
    assert!(laid(bottom - 0.5), "under the bottom, {bottom} m");
    assert!(laid(ground), "on the ground");
    assert!(!laid(ground + 0.5), "in the air");
}

/// A trunk sawn through is shared out beside the steps where the game asks for it: whole in the steps right after the blow, then the same pieces as at once. A blow in the
/// meantime counts too, and a world about to be saved waits for none of it.
#[test]
fn a_large_cut_is_shared_out_beside_the_steps() {
    let felled = |beside: bool, twice: bool, saved: bool| {
        let mut w = VoxelWorld::new_empty(Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        w.cuts_beside = beside;
        let (id, at) = sapling(&mut w);
        assert!(cut(&mut w, at + DVec3::new(-0.1, 0.8, 0.0), at + DVec3::new(0.2, 0.84, 0.4), Some(vec![id])) > 0);
        w.step(FIXED_DT);
        // (the stump is a piece of its own once the trunk falls)
        assert_eq!(w.objects[id].mode == Mode::Static, beside, "shared out in the step of the blow: {}", !beside);
        if twice {
            assert!(cut(&mut w, at + DVec3::new(-0.1, 2.4, 0.0), at + DVec3::new(0.2, 2.44, 0.4), Some(vec![id])) > 0);
        }
        let mut steps = 1;
        if saved {
            w.finish_cuts();
        }
        while w.objects[id].mode == Mode::Static && steps < 1000 {
            // (a step waits for none of it: in a game's own time)
            std::thread::sleep(std::time::Duration::from_millis(5));
            w.step(FIXED_DT);
            steps += 1;
        }
        // (the second blow's own, a step later at most)
        w.step(FIXED_DT);
        let mut cells: Vec<u64> = w.objects.values().filter(|o| o.name.starts_with("sapling")).map(|o| o.volume.solid_count).collect();
        cells.sort_unstable();
        assert!(w.objects.values().filter(|o| o.mode == Mode::Rigid).all(|o| o.body.is_some()));
        (cells, steps)
    };
    let (at_once, one) = felled(false, false, false);
    let (later, steps) = felled(true, false, false);
    println!("{at_once:?} at once in {one} step, beside {later:?} in {steps}");
    assert_eq!(at_once, later);
    assert!(at_once.len() == 2 && steps < 1000, "{steps} steps");
    assert_eq!(felled(true, true, false).0, felled(false, true, false).0);
    let (now, steps) = felled(true, false, true);
    assert_eq!((now, steps), (at_once, 1));
}

/// A blade that takes a little more of the trunk at each step: what it has cut through is shared out all the same, not once it has stopped alone.
#[test]
fn a_trunk_cut_at_every_step_is_shared_out() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.cuts_beside = true;
    let (id, at) = sapling(&mut w);
    assert!(cut(&mut w, at + DVec3::new(-0.1, 0.8, 0.0), at + DVec3::new(0.2, 0.84, 0.4), Some(vec![id])) > 0);
    let mut steps = 0;
    while w.objects[id].mode == Mode::Static && steps < 60 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        let y = 0.84 + 0.01 * f64::from(steps);
        assert!(cut(&mut w, at + DVec3::new(-0.1, y, 0.0), at + DVec3::new(0.2, y + 0.01, 0.4), Some(vec![id])) > 0);
        w.step(FIXED_DT);
        steps += 1;
    }
    println!("shared out after {steps} steps of cutting");
    assert!(steps < 60, "{steps} steps");
}
