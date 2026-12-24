//! The columns made out of the step by the terrain's threads (`TerrainStream::start_pool`) are the columns the step makes:
//! the same keys, bases, heights, matter under them and bricks, craters made before or while they were asked included.

use std::path::Path;

use glam::{DQuat, DVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_math::IVec3;
use tp_voxel::{BrickKey, SparseVolume};
use rustc_hash::FxHashSet;
use tp_world::terrain_stream::{EDITED_A_STEP, StoredBrick};
use tp_world::{Command, CraterRecord, FIXED_DT, Mode, ModifyOp, ModifyShape, TerrainColumn, TerrainStream, UndoMode, VoxelWorld};

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes_dir)).unwrap();
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn same_columns(id: &str, a: &TerrainStream, b: &TerrainStream) {
    let mut keys: Vec<_> = a.columns.keys().copied().collect();
    keys.sort_unstable();
    let mut other: Vec<_> = b.columns.keys().copied().collect();
    other.sort_unstable();
    assert_eq!(keys, other, "{id}: the same columns loaded");
    for k in keys {
        same_column(id, k, &a.columns[&k], &b.columns[&k]);
    }
}

fn same_column(id: &str, k: (i32, i32), x: &TerrainColumn, y: &TerrainColumn) {
    assert_eq!((x.y_min_cm, x.volume.dims.y, x.under), (y.y_min_cm, y.volume.dims.y, y.under), "{id} {k:?}: extent");
    assert_eq!(x.volume.solid_count, y.volume.solid_count, "{id} {k:?}: solid cells");
    for by in 0..(x.volume.dims.y / 16) as u32 {
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                let key = BrickKey::new(bx, by, bz);
                assert!(x.volume.brick_data(key) == y.volume.brick_data(key), "{id} {k:?}: brick {bx} {by} {bz}");
                assert_eq!(x.volume.brick_count_ref(key), y.volume.brick_count_ref(key), "{id} {k:?}: brick {bx} {by} {bz}'s count");
            }
        }
    }
}

#[test]
fn the_threads_make_the_columns_the_step_makes() {
    for id in ["caves", "dunes", "test-river"] {
        let (Some(mut a), Some(mut b)) = (world(id), world(id)) else { return };
        assert!(b.terrain.start_pool(3) == 3, "{id}: three threads");
        let focus = DVec3::new(3.0, 0.0, -2.0);
        a.terrain.preload_around(focus, 0, 4096);
        b.terrain.preload_around(focus, 0, 4096);
        assert_eq!(b.terrain.columns_waiting(), 0, "{id}: nothing left waiting");
        same_columns(id, &a.terrain, &b.terrain);
    }
}

#[test]
fn a_column_asked_before_a_crater_is_carved_by_it_when_it_comes() {
    let id = "caves";
    let (Some(mut a), Some(mut b)) = (world(id), world(id)) else { return };
    b.terrain.start_pool(2);
    let focus = DVec3::new(-4.0, 0.0, 6.0);
    // (a crater of 4 m: its rim reaches 25 % farther than the columns it loads now, those come later with it)
    let ground = a.terrain.ground_height_m(-3.0, 5.0);
    let crater =
        CraterRecord { center: DVec3::new(-3.0, ground, 5.0), radius_m: 4.0, depth_m: 1.2, aspect: 1.0, dir_rad: 0.0, seed: 7 };
    a.terrain.apply_crater(crater, 0);
    a.terrain.preload_around(focus, 0, 4096);
    // (asked of the threads first, the crater made while they make them)
    b.terrain.stream_around(focus, 0, 4096);
    assert!(b.terrain.columns_waiting() > 0, "columns asked");
    b.terrain.apply_crater(crater, 0);
    b.terrain.preload_around(focus, 0, 4096);
    same_columns(id, &a.terrain, &b.terrain);
    // (the crater is in them: the column under its centre lost cells against a world without it)
    let Some(mut c) = world(id) else { return };
    c.terrain.preload_around(focus, 0, 4096);
    let k = b.terrain.col_coords(-3.0, 5.0);
    assert!(
        b.terrain.columns[&k].volume.solid_count < c.terrain.columns[&k].volume.solid_count,
        "the column under the crater carved"
    );
}

#[test]
fn a_column_that_left_comes_back_from_its_copy_as_generated() {
    let id = "caves";
    for threads in [0, 2] {
        let (Some(mut a), Some(mut fresh)) = (world(id), world(id)) else { return };
        if threads > 0 {
            a.terrain.start_pool(threads);
        }
        a.terrain.max_columns = 400;
        let (home, away) = (DVec3::new(0.0, 0.0, 0.0), DVec3::new(40.0, 0.0, 0.0));
        a.terrain.preload_around(home, 0, 4096);
        // (away, past the cap: the columns at home leave, their copies kept)
        a.terrain.preload_around(away, 1, 4096);
        let (kept, bytes) = a.terrain.copies_kept();
        assert!(kept > 100, "{threads} threads: copies kept ({kept})");
        assert!(bytes < kept * 64 * 1024, "{threads} threads: copies in runs ({} bytes each)", bytes / kept);
        // (a crater at home while they are away: carved when they come back)
        let ground = fresh.terrain.ground_height_m(1.0, 1.0);
        let crater =
            CraterRecord { center: DVec3::new(1.0, ground, 1.0), radius_m: 1.5, depth_m: 0.6, aspect: 1.0, dir_rad: 0.0, seed: 3 };
        a.terrain.apply_crater(crater, 2);
        a.terrain.preload_around(home, 3, 4096);
        // (those of the 64 columns loaded with the world, around its camera, stay away)
        assert!(a.terrain.copied_count > 200, "{threads} threads: back from their copies ({})", a.terrain.copied_count);
        fresh.terrain.apply_crater(crater, 0);
        fresh.terrain.preload_around(home, 0, 4096);
        // (the columns at home: those of the world's camera left the first for good)
        let mut compared = 0;
        for (&k, col) in &fresh.terrain.columns {
            if let Some(x) = a.terrain.columns.get(&k) {
                same_column(id, k, col, x);
                compared += 1;
            }
        }
        assert!(compared >= 300, "{threads} threads: {compared} columns compared");
    }
}

/// Boxes dropped along a line ahead of a focus that walks it, the world stepped while its columns come in: each at rest on the
/// ground as with the columns made in the step (on a dune's slope, where it slides to depends on whether it landed on the
/// relief of a column not there yet or on the column: a few centimetres), and the static matter's view of the columns the
/// stream's after every refresh.
fn walked(threads: usize) -> Vec<DVec3> {
    let mut w = world("dunes").unwrap();
    if threads > 0 {
        w.terrain.start_pool(threads);
    }
    let stone = w.palette.material_index("stone").unwrap_or(1);
    let mut cube = SparseVolume::new(IVec3::new(20, 20, 20));
    for z in 0..20 {
        for y in 0..20 {
            for x in 0..20 {
                cube.set(x, y, z, stone);
            }
        }
    }
    let ids: Vec<_> = (0..6)
        .map(|i| {
            let x = 1.0 + 5.0 * i as f64;
            let g = w.terrain.ground_height_m(x, 0.5);
            w.add_object(format!("box{i}"), Mode::Rigid, cube.clone(), DVec3::new(x, g + 0.4, 0.5), DQuat::IDENTITY)
        })
        .collect();
    w.refresh_statics();
    for i in 0..900 {
        let x = (i as f64 * 0.05).min(30.0);
        w.focus = DVec3::new(x, w.terrain.ground_height_m(x, 0.0) + 1.7, 0.0);
        w.step(FIXED_DT);
        if i % 50 == 0 {
            w.refresh_statics();
            assert_eq!(w.static_view_problem(), None, "{threads} threads, step {i}");
        }
    }
    w.refresh_statics();
    assert_eq!(w.static_view_problem(), None, "{threads} threads, at the end");
    // (each box's corner and its height over the ground under its centre)
    ids.iter()
        .map(|&id| {
            let p = w.objects[id].position;
            let g = w.terrain.ground_height_m(p.x + 0.1, p.z + 0.1);
            assert!((p.y - g).abs() < 0.3, "{threads} threads: a box at {p:?} on the ground at {g:.2} m");
            DVec3::new(p.x, p.y - g, p.z)
        })
        .collect()
}

#[test]
fn bodies_rest_alike_while_their_columns_come_from_the_threads() {
    if world("dunes").is_none() {
        return;
    }
    let (here, away) = (walked(0), walked(3));
    for (i, (a, b)) in here.iter().zip(&away).enumerate() {
        // (by when its column came, a box lands elsewhere on the slope: up to 2.8 cm in 31 runs, whatever held the processor, 3.5 in two whole
        // suites)
        assert!((a.y - b.y).abs() < 0.05, "box {i}: {:.3} m over the ground in the step, {:.3} with threads", a.y, b.y);
        assert!(a.distance(*b) < 0.25, "box {i}: {a:?} in the step, {b:?} with threads");
    }
}

/// Columns wanted ahead of a blow come from the threads, no step making them, and leave once they are no longer wanted.
#[test]
fn columns_wanted_ahead_come_from_the_threads() {
    let Some(mut w) = world("test-river") else { return };
    w.focus = DVec3::ZERO;
    w.terrain.start_pool(3);
    w.terrain.preload_around(w.focus, 0, 4096);
    let lo = DVec3::new(45.0, 0.0, -1.0);
    let hi = DVec3::new(55.0, 2.0, 1.0);
    let keys = w.terrain.columns_under(lo, hi, 0.0);
    let there = |w: &VoxelWorld| keys.iter().filter(|k| w.terrain.columns.contains_key(k)).count();
    let ready = |w: &VoxelWorld| keys.iter().filter(|k| w.column_ready(**k)).count();
    assert!(keys.len() > 30 && there(&w) == 0, "{} columns, {} loaded", keys.len(), there(&w));
    w.want_columns(lo, hi, 2.0);
    w.step(FIXED_DT);
    assert!(there(&w) == 0 && w.terrain.columns_waiting() > 0, "asked of the threads, {} made by the step", there(&w));
    // (one of them dug before it is there: made in the step, dug once, and what its thread brings later leaves it as it is)
    let at = w.terrain.origin + DVec3::new(f64::from(keys[0].0) + 0.5, 0.0, f64::from(keys[0].1) + 0.5) * 0.64;
    let ground = w.terrain.ground_height_m(at.x, at.z);
    let at = at.with_y(ground);
    let dug = ModifyShape::Box { min: (at - 0.1).to_array(), max: (at + 0.1).to_array() };
    w.apply_command(Command::ModifyVolume { shape: dug, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
    let cells = |w: &VoxelWorld| w.terrain.columns[&keys[0]].volume.solid_count;
    // (made by the command, or taken from its thread, which had just made it)
    let (left, made) = (cells(&w), w.terrain.made_at_once);
    assert!(w.terrain.ground_height_m(at.x, at.z) < ground - 0.05, "{made} made, dug from {ground} to {}", w.terrain.ground_height_m(at.x, at.z));
    let mut steps = 1;
    while ready(&w) < keys.len() && steps < 110 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        w.step(FIXED_DT);
        steps += 1;
    }
    println!("{} columns there after {steps} steps, {made} made for the command", ready(&w));
    assert_eq!((ready(&w), w.terrain.made_at_once, cells(&w)), (keys.len(), made, left), "after {steps} steps: there, none more made in a step, the hole as it was");
    for _ in 0..1200 {
        w.step(FIXED_DT);
    }
    assert_eq!(there(&w), 0, "no longer wanted");
}

/// A world whose ground goes 40 m deep, a gallery dug in it along twenty columns, `depth` m under the ground, its columns gone: those columns, the
/// point over its middle, what each held as it left.
fn mined(threads: usize, depth: f64) -> Option<(VoxelWorld, Vec<(i32, i32)>, DVec3, Vec<TerrainColumn>)> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut loaded = load_scene("test-river", &FsAssetSource::new(scenes_dir)).unwrap();
    loaded.description.terrain.as_mut()?.blocks.as_mut()?.below = Some(4000);
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    if threads > 0 {
        w.terrain.start_pool(threads);
    }
    let key = w.terrain.col_coords(0.0, 0.0);
    let keys: Vec<(i32, i32)> = (0..20).map(|i| (key.0 + i - 10, key.1)).collect();
    let middle = |k: &(i32, i32)| w.terrain.origin + DVec3::new(f64::from(k.0) + 0.5, 0.0, f64::from(k.1) + 0.5) * 0.64;
    let places: Vec<DVec3> = keys.iter().map(middle).collect();
    let top = places.iter().map(|p| w.terrain.ground_height_m(p.x, p.z)).fold(f64::INFINITY, f64::min);
    w.focus = places[10].with_y(top);
    w.terrain.preload_around(w.focus, 0, 4096);
    for p in &places {
        let (lo, hi) = (DVec3::new(p.x - 0.32, top - depth - 1.8, p.z - 0.25), DVec3::new(p.x + 0.32, top - depth, p.z + 0.25));
        let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
        w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
    }
    let _ = w.take_terrain_edits();
    let held: Vec<TerrainColumn> = keys.iter().map(|k| w.terrain.columns[k].clone()).collect();
    let t = std::time::Instant::now();
    for k in &keys {
        assert!(w.terrain.unload_column(*k));
    }
    println!("{depth} m deep: {} bricks edited, {} high, left in {:.2} ms", held.iter().map(|c| c.edited_bricks.len()).sum::<usize>(), held[0].volume.dims.y, ms(t));
    let _ = w.take_terrain_edits();
    w.terrain.put_in_step = 0;
    let at = w.focus;
    Some((w, keys, at, held))
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Wait for the threads to have made what they are asked, none of it taken yet (`before`: what they had made before it was asked).
fn all_made(w: &VoxelWorld, before: u64) {
    let t = std::time::Instant::now();
    while w.terrain.pool_made().0 < before + w.terrain.columns_waiting() as u64 {
        assert!(t.elapsed().as_secs() < 60, "the threads made {} of {}", w.terrain.pool_made().0 - before, w.terrain.columns_waiting());
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::thread::sleep(std::time::Duration::from_millis(60));
}

/// A column that came back holds what it held as it left: its cells, its edits, its mass; its revision, one it never had.
fn as_it_left(k: (i32, i32), was: &TerrainColumn, now: &TerrainColumn) {
    let by0 = |c: &TerrainColumn| c.y_min_cm.div_euclid(16);
    let edits = |c: &TerrainColumn| {
        let mut l: Vec<[i32; 3]> = c.edited_bricks.iter().map(|b| b.coords()).map(|[x, y, z]| [x as i32, by0(c) + y as i32, z as i32]).collect();
        l.sort_unstable();
        l
    };
    assert_eq!(edits(was), edits(now), "{k:?}: its edits");
    let lo = was.y_min_cm.max(now.y_min_cm);
    let hi = (was.y_min_cm + was.volume.dims.y).min(now.y_min_cm + now.volume.dims.y);
    assert!(edits(was).iter().all(|e| e[1] * 16 >= lo && e[1] * 16 < hi), "{k:?}: as deep as its edits");
    for y in lo..hi {
        for z in 0..64 {
            for x in 0..64 {
                assert_eq!(was.volume.get(x, y - was.y_min_cm, z), now.volume.get(x, y - now.y_min_cm, z), "{k:?}: cell {x} {y} {z}");
            }
        }
    }
    assert!(now.revision > was.revision, "{k:?}: never a revision it had");
}

/// The columns of a gallery come back a few a step, the nearest first, as they left, whatever its depth: the threads put its edits in them, no
/// step does. Those not taken yet are not here for who asks.
#[test]
fn dug_columns_come_back_a_few_a_step_as_they_left() {
    for depth in [2.0, 30.0] {
        let Some((mut w, keys, at, held)) = mined(6, depth) else { return };
        let before = w.terrain.pool_made().0;
        assert_eq!(w.terrain.stream_around(at, 1, 8), 0);
        assert_eq!(w.terrain.columns_waiting(), keys.len(), "all asked for at once");
        all_made(&w, before);
        let (mut there, mut steps, mut most): (Vec<(i32, i32)>, u64, f64) = (Vec::new(), 1, 0.0);
        while there.len() < keys.len() {
            steps += 1;
            let t = std::time::Instant::now();
            w.terrain.stream_around(at, steps, 8);
            most = most.max(ms(t));
            let came: Vec<(i32, i32)> = keys.iter().filter(|k| !there.contains(k) && w.terrain.columns.contains_key(k)).copied().collect();
            assert!(!came.is_empty() && came.len() <= EDITED_A_STEP, "{} columns in one step, {most:.2} ms", came.len());
            there.extend(came);
            let far = |k: &(i32, i32)| w.terrain.distance_to_col(k.0, k.1, at);
            for k in keys.iter().filter(|k| !there.contains(k)) {
                assert!(there.iter().all(|t| far(t) <= far(k)), "{k:?} waits behind a farther one");
                assert!(w.terrain.is_pending(k.0, k.1) && w.terrain.terrain_cell(k.0 * 64, 0, k.1 * 64).is_none(), "{k:?} is not here yet");
                assert!(w.terrain.stored.contains_key(k), "{k:?}: its edits kept until it is");
            }
        }
        println!("{depth} m deep: back in {} steps, {most:.2} ms the longest, {} bricks put back by the steps", steps - 1, w.terrain.put_in_step);
        assert_eq!(w.terrain.put_in_step, 0, "{depth} m deep: bricks put back by the steps");
        assert!(w.terrain.stored.is_empty() && w.take_terrain_edits().is_empty(), "nothing kept aside, nothing to draw again");
        for (k, was) in keys.iter().zip(&held) {
            let now = &w.terrain.columns[k];
            as_it_left(*k, was, now);
            let mass = tp_world::crater_carve::column_mass(&now.volume, &w.palette);
            assert!((now.mass - mass).abs() < 1e-6 * mass, "{k:?}: {} kg, its cells {mass}", now.mass);
        }
        w.refresh_statics();
        assert_eq!(w.static_view_problem(), None);
    }
}

/// What the physics waits for passes first, beside the count: ten pinned columns of a gallery, its farthest, come at one step with the eight nearest
/// of the others.
#[test]
fn the_pinned_columns_come_first_beside_the_count() {
    let Some((mut w, keys, at, _)) = mined(6, 4.0) else { return };
    let far = |w: &VoxelWorld, k: &(i32, i32)| w.terrain.distance_to_col(k.0, k.1, at);
    let mut by_distance = keys.clone();
    by_distance.sort_by(|a, b| far(&w, a).total_cmp(&far(&w, b)));
    let pins: FxHashSet<(i32, i32)> = by_distance[10..].iter().copied().collect();
    let before = w.terrain.pool_made().0;
    w.terrain.update_stream(&[at], &pins, None, None, 1, 8);
    all_made(&w, before);
    w.terrain.update_stream(&[at], &pins, None, None, 2, 8);
    let (here, not): (Vec<_>, Vec<_>) = by_distance.iter().copied().partition(|k| w.terrain.columns.contains_key(k));
    assert!(pins.iter().all(|k| here.contains(k)), "the pinned ones");
    assert_eq!((here.len(), not.len()), (pins.len() + EDITED_A_STEP, 10 - EDITED_A_STEP));
    assert!(not.iter().all(|n| here.iter().filter(|h| !pins.contains(*h)).all(|h| far(&w, h) <= far(&w, n))), "the nearest of the others");
}

/// A gallery's column asked for, then written before it is taken: by a command, by a mirror's server, by a crater that reaches it. It holds
/// what it held and what was written, once.
#[test]
fn a_column_written_since_it_was_asked_for_holds_what_was_written() {
    let hole = |w: &mut VoxelWorld, at: DVec3| {
        let shape = ModifyShape::Box { min: (at - 0.12).to_array(), max: (at + 0.12).to_array() };
        w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
    };
    let cell = |w: &VoxelWorld, p: DVec3| {
        let q = ((p - w.terrain.origin) * 100.0).floor().as_ivec3();
        w.terrain.terrain_cell(q.x, q.y, q.z)
    };
    // (dug by a command while its thread makes it, gone again before what the thread made is taken)
    let Some((mut w, keys, at, _)) = mined(6, 4.0) else { return };
    let k = keys[10];
    let under = at - DVec3::Y * 2.0;
    let before = w.terrain.pool_made().0;
    w.terrain.stream_around(at, 1, 8);
    hole(&mut w, under);
    assert_eq!(cell(&w, under), Some(0), "dug");
    let held = w.terrain.columns[&k].clone();
    w.terrain.unload_column(k);
    all_made(&w, before);
    for tick in 2..8 {
        w.terrain.stream_around(at, tick, 8);
        all_made(&w, 0);
    }
    assert_eq!(cell(&w, under), Some(0), "still dug");
    as_it_left(k, &held, &w.terrain.columns[&k]);

    // (a server's bricks for a mirror's column on its way)
    let Some((mut w, keys, at, held)) = mined(6, 4.0) else { return };
    let (k, was) = (keys[10], &held[10]);
    let before = w.terrain.pool_made().0;
    w.terrain.stream_around(at, 1, 8);
    all_made(&w, before);
    let brick = |y: i32, m: u8| StoredBrick { at: [1, y, 2], runs: tp_voxel::encode_brick_vec(&[m; 4096]) };
    let new = was.y_min_cm.div_euclid(16) + 3;
    let old = was.edited_bricks.iter().map(|b| b.coords()).find(|c| c[0] == 1 && c[2] == 2).map(|c| was.y_min_cm.div_euclid(16) + c[1] as i32).unwrap();
    let stone = w.palette.material_index("stone").unwrap();
    w.apply_remote_bricks(k, vec![brick(new, 0), brick(old, stone)]);
    for tick in 2..5 {
        w.terrain.stream_around(at, tick, 8);
    }
    let now = &w.terrain.columns[&k];
    let read = |y: i32| now.volume.brick_data(BrickKey::new(1, (y - now.y_min_cm.div_euclid(16)) as u32, 2))[7];
    assert_eq!((read(new), read(old)), (0, stone), "the server's word");
    assert_eq!(now.edited_bricks.len(), was.edited_bricks.len() + 1);
    assert_eq!(w.terrain.put_in_step, was.edited_bricks.len() as u64 + 1, "that column's alone, once");
    let mass = tp_world::crater_carve::column_mass(&now.volume, &w.palette);
    assert!((now.mass - mass).abs() < 1e-6 * mass, "{} kg, its cells {mass}", now.mass);

    // (a crater on the gallery's columns while they are on their way: what is not edited is carved, as in a world whose steps make them)
    let (Some((mut w, keys, at, _)), Some((mut other, ..))) = (mined(6, 4.0), mined(0, 4.0)) else { return };
    let before = w.terrain.pool_made().0;
    w.terrain.stream_around(at, 1, 8);
    all_made(&w, before);
    let c = (at - DVec3::Y * 3.0 - w.terrain.origin) * 100.0;
    for w in [&mut w, &mut other] {
        w.terrain.add_made_crater(tp_scene::Crater::Sphere([c.x, c.y, c.z, 150.0, 5.0]));
    }
    for tick in 2..5 {
        w.terrain.stream_around(at, tick, 8);
        other.terrain.stream_around(at, tick, 4096);
    }
    assert_eq!(w.terrain.put_in_step, 0);
    for k in keys {
        same_column("after a crater", k, &w.terrain.columns[&k], &other.terrain.columns[&k]);
    }
}
