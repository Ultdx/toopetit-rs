//! Moving bodies over ground that is not loaded: they read none of the relief it would be made from, wait where it could touch them, and go on as they were
//! once its columns are there.

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;
use tp_world::{Command, FIXED_DT, Mode, VoxelWorld};

/// The steps a body is held at most (`ground_wait::WAIT_MOST`): past them it goes on, and reads the relief.
const WAIT_MOST: u32 = 180;
/// How long the terrain's threads are given to make the columns waited for.
const LONGEST: std::time::Duration = std::time::Duration::from_secs(120);

/// A world whose rock is displaced in volume (ledges, fissures), its columns loaded about its focus alone, 6 m around.
fn cliffs() -> Option<VoxelWorld> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let loaded = load_scene("test-cliffs", &FsAssetSource::new(dir)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // (its own crate, 63 m away: it waits for its ground too)
    let own: Vec<ObjectId> = w.objects.iter().filter(|(_, o)| o.mode == Mode::Rigid).map(|(id, _)| id).collect();
    for id in own {
        w.remove_object(id);
    }
    w.focus = DVec3::ZERO;
    w.terrain.preload_around(w.focus, 0, 4096);
    w.refresh_statics();
    Some(w)
}

/// A slab of stone that is a piece of something: its columns are asked for while it is awake alone.
fn piece(w: &mut VoxelWorld, name: &str, dims: [i32; 3], at: DVec3, turn: DQuat) -> ObjectId {
    let stone = w.palette.material_index("stone").unwrap();
    let mut v = SparseVolume::new(IVec3::from_array(dims));
    for i in 0..dims.iter().product::<i32>() {
        v.set(i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1]), stone);
    }
    let id = w.add_object(name, Mode::Rigid, v, at, turn);
    w.objects[id].fragment = true;
    id
}

/// Eight slabs just over the rock, 30 to 60 m from the focus: no column of theirs is loaded.
fn slabs(w: &mut VoxelWorld) -> Vec<ObjectId> {
    let ids: Vec<ObjectId> = (0..8)
        .map(|i| {
            let (x, z) = (30.0 + 4.0 * f64::from(i), -20.0 + 7.0 * f64::from(i % 3));
            let top = (0..=8).flat_map(|a| (0..=6).map(move |b| (0.1 * f64::from(a), 0.1 * f64::from(b))));
            let top = top.filter_map(|(a, b)| w.terrain.pristine_top_at(x + a, z + b)).fold(f64::NEG_INFINITY, f64::max);
            piece(w, &format!("slab{i}"), [80, 20, 60], DVec3::new(x, top + 0.02, z), DQuat::IDENTITY)
        })
        .collect();
    for id in &ids {
        let (lo, hi) = w.objects[*id].world_aabb();
        assert!(w.terrain.columns_under(lo, hi, 0.1).iter().all(|k| !w.terrain.columns.contains_key(k)));
    }
    ids
}

/// The cells of an object that are in the ground (parts of a hundred), and whether it bears on something: matter within 3 cm under one of its cells.
fn lies(w: &VoxelWorld, id: ObjectId) -> (f64, bool) {
    let o = &w.objects[id];
    let (lo, hi) = o.world_aabb();
    let mut c = w.static_matter.cursor();
    c.prepare(lo - 0.1, hi + 0.1, true, |x| x == id, false);
    let d = o.volume.dims;
    let (mut inside, mut all, mut borne) = (0, 0, false);
    for i in (0..d.x * d.y * d.z).filter(|i| i % 7 == 0) {
        let cell = IVec3::new(i % d.x, i / d.x % d.y, i / (d.x * d.y));
        let p = o.position + o.rotation * ((cell.as_dvec3() + 0.5) * 0.01);
        let full = c.at(p.x, p.y, p.z) != 0;
        all += 1;
        inside += u32::from(full);
        borne |= full || c.at(p.x, p.y - 0.03, p.z) != 0;
    }
    (100.0 * f64::from(inside) / f64::from(all), borne)
}

/// The bodies held until their ground is loaded, by name.
fn waiting(w: &VoxelWorld) -> Vec<String> {
    w.objects.values().filter(|o| o.body.is_some_and(|h| w.physics.held_motion(h).is_some())).map(|o| o.name.clone()).collect()
}

/// Its speed, whichever way (m/s).
fn speed(w: &VoxelWorld, id: ObjectId) -> f64 {
    w.objects[id].body.and_then(|h| w.physics.body_pose(h)).map_or(0.0, |b| b.2.length())
}

#[test]
fn bodies_over_ground_that_is_not_loaded_read_none_of_its_relief() {
    let Some(mut w) = cliffs() else { return };
    w.terrain.start_pool(3);
    let ids = slabs(&mut w);
    let (mut most, mut waited, mut steps, mut ms) = (0, 0, 0, 0.0f64);
    // (their columns come from the terrain's threads, a few steps after they are asked for)
    // (told by the clock, not by steps: what the terrain's threads take depends on the machine)
    let begun = std::time::Instant::now();
    while begun.elapsed() < LONGEST && (steps < 5 || w.stats.waiting > 0 || ids.iter().any(|&i| speed(&w, i) > 0.02)) {
        w.step(FIXED_DT);
        if steps < WAIT_MOST {
            most = most.max(w.stats.physics.contact_stats.reliefs);
        }
        waited = waited.max(w.stats.waiting);
        ms = ms.max(w.stats.physics.contacts_ms);
        if w.stats.waiting > 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        steps += 1;
    }
    println!("{most} reliefs read in a step at the most, its contacts {ms:.1} ms, {waited} bodies waiting at once, {steps} steps");
    let left = waiting(&w);
    println!("waited {:.1} s, still waiting: {left:?}", begun.elapsed().as_secs_f64());
    assert_eq!((most, waited, left.len()), (0, ids.len(), 0), "reliefs read in a step, bodies that waited, still waiting ({left:?})");
    for id in ids {
        let (inside, borne) = lies(&w, id);
        assert!(borne && inside < 6.0, "{} at {:.2?}: {inside:.1} % of it in the ground, borne {borne}", w.objects[id].name, w.objects[id].position);
    }
}

#[test]
fn a_body_waits_with_its_motion_and_goes_on_with_it() {
    let Some(mut w) = cliffs() else { return };
    // (its columns come from another thread, a step after they are asked for at the soonest)
    w.terrain.start_pool(1);
    let id = piece(&mut w, "thrown", [20, 20, 20], DVec3::new(40.0, 0.0, -20.0), DQuat::from_rotation_y(0.4));
    let top = w.relief_top(DVec3::new(39.0, 0.0, -21.0), DVec3::new(41.0, 0.0, -19.0), DVec3::ZERO);
    let at = DVec3::new(40.0, top + 0.1, -20.0);
    w.apply_command(Command::SetPose { object: id, position: at, rotation: DQuat::from_rotation_y(0.4) });
    let v = DVec3::new(6.0, 1.0, -2.0);
    w.apply_command(Command::SetVelocity { object: id, linear: v, angular: Some(DVec3::new(0.0, 3.0, 0.0)) });
    w.step(FIXED_DT);
    let h = w.objects[id].body.unwrap();
    let (p, _, told, _, _) = w.physics.body_pose(h).unwrap();
    assert_eq!((waiting(&w), told), (vec!["thrown".to_string()], DVec3::ZERO), "held, and told still");
    assert!(p.distance(at) < 1e-4, "where it was: {p:?} for {at:?}");

    // (saved while it waits, it is loaded with the motion it goes on with)
    let s = w.save_object(id, true).unwrap();
    assert!(!s.asleep && DVec3::from_array(s.v).distance(v) < 1e-4 && (s.w[1] - 3.0).abs() < 1e-4, "saved asleep {} at {:?}, {:?}", s.asleep, s.v, s.w);
    let mut again = cliffs().unwrap();
    let back = again.load_object(&s).unwrap();
    let kept = |w: &VoxelWorld, id: ObjectId| w.physics.held_motion(w.objects[id].body.unwrap());
    again.terrain.start_pool(1);
    again.step(FIXED_DT);
    assert_eq!(kept(&again, back).map(|m| m.0.distance(v) < 1e-4), Some(true), "loaded, it waits with {:?}", kept(&again, back));

    // (what pushes it meanwhile is not lost)
    w.apply_command(Command::Push { object: id, impulse: DVec3::new(0.0, 0.0, 40.0), point: None });
    let pushed = kept(&w, id).expect("held still").0;
    assert!(pushed.z > v.z + 0.5 && (pushed.x - v.x).abs() < 1e-3, "{pushed:?} after a push");

    let (mut left, mut lands) = (None, false);
    for w in [&mut w, &mut again] {
        let begun = std::time::Instant::now();
        let mut free = 0;
        while free < 900 && begun.elapsed() < LONGEST {
            w.step(FIXED_DT);
            free += u32::from(w.stats.waiting == 0);
            let id = w.objects.iter().find(|(_, o)| o.name == "thrown").unwrap().0;
            match w.stats.waiting {
                0 if left.is_none() => left = Some((speed(w, id), w.objects[id].position.distance(p))),
                0 => {}
                _ => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
            lands = w.stats.waiting == 0 && speed(w, id) < 0.02;
        }
        let id = w.objects.iter().find(|(_, o)| o.name == "thrown").unwrap().0;
        let (fast, far) = left.take().expect("let go once its ground is there");
        assert!(fast > 5.5 && far < 0.2, "let go at {fast:.2} m/s, {far:.3} m from where it waited");
        let (inside, borne) = lies(w, id);
        assert!(lands && borne && inside < 6.0, "it lies on the ground: at {:.2?}, {inside:.1} % in it, borne {borne}", w.objects[id].position);
    }
}

#[test]
fn a_body_thrown_over_ground_that_is_not_loaded_goes_on_through_the_air() {
    let Some(mut w) = cliffs() else { return };
    w.terrain.start_pool(2);
    let from = DVec3::new(20.0, w.relief_top(DVec3::new(15.0, 0.0, -10.0), DVec3::new(70.0, 0.0, -10.0), DVec3::ZERO) + 12.0, -10.0);
    let id = piece(&mut w, "thrown", [16, 16, 16], from, DQuat::IDENTITY);
    w.apply_command(Command::SetVelocity { object: id, linear: DVec3::new(30.0, 4.0, 0.0), angular: None });
    let (mut air, mut most, mut unloaded) = (0, 0, 0);
    let mut last = from;
    // (as the solver moves a body nothing holds: its weight in eight parts of a step, its place after each, the air's drag once the step is over)
    let drag = 1.0 / (1.0 + f64::from(w.objects[id].linear_damping) * FIXED_DT);
    let (mut falls, mut speed) = (from, DVec3::new(30.0, 4.0, 0.0));
    let begun = std::time::Instant::now();
    for k in (1..).take_while(|_| begun.elapsed() < LONGEST) {
        w.step(FIXED_DT);
        let o = &w.objects[id];
        for _ in 0..8 {
            speed.y -= 9.81 * FIXED_DT / 8.0;
            falls += speed * (FIXED_DT / 8.0);
        }
        speed *= drag;
        let (lo, hi) = o.world_aabb();
        // (nothing it could touch: the ground 0.2 m about it and where it goes in a step, 0.5 m, by whole columns of 0.64 m)
        let over = lo.y > w.relief_top(lo - 1.4, hi + 1.4, DVec3::ZERO) + 1.2;
        // (as it falls in the air, never held where nothing could touch it: held for one step, it would be 0.5 m behind)
        if air == k - 1 && over {
            air = k;
            most = most.max(w.stats.physics.contact_stats.reliefs);
            unloaded += u32::from(!w.static_matter.missing_columns(lo, hi).is_empty());
            assert!(waiting(&w).is_empty() && o.position.distance(falls) < 0.02, "step {k}: at {:.2?}, {falls:.2?} as it falls, waiting: {:?}", o.position, waiting(&w));
        }
        if w.stats.waiting > 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if k > 200 && last.distance(o.position) < 1e-5 && w.stats.waiting == 0 {
            break;
        }
        last = o.position;
    }
    println!("{air} steps in the air, {unloaded} of them over ground that was not loaded, down at {last:.1?}");
    assert!(air > 60 && unloaded > 10 && most == 0, "{air} steps in the air, {unloaded} over ground not loaded, {most} reliefs read in a step");
    let (inside, borne) = lies(&w, id);
    assert!(borne && inside < 6.0, "{inside:.1} % of it in the ground, borne {borne}");
}

/// Its columns are made before those of the ground a player comes to, and stay however many are loaded.
#[test]
fn the_ground_of_a_body_far_away_is_made_first_and_kept() {
    let Some(mut w) = cliffs() else { return };
    let ids = slabs(&mut w);
    let over = |w: &VoxelWorld| ids.iter().map(|&i| w.objects[i].world_aabb()).collect::<Vec<_>>();
    let mut keys: Vec<(i32, i32)> = over(&w).into_iter().flat_map(|(lo, hi)| w.terrain.columns_under(lo, hi, 0.1)).collect();
    keys.sort_unstable();
    keys.dedup();
    // (some 400 columns asked for about the place the player is at now, 8 made a step; fewer kept than those)
    w.focus = DVec3::new(-60.0, 0.0, 30.0);
    w.terrain.max_columns = 300;
    let need = keys.len().div_ceil(8) + 6;
    let mut looked = 0;
    for step in 1..=need + 60 {
        w.step(FIXED_DT);
        if step < need {
            continue;
        }
        for (&id, (lo, hi)) in ids.iter().zip(over(&w)) {
            let asleep = w.objects[id].body.and_then(|h| w.physics.body_pose(h)).is_none_or(|b| b.4);
            let missing = w.static_matter.missing_columns(lo, hi).len();
            assert!(asleep || missing == 0, "{} misses {missing} columns after {step} steps ({} asked for at first)", w.objects[id].name, keys.len());
            looked += usize::from(!asleep);
        }
    }
    println!("{} columns there within {need} steps, {looked} times a slab awake looked at after them", keys.len());
    assert!(looked > 0);
}

/// What a body flies over is told by five heights a column: no cell of the rock stands much over them.
#[test]
fn the_top_told_of_a_column_that_is_not_loaded_is_over_its_rock() {
    let Some(w) = cliffs() else { return };
    let (mut worst, mut columns) = (f64::NEG_INFINITY, 0);
    for (&(cx, cz), _) in &w.terrain.columns {
        let a = w.terrain.origin + DVec3::new(f64::from(cx), 0.0, f64::from(cz)) * 0.64;
        // (0.3 m more is counted over it: `ground_wait::BETWEEN`)
        let told = w.relief_top(a, a + DVec3::new(0.64, 0.0, 0.64), DVec3::ZERO);
        let tops = (0..16).flat_map(|i| (0..16).map(move |k| (0.04 * (f64::from(i) + 0.5), 0.04 * (f64::from(k) + 0.5))));
        let top = tops.filter_map(|(x, z)| w.terrain.pristine_top_at(a.x + x, a.z + z)).fold(f64::NEG_INFINITY, f64::max);
        worst = worst.max(top - told);
        columns += 1;
    }
    println!("{columns} columns, the rock {worst:.3} m over what is told of it at the most");
    assert!(columns > 200 && worst < 0.3, "{worst:.3} m over what is told");
}
