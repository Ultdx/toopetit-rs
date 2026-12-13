//! Queries near a displaced relief's cliffs, the columns made by their threads: an answer once its columns are there, whatever else is
//! asked of the threads.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, QueryFilter, VoxelWorld, WorldQueries};

#[test]
fn a_still_player_gets_steady_answers() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-cliffs", &FsAssetSource::new(dir)).unwrap());
    w.terrain.start_pool(4);
    // (on the path, half way up the cliffs)
    let x = 14.0;
    let eye = DVec3::new(x, w.terrain.ground_height_m(x, 15.0) + 1.6, 15.0);
    w.focus = eye;
    let mut settled = 0;
    for _ in 0..3000 {
        w.step(FIXED_DT);
        std::thread::sleep(std::time::Duration::from_millis(2));
        settled = if w.terrain.columns_waiting() == 0 && w.terrain.deepening_waiting() == 0 { settled + 1 } else { 0 };
        if settled > 60 {
            break;
        }
    }
    assert!(settled > 60, "the columns never settle: {} waiting", w.terrain.columns_waiting());
    let dirs: Vec<DVec3> = (0..64).map(|k| DVec3::new((k as f64 * 0.7).cos(), ((k % 9) as f64 - 5.0) * 0.12, (k as f64 * 0.7).sin()).normalize()).collect();
    let (mut pending, mut asked, mut flips) = (0, 0, 0);
    let mut last: Vec<Option<bool>> = vec![None; dirs.len()];
    for step in 0..600 {
        w.step(FIXED_DT);
        if step % 5 != 0 {
            continue;
        }
        let q = WorldQueries::new(&w);
        for (k, d) in dirs.iter().enumerate() {
            let wait = q.ray(eye, *d, 5.0, &QueryFilter::default()).is_err();
            asked += 1;
            pending += wait as i32;
            flips += last[k].is_some_and(|l| l != wait) as i32;
            last[k] = Some(wait);
        }
    }
    println!("{pending} of {asked} rays left pending, {flips} changes of mind; {} columns", w.terrain.columns.len());
    assert_eq!((pending, flips), (0, 0));
}

/// Beyond the columns loaded, a ray reads the relief as it will be made: its ledges and overhangs, told apart (`relief`), the same once
/// the columns are there. What was dug there makes it wait for them.
#[test]
fn an_unloaded_cliff_is_read_as_it_will_be() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    // (the rock alone: a bush is met once its column is there)
    let mut scene = load_scene("test-cliffs", &FsAssetSource::new(dir)).unwrap();
    scene.description.terrain.as_mut().unwrap().scatter = None;
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    let eye = DVec3::new(4.0, 9.0, 4.0);
    let rays: Vec<(DVec3, DVec3)> = (0..40)
        .map(|k| (eye + DVec3::new(0.0, (k % 8) as f64 * 0.7, (k / 8) as f64 * 1.3), DVec3::new(1.0, 0.07 * ((k % 5) as f64 - 2.0), 0.1 * ((k % 3) as f64 - 1.0)).normalize()))
        .collect();
    let cast = |w: &VoxelWorld| -> Vec<Option<(f64, bool)>> {
        let q = WorldQueries::new(w);
        rays.iter().map(|&(o, d)| q.ray(o, d, 20.0, &QueryFilter::default()).unwrap().map(|h| (h.t, h.relief))).collect()
    };
    w.focus = DVec3::new(-60.0, 5.0, -60.0);
    w.step(FIXED_DT);
    let before = cast(&w);
    w.focus = DVec3::new(14.0, 14.0, 6.0);
    for _ in 0..200 {
        w.step(FIXED_DT);
    }
    let after = cast(&w);
    let (mut read, mut hits, mut worst) = (0, 0, 0.0f64);
    for (a, b) in before.iter().zip(&after) {
        let (Some((ta, ra)), Some((tb, _))) = (a, b) else {
            assert_eq!(a.is_some(), b.is_some());
            continue;
        };
        hits += 1;
        read += *ra as i32;
        worst = worst.max((ta - tb).abs());
    }
    println!("{hits} rays met the cliffs, {read} of them read as generated, {:.1} cm from what is there at most", worst * 100.0);
    assert!(hits > 25 && read == hits && worst < 0.05);
}
