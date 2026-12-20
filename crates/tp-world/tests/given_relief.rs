//! A world on a relief a game gives by tiles asks for few of them: its sea, near and far, is read as coarsely as its maps are, not by the
//! finest tiles, which no memory would hold.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use tp_scene::{FsAssetSource, GivenRelief, ReliefTile, TILE_BORDER, TILE_NODES, TILE_SIDE, TileAt, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

/// A beach: the ground rises along x, its sea where x is under -6 m.
struct Beach(AtomicUsize);

const HALF: i32 = 1_200_000;

impl GivenRelief for Beach {
    fn print(&self) -> u64 {
        3
    }
    fn step(&self) -> i32 {
        12
    }
    fn extent(&self) -> [[i32; 2]; 2] {
        [[-HALF; 2], [HALF; 2]]
    }
    fn tile(&self, at: TileAt, out: &mut ReliefTile) {
        self.0.fetch_add(1, Ordering::Relaxed);
        let x = |n: i32| -HALF as f64 + ((at.x * TILE_NODES + n - TILE_BORDER) * (12 << at.level)) as f64;
        out.heights = (0..TILE_SIDE * TILE_SIDE).map(|k| (2_060.0 + 0.1 * x((k % TILE_SIDE) as i32)).clamp(1_000.0, 9_000.0) as f32).collect();
        out.slack = if at.level > 0 { [(12 << at.level) as f32 * 0.1; 2] } else { [0.0; 2] };
    }
}

#[test]
fn a_world_on_a_given_relief_asks_for_few_tiles() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let mut scene = load_scene("test-sea", &FsAssetSource::new(dir)).unwrap();
    let (beach, d) = (Arc::new(Beach(AtomicUsize::new(0))), &mut scene.description);
    let t = d.terrain.as_mut().unwrap();
    (t.origin, t.scatter) = ([0.0, -20.0, 0.0], None);
    t.generator.params.insert("heightmap".into(), json!({}));
    t.give_relief(Arc::clone(&beach) as _).unwrap();
    d.water.as_mut().unwrap().sea.as_mut().unwrap().point = Some([-80.0, 0.0]);
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    w.play_water(&scene, 1);
    let asked = beach.0.load(Ordering::Relaxed);
    println!("{asked} tiles for the world and its sea");
    assert!(asked < 600, "{asked} tiles");
    // (the sea where the ground is under it, a hundred metres away and two kilometres away)
    let near = w.water.sea_map.as_ref().expect("the sea's map");
    assert!(near.near(-100.0, 40.0) && !near.near(20.0, 40.0));
    let far = w.water.sea_far.as_ref().expect("the far sea's map");
    assert!(far.near(-2_000.0, 500.0) && !far.near(1_500.0, 500.0));
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    assert!(w.water_level_at(-30.0, 0.0, None).is_some() && w.water_level_at(30.0, 0.0, None).is_none());
}

#[test]
fn overhead_rays_use_the_coarse_envelope_of_a_given_relief() {
    use tp_math::DVec3;
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let mut scene = load_scene("test-sea", &FsAssetSource::new(dir)).unwrap();
    let beach = Arc::new(Beach(AtomicUsize::new(0)));
    let t = scene.description.terrain.as_mut().unwrap();
    (t.origin, t.scatter, t.extent) = ([0.0, -20.0, 0.0], None, None);
    t.generator.params.insert("heightmap".into(), json!({}));
    t.give_relief(Arc::clone(&beach) as _).unwrap();
    let w = VoxelWorld::from_loaded_scene(&scene);
    let at = |i: i32| DVec3::new(i as f64 * 8.0, 150.0, 25.0);
    for pass in 0..2 {
        let start = std::time::Instant::now();
        let before = beach.0.load(Ordering::Relaxed);
        for i in -128..128 {
            let (o, d) = if pass == 0 { (at(i), DVec3::X) } else { (at(-i), -DVec3::X) };
            assert!(w.raycast(o, d, 16.0).is_none());
            assert!(w.raycast(o, -d, 3.0).is_none());
        }
        let made = beach.0.load(Ordering::Relaxed) - before;
        println!("pass {pass}, 512 rays, {made} more tiles, {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        assert!(made < 64, "{made} tiles");
        let job = w.terrain.job_ro.as_ref().unwrap();
        for i in -128..128 {
            assert!(job.has_top_at_world(at(i).x, at(i).z));
        }
        assert!(beach.0.load(Ordering::Relaxed) - before < 64);
    }
    let hit = w.raycast(DVec3::new(-8.0, 1.0, 25.0), DVec3::X, 20.0).expect("a rising slope");
    assert!((hit.point.x - 4.0).abs() < 0.2, "{hit:?}");
}

#[test]
fn the_coarse_envelope_preserves_fine_holes_and_peaks() {
    struct Notches;
    impl GivenRelief for Notches {
        fn print(&self) -> u64 { 4 }
        fn step(&self) -> i32 { 16 }
        fn extent(&self) -> [[i32; 2]; 2] { [[-8192; 2], [8192; 2]] }
        fn tile(&self, at: TileAt, out: &mut ReliefTile) {
            out.heights = (0..TILE_SIDE * TILE_SIDE).map(|k| {
                let x = at.x * TILE_NODES + (k % TILE_SIDE) as i32 - TILE_BORDER - 512;
                match (at.level, x) {
                    (0, -1) => 0.0,
                    (0, 1) => 2000.0,
                    _ => 1000.0,
                }
            }).collect();
            out.slack = if at.level > 0 { [1000.0; 2] } else { [0.0; 2] };
        }
    }
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let mut scene = load_scene("test-sea", &FsAssetSource::new(dir)).unwrap();
    let t = scene.description.terrain.as_mut().unwrap();
    (t.origin, t.scatter, t.extent) = ([0.0; 3], None, None);
    // A spline would smooth the single zero-height node into a positive surface.
    t.generator.params.insert("heightmap".into(), json!({"shape": "linear"}));
    t.give_relief(Arc::new(Notches)).unwrap();
    let w = VoxelWorld::from_loaded_scene(&scene);
    let job = w.terrain.job_ro.as_ref().unwrap();
    for x in [-0.16, 0.0, 0.16] {
        assert_eq!(job.has_top_at_world(x, 0.0), job.top_at_world(x, 0.0).is_some());
    }
    assert!(!job.has_top_at_world(-0.16, 0.0));
    let hit = w.raycast(tp_math::DVec3::new(-1.0, 19.0, 0.0), tp_math::DVec3::X, 2.0).unwrap();
    assert!((hit.point.x - 0.16).abs() < 0.1);
}
