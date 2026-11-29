//! A scene's actors made of models (`model_actors.rs`) against the oracle's: test-modeles' walkers stepped without bodies, their
//! paths walked straight as the oracle's world without physics walks them (`tests/data/test-modeles-walk.json`: 240 steps), each
//! actor's root, yaw and clip time and its parts' poses; then on their walker bodies, over the scene's floor.

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

fn world() -> Option<VoxelWorld> {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return None;
    }
    Some(VoxelWorld::from_loaded_scene(&load_scene("test-modeles", &FsAssetSource::new(dir)).unwrap()))
}

#[test]
fn scene_actors_walk_and_pose_as_the_oracles_without_bodies() {
    let Some(mut w) = world() else { return };
    w.model_actors.bodies = false;
    let golden: Value = serde_json::from_str(include_str!("data/test-modeles-walk.json")).unwrap();
    let frames = golden["frames"].as_array().unwrap();
    assert_eq!(w.model_actors.list.len(), 3);
    let (mut worst_root, mut worst_pose) = (0.0f64, 0.0f64);
    let mut step = 0;
    for f in frames {
        let at = f["step"].as_u64().unwrap();
        while step < at {
            w.step(FIXED_DT);
            step += 1;
        }
        for g in f["actors"].as_array().unwrap() {
            let id = g["id"].as_str().unwrap();
            let a = w.model_actors.list.iter().find(|a| a.id == id).unwrap();
            for k in 0..3 {
                worst_root = worst_root.max((a.p[k] - g["p"][k].as_f64().unwrap()).abs());
            }
            worst_root = worst_root.max((a.yaw - g["yaw"].as_f64().unwrap()).abs()).max((a.time - g["time"].as_f64().unwrap()).abs());
            for (k, pose) in g["poses"].as_array().unwrap().iter().enumerate() {
                let o = &w.objects[a.parts[k]];
                let (p, q) = (o.position.to_array(), [o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w]);
                for c in 0..3 {
                    worst_pose = worst_pose.max((p[c] - pose["p"][c].as_f64().unwrap()).abs());
                }
                for c in 0..4 {
                    worst_pose = worst_pose.max((q[c] - pose["q"][c].as_f64().unwrap()).abs());
                }
            }
        }
    }
    eprintln!("240 steps of 3 actors: roots {worst_root:e}, parts {worst_pose:e} from the oracle's");
    assert!(worst_root < 1e-9 && worst_pose < 1e-9, "roots {worst_root:e}, parts {worst_pose:e} from the oracle's");
}

#[test]
fn scene_actors_walk_their_paths_on_bodies() {
    let Some(mut w) = world() else { return };
    let start: Vec<DVec3> = w.model_actors.list.iter().map(|a| DVec3::from_array(a.p)).collect();
    let mut walked = vec![0.0f64; 3];
    let mut last = start.clone();
    for _ in 0..240 {
        w.step(FIXED_DT);
        for (k, a) in w.model_actors.list.iter().enumerate() {
            let p = DVec3::from_array(a.p);
            walked[k] += (p - last[k]).length();
            last[k] = p;
        }
    }
    for (k, a) in w.model_actors.list.iter().enumerate() {
        let floor = w.terrain.ground_height_m(a.p[0], a.p[2]);
        eprintln!("{}: walked {:.2} m in 4 s, feet at {:.3} m (the floor's top {:.3})", a.id, walked[k], a.p[1], floor);
        let pace = match a.id.as_str() {
            "marcheur" => 1.4,
            "coureur" => 3.5,
            _ => 0.0,
        };
        // (never faster than its pace; at least half of it over 4 s, its corners and its start from rest included)
        assert!(walked[k] <= pace * 4.0 + 1e-6 && walked[k] >= pace * 2.0, "{}: {:.2} m at {pace} m/s", a.id, walked[k]);
        // (its parts posed about its root: the hips within a metre of its feet)
        let hips = &w.objects[a.parts[0]];
        assert!((hips.position - DVec3::from_array(a.p)).length() < 1.0, "{}: its hips at its root", a.id);
    }
    let _ = start;
}

/// The game's `demo` with Erika read from her FBX (Mixamo, on this computer only: skipped without it): its two actors built with their
/// 22 parts each, on their bodies; neither has a path (the game moves them by its commands), so each stays where it stands, on the
/// ground, its idle clip played, its parts posed about it.
#[test]
fn the_demos_actors_from_erikas_fbx_stand_and_play_their_clip() {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/examples/demo-game-toopetitcraft/scenes");
    if !dir.join("models/local/erika-archer.fbx").is_file() {
        eprintln!("Erika (Mixamo, local only) not found: skipped");
        return;
    }
    let t = std::time::Instant::now();
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("demo", &FsAssetSource::new(dir)).unwrap());
    let built = t.elapsed().as_secs_f64();
    assert_eq!(w.model_actors.list.len(), 2);
    let start: Vec<([f64; 3], Vec<DVec3>)> = w
        .model_actors
        .list
        .iter()
        .map(|a| (a.p, a.parts.iter().map(|&o| w.objects[o].position).collect()))
        .collect();
    let t = std::time::Instant::now();
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    eprintln!("demo built in {built:.1} s, 60 steps in {:.2} s", t.elapsed().as_secs_f64());
    for (a, (p0, parts0)) in w.model_actors.list.iter().zip(&start) {
        assert_eq!(a.parts.len(), 22, "{}: Erika's parts", a.id);
        let moved = (DVec3::from_array(a.p) - DVec3::from_array(*p0)).length();
        let floor = w.terrain.ground_height_m(a.p[0], a.p[2]);
        let posed = a.parts.iter().zip(parts0).map(|(&o, q)| (w.objects[o].position - *q).length()).fold(0.0f64, f64::max);
        eprintln!("{}: moved {moved:.3} m, feet at {:.3} m over the ground's {floor:.3}, clip time {:.2} s, a part moved {posed:.3} m", a.id, a.p[1], a.time);
        assert!(moved < 0.1, "{}: it stays where it stands", a.id);
        assert!((a.p[1] - floor).abs() < 0.1, "{}: on the ground", a.id);
        assert!(a.time > 0.5 && posed > 1e-4, "{}: its clip played", a.id);
        let hips = &w.objects[a.parts[0]];
        assert!((hips.position - DVec3::from_array(a.p)).length() < 1.5, "{}: its parts about its root", a.id);
    }
}
