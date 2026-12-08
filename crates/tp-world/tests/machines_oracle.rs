//! The machines of `test-machines` against the oracle's (`kinematics.ts:Machines.advance`, 300 steps of 1/60 s):
//! every kinematic drive's pose, its own motion or a kinematic joint's, parents first.
//!
//! Golden poses written by the oracle under Node (`buildWorld(loadScene('test-machines')).machines`, advanced 300 times).

use std::path::Path;

use rustc_hash::FxHashMap;
use tp_physics::TransformPose;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

#[test]
fn test_machines_poses_match_the_oracle_after_300_steps() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-machines", &FsAssetSource::new(scenes_dir)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    // (the machines alone, as the oracle's: a parent that is not a drive keeps its pose)
    let parents: FxHashMap<_, _> = world
        .objects
        .iter()
        .map(|(id, o)| (id, TransformPose { p: o.position, q: o.rotation }))
        .collect();
    for _ in 0..300 {
        world.machines.advance(1.0 / 60.0, &parents);
    }
    let golden: FxHashMap<String, Vec<f64>> =
        serde_json::from_str(include_str!("data/test-machines-poses-300.json")).unwrap();
    let mut compared = 0usize;
    let mut worst = (0.0f64, String::new());
    for d in &world.machines.drives {
        let name = &world.objects[d.object].name;
        let Some(g) = golden.get(name) else {
            panic!("drive {name} is not one of the oracle's");
        };
        let p = d.pose.p;
        let mut q = d.pose.q;
        // (q and -q are the same turn)
        if q.x * g[3] + q.y * g[4] + q.z * g[5] + q.w * g[6] < 0.0 {
            q = -q;
        }
        let err = [p.x - g[0], p.y - g[1], p.z - g[2], q.x - g[3], q.y - g[4], q.z - g[5], q.w - g[6]]
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        if err > worst.0 {
            worst = (err, name.clone());
        }
        compared += 1;
    }
    assert_eq!(compared, golden.len(), "drives built: {compared}, oracle's: {}", golden.len());
    assert!(worst.0 < 1e-9, "worst pose error {:.3e} at {}", worst.0, worst.1);
}
