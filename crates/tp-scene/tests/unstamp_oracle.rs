//! A scattered object taken out of the terrain's render tree, as the oracle's (`TreeLod.unstamp` without a GPU generator:
//! `ChunkJob.instanceOf`, `instanceBricks`, `generateNode` skipping `unstamped`): golden `tools/oracle/dump_unstamp.mjs`
//! (`tests/data/unstamp/`): in `dunes` and `test-river`, the largest instance of each rule around the spawn, its instance record,
//! the level-0 bricks its matter can reach, and each of them as generated before and after it is taken out.

use std::path::Path;

use glam::DQuat;
use serde_json::Value;
use tp_scene::{FsAssetSource, TerrainChunkJob, build_scene_objects, load_scene, scatter_exclusions};
use tp_voxel::NodeContent;

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn sig(c: &NodeContent) -> String {
    match c {
        NodeContent::Empty => "u0".into(),
        NodeContent::Uniform(m) => format!("u{m}"),
        NodeContent::Detailed(c) => fnv(&c[..]),
    }
}

#[test]
fn a_scattered_object_taken_out_of_the_tree_as_in_the_oracle() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/unstamp");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("unstamp-golden.json")).unwrap()).unwrap();
    let f = |x: &Value| x.as_f64().unwrap();
    let mut objects = 0;
    for g in golden["scenes"].as_array().unwrap() {
        let id = g["id"].as_str().unwrap();
        let loaded = load_scene(id, &FsAssetSource::new(scenes)).unwrap();
        let d = &loaded.description;
        let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        // (the scene objects' footprints kept clear of the scattered objects, as the world's job: `TerrainField.exclude`)
        job.exclusions = scatter_exclusions(&build_scene_objects(&loaded).unwrap());
        for o in g["objects"].as_array().unwrap() {
            let name = o["id"].as_str().unwrap();
            let (rule, seed) = (o["rule"].as_u64().unwrap() as usize, o["seed"].as_i64().unwrap() as i32);
            let p = [f(&o["position"][0]), f(&o["position"][1]), f(&o["position"][2])];
            let q = &o["rotation"];
            let q = DQuat::from_xyzw(f(&q[0]), f(&q[1]), f(&q[2]), f(&q[3]));
            let dims = [0, 1, 2].map(|a| o["dims"][a].as_i64().unwrap() as i32);
            let inst = job.instance_of(name, rule, seed, (0, 0), p, q, dims);
            let gi = &o["inst"];
            let close = |a: f64, b: &Value| (a - f(b)).abs() <= 1e-9 * a.abs().max(1.0);
            for a in 0..3 {
                assert!(close(inst.p[a], &gi["p"][a]), "{name}: p {:?} against {}", inst.p, gi["p"]);
                assert!(close(inst.lo[a], &gi["lo"][a]) && close(inst.hi[a], &gi["hi"][a]), "{name}: box {:?} {:?} against {} {}", inst.lo, inst.hi, gi["lo"], gi["hi"]);
            }
            assert!(close(inst.cos, &gi["cos"]) && close(inst.sin, &gi["sin"]), "{name}: yaw");
            let mut bricks = job.instance_bricks(&inst).unwrap();
            bricks.sort();
            let want: Vec<[i32; 3]> = o["bricks"].as_array().unwrap().iter().map(|b| [0, 1, 2].map(|a| b[0][a].as_i64().unwrap() as i32)).collect();
            if bricks != want {
                let (a, b): (std::collections::BTreeSet<_>, std::collections::BTreeSet<_>) = (bricks.iter().collect(), want.iter().collect());
                let only: Vec<_> = a.difference(&b).take(8).collect();
                let missing: Vec<_> = b.difference(&a).take(8).collect();
                panic!("{name}: the bricks its matter can reach: {} against {}, here only {only:?}, missing {missing:?}", bricks.len(), want.len());
            }
            let mut differ = Vec::new();
            for (i, b) in o["bricks"].as_array().unwrap().iter().enumerate() {
                let k = bricks[i];
                let before = sig(&job.generate_node(0, k[0], k[1], k[2], true).unwrap().content);
                if before != b[1].as_str().unwrap() {
                    differ.push(format!("{k:?} before"));
                }
            }
            job.unstamped.insert(name.to_string());
            for (i, b) in o["bricks"].as_array().unwrap().iter().enumerate() {
                let k = bricks[i];
                let after = sig(&job.generate_node(0, k[0], k[1], k[2], true).unwrap().content);
                if after != b[2].as_str().unwrap() {
                    differ.push(format!("{k:?} after"));
                }
            }
            job.unstamped.remove(name);
            assert!(differ.is_empty(), "{id}: {name}: {} of {} bricks differ: {:?}", differ.len(), want.len(), &differ[..differ.len().min(12)]);
            objects += 1;
        }
    }
    assert_eq!(objects, 13);
}
