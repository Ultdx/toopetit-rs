//! What placing a patch of plants takes, at each scale the far levels ask for in turn, then for another job of the scene (`--ignored
//! --nocapture`, `SCENES=<dir> SCENE=<id> AT=<x,z> SIDE=<metres>`): the same test runs on an older engine beside this one.

use std::time::Instant;

use tp_scene::{FsAssetSource, TerrainChunkJob, build_scene_objects, load_scene, scatter_exclusions};

fn env(name: &str, otherwise: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| otherwise.into())
}

#[test]
#[ignore]
fn placing_costs() {
    let dir = env("SCENES", concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let id = env("SCENE", "test-cliffs");
    let at: Vec<f64> = env("AT", "15,0").split(',').map(|v| v.parse().unwrap()).collect();
    let half = env("SIDE", "60").parse::<f64>().unwrap() * 50.0;
    let loaded = load_scene(&id, &FsAssetSource::new(dir)).unwrap();
    let d = &loaded.description;
    let spec = d.terrain.clone().unwrap();
    let (x, z) = ((at[0] - spec.origin[0]) * 100.0, (at[1] - spec.origin[2]) * 100.0);
    let (lo, hi) = ([x - half, -1e6, z - half], [x + half, 1e6, z + half]);
    let exclusions = scatter_exclusions(&build_scene_objects(&loaded).unwrap());
    for who in ["first", "another"] {
        let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        job.exclusions = exclusions.clone();
        job.warm_probe().unwrap();
        for least in [160, 80, 40, 20, 0] {
            let t = Instant::now();
            job.warm_regions_lod(&[(lo, hi, least)]);
            let placed = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let n = job.instances_in_lod(lo, hi, least, false).len();
            println!("{id}, {who} job, plants of {least:>3} voxels and more: {n:>6} placed in {placed:>7.1} ms, read in {:>5.1}", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
