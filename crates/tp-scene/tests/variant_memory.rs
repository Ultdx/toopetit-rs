//! What a big tree's variants weigh in a job's memory: its volume, its reduced levels, and the grid of 2 cm they are made from (`TP_MEMORY=1`:
//! told by rule and level).

use std::path::Path;

use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

#[test]
fn a_big_trees_levels_are_told() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        return eprintln!("the landscape's relief not found: skipped");
    }
    let mut scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    // (its oak as tall as a pine of 15 m)
    let t = scene.description.terrain.as_mut().unwrap();
    let oak = t.scatter.as_ref().unwrap().iter().position(|r| r.id.as_deref() == Some("oak")).unwrap();
    t.scatter.as_mut().unwrap()[oak].dims = Some([900, 1500, 900]);
    let d = &scene.description;
    let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), scene.palette.clone());
    job.warm_probe().unwrap();
    let mut total = 0usize;
    for seed in 0..4 {
        let vol = job.variant_volume(oak, seed, false).unwrap();
        let dims = [vol.dims.x as usize, vol.dims.y as usize, vol.dims.z as usize];
        let volume = vol.bricks.len() * (4096 + 1024) + vol.uniform.len() * 8;
        let half = dims.iter().map(|d| d.div_ceil(2)).product::<usize>();
        let levels: Vec<usize> = (2..=7).map(|k| job.variant_cells(oak, seed, 1 << k).unwrap().cells.len()).collect();
        let sum: usize = levels.iter().sum();
        total += sum;
        println!(
            "variant {seed}: {dims:?} voxels, volume {:.1} MB in {} bricks; the grid of 2 cm made for its levels {:.1} MB; levels 4 cm to 128 cm {:.1} MB ({:?})",
            volume as f64 / 1e6,
            vol.bricks.len(),
            half as f64 / 1e6,
            sum as f64 / 1e6,
            levels.iter().map(|l| l / 1000).collect::<Vec<_>>()
        );
    }
    println!("four variants' levels in one job: {:.1} MB", total as f64 / 1e6);
}

/// Two jobs of a scene (the renderer's, a thread's) hold one copy of a variant's volume and of its reduced cells, whichever made them first.
#[test]
fn the_jobs_of_a_scene_share_a_variants_cells() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.join("worlds/test-landscape/relief.bin").is_file() {
        return eprintln!("the landscape's relief not found: skipped");
    }
    let scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    let d = &scene.description;
    let oak = d.terrain.as_ref().unwrap().scatter.as_ref().unwrap().iter().position(|r| r.id.as_deref() == Some("oak")).unwrap();
    let job = || {
        let mut j = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), scene.palette.clone());
        j.volumes = scene.volumes.clone();
        j.warm_probe().unwrap();
        j
    };
    let (mut a, mut b) = (job(), job());
    // (one made by asking for it, the other by the warming up of several at once)
    a.warm_variants(&[(oak, 1, false)]);
    for k in 2..=7 {
        let (x, y) = (a.variant_cells(oak, 1, 1 << k).unwrap(), b.variant_cells(oak, 1, 1 << k).unwrap());
        assert!(std::sync::Arc::ptr_eq(&x, &y), "level {k}: two copies");
    }
    assert!(std::sync::Arc::ptr_eq(&a.variant_volume(oak, 1, false).unwrap(), &b.variant_volume(oak, 1, false).unwrap()));
    let (x, y) = (b.variant_cells(oak, 2, 16).unwrap(), a.variant_cells(oak, 2, 16).unwrap());
    assert!(std::sync::Arc::ptr_eq(&x, &y), "asked of each");
}

/// Eight variants of a tree of 15 m warmed at once, as a forest coming into view has them (`cargo test -- --ignored`, its peak read from outside).
#[test]
#[ignore]
fn eight_big_variants_warmed_at_once() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut scene = load_scene("test-landscape", &FsAssetSource::new(dir)).unwrap();
    let t = scene.description.terrain.as_mut().unwrap();
    let oak = t.scatter.as_ref().unwrap().iter().position(|r| r.id.as_deref() == Some("oak")).unwrap();
    let rule = &mut t.scatter.as_mut().unwrap()[oak];
    (rule.dims, rule.variants) = (Some([900, 1500, 900]), Some(8));
    let d = &scene.description;
    let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), scene.palette.clone());
    job.volumes = scene.volumes.clone();
    job.warm_probe().unwrap();
    let keys: Vec<(usize, i32, bool)> = (0..8).map(|s| (oak, s, false)).collect();
    let at = std::time::Instant::now();
    job.warm_variants(&keys);
    println!("eight variants warmed in {:.1} s", at.elapsed().as_secs_f64());
}
