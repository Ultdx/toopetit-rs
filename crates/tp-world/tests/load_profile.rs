//! Where a scene's load goes on the CPU (B2: `fortress` and `test-castle` slow to load): `cargo test --release -p tp-world --test
//! load_profile -- --ignored --nocapture`, the scenes in `TP_SCENES` (default `fortress,test-castle`). The scene read, its objects built,
//! each object's volume made alone on one thread (the dearest first), all of them on all threads, the world.

use std::path::Path;
use std::time::Instant;

use tp_scene::{FsAssetSource, build_scene_objects, load_scene, materialize_all};
use tp_world::VoxelWorld;

#[test]
#[ignore]
fn where_a_scenes_load_goes() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let list = std::env::var("TP_SCENES").unwrap_or_else(|_| "fortress,test-castle".into());
    for name in list.split(',') {
        let t = Instant::now();
        let loaded = load_scene(name, &FsAssetSource::new(dir)).unwrap();
        let read = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let built = build_scene_objects(&loaded).unwrap();
        let build = t.elapsed().as_secs_f64() * 1e3;
        let mut alone: Vec<(f64, String, usize)> = built
            .into_iter()
            .filter(|o| !o.regional)
            .map(|mut o| {
                let t = Instant::now();
                let n = o.materialize().solid_count as usize;
                (t.elapsed().as_secs_f64() * 1e3, o.id.clone(), n)
            })
            .collect();
        alone.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum: f64 = alone.iter().map(|a| a.0).sum();
        let mut all = build_scene_objects(&loaded).unwrap();
        let t = Instant::now();
        materialize_all(&mut all, None);
        let together = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let w = VoxelWorld::from_loaded_scene(&loaded);
        let world = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{name}: read {read:.0} ms, objects built {build:.0} ms, volumes {sum:.0} ms on one thread ({} objects), {together:.0} ms on all; world {world:.0} ms ({} objects)",
            alone.len(),
            w.objects.len()
        );
        for (ms, id, n) in alone.iter().take(8) {
            eprintln!("    {id}: {ms:.0} ms, {n} cells");
        }
    }
}
