//! The particle water without a GPU (`tp_physics::water_pbf_cpu`), by the checks of `tp-render/tests/water_pbf_gpu.rs`: `lab`'s water held
//! by its vase, at rest there, the vase not stirred; run out of it once the vase is gone.

use std::path::Path;

use tp_physics::water_pbf_cpu::WaterPbfCpu;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

#[test]
fn the_vases_water_rests_in_it_and_runs_out_when_it_is_gone() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        return eprintln!("scenes not found: skipped");
    }
    let mut world = VoxelWorld::from_loaded_scene(&load_scene("lab", &FsAssetSource::new(scenes)).unwrap());
    world.set_water_gpu(Some(Box::new(WaterPbfCpu::default())));
    world.particle_water.blocking = true;
    let vase = world.objects.iter().find(|(_, o)| o.name == "vase").map(|(id, _)| id).expect("lab's vase");
    let t = std::time::Instant::now();
    let mut at = None;
    for i in 0..420 {
        world.step(FIXED_DT);
        if i == 119 {
            at = Some(world.objects[vase].position);
        }
        if std::env::var_os("TP_FLUID_TRACE").is_some() && i % 10 == 9 {
            let (p, v) = (&world.particle_water.particles, &world.objects[vase]);
            let ys = p.iter().map(|a| a.p[1]);
            let out = p.iter().filter(|a| (a.p[0] - v.position.x - 0.15).hypot(a.p[2] - v.position.z - 0.15) > 0.14).count();
            println!("{i}: y {:.3} to {:.3}, {out} out of it, the vase at {:.3?} {:.3?}", ys.clone().fold(9.0, f64::min), ys.fold(0.0, f64::max), v.position, v.rotation);
        }
        let y = world.particle_water.mean_y().expect("its water");
        assert!(i < 59 || (y > 0.88 && y < 1.3), "step {i}: the water at {y} m");
    }
    let mut speeds: Vec<f64> = world.particle_water.particles.iter().map(|a| glam::DVec3::from_array(a.v).length()).collect();
    speeds.sort_by(f64::total_cmp);
    let (median, drift) = (speeds[speeds.len() / 2], world.objects[vase].position.distance(at.unwrap()));
    println!(
        "{} particles, {:.2} ms a step (blocking); median {median:.4} m/s, the vase {:.2} mm off",
        speeds.len(),
        t.elapsed().as_secs_f64() * 1000.0 / 420.0,
        drift * 1000.0
    );
    assert!(median < 0.001, "at rest: {median}");
    assert!(drift < 0.005, "the vase stirred: {drift}");
    let before = world.particle_water.mean_y().unwrap();
    world.remove_object(vase);
    for _ in 0..90 {
        world.step(FIXED_DT);
    }
    let after = world.particle_water.mean_y().unwrap();
    assert!(after < before - 0.04, "run out: {before} to {after}");
}
