//! What drawing the water's current costs the world (`VoxelWorld::show_flow`): `test-river` played on its thread, its current off and on in
//! turn, the world's step with the thread's (settled each tick), and the tiles sent to draw. A measure, not a check: run it alone, the machine
//! idle (`cargo test --release -p tp-world --test water_flow_cost -- --ignored --nocapture`).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

#[test]
#[ignore]
fn the_currents_cost_to_the_world() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-river", &FsAssetSource::new(dir)).unwrap();
    for (run, shown) in [false, true, false, true].into_iter().enumerate() {
        let mut w = VoxelWorld::from_loaded_scene(&loaded);
        w.focus = DVec3::new(-10.0, 10.0, -20.0);
        w.show_flow = shown;
        w.play_water(&loaded, 1);
        let (mut ms, mut tiles, mut n) = (0.0, 0usize, 0usize);
        for tick in 0..30 * 60 {
            let t0 = std::time::Instant::now();
            w.step(FIXED_DT);
            w.settle_water_thread();
            let took = t0.elapsed().as_secs_f64() * 1000.0;
            let sent = w.take_water_draws(false, 4096).len();
            // (the last 20 s: the river run in)
            if tick >= 10 * 60 {
                (ms, tiles, n) = (ms + took, tiles + sent, n + 1);
            }
        }
        let per = tiles as f64 / n as f64;
        println!(
            "run {run}, current {}: {:.3} ms a tick (world and thread), {per:.2} tiles sent a tick, {:.2} MB/s",
            if shown { "on " } else { "off" },
            ms / n as f64,
            per * 60.0 * (256 * if shown { tp_physics::FLOW_FLOATS } else { tp_physics::WATER_FLOATS } * 4) as f64 / 1e6
        );
    }
}
