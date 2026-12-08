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

#[test]
#[ignore]
fn test_river_dug_trench_profile() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        return;
    }
    let loaded = load_scene("test-river", &FsAssetSource::new(dir)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    w.focus = DVec3::new(4.19, 11.39, 28.28);
    w.granular_flow = true;
    w.blast_loose = 0.1;
    w.play_water(&loaded, 2);
    w.terrain.start_pool(0);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    // Blast a 15-crater river trench from the river out across the meadow.
    for i in 0..15 {
        let x = -2.0 + i as f64 * 0.9;
        let z = 18.0 + i as f64 * 0.8;
        let y = w.terrain.ground_height_m(x, z);
        w.apply_command(tp_world::Command::Explode {
            center: DVec3::new(x, y, z),
            radius_m: 0.65,
            force: 8.0,
            ignite: false,
            seed: i as u32 + 1,
        });
        for _ in 0..4 {
            w.step(FIXED_DT);
        }
    }
    let (mut max_step, mut sum_step, mut sum_stream, mut sum_gran, mut sum_rest) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    let mut gparts = [0.0f64; 4];
    let n = 180usize;
    for k in 0..n {
        w.step(FIXED_DT);
        let st = &w.stats;
        let rest = st.step_ms - st.stream_ms - st.physics.contacts_ms - st.physics.rapier_ms - st.granular_ms;
        max_step = max_step.max(st.step_ms);
        sum_step += st.step_ms;
        sum_stream += st.stream_ms;
        sum_gran += st.granular_ms;
        sum_rest += rest;
        for j in 0..4 {
            gparts[j] += st.granular_parts[j];
        }
        if k % 30 == 29 {
            println!(
                "tick {:3}: step={:.2}ms (stream={:.2} statics={:.2} contacts={:.2} rapier={:.2} gran={:.2} [{:.2},{:.2},{:.2},{:.2}] rest={:.2}) grains={} water={}/{} cols={}",
                k + 1,
                st.step_ms,
                st.stream_ms,
                st.statics_ms,
                st.physics.contacts_ms,
                st.physics.rapier_ms,
                st.granular_ms,
                st.granular_parts[0],
                st.granular_parts[1],
                st.granular_parts[2],
                st.granular_parts[3],
                rest,
                st.grain_count,
                st.water_active_tiles,
                st.water_total_tiles,
                st.column_count,
            );
        }
    }
    println!(
        "AVG over {n} ticks: step={:.2}ms (max={:.2}ms) | stream={:.2} | gran={:.2} [{:.2},{:.2},{:.2},{:.2}] | rest={:.2}",
        sum_step / n as f64,
        max_step,
        sum_stream / n as f64,
        sum_gran / n as f64,
        gparts[0] / n as f64,
        gparts[1] / n as f64,
        gparts[2] / n as f64,
        gparts[3] / n as f64,
        sum_rest / n as f64,
    );
}
