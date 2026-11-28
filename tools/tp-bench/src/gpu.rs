//! `tp-bench gpu` — Headless GPU frame-graph benchmark & PNG screenshot capture across oracle scenes.
//!
//! Renders each requested scene at the target resolution (default `1280×720`) through the full
//! Phase 42 `VoxelRenderer`, prints per-pass GPU `PassTimer` timings, and writes `<scene>.png`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use tp_render::{GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};

use crate::flag_value;

const DEFAULT_SCENES: &str = "lab,dunes,mountains,test-foret,test-paysage";

fn locate_scenes_dir(args: &[String]) -> PathBuf {
    if let Some(dir) = flag_value(args, "scenes-dir") {
        return PathBuf::from(dir);
    }
    for cand in [
        PathBuf::from(r"C:\Development\Projects\test-voxel-engine\scenes"),
        PathBuf::from("scenes"),
        PathBuf::from("../test-voxel-engine/scenes"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    PathBuf::from("scenes")
}

pub fn run(args: &[String]) -> ExitCode {
    let scenes_dir = locate_scenes_dir(args);
    let shaders_dir = flag_value(args, "shaders-dir")
        .map(PathBuf::from)
        .unwrap_or_else(ShaderLibrary::default_dir);
    let out_dir = PathBuf::from(flag_value(args, "out").unwrap_or("target/bench-screens"));
    let width: u32 = flag_value(args, "width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1280);
    let height: u32 = flag_value(args, "height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(720);
    let frames: u32 = flag_value(args, "frames")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16)
        .max(1);
    let warm_rounds: usize = flag_value(args, "warm")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let view_mode: i32 = flag_value(args, "view")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let light_debug: i32 = flag_value(args, "light-debug")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let suffix = flag_value(args, "suffix").unwrap_or("");
    let fly = args.iter().any(|a| a == "--fly");
    let scene_list: Vec<&str> = flag_value(args, "scenes")
        .unwrap_or(DEFAULT_SCENES)
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if !scenes_dir.is_dir() {
        eprintln!("ERROR: scenes directory not found: {}", scenes_dir.display());
        return ExitCode::FAILURE;
    }

    let ctx = match GpuContext::new_headless() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: failed to initialize headless wgpu context: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "GPU: {} ({:?}) | timestamps={} | resolution={}x{} | frames={}",
        ctx.caps.adapter_name,
        ctx.caps.backend,
        ctx.caps.timestamp_query,
        width,
        height,
        frames
    );

    let target = OffscreenTarget::new(&ctx.device, width, height);
    let mut renderer = match VoxelRenderer::new(&ctx, shaders_dir, target.format) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: failed to create VoxelRenderer: {e}");
            return ExitCode::FAILURE;
        }
    };
    renderer.options.view_mode = view_mode;
    renderer.options.light_debug = light_debug;

    let source = FsAssetSource::new(&scenes_dir);
    let mut failures = 0usize;

    for scene_id in scene_list {
        println!("\n=== Scene: {scene_id} ===");
        let t_load = Instant::now();
        let loaded = match load_scene(scene_id, &source) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  FAILED to load '{scene_id}': {e}");
                failures += 1;
                continue;
            }
        };
        let mut cam = match renderer.load_scene(&ctx, &loaded) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  FAILED to upload '{scene_id}': {e}");
                failures += 1;
                continue;
            }
        };
        if let Err(e) = renderer.warm_up(&ctx, &cam, width, height, warm_rounds) {
            eprintln!("  FAILED warm_up '{scene_id}': {e}");
            failures += 1;
            continue;
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let mut total_gpu_sum = 0.0f64;
        let mut steady_count = 0usize;
        let mut last_stats = None;
        let t_run = Instant::now();
        let fly_fwd = cam.forward();
        let fly_horiz_len = (fly_fwd[0] * fly_fwd[0] + fly_fwd[2] * fly_fwd[2]).sqrt().max(1e-6);
        let fly_step = [fly_fwd[0] / fly_horiz_len * 0.18, 0.0, fly_fwd[2] / fly_horiz_len * 0.18];
        let snap_step = (frames / 4).max(1);
        let mut snap_idx = 0usize;

        for f in 0..frames {
            if fly && f > 0 {
                cam.eye[0] += fly_step[0];
                cam.eye[2] += fly_step[2];
            }
            match renderer.render_frame(&ctx, &cam, &target.view, width, height, f as f32 * 0.016) {
                Ok(stats) => {
                    // Average steady-state GPU time after initial shadow/grid warm frames.
                    if f >= frames / 2 && stats.timings.total_gpu_ms > 0.0 {
                        total_gpu_sum += stats.timings.total_gpu_ms;
                        steady_count += 1;
                    }
                    if fly && (f + 1) % snap_step == 0 && snap_idx < 4 {
                        snap_idx += 1;
                        let snap_path = out_dir.join(format!("{scene_id}{suffix}_fly_{snap_idx}.png"));
                        let _ = target.save_png(&ctx, &snap_path);
                    }
                    last_stats = Some(stats);
                }
                Err(e) => {
                    eprintln!("  FAILED render_frame {f}: {e}");
                    failures += 1;
                    last_stats = None;
                    break;
                }
            }
        }
        let drained_timings = renderer.drain_timings(&ctx);
        let wall_ms = t_run.elapsed().as_secs_f64() * 1000.0 / (frames as f64);

        let Some(mut stats) = last_stats else {
            continue;
        };
        if drained_timings.total_gpu_ms > 0.0 {
            stats.timings = drained_timings;
        }

        let png_path = out_dir.join(format!("{scene_id}{suffix}.png"));
        if let Err(e) = target.save_png(&ctx, &png_path) {
            eprintln!("  FAILED to save PNG {}: {e}", png_path.display());
            failures += 1;
            continue;
        }

        let avg_gpu = if steady_count > 0 {
            total_gpu_sum / steady_count as f64
        } else {
            stats.timings.total_gpu_ms
        };
        println!(
            "  Load+Warm: {:7.1} ms | Wall/frame: {:5.2} ms | Steady GPU: {:5.2} ms ({:5.1} FPS)",
            load_ms,
            wall_ms,
            avg_gpu,
            if avg_gpu > 0.0 { 1000.0 / avg_gpu } else { 0.0 }
        );
        println!(
            "  World: {} objects | {} tree nodes | {} atlas bricks ({} layers, {:.1} MB) -> {}",
            stats.objects,
            stats.tree_nodes,
            stats.atlas_bricks,
            stats.atlas_layers,
            stats.atlas_data_mb,
            png_path.display()
        );
        if !stats.timings.passes.is_empty() {
            println!("  GPU Passes (last / EMA ms):");
            for p in &stats.timings.passes {
                println!("    {:<18} {:6.3} ms  (avg {:6.3} ms)", p.name, p.last_ms, p.avg_ms);
            }
        }
    }

    if failures == 0 {
        println!("\nALL GPU BENCHMARK SCENES PASSED.");
        ExitCode::SUCCESS
    } else {
        eprintln!("\nGPU BENCHMARK FAILED ({failures} scene errors).");
        ExitCode::FAILURE
    }
}
