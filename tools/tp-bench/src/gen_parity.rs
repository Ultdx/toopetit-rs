//! Phase 1/2 Gate — CPU Rust (`tp-scene`) vs GPU WGSL (`tp-render::GpuTerrainGen`) terrain parity
//! across `dunes`, `mountains`, `test-rules`, `test-inclusions`, and `test-landscape` at 0, 7, and 14 km.

use std::path::Path;
use std::process::ExitCode;

use tp_render::{GpuContext, GpuTerrainGen, ShaderLibrary};
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::{BRICK_CELLS, NodeContent};

use crate::flag_value;

const DEFAULT_SCENES_DIR: &str = r"C:\Development\Projects\test-voxel-engine\scenes";

pub fn run(args: &[String]) -> ExitCode {
    let scenes_dir = flag_value(args, "scenes-dir").unwrap_or(DEFAULT_SCENES_DIR);
    let scene_list = flag_value(args, "scenes")
        .unwrap_or("dunes,mountains,test-rules,test-inclusions,test-landscape");

    let dir_path = Path::new(scenes_dir);
    if !dir_path.is_dir() {
        eprintln!("Scenes directory not found: {}", dir_path.display());
        return ExitCode::FAILURE;
    }

    let ctx = match GpuContext::new_headless() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Failed to initialize headless GPU: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut shaders = ShaderLibrary::new(ShaderLibrary::default_dir());
    let asset_src = FsAssetSource::new(dir_path);

    println!(
        "=== CPU Rust vs GPU WGSL Terrain Generation Parity ({}) ===",
        ctx.caps.adapter_name
    );

    let mut all_ok = true;
    for scene_id in scene_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match check_scene(&ctx, &mut shaders, &asset_src, scene_id) {
            Ok((total_nodes, total_cells, diff_cells, gpu_ms, cpu_ms)) => {
                let pct = if total_cells > 0 {
                    (diff_cells as f64) * 100.0 / (total_cells as f64)
                } else {
                    0.0
                };
                // CPU uses f64 while WGSL uses f32; tiny surface-boundary rounding (< 0.15%) is expected.
                let pass = pct <= 0.25;
                if !pass {
                    all_ok = false;
                }
                println!(
                    "  [{:<4}] {:<16} nodes={:<3} cells={:<9} diff={:<6} ({:.4}%)  gpu={:.2} ms  cpu={:.2} ms",
                    if pass { "PASS" } else { "FAIL" },
                    scene_id,
                    total_nodes,
                    total_cells,
                    diff_cells,
                    pct,
                    gpu_ms,
                    cpu_ms,
                );
            }
            Err(e) => {
                eprintln!("  [FAIL] {scene_id}: {e}");
                all_ok = false;
            }
        }
    }

    if all_ok {
        println!("Parity verdict: PASS");
        ExitCode::SUCCESS
    } else {
        println!("Parity verdict: FAIL");
        ExitCode::FAILURE
    }
}

fn check_scene(
    ctx: &GpuContext,
    shaders: &mut ShaderLibrary,
    src: &FsAssetSource,
    scene_id: &str,
) -> Result<(usize, usize, usize, f64, f64), String> {
    let loaded = load_scene(scene_id, src).map_err(|e| format!("load_scene: {e}"))?;
    let spec = loaded
        .description
        .terrain
        .clone()
        .ok_or_else(|| format!("scene '{scene_id}' has no terrain"))?;

    let mut gpu = GpuTerrainGen::from_terrain_spec(
        ctx,
        shaders,
        &spec,
        loaded.description.seed,
        &loaded.palette,
    )
    .map_err(|e| format!("GpuTerrainGen::from_terrain_spec: {e}"))?;

    let mut cpu = TerrainChunkJob::new(
        spec.clone(),
        loaded.description.seed,
        loaded.description.prefabs.clone(),
        loaded.palette.clone(),
    );

    // Sample surface-crossing nodes across multiple LOD levels and distances (0, 7, 14 km when extent allows).
    let sample_distances_m: Vec<(f64, f64)> = if let Some(ref ext) = spec.extent {
        let x0 = spec.origin[0] + ext.min[0] as f64 * 0.64;
        let x1 = spec.origin[0] + ext.max[0] as f64 * 0.64;
        let z0 = spec.origin[2] + ext.min[1] as f64 * 0.64;
        let z1 = spec.origin[2] + ext.max[1] as f64 * 0.64;
        let cx = 0.5 * (x0 + x1);
        let cz = 0.5 * (z0 + z1);
        let mut pts = vec![(cx, cz), (x0 + (x1 - x0) * 0.25, z0 + (z1 - z0) * 0.25)];
        // Include 7 km and ~14 km points for large baked worlds (e.g. test-landscape 14x14 km).
        if (x1 - x0) >= 6000.0 {
            pts.push((x0 + 7000.0f64.min(x1 - x0 - 64.0), cz));
            pts.push((x0 + 13_800.0f64.min(x1 - x0 - 64.0), z0 + 13_800.0f64.min(z1 - z0 - 64.0)));
        }
        pts
    } else {
        // Infinite terrain: test at 0 km, 7 km, and 14 km!
        vec![
            (0.0, 0.0),
            (7000.0, 3500.0),
            (14_000.0, -14_000.0),
        ]
    };

    let mut nodes: Vec<[i32; 4]> = Vec::new();
    for (wx, wz) in sample_distances_m {
        let h_m = cpu.pristine_height(wx, wz).unwrap_or(spec.origin[1] + 2.0);
        let vx = ((wx - spec.origin[0]) * 100.0).floor() as i32;
        let vy = ((h_m - spec.origin[1]) * 100.0).floor() as i32;
        let vz = ((wz - spec.origin[2]) * 100.0).floor() as i32;
        for &k in &[0i32, 2, 4] {
            let step = 16i32 << k;
            let bx = vx.div_euclid(step);
            let by = vy.div_euclid(step);
            let bz = vz.div_euclid(step);
            nodes.push([k, bx, by, bz]);
            // Also check one node below surface (subsurface/soil/caves/inclusions)
            nodes.push([k, bx, by - 1, bz]);
        }
    }

    // Match CPU TerrainChunkJob's `self.inside` (`outside = !cpu.inside`, default true).
    let gpu_res = gpu
        .generate_nodes(ctx, &nodes, None, None, !cpu.inside, None)
        .map_err(|e| format!("GPU generate_nodes: {e}"))?;

    let t_cpu = std::time::Instant::now();
    let mut total_cells = 0usize;
    let mut diff_cells = 0usize;

    for (idx, &[k, bx, by, bz]) in nodes.iter().enumerate() {
        let cpu_node = cpu
            .generate_node(k as u32, bx, by, bz, false)
            .map_err(|e| format!("CPU generate_node: {e}"))?;

        let mut cpu_cells = [0u8; BRICK_CELLS];
        match cpu_node.content {
            NodeContent::Empty => {}
            NodeContent::Uniform(m) => cpu_cells.fill(m),
            NodeContent::Detailed(b) => cpu_cells.copy_from_slice(&*b),
        }

        let mut gpu_cells = [0u8; BRICK_CELLS];
        let st = gpu_res.structure[idx];
        if st > 0 {
            gpu_cells.fill(st as u8);
        } else if st < 0 {
            let sl = gpu_res.slot[idx];
            if sl >= 0 {
                let s = sl as usize;
                gpu_cells.copy_from_slice(&gpu_res.cells[s * BRICK_CELLS..(s + 1) * BRICK_CELLS]);
            } else {
                // Uniform summary when GPU found all cells identical
                let pal = gpu_res.summary[idx * 3 + 2];
                gpu_cells.fill((pal & 255) as u8);
            }
        }

        total_cells += BRICK_CELLS;
        for c in 0..BRICK_CELLS {
            if cpu_cells[c] != gpu_cells[c] {
                diff_cells += 1;
            }
        }
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    Ok((nodes.len(), total_cells, diff_cells, gpu_res.ms, cpu_ms))
}
