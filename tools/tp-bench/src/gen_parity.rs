//! Phase 1/2 + Phase 32.4 Gate — CPU Rust (`tp-scene`) vs GPU WGSL (`tp-render::GpuTerrainGen`)
//! terrain parity across `dunes`, `mountains`, `test-rules`, `test-inclusions`, `test-sea`, and
//! `test-landscape` at 0, 7, and 14 km — bare and with lying snow (`--snow=<cm>`, like the oracle's
//! `gen-gpu.html?snow=n`), including sure-bound verification (`gpu_sure_cpu_open == 0`).
//!
//! `--far=<m>,…`: the same, each scene's sampled places and its zones moved that far along x from its terrain's origin, which stays (the
//! shader's places far from it: `terrain_gen.wgsl`'s `farTimes`). The relief there is another one: its cliffs are not the same.
//! `--why`: the cells that differ told by level and matters. `--dense`: every scene at 144 places about its camera's target, its nodes up
//! and down (rivers, caves), as those displaced in volume always are. `--levels=0,2,4`: the levels of the nodes made. `--about=x,z`: these 144 places
//! about another one (metres). The scene `given-land`
//! is a relief given by tiles (`given.rs`).

use std::path::Path;
use std::process::ExitCode;

use tp_render::{GpuContext, GpuTerrainGen, ShaderLibrary};
use tp_scene::{FsAssetSource, TerrainChunkJob};
use tp_voxel::{BRICK_CELLS, NodeContent};

use crate::given::load_scene;
use crate::{flag_value, has_flag};

const DEFAULT_SCENES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes");

struct ParityReport {
    total_nodes: usize,
    total_cells: usize,
    diff_cells: usize,
    /// Those of them that are matter on both sides: another matter.
    other_matter: usize,
    gpu_sure_cpu_open: usize,
    sure_wrong_cells: usize,
    gpu_ms: f64,
    first_ms: f64,
    cpu_ms: f64,
    /// What its programs took the driver (with the relief's tables): the same at each launch, it seldom keeps them.
    programs_s: f64,
}

pub fn run(args: &[String]) -> ExitCode {
    let scenes_dir = flag_value(args, "scenes-dir").unwrap_or(DEFAULT_SCENES_DIR);
    let scene_list = flag_value(args, "scenes")
        .unwrap_or("dunes,mountains,test-rules,test-inclusions,test-sea,test-landscape,test-cliffs,test-rocks");
    let snow_depths: Vec<f64> = match flag_value(args, "snow") {
        Some(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect(),
        None => vec![0.0, 10.0],
    };
    let far: Vec<f64> = flag_value(args, "far").unwrap_or("0").split(',').filter_map(|p| p.trim().parse().ok()).collect();
    let about = flag_value(args, "about").and_then(|v| v.split_once(',')).and_then(|(x, z)| Some([x.parse().ok()?, z.parse().ok()?]));
    let levels: Vec<i32> = flag_value(args, "levels").unwrap_or("0,2,4").split(',').filter_map(|p| p.trim().parse().ok()).collect();
    if snow_depths.is_empty() {
        eprintln!("Invalid --snow value");
        return ExitCode::FAILURE;
    }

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
    for (&snow_cm, &far_m) in snow_depths.iter().flat_map(|s| far.iter().map(move |f| (s, f))) {
        if snow_depths.len() > 1 || snow_cm > 0.0 || far_m != 0.0 {
            println!("-- snow = {snow_cm:.0} cm, {far_m:.0} m from the origin --");
        }
        for scene_id in scene_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match check_scene(&ctx, &mut shaders, &asset_src, scene_id, snow_cm, far_m, has_flag(args, "why"), has_flag(args, "dense"), about, &levels) {
                Ok(r) => {
                    let pct = if r.total_cells > 0 {
                        (r.diff_cells as f64) * 100.0 / (r.total_cells as f64)
                    } else {
                        0.0
                    };
                    // CPU uses f64 while WGSL uses f32; tiny surface-boundary rounding (< 0.25%) is expected.
                    // Any GPU sure-bound claiming empty/uniform where actual cells differ is a hard failure.
                    let pass = pct <= 0.25 && r.gpu_sure_cpu_open == 0 && r.sure_wrong_cells == 0;
                    if !pass {
                        all_ok = false;
                    }
                    println!(
                        "  [{:<4}] {:<16} nodes={:<3} cells={:<9} diff={:<6} ({:.4}%, matter {})  sureBad={}/{}  gpu={:.2} ms (first {:.0})  cpu={:.2} ms  programs={:.1} s",
                        if pass { "PASS" } else { "FAIL" },
                        scene_id,
                        r.total_nodes,
                        r.total_cells,
                        r.diff_cells,
                        pct,
                        r.other_matter,
                        r.gpu_sure_cpu_open,
                        r.sure_wrong_cells,
                        r.gpu_ms,
                        r.first_ms,
                        r.cpu_ms,
                        r.programs_s,
                    );
                }
                Err(e) => {
                    eprintln!("  [FAIL] {scene_id}: {e}");
                    all_ok = false;
                }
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
    snow_cm: f64,
    far_m: f64,
    tell_why: bool,
    dense: bool,
    about: Option<[f64; 2]>,
    levels: &[i32],
) -> Result<ParityReport, String> {
    let loaded = load_scene(scene_id, src).map_err(|e| format!("load_scene: {e}"))?;
    let mut spec = loaded
        .description
        .terrain
        .clone()
        .ok_or_else(|| format!("scene '{scene_id}' has no terrain"))?;
    // (--far: its zones, its rivers and its extent moved with its places, voxels)
    if let Some(e) = spec.extent.as_mut() {
        let by = (far_m / 0.64).round() as i32;
        e.min[0] += by;
        e.max[0] += by;
    }
    if let Some(serde_json::Value::Array(rivers)) = spec.generator.params.get_mut("rivers") {
        for q in rivers.iter_mut().filter_map(|r| r.get_mut("points")?.as_array_mut()).flatten() {
            if let Some(x) = q.get_mut(0) {
                *x = (x.as_f64().unwrap_or(0.0) + far_m * 100.0).into();
            }
        }
    }
    if let Some(serde_json::Value::Array(zones)) = spec.generator.params.get_mut("zones") {
        for z in zones.iter_mut() {
            let moved = |v: Option<&mut serde_json::Value>| {
                if let Some(x) = v.and_then(|x| x.as_f64().map(|f| (x, f))) {
                    *x.0 = (x.1 + far_m * 100.0).into();
                }
            };
            if let Some(serde_json::Value::Array(b)) = z.get_mut("box") {
                let mut b = b.iter_mut();
                moved(b.next());
                moved(b.nth(1));
            }
            for k in ["polygon", "path"] {
                if let Some(serde_json::Value::Array(ps)) = z.get_mut(k) {
                    for q in ps.iter_mut() {
                        moved(q.get_mut(0));
                    }
                }
            }
        }
    }

    let began = std::time::Instant::now();
    let mut gpu = GpuTerrainGen::from_terrain_spec(
        ctx,
        shaders,
        &spec,
        loaded.description.seed,
        &loaded.palette,
    )
    .map_err(|e| format!("GpuTerrainGen::from_terrain_spec: {e}"))?;
    let programs_s = began.elapsed().as_secs_f64();

    let mut cpu = TerrainChunkJob::new(
        spec.clone(),
        loaded.description.seed,
        loaded.description.prefabs.clone(),
        loaded.palette.clone(),
    );

    let snow_floor = loaded
        .description
        .water
        .as_ref()
        .and_then(|w| w.sea.as_ref())
        .map_or(f64::NEG_INFINITY, |s| (s.level - spec.origin[1]) * 100.0);
    cpu.set_snow(snow_cm, snow_floor);
    gpu.set_snow(snow_cm as f32, snow_floor as f32);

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

    // (a relief displaced in volume: over its cliffs, its nodes up and down)
    let displaced = dense || spec.generator.params.contains_key("displacement");
    let sample_distances_m: Vec<(f64, f64)> = if displaced {
        let o = about.map_or_else(|| loaded.description.camera.as_ref().map_or([0.0; 3], |c| c.target), |[x, z]| [x, 0.0, z]);
        (0..12 * 12).map(|k| (o[0] - 30.0 + 5.3 * (k % 12) as f64, o[2] - 30.0 + 5.3 * (k / 12) as f64)).collect()
    } else {
        sample_distances_m
    };

    let mut nodes: Vec<[i32; 4]> = Vec::new();
    for (wx, wz) in sample_distances_m.into_iter().map(|(x, z)| (x + far_m, z)) {
        let h_m = cpu.pristine_height(wx, wz).unwrap_or(spec.origin[1] + 2.0);
        let vx = ((wx - spec.origin[0]) * 100.0).floor() as i32;
        let vy = ((h_m - spec.origin[1]) * 100.0).floor() as i32;
        let vz = ((wz - spec.origin[2]) * 100.0).floor() as i32;
        for &k in levels {
            let step = 16i32 << k;
            let bx = vx.div_euclid(step);
            let by = vy.div_euclid(step);
            let bz = vz.div_euclid(step);
            nodes.push([k, bx, by, bz]);
            // One node below surface (subsurface/soil/caves/inclusions)
            if by > 0 {
                nodes.push([k, bx, by - 1, bz]);
            }
            // One node above surface (lying snow protruding above brick boundary & sure-empty sky bound)
            nodes.push([k, bx, by + 1, bz]);
            if displaced {
                nodes.extend([-4, -3, -2, 2, 3, 4].map(|d| [k, bx, by + d, bz]));
            }
        }
    }

    // Match CPU TerrainChunkJob's `self.inside` (`outside = !cpu.inside`, default true).
    let mut make = || gpu.generate_nodes(ctx, &nodes, None, None, !cpu.inside, None).map_err(|e| format!("GPU generate_nodes: {e}"));
    let mut gpu_res = make()?;
    // (the first run of a program is the driver's, which readies it: told apart from what its nodes cost)
    let first_ms = gpu_res.ms;
    // (thirty times, the least kept: the card, idle while the processor makes the same nodes, takes a while to its full clock)
    gpu_res.ms = (0..30).map(|_| make().map(|r| r.ms)).collect::<Result<Vec<_>, _>>()?.into_iter().fold(f64::INFINITY, f64::min);

    let t_cpu = std::time::Instant::now();
    let mut total_cells = 0usize;
    let mut diff_cells = 0usize;
    let mut other_matter = 0usize;
    let mut why: std::collections::BTreeMap<(i32, u8, u8), usize> = Default::default();
    let mut gpu_sure_cpu_open = 0usize;
    let mut sure_wrong_cells = 0usize;

    for (idx, &[k, bx, by, bz]) in nodes.iter().enumerate() {
        let cx = bx.div_euclid(4);
        let cz = bz.div_euclid(4);
        let rx = (bx - 4 * cx) * 16;
        let rz = (bz - 4 * cz) * 16;
        let cpu_st = if cpu.across_extent(k as u32, bx, bz) == 0 {
            0
        } else {
            let relief = cpu
                .tree_relief(k as u32, cx, cz)
                .map_err(|e| format!("CPU tree_relief: {e}"))?;
            relief.surely(
                tp_math::IVec3::new(rx, by * 16, rz),
                tp_math::IVec3::new(rx + 16, by * 16 + 16, rz + 16),
                !cpu.inside,
                true,
            )
        };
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
        if st >= 0 && cpu_st < 0 {
            gpu_sure_cpu_open += 1;
        }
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
                other_matter += (cpu_cells[c] != 0 && gpu_cells[c] != 0) as usize;
                *why.entry((k, cpu_cells[c], gpu_cells[c])).or_insert(0usize) += 1;
                if st >= 0 {
                    sure_wrong_cells += 1;
                }
            }
        }
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
    if tell_why {
        let name = |m: u8| loaded.palette.look(m).map_or_else(|| format!("{m}"), |l| l.id.clone());
        for ((k, a, b), n) in &why {
            println!("      level {k}: {n} cells, {} on the processor, {} on the card", name(*a), name(*b));
        }
    }

    Ok(ParityReport {
        total_nodes: nodes.len(),
        total_cells,
        diff_cells,
        other_matter,
        gpu_sure_cpu_open,
        sure_wrong_cells,
        gpu_ms: gpu_res.ms,
        first_ms,
        cpu_ms,
        programs_s,
    })
}
