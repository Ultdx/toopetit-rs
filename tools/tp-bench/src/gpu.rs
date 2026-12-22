//! `tp-bench gpu` — Headless GPU frame-graph benchmark & PNG screenshot capture across oracle scenes.
//!
//! Renders each requested scene at the target resolution (default `1280×720`) through the full
//! Phase 42 `VoxelRenderer`, prints per-pass GPU `PassTimer` timings, and writes `<scene>.png`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use tp_render::splashes::{Jet, SplashWorld, Splashes};
use tp_render::{Camera, GpuContext, OffscreenTarget, SeaMapData, ShaderLibrary, VoxelRenderer};
use tp_scene::FsAssetSource;
use tp_world::{FIXED_DT, VoxelWorld};

use crate::flag_value;
use crate::given::load_scene;

const DEFAULT_SCENES: &str = "lab,dunes,mountains,test-forest,test-landscape";

fn locate_scenes_dir(args: &[String]) -> PathBuf {
    if let Some(dir) = flag_value(args, "scenes-dir") {
        return PathBuf::from(dir);
    }
    for cand in [
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")),
        PathBuf::from("scenes"),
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
    // (after the warm-up, the camera turned by that many degrees: what a player sees turning; with `--trace-lod`, the terrain tree's
    // refinement printed every second of frames, and `--snaps=f,g,...`: the image at those frames)
    let turn_deg: Option<f64> = flag_value(args, "turn").and_then(|s| s.parse().ok());
    let trace_lod = args.iter().any(|a| a == "--trace-lod");
    // (`--speed=m/s`: the flight's speed, 12 m/s by default: 0.2 m a frame)
    let fly_speed: f64 = flag_value(args, "speed").and_then(|s| s.parse().ok()).unwrap_or(12.0);
    // (`--luma=r`: the image read back every frame, its frames darker than the one before by that ratio printed with the root
    // window's moves: the shadows that flash while moving)
    // (`--latency=n`: the frames paced as a window's, the GPU up to n frames behind; else each frame waits for it)
    let latency: usize = flag_value(args, "latency").and_then(|s| s.parse().ok()).unwrap_or(0);
    // (`--pace=fps`: a frame every 1/fps s, as a window's; what is built on other threads gets the time it has in play)
    // (`--sharp`: after how many frames the rays ask for no finer leaf, 12 at most; `--census`: what fills the atlas at the end)
    let walk = crate::has_flag(args, "walk");
    let pace: Option<f64> = flag_value(args, "pace").and_then(|s| s.parse().ok());
    let sharp = crate::has_flag(args, "sharp");
    let census = crate::has_flag(args, "census");
    let luma: Option<f64> = flag_value(args, "luma").and_then(|s| s.parse().ok());
    let snaps: Vec<u32> = flag_value(args, "snaps")
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    // (the world simulated that many seconds before the frames, then a step a frame: its water, lava and sea drawn)
    // (`--clock=s`: the render clock's start without a world: the weather's time, its lightning)
    let clock_s: f64 = flag_value(args, "clock").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let sim_s: f64 = flag_value(args, "sim").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    // (`--actor=<JSON array of actor/v1 commands>` sent to the scene's model actors at `--actor-at=s` simulated seconds (1 by default,
    // within `--sim`): a ragdoll, a sever, a clip)
    let actor_cmds: Vec<serde_json::Value> = flag_value(args, "actor")
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .map(|v| match v {
            serde_json::Value::Array(a) => a,
            v => vec![v],
        })
        .unwrap_or_default();
    let actor_at: f64 = flag_value(args, "actor-at").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    // (`--actor-tool`: `tp-app`'s Actor tool used once at `--actor-at` where the camera looks, `VoxelWorld::actor_tool`: Erika when the
    // scene has her, else test-models' humanoid when it has it, else the procedural humanoid's ragdoll)
    let actor_tool = crate::has_flag(args, "actor-tool");
    // (a dig or a blast of this radius where the camera looks, after the simulated seconds, then a second of the world: what
    // it leaves in the terrain, drawn by its render tree)
    let dig_r: Option<f64> = flag_value(args, "dig").and_then(|s| s.parse().ok());
    let blast_r: Option<f64> = flag_value(args, "blast").and_then(|s| s.parse().ok());
    // (`--slice=n`: what the camera looks at sliced n times as the Slice tool slices it, the plane turned 45° more each time; the
    // largest piece where the ray meets none)
    let slices: usize = flag_value(args, "slice").and_then(|s| s.parse().ok()).unwrap_or(0);
    // (a fire of this radius lit where the camera looks, after the simulated seconds: its flames and smoke)
    let fire_r: Option<f64> = flag_value(args, "fire").and_then(|s| s.parse().ok());
    // (`--snow=cm`: lying snow as matter over the terrain, phase 32.4)
    let snow_cm: Option<f64> = flag_value(args, "snow").and_then(|s| s.parse().ok());
    // (that many digs, each where the camera's ray meets the floor the last one left: a shaft)
    let digs: usize = flag_value(args, "digs").and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let eye_override: Option<[f64; 3]> = flag_value(args, "eye").and_then(|s| {
        let nums: Vec<f64> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        if nums.len() == 3 {
            Some([nums[0], nums[1], nums[2]])
        } else {
            None
        }
    });
    let yaw_override: Option<f64> = flag_value(args, "yaw").and_then(|s| s.parse().ok());
    let pitch_override: Option<f64> = flag_value(args, "pitch").and_then(|s| s.parse().ok());
    let scale_override: Option<f32> = flag_value(args, "scale").and_then(|s| s.parse().ok());
    let smooth_override: Option<bool> = flag_value(args, "smooth").and_then(|s| match s {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        _ => None,
    });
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
    // (`--clear-plants`: the plants right before the eye let through, as for a camera behind its character)
    renderer.options.clear_plants = crate::has_flag(args, "clear-plants").then_some(tp_render::ClearPlants::BEHIND);
    // (each frame waits for the GPU, as a presented window does with its bounded frame latency: unbounded, the offscreen
    // frames queued up without end and the terrain generator's batches waited behind them, 80 frames each, its foreground
    // left coarse; `--unbounded` as before)
    let unbounded = args.iter().any(|a| a == "--unbounded");
    renderer.options.light_debug = light_debug;
    // (`--hours=<0..24>`: the time of day, `tp-app`'s slider; 10.5 by default: a low sun over the water, its glitter to the horizon)
    if let Some(h) = flag_value(args, "hours").and_then(|s| s.parse::<f32>().ok()) {
        renderer.options.time_of_day = Some(h);
    }
    // (`--lean=m`: the leaves that sway leaning in the scene's wind up to that far from the eye)
    if let Some(m) = flag_value(args, "lean").and_then(|v| v.parse().ok()) {
        renderer.options.lean_plants = m;
    }
    // (`--near-crowns=1|0`: the trees up close in branches and fronds alone, or with their voxel crowns)
    if let Some(v) = flag_value(args, "near-crowns") {
        renderer.options.near_crowns = v != "0";
    }
    // (`--canopy=1|0`: the trees past the stamping drawn as their forest's canopy, as `tp-app` draws them, or nothing there)
    if let Some(v) = flag_value(args, "canopy") {
        renderer.options.far_canopy = v != "0";
    }
    // (`--fronds=1|0`: a scene with trees and no fronds of its own given its trees' default ones, as `tp-app` does)
    if let Some(v) = flag_value(args, "fronds") {
        renderer.options.default_fronds = v != "0";
    }
    // (`--frond-range=m,share`, `--frond-thin=from,to`, `--crown-air=from,to`: the fronds' reach and fade, their thinning, the voxel crowns'
    // air to the view, in place of the oracle's)
    let pair = |name: &str| -> Option<[f64; 2]> {
        let v: Vec<f64> = flag_value(args, name)?.split(',').filter_map(|x| x.parse().ok()).collect();
        (v.len() == 2).then(|| [v[0], v[1]])
    };
    renderer.options.frond_range = pair("frond-range");
    renderer.options.frond_thin = pair("frond-thin");
    renderer.options.crown_air = pair("crown-air");
    renderer.options.frond_fill = pair("frond-fill");
    // (passes turned off one by one, to find which one draws a defect: --off=contact_ao,sun_map,light_grid,...)
    for name in flag_value(args, "off").unwrap_or("").split(',').filter(|n| !n.is_empty()) {
        let o = &mut renderer.options;
        match name {
            "contact_ao" => o.contact_ao = 0.0,
            "sun_map" => o.sun_map = false,
            "light_grid" => o.light_grid = false,
            "bounce" => o.grid_bounce = 0.0,
            "beams" => o.beams = false,
            "surfaces" => o.surfaces = false,
            "splat" => o.splat = false,
            "tufts" => o.tufts = false,
            "foliage" => o.foliage = false,
            "water" => o.water = false,
            // (the port's far water: the sea to the horizon, the rivers bright far away and standing in their beds)
            "far_water" => renderer.water.far = false,
            // (the water's current drawn: the world's, after `--water-play` makes it)
            "water_flow" => {}
            "clouds" => o.clouds = false,
            "taa" => o.post.reconstruct = false,
            // (the bodies near the eye kept in the sun's maps, no ray of their own: B1's O.1 off)
            "sun_bodies" => o.sun_bodies = false,
            other => eprintln!("unknown --off option: {other}"),
        }
    }
    // (`--style=comic|painting|…`: an image style, a preset or a JSON object of its fields, over the scene's)
    // (`--sun-world-default`: a world sheet for the far sun map from the view distance, for a scene that sets none, as `tp-app` does)
    renderer.options.default_sun_world = crate::has_flag(args, "sun-world-default");
    let style_override = flag_value(args, "style").map(|s| {
        let choice: tp_scene::style::StyleChoice = serde_json::from_str(s).unwrap_or(tp_scene::style::StyleChoice::Preset(s.to_string()));
        tp_scene::style::resolve_style(Some(&choice))
    });
    // (`--aa=taa|smaa|fxaa|none`: the anti-aliasing; without the TAA a frame shows only itself)
    if let Some(aa) = flag_value(args, "aa") {
        renderer.options.post.aa_mode = match aa {
            "smaa" => tp_render::post::AaMode::Smaa,
            "fxaa" => tp_render::post::AaMode::Fxaa,
            "none" => tp_render::post::AaMode::None,
            _ => tp_render::post::AaMode::Taa,
        };
    }
    if let Some(sc) = scale_override {
        renderer.options.post.reconstruct = sc < 0.995;
        renderer.options.post.reconstruct_scale = sc.clamp(0.5, 1.0);
    }
    // (`--detail=s`, `--reach=m`: the tree's LOD scale and fine reach; `--budget`: the application's frame budget, `tp-app`'s
    // quality (`--budget=app`: also its resolution 100 %, LOD 0.5, 3 m), its state printed every second of frames)
    // (`--distance=km`: how far the terrain is drawn, in place of the scene's: what the far view costs)
    if let Some(km) = flag_value(args, "distance").and_then(|s| s.parse::<f32>().ok()) {
        renderer.options.view_distance_m = Some(km * 1000.0);
    }
    // (`--warm-ms=ms`: how long the warm-up refines, as `tp-app`'s 4000; else until it is done)
    if let Some(ms) = flag_value(args, "warm-ms").and_then(|s| s.parse().ok()) {
        renderer.options.warm_ms = ms;
    }
    if let Some(s) = flag_value(args, "detail").and_then(|s| s.parse().ok()) {
        renderer.options.detail_scale = s;
    }
    if let Some(m) = flag_value(args, "reach").and_then(|s| s.parse().ok()) {
        renderer.options.detail_reach_m = m;
    }
    // (A-B switches: `--walk-ms=ms` the tree's walk a frame (1e9: whole every frame, as before), `--wait-variants` the scatter's
    // variants built in the frame that needs them, as before)
    if let Some(ms) = flag_value(args, "walk-ms").and_then(|s| s.parse().ok()) {
        renderer.tree_lod.walk_ms = ms;
    }
    // (`--coarse-ahead=n`: the nodes no ray asked for refined while n times coarser than wanted, every way the eye may turn)
    if let Some(n) = flag_value(args, "coarse-ahead").and_then(|s| s.parse().ok()) {
        renderer.tree_lod.coarse_ahead = n;
    }
    // (`--follow`: the children of the nodes the rays asked for, still too coarse, asked for as they arrive)
    if crate::has_flag(args, "follow") {
        renderer.tree_lod.follow_asks = true;
    }
    // (`--prefetch`: the regions of the children of a node too coarse asked for as it arrives)
    if crate::has_flag(args, "prefetch") {
        renderer.tree_lod.prefetch_regions = true;
    }
    // (`--view-lists=0`: the view's tiles by one pipeline, the objects' walk compiled in for all, as before)
    if let Some(v) = flag_value(args, "view-lists") {
        renderer.options.view_tile_lists = v != "0";
    }
    // (`--gen=n`: the tree's nodes generated a frame at most, 512 by default)
    if let Some(n) = flag_value(args, "gen").and_then(|s| s.parse().ok()) {
        renderer.options.max_gen_nodes_per_frame = n;
    }
    if args.iter().any(|a| a == "--wait-variants") {
        renderer.tree_lod.detach_scatter = false;
    }
    let budget = args.iter().any(|a| a == "--budget" || a.starts_with("--budget="));
    if budget {
        renderer.options.budget = tp_render::FrameBudget::app();
        if flag_value(args, "budget") == Some("app") {
            renderer.options.post.reconstruct = true;
            renderer.options.post.reconstruct_scale = 1.0;
            renderer.options.detail_scale = 0.5;
            renderer.options.detail_reach_m = 3.0;
        }
    }

    // (`--dig-walk=n,r`: n digs of radius r during the frames, one every 6 frames, spiralling around where the camera looks, as a
    // player digs a crater click by click: what the light and the tree make of edits that come a few at a time)
    // (`--dig-walk=n,r,blast`: blasts of the app's force instead, every 6 frames)
    let dig_walk: Option<(usize, f64, bool)> = flag_value(args, "dig-walk").and_then(|s| {
        let v: Vec<&str> = s.split(',').collect();
        Some((v.first()?.parse().ok()?, v.get(1).and_then(|r| r.parse().ok()).unwrap_or(0.28), v.get(2) == Some(&"blast")))
    });
    // (`--aa-cycle`: the anti-aliasing changed at every frame, TAA, SMAA, FXAA, none and back, as the F3 panel's buttons do)
    let aa_cycle = args.iter().any(|a| a == "--aa-cycle");
    // (`--dig-from=f`: the dig walk's first dig at frame f, 0 by default)
    let dig_from: u32 = flag_value(args, "dig-from").and_then(|s| s.parse().ok()).unwrap_or(0);
    // (`--spin=deg`: the camera turned that many degrees a frame, standing where it is: a player looking around)
    let spin: Option<f64> = flag_value(args, "spin").and_then(|s| s.parse().ok());
    // (`--slow=ms`: every frame longer than that printed with its parts: the world's step, the tree's, its uploads, the encoding)
    let slow_ms: Option<f64> = flag_value(args, "slow").and_then(|s| s.parse().ok());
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
        let read_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let mut cam = match renderer.load_scene(&ctx, &loaded) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  FAILED to upload '{scene_id}': {e}");
                failures += 1;
                continue;
            }
        };
        if let Some(ref st) = style_override {
            renderer.options.style = st.clone();
        }
        if let Some(sm) = smooth_override {
            renderer.options.smooth_surface = sm;
        }
        if let Some(e) = eye_override {
            cam.eye = e;
            // (over the made-up land: so much above its ground or its sea)
            if scene_id == crate::given::LAND {
                cam.eye[1] += crate::given::over(e[0], e[2]);
            }
        }
        if let Some(y) = yaw_override {
            cam.yaw = y;
        }
        if let Some(p) = pitch_override {
            cam.pitch = p;
        }
        let mut splashes = Splashes::new(0);
        // (where the dig, blast or fire was: the water there printed after the frames)
        let mut edit_at: Option<glam::DVec3> = None;
        let has_fluids = loaded.description.fluids.as_ref().is_some_and(|f| !f.is_empty());
        let mut world = (sim_s > 0.0 || has_fluids || dig_r.is_some() || blast_r.is_some() || fire_r.is_some() || dig_walk.is_some() || snow_cm.is_some() || slices > 0).then(|| {
            let t_sim = Instant::now();
            let mut w = VoxelWorld::from_loaded_scene(&loaded);
            w.focus = glam::DVec3::from_array(cam.eye);
            if renderer.water.far {
                w.stand_rivers(&loaded);
            }
            // (`--water-play=n`: the water as `tp-app` plays it, n steps a world step)
            if let Some(n) = flag_value(args, "water-play").and_then(|s| s.parse().ok()) {
                // (`--off=water_flow`: its current not drawn, nor its velocities packed and sent)
                if flag_value(args, "off").is_some_and(|o| o.split(',').any(|n| n == "water_flow")) {
                    w.show_flow = false;
                }
                w.play_water(&loaded, n);
            }
            if !w.particle_water.particles.is_empty() {
                if let Some(gpu_water) = tp_render::WaterPbfGpu::new(&ctx) {
                    w.set_water_gpu(Some(Box::new(gpu_water)));
                }
            }
            if let Some(depth) = snow_cm {
                let cmd: tp_world::WeatherCommand =
                    serde_json::from_value(serde_json::json!({ "clear": true, "event": { "at": 0.0, "fade": 0.0, "lying": depth } }))
                        .expect("snow weather command");
                w.apply_command(tp_world::Command::Weather(cmd));
                // Step world past the 5 s snow bucket and settle loaded columns before any dig/blast.
                let target_cm = (depth + 0.5).floor() as i32;
                for _ in 0..360 {
                    w.step(FIXED_DT);
                }
                for _ in 0..1024 {
                    if w.terrain.snow_depth() == target_cm
                        && w.terrain.columns.values().all(|c| c.snow == Some(target_cm))
                    {
                        break;
                    }
                    w.step_snow();
                }
                w.refresh_statics();
            }
            // (a flight through the world: its columns made out of the step, as `tp-app` starts its threads)
            if fly && !crate::has_flag(args, "no-pool") {
                w.terrain.start_pool(0);
            }
            // (`--loose=share`: a blast's crater thrown as loose matter, the app's 0.1)
            w.blast_loose = flag_value(args, "loose").and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let act_step = (actor_at * 60.0).round() as usize;
            for i in 0..(sim_s * 60.0).round() as usize {
                if i == act_step {
                    for c in &actor_cmds {
                        let mut c = c.clone();
                        if c.get("type").is_none() {
                            c["type"] = serde_json::Value::from("actor/v1");
                        }
                        println!("  actor at {actor_at:.2} s: {c} -> {:?}", w.apply_command(tp_world::Command::ModelActor(c.clone())));
                    }
                    if actor_tool {
                        let (eye, fwd) = (glam::DVec3::from_array(cam.eye), glam::DVec3::from_array(cam.forward()));
                        // (a scene that declares none of the tool's models: the first there is, as `tp-app` adds it)
                        for &(model, _, scene) in tp_world::ACTOR_TOOL_MODELS {
                            if w.knows_model(model) {
                                break;
                            }
                            match tp_scene::models::read_scene_model(scene, model, &source) {
                                Ok(Some(m)) => match w.add_model(&m) {
                                    Ok(_) => {
                                        renderer.extend_palette(&ctx, &w.palette);
                                        println!("  model {model} added: {} palette entries", w.palette.len());
                                        break;
                                    }
                                    Err(e) => println!("  model {model}: {e}"),
                                },
                                Ok(None) => println!("  model {model}: not there"),
                                Err(e) => println!("  model {model}: {e}"),
                            }
                        }
                        let r = w.actor_tool(eye, fwd, "panel-actor-1", cam.yaw);
                        println!("  actor tool at {actor_at:.2} s: {r:?}");
                    }
                }
                w.step(FIXED_DT);
                // (the water on its own thread keeps up with a simulation run faster than the clock)
                w.settle_water_thread();
            }
            // (`--spring=L/s`: the Spring tool used where the camera looks, then `--spring-for=s` seconds of it, 10 by default)
            if let Some(rate) = flag_value(args, "spring").and_then(|s| s.parse().ok()) {
                let (eye, fwd) = (glam::DVec3::from_array(cam.eye), glam::DVec3::from_array(cam.forward()));
                println!("  Spring of {rate} L/s: {:?}", w.spring_tool(eye, fwd, rate));
                let s: f64 = flag_value(args, "spring-for").and_then(|s| s.parse().ok()).unwrap_or(10.0);
                for _ in 0..(s * 60.0) as usize {
                    w.step(FIXED_DT);
                    w.settle_water_thread();
                }
            }
            if !w.particle_water.particles.is_empty() {
                w.settle_particle_water();
            }
            if dig_r.is_some() || blast_r.is_some() || fire_r.is_some() {
                let eye = glam::DVec3::from_array(cam.eye);
                let fwd = glam::DVec3::from_array(cam.forward());
                match w.raycast(eye, fwd, 300.0) {
                    Some(hit) => {
                        edit_at = Some(hit.point);
                        if let Some(r) = dig_r {
                            w.apply_command(tp_world::Command::Dig { center: hit.point, radius_m: r, material: None });
                            for _ in 1..digs {
                                for _ in 0..3 {
                                    w.step(FIXED_DT);
                                }
                                if let Some(h) = w.raycast(eye, fwd, 300.0) {
                                    w.apply_command(tp_world::Command::Dig { center: h.point, radius_m: r, material: None });
                                }
                            }
                        }
                        if let Some(r) = fire_r {
                            w.apply_command(tp_world::Command::Ignite { center: hit.point, radius_m: r });
                        }
                        if let Some(r) = blast_r {
                            w.apply_command(tp_world::Command::Explode {
                                center: hit.point,
                                radius_m: r,
                                force: 1600.0,
                                ignite: false,
                                seed: 1,
                            });
                        }
                        let mut edits = w.take_terrain_edits();
                        for _ in 0..60 {
                            w.step(FIXED_DT);
                        }
                        edits.extend(w.take_terrain_edits());
                        println!(
                            "  Edit at ({:.2}, {:.2}, {:.2}), {:.1} m away, on {:?}: {} terrain bricks written",
                            hit.point.x,
                            hit.point.y,
                            hit.point.z,
                            hit.distance_m,
                            hit.target,
                            edits.len()
                        );
                        for (k, g) in w.ground_over(&edits, tp_render::blades::GRASS_CELL) {
                            renderer.blades.set_ground(k.0, k.1, g);
                        }
                        renderer.tree_lod.queue_terrain_edits(edits);
                    }
                    None => println!("  Edit: the camera's ray meets nothing"),
                }
            }
            println!(
                "  Sim: {:.1} s in {:.0} ms | water {} tiles ({} awake, {:.1} m3) | lava {} tiles",
                sim_s,
                t_sim.elapsed().as_secs_f64() * 1000.0,
                w.water.tiles.len(),
                w.water_counts().0,
                w.water.stats.amount_cells * w.water.config.cell.powi(3),
                w.lava.tiles.len()
            );
            // (`--inside=<object id>`: the eye 1.2 m over the middle of that object's floor, looking down: a `replace` placement's floor)
            if let Some(id) = flag_value(args, "inside") {
                if let Some(o) = w.objects.values().find(|o| o.name == id) {
                    let (lo, hi) = o.world_aabb();
                    cam.eye = [(lo.x + hi.x) * 0.5, lo.y + 1.2, (lo.z + hi.z) * 0.5];
                    cam.pitch = -1.25;
                    println!("  Inside {id}: its box {lo:.2} .. {hi:.2}, the eye at {:?}", cam.eye);
                }
            }
            // (`--aim=<object id>`: the camera turned to the middle of that object: a blast or a dig at a vehicle)
            if let Some(id) = flag_value(args, "aim") {
                if let Some(o) = w.objects.values().find(|o| o.name == id) {
                    let (lo, hi) = o.world_aabb();
                    let d = ((lo + hi) * 0.5 - glam::DVec3::from_array(cam.eye)).normalize();
                    cam.yaw = d.x.atan2(-d.z);
                    cam.pitch = d.y.asin();
                    println!("  Aimed at {id}: its box {lo:.2} .. {hi:.2}, yaw {:.6} pitch {:.6}", cam.yaw, cam.pitch);
                }
            }
            // (`--slice=n`, after it: the nearest tree, the camera turned to its middle, sliced n times as the Slice tool does, the plane
            // through the line of sight turned 45° more each time; the largest piece once the ray meets none)
            if slices > 0 {
                let eye = glam::DVec3::from_array(cam.eye);
                let tree = w
                    .objects
                    .iter()
                    .filter(|(_, o)| o.scatter.is_some() && o.volume.dims.y > 300)
                    .min_by(|a, b| (a.1.world_aabb().0 - eye).length().total_cmp(&(b.1.world_aabb().0 - eye).length()))
                    .map(|(id, o)| (id, o.world_aabb()));
                if let Some((tree, (lo, hi))) = tree {
                    let d = ((lo + hi) * 0.5 - eye).normalize();
                    cam.yaw = d.x.atan2(-d.z);
                    cam.pitch = d.y.asin();
                    println!("  Slicing the tree {:?}: its box {lo:.2} .. {hi:.2}, {:.1} m away", tree, ((lo + hi) * 0.5 - eye).length());
                    let (fwd, right) = (glam::DVec3::from_array(cam.forward()), glam::DVec3::from_array(cam.right()));
                    let mut pieces: Vec<tp_physics::ObjectId> = vec![tree];
                    for k in 0..slices {
                        let hit = w.raycast(eye, fwd, 80.0);
                        let aimed = match hit.as_ref().map(|h| h.target.clone()) {
                            Some(tp_world::WorldHitTarget::StaticObject(o) | tp_world::WorldHitTarget::DynamicBody(o)) if pieces.contains(&o) => Some(o),
                            _ => pieces.iter().copied().filter(|p| w.objects.get(*p).is_some()).max_by_key(|p| w.objects[*p].volume.solid_count),
                        };
                        let Some(object) = aimed else { break };
                        let (a, b) = w.objects[object].world_aabb();
                        let point = hit.filter(|h| matches!(h.target, tp_world::WorldHitTarget::StaticObject(o) | tp_world::WorldHitTarget::DynamicBody(o) if o == object)).map_or((a + b) * 0.5, |h| h.point);
                        let (sin, cos) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                        let normal = right * cos + right.cross(fwd) * sin;
                        let t = Instant::now();
                        let out = w.apply_command(tp_world::Command::Slice { object, point, normal, apart_mps: 0.4 });
                        println!("  Slice {k}: {out:?} in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
                        if let tp_world::CommandOutcome::Sliced(r) = out {
                            for p in r.pieces {
                                if !pieces.contains(&p) {
                                    pieces.push(p);
                                }
                            }
                        }
                        for _ in 0..30 {
                            w.step(FIXED_DT);
                        }
                    }
                }
            }
            // (`--aim-tree`: the camera turned to the foot of the nearest scattered object: digs, blasts and shots reach a tree)
            if args.iter().any(|a| a == "--aim-tree") {
                let eye = glam::DVec3::from_array(cam.eye);
                let near = w
                    .objects
                    .values()
                    .filter(|o| o.scatter.is_some())
                    .map(|o| o.position + glam::DVec3::new(o.volume.dims.x as f64 * 0.005, 0.15, o.volume.dims.z as f64 * 0.005))
                    .min_by(|a, b| (*a - eye).length().total_cmp(&(*b - eye).length()));
                if let Some(p) = near {
                    let d = (p - eye).normalize();
                    cam.yaw = d.x.atan2(-d.z);
                    cam.pitch = d.y.asin();
                    let f = glam::DVec3::from_array(cam.forward());
                    println!("  Aimed at a tree's foot ({:.2}, {:.2}, {:.2}), {:.1} m away, forward {:.2} {:.2} {:.2} (to it {:.2} {:.2} {:.2})", p.x, p.y, p.z, (p - eye).length(), f.x, f.y, f.z, d.x, d.y, d.z);
                }
            }
            splashes = Splashes::new(w.palette.material_index("snow").unwrap_or(0));
            sync_water(&ctx, &mut renderer, &mut w, &mut splashes, &cam, width as f64 / height as f64, true);
            w
        });
        let upload_ms = t_load.elapsed().as_secs_f64() * 1000.0 - read_ms;
        let t_warm = Instant::now();
        if let Err(e) = renderer.warm_up(&ctx, &cam, width, height, warm_rounds) {
            eprintln!("  FAILED warm_up '{scene_id}': {e}");
            failures += 1;
            continue;
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(told) = crate::given::told() {
            println!("  The land given, by the first frame: {told}");
        }
        println!(
            "  Load: read {read_ms:.1} ms, renderer {upload_ms:.1} ms (world and simulation included), warm-up {:.1} ms",
            t_warm.elapsed().as_secs_f64() * 1000.0
        );
        if let Some(t) = turn_deg {
            cam.yaw += t.to_radians();
        }
        // (a blast's shock wave through the image at the first frame, as the app raises it: radius 3 + 4 r, push 0.045)
        if let (Some(r), Some(w)) = (blast_r, world.as_ref()) {
            if let Some(hit) = w.raycast(glam::DVec3::from_array(cam.eye), glam::DVec3::from_array(cam.forward()), 300.0) {
                renderer.shockwave(hit.point.to_array(), 3.0 + r * 4.0, 0.045, w.time_s);
            }
        }
        let _ = renderer.tree_lod.take_trace();
        let mut gen_since = 0usize;

        let mut total_gpu_sum = 0.0f64;
        let mut steady_count = 0usize;
        let mut max_frame_cpu_ms = 0.0f64;
        let mut cpu_step_sum = 0.0f64;
        let mut cpu_sync_sum = 0.0f64;
        let mut world_times: Vec<f64> = Vec::new();
        let mut cpu_enc_sum = 0.0f64;
        let mut cpu_sub_sum = 0.0f64;
        let mut total_gen_nodes = 0usize;
        let mut last_stats = None;
        let t_run = Instant::now();
        let jump = flag_value(args, "jump").map(|s| s.split(',').filter_map(|v| v.parse::<f64>().ok()).collect::<Vec<_>>()).and_then(|v| <[f64; 3]>::try_from(v).ok());
        let mut jumped: Option<(Instant, Vec<usize>)> = None;
        let fly_fwd = cam.forward();
        let fly_horiz_len = (fly_fwd[0] * fly_fwd[0] + fly_fwd[2] * fly_fwd[2]).sqrt().max(1e-6);
        let fly_m = fly_speed / 60.0;
        let fly_step = [fly_fwd[0] / fly_horiz_len * fly_m, 0.0, fly_fwd[2] / fly_horiz_len * fly_m];
        let mut in_flight = std::collections::VecDeque::new();
        let (mut sharp_done, mut calm, mut coarse_sum) = (false, 0u32, 0usize);
        let mut luma_before: Option<(f64, Vec<f64>)> = None;
        let mut corner_before = None;
        let snap_step = (frames / 4).max(1);
        let mut snap_idx = 0usize;

        let mut walk_centre: Option<glam::DVec3> = None;
        // (the scattered objects drawn as objects once changed, and their revisions sent: `sync_scattered`)
        let mut scattered_synced: rustc_hash::FxHashMap<tp_physics::ObjectId, u64> = Default::default();
        for f in 0..frames {
            if aa_cycle {
                use tp_render::post::AaMode;
                const CYCLE: [AaMode; 8] = [
                    AaMode::Taa, AaMode::Smaa, AaMode::Fxaa, AaMode::None, AaMode::Fxaa, AaMode::Smaa, AaMode::Taa, AaMode::None,
                ];
                renderer.options.post.aa_mode = CYCLE[f as usize % CYCLE.len()];
            }
            if let Some(s) = spin {
                cam.yaw += s.to_radians();
            }
            // (`--jump=x,z,high`: at image 30 the eye is that far, `high` m over the ground there, which it has never seen; the nodes made there told by
            // half seconds)
            if let (Some([dx, dz, high]), 30) = (jump, f) {
                (cam.eye[0], cam.eye[2]) = (cam.eye[0] + dx, cam.eye[2] + dz);
                cam.eye[1] = high + renderer.tree_lod.terrain.as_ref().and_then(|t| t.surface_at(cam.eye[0], cam.eye[2])).unwrap_or(0.0);
                jumped = Some((Instant::now(), vec![0usize; 1]));
                if let Some(ref mut w) = world {
                    w.focus = glam::DVec3::from_array(cam.eye);
                }
            }
            if fly && f > 0 {
                cam.eye[0] += fly_step[0];
                cam.eye[2] += fly_step[2];
                // (`--walk`: the eye 1.7 m over the ground, as a player walks; a flight at one height ended inside a hillside, the image black)
                if walk {
                    if let Some(y) = renderer.tree_lod.terrain.as_ref().and_then(|t| t.surface_at(cam.eye[0], cam.eye[2])) {
                        cam.eye[1] = y + 1.7;
                    }
                }
                // (the world's columns follow the eye, as the app's)
                if let Some(ref mut w) = world {
                    w.focus = glam::DVec3::from_array(cam.eye);
                }
            }
            // (the world's time this frame: the dig or blast, its step, what is handed to the renderer)
            let t_world = Instant::now();
            if let (Some((n, r, blast)), Some(w)) = (dig_walk, world.as_mut()) {
                let k = f.saturating_sub(dig_from) as usize / 6;
                if f >= dig_from && (f - dig_from) % 6 == 0 && k < n {
                    let eye = glam::DVec3::from_array(cam.eye);
                    let fwd = glam::DVec3::from_array(cam.forward());
                    if walk_centre.is_none() {
                        walk_centre = w.raycast(eye, fwd, 300.0).map(|h| h.point);
                    }
                    if let Some(centre) = walk_centre {
                        // (a spiral of 0.35 m steps around the first hit, each dig where the ray toward it meets the ground now)
                        let a = (k as f64).sqrt() * 3.6;
                        let d = if blast { 0.6 } else { 0.35 } * (k as f64).sqrt();
                        let to = centre + glam::DVec3::new(a.cos() * d, 0.0, a.sin() * d) - eye;
                        if let Some(h) = w.raycast(eye, to.normalize(), 300.0) {
                            if w.stats.islands_ms > 0.0 {
                                println!("  islands f{f}: searched in {:.2} ms, {} detached so far", w.stats.islands_ms, w.stats.islands);
                            }
                            if blast {
                                let r = w.apply_command(tp_world::Command::Explode { center: h.point, radius_m: r, force: 1600.0, ignite: false, seed: k as u32 });
                                if let tp_world::CommandOutcome::Explode(r) = r {
                                    println!(
                                        "  blast f{f}: {:.1} ms, {} terrain cells, {} objects breaking, {} grains, {} objects now",
                                        w.stats.last_blast_ms,
                                        r.terrain_cells_removed,
                                        r.fractured_objects,
                                        r.grains_released,
                                        w.objects.len()
                                    );
                                }
                            } else {
                                w.apply_command(tp_world::Command::Dig { center: h.point, radius_m: r, material: None });
                            }
                        }
                    }
                }
            }
            if let Some(ref mut w) = world {
                w.step(FIXED_DT);
                sync_water(&ctx, &mut renderer, w, &mut splashes, &cam, width as f64 / height as f64, false);
                sync_scattered(&mut renderer, w, &mut scattered_synced);
                sync_regional(&mut renderer, w);
                let edits = w.take_terrain_edits();
                if !edits.is_empty() {
                    for (k, g) in w.ground_over(&edits, tp_render::blades::GRASS_CELL) {
                        renderer.blades.set_ground(k.0, k.1, g);
                    }
                    renderer.tree_lod.queue_terrain_edits(edits);
                }
            }
            let world_ms = t_world.elapsed().as_secs_f64() * 1000.0;
            if f >= 2 {
                world_times.push(world_ms);
            }
            let t_frame = Instant::now();
            let frame_time = world.as_ref().map_or(clock_s as f32 + f as f32 * 0.016, |w| w.time_s as f32);
            let rendered = renderer.render_frame(&ctx, &cam, &target.view, width, height, frame_time);
            if latency > 0 {
                in_flight.push_back(ctx.queue.submit(std::iter::empty()));
                if in_flight.len() > latency {
                    let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: in_flight.pop_front(), timeout: None });
                }
            } else if !unbounded {
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            if sharp && !sharp_done {
                let n = renderer.tree_lod.asked_coarse;
                coarse_sum += n;
                calm = if n <= 12 { calm + 1 } else { 0 };
                if calm >= 8 && f >= 20 {
                    println!("  sharp after {} frames, {:.2} s ({:.0} leaves too coarse a frame on average)", f - 7, t_run.elapsed().as_secs_f64(), coarse_sum as f64 / (f + 1) as f64);
                    sharp_done = true;
                }
            }
            let spent_ms = t_frame.elapsed().as_secs_f64() * 1000.0;
            if let Some(fps) = pace {
                let next = t_run + std::time::Duration::from_secs_f64((f + 1) as f64 / fps);
                if let Some(wait) = next.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            match rendered {
                Ok(stats) => {
                    let frame_cpu_ms = spent_ms;
                    if f >= 2 {
                        max_frame_cpu_ms = max_frame_cpu_ms.max(frame_cpu_ms);
                    }
                    if slow_ms.is_some_and(|s| frame_cpu_ms + world_ms > s) {
                        println!(
                            "  slow f{f:>5}: world {world_ms:7.1} ms [stream {:.1}, of it scattered {:.1}, statics {:.1}] | frame {frame_cpu_ms:7.1} ms (tree step {:.1} [harvest {:.1}, roots {:.1}, walk {:.1}, sort {:.1}, prelude {:.1} (regions {:.1}), instances {:.1} = regions {:.1} + hits {:.1} + variants {:.1} + pages {:.1}, submit {:.1}] / sync {:.1} [objects {:.1}, nodes {:.1}, flush {:.1}, splat {:.1}] / enc {:.1} / sub {:.1}) | GPU {:.1} ms | nodes {} (+{}) | atlas {} bricks, {} layers",
                            world.as_ref().map_or(0.0, |w| w.stats.stream_ms),
                            world.as_ref().map_or(0.0, |w| w.stats.scatter_ms),
                            world.as_ref().map_or(0.0, |w| w.stats.statics_ms),
                            stats.cpu_step_ms,
                            renderer.tree_lod.step_parts.harvest,
                            renderer.tree_lod.step_parts.roots,
                            renderer.tree_lod.step_parts.walk,
                            renderer.tree_lod.step_parts.sort,
                            renderer.tree_lod.step_parts.prelude,
                            renderer.tree_lod.step_parts.prelude_regions,
                            renderer.tree_lod.step_parts.instances,
                            renderer.tree_lod.terrain.as_ref().map_or(0.0, |t| t.inst_parts[0]),
                            renderer.tree_lod.terrain.as_ref().map_or(0.0, |t| t.inst_parts[1]),
                            renderer.tree_lod.terrain.as_ref().map_or(0.0, |t| t.inst_parts[2]),
                            renderer.tree_lod.terrain.as_ref().map_or(0.0, |t| t.inst_parts[3]),
                            renderer.tree_lod.step_parts.submit,
                            stats.cpu_sync_ms,
                            renderer.tree_lod.step_parts.objects,
                            renderer.tree_lod.step_parts.nodes,
                            renderer.tree_lod.step_parts.flush,
                            renderer.tree_lod.step_parts.splat,
                            stats.cpu_encode_ms,
                            stats.cpu_submit_ms,
                            stats.timings.total_gpu_ms,
                            stats.tree_nodes,
                            stats.generated_nodes,
                            stats.atlas_bricks,
                            stats.atlas_layers
                        );
                    }
                    cpu_step_sum += stats.cpu_step_ms;
                    cpu_sync_sum += stats.cpu_sync_ms;
                    cpu_enc_sum += stats.cpu_encode_ms;
                    cpu_sub_sum += stats.cpu_submit_ms;
                    total_gen_nodes += stats.generated_nodes;
                    if let Some((t, made)) = jumped.as_mut() {
                        made.resize((t.elapsed().as_secs_f64() * 2.0) as usize + 1, 0);
                        *made.last_mut().unwrap() += stats.generated_nodes;
                    }
                    gen_since += stats.generated_nodes;
                    if budget && (f + 1) % 60 == 0 {
                        println!(
                            "  budget f{:>5} | GPU {:>6.2} ms | resolution {:>3.0}% ({}x{}) | LOD scale {:.2} | reach {:>4.1} m | nodes {:>7} | atlas {} bricks, {} layers P {:.2}",
                            f + 1,
                            stats.timings.total_gpu_ms,
                            stats.resolution_share() * 100.0,
                            stats.trace_width,
                            stats.trace_height,
                            stats.detail_scale,
                            stats.detail_reach_m,
                            stats.tree_nodes,
                            stats.atlas_bricks,
                            stats.atlas_layers,
                            stats.atlas_pressure
                        );
                    }
                    if trace_lod && (f + 1) % 60 == 0 {
                        let t = renderer.tree_lod.take_trace();
                        println!(
                            "  lod f{:>5} {:>5.1} s | nodes {:>7} (+{:>5} made) | asks read {:>3}, ids {:>6} (known {:>6}) | coarse leaves {:>7}, left unasked {:>7}, wanted {:>6} (asked {:>5}) | batches {:>3}, parents {:>5}, busy frames {:>2}, root batches {:>2} | deferred {:>4} (regions {:>4}, variants {:>4}, near {:>3}, tiles {:>4}), followed {:>5} | regions held {:>6} + {:>6}, cleared {:>3} | harvest ms a frame: paging {:.2}, read {:.2}, taken {:.2} (longest {:.1}, {:.1}, {:.1}) | P {:.2}",
                            f + 1,
                            t_run.elapsed().as_secs_f64(),
                            stats.tree_nodes,
                            gen_since,
                            t.readbacks,
                            t.asked_ids,
                            t.asked_known,
                            t.leaves_coarse / t.frames.max(1),
                            t.skipped_unasked / t.frames.max(1),
                            t.wants / t.frames.max(1),
                            t.wants_asked / t.frames.max(1),
                            t.batches,
                            t.parents_sent,
                            t.busy_frames,
                            t.root_batches,
                            t.deferred,
                            t.waits[0],
                            t.waits[1],
                            t.waits[2],
                            t.waits[3],
                            t.followed,
                            t.regions.0,
                            t.regions.1,
                            t.regions.2,
                            t.harvest[0] / t.frames.max(1) as f64,
                            t.harvest[1] / t.frames.max(1) as f64,
                            t.harvest[2] / t.frames.max(1) as f64,
                            t.harvest_most[0],
                            t.harvest_most[1],
                            t.harvest_most[2],
                            stats.atlas_pressure
                        );
                        gen_since = 0;
                    }
                    if let Some(ratio) = luma {
                        let corner = renderer.tree_lod.terrain.as_ref().and_then(|t| t.corner);
                        if corner != corner_before {
                            println!("  luma f{f:>5}: root window at {corner:?}");
                            corner_before = corner;
                        }
                        if let Ok(rgba) = target.read_rgba8(&ctx) {
                            let (mean, tiles) = tile_lumas(&rgba, width as usize, height as usize);
                            if let Some((m0, t0)) = &luma_before {
                                let darker = tiles.iter().zip(t0).filter(|(a, b)| **a < **b * ratio).count();
                                if mean < m0 * ratio || darker * 8 > tiles.len() {
                                    println!("  luma f{f:>5}: mean {m0:.2} -> {mean:.2}, {darker} of {} tiles darker", tiles.len());
                                }
                            }
                            if let Some(path) = flag_value(args, "luma-csv") {
                                use std::io::Write;
                                if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                                    let row: Vec<String> = tiles.iter().map(|v| format!("{v:.2}")).collect();
                                    let _ = writeln!(file, "{scene_id},{f},{},{}", corner.map_or(0, |c| c[0] * 1_000_000 + c[1] * 1000 + c[2]), row.join(","));
                                }
                            }
                            luma_before = Some((mean, tiles));
                        }
                    }
                    if snaps.contains(&f) {
                        let snap_path = out_dir.join(format!("{scene_id}{suffix}_f{f}.png"));
                        let _ = target.save_png(&ctx, &snap_path);
                    }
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
        if let Some((_, made)) = &jumped {
            println!("  Jump: nodes made each half second after it: {made:?}");
        }
        if let (Some(p), Some(w)) = (edit_at, world.as_ref()) {
            // (the water over the edit and around it, after the frames: its ground as the water reads it, its depth)
            let c = w.water.config.cell;
            let (x, z) = w.water.world_to_col(p.x, p.z);
            let mut line = String::new();
            for dx in [-4, -2, 0, 2, 4] {
                let t = w.water.tiles.get(&((x + dx).div_euclid(16), z.div_euclid(16)));
                let i = ((x + dx).rem_euclid(16) + 16 * z.rem_euclid(16)) as usize;
                if let Some(t) = t {
                    line += &format!(" [{:+} ground {:.2} m, water {:.2} m]", dx, t.ground[i] * c, t.depth[i] * c);
                } else {
                    line += &format!(" [{dx:+} no tile]");
                }
            }
            println!("  Water at the edit ({:.2}, {:.2}), columns along x:{line}", p.x, p.z);
        }
        // (a debug probe: the terrain tree's leaves along a ray, --probe=x,y,z,dx,dy,dz)
        if let Some(v) = flag_value(args, "probe").map(|s| s.split(',').filter_map(|x| x.parse::<f64>().ok()).collect::<Vec<_>>()) {
            if v.len() == 6 {
                let l = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt();
                let mut last = None;
                let mut t = 0.5;
                while t < 60.0 {
                    let p = [v[0] + v[3] / l * t, v[1] + v[4] / l * t, v[2] + v[5] / l * t];
                    let leaf = renderer.tree_lod.leaf_at(p);
                    if leaf != last {
                        println!("  probe t={t:5.2} m p=({:.2}, {:.2}, {:.2}) leaf {:?}", p[0], p[1], p[2], leaf);
                        last = leaf;
                    }
                    t += 0.05;
                }
            }
        }
        if renderer.tree_lod.edit_stats.0 > 0 {
            let (n, ms, generated, longest) = renderer.tree_lod.edit_stats;
            println!(
                "  Terrain edits: {n} bricks applied in {ms:.1} ms, {longest:.1} ms in a frame at most ({generated} parents generated here), {} stored, {} waiting",
                renderer.tree_lod.edits.len(),
                renderer.tree_lod.edit_queue.len()
            );
        }
        if snow_cm.is_some() {
            println!(
                "  Snow tree: depth={} cm, queue_left={}",
                renderer.tree_lod.snow_depth(),
                renderer.tree_lod.snow_queue_len()
            );
        }
        if census {
            let reach = renderer.reach_now();
            let rows = renderer.tree_lod.census(cam.eye, cam.forward(), 0.75, reach + 2.0);
            println!("  Terrain rows by level (within the fine reach + 2 m, before the eye, out of view):");
            for (k, r) in rows.iter().enumerate() {
                println!("    {:>6} cm: {:>7} {:>7} {:>7}", 1u32 << k, r[0], r[1], r[2]);
            }
            let sum = |i: usize| rows.iter().map(|r| r[i]).sum::<usize>();
            println!("    total    : {:>7} {:>7} {:>7} of {} rows", sum(0), sum(1), sum(2), renderer.atlas.used_rows());
        }
        if sharp && !sharp_done {
            println!("  sharp: not within {frames} frames ({} leaves too coarse now, {:.0} a frame on average)", renderer.tree_lod.asked_coarse, coarse_sum as f64 / frames as f64);
        }
        let drained_timings = renderer.drain_timings(&ctx);
        let wall_ms = t_run.elapsed().as_secs_f64() * 1000.0 / (frames as f64);

        let Some(mut stats) = last_stats else {
            continue;
        };
        if drained_timings.total_gpu_ms > 0.0 {
            stats.timings = drained_timings;
        }

        // (the world's step and what it hands to the renderer, each frame)
        if world.is_some() && !world_times.is_empty() {
            world_times.sort_by(f64::total_cmp);
            let n = world_times.len();
            println!(
                "  World/frame: {:.3} ms (median {:.3}, p99 {:.3}, worst {:.3})",
                world_times.iter().sum::<f64>() / n as f64,
                world_times[n / 2],
                world_times[(n * 99 / 100).min(n - 1)],
                world_times[n - 1]
            );
        }
        if let Some(told) = crate::given::told() {
            let kept = renderer.tree_lod.terrain.as_ref().and_then(|t| t.job.given_tiles().map(|t| (t.kept(), t.made())));
            let (kept, made) = kept.unwrap_or_default();
            println!("  The land given: {told}; {kept} kept, {made} made for the renderer and the world alike");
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
        let fn_f = frames as f64;
        println!(
            "  Load+Warm: {:7.1} ms | Wall/frame: {:5.2} ms (peak CPU {:5.2} ms | step {:.2} / sync {:.2} / enc {:.2} / sub {:.2} ms) | Trace: {}x{} -> {}x{} | Steady GPU: {:5.2} ms ({:5.1} FPS)",
            load_ms,
            wall_ms,
            max_frame_cpu_ms,
            cpu_step_sum / fn_f,
            cpu_sync_sum / fn_f,
            cpu_enc_sum / fn_f,
            cpu_sub_sum / fn_f,
            stats.trace_width,
            stats.trace_height,
            stats.width,
            stats.height,
            avg_gpu,
            if avg_gpu > 0.0 { 1000.0 / avg_gpu } else { 0.0 }
        );
        println!(
            "  World: {} objects | {} tree nodes (+{} gen) | {} atlas bricks ({} layers, {:.1} MB, P={:.2}, staticsNear={:.1} MB) -> {}",
            stats.objects,
            stats.tree_nodes,
            total_gen_nodes,
            stats.atlas_bricks,
            stats.atlas_layers,
            stats.atlas_data_mb,
            stats.atlas_pressure,
            stats.statics_near_mb,
            png_path.display()
        );
        if renderer.objects.regional_received() > 0 || renderer.objects.regional_busy() > 0 {
            println!(
                "  Regional: {} nodes sampled by the samplers, {} requests in flight",
                renderer.objects.regional_received(),
                renderer.objects.regional_busy()
            );
            // (the world's: bricks generated, edited, written before they were generated)
            if let Some(ref w) = world {
                let parts: Vec<_> = w.objects.values().filter_map(|o| o.regional.as_deref()).collect();
                println!(
                    "  Regional world: {} bricks generated, {} known, {} edited, {} written before generated",
                    parts.iter().map(|p| p.generated).sum::<u64>(),
                    parts.iter().map(|p| p.regional.known.len()).sum::<usize>(),
                    parts.iter().map(|p| p.regional.edited.len()).sum::<usize>(),
                    parts.iter().map(|p| p.unknown_writes).sum::<u64>()
                );
            }
        }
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

/// The image's mean luminance and that of its 32 × 18 tiles (0 to 255).
fn tile_lumas(rgba: &[u8], w: usize, h: usize) -> (f64, Vec<f64>) {
    let (nx, ny) = (32usize, 18usize);
    let (mut sum, mut n) = (vec![0.0f64; nx * ny], vec![0u32; nx * ny]);
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let p = &rgba[4 * (y * w + x)..];
            let t = y * ny / h * nx + x * nx / w;
            sum[t] += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
            n[t] += 1;
        }
    }
    let mean = sum.iter().sum::<f64>() / n.iter().sum::<u32>().max(1) as f64;
    (mean, sum.iter().zip(&n).map(|(s, n)| s / (*n).max(1) as f64).collect())
}

/// The regional objects' bricks edited in the world drawn as they are (`take_regional_edits`): their trees reduced again over them,
/// never rebuilt from the world's volume (which holds what was generated).
pub fn sync_regional(renderer: &mut VoxelRenderer, world: &mut VoxelWorld) {
    for (oid, keys) in world.take_regional_edits() {
        let bricks = world.brick_contents(oid, &keys);
        let (name, d) = (world.objects[oid].name.clone(), world.objects[oid].volume.dims);
        renderer.edit_regional_object(&name, bricks, d.to_array());
    }
}

/// The world's scattered objects that changed and the pieces cut off anything, as the app draws them (`sync_world_to_renderer`): at
/// its first change a scattered object is taken out of the terrain's tree (`TreeLod.unstamp`) and drawn as an object; its bricks made
/// again a few milliseconds a frame. The scene's own objects are left to the renderer's copy, as before.
pub fn sync_scattered(renderer: &mut VoxelRenderer, world: &VoxelWorld, synced: &mut rustc_hash::FxHashMap<tp_physics::ObjectId, u64>) {
    for (oid, obj) in &world.objects {
        let Some(s) = obj.scatter else {
            // (a piece cut off: a stump left standing, a part that falls; a slice's piece, any body)
            if obj.fragment || obj.mode == tp_world::Mode::Rigid {
                let (pos, rot) = (obj.position.to_array(), [obj.rotation.x, obj.rotation.y, obj.rotation.z, obj.rotation.w]);
                if synced.get(&oid) != Some(&obj.revision) {
                    renderer.update_object_volume(&obj.name, &obj.volume, pos, rot);
                    synced.insert(oid, obj.revision);
                } else if !matches!(obj.mode, tp_world::Mode::Static) {
                    renderer.sync_object_pose(&obj.name, pos, rot);
                }
            }
            continue;
        };
        if s.intact(obj) {
            continue;
        }
        let ((p, q), d) = (s.stamped_at, obj.volume.dims);
        let o = tp_render::Stamped {
            id: obj.name.clone(),
            rule: s.rule,
            seed: s.seed,
            column: s.column,
            position: p.to_array(),
            rotation: [q.x, q.y, q.z, q.w],
            dims: [d.x, d.y, d.z],
        };
        let r = obj.rotation;
        let moving = !matches!(obj.mode, tp_world::Mode::Static);
        renderer.draw_scattered(&o, &obj.volume, obj.position.to_array(), [r.x, r.y, r.z, r.w], synced.get(&oid) != Some(&obj.revision), moving);
        synced.insert(oid, obj.revision);
    }
    if renderer.tree_lod.unstamps_waiting() > 0 {
        let terrain = &world.terrain;
        renderer.tree_lod.pump_unstamps(3.0, &|x, y, z| terrain.terrain_cell(x, y, z));
    }
}

/// The world's basins' messages as the renderer takes them.
pub fn basin_draws(msgs: Vec<tp_physics::BasinMessage>) -> Vec<tp_render::basins::BasinDraw> {
    msgs.into_iter()
        .map(|b| tp_render::basins::BasinDraw {
            id: b.id,
            level: b.level,
            hollow: b.hollow,
            tiles: b.tiles.into_iter().map(|t| tp_render::basins::BasinDrawTile { key: t.key, mask: t.mask, ground: t.ground, roof: t.roof }).collect(),
        })
        .collect()
}

/// Hand the world's water to the renderer: the sea's map once (`first`), then the basins and the water and lava tiles changed.
pub fn sync_water(
    ctx: &GpuContext,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
    splashes: &mut Splashes,
    camera: &Camera,
    aspect: f64,
    first: bool,
) {
    // (the authority's weather events, when they changed: the same sky, rain and bolts as the world's)
    renderer.sync_weather(&world.scene_weather);
    let mut falls = Vec::new();
    // (the burning bricks, state; the dust and steam raised since the last frame, events aged from their step)
    let (dust, steam) = world.take_effects();
    let now = world.time_s;
    let fx = &mut renderer.effects.state;
    for (e, t) in dust {
        fx.dust([e.position.x, e.position.y, e.position.z], e.radius, e.opacity, e.color, t, now);
    }
    for (p, t) in steam {
        fx.steam([p.x, p.y, p.z], t);
    }
    fx.fires = world.fire_records();
    if first {
        let map = world.water.sea_map.as_ref().map(|m| SeaMapData {
            level: m.level,
            x0: m.x0,
            z0: m.z0,
            cell: m.cell,
            nx: m.nx as u32,
            nz: m.nz as u32,
            mask: &m.mask,
            shore: &m.shore,
        });
        renderer.water.set_sea(&ctx.device, &ctx.queue, map);
        let far = world.water.sea_far.as_ref().map(|m| ([m.x0, m.z0, m.cell], m.nx as u32, &m.mask[..]));
        renderer.water.set_far_sea(&ctx.device, &ctx.queue, far);
        renderer.water.varied_swell = world.water.varied_swell;
        renderer.water.manning = world.water.config.manning as f32;
        renderer.water.flow = world.water.draw_flow;
        let rivers = world.standing_rivers().map_or_else(Vec::new, |r| r.segments());
        renderer.water.set_rivers(&ctx.device, &ctx.queue, &rivers);
    }
    // (the lakes as basins and the caves' water: before the tiles, whose corners read their levels)
    let basins = world.take_basin_draws(first);
    if !basins.is_empty() {
        let o = world.water.origin;
        renderer.water.basins.apply(&basin_draws(basins), world.water.config.cell, [o.x, o.y, o.z]);
    }
    for lava in [false, true] {
        loop {
            let tiles = world.take_water_draws(lava, 4096);
            if tiles.is_empty() {
                break;
            }
            if !lava {
                let o = world.water.origin;
                let surfaces: Vec<tp_render::basins::WaterTileSurface> = tiles
                    .iter()
                    .filter_map(|(k, _)| {
                        let t = world.water.tiles.get(k)?;
                        let mut g = Box::new([0.0f32; 256]);
                        let mut d = Box::new([0.0f32; 256]);
                        for i in 0..256 {
                            g[i] = t.ground[i] as f32;
                            d[i] = t.depth[i] as f32;
                        }
                        Some(tp_render::basins::WaterTileSurface { key: *k, ground: g, depth: d, basin: Box::new(t.basin) })
                    })
                    .collect();
                renderer.water.basins.apply_tiles(&surfaces, world.water.config.cell, [o.x, o.y, o.z], world.water.sea_level_cells);
            }
            renderer.water.upload_tiles(&ctx.device, &ctx.queue, lava, &tiles);
            if !first {
                break;
            }
        }
    }
    let eye = camera.eye;
    renderer.water.set_eye_surface(
        tp_world::water_world::surface_at(&world.terrain, eye[0], eye[2]),
        world.sea_wave_at(eye[0], eye[2], world.time_s),
    );
    // (the rigid bodies in the solver for the wakes and the hulls cut out of the water: `renderer.ts:wakes`)
    if renderer.water.active() {
        let bodies: Vec<tp_render::water::WakeBody<'_>> = world
            .objects
            .iter()
            .filter(|(_, o)| o.mode == tp_world::Mode::Rigid && o.body.is_some() && o.volume.solid_count > 0)
            .map(|(_, o)| {
                let (lo, hi) = o.world_aabb();
                tp_render::water::WakeBody {
                    key: o.key(),
                    lo: lo.to_array(),
                    hi: hi.to_array(),
                    position: o.position.to_array(),
                    rotation: o.rotation.to_array(),
                    volume: &o.volume,
                    revision: o.revision,
                }
            })
            .collect();
        let water = &world.water;
        let level_at = |x: f64, z: f64| match &water.sea_map {
            Some(m) if water.sea_near(x, z) => Some(m.level),
            _ => water.surface_m_at(x, z),
        };
        falls = renderer.water.set_wakes(&ctx.queue, &bodies, &level_at, now);
    }
    // (the page's drops as `tp-app` makes them: falling in, the rain landing, the waterfalls' feet, the jets)
    let ticks = world.time_s * 60.0;
    for f in falls {
        splashes.splash([f[0], f[1], f[2]], f[1], f[3] as usize, f[4], f[5], ticks, 2.0);
    }
    {
        let terrain = &world.terrain;
        let water = &world.water;
        let basins_ref = &renderer.water.basins;
        let ground = |x: f64, z: f64| tp_world::water_world::surface_at(terrain, x, z);
        let level = |x: f64, z: f64, y: f64| {
            let mut l: Option<f64> = None;
            if let Some(m) = &water.sea_map {
                if water.sea_near(x, z) {
                    let s = m.level + world.sea_wave_at(x, z, world.time_s);
                    if s > y {
                        l = Some(s);
                    }
                }
            }
            if let Some(s) = basins_ref.level_over_world(x, y, z) {
                if s > l.unwrap_or(y) {
                    l = Some(s);
                }
            }
            l
        };
        let rain = world.scene_weather.state_at(eye[0], eye[2], world.time_s).rain;
        let sky = SplashWorld { ground: &ground, water: &level, rain };
        let forward = camera.forward();
        let fov = (camera.fov_deg as f64 * std::f64::consts::PI / 360.0).tan();
        let feet: Vec<f32> = world.water_feet.values().flatten().copied().collect();
        let jets: Vec<Jet> = world
            .jets()
            .into_iter()
            .map(|j| Jet { point: [j.point[0], j.point[1], j.point[2]], rate: j.rate, direction: j.direction, speed: j.speed, spread: j.spread })
            .collect();
        splashes.flush(&sky, eye, forward, fov, aspect, &feet, water.config.cell, &jets, ticks);
    }
    // (the debris and grains in flight, state: the renderer draws them at the shown time until the next upload; the drops after them)
    let mut particles = world.particle_segments();
    particles.extend_from_slice(&splashes.list);
    renderer.set_particles(ctx, &particles);
    // (actors added or removed while the world runs: their parts uploaded to or dropped from the renderer)
    let changes = world.model_actors.take_changes(false);
    for id in &changes.despawned {
        for data in world.model_actors.model_data.values() {
            for p in &data.parts {
                renderer.remove_object(&format!("{id}/{}", p.name));
            }
        }
    }
    // (the machines and every moving body: their poses drawn; newly spawned actor parts uploaded once)
    for (oid, obj) in &world.objects {
        if obj.mode != tp_world::Mode::Static {
            let q = obj.rotation;
            let (pos, rot) = (obj.position.to_array(), [q.x, q.y, q.z, q.w]);
            if !renderer.sync_object_pose(&obj.name, pos, rot) && world.model_actors.part_of.contains_key(&oid) {
                renderer.update_object_volume(&obj.name, &obj.volume, pos, rot);
            }
        }
    }
    let rev = world.particle_water.revision;
    if !world.particle_water.particles.is_empty() || rev != 0 || first {
        let clusters = world.particle_water_volumes();
        renderer.sync_fluid_clusters(rev, clusters);
    }
}
