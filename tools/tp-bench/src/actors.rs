//! `tp-bench actors` — the characters seen close up and what they cost: a scene stepped, handed to the renderer as every game hands it
//! (`tp_game::WorldSync`), one of its actors photographed from several sides at chosen moments, laid on one sheet; or a crowd of them timed
//! with their skin and their cloth on and off, in turn, in the same run.
//!
//! - `--scene=test-models --actor=walker`: who is looked at (the scene's first actor by default), `--clip=run` the clip it plays.
//! - `--with='{"skin":true}'`: these options laid over every model of the scene, its file left as it is.
//! - `--do='[{"at":1.0,"clip":"roll"}]'`: `actor/v1` commands sent to it, each at its second.
//! - `--at=0.5,0.9`: when it is photographed (s); `--from=yaw:pitch:distance:height;…` each view of it (degrees from its front, metres).
//! - `--stand=x,z`: it stands there on the ground of a scene with terrain, whose detail is given the time to come.
//! - `--hide=Head,Neck`: these parts of it kept from the eye (their shadow stays).
//! - `--cost=8`: that many of it in two rows before the eye, `--away` m from it, the passes' times with `--switch` (`skin`, `cloth`) on, off, on,
//!   off (`--rounds`, `--frames` each).

use std::path::PathBuf;
use std::process::ExitCode;

use glam::DVec3;
use serde_json::{Value, json};
use tp_game::WorldSync;
use tp_render::{Camera, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

use crate::{flag_value, has_flag};

/// The scenes' files, the models of every scene read with more options.
struct With {
    files: FsAssetSource,
    options: Option<Value>,
}

impl AssetSource for With {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        let text = self.files.read_text(path)?;
        let Some(Value::Object(more)) = &self.options else { return Ok(text) };
        let Ok(mut scene) = serde_json::from_str::<Value>(&text) else { return Ok(text) };
        for m in scene.get_mut("models").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
            m.extend(more.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        Ok(scene.to_string())
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        self.files.read_bytes(path)
    }
}

fn numbers(s: &str, by: char) -> Vec<f64> {
    s.split(by).filter_map(|x| x.trim().parse().ok()).collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

pub fn run(args: &[String]) -> ExitCode {
    match go(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}

fn go(args: &[String]) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let num = |name: &str, or: f64| flag_value(args, name).and_then(|s| s.parse().ok()).unwrap_or(or);
    let scenes = flag_value(args, "scenes-dir").map_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")), PathBuf::from);
    let options = flag_value(args, "with").map(|s| serde_json::from_str(s).map_err(|e| format!("--with: {e}"))).transpose()?;
    let source = With { files: FsAssetSource::new(&scenes), options };
    let scene = flag_value(args, "scene").unwrap_or("test-models");
    let (width, height) = (num("width", 640.0) as u32, num("height", 800.0) as u32);
    let ctx = GpuContext::new_headless().map_err(|e| text(&e))?;
    let target = OffscreenTarget::new(&ctx.device, width, height);
    let shaders = flag_value(args, "shaders-dir").map_or_else(ShaderLibrary::default_dir, PathBuf::from);
    let mut renderer = VoxelRenderer::new(&ctx, shaders, target.format).map_err(|e| text(&e))?;
    renderer.options.post.reconstruct = false;
    renderer.options.sync_timings = flag_value(args, "cost").is_some();
    if let Some(aa) = flag_value(args, "aa") {
        renderer.options.post.aa_mode = if aa == "none" { tp_render::post::AaMode::None } else { tp_render::post::AaMode::Taa };
    }
    renderer.options.light_debug = num("light-debug", 0.0) as i32;
    renderer.options.view_mode = num("view", 0.0) as i32;
    if let Some(h) = flag_value(args, "hours").and_then(|s| s.parse().ok()) {
        renderer.options.time_of_day = Some(h);
    }
    let t = std::time::Instant::now();
    let loaded = load_scene(scene, &source).map_err(|e| text(&e))?;
    println!("{scene}: read in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut cam = renderer.load_scene(&ctx, &loaded).map_err(|e| text(&e))?;
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    let id = match flag_value(args, "actor") {
        Some(a) => a.to_string(),
        None => world.model_actors.list.first().map(|a| a.id.clone()).ok_or("no actor in this scene")?,
    };
    let who = |w: &VoxelWorld| w.model_actors.index_of(&id).ok_or_else(|| format!("no actor {id}"));
    let ai = who(&world)?;
    if let Some(clip) = flag_value(args, "clip") {
        world.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": id, "clip": clip, "fade": 0 })));
    }
    if let Some(at) = flag_value(args, "stand").map(|s| numbers(s, ',')).filter(|a| a.len() == 2) {
        let p = world.find_spawn(at[0], at[1], 0.0);
        world.focus = p;
        world.apply_command(Command::ModelActor(json!({ "type": "actor/v1", "id": id, "revive": { "position": [p.x, p.y, p.z] } })));
        cam = look(&[35.0, 10.0, 5.0], p, 0.0);
        for _ in 0..60 {
            world.step(FIXED_DT);
        }
        renderer.warm_up(&ctx, &cam, width, height, 32).map_err(|e| text(&e))?;
    }
    let aspect = width as f64 / height as f64;
    let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &cam, aspect);
    // (a crowd of them, made once the renderer has the scene's own: told as a game's are)
    let count = num("cost", 0.0) as usize;
    if count > 0 {
        let spec = world.model_actors.list[ai].made.clone();
        let p = world.model_actors.list[ai].p;
        for k in 1..count {
            let mut s = spec.clone();
            s["type"] = json!("actor-spawn/v1");
            s["id"] = json!(format!("crowd-{k}"));
            let (x, z) = (p[0] + (k % 4) as f64 * 1.1, p[2] - (k / 4) as f64 * 1.3);
            let y = if flag_value(args, "stand").is_some() { world.find_spawn(x, z, 0.0).y } else { p[1] };
            s["position"] = json!([x, y, z]);
            if let Some(clip) = flag_value(args, "clip") {
                s["clip"] = json!(clip);
            }
            let done = world.apply_command(Command::ModelActor(s));
            if !matches!(done, tp_world::CommandOutcome::Ok) {
                return Err(format!("crowd-{k}: {done:?}"));
            }
        }
    }
    let commands: Vec<Value> = flag_value(args, "do").map(|s| serde_json::from_str(s).map_err(|e| format!("--do: {e}"))).transpose()?.unwrap_or_default();
    let mut step = 0u64;
    let advance = |world: &mut VoxelWorld, step: &mut u64| {
        for c in &commands {
            if c["at"].as_f64().is_some_and(|at| (at * 60.0).round() as u64 == *step) {
                let mut c = c.clone();
                c["type"] = json!("actor/v1");
                c["id"] = json!(id);
                println!("{:.2} s: {:?}", *step as f64 / 60.0, world.apply_command(Command::ModelActor(c)));
            }
        }
        world.step(FIXED_DT);
        *step += 1;
    };

    if count > 0 {
        return cost(args, &ctx, &target, &mut renderer, &mut world, &mut sync, ai, width, height, &mut || ());
    }

    // (who is looked at: over its root, where its first part is: a clip may carry its body away from its root)
    let body = |w: &VoxelWorld, i: usize| {
        let a = &w.model_actors.list[i];
        let first = a.parts.first().and_then(|&o| w.objects.get(o)).map_or(DVec3::from_array(a.p), |o| {
            let d = o.volume.dims;
            o.position + o.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005)
        });
        (DVec3::new(first.x, a.p[1], first.z), a.yaw)
    };
    if let Some(parts) = flag_value(args, "hide") {
        renderer.hide_from_view(parts.split(',').map(|p| format!("{id}/{p}")));
    }
    let at = numbers(flag_value(args, "at").unwrap_or("0.5"), ',');
    let views: Vec<Vec<f64>> = flag_value(args, "from").unwrap_or("35:8:2.6:0.95;145:8:2.6:0.95").split(';').map(|v| numbers(v, ':')).collect();
    let still = has_flag(args, "still");
    let mut sheet = vec![0u8; (width * height * 4) as usize * at.len() * views.len()];
    let across = width as usize * views.len();
    let out = PathBuf::from(flag_value(args, "out").unwrap_or("target/bench-screens/actors.png"));
    for (row, &when) in at.iter().enumerate() {
        while (step as f64) < when * 60.0 {
            advance(&mut world, &mut step);
            // (every step drawn, as a window does: the cloth lives between two images)
            sync.before_step(&world);
            sync.objects(&mut world, &mut renderer);
            let (p, yaw) = body(&world, who(&world)?);
            cam = look(&views[0], p, yaw);
            renderer.render_frame(&ctx, &cam, &target.view, width, height, world.time_s as f32).map_err(|e| text(&e))?;
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        for (col, v) in views.iter().enumerate() {
            let (p, yaw) = body(&world, who(&world)?);
            cam = look(v, p, yaw);
            // (the same instant several times over: the image's history settles)
            for _ in 0..if still { 1 } else { 10 } {
                renderer.render_frame(&ctx, &cam, &target.view, width, height, world.time_s as f32).map_err(|e| text(&e))?;
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            let px = target.read_rgba8(&ctx).map_err(|e| text(&e))?;
            for y in 0..height as usize {
                let n = width as usize * 4;
                let o = ((row * height as usize + y) * across + col * width as usize) * 4;
                sheet[o..o + n].copy_from_slice(&px[y * n..y * n + n]);
            }
        }
    }
    tp_render::context::write_png(&out, across as u32, height * at.len() as u32, &sheet).map_err(|e| text(&e))?;
    println!("{} ({} x {}: a row a moment, a column a view)", out.display(), across, height as usize * at.len());
    Ok(())
}

/// The eye on view `v` (degrees round it from its front, degrees up, metres away, metres over its feet) of one standing at `p`, turned by `yaw`.
fn look(v: &[f64], p: DVec3, yaw: f64) -> Camera {
    let g = |k: usize, or: f64| v.get(k).copied().unwrap_or(or);
    let (a, up) = ((yaw + g(0, 35.0)).to_radians(), g(1, 8.0).to_radians());
    let at = p + DVec3::new(0.0, g(3, 0.95), 0.0);
    let eye = at + DVec3::new(a.sin() * up.cos(), up.sin(), a.cos() * up.cos()) * g(2, 2.6);
    Camera::look_at(eye.to_array(), at.to_array(), 48.0)
}

/// The passes' times over a crowd, each switch on and off in turn (A-B-A-B).
#[allow(clippy::too_many_arguments)]
fn cost(
    args: &[String],
    ctx: &GpuContext,
    target: &OffscreenTarget,
    renderer: &mut VoxelRenderer,
    world: &mut VoxelWorld,
    sync: &mut WorldSync,
    ai: usize,
    width: u32,
    height: u32,
    _each: &mut dyn FnMut(),
) -> Result<(), String> {
    let p = DVec3::from_array(world.model_actors.list[ai].p);
    let away = flag_value(args, "away").and_then(|s| s.parse().ok()).unwrap_or(4.0);
    let at = p + DVec3::new(1.65, 0.9, -0.65);
    let cam = Camera::look_at((at + DVec3::new(0.0, 0.5, away)).to_array(), at.to_array(), 48.0);
    let frames: usize = flag_value(args, "frames").and_then(|s| s.parse().ok()).unwrap_or(120);
    let switch = flag_value(args, "switch");
    for round in 0..flag_value(args, "rounds").and_then(|s| s.parse().ok()).unwrap_or(4) {
        let on = round % 2 == 0;
        match switch {
            None => {}
            Some("skin") => renderer.options.skins.on = on,
            Some("cloth") => renderer.options.skins.cloth = on,
            Some(s) => return Err(format!("--switch: skin or cloth expected ({s})")),
        }
        let mut total = Vec::new();
        let mut passes: Vec<(String, Vec<f64>)> = Vec::new();
        for f in 0..frames {
            world.step(FIXED_DT);
            sync.objects(world, renderer);
            let s = renderer.render_frame(ctx, &cam, &target.view, width, height, world.time_s as f32).map_err(|e| e.to_string())?;
            if f < frames / 4 {
                continue;
            }
            total.push(s.timings.total_gpu_ms);
            for t in &s.timings.passes {
                match passes.iter_mut().find(|p| p.0 == t.name) {
                    Some(p) => p.1.push(t.last_ms),
                    None => passes.push((t.name.clone(), vec![t.last_ms])),
                }
            }
        }
        let line: Vec<String> = passes.iter_mut().map(|(n, v)| format!("{n} {:.3}", median(v))).collect();
        let own: f64 = passes.iter_mut().filter(|p| p.0.starts_with("skin") || p.0 == "cloth").map(|p| median(&mut p.1)).sum();
        let (n, drawn) = renderer.skins.count();
        let state = switch.map_or(String::new(), |s| format!("{s} {} | ", if on { "on " } else { "off" }));
        println!("{state}GPU {:.3} ms, {own:.3} of it the skins' and cloths' own ({drawn} of {n} drawn) | {}", median(&mut total), line.join(", "));
    }
    if let Some(out) = flag_value(args, "out") {
        target.save_png(ctx, &PathBuf::from(out)).map_err(|e| e.to_string())?;
    }
    Ok(())
}
