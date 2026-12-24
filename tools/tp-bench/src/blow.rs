//! `tp-bench blow`: a long upright blade through a grove, drawn at the pace of the clock as a game is: the steps owed since the image before, then the image. Each blow
//! takes a slab 36 cm thick, 13 m high and 10 m long, box by box (10 cm along), out of every plant it meets within one step, then out of the ground a few boxes a step.
//!
//! Told of each blow: the images in the seconds after it (how many a second, those over 33 ms, the longest), the longest of them and the longest steps part by part,
//! and when the last piece came to be drawn.
//!
//! `tp-bench blow [--scene=test-plants] [--blows=3] [--beside] [--seconds=3] [--between=5] [--strips=5] [--detail=1] [--radius=12] [--list=6] [--shots=folder]
//! [--width=1280] [--height=720]`

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use glam::DVec3;
use tp_game::sync::WorldSync;
use tp_render::{Camera, GpuContext, OffscreenTarget, VoxelRenderer};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

use crate::{flag_value, has_flag};

const KERF: f64 = 0.36;
const LONG: f64 = 10.0;

fn taken(lo: DVec3, hi: DVec3, targets: Option<Vec<tp_physics::ObjectId>>) -> Command {
    let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
    Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets }
}

/// What a blow from `a` along `way` asks for: the plants' commands, then the ground's, one a box.
fn blow(w: &VoxelWorld, a: DVec3, way: DVec3) -> (Vec<Command>, Vec<Command>) {
    let half = (way.cross(DVec3::Y).normalize() * KERF * 0.5).abs() + (way * 0.05).abs();
    let ground = |p: DVec3| w.terrain.ground_height_m(p.x, p.z);
    let boxes: Vec<(DVec3, DVec3)> = (0..(LONG / 0.1) as usize)
        .map(|i| {
            let p = a + way * (i as f64 * 0.1);
            let y = ground(p);
            (DVec3::new(p.x - half.x, y - 0.3, p.z - half.z), DVec3::new(p.x + half.x, y + 13.0, p.z + half.z))
        })
        .collect();
    let mut plants = Vec::new();
    for (id, o) in w.objects.iter().filter(|(_, o)| o.scatter.is_some() || o.name.contains('#')) {
        let (lo, hi) = o.world_aabb();
        let met = boxes.iter().filter(|(a, b)| lo.cmple(*b).all() && hi.cmpge(*a).all());
        plants.extend(met.map(|(a, b)| taken(*a, *b, Some(vec![id]))));
    }
    let soil = boxes.iter().map(|(lo, hi)| {
        let top = lo.y + 0.3;
        taken(DVec3::new(lo.x, top - 0.9, lo.z), DVec3::new(hi.x, top + 0.2, hi.z), None)
    });
    (plants, soil.collect())
}

struct Image {
    /// Seconds after the blow, and how long it took (ms).
    at: f64,
    ms: f64,
    steps: Vec<f64>,
    /// The plants cut that the image still shows whole.
    leaving: usize,
    /// What made it, and the longest step in it.
    parts: Vec<(&'static str, f64)>,
    step: Vec<(&'static str, f64)>,
}

fn told(parts: &[(&'static str, f64)], least: f64) -> String {
    parts.iter().filter(|p| p.1 >= least).map(|(n, v)| format!("{n} {v:.0}")).collect::<Vec<_>>().join(", ")
}

pub fn run(args: &[String]) -> ExitCode {
    let dir = flag_value(args, "scenes-dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    match drawn(&dir, args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("blow: {e}");
            ExitCode::FAILURE
        }
    }
}

fn drawn(dir: &std::path::Path, args: &[String]) -> Result<(), String> {
    let number = |name: &str, d: f64| flag_value(args, name).and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
    let (blows, seconds, between, list) = (number("blows", 3.0) as usize, number("seconds", 3.0), number("between", 5.0), number("list", 6.0) as usize);
    let strips = number("strips", 5.0) as usize;
    let loaded = load_scene(flag_value(args, "scene").unwrap_or("test-plants"), &FsAssetSource::new(dir)).map_err(|e| e.to_string())?;
    let ctx = GpuContext::new_headless().map_err(|e| e.to_string())?;
    let (width, height) = (number("width", 1280.0) as u32, number("height", 720.0) as u32);
    let aspect = f64::from(width) / f64::from(height);
    let target = OffscreenTarget::new(&ctx.device, width, height);
    let mut renderer = VoxelRenderer::new(&ctx, tp_render::ShaderLibrary::default_dir(), target.format).map_err(|e| e.to_string())?;
    renderer.options.warm_ms = 4000.0;
    renderer.options.detail_scale = number("detail", 1.0);
    renderer.load_scene(&ctx, &loaded).map_err(|e| e.to_string())?;
    let mut w = tp_net::game_world(&loaded, 0);
    (w.cuts_beside, w.least_piece) = (has_flag(args, "beside"), 500);
    w.terrain.stream_radius = number("radius", 12.0);
    let at = DVec3::from_array(loaded.description.camera.as_ref().ok_or("a scene with a camera")?.target);
    crate::dig::warm(&mut w, at);
    // (the trees that stand there, the nearest first: a blow through each, on toward the next)
    let mut trees: Vec<(f64, DVec3, u64)> = w
        .objects
        .values()
        .filter(|o| o.scatter.is_some() && o.volume.solid_count > 60_000)
        .map(|o| {
            let (lo, hi) = o.world_aabb();
            let p = DVec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
            ((p.x - at.x).hypot(p.z - at.z), p, o.volume.solid_count)
        })
        .collect();
    trees.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("{} objects, {} trees: {:?}", w.objects.len(), trees.len(), trees.iter().take(6).map(|t| (t.0.round(), t.2)).collect::<Vec<_>>());
    let way_of = |k: usize| -> Option<(DVec3, DVec3)> {
        let p = trees.get(k)?.1;
        let next = trees.get((k + 1) % trees.len()).map_or(DVec3::X, |n| DVec3::new(n.1.x - p.x, 0.0, n.1.z - p.z));
        Some((p, next.try_normalize().unwrap_or(DVec3::X)))
    };
    // (three metres before the tree, a little beside the blade: where the one who strikes stands)
    let look = |w: &VoxelWorld, k: usize| -> Option<Camera> {
        let (p, way) = way_of(k)?;
        let eye = p - way * 4.0 + way.cross(DVec3::Y) * 0.8;
        let eye = eye.with_y(w.terrain.ground_height_m(eye.x, eye.z).max(p.y - 1.0) + 1.7);
        Some(Camera::look_at(eye.to_array(), (p + DVec3::Y * 1.5).to_array(), 60.0))
    };
    let mut camera = look(&w, 0).ok_or("no tree of this size there")?;
    let mut sync = WorldSync::new(&ctx, &mut renderer, &mut w, &camera, aspect);
    let shots = flag_value(args, "shots").map(PathBuf::from);
    if let Some(d) = &shots {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let mut frame = |w: &mut VoxelWorld, camera: &Camera, steps: usize, ask: &mut dyn FnMut(&mut VoxelWorld)| -> Result<Image, String> {
        let begun = Instant::now();
        w.focus = DVec3::from_array(camera.eye);
        let (mut each, mut longest) = (Vec::new(), (0.0, Vec::new()));
        for _ in 0..steps {
            sync.before_step(w);
            let t = Instant::now();
            ask(w);
            let asked = t.elapsed().as_secs_f64() * 1e3;
            w.step(FIXED_DT);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            each.push(ms);
            if ms > longest.0 {
                let (s, p) = (&w.stats, &w.stats.physics);
                let parts = vec![
                    ("asked", asked),
                    ("stream", s.stream_ms - s.statics_ms),
                    ("statics", s.statics_ms),
                    ("cuts", s.cuts_ms),
                    ("islands", s.islands_ms),
                    ("grains", s.granular_ms),
                    ("contacts", p.contacts_ms),
                    ("solver", p.rapier_ms),
                    ("all", s.step_ms),
                ];
                longest = (ms, parts);
            }
        }
        let t = Instant::now();
        sync.water(&ctx, &mut renderer, w, camera, aspect);
        sync.objects_at(w, &mut renderer, (w.pace.accumulator / FIXED_DT).clamp(0.0, 1.0));
        sync.terrain(w, &mut renderer);
        let handed = t.elapsed().as_secs_f64() * 1e3;
        let s = renderer.render_frame(&ctx, camera, &target.view, width, height, w.time_s as f32).map_err(|e| e.to_string())?;
        // (an image waits for the card's one before it, as a window's do)
        let t = Instant::now();
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let waited = t.elapsed().as_secs_f64() * 1e3;
        let p = &renderer.tree_lod.step_parts;
        let parts = vec![
            ("steps", each.iter().sum()),
            ("handed", handed),
            ("tree", s.cpu_step_ms),
            ("objects", p.objects),
            ("nodes", p.nodes),
            ("flush", p.flush),
            ("encoded", s.cpu_encode_ms + s.cpu_submit_ms),
            ("card waited", waited),
            ("card", s.timings.total_gpu_ms),
        ];
        Ok(Image { at: 0.0, ms: begun.elapsed().as_secs_f64() * 1e3, steps: each, leaving: renderer.objects.leaving(), parts, step: longest.1 })
    };
    for _ in 0..240 {
        frame(&mut w, &camera, 1, &mut |_| ())?;
    }
    for k in 0..blows {
        let Some(c) = look(&w, k) else { break };
        camera = c;
        let (p, way) = way_of(k).unwrap();
        for _ in 0..180 {
            frame(&mut w, &camera, 1, &mut |_| ())?;
        }
        // (the pace of the clock from here on, as an image at rest owes one step)
        let (mut last, start) = (Instant::now(), Instant::now());
        w.pace.accumulator = 0.0;
        let (mut plants, mut soil) = (Vec::new(), std::collections::VecDeque::new());
        let (mut struck, mut cells, mut images, mut rested) = (None, 0, Vec::<Image>::new(), Vec::new());
        let mut whole = 0.0;
        let mut n = 0;
        loop {
            let now = Instant::now();
            let steps = w.pace.advance((now - last).as_secs_f64().clamp(1e-4, 0.1));
            last = now;
            let begun = start.elapsed().as_secs_f64();
            if struck.is_none() && begun > 1.0 {
                (plants, soil) = { let b = blow(&w, p - way * 3.0, way); (b.0, b.1.into()) };
                println!("blow {k}: {} commands to the plants, {} to the ground; before it {:.0} images a second", plants.len(), soil.len(), 1e3 * rested.len() as f64 / rested.iter().sum::<f64>());
                struck = Some(start.elapsed().as_secs_f64());
                last = Instant::now();
            }
            let mut im = frame(&mut w, &camera, steps, &mut |w| {
                let now: Vec<Command> = if plants.is_empty() { soil.drain(..strips.min(soil.len())).collect() } else { std::mem::take(&mut plants) };
                for c in now {
                    if let CommandOutcome::Modify(r) = w.apply_command(c) {
                        cells += r.cells_changed;
                    }
                }
            })?;
            let Some(struck) = struck else {
                rested.push(im.ms);
                continue;
            };
            im.at = begun - struck;
            if im.leaving > 0 {
                whole = im.at;
            }
            if let Some(d) = &shots {
                if n % 12 == 0 {
                    let _ = target.save_png(&ctx, &d.join(format!("{k}-{n:04}.png")));
                    last = Instant::now();
                }
            }
            n += 1;
            let done = im.at > between;
            images.push(im);
            if done {
                break;
            }
        }
        let near: Vec<&Image> = images.iter().filter(|i| i.at < seconds).collect();
        let sum: f64 = near.iter().map(|i| i.ms).sum();
        let bodies = w.objects.values().filter(|o| o.mode == Mode::Rigid).count();
        println!(
            "  {cells} cells; in {seconds} s: {:.1} images a second, {} of {} over 33 ms, the longest {:.0} ms; {bodies} bodies, the last cut plant left the image after {whole:.1} s",
            1e3 * near.len() as f64 / sum,
            near.iter().filter(|i| i.ms > 33.0).count(),
            near.len(),
            near.iter().map(|i| i.ms).fold(0.0, f64::max)
        );
        let mean = |n: &str| near.iter().flat_map(|i| &i.parts).filter(|p| p.0 == n).map(|p| p.1).sum::<f64>() / near.len() as f64;
        let names: Vec<&'static str> = near.first().map(|i| i.parts.iter().map(|p| p.0).collect()).unwrap_or_default();
        println!("  a mean image: {}", told(&names.iter().map(|n| (*n, mean(n))).collect::<Vec<_>>(), 0.5));
        let mut long = near;
        long.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        for i in long.iter().take(list) {
            let steps: Vec<String> = i.steps.iter().map(|s| format!("{s:.0}")).collect();
            println!("  {:.2} s: {:>4.0} ms, steps [{}]; {}; its longest step: {}", i.at, i.ms, steps.join(" "), told(&i.parts, 2.0), told(&i.step, 1.0));
        }
    }
    Ok(())
}
