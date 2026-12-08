//! `tp-showcase` — Deterministic Cinema Mode showcase recorder for `toopetit-rs`.
//!
//! Renders all 15 storyboard clips (3.0 s each = 45.0 s master) through the real `VoxelRenderer`,
//! `VoxelWorld`, and `tp_game::WorldSync` pipeline with locked Cinema Mode quality (`AgX`, Bloom,
//! Volumetric, TAA/TAAU, 1.0 resolution scale, LOD 0.50, 9 m fine reach, 50 m fine crowns, 14 km
//! view distance, zero adaptive downscale, zero HUD).
//!
//! Modes:
//! - `--mode=preview`  Render 4 keyframes + 2×2 contact sheet per shot (`target/showcase/preview/`)
//! - `--mode=record`   Render full 60 fps clips piped to `ffmpeg` (`target/showcase/clips/`) and
//!                     assemble `target/showcase/toopetit-rs-showcase-45s.mp4`
//! - `--mode=assemble` Concatenate existing `shot_01.mp4 .. shot_15.mp4` into the 45 s master MP4

mod shots;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, ExitCode, Stdio};
use std::time::Instant;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use tp_game::WorldSync;
use tp_render::post::{AaMode, TonemapMode};
use tp_render::{FrameBudget, GpuContext, OffscreenTarget, ShaderLibrary, VoxelRenderer};
use tp_scene::{AssetSource, FsAssetSource, SceneError, load_scene};
use tp_world::{FIXED_DT, VoxelWorld};

/// Asset source that checks custom showcase scenes first, then falls back through base & demo scene dirs.
pub struct LayeredAssetSource {
    roots: Vec<FsAssetSource>,
}

impl LayeredAssetSource {
    pub fn new(dirs: impl IntoIterator<Item = PathBuf>) -> Self {
        Self {
            roots: dirs.into_iter().filter(|d| d.is_dir()).map(FsAssetSource::new).collect(),
        }
    }
}

impl AssetSource for LayeredAssetSource {
    fn read_text(&self, path: &str) -> Result<String, SceneError> {
        let mut last_err = None;
        for root in &self.roots {
            match root.read_text(path) {
                Ok(s) => return Ok(s),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| SceneError::validation(format!("{path}: no asset roots configured"))))
    }

    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, SceneError> {
        let mut last_err = None;
        for root in &self.roots {
            match root.read_bytes(path) {
                Ok(b) => return Ok(b),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| SceneError::validation(format!("{path}: no asset roots configured"))))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Preview,
    Record,
    Assemble,
}

struct Config {
    mode: Mode,
    shots: Vec<u32>,
    width: u32,
    height: u32,
    fps: u32,
    scenes_dir: PathBuf,
    custom_dir: PathBuf,
    shaders_dir: PathBuf,
    out_dir: PathBuf,
    crf: u32,
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let prefix = format!("--{name}=");
    args.iter().find_map(|a| a.strip_prefix(&prefix))
}

const TOTAL_SHOTS: u32 = 16;

fn parse_shots(spec: Option<&str>) -> Vec<u32> {
    let Some(s) = spec else {
        return (1..=TOTAL_SHOTS).collect();
    };
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once("..") {
            let start: u32 = a.trim().parse().unwrap_or(1);
            let end: u32 = b.trim().parse().unwrap_or(TOTAL_SHOTS);
            for n in start..=end {
                if (1..=TOTAL_SHOTS).contains(&n) && !out.contains(&n) {
                    out.push(n);
                }
            }
        } else if let Some((a, b)) = p.split_once('-') {
            let start: u32 = a.trim().parse().unwrap_or(1);
            let end: u32 = b.trim().parse().unwrap_or(TOTAL_SHOTS);
            for n in start..=end {
                if (1..=TOTAL_SHOTS).contains(&n) && !out.contains(&n) {
                    out.push(n);
                }
            }
        } else if let Ok(n) = p.parse::<u32>() {
            if (1..=TOTAL_SHOTS).contains(&n) && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    if out.is_empty() { (1..=TOTAL_SHOTS).collect() } else { out }
}

fn locate_base_scenes_dir(args: &[String]) -> PathBuf {
    if let Some(d) = flag_value(args, "scenes-dir") {
        return PathBuf::from(d);
    }
    // The repository's scenes first (from the working folder or the workspace's root), the TypeScript engine's last.
    for cand in [
        PathBuf::from("scenes"),
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")),
        PathBuf::from("../test-voxel-engine/scenes"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    PathBuf::from("scenes")
}

fn parse_config() -> Config {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = match flag_value(&args, "mode").unwrap_or("preview") {
        "record" => Mode::Record,
        "assemble" => Mode::Assemble,
        _ => Mode::Preview,
    };
    let default_w = if mode == Mode::Preview { 960 } else { 1920 };
    let default_h = if mode == Mode::Preview { 540 } else { 1080 };
    let width = flag_value(&args, "width").and_then(|s| s.parse().ok()).unwrap_or(default_w);
    let height = flag_value(&args, "height").and_then(|s| s.parse().ok()).unwrap_or(default_h);
    let fps = flag_value(&args, "fps").and_then(|s| s.parse().ok()).unwrap_or(60);
    let crf = flag_value(&args, "crf").and_then(|s| s.parse().ok()).unwrap_or(15);
    let scenes_dir = locate_base_scenes_dir(&args);
    let custom_dir = flag_value(&args, "custom-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("scenes/showcase"));
    let shaders_dir = flag_value(&args, "shaders-dir")
        .map(PathBuf::from)
        .unwrap_or_else(ShaderLibrary::default_dir);
    let out_dir = flag_value(&args, "out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/showcase"));
    let shots = parse_shots(flag_value(&args, "shots"));
    Config {
        mode,
        shots,
        width,
        height,
        fps,
        scenes_dir,
        custom_dir,
        shaders_dir,
        out_dir,
        crf,
    }
}

/// Apply locked Cinema Mode quality settings to `VoxelRenderer`.
fn apply_cinema_quality(renderer: &mut VoxelRenderer, sun_hour: f32) {
    let mut budget = FrameBudget::default();
    budget.enabled = false;
    renderer.options.budget = budget;

    renderer.options.post.aa_mode = AaMode::Taa;
    renderer.options.post.reconstruct = true;
    renderer.options.post.reconstruct_scale = 1.0;
    renderer.options.post.tonemap = TonemapMode::AgX;
    renderer.options.post.bloom = true;
    renderer.options.post.auto_exposure = true;

    renderer.options.volumetric = true;
    renderer.options.detail_scale = 0.5;
    renderer.options.detail_reach_m = 9.0;
    renderer.options.max_gen_nodes_per_frame = 1024;
    renderer.options.edit_ms = 250.0;
    renderer.options.object_ms = 250.0;
    renderer.options.warm_ms = 6000.0;

    renderer.options.near_crowns = true;
    renderer.options.far_canopy = true;
    renderer.options.default_fronds = true;
    renderer.options.frond_range = Some([50.0, 0.94]);
    renderer.options.frond_thin = Some([25.0, 48.0]);
    renderer.options.frond_fill = Some([2.0, 1.67]);
    renderer.options.crown_air = Some([48.0, 50.0]);
    renderer.options.fine_crown_distance_m = Some(50.0);

    renderer.options.view_distance_m = None;
    renderer.options.outdoor_view_m = Some(14_000.0);
    renderer.options.outdoor_fog_start_frac = Some(10.0 / 14.0);
    renderer.options.default_sun_world = true;
    renderer.options.time_of_day = Some(sun_hour);

    renderer.options.weather.flash_apart = true;

    renderer.tree_lod.coarse_ahead = 4.0;
    renderer.tree_lod.follow_asks = true;
    renderer.tree_lod.prefetch_regions = true;
}

/// Read RGBA8 pixels from `target` (swapping BGRA -> RGBA when needed).
fn read_rgba(ctx: &GpuContext, target: &OffscreenTarget) -> Result<Vec<u8>, String> {
    let mut px = target.read_rgba8(ctx).map_err(|e| format!("read_rgba8: {e}"))?;
    if matches!(target.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb) {
        for chunk in px.chunks_exact_mut(4) {
            chunk.swap(0, 2);
        }
    }
    Ok(px)
}

/// Minimal dependency-free RGBA8 PNG writer (identical format to `tp-render`).
pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let mut raw = Vec::with_capacity((width as usize * 4 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter type 0
        let row = &rgba[y * width as usize * 4..(y + 1) * width as usize * 4];
        raw.extend_from_slice(row);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw).map_err(|e| format!("zlib: {e}"))?;
    let idat = enc.finish().map_err(|e| format!("zlib finish: {e}"))?;

    let mut out = Vec::with_capacity(idat.len() + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(kind, data);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &idat);
    push_chunk(&mut out, b"IEND", &[]);
    std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
}

fn crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in kind.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// Assemble 4 same-sized RGBA frames into a 2×2 contact sheet (each tile downscaled 2× to fit `w × h`).
fn build_contact_sheet(frames: &[Vec<u8>], w: u32, h: u32) -> Vec<u8> {
    let mut grid = vec![0u8; (w * h * 4) as usize];
    let hw = (w / 2) as usize;
    let hh = (h / 2) as usize;
    for (idx, src) in frames.iter().take(4).enumerate() {
        let ox = (idx % 2) * hw;
        let oy = (idx / 2) * hh;
        for y in 0..hh {
            let sy = (y * 2).min(h as usize - 1);
            for x in 0..hw {
                let sx = (x * 2).min(w as usize - 1);
                let si = (sy * w as usize + sx) * 4;
                let di = ((oy + y) * w as usize + (ox + x)) * 4;
                grid[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
    }
    grid
}

/// Spawn an `ffmpeg` subprocess consuming raw RGBA8 frames from stdin and writing an H.264 MP4 clip.
fn spawn_ffmpeg_clip(out_mp4: &Path, width: u32, height: u32, fps: u32, crf: u32) -> Result<Child, String> {
    if let Some(p) = out_mp4.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    ProcessCommand::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            &crf.to_string(),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(out_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to start ffmpeg: {e}"))
}

/// Generate a crisp pure-black `toopetit-rs` title card as raw RGBA8 (`width × height`) using `ffmpeg`
/// with Windows system font (`Bahnschrift` / `Segoe UI Bold`), falling back to clean pixel text if unavailable.
pub fn render_title_card_rgba(width: u32, height: u32) -> Vec<u8> {
    let font_main = [
        r"C\:/Windows/Fonts/segoeuib.ttf",
        r"C\:/Windows/Fonts/bahnschrift.ttf",
        r"C\:/Windows/Fonts/segoeui.ttf",
    ]
    .into_iter()
    .find(|p| Path::new(&p.replace(r"\:", ":")).is_file())
    .unwrap_or(r"C\:/Windows/Fonts/segoeui.ttf");

    let font_sub = [
        r"C\:/Windows/Fonts/segoeui.ttf",
        r"C\:/Windows/Fonts/bahnschrift.ttf",
    ]
    .into_iter()
    .find(|p| Path::new(&p.replace(r"\:", ":")).is_file())
    .unwrap_or(font_main);

    let main_size = ((height as f64) * 0.105).round() as u32;
    let sub_size = ((height as f64) * 0.030).round() as u32;
    let main_y = ((height as f64) * 0.425).round() as u32;
    let sub_y = ((height as f64) * 0.568).round() as u32;
    let line_y = ((height as f64) * 0.542).round() as u32;
    let line_w = ((width as f64) * 0.24).round() as u32;
    let line_x = (width - line_w) / 2;

    let filter = format!(
        "drawbox=x={line_x}:y={line_y}:w={line_w}:h=2:color=0xFFFFFF@0.55:t=fill,\
drawtext=fontfile='{font_main}':text='toopetit-rs':fontcolor=0xF5F7FA:fontsize={main_size}:x=(w-text_w)/2:y={main_y},\
drawtext=fontfile='{font_sub}':text='CENTIMETRIC RUST VOXEL ENGINE':fontcolor=0xCBD6E6:fontsize={sub_size}:x=(w-text_w)/2:y={sub_y}"
    );

    let out = ProcessCommand::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("color=c=black:s={width}x{height}:d=0.04"),
            "-vf",
            &filter,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .output();

    if let Ok(o) = out {
        let expected = (width as usize) * (height as usize) * 4;
        if o.status.success() && o.stdout.len() == expected {
            return o.stdout;
        }
        eprintln!("  [title card] ffmpeg drawtext fallback: {}", String::from_utf8_lossy(&o.stderr));
    }

    // Fallback: clean pure black frame with crisp white horizontal rule.
    let mut px = vec![0u8; (width * height * 4) as usize];
    for p in px.chunks_exact_mut(4) {
        p[3] = 255;
    }
    px
}

/// Concatenate `shot_01.mp4 .. shot_16.mp4` into the final Director's Cut v4 showcase MP4.
fn assemble_master(out_dir: &Path) -> Result<PathBuf, String> {
    let clips_dir = out_dir.join("clips");
    let concat_path = out_dir.join("concat.txt");
    let mut list = String::new();
    for id in 1..=TOTAL_SHOTS {
        let clip = clips_dir.join(format!("shot_{id:02}.mp4"));
        if !clip.is_file() {
            return Err(format!("missing clip {}", clip.display()));
        }
        let abs = std::fs::canonicalize(&clip).unwrap_or(clip);
        let clean = abs.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/");
        list.push_str(&format!("file '{clean}'\n"));
    }
    std::fs::write(&concat_path, list).map_err(|e| format!("write concat.txt: {e}"))?;

    let master = out_dir.join("toopetit-rs-showcase.mp4");
    let status = ProcessCommand::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
        ])
        .arg(&concat_path)
        .args(["-c", "copy", "-movflags", "+faststart"])
        .arg(&master)
        .status()
        .map_err(|e| format!("ffmpeg concat: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg concat exited with {status}"));
    }
    Ok(master)
}

fn main() -> ExitCode {
    let cfg = parse_config();
    if cfg.mode == Mode::Assemble {
        match assemble_master(&cfg.out_dir) {
            Ok(p) => {
                println!("Assembled showcase master: {}", p.display());
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if !cfg.scenes_dir.is_dir() {
        eprintln!("ERROR: scenes dir not found: {}", cfg.scenes_dir.display());
        return ExitCode::FAILURE;
    }

    // The exploration demo's scenes (`demo`): the repository's, or the TypeScript engine's demo game's.
    let demo_scenes_dir = cfg
        .scenes_dir
        .parent()
        .map(|p| {
            let here = p.join("games").join("exploration-demo").join("scenes");
            if here.is_dir() { here } else { p.join("examples").join("demo-game-toopetitcraft").join("scenes") }
        })
        .unwrap_or_default();
    let source = LayeredAssetSource::new([
        cfg.custom_dir.clone(),
        cfg.scenes_dir.clone(),
        demo_scenes_dir,
    ]);
    let ctx = match GpuContext::new_headless() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: headless wgpu init failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "tp-showcase | GPU: {} ({:?}) | mode={:?} | {}x{} @ {} fps | shots={:?}",
        ctx.caps.adapter_name, ctx.caps.backend, cfg.mode, cfg.width, cfg.height, cfg.fps, cfg.shots
    );

    let target = OffscreenTarget::new(&ctx.device, cfg.width, cfg.height);
    let mut renderer = match VoxelRenderer::new(&ctx, cfg.shaders_dir.clone(), target.format) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: VoxelRenderer::new failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let title_card = if cfg.shots.contains(&TOTAL_SHOTS) {
        Some(render_title_card_rgba(cfg.width, cfg.height))
    } else {
        None
    };

    let t_all = Instant::now();
    let mut failures = 0usize;

    for &shot_id in &cfg.shots {
        let Some(spec) = shots::shot_spec(shot_id) else {
            eprintln!("Unknown shot {shot_id}");
            failures += 1;
            continue;
        };
        let total_frames = (spec.duration_s * cfg.fps as f64).round().max(1.0) as u32;
        let preview_indices: [u32; 4] = [
            (total_frames as f64 * 0.05).round() as u32,
            (total_frames as f64 * 0.34).round() as u32,
            (total_frames as f64 * 0.67).round() as u32,
            (total_frames as f64 * 0.93).round() as u32,
        ];
        let t_shot = Instant::now();
        println!(
            "\n=== Shot {shot_id:02}: {} (scene: {}, {:.1}s / {total_frames}f) ===",
            spec.title, spec.scene_id, spec.duration_s
        );

        let loaded = match load_scene(spec.scene_id, &source) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  ERROR load_scene('{}'): {e}", spec.scene_id);
                failures += 1;
                continue;
            }
        };

        apply_cinema_quality(&mut renderer, spec.sun_hour);
        if let Some(auto_exp) = spec.auto_exposure {
            renderer.options.post.auto_exposure = auto_exp;
        }
        if let Some(max_exp) = spec.max_exposure {
            renderer.options.post.max_exposure = max_exp;
        }
        if let Some(km) = spec.force_view_km {
            renderer.options.view_distance_m = Some(km * 1000.0);
        }

        let default_cam = match renderer.load_scene(&ctx, &loaded) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  ERROR renderer.load_scene('{}'): {e}", spec.scene_id);
                failures += 1;
                continue;
            }
        };

        let mut world = VoxelWorld::from_loaded_scene(&loaded);
        if renderer.water.far {
            world.stand_rivers(&loaded);
        }
        if !world.particle_water.particles.is_empty() {
            if let Some(gpu_water) = tp_render::WaterPbfGpu::new(&ctx) {
                world.set_water_gpu(Some(Box::new(gpu_water)));
            }
        }

        // Create WorldSync BEFORE setup_shot so any vehicles, actors (Erika), or torches spawned
        // during setup_shot are recognized as new objects and uploaded to VoxelRenderer!
        let aspect = cfg.width as f64 / cfg.height as f64;
        let mut sync = WorldSync::new(&ctx, &mut renderer, &mut world, &default_cam, aspect);

        let mut runtime = match shots::setup_shot(
            shot_id,
            &ctx,
            &source,
            &loaded,
            &mut renderer,
            &mut world,
            default_cam,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  ERROR setup_shot({shot_id}): {e}");
                failures += 1;
                continue;
            }
        };

        let mut cam = runtime.camera_at(0.0, &world);
        world.focus = glam::DVec3::from_array(cam.eye);
        sync.objects(&mut world, &mut renderer);
        sync.water(&ctx, &mut renderer, &mut world, &cam, aspect);
        sync.terrain(&mut world, &mut renderer);

        // Warm up far/end view first if requested (prevents LOD pop-in on big pullbacks/zooms like Shot 12),
        // then warm up start pose thoroughly so frame 0 is 100% razor-sharp!
        for extra_cam in runtime.extra_warm_cameras(&world) {
            let _ = renderer.warm_up(&ctx, &extra_cam, cfg.width, cfg.height, 44);
        }
        if let Err(e) = renderer.warm_up(&ctx, &cam, cfg.width, cfg.height, spec.warm_rounds) {
            eprintln!("  ERROR warm_up shot {shot_id}: {e}");
            failures += 1;
            continue;
        }
        // Drain any progressive lying-snow tree refresh queue completely before Frame 0 so
        // snow-covered terrain never exhibits half-updated square snow tiles (Shot 10).
        let base_time = runtime.frame_time(&world);
        if world.terrain.snow_depth() > 0 {
            let mut drained = 0u32;
            for _ in 0..320 {
                sync.water(&ctx, &mut renderer, &mut world, &cam, aspect);
                sync.terrain(&mut world, &mut renderer);
                let _ = renderer.render_frame(&ctx, &cam, &target.view, cfg.width, cfg.height, base_time);
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                drained += 1;
                if renderer.tree_lod.snow_queue_len() == 0 && drained >= 8 {
                    break;
                }
            }
            println!(
                "  Snow render tree fully settled in {drained} passes (remaining queue={})",
                renderer.tree_lod.snow_queue_len()
            );
        }
        // Settle TAA, temporal cloud veil, light grid, and exposure with consecutive 60 Hz frames
        // leading right into t = 0 so cloud history has zero seam on Frame 0!
        for s_idx in 0..spec.settle_frames {
            let back_s = (spec.settle_frames - 1 - s_idx) as f32 / cfg.fps as f32;
            let pre_t = (base_time - back_s).max(0.0);
            sync.water(&ctx, &mut renderer, &mut world, &cam, aspect);
            sync.terrain(&mut world, &mut renderer);
            let _ = renderer.render_frame(&ctx, &cam, &target.view, cfg.width, cfg.height, pre_t);
            let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }

        let mut ffmpeg_child = if cfg.mode == Mode::Record {
            let clip_path = cfg.out_dir.join("clips").join(format!("shot_{shot_id:02}.mp4"));
            match spawn_ffmpeg_clip(&clip_path, cfg.width, cfg.height, cfg.fps, cfg.crf) {
                Ok(c) => Some(c),
                Err(e) => {
                    eprintln!("  ERROR {e}");
                    failures += 1;
                    continue;
                }
            }
        } else {
            None
        };

        let mut keyframe_rgbas: Vec<Vec<u8>> = Vec::with_capacity(4);
        let custom_preview = runtime.preview_frames(total_frames).unwrap_or(preview_indices);

        for f in 0..total_frames {
            let t_clip = f as f64 / cfg.fps as f64;
            let show_title = shot_id == TOTAL_SHOTS && t_clip >= spec.duration_s - 2.15;

            let rgba = if show_title {
                title_card.as_ref().expect("title card built for finale shot").clone()
            } else {
                // Step world & run shot-specific live actions for frame f.
                sync.before_step(&world);
                runtime.before_step(f, t_clip, &mut world, &mut renderer, &mut sync, &cam);
                if f > 0 {
                    world.step(FIXED_DT);
                    world.settle_water_thread();
                }
                runtime.after_step(f, t_clip, &mut world, &mut renderer);

                cam = runtime.camera_at(t_clip, &world);
                world.focus = glam::DVec3::from_array(cam.eye);
                let draw_cam = runtime.apply_shake(&cam, t_clip);

                sync.objects(&mut world, &mut renderer);
                sync.water(&ctx, &mut renderer, &mut world, &draw_cam, aspect);
                sync.terrain(&mut world, &mut renderer);

                let ft = runtime.frame_time(&world);
                if let Err(e) = renderer.render_frame(&ctx, &draw_cam, &target.view, cfg.width, cfg.height, ft) {
                    eprintln!("  ERROR render_frame shot {shot_id} f={f}: {e}");
                    failures += 1;
                    break;
                }
                let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });

                let need_pixels = cfg.mode == Mode::Record || custom_preview.contains(&f);
                if need_pixels {
                    match read_rgba(&ctx, &target) {
                        Ok(px) => px,
                        Err(e) => {
                            eprintln!("  ERROR {e}");
                            failures += 1;
                            break;
                        }
                    }
                } else {
                    Vec::new()
                }
            };

            if let Some(child) = ffmpeg_child.as_mut() {
                if let Some(stdin) = child.stdin.as_mut() {
                    if let Err(e) = stdin.write_all(&rgba) {
                        eprintln!("  ERROR writing frame {f} to ffmpeg: {e}");
                        failures += 1;
                        break;
                    }
                }
            }

            if custom_preview.contains(&f) && !rgba.is_empty() {
                keyframe_rgbas.push(rgba);
            }
        }

        if let Some(mut child) = ffmpeg_child {
            drop(child.stdin.take());
            match child.wait() {
                Ok(s) if s.success() => {}
                Ok(s) => {
                    eprintln!("  ERROR ffmpeg clip exited with {s}");
                    failures += 1;
                }
                Err(e) => {
                    eprintln!("  ERROR waiting for ffmpeg: {e}");
                    failures += 1;
                }
            }
        }

        // Always save 2×2 contact sheet in preview dir so every render is visually auditable.
        if keyframe_rgbas.len() == 4 {
            let sheet = build_contact_sheet(&keyframe_rgbas, cfg.width, cfg.height);
            let grid_path = cfg.out_dir.join("preview").join(format!("shot_{shot_id:02}_grid.png"));
            if let Err(e) = write_rgba_png(&grid_path, cfg.width, cfg.height, &sheet) {
                eprintln!("  WARNING contact sheet write failed: {e}");
            }
            // Also save the hero middle/late frame at full preview resolution for Shot inspection.
            let hero_idx = if shot_id == 15 { 2 } else { 2 };
            let hero_path = cfg.out_dir.join("preview").join(format!("shot_{shot_id:02}_hero.png"));
            let _ = write_rgba_png(&hero_path, cfg.width, cfg.height, &keyframe_rgbas[hero_idx]);
        }

        println!("  Done shot {shot_id:02} in {:.1} s", t_shot.elapsed().as_secs_f64());
    }

    if failures == 0 && cfg.mode == Mode::Record && cfg.shots.len() == TOTAL_SHOTS as usize {
        match assemble_master(&cfg.out_dir) {
            Ok(p) => println!("\nMASTER VIDEO READY: {} (total {:.1} s)", p.display(), t_all.elapsed().as_secs_f64()),
            Err(e) => {
                eprintln!("ERROR assembling master: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!("\nCompleted {} shot(s) in {:.1} s (failures={failures})", cfg.shots.len(), t_all.elapsed().as_secs_f64());
    }

    if failures == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
