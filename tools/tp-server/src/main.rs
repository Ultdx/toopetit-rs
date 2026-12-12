//! `tp-server`: the dedicated multiplayer server (`tests/net-serve.mjs`, `startServer`). A world made from a scene as a game's host makes
//! it, stepped at 60 Hz whoever plays, its clients' frames taken between the steps and a state published every two; QUIC on `--bind`
//! (and Steam's P2P with `--steam`, built with the `steam` feature). No window, no GPU.
//!
//! ```text
//! tp-server [--scene=demo] [--scenes-dir=DIR] [--bind=0.0.0.0:7777] [--threads=0] [--players=64] [--seconds=N] [--steam]
//! ```

use std::path::{Path, PathBuf};

use tp_net::{NetServer, ServerOptions};
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::characters::character_model;
use tp_world::FIXED_DT;
use web_time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(&format!("--{name}=")).map(str::to_string));
    let has = |name: &str| args.iter().any(|a| a == &format!("--{name}"));
    if has("help") {
        println!("tp-server [--scene=demo] [--scenes-dir=DIR] [--bind=0.0.0.0:7777] [--threads=0] [--players=64] [--seconds=N] [--steam]");
        return;
    }
    // (the exploration demo's scenes first, as its game finds them, then the engine's)
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let demo_dir = root.join("games/exploration-demo/scenes");
    let engine_dir = root.join("scenes");
    let scene = flag("scene").unwrap_or_else(|| "demo".into());
    let dir = flag("scenes-dir").map(PathBuf::from).unwrap_or_else(|| if demo_dir.join(format!("{scene}.json")).is_file() { demo_dir.clone() } else { engine_dir.clone() });
    let threads: usize = flag("threads").and_then(|s| s.parse().ok()).unwrap_or(0);
    let bind = flag("bind").unwrap_or_else(|| "0.0.0.0:7777".into());
    let seconds: Option<f64> = flag("seconds").and_then(|s| s.parse().ok());

    let t0 = Instant::now();
    let loaded = match load_scene(&scene, &FsAssetSource::new(&dir)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("tp-server: scene '{scene}' in {}: {e}", dir.display());
            std::process::exit(1);
        }
    };
    let mut world = tp_net::game_world(&loaded, threads);
    // (the game's character model, chosen as its clients choose it: their palettes grow alike)
    let (own, engine) = (FsAssetSource::new(&dir), FsAssetSource::new(&engine_dir));
    if let Some((m, _, _)) = character_model(&mut world, &[&own, &engine]) {
        println!("tp-server: the players' model is '{m}'");
    }
    // (where the scene's camera looks: the world streams there until a player says where it is)
    if let Some(c) = &loaded.description.camera {
        world.focus = glam::DVec3::from_array(c.target);
    }
    println!("tp-server: scene '{scene}' loaded in {:.1} s, {} objects", t0.elapsed().as_secs_f64(), world.objects.len());

    let mut options = ServerOptions::new(scene.clone());
    if let Some(n) = flag("players").and_then(|s| s.parse().ok()) {
        options.limits.players_most = n;
    }
    let mut server = NetServer::new(options);
    match tp_net::quic::QuicListener::bind(&bind) {
        Ok(l) => server.listen(Box::new(l)),
        Err(e) => {
            eprintln!("tp-server: {e}");
            std::process::exit(1);
        }
    }
    if has("steam") {
        #[cfg(feature = "steam")]
        match tp_net::steam::SteamListener::start(None) {
            Ok(l) => server.listen(Box::new(l)),
            Err(e) => eprintln!("tp-server: Steam: {e}"),
        }
        #[cfg(not(feature = "steam"))]
        eprintln!("tp-server: built without Steam (cargo build -p tp-server --features steam)");
    }

    let start = Instant::now();
    let mut last = Instant::now();
    let mut report = Instant::now();
    let (mut steps_ms, mut bytes_then) = (Vec::<f64>::new(), 0u64);
    loop {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f64().clamp(0.0, 0.25);
        last = now;
        server.receive(&mut world);
        let steps = world.pace.advance(dt);
        for _ in 0..steps {
            server.before_step(&mut world);
            world.step(FIXED_DT);
            steps_ms.push(world.stats.step_ms);
            server.publish(&mut world);
        }
        if report.elapsed().as_secs_f64() >= 10.0 {
            steps_ms.sort_by(f64::total_cmp);
            let p = |q: f64| steps_ms.get(((steps_ms.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(0.0);
            let bytes = server.stats.bytes - bytes_then;
            bytes_then = server.stats.bytes;
            let players: Vec<String> = server.players().into_iter().map(|(h, n)| format!("{n} ({h})")).collect();
            println!(
                "tp-server: tick {}, {} players [{}], step p50 {:.2} ms p95 {:.2} ms, publish {:.2} ms, {:.0} KB/s sent, {} commands",
                world.tick,
                players.len(),
                players.join(", "),
                p(0.5),
                p(0.95),
                server.stats.publish_ms,
                bytes as f64 / 1024.0 / report.elapsed().as_secs_f64(),
                server.stats.commands
            );
            steps_ms.clear();
            report = Instant::now();
        }
        if seconds.is_some_and(|s| start.elapsed().as_secs_f64() >= s) {
            break;
        }
        // (the next step's time: slept, the loop wakes a little before it)
        let next = world.pace.fixed_dt - world.pace.accumulator / world.pace.time_scale.max(1e-3);
        let wait = (next - last.elapsed().as_secs_f64()).clamp(0.0, 0.016);
        if wait > 0.0005 {
            std::thread::sleep(Duration::from_secs_f64(wait * 0.9));
        }
    }
    println!("tp-server: stopped at tick {}", world.tick);
}
