//! `tp-server`: the dedicated multiplayer server (`tests/net-serve.mjs`, `startServer`). A world made from a scene as a game's host makes
//! it, stepped at 60 Hz whoever plays, its clients' frames taken between the steps and a state published every two; QUIC on `--bind`
//! (and Steam's P2P with `--steam`, built with the `steam` feature). No window, no GPU.
//!
//! ```text
//! tp-server [--scene=demo] [--scenes-dir=DIR] [--bind=0.0.0.0:7777] [--threads=0] [--players=64] [--seconds=N] [--steam]
//!           [--world=NAME] [--saves-dir=saves] [--autosave=30]
//! ```
//!
//! With `--world=NAME` the world is kept in `<saves-dir>/NAME.tpw`: loaded when it is there, written every `--autosave` seconds and when
//! the server stops (Ctrl-C): its terrain, objects, vehicles, water, weather, and where each player left.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tp_net::{NetServer, ServerOptions, WorldSaver};
use tp_scene::{AssetSource, FsAssetSource, load_scene};
use tp_sdk::game::characters::{add_models, character_model};
use tp_world::FIXED_DT;
use web_time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(&format!("--{name}=")).map(str::to_string));
    let has = |name: &str| args.iter().any(|a| a == &format!("--{name}"));
    if has("help") {
        println!("tp-server [--scene=demo] [--scenes-dir=DIR] [--bind=0.0.0.0:7777] [--threads=0] [--players=64] [--seconds=N] [--steam]");
        println!("          [--world=NAME] [--saves-dir=saves] [--autosave=30]");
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
    world.vehicle_kits =
        Some(tp_net::vehicle_kits(vec![Arc::new(FsAssetSource::new(&dir)) as Arc<dyn AssetSource>, Arc::new(FsAssetSource::new(&engine_dir))]));
    // (where the players start: the world streams there until one says where it is)
    let start_at = tp_net::scene_start(&loaded);
    world.focus = start_at.0;
    world.terrain.preload_around(start_at.0, 0, 64);
    println!("tp-server: scene '{scene}' loaded in {:.1} s, {} objects", t0.elapsed().as_secs_f64(), world.objects.len());

    let mut options = ServerOptions::new(scene.clone());
    options.spawn = Some(start_at);
    if let Some(n) = flag("players").and_then(|s| s.parse().ok()) {
        options.limits.players_most = n;
    }
    let mut server = NetServer::new(options);
    // (the world as its scene made it, what every client makes itself; then its save, then the game's own: the characters' model, chosen
    // as its clients choose it, sent to those who lack it)
    let base = tp_world::saved::Baseline::of(&world);
    server.start(&mut world);
    let (own, engine) = (FsAssetSource::new(&dir), FsAssetSource::new(&engine_dir));
    let mut saver = match flag("world") {
        None => None,
        Some(name) if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) => {
            eprintln!("tp-server: --world={name}: letters, digits, '-' and '_' expected");
            std::process::exit(1);
        }
        Some(name) => {
            let path = flag("saves-dir").map_or_else(|| PathBuf::from("saves"), PathBuf::from).join(format!("{name}.tpw"));
            let t = Instant::now();
            let opened = tp_net::open_world(&path).and_then(|store| {
                let mut s = WorldSaver::new(store, scene.clone(), base);
                let l = s.load(&mut world, &mut |w, ids| {
                    add_models(w, ids, &[&own, &engine]);
                })?;
                Ok((s, l))
            });
            match opened {
                Ok((s, l)) => {
                    match l {
                        Some(l) => {
                            println!("tp-server: world '{name}' loaded from {} in {:.2} s ({} records, tick {})", path.display(), t.elapsed().as_secs_f64(), l.records, world.tick);
                            l.problems.iter().for_each(|p| eprintln!("tp-server: not put back: {p}"));
                            server.load_players(&l.players);
                        }
                        None => println!("tp-server: a new world '{name}', kept in {}", path.display()),
                    }
                    Some(s)
                }
                Err(e) => {
                    eprintln!("tp-server: {}: {e}", path.display());
                    std::process::exit(1);
                }
            }
        }
    };
    let autosave: f64 = flag("autosave").and_then(|s| s.parse().ok()).unwrap_or(30.0f64).max(1.0);
    if let Some((m, _, _)) = character_model(&mut world, &[&own, &engine]) {
        println!("tp-server: the players' model is '{m}'");
    }
    // (Ctrl-C: the loop ends, the world is saved)
    let stop = Arc::new(AtomicBool::new(false));
    let asked = Arc::clone(&stop);
    if let Err(e) = ctrlc::set_handler(move || asked.store(true, Ordering::Relaxed)) {
        eprintln!("tp-server: Ctrl-C will not save: {e}");
    }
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
        if saver.as_mut().is_some_and(|s| s.due(autosave)) {
            save(saver.as_mut().unwrap(), &mut server, &mut world);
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
        if stop.load(Ordering::Relaxed) || seconds.is_some_and(|s| start.elapsed().as_secs_f64() >= s) {
            break;
        }
        // (the next step's time: slept, the loop wakes a little before it)
        let next = world.pace.fixed_dt - world.pace.accumulator / world.pace.time_scale.max(1e-3);
        let wait = (next - last.elapsed().as_secs_f64()).clamp(0.0, 0.016);
        if wait > 0.0005 {
            std::thread::sleep(Duration::from_secs_f64(wait * 0.9));
        }
    }
    if let Some(s) = saver.as_mut() {
        // (what is in the air landed first: 5 s of the world at most)
        for _ in 0..300 {
            if world.is_quiet() {
                break;
            }
            world.step(FIXED_DT);
        }
        save(s, &mut server, &mut world);
        // (one that could not be written: all of the world, once more)
        if let Err(e) = s.flush() {
            eprintln!("tp-server: not saved: {e}");
            save(s, &mut server, &mut world);
        }
        match s.flush() {
            Ok(()) => println!("tp-server: world saved"),
            Err(e) => eprintln!("tp-server: the world was not saved: {e}"),
        }
    }
    server.stop("the server stopped");
    println!("tp-server: stopped at tick {}", world.tick);
    // (the farewells on their way)
    std::thread::sleep(Duration::from_millis(200));
}

/// The world's changes since its last save written, its players with it.
fn save(s: &mut WorldSaver, server: &mut NetServer, world: &mut tp_world::VoxelWorld) {
    world.finish_cuts();
    let world = &*world;
    let players = server.players_saved(world, None);
    let done = s.save(world, &players, &|a| server.is_players(a, None));
    if let Some(e) = s.trouble.take() {
        eprintln!("tp-server: the save before was not written ({e}): all of the world is written again");
    }
    match done {
        Ok(n) if n.written + n.gone > 0 => println!("tp-server: saved {} records ({:.0} KB) in {:.1} ms", n.written, n.bytes as f64 / 1024.0, n.ms),
        Ok(_) => {}
        Err(e) => eprintln!("tp-server: not saved: {e}"),
    }
}
