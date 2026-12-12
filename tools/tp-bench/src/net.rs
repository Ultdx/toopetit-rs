//! `tp-bench net` (`net-bench.mjs`): a server's world and `--bots` clients, each a mirror world of its own on a thread of its own, linked
//! in memory (or over QUIC on the loopback with `--quic`); each bot's character spawned a few metres from the others and walked in a
//! circle (`--walk`), `--blasts` grenades thrown by the server among them. What it measures: the bytes a second each client is sent, by
//! section; the server's step and its publish (journal and replicas); the bots' frames; whether each bot's columns are the server's.
//!
//! `tp-bench net [--scene=test-river] [--scenes-dir=…] [--bots=4] [--seconds=12] [--walk] [--blasts=0] [--spread=6] [--quic]
//! [--bricks-every=4] [--no-zip] [--latency=ms]` (`--latency`: each way, on every bot's link)

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use glam::DVec3;
use tp_net::{ClientOptions, Connection, MemoryHub, NetClient, NetServer, ServerOptions};
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::character::CharacterController;
use tp_sdk::game::characters::{character_model, spawn_character};
use tp_sdk::game::input::Controls;
use tp_world::{Command, FIXED_DT, VoxelWorld};

use crate::{flag_value, has_flag};

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

const SECTIONS: &[(u8, &str)] = &[
    (1, "craters"),
    (2, "bricks"),
    (3, "objects"),
    (4, "names"),
    (5, "object bricks"),
    (6, "poses"),
    (7, "end"),
    (8, "actor spawn"),
    (9, "actor remove"),
    (10, "actors"),
    (11, "env"),
    (12, "events"),
    (13, "players"),
    (14, "fire"),
    (15, "particles"),
    (16, "effects"),
    (17, "replies"),
    (18, "regional"),
    (19, "regional bricks"),
    (20, "ack"),
    (21, "player states"),
    (22, "water"),
    (23, "blasts"),
    (24, "deflated"),
];

struct BotReport {
    frames: usize,
    bytes_in: u64,
    walked: f64,
    frame_ms: Vec<f64>,
    /// Columns it holds with the server, and those of them whose cells differ.
    shared: usize,
    differ: usize,
    /// Its own character's corrections (count, mean length, the largest) and the interpolation's delay at the end (ms).
    corrections: u64,
    corrected_m: f64,
    delay_ms: f64,
}

/// Each loaded column's cells hashed (its bricks by their place in the terrain, empty ones left out).
fn column_hashes(w: &VoxelWorld) -> rustc_hash::FxHashMap<(i32, i32), u64> {
    use std::hash::{Hash, Hasher};
    let mut out = rustc_hash::FxHashMap::default();
    for (&key, c) in &w.terrain.columns {
        let by0 = c.y_min_cm.div_euclid(16);
        let v = &c.volume;
        let mut keys: Vec<tp_voxel::BrickKey> = v.bricks.keys().chain(v.uniform.keys()).copied().collect();
        keys.sort_unstable_by_key(|k| {
            let [x, y, z] = k.coords();
            (by0 + y as i32, z, x)
        });
        keys.dedup();
        let mut h = rustc_hash::FxHasher::default();
        for k in keys {
            let cells = v.brick_data(k);
            if cells.iter().all(|&m| m == 0) {
                continue;
            }
            let [x, y, z] = k.coords();
            (x, by0 + y as i32, z).hash(&mut h);
            cells[..].hash(&mut h);
        }
        out.insert(key, h.finish());
    }
    out
}

pub fn run(args: &[String]) -> ExitCode {
    let dir = flag_value(args, "scenes-dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let scene = flag_value(args, "scene").unwrap_or("test-river").to_string();
    let bots: usize = flag_value(args, "bots").and_then(|s| s.parse().ok()).unwrap_or(4);
    let seconds: f64 = flag_value(args, "seconds").and_then(|s| s.parse().ok()).unwrap_or(12.0);
    let blasts: usize = flag_value(args, "blasts").and_then(|s| s.parse().ok()).unwrap_or(0);
    let spread: f64 = flag_value(args, "spread").and_then(|s| s.parse().ok()).unwrap_or(6.0);
    let (walk, quic) = (has_flag(args, "walk"), has_flag(args, "quic"));
    let latency: f64 = flag_value(args, "latency").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let loaded = match load_scene(&scene, &FsAssetSource::new(&dir)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("net: scene {scene}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let engine = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let sources = |w: &mut VoxelWorld| {
        let (a, b) = (FsAssetSource::new(&dir), FsAssetSource::new(&engine));
        character_model(w, &[&a, &b]).map(|(m, c, _)| (m, c))
    };
    let mut world = tp_net::game_world(&loaded, 0);
    let model = sources(&mut world);
    let centre = loaded.description.camera.as_ref().map_or(DVec3::ZERO, |c| DVec3::from_array(c.target));
    world.focus = centre;
    let mut server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new(scene.clone()) });
    if let Some(n) = flag_value(args, "bricks-every").and_then(|s| s.parse().ok()) {
        server.options.limits.bricks_every = n;
    }
    if has_flag(args, "no-zip") {
        server.options.limits.compress = false;
    }
    let hub = MemoryHub::new();
    let mut quic_addr = None;
    if quic {
        let l = tp_net::quic::QuicListener::bind("127.0.0.1:0").expect("QUIC");
        quic_addr = Some(l.local_addr().to_string());
        server.listen(Box::new(l));
    } else {
        server.listen(Box::new(hub.listener()));
    }
    server.start(&mut world);
    println!("net: scene {scene}, {bots} bots {}, {seconds} s{}{}", if quic { "over QUIC" } else { "in memory" }, if walk { ", walking" } else { "" }, if blasts > 0 { format!(", {blasts} blasts") } else { String::new() });

    // (each bot: its connection made here, its world and its steps on a thread of its own)
    let stop = Arc::new(AtomicBool::new(false));
    let reports = Arc::new(Mutex::new(Vec::new()));
    let truth: Arc<Mutex<Option<rustc_hash::FxHashMap<(i32, i32), u64>>>> = Arc::new(Mutex::new(None));
    // (the bots stand still once the run is over: the world settles, nothing written any more)
    let quiet = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    for b in 0..bots {
        let conn: Box<dyn Connection> = match &quic_addr {
            Some(a) => Box::new(tp_net::quic::QuicConnection::connect(a, Duration::from_secs(5)).expect("connected")),
            None => Box::new(hub.connect()),
        };
        // (a link felt `--latency` ms longer each way)
        let conn: Box<dyn Connection> = if latency > 0.0 { Box::new(tp_net::Delayed::new(conn, latency)) } else { conn };
        let (loaded, stop, reports, scene, truth) = (loaded.clone(), Arc::clone(&stop), Arc::clone(&reports), scene.clone(), Arc::clone(&truth));
        let quiet = Arc::clone(&quiet);
        let (dir, engine) = (dir.clone(), engine.clone());
        let angle = b as f64 / bots.max(1) as f64 * std::f64::consts::TAU;
        let home = centre + DVec3::new(angle.cos(), 0.0, angle.sin()) * spread;
        threads.push(std::thread::spawn(move || {
            let mut client = NetClient::connect(conn, &ClientOptions { nickname: format!("bot{b}"), scene: Some(scene) });
            let t0 = Instant::now();
            while client.poll_welcome().expect("welcomed").is_none() {
                assert!(t0.elapsed().as_secs() < 30, "no welcome");
                std::thread::sleep(Duration::from_millis(2));
            }
            let mut w = tp_net::game_world(&loaded, 1);
            w.focus = home + DVec3::Y * 1.6;
            client.attach(&mut w);
            let (a, e) = (FsAssetSource::new(&dir), FsAssetSource::new(&engine));
            let mut ch = None;
            if let Some((m, clip, _)) = character_model(&mut w, &[&a, &e]) {
                let feet = w.find_spawn(home.x, home.z, 0.04);
                if spawn_character(&mut w, "player", m, Some(clip), feet, 0.0).is_ok() {
                    ch = Some(CharacterController::new("player"));
                }
            }
            let (mut frames, mut frame_ms, mut last, mut walked, mut prev) = (0, Vec::new(), Instant::now(), 0.0, None::<DVec3>);
            while !stop.load(Ordering::Acquire) {
                let f0 = Instant::now();
                let dt = f0.duration_since(last).as_secs_f64().clamp(0.0, 0.1);
                last = f0;
                client.pump(&mut w);
                for _ in 0..w.pace.advance(dt) {
                    if let Some(c) = ch.as_mut() {
                        let t = w.tick as f64 / 60.0;
                        let still = quiet.load(Ordering::Acquire);
                        let controls = if walk && !still { Controls { forward: 1.0, yaw: t * 0.8 + angle, ..Default::default() } } else { Controls::default() };
                        let _ = c.before_step(&mut w, &controls);
                    }
                    w.step(FIXED_DT);
                }
                client.flush(&mut w);
                if let Some(s) = tp_sdk::game::character::character_state(&w, "player") {
                    if let Some(p) = prev {
                        walked += p.distance(s.feet);
                    }
                    prev = Some(s.feet);
                    w.focus = s.feet + DVec3::Y * 1.6;
                }
                frames += 1;
                frame_ms.push(f0.elapsed().as_secs_f64() * 1000.0);
                std::thread::sleep(Duration::from_millis(8));
            }
            // (its columns against the server's, the server's taken once its last states came)
            let mine = column_hashes(&w);
            let (mut shared, mut differ) = (0, 0);
            if let Some(t) = truth.lock().unwrap().as_ref() {
                for (k, h) in &mine {
                    if let Some(s) = t.get(k) {
                        shared += 1;
                        differ += usize::from(s != h);
                    }
                }
            }
            let (corrections, corrected_m) = w.mirror.as_ref().map_or((0, 0.0), |m| (m.corrections, m.corrected_m));
            let delay_ms = client.delay_ms();
            reports.lock().unwrap().push(BotReport { frames, bytes_in: client.stats.bytes_in, walked, frame_ms, shared, differ, corrections, corrected_m, delay_ms });
        }));
    }

    // (the server: its steps at 60 a second, the clients' frames between them, a state every two)
    let start = Instant::now();
    let (mut last, mut step_ms, mut publish_ms) = (Instant::now(), Vec::new(), Vec::new());
    let mut thrown = 0;
    while start.elapsed().as_secs_f64() < seconds {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f64().clamp(0.0, 0.1);
        last = now;
        server.receive(&mut world);
        for _ in 0..world.pace.advance(dt) {
            server.before_step(&mut world);
            world.step(FIXED_DT);
            step_ms.push(world.stats.step_ms);
            let p0 = Instant::now();
            server.publish(&mut world);
            publish_ms.push(p0.elapsed().as_secs_f64() * 1000.0);
        }
        // (the grenades: one every few seconds among the bots, after the first two)
        if thrown < blasts && start.elapsed().as_secs_f64() > 2.0 + thrown as f64 * (seconds - 4.0) / blasts as f64 {
            let a = thrown as f64 * 2.3;
            let (x, z) = (centre.x + a.cos() * spread * 0.5, centre.z + a.sin() * spread * 0.5);
            let y = world.terrain.ground_height_m(x, z);
            world.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.8, force: 70.0, ignite: false, seed: thrown as u32 + 1 });
            thrown += 1;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let elapsed = start.elapsed().as_secs_f64();
    // (the world settles: 6 s more of steps and states, the bots standing; then the server stops and its last states arrive)
    quiet.store(true, Ordering::Release);
    let settle = Instant::now();
    while settle.elapsed().as_secs_f64() < 6.0 {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f64().clamp(0.0, 0.1);
        last = now;
        server.receive(&mut world);
        for _ in 0..world.pace.advance(dt) {
            server.before_step(&mut world);
            world.step(FIXED_DT);
            server.publish(&mut world);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    server.publish_now(&mut world);
    std::thread::sleep(Duration::from_millis(500));
    *truth.lock().unwrap() = Some(column_hashes(&world));
    stop.store(true, Ordering::Release);
    for t in threads {
        let _ = t.join();
    }
    step_ms.sort_by(f64::total_cmp);
    publish_ms.sort_by(f64::total_cmp);
    let reports = reports.lock().unwrap();
    let st = &server.stats;
    println!(
        "server: {} states, step p50 {:.2} ms p95 {:.2} ms, publish p50 {:.3} ms p95 {:.3} ms, {} commands ({} refused), model {:?}",
        st.states,
        pct(&step_ms, 0.5),
        pct(&step_ms, 0.95),
        pct(&publish_ms, 0.5),
        pct(&publish_ms, 0.95),
        st.commands,
        st.refused,
        model.map(|m| m.0)
    );
    println!("sent: {:.0} B/s per client ({:.1} KB/s), by section:", st.bytes as f64 / elapsed / bots.max(1) as f64, st.bytes as f64 / elapsed / bots.max(1) as f64 / 1024.0);
    let mut by: Vec<(u8, u64)> = st.bytes_by_section.iter().map(|(&k, &v)| (k, v)).collect();
    by.sort_by_key(|(_, v)| std::cmp::Reverse(*v));
    for (tag, bytes) in by {
        let name = SECTIONS.iter().find(|(t, _)| *t == tag).map_or("?", |(_, n)| n);
        println!("  {name:>16}: {:>8.0} B/s per client", bytes as f64 / elapsed / bots.max(1) as f64);
    }
    for (i, r) in reports.iter().enumerate() {
        let mut ms = r.frame_ms.clone();
        ms.sort_by(f64::total_cmp);
        println!(
            "bot {i}: {} frames ({:.0}/s), its own work p50 {:.2} ms p95 {:.2} ms, received {:.1} KB/s, walked {:.1} m, columns {} shared {} differ, {} corrections ({:.1} cm mean), delay {:.0} ms",
            r.frames,
            r.frames as f64 / elapsed,
            pct(&ms, 0.5),
            pct(&ms, 0.95),
            r.bytes_in as f64 / elapsed / 1024.0,
            r.walked,
            r.shared,
            r.differ,
            r.corrections,
            if r.corrections > 0 { r.corrected_m / r.corrections as f64 * 100.0 } else { 0.0 },
            r.delay_ms
        );
    }
    ExitCode::SUCCESS
}
