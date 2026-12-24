//! The harness of the network's tests: a server's world and clients' worlds linked in memory, stepped together.
#![allow(dead_code)]

use std::path::Path;

use glam::DVec3;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tp_net::{ClientOptions, Connection, MemoryHub, NetClient, NetServer, ServerOptions};
use tp_scene::{FsAssetSource, LoadedScene, load_scene};
use tp_voxel::BrickKey;
use tp_world::{FIXED_DT, VoxelWorld};

pub fn scene(id: &str) -> Option<LoadedScene> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    Some(load_scene(id, &FsAssetSource::new(dir)).expect("scene"))
}

/// A connection whose frames take `lag` of the game's steps each way.
struct Lagged {
    inner: Box<dyn Connection>,
    clock: Arc<AtomicU64>,
    lag: u64,
    out: VecDeque<(u64, Vec<u8>)>,
    inbox: VecDeque<(u64, Vec<u8>)>,
}

impl Lagged {
    fn pump(&mut self) {
        let now = self.clock.load(Ordering::Relaxed);
        while self.out.front().is_some_and(|f| f.0 <= now) {
            let f = self.out.pop_front().unwrap().1;
            self.inner.send(f);
        }
        while let Some(f) = self.inner.recv() {
            self.inbox.push_back((now + self.lag, f));
        }
    }
}

impl Connection for Lagged {
    fn send(&mut self, frame: Vec<u8>) -> bool {
        self.out.push_back((self.clock.load(Ordering::Relaxed) + self.lag, frame));
        self.pump();
        true
    }
    fn recv(&mut self) -> Option<Vec<u8>> {
        self.pump();
        let now = self.clock.load(Ordering::Relaxed);
        if self.inbox.front().is_some_and(|f| f.0 <= now) { self.inbox.pop_front().map(|f| f.1) } else { None }
    }
    fn buffered(&self) -> usize {
        0
    }
    fn is_open(&self) -> bool {
        self.inner.is_open()
    }
    fn close(&mut self, reason: &str) {
        self.inner.close(reason);
    }
    fn remote(&self) -> String {
        self.inner.remote()
    }
}

pub struct Game {
    pub server_world: VoxelWorld,
    pub server: NetServer,
    pub hub: MemoryHub,
    pub clients: Vec<(NetClient, VoxelWorld)>,
    /// The steps a frame takes each way for the clients that join from now on.
    pub lag: u64,
    pub clock: Arc<AtomicU64>,
    /// How far the clients' time has run on past their steps (s): on a machine too slow for them.
    pub late: f64,
    /// Whether its worlds are made as played ([`Self::playing`]): their water's threads waited for at each step.
    pub played: bool,
}

impl Game {
    pub fn new(loaded: &LoadedScene, id: &str) -> Self {
        let mut server_world = VoxelWorld::from_loaded_scene(loaded);
        server_world.blast_loose = 0.1;
        let hub = MemoryHub::new();
        let mut server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new(id) });
        server.listen(Box::new(hub.listener()));
        server.start(&mut server_world);
        Self { server_world, server, hub, clients: Vec::new(), lag: 0, clock: Arc::default(), late: 0.0, played: false }
    }

    /// A game whose worlds are made as they are played (`tp_net::game_world`: their water on its thread, their snow on the edits).
    pub fn playing(loaded: &LoadedScene, id: &str) -> Self {
        let mut g = Self::new(loaded, id);
        g.server_world = tp_net::game_world(loaded, 2);
        g.server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new(id) });
        g.hub = MemoryHub::new();
        g.server.listen(Box::new(g.hub.listener()));
        g.server.start(&mut g.server_world);
        g.played = true;
        g
    }

    pub fn join(&mut self, loaded: &LoadedScene, id: &str, focus: DVec3) {
        self.join_as(loaded, id, focus, "");
    }

    /// The server's world made again from `loaded` and `store`'s save (none there: as the scene makes it), its server; its clients gone.
    /// What could not be put back.
    pub fn open(loaded: &LoadedScene, id: &str, store: &tp_net::MemoryStore) -> (Self, tp_net::WorldSaver, Vec<String>) {
        let mut g = Self::playing(loaded, id);
        let mut saver = tp_net::WorldSaver::new(Box::new(store.clone()), id, tp_world::saved::Baseline::of(&g.server_world));
        let mut problems = Vec::new();
        let dir = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut models = |w: &mut VoxelWorld, ids: &[String]| {
            tp_sdk::game::characters::add_models(w, ids, &[&dir]);
        };
        if let Some(l) = saver.load(&mut g.server_world, &mut models).expect("loaded") {
            g.server.load_players(&l.players);
            problems = l.problems;
        }
        (g, saver, problems)
    }

    /// The world saved as its server saves it.
    pub fn save(&mut self, saver: &mut tp_net::WorldSaver) -> tp_net::SaveStats {
        let players = self.server.players_saved(&self.server_world, None);
        let server = &self.server;
        saver.save(&self.server_world, &players, &|a| server.is_players(a, None)).expect("saved")
    }

    /// [`Self::join`], known again by `token`.
    pub fn join_as(&mut self, loaded: &LoadedScene, id: &str, focus: DVec3, token: &str) {
        let conn = Lagged { inner: Box::new(self.hub.connect()), clock: Arc::clone(&self.clock), lag: self.lag, out: VecDeque::new(), inbox: VecDeque::new() };
        let mut client = NetClient::connect(Box::new(conn), &ClientOptions { nickname: "bot".into(), scene: Some(id.into()), token: token.into() });
        let mut welcome = None;
        for _ in 0..10 + 4 * self.lag {
            self.step(1);
            if let Some(w) = client.poll_welcome().expect("welcomed") {
                welcome = Some(w);
                break;
            }
        }
        assert!(welcome.is_some(), "no welcome");
        let mut world = if self.played { tp_net::game_world(loaded, 2) } else { VoxelWorld::from_loaded_scene(loaded) };
        world.focus = focus;
        client.attach(&mut world);
        self.clients.push((client, world));
    }

    pub fn step(&mut self, n: usize) {
        for _ in 0..n {
            self.clock.fetch_add(1, Ordering::Relaxed);
            self.server.receive(&mut self.server_world);
            self.server.before_step(&mut self.server_world);
            self.server_world.step(FIXED_DT);
            self.server.publish(&mut self.server_world);
            let time = self.clock.load(Ordering::Relaxed) as f64 * FIXED_DT + self.late;
            for (c, w) in &mut self.clients {
                c.set_clock(time);
                c.pump(w);
                w.step(FIXED_DT);
            }
            if self.played {
                self.server_world.settle_water_thread();
                self.clients.iter_mut().for_each(|c| c.1.settle_water_thread());
            }
        }
    }

    /// Steps until the server's blasts are carved and its grains are down, then a second for the last states to arrive.
    pub fn settle(&mut self, most: usize) -> usize {
        // (the commands on their way first)
        self.step(4);
        let mut n = 4;
        while n < most && (!self.server_world.terrain.active_blasts.is_empty() || !self.server_world.granular.grains.is_empty()) {
            self.step(1);
            n += 1;
        }
        self.step(60);
        n
    }
}

/// A column's bricks by their place in the terrain (x, its layer from the origin, z), empty ones left out.
pub fn column_cells(w: &VoxelWorld, key: (i32, i32)) -> FxHashMap<[i32; 3], Vec<u8>> {
    let c = &w.terrain.columns[&key];
    let by0 = c.y_min_cm.div_euclid(16);
    let v = &c.volume;
    let mut out = FxHashMap::default();
    let keys: Vec<BrickKey> = v.bricks.keys().chain(v.uniform.keys()).copied().collect();
    for k in keys {
        let cells = v.brick_data(k);
        if cells.iter().all(|&m| m == 0) {
            continue;
        }
        let [x, y, z] = k.coords();
        out.insert([x as i32, by0 + y as i32, z as i32], cells.to_vec());
    }
    out
}

/// The columns both worlds hold that differ, and how many they share.
pub fn differing_columns(a: &VoxelWorld, b: &VoxelWorld) -> (Vec<((i32, i32), usize)>, usize) {
    let mut shared = 0;
    let mut out = Vec::new();
    for key in a.terrain.columns.keys() {
        if !b.terrain.columns.contains_key(key) {
            continue;
        }
        shared += 1;
        let (ca, cb) = (column_cells(a, *key), column_cells(b, *key));
        // (in the layers both span: a column is as deep as each side had to make it)
        let span = |w: &VoxelWorld| {
            let c = &w.terrain.columns[key];
            let lo = c.y_min_cm.div_euclid(16);
            (lo, lo + c.volume.dims.y.div_euclid(16))
        };
        let (sa, sb) = (span(a), span(b));
        let both = |at: &[i32; 3]| at[1] >= sa.0.max(sb.0) && at[1] < sa.1.min(sb.1);
        let mut bad = ca.iter().filter(|(at, cells)| both(at) && cb.get(*at) != Some(*cells)).count();
        bad += cb.keys().filter(|at| both(at) && !ca.contains_key(*at)).count();
        if bad > 0 {
            out.push((*key, bad));
        }
    }
    out.sort_unstable();
    (out, shared)
}


/// What differs in the first of `bad`'s columns: each brick, how many cells, whether each side holds it as edited.
pub fn explain(a: &VoxelWorld, b: &VoxelWorld, bad: &[((i32, i32), usize)]) -> String {
    let mut out = String::new();
    for (key, _) in bad.iter().take(4) {
        let (ca, cb) = (column_cells(a, *key), column_cells(b, *key));
        let edited = |w: &VoxelWorld, at: &[i32; 3]| {
            let c = &w.terrain.columns[key];
            let y = at[1] - c.y_min_cm.div_euclid(16);
            y >= 0 && c.edited_bricks.contains(&BrickKey::new(at[0] as u32, y as u32, at[2] as u32))
        };
        let keys: std::collections::BTreeSet<[i32; 3]> = ca.keys().chain(cb.keys()).copied().collect();
        for at in keys {
            let empty = vec![0u8; 4096];
            let (x, y) = (ca.get(&at).unwrap_or(&empty), cb.get(&at).unwrap_or(&empty));
            let n = x.iter().zip(y).filter(|(p, q)| p != q).count();
            if n > 0 {
                let solid = |l: &[u8]| l.iter().filter(|c| **c != 0).count();
                out += &format!("{key:?} {at:?}: {n} cells; {} and {} solid; edited {} {}\n", solid(x), solid(y), edited(a, &at), edited(b, &at));
            }
        }
    }
    out
}
