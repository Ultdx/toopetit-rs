//! The harness of the network's tests: a server's world and clients' worlds linked in memory, stepped together.
#![allow(dead_code)]

use std::path::Path;

use glam::DVec3;
use rustc_hash::FxHashMap;
use tp_net::{ClientOptions, MemoryHub, NetClient, NetServer, ServerOptions};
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

pub struct Game {
    pub server_world: VoxelWorld,
    pub server: NetServer,
    pub hub: MemoryHub,
    pub clients: Vec<(NetClient, VoxelWorld)>,
}

impl Game {
    pub fn new(loaded: &LoadedScene, id: &str) -> Self {
        let mut server_world = VoxelWorld::from_loaded_scene(loaded);
        server_world.blast_loose = 0.1;
        let hub = MemoryHub::new();
        let mut server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new(id) });
        server.listen(Box::new(hub.listener()));
        server.start(&mut server_world);
        Self { server_world, server, hub, clients: Vec::new() }
    }

    pub fn join(&mut self, loaded: &LoadedScene, id: &str, focus: DVec3) {
        let mut client = NetClient::connect(Box::new(self.hub.connect()), &ClientOptions { nickname: "bot".into(), scene: Some(id.into()) });
        let mut welcome = None;
        for _ in 0..10 {
            self.step(1);
            if let Some(w) = client.poll_welcome().expect("welcomed") {
                welcome = Some(w);
                break;
            }
        }
        assert!(welcome.is_some(), "no welcome");
        let mut world = VoxelWorld::from_loaded_scene(loaded);
        world.focus = focus;
        client.attach(&mut world);
        self.clients.push((client, world));
    }

    pub fn step(&mut self, n: usize) {
        for _ in 0..n {
            self.server.receive(&mut self.server_world);
            self.server.before_step(&mut self.server_world);
            self.server_world.step(FIXED_DT);
            self.server.publish(&mut self.server_world);
            for (c, w) in &mut self.clients {
                c.pump(w);
                w.step(FIXED_DT);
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
        let mut bad = 0;
        for (at, cells) in &ca {
            if cb.get(at) != Some(cells) {
                bad += 1;
            }
        }
        bad += cb.keys().filter(|at| !ca.contains_key(*at)).count();
        if bad > 0 {
            out.push((*key, bad));
        }
    }
    out.sort_unstable();
    (out, shared)
}

