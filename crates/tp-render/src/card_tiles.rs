//! The tiles of a given relief on the card (`tp_scene::map_tiles`, `terrain_gen.wgsl`: `tilesOf`): those a batch of nodes reads, each in a
//! place of the generator's two buffers, its heights in one, its zones after the scene's in the other. The batch tells each node its tiles.
//!
//! What is sent is the processor's own tile, never one made again. A place is given to another tile when none is free, the one read longest
//! ago first, never one this batch reads: a batch sent before has read its own by then (a write goes after what was submitted).

use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};
use tp_scene::guides::GuideTiles;
use tp_scene::zones::ZoneMaps;
use tp_scene::{HeightGrid, MapTiles, NodeTiles, TILE_WORDS, TileAt, ZONE_BYTES};

use crate::error::RenderError;

/// The places at first: 30 MB. Twice as many when a batch reads more.
const PLACES: usize = 1024;

pub(crate) struct CardTiles {
    map: Arc<HeightGrid>,
    /// The zones the displacement makes of each tile, after the map's own.
    guides: Option<Arc<GuideTiles>>,
    /// How far the rock may be moved (voxels): the heights read past a node.
    reach: i32,
    zones: usize,
    /// Where the scene's own zones end (bytes).
    zones_at: usize,
    /// What each place holds, and the last batch that read it.
    places: Vec<(Option<TileAt>, u64)>,
    of: FxHashMap<TileAt, u32>,
    batch: u64,
    /// Those being made on the background threads (`ready`).
    asked: Arc<Mutex<FxHashSet<TileAt>>>,
    most: usize,
    heights_made: Vec<f32>,
    zones_made: Vec<u8>,
    pub heights_buf: wgpu::Buffer,
    pub zones_buf: wgpu::Buffer,
    /// The tiles sent so far.
    pub sent: usize,
}

impl CardTiles {
    /// For the map `map` (its finest level) and the scene's zones.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, map: Arc<HeightGrid>, reach: i32, scene: &ZoneMaps) -> Option<Self> {
        let tiles = map.tiles.as_ref()?;
        let (scene_zones, guides) = (&scene.bytes[..], scene.guides.clone());
        let zones = tiles.zones() + guides.as_ref().map_or(0, |g| g.zones());
        let zones_at = scene_zones.len().div_ceil(4) * 4;
        let room = device.limits().max_storage_buffer_binding_size.min(device.limits().max_buffer_size) as usize;
        let most = (room / (TILE_WORDS * 4)).min((room - zones_at) / (zones * ZONE_BYTES).max(1));
        let places = tiles.tiles().min(PLACES).min(most);
        let (heights_buf, zones_buf) = Self::buffers(device, places, zones_at + places * zones * ZONE_BYTES);
        let mut made = Self {
            guides,
            reach,
            zones,
            zones_at,
            places: vec![(None, 0); places],
            of: FxHashMap::default(),
            batch: 0,
            asked: Arc::default(),
            most,
            heights_made: Vec::with_capacity(TILE_WORDS),
            zones_made: Vec::with_capacity(zones * ZONE_BYTES),
            heights_buf,
            zones_buf,
            sent: 0,
            map,
        };
        made.send_scene_zones(queue, scene_zones);
        Some(made)
    }

    fn buffers(device: &wgpu::Device, places: usize, zones: usize) -> (wgpu::Buffer, wgpu::Buffer) {
        let make = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | usage, mapped_at_creation: false })
        };
        (
            make("terrain-gen-tiles", places * TILE_WORDS * 4, wgpu::BufferUsages::empty()),
            make("terrain-gen-tiles-zones", zones, wgpu::BufferUsages::COPY_SRC),
        )
    }

    fn send_scene_zones(&mut self, queue: &wgpu::Queue, bytes: &[u8]) {
        if !bytes.is_empty() {
            let mut whole = bytes.to_vec();
            whole.resize(self.zones_at, 0);
            queue.write_buffer(&self.zones_buf, 0, &whole);
        }
    }

    fn map(&self) -> &Arc<MapTiles> {
        self.map.tiles.as_ref().expect("a given relief")
    }

    /// Whether a node's tiles are made; those that are not are asked of the background threads, once each.
    pub fn ready(&self, node: [i32; 4]) -> bool {
        self.ask(self.node_tiles(node))
    }

    /// Whether the finest tiles over voxel columns `lo` to `hi` are made, asked else; those up to `ahead` voxels around are asked too.
    pub fn ready_over(&self, lo: [f64; 2], hi: [f64; 2], ahead: f64) -> bool {
        let over = |by: f64| self.map.tiles_over(1, lo.map(|v| (v - by).floor() as i64), hi.map(|v| (v + by).ceil() as i64)).expect("a given relief");
        let there = self.ask(over(0.0));
        self.ask(over(ahead));
        there
    }

    fn ask(&self, tiles: NodeTiles) -> bool {
        let map = self.map();
        let mut all = true;
        for t in tiles.iter().filter(|&t| !map.ready(t) || self.guides.as_ref().is_some_and(|g| !g.ready(t))) {
            all = false;
            if self.asked.lock().unwrap_or_else(|e| e.into_inner()).insert(t) {
                let (map, guides, asked) = (Arc::clone(map), self.guides.clone(), Arc::clone(&self.asked));
                tp_scene::background::spawn(move || {
                    map.prepare(t);
                    if let Some(g) = guides {
                        g.prepare(t);
                    }
                    // (let go later, it is asked again)
                    asked.lock().unwrap_or_else(|e| e.into_inner()).remove(&t);
                });
            }
        }
        all
    }

    /// The words the card counts its places by: where the tiles' zones begin, how many zones a tile has.
    pub fn zone_words(&self) -> [i32; 2] {
        [self.zones_at as i32, self.zones as i32]
    }

    pub fn node_tiles(&self, [k, x, _, z]: [i32; 4]) -> NodeTiles {
        self.map.node_tiles(k as u32, x, z, self.reach).expect("a given relief")
    }

    /// The tiles those nodes read made now, on every thread: a warm-up's, before its nodes' heights are asked one by one.
    pub fn make(&self, nodes: impl Iterator<Item = [i32; 4]>) {
        let read: FxHashSet<TileAt> = nodes.flat_map(|n| self.node_tiles(n).iter()).collect();
        self.map().prepare_all(read.iter().copied());
        if let Some(g) = &self.guides {
            g.prepare_all(read.into_iter());
        }
    }

    /// The tiles of a batch's nodes put where the card reads them, and told at the end of its words `batch`; where they are told.
    pub fn put(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, nodes: &[[i32; 4]], batch: &mut Vec<u32>) -> Result<u32, RenderError> {
        self.batch += 1;
        self.make(nodes.iter().copied());
        // (one list for the nodes over each other)
        let mut lists: FxHashMap<(i32, i32, i32), usize> = FxHashMap::default();
        let mut of_lists: Vec<NodeTiles> = Vec::new();
        let list_of: Vec<usize> = nodes
            .iter()
            .map(|&n| {
                *lists.entry((n[0], n[1], n[3])).or_insert_with(|| {
                    of_lists.push(self.node_tiles(n));
                    of_lists.len() - 1
                })
            })
            .collect();
        let read: FxHashSet<TileAt> = of_lists.iter().flat_map(|l| l.iter()).collect();
        if read.len() > self.places.len() {
            self.grow(device, queue, read.len())?;
        }
        let mut missing: Vec<TileAt> = Vec::new();
        for t in &read {
            match self.of.get(t) {
                Some(&p) => self.places[p as usize].1 = self.batch,
                None => missing.push(*t),
            }
        }
        if !missing.is_empty() {
            // (the free ones first, then the longest unread)
            let mut free: Vec<u32> = (0..self.places.len() as u32).filter(|&p| self.places[p as usize].1 != self.batch).collect();
            free.sort_unstable_by_key(|&p| (self.places[p as usize].0.is_some(), self.places[p as usize].1, p));
            missing.sort_unstable_by_key(|t| (t.level, t.z, t.x));
            for (t, p) in missing.into_iter().zip(free) {
                self.send(queue, t, p);
            }
        }
        let begin = batch.len();
        batch.resize(begin + nodes.len(), 0);
        let starts: Vec<u32> = of_lists
            .iter()
            .map(|l| {
                let at = batch.len() as u32;
                let [nx, nz] = self.map().nodes_at(l.level);
                batch.extend([l.level, l.at[0] as u32, l.at[1] as u32, l.n[0] as u32, l.n[1] as u32, nx as u32, nz as u32]);
                batch.extend(l.iter().map(|t| self.of[&t]));
                at
            })
            .collect();
        for (k, l) in list_of.into_iter().enumerate() {
            batch[begin + k] = starts[l];
        }
        Ok(begin as u32)
    }

    fn send(&mut self, queue: &wgpu::Queue, t: TileAt, p: u32) {
        let place = &mut self.places[p as usize];
        if let Some(old) = place.0.replace(t) {
            self.of.remove(&old);
        }
        place.1 = self.batch;
        self.of.insert(t, p);
        self.sent += 1;
        self.heights_made.clear();
        self.zones_made.clear();
        self.map.tiles.as_ref().expect("a given relief").words(t, &mut self.heights_made, &mut self.zones_made);
        if let Some(g) = &self.guides {
            g.words(t, &mut self.zones_made);
        }
        queue.write_buffer(&self.heights_buf, p as u64 * (TILE_WORDS * 4) as u64, bytemuck::cast_slice(&self.heights_made));
        if self.zones > 0 {
            queue.write_buffer(&self.zones_buf, (self.zones_at + p as usize * self.zones * ZONE_BYTES) as u64, &self.zones_made);
        }
    }

    /// Room for `n` tiles: other buffers, what they held sent again as it is read.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, n: usize) -> Result<(), RenderError> {
        if n > self.most {
            return Err(RenderError::Config(format!("a batch of nodes reads {n} tiles of the given relief, the card holds {} at most", self.most)));
        }
        let places = n.next_power_of_two().min(self.most);
        let (heights, zones) = Self::buffers(device, places, self.zones_at + places * self.zones * ZONE_BYTES);
        if self.zones_at > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("terrain-gen-tiles-grow") });
            enc.copy_buffer_to_buffer(&self.zones_buf, 0, &zones, 0, self.zones_at as u64);
            queue.submit([enc.finish()]);
        }
        (self.heights_buf, self.zones_buf) = (heights, zones);
        self.places = vec![(None, 0); places];
        self.of.clear();
        Ok(())
    }
}
