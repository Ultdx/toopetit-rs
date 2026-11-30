//! Fire (`physics/fire.ts`, phase 32.6–32.7): an automaton over the bricks in the authority, ported line for line. A set of bricks on
//! fire (nothing else is looked at), a budget in cells and bricks per step (never in milliseconds: the same cells at every run). A brick
//! burns for its fuel's time, its cells going by phases, each chosen by a hash of its place; on each look it may light its neighbours
//! (in any object near it), by the fuel they hold, the wind, the rain; water or rain put it out, in steam. What it burns is written by
//! bricks through [`FireWorld::write_bricks`], as any edit.
//!
//! The set keeps the oracle's `Map` order (insertion; a brick put out and lit again goes last) and its list of entries is made again
//! only when the set changed, as the oracle's is: the bricks are looked at in the same order, so the same cells burn at the same steps
//! (`tp-world/tests/fire_oracle.rs` against `tools/oracle/dump_fire.mjs`).

use glam::{DVec3, IVec3, Vec3};
use rustc_hash::FxHashMap;
use tp_scene::models::gltf::{js_hypot, js_round};
use tp_voxel::{BRICK_CELLS, BrickKey, Palette, SparseVolume};

/// `FIRE_DEFAULTS`: bricks looked at per step, cells read per step, bricks on fire at most; how much the wind drives it, how much rain puts
/// it out (per 0.1 s at the intensity 1), the phases of a brick, its chance to light a neighbour per 0.1 s at full heat and fuel.
#[derive(Debug, Clone, Copy)]
pub struct FireConfig {
    pub bricks: usize,
    pub cells: i64,
    pub most: usize,
    pub wind: f64,
    pub rain: f64,
    pub phases: u32,
    pub spread: f64,
}

impl Default for FireConfig {
    fn default() -> Self {
        Self { bricks: 6, cells: 8000, most: 4096, wind: 1.5, rain: 0.3, phases: 4, spread: 0.25 }
    }
}

/// An object fire reads, as the world gives it (a number of its own: an object of the world, a column of the terrain).
pub type FireRef = u64;

/// What fire reads of the world (`FireWorld` and `FireObject` of the oracle).
pub trait FireWorld {
    /// The objects near `p` (within `r` m of their bounds), in the world's order.
    fn near(&mut self, p: DVec3, r: f64, out: &mut Vec<FireRef>);
    /// Is `o` still the object it was (not removed or replaced)?
    fn alive(&self, o: FireRef) -> bool;
    /// Is `o` unloaded (a column gone)?
    fn unloaded(&self, o: FireRef) -> bool;
    fn dims(&self, o: FireRef) -> IVec3;
    fn to_local(&self, o: FireRef, p: DVec3) -> DVec3;
    fn to_world(&self, o: FireRef, p: DVec3) -> DVec3;
    fn volume(&self, o: FireRef) -> Option<&SparseVolume>;
    /// Its bricks written: each whole (`writeBricks`).
    fn write_bricks(&mut self, o: FireRef, list: Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>);
    fn rain_at(&mut self, x: f64, z: f64, t: f64) -> f64;
    fn wind_at(&mut self, x: f64, z: f64, t: f64) -> [f64; 2];
    fn water_above(&mut self, x: f64, y: f64, z: f64) -> bool;
}

/// A neighbour of a brick on fire that holds fuel (read at its first look).
#[derive(Debug, Clone, Copy)]
struct Next {
    k: usize,
    o: FireRef,
    key: BrickKey,
    ignite: f64,
}

/// A brick on fire.
#[derive(Debug, Clone)]
pub struct Burning {
    pub o: FireRef,
    pub key: BrickKey,
    /// Steps: when it caught, when it was last looked at, its whole time; the phases of it burnt.
    pub lit: u64,
    pub seen: u64,
    pub life: u64,
    pub burnt: u32,
    pub heat: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    next: Option<Vec<Next>>,
    /// Which entry it is (an entry put out and lit again is another).
    serial: u64,
}

/// Flame emitter sent to the GPU `flames` pass.
#[derive(Debug, Clone, Copy)]
pub struct FlameEmitter {
    pub position: Vec3,
    pub heat: f32,
}

/// Cells burnt, bricks lit and put out, steps with fire, for the benches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FireStats {
    pub cells: u64,
    pub lit: u64,
    pub out: u64,
    pub turns: u64,
}

/// The fuel of an entry of the palette (by its matter's `burn`), or none.
#[derive(Debug, Clone, Copy)]
struct Fuel {
    ignite: f64,
    time: f64,
    heat: f64,
    rest: u8,
}

fn hash(a: u32, b: u32, c: u32) -> f64 {
    let mut h = (a ^ 0x9e37_79b9).wrapping_mul(2654435761) ^ b.wrapping_mul(2246822519) ^ c.wrapping_mul(3266489917);
    h = (h ^ (h >> 15)).wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(3266489917);
    ((h ^ (h >> 16)) as f64) / 4_294_967_296.0
}

const AROUND: [[i32; 3]; 14] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 0, 1],
    [0, 0, -1],
    [0, 1, 0],
    [0, -1, 0],
    [1, 1, 0],
    [-1, 1, 0],
    [0, 1, 1],
    [0, 1, -1],
    [1, 0, 1],
    [-1, 0, 1],
    [1, 0, -1],
    [-1, 0, -1],
];

type Writes = Vec<(FireRef, Vec<(BrickKey, Box<[u8; BRICK_CELLS]>)>)>;

/// Brick-level combustion automaton.
pub struct Fire {
    pub config: FireConfig,
    /// The bricks on fire in the oracle's `Map` order: slots in insertion order (an entry removed leaves a hole), by `(object, key)`.
    slots: Vec<Option<Burning>>,
    index: FxHashMap<(FireRef, u32), usize>,
    /// The entries looked at in turn: `(id, serial)`, made again when the set changed.
    list: Vec<((FireRef, u32), u64)>,
    list_revision: u64,
    at: usize,
    clock: u64,
    serial: u64,
    /// Each change (what the worker has published).
    pub revision: u64,
    /// Steam where it was put out since it was last taken: x, y, z.
    pub steam: Vec<f64>,
    pub stats: FireStats,
    cell_order: &'static [f32; BRICK_CELLS],
    fuels: Vec<Option<Fuel>>,
}

/// The order the cells of a brick burn in (`CELL_ORDER`, a `Float32Array`): made once.
fn cell_order() -> &'static [f32; BRICK_CELLS] {
    static ORDER: std::sync::OnceLock<Box<[f32; BRICK_CELLS]>> = std::sync::OnceLock::new();
    ORDER.get_or_init(|| {
        let mut order = Box::new([0.0f32; BRICK_CELLS]);
        for (i, o) in order.iter_mut().enumerate() {
            *o = hash(i as u32, 17, 5) as f32;
        }
        order
    })
}

impl Default for Fire {
    fn default() -> Self {
        Self::new(FireConfig::default())
    }
}

impl Fire {
    pub fn new(config: FireConfig) -> Self {
        Self {
            config,
            slots: Vec::new(),
            index: FxHashMap::default(),
            list: Vec::new(),
            list_revision: u64::MAX,
            at: 0,
            clock: 0,
            serial: 0,
            revision: 0,
            steam: Vec::new(),
            stats: FireStats::default(),
            cell_order: cell_order(),
            fuels: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// The bricks on fire in their order.
    pub fn bricks(&self) -> impl Iterator<Item = &Burning> {
        self.slots.iter().flatten()
    }

    /// The fuels of the palette's entries, made again when it grew.
    fn fuels_of(&mut self, palette: &Palette) {
        if self.fuels.len() == palette.len() {
            return;
        }
        self.fuels = (0..palette.len())
            .map(|m| {
                if m == 0 {
                    return None;
                }
                let b = palette.material(palette.matter_of(m as u8))?.burn.as_ref()?;
                let rest = b.rest.as_deref().and_then(|r| palette.material_index(r).ok()).unwrap_or(0);
                Some(Fuel { ignite: b.ignite, time: b.time, heat: b.heat, rest })
            })
            .collect();
    }

    fn fuel_of(&self, m: u8) -> Option<Fuel> {
        self.fuels.get(m as usize).copied().flatten()
    }

    /// Does brick `key` of o hold fuel? Its best fuel's ignition, or 0.
    fn fuel(&self, world: &dyn FireWorld, o: FireRef, key: BrickKey) -> f64 {
        let Some(v) = world.volume(o) else { return 0.0 };
        if !v.has_brick(key) {
            return 0.0;
        }
        let u = v.uniform_at(key);
        if u != 0 {
            return self.fuel_of(u).map_or(0.0, |f| f.ignite);
        }
        let Some(b) = v.bricks.get(&key) else { return 0.0 };
        let (mut best, mut last) = (0.0f64, -1i32);
        for &m in b.cells.iter() {
            if m as i32 == last {
                continue;
            }
            last = m as i32;
            if let Some(f) = self.fuel_of(m) {
                if f.ignite > best {
                    best = f.ignite;
                }
            }
        }
        best
    }

    fn remove(&mut self, id: (FireRef, u32)) {
        if let Some(i) = self.index.remove(&id) {
            self.slots[i] = None;
        }
        if self.index.is_empty() {
            self.slots.clear();
        } else if self.slots.len() > 64 && self.slots.len() > self.index.len() * 2 {
            // (the holes taken out, the order kept)
            let slots: Vec<Option<Burning>> = std::mem::take(&mut self.slots).into_iter().filter(|s| s.is_some()).collect();
            self.index.clear();
            for (i, s) in slots.iter().enumerate() {
                let b = s.as_ref().unwrap();
                self.index.insert((b.o, b.key.0), i);
            }
            self.slots = slots;
        }
    }

    fn light(&mut self, world: &dyn FireWorld, o: FireRef, key: BrickKey) -> bool {
        let id = (o, key.0);
        if self.index.contains_key(&id) || self.index.len() >= self.config.most {
            return false;
        }
        let Some(v) = world.volume(o) else { return false };
        let u = v.uniform_at(key);
        let (mut time, mut heat) = (0.0f64, 0.0f64);
        if u != 0 {
            if let Some(f) = self.fuel_of(u) {
                time = f.time;
                heat = f.heat;
            }
        } else if let Some(b) = v.bricks.get(&key) {
            let mut last = -1i32;
            for &m in b.cells.iter() {
                if m as i32 == last {
                    continue;
                }
                last = m as i32;
                if let Some(f) = self.fuel_of(m) {
                    time = time.max(f.time);
                    heat = heat.max(f.heat);
                }
            }
        }
        if time <= 0.0 {
            return false;
        }
        let [kx, ky, kz] = key.coords();
        let c = world.to_world(
            o,
            DVec3::new((kx as f64 + 0.5) * 16.0 * 0.01, (ky as f64 + 0.5) * 16.0 * 0.01, (kz as f64 + 0.5) * 16.0 * 0.01),
        );
        self.serial += 1;
        let b = Burning {
            o,
            key,
            lit: self.clock,
            seen: self.clock,
            life: js_round(time * 60.0).max(1.0) as u64,
            burnt: 0,
            heat,
            x: c.x,
            y: c.y,
            z: c.z,
            next: None,
            serial: self.serial,
        };
        self.index.insert(id, self.slots.len());
        self.slots.push(Some(b));
        self.stats.lit += 1;
        self.revision += 1;
        true
    }

    /// What a command lights: the bricks with fuel within `radius` m of a point. Their number.
    pub fn ignite(&mut self, world: &mut dyn FireWorld, palette: &Palette, p: DVec3, radius: f64) -> usize {
        self.fuels_of(palette);
        let mut near = Vec::new();
        world.near(p, radius, &mut near);
        let mut n = 0;
        for o in near {
            let l = world.to_local(o, p).to_array();
            let dims = world.dims(o).to_array();
            let r = radius * 100.0;
            let lo: [i64; 3] = std::array::from_fn(|a| (((l[a] * 100.0 - r) / 16.0).floor() as i64).max(0));
            let hi: [i64; 3] =
                std::array::from_fn(|a| ((dims[a] as f64 / 16.0).ceil() as i64 - 1).min(((l[a] * 100.0 + r) / 16.0).floor() as i64));
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    for x in lo[0]..=hi[0] {
                        let key = BrickKey::new(x as u32, y as u32, z as u32);
                        if self.fuel(world, o, key) > 0.0 && self.light(world, o, key) {
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }

    /// What water does (phase 32.7): the bricks on fire within `radius` m go out, in steam. Their number.
    pub fn douse(&mut self, p: DVec3, radius: f64) -> usize {
        let mut gone = Vec::new();
        for b in self.slots.iter().flatten() {
            if js_hypot(&[b.x - p.x, b.y - p.y, b.z - p.z]) > radius {
                continue;
            }
            gone.push(((b.o, b.key.0), [b.x, b.y, b.z]));
        }
        for (id, at) in &gone {
            self.remove(*id);
            self.steam.extend_from_slice(at);
            self.stats.out += 1;
            self.revision += 1;
        }
        gone.len()
    }

    fn neighbours(&self, world: &mut dyn FireWorld, b: (f64, f64, f64)) -> Vec<Next> {
        let mut near = Vec::new();
        world.near(DVec3::new(b.0, b.1, b.2), 0.3, &mut near);
        let mut out = Vec::new();
        for (k, a) in AROUND.iter().enumerate() {
            let p = DVec3::new(b.0 + a[0] as f64 * 0.16, b.1 + a[1] as f64 * 0.16, b.2 + a[2] as f64 * 0.16);
            for &o in &near {
                let l = world.to_local(o, p);
                let cx = ((l.x * 100.0) / 16.0).floor();
                let cy = ((l.y * 100.0) / 16.0).floor();
                let cz = ((l.z * 100.0) / 16.0).floor();
                let d = world.dims(o);
                if cx < 0.0 || cy < 0.0 || cz < 0.0 || cx * 16.0 >= d.x as f64 || cy * 16.0 >= d.y as f64 || cz * 16.0 >= d.z as f64 {
                    continue;
                }
                let key = BrickKey::new(cx as u32, cy as u32, cz as u32);
                let ignite = self.fuel(world, o, key);
                if ignite > 0.0 {
                    out.push(Next { k, o, key, ignite });
                }
            }
        }
        out
    }

    /// A step of the simulation: the next bricks of the set up to its budgets.
    pub fn step(&mut self, world: &mut dyn FireWorld, palette: &Palette, tick: u64) {
        self.clock = tick;
        if self.index.is_empty() {
            return;
        }
        self.fuels_of(palette);
        let l = self.config;
        let time = tick as f64 / 60.0;
        if self.list_revision != self.revision || self.list.is_empty() {
            self.list = self.slots.iter().flatten().map(|b| ((b.o, b.key.0), b.serial)).collect();
            self.list_revision = self.revision;
        }
        self.stats.turns += 1;
        let mut budget = l.cells;
        // (each object's writes, in the order they came)
        let mut writes: Writes = Vec::new();
        let count = l.bricks.min(self.list.len());
        let mut n = 0;
        while n < count && budget > 0 {
            n += 1;
            self.at = (self.at + 1) % self.list.len();
            let (id, serial) = self.list[self.at];
            // (gone since the list was made; gone from the world)
            let Some(&slot) = self.index.get(&id) else { continue };
            if self.slots[slot].as_ref().map(|b| b.serial) != Some(serial) {
                continue;
            }
            let o = id.0;
            if !world.alive(o) {
                self.remove(id);
                self.revision += 1;
                continue;
            }
            let (bx, by, bz, key, seen, heat, lit, life, burnt, known) = {
                let b = self.slots[slot].as_ref().unwrap();
                (b.x, b.y, b.z, b.key, b.seen, b.heat, b.lit, b.life, b.burnt, b.next.is_some())
            };
            // (what a look stands for: the time since the last one, at most a second; chances per 0.1 s)
            let since = tick as f64 - seen as f64;
            let tenths = (since / 6.0).min(10.0);
            self.slots[slot].as_mut().unwrap().seen = tick;
            let rain = world.rain_at(bx, bz, time);
            // (under water, or rained out)
            if world.water_above(bx, by, bz) || hash(key.0, tick as u32, 3) < rain * l.rain * tenths {
                self.remove(id);
                self.steam.extend_from_slice(&[bx, by, bz]);
                self.stats.out += 1;
                self.revision += 1;
                continue;
            }
            // Its neighbours, by a hash of the turn: the wind drives it along, rain holds it back.
            let w = world.wind_at(bx, bz, time);
            let speed = js_hypot(&[w[0], w[1]]);
            if !known {
                let next = self.neighbours(world, (bx, by, bz));
                self.slots[slot].as_mut().unwrap().next = Some(next);
            }
            let next = self.slots[slot].as_ref().unwrap().next.clone().unwrap();
            for nb in &next {
                let a = AROUND[nb.k];
                if world.unloaded(nb.o) || self.index.contains_key(&(nb.o, nb.key.0)) {
                    continue;
                }
                let mut chance = (1.0 - 0.8 * (rain * 2.0).min(1.0)) * if a[1] > 0 { 1.6 } else if a[1] < 0 { 0.35 } else { 1.0 };
                if speed > 0.0 {
                    let along = l.wind * (a[0] as f64 * w[0] + a[2] as f64 * w[1]);
                    chance *= (1.0 + along / (speed + 1.0) / js_hypot(&[a[0] as f64, a[1] as f64, a[2] as f64])).max(0.15);
                }
                if hash(key.0 ^ (nb.k as u32 * 977), tick as u32, 7) < l.spread * heat * chance * tenths * nb.ignite {
                    self.light(world, nb.o, nb.key);
                }
            }
            // Its cells by phases.
            let age = tick - lit;
            let phase = (l.phases as f64).min(((age as f64 / life as f64) * l.phases as f64).floor()) as u32;
            if phase > burnt {
                let share = phase as f64 / l.phases as f64;
                budget -= BRICK_CELLS as i64;
                let mut out: Option<Box<[u8; BRICK_CELLS]>> = None;
                if let Some(v) = world.volume(o) {
                    let u = v.uniform_at(key);
                    if u == 0 || self.fuel_of(u).is_some() {
                        let src = v.brick_data(key);
                        for i in 0..BRICK_CELLS {
                            if let Some(f) = self.fuel_of(src[i]) {
                                if phase >= l.phases || (self.cell_order[i] as f64) < share {
                                    out.get_or_insert_with(|| src.clone())[i] = f.rest;
                                    self.stats.cells += 1;
                                }
                            }
                        }
                    }
                }
                self.slots[slot].as_mut().unwrap().burnt = phase;
                if let Some(cells) = out {
                    match writes.iter_mut().find(|(r, _)| *r == o) {
                        Some((_, list)) => list.push((key, cells)),
                        None => writes.push((o, vec![(key, cells)])),
                    }
                }
            }
            if age >= life {
                self.remove(id);
                self.revision += 1;
            }
        }
        for (o, list) in writes {
            world.write_bricks(o, list);
        }
    }

    /// For the page: x, y, z, heat of each brick on fire.
    pub fn emitters(&self) -> Vec<FlameEmitter> {
        self.bricks()
            .map(|b| FlameEmitter { position: Vec3::new(b.x as f32, b.y as f32, b.z as f32), heat: b.heat as f32 })
            .collect()
    }

    /// The steam since it was last taken (x, y, z each), taken.
    pub fn take_steam(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.steam)
    }
}
