//! The server (`server.ts`, `world-host.ts`, `journal.ts`, `replica.ts`): a library pumped over a borrowed world, by a dedicated server
//! (`tools/tp-server`) or by a game hosting its own world (a listen server: Steam P2P's case). Between steps it takes its clients'
//! frames (their commands applied as theirs: `command_player`); after them, every `publish_every` steps, it publishes a state: what
//! changed in the world is read once (the [`Journal`]), each client's replica picks what its interest wants, under its budget.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde_json::Value;
use tp_physics::ObjectId;
use tp_voxel::{BrickKey, SparseVolume};
use tp_world::{Command, CommandOutcome, Mode, VoxelWorld};
use web_time::Instant;

use crate::codec::{PLACE_MOST_M, Reader, Writer, packed};
use crate::poses::{BookPose, Reckoning, SentPose, pose_rate, write_pose};
use crate::protocol::{CROSSING, Header, Hello, NetLimits, PROTOCOL_VERSION, Welcome, client_tag, clean_nickname, kind, server_tag, single, stance_bytes, write_cross};
use crate::transport::{Connection, Listener};
use crate::vehicles::{PartMade, VehicleMade, write_state};
use crate::wire::{ObjRef, WireNames, is_owned, local_name, own_name, read_command, write_mode};
use tp_world::mirror_vehicles::VehicleNet;

/// The suffix of what the server's own player (a listen server's host) or its rules made while the world runs, as its clients see it:
/// the host's character `player` is `player__0` to them, never their own `player`.
pub const HOST_SUFFIX: &str = "__0";

/// How a server runs.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// The scene its world was made from (its id): a client asking for another is refused.
    pub scene: String,
    pub limits: NetLimits,
    /// Whether a client may change the time scale (it slows everyone).
    pub allow_time_scale: bool,
    /// The nickname of the player of a listen server (`None`: a dedicated server, no player of its own).
    pub host: Option<String>,
    /// Lines of what happens (arrivals, departures, refusals) printed.
    pub log: bool,
    /// Where the players start (a point, the heading, degrees): each near it at a clear place (`None`: where the world looked at its start).
    pub spawn: Option<(DVec3, f64)>,
}

/// A player as its server knows it again: its nickname, where it was last (its feet, its heading), what its game kept with it.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Profile {
    pub nickname: String,
    pub at: Option<([f64; 3], f64)>,
    pub kept: Value,
}

/// The key of a listen server's own player among the profiles.
pub const HOST_PROFILE: &str = "host";

impl ServerOptions {
    pub fn new(scene: impl Into<String>) -> Self {
        Self { scene: scene.into(), limits: NetLimits::default(), allow_time_scale: false, host: None, log: true, spawn: None }
    }
}

/// What a server sent and did, for its benches and its logs.
#[derive(Debug, Clone, Default)]
pub struct ServerStats {
    pub states: u64,
    pub frames: u64,
    pub bytes: u64,
    pub commands: u64,
    pub refused: u64,
    /// ms the last publish took (the journal and every client's frame)
    pub publish_ms: f64,
    pub bytes_by_section: FxHashMap<u8, u64>,
}

// ── The journal: what the world published, read once per state for every client.

struct ObjRec {
    handle: u32,
    name: String,
    /// The client makes it itself (a scene's, a scattered one, an actor's part): named, never sent whole while intact.
    shared: bool,
    scatter: bool,
    /// An actor's part: gone with its actor.
    part: bool,
    initial_rev: u64,
    rev: u64,
    /// Its volume's version in the journal: 0 while the client's own is right; bumped at each change from then on.
    ver: u64,
    /// Its bricks' hashes when its versions are followed (a whole one, or a shared one changed).
    hashes: Option<FxHashMap<BrickKey, u64>>,
    dims: [i32; 3],
    /// Whether it has ever moved or been other than static: its poses go to the clients that know it.
    posed: bool,
    /// A regional object: its edited bricks are the whole of what travels (`regional.rs`), never its generated ones.
    regional: bool,
}

impl ObjRec {
    fn whole(&self) -> bool {
        !self.shared || self.ver > 0
    }
}

struct ActorRec {
    handle: u32,
    id: String,
    spec: Value,
}

#[derive(Default)]
struct Journal {
    started: bool,
    next_handle: u32,
    records: FxHashMap<ObjectId, ObjRec>,
    by_handle: FxHashMap<u32, ObjectId>,
    shared_names: FxHashSet<String>,
    /// The scene's actors (their ids, as every client has them).
    initial_actors: FxHashSet<String>,
    craters: Vec<tp_scene::Crater>,
    /// The terrain's edited bricks as they are, by column: (place, runs).
    columns: FxHashMap<(i32, i32), FxHashMap<[i32; 3], Vec<u8>>>,
    /// The step each of those columns last changed at, and the state (`states`) that told it.
    column_at: FxHashMap<(i32, i32), (u64, u64)>,
    /// Whether large pieces are deflated (`NetLimits::compress`), whether the next state sends every brick gathered.
    compress: bool,
    flush: bool,
    /// The terrain's bricks changed since their last send (sent every `bricks_every` states).
    pending: FxHashMap<(i32, i32), FxHashSet<[i32; 3]>>,
    states: u64,
    // (this state's)
    column_deltas: Vec<((i32, i32), Vec<u8>)>,
    object_deltas: FxHashMap<u32, (u64, Vec<u8>)>,
    ended: Vec<u32>,
    poses: FxHashMap<u32, BookPose>,
    actors: Vec<ActorRec>,
    actors_ended: Vec<u32>,
    next_actor: u32,
    actor_states: Vec<(u32, tp_world::mirror::ActorState)>,
    weather_rev: u64,
    time_scale: f64,
    sun_hour: Option<f32>,
    palette_version: u64,
    /// This state's water commands (one reliable piece) and blasts (where, how large, whose).
    water: Vec<u8>,
    blasts: Vec<(DVec3, f64, String)>,
    env_ver: u64,
    env: Vec<u8>,
    /// What every client makes itself and is no more, in the order it went: objects' names, actors' ids (true).
    gone: Vec<(bool, String)>,
    /// The scattered objects released looked at so far (`VoxelWorld::released_scatter`: a loaded save's have no record here).
    released: FxHashSet<String>,
    events_all: Vec<Value>,
    events_sent: Vec<(String, Value)>,
    fire: Vec<f32>,
    /// The dust clouds and steam puffs raised since the last state, as one reliable piece (empty: none).
    effects: Vec<u8>,
    /// The particles in flight (12 numbers a segment) by their numbers; this state's new ones and those gone, as one reliable piece.
    particle_ids: FxHashMap<u64, u32>,
    next_particle: u32,
    particles: Vec<u8>,
    /// The scene's palette's fingerprint, and the palette as one piece once it grew past it (its version).
    scene_print: u64,
    palette: Vec<u8>,
    palette_ver: u64,
    /// The vehicles the scene made (every client makes them), this state's: their number, how one is made (none for the scene's or while
    /// an object of its is unknown yet), their state, where they are; their turning parts' angles at the last state.
    initial_vehicles: FxHashSet<u32>,
    vehicles: Vec<(u32, Option<VehicleMade>, VehicleNet, DVec3)>,
    turns: FxHashMap<u32, Vec<f64>>,
    collected_at: u64,
    /// The soft objects' lattices coded (by handle, where they are).
    softs: Vec<(u32, DVec3, Vec<u8>)>,
    /// The water summed up every second (`ShallowWater::tile_sum`, by lava and tile), its basins' levels (cm), how many times.
    water_sums: FxHashMap<WaterKey, [u16; 2]>,
    basin_levels: Vec<i64>,
    caves: Vec<tp_physics::CaveWater>,
    /// Their section, and how many times it was made again.
    caves_piece: Vec<u8>,
    caves_ver: u64,
    sums_ver: u64,
    summed_at: u64,
    /// The liquid of particles coded, its revision there and at the start, the box it fills.
    fluid: Vec<u8>,
    fluid_rev: u64,
    fluid_first: u64,
    fluid_at: (DVec3, DVec3),
}

/// A tile of the water's layer or of the lava's (true).
type WaterKey = (bool, i32, i32);

fn brick_hash(v: &SparseVolume, k: BrickKey) -> u64 {
    let mut h = FxHasher::default();
    match v.bricks.get(&k) {
        Some(b) => b.cells[..].hash(&mut h),
        None => (v.uniform_at(k), 0x55u8).hash(&mut h),
    }
    h.finish()
}

fn brick_runs(v: &SparseVolume, k: BrickKey) -> Vec<u8> {
    match v.bricks.get(&k) {
        Some(b) => tp_voxel::encode_brick_vec(&b.cells),
        None => {
            let cells = [v.uniform_at(k); tp_voxel::BRICK_CELLS];
            tp_voxel::encode_brick_vec(&cells)
        }
    }
}

fn all_keys(v: &SparseVolume) -> Vec<BrickKey> {
    let mut keys: Vec<BrickKey> = v.bricks.keys().chain(v.uniform.keys()).copied().collect();
    keys.sort_unstable_by_key(|k| k.0);
    keys.dedup();
    keys
}

fn hashes_of(v: &SparseVolume) -> FxHashMap<BrickKey, u64> {
    all_keys(v).into_iter().map(|k| (k, brick_hash(v, k))).collect()
}

fn regional_runs(part: &tp_world::RegionalPart, v: &SparseVolume, k: BrickKey) -> Vec<u8> {
    if part.regional.known.contains(&k) {
        brick_runs(v, k)
    } else if let Some(s) = part.regional.stored.get(&k) {
        s.clone()
    } else {
        tp_voxel::encode_brick_vec(&[0u8; tp_voxel::BRICK_CELLS])
    }
}

fn regional_hash(part: &tp_world::RegionalPart, v: &SparseVolume, k: BrickKey) -> u64 {
    if part.regional.known.contains(&k) {
        return brick_hash(v, k);
    }
    let mut h = FxHasher::default();
    regional_runs(part, v, k).hash(&mut h);
    h.finish()
}

fn write_regional_bricks(w: &mut Writer, part: &tp_world::RegionalPart, v: &SparseVolume, keys: &[BrickKey]) {
    w.varint(keys.len() as u64);
    for &k in keys {
        w.varint(u64::from(k.0));
        w.bytes(&regional_runs(part, v, k));
    }
}

fn write_bricks(w: &mut Writer, v: &SparseVolume, keys: &[BrickKey]) {
    w.varint(keys.len() as u64);
    for &k in keys {
        w.varint(u64::from(k.0));
        w.bytes(&brick_runs(v, k));
    }
}

impl Journal {
    /// A server's name as client `suffix` sees it: its own without its suffix, another player's as it is, the scene's (and a scattered
    /// object's) as it is, what the host or the rules made with the host's suffix.
    fn shown(&self, name: &str, keep: bool, suffix: &str) -> String {
        if is_owned(name) {
            local_name(name, suffix)
        } else if keep {
            name.to_string()
        } else {
            own_name(name, HOST_SUFFIX)
        }
    }

    fn shown_object(&self, rec: &ObjRec, suffix: &str) -> String {
        self.shown(&rec.name, rec.scatter || self.shared_names.contains(&rec.name), suffix)
    }

    fn shown_actor(&self, id: &str, suffix: &str) -> String {
        self.shown(id, self.initial_actors.contains(id), suffix)
    }

    /// What changed in the world since the last state, read once.
    fn collect(&mut self, world: &mut VoxelWorld, bricks_every: u64) {
        if !self.started {
            self.started = true;
            self.next_handle = 1;
            self.next_actor = 1;
            self.time_scale = world.pace.time_scale;
            self.shared_names = world.objects.values().map(|o| o.name.clone()).collect();
            self.initial_actors = world.model_actors.list.iter().map(|a| a.id.clone()).collect();
            self.initial_vehicles = world.vehicle_ids.iter().copied().collect();
            self.scene_print = crate::protocol::palette_print(&world.palette);
            (self.fluid_first, self.fluid_rev) = (world.particle_water.revision, world.particle_water.revision);
            self.collected_at = world.tick;
            world.terrain.net_feed = true;
            world.enable_net_events();
            // (the edits the world had before the server: kept as the columns' own)
            for (&key, col) in &world.terrain.columns {
                let by0 = col.y_min_cm.div_euclid(16);
                for &k in &col.edited_bricks {
                    let [x, y, z] = k.coords();
                    let runs = tp_voxel::encode_brick_vec(&col.volume.brick_data(k));
                    self.columns.entry(key).or_default().insert([x as i32, by0 + y as i32, z as i32], runs);
                }
            }
            for (&key, s) in &world.terrain.stored {
                for b in &s.bricks {
                    self.columns.entry(key).or_default().insert(b.at, b.runs.clone());
                }
            }
        }
        self.column_deltas.clear();
        self.object_deltas.clear();
        self.ended.clear();
        self.poses.clear();
        self.actors_ended.clear();
        self.actor_states.clear();

        // (the craters, in order)
        let field = &world.terrain.crater_field.list;
        if field.len() > self.craters.len() {
            self.craters.extend_from_slice(&field[self.craters.len()..]);
        }

        // (the terrain's edited bricks, by column: their last content sent every `bricks_every` states)
        self.states += 1;
        for b in world.terrain.take_net_edits() {
            let col = self.columns.entry(b.column).or_default();
            if col.get(&b.at).is_some_and(|r| *r == b.runs) {
                continue;
            }
            col.insert(b.at, b.runs);
            self.column_at.insert(b.column, (world.tick, self.states));
            self.pending.entry(b.column).or_default().insert(b.at);
        }
        if (self.states % bricks_every.max(1) == 0 || std::mem::take(&mut self.flush)) && !self.pending.is_empty() {
            let mut keys: Vec<(i32, i32)> = self.pending.keys().copied().collect();
            keys.sort_unstable();
            for key in keys {
                let mut ats: Vec<[i32; 3]> = self.pending[&key].iter().copied().collect();
                ats.sort_unstable_by_key(|a| (a[1], a[2], a[0]));
                let col = &self.columns[&key];
                let mut w = Writer::with_capacity(256);
                write_column(&mut w, key, ats.iter().map(|a| (*a, col[a].as_slice())));
                self.column_deltas.push((key, pack(self.compress, w.take())));
            }
            self.pending.clear();
        }

        // (the objects: born, changed, moved, gone)
        let part_of = &world.model_actors.part_of;
        let mounted: FxHashSet<ObjectId> = world.mounted_objects().collect();
        let mut seen: FxHashSet<ObjectId> = FxHashSet::default();
        for (oid, obj) in &world.objects {
            // (an object of the server's own view alone: its host's tool in hand, shown to the others by the players' states)
            if world.visual_objects.contains(&oid) {
                continue;
            }
            seen.insert(oid);
            let rec = self.records.entry(oid).or_insert_with(|| {
                let h = self.next_handle;
                self.next_handle += 1;
                self.by_handle.insert(h, oid);
                let scatter = obj.scatter.is_some();
                let shared = scatter || part_of.contains_key(&oid) || self.shared_names.contains(&obj.name);
                let d = obj.volume.dims;
                ObjRec {
                    handle: h,
                    name: obj.name.clone(),
                    shared,
                    scatter,
                    part: part_of.contains_key(&oid),
                    initial_rev: obj.revision,
                    rev: obj.revision,
                    ver: 0,
                    hashes: None,
                    dims: [d.x, d.y, d.z],
                    posed: false,
                    regional: obj.regional.is_some(),
                }
            });
            if let Some(part) = obj.regional.as_deref() {
                // (a regional object: its edited bricks followed, when its volume changed)
                if obj.revision != rec.rev || rec.hashes.is_none() {
                    rec.rev = obj.revision;
                    let mut keys: Vec<BrickKey> = part.regional.edited.iter().copied().collect();
                    keys.sort_unstable_by_key(|k| k.0);
                    let new: FxHashMap<BrickKey, u64> = keys.iter().map(|&k| (k, regional_hash(part, &obj.volume, k))).collect();
                    let old = rec.hashes.take().unwrap_or_default();
                    let diff: Vec<BrickKey> = keys.iter().copied().filter(|k| old.get(k) != new.get(k)).collect();
                    if !diff.is_empty() {
                        let from = rec.ver;
                        rec.ver += 1;
                        let mut w = Writer::with_capacity(256);
                        w.section(server_tag::REGIONAL_BRICKS, |w| {
                            w.varint(u64::from(rec.handle));
                            write_regional_bricks(w, part, &obj.volume, &diff);
                        });
                        self.object_deltas.insert(rec.handle, (from, pack(self.compress, w.take())));
                    }
                    rec.hashes = Some(new);
                }
                continue;
            }
            if obj.mode != Mode::Static {
                rec.posed = true;
            }
            let changed_shared = rec.shared
                && rec.ver == 0
                && match obj.scatter {
                    Some(s) => !s.intact(obj),
                    None => obj.revision != rec.initial_rev,
                };
            if changed_shared {
                // (a shared one changed: whole from now on)
                rec.ver = 1;
                rec.rev = obj.revision;
                rec.hashes = Some(hashes_of(&obj.volume));
                let d = obj.volume.dims;
                rec.dims = [d.x, d.y, d.z];
            } else if rec.whole() && rec.hashes.is_none() {
                rec.ver = rec.ver.max(1);
                rec.rev = obj.revision;
                rec.hashes = Some(hashes_of(&obj.volume));
                let d = obj.volume.dims;
                rec.dims = [d.x, d.y, d.z];
            } else if rec.whole() && obj.revision != rec.rev {
                rec.rev = obj.revision;
                let d = obj.volume.dims;
                let dims = [d.x, d.y, d.z];
                let old = rec.hashes.take().unwrap_or_default();
                let new = hashes_of(&obj.volume);
                let from = rec.ver;
                rec.ver += 1;
                if dims == rec.dims {
                    let mut diff: Vec<BrickKey> = new.iter().filter(|(k, h)| old.get(k) != Some(h)).map(|(k, _)| *k).collect();
                    diff.extend(old.keys().filter(|k| !new.contains_key(k)));
                    diff.sort_unstable_by_key(|k| k.0);
                    if !diff.is_empty() {
                        let mut w = Writer::with_capacity(256);
                        w.section(server_tag::OBJECT_BRICKS, |w| {
                            w.varint(u64::from(rec.handle));
                            for c in dims {
                                w.svarint(i64::from(c));
                            }
                            write_bricks(w, &obj.volume, &diff);
                        });
                        self.object_deltas.insert(rec.handle, (from, pack(self.compress, w.take())));
                    } else {
                        rec.ver = from;
                    }
                }
                rec.dims = dims;
                rec.hashes = Some(new);
            }
            // (an animated actor's part: its client poses it from its actor's state; a limp one by its poses)
            let animated = part_of.get(&oid).is_some_and(|&(ai, k)| {
                world.model_actors.list.get(ai).is_some_and(|a| !a.ragdoll && !a.limp.get(k).copied().unwrap_or(false))
            });
            if !animated && !mounted.contains(&oid) && (rec.posed || rec.whole() || part_of.contains_key(&oid)) {
                let (mut position, mut rotation, mut velocity, mut angular, mut sleeping) =
                    (obj.position, obj.rotation, obj.velocity, obj.angular_velocity, false);
                if let Some((p, q, v, a, s)) = obj.body.and_then(|h| world.physics.body_pose(h)) {
                    if obj.mode != Mode::Static {
                        (position, rotation, velocity, angular, sleeping) = (p, q, v, a, s);
                    }
                }
                if obj.mode == Mode::Static {
                    (velocity, angular, sleeping) = (DVec3::ZERO, DVec3::ZERO, true);
                }
                let d = obj.volume.dims;
                let size = f64::from(d.x.max(d.y).max(d.z)) * tp_voxel::VOXEL;
                self.poses.insert(rec.handle, BookPose { position, rotation, velocity, angular, sleeping, mode: mode_u8(obj.mode), size });
            }
        }
        let gone: Vec<ObjectId> = self.records.keys().filter(|k| !seen.contains(k)).copied().collect();
        for oid in gone {
            if let Some(rec) = self.records.remove(&oid) {
                self.by_handle.remove(&rec.handle);
                self.ended.push(rec.handle);
                // (one every client makes itself, unless another took its name: a column's object come again, an actor made again)
                let again = || if rec.scatter { world.scattered_named(&rec.name).is_some() } else { world.objects.values().any(|o| o.name == rec.name) };
                let unloaded = rec.scatter && !world.released_scatter.contains(&rec.name) && rec.ver == 0;
                if rec.shared && !rec.part && !unloaded && !again() {
                    self.gone.push((false, rec.name));
                }
            }
        }

        // (the soft objects' lattices, every other state: 15 a second, their clients go from one to the next)
        if self.states % 2 == 0 || self.softs.is_empty() {
            self.softs.clear();
            for (oid, o) in &world.objects {
                let (Some(s), Some(rec)) = (o.soft.as_ref(), self.records.get(&oid)) else { continue };
                let mut w = Writer::with_capacity(320);
                write_lattice(&mut w, s);
                self.softs.push((rec.handle, o.position, w.take()));
            }
        }

        if world.released_scatter.len() != self.released.len() {
            let fresh: Vec<String> = world.released_scatter.iter().filter(|n| !self.released.contains(*n)).cloned().collect();
            for n in fresh {
                // (one that fell and lies somewhere is sent whole; one that is no more, told gone)
                if world.scattered_named(&n).is_none() && !world.objects.values().any(|o| o.name == n) && !self.gone.iter().any(|g| g.1 == n) {
                    self.gone.push((false, n.clone()));
                }
                self.released.insert(n);
            }
        }

        // (the vehicles: their wheels and parts posed by each client on their chassis)
        let dt = (world.tick.saturating_sub(self.collected_at)) as f64 * tp_world::FIXED_DT;
        self.collected_at = world.tick;
        self.vehicles.clear();
        for (i, (v, &id)) in world.vehicles.iter().zip(&world.vehicle_ids).enumerate() {
            let Some(net) = world.vehicle_net(i, self.turns.entry(id).or_default(), dt) else { continue };
            let Some(o) = world.objects.get(v.id) else { continue };
            let handle = |o: ObjectId| self.records.get(&o).map(|r| r.handle);
            let made = (!self.initial_vehicles.contains(&id)).then(|| {
                let parts: Option<Vec<PartMade>> = v
                    .parts
                    .iter()
                    .map(|p| Some(PartMade { object: handle(p.object)?, wheel: p.wheel, rest: p.rest, spin: p.spin, dims: p.dims }))
                    .collect();
                Some(VehicleMade { id, chassis: handle(v.id)?, spec: v.spec.clone(), parts: parts? })
            });
            self.vehicles.push((id, made.flatten(), net, o.position));
        }
        self.turns.retain(|id, _| world.vehicle_ids.contains(id));

        // (the actors: made, gone, their state)
        let ids: FxHashSet<&str> = world.model_actors.list.iter().map(|a| a.id.as_str()).collect();
        let mut gone_actors = Vec::new();
        let (initial, gone_list) = (&self.initial_actors, &mut self.gone);
        self.actors.retain(|a| {
            let keep = ids.contains(a.id.as_str());
            if !keep {
                gone_actors.push(a.handle);
                if initial.contains(&a.id) {
                    gone_list.push((true, a.id.clone()));
                }
            }
            keep
        });
        self.actors_ended = gone_actors;
        for (i, a) in world.model_actors.list.iter().enumerate() {
            let h = match self.actors.iter().find(|r| r.id == a.id) {
                Some(r) => r.handle,
                None => {
                    let h = self.next_actor;
                    self.next_actor += 1;
                    self.actors.push(ActorRec { handle: h, id: a.id.clone(), spec: a.made.clone() });
                    h
                }
            };
            if let Some(s) = world.actor_state(i) {
                self.actor_states.push((h, s));
            }
        }

        // (the weather's events, the time scale)
        if world.scene_weather.revision != self.weather_rev
            || world.pace.time_scale != self.time_scale
            || world.sun_hour != self.sun_hour
            || world.palette.version() != self.palette_version
            || self.env_ver == 0
        {
            self.palette_version = world.palette.version();
            let print = crate::protocol::palette_print(&world.palette);
            if print != self.scene_print {
                let mut w = Writer::with_capacity(4096);
                w.section(server_tag::PALETTE, |w| w.bytes(&serde_json::to_vec(&world.palette.state()).unwrap_or_default()));
                self.palette = pack(true, w.take());
                self.palette_ver += 1;
            }
            self.weather_rev = world.scene_weather.revision;
            self.time_scale = world.pace.time_scale;
            self.sun_hour = world.sun_hour;
            self.env_ver += 1;
            let mut w = Writer::with_capacity(256);
            w.section(server_tag::ENV, |w| {
                w.text(&serde_json::to_string(&world.scene_weather.events).unwrap_or_else(|_| "[]".into()));
                w.f64(self.time_scale);
                w.bool(self.sun_hour.is_some());
                w.f32(self.sun_hour.unwrap_or(0.0));
                w.u32(print as u32);
                w.u32((print >> 32) as u32);
            });
            self.env = w.take();
        }
        // (the liquid of particles, ten times a second while it moves)
        if world.particle_water.revision != self.fluid_rev && self.states % 3 == 0 {
            self.fluid_rev = world.particle_water.revision;
            let l = &world.particle_water.particles;
            let (lo, hi) = l.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(DVec3::from_array(p.p)), b.max(DVec3::from_array(p.p))));
            self.fluid_at = (lo, hi);
            let mut w = Writer::with_capacity(16 + l.len() * 5);
            w.section(server_tag::FLUID, |w| {
                w.varint(l.len() as u64);
                for a in 0..3 {
                    let mut was = 0i64;
                    for p in l {
                        let mm = (p.p[a] * 1000.0).round() as i64;
                        w.svarint(mm - was);
                        was = mm;
                    }
                }
            });
            self.fluid = pack(true, w.take());
        }
        // (the water summed up, once a second: what its clients compare theirs to)
        if self.sums_ver == 0 || world.tick >= self.summed_at + 60 || world.tick < self.summed_at {
            self.summed_at = world.tick;
            self.sums_ver += 1;
            self.water_sums.clear();
            for (lava, layer) in [(false, &world.water), (true, &world.lava)] {
                let cell = layer.config.cell;
                self.water_sums.extend(layer.tiles.iter().filter(|(_, t)| !t.waiting).map(|(k, t)| ((lava, k.0, k.1), tp_physics::ShallowWater::tile_sum(t, cell))));
            }
            let (o, cell) = (world.water.origin.y, world.water.config.cell);
            self.basin_levels = world.water.basins.iter().map(|b| ((o + b.level * cell) * 100.0).round() as i64).collect();
            // (the caves': when one is new, gone, or a centimetre from where it was told)
            let mut caves = world.cave_waters();
            caves.truncate(CAVES_MOST);
            let same = |a: &tp_physics::CaveWater, b: &tp_physics::CaveWater| a.cell == b.cell && (a.level - b.level).abs() * cell < 0.01;
            if caves.len() != self.caves.len() || !caves.iter().zip(&self.caves).all(|(a, b)| same(a, b)) {
                let mut w = Writer::with_capacity(16 + caves.len() * 24);
                w.section(server_tag::CAVES, |w| write_caves(w, &caves));
                (self.caves, self.caves_piece) = (caves, w.take());
                self.caves_ver += 1;
            }
        }
        let (water, blasts) = world.take_net_more();
        self.water.clear();
        if !water.is_empty() {
            let mut w = Writer::with_capacity(64);
            w.section(server_tag::WATER, |w| {
                let mut body = Writer::with_capacity(64);
                let mut n = 0u64;
                for c in &water {
                    if crate::wire::write_command(&mut body, c, &|_| None) {
                        n += 1;
                    }
                }
                w.varint(n);
                w.raw(&body.buf);
            });
            self.water = w.take();
        }
        self.blasts = blasts;
        let (all, sent) = world.take_net_events();
        self.events_all = all;
        self.events_sent = sent;
        self.fire = world.fire_records();
        let (dust, steam) = world.take_net_effects();
        self.effects.clear();
        if !dust.is_empty() || !steam.is_empty() {
            let mut w = Writer::with_capacity(16 + dust.len() * 40 + steam.len() * 16);
            w.section(server_tag::EFFECTS, |w| {
                w.varint(dust.len() as u64);
                for (e, t) in &dust {
                    for v in [e.position.x, e.position.y, e.position.z, e.radius, e.color[0], e.color[1], e.color[2], e.opacity] {
                        w.f32(v);
                    }
                    w.varint(*t);
                }
                w.varint(steam.len() as u64);
                for (p, t) in &steam {
                    for v in [p.x, p.y, p.z] {
                        w.f32(v);
                    }
                    w.varint(*t);
                }
            });
            self.effects = w.take();
        }
        // (the particles: each segment once, with its number, and its end; never again at each state)
        let segments = world.particle_segments();
        let mut now: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(segments.len() / 12, Default::default());
        let mut fresh: Vec<(u32, &[f32])> = Vec::new();
        for seg in segments.chunks_exact(12) {
            let mut h = FxHasher::default();
            for v in seg {
                v.to_bits().hash(&mut h);
            }
            let key = h.finish();
            if now.contains_key(&key) {
                continue;
            }
            let id = match self.particle_ids.get(&key) {
                Some(&id) => id,
                None => {
                    let id = self.next_particle;
                    self.next_particle = self.next_particle.wrapping_add(1);
                    if fresh.len() < 4096 {
                        fresh.push((id, seg));
                    }
                    id
                }
            };
            now.insert(key, id);
        }
        let gone: Vec<u32> = self.particle_ids.iter().filter(|(k, _)| !now.contains_key(k)).map(|(_, &id)| id).collect();
        self.particle_ids = now;
        self.particles.clear();
        if !fresh.is_empty() || !gone.is_empty() {
            let mut w = Writer::with_capacity(16 + fresh.len() * 52 + gone.len() * 3);
            w.section(server_tag::PARTICLES, |w| {
                w.varint(fresh.len() as u64);
                for (id, seg) in &fresh {
                    w.varint(u64::from(*id));
                    for v in *seg {
                        w.f32(*v);
                    }
                }
                w.varint(gone.len() as u64);
                for id in &gone {
                    w.varint(u64::from(*id));
                }
            });
            self.particles = w.take();
        }
    }
}

/// A large piece deflated when `on` (`NetLimits::compress`).
fn pack(on: bool, piece: Vec<u8>) -> Vec<u8> {
    if on { packed(piece, server_tag::ZIP) } else { piece }
}

fn mode_u8(m: Mode) -> u8 {
    let mut w = Writer::new();
    write_mode(&mut w, m);
    w.buf[0]
}

/// A column's bricks section.
fn write_column<'a>(w: &mut Writer, key: (i32, i32), bricks: impl Iterator<Item = ([i32; 3], &'a [u8])>) {
    let list: Vec<([i32; 3], &[u8])> = bricks.collect();
    w.section(server_tag::BRICKS, |w| {
        w.svarint(i64::from(key.0));
        w.svarint(i64::from(key.1));
        w.varint(list.len() as u64);
        for (at, runs) in list {
            w.u8((at[0] as u8 & 3) | ((at[2] as u8 & 3) << 2));
            w.svarint(i64::from(at[1]));
            w.bytes(runs);
        }
    });
}

// ── A client's replica.

/// The answers to a client's commands that wait for its next state, at most: past them it is told of no more.
const REPLIES_MOST: usize = 1024;

/// The version a client has of an object bound by its name, intact.
const BOUND: u64 = 0;

struct Slot {
    conn: Box<dyn Connection>,
    handle: u32,
    player: String,
    suffix: String,
    nickname: String,
    /// What it is known again by (empty: a guest), what its game keeps with it, when it was last heard.
    identity: String,
    kept: Value,
    heard: Instant,
    /// When its connection came.
    since: Instant,
    /// How much of `Journal::gone` it was told.
    gone_sent: usize,
    joined: bool,
    focus: Vec<DVec3>,
    known: FxHashMap<u32, u64>,
    need: FxHashSet<u32>,
    columns: FxHashSet<(i32, i32)>,
    /// The columns it was sent whole from afar, or left behind, as of the state that last changed them (`column_at`).
    far_columns: FxHashMap<(i32, i32), u64>,
    craters: usize,
    actors: FxHashSet<u32>,
    env_ver: u64,
    players_ver: u64,
    queue: VecDeque<Vec<u8>>,
    queued: usize,
    sent: FxHashMap<u32, SentPose>,
    acc: FxHashMap<u32, f64>,
    tokens: f64,
    at: Option<Instant>,
    number: u16,
    commands: f64,
    replies: Vec<(u64, String)>,
    closing: Option<String>,
    /// Its last command applied: the client's step it was given at, the server's step it was applied before.
    ack: Option<(u64, u64)>,
    /// Its commands waiting for their step (the server's step, the client's, the request, the command), and its last commands' lags
    /// (the server's step when each came less the client's it was given at).
    scheduled: VecDeque<(u64, u64, u64, Vec<u8>)>,
    lags: VecDeque<i64>,
    offset: Option<i64>,
    /// Its public state (the game's), its version; the versions of the others' it was sent.
    public: Value,
    public_ver: u64,
    publics_sent: FxHashMap<u32, u64>,
    /// What it was sent of each actor (its state's key, the state it was sent at).
    actor_sent: FxHashMap<u32, (ActorKey, u64)>,
    /// The version of the palette it has (0: the scene's); the vehicles made while the world runs it was sent, each one's state as sent.
    palette_ver: u64,
    vehicles: FxHashSet<u32>,
    vehicle_sent: FxHashMap<u32, Vec<u8>>,
    /// The models it asked for and was sent.
    models: FxHashSet<String>,
    /// Each soft object's lattice as sent.
    soft_sent: FxHashMap<u32, Vec<u8>>,
    /// The water's springs and flows of before it came sent; its tiles' sums and basins' levels as sent; the tiles it asked for.
    water_ver: u64,
    caves_ver: u64,
    water_sent: FxHashMap<WaterKey, [u16; 2]>,
    basins_sent: Vec<i64>,
    water_asked: Vec<WaterKey>,
    /// The liquid's revision it was sent.
    fluid_sent: u64,
}

/// What of an actor's state is sent again when it changes (its clip's time runs on the client).
#[derive(Debug, Clone, PartialEq)]
struct ActorKey {
    mm: [i64; 3],
    yaw: i32,
    clip: usize,
    speed: i32,
    from: i32,
    fading: bool,
    flags: u8,
    stance: [u8; 3],
    footing: bool,
    aim: Option<[i32; 2]>,
    aim_bones: Option<Vec<String>>,
    limbs: [u64; 2],
}

fn actor_key(a: &tp_world::mirror::ActorState) -> ActorKey {
    let flags = u8::from(a.ragdoll) | (u8::from(a.grounded) << 1) | (u8::from(a.riding.is_some()) << 2) | (u8::from(a.capsule.is_some()) << 3);
    ActorKey {
        mm: [(a.p[0] * 1000.0).round() as i64, (a.p[1] * 1000.0).round() as i64, (a.p[2] * 1000.0).round() as i64],
        yaw: (a.yaw * 10.0).round() as i32,
        clip: a.clip,
        speed: (a.speed * 100.0).round() as i32,
        from: a.from,
        fading: a.fade_left > 0.0,
        flags,
        stance: stance_bytes(&a.stance),
        footing: a.footing,
        aim: a.aim.map(|x| [(x[0] * 10.0).round() as i32, (x[1] * 10.0).round() as i32]),
        aim_bones: a.aim_bones.clone(),
        limbs: a.limbs,
    }
}

impl Slot {
    fn enqueue(&mut self, piece: Vec<u8>) {
        self.queued += piece.len();
        self.queue.push_back(piece);
    }
    /// Its command `request` refused, and why: told with its next state.
    fn refuse(&mut self, request: u64, why: impl Into<String>) {
        if self.replies.len() < REPLIES_MOST {
            self.replies.push((request, why.into()));
        }
    }
}

struct Names<'a> {
    world: &'a VoxelWorld,
    journal: &'a Journal,
    suffix: &'a str,
}

impl WireNames for Names<'_> {
    fn object(&self, r: &ObjRef) -> Option<ObjectId> {
        match r {
            ObjRef::Handle(h) => self.journal.by_handle.get(h).copied().filter(|o| self.world.objects.contains_key(*o)),
            ObjRef::Name(n) => {
                let find = |name: &str| self.world.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id);
                // (its own; the host's, by the host's suffix; else only what every client makes itself: the scene's, a scattered one)
                if let Some(o) = find(&own_name(n, self.suffix)) {
                    return Some(o);
                }
                let host = local_name(n, HOST_SUFFIX);
                if host != *n {
                    return find(&host);
                }
                find(n).filter(|o| {
                    self.journal.shared_names.contains(n.as_str())
                        || self.world.objects.get(*o).is_some_and(|ob| ob.scatter.is_some())
                        || self.journal.records.get(o).is_some_and(|r| r.scatter)
                })
            }
        }
    }
    fn made(&self, name: &str) -> String {
        own_name(name, self.suffix)
    }
    fn named(&self, name: &str) -> String {
        let exists = |n: &str| self.world.model_actors.index_of(n).is_some() || self.world.objects.values().any(|o| o.name == n);
        let own = own_name(name, self.suffix);
        if exists(&own) {
            return own;
        }
        let host = local_name(name, HOST_SUFFIX);
        if host != name {
            return host;
        }
        // (a bare name: the scene's only, never the host's own made while the world runs)
        if self.journal.initial_actors.contains(name) || self.journal.shared_names.contains(name) {
            name.to_string()
        } else {
            own
        }
    }
}

/// A multiplayer server over a world it does not own.
pub struct NetServer {
    pub options: ServerOptions,
    listeners: Vec<Box<dyn Listener>>,
    slots: Vec<Slot>,
    next_player: u32,
    journal: Journal,
    players_ver: u64,
    published_tick: u64,
    host_public: Value,
    host_public_ver: u64,
    /// The players known, by identity; where they start.
    profiles: std::collections::BTreeMap<String, Profile>,
    spawn: Option<(DVec3, f64)>,
    /// The models asked for, as they are sent.
    model_pieces: FxHashMap<String, Vec<u8>>,
    pub stats: ServerStats,
}

impl NetServer {
    pub fn new(options: ServerOptions) -> Self {
        Self {
            options,
            listeners: Vec::new(),
            slots: Vec::new(),
            next_player: 1,
            journal: Journal::default(),
            players_ver: 1,
            published_tick: u64::MAX,
            host_public: Value::Null,
            host_public_ver: 0,
            profiles: Default::default(),
            spawn: None,
            model_pieces: FxHashMap::default(),
            stats: ServerStats::default(),
        }
    }

    /// The reliable bytes still waiting for the clients, all of them together.
    pub fn waiting(&self) -> usize {
        self.slots.iter().filter(|s| s.joined).map(|s| s.queued).sum()
    }

    /// Every client told `why` and its connection closed (a server that stops).
    pub fn stop(&mut self, why: &str) {
        for s in &mut self.slots {
            s.conn.close(why);
        }
    }

    /// Connections taken from `l` from now on (several listeners: QUIC and Steam at once).
    pub fn listen(&mut self, l: Box<dyn Listener>) {
        if self.options.log {
            println!("tp-net: listening on {}", l.local());
        }
        self.listeners.push(l);
    }

    /// The public state of the server's own player (a listen server's host: the game's, its tool in hand…), sent to the clients.
    pub fn set_host_public(&mut self, v: Value) {
        if v != self.host_public {
            self.host_public = v;
            self.host_public_ver += 1;
        }
    }

    /// Player `handle`'s public state (0: the host's).
    pub fn public_of(&self, handle: u32) -> Option<&Value> {
        if handle == 0 {
            return Some(&self.host_public).filter(|v| !v.is_null());
        }
        self.slots.iter().find(|s| s.joined && s.handle == handle).map(|s| &s.public).filter(|v| !v.is_null())
    }

    /// The players connected (their handle, nickname), the host's first (handle 0).
    pub fn players(&self) -> Vec<(u32, String)> {
        let mut out: Vec<(u32, String)> = self.options.host.iter().map(|n| (0, n.clone())).collect();
        out.extend(self.slots.iter().filter(|s| s.joined).map(|s| (s.handle, s.nickname.clone())));
        out
    }

    /// The world as the scene made it taken as what every client makes itself (its objects, its actors, its edits): call it once the
    /// world is made and before anything is added to it (a listen server's own character); else the first [`Self::receive`] does.
    pub fn start(&mut self, world: &mut VoxelWorld) {
        if !self.journal.started {
            self.journal.collect(world, self.options.limits.bricks_every);
            self.spawn = self.options.spawn.or(Some((world.focus, 0.0)));
        }
    }

    /// The players known (their place, what their games keep), those playing as they are now: what a save keeps of them
    /// ([`crate::WorldSaver::save`]). `host`: the server's own player's character.
    pub fn players_saved(&mut self, world: &VoxelWorld, host: Option<&str>) -> Value {
        for i in 0..self.slots.len() {
            if self.slots[i].joined {
                self.remember(i, world);
            }
        }
        if let Some(p) = host.and_then(|id| standing(world, |a| a == id)) {
            let e = self.profiles.entry(HOST_PROFILE.into()).or_default();
            e.at = Some(p);
            if let Some(n) = &self.options.host {
                e.nickname.clone_from(n);
            }
        }
        serde_json::json!({ "next": self.next_player, "profiles": self.profiles })
    }

    /// The players a save kept ([`Self::players_saved`]): known again when they come; none is given a number one of them had.
    pub fn load_players(&mut self, v: &Value) {
        self.next_player = self.next_player.max(v["next"].as_u64().unwrap_or(1) as u32);
        if let Ok(p) = serde_json::from_value(v["profiles"].clone()) {
            self.profiles = p;
        }
    }

    /// The server's own player as a save kept it, what its game keeps with it from now on.
    pub fn host_profile(&self) -> Option<&Profile> {
        self.profiles.get(HOST_PROFILE)
    }
    pub fn keep_host(&mut self, kept: Value) {
        self.profiles.entry(HOST_PROFILE.into()).or_default().kept = kept;
    }

    /// Whether actor `id` is a player's character (`host`: the server's own player's).
    pub fn is_players(&self, id: &str, host: Option<&str>) -> bool {
        host == Some(id) || self.slots.iter().any(|s| s.joined && belongs(id, &s.suffix))
    }

    /// Client `i`'s player kept in the profiles as it is now.
    fn remember(&mut self, i: usize, world: &VoxelWorld) {
        let s = &self.slots[i];
        if s.identity.is_empty() {
            return;
        }
        let p = self.profiles.entry(s.identity.clone()).or_default();
        p.nickname.clone_from(&s.nickname);
        if !s.kept.is_null() {
            p.kept = s.kept.clone();
        }
        if let Some(at) = standing(world, |a| belongs(a, &s.suffix)) {
            p.at = Some(at);
        }
    }

    /// Before the world's steps: the connections that arrived, the frames of the clients (their commands applied to `world` as theirs),
    /// the departures; the clients' points of interest made the world's.
    pub fn receive(&mut self, world: &mut VoxelWorld) {
        if !self.journal.started {
            self.journal.collect(world, self.options.limits.bricks_every);
        }
        for l in &mut self.listeners {
            while let Some(conn) = l.accept() {
                let handle = self.next_player;
                self.next_player += 1;
                let bytes = self.options.limits.bytes_per_client;
                self.slots.push(Slot {
                    conn,
                    handle,
                    player: format!("p{handle}"),
                    suffix: format!("__{handle}"),
                    nickname: String::new(),
                    identity: String::new(),
                    kept: Value::Null,
                    heard: Instant::now(),
                    since: Instant::now(),
                    gone_sent: 0,
                    joined: false,
                    focus: Vec::new(),
                    known: FxHashMap::default(),
                    need: FxHashSet::default(),
                    columns: FxHashSet::default(),
                    far_columns: FxHashMap::default(),
                    craters: 0,
                    actors: FxHashSet::default(),
                    env_ver: 0,
                    players_ver: 0,
                    queue: VecDeque::new(),
                    queued: 0,
                    sent: FxHashMap::default(),
                    acc: FxHashMap::default(),
                    tokens: bytes,
                    at: None,
                    number: 0,
                    commands: self.options.limits.commands_per_second,
                    replies: Vec::new(),
                    closing: None,
                    ack: None,
                    scheduled: VecDeque::new(),
                    lags: VecDeque::new(),
                    offset: None,
                    actor_sent: FxHashMap::default(),
                    palette_ver: 0,
                    vehicles: FxHashSet::default(),
                    vehicle_sent: FxHashMap::default(),
                    models: FxHashSet::default(),
                    soft_sent: FxHashMap::default(),
                    water_ver: 0,
                    caves_ver: 0,
                    water_sent: FxHashMap::default(),
                    basins_sent: Vec::new(),
                    water_asked: Vec::new(),
                    fluid_sent: self.journal.fluid_first,
                    public: Value::Null,
                    public_ver: 0,
                    publics_sent: FxHashMap::default(),
                });
            }
        }
        let mut i = 0;
        while i < self.slots.len() {
            self.read_slot(i, world);
            if self.slots[i].joined {
                self.apply_due(i, world);
            } else if self.slots[i].closing.is_none() && self.slots[i].since.elapsed().as_secs_f64() > self.options.limits.hello_s {
                self.slots[i].closing = Some("no hello".into());
            }
            let s = &self.slots[i];
            if !s.conn.is_open() || s.closing.is_some() {
                if self.slots[i].joined {
                    self.remember(i, world);
                }
                let mut s = self.slots.remove(i);
                if let Some(why) = &s.closing {
                    s.conn.close(why);
                }
                if s.joined {
                    self.leave(&s, world);
                }
                continue;
            }
            i += 1;
        }
        // (the world streams around every player)
        let mut points: Vec<DVec3> = Vec::new();
        if self.options.host.is_some() {
            points.push(world.focus);
        }
        for s in self.slots.iter().filter(|s| s.joined) {
            points.extend(s.focus.iter().take(4));
        }
        world.focus_points = if points.len() > 1 || (points.len() == 1 && self.options.host.is_none()) { points } else { Vec::new() };
        if self.options.host.is_none() {
            if let Some(&p) = world.focus_points.first() {
                world.focus = p;
            }
        }
    }

    fn leave(&mut self, s: &Slot, world: &mut VoxelWorld) {
        if self.options.log {
            println!("tp-net: {} ({}) left", s.nickname, s.conn.remote());
        }
        self.players_ver += 1;
        // (what it held dropped, the vehicle it drove braked, its seats freed, its characters gone)
        world.physics.grabs.remove(&s.player);
        world.release_vehicles(&s.player, |who| belongs(who, &s.suffix));
        let mine: Vec<String> = world
            .model_actors
            .list
            .iter()
            .filter(|a| belongs(&a.id, &s.suffix))
            .map(|a| a.id.clone())
            .collect();
        for id in mine {
            world.apply_command(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": id })));
        }
    }

    fn read_slot(&mut self, i: usize, world: &mut VoxelWorld) {
        let limits = self.options.limits;
        let now = Instant::now();
        let s = &mut self.slots[i];
        if let Some(at) = s.at {
            let dt = now.duration_since(at).as_secs_f64();
            s.commands = (s.commands + dt * limits.commands_per_second).min(limits.commands_per_second);
        }
        let mut frames = 0;
        while let Some(frame) = self.slots[i].conn.recv() {
            frames += 1;
            self.slots[i].heard = now;
            if frame.len() > limits.client_frame_most {
                self.slots[i].closing = Some("frame too big".into());
                return;
            }
            if let Err(e) = self.read_frame(i, &frame, world) {
                self.slots[i].closing = Some(e.to_string());
                return;
            }
            if frames > 64 {
                break;
            }
        }
    }

    fn read_frame(&mut self, i: usize, frame: &[u8], world: &mut VoxelWorld) -> Result<(), crate::codec::FrameError> {
        let mut r = Reader::new(frame);
        let h = Header::read(&mut r)?;
        match h.kind {
            kind::HELLO => self.hello(i, &mut r, world),
            kind::PING => {
                let sent = r.f64()?;
                let tick = world.tick as f64 + world.pace.accumulator / tp_world::FIXED_DT;
                let pong = single(kind::PONG, world.tick, |w| {
                    w.f64(sent);
                    w.f64(tick);
                    w.f64(world.pace.time_scale);
                });
                // (once what it was sent before is on its way)
                let s = &mut self.slots[i];
                if s.conn.buffered() <= self.options.limits.buffered_most {
                    s.conn.send(pong);
                }
                Ok(())
            }
            kind::CLIENT if self.slots[i].joined => {
                while !r.at_end() {
                    let (tag, mut sec) = r.section()?;
                    match tag {
                        client_tag::COMMANDS => self.commands(i, &mut sec, world, u64::from(h.tick))?,
                        client_tag::FOCUS => {
                            let n = sec.count(24)?.min(8);
                            let mut f = Vec::with_capacity(n);
                            for _ in 0..n {
                                let p = sec.dvec3()?;
                                if p.abs().cmple(DVec3::splat(PLACE_MOST_M)).all() {
                                    f.push(p);
                                }
                            }
                            self.slots[i].focus = f;
                        }
                        client_tag::ACTIONS => {
                            let n = sec.count(2)?;
                            for _ in 0..n {
                                let name = sec.text()?;
                                let data = sec.json()?;
                                let tick = sec.varint()?;
                                world.action(&name, data, &self.slots[i].player.clone(), Some(tick));
                            }
                        }
                        client_tag::PUBLIC => {
                            let v = sec.json()?;
                            let s = &mut self.slots[i];
                            if v.to_string().len() <= 4096 && v != s.public {
                                s.public = v;
                                s.public_ver += 1;
                            }
                        }
                        client_tag::KEEP => {
                            let v = sec.json()?;
                            if v.to_string().len() <= 65_536 {
                                self.slots[i].kept = v;
                            }
                        }
                        client_tag::MODELS => {
                            let n = sec.count(1)?.min(8);
                            for _ in 0..n {
                                let id = sec.text()?;
                                let Some((data, ragdoll)) = world.model_of(&id) else { continue };
                                let piece = match self.model_pieces.get(&id) {
                                    Some(p) => p.clone(),
                                    None => {
                                        let mut w = Writer::with_capacity(1 << 20);
                                        w.section(server_tag::MODEL, |w| {
                                            w.text(&id);
                                            w.json(&ragdoll.unwrap_or(Value::Null));
                                            w.bytes(&serde_json::to_vec(&*data).unwrap_or_default());
                                        });
                                        let p = pack(true, w.take());
                                        self.model_pieces.insert(id.clone(), p.clone());
                                        p
                                    }
                                };
                                let s = &mut self.slots[i];
                                // (once each; its palette first, queued at the next state before: here at once)
                                if s.models.insert(id) {
                                    if s.palette_ver != self.journal.palette_ver {
                                        s.palette_ver = self.journal.palette_ver;
                                        s.enqueue(self.journal.palette.clone());
                                    }
                                    s.enqueue(piece);
                                }
                            }
                        }
                        client_tag::WATER_ASK => {
                            let n = sec.count(3)?;
                            for _ in 0..n.min(WATER_ASKED) {
                                let k = (sec.bool()?, sec.svarint()? as i32, sec.svarint()? as i32);
                                let s = &mut self.slots[i];
                                if s.water_asked.len() < WATER_ASKED && !s.water_asked.contains(&k) {
                                    s.water_asked.push(k);
                                }
                            }
                        }
                        client_tag::NEED => {
                            let n = sec.count(1)?;
                            for _ in 0..n {
                                let h = sec.varint()? as u32;
                                let s = &mut self.slots[i];
                                s.known.remove(&h);
                                // (one gone meanwhile is told by its end)
                                if self.journal.by_handle.contains_key(&h) {
                                    s.need.insert(h);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn hello(&mut self, i: usize, r: &mut Reader, world: &mut VoxelWorld) -> Result<(), crate::codec::FrameError> {
        let hello = Hello::read(r)?;
        let refuse = |why: String| single(kind::REFUSED, 0, |w| w.text(&why));
        let s = &self.slots[i];
        let why = if hello.version != PROTOCOL_VERSION {
            Some(format!("protocol {} expected, {} given", PROTOCOL_VERSION, hello.version))
        } else if hello.scene.as_deref().is_some_and(|sc| sc != self.options.scene) {
            Some(format!("this server plays scene '{}'", self.options.scene))
        } else if self.slots.iter().filter(|s| s.joined).count() >= self.options.limits.players_most {
            Some("the world is full".to_string())
        } else if s.joined {
            Some("hello twice".to_string())
        } else {
            None
        };
        if let Some(why) = why {
            if self.options.log {
                println!("tp-net: {} refused: {why}", s.conn.remote());
            }
            let f = refuse(why.clone());
            let s = &mut self.slots[i];
            s.conn.send(f);
            s.closing = Some(why);
            return Ok(());
        }
        let handle = s.handle;
        let nickname = clean_nickname(&hello.nickname, &format!("player {handle}"));
        // (who it is: the transport's word, else its secret, kept as a hash of it; one already playing is another instance of it, a
        // guest then, unless it has not been heard for 3 s: its connection was lost, this is it coming back)
        let who = s.conn.identity().or_else(|| Some(hello.token.clone()).filter(|t| !crate::transport::VOUCHED.iter().any(|v| t.starts_with(v))));
        let mut identity = who.and_then(|w| token_key(&w)).unwrap_or_default();
        if let Some(k) = (0..self.slots.len()).find(|&k| k != i && !identity.is_empty() && self.slots[k].joined && self.slots[k].identity == identity) {
            if self.slots[k].heard.elapsed().as_secs_f64() > 3.0 || !self.slots[k].conn.is_open() {
                self.remember(k, world);
                self.slots[k].closing = Some("connected again from elsewhere".into());
            } else {
                identity.clear();
            }
        }
        let profile = self.profiles.get(&identity).filter(|_| !identity.is_empty()).cloned();
        // (where it starts: where it left, else near the start, at a clear place apart from the others)
        let start = self.spawn;
        let spawn = profile
            .as_ref()
            .and_then(|p| p.at)
            .and_then(|(p, yaw)| Some((world.spawn_place(DVec3::from_array(p), 0.8, 4.0)?, yaw)))
            .or_else(|| start.and_then(|(p, yaw)| Some((world.spawn_place(p, 1.5, 24.0)?, yaw))))
            .map(|(p, yaw)| (p.to_array(), yaw));
        self.slots[i].identity = identity;
        let s = &self.slots[i];
        let welcome = Welcome {
            spawn,
            returning: profile.is_some(),
            kept: profile.map(|p| p.kept).unwrap_or_default(),
            handle,
            player: s.player.clone(),
            nickname: nickname.clone(),
            scene: self.options.scene.clone(),
            seed: world.seed,
            tick: world.tick,
            publish_every: self.options.limits.publish_every,
            models: tp_world::ACTOR_TOOL_MODELS.iter().filter(|(m, ..)| world.knows_model(m)).map(|(m, ..)| m.to_string()).collect(),
        };
        let f = single(kind::WELCOME, world.tick, |w| welcome.write(w));
        let s = &mut self.slots[i];
        s.conn.send(f);
        s.nickname = nickname;
        if let Some((p, _)) = spawn {
            s.focus = vec![DVec3::from_array(p)];
        }
        s.joined = true;
        self.players_ver += 1;
        if self.options.log {
            println!("tp-net: {} ({}) joined as player {handle}", s.nickname, s.conn.remote());
        }
        Ok(())
    }

    fn commands(&mut self, i: usize, r: &mut Reader, world: &mut VoxelWorld, _tick: u64) -> Result<(), crate::codec::FrameError> {
        let n = r.count(2)?;
        for _ in 0..n {
            let request = r.varint()?;
            let given = r.varint()?.min(1 << 60);
            let bytes = r.bytes()?.to_vec();
            let s = &mut self.slots[i];
            if s.commands < 1.0 {
                s.refuse(request, "too many commands");
                self.stats.refused += 1;
                continue;
            }
            s.commands -= 1.0;
            // (each command at the server's step the client meant it for: its own step plus the least lag of its last commands, two
            // steps of room; never before one already waiting, never later than it came. Read then: the objects it names are the
            // world's at that step, a construction made by the command before it among them)
            let lag = world.tick as i64 - given as i64;
            s.lags.push_back(lag);
            if s.lags.len() > 120 {
                s.lags.pop_front();
            }
            // (the lag kept while the last ones' least stays within 3 steps of it: the commands keep the spacing the client gave
            // them; set again when it strays farther, or when a command would come too late for it)
            let least = s.lags.iter().copied().min().unwrap_or(lag);
            let offset = match s.offset {
                Some(o) if (least - o).abs() <= 3 && lag <= o + 2 => o,
                _ => least.max(lag - 2),
            };
            s.offset = Some(offset);
            let at = (given as i64 + offset + 2).max(world.tick as i64) as u64;
            let at = s.scheduled.back().map_or(at, |b| at.max(b.0));
            s.scheduled.push_back((at, given, request, bytes));
        }
        self.apply_due(i, world);
        Ok(())
    }

    /// Client `i`'s commands due by the world's step now, read and applied as its (`command_player`), in their order. A command it
    /// cannot read closes it.
    fn apply_due(&mut self, i: usize, world: &mut VoxelWorld) {
        while self.slots[i].scheduled.front().is_some_and(|c| c.0 <= world.tick) {
            let (_, given, request, bytes) = self.slots[i].scheduled.pop_front().unwrap();
            let suffix = self.slots[i].suffix.clone();
            let cmd = {
                let names = Names { world, journal: &self.journal, suffix: &suffix };
                let mut r = Reader::new(&bytes);
                read_command(&mut r, &names).map(|c| (c, r.out_of_range))
            };
            let s = &mut self.slots[i];
            if s.ack.is_none_or(|(c, _)| given >= c) {
                s.ack = Some((given, world.tick));
            }
            let cmd = match cmd {
                Ok((Some(_), true)) => {
                    s.refuse(request, "a number out of its range");
                    self.stats.refused += 1;
                    continue;
                }
                Ok((Some(c), false)) => c,
                Ok((None, _)) => {
                    s.refuse(request, "an object the server does not know");
                    self.stats.refused += 1;
                    continue;
                }
                Err(e) => {
                    s.closing = Some(e.to_string());
                    s.scheduled.clear();
                    return;
                }
            };
            if matches!(cmd, Command::SetTimeScale { .. }) && !self.options.allow_time_scale {
                s.refuse(request, "the time scale is the server's");
                self.stats.refused += 1;
                continue;
            }
            // (refused too when it is no number)
            if let Some(m) = cmd.span_m().filter(|m| m.partial_cmp(&self.options.limits.edit_most_m).is_none_or(|o| o.is_gt())) {
                s.refuse(request, format!("too large ({m:.1} m, {} at most)", self.options.limits.edit_most_m));
                self.stats.refused += 1;
                continue;
            }
            if let Err(why) = may(&cmd, &suffix, &self.journal) {
                s.refuse(request, why);
                self.stats.refused += 1;
                continue;
            }
            world.command_player = s.player.clone();
            let out = world.apply_command(cmd);
            world.command_player.clear();
            self.stats.commands += 1;
            if let CommandOutcome::Refused(why) = out {
                self.slots[i].refuse(request, why);
                self.stats.refused += 1;
            }
        }
    }

    /// A state published now, every brick gathered sent with it (a server about to stop, a bench's end).
    pub fn publish_now(&mut self, world: &mut VoxelWorld) {
        self.journal.flush = true;
        self.published_tick = u64::MAX;
        self.publish(world);
    }

    /// Before each of the world's steps: the clients' commands due at it applied (each at the step its client meant it for).
    pub fn before_step(&mut self, world: &mut VoxelWorld) {
        for i in 0..self.slots.len() {
            if self.slots[i].joined && self.slots[i].closing.is_none() {
                self.apply_due(i, world);
            }
        }
    }

    /// After the world's steps: a state published when one is due (every `publish_every` steps).
    pub fn publish(&mut self, world: &mut VoxelWorld) {
        // (a dedicated server plays no game of its own: the rules' events kept for one would pile up)
        if self.options.host.is_none() {
            world.take_events();
            world.take_sent();
        }
        let every = self.options.limits.publish_every.max(1);
        if world.tick == self.published_tick || (world.tick % every != 0 && self.published_tick != u64::MAX) {
            return;
        }
        self.published_tick = world.tick;
        let t0 = Instant::now();
        self.journal.compress = self.options.limits.compress;
        self.journal.collect(world, self.options.limits.bricks_every);
        self.stats.states += 1;
        let players: Vec<(u32, String)> = self.players();
        // (every player's public state and its version: the host's first)
        let mut publics: Vec<(u32, u64, Value)> = Vec::new();
        if self.options.host.is_some() && self.host_public_ver > 0 {
            publics.push((0, self.host_public_ver, self.host_public.clone()));
        }
        publics.extend(self.slots.iter().filter(|s| s.joined && s.public_ver > 0).map(|s| (s.handle, s.public_ver, s.public.clone())));
        for i in 0..self.slots.len() {
            if !self.slots[i].joined || self.slots[i].closing.is_some() {
                continue;
            }
            {
                let s = &mut self.slots[i];
                let changed: Vec<&(u32, u64, Value)> =
                    publics.iter().filter(|(h, v, _)| *h != s.handle && s.publics_sent.get(h) != Some(v)).collect();
                if !changed.is_empty() {
                    let mut w = Writer::with_capacity(128);
                    w.section(server_tag::PLAYER_STATES, |w| {
                        w.varint(changed.len() as u64);
                        for (h, _, v) in &changed {
                            w.varint(u64::from(*h));
                            w.json(v);
                        }
                    });
                    for (h, v, _) in &changed {
                        s.publics_sent.insert(*h, *v);
                    }
                    s.enqueue(w.take());
                }
            }
            self.replicate(i, world, &players);
            self.frame(i, world.tick);
        }
        self.stats.publish_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    /// Both: between frames, [`Self::receive`] before the steps, [`Self::publish`] after.
    pub fn connected(&self) -> usize {
        self.slots.iter().filter(|s| s.joined).count()
    }

    /// What client `i` is sent of this state: the reliable pieces queued (in their order: craters, the environment, the players, the
    /// actors, the objects, the terrain's bricks, the events).
    fn replicate(&mut self, i: usize, world: &VoxelWorld, players: &[(u32, String)]) {
        let j = &self.journal;
        let limits = self.options.limits;
        let s = &mut self.slots[i];
        let suffix = s.suffix.clone();
        let points: Vec<DVec3> = if s.focus.is_empty() { vec![world.focus] } else { s.focus.clone() };
        let near = |p: DVec3| points.iter().any(|f| f.distance_squared(p) <= limits.interest_m * limits.interest_m);
        // (a large one shows from farther: a tree, a building, a ship)
        let sees = |p: DVec3, dims: [i32; 3]| {
            let size = f64::from(dims[0].max(dims[1]).max(dims[2])) * tp_voxel::VOXEL;
            let far = (size * limits.seen_per_m).clamp(limits.interest_m, limits.seen_m.max(limits.interest_m));
            points.iter().any(|f| f.distance_squared(p) <= far * far)
        };

        if s.craters < j.craters.len() {
            let mut w = Writer::with_capacity(64);
            w.section(server_tag::CRATERS, |w| {
                w.varint((j.craters.len() - s.craters) as u64);
                for c in &j.craters[s.craters..] {
                    let a = c.as_slice();
                    w.u8(a.len() as u8);
                    for v in a {
                        w.f64(*v);
                    }
                }
            });
            s.craters = j.craters.len();
            s.enqueue(w.take());
        }
        if s.palette_ver != j.palette_ver {
            s.palette_ver = j.palette_ver;
            s.enqueue(j.palette.clone());
        }
        if s.env_ver != j.env_ver {
            s.env_ver = j.env_ver;
            s.enqueue(j.env.clone());
        }
        if s.players_ver != self.players_ver {
            s.players_ver = self.players_ver;
            let mut w = Writer::with_capacity(64);
            w.section(server_tag::PLAYERS, |w| {
                w.varint(players.len() as u64);
                for (h, n) in players {
                    w.varint(u64::from(*h));
                    w.text(n);
                }
            });
            s.enqueue(w.take());
        }
        if s.gone_sent < j.gone.len() {
            let mut w = Writer::with_capacity(64);
            w.section(server_tag::GONE, |w| {
                w.varint((j.gone.len() - s.gone_sent) as u64);
                for (actor, name) in &j.gone[s.gone_sent..] {
                    w.bool(*actor);
                    w.text(name);
                }
            });
            s.gone_sent = j.gone.len();
            s.enqueue(pack(limits.compress, w.take()));
        }
        for h in &j.actors_ended {
            if s.actors.remove(h) {
                let mut w = Writer::with_capacity(8);
                w.section(server_tag::ACTOR_REMOVE, |w| w.varint(u64::from(*h)));
                s.enqueue(w.take());
            }
        }
        for a in &j.actors {
            if s.actors.contains(&a.handle) {
                continue;
            }
            s.actors.insert(a.handle);
            let id = j.shown_actor(&a.id, &suffix);
            let mut spec = a.spec.clone();
            if !spec.is_object() {
                continue;
            }
            spec["type"] = Value::String("actor-spawn/v1".into());
            spec["id"] = Value::String(id.clone());
            let mut w = Writer::with_capacity(256);
            w.section(server_tag::ACTOR_SPAWN, |w| {
                w.varint(u64::from(a.handle));
                w.text(&id);
                w.json(&spec);
            });
            s.enqueue(w.take());
        }

        // (objects gone, then those the client lacks or whose bricks changed)
        let ended: Vec<u32> = j.ended.iter().copied().filter(|h| s.known.remove(h).is_some()).collect();
        for h in &j.ended {
            s.need.remove(h);
        }
        for h in &ended {
            s.sent.remove(h);
            s.acc.remove(h);
            s.soft_sent.remove(h);
        }
        if !ended.is_empty() {
            let mut w = Writer::with_capacity(16);
            w.section(server_tag::END, |w| {
                w.varint(ended.len() as u64);
                for h in &ended {
                    w.varint(u64::from(*h));
                }
            });
            s.enqueue(w.take());
        }
        let mut names: Vec<(u32, String, u8, DVec3, DQuat)> = Vec::new();
        let mut records: Vec<(&ObjectId, &ObjRec)> = j.records.iter().collect();
        records.sort_unstable_by_key(|(_, r)| r.handle);
        for (&oid, rec) in records {
            let Some(obj) = world.objects.get(oid) else { continue };
            let known = s.known.get(&rec.handle).copied();
            let needed = s.need.remove(&rec.handle);
            if rec.regional {
                // (a regional object: whole once it has edits and comes near, then its changes)
                match known {
                    None if (rec.ver > 0 && sees(obj.position, obj.volume.dims.to_array())) || needed => {
                        s.enqueue(pack(limits.compress, regional_whole(rec, obj, &j.shown_object(rec, &suffix))));
                        s.known.insert(rec.handle, rec.ver);
                    }
                    Some(v) if v != rec.ver => {
                        match j.object_deltas.get(&rec.handle) {
                            Some((from, piece)) if *from == v => s.enqueue(piece.clone()),
                            _ => s.enqueue(pack(limits.compress, regional_whole(rec, obj, &j.shown_object(rec, &suffix)))),
                        }
                        s.known.insert(rec.handle, rec.ver);
                    }
                    _ => {}
                }
                continue;
            }
            match known {
                None => {
                    if !needed && !(rec.whole() || rec.posed) {
                        continue;
                    }
                    if !needed && !(near(obj.position) || (rec.whole() && sees(obj.position, rec.dims))) {
                        continue;
                    }
                    if rec.whole() || needed {
                        s.enqueue(pack(limits.compress, object_whole(rec, obj, &j.shown_object(rec, &suffix))));
                        s.known.insert(rec.handle, rec.ver);
                    } else {
                        names.push((rec.handle, j.shown_object(rec, &suffix), mode_u8(obj.mode), obj.position, obj.rotation));
                        s.known.insert(rec.handle, BOUND);
                    }
                }
                Some(v) if v != rec.ver => {
                    match j.object_deltas.get(&rec.handle) {
                        Some((from, piece)) if *from == v => s.enqueue(piece.clone()),
                        _ => s.enqueue(pack(limits.compress, object_whole(rec, obj, &j.shown_object(rec, &suffix)))),
                    }
                    s.known.insert(rec.handle, rec.ver);
                }
                _ => {}
            }
        }
        if !names.is_empty() {
            let mut w = Writer::with_capacity(64 * names.len());
            w.section(server_tag::NAMES, |w| {
                w.varint(names.len() as u64);
                for (h, n, m, p, q) in &names {
                    w.varint(u64::from(*h));
                    w.text(n);
                    w.u8(*m);
                    w.dvec3(*p);
                    w.dquat(*q);
                }
            });
            s.enqueue(w.take());
        }

        // (the vehicles made while the world runs, once their objects are known there)
        for (id, made, ..) in &j.vehicles {
            let Some(made) = made.as_ref().filter(|_| !s.vehicles.contains(id)) else { continue };
            if s.known.contains_key(&made.chassis) && made.parts.iter().all(|p| s.known.contains_key(&p.object)) {
                let mut w = Writer::with_capacity(1024);
                w.section(server_tag::VEHICLE, |w| made.write(w));
                s.enqueue(pack(limits.compress, w.take()));
                s.vehicles.insert(*id);
            }
        }
        if !s.vehicles.is_empty() {
            s.vehicles.retain(|id| j.vehicles.iter().any(|v| v.0 == *id));
        }

        // (the terrain's bricks: a column it lacks whole when it comes near, the changes of those it has)
        let origin = world.terrain.origin;
        let col_center = |k: (i32, i32)| {
            let m = tp_world::terrain_stream::COL_SIZE_M;
            DVec3::new(origin.x + (f64::from(k.0) + 0.5) * m, points[0].y, origin.z + (f64::from(k.1) + 0.5) * m)
        };
        for (key, piece) in &j.column_deltas {
            if s.columns.contains(key) {
                s.enqueue(piece.clone());
            }
        }
        let mut fresh: Vec<(i32, i32)> = j
            .columns
            .keys()
            .filter(|k| !s.columns.contains(k))
            .filter(|k| {
                let c = col_center(**k);
                points.iter().any(|f| {
                    let d = DVec3::new(f.x - c.x, 0.0, f.z - c.z);
                    d.length_squared() <= limits.interest_m * limits.interest_m
                })
            })
            .copied()
            .collect();
        // (those it left behind: their changes no more sent one by one, told whole once they are quiet; those farther that show from there:
        // a crater, a wall, by how much of them is edited, eight a look at most, twice a second)
        if j.states % 15 == 0 {
            let away = |k: &(i32, i32)| {
                let c = col_center(*k);
                points.iter().map(|f| (f.x - c.x).hypot(f.z - c.z)).fold(f64::INFINITY, f64::min)
            };
            let left: Vec<(i32, i32)> = s.columns.iter().filter(|k| away(k) > limits.interest_m + 48.0).copied().collect();
            for k in left {
                s.columns.remove(&k);
                let as_of = if j.pending.contains_key(&k) { u64::MAX } else { j.column_at.get(&k).map_or(0, |a| a.1) };
                s.far_columns.insert(k, as_of);
            }
            let mut far: Vec<(f64, (i32, i32))> = j
                .columns
                .iter()
                .filter(|(k, _)| !s.columns.contains(*k) && !fresh.contains(*k))
                .filter(|(k, _)| {
                    let (at, state) = j.column_at.get(*k).copied().unwrap_or((0, 0));
                    s.far_columns.get(*k) != Some(&state) && world.tick >= at + 300
                })
                .filter_map(|(k, bricks)| {
                    let d = away(k);
                    (d <= ((bricks.len() as f64).sqrt() * 60.0).min(limits.seen_m)).then_some((d, *k))
                })
                .collect();
            far.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (_, key) in far.into_iter().take(8) {
                let mut w = Writer::with_capacity(512);
                let mut list: Vec<(&[i32; 3], &Vec<u8>)> = j.columns[&key].iter().collect();
                list.sort_unstable_by_key(|(a, _)| (a[1], a[2], a[0]));
                write_column(&mut w, key, list.into_iter().map(|(a, r)| (*a, r.as_slice())));
                s.enqueue(pack(limits.compress, w.take()));
                s.far_columns.insert(key, j.column_at.get(&key).map_or(0, |a| a.1));
            }
        }
        fresh.sort_unstable_by(|a, b| {
            let (ca, cb) = (col_center(*a), col_center(*b));
            ca.distance_squared(points[0]).total_cmp(&cb.distance_squared(points[0]))
        });
        for key in fresh {
            s.columns.insert(key);
            // (near again and nothing changed since it was told: it keeps the edits of the columns it unloads)
            if s.far_columns.remove(&key).is_some_and(|had| had == j.column_at.get(&key).map_or(0, |a| a.1)) {
                continue;
            }
            let mut w = Writer::with_capacity(512);
            let bricks = &j.columns[&key];
            let mut list: Vec<(&[i32; 3], &Vec<u8>)> = bricks.iter().collect();
            list.sort_unstable_by_key(|(a, _)| (a[1], a[2], a[0]));
            write_column(&mut w, key, list.into_iter().map(|(a, r)| (*a, r.as_slice())));
            s.enqueue(pack(limits.compress, w.take()));
        }

        // (the rules' events: to all, and those sent to this player)
        let mine: Vec<&Value> = j.events_sent.iter().filter(|(p, _)| *p == s.player).map(|(_, e)| e).collect();
        if !j.events_all.is_empty() || !mine.is_empty() {
            let mut w = Writer::with_capacity(128);
            w.section(server_tag::EVENTS, |w| {
                w.varint((j.events_all.len() + mine.len()) as u64);
                for e in j.events_all.iter().chain(mine) {
                    w.json(e);
                }
            });
            s.enqueue(w.take());
        }
        if !j.particles.is_empty() {
            s.enqueue(j.particles.clone());
        }
        if !j.effects.is_empty() {
            s.enqueue(j.effects.clone());
        }
        if s.water_ver == 0 {
            // (the springs and flows set before it came; what was poured is in the tiles, below)
            let mut body = Writer::with_capacity(64);
            let mut n = 0u64;
            for c in world.water_log() {
                n += u64::from(crate::wire::write_command(&mut body, c, &|_| None));
            }
            if n > 0 {
                let mut w = Writer::with_capacity(16 + body.len());
                w.section(server_tag::WATER, |w| {
                    w.varint(n);
                    w.raw(&body.buf);
                });
                s.enqueue(w.take());
            }
        } else if !j.water.is_empty() {
            s.enqueue(j.water.clone());
        }
        if s.water_ver != j.sums_ver {
            s.water_ver = j.sums_ver;
            let (o, cells) = (world.water.origin, [world.water.config.cell, world.lava.config.cell]);
            let mut changed: Vec<(WaterKey, [u16; 2])> = j
                .water_sums
                .iter()
                .filter(|(k, v)| s.water_sent.get(*k) != Some(*v))
                .filter(|((lava, tx, tz), _)| {
                    let side = cells[usize::from(*lava)] * 16.0;
                    let (x, z) = (o.x + (f64::from(*tx) + 0.5) * side, o.z + (f64::from(*tz) + 0.5) * side);
                    points.iter().any(|f| (f.x - x).powi(2) + (f.z - z).powi(2) <= WATER_M * WATER_M)
                })
                .map(|(k, v)| (*k, *v))
                .collect();
            if !changed.is_empty() || s.basins_sent != j.basin_levels {
                changed.sort_unstable();
                let mut w = Writer::with_capacity(16 + changed.len() * 6);
                w.section(server_tag::WATER_SUMS, |w| {
                    w.varint(changed.len() as u64);
                    for ((lava, tx, tz), v) in &changed {
                        w.bool(*lava);
                        w.svarint(i64::from(*tx));
                        w.svarint(i64::from(*tz));
                        w.varint(u64::from(v[0]));
                        w.varint(u64::from(v[1]));
                    }
                    w.varint(j.basin_levels.len() as u64);
                    for l in &j.basin_levels {
                        w.svarint(*l);
                    }
                });
                s.water_sent.extend(changed);
                s.basins_sent.clone_from(&j.basin_levels);
                s.enqueue(pack(limits.compress, w.take()));
            }
        }
        if s.caves_ver != j.caves_ver {
            s.caves_ver = j.caves_ver;
            s.enqueue(j.caves_piece.clone());
        }
        if !s.water_asked.is_empty() {
            for lava in [false, true] {
                let layer = if lava { &world.lava } else { &world.water };
                let tiles: Vec<&tp_physics::WaterTile> =
                    s.water_asked.iter().filter(|k| k.0 == lava).filter_map(|k| layer.tiles.get(&(k.1, k.2))).map(|t| &**t).collect();
                if !tiles.is_empty() {
                    let mut w = Writer::with_capacity(tiles.len() * 300);
                    w.section(server_tag::WATER_TILES, |w| write_water_tiles(w, lava, &tiles, layer.config.cell));
                    s.enqueue(pack(limits.compress, w.take()));
                }
            }
            s.water_asked.clear();
        }
        let blasts: Vec<&(DVec3, f64, String)> = j.blasts.iter().filter(|(_, _, whose)| *whose != s.player).collect();
        if !blasts.is_empty() {
            let mut w = Writer::with_capacity(32 * blasts.len());
            w.section(server_tag::BLASTS, |w| {
                w.varint(blasts.len() as u64);
                for (p, r, _) in blasts {
                    w.dvec3(*p);
                    w.f64(*r);
                }
            });
            s.enqueue(w.take());
        }
        if !s.replies.is_empty() {
            let mut w = Writer::with_capacity(64);
            let replies = std::mem::take(&mut s.replies);
            w.section(server_tag::REPLIES, |w| {
                w.varint(replies.len() as u64);
                for (req, why) in &replies {
                    w.varint(*req);
                    w.text(why);
                }
            });
            s.enqueue(w.take());
        }
        if s.queued > limits.queue_most {
            s.closing = Some("too slow: its queue is full".into());
        }
    }

    /// Client `i`'s frame of this state: its latest values (the poses chosen for it, the actors, the fire), then its reliable pieces
    /// under its budget (a frame goes with the latest values even when the budget is spent; the debt is a second's budget at most).
    fn frame(&mut self, i: usize, tick: u64) {
        let limits = self.options.limits;
        let j = &self.journal;
        let s = &mut self.slots[i];
        let now = Instant::now();
        if let Some(at) = s.at {
            s.tokens = (s.tokens + now.duration_since(at).as_secs_f64() * limits.bytes_per_client).min(limits.bytes_per_client);
        }
        s.at = Some(now);
        if s.conn.buffered() > limits.buffered_most {
            return;
        }
        let mut w = Writer::with_capacity(4096);
        Header { kind: kind::STATE, flags: 0, number: s.number, tick: tick as u32 }.write(&mut w);
        s.number = s.number.wrapping_add(1);

        // (its last command applied: what its foresight is corrected by)
        if let Some((a, at)) = s.ack {
            w.section(server_tag::ACK, |w| {
                w.varint(a);
                w.varint(at);
            });
        }
        // (the poses: the never-sent first, then by priority; a body the client guesses well skipped)
        let points: Vec<DVec3> = s.focus.clone();
        let reckon = Reckoning { steps: limits.reckon_steps, mm: limits.reckon_mm, angle: limits.reckon_angle };
        let mut first: Vec<u32> = Vec::new();
        let mut due: Vec<(f64, u32)> = Vec::new();
        for (&h, b) in &j.poses {
            if !s.known.contains_key(&h) {
                continue;
            }
            match s.sent.get(&h) {
                None => first.push(h),
                Some(last) => {
                    if last.same(b, DVec3::ZERO) {
                        continue;
                    }
                    if last.reckoned(b, DVec3::ZERO, tick, &reckon) {
                        if tick - last.tick >= limits.reckon_steps.saturating_sub(6) {
                            first.push(h);
                        }
                        continue;
                    }
                    let d = points.iter().map(|f| f.distance(b.position)).fold(f64::INFINITY, f64::min);
                    let rate = if points.is_empty() { 1.0 } else { pose_rate(d, b.size, b.velocity.length(), limits.pose_near) };
                    let a = s.acc.entry(h).or_insert(0.0);
                    *a += rate;
                    if *a >= 1.0 {
                        due.push((*a, h));
                    }
                }
            }
        }
        first.sort_unstable();
        due.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let room = limits.poses_per_state.saturating_sub(first.len());
        let chosen: Vec<u32> = first.into_iter().chain(due.into_iter().take(room).map(|(_, h)| h)).collect();
        if !chosen.is_empty() {
            let at = w.open(server_tag::POSES);
            w.varint(chosen.len() as u64);
            for h in &chosen {
                let b = &j.poses[h];
                let last = s.sent.get(h).copied();
                let sent = write_pose(&mut w, *h, b, last.as_ref(), DVec3::ZERO, tick);
                s.sent.insert(*h, sent);
                if let Some(a) = s.acc.get_mut(h) {
                    *a = (*a - 1.0).max(0.0);
                }
            }
            w.close(at);
        }
        // (the actors it knows: their state when it changed, else once a second, the clip's time running on the client between)
        let states: Vec<&(u32, tp_world::mirror::ActorState)> = j
            .actor_states
            .iter()
            .filter(|(h, a)| {
                s.actors.contains(h) && s.actor_sent.get(h).is_none_or(|(k, at)| *k != actor_key(a) || tick >= at + 60 || a.fade_left > 0.0)
            })
            .collect();
        if !states.is_empty() {
            let suffix = s.suffix.clone();
            // (the bones an aim turns, sent when they are not those the client has: 0 as before, 1 its spine, neck and head, 2 + n the n named)
            let bones_had: FxHashMap<u32, Option<Vec<String>>> = states.iter().filter_map(|(h, _)| Some((*h, s.actor_sent.get(h)?.0.aim_bones.clone()))).collect();
            for (h, a) in &states {
                s.actor_sent.insert(*h, (actor_key(a), tick));
            }
            w.section(server_tag::ACTORS, |w| {
                w.varint(states.len() as u64);
                for (h, a) in states {
                    w.varint(u64::from(*h));
                    for v in a.p {
                        w.svarint((v * 1000.0).round() as i64);
                    }
                    w.f32(a.yaw as f32);
                    // (with whether its feet are put on the ground)
                    w.varint((a.clip as u64) << 1 | u64::from(a.footing));
                    w.f32(a.time as f32);
                    w.f32(a.speed as f32);
                    w.svarint(i64::from(a.from));
                    w.f32(a.from_time as f32);
                    w.f32(a.fade as f32);
                    w.f32(a.fade_left as f32);
                    let k = actor_key(a);
                    let limbs = a.limbs != [0; 2];
                    // (on the ground or falling, its flag says it; its speed up or down told where it is not on it)
                    let off = k.stance[0] > 1;
                    let vy = (a.stance.vy * 100.0).round() as i64;
                    w.u8(k.flags | (u8::from(a.aim.is_some()) << 4) | (u8::from(limbs) << 5) | (u8::from(off) << 6) | (u8::from(vy != 0) << 7));
                    if let Some((v, seat)) = &a.riding {
                        w.text(&j.shown(v, j.shared_names.contains(v.as_str()), &suffix));
                        w.text(seat);
                    }
                    if let Some(c) = a.capsule {
                        w.f32(c[0] as f32);
                        w.f32(c[1] as f32);
                    }
                    if let Some(x) = a.aim {
                        w.f32(x[0] as f32);
                        w.f32(x[1] as f32);
                        match (&a.aim_bones, bones_had.get(h)) {
                            (b, Some(had)) if b == had => w.varint(0),
                            (None, _) => w.varint(1),
                            (Some(names), _) => {
                                w.varint(2 + names.len() as u64);
                                names.iter().for_each(|n| w.text(n));
                            }
                        }
                    }
                    if limbs {
                        w.varint(a.limbs[0]);
                        w.varint(a.limbs[1]);
                    }
                    if off {
                        k.stance.iter().for_each(|&b| w.u8(b));
                        if let Some(c) = a.stance.cross.filter(|_| k.stance[0] == CROSSING) {
                            write_cross(w, &c);
                        }
                    }
                    if vy != 0 {
                        w.svarint(vy);
                    }
                }
            });
        }
        // (the liquid of particles near it)
        if s.fluid_sent != j.fluid_rev && !j.fluid.is_empty() {
            let (lo, hi) = j.fluid_at;
            if points.iter().any(|f| f.clamp(lo.min(hi), hi.max(lo)).distance_squared(*f) <= SOFT_M * SOFT_M) {
                s.fluid_sent = j.fluid_rev;
                w.raw(&j.fluid);
            }
        }
        // (the soft objects it knows, their lattices when they changed)
        let softs: Vec<&(u32, DVec3, Vec<u8>)> = j
            .softs
            .iter()
            .filter(|(h, at, body)| {
                s.known.contains_key(h)
                    && (points.is_empty() || points.iter().any(|f| f.distance_squared(*at) <= SOFT_M * SOFT_M))
                    && match s.soft_sent.get(h) {
                        Some(sent) => sent != body,
                        // (at rest, as its client made it: nothing to say)
                        None => body.as_slice() != [0],
                    }
            })
            .collect();
        if !softs.is_empty() {
            w.section(server_tag::SOFT, |w| {
                w.varint(softs.len() as u64);
                for (h, _, body) in &softs {
                    w.varint(u64::from(*h));
                    w.raw(body);
                }
            });
            for (h, _, body) in softs {
                s.soft_sent.insert(*h, body.clone());
            }
        }
        // (the vehicles it has: their state when it changed)
        let mut changed: Vec<(u32, Vec<u8>)> = Vec::new();
        for (id, made, net, at) in &j.vehicles {
            let here = if made.is_some() { s.vehicles.contains(id) } else { j.initial_vehicles.contains(id) };
            if !here || !(points.is_empty() || points.iter().any(|f| f.distance_squared(*at) <= limits.interest_m * limits.interest_m)) {
                continue;
            }
            let mut body = Writer::with_capacity(48);
            write_state(&mut body, net, |n| j.shown(n, j.initial_actors.contains(n), &s.suffix));
            if s.vehicle_sent.get(id) != Some(&body.buf) {
                changed.push((*id, body.take()));
            }
        }
        if !changed.is_empty() {
            w.section(server_tag::VEHICLES, |w| {
                w.varint(changed.len() as u64);
                for (id, body) in &changed {
                    w.varint(u64::from(*id));
                    w.raw(body);
                }
            });
            s.vehicle_sent.extend(changed);
        }
        let fires = fires_shown(&j.fire, &points, limits.interest_m, limits.fires_per_state);
        w.section(server_tag::FIRE, |w| {
            w.varint(fires.len() as u64 * 4);
            fires.iter().flatten().for_each(|v| w.f32(*v));
        });
        // (the reliable pieces, under the budget)
        let mut pieces = 0;
        while s.tokens > 0.0 {
            let Some(p) = s.queue.front() else { break };
            if pieces > 0 && w.len() + p.len() > limits.frame_most {
                break;
            }
            let p = s.queue.pop_front().unwrap();
            s.queued -= p.len();
            w.raw(&p);
            pieces += 1;
        }
        let mut frame = w.take();
        if s.queue.is_empty() {
            frame[1] |= crate::protocol::flag::CAUGHT_UP;
        }
        s.tokens = (s.tokens - frame.len() as f64).max(-limits.bytes_per_client);
        self.stats.frames += 1;
        self.stats.bytes += frame.len() as u64;
        tally(&mut self.stats.bytes_by_section, &frame);
        if !s.conn.send(frame) {
            s.closing = Some("connection closed".into());
        }
    }
}

/// Where the walking character `whose` says stands (its feet, its heading); one that rides, its seat.
fn standing(world: &VoxelWorld, whose: impl Fn(&str) -> bool) -> Option<([f64; 3], f64)> {
    world.model_actors.list.iter().find(|a| whose(&a.id)).map(|a| (a.p, a.yaw)).filter(|(p, _)| p.iter().all(|v| v.is_finite()))
}

/// The fires (x, y, z, heat each) told to one who looks from `points`: those within `reach` m (all of them without a point), one a cell
/// of a grid just coarse enough for `most` of them.
fn fires_shown(fires: &[f32], points: &[DVec3], reach: f64, most: usize) -> Vec<[f32; 4]> {
    let at = |f: &[f32; 4]| DVec3::new(f64::from(f[0]), f64::from(f[1]), f64::from(f[2]));
    let mut near: Vec<[f32; 4]> = fires.as_chunks().0.to_vec();
    near.retain(|f| points.is_empty() || points.iter().any(|p| p.distance_squared(at(f)) <= reach * reach));
    let mut cell = 0.32;
    while near.len() > most {
        // (the first of each cell in the fires' own order: the same from one state to the next while it burns)
        let mut seen: FxHashSet<[i32; 3]> = FxHashSet::default();
        near.retain(|f| seen.insert((at(f) / cell).floor().as_ivec3().to_array()));
        if cell > 4.0 * reach {
            near.truncate(most);
        }
        cell *= 1.5;
    }
    near
}

/// What a player's secret is kept as: 128 bits of its hash, never itself (a save read by another gives no one's place).
fn token_key(token: &str) -> Option<String> {
    use std::hash::DefaultHasher;
    if token.len() < 16 || token.len() > 256 {
        return None;
    }
    let half = |salt: &str| {
        let mut h = DefaultHasher::new();
        (salt, token).hash(&mut h);
        h.finish()
    };
    Some(format!("t:{:016x}{:016x}", half("toopetit player a"), half("toopetit player b")))
}

/// How far (m) the water is kept as the server's, the tiles a client may ask for at a state at most.
const WATER_M: f64 = 140.0;
/// The caves' water told, at most.
const CAVES_MOST: usize = 1024;

fn write_caves(w: &mut Writer, caves: &[tp_physics::CaveWater]) {
    w.varint(caves.len() as u64);
    for c in caves {
        c.cell.iter().for_each(|v| w.svarint(i64::from(*v)));
        w.f32(c.level as f32);
        w.f32(c.volume as f32);
        w.f32(c.source as f32);
        w.bool(c.by_sea);
    }
}

/// The caves' water of a `caves` section.
pub(crate) fn read_caves(r: &mut Reader) -> Result<Vec<tp_physics::CaveWater>, crate::codec::FrameError> {
    let n = r.count(16)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let cell = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
        let (level, volume, source) = (f64::from(r.f32()?), f64::from(r.f32()?), f64::from(r.f32()?));
        out.push(tp_physics::CaveWater { cell, level, volume, source, by_sea: r.bool()? });
    }
    Ok(out)
}
const WATER_ASKED: usize = 64;

/// Tiles of water (or lava) whole: each column's depth in mm, the difference to the one before.
pub(crate) fn write_water_tiles(w: &mut Writer, lava: bool, tiles: &[&tp_physics::WaterTile], cell: f64) {
    w.bool(lava);
    w.varint(tiles.len() as u64);
    for t in tiles {
        w.svarint(i64::from(t.tx));
        w.svarint(i64::from(t.tz));
        let mut was = 0i64;
        for d in &t.depth {
            let mm = (d * cell * 1000.0).round() as i64;
            w.svarint(mm - was);
            was = mm;
        }
    }
}

/// Tiles written by [`write_water_tiles`].
#[allow(clippy::type_complexity)]
pub(crate) fn read_water_tiles(r: &mut Reader) -> crate::codec::Read<(bool, Vec<(i32, i32, Box<[f32; 256]>)>)> {
    let lava = r.bool()?;
    let n = r.count(258)?;
    let mut tiles = Vec::with_capacity(n);
    for _ in 0..n {
        let (tx, tz) = (r.svarint()? as i32, r.svarint()? as i32);
        let mut d = Box::new([0f32; 256]);
        let mut mm = 0i64;
        for v in d.iter_mut() {
            mm += r.svarint()?;
            *v = mm as f32 / 1000.0;
        }
        tiles.push((tx, tz, d));
    }
    Ok((lava, tiles))
}

/// How far (m) a soft object's deformation is sent: beyond, a few millimetres show nothing.
const SOFT_M: f64 = 40.0;

/// A soft object's lattice: 0 at rest (no node 1 mm off), else 1 and each node's displacement in quarters of a millimetre.
fn write_lattice(w: &mut Writer, s: &tp_physics::SoftBody) {
    if s.largest() < 0.001 {
        return w.u8(0);
    }
    w.u8(1);
    for n in &s.nodes {
        let d = if n.mass > 0.0 { n.p - n.rest } else { DVec3::ZERO };
        for v in d.to_array() {
            w.svarint((v * 4000.0).round().clamp(-32767.0, 32767.0) as i64);
        }
    }
}

/// Whether `name` (an actor's, an object's) is the player's of `suffix`.
fn belongs(name: &str, suffix: &str) -> bool {
    local_name(name, suffix) != name
}

/// Whether the player of `suffix` may give `cmd`: not another player's character taken away, moved or seated (pushed, shot, knocked
/// down or cut, yes: what its tools do).
fn may(cmd: &Command, suffix: &str, j: &Journal) -> Result<(), String> {
    let anothers = |id: &str| if is_owned(id) { !belongs(id, suffix) } else { !j.initial_actors.contains(id) };
    let refused = |id: &str| Err(format!("{id} is another player's"));
    match cmd {
        Command::ModelActor(v) => {
            let id = v.get("id").and_then(Value::as_str).unwrap_or_default();
            if !anothers(id) {
                return Ok(());
            }
            let hits = ["type", "id", "ragdoll", "impulse", "limp", "sever", "cut", "point"];
            let only_hits = v.as_object().is_some_and(|o| o.keys().all(|k| hits.contains(&k.as_str())));
            if v.get("type").and_then(Value::as_str) == Some("actor/v1") && only_hits { Ok(()) } else { refused(id) }
        }
        Command::VehicleSeat(r) if anothers(&r.who) => refused(&r.who),
        _ => Ok(()),
    }
}

/// The bytes of each section of `frame`, added to `out`.
fn tally(out: &mut FxHashMap<u8, u64>, frame: &[u8]) {
    let mut r = Reader::new(frame);
    if Header::read(&mut r).is_err() {
        return;
    }
    while let Ok((tag, sec)) = r.section() {
        *out.entry(tag).or_default() += sec.left() as u64 + 5;
    }
}

/// Regional object `obj` whole: its handle, name, whether a construction (its label), pose, dims, edited bricks.
fn regional_whole(rec: &ObjRec, obj: &tp_world::VoxelObject, name: &str) -> Vec<u8> {
    let part = obj.regional.as_deref().expect("a regional object");
    let mut keys: Vec<BrickKey> = part.regional.edited.iter().copied().collect();
    keys.sort_unstable_by_key(|k| k.0);
    let mut w = Writer::with_capacity(64 + keys.len() * 64);
    w.section(server_tag::REGIONAL, |w| {
        w.varint(u64::from(rec.handle));
        w.text(name);
        w.bool(part.construction);
        w.text(obj.label.as_deref().unwrap_or(""));
        w.dvec3(obj.position);
        w.dquat(obj.rotation);
        let d = obj.volume.dims;
        for c in [d.x, d.y, d.z] {
            w.svarint(i64::from(c));
        }
        write_regional_bricks(w, part, &obj.volume, &keys);
    });
    w.take()
}

/// Object `obj` whole: its handle, name (as this client sees it), mode, pose, dims, bricks, lights.
fn object_whole(rec: &ObjRec, obj: &tp_world::VoxelObject, name: &str) -> Vec<u8> {
    let v = &obj.volume;
    let keys = all_keys(v);
    let mut w = Writer::with_capacity(64 + keys.len() * 32);
    w.section(server_tag::OBJECT, |w| {
        w.varint(u64::from(rec.handle));
        w.text(name);
        write_mode(w, obj.mode);
        w.u8(u8::from(obj.fragment) | (u8::from(rec.scatter) << 1) | (u8::from(rec.shared) << 2));
        w.dvec3(obj.position);
        w.dquat(obj.rotation);
        for c in [v.dims.x, v.dims.y, v.dims.z] {
            w.svarint(i64::from(c));
        }
        write_bricks(w, v, &keys);
        w.varint(obj.lights.len() as u64);
        for l in &obj.lights {
            for c in [l.local_pos.x, l.local_pos.y, l.local_pos.z, l.color.x, l.color.y, l.color.z, l.intensity, l.radius] {
                w.f32(c);
            }
        }
        match &obj.label {
            Some(l) => {
                w.bool(true);
                w.text(l);
            }
            None => w.bool(false),
        }
        // (a scattered one: its mark, the client's renderer takes it out of the terrain's tree)
        if let Some(m) = obj.scatter.filter(|_| rec.scatter) {
            w.varint(m.rule as u64);
            w.svarint(i64::from(m.seed));
            w.svarint(i64::from(m.column.0));
            w.svarint(i64::from(m.column.1));
            w.dvec3(m.stamped_at.0);
            w.dquat(m.stamped_at.1);
            w.bool(m.decor);
        }
    });
    if let Some(p) = &v.paint {
        w.section(server_tag::PAINT, |w| {
            w.varint(u64::from(rec.handle));
            w.text(p.colours.palette());
            w.varint(p.colours.part().map_or(0, |p| p as u64 + 1));
            for c in p.at.to_array() {
                w.svarint(i64::from(c));
            }
        });
    }
    w.take()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::MemoryHub;

    /// What waits at a server for a client is counted, whatever that client sends and however little it reads.
    #[test]
    fn what_waits_for_a_client_is_bounded() {
        let mut world = VoxelWorld::new_empty(tp_voxel::Palette::new());
        let hub = MemoryHub::new();
        let mut server = NetServer::new(ServerOptions { log: false, ..ServerOptions::new("a") });
        server.listen(Box::new(hub.listener()));
        server.start(&mut world);
        let mut conn = hub.connect();
        let hello = Hello { version: PROTOCOL_VERSION, nickname: "one".into(), scene: Some("a".into()), token: String::new() };
        conn.send(single(kind::HELLO, 0, |w| hello.write(w)));
        server.receive(&mut world);
        assert!(server.slots[0].joined);
        let there = world.add_object("a thing", Mode::Static, SparseVolume::from_entries(glam::IVec3::ONE, [(0, 0, 0, 1)]), DVec3::ZERO, DQuat::IDENTITY);
        world.step(tp_world::FIXED_DT);
        server.publish_now(&mut world);
        let handle = server.journal.records[&there].handle;
        // (objects asked for whole: the one there is, those there are not)
        conn.send(single(kind::CLIENT, 0, |w| {
            w.section(client_tag::NEED, |w| {
                w.varint(200_001);
                w.varint(u64::from(handle));
                (0..200_000u64).for_each(|k| w.varint(1_000 + k));
            });
        }));
        server.receive(&mut world);
        let mut wrong: Vec<String> = Vec::new();
        let s = &server.slots[0];
        assert!(s.need.contains(&handle), "the one there is");
        if s.need.len() > 1 {
            wrong.push(format!("{} objects asked for", s.need.len()));
        }
        // (commands past its rate, each answered)
        conn.send(single(kind::CLIENT, 0, |w| {
            w.section(client_tag::COMMANDS, |w| {
                w.varint(200_000);
                for _ in 0..200_000 {
                    w.varint(1);
                    w.varint(0);
                    w.bytes(&[9]);
                }
            });
        }));
        server.receive(&mut world);
        let s = &server.slots[0];
        assert!(!s.replies.is_empty() && s.closing.is_none());
        if s.replies.len() > REPLIES_MOST {
            wrong.push(format!("{} answers", s.replies.len()));
        }
        // (its pongs go once what was sent before is on its way)
        for k in 0..40_000 {
            conn.send(single(kind::PING, 0, |w| w.f64(f64::from(k))));
        }
        for _ in 0..1_000 {
            server.receive(&mut world);
        }
        let held = server.slots[0].conn.buffered();
        if held > server.options.limits.buffered_most + 1024 {
            wrong.push(format!("{held} bytes of pongs"));
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}
