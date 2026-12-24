//! The client (`remote-simulation.ts`, `connect.ts`): a link to a server whose states fill a mirror world (`VoxelWorld::make_mirror`),
//! and which takes to the server what the game asked of it (its commands, its actions) and where it looks (its points of interest).

use std::collections::VecDeque;

use glam::{DQuat, DVec3, Vec3};
use rustc_hash::FxHashMap;
use serde_json::Value;
use tp_physics::ObjectId;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};
use tp_world::mirror::ActorState;
use tp_world::terrain_stream::StoredBrick;
use tp_world::{Command, Mode, ObjectLight, VoxelWorld};
use web_time::Instant;

use crate::codec::{FrameError, Read, Reader, Writer};
use crate::poses::{ReadPose, read_pose, spin_by};
use crate::protocol::{CROSSING, Header, Hello, PROTOCOL_VERSION, Welcome, client_tag, kind, read_cross, server_tag, single, stance_of};
use tp_world::model_actors::Stance;
use crate::transport::Connection;
use crate::vehicles::{DriveForesight, Heard, Motion, VehicleMade, read_state};
use crate::wire::{ObjRef, mode_of, write_command};
use tp_world::mirror_vehicles::VehicleNet;

/// How a client introduces itself.
#[derive(Debug, Clone, Default)]
pub struct ClientOptions {
    pub nickname: String,
    /// The scene it means to play (its id), checked by the server.
    pub scene: Option<String>,
    /// What its server knows it again by (`Hello::token`): a random secret its computer keeps; empty for a guest.
    pub token: String,
}

/// What a client received and sent.
#[derive(Debug, Clone, Default)]
pub struct ClientStats {
    pub frames_in: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    /// ms of the shortest round trip of the last pings
    pub rtt_ms: f64,
    pub craters: u64,
    pub bricks: u64,
    pub objects: u64,
    /// The tiles of water and lava the server sent, this mirror's own having strayed.
    pub water_tiles: u64,
}

#[derive(Debug, Clone, Copy)]
struct LastPose {
    pose: ReadPose,
}

struct Pending {
    handle: u32,
    name: String,
    mode: Mode,
    position: DVec3,
    rotation: DQuat,
    since: Instant,
}

/// A client's link to a server.
pub struct NetClient {
    conn: Box<dyn Connection>,
    pub welcome: Option<Welcome>,
    pub refused: Option<String>,
    suffix: String,
    handles: FxHashMap<u32, ObjectId>,
    of_object: FxHashMap<ObjectId, u32>,
    names: FxHashMap<String, ObjectId>,
    pending: Vec<Pending>,
    actors: FxHashMap<u32, String>,
    /// The bones each actor's aim turns, as the server last told them (`None`: its spine, neck and head).
    aim_bones: FxHashMap<u32, Option<Vec<String>>>,
    poses: FxHashMap<u32, LastPose>,
    particles: FxHashMap<u32, [f32; 12]>,
    particles_changed: bool,
    /// The players of the world (their handle, nickname), as the server last said.
    pub players: Vec<(u32, String)>,
    /// The others' public states (the game's: their tool in hand…), by handle (the host's 0).
    pub publics: FxHashMap<u32, Value>,
    /// This player's public state, and whether the server has it yet.
    public: Value,
    public_sent: bool,
    /// What its game keeps with it on the server, whether the server has it yet.
    kept: Value,
    kept_sent: bool,
    /// Whether a state said nothing more waits: this mirror has the server's world as it is.
    pub caught_up: bool,
    /// The server's answers to commands it refused: the request's number, why.
    pub replies: Vec<(u64, String)>,
    next_request: u64,
    /// The ping on its way (when it left), the last one sent.
    pinged: Option<Instant>,
    last_ping: Option<Instant>,
    rtts: Vec<f64>,
    need: Vec<u32>,
    /// The server's step of the last state received.
    pub server_tick: u64,
    /// The poses and the actors' states received, by handle (their server's step), drawn between two at a step a little behind the
    /// server's ([`Self::render_tick`]).
    pose_snaps: FxHashMap<u32, VecDeque<(u64, ReadPose)>>,
    actor_snaps: FxHashMap<u32, VecDeque<(u64, ActorState)>>,
    /// Each actor's limpness as last drawn (whole, its limbs): its parts go to their poses again when it changes.
    limp_drawn: FxHashMap<u32, (bool, u64)>,
    /// The handles still to draw between snapshots (moving, or not drawn at their last one yet).
    moving: rustc_hash::FxHashSet<u32>,
    /// The bodies this player drives or holds (its vehicle and its parts, the body it grabbed), since when: drawn where the server has
    /// them now, carried on along their velocities, not a delay behind as the others'.
    own_bodies: FxHashMap<u32, Instant>,
    /// The soft objects' lattices received (each node's displacement from its rest, m), by handle, drawn between two as the bodies; those
    /// still to draw.
    soft_snaps: FxHashMap<u32, VecDeque<(u64, Vec<f32>)>>,
    softs_moving: rustc_hash::FxHashSet<u32>,
    /// The water's and lava's tiles summed up as the server last said, how many looks in a row this mirror's own strayed from each and the
    /// server's step it was asked at, the tiles to ask; the step of the last look.
    water_sums: FxHashMap<(bool, i32, i32), [u16; 2]>,
    water_off: FxHashMap<(bool, i32, i32), (u8, Option<u64>)>,
    /// The server's caves' water, and the looks in a row each was not this world's.
    caves: Vec<tp_physics::CaveWater>,
    caves_off: FxHashMap<[i32; 3], u8>,
    caves_looked: u64,
    water_ask: Vec<(bool, i32, i32)>,
    water_looked: u64,
    /// The liquid of particles as received (the server's step, each particle's place in mm), drawn between two; whether the last is.
    fluid: VecDeque<(u64, Vec<[i32; 3]>)>,
    fluid_drawn: Option<f64>,
    /// This mirror's water left to itself (a bench's).
    pub loose_water: bool,
    /// The vehicles as the server last said (their controls, wheels, riders), those made while the world runs by their chassis' handle; the
    /// one this player drives, foreseen; when the last image was made.
    vehicles: FxHashMap<u32, VehicleNet>,
    made_vehicles: FxHashMap<u32, u32>,
    pub drive: DriveForesight,
    driven_at: Option<Instant>,
    /// The mirror's step (fractional) the last image was made at.
    drawn_at: Option<f64>,
    /// When the last state came, its spread from the steady pace (ms, eased), and the server's frame acknowledged.
    state_at: Option<f64>,
    /// The time told ([`Self::set_clock`]), else the machine's since then.
    clock: Option<f64>,
    begun: Instant,
    /// The server's steps the last image was drawn at: the others', this player's own ([`onward`]).
    drawn_ticks: [f64; 2],
    jitter_ms: f64,
    ack: Option<(u64, u64)>,
    publish_every: u64,
    /// The models this computer lacks, asked of the server (when), and the actors waiting for one.
    asked: FxHashMap<String, Instant>,
    waiting: Vec<(String, Value)>,
    /// The parts of those actors the server sent whole meanwhile (cut, hurt): asked again once their actor is made.
    waiting_parts: Vec<u32>,
    /// What objects are painted with, of models not here yet (`server_tag::PAINT`): the object, the model, its part, the cell of its corner.
    waiting_paints: Vec<(u32, String, Option<usize>, [i32; 3])>,
    wanted: Vec<String>,
    /// The server's palette's fingerprint (`palette_print`), and what is wrong with this client's world if anything (a palette that
    /// grew otherwise: a model the server's game has and this computer has not).
    palette_print: Option<u64>,
    pub problem: Option<String>,
    /// The mirror's palette grew by the server's since the game last looked (its renderer takes it again).
    pub palette_grew: bool,
    /// Whether the mirror's clock was set at a state yet, and the server's step it was last set at.
    synced: bool,
    snapped_at: u64,
    attached: bool,
    pub stats: ClientStats,
}

/// How far back (steps) a step to draw at is another world's, not a state come late.
const ANOTHER_WORLD: f64 = 120.0;

/// The step to draw at after `drawn`, the server's being guessed at `t`: never one before. The guess runs on by the clock from the last state that came, and
/// begins again at the next one: a state late by a few steps, all moved back by as many, and a character come into the sea was ashore again, then in it.
fn onward(drawn: f64, t: f64) -> f64 {
    if drawn - t > ANOTHER_WORLD { t } else { t.max(drawn) }
}

impl NetClient {
    /// A client on connection `conn`: its hello sent.
    pub fn connect(mut conn: Box<dyn Connection>, o: &ClientOptions) -> Self {
        let hello = Hello { version: PROTOCOL_VERSION, nickname: o.nickname.clone(), scene: o.scene.clone(), token: o.token.clone() };
        conn.send(single(kind::HELLO, 0, |w| hello.write(w)));
        Self {
            conn,
            welcome: None,
            refused: None,
            suffix: String::new(),
            handles: FxHashMap::default(),
            of_object: FxHashMap::default(),
            names: FxHashMap::default(),
            pending: Vec::new(),
            actors: FxHashMap::default(),
            aim_bones: FxHashMap::default(),
            poses: FxHashMap::default(),
            particles: FxHashMap::default(),
            particles_changed: false,
            players: Vec::new(),
            publics: FxHashMap::default(),
            public: Value::Null,
            public_sent: true,
            kept: Value::Null,
            kept_sent: true,
            caught_up: false,
            replies: Vec::new(),
            next_request: 1,
            pinged: None,
            last_ping: None,
            rtts: Vec::new(),
            need: Vec::new(),
            server_tick: 0,
            pose_snaps: FxHashMap::default(),
            actor_snaps: FxHashMap::default(),
            limp_drawn: FxHashMap::default(),
            moving: rustc_hash::FxHashSet::default(),
            own_bodies: FxHashMap::default(),
            soft_snaps: FxHashMap::default(),
            softs_moving: Default::default(),
            water_sums: FxHashMap::default(),
            water_off: FxHashMap::default(),
            caves: Vec::new(),
            caves_off: FxHashMap::default(),
            caves_looked: 0,
            water_ask: Vec::new(),
            water_looked: 0,
            fluid: VecDeque::new(),
            fluid_drawn: None,
            loose_water: false,
            vehicles: FxHashMap::default(),
            made_vehicles: FxHashMap::default(),
            drive: DriveForesight::default(),
            driven_at: None,
            drawn_at: None,
            palette_grew: false,
            state_at: None,
            clock: None,
            begun: Instant::now(),
            drawn_ticks: [0.0; 2],
            jitter_ms: 0.0,
            ack: None,
            publish_every: 2,
            asked: FxHashMap::default(),
            waiting: Vec::new(),
            waiting_parts: Vec::new(),
            waiting_paints: Vec::new(),
            wanted: Vec::new(),
            synced: false,
            snapped_at: 0,
            palette_print: None,
            problem: None,
            attached: false,
            stats: ClientStats::default(),
        }
    }

    /// The server's welcome once it came (`Ok(None)`: not yet; `Err`: refused or closed). Reads nothing past it.
    pub fn poll_welcome(&mut self) -> Result<Option<Welcome>, String> {
        if let Some(w) = &self.welcome {
            return Ok(Some(w.clone()));
        }
        if let Some(why) = &self.refused {
            return Err(why.clone());
        }
        while let Some(frame) = self.conn.recv() {
            self.stats.bytes_in += frame.len() as u64;
            let mut r = Reader::new(&frame);
            let h = Header::read(&mut r).map_err(|e| e.to_string())?;
            match h.kind {
                kind::WELCOME => {
                    let w = Welcome::read(&mut r).map_err(|e| e.to_string())?;
                    self.suffix = format!("__{}", w.handle);
                    self.server_tick = w.tick;
                    self.publish_every = w.publish_every.max(1);
                    self.welcome = Some(w.clone());
                    return Ok(Some(w));
                }
                kind::REFUSED => {
                    let why = r.text().unwrap_or_else(|_| "refused".into());
                    self.refused = Some(why.clone());
                    return Err(why);
                }
                _ => {}
            }
        }
        if !self.conn.is_open() {
            // (a refusal and the close come together: the close carries its reason too)
            return Err(self.conn.closed_for().unwrap_or_else(|| "connection closed".into()));
        }
        Ok(None)
    }

    /// Whether the connection is still open.
    pub fn is_open(&self) -> bool {
        self.conn.is_open()
    }

    /// The world made from the welcome's scene, made the server's mirror: from now on [`Self::pump`] fills it.
    pub fn attach(&mut self, world: &mut VoxelWorld) {
        world.make_mirror();
        if let Some(w) = &self.welcome {
            world.tick = w.tick;
            world.time_s = w.tick as f64 * tp_world::FIXED_DT;
        }
        self.attached = true;
    }

    /// Each frame (before the world's steps): the states that arrived put in the world, the poses carried along their velocities, the
    /// game's commands, actions and points of interest sent, a ping now and then.
    pub fn pump(&mut self, world: &mut VoxelWorld) {
        if !self.attached {
            return;
        }
        let mut frames = 0;
        while let Some(frame) = self.conn.recv() {
            self.stats.frames_in += 1;
            self.stats.bytes_in += frame.len() as u64;
            if let Err(e) = self.read_frame(&frame, world) {
                eprintln!("tp-net: a malformed frame from the server ({e}): closed");
                self.conn.close("malformed frame");
                return;
            }
            frames += 1;
            if frames >= 256 {
                break;
            }
        }
        self.bind_pending(world);
        self.compare_water(world);
        self.compare_caves(world);
        self.interpolate(world);
        // (the palette as the server's: else its cells would read as other matters)
        if let Some(p) = self.palette_print {
            let mine = crate::protocol::palette_print(&world.palette);
            self.problem = (mine != p).then(|| {
                let missing: Vec<&String> =
                    self.welcome.as_ref().map(|w| w.models.iter().filter(|m| !world.knows_model(m)).collect()).unwrap_or_default();
                if missing.is_empty() || !self.asked.is_empty() {
                    "this world's palette is not the server's (its matters would be read as others)".to_string()
                } else {
                    format!("the server's characters' model {missing:?} is not on this computer")
                }
            });
        }
        // (the particles drawn: those the server keeps in flight, the debris until their end)
        if self.particles_changed || !self.particles.is_empty() {
            let tick = world.tick as f32;
            self.particles.retain(|_, s| s[8] >= tick);
            let mut ids: Vec<u32> = self.particles.keys().copied().collect();
            ids.sort_unstable();
            if let Some(m) = world.mirror.as_mut() {
                m.particles.clear();
                for id in ids {
                    m.particles.extend_from_slice(&self.particles[&id]);
                }
            }
            self.particles_changed = false;
        }
        self.send(world, true);
    }

    /// The game's commands and actions given since the last pump sent at once, if any (after a frame's steps: they leave now, not at
    /// the next frame).
    pub fn flush(&mut self, world: &mut VoxelWorld) {
        if self.attached {
            self.send(world, false);
        }
    }

    fn read_frame(&mut self, frame: &[u8], world: &mut VoxelWorld) -> Read<()> {
        let mut r = Reader::new(frame);
        let h = Header::read(&mut r)?;
        match h.kind {
            kind::STATE => {
                let tick = u64::from(h.tick);
                // (the spread of the states' arrivals from their steady pace: the delay the others are drawn at)
                let now = self.seconds();
                if let Some(at) = self.state_at {
                    if tick > self.server_tick {
                        let expected = (tick - self.server_tick) as f64 * 1000.0 / 60.0 / world.pace.time_scale.max(0.05);
                        let off = ((now - at) * 1000.0 - expected).abs();
                        self.jitter_ms = self.jitter_ms * 0.92 + off.min(250.0) * 0.08;
                    }
                }
                if tick >= self.server_tick {
                    self.state_at = Some(now);
                    self.server_tick = tick;
                }
                // (the mirror's clock the server's at its first state, then running on its own: set again only half a second off, its
                // foresight forgotten and the acknowledgments of before ignored)
                if !self.synced || world.tick.abs_diff(tick) > 30 {
                    self.synced = true;
                    world.tick = tick;
                    world.time_s = tick as f64 * tp_world::FIXED_DT;
                    self.snapped_at = tick;
                    if let Some(m) = world.mirror.as_mut() {
                        m.foresight.clear();
                    }
                }
                while !r.at_end() {
                    let (tag, mut s) = r.section()?;
                    self.read_section(tag, &mut s, world, tick)?;
                }
                self.caught_up |= h.flags & crate::protocol::flag::CAUGHT_UP != 0;
            }
            kind::PONG => {
                let sent = r.f64()?;
                if let Some(at) = self.pinged.take() {
                    let _ = sent;
                    let rtt = at.elapsed().as_secs_f64() * 1000.0;
                    self.rtts.push(rtt);
                    if self.rtts.len() > 8 {
                        self.rtts.remove(0);
                    }
                    self.stats.rtt_ms = self.rtts.iter().copied().fold(f64::INFINITY, f64::min);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn object_named(&mut self, world: &VoxelWorld, name: &str) -> Option<ObjectId> {
        if let Some(&o) = self.names.get(name) {
            if world.objects.get(o).is_some_and(|ob| ob.name == name) {
                return Some(o);
            }
        }
        self.names = world.objects.iter().map(|(id, o)| (o.name.clone(), id)).collect();
        self.names.get(name).copied()
    }

    fn bind(&mut self, h: u32, oid: ObjectId) {
        if let Some(old) = self.handles.insert(h, oid) {
            self.of_object.remove(&old);
        }
        self.of_object.insert(oid, h);
        if self.pose_snaps.contains_key(&h) {
            self.moving.insert(h);
        }
    }

    /// The objects sent with their paint given it, those whose model is here.
    fn paint_waiting(&mut self, world: &mut VoxelWorld) {
        let handles = &self.handles;
        self.waiting_paints.retain(|(h, model, part, at)| {
            if !world.knows_model(model) {
                return true;
            }
            let paint = world.paint_named(model, *part, *at);
            if let Some(o) = handles.get(h).and_then(|&o| world.objects.get_mut(o)) {
                o.volume_mut().paint = paint;
            }
            false
        });
    }

    fn read_section(&mut self, tag: u8, r: &mut Reader, world: &mut VoxelWorld, tick: u64) -> Read<()> {
        match tag {
            server_tag::CRATERS => {
                let n = r.count(41)?;
                for _ in 0..n {
                    let c = read_crater(r)?;
                    world.apply_remote_crater(c);
                    self.stats.craters += 1;
                }
            }
            server_tag::BRICKS => {
                let key = (r.svarint()? as i32, r.svarint()? as i32);
                let n = r.count(3)?;
                let mut bricks = Vec::with_capacity(n);
                for _ in 0..n {
                    let xz = r.u8()?;
                    let y = r.svarint()? as i32;
                    let runs = r.bytes()?.to_vec();
                    bricks.push(StoredBrick { at: [i32::from(xz & 3), y, i32::from((xz >> 2) & 3)], runs });
                }
                self.stats.bricks += n as u64;
                world.apply_remote_bricks(key, bricks);
            }
            server_tag::OBJECT => {
                let h = r.varint()? as u32;
                let name = r.text()?;
                let mode = mode_of(r.u8()?);
                let flags = r.u8()?;
                let (position, rotation) = (r.dvec3()?, r.dquat()?);
                let dims = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
                let bricks = read_bricks(r)?;
                let n = r.count(32)?;
                let mut lights = Vec::with_capacity(n);
                for _ in 0..n {
                    let mut c = [0f32; 8];
                    for v in &mut c {
                        *v = r.f32()?;
                    }
                    lights.push(ObjectLight {
                        local_pos: Vec3::new(c[0], c[1], c[2]),
                        color: Vec3::new(c[3], c[4], c[5]),
                        intensity: c[6],
                        radius: c[7],
                    });
                }
                let label = if r.bool()? { Some(r.text()?) } else { None };
                let scatter = if flags & 2 != 0 {
                    let (rule, seed) = (r.varint()? as usize, r.svarint()? as i32);
                    let column = (r.svarint()? as i32, r.svarint()? as i32);
                    let stamped_at = (r.dvec3()?, r.dquat()?);
                    Some(tp_world::ScatterMark { rule, seed, column, stamped_at, born: u64::MAX, decor: r.bool()? })
                } else {
                    None
                };
                let mut volume = SparseVolume::new(glam::IVec3::from_array(dims));
                put_bricks(&mut volume, &bricks);
                self.stats.objects += 1;
                // (bound already, or the client's own of that name: made again in place, its id kept, an actor's part stays its)
                // (a part of an actor whose model is on its way: never an object apart)
                let of_waiting = |n: &str| self.waiting.iter().any(|(_, s)| s["id"].as_str().is_some_and(|id| n.strip_prefix(id).is_some_and(|r| r.starts_with('/'))));
                if flags & 4 != 0 && of_waiting(&name) {
                    self.waiting_parts.push(h);
                    return Ok(());
                }
                let local = self
                    .handles
                    .get(&h)
                    .copied()
                    .filter(|o| world.objects.contains_key(*o))
                    .or_else(|| if scatter.is_some() { world.scattered_named(&name) } else { None })
                    .or_else(|| self.object_named(world, &name).filter(|o| !self.of_object.contains_key(o)));
                let oid = match local {
                    Some(oid) => {
                        let o = &mut world.objects[oid];
                        o.revision = o.revision.wrapping_add(1);
                        o.volume = std::sync::Arc::new(volume);
                        world.reread_lattice(oid);
                        world.set_mirror_pose(oid, position, rotation, DVec3::ZERO, DVec3::ZERO, Some(mode));
                        oid
                    }
                    None => world.add_mirror_object(name, mode, volume, position, rotation),
                };
                if let Some(o) = world.objects.get_mut(oid) {
                    o.lights = lights;
                    o.label = label;
                    o.fragment = flags & 1 != 0;
                }
                if let Some(mark) = scatter {
                    world.adopt_scattered(oid, mark);
                }
                self.bind(h, oid);
                self.apply_last_pose(h, world);
            }
            server_tag::PAINT => {
                let (h, model) = (r.varint()? as u32, r.text()?);
                let part = (r.varint()? as usize).checked_sub(1);
                let at = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
                self.waiting_paints.retain(|p| p.0 != h);
                self.waiting_paints.push((h, model, part, at));
                self.paint_waiting(world);
            }
            server_tag::REGIONAL => {
                let h = r.varint()? as u32;
                let name = r.text()?;
                let construction = r.bool()?;
                let label = r.text()?;
                let (position, rotation) = (r.dvec3()?, r.dquat()?);
                let dims = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
                let bricks = read_bricks(r)?;
                let oid = match self.object_named(world, &name) {
                    Some(o) => Some(o),
                    None if construction => world.mirror_structure(&name, (!label.is_empty()).then_some(label.as_str()), position, rotation, dims),
                    None => None,
                };
                match oid {
                    Some(oid) => {
                        world.put_regional_bricks(oid, bricks);
                        self.bind(h, oid);
                    }
                    None => self.need.push(h),
                }
            }
            server_tag::REGIONAL_BRICKS => {
                let h = r.varint()? as u32;
                let bricks = read_bricks(r)?;
                if let Some(&oid) = self.handles.get(&h) {
                    world.put_regional_bricks(oid, bricks);
                }
            }
            server_tag::NAMES => {
                let n = r.count(60)?;
                for _ in 0..n {
                    let h = r.varint()? as u32;
                    let name = r.text()?;
                    let mode = mode_of(r.u8()?);
                    let (position, rotation) = (r.dvec3()?, r.dquat()?);
                    self.pending.push(Pending { handle: h, name, mode, position, rotation, since: Instant::now() });
                }
                self.bind_pending(world);
            }
            server_tag::OBJECT_BRICKS => {
                let h = r.varint()? as u32;
                let dims = [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32];
                let bricks = read_bricks(r)?;
                if let Some(&oid) = self.handles.get(&h) {
                    world.put_object_bricks(oid, dims, &bricks);
                }
            }
            server_tag::POSES => {
                let n = r.count(8)?;
                for _ in 0..n {
                    let last = &self.poses;
                    let p = read_pose(r, &|h| last.get(&h).map(|l| l.pose.mm))?;
                    self.poses.insert(p.handle, LastPose { pose: p });
                    let snaps = self.pose_snaps.entry(p.handle).or_default();
                    snaps.retain(|(t, _)| *t < tick);
                    snaps.push_back((tick, p));
                    while snaps.len() > 12 {
                        snaps.pop_front();
                    }
                    self.moving.insert(p.handle);
                    if let (Some(m), Some(&oid)) = (p.mode, self.handles.get(&p.handle)) {
                        let o = &world.objects[oid];
                        world.set_mirror_pose(oid, o.position, o.rotation, o.velocity, o.angular_velocity, Some(mode_of(m)));
                    }
                }
            }
            server_tag::ACK => {
                let ack = (r.varint()?, r.varint()?);
                self.ack = Some(ack);
                if let Some(m) = world.mirror.as_mut() {
                    m.acked = ack.0;
                }
            }
            server_tag::GONE => {
                let n = r.count(2)?;
                for _ in 0..n {
                    let (actor, name) = (r.bool()?, r.text()?);
                    if actor {
                        world.apply_command_here(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": name })));
                        continue;
                    }
                    // (its own of that name, never one the server bound since)
                    let own = world.scattered_named(&name).or_else(|| self.object_named(world, &name));
                    if own.is_none_or(|o| !self.of_object.contains_key(&o)) {
                        if let Some(id) = own.and_then(|o| world.objects.get(o)).and_then(|o| o.vehicle_id) {
                            world.remove_mirror_vehicle(id);
                        }
                        world.load_gone(&name);
                    }
                }
            }
            server_tag::PALETTE => {
                let state: tp_voxel::PaletteState = serde_json::from_slice(r.bytes()?).map_err(|_| FrameError("palette"))?;
                match world.grow_palette(&state) {
                    Ok(grew) => self.palette_grew |= grew,
                    Err(why) => eprintln!("tp-net: the server's palette not taken: {why}"),
                }
            }
            server_tag::MODEL => {
                let id = r.text()?;
                let ragdoll = Some(r.json()?).filter(|v| !v.is_null());
                let data = serde_json::from_slice(r.bytes()?).map_err(|_| FrameError("model"))?;
                self.asked.remove(&id);
                if !world.knows_model(&id) {
                    if let Err(why) = world.add_model_data(&id, data, ragdoll) {
                        eprintln!("tp-net: {why}");
                    }
                }
                self.paint_waiting(world);
                let (now, later) = std::mem::take(&mut self.waiting).into_iter().partition(|(m, _)| *m == id);
                self.waiting = later;
                let now: Vec<(String, Value)> = now;
                if !now.is_empty() {
                    self.need.append(&mut self.waiting_parts);
                }
                for (_, spec) in now {
                    let name = spec["id"].as_str().unwrap_or_default();
                    if self.actors.values().any(|a| a == name) && world.model_actors.index_of(name).is_none() {
                        world.apply_command_here(Command::ModelActor(spec));
                    }
                }
            }
            server_tag::WATER_SUMS => {
                let n = r.count(5)?;
                for _ in 0..n {
                    let k = (r.bool()?, r.svarint()? as i32, r.svarint()? as i32);
                    self.water_sums.insert(k, [r.varint()? as u16, r.varint()? as u16]);
                }
                let n = r.count(1)?;
                let mut levels = Vec::new();
                let (o, cell) = (world.water.origin.y, world.water.config.cell);
                for id in 0..n {
                    let l = r.svarint()? as f64 / 100.0;
                    if world.water.basins.get(id).is_some_and(|b| (o + b.level * cell - l).abs() > 0.02) {
                        levels.push((id, l));
                    }
                }
                world.set_water_tiles(false, &[], &levels);
            }
            server_tag::CAVES => {
                self.caves = crate::server::read_caves(r)?;
                self.caves_off.retain(|k, _| self.caves.iter().any(|c| c.cell == *k));
            }
            server_tag::FLUID => {
                let n = r.count(3)?;
                let mut l = vec![[0i32; 3]; n];
                for a in 0..3 {
                    let mut mm = 0i64;
                    for p in &mut l {
                        mm += r.svarint()?;
                        p[a] = mm as i32;
                    }
                }
                self.fluid.retain(|(t, _)| *t < tick);
                self.fluid.push_back((tick, l));
                while self.fluid.len() > 8 {
                    self.fluid.pop_front();
                }
                self.fluid_drawn = Some(f64::NEG_INFINITY);
            }
            server_tag::WATER_TILES => {
                let (lava, tiles) = crate::server::read_water_tiles(r)?;
                self.stats.water_tiles += tiles.len() as u64;
                world.set_water_tiles(lava, &tiles, &[]);
            }
            server_tag::SOFT => {
                let n = r.count(2)?;
                for _ in 0..n {
                    let h = r.varint()? as u32;
                    let mut off = vec![0f32; 3 * tp_physics::SOFT_GRID.iter().product::<usize>()];
                    if r.u8()? != 0 {
                        for v in &mut off {
                            *v = r.svarint()? as f32 / 4000.0;
                        }
                    }
                    let snaps = self.soft_snaps.entry(h).or_default();
                    snaps.retain(|(t, _)| *t < tick);
                    snaps.push_back((tick, off));
                    while snaps.len() > 8 {
                        snaps.pop_front();
                    }
                    self.softs_moving.insert(h);
                }
            }
            server_tag::VEHICLE => {
                let m = VehicleMade::read(r)?;
                let Some(&chassis) = self.handles.get(&m.chassis) else { return Ok(()) };
                let parts = m
                    .parts
                    .iter()
                    .filter_map(|p| {
                        Some(tp_physics::MountedPart { object: *self.handles.get(&p.object)?, wheel: p.wheel, rest: p.rest, spin: p.spin, dims: p.dims })
                    })
                    .collect();
                world.add_mirror_vehicle(m.id, chassis, m.spec, parts);
                // (its state may have come first: a latest value, before the reliable pieces)
                if let Some(s) = self.vehicles.get(&m.id) {
                    world.set_mirror_vehicle(m.id, s);
                }
                self.made_vehicles.insert(m.chassis, m.id);
            }
            server_tag::VEHICLES => {
                let n = r.count(12)?;
                for _ in 0..n {
                    let id = r.varint()? as u32;
                    let s = read_state(r)?;
                    world.set_mirror_vehicle(id, &s);
                    self.vehicles.insert(id, s);
                }
            }
            server_tag::END => {
                let n = r.count(1)?;
                for _ in 0..n {
                    let h = r.varint()? as u32;
                    self.poses.remove(&h);
                    self.pose_snaps.remove(&h);
                    self.moving.remove(&h);
                    self.soft_snaps.remove(&h);
                    self.softs_moving.remove(&h);
                    if let Some(id) = self.made_vehicles.remove(&h) {
                        world.remove_mirror_vehicle(id);
                        self.vehicles.remove(&id);
                    }
                    self.pending.retain(|p| p.handle != h);
                    if let Some(oid) = self.handles.remove(&h) {
                        self.of_object.remove(&oid);
                        // (an actor's part goes with its actor)
                        if !world.model_actors.part_of.contains_key(&oid) {
                            world.remove_object(oid);
                        }
                    }
                }
            }
            server_tag::ACTOR_SPAWN => {
                let h = r.varint()? as u32;
                let id = r.text()?;
                let spec = r.json()?;
                let model = spec.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
                if world.model_actors.index_of(&id).is_none() && !model.is_empty() && !world.knows_model(&model) {
                    // (a model this computer lacks: asked of the server, the actor made once it is here)
                    self.want_model(&model);
                    self.waiting.push((model, spec));
                } else if world.model_actors.index_of(&id).is_none() {
                    let out = world.apply_command_here(Command::ModelActor(spec));
                    if let tp_world::CommandOutcome::Refused(why) = out {
                        eprintln!("tp-net: actor {id} not made here: {why}");
                    }
                }
                self.actors.insert(h, id);
            }
            server_tag::ACTOR_REMOVE => {
                let h = r.varint()? as u32;
                self.limp_drawn.remove(&h);
                if let Some(id) = self.actors.remove(&h) {
                    let parts: Vec<ObjectId> = world.model_actors.index_of(&id).map(|i| world.model_actors.list[i].parts.clone()).unwrap_or_default();
                    world.apply_command_here(Command::ModelActor(serde_json::json!({ "type": "actor-remove/v1", "id": id })));
                    for p in parts {
                        if let Some(h) = self.of_object.remove(&p) {
                            self.handles.remove(&h);
                        }
                    }
                }
            }
            server_tag::ACTORS => {
                let n = r.count(30)?;
                for _ in 0..n {
                    let h = r.varint()? as u32;
                    let p = [r.svarint()? as f64 / 1000.0, r.svarint()? as f64 / 1000.0, r.svarint()? as f64 / 1000.0];
                    let yaw = f64::from(r.f32()?);
                    let clip = r.varint()?;
                    let (clip, footing) = ((clip >> 1) as usize, clip & 1 == 1);
                    let time = f64::from(r.f32()?);
                    let speed = f64::from(r.f32()?);
                    let from = r.svarint()? as i32;
                    let (from_time, fade, fade_left) = (f64::from(r.f32()?), f64::from(r.f32()?), f64::from(r.f32()?));
                    let flags = r.u8()?;
                    let riding = if flags & 4 != 0 { Some((r.text()?, r.text()?)) } else { None };
                    let capsule = if flags & 8 != 0 { Some([f64::from(r.f32()?), f64::from(r.f32()?)]) } else { None };
                    let aim = if flags & 16 != 0 { Some([f64::from(r.f32()?), f64::from(r.f32()?)]) } else { None };
                    // (the bones it turns: as before, its spine, neck and head, or those named)
                    if aim.is_some() {
                        let bones = match r.varint()? {
                            0 => self.aim_bones.get(&h).cloned().flatten(),
                            1 => None,
                            n => Some((0..(n - 2).min(64)).map(|_| r.text()).collect::<Result<Vec<_>, _>>()?),
                        };
                        self.aim_bones.insert(h, bones);
                    }
                    let aim_bones = self.aim_bones.get(&h).cloned().flatten();
                    let limbs = if flags & 32 != 0 { [r.varint()?, r.varint()?] } else { [0; 2] };
                    let stance = if flags & 64 != 0 { [r.u8()?, r.u8()?, r.u8()?] } else { [u8::from(flags & 2 == 0), 255, 255] };
                    let cross = if stance[0] == CROSSING { Some(read_cross(r, p)?) } else { None };
                    let vy = if flags & 128 != 0 { r.svarint()? as f64 / 100.0 } else { 0.0 };
                    let s = ActorState {
                        p,
                        yaw,
                        clip,
                        time,
                        speed,
                        ragdoll: flags & 1 != 0,
                        riding,
                        grounded: flags & 2 != 0,
                        stance: Stance { cross, ..stance_of(stance, vy).ok_or(FrameError("a character's stance"))? },
                        footing,
                        capsule,
                        from,
                        from_time,
                        fade,
                        fade_left,
                        aim,
                        aim_bones,
                        limbs,
                    };
                    let Some(id) = self.actors.get(&h).cloned() else { continue };
                    if world.foresees(&id) {
                        // (its own: what it foresaw corrected by the server's root at the step its commands were taken)
                        world.set_mirror_actor(&id, &s);
                        // (the command given before its step c was applied before the server's step at: the server's state after
                        // its step `tick` is the foresight's after step c + (tick - at))
                        if let Some((c, at)) = self.ack {
                            if tick > at && c >= self.snapped_at {
                                world.correct_own_actor(&id, c + (tick - at), DVec3::from_array(s.p));
                            }
                        }
                    } else {
                        let snaps = self.actor_snaps.entry(h).or_default();
                        snaps.retain(|(t, _)| *t < tick);
                        snaps.push_back((tick, s));
                        while snaps.len() > 12 {
                            snaps.pop_front();
                        }
                    }
                }
            }
            server_tag::ENV => {
                let events: Vec<tp_scene::weather::WeatherEvent> = serde_json::from_slice(r.bytes()?).map_err(|_| FrameError("weather"))?;
                let scale = r.f64()?;
                let (some, hour) = (r.bool()?, r.f32()?);
                self.palette_print = Some(u64::from(r.u32()?) | (u64::from(r.u32()?) << 32));
                world.set_weather_events(events);
                world.pace.time_scale = scale;
                world.pace.target_scale = scale;
                world.sun_hour = some.then_some(hour);
            }
            server_tag::EVENTS => {
                let n = r.count(1)?;
                for _ in 0..n {
                    let e: Value = r.json()?;
                    world.push_mirror_event(e);
                }
            }
            server_tag::PLAYERS => {
                let n = r.count(2)?;
                let mut list = Vec::with_capacity(n);
                for _ in 0..n {
                    list.push((r.varint()? as u32, r.text()?));
                }
                self.publics.retain(|h, _| list.iter().any(|(k, _)| k == h));
                self.players = list;
            }
            server_tag::PLAYER_STATES => {
                let n = r.count(2)?;
                for _ in 0..n {
                    let h = r.varint()? as u32;
                    let v = r.json()?;
                    self.publics.insert(h, v);
                }
            }
            server_tag::FIRE => {
                let n = r.count(4)?;
                let mut f = Vec::with_capacity(n);
                for _ in 0..n {
                    f.push(r.f32()?);
                }
                if let Some(m) = world.mirror.as_mut() {
                    m.fires = f;
                }
            }
            server_tag::PARTICLES => {
                let n = r.count(49)?;
                for _ in 0..n {
                    let id = r.varint()? as u32;
                    let mut seg = [0f32; 12];
                    for v in &mut seg {
                        *v = r.f32()?;
                    }
                    self.particles.insert(id, seg);
                }
                let n = r.count(1)?;
                for _ in 0..n {
                    self.particles.remove(&(r.varint()? as u32));
                }
                self.particles_changed = true;
            }
            server_tag::EFFECTS => {
                let n = r.count(33)?;
                for _ in 0..n {
                    let mut c = [0f32; 8];
                    for v in &mut c {
                        *v = r.f32()?;
                    }
                    let t = r.varint()?;
                    let e = tp_physics::DustCloudEvent { position: Vec3::new(c[0], c[1], c[2]), radius: c[3], color: [c[4], c[5], c[6]], opacity: c[7] };
                    world.add_mirror_dust(e, t);
                }
                let n = r.count(13)?;
                for _ in 0..n {
                    let p = Vec3::new(r.f32()?, r.f32()?, r.f32()?);
                    let t = r.varint()?;
                    world.add_mirror_steam(p, t);
                }
            }
            server_tag::WATER => {
                // (the water's commands, applied to this mirror's own water)
                let n = r.count(1)?;
                for _ in 0..n {
                    if let Some(c) = crate::wire::read_command(r, &NoNames)? {
                        world.apply_command_here(c);
                    }
                }
            }
            server_tag::BLASTS => {
                let n = r.count(32)?;
                for _ in 0..n {
                    let (p, radius) = (r.dvec3()?, r.f64()?);
                    if world.blast_notices.len() < 64 {
                        world.blast_notices.push((p, radius, "server".into()));
                    }
                }
            }
            server_tag::ZIP => {
                // (sections deflated: read as if they were there)
                let inner = crate::codec::unpacked(r, 256 << 20)?;
                let mut ir = Reader::new(&inner);
                while !ir.at_end() {
                    let (t, mut s) = ir.section()?;
                    if t == server_tag::ZIP {
                        return Err(FrameError("deflated within deflated"));
                    }
                    self.read_section(t, &mut s, world, tick)?;
                }
            }
            server_tag::REPLIES => {
                let n = r.count(2)?;
                for _ in 0..n {
                    let req = r.varint()?;
                    let why = r.text()?;
                    self.replies.push((req, why));
                }
                if self.replies.len() > 64 {
                    let extra = self.replies.len() - 64;
                    self.replies.drain(..extra);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn want_model(&mut self, id: &str) {
        if !self.asked.contains_key(id) {
            self.asked.insert(id.to_string(), Instant::now());
            self.wanted.push(id.to_string());
        }
    }

    /// Whether this computer has every characters' model the server's game added, those it lacks asked of the server (a game joining
    /// pumps until then before it makes its character).
    pub fn models_ready(&mut self, world: &VoxelWorld) -> bool {
        let missing: Vec<String> =
            self.welcome.as_ref().map(|w| w.models.iter().filter(|m| !world.knows_model(m)).cloned().collect()).unwrap_or_default();
        for m in &missing {
            self.want_model(m);
        }
        missing.is_empty()
    }

    /// The names the server sent bound to the objects this mirror made itself (a scattered one appears with its column); one not found
    /// after 3 s asked whole.
    fn bind_pending(&mut self, world: &mut VoxelWorld) {
        if self.pending.is_empty() {
            return;
        }
        let list = std::mem::take(&mut self.pending);
        for p in list {
            match self.object_named(world, &p.name).filter(|o| !self.of_object.contains_key(o)) {
                Some(oid) => {
                    self.bind(p.handle, oid);
                    world.set_mirror_pose(oid, p.position, p.rotation, DVec3::ZERO, DVec3::ZERO, Some(p.mode));
                    self.apply_last_pose(p.handle, world);
                }
                None if p.since.elapsed().as_secs_f64() > 3.0 => self.need.push(p.handle),
                None => self.pending.push(p),
            }
        }
    }

    fn apply_last_pose(&mut self, h: u32, world: &mut VoxelWorld) {
        let (Some(&oid), Some(l)) = (self.handles.get(&h), self.poses.get(&h)) else { return };
        let p = &l.pose;
        let position = DVec3::new(p.mm[0] as f64, p.mm[1] as f64, p.mm[2] as f64) / 1000.0;
        world.set_mirror_pose(oid, position, DQuat::from_array(p.rotation), p.velocity, p.angular, p.mode.map(mode_of));
    }

    /// The time (s) the states come at and are drawn by, told in place of the machine's: by a test's steps, however long each takes.
    pub fn set_clock(&mut self, seconds: f64) {
        self.clock = Some(seconds);
    }

    fn seconds(&self) -> f64 {
        self.clock.unwrap_or_else(|| self.begun.elapsed().as_secs_f64())
    }

    /// The server's step the others are drawn at (fractional): its step now (the last state's, run on since it came, a few steps at
    /// most) less the interpolation's delay: a state's interval, plus twice the arrivals' spread, plus a step (50 ms on a steady link,
    /// at 30 states a second; 250 ms at most).
    pub fn render_tick(&self, time_scale: f64) -> f64 {
        let Some(at) = self.state_at else { return self.server_tick as f64 };
        let every = self.publish_every as f64;
        let jitter = self.jitter_ms * 0.06;
        let ran = ((self.seconds() - at) * 60.0 * time_scale.max(0.0)).min(2.0 * every + jitter);
        let delay = (every + 2.0 * jitter + 1.0).clamp(every, 15.0);
        self.server_tick as f64 + ran - delay
    }

    /// The server's step now as this player's commands meet it (fractional): its last state's, run on since it came, plus half a
    /// round trip: where the bodies it drives or holds are shown.
    pub fn now_tick(&self, time_scale: f64) -> f64 {
        let Some(at) = self.state_at else { return self.server_tick as f64 };
        let every = self.publish_every as f64;
        let ran = ((self.seconds() - at) * 60.0 * time_scale.max(0.0)).min(2.0 * every + self.jitter_ms * 0.06);
        let half = if self.stats.rtt_ms.is_finite() { (self.stats.rtt_ms * 0.03).min(12.0) } else { 0.0 };
        self.server_tick as f64 + ran + half
    }

    /// The interpolation's delay now (ms).
    pub fn delay_ms(&self) -> f64 {
        let every = self.publish_every as f64;
        (every + 2.0 * self.jitter_ms * 0.06 + 1.0).clamp(every, 15.0) * 1000.0 / 60.0
    }

    /// The bodies and the others' actors drawn at [`Self::render_tick`]: between the two states around it, or carried on along the
    /// last one's velocities (as the server guessed: it sends a body again only when that guess fails).
    fn interpolate(&mut self, world: &mut VoxelWorld) {
        let ticks = [self.render_tick(world.pace.time_scale), self.now_tick(world.pace.time_scale)];
        for (drawn, t) in self.drawn_ticks.iter_mut().zip(ticks) {
            *drawn = onward(*drawn, t);
        }
        let [delayed, now] = self.drawn_ticks;
        self.own_bodies.retain(|_, at| at.elapsed().as_secs_f64() < 2.0);
        // (a vehicle left alone: no control for 2 s)
        if self.driven_at.is_some_and(|t| t.elapsed().as_secs_f64() > 2.0) {
            self.driven_at = None;
            if let Some(h) = self.drive.vehicle.and_then(|id| world.vehicle_ids.iter().position(|&v| v == id)).and_then(|i| self.of_object.get(&world.vehicles[i].id)) {
                self.moving.insert(*h);
            }
            self.drive.drive(None);
        }
        let mut done = Vec::new();
        let driven = self.drive.vehicle.and_then(|id| world.vehicle_ids.iter().position(|&v| v == id)).map(|i| world.vehicles[i].id);
        let driven = driven.and_then(|o| self.of_object.get(&o)).copied();
        for &h in self.moving.iter().filter(|h| Some(**h) != driven) {
            let rt = if self.own_bodies.contains_key(&h) { now } else { delayed };
            let (Some(snaps), Some(&oid)) = (self.pose_snaps.get(&h), self.handles.get(&h)) else { continue };
            let Some(&(t1, last)) = snaps.back() else { continue };
            let mm = |p: &ReadPose| DVec3::new(p.mm[0] as f64, p.mm[1] as f64, p.mm[2] as f64) / 1000.0;
            let (position, rotation, velocity, angular) = match snaps.iter().rposition(|(t, _)| (*t as f64) <= rt) {
                Some(i) if i + 1 < snaps.len() => {
                    let ((ta, a), (tb, b)) = (snaps[i], snaps[i + 1]);
                    let f = ((rt - ta as f64) / (tb - ta) as f64).clamp(0.0, 1.0);
                    let (qa, mut qb) = (DQuat::from_array(a.rotation), DQuat::from_array(b.rotation));
                    if qa.dot(qb) < 0.0 {
                        qb = -qb;
                    }
                    (mm(&a).lerp(mm(&b), f), qa.slerp(qb, f).normalize(), a.velocity.lerp(b.velocity, f), b.angular)
                }
                _ => {
                    // (past the last state: carried on along its velocities, 30 steps at most; before the first: the first)
                    let first = snaps.front().unwrap();
                    if rt < first.0 as f64 {
                        (mm(&first.1), DQuat::from_array(first.1.rotation), first.1.velocity, first.1.angular)
                    } else {
                        let dt = ((rt - t1 as f64).max(0.0)).min(30.0) / 60.0;
                        let dt = if last.sleeping { 0.0 } else { dt };
                        let q = spin_by(last.rotation, last.angular, dt);
                        if dt == 0.0 || (last.velocity == DVec3::ZERO && last.angular == DVec3::ZERO) {
                            done.push(h);
                        }
                        (mm(&last) + last.velocity * dt, DQuat::from_array(q).normalize(), last.velocity, last.angular)
                    }
                }
            };
            world.set_mirror_pose(oid, position, rotation, velocity, angular, None);
            if let Some(m) = world.mirror.as_mut() {
                m.at_frame.insert(oid);
            }
        }
        for h in done {
            self.moving.remove(&h);
        }
        self.interpolate_softs(world, delayed, now);
        self.interpolate_fluid(world, delayed);
        // (the vehicle driven where the controls given now will find it, then every vehicle's wheels, parts and riders on it)
        let here = world.tick as f64 + (world.pace.accumulator / tp_world::FIXED_DT).clamp(0.0, 1.0);
        let dt = (self.drawn_at.replace(here).map_or(0.0, |t| here - t) * tp_world::FIXED_DT).clamp(0.0, 0.25);
        self.foresee_driven(world, driven, now, dt);
        let states = &self.vehicles;
        world.pose_mirror_vehicles(dt, |id| states.get(&id).cloned());
        for (h, snaps) in &self.actor_snaps {
            let Some(id) = self.actors.get(h) else { continue };
            let Some(s) = interpolated_actor(snaps, delayed) else { continue };
            world.set_mirror_actor(id, &s);
        }
        // (a body or a limb gone limp: its parts where their poses say, which may have come, at rest, while its clips still posed them)
        let mut limp: Vec<u32> = Vec::new();
        for (h, id) in &self.actors {
            let Some(i) = world.model_actors.index_of(id) else { continue };
            let a = &world.model_actors.list[i];
            let limbs = a.limp.iter().take(64).enumerate().fold(0u64, |m, (k, l)| m | (u64::from(*l) << k));
            if self.limp_drawn.insert(*h, (a.ragdoll, limbs)) != Some((a.ragdoll, limbs)) && (a.ragdoll || limbs != 0) {
                limp.extend(a.parts.iter().filter_map(|p| self.of_object.get(p)).filter(|h| self.pose_snaps.contains_key(h)));
            }
        }
        for h in limp {
            self.apply_last_pose(h, world);
            self.moving.insert(h);
        }
    }

    /// The liquid of particles between the two states around the step the others are drawn at, thirty times a second while it moves.
    fn interpolate_fluid(&mut self, world: &mut VoxelWorld, delayed: f64) {
        let Some(at) = self.fluid_drawn else { return };
        let Some((_, end)) = self.fluid.back() else { return };
        // (its states come every 6 steps: drawn as many behind the bodies)
        let rt = delayed - 3.0 * self.publish_every as f64;
        if (rt - at).abs() < 2.0 {
            return;
        }
        let m = |v: i32| f64::from(v) / 1000.0;
        let (a, b) = match self.fluid.iter().rposition(|(t, _)| (*t as f64) <= rt) {
            Some(i) if i + 1 < self.fluid.len() => (&self.fluid[i], &self.fluid[i + 1]),
            Some(_) => {
                world.set_mirror_fluid(end.iter().map(|p| p.map(m)));
                self.fluid_drawn = None;
                return;
            }
            None => return,
        };
        self.fluid_drawn = Some(rt);
        let from = a.0.max(b.0.saturating_sub(4 * self.publish_every)) as f64;
        let f = ((rt - from) / (b.0 as f64 - from).max(1.0)).clamp(0.0, 1.0);
        if a.1.len() != b.1.len() {
            return world.set_mirror_fluid(if f < 0.5 { &a.1 } else { &b.1 }.iter().map(|p| p.map(m)));
        }
        world.set_mirror_fluid(a.1.iter().zip(&b.1).map(|(p, q)| std::array::from_fn(|k| m(p[k]) + (m(q[k]) - m(p[k])) * f)));
    }

    /// This mirror's caves' water against the server's, once a second: one at another level at two looks in a row (3 cm) is set to it; one not
    /// found here at three (closed since, nothing feeds it) is made, once its column is there.
    fn compare_caves(&mut self, world: &mut VoxelWorld) {
        if self.loose_water || self.caves.is_empty() || world.tick < self.caves_looked + 60 && world.tick >= self.caves_looked {
            return;
        }
        self.caves_looked = world.tick;
        let (o, cell) = (world.water.origin, world.water.config.cell);
        let mut set = Vec::new();
        for c in &self.caves {
            let at = world.terrain.col_coords(o.x + (f64::from(c.cell[0]) + 0.5) * cell, o.z + (f64::from(c.cell[2]) + 0.5) * cell);
            if !world.terrain.columns.contains_key(&at) {
                continue;
            }
            let needs = match world.water.pockets.owner(c.cell[0], c.cell[1], c.cell[2]) {
                Some(p) if p.flooded || (p.level.max(f64::from(c.cell[1])) - c.level).abs() * cell < 0.03 => 0,
                Some(_) => 2,
                None => 3,
            };
            if needs == 0 {
                self.caves_off.remove(&c.cell);
                continue;
            }
            let looks = self.caves_off.entry(c.cell).or_default();
            *looks += 1;
            if *looks >= needs {
                *looks = 0;
                set.push(*c);
            }
        }
        world.set_cave_waters(&set);
    }

    /// This mirror's water against the server's sums, every second: a tile that strayed at two looks in a row (a flood runs a little
    /// sooner or later there), or that this mirror lacks, asked for, the nearest first, again after 3 s at most.
    fn compare_water(&mut self, world: &VoxelWorld) {
        if self.loose_water || self.water_sums.is_empty() || world.tick < self.water_looked + 60 && world.tick >= self.water_looked {
            return;
        }
        self.water_looked = world.tick;
        let mut asks: Vec<(f64, (bool, i32, i32))> = Vec::new();
        for (&k, sum) in &self.water_sums {
            let layer = if k.0 { &world.lava } else { &world.water };
            let cell = layer.config.cell;
            let mine = layer.tiles.get(&(k.1, k.2));
            let (m, there) = (mine.map_or([0, 0], |t| tp_physics::ShallowWater::tile_sum(t, cell)), mine.is_some());
            let (dm, dw) = (m[0].abs_diff(sum[0]), m[1].abs_diff(sum[1]));
            let off = dm > 12 + sum[0] / 10 || (dw > 48 && dm > 3);
            if !off {
                self.water_off.remove(&k);
                continue;
            }
            let e = self.water_off.entry(k).or_default();
            e.0 = e.0.saturating_add(1);
            if (e.0 >= 2 || !there) && e.1.is_none_or(|t| world.tick >= t + 180) {
                let side = cell * 16.0;
                let (x, z) = (layer.origin.x + (f64::from(k.1) + 0.5) * side, layer.origin.z + (f64::from(k.2) + 0.5) * side);
                asks.push(((world.focus.x - x).powi(2) + (world.focus.z - z).powi(2), k));
            }
        }
        asks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, k) in asks.into_iter().take(64) {
            if let Some(e) = self.water_off.get_mut(&k) {
                e.1 = Some(world.tick);
            }
            self.water_ask.push(k);
        }
    }

    /// The soft objects' lattices between the two states around the step they are drawn at (a held one at the server's now).
    fn interpolate_softs(&mut self, world: &mut VoxelWorld, delayed: f64, now: f64) {
        let mut done = Vec::new();
        for &h in &self.softs_moving {
            let (Some(&oid), Some(snaps)) = (self.handles.get(&h), self.soft_snaps.get(&h)) else { continue };
            let rt = if self.own_bodies.contains_key(&h) { now } else { delayed };
            let Some(last) = snaps.back() else { continue };
            let off = match snaps.iter().rposition(|(t, _)| (*t as f64) <= rt) {
                Some(i) if i + 1 < snaps.len() => {
                    let ((ta, a), (tb, b)) = (&snaps[i], &snaps[i + 1]);
                    // (a lattice that was still between two states far apart: it moved in the last interval alone)
                    let from = (*ta).max(tb.saturating_sub(2 * self.publish_every)) as f64;
                    let f = ((rt - from) / (*tb as f64 - from).max(1.0)).clamp(0.0, 1.0) as f32;
                    a.iter().zip(b).map(|(x, y)| x + (y - x) * f).collect()
                }
                Some(_) => {
                    done.push(h);
                    last.1.clone()
                }
                None => snaps[0].1.clone(),
            };
            world.set_mirror_lattice(oid, &off);
        }
        for h in done {
            self.softs_moving.remove(&h);
        }
    }

    /// The driven vehicle's chassis (handle `driven`) posed where the server will have it when the controls given now reach it: from its
    /// last pose heard, the controls given since ([`DriveForesight`]); `now`: the server's step now ([`Self::now_tick`]).
    fn foresee_driven(&mut self, world: &mut VoxelWorld, driven: Option<u32>, now: f64, dt: f64) {
        let (Some(h), Some(id)) = (driven, self.drive.vehicle) else { return };
        let (Some(&oid), Some(&(tick, p))) = (self.handles.get(&h), self.pose_snaps.get(&h).and_then(|s| s.back())) else { return };
        let Some(v) = world.vehicle_ids.iter().position(|&v| v == id).map(|i| &world.vehicles[i]) else { return };
        let Some(o) = world.objects.get(oid) else { return };
        let half = o.volume.dims.as_dvec3() * 0.005;
        let q = DQuat::from_array(p.rotation);
        let corner = DVec3::new(p.mm[0] as f64, p.mm[1] as f64, p.mm[2] as f64) / 1000.0;
        let held = self.vehicles.get(&id).map(|s| s.controls).unwrap_or_default();
        let motion = if p.sleeping {
            Motion { centre: corner + q * half, rotation: q, velocity: DVec3::ZERO, spin: DVec3::ZERO }
        } else {
            Motion { centre: corner + q * half, rotation: q, velocity: p.velocity, spin: p.angular }
        };
        // (the server's step a command is applied at less this mirror's it was given at: its last acknowledged; before one, half a round
        // trip and the schedule's two steps of room)
        let here = world.tick as f64 + (world.pace.accumulator / tp_world::FIXED_DT).clamp(0.0, 1.0);
        let lag = match self.ack.filter(|a| a.0 >= self.snapped_at) {
            Some((given, at)) => at as f64 - given as f64,
            None => now + self.stats.rtt_ms.min(400.0) * 0.03 + 2.0 - here,
        };
        let statics = &world.static_matter;
        let cut = |a: DVec3, b: DVec3| -> f64 {
            let way = b - a;
            let l = way.length();
            if l < 0.01 {
                return 1.0;
            }
            let mut c = statics.cursor();
            c.prepare(a.min(b) - DVec3::splat(0.1), a.max(b) + DVec3::splat(0.1), true, |_| false, false);
            c.ray(a, way / l, l, false).map_or(1.0, |h| (h.t - 0.05).max(0.0) / l)
        };
        let m = self.drive.pose(&v.spec, Heard { tick, motion, held }, here + lag, lag, dt, &cut);
        world.set_mirror_pose(oid, m.centre - m.rotation * half, m.rotation, m.velocity, m.spin, None);
        if let Some(l) = world.mirror.as_mut() {
            l.at_frame.insert(oid);
        }
    }

    /// The game's commands, actions and points of interest sent (one frame), a ping every 2 s, the objects to send whole.
    fn send(&mut self, world: &mut VoxelWorld, all: bool) {
        let commands = world.take_outbox();
        let actions = world.take_mirror_actions();
        if !all && commands.is_empty() && actions.is_empty() {
            return;
        }
        let mut w = Writer::with_capacity(256);
        Header { kind: kind::CLIENT, flags: 0, number: 0, tick: world.tick as u32 }.write(&mut w);
        // (the bodies its commands drive: shown where the server has them now)
        for (given, c) in &commands {
            let mut mark = |oid: ObjectId| {
                if let Some(&h) = self.of_object.get(&oid) {
                    self.own_bodies.insert(h, Instant::now());
                    self.moving.insert(h);
                }
            };
            match c {
                // (the vehicle it drives: foreseen; the controls left out of a command keep their value)
                Command::Vehicle { vehicle_id, command } => {
                    self.drive.drive(Some(*vehicle_id));
                    let mut k = self.drive.last();
                    for (x, slot) in [
                        (command.throttle, &mut k.throttle),
                        (command.brake, &mut k.brake),
                        (command.steer, &mut k.steer),
                        (command.pitch, &mut k.pitch),
                        (command.roll, &mut k.roll),
                        (command.yaw, &mut k.yaw),
                    ] {
                        *slot = x.unwrap_or(*slot);
                    }
                    self.drive.give(*given, k);
                    self.driven_at = Some(Instant::now());
                }
                Command::VehicleDrive { vehicle_id, controls } => {
                    self.drive.drive(Some(*vehicle_id));
                    self.drive.give(*given, *controls);
                    self.driven_at = Some(Instant::now());
                }
                Command::GrabStart { object, .. } => mark(*object),
                Command::GrabMove { .. } => {
                    let held: Vec<u32> = self.own_bodies.keys().copied().collect();
                    for h in held {
                        self.own_bodies.insert(h, Instant::now());
                    }
                }
                _ => {}
            }
        }
        if !commands.is_empty() {
            let of = &self.of_object;
            let refs = |oid: ObjectId| -> Option<ObjRef> {
                if let Some(h) = of.get(&oid) {
                    return Some(ObjRef::Handle(*h));
                }
                world.objects.get(oid).map(|o| ObjRef::Name(o.name.clone()))
            };
            let at = w.open(client_tag::COMMANDS);
            let mut n = 0u64;
            let mut body = Writer::with_capacity(256);
            for (given, c) in &commands {
                let mut one = Writer::with_capacity(64);
                if write_command(&mut one, c, &refs) {
                    body.varint(self.next_request);
                    self.next_request += 1;
                    body.varint(*given);
                    body.bytes(&one.buf);
                    n += 1;
                }
            }
            w.varint(n);
            w.raw(&body.buf);
            w.close(at);
        }
        if !actions.is_empty() {
            w.section(client_tag::ACTIONS, |w| {
                w.varint(actions.len() as u64);
                for a in &actions {
                    w.text(&a.name);
                    w.json(&a.data);
                    w.varint(a.tick);
                }
            });
        }
        if !self.public_sent {
            self.public_sent = true;
            let v = self.public.clone();
            w.section(client_tag::PUBLIC, |w| w.json(&v));
        }
        if !self.kept_sent {
            self.kept_sent = true;
            let v = self.kept.clone();
            w.section(client_tag::KEEP, |w| w.json(&v));
        }
        if all {
            w.section(client_tag::FOCUS, |w| {
                w.varint(1);
                w.dvec3(world.focus);
            });
        }
        if !self.water_ask.is_empty() {
            let asks = std::mem::take(&mut self.water_ask);
            w.section(client_tag::WATER_ASK, |w| {
                w.varint(asks.len() as u64);
                for (lava, tx, tz) in asks {
                    w.bool(lava);
                    w.svarint(i64::from(tx));
                    w.svarint(i64::from(tz));
                }
            });
        }
        if !self.wanted.is_empty() {
            let wanted = std::mem::take(&mut self.wanted);
            w.section(client_tag::MODELS, |w| {
                w.varint(wanted.len() as u64);
                for m in &wanted {
                    w.text(m);
                }
            });
        }
        if !self.need.is_empty() {
            let need = std::mem::take(&mut self.need);
            w.section(client_tag::NEED, |w| {
                w.varint(need.len() as u64);
                for h in need {
                    w.varint(u64::from(h));
                }
            });
        }
        let frame = w.take();
        self.stats.bytes_out += frame.len() as u64;
        self.conn.send(frame);
        if all && self.last_ping.is_none_or(|t| t.elapsed().as_secs_f64() > 2.0) {
            let ping = single(kind::PING, world.tick, |w| w.f64(0.0));
            self.stats.bytes_out += ping.len() as u64;
            self.conn.send(ping);
            self.pinged = Some(Instant::now());
            self.last_ping = self.pinged;
        }
    }

    /// The server's step a command is applied at less this mirror's step it was given at, as last acknowledged (`None`: none yet).
    pub fn command_lag(&self) -> Option<f64> {
        self.ack.filter(|a| a.0 >= self.snapped_at).map(|(given, at)| at as f64 - given as f64)
    }

    /// This player's public state (the game's: its tool in hand, a gesture): sent to the others when it changes.
    pub fn set_public(&mut self, v: Value) {
        if v != self.public {
            self.public = v;
            self.public_sent = false;
        }
    }

    /// What its game keeps with this player on the server (its inventory, 64 KB at most), given back when it returns (`Welcome::kept`).
    pub fn keep(&mut self, v: Value) {
        if v != self.kept {
            self.kept = v;
            self.kept_sent = false;
        }
    }

    /// This player's handle (its number in the game; 0 before its welcome).
    pub fn me(&self) -> u32 {
        self.welcome.as_ref().map_or(0, |w| w.handle)
    }

    /// The handle of object `oid` of this mirror (an object the server sent or named).
    pub fn handle_of(&self, oid: ObjectId) -> Option<u32> {
        self.of_object.get(&oid).copied()
    }

    /// The object bound to handle `h`.
    pub fn object_of(&self, h: u32) -> Option<ObjectId> {
        self.handles.get(&h).copied()
    }

    /// Closed (leaving the world).
    pub fn close(&mut self) {
        self.conn.close("leaving");
    }
}

/// The names of a command that has none of a player's (the water's).
pub(crate) struct NoNames;

impl crate::wire::WireNames for NoNames {
    fn object(&self, _: &ObjRef) -> Option<ObjectId> {
        None
    }
    fn made(&self, n: &str) -> String {
        n.to_string()
    }
    fn named(&self, n: &str) -> String {
        n.to_string()
    }
}

/// A crater of the terrain's generator (how many numbers, them).
pub(crate) fn read_crater(r: &mut Reader) -> Read<tp_scene::Crater> {
    let k = r.u8()? as usize;
    let mut a = [0.0f64; 15];
    for v in a.iter_mut().take(k.min(15)) {
        *v = r.f64()?;
    }
    Ok(match k {
        5 => tp_scene::Crater::Sphere(a[..5].try_into().unwrap()),
        11 => tp_scene::Crater::Upright(a[..11].try_into().unwrap()),
        15 => tp_scene::Crater::Oriented(a),
        _ => return Err(FrameError("crater")),
    })
}

fn read_bricks(r: &mut Reader) -> Read<Vec<(BrickKey, Vec<u8>)>> {
    let n = r.count(2)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let k = BrickKey(r.varint()? as u32);
        out.push((k, r.bytes()?.to_vec()));
    }
    Ok(out)
}

fn put_bricks(v: &mut SparseVolume, bricks: &[(BrickKey, Vec<u8>)]) {
    for (k, runs) in bricks {
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        tp_voxel::decode_brick_rle(runs, &mut cells);
        if cells.iter().all(|&c| c == cells[0]) {
            if cells[0] != 0 {
                v.set_uniform(*k, cells[0]);
            }
        } else {
            v.replace_brick_cells(*k, cells, None);
        }
    }
}

/// An actor's state at server step `rt` from its states received: its root and heading between the two around it, its clips' times
/// run on from the earlier (its clip, its fade, its limpness that one's); past the last, the last carried on at its clips' pace.
fn interpolated_actor(snaps: &VecDeque<(u64, ActorState)>, rt: f64) -> Option<ActorState> {
    let (t_last, last) = snaps.back()?;
    let i = snaps.iter().rposition(|(t, _)| (*t as f64) <= rt);
    let (ta, a, next) = match i {
        Some(i) => (snaps[i].0, &snaps[i].1, snaps.get(i + 1)),
        None => (snaps.front()?.0, &snaps.front()?.1, None),
    };
    let mut s = a.clone();
    let dt = ((rt - ta as f64).max(0.0) / 60.0).min(0.5);
    s.time += dt * a.speed;
    if a.fade_left > 0.0 {
        s.from_time += dt * a.speed;
        s.fade_left = (a.fade_left - dt).max(0.0);
    }
    if let Some((tb, b)) = next {
        let f = ((rt - ta as f64) / (*tb - ta) as f64).clamp(0.0, 1.0);
        for k in 0..3 {
            s.p[k] = a.p[k] + (b.p[k] - a.p[k]) * f;
        }
        let turn = ((b.yaw - a.yaw + 540.0) % 360.0) - 180.0;
        s.yaw = (a.yaw + turn * f + 360.0) % 360.0;
    } else if rt > *t_last as f64 && !last.ragdoll {
        s = last.clone();
        let dt = ((rt - *t_last as f64) / 60.0).min(0.5);
        s.time += dt * last.speed;
    }
    Some(s)
}
