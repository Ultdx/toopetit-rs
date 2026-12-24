//! The protocol (`protocol.ts`): one transport message = one frame, an 8-byte header then sections `[tag u8][length varint][content]`;
//! an unknown tag is skipped, tags 128 to 255 are the game's. The numbers of a server and its clients: one table of defaults
//! ([`NetLimits`]), every one an option.

use glam::DVec3;
use tp_physics::{Cross, Gesture, Medium};
use tp_world::model_actors::Stance;

use crate::codec::{Read, Reader, Writer};

/// Bumped by any change of the frames, the sections or their contents.
pub const PROTOCOL_VERSION: u32 = 8;

/// A character's stance off the ground in three bytes: where it is, the way out of its wall (turns of 1/255, 255: none), how far it is over its
/// ledge (1/254, 255: none).
pub fn stance_bytes(s: &Stance) -> [u8; 3] {
    let medium = match s.medium {
        Medium::Ground => 0,
        Medium::Air => 1,
        Medium::Climbing => 2,
        Medium::Hoisting => 3,
        Medium::Swimming => 4,
        Medium::Diving => 5,
        Medium::Crossing => CROSSING,
    };
    let wall = s.wall.map_or(255, |[x, z]| ((x.atan2(z) / std::f64::consts::TAU).rem_euclid(1.0) * 255.0).round() as u64 % 255) as u8;
    [medium, wall, s.hoist.map_or(255, |h| (h.clamp(0.0, 1.0) * 254.0).round() as u8)]
}

/// The stance those bytes tell, going up at `vy`; none for a medium this version does not know.
pub fn stance_of([medium, wall, hoist]: [u8; 3], vy: f64) -> Option<Stance> {
    let medium = [Medium::Ground, Medium::Air, Medium::Climbing, Medium::Hoisting, Medium::Swimming, Medium::Diving, Medium::Crossing].get(medium as usize).copied()?;
    let wall = (wall != 255).then(|| (f64::from(wall) / 255.0 * std::f64::consts::TAU).sin_cos()).map(|(x, z)| [x, z]);
    Some(Stance { medium, wall, hoist: (hoist != 255).then(|| f64::from(hoist) / 254.0), vy, cross: None })
}

/// The medium of one that goes over something, what it goes over told after its stance.
pub const CROSSING: u8 = 6;

/// What a character goes over, told with each of its states while it does (22 to 30 bytes): where it began (mm), its way, the rest to the millimetre. How far it
/// is, is told by where it is. The leg that goes first is in the first byte (0: not known), over the gesture.
pub fn write_cross(w: &mut Writer, c: &Cross) {
    w.u8(u8::from(c.gesture == Gesture::StepOver) | (c.first.map_or(0, |leg| leg + 1) << 1));
    c.from.to_array().iter().for_each(|v| w.svarint((v * 1000.0).round() as i64));
    w.f32(c.dir[0].atan2(c.dir[1]) as f32);
    [c.face, c.thick, c.long, c.high, c.lands, c.pace].iter().for_each(|v| w.svarint((v * 1000.0).round() as i64));
}

/// That told, by one whose feet are at `p`.
pub fn read_cross(r: &mut Reader, p: [f64; 3]) -> Read<Cross> {
    let b = r.u8()?;
    let gesture = if b & 1 == 0 { Gesture::Stride } else { Gesture::StepOver };
    // (two legs: a third is no one's)
    let first = (b >> 1).checked_sub(1).filter(|leg| *leg < 2);
    let mut m = || -> Read<f64> { Ok(r.svarint()? as f64 / 1000.0) };
    let from = DVec3::new(m()?, m()?, m()?);
    let (x, z) = f64::from(r.f32()?).sin_cos();
    let mut m = || -> Read<f64> { Ok(r.svarint()? as f64 / 1000.0) };
    let mut c = Cross { gesture, from, dir: [x, z], face: m()?, thick: m()?, long: m()?, high: m()?, lands: m()?, pace: m()?, gone: 0.0, first };
    c.gone = ((p[0] - from.x) * x + (p[2] - from.z) * z).clamp(0.0, c.long);
    Ok(c)
}
pub const HEADER_BYTES: usize = 8;
/// The largest frame a server takes from a client (bytes).
pub const CLIENT_FRAME_MOST: usize = 1 << 20;
/// The frames of a client a server holds before it reads them, at most (bytes, one frame over it).
pub const CLIENT_WAITING_MOST: usize = 4 << 20;
/// What a frame that waits counts for besides its bytes.
pub const FRAME_WAITING: usize = 64;

/// Frame kinds (header byte 0).
pub mod kind {
    /// server → client: a state of the world (its tick: the server's step)
    pub const STATE: u8 = 1;
    /// the answer to hello: the player, the world, its step
    pub const WELCOME: u8 = 3;
    /// hello refused (version, a full world, a scene the client lacks): its reason, then the connection closes
    pub const REFUSED: u8 = 4;
    /// the answer to a ping
    pub const PONG: u8 = 5;
    /// client → server: the protocol's version, the player's profile, the scene it holds
    pub const HELLO: u8 = 16;
    /// commands, focus, actions, game messages (its tick: the step the client showed)
    pub const CLIENT: u8 = 17;
    pub const PING: u8 = 18;
}

/// A state's flags (header byte 1).
pub mod flag {
    /// nothing reliable is left waiting for this client: it has the world as it is
    pub const CAUGHT_UP: u8 = 1;
}

/// Sections of the server's frames.
pub mod server_tag {
    /// craters added to the terrain's generator, in order (`Crater`'s numbers)
    pub const CRATERS: u8 = 1;
    /// a column's edited bricks (runs)
    pub const BRICKS: u8 = 2;
    /// an object the server made, whole: its handle, name, mode, pose, bricks
    pub const OBJECT: u8 = 3;
    /// handle → name of an object the client makes itself (a scene's, a scattered one, an actor's part)
    pub const NAMES: u8 = 4;
    /// an object's changed bricks
    pub const OBJECT_BRICKS: u8 = 5;
    /// the poses of bodies, quantized, chosen per client by priority (latest value)
    pub const POSES: u8 = 6;
    /// handles of objects gone
    pub const END: u8 = 7;
    /// an actor made (its handle, id and spec) or taken away
    pub const ACTOR_SPAWN: u8 = 8;
    pub const ACTOR_REMOVE: u8 = 9;
    /// the actors' state (latest value): root, heading, clip, limpness, riding, ground
    pub const ACTORS: u8 = 10;
    /// the weather's events, the time scale
    pub const ENV: u8 = 11;
    /// the rules' events (to all, and to this player)
    pub const EVENTS: u8 = 12;
    /// the players of the world: arrivals and departures
    pub const PLAYERS: u8 = 13;
    /// the burning bricks (latest value)
    pub const FIRE: u8 = 14;
    /// the grains and debris in flight (latest value)
    pub const PARTICLES: u8 = 15;
    /// dust clouds and steam raised
    pub const EFFECTS: u8 = 16;
    /// answers to the client's commands that were refused
    pub const REPLIES: u8 = 17;
    /// a regional object's edited bricks, whole (a construction: how to make it first)
    pub const REGIONAL: u8 = 18;
    /// a regional object's edited bricks changed
    pub const REGIONAL_BRICKS: u8 = 19;
    /// the client's last frame taken (the step it showed) and the server's step it was taken before: its foresight corrected so
    pub const ACK: u8 = 20;
    /// the players' public states (the tool in hand, a gesture: the game's)
    pub const PLAYER_STATES: u8 = 21;
    /// the water's commands (each client flows its own water: the same pours, the same sources)
    pub const WATER: u8 = 22;
    /// the blasts the others set off (their flash and shake)
    pub const BLASTS: u8 = 23;
    /// sections deflated (a large piece: bricks, an object whole), read as if they were there
    pub const ZIP: u8 = 24;
    /// the server's palette beyond the built-in entries, when it grew past the scene's (before any object that uses it)
    pub const PALETTE: u8 = 25;
    /// a vehicle the world made while it runs (`vehicles.rs`: its number, chassis, spec, parts; its objects sent before)
    pub const VEHICLE: u8 = 26;
    /// the vehicles' state besides their chassis' pose (controls, wheels, riders), when it changed
    pub const VEHICLES: u8 = 27;
    /// a characters' model the client asked for (its id, its ragdoll, its data as a scene holds it)
    pub const MODEL: u8 = 28;
    /// the soft objects' lattices (each node's displacement from its rest, in quarters of a millimetre), when they changed
    pub const SOFT: u8 = 29;
    /// the water's and the lava's tiles summed up and the basins' levels, when they changed (each second): a client whose own water
    /// strays from them asks for the tiles
    pub const WATER_SUMS: u8 = 30;
    /// tiles of water or lava a client asked for: their columns' depths
    pub const WATER_TILES: u8 = 31;
    /// the liquid made of particles (a vase's, a barrel's) while it moves: each particle's place, mm
    pub const FLUID: u8 = 32;
    /// the scene's objects, its scattered objects and its actors that are no more (by name): a client makes them itself
    pub const GONE: u8 = 33;
    /// the caves' water, all of them when one changed (a cell of each, its level and volume, what feeds it)
    pub const CAVES: u8 = 34;
    /// what an object sent whole just before is painted with (a piece of a model whose palette is its own): its handle, the model, the part of
    /// it (0: the whole), the cell its corner is
    pub const PAINT: u8 = 35;
    /// the game's messages (128 to 255)
    pub const GAME: u8 = 128;
}

/// Sections of the client's frames.
pub mod client_tag {
    /// engine commands with their request numbers
    pub const COMMANDS: u8 = 1;
    /// the client's points of interest (its camera, its character)
    pub const FOCUS: u8 = 2;
    /// the game's actions for the rules (`StepAction`)
    pub const ACTIONS: u8 = 3;
    /// objects whose name the client could not bind: sent whole
    pub const NEED: u8 = 4;
    /// the player's public state (the game's: the tool in hand, a gesture), when it changed
    pub const PUBLIC: u8 = 5;
    /// characters' models the client's computer lacks: sent whole
    pub const MODELS: u8 = 6;
    /// tiles of water or lava where the client's own strayed from the server's
    pub const WATER_ASK: u8 = 7;
    /// what the player's game keeps with it (its inventory…), given back when it returns
    pub const KEEP: u8 = 8;
    pub const GAME: u8 = 128;
}

/// A frame's header: kind, flags, number (a frame counter, kept for an unreliable transport), tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Header {
    pub kind: u8,
    pub flags: u8,
    pub number: u16,
    pub tick: u32,
}

impl Header {
    pub fn write(&self, w: &mut Writer) {
        w.u8(self.kind);
        w.u8(self.flags);
        w.u16(self.number);
        w.u32(self.tick);
    }
    pub fn read(r: &mut Reader) -> Read<Self> {
        Ok(Self { kind: r.u8()?, flags: r.u8()?, number: r.u16()?, tick: r.u32()? })
    }
}

/// The limits and rates of a server and its clients, one table (`NetLimits`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetLimits {
    /// bytes a second a client is sent at most (its reliable queue waits beyond; the latest values always go)
    pub bytes_per_client: f64,
    /// a frame's size at most, but a reliable piece which is never cut (bytes)
    pub frame_most: usize,
    /// commands a second a player may send (more are refused)
    pub commands_per_second: f64,
    /// the longest side (m) of the matter one command of a player may change or make (`Command::span_m`; a larger one is refused)
    pub edit_most_m: f64,
    /// fires a client is told of per state at most: those of its surroundings, thinned evenly beyond
    pub fires_per_state: usize,
    /// bytes a connection may hold written and not gone before the next state waits (the latest values are made again)
    pub buffered_most: usize,
    /// bytes a client may have waiting in its reliable queue before it is dropped (too slow)
    pub queue_most: usize,
    /// poses a client is sent per state at most (beyond, by priority)
    pub poses_per_state: usize,
    /// a body nearer than this (m) is sent at every state; farther, less often
    pub pose_near: f64,
    /// a client's frame at most (bytes)
    pub client_frame_most: usize,
    /// a connection that has not said its hello by then (s) is closed
    pub hello_s: f64,
    /// players in a world at most
    pub players_most: usize,
    /// steps between two states sent (2: 30 states a second)
    pub publish_every: u64,
    /// states between two sends of the terrain's changed bricks (a brick written again and again, grains landing on it, sent once)
    pub bricks_every: u64,
    /// large reliable pieces (bricks, objects whole) deflated when that saves a tenth
    pub compress: bool,
    /// dead reckoning: steps a client carries a body along its velocities at most, and how far off (mm, rad) before it is sent
    pub reckon_steps: u64,
    pub reckon_mm: f64,
    pub reckon_angle: f64,
    /// the objects and edited columns a client is first sent: within this distance (m) of its points of interest
    pub interest_m: f64,
    /// what shows from afar is sent farther: an object to `seen_per_m` times its size, a column by its edited bricks, once it is quiet; to
    /// this distance (m) at most
    pub seen_m: f64,
    pub seen_per_m: f64,
    /// ms between two pings of a client
    pub ping_ms: f64,
}

impl Default for NetLimits {
    fn default() -> Self {
        Self {
            bytes_per_client: 512_000.0,
            frame_most: 16_384,
            commands_per_second: 480.0,
            edit_most_m: 8.0,
            fires_per_state: 256,
            buffered_most: 256 << 10,
            queue_most: 64 << 20,
            poses_per_state: 512,
            pose_near: 24.0,
            client_frame_most: CLIENT_FRAME_MOST,
            hello_s: 10.0,
            players_most: 64,
            publish_every: 2,
            bricks_every: 4,
            compress: true,
            reckon_steps: 30,
            reckon_mm: 1.0,
            reckon_angle: 0.002,
            interest_m: 160.0,
            seen_m: 900.0,
            seen_per_m: 200.0,
            ping_ms: 2000.0,
        }
    }
}

/// What a client says first (`Hello`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Hello {
    pub version: u32,
    /// the nickname it asks for (cleaned by the server)
    pub nickname: String,
    /// the scene it means to play (its id): refused when it is not the server's
    pub scene: Option<String>,
    /// what this player is known again by (a secret its computer keeps, random; empty: a guest)
    pub token: String,
}

impl Hello {
    pub fn write(&self, w: &mut Writer) {
        w.varint(u64::from(self.version));
        w.text(&self.nickname);
        w.bool(self.scene.is_some());
        if let Some(s) = &self.scene {
            w.text(s);
        }
        w.text(&self.token);
    }
    pub fn read(r: &mut Reader) -> Read<Self> {
        let version = r.varint()? as u32;
        let nickname = r.text()?;
        let scene = if r.bool()? { Some(r.text()?) } else { None };
        // (an older client's ends there: refused by its version, not by its frame)
        let token = if r.at_end() { String::new() } else { r.text()? };
        Ok(Self { version, nickname, scene, token })
    }
}

/// What the server answers (`Welcome`): the player's handle and id, the world's scene and seed and step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Welcome {
    pub handle: u32,
    pub player: String,
    pub nickname: String,
    pub scene: String,
    pub seed: i32,
    pub tick: u64,
    pub publish_every: u64,
    /// The characters' models the server's game added to its world (`ACTOR_TOOL_MODELS`' ids, in their order): a client adds the
    /// same, in the same order, before its game starts (their palettes grow alike).
    pub models: Vec<String>,
    /// Where the server has it start (its feet, m; its heading, degrees): a clear place apart from the others, or where it left.
    pub spawn: Option<([f64; 3], f64)>,
    /// Whether the server knew it, and what its game kept with it (`NetClient::keep`).
    pub returning: bool,
    pub kept: serde_json::Value,
}

impl Welcome {
    pub fn write(&self, w: &mut Writer) {
        w.varint(u64::from(self.handle));
        w.text(&self.player);
        w.text(&self.nickname);
        w.text(&self.scene);
        w.svarint(i64::from(self.seed));
        w.varint(self.tick);
        w.varint(self.publish_every);
        w.varint(self.models.len() as u64);
        for m in &self.models {
            w.text(m);
        }
        w.bool(self.spawn.is_some());
        let (p, yaw) = self.spawn.unwrap_or_default();
        p.iter().for_each(|v| w.f64(*v));
        w.f64(yaw);
        w.bool(self.returning);
        w.json(&self.kept);
    }
    pub fn read(r: &mut Reader) -> Read<Self> {
        Ok(Self {
            handle: r.varint()? as u32,
            player: r.text()?,
            nickname: r.text()?,
            scene: r.text()?,
            seed: r.svarint()? as i32,
            tick: r.varint()?,
            publish_every: r.varint()?.max(1),
            models: {
                let n = r.count(1)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(r.text()?);
                }
                v
            },
            spawn: {
                let some = r.bool()?;
                let s = ([r.f64()?, r.f64()?, r.f64()?], r.f64()?);
                some.then_some(s)
            },
            returning: r.bool()?,
            kept: r.json()?,
        })
    }
}

/// A frame of one kind and a content written by `f` (welcome, refused, ping, pong…).
pub fn single(kind: u8, tick: u64, f: impl FnOnce(&mut Writer)) -> Vec<u8> {
    let mut w = Writer::with_capacity(64);
    Header { kind, flags: 0, number: 0, tick: tick as u32 }.write(&mut w);
    f(&mut w);
    w.take()
}

/// A palette's fingerprint (its entries beyond the built-in ones: ids, matters, looks): equal on a server and its clients, or their
/// cells read as other matters.
pub fn palette_print(p: &tp_voxel::Palette) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    p.len().hash(&mut h);
    for (i, id, matter, look, _) in p.state().entries {
        (i, id, matter, look).hash(&mut h);
    }
    // (and the models' own palettes, where there are some: the entries their cells are)
    for own in p.own() {
        own.id.hash(&mut h);
        own.entries.iter().for_each(|e| (&e.id, e.matter).hash(&mut h));
    }
    h.finish()
}

/// A nickname as the server keeps it: control characters out, spaces trimmed, 24 characters at most; `fallback` when empty.
pub fn clean_nickname(s: &str, fallback: &str) -> String {
    let t: String = s.chars().filter(|c| !c.is_control()).collect::<String>().trim().chars().take(24).collect();
    if t.is_empty() { fallback.to_string() } else { t }
}
