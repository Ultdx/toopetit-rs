//! A world saved and taken back ([`WorldSaver`], the oracle's phase 8.5): its differences from its scene as records by key in a
//! [`WorldStore`], each written again only when it changed. The world is made from its scene first, then loaded (on a server after
//! [`crate::NetServer::start`]: what the save changes reaches its clients as anything that changes).
//!
//! | Record | What |
//! | --- | --- |
//! | `meta` | the save's version, the scene, its seed, the world's counters |
//! | `env` | the weather's events, the hour, the time scale |
//! | `palette`, `models` | the palette past the scene's, the models added |
//! | `craters` | the craters made since the scene |
//! | `col/<x>,<z>` | a terrain column's edited bricks |
//! | `gone` | the scene's objects and the scattered ones that are no more |
//! | `obj/<n>`, `part/<n>` | an object made or changed; an actor's part cut |
//! | `actors`, `actors-gone`, `vehicles`, `machines` | who and what moves by itself |
//! | `water/<layer>/<x>,<z>`, `water-log`, `basins`, `caves` | the water's and lava's tiles by 16, the springs and flows, the lakes' and caves' levels |
//! | `fluid`, `fire` | the liquid of particles, where it burns |
//! | `players` | the players by identity (the server's: `NetServer::players_saved`) |

use std::borrow::Cow;
use std::hash::{Hash, Hasher};

use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde_json::{Value, json};
use tp_physics::{ObjectId, ShallowWater, WaterTile};
use tp_world::saved::{ActorSave, Baseline, MachinesSave, ObjectSave, VehicleSave};
use tp_world::terrain_stream::StoredBrick;
use tp_world::{Command, Mode, VoxelObject, VoxelWorld};
use web_time::Instant;

use crate::codec::{FrameError, Read, Reader, Writer};
use crate::store::WorldStore;

/// Bumped by a change an older save is not read through.
pub const SAVE_VERSION: u64 = 1;

/// What a save wrote: its records, their bytes, the ms the simulation's thread spent on it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaveStats {
    pub written: usize,
    pub gone: usize,
    pub bytes: usize,
    pub ms: f64,
}

/// What a loaded save held beyond the world itself.
#[derive(Debug, Clone, Default)]
pub struct Loaded {
    /// The players by identity ([`crate::NetServer::load_players`]).
    pub players: Value,
    /// What could not be put back, and why.
    pub problems: Vec<String>,
    pub records: usize,
}

/// What an object was when its record was last written.
#[derive(Debug, Clone, Copy)]
struct SeenObject {
    revision: u64,
    mode: Mode,
    place: (DVec3, DQuat),
    /// How far its farthest cell is from its place (m).
    reach: f64,
    /// Awake, in flight, or a soft one not at rest: written again whatever the rest.
    moves: bool,
}

/// A world's save: its store, what was written there, what the world was at its last save.
pub struct WorldSaver {
    store: Box<dyn WorldStore>,
    scene: String,
    base: Baseline,
    written: FxHashMap<String, Written>,
    /// Each column's edits as last written: their mark ([`tp_world::TerrainColumn::edits_mark`]), how many bricks.
    columns: FxHashMap<(i32, i32), (u64, usize)>,
    /// Each object as last written (`None`: to be written again whatever it is), its record's key.
    objects: FxHashMap<ObjectId, (Option<SeenObject>, String)>,
    water: FxHashMap<(bool, i32, i32), [u16; 2]>,
    next: u64,
    last: Option<Instant>,
    /// What went wrong with a save before the last one, which its store told late: all of the world was written again.
    pub trouble: Option<String>,
    pub stats: SaveStats,
}

impl SeenObject {
    fn of(world: &VoxelWorld, o: &VoxelObject) -> Self {
        let moves = match o.body.and_then(|h| world.physics.body_pose(h)) {
            Some((.., asleep)) => !asleep && matches!(o.mode, Mode::Rigid | Mode::Debris),
            None => o.mode != Mode::Static && (o.velocity, o.angular_velocity) != (DVec3::ZERO, DVec3::ZERO),
        };
        Self {
            revision: o.revision,
            mode: o.mode,
            place: (o.position, o.rotation),
            reach: o.volume.dims.as_dvec3().length() * 0.01,
            moves: moves || o.soft.as_ref().is_some_and(|s| !s.sleeping),
        }
    }

    /// Whether its record, written when it was `was`, still tells it: at rest then and now, the same cells, none of them 0.1 mm away. The physics
    /// keeps a place in single precision about an origin that moves with the player: read back, or that origin moved, a body at rest is some
    /// micrometres away.
    fn is_as(&self, was: &SeenObject) -> bool {
        let ((p, q), (p0, q0)) = (self.place, was.place);
        let away = p.distance(p0) + 2.0 * (q - q0).length() * self.reach;
        !self.moves && !was.moves && (self.revision, self.mode) == (was.revision, was.mode) && away < 1e-4
    }
}

/// A record as the store has it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Written {
    Is(u64),
    Gone,
    /// There or not, a save having failed.
    Unknown,
}

fn hash(v: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    v.hash(&mut h);
    h.finish()
}

fn object_bytes(s: &ObjectSave) -> Vec<u8> {
    let mut w = Writer::with_capacity(256 + s.bricks.iter().map(|b| b.1.len() + 4).sum::<usize>());
    w.bytes(&serde_json::to_vec(s).unwrap_or_default());
    w.varint(s.bricks.len() as u64);
    for (k, runs) in &s.bricks {
        w.varint(u64::from(*k));
        w.bytes(runs);
    }
    w.take()
}

fn read_object(b: &[u8]) -> Read<ObjectSave> {
    let mut r = Reader::new(b);
    let mut s: ObjectSave = serde_json::from_slice(r.bytes()?).map_err(|_| FrameError("saved object"))?;
    let n = r.count(2)?;
    for _ in 0..n {
        s.bricks.push((r.varint()? as u32, r.bytes()?.to_vec()));
    }
    Ok(s)
}

fn column_bytes<'a>(bricks: impl Iterator<Item = ([i32; 3], Cow<'a, [u8]>)>) -> Vec<u8> {
    let mut list: Vec<_> = bricks.collect();
    list.sort_unstable_by_key(|(a, _)| (a[1], a[2], a[0]));
    let mut w = Writer::with_capacity(64 + list.len() * 64);
    w.varint(list.len() as u64);
    for (at, runs) in list {
        for v in at {
            w.svarint(i64::from(v));
        }
        w.bytes(&runs);
    }
    w.take()
}

fn read_column(b: &[u8]) -> Read<Vec<StoredBrick>> {
    let mut r = Reader::new(b);
    let n = r.count(4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(StoredBrick { at: [r.svarint()? as i32, r.svarint()? as i32, r.svarint()? as i32], runs: r.bytes()?.to_vec() });
    }
    Ok(out)
}

fn pair(s: &str) -> Option<(i32, i32)> {
    let (a, b) = s.split_once(',')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// The number at the end of an object's key.
fn number(k: &str) -> u64 {
    k.rsplit('/').next().and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// The records of one save: those that changed, and every key that is still of the world.
struct Records<'a> {
    written: &'a mut FxHashMap<String, Written>,
    put: Vec<(String, Vec<u8>)>,
    live: FxHashSet<String>,
}

impl Records<'_> {
    fn record(&mut self, key: impl Into<String>, value: Vec<u8>) {
        let (key, h) = (key.into(), Written::Is(hash(&value)));
        if self.written.get(&key) != Some(&h) {
            self.written.insert(key.clone(), h);
            self.put.push((key.clone(), value));
        }
        self.live.insert(key);
    }
    fn json<T: serde::Serialize>(&mut self, key: &str, value: &T) {
        self.record(key, serde_json::to_vec(value).unwrap_or_default());
    }
    /// A record as it was at the last save.
    fn keep(&mut self, key: String) {
        self.live.insert(key);
    }
}

impl WorldSaver {
    /// The save of a world of `scene` kept in `store`; `base`: the world as its scene made it ([`Baseline::of`]).
    pub fn new(store: Box<dyn WorldStore>, scene: impl Into<String>, base: Baseline) -> Self {
        Self {
            store,
            scene: scene.into(),
            base,
            written: FxHashMap::default(),
            columns: FxHashMap::default(),
            objects: FxHashMap::default(),
            water: FxHashMap::default(),
            next: 1,
            last: None,
            trouble: None,
            stats: SaveStats::default(),
        }
    }

    /// Whether the last save is `seconds` old (the first call starts the clock).
    pub fn due(&mut self, seconds: f64) -> bool {
        self.last.get_or_insert_with(Instant::now).elapsed().as_secs_f64() >= seconds
    }

    /// The world's differences from its scene written, those that changed since the last save; `players`: its server's players by identity;
    /// `theirs`: whether an actor is a player's character (kept with its player, not in the world).
    pub fn save(&mut self, world: &VoxelWorld, players: &Value, theirs: &dyn Fn(&str) -> bool) -> Result<SaveStats, String> {
        let t0 = Instant::now();
        self.last = Some(t0);
        if let Some(why) = self.store.failed() {
            self.forget();
            self.trouble = Some(why);
        }
        let mut out = Records { written: &mut self.written, put: Vec::new(), live: FxHashSet::default() };
        out.json("meta", &json!({ "version": SAVE_VERSION, "scene": self.scene, "seed": world.seed, "counters": world.save_counters() }));
        out.json("env", &json!({ "events": world.scene_weather.events, "hour": world.sun_hour, "scale": world.pace.time_scale }));
        if (world.palette.len(), world.palette.looks().len()) != self.base.palette || world.palette.own().len() != self.base.own_palettes {
            out.json("palette", &world.palette.state());
        }
        let models: Vec<&str> = tp_world::ACTOR_TOOL_MODELS.iter().filter(|(m, ..)| world.knows_model(m)).map(|(m, ..)| *m).collect();
        out.json("models", &models);
        if !players.is_null() {
            out.json("players", players);
        }

        // (the terrain: its craters, its columns' edited bricks, loaded or kept aside)
        let list = &world.terrain.crater_field.list;
        if list.len() > self.base.craters {
            let mut w = Writer::with_capacity(list.len() * 48);
            w.varint((list.len() - self.base.craters) as u64);
            for c in &list[self.base.craters..] {
                let a = c.as_slice();
                w.u8(a.len() as u8);
                a.iter().for_each(|v| w.f64(*v));
            }
            out.record("craters", w.take());
        }
        for (&key, col) in &world.terrain.columns {
            if col.edited_bricks.is_empty() {
                continue;
            }
            let name = format!("col/{},{}", key.0, key.1);
            let seen = (col.edits_mark(), col.edited_bricks.len());
            if self.columns.insert(key, seen) == Some(seen) {
                out.keep(name);
                continue;
            }
            let by0 = col.y_min_cm.div_euclid(16);
            let bricks = col.edited_bricks.iter().map(|&k| {
                let [x, y, z] = k.coords();
                ([x as i32, by0 + y as i32, z as i32], Cow::Owned(tp_voxel::encode_brick_vec(&col.volume.brick_data(k))))
            });
            out.record(name, column_bytes(bricks));
        }
        for (&key, s) in &world.terrain.stored {
            if s.bricks.is_empty() || world.terrain.columns.contains_key(&key) {
                continue;
            }
            let name = format!("col/{},{}", key.0, key.1);
            let seen = (s.mark, s.bricks.len());
            if self.columns.insert(key, seen) == Some(seen) {
                out.keep(name);
                continue;
            }
            out.record(name, column_bytes(s.bricks.iter().map(|b| (b.at, Cow::Borrowed(b.runs.as_slice())))));
        }

        // (the objects that are not as the scene made them, the actors' parts cut, those gone)
        let mut names: FxHashSet<&str> = FxHashSet::default();
        for (oid, o) in &world.objects {
            names.insert(&o.name);
            if world.visual_objects.contains(&oid) {
                continue;
            }
            let part = world.model_actors.part_of.get(&oid);
            let base = self.base.objects.get(&o.name);
            let same_cells = match o.scatter {
                Some(m) if m.intact(o) => continue,
                Some(_) => false,
                None => base.is_some_and(|b| b.0 == o.revision),
            };
            if let Some(&(ai, k)) = part {
                let Some(a) = world.model_actors.list.get(ai) else { continue };
                if theirs(&a.id) || !a.part_changed(k, &o.volume) {
                    continue;
                }
            } else if same_cells && base.is_some_and(|b| (b.1, b.2, b.3) == (o.mode, o.position, o.rotation)) {
                continue;
            }
            let seen = SeenObject::of(world, o);
            let before = self.objects.get(&oid);
            if let Some((_, key)) = before.filter(|(was, _)| was.is_some_and(|w| seen.is_as(&w))) {
                out.keep(key.clone());
                continue;
            }
            let key = before.map(|b| b.1.clone()).unwrap_or_else(|| {
                let n = self.next;
                self.next += 1;
                format!("{}/{n}", if part.is_some() { "part" } else { "obj" })
            });
            self.objects.insert(oid, (Some(seen), key.clone()));
            if let Some(s) = world.save_object(oid, part.is_some() || !same_cells) {
                out.record(key, object_bytes(&s));
            }
        }
        self.objects.retain(|oid, _| world.objects.contains_key(*oid));
        let mut gone: Vec<&str> = self.base.objects.keys().map(String::as_str).filter(|n| !names.contains(n)).collect();
        gone.extend(world.released_scatter.iter().map(String::as_str));
        gone.sort_unstable();
        gone.dedup();
        if !gone.is_empty() {
            out.json("gone", &gone);
        }

        // (who and what moves by itself)
        let actors: Vec<ActorSave> = (0..world.model_actors.list.len()).filter_map(|i| world.save_actor(i)).filter(|a| !theirs(&a.id)).collect();
        let there: FxHashSet<&str> = actors.iter().map(|a| a.id.as_str()).collect();
        let mut left: Vec<&String> = self.base.actors.iter().filter(|a| !there.contains(a.as_str())).collect();
        left.sort_unstable();
        out.json("actors-gone", &left);
        out.json("actors", &actors);
        let vehicles: Vec<VehicleSave> =
            world.vehicle_ids.iter().enumerate().filter_map(|(i, id)| world.save_vehicle(i, !self.base.vehicles.contains(id))).collect();
        out.json("vehicles", &vehicles);
        out.json("machines", &world.save_machines());

        // (the water: its tiles by 16 x 16, written again when one's mean depth moved by half a centimetre)
        for (lava, layer) in [(false, &world.water), (true, &world.lava)] {
            let cell = layer.config.cell;
            let mut groups: FxHashMap<(i32, i32), (bool, Vec<&WaterTile>)> = FxHashMap::default();
            for (&(tx, tz), t) in layer.tiles.iter().filter(|(_, t)| !t.waiting) {
                let sum = ShallowWater::tile_sum(t, cell);
                let g = groups.entry((tx.div_euclid(16), tz.div_euclid(16))).or_default();
                let was = self.water.entry((lava, tx, tz)).or_insert([u16::MAX; 2]);
                if was[0].abs_diff(sum[0]) > 5 || was[1].abs_diff(sum[1]) > 32 {
                    g.0 = true;
                    *was = sum;
                }
                g.1.push(t);
            }
            for (at, (changed, mut tiles)) in groups {
                let key = format!("water/{}/{},{}", u8::from(lava), at.0, at.1);
                if !changed {
                    out.keep(key);
                    continue;
                }
                tiles.sort_unstable_by_key(|t| (t.tz, t.tx));
                let mut w = Writer::with_capacity(tiles.len() * 300);
                crate::server::write_water_tiles(&mut w, lava, &tiles, cell);
                out.record(key, w.take());
            }
        }
        let (o, cell) = (world.water.origin.y, world.water.config.cell);
        let levels: Vec<f64> = world.water.basins.iter().map(|b| ((o + b.level * cell) * 1000.0).round() / 1000.0).collect();
        out.json("basins", &levels);
        let mut caves = world.cave_waters();
        caves.iter_mut().for_each(|c| (c.level, c.volume) = ((c.level * 100.0).round() / 100.0, c.volume.round()));
        out.json("caves", &caves);
        let mut body = Writer::with_capacity(64);
        let mut n = 0u64;
        for c in world.water_log() {
            n += u64::from(crate::wire::write_command(&mut body, c, &|_| None));
        }
        let mut w = Writer::with_capacity(8 + body.len());
        w.varint(n);
        w.raw(&body.buf);
        out.record("water-log", w.take());
        let particles = &world.particle_water.particles;
        if !particles.is_empty() {
            let mut w = Writer::with_capacity(particles.len() * 24);
            w.varint(particles.len() as u64);
            for p in particles {
                p.p.iter().for_each(|v| w.f64((v * 1e4).round() / 1e4));
            }
            out.record("fluid", w.take());
        }
        let fires = world.fire_records();
        if !fires.is_empty() {
            let mut w = Writer::with_capacity(fires.len() * 4);
            w.varint((fires.len() / 4) as u64);
            fires.iter().for_each(|v| w.f32(*v));
            out.record("fire", w.take());
        }

        let Records { put, live, .. } = out;
        let mut dead: Vec<String> = Vec::new();
        for (k, was) in self.written.iter_mut().filter(|(k, was)| **was != Written::Gone && !live.contains(*k)) {
            *was = Written::Gone;
            dead.push(k.clone());
        }
        let stats = SaveStats { written: put.len(), gone: dead.len(), bytes: put.iter().map(|p| p.1.len()).sum(), ms: 0.0 };
        if !put.is_empty() || !dead.is_empty() {
            self.store.commit(put, dead).inspect_err(|_| self.forget())?;
        }
        self.stats = SaveStats { ms: t0.elapsed().as_secs_f64() * 1000.0, ..stats };
        Ok(self.stats)
    }

    /// Wait for the store to have written what was saved; when it could not, the next save writes all of the world again.
    pub fn flush(&mut self) -> Result<(), String> {
        self.store.flush().inspect_err(|_| self.forget())
    }

    /// Nothing held as written any more: the store may have it or not.
    fn forget(&mut self) {
        self.written.values_mut().for_each(|w| *w = Written::Unknown);
        self.columns.clear();
        self.water.clear();
        // (an object keeps its key)
        self.objects.values_mut().for_each(|(seen, _)| *seen = None);
    }

    /// The save put back in `world`, just made from its scene (`Ok(None)`: nothing saved yet). `models`: the characters' models named
    /// added to the world, as its game adds them. What is read is known as written: the next save writes what changed since, and the records
    /// this version would write otherwise (an older one's).
    pub fn load(&mut self, world: &mut VoxelWorld, models: &mut dyn FnMut(&mut VoxelWorld, &[String])) -> Result<Option<Loaded>, String> {
        let records = self.store.load()?;
        if records.is_empty() {
            return Ok(None);
        }
        let get = |k: &str| records.iter().find(|r| r.0 == k).map(|r| r.1.as_slice());
        let value = |k: &str| get(k).and_then(|b| serde_json::from_slice::<Value>(b).ok()).unwrap_or(Value::Null);
        let meta = value("meta");
        if meta["version"].as_u64() != Some(SAVE_VERSION) {
            return Err(format!("a save of version {} (this one reads {SAVE_VERSION})", meta["version"]));
        }
        if meta["scene"].as_str() != Some(&self.scene) {
            return Err(format!("a save of scene {}, not '{}'", meta["scene"], self.scene));
        }
        if meta["seed"].as_i64() != Some(i64::from(world.seed)) {
            return Err(format!("a save of seed {}, the scene's is {}", meta["seed"], world.seed));
        }
        let mut problems: Vec<String> = Vec::new();
        let mut wrong = |what: &str, why: String| problems.push(format!("{what}: {why}"));
        world.load_counters(&meta["counters"]);
        if let Some(b) = get("palette") {
            let state = serde_json::from_slice(b).map_err(|e| format!("palette: {e}"))?;
            world.grow_palette(&state).map_err(|e| format!("the scene's palette is not the save's: {e}"))?;
        }
        if let Ok(list) = serde_json::from_value::<Vec<String>>(value("models")) {
            models(world, &list);
        }
        let env = value("env");
        if let Ok(events) = serde_json::from_value(env["events"].clone()) {
            world.set_weather_events(events);
        }
        world.sun_hour = env["hour"].as_f64().map(|h| h as f32);
        if let Some(s) = env["scale"].as_f64() {
            (world.pace.time_scale, world.pace.target_scale) = (s, s);
        }

        for name in serde_json::from_value::<Vec<String>>(value("gone")).unwrap_or_default() {
            world.load_gone(&name);
        }
        // (a column made after a crater is drawn with it: its renderer's generator has not it)
        world.terrain.mirror_draws_craters = true;
        if let Some(b) = get("craters") {
            let mut r = Reader::new(b);
            let mut read = || -> Read<Vec<tp_scene::Crater>> {
                let n = r.count(41)?;
                (0..n).map(|_| crate::client::read_crater(&mut r)).collect()
            };
            match read() {
                Ok(list) => list.into_iter().for_each(|c| world.apply_remote_crater(c)),
                Err(e) => wrong("craters", e.to_string()),
            }
        }
        let mut columns = Vec::new();
        for (k, b) in &records {
            let Some(key) = k.strip_prefix("col/").and_then(pair) else { continue };
            match read_column(b) {
                Ok(bricks) => {
                    if column_bytes(bricks.iter().map(|s| (s.at, Cow::Borrowed(s.runs.as_slice())))) == *b {
                        columns.push(key);
                    }
                    world.apply_remote_bricks(key, bricks);
                }
                Err(e) => wrong(k, e.to_string()),
            }
        }
        let mut rests = Vec::new();
        // (each object put back, its record's key, whether it is written so today)
        let mut back: Vec<(ObjectId, &String, bool)> = Vec::new();
        let mut objects: Vec<&(String, Vec<u8>)> = records.iter().filter(|r| r.0.starts_with("obj/")).collect();
        objects.sort_unstable_by_key(|r| number(&r.0));
        for (k, b) in objects {
            match read_object(b) {
                Ok(s) => match world.load_object(&s) {
                    Some(oid) => {
                        back.push((oid, k, object_bytes(&s) == *b));
                        rests.extend(s.rests_on.map(|on| (oid, on)));
                    }
                    None => wrong(&s.name, "its scene has it no more".into()),
                },
                Err(e) => wrong(k, e.to_string()),
            }
        }
        world.load_rests(&rests);
        for id in serde_json::from_value::<Vec<String>>(value("actors-gone")).unwrap_or_default() {
            world.apply_command_here(Command::ModelActor(json!({ "type": "actor-remove/v1", "id": id })));
        }
        for a in serde_json::from_value::<Vec<ActorSave>>(value("actors")).unwrap_or_default() {
            if let Err(why) = world.load_actor(&a) {
                wrong(&a.id, why);
            }
        }
        for (k, b) in records.iter().filter(|r| r.0.starts_with("part/")) {
            match read_object(b) {
                Ok(s) => back.extend(world.load_part(&s).map(|oid| (oid, k, object_bytes(&s) == *b))),
                Err(e) => wrong(k, e.to_string()),
            }
        }
        let vehicles = serde_json::from_value::<Vec<VehicleSave>>(value("vehicles")).unwrap_or_default();
        for v in &vehicles {
            if !world.load_vehicle(v) {
                wrong(&v.chassis, "not a vehicle again".into());
            }
        }
        // (a scene's vehicle taken away)
        let kept: FxHashSet<u32> = vehicles.iter().map(|v| v.id).collect();
        for id in self.base.vehicles.iter().filter(|id| !kept.contains(id)) {
            let name = world.vehicle_ids.iter().position(|v| v == id).and_then(|i| world.objects.get(world.vehicles[i].id)).map(|o| o.name.clone());
            if let Some(n) = name {
                world.remove_vehicle(&n);
            }
        }
        if let Ok(m) = serde_json::from_value::<MachinesSave>(value("machines")) {
            world.load_machines(&m);
        }

        if let Some(b) = get("water-log") {
            let mut r = Reader::new(b);
            for _ in 0..r.count(1).unwrap_or(0) {
                match crate::wire::read_command(&mut r, &crate::client::NoNames) {
                    Ok(Some(c)) => drop(world.apply_command_here(c)),
                    Ok(None) => {}
                    Err(e) => {
                        wrong("water-log", e.to_string());
                        break;
                    }
                }
            }
        }
        let levels = serde_json::from_value::<Vec<f64>>(value("basins")).unwrap_or_default();
        world.set_water_tiles(false, &[], &levels.into_iter().enumerate().collect::<Vec<_>>());
        for (k, b) in records.iter().filter(|r| r.0.starts_with("water/")) {
            match crate::server::read_water_tiles(&mut Reader::new(b)) {
                Ok((lava, tiles)) => {
                    for (tx, tz, depth) in &tiles {
                        let (sum, wet) = depth.iter().fold((0.0, 0u16), |(s, n), &d| (s + f64::from(d), n + u16::from(d >= 0.003)));
                        self.water.insert((lava, *tx, *tz), [(sum / 256.0 * 1000.0).round().min(65535.0) as u16, wet]);
                    }
                    world.set_water_tiles(lava, &tiles, &[]);
                }
                Err(e) => wrong(k, e.to_string()),
            }
        }
        world.set_cave_waters(&serde_json::from_value::<Vec<tp_physics::CaveWater>>(value("caves")).unwrap_or_default());
        if let Some(b) = get("fluid") {
            let mut r = Reader::new(b);
            let mut read = || -> Read<Vec<[f64; 3]>> {
                let n = r.count(24)?;
                (0..n).map(|_| Ok([r.f64()?, r.f64()?, r.f64()?])).collect()
            };
            match read() {
                Ok(l) => world.set_mirror_fluid(l.into_iter()),
                Err(e) => wrong("fluid", e.to_string()),
            }
        }
        if let Some(b) = get("fire") {
            let mut r = Reader::new(b);
            let mut read = || -> Read<Vec<[f32; 4]>> {
                let n = r.count(16)?;
                (0..n).map(|_| Ok([r.f32()?, r.f32()?, r.f32()?, r.f32()?])).collect()
            };
            for p in read().unwrap_or_default() {
                let center = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
                world.apply_command_here(Command::Ignite { center, radius_m: 0.1 });
            }
        }
        world.refresh_statics();
        // (what the store holds, and the world as it holds it)
        self.written = records.iter().map(|(k, v)| (k.clone(), Written::Is(hash(v)))).collect();
        self.objects = back
            .into_iter()
            .filter_map(|(oid, k, same)| Some((oid, (Some(SeenObject::of(world, world.objects.get(oid)?)).filter(|_| same), k.clone()))))
            .collect();
        let terrain = &world.terrain;
        self.columns = columns
            .into_iter()
            .filter_map(|k| {
                let loaded = terrain.columns.get(&k).map(|c| (c.edits_mark(), c.edited_bricks.len()));
                Some((k, loaded.or_else(|| terrain.stored.get(&k).map(|s| (s.mark, s.bricks.len())))?))
            })
            .collect();
        self.next = records.iter().filter(|r| r.0.starts_with("obj/") || r.0.starts_with("part/")).map(|r| number(&r.0) + 1).max().unwrap_or(1);
        self.last = Some(Instant::now());
        Ok(Some(Loaded { players: value("players"), problems, records: records.len() }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An object seen `x` m from (40, 2, 5) and turned by `turn`, its farthest cell `reach` m from its place.
    fn seen(x: f64, turn: f64, reach: f64, moves: bool) -> SeenObject {
        SeenObject { revision: 3, mode: Mode::Rigid, place: (DVec3::new(40.0 + x, 2.0, 5.0), DQuat::from_rotation_y(turn)), reach, moves }
    }

    #[test]
    fn a_record_tells_a_body_at_rest_to_a_tenth_of_a_millimetre() {
        let was = seen(0.0, 0.0, 0.5, false);
        assert!(seen(8e-6, 1e-7, 0.5, false).is_as(&was), "single precision, about another origin");
        assert!(!seen(2e-4, 0.0, 0.5, false).is_as(&was));
        assert!(seen(0.0, 1e-4, 0.5, false).is_as(&was), "0.05 mm at its farthest cell");
        assert!(!seen(0.0, 1e-4, 4.0, false).is_as(&seen(0.0, 0.0, 4.0, false)), "0.4 mm at the end of a beam");
        assert!(!seen(0.0, 0.0, 0.5, true).is_as(&was) && !was.is_as(&seen(0.0, 0.0, 0.5, true)), "awake, now or then");
        assert!(!SeenObject { revision: 4, ..was }.is_as(&was));
    }
}
