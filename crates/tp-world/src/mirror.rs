//! A client's world (`tp-net`, the oracle's page fed by a server, phase 8): a mirror of a server's world. Built from the same scene and
//! seed, drawn and read as any world, it never simulates what writes the world's matter or moves its bodies (physics, granular matter,
//! fire, fractures, islands, the weather's strikes, the rules): what the server sends is put in it (`tp-net`'s mirror), its game's
//! commands go to the server ([`MirrorLink::outbox`]). It makes for itself what can be made again: its terrain's columns (with the
//! craters it was sent), its scattered objects, its water (drawn only: the terrain it flows on is the server's), its lying snow.

use std::sync::Arc;

use glam::{DQuat, DVec3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::ObjectId;
use tp_scene::Crater;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume, VOXEL as VOXEL_SIZE_M};

use crate::commands::Command;
use crate::object::Mode;
use crate::world::VoxelWorld;
use tp_physics::DustCloudEvent;

/// What makes a world a mirror: the commands its game gave since the network last took them.
#[derive(Debug, Default)]
pub struct MirrorLink {
    /// The game's commands, each with the step it was given at (before the step that follows it): the server acknowledges the last it
    /// applied by that step, the foresight is compared there.
    pub outbox: Vec<(u64, Command)>,
    /// The burning bricks as the server last sent them (`fire_records`), the particles in flight (`particle_segments`).
    pub fires: Vec<f32>,
    pub particles: Vec<f32>,
    /// The constructions this mirror made (their ids: `structure-<tick>-<n>`).
    pub made: u64,
    /// The actors its game spawned (its player's character): stepped here, foreseen where the server will have them ([`Foresight`]).
    pub own_actors: rustc_hash::FxHashSet<String>,
    /// What this mirror foresaw of its own actors: their root at each of its last steps.
    pub foresight: FxHashMap<String, Foresight>,
    /// The corrections its foresight took so far (1 cm or more), and their lengths summed (m).
    pub corrections: u64,
    pub corrected_m: f64,
    /// The step of the last command the server said it applied; the step its game last took or left a seat at, until the server has
    /// applied it (what the server says of its riders before is of before).
    pub acked: u64,
    pub seated_at: Option<u64>,
    /// The objects posed at the image's time, not at a step's (the bodies between two states, the vehicles' parts, their riders'): drawn
    /// where they are, never between two steps.
    pub at_frame: FxHashSet<ObjectId>,
}

impl MirrorLink {
    /// Whether what the server says of the seats is of after this game's last seat taken or left.
    pub fn seats_settled(&mut self) -> bool {
        match self.seated_at {
            Some(t) if self.acked < t => false,
            _ => {
                self.seated_at = None;
                true
            }
        }
    }
}

/// An own actor's roots as this mirror stepped them (its last steps), to compare with what the server says it had at one of them.
#[derive(Debug, Clone, Default)]
pub struct Foresight {
    pub roots: std::collections::VecDeque<(u64, DVec3)>,
    /// What is left of a correction to put in its root, spread over the next steps.
    pub correction: DVec3,
}

impl Foresight {
    /// Its root foreseen at step `tick`, else at the nearest step kept.
    pub fn at(&self, tick: u64) -> Option<DVec3> {
        self.roots.iter().min_by_key(|(t, _)| t.abs_diff(tick)).map(|(_, p)| *p)
    }
}

impl VoxelWorld {
    /// This world made a mirror of a server's (`tp-net`): its game's commands kept for the server from now on, its columns made after
    /// a crater drawn with it.
    pub fn make_mirror(&mut self) {
        self.mirror = Some(MirrorLink::default());
        self.terrain.mirror_draws_craters = true;
        // (its bodies never step: a body left in it would be read by the queries where it was made)
        let bodies: Vec<ObjectId> = self.objects.iter().filter(|(_, o)| o.body.is_some() && o.mode != Mode::Static).map(|(id, _)| id).collect();
        for id in bodies {
            if let Some(h) = self.objects.get_mut(id).and_then(|o| o.body.take()) {
                self.physics.remove_body(h);
            }
        }
    }

    /// Whether this world is a mirror of a server's.
    pub fn is_mirror(&self) -> bool {
        self.mirror.is_some()
    }

    /// The commands the game gave since the last call (a mirror's: none for a world of its own).
    pub fn take_outbox(&mut self) -> Vec<(u64, Command)> {
        self.mirror.as_mut().map(|m| std::mem::take(&mut m.outbox)).unwrap_or_default()
    }

    /// A mirror's step (`step` without what writes the world): its clock, its terrain streamed around its focus, the columns that
    /// arrived with their scattered objects, the regional objects' bricks, the static matter, the water (drawn only), the lying snow.
    pub fn mirror_step(&mut self, dt: f64) {
        self.tick += 1;
        self.time_s += dt;
        self.physics.recenter_origin(self.focus);
        self.terrain.clock_ms = (self.tick as f64) * (1000.0 / 60.0);
        let points: Vec<DVec3> = if self.focus_points.is_empty() { vec![self.focus] } else { self.focus_points.clone() };
        let pins = FxHashSet::default();
        self.terrain.update_stream(&points, &pins, None, None, self.tick, 8);
        self.follow_growth();
        self.terrain.update_physics_region(&points, &pins, self.tick);
        self.queue_water_columns();
        self.integrate_columns(false);
        self.step_regional();
        self.refresh_statics();
        self.mirror_actors(dt);
        self.step_water(dt);
        self.step_snow();
        self.note_water_draws();
        self.stats.tick = self.tick;
        self.stats.time_s = self.time_s;
        self.stats.object_count = self.objects.len();
        self.stats.column_count = self.terrain.columns.len();
    }

    /// An object the server made, put in this mirror as it is there: no body (its poses come from the server).
    pub fn add_mirror_object(&mut self, name: impl Into<String>, mode: Mode, volume: SparseVolume, position: DVec3, rotation: DQuat) -> ObjectId {
        let palette = Arc::clone(&self.palette);
        let oid = self.objects.insert_with_key(|id| {
            let mut obj = crate::object::VoxelObject::new(id, name, mode, volume);
            obj.position = position;
            obj.rotation = rotation;
            obj.mass = obj.estimate_mass(&palette);
            obj
        });
        if mode == Mode::Static {
            self.static_objects_dirty = true;
        }
        oid
    }

    /// Object `oid` where the server has it (its velocities: what the camera and the wakes read); a static one's moved matter read again.
    pub fn set_mirror_pose(&mut self, oid: ObjectId, position: DVec3, rotation: DQuat, velocity: DVec3, angular: DVec3, mode: Option<Mode>) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let moved = o.position != position || o.rotation != rotation;
        o.position = position;
        o.rotation = rotation;
        o.velocity = velocity;
        o.angular_velocity = angular;
        let mut statics = moved && o.mode == Mode::Static;
        if let Some(m) = mode {
            if m != o.mode {
                statics |= m == Mode::Static || o.mode == Mode::Static;
                o.mode = m;
            }
        }
        if statics {
            self.static_objects_dirty = true;
        }
    }

    /// Bricks of object `oid` as the server has them (runs; `dims` its volume's now: a volume of other dims made again whole).
    pub fn put_object_bricks(&mut self, oid: ObjectId, dims: [i32; 3], bricks: &[(BrickKey, Vec<u8>)]) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let d = glam::IVec3::from_array(dims);
        if o.volume.dims != d {
            o.revision = o.revision.wrapping_add(1);
            o.volume = Arc::new(SparseVolume::new(d).painted_as(o.volume.paint.clone()));
        }
        let v = o.volume_mut();
        for (k, runs) in bricks {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            tp_voxel::decode_brick_rle(runs, &mut cells);
            if cells.iter().all(|&c| c == cells[0]) {
                v.replace_brick_uniform(*k, cells[0]);
            } else {
                v.replace_brick_cells(*k, cells, None);
            }
        }
        let static_ = o.mode == Mode::Static;
        let palette = Arc::clone(&self.palette);
        if let Some(o) = self.objects.get_mut(oid) {
            o.mass = o.estimate_mass(&palette);
        }
        self.reread_lattice(oid);
        if static_ {
            self.static_objects_dirty = true;
        }
    }

    /// The liquid of particles where the server has it (each particle's place, world m); drawn again when one moved by half a millimetre.
    pub fn set_mirror_fluid(&mut self, at: impl ExactSizeIterator<Item = [f64; 3]>) {
        let w = &mut self.particle_water;
        let mut moved = w.particles.len() != at.len();
        w.particles.resize(at.len(), tp_physics::WaterParticle::new([0.0; 3], [0.0; 3]));
        for (p, q) in w.particles.iter_mut().zip(at) {
            moved |= (0..3).any(|a| (p.p[a] - q[a]).abs() > 5e-4);
            p.p = q;
        }
        if moved {
            w.revision = w.revision.wrapping_add(1);
        }
    }

    /// Soft object `oid`'s lattice's masses read again of its cells as they are now.
    pub fn reread_lattice(&mut self, oid: ObjectId) {
        let density = self.density_lut;
        let Some(o) = self.objects.get_mut(oid) else { return };
        let (volume, dims) = (Arc::clone(&o.volume), o.volume.dims.to_array());
        match o.soft.as_mut() {
            Some(s) if s.dims == dims => s.update_mass(&volume, &density),
            Some(_) => o.soft = None,
            None => {}
        }
    }

    /// Soft object `oid`'s lattice as the server has it: each node's displacement from its rest (x, y, z each, m), its lattice made first
    /// when the server made the object while the world ran.
    pub fn set_mirror_lattice(&mut self, oid: ObjectId, off: &[f32]) {
        let density = self.density_lut;
        let Some(o) = self.objects.get_mut(oid) else { return };
        let dims = o.volume.dims.to_array();
        if o.soft.as_ref().is_none_or(|s| s.dims != dims) {
            o.soft = Some(tp_physics::SoftBody::new(&o.volume, 0, o.density_scale, &density));
        }
        let Some(s) = o.soft.as_mut() else { return };
        for (n, d) in s.nodes.iter_mut().zip(off.chunks_exact(3)) {
            n.u = DVec3::new(f64::from(d[0]), f64::from(d[1]), f64::from(d[2]));
            n.p = n.rest + n.u;
        }
    }

    /// A crater the server added to its terrain, added to this mirror's (`add_made_crater`) and carved in its loaded columns as the
    /// server carved its own (grown first where it reaches under them); a column made later is made with it, and drawn so.
    pub fn apply_remote_crater(&mut self, made: Crater) {
        let s = made.as_slice();
        let o = self.terrain.origin;
        let center = DVec3::new(o.x + s[0] * VOXEL_SIZE_M, o.y + s[1] * VOXEL_SIZE_M, o.z + s[2] * VOXEL_SIZE_M);
        let rg = (tp_scene::reach_of(&made, &self.palette) * VOXEL_SIZE_M).max(s[3] * VOXEL_SIZE_M);
        let sphere = crate::terrain_stream::FitShape::Sphere { centre: center, radius: rg + 0.02 };
        let _ = self.terrain.fit(sphere, false, self.tick);
        let idx = self.terrain.add_made_crater(made);
        let _ = self.terrain.carve_oracle_blast(idx, true, None, None, None);
        self.note_water_edit(center, rg + 0.1);
    }

    /// Edited bricks of terrain column `key` the server sent, written in this mirror (`TerrainStream::apply_remote_bricks`); its water
    /// beside them told (it flows in what was dug, around what was laid).
    pub fn apply_remote_bricks(&mut self, key: (i32, i32), bricks: Vec<crate::terrain_stream::StoredBrick>) {
        let o = self.terrain.origin;
        let (mut lo, mut hi) = (glam::IVec3::MAX, glam::IVec3::MIN);
        for b in &bricks {
            let at = glam::IVec3::new(key.0 * 4 + b.at[0], b.at[1], key.1 * 4 + b.at[2]);
            lo = lo.min(at);
            hi = hi.max(at + 1);
        }
        self.terrain.apply_remote_bricks(key, bricks, self.tick);
        if lo.x <= hi.x {
            let (a, b) = (o + lo.as_dvec3() * 0.16, o + hi.as_dvec3() * 0.16);
            let mid = (a + b) * 0.5;
            if self.water_beside(mid.x, mid.z, 1.5) {
                self.note_water_box(a - 0.05, b + 0.05);
            }
        }
    }

    /// The weather's events as the server has them (`weather/v1`'s): the same sky, wind, rain, snow and bolts at the same step.
    pub fn set_weather_events(&mut self, events: Vec<tp_scene::weather::WeatherEvent>) {
        self.scene_weather.set_events(events);
    }

    /// Dust clouds the server raised (drawn by `take_effects`), at step `tick`.
    pub fn add_mirror_dust(&mut self, e: DustCloudEvent, tick: u64) {
        self.dust_queue.push((e, tick));
    }

    /// Steam puffs the server raised, at step `tick`.
    pub fn add_mirror_steam(&mut self, p: Vec3, tick: u64) {
        self.steam_queue.push((p, tick));
    }
}

/// A model actor's state as a server sends it at each state (the latest value): its root and heading, its clip and the clip's time
/// and pace, whether limp, the seat it rides (its vehicle's object name and the seat), whether on the ground, its walking capsule.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ActorState {
    pub p: [f64; 3],
    pub yaw: f64,
    pub clip: usize,
    pub time: f64,
    pub speed: f64,
    pub ragdoll: bool,
    pub riding: Option<(String, String)>,
    pub grounded: bool,
    pub stance: crate::model_actors::Stance,
    /// Whether its feet are put on the ground (`footing`): each machine finds it for them.
    pub footing: bool,
    pub capsule: Option<[f64; 2]>,
    /// The clip it fades from (-1: none), that clip's time, the fade's length and what is left of it (s), its aim (yaw, pitch).
    pub from: i32,
    pub from_time: f64,
    pub fade: f64,
    pub fade_left: f64,
    pub aim: Option<[f64; 2]>,
    /// The bones its aim turns, by name (`None`: its spine, neck and head).
    pub aim_bones: Option<Vec<String>>,
    /// Its parts limp alone and those whose joint with their parent was cut, a bit each in its parts' order (the first 64).
    pub limbs: [u64; 2],
}

/// The bits of the flags set of `l`.
fn bits(l: &[bool]) -> u64 {
    l.iter().take(64).enumerate().fold(0, |m, (i, &b)| m | (u64::from(b) << i))
}

impl VoxelWorld {
    /// Model actor `i`'s state (`None`: no such actor).
    pub fn actor_state(&self, i: usize) -> Option<ActorState> {
        let a = self.model_actors.list.get(i)?;
        Some(ActorState {
            p: a.p,
            yaw: a.yaw,
            clip: a.clip,
            time: a.time,
            speed: a.speed,
            ragdoll: a.ragdoll,
            riding: a.riding.clone(),
            grounded: a.body.as_ref().is_none_or(|b| b.state.grounded),
            stance: crate::model_actors::Stance { cross: a.stance.cross.map(|c| tp_physics::Cross { first: a.leads_with(), ..c }), ..a.stance },
            footing: a.footing.is_some(),
            capsule: a.capsule,
            from: a.from,
            from_time: a.from_time,
            fade: a.fade,
            fade_left: a.fade_left,
            aim: a.aim,
            aim_bones: a.aim_names.clone(),
            limbs: [bits(&a.limp), bits(&a.cut)],
        })
    }

    /// Actor `id` of this mirror as the server has it: what the game reads of its character, what its parts are posed from. An own
    /// actor walking ([`Self::foresees`]) keeps its root, heading and clips: its foresight is corrected apart (`correct_own_actor`).
    pub fn set_mirror_actor(&mut self, id: &str, s: &ActorState) {
        let mine = self.foresees(id);
        let own = mine && !s.ragdoll && s.riding.is_none();
        let seats = !mine || self.mirror.as_mut().is_none_or(MirrorLink::seats_settled);
        let tick = self.tick;
        let Some(a) = self.model_actors.list.iter_mut().find(|a| a.id == id) else { return };
        let (was_ragdoll, was_limbs) = (a.ragdoll, bits(&a.limp));
        a.ragdoll = s.ragdoll;
        for (k, (l, c)) in a.limp.iter_mut().zip(a.cut.iter_mut()).enumerate().take(64) {
            *l = s.limbs[0] >> k & 1 == 1;
            *c = s.limbs[1] >> k & 1 == 1;
        }
        // (up again, whole again: its parts faded from where they lay to its clip's poses)
        if (was_ragdoll && !s.ragdoll) || was_limbs & !s.limbs[0] != 0 {
            let mut poses = Vec::with_capacity(7 * a.parts.len());
            for &p in &a.parts {
                let (p, q) = self.objects.get(p).map_or((DVec3::ZERO, DQuat::IDENTITY), |o| (o.position, o.rotation));
                poses.extend_from_slice(&p.to_array());
                poses.extend_from_slice(&q.to_array());
            }
            a.fade_from(poses, tick, 0.4);
        }
        let was_riding = a.riding.is_some();
        if seats {
            a.riding.clone_from(&s.riding);
        } else if own {
            // (its seat taken or left here, the server's word on it on its way)
            return;
        }
        if own && !was_ragdoll && !(was_riding && a.riding.is_none()) {
            return;
        }
        a.p = s.p;
        a.yaw = s.yaw;
        if a.skeleton.as_ref().is_none_or(|k| s.clip < k.clips.len()) {
            a.clip = s.clip;
        }
        a.time = s.time;
        a.speed = s.speed;
        a.stance = s.stance;
        a.set_footing(s.footing);
        a.capsule = s.capsule;
        a.from = s.from;
        a.from_time = s.from_time;
        a.fade = s.fade;
        a.fade_left = s.fade_left;
        a.aim = s.aim;
        // (the bones it turns, as the machine it is told from has them)
        if s.aim.is_some() && (a.aim_bones.is_none() || a.aim_names != s.aim_bones) {
            a.aim_mask(s.aim_bones.clone());
        }
        if let Some(b) = a.body.as_mut() {
            b.state.grounded = s.grounded;
            b.state.position = DVec3::from_array(s.p);
        }
    }

    /// Whether this mirror steps actor `id` itself (its game spawned it).
    pub fn foresees(&self, id: &str) -> bool {
        self.mirror.as_ref().is_some_and(|m| m.own_actors.contains(id))
    }

    /// Own actor `id` corrected: the server had its root at `server` at this mirror's step `tick` (its commands acknowledged that
    /// far); the difference with what it foresaw then is put in it over the next steps (at once beyond 1.5 m: a teleport).
    pub fn correct_own_actor(&mut self, id: &str, tick: u64, server: DVec3) {
        let Some(m) = self.mirror.as_mut() else { return };
        let Some(f) = m.foresight.get_mut(id) else { return };
        let Some(seen) = f.at(tick) else { return };
        let off = server - seen;
        if off.length() < 0.01 {
            return;
        }
        m.corrections += 1;
        m.corrected_m += off.length();
        if off.length() > 1.5 {
            f.correction = DVec3::ZERO;
            for r in &mut f.roots {
                r.1 += off;
            }
            if let Some(a) = self.model_actors.list.iter_mut().find(|a| a.id == id) {
                a.p = (DVec3::from_array(a.p) + off).to_array();
                if let Some(b) = a.body.as_mut() {
                    b.state.position += off;
                }
            }
            return;
        }
        // (the roots kept moved too: the next acknowledgment is compared with what is foreseen now)
        for r in &mut f.roots {
            if r.0 >= tick {
                r.1 += off;
            }
        }
        f.correction += off;
    }

    /// The mirror's actors: its own stepped (their walk, their walker's step against the static matter, their clips), corrected a
    /// little at each step; every animated actor's parts posed where its clips and root say (the server sends their state, never
    /// their parts' poses).
    fn mirror_actors(&mut self, dt: f64) {
        let own: Vec<String> = self.mirror.as_ref().map(|m| m.own_actors.iter().cloned().collect()).unwrap_or_default();
        let tick = self.tick;
        for id in own.clone() {
            let Some(i) = self.model_actors.index_of(&id) else { continue };
            if self.model_actors.list[i].ragdoll || self.model_actors.list[i].riding.is_some() {
                continue;
            }
            let seats = self.seat_places();
            let waters = self.water_places();
            let mut w = crate::model_actors::ActorWorld {
                objects: &mut self.objects,
                statics: &self.static_matter,
                still: &self.still_bodies.matter,
                physics: &mut self.physics,
                palette: &self.palette,
                seats: &seats,
                waters: &waters,
            };
            self.model_actors.step_only(&id, dt, tick, &mut w);
            let m = self.mirror.as_mut().unwrap();
            let f = m.foresight.entry(id.clone()).or_default();
            // (a sixth of what is left of a correction at each step: 90 % within 13 steps, no jump)
            let fix = f.correction / 6.0;
            f.correction -= fix;
            let a = &mut self.model_actors.list[i];
            if fix != DVec3::ZERO {
                if let Some(b) = a.body.as_mut() {
                    b.state.position += fix;
                }
                a.p = (DVec3::from_array(a.p) + fix).to_array();
            }
            // (its root as the server sends it, the walker's feet read at its walk, with what is left to put in it: the roots kept are
            // where it is meant to be, the next acknowledgment compared with them)
            let root = DVec3::from_array(a.p) + f.correction;
            f.roots.push_back((tick, root));
            while f.roots.len() > 240 {
                f.roots.pop_front();
            }
        }
        let focus = self.focus;
        for i in 0..self.model_actors.list.len() {
            let a = &mut self.model_actors.list[i];
            // (its own stepped already)
            let near = (DVec3::from_array(a.p) - focus).with_y(0.0).length() < crate::model_actors::FAR;
            if a.footing.is_some() && !own.contains(&a.id) && (near || a.goes_over()) {
                a.find_its_feet(&self.static_matter, dt);
            }
            if self.model_actors.list[i].riding.is_none() {
                self.pose_actor(i, tick);
            }
        }
        self.mirror_riders();
    }

    /// Model actor `i`'s animated parts where its clips and root say at step `tick` (a limp one, a limp limb left to its poses).
    fn pose_actor(&mut self, i: usize, tick: u64) {
        let a = &mut self.model_actors.list[i];
        if a.ragdoll {
            return;
        }
        let poses = a.animated_poses(tick);
        if a.riding.is_none() {
            if let Some(m) = self.mirror.as_mut().filter(|m| !m.at_frame.is_empty()) {
                for (k, p) in a.parts.iter().enumerate() {
                    if !a.limp.get(k).copied().unwrap_or(false) {
                        m.at_frame.remove(p);
                    }
                }
            }
        }
        for (k, pose) in poses.into_iter().enumerate() {
            if a.limp.get(k).copied().unwrap_or(false) {
                continue;
            }
            if let Some(o) = a.parts.get(k).and_then(|&p| self.objects.get_mut(p)) {
                o.position = DVec3::from_array(pose.0);
                o.rotation = DQuat::from_xyzw(pose.1[0], pose.1[1], pose.1[2], pose.1[3]);
            }
        }
    }

    /// The actors that ride a vehicle, on their seats where their vehicle is drawn now (never where the server had them a state ago:
    /// the driver slid behind its wheel), their parts posed there.
    pub fn mirror_riders(&mut self) {
        if !self.model_actors.list.iter().any(|a| a.riding.is_some()) {
            return;
        }
        let (seats, tick) = (self.seat_places(), self.tick);
        for i in 0..self.model_actors.list.len() {
            let a = &mut self.model_actors.list[i];
            let Some(&(p, yaw)) = a.riding.as_ref().and_then(|r| seats.get(r)) else { continue };
            (a.p, a.yaw) = (p, yaw);
            self.pose_actor(i, tick);
            if let Some(m) = self.mirror.as_mut() {
                m.at_frame.extend(self.model_actors.list[i].parts.iter().copied());
            }
        }
    }
}

impl VoxelWorld {
    /// The game's actions for the rules since the last call (a mirror's: its server's rules take them).
    pub fn take_mirror_actions(&mut self) -> Vec<crate::step_rules::StepAction> {
        std::mem::take(&mut self.rules_state.actions)
    }
}

impl VoxelWorld {
    /// Edited bricks of regional object `oid` as the server has them (`load_bricks`: the truth for those bricks), drawn.
    pub fn put_regional_bricks(&mut self, oid: ObjectId, bricks: Vec<(BrickKey, Vec<u8>)>) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let Some(part) = o.regional.as_deref_mut() else { return };
        part.drawn.extend(bricks.iter().map(|(k, _)| *k));
        let v = Arc::make_mut(&mut o.volume);
        part.regional.load_bricks(v, bricks);
        o.revision = o.revision.wrapping_add(1);
        if o.mode == Mode::Static {
            self.static_objects_dirty = true;
        }
    }

    /// A player's construction another made, made in this mirror as the server made it (its edited bricks come after).
    pub fn mirror_structure(&mut self, name: &str, label: Option<&str>, position: DVec3, rotation: DQuat, dims: [i32; 3]) -> Option<ObjectId> {
        self.create_structure(Some(name), label, position, rotation, glam::IVec3::from_array(dims)).ok()
    }
}

impl VoxelWorld {
    /// A ray against a mirror's moving objects (they have no bodies here: the queries' own cast reads none), cell by cell through
    /// each one's volume along the ray (`castSolid`'s walk): the nearest within `max` m, as a body's hit. Actors' parts are left to
    /// their own pick, the view's own objects out.
    pub(crate) fn mirror_object_ray(&self, origin: DVec3, d: DVec3, max: f64, skip: &dyn Fn(ObjectId) -> bool) -> Option<crate::queries::WorldRayHit> {
        let mut best: Option<crate::queries::WorldRayHit> = None;
        let mut limit = max;
        for (oid, o) in &self.objects {
            if o.mode == Mode::Static || o.body.is_some() || o.volume.solid_count == 0 {
                continue;
            }
            if self.visual_objects.contains(&oid) || self.model_actors.part_of.contains_key(&oid) || skip(oid) {
                continue;
            }
            let inv = o.rotation.conjugate();
            let p0 = inv * (origin - o.position) / VOXEL_SIZE_M;
            let v = inv * d / VOXEL_SIZE_M;
            let dims = o.volume.dims.as_dvec3();
            // (the ray's span inside the volume's box, in metres along it)
            let (mut t0, mut t1) = (0.0f64, limit);
            for a in 0..3 {
                if v[a].abs() < 1e-12 {
                    if p0[a] < 0.0 || p0[a] >= dims[a] {
                        t1 = -1.0;
                    }
                    continue;
                }
                let (ta, tb) = ((0.0 - p0[a]) / v[a], (dims[a] - p0[a]) / v[a]);
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            }
            if t0 > t1 {
                continue;
            }
            let start = p0 + v * (t0 + 1e-9);
            let mut cell = start.floor().as_ivec3().clamp(glam::IVec3::ZERO, o.volume.dims - 1);
            let step = glam::IVec3::new(v.x.signum() as i32, v.y.signum() as i32, v.z.signum() as i32);
            let mut next = DVec3::ZERO;
            let mut delta = DVec3::splat(f64::INFINITY);
            for a in 0..3 {
                if v[a].abs() > 1e-12 {
                    let edge = if v[a] > 0.0 { cell[a] as f64 + 1.0 } else { cell[a] as f64 };
                    next[a] = t0 + (edge - start[a]) / v[a];
                    delta[a] = 1.0 / v[a].abs();
                } else {
                    next[a] = f64::INFINITY;
                }
            }
            let (mut t, mut axis) = (t0, usize::MAX);
            let most = (o.volume.dims.x + o.volume.dims.y + o.volume.dims.z) as usize + 3;
            for _ in 0..most {
                if t > t1 || t > limit {
                    break;
                }
                let m = o.volume.get(cell.x, cell.y, cell.z);
                if m != 0 {
                    let mut n = DVec3::ZERO;
                    if axis < 3 {
                        n[axis] = -f64::from(step[axis]);
                    } else {
                        n = -d;
                    }
                    limit = t;
                    best = Some(crate::queries::WorldRayHit {
                        distance_m: t,
                        point: origin + d * t,
                        normal: (o.rotation * n).normalize_or_zero(),
                        material: m,
                        target: crate::queries::WorldHitTarget::DynamicBody(oid),
                    });
                    break;
                }
                axis = if next.x <= next.y && next.x <= next.z { 0 } else if next.y <= next.z { 1 } else { 2 };
                t = next[axis];
                next[axis] += delta[axis];
                cell[axis] += step[axis];
                if cell[axis] < 0 || cell[axis] >= o.volume.dims[axis] {
                    break;
                }
            }
        }
        best
    }
}

impl VoxelWorld {
    /// A scattered object the server changed (cut, blasted, felled), put in this mirror as the server sent it: its mark kept (`mark`,
    /// never intact again: the renderer takes it out of the terrain's tree, `draw_scattered`), and known by its id so that its column,
    /// made later, takes it rather than a copy of its own.
    pub fn adopt_scattered(&mut self, oid: ObjectId, mut mark: crate::object::ScatterMark) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        mark.born = u64::MAX;
        o.scatter = Some(mark);
        self.scatter_ids.insert(o.name.clone(), oid);
        let column = mark.column;
        if self.scatter_of.get(&column).is_some_and(|ids| !ids.contains(&oid)) {
            self.scatter_of.get_mut(&column).unwrap().push(oid);
        }
    }

    /// The object of scattered id `name` this mirror holds (one kept past its column's unload included).
    pub fn scattered_named(&self, name: &str) -> Option<ObjectId> {
        self.scatter_ids.get(name).copied().filter(|o| self.objects.contains_key(*o))
    }
}
