//! What a world keeps when it is saved and what a world made again from the same scene takes back (the oracle's `persistence.ts`, its
//! `serialize` and `restore`): only what differs from the scene. Its objects ([`ObjectSave`]: their cells when they changed, their pose,
//! their motion), its vehicles, its machines' joints, its scene's actors; its terrain goes as craters and edited bricks, its water as
//! tiles (`tp_net::save` codes all of them in records and knows when they changed).

use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tp_physics::{MountedPart, ObjectId, VehicleControls, VehicleSpec};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::object::{Mode, ObjectLight, ScatterMark};
use crate::supports::{Footing, RestsOn};
use crate::world::VoxelWorld;

/// A world as its scene made it: what a save is the difference to (its objects' names and revisions, its actors, its vehicles, how many
/// craters it had, its palette's size).
#[derive(Debug, Clone, Default)]
pub struct Baseline {
    /// Each object's revision, mode and place, by name.
    pub objects: FxHashMap<String, (u64, Mode, DVec3, DQuat)>,
    pub actors: FxHashSet<String>,
    pub vehicles: FxHashSet<u32>,
    pub craters: usize,
    pub palette: (usize, usize),
    /// How many models have a palette of their own.
    pub own_palettes: usize,
}

impl Baseline {
    /// `world` as it is now: taken once it is made from its scene, before anything is added to it.
    pub fn of(world: &VoxelWorld) -> Self {
        Self {
            objects: world.objects.values().filter(|o| o.scatter.is_none()).map(|o| (o.name.clone(), (o.revision, o.mode, o.position, o.rotation))).collect(),
            actors: world.model_actors.list.iter().map(|a| a.id.clone()).collect(),
            vehicles: world.vehicle_ids.iter().copied().collect(),
            craters: world.terrain.crater_field.list.len(),
            palette: (world.palette.len(), world.palette.looks().len()),
            own_palettes: world.palette.own().len(),
        }
    }
}

/// A scattered object's mark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScatterSave {
    pub rule: usize,
    pub seed: i32,
    pub column: (i32, i32),
    pub at: ([f64; 3], [f64; 4]),
    pub decor: bool,
}

/// An object as it is saved, its cells apart ([`ObjectSave::bricks`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObjectSave {
    pub name: String,
    pub mode: u8,
    pub p: [f64; 3],
    pub q: [f64; 4],
    pub v: [f64; 3],
    pub w: [f64; 3],
    pub asleep: bool,
    pub dims: [i32; 3],
    pub density: f64,
    pub label: Option<String>,
    /// Whether it carries its cells (`bricks`): one whose cells are its scene's leaves them out.
    pub cells: bool,
    /// What it is besides: a fragment, felled, freed, a flying chunk's, laid in the terrain where it lands, bearing itself.
    pub fragment: bool,
    pub felled: bool,
    pub freed: bool,
    pub chunk: bool,
    pub deposit: bool,
    pub structure: bool,
    /// A regional object (its edited bricks alone its cells), a player's construction.
    pub regional: bool,
    pub construction: bool,
    /// What it rests on: the terrain (`""`), an object's name.
    pub rests_on: Option<String>,
    /// Where it is held, when that is by what it touched and not by its lowest cells: the support's places, its own column and lowest cell over each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub feet: Vec<([f64; 3], (i32, i32))>,
    pub cuts: Vec<([f64; 3], [f64; 3])>,
    /// Its lights: place, colour, intensity, radius.
    pub lights: Vec<[f32; 8]>,
    pub scatter: Option<ScatterSave>,
    /// A soft one's nodes' displacements (m).
    pub lattice: Option<Vec<f32>>,
    /// What its cells are painted with: its model, the part of it, the cell of that part its corner is ([`VoxelWorld::paint_named`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paint: Option<(String, Option<usize>, [i32; 3])>,
    /// Its bricks (key, runs): apart from the rest, coded by itself.
    #[serde(skip)]
    pub bricks: Vec<(u32, Vec<u8>)>,
}

fn mode_u8(m: Mode) -> u8 {
    match m {
        Mode::Static => 0,
        Mode::Rigid => 1,
        Mode::Soft => 2,
        Mode::Fluid => 3,
        Mode::Debris => 4,
        Mode::Kinematic => 5,
    }
}

fn mode_of(v: u8) -> Mode {
    [Mode::Static, Mode::Rigid, Mode::Soft, Mode::Fluid, Mode::Debris, Mode::Kinematic].get(v as usize).copied().unwrap_or_default()
}

fn runs_of(v: &SparseVolume, k: BrickKey) -> Vec<u8> {
    match v.bricks.get(&k) {
        Some(b) => tp_voxel::encode_brick_vec(&b.cells),
        None => tp_voxel::encode_brick_vec(&[v.uniform_at(k); BRICK_CELLS]),
    }
}

/// A volume of `dims` made of `bricks`.
pub fn volume_of(dims: [i32; 3], bricks: &[(u32, Vec<u8>)]) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::from_array(dims));
    for (k, runs) in bricks {
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        tp_voxel::decode_brick_rle(runs, &mut cells);
        if cells.iter().all(|&c| c == cells[0]) {
            if cells[0] != 0 {
                v.set_uniform(BrickKey(*k), cells[0]);
            }
        } else {
            v.replace_brick_cells(BrickKey(*k), cells, None);
        }
    }
    v
}

/// A wheel as it is saved: its steering, its turn, its suspension, whether lost, how a crash bent it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WheelSave {
    pub steer: f64,
    pub spin: f64,
    pub length: f64,
    pub toe: f64,
    pub camber: f64,
    pub pushed: Option<[f64; 3]>,
    pub lost: bool,
}

/// A vehicle as it is saved: its number, its chassis' name, its spec and its parts when its scene did not make it, its state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VehicleSave {
    pub id: u32,
    pub chassis: String,
    pub spec: Option<VehicleSpec>,
    /// Its parts: object, wheel, rest (centre and rotation in the chassis' frame), spin, dims.
    #[allow(clippy::type_complexity)]
    pub parts: Vec<(String, Option<usize>, Option<([f64; 3], [f64; 4])>, f64, [f64; 3])>,
    pub wheels: Vec<WheelSave>,
    pub spin: f64,
    pub wrecked: bool,
    /// Its autopilot: the path, the next point, the pace, the controls in effect.
    pub pilot: Option<(Vec<Vec<f64>>, i64, f64)>,
    pub controls: VehicleControls,
}

/// The machines as they are saved: each joint's coordinate, motor's clock, goal, rate and spec, each driven object's clock.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachinesSave {
    pub joints: Vec<([f64; 4], Value)>,
    pub drives: Vec<f64>,
}

/// A model actor as it is saved: the spec it is made from, its root, heading and clips, its path's leg; a limp one's parts' poses (7
/// numbers each).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActorSave {
    pub id: String,
    pub made: Value,
    pub p: [f64; 3],
    pub yaw: f64,
    pub clip: usize,
    pub time: f64,
    pub leg: usize,
    pub limp: Option<Vec<f64>>,
}

/// The columns loaded with a saved world under its moving bodies, at most.
const GROUND_MOST: usize = 48;

impl VoxelWorld {
    /// The ground under the bodies of a world just loaded, made now, its columns side by side, those of the bodies awake first; how many were missing. Asked of the
    /// terrain's threads at the first step instead, it came a second later, and until then each contact read the relief it would be made from (sixteen steps of 76 to
    /// 190 ms in a world where trees had been cut). Kept a few seconds, for the bodies to lie down on it; past [`GROUND_MOST`] columns, the others come as before.
    pub fn load_ground_under_bodies(&mut self) -> usize {
        if self.terrain.job_ro.is_none() {
            return 0;
        }
        let bodies = self.objects.values().filter(|o| o.mode == Mode::Rigid);
        let mut bodies: Vec<(bool, DVec3, DVec3)> = bodies
            .filter_map(|o| self.physics.body_pose(o.body?).map(|b| (b.4, o.world_aabb())))
            .map(|(asleep, (lo, hi))| (asleep, lo, hi))
            .collect();
        bodies.sort_by_key(|b| b.0);
        let mut seen = FxHashSet::default();
        let columns = bodies.iter().flat_map(|b| self.terrain.columns_under(b.1, b.2, 0.3));
        let columns: Vec<(i32, i32)> = columns.filter(|k| seen.insert(*k)).take(GROUND_MOST).collect();
        let missing = columns.iter().filter(|k| !self.terrain.columns.contains_key(k)).count();
        for k in &columns {
            let until = self.columns_wanted.entry(*k).or_insert(0);
            *until = (*until).max(self.tick + 300);
        }
        self.terrain.ensure_columns(&columns, self.tick);
        missing
    }
}

impl VoxelWorld {
    /// Object `oid` as it is saved; `cells`: with its cells (of a regional one, its edited bricks).
    pub fn save_object(&self, oid: ObjectId, cells: bool) -> Option<ObjectSave> {
        let o = self.objects.get(oid)?;
        let (mut p, mut q, mut v, mut w, mut asleep) = (o.position, o.rotation, o.velocity, o.angular_velocity, false);
        if let Some(b) = o.body.filter(|_| o.mode != Mode::Static).and_then(|h| self.physics.body_pose(h)) {
            (p, q, v, w, asleep) = b;
        }
        // (held until its ground is loaded: it goes on from here with the motion it had, in the world loaded too)
        if let Some(kept) = o.body.and_then(|h| self.physics.held_motion(h)) {
            ((v, w), asleep) = (kept, false);
        }
        let mut bricks = Vec::new();
        if let Some(part) = o.regional.as_deref() {
            let mut keys: Vec<BrickKey> = part.regional.edited.iter().copied().collect();
            keys.sort_unstable_by_key(|k| k.0);
            bricks = keys
                .into_iter()
                .map(|k| {
                    let runs = if part.regional.known.contains(&k) {
                        runs_of(&o.volume, k)
                    } else {
                        part.regional.stored.get(&k).cloned().unwrap_or_else(|| tp_voxel::encode_brick_vec(&[0u8; BRICK_CELLS]))
                    };
                    (k.0, runs)
                })
                .collect();
        } else if cells {
            let mut keys: Vec<BrickKey> = o.volume.bricks.keys().chain(o.volume.uniform.keys()).copied().collect();
            keys.sort_unstable_by_key(|k| k.0);
            keys.dedup();
            bricks = keys.into_iter().map(|k| (k.0, runs_of(&o.volume, k))).collect();
        }
        Some(ObjectSave {
            name: o.name.clone(),
            mode: mode_u8(o.mode),
            p: p.to_array(),
            q: q.to_array(),
            v: v.to_array(),
            w: w.to_array(),
            asleep,
            dims: o.volume.dims.to_array(),
            density: o.density_scale,
            label: o.label.clone(),
            cells: cells && o.regional.is_none(),
            fragment: o.fragment,
            felled: o.felled,
            freed: o.freed.is_some(),
            chunk: o.chunk,
            deposit: o.deposit,
            structure: o.structure.is_some(),
            regional: o.regional.is_some(),
            construction: o.regional.as_deref().is_some_and(|r| r.construction),
            feet: o.footprint.as_ref().filter(|f| f.touched).map_or_else(Vec::new, |f| (0..f.cells.len()).filter(|&i| f.held[i]).map(|i| (f.cells[i].to_array(), f.at[i])).collect()),
            rests_on: o.rests_on.and_then(|r| match r {
                RestsOn::Terrain => Some(String::new()),
                RestsOn::Object(s) => self.objects.get(s).map(|s| s.name.clone()),
            }),
            cuts: o.cut_planes.iter().map(|(p, n)| (p.to_array(), n.to_array())).collect(),
            lights: o
                .lights
                .iter()
                .map(|l| [l.local_pos.x, l.local_pos.y, l.local_pos.z, l.color.x, l.color.y, l.color.z, l.intensity, l.radius])
                .collect(),
            scatter: o.scatter.map(|m| ScatterSave {
                rule: m.rule,
                seed: m.seed,
                column: m.column,
                at: (m.stamped_at.0.to_array(), m.stamped_at.1.to_array()),
                decor: m.decor,
            }),
            lattice: o.soft.as_ref().map(|s| s.nodes.iter().flat_map(|n| (n.p - n.rest).to_array().map(|v| v as f32)).collect()),
            paint: o.volume.paint.as_ref().map(|p| (p.colours.palette().to_string(), p.colours.part(), p.at.to_array())),
            bricks,
        })
    }

    /// Object `s` put back: its scene's of that name as it was saved, a scattered one out of its terrain, else one made. What it rests on
    /// is given after, once every object is there ([`Self::load_rests`]).
    pub fn load_object(&mut self, s: &ObjectSave) -> Option<ObjectId> {
        let (p, q) = (DVec3::from_array(s.p), DQuat::from_array(s.q).normalize());
        let (v, w) = (DVec3::from_array(s.v), DVec3::from_array(s.w));
        let mode = mode_of(s.mode);
        let there = if s.scatter.is_some() { self.scattered_named(&s.name) } else { self.objects.iter().find(|(_, o)| o.name == s.name).map(|(id, _)| id) };
        if s.regional {
            let oid = match there {
                Some(o) => o,
                None if s.construction => self.mirror_structure(&s.name, s.label.as_deref(), p, q, s.dims)?,
                None => return None,
            };
            self.put_regional_bricks(oid, s.bricks.iter().map(|(k, r)| (BrickKey(*k), r.clone())).collect());
            return Some(oid);
        }
        let paint = s.paint.as_ref().and_then(|(id, part, at)| self.paint_named(id, *part, *at));
        let oid = match there {
            Some(oid) => {
                let o = self.objects.get_mut(oid)?;
                if s.cells {
                    o.revision = o.revision.wrapping_add(1);
                    let paint = paint.or_else(|| o.volume.paint.clone());
                    o.volume = Arc::new(volume_of(s.dims, &s.bricks).painted_as(paint));
                }
                oid
            }
            None if !s.cells => return None,
            None => {
                // (static at first: its body made below, where it is)
                let first = if mode == Mode::Soft { Mode::Soft } else { Mode::Static };
                self.add_object_with_density_scale(s.name.clone(), first, volume_of(s.dims, &s.bricks).painted_as(paint), p, q, s.density)
            }
        };
        let was = self.objects[oid].mode;
        {
            let palette = Arc::clone(&self.palette);
            let o = &mut self.objects[oid];
            o.density_scale = s.density;
            if s.cells {
                o.mass = o.estimate_mass(&palette) * s.density;
            }
            (o.label, o.fragment, o.felled, o.chunk, o.deposit) = (s.label.clone(), s.fragment, s.felled, s.chunk, s.deposit);
            // (a piece cut off too, whose step it was made is not kept: looked at again until it lies, or it moved for good)
            o.freed = (s.freed || s.fragment).then_some(0);
            let (cells, at): (Vec<DVec3>, Vec<(i32, i32)>) = s.feet.iter().map(|(p, at)| (DVec3::from_array(*p), *at)).unzip();
            o.footprint = (!cells.is_empty()).then(|| Footing { held: vec![true; cells.len()], count: cells.len(), cells, at, key: o.volume.dims, touched: true });
            o.cut_planes = s.cuts.iter().map(|(p, n)| (DVec3::from_array(*p), DVec3::from_array(*n))).collect();
            o.lights = s
                .lights
                .iter()
                .map(|l| ObjectLight { local_pos: Vec3::new(l[0], l[1], l[2]), color: Vec3::new(l[3], l[4], l[5]), intensity: l[6], radius: l[7] })
                .collect();
        }
        match mode {
            // (a machine's: its drive poses it)
            Mode::Kinematic if was == Mode::Kinematic => {}
            Mode::Static | Mode::Debris | Mode::Fluid | Mode::Kinematic => {
                if let Some(h) = self.objects[oid].body.take() {
                    self.physics.remove_body(h);
                }
                let o = &mut self.objects[oid];
                (o.position, o.rotation) = (p, q);
                (o.velocity, o.angular_velocity) = (DVec3::ZERO, DVec3::ZERO);
                // (a chunk caught in its flight falls on as a body)
                if mode == Mode::Debris {
                    o.chunk = false;
                    self.attach_dynamic_body(oid, v, w, true);
                } else {
                    o.mode = Mode::Static;
                    // (a chunk at rest: looked at again with the others, as before it was saved)
                    if s.chunk && mode == Mode::Static && self.mirror.is_none() {
                        let feet = tp_physics::FlyingChunk::compute_feet(&o.volume).1;
                        self.settled_round.0.push(crate::fractures::Settled { id: oid, feet, wedged: false, around: None });
                    }
                }
            }
            Mode::Rigid => {
                let o = &mut self.objects[oid];
                (o.position, o.rotation) = (p, q);
                if s.cells || o.body.is_none() || was != Mode::Rigid {
                    self.attach_dynamic_body(oid, v, w, s.fragment);
                } else if let Some(rb) = o.body.and_then(|h| self.physics.bodies.get_mut(h)) {
                    let at = self.physics.origin.world_to_rapier(p);
                    rb.set_position(
                        rapier3d::prelude::Pose::from_parts(at, rapier3d::prelude::Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32)),
                        true,
                    );
                    rb.set_linvel(rapier3d::prelude::Vector::new(v.x as f32, v.y as f32, v.z as f32), true);
                    rb.set_angvel(rapier3d::prelude::Vector::new(w.x as f32, w.y as f32, w.z as f32), true);
                }
            }
            Mode::Soft => {
                let o = &mut self.objects[oid];
                (o.position, o.rotation, o.velocity, o.angular_velocity) = (p, q, v, w);
                if let Some(h) = o.body.take() {
                    self.physics.remove_body(h);
                }
                self.reread_lattice(oid);
                if let Some(off) = &s.lattice {
                    self.set_mirror_lattice(oid, off);
                }
                self.attach_soft_carrier(oid);
            }
        }
        if s.asleep {
            if let Some(h) = self.objects[oid].body {
                self.physics.lay_asleep(h);
            }
        }
        if s.structure && self.objects[oid].mode == Mode::Static {
            self.enable_structure(oid);
        } else {
            self.objects[oid].structure = None;
        }
        if let Some(m) = &s.scatter {
            let at = (DVec3::from_array(m.at.0), DQuat::from_array(m.at.1));
            self.adopt_scattered(oid, ScatterMark { rule: m.rule, seed: m.seed, column: m.column, stamped_at: at, born: u64::MAX, decor: m.decor });
        }
        self.static_objects_dirty = true;
        Some(oid)
    }

    /// A model actor's part as it was (its cells alone: its actor poses it).
    pub fn load_part(&mut self, s: &ObjectSave) -> Option<ObjectId> {
        let oid = self.objects.iter().find(|(_, o)| o.name == s.name).map(|(id, _)| id)?;
        let o = &mut self.objects[oid];
        o.volume = Arc::new(volume_of(s.dims, &s.bricks).painted_as(o.volume.paint.clone()));
        o.revision = o.revision.wrapping_add(1);
        Some(oid)
    }

    /// What each object loaded rests on, by name (`""`: the terrain).
    pub fn load_rests(&mut self, rests: &[(ObjectId, String)]) {
        let by_name: FxHashMap<String, ObjectId> = self.objects.iter().map(|(id, o)| (o.name.clone(), id)).collect();
        for (oid, on) in rests {
            let on = if on.is_empty() { Some(RestsOn::Terrain) } else { by_name.get(on).map(|&o| RestsOn::Object(o)) };
            if let Some(o) = self.objects.get_mut(*oid) {
                o.rests_on = on;
                // (made again when it is asked for, by its lowest cells; one held by what it touched keeps what it was saved with)
                o.footprint = o.footprint.take().filter(|f| f.touched);
            }
        }
    }

    /// An object of the scene that is no more (a scattered one: never made again).
    pub fn load_gone(&mut self, name: &str) {
        let there = self.scattered_named(name).and_then(|o| self.objects.get(o)).and_then(|o| Some((o.scatter?, o.volume.dims.to_array())));
        if let Some((mark, dims)) = there.or_else(|| self.scattered_by_name(name)) {
            self.gone_scatter.push((name.to_string(), mark, dims));
        }
        self.released_scatter.insert(name.to_string());
        if let Some(oid) = self.scattered_named(name) {
            self.remove_object(oid);
        }
        while let Some(oid) = self.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id) {
            self.remove_object(oid);
        }
    }

    /// The scattered object of id `name` (`…:<column x>:<column z>:<n>`) as its generator makes it: its mark and its dims.
    fn scattered_by_name(&mut self, name: &str) -> Option<(ScatterMark, [i32; 3])> {
        let mut it = name.rsplitn(4, ':');
        let (_, cz, cx) = (it.next()?.parse::<i32>().ok()?, it.next()?.parse::<i32>().ok()?, it.next()?.parse::<i32>().ok()?);
        let side = f64::from(crate::terrain_stream::COL_SIDE);
        let (lo, hi) = ([f64::from(cx) * side, -1e6, f64::from(cz) * side], [f64::from(cx + 1) * side, 1e6, f64::from(cz + 1) * side]);
        let s = self.terrain.with_job(|job| job.instances_in(lo, hi).into_iter().find(|s| s.id == name)).flatten()?;
        let at = (DVec3::from_array(s.position), s.rotation);
        Some((ScatterMark { rule: s.rule_index, seed: s.seed, column: (s.col_x, s.col_z), stamped_at: at, born: u64::MAX, decor: false }, s.dims))
    }

    /// The scattered objects that are no more since the last call (a save's, a server's): its renderer takes them out of the terrain's
    /// tree, which its generator stamps them in.
    pub fn take_gone_scatter(&mut self) -> Vec<(String, ScatterMark, [i32; 3])> {
        std::mem::take(&mut self.gone_scatter)
    }

    /// Vehicle `i` as it is saved; `made`: its scene did not make it (its spec and parts with it).
    pub fn save_vehicle(&self, i: usize, made: bool) -> Option<VehicleSave> {
        let (v, id) = (self.vehicles.get(i)?, *self.vehicle_ids.get(i)?);
        let name = |o: ObjectId| self.objects.get(o).map(|o| o.name.clone());
        Some(VehicleSave {
            id,
            chassis: name(v.id)?,
            spec: made.then(|| v.spec.clone()),
            parts: if made {
                v.parts
                    .iter()
                    .filter_map(|p| Some((name(p.object)?, p.wheel, p.rest.map(|(c, q)| (c.to_array(), q.to_array())), p.spin, p.dims.to_array())))
                    .collect()
            } else {
                Vec::new()
            },
            wheels: v
                .wheels
                .iter()
                .map(|w| WheelSave { steer: w.steer, spin: w.spin, length: w.length, toe: w.toe, camber: w.camber, pushed: w.pushed.map(|p| p.to_array()), lost: w.lost })
                .collect(),
            spin: v.spin,
            wrecked: v.wrecked,
            pilot: v.pilot.as_ref().map(|p| (p.path.clone(), p.next, p.pace)),
            controls: if v.pilot.is_some() { v.controls } else { VehicleControls { brake: 1.0, ..Default::default() } },
        })
    }

    /// A vehicle put back on its chassis (its objects loaded before): made again, or its scene's as it was.
    pub fn load_vehicle(&mut self, s: &VehicleSave) -> bool {
        let by_name = |w: &Self, n: &str| w.objects.iter().find(|(_, o)| o.name == n).map(|(id, _)| id);
        let Some(chassis) = by_name(self, &s.chassis) else { return false };
        let i = match self.vehicles.iter().position(|v| v.id == chassis) {
            Some(i) => {
                // (its body made again with its cells: weighed again, and the vehicle's)
                let (body, mass) = (self.objects[chassis].body, self.vehicles[i].spec.mass);
                if let Some(b) = body.filter(|b| *b != self.vehicles[i].body) {
                    self.vehicles[i].body = b;
                    if let Some(m) = mass {
                        let had = self.objects[chassis].mass;
                        if had > 0.0 {
                            crate::vehicles_world::scale_mass(&mut self.physics, b, m / had);
                            self.objects[chassis].mass = m;
                        }
                    }
                }
                i
            }
            None => {
                let (Some(spec), Some(body)) = (s.spec.clone(), self.objects[chassis].body) else { return false };
                self.make_vehicle(chassis, body, spec, &FxHashMap::default());
                let i = self.vehicles.len() - 1;
                let mut parts = Vec::new();
                for (name, wheel, rest, spin, dims) in &s.parts {
                    let Some(o) = by_name(self, name) else { continue };
                    if wheel.is_none_or(|w| s.wheels.get(w).is_none_or(|w| !w.lost)) {
                        if let Some(h) = self.objects[o].body.take() {
                            self.physics.remove_body(h);
                        }
                        self.objects[o].mode = Mode::Kinematic;
                    }
                    let rest = rest.map(|(c, q)| (DVec3::from_array(c), DQuat::from_array(q)));
                    parts.push(MountedPart { object: o, wheel: *wheel, rest, spin: *spin, dims: DVec3::from_array(*dims) });
                }
                self.vehicles[i].parts = parts;
                i
            }
        };
        self.renumber_vehicle(i, s.id);
        let v = &mut self.vehicles[i];
        for (w, n) in v.wheels.iter_mut().zip(&s.wheels) {
            (w.steer, w.spin, w.length, w.toe, w.camber, w.lost) = (n.steer, n.spin, n.length, n.toe, n.camber, n.lost);
            w.pushed = n.pushed.map(DVec3::from_array);
        }
        (v.spin, v.wrecked, v.controls) = (s.spin, s.wrecked, s.controls);
        v.pilot = s.pilot.as_ref().map(|(path, next, pace)| tp_physics::Pilot { path: path.clone(), next: *next, pace: *pace });
        // (its wheels and parts on it where it is: asleep, it would leave them where its scene had them)
        let (p, q) = (self.objects[chassis].position, self.objects[chassis].rotation);
        for m in &v.parts {
            let (at, turn) = match (m.wheel, m.rest) {
                (Some(k), _) if v.wheels.get(k).is_some_and(|w| !w.lost) => tp_physics::wheel_pose(p, q, &v.spec.wheels[k], &v.wheels[k], m.dims),
                (None, Some(rest)) => tp_physics::part_pose(p, q, rest, m.spin * v.spin, m.dims),
                _ => continue,
            };
            if let Some(o) = self.objects.get_mut(m.object) {
                (o.position, o.rotation) = (at, turn);
            }
        }
        true
    }

    /// The machines as they are saved.
    pub fn save_machines(&self) -> MachinesSave {
        MachinesSave {
            joints: self.machines.kinematic_joints.iter().map(|j| ([j.q, j.tau, j.goal, j.rate], serde_json::to_value(&j.spec).unwrap_or_default())).collect(),
            drives: self.machines.drives.iter().map(|d| d.time).collect(),
        }
    }

    /// The machines as they were saved (those of the same scene: as many joints and drives).
    pub fn load_machines(&mut self, s: &MachinesSave) {
        let m = &mut self.machines;
        if m.kinematic_joints.len() != s.joints.len() || m.drives.len() != s.drives.len() {
            return;
        }
        for (j, ([q, tau, goal, rate], spec)) in m.kinematic_joints.iter_mut().zip(&s.joints) {
            (j.q, j.tau, j.goal, j.rate) = (*q, *tau, *goal, *rate);
            if let Ok(spec) = serde_json::from_value(spec.clone()) {
                j.spec = spec;
            }
        }
        for (d, t) in m.drives.iter_mut().zip(&s.drives) {
            d.time = *t;
        }
        m.rigid.iter_mut().for_each(|l| l.built = None);
    }

    /// Model actor `i` as it is saved.
    pub fn save_actor(&self, i: usize) -> Option<ActorSave> {
        let a = self.model_actors.list.get(i)?;
        let limp = a.ragdoll.then(|| {
            a.parts
                .iter()
                .flat_map(|&p| {
                    let (p, q) = self.objects.get(p).map_or((DVec3::ZERO, DQuat::IDENTITY), |o| (o.position, o.rotation));
                    [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                })
                .collect()
        });
        let mut made = a.made.clone();
        if let Some(o) = made.as_object_mut() {
            o.remove("from");
        }
        Some(ActorSave { id: a.id.clone(), made, p: a.p, yaw: a.yaw, clip: a.clip, time: a.time, leg: a.leg, limp })
    }

    /// An actor put back: its scene's where it was, or made again from its spec; limp where its parts lay.
    pub fn load_actor(&mut self, s: &ActorSave) -> Result<(), String> {
        if self.model_actors.index_of(&s.id).is_none() {
            let mut spec = s.made.clone();
            if !spec.is_object() {
                return Err(format!("{}: no spec", s.id));
            }
            spec["type"] = Value::String("actor-spawn/v1".into());
            spec["position"] = serde_json::json!(s.p);
            spec["yaw"] = serde_json::json!(s.yaw);
            if let crate::commands::CommandOutcome::Refused(why) = self.apply_command_here(crate::commands::Command::ModelActor(spec)) {
                return Err(why);
            }
        }
        let i = self.model_actors.index_of(&s.id).ok_or_else(|| format!("{}: not made", s.id))?;
        let a = &mut self.model_actors.list[i];
        (a.p, a.yaw, a.time, a.leg) = (s.p, s.yaw, s.time, s.leg);
        if a.skeleton.as_ref().is_some_and(|k| s.clip < k.clips.len()) {
            a.clip = s.clip;
        }
        if let Some(b) = a.body.as_mut() {
            b.state.position = DVec3::from_array(s.p);
        }
        if let Some(poses) = &s.limp {
            let parts = a.parts.clone();
            let c = serde_json::json!({ "type": "actor/v1", "id": s.id, "ragdoll": true });
            self.apply_command_here(crate::commands::Command::ModelActor(c));
            for (p, o) in poses.chunks_exact(7).zip(parts) {
                let (at, q) = (DVec3::new(p[0], p[1], p[2]), DQuat::from_xyzw(p[3], p[4], p[5], p[6]).normalize());
                let Some(x) = self.objects.get_mut(o) else { continue };
                (x.position, x.rotation) = (at, q);
                if let Some(rb) = x.body.and_then(|h| self.physics.bodies.get_mut(h)) {
                    let to = self.physics.origin.world_to_rapier(at);
                    let r = rapier3d::prelude::Rotation::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32);
                    rb.set_position(rapier3d::prelude::Pose::from_parts(to, r), true);
                    rb.set_linvel(rapier3d::prelude::Vector::ZERO, true);
                    rb.set_angvel(rapier3d::prelude::Vector::ZERO, true);
                }
            }
        }
        Ok(())
    }

    /// The world's own counters, as they are saved and put back: its step and time, its placed objects' and added vehicles' numbers, its
    /// rules' random numbers' state.
    pub fn save_counters(&self) -> Value {
        serde_json::json!({
            "tick": self.tick, "time": self.time_s, "placed": self.placed_seq, "added": self.added_vehicles, "group": self.spawn_group_seq,
            "random": self.rules_state.seed, "rules": self.rules.save(),
        })
    }

    pub fn load_counters(&mut self, v: &Value) {
        let n = |k: &str| v.get(k).and_then(Value::as_u64);
        self.tick = n("tick").unwrap_or(self.tick);
        self.time_s = v.get("time").and_then(Value::as_f64).unwrap_or(self.time_s);
        self.placed_seq = n("placed").unwrap_or(0).max(self.placed_seq);
        self.added_vehicles = n("added").unwrap_or(0).max(self.added_vehicles);
        self.spawn_group_seq = n("group").unwrap_or(0).max(self.spawn_group_seq);
        if let Some(s) = n("random").filter(|s| *s != 0) {
            self.rules_state.seed = s as u32;
        }
        self.rules_saved = v.get("rules").cloned().filter(|r| !r.is_null());
        if let Some(r) = self.rules_saved.clone() {
            self.rules.load(&r);
        }
    }

    /// Whether nothing is on its way that a save would lose: no grain in flight, no blast being carved, no object being broken.
    pub fn is_quiet(&self) -> bool {
        self.granular.grains.is_empty() && self.terrain.active_blasts.is_empty() && !self.fractures.busy() && self.cuts_shared.is_empty() && self.islands_beside.is_quiet() && self.flying_chunks.is_empty()
    }
}
