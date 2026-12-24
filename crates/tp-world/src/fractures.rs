//! The fractures of the world (`fractureBody`, `stepFractures`, `flushFragments`, `throwLumps`, `freezeResting`, `voxel-world.ts`): an
//! object broken is queued, read on a thread of its own, then written and its pieces put in the world in one step: the largest as bodies within
//! the world's budget, the large ones past them flying without a body, the rest as lumps (grains) thrown over the steps, the crumbs as
//! dust.
//!
//! The read ends at a step set by how much there is to read ([`READ_BRICKS`]), never by the clock (the oracle reads a blast's while its step
//! has room, 6 ms at least). An object written while it is read is not read again: the bricks written are merged with what left.

use std::collections::VecDeque;
use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3, Vec3};
use tp_math::{Mulberry32, js_cbrt, js_round};
use tp_physics::granular::MAX_GRAINS;
use tp_physics::granular_throw::{GrainBlast, thrown_velocity};
use tp_physics::{
    BrickBefore, CORE_KEY, CollisionFilterMeta, DustCloudEvent, FractureJob, FractureMask, FracturePiece, FracturePlan, FractureSettings, ObjectId, RUBBLE_VOXELS,
    blast_plan, core_parts, densities, whole_plan,
};
use tp_voxel::{BrickKey, SparseVolume, VOXEL as VOXEL_SIZE_M};

use crate::grain_world::WorldGrains;
use crate::object::{Mode, VoxelObject, piece_name};
use crate::supports::{RestsOn, SupportRegion};
use crate::world::VoxelWorld;

/// The steps a fracture's read is given: two, and one for each so many bricks it may read.
pub const READ_BRICKS: usize = 1000;
/// Bricks of lumps thrown a step (`LUMP_BRICKS`); with no room among the grains, those laid at once (`LUMP_LAID`).
const LUMP_BRICKS: usize = 128;
const LUMP_LAID: usize = 1;
/// The fractures of one object at most (its blasts').
const PER_OBJECT: usize = 2;
/// A piece of a fracture is not broken again by a blow before this many steps (`FRACTURE_REST`).
const FRACTURE_REST: u64 = 120;
/// The least spin of a piece that flies (`CHUNK_TUMBLE`, rad/s).
const CHUNK_TUMBLE: f64 = 1.5;
/// The push of what a structure's wave breaks (`STRUCT_PUSH`).
const STRUCT_PUSH: f64 = 0.5;

/// A blast as a fracture reads it: its centre in the world, its force, what it reaches (m) and its crater's core there; or the cells of a
/// structure's wave only.
pub(crate) struct BlastReach {
    pub center: DVec3,
    pub force: f64,
    pub reach: f64,
    pub core: f64,
    pub mask: Option<FractureMask>,
}

/// A fracture queued.
pub struct Fracture {
    pub body: ObjectId,
    pub plan: FracturePlan,
    reading: Option<Reading>,
    /// Its blast's centre and force; `None`: a body broken whole.
    blast: Option<(DVec3, f64)>,
}

/// A fracture's read under way: the object's matter as it began, the step it is taken at.
struct Reading {
    volume: Arc<SparseVolume>,
    due: u64,
    #[cfg(not(target_arch = "wasm32"))]
    thread: std::thread::JoinHandle<FractureJob>,
    #[cfg(target_arch = "wasm32")]
    job: FractureJob,
}

/// A job read to its end.
fn read_whole(mut job: FractureJob, volume: &SparseVolume) -> FractureJob {
    while !job.done {
        job.step(volume, 0, usize::MAX);
    }
    job
}

impl Reading {
    fn begin(job: FractureJob, volume: Arc<SparseVolume>, tick: u64) -> Self {
        let all = volume.bricks.len() + volume.uniform.len();
        let near = job.plan_box().map_or(all, |b| ((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) / 4096.0) as usize);
        let due = tick + 2 + (all.min(near) / READ_BRICKS) as u64;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let v = Arc::clone(&volume);
            Self { volume, due, thread: std::thread::spawn(move || read_whole(job, &v)) }
        }
        #[cfg(target_arch = "wasm32")]
        Self { volume, due, job }
    }

    /// The job done, and the matter it read.
    fn take(self) -> Option<(FractureJob, Arc<SparseVolume>)> {
        #[cfg(not(target_arch = "wasm32"))]
        let job = self.thread.join().ok()?;
        #[cfg(target_arch = "wasm32")]
        let job = read_whole(self.job, &self.volume);
        Some((job, self.volume))
    }
}

/// The lumps of one fracture still to throw: the bricks of its small pieces.
struct Lumps {
    parent: GrainParentOf,
    bricks: Vec<(BrickKey, Option<tp_voxel::Cells>, u8)>,
    next: usize,
    count: u32,
    blast: Option<(DVec3, f64)>,
    sides: Sides,
    free: DVec3,
    rng: Mulberry32,
}

/// The pose and velocity of the object lumps leave.
#[derive(Clone, Copy)]
struct GrainParentOf {
    position: DVec3,
    rotation: DQuat,
    velocity: DVec3,
}

/// What came of the fractures since the start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FractureStats {
    pub done: u64,
    pub cells: u64,
    pub bodies: u64,
    pub chunks: u64,
    pub lumps: u64,
    /// Crumbs gone as dust (cells).
    pub dust: u64,
    /// Fragments at rest frozen to make room.
    pub frozen: u64,
    /// Chunks at rest that fell again, nothing under them any more (`fellAgain`).
    pub fell_again: u64,
    /// Cells of ground laid in the terrain where their chunk came to rest.
    pub deposited: u64,
}

/// The scene's `world.fracture…`, `world.blast…` over the oracle's.
pub(crate) fn fracture_settings_of(w: &tp_scene::WorldSettings) -> FractureSettings {
    let d = FractureSettings::default();
    let or = |v: Option<u32>, d: usize| v.map_or(d, |v| v as usize);
    FractureSettings {
        pieces: or(w.fracture_pieces, d.pieces),
        blast_pieces: or(w.blast_pieces, d.blast_pieces),
        bodies: or(w.fracture_bodies, d.bodies),
        blast_bodies: or(w.blast_bodies, d.blast_bodies),
        budget: or(w.fragment_budget, d.budget),
        chunks: or(w.fracture_chunks, d.chunks),
        blast_split: or(w.blast_split, d.blast_split),
        regional: or(w.regional_fractures, d.regional),
    }
}

#[derive(Default)]
pub struct Fractures {
    pub settings: FractureSettings,
    pub queue: Vec<Fracture>,
    lumps: VecDeque<Lumps>,
    /// The bodies of fragments as counted at a step, and the step no more could be made ([`VoxelWorld::fragment_room`]).
    counted: (u64, usize),
    full: u64,
    pub stats: FractureStats,
}

impl Fractures {
    /// Whether something is still being broken, or thrown.
    pub fn busy(&self) -> bool {
        !self.queue.is_empty() || !self.lumps.is_empty()
    }
}

/// The directions open from a blast in an object (`openSides`), in the object and in the world, and the blast's cell.
#[derive(Clone, Default)]
struct Sides {
    open: Vec<(DVec3, DVec3)>,
    at: DVec3,
}

impl Sides {
    /// The axis directions of `o` open from `local` (m, in it) over 2 m: no matter on the way, in it.
    fn of(o: &VoxelObject, local: DVec3) -> Self {
        let c = (local * 100.0).floor().as_ivec3();
        let d = o.volume.dims;
        let mut open = Vec::new();
        for way in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
            let cells = (1..=200).map(|s| c + way * s).take_while(|q| q.cmpge(IVec3::ZERO).all() && q.cmplt(d).all());
            if cells.into_iter().all(|q| o.volume.get(q.x, q.y, q.z) == 0) {
                open.push((way.as_dvec3(), o.rotation * way.as_dvec3()));
            }
        }
        Self { open, at: local * 100.0 }
    }

    /// The push of what lies at `p` (cells) out of the crater (`sidePush`): along the open sides on its side of the centre; `even`: which
    /// one, in the middle.
    fn push(&self, p: DVec3, even: bool) -> Option<DVec3> {
        let mut sum = DVec3::ZERO;
        let mut any = false;
        for (l, w) in &self.open {
            let d = (p - self.at).dot(*l);
            if d > 1.0 || (d >= -1.0 && even == (l.element_sum() > 0.0)) {
                sum += *w;
                any = true;
            }
        }
        any.then_some(sum * 2.5)
    }
}

/// The free side of an object's surface at `local` (m, in it; `freeDirection`), in the world.
fn free_side(o: &VoxelObject, local: DVec3, radius: f64) -> DVec3 {
    let c = (local * 100.0).floor().as_ivec3();
    let r = ((radius * 100.0).ceil() as i32).max(3);
    let stride = js_round(f64::from(r) / 12.0).max(1.0) as usize;
    let mut sum = DVec3::ZERO;
    for z in (-r..=r).step_by(stride) {
        for y in (-r..=r).step_by(stride) {
            for x in (-r..=r).step_by(stride) {
                let d2 = x * x + y * y + z * z;
                if d2 != 0 && d2 <= r * r && o.volume.get(c.x + x, c.y + y, c.z + z) != 0 {
                    sum -= DVec3::new(f64::from(x), f64::from(y), f64::from(z)) / f64::from(d2);
                }
            }
        }
    }
    if sum.length() < 1e-6 { DVec3::Y } else { (o.rotation * sum).normalize() }
}

/// What stays of a brick written since it was read: its cells now, less those that left.
fn merged(now: &[u8; 4096], before: &BrickBefore, after: Option<&[u8; 4096]>) -> Box<[u8; 4096]> {
    let mut out = Box::new(*now);
    for (i, c) in out.iter_mut().enumerate() {
        let was = match before {
            BrickBefore::Cells(b) => b[i],
            BrickBefore::Uniform(u) => *u,
        };
        if was != 0 && *c == was && after.is_none_or(|a| a[i] == 0) {
            *c = 0;
        }
    }
    out
}

impl VoxelWorld {
    /// The matter nearest `local` (m, in the object) along its axes within `reach` m (`matterNear`; `breaking`: that breaks into blocks); 0:
    /// none.
    pub(crate) fn matter_near(&self, oid: ObjectId, local: DVec3, reach: f64, breaking: bool) -> u8 {
        let Some(o) = self.objects.get(oid) else { return 0 };
        let counts = |m: u8| !breaking || self.palette.material(m).is_some_and(|mat| mat.fracture.is_some());
        if let Some(part) = o.regional.as_deref() {
            return crate::regional::matter_near(&part.regional, &o.volume, local, reach, &counts, breaking);
        }
        let c = (local * 100.0).floor().as_ivec3();
        for s in 0..=js_round(reach * 100.0) as i32 {
            for way in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z].iter().take(if s > 0 { 6 } else { 1 }) {
                let q = c + *way * s;
                let m = o.volume.get(q.x, q.y, q.z);
                if m != 0 && counts(m) {
                    return m;
                }
            }
        }
        0
    }

    /// The matter an object breaks as, struck at `local` (m, in it): its main one; a regional object's where it is struck (its main one is
    /// that of the bricks generated so far, never kept).
    fn breaking_matter(&mut self, oid: ObjectId, local: DVec3, reach: f64) -> u8 {
        if self.objects.get(oid).is_none_or(|o| o.regional.is_none()) {
            return self.main_matter_of(oid);
        }
        let near = self.matter_near(oid, local, reach, true);
        if near != 0 {
            return near;
        }
        self.main_matters.remove(&oid);
        let main = self.main_matter_of(oid);
        self.main_matters.remove(&oid);
        main
    }

    /// An object a blast at `center` reaches broken into blocks (`explode`): what its matter's `fracture` gives for `radius` m, the crater's
    /// core with it. False when it does not break.
    pub(crate) fn blast_breaks_object(&mut self, oid: ObjectId, center: DVec3, radius: f64, force: f64) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        let local = o.rotation.conjugate() * (center - o.position);
        if o.regional.is_some() && !self.regional_breaks(oid, local, radius) {
            return false;
        }
        let matter = self.breaking_matter(oid, local, radius);
        let spec = |w: &Self, m: u8| w.palette.material(m).and_then(|m| m.fracture.clone());
        let Some(f) = spec(self, matter) else { return false };
        let regional = self.objects.get(oid).is_some_and(|o| o.regional.is_some());
        let near = if regional { matter } else { self.matter_near(oid, local, radius, false) };
        let core = radius * spec(self, near).as_ref().unwrap_or(&f).core;
        self.break_by_blast(oid, BlastReach { center, force: force * 0.25, reach: radius * f.reach, core, mask: None })
    }

    /// What lies within a blast's reach in an object broken (`fractureBody` with a blast): queued. False when it does not break, or already
    /// has its share of the queue: its crater is carved instead.
    pub(crate) fn break_by_blast(&mut self, oid: ObjectId, blast: BlastReach) -> bool {
        let wave = blast.mask.is_some();
        if !wave && !self.blast_breaks(oid) {
            return false;
        }
        let mine = self.fractures.queue.iter().filter(|f| f.body == oid).count();
        let regional = self.objects.get(oid).is_some_and(|o| o.regional.is_some());
        if mine >= if wave { 1 } else if regional { self.fractures.settings.regional } else { PER_OBJECT } {
            return false;
        }
        let Some(o) = self.objects.get(oid) else { return false };
        let local = o.rotation.conjugate() * (blast.center - o.position);
        let matter = self.breaking_matter(oid, local, blast.reach.max(0.5));
        let Some(spec) = self.palette.material(matter).and_then(|m| m.fracture.clone()) else { return false };
        let plan = blast_plan(&spec, &self.fractures.settings, local, blast.reach, blast.core, blast.mask, self.tick, self.seed as u32);
        self.fractures.queue.push(Fracture { body: oid, plan, reading: None, blast: Some((blast.center, blast.force)) });
        true
    }

    /// A body hit at `local` (m, in it) with `energy` J broken whole (`fractureBody` without a blast): queued. False when its matter does not
    /// break, the blow is too weak, or the world has no room for its pieces.
    pub fn break_whole(&mut self, oid: ObjectId, local: DVec3, energy: f64) -> bool {
        let main = self.main_matter_of(oid);
        let Some(o) = self.objects.get(oid) else { return false };
        if o.mode != Mode::Rigid || o.vehicle_id.is_some() || o.volume.solid_count == 0 || self.model_actors.part_of.contains_key(&oid) {
            return false;
        }
        let Some(spec) = self.palette.material(main).and_then(|m| m.fracture.clone()).filter(|f| energy >= f.energy) else { return false };
        if self.fractures.queue.iter().any(|f| f.body == oid) {
            return false;
        }
        let s = self.fractures.settings;
        let waiting: usize = self.fractures.queue.iter().filter(|f| f.blast.is_none()).map(|f| s.bodies.min(f.plan.most)).sum();
        let bodies = s.bodies.min(s.budget.saturating_sub(self.fragment_bodies() + waiting));
        if bodies < 2 {
            return false;
        }
        let plan = whole_plan(&spec, &s, local, energy, o.volume.solid_count as usize, bodies, self.tick, self.seed as u32);
        self.fractures.queue.push(Fracture { body: oid, plan, reading: None, blast: None });
        true
    }

    /// Whether one more cut-off piece may be a body: the world has fewer than its budget, or one at rest far from `at` is frozen for it
    /// (`flushFragments`, `recycleFragments`). Counted once a step.
    pub(crate) fn fragment_room(&mut self, at: DVec3) -> bool {
        if self.fractures.counted.0 != self.tick {
            self.fractures.counted = (self.tick, self.fragment_bodies());
        }
        if self.fractures.counted.1 >= self.fractures.settings.budget {
            // (none to freeze: nor for the others of this step)
            if self.fractures.full == self.tick || self.freeze_resting(1, at) == 0 {
                self.fractures.full = self.tick;
                return false;
            }
            return true;
        }
        self.fractures.counted.1 += 1;
        true
    }

    /// The fragments that are bodies.
    fn fragment_bodies(&self) -> usize {
        self.objects.values().filter(|o| o.fragment && o.body.is_some()).count()
    }

    /// The fractures' step (`stepFractures`): those of an object no earlier one breaks begin to be read; one that is read by now is written,
    /// with its pieces. Then the lumps thrown.
    pub(crate) fn step_fractures(&mut self) {
        self.throw_lumps();
        let objects = &self.objects;
        self.fractures.queue.retain(|f| objects.contains_key(f.body));
        for k in 0..self.fractures.queue.len() {
            let q = &self.fractures.queue;
            let body = q[k].body;
            // (its dent first: it writes it)
            if q[k].reading.is_some() || q[..k].iter().any(|f| f.body == body) || self.dents.queue.iter().any(|d| d.body == body) {
                continue;
            }
            // (a regional object's bricks it may read, generated first)
            let plan = q[k].plan.clone();
            self.regional_prefetch(body, &plan);
            let Some(volume) = self.objects.get(body).map(|o| Arc::clone(&o.volume)) else { continue };
            let job = FractureJob::new(plan, &densities(&self.palette));
            self.fractures.queue[k].reading = Some(Reading::begin(job, volume, self.tick));
        }
        let tick = self.tick;
        let ready = self.fractures.queue.iter().position(|f| f.reading.as_ref().is_some_and(|r| r.due <= tick));
        let Some(k) = ready else { return };
        let mut f = self.fractures.queue.remove(k);
        if let Some((job, read)) = f.reading.take().and_then(Reading::take) {
            self.break_up(f, job, read);
        }
    }

    /// A fracture read: its object written, its pieces put in the world.
    fn break_up(&mut self, f: Fracture, mut job: FractureJob, read: Arc<SparseVolume>) {
        let s = self.fractures.settings;
        let oid = f.body;
        let (wave, whole) = (f.plan.mask.is_some(), f.blast.is_none());
        let Some(o) = self.objects.get(oid) else { return };
        let blast = f.blast;
        let at = blast.map_or(DVec3::ZERO, |b| o.rotation.conjugate() * (b.0 - o.position));
        let free = if blast.is_some() { free_side(o, at, 0.5) } else { DVec3::ZERO };
        let sides = if blast.is_some() { Sides::of(o, at) } else { Sides::default() };
        let parent = GrainParentOf { position: o.position, rotation: o.rotation, velocity: o.velocity };
        let (name, spin, density_scale) = (o.name.clone(), o.angular_velocity, o.density_scale);
        let paint = o.volume.paint.clone();
        let (regional, middle) = (o.regional.is_some(), o.position + o.rotation * (o.volume.dims.as_dvec3() * (0.5 * VOXEL_SIZE_M)));

        // 1. What leaves leaves the object first; one broken whole leaves the world.
        self.fractures.stats.done += 1;
        self.fractures.stats.cells += job.cells as u64;
        if whole {
            self.remove_object(oid);
        } else {
            self.write_fracture(oid, &job, read);
        }

        // 2. Its pieces by size: bodies while the world has room for them, then pieces that fly, lumps, dust.
        let most = if blast.is_some() && !wave { s.blast_bodies } else { s.bodies };
        let mut active = self.fragment_bodies();
        if let Some((center, _)) = blast {
            active -= self.freeze_resting((active + most).saturating_sub(s.budget), center);
        }
        let mut bodies = if regional { 0 } else { most.min(s.budget.saturating_sub(active)) };
        let mut flyers = if wave { s.chunks.max(job.pieces.len()) } else { s.chunks };
        let mut pieces: Vec<FracturePiece> = Vec::new();
        for (key, p) in std::mem::take(&mut job.pieces) {
            if key == CORE_KEY { pieces.extend(core_parts(&p, &self.palette)) } else { pieces.push(p) }
        }
        pieces.sort_by(|a, b| b.count.cmp(&a.count));
        let mut rng = Mulberry32::from_u32((self.seed as u32).wrapping_add(self.tick as u32).wrapping_add(7919));
        let mut lumps = Vec::new();
        let group = self.spawn_group_seq;
        self.spawn_group_seq += 1;
        let mut made = 0usize;
        for p in pieces {
            if p.count <= RUBBLE_VOXELS {
                self.fractures.stats.dust += p.count as u64;
                self.crumb(&p, &parent, blast, &mut rng);
                continue;
            }
            let body = bodies > 0 && !p.is_core;
            if !body && (flyers == 0 || p.count < tp_physics::CHUNK_CELLS) {
                lumps.extend(p.bricks.into_iter().map(|(k, b)| (k, Some(b.cells), 0)));
                lumps.extend(p.uniform.into_iter().map(|(k, m)| (k, None, m)));
                continue;
            }
            let Some((volume, offset)) = p.to_volume() else { continue };
            let volume = volume.painted_as(paint.as_ref().map(|p| p.moved(offset)));
            let half = volume.dims.as_dvec3() * 0.5;
            let position = parent.position + parent.rotation * (offset.as_dvec3() * VOXEL_SIZE_M);
            let centre = position + parent.rotation * (half * VOXEL_SIZE_M);
            // (out of the crater, the free side first: `flushFragments`; a wave's from the middle of what it left)
            let noise = DVec3::new(rng.next_f64() - 0.5, rng.next_f64() * 0.5, rng.next_f64() - 0.5);
            let push = match blast {
                Some((c, force)) => Some((c, force, sides.push(offset.as_dvec3() + half, made % 2 == 0).map_or(free, |v| v * 0.25))),
                None if !body && self.structure_settings.spread > 0.0 => Some((middle, self.structure_settings.spread, DVec3::ZERO)),
                None => None,
            };
            let mass = (p.density_sum * 1e-6 * density_scale).max(0.25);
            let radius_m = (half.length() * VOXEL_SIZE_M).max(0.08);
            let (mut velocity, mut turn) = (parent.velocity, spin);
            if let Some((c, force, free)) = push {
                // Mass-scaled outward radial impulse and size-scaled tumble spin so heavy boulder/wall
                // fragments heave with realistic inertia rather than launching & spinning like light pebbles.
                let radial = (centre - c).normalize_or_zero();
                let dir = (radial * 1.05 + free * 0.85 + noise * 0.32).normalize_or_zero();
                let base_speed = (force.max(0.0).sqrt() * 0.8).min(8.0);
                let mass_scale = (25.0 / mass.max(5.0)).cbrt().clamp(0.38, 1.15);
                velocity += dir * (base_speed * mass_scale);
                let spin_scale = (0.35 / radius_m).clamp(0.22, 1.0);
                turn = noise * (5.5 * spin_scale);
            }
            made += 1;
            if body {
                bodies -= 1;
                self.fractures.stats.bodies += 1;
                self.spawn_piece(&name, volume, position, parent.rotation, velocity, turn, oid, group, Some(mass));
            } else {
                flyers -= 1;
                self.fractures.stats.chunks += 1;
                // (it tumbles)
                if turn.length() < CHUNK_TUMBLE {
                    let a = DVec3::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5, rng.next_f64() - 0.5);
                    turn = a * (CHUNK_TUMBLE * (1.0 + rng.next_f64()) / a.length().max(1e-9));
                }
                self.spawn_flying_chunk(&name, volume, position, parent.rotation, velocity, turn, Some(oid), wave || whole);
            }
        }
        if !lumps.is_empty() {
            self.fractures.lumps.push_back(Lumps { parent, bricks: lumps, next: 0, count: 0, blast, sides, free, rng });
        }
        // (a blast's dust was raised with it)
        if wave || whole {
            let p = f.plan.point * VOXEL_SIZE_M;
            let reach = if f.plan.reach.is_finite() { f.plan.reach * VOXEL_SIZE_M } else { 1.0 };
            let at = blast.map_or(parent.position + parent.rotation * p, |b| b.0);
            // (thinner and narrower than the oracle's 0.2 to 0.7, 0.5 to 6 m: a collapse breaks in tens of waves, each its cloud)
            let strength = (job.cells as f64 / 4e5).clamp(0.15, 0.45);
            // (the colour of its matter, `mainMatterOf(o)`: a pale one for all, a brick wall raised white dust)
            let m = self.main_matter_of(oid);
            let color = self.palette.colour_of(paint.as_deref(), m).map_or([0.65, 0.61, 0.55], |c| c.map(|v| v as f32));
            self.dust_clouds.push(DustCloudEvent {
                position: Vec3::new(at.x as f32, at.y as f32, at.z as f32),
                radius: reach.clamp(0.5, 4.0) as f32,
                color,
                opacity: strength as f32,
            });
        }
    }

    /// A fracture's writes made in its object, what stood on it or held by it looked at again.
    fn write_fracture(&mut self, oid: ObjectId, job: &FractureJob, read: Arc<SparseVolume>) {
        // (a regional object's bricks given back since they were read, generated again: merged with what left as they are)
        self.regional_prefetch(oid, &job.plan);
        // (nothing else holds a regional object's volume as it is written: thousands of bricks copied for it)
        if self.objects.get(oid).is_some_and(|o| o.regional.is_some()) {
            self.static_matter.set_objects(Vec::new());
            self.static_objects_dirty = true;
        }
        let Some(o) = self.objects.get_mut(oid) else { return };
        let same = Arc::ptr_eq(&read, &o.volume);
        drop(read);
        let (position, rotation, is_static) = (o.position, o.rotation, o.mode == Mode::Static);
        let v = o.volume_mut();
        if same {
            job.write(v);
        } else {
            for w in &job.writes {
                let now = v.brick_data(w.key);
                v.replace_brick_cells(w.key, merged(&now, &w.before, w.after.as_deref()), None);
            }
        }
        let seeds = job.island_cells();
        // (a wave's crumbs and stubs go with it: `residue`)
        if job.plan.mask.is_some() {
            self.fractures.stats.dust += tp_physics::shave_volume(v, &seeds).len() as u64;
        }
        if is_static {
            self.static_objects_dirty = true;
        }
        let plan = &job.plan;
        let reach = if plan.mask.is_some() { f64::INFINITY } else { plan.reach * (1.0 + plan.rough / 2.0) * 1.25 * VOXEL_SIZE_M };
        let c = position + rotation * (plan.point * VOXEL_SIZE_M);
        let (lo, hi) = if reach.is_finite() { (c - reach, c + reach) } else { self.objects[oid].world_aabb() };
        self.support_regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
        // (a resting object's to its own pass, `cut_resting.rs`: what no longer stands on its support falls, however large; a regional one's
        // to its bounded search, `regional.rs`; a moving one's, `cut_body.rs`)
        let body = self.objects.get(oid).is_some_and(|o| self.cut_body(oid, o));
        match self.objects.get_mut(oid) {
            Some(o) if body || Self::cut_resting(o) || o.regional.is_some() => o.removed.extend(seeds),
            _ => self.evaluate_damaged_structures(&[(oid, seeds)]),
        }
        // (a regional object's writes noted as edits, the static matter it let go of read again)
        self.regional_after();
    }

    /// A crumb gone as one particle of dust.
    fn crumb(&mut self, p: &FracturePiece, parent: &GrainParentOf, blast: Option<(DVec3, f64)>, rng: &mut Mulberry32) {
        let noise = DVec3::new(rng.next_f64() - 0.5, rng.next_f64() * 0.6, rng.next_f64() - 0.5);
        let (key, i, m) = match (p.bricks.first(), p.uniform.first()) {
            (Some((k, b)), _) => {
                let i = b.cells.iter().position(|&c| c != 0).unwrap_or(0);
                (*k, i as i32, b.cells[i])
            }
            (None, Some(&(k, m))) => (k, 0, m),
            _ => return,
        };
        let cell = IVec3::new(key.bx() as i32 * 16 + (i & 15), key.by() as i32 * 16 + (i >> 4 & 15), key.bz() as i32 * 16 + (i >> 8));
        let at = parent.position + parent.rotation * ((cell.as_dvec3() + 0.5) * VOXEL_SIZE_M);
        let (center, force) = blast.map_or((None, 0.0), |b| (Some(b.0), b.1));
        self.debris.spawn(&[(at, m)], center, force, noise, None, 1.0, 2.5, self.tick as u32, parent.velocity, false);
    }

    /// A piece of a fracture put in the world as a body: it ignores its parent and its fellow pieces while they separate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_piece(
        &mut self,
        of: &str,
        volume: SparseVolume,
        position: DVec3,
        rotation: DQuat,
        velocity: DVec3,
        spin: DVec3,
        parent: ObjectId,
        group: u64,
        mass: Option<f64>,
    ) -> ObjectId {
        let palette = Arc::clone(&self.palette);
        let id = self.objects.insert_with_key(|id| {
            let mut o = VoxelObject::new(id, piece_name(of, id), Mode::Rigid, volume);
            o.position = position;
            o.rotation = rotation;
            o.mass = mass.unwrap_or_else(|| o.estimate_mass(&palette)).max(0.25);
            o.fragment = true;
            o.broken_of = Some(parent);
            o
        });
        self.attach_dynamic_body(id, velocity, spin, true);
        let meta = CollisionFilterMeta { object: Some(id), is_fragment: true, born_tick: self.tick, parent_id: Some(parent), spawn_group: group, ..Default::default() };
        self.physics.filter_meta.insert(id, meta);
        id
    }

    /// Up to `n` fragments at rest frozen where they lie, the farthest from `center` first (`freezeResting`): room for a blast's pieces as
    /// bodies. How many.
    fn freeze_resting(&mut self, n: usize, center: DVec3) -> usize {
        if n == 0 {
            return 0;
        }
        let mut resting: Vec<(f64, ObjectId)> = Vec::new();
        for (id, o) in &self.objects {
            let Some(h) = o.body.filter(|_| o.fragment && o.mode == Mode::Rigid) else { continue };
            let Some((_, _, v, w, asleep)) = self.physics.body_pose(h) else { continue };
            if (asleep || (v.length() <= 0.08 && w.length() <= 0.3)) && !self.fractures.queue.iter().any(|f| f.body == id) {
                resting.push((o.position.distance(center), id));
            }
        }
        resting.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut frozen = 0;
        for (_, id) in resting {
            if frozen >= n {
                break;
            }
            frozen += usize::from(self.settle_piece(id));
        }
        self.fractures.stats.frozen += frozen as u64;
        frozen
    }

    /// A piece asleep on static matter becomes static matter where it lies (`settlePiece`): it leaves the solver, and falls again once what
    /// it rests on goes. False when nothing holds it.
    pub(crate) fn settle_piece(&mut self, id: ObjectId) -> bool {
        let Some(o) = self.objects.get(id) else { return false };
        let (_, feet) = tp_physics::FlyingChunk::compute_feet(&o.volume);
        let mut points: Vec<DVec3> = feet.iter().map(|f| o.position + o.rotation * *f).collect();
        points.sort_by(|a, b| a.y.total_cmp(&b.y));
        let (lo, hi) = o.world_aabb();
        let mut cur = self.static_matter.cursor();
        cur.prepare(lo - DVec3::splat(0.1), hi, true, |_| false, false);
        let held = points.iter().take(4).find_map(|p| cur.ray(*p + DVec3::new(0.0, 0.005, 0.0), DVec3::NEG_Y, 0.04, false));
        let rests = match held {
            Some(hit) => match hit.object.filter(|_| !hit.is_column) {
                Some(on) => RestsOn::Object(on),
                None => RestsOn::Terrain,
            },
            // (its lowest points sunk in what holds it, a felled crown in the ground: what most of its contacts touch, as the oracle's
            // `restSupport`)
            None => {
                let samples = o.body.and_then(|h| self.physics.contacts.last.get(&h)).map(|l| l.samples.as_slice()).unwrap_or_default();
                let mut count: Vec<(Option<ObjectId>, usize)> = Vec::new();
                for s in samples {
                    // (a column of the terrain is told by an id of its own, no object's)
                    let on = s.object.filter(|x| self.objects.contains_key(*x));
                    match count.iter_mut().find(|c| c.0 == on) {
                        Some(c) => c.1 += 1,
                        None => count.push((on, 1)),
                    }
                }
                match count.iter().max_by_key(|c| c.1) {
                    Some((Some(on), _)) if self.objects.get(*on).is_some_and(|x| x.mode == Mode::Static) => RestsOn::Object(*on),
                    Some((None, _)) => RestsOn::Terrain,
                    _ => return self.settle_on_contacts(id),
                }
            }
        };
        let Some(o) = self.objects.get_mut(id) else { return false };
        o.rests_on = Some(rests);
        o.footprint = None;
        if !self.supported(id, None) {
            if let Some(o) = self.objects.get_mut(id) {
                (o.rests_on, o.footprint) = (None, None);
            }
            return self.settle_on_contacts(id);
        }
        // (held by ground that is not loaded, so not known: it goes on sleeping, and is looked at again once that ground is there. Frozen then, by cells nothing was
        // under, it was let go when one came back)
        let known = |p: &DVec3| self.terrain.columns.contains_key(&self.terrain.col_coords(p.x, p.z));
        let f = self.objects.get(id).and_then(|o| o.footprint.as_ref());
        if rests == RestsOn::Terrain && !f.is_some_and(|f| f.cells.iter().zip(&f.held).any(|(p, held)| *held && known(p))) {
            if let Some(o) = self.objects.get_mut(id) {
                (o.rests_on, o.footprint) = (None, None);
            }
            return false;
        }
        self.frozen_here(id)
    }

    /// [`Self::settle_piece`] for a body nothing holds from under its lowest cells: a bough hooked by its side, a trunk across another. Its footprint is where
    /// static matter holds it up (its contacts, their normals upward), on the support most of them are on. A fracture's piece goes on, as the oracle's.
    fn settle_on_contacts(&mut self, id: ObjectId) -> bool {
        const UP: f64 = 0.3;
        let Some(o) = self.objects.get(id).filter(|o| o.broken_of.is_none()) else { return false };
        let Some(last) = o.body.and_then(|h| self.physics.contacts.last.get(&h)) else { return false };
        let mut on: Vec<(RestsOn, Vec<(DVec3, (i32, i32))>)> = Vec::new();
        let mut bare = false;
        for c in last.samples.iter().filter(|c| c.normal.y > UP) {
            // (a column of the terrain is told by an id of its own, no object's)
            let rests = match c.object.and_then(|x| self.objects.get(x).map(|o| (x, o.mode))) {
                None => RestsOn::Terrain,
                Some((x, Mode::Static)) => RestsOn::Object(x),
                Some(_) => continue,
            };
            // (the support's cells about the contact, along its normal, and the body's own over one: a contact is of the body's boxes, a few cells from its matter)
            let mut under = [None; 12];
            for (k, u) in (0i32..).zip(under.iter_mut()) {
                *u = Some(c.point - c.normal * (0.005 + 0.01 * f64::from(k / 2 * if k & 1 == 0 { 1 } else { -1 }))).filter(|p| self.support_under(rests, *p));
            }
            if under.iter().all(Option::is_none) {
                continue;
            }
            // (one that bears a cell of the body: under it, 2 cm aside at the most, 4 cm of air between them. Each no farther than that from the contact, on a steep face one
            // was 4 cm beside the other: a bough hung there, by nothing one could see)
            let bears = |m: IVec3| {
                let p = o.position + o.rotation * ((m.as_dvec3() + 0.5) * 0.01);
                under.iter().flatten().copied().find(|u| (p - u).with_y(0.0).length() <= 0.02 && (-0.005..=0.05).contains(&(p.y - u.y)))
            };
            let at = (o.rotation.conjugate() * (c.point + c.normal * 0.005 - o.position) * 100.0).floor().as_ivec3();
            let near = |r: i32| {
                let n = 2 * r + 1;
                let cells = (0..n * n * n).map(|i| at + IVec3::new(i % n, i / n % n, i / (n * n)) - r).filter(|p| o.volume.get(p.x, p.y, p.z) != 0);
                cells.filter_map(|p| Some((bears(p)?, p))).min_by_key(|(_, p)| (*p - at).length_squared())
            };
            // (over the contact, along its normal: its matter that lies there, 4 cm at the most, and no more than a cell or two aside where that leans: at the
            // rim of a post, or on a steep face, it is beside it)
            let up = o.rotation.conjugate() * c.normal;
            let most = (1.5 / c.normal.with_y(0.0).length().max(1e-6)).min(4.0) as i32;
            let over = || {
                (0..=most).map(|k| (at.as_dvec3() + up * f64::from(k)).round().as_ivec3()).find_map(|m| {
                    (0..27).map(|i| m + IVec3::new(i % 3, i / 3 % 3, i / 9) - 1).filter(|p| o.volume.get(p.x, p.y, p.z) != 0).find_map(|p| Some((bears(p)?, p)))
                })
            };
            // (a corner of its boxes, its matter to the side of it or higher: nothing lies there. A bough 4 cm beside a ledge hung 19 cm over the ground on one.
            // Told by its matter already: what touches there, whatever way it lies)
            let Some((under, cell)) = over().or_else(|| if o.many_boxes { near(2) } else { None }) else {
                bare = true;
                continue;
            };
            let held = (under, (cell.x + o.volume.dims.x * cell.z, cell.y));
            match on.iter_mut().find(|e| e.0 == rests) {
                Some(e) => e.1.push(held),
                None => on.push((rests, vec![held])),
            }
        }
        let Some((rests, held)) = on.into_iter().max_by_key(|e| e.1.len()) else {
            if bare && !o.many_boxes {
                self.told_finer(id);
            }
            return false;
        };
        let key = o.volume.dims;
        let (cells, at): (Vec<DVec3>, Vec<(i32, i32)>) = held.into_iter().unzip();
        let count = cells.len();
        let Some(o) = self.objects.get_mut(id) else { return false };
        o.rests_on = Some(rests);
        o.footprint = Some(crate::supports::Footing { held: vec![true; count], cells, at, count, key, touched: true });
        self.frozen_here(id)
    }

    /// The body of a piece that lay on the corners of its boxes alone made of more of them, touching what stands by its matter: it falls on until that lies on something.
    fn told_finer(&mut self, id: ObjectId) {
        self.objects[id].many_boxes = true;
        // (one with no matter left is gone then)
        self.rebuild_body(id);
        if let Some(h) = self.objects.get(id).and_then(|o| o.body) {
            self.physics.wake_jointed(h);
            // (its rest counted from now: it had been still for long enough, and slept again after a step, before it had begun to fall)
            self.physics.hold_jointed_awake(h);
        }
    }

    /// A body whose support is known, static matter from here on.
    fn frozen_here(&mut self, id: ObjectId) -> bool {
        let Some(o) = self.objects.get_mut(id) else { return false };
        o.mode = Mode::Static;
        (o.velocity, o.angular_velocity) = (DVec3::ZERO, DVec3::ZERO);
        if let Some(h) = o.body.take() {
            self.physics.remove_body(h);
        }
        self.physics.filter_meta.remove(&id);
        self.static_objects_dirty = true;
        true
    }

    /// The lumps of the fractures thrown over the steps (`throwLumps`, `lumpBrick`): a brick half full or more is one lump, else each eighth
    /// of it; while the grains have no room, a brick a step, laid at once straight below.
    fn throw_lumps(&mut self) {
        let Some(mut l) = self.fractures.lumps.pop_front() else { return };
        let mut g = std::mem::take(&mut self.granular);
        let tick = self.tick;
        let mut host = WorldGrains::new(self);
        let (mut thrown, mut laid, mut lumps) = (0, 0, 0u64);
        while l.next < l.bricks.len() && thrown < LUMP_BRICKS {
            if g.grains.len() + 8 > MAX_GRAINS {
                if laid >= LUMP_LAID {
                    break;
                }
                laid += 1;
            }
            thrown += 1;
            let (key, cells, u) = &l.bricks[l.next];
            l.next += 1;
            let corner = IVec3::new(key.bx() as i32, key.by() as i32, key.bz() as i32) * 16;
            let at = |i: usize| cells.as_ref().map_or(*u, |c| c[i]);
            let all = (0..4096).filter(|&i| at(i) != 0).count();
            let parts = if all >= 2048 { 1 } else { 8 };
            for part in 0..parts {
                let (mut ms, mut sum) = (Vec::new(), DVec3::ZERO);
                for i in 0..4096 {
                    let (x, y, z) = (i & 15, i >> 4 & 15, i >> 8);
                    let m = at(i);
                    if m != 0 && (parts == 1 || part == (x >> 3) + 2 * (y >> 3) + 4 * (z >> 3)) {
                        ms.push(m);
                        sum += DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
                    }
                }
                if ms.is_empty() {
                    continue;
                }
                let n = ms.len();
                let p = corner.as_dvec3() + sum / n as f64;
                let world = l.parent.position + l.parent.rotation * (p * VOXEL_SIZE_M);
                let noise = [l.rng.next_f64() - 0.5, l.rng.next_f64() * 0.5, l.rng.next_f64() - 0.5];
                let free = l.sides.push(p, l.count % 2 == 0).unwrap_or(l.free);
                let blast = match l.blast {
                    Some((c, force)) => GrainBlast { center: Some(c), force, free: Some(free), noise },
                    None => GrainBlast::default(),
                };
                let v = thrown_velocity(world, l.parent.velocity, n as u32, &blast, l.count);
                let edge = js_round(js_cbrt(n as f64)).clamp(1.0, if parts == 1 { 16.0 } else { 8.0 }) as u8;
                g.spawn(&mut host, world, v, ms, edge, 0, tick);
                l.count += 1;
                lumps += 1;
            }
        }
        // (what was laid at once, the grains having no room: the static matter told of it, or bodies went through it)
        let written = std::mem::take(&mut host.written_cols);
        let grown = std::mem::take(&mut host.grown);
        drop(host);
        self.granular = g;
        for key in written {
            self.terrain.mark_written(key);
        }
        for c in grown {
            self.transactions.shift_column(c.key.0, c.key.1, c.layers_below, c.revision_before, c.revision_after);
        }
        self.fractures.stats.lumps += lumps;
        if l.next < l.bricks.len() {
            self.fractures.lumps.push_front(l);
        }
    }

    /// A structure's wave given way (`stepStructures`): its cells broken out, all of them flying.
    pub(crate) fn break_wave(&mut self, oid: ObjectId, mask: FractureMask, centre: [f64; 3], radius: f64) -> bool {
        let Some(o) = self.objects.get(oid) else { return false };
        let center = o.position + o.rotation * (DVec3::from_array(centre) * VOXEL_SIZE_M);
        self.break_by_blast(oid, BlastReach { center, force: STRUCT_PUSH, reach: (radius + 32.0 * 0.87) * 0.01, core: 0.0, mask: Some(mask) })
    }

    /// The bodies hit hard broken whole (`impacts`), by the energy of the velocity each lost; never a piece just made.
    pub(crate) fn break_by_impacts(&mut self, impacts: &[tp_physics::BodyImpact]) {
        for i in impacts {
            let Some(o) = self.objects.get(i.object) else { continue };
            let born = self.physics.filter_meta.get(&i.object).filter(|_| o.fragment).map(|m| m.born_tick);
            if born.is_some_and(|b| self.tick.saturating_sub(b) < FRACTURE_REST) {
                continue;
            }
            let local = o.rotation.conjugate() * (i.point - o.position);
            let energy = 0.5 * o.mass * i.delta_v * i.delta_v;
            self.break_whole(i.object, local, energy);
        }
    }
}

/// The chunks at rest looked at again each step (`SETTLED_ROUND`): one with nothing under it any more falls again.
const SETTLED_ROUND: usize = 4;

/// A chunk at rest that the round looks at again.
pub(crate) struct Settled {
    pub id: ObjectId,
    pub feet: Vec<DVec3>,
    /// Nothing under it, it came to rest where it was all the same: it falls again only once what is around it changed.
    pub wedged: bool,
    /// What was around it when it was looked at last ([`tp_physics::chunk_around`]).
    pub around: Option<u64>,
}

impl VoxelWorld {
    /// The flying chunks of `settled` (their indices) at rest: static matter where they lie (`stepFlying`: `settled`, `restsOn`), on what
    /// holds them from under them, looked at again by [`Self::round_settled`]; one under the world's floor gone. Static, a dig, a blast,
    /// a slice and a ray meet them: as debris (the port's, to keep the static matter's grid light), they were met by nothing, and nothing
    /// lay on them. What they lie on going, they fly again (`supports.rs`).
    pub(crate) fn settle_chunks(&mut self, settled: &[usize]) {
        for &idx in settled {
            let ch = &self.flying_chunks[idx];
            let oid = ch.object;
            // Fallen out of the world (`voxel-world.ts:6650`): removed instead of left under `kill_y`.
            if ch.position.y < self.kill_y {
                self.remove_object(oid);
                self.stats.fallen += 1;
                continue;
            }
            // (a chunk of ground laid in the terrain where it comes to rest)
            if self.objects.get(oid).is_some_and(|o| o.deposit) {
                self.deposit_chunk(oid);
                continue;
            }
            let holder = tp_physics::chunk_holder(&self.static_matter, oid, &ch.feet_local, ch.position, ch.rotation);
            let rests = holder.map(|h| match h.object.filter(|_| !h.is_column) {
                Some(on) => RestsOn::Object(on),
                None => RestsOn::Terrain,
            });
            let (feet, at) = (ch.feet_local.clone(), ch.position);
            let Some(o) = self.objects.get_mut(oid) else { continue };
            (o.fragment, o.mode, o.rests_on, o.footprint) = (true, Mode::Static, rests, None);
            (o.velocity, o.angular_velocity) = (DVec3::ZERO, DVec3::ZERO);
            self.static_objects_dirty = true;
            // (one the round let fall that comes to rest where it was: wedged)
            let wedged = self.fell_from.remove(&oid).is_some_and(|p| p.distance(at) < 0.02);
            self.settled_round.0.push(Settled { id: oid, feet, wedged, around: None });
        }
    }

    /// A chunk of ground at rest laid in the terrain cell by cell where it lies (its cells over the air of the terrain, the others lost:
    /// the place it froze at is free), its columns grown upwards for it; the object gone. Detached soil, grass and sand lay on the ground
    /// as bodies for good.
    pub(crate) fn deposit_chunk(&mut self, oid: ObjectId) {
        let Some(o) = self.objects.get(oid) else { return };
        let (position, rotation, volume) = (o.position, o.rotation, Arc::clone(&o.volume));
        let (lo, hi) = o.world_aabb();
        let wake_flow = self.granular_flow;
        let mut laid_cells: Vec<IVec3> = Vec::new();
        let mut host = WorldGrains::new(self);
        crate::cut_resting::for_each_cell(&volume, |x, y, z, m| {
            let p = position + rotation * ((DVec3::new(f64::from(x), f64::from(y), f64::from(z)) + DVec3::splat(0.5)) * VOXEL_SIZE_M);
            let v = host.terrain_voxel(p);
            if tp_physics::granular_relax::GrainWorld::get(&mut host, None, v.x, v.y, v.z) == 0 {
                if host.lay_in_terrain(v, p, m) && wake_flow {
                    laid_cells.push(v);
                }
            }
        });
        let written_cols = std::mem::take(&mut host.written_cols);
        let grown = std::mem::take(&mut host.grown);
        drop(host);
        for key in written_cols {
            self.terrain.mark_written(key);
        }
        for c in grown {
            self.transactions.shift_column(c.key.0, c.key.1, c.layers_below, c.revision_before, c.revision_after);
        }
        for v in laid_cells {
            self.granular.relaxation.edit(None, v);
        }
        self.remove_object(oid);
        self.note_water_box(lo - 0.1, hi + 0.1);
        self.fractures.stats.deposited += volume.solid_count;
    }

    /// A few chunks at rest looked at again (`roundSettled`, `SETTLED_ROUND` a step): one with nothing under it falls again. What took its
    /// support did not always say so (a piece frozen against a facade, the facade blown away later): they hung in the air for good.
    /// What is around one is told by a number: once it changed, one that was wedged falls again, and one that nothing bears any more, though something lies a hand's breadth under its middle.
    pub(crate) fn round_settled(&mut self) {
        // (while others fly, not: two that hold each other would let each other fall in turn for good)
        let still = self.flying_chunks.is_empty();
        for _ in 0..SETTLED_ROUND {
            let (list, next) = &mut self.settled_round;
            if list.is_empty() {
                break;
            }
            if *next >= list.len() {
                *next = 0;
            }
            let at = *next;
            let s = &mut list[at];
            let oid = s.id;
            let Some(o) = self.objects.get(oid).filter(|o| o.chunk && o.mode == Mode::Static) else {
                list.swap_remove(at);
                continue;
            };
            let held = tp_physics::chunk_holder(&self.static_matter, oid, &s.feet, o.position, o.rotation).is_some();
            let falls = if held || s.wedged {
                let now = if still { tp_physics::chunk_around(&self.static_matter, oid, &s.feet, o.position, o.rotation, s.around) } else { None };
                now.is_some_and(|(around, bears)| {
                    let was = s.around.replace(around);
                    if s.wedged { was.is_some_and(|w| w != around) } else { !bears }
                })
            } else {
                true
            };
            if falls {
                self.fell_from.insert(oid, o.position);
                self.relaunch_chunk(oid, DVec3::ZERO, DVec3::ZERO);
                self.flying_chunks.last_mut().expect("let fall just now").leans = held;
                self.fractures.stats.fell_again += 1;
            } else {
                *next += 1;
            }
        }
    }

    /// A chunk at rest flying again (`relaunch`): out of the static matter, from where it lies at `velocity` turning at `spin`, what
    /// rested on it looked at again.
    pub(crate) fn relaunch_chunk(&mut self, oid: ObjectId, velocity: DVec3, spin: DVec3) {
        let tick = self.tick;
        let Some(o) = self.objects.get_mut(oid) else { return };
        let (lo, hi) = o.world_aabb();
        (o.mode, o.rests_on, o.footprint) = (Mode::Debris, None, None);
        // (out of the round until it rests again: still in it, a wedged one was let fall again each time the round came to it, any other was in it twice)
        let list = &mut self.settled_round.0;
        if let Some(at) = list.iter().position(|s| s.id == oid) {
            list.swap_remove(at);
        }
        let (center_local, feet_local) = tp_physics::FlyingChunk::compute_feet(&o.volume);
        self.flying_chunks.push(tp_physics::FlyingChunk {
            object: oid,
            parent: None,
            born_tick: tick,
            position: o.position,
            rotation: o.rotation,
            velocity,
            angular_velocity: spin,
            center_local,
            feet_local,
            cells: o.volume.solid_count as usize,
            slides: 0,
            through: false,
            bounced: false,
            leans: false,
            settled: false,
        });
        self.static_objects_dirty = true;
        self.support_regions.push(SupportRegion { support: RestsOn::Object(oid), lo, hi });
    }

    /// A chunk at rest a blast reaches (`relaunch(body, center, force × 0.25, near)`): thrown away from the blast with the speed a
    /// fracture gives its pieces, more near its centre (`near` 1 there), turning.
    pub(crate) fn blast_chunk(&mut self, oid: ObjectId, center: DVec3, force: f64, near: f64) {
        let Some(o) = self.objects.get(oid).filter(|o| o.chunk && o.mode == Mode::Static && o.volume.solid_count > 0) else { return };
        let (lo, hi) = o.world_aabb();
        let c = (lo + hi) * 0.5;
        let d = (c - center + DVec3::new(0.0, 0.3, 0.0)).normalize_or_zero();
        let speed = (force.max(0.0).sqrt() * 0.8).min(8.0) * (0.4 + 0.6 * near);
        let mut r = Mulberry32::new((self.tick as i32).wrapping_mul(17) ^ slotmap::Key::data(&oid).as_ffi() as i32);
        let spin = DVec3::new(r.next_f64() - 0.5, r.next_f64() - 0.5, r.next_f64() - 0.5) * 6.0;
        self.relaunch_chunk(oid, d * speed, spin);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grains having no room, what a fracture leaves small is laid at once: the static matter has it, or bodies went through it.
    #[test]
    fn what_a_great_fall_lays_is_met() {
        let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let ground = w.terrain.ground_height_m(0.0, 0.0);
        let gravel = w.palette.material_index("gravel").unwrap();
        // (as many grains as there is room for, in the air for a while)
        for n in 0..tp_physics::MAX_GRAINS as i32 {
            let at = DVec3::new(f64::from(n % 40) * 0.2 - 4.0, ground + 60.0 + f64::from(n / 1600) * 0.3, f64::from(n / 40 % 40) * 0.2 - 4.0);
            w.granular.spawn_grain(at, DVec3::ZERO, w.tick, gravel, 1, 0);
        }
        w.fractures.lumps.push_back(Lumps {
            parent: GrainParentOf { position: DVec3::new(-0.32, ground + 0.3, -0.32), rotation: DQuat::IDENTITY, velocity: DVec3::ZERO },
            bricks: (0..64).map(|i| (BrickKey::new(i % 4, i / 16, i / 4 % 4), None, gravel)).collect(),
            next: 0,
            count: 0,
            blast: None,
            sides: Sides::default(),
            free: DVec3::Y,
            rng: Mulberry32::new(1),
        });
        w.refresh_statics();
        for _ in 0..60 {
            w.step(crate::FIXED_DT);
            w.refresh_statics();
            assert_eq!(w.static_view_problem(), None);
        }
        let from = DVec3::new(0.0, ground + 3.0, 0.0);
        let mut c = w.static_matter.cursor();
        c.prepare(from - DVec3::Y * 4.0, from, true, |_| false, false);
        let laid = c.ray(from, DVec3::NEG_Y, 4.0, false).expect("the ground, or what lies on it");
        assert!(3.0 - laid.t > 0.05, "{:.2} m of it lies there", 3.0 - laid.t);
    }

    /// A wedged piece, nothing under it, is let fall once by the round, not again each time the round comes to it; one that rests elsewhere is in it once.
    #[test]
    fn a_wedged_piece_is_let_fall_once() {
        let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
        let block = |dims: [i32; 3]| {
            let mut v = SparseVolume::new(dims.into());
            (0..dims.iter().product::<i32>()).for_each(|i| v.set(i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1]), 1));
            v
        };
        w.add_object("floor", Mode::Static, block([200, 10, 40]), DVec3::ZERO, DQuat::IDENTITY);
        // (more pieces on the floor than the round looks at in a step: it was out of it by chance if the round came to it in its fall)
        let mut ids = Vec::new();
        for k in 0..2 * SETTLED_ROUND {
            let at = if k == 0 { DVec3::new(1.0, 1.0, 0.1) } else { DVec3::new(0.2 * k as f64, 0.1, 0.1) };
            let id = w.add_object("piece", Mode::Static, block([10, 10, 10]), at, DQuat::IDENTITY);
            let o = &mut w.objects[id];
            (o.fragment, o.chunk) = (true, true);
            let feet = tp_physics::FlyingChunk::compute_feet(&o.volume).1;
            w.settled_round.0.push(Settled { id, feet, wedged: false, around: None });
            ids.push(id);
        }
        w.refresh_statics();
        w.round_settled();
        assert_eq!((w.fractures.stats.fell_again, w.flying_chunks.len()), (1, 1), "the one with nothing under it");
        // (it comes to rest where it was)
        w.settle_chunks(&[0]);
        w.flying_chunks.clear();
        for _ in 0..20 {
            w.refresh_statics();
            w.round_settled();
        }
        assert_eq!((w.fractures.stats.fell_again, w.objects[ids[0]].mode), (1, Mode::Static), "let fall again");
        // (one thrown by something else, at rest beside)
        w.relaunch_chunk(ids[1], DVec3::ZERO, DVec3::ZERO);
        w.flying_chunks[0].position.z += 0.1;
        w.settle_chunks(&[0]);
        assert_eq!(w.settled_round.0.iter().filter(|s| s.id == ids[1]).count(), 1);
    }

    /// Pieces at rest whose hold goes away without being what lay under their middle: a beam's end on a post, the floor 10 cm under the rest of it; a beam wedged by its two ends, nothing under it.
    #[test]
    fn a_piece_falls_once_what_held_it_beside_is_gone() {
        let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
        w.terrain.active_radius_cols = 8;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let block = |dims: [i32; 3]| {
            let mut v = SparseVolume::new(dims.into());
            (0..dims.iter().product::<i32>()).for_each(|i| v.set(i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1]), 1));
            v
        };
        let y = w.terrain.ground_height_m(0.0, 0.0) + 2.0;
        let still = |w: &mut VoxelWorld, dims, at| w.add_object("held", Mode::Static, block(dims), at, DQuat::IDENTITY);
        still(&mut w, [400, 10, 100], DVec3::new(-2.0, y, -0.5));
        let floor = y + 0.1;
        let post = still(&mut w, [10, 10, 10], DVec3::new(-1.5, floor, 0.0));
        // (a wall at either end of the second, each with a hole its end fills)
        let wall = |w: &mut VoxelWorld, x: f64, hole: std::ops::Range<i32>| {
            let mut v = block([10, 30, 30]);
            hole.for_each(|x| (10..20).for_each(|y| (10..20).for_each(|z| v.set(x, y, z, 0))));
            w.add_object("wall", Mode::Static, v, DVec3::new(x, floor + 0.6, -0.1), DQuat::IDENTITY)
        };
        let walls = [wall(&mut w, 0.45, 5..10), wall(&mut w, 1.05, 0..5)];
        w.refresh_statics();
        let lay = |w: &mut VoxelWorld, dims, at| {
            let id = w.add_object("piece", Mode::Debris, block(dims), at, DQuat::IDENTITY);
            w.objects[id].chunk = true;
            w.relaunch_chunk(id, DVec3::ZERO, DVec3::ZERO);
            id
        };
        let beam = lay(&mut w, [40, 10, 10], DVec3::new(-1.5, floor + 0.1, 0.0));
        let wedged = lay(&mut w, [60, 10, 10], DVec3::new(0.5, floor + 0.7, 0.0));
        let over = |w: &VoxelWorld, id: ObjectId| w.objects[id].position.y - floor;
        let run = |w: &mut VoxelWorld, n: usize| (0..n).for_each(|_| { w.step(crate::FIXED_DT); });
        run(&mut w, 300);
        let fell = w.fractures.stats.fell_again;
        eprintln!("at rest {:.3} and {:.3} m over the floor, let fall again {fell} times", over(&w, beam), over(&w, wedged));
        assert!(w.flying_chunks.is_empty() && over(&w, beam) > 0.09 && over(&w, wedged) > 0.68, "both at rest where they were put");
        run(&mut w, 300);
        assert_eq!(w.fractures.stats.fell_again, fell, "nothing changed: neither is let fall again");
        w.remove_object(post);
        run(&mut w, 300);
        eprintln!("the post gone: {:.3} m over the floor", over(&w, beam));
        assert!(over(&w, beam) < 0.03, "the beam hangs {:.3} m over the floor", over(&w, beam));
        walls.iter().for_each(|&id| w.remove_object(id));
        run(&mut w, 300);
        eprintln!("the walls gone: {:.3} m over the floor", over(&w, wedged));
        assert!(over(&w, wedged) < 0.2 && w.flying_chunks.is_empty(), "the wedged one hangs {:.3} m over the floor", over(&w, wedged));
        let ends = w.fractures.stats.fell_again;
        run(&mut w, 300);
        assert_eq!(w.fractures.stats.fell_again, ends, "at rest for good");
    }

    /// A piece that sleeps where the ground was let go is not frozen there: whether it is held is not known. It is once the ground is back, by what is under it.
    #[test]
    fn a_piece_is_not_frozen_on_ground_that_is_not_loaded() {
        let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
        w.terrain.active_radius_cols = 2;
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        let ground = w.terrain.ground_height_m(0.3, 0.3);
        let wood = w.palette.material_index("wood").unwrap();
        // (a table: a hundredth of its lowest cells have the ground under them)
        let mut v = SparseVolume::new([40, 30, 40].into());
        for i in 0..40 * 40 {
            let (x, z) = (i % 40, i / 40);
            let leg = (x < 4 || x >= 36) && (z < 4 || z >= 36);
            (if leg { 0 } else { 24 }..30).for_each(|y| v.set(x, y, z, wood));
        }
        let id = w.add_object("table", Mode::Rigid, v, DVec3::new(0.1, ground, 0.1), DQuat::IDENTITY);
        (0..30).for_each(|_| drop(w.step(1.0 / 60.0)));
        let keys: Vec<(i32, i32)> = w.terrain.columns.keys().copied().collect();
        keys.into_iter().for_each(|k| assert!(w.terrain.unload_column(k)));
        w.refresh_statics();
        assert!(!w.settle_piece(id) && w.objects[id].mode == Mode::Rigid && w.objects[id].rests_on.is_none(), "{:?} on {:?}", w.objects[id].mode, w.objects[id].rests_on);
        w.terrain.preload_around(DVec3::ZERO, 0, 400);
        (0..30).for_each(|_| drop(w.step(1.0 / 60.0)));
        assert!(w.settle_piece(id) && w.objects[id].mode == Mode::Static);
        let held = w.objects[id].footprint.as_ref().unwrap().held.iter().filter(|h| **h).count();
        assert_eq!(held, 4 * 16, "by its four legs alone");
    }
}
