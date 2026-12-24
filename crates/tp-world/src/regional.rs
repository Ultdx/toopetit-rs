//! Regional objects in the world (G5, `"regional": true`: a building of `big-city`, a keep of `test-castle`): their volume generated
//! brick by brick where it is read (`RegionalVolume`), never whole at load. The world object's volume holds the generated bricks only
//! (its bricks, uniform bricks and count see what was generated); its [`Regional`] says what the rest is (its document, its edited
//! bricks kept compressed). Generating a brick is never an edit: neither the object's revision nor its volume's `dirty` moves.
//!
//! What reads such an object's cells has them generated first: the bricks around the bodies awake (`regionalAhead`, every step here: the
//! contacts read the volume as it is), the box of a command that writes it (a dig, a blast, a fire, `modify-volume`); picking, the grains
//! and its footing at its first support check read its design without generating (`peek`, the classification skipping empty bricks). Its
//! physics chunks are those within the stream's radius of the focus (`regionalFocus`); when they change, what was generated outside them
//! is given back (`evict`: generated bricks dropped, edited ones compressed). Edited bricks are the truth from their first write
//! (`note_written`), drawn by the renderer as they are ([`VoxelWorld::take_regional_edits`]).

use std::sync::Arc;

use glam::{DQuat, DVec3, IVec3};
use rustc_hash::FxHashSet;
use tp_physics::ObjectId;
use tp_voxel::{
    Brick, BrickKey, ChunkKey, EmptyGenerator, Regional, RegionalBrick, RegionalReader, SparseVolume, VoxelGenerator,
    detached_islands_limited,
};

use crate::commands::{Command, ModifyShape};
use crate::object::{Mode, VoxelObject};
use crate::queries::{WorldHitTarget, WorldRayHit};
use crate::supports::SupportRegion;
use crate::world::VoxelWorld;

/// `AHEAD_S`: how far ahead (s) of a kinematic object (an actor's parts, which look where they go) its bricks are generated.
pub const AHEAD_S: f64 = 0.33;
/// How far ahead (s) of a body awake (3 steps) vs a ballistic flying chunk (1.2 steps: `step_flying_chunks` only
/// advances `dt = 1/60 s` and probes `0.15 m` below itself) regional bricks are generated.
pub const REACH_S: f64 = 0.05;
const REACH_FLYING_S: f64 = 0.02;
/// How far around (m) a body awake (`AROUND`) vs a ballistic flying chunk (`AROUND_FLYING`) is read.
const AROUND: f64 = 0.2;
const AROUND_FLYING: f64 = 0.16;
/// `AHEAD_BRICKS`: a body's box (in an object's bricks) past which nothing is generated ahead of it.
pub const AHEAD_BRICKS: i64 = 32_768;
/// The stream's physics radius without a scene's (`terrain.physicsRadius ?? 6`, m).
pub const FOCUS_RADIUS: f64 = 6.0;
/// `world.regionalIslands`: the voxels an island search explores at most in a regional object of a scene (the big city's buildings: their
/// blasts' pieces are their fracture's), its search skipped when its seeds pass an eighth of it; the scene's `world.regionalIslands`.
pub const REGIONAL_ISLANDS: usize = 16_384;
/// The voxels an island search explores at most in a player's construction (`o.structure`; and in any regional object at the oracle's
/// `regionauxintacts`: [`VoxelWorld::regional_islands`] set to it).
pub const STRUCTURE_ISLANDS: usize = 262_144;

/// The voxels a side of a player's construction at most (`create-structure/v1`: 16 to 16 384).
pub const STRUCTURE_MOST: i32 = 16_384;

/// A regional object's state in the world (`o.regional`, its `RegionalVolume`, `activeChunks`).
#[derive(Clone, Debug)]
pub struct RegionalPart {
    pub regional: Regional,
    /// Its physics chunks (`activeChunks`): those within the focus' radius.
    pub active: FxHashSet<ChunkKey>,
    /// The focus' radius (m: the scene's `terrain.stream.radius`, else [`FOCUS_RADIUS`]).
    pub radius: f64,
    /// Edited bricks not taken by the renderer yet ([`VoxelWorld::take_regional_edits`]).
    pub drawn: FxHashSet<BrickKey>,
    /// Bricks generated since the object's start (a count, for the benches).
    pub generated: u64,
    /// Bricks written before they were generated (taken as written: the design's cells there lost, unless it had none there).
    pub unknown_writes: u64,
    /// A player's construction (`o.structure`: no design, its edited bricks the whole of it, `create-structure/v1`).
    pub construction: bool,
    /// Its island searches: run, stopped at their limit (`limited`), skipped for their seeds (`islandsSkipped`), and the parts they cut
    /// off (counts, for the benches and tests).
    pub islands: [u64; 4],
    /// Matter written out of it since its structure was looked at (`lostMatter`: its volume's count sees its generated bricks only).
    pub lost_matter: bool,
    /// Its design's bricks as its lattice reads them (`designBricks`), read at its first loss of matter, never at load.
    pub design: Option<Arc<Vec<(u32, u32)>>>,
    /// Its lattice calibrated on that design intact (`latticeCal`).
    pub calibration: Option<Arc<crate::regional_lattice::LatticeCalibration>>,
}

impl RegionalPart {
    /// The part of a regional object of `volume`'s dims (empty) generated by `generator`, its document's `deltas` over it.
    pub fn new(
        volume: &mut SparseVolume,
        generator: Arc<dyn VoxelGenerator + Send + Sync>,
        deltas: impl IntoIterator<Item = (i32, i32, i32, u8)>,
        radius: f64,
    ) -> Self {
        Self {
            regional: Regional::new(volume, generator, deltas),
            active: FxHashSet::default(),
            radius,
            drawn: FxHashSet::default(),
            generated: 0,
            unknown_writes: 0,
            construction: false,
            islands: [0; 4],
            lost_matter: false,
            design: None,
            calibration: None,
        }
    }
}

/// The bricks of object `o` (its local voxels) that world box `[lo, hi]` covers, clamped to its volume (`None` when outside it).
fn bricks_of_box(o: &VoxelObject, lo: DVec3, hi: DVec3) -> Option<(IVec3, IVec3)> {
    let inv = o.rotation.conjugate();
    let (mut a, mut b) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for c in 0..8 {
        let w = DVec3::new(
            if c & 1 != 0 { hi.x } else { lo.x },
            if c & 2 != 0 { hi.y } else { lo.y },
            if c & 4 != 0 { hi.z } else { lo.z },
        );
        let q = inv * (w - o.position) * 100.0;
        a = a.min(q);
        b = b.max(q);
    }
    let d = o.volume.dims;
    let l = IVec3::new((a.x.floor() as i32).max(0), (a.y.floor() as i32).max(0), (a.z.floor() as i32).max(0));
    let h = IVec3::new((b.x.ceil() as i32 + 1).min(d.x), (b.y.ceil() as i32 + 1).min(d.y), (b.z.ceil() as i32 + 1).min(d.z));
    (l.x < h.x && l.y < h.y && l.z < h.z).then_some((l, h))
}

impl VoxelWorld {
    /// `createStructure` (G5): a player's construction, a regional static object without design ([`EmptyGenerator`]): nothing
    /// generated, all its matter its edited bricks (the truth, kept compressed when given back), 16 to [`STRUCTURE_MOST`] voxels a side,
    /// its corner at `position` (m), turned by `rotation`. Its matter comes by `modify-volume/v1`. Named `id`, else the first
    /// `structure-<n>` not taken (the oracle numbers it from the world's count of what it made); `label` its display name
    /// (`Construction`). Refused for an id taken, dims out of range or a rotation not normalized (the transaction's checks).
    pub fn create_structure(
        &mut self,
        id: Option<&str>,
        label: Option<&str>,
        position: DVec3,
        rotation: DQuat,
        dims: IVec3,
    ) -> Result<ObjectId, String> {
        if let Some(id) = id {
            if self.objects.values().any(|o| o.name == id) {
                return Err(format!("id already taken: {id}"));
            }
        }
        if (0..3).any(|a| dims[a] < 16 || dims[a] > STRUCTURE_MOST) {
            return Err(format!("dims: whole numbers from 16 to {STRUCTURE_MOST} voxels expected"));
        }
        if !position.is_finite() {
            return Err("position [x, y, z] (its corner, m) expected".into());
        }
        let n = rotation.length();
        if !n.is_finite() || (n - 1.0).abs() > 1e-3 {
            return Err("rotation: a normalized quaternion expected".into());
        }
        let name = match id {
            Some(id) => id.to_string(),
            None => (1..).map(|k| format!("structure-{k}")).find(|n| !self.objects.values().any(|o| &o.name == n)).unwrap(),
        };
        let radius = self.objects.values().find_map(|o| o.regional.as_deref().map(|r| r.radius)).unwrap_or(FOCUS_RADIUS);
        let mut vol = SparseVolume::new(dims);
        let mut part = RegionalPart::new(&mut vol, Arc::new(EmptyGenerator), std::iter::empty(), radius);
        part.construction = true;
        let oid = self.add_object(name, Mode::Static, vol, position, rotation);
        let o = &mut self.objects[oid];
        o.label = Some(label.unwrap_or("Construction").chars().take(64).collect());
        o.regional = Some(Box::new(part));
        Ok(oid)
    }

    /// The world's regional objects.
    pub fn regional_ids(&self) -> Vec<ObjectId> {
        self.objects.iter().filter(|(_, o)| o.regional.is_some()).map(|(id, _)| id).collect()
    }

    /// Bricks `keys` of regional object `oid` generated (those not known yet), never an edit. The static matter's hold on the
    /// object's volume is let go first: the volume is written in place, never copied whole. The caller has the static matter read
    /// again before anything reads it (`refresh_statics`: the step's own after `step_regional`, else at its end).
    pub(crate) fn regional_generate(&mut self, oid: ObjectId, keys: &[BrickKey]) {
        if keys.is_empty() {
            return;
        }
        if !self.static_matter.objects.is_empty() {
            self.static_matter.set_objects(Vec::new());
        }
        self.static_objects_dirty = true;
        let Some(o) = self.objects.get_mut(oid) else { return };
        let Some(part) = o.regional.as_deref_mut() else { return };
        let v = Arc::make_mut(&mut o.volume);
        // (the generator's alone made on all threads, as the oracle's workers when asked ahead, `prefetch`, then adopted; an edited or
        // overridden one here)
        let (alone, here): (Vec<BrickKey>, Vec<BrickKey>) =
            keys.iter().copied().filter(|&k| !part.regional.is_known(k)).partition(|&k| part.regional.wants(k));
        if alone.len() > 8 {
            let (g, dims) = (part.regional.generator.as_ref(), v.dims);
            let make = |g: &dyn VoxelGenerator, k: BrickKey| (k, tp_voxel::regional_brick(g, dims, k, false));
            // (rayon on the native targets only: the core crates build for wasm32)
            #[cfg(not(target_arch = "wasm32"))]
            let made: Vec<(BrickKey, tp_voxel::RegionalBrick)> = {
                use rayon::prelude::*;
                // (each thread with the generator's caches of its own: behind their locks, sixteen were no faster than one)
                let own = || g.for_another_thread();
                alone.par_iter().with_min_len(4).map_init(own, |own, &k| make(own.as_deref().map_or(g, |o| o), k)).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let made: Vec<(BrickKey, tp_voxel::RegionalBrick)> = alone.iter().map(|&k| make(g, k)).collect();
            for (k, rb) in made {
                part.regional.adopt(v, k, rb);
            }
        } else {
            for &k in &alone {
                part.regional.ensure(v, k);
            }
        }
        for &k in &here {
            part.regional.ensure(v, k);
        }
        part.generated += (alone.len() + here.len()) as u64;
    }

    /// Every regional object's bricks that world box `[lo, hi]` covers and that may hold matter, generated (a writer's box, a body's).
    /// Nothing past `most` bricks of an object's box (`AHEAD_BRICKS`).
    pub(crate) fn regional_ensure_box(&mut self, lo: DVec3, hi: DVec3, most: i64) {
        for (oid, olo, ohi) in self.regional_boxes() {
            if (0..3).any(|a| lo[a] > ohi[a] || hi[a] < olo[a]) {
                continue;
            }
            let mut keys = Vec::new();
            self.regional_wanted(oid, lo, hi, most, &mut keys);
            self.regional_generate(oid, &keys);
        }
    }

    /// The regional objects and their world boxes.
    fn regional_boxes(&self) -> Vec<(ObjectId, DVec3, DVec3)> {
        self.objects
            .iter()
            .filter(|(_, o)| o.regional.is_some())
            .map(|(id, o)| {
                let (lo, hi) = o.world_aabb();
                (id, lo, hi)
            })
            .collect()
    }

    /// The bricks of regional object `oid` that world box `[lo, hi]` covers, not known yet and that may hold matter (none past `most`
    /// bricks of its box).
    fn regional_wanted(&mut self, oid: ObjectId, lo: DVec3, hi: DVec3, most: i64, keys: &mut Vec<BrickKey>) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let Some((l, h)) = bricks_of_box(o, lo, hi) else { return };
        let n = ((h - l + 15) / 16).as_i64vec3();
        if n.x * n.y * n.z <= most {
            o.regional.as_deref_mut().unwrap().regional.wanted_in(&o.volume, l, h, keys);
        }
    }

    /// What a regional object's step needs before the static matter is read (`regionalFocus`, `regionalAhead`): the bricks written
    /// since noted as edited, its physics chunks around the focus (what left them given back), the bricks around every body awake
    /// generated.
    pub(crate) fn step_regional(&mut self) {
        let ids = self.regional_ids();
        if ids.is_empty() {
            return;
        }
        self.regional_note_edits(&ids);
        self.split_regional(&ids);
        let regionals = self.regional_boxes();
        let readers = self.regional_readers(&regionals);
        self.regional_focus(&ids, &readers);
        self.regional_ahead(&regionals, &readers);
    }

    /// The bricks of the regional objects written since the last look (their volumes' `dirty`): edited, the truth from now on, to be
    /// drawn as they are.
    fn regional_note_edits(&mut self, ids: &[ObjectId]) {
        for &oid in ids {
            let o = &mut self.objects[oid];
            if o.volume.dirty.is_empty() {
                continue;
            }
            let part = o.regional.as_deref_mut().unwrap();
            // (written before it was generated: whatever its design had there that may hold matter is lost)
            let reg = &mut part.regional;
            part.unknown_writes +=
                o.volume.dirty.iter().filter(|&&k| !reg.is_known(k) && reg.may_hold(&o.volume, k)).count() as u64;
            let v = Arc::make_mut(&mut o.volume);
            for key in part.regional.note_written(v) {
                part.drawn.insert(key);
            }
        }
    }

    /// The regional objects' island searches (`splitDisconnected` for `o.regional`, session 87): from the cells removed since the last
    /// look, bounded (`detachedIslands(…, limit)`: [`STRUCTURE_ISLANDS`] for a construction, [`VoxelWorld::regional_islands`] for a scene's
    /// object, skipped past an eighth of that in seeds), reading the object through its bricks as they are generated (never a cut where
    /// its generated part ends). Past its limit nothing detaches. What it cuts off goes as the oracle's resting branch has it: a part still
    /// standing on the object's support a static piece of its own, the others falling (rubble or a body). A regional object is never
    /// released whole (a body of its generated bricks only): its search is bounded, the rest of it held. Run before the static matter is
    /// read again; what rests where matter went is checked with the step's other regions.
    fn split_regional(&mut self, ids: &[ObjectId]) {
        let mut regions: Vec<SupportRegion> = Vec::new();
        for &oid in ids {
            let Some(o) = self.objects.get_mut(oid) else { continue };
            if o.removed.is_empty() {
                continue;
            }
            let removed = std::mem::take(&mut o.removed);
            // (matter taken out of it: its lattice to look at again, `lostMatter`)
            o.regional.as_deref_mut().unwrap().lost_matter = true;
            if o.volume.solid_count == 0 {
                continue;
            }
            let part = o.regional.as_deref_mut().unwrap();
            let limit = if part.construction { STRUCTURE_ISLANDS } else { self.regional_islands };
            // (a scene's object with more seeds than an eighth of what it may explore: limited, nothing would detach, never searched: a
            // fracture's cut in a building of the big city, thousands of seeds)
            if limit == self.regional_islands && removed.len() > limit / 8 {
                part.islands[2] += 1;
                continue;
            }
            // (its bricks generated as the search reads them: the static matter lets go of its volume first, written in place)
            if !self.static_matter.objects.is_empty() {
                self.static_matter.set_objects(Vec::new());
            }
            self.static_objects_dirty = true;
            let o = &mut self.objects[oid];
            let part = o.regional.as_deref_mut().unwrap();
            let v = Arc::make_mut(&mut o.volume);
            let before = part.regional.known.len();
            let found = {
                let mut reader = RegionalReader { regional: &mut part.regional, volume: v };
                detached_islands_limited(&mut reader, &removed, false, limit)
            };
            part.generated += part.regional.known.len().saturating_sub(before) as u64;
            part.islands[0] += 1;
            if found.limited {
                part.islands[1] += 1;
            }
            if found.closed.is_empty() {
                continue;
            }
            let open = found.open_count > 0;
            let mut closed = found.closed;
            let (resting, nx) = (o.mode == Mode::Static && o.rests_on.is_some(), o.volume.dims.x);
            // (no anchor by an attachment: every part scores 0, the largest stays the object when all were closed)
            let mut parts: Vec<Vec<[i32; 4]>> = if open {
                closed.clone()
            } else {
                closed.sort_by(|a, b| b.len().cmp(&a.len()));
                closed[1..].to_vec()
            };
            if resting {
                let bottom: FxHashSet<(i32, i32)> = self.anchors_of(oid).into_iter().collect();
                let holds = |part: &[[i32; 4]]| part.iter().any(|c| bottom.contains(&(c[0] + nx * c[2], c[1])));
                if open {
                    // (the parts cut off that still stand: static pieces of their own; the others fall)
                    let (standing, falling): (Vec<_>, Vec<_>) = closed.into_iter().partition(|p| holds(p));
                    for p in &standing {
                        self.standing_piece(oid, p, &mut regions);
                    }
                    parts = falling;
                } else {
                    let mut loose: Vec<Vec<[i32; 4]>> = closed.into_iter().filter(|p| !holds(p)).collect();
                    loose.sort_by(|a, b| b.len().cmp(&a.len()));
                    // (the largest piece stays the object; never released whole: see above)
                    let count = self.objects[oid].volume.solid_count as usize;
                    let falls: usize = loose.iter().map(|p| p.len()).sum();
                    if !loose.is_empty() && loose[0].len() > count.saturating_sub(falls) {
                        loose.remove(0);
                    }
                    parts = loose;
                }
            }
            if let Some(part) = self.objects[oid].regional.as_deref_mut() {
                part.islands[3] += parts.len() as u64;
            }
            for p in parts {
                self.drop_cells(oid, p, &mut regions);
            }
        }
        self.support_regions.extend(regions);
    }

    /// `regionalFocus`: each regional object's physics chunks within its radius of any focus point (the focus alone when none is given);
    /// when they change, its bricks outside them given back (generated ones dropped, edited ones compressed), except those around
    /// `readers` ([`regional_readers`](Self::regional_readers): given back and made again at each step, 20 000 of them, by pieces flying by
    /// a tower while the focus moved).
    fn regional_focus(&mut self, ids: &[ObjectId], readers: &[(DVec3, DVec3)]) {
        let points = if self.focus_points.is_empty() { vec![self.focus] } else { self.focus_points.clone() };
        for &oid in ids {
            let o = &self.objects[oid];
            let part = o.regional.as_deref().unwrap();
            let d = o.volume.dims;
            let n = IVec3::new((d.x + 63) / 64, (d.y + 63) / 64, (d.z + 63) / 64);
            let r = part.radius * 100.0;
            let mut next = FxHashSet::default();
            for &p in &points {
                let l = o.rotation.conjugate() * (p - o.position) * 100.0;
                let lo = ((l - r) / 64.0).floor().as_ivec3().max(IVec3::ZERO);
                let hi = ((l + r) / 64.0).floor().as_ivec3().min(n - 1);
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            next.insert(ChunkKey::new(x as u32, y as u32, z as u32));
                        }
                    }
                }
            }
            if next == part.active {
                continue;
            }
            let mut keep = next.clone();
            for &(lo, hi) in readers {
                let Some((l, h)) = bricks_of_box(o, lo, hi) else { continue };
                let (l, h) = (l / 64, (h - 1) / 64);
                for z in l.z..=h.z {
                    for y in l.y..=h.y {
                        for x in l.x..=h.x {
                            keep.insert(ChunkKey::new(x as u32, y as u32, z as u32));
                        }
                    }
                }
            }
            let evict = !part.regional.known.is_empty();
            if evict && !self.static_matter.objects.is_empty() {
                self.static_matter.set_objects(Vec::new());
            }
            self.static_objects_dirty |= evict;
            let o = &mut self.objects[oid];
            let part = o.regional.as_deref_mut().unwrap();
            if evict {
                let v = Arc::make_mut(&mut o.volume);
                part.regional.evict(v, |key| keep.contains(&key.chunk_key()));
            }
            part.active = next;
        }
    }

    /// The world boxes of what reads the regional objects as it moves (`regionalAhead`), those near `regionals` only: the bodies awake and
    /// the flying chunks, where they are and will be within [`REACH_S`]; the kinematic objects (an actor's parts, their feet's rays) within
    /// [`AHEAD_S`]. The grains read the objects through their design (`peek`), what they land on generated as they are laid.
    fn regional_readers(&self, regionals: &[(ObjectId, DVec3, DVec3)]) -> Vec<(DVec3, DVec3)> {
        let mut boxes: Vec<(DVec3, DVec3)> = Vec::new();
        let mut swept = |lo: DVec3, hi: DVec3, ahead: DVec3, around: f64| {
            let (lo, hi) = (lo.min(lo + ahead) - DVec3::splat(around), hi.max(hi + ahead) + DVec3::splat(around));
            if regionals.iter().any(|&(_, a, b)| lo.cmple(b).all() && hi.cmpge(a).all()) {
                boxes.push((lo, hi));
            }
        };
        for (_, o) in &self.objects {
            if o.regional.is_some() || o.mode == Mode::Static {
                continue;
            }
            let (lo, hi) = o.world_aabb();
            if o.mode == Mode::Kinematic {
                swept(lo, hi, o.velocity * AHEAD_S, AROUND);
                continue;
            }
            let Some(h) = o.body else { continue };
            let Some((_, _, v, _, sleeping)) = self.physics.body_pose(h) else { continue };
            if !sleeping {
                swept(lo, hi, v * REACH_S, AROUND);
            }
        }
        for c in &self.flying_chunks {
            if let Some(o) = self.objects.get(c.object) {
                let (lo, hi) = o.world_aabb();
                swept(lo, hi, c.velocity * REACH_FLYING_S, AROUND_FLYING);
            }
        }
        boxes
    }

    /// `regionalAhead`: the bricks of the regional objects in `readers`' boxes ([`regional_readers`](Self::regional_readers)) generated
    /// before they are read, all of an object's at once.
    fn regional_ahead(&mut self, regionals: &[(ObjectId, DVec3, DVec3)], readers: &[(DVec3, DVec3)]) {
        for &(oid, ..) in regionals {
            let mut keys = Vec::new();
            for &(lo, hi) in readers {
                self.regional_wanted(oid, lo, hi, AHEAD_BRICKS, &mut keys);
            }
            keys.sort_unstable();
            keys.dedup();
            self.regional_generate(oid, &keys);
        }
    }

    /// The bricks of the regional objects a command will write, generated first (its shape's box, a blast's crater with its reach).
    pub(crate) fn regional_before(&mut self, c: &Command) {
        if let Command::Aimed { command, .. } = c {
            self.regional_before(command);
            return;
        }
        let sphere = |p: DVec3, r: f64| (p - DVec3::splat(r), p + DVec3::splat(r));
        let (lo, hi) = match c {
            Command::Dig { center, radius_m, .. } => sphere(*center, radius_m + 0.1),
            Command::Bullet { point, radius_m, .. } => sphere(*point, radius_m + 0.1),
            // (a blast: the bricks its fracture reads, generated by the blast itself as its plan's job reads them, `regional_prefetch`)
            Command::Ignite { center, radius_m } => sphere(*center, radius_m + 0.5),
            Command::Recolor { center, radius_m, .. } => sphere(*center, radius_m + 0.1),
            Command::ModifyVolume { shape, .. } => match *shape {
                ModifyShape::Sphere { center, radius_m } => sphere(DVec3::from_array(center), radius_m + 0.1),
                ModifyShape::Box { min, max } => {
                    (DVec3::from_array(min) - DVec3::splat(0.1), DVec3::from_array(max) + DVec3::splat(0.1))
                }
                ModifyShape::Blade { center, half_width_m, half_thickness_m, .. } => {
                    sphere(DVec3::from_array(center), half_width_m.max(half_thickness_m) + 0.1)
                }
            },
            _ => return,
        };
        if self.objects.values().any(|o| o.regional.is_some()) {
            let was = std::mem::replace(&mut self.static_objects_dirty, false);
            self.regional_ensure_box(lo, hi, i64::MAX);
            // (its bricks made here, the static matter was let go: read again now, the command and a pick before the next step read it. What a command before this one changed waits
            // for the step, as in a world without such objects: read again at each, a cut of twenty commands read every object twenty times)
            if self.static_objects_dirty {
                self.refresh_statics();
            } else {
                self.static_objects_dirty = was;
            }
        }
    }

    /// After a command: the bricks it wrote in the regional objects noted as edited at once (`RegionalVolume.set` makes them so as it
    /// writes): read as written by what reads them before the next step (`peek`, rays, a construction built and looked at).
    pub(crate) fn regional_after(&mut self) {
        if self.objects.values().any(|o| o.regional.is_some() && !o.volume.dirty.is_empty()) {
            let ids = self.regional_ids();
            self.regional_note_edits(&ids);
        }
        // (bricks generated by the command let go of the static matter: read again now, a pick before the next step reads it)
        if self.static_objects_dirty && self.static_matter.objects.is_empty() && self.objects.values().any(|o| o.regional.is_some()) {
            self.refresh_statics();
        }
    }

    /// The bricks a fracture of `plan` may read in regional object `oid` ([`fracture_ahead`]) generated, on all threads (the oracle's
    /// `RegionalVolume.prefetch(job.ahead())` to its generation workers, before its job reads); the static matter read again after.
    pub(crate) fn regional_prefetch(&mut self, oid: ObjectId, plan: &tp_physics::FracturePlan) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let Some(part) = o.regional.as_deref_mut() else { return };
        let keys = fracture_ahead(&mut part.regional, &o.volume, plan);
        self.regional_generate(oid, &keys);
    }

    /// Whether a blast of `radius_m` at `local` (m, in its frame) breaks regional object `oid` into blocks (`fractureBody`): by the nearest
    /// matter that breaks within its radius ([`matter_near`]), else by its main one, of the bricks generated so far (`mainMatterOf`).
    pub(crate) fn regional_breaks(&mut self, oid: ObjectId, local: DVec3, radius_m: f64) -> bool {
        let palette = Arc::clone(&self.palette);
        let breaks = |m: u8| palette.material(m).is_some_and(|x| x.fracture.is_some());
        let Some(o) = self.objects.get(oid) else { return false };
        let Some(part) = o.regional.as_deref() else { return false };
        if matter_near(&part.regional, &o.volume, local, radius_m, &breaks, true) != 0 {
            return true;
        }
        // (its bricks come and go: never the matter kept from an earlier look)
        self.main_matters.remove(&oid);
        let m = self.main_matter_of(oid);
        self.main_matters.remove(&oid);
        breaks(m)
    }

    /// The lowest cells `[x, y, z]` of regional object `oid`'s columns, one in `S` a side, what it stands by at its first support check
    /// (`supported`): in its five lowest layers of bricks, a column's read up to the first that holds them, on all threads, none kept (the
    /// five of every column were generated: 2 760 bricks of laid stones for a keep, 1.6 s in the step of its first cut).
    pub(crate) fn regional_bottoms(&self, oid: ObjectId) -> Vec<[i32; 3]> {
        let Some(o) = self.objects.get(oid) else { return Vec::new() };
        let Some(part) = o.regional.as_deref() else { return Vec::new() };
        let (v, reg, d) = (&*o.volume, &part.regional, o.volume.dims);
        let n = (d + 15) / 16;
        let written = v.bricks.keys().chain(v.uniform.keys()).chain(reg.stored.keys()).chain(reg.pending.keys());
        let written = written.map(|k| k.coords()[1] as i32).min().unwrap_or(n.y);
        let holds = |by: i32| {
            by >= written || reg.generator.classify(IVec3::new(0, by * 16, 0), IVec3::new(d.x, d.y.min(by * 16 + 16), d.z)) != 0
        };
        let Some(low) = (0..n.y).find(|&by| holds(by)) else { return Vec::new() };
        let s = crate::supports::foot_stride((d.x * d.z) as usize) as usize;
        let column = |g: &dyn VoxelGenerator, (bx, bz): (i32, i32)| {
            let xs = || (bx * 16..d.x.min(bx * 16 + 16)).step_by(s);
            let mut left: Vec<(i32, i32)> = (bz * 16..d.z.min(bz * 16 + 16)).step_by(s).flat_map(|z| xs().map(move |x| (x, z))).collect();
            let mut out = Vec::new();
            for by in low..n.y.min(low + 5) {
                if left.is_empty() {
                    break;
                }
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                let made = reg.wants(key).then(|| tp_voxel::regional_brick(g, d, key, false));
                let at = |x: i32, y: i32, z: i32| match &made {
                    None => reg.peek(v, x, y, z),
                    Some(RegionalBrick::Empty) => 0,
                    Some(RegionalBrick::Uniform(m)) => *m,
                    Some(RegionalBrick::Cells(c)) => c[Brick::index((x & 15) as usize, (y & 15) as usize, (z & 15) as usize)],
                };
                left.retain(|&(x, z)| {
                    let y = (by * 16..d.y.min(by * 16 + 16)).find(|&y| at(x, y, z) != 0);
                    out.extend(y.map(|y| [x, y, z]));
                    y.is_none()
                });
            }
            out
        };
        let columns: Vec<(i32, i32)> = (0..n.z).flat_map(|bz| (0..n.x).map(move |bx| (bx, bz))).collect();
        // (rayon on the native targets only: the core crates build for wasm32)
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            let own = || reg.generator.for_another_thread();
            let made: Vec<Vec<[i32; 3]>> = columns
                .into_par_iter()
                .with_min_len(4)
                .map_init(own, |own, c| column(own.as_deref().map_or(reg.generator.as_ref(), |o| o), c))
                .collect();
            made.concat()
        }
        #[cfg(target_arch = "wasm32")]
        columns.into_iter().flat_map(|c| column(reg.generator.as_ref(), c)).collect()
    }

    /// The bricks of regional object `oid` a heap laid at world point `p` can reach (`deposit_into_volume`: its cell, 16 voxels
    /// around, 9 layers up), generated before the grains are laid into it; the static matter read again.
    pub(crate) fn regional_ensure_heap(&mut self, oid: ObjectId, p: DVec3) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let Some(part) = o.regional.as_deref_mut() else { return };
        let l = o.rotation.conjugate() * (p - o.position) * 100.0;
        let c = IVec3::new(l.x.floor() as i32, l.y.floor() as i32, l.z.floor() as i32);
        let mut keys = Vec::new();
        part.regional.wanted_in(&o.volume, c - IVec3::new(16, 1, 16), c + IVec3::new(17, 10, 17), &mut keys);
        if keys.is_empty() {
            return;
        }
        self.regional_generate(oid, &keys);
        self.refresh_statics();
    }

    /// The regional objects' bricks edited since the last call (`(object, keys)`): what the renderer draws as they are.
    pub fn take_regional_edits(&mut self) -> Vec<(ObjectId, Vec<BrickKey>)> {
        let ids = self.regional_ids();
        self.regional_note_edits(&ids);
        let mut out = Vec::new();
        for oid in ids {
            let part = self.objects[oid].regional.as_deref_mut().unwrap();
            if part.drawn.is_empty() {
                continue;
            }
            let mut keys: Vec<BrickKey> = part.drawn.drain().collect();
            keys.sort_unstable();
            out.push((oid, keys));
        }
        out
    }

    /// Bricks `keys` of object `oid` as they are (level 0), for the renderer: a regional object's edited bricks.
    pub fn brick_contents(&self, oid: ObjectId, keys: &[BrickKey]) -> Vec<(BrickKey, tp_voxel::NodeContent)> {
        let Some(o) = self.objects.get(oid) else { return Vec::new() };
        let stored = o.regional.as_deref().map(|p| &p.regional.stored);
        keys.iter()
            .map(|&k| {
                // (an edited brick the focus gave back: its runs, never read as air)
                if let Some(rle) = stored.and_then(|s| s.get(&k)) {
                    let mut cells = Box::new([0u8; tp_voxel::BRICK_CELLS]);
                    tp_voxel::decode_brick_rle(rle, &mut cells);
                    let m = cells[0];
                    let c = if cells.iter().all(|&c| c == m) {
                        if m == 0 { tp_voxel::NodeContent::Empty } else { tp_voxel::NodeContent::Uniform(m) }
                    } else {
                        tp_voxel::NodeContent::Detailed(cells)
                    };
                    return (k, c);
                }
                let c = if let Some(b) = o.volume.bricks.get(&k) {
                    tp_voxel::NodeContent::Detailed(b.cells.to_box())
                } else {
                    match o.volume.uniform_at(k) {
                        0 => tp_voxel::NodeContent::Empty,
                        m => tp_voxel::NodeContent::Uniform(m),
                    }
                };
                (k, c)
            })
            .collect()
    }

    /// The nearest regional object's matter along a ray (world, `dir` normalized) within `max` m, read from its bricks where they are
    /// generated and from its design elsewhere (`peek`, never generating): its empty bricks skipped by their classification.
    pub(crate) fn regional_ray(&self, origin: DVec3, dir: DVec3, max: f64, skip: &dyn Fn(ObjectId) -> bool) -> Option<WorldRayHit> {
        let mut best: Option<WorldRayHit> = None;
        for (oid, o) in &self.objects {
            let Some(part) = o.regional.as_deref().filter(|_| !skip(oid)) else { continue };
            let limit = best.as_ref().map_or(max, |b| b.distance_m);
            if let Some((t, n, m)) = ray_object(o, part, origin, dir, limit) {
                best = Some(WorldRayHit {
                    distance_m: t,
                    point: origin + dir * t,
                    normal: o.rotation * n,
                    material: m,
                    target: WorldHitTarget::StaticObject(oid),
                });
            }
        }
        best
    }
}

/// Ray `origin + t dir` (world) against regional object `o` within `limit` m: `(t, local normal, matter)` of its first cell.
fn ray_object(o: &VoxelObject, part: &RegionalPart, origin: DVec3, dir: DVec3, limit: f64) -> Option<(f64, DVec3, u8)> {
    let inv: DQuat = o.rotation.conjugate();
    // (in its voxels)
    let p = inv * (origin - o.position) * 100.0;
    let d = inv * dir;
    let dims = o.volume.dims;
    let size = DVec3::new(dims.x as f64, dims.y as f64, dims.z as f64);
    // (the ray's span in its box, and the axis it enters by)
    let (mut t0, mut t1, mut axis) = (0.0f64, limit * 100.0, usize::MAX);
    for a in 0..3 {
        if d[a].abs() < 1e-12 {
            if p[a] < 0.0 || p[a] >= size[a] {
                return None;
            }
            continue;
        }
        let (u, v) = ((0.0 - p[a]) / d[a], (size[a] - p[a]) / d[a]);
        if u.min(v) > t0 {
            t0 = u.min(v);
            axis = a;
        }
        t1 = t1.min(u.max(v));
    }
    if t0 >= t1 {
        return None;
    }
    let normal_of = |a: usize| {
        let mut n = DVec3::ZERO;
        if a < 3 {
            n[a] = -d[a].signum();
        }
        n
    };
    let step = IVec3::new(d.x.signum() as i32, d.y.signum() as i32, d.z.signum() as i32);
    let next = |c: i32, a: usize, s: f64| -> f64 {
        if d[a].abs() < 1e-12 {
            return f64::INFINITY;
        }
        let edge = if d[a] > 0.0 { (c + 1) as f64 * s } else { c as f64 * s };
        (edge - p[a]) / d[a]
    };
    let gap = |a: usize, s: f64| if d[a].abs() < 1e-12 { f64::INFINITY } else { s / d[a].abs() };
    let reg = &part.regional;
    let v = &o.volume;
    let nb = IVec3::new((dims.x + 15) / 16, (dims.y + 15) / 16, (dims.z + 15) / 16);
    // Bricks along the ray (Amanatides–Woo), then the cells of those that may hold matter.
    let start = p + d * (t0 + 1e-7);
    let mut b = IVec3::new((start.x / 16.0).floor() as i32, (start.y / 16.0).floor() as i32, (start.z / 16.0).floor() as i32);
    let mut tb = DVec3::new(next(b.x, 0, 16.0), next(b.y, 1, 16.0), next(b.z, 2, 16.0));
    let db = DVec3::new(gap(0, 16.0), gap(1, 16.0), gap(2, 16.0));
    let mut t_enter = t0;
    while t_enter < t1 && (0..3).all(|a| b[a] >= 0 && b[a] < nb[a]) {
        let t_exit = tb.min_element().min(t1);
        let key = BrickKey::new(b.x as u32, b.y as u32, b.z as u32);
        let class = if reg.is_known(key) {
            if v.has_brick(key) { -1 } else { 0 }
        } else if reg.stored.contains_key(&key) || reg.pending.contains_key(&key) {
            -1
        } else {
            reg.classify_brick(dims, key)
        };
        if class > 0 {
            return Some((t_enter / 100.0, normal_of(axis), class as u8));
        }
        if class < 0 {
            let q = p + d * (t_enter + 1e-7);
            let mut c = IVec3::new(q.x.floor() as i32, q.y.floor() as i32, q.z.floor() as i32);
            let mut tc = DVec3::new(next(c.x, 0, 1.0), next(c.y, 1, 1.0), next(c.z, 2, 1.0));
            let dc = DVec3::new(gap(0, 1.0), gap(1, 1.0), gap(2, 1.0));
            let (mut t, mut cell_axis) = (t_enter, axis);
            while t < t_exit && c.x >> 4 == b.x && c.y >> 4 == b.y && c.z >> 4 == b.z {
                let m = reg.peek(v, c.x, c.y, c.z);
                if m != 0 {
                    return Some((t / 100.0, normal_of(cell_axis), m));
                }
                let a = if tc.x < tc.y && tc.x < tc.z { 0 } else if tc.y < tc.z { 1 } else { 2 };
                t = tc[a];
                c[a] += step[a];
                tc[a] += dc[a];
                cell_axis = a;
            }
        }
        let a = if tb.x < tb.y && tb.x < tb.z { 0 } else if tb.y < tb.z { 1 } else { 2 };
        t_enter = tb[a];
        b[a] += step[a];
        tb[a] += db[a];
        axis = a;
    }
    None
}

/// The bricks a fracture of `plan` may read in a regional volume (`FractureJob.ahead`, `list(false)`), those its design may hold, not
/// known yet: within its reach (`reach × (1 + rough / 2) × (1 + EDGE_NOISE)` of its point, by their boxes), a brick more for the faces its
/// island seeds read, and the boxes its seeds are drawn in (`reach + 2 spacing`); a mask's bricks and those beside them. Generated before
/// its job reads, they are what it reads in place in the oracle (`ensure` as it reads): the same seeds, pieces, writes and island seeds.
pub fn fracture_ahead(regional: &mut Regional, volume: &SparseVolume, plan: &tp_physics::FracturePlan) -> Vec<BrickKey> {
    let dims = volume.dims;
    let n = IVec3::new((dims.x + 15) / 16, (dims.y + 15) / 16, (dims.z + 15) / 16);
    let mut out = Vec::new();
    let mut take = |regional: &mut Regional, key: BrickKey| {
        if !regional.is_known(key) && regional.may_hold(volume, key) {
            out.push(key);
        }
    };
    if let Some(mask) = &plan.mask {
        let [mx, my, mz] = mask.dims;
        for j in 0..my {
            for k in 0..mz {
                for i in 0..mx {
                    if mask.cells[i + mx * (k + mz * j)] == 0 {
                        continue;
                    }
                    // (its 2³ bricks and a brick around them)
                    for dz in -1..3i32 {
                        for dy in -1..3i32 {
                            for dx in -1..3i32 {
                                let b = IVec3::new(2 * i as i32 + dx, 2 * j as i32 + dy, 2 * k as i32 + dz);
                                if b.cmpge(IVec3::ZERO).all() && b.cmplt(n).all() {
                                    take(regional, BrickKey::new(b.x as u32, b.y as u32, b.z as u32));
                                }
                            }
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        return out;
    }
    let edge = if plan.rough > 0.0 { 1.0 + tp_physics::fracture::EDGE_NOISE } else { 1.0 };
    let r = (plan.reach * (1.0 + plan.rough / 2.0) * edge + 16.0).max(plan.reach + 2.0 * plan.spacing.max(4.0));
    if !r.is_finite() {
        return out;
    }
    let p = plan.point;
    let lo = IVec3::new(((p.x - r) / 16.0).floor() as i32, ((p.y - r) / 16.0).floor() as i32, ((p.z - r) / 16.0).floor() as i32).max(IVec3::ZERO);
    let hi = IVec3::new(((p.x + r) / 16.0).floor() as i32, ((p.y + r) / 16.0).floor() as i32, ((p.z + r) / 16.0).floor() as i32).min(n - 1);
    for bz in lo.z..=hi.z {
        for by in lo.y..=hi.y {
            for bx in lo.x..=hi.x {
                let mut d = 0.0;
                for (a, b) in [(p.x, bx), (p.y, by), (p.z, bz)] {
                    let b = f64::from(b) * 16.0;
                    let g = (b - a).max(a - (b + 16.0)).max(0.0);
                    d += g * g;
                }
                if d <= r * r {
                    take(regional, BrickKey::new(bx as u32, by as u32, bz as u32));
                }
            }
        }
    }
    out
}

/// The matter of a regional object at `local` (m, in its frame), or the nearest along its axes within `reach` m (`matterNear`), 0 none;
/// `breaks`: those that count (with `broken`, the matters that break into blocks: a rocket into a window strikes the wall, not its
/// glass). None of them on the axes: the nearest on a lattice of 13³ within the sphere (`wide`, the oracle's `broken` only), its design's
/// cells read without generating anything (`peek`).
pub fn matter_near(regional: &Regional, volume: &SparseVolume, local: DVec3, reach: f64, breaks: &dyn Fn(u8) -> bool, wide: bool) -> u8 {
    let c = (local * 100.0).floor();
    let c = IVec3::new(c.x as i32, c.y as i32, c.z as i32);
    let r = tp_math::js_round(reach * 100.0) as i32;
    for s in 0..=r {
        for a in 0..if s > 0 { 6 } else { 1 } {
            let mut q = c;
            q[a >> 1] += if a & 1 != 0 { -s } else { s };
            let m = regional.peek(volume, q.x, q.y, q.z);
            if m != 0 && breaks(m) {
                return m;
            }
        }
    }
    let (mut best, mut d2) = (0u8, i32::MAX);
    if wide {
        let step = (tp_math::js_round(f64::from(r) / 6.0) as i32).max(1);
        for dz in (-r..=r).step_by(step as usize) {
            for dy in (-r..=r).step_by(step as usize) {
                for dx in (-r..=r).step_by(step as usize) {
                    let e = dx * dx + dy * dy + dz * dz;
                    if e >= d2 || e > r * r {
                        continue;
                    }
                    let m = regional.peek(volume, c.x + dx, c.y + dy, c.z + dz);
                    if m != 0 && breaks(m) {
                        (best, d2) = (m, e);
                    }
                }
            }
        }
    }
    best
}
