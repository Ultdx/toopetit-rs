//! Parallel voxel-read contact solver (`voxel-contacts.ts`, Phases 28, 29.13, 30, 31.5, 33.2).
//!
//! Before each Rapier step, evaluates every awake rigid body's surface sample points against
//! [`StaticMatter`] **in parallel via `rayon`** (sequential fallback on `wasm32`) and places
//! pooled `6 × 2 × 6 cm` proxy cuboids on a shared fixed carrier body in `rapier3d`.
//!
//! Preserved invariants:
//! - `ACTOR_SIDE = 4` points per box side for articulated actor parts (Session 102).
//! - `POINTS_MOST = 2048`, `PIECE_POINTS = 512`, `MAX_CONTACTS = 96`, `MARGIN = 0.012`,
//!   `DEEP = 0.05`, `HALF = 0.03`, `THICK = 0.01`, `COVERED = 0.03²`.
//! - Golden-ratio (`0.618...`) scattered box ordering for large multi-box bodies (`BIG_BOXES = 12`).
//! - Resting proxy reuse (`KEEP = 0.001`, `SLOW = 0.01`) when static matter signature is unchanged.
//! - `born`-in-object grace set and `airy_box` (< 100 kg/m³ foliage exclusion for felled trees).
//! - `splinter_work` energy gating for wood/brittle static matter breakthroughs.

use glam::{DQuat, DVec3, IVec3, Vec3};
use rapier3d::prelude::{
    ActiveHooks, ColliderBuilder, ColliderHandle, ColliderSet, Pose, RigidBodyBuilder,
    RigidBodyHandle, RigidBodySet, Rotation, SoftBodySet, Vector,
};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_voxel::{Palette, Shape};

use crate::floating_origin::FloatingOrigin;
use crate::static_matter::{ObjectId, StaticContact, StaticCursor, StaticMatter};

pub const MAX_CONTACTS: usize = 96;
pub const MARGIN: f64 = 0.012;
pub const DEEP: f64 = 0.05;
/// The points of a body sunk in the ground that push it out, at most.
const SUNK_MOST: usize = 16;
pub const PROXY_HALF: f32 = 0.03;
pub const PROXY_THICK: f32 = 0.01;
pub const COVERED_SQ: f64 = 0.03 * 0.03;
pub const KEEP_DIST: f64 = 0.001;
pub const SLOW_SPEED: f64 = 0.01;
pub const POINTS_MOST: usize = 2048;
pub const PIECE_POINTS: usize = 512;
pub const ACTOR_SIDE: usize = 4;
pub const BIG_BOXES: usize = 12;
pub const SPLINTER_ENERGY: f64 = 2000.0;
pub const BRITTLE_ENERGY: f64 = 50.0;

/// True when a box of a felled tree is mostly air/foliage (`< 100 kg/m³`) and should not support it.
#[inline]
pub fn airy_box(mass: f64, lo: IVec3, hi: IVec3) -> bool {
    let vol_m3 = ((hi.x - lo.x) as f64)
        * ((hi.y - lo.y) as f64)
        * ((hi.z - lo.z) as f64)
        * 1e-6;
    mass < 100.0 * vol_m3
}

/// Cached local-frame surface sample points for one rigid body group.
#[derive(Debug, Clone)]
pub struct BodyPoints {
    pub signature: u64,
    pub local: Vec<DVec3>,
    pub out_dir: Vec<DVec3>,
    /// Start index of each box's points (length = `num_boxes + 1`). First 8 of each box are corners.
    pub box_starts: Vec<usize>,
    /// Golden-ratio scattered traversal order over boxes.
    pub order: Vec<usize>,
    pub dense: bool,
    pub cover_sq: f64,
    pub bounded: bool,
    /// The body is an actor's part (a humanoid's, a model's): `keep_proxies` is theirs alone.
    pub actor: bool,
}

impl BodyPoints {
    /// Build surface sample points from the body's member boxes (`(shape, body_offset, body_rot, felled)`).
    pub fn build(
        signature: u64,
        members: &[(&[Shape], DVec3, DQuat, [i32; 3], bool)],
        is_actor: bool,
        is_piece: bool,
        bounded: bool,
    ) -> Self {
        let extent = members
            .iter()
            .flat_map(|m| m.3.iter().copied())
            .max()
            .unwrap_or(16) as f64
            * 0.01;
        let spacing = if extent < 0.5 { 0.02 } else { 0.15 };
        let first_cap = if is_actor { ACTOR_SIDE } else { 8 };
        let limit = if is_piece { PIECE_POINTS } else { POINTS_MOST };

        let mut most = first_cap;
        if bounded {
            for &cap in &[8usize, 4, 2, 1] {
                if cap > first_cap {
                    continue;
                }
                let mut total = 0usize;
                for (shapes, _, _, _, felled) in members {
                    for s in *shapes {
                        if *felled && airy_box(s.mass, s.min, s.max) {
                            continue;
                        }
                        let a = (((s.max[0] - s.min[0]) as f64 * 0.01 / spacing).ceil() as usize)
                            .clamp(1, cap);
                        let b = (((s.max[1] - s.min[1]) as f64 * 0.01 / spacing).ceil() as usize)
                            .clamp(1, cap);
                        let c = (((s.max[2] - s.min[2]) as f64 * 0.01 / spacing).ceil() as usize)
                            .clamp(1, cap);
                        total += (a + 1) * (b + 1) * (c + 1)
                            - a.saturating_sub(1) * b.saturating_sub(1) * c.saturating_sub(1);
                    }
                }
                most = cap;
                if total <= limit {
                    break;
                }
            }
        }

        let mut local = Vec::new();
        let mut out_dir = Vec::new();
        let mut box_starts = Vec::new();

        for &(shapes, offset, rot, _, felled) in members {
            for s in shapes {
                if felled && airy_box(s.mass, s.min, s.max) {
                    continue;
                }
                box_starts.push(local.len());
                let size = DVec3::new(
                    (s.max[0] - s.min[0]) as f64 * 0.01,
                    (s.max[1] - s.min[1]) as f64 * 0.01,
                    (s.max[2] - s.min[2]) as f64 * 0.01,
                );
                let steps = [
                    ((size.x / spacing).ceil() as usize).clamp(1, most),
                    ((size.y / spacing).ceil() as usize).clamp(1, most),
                    ((size.z / spacing).ceil() as usize).clamp(1, most),
                ];
                let lo_m = DVec3::new(
                    s.min[0] as f64 * 0.01,
                    s.min[1] as f64 * 0.01,
                    s.min[2] as f64 * 0.01,
                );
                // Pass 0: 8 box corners first; Pass 1: face/edge grid points.
                for pass in 0..2 {
                    for a in 0..=steps[0] {
                        for b in 0..=steps[1] {
                            for c in 0..=steps[2] {
                                if a != 0
                                    && a != steps[0]
                                    && b != 0
                                    && b != steps[1]
                                    && c != 0
                                    && c != steps[2]
                                {
                                    continue;
                                }
                                let corner = (a == 0 || a == steps[0])
                                    && (b == 0 || b == steps[1])
                                    && (c == 0 || c == steps[2]);
                                if corner != (pass == 0) {
                                    continue;
                                }
                                let lp = lo_m
                                    + DVec3::new(
                                        size.x * (a as f64) / (steps[0] as f64),
                                        size.y * (b as f64) / (steps[1] as f64),
                                        size.z * (c as f64) / (steps[2] as f64),
                                    );
                                local.push(offset + rot * lp);
                                let ex = if a == 0 { -1.0 } else if a == steps[0] { 1.0 } else { 0.0 };
                                let ey = if b == 0 { -1.0 } else if b == steps[1] { 1.0 } else { 0.0 };
                                let ez = if c == 0 { -1.0 } else if c == steps[2] { 1.0 } else { 0.0 };
                                let d = DVec3::new(ex, ey, ez).normalize();
                                out_dir.push(rot * d);
                            }
                        }
                    }
                }
            }
        }
        box_starts.push(local.len());
        Self::told(signature, local, out_dir, box_starts, spacing < 0.1, extent, bounded, is_actor)
    }

    /// The points of a piece on its matter, not on its boxes: `groups` of eight at the most, each a place and what way it faces (body frame, m); `extent`: its
    /// longest side (m).
    pub fn of_matter(signature: u64, groups: &[Vec<(DVec3, DVec3)>], extent: f64) -> Self {
        let mut box_starts = vec![0];
        for g in groups {
            box_starts.push(box_starts[box_starts.len() - 1] + g.len());
        }
        let (local, out_dir) = groups.iter().flatten().copied().unzip();
        Self::told(signature, local, out_dir, box_starts, false, extent, true, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn told(signature: u64, local: Vec<DVec3>, out_dir: Vec<DVec3>, box_starts: Vec<usize>, dense: bool, extent: f64, bounded: bool, actor: bool) -> Self {
        let nb = box_starts.len().saturating_sub(1);
        let mut order = vec![0usize; nb];
        let mut taken = vec![false; nb];
        for k in 0..nb {
            let mut j = (((k as f64) * 0.6180339887498949 * (nb as f64)) as usize) % nb;
            while taken[j] {
                j = (j + 1) % nb;
            }
            taken[j] = true;
            order[k] = j;
        }

        let cover_sq = if bounded && extent >= 2.0 {
            (extent / 6.0).powi(2)
        } else {
            0.0
        };

        Self {
            signature,
            local,
            out_dir,
            box_starts,
            order,
            dense,
            cover_sq,
            bounded,
            actor,
        }
    }
}

/// Brittle or splintering static object impact collected during contact placement.
#[derive(Debug, Clone)]
pub struct BrittleBreakEvent {
    pub body: RigidBodyHandle,
    pub by: ObjectId,
    pub target: ObjectId,
    pub point: DVec3,
    pub normal: DVec3,
    pub speed: f64,
    pub brittle: bool,
    pub work: f64,
}

/// Snapshot of one awake rigid body passed into parallel contact evaluation.
pub struct ContactBodyTask {
    pub body: RigidBodyHandle,
    pub primary_object: ObjectId,
    pub world_pos: DVec3,
    pub rotation: DQuat,
    pub world_com: DVec3,
    pub linvel: DVec3,
    pub angvel: DVec3,
    pub mass: f64,
    pub skip_terrain: bool,
    /// It is over the ground of every column it reaches that is not loaded, and touches nothing of them in this step.
    pub over_missing: bool,
    pub first_placement: bool,
    pub ignored: FxHashSet<ObjectId>,
    pub breaking_objects: FxHashSet<ObjectId>,
}

/// One placed contact point returned from parallel evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ContactSample {
    pub point: DVec3,
    pub normal: DVec3,
    pub depth: f64,
    pub object: Option<ObjectId>,
}

/// Per-body output from parallel contact evaluation.
pub struct ContactBodyResult {
    pub body: RigidBodyHandle,
    pub reused: bool,
    pub sig: Option<u64>,
    /// Each contact's surface point, its normal, the static object it is on (none: the terrain) and that matter.
    pub proxies: Vec<(DVec3, DVec3, Option<ObjectId>, u8)>,
    pub samples: Vec<ContactSample>,
    pub held_indices: FxHashSet<usize>,
    pub inside_objects: FxHashSet<ObjectId>,
    pub breaks: Vec<BrittleBreakEvent>,
    pub points_checked: u64,
    pub lookups: u64,
    pub rays: u64,
    pub reliefs: u64,
    pub over_skipped: u64,
    /// The body's position and rotation, its farthest point from there (m).
    at: (DVec3, DQuat, f64),
    /// How long it waited for its thread, how long it took (ms).
    times: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct KeptPose {
    pos: DVec3,
    rot: DQuat,
    sig: u64,
}

/// Diagnostic stats for the last [`VoxelContacts::place_all`] call.
#[derive(Debug, Clone, Copy, Default)]
pub struct VoxelContactStats {
    pub bodies: u64,
    pub points: u64,
    pub contacts: u64,
    pub proxies: u64,
    pub reused: u64,
    pub lookups: u64,
    pub rays: u64,
    /// The generated relief read where a column is not loaded ([`StaticCursor::reliefs`]).
    pub reliefs: u64,
    pub over_skipped: u64,
    /// How long the last body to begin waited for a thread, and the longest one took on its own (ms): the first grows when others hold the threads, the second when the ground has to be
    /// worked out, its column not there yet.
    pub waited_ms: f64,
    pub longest_ms: f64,
}

/// Last-step contact record for impact detection & `hold_off`.
#[derive(Debug, Clone)]
pub struct LastBodyContacts {
    pub tick: u64,
    pub samples: Vec<ContactSample>,
}

/// Manages voxel-read static contacts and pooled Rapier proxy colliders for all rigid bodies.
pub struct VoxelContacts {
    pub carrier: Option<RigidBodyHandle>,
    pub points_cache: FxHashMap<RigidBodyHandle, BodyPoints>,
    pools: FxHashMap<RigidBodyHandle, Vec<ColliderHandle>>,
    pub enabled_count: FxHashMap<RigidBodyHandle, usize>,
    /// The friction of each palette entry's proxies ([`crate::PhysicsEngine::set_frictions`]): the oracle's 0.65 until set.
    pub friction: [f32; 256],
    /// Maps each proxy `ColliderHandle` -> its owning dynamic `RigidBodyHandle`.
    pub proxy_owners: FxHashMap<ColliderHandle, RigidBodyHandle>,
    /// Maps each proxy `ColliderHandle` -> the static `ObjectId` it represents (if any).
    pub proxy_targets: FxHashMap<ColliderHandle, ObjectId>,
    held: FxHashMap<RigidBodyHandle, FxHashSet<usize>>,
    born: FxHashMap<RigidBodyHandle, FxHashSet<ObjectId>>,
    kept: FxHashMap<RigidBodyHandle, KeptPose>,
    pub last: FxHashMap<RigidBodyHandle, LastBodyContacts>,
    pub breaks: Vec<BrittleBreakEvent>,
    pub stats: VoxelContactStats,
    /// An actor's slow parts alone: their proxies stay as they are while they hardly move, new ones added. Any change of a proxy (its pose
    /// written, even the same one; enabled; disabled) starts the time at rest of the body on it again, and Rapier 0.36 puts bodies to sleep
    /// by whole islands: rewritten at each step, a limp actor never slept (`false`: the oracle's contacts).
    pub keep_proxies: bool,
    /// Where an actor's part was when it began to keep its proxies.
    lingering: FxHashMap<RigidBodyHandle, KeptPose>,
}

/// A slow actor's part keeps the proxies it has until it has moved `LINGER_DIST` (its farthest point, m) from where it began to, as long as
/// it is under `LINGER_SPEED` (m/s) and has no more than `LINGER_MOST`.
const LINGER_DIST: f64 = 0.005;
const LINGER_SPEED: f64 = 0.2;
const LINGER_MOST: usize = 32;
/// A contact has its proxy already when one is this near it: along its normal, along its surface (a proxy is 6 cm wide, m), and their
/// normals this close (the cosine of their angle: 1.8 degrees).
const LINGER_OFF: f32 = 0.001;
const LINGER_ALONG: f32 = 0.01;
const LINGER_TURN: f32 = 0.9995;

/// Whether the proxy at `has` is the one a contact wants at `wants`.
fn same_proxy(has: &Pose, wants: &Pose) -> bool {
    let n = has.rotation * Vector::Y;
    let d = wants.translation - has.translation;
    let off = d.dot(n);
    off.abs() <= LINGER_OFF && (d - n * off).length() <= LINGER_ALONG && n.dot(wants.rotation * Vector::Y) >= LINGER_TURN
}

impl Default for VoxelContacts {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelContacts {
    pub fn new() -> Self {
        Self {
            carrier: None,
            points_cache: FxHashMap::default(),
            pools: FxHashMap::default(),
            enabled_count: FxHashMap::default(),
            friction: [tp_voxel::ORACLE_FRICTION as f32; 256],
            proxy_owners: FxHashMap::default(),
            proxy_targets: FxHashMap::default(),
            held: FxHashMap::default(),
            born: FxHashMap::default(),
            kept: FxHashMap::default(),
            last: FxHashMap::default(),
            breaks: Vec::new(),
            stats: VoxelContactStats::default(),
            keep_proxies: true,
            lingering: FxHashMap::default(),
        }
    }

    /// Ensure cached [`BodyPoints`] exists for `body` with matching `signature`.
    pub fn ensure_points(
        &mut self,
        body: RigidBodyHandle,
        signature: u64,
        members: &[(&[Shape], DVec3, DQuat, [i32; 3], bool)],
        is_actor: bool,
        is_piece: bool,
        bounded: bool,
    ) {
        if self.points_cache.get(&body).is_some_and(|p| p.signature == signature) {
            return;
        }
        let pts = BodyPoints::build(signature, members, is_actor, is_piece, bounded);
        self.points_cache.insert(body, pts);
    }

    /// `body` touches by these points from now on, whatever its boxes, its contacts looked for again.
    pub fn set_points(&mut self, body: RigidBodyHandle, points: BodyPoints) {
        self.points_cache.insert(body, points);
        self.kept.remove(&body);
    }

    /// What `body` touched let go of: held still a while, it touches nothing until it moves again.
    pub(crate) fn let_go(&mut self, body: RigidBodyHandle, colliders: &mut ColliderSet) {
        for h in self.pools.get(&body).into_iter().flatten() {
            if let Some(c) = colliders.get_mut(*h).filter(|c| c.is_enabled()) {
                c.set_enabled(false);
            }
        }
        self.enabled_count.remove(&body);
        self.held.remove(&body);
        self.kept.remove(&body);
        self.last.remove(&body);
        self.lingering.remove(&body);
    }

    pub fn has_pool(&self, body: RigidBodyHandle) -> bool {
        self.pools.contains_key(&body)
    }

    /// Compute contacts across all awake rigid bodies in parallel (`rayon` on native) and update
    /// Rapier proxy colliders on the shared fixed carrier body.
    pub fn place_all(
        &mut self,
        dt: f64,
        tick: u64,
        statics: &StaticMatter,
        palette: &Palette,
        origin: &FloatingOrigin,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        tasks: &[ContactBodyTask],
        all_live_bodies: &FxHashSet<RigidBodyHandle>,
    ) {
        self.stats = VoxelContactStats::default();
        self.breaks.clear();

        let carrier = *self
            .carrier
            .get_or_insert_with(|| bodies.insert(RigidBodyBuilder::fixed().build()));
        // (the floating origin shifted, and every body with it, this one too: back at the origin, its proxies where they were)
        let shift = bodies[carrier].translation();
        if shift != Vector::ZERO {
            bodies[carrier].set_translation(Vector::ZERO, false);
            for &h in self.pools.values().flatten() {
                let Some(col) = colliders.get_mut(h) else { continue };
                if let Some(p) = col.position_wrt_parent().copied() {
                    col.set_position_wrt_parent(Pose::from_parts(p.translation + shift, p.rotation));
                }
            }
        }

        // Immutable references for parallel evaluation.
        let points_cache = &self.points_cache;
        let held_map = &self.held;
        let born_map = &self.born;
        let kept_map = &self.kept;
        let pools_map = &self.pools;
        let keep_proxies = self.keep_proxies;

        let asked = web_time::Instant::now();
        let eval = |task: &ContactBodyTask| -> Option<ContactBodyResult> {
            let begun = web_time::Instant::now();
            let shape = points_cache.get(&task.body)?;
            if shape.local.is_empty() {
                return None;
            }
            let mut res = eval_body_contacts(
                task,
                shape,
                dt,
                statics,
                palette,
                held_map.get(&task.body),
                born_map.get(&task.body),
                kept_map.get(&task.body),
                pools_map.contains_key(&task.body),
                keep_proxies && shape.actor,
            );
            res.times = [begun - asked, begun.elapsed()].map(|t| t.as_secs_f64() * 1000.0);
            Some(res)
        };

        let results: Vec<Option<ContactBodyResult>> = crate::par_map_slice(tasks, eval);

        // Apply proxy collider poses sequentially into Rapier.
        for res in results.into_iter().flatten() {
            self.stats.lookups += res.lookups;
            self.stats.waited_ms = self.stats.waited_ms.max(res.times[0]);
            self.stats.longest_ms = self.stats.longest_ms.max(res.times[1]);
            self.stats.rays += res.rays;
            self.stats.reliefs += res.reliefs;
            self.stats.over_skipped += res.over_skipped;
            self.stats.points += res.points_checked;

            if res.reused {
                self.stats.reused += 1;
                if let Some(l) = self.last.get_mut(&res.body) {
                    l.tick = tick;
                }
                continue;
            }
            self.stats.bodies += 1;

            if let Some(sig) = res.sig {
                if let Some(task) = tasks.iter().find(|t| t.body == res.body) {
                    self.kept.insert(
                        res.body,
                        KeptPose {
                            pos: task.world_pos,
                            rot: task.rotation,
                            sig,
                        },
                    );
                }
            } else {
                self.kept.remove(&res.body);
            }

            self.breaks.extend(res.breaks);

            let count = res.proxies.len();
            self.stats.contacts += count as u64;
            if !res.samples.is_empty() {
                self.last.insert(
                    res.body,
                    LastBodyContacts {
                        tick,
                        samples: res.samples,
                    },
                );
            } else {
                self.last.remove(&res.body);
            }

            let pool = self.pools.entry(res.body).or_default();
            let prev_on = self.enabled_count.get(&res.body).copied().unwrap_or(0);

            let poses: Vec<Pose> = res
                .proxies
                .iter()
                .map(|&(surf_world, normal, _, _)| {
                    let center_world = surf_world - normal * (PROXY_THICK as f64);
                    Pose::from_parts(origin.world_to_rapier(center_world), quat_from_normal(normal))
                })
                .collect();
            let actor = self.keep_proxies && self.points_cache.get(&res.body).is_some_and(|p| p.actor);
            let (pos, rot, far) = res.at;
            let mut lingers = actor
                && self.lingering.get(&res.body).is_some_and(|k| {
                    let turned = 2.0 * k.rot.dot(rot).abs().min(1.0).acos();
                    Some(k.sig) == res.sig && (pos - k.pos).length() + turned * far < LINGER_DIST
                });
            // (each contact's proxy: one there already, or its slot in the pool)
            let mut on = if lingers { prev_on.min(pool.len()) } else { 0 };
            let was = on;
            let mut slots: Vec<(usize, bool)> = Vec::with_capacity(count);
            for want in &poses {
                let there = (0..was).find(|&k| colliders.get(pool[k]).and_then(|c| c.position_wrt_parent()).is_some_and(|has| same_proxy(has, want)));
                slots.push(there.map_or((on, false), |k| (k, true)));
                on += usize::from(there.is_none());
            }
            if lingers && on > LINGER_MOST {
                lingers = false;
                slots = (0..count).map(|k| (k, false)).collect();
                on = count;
            }
            if actor && !lingers {
                match res.sig {
                    Some(sig) => self.lingering.insert(res.body, KeptPose { pos, rot, sig }),
                    None => self.lingering.remove(&res.body),
                };
            }
            for (target, &(idx, stays)) in slots.iter().enumerate() {
                let (pose, target_obj) = (poses[target], res.proxies[target].2);
                // (the friction of the matter it stands for: grass grips, snow slides)
                let friction = self.friction[res.proxies[target].3 as usize];
                let handle = if stays {
                    let h = pool[idx];
                    if let Some(col) = colliders.get_mut(h).filter(|c| c.friction() != friction) {
                        col.set_friction(friction);
                    }
                    h
                } else if idx < pool.len() {
                    let h = pool[idx];
                    if let Some(col) = colliders.get_mut(h) {
                        if idx >= prev_on && !col.is_enabled() {
                            col.set_enabled(true);
                        }
                        col.set_position_wrt_parent(pose);
                        if col.friction() != friction {
                            col.set_friction(friction);
                        }
                    }
                    h
                } else {
                    let col = ColliderBuilder::cuboid(PROXY_HALF, PROXY_THICK, PROXY_HALF)
                        .position(pose)
                        .friction(friction)
                        .restitution(0.0)
                        .active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS)
                        .build();
                    let h = colliders.insert_with_parent(col, carrier, bodies);
                    pool.push(h);
                    self.proxy_owners.insert(h, res.body);
                    h
                };
                if let Some(oid) = target_obj {
                    self.proxy_targets.insert(handle, oid);
                } else {
                    self.proxy_targets.remove(&handle);
                }
            }

            if prev_on > on {
                for &h in &pool[on..prev_on.min(pool.len())] {
                    if let Some(col) = colliders.get_mut(h) {
                        col.set_enabled(false);
                    }
                }
            }
            self.enabled_count.insert(res.body, on);
            self.held.insert(res.body, res.held_indices);

            // Manage born-in-object grace set.
            if let Some(task) = tasks.iter().find(|t| t.body == res.body) {
                if task.first_placement && !res.inside_objects.is_empty() {
                    self.born.insert(res.body, res.inside_objects);
                } else if let Some(born_set) = self.born.get_mut(&res.body) {
                    born_set.retain(|oid| res.inside_objects.contains(oid));
                    if born_set.is_empty() {
                        self.born.remove(&res.body);
                    }
                }
            }
        }

        // Remove proxies belonging to despawned/removed bodies.
        let dead: Vec<RigidBodyHandle> = self
            .pools
            .keys()
            .copied()
            .filter(|b| !all_live_bodies.contains(b))
            .collect();
        let mut dummy_soft = SoftBodySet::new();
        for b in dead {
            if let Some(pool) = self.pools.remove(&b) {
                for h in pool {
                    colliders.remove(h, &mut Default::default(), bodies, &mut dummy_soft, false);
                    self.proxy_owners.remove(&h);
                    self.proxy_targets.remove(&h);
                }
            }
            self.points_cache.remove(&b);
            self.enabled_count.remove(&b);
            self.held.remove(&b);
            self.born.remove(&b);
            self.kept.remove(&b);
            self.last.remove(&b);
            self.lingering.remove(&b);
        }

        self.stats.proxies = self.pools.values().map(|p| p.len() as u64).sum();
    }

    /// Find the contact sample of `body` on `tick` whose static normal best aligns with velocity
    /// change `dv` (for brittle/fracture impacts when Rapier keeps no solver contact).
    pub fn impact_of(&self, body: RigidBodyHandle, tick: u64, dv: DVec3) -> Option<(DVec3, DVec3)> {
        let last = self.last.get(&body)?;
        if last.tick != tick || last.samples.is_empty() {
            return None;
        }
        let m = dv.length().max(1e-9);
        let mut best: Option<(f64, DVec3, DVec3)> = None;
        for s in &last.samples {
            let score = s.normal.dot(dv) / m;
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, s.point, s.normal));
            }
        }
        best.and_then(|(score, pt, n)| (score >= 0.5).then_some((pt, n)))
    }
}

/// Work (Joules) required to break through splintering static wood along unit direction `u`.
fn break_work(cur: &mut StaticCursor<'_>, p: DVec3, u: DVec3, work_per_cm2: f64, palette: &Palette) -> f64 {
    if work_per_cm2 <= 0.0 {
        return 0.0;
    }
    let mut t = 0i32;
    let mut inside = false;
    for k in 0..150 {
        let q = p + u * ((k as f64) * 0.01);
        let m = cur.at(q.x, q.y, q.z);
        if m > 0 && palette.material(m).is_some_and(|mat| mat.splinter.is_some()) {
            t += 1;
            inside = true;
        } else if inside {
            break;
        }
    }
    work_per_cm2 * (t as f64) * (t as f64)
}

#[allow(clippy::too_many_arguments)]
fn eval_body_contacts(
    task: &ContactBodyTask,
    shape: &BodyPoints,
    dt: f64,
    statics: &StaticMatter,
    palette: &Palette,
    was_held: Option<&FxHashSet<usize>>,
    born_set: Option<&FxHashSet<ObjectId>>,
    kept: Option<&KeptPose>,
    has_pool: bool,
    lingers: bool,
) -> ContactBodyResult {
    let mut cur = statics.cursor();
    cur.over_missing = task.over_missing;
    let n = shape.local.len();
    let ranges = &shape.box_starts;
    let nb = ranges.len().saturating_sub(1);
    let mut world = vec![DVec3::ZERO; n];

    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for j in 0..nb {
        let i0 = ranges[j];
        let i1 = ranges[j + 1].min(i0 + 8);
        for i in i0..i1 {
            let wp = task.world_pos + task.rotation * shape.local[i];
            world[i] = wp;
            lo = lo.min(wp);
            hi = hi.max(wp);
        }
    }

    let half_diag = 0.5 * (hi - lo).length();
    let far = (0.5 * (lo + hi) - task.world_pos).length() + half_diag;
    let speed = task.linvel.length() + task.angvel.length() * half_diag;
    let reach = speed * dt + MARGIN + 0.02;
    lo -= DVec3::splat(reach);
    hi += DVec3::splat(reach);

    cur.prepare(
        lo,
        hi,
        !task.skip_terrain,
        |oid| {
            born_set.is_some_and(|b| b.contains(&oid)) || task.ignored.contains(&oid)
        },
        true,
    );

    // Resting proxy reuse check when moving slowly and static matter is unchanged.
    let sig = if speed < if lingers { LINGER_SPEED } else { SLOW_SPEED } {
        Some(cur.signature(lo, hi))
    } else {
        None
    };
    if let (Some(s), Some(k)) = (sig, kept) {
        if k.sig == s && has_pool {
            let dot = k.rot.dot(task.rotation).abs().min(1.0);
            let moved = (task.world_pos - k.pos).length() + 2.0 * dot.acos() * far;
            if moved < KEEP_DIST && speed < SLOW_SPEED {
                return ContactBodyResult {
                    body: task.body,
                    reused: true,
                    sig: Some(s),
                    proxies: Vec::new(),
                    samples: Vec::new(),
                    held_indices: FxHashSet::default(),
                    inside_objects: FxHashSet::default(),
                    breaks: Vec::new(),
                    points_checked: 0,
                    lookups: cur.lookups,
                    rays: cur.rays,
                    reliefs: cur.reliefs,
                    over_skipped: 0,
                    at: (task.world_pos, task.rotation, far),
                    times: [0.0; 2],
                };
            }
        }
    }

    let mut proxies: Vec<(DVec3, DVec3, Option<ObjectId>, u8)> = Vec::new();
    let mut samples: Vec<ContactSample> = Vec::new();
    let mut held_now: FxHashSet<usize> = FxHashSet::default();
    let mut inside_objects: FxHashSet<ObjectId> = FxHashSet::default();
    let mut breaks: Vec<BrittleBreakEvent> = Vec::new();
    let mut plane: Vec<(DVec3, DVec3)> = Vec::new();
    let mut over_skipped = 0u64;
    let mut points_checked = 0u64;
    // (its points under the ground past what is pushed out of it: used where nothing else holds it)
    let mut sunk: Vec<(usize, DVec3, StaticContact)> = Vec::new();

    let touches = !cur.is_empty()
        && cur.select(lo - DVec3::splat(MARGIN), hi + DVec3::splat(MARGIN));
    cur.wide();

    if touches {
        let spin = task.angvel.length();
        let big = nb > BIG_BOXES && shape.bounded;
        let mut near_box = vec![false; nb];
        let cover_sq = if shape.dense { COVERED_SQ } else { shape.cover_sq };
        let terrain_origin_y = statics.terrain.as_ref().map_or(0.0, |t| t.origin.y);

        // Row 1 of rotation matrix for fast Y-only height rejection before full transform.
        let r_col_y = task.rotation.conjugate() * DVec3::Y;

        let max_c = if !shape.dense && shape.local.len() <= PIECE_POINTS {
            32
        } else {
            MAX_CONTACTS
        };
        let passes = if big { 2 } else { 1 };
        'passes: for pass in 0..passes {
            for jj in 0..nb {
                if proxies.len() >= max_c {
                    break 'passes;
                }
                let j = if big { shape.order[jj] } else { jj };
                let i0 = ranges[j];
                let i1 = ranges[j + 1];
                if pass == 1 && (i1 - i0 <= 8 || !near_box[j]) {
                    continue;
                }

                let mut blo = DVec3::splat(f64::INFINITY);
                let mut bhi = DVec3::splat(f64::NEG_INFINITY);
                for i in i0..i1.min(i0 + 8) {
                    blo = blo.min(world[i]);
                    bhi = bhi.max(world[i]);
                }
                let bcenter = 0.5 * (blo + bhi) - task.world_com;
                let bvel = task.linvel + task.angvel.cross(bcenter);
                let around = (bvel.length() + spin * 0.5 * (bhi - blo).length()) * dt
                    + 2.0 * MARGIN
                    + 0.02;
                let qlo = blo - DVec3::splat(around);
                let qhi = bhi + DVec3::splat(around);
                if !cur.select(qlo, qhi) {
                    continue;
                }
                if big {
                    near_box[j] = true;
                }

                let top_cell = cur.terrain_top(qlo, qhi);
                let fast_limit = top_cell.and_then(|top| {
                    if born_set.is_none_or(|b| b.is_empty()) {
                        Some(top + (around * 100.0).ceil() as i32 + 3)
                    } else {
                        None
                    }
                });

                if (!big || pass == 1) && fast_limit.is_none() {
                    for i in (i0 + 8)..i1 {
                        world[i] = task.world_pos + task.rotation * shape.local[i];
                    }
                }

                let start_i = if big && pass == 1 { i0 + 8 } else { i0 };
                let end_i = if big && pass == 0 { i1.min(i0 + 8) } else { i1 };

                for i in start_i..end_i {
                    if proxies.len() >= max_c {
                        break 'passes;
                    }
                    if let Some(lim) = fast_limit {
                        let py_est = task.world_pos.y + r_col_y.dot(shape.local[i]);
                        if ((py_est - terrain_origin_y) * 100.0).floor() as i32 > lim {
                            over_skipped += 1;
                            continue;
                        }
                        if i >= i0 + 8 {
                            world[i] = task.world_pos + task.rotation * shape.local[i];
                        }
                    }

                    let wp = world[i];
                    let r_vec = wp - task.world_com;
                    let u_vel = task.linvel + task.angvel.cross(r_vec);
                    let along = u_vel.length() * dt;
                    if let Some(top) = top_cell {
                        if ((wp.y - terrain_origin_y) * 100.0).floor() as i32
                            > top + ((along + 2.0 * MARGIN) * 100.0).ceil() as i32 + 2
                        {
                            over_skipped += 1;
                            continue;
                        }
                    }

                    points_checked += 1;
                    let out_w = task.rotation * shape.out_dir[i];
                    let hint = if u_vel.length_squared() > 1e-8 {
                        Some(-u_vel)
                    } else {
                        None
                    };
                    let along_cap = if task.skip_terrain && along > 0.35 {
                        // Fast aircraft chassis (> 21 m/s) flying through forest trunks:
                        // extend swept ray reach so thin trunks/walls cannot be tunneled in one step.
                        along.min(1.2)
                    } else {
                        along.min(0.12)
                    };
                    let deep_limit = DEEP.max(1.5 * along_cap);

                    let (depth, normal, object, is_column, matter) =
                        if let Some(c) = cur.contact(wp, hint, deep_limit) {
                            if let Some(oid) = c.object {
                                if !c.is_column {
                                    if task.first_placement && c.depth > 0.02 {
                                        inside_objects.insert(oid);
                                        continue;
                                    }
                                    inside_objects.insert(oid);
                                }
                            }
                            if !(task.skip_terrain && along > 0.35) && c.depth > deep_limit {
                                if c.is_column && sunk.len() < SUNK_MOST && c.normal.dot(out_w) <= -0.3 {
                                    sunk.push((i, wp, c));
                                }
                                continue;
                            }
                            (c.depth.min(deep_limit), c.normal, c.object, c.is_column, c.matter)
                        } else {
                            let moving = along > 1e-5;
                            let dir = if moving {
                                u_vel * (dt / along)
                            } else {
                                DVec3::NEG_Y
                            };
                            let kept_pt = was_held.is_some_and(|w| w.contains(&i));
                            let fast_chassis = task.skip_terrain && along > 0.35;
                            if !kept_pt && !fast_chassis && dir.dot(out_w) <= 0.05 {
                                continue;
                            }
                            if fast_chassis && dir.dot(out_w) < -0.25 {
                                continue;
                            }
                            let ray_len = (if moving { along_cap } else { 0.0 })
                                + if kept_pt { 2.0 * MARGIN } else { MARGIN };
                            let Some(hit) = cur.ray(wp, dir, ray_len, true) else {
                                continue;
                            };
                            let cos = -hit.normal.dot(dir);
                            if cos <= 0.05 {
                                continue;
                            }
                            (-hit.t * cos, hit.normal, hit.object, hit.is_column, hit.matter)
                        };

                    // Surface must face the point's outward direction.
                    if normal.dot(out_w) > -0.3 {
                        continue;
                    }

                    // Brittle / splintering static matter breakthrough check (Phase 31.5 + Session 71).
                    if let Some(oid) = object {
                        if !is_column && task.mass > 0.0 {
                            if let Some(mat) = palette.material(matter) {
                                let is_brittle = mat.brittle.unwrap_or(false);
                                if is_brittle || mat.splinter.is_some() {
                                    let into = u_vel.length();
                                    let ke = 0.5 * task.mass * into * into;
                                    let min_speed = if is_brittle {
                                        mat.break_speed.unwrap_or(3.0)
                                    } else {
                                        mat.splinter.unwrap_or(f64::INFINITY)
                                    };
                                    let min_energy = if is_brittle {
                                        BRITTLE_ENERGY
                                    } else {
                                        SPLINTER_ENERGY
                                    };
                                    let mut need = 0.0;
                                    let already_breaking = !is_brittle
                                        && into > 0.5
                                        && task.breaking_objects.contains(&oid);
                                    let can_break = already_breaking
                                        || (into > min_speed && ke >= min_energy && {
                                            if is_brittle {
                                                true
                                            } else {
                                                need = break_work(
                                                    &mut cur,
                                                    wp,
                                                    u_vel / into,
                                                    mat.splinter_work.unwrap_or(0.0),
                                                    palette,
                                                );
                                                need <= ke
                                            }
                                        });
                                    if can_break {
                                        let back = if into > 1e-9 { -u_vel / into } else { normal };
                                        if let Some(ev) = breaks.iter_mut().find(|e| e.target == oid) {
                                            if into > ev.speed {
                                                ev.point = wp;
                                                ev.normal = back;
                                                ev.speed = into;
                                                ev.brittle = is_brittle;
                                            }
                                            if !is_brittle {
                                                ev.work = ev.work.max(need);
                                            }
                                        } else {
                                            breaks.push(BrittleBreakEvent {
                                                body: task.body,
                                                by: task.primary_object,
                                                target: oid,
                                                point: wp,
                                                normal: back,
                                                speed: into,
                                                brittle: is_brittle,
                                                work: if is_brittle { 0.0 } else { need },
                                            });
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    samples.push(ContactSample {
                        point: wp,
                        normal,
                        depth,
                        object,
                    });
                    held_now.insert(i);

                    let surf = wp + normal * depth;
                    if cover_sq > 0.0 {
                        let covered = plane.iter().any(|&(p0, n0)| {
                            let d = surf - p0;
                            d.length_squared() < cover_sq
                                && normal.dot(n0) > 0.98
                                && d.dot(normal).abs() < 0.004
                        });
                        if covered {
                            continue;
                        }
                        plane.push((surf, normal));
                    }
                    proxies.push((surf, normal, object, matter));
                    if proxies.len() >= max_c {
                        break 'passes;
                    }
                }
            }
        }
    }

    // (a body at rest half in the ground, let go by what held it: none of its points near the surface, it fell through the world. It is pushed out by those under it)
    if proxies.is_empty() {
        for (i, wp, c) in sunk {
            samples.push(ContactSample { point: wp, normal: c.normal, depth: DEEP, object: c.object });
            held_now.insert(i);
            proxies.push((wp + c.normal * DEEP, c.normal, c.object, c.matter));
        }
    }

    ContactBodyResult {
        body: task.body,
        reused: false,
        sig,
        proxies,
        samples,
        held_indices: held_now,
        inside_objects,
        breaks,
        points_checked,
        lookups: cur.lookups,
        rays: cur.rays,
        reliefs: cur.reliefs,
        over_skipped,
        at: (task.world_pos, task.rotation, far),
        times: [0.0; 2],
    }
}

/// Quaternion rotating `+Y` onto unit vector `n`.
#[inline]
pub fn quat_from_normal(n: DVec3) -> Rotation {
    let nf = Vec3::new(n.x as f32, n.y as f32, n.z as f32);
    if nf.y < -0.999999 {
        return Rotation::from_xyzw(1.0, 0.0, 0.0, 0.0);
    }
    let qx = nf.z;
    let qy = 0.0;
    let qz = -nf.x;
    let qw = 1.0 + nf.y;
    let l = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    if l > 1e-7 {
        Rotation::from_xyzw(qx / l, qy / l, qz / l, qw / l)
    } else {
        Rotation::IDENTITY
    }
}
