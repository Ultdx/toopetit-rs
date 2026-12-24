//! In-process `rapier3d 0.36` simulation engine with 64 m floating origin, custom voxel-contact
//! filtering hooks, soft CCD, velocity taming, half-turn joint guard, rest watchdog, and grabs.

use glam::{DQuat, DVec3, Vec3};
use rapier3d::prelude::{
    ActiveHooks, CCDSolver, ColliderBuilder, ColliderHandle, ColliderSet, DefaultBroadPhase,
    ImpulseJointHandle, ImpulseJointSet, IntegrationParameters, IslandManager, JointAxis, LockedAxes,
    MassProperties, MultibodyJointSet, NarrowPhase, PairFilterContext, PhysicsHooks,
    PhysicsPipeline, Pose, QueryFilter, RigidBodyBuilder, RigidBodyHandle, RigidBodySet,
    Rotation, SoftBodySet, SolverFlags, Vector,
};
use rustc_hash::{FxHashMap, FxHashSet};
use tp_voxel::{Palette, Shape};
use web_time::Instant;

use crate::floating_origin::FloatingOrigin;
use crate::held_off::{HeldBody, HoldOptions, HoldStats, hold_off};
use crate::joint_drive::{DriveStats, DrivenJoint, JointEdge, UprightPull, drive_joints};
use crate::static_matter::{ObjectId, StaticMatter};
use crate::voxel_contacts::{BrittleBreakEvent, ContactBodyTask, VoxelContactStats, VoxelContacts, airy_box};
use crate::walker::Character;

/// Soft CCD threshold per step for normal dynamic bodies (metres/step).
pub const CCD_STEP: f64 = 0.015;
/// Soft CCD threshold per step for vehicle chassis (metres/step).
pub const CCD_CHASSIS: f64 = 0.30;
/// Rest watchdog position drift threshold (metres).
pub const CALM_DRIFT: f64 = 0.01;
/// Rest watchdog orientation drift threshold (`1 - |q·q0|`, ~2.8°).
pub const CALM_TURN: f64 = 3e-4;
/// The steps a body put to sleep is held where it was while Rapier still moves it.
const DOZE_STEPS: u8 = 8;
/// Rest watchdog calm window before putting a body to sleep (seconds).
pub const CALM_TIME: f64 = 1.5;
/// Rubble at rest (the world's `damp_rubble`): within these of where its rest began (`REST_DRIFT` m, `REST_TURN` as `1 - |q·q0|`, phase
/// 33.4: pieces pressed against each other trembled at 5 to 40 cm/s where they lay and never slept).
pub const REST_DRIFT: f64 = 0.03;
pub const REST_TURN: f64 = 1e-3;
/// Ball joint half-turn guard opening margin (degrees from 180°).
pub const HALF_MARGIN_DEG: f64 = 3.0;
/// Ball joint half-turn guard closing slack (degrees beyond limits).
pub const HALF_SLACK_DEG: f64 = 5.0;
/// Default maximum linear speed (m/s) and angular speed (rad/s) before taming (`world.speedMost`, `spinMost`: no body of a world
/// comes near them; a game's controller pushing a limb in proportion to its speed does).
pub const DEFAULT_SPEED_MOST: f64 = 300.0;
pub const DEFAULT_SPIN_MOST: f64 = 1000.0;
/// The most an explosion's push spins a body: its rim at this many times the speed the push gives it (`world.knockSpin`).
pub const DEFAULT_KNOCK_SPIN: f64 = 3.0;
/// Steps over which velocity changes accumulate for impact fracture (`JOLT_STEPS`).
pub const JOLT_STEPS: usize = 6;
/// Rubble speed-kick cap per step (m/s, Phase 33.4).
pub const RUBBLE_KICK: f64 = 0.5;

/// Per-object collision filtering metadata consulted by [`VoxelPhysicsHooks`].
#[derive(Debug, Clone, Default)]
pub struct CollisionFilterMeta {
    pub object: Option<ObjectId>,
    pub is_column: bool,
    pub is_vehicle_chassis: bool,
    pub is_fragment: bool,
    pub born_tick: u64,
    pub parent_id: Option<ObjectId>,
    pub spawn_group: u64,
    pub broken_of: Option<u64>,
    pub felled: bool,
    pub streamed_wood: bool,
    pub actor_id: Option<u32>,
    pub actor_apart: bool,
    pub actor_parent: Option<ObjectId>,
    pub actor_glued: FxHashSet<ObjectId>,
    pub crush_other: Option<ObjectId>,
    pub run_over: Option<ObjectId>,
    pub left_of: Option<ObjectId>,
}

/// Custom Rapier contact-pair filter matching `physics-world.ts:hooks.filterContactPair`.
pub struct VoxelPhysicsHooks<'a> {
    pub tick: u64,
    pub proxy_owners: &'a FxHashMap<ColliderHandle, RigidBodyHandle>,
    pub collider_objects: &'a FxHashMap<ColliderHandle, ObjectId>,
    pub meta: &'a FxHashMap<ObjectId, CollisionFilterMeta>,
}

impl<'a> VoxelPhysicsHooks<'a> {
    #[inline]
    fn separating(&self, a: &CollisionFilterMeta, b: &CollisionFilterMeta) -> bool {
        if a.felled && b.streamed_wood {
            return true;
        }
        if let Some(bid) = b.object {
            if a.crush_other == Some(bid) || a.run_over == Some(bid) || a.left_of == Some(bid) {
                return true;
            }
            if a.is_fragment && self.tick.saturating_sub(a.born_tick) < 30 {
                if a.parent_id == Some(bid)
                    || (b.is_fragment && a.spawn_group != 0 && a.spawn_group == b.spawn_group)
                {
                    return true;
                }
            }
        }
        if let (Some(ba), Some(bb)) = (a.broken_of, b.broken_of) {
            if ba == bb {
                return true;
            }
        }
        false
    }
}

impl<'a> PhysicsHooks for VoxelPhysicsHooks<'a> {
    fn filter_contact_pair(&self, ctx: &PairFilterContext) -> Option<SolverFlags> {
        let pa = self.proxy_owners.get(&ctx.collider1).copied();
        let pb = self.proxy_owners.get(&ctx.collider2).copied();
        if pa.is_some() || pb.is_some() {
            let owner = pa.or(pb)?;
            let other_body = if pa.is_some() {
                ctx.rigid_body2
            } else {
                ctx.rigid_body1
            };
            return if other_body == Some(owner) {
                Some(SolverFlags::COMPUTE_RIGID_IMPULSES)
            } else {
                None
            };
        }

        let Some(&oa) = self.collider_objects.get(&ctx.collider1) else {
            return Some(SolverFlags::COMPUTE_RIGID_IMPULSES);
        };
        let Some(&ob) = self.collider_objects.get(&ctx.collider2) else {
            return Some(SolverFlags::COMPUTE_RIGID_IMPULSES);
        };
        if oa == ob {
            return None;
        }
        let (Some(ma), Some(mb)) = (self.meta.get(&oa), self.meta.get(&ob)) else {
            return Some(SolverFlags::COMPUTE_RIGID_IMPULSES);
        };

        // Articulated actor self-collision rules (parent, sisters, glued within 3 cm, or selfCollide=false).
        if let (Some(aa), Some(ab)) = (ma.actor_id, mb.actor_id) {
            if aa == ab
                && (ma.actor_apart
                    || ma.actor_parent == Some(ob)
                    || mb.actor_parent == Some(oa)
                    || (ma.actor_parent.is_some() && ma.actor_parent == mb.actor_parent)
                    || ma.actor_glued.contains(&ob)
                    || mb.actor_glued.contains(&oa))
            {
                return None;
            }
        }

        // Vehicle chassis never collides with terrain columns in Rapier (hull read directly in voxels).
        if (ma.is_column && mb.is_vehicle_chassis) || (mb.is_column && ma.is_vehicle_chassis) {
            return None;
        }

        if self.separating(ma, mb) || self.separating(mb, ma) {
            return None;
        }
        Some(SolverFlags::COMPUTE_RIGID_IMPULSES)
    }
}

/// Rest-watchdog anchor stored per dynamic rigid body.
#[derive(Debug, Clone, Copy)]
pub struct CalmAnchor {
    pub pos: DVec3,
    pub rot: DQuat,
    pub elapsed: f64,
    /// Its pose at the last step: what it really moved in a step.
    pub last_pos: DVec3,
    pub last_rot: DQuat,
}

/// Player velocity-target grab state.
#[derive(Debug, Clone)]
pub struct GrabState {
    pub object: ObjectId,
    pub body: RigidBodyHandle,
    /// Anchor in body-local metres.
    pub anchor_local: DVec3,
    /// Target world position (metres).
    pub target_world: DVec3,
    /// Maximum pull force (Newtons, default 900 N).
    pub max_force: f64,
}

/// Spherical joint half-turn guard state (`guardHalfTurns`, Session 104).
#[derive(Debug, Clone)]
pub struct HalfTurnJoint {
    pub handle: ImpulseJointHandle,
    pub body_a: RigidBodyHandle,
    pub body_b: RigidBodyHandle,
    /// Limits `[min_x, max_x, min_y, max_y, min_z, max_z]` in degrees.
    pub stops_deg: [f64; 6],
    pub open: bool,
}

/// A group of bodies held off the static matter at a step (`velocity/v1` with `contacts`, the oracle's `holds`): its bodies in the
/// command's order, each one's carrier in the group (its index, the joint's pivot in the carrier body's frame, its hinge in that frame),
/// each one's lowest point (m: its object's box), the options.
#[derive(Debug, Clone)]
pub struct HoldGroup {
    pub bodies: Vec<RigidBodyHandle>,
    pub up: Vec<Option<(usize, DVec3, Option<DVec3>)>>,
    pub lowest: Vec<f64>,
    pub options: HoldOptions,
}

/// Impact event detected after a Rapier step for brittle or fracturing dynamic bodies.
#[derive(Debug, Clone)]
pub struct BodyImpact {
    pub object: ObjectId,
    pub body: RigidBodyHandle,
    pub point: DVec3,
    pub normal: DVec3,
    pub delta_v: f64,
}

/// Per-step physics timing & counter summary.
#[derive(Debug, Clone, Copy, Default)]
pub struct PhysicsStepStats {
    pub contacts_ms: f64,
    pub rapier_ms: f64,
    pub total_ms: f64,
    pub dynamic_bodies: usize,
    pub awake_bodies: usize,
    pub colliders: usize,
    pub too_fast: u64,
    pub half_turns_opened: u64,
    pub origin_shifts: u64,
    pub contact_stats: VoxelContactStats,
    pub drive_stats: DriveStats,
    pub hold_stats: HoldStats,
}

/// The friction of palette entry `m`: its material's own, else its matter's, else by its matter's id ([`tp_voxel::default_friction`]).
pub fn friction_of(palette: &Palette, m: u8) -> f64 {
    let Some(mat) = palette.material(m) else { return tp_voxel::ORACLE_FRICTION };
    let matter = palette.material(mat.matter).unwrap_or(mat);
    mat.friction.or(matter.friction).unwrap_or_else(|| tp_voxel::default_friction(&matter.id))
}

/// What a body held still goes on with: its velocities, what it was free to do.
#[derive(Debug, Clone, Copy)]
struct Motion {
    linear: Vector,
    angular: Vector,
    axes: LockedAxes,
}

/// Core in-process `rapier3d` simulation wrapper with floating origin and voxel-contact solver.
pub struct PhysicsEngine {
    pub origin: FloatingOrigin,
    pub bodies: RigidBodySet,
    pub colliders: ColliderSet,
    pub impulse_joints: ImpulseJointSet,
    pub multibody_joints: MultibodyJointSet,
    pub soft_bodies: SoftBodySet,
    pub islands: IslandManager,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub ccd: CCDSolver,
    pub pipeline: PhysicsPipeline,
    pub params: IntegrationParameters,
    pub gravity: Vector,
    /// Fixed world anchor body for world-pinned joints.
    pub anchor_body: RigidBodyHandle,
    /// Maps each Rapier collider to its owning [`ObjectId`].
    pub collider_objects: FxHashMap<ColliderHandle, ObjectId>,
    /// Per-object collision filter metadata.
    pub filter_meta: FxHashMap<ObjectId, CollisionFilterMeta>,
    pub(crate) walker_bodies: crate::walker_contacts::WalkerBodies,
    /// Voxel-read static contacts & proxy pool.
    pub contacts: VoxelContacts,
    /// Active player/NPC walking characters.
    pub characters: Vec<Character>,
    /// Active velocity-target grabs keyed by player ID (`""` for local player).
    pub grabs: FxHashMap<String, GrabState>,
    /// Rest watchdog anchors per dynamic body.
    calm_anchors: FxHashMap<RigidBodyHandle, CalmAnchor>,
    /// The bodies the rest watchdog put to sleep that Rapier may still move: where they were, the steps it took so far ([`Self::hold_dozing`]).
    dozing: FxHashMap<RigidBodyHandle, (DVec3, Rotation, u8)>,
    /// The bodies put back asleep where they were saved, held for the next step ([`Self::lay_asleep`]), each with the axes it is locked along.
    laid: FxHashMap<RigidBodyHandle, LockedAxes>,
    /// The bodies held still where they are ([`Self::hold_still`]), each with the motion it goes on with.
    still: FxHashMap<RigidBodyHandle, Motion>,
    /// Spherical joint half-turn guard records.
    pub half_turn_joints: Vec<HalfTurnJoint>,
    /// The groups of bodies whose velocities `velocity/v1` set with `contacts`, held off the static matter at this step (`holds`):
    /// after its contacts are placed, before Rapier's step.
    pub holds: Vec<HoldGroup>,
    /// Multi-step velocity delta history for `JOLT_STEPS` fracture detection.
    jolt_history: FxHashMap<RigidBodyHandle, (u64, [DVec3; JOLT_STEPS - 1])>,
    pub speed_most: f64,
    pub spin_most: f64,
    /// An explosion's push spins a body at most as a blow on its matter would: its rim at most `knock_spin` times the speed the push gives
    /// it (`world.knockSpin`, 3; infinite: unbounded, the oracle's `legacy` 'coupcoin').
    pub knock_spin: f64,
    pub stats: PhysicsStepStats,
}

impl Default for PhysicsEngine {
    fn default() -> Self {
        Self::new(DVec3::ZERO)
    }
}

impl PhysicsEngine {
    pub fn new(initial_focus: DVec3) -> Self {
        let mut params = IntegrationParameters::default();
        params.dt = 1.0 / 60.0;
        params.num_solver_iterations = 8;

        let mut bodies = RigidBodySet::new();
        let anchor_body = bodies.insert(RigidBodyBuilder::fixed().build());

        Self {
            origin: FloatingOrigin::new(initial_focus),
            bodies,
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            ccd: CCDSolver::new(),
            pipeline: PhysicsPipeline::new(),
            params,
            gravity: Vector::new(0.0, -9.81, 0.0),
            anchor_body,
            collider_objects: FxHashMap::default(),
            filter_meta: FxHashMap::default(),
            walker_bodies: Default::default(),
            contacts: VoxelContacts::new(),
            characters: Vec::new(),
            grabs: FxHashMap::default(),
            calm_anchors: FxHashMap::default(),
            dozing: FxHashMap::default(),
            laid: FxHashMap::default(),
            still: FxHashMap::default(),
            half_turn_joints: Vec::new(),
            holds: Vec::new(),
            jolt_history: FxHashMap::default(),
            speed_most: DEFAULT_SPEED_MOST,
            spin_most: DEFAULT_SPIN_MOST,
            knock_spin: DEFAULT_KNOCK_SPIN,
            stats: PhysicsStepStats::default(),
        }
    }

    /// Shift floating origin by integer 64 m steps if `focus` moved > 512 m from current origin.
    pub fn recenter_origin(&mut self, focus: DVec3) -> Option<DVec3> {
        let shifted = self
            .origin
            .recenter_if_needed(focus, &mut self.bodies, &mut self.colliders);
        if shifted.is_some() {
            self.stats.origin_shifts = self.origin.shifts;
        }
        shifted
    }

    /// Create a dynamic, kinematic, or fixed rigid body at world-space `f64` pose.
    pub fn insert_body(
        &mut self,
        kind: BodyKind,
        world_pos: DVec3,
        rotation: DQuat,
        linvel: DVec3,
        angvel: DVec3,
        linear_damping: f32,
        angular_damping: f32,
    ) -> RigidBodyHandle {
        let builder = match kind {
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
        };
        let rb = builder
            .pose(Pose::from_parts(
                self.origin.world_to_rapier(world_pos),
                Rotation::from_xyzw(
                    rotation.x as f32,
                    rotation.y as f32,
                    rotation.z as f32,
                    rotation.w as f32,
                ),
            ))
            .linvel(Vector::new(linvel.x as f32, linvel.y as f32, linvel.z as f32))
            .angvel(Vector::new(angvel.x as f32, angvel.y as f32, angvel.z as f32))
            .linear_damping(linear_damping)
            .angular_damping(angular_damping)
            .build();
        self.bodies.insert(rb)
    }

    /// Attach voxel-derived `Shape` cuboids (exact mass, CoM, inertia) to a rigid body.
    pub fn attach_voxel_shapes(
        &mut self,
        body: RigidBodyHandle,
        object: ObjectId,
        shapes: &[Shape],
        body_offset: DVec3,
        body_rot: DQuat,
        felled: bool,
        use_filter_hooks: bool,
    ) -> Vec<ColliderHandle> {
        self.attach_voxel_shapes_clipped(body, object, shapes, body_offset, body_rot, felled, use_filter_hooks, &[])
    }

    /// Attach voxel-derived `Shape` colliders, clipping any cuboid that straddles one of
    /// `cut_planes_m` (`(point_m, outward_normal)` in the object's local frame) into a flush
    /// convex polyhedron so angled slice faces never overhang into adjacent pieces.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_voxel_shapes_clipped(
        &mut self,
        body: RigidBodyHandle,
        object: ObjectId,
        shapes: &[Shape],
        body_offset: DVec3,
        body_rot: DQuat,
        felled: bool,
        use_filter_hooks: bool,
        cut_planes_m: &[(DVec3, DVec3)],
    ) -> Vec<ColliderHandle> {
        let mut handles = Vec::with_capacity(shapes.len());
        let hooks = if use_filter_hooks {
            ActiveHooks::FILTER_CONTACT_PAIRS
        } else {
            ActiveHooks::empty()
        };
        // (a felled tree lies on its trunk: the airy boxes of its crown hold nothing up, sensors as the oracle's; a bush, nothing but foliage,
        // would have nothing to lie on and fall through the ground: its boxes hold it)
        let felled = felled && shapes.iter().any(|s| !airy_box(s.mass, s.min, s.max));
        for s in shapes {
            let min_m = DVec3::new(s.min[0] as f64 * 0.01, s.min[1] as f64 * 0.01, s.min[2] as f64 * 0.01);
            let max_m = DVec3::new(s.max[0] as f64 * 0.01, s.max[1] as f64 * 0.01, s.max[2] as f64 * 0.01);
            let local_mid = (min_m + max_m) * 0.5;
            let half = DVec3::new(
                ((max_m.x - min_m.x) * 0.5).max(0.002),
                ((max_m.y - min_m.y) * 0.5).max(0.002),
                ((max_m.z - min_m.z) * 0.5).max(0.002),
            );
            let at = body_offset + body_rot * local_mid;
            let com_rel = s.com - local_mid;
            let mp = MassProperties::with_principal_inertia_frame(
                Vector::new(com_rel.x as f32, com_rel.y as f32, com_rel.z as f32),
                s.mass.max(1e-6) as f32,
                Vector::new(
                    s.inertia.x.max(1e-12) as f32,
                    s.inertia.y.max(1e-12) as f32,
                    s.inertia.z.max(1e-12) as f32,
                ),
                Rotation::IDENTITY,
            );
            let builder = if !cut_planes_m.is_empty() {
                clip_box_by_planes(min_m, max_m, local_mid, cut_planes_m)
                    .and_then(|pts| ColliderBuilder::convex_hull(&pts))
                    .unwrap_or_else(|| ColliderBuilder::cuboid(half.x as f32, half.y as f32, half.z as f32))
            } else {
                ColliderBuilder::cuboid(half.x as f32, half.y as f32, half.z as f32)
            };
            let mut cb = builder
                .position(Pose::from_parts(
                    Vector::new(at.x as f32, at.y as f32, at.z as f32),
                    Rotation::from_xyzw(
                        body_rot.x as f32,
                        body_rot.y as f32,
                        body_rot.z as f32,
                        body_rot.w as f32,
                    ),
                ))
                .mass_properties(mp)
                .friction(0.65)
                .restitution(0.0)
                .active_hooks(hooks);
            if self.walker_bodies.through(body) {
                let groups = rapier3d::prelude::InteractionGroups::all();
                cb = cb.collision_groups(groups.with_filter(groups.filter - crate::walker_contacts::WALKER));
            }
            if felled && airy_box(s.mass, s.min, s.max) {
                cb = cb.sensor(true);
            }
            let ch = self.colliders.insert_with_parent(cb.build(), body, &mut self.bodies);
            self.collider_objects.insert(ch, object);
            handles.push(ch);
        }
        handles
    }

    /// The boxes of `object` on a body made again from `shapes`, its mass with them: its motion kept (its velocity is its centre of mass's,
    /// which moved), its joints and what holds it too.
    pub fn replace_voxel_shapes(&mut self, body: RigidBodyHandle, object: ObjectId, shapes: &[Shape], felled: bool) {
        self.replace_voxel_shapes_clipped(body, object, shapes, felled, &[]);
    }

    /// [`Self::replace_voxel_shapes`] with optional local-frame cut planes (`(point_m, outward_normal)`).
    pub fn replace_voxel_shapes_clipped(
        &mut self,
        body: RigidBodyHandle,
        object: ObjectId,
        shapes: &[Shape],
        felled: bool,
        cut_planes_m: &[(DVec3, DVec3)],
    ) {
        let Some(rb) = self.bodies.get(body) else { return };
        let (was, v, w) = (rb.center_of_mass(), rb.linvel(), rb.angvel());
        let old: Vec<ColliderHandle> = rb.colliders().iter().copied().filter(|c| self.collider_objects.get(c) == Some(&object)).collect();
        for c in old {
            self.collider_objects.remove(&c);
            self.colliders.remove(c, &mut self.islands, &mut self.bodies, &mut self.soft_bodies, true);
        }
        self.attach_voxel_shapes_clipped(body, object, shapes, DVec3::ZERO, DQuat::IDENTITY, felled, true, cut_planes_m);
        if let Some(rb) = self.bodies.get_mut(body) {
            rb.recompute_mass_properties_from_colliders(&self.colliders);
            rb.set_linvel(v + w.cross(rb.center_of_mass() - was), true);
        }
    }

    /// True when any collider on `body` currently has an active Rapier contact pair (dynamic or static proxy).
    pub fn has_body_contact(&self, body: RigidBodyHandle) -> bool {
        let Some(rb) = self.bodies.get(body) else { return false };
        for &ch in rb.colliders() {
            for pair in self.narrow_phase.contact_pairs_with(ch) {
                if pair.has_any_active_contact() {
                    return true;
                }
            }
        }
        false
    }

    /// Remove a rigid body and all its attached colliders/joints cleanly.
    pub fn remove_body(&mut self, handle: RigidBodyHandle) {
        if let Some(rb) = self.bodies.get(handle) {
            for &ch in rb.colliders() {
                self.collider_objects.remove(&ch);
            }
        }
        self.calm_anchors.remove(&handle);
        self.dozing.remove(&handle);
        self.laid.remove(&handle);
        self.still.remove(&handle);
        self.jolt_history.remove(&handle);
        self.walker_bodies.remove(handle);
        self.bodies.remove(
            handle,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            true,
        );
    }

    /// Read world-space `f64` pose `(position, rotation, linvel, angvel, sleeping)` of a rigid body.
    #[inline]
    pub fn body_pose(&self, handle: RigidBodyHandle) -> Option<(DVec3, DQuat, DVec3, DVec3, bool)> {
        let rb = self.bodies.get(handle)?;
        let pos = self.origin.rapier_to_world(rb.translation());
        let r = rb.rotation();
        let rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);
        let lv = rb.linvel();
        let av = rb.angvel();
        Some((
            pos,
            rot,
            DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64),
            DVec3::new(av.x as f64, av.y as f64, av.z as f64),
            rb.is_sleeping(),
        ))
    }

    /// A moving body held where it is, its velocities kept for when it is let go ([`Self::let_go`]). It weighs on nothing and nothing moves it, what
    /// lies on it lies on it still: put to sleep instead, it is woken by whatever touches it, and falls. It touches nothing meanwhile.
    pub fn hold_still(&mut self, h: RigidBodyHandle) {
        if self.still.contains_key(&h) {
            return;
        }
        let Some(rb) = self.bodies.get_mut(h).filter(|rb| rb.is_dynamic()) else { return };
        // (laid asleep a step ago, and woken since: its own axes)
        let axes = self.laid.remove(&h).unwrap_or(rb.locked_axes());
        self.still.insert(h, Motion { linear: rb.linvel(), angular: rb.angvel(), axes });
        rb.set_locked_axes(LockedAxes::all(), false);
        rb.set_linvel(Vector::ZERO, false);
        rb.set_angvel(Vector::ZERO, false);
        self.contacts.let_go(h, &mut self.colliders);
        self.calm_anchors.remove(&h);
    }

    /// A body held still goes on, with the velocities it had.
    pub fn let_go(&mut self, h: RigidBodyHandle) {
        let (Some(m), Some(rb)) = (self.still.remove(&h), self.bodies.get_mut(h)) else { return };
        rb.set_locked_axes(m.axes, false);
        rb.set_linvel(m.linear, false);
        rb.set_angvel(m.angular, false);
        rb.wake_up(true);
    }

    /// The velocities (m/s, rad/s) a body held still goes on with; none for one that is not.
    pub fn held_motion(&self, h: RigidBodyHandle) -> Option<(DVec3, DVec3)> {
        let d = |v: Vector| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
        self.still.get(&h).map(|m| (d(m.linear), d(m.angular)))
    }

    /// `f` on a body held still, free for it alone: a push goes to the motion it will go on with.
    fn on_free(&mut self, h: RigidBodyHandle, f: impl FnOnce(&mut Self)) {
        self.let_go(h);
        f(self);
        self.hold_still(h);
    }

    /// A body put back asleep where it was saved. At the next step Rapier finds what it touches, wakes both and moves them by their weight, nothing under them
    /// yet: only the bodies awake before a step have their contacts with the static matter. It is held where it is for that step, then sleeps on
    /// ([`Self::rest_laid`]); put back where it was after it instead, it would be woken again by that at each step.
    pub fn lay_asleep(&mut self, h: RigidBodyHandle) {
        let Some(rb) = self.bodies.get_mut(h) else { return };
        rb.sleep();
        self.laid.entry(h).or_insert(rb.locked_axes());
        rb.set_locked_axes(LockedAxes::all(), false);
    }

    /// The bodies laid asleep that something has set moving since, free before the step.
    fn free_moved(&mut self) {
        let bodies = &mut self.bodies;
        self.laid.retain(|h, axes| {
            let Some(rb) = bodies.get_mut(*h) else { return false };
            if !rb.is_sleeping() {
                rb.set_locked_axes(*axes, false);
            }
            rb.is_sleeping()
        });
    }

    /// After the step: the bodies laid asleep free again, and asleep but for those that touch, by others or not, one that moves.
    fn rest_laid(&mut self) {
        if self.laid.is_empty() {
            return;
        }
        let laid = std::mem::take(&mut self.laid);
        let mut restless: FxHashSet<u32> = FxHashSet::default();
        for h in self.islands.active_bodies().filter(|h| !laid.contains_key(h)) {
            if self.bodies.get(h).is_some_and(|rb| rb.is_dynamic() && rb.is_enabled() && !rb.is_sleeping()) {
                restless.extend(self.islands.persistent_island_of(&self.bodies, h));
            }
        }
        for (h, axes) in laid {
            let stirred = self.islands.persistent_island_of(&self.bodies, h).is_some_and(|id| restless.contains(&id));
            let Some(rb) = self.bodies.get_mut(h) else { continue };
            rb.set_locked_axes(axes, false);
            if !stirred {
                rb.sleep();
            }
        }
    }

    /// A body's angular damping (1/s), its velocity untouched (`setAngularDamping`).
    pub fn set_angular_damping(&mut self, handle: RigidBodyHandle, damping: f32) {
        if let Some(rb) = self.bodies.get_mut(handle) {
            rb.set_angular_damping(damping);
        }
    }

    /// The friction of each entry of `palette` (its material's, else its matter's [`tp_voxel::default_friction`]) for the contacts
    /// with the static matter; with `oracle`, the oracle's one 0.65 for all.
    pub fn set_frictions(&mut self, palette: &Palette, oracle: bool) {
        let mut table = [tp_voxel::ORACLE_FRICTION as f32; 256];
        if !oracle {
            for (m, f) in table.iter_mut().enumerate().take(palette.len().min(256)) {
                *f = friction_of(palette, m as u8) as f32;
            }
        }
        self.contacts.friction = table;
    }

    /// The friction of a body's boxes (its matter's), its sensors aside.
    pub fn set_body_friction(&mut self, handle: RigidBodyHandle, friction: f32) {
        let Some(rb) = self.bodies.get(handle) else { return };
        for &c in rb.colliders() {
            if let Some(col) = self.colliders.get_mut(c).filter(|c| !c.is_sensor() && c.friction() != friction) {
                col.set_friction(friction);
            }
        }
    }

    /// A body's linear damping (1/s), its velocity untouched (`setLinearDamping`).
    pub fn set_linear_damping(&mut self, handle: RigidBodyHandle, damping: f32) {
        if let Some(rb) = self.bodies.get_mut(handle) {
            rb.set_linear_damping(damping);
        }
    }

    /// Apply a world-space impulse at a body's centre of mass.
    pub fn apply_impulse(&mut self, handle: RigidBodyHandle, impulse: DVec3) {
        if self.still.contains_key(&handle) {
            return self.on_free(handle, |s| s.apply_impulse(handle, impulse));
        }
        if let Some(rb) = self.bodies.get_mut(handle) {
            rb.apply_impulse(Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32), true);
        }
    }

    /// Apply a world-space impulse at world-space `point`, optionally capping rim spin.
    pub fn apply_impulse_at_point(&mut self, handle: RigidBodyHandle, point: DVec3, impulse: DVec3) {
        if self.still.contains_key(&handle) {
            return self.on_free(handle, |s| s.apply_impulse_at_point(handle, point, impulse));
        }
        let local_pt = self.origin.world_to_rapier(point);
        if let Some(rb) = self.bodies.get_mut(handle) {
            if rb.is_dynamic() {
                rb.apply_impulse_at_point(
                    Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32),
                    local_pt,
                    true,
                );
            }
        }
    }

    /// A push at `point` whose spin is bounded (`impulse(o, point, force, { spin })`, session 98): its angular impulse about the body's
    /// centre of mass scaled down when it would turn the body's rim faster than `spin` times the speed the push gives it (`spinOf`: the rim
    /// the farthest corner of its object's box from its centre of mass, `mid` its box's middle and `half` its half diagonal, m), then the
    /// push applied whole at the centre of mass with that angular impulse; under the bound (or not finite), at the point as before.
    pub fn apply_impulse_spun(&mut self, handle: RigidBodyHandle, point: DVec3, impulse: DVec3, spin: f64, mid: DVec3, half: f64) {
        if self.still.contains_key(&handle) {
            return self.on_free(handle, |s| s.apply_impulse_spun(handle, point, impulse, spin, mid, half));
        }
        let origin = &self.origin;
        let Some(rb) = self.bodies.get_mut(handle) else { return };
        if !rb.is_dynamic() {
            return;
        }
        let c = origin.rapier_to_world(rb.center_of_mass());
        let t = (point - c).cross(impulse);
        let s = rb.mass_properties().effective_world_inv_inertia;
        let inv = glam::DMat3::from_cols(
            DVec3::new(s.m11 as f64, s.m12 as f64, s.m13 as f64),
            DVec3::new(s.m12 as f64, s.m22 as f64, s.m23 as f64),
            DVec3::new(s.m13 as f64, s.m23 as f64, s.m33 as f64),
        );
        // (the spin it would give, I⁻¹ t: the oracle's S·S·t with S the inverse inertia's square root; and the most it may)
        let w = (inv * t).length();
        let rim = half + (mid - c).length();
        let most = spin * impulse.length() / ((rb.mass() as f64).max(1e-6) * rim.max(0.01));
        if w > most && w.is_finite() {
            let turn = t * (most / w);
            rb.apply_impulse(Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32), true);
            rb.apply_torque_impulse(Vector::new(turn.x as f32, turn.y as f32, turn.z as f32), true);
        } else {
            rb.apply_impulse_at_point(Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32), origin.world_to_rapier(point), true);
        }
    }

    /// Apply velocity-target grab springs for all active grabs before a step.
    pub fn apply_grabs(&mut self, dt: f64) {
        for g in self.grabs.values() {
            let Some(rb) = self.bodies.get_mut(g.body) else {
                continue;
            };
            if !rb.is_dynamic() {
                continue;
            }
            let pos = self.origin.rapier_to_world(rb.translation());
            let r = rb.rotation();
            let q = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);
            let world_anchor = pos + q * g.anchor_local;
            let mut aim = (g.target_world - world_anchor) * 10.0;
            let aim_len = aim.length();
            if aim_len > 6.0 {
                aim *= 6.0 / aim_len;
            }
            let local_pt = self.origin.world_to_rapier(world_anchor);
            let v_pt = rb.velocity_at_point(local_pt);
            let v_cur = DVec3::new(v_pt.x as f64, v_pt.y as f64, v_pt.z as f64);
            let mass = rb.mass() as f64;
            let mut j = (aim - v_cur) * (0.5 * mass) + DVec3::new(0.0, 9.81 * dt * mass, 0.0);
            let j_len = j.length();
            let max_j = g.max_force * dt;
            if j_len > max_j && j_len > 1e-9 {
                j *= max_j / j_len;
            }
            rb.apply_impulse_at_point(
                Vector::new(j.x as f32, j.y as f32, j.z as f32),
                local_pt,
                true,
            );
        }
    }

    /// Apply buoyancy and water-drag impulses summed over sampled submerged columns `(world_pos, volume_m3)`.
    ///
    /// Uses marine added-mass scaling for excess displacement (`rho * V > m`) and quadratic heave drag
    /// clamped against single-step velocity reversal so light hollow hulls (like the rowboat) keep exact
    /// calm-sea draft while riding steep storm swells smoothly without catapulting airborne.
    pub fn apply_buoyancy(&mut self, handle: RigidBodyHandle, samples: &[(DVec3, f64)], dt: f64) {
        let Some(rb) = self.bodies.get_mut(handle) else {
            return;
        };
        if !rb.is_dynamic() || !rb.is_enabled() || samples.is_empty() {
            return;
        }
        let mass = (rb.mass() as f64).max(1e-3);
        let com = self.origin.rapier_to_world(rb.center_of_mass());
        let lv = rb.linvel();
        let av = rb.angvel();
        let v = DVec3::new(lv.x as f64, lv.y as f64, lv.z as f64);
        let w = DVec3::new(av.x as f64, av.y as f64, av.z as f64);

        let total_vol: f64 = samples.iter().map(|&(_, vol)| vol.max(0.0)).sum();
        if total_vol <= 0.0 {
            return;
        }
        // Hydrodynamic added-mass scaling for excess displacement above static equilibrium (`m_water > mass`):
        // - In calm equilibrium (`m_water <= mass`), scale == 1.0 (bit-faithful to calm-sea draft).
        // - When deeply plunged or swamped by a tall wave crest (`m_water > mass`), added water inertia
        //   smoothly limits excess upward buoyancy so the hull rises with the wave instead of launching airborne.
        let m_water = 1000.0 * total_vol;
        let buoy_scale = if m_water > mass {
            let excess = m_water - mass;
            (mass + excess * mass / (mass + 2.2 * excess)) / m_water
        } else {
            1.0
        };

        let mut j_buoy = DVec3::ZERO;
        let mut j_drag = DVec3::ZERO;
        let mut t_sum = DVec3::ZERO;
        for &(pt, vol) in samples {
            if vol <= 0.0 {
                continue;
            }
            let r = pt - com;
            let u = v + w.cross(r);
            let drag_h = 1000.0 * vol * 2.0 * dt;
            let drag_y = 1000.0 * vol * (2.5 + 5.5 * u.y.abs().min(3.5)) * dt;
            let buoy = 1000.0 * 9.81 * vol * dt * buoy_scale;
            let fb = DVec3::new(0.0, buoy, 0.0);
            let fd = DVec3::new(-drag_h * u.x, -drag_y * u.y, -drag_h * u.z);
            j_buoy += fb;
            j_drag += fd;
            t_sum += r.cross(fb + fd);
        }

        // Prevent explicit-Euler drag overshoot from reversing linear velocity in a single step.
        let clamp_drag = |d: f64, vel: f64| {
            let max_d = 0.85 * mass * vel.abs();
            d.clamp(-max_d, max_d)
        };
        j_drag.x = clamp_drag(j_drag.x, v.x);
        j_drag.y = clamp_drag(j_drag.y, v.y);
        j_drag.z = clamp_drag(j_drag.z, v.z);

        let j_sum = j_buoy + j_drag;
        if j_sum.length_squared() > 1e-12 || t_sum.length_squared() > 1e-12 {
            rb.apply_impulse(
                Vector::new(j_sum.x as f32, j_sum.y as f32, j_sum.z as f32),
                true,
            );
            rb.apply_torque_impulse(
                Vector::new(t_sum.x as f32, t_sum.y as f32, t_sum.z as f32),
                true,
            );
        }
    }

    /// Clamp runaway body velocities and update soft CCD predictions before stepping Rapier.
    pub fn tame_and_ccd(&mut self, dt: f64, chassis_bodies: &FxHashSet<RigidBodyHandle>) {
        for (h, rb) in self.bodies.iter_mut() {
            if !rb.is_dynamic() || !rb.is_enabled() || rb.is_sleeping() {
                continue;
            }
            let v = rb.linvel();
            let w = rb.angvel();
            let s = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt() as f64;
            let r = (w.x * w.x + w.y * w.y + w.z * w.z).sqrt() as f64;
            // (one past what an `f32` counts, or no number, is none: a part of nothing times it is no number either)
            let held = |s: f64, most: f64| if s.is_finite() { s.min(most) } else { 0.0 };
            let (s_held, r_held) = (held(s, self.speed_most), held(r, self.spin_most));
            if s_held != s {
                rb.set_linvel(if s_held > 0.0 { v * (s_held / s) as f32 } else { Vector::ZERO }, true);
            }
            if r_held != r {
                rb.set_angvel(if r_held > 0.0 { w * (r_held / r) as f32 } else { Vector::ZERO }, true);
            }
            self.stats.too_fast += u64::from(s_held != s || r_held != r);

            let is_chassis = chassis_bodies.contains(&h);
            let motion = (s_held + r_held * 0.5) * dt;
            let thresh = if is_chassis { CCD_CHASSIS } else { CCD_STEP };
            let pred = if motion > thresh { (2.0 * motion) as f32 } else { 0.0 };
            if (rb.soft_ccd_prediction() - pred).abs() > 1e-4 {
                rb.set_soft_ccd_prediction(pred);
            }
        }
    }

    /// Session 104 `guardHalfTurns`: open spherical-joint stops when approaching 180° to prevent
    /// quaternion sign-flip limb launches, and re-close once safely back inside limits.
    pub fn guard_half_turns(&mut self, dt: f64) {
        let deg_to_rad = std::f64::consts::PI / 180.0;
        for rec in &mut self.half_turn_joints {
            let (Some(b1), Some(b2)) = (self.bodies.get(rec.body_a), self.bodies.get(rec.body_b)) else {
                continue;
            };
            if b1.is_sleeping() && b2.is_sleeping() {
                continue;
            }
            let r1 = b1.rotation();
            let r2 = b2.rotation();
            let q1 = DQuat::from_xyzw(r1.x as f64, r1.y as f64, r1.z as f64, r1.w as f64);
            let q2 = DQuat::from_xyzw(r2.x as f64, r2.y as f64, r2.z as f64, r2.w as f64);
            let mut rel = q1.conjugate() * q2;
            if rel.w < 0.0 {
                rel = -rel;
            }
            let w1 = b1.angvel();
            let w2 = b2.angvel();
            let dw = Vec3::new(w2.x - w1.x, w2.y - w1.y, w2.z - w1.z).length() as f64;
            let turn_deg = 2.0 * rel.w.clamp(-1.0, 1.0).acos() / deg_to_rad;
            let reach = turn_deg + dw * dt / deg_to_rad + HALF_MARGIN_DEG;

            let Some(joint) = self.impulse_joints.get_mut(rec.handle, false) else {
                continue;
            };
            let axes = [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ];
            if !rec.open {
                if reach < 180.0 {
                    continue;
                }
                for ax in axes {
                    joint.data.set_limits(ax, [-std::f32::consts::PI, std::f32::consts::PI]);
                }
                rec.open = true;
                self.stats.half_turns_opened += 1;
            } else {
                if reach >= 180.0 {
                    continue;
                }
                let vec_part = [rel.x, rel.y, rel.z];
                let mut inside = true;
                for k in 0..3 {
                    let lo = ((rec.stops_deg[2 * k] - HALF_SLACK_DEG).max(-180.0) * 0.5 * deg_to_rad).sin();
                    let hi = ((rec.stops_deg[2 * k + 1] + HALF_SLACK_DEG).min(180.0) * 0.5 * deg_to_rad).sin();
                    if vec_part[k] < lo || vec_part[k] > hi {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    for (k, ax) in axes.into_iter().enumerate() {
                        joint.data.set_limits(
                            ax,
                            [
                                (rec.stops_deg[2 * k] * deg_to_rad) as f32,
                                (rec.stops_deg[2 * k + 1] * deg_to_rad) as f32,
                            ],
                        );
                    }
                    rec.open = false;
                }
            }
        }
    }

    /// Run `drive_joints` before the Rapier step.
    pub fn run_joint_drives(
        &mut self,
        joints: &[DrivenJoint],
        uprights: &[UprightPull],
        adjacency: &FxHashMap<RigidBodyHandle, Vec<JointEdge>>,
        dt: f64,
        ground: Option<&FxHashMap<RigidBodyHandle, DVec3>>,
    ) {
        self.stats.drive_stats =
            drive_joints(&mut self.bodies, joints, uprights, adjacency, dt, 2e-3, ground);
    }

    /// The groups held off (`holdOffContacts`, session 104): each group's bodies (dynamic, awake, once), their joints within it (a body
    /// carried by another: the joint's pivot and hinge where its carrier is now), their contacts of this step; a group none of whose
    /// bodies touches the static matter now left as it is; their velocities written back.
    fn hold_off_contacts(&mut self, dt: f64, tick: u64, statics: &StaticMatter) {
        for g in std::mem::take(&mut self.holds) {
            let mut at: Vec<Option<usize>> = vec![None; g.bodies.len()];
            let mut kept: Vec<RigidBodyHandle> = Vec::with_capacity(g.bodies.len());
            let mut data: Vec<HeldBody> = Vec::with_capacity(g.bodies.len());
            let mut lowest = f64::INFINITY;
            for (i, &h) in g.bodies.iter().enumerate() {
                let Some(rb) = self.bodies.get(h) else { continue };
                if !rb.is_dynamic() || rb.is_sleeping() || kept.contains(&h) {
                    continue;
                }
                let contacts = self.contacts.last.get(&h).filter(|l| l.tick == tick).map_or_else(Vec::new, |l| {
                    l.samples.iter().map(|c| (c.point, c.normal, c.depth)).collect()
                });
                let (v, w) = (rb.linvel(), rb.angvel());
                data.push(HeldBody {
                    mass: rb.mass() as f64,
                    com: self.origin.rapier_to_world(rb.center_of_mass()),
                    linvel: DVec3::new(v.x as f64, v.y as f64, v.z as f64),
                    angvel: DVec3::new(w.x as f64, w.y as f64, w.z as f64),
                    parent: None,
                    pivot: None,
                    hinge: None,
                    contacts,
                });
                at[i] = Some(kept.len());
                kept.push(h);
                lowest = lowest.min(g.lowest[i]);
            }
            if !data.iter().any(|d| !d.contacts.is_empty()) {
                continue;
            }
            // (the joints within the group: b carried by a through its pivot, its hinge turned as a is)
            for (i, up) in g.up.iter().enumerate() {
                let (Some(b), Some((a, anchor, hinge))) = (at[i], up) else { continue };
                let Some(ai) = at[*a] else { continue };
                let rb = &self.bodies[kept[ai]];
                let r = rb.rotation();
                let q = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);
                let t = rb.translation();
                let t = self.origin.rapier_to_world(t);
                data[b].parent = Some(ai);
                data[b].pivot = Some(t + q * *anchor);
                data[b].hinge = hinge.map(|h| q * h).filter(|h| h.length() > 0.0).map(DVec3::normalize);
            }
            // (a step's test: the static matter 1 to 3 cm behind the face at the height of the group's lowest point plus `step`)
            let mut cur = statics.cursor();
            let tall = |x: f64, y: f64, z: f64, fx: f64, fz: f64| {
                cur.prepare(DVec3::new(x - 0.04, y - 0.01, z - 0.04), DVec3::new(x + 0.04, y + 0.01, z + 0.04), true, |_| false, false);
                let mut hit = false;
                let mut k = 0.005;
                while k < 0.035 && !hit {
                    hit = cur.at(x - fx * k, y, z - fz * k) > 0;
                    k += 0.01;
                }
                cur.wide();
                hit
            };
            hold_off(&mut data, dt, g.options, Some(&mut self.stats.hold_stats), lowest, (g.options.step > 0.0).then_some(tall));
            for (h, d) in kept.iter().zip(&data) {
                if let Some(rb) = self.bodies.get_mut(*h) {
                    rb.set_linvel(Vector::new(d.linvel.x as f32, d.linvel.y as f32, d.linvel.z as f32), true);
                    rb.set_angvel(Vector::new(d.angvel.x as f32, d.angvel.y as f32, d.angvel.z as f32), true);
                }
            }
        }
    }

    /// Execute one full physics step: voxel contacts -> joint guard -> Rapier -> rest watchdog.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        tick: u64,
        statics: &StaticMatter,
        palette: &Palette,
        contact_tasks: &[ContactBodyTask],
        all_live_bodies: &FxHashSet<RigidBodyHandle>,
        chassis_bodies: &FxHashSet<RigidBodyHandle>,
        brittle_watch: &[(RigidBodyHandle, ObjectId, f64, bool)],
    ) -> (Vec<BrittleBreakEvent>, Vec<BodyImpact>) {
        let t_start = Instant::now();
        self.params.dt = dt as f32;

        // Snapshot pre-step velocities for impact detection.
        let mut pre_vel: Vec<(RigidBodyHandle, ObjectId, DVec3, f64, bool)> =
            Vec::with_capacity(brittle_watch.len());
        for &(bh, oid, limit, is_brittle) in brittle_watch {
            if let Some(rb) = self.bodies.get(bh) {
                if rb.is_dynamic() && !rb.is_sleeping() {
                    let v = rb.linvel();
                    pre_vel.push((
                        bh,
                        oid,
                        DVec3::new(v.x as f64, v.y as f64, v.z as f64),
                        limit,
                        is_brittle,
                    ));
                }
            }
        }

        // 1. Grabs, velocity taming, soft CCD.
        self.apply_grabs(dt);
        self.tame_and_ccd(dt, chassis_bodies);

        // 2. Parallel static voxel contacts -> Rapier proxy colliders.
        let t_contacts = Instant::now();
        self.contacts.place_all(
            dt,
            tick,
            statics,
            palette,
            &self.origin,
            &mut self.bodies,
            &mut self.colliders,
            contact_tasks,
            all_live_bodies,
        );
        self.stats.contacts_ms = t_contacts.elapsed().as_secs_f64() * 1000.0;
        self.stats.contact_stats = self.contacts.stats;
        let breaks = std::mem::take(&mut self.contacts.breaks);

        // (velocity/v1's `contacts`: its bodies' approach toward the static matter of their contacts bounded, `held_off.rs`)
        if !self.holds.is_empty() {
            self.hold_off_contacts(dt, tick, statics);
        }

        // 3. Spherical joint half-turn guard.
        self.guard_half_turns(dt);

        // (woken since: they move with their contacts)
        let bodies = &self.bodies;
        self.dozing.retain(|h, _| bodies.get(*h).is_some_and(|rb| rb.is_sleeping()));
        self.free_moved();

        // 4. In-process Rapier step (`simd8` + `parallel` on native).
        self.walker_bodies.before_solve(&self.bodies);
        let t_rapier = Instant::now();
        {
            let hooks = VoxelPhysicsHooks {
                tick,
                proxy_owners: &self.contacts.proxy_owners,
                collider_objects: &self.collider_objects,
                meta: &self.filter_meta,
            };
            self.pipeline.step(
                self.gravity,
                &self.params,
                &mut self.islands,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.bodies,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                &mut self.ccd,
                &hooks,
                &(),
            );
        }
        self.stats.rapier_ms = t_rapier.elapsed().as_secs_f64() * 1000.0;

        // 5. Impact detection (single-step for brittle, JOLT_STEPS window for fracturing bodies).
        let mut impacts = Vec::new();
        for (bh, oid, before, limit, is_brittle) in pre_vel {
            let Some(rb) = self.bodies.get(bh) else { continue };
            let after = rb.linvel();
            let dv = DVec3::new(after.x as f64, after.y as f64, after.z as f64)
                - before
                - DVec3::new(0.0, -9.81 * dt, 0.0);
            let mut change = dv.length();
            if !is_brittle {
                let entry = self
                    .jolt_history
                    .entry(bh)
                    .or_insert((0, [DVec3::ZERO; JOLT_STEPS - 1]));
                if entry.0 + 1 != tick {
                    entry.1 = [DVec3::ZERO; JOLT_STEPS - 1];
                }
                let mut sum = dv;
                for &prev in &entry.1 {
                    sum += prev;
                }
                change = change.max(sum.length());
                entry.1.rotate_right(1);
                entry.1[0] = dv;
                entry.0 = tick;
            }
            if change >= limit {
                if let Some((pt, normal)) = self.contacts.impact_of(bh, tick, dv) {
                    impacts.push(BodyImpact {
                        object: oid,
                        body: bh,
                        point: pt,
                        normal,
                        delta_v: change,
                    });
                } else {
                    let pt = self.origin.rapier_to_world(rb.center_of_mass());
                    impacts.push(BodyImpact {
                        object: oid,
                        body: bh,
                        point: pt,
                        normal: dv.normalize_or_zero(),
                        delta_v: change,
                    });
                }
            }
        }

        // 6. Rest watchdog (`CALM_DRIFT`, `CALM_TURN`, `CALM_TIME`).
        self.rest_laid();
        self.hold_dozing();
        self.run_rest_watchdog(dt);

        // Update census counters.
        let mut dyn_n = 0usize;
        let mut awake_n = 0usize;
        for (_, rb) in self.bodies.iter() {
            if rb.is_dynamic() && rb.is_enabled() {
                dyn_n += 1;
                if !rb.is_sleeping() {
                    awake_n += 1;
                }
            }
        }
        self.stats.dynamic_bodies = dyn_n;
        self.stats.awake_bodies = awake_n;
        self.stats.colliders = self.colliders.len();
        self.stats.total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        (breaks, impacts)
    }

    /// Wake a body and every dynamic body joints hold it with (an arm, a ragdoll), as Rapier 0.17's islands did: woken
    /// alone, a link moved while its neighbours slept, a jolt through the chain.
    pub fn wake_jointed(&mut self, h: RigidBodyHandle) {
        self.jointed_do(h, |rb, _| rb.wake_up(true));
    }

    /// Keep a body and the dynamic bodies joints hold it with from the rest watchdog for its whole calm time (a motor still
    /// on its way: put to sleep there, its velocities zeroed mid-correction, an arm woke and slept again without end, 0.26
    /// deg off its target).
    pub fn hold_jointed_awake(&mut self, h: RigidBodyHandle) {
        let mut handles = Vec::new();
        self.jointed_do(h, |_, x| handles.push(x));
        for x in handles {
            self.calm_anchors.remove(&x);
        }
    }

    /// A body and every dynamic body joints hold it with.
    pub fn jointed(&mut self, h: RigidBodyHandle) -> Vec<RigidBodyHandle> {
        let mut all = Vec::new();
        self.jointed_do(h, |_, x| all.push(x));
        all
    }

    /// The object a body is of, by its colliders.
    pub fn object_of(&self, h: RigidBodyHandle) -> Option<ObjectId> {
        self.bodies.get(h)?.colliders().iter().find_map(|c| self.collider_objects.get(c).copied())
    }

    fn jointed_do(&mut self, h: RigidBodyHandle, mut each: impl FnMut(&mut rapier3d::prelude::RigidBody, RigidBodyHandle)) {
        let mut stack = vec![h];
        let mut seen: FxHashSet<RigidBodyHandle> = FxHashSet::default();
        seen.insert(h);
        while let Some(x) = stack.pop() {
            if let Some(rb) = self.bodies.get_mut(x) {
                if rb.is_dynamic() {
                    each(rb, x);
                }
            }
            for (b1, b2, _, _) in self.impulse_joints.attached_joints(x) {
                let other = if b1 == x { b2 } else { b1 };
                if self.bodies.get(other).is_some_and(|rb| rb.is_dynamic()) && seen.insert(other) {
                    stack.push(other);
                }
            }
        }
    }

    /// The bodies put to sleep by the watchdog that Rapier went on moving, back where they were. Rapier keeps an island awake while it has lost a
    /// contact it has not looked at (`constraint_remove_count`), even with all its bodies asleep, and moves them by their weight without their
    /// contacts: a vase sliced on the lab's table, and once all was still the table fell through the floor with all it bore. They sleep again, Rapier
    /// looking at their island meanwhile; they wake when something in it moves, or after `DOZE_STEPS`.
    fn hold_dozing(&mut self) {
        if self.dozing.is_empty() {
            return;
        }
        let dozing = std::mem::take(&mut self.dozing);
        let active: FxHashSet<RigidBodyHandle> = self.islands.active_bodies().collect();
        let mut restless: FxHashSet<u32> = FxHashSet::default();
        for &x in &active {
            if self.bodies.get(x).is_some_and(|rb| rb.is_dynamic() && rb.is_enabled() && !rb.is_sleeping()) {
                restless.extend(self.islands.persistent_island_of(&self.bodies, x));
            }
        }
        for (h, (pos, rot, steps)) in dozing {
            if !active.contains(&h) {
                continue;
            }
            let stirred = self.islands.persistent_island_of(&self.bodies, h).is_some_and(|id| restless.contains(&id));
            let at = self.origin.world_to_rapier(pos);
            let Some(rb) = self.bodies.get_mut(h) else { continue };
            rb.set_position(Pose::from_parts(at, rot), false);
            rb.sleep();
            if stirred || steps >= DOZE_STEPS {
                rb.wake_up(true);
                self.calm_anchors.remove(&h);
            } else {
                self.dozing.insert(h, (pos, rot, steps + 1));
            }
        }
    }

    fn run_rest_watchdog(&mut self, dt: f64) {
        let held_bodies: FxHashSet<RigidBodyHandle> = self.grabs.values().map(|g| g.body).collect();
        let mut ready: Vec<RigidBodyHandle> = Vec::new();
        for (h, rb) in self.bodies.iter_mut() {
            if !rb.is_dynamic() || !rb.is_enabled() || held_bodies.contains(&h) {
                self.calm_anchors.remove(&h);
                continue;
            }
            if rb.is_sleeping() {
                continue;
            }
            let pos = self.origin.rapier_to_world(rb.translation());
            let r = rb.rotation();
            let rot = DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64);
            let anchor = self.calm_anchors.entry(h).or_insert(CalmAnchor {
                pos,
                rot,
                elapsed: 0.0,
                last_pos: pos,
                last_rot: rot,
            });
            // (what it moved in the step: Rapier 0.36 reports a velocity that never moves a body held by a soft constraint
            // against a load, a force-based motor holding an arm against its weight: 0.07 to 0.3 rad/s, the step's last
            // substep of gravity its soft row leaves; a body with real speed moves)
            let inv_dt = if dt > 0.0 { 1.0 / dt } else { 0.0 };
            let moved = (pos - anchor.last_pos).length() * inv_dt;
            let turned = 2.0 * rot.dot(anchor.last_rot).abs().min(1.0).acos() * inv_dt;
            anchor.last_pos = pos;
            anchor.last_rot = rot;
            let drift = (pos - anchor.pos).length();
            let turn = 1.0 - rot.dot(anchor.rot).abs();
            if drift > CALM_DRIFT || turn > CALM_TURN {
                anchor.pos = pos;
                anchor.rot = rot;
                anchor.elapsed = 0.0;
            } else {
                anchor.elapsed += dt;
                if anchor.elapsed >= CALM_TIME {
                    let v = rb.linvel();
                    let w = rb.angvel();
                    let lin = ((v.x * v.x + v.y * v.y + v.z * v.z).sqrt() as f64).min(moved);
                    let ang = ((w.x * w.x + w.y * w.y + w.z * w.z).sqrt() as f64).min(turned);
                    if lin < 0.05 && ang < 0.2 {
                        ready.push(h);
                    }
                }
            }
        }
        if ready.is_empty() {
            return;
        }
        // (bodies held together by joints, an arm or a ragdoll, sleep together or not at all: Rapier 0.17's islands woke a
        // jointed body put to sleep alone, 0.36's do not, and an arm's links slept one by one while the others moved them,
        // a jolt every 2 s)
        let ready_set: FxHashSet<RigidBodyHandle> = ready.iter().copied().collect();
        // (nor while another body of its Rapier island still moves, one it touches: 0.36 keeps such an island awake and goes on
        // integrating a body put to sleep in it, with its contacts left out; the lab's pot, put to sleep beside a plant still
        // swaying, fell through the floor)
        let mut restless: FxHashSet<u32> = FxHashSet::default();
        for (x, rb) in self.bodies.iter() {
            if rb.is_dynamic() && rb.is_enabled() && !rb.is_sleeping() && !ready_set.contains(&x) {
                if let Some(id) = self.islands.persistent_island_of(&self.bodies, x) {
                    restless.insert(id);
                }
            }
        }
        let mut done: FxHashSet<RigidBodyHandle> = FxHashSet::default();
        for &h in &ready {
            if !done.insert(h) {
                continue;
            }
            let mut component = vec![h];
            let mut stack = vec![h];
            let mut calm = self.islands.persistent_island_of(&self.bodies, h).is_none_or(|id| !restless.contains(&id));
            while let Some(x) = stack.pop() {
                for (b1, b2, _, _) in self.impulse_joints.attached_joints(x) {
                    let other = if b1 == x { b2 } else { b1 };
                    let Some(rb) = self.bodies.get(other) else { continue };
                    if !rb.is_dynamic() || !done.insert(other) {
                        continue;
                    }
                    calm &= rb.is_sleeping() || ready_set.contains(&other);
                    component.push(other);
                    stack.push(other);
                }
            }
            if calm {
                for x in component {
                    if ready_set.contains(&x) {
                        if let Some(rb) = self.bodies.get_mut(x) {
                            rb.sleep();
                            self.dozing.insert(x, (self.origin.rapier_to_world(rb.translation()), *rb.rotation(), 0));
                        }
                    }
                }
            }
        }
    }

    /// Cast a ray against dynamic Rapier colliders (converting through [`FloatingOrigin`]).
    pub fn cast_dynamic_ray(
        &self,
        origin: DVec3,
        dir: DVec3,
        max_toi: f64,
        exclude_body: Option<RigidBodyHandle>,
    ) -> Option<(f64, DVec3, ColliderHandle, Option<ObjectId>)> {
        let filter_fn = |ch: ColliderHandle, col: &rapier3d::prelude::Collider| -> bool {
            if self.contacts.proxy_owners.contains_key(&ch) {
                return false;
            }
            if let Some(ex) = exclude_body {
                if col.parent() == Some(ex) {
                    return false;
                }
            }
            true
        };
        self.cast_moving(origin, dir, max_toi, &filter_fn)
    }

    /// [`Self::cast_dynamic_ray`] past the bodies of the objects `skip` names.
    pub fn cast_dynamic_ray_past(&self, origin: DVec3, dir: DVec3, max_toi: f64, skip: &dyn Fn(ObjectId) -> bool) -> Option<(f64, DVec3, ColliderHandle, Option<ObjectId>)> {
        self.cast_moving(origin, dir, max_toi, &|ch, _| !self.contacts.proxy_owners.contains_key(&ch) && !self.collider_objects.get(&ch).is_some_and(|&o| skip(o)))
    }

    fn cast_moving(
        &self,
        origin: DVec3,
        dir: DVec3,
        max_toi: f64,
        filter_fn: &dyn Fn(ColliderHandle, &rapier3d::prelude::Collider) -> bool,
    ) -> Option<(f64, DVec3, ColliderHandle, Option<ObjectId>)> {
        let ro = self.origin.world_to_rapier(origin);
        let rd = Vector::new(dir.x as f32, dir.y as f32, dir.z as f32);
        let ray = rapier3d::prelude::Ray::new(ro, rd);
        let kept = |ch: ColliderHandle, c: &rapier3d::prelude::Collider| filter_fn(ch, c);
        let qp_filtered = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::exclude_fixed().predicate(&kept),
        );
        let (ch, inter) = qp_filtered.cast_ray_and_get_normal(&ray, max_toi as f32, true)?;
        let n = inter.normal;
        let oid = self.collider_objects.get(&ch).copied();
        Some((
            inter.time_of_impact as f64,
            DVec3::new(n.x as f64, n.y as f64, n.z as f64),
            ch,
            oid,
        ))
    }
}

/// Clip axis-aligned box `[min_m, max_m]` by half-spaces `(point_m, outward_normal)` where solid
/// matter satisfies `(p - point_m) · outward_normal <= 0`. Returns `None` if all 8 box corners
/// already lie inside every half-space (fast cuboid path), or `Some(verts)` relative to `local_mid`
/// for `ColliderBuilder::convex_hull`.
pub fn clip_box_by_planes(
    min_m: DVec3,
    max_m: DVec3,
    local_mid: DVec3,
    planes_m: &[(DVec3, DVec3)],
) -> Option<Vec<Vector>> {
    // Fast reject: if every box corner satisfies every cut plane, keep the plain cuboid.
    let mut clipped = false;
    'check: for &(pt, n) in planes_m {
        let nl = n.length();
        if nl < 1e-6 {
            continue;
        }
        let u = n / nl;
        let d = u.dot(pt);
        for k in 0..8 {
            let c = DVec3::new(
                if k & 1 == 0 { min_m.x } else { max_m.x },
                if k & 2 == 0 { min_m.y } else { max_m.y },
                if k & 4 == 0 { min_m.z } else { max_m.z },
            );
            if u.dot(c) > d + 1e-5 {
                clipped = true;
                break 'check;
            }
        }
    }
    if !clipped {
        return None;
    }

    let mut hs: Vec<(DVec3, f64)> = Vec::with_capacity(6 + planes_m.len());
    hs.push((DVec3::NEG_X, -min_m.x));
    hs.push((DVec3::X, max_m.x));
    hs.push((DVec3::NEG_Y, -min_m.y));
    hs.push((DVec3::Y, max_m.y));
    hs.push((DVec3::NEG_Z, -min_m.z));
    hs.push((DVec3::Z, max_m.z));
    for &(pt, n) in planes_m {
        let nl = n.length();
        if nl >= 1e-6 {
            let u = n / nl;
            hs.push((u, u.dot(pt)));
        }
    }

    let mut verts: Vec<DVec3> = Vec::with_capacity(16);
    let m = hs.len();
    for i in 0..m {
        let (ni, di) = hs[i];
        for j in (i + 1)..m {
            let (nj, dj) = hs[j];
            for k in (j + 1)..m {
                let (nk, dk) = hs[k];
                let c_jk = nj.cross(nk);
                let det = ni.dot(c_jk);
                if det.abs() < 1e-8 {
                    continue;
                }
                let x = (c_jk * di + nk.cross(ni) * dj + ni.cross(nj) * dk) / det;
                if !x.is_finite() {
                    continue;
                }
                if hs.iter().all(|&(nm, dm)| nm.dot(x) <= dm + 1e-5) {
                    if !verts.iter().any(|v| v.distance_squared(x) < 1e-8) {
                        verts.push(x);
                    }
                }
            }
        }
    }
    if verts.len() < 4 {
        return None;
    }
    Some(
        verts
            .into_iter()
            .map(|v| {
                let rel = v - local_mid;
                Vector::new(rel.x as f32, rel.y as f32, rel.z as f32)
            })
            .collect(),
    )
}

/// Rigid body kind for [`PhysicsEngine::insert_body`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyKind {
    Dynamic,
    Kinematic,
    Fixed,
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;
    use tp_math::IVec3;
    use tp_voxel::{BrickKey, SparseVolume, chunk_shapes};
    use crate::static_matter::StaticObjectEntry;
    use std::sync::Arc;

    #[test]
    fn dynamic_cube_falls_lands_on_static_voxel_floor_and_sleeps() {
        let palette = Palette::new();
        let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
        let floor_id = ids.insert(());
        let cube_id = ids.insert(());

        // Static stone floor: 1.28 x 0.16 x 1.28 m at y = -0.16..0.0.
        let mut floor_vol = SparseVolume::new(IVec3::new(128, 16, 128));
        for bz in 0..8u32 {
            for bx in 0..8u32 {
                floor_vol.set_uniform(BrickKey::new(bx, 0, bz), 1);
            }
        }
        let mut statics = StaticMatter::new(&palette);
        statics.set_objects(vec![StaticObjectEntry {
            id: floor_id,
            position: DVec3::new(-0.64, -0.16, -0.64),
            inv_rotation: DQuat::IDENTITY,
            lo: DVec3::new(-0.64, -0.16, -0.64),
            hi: DVec3::new(0.64, 0.0, 0.64),
            dims: [128, 16, 128],
            revision: 1,
            volume: Arc::new(floor_vol),
        }]);

        // Dynamic 16 cm stone cube spawned 25 cm above floor.
        let mut cube_vol = SparseVolume::new(IVec3::new(16, 16, 16));
        cube_vol.set_uniform(BrickKey::new(0, 0, 0), 1);
        let mass_fn = |m: u8| palette.material(m).map_or(0.0, |mat| mat.density) * 1e-6;
        let shapes = chunk_shapes(&cube_vol, IVec3::ZERO, IVec3::splat(16), 8, &mass_fn, 1).shapes;

        let mut engine = PhysicsEngine::new(DVec3::ZERO);
        let body = engine.insert_body(
            BodyKind::Dynamic,
            DVec3::new(0.0, 0.25, 0.0),
            DQuat::IDENTITY,
            DVec3::ZERO,
            DVec3::ZERO,
            0.0,
            0.0,
        );
        engine.attach_voxel_shapes(body, cube_id, &shapes, DVec3::ZERO, DQuat::IDENTITY, false, true);
        engine.contacts.ensure_points(
            body,
            1,
            &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [16, 16, 16], false)],
            false,
            false,
            true,
        );

        let mut live = FxHashSet::default();
        live.insert(body);
        let empty_chassis = FxHashSet::default();

        for tick in 0..240u64 {
            let (pos, rot, lv, av, sleeping) = engine.body_pose(body).unwrap();
            let tasks = if !sleeping {
                let rb = &engine.bodies[body];
                let com = engine.origin.rapier_to_world(rb.center_of_mass());
                vec![ContactBodyTask {
                    body,
                    primary_object: cube_id,
                    world_pos: pos,
                    rotation: rot,
                    world_com: com,
                    linvel: lv,
                    angvel: av,
                    mass: rb.mass() as f64,
                    skip_terrain: false,
                    over_missing: false,
                    first_placement: tick == 0,
                    ignored: FxHashSet::default(),
                    breaking_objects: FxHashSet::default(),
                }]
            } else {
                Vec::new()
            };
            engine.step(1.0 / 60.0, tick, &statics, &palette, &tasks, &live, &empty_chassis, &[]);
        }

        let (pos, _, _, _, sleeping) = engine.body_pose(body).unwrap();
        assert!(pos.y > -0.02 && pos.y < 0.03, "cube should rest on floor y=0, got y={}", pos.y);
        assert!(sleeping, "cube should sleep via rest watchdog within 4s");
    }

    /// A body whose speed is past what an `f32` holds, or no number, stops: a part of nothing times zero is no number either.
    #[test]
    fn a_speed_that_cannot_be_counted_is_none() {
        let mut w = PhysicsEngine::new(DVec3::ZERO);
        let h = w.insert_body(BodyKind::Dynamic, DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
        let mut wrong = Vec::new();
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, 1e25, 500.0] {
            let rb = &mut w.bodies[h];
            rb.set_linvel(Vector::new(v, 1.0, 0.0), true);
            rb.set_angvel(Vector::new(0.0, v, 1.0), true);
            w.tame_and_ccd(1.0 / 60.0, &FxHashSet::default());
            let rb = &w.bodies[h];
            let (l, a, ccd) = (rb.linvel(), rb.angvel(), rb.soft_ccd_prediction());
            let fine = |v: Vector, most: f64| v.x.is_finite() && v.y.is_finite() && v.z.is_finite() && f64::from(v.length()) <= most * 1.001;
            if !fine(l, w.speed_most) || !fine(a, w.spin_most) || !ccd.is_finite() {
                wrong.push(format!("{v}: {l:?}, {a:?}, predicted over {ccd} m"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
