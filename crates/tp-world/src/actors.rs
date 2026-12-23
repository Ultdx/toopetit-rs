//! Animated voxel actors, active & limp ragdolls, `glued_parts`, `hold_off`, and limb severing
//! (`actors.ts`, Phases 24, 30, 38, Session 104).

use std::sync::Arc;

use glam::{DQuat, DVec3};
use rapier3d::prelude::{
    ImpulseJointHandle, RevoluteJointBuilder, RigidBodyHandle, SphericalJointBuilder, Vector,
};
use rustc_hash::FxHashMap;
use slotmap::SlotMap;
use tp_math::IVec3;
use tp_physics::{
    BodyKind, Character, CollisionFilterMeta, DrivenJoint, HalfTurnJoint, JointEdge, ObjectId,
    PhysicsEngine, StaticCursor, StaticMatter, UprightPull, WalkerInput, WalkerQueries,
    WalkerState, sweep_box, walk_step, walker_area,
};
use tp_voxel::{Palette, chunk_shapes};

use crate::models::{ModelJointKind, VoxelModel, evaluate_walk_poses};
use crate::object::{Mode, VoxelObject};

/// Distance (metres) beyond which an animated NPC switches to lightweight `Far` LOD.
pub const ACTOR_FAR_DIST_M: f64 = 24.0;
/// Parts whose rest origins are within 3 cm at spawn are marked glued to avoid self-collision jitter.
pub const GLUED_PART_DIST_M: f64 = 0.03;

/// Runtime control mode for an [`Actor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActorMode {
    Animated,
    Far,
    LimpRagdoll,
    ActiveRagdoll,
}

/// Live binding of one articulated limb inside an [`Actor`].
#[derive(Debug, Clone)]
pub struct ActorPartBinding {
    pub part_index: usize,
    pub object_id: ObjectId,
    pub parent_part: Option<usize>,
    pub joint_handle: Option<ImpulseJointHandle>,
    pub severed: bool,
}

/// An articulated animated / active-ragdoll voxel character.
pub struct Actor {
    pub id: u32,
    pub model: Arc<VoxelModel>,
    pub mode: ActorMode,
    pub character: Character,
    pub yaw: f64,
    pub gait_phase: f64,
    pub walk_dir: [f64; 2],
    pub walk_speed: f64,
    pub parts: Vec<ActorPartBinding>,
    pub ragdoll_age_s: f64,
}

impl Actor {
    /// Current world root position (pelvis or walker feet).
    pub fn root_position(&self, objects: &SlotMap<ObjectId, VoxelObject>) -> DVec3 {
        if matches!(self.mode, ActorMode::LimpRagdoll | ActorMode::ActiveRagdoll) {
            if let Some(root) = self.parts.first() {
                if let Some(obj) = objects.get(root.object_id) {
                    return obj.position;
                }
            }
        }
        self.character.state.position
    }

    /// True if all non-severed ragdoll rigid bodies are asleep.
    pub fn is_sleeping(
        &self,
        objects: &SlotMap<ObjectId, VoxelObject>,
        physics: &PhysicsEngine,
    ) -> bool {
        if !matches!(self.mode, ActorMode::LimpRagdoll | ActorMode::ActiveRagdoll) {
            return false;
        }
        self.parts.iter().filter(|p| !p.severed).all(|p| {
            objects
                .get(p.object_id)
                .and_then(|o| o.body)
                .and_then(|h| physics.bodies.get(h))
                .map(|rb| rb.is_sleeping())
                .unwrap_or(true)
        })
    }
}

pub(crate) struct StaticWalkerQueries<'a> {
    pub(crate) cursor: StaticCursor<'a>,
    pub(crate) physics: &'a PhysicsEngine,
    /// The bodies that hardly move (`still_bodies.rs`).
    still: StaticCursor<'a>,
}

impl<'a> StaticWalkerQueries<'a> {
    pub(crate) fn new(statics: &'a StaticMatter, still: &'a StaticMatter, physics: &'a PhysicsEngine) -> Self {
        Self { cursor: statics.cursor(), physics, still: still.cursor() }
    }
}

impl<'a> WalkerQueries for StaticWalkerQueries<'a> {
    fn area(&mut self, w: &WalkerState, dt: f64) -> bool {
        let (lo, hi) = walker_area(w, dt);
        self.over(lo, hi);
        !self.still.near_objects() && self.cursor.relief_only(lo, hi)
    }

    fn displacement(&self, w: &WalkerState, axis: usize, d: f64) -> f64 {
        self.physics.walker_displacement(w, axis, d)
    }

    fn sweep_clear(&mut self, w: &WalkerState, axis: usize, d: f64) -> bool {
        let (lo, hi) = sweep_box(w, axis, d);
        // (`StaticMatter.clear`, as the oracle's `sweepClear`: its candidates widened back after, or the ground rays that follow
        // read only those over the step: a walker on a static floor fell through it)
        let clear = self.cursor.clear(lo, hi);
        self.still.clear(lo, hi) && clear
    }

    fn over(&mut self, lo: DVec3, hi: DVec3) {
        self.cursor.prepare(lo, hi, true, |_| false, true);
        self.still.prepare(lo, hi, false, |_| false, true);
    }

    fn ray(&mut self, origin: DVec3, dir: DVec3, length: f64, include_statics: bool) -> Option<f64> {
        if !include_statics {
            return None;
        }
        let hit = self.cursor.ray(origin, dir, length, false).map(|h| h.t);
        if !self.still.near_objects() {
            return hit;
        }
        self.still.ray(origin, dir, hit.unwrap_or(length), false).map(|h| h.t).or(hit)
    }
}

/// Manager for all articulated actors and active ragdolls in the world.
#[derive(Default)]
pub struct Actors {
    pub list: Vec<Actor>,
    next_id: u32,
}

impl Actors {
    pub fn new() -> Self {
        Self {
            list: Vec::new(),
            next_id: 1,
        }
    }

    /// Spawn a new animated actor at `feet_pos` with `yaw` facing.
    pub fn spawn(
        &mut self,
        model: Arc<VoxelModel>,
        feet_pos: DVec3,
        yaw: f64,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        palette: &Palette,
    ) -> u32 {
        let actor_id = self.next_id;
        self.next_id += 1;

        let poses = evaluate_walk_poses(&model, feet_pos, yaw, 0.0, 0.0);
        let mut parts = Vec::with_capacity(model.parts.len());

        for (i, part_def) in model.parts.iter().enumerate() {
            let oid = objects.insert_with_key(|id| {
                let mut obj = VoxelObject::new(
                    id,
                    format!("actor_{actor_id}_{}", part_def.name),
                    Mode::Kinematic,
                    part_def.volume.clone(),
                );
                obj.position = poses[i].0;
                obj.rotation = poses[i].1;
                obj.mass = obj.estimate_mass(palette);
                obj.actor_id = Some(actor_id);
                obj
            });
            parts.push(ActorPartBinding {
                part_index: i,
                object_id: oid,
                parent_part: part_def.parent,
                joint_handle: None,
                severed: false,
            });
        }

        let character = Character::spawn(
            &mut physics.bodies,
            &mut physics.colliders,
            &physics.origin,
            feet_pos,
            model.radius_m,
            model.height_m,
            0.35,
            1.1,
            false,
        );
        self.list.push(Actor {
            id: actor_id,
            model,
            mode: ActorMode::Animated,
            character,
            yaw,
            gait_phase: 0.0,
            walk_dir: [0.0, 0.0],
            walk_speed: 3.2,
            parts,
            ragdoll_age_s: 0.0,
        });
        actor_id
    }

    pub fn get(&self, id: u32) -> Option<&Actor> {
        self.list.iter().find(|a| a.id == id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut Actor> {
        self.list.iter_mut().find(|a| a.id == id)
    }

    /// Transition an animated actor into a limp or active physics ragdoll immediately.
    pub fn enter_ragdoll(
        &mut self,
        actor_id: u32,
        active: bool,
        impulse: Option<DVec3>,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        palette: &Palette,
    ) -> bool {
        let Some(actor) = self.list.iter_mut().find(|a| a.id == actor_id) else {
            return false;
        };
        if matches!(actor.mode, ActorMode::LimpRagdoll | ActorMode::ActiveRagdoll) {
            actor.mode = if active {
                ActorMode::ActiveRagdoll
            } else {
                ActorMode::LimpRagdoll
            };
            return true;
        }
        actor.mode = if active {
            ActorMode::ActiveRagdoll
        } else {
            ActorMode::LimpRagdoll
        };
        actor.ragdoll_age_s = 0.0;

        let mass_fn = |m: u8| {
            palette
                .material(palette.matter_of(m))
                .map_or(0.0, |mat| mat.density)
                * 1e-6
        };

        // 1. Create dynamic Rapier bodies + voxel shapes + `ACTOR_SIDE = 4` contact proxies.
        let mut handles: Vec<Option<RigidBodyHandle>> = vec![None; actor.parts.len()];
        for (i, part) in actor.parts.iter().enumerate() {
            if part.severed {
                continue;
            }
            let Some(obj) = objects.get_mut(part.object_id) else {
                continue;
            };
            obj.mode = Mode::Rigid;
            let handle = physics.insert_body(
                BodyKind::Dynamic,
                obj.position,
                obj.rotation,
                obj.velocity,
                obj.angular_velocity,
                obj.linear_damping.max(0.25),
                obj.angular_damping.max(0.35),
            );
            let dims = obj.volume.dims;
            let shapes = chunk_shapes(obj.volume.as_ref(), IVec3::ZERO, dims, 8, &mass_fn, 1).shapes;
            physics.attach_voxel_shapes(
                handle,
                obj.id,
                &shapes,
                DVec3::ZERO,
                DQuat::IDENTITY,
                false,
                true,
            );
            physics.contacts.ensure_points(
                handle,
                obj.revision,
                &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [dims.x, dims.y, dims.z], false)],
                true,  // is_actor -> ACTOR_SIDE = 4 contact sampling (Invariant #4)
                false,
                true,
            );
            if let Some(imp) = impulse {
                if let Some(rb) = physics.bodies.get_mut(handle) {
                    let m = rb.mass() as f64;
                    rb.apply_impulse(
                        Vector::new(
                            (imp.x * m) as f32,
                            (imp.y * m) as f32,
                            (imp.z * m) as f32,
                        ),
                        true,
                    );
                }
            }
            obj.body = Some(handle);
            handles[i] = Some(handle);
        }

        // 2. Populate `CollisionFilterMeta` with `actor_id`, `actor_parent`, and `actor_glued`
        //    (pairs within 3 cm, parent-child, or sisters) to eliminate self-collision jitter.
        let part_positions: Vec<DVec3> = actor
            .parts
            .iter()
            .map(|p| objects.get(p.object_id).map(|o| o.position).unwrap_or(DVec3::ZERO))
            .collect();
        for i in 0..actor.parts.len() {
            let oid = actor.parts[i].object_id;
            let mut meta = CollisionFilterMeta {
                object: Some(oid),
                actor_id: Some(actor_id),
                actor_parent: actor.parts[i].parent_part.map(|p| actor.parts[p].object_id),
                ..Default::default()
            };
            for j in 0..actor.parts.len() {
                if i == j {
                    continue;
                }
                let parent_rel = actor.parts[j].parent_part == Some(i)
                    || actor.parts[i].parent_part == Some(j);
                let sister_rel = actor.parts[i].parent_part.is_some()
                    && actor.parts[i].parent_part == actor.parts[j].parent_part;
                if parent_rel
                    || sister_rel
                    || (part_positions[i] - part_positions[j]).length() <= GLUED_PART_DIST_M
                {
                    meta.actor_glued.insert(actor.parts[j].object_id);
                }
            }
            physics.filter_meta.insert(oid, meta);
        }

        // 3. Create impulse joints (Spherical / Revolute) and register Session 104 half-turn guards.
        for i in 0..actor.parts.len() {
            if actor.parts[i].severed {
                continue;
            }
            let Some(p_idx) = actor.parts[i].parent_part else {
                continue;
            };
            let (Some(hp), Some(hc)) = (handles[p_idx], handles[i]) else {
                continue;
            };
            let def = &actor.model.parts[i];
            let Some(kind) = def.joint else { continue };
            let pa = Vector::new(
                def.parent_anchor.x as f32,
                def.parent_anchor.y as f32,
                def.parent_anchor.z as f32,
            );
            let ca = Vector::new(
                def.child_anchor.x as f32,
                def.child_anchor.y as f32,
                def.child_anchor.z as f32,
            );
            let jh = match kind {
                ModelJointKind::Spherical { swing_limit } => {
                    let j = SphericalJointBuilder::new()
                        .local_anchor1(pa)
                        .local_anchor2(ca)
                        .build();
                    let h = physics.impulse_joints.insert(hp, hc, j, true);
                    let deg = swing_limit.to_degrees().clamp(15.0, 140.0);
                    physics.half_turn_joints.push(HalfTurnJoint {
                        handle: h,
                        body_a: hp,
                        body_b: hc,
                        stops_deg: [-deg, deg, -deg, deg, -deg, deg],
                        open: false,
                    });
                    h
                }
                ModelJointKind::Hinge {
                    axis,
                    min_angle,
                    max_angle,
                } => {
                    let ax = Vector::new(axis.x as f32, axis.y as f32, axis.z as f32).normalize();
                    let j = RevoluteJointBuilder::new(ax)
                        .local_anchor1(pa)
                        .local_anchor2(ca)
                        .limits([min_angle as f32, max_angle as f32])
                        .build();
                    physics.impulse_joints.insert(hp, hc, j, true)
                }
            };
            actor.parts[i].joint_handle = Some(jh);
        }
        true
    }

    /// Sever limb `part_index` from an actor, releasing it as an independent dynamic fragment.
    pub fn sever_part(
        &mut self,
        actor_id: u32,
        part_index: usize,
        impulse: DVec3,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        palette: &Palette,
    ) -> bool {
        let Some(actor) = self.list.iter_mut().find(|a| a.id == actor_id) else {
            return false;
        };
        if part_index == 0 || part_index >= actor.parts.len() || actor.parts[part_index].severed {
            return false;
        }
        if let Some(jh) = actor.parts[part_index].joint_handle.take() {
            physics.impulse_joints.remove(jh, true);
            physics.half_turn_joints.retain(|ht| ht.handle != jh);
        }
        actor.parts[part_index].severed = true;
        let oid = actor.parts[part_index].object_id;
        if let Some(meta) = physics.filter_meta.get_mut(&oid) {
            meta.actor_apart = true;
            meta.actor_parent = None;
        }
        let mass_fn = |m: u8| {
            palette
                .material(palette.matter_of(m))
                .map_or(0.0, |mat| mat.density)
                * 1e-6
        };
        if let Some(obj) = objects.get_mut(oid) {
            obj.mode = Mode::Rigid;
            obj.fragment = true;
            let handle = match obj.body {
                Some(h) => h,
                None => {
                    let h = physics.insert_body(
                        BodyKind::Dynamic,
                        obj.position,
                        obj.rotation,
                        DVec3::ZERO,
                        DVec3::ZERO,
                        0.1,
                        0.15,
                    );
                    let dims = obj.volume.dims;
                    let shapes = chunk_shapes(obj.volume.as_ref(), IVec3::ZERO, dims, 8, &mass_fn, 1).shapes;
                    physics.attach_voxel_shapes(
                        h,
                        obj.id,
                        &shapes,
                        DVec3::ZERO,
                        DQuat::IDENTITY,
                        false,
                        true,
                    );
                    physics.contacts.ensure_points(
                        h,
                        obj.revision,
                        &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [dims.x, dims.y, dims.z], false)],
                        false,
                        true,
                        true,
                    );
                    obj.body = Some(h);
                    h
                }
            };
            if let Some(rb) = physics.bodies.get_mut(handle) {
                rb.apply_impulse(
                    Vector::new(impulse.x as f32, impulse.y as f32, impulse.z as f32),
                    true,
                );
            }
        }
        true
    }

    /// Revive a ragdoll actor back to animated walking at its current pelvis XZ position.
    pub fn revive(
        &mut self,
        actor_id: u32,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        physics: &mut PhysicsEngine,
        ground_y: f64,
    ) -> bool {
        let Some(actor) = self.list.iter_mut().find(|a| a.id == actor_id) else {
            return false;
        };
        let pelvis_pos = actor
            .parts
            .first()
            .and_then(|p| objects.get(p.object_id))
            .map(|o| o.position)
            .unwrap_or(actor.character.state.position);

        for part in &mut actor.parts {
            if let Some(jh) = part.joint_handle.take() {
                physics.impulse_joints.remove(jh, true);
                physics.half_turn_joints.retain(|ht| ht.handle != jh);
            }
            if !part.severed {
                if let Some(obj) = objects.get_mut(part.object_id) {
                    if let Some(h) = obj.body.take() {
                        physics.remove_body(h);
                    }
                    obj.mode = Mode::Kinematic;
                }
            }
        }
        actor.mode = ActorMode::Animated;
        actor.character.teleport(
            &mut physics.bodies,
            &physics.origin,
            DVec3::new(pelvis_pos.x, ground_y, pelvis_pos.z),
        );
        true
    }

    /// Step all animated actors and Phase 38 active-ragdoll joint drives.
    pub(crate) fn step(
        &mut self,
        dt: f64,
        camera_pos: DVec3,
        objects: &mut SlotMap<ObjectId, VoxelObject>,
        static_matter: &StaticMatter,
        still: &StaticMatter,
        physics: &mut PhysicsEngine,
    ) {
        let mut driven: Vec<DrivenJoint> = Vec::new();
        let mut uprights: Vec<UprightPull> = Vec::new();
        let mut adjacency: FxHashMap<RigidBodyHandle, Vec<JointEdge>> = FxHashMap::default();

        for actor in &mut self.list {
            match actor.mode {
                ActorMode::Animated | ActorMode::Far => {
                    let dist = (actor.character.state.position - camera_pos).length();
                    let is_far = dist > ACTOR_FAR_DIST_M;
                    actor.mode = if is_far {
                        ActorMode::Far
                    } else {
                        ActorMode::Animated
                    };
                    actor.character.far = is_far;

                    let move_len = actor.walk_dir[0].hypot(actor.walk_dir[1]);
                    if move_len > 1e-4 {
                        actor.yaw = actor.walk_dir[0].atan2(actor.walk_dir[1]);
                    }
                    actor.character.state.input = WalkerInput {
                        move_xz: actor.walk_dir,
                        speed: actor.walk_speed,
                        jump: false,
                        seq: None,
                        step: None,
                    };
                    let mut q = StaticWalkerQueries::new(static_matter, still, physics);
                    walk_step(&mut actor.character.state, &mut q, dt);
                    actor
                        .character
                        .sync_kinematic(&mut physics.bodies, &physics.origin);

                    let horiz_speed = move_len.min(1.0) * actor.walk_speed;
                    actor.gait_phase += dt * (2.5 + horiz_speed * 2.2);

                    let poses = evaluate_walk_poses(
                        &actor.model,
                        actor.character.state.position,
                        actor.yaw,
                        actor.gait_phase,
                        horiz_speed,
                    );
                    for (i, part) in actor.parts.iter().enumerate() {
                        if part.severed {
                            continue;
                        }
                        if let Some(obj) = objects.get_mut(part.object_id) {
                            obj.position = poses[i].0;
                            obj.rotation = poses[i].1;
                        }
                    }
                }
                ActorMode::LimpRagdoll => {
                    actor.ragdoll_age_s += dt;
                }
                ActorMode::ActiveRagdoll => {
                    actor.ragdoll_age_s += dt;
                    let mut group_bodies: Vec<RigidBodyHandle> = Vec::new();
                    for part in &actor.parts {
                        if !part.severed {
                            if let Some(h) = objects.get(part.object_id).and_then(|o| o.body) {
                                group_bodies.push(h);
                            }
                        }
                    }

                    for (i, part) in actor.parts.iter().enumerate() {
                        if part.severed {
                            continue;
                        }
                        let Some(hc) = objects.get(part.object_id).and_then(|o| o.body) else {
                            continue;
                        };
                        let def = &actor.model.parts[i];
                        if let (Some(p_idx), Some(jh)) = (part.parent_part, part.joint_handle) {
                            if let Some(hp) = objects
                                .get(actor.parts[p_idx].object_id)
                                .and_then(|o| o.body)
                            {
                                adjacency.entry(hp).or_default().push(JointEdge {
                                    other: hc,
                                    joint: jh,
                                });
                                adjacency.entry(hc).or_default().push(JointEdge {
                                    other: hp,
                                    joint: jh,
                                });
                                let hinge = match def.joint {
                                    Some(ModelJointKind::Hinge { axis, .. }) => Some(axis),
                                    _ => None,
                                };
                                driven.push(DrivenJoint {
                                    handle: jh,
                                    body_a: hp,
                                    body_b: hc,
                                    anchor_a: def.parent_anchor,
                                    frame_a: DQuat::IDENTITY,
                                    frame_b: DQuat::IDENTITY,
                                    zero: DQuat::IDENTITY,
                                    aim: DQuat::IDENTITY,
                                    hinge,
                                    stiffness: def.stiffness,
                                    damping: def.damping,
                                });
                            }
                        } else if def.upright > 0.0 && !group_bodies.is_empty() {
                            uprights.push(UprightPull {
                                part: hc,
                                frame: DQuat::IDENTITY,
                                bodies: group_bodies.clone(),
                                stiffness: def.upright,
                                damping: 14.0,
                            });
                        }
                    }
                }
            }
        }

        if !driven.is_empty() || !uprights.is_empty() {
            physics.run_joint_drives(&driven, &uprights, &adjacency, dt, None);
        }
    }
}
