//! A soft object's carrier (`physics-world.ts`: `addObject` for SOFT, `rebuildSoftColliders`, the soft step before the rigid one): one
//! dynamic body at the object's pose, its colliders the lattice's node boxes (each with its voxels' exact mass and centre of mass), its
//! static contacts read as any body's (`VoxelContacts`' points over the node boxes). Each step the lattice (`tp_physics::SoftBody`)
//! steps on the carrier as it is and on the contact impulses of its node colliders from the last rigid step, and its colliders follow
//! it; after the rigid step the object takes the carrier's pose.

use glam::{DQuat, DVec3, IVec3};
use rapier3d::prelude::{ColliderBuilder, ColliderHandle, MassProperties, Pose, Rotation, Vector};
use tp_physics::{BodyKind, ObjectId, PhysicsEngine, SoftBody, SoftCarrier, SoftContacts, SoftManifold};
use tp_voxel::Shape;

use crate::object::Mode;
use crate::world::VoxelWorld;


/// The node colliders' contacts as Rapier's narrow phase holds them after the last step (`contactPairsWith`, `contactPair`).
struct RapierContacts<'a> {
    physics: &'a PhysicsEngine,
    colliders: Vec<Option<ColliderHandle>>,
}

impl SoftContacts for RapierContacts<'_> {
    fn each(&self, node: usize, f: &mut dyn FnMut(i64, &SoftManifold)) {
        let Some(Some(me)) = self.colliders.get(node).copied() else { return };
        let p = self.physics;
        for pair in p.narrow_phase.contact_pairs_with(me) {
            let flipped = pair.collider1 != me;
            let other = if flipped { pair.collider1 } else { pair.collider2 };
            // (what it touches: its body, or the collider alone)
            let key = match p.colliders.get(other).and_then(|c| c.parent()) {
                Some(b) => i64::from(b.into_raw_parts().0),
                None => -1 - i64::from(other.into_raw_parts().0),
            };
            // (a solver contact's point: its manifold contact's, on the first collider, in the world)
            let first = p.colliders.get(pair.collider1).map(|c| *c.position());
            for m in pair.manifolds() {
                let n = m.data.normal;
                let points = m
                    .data
                    .solver_contacts
                    .iter()
                    .filter_map(|sc| {
                        let tp = m.points.get((sc.contact_id[0] & 0x7fff_ffff) as usize)?;
                        let pose = first?;
                        Some(p.origin.rapier_to_world(pose.rotation * tp.local_p1 + pose.translation))
                    })
                    .collect();
                let manifold = SoftManifold {
                    points,
                    impulses: m.points.iter().map(|c| f64::from(c.data.impulse)).collect(),
                    normal: DVec3::new(f64::from(n.x), f64::from(n.y), f64::from(n.z)),
                    flipped,
                };
                f(key, &manifold);
            }
        }
    }
}

impl VoxelWorld {
    /// A soft object's carrier body and node colliders (`addObject`, `rebuildSoftColliders`).
    pub(crate) fn attach_soft_carrier(&mut self, oid: ObjectId) {
        let Some(o) = self.objects.get(oid) else { return };
        let Some(soft) = o.soft.as_ref() else { return };
        if o.body.is_some() {
            return;
        }
        let restitution = self.palette.material(soft.matter).and_then(|m| m.restitution).unwrap_or(0.0) as f32;
        let (pos, rot, vel, spin) = (o.position, o.rotation, o.velocity, o.angular_velocity);
        let body = self.physics.insert_body(BodyKind::Dynamic, pos, rot, vel, spin, o.linear_damping, o.angular_damping);
        let mut handles = Vec::with_capacity(soft.nodes.len());
        let mut shapes = Vec::new();
        for n in &soft.nodes {
            if n.mass <= 0.0 {
                handles.push(None);
                continue;
            }
            let half = ((n.max - n.min) * 0.5).max(DVec3::splat(0.002));
            let center = n.p + SoftBody::collider_offset(n);
            let mid = (n.min + n.max) * 0.5;
            let com = n.com - mid;
            let inertia = DVec3::new(
                n.mass * (half.y * half.y + half.z * half.z) / 3.0,
                n.mass * (half.z * half.z + half.x * half.x) / 3.0,
                n.mass * (half.x * half.x + half.y * half.y) / 3.0,
            );
            let mp = MassProperties::with_principal_inertia_frame(
                Vector::new(com.x as f32, com.y as f32, com.z as f32),
                n.mass as f32,
                Vector::new(inertia.x as f32, inertia.y as f32, inertia.z as f32),
                Rotation::IDENTITY,
            );
            let c = ColliderBuilder::cuboid(half.x as f32, half.y as f32, half.z as f32)
                .position(Pose::from_parts(Vector::new(center.x as f32, center.y as f32, center.z as f32), Rotation::IDENTITY))
                .mass_properties(mp)
                .friction(0.65)
                .restitution(restitution)
                .build();
            let h = self.physics.colliders.insert_with_parent(c, body, &mut self.physics.bodies);
            self.physics.collider_objects.insert(h, oid);
            handles.push(Some(h));
            let v = |x: DVec3| IVec3::new((x.x * 100.0).round() as i32, (x.y * 100.0).round() as i32, (x.z * 100.0).round() as i32);
            shapes.push(Shape { min: v(n.min), max: v(n.max), mass: n.mass, com: n.com, inertia });
        }
        if let Some(rb) = self.physics.bodies.get_mut(body) {
            rb.recompute_mass_properties_from_colliders(&self.physics.colliders);
        }
        let dims = o.volume.dims;
        // (its static contacts as any body's: points over its node boxes)
        self.physics.contacts.ensure_points(body, o.revision, &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [dims.x, dims.y, dims.z], false)], false, false, true);
        if let Some(o) = self.objects.get_mut(oid) {
            o.body = Some(body);
            let revision = o.revision;
            if let Some(s) = o.soft.as_mut() {
                s.made_of = revision;
                for (n, h) in s.nodes.iter_mut().zip(handles) {
                    n.collider = h;
                    n.placed = None;
                }
                s.topology_changed();
            }
        }
    }

    /// A soft object whose cells changed (`rebuildSoftColliders`): its masses read again, its carrier made again with its nodes' boxes, its
    /// deformation and its velocities kept; gone when no cell is left.
    fn remake_soft(&mut self, oid: ObjectId) {
        let density = self.density_lut;
        let Some(o) = self.objects.get_mut(oid) else { return };
        if o.volume.solid_count == 0 {
            self.remove_object(oid);
            return;
        }
        let volume = std::sync::Arc::clone(&o.volume);
        let Some(s) = o.soft.as_mut() else { return };
        s.update_mass(&volume, &density);
        if let Some(h) = o.body.take() {
            if let Some((p, q, v, w, _)) = self.physics.body_pose(h) {
                (o.position, o.rotation, o.velocity, o.angular_velocity) = (p, q, v, w);
            }
            self.physics.remove_body(h);
        }
        self.attach_soft_carrier(oid);
        let body = self.objects.get(oid).and_then(|o| o.body);
        for g in self.physics.grabs.values_mut().filter(|g| g.object == oid) {
            if let Some(b) = body {
                g.body = b;
            }
        }
    }

    /// An impulse on soft matter at `point` (world): it dents there besides moving (`applyImpulse`'s `dent`: a blow, not a grab).
    pub(crate) fn kick_soft(&mut self, oid: ObjectId, point: DVec3, impulse: DVec3) {
        let Some(o) = self.objects.get_mut(oid) else { return };
        let inv = o.rotation.conjugate();
        let (p, j) = (inv * (point - o.position), inv * impulse);
        if let Some(s) = o.soft.as_mut() {
            s.kick(p, j);
            s.sleeping = false;
        }
    }

    /// The soft objects and their revisions (what a command edits of them: [`Self::cut_softs`]).
    pub(crate) fn soft_revisions(&self) -> Vec<(ObjectId, u64)> {
        self.objects.iter().filter(|(_, o)| o.soft.is_some()).map(|(id, o)| (id, o.revision)).collect()
    }

    /// The links of the soft objects of `before` whose cells went in the ball of `radius` m at `center` cut where it crosses them (`cut`).
    pub(crate) fn cut_softs(&mut self, before: &[(ObjectId, u64)], center: DVec3, radius: f64) {
        for &(oid, revision) in before {
            let Some(o) = self.objects.get_mut(oid).filter(|o| o.revision != revision) else { continue };
            let local = o.rotation.conjugate() * (center - o.position);
            if let Some(s) = o.soft.as_mut() {
                s.cut(local, radius);
            }
        }
    }

    /// The soft lattices stepped before the rigid step (`SoftBody.step` on each soft object with a carrier): their colliders moved,
    /// their carriers woken when grabbed.
    pub(crate) fn step_soft_lattices(&mut self, dt: f64) {
        let soft: Vec<ObjectId> = self.objects.iter().filter(|(_, o)| o.mode == Mode::Soft && o.soft.is_some() && o.body.is_some()).map(|(id, _)| id).collect();
        for oid in soft {
            if self.objects.get(oid).is_some_and(|o| o.soft.as_ref().is_some_and(|s| s.made_of != o.revision)) {
                self.remake_soft(oid);
            }
            let Some(o) = self.objects.get_mut(oid) else { continue };
            // (held: its node nearest the hand pulled where the hand goes; let go: free)
            let held = self.physics.grabs.values().find(|g| g.object == oid).map(|g| o.rotation.conjugate() * (g.target_world - o.position));
            if let Some(s) = o.soft.as_mut() {
                match (held, s.grab.as_mut()) {
                    (Some(to), Some(g)) => g.1 = to,
                    (None, Some(_)) => s.grab = None,
                    _ => {}
                }
            }
            let (Some(body), Some(s)) = (o.body, o.soft.as_mut()) else { continue };
            let Some((pos, rot, lv, _av, sleeping)) = self.physics.body_pose(body) else { continue };
            let carrier = SoftCarrier { velocity: lv, rotation: [rot.x, rot.y, rot.z, rot.w], translation: pos, sleeping };
            // (its carrier put to sleep by the rest watchdog: its lattice's ringing stopped with it, `settle`)
            if sleeping && !s.sleeping && held.is_none() {
                s.nodes.iter_mut().for_each(|n| n.w = DVec3::ZERO);
            }
            let mat = self.palette.material(s.matter);
            let compliance = mat.and_then(|m| m.shape_compliance).unwrap_or(1e-3);
            let zeta = mat.and_then(|m| m.damping_ratio).unwrap_or(0.3);
            let contacts = RapierContacts { physics: &self.physics, colliders: s.nodes.iter().map(|n| n.collider).collect() };
            let out = s.step(dt, &carrier, &contacts, compliance, zeta);
            for (i, t) in out.moves {
                if let Some(c) = s.nodes[i].collider.and_then(|h| self.physics.colliders.get_mut(h)) {
                    c.set_translation_wrt_parent(Vector::new(t.x as f32, t.y as f32, t.z as f32));
                }
            }
            if out.wake {
                if let Some(rb) = self.physics.bodies.get_mut(body) {
                    rb.wake_up(true);
                }
            }
        }
    }
}
