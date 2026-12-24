//! Optional responses of dynamic bodies to walking capsules.
use glam::DVec3;
use rapier3d::parry::{query::ShapeCastOptions, shape::Capsule};
use rapier3d::prelude::{Collider, Group, Pose, QueryFilter, RigidBodyHandle, RigidBodySet, Rotation, Vector};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{Character, ObjectId, PhysicsEngine, WalkerState};

/// Walking capsules are the only engine shapes with this sole membership.
/// All other shapes keep their usual groups and still meet each other and the voxel proxies.
pub(crate) const WALKER: Group = Group::GROUP_32;

/// How a dynamic body responds to ordinary horizontal walking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WalkerResponse {
    /// The kinematic capsule can push the body.
    #[default]
    Push,
    /// Walk through this body. It still meets other bodies and the ground.
    Ignore,
    /// Stop the walk at the body. The body remains dynamic and can strike the capsule.
    Block,
}

/// A closing contact with a solver impulse in the last step. Speeds are sampled before the solver changes them.
#[derive(Clone, Copy, Debug)]
pub struct WalkerImpact {
    /// Solver contact point in world metres.
    pub point: DVec3,
    /// Unit normal from the dynamic body toward the walker.
    pub normal: DVec3,
    /// Body speed at this point along the normal, including rotation (m/s).
    pub normal_speed: f64,
    /// Same projection relative to the moving capsule (m/s).
    pub closing_speed: f64,
    /// Normal impulse at this point (N s).
    pub impulse: f64,
}

#[derive(Default)]
pub(crate) struct WalkerBodies {
    ignored: FxHashSet<RigidBodyHandle>,
    /// Met by their cells, which the world asks for itself ([`PhysicsEngine::set_walker_by_cells`]), not by their shapes.
    by_cells: FxHashSet<RigidBodyHandle>,
    blocking: FxHashMap<RigidBodyHandle, Option<Motion>>,
}

struct Motion {
    centre: Vector,
    linear: Vector,
    angular: Vector,
}

impl WalkerBodies {
    pub fn remove(&mut self, body: RigidBodyHandle) {
        self.ignored.remove(&body);
        self.by_cells.remove(&body);
        self.blocking.remove(&body);
    }

    /// Whether the shapes of a body let the walkers through.
    pub fn through(&self, body: RigidBodyHandle) -> bool {
        self.ignored.contains(&body) || self.by_cells.contains(&body)
    }

    pub fn before_solve(&mut self, bodies: &RigidBodySet) {
        for (&handle, before) in &mut self.blocking {
            *before =
                bodies.get(handle).filter(|b| !b.is_sleeping()).map(|b| Motion { centre: b.center_of_mass(), linear: b.linvel(), angular: b.angvel() });
        }
    }
}

impl PhysicsEngine {
    /// Set the response of this live dynamic body, including all its voxel shapes. Returns false for a missing or non-dynamic body.
    /// The choice survives a voxel shape rebuild and ends when the body is removed.
    pub fn set_walker_response(&mut self, body: RigidBodyHandle, response: WalkerResponse) -> bool {
        if self.bodies.get(body).is_none_or(|b| !b.is_dynamic()) {
            return false;
        }
        let before = self.walker_bodies.through(body);
        match response {
            WalkerResponse::Push => self.walker_bodies.remove(body),
            WalkerResponse::Ignore => {
                self.walker_bodies.remove(body);
                self.walker_bodies.ignored.insert(body);
            }
            WalkerResponse::Block => {
                self.walker_bodies.ignored.remove(&body);
                self.walker_bodies.blocking.entry(body).or_default();
            }
        }
        self.let_walkers(body, before);
        true
    }

    /// The shapes of `body` told again whether they let the walkers through, where they did so (`before`) or not.
    fn let_walkers(&mut self, body: RigidBodyHandle, before: bool) {
        let through = self.walker_bodies.through(body);
        let Some(rb) = self.bodies.get(body).filter(|_| through != before) else { return };
        for &handle in rb.colliders() {
            let col = &mut self.colliders[handle];
            let mut groups = col.collision_groups();
            groups.filter.set(WALKER, !through);
            col.set_collision_groups(groups);
        }
    }

    /// The bodies marked `Block`, the object of each.
    pub fn blocking_bodies(&self) -> impl Iterator<Item = (RigidBodyHandle, ObjectId)> + '_ {
        self.walker_bodies.blocking.keys().filter_map(|&h| Some((h, *self.collider_objects.get(self.bodies.get(h)?.colliders().first()?)?)))
    }

    /// A body marked `Block` met by its cells, which who steps the walkers asks for among what stands (the world's own steps do), and no more by its shapes: they neither stop
    /// a walker, nor push it, nor bear on it. `false`: by its shapes again.
    pub fn set_walker_by_cells(&mut self, body: RigidBodyHandle, on: bool) {
        if on == self.walker_bodies.by_cells.contains(&body) || (on && !self.walker_bodies.blocking.contains_key(&body)) {
            return;
        }
        let before = self.walker_bodies.through(body);
        if on {
            self.walker_bodies.by_cells.insert(body);
        } else {
            self.walker_bodies.by_cells.remove(&body);
        }
        self.let_walkers(body, before);
    }

    /// Whether a shape of `body` is where a walker is.
    pub fn over_walker(&self, body: RigidBodyHandle) -> bool {
        let Some(rb) = self.bodies.get(body) else { return false };
        let walker = |_, c: &Collider| c.collision_groups().memberships == WALKER;
        let query = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default().exclude_sensors().predicate(&walker),
        );
        rb.colliders().iter().any(|&h| self.colliders.get(h).is_some_and(|c| query.intersect_shape(*c.position(), c.shape()).next().is_some()))
    }

    /// Limit a horizontal step along X or Z against the bodies marked for blocking. Used by the world's walker queries.
    pub fn walker_displacement(&self, walker: &WalkerState, axis: usize, d: f64) -> f64 {
        if self.walker_bodies.blocking.is_empty() || d == 0.0 || !matches!(axis, 0 | 2) {
            return d;
        }
        let blocks = |_, c: &Collider| c.parent().is_some_and(|b| self.walker_bodies.blocking.contains_key(&b) && !self.walker_bodies.by_cells.contains(&b));
        let query = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default().exclude_sensors().predicate(&blocks),
        );
        let h = walker.height * 0.5;
        let capsule = Capsule::new_y((h - walker.radius) as f32, walker.radius as f32);
        let at = Pose::from_parts(self.origin.world_to_rapier(walker.position + DVec3::Y * h), Rotation::IDENTITY);
        let mut motion = Vector::ZERO;
        motion[axis] = d as f32;
        // A small gap keeps solver roundoff from waking the body. The walker can always back away.
        let options = ShapeCastOptions { max_time_of_impact: 1.0, target_distance: 0.003, stop_at_penetration: false, ..Default::default() };
        query.cast_shape(&at, motion, &capsule, options).map_or(d, |(_, hit)| d * hit.time_of_impact as f64)
    }

    /// The strongest incoming hit on this walker by a body marked `Block` in the last physics step.
    /// A nearby shape, a resting touch or a walker moving into a stationary body gives no hit.
    pub fn walker_impact(&self, walker: &Character, body: RigidBodyHandle) -> Option<WalkerImpact> {
        let source = self.walker_bodies.blocking.get(&body)?.as_ref()?;
        let walking = self.bodies.get(walker.body)?.linvel();
        let mut best: Option<WalkerImpact> = None;
        for pair in self.narrow_phase.contact_pairs_with(walker.collider) {
            let first = pair.collider2 == walker.collider;
            let other = if first { pair.collider1 } else { pair.collider2 };
            if self.colliders.get(other).and_then(Collider::parent) != Some(body) {
                continue;
            }
            for m in pair.solver_manifolds() {
                let n = if first { m.data.normal } else { -m.data.normal };
                for pt in &m.points {
                    if pt.data.impulse <= 0.0 {
                        continue;
                    }
                    // Rapier freezes these world-space lever arms at contact generation.
                    let arm = if first { pt.data.solver_dp1 } else { pt.data.solver_dp2 };
                    let speed = (source.linear + source.angular.cross(arm)).dot(n);
                    let closing = speed - walking.dot(n);
                    if speed <= 0.0 || closing <= 0.0 || pt.dist > closing * self.params.dt + 1e-4 {
                        continue;
                    }
                    if best.is_none_or(|hit| hit.closing_speed < closing as f64) {
                        best = Some(WalkerImpact {
                            point: self.origin.rapier_to_world(source.centre + arm),
                            normal: DVec3::new(n.x as f64, n.y as f64, n.z as f64),
                            normal_speed: speed as f64,
                            closing_speed: closing as f64,
                            impulse: pt.data.impulse as f64,
                        });
                    }
                }
            }
        }
        best
    }
}
