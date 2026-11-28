//! Floating-origin transform for in-process `f32` `rapier3d` simulation over 14+ km `f64` worlds.
//!
//! Whenever the active simulation focus drifts more than [`SHIFT_THRESHOLD`] (512 m) from the
//! current integer-block physics origin, the origin snaps by exact multiples of [`SHIFT_STEP`]
//! (64 m = 100 terrain columns). All rigid bodies in `rapier3d` are translated in place by the
//! opposite delta so that physics at 14 km enjoys identical 1 cm `f32` precision to `(0, 0, 0)`.

use glam::{DVec3, Vec3};
use rapier3d::prelude::{ColliderSet, RigidBodySet, Vector};

/// Integer-block origin shift increment (metres). Exact multiple of `0.64 m` (100 columns).
pub const SHIFT_STEP: f64 = 64.0;
/// Distance from current physics origin beyond which a shift is triggered (metres).
pub const SHIFT_THRESHOLD: f64 = 512.0;

/// Floating-origin frame shared between `f64` world coordinates and `f32` Rapier local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatingOrigin {
    /// Current physics origin in world metres (always an exact integer multiple of `SHIFT_STEP`).
    pub origin: DVec3,
    /// Number of shifts performed since creation (diagnostics & tests).
    pub shifts: u64,
}

impl Default for FloatingOrigin {
    fn default() -> Self {
        Self::new(DVec3::ZERO)
    }
}

impl FloatingOrigin {
    pub fn new(initial_focus: DVec3) -> Self {
        Self {
            origin: Self::snap(initial_focus),
            shifts: 0,
        }
    }

    #[inline]
    pub fn snap(pos: DVec3) -> DVec3 {
        DVec3::new(
            (pos.x / SHIFT_STEP).round() * SHIFT_STEP,
            (pos.y / SHIFT_STEP).round() * SHIFT_STEP,
            (pos.z / SHIFT_STEP).round() * SHIFT_STEP,
        )
    }

    /// Convert a world-space `f64` position into Rapier's local `f32` space.
    #[inline]
    pub fn world_to_local(&self, world: DVec3) -> Vec3 {
        let d = world - self.origin;
        Vec3::new(d.x as f32, d.y as f32, d.z as f32)
    }

    /// Convert a world-space `f64` position into Rapier's `Vector` (`glamx::Vec3`).
    #[inline]
    pub fn world_to_rapier(&self, world: DVec3) -> Vector {
        let d = world - self.origin;
        Vector::new(d.x as f32, d.y as f32, d.z as f32)
    }

    /// Convert a Rapier local `f32` position back to world-space `f64`.
    #[inline]
    pub fn local_to_world(&self, local: Vec3) -> DVec3 {
        self.origin + DVec3::new(local.x as f64, local.y as f64, local.z as f64)
    }

    /// Convert a Rapier `Vector` back to world-space `f64`.
    #[inline]
    pub fn rapier_to_world(&self, local: Vector) -> DVec3 {
        self.origin + DVec3::new(local.x as f64, local.y as f64, local.z as f64)
    }

    /// If `focus` is farther than [`SHIFT_THRESHOLD`] from `self.origin`, snap the origin to the
    /// nearest [`SHIFT_STEP`] grid point and translate every body in `bodies` accordingly.
    ///
    /// Returns `Some(delta)` where `delta = new_origin - old_origin` if a shift happened.
    pub fn recenter_if_needed(
        &mut self,
        focus: DVec3,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
    ) -> Option<DVec3> {
        let diff = focus - self.origin;
        if diff.x.abs() <= SHIFT_THRESHOLD
            && diff.y.abs() <= SHIFT_THRESHOLD
            && diff.z.abs() <= SHIFT_THRESHOLD
        {
            return None;
        }
        let target = Self::snap(focus);
        let delta = target - self.origin;
        if delta == DVec3::ZERO {
            return None;
        }
        let shift = Vector::new(-delta.x as f32, -delta.y as f32, -delta.z as f32);
        for (_, body) in bodies.iter_mut() {
            let p = body.translation();
            body.set_translation(p + shift, false);
        }
        for (_, col) in colliders.iter_mut() {
            if col.parent().is_none() {
                let p = col.translation();
                col.set_translation(p + shift);
            }
        }
        self.origin = target;
        self.shifts += 1;
        Some(delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::prelude::{ColliderBuilder, RigidBodyBuilder};

    #[test]
    fn floating_origin_shifts_at_14km_preserving_precision() {
        let mut fo = FloatingOrigin::new(DVec3::ZERO);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();

        let far = DVec3::new(14_012.34, 128.56, -7_004.78);
        let h = bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(fo.world_to_rapier(far))
                .build(),
        );
        colliders.insert_with_parent(ColliderBuilder::cuboid(0.5, 0.5, 0.5).build(), h, &mut bodies);

        let delta = fo.recenter_if_needed(far, &mut bodies, &mut colliders);
        assert!(delta.is_some());
        assert_eq!(fo.shifts, 1);
        assert!((fo.origin.x % SHIFT_STEP).abs() < 1e-12);
        assert!((fo.origin.z % SHIFT_STEP).abs() < 1e-12);

        let local = bodies[h].translation();
        assert!(local.x.abs() <= SHIFT_STEP as f32);
        assert!(local.z.abs() <= SHIFT_STEP as f32);

        // Writing a 1 cm offset at 14 km stays exact within < 1e-4 m in f32!
        let moved_world = far + DVec3::new(0.01, 0.0, -0.01);
        bodies[h].set_translation(fo.world_to_rapier(moved_world), true);
        let back = fo.rapier_to_world(bodies[h].translation());
        assert!((back - moved_world).length() < 1e-4);
    }
}
