//! Object coordinate frames and pose composition (Phase 21 SDK — `frames.ts` parity).

use tp_math::{DQuat, DVec3, yaw_dquat};

/// Position (metres) and orientation quaternion (`DQuat`) of an object frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub position: [f64; 3],
    pub rotation: DQuat,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: DQuat::IDENTITY,
        }
    }
}

impl Pose {
    #[inline]
    pub fn new(position: [f64; 3], rotation: DQuat) -> Self {
        Self { position, rotation }
    }

    #[inline]
    pub fn local_to_world(&self, local: [f64; 3]) -> [f64; 3] {
        let r = self.rotation * DVec3::from_array(local);
        [
            self.position[0] + r.x,
            self.position[1] + r.y,
            self.position[2] + r.z,
        ]
    }

    #[inline]
    pub fn world_to_local(&self, world: [f64; 3]) -> [f64; 3] {
        let d = DVec3::new(
            world[0] - self.position[0],
            world[1] - self.position[1],
            world[2] - self.position[2],
        );
        let r = self.rotation.inverse() * d;
        [r.x, r.y, r.z]
    }

    #[inline]
    pub fn direction_to_world(&self, dir: [f64; 3]) -> [f64; 3] {
        let r = self.rotation * DVec3::from_array(dir);
        [r.x, r.y, r.z]
    }

    #[inline]
    pub fn direction_to_local(&self, dir: [f64; 3]) -> [f64; 3] {
        let r = self.rotation.inverse() * DVec3::from_array(dir);
        [r.x, r.y, r.z]
    }
}

/// Pose of `b` expressed in `a`'s frame.
#[inline]
pub fn relative_pose(a: &Pose, b: &Pose) -> Pose {
    Pose {
        position: a.world_to_local(b.position),
        rotation: a.rotation.inverse() * b.rotation,
    }
}

/// Compose pose `b` inside frame `a`.
#[inline]
pub fn compose_pose(a: &Pose, b: &Pose) -> Pose {
    Pose {
        position: a.local_to_world(b.position),
        rotation: a.rotation * b.rotation,
    }
}

/// Yaw rotation quaternion around `+Y` (degrees).
#[inline]
pub fn yaw(degrees: f64) -> DQuat {
    yaw_dquat(degrees)
}
