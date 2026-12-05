//! What a player asks for ([`Controls`]) and where a camera looks from ([`View`]): plain values the game's host fills from its own
//! devices (keys, a gamepad, a bot) and reads back to place its camera. No window types here.

use glam::DVec3;

/// What the player asks for at a moment: its motion keys as axes, its buttons as held, and the heading and pitch of its view (radians,
/// as [`View`]'s). Held buttons are levels; a controller finds their presses itself.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Controls {
    /// Forward (+1) or back (−1).
    pub forward: f64,
    /// Right (+1) or left (−1).
    pub right: f64,
    /// Space: a character jumps, a vehicle brakes.
    pub jump: bool,
    /// Shift: a character sprints, a plane's throttle goes up.
    pub sprint: bool,
    /// Ctrl: a character walks, a plane's throttle goes down.
    pub slow: bool,
    /// C: a character crouches (its walking capsule 1.1 m high, at a walk).
    pub crouch: bool,
    /// The view's heading (0 looks along −z, π/2 along +x) and pitch (0 level, up positive).
    pub yaw: f64,
    pub pitch: f64,
}

impl Controls {
    /// The motion asked for, on the ground: a world direction (x, z) of length 1 at most, from the axes turned by the view's heading.
    pub fn ground_motion(&self) -> [f64; 2] {
        let (s, c) = self.yaw.sin_cos();
        // (forward (sin yaw, −cos yaw), right (cos yaw, sin yaw): the renderer camera's)
        let x = s * self.forward + c * self.right;
        let z = -c * self.forward + s * self.right;
        let l = (x * x + z * z).sqrt();
        if l > 1.0 { [x / l, z / l] } else { [x, z] }
    }
}

/// Where a camera stands and looks: its eye (world m), heading and pitch (radians: heading 0 looks along −z, π/2 along +x; pitch 0
/// level, up positive), as `tp_render::Camera` takes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub eye: DVec3,
    pub yaw: f64,
    pub pitch: f64,
}

impl View {
    /// The unit vector it looks along.
    pub fn forward(&self) -> DVec3 {
        let cp = self.pitch.cos();
        DVec3::new(self.yaw.sin() * cp, self.pitch.sin(), -self.yaw.cos() * cp)
    }
}

/// The heading (radians, a view's) of a horizontal direction.
pub fn yaw_of(d: DVec3) -> f64 {
    d.x.atan2(-d.z)
}
