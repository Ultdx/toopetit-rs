use crate::{Frame, Play};
use glam::DVec3;

#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub position: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub velocity: DVec3,
}
impl Default for Listener {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            forward: DVec3::NEG_Z,
            up: DVec3::Y,
            velocity: DVec3::ZERO,
        }
    }
}
fn valid(x: DVec3) -> bool {
    x.is_finite() && x.abs().max_element() < 1e30
}
impl Listener {
    pub(crate) fn valid(self) -> bool {
        valid(self.position)
            && valid(self.velocity)
            && valid(self.forward)
            && valid(self.up)
            && self.forward.cross(self.up).length_squared() > 1e-16
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub position: DVec3,
    pub velocity: DVec3,
    /// Distance in metres up to which source gain is preserved.
    pub near: f64,
    /// Distance in metres at and beyond which direct sound is silent.
    pub far: f64,
    /// Radial velocity scale. Zero disables Doppler.
    pub doppler: f32,
}

impl Emitter {
    pub fn new(position: DVec3, near: f64, far: f64) -> Self {
        Self {
            position,
            near,
            far,
            velocity: DVec3::ZERO,
            doppler: 1.0,
        }
    }
    pub(crate) fn valid(self) -> bool {
        valid(self.position)
            && valid(self.velocity)
            && self.near > 0.0
            && self.far > self.near
            && self.far < 1e30
            && (0.0..=4.0).contains(&self.doppler)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Route {
    pub gain: Frame,
    pub speed: f64,
    pub weight: f32,
}

impl Route {
    pub fn make(listener: Listener, right: DVec3, play: Play, mono: bool) -> Self {
        let mut pan = play.pan;
        let mut speed = play.pitch as f64;
        let mut weight = 1.0;
        if let Some(e) = play.emitter {
            let v = e.position - listener.position;
            let d = v.length();
            let dir = v.normalize_or_zero();
            pan = (pan + dir.dot(right) as f32).clamp(-1.0, 1.0);
            if d >= e.far {
                weight = 0.0;
            } else if d > e.near {
                weight = (e.near / d * ((e.far - d) / (e.far - e.near))) as f32;
            }
            // Positive radial velocity moves the emitter away, the listener closer.
            let shift = |v: DVec3| (343.0 + dir.dot(v) * e.doppler as f64).max(85.75);
            speed *= (shift(listener.velocity) / shift(e.velocity)).clamp(0.5, 2.0);
        }
        let gain = if mono || play.emitter.is_some() {
            [
                ((1.0 - pan) * 0.5).sqrt() * weight,
                ((1.0 + pan) * 0.5).sqrt() * weight,
            ]
        } else {
            [(1.0 - pan.max(0.0)) * weight, (1.0 + pan.min(0.0)) * weight]
        };
        Self {
            gain,
            speed,
            weight,
        }
    }
}
