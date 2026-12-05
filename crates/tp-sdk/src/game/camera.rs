//! The player's camera ([`CameraRig`]): in the first person at a character's eyes, in the third behind it over its shoulder (the demo's
//! `player.json` camera: 2.8 m back, 1.42 m up, 0.42 m to the right), or chasing a vehicle; pulled in before what stands between it and
//! what it follows, eased back out.

use glam::DVec3;
use tp_world::VoxelWorld;

use super::input::View;

/// First or third person.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewMode {
    FirstPerson,
    #[default]
    ThirdPerson,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraRig {
    pub mode: ViewMode,
    /// The eyes over the feet in the first person (m), and how far before the head the eye is (out of the character's own head).
    pub eye_height: f64,
    pub eye_ahead: f64,
    /// The third person: how far back, how high over the feet, how far right of the head (m).
    pub distance: f64,
    pub height: f64,
    pub shoulder: f64,
    /// The distance held now (m): in at once before an obstacle, back out over a quarter of a second.
    held: Option<f64>,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self { mode: ViewMode::ThirdPerson, eye_height: 1.6, eye_ahead: 0.22, distance: 2.8, height: 1.42, shoulder: 0.42, held: None }
    }
}

impl CameraRig {
    /// The view of a character whose feet are at `feet`, the player looking along `yaw` and `pitch` (radians, [`View`]'s), `dt` s after
    /// the last.
    pub fn view(&mut self, world: &VoxelWorld, feet: DVec3, yaw: f64, pitch: f64, dt: f64) -> View {
        let (s, c) = yaw.sin_cos();
        let (ahead, right) = (DVec3::new(s, 0.0, -c), DVec3::new(c, 0.0, s));
        match self.mode {
            ViewMode::FirstPerson => {
                self.held = None;
                View { eye: feet + DVec3::Y * self.eye_height + ahead * self.eye_ahead, yaw, pitch }
            }
            ViewMode::ThirdPerson => {
                let head = feet + DVec3::Y * self.height + right * self.shoulder;
                self.around(world, head, self.distance, yaw, pitch, dt)
            }
        }
    }

    /// A vehicle's chase view: `distance` m back from `target` along the player's view.
    pub fn chase(&mut self, world: &VoxelWorld, target: DVec3, distance: f64, yaw: f64, pitch: f64, dt: f64) -> View {
        self.around(world, target + DVec3::Y * 0.6, distance, yaw, pitch, dt)
    }

    /// The eye `distance` m back from `from` along the view, nearer when something stands between (20 cm before it, 30 cm at least).
    fn around(&mut self, world: &VoxelWorld, from: DVec3, distance: f64, yaw: f64, pitch: f64, dt: f64) -> View {
        let view = View { eye: from, yaw, pitch };
        let back = -view.forward();
        let room = world.raycast(from, back, distance).map_or(distance, |h| (h.distance_m - 0.2).max(0.3));
        let held = match self.held {
            Some(h) if room > h => h + (room - h) * (dt * 4.0).min(1.0),
            _ => room,
        };
        self.held = Some(held);
        View { eye: from + back * held, yaw, pitch }
    }
}
