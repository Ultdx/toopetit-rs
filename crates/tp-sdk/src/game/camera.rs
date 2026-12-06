//! The player's camera ([`CameraRig`]): in the first person at a character's eyes, in the third behind it over its shoulder (the demo's
//! `player.json` camera: 2.8 m back, 1.42 m up, 0.42 m to the right), or chasing a vehicle; pulled in before what stands between it and
//! what it follows, eased back out.

use glam::DVec3;
use tp_physics::ObjectId;
use tp_world::{VoxelWorld, WorldHitTarget};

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
    /// The view of character `character` whose feet are at `feet`, the player looking along `yaw` and `pitch` (radians, [`View`]'s),
    /// `dt` s after the last. The character's own parts never pull the camera in.
    pub fn view(&mut self, world: &VoxelWorld, character: &str, feet: DVec3, yaw: f64, pitch: f64, dt: f64) -> View {
        let (s, c) = yaw.sin_cos();
        let (ahead, right) = (DVec3::new(s, 0.0, -c), DVec3::new(c, 0.0, s));
        match self.mode {
            ViewMode::FirstPerson => {
                self.held = None;
                // (its eyes 10 cm under the top of its walking capsule when it crouches)
                let capsule = world.model_actors.list.iter().find(|a| a.id == character).and_then(|a| a.capsule);
                let eyes = capsule.map_or(self.eye_height, |c| (c[0] - 0.1).min(self.eye_height));
                View { eye: feet + DVec3::Y * eyes + ahead * self.eye_ahead, yaw, pitch }
            }
            ViewMode::ThirdPerson => {
                let head = feet + DVec3::Y * self.height + right * self.shoulder;
                let parts: Vec<ObjectId> = world.model_actors.list.iter().find(|a| a.id == character).map_or_else(Vec::new, |a| a.parts.clone());
                self.around(world, head, self.distance, yaw, pitch, dt, &parts)
            }
        }
    }

    /// Vehicle `object`'s view: in the third person its chase view, `distance` m back from `target` (its centre) along the player's view
    /// (the vehicle and its mounted parts never pull the camera in: the view starts inside it); in the first person over its front, 35 cm
    /// above its roof, a fifth of its length ahead of its centre, turned with it.
    #[allow(clippy::too_many_arguments)]
    pub fn chase(&mut self, world: &VoxelWorld, object: ObjectId, target: DVec3, distance: f64, yaw: f64, pitch: f64, dt: f64) -> View {
        if self.mode == ViewMode::FirstPerson {
            if let Some(o) = world.objects.get(object) {
                self.held = None;
                let d = o.volume.dims;
                let over = DVec3::new(0.0, d.y as f64 * 0.005 + 0.35, d.z as f64 * 0.002);
                return View { eye: target + o.rotation * over, yaw, pitch };
            }
        }
        // (the ray goes through the vehicle, its parts and those who ride it)
        let own = super::vehicle::with_riders(world, object);
        self.around(world, target + DVec3::Y * 0.6, distance, yaw, pitch, dt, &own)
    }

    /// The eye `distance` m back from `from` along the view, nearer when something other than `own` stands between (20 cm before it,
    /// 30 cm at least): the ray goes on through what is followed, from where it leaves the box of what it met (a ray cast from inside a
    /// body meets it at once: stepping 2 cm at a time, a chase view never got out of its vehicle, and backed into the ground); the
    /// static matter is cast alone, so the ground inside that box is not stepped over.
    #[allow(clippy::too_many_arguments)]
    fn around(&mut self, world: &VoxelWorld, from: DVec3, distance: f64, yaw: f64, pitch: f64, dt: f64, own: &[ObjectId]) -> View {
        let view = View { eye: from, yaw, pitch };
        let back = -view.forward();
        let mut room = distance;
        let mut t = 0.0;
        for _ in 0..16 {
            let Some(h) = world.raycast(from + back * t, back, distance - t) else { break };
            let mine = match h.target {
                WorldHitTarget::ActorPart(o) | WorldHitTarget::DynamicBody(o) | WorldHitTarget::StaticObject(o) => own.contains(&o).then_some(o),
                WorldHitTarget::Terrain { .. } => None,
            };
            let Some(o) = mine else {
                room = (t + h.distance_m - 0.2).max(0.3);
                break;
            };
            let out = world.objects.get(o).and_then(|o| {
                let (lo, hi) = o.world_aabb();
                leaves(lo, hi, from, back)
            });
            t = (t + h.distance_m + 0.02).max(out.map_or(0.0, |out| out + 0.01));
            if t >= distance {
                break;
            }
        }
        if let Some(t) = static_hit(world, from, back, distance, own) {
            room = room.min((t - 0.2).max(0.3));
        }
        let held = match self.held {
            Some(h) if room > h => h + (room - h) * (dt * 4.0).min(1.0),
            _ => room,
        };
        self.held = Some(held);
        View { eye: from + back * held, yaw, pitch }
    }
}

/// How far a ray meets the static matter (the terrain, static objects but `own`): `raycast` keeps the nearest of it and the dynamic
/// bodies, and a body the ray starts in is met at once, which hides it.
pub(super) fn static_hit(world: &VoxelWorld, from: DVec3, dir: DVec3, reach: f64, own: &[ObjectId]) -> Option<f64> {
    let end = from + dir * reach;
    let mut cursor = world.static_matter.cursor();
    cursor.prepare(from.min(end) - DVec3::splat(0.2), from.max(end) + DVec3::splat(0.2), true, |o| own.contains(&o), false);
    cursor.ray(from, dir, reach, false).map(|h| h.t)
}

/// Where a ray from `from` along `dir` leaves the box `lo`..`hi` (m along it), when it goes through it ahead (`None`: it misses it, or
/// the box is behind).
pub(super) fn leaves(lo: DVec3, hi: DVec3, from: DVec3, dir: DVec3) -> Option<f64> {
    let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
    for a in 0..3 {
        if dir[a].abs() < 1e-12 {
            if from[a] < lo[a] || from[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((lo[a] - from[a]) / dir[a], (hi[a] - from[a]) / dir[a]);
        (near, far) = (near.max(t0.min(t1)), far.min(t0.max(t1)));
    }
    (near <= far && far > 0.0).then_some(far)
}
