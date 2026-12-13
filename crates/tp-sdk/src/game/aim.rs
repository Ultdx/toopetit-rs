//! What the player aims at ([`sight`], [`aim`]): the first matter under the middle of the view as it is drawn, then looked at from the
//! character's own eyes: how far it is from them, whether something hides it there. A camera over the shoulder sees past a corner its
//! character does not, and stands nearer than its distance when a wall pulls it in: a tool's ray is neither the camera's nor the camera's
//! moved ahead by that distance.

use glam::DVec3;
use tp_world::{VoxelWorld, WorldRayHit};

use super::camera::{leaves, static_hit};
use super::input::View;
use super::tools::Aim;

/// How high over its feet a standing character's eyes are at most, and how far under the top of its walking capsule (m).
const EYES: f64 = 1.6;
const UNDER_TOP: f64 = 0.1;
/// What the two rays may miss each other by on the same place (m).
const SAME: f64 = 0.06;

/// What the view is on.
#[derive(Debug, Clone)]
pub struct Sight {
    /// The first matter under the middle of the view (its distance: from the view's eye).
    pub hit: WorldRayHit,
    /// How far it is from the character's eyes (m; without a character, from the view's).
    pub distance: f64,
    /// Nothing hides it from the character.
    pub clear: bool,
}

impl Sight {
    /// Whether the character reaches it: near enough, and seen from its own eyes.
    pub fn within(&self, reach: f64) -> bool {
        self.clear && self.distance <= reach
    }
}

/// Where actor `character`'s eyes are (lower when it crouches); `None`: no such character.
pub fn eyes_of(world: &VoxelWorld, character: &str) -> Option<DVec3> {
    let a = world.model_actors.list.iter().find(|a| a.id == character)?;
    let eyes = a.capsule.map_or(EYES, |c| (c[0] - UNDER_TOP).min(EYES));
    Some(DVec3::from_array(a.p) + DVec3::Y * eyes)
}

/// What view `view` is on within `far` m, past `character` and what it holds and past the objects (or actors) of the names in `ignore`,
/// and whether the character (none: a free camera) sees it too. The columns loaded alone are read: a frame's highlight, a name shown.
pub fn sight(world: &VoxelWorld, view: &View, character: Option<&str>, far: f64, ignore: &[&str]) -> Option<Sight> {
    let mut past = ignore.to_vec();
    past.extend(character);
    let hit = world.raycast_past(view.eye, view.forward(), far, &past)?;
    let Some(eyes) = character.and_then(|c| eyes_of(world, c)) else {
        return Some(Sight { distance: hit.distance_m, clear: true, hit });
    };
    let to = hit.point - eyes;
    let distance = to.length();
    // (the same place met from the eyes, or nothing before it)
    let clear = distance < SAME
        || world
            .raycast_past(eyes, to / distance, distance + SAME, &past)
            .is_none_or(|h| h.distance_m > distance - SAME || h.point.distance(hit.point) < SAME);
    Some(Sight { hit, distance, clear })
}

/// The ray a tool of `character` goes along, `reach` m from its eyes at most: toward what view `view` is on (nothing within reach there:
/// along the view), from where it leaves the character's own body. What hides the place from the character is met first, as a hand or a
/// bullet would. Without a character, the view's own ray.
pub fn aim(world: &mut VoxelWorld, view: &View, character: Option<&str>, reach: f64) -> Aim {
    let ahead = view.forward();
    let Some((name, eyes)) = character.and_then(|c| Some((c, eyes_of(world, c)?))) else {
        return Aim { from: view.eye, dir: ahead, reach };
    };
    // (as far as the character reaches, seen from the view's eye)
    let far = reach + view.eye.distance(eyes);
    let seen = world.reach_past(view.eye, ahead, far, &[name]).map_or(view.eye + ahead * far, |h| h.point);
    let dir = (seen - eyes).normalize_or(ahead);
    let own: Vec<tp_physics::ObjectId> = world.model_actors.list.iter().find(|a| a.id == name).map_or_else(Vec::new, |a| a.parts.clone());
    let out = own
        .iter()
        .filter_map(|&p| {
            let (lo, hi) = world.objects.get(p)?.world_aabb();
            leaves(lo, hi, eyes, dir)
        })
        .fold(0.0, f64::max)
        .min(reach);
    // (never past a wall the character stands against)
    let wall = static_hit(world, eyes, dir, out + 0.02, &own).map_or(out, |t| (t - 0.02).clamp(0.0, out));
    Aim { from: eyes + dir * wall, dir, reach: reach - wall }
}
