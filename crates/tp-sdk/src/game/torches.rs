//! Torches (`place/v1`, the oracle demo's torch: `items.ts`): a wooden stick with a flame of glowing matter on top, put down where the
//! aim meets the world, standing on a floor or held out from a wall. It lights at once: its light is carried by the object
//! (`VoxelObject::lights`), drawn where the object is (`VoxelRenderer::set_object_lights`), and goes with it when it falls.

use glam::DVec3;
use tp_physics::ObjectId;
use tp_scene::PartsPrefab;
use tp_world::{
    Command, CommandOutcome, Mode, PlaceLight, PlaceRequest, VoxelWorld, WorldHitTarget, WorldRayHit,
};

/// The stick's and flame's sizes (cm): a 4 × 54 × 4 wooden handle under an 8 × 10 × 8 flame of `light` (64 cm total height).
const STICK: [i32; 3] = [4, 54, 4];
const FLAME: [i32; 3] = [8, 10, 8];
/// The torch's footprint across and its height (m).
const WIDE: f64 = 0.08;
const TALL: f64 = (STICK[1] + FLAME[1]) as f64 * 0.01;
/// How far a wall torch stands out from the wall (m): its half width and a centimetre.
const OFF_WALL: f64 = WIDE * 0.5 + 0.01;

/// What a torch gives: its light's reach (m) and how warm its colour is (0: a white light, 1: a flame's orange).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorchLook {
    pub radius_m: f64,
    pub warmth: f64,
}

impl Default for TorchLook {
    /// The demo's torch: 4 m of an orange light.
    fn default() -> Self {
        Self { radius_m: 4.0, warmth: 0.8 }
    }
}

impl TorchLook {
    /// Its light's colour (linear, above 1 as the engine's lights are): from a white light to the demo's flame, `[1.7, 1.1, 0.5]`.
    pub fn color(&self) -> [f64; 3] {
        let (white, flame) = ([1.4, 1.35, 1.25], [1.75, 1.05, 0.42]);
        let k = self.warmth.clamp(0.0, 1.0);
        [0, 1, 2].map(|a| white[a] + (flame[a] - white[a]) * k)
    }
}

/// The torch's parts (cells of 1 cm): its stick, the flame on top.
pub fn torch_prefab() -> PartsPrefab {
    let part = |at: [i32; 3], size: [i32; 3], material: &str| serde_json::json!({ "at": at, "size": size, "material": material });
    let parts = [part([2, 0, 2], STICK, "wood"), part([0, STICK[1], 0], FLAME, "light")];
    serde_json::from_value(serde_json::json!({ "parts": parts })).expect("the torch's parts are a parts prefab")
}

/// Where a torch goes for a hit of the aim: on a floor (its normal up), standing on the point; on a wall, held out from it with its flame
/// at the point, resting on what holds the wall. `None` under a ceiling or on a character.
pub fn torch_request(world: &VoxelWorld, hit: &WorldRayHit, look: &TorchLook) -> Option<PlaceRequest> {
    let object = match &hit.target {
        WorldHitTarget::Terrain { .. } => None,
        WorldHitTarget::StaticObject(o) | WorldHitTarget::DynamicBody(o) => Some(world.objects.get(*o)?.name.clone()),
        WorldHitTarget::ActorPart(_) => return None,
    };
    let n = hit.normal.normalize_or_zero();
    let point = if n.y > 0.6 {
        hit.point
    } else if n.y > -0.3 {
        let out = DVec3::new(n.x, 0.0, n.z).normalize_or_zero();
        hit.point + out * OFF_WALL - DVec3::new(0.0, TALL - FLAME[1] as f64 * 0.01, 0.0)
    } else {
        return None;
    };
    let offset = [WIDE * 0.5, TALL - FLAME[1] as f64 * 0.005, WIDE * 0.5];
    Some(PlaceRequest {
        point,
        prefab: torch_prefab(),
        design: None,
        material: Some("wood".into()),
        light: Some(PlaceLight { offset, color: look.color(), radius: look.radius_m }),
        yaw: 0.0,
        name: Some("Torch".into()),
        object,
        dry_run: false,
        clear: true,
    })
}

/// A torch put down for a hit of the aim (`place/v1`): the object made, or why not.
pub fn place_torch(world: &mut VoxelWorld, hit: &WorldRayHit, look: &TorchLook) -> Result<ObjectId, String> {
    let r = torch_request(world, hit, look).ok_or("Torches stand on floors or hang on walls")?;
    match world.apply_command(Command::Place(Box::new(r))) {
        CommandOutcome::Placed(p) => p.object.ok_or_else(|| p.reason.unwrap_or_else(|| "Torch not placed".into())),
        CommandOutcome::Refused(why) => Err(why),
        _ => Err("Torch not placed".into()),
    }
}

/// The torches of `ids` still in the world taken away (`Clear Torches`): how many. A torch knocked into pieces leaves its pieces.
pub fn clear_torches(world: &mut VoxelWorld, ids: &mut Vec<ObjectId>) -> usize {
    let mut n = 0;
    for oid in ids.drain(..) {
        if world.objects.get(oid).is_some_and(|o| !o.lights.is_empty() && matches!(o.mode, Mode::Static | Mode::Rigid)) {
            world.remove_object(oid);
            n += 1;
        }
    }
    n
}
