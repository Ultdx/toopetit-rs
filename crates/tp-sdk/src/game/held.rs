//! Tools held in a character's hand or first-person view ([`HeldTool`], after the oracle demo's `held-tools.ts` & `assets/held.json`):
//! voxel objects without physics bodies (`VoxelWorld::add_held_object`), posed in the character's right hand (3rd person) or in front of
//! the camera eye (1st person) with live swing/recoil animation. A held torch carries its warm point light everywhere it goes.

use glam::{DQuat, DVec3, IVec3, Vec3};
use tp_physics::ObjectId;
use tp_scene::PartsPrefab;
use tp_voxel::{Palette, SparseVolume};
use tp_world::{Command, ObjectLight, VoxelWorld};

use super::torches::{TorchLook, torch_prefab};

/// Where the hand grips a torch, in the torch's own metres from its corner: its stick, 16 cm up from its foot.
const TORCH_GRIP: DVec3 = DVec3::new(0.04, 0.16, 0.04);
/// The torch's light, in its own metres: its flame center (54 cm stick + 5 cm half-flame).
const TORCH_FLAME: Vec3 = Vec3::new(0.04, 0.59, 0.04);

/// Which 3D voxel tool model is carried in hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldKind {
    Pickaxe,
    Axe,
    Shovel,
    Rifle,
    Grenade,
    Torch,
    Flamethrower,
    WaterHose,
    Block,
}

impl HeldKind {
    pub const ALL: [HeldKind; 9] = [
        HeldKind::Pickaxe,
        HeldKind::Axe,
        HeldKind::Shovel,
        HeldKind::Rifle,
        HeldKind::Grenade,
        HeldKind::Torch,
        HeldKind::Flamethrower,
        HeldKind::WaterHose,
        HeldKind::Block,
    ];

    /// Its name (a player's public state carries it: the others make the same tool in its hand).
    pub fn name(self) -> &'static str {
        match self {
            HeldKind::Pickaxe => "pickaxe",
            HeldKind::Axe => "axe",
            HeldKind::Shovel => "shovel",
            HeldKind::Rifle => "rifle",
            HeldKind::Grenade => "grenade",
            HeldKind::Torch => "torch",
            HeldKind::Flamethrower => "flamethrower",
            HeldKind::WaterHose => "water-hose",
            HeldKind::Block => "block",
        }
    }

    /// The kind of that name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }
}

/// A tool held by a character (or shown in first-person view).
#[derive(Debug, Clone, PartialEq)]
pub struct HeldTool {
    pub actor: String,
    pub object: ObjectId,
    pub kind: HeldKind,
    /// The holding part, by its rank among the character's parts; the grip in the tool's own metres.
    hand: usize,
    grip: DVec3,
    /// Rest orientation relative to the character's facing frame (`+Z` forward, `+Y` up).
    third_rot: DQuat,
    /// First-person camera-relative hand offset `[right, up, forward]` (metres).
    fp_offset: DVec3,
    /// First-person rest orientation relative to camera basis (`+X` right, `+Y` up, `+Z` forward).
    fp_rot: DQuat,
    /// Countdown timer (seconds) for swing or recoil animation (`0.0` at rest).
    swing_left: f64,
    swing_duration: f64,
}

/// Resolve a desired material name cleanly against the world's palette, falling back to close built-in materials
/// when a scene's palette omits demo paint entries.
fn resolve_material(palette: &Palette, name: &str) -> Result<u8, tp_scene::SceneError> {
    let fallbacks: &[&str] = match name {
        "paint-black" => &["paint-black", "rubber", "steel", "stone"],
        "paint-white" => &["paint-white", "snow", "limestone", "concrete"],
        "paint-red" => &["paint-red", "brick", "terracotta", "wood"],
        "paint-green" => &["paint-green", "foliage", "grass", "wood"],
        "paint-blue" => &["paint-blue", "glass", "steel", "stone"],
        "paint-yellow" => &["paint-yellow", "sand", "copper", "wood"],
        "steel" => &["steel", "concrete", "stone"],
        "copper" => &["copper", "brick", "wood", "stone"],
        "rubber" => &["rubber", "paint-black", "stone"],
        "plastic" => &["plastic", "concrete", "stone"],
        "concrete" => &["concrete", "stone", "limestone"],
        _ => &[name, "stone", "wood"],
    };
    for &cand in fallbacks {
        if let Ok(idx) = palette.material_index(cand) {
            return Ok(idx);
        }
    }
    Ok(1)
}

/// Build the voxel prefab (1 cm cells) for any [`HeldKind`], modeled after `demo-game-toopetitcraft/assets/held.json`.
pub fn held_prefab(kind: HeldKind, block_material: Option<&str>) -> PartsPrefab {
    let part = |at: [i32; 3], size: [i32; 3], material: &str| {
        serde_json::json!({ "at": at, "size": size, "material": material })
    };
    match kind {
        HeldKind::Torch => torch_prefab(),
        HeldKind::Pickaxe => {
            let parts = [
                part([16, 0, 1], [3, 64, 3], "wood"),
                part([16, 0, 1], [3, 10, 3], "paint-black"),
                part([14, 56, 0], [7, 10, 5], "steel"),
                part([21, 58, 1], [5, 6, 3], "steel"),
                part([26, 57, 1], [4, 5, 3], "steel"),
                part([30, 56, 2], [3, 4, 1], "steel"),
                part([33, 55, 2], [2, 3, 1], "steel"),
                part([35, 54, 2], [1, 2, 1], "paint-white"),
                part([9, 58, 1], [5, 6, 3], "steel"),
                part([4, 58, 1], [5, 5, 3], "steel"),
                part([1, 58, 1], [3, 4, 3], "steel"),
                part([0, 58, 1], [1, 4, 3], "paint-white"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("pickaxe prefab")
        }
        HeldKind::Axe => {
            let parts = [
                part([4, 0, 1], [3, 72, 3], "wood"),
                part([1, 57, 0], [2, 10, 5], "steel"),
                part([3, 56, 0], [5, 12, 5], "steel"),
                part([8, 57, 1], [3, 10, 3], "steel"),
                part([11, 56, 1], [2, 12, 3], "steel"),
                part([13, 55, 1], [1, 14, 3], "steel"),
                part([14, 54, 2], [3, 16, 1], "steel"),
                part([17, 53, 2], [2, 18, 1], "steel"),
                part([19, 53, 2], [1, 18, 1], "paint-white"),
                part([20, 55, 2], [1, 14, 1], "paint-white"),
                part([21, 58, 2], [1, 8, 1], "paint-white"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("axe prefab")
        }
        HeldKind::Shovel => {
            let parts = [
                part([7, 0, 2], [11, 2, 2], "wood"),
                part([7, 2, 2], [2, 6, 2], "wood"),
                part([16, 2, 2], [2, 6, 2], "wood"),
                part([7, 8, 2], [11, 2, 2], "wood"),
                part([11, 10, 2], [3, 52, 2], "wood"),
                part([10, 58, 1], [5, 8, 4], "steel"),
                part([1, 64, 2], [23, 16, 2], "steel"),
                part([1, 64, 1], [1, 16, 1], "steel"),
                part([23, 64, 1], [1, 16, 1], "steel"),
                part([4, 80, 2], [17, 2, 2], "paint-white"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("shovel prefab")
        }
        HeldKind::Rifle => {
            let parts = [
                part([3, 0, 0], [9, 5, 4], "paint-black"),
                part([3, 5, 1], [5, 17, 2], "paint-black"),
                part([8, 5, 1], [3, 8, 2], "paint-black"),
                part([2, 22, 0], [7, 28, 4], "paint-black"),
                part([0, 24, 1], [2, 22, 2], "steel"),
                part([9, 26, 1], [3, 5, 2], "paint-black"),
                part([12, 25, 1], [4, 4, 2], "paint-black"),
                part([16, 24, 1], [3, 4, 2], "paint-black"),
                part([9, 36, 1], [5, 6, 2], "steel"),
                part([14, 37, 1], [5, 6, 2], "steel"),
                part([19, 38, 1], [3, 6, 2], "steel"),
                part([2, 50, 0], [6, 18, 4], "steel"),
                part([3, 52, 0], [1, 14, 4], "paint-black"),
                part([6, 52, 0], [1, 14, 4], "paint-black"),
                part([0, 64, 1], [3, 3, 2], "paint-black"),
                part([4, 68, 1], [2, 10, 2], "paint-black"),
                part([3, 78, 1], [4, 3, 2], "paint-black"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("rifle prefab")
        }
        HeldKind::Grenade => {
            let parts = [
                part([1, 0, 1], [5, 7, 5], "paint-green"),
                part([0, 1, 1], [7, 5, 5], "paint-green"),
                part([1, 1, 0], [5, 5, 7], "paint-green"),
                part([2, 7, 2], [3, 2, 3], "steel"),
                part([5, 4, 3], [2, 5, 1], "steel"),
                part([1, 8, 3], [2, 2, 1], "paint-yellow"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("grenade prefab")
        }
        HeldKind::Flamethrower => {
            let parts = [
                part([2, 0, 1], [5, 58, 4], "steel"),
                part([1, 0, 0], [7, 4, 6], "paint-black"),
                part([7, 10, 1], [7, 5, 4], "rubber"),
                part([9, 16, 1], [10, 2, 4], "steel"),
                part([9, 18, 0], [10, 26, 6], "paint-red"),
                part([9, 44, 1], [10, 2, 4], "steel"),
                part([7, 40, 2], [2, 3, 2], "copper"),
                part([7, 48, 1], [6, 4, 4], "rubber"),
                part([2, 58, 1], [5, 12, 4], "copper"),
                part([1, 70, 0], [7, 4, 6], "steel"),
                part([6, 67, 2], [2, 3, 2], "paint-yellow"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("flamethrower prefab")
        }
        HeldKind::WaterHose => {
            let parts = [
                part([9, 4, 0], [10, 24, 6], "paint-blue"),
                part([12, 28, 2], [4, 2, 2], "paint-black"),
                part([6, 2, 2], [3, 12, 2], "rubber"),
                part([2, 10, 2], [4, 46, 2], "copper"),
                part([6, 14, 1], [6, 6, 4], "plastic"),
                part([5, 20, 1], [2, 6, 4], "paint-yellow"),
                part([1, 56, 1], [6, 8, 4], "paint-yellow"),
                part([2, 64, 1], [4, 2, 4], "rubber"),
            ];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("water hose prefab")
        }
        HeldKind::Block => {
            let mat = block_material.unwrap_or("stone");
            let parts = [part([0, 0, 0], [16, 16, 16], mat)];
            serde_json::from_value(serde_json::json!({ "parts": parts })).expect("block prefab")
        }
    }
}

/// Grip, third-person hand orientation, and first-person viewmodel pose for each [`HeldKind`].
/// Note: prefab long axis is `+Y`, head/blade/magazine side is `+X`.
fn pose_spec(kind: HeldKind) -> (DVec3, DQuat, DVec3, DQuat, f64) {
    use std::f64::consts::FRAC_PI_2;
    match kind {
        HeldKind::Torch => (
            TORCH_GRIP,
            // Held proudly up, slightly forward (+Z) and outward to the character's right (-X).
            DQuat::from_rotation_x(0.42) * DQuat::from_rotation_z(0.24),
            DVec3::new(0.28, -0.34, 0.56),
            DQuat::from_rotation_x(0.22) * DQuat::from_rotation_z(-0.14),
            0.30,
        ),
        HeldKind::Pickaxe => (
            DVec3::new(0.175, 0.14, 0.025),
            // Head (`+X`) in the forward swing plane (`+Z`), haft pitched forward & outward right so it clears the arm.
            DQuat::from_rotation_x(1.05) * DQuat::from_rotation_z(0.24) * DQuat::from_rotation_y(-FRAC_PI_2),
            DVec3::new(0.34, -0.44, 0.58),
            DQuat::from_rotation_y(-FRAC_PI_2 + 0.35) * DQuat::from_rotation_z(-0.32),
            0.30,
        ),
        HeldKind::Axe => (
            DVec3::new(0.055, 0.14, 0.025),
            DQuat::from_rotation_x(1.00) * DQuat::from_rotation_z(0.24) * DQuat::from_rotation_y(-FRAC_PI_2),
            DVec3::new(0.34, -0.46, 0.60),
            DQuat::from_rotation_y(-FRAC_PI_2 + 0.35) * DQuat::from_rotation_z(-0.28),
            0.32,
        ),
        HeldKind::Shovel => (
            DVec3::new(0.125, 0.22, 0.03),
            DQuat::from_rotation_x(1.05) * DQuat::from_rotation_z(0.24),
            DVec3::new(0.28, -0.38, 0.50),
            DQuat::from_rotation_x(0.85) * DQuat::from_rotation_z(-0.18),
            0.25,
        ),
        HeldKind::Rifle => (
            DVec3::new(0.13, 0.28, 0.02),
            // Barrel (`+Y`) aimed horizontally forward (`+Z`), magazine (`+X`) pointing down (`-Y`), angled slightly right.
            DQuat::from_rotation_z(0.12) * DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            DVec3::new(0.20, -0.22, 0.42),
            DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            0.12,
        ),
        HeldKind::Flamethrower => (
            DVec3::new(0.11, 0.15, 0.03),
            DQuat::from_rotation_z(0.12) * DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            DVec3::new(0.22, -0.24, 0.44),
            DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            0.14,
        ),
        HeldKind::WaterHose => (
            DVec3::new(0.09, 0.17, 0.03),
            DQuat::from_rotation_z(0.12) * DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            DVec3::new(0.22, -0.24, 0.44),
            DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_y(FRAC_PI_2),
            0.14,
        ),
        HeldKind::Grenade => (
            DVec3::new(0.035, 0.035, 0.035),
            DQuat::IDENTITY,
            DVec3::new(0.22, -0.18, 0.42),
            DQuat::from_rotation_y(0.4),
            0.28,
        ),
        HeldKind::Block => (
            DVec3::new(0.08, 0.08, 0.08),
            DQuat::from_rotation_y(0.35),
            DVec3::new(0.26, -0.22, 0.48),
            DQuat::from_rotation_y(0.45) * DQuat::from_rotation_x(0.18),
            0.22,
        ),
    }
}

/// The part of a character that holds a tool: its right hand (a part named with `hand` and `right`), else its right forearm, else its
/// last part.
fn hand_of(world: &VoxelWorld, actor: &str) -> Option<usize> {
    let a = world.model_actors.list.iter().find(|a| a.id == actor)?;
    let names: Vec<String> = a.data.parts.iter().map(|p| p.name.to_ascii_lowercase()).collect();
    let find = |what: &str| names.iter().position(|n| n.contains(what) && n.contains("right"));
    find("hand").or_else(|| find("forearm")).or_else(|| names.len().checked_sub(1))
}

/// Place any voxel tool of `kind` in character `actor`'s right hand (carrying a live warm light if `Torch`).
pub fn hold_tool(
    world: &mut VoxelWorld,
    actor: &str,
    kind: HeldKind,
    block_material: Option<&str>,
    torch_look: &TorchLook,
) -> Result<HeldTool, String> {
    let hand = hand_of(world, actor).ok_or_else(|| format!("{actor}: no such character"))?;
    let prefab = held_prefab(kind, block_material);
    let dims = tp_scene::prefab_size(&prefab).map_err(|e| e.to_string())?;
    let palette = &world.palette;
    let shape = tp_scene::compile_prefab(&prefab, |m| resolve_material(palette, m)).map_err(|e| e.to_string())?;
    let volume = SparseVolume::from_generator(IVec3::from_array(dims), &shape, None);
    let oid = world.add_held_object(format!("{actor}/held"), volume, DVec3::ZERO, DQuat::IDENTITY);
    if kind == HeldKind::Torch {
        let c = torch_look.color();
        world.objects[oid].lights.push(ObjectLight {
            local_pos: TORCH_FLAME,
            color: Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32),
            intensity: 1.0,
            radius: torch_look.radius_m as f32,
        });
    }
    let (grip, third_rot, fp_offset, fp_rot, swing_duration) = pose_spec(kind);
    let held = HeldTool {
        actor: actor.to_string(),
        object: oid,
        kind,
        hand,
        grip,
        third_rot,
        fp_offset,
        fp_rot,
        swing_left: 0.0,
        swing_duration,
    };
    held.after_step(world);
    Ok(held)
}

/// A torch in character `actor`'s right hand, lit (`look`: its light's reach and warmth).
pub fn hold_torch(world: &mut VoxelWorld, actor: &str, look: &TorchLook) -> Result<HeldTool, String> {
    hold_tool(world, actor, HeldKind::Torch, None, look)
}

impl HeldTool {
    /// Start a swing (pickaxe/axe/shovel/block) or recoil (rifle/flamethrower/hose) gesture.
    pub fn trigger_swing(&mut self) {
        self.swing_left = self.swing_duration;
    }

    /// Advance the gesture timer by `dt` seconds.
    pub fn tick_gesture(&mut self, dt: f64) {
        if self.swing_left > 0.0 {
            self.swing_left = (self.swing_left - dt).max(0.0);
        }
    }

    /// Normalized gesture phase (`0.0` at rest, peaks at `1.0` mid-swing/recoil).
    fn gesture_curve(&self) -> f64 {
        if self.swing_left <= 0.0 || self.swing_duration <= 0.0 {
            return 0.0;
        }
        let u = 1.0 - (self.swing_left / self.swing_duration).clamp(0.0, 1.0);
        (u * std::f64::consts::PI).sin()
    }

    /// After a step: the tool where its character's hand is now, oriented with the character (and animated during swings).
    /// Returns `false` when the character or the tool is gone (the caller drops it).
    pub fn after_step(&self, world: &mut VoxelWorld) -> bool {
        let Some(a) = world.model_actors.list.iter().find(|a| a.id == self.actor) else { return false };
        let Some(part) = a.parts.get(self.hand).and_then(|&p| world.objects.get(p)) else { return false };
        if !world.objects.contains_key(self.object) {
            return false;
        }
        let d = part.volume.dims;
        let hand = part.position + part.rotation * (DVec3::new(d.x as f64, d.y as f64, d.z as f64) * 0.005);
        // (an actor's heading turns its front, +z, toward (sin, cos))
        let facing = DQuat::from_rotation_y(a.yaw.to_radians());
        let swing = self.gesture_curve();
        let gesture_rot = match self.kind {
            HeldKind::Rifle | HeldKind::Flamethrower | HeldKind::WaterHose => DQuat::from_rotation_x(-0.14 * swing),
            _ => DQuat::from_rotation_x(0.95 * swing),
        };
        let rotation = facing * gesture_rot * self.third_rot;
        let position = hand - rotation * self.grip;
        world.apply_command(Command::SetPose { object: self.object, position, rotation });
        true
    }

    /// Pose the held tool cleanly in front of the first-person camera (`eye`, `forward`, `right`, `up`, `time_s`).
    /// Returns `false` if the held object was removed.
    pub fn pose_first_person(
        &self,
        world: &mut VoxelWorld,
        eye: DVec3,
        forward: DVec3,
        right: DVec3,
        up: DVec3,
        time_s: f64,
    ) -> bool {
        if !world.objects.contains_key(self.object) {
            return false;
        }
        let fwd = forward.normalize_or_zero();
        let rgt = right.normalize_or_zero();
        let u = up.normalize_or_zero();
        let basis = DQuat::from_mat3(&glam::DMat3::from_cols(rgt, u, fwd));
        let swing = self.gesture_curve();
        let breath = 0.004 * (time_s * 2.2).sin();
        let (recoil_fwd, swing_rot) = match self.kind {
            HeldKind::Rifle | HeldKind::Flamethrower | HeldKind::WaterHose => (
                -0.045 * swing,
                DQuat::from_rotation_x(-0.08 * swing),
            ),
            _ => (
                0.09 * swing,
                DQuat::from_rotation_x(0.85 * swing) * DQuat::from_rotation_y(-0.22 * swing),
            ),
        };
        let hand = eye
            + rgt * (self.fp_offset.x - 0.06 * swing)
            + u * (self.fp_offset.y + breath - 0.03 * swing)
            + fwd * (self.fp_offset.z + recoil_fwd);
        let rotation = basis * swing_rot * self.fp_rot;
        let position = hand - rotation * self.grip;
        world.apply_command(Command::SetPose { object: self.object, position, rotation });
        true
    }

    /// The tool put away (taken out of the world).
    pub fn put_away(self, world: &mut VoxelWorld) {
        world.remove_object(self.object);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_held_tool_prefabs_compile_against_default_palette() {
        let palette = Palette::new();
        for kind in [
            HeldKind::Pickaxe,
            HeldKind::Axe,
            HeldKind::Shovel,
            HeldKind::Rifle,
            HeldKind::Grenade,
            HeldKind::Torch,
            HeldKind::Flamethrower,
            HeldKind::WaterHose,
            HeldKind::Block,
        ] {
            let prefab = held_prefab(kind, Some("stone"));
            let dims = tp_scene::prefab_size(&prefab).expect("prefab dims");
            let shape = tp_scene::compile_prefab(&prefab, |m| resolve_material(&palette, m)).expect("compile prefab");
            let vol = SparseVolume::from_generator(IVec3::from_array(dims), &shape, None);
            assert!(vol.solid_count > 50, "{kind:?} should produce solid voxels (got {})", vol.solid_count);
        }
    }
}
