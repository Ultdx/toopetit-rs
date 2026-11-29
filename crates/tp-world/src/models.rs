//! The procedural articulated humanoid (11 limbs with joint anchors & angle limits, Phase 24 & 30) the world's own actors are made
//! of. Models from files (`.glb`, baked `voxel-model/1`) are `tp_scene::models`, their scene actors `model_actors.rs`.

use glam::{DQuat, DVec3};
use tp_math::IVec3;
use tp_voxel::{Palette, SparseVolume};

/// Articulated joint topology between a child part and its parent part.
#[derive(Debug, Clone, Copy)]
pub enum ModelJointKind {
    Spherical {
        /// Symmetric cone/swing limit in radians.
        swing_limit: f64,
    },
    Hinge {
        axis: DVec3,
        min_angle: f64,
        max_angle: f64,
    },
}

/// One articulated body segment of a [`VoxelModel`].
#[derive(Clone)]
pub struct ModelPart {
    pub name: String,
    pub parent: Option<usize>,
    /// Rest local offset from parent origin (metres), or from actor root if `parent == None`.
    pub rest_offset: DVec3,
    /// Anchor on parent in parent-local metres.
    pub parent_anchor: DVec3,
    /// Anchor on child in child-local metres.
    pub child_anchor: DVec3,
    /// Joint connecting this part to its parent.
    pub joint: Option<ModelJointKind>,
    /// Active ragdoll target drive stiffness (Nm/rad).
    pub stiffness: f64,
    /// Active ragdoll damping (Nms/rad).
    pub damping: f64,
    /// Upright pull stiffness (non-zero for pelvis/torso/head).
    pub upright: f64,
    /// Voxel volume for this part (1 cm resolution).
    pub volume: SparseVolume,
}

/// Complete articulated voxel character/prop model.
#[derive(Clone)]
pub struct VoxelModel {
    pub name: String,
    pub parts: Vec<ModelPart>,
    pub height_m: f64,
    pub radius_m: f64,
}

/// Fill a solid box of `dims` voxels with `skin` on the outer 1-voxel shell and `interior` inside.
fn fill_limb_box(dims: IVec3, skin: u8, interior: u8) -> SparseVolume {
    let mut vol = SparseVolume::new(dims);
    for z in 0..dims.z {
        for y in 0..dims.y {
            for x in 0..dims.x {
                let shell = x == 0
                    || y == 0
                    || z == 0
                    || x == dims.x - 1
                    || y == dims.y - 1
                    || z == dims.z - 1;
                vol.set(x, y, z, if shell { skin } else { interior });
            }
        }
    }
    vol
}

/// Build the canonical 11-part articulated humanoid (~1.76 m tall) for active ragdolls, NPCs,
/// and limb-severing tests, with flesh/bone interior fill and anatomical joint limits.
pub fn procedural_humanoid(palette: &Palette) -> VoxelModel {
    let cloth = palette
        .material_index("fabric")
        .or_else(|_| palette.material_index("wood"))
        .unwrap_or(2);
    let skin = palette
        .material_index("clay")
        .or_else(|_| palette.material_index("sand"))
        .unwrap_or(3);
    let pants = palette
        .material_index("slate")
        .or_else(|_| palette.material_index("stone"))
        .unwrap_or(1);
    let interior = palette
        .material_index("flesh")
        .or_else(|_| palette.material_index("brick"))
        .unwrap_or(cloth);

    // 0: pelvis (0.30 x 0.18 x 0.20 m) — root part at hip height 0.90 m.
    let pelvis = ModelPart {
        name: "pelvis".into(),
        parent: None,
        rest_offset: DVec3::new(-0.15, 0.88, -0.10),
        parent_anchor: DVec3::ZERO,
        child_anchor: DVec3::new(0.15, 0.09, 0.10),
        joint: None,
        stiffness: 0.0,
        damping: 0.0,
        upright: 160.0,
        volume: fill_limb_box(IVec3::new(30, 18, 20), pants, interior),
    };

    // 1: torso (0.34 x 0.44 x 0.22 m)
    let torso = ModelPart {
        name: "torso".into(),
        parent: Some(0),
        rest_offset: DVec3::new(-0.02, 0.18, -0.01),
        parent_anchor: DVec3::new(0.15, 0.18, 0.10),
        child_anchor: DVec3::new(0.17, 0.0, 0.11),
        joint: Some(ModelJointKind::Spherical { swing_limit: 0.55 }),
        stiffness: 180.0,
        damping: 18.0,
        upright: 180.0,
        volume: fill_limb_box(IVec3::new(34, 44, 22), cloth, interior),
    };

    // 2: head (0.20 x 0.22 x 0.20 m)
    let head = ModelPart {
        name: "head".into(),
        parent: Some(1),
        rest_offset: DVec3::new(0.07, 0.44, 0.01),
        parent_anchor: DVec3::new(0.17, 0.44, 0.11),
        child_anchor: DVec3::new(0.10, 0.0, 0.10),
        joint: Some(ModelJointKind::Spherical { swing_limit: 0.7 }),
        stiffness: 60.0,
        damping: 6.0,
        upright: 60.0,
        volume: fill_limb_box(IVec3::new(20, 22, 20), skin, interior),
    };

    // 3: upper_arm_l, 4: forearm_l
    let upper_arm_l = ModelPart {
        name: "upper_arm_l".into(),
        parent: Some(1),
        rest_offset: DVec3::new(-0.11, 0.12, 0.05),
        parent_anchor: DVec3::new(0.0, 0.40, 0.11),
        child_anchor: DVec3::new(0.05, 0.28, 0.05),
        joint: Some(ModelJointKind::Spherical { swing_limit: 1.4 }),
        stiffness: 45.0,
        damping: 5.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(10, 30, 10), cloth, interior),
    };
    let forearm_l = ModelPart {
        name: "forearm_l".into(),
        parent: Some(3),
        rest_offset: DVec3::new(0.0, -0.28, 0.0),
        parent_anchor: DVec3::new(0.05, 0.0, 0.05),
        child_anchor: DVec3::new(0.045, 0.28, 0.045),
        joint: Some(ModelJointKind::Hinge {
            axis: DVec3::X,
            min_angle: -2.2,
            max_angle: 0.05,
        }),
        stiffness: 30.0,
        damping: 3.5,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(9, 28, 9), skin, interior),
    };

    // 5: upper_arm_r, 6: forearm_r
    let upper_arm_r = ModelPart {
        name: "upper_arm_r".into(),
        parent: Some(1),
        rest_offset: DVec3::new(0.35, 0.12, 0.05),
        parent_anchor: DVec3::new(0.34, 0.40, 0.11),
        child_anchor: DVec3::new(0.05, 0.28, 0.05),
        joint: Some(ModelJointKind::Spherical { swing_limit: 1.4 }),
        stiffness: 45.0,
        damping: 5.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(10, 30, 10), cloth, interior),
    };
    let forearm_r = ModelPart {
        name: "forearm_r".into(),
        parent: Some(5),
        rest_offset: DVec3::new(0.0, -0.28, 0.0),
        parent_anchor: DVec3::new(0.05, 0.0, 0.05),
        child_anchor: DVec3::new(0.045, 0.28, 0.045),
        joint: Some(ModelJointKind::Hinge {
            axis: DVec3::X,
            min_angle: -2.2,
            max_angle: 0.05,
        }),
        stiffness: 30.0,
        damping: 3.5,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(9, 28, 9), skin, interior),
    };

    // 7: thigh_l, 8: shin_l
    let thigh_l = ModelPart {
        name: "thigh_l".into(),
        parent: Some(0),
        rest_offset: DVec3::new(0.01, -0.44, 0.03),
        parent_anchor: DVec3::new(0.08, 0.0, 0.10),
        child_anchor: DVec3::new(0.07, 0.44, 0.07),
        joint: Some(ModelJointKind::Spherical { swing_limit: 1.2 }),
        stiffness: 140.0,
        damping: 14.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(14, 44, 14), pants, interior),
    };
    let shin_l = ModelPart {
        name: "shin_l".into(),
        parent: Some(7),
        rest_offset: DVec3::new(0.01, -0.44, 0.01),
        parent_anchor: DVec3::new(0.07, 0.0, 0.07),
        child_anchor: DVec3::new(0.06, 0.44, 0.06),
        joint: Some(ModelJointKind::Hinge {
            axis: DVec3::X,
            min_angle: -0.05,
            max_angle: 2.3,
        }),
        stiffness: 110.0,
        damping: 11.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(12, 44, 12), pants, interior),
    };

    // 9: thigh_r, 10: shin_r
    let thigh_r = ModelPart {
        name: "thigh_r".into(),
        parent: Some(0),
        rest_offset: DVec3::new(0.15, -0.44, 0.03),
        parent_anchor: DVec3::new(0.22, 0.0, 0.10),
        child_anchor: DVec3::new(0.07, 0.44, 0.07),
        joint: Some(ModelJointKind::Spherical { swing_limit: 1.2 }),
        stiffness: 140.0,
        damping: 14.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(14, 44, 14), pants, interior),
    };
    let shin_r = ModelPart {
        name: "shin_r".into(),
        parent: Some(9),
        rest_offset: DVec3::new(0.01, -0.44, 0.01),
        parent_anchor: DVec3::new(0.07, 0.0, 0.07),
        child_anchor: DVec3::new(0.06, 0.44, 0.06),
        joint: Some(ModelJointKind::Hinge {
            axis: DVec3::X,
            min_angle: -0.05,
            max_angle: 2.3,
        }),
        stiffness: 110.0,
        damping: 11.0,
        upright: 0.0,
        volume: fill_limb_box(IVec3::new(12, 44, 12), pants, interior),
    };

    VoxelModel {
        name: "humanoid".into(),
        parts: vec![
            pelvis,
            torso,
            head,
            upper_arm_l,
            forearm_l,
            upper_arm_r,
            forearm_r,
            thigh_l,
            shin_l,
            thigh_r,
            shin_r,
        ],
        height_m: 1.76,
        radius_m: 0.30,
    }
}

/// Evaluate animated walking poses (`world_pos`, `world_rot`) for all 11 humanoid parts
/// given actor root feet position, facing yaw, gait phase, and speed.
pub fn evaluate_walk_poses(
    model: &VoxelModel,
    feet_pos: DVec3,
    yaw: f64,
    phase: f64,
    speed_mps: f64,
) -> Vec<(DVec3, DQuat)> {
    let root_rot = DQuat::from_rotation_y(yaw);
    let amp = (speed_mps / 4.0).clamp(0.0, 1.0);
    let swing = phase.sin() * 0.55 * amp;
    let bob = (phase * 2.0).sin().abs() * 0.035 * amp;

    let mut poses = vec![(DVec3::ZERO, DQuat::IDENTITY); model.parts.len()];
    for (i, part) in model.parts.iter().enumerate() {
        let local_angle = match part.name.as_str() {
            "thigh_l" => swing,
            "thigh_r" => -swing,
            "shin_l" => (swing.max(0.0)) * 0.8,
            "shin_r" => ((-swing).max(0.0)) * 0.8,
            "upper_arm_l" => -swing * 0.65,
            "upper_arm_r" => swing * 0.65,
            "forearm_l" => -0.25 * amp,
            "forearm_r" => -0.25 * amp,
            _ => 0.0,
        };
        let local_rot = DQuat::from_rotation_x(local_angle);
        if let Some(p_idx) = part.parent {
            let (p_pos, p_rot) = poses[p_idx];
            let rot = p_rot * local_rot;
            let anchor_world = p_pos + p_rot * part.parent_anchor;
            let pos = anchor_world - rot * part.child_anchor;
            poses[i] = (pos, rot);
        } else {
            let pos = feet_pos + DVec3::new(0.0, bob, 0.0) + root_rot * part.rest_offset;
            poses[i] = (pos, root_rot);
        }
    }
    poses
}
