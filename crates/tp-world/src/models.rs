//! Articulated 3D voxel models (`engine/models/`, Phase 24 & 30).
//!
//! Supports both procedural articulated humanoids (11 limbs with joint anchors & angle limits)
//! and runtime `glTF`/`GLB` triangle-mesh voxelization with `interior` solid fill.

use glam::{DQuat, DVec3, Vec3};
use tp_math::IVec3;
use tp_voxel::{Palette, SparseVolume, VOXEL as VOXEL_SIZE_M};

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

/// Voxelise a raw `glTF`/`GLB` byte buffer into a single-part or multi-mesh [`VoxelModel`]
/// (100% OS-agnostic — works identically on native and `wasm32`).
pub fn voxelize_glb_bytes(
    name: impl Into<String>,
    glb_bytes: &[u8],
    scale_m: f64,
    surface_mat: u8,
    interior_mat: u8,
) -> Result<VoxelModel, String> {
    let (doc, buffers, _images) =
        gltf::import_slice(glb_bytes).map_err(|e| format!("glTF import failed: {e}"))?;

    let mut tris: Vec<[Vec3; 3]> = Vec::new();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    for mesh in doc.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|b| Some(&buffers[b.index()].0));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let verts: Vec<Vec3> = positions
                .map(|p| Vec3::from_array(p) * scale_m as f32)
                .collect();
            for &v in &verts {
                bmin = bmin.min(v);
                bmax = bmax.max(v);
            }
            if let Some(indices) = reader.read_indices() {
                let idx: Vec<u32> = indices.into_u32().collect();
                for tri in idx.chunks_exact(3) {
                    let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if a < verts.len() && b < verts.len() && c < verts.len() {
                        tris.push([verts[a], verts[b], verts[c]]);
                    }
                }
            } else {
                for tri in verts.chunks_exact(3) {
                    tris.push([tri[0], tri[1], tri[2]]);
                }
            }
        }
    }

    if tris.is_empty() {
        return Err("glTF contains no triangle geometry".into());
    }

    let size = bmax - bmin;
    let dims = IVec3::new(
        ((size.x as f64 / VOXEL_SIZE_M).ceil() as i32 + 2).clamp(4, 256),
        ((size.y as f64 / VOXEL_SIZE_M).ceil() as i32 + 2).clamp(4, 256),
        ((size.z as f64 / VOXEL_SIZE_M).ceil() as i32 + 2).clamp(4, 256),
    );
    let mut vol = SparseVolume::new(dims);

    // Rasterize triangle surfaces at 1 cm voxel pitch.
    for [a, b, c] in &tris {
        let ab = (*b - *a).length();
        let ac = (*c - *a).length();
        let bc = (*c - *b).length();
        let steps = ((ab.max(ac).max(bc) as f64 / (VOXEL_SIZE_M * 0.7)).ceil() as i32).clamp(1, 128);
        for iu in 0..=steps {
            let u = iu as f32 / steps as f32;
            let rem = steps - iu;
            for iv in 0..=rem {
                let v = if steps > 0 { iv as f32 / steps as f32 } else { 0.0 };
                let w = 1.0 - u - v;
                let p = *a * w + *b * u + *c * v - bmin;
                let vx = (p.x as f64 / VOXEL_SIZE_M).floor() as i32 + 1;
                let vy = (p.y as f64 / VOXEL_SIZE_M).floor() as i32 + 1;
                let vz = (p.z as f64 / VOXEL_SIZE_M).floor() as i32 + 1;
                if vx >= 0 && vy >= 0 && vz >= 0 && vx < dims.x && vy < dims.y && vz < dims.z {
                    vol.set(vx, vy, vz, surface_mat);
                }
            }
        }
    }

    // Simple X-scanline interior fill for closed watertight sections.
    if interior_mat != 0 {
        for z in 0..dims.z {
            for y in 0..dims.y {
                let mut first = -1;
                let mut last = -1;
                for x in 0..dims.x {
                    if vol.get(x, y, z) != 0 {
                        if first < 0 {
                            first = x;
                        }
                        last = x;
                    }
                }
                if first >= 0 && last > first + 1 {
                    for x in (first + 1)..last {
                        if vol.get(x, y, z) == 0 {
                            vol.set(x, y, z, interior_mat);
                        }
                    }
                }
            }
        }
    }

    let part = ModelPart {
        name: "root".into(),
        parent: None,
        rest_offset: DVec3::ZERO,
        parent_anchor: DVec3::ZERO,
        child_anchor: DVec3::ZERO,
        joint: None,
        stiffness: 0.0,
        damping: 0.0,
        upright: 0.0,
        volume: vol,
    };

    Ok(VoxelModel {
        name: name.into(),
        parts: vec![part],
        height_m: size.y as f64,
        radius_m: (size.x.max(size.z) as f64) * 0.5,
    })
}
