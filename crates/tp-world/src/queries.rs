//! World-level spatial queries: unified static-voxel + dynamic-body raycasting and spawn search.

use glam::DVec3;
use slotmap::SlotMap;
use tp_physics::{ObjectId, PhysicsEngine, StaticMatter, StaticRayHit};

use crate::object::VoxelObject;
use crate::terrain_stream::TerrainStream;

/// Target hit by [`raycast_world`].
#[derive(Debug, Clone)]
pub enum WorldHitTarget {
    Terrain { cx: i32, cz: i32 },
    StaticObject(ObjectId),
    DynamicBody(ObjectId),
    /// An animated actor's part (carried: no body; picked through its voxels, `pick`).
    ActorPart(ObjectId),
}

/// Closest raycast hit across terrain, static voxel objects, and dynamic Rapier bodies.
#[derive(Debug, Clone)]
pub struct WorldRayHit {
    pub distance_m: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub material: u8,
    pub target: WorldHitTarget,
}

/// Cast a ray against both [`StaticMatter`] (terrain + static objects) and dynamic Rapier bodies.
pub fn raycast_world(
    origin: DVec3,
    dir: DVec3,
    max_dist_m: f64,
    skip_light_foliage: bool,
    static_matter: &StaticMatter,
    physics: &PhysicsEngine,
    objects: &SlotMap<ObjectId, VoxelObject>,
    terrain_origin: DVec3,
) -> Option<WorldRayHit> {
    let d = dir.normalize_or_zero();
    if d.length_squared() < 0.5 {
        return None;
    }

    let mut best: Option<WorldRayHit> = None;
    let end = origin + d * max_dist_m;
    let lo = origin.min(end) - DVec3::splat(0.2);
    let hi = origin.max(end) + DVec3::splat(0.2);

    let mut cursor = static_matter.cursor();
    cursor.prepare(lo, hi, true, |_| false, skip_light_foliage);
    if let Some(sh) = cursor.ray(origin, d, max_dist_m, true) {
        let hit_pt = origin + d * sh.t;
        let target = match sh {
            StaticRayHit { is_column: false, object: Some(oid), .. } => {
                WorldHitTarget::StaticObject(oid)
            }
            _ => {
                let (cx, cz) = TerrainStream::col_coords_at(terrain_origin, hit_pt.x, hit_pt.z);
                WorldHitTarget::Terrain { cx, cz }
            }
        };
        best = Some(WorldRayHit {
            distance_m: sh.t,
            point: hit_pt,
            normal: sh.normal,
            material: sh.matter,
            target,
        });
    }

    let dyn_limit = best.as_ref().map(|b| b.distance_m).unwrap_or(max_dist_m);
    if let Some((toi, normal, _ch, Some(oid))) = physics.cast_dynamic_ray(origin, d, dyn_limit, None) {
        if objects.contains_key(oid) && toi < dyn_limit {
            best = Some(WorldRayHit {
                distance_m: toi,
                point: origin + d * toi,
                normal,
                material: 1,
                target: WorldHitTarget::DynamicBody(oid),
            });
        }
    }

    best
}

/// Find a safe standing spawn point `(x, ground_y + clearance, z)` above terrain/objects.
pub fn find_spawn(
    wx: f64,
    wz: f64,
    clearance_m: f64,
    terrain: &TerrainStream,
    static_matter: &StaticMatter,
) -> DVec3 {
    let base_y = terrain.ground_height_m(wx, wz);
    let start = DVec3::new(wx, base_y + 40.0, wz);
    let end = DVec3::new(wx, base_y - 40.0, wz);
    let mut cursor = static_matter.cursor();
    cursor.prepare(end - DVec3::splat(0.2), start + DVec3::splat(0.2), true, |_| false, true);
    if let Some(hit) = cursor.ray(start, DVec3::NEG_Y, 80.0, false) {
        return DVec3::new(wx, start.y - hit.t + clearance_m, wz);
    }
    DVec3::new(wx, base_y + clearance_m, wz)
}
