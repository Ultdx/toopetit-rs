//! Phase 0.3 — Native Rust `active-ragdoll-bench` PoC matching `tests/active-ragdoll-bench.mjs` (2D drive):
//! - Concrete voxel terrain in `64×192×64` brick columns + perimeter walls + low wall + central block
//! - `StaticMatter` voxel lookup, raycast, and `±2 cm` voxel surface normal gradient
//! - N active 11-part humanoid ragdolls (scale 0.8) with spherical & revolute limits/motors in in-process `rapier3d`
//! - `VoxelContacts` with `ACTOR_SIDE = 4` contact points per box face (~600–1000 points/fighter),
//!   tested both single-threaded and Rayon-parallel!

use std::process::ExitCode;
use std::time::Instant;

use glam::{Quat, Vec3};
use rapier3d::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use tp_math::Xorshift32;
use tp_voxel::{BRICK, Brick, BrickKey, CHUNK, SparseVolume, VOXEL_F32};

use crate::flag_value;

const MAT_CONCRETE: u8 = 12;
const MARGIN: f32 = 0.012;
const DEEP: f32 = 0.05;
const HALF_PROXY: f32 = 0.03;
const THICK_PROXY: f32 = 0.01;
const COVERED_SQ: f32 = 0.03 * 0.03;
const MAX_CONTACTS: usize = 96;
const ACTOR_SIDE: usize = 4;

struct StaticObject {
    pos: Vec3,
    size: Vec3,
    vol: SparseVolume,
}

/// Static voxel arena matching `tests/active-ragdoll-bench.mjs`:
/// flat concrete terrain at `y = 0.0` (1 m deep in 64³ columns) + concrete walls & obstacles.
struct StaticArena {
    half: f32,
    columns: FxHashMap<(i32, i32), SparseVolume>,
    objects: Vec<StaticObject>,
}

impl StaticArena {
    fn new(half: f32) -> Self {
        let mut columns = FxHashMap::default();
        let c_range = ((half + 2.0) / 0.64).ceil() as i32;
        // Concrete floor: y in [-1.0, 0.0) => local voxel y in [0, 100) solid concrete.
        let mut proto = SparseVolume::new(tp_math::IVec3::new(CHUNK as i32, 192, CHUNK as i32));
        for bz in 0..4u32 {
            for bx in 0..4u32 {
                // Bricks 0..6 (y=0..96) uniform concrete
                for by in 0..6u32 {
                    proto.set_uniform(BrickKey::new(bx, by, bz), MAT_CONCRETE);
                    proto.solid_count += 4096;
                }
                // Brick 6 (y=96..112): bottom 4 layers concrete (y=96..100)
                let mut b = Brick::new_zeroed();
                for z in 0..BRICK {
                    for y in 0..4 {
                        for x in 0..BRICK {
                            b.set(x, y, z, MAT_CONCRETE);
                        }
                    }
                }
                proto.insert_brick(BrickKey::new(bx, 6, bz), b, 4 * 16 * 16);
            }
        }
        for cz in -c_range..=c_range {
            for cx in -c_range..=c_range {
                columns.insert((cx, cz), proto.clone());
            }
        }

        let make_solid_box = |pos: Vec3, w: i32, h: i32, l: i32| -> StaticObject {
            let mut vol = SparseVolume::new(tp_math::IVec3::new(w, h, l));
            let bx_n = (w + 15) / 16;
            let by_n = (h + 15) / 16;
            let bz_n = (l + 15) / 16;
            for bz in 0..bz_n {
                for by in 0..by_n {
                    for bx in 0..bx_n {
                        let full = (bx + 1) * 16 <= w && (by + 1) * 16 <= h && (bz + 1) * 16 <= l;
                        let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                        if full {
                            vol.set_uniform(key, MAT_CONCRETE);
                            vol.solid_count += 4096;
                        } else {
                            let mut b = Brick::new_zeroed();
                            let mut c = 0u32;
                            for z in 0..(l - bz * 16).min(16) as usize {
                                for y in 0..(h - by * 16).min(16) as usize {
                                    for x in 0..(w - bx * 16).min(16) as usize {
                                        b.set(x, y, z, MAT_CONCRETE);
                                        c += 1;
                                    }
                                }
                            }
                            vol.insert_brick(key, b, c);
                        }
                    }
                }
            }
            StaticObject {
                pos,
                size: Vec3::new(w as f32 * VOXEL_F32, h as f32 * VOXEL_F32, l as f32 * VOXEL_F32),
                vol,
            }
        };

        let mut objects = Vec::new();
        let mut add_walls = |x: f32, z: f32, along_x: bool, length: f32| {
            let mut at = 0.0_f32;
            while at < length - 1e-5 {
                let piece = ((length - at).min(8.0) * 100.0).round() as i32;
                if along_x {
                    objects.push(make_solid_box(Vec3::new(x + at, 0.0, z), piece, 160, 32));
                } else {
                    objects.push(make_solid_box(Vec3::new(x, 0.0, z + at), 32, 160, piece));
                }
                at += 8.0;
            }
        };
        add_walls(-half - 0.32, -half - 0.32, true, 2.0 * half + 0.64);
        add_walls(-half - 0.32, half, true, 2.0 * half + 0.64);
        add_walls(-half - 0.32, -half, false, 2.0 * half);
        add_walls(half, -half, false, 2.0 * half);
        // Low wall (muret) and central block
        objects.push(make_solid_box(Vec3::new(-1.6, 0.0, -0.16), 320, 160, 32));
        objects.push(make_solid_box(Vec3::new(half * 0.5, 0.0, half * 0.5), 96, 96, 96));

        Self {
            half,
            columns,
            objects,
        }
    }

    /// Read static voxel material at world point `p` (metres), incrementing lookup count.
    #[inline]
    fn at(&self, p: Vec3, lookups: &mut u64) -> u8 {
        *lookups += 1;
        // Check static objects first (fast AABB reject).
        for o in &self.objects {
            let d = p - o.pos;
            if d.x >= 0.0 && d.y >= 0.0 && d.z >= 0.0 && d.x < o.size.x && d.y < o.size.y && d.z < o.size.z {
                let vx = (d.x * 100.0).floor() as i32;
                let vy = (d.y * 100.0).floor() as i32;
                let vz = (d.z * 100.0).floor() as i32;
                let m = o.vol.get(vx, vy, vz);
                if m != 0 {
                    return m;
                }
            }
        }
        // Terrain column lookup (`origin = [0, -1, 0]`).
        let gx = (p.x * 100.0).floor() as i32;
        let gy = ((p.y + 1.0) * 100.0).floor() as i32;
        let gz = (p.z * 100.0).floor() as i32;
        if gy < 0 || gy >= 192 {
            return 0;
        }
        let cx = gx.div_euclid(CHUNK as i32);
        let cz = gz.div_euclid(CHUNK as i32);
        if let Some(col) = self.columns.get(&(cx, cz)) {
            return col.get(gx.rem_euclid(CHUNK as i32), gy, gz.rem_euclid(CHUNK as i32));
        }
        0
    }

    /// Cast a short ray into static voxel matter (1 cm steps), returning hit distance `t` and surface normal.
    #[inline]
    fn ray(&self, ro: Vec3, rd: Vec3, max_t: f32, lookups: &mut u64) -> Option<(f32, Vec3)> {
        let steps = (max_t * 100.0).ceil() as i32;
        let mut t = 0.0_f32;
        for _ in 0..=steps {
            let p = ro + rd * t;
            if self.at(p, lookups) != 0 {
                let n = self.normal(p, lookups);
                return Some((t, n));
            }
            t += VOXEL_F32;
            if t > max_t {
                break;
            }
        }
        None
    }

    /// Surface normal at world point `p` (relief normal on intact floor, else ±2 cm voxel gradient).
    #[inline]
    fn normal(&self, p: Vec3, lookups: &mut u64) -> Vec3 {
        // Intact flat concrete terrain top surface -> relief normal (Session 91 invariant!)
        if p.y <= 0.005 && p.y >= -0.05 && p.x.abs() < self.half - 0.04 && p.z.abs() < self.half - 0.04 {
            return Vec3::Y;
        }
        let mut g = Vec3::ZERO;
        for dz in -2..=2 {
            for dy in -2..=2 {
                for dx in -2..=2 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let q = p + Vec3::new(dx as f32 * 0.01, dy as f32 * 0.01, dz as f32 * 0.01);
                    if self.at(q, lookups) != 0 {
                        let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                        g -= Vec3::new(dx as f32, dy as f32, dz as f32) / d2;
                    }
                }
            }
        }
        let len = g.length();
        if len > 1e-4 { g / len } else { Vec3::Y }
    }

    /// Depth and normal for a point already inside static matter (up to `DEEP`).
    #[inline]
    fn contact_inside(&self, p: Vec3, lookups: &mut u64) -> Option<(Vec3, f32)> {
        let n = self.normal(p, lookups);
        for k in 1..=6 {
            let d = (k as f32) * VOXEL_F32;
            if self.at(p + n * d, lookups) == 0 {
                return Some((n, d.min(DEEP)));
            }
        }
        None
    }
}

struct PartSpec {
    #[allow(dead_code)]
    name: &'static str,
    parent: Option<usize>,
    /// Local half-extents (metres) of the part (humanoid at scale 0.8).
    half: Vec3,
    /// Offset from hips in standing rest pose (metres).
    rest_pos: Vec3,
    /// Joint anchor in world standing rest pose (metres, relative to fighter foot origin).
    joint_pos: Vec3,
    mass: f32,
    hinge_x: bool,
    limits_deg: [f32; 6],
    stiffness: f32,
    damping: f32,
}

fn humanoid_parts(scale: f32) -> [PartSpec; 11] {
    let s = scale / 0.8;
    [
        // 0: hips (pelvis)
        PartSpec {
            name: "hips",
            parent: None,
            half: Vec3::new(0.12, 0.09, 0.08) * s,
            rest_pos: Vec3::new(0.0, 0.87, 0.0) * s,
            joint_pos: Vec3::ZERO,
            mass: 10.0,
            hinge_x: false,
            limits_deg: [-60.0, 60.0, -60.0, 60.0, -60.0, 60.0],
            stiffness: 1800.0,
            damping: 120.0,
        },
        // 1: spine1
        PartSpec {
            name: "spine1",
            parent: Some(0),
            half: Vec3::new(0.13, 0.18, 0.09) * s,
            rest_pos: Vec3::new(0.0, 1.15, 0.0) * s,
            joint_pos: Vec3::new(0.0, 0.96, 0.0) * s,
            mass: 16.0,
            hinge_x: false,
            limits_deg: [-25.0, 30.0, -30.0, 30.0, -25.0, 25.0],
            stiffness: 2500.0,
            damping: 160.0,
        },
        // 2: head
        PartSpec {
            name: "head",
            parent: Some(1),
            half: Vec3::new(0.09, 0.11, 0.09) * s,
            rest_pos: Vec3::new(0.0, 1.45, 0.0) * s,
            joint_pos: Vec3::new(0.0, 1.33, 0.0) * s,
            mass: 4.5,
            hinge_x: false,
            limits_deg: [-30.0, 35.0, -45.0, 45.0, -25.0, 25.0],
            stiffness: 1200.0,
            damping: 80.0,
        },
        // 3: upLegL
        PartSpec {
            name: "upLegL",
            parent: Some(0),
            half: Vec3::new(0.055, 0.19, 0.055) * s,
            rest_pos: Vec3::new(-0.08, 0.62, 0.0) * s,
            joint_pos: Vec3::new(-0.08, 0.81, 0.0) * s,
            mass: 5.5,
            hinge_x: false,
            limits_deg: [-60.0, 60.0, -60.0, 60.0, -60.0, 60.0],
            stiffness: 1800.0,
            damping: 120.0,
        },
        // 4: upLegR
        PartSpec {
            name: "upLegR",
            parent: Some(0),
            half: Vec3::new(0.055, 0.19, 0.055) * s,
            rest_pos: Vec3::new(0.08, 0.62, 0.0) * s,
            joint_pos: Vec3::new(0.08, 0.81, 0.0) * s,
            mass: 5.5,
            hinge_x: false,
            limits_deg: [-60.0, 60.0, -60.0, 60.0, -60.0, 60.0],
            stiffness: 1800.0,
            damping: 120.0,
        },
        // 5: legL (shin)
        PartSpec {
            name: "legL",
            parent: Some(3),
            half: Vec3::new(0.045, 0.215, 0.04) * s,
            rest_pos: Vec3::new(-0.08, 0.215, 0.0) * s,
            joint_pos: Vec3::new(-0.08, 0.43, 0.0) * s,
            mass: 3.5,
            hinge_x: true,
            limits_deg: [0.0, 150.0, 0.0, 0.0, 0.0, 0.0],
            stiffness: 2800.0,
            damping: 180.0,
        },
        // 6: legR (shin)
        PartSpec {
            name: "legR",
            parent: Some(4),
            half: Vec3::new(0.045, 0.215, 0.04) * s,
            rest_pos: Vec3::new(0.08, 0.215, 0.0) * s,
            joint_pos: Vec3::new(0.08, 0.43, 0.0) * s,
            mass: 3.5,
            hinge_x: true,
            limits_deg: [0.0, 150.0, 0.0, 0.0, 0.0, 0.0],
            stiffness: 2800.0,
            damping: 180.0,
        },
        // 7: upperArmL
        PartSpec {
            name: "upperArmL",
            parent: Some(1),
            half: Vec3::new(0.04, 0.14, 0.04) * s,
            rest_pos: Vec3::new(-0.18, 1.16, 0.0) * s,
            joint_pos: Vec3::new(-0.16, 1.30, 0.0) * s,
            mass: 2.2,
            hinge_x: false,
            limits_deg: [-140.0, 60.0, -45.0, 45.0, -20.0, 120.0],
            stiffness: 500.0,
            damping: 45.0,
        },
        // 8: upperArmR
        PartSpec {
            name: "upperArmR",
            parent: Some(1),
            half: Vec3::new(0.04, 0.14, 0.04) * s,
            rest_pos: Vec3::new(0.18, 1.16, 0.0) * s,
            joint_pos: Vec3::new(0.16, 1.30, 0.0) * s,
            mass: 2.2,
            hinge_x: false,
            limits_deg: [-140.0, 60.0, -45.0, 45.0, -120.0, 20.0],
            stiffness: 500.0,
            damping: 45.0,
        },
        // 9: foreArmL
        PartSpec {
            name: "foreArmL",
            parent: Some(7),
            half: Vec3::new(0.035, 0.13, 0.035) * s,
            rest_pos: Vec3::new(-0.18, 0.89, 0.0) * s,
            joint_pos: Vec3::new(-0.18, 1.02, 0.0) * s,
            mass: 1.6,
            hinge_x: false,
            limits_deg: [-60.0, 60.0, -60.0, 60.0, -60.0, 60.0],
            stiffness: 1800.0,
            damping: 120.0,
        },
        // 10: foreArmR
        PartSpec {
            name: "foreArmR",
            parent: Some(8),
            half: Vec3::new(0.035, 0.13, 0.035) * s,
            rest_pos: Vec3::new(0.18, 0.89, 0.0) * s,
            joint_pos: Vec3::new(0.18, 1.02, 0.0) * s,
            mass: 1.6,
            hinge_x: false,
            limits_deg: [-60.0, 60.0, -60.0, 60.0, -60.0, 60.0],
            stiffness: 1800.0,
            damping: 120.0,
        },
    ]
}

/// Precomputed surface contact points for a part (`ACTOR_SIDE = 4` grid matching `voxel-contacts.ts`).
struct PartPoints {
    local: Vec<Vec3>,
    out_dir: Vec<Vec3>,
}

fn build_part_points(half: Vec3) -> PartPoints {
    let size = half * 2.0;
    let spacing = 0.02_f32;
    let sx = ((size.x / spacing).ceil() as usize).clamp(1, ACTOR_SIDE);
    let sy = ((size.y / spacing).ceil() as usize).clamp(1, ACTOR_SIDE);
    let sz = ((size.z / spacing).ceil() as usize).clamp(1, ACTOR_SIDE);
    let mut local = Vec::new();
    let mut out_dir = Vec::new();
    for pass in 0..2 {
        for a in 0..=sx {
            for b in 0..=sy {
                for c in 0..=sz {
                    if a != 0 && a != sx && b != 0 && b != sy && c != 0 && c != sz {
                        continue;
                    }
                    let corner = (a == 0 || a == sx) && (b == 0 || b == sy) && (c == 0 || c == sz);
                    if corner != (pass == 0) {
                        continue;
                    }
                    let p = Vec3::new(
                        -half.x + size.x * (a as f32) / (sx as f32),
                        -half.y + size.y * (b as f32) / (sy as f32),
                        -half.z + size.z * (c as f32) / (sz as f32),
                    );
                    let ex = if a == 0 { -1.0 } else if a == sx { 1.0 } else { 0.0 };
                    let ey = if b == 0 { -1.0 } else if b == sy { 1.0 } else { 0.0 };
                    let ez = if c == 0 { -1.0 } else if c == sz { 1.0 } else { 0.0 };
                    let d = Vec3::new(ex, ey, ez).normalize_or_zero();
                    local.push(p);
                    out_dir.push(d);
                }
            }
        }
    }
    PartPoints { local, out_dir }
}

struct BodyContactTask {
    body_idx: usize,
    pos: Vec3,
    rot: Quat,
    linvel: Vec3,
    angvel: Vec3,
    part_kind: usize,
    half_extent: f32,
}

#[derive(Clone, Copy)]
struct ProxyPose {
    surface: Vec3,
    normal: Vec3,
}

struct BodyContactOut {
    body_idx: usize,
    proxies: Vec<ProxyPose>,
    points: u64,
    rays: u64,
    lookups: u64,
}

#[inline]
fn eval_body_contacts(
    task: &BodyContactTask,
    arena: &StaticArena,
    part_points: &[PartPoints; 11],
    dt: f32,
) -> BodyContactOut {
    let pts = &part_points[task.part_kind];
    let mut proxies: Vec<ProxyPose> = Vec::with_capacity(16);
    let mut points = 0u64;
    let mut rays = 0u64;
    let mut lookups = 0u64;

    // Fast skip if the entire body is well above the floor AND away from walls/obstacles.
    let near_wall = task.pos.x.abs() > arena.half - 0.8
        || task.pos.z.abs() > arena.half - 0.8
        || (task.pos.x.abs() < 2.2 && task.pos.z.abs() < 0.8)
        || (task.pos.x > arena.half * 0.5 - 0.6 && task.pos.z > arena.half * 0.5 - 0.6);
    if !near_wall && task.pos.y - task.half_extent > MARGIN + task.linvel.y.abs() * dt + 0.04 {
        return BodyContactOut {
            body_idx: task.body_idx,
            proxies,
            points,
            rays,
            lookups,
        };
    }

    for (i, &lp) in pts.local.iter().enumerate() {
        let wp = task.pos + task.rot * lp;
        let out_w = task.rot * pts.out_dir[i];
        let v_pt = task.linvel + task.angvel.cross(wp - task.pos);
        let reach = (v_pt.length() * dt).max(MARGIN);

        // Height skip above concrete floor when away from walls (matching Session 102 `pointsplaces`).
        if !near_wall && wp.y > reach + 0.01 {
            continue;
        }
        points += 1;

        let mut hit: Option<(Vec3, Vec3)> = None;
        if arena.at(wp, &mut lookups) != 0 {
            if let Some((n, depth)) = arena.contact_inside(wp, &mut lookups) {
                hit = Some((wp + n * depth, n));
            }
        } else {
            // Speculative ray along point motion or downward/outward within reach.
            let dir = if v_pt.length_squared() > 1e-4 {
                v_pt.normalize()
            } else {
                Vec3::NEG_Y
            };
            if dir.dot(out_w) > -0.2 {
                rays += 1;
                if let Some((t, n)) = arena.ray(wp, dir, reach, &mut lookups) {
                    hit = Some((wp + dir * t, n));
                }
            }
        }

        if let Some((surf, normal)) = hit {
            let covered = proxies
                .iter()
                .any(|ex| ex.normal.dot(normal) > 0.85 && (ex.surface - surf).length_squared() < COVERED_SQ);
            if !covered {
                proxies.push(ProxyPose { surface: surf, normal });
                if proxies.len() >= MAX_CONTACTS {
                    break;
                }
            }
        }
    }

    BodyContactOut {
        body_idx: task.body_idx,
        proxies,
        points,
        rays,
        lookups,
    }
}

#[inline]
fn quat_from_normal(n: Vec3) -> Quat {
    let dot = Vec3::Y.dot(n);
    if dot > 0.9999 {
        Quat::IDENTITY
    } else if dot < -0.9999 {
        Quat::from_rotation_x(std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(Vec3::Y, n)
    }
}

struct Fighter {
    bodies: [RigidBodyHandle; 11],
    heading: f32,
}

fn bench_ragdolls(n_fighters: usize, warm_steps: usize, measure_steps: usize, parallel_contacts: bool) {
    let half = ((n_fighters as f32).sqrt().ceil() * 1.1).max(5.0);
    let arena = StaticArena::new(half);
    let parts = humanoid_parts(0.8);
    let part_points: [PartPoints; 11] = std::array::from_fn(|i| build_part_points(parts[i].half));
    let pts_per_fighter: usize = part_points.iter().map(|p| p.local.len()).sum();

    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut islands = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut ccd = CCDSolver::new();
    let mut pipeline = PhysicsPipeline::new();

    let mut params = IntegrationParameters::default();
    params.dt = 1.0 / 60.0;
    params.num_solver_iterations = 8;

    // Fixed carrier body holding all voxel-contact proxy colliders.
    let carrier = bodies.insert(RigidBodyBuilder::fixed().build());

    let side = (n_fighters as f32).sqrt().ceil() as usize;
    let gap = (2.0 * half - 1.5) / (side as f32);
    let mut fighters = Vec::with_capacity(n_fighters);
    let mut all_bodies: Vec<(RigidBodyHandle, usize, usize)> = Vec::with_capacity(n_fighters * 11);
    let mut proxy_pools: Vec<(Vec<ColliderHandle>, usize)> = Vec::with_capacity(n_fighters * 11);

    for f_idx in 0..n_fighters {
        let fx = -half + 0.75 + gap * ((f_idx % side) as f32 + 0.5);
        let fz = -half + 0.75 + gap * ((f_idx / side) as f32 + 0.5);
        let yaw_deg = ((f_idx * 53) % 360) as f32;
        let yaw = yaw_deg.to_radians();
        let rot = Quat::from_rotation_y(yaw);
        let base = Vec3::new(fx, 0.02, fz);

        // Group bitmask: fighters collide with proxies & other fighters, NOT self-parts.
        let group_bit = 1u32 << (f_idx % 31);
        let membership = Group::from_bits_truncate(group_bit);
        let filter = Group::from_bits_truncate(!group_bit);

        let mut f_bodies = [RigidBodyHandle::invalid(); 11];
        for (p_idx, ps) in parts.iter().enumerate() {
            let wp = base + rot * ps.rest_pos;
            let rb = RigidBodyBuilder::dynamic()
                .translation(Vector::new(wp.x, wp.y, wp.z))
                .rotation(Vector::new(0.0, yaw, 0.0))
                .linear_damping(0.25)
                .angular_damping(1.5)
                .build();
            let handle = bodies.insert(rb);
            f_bodies[p_idx] = handle;

            // Attach 3 sub-cuboid colliders per part (~33 colliders/fighter, matching TS ~3.5/part).
            let sub_hy = ps.half.y / 3.0;
            for k in -1..=1 {
                let col = ColliderBuilder::cuboid(ps.half.x, sub_hy, ps.half.z)
                    .translation(Vector::new(0.0, (k as f32) * 2.0 * sub_hy, 0.0))
                    .mass(ps.mass / 3.0)
                    .friction(0.7)
                    .collision_groups(InteractionGroups::new(membership, filter, InteractionTestMode::And))
                    .build();
                colliders.insert_with_parent(col, handle, &mut bodies);
            }

            let body_slot = all_bodies.len();
            all_bodies.push((handle, p_idx, f_idx));
            proxy_pools.push((Vec::new(), 0));
            debug_assert_eq!(body_slot + 1, all_bodies.len());
        }

        // Connect joints with limits & position motors matching `active-ragdoll-bench.mjs`.
        for (p_idx, ps) in parts.iter().enumerate() {
            let Some(parent_idx) = ps.parent else { continue };
            let p_parent = parts[parent_idx].rest_pos;
            let p_child = ps.rest_pos;
            let la = ps.joint_pos - p_parent;
            let lb = ps.joint_pos - p_child;

            if ps.hinge_x {
                let mut j = RevoluteJointBuilder::new(Vector::X)
                    .local_anchor1(Vector::new(la.x, la.y, la.z))
                    .local_anchor2(Vector::new(lb.x, lb.y, lb.z))
                    .limits([ps.limits_deg[0].to_radians(), ps.limits_deg[1].to_radians()])
                    .motor_position(0.0, ps.stiffness, ps.damping)
                    .contacts_enabled(false)
                    .build();
                j.set_motor_model(MotorModel::AccelerationBased);
                impulse_joints.insert(f_bodies[parent_idx], f_bodies[p_idx], j, true);
            } else {
                let mut j = SphericalJointBuilder::new()
                    .local_anchor1(Vector::new(la.x, la.y, la.z))
                    .local_anchor2(Vector::new(lb.x, lb.y, lb.z))
                    .limits(JointAxis::AngX, [ps.limits_deg[0].to_radians(), ps.limits_deg[1].to_radians()])
                    .limits(JointAxis::AngY, [ps.limits_deg[2].to_radians(), ps.limits_deg[3].to_radians()])
                    .limits(JointAxis::AngZ, [ps.limits_deg[4].to_radians(), ps.limits_deg[5].to_radians()])
                    .contacts_enabled(false)
                    .build();
                for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
                    j.set_motor_model(axis, MotorModel::AccelerationBased);
                    j.set_motor_position(axis, 0.0, ps.stiffness, ps.damping);
                }
                impulse_joints.insert(f_bodies[parent_idx], f_bodies[p_idx], j, true);
            }
        }

        fighters.push(Fighter {
            bodies: f_bodies,
            heading: yaw,
        });
    }

    let mut rng = Xorshift32::new(303);
    let pace = 2.6_f32;
    let stand = 0.87_f32;
    let dt = params.dt;

    let mut step_times = Vec::with_capacity(measure_steps);
    let mut rapier_times = Vec::with_capacity(measure_steps);
    let mut sum_contacts = 0.0_f64;
    let mut sum_rapier = 0.0_f64;
    let mut sum_rules = 0.0_f64;
    let mut sum_points = 0u64;
    let mut sum_rays = 0u64;
    let mut sum_lookups = 0u64;
    let mut total_proxies = 0u64;

    let total_steps = warm_steps + measure_steps;
    let mut tasks: Vec<BodyContactTask> = Vec::with_capacity(all_bodies.len());

    for step in 0..total_steps {
        let t_step = Instant::now();

        // 1. Step rules (2D drive): compute CoM, floor raycast, steer heading, write target velocities.
        let t_rules = Instant::now();
        let mut rule_lookups = 0u64;
        for f in &mut fighters {
            let mut m = 0.0_f32;
            let mut v_com = Vec3::ZERO;
            let mut c_com = Vec3::ZERO;
            let mut part_pos = [Vec3::ZERO; 11];
            for (i, &bh) in f.bodies.iter().enumerate() {
                let rb = &bodies[bh];
                let p = rb.translation();
                let lv = rb.linvel();
                let pm = rb.mass();
                let pv = Vec3::new(p.x, p.y, p.z);
                part_pos[i] = pv;
                m += pm;
                v_com += Vec3::new(lv.x, lv.y, lv.z) * pm;
                c_com += pv * pm;
            }
            if m <= 0.0 {
                continue;
            }
            v_com /= m;
            c_com /= m;

            if rng.next_f64() < 0.01 {
                f.heading += ((rng.next_f64() - 0.5) * 2.0) as f32;
            }
            if c_com.x.abs() > half - 1.2 || c_com.z.abs() > half - 1.2 {
                f.heading = (-c_com.x).atan2(-c_com.z) + ((rng.next_f64() - 0.5) * 0.6) as f32;
            }
            let tx = f.heading.sin() * pace;
            let tz = f.heading.cos() * pace;

            let hips_rb = &bodies[f.bodies[0]];
            let hp = part_pos[0];
            let hr = hips_rb.rotation();
            let hq = Quat::from_xyzw(hr.x, hr.y, hr.z, hr.w);
            let up = hq * Vec3::Y;
            let fwd = hq * Vec3::Z;
            let yaw = fwd.x.atan2(fwd.z);
            let err = (f.heading - yaw).sin().atan2((f.heading - yaw).cos());

            let floor_t = arena.ray(hp, Vec3::NEG_Y, 3.0, &mut rule_lookups).map(|(t, _)| t);
            let w_ang = Vec3::new(-8.0 * up.z, (4.0 * err).clamp(-3.0, 3.0), 8.0 * up.x);
            let lx = v_com.x + (tx - v_com.x) * 0.2;
            let lz = v_com.z + (tz - v_com.z) * 0.2;
            let ly = match floor_t {
                Some(t) if t < 1.2 => ((stand - t) * 6.0).clamp(-2.0, 2.0),
                _ => v_com.y.min(1.0),
            };
            let l_vel = Vec3::new(lx, ly, lz);

            for (i, &bh) in f.bodies.iter().enumerate() {
                let r = part_pos[i] - c_com;
                let pv = l_vel + w_ang.cross(r);
                let rb = &mut bodies[bh];
                rb.set_linvel(Vector::new(pv.x, pv.y, pv.z), true);
                rb.set_angvel(Vector::new(w_ang.x, w_ang.y, w_ang.z), true);
            }
        }
        let dt_rules = t_rules.elapsed().as_secs_f64() * 1000.0;

        // 2. VoxelContacts: extract awake body snapshots, evaluate static voxel contacts (1T or Rayon), update Rapier proxies.
        let t_contacts = Instant::now();
        tasks.clear();
        for (body_idx, &(bh, part_kind, _f_idx)) in all_bodies.iter().enumerate() {
            let rb = &bodies[bh];
            if rb.is_sleeping() {
                continue;
            }
            let tr = rb.translation();
            let ro = rb.rotation();
            let lv = rb.linvel();
            let av = rb.angvel();
            tasks.push(BodyContactTask {
                body_idx,
                pos: Vec3::new(tr.x, tr.y, tr.z),
                rot: Quat::from_xyzw(ro.x, ro.y, ro.z, ro.w),
                linvel: Vec3::new(lv.x, lv.y, lv.z),
                angvel: Vec3::new(av.x, av.y, av.z),
                part_kind,
                half_extent: parts[part_kind].half.length(),
            });
        }

        let outputs: Vec<BodyContactOut> = if parallel_contacts {
            tasks
                .par_iter()
                .map(|t| eval_body_contacts(t, &arena, &part_points, dt))
                .collect()
        } else {
            tasks
                .iter()
                .map(|t| eval_body_contacts(t, &arena, &part_points, dt))
                .collect()
        };

        // Apply proxy collider poses directly in Rapier (zero JS/WASM boundary!).
        let mut step_pts = 0u64;
        let mut step_rays = 0u64;
        let mut step_lookups = rule_lookups;
        let mut step_proxies = 0u64;

        for out in outputs {
            step_pts += out.points;
            step_rays += out.rays;
            step_lookups += out.lookups;
            step_proxies += out.proxies.len() as u64;

            let f_idx = all_bodies[out.body_idx].2;
            let owner_group = Group::from_bits_truncate(1u32 << (f_idx % 31));
            let (pool, enabled) = &mut proxy_pools[out.body_idx];
            let needed = out.proxies.len();

            while pool.len() < needed {
                let col = ColliderBuilder::cuboid(HALF_PROXY, THICK_PROXY, HALF_PROXY)
                    .friction(0.7)
                    .collision_groups(InteractionGroups::new(Group::GROUP_32, owner_group, InteractionTestMode::And))
                    .build();
                let ch = colliders.insert_with_parent(col, carrier, &mut bodies);
                pool.push(ch);
            }
            for (i, pp) in out.proxies.iter().enumerate() {
                let center = pp.surface - pp.normal * THICK_PROXY;
                let q = quat_from_normal(pp.normal);
                let col = &mut colliders[pool[i]];
                col.set_enabled(true);
                col.set_position_wrt_parent(Pose::from_parts(
                    Vector::new(center.x, center.y, center.z),
                    Rotation::from_xyzw(q.x, q.y, q.z, q.w),
                ));
            }
            if *enabled > needed {
                for i in needed..*enabled {
                    colliders[pool[i]].set_enabled(false);
                }
            }
            *enabled = needed;
        }
        let dt_contacts = t_contacts.elapsed().as_secs_f64() * 1000.0;

        // 3. In-process rapier3d step (`simd8` + `parallel`).
        let t_rapier = Instant::now();
        let gravity = Vector::new(0.0, -9.81, 0.0);
        pipeline.step(
            gravity,
            &params,
            &mut islands,
            &mut broad_phase,
            &mut narrow_phase,
            &mut bodies,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            &mut ccd,
            &(),
            &(),
        );
        let dt_rapier = t_rapier.elapsed().as_secs_f64() * 1000.0;
        let dt_step = t_step.elapsed().as_secs_f64() * 1000.0;

        if step >= warm_steps {
            step_times.push(dt_step);
            rapier_times.push(dt_rapier);
            sum_contacts += dt_contacts;
            sum_rapier += dt_rapier;
            sum_rules += dt_rules;
            sum_points += step_pts;
            sum_rays += step_rays;
            sum_lookups += step_lookups;
            total_proxies += step_proxies;
        }
    }

    step_times.sort_by(|a, b| a.total_cmp(b));
    rapier_times.sort_by(|a, b| a.total_cmp(b));
    let q = |v: &[f64], p: f64| v[((v.len() as f64) * p).floor().min((v.len() - 1) as f64) as usize];
    let p50 = q(&step_times, 0.50);
    let p95 = q(&step_times, 0.95);
    let p99 = q(&step_times, 0.99);
    let max = *step_times.last().unwrap_or(&0.0);
    let r_p50 = q(&rapier_times, 0.50);
    let r_p95 = q(&rapier_times, 0.95);
    let m = measure_steps as f64;
    let nf = n_fighters as f64;
    let mode = if parallel_contacts { "parallel" } else { "1-thread" };

    println!(
        "  {n_fighters:>2} fighters ({mode:<8}): p50={p50:5.2}ms  p95={p95:5.2}ms  p99={p99:5.2}ms  max={max:5.2}ms  | ms/fighter={:.3} | contacts={:.2}ms  rapier={:.2}ms (p50={r_p50:.2} p95={r_p95:.2})  rules={:.2}ms | per-fighter: pts={:.0}/{pts_per_fighter} rays={:.0} reads={:.0} proxies={:.1}",
        p50 / nf,
        sum_contacts / m,
        sum_rapier / m,
        sum_rules / m,
        (sum_points as f64) / (m * nf),
        (sum_rays as f64) / (m * nf),
        (sum_lookups as f64) / (m * nf),
        (total_proxies as f64) / (m * nf),
    );
}

pub fn run(args: &[String]) -> ExitCode {
    let counts: Vec<usize> = flag_value(args, "count")
        .unwrap_or("16,32,64")
        .split(',')
        .filter_map(|s| s.parse().ok())
        .collect();
    let warm: usize = flag_value(args, "warm").and_then(|s| s.parse().ok()).unwrap_or(120);
    let steps: usize = flag_value(args, "steps").and_then(|s| s.parse().ok()).unwrap_or(300);

    println!(
        "=== Phase 0.3: Native Rust Active Ragdoll Benchmark (warm={warm}, steps={steps}, threads={}) ===",
        rayon::current_num_threads()
    );
    for &n in &counts {
        bench_ragdolls(n, warm, steps, false);
        bench_ragdolls(n, warm, steps, true);
    }
    ExitCode::SUCCESS
}
