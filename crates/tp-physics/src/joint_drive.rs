//! Implicit rigid-side joint drive & upright balance solver (`joint-drive.ts`, Phase 38).
//!
//! Drives spherical and hinge joints toward arbitrary target quaternions while conserving linear
//! and angular momentum across articulated trees. Each joint solves a 6×6 coupled linear/angular
//! impulse system on its two rigid subtrees so every other joint's relative velocity stays
//! undisturbed and joints superpose cleanly. Grounded subtrees pivot around their ground contact.

use glam::{DMat3, DQuat, DVec3};
use rapier3d::prelude::{ImpulseJointHandle, RigidBodyHandle, RigidBodySet, Vector};
use rustc_hash::FxHashMap;

/// Input specification for one driven joint.
#[derive(Debug, Clone)]
pub struct DrivenJoint {
    pub handle: ImpulseJointHandle,
    pub body_a: RigidBodyHandle,
    pub body_b: RigidBodyHandle,
    /// Anchor on `body_a` in `body_a`'s local frame (metres).
    pub anchor_a: DVec3,
    /// Object rotation relative to `body_a`'s frame.
    pub frame_a: DQuat,
    /// Object rotation relative to `body_b`'s frame.
    pub frame_b: DQuat,
    /// `body_b`'s object rotation in `body_a`'s object frame at joint zero.
    pub zero: DQuat,
    /// Target rotation from joint zero.
    pub aim: DQuat,
    /// Optional hinge axis in `body_a`'s object frame.
    pub hinge: Option<DVec3>,
    pub stiffness: f64,
    pub damping: f64,
}

/// External upright balancing torque applied to a group of bodies as a rigid whole.
#[derive(Debug, Clone)]
pub struct UprightPull {
    pub part: RigidBodyHandle,
    pub frame: DQuat,
    pub bodies: Vec<RigidBodyHandle>,
    pub stiffness: f64,
    pub damping: f64,
}

/// Diagnostic summary returned by [`drive_joints`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DriveStats {
    pub driven: u32,
    pub skipped: u32,
    pub largest: f64,
    pub held: u32,
    pub rested: u32,
}

#[derive(Debug, Clone)]
struct BodyData {
    handle: RigidBodyHandle,
    mass: f64,
    com: DVec3,
    inertia: DMat3,
    dyn_ok: bool,
    v: DVec3,
    w: DVec3,
    q: DQuat,
    dv: DVec3,
    dw: DVec3,
    mark_b: u32,
    mark_a: u32,
}

/// Rotation vector taking quaternion `q` to `p` along the shortest arc (`p = exp(theta) * q`).
#[inline]
fn turn_vector(p: DQuat, q: DQuat) -> DVec3 {
    let r = p * q.conjugate();
    let sign = if r.w < 0.0 { -1.0 } else { 1.0 };
    let v = DVec3::new(r.x, r.y, r.z);
    let len = v.length();
    if len < 1e-12 {
        return DVec3::ZERO;
    }
    let theta = 2.0 * len.atan2(sign * r.w);
    v * (sign * theta / len)
}

#[inline]
fn invert_mat3(m: DMat3) -> Option<DMat3> {
    let det = m.determinant();
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv = m.inverse();
    if inv.is_finite() { Some(inv) } else { None }
}

fn fetch_body(
    handle: RigidBodyHandle,
    bodies: &RigidBodySet,
    cache: &mut FxHashMap<RigidBodyHandle, usize>,
    pool: &mut Vec<BodyData>,
) -> Option<usize> {
    if let Some(&idx) = cache.get(&handle) {
        return Some(idx);
    }
    let rb = bodies.get(handle)?;
    let is_dyn = rb.is_dynamic() && rb.is_enabled();
    let mass = rb.mass() as f64;
    let mp = rb.mass_properties();
    let s = mp.effective_world_inv_inertia;
    // `effective_world_inv_inertia` in Rapier 0.36 is the world inverse inertia tensor (symmetric 3x3).
    let inv_i = DMat3::from_cols(
        DVec3::new(s.m11 as f64, s.m12 as f64, s.m13 as f64),
        DVec3::new(s.m12 as f64, s.m22 as f64, s.m23 as f64),
        DVec3::new(s.m13 as f64, s.m23 as f64, s.m33 as f64),
    );
    let inertia_opt = invert_mat3(inv_i);
    let c = rb.center_of_mass();
    let v = rb.linvel();
    let w = rb.angvel();
    let r = rb.rotation();
    let idx = pool.len();
    pool.push(BodyData {
        handle,
        mass,
        com: DVec3::new(c.x as f64, c.y as f64, c.z as f64),
        inertia: inertia_opt.unwrap_or(DMat3::ZERO),
        dyn_ok: is_dyn && inertia_opt.is_some() && mass > 0.0 && mass.is_finite(),
        v: DVec3::new(v.x as f64, v.y as f64, v.z as f64),
        w: DVec3::new(w.x as f64, w.y as f64, w.z as f64),
        q: DQuat::from_xyzw(r.x as f64, r.y as f64, r.z as f64, r.w as f64),
        dv: DVec3::ZERO,
        dw: DVec3::ZERO,
        mark_b: 0,
        mark_a: 0,
    });
    cache.insert(handle, idx);
    Some(idx)
}

struct SideMass {
    mass: f64,
    com: DVec3,
    inv_inertia: Option<DMat3>,
    held: bool,
}

fn compute_side(indices: &[usize], pool: &[BodyData]) -> SideMass {
    let mut mass = 0.0;
    let mut com = DVec3::ZERO;
    let mut held = false;
    for &idx in indices {
        let d = &pool[idx];
        if !d.dyn_ok {
            held = true;
        }
        mass += d.mass;
        com += d.com * d.mass;
    }
    if mass > 0.0 {
        com /= mass;
    }
    let mut inertia = DMat3::ZERO;
    for &idx in indices {
        let d = &pool[idx];
        let r = d.com - com;
        let r2 = r.length_squared();
        let shift = DMat3::from_cols(
            DVec3::new(r2 - r.x * r.x, -r.x * r.y, -r.x * r.z),
            DVec3::new(-r.y * r.x, r2 - r.y * r.y, -r.y * r.z),
            DVec3::new(-r.z * r.x, -r.z * r.y, r2 - r.z * r.z),
        ) * d.mass;
        inertia += d.inertia + shift;
    }
    SideMass {
        mass,
        com,
        inv_inertia: invert_mat3(inertia),
        held,
    }
}

/// Solve 6×6 linear system `A * x = y` with partial pivoting.
fn solve_6x6(a: &mut [[f64; 6]; 6], y: &mut [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..6 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !(best > 1e-14) {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            y.swap(col, piv);
        }
        let diag = a[col][col];
        for r in 0..6 {
            if r == col {
                continue;
            }
            let f = a[r][col] / diag;
            if f == 0.0 {
                continue;
            }
            for c in col..6 {
                a[r][c] -= f * a[col][c];
            }
            y[r] -= f * y[col];
        }
    }
    let mut out = [0.0; 6];
    for r in 0..6 {
        let v = y[r] / a[r][r];
        if !v.is_finite() {
            return None;
        }
        out[r] = v;
    }
    Some(out)
}

/// Adjacency edge in the articulated joint graph.
#[derive(Debug, Clone, Copy)]
pub struct JointEdge {
    pub other: RigidBodyHandle,
    pub joint: ImpulseJointHandle,
}

/// Drive all spherical/hinge joint targets and upright pulls before a Rapier step.
pub fn drive_joints(
    bodies: &mut RigidBodySet,
    joints: &[DrivenJoint],
    uprights: &[UprightPull],
    adjacency: &FxHashMap<RigidBodyHandle, Vec<JointEdge>>,
    dt: f64,
    still_threshold: f64,
    ground: Option<&FxHashMap<RigidBodyHandle, DVec3>>,
) -> DriveStats {
    let mut stats = DriveStats::default();
    if (joints.is_empty() && uprights.is_empty()) || dt <= 0.0 {
        return stats;
    }

    let mut cache: FxHashMap<RigidBodyHandle, usize> = FxHashMap::default();
    let mut pool: Vec<BodyData> = Vec::with_capacity(joints.len() * 2 + uprights.len() * 2);
    let mut list_b: Vec<usize> = Vec::with_capacity(16);
    let mut list_a: Vec<usize> = Vec::with_capacity(16);
    let mut stack: Vec<usize> = Vec::with_capacity(16);
    let mut mark_seq: u32 = 0;

    for j in joints {
        let (Some(idx_a), Some(idx_b)) = (
            fetch_body(j.body_a, bodies, &mut cache, &mut pool),
            fetch_body(j.body_b, bodies, &mut cache, &mut pool),
        ) else {
            stats.skipped += 1;
            continue;
        };
        if !pool[idx_a].dyn_ok && !pool[idx_b].dyn_ok {
            stats.skipped += 1;
            continue;
        }

        // Partition the articulated tree into side B and side A by BFS skipping joint `j.handle`.
        mark_seq += 1;
        list_b.clear();
        list_a.clear();
        stack.clear();

        pool[idx_b].mark_b = mark_seq;
        list_b.push(idx_b);
        stack.push(idx_b);
        while let Some(u) = stack.pop() {
            let h = pool[u].handle;
            if let Some(edges) = adjacency.get(&h) {
                for &e in edges {
                    if e.joint == j.handle {
                        continue;
                    }
                    if let Some(v) = fetch_body(e.other, bodies, &mut cache, &mut pool) {
                        if pool[v].mark_b != mark_seq {
                            pool[v].mark_b = mark_seq;
                            list_b.push(v);
                            stack.push(v);
                        }
                    }
                }
            }
        }
        // Closed kinematic loop -> skip.
        if pool[idx_a].mark_b == mark_seq {
            stats.skipped += 1;
            continue;
        }

        pool[idx_a].mark_a = mark_seq;
        list_a.push(idx_a);
        stack.push(idx_a);
        while let Some(u) = stack.pop() {
            let h = pool[u].handle;
            if let Some(edges) = adjacency.get(&h) {
                for &e in edges {
                    if e.joint == j.handle {
                        continue;
                    }
                    if let Some(v) = fetch_body(e.other, bodies, &mut cache, &mut pool) {
                        if pool[v].mark_a != mark_seq && pool[v].mark_b != mark_seq {
                            pool[v].mark_a = mark_seq;
                            list_a.push(v);
                            stack.push(v);
                        }
                    }
                }
            }
        }

        // Compute orientation error & implicit spring velocity increment.
        let qa = pool[idx_a].q * j.frame_a;
        let qb = pool[idx_b].q * j.frame_b;
        let want = (qa * j.zero) * j.aim;
        let err = turn_vector(want, qb);
        let rel = pool[idx_b].w - pool[idx_a].w;
        let k = j.stiffness;
        let c = j.damping;
        let f = 1.0 / (1.0 + c * dt + k * dt * dt);

        let ask = if let Some(hinge) = j.hinge {
            let h_world = (qa * hinge).normalize_or_zero();
            if h_world == DVec3::ZERO {
                stats.skipped += 1;
                continue;
            }
            let s = (k * err.dot(h_world) * dt - c * rel.dot(h_world) * dt) * f;
            h_world * s
        } else {
            (err * (k * dt) - rel * (c * dt)) * f
        };
        if !ask.is_finite() {
            stats.skipped += 1;
            continue;
        }
        if err.length() < 0.0175 && rel.length() < 0.05 {
            continue;
        }

        let ta = bodies[j.body_a].translation();
        let pivot = DVec3::new(ta.x as f64, ta.y as f64, ta.z as f64) + pool[idx_a].q * j.anchor_a;

        let sb = compute_side(&list_b, &pool);
        let sa = compute_side(&list_a, &pool);
        if sb.inv_inertia.is_none() || (sa.inv_inertia.is_none() && !sa.held) || sb.held {
            stats.skipped += 1;
            continue;
        }

        let (on_a, on_b) = if let Some(g) = ground {
            (
                list_a.iter().any(|&i| g.contains_key(&pool[i].handle)),
                list_b.iter().any(|&i| g.contains_key(&pool[i].handle)),
            )
        } else {
            (false, false)
        };

        let alone_b = sa.held || sa.inv_inertia.is_none() || (on_a && !on_b);
        let alone_a = !alone_b && on_b && !on_a;
        if alone_a || (alone_b && !sa.held && sa.inv_inertia.is_some()) {
            stats.held += 1;
        }

        let (wb, vb, wa, va) = if alone_a {
            (DVec3::ZERO, DVec3::ZERO, -ask, DVec3::ZERO)
        } else if alone_b {
            (ask, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO)
        } else {
            let inv_b = sb.inv_inertia.unwrap();
            let inv_a = sa.inv_inertia.unwrap();
            let ds = pivot - sb.com;
            let dr = pivot - sa.com;

            let effect = |l: DVec3, f_vec: DVec3| -> (DVec3, DVec3, DVec3, DVec3, [f64; 6]) {
                let ws = inv_b * (l + ds.cross(f_vec));
                let wr = inv_a * (-l - dr.cross(f_vec));
                let vs = f_vec / sb.mass;
                let vr = -f_vec / sa.mass;
                let dw_rel = ws - wr;
                let dv_piv = (vs + ws.cross(ds)) - (vr + wr.cross(dr));
                (ws, vs, wr, vr, [dw_rel.x, dw_rel.y, dw_rel.z, dv_piv.x, dv_piv.y, dv_piv.z])
            };

            let mut mat = [[0.0f64; 6]; 6];
            for col in 0..6 {
                let mut e = [0.0; 6];
                e[col] = 1.0;
                let (_, _, _, _, out) = effect(
                    DVec3::new(e[0], e[1], e[2]),
                    DVec3::new(e[3], e[4], e[5]),
                );
                for r in 0..6 {
                    mat[r][col] = out[r];
                }
            }
            let mut rhs = [ask.x, ask.y, ask.z, 0.0, 0.0, 0.0];
            let Some(sol) = solve_6x6(&mut mat, &mut rhs) else {
                stats.skipped += 1;
                continue;
            };
            let (ws, vs, wr, vr, _) = effect(
                DVec3::new(sol[0], sol[1], sol[2]),
                DVec3::new(sol[3], sol[4], sol[5]),
            );
            (ws, vs, wr, vr)
        };

        if !alone_a {
            let about = if alone_b { pivot } else { sb.com };
            for &i in &list_b {
                if !pool[i].dyn_ok {
                    continue;
                }
                let lin = wb.cross(pool[i].com - about);
                pool[i].dw += wb;
                pool[i].dv += if alone_b { lin } else { vb + lin };
            }
        }
        if !alone_b {
            let about = if alone_a { pivot } else { sa.com };
            for &i in &list_a {
                if !pool[i].dyn_ok {
                    continue;
                }
                let lin = wa.cross(pool[i].com - about);
                pool[i].dw += wa;
                pool[i].dv += if alone_a { lin } else { va + lin };
            }
        }
        stats.driven += 1;
    }

    // Upright pulls: turn each body group as a rigid whole toward world +Y.
    for u in uprights {
        let Some(p_idx) = fetch_body(u.part, bodies, &mut cache, &mut pool) else {
            continue;
        };
        if !pool[p_idx].dyn_ok {
            continue;
        }
        let mut group_idxs = Vec::with_capacity(u.bodies.len());
        for &bh in &u.bodies {
            if let Some(i) = fetch_body(bh, bodies, &mut cache, &mut pool) {
                if pool[i].dyn_ok {
                    group_idxs.push(i);
                }
            }
        }
        if group_idxs.is_empty() {
            continue;
        }

        let up = (pool[p_idx].q * u.frame) * DVec3::Y;
        let ax = up.cross(DVec3::Y);
        let s = ax.length();
        let th = s.atan2(up.y);
        let n = if s > 1e-9 { ax / s } else { DVec3::ZERO };
        let k = u.stiffness;
        let c = u.damping;
        let f = 1.0 / (1.0 + c * dt + k * dt * dt);
        let w = pool[p_idx].w + pool[p_idx].dw;
        let dw = DVec3::new(
            (k * th * n.x * dt - c * w.x * dt) * f,
            0.0,
            (k * th * n.z * dt - c * w.z * dt) * f,
        );
        if !dw.is_finite() {
            continue;
        }

        let side = compute_side(&group_idxs, &pool);
        let mut about = side.com;
        if let Some(g) = ground {
            let mut count = 0usize;
            let mut mean = DVec3::ZERO;
            for &i in &group_idxs {
                if let Some(&gp) = g.get(&pool[i].handle) {
                    count += 1;
                    mean += (gp - mean) / (count as f64);
                }
            }
            if count > 0 {
                about = mean;
                stats.rested += 1;
            }
        }
        for &i in &group_idxs {
            let lin = dw.cross(pool[i].com - about);
            pool[i].dw += dw;
            pool[i].dv += lin;
        }
        stats.driven += 1;
    }

    // Apply impulses group by group only when max change exceeds `still_threshold` (so calm groups sleep).
    let mut parent_uf: FxHashMap<RigidBodyHandle, RigidBodyHandle> = FxHashMap::default();
    let find = |mut h: RigidBodyHandle, uf: &FxHashMap<RigidBodyHandle, RigidBodyHandle>| {
        while let Some(&p) = uf.get(&h) {
            if p == h {
                break;
            }
            h = p;
        }
        h
    };
    for (&h, edges) in adjacency {
        parent_uf.entry(h).or_insert(h);
        for &e in edges {
            parent_uf.entry(e.other).or_insert(e.other);
            let ra = find(h, &parent_uf);
            let rb = find(e.other, &parent_uf);
            if ra != rb {
                parent_uf.insert(ra, rb);
            }
        }
    }

    let mut group_max: FxHashMap<RigidBodyHandle, f64> = FxHashMap::default();
    for d in &pool {
        if !d.dyn_ok {
            continue;
        }
        let big = d.dw.abs().max_element().max(d.dv.abs().max_element());
        let root = find(d.handle, &parent_uf);
        let entry = group_max.entry(root).or_insert(0.0);
        if big.is_finite() {
            *entry = entry.max(big);
        } else {
            *entry = f64::INFINITY;
        }
    }

    for d in &pool {
        if !d.dyn_ok {
            continue;
        }
        let big = group_max.get(&find(d.handle, &parent_uf)).copied().unwrap_or(0.0);
        if !(big > still_threshold) || !big.is_finite() {
            continue;
        }
        stats.largest = stats.largest.max(big);
        if let Some(rb) = bodies.get_mut(d.handle) {
            let nv = d.v + d.dv;
            let nw = d.w + d.dw;
            rb.set_linvel(Vector::new(nv.x as f32, nv.y as f32, nv.z as f32), true);
            rb.set_angvel(Vector::new(nw.x as f32, nw.y as f32, nw.z as f32), true);
        }
    }

    stats
}
