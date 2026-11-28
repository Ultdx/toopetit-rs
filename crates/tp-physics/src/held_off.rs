//! Engine-side contact velocity clamping (`held-off.ts`, Session 104).
//!
//! Prevents velocity-driven articulated actors (`velocity/v1` with `contacts`) from driving
//! limbs into static voxel walls:
//! - Clamps each contact point's approach velocity along the static normal (`keep = 5 mm` for
//!   walls, `floor_keep = 20 mm` for floors/ceilings, `out = 2 m/s` max push-out).
//! - Removes excess approach from the group's shared root motion first (flattened horizontally
//!   for walls so sloped bases do not launch characters over parapets).
//! - Rotates any remaining limb swing about the nearest ancestor joint with sufficient lever
//!   (`LEVER = 0.03 m`, capped at `turn = 40 rad/s`).
//! - Leaves short climbable steps (`< step` above the group's lowest point) untouched.

use glam::DVec3;

/// One body in a velocity-clamped articulated group.
#[derive(Debug, Clone)]
pub struct HeldBody {
    pub mass: f64,
    pub com: DVec3,
    pub linvel: DVec3,
    pub angvel: DVec3,
    /// Parent body index in the group (`None` for the root).
    pub parent: Option<usize>,
    /// World-space joint pivot connecting this body to its parent.
    pub pivot: Option<DVec3>,
    /// Optional unit world-space hinge axis.
    pub hinge: Option<DVec3>,
    /// Static contacts at this step: `(point, normal, depth)` where a gap has negative depth.
    pub contacts: Vec<(DVec3, DVec3, f64)>,
}

/// Clamping parameters matching `HOLD_DEFAULTS` in `held-off.ts`.
#[derive(Debug, Clone, Copy)]
pub struct HoldOptions {
    pub keep: f64,
    pub floor_keep: f64,
    pub out: f64,
    pub turn: f64,
    pub step: f64,
}

impl Default for HoldOptions {
    fn default() -> Self {
        HOLD_DEFAULTS
    }
}

/// Default hold-off parameters matching `HOLD_DEFAULTS` in `held-off.ts`.
pub const HOLD_DEFAULTS: HoldOptions = HoldOptions {
    keep: 0.005,
    floor_keep: 0.02,
    out: 2.0,
    turn: 40.0,
    step: 0.0,
};

/// Diagnostic counters for `hold_off`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HoldStats {
    pub contacts: u64,
    pub bounded: u64,
    pub shared: u64,
    pub turned: u64,
    pub whole: u64,
    pub steps: u64,
}

const FLOOR_NY: f64 = 0.7;
const LEVER_MIN: f64 = 0.03;

/// Clamp velocities of an articulated group in place against their current static contacts.
///
/// `tall_wall(x, y, z, fx, fz)` returns true when static matter continues at height `y` behind
/// the wall face at `(x, z)` along horizontal normal `(fx, fz)`.
pub fn hold_off<F>(
    group: &mut [HeldBody],
    dt: f64,
    opts: HoldOptions,
    stats: Option<&mut HoldStats>,
    lowest_y: f64,
    mut tall_wall: Option<F>,
) where
    F: FnMut(f64, f64, f64, f64, f64) -> bool,
{
    let n = group.len();
    if n == 0 || dt <= 0.0 {
        return;
    }
    let mut stats = stats;

    // Root: heaviest body with no parent joint.
    let mut root: Option<usize> = None;
    for (i, b) in group.iter().enumerate() {
        if b.parent.is_none() && root.is_none_or(|r| b.mass > group[r].mass) {
            root = Some(i);
        }
    }
    let Some(root_idx) = root else { return };
    let v_root = group[root_idx].linvel;

    // Descendants carried through each body's joint (self + subtree).
    let mut below: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for i in 0..n {
        let mut cur = group[i].parent;
        let mut guard = 0;
        while let Some(p) = cur {
            if guard >= n {
                break;
            }
            below[p].push(i);
            cur = group[p].parent;
            guard += 1;
        }
    }

    // Shared velocity adjustment applied to all bodies at the end.
    let mut shared_dv = DVec3::ZERO;

    for i in 0..n {
        let contact_len = group[i].contacts.len();
        if contact_len == 0 {
            continue;
        }
        for ci in 0..contact_len {
            let (p, normal, depth) = group[i].contacts[ci];
            if let Some(st) = stats.as_deref_mut() {
                st.contacts += 1;
            }
            let r = p - group[i].com;
            let u = group[i].linvel + shared_dv + group[i].angvel.cross(r);
            let un = u.dot(normal);
            let gap = -depth;
            let wall = normal.y.abs() < FLOOR_NY;
            let keep = if wall { opts.keep } else { opts.floor_keep };
            let need = (-(gap + keep) / dt).min(opts.out);
            if un >= need {
                continue;
            }

            let hn = normal.x.hypot(normal.z);
            if wall && opts.step > 0.0 && hn > 0.3 && p.y < lowest_y + opts.step {
                if let Some(ref mut is_tall) = tall_wall {
                    if !is_tall(p.x, lowest_y + opts.step, p.z, normal.x / hn, normal.z / hn) {
                        if let Some(st) = stats.as_deref_mut() {
                            st.steps += 1;
                        }
                        continue;
                    }
                }
            }

            if let Some(st) = stats.as_deref_mut() {
                st.bounded += 1;
            }
            let mut left = need - un;

            // 1. Remove excess approach from shared root motion first.
            if wall && hn > 0.3 {
                let fx = normal.x / hn;
                let fz = normal.z / hn;
                let toward = -((v_root.x + shared_dv.x) * fx + (v_root.z + shared_dv.z) * fz);
                let take = (left / hn).min(toward.max(0.0));
                if take > 0.0 {
                    shared_dv.x += fx * take;
                    shared_dv.z += fz * take;
                    left -= take * hn;
                    if let Some(st) = stats.as_deref_mut() {
                        st.shared += 1;
                    }
                }
            } else if !wall {
                let toward = -(v_root + shared_dv).dot(normal);
                let take = left.min(toward.max(0.0));
                if take > 0.0 {
                    shared_dv += normal * take;
                    left -= take;
                    if let Some(st) = stats.as_deref_mut() {
                        st.shared += 1;
                    }
                }
            }
            if left <= 1e-3 {
                continue;
            }

            // 2. Rotate remaining limb swing about the first ancestor joint with sufficient lever.
            let mut chosen: Option<(usize, DVec3, f64)> = None;
            let mut cur = i;
            for _ in 0..n {
                if group[cur].parent.is_none() {
                    break;
                }
                let Some(pv) = group[cur].pivot else { break };
                let t = (p - pv).cross(normal);
                let (axis, lever) = if let Some(h) = group[cur].hinge {
                    (h, h.dot(t))
                } else {
                    let len = t.length();
                    if len > 1e-9 { (t / len, len) } else { (DVec3::ZERO, 0.0) }
                };
                if lever.abs() >= LEVER_MIN {
                    chosen = Some((cur, axis, lever));
                    break;
                }
                cur = group[cur].parent.unwrap();
            }

            if let Some((j, axis, lever)) = chosen {
                let s = (left / lever).clamp(-opts.turn, opts.turn);
                let dw = axis * s;
                let pv = group[j].pivot.unwrap();
                for &k in &below[j] {
                    let c_rel = group[k].com - pv;
                    group[k].angvel += dw;
                    group[k].linvel += dw.cross(c_rel);
                }
                if let Some(st) = stats.as_deref_mut() {
                    st.turned += 1;
                }
            } else {
                // No joint up to the root has lever: shift the whole group out along the normal.
                let m = left.min(opts.out);
                shared_dv += normal * m;
                if let Some(st) = stats.as_deref_mut() {
                    st.whole += 1;
                }
            }
        }
    }

    if shared_dv != DVec3::ZERO {
        for b in group.iter_mut() {
            b.linvel += shared_dv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_off_stops_wall_penetration_and_respects_floor_keep() {
        let mut group = vec![HeldBody {
            mass: 40.0,
            com: DVec3::new(0.0, 1.0, 0.0),
            linvel: DVec3::new(-3.0, -0.5, 0.0),
            angvel: DVec3::ZERO,
            parent: None,
            pivot: None,
            hinge: None,
            contacts: vec![
                // Vertical wall contact facing +X (already 2 mm deep)
                (DVec3::new(-0.2, 1.0, 0.0), DVec3::X, 0.002),
                // Floor contact facing +Y (sunk 8 mm -> still within floor_keep=20 mm!)
                (DVec3::new(0.0, 0.0, 0.0), DVec3::Y, 0.008),
            ],
        }];
        let mut stats = HoldStats::default();
        hold_off::<fn(f64, f64, f64, f64, f64) -> bool>(
            &mut group,
            1.0 / 60.0,
            HoldOptions::default(),
            Some(&mut stats),
            0.0,
            None,
        );
        // Wall approach (-3 m/s) was clamped to >= -(0.005 - 0.002) / (1/60) = -0.18 m/s!
        assert!(group[0].linvel.x >= -0.20, "vx={}", group[0].linvel.x);
        // Floor velocity (-0.5 m/s) was NOT bounced upward (within floor_keep=0.02 -> allowed -0.72 m/s).
        assert!((group[0].linvel.y - (-0.5)).abs() < 1e-6);
        assert!(stats.shared >= 1);
    }
}
