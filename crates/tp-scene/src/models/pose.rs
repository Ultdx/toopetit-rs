//! A model's poses (`skeleton.ts:Poser`, `actors.ts:posesOf`, `partPose`, `samplePose`), ported verbatim: a clip sampled at a time
//! (looped; a fade from another), the skin poses of the bones that carry a part (rigid: position and quaternion, a bone's scale
//! ignored, global ∘ inverse bind), and each part's pose in the world for a root (its feet and yaw, degrees).

use std::sync::Arc;

use glam::{DQuat, DVec3};

use super::gltf::{TrackPath, rotation_of};
use super::skeleton::{Bone, Clip, SkeletonData, Track};
use super::{ModelData, SkeletonJson, f32s};
use crate::error::SceneError;

/// A model's skeleton decoded from its data (its clips' arrays out of base64), a copy of one's own: [`skeleton_data`] is the one its actors share.
pub fn decode_skeleton(d: &ModelData) -> Option<SkeletonData> {
    d.skeleton.as_ref().map(|s| decode(s))
}

/// A model's skeleton decoded, one for every actor of every model that has it.
pub fn skeleton_data(d: &ModelData) -> Option<Arc<SkeletonData>> {
    d.skeleton.as_ref().map(super::rig::Rig::data)
}

pub(super) fn decode(s: &SkeletonJson) -> SkeletonData {
    let mat = |v: &[f64]| {
        let mut m = [0.0; 16];
        for (k, x) in v.iter().take(16).enumerate() {
            m[k] = *x;
        }
        m
    };
    SkeletonData {
        bones: s
            .bones
            .iter()
            .map(|b| Bone { name: b.name.clone(), parent: b.parent, t: b.t, r: b.r, s: b.s, inverse_bind: mat(&b.inverse_bind) })
            .collect(),
        base: mat(&s.base),
        clips: s
            .clips
            .iter()
            .map(|c| Clip {
                name: c.name.clone(),
                duration: c.duration,
                tracks: c
                    .tracks
                    .iter()
                    .filter_map(|t| {
                        Some(Track {
                            bone: t.bone as usize,
                            path: TrackPath::parse(&t.path)?,
                            step: t.step,
                            times: f32s(&t.times),
                            values: f32s(&t.values),
                        })
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// v rotated by quaternion (x, y, z, w), as `skeleton.ts:rot` groups it.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rot(x: f64, y: f64, z: f64, w: f64, vx: f64, vy: f64, vz: f64) -> [f64; 3] {
    let (tx, ty, tz) = (2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx));
    [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]
}

/// a × b (`skeleton.ts:qmul`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn qmul(ax: f64, ay: f64, az: f64, aw: f64, bx: f64, by: f64, bz: f64, bw: f64) -> [f64; 4] {
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// v rotated by q, as `math.ts:rotateTo` groups it.
#[inline]
pub fn rotate_to(x: f64, y: f64, z: f64, q: &[f64; 4]) -> [f64; 3] {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let (tx, ty, tz) = (2.0 * (qy * z - qz * y), 2.0 * (qz * x - qx * z), 2.0 * (qx * y - qy * x));
    [x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx]
}

/// a × b, as `math.ts:multiplyQTo`.
#[inline]
pub fn multiply_q(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    let (a0, a1, a2, a3) = (a[0], a[1], a[2], a[3]);
    [
        a3 * b[0] + a0 * b[3] + a1 * b[2] - a2 * b[1],
        a3 * b[1] - a0 * b[2] + a1 * b[3] + a2 * b[0],
        a3 * b[2] + a0 * b[1] - a1 * b[0] + a2 * b[3],
        a3 * b[3] - a0 * b[0] - a1 * b[1] - a2 * b[2],
    ]
}

/// The turn about +y by `deg` degrees (`actors.ts:yawQ`: `axisAngle([0, 1, 0], deg · DEG)`, V8's sine and cosine).
pub fn yaw_q(deg: f64) -> [f64; 4] {
    let a = deg * (std::f64::consts::PI / 180.0);
    let s = tp_math::js_sin(a / 2.0);
    [0.0 * s, s, 0.0 * s, tp_math::js_cos(a / 2.0)]
}

/// The fast path of an actor's poses (`Poser`): rigid transforms, for the bones that carry a part and their ancestors only.
pub struct Poser {
    pub skeleton: Arc<SkeletonData>,
    order: Vec<usize>,
    /// The bones posed: those that carry a part and their ancestors.
    pub needed: Vec<bool>,
    ibp: Vec<f64>,
    ibq: Vec<f64>,
    lt: Vec<f64>,
    lr: Vec<f64>,
    ft: Vec<f64>,
    fr: Vec<f64>,
    /// Each bone's global translation once posed (its head, in the model's frame before its scale).
    pub gp: Vec<f64>,
    gq: Vec<f64>,
    base_p: [f64; 3],
    base_q: [f64; 4],
    /// An aim laid over the clip (`aimMask`, `aimQ`, phase 38): the bones it turns, and each one's share of the turn.
    pub aim_mask: Option<Vec<bool>>,
    pub aim_q: [f64; 4],
}

impl Poser {
    pub fn new(s: Arc<SkeletonData>, bones: &[usize]) -> Self {
        let n = s.bones.len();
        let mut needed = vec![false; n];
        for &b in bones {
            let mut i = b as i32;
            while i >= 0 && !needed[i as usize] {
                needed[i as usize] = true;
                i = s.bones[i as usize].parent;
            }
        }
        let depth = |mut i: usize| {
            let mut d = 0;
            while s.bones[i].parent >= 0 {
                i = s.bones[i].parent as usize;
                d += 1;
            }
            d
        };
        let mut order: Vec<usize> = (0..n).filter(|&i| needed[i]).collect();
        order.sort_by_key(|&i| depth(i));
        let (mut ibp, mut ibq) = (vec![0.0; 3 * n], vec![0.0; 4 * n]);
        for (i, b) in s.bones.iter().enumerate() {
            let m = &b.inverse_bind;
            ibp[3 * i..3 * i + 3].copy_from_slice(&[m[12], m[13], m[14]]);
            ibq[4 * i..4 * i + 4].copy_from_slice(&rotation_of(m));
        }
        let base = s.base;
        Self {
            order,
            needed,
            ibp,
            ibq,
            lt: vec![0.0; 3 * n],
            lr: vec![0.0; 4 * n],
            ft: vec![0.0; 3 * n],
            fr: vec![0.0; 4 * n],
            gp: vec![0.0; 3 * n],
            gq: vec![0.0; 4 * n],
            base_p: [base[12], base[13], base[14]],
            base_q: rotation_of(&base),
            aim_mask: None,
            aim_q: [0.0, 0.0, 0.0, 1.0],
            skeleton: s,
        }
    }

    /// A clip at time t (looped) into local arrays (bones without a track: their rest).
    fn sample_into(s: &SkeletonData, order: &[usize], needed: &[bool], clip: Option<&Clip>, t: f64, lt: &mut [f64], lr: &mut [f64]) {
        for &i in order {
            let b = &s.bones[i];
            lt[3 * i..3 * i + 3].copy_from_slice(&b.t);
            lr[4 * i..4 * i + 4].copy_from_slice(&b.r);
        }
        let Some(clip) = clip else { return };
        let time = if clip.duration > 0.0 { ((t % clip.duration) + clip.duration) % clip.duration } else { 0.0 };
        for tr in &clip.tracks {
            if !needed[tr.bone] || tr.path == TrackPath::Scale {
                continue;
            }
            let (tt, v) = (&tr.times, &tr.values);
            let n = tt.len();
            let mut i = 0;
            while i + 1 < n && tt[i + 1] as f64 <= time {
                i += 1;
            }
            let j = (n - 1).min(i + 1);
            let f = if tr.step || j == i || tt[j] == tt[i] {
                0.0
            } else {
                ((time - tt[i] as f64) / (tt[j] as f64 - tt[i] as f64)).clamp(0.0, 1.0).max(0.0)
            };
            let vf = |k: usize| v[k] as f64;
            if tr.path == TrackPath::Rotation {
                let d = vf(4 * i) * vf(4 * j) + vf(4 * i + 1) * vf(4 * j + 1) + vf(4 * i + 2) * vf(4 * j + 2) + vf(4 * i + 3) * vf(4 * j + 3);
                let k = if d < 0.0 { -1.0 } else { 1.0 };
                let mut l = 0.0;
                for c in 0..4 {
                    let x = vf(4 * i + c) + (k * vf(4 * j + c) - vf(4 * i + c)) * f;
                    lr[4 * tr.bone + c] = x;
                    l += x * x;
                }
                let l = if l.sqrt() == 0.0 { 1.0 } else { l.sqrt() };
                for c in 0..4 {
                    lr[4 * tr.bone + c] /= l;
                }
            } else {
                for c in 0..3 {
                    lt[3 * tr.bone + c] = vf(3 * i + c) + (vf(3 * j + c) - vf(3 * i + c)) * f;
                }
            }
        }
    }

    /// The skin poses of the needed bones for `clip` at `time`, faded from `from` at `from_time` by `w` (1: none), into p and q (the
    /// model's scale applied to the translations).
    #[allow(clippy::too_many_arguments)]
    pub fn pose(&mut self, clip: usize, time: f64, from: i32, from_time: f64, w: f64, scale: f64, p: &mut [f64], q: &mut [f64]) {
        let s = Arc::clone(&self.skeleton);
        Self::sample_into(&s, &self.order, &self.needed, s.clips.get(clip), time, &mut self.lt, &mut self.lr);
        if from >= 0 && w < 1.0 && s.clips.get(from as usize).is_some() {
            Self::sample_into(&s, &self.order, &self.needed, s.clips.get(from as usize), from_time, &mut self.ft, &mut self.fr);
            let (lt, lr, ft, fr) = (&mut self.lt, &mut self.lr, &self.ft, &self.fr);
            for &i in &self.order {
                for c in 0..3 {
                    lt[3 * i + c] = ft[3 * i + c] + (lt[3 * i + c] - ft[3 * i + c]) * w;
                }
                let d = fr[4 * i] * lr[4 * i] + fr[4 * i + 1] * lr[4 * i + 1] + fr[4 * i + 2] * lr[4 * i + 2] + fr[4 * i + 3] * lr[4 * i + 3];
                let k = if d < 0.0 { -1.0 } else { 1.0 };
                let mut l = 0.0;
                for c in 0..4 {
                    lr[4 * i + c] = fr[4 * i + c] + (k * lr[4 * i + c] - fr[4 * i + c]) * w;
                    l += lr[4 * i + c] * lr[4 * i + c];
                }
                let l = if l.sqrt() == 0.0 { 1.0 } else { l.sqrt() };
                for c in 0..4 {
                    lr[4 * i + c] /= l;
                }
            }
        }
        for &i in &self.order {
            let par = s.bones[i].parent;
            let (pp, pq) = if par < 0 {
                (self.base_p, self.base_q)
            } else {
                let k = par as usize;
                ([self.gp[3 * k], self.gp[3 * k + 1], self.gp[3 * k + 2]], [self.gq[4 * k], self.gq[4 * k + 1], self.gq[4 * k + 2], self.gq[4 * k + 3]])
            };
            let g = rot(pq[0], pq[1], pq[2], pq[3], self.lt[3 * i], self.lt[3 * i + 1], self.lt[3 * i + 2]);
            self.gp[3 * i] = g[0] + pp[0];
            self.gp[3 * i + 1] = g[1] + pp[1];
            self.gp[3 * i + 2] = g[2] + pp[2];
            let mut gq = qmul(pq[0], pq[1], pq[2], pq[3], self.lr[4 * i], self.lr[4 * i + 1], self.lr[4 * i + 2], self.lr[4 * i + 3]);
            // (phase 38: its share of the aim, before its children read it)
            if self.aim_mask.as_ref().is_some_and(|m| m[i]) && self.aim_q[3] < 1.0 {
                let a = self.aim_q;
                gq = qmul(a[0], a[1], a[2], a[3], gq[0], gq[1], gq[2], gq[3]);
            }
            self.gq[4 * i..4 * i + 4].copy_from_slice(&gq);
            // skin = global ∘ inverse bind
            let sp = rot(gq[0], gq[1], gq[2], gq[3], self.ibp[3 * i], self.ibp[3 * i + 1], self.ibp[3 * i + 2]);
            for c in 0..3 {
                p[3 * i + c] = (sp[c] + self.gp[3 * i + c]) * scale;
            }
            let sq = qmul(gq[0], gq[1], gq[2], gq[3], self.ibq[4 * i], self.ibq[4 * i + 1], self.ibq[4 * i + 2], self.ibq[4 * i + 3]);
            q[4 * i..4 * i + 4].copy_from_slice(&sq);
        }
    }

    /// Where bone `i`'s head is as it was last posed, in the model's frame before its scale.
    pub(super) fn place(&self, i: usize) -> DVec3 {
        DVec3::new(self.gp[3 * i], self.gp[3 * i + 1], self.gp[3 * i + 2])
    }

    /// Bone `i`'s turn as it was last posed, from how it is in the model at rest.
    pub(super) fn turned(&self, i: usize) -> DQuat {
        let of = |g: &[f64]| DQuat::from_xyzw(g[4 * i], g[4 * i + 1], g[4 * i + 2], g[4 * i + 3]);
        of(&self.gq) * of(&self.ibq)
    }

    /// Where bone `i`'s head is in the model at rest, in the character's own frame (m: `scale` the model's).
    pub fn rest(&self, i: usize, scale: f64) -> DVec3 {
        let q = DQuat::from_xyzw(self.ibq[4 * i], self.ibq[4 * i + 1], self.ibq[4 * i + 2], self.ibq[4 * i + 3]);
        -(q.inverse() * DVec3::new(self.ibp[3 * i], self.ibp[3 * i + 1], self.ibp[3 * i + 2])) * scale
    }

    /// The bones of `under` posed again from the clip they were just posed by, each of `turns` turned that much more about its head, what hangs
    /// from it with it (`feet`).
    pub(super) fn again(&mut self, under: &[bool], turns: &[(usize, DQuat)], scale: f64, p: &mut [f64], q: &mut [f64]) {
        let s = Arc::clone(&self.skeleton);
        for &i in self.order.iter().filter(|&&i| under[i]) {
            // (a thigh hangs from the hips, which are not in it)
            let k = s.bones[i].parent as usize;
            let of = |g: &[f64], i: usize| DQuat::from_xyzw(g[4 * i], g[4 * i + 1], g[4 * i + 2], g[4 * i + 3]);
            let pq = of(&self.gq, k);
            let head = self.place(k) + pq * DVec3::new(self.lt[3 * i], self.lt[3 * i + 1], self.lt[3 * i + 2]);
            let mut gq = pq * of(&self.lr, i);
            if let Some((_, turn)) = turns.iter().find(|t| t.0 == i) {
                gq = *turn * gq;
            }
            let gq = gq.normalize();
            self.gp[3 * i..3 * i + 3].copy_from_slice(&head.to_array());
            self.gq[4 * i..4 * i + 4].copy_from_slice(&gq.to_array());
            let skin = (gq * DVec3::new(self.ibp[3 * i], self.ibp[3 * i + 1], self.ibp[3 * i + 2]) + head) * scale;
            p[3 * i..3 * i + 3].copy_from_slice(&skin.to_array());
            q[4 * i..4 * i + 4].copy_from_slice(&(gq * of(&self.ibq, i)).to_array());
        }
    }
}

/// What an actor's poses need of its model: each part's corner in the model's space and its bone.
pub struct PartFrames {
    pub corners: Vec<[f64; 3]>,
    pub bones: Vec<i32>,
}

impl PartFrames {
    pub fn of(d: &ModelData) -> Self {
        Self {
            corners: d.parts.iter().map(|p| [0, 1, 2].map(|k| d.origin[k] + p.lo[k] as f64 * d.cell)).collect(),
            bones: d.parts.iter().map(|p| p.bone).collect(),
        }
    }
}

/// Part k's pose for root `p` turned by `rq` (`partPose`), its skin poses computed.
pub fn part_pose(f: &PartFrames, k: usize, rq: &[f64; 4], p: &[f64; 3], skin_p: &[f64], skin_q: &[f64], posed: bool) -> ([f64; 3], [f64; 4]) {
    let (b, c) = (f.bones[k], f.corners[k]);
    if b < 0 || !posed {
        let t = rotate_to(c[0], c[1], c[2], rq);
        return ([p[0] + t[0], p[1] + t[1], p[2] + t[2]], *rq);
    }
    let b = b as usize;
    let q = [skin_q[4 * b], skin_q[4 * b + 1], skin_q[4 * b + 2], skin_q[4 * b + 3]];
    let t = rotate_to(c[0], c[1], c[2], &q);
    let t = rotate_to(skin_p[3 * b] + t[0], skin_p[3 * b + 1] + t[1], skin_p[3 * b + 2] + t[2], rq);
    ([p[0] + t[0], p[1] + t[1], p[2] + t[2]], multiply_q(rq, &q))
}

/// The part poses of a model for a clip at a time, a root and a yaw (`samplePose`): what its actor shows there.
pub fn sample_pose(d: &ModelData, clip: Option<&str>, time: f64, position: [f64; 3], yaw: f64) -> Result<Vec<(String, [f64; 3], [f64; 4])>, SceneError> {
    let skeleton = skeleton_data(d);
    let k = match (&skeleton, clip) {
        (Some(s), Some(c)) => s.clips.iter().position(|x| x.name == c).ok_or_else(|| SceneError::validation(format!("samplePose: unknown clip {c}")))?,
        _ => 0,
    };
    let frames = PartFrames::of(d);
    let n = skeleton.as_ref().map_or(0, |s| s.bones.len());
    let (mut sp, mut sq) = (vec![0.0; 3 * n], vec![0.0; 4 * n]);
    if let Some(s) = &skeleton {
        let bones: Vec<usize> = frames.bones.iter().filter(|&&b| b >= 0).map(|&b| b as usize).collect();
        Poser::new(Arc::clone(s), &bones).pose(k, time, -1, 0.0, 1.0, d.scale, &mut sp, &mut sq);
    }
    let rq = yaw_q(yaw);
    Ok((0..d.parts.len())
        .map(|i| {
            let (p, q) = part_pose(&frames, i, &rq, &position, &sp, &sq, skeleton.is_some());
            (d.parts[i].name.clone(), p, q)
        })
        .collect())
}
