//! A character's legs bent for its feet to meet the ground under each of them, over whatever clip it plays: the ankle moved up or down by what its
//! place asks, the knee bent or stretched the way it already bends, the sole turned along the ground. What is under the feet is the world's to
//! say (`tp_world::model_actors`, `footing`); here, the bones alone.

use glam::{DQuat, DVec3};

use super::pose::Poser;
use super::skeleton::SkeletonData;

/// A leg of a skeleton: its thigh, its shin and its foot, and every bone from the thigh down.
#[derive(Debug, Clone)]
pub struct Leg {
    thigh: usize,
    shin: usize,
    pub foot: usize,
    under: Vec<bool>,
}

/// Where a foot goes from where its clip has it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FootPlace {
    /// Up (m), in the world.
    pub lift: f64,
    /// How the ground rises under it along the character's own x and z (metres a metre).
    pub slope: [f64; 2],
    /// Where its ankle goes instead, in the character's own frame (m), its sole flat there, and how much of the way (0 to 1).
    pub at: DVec3,
    pub share: f64,
}

impl FootPlace {
    /// Whether it leaves the foot where its clip has it.
    pub fn none(&self) -> bool {
        self.share < 1e-3 && self.lift.abs() < 1e-4 && self.slope.iter().all(|s| s.abs() < 1e-3)
    }
}

/// How far a foot out of its leg's reach is lifted where it is, before it is drawn after its body (of its leg's length).
const HEEL_UP: f64 = 0.2;
/// How much of a leg's length is kept for its knee to bend: never a leg pulled straight.
const STRAIGHT: f64 = 0.998;

/// The legs of a skeleton, by the names of their feet (`footL`, `LeftFoot`…), each under a shin under a thigh: two at most.
pub fn legs_of(s: &SkeletonData) -> Vec<Leg> {
    let foot = |i: usize| s.bones[i].name.to_ascii_lowercase().contains("foot");
    let up = |i: usize| usize::try_from(s.bones[i].parent).ok();
    (0..s.bones.len())
        .filter(|&i| foot(i))
        .filter_map(|i| {
            let shin = up(i).filter(|&p| !foot(p))?;
            let thigh = up(shin)?;
            let mut under = vec![false; s.bones.len()];
            for (b, u) in under.iter_mut().enumerate() {
                let mut at = Some(b);
                while let Some(x) = at {
                    if x == thigh {
                        *u = true;
                        break;
                    }
                    at = up(x);
                }
            }
            Some(Leg { thigh, shin, foot: i, under })
        })
        .take(2)
        .collect()
}

impl Poser {
    /// Where a bone's head is as it was last posed, in the character's own frame (m: `scale` the model's).
    pub fn head(&self, bone: usize, scale: f64) -> DVec3 {
        self.place(bone) * scale
    }

    /// The bones just posed (`pose`) with each foot at its place, into p and q as there.
    pub fn plant(&mut self, legs: &[Leg], places: &[FootPlace], scale: f64, p: &mut [f64], q: &mut [f64]) {
        for (leg, to) in legs.iter().zip(places) {
            if to.none() || !self.needed[leg.foot] {
                continue;
            }
            let (hip, knee, ankle) = (self.place(leg.thigh), self.place(leg.shin), self.place(leg.foot));
            let (l1, l2) = ((knee - hip).length(), (ankle - knee).length());
            if l1 < 1e-6 || l2 < 1e-6 {
                continue;
            }
            let mut goal = ankle + DVec3::Y * (to.lift / scale);
            if to.share > 0.0 {
                goal = goal.lerp(to.at / scale, to.share);
                // (farther than its leg is long: up from where it stands, its heel first, not drawn along)
                let (most, aside) = (STRAIGHT * (l1 + l2), (goal - hip).with_y(0.0).length());
                if (goal - hip).length() > most && aside < most && goal.y < hip.y {
                    goal.y = (hip.y - (most * most - aside * aside).sqrt()).min(goal.y + HEEL_UP * most);
                }
            }
            let along = (goal - hip).normalize_or(DVec3::NEG_Y);
            // (as straight as its clip has it when that is more: made to bend, its knee went 3 cm forward for a tenth of a millimetre of lift)
            let most = (STRAIGHT * (l1 + l2)).max((ankle - hip).length());
            let d = (goal - hip).length().clamp((l1 - l2).abs() + 1e-3 * (l1 + l2), most);
            // (the knee goes on bending the way it does; a straight leg's forward, the way its character looks)
            let aside = |v: DVec3| v - along * v.dot(along);
            let mut bend = (aside(knee - hip) + aside(DVec3::Z) * (0.05 * l1)).normalize_or(DVec3::Z);
            // (put where its clip does not have it: forward, whichever way its clip has it, or a leg behind that comes up before bent as a bird's)
            if to.share > 0.0 {
                bend = bend.lerp(aside(DVec3::new(0.0, 0.3, 1.0)).normalize_or(DVec3::Z), to.share).normalize_or(DVec3::Z);
            }
            let c = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
            let knee_to = hip + along * (l1 * c) + bend * (l1 * (1.0 - c * c).sqrt());
            let turn = |a: DVec3, b: DVec3| DQuat::from_rotation_arc(a.normalize(), b.normalize());
            let thigh = turn(knee - hip, knee_to - hip);
            let shin = turn(thigh * (ankle - knee), hip + along * d - knee_to);
            // (its sole as its clip has it, turned with the ground)
            let ground = DVec3::new(-to.slope[0], 1.0, -to.slope[1]).normalize();
            let mut foot = DQuat::from_rotation_arc(DVec3::Y, ground) * (shin * thigh).inverse();
            if to.share > 0.0 {
                let clip = self.turned(leg.foot);
                foot = clip.slerp(DQuat::IDENTITY, to.share) * clip.inverse() * foot;
            }
            self.again(&leg.under, &[(leg.thigh, thigh), (leg.shin, shin), (leg.foot, foot)], scale, p, q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{SceneModelSpec, model_data, pose::decode_skeleton};
    use std::sync::Arc;

    #[test]
    fn a_foot_goes_where_it_is_asked_and_the_leg_keeps_its_length() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/models/humanoid.glb");
        let Ok(bytes) = std::fs::read(path) else { return };
        let data = model_data(&bytes, &SceneModelSpec::default(), &mut |f| panic!("{f} asked")).unwrap();
        let s = Arc::new(decode_skeleton(&data).expect("its skeleton"));
        let legs = legs_of(&s);
        assert_eq!(legs.iter().map(|l| s.bones[l.foot].name.as_str()).collect::<Vec<_>>(), ["footL", "footR"]);
        let n = s.bones.len();
        let mut ps = Poser::new(Arc::clone(&s), &(0..n).collect::<Vec<_>>());
        let (mut p, mut q) = (vec![0.0; 3 * n], vec![0.0; 4 * n]);
        for clip in 0..s.clips.len() {
            for time in [0.0, 0.31, 0.7] {
                for lift in [-0.2, -0.05, 0.08, 0.25] {
                    ps.pose(clip, time, -1, 0.0, 1.0, data.scale, &mut p, &mut q);
                    let was = |ps: &Poser| legs.iter().map(|l| [l.thigh, l.shin, l.foot].map(|b| ps.head(b, data.scale))).collect::<Vec<_>>();
                    let before = was(&ps);
                    let turn = |q: &[f64], b: usize| DQuat::from_slice(&q[4 * b..4 * b + 4]);
                    let sole = turn(&q, legs[0].foot);
                    ps.plant(&legs, &[FootPlace { lift, slope: [0.0, 0.3], ..Default::default() }, FootPlace::default()], data.scale, &mut p, &mut q);
                    let after = was(&ps);
                    let ([h, k, a], [h2, k2, a2]) = (before[0], after[0]);
                    assert_eq!(before[1], after[1], "the other leg as it was");
                    // (its sole turned as the ground is, however its leg bends; its knee still before the line from its hip to its ankle)
                    let tilt = DQuat::from_rotation_arc(DVec3::Y, DVec3::new(0.0, 1.0, -0.3).normalize());
                    assert!(turn(&q, legs[0].foot).dot(tilt * sole).abs() > 1.0 - 1e-9, "clip {clip} at {time}: its sole");
                    let along = (a2 - h2).normalize();
                    let knee = (k2 - h2) - along * (k2 - h2).dot(along);
                    let was_knee = (k - h) - (a - h).normalize() * (k - h).dot((a - h).normalize());
                    assert!(knee.z > -1e-6 || knee.dot(was_knee) > 0.0, "clip {clip} at {time}: its knee bends {knee}, {was_knee} in its clip");
                    assert!((h - h2).length() < 1e-9 && ((k2 - h2).length() - (k - h).length()).abs() < 1e-6 && ((a2 - k2).length() - (a - k).length()).abs() < 1e-6);
                    // (put somewhere, its knee before it whatever its clip does: up before it, down behind it)
                    for at in [DVec3::new(0.1, 0.55, 0.35), DVec3::new(0.1, 0.3, -0.35), DVec3::new(0.1, 0.16, 0.0)] {
                        ps.pose(clip, time, -1, 0.0, 1.0, data.scale, &mut p, &mut q);
                        ps.plant(&legs, &[FootPlace { at, share: 1.0, ..Default::default() }, FootPlace::default()], data.scale, &mut p, &mut q);
                        let [h, k, a] = was(&ps)[0];
                        let along = (a - h).normalize();
                        let knee = (k - h) - along * (k - h).dot(along);
                        assert!((a - at).length() < 1e-6 && knee.z > 0.01, "clip {clip} at {time}, put at {at}: at {a}, its knee {knee}");
                        assert!(turn(&q, legs[0].foot).dot(DQuat::IDENTITY).abs() > 1.0 - 1e-9, "its sole flat");
                    }
                    // (there, or as far that way as its leg goes)
                    let reach = (STRAIGHT * ((k - h).length() + (a - k).length())).max((a - h).length());
                    let goal = a + DVec3::Y * lift;
                    if (goal - h).length() < reach {
                        assert!((a2 - goal).length() < 1e-6, "clip {clip} at {time}: {a2} for {goal}");
                    } else {
                        assert!(((a2 - h).length() - reach).abs() < 1e-6 && a2.y < a.y + 0.003, "clip {clip} at {time}: {a2} for {goal}");
                    }
                }
            }
        }
    }
}
