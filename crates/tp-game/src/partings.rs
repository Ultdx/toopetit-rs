//! The characters that push the plants aside as they walk through them (`HostSettings::part_plants`): each where it is, and a little behind it what it pushed, which
//! comes back like a branch let go. Told to the renderer at each frame; nothing of it is in the world.

use std::collections::HashMap;

use glam::DVec3;
use tp_render::partings::Parting;
use tp_world::VoxelWorld;

/// What follows a character: a weight on a spring, some swings a second, the share of each lost to the next.
const SWINGS: f64 = 1.3;
const DAMPED: f64 = 0.3;
/// A character gone farther than this in a frame was put elsewhere (m).
const LEAP: f64 = 3.0;
/// How far the leaves about it are still moved (m), and how far those at its side go; those it pushed before, on their way back.
const REACH: f64 = 0.75;
const ASIDE: f64 = 0.06;
const BEHIND: f64 = 0.6;
/// A character's way follows its steps, so many radians a second at most: turned at once, the leaves at its sides would jump from the one to the other.
const TURNS: f64 = 3.0;
/// And over so much ground (m): from one image to the next feet go 2 cm, and half a millimetre aside turned the way by two degrees, the leaves ahead from one side to the other with it.
const WAY_OVER: f64 = 0.25;

/// What follows a character: where what it pushed is, how fast it comes back, and the character's way (radians).
struct Behind {
    at: DVec3,
    speed: DVec3,
    way: f64,
    feet: DVec3,
}

#[derive(Default)]
pub struct Partings {
    behind: HashMap<String, Behind>,
    /// The shakes a game gave (`GameContext::shake_plants`): where, how far, how hard, since when (s).
    shakes: Vec<(DVec3, f64, f64, f64)>,
}

/// A shake's leaves swing so many times a second, lose so much of it each second, and are still after so long (s).
const SHAKE_SWINGS: f64 = 6.0;
const SHAKE_FADES: f64 = 7.0;
const SHAKE_LASTS: f64 = 0.7;

impl Partings {
    /// A shake of the plants about `at` (world, m), `reach` m around it, as hard as `strength` (0 to 1): its leaves swing out and back, a few times,
    /// fewer and fewer, then are still (a tree hit by an axe). The picture's alone, as the characters'.
    pub fn shake(&mut self, at: DVec3, reach: f64, strength: f64) {
        self.shakes.push((at, reach.clamp(0.1, 8.0), strength.clamp(0.0, 1.0), 0.0));
    }

    /// The shakes of this frame, `dt` s after the last: a body as tall as its reach, pushing as hard as what is left of its swing.
    fn shaken(&mut self, dt: f64) -> Vec<Parting> {
        self.shakes.retain_mut(|s| {
            s.3 += dt;
            s.3 < SHAKE_LASTS
        });
        self.shakes
            .iter()
            .map(|&(at, reach, strength, t)| {
                let swing = (2.0 * std::f64::consts::PI * SHAKE_SWINGS * t).sin().abs() * (-SHAKE_FADES * t).exp();
                Parting { feet: (at - DVec3::Y * reach * 0.5).to_array(), height: reach, aside: 0.05, reach, push: strength * swing, way: None }
            })
            .collect()
    }

    /// Those of this frame, `dt` s after the last: of every character on its feet or in the air, riding nothing; and the shakes a game gave.
    pub fn of(&mut self, world: &VoxelWorld, dt: f64) -> Vec<Parting> {
        let mut out = self.shaken(dt);
        let mut there = HashMap::with_capacity(self.behind.len());
        for a in world.model_actors.list.iter().filter(|a| !a.ragdoll && a.riding.is_none()) {
            let feet = DVec3::from_array(a.p);
            let height = a.capsule.map_or(1.75, |c| c[0]);
            let there_yet = self.behind.remove(&a.id).filter(|b| b.at.distance(feet) < LEAP);
            let Behind { mut at, mut speed, mut way, feet: before } = there_yet.unwrap_or(Behind { at: feet, speed: DVec3::ZERO, way: a.yaw.to_radians(), feet });
            // (the way it goes, a third of a metre a second and more; the last one while it stands, or goes back the way it came: the same sides)
            let gone = (feet - before).with_y(0.0);
            if gone.length() > 0.3 * dt && dt > 0.0 {
                let half = std::f64::consts::FRAC_PI_2;
                let turn = (gone.x.atan2(gone.z) - way + half).rem_euclid(2.0 * half) - half;
                way += (turn * (1.0 - (-gone.length() / WAY_OVER).exp())).clamp(-TURNS * dt, TURNS * dt);
            }
            let w = 2.0 * std::f64::consts::PI * SWINGS;
            // (in steps the spring holds at, however long the frame was)
            let n = (dt / 0.008).ceil().clamp(1.0, 12.0);
            let h = (dt / n).min(0.01);
            for _ in 0..n as i32 {
                speed += ((feet - at) * (w * w) - speed * (2.0 * DAMPED * w)) * h;
                at += speed * h;
            }
            let body = Parting { feet: feet.to_array(), height, aside: ASIDE, reach: REACH, push: 1.0, way: Some(way) };
            out.push(body);
            if at.with_y(0.0).distance(feet.with_y(0.0)) > 0.04 {
                out.push(Parting { feet: at.with_y(feet.y).to_array(), push: BEHIND, ..body });
            }
            there.insert(a.id.clone(), Behind { at, speed, way, feet });
        }
        self.behind = there;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tp_scene::{FsAssetSource, load_scene};

    /// A character that walks pushes where it is and a little behind; once it stands, what followed it comes back past it, then to rest.
    #[test]
    fn what_a_character_pushed_comes_back() {
        let source = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut world = VoxelWorld::from_loaded_scene(&load_scene("test-shore", &source).unwrap());
        let at = DVec3::from_array(world.model_actors.list[0].p);
        let mut partings = Partings::default();
        assert_eq!(partings.of(&world, 1.0 / 60.0).len(), 1, "it stands: itself alone");
        let mut go = |x: f64| {
            world.model_actors.list[0].p[0] = at.x + x;
            let list = partings.of(&world, 1.0 / 60.0);
            assert!((list[0].feet[0] - at.x - x).abs() < 1e-9 && list[0].push == 1.0);
            list.get(1).map(|p| p.feet[0] - at.x - x)
        };
        let walked: Vec<Option<f64>> = (1..=60).map(|k| go(3.0 * k as f64 / 60.0)).collect();
        assert!(walked[59].is_some_and(|d| (-0.6..-0.1).contains(&d)), "behind it: {:?}", walked[59]);
        let still: Vec<f64> = (0..240).map(|_| go(3.0).unwrap_or(0.0)).collect();
        assert!(still.iter().any(|&d| d > 0.04), "it swings past it");
        assert!(still[180..].iter().all(|&d| d == 0.0), "and stops");
    }

    /// Its leaves go to the sides of the way it walks, which turns with it, a little at a time, and stays when it stops.
    #[test]
    fn a_characters_way_is_the_one_it_walks() {
        let source = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut world = VoxelWorld::from_loaded_scene(&load_scene("test-shore", &source).unwrap());
        let mut partings = Partings::default();
        let mut go = |x: f64, z: f64, n: usize| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    let p = &mut world.model_actors.list[0].p;
                    (p[0], p[2]) = (p[0] + x / 60.0, p[2] + z / 60.0);
                    partings.of(&world, 1.0 / 60.0)[0].way.expect("its way")
                })
                .collect()
        };
        let off = |way: f64, x: f64, z: f64| (way.sin() * z - way.cos() * x).abs() / x.hypot(z);
        let along = *go(1.5, 0.0, 90).last().unwrap();
        assert!(off(along, 1.0, 0.0) < 1e-3, "{along}");
        let turned = go(0.0, 1.5, 90);
        assert!(turned.windows(2).all(|w| (w[1] - w[0]).abs() <= TURNS / 60.0 + 1e-9) && off(*turned.last().unwrap(), 0.0, 1.0) < 1e-3, "{turned:?}");
        // (back the way it came: the same sides; then it stands)
        assert!(go(0.0, -1.5, 30).iter().chain(&go(0.0, 0.0, 30)).all(|w| off(*w, 0.0, 1.0) < 1e-3));
    }

    /// Feet that go a millimetre to one side, then to the other, are on one way: the leaves far ahead do not go from side to side with them.
    #[test]
    fn a_way_does_not_tremble_with_the_feet() {
        let source = FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
        let mut world = VoxelWorld::from_loaded_scene(&load_scene("test-shore", &source).unwrap());
        let mut partings = Partings::default();
        let x = world.model_actors.list[0].p[0];
        let ways: Vec<f64> = (0..180)
            .map(|k| {
                let p = &mut world.model_actors.list[0].p;
                (p[0], p[2]) = (x + 0.0005 * f64::from(k % 2 * 2 - 1), p[2] + 1.5 / 60.0);
                partings.of(&world, 1.0 / 60.0)[0].way.expect("its way").to_degrees()
            })
            .collect();
        let (lo, hi) = ways[120..].iter().fold((f64::MAX, f64::MIN), |(lo, hi), w| (lo.min(*w), hi.max(*w)));
        println!("the way turns by {:.2} degrees from an image to the next", hi - lo);
        assert!(hi - lo < 0.5, "{lo} to {hi}");
    }
}

#[cfg(test)]
mod shake_tests {
    use super::*;

    /// A shake swings out and back, fewer and fewer, and is gone after its time.
    #[test]
    fn a_shake_swings_and_fades() {
        let mut p = Partings::default();
        p.shake(DVec3::new(3.0, 4.0, -2.0), 1.5, 0.3);
        let pushes: Vec<f64> = (0..60).map(|_| p.shaken(1.0 / 60.0).first().map_or(-1.0, |s| s.push)).collect();
        let peaks: Vec<f64> = pushes.windows(3).filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 0.0).map(|w| w[1]).collect();
        assert!(peaks.len() >= 3 && peaks.windows(2).all(|w| w[1] < w[0]), "{peaks:?}");
        assert!(peaks[0] <= 0.3 && peaks[0] > 0.15, "{peaks:?}");
        assert_eq!(*pushes.last().unwrap(), -1.0, "still after {SHAKE_LASTS} s");
        let s = { let mut q = Partings::default(); q.shake(DVec3::new(3.0, 4.0, -2.0), 1.5, 0.3); q.shaken(0.01).remove(0) };
        assert_eq!((s.feet[1], s.height, s.reach), (3.25, 1.5, 1.5));
    }
}
