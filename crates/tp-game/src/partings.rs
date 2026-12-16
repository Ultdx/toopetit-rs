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
/// How far the leaves about it are still moved (m).
const REACH: f64 = 0.75;

#[derive(Default)]
pub struct Partings {
    behind: HashMap<String, (DVec3, DVec3)>,
}

impl Partings {
    /// Those of this frame, `dt` s after the last: of every character on its feet or in the air, riding nothing.
    pub fn of(&mut self, world: &VoxelWorld, dt: f64) -> Vec<Parting> {
        let mut out = Vec::new();
        let mut there = HashMap::with_capacity(self.behind.len());
        for a in world.model_actors.list.iter().filter(|a| !a.ragdoll && a.riding.is_none()) {
            let feet = DVec3::from_array(a.p);
            let (height, radius) = a.capsule.map_or((1.75, 0.25), |c| (c[0], c[1]));
            let (mut at, mut speed) = self.behind.remove(&a.id).filter(|(at, _)| at.distance(feet) < LEAP).unwrap_or((feet, DVec3::ZERO));
            let w = 2.0 * std::f64::consts::PI * SWINGS;
            // (in steps the spring holds at, however long the frame was)
            let n = (dt / 0.008).ceil().clamp(1.0, 12.0);
            let h = (dt / n).min(0.01);
            for _ in 0..n as i32 {
                speed += ((feet - at) * (w * w) - speed * (2.0 * DAMPED * w)) * h;
                at += speed * h;
            }
            let body = Parting { feet: feet.to_array(), height, radius: radius + 0.06, reach: REACH, push: 1.0 };
            out.push(body);
            if at.with_y(0.0).distance(feet.with_y(0.0)) > 0.04 {
                out.push(Parting { feet: at.with_y(feet.y).to_array(), radius, push: 0.6, ..body });
            }
            there.insert(a.id.clone(), (at, speed));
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
}
