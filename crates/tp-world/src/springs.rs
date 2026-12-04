//! The Spring tool (`tp-app`'s key 8): springs that run until they are stopped, on scenes with or without water of their own. The
//! oracle's `water` command (`water-thread.ts:command`) from where a ray meets the ground, and the list of those laid, to stop them.

use glam::DVec3;

use crate::commands::{Command, CommandOutcome};
use crate::queries::WorldHitTarget;
use crate::water_world::surface_at;
use crate::world::VoxelWorld;

/// How high over the terrain a ray may meet an object for the spring to rise at its foot (a trunk, a post; m), and how far under a
/// floor the water would run unseen (m).
const FOOT: f64 = 3.0;
const FLOOR: f64 = 0.12;
/// The disc a spring rises through (m): its whole flow in one column of water 8 cm wide stood up as a spike.
const MOUTH: f64 = 0.25;

impl VoxelWorld {
    /// The centres of the water's columns a spring at `p` rises through, always the same for it.
    fn spring_columns(&self, p: DVec3) -> Vec<(f64, f64)> {
        let (o, cell) = (self.water.origin, self.water.config.cell);
        let (cx, cz) = self.water.world_to_col(p.x, p.z);
        let n = (MOUTH / cell).ceil() as i32;
        (-n..=n)
            .flat_map(|dz| (-n..=n).map(move |dx| (dx, dz)))
            .filter(|&(dx, dz)| tp_math::hypot2(dx as f64, dz as f64) * cell <= MOUTH)
            .map(|(dx, dz)| (o.x + ((cx + dx) as f64 + 0.5) * cell, o.z + ((cz + dz) as f64 + 0.5) * cell))
            .collect()
    }

    /// A spring of `rate_l_per_s` where the ray from `eye` along `dir` meets the ground (its point), or why none rises there: the
    /// water runs on the terrain, never on an object's floor.
    pub fn spring_tool(&mut self, eye: DVec3, dir: DVec3, rate_l_per_s: f64) -> Result<DVec3, &'static str> {
        if self.terrain.job_ro.is_none() {
            return Err("No spring here: the scene has no terrain for the water to run on");
        }
        let Some(hit) = self.raycast(eye, dir, 120.0) else {
            return Err("No ground there");
        };
        let p = hit.point;
        let Some(ground) = surface_at(&self.terrain, p.x, p.z) else {
            return Err("No ground there");
        };
        let over = p.y - ground;
        if !matches!(hit.target, WorldHitTarget::Terrain { .. }) && (over > FOOT || (hit.normal.y > 0.7 && over > FLOOR)) {
            return Err("No spring on an object: aim at the ground");
        }
        let at = DVec3::new(p.x, ground, p.z);
        // (laid over another: in its place)
        let (over, kept) = std::mem::take(&mut self.water_input.user_springs).into_iter().partition(|s| tp_math::hypot2(s.x - at.x, s.z - at.z) < 2.0 * MOUTH);
        self.water_input.user_springs = kept;
        self.stop_springs(over);
        let columns = self.spring_columns(at);
        // (its litres a second of the world's, the water taking several steps a world step)
        let share = columns.len() as f64 * self.water_speed().unwrap_or(1) as f64;
        for &(wx, wz) in &columns {
            let rate_l_per_s = rate_l_per_s / share;
            if !matches!(self.apply_command(Command::WaterFlow { wx, wz, rate_l_per_s, drain: false }), CommandOutcome::Ok) {
                return Err("No spring there");
            }
        }
        self.water_input.user_springs.push(at);
        Ok(at)
    }

    fn stop_springs(&mut self, list: Vec<DVec3>) {
        for s in list {
            for (wx, wz) in self.spring_columns(s) {
                self.apply_command(Command::WaterStop { wx, wz });
            }
        }
    }

    /// The springs laid by [`Self::spring_tool`] that still run.
    pub fn user_springs(&self) -> &[DVec3] {
        &self.water_input.user_springs
    }

    /// Stop the springs of the Spring tool (how many): never those of the scene. Their water stays and runs away.
    pub fn stop_user_springs(&mut self) -> usize {
        let list = std::mem::take(&mut self.water_input.user_springs);
        let n = list.len();
        self.stop_springs(list);
        n
    }
}
