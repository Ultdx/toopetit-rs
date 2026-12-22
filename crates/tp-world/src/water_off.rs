//! The world's water on its own thread (`voxel-world.ts:linkWater`, phase 29.5), as `tp-app` runs it: the scene's water handed over whole
//! (`WaterLink::adopt`), stepped there at its own speed, its tiles packed to draw there. The world keeps a copy to read (its levels for
//! floating bodies, fires, splashes) and draw from, gives the ground and the air the water asks for, and sends what changed each step. The
//! synchronous step stays the default: the tests and the benches' gates run it.

use glam::DVec3;
use rustc_hash::FxHashMap;
use tp_physics::ground_map::GroundSourceAdapter;
use tp_physics::{BasinMessage, POCKET, WaterCommand, WaterLink, WaterStepInput};

use crate::terrain_stream::COL_SIZE_M;
use crate::water_world::{WorldAirSource, layer_ground};
use crate::world::VoxelWorld;

/// The water as it is played (`play_water`: the port's; the oracle's, the default, without): its steps a world step; its bed's friction
/// (Manning: the oracle's 0.15; under 0.07 `test-river` breaks into surges of 15 to 50 cm, at 0.08 what a dig sends down it lasts 45 s, at
/// 0.11 a few), unless the scene gives its own; the depth its thin fronts are rubbed as (m); the depth a river its scene's spring feeds is
/// filled to at the load (m), and the steps it then runs ahead, `AHEAD` a world step, to run calm (20 s of it in 1.7).
pub const WATER_SPEED: usize = 2;
const WATER_MANNING: f64 = 0.11;
const WATER_LEAST: f64 = 0.05;
const RIVER_FILL: f64 = 0.2;
const RUN_AHEAD: usize = 1200;
const AHEAD: usize = 12;

/// Steps sent and not answered at most: past it, the water goes slower than the world, never the frame.
const BEHIND: u64 = 3;
/// Tiles of ground and blocks of air read for the water in a step at most.
const FILLS: usize = 6;

/// The world's side of its water's thread.
pub struct WaterOff {
    link: WaterLink,
    /// The water's steps a world step (its speed).
    pub steps: usize,
    /// Steps left to run ahead (`RUN_AHEAD`).
    ahead: usize,
    /// Tiles packed to draw, the water's and the lava's.
    ready: [FxHashMap<(i32, i32), Box<[f32]>>; 2],
    basins: Vec<BasinMessage>,
    /// What changed and is still to send (the thread behind), the columns whose air changed.
    edits: Vec<(DVec3, DVec3)>,
    ground: Vec<(DVec3, f64)>,
    columns: Vec<[f64; 6]>,
    pub(crate) air_of: Vec<(i32, i32)>,
    rain: f64,
    disturbances: Vec<[f64; 4]>,
}

impl std::fmt::Debug for WaterOff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaterOff").field("steps", &self.steps).field("lag", &self.link.lag()).finish()
    }
}

impl VoxelWorld {
    /// The water of a world just loaded, as `tp-app` plays it: brisk, on its own thread, its rivers running from the start.
    pub fn play_water(&mut self, loaded: &tp_scene::LoadedScene, steps: usize) {
        self.stand_rivers(loaded);
        self.water.least_radius_m = WATER_LEAST;
        self.water.sea_far = self.far_sea(loaded);
        self.water.cascades = true;
        self.water.varied_swell = true;
        self.water.draw_flow = self.show_flow;
        self.water_input.disturb_on = true;
        if loaded.description.water.as_ref().is_none_or(|w| w.manning.is_none()) {
            self.water.config.manning = WATER_MANNING;
        }
        let filled = self.fill_rivers(loaded, RIVER_FILL);
        self.start_water_thread(steps);
        if let Some(off) = self.water_input.off.as_mut().filter(|_| filled > 0) {
            off.ahead = RUN_AHEAD;
        }
    }

    /// Where the scene's sea is as far as it is seen: over its whole terrain and 500 m around it (the sea goes on past a world's end), over
    /// 5 km at least.
    fn far_sea(&self, loaded: &tp_scene::LoadedScene) -> Option<std::sync::Arc<tp_physics::SeaMap>> {
        let map = self.water.sea_map.as_ref().filter(|_| self.water.sea_mapped)?;
        let job = self.terrain.job_ro.as_ref()?;
        let seed = loaded.description.water.as_ref()?.sea.as_ref()?.point?;
        let o = self.terrain.origin;
        let (mut min, mut side) = ([seed[0] - 2500.0, seed[1] - 2500.0], 5000.0f64);
        if let Some(e) = loaded.description.terrain.as_ref()?.extent.as_ref() {
            let wide = (e.max[0] - e.min[0]).max(e.max[1] - e.min[1]) as f64 * COL_SIZE_M + 1000.0;
            if wide > side {
                min = [o.x + e.min[0] as f64 * COL_SIZE_M - 500.0, o.z + e.min[1] as f64 * COL_SIZE_M - 500.0];
                side = wide;
            }
        }
        // (a million cells at most)
        let cell = (side / 1000.0).max(16.0);
        let s = (50.0 * cell) as i32;
        job.prepare_heights(min, min.map(|v| v + side), s);
        Some(std::sync::Arc::new(map.far(|x, z| job.height_at_scale(x, z, s), seed, min, side, cell)))
    }

    /// Step the water on a thread of its own from now on, `steps` of its steps a world step.
    pub fn start_water_thread(&mut self, steps: usize) {
        if self.terrain.job_ro.is_none() {
            return;
        }
        if let Some(off) = self.water_input.off.as_mut() {
            off.steps = steps.max(1);
            return;
        }
        self.ensure_water_setup();
        {
            // (the lakes' outlets found here: the thread has not the ground between them yet)
            let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            self.water.link_basins(&mut g);
        }
        let copy = self.water.mirror();
        let water = std::mem::replace(&mut self.water, copy);
        let copy = self.lava.mirror();
        let lava = std::mem::replace(&mut self.lava, copy);
        let lava = self.has_lava().then_some(lava);
        // (all of it drawn from the copy at first)
        self.water_drawn.extend(self.water.tiles.keys().copied());
        self.lava_drawn.extend(self.lava.tiles.keys().copied());
        self.water_input.off = Some(Box::new(WaterOff {
            link: WaterLink::adopt(water, lava, std::mem::take(&mut self.springs), std::mem::take(&mut self.water_input.lava_tiles)),
            steps: steps.max(1),
            ahead: 0,
            ready: Default::default(),
            basins: Vec::new(),
            edits: Vec::new(),
            ground: Vec::new(),
            columns: Vec::new(),
            air_of: Vec::new(),
            rain: 0.0,
            disturbances: Vec::new(),
        }));
    }

    fn has_lava(&self) -> bool {
        !self.lava.tiles.is_empty()
    }

    /// Its water's steps a world step, when it runs on its own thread.
    pub fn water_speed(&self) -> Option<usize> {
        self.water_input.off.as_ref().map(|o| o.steps)
    }

    /// The water's awake tiles and all of them.
    pub fn water_counts(&self) -> (usize, usize) {
        match self.water_input.off.as_ref() {
            Some(o) => (o.link.last_stats.active_tiles, o.link.last_stats.total_tiles),
            None => (self.water.active.len(), self.water.tiles.len()),
        }
    }

    /// Wait for the thread to have answered every step sent (tests, benches).
    pub fn settle_water_thread(&mut self) {
        while self.water_input.off.as_ref().is_some_and(|o| o.link.lag() > 0) {
            self.take_water_thread();
            std::thread::yield_now();
        }
    }

    /// A command of the water's, on its thread (its ground given first).
    pub(crate) fn send_water(&mut self, command: WaterCommand) -> bool {
        let Some(mut off) = self.water_input.off.take() else { return false };
        let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
        off.link.command(command, &mut GroundSourceAdapter(&mut g));
        self.water_input.off = Some(off);
        true
    }

    /// Tiles' water or lava set on its thread, basins' levels with them; false when it has none.
    pub(crate) fn set_water_off(&mut self, lava: bool, tiles: &[(i32, i32, Box<[f32; 256]>)], basins: &[(usize, f64)]) -> bool {
        let Some(mut off) = self.water_input.off.take() else { return false };
        let layer = if lava { &self.lava } else { &self.water };
        let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref().filter(|_| !lava), layer);
        off.link.set_water(lava, tiles.to_vec(), basins.to_vec(), &mut GroundSourceAdapter(&mut g));
        self.water_input.off = Some(off);
        true
    }

    /// What the thread sent since the last call: the copy kept true, the tiles to draw, the lava set to rock.
    fn take_water_thread(&mut self) {
        let Some(mut off) = self.water_input.off.take() else { return };
        for s in off.link.poll() {
            for b in s.basins.iter().filter(|b| b.id < POCKET) {
                self.water.mirror_basin(b);
            }
            s.changed_tiles.iter().for_each(|t| self.water.mirror_tile(t));
            s.lava_changed_tiles.iter().for_each(|t| self.lava.mirror_tile(t));
            for d in s.draws {
                if !d.lava {
                    if d.feet.is_empty() {
                        self.water_feet.remove(&d.key);
                    } else {
                        self.water_feet.insert(d.key, d.feet);
                    }
                }
                off.ready[d.lava as usize].insert(d.key, d.instances);
            }
            off.basins.extend(s.basins);
            if let Some(p) = s.pockets {
                self.water.pockets = *p;
            }
            self.water.stats = s.stats;
        }
        self.water_input.frozen.extend(off.link.take_frozen());
        self.water_input.off = Some(off);
    }

    /// A world step of the water on its thread (`step_water`'s): what it sent taken in, what changed sent with the next step.
    pub(crate) fn step_water_off(&mut self, dt: f64) {
        self.take_water_thread();
        let Some(mut off) = self.water_input.off.take() else { return };
        if !self.holds_water() && !self.has_lava() && self.water_input.frozen.is_empty() {
            off.air_of.clear();
            self.water_input.off = Some(off);
            return;
        }
        if !self.water_input.edits.is_empty() {
            let pending = self.water_input.edits.clone();
            self.flood_sea_edits(&pending);
        }
        off.edits.append(&mut self.water_input.edits);
        off.ground.append(&mut self.water_input.ground);
        off.disturbances.append(&mut self.water_input.disturbances);
        off.rain = off.rain.max(self.water_rain());
        if self.water.pockets_on && off.columns.len() < 4 {
            while off.columns.len() < 4 {
                let Some(key) = self.water_input.queue.pop_front() else { break };
                let Some(col) = self.terrain.columns.get(&key) else { continue };
                if !self.water_input.probed.insert(key) {
                    continue;
                }
                let (a, h) = (col.world_origin(), col.volume.dims.y as f64 * tp_voxel::VOXEL);
                off.columns.push([a.x, a.y, a.z, a.x + COL_SIZE_M, a.y + h, a.z + COL_SIZE_M]);
            }
        }
        if off.link.lag() < BEHIND {
            let (o, cell) = (self.water.origin, self.water.config.cell);
            let mut g = layer_ground(&self.terrain, &self.palette, self.water_input.soak.as_ref(), &self.water);
            let mut gl = layer_ground(&self.terrain, &self.palette, None, &self.lava);
            let mut air = WorldAirSource::new(&self.terrain, o, cell);
            // (the air of the columns that came or went read again where the water looked at it)
            for (cx, cz) in off.air_of.drain(..) {
                let at = |c: i32, lo: f64| ((c as f64 * COL_SIZE_M + lo) / cell).floor() as i32;
                off.link.air.refresh(at(cx, 0.0), at(cx, COL_SIZE_M - 1e-6), -(1 << 20), 1 << 20, at(cz, 0.0), at(cz, COL_SIZE_M - 1e-6), &mut air);
            }
            let steps = if off.ahead > 0 { off.steps.max(AHEAD) } else { off.steps };
            off.ahead = off.ahead.saturating_sub(steps);
            let input = WaterStepInput {
                tick: self.tick,
                dt,
                edits: std::mem::take(&mut off.edits),
                ground: std::mem::take(&mut off.ground),
                columns: std::mem::take(&mut off.columns),
                rain_m_per_s: std::mem::take(&mut off.rain),
                steps,
                draws: true,
                disturbances: std::mem::take(&mut off.disturbances),
                ..Default::default()
            };
            off.link.post(input, &mut GroundSourceAdapter(&mut g), Some(&mut GroundSourceAdapter(&mut gl)), &mut air, FILLS);
        }
        self.water_input.off = Some(off);
        if !self.water_input.frozen.is_empty() {
            self.set_rock();
        }
    }

    /// Tiles packed by the thread to draw (`take_water_draws`).
    pub(crate) fn take_thread_draws(&mut self, lava: bool, most: usize, out: &mut Vec<((i32, i32), Box<[f32]>)>) {
        let Some(off) = self.water_input.off.as_mut() else { return };
        let ready = &mut off.ready[lava as usize];
        let keys: Vec<(i32, i32)> = ready.keys().copied().take(most.saturating_sub(out.len())).collect();
        out.extend(keys.into_iter().filter_map(|k| Some((k, ready.remove(&k)?))));
    }

    /// The basins' and pockets' messages of the thread (`take_basin_draws`).
    pub(crate) fn take_thread_basins(&mut self) -> Vec<BasinMessage> {
        self.water_input.off.as_mut().map_or_else(Vec::new, |o| std::mem::take(&mut o.basins))
    }
}
