//! The world's weather (`weather.ts`, phase 32): the scene's [`Weather`] (`VoxelWorld::scene_weather`), a pure function of the
//! scene's `environment.weather`, its seed, the simulated time (`tick / 60`) and the authority's events, and what it does to the
//! world. Only the events travel (`weather/v1`, [`WeatherCommand`]): never a cloud, a drop, a flash nor a cell of snow; the page
//! takes them by the weather's `revision` and draws the same sky, the same rain and the same bolts.
//!
//! What it does here: the rain into the water there is, once a second (`water-thread.ts:step`, `ShallowWater::rain_on`, counted in
//! what was poured), and a flash that reaches the ground an explosion there, the same flashes on every client (`stepWeather`). The
//! fire reads its rain and wind (`fire_world.rs`).

use glam::DVec3;
use serde::{Deserialize, Serialize};
use tp_scene::weather::{MAX_EVENTS, Strike, WeatherEvent, event_problem, preset_event};
use tp_voxel::{BRICK_CELLS, BrickKey, VOXEL as VOXEL_SIZE_M};

use crate::commands::CommandOutcome;
use crate::world::VoxelWorld;

/// Per-world progressive lying-snow updater (`voxel-world.ts`: `snowQueue`, `snowAsked`, `snowScan`, phase 32.4).
#[derive(Debug, Default)]
pub struct SnowStepper {
    pub(crate) queue: Vec<(i32, i32)>,
    pub(crate) asked: usize,
    pub(crate) scan: i32,
    pub columns_updated: u64,
    pub bricks_updated: u64,
}

/// The weather (`weather/v1`, `commands.ts:WeatherCommand`): an event of the authority's list, the same state on every client from
/// it; its `at` absent: now (the world's `tick / 60`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeatherCommand {
    /// (none, with `clear` or `drop_fronts`: nothing added)
    pub event: Option<WeatherEvent>,
    /// The fronts so far forgotten first.
    #[serde(default)]
    pub drop_fronts: bool,
    /// The events so far forgotten first (the scene's and the commands'; a tool's, for tests).
    #[serde(default)]
    pub clear: bool,
}

/// How long a weather chosen by name takes to set in (s, `weather-panel.ts:fade`).
pub const PRESET_FADE: f64 = 4.0;

/// The weathers `tp-app`'s panel sets by name (`WEATHER_PRESETS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherPreset {
    Clear,
    Cloudy,
    Overcast,
    Rain,
    Storm,
    Snow,
    Blizzard,
}

impl WeatherPreset {
    /// Its name in `WEATHER_PRESETS`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Cloudy => "cloudy",
            Self::Overcast => "overcast",
            Self::Rain => "rain",
            Self::Storm => "storm",
            Self::Snow => "snow",
            Self::Blizzard => "blizzard",
        }
    }

    /// As the oracle's panel sends it (`weather-panel.ts:applyPreset`): the preset's fields as an event over [`PRESET_FADE`] s, the
    /// events so far forgotten. (No preset brings lightning nor rain into the water: an event or the scene asks for them.)
    pub fn command(self) -> WeatherCommand {
        WeatherCommand { event: Some(preset_event(self.name(), PRESET_FADE)), drop_fronts: false, clear: true }
    }
}

impl VoxelWorld {
    /// The weather's time: the simulated seconds of the step (`tick / 60`), never a sum of steps.
    #[inline]
    pub fn weather_time(&self) -> f64 {
        self.tick as f64 / 60.0
    }

    /// `weather/v1` (`voxel-world.ts:applyCommand`): the event checked (`eventProblem`), the list's room, what is forgotten first,
    /// then the event added, at the step's time when it gives none.
    pub fn weather_command(&mut self, c: WeatherCommand) -> CommandOutcome {
        let problem = match &c.event {
            None if c.clear || c.drop_fronts => None,
            None => Some("Weather: an event expected".to_string()),
            Some(e) => event_problem(e),
        };
        if let Some(p) = problem {
            return CommandOutcome::Refused(p);
        }
        if self.scene_weather.events.len() >= MAX_EVENTS {
            return CommandOutcome::Refused("Weather: too many events".into());
        }
        if c.clear {
            self.scene_weather.set_events(Vec::new());
        }
        if c.drop_fronts {
            self.scene_weather.drop_fronts();
        }
        // (nothing to add: only what was forgotten)
        let Some(mut e) = c.event else {
            return CommandOutcome::Ok;
        };
        e.at = Some(e.at.unwrap_or(self.weather_time()));
        self.scene_weather.add(e);
        CommandOutcome::Ok
    }

    /// The weather's step (`stepWeather`): a flash of the step that reaches the ground is an explosion there (its size the event's; a
    /// radius of 0: none), wherever it falls, the same flashes on every client (`Weather::strikes`); a share of them (their seed under
    /// 0.6) lights what burns there first. Nothing without events.
    pub(crate) fn step_weather(&mut self) {
        if self.scene_weather.events.is_empty() || self.tick == 0 {
            return;
        }
        let mut strikes: Vec<Strike> = Vec::new();
        self.scene_weather.strikes((self.tick - 1) as f64 / 60.0, self.weather_time(), &mut strikes);
        for s in strikes {
            if !s.ground || !(s.radius > 0.0) {
                continue;
            }
            let Some(y) = self.strike_ground(s.x, s.z) else {
                continue;
            };
            self.weather_strikes += 1;
            if s.seed < 0.6 {
                self.ignite(DVec3::new(s.x, y - 0.05, s.z), s.radius + 0.5);
            }
            // (where no column is loaded near it, nothing: the oracle announces no crater, `objectsNear(..).some(c => c.column)`,
            // and the port's would be carved into those columns when they come)
            let at = DVec3::new(s.x, y, s.z);
            if !self.column_near(at, s.radius) {
                continue;
            }
            // (its crater only: the oracle's strike throws no loose matter, whatever the tools' blasts do,
            // and uses explicit energy `s.radius * 1.5`, `voxel-world.ts:4099`)
            let loose = std::mem::replace(&mut self.blast_loose, 0.0);
            self.explode_at_with_energy(
                at,
                s.radius,
                s.radius * 3.0,
                Some(s.radius * 1.5),
                false,
                (s.seed * 4294967296.0) as u32,
                None,
            );
            self.blast_loose = loose;
        }
    }

    /// Whether a loaded column's box comes within `r` of `p` (`TerrainField.objectsNear(p, r).some((c) => c.column)`).
    fn column_near(&self, p: DVec3, r: f64) -> bool {
        let t = &self.terrain;
        let (cx0, cz0) = t.col_coords(p.x - r, p.z - r);
        let (cx1, cz1) = t.col_coords(p.x + r, p.z + r);
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                let Some(col) = t.columns.get(&(cx, cz)) else { continue };
                let lo = col.world_origin();
                let d = col.volume.dims;
                let hi = lo + DVec3::new(d.x as f64, d.y as f64, d.z as f64) * tp_voxel::VOXEL;
                if p.cmpge(lo - r).all() && p.cmple(hi + r).all() {
                    return true;
                }
            }
        }
        false
    }

    /// Where a flash meets the terrain (`TerrainField.surfaceAt ?? pristineHeight`): the loaded column's top, else the generated
    /// relief's; none without a terrain.
    fn strike_ground(&self, x: f64, z: f64) -> Option<f64> {
        let t = &self.terrain;
        if t.job_ro.is_none() && !t.flat_ground {
            return None;
        }
        t.column_surface(x, z)
            .map(|s| s.0)
            .or_else(|| t.job_ro.as_ref().and_then(|j| j.height_at_world(x, z)))
            .or_else(|| t.flat_ground.then(|| t.ground_height_m(x, z)))
    }

    /// The rain on the water there is (`water-thread.ts:step`, phase 32.3): once a second (the step whose tick is a multiple of 60),
    /// a second of what falls into it at the focus (`Weather::rain_into`, m/s), before the water's step; nothing woken.
    pub(crate) fn rain_on_water(&mut self) {
        let rain = self.water_rain();
        if rain > 0.0 {
            let cell = self.water.config.cell;
            self.water.rain_on(rain / cell);
        }
    }

    /// What rains into the water at this step (m): a second of it once a second, 0 at the others.
    pub(crate) fn water_rain(&self) -> f64 {
        let w = &self.scene_weather;
        if self.tick % 60 != 0 || (w.events.is_empty() && !w.doc_rain_water.is_some_and(|v| v != 0.0)) {
            return 0.0;
        }
        w.rain_into(self.focus.x, self.focus.z, self.weather_time())
    }

    /// Number of async `snow_bricks` jobs currently in flight on the column worker pool.
    #[inline]
    pub fn snow_pending(&self) -> usize {
        self.snow_stepper.asked
    }

    /// Lying snow as real matter on loaded terrain columns (`voxel-world.ts:stepSnow`, phase 32.4):
    /// depth is a pure function of `weather_time()`, shared with the generators; loaded columns are
    /// brought up to date progressively (1 per step synchronously, up to 4 in flight on `ColumnPool`),
    /// merged where air/surface and snow differ while preserving edits.
    pub fn step_snow(&mut self) {
        if self.terrain.job_ro.is_none() {
            return;
        }
        // Harvest any completed async `snow_bricks` jobs from the column worker pool.
        #[cfg(not(target_arch = "wasm32"))]
        while let Some(res) = self.terrain.take_snow_bricks() {
            self.snow_stepper.asked = self.snow_stepper.asked.saturating_sub(1);
            let key = (res.cx, res.cz);
            let still_matches = self
                .terrain
                .columns
                .get(&key)
                .is_some_and(|c| c.y_min_cm == res.y_base && c.volume.dims.y == res.height);
            if still_matches {
                if let Some(bricks) = res.bricks {
                    self.merge_snow(key, &bricks);
                } else if let Some(col) = self.terrain.columns.get_mut(&key) {
                    col.snow = None;
                }
            } else if let Some(col) = self.terrain.columns.get_mut(&key) {
                col.snow = None;
            }
        }

        let depth = (self.scene_weather.snow_depth(self.weather_time()) + 0.5).floor() as i32;
        let job_depth = self.terrain.snow_depth();
        if depth == 0 && job_depth == 0 && self.snow_stepper.queue.is_empty() && self.snow_stepper.asked == 0 {
            return;
        }
        if depth != job_depth {
            self.terrain.set_snow_depth(depth);
            self.snow_stepper.scan = 0;
        }
        let scan = self.snow_stepper.scan;
        self.snow_stepper.scan -= 1;
        if scan <= 0 {
            self.snow_stepper.scan = 30;
            self.snow_stepper.queue.clear();
            let mut behind: Vec<(i32, i32)> = self
                .terrain
                .columns
                .iter()
                .filter(|(_, c)| c.snow != Some(depth))
                .map(|(&k, _)| k)
                .collect();
            behind.sort_unstable();
            self.snow_stepper.queue = behind;
        }
        let has_pool = self.terrain.pool_size() > 0;
        while self.snow_stepper.asked < 4 {
            let Some(key) = self.snow_stepper.queue.pop() else {
                break;
            };
            let Some(col) = self.terrain.columns.get(&key) else {
                continue;
            };
            if col.snow == Some(depth) {
                continue;
            }
            if depth > 0 {
                let pos = col.world_origin();
                let top = pos.y + (col.volume.dims.y - 16) as f64 * VOXEL_SIZE_M;
                let surf = self
                    .terrain
                    .column_surface(pos.x + 0.32, pos.z + 0.32)
                    .map(|s| s.0)
                    .unwrap_or(0.0);
                self.terrain.fit_up(
                    DVec3::new(pos.x + 0.1, 0.0, pos.z + 0.1),
                    DVec3::new(pos.x + 0.2, 0.0, pos.z + 0.2),
                    top.max(surf + (depth as f64 * 1.6) / 100.0),
                    self.tick,
                );
            }
            let Some(col) = self.terrain.columns.get_mut(&key) else {
                continue;
            };
            let (cx, cz) = key;
            let y_base = col.y_min_cm;
            let height = col.volume.dims.y;
            col.snow = Some(depth);
            if !has_pool {
                let bricks = self.terrain.snow_bricks(cx, cz, y_base, height);
                self.merge_snow(key, &bricks);
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                if self.terrain.ask_snow_bricks(cx, cz, y_base, height) {
                    self.snow_stepper.asked += 1;
                } else if let Some(col) = self.terrain.columns.get_mut(&key) {
                    col.snow = None;
                }
            }
        }
    }

    /// Merge generated snow bricks into loaded column `key` (`voxel-world.ts:mergeSnow`).
    pub fn merge_snow(
        &mut self,
        key: (i32, i32),
        bricks: &[(BrickKey, Box<[u8; BRICK_CELLS]>)],
    ) -> usize {
        let n = self.terrain.merge_snow(key, bricks);
        self.snow_stepper.columns_updated += 1;
        self.snow_stepper.bricks_updated += n as u64;
        n
    }
}
