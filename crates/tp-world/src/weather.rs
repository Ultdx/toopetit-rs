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

use crate::commands::CommandOutcome;
use crate::world::VoxelWorld;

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
            // (its crater only: the oracle's strike throws no loose matter, whatever the tools' blasts do)
            let loose = std::mem::replace(&mut self.blast_loose, 0.0);
            self.explode(at, s.radius, s.radius * 3.0, false, (s.seed * 4294967296.0) as u32);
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
        if self.tick % 60 != 0 {
            return;
        }
        let w = &self.scene_weather;
        if w.events.is_empty() && !w.doc_rain_water.is_some_and(|v| v != 0.0) {
            return;
        }
        let rain = w.rain_into(self.focus.x, self.focus.z, self.weather_time());
        if rain > 0.0 {
            let cell = self.water.config.cell;
            self.water.rain_on(rain / cell);
        }
    }
}
