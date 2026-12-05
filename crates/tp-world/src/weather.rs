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
use tp_scene::weather::{MAX_EVENTS, Strike, Weather, WeatherEvent, WeatherLightning, WeatherState, event_problem, preset_event};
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
    Downpour,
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
            Self::Downpour => "downpour",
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

    /// The weathers in the order a panel lists them.
    pub const ALL: [Self; 8] =
        [Self::Clear, Self::Cloudy, Self::Overcast, Self::Rain, Self::Downpour, Self::Storm, Self::Snow, Self::Blizzard];

    /// Its name as a panel shows it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "Clear",
            Self::Cloudy => "Cloudy",
            Self::Overcast => "Overcast",
            Self::Rain => "Rain",
            Self::Downpour => "Downpour",
            Self::Storm => "Storm",
            Self::Snow => "Snow",
            Self::Blizzard => "Blizzard",
        }
    }

    /// As `tp-app` sends it (not the oracle's when `heavy_storm`, session 44): [`Self::command`], but the storm a downpour with its
    /// lightning around `centre` (x, z: where the eye is), as [`STORM_HEAVY`] says. The oracle's storm rains as a shower (0.75) and
    /// flashes only where an event or the scene asks: in play it looked like rain under a dark sky. The goldens send [`Self::command`].
    pub fn command_at(self, centre: [f64; 2], heavy_storm: bool) -> WeatherCommand {
        let mut c = self.command();
        if heavy_storm
            && self == Self::Storm
            && let Some(e) = c.event.as_mut()
        {
            let h = STORM_HEAVY;
            e.fields.rain = Some(h.rain);
            e.fields.wind = Some(h.wind);
            e.fields.gust = Some(h.gust);
            e.fields.storm = Some(h.storm);
            e.lightning = Some(WeatherLightning {
                rate: Some(h.lightning),
                ground: Some(h.ground),
                radius: Some(0.0),
                reach: Some(h.reach),
                centre: Some(serde_json::json!([centre[0], centre[1]])),
                ..Default::default()
            });
        }
        c
    }
    /// The weather in play as a panel lights it (session 44): the preset whose fields, over the scene's own weather, give where the
    /// weather is going ([`Weather::heading`]: the fades of the events begun over, fronts apart), the storm the oracle's or the app's;
    /// none when a slider or the scene's own events took it away from all of them. A preset just chosen lights at once, its fade
    /// not over; Clear (the scene's own weather) last, a preset the scene's weather already is lit rather than it.
    pub fn in_play(w: &Weather, t: f64) -> Option<Self> {
        let now = w.heading(t);
        let mut order = Self::ALL;
        order.rotate_left(1);
        order.into_iter().find(|p| {
            let heavy = p.command_at([0.0, 0.0], true).event;
            [p.command().event, heavy].into_iter().flatten().any(|e| same_weather(&now, &w.settled_under(&e)))
        })
    }
}

/// Two states of the weather the same but for a slider's rounding (fronts apart; the wind's direction within a degree).
fn same_weather(a: &WeatherState, b: &WeatherState) -> bool {
    let close = |x: f64, y: f64| (x - y).abs() <= 0.01 * (1.0 + y.abs());
    let turn = (a.wind_dir - b.wind_dir).rem_euclid(std::f64::consts::TAU);
    close(a.clouds, b.clouds)
        && close(a.cirrus, b.cirrus)
        && close(a.wind, b.wind)
        && close(a.gust, b.gust)
        && close(a.storm, b.storm)
        && close(a.rain, b.rain)
        && close(a.snow, b.snow)
        && close(a.rainbow, b.rainbow)
        && close(a.sea, b.sea)
        && turn.min(std::f64::consts::TAU - turn) <= 1f64.to_radians()
}

/// The storm `tp-app` sends by name (`WeatherPreset::command_at`): a downpour (60 mm/h) in a gusting wind, a flash every 2.5 s within
/// `reach` m of the eye, a third of them bolts to the ground. Their `radius` is 0: drawn and heard, they neither blast nor light fires
/// (a front's strikes do, from the weather panel).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeavyStorm {
    pub rain: f64,
    pub wind: f64,
    pub gust: f64,
    pub storm: f64,
    /// Flashes a second.
    pub lightning: f64,
    /// The share of them that reach the ground.
    pub ground: f64,
    /// How far from the eye they fall (m).
    pub reach: f64,
}

pub const STORM_HEAVY: HeavyStorm = HeavyStorm { rain: 1.0, wind: 16.0, gust: 0.8, storm: 0.95, lightning: 0.4, ground: 0.35, reach: 6000.0 };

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

#[cfg(test)]
mod tests {
    use super::*;
    use tp_scene::weather::{Weather, WeatherFields, preset_event};

    /// The storm `tp-app` sends (session 44): a downpour with lightning around the eye, its bolts neither blasting nor lighting fires; the
    /// other weathers, and the storm without `heavy_storm`, the oracle's preset as `command` sends it (the goldens').
    #[test]
    fn the_apps_storm_is_a_downpour_with_lightning_around_the_eye() {
        let centre = [1200.0, -300.0];
        for p in WeatherPreset::ALL {
            assert_eq!(p.command_at(centre, false), p.command(), "{}", p.name());
            if p != WeatherPreset::Storm {
                assert_eq!(p.command_at(centre, true), p.command(), "{}", p.name());
            }
            assert!(p == WeatherPreset::Clear || preset_event(p.name(), 4.0).fields != Default::default(), "{} is a preset", p.name());
        }
        let c = WeatherPreset::Storm.command_at(centre, true);
        assert!(c.clear && !c.drop_fronts);
        let e = c.event.clone().unwrap();
        assert_eq!(e.fields.rain, Some(STORM_HEAVY.rain));
        assert!(e.fields.rain > preset_event("storm", 4.0).fields.rain, "heavier than the oracle's storm");
        let l = e.lightning.as_ref().unwrap();
        assert_eq!(l.radius, Some(0.0), "drawn, never blasting");
        assert!(event_problem(&e).is_none(), "{:?}", event_problem(&e));
        // (its flashes: about one every 2.5 s, all within its reach of the eye, a third or so to the ground)
        let mut w = Weather::from_value(None, 7);
        w.add(e);
        let mut s = Vec::new();
        w.strikes(10.0, 310.0, &mut s);
        assert!((80..=160).contains(&s.len()), "{} flashes in 300 s", s.len());
        assert!(s.iter().all(|s| (s.x - centre[0]).hypot(s.z - centre[1]) <= STORM_HEAVY.reach + 1e-6));
        let ground = s.iter().filter(|s| s.ground).count();
        assert!(ground * 5 > s.len() && ground * 2 < s.len(), "{ground} of {} to the ground", s.len());
    }
    /// F3's weather row lights the weather in play (session 44): the preset chosen at once, the oracle's storm or the app's, none once a
    /// slider moved it or under a scene's own storm (not a front's), the preset again when the slider is back.
    #[test]
    fn the_weather_in_play_is_the_preset_it_goes_to() {
        let mut w = Weather::from_value(Some(&serde_json::json!({"clouds": 0.25, "cirrus": 0.3, "wind": 5})), 3);
        assert_eq!(WeatherPreset::in_play(&w, 0.0), Some(WeatherPreset::Clear), "the scene's own weather, no event");
        let send = |w: &mut Weather, c: WeatherCommand, at: f64| {
            if c.clear {
                w.set_events(Vec::new());
            }
            let mut e = c.event.unwrap();
            e.at = Some(at);
            w.add(e);
        };
        for p in WeatherPreset::ALL {
            for heavy in [false, true] {
                send(&mut w, p.command_at([0.0, 0.0], heavy), 10.0);
                assert_eq!(WeatherPreset::in_play(&w, 9.0), Some(WeatherPreset::Clear), "{} not begun: the scene's own", p.name());
                assert_eq!(WeatherPreset::in_play(&w, 10.5), Some(p), "{} heavy {heavy}, its fade not over", p.name());
                assert_eq!(WeatherPreset::in_play(&w, 100.0), Some(p), "{} heavy {heavy}", p.name());
            }
        }
        // (a slider: the rain moved off the downpour's, then back)
        send(&mut w, WeatherPreset::Downpour.command(), 0.0);
        let slider = |at: f64, fields: WeatherFields| WeatherEvent { at: Some(at), fade: Some(4.0), fields, ..Default::default() };
        let rain = |at: f64, v: f64| slider(at, WeatherFields { rain: Some(v), ..Default::default() });
        w.add(rain(20.0, 0.8));
        assert_eq!(WeatherPreset::in_play(&w, 21.0), None);
        w.add(rain(30.0, 1.0));
        assert_eq!(WeatherPreset::in_play(&w, 31.0), Some(WeatherPreset::Downpour));
        // (the wind turned by a slider)
        w.add(slider(40.0, WeatherFields { wind_dir: Some(2.0), ..Default::default() }));
        assert_eq!(WeatherPreset::in_play(&w, 41.0), None);
        // (a scene's own storm over the whole sky, no preset's; test-weather's is a front, apart as the fronts are: Clear until it
        // is overhead)
        let own = serde_json::json!({"clouds": 0.25, "cirrus": 0.3, "wind": 5, "events": [
            {"at": 0, "fade": 120, "clouds": 1, "storm": 0.95, "rain": 0.9, "wind": 14, "gust": 0.7}]});
        let w = Weather::from_value(Some(&own), 3);
        assert_eq!(WeatherPreset::in_play(&w, 1.0), None);
    }
}
