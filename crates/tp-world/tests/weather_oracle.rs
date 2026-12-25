//! The world's weather as the oracle's (`weather.ts` through `VoxelWorld.applyCommand`, `weather/v1`), golden
//! `tools/oracle/dump_weather.mjs` (`tests/data/weather/`):
//! - a scene's weather, then commands at their ticks (presets as the game's panel sends them, a front with lightning, an event with
//!   its own `at`, fronts dropped, lightning without a front, a wind turning, events refused): every 30 ticks the state, the state at
//!   four points, their rain into the water, wind and sea, the snow lying, the clouds' drift and offsets, the gusts' phases, the sea,
//!   the front's numbers, the flashes, the revision; each to the bit;
//! - a burning tree under the storm preset set at a step: the bricks on fire in their order every 20 steps, as the oracle's (without the
//!   storm's gusts, which are the engine's own), out by the rain; the same tree without it still burning then.
//!
//! And the world's own paths: the rain into the water once a second (counted in what was poured), a flash on the ground the oracle's
//! explosion there (the same flash the page draws), the presets as events.

use std::path::{Path, PathBuf};

use glam::DVec3;
use serde_json::Value;
use slotmap::Key;
use tp_scene::weather::{Strike, rain_rate};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, VoxelWorld, WeatherCommand, WeatherPreset};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/weather")
}

fn world(name: &str) -> VoxelWorld {
    VoxelWorld::from_loaded_scene(&load_scene(name, &FsAssetSource::new(dir())).unwrap())
}

fn row(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

/// Two lists of numbers the same to the bit (a difference: where, and by how many units in the last place).
fn same(mine: &[f64], theirs: &[f64], what: &str) {
    assert_eq!(mine.len(), theirs.len(), "{what}: count");
    for (k, (a, b)) in mine.iter().zip(theirs).enumerate() {
        if a.to_bits() != b.to_bits() && !(*a == 0.0 && *b == 0.0) {
            let ulps = (a.to_bits() as i64 - b.to_bits() as i64).abs();
            panic!("{what} [{k}]: {a:e} against the oracle's {b:e} ({ulps} ulp)");
        }
    }
}

#[test]
fn the_weather_follows_its_events_as_in_the_oracle() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir().join("events.json")).unwrap()).unwrap();
    let mut w = world("weather-events");
    let commands = golden["commands"].as_array().unwrap();
    let samples = golden["samples"].as_array().unwrap();
    let points = [[0.0, 0.0], [900.0, -400.0], [-2500.0, 1800.0], [3000.0, 500.0]];
    let last_tick = samples.last().unwrap()["tick"].as_u64().unwrap();
    let (mut next, mut s_at) = (0, 0);
    let mut last_t = 0.0;
    for tick in 0..=last_tick {
        while next < commands.len() && commands[next]["tick"].as_u64().unwrap() == tick {
            let c = &commands[next];
            next += 1;
            w.tick = tick;
            let refused = match serde_json::from_value::<WeatherCommand>(c["command"].clone()) {
                Ok(cmd) => matches!(w.apply_command(Command::Weather(cmd)), CommandOutcome::Refused(_)),
                Err(_) => true,
            };
            assert_eq!(refused, c["refused"].as_bool().unwrap(), "command at {tick}: {}", c["command"]);
        }
        if tick % 30 != 0 {
            continue;
        }
        let g = &samples[s_at];
        s_at += 1;
        assert_eq!(g["tick"].as_u64().unwrap(), tick);
        w.tick = tick;
        let t = tick as f64 / 60.0;
        let wt = &mut w.scene_weather;
        let fields = |s: tp_scene::weather::WeatherState| vec![s.clouds, s.cirrus, s.wind, s.wind_dir, s.gust, s.storm, s.rain, s.snow, s.rainbow, s.sea];
        same(&fields(wt.state(t)), &row(&g["state"]), &format!("state at {t} s"));
        for (p, gp) in points.iter().zip(g["points"].as_array().unwrap()) {
            let mut mine = fields(wt.state_at(p[0], p[1], t));
            mine.push(wt.rain_into(p[0], p[1], t));
            mine.push(wt.sea_at_point(p[0], p[1], t).gain);
            // (without its wind: its gusts are no longer the oracle's, `tp_scene::weather::gusting`; the state has its speed and heading)
            let mut theirs = row(gp);
            theirs.drain(11..13);
            same(&mine, &theirs, &format!("at ({}, {}), {t} s: state, rain into the water, sea", p[0], p[1]));
        }
        same(&[wt.snow_depth(t)], &[g["snow"].as_f64().unwrap()], &format!("snow lying at {t} s"));
        same(&wt.drift(t), &row(&g["drift"]), &format!("drift at {t} s"));
        same(&wt.gust_phases(t), &row(&g["gusts"]), &format!("gusts at {t} s"));
        same(&wt.cloud_offsets(t), &row(&g["offsets"]), &format!("cloud offsets at {t} s"));
        let sea = wt.sea(t);
        same(&[sea.c, sea.s, sea.gain], &row(&g["sea"]), &format!("sea at {t} s"));
        let mut frame = [0.0; 29];
        let on = wt.front_frame(t, &mut frame);
        assert_eq!(on, !g["front"].is_null(), "a front at {t} s");
        if on {
            same(&frame, &row(&g["front"]), &format!("front at {t} s"));
        }
        let mut strikes: Vec<Strike> = Vec::new();
        wt.strikes(last_t, t, &mut strikes);
        let theirs = g["strikes"].as_array().unwrap();
        assert_eq!(strikes.len(), theirs.len(), "flashes from {last_t} to {t} s");
        for (s, gs) in strikes.iter().zip(theirs) {
            same(&[s.t, s.x, s.z, s.ground as u8 as f64, s.radius, s.seed], &row(gs), &format!("a flash at {} s", s.t));
        }
        assert_eq!(wt.revision, g["revision"].as_u64().unwrap(), "revision at {t} s");
        assert_eq!(wt.events.len() as u64, g["events"].as_u64().unwrap(), "events at {t} s");
        last_t = t;
    }
    assert_eq!(next, commands.len());
    assert_eq!(s_at, samples.len());
}

/// A burning tree, the storm preset set as the panel sends it at a step: the fire step by step as the oracle's, rained out; the same
/// tree without the storm still burning at that time.
#[test]
fn a_storm_douses_a_burning_tree_as_in_the_oracle() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir().join("fire.json")).unwrap()).unwrap();
    let p = row(&golden["point"]);
    let storm_step = golden["storm"].as_u64().unwrap();
    let mut alive_without = 0;
    let mut out_with = 0;
    for case in golden["cases"].as_array().unwrap() {
        let storm = case["storm"].as_bool().unwrap();
        let name = if storm { "storm" } else { "control" };
        let mut w = world("weather-fire");
        let ids: Vec<_> = w.objects.keys().collect();
        let index = |r: u64| ids.iter().position(|id| id.data().as_ffi() == r).map_or(-1, |i| i as i64);
        let lit = w.ignite(DVec3::new(p[0], p[1], p[2]), golden["radius"].as_f64().unwrap());
        assert_eq!(lit as u64, case["lit"].as_u64().unwrap(), "{name}: bricks lit");
        let frames = case["frames"].as_array().unwrap();
        let last = frames.last().unwrap()["step"].as_u64().unwrap();
        let mut f = 0;
        for s in 1..=last {
            w.tick += 1;
            if storm && s == storm_step {
                // (without its gusts, which are no longer the oracle's: `tp_scene::weather::gusting`)
                let mut storm = WeatherPreset::Storm.command();
                storm.event.as_mut().unwrap().fields.gust = Some(0.0);
                assert!(matches!(w.apply_command(Command::Weather(storm)), CommandOutcome::Ok));
            }
            w.step_fire();
            if s % 20 != 0 {
                continue;
            }
            let g = &frames[f];
            f += 1;
            let burning: Vec<[i64; 4]> = w.fire.bricks().map(|b| [index(b.o), b.key.0 as i64, b.lit as i64, b.burnt as i64]).collect();
            let want: Vec<[i64; 4]> = g["burning"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| {
                    let b = row(b);
                    [b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64]
                })
                .collect();
            let st = &g["stats"];
            let stats = [w.fire.stats.cells, w.fire.stats.lit, w.fire.stats.out, w.fire.stats.turns];
            let want_stats = [st["cells"].as_u64().unwrap(), st["lit"].as_u64().unwrap(), st["out"].as_u64().unwrap(), st["turns"].as_u64().unwrap()];
            let first = burning.iter().zip(&want).position(|(a, b)| a != b);
            assert!(
                burning == want && stats == want_stats && w.fire.steam.len() as u64 / 3 == g["steam"].as_u64().unwrap(),
                "{name}: step {s}: {} bricks on fire against {}, stats {stats:?} against {want_stats:?}; first difference at {first:?}",
                burning.len(),
                want.len(),
            );
            // (the step the storm has put it out, with its rain)
            if s == 900 {
                if storm {
                    out_with = w.fire.stats.out;
                    assert_eq!(w.fire.len(), 0, "the storm put the tree's fire out");
                } else {
                    alive_without = w.fire.len();
                }
            }
        }
        assert_eq!(f, frames.len());
    }
    assert!(out_with > 0, "rained out, not burnt out");
    assert!(alive_without > 0, "without the storm the tree still burns at the same step");
}

/// The rain into the water there is (`rainInto`, `rainOn`): once a second, a second of what falls at the focus (`rainWater` times
/// `rainRate` of the rain there, m/s), on each column holding water; counted in what was poured. A preset brings none.
#[test]
fn rain_falls_into_the_water_once_a_second() {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    w.apply_command(Command::WaterPour { wx: 0.5, wz: 0.5, volume_m3: 0.4 });
    // (the pool settled first)
    for _ in 0..240 {
        w.step(tp_world::FIXED_DT);
    }
    let cell = w.water.config.cell;
    let wet = |w: &VoxelWorld| -> usize {
        let film = w.water.config.film;
        w.water.tiles.values().map(|t| t.depth.iter().filter(|&&d| d > film).count()).sum()
    };
    // (the storm preset: rain, no rain into the water)
    assert!(matches!(w.apply_command(Command::Weather(WeatherPreset::Storm.command())), CommandOutcome::Ok));
    let poured = w.water.stats.poured_cells;
    for _ in 0..240 {
        w.step(tp_world::FIXED_DT);
    }
    assert_eq!(w.water.stats.poured_cells, poured, "a preset pours nothing into the water");
    // (now all of what falls, from now on: the storm's rain over the focus)
    let e: tp_scene::weather::WeatherEvent = serde_json::from_str(r#"{"rainWater": 1, "fade": 0}"#).unwrap();
    assert!(matches!(w.apply_command(Command::Weather(WeatherCommand { event: Some(e), ..Default::default() })), CommandOutcome::Ok));
    let mut seconds = 0;
    while seconds < 5 {
        let before = (w.water.stats.poured_cells, wet(&w));
        w.step(tp_world::FIXED_DT);
        if w.tick % 60 != 0 {
            assert_eq!(w.water.stats.poured_cells, before.0, "rain only once a second (tick {})", w.tick);
            continue;
        }
        seconds += 1;
        let t = w.tick as f64 / 60.0;
        let rain = w.scene_weather.state_at(w.focus.x, w.focus.z, t).rain;
        assert!(rain > 0.7, "the storm's rain at {t} s: {rain}");
        let cells = rain_rate(rain) / 3.6e6 / cell;
        let got = w.water.stats.poured_cells - before.0;
        let want = cells * before.1 as f64;
        assert!(before.1 > 0 && (got - want).abs() <= 1e-9 * want, "{t} s: {got} cells poured against {want} ({} columns wet)", before.1);
    }
}

/// A flash that reaches the ground is the oracle's explosion there (`stepWeather`): a crater where the bolt the page draws falls,
/// its fire lit first when its seed is under 0.6; none without events.
#[test]
fn a_ground_strike_blasts_where_its_bolt_falls() {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    // (one strike a second, all of them to the ground, within 6 m of the origin, where the flat ground's columns are loaded)
    let e: tp_scene::weather::WeatherEvent =
        serde_json::from_str(r#"{"fade": 0, "lightning": {"rate": 1, "ground": 1, "radius": 0.5, "reach": 6, "centre": [0, 0]}}"#).unwrap();
    for _ in 0..30 {
        w.step(tp_world::FIXED_DT);
    }
    assert!(matches!(w.apply_command(Command::Weather(WeatherCommand { event: Some(e), ..Default::default() })), CommandOutcome::Ok));
    let start = w.tick;
    let mut drawn: Vec<Strike> = Vec::new();
    let blasts = w.stats.total_blasts;
    for _ in 0..600 {
        w.step(tp_world::FIXED_DT);
    }
    // (the page's strikes over the same time, from the same events: the ones the world blasted)
    w.scene_weather.strikes(start as f64 / 60.0, w.tick as f64 / 60.0, &mut drawn);
    let ground: Vec<&Strike> = drawn.iter().filter(|s| s.ground).collect();
    assert!(ground.len() >= 5, "{} strikes on the ground in 10 s", ground.len());
    assert_eq!(w.weather_strikes, ground.len() as u64, "each ground strike blasted once");
    assert_eq!(w.stats.total_blasts - blasts, ground.len() as u64);
    // (a crater under each: the ground lower there than the flat ground's top)
    let top = w.terrain.ground_height_m(50.0, 50.0);
    for s in &ground {
        let here = w.terrain.column_surface(s.x, s.z).map(|c| c.0);
        assert!(here.is_none_or(|y| y < top - 0.05), "a crater under the strike at ({:.2}, {:.2}): {here:?} against {top}", s.x, s.z);
    }
}

/// Flashes far from the loaded columns leave nothing there (the oracle announces no crater where no column is near:
/// `objectsNear(point, radius).some((c) => c.column)`): counted, a crater only under those that fall where columns are loaded.
#[test]
fn far_strikes_leave_no_crater_where_no_column_is_loaded() {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    let e: tp_scene::weather::WeatherEvent =
        serde_json::from_str(r#"{"fade": 0, "lightning": {"rate": 3, "ground": 1, "radius": 0.5, "reach": 12, "centre": [0, 0]}}"#).unwrap();
    for _ in 0..30 {
        w.step(tp_world::FIXED_DT);
    }
    assert!(matches!(w.apply_command(Command::Weather(WeatherCommand { event: Some(e), ..Default::default() })), CommandOutcome::Ok));
    let blasts = w.stats.total_blasts;
    for _ in 0..600 {
        w.step(tp_world::FIXED_DT);
    }
    let made = w.stats.total_blasts - blasts;
    assert!(w.weather_strikes >= 20, "{} strikes in 10 s", w.weather_strikes);
    assert!(made > 0 && made < w.weather_strikes, "{made} blasts of {} strikes", w.weather_strikes);
    assert_eq!(w.terrain.craters.len() as u64, made, "a crater for each blast, none where no column is loaded");
    // (the focus streams a ±6.4 m square of columns, `TerrainField.square`, so loaded-column strikes
    // stay within 6.4 + 0.5 < 8.0 m along both axes while far strikes up to 12 m away leave nothing)
    for c in &w.terrain.craters {
        assert!(
            c.center.x.abs().max(c.center.z.abs()) < 8.0,
            "a crater at {:?}, away from the loaded columns",
            c.center
        );
    }
}

/// `test-weather` (the oracle's scene: a front with ground strikes, 1.2 m, along 24 km): its flashes 9 km away, where no column is
/// loaded, are counted and leave nothing, the step unhurt.
#[test]
fn test_weather_strikes_far_away_leave_nothing() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-weather", &FsAssetSource::new(scenes)).unwrap());
    // (its lightning at full strength from 120 s: two minutes on)
    w.tick = 120 * 60;
    let (craters, columns) = (w.terrain.craters.len(), w.terrain.columns.len());
    let mut slowest: f64 = 0.0;
    for _ in 0..1200 {
        let t0 = std::time::Instant::now();
        let before = w.weather_strikes;
        w.step(tp_world::FIXED_DT);
        if w.weather_strikes > before {
            slowest = slowest.max(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    eprintln!("test-weather: {} ground strikes in 20 s, the slowest of their steps {slowest:.2} ms; columns {columns} -> {}", w.weather_strikes, w.terrain.columns.len());
    assert!(w.weather_strikes >= 1, "ground strikes along the front");
    assert_eq!(w.terrain.craters.len(), craters, "no crater 9 km away");
}
