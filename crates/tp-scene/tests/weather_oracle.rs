//! The weather of `weather-storm-approach` against the oracle's (`weather.ts`): states at points and times (its front over
//! them), the front's 29 numbers, the clouds' offsets, the gusts' phases and the clouds' field. Golden values dumped under Node.

use std::path::Path;

use serde_json::Value;
use tp_scene::weather::{Weather, cloud_field};

fn close(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{what}: {a} against the oracle's {b}");
}

#[test]
fn weather_storm_approach_matches_the_oracle() {
    let scene = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/weather-storm-approach.json"));
    let Ok(text) = std::fs::read_to_string(scene) else {
        eprintln!("oracle scene not found: skipped");
        return;
    };
    let scene: Value = serde_json::from_str(&text).unwrap();
    let golden: Value = serde_json::from_str(include_str!("data/weather-storm.json")).unwrap();
    let seed = golden["seed"].as_i64().unwrap() as i32;
    let mut w = Weather::from_value(scene.pointer("/environment/weather"), seed);
    let row = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    for s in golden["states"].as_array().unwrap() {
        let g = row(s);
        let st = w.state_at(g[1], g[2], g[0]);
        let mine = [st.clouds, st.cirrus, st.wind, st.wind_dir, st.gust, st.storm, st.rain, st.snow, st.sea];
        for (k, v) in mine.iter().enumerate() {
            close(*v, g[3 + k], &format!("state {k} at t {} ({}, {})", g[0], g[1], g[2]));
        }
    }
    for f in golden["fronts"].as_array().unwrap() {
        let g = row(f);
        let mut out = [0.0; 29];
        w.front_frame(g[0], &mut out);
        for k in 0..29 {
            close(out[k], g[1 + k], &format!("front number {k} at t {}", g[0]));
        }
    }
    for (o, gu) in golden["offsets"].as_array().unwrap().iter().zip(golden["gusts"].as_array().unwrap()) {
        let (g, h) = (row(o), row(gu));
        let off = w.cloud_offsets(g[0]);
        let ph = w.gust_phases(h[0]);
        for k in 0..4 {
            close(off[k], g[1 + k], &format!("cloud offset {k} at t {}", g[0]));
            close(ph[k], h[1 + k], &format!("gust phase {k} at t {}", h[0]));
        }
    }
    for f in golden["fields"].as_array().unwrap() {
        let g = row(f);
        close(cloud_field(g[0], g[1], 3.0), g[2], "cloud field, 3 octaves");
        close(cloud_field(g[0], g[1], 1.5), g[3], "cloud field, 1.5 octaves");
    }
}

/// The flashes of `weather-storm-approach` (a front) and of a storm without one over ten minutes, their strength and their first
/// bolts, against the oracle's (`weather.ts`: `strikes`, `flashAt`, `boltPath`; `tools/oracle/dump_lightning.mjs`).
#[test]
fn lightning_matches_the_oracle() {
    use tp_scene::weather::{Strike, bolt_path, flash_at};
    let golden: Value = serde_json::from_str(include_str!("data/lightning.json")).unwrap();
    let row = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    for case in golden["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let w = Weather::from_value(Some(&case["doc"]), case["seed"].as_i64().unwrap() as i32);
        let mut mine: Vec<Strike> = Vec::new();
        w.strikes(0.0, 600.0, &mut mine);
        let theirs = case["strikes"].as_array().unwrap();
        assert_eq!(mine.len(), theirs.len(), "{name}: strikes");
        for (m, g) in mine.iter().zip(theirs) {
            let g = row(g);
            close(m.t, g[0], &format!("{name}: a strike's time"));
            close(m.x, g[1], &format!("{name}: a strike's x at {}", g[0]));
            close(m.z, g[2], &format!("{name}: a strike's z at {}", g[0]));
            assert_eq!(m.ground, g[3] == 1.0, "{name}: ground at {}", g[0]);
            close(m.radius, g[4], &format!("{name}: radius"));
            close(m.seed, g[5], &format!("{name}: seed"));
        }
        // (asked frame by frame: the same flashes)
        let mut stepped = Vec::new();
        let mut t = 0.0;
        while t < 600.0 {
            let t1 = (t + 7.0 / 60.0f64).min(600.0);
            w.strikes(t, t1, &mut stepped);
            t += 7.0 / 60.0;
        }
        assert_eq!(stepped.len() as u64, case["stepped"].as_u64().unwrap(), "{name}: strikes asked frame by frame");
        let grounds: Vec<&Strike> = mine.iter().filter(|s| s.ground).take(4).collect();
        for (s, g) in grounds.iter().zip(case["bolts"].as_array().unwrap()) {
            let mut out = Vec::new();
            bolt_path(s, 1800.0, 12.5, &mut out);
            let g = row(g);
            assert_eq!(out.len(), g.len(), "{name}: a bolt's numbers");
            for (k, (a, b)) in out.iter().zip(&g).enumerate() {
                close(*a, *b, &format!("{name}: bolt number {k}"));
            }
        }
    }
    for f in golden["flashes"].as_array().unwrap() {
        let g = row(f);
        close(flash_at(g[0], g[1]), g[2], &format!("flash at {} (seed {})", g[0], g[1]));
    }
}
