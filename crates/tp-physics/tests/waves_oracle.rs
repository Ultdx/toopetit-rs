//! The sea's waves (`waves.rs`) against the oracle's (`waves.ts`): heights at points, times, distances to the shore and winds, and
//! the phases the GPU reads (`tools/oracle/dump_waves.mjs`).

use serde_json::Value;
use tp_physics::{sea_wave, wave_phases};

#[test]
fn sea_waves_match_the_oracle() {
    let golden: Value = serde_json::from_str(include_str!("data/waves.json")).unwrap();
    for row in golden["heights"].as_array().unwrap() {
        let r = row.as_array().unwrap();
        let (x, z, t) = (r[0].as_f64().unwrap(), r[1].as_f64().unwrap(), r[2].as_f64().unwrap());
        let shore = r[3].as_f64().unwrap_or(f64::INFINITY);
        let wind = r[4].as_array().map(|w| [w[0].as_f64().unwrap(), w[1].as_f64().unwrap(), w[2].as_f64().unwrap()]);
        let want = r[5].as_f64().unwrap();
        let got = sea_wave(x, z, t, shore, wind);
        assert!((got - want).abs() <= 1e-9 * (1.0 + want.abs()), "({x}, {z}) at {t}, shore {shore}: {got} against the oracle's {want}");
    }
    for row in golden["phases"].as_array().unwrap() {
        let r = row.as_array().unwrap();
        let t = r[0].as_f64().unwrap();
        let mine = wave_phases(t);
        for (k, v) in r[1].as_array().unwrap().iter().enumerate() {
            assert_eq!(mine[k], v.as_f64().unwrap() as f32, "phase {k} at {t}");
        }
    }
}
