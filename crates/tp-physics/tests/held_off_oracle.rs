//! `velocity/v1`'s `contacts` (`held_off.rs`) against the oracle's `holdOff` (`held-off.ts`), a pure function: 300 groups of 1 to 6 bodies
//! (a chain of joints, hinges, walls, floors and ceilings in or short of their gap, each option set, a step's tall-wall test as a fixed
//! function of the point), their velocities after and the counts (`tools/oracle/dump_held_off.mjs`).

use glam::DVec3;
use serde_json::Value;
use tp_physics::{HeldBody, HoldOptions, HoldStats, hold_off};

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

#[test]
fn held_off_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/held-off.json")).unwrap();
    let mut worst = 0.0f64;
    for (g, case) in golden.as_array().unwrap().iter().enumerate() {
        let mut group: Vec<HeldBody> = case["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let up = b["up"].as_i64().unwrap();
                let contacts = match (b["contacts"].as_array(), b["depths"].as_array()) {
                    (Some(c), Some(d)) => (0..d.len())
                        .map(|k| {
                            let x = |i: usize| c[6 * k + i].as_f64().unwrap();
                            (DVec3::new(x(0), x(1), x(2)), DVec3::new(x(3), x(4), x(5)), d[k].as_f64().unwrap())
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                HeldBody {
                    mass: b["m"].as_f64().unwrap(),
                    com: v3(&b["c"]),
                    linvel: v3(&b["v"]),
                    angvel: v3(&b["w"]),
                    parent: (up >= 0).then_some(up as usize),
                    pivot: b["pivot"].as_array().map(|_| v3(&b["pivot"])),
                    hinge: b["hinge"].as_array().map(|_| v3(&b["hinge"])),
                    contacts,
                }
            })
            .collect();
        let o = &case["options"];
        let options = HoldOptions {
            keep: o["keep"].as_f64().unwrap(),
            floor_keep: o["floorKeep"].as_f64().unwrap(),
            out: o["out"].as_f64().unwrap(),
            turn: o["turn"].as_f64().unwrap(),
            step: o["step"].as_f64().unwrap(),
        };
        let mut stats = HoldStats::default();
        // (the oracle dump's tall-wall test)
        let tall = |x: f64, y: f64, z: f64, _fx: f64, _fz: f64| (x * 100.0 + z * 100.0 + y * 10.0).floor().rem_euclid(2.0) == 0.0;
        hold_off(&mut group, case["dt"].as_f64().unwrap(), options, Some(&mut stats), case["lowest"].as_f64().unwrap(), (options.step > 0.0).then_some(tall));
        for (k, (b, want)) in group.iter().zip(case["out"].as_array().unwrap()).enumerate() {
            for (got, w) in [(b.linvel, v3(&want["v"])), (b.angvel, v3(&want["w"]))] {
                let d = (got - w).abs().max_element();
                worst = worst.max(d);
                assert!(d <= 1e-12, "group {g} body {k}: {got:?} against the oracle's {w:?}");
            }
        }
        let s = &case["stats"];
        let counts = [stats.contacts, stats.bounded, stats.shared, stats.turned, stats.whole, stats.steps];
        let want: Vec<u64> = ["contacts", "bounded", "shared", "turned", "whole", "steps"].iter().map(|k| s[k].as_u64().unwrap()).collect();
        assert_eq!(counts.to_vec(), want, "group {g}: counts");
    }
    eprintln!("held off: the velocities within {worst:e} of the oracle's");
}
