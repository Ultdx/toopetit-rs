//! A blast's loose grains launched as the oracle's (`granular.ts:throwGrain`, `tools/oracle/dump_loose_throw.mjs`): 300 grains of
//! random cells, blasts, forces, free sides and noises; their position and velocity to the bit.

use glam::DVec3;
use serde_json::Value;
use tp_physics::granular::Granular;
use tp_voxel::Palette;

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

#[test]
fn loose_grains_leave_as_the_oracles() {
    let golden: Value = serde_json::from_str(include_str!("data/loose-throw.json")).unwrap();
    let mut g = Granular::new(&Palette::new());
    for (k, c) in golden["cases"].as_array().unwrap().iter().enumerate() {
        let n = c["n"].as_u64().unwrap() as usize;
        let off = v3(&c["off"]);
        // (the parent's `toWorld` of the cells' mean, as the oracle's: (s / n) 0.01, then its offset)
        let p = DVec3::new(
            (c["sx"].as_f64().unwrap() / n as f64) * 0.01 + off.x,
            (c["sy"].as_f64().unwrap() / n as f64) * 0.01 + off.y,
            (c["sz"].as_f64().unwrap() / n as f64) * 0.01 + off.z,
        );
        let free = (!c["free"].is_null()).then(|| v3(&c["free"]));
        let noise = [c["noise"][0].as_f64().unwrap(), c["noise"][1].as_f64().unwrap(), c["noise"][2].as_f64().unwrap()];
        g.grains.clear();
        g.throw_grain(
            p,
            DVec3::ZERO,
            vec![7; n],
            Some(v3(&c["center"])),
            c["force"].as_f64().unwrap(),
            free,
            noise,
            c["seed"].as_u64().unwrap() as u32,
            0,
            0,
        );
        let grain = &g.grains[0];
        assert_eq!(grain.count as usize, n);
        assert_eq!(grain.p0.to_array(), v3(&c["p"]).to_array(), "position of grain {k}");
        assert_eq!(grain.v0.to_array(), v3(&c["v"]).to_array(), "velocity of grain {k}");
    }
}
