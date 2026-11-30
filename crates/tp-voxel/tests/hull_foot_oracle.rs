//! A hull's footprint for the water's shaders (`hull_foot`) against the oracle's (`hull-foot.ts`): the same boat built from the same
//! rule as `tools/oracle/dump_hull_foot.mjs` (a brick of one matter all through uniform, the others detailed), its `low` and `spill`
//! at 60 cells a side, open and not, byte for byte.

use serde_json::Value;
use tp_voxel::{Brick, BrickKey, SparseVolume, hull_foot};

fn cell(dims: [i32; 3], x: i32, y: i32, z: i32) -> u8 {
    let [dx, dy, dz] = dims.map(|d| d as f64);
    let (xf, yf, zf) = (x as f64, y as f64, z as f64);
    let (wall, floor) = (3.0, 4.0);
    let in_x = xf >= 8.0 && xf < dx - 8.0;
    let in_z = zf >= 10.0 && zf < dz - 10.0;
    if (16..48).contains(&x) && (32..48).contains(&y) && (32..64).contains(&z) {
        return 5;
    }
    if in_x && in_z && yf >= 20.0 && yf < 20.0 + floor {
        return 1;
    }
    let gunwale = (dy * 0.7).floor();
    if in_x && in_z && yf >= 20.0 && yf < gunwale && (xf < 8.0 + wall || xf >= dx - 8.0 - wall || zf < 10.0 + wall || zf >= dz - 10.0 - wall) {
        return 2;
    }
    if xf >= dx / 2.0 - 2.0 && xf < dx / 2.0 + 2.0 && zf >= dz / 3.0 && zf < (2.0 * dz) / 3.0 && yf < 20.0 {
        return 3;
    }
    if zf >= dz - 10.0 && zf < dz - 4.0 && xf >= dx / 2.0 - 12.0 && xf < dx / 2.0 + 12.0 && (6.0..9.0).contains(&yf) {
        return 3;
    }
    if in_x && zf >= 10.0 && zf < 10.0 + 64.0 && yf >= 32.0 && yf < gunwale {
        return 4;
    }
    0
}

fn build(dims: [i32; 3]) -> (SparseVolume, usize, usize) {
    let mut v = SparseVolume::new(glam::IVec3::from_array(dims));
    let nb = dims.map(|d| (d + 15) / 16);
    let (mut uniform, mut detailed) = (0, 0);
    for bz in 0..nb[2] {
        for by in 0..nb[1] {
            for bx in 0..nb[0] {
                let mut b = Brick::new_zeroed();
                let (mut n, mut first, mut same) = (0u32, None, true);
                for z in 0..16 {
                    for y in 0..16 {
                        for x in 0..16 {
                            let (gx, gy, gz) = (bx * 16 + x, by * 16 + y, bz * 16 + z);
                            let m = if gx < dims[0] && gy < dims[1] && gz < dims[2] { cell(dims, gx, gy, gz) } else { 0 };
                            b.cells[(x + 16 * y + 256 * z) as usize] = m;
                            if m != 0 {
                                n += 1;
                            }
                            match first {
                                None => first = Some(m),
                                Some(f) if f != m => same = false,
                                _ => {}
                            }
                        }
                    }
                }
                if n == 0 {
                    continue;
                }
                let k = BrickKey::new(bx as u32, by as u32, bz as u32);
                if same {
                    v.set_uniform(k, first.unwrap());
                    uniform += 1;
                } else {
                    v.insert_brick(k, b, n);
                    detailed += 1;
                }
            }
        }
    }
    (v, uniform, detailed)
}

#[test]
fn hull_feet_match_the_oracle() {
    let golden: Value = serde_json::from_str(include_str!("data/hull-foot.json")).unwrap();
    for case in golden.as_array().unwrap() {
        let dims: Vec<i32> = case["dims"].as_array().unwrap().iter().map(|d| d.as_i64().unwrap() as i32).collect();
        let dims = [dims[0], dims[1], dims[2]];
        let open = case["open"].as_bool().unwrap();
        let (v, uniform, detailed) = build(dims);
        assert_eq!((uniform, detailed), (case["uniform"].as_u64().unwrap() as usize, case["bricks"].as_u64().unwrap() as usize), "{dims:?}: bricks");
        let (low, spill) = hull_foot(&v, 60, open);
        let bytes = |k: &str| -> Vec<u8> { case[k].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect() };
        let (gl, gs) = (bytes("low"), bytes("spill"));
        let low_diff = low.iter().zip(&gl).filter(|(a, b)| a != b).count();
        let spill_diff = spill.iter().zip(&gs).filter(|(a, b)| a != b).count();
        assert_eq!((low_diff, spill_diff), (0, 0), "{dims:?} open {open}: cells differing (low, spill)");
        // (something dry over the cockpit's floor, and nothing dry over the plate and the fin under the waterline)
        if open && dims[0] >= 96 {
            assert!(spill.iter().any(|&b| b != 255 && b != 254), "{dims:?}: no cell reached by the water");
        }
    }
}
