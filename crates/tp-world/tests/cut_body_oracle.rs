//! A moving object cut, as the oracle splits it (`splitDisconnected`'s branch for a body), golden `tools/oracle/dump_cut_body.mjs`: the
//! pieces that leave it and what stays, cell for cell.

use std::path::Path;

use serde_json::Value;
use tp_math::IVec3;
use tp_voxel::{Palette, SparseVolume};
use tp_world::cut_body::loose_parts;
use tp_world::cut_resting::HEAVY_CELLS;

fn hash(cells: &mut [[i32; 4]]) -> String {
    cells.sort_unstable_by_key(|c| (c[2], c[1], c[0]));
    let mut h: u64 = 0xcbf29ce484222325;
    for b in cells.iter().flatten().flat_map(|v| v.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn boxes(v: &Value) -> Vec<([i32; 6], Option<&str>)> {
    v.as_array().unwrap().iter().map(|b| ([0, 1, 2, 3, 4, 5].map(|k| b[k].as_i64().unwrap() as i32), b[6].as_str())).collect()
}

fn each(b: [i32; 6], mut f: impl FnMut(IVec3)) {
    for y in b[1]..b[4] {
        for z in b[2]..b[5] {
            for x in b[0]..b[3] {
                f(IVec3::new(x, y, z));
            }
        }
    }
}

#[test]
fn a_cut_body_splits_as_the_oracles() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/cut-body.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let palette = Palette::new();
    let mut problems = Vec::new();
    for c in golden["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let d = [0, 1, 2].map(|k| c["dims"][k].as_i64().unwrap() as i32);
        let mut v = SparseVolume::new(IVec3::from_array(d));
        let mut soft = false;
        for (b, id) in boxes(&c["base"]) {
            let m = id.filter(|id| *id != "air").map_or(0, |id| palette.material_index(id).unwrap());
            soft |= id == Some("soil");
            each(b, |p| v.set(p.x, p.y, p.z, m));
        }
        let mut removed = Vec::new();
        for (b, _) in boxes(&c["cuts"]) {
            each(b, |p| {
                if v.get(p.x, p.y, p.z) != 0 {
                    v.set(p.x, p.y, p.z, 0);
                    removed.push(p);
                }
            });
        }
        assert_eq!(removed.len() as u64, c["cut"].as_u64().unwrap(), "{name}: the cells cut");
        let mut parts = loose_parts(&v, &removed, v.solid_count > HEAVY_CELLS && !soft);
        for cell in parts.iter().flatten() {
            v.set(cell[0], cell[1], cell[2], 0);
        }
        let mut got: Vec<(usize, String)> = parts.iter_mut().map(|p| (p.len(), hash(p))).collect();
        got.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let want: Vec<(usize, String)> =
            c["pieces"].as_array().unwrap().iter().map(|p| (p["count"].as_u64().unwrap() as usize, p["hash"].as_str().unwrap().to_string())).collect();
        if got != want {
            problems.push(format!("{name}: pieces {got:?} against {want:?}"));
        }
        let mut rest = Vec::new();
        v.each(|x, y, z, m| rest.push([x, y, z, i32::from(m)]));
        if rest.len() as u64 != c["left"].as_u64().unwrap() || hash(&mut rest) != c["leftHash"].as_str().unwrap() {
            problems.push(format!("{name}: {} cells stay against {}", rest.len(), c["left"]));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}
