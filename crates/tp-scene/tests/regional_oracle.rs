//! A regional object's bricks and render-tree nodes sampled from its document as the oracle's generation workers sample them
//! (`sampleNode` with its thin cells, `regionalBrick`): golden `tools/oracle/dump_regional.mjs` (`tests/data/regional/`), the three
//! keeps of `test-castle` (masonry, 2 644 stones, a tiling) and six objects of `big-city` (blocky documents at scales 1 to 8, with and
//! without masonry), from each root down through its mixed nodes.

use std::path::Path;

use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::{BrickKey, NODE_CELLS, NODE_NONE, RegionalBrick, regional_brick, sample_node};

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

#[test]
fn regional_nodes_and_bricks_as_the_oracle_samples_them() {
    let scenes = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/regional-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let reach = golden["reach"].as_f64().unwrap();
    let (mut checked, mut wrong) = (0usize, Vec::new());
    for s in golden["scenes"].as_array().unwrap() {
        let id = s["id"].as_str().unwrap();
        let loaded = load_scene(id, &FsAssetSource::new(scenes)).unwrap();
        let d = &loaded.description;
        for o in s["objects"].as_array().unwrap() {
            let oid = o["id"].as_str().unwrap();
            let spec = d.objects.iter().find(|x| x.id == oid).unwrap();
            let (g, _, dims) = object_generator(d, &loaded.palette, spec).unwrap();
            let want = [0, 1, 2].map(|a| o["dims"][a].as_i64().unwrap() as i32);
            assert_eq!(dims, want, "{id}/{oid}: dims");
            let dims = tp_math::IVec3::from_array(dims);
            let t = std::time::Instant::now();
            for n in o["nodes"].as_array().unwrap() {
                let k = n[0].as_u64().unwrap() as u8;
                let key = BrickKey(n[1].as_u64().unwrap() as u32);
                let (kind, mixed, cells) = if k == 0 {
                    match regional_brick(&g, dims, key, false) {
                        RegionalBrick::Empty => (NODE_NONE, false, None),
                        RegionalBrick::Uniform(m) => (m as i16, false, None),
                        RegionalBrick::Cells(c) => (NODE_CELLS, false, Some(c)),
                    }
                } else {
                    let r = sample_node(&g, dims, k, key, reach);
                    (r.kind, r.mixed, r.cells)
                };
                let solid = cells.as_ref().map_or(0, |c| c.iter().filter(|&&m| m != 0).count());
                let hash = cells.as_ref().map_or(String::new(), |c| fnv(&c[..]));
                let ok = kind as i64 == n[2].as_i64().unwrap()
                    && mixed == (n[3].as_u64().unwrap() == 1)
                    && solid as u64 == n[4].as_u64().unwrap()
                    && hash == n[5].as_str().unwrap();
                checked += 1;
                if !ok {
                    wrong.push(format!(
                        "{id}/{oid} level {k} {:?}: kind {kind} mixed {mixed} {solid} cells, the oracle's kind {} mixed {} {} cells",
                        key.coords(),
                        n[2],
                        n[3],
                        n[4]
                    ));
                }
            }
            eprintln!("{id}/{oid}: {} nodes in {:.0} ms", o["nodes"].as_array().unwrap().len(), t.elapsed().as_secs_f64() * 1e3);
        }
    }
    assert!(wrong.is_empty(), "{} of {checked} nodes differ:\n{}", wrong.len(), wrong.join("\n"));
    assert!(checked > 1000);
}
