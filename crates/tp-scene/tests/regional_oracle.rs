//! A regional object's bricks and render-tree nodes sampled from its document as the oracle's generation workers sample them
//! (`sampleNode` with its thin cells, `regionalBrick`): golden `tools/oracle/dump_regional.mjs` (`tests/data/regional/`), the three
//! keeps of `test-castle` (masonry, 2 644 stones, a tiling) and six objects of `big-city` (blocky documents at scales 1 to 8, with and
//! without masonry), from each root down through its mixed nodes; and two of them as a `RegionalVolume` put through ensure, set,
//! replaceBrick, evict, get, peek and mayHold.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tp_math::IVec3;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::{BRICK_CELLS, BrickKey, NODE_CELLS, NODE_NONE, RegionalBrick, RegionalVolume, regional_brick, sample_node};

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

#[test]
fn regional_nodes_and_bricks_as_the_oracle_samples_them() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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
            let g = Arc::new(g);
            let want = [0, 1, 2].map(|a| o["dims"][a].as_i64().unwrap() as i32);
            assert_eq!(dims, want, "{id}/{oid}: dims");
            let dims = tp_math::IVec3::from_array(dims);
            let t = std::time::Instant::now();
            for n in o["nodes"].as_array().unwrap() {
                let k = n[0].as_u64().unwrap() as u8;
                let key = BrickKey(n[1].as_u64().unwrap() as u32);
                let (kind, mixed, cells) = if k == 0 {
                    match regional_brick(g.as_ref(), dims, key, false) {
                        RegionalBrick::Empty => (NODE_NONE, false, None),
                        RegionalBrick::Uniform(m) => (m as i16, false, None),
                        RegionalBrick::Cells(c) => (NODE_CELLS, false, Some(c)),
                    }
                } else {
                    let r = sample_node(g.as_ref(), dims, k, key, reach);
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
            if let Some(ops) = o.get("ops") {
                let keys: Vec<BrickKey> = o["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|n| n[0].as_u64() == Some(0))
                    .map(|n| BrickKey(n[1].as_u64().unwrap() as u32))
                    .collect();
                for (op, want) in operations(g.clone(), dims, &keys).iter().zip(ops.as_array().unwrap()) {
                    checked += 1;
                    if op != want {
                        wrong.push(format!("{id}/{oid}: after {}: {op}\n    the oracle's: {want}", want["op"]));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} of {checked} nodes differ:\n{}", wrong.len(), wrong.join("\n"));
    assert!(checked > 1000);
}

/// `dump_regional.mjs:operations`: a regional volume put through ensure, set, replaceBrick, evict, get after an eviction, peek and
/// mayHold on bricks `keys`, its state after each.
fn operations(g: Arc<tp_scene::BuiltGenerator>, dims: IVec3, keys: &[BrickKey]) -> Vec<Value> {
    let mut v = RegionalVolume::new(dims, g, []);
    let at = |key: BrickKey, x: i32, y: i32, z: i32| {
        let [bx, by, bz] = key.coords();
        (bx as i32 * 16 + x, by as i32 * 16 + y, bz as i32 * 16 + z)
    };
    let state = |v: &RegionalVolume, op: &str, extra: Value| {
        let mut edited: Vec<u32> = v.regional.edited.iter().map(|k| k.0).collect();
        let mut stored: Vec<u32> = v.regional.stored.keys().map(|k| k.0).collect();
        let mut blocks: Vec<u32> = v.regional.dirty_blocks.iter().map(|k| k.0).collect();
        edited.sort_unstable();
        stored.sort_unstable();
        blocks.sort_unstable();
        let mut s = serde_json::json!({
            "op": op, "count": v.volume.solid_count, "bricks": v.volume.bricks.len(), "uniform": v.volume.uniform.len(),
            "known": v.regional.known.len(), "edited": edited, "stored": stored, "dirtyBlocks": blocks, "revision": v.volume.revision,
        });
        if let Value::Object(m) = extra {
            s.as_object_mut().unwrap().extend(m);
        }
        s
    };
    let mut out = vec![state(&v, "new", Value::Null)];
    for &key in &keys[..8] {
        v.ensure(key);
    }
    out.push(state(&v, "ensure", Value::Null));
    let mut read = Vec::new();
    for &key in &keys[..4] {
        let (a, b, c) = at(key, 1, 2, 3);
        read.push(v.get(a, b, c));
        let (a, b, c) = at(key, 5, 5, 5);
        read.push(v.get(a, b, c));
        let (a, b, c) = at(key, 1, 2, 3);
        v.set(a, b, c, 0);
        let (a, b, c) = at(key, 5, 5, 5);
        v.set(a, b, c, 1);
        let (a, b, c) = at(key, 6, 5, 5);
        let m = v.get(a, b, c);
        v.set(a, b, c, m);
    }
    out.push(state(&v, "set", serde_json::json!({ "read": read })));
    let (a, b, c) = at(keys[10], 7, 7, 7);
    v.set(a, b, c, 2);
    out.push(state(&v, "set unknown", Value::Null));
    let mut half = Box::new([0u8; BRICK_CELLS]);
    half[..2048].fill(2);
    v.replace_brick_uniform(keys[12], 3);
    v.replace_brick_cells(keys[1], half, None);
    v.replace_brick_uniform(keys[13], 0);
    out.push(state(&v, "replaceBrick", Value::Null));
    let (k2, k3) = (keys[2], keys[3]);
    let evicted = v.evict(|key| key == k2 || key == k3);
    out.push(state(&v, "evict", serde_json::json!({ "evicted": evicted })));
    let mut again = Vec::new();
    for (key, x, y, z) in [(keys[0], 1, 2, 3), (keys[0], 5, 5, 5), (keys[1], 0, 0, 0), (keys[1], 15, 15, 15)] {
        let (a, b, c) = at(key, x, y, z);
        again.push(v.get(a, b, c));
    }
    out.push(state(&v, "get", serde_json::json!({ "again": again })));
    let mut peeked = Vec::new();
    for &key in &keys[14..30] {
        let (a, b, c) = at(key, 8, 8, 8);
        peeked.push(v.peek(a, b, c));
        let (a, b, c) = at(key, 0, 15, 3);
        peeked.push(v.peek(a, b, c));
    }
    out.push(state(&v, "peek", serde_json::json!({ "peeked": peeked })));
    let may: Vec<u8> = keys[20..40].iter().map(|&k| v.may_hold(k) as u8).collect();
    out.push(state(&v, "mayHold", serde_json::json!({ "may": may })));
    let runs: Vec<Value> = v.edited_bricks(None).into_iter().map(|(k, r)| serde_json::json!([k.0, fnv(&r)])).collect();
    out.push(state(&v, "editedBricks", serde_json::json!({ "runs": runs })));
    out
}
