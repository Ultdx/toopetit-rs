//! FBX models and their images read as the oracle reads them (`fbx.ts`, `jpeg.ts`, `png.ts`): the oracle's JPEG fixtures (copied in
//! `tests/data/models/jpeg/`) and PNG files of every colour type through the five filters (`models/png/`) decoded to its RGBA
//! (`jpeg.json`, `png.json`: sizes and an FNV-1a hash of every byte); FBX files written by its test generator (`tests/data/models/fbx/`:
//! the humanoid with a bind pose and a walk from another file in other conventions, the humanoid mirrored in metres with its walk's keys
//! held, textured boxes with an embedded JPEG, a card cut by a PNG mask, a texture shared by its file name) voxelised to the oracle's
//! model data field by field; and Erika (Mixamo, local only: `tests/data/local/`, git-ignored), skipped when absent. All written by
//! `tools/oracle/dump_fbx.mjs`.

use std::path::Path;

use serde_json::Value;
use tp_scene::models::{ModelData, SceneModelSpec, model_data, read_baked};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/models/jpeg");

fn fnv(b: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

#[test]
fn jpeg_fixtures_decode_to_the_oracles_rgba() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DATA}/models/jpeg.json")).unwrap()).unwrap();
    let mut n = 0;
    for (name, want) in golden["jpeg"].as_object().unwrap() {
        let bytes = std::fs::read(format!("{FIXTURES}/{name}")).unwrap();
        let im = tp_scene::models::jpeg::decode_jpeg(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((im.width as u64, im.height as u64), (want["width"].as_u64().unwrap(), want["height"].as_u64().unwrap()), "{name}: size");
        assert_eq!(fnv(&im.data), want["hash"].as_str().unwrap(), "{name}: RGBA");
        n += 1;
    }
    assert_eq!(n, 11);
}

#[test]
fn png_files_decode_to_the_oracles_rgba() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DATA}/models/png.json")).unwrap()).unwrap();
    let mut n = 0;
    for (name, want) in golden.as_object().unwrap() {
        let bytes = std::fs::read(format!("{DATA}/models/png/{name}")).unwrap();
        let im = tp_scene::models::png::decode_png(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((im.width as u64, im.height as u64), (want["width"].as_u64().unwrap(), want["height"].as_u64().unwrap()), "{name}: size");
        assert_eq!(fnv(&im.data), want["hash"].as_str().unwrap(), "{name}: RGBA");
        n += 1;
    }
    assert_eq!(n, 7);
}

fn same(got: &ModelData, want: &ModelData, id: &str) {
    assert_eq!((got.cell, got.scale, got.origin, got.dims), (want.cell, want.scale, want.origin, want.dims), "{id}: its box");
    assert_eq!(got.palette, want.palette, "{id}: palette");
    assert_eq!(got.colors, want.colors, "{id}: colours");
    assert_eq!(got.interior, want.interior, "{id}: interior");
    assert_eq!(got.parts.len(), want.parts.len(), "{id}: parts");
    for (a, b) in got.parts.iter().zip(&want.parts) {
        assert_eq!((&a.name, a.bone, a.parent, a.lo, a.dims, a.count), (&b.name, b.bone, b.parent, b.lo, b.dims, b.count), "{id}: part {}", b.name);
        let differ = a.bricks.iter().zip(&b.bricks).filter(|(x, y)| x != y).count();
        assert!(a.bricks.len() == b.bricks.len() && differ == 0, "{id}: part {}: {differ} of {} bricks differ", b.name, b.bricks.len());
    }
    match (&got.skeleton, &want.skeleton) {
        (Some(a), Some(b)) => {
            if a.bones != b.bones {
                assert_eq!(a.bones.len(), b.bones.len(), "{id}: bones");
                for (k, (x, y)) in a.bones.iter().zip(&b.bones).enumerate() {
                    if x == y {
                        continue;
                    }
                    let d = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max);
                    eprintln!(
                        "{id}: bone {k} {} / {}: parent {} / {}, t {:e} r {:e} s {:e} bind {:e}",
                        x.name, y.name, x.parent, y.parent, d(&x.t, &y.t), d(&x.r, &y.r), d(&x.s, &y.s), d(&x.inverse_bind, &y.inverse_bind)
                    );
                }
                panic!("{id}: bones differ");
            }
            assert_eq!(a.base, b.base, "{id}: base");
            assert_eq!(a.clips, b.clips, "{id}: clips");
        }
        (a, b) => assert_eq!(a.is_some(), b.is_some(), "{id}: skeleton"),
    }
}

fn spec(v: Value) -> SceneModelSpec {
    serde_json::from_value(v).unwrap()
}

#[test]
fn fbx_files_of_the_oracles_generator_are_its_model_data() {
    let dir = format!("{DATA}/models/fbx");
    let read = |p: &str| std::fs::read(format!("{dir}/{p}")).map_err(|e| tp_scene::SceneError::validation(format!("{p}: {e}")));
    let cases = [
        ("h", serde_json::json!({ "id": "h", "url": "h.fbx", "clips": [{ "name": "walk", "url": "walk.fbx", "inPlace": true }] })),
        ("m", serde_json::json!({ "id": "m", "url": "m.fbx", "clips": [{ "name": "walk", "url": "held.fbx" }] })),
        ("box", serde_json::json!({ "id": "box", "url": "box.fbx" })),
        ("card", serde_json::json!({ "id": "card", "url": "card.fbx" })),
        ("share", serde_json::json!({ "id": "share", "url": "share.fbx" })),
        ("rigid-bone", serde_json::json!({ "id": "rigid-bone", "url": "rigid-bone.fbx" })),
        ("rigid-only", serde_json::json!({ "id": "rigid-only", "url": "rigid-only.fbx" })),
        ("uv-vertex", serde_json::json!({ "id": "uv-vertex", "url": "uv-vertex.fbx" })),
        ("uv-vertex-direct", serde_json::json!({ "id": "uv-vertex-direct", "url": "uv-vertex-direct.fbx" })),
        ("col-index", serde_json::json!({ "id": "col-index", "url": "col-index.fbx" })),
        ("euler-orders", serde_json::json!({ "id": "euler-orders", "url": "euler-orders.fbx" })),
        ("pivots-geo", serde_json::json!({ "id": "pivots-geo", "url": "pivots-geo.fbx" })),
    ];
    let poses_golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/poses.json")).unwrap()).unwrap();
    for (id, s) in cases {
        let s = spec(s);
        let t = std::time::Instant::now();
        let got = model_data(&read(s.url.as_deref().unwrap()).unwrap(), &s, &mut |p| read(p)).unwrap_or_else(|e| panic!("{id}: {e}"));
        eprintln!("{id}: {} parts, {} cells, {:.0} ms", got.parts.len(), got.parts.iter().map(|p| p.count).sum::<u64>(), t.elapsed().as_secs_f64() * 1e3);
        let want = read_baked(&std::fs::read(format!("{dir}/{id}.vox.json.gz")).unwrap(), id).unwrap().model;
        same(&got, &want, id);
        if let Some(gp) = poses_golden.get(id) {
            let mut max_p = 0.0f64;
            let mut max_q = 0.0f64;
            for (cname, samples) in gp["clips"].as_object().unwrap() {
                for sample in samples.as_array().unwrap() {
                    let time = sample["t"].as_f64().unwrap();
                    let posed = tp_scene::models::pose::sample_pose(&got, Some(cname), time, [0.0; 3], 0.0).unwrap();
                    let gparts = sample["parts"].as_array().unwrap();
                    assert_eq!(posed.len(), gparts.len(), "{id}/{cname}@{time}: part count");
                    for ((pname, p, q), gpart) in posed.iter().zip(gparts) {
                        assert_eq!(pname.as_str(), gpart["part"].as_str().unwrap(), "{id}/{cname}@{time}: part name");
                        for a in 0..3 {
                            max_p = max_p.max((p[a] - gpart["p"][a].as_f64().unwrap()).abs());
                        }
                        for a in 0..4 {
                            max_q = max_q.max((q[a] - gpart["q"][a].as_f64().unwrap()).abs());
                        }
                    }
                }
            }
            eprintln!("  {id} poses max diff: p={max_p:e} m, q={max_q:e}");
            assert!(max_p <= 1e-5, "{id}: pose position diff {max_p:e} > 1e-5 m");
            assert!(max_q <= 1e-5, "{id}: pose rotation diff {max_q:e} > 1e-5");
        }
    }
}

#[test]
fn erika_from_mixamo_is_the_oracles_model_data() {
    let scenes = "C:/Development/Projects/test-voxel-engine/examples/demo-game-toopetitcraft/scenes";
    let golden = format!("{DATA}/local/erika.vox.json.gz");
    let spec_file = format!("{DATA}/local/erika-spec.json");
    if !Path::new(&golden).is_file() || !Path::new(&format!("{scenes}/models/local/erika-archer.fbx")).is_file() {
        eprintln!("Erika (Mixamo, local only) not found: skipped");
        return;
    }
    let s = spec(serde_json::from_str(&std::fs::read_to_string(spec_file).unwrap()).unwrap());
    let read = |p: &str| std::fs::read(format!("{scenes}/{p}")).map_err(|e| tp_scene::SceneError::validation(format!("{p}: {e}")));
    let t = std::time::Instant::now();
    let got = model_data(&read(s.url.as_deref().unwrap()).unwrap(), &s, &mut |p| read(p)).unwrap();
    eprintln!("erika: {} parts, {} cells, {:.0} ms", got.parts.len(), got.parts.iter().map(|p| p.count).sum::<u64>(), t.elapsed().as_secs_f64() * 1e3);
    let want = read_baked(&std::fs::read(golden).unwrap(), "erika").unwrap().model;
    same(&got, &want, "erika");
}
