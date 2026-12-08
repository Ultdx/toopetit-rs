//! Models baked off line as the oracle's `scripts/bake-model.mjs` bakes them: golden `tools/oracle/dump_bake.mjs` (`tests/data/bake/`):
//! the oracle's own script run on generated models (its `humanoid.glb`, the FBX files of its test generator, a mask), one case per flag:
//! defaults; clips from another file in place and from the model's own, anchors, colour groups by parts, an interior, clips compressed,
//! fewer colours and cells a part; an FBX at another scale and cell on other matters; a textured box with a mask of two groups. The port
//! bakes the same arguments; the two files compared as JSON values (numbers as doubles), the stats' `ms` (a time) left out.

use std::path::Path;

use serde_json::Value;
use tp_scene::SceneError;
use tp_scene::models::bake::{bake, parse_bake_args};

/// The differences between two JSON values (numbers compared as doubles: the oracle writes 18, the port 18.0), at most 20.
fn diff(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    if out.len() >= 20 {
        return;
    }
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if x.as_f64() != y.as_f64() {
                out.push(format!("{path}: {x} against {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => diff(&format!("{path}.{k}"), p, q, out),
                    (p, q) => out.push(format!("{path}.{k}: {} against {}", p.is_some(), q.is_some())),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                out.push(format!("{path}: {} items against {}", x.len(), y.len()));
            }
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                diff(&format!("{path}[{i}]"), p, q, out);
            }
        }
        _ => {
            if a != b {
                let s = |v: &Value| v.to_string().chars().take(80).collect::<String>();
                out.push(format!("{path}: {} against {}", s(a), s(b)));
            }
        }
    }
}

fn without_ms(mut v: Value) -> Value {
    if let Some(st) = v.pointer_mut("/model/stats").and_then(Value::as_object_mut) {
        st.remove("ms");
    }
    v
}

#[test]
fn models_bake_as_the_oracles() {
    let humanoid = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/models/humanoid.glb"));
    if !humanoid.is_file() {
        eprintln!("the oracle's humanoid.glb not found: skipped");
        return;
    }
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(data.join("bake/cases.json")).unwrap()).unwrap();
    let mut problems = Vec::new();
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut args = vec![case["model"].as_str().unwrap().to_string()];
        args.extend(case["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap().to_string()));
        let a = parse_bake_args(&args, &tp_voxel::Palette::new()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut read = |f: &str| -> Result<Vec<u8>, SceneError> {
            let p = match f {
                "humanoid.glb" => humanoid.to_path_buf(),
                "mask.png" => data.join("bake/mask.png"),
                _ => data.join("models/fbx").join(f),
            };
            std::fs::read(&p).map_err(|e| SceneError::validation(format!("{}: {e}", p.display())))
        };
        let baked = bake(&a, &mut read, &|| 0.0).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = tp_scene::models::read_baked(&std::fs::read(data.join(format!("bake/{name}.vox.json.gz"))).unwrap(), name).unwrap();
        // (the oracle's file read as JSON: its gzip undone the way the port reads a baked file)
        let text = {
            use std::io::Read;
            let mut s = Vec::new();
            flate2::read::GzDecoder::new(&std::fs::read(data.join(format!("bake/{name}.vox.json.gz"))).unwrap()[..])
                .read_to_end(&mut s)
                .unwrap();
            s
        };
        let want_json: Value = serde_json::from_slice(&text).unwrap();
        let mut out = Vec::new();
        diff(name, &without_ms(baked.json.clone()), &without_ms(want_json), &mut out);
        problems.extend(out);
        // (and the port's file reads back as the same model)
        let back = tp_scene::models::read_baked(&baked.bytes, name).unwrap();
        if back.model != want.model {
            problems.push(format!("{name}: the port's file read back is not the oracle's model"));
        }
    }
    assert!(problems.is_empty(), "{:#?}", problems);
}
