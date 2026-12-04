//! Resting objects fall when their ground is gone, as the oracle's (`checkSupports`, `supported`): golden
//! `tools/oracle/dump_supports.mjs` (`tests/data/supports/`): crate A placed on a stone relief, crate B on crate A, boxes of terrain
//! cells removed under crate A one by one; after each, the crates' modes and how many cells of their footprints hold.

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::supports::{RestsOn, SupportRegion};
use tp_world::{Mode, VoxelWorld};

#[test]
fn resting_objects_fall_as_in_the_oracle() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/supports");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("supports-golden.json")).unwrap()).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("supports", &FsAssetSource::new(&dir)).unwrap());
    let a = w.objects.iter().find(|(_, o)| o.name == "crate-a").map(|(k, _)| k).unwrap();
    let b = w.objects.iter().find(|(_, o)| o.name == "crate-b").map(|(k, _)| k).unwrap();
    let v = |x: &Value| DVec3::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap());
    for (id, g) in [(a, &golden["a"]), (b, &golden["b"])] {
        let p = w.objects[id].position;
        assert!((p - v(&g["position"])).length() < 1e-9, "{}: at {p:?}, the oracle's {:?}", w.objects[id].name, v(&g["position"]));
    }
    assert_eq!(w.objects[a].rests_on, Some(RestsOn::Terrain));
    assert_eq!(w.objects[b].rests_on, Some(RestsOn::Object(a)));
    w.terrain.preload_around(w.objects[a].position, 0, 256);
    let o = w.terrain.origin;
    for (k, step) in golden["steps"].as_array().unwrap().iter().enumerate() {
        let bx: Vec<i32> = step["box"].as_array().unwrap().iter().map(|n| n.as_i64().unwrap() as i32).collect();
        let mut removed = 0;
        for x in bx[0]..bx[3] {
            for z in bx[2]..bx[5] {
                let key = (x.div_euclid(64), z.div_euclid(64));
                let col = w.terrain.columns.get_mut(&key).expect("its column loaded");
                let vol = std::sync::Arc::make_mut(&mut col.volume);
                for y in bx[1]..bx[4] {
                    let ly = y - col.y_min_cm;
                    if ly < 0 || ly >= vol.dims.y {
                        continue;
                    }
                    let (lx, lz) = (x - key.0 * 64, z - key.1 * 64);
                    if vol.get(lx, ly, lz) != 0 {
                        vol.set(lx, ly, lz, 0);
                        removed += 1;
                    }
                }
                w.terrain.mark_written(key);
            }
        }
        assert_eq!(removed, step["removed"].as_u64().unwrap(), "box {k}: cells removed");
        let lo = o + DVec3::new(bx[0] as f64, bx[1] as f64, bx[2] as f64) * 0.01;
        let hi = o + DVec3::new(bx[3] as f64, bx[4] as f64, bx[5] as f64) * 0.01;
        w.check_supports(vec![SupportRegion { support: RestsOn::Terrain, lo, hi }]);
        for (id, g) in [(a, &step["a"]), (b, &step["b"])] {
            let obj = &w.objects[id];
            let mode = if obj.mode == Mode::Static { "STATIC" } else { "RIGID" };
            let count = obj.footprint.as_ref().map(|f| f.count as u64);
            let cells = obj.footprint.as_ref().map(|f| f.cells.len() as u64);
            assert_eq!(mode, g["mode"].as_str().unwrap(), "box {k}: {}'s mode", obj.name);
            assert_eq!(count, g["count"].as_u64(), "box {k}: {}'s footprint held", obj.name);
            assert_eq!(cells, g["cells"].as_u64(), "box {k}: {}'s footprint cells", obj.name);
        }
    }
}

/// Through the world's own path: a dig under crate A (the cells under its whole footprint) then a step: both crates fall (the
/// edit's region queued, `checkSupports` in the step).
#[test]
fn a_dig_under_a_resting_object_drops_it_in_the_step() {
    use tp_world::{Command, FIXED_DT, ModifyOp, ModifyShape, UndoMode};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/supports");
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("supports", &FsAssetSource::new(&dir)).unwrap());
    let a = w.objects.iter().find(|(_, o)| o.name == "crate-a").map(|(k, _)| k).unwrap();
    let b = w.objects.iter().find(|(_, o)| o.name == "crate-b").map(|(k, _)| k).unwrap();
    w.terrain.preload_around(w.objects[a].position, 0, 256);
    let (lo, hi) = w.objects[a].world_aabb();
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: [lo.x - 0.02, lo.y - 0.3, lo.z - 0.02], max: [hi.x + 0.02, lo.y + 0.005, hi.z + 0.02] },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::None,
        targets: None,
    });
    assert_eq!(w.objects[a].mode, Mode::Static, "nothing falls before the step");
    w.step(FIXED_DT);
    assert_eq!(w.objects[a].mode, Mode::Rigid, "crate A fell");
    assert_eq!(w.objects[b].mode, Mode::Rigid, "crate B, on it, fell with it");
}
