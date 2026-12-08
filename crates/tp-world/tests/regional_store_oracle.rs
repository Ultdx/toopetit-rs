//! A regional object's persistence by 64³ block (`saveRegional`, `loadRegional`, `MemoryStore`): golden
//! `tools/oracle/dump_regional_store.mjs` (`tests/data/regional/store-golden.json`). A construction built, saved, edited again in one
//! block and saved, given back whole and saved, a block emptied; `big-city`'s building 10 cut and painted in a wall: each save's records
//! (their keys, each record's bricks with the FNV-1a 64 of their runs), the blocks left dirty, the keys in the store; read back into a
//! fresh volume, the records read and its counts, cells probed as `get` reads them.

use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tp_math::IVec3;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::{EmptyGenerator, RegionalVolume, VoxelGenerator};
use tp_world::{ChunkRecord, ChunkStore, MemoryStore, load_regional_volume, save_regional_volume};

fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in bytes {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

/// A memory store whose puts are logged, in order (the dump's `LoggedStore`).
#[derive(Default)]
struct Logged {
    store: MemoryStore,
    log: Vec<Value>,
}

impl ChunkStore for Logged {
    fn chunk_keys(&self, scene: &str) -> Vec<String> {
        self.store.chunk_keys(scene)
    }
    fn get_chunk(&self, scene: &str, key: &str) -> Option<&ChunkRecord> {
        self.store.get_chunk(scene, key)
    }
    fn put_chunk(&mut self, scene: &str, key: &str, record: Option<ChunkRecord>) {
        let bricks = record.as_ref().map(|r| r.iter().map(|(k, runs)| json!([k.0, fnv(runs), runs.len()])).collect::<Vec<_>>());
        self.log.push(json!([key, bricks]));
        self.store.put_chunk(scene, key, record);
    }
    fn clear(&mut self, scene: &str) {
        self.store.clear(scene);
    }
}

fn ints(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect()
}

/// The dump's `write`: cells set, then boxes set to air, in z, y, x order.
fn write(v: &mut RegionalVolume, s: &Value) {
    for b in s["cells"].as_array().into_iter().flatten() {
        let b = ints(b);
        for z in b[2]..b[5] {
            for y in b[1]..b[4] {
                for x in b[0]..b[3] {
                    v.set(x, y, z, b[6] as u8);
                }
            }
        }
    }
    for b in s["removes"].as_array().into_iter().flatten() {
        let b = ints(b);
        for z in b[2]..b[5] {
            for y in b[1]..b[4] {
                for x in b[0]..b[3] {
                    v.set(x, y, z, 0);
                }
            }
        }
    }
}

/// The puts sorted by key (the oracle writes a volume's dirty blocks in their order of edit, the port by key: the same records).
fn sorted(mut puts: Vec<Value>) -> Vec<Value> {
    puts.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
    puts
}

fn check(name: &str, c: &Value, g: Arc<dyn VoxelGenerator + Send + Sync>, wrong: &mut Vec<String>) {
    let scene = "scene";
    let id = c["id"].as_str().unwrap();
    let dims = IVec3::from_slice(&ints(&c["dims"]));
    let mut store = Logged::default();
    let mut v = RegionalVolume::new(dims, g.clone(), std::iter::empty());
    let saves = c["saves"].as_array().unwrap();
    let mut at = 0;
    for (i, step) in c["steps"].as_array().unwrap().iter().enumerate() {
        write(&mut v, step);
        let mut save = |v: &mut RegionalVolume, store: &mut Logged, at: usize, what: &str| {
            store.log.clear();
            save_regional_volume(store, scene, id, &mut v.regional, &v.volume);
            let want = &saves[at];
            let keys: Vec<String> = {
                let mut k = store.chunk_keys(scene);
                k.sort();
                k
            };
            if sorted(store.log.clone()) != sorted(want["puts"].as_array().unwrap().clone()) {
                wrong.push(format!("{name} save {at} ({what}): {} records put, the oracle's {}", store.log.len(), want["puts"].as_array().unwrap().len()));
            }
            if v.regional.dirty_blocks.len() as u64 != want["dirty"].as_u64().unwrap() {
                wrong.push(format!("{name} save {at}: {} blocks dirty", v.regional.dirty_blocks.len()));
            }
            if json!(keys) != want["keys"] {
                wrong.push(format!("{name} save {at}: {} keys stored, the oracle's {}", keys.len(), want["keys"].as_array().unwrap().len()));
            }
        };
        save(&mut v, &mut store, at, "after a step");
        at += 1;
        if name == "structure" && i == 1 {
            v.evict(|_| false);
            save(&mut v, &mut store, at, "after an eviction");
            at += 1;
        }
    }
    assert_eq!(at, saves.len(), "{name}: saves");
    let mut back = RegionalVolume::new(dims, g, std::iter::empty());
    let (n, _) = load_regional_volume(&store, scene, id, &mut back.regional, &mut back.volume);
    let l = &c["loaded"];
    let got = json!({ "loaded": n, "edited": back.regional.edited.len(), "stored": back.regional.stored.len(), "known": back.regional.known.len() });
    if &got != l {
        wrong.push(format!("{name}: read back {got}, the oracle's {l}"));
    }
    for p in c["probes"].as_array().unwrap() {
        let p = ints(p);
        let m = back.get(p[0], p[1], p[2]);
        if m as i32 != p[3] {
            wrong.push(format!("{name}: cell {:?} {m}, the oracle's {}", &p[..3], p[3]));
        }
    }
}

#[test]
fn regional_objects_saved_and_read_back_by_block_as_the_oracles() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/store-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut wrong = Vec::new();
    let mut checked = 0;
    for c in golden["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let g: Arc<dyn VoxelGenerator + Send + Sync> = match c["kind"].as_str().unwrap() {
            "structure" => Arc::new(EmptyGenerator),
            _ => {
                let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
                if !scenes.is_dir() {
                    eprintln!("the oracle's scenes not found: {name} skipped");
                    continue;
                }
                let loaded = load_scene(c["scene"].as_str().unwrap(), &FsAssetSource::new(scenes)).unwrap();
                let spec = loaded.description.objects.iter().find(|o| o.id == c["id"].as_str().unwrap()).unwrap();
                let (g, _, _) = object_generator(&loaded.description, &loaded.palette, spec).unwrap();
                Arc::new(g)
            }
        };
        check(name, c, g, &mut wrong);
        checked += 1;
    }
    assert!(checked >= 1);
    assert!(wrong.is_empty(), "{} problems:\n{}", wrong.len(), wrong.join("\n"));
}
