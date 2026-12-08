//! The bounded island search a regional object's cut runs (`volume.ts:detachedIslands` with its `limit`): golden
//! `tools/oracle/dump_regional_islands.mjs` (`tests/data/regional/islands-golden.json`). Volumes built by the same recipes (uniform
//! bricks, cells, removed boxes and shells), a construction without design cut in two, and `big-city`'s building 10 as a regional volume
//! (its bricks generated as the search reads them): the same seeds, closed islands (length, FNV-1a 64 of their entries in order, first
//! entry), searches left open, limit reached and bricks known after.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tp_math::IVec3;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::{
    BrickKey, IslandReader, RegionalReader, RegionalVolume, SparseVolume, VoxelGenerator, detached_islands_limited,
};

fn fnv(nums: impl IntoIterator<Item = i64>) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in nums {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn ints(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect()
}

/// What a recipe writes and reads: a plain volume, or a regional one (its bricks generated as read).
trait Target: IslandReader {
    fn replace_uniform(&mut self, key: BrickKey, m: u8);
    fn set(&mut self, x: i32, y: i32, z: i32, m: u8);
}

impl Target for SparseVolume {
    fn replace_uniform(&mut self, key: BrickKey, m: u8) {
        self.replace_brick_uniform(key, m);
    }
    fn set(&mut self, x: i32, y: i32, z: i32, m: u8) {
        SparseVolume::set(self, x, y, z, m);
    }
}

impl Target for RegionalReader<'_> {
    fn replace_uniform(&mut self, key: BrickKey, m: u8) {
        self.regional.replace_brick_uniform(self.volume, key, m);
    }
    fn set(&mut self, x: i32, y: i32, z: i32, m: u8) {
        self.regional.set(self.volume, x, y, z, m);
    }
}

/// The dump's `build`: uniform bricks, cells, then the removed boxes' cells holding matter (the seeds, in z, y, x order).
fn build(v: &mut impl Target, c: &Value) -> Vec<IVec3> {
    for u in c["uniform"].as_array().into_iter().flatten() {
        let u = ints(u);
        for z in u[2]..u[5] {
            for y in u[1]..u[4] {
                for x in u[0]..u[3] {
                    v.replace_uniform(BrickKey::new(x as u32, y as u32, z as u32), u[6] as u8);
                }
            }
        }
    }
    for b in c["cells"].as_array().into_iter().flatten() {
        let b = ints(b);
        for z in b[2]..b[5] {
            for y in b[1]..b[4] {
                for x in b[0]..b[3] {
                    v.set(x, y, z, b[6] as u8);
                }
            }
        }
    }
    let mut seeds = Vec::new();
    for r in c["removes"].as_array().into_iter().flatten() {
        let b = ints(&r["box"]);
        let inner = r.get("inner").filter(|i| !i.is_null()).map(ints);
        for z in b[2]..b[5] {
            for y in b[1]..b[4] {
                for x in b[0]..b[3] {
                    if let Some(i) = &inner {
                        if x >= i[0] && y >= i[1] && z >= i[2] && x < i[3] && y < i[4] && z < i[5] {
                            continue;
                        }
                    }
                    if v.get(x, y, z) == 0 {
                        continue;
                    }
                    v.set(x, y, z, 0);
                    seeds.push(IVec3::new(x, y, z));
                }
            }
        }
    }
    seeds
}

/// The search on `v` from `seeds` as the case asks, compared: its problems.
fn check(name: &str, v: &mut impl Target, seeds: &[IVec3], c: &Value) -> Vec<String> {
    let mut wrong = Vec::new();
    if seeds.len() as u64 != c["seeds"].as_u64().unwrap()
        || fnv(seeds.iter().flat_map(|s| [s.x as i64, s.y as i64, s.z as i64])) != c["seedsHash"].as_str().unwrap()
    {
        wrong.push(format!("{name}: {} seeds, the oracle's {}", seeds.len(), c["seeds"]));
        return wrong;
    }
    let limit = c["limit"].as_u64().map_or(usize::MAX, |l| l as usize);
    let finish_all = c["finishAll"].as_bool().unwrap_or(false);
    let t = std::time::Instant::now();
    let r = detached_islands_limited(v, seeds, finish_all, limit);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{name}: {} seeds, {} closed, {} open, limited {} ({ms:.1} ms)", seeds.len(), r.closed.len(), r.open_count, r.limited);
    if r.open_count as u64 != c["openCount"].as_u64().unwrap() || r.limited != c["limited"].as_bool().unwrap() {
        wrong.push(format!(
            "{name}: open {} limited {}, the oracle's open {} limited {}",
            r.open_count, r.limited, c["openCount"], c["limited"]
        ));
    }
    let want = c["closed"].as_array().unwrap();
    if want.len() != r.closed.len() {
        wrong.push(format!("{name}: {} closed islands, the oracle's {}", r.closed.len(), want.len()));
        return wrong;
    }
    for (k, (part, w)) in r.closed.iter().zip(want).enumerate() {
        let hash = fnv(part.iter().flat_map(|e| e.map(|x| x as i64)));
        let first = part.first().map(|e| e.to_vec()).unwrap_or_default();
        if part.len() as u64 != w[0].as_u64().unwrap() || hash != w[1].as_str().unwrap() || first != ints(&w[2]) {
            wrong.push(format!(
                "{name} island {k}: {} cells first {first:?}, the oracle's {} cells first {}",
                part.len(),
                w[0],
                w[2]
            ));
        }
    }
    wrong
}

#[test]
fn bounded_island_searches_as_the_oracles() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/islands-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut building: Option<(Arc<dyn VoxelGenerator + Send + Sync>, IVec3)> = None;
    let (mut wrong, mut checked) = (Vec::new(), 0);
    for c in golden["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let dims = IVec3::from_slice(&ints(&c["dims"]));
        match c["kind"].as_str().unwrap() {
            "sparse" => {
                let mut v = SparseVolume::new(dims);
                let seeds = build(&mut v, c);
                wrong.extend(check(name, &mut v, &seeds, c));
            }
            "structure" => {
                let empty: Arc<dyn VoxelGenerator + Send + Sync> = Arc::new(tp_voxel::EmptyGenerator);
                let mut rv = RegionalVolume::new(dims, empty, std::iter::empty());
                let mut reader = RegionalReader { regional: &mut rv.regional, volume: &mut rv.volume };
                let seeds = build(&mut reader, c);
                wrong.extend(check(name, &mut reader, &seeds, c));
                if rv.regional.known.len() as u64 != c["known"].as_u64().unwrap() {
                    wrong.push(format!("{name}: {} bricks known, the oracle's {}", rv.regional.known.len(), c["known"]));
                }
            }
            "regional" => {
                if !scenes.is_dir() {
                    eprintln!("the oracle's scenes not found: {name} skipped");
                    continue;
                }
                let (g, gd) = building
                    .get_or_insert_with(|| {
                        let loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
                        let spec = loaded.description.objects.iter().find(|o| o.id == "building-10").unwrap();
                        let (g, _, dims) = object_generator(&loaded.description, &loaded.palette, spec).unwrap();
                        (Arc::new(g), IVec3::from_array(dims))
                    })
                    .clone();
                assert_eq!(gd, dims, "{name}: dims");
                let mut rv = RegionalVolume::new(dims, g, std::iter::empty());
                let mut reader = RegionalReader { regional: &mut rv.regional, volume: &mut rv.volume };
                let seeds = build(&mut reader, c);
                wrong.extend(check(name, &mut reader, &seeds, c));
                if rv.regional.known.len() as u64 != c["known"].as_u64().unwrap() {
                    wrong.push(format!("{name}: {} bricks known, the oracle's {}", rv.regional.known.len(), c["known"]));
                }
            }
            k => panic!("unknown kind {k}"),
        }
        checked += 1;
    }
    assert!(checked >= 8, "{checked} cases");
    assert!(wrong.is_empty(), "{} problems:\n{}", wrong.len(), wrong.join("\n"));
}
