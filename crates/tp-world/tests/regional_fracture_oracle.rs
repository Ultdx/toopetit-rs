//! A blast's fracture in a regional object (`FractureJob` on a `RegionalVolume`, read in place in the oracle, its bricks generated as it
//! reads them): golden `tools/oracle/dump_regional_fracture.mjs` (`tests/data/regional/fracture-golden.json`). `big-city`'s building 10:
//! the port's plan for a 1.5 m rocket at its street front, and the oracle test's case with edits in the reach. The port generates what the
//! job may read first (`fracture_ahead`, on all threads in the world), then runs the physics port's job: the same seeds, pieces, writes and
//! island seeds as the oracle's.

use std::path::Path;
use std::sync::Arc;

use glam::DVec3;
use serde_json::Value;
use tp_math::IVec3;
use tp_physics::{FractureJob, FracturePiece, FracturePlan};
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_voxel::{BrickKey, RegionalVolume, VoxelGenerator};
use tp_world::regional::fracture_ahead;

fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in bytes {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn sig(cells: &[u8; 4096]) -> String {
    if cells[0] != 0 && cells.iter().all(|&c| c == cells[0]) { format!("u{}", cells[0]) } else { fnv(cells) }
}

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "Infinity" => f64::INFINITY,
        _ => v.as_f64().unwrap(),
    }
}

fn plan_of(p: &Value) -> FracturePlan {
    let f = |k: &str, d: f64| if p[k].is_null() { d } else { num(&p[k]) };
    FracturePlan {
        point: DVec3::new(num(&p["point"][0]), num(&p["point"][1]), num(&p["point"][2])),
        reach: num(&p["reach"]),
        fine: num(&p["fine"]),
        spacing: num(&p["spacing"]),
        most: p["most"].as_u64().unwrap() as usize,
        seed: p["seed"].as_i64().unwrap() as i32 as u32,
        coarse: false,
        mask: None,
        rough: f("rough", 0.0),
        core: f("core", 0.0),
        split: p["split"].as_u64().unwrap_or(0) as usize,
        split_reach: (!p["splitReach"].is_null()).then(|| num(&p["splitReach"])),
    }
}

fn piece_bricks(p: &FracturePiece) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = p.bricks.iter().map(|(k, b)| (k.0, sig(&b.cells))).collect();
    out.extend(p.uniform.iter().map(|(k, m)| (k.0, format!("u{m}"))));
    out.sort();
    out
}

fn same_mass(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn fnv_cells(list: &[[i32; 3]]) -> String {
    fnv(&list.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

#[test]
fn a_regional_blasts_fracture_as_the_oracles() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/fracture-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
    let spec = loaded.description.objects.iter().find(|o| o.id == "building-10").unwrap();
    let (g, _, dims) = object_generator(&loaded.description, &loaded.palette, spec).unwrap();
    let g: Arc<dyn VoxelGenerator + Send + Sync> = Arc::new(g);
    let dims = IVec3::from_array(dims);
    let mut density = [0.0f64; 256];
    for (i, d) in golden["density"].as_array().unwrap().iter().enumerate() {
        density[i] = d.as_f64().unwrap();
    }
    let concrete = golden["concrete"].as_u64().unwrap() as u8;
    let mut wrong = Vec::new();
    for c in golden["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let mut v = RegionalVolume::new(dims, g.clone(), std::iter::empty());
        if c["edits"].as_bool() == Some(true) {
            for x in 760..790 {
                for y in 560..575 {
                    v.set(x, y, 4, 0);
                }
            }
            v.replace_brick_uniform(BrickKey::new(800 >> 4, 560 >> 4, 0), concrete);
        }
        let plan = plan_of(&c["plan"]);
        let t = std::time::Instant::now();
        let keys = fracture_ahead(&mut v.regional, &v.volume, &plan);
        for &k in &keys {
            v.ensure(k);
        }
        let ahead_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut job = FractureJob::new(plan, &density);
        while !job.done {
            job.step(&v.volume, 0, usize::MAX);
        }
        assert!(!job.failed);
        eprintln!(
            "{name}: {} bricks generated ahead ({ahead_ms:.0} ms; the oracle's job knew {}), {} pieces, {} cells, {} writes, {} island seeds",
            keys.len(),
            c["known"],
            job.pieces.len(),
            job.cells,
            job.writes.len(),
            job.island_seeds.len()
        );
        let want: Vec<f64> = c["seeds"].as_array().unwrap().iter().map(num).collect();
        let got: Vec<f64> = job.seeds.iter().flat_map(|s| [s.x, s.y, s.z]).collect();
        if got.len() != want.len() || got.iter().zip(&want).any(|(a, b)| a.to_bits() != b.to_bits()) {
            wrong.push(format!("{name}: {} seeds against {}", got.len() / 3, want.len() / 3));
        }
        let order: Vec<i64> = job.pieces.iter().map(|(k, _)| i64::from(*k)).collect();
        let want_order: Vec<i64> = c["pieceOrder"].as_array().unwrap().iter().map(|k| k.as_i64().unwrap()).collect();
        if order != want_order {
            wrong.push(format!("{name}: pieces {order:?} against {want_order:?}"));
        }
        for p in c["pieces"].as_array().unwrap() {
            let k = p["key"].as_i64().unwrap() as i32;
            let Some((_, mine)) = job.pieces.iter().find(|(q, _)| *q == k) else { continue };
            let want: Vec<(u32, String)> =
                p["bricks"].as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string())).collect();
            if mine.count as u64 != p["count"].as_u64().unwrap() || piece_bricks(mine) != want || !same_mass(mine.density_sum, num(&p["mass"])) {
                wrong.push(format!("{name}: piece {k}: {} cells against {}", mine.count, p["count"]));
            }
        }
        if job.cells as u64 != c["cells"].as_u64().unwrap() {
            wrong.push(format!("{name}: {} cells against {}", job.cells, c["cells"]));
        }
        let mut got: Vec<(u32, u64, u64, Option<String>)> = job
            .writes
            .iter()
            .map(|w| (w.key.0, w.gone as u64, w.left as u64, w.after.as_ref().filter(|_| w.left > 0).map(|a| sig(a))))
            .collect();
        got.sort_by_key(|w| w.0);
        let want: Vec<(u32, u64, u64, Option<String>)> = c["writes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| (w[0].as_u64().unwrap() as u32, w[1].as_u64().unwrap(), w[2].as_u64().unwrap(), w[3].as_str().map(str::to_string)))
            .collect();
        if got != want {
            wrong.push(format!("{name}: {} writes against {}", got.len(), want.len()));
        }
        let mass: f64 = job.writes.iter().fold(0.0, |t, w| t + w.mass);
        if !same_mass(mass, num(&c["mass"])) {
            wrong.push(format!("{name}: the writes' mass {mass} against {}", c["mass"]));
        }
        let mut all = job.island_seeds.clone();
        all.sort_by_key(|s| (s[2], s[1], s[0]));
        let mut unique = all.clone();
        unique.dedup();
        let isl = &c["islands"];
        if all.len() as u64 != isl["count"].as_u64().unwrap()
            || fnv_cells(&all) != isl["hash"].as_str().unwrap()
            || job.face_at as u64 != isl["faceAt"].as_u64().unwrap()
            || unique.len() as u64 != isl["unique"].as_u64().unwrap()
            || fnv_cells(&unique) != isl["uniqueHash"].as_str().unwrap()
        {
            wrong.push(format!("{name}: {} island seeds ({} distinct) against {} ({})", all.len(), unique.len(), isl["count"], isl["unique"]));
        }
    }
    assert!(wrong.is_empty(), "{} problems:\n{}", wrong.len(), wrong.join("\n"));
}

/// The world's own blast there (`Command::Explode`): the cells the oracle's plan takes leave building 10, over the next steps,
/// whether the focus stays or leaves before it is written.
#[test]
fn the_worlds_blast_in_a_regional_building_is_the_goldens() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/fracture-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let c = golden["cases"].as_array().unwrap().iter().find(|c| c["name"] == "world").unwrap();
    let mut loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
    loaded.description.objects.retain(|o| o.id == "building-10");
    let mut left: Option<Vec<u8>> = None;
    for away in [false, true] {
        let mut w = tp_world::VoxelWorld::from_loaded_scene(&loaded);
        let (id, o) = w.objects.iter().find(|(_, o)| o.name == "building-10").unwrap();
        // (the golden's point, in the world)
        let center = o.position + o.rotation * (DVec3::new(776.0, 568.0, 8.0) * 0.01);
        w.focus = center;
        let out = w.apply_command(tp_world::Command::Explode { center, radius_m: 1.5, force: 115.0, ignite: false, seed: 7 });
        let tp_world::CommandOutcome::Explode(r) = out else { panic!("{out:?}") };
        assert_eq!(r.fractured_objects, 1);
        let mut steps = 0;
        while w.fractures.stats.done == 0 && steps < 600 {
            // (the player gone meanwhile: the bricks read are given back before it is written)
            if away && steps == 2 {
                w.focus = center + DVec3::new(500.0, 0.0, 0.0);
            }
            w.step(tp_world::FIXED_DT);
            steps += 1;
        }
        let (made, want) = (w.fractures.stats, c["cells"].as_u64().unwrap());
        eprintln!("the world's blast, read in {steps} steps: {made:?}, the golden's {want} cells");
        assert_eq!(made.cells, want);
        assert_eq!(made.bodies, 0, "no bodies in a regional object");
        let o = &w.objects[id];
        let part = o.regional.as_deref().unwrap();
        assert_eq!(part.unknown_writes, 0, "nothing written into a brick not generated");
        // (what it leaves around its crater, one cell in 8 each way: the same wherever the player is)
        let around = (464..1088).step_by(8).flat_map(|x| (256..880).step_by(8).flat_map(move |y| (0..320).step_by(8).map(move |z| (x, y, z))));
        let now: Vec<u8> = around.map(|(x, y, z)| part.regional.peek(&o.volume, x, y, z)).collect();
        assert!(now.iter().any(|&m| m != 0));
        assert!(*left.get_or_insert_with(|| now.clone()) == now, "what is left depends on where the player is");
    }
}
