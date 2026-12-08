//! A regional building's lattice from its design (`designBricks`, `latticeOf`'s calibration): golden
//! `tools/oracle/dump_regional_lattice.mjs` (`tests/data/regional/lattice-golden.json`). The design's bricks of three buildings of
//! `big-city` (scales 1, 2 and 8) as the lattice reads them, never generated; building 10's lattice calibrated on its intact design with
//! the world's rules: its fill, seats, the cells it gave, needs and frees, all the oracle's.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tp_math::IVec3;
use tp_physics::StructureRules;
use tp_scene::{FsAssetSource, load_scene, object_generator};
use tp_world::regional_lattice::{all_chunks, calibrate_design, design_bricks};

fn fnv(nums: impl IntoIterator<Item = u64>) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in nums {
        h = (h ^ x).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn rules_of(r: &Value) -> StructureRules {
    let mut rules = StructureRules {
        strength: [f64::INFINITY; 256],
        span: [i32::MAX / 4; 256],
        density: [0.0; 256],
        no_tip: r["noTip"].as_bool().unwrap(),
        rests: r["rests"].as_bool().unwrap(),
        margin: r["margin"].as_f64().unwrap(),
    };
    for e in r["strength"].as_array().unwrap() {
        rules.strength[e[0].as_u64().unwrap() as usize] = e[1].as_f64().unwrap();
    }
    for e in r["span"].as_array().unwrap() {
        rules.span[e[0].as_u64().unwrap() as usize] = e[1].as_f64().unwrap() as i32;
    }
    for (i, d) in r["density"].as_array().unwrap().iter().enumerate() {
        rules.density[i] = d.as_f64().unwrap();
    }
    rules
}

#[test]
fn regional_lattices_from_their_design_as_the_oracles() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/regional/lattice-golden.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rules = rules_of(&golden["rules"]);
    let loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
    let mut wrong = Vec::new();
    for o in golden["objects"].as_array().unwrap() {
        let id = o["id"].as_str().unwrap();
        let spec = loaded.description.objects.iter().find(|s| s.id == id).unwrap();
        let (g, _, dims) = object_generator(&loaded.description, &loaded.palette, spec).unwrap();
        let g = Arc::new(g);
        let dims = IVec3::from_array(dims);
        let chunks = all_chunks(dims);
        let t = std::time::Instant::now();
        let design = design_bricks(g.as_ref(), dims, &chunks);
        eprintln!("{id}: {} bricks of its design in {:.0} ms ({} blocks)", design.len(), t.elapsed().as_secs_f64() * 1e3, chunks.len());
        if chunks.len() as u64 != o["chunks"].as_u64().unwrap() {
            wrong.push(format!("{id}: {} blocks, the oracle's {}", chunks.len(), o["chunks"]));
        }
        let flat: Vec<u64> = design.iter().flat_map(|&(k, v)| [k as u64, v as u64]).collect();
        let first: Vec<u64> = flat.iter().take(12).copied().collect();
        let want_first: Vec<u64> = o["first"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        if design.len() as u64 != o["bricks"].as_u64().unwrap() || fnv(flat.iter().copied()) != o["design"].as_str().unwrap() || first != want_first {
            wrong.push(format!("{id}: {} bricks first {first:?}, the oracle's {} first {want_first:?}", design.len(), o["bricks"]));
            continue;
        }
        if let Some(c) = o.get("calibration") {
            let t = std::time::Instant::now();
            let scale = spec.density_scale.unwrap_or(1.0);
            let (net, cal) = calibrate_design(dims, &design, &rules, scale);
            eprintln!("{id}: calibrated in {:.0} ms, {} cells gave", t.elapsed().as_secs_f64() * 1e3, cal.gives);
            let n: Vec<u64> = c["n"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            let got = [
                ("n", format!("{:?}", net.dims.map(|x| x as u64).to_vec()), format!("{n:?}")),
                ("fill", fnv(net.fill.iter().flat_map(|f| f.to_le_bytes()).map(u64::from)), c["fill"].as_str().unwrap().to_string()),
                ("seat", fnv(cal.seat.iter().map(|&x| x as u64)), c["seat"].as_str().unwrap().to_string()),
                ("gives", cal.gives.to_string(), c["gives"].to_string()),
                ("need", fnv(cal.need.iter().flat_map(|f| f.to_le_bytes()).map(u64::from)), c["need"].as_str().unwrap().to_string()),
                ("free", fnv(cal.free.iter().map(|&x| x as u64)), c["free"].as_str().unwrap().to_string()),
            ];
            for (what, a, b) in got {
                if a != b {
                    wrong.push(format!("{id}'s calibration: {what} {a}, the oracle's {b}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} problems:\n{}", wrong.len(), wrong.join("\n"));
}

/// In the world: building 10's design is not read at load; a dig into its wall sets its lost matter, and its lattice (its design on all
/// threads, calibrated, its dug bricks read as they are, nothing generated for it) holds less matter there than its design intact.
#[test]
fn a_regional_buildings_lattice_reads_its_design_and_its_edits() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let mut loaded = load_scene("big-city", &FsAssetSource::new(scenes)).unwrap();
    loaded.description.objects.retain(|o| o.id == "building-10" || o.id == "ground-1-1");
    let mut w = tp_world::VoxelWorld::from_loaded_scene(&loaded);
    w.focus = glam::DVec3::new(-18.0, 1.7, -6.0);
    w.step(1.0 / 60.0);
    let b = w.objects.iter().find(|(_, o)| o.name == "building-10").map(|(id, _)| id).unwrap();
    let part = w.objects[b].regional.as_deref().unwrap();
    assert!(part.design.is_none() && part.calibration.is_none() && !part.lost_matter, "nothing read at load");
    let hit = w.raycast(glam::DVec3::new(-18.0, 6.0, -6.0), glam::DVec3::NEG_Z, 10.0).expect("its street front");
    // (10 cm into the wall)
    let into = hit.point + glam::DVec3::NEG_Z * 0.1;
    w.apply_command(tp_world::Command::Dig { center: into, radius_m: 0.2, material: None });
    w.step(1.0 / 60.0);
    assert!(w.objects[b].regional.as_deref().unwrap().lost_matter, "its lost matter noted");
    let rules = StructureRules::from_palette_scaled(&w.palette, 0.12, 1.5);
    let generated = w.objects[b].regional.as_deref().unwrap().regional.known.len();
    let t = std::time::Instant::now();
    let net = w.regional_lattice(b, &rules, 1.0).unwrap();
    eprintln!("its lattice in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let part = w.objects[b].regional.as_deref().unwrap();
    assert_eq!(part.regional.known.len(), generated, "nothing generated for it");
    assert!(part.design.as_ref().is_some_and(|d| d.len() == 121_551) && part.calibration.is_some());
    assert!(net.need.is_some() && net.seat.is_some(), "calibrated");
    let o = &w.objects[b];
    let l = o.rotation.conjugate() * (into - o.position) * 100.0;
    let c = net.index((l.x / 32.0) as usize, (l.y / 32.0) as usize, (l.z / 32.0) as usize);
    let (intact, _) = calibrate_design(o.volume.dims, part.design.as_ref().unwrap(), &rules, 1.0);
    eprintln!("the dug cell: {} of its design's {}", net.fill[c], intact.fill[c]);
    assert!(net.fill[c] < intact.fill[c], "the dug cell lighter than its design's");
}
