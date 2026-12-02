//! The fracture into blocks against the oracle's (`physics/fracture.ts`): golden `tools/oracle/dump_fracture.mjs`
//! (`tests/data/fracture/fracture-golden.json`). Volumes rebuilt here from the script's recipes (their bricks checked first), then, in
//! this order: the seeds of each plan to the bit (`fracture_seeds`), the pieces (keys, counts, bricks, mass), what stays of the
//! volume, the island seeds (and a pier cut across: what the islands' search finds from them), `core_parts` of the crater's core, the
//! feet of a piece that flies, and the shapes of what the port cannot reach yet (`draw`, `edgeFactor`, `nearestSeed`, `subSeeds`,
//! `pieceOf`: private or missing; the plans the oracle's world builds). Each test names the step of the port plan that should make it
//! pass. The golden needs no oracle folder to be read; without the golden (the script not run), each test is skipped.

use std::path::Path;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::{
    CORE_KEY, FlyingChunk, FractureMask, FracturePiece, FracturePlan, core_parts, detached_islands, execute_fracture,
    fracture_seeds,
};
use tp_voxel::{Brick, BrickKey, Palette, SparseVolume};

fn golden() -> Option<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fracture/fracture-golden.json");
    if !path.is_file() {
        eprintln!("the fracture golden not found (run `node tools/oracle/dump_fracture.mjs` with the oracle's folder): skipped");
        return None;
    }
    Some(serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap())
}

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

/// A brick's signature as the script's: `u<m>` for 4 096 cells of one matter (uniform or not), else FNV-1a 64 of its cells.
fn sig(cells: &[u8; 4096]) -> String {
    if cells[0] != 0 && cells.iter().all(|&c| c == cells[0]) { format!("u{}", cells[0]) } else { fnv(cells) }
}

/// A number of the golden (`"Infinity"` for an infinite one).
fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "Infinity" => f64::INFINITY,
        Value::String(s) if s == "-Infinity" => f64::NEG_INFINITY,
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

/// The palette's entries the recipes use, checked against the oracle's indices and densities.
struct Matters {
    concrete: u8,
    brick: u8,
    glass: u8,
    wood: u8,
}

fn matters(g: &Value, palette: &Palette) -> Matters {
    let idx = |id: &str| {
        let i = palette.material_index(id).unwrap();
        let want = &g["matters"][id];
        assert_eq!(i as u64, want["index"].as_u64().unwrap(), "{id}: the palette's index against the oracle's");
        let d = palette.material(i).unwrap().density;
        assert_eq!(d, num(&want["density"]), "{id}: its density");
        i
    };
    Matters { concrete: idx("concrete"), brick: idx("brick"), glass: idx("glass"), wood: idx("wood") }
}

type Cell = Box<dyn Fn(i32, i32, i32) -> u8>;

/// The script's recipes (`RECIPES` of `dump_fracture.mjs`): dims and each cell's matter.
fn recipe(name: &str, m: &Matters) -> (IVec3, Cell) {
    let (c, b, gl, w) = (m.concrete, m.brick, m.glass, m.wood);
    match name {
        "warm-wall" => (
            IVec3::new(96, 96, 32),
            Box::new(move |x, y, z| if ((x >> 4) + (y >> 4) + (z >> 4)) & 1 != 0 { if (y & 15) % 8 < 1 { c } else { b } } else { b }),
        ),
        "slab" => (
            IVec3::new(330, 80, 200),
            Box::new(move |x, y, z| {
                if y < 16 {
                    if (x - 150) * (x - 150) + (z - 90) * (z - 90) < 900 { 0 } else { c }
                } else if (100..118).contains(&x) && y < 70 {
                    b
                } else {
                    0
                }
            }),
        ),
        "concrete-wall" => (IVec3::new(320, 240, 24), Box::new(move |_, _, _| c)),
        "brick-wall" => (
            IVec3::new(288, 192, 16),
            Box::new(move |x, y, _| if y % 8 == 7 || (x + ((y >> 3) & 1) * 12) % 24 == 23 { c } else { b }),
        ),
        "glass-pane" => (IVec3::new(160, 128, 2), Box::new(move |_, _, _| gl)),
        "wood-block" => (IVec3::new(64, 64, 64), Box::new(move |_, _, _| w)),
        "concrete-slab" => (IVec3::new(160, 16, 160), Box::new(move |_, _, _| c)),
        "concrete-slab-large" => (IVec3::new(640, 16, 640), Box::new(move |_, _, _| c)),
        "pier" => (IVec3::new(16, 64, 16), Box::new(move |_, _, _| b)),
        "block-uniform" => (IVec3::new(32, 16, 48), Box::new(move |_, _, _| c)),
        "ball" => (
            IVec3::new(48, 48, 48),
            Box::new(move |x, y, z| {
                let (dx, dy, dz) = (x as f64 + 0.5 - 24.0, y as f64 + 0.5 - 24.0, z as f64 + 0.5 - 24.0);
                if dx * dx + dy * dy + dz * dz <= 400.0 { c } else { 0 }
            }),
        ),
        "wedge" => (IVec3::new(48, 32, 32), Box::new(move |x, y, _| if y as f64 <= x as f64 * 0.5 + 4.0 { b } else { 0 })),
        _ => panic!("no recipe {name}"),
    }
}

/// A recipe's volume, as the script builds it: a brick of 4 096 cells of one matter uniform, any other with matter detailed.
fn build(name: &str, m: &Matters) -> SparseVolume {
    let (dims, cell) = recipe(name, m);
    let mut v = SparseVolume::new(dims);
    let nb = (dims + IVec3::splat(15)) / 16;
    for bz in 0..nb.z {
        for by in 0..nb.y {
            for bx in 0..nb.x {
                let mut b = Brick::new_zeroed();
                let mut n = 0u32;
                for i in 0..4096i32 {
                    let (x, y, z) = (bx * 16 + (i & 15), by * 16 + ((i >> 4) & 15), bz * 16 + (i >> 8));
                    if x >= dims.x || y >= dims.y || z >= dims.z {
                        continue;
                    }
                    let c = cell(x, y, z);
                    if c != 0 {
                        b.cells[i as usize] = c;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                let key = BrickKey::new(bx as u32, by as u32, bz as u32);
                if n == 4096 && b.cells.iter().all(|&c| c == b.cells[0]) {
                    v.set_uniform(key, b.cells[0]);
                } else {
                    v.insert_brick(key, b, n);
                }
            }
        }
    }
    v
}

/// A volume's bricks by key, with their signatures.
fn bricks_of(v: &SparseVolume) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = v.bricks.iter().map(|(k, b)| (k.0, sig(&b.cells))).collect();
    out.extend(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, m)| (k.0, format!("u{m}"))));
    out.sort();
    out
}

fn sigs(list: &Value) -> Vec<(u32, String)> {
    list.as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string())).collect()
}

/// A recipe's volume, its bricks checked against the oracle's.
fn volume(g: &Value, name: &str, m: &Matters) -> SparseVolume {
    let v = build(name, m);
    assert_eq!(bricks_of(&v), sigs(&g["volumes"][name]["bricks"]), "{name}: the volume rebuilt differs from the oracle's");
    v
}

/// The port's plan of a golden plan (`seed` int32 there, its u32 bits here).
fn plan_of(p: &Value) -> FracturePlan {
    let f = |k: &str, d: f64| if p[k].is_null() { d } else { num(&p[k]) };
    FracturePlan {
        point: DVec3::new(num(&p["point"][0]), num(&p["point"][1]), num(&p["point"][2])),
        reach: num(&p["reach"]),
        fine: num(&p["fine"]),
        spacing: num(&p["spacing"]),
        most: p["most"].as_u64().unwrap() as usize,
        seed: p["seed"].as_i64().unwrap() as i32 as u32,
        coarse: p["coarse"].as_bool().unwrap_or(false),
        mask: (!p["mask"].is_null()).then(|| FractureMask {
            dims: [0, 1, 2].map(|a| p["mask"]["n"][a].as_u64().unwrap() as usize),
            cells: p["mask"]["cells"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as u8).collect(),
        }),
        rough: f("rough", 0.0),
        core: f("core", 0.0),
        split: p["split"].as_u64().unwrap_or(0) as usize,
        split_reach: (!p["splitReach"].is_null()).then(|| num(&p["splitReach"])),
    }
}

/// A port piece's bricks by key, with their signatures.
fn piece_bricks(p: &FracturePiece) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = p.bricks.iter().map(|(k, b)| (k.0, sig(&b.cells))).collect();
    out.extend(p.uniform.iter().map(|(k, m)| (k.0, format!("u{m}"))));
    out.sort();
    out
}

fn same_mass(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// What differs between the port's fracture of a case and the oracle's, in order: seeds, piece keys, counts, bricks, mass, what stays,
/// the cells removed.
fn case_problems(g: &Value, c: &Value, m: &Matters, palette: &Palette) -> Vec<String> {
    let name = c["name"].as_str().unwrap();
    let mut v = volume(g, c["volume"].as_str().unwrap(), m);
    let before = bricks_of(&v);
    let plan = plan_of(&c["plan"]);
    let mut out = Vec::new();
    let seeds = fracture_seeds(&v, &plan);
    let want: Vec<f64> = c["seeds"].as_array().unwrap().iter().map(num).collect();
    let got: Vec<f64> = seeds.iter().flat_map(|s| [s.x, s.y, s.z]).collect();
    if got.len() != want.len() {
        out.push(format!("{name}: {} seeds against {}", got.len() / 3, want.len() / 3));
    } else if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        out.push(format!("{name}: seed {} coordinate {} is {} against {}", i / 3, i % 3, got[i], want[i]));
    }
    let res = execute_fracture(&mut v, &plan, palette);
    let mut keys: Vec<i32> = res.pieces.iter().map(|(k, _)| *k).collect();
    keys.sort();
    let pieces = c["pieces"].as_array().unwrap();
    let want_keys: Vec<i32> = pieces.iter().map(|p| p["key"].as_i64().unwrap() as i32).collect();
    if keys != want_keys {
        out.push(format!("{name}: piece keys {keys:?} against {want_keys:?}"));
    }
    for p in pieces {
        let k = p["key"].as_i64().unwrap() as i32;
        let Some((_, mine)) = res.pieces.iter().find(|(q, _)| *q == k) else { continue };
        let n = p["count"].as_u64().unwrap() as usize;
        if mine.count != n {
            out.push(format!("{name}: piece {k} has {} cells against {n}", mine.count));
            continue;
        }
        if piece_bricks(mine) != sigs(&p["bricks"]) {
            out.push(format!("{name}: piece {k}'s bricks differ"));
        } else if !same_mass(mine.density_sum, num(&p["mass"])) {
            out.push(format!("{name}: piece {k}'s mass {} against {}", mine.density_sum, num(&p["mass"])));
        }
    }
    // (what stays: each brick written as the oracle's write leaves it, the others as they were)
    let mut stays: Vec<(u32, String)> = Vec::new();
    let writes = c["writes"].as_array().unwrap();
    for (k, s) in &before {
        match writes.iter().find(|w| w[0].as_u64().unwrap() as u32 == *k) {
            Some(w) if w[2].as_u64().unwrap() > 0 => stays.push((*k, w[3].as_str().unwrap().to_string())),
            Some(_) => {}
            None => stays.push((*k, s.clone())),
        }
    }
    let left = bricks_of(&v);
    if left != stays {
        let differ = stays.iter().filter(|s| !left.contains(s)).count() + left.iter().filter(|s| !stays.contains(s)).count();
        out.push(format!("{name}: what stays of the volume differs ({differ} bricks)"));
    }
    let cells = c["cells"].as_u64().unwrap() as usize;
    if res.removed_cells != cells {
        out.push(format!("{name}: {} cells removed against {cells}", res.removed_cells));
    }
    out
}

#[test]
#[ignore = "until fracture step 1 (primitives public: `draw_hash`, `edge_noise_at`, `nearest_seed`, `sub_seeds`, `piece_of`): their goldens' shapes only"]
fn primitives_golden_shapes() {
    let Some(g) = golden() else { return };
    // (`draw`: [i, j, k, seed (int32), value]; to be `draw_hash(i, j, k, seed as u32)` to the bit once public)
    let draw = g["draw"].as_array().unwrap();
    assert_eq!(draw.len(), 9 * 11 * 5 * 5);
    assert!(draw.iter().all(|d| d.as_array().unwrap().len() == 5 && (0.0..1.0).contains(&num(&d[4]))));
    // (`edgeFactor`: [x, y, z, seed, value]; the port's `edge_noise_at(x, y, z, seed)`, private)
    let edge = g["edgeFactor"].as_array().unwrap();
    assert_eq!(edge.len(), 4 * 9 * 5 * 4);
    assert!(edge.iter().all(|e| (1.0 - 0.18..=1.0 + 0.18).contains(&num(&e[4]))));
    // (`nearestSeed`: the first of equals; the port's `nearest_seed`, private)
    assert_eq!(g["nearest"]["seeds"].as_array().unwrap().len(), 21);
    assert!(!g["nearest"]["points"].as_array().unwrap().is_empty());
    // (`subSeeds` and `pieceOf`: the port computes them inside `execute_fracture` only)
    assert!(g["subSeeds"]["subs"].as_array().unwrap().iter().any(|s| s.is_array()));
    assert!(!g["subSeeds"]["pieceOf"].as_array().unwrap().is_empty());
}

#[test]
// (live since the plan: the 21 plans' seeds are the oracle's to the bit)
fn seeds_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    let mut problems = Vec::new();
    for c in g["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let v = volume(&g, c["volume"].as_str().unwrap(), &m);
        let seeds = fracture_seeds(&v, &plan_of(&c["plan"]));
        let want: Vec<f64> = c["seeds"].as_array().unwrap().iter().map(num).collect();
        let got: Vec<f64> = seeds.iter().flat_map(|s| [s.x, s.y, s.z]).collect();
        if got.len() != want.len() || (0..got.len()).any(|i| got[i].to_bits() != want[i].to_bits()) {
            problems.push(format!("{name}: seeds differ ({} against {})", got.len() / 3, want.len() / 3));
        }
    }
    // (the plan of the second level's golden)
    let s = &g["subSeeds"];
    let v = volume(&g, s["volume"].as_str().unwrap(), &m);
    let got: Vec<f64> = fracture_seeds(&v, &plan_of(&s["plan"])).iter().flat_map(|s| [s.x, s.y, s.z]).collect();
    let want: Vec<f64> = s["seeds"].as_array().unwrap().iter().map(num).collect();
    if got.iter().map(|x| x.to_bits()).ne(want.iter().map(|x| x.to_bits())) {
        problems.push("subSeeds' plan: seeds differ".into());
    }
    assert!(problems.is_empty(), "{} problems, the first: {}\n{}", problems.len(), problems[0], problems.join("\n"));
}

#[test]
#[ignore = "until fracture step 3 (`FractureJob` line for line: the whole-brick test with the brick's least edge factor, the core only for whole bricks, coarse only with no reach and no mask)"]
fn pieces_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    let mut problems = Vec::new();
    for c in g["cases"].as_array().unwrap() {
        // (a wall's construction bricks: `construction_bricks_as_in_the_oracle`)
        if !c["unit"].is_null() {
            continue;
        }
        let p = case_problems(&g, c, &m, &palette);
        eprintln!("{}: {}", c["name"].as_str().unwrap(), if p.is_empty() { "same".to_string() } else { p.join("; ") });
        problems.extend(p);
    }
    assert!(problems.is_empty(), "{} problems, the first: {}", problems.len(), problems[0]);
}

#[test]
#[ignore = "until fracture step 5 (`FractureJob.unit`: a construction brick of masonry goes whole with its centre's piece; the port cuts through them)"]
fn construction_bricks_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    // (the port has no `unit`: run as plain cells, it gives the pieces of `world-blast-brick`, not these)
    let c = g["cases"].as_array().unwrap().iter().find(|c| c["unit"].as_str() == Some("running-bond")).unwrap();
    let problems = case_problems(&g, c, &m, &palette);
    assert!(problems.is_empty(), "{} problems, the first: {}", problems.len(), problems[0]);
}

#[test]
#[ignore = "until fracture step 4 (island seeds: the cells that leave beside a cell that stays, in each brick and across its faces)"]
fn island_seeds_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    let mut problems = Vec::new();
    for c in g["cases"].as_array().unwrap() {
        if !c["unit"].is_null() {
            continue;
        }
        let name = c["name"].as_str().unwrap();
        let mut v = volume(&g, c["volume"].as_str().unwrap(), &m);
        let res = execute_fracture(&mut v, &plan_of(&c["plan"]), &palette);
        let mut got: Vec<[i32; 3]> = res.island_seeds.iter().map(|s| [s.x, s.y, s.z]).collect();
        // (the distinct cells, sorted z, y, x, against the oracle's: a cell on a brick's edge may be given there once a face)
        got.sort_by_key(|s| (s[2], s[1], s[0]));
        got.dedup();
        let want = c["islands"]["unique"].as_u64().unwrap() as usize;
        let bytes: Vec<u8> = got.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        if got.len() != want || fnv(&bytes) != c["islands"]["uniqueHash"].as_str().unwrap() {
            problems.push(format!("{name}: {} island seeds against {want}", got.len()));
        }
    }
    // (a pier cut across its whole width: what stood over the cut no longer holds. The islands' search from the oracle's seeds finds
    // it; from the port's, nothing: its top stays in the air)
    let c = g["cases"].as_array().unwrap().iter().find(|c| c["name"] == "pier").unwrap();
    let mut v = volume(&g, "pier", &m);
    let res = execute_fracture(&mut v, &plan_of(&c["plan"]), &palette);
    let theirs: Vec<IVec3> = c["islands"]["list"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| IVec3::new(s[0].as_i64().unwrap() as i32, s[1].as_i64().unwrap() as i32, s[2].as_i64().unwrap() as i32))
        .collect();
    let found = |seeds: &[IVec3]| detached_islands(&v, seeds, |_, y, _| y <= 0, 1 << 20).islands.iter().map(|i| i.len()).sum::<usize>();
    let (from_theirs, from_mine) = (found(&theirs), found(&res.island_seeds));
    eprintln!("pier: the islands' search finds {from_theirs} cells from the oracle's seeds, {from_mine} from the port's");
    if from_theirs == 0 || from_mine != from_theirs {
        problems.push(format!("pier: {from_mine} cells cut off found from the port's seeds against {from_theirs} from the oracle's"));
    }
    assert!(problems.is_empty(), "{} problems, the first: {}\n{}", problems.len(), problems[0], problems.join("\n"));
}

#[test]
#[ignore = "until fracture step 3 (the core's cells as the oracle's: `core_parts` of a different CORE piece cannot match)"]
fn core_parts_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    let mut problems = Vec::new();
    for c in g["cases"].as_array().unwrap() {
        let Some(want) = c["coreParts"].as_array() else { continue };
        if !c["unit"].is_null() {
            continue;
        }
        let name = c["name"].as_str().unwrap();
        let mut v = volume(&g, c["volume"].as_str().unwrap(), &m);
        let res = execute_fracture(&mut v, &plan_of(&c["plan"]), &palette);
        let Some((_, core)) = res.pieces.iter().find(|(k, _)| *k == CORE_KEY) else {
            problems.push(format!("{name}: no core"));
            continue;
        };
        let mut parts: Vec<(Vec<(u32, String)>, usize, f64)> =
            core_parts(core, &palette).iter().map(|q| (piece_bricks(q), q.count, q.density_sum)).collect();
        parts.sort_by_key(|p| p.0[0].0);
        if parts.len() != want.len() {
            problems.push(format!("{name}: {} parts of the core against {}", parts.len(), want.len()));
            continue;
        }
        for (i, (p, w)) in parts.iter().zip(want).enumerate() {
            if p.1 != w["count"].as_u64().unwrap() as usize || p.0 != sigs(&w["bricks"]) || !same_mass(p.2, num(&w["mass"])) {
                problems.push(format!("{name}: part {i} of the core differs ({} cells against {})", p.1, w["count"]));
            }
        }
    }
    assert!(problems.is_empty(), "{} problems, the first: {}\n{}", problems.len(), problems[0], problems.join("\n"));
}

#[test]
#[ignore = "until fracture step 7 (a flying piece's feet as `takeOff`: 26 of them, a uniform brick's face centre, the box's middle as its centre)"]
fn feet_as_in_the_oracle() {
    let Some(g) = golden() else { return };
    let palette = Palette::new();
    let m = matters(&g, &palette);
    let mut problems = Vec::new();
    for f in g["feet"].as_array().unwrap() {
        let name = f["name"].as_str().unwrap();
        let v = volume(&g, f["volume"].as_str().unwrap(), &m);
        let (centre, feet) = FlyingChunk::compute_feet(&v);
        let want_centre = DVec3::new(num(&f["centre"][0]), num(&f["centre"][1]), num(&f["centre"][2]));
        if (centre - want_centre).length() > 1e-12 {
            problems.push(format!("{name}: its centre {centre:?} against {want_centre:?}"));
        }
        let want: Vec<DVec3> =
            f["feet"].as_array().unwrap().chunks(3).map(|p| DVec3::new(num(&p[0]), num(&p[1]), num(&p[2]))).collect();
        if feet.len() != want.len() {
            problems.push(format!("{name}: {} feet against {}", feet.len(), want.len()));
        } else if let Some(i) = (0..feet.len()).find(|&i| (feet[i] - want[i]).length() > 1e-12) {
            problems.push(format!("{name}: foot {i} {:?} against {:?}", feet[i], want[i]));
        }
    }
    assert!(problems.is_empty(), "{} problems, the first: {}\n{}", problems.len(), problems[0], problems.join("\n"));
}

#[test]
#[ignore = "until fracture step 8 (the call sites: `VoxelWorld::explode` and the structure's wave build the oracle's plans, in tp-world)"]
fn world_plans_golden_shape() {
    let Some(g) = golden() else { return };
    // (the plans `fractureBody` builds; their jobs are cases `world-<name>` above. Compared once the port's call sites build them:
    // reach r × the matter's `fracture.reach`, fine = reach, spacing its pieces' mean size, most `blastPieces` 16, rough 0.3, core r ×
    // its `core`, split 3 within half the reach; a body broken whole: reach Infinity, fine from its energy, most 48, coarse past
    // 12 × LUMP_CELLS cells; a mask: rough 0, no core, no split)
    let plans = g["worldPlans"].as_array().unwrap();
    let names: Vec<&str> = plans.iter().map(|p| p["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["blast-concrete", "blast-brick", "whole-concrete", "whole-concrete-coarse", "mask-brick"]);
    for p in plans {
        let plan = plan_of(&p["plan"]);
        assert!(plan.spacing > 0.0 && plan.most > 0);
        let case = format!("world-{}", p["name"].as_str().unwrap());
        assert!(g["cases"].as_array().unwrap().iter().any(|c| c["name"] == case.as_str()), "{case} missing");
    }
}
