//! The structural integrity lattice as the oracle's (`physics/structure.ts`), golden `tools/oracle/dump_structure.mjs`
//! (`tests/data/structure/structure-golden.json`): lattices set by hand and solved (the oracle's own random lattices, seats, needs
//! and frees drawn); `test-city`'s wall, slab, chimney and building A and a storey made by boxes, as the bricks the lattice reads
//! (count and first matter), cut by boxes of voxels; each case read as the world reads it (each cell's bricks summed in ascending
//! key order), calibrated or not, solved with `test-city`'s rules (strength × 0.17, margin 1.5), its wave (512 cells at most), and
//! for some the waves that follow, the bricks of each wave's cells emptied. Each test is ignored until the step of the port plan
//! that makes it pass; run them with
//!   `cargo test --release -p tp-physics --test structure_oracle -- --ignored --test-threads=1`

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use tp_math::IVec3;
use tp_math::js_hypot;
use tp_physics::{ChunkSet, StructureNet, StructureRules, StructureSettings};
use tp_voxel::{Brick, BrickKey, Palette, SparseVolume};

fn golden() -> Option<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/structure/structure-golden.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => Some(serde_json::from_str(&text).unwrap()),
        Err(_) => {
            eprintln!("{} not found (node tools/oracle/dump_structure.mjs): skipped", path.display());
            None
        }
    }
}

// ---- The golden's encodings: typed arrays as base64 of their little-endian bytes, hashes FNV-1a 64 of their bytes ----

fn b64(s: &str) -> Vec<u8> {
    let mut map = [255u8; 256];
    for (i, &c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().enumerate() {
        map[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        acc = ((acc << 6) | map[c as usize] as u32) & 0xffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

fn u8s(v: &Value) -> Vec<u8> {
    b64(v.as_str().unwrap())
}

fn f32s(v: &Value) -> Vec<f32> {
    u8s(v).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    u8s(v).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

fn i32s(v: &Value) -> Vec<i32> {
    u8s(v).chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in bytes {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn bytes_f32(a: &[f32]) -> Vec<u8> {
    a.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f64(a: &[f64]) -> Vec<u8> {
    a.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_gives(a: &[usize]) -> Vec<u8> {
    a.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect()
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

/// The oracle's `tipped` (-1: none) as the port's.
fn tipped_of(v: &Value) -> Option<usize> {
    let t = v.as_i64().unwrap();
    (t >= 0).then_some(t as usize)
}

/// Rules from the golden: the finite strengths and spans listed, the others infinite.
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
        rules.strength[usize_of(&e[0])] = e[1].as_f64().unwrap();
    }
    for e in r["span"].as_array().unwrap() {
        rules.span[usize_of(&e[0])] = e[1].as_f64().unwrap() as i32;
    }
    for (i, d) in r["density"].as_array().unwrap().iter().enumerate() {
        rules.density[i] = d.as_f64().unwrap();
    }
    rules
}

/// An object's bricks (`[key, count × 256 + first matter]`), with a case's changes (0: the brick gone).
fn table_of(g: &Value, case: &Value) -> BTreeMap<u32, i32> {
    let obj = &g["objects"][case["object"].as_str().unwrap()];
    let mut t: BTreeMap<u32, i32> = i32s(&obj["bricks"]).chunks_exact(2).map(|p| (p[0] as u32, p[1])).collect();
    for p in i32s(&case["changed"]).chunks_exact(2) {
        if p[1] == 0 {
            t.remove(&(p[0] as u32));
        } else {
            t.insert(p[0] as u32, p[1]);
        }
    }
    t
}

fn dims_of(g: &Value, object: &str) -> [i32; 3] {
    let d = &g["objects"][object]["dims"];
    [0, 1, 2].map(|a| d[a].as_i64().unwrap() as i32)
}

/// A volume whose bricks read as the table says: `count` cells of the first matter at the start of each brick (what the lattice
/// reads of a brick: its count and the first matter of its cells).
fn volume_of(dims: [i32; 3], table: &BTreeMap<u32, i32>) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(dims[0], dims[1], dims[2]));
    for (&k, &x) in table {
        let (count, m) = ((x >> 8) as usize, (x & 255) as u8);
        if count == 0 || m == 0 {
            continue;
        }
        let mut b = Brick::new_zeroed();
        b.cells[..count].fill(m);
        v.insert_brick(BrickKey(k), b, count as u32);
    }
    v
}

/// A calibration of the golden (sparse: the cells seated, each need, the cells kept free) as the port's arrays.
fn calibration_of(cal: &Value, cells: usize) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let (mut seat, mut need, mut free) = (vec![0u8; cells], vec![0f32; cells], vec![0u8; cells]);
    for c in cal["seat"].as_array().unwrap() {
        seat[usize_of(c)] = 1;
    }
    for e in cal["need"].as_array().unwrap() {
        need[usize_of(&e[0])] = e[1].as_f64().unwrap() as f32;
    }
    for c in cal["free"].as_array().unwrap() {
        free[usize_of(c)] = 1;
    }
    (seat, need, free)
}

/// A case's lattice as the port reads it, calibrated as the golden says; its volume and its bricks.
fn net_of(g: &Value, case: &Value, rules: &StructureRules) -> (StructureNet, SparseVolume, BTreeMap<u32, i32>) {
    let object = case["object"].as_str().unwrap();
    let dims = dims_of(g, object);
    let table = table_of(g, case);
    let vol = volume_of(dims, &table);
    let mut net = StructureNet::new(dims);
    net.read_volume(&vol, &rules.density, case["scale"].as_f64().unwrap());
    if let Some(name) = case["calibration"].as_str() {
        let (seat, need, free) = calibration_of(&g["calibrations"][name], net.fill.len());
        net.seat = Some(seat);
        net.need = Some(need);
        net.free = Some(free);
    }
    (net, vol, table)
}

/// Each cell's mass as the world's read sums it (`readChunks`: a chunk's bricks z, then y, then x, so a cell's bricks in ascending
/// key order), `count × density × 1e-6 × scale` each: what step 2 makes `read_volume` do, to tell a difference of order from another.
fn mass_in_key_order(net: &StructureNet, table: &BTreeMap<u32, i32>, density: &[f64; 256], scale: f64) -> Vec<f64> {
    let [nx, _, nz] = net.dims;
    let mut mass = vec![0.0f64; net.mass.len()];
    for (&k, &x) in table {
        let (count, m) = ((x >> 8) as f64, (x & 255) as usize);
        if count == 0.0 || m == 0 {
            continue;
        }
        let key = BrickKey(k);
        let c = (key.bx() >> 1) as usize + nx * ((key.bz() >> 1) as usize + nz * (key.by() >> 1) as usize);
        if c < mass.len() {
            mass[c] += count * density[m] * 1e-6 * scale;
        }
    }
    mass
}

/// The first cell at which two arrays differ in their bits.
fn first_differ<T: PartialEq + std::fmt::Debug>(name: &str, got: &[T], want: &[T]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{name}: {} cells against {}", got.len(), want.len()));
    }
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    got.iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .map(|c| format!("{name}: {n} cells differ, the first {c}: {:?} against {:?}", got[c], want[c]))
}

fn bits32(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

fn bits64(a: &[f64]) -> Vec<u64> {
    a.iter().map(|x| x.to_bits()).collect()
}

fn report(what: &str, problems: &[String]) {
    if problems.is_empty() {
        return;
    }
    let shown: Vec<&str> = problems.iter().take(16).map(|s| s.as_str()).collect();
    panic!("{what}: {} problems; the first: {}\n{}", problems.len(), problems[0], shown.join("\n"));
}

#[test]
// (live since the plan, structure step 1: the solve of a lattice set by hand, sweep by sweep the oracle's)
fn lattices_set_by_hand_solve_as_the_oracles() {
    let Some(g) = golden() else { return };
    let mut problems = Vec::new();
    for l in g["lattices"].as_array().unwrap() {
        let seed = l["seed"].as_u64().unwrap();
        let n = [0, 1, 2].map(|a| usize_of(&l["n"][a]));
        let mut net = StructureNet::new(n.map(|x| (x * 32) as i32));
        if net.dims != n {
            problems.push(format!("seed {seed}: dims {:?} against {n:?}", net.dims));
            continue;
        }
        net.fill = f32s(&l["fill"]);
        net.half_y = f32s(&l["half"]);
        net.half_x = f32s(&l["halfX"]);
        net.half_z = f32s(&l["halfZ"]);
        net.matter = u8s(&l["matter"]);
        net.mass = f64s(&l["mass"]);
        if !l["seat"].is_null() {
            net.seat = Some(u8s(&l["seat"]));
            net.need = Some(f32s(&l["need"]));
            net.free = Some(u8s(&l["free"]));
        }
        let rules = rules_of(&l["rules"]);
        let gives = net.solve(&rules);
        let want: Vec<usize> = l["gives"].as_array().unwrap().iter().map(usize_of).collect();
        if gives != want {
            problems.push(format!("seed {seed}: gives {gives:?} against {want:?}"));
        }
        if net.tipped != tipped_of(&l["tipped"]) {
            problems.push(format!("seed {seed}: tipped {:?} against {}", net.tipped, l["tipped"]));
        }
        problems.extend(first_differ("state", &net.state, &u8s(&l["state"])).map(|p| format!("seed {seed}: {p}")));
        problems.extend(first_differ("load", &bits64(&net.load), &bits64(&f64s(&l["load"]))).map(|p| format!("seed {seed}: {p} (bits)")));
    }
    report("lattices set by hand", &problems);
}

#[test]
// (since structure step 2, Session 29: each cell's bricks summed in ascending key order, as `readChunks`)
fn lattices_read_as_the_oracles() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (net, _, table) = net_of(&g, case, &rules);
        let want_n = [0, 1, 2].map(|a| usize_of(&case["n"][a]));
        if net.dims != want_n {
            problems.push(format!("{name}: dims {:?} against {want_n:?}", net.dims));
            continue;
        }
        let lattice = &case["lattice"];
        let got = [
            ("fill", fnv(&bytes_f32(&net.fill))),
            ("half", fnv(&bytes_f32(&net.half_y))),
            ("halfX", fnv(&bytes_f32(&net.half_x))),
            ("halfZ", fnv(&bytes_f32(&net.half_z))),
            ("matter", fnv(&net.matter)),
            ("mass", fnv(&bytes_f64(&net.mass))),
        ];
        for (k, h) in got {
            if lattice["hash"][k].as_str().unwrap() == h {
                continue;
            }
            // (the whole arrays where the golden has them: the first cell that differs)
            let full = &lattice["full"][k];
            let detail = if full.is_null() {
                None
            } else {
                match k {
                    "fill" => first_differ(k, &bits32(&net.fill), &bits32(&f32s(full))),
                    "half" => first_differ(k, &bits32(&net.half_y), &bits32(&f32s(full))),
                    "halfX" => first_differ(k, &bits32(&net.half_x), &bits32(&f32s(full))),
                    "halfZ" => first_differ(k, &bits32(&net.half_z), &bits32(&f32s(full))),
                    "matter" => first_differ(k, &net.matter, &u8s(full)),
                    _ => first_differ(k, &net.mass, &f64s(full)),
                }
            };
            let mut detail = detail.map(|d| format!(" ({d})")).unwrap_or_default();
            if k == "mass" {
                let ordered = mass_in_key_order(&net, &table, &rules.density, case["scale"].as_f64().unwrap());
                let same = fnv(&bytes_f64(&ordered)) == lattice["hash"]["mass"].as_str().unwrap();
                detail += if same { "; summed in ascending key order: the oracle's" } else { "; summed in ascending key order: not the oracle's either" };
            }
            problems.push(format!("{name}: {k} differs{detail}"));
        }
    }
    report("lattices read", &problems);
}

#[test]
// (since structure step 2, Session 29: the loads to the bit, each cell's mass to the bit)
fn cases_solve_as_the_oracles() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (mut net, _, table) = net_of(&g, case, &rules);
        let solve = &case["solve"];
        let gives = net.solve(&rules);
        let want: Vec<usize> = i32s(&solve["gives"]).into_iter().map(|c| c as usize).collect();
        if gives != want {
            let at = gives.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(gives.len().min(want.len()));
            problems.push(format!("{name}: {} cells give way against {}, the first difference at {at}", gives.len(), want.len()));
        }
        if net.tipped != tipped_of(&solve["tipped"]) {
            problems.push(format!("{name}: tipped {:?} against {}", net.tipped, solve["tipped"]));
        }
        if solve["state"].is_null() {
            if fnv(&net.state) != solve["stateHash"].as_str().unwrap() {
                problems.push(format!("{name}: state differs (hash)"));
            }
        } else {
            problems.extend(first_differ("state", &net.state, &u8s(&solve["state"])).map(|p| format!("{name}: {p}")));
        }
        if fnv(&bytes_f64(&net.load)) != solve["loadHash"].as_str().unwrap() {
            let detail = if solve["load"].is_null() {
                String::new()
            } else {
                first_differ("load", &bits64(&net.load), &bits64(&f64s(&solve["load"]))).map(|d| format!(" ({d}, bits)")).unwrap_or_default()
            };
            // (the same solve on each cell's mass summed in ascending key order: whether the loads differ by the mass alone)
            net.mass = mass_in_key_order(&net, &table, &rules.density, case["scale"].as_f64().unwrap());
            net.solve(&rules);
            let same = fnv(&bytes_f64(&net.load)) == solve["loadHash"].as_str().unwrap();
            problems.push(format!(
                "{name}: load differs{detail}; {}",
                if same { "with the mass in ascending key order: the oracle's" } else { "with the mass in ascending key order: not the oracle's either" }
            ));
        }
    }
    report("cases solved", &problems);
}

#[test]
// (live since the plan, structure step 1: `seats`, the solve, `needs`, `frees` of the lattice intact; split out since step 4)
fn calibrations_as_the_oracles() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for (name, cal) in g["calibrations"].as_object().unwrap() {
        let object = cal["object"].as_str().unwrap();
        let dims = dims_of(&g, object);
        let mut t = BTreeMap::new();
        for p in i32s(&g["objects"][object]["bricks"]).chunks_exact(2) {
            t.insert(p[0] as u32, p[1]);
        }
        let vol = volume_of(dims, &t);
        let mut net = StructureNet::new(dims);
        net.read_volume(&vol, &rules.density, cal["scale"].as_f64().unwrap());
        net.calibrate_intact(&rules);
        let cells = net.fill.len();
        let (seat, need, free) = calibration_of(cal, cells);
        let got_seat = net.seat.clone().unwrap_or_else(|| vec![0; cells]);
        let got_need = net.need.clone().unwrap_or_else(|| vec![0.0; cells]);
        let got_free = net.free.clone().unwrap_or_else(|| vec![0; cells]);
        problems.extend(first_differ("seat", &got_seat, &seat).map(|p| format!("{name}: {p}")));
        problems.extend(first_differ("need", &bits32(&got_need), &bits32(&need)).map(|p| format!("{name}: {p} (bits)")));
        problems.extend(first_differ("free", &got_free, &free).map(|p| format!("{name}: {p}")));
    }
    report("calibrations", &problems);
}

/// A wave of the port against the golden's: its count, mask, centre and radius to the bit.
fn wave_differs(net: &StructureNet, gives: &[usize], want: &Value) -> Vec<String> {
    let most = usize_of(&want["most"]);
    let w = net.build_wave(gives, most);
    let mut out = Vec::new();
    if w.count != usize_of(&want["count"]) {
        out.push(format!("count {} against {}", w.count, want["count"]));
    }
    if fnv(&w.mask.cells) != want["mask"].as_str().unwrap() {
        out.push("mask differs".into());
    }
    let centre = [0, 1, 2].map(|a| want["centre"][a].as_f64().unwrap());
    if bits64(&w.center_voxels) != bits64(&centre) {
        out.push(format!("centre {:?} against {centre:?}", w.center_voxels));
    }
    let radius = want["radius"].as_f64().unwrap();
    if w.radius_voxels.to_bits() != radius.to_bits() {
        // (the oracle's radius is `Math.hypot`: the same cells' farthest by `js_hypot`, to tell)
        let by_hypot = gives[..w.count]
            .iter()
            .map(|&c| {
                let p = net.center_voxels(c);
                js_hypot(&[p[0] - w.center_voxels[0], p[1] - w.center_voxels[1], p[2] - w.center_voxels[2]])
            })
            .fold(0.0f64, f64::max);
        out.push(format!(
            "radius {:?} against {radius:?} (by js_hypot: {by_hypot:?}, {})",
            w.radius_voxels,
            if by_hypot.to_bits() == radius.to_bits() { "the oracle's" } else { "not the oracle's either" }
        ));
    }
    out
}

#[test]
// (since structure step 3, Session 29: the wave's radius by `js_hypot`, its size the caller's)
fn waves_as_the_oracles() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        if case["wave"].is_null() {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let (net, _, _) = net_of(&g, case, &rules);
        let gives: Vec<usize> = i32s(&case["solve"]["gives"]).into_iter().map(|c| c as usize).collect();
        problems.extend(wave_differs(&net, &gives, &case["wave"]).into_iter().map(|p| format!("{name}: {p}")));
    }
    report("waves", &problems);
}

#[test]
// (since structure steps 2 and 3, Session 29: wave by wave, the bricks of each wave's cells emptied, read and solved again)
fn wave_sequences_as_the_oracles() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        let Some(seq) = case["sequence"].as_array() else { continue };
        let name = case["name"].as_str().unwrap();
        let scale = case["scale"].as_f64().unwrap();
        let cal = case["calibration"].as_str().map(|c| &g["calibrations"][c]);
        let (mut net, mut vol, _) = net_of(&g, case, &rules);
        let mut gives = net.solve(&rules);
        for (w, step) in seq.iter().enumerate() {
            if gives.is_empty() {
                problems.push(format!("{name}: wave {w}: nothing gives way, the oracle went on"));
                break;
            }
            let wave = net.build_wave(&gives, 512);
            let [nx, ny, nz] = net.dims;
            for j in 0..ny {
                for k in 0..nz {
                    for i in 0..nx {
                        if wave.mask.cells[i + nx * (k + nz * j)] == 0 {
                            continue;
                        }
                        for q in 0..8u32 {
                            let (bx, by, bz) = (2 * i as u32 + (q & 1), 2 * j as u32 + ((q >> 1) & 1), 2 * k as u32 + (q >> 2));
                            if (bx * 16) as i32 >= vol.dims.x || (by * 16) as i32 >= vol.dims.y || (bz * 16) as i32 >= vol.dims.z {
                                continue;
                            }
                            vol.set_uniform(BrickKey::new(bx, by, bz), 0);
                        }
                    }
                }
            }
            net = StructureNet::new([vol.dims.x, vol.dims.y, vol.dims.z]);
            net.read_volume(&vol, &rules.density, scale);
            if let Some(cal) = cal {
                let (seat, need, free) = calibration_of(cal, net.fill.len());
                net.seat = Some(seat);
                net.need = Some(need);
                net.free = Some(free);
            }
            gives = net.solve(&rules);
            if vol.solid_count != step["count"].as_u64().unwrap() {
                problems.push(format!("{name}: wave {w}: {} cells left against {}", vol.solid_count, step["count"]));
            }
            if gives.len() != usize_of(&step["gives"]) || fnv(&bytes_gives(&gives)) != step["givesHash"].as_str().unwrap() {
                problems.push(format!("{name}: after wave {w}: {} cells give way against {}", gives.len(), step["gives"]));
                break;
            }
            if net.tipped != tipped_of(&step["tipped"]) {
                problems.push(format!("{name}: after wave {w}: tipped {:?} against {}", net.tipped, step["tipped"]));
            }
            let mut states = [0u64; 4];
            for &x in &net.state {
                states[x as usize] += 1;
            }
            let want_states = [0, 1, 2, 3].map(|i| step["states"][i].as_u64().unwrap());
            if states != want_states {
                problems.push(format!("{name}: after wave {w}: states {states:?} against {want_states:?}"));
            }
            if fnv(&bytes_f64(&net.load)) != step["loadHash"].as_str().unwrap() {
                problems.push(format!("{name}: after wave {w}: load differs"));
            }
            if !step["wave"].is_null() {
                problems.extend(wave_differs(&net, &gives, &step["wave"]).into_iter().map(|p| format!("{name}: wave {}: {p}", w + 1)));
            }
        }
    }
    report("wave sequences", &problems);
}

#[test]
// (since structure step 5, Session 29: strength × the scene's `world.structure.strength`, margin 1.5)
fn rules_are_the_worlds() {
    let Some(g) = golden() else { return };
    let want = rules_of(&g["rules"]);
    let scale = g["structure"]["strength"].as_f64().unwrap();
    let mut problems = Vec::new();
    // (the built-in entries, the oracle's first 37; with its scenes, `test-city`'s palette whole)
    let mut palettes = vec![("built-in", Palette::new(), 37usize)];
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if scenes.is_dir() {
        let loaded = tp_scene::load_scene("test-city", &tp_scene::FsAssetSource::new(scenes)).unwrap();
        let n = g["palette"].as_array().unwrap().len();
        palettes.push(("test-city", loaded.palette, n));
    } else {
        eprintln!("the oracle's scenes not found: `test-city`'s palette skipped");
    }
    for (which, palette, n) in palettes {
        let got = StructureSettings { strength: scale, ..StructureSettings::default() }.rules(&palette);
        for i in 0..n {
            if got.strength[i].to_bits() != want.strength[i].to_bits() {
                problems.push(format!("{which}: strength of {i} {} against {}", got.strength[i], want.strength[i]));
            }
            if got.span[i] != want.span[i] {
                problems.push(format!("{which}: span of {i} {} against {}", got.span[i], want.span[i]));
            }
            if got.density[i].to_bits() != want.density[i].to_bits() {
                problems.push(format!("{which}: density of {i} {} against {}", got.density[i], want.density[i]));
            }
        }
        if got.margin != want.margin {
            problems.push(format!("{which}: margin {} against {}", got.margin, want.margin));
        }
        if got.rests != want.rests || got.no_tip != want.no_tip {
            problems.push(format!("{which}: rests {} / no tip {} against {} / {}", got.rests, got.no_tip, want.rests, want.no_tip));
        }
    }
    report("rules", &problems);
}

#[test]
// (live since the plan, structure step 1: the port's `test-city` volumes are the bricks the golden reads, step 6's objects)
fn test_city_volumes_are_the_goldens() {
    let Some(g) = golden() else { return };
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let loaded = tp_scene::load_scene("test-city", &tp_scene::FsAssetSource::new(scenes)).unwrap();
    let mut built = tp_scene::build_scene_objects(&loaded).unwrap();
    let mut problems = Vec::new();
    for id in ["wall", "slab", "chimney", "building-a"] {
        let Some(o) = built.iter_mut().find(|o| o.id == id) else {
            problems.push(format!("{id}: not built"));
            continue;
        };
        let want = &g["objects"][id];
        let dims = [0, 1, 2].map(|a| want["dims"][a].as_i64().unwrap() as i32);
        if o.dims != dims {
            problems.push(format!("{id}: dims {:?} against {dims:?}", o.dims));
            continue;
        }
        let v = o.materialize();
        let mut got: BTreeMap<u32, i32> = BTreeMap::new();
        for (k, &m) in &v.uniform {
            if m != 0 {
                got.insert(k.0, 4096 * 256 + m as i32);
            }
        }
        for (k, b) in &v.bricks {
            let n = b.cells.iter().filter(|&&c| c != 0).count() as i32;
            let first = b.cells.iter().copied().find(|&c| c != 0).unwrap_or(0) as i32;
            if n > 0 {
                got.insert(k.0, n * 256 + first);
            }
        }
        let want: BTreeMap<u32, i32> = i32s(&want["bricks"]).chunks_exact(2).map(|p| (p[0] as u32, p[1])).collect();
        if got != want {
            let missing = want.keys().filter(|k| !got.contains_key(k)).count();
            let extra = got.keys().filter(|k| !want.contains_key(k)).count();
            let differ: Vec<_> = want.iter().filter(|(k, x)| got.get(k).is_some_and(|y| y != *x)).take(3).collect();
            problems.push(format!(
                "{id}: {} bricks against {}: {missing} missing, {extra} extra, {} differ (the first: {differ:?})",
                got.len(),
                want.len(),
                want.iter().filter(|(k, x)| got.get(k).is_some_and(|y| y != *x)).count()
            ));
        }
    }
    report("test-city volumes", &problems);
}

#[test]
// (since structure step 5, Session 29: the rules the world makes for `test-city` (its `world.structure.strength` 0.17) solve the cases)
fn the_rules_the_world_makes_give_way_as_the_oracles() {
    let Some(g) = golden() else { return };
    let want_rules = rules_of(&g["rules"]);
    // (the world's: its settings, `test-city`'s strength over the oracle's defaults, the scene's palette)
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let palette = if scenes.is_dir() {
        tp_scene::load_scene("test-city", &tp_scene::FsAssetSource::new(scenes)).unwrap().palette
    } else {
        eprintln!("the oracle's scenes not found: the built-in palette");
        Palette::new()
    };
    let world_rules = StructureSettings { strength: g["structure"]["strength"].as_f64().unwrap(), ..StructureSettings::default() }.rules(&palette);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (mut net, _, _) = net_of(&g, case, &want_rules);
        let gives = net.solve(&world_rules);
        let want = usize_of(&case["solve"]["count"]);
        let first = i32s(&case["solve"]["gives"]).into_iter().map(|c| c as usize).collect::<Vec<_>>();
        if gives != first {
            problems.push(format!("{name}: {} cells give way against {want}", gives.len()));
        }
    }
    report("the world's rules", &problems);
}

/// A case's bricks changed in a volume read whole intact (`count` cells of the first matter, or the brick gone), each changed brick's
/// chunk of 64 voxels noted.
fn cut(vol: &mut SparseVolume, case: &Value, dirty: &mut ChunkSet) {
    for p in i32s(&case["changed"]).chunks_exact(2) {
        let key = BrickKey(p[0] as u32);
        let (count, m) = ((p[1] >> 8) as usize, (p[1] & 255) as u8);
        let mut b = Brick::new_zeroed();
        if count > 0 && m != 0 {
            b.cells[..count].fill(m);
        }
        vol.insert_brick(key, b, if m == 0 { 0 } else { count as u32 });
        dirty.insert(key.chunk_key().0);
    }
}

/// The lattice's arrays as they are read, to compare two reads to the bit.
fn read_arrays(net: &StructureNet) -> [Vec<u8>; 6] {
    [
        bytes_f32(&net.fill),
        bytes_f32(&net.half_y),
        bytes_f32(&net.half_x),
        bytes_f32(&net.half_z),
        net.matter.clone(),
        bytes_f64(&net.mass),
    ]
}

#[test]
// (structure step 4, Session 29: the world's reads; the oracle's own check, `tests/structure.test.mjs:163-169`)
fn chunks_read_again_after_a_cut_are_the_whole_read() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    let mut cases = 0;
    for case in g["cases"].as_array().unwrap() {
        if i32s(&case["changed"]).is_empty() {
            continue;
        }
        cases += 1;
        let name = case["name"].as_str().unwrap();
        let object = case["object"].as_str().unwrap();
        let dims = dims_of(&g, object);
        let scale = case["scale"].as_f64().unwrap();
        let intact: BTreeMap<u32, i32> = i32s(&g["objects"][object]["bricks"]).chunks_exact(2).map(|p| (p[0] as u32, p[1])).collect();
        let mut vol = volume_of(dims, &intact);
        // (read by its keys first, as a regional object's: the same lattice as read whole)
        let mut net = StructureNet::new(dims);
        let keys: Vec<u32> = intact.keys().copied().collect();
        let of = |k: u32| intact.get(&k).map_or(0, |&x| x as u32);
        let half = keys.len() / 2;
        net.read_keys(&keys, 0, half, &of, &rules.density, scale);
        net.read_keys(&keys, half, keys.len(), &of, &rules.density, scale);
        let mut whole = StructureNet::new(dims);
        whole.read_volume(&vol, &rules.density, scale);
        if read_arrays(&net) != read_arrays(&whole) {
            problems.push(format!("{name}: read by keys is not the whole read"));
        }
        // (then cut, and its written chunks read again, 3 a call)
        let mut dirty = ChunkSet::default();
        cut(&mut vol, case, &mut dirty);
        let mut calls = 0;
        while !dirty.is_empty() {
            net.read_chunks(&vol, &rules.density, scale, &mut dirty, 3, None);
            calls += 1;
        }
        whole.read_volume(&vol, &rules.density, scale);
        if read_arrays(&net) != read_arrays(&whole) {
            problems.push(format!("{name}: chunks read again ({calls} calls) are not the whole read"));
        }
        if fnv(&bytes_f64(&net.mass)) != case["lattice"]["hash"]["mass"].as_str().unwrap() {
            problems.push(format!("{name}: the mass read by chunks is not the oracle's"));
        }
    }
    assert!(cases > 10, "{cases} cut cases");
    report("chunks read again", &problems);
}

#[test]
// (structure step 4, Session 29: a solve over ticks gives the solve's cells whatever its budget; it yields where the oracle's does)
fn budgeted_solves_are_the_whole_solve() {
    let Some(g) = golden() else { return };
    let rules = rules_of(&g["rules"]);
    let mut problems = Vec::new();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (mut net, _, _) = net_of(&g, case, &rules);
        let want = net.solve(&rules);
        let (state, load, tipped) = (net.state.clone(), bits64(&net.load), net.tipped);
        let [nx, ny, nz] = net.dims;
        let layer = nx * nz;
        for budget in [0, 1, layer, 7 * layer + 3, 32_768] {
            let mut run = net.steps(budget);
            let mut calls = 0;
            let gives = loop {
                calls += 1;
                if let Some(gives) = run.next(&mut net, &rules) {
                    break gives;
                }
            };
            if gives != want || net.state != state || bits64(&net.load) != load || net.tipped != tipped {
                problems.push(format!("{name}: budget {budget}: another solve"));
            }
            // (a layer a yield: each pass's layers, the keeping flood once, then the call that returns)
            if budget <= layer {
                let keep = usize::from(net.free.is_some() || rules.rests);
                let want_calls = 7 * ny - 1 + keep + 1;
                if calls != want_calls {
                    problems.push(format!("{name}: budget {budget}: {calls} calls against {want_calls}"));
                }
            }
        }
    }
    report("budgeted solves", &problems);
}
