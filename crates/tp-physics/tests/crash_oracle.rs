//! A vehicle crash's deformation against the oracle's (phase 31: `dent.ts`, `plastic.ts`, `tear.ts`, `plough.ts`, `berm.ts`), golden
//! `tools/oracle/dump_crash.mjs` (`tests/data/crash/crash-golden.json`). No physics: bodies and a ground built by recipe (the same in
//! the script and here), each job stepped to its end by a count budget. Every test waits for the step of the crash port plan that makes
//! its function (`#[ignore]`); where the port has an analogue today (`campbell_crush_depth`, `break_reach`, `crush_volume_plastic`,
//! `tear_volume`) it is compared for real, elsewhere the golden's shape and invariants are checked and the missing function named.
//!   cargo test --release -p tp-physics --test crash_oracle -- --ignored --test-threads=1

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::{
    CAMPBELL_STIFFNESS, CrushJob, DentJob, DentSize, ObjectFrame, Obstacle, PlasticNet, break_reach, crash_marks, crash_restitution,
    crush_volume_plastic, dent_size, plane_at, tear_volume,
};
use tp_voxel::{BrickKey, Palette, SparseVolume};

fn golden() -> Value {
    serde_json::from_str(include_str!("data/crash/crash-golden.json")).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn v3(v: &Value) -> DVec3 {
    DVec3::new(f(&v[0]), f(&v[1]), f(&v[2]))
}

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

/// A brick against the oracle's signature: its cells' hash, or `u<m>` for a brick of one matter (uniform in either engine).
fn same_brick(want: &str, cells: &[u8; 4096]) -> bool {
    want == fnv(cells) || (cells[0] != 0 && cells.iter().all(|&c| c == cells[0]) && want == format!("u{}", cells[0]))
}

/// The bricks of `v` against the golden's `[[key, hash], ...]`: what differs (at most 4 listed, then a count).
fn bricks_differ(v: &SparseVolume, want: &Value) -> Vec<String> {
    let mut keys: Vec<u32> = v.bricks.keys().map(|k| k.0).chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0)).collect();
    keys.sort_unstable();
    let want: Vec<(u32, &str)> = want.as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap())).collect();
    let mut out = Vec::new();
    if keys.len() != want.len() {
        out.push(format!("{} bricks against {}", keys.len(), want.len()));
    }
    let mut differ = 0;
    for (k, w) in &want {
        let problem = if !keys.contains(k) {
            Some(format!("brick {k} missing"))
        } else if !same_brick(w, &v.brick_data(BrickKey(*k))) {
            Some(format!("brick {k} differs"))
        } else {
            None
        };
        if let Some(p) = problem {
            differ += 1;
            if differ <= 4 {
                out.push(p);
            }
        }
    }
    if differ > 4 {
        out.push(format!("{differ} bricks differ in all"));
    }
    out
}

/// The golden's palette indices, checked against the port's palette (the recipes below write them).
struct Mats {
    steel: u8,
    glass: u8,
    aluminium: u8,
    snow: u8,
    soil: u8,
    stone: u8,
}

fn mats(g: &Value) -> Mats {
    let palette = Palette::new();
    let m = &g["materials"];
    for name in ["steel", "glass", "aluminium", "concrete", "snow", "packed-snow", "soil", "stone"] {
        assert_eq!(palette.material_index(name).unwrap() as u64, m[name].as_u64().unwrap(), "palette index of {name}");
    }
    let at = |n: &str| m[n].as_u64().unwrap() as u8;
    Mats { steel: at("steel"), glass: at("glass"), aluminium: at("aluminium"), snow: at("snow"), soil: at("soil"), stone: at("stone") }
}

/// A volume of `dims` (multiples of 16) whose cell (x, y, z) is `cell`'s, brick by brick (the script's `fill`).
fn build(dims: [i32; 3], cell: &dyn Fn(i32, i32, i32) -> u8) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(dims[0], dims[1], dims[2]));
    for bz in 0..dims[2] / 16 {
        for by in 0..dims[1] / 16 {
            for bx in 0..dims[0] / 16 {
                let mut cells = Box::new([0u8; 4096]);
                for (i, c) in cells.iter_mut().enumerate() {
                    *c = cell(bx * 16 + (i & 15) as i32, by * 16 + ((i >> 4) & 15) as i32, bz * 16 + (i >> 8) as i32);
                }
                v.replace_brick_cells(BrickKey::new(bx as u32, by as u32, bz as u32), cells, None);
            }
        }
    }
    v
}

fn shell(d: [i32; 3], x: i32, y: i32, z: i32) -> bool {
    x < 2 || y < 2 || z < 2 || x >= d[0] - 2 || y >= d[1] - 2 || z >= d[2] - 2
}

/// The script's `RECIPES`: `block` (solid steel 96³), `box` (a steel shell 2 cells thick, 128 × 64 × 160), `cab` (96 × 64 × 128: an
/// aluminium roof (y ≥ 62), a steel shell, a floor (y < 5), an engine block (x 32..64, y < 29, z 92..120), a glass pane (z 84..86,
/// y ≥ 34)).
fn body(name: &str, m: &Mats) -> SparseVolume {
    let (steel, glass, aluminium) = (m.steel, m.glass, m.aluminium);
    match name {
        "block" => build([96, 96, 96], &|_, _, _| steel),
        "box" => build([128, 64, 160], &|x, y, z| if shell([128, 64, 160], x, y, z) { steel } else { 0 }),
        "cab" => build([96, 64, 128], &|x, y, z| {
            if y >= 62 {
                aluminium
            } else if shell([96, 64, 128], x, y, z) || y < 5 || ((32..64).contains(&x) && y < 29 && (92..120).contains(&z)) {
                steel
            } else if (84..86).contains(&z) && y >= 34 {
                glass
            } else {
                0
            }
        }),
        _ => panic!("no body {name}"),
    }
}

/// The script's `probe`: along 9 × 3 lines across the blow's axis, the first cell with matter from the side the blow comes from.
fn probe(v: &SparseVolume, push: DVec3) -> Vec<[i64; 3]> {
    let p = push.abs();
    let a = if p.x >= p.y && p.x >= p.z { 0 } else if p.y >= p.z { 1 } else { 2 };
    let s = if push[a] >= 0.0 { 1 } else { -1 };
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let d = [v.dims.x, v.dims.y, v.dims.z];
    let n = d[a];
    let mut out = Vec::new();
    for i in 0..9 {
        for j in 0..3 {
            let mut q = [0i32; 3];
            q[b] = ((i as f64 + 0.5) * d[b] as f64 / 9.0).floor() as i32;
            q[c] = ((j as f64 + 0.5) * d[c] as f64 / 3.0).floor() as i32;
            let mut k = 0;
            while k < n {
                q[a] = if s > 0 { k } else { n - 1 - k };
                if v.get(q[0], q[1], q[2]) != 0 {
                    break;
                }
                k += 1;
            }
            out.push([q[b] as i64, q[c] as i64, if k < n { k as i64 } else { -1 }]);
        }
    }
    out
}

fn faces_of(want: &Value) -> Vec<[i64; 3]> {
    want.as_array().unwrap().iter().map(|l| [l[0].as_i64().unwrap(), l[1].as_i64().unwrap(), l[2].as_i64().unwrap()]).collect()
}

/// The first line whose face differs: "line (u, v): k cells in (oracle) against k' (port)".
fn faces_differ(got: &[[i64; 3]], want: &[[i64; 3]]) -> Option<String> {
    got.iter().zip(want).find(|(g, w)| g != w).map(|(g, w)| format!("line ({}, {}): face {} cells in (oracle) against {} (port)", w[0], w[1], w[2], g[2]))
}

/// The stub ground's column (i, j): 64 × 96 × 64, snow over soil (y < 40) over stone (y < 16), its top 50 + ((gx >> 4) & 3) +
/// (((gz + 8) >> 5) & 1) in ground voxels; column (2, -1) stone to its top.
fn ground_column(i: i32, j: i32, m: &Mats) -> SparseVolume {
    let (snow, soil, stone) = (m.snow, m.soil, m.stone);
    build([64, 96, 64], &move |x, y, z| {
        let (gx, gz) = (i * 64 + x, j * 64 + z);
        let top = 50 + ((gx >> 4) & 3) + (((gz + 8) >> 5) & 1);
        if (i, j) == (2, -1) {
            return if y <= top { stone } else { 0 };
        }
        if y < 16 {
            stone
        } else if y < 40 {
            soil
        } else if y <= top {
            snow
        } else {
            0
        }
    })
}

/// Problems collected over a test's cases, asserted once at its end (the first 16 shown).
fn report(problems: &[String]) {
    let shown: Vec<&str> = problems.iter().take(16).map(String::as_str).collect();
    let more = if problems.len() > 16 { format!("\n  ... and {} more", problems.len() - 16) } else { String::new() };
    assert!(problems.is_empty(), "{} problem(s):\n  {}{more}", problems.len(), shown.join("\n  "));
}

// ---- step 0: the harness itself (passes today)

#[test]
// (live since the plan: the bodies and the ground the job goldens start from, the recipes checked)
fn bodies_and_ground_rebuilt_as_the_oracles() {
    let g = golden();
    let m = mats(&g);
    let mut problems = Vec::new();
    for name in ["block", "box", "cab"] {
        let v = body(name, &m);
        let want = &g["bodies"][name];
        if v.solid_count != want["count"].as_u64().unwrap() {
            problems.push(format!("{name}: {} cells against {}", v.solid_count, want["count"]));
        }
        problems.extend(bricks_differ(&v, &want["bricks"]).into_iter().map(|p| format!("{name}: {p}")));
    }
    for (key, want) in g["ground"]["bricks"].as_object().unwrap() {
        let (i, j) = key.split_once(',').unwrap();
        let v = ground_column(i.parse().unwrap(), j.parse().unwrap(), &m);
        problems.extend(bricks_differ(&v, want).into_iter().map(|p| format!("ground column {key}: {p}")));
    }
    report(&problems);
}

// ---- step 1: the scalars

#[test]
// (since crash step 1, Session 29: `dentSize`, Campbell's depth scaled by the mass, its radius and zone)
fn dent_size_as_the_oracles() {
    let g = golden();
    let s = &g["scalars"];
    assert_eq!(f(&s["crushStiffness"]), CAMPBELL_STIFFNESS, "Campbell's stiffness");
    let energies: Vec<f64> = s["energies"].as_array().unwrap().iter().map(f).collect();
    let masses: Vec<f64> = s["masses"].as_array().unwrap().iter().map(f).collect();
    let mut problems = Vec::new();
    for (k, &mass) in masses.iter().enumerate() {
        for (i, &e) in energies.iter().enumerate() {
            let want = [0, 1, 2].map(|a| f(&s["dentSize"][i][k][a]).to_bits());
            let got = dent_size(e, mass);
            if [got.depth, got.radius, got.zone].map(f64::to_bits) != want {
                problems.push(format!("size of {e} J into {mass} kg: {} (oracle) against {got:?} (port)", s["dentSize"][i][k]));
            }
        }
    }
    report(&problems);
}

#[test]
// (since crash step 1, Session 29: 0.15 + 0.12 sqrt(E / 1000), 2 m at most)
fn break_reach_as_the_oracles() {
    let g = golden();
    let s = &g["scalars"];
    let mut problems = Vec::new();
    for (e, want) in s["energies"].as_array().unwrap().iter().zip(s["breakReach"].as_array().unwrap()) {
        let (e, want) = (f(e), f(want));
        if break_reach(e) != want {
            problems.push(format!("reach of {e} J: {want} m (oracle) against {} (port)", break_reach(e)));
        }
    }
    report(&problems);
}

#[test]
// (since crash step 1, Session 29: `crashMarks` by `js_cbrt`, `crashRestitution` by `js_exp`)
fn crash_marks_and_restitution_as_the_oracles() {
    let g = golden();
    let s = &g["scalars"];
    let mut problems = Vec::new();
    for (e, want) in s["energies"].as_array().unwrap().iter().zip(s["crashMarks"].as_array().unwrap()) {
        let (ground, dent) = crash_marks(f(e));
        if ground != f(&want[0]) || dent != f(&want[1]) {
            problems.push(format!("marks of {} J: {want} (oracle) against [{ground}, {dent}] (port)", f(e)));
        }
    }
    for (v, want) in s["speeds"].as_array().unwrap().iter().zip(s["crashRestitution"].as_array().unwrap()) {
        if crash_restitution(f(v)) != f(want) {
            problems.push(format!("restitution at {} m/s: {} (oracle) against {} (port)", f(v), f(want), crash_restitution(f(v))));
        }
    }
    report(&problems);
}

#[test]
// (since crash step 1, Session 29: V8's `Math.pow`, `atan2`, `cbrt`, `exp` and `hypot` as `tp_math`'s twins compute them)
fn js_math_as_rusts() {
    let g = golden();
    let m = &g["math"];
    let count = |name: &str, rust: &dyn Fn(&[f64]) -> f64| -> (usize, usize, Option<String>) {
        let rows = m[name].as_array().unwrap();
        let mut bad = 0;
        let mut first = None;
        for r in rows {
            let r: Vec<f64> = r.as_array().unwrap().iter().map(f).collect();
            let (args, want) = r.split_at(r.len() - 1);
            let got = rust(args);
            if got.to_bits() != want[0].to_bits() {
                bad += 1;
                first.get_or_insert_with(|| format!("{name}{args:?}: {} (V8) against {got} (Rust)", want[0]));
            }
        }
        (bad, rows.len(), first)
    };
    let families: [(&str, &dyn Fn(&[f64]) -> f64); 9] = [
        ("pow15", &|a: &[f64]| tp_math::js_pow(a[0], 1.5)),
        ("pow2", &|a: &[f64]| a[0] * a[0]),
        ("atan2", &|a: &[f64]| tp_math::js_atan2(a[0], a[1])),
        ("cbrt", &|a: &[f64]| tp_math::js_cbrt(a[0])),
        ("exp", &|a: &[f64]| tp_math::js_exp(a[0])),
        ("hypot2", &|a: &[f64]| tp_math::hypot2(a[0], a[1])),
        ("hypot3", &|a: &[f64]| tp_math::hypot3(a[0], a[1], a[2])),
        ("hypot2", &|a: &[f64]| tp_math::js_hypot(&[a[0], a[1]])),
        ("hypot3", &|a: &[f64]| tp_math::js_hypot(&[a[0], a[1], a[2]])),
    ];
    let mut problems = Vec::new();
    for (name, rust) in families {
        let (bad, all, first) = count(name, rust);
        if bad > 0 {
            problems.push(format!("{name}: {bad} of {all} differ, first {}", first.unwrap()));
        }
    }
    report(&problems);
}

// ---- step 3: the plastic network and its plane

#[test]
// (since crash step 3, Session 29: `planeAt` to the bit for 64 planes, each body's `fill` (f32), `PlasticNet::plane`'s depth for 96 blows)
fn plastic_nets_as_the_oracles() {
    let g = golden();
    let m = mats(&g);
    let mut problems = Vec::new();
    let a3 = |v: &Value| [f(&v[0]), f(&v[1]), f(&v[2])];
    for (k, p) in g["planeAt"].as_array().unwrap().iter().enumerate() {
        let got = plane_at(a3(&p[0]), a3(&p[1]), p[2].as_u64().unwrap() as usize, f(&p[3]), f(&p[4]), f(&p[5]), f(&p[6]));
        if got.to_bits() != f(&p[7]).to_bits() {
            problems.push(format!("planeAt {k}: {got} against {}", p[7]));
        }
    }
    assert_eq!(g["lattice"].as_u64(), Some(32));
    let mut nets = std::collections::HashMap::new();
    for name in ["block", "box", "cab"] {
        let v = body(name, &m);
        let net = PlasticNet::new(&v, [v.dims.x, v.dims.y, v.dims.z]);
        let want = &g["nets"]["fill"][name];
        let n: Vec<usize> = want["n"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let fill: Vec<u32> = want["fill"].as_array().unwrap().iter().map(|x| (f(x) as f32).to_bits()).collect();
        if net.n.to_vec() != n || net.fill.iter().map(|x| x.to_bits()).collect::<Vec<_>>() != fill {
            problems.push(format!("{name}'s fill differs"));
        }
        nets.insert(name, net);
    }
    for (k, b) in g["nets"]["planes"].as_array().unwrap().iter().enumerate() {
        let net = &nets[b["body"].as_str().unwrap()];
        let foot: Option<Vec<u8>> = b["foot"].as_array().map(|f| f.iter().map(|x| x.as_u64().unwrap() as u8).collect());
        let got = net.plane(b["a"].as_u64().unwrap() as usize, a3(&b["P"]), a3(&b["nrm"]), f(&b["energy"]), foot.as_deref(), None);
        if got.to_bits() != f(&b["depth"]).to_bits() {
            problems.push(format!("blow {k} ({}): depth {got} against {}", b["body"], b["depth"]));
        }
    }
    report(&problems);
}

// ---- step 2: DentJob

#[test]
// (since crash step 2, Session 29: `DentJob`, an inverse map by 4³ blocks from the bricks as they were, its writes made between calls;
// stepped at 32 000 cells a call (the oracle's trace) and at 4 096: the same end)
fn dents_as_the_oracles() {
    let g = golden();
    let m = mats(&g);
    let mut problems = Vec::new();
    for c in g["dents"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let size = &c["size"];
        let size = DentSize { depth: f(&size["depth"]), radius: f(&size["radius"]), zone: f(&size["zone"]) };
        for budget in [32_000usize, 4096] {
            let mut v = body(c["body"].as_str().unwrap(), &m);
            let push = v3(&c["push"]);
            let mut job = DentJob::new([v.dims.x, v.dims.y, v.dims.z], v3(&c["point"]), push, size);
            let mut trace: Vec<[u64; 3]> = Vec::new();
            while !job.done() {
                let writes = job.step(&v, budget);
                trace.push([writes.len() as u64, job.changed as u64, 0]);
                for (k, cells) in writes {
                    v.replace_brick_cells(k, cells, None);
                }
            }
            let at = format!("{name} (budget {budget})");
            if budget == 32_000 {
                let want: Vec<[u64; 3]> =
                    c["trace"].as_array().unwrap().iter().map(|t| [0, 1, 2].map(|a| t[a].as_f64().unwrap() as u64)).collect();
                if trace != want {
                    let first = trace.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(trace.len().min(want.len()));
                    problems.push(format!("{at}: its trace differs from call {first} ({} calls against {})", trace.len(), want.len()));
                }
            }
            if job.changed as u64 != c["changed"].as_u64().unwrap() || v.solid_count != c["count"].as_u64().unwrap() {
                problems.push(format!("{at}: {} changed, {} cells after, against {} and {}", job.changed, v.solid_count, c["changed"], c["count"]));
            }
            if let Some(p) = faces_differ(&probe(&v, push), &faces_of(&c["faces"])) {
                problems.push(format!("{at}: {p}"));
            }
            problems.extend(bricks_differ(&v, &c["bricks"]).into_iter().take(1).map(|p| format!("{at}: {p}")));
        }
    }
    report(&problems);
}

// ---- steps 3 and 4: CrushJob

/// A volume of `dims` voxels from the golden's `[[key, hash or u<m>], ...]` where every brick is uniform (`u<m>`).
fn uniform_body(dims: &Value, bricks: &Value) -> SparseVolume {
    let d = [0, 1, 2].map(|a| dims[a].as_u64().unwrap() as i32);
    let mut v = SparseVolume::new(IVec3::new(d[0], d[1], d[2]));
    for b in bricks.as_array().unwrap() {
        let sig = b[1].as_str().unwrap();
        let m: u8 = sig.strip_prefix('u').expect("an obstacle of uniform bricks").parse().unwrap();
        v.replace_brick_cells(BrickKey(b[0].as_u64().unwrap() as u32), Box::new([m; 4096]), None);
    }
    v
}

#[test]
// (since crash steps 3 and 4, Session 29: `CrushJob`, its plane, its lines packed and folded, a solid block's `DentJob`, an
// obstacle's shape; stepped at 32 000 a call (the oracle's trace, its `travel`) and at 9 000: the same end)
fn crushes_as_the_oracles() {
    let g = golden();
    let m = mats(&g);
    let mut problems = Vec::new();
    let q4 = |v: &Value| [0, 1, 2, 3].map(|a| f(&v[a]));
    for c in g["crushes"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let size = &c["size"];
        let size = DentSize { depth: f(&size["depth"]), radius: f(&size["radius"]), zone: f(&size["zone"]) };
        let frame = ObjectFrame { position: v3(&c["position"]), rotation: q4(&c["rotation"]) };
        let foot = c["foot"].as_array().map(|f| [0, 1].map(|k| [0, 1, 2].map(|a| self::f(&f[k][a]))));
        let obstacle_volume = c["obstacle"].as_object().map(|o| uniform_body(&o["dims"], &o["bricks"]));
        let obstacle = obstacle_volume.as_ref().map(|v| Obstacle {
            volume: v,
            frame: ObjectFrame { position: v3(&c["obstacle"]["position"]), rotation: [0.0, 0.0, 0.0, 1.0] },
        });
        for budget in [32_000usize, 9000] {
            let mut v = body(c["body"].as_str().unwrap(), &m);
            let dims = [v.dims.x, v.dims.y, v.dims.z];
            let mut net = PlasticNet::new(&v, dims);
            let push = v3(&c["push"]);
            let mut job = CrushJob::new(v3(&c["point"]), push, f(&c["energy"]), foot, size);
            let mut trace: Vec<[f64; 3]> = Vec::new();
            while !job.done() {
                let writes = job.step(&v, &frame, &net, obstacle.as_ref(), budget);
                let keys: Vec<BrickKey> = writes.iter().map(|w| w.0).collect();
                let n = writes.len();
                for (k, cells) in writes {
                    v.replace_brick_cells(k, cells, None);
                }
                if n > 0 {
                    net.refresh(&v, keys);
                }
                trace.push([n as f64, job.changed as f64, job.travel()]);
            }
            let at = format!("{name} (budget {budget})");
            let (depth, axis, cols, range) = job.plan();
            if depth.to_bits() != f(&c["depth"]).to_bits() || axis as u64 != c["a"].as_u64().unwrap() || cols as u64 != c["cols"].as_u64().unwrap() {
                problems.push(format!("{at}: plane {depth} axis {axis} {cols} columns against {} {} {}", c["depth"], c["a"], c["cols"]));
            }
            if range.map(i64::from).to_vec() != c["range"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect::<Vec<_>>() {
                problems.push(format!("{at}: its lines' range {range:?} against {}", c["range"]));
            }
            if budget == 32_000 {
                let want: Vec<[f64; 3]> = c["trace"].as_array().unwrap().iter().map(|t| [0, 1, 2].map(|a| f(&t[a]))).collect();
                if trace.iter().map(|t| t.map(f64::to_bits)).ne(want.iter().map(|t| t.map(f64::to_bits))) {
                    let first = trace.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(trace.len().min(want.len()));
                    problems.push(format!("{at}: its trace differs from call {first} ({} calls against {})", trace.len(), want.len()));
                }
                if job.travel().to_bits() != f(&c["travel"]).to_bits() || u64::from(job.lines()) != c["lines"].as_u64().unwrap() {
                    problems.push(format!("{at}: travel {} over {} lines against {} {}", job.travel(), job.lines(), c["travel"], c["lines"]));
                }
            }
            let counts = [job.solid as u64, job.changed as u64, job.lost as u64, job.folded as u64];
            let want = [c["solid"].as_bool().unwrap() as u64, c["changed"].as_u64().unwrap(), c["lost"].as_u64().unwrap(), c["folded"].as_u64().unwrap()];
            if counts != want {
                problems.push(format!("{at}: solid, changed, lost, folded {counts:?} against {want:?}"));
            }
            if v.solid_count != c["count"].as_u64().unwrap() {
                problems.push(format!("{at}: {} cells after against {}", v.solid_count, c["count"]));
            }
            if let Some(p) = faces_differ(&probe(&v, push), &faces_of(&c["faces"])) {
                problems.push(format!("{at}: {p}"));
            }
            problems.extend(bricks_differ(&v, &c["bricks"]).into_iter().take(1).map(|p| format!("{at}: {p}")));
            let fill: Vec<u32> = c["fill"].as_array().unwrap().iter().map(|x| (f(x) as f32).to_bits()).collect();
            if net.fill.iter().map(|x| x.to_bits()).collect::<Vec<_>>() != fill {
                problems.push(format!("{at}: the net's fill after differs"));
            }
        }
    }
    report(&problems);
}

#[test]
#[ignore = "until crash step 5: world.rs dents into the body (the oracle's push, -moving / |moving|) at the contact, not out of it"]
fn a_head_on_crash_dents_the_front_as_world_rs_asks() {
    let g = golden();
    let m = mats(&g);
    let palette = Palette::new();
    // (a car going +z into a wall at 15 m/s, as `world.rs` and `vehicles.rs:detect_vehicle_crashes` give it: `normal` = dv / |dv| = -z,
    // the dent's point the centre of mass - normal 0.5 m, its direction `-normal` (+z), its reach 0.65 m; the body the golden's `box`,
    // its centre at (0.64, 0.32, 0.8), its front face at z = 1.6 m. The oracle's push for it: -moving / |moving| = -z)
    let energy = 0.5 * 1300.0 * 15.0 * 15.0;
    let normal = DVec3::NEG_Z;
    let centre = DVec3::new(0.64, 0.32, 0.8);
    let mut as_world = body("box", &m);
    let res = crush_volume_plastic(&mut as_world, centre - normal * 0.5, -normal, 0.65, energy, &palette);
    let mut as_oracle = body("box", &m);
    let oracle_push = crush_volume_plastic(&mut as_oracle, centre - normal * 0.5, normal, 0.65, energy, &palette);
    let face = |v: &SparseVolume| probe(v, DVec3::NEG_Z).iter().find(|l| l[0] == 64 && l[1] == 32).unwrap()[2];
    assert!(
        res.voxels_moved > 0 && face(&as_world) > 0,
        "world.rs's push moves {} cells, the front at (64, 32) {} cells in; the oracle's push (-z) from the same point moves {}, the front {} in",
        res.voxels_moved,
        face(&as_world),
        oracle_push.voxels_moved,
        face(&as_oracle)
    );
}

// ---- step 6: TearJob

#[test]
#[ignore = "until crash step 6: TearJob (a can's rim and bottom cut, the piece inside it torn off)"]
fn tears_as_the_oracles() {
    let g = golden();
    let m = mats(&g);
    let palette = Palette::new();
    // (the port's analogue: `tear_volume`, a jagged ball of the tearing matters around the point, given the oracle's radius and seed)
    let mut problems = Vec::new();
    for c in g["tears"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let mut v = body(c["body"].as_str().unwrap(), &m);
        let removed = tear_volume(&mut v, v3(&c["point"]), f(&c["radius"]), c["seed"].as_u64().unwrap() as u32, &palette);
        if v.solid_count != c["count"].as_u64().unwrap() {
            problems.push(format!("{name}: {} cells after (oracle: {} cut, {} torn off) against {} (port: {removed} removed)", c["count"], c["cut"], c["pieceCells"], v.solid_count));
        }
        if let Some(p) = faces_differ(&probe(&v, v3(&c["push"])), &faces_of(&c["faces"])) {
            problems.push(format!("{name}: {p}"));
        }
        problems.extend(bricks_differ(&v, &c["bricks"]).into_iter().take(1).map(|p| format!("{name}: {p}")));
    }
    report(&problems);
}

// ---- step 7: FlattenJob

#[test]
#[ignore = "until crash step 7: FlattenJob (brick columns pressed toward their floor, flatAt over the lattice)"]
fn flattens_as_the_oracles() {
    let g = golden();
    // (the port has no `FlattenJob`: the golden's shape and its invariant, nothing lost. Step 7 rebuilds the body, presses the brick
    // columns `press` ([bx, bz, limit]: 0 to the track's height, else to `limit` voxels; `pressed` what `press` answered), steps the job
    // to its end and compares `changed`, `faces`, `bricks` and `flatAt` ([x, z, height] as f32 arithmetic gives it))
    for c in g["flattens"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        assert_eq!(c["count"], g["bodies"][c["body"].as_str().unwrap()]["count"], "{name}: nothing lost");
        assert!(c["changed"].as_u64().unwrap() > 0, "{name}: cells moved");
        assert_eq!(c["press"].as_array().unwrap().len(), c["pressed"].as_array().unwrap().len());
        assert!(!c["flatAt"].as_array().unwrap().is_empty());
    }
}

// ---- step 8: ploughGround

#[test]
#[ignore = "until crash step 8: plough_ground (a hull box's furrow over the ground's columns, its matter laid or thrown)"]
fn ploughs_as_the_oracles() {
    let g = golden();
    // (the port's `plough_furrow_in_volume` carves a segment's furrow in one volume, with a width, a depth and a berm share: no box,
    // no columns, nothing thrown, no budget; no analogue to compare. The golden's shape and its invariant: every carved cell laid or
    // thrown. Step 8 rebuilds the ground (`ground_column`, origin `ground.origin`), ploughs `calls[i].centers` with each box's `q`,
    // `half`, `v` and `budget` a call, and compares each call's counts, `kg`, `boxes`, the throws' hash, then `changed` (the bricks
    // that differ from the ground before: [column, key, hash or 0 emptied]))
    for c in g["ploughs"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let calls = c["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 10, "{name}");
        let mut carved = 0;
        for call in calls {
            let n = |k: &str| call[k].as_u64().unwrap();
            assert_eq!(n("laid") + n("thrown"), n("carved"), "{name}: carved cells laid or thrown");
            assert_eq!(call["centers"].as_array().unwrap().len(), c["boxes"].as_array().unwrap().len());
            carved += n("carved");
        }
        assert!(carved > 0 && !c["changed"].as_array().unwrap().is_empty(), "{name}: a furrow");
    }
}

// ---- step 9: BermJob

#[test]
#[ignore = "until crash step 9: BermJob (a crater's rim berm laid around it on the ground's columns)"]
fn berms_as_the_oracles() {
    let g = golden();
    // (the port has no `BermJob` (its craters are `tp_scene::craters::Craters`, ported): the golden's shape. Step 9 rebuilds the ground,
    // adds `crater` to a `Craters` (floor 0), steps a job of `cells` cells of `matter` with `way` by `budget` work units a call, and
    // compares `trace` ([bricks written, laid, lost] a call), `laid`, `lost`, `box`, `most` and `changed`)
    for c in g["berms"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let laid = c["laid"].as_u64().unwrap();
        let lost = c["lost"].as_u64().unwrap();
        assert!(laid > 0, "{name}: laid");
        assert!(laid + lost <= c["cells"].as_u64().unwrap() + 4096, "{name}: about its cells");
        let last = c["trace"].as_array().unwrap().last().unwrap().clone();
        assert_eq!((last[1].as_u64().unwrap(), last[2].as_u64().unwrap()), (laid, lost), "{name}: its trace ends on its counts");
    }
    assert!(g["berms"].as_array().unwrap().iter().any(|c| c["lost"].as_u64().unwrap() > 0), "a ring leaving the ground");
}
