//! The granular matter as the oracle's (`granular.ts`), golden `tools/oracle/dump_granular.mjs` (`tests/data/granular/`), run with
//! neither physics nor terrain: its tables and `pieceSide`; single checks (`Granular.check` once, on a steel landscape inside a static
//! object, its `ObjectSpace`); relaxations of matter written or dug in a static object, step after step, the grains dropped where they
//! start (the relaxation alone) or flown and laid again; `scatter`, `clods` and `rubble`. What is still ignored names its step of the
//! granular port plan (`docs/plans/physics-port.md`); the tests that name a fault of the port's own code are `fault_*`.

use std::path::Path;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::granular::{Grain, Granular, GranularTable, MAX_GRAINS};
use tp_physics::granular_throw::{Entry, GrainBlast, GrainParent, Thrown, clods, piece_side, rubble, scatter};
use tp_physics::{GrainWorld, ObjectFrame, ObjectId, Space};
use tp_voxel::{Palette, SparseVolume};

fn golden() -> Option<Value> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/granular/granular-golden.json");
    if !p.is_file() {
        eprintln!("{} not found (node tools/oracle/dump_granular.mjs): skipped", p.display());
        return None;
    }
    Some(serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
}

/// The port's palette entry of each of the oracle's (by id).
fn entries(golden: &Value, palette: &Palette) -> Vec<u8> {
    golden["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| palette.material_index(id.as_str().unwrap()).unwrap_or_else(|_| panic!("{id} not in the port's palette")))
        .collect()
}

fn port_matter(palette: &Palette, id: &str) -> u8 {
    if id == "air" { 0 } else { palette.material_index(id).unwrap() }
}

fn i3(v: &Value) -> [i32; 3] {
    [0, 1, 2].map(|a| v[a].as_i64().unwrap() as i32)
}

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

/// The design of a case: boxes [x0, y0, z0, x1, y1, z1, matter), later ones over earlier ones.
fn volume_of(palette: &Palette, dims: [i32; 3], base: &Value) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::from_array(dims));
    for b in base.as_array().unwrap() {
        let m = port_matter(palette, b[6].as_str().unwrap());
        for y in b[1].as_i64().unwrap() as i32..b[4].as_i64().unwrap() as i32 {
            for z in b[2].as_i64().unwrap() as i32..b[5].as_i64().unwrap() as i32 {
                for x in b[0].as_i64().unwrap() as i32..b[3].as_i64().unwrap() as i32 {
                    v.set(x, y, z, m);
                }
            }
        }
    }
    v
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

/// The oracle's bricks at a checkpoint: those of step 0, those changed since over them (`'0'`: gone).
fn bricks_at(states: &[Value], k: usize) -> Vec<(u32, String)> {
    let mut all: std::collections::BTreeMap<u32, String> = states[0]["bricks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string()))
        .collect();
    if k > 0 {
        for b in states[k]["changed"].as_array().unwrap() {
            let (key, sig) = (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap());
            if sig == "0" {
                all.remove(&key);
            } else {
                all.insert(key, sig.to_string());
            }
        }
    }
    all.into_iter().collect()
}

fn bricks_differ(v: &SparseVolume, want: &[(u32, String)]) -> Vec<String> {
    let mut keys: Vec<u32> = v.bricks.keys().map(|k| k.0).chain(v.uniform.iter().filter(|(_, m)| **m != 0).map(|(k, _)| k.0)).collect();
    keys.sort_unstable();
    let mut out = Vec::new();
    for k in &keys {
        if !want.iter().any(|(w, _)| w == k) && v.brick_data(tp_voxel::BrickKey(*k)).iter().any(|&c| c != 0) {
            out.push(format!("brick {k} not the oracle's"));
        }
    }
    for (k, w) in want {
        if !keys.contains(k) {
            out.push(format!("brick {k} missing"));
        } else if !same_brick(w, &v.brick_data(tp_voxel::BrickKey(*k))) {
            out.push(format!("brick {k} differs"));
        }
    }
    out
}

/// The matter by id the volume holds (air aside), as the golden's `counts`.
fn counts(v: &mut SparseVolume, palette: &Palette) -> std::collections::BTreeMap<String, u64> {
    let h = v.histogram();
    (1..256).filter(|&m| h[m] > 0).map(|m| (palette.material(m as u8).unwrap().id.clone(), h[m])).collect()
}

fn want_counts(c: &Value) -> std::collections::BTreeMap<String, u64> {
    c.as_object().unwrap().iter().map(|(k, n)| (k.clone(), n.as_u64().unwrap())).collect()
}

/// The tables by palette entry (`fillTables`): the repose slope as its `Float32Array` holds it, ledge, span, loose matter, piece,
/// kept matter, soft, moves; `pieceSide` over bases and counts.
#[test]
fn tables_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let to_port = entries(&golden, &palette);
    let t = GranularTable::from_palette(&palette);
    let mut problems = Vec::new();
    for e in golden["tables"].as_array().unwrap() {
        let id = e["id"].as_str().unwrap();
        let i = e["i"].as_u64().unwrap() as usize;
        let p = to_port[i] as usize;
        if p != i {
            problems.push(format!("{id}: entry {p} in the port, {i} in the oracle"));
        }
        let repose = e["repose"].as_f64().unwrap() as f32;
        if t.repose[p].to_bits() != repose.to_bits() {
            problems.push(format!("{id}: repose {} against {repose}", t.repose[p]));
        }
        let ints = [
            ("overhang", t.overhang[p] as i64),
            ("span", t.span[p] as i64),
            ("loose", to_port.iter().position(|&q| q == t.loose[p]).map_or(-1, |q| q as i64)),
            ("piece", t.piece[p] as i64),
            ("kept", to_port.iter().position(|&q| q == t.kept[p]).map_or(-1, |q| q as i64)),
            ("soft", t.soft[p] as i64),
            ("moves", t.moves[p] as i64),
        ];
        for (name, got) in ints {
            if got != e[name].as_i64().unwrap() {
                problems.push(format!("{id}: {name} {got} against {}", e[name]));
            }
        }
        if t.is_granular(p as u8) != e["granular"].as_bool().unwrap() || t.falls_whole(p as u8) != e["fallsWhole"].as_bool().unwrap() {
            problems.push(format!("{id}: granular / falls whole differ"));
        }
    }
    for s in golden["pieceSides"].as_array().unwrap() {
        let side = piece_side(s[0].as_u64().unwrap() as u8, s[1].as_f64().unwrap() as usize);
        if side as u64 != s[2].as_u64().unwrap() {
            problems.push(format!("pieceSide {side} against {s}"));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// The golden's object alone in its world, unrotated at the origin (`ObjectSpace`, air all around), and the grains it loses.
struct Bed {
    vol: SparseVolume,
    spawns: Vec<Grain>,
    /// Whether the grains fly (else they are recorded only).
    flight: bool,
}

/// Its space (it is alone: any id).
fn here() -> Space {
    Some(ObjectId::default())
}

impl GrainWorld for Bed {
    fn get(&mut self, _: Space, x: i32, y: i32, z: i32) -> u8 {
        self.vol.get(x, y, z)
    }
    fn matter(&mut self, _: Space, x: i32, y: i32, z: i32) -> u8 {
        self.vol.get(x, y, z)
    }
    fn set(&mut self, _: Space, x: i32, y: i32, z: i32, m: u8) -> bool {
        let d = self.vol.dims;
        if x < 0 || y < 0 || z < 0 || x >= d.x || y >= d.y || z >= d.z || self.vol.get(x, y, z) == m {
            return false;
        }
        self.vol.set(x, y, z, m);
        true
    }
    fn world(&self, _: Space, x: f64, y: f64, z: f64) -> DVec3 {
        DVec3::new((x + 0.5) * 0.01, (y + 0.5) * 0.01, (z + 0.5) * 0.01)
    }
    fn spawned(&mut self, g: &Grain) -> bool {
        self.spawns.push(g.clone());
        self.flight
    }
}

/// The single checks (`Granular.check` once, at `pass`) of the granular matters, or of the cohesive ones: what each returns, the cells it
/// changes, the grains it spawns.
fn single_checks(cohesive: bool) {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let to_port = entries(&golden, &palette);
    let table = GranularTable::from_palette(&palette);
    let mut problems = Vec::new();
    let mut cases = 0;
    for c in golden["singles"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        if table.is_granular(to_port[c["matter"].as_u64().unwrap() as usize]) == cohesive {
            continue;
        }
        cases += 1;
        let dims = i3(&c["dims"]);
        let before = volume_of(&palette, dims, &c["base"]);
        let mut bed = Bed { vol: before.clone(), spawns: Vec::new(), flight: false };
        let mut g = Granular::new(&palette);
        g.relaxation.pass = c["pass"].as_u64().unwrap();
        if let Some(k) = c["calm"].as_array() {
            g.relaxation.calm(v3(&k[0]), k[1].as_f64().unwrap(), k[2].as_u64().unwrap());
        }
        let at = i3(&c["at"]);
        let moved = g.check(&mut bed, here(), at[0], at[1], at[2], 0);
        if moved != c["moved"].as_bool().unwrap() {
            problems.push(format!("{name}: moved {moved}"));
        }
        let mut changed = Vec::new();
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let (a, b) = (before.get(x, y, z), bed.vol.get(x, y, z));
                    if a != b {
                        changed.push([x, y, z, a as i32, b as i32]);
                    }
                }
            }
        }
        changed.sort_unstable();
        let mut want: Vec<[i32; 5]> = c["changed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let a = [0, 1, 2, 3, 4].map(|k| e[k].as_i64().unwrap() as i32);
                [a[0], a[1], a[2], to_port[a[3] as usize] as i32, to_port[a[4] as usize] as i32]
            })
            .collect();
        want.sort_unstable();
        if changed != want {
            problems.push(format!("{name}: changed {changed:?} against {want:?}"));
        }
        let spawned = c["spawned"].as_array().unwrap();
        if bed.spawns.len() != spawned.len() {
            problems.push(format!("{name}: {} grains spawned against {}", bed.spawns.len(), spawned.len()));
            continue;
        }
        for (k, (got, s)) in bed.spawns.iter().zip(spawned).enumerate() {
            let ms: Vec<u8> = s["ms"].as_array().map(|a| a.iter().map(|m| to_port[m.as_u64().unwrap() as usize]).collect()).unwrap_or_default();
            if got.p0 != v3(&s["p"])
                || got.v0 != v3(&s["v"])
                || got.material != to_port[s["m"].as_u64().unwrap() as usize]
                || got.count as u64 != s["n"].as_u64().unwrap()
                || got.matters != ms
                || got.piece as u64 != s["piece"].as_u64().unwrap()
            {
                problems.push(format!("{name}: grain {k} {:?} {:?} m{} n{} against {s}", got.p0, got.v0, got.material, got.count));
            }
        }
    }
    assert!(cases >= 10);
    assert!(problems.is_empty(), "{} of the single checks differ: {problems:#?}", problems.len());
}

#[test]
fn single_sand_checks_as_the_oracles() {
    single_checks(false);
}

#[test]
fn single_cohesive_checks_as_the_oracles() {
    single_checks(true);
}

/// The relaxation alone (the grains spawned dropped where they start) of matter written or dug in a static object, step after step to the
/// step the oracle rests at: the cells queued before each pass, in their order; after each step the queues and the cells moved; at the
/// checkpoints the counts by matter and the bricks; every grain spawned, to the bit.
#[test]
fn relaxations_alone_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let mut problems = Vec::new();
    for c in golden["relaxations"].as_array().unwrap() {
        if !c["flight"].as_bool().unwrap() {
            relaxation(c, &palette, &mut problems);
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// A relaxation of the golden, compared step after step; the first difference of each kind noted.
fn relaxation(c: &Value, palette: &Palette, problems: &mut Vec<String>) {
    let name = format!("{}{}", c["name"].as_str().unwrap(), if c["flight"].as_bool().unwrap() { " (flight)" } else { "" });
    let mut bed = Bed { vol: volume_of(palette, i3(&c["dims"]), &c["base"]), spawns: Vec::new(), flight: c["flight"].as_bool().unwrap() };
    let mut g = Granular::new(palette);
    // (the edits as the oracle's `setVoxel`s: y, then z, then x; a cell already of that matter no edit)
    let mut written = 0;
    for b in c["edits"].as_array().unwrap() {
        let m = port_matter(palette, b[6].as_str().unwrap());
        let [x0, y0, z0, x1, y1, z1] = [0, 1, 2, 3, 4, 5].map(|k| b[k].as_i64().unwrap() as i32);
        for y in y0..y1 {
            for z in z0..z1 {
                for x in x0..x1 {
                    if bed.set(here(), x, y, z, m) {
                        g.relaxation.edit(here(), IVec3::new(x, y, z));
                        written += 1;
                    }
                }
            }
        }
    }
    assert_eq!(written, c["edited"].as_u64().unwrap(), "{name}: the edits");
    let states = c["states"].as_array().unwrap();
    assert!(bricks_differ(&bed.vol, &bricks_at(states, 0)).is_empty(), "{name}: not the oracle's at step 0");
    let mut passes = c["passes"].as_array().unwrap().iter();
    let mut state = 1;
    for (i, line) in c["series"].as_array().unwrap().iter().enumerate() {
        let (tick, step) = (i as u64, i as u64 + 1);
        g.outside(&mut bed);
        if g.gather(&mut bed, tick) {
            let cells: Vec<u8> = g.relaxation.queued().flat_map(|(_, c)| c.to_array()).flat_map(i32::to_le_bytes).collect();
            let want = passes.next().unwrap();
            if (tick, cells.len() as u64 / 12, fnv(&cells).as_str()) != (want[0].as_u64().unwrap(), want[1].as_u64().unwrap(), want[2].as_str().unwrap()) {
                problems.push(format!("{name}: step {step}, the queue before the pass ({} cells) against {want}", cells.len() / 12));
                return;
            }
            g.settle(&mut bed, tick);
        }
        g.end_step();
        let [urgent, active] = g.relaxation.queued_count();
        let got = [urgent as u64, active as u64, g.grains.len() as u64, g.relaxation.stats.moved];
        let want = [0, 1, 2, 3].map(|k| line[k].as_u64().unwrap());
        if got != want || bed.spawns.len() as u64 != line[6].as_u64().unwrap() {
            problems.push(format!("{name}: after step {step} {got:?}, {} spawned, against {line}", bed.spawns.len()));
            return;
        }
        while state < states.len() && states[state]["step"].as_u64().unwrap() == step {
            let (got, want) = (counts(&mut bed.vol, palette), want_counts(&states[state]["counts"]));
            let d = bricks_differ(&bed.vol, &bricks_at(states, state));
            if got != want || !d.is_empty() {
                problems.push(format!("{name}: at step {step} {got:?} against {want:?}, {} bricks differ ({:?})", d.len(), d.first()));
                return;
            }
            state += 1;
        }
    }
    assert_eq!(state, states.len(), "{name}: every checkpoint compared");
    let mut bytes = Vec::new();
    for s in &bed.spawns {
        let head = [s.t0 as f64, s.p0.x, s.p0.y, s.p0.z, s.v0.x, s.v0.y, s.v0.z, s.material as f64, s.count as f64, s.piece as f64, s.fell as f64];
        bytes.extend(head.into_iter().chain(s.matters.iter().map(|&m| m as f64)).flat_map(f64::to_le_bytes));
    }
    if fnv(&bytes) != c["spawnHash"].as_str().unwrap() {
        problems.push(format!("{name}: the grains spawned are not the oracle's"));
    }
}

/// The relaxation with its grains flown and laid again in the object (`fly`, `march` with no terrain, `deposit`, `place`): no port
/// path for it (the port's grains cast one static ray a step and are laid by `deposit_into_volume`), granular step 6. Checked: the golden's
/// own conservation (every cell thrown laid again, none lost) and its shape.
#[test]
#[ignore = "until granular step 6 (flight and deposit): no `plan`/`march`/`deposit` on an object space in the port, the golden checked for shape only"]
fn relaxations_with_flight_as_the_oracles() {
    let Some(golden) = golden() else { return };
    for c in golden["relaxations"].as_array().unwrap() {
        if !c["flight"].as_bool().unwrap() {
            continue;
        }
        let name = c["name"].as_str().unwrap();
        let states = c["states"].as_array().unwrap();
        let last = &states[states.len() - 1];
        assert!(c["rest"].is_u64(), "{name}: rests");
        assert_eq!(last["grains"].as_u64(), Some(0), "{name}: nothing in flight at rest");
        assert_eq!(last["stats"]["lost"].as_u64(), Some(0), "{name}: nothing lost");
        assert_eq!(last["counts"], states[0]["counts"], "{name}: every cell laid again");
        let series = c["series"].as_array().unwrap();
        assert_eq!(series.len() as u64, c["rest"].as_u64().unwrap(), "{name}: a line a step");
    }
}

/// `scatter`, `clods`, `rubble` (their `launch`, `throwGrain`): the grains they throw (place, velocity, matter, cells, matters, piece) and
/// the entries they leave.
#[test]
fn scatter_clods_rubble_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let to_port = entries(&golden, &palette);
    let t = GranularTable::from_palette(&palette);
    let list = |v: &Value| -> Vec<Entry> {
        v.as_array().unwrap().iter().map(|e| (IVec3::from_array(i3(e)), to_port[e[3].as_u64().unwrap() as usize])).collect()
    };
    let mut kinds = [0; 3];
    for (i, s) in golden["stubs"].as_array().unwrap().iter().enumerate() {
        let kind = ["scatter", "clods", "rubble"].iter().position(|k| *k == s["kind"].as_str().unwrap()).unwrap();
        // (`world.granular: false`: nothing is thrown, the caller's test in the port)
        if !s["enabled"].as_bool().unwrap() {
            continue;
        }
        kinds[kind] += 1;
        let b = &s["blast"];
        let blast = GrainBlast {
            center: b["center"].is_array().then(|| v3(&b["center"])),
            force: b["force"].as_f64().unwrap_or(0.0),
            free: b["free"].is_array().then(|| v3(&b["free"])),
            noise: if b["noise"].is_array() { v3(&b["noise"]).to_array() } else { [0.0; 3] },
        };
        let parent = GrainParent { frame: ObjectFrame { position: v3(&s["off"]), rotation: [0.0, 0.0, 0.0, 1.0] }, velocity: v3(&s["velocity"]) };
        let (flying, cells) = (s["grains"].as_u64().unwrap() as usize, list(&s["entries"]));
        let mut out = Vec::new();
        match kind {
            0 => assert_eq!(scatter(&t, flying, &parent, cells, &blast, &mut out), list(&s["result"]), "stub {i}: left"),
            1 => assert_eq!(clods(&t, flying, &parent, cells, &blast, &mut out), list(&s["result"]), "stub {i}: left"),
            _ => {
                out.extend(rubble(flying, &parent, &cells, &blast));
                assert_eq!(!out.is_empty(), s["result"].as_bool().unwrap(), "stub {i}: thrown");
            }
        }
        let want: Vec<Thrown> = s["spawned"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| Thrown {
                p: v3(&g["p"]),
                v: v3(&g["v"]),
                m: to_port[g["m"].as_u64().unwrap() as usize],
                n: g["n"].as_u64().unwrap() as u32,
                ms: g["ms"].as_array().map(|a| a.iter().map(|m| to_port[m.as_u64().unwrap() as usize]).collect()).unwrap_or_default(),
                piece: g["piece"].as_u64().unwrap() as u8,
            })
            .collect();
        assert_eq!(out, want, "stub {i} ({})", s["kind"]);
    }
    assert!(kinds.iter().all(|&k| k >= 10), "{kinds:?}");
}

/// A grain spawned when `MAX_GRAINS` are in flight: the oracle's lands at once straight below (`spawn`: `deposit`); the port's
/// `spawn_cells` returns, its cells already taken out of their volume by the caller (`relax_volume`, `deposit`'s fall), gone.
#[test]
#[ignore = "until granular step 6 (flight and deposit): fault, `spawn_cells` at the grain cap drops its cells"]
fn fault_a_grain_spawned_at_the_cap_keeps_its_cells() {
    let palette = Palette::new();
    let sand = palette.material_index("sand").unwrap();
    let mut g = Granular::new(&palette);
    for _ in 0..MAX_GRAINS {
        g.spawn_grain(DVec3::new(0.0, 1.0, 0.0), DVec3::ZERO, 0, sand, 1, 0);
    }
    g.spawn_cells(DVec3::new(0.5, 1.0, 0.5), DVec3::ZERO, 0, sand, 5, 0, vec![sand; 5], 0);
    let cells: u64 = g.grains.iter().map(|x| x.count as u64).sum();
    assert_eq!(cells, MAX_GRAINS as u64 + 5, "the 5 cells of the last grain are nowhere");
}

/// A heap laid in a static object (`deposit_into_volume`, the world's for a grain landing on one): the oracle's heap follows the
/// ground (`deposit`: each of its 5 x 5 columns walked down to matter, 8 cells at most); the port's lays its rings at the landing
/// level and above, over a void as well.
#[test]
#[ignore = "until granular step 6 (flight and deposit): fault, `deposit_into_volume` lays cells over nothing"]
fn fault_deposit_into_volume_lays_nothing_in_the_air() {
    let palette = Palette::new();
    let (gravel, steel) = (palette.material_index("gravel").unwrap(), palette.material_index("steel").unwrap());
    // (a step: steel up to y = 10 for x < 32, up to y = 0 beyond; a grain of 20 cells lands at the step's edge)
    let mut vol = SparseVolume::new(IVec3::new(64, 32, 64));
    for x in 0..64 {
        for z in 0..64 {
            for y in 0..=(if x < 32 { 10 } else { 0 }) {
                vol.set(x, y, z, steel);
            }
        }
    }
    let placed = Granular::deposit_into_volume(&mut vol, IVec3::new(31, 11, 32), gravel, 20);
    let mut floating = Vec::new();
    for x in 0..64 {
        for z in 0..64 {
            for y in 1..32 {
                if vol.get(x, y, z) == gravel && vol.get(x, y - 1, z) == 0 {
                    floating.push(IVec3::new(x, y, z));
                }
            }
        }
    }
    assert_eq!(placed, 20);
    assert!(floating.is_empty(), "{} of {placed} cells laid over nothing: {floating:?}", floating.len());
}

/// A grain landing in a narrow shaft of a static object: `deposit_into_volume` lays what its rings find room for and says so, but
/// the world (world.rs: `laid.laid += dep.count` after it, its return ignored, `dep.matters` not passed) counts the whole grain laid
/// and lays a mixed grain as its first cell's matter. The oracle's `deposit` stacks what its heap does not hold as a new heap above,
/// or lets it fall on (`deposit`, `spawn`), never lost unless counted (`stats.lost`).
#[test]
#[ignore = "until granular step 6 (flight and deposit): fault, the world counts a heap laid in an object whole whatever it laid"]
fn fault_deposit_into_volume_lays_the_whole_grain() {
    let palette = Palette::new();
    let (gravel, steel) = (palette.material_index("gravel").unwrap(), palette.material_index("steel").unwrap());
    // (steel everywhere but a shaft of 1 x 24 x 1 cells; a grain of 20 lands at its bottom)
    let mut vol = SparseVolume::new(IVec3::new(32, 32, 32));
    for x in 0..32 {
        for z in 0..32 {
            for y in 0..32 {
                if !(x == 16 && z == 16 && y >= 8) {
                    vol.set(x, y, z, steel);
                }
            }
        }
    }
    let placed = Granular::deposit_into_volume(&mut vol, IVec3::new(16, 8, 16), gravel, 20);
    assert_eq!(placed, 20, "{placed} of 20 cells laid; the world counts 20");
}
