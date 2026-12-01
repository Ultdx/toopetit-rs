//! The granular matter as the oracle's (`granular.ts`), golden `tools/oracle/dump_granular.mjs` (`tests/data/granular/`), run with
//! neither physics nor terrain: its tables and `pieceSide`; single checks (`Granular.check` once, on a steel landscape inside a static
//! object, its `ObjectSpace`); relaxations of matter written or dug in a static object, step after step, the grains dropped where they
//! start (the relaxation alone) or flown and laid again; `scatter`, `clods` and `rubble` on stubs. The port's analogue is compared where
//! it has one (`GranularTable`, `relax_volume`); elsewhere the golden's shape is checked and the step of the granular port plan
//! (`granular.md`) that completes the comparison is named: 1 tables, 2 scatter/clods/rubble, 3 the sand's check on a space, 4 crumble,
//! 5 queues and passes, 6 flight and deposit, 7 the world's spaces, 8 the world's callers. The tests that name a fault of the port's own
//! code are `fault_*`.

use std::path::Path;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::granular::{Granular, GranularTable, MAX_GRAINS, RELAX_CHECKS};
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

/// A cell of an unrotated object at the origin in world metres (`ObjectSpace.world`).
fn to_world(c: IVec3) -> DVec3 {
    DVec3::new((c.x as f64 + 0.5) * 0.01, (c.y as f64 + 0.5) * 0.01, (c.z as f64 + 0.5) * 0.01)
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
/// kept matter, soft, moves. `pieceSide` is not in the port (granular step 1): its golden's shape only.
#[test]
// (live since the plan: the tables to the bit; `piece_side` compared from granular step 1, its golden's shape until then)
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
    // (granular step 1: `piece_side(base, n)` = min(8, max(base, js_round(cbrt(n / 300)))), compared here)
    for s in golden["pieceSides"].as_array().unwrap() {
        let side = s[2].as_i64().unwrap();
        assert!((1..=8).contains(&side) || (side == 0 && s[0].as_i64() == Some(0)), "pieceSide {s}");
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// What a single check of a grain does, through the port's `relax_volume` (the target woken alone, one pass): the cells it changed,
/// the grains it spawned. The oracle's `check` follows the slope within the check (32 hops), counts a drop from the grain's own level,
/// turns its first direction with `pass` and pours only from its first hop: `relax_volume` is not it (granular step 3 replaces it).
#[test]
#[ignore = "until granular step 3 (the sand's check on a space): `relax_volume` is not the oracle's `check` (first failure: step1-pass0)"]
fn single_sand_checks_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let to_port = entries(&golden, &palette);
    let table = GranularTable::from_palette(&palette);
    let mut problems = Vec::new();
    for c in golden["singles"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let matter = to_port[c["matter"].as_u64().unwrap() as usize];
        if !table.is_granular(matter) {
            continue;
        }
        let dims = i3(&c["dims"]);
        let before = volume_of(&palette, dims, &c["base"]);
        let mut vol = before.clone();
        let at = IVec3::from_array(i3(&c["at"]));
        let mut g = Granular::new(&palette);
        g.wake_cell(None, at);
        g.relax_volume(None, &mut vol, 0, RELAX_CHECKS, |_, _, _| false, to_world);
        let mut changed = Vec::new();
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let (a, b) = (before.get(x, y, z), vol.get(x, y, z));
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
        if g.grains.len() != spawned.len() {
            problems.push(format!("{name}: {} grains spawned against {}", g.grains.len(), spawned.len()));
            continue;
        }
        for (k, (got, s)) in g.grains.iter().zip(spawned).enumerate() {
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
    assert!(problems.is_empty(), "{} of the single checks differ: {problems:#?}", problems.len());
}

/// What a single check of a cohesive cell does (`crumble`: a needle pushed off its stub, a ledge past its `overhang` falling in
/// pieces of `pieceSide`, a roof held by its `span`, a settling deadline): no port function yet (granular step 4), the golden's shape only.
#[test]
#[ignore = "until granular step 4 (crumble): no `crumble`, `held`, `holding` in the port, the golden checked for shape only"]
fn single_cohesive_checks_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let to_port = entries(&golden, &palette);
    let table = GranularTable::from_palette(&palette);
    let mut cohesive = 0;
    for c in golden["singles"].as_array().unwrap() {
        let matter = to_port[c["matter"].as_u64().unwrap() as usize];
        if table.is_granular(matter) {
            continue;
        }
        cohesive += 1;
        assert!(table.overhang[matter as usize] > 0, "{}: a cohesive case of a matter that never crumbles", c["name"]);
        let moved = c["moved"].as_bool().unwrap();
        let spawned = c["spawned"].as_array().unwrap();
        // (a cell that crumbles leaves, and falls as grains or pieces of its kept matter; one held changes nothing)
        assert_eq!(moved, !c["changed"].as_array().unwrap().is_empty(), "{}", c["name"]);
        assert_eq!(moved, !spawned.is_empty(), "{}", c["name"]);
        let removed = c["changed"].as_array().unwrap().iter().filter(|e| e[4].as_u64() == Some(0)).count() as u64;
        let thrown: u64 = spawned.iter().map(|s| s["n"].as_u64().unwrap()).sum();
        assert_eq!(removed, thrown, "{}: every cell removed is thrown", c["name"]);
    }
    assert!(cohesive >= 10);
}

/// The relaxation alone (the grains spawned dropped where they start) of matter written or dug in a static object, through the
/// port's `relax_volume` (every cell written woken, a pass every other step as the oracle's 30 Hz), to the step the oracle rests at:
/// its counts by matter and its bricks then. The oracle's passes close its zones once nothing is queued nor in flight: what it moved
/// is a pass or two. Granular step 5 (queues and passes) makes the port's the oracle's.
#[test]
#[ignore = "until granular step 5 (queues and passes): `relax_volume` has no zones, marks nor urgent queue (first failure: sand-pillar)"]
fn relaxations_alone_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let palette = Palette::new();
    let mut problems = Vec::new();
    for c in golden["relaxations"].as_array().unwrap() {
        if c["flight"].as_bool().unwrap() {
            continue;
        }
        let name = c["name"].as_str().unwrap();
        let dims = i3(&c["dims"]);
        let mut vol = volume_of(&palette, dims, &c["base"]);
        // (the edits as the oracle's `setVoxel`s: y, then z, then x; a cell already of that matter no edit)
        let mut written = Vec::new();
        for b in c["edits"].as_array().unwrap() {
            let m = port_matter(&palette, b[6].as_str().unwrap());
            for y in b[1].as_i64().unwrap() as i32..b[4].as_i64().unwrap() as i32 {
                for z in b[2].as_i64().unwrap() as i32..b[5].as_i64().unwrap() as i32 {
                    for x in b[0].as_i64().unwrap() as i32..b[3].as_i64().unwrap() as i32 {
                        if vol.get(x, y, z) != m {
                            vol.set(x, y, z, m);
                            written.push(IVec3::new(x, y, z));
                        }
                    }
                }
            }
        }
        assert_eq!(written.len() as u64, c["edited"].as_u64().unwrap(), "{name}: the edits");
        let states = c["states"].as_array().unwrap();
        if bricks_differ(&vol, &bricks_at(states, 0)).len() > 0 {
            problems.push(format!("{name}: not the oracle's at step 0"));
            continue;
        }
        let mut g = Granular::new(&palette);
        for w in &written {
            g.wake_cell(None, *w);
        }
        let rest = c["rest"].as_u64().unwrap();
        let mut spawned = 0usize;
        for step in 1..=rest {
            if (step - 1) % 2 == 0 {
                g.relax_volume(None, &mut vol, step - 1, RELAX_CHECKS, |_, _, _| false, to_world);
                spawned += g.grains.len();
                g.grains.clear();
            }
        }
        let last = states.len() - 1;
        let want = want_counts(&states[last]["counts"]);
        let got = counts(&mut vol, &palette);
        if got != want {
            problems.push(format!("{name}: at step {rest} {got:?} against {want:?}"));
        }
        if spawned as u64 != states[last]["spawns"].as_u64().unwrap() {
            problems.push(format!("{name}: {spawned} grains spawned against {}", states[last]["spawns"]));
        }
        let d = bricks_differ(&vol, &bricks_at(states, last));
        if !d.is_empty() {
            problems.push(format!("{name}: {} bricks differ at rest ({})", d.len(), d[0]));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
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

/// `scatter`, `clods`, `rubble` (their `launch`, `throwGrain`) on stubs: the grains they spawn (place, velocity, matter, cells,
/// matters, piece) and the entries they leave. Not in the port (granular step 2): the golden's shape only.
#[test]
#[ignore = "until granular step 2 (scatter, clods, rubble): not in the port, the golden checked for shape only"]
fn scatter_clods_rubble_as_the_oracles() {
    let Some(golden) = golden() else { return };
    let stubs = golden["stubs"].as_array().unwrap();
    let mut kinds = [0; 3];
    for s in stubs {
        let kind = s["kind"].as_str().unwrap();
        kinds[["scatter", "clods", "rubble"].iter().position(|k| *k == kind).unwrap()] += 1;
        let n = s["entries"].as_array().unwrap().len() as u64;
        let thrown: u64 = s["spawned"].as_array().unwrap().iter().map(|g| g["n"].as_u64().unwrap()).sum();
        match kind {
            "rubble" => assert_eq!(s["result"].as_bool().unwrap(), thrown == n && thrown > 0, "rubble: all or nothing"),
            _ => assert_eq!(thrown + s["result"].as_array().unwrap().len() as u64, n, "{kind}: every entry thrown or left"),
        }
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

/// The drop beside a grain counted from its own level (`granular.ts:drop`: D = 1 on level ground, 2 one step down): a grain on a
/// one-voxel pedestal slides off (D_1 = 2), and one whose fall over 8 voxels is 6 slides (D_8 = 6 > 8 tan 34°). The port counts
/// from the level under the grain (one less) against the same thresholds: both stay.
#[test]
#[ignore = "until granular step 3 (the sand's check on a space): fault, `relax_volume` counts every drop one short"]
fn fault_relax_volume_counts_the_drop_from_the_grains_level() {
    let palette = Palette::new();
    let (sand, steel) = (palette.material_index("sand").unwrap(), palette.material_index("steel").unwrap());
    let mut problems = Vec::new();
    // (a pedestal one voxel high; a ramp falling 0, 1, 1, 2, 3, 3, 4, 5 voxels along +x from the grain's support, flat elsewhere)
    for (name, tops, want) in [
        ("pedestal", Box::new(|x: i32| if x == 32 { 8 } else { 7 }) as Box<dyn Fn(i32) -> i32>, IVec3::new(33, 8, 32)),
        ("ramp D_8 = 6", Box::new(|x: i32| 19 - [0, 0, 1, 1, 2, 3, 3, 4, 5][(x - 32).clamp(0, 8) as usize]), IVec3::new(34, 19, 32)),
    ] {
        let mut vol = SparseVolume::new(IVec3::new(64, 48, 64));
        for x in 0..64 {
            for z in 0..64 {
                for y in 0..=tops(x) {
                    vol.set(x, y, z, steel);
                }
            }
        }
        let at = IVec3::new(32, tops(32) + 1, 32);
        vol.set(at.x, at.y, at.z, sand);
        let mut g = Granular::new(&palette);
        g.wake_cell(None, at);
        g.relax_volume(None, &mut vol, 0, RELAX_CHECKS, |_, _, _| false, to_world);
        if vol.get(want.x, want.y, want.z) != sand {
            problems.push(format!("{name}: the grain stays at {at} (the oracle's slides to {want})"));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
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
