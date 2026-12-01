//! Footprints, ruts and the ground under a wheel as the oracle's (`imprint.ts`), against `tools/oracle/dump_prints.mjs`
//! (`tests/data/prints.json.gz`, the scene `test-vehicles`):
//! - each matter's imprint and its `sinkage`, `compaction`, `wheelContact` over grids;
//! - a character's footfalls (`Gait.step` fed its feet at each step of a walk, a run and a jump);
//! - press calls as self-contained tasks (the bricks their stamps read, copied from the oracle's columns): the walker's footfalls,
//!   the parked vehicles' settling, a car's and a tank's ruts (first and swept wheel stamps, a track's); each stamp's result, the
//!   boxes, every cell changed with its matter before and after;
//! - `GroundProbe.height` and `smooth` over those columns after their stamps, and where no column is loaded (a stub relief).
//!
//! Cells, matters, heights and every integer exactly; the floats that went through `Math.pow` (sinkage, resistance, a wheel's
//! contact length) within 1e-12 relative: V8's `Math.pow` differs from fdlibm's in the last bit for ~5 % of arguments.

use std::collections::HashMap;
use std::io::Read;

use glam::{DVec3, IVec3};
use serde_json::Value;
use tp_physics::imprint::{
    FootSide, Gait, GroundProbe, ImprintTable, PrintColumn, PrintGround, Stamp, StampResult, TreadKind, press_ground,
};
use tp_voxel::{BrickKey, Palette, SparseVolume, BRICK_CELLS};

pub fn golden() -> Value {
    let mut raw = Vec::new();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/prints.json.gz");
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_end(&mut raw).unwrap();
    serde_json::from_slice(&raw).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("a number: {v}"))
}
fn v3(v: &Value) -> DVec3 {
    DVec3::new(f(&v[0]), f(&v[1]), f(&v[2]))
}
fn close(a: f64, b: f64, rel: f64) -> bool {
    a == b || (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
}

fn base64(s: &str) -> Vec<u8> {
    let val = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for q in b.chunks(4) {
        let n = q.iter().take_while(|&&c| c != b'=').count();
        let w = q.iter().enumerate().fold(0u32, |w, (i, &c)| w | (if c == b'=' { 0 } else { val(c) }) << (18 - 6 * i));
        out.extend_from_slice(&[(w >> 16) as u8, (w >> 8) as u8, w as u8][..n.saturating_sub(1)]);
    }
    out
}

fn stamp(s: &Value) -> Stamp {
    Stamp {
        at: v3(&s["at"]),
        heading: f(&s["heading"]),
        length: f(&s["length"]),
        width: f(&s["width"]),
        load: f(&s["load"]),
        foot: s["foot"].as_str().map(|x| if x == "right" { FootSide::Right } else { FootSide::Left }),
        radius: s["radius"].as_f64(),
        tread: s["tread"].as_str().map(|x| if x == "tyre" { TreadKind::Tyre } else { TreadKind::Track }),
        rolled: s["rolled"].as_f64(),
        from: (!s["from"].is_null()).then(|| v3(&s["from"])),
        from_length: s["fromLength"].as_f64(),
    }
}

/// A task's columns (`pressTask`'s): each by its index from the terrain's origin, its corner in voxels, its floor.
pub struct TaskGround {
    pub origin: DVec3,
    pub columns: HashMap<(i32, i32), (SparseVolume, IVec3, i32)>,
    pub ids: HashMap<String, (i32, i32)>,
}

impl PrintGround for TaskGround {
    fn origin(&self) -> DVec3 {
        self.origin
    }
    fn column(&self, cx: i32, cz: i32) -> Option<PrintColumn<'_>> {
        self.columns.get(&(cx, cz)).map(|(v, o, floor)| PrintColumn { volume: v, offset: *o, floor: *floor })
    }
    // (the stub relief of the dump's probes)
    fn surface_at(&self, x: f64, z: f64) -> Option<f64> {
        (z <= 1000.0).then(|| 5.0 + 0.13 * x - 0.02 * z)
    }
}

pub fn task_ground(task: &Value) -> TaskGround {
    let origin = v3(&task["origin"]);
    let data = base64(task["data"].as_str().unwrap());
    let mut columns = HashMap::new();
    let mut ids = HashMap::new();
    let mut keys = Vec::new();
    for c in task["columns"].as_array().unwrap() {
        let p = v3(&c["position"]);
        let d = &c["dims"];
        let dims = IVec3::new(d[0].as_i64().unwrap() as i32, d[1].as_i64().unwrap() as i32, d[2].as_i64().unwrap() as i32);
        let off = ((p - origin) * 100.0).round();
        let off = IVec3::new(off.x as i32, off.y as i32, off.z as i32);
        let key = ((off.x as f64 / 64.0).round() as i32, (off.z as f64 / 64.0).round() as i32);
        columns.insert(key, (SparseVolume::new(dims), off, c["floor"].as_i64().unwrap() as i32));
        ids.insert(c["id"].as_str().unwrap().to_string(), key);
        keys.push(key);
    }
    let triples = task["bricks"].as_array().unwrap();
    let mut d = 0;
    for t in triples.chunks(3) {
        let (ci, key, m) = (t[0].as_u64().unwrap() as usize, t[1].as_u64().unwrap() as u32, t[2].as_u64().unwrap() as u8);
        let v = &mut columns.get_mut(&keys[ci]).unwrap().0;
        if m != 0 {
            v.set_uniform(BrickKey(key), m);
        } else {
            let mut cells = Box::new([0u8; BRICK_CELLS]);
            cells.copy_from_slice(&data[d * BRICK_CELLS..(d + 1) * BRICK_CELLS]);
            d += 1;
            v.replace_brick_cells(BrickKey(key), cells, None);
        }
    }
    TaskGround { origin, columns, ids }
}

fn table() -> ImprintTable {
    ImprintTable::from_palette(&Palette::new())
}

#[test]
fn each_matters_imprint_and_bekker_as_the_oracles() {
    let g = golden();
    let t = table();
    let palette = Palette::new();
    let mut imprinting = 0;
    for m in g["tables"]["matters"].as_array().unwrap() {
        let i = m["m"].as_u64().unwrap() as u8;
        assert_eq!(palette.material(i).unwrap().id, m["id"].as_str().unwrap(), "entry {i}");
        let q = t.params[i as usize].unwrap_or_else(|| panic!("{} keeps no mark in the port", m["id"]));
        let s = &m["imprint"];
        assert_eq!((q.depth, q.pressure, q.n), (f(&s["depth"]), f(&s["pressure"]), f(&s["n"])), "{}", m["id"]);
        assert_eq!(q.max, s["max"].as_f64().unwrap_or(0.3), "{}: max", m["id"]);
        assert_eq!(q.rim, s["rim"].as_f64().unwrap_or(0.0), "{}: rim", m["id"]);
        assert_eq!(q.yield_pressure, s["yield"].as_f64().unwrap_or(0.0), "{}: yield", m["id"]);
        let packed = s["packed"].as_str().map_or(i, |p| palette.material_index(p).unwrap());
        assert_eq!(q.packed, packed, "{}: packed", m["id"]);
        imprinting += 1;
    }
    assert_eq!(imprinting, t.params.iter().filter(|p| p.is_some()).count(), "the same matters keep a mark");
    for r in g["tables"]["sinkage"].as_array().unwrap() {
        let z = t.sinkage(r[0].as_u64().unwrap() as u8, f(&r[1]));
        assert!(close(z, f(&r[2]), 1e-12), "sinkage {r}: {z}");
    }
    for r in g["tables"]["compaction"].as_array().unwrap() {
        let c = t.compaction(r[0].as_u64().unwrap() as u8, f(&r[1]), f(&r[2]));
        assert!(close(c, f(&r[3]), 1e-12), "compaction {r}: {c}");
    }
    for r in g["tables"]["wheel"].as_array().unwrap() {
        let c = t.wheel_contact(r[0].as_u64().unwrap() as u8, f(&r[1]), f(&r[2]), f(&r[3]), f(&r[4]));
        assert!(close(c.z, f(&r[5]), 1e-11) && close(c.p, f(&r[6]), 1e-11) && close(c.length, f(&r[7]), 1e-11), "wheelContact {r}: {c:?}");
    }
}

#[test]
fn a_walkers_footfalls_are_the_oracles() {
    let g = golden();
    let mut gait = Gait::default();
    let mut n = 0;
    for (k, s) in g["gait"].as_array().unwrap().iter().enumerate() {
        let mut out = Vec::new();
        gait.step(v3(&s["before"]), v3(&s["after"]), s["grounded"].as_bool().unwrap(), 1.0 / 60.0, &mut out);
        let want: Vec<Stamp> = s["stamps"].as_array().unwrap().iter().map(stamp).collect();
        assert_eq!(out, want, "step {k}");
        n += out.len();
    }
    assert!(n >= 30, "{n} footfalls");
}

fn same_result(r: &StampResult, w: &Value, at: &str) {
    assert_eq!(r.cells as u64, w["cells"].as_u64().unwrap(), "{at}: cells");
    assert_eq!(r.matter as u64, w["matter"].as_u64().unwrap(), "{at}: matter");
    assert_eq!(r.stamped, w["stamped"].as_bool().unwrap(), "{at}: stamped");
    assert_eq!(r.ground, w["ground"].as_f64(), "{at}: ground");
    for (name, a) in [("sink", r.sink), ("resist", r.resist), ("length", r.length), ("ahead", r.ahead)] {
        assert!(close(a, f(&w[name]), 1e-11), "{at}: {name} {a} against {}", w[name]);
    }
}

#[test]
fn prints_and_ruts_press_the_oracles_cells() {
    let g = golden();
    let t = table();
    let (mut stamps, mut cells) = (0, 0u64);
    let mut kinds = HashMap::new();
    for (k, task) in g["tasks"].as_array().unwrap().iter().enumerate() {
        let at = format!("task {k} ({} call {})", task["label"].as_str().unwrap(), task["call"]);
        let ground = task_ground(&task["task"]);
        let list: Vec<Stamp> = task["task"]["stamps"].as_array().unwrap().iter().map(stamp).collect();
        for s in &list {
            let kind = match (s.foot, s.tread, s.from) {
                (Some(_), _, _) => "sole",
                (_, Some(TreadKind::Track), None) => "track, first",
                (_, Some(TreadKind::Track), Some(_)) => "track, swept",
                (_, _, None) => "wheel, first",
                _ => "wheel, swept",
            };
            *kinds.entry(kind).or_insert(0) += 1;
        }
        let mut results = Vec::new();
        let out = press_ground(&t, &ground, &list, Some(&mut results));
        let reply = &task["reply"];
        for (i, (r, w)) in results.iter().zip(reply["results"].as_array().unwrap()).enumerate() {
            same_result(r, w, &format!("{at}, stamp {i}"));
        }
        assert_eq!(out.cells as u64, reply["cells"].as_u64().unwrap(), "{at}: cells changed");
        let boxes = reply["boxes"].as_array().unwrap();
        assert_eq!(out.boxes.len(), boxes.len(), "{at}: boxes");
        for ((c, h), b) in out.boxes.iter().zip(boxes) {
            assert!((*c - v3(&b[0])).length() < 1e-12 && (h - f(&b[1])).abs() < 1e-12, "{at}: box {c:?} {h} against {b}");
        }
        let mut mine: HashMap<((i32, i32), u32), (&[u16], &[u8], &[u8])> = HashMap::new();
        for c in &out.changes {
            mine.insert((c.column, c.key.0), (&c.idx, &c.before, &c.after));
        }
        let want = reply["changes"].as_array().unwrap();
        assert_eq!(mine.len(), want.len(), "{at}: bricks changed");
        for c in want {
            let col = ground.ids[c["id"].as_str().unwrap()];
            let key = c["key"].as_u64().unwrap() as u32;
            let (idx, before, after) = mine.get(&(col, key)).unwrap_or_else(|| panic!("{at}: brick {key} of {} not pressed", c["id"]));
            let u16s = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect::<Vec<_>>();
            let u8s = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect::<Vec<_>>();
            assert_eq!(*idx, &u16s(&c["idx"])[..], "{at}: brick {key}'s cells, in the order set");
            assert_eq!(*before, &u8s(&c["before"])[..], "{at}: brick {key}'s cells before");
            assert_eq!(*after, &u8s(&c["after"])[..], "{at}: brick {key}'s cells after");
        }
        stamps += list.len();
        cells += out.cells as u64;
    }
    eprintln!("{stamps} stamps, {cells} cells changed: {kinds:?}");
    for kind in ["sole", "wheel, first", "wheel, swept", "track, first", "track, swept"] {
        assert!(kinds.get(kind).copied().unwrap_or(0) > 0, "no {kind} stamp in the golden");
    }
}

#[test]
fn the_ground_probe_reads_the_oracles_heights() {
    let g = golden();
    let t = table();
    let tasks = g["tasks"].as_array().unwrap();
    for set in g["probes"].as_array().unwrap() {
        let task = tasks.iter().find(|x| x["label"] == set["label"] && x["call"] == set["call"]).unwrap();
        let mut ground = task_ground(&task["task"]);
        // (its stamps pressed, as the oracle's probe read them)
        let list: Vec<Stamp> = task["task"]["stamps"].as_array().unwrap().iter().map(stamp).collect();
        let out = press_ground(&t, &ground, &list, None);
        for c in &out.changes {
            tp_physics::imprint::write_print(c, &mut ground.columns.get_mut(&c.column).unwrap().0);
        }
        let mut probe = GroundProbe::new();
        for (k, r) in set["rows"].as_array().unwrap().iter().enumerate() {
            let (x, y, z, reach) = (f(&r[0]), f(&r[1]), f(&r[2]), f(&r[3]));
            let h = probe.height(&ground, x, y, z, reach);
            let hm = probe.matter;
            let s = probe.smooth(&ground, x, y, z, reach);
            let sm = probe.matter;
            let at = format!("{} call {}, point {k} ({x}, {y}, {z}, reach {reach})", set["label"], set["call"]);
            assert_eq!(h, r[4].as_f64(), "{at}: height");
            assert_eq!(hm as u64, r[5].as_u64().unwrap(), "{at}: its matter");
            match (s, r[6].as_f64()) {
                (Some(a), Some(b)) => assert!(close(a, b, 1e-14), "{at}: smooth {a} against {b}"),
                (a, b) => assert_eq!(a, b, "{at}: smooth"),
            }
            assert_eq!(sm as u64, r[7].as_u64().unwrap(), "{at}: the nearest's matter");
        }
    }
}
