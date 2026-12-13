//! The relief displaced in volume (`tp_scene::displacement`), on `scenes/test-cliffs.json`: limestone cliffs over the sea, a path and a
//! plateau out of its zone.

use std::path::Path;
use std::time::Instant;

use tp_math::{IVec3, Mulberry32};
use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::SparseVolume;

const SIDE: i32 = 64;
/// Columns of its cliffs (x), along the sea.
const CLIFFS: std::ops::Range<i32> = 10..34;

fn scenes() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")
}

fn job_of(dir: &Path, id: &str, with: bool) -> TerrainChunkJob {
    let mut s = load_scene(id, &FsAssetSource::new(dir)).expect("scene");
    let mut spec = s.description.terrain.take().expect("terrain");
    if !with {
        spec.generator.params.remove("displacement");
    }
    let mut job = TerrainChunkJob::new(spec, s.description.seed, s.description.prefabs.clone(), s.palette.clone());
    job.warm_probe().unwrap();
    job
}

/// A vertical slice of the world along x at `z` (voxels), from its columns: rows from the top.
fn slice(job: &mut TerrainChunkJob, cx0: i32, cx1: i32, vz: i32) -> (Vec<Vec<u8>>, i32, i32) {
    let cz = vz.div_euclid(SIDE);
    let cols: Vec<_> = (cx0..cx1).map(|cx| job.generate_column_whole(cx, cz).unwrap()).collect();
    let lo = cols.iter().map(|c| c.0).min().unwrap();
    let hi = cols.iter().map(|c| c.0 + c.1.dims.y).max().unwrap();
    let rows = (lo..hi)
        .rev()
        .map(|y| {
            cols.iter()
                .flat_map(|(base, v)| {
                    (0..SIDE).map(move |x| if y < *base { 255 } else if y >= base + v.dims.y { 0 } else { v.get(x, y - base, vz - cz * SIDE) })
                })
                .collect()
        })
        .collect();
    (rows, lo, hi)
}

/// A block of columns as generated, side by side: whether a voxel of it is matter (under its columns: yes).
struct Patch {
    at: [i32; 2],
    n: i32,
    cols: Vec<(i32, SparseVolume)>,
}

impl Patch {
    fn new(job: &mut TerrainChunkJob, cx: i32, cz: i32, n: i32) -> Self {
        let cols = (0..n * n).map(|k| job.generate_column_whole(cx + k % n, cz + k / n).unwrap()).collect();
        Self { at: [cx * SIDE, cz * SIDE], n, cols }
    }

    fn low(&self) -> i32 {
        self.cols.iter().map(|c| c.0).min().unwrap()
    }

    fn high(&self) -> i32 {
        self.cols.iter().map(|c| c.0 + c.1.dims.y).max().unwrap()
    }

    fn matter(&self, x: i32, y: i32, z: i32) -> u8 {
        let (x, z) = (x - self.at[0], z - self.at[1]);
        let (base, v) = &self.cols[(x / SIDE + self.n * (z / SIDE)) as usize];
        if y < *base {
            255
        } else if y >= base + v.dims.y {
            0
        } else {
            v.get(x % SIDE, y - base, z % SIDE)
        }
    }
}

/// The columns are what the rules say of each of their voxels.
#[test]
fn columns_follow_the_rules() {
    let mut job = job_of(&scenes(), "test-cliffs", true);
    let probe = job.tree_relief(0, 0, 0).unwrap();
    let mut rng = Mulberry32::new(7);
    let (mut seen, mut moved) = (0, 0);
    for cx in CLIFFS.step_by(5) {
        let p = Patch::new(&mut job, cx, 2, 1);
        for _ in 0..6000 {
            let x = p.at[0] + (rng.next_f64() * SIDE as f64) as i32;
            let z = p.at[1] + (rng.next_f64() * SIDE as f64) as i32;
            let y = p.low() + (rng.next_f64() * (p.high() - p.low()) as f64) as i32;
            let want = probe.displaced_solid(x as f64, y as f64, z as f64);
            assert_eq!(p.matter(x, y, z) != 0, want, "voxel ({x}, {y}, {z})");
            seen += 1;
            moved += (want != ((y as f64) < probe.height_at(x as f64, z as f64))) as i32;
        }
        // (along a surface: every voxel of a few rows)
        for z in (p.at[1]..p.at[1] + SIDE).step_by(23) {
            for x in p.at[0]..p.at[0] + SIDE {
                let h = probe.height_at(x as f64, z as f64) as i32;
                for y in (h - 130..h + 130).step_by(7) {
                    assert_eq!(p.matter(x, y, z) != 0, probe.displaced_solid(x as f64, y as f64, z as f64), "voxel ({x}, {y}, {z})");
                }
            }
        }
        for (x, z) in [(3, 5), (31, 60), (63, 0)] {
            let (x, z) = (p.at[0] + x, p.at[1] + z);
            // (its search goes down four voxels at a time: a flake thinner than that may be left over it)
            let top = probe.top_at(x as f64, z as f64).ceil() as i32;
            assert!(p.matter(x, top - 1, z) != 0 && p.matter(x, top, z) == 0, "the top of ({x}, {z}): {top}");
            let mut run = 0;
            for y in top..p.high() {
                run = if p.matter(x, y, z) != 0 { run + 1 } else { 0 };
                assert!(run < 4, "matter over the top of ({x}, {z})");
            }
        }
    }
    assert!(moved > seen / 100, "{moved} of {seen} voxels moved");
}

/// Ledges and overhangs: columns of the cliffs go from matter to air and back three times or more.
#[test]
fn cliffs_have_ledges_and_overhangs() {
    let mut job = job_of(&scenes(), "test-cliffs", true);
    let (mut most, mut over, mut all) = (0, 0, 0);
    for cx in CLIFFS {
        let p = Patch::new(&mut job, cx, 1, 1);
        for k in 0..SIDE * SIDE {
            let (x, z) = (p.at[0] + k % SIDE, p.at[1] + k / SIDE);
            let mut runs = 0;
            let mut solid = false;
            for y in p.low()..p.high() {
                let on = p.matter(x, y, z) != 0;
                runs += (on && !solid) as i32;
                solid = on;
            }
            all += 1;
            over += (runs > 1) as i32;
            most = most.max(runs);
        }
    }
    println!("at most {most} runs of matter in a column; {over} of {all} columns under an overhang");
    assert!(most >= 3 && over > all / 20);
}

/// Where no rule acts, the relief is the map's to the voxel; and none of it without rules.
#[test]
fn the_path_is_the_map() {
    let (mut with, mut without) = (job_of(&scenes(), "test-cliffs", true), job_of(&scenes(), "test-cliffs", false));
    let probe = with.tree_relief(0, 0, 0).unwrap();
    let (mut kept, mut steep) = (0, 0);
    for cx in -2..36 {
        // (the path: z from 1 370 to 1 630 voxels)
        let (a, b) = (Patch::new(&mut with, cx, 23, 1), Patch::new(&mut without, cx, 23, 1));
        for k in 0..SIDE * SIDE {
            let (x, z) = (a.at[0] + k % SIDE, a.at[1] + k / SIDE);
            if probe.displaced_at(x as f64, z as f64) {
                steep += 1;
                continue;
            }
            kept += 1;
            for y in a.low().min(b.low()).max(a.low().max(b.low()) - 64)..a.high().max(b.high()) {
                let (m, n) = (a.matter(x, y, z), b.matter(x, y, z));
                assert!(m == n || m == 255 || n == 255, "voxel ({x}, {y}, {z}): {m}, the map's {n}");
            }
        }
    }
    println!("{kept} columns as the map has them, {steep} reached");
    assert!(kept > 30 * SIDE * SIDE);
}

/// The pieces of a patch that hold to nothing: their voxels, a voxel of each. A piece across the patch's border may hold beyond it.
fn loose(p: &Patch) -> (Vec<(usize, [i32; 3])>, usize) {
    let (n, lo, hi) = (p.n * SIDE, p.low(), p.high());
    let rows = (hi - lo) as usize;
    let id = |x: i32, y: i32, z: i32| ((x + n * z) as usize) * rows + (y - lo) as usize;
    let mut left = vec![false; (n * n) as usize * rows];
    for z in 0..n {
        for x in 0..n {
            for y in lo..hi {
                left[id(x, y, z)] = p.matter(p.at[0] + x, y, p.at[1] + z) != 0;
            }
        }
    }
    let solid = left.iter().filter(|&&v| v).count();
    let mut flood = |from: Vec<[i32; 3]>| -> usize {
        let mut stack = from;
        let mut count = 0;
        while let Some([x, y, z]) = stack.pop() {
            if x < 0 || z < 0 || x >= n || z >= n || y < lo || y >= hi || !std::mem::take(&mut left[id(x, y, z)]) {
                continue;
            }
            count += 1;
            stack.extend([[x + 1, y, z], [x - 1, y, z], [x, y + 1, z], [x, y - 1, z], [x, y, z + 1], [x, y, z - 1]]);
        }
        count
    };
    flood((0..n * n).map(|k| [k % n, lo, k / n]).collect());
    flood((0..n).flat_map(|k| (lo..hi).flat_map(move |y| [[0, y, k], [n - 1, y, k], [k, y, 0], [k, y, n - 1]])).collect());
    let mut out = Vec::new();
    for k in 0..(n * n) as usize * rows {
        let (c, y) = ((k / rows) as i32, lo + (k % rows) as i32);
        let m = flood(vec![[c % n, y, c / n]]);
        if m > 0 {
            out.push((m, [p.at[0] + c % n, y, p.at[1] + c / n]));
        }
    }
    (out, solid)
}

/// Nothing hangs in the air: what is not held by the rock below, over a patch of cliffs.
#[test]
fn nothing_floats() {
    let mut job = job_of(&scenes(), "test-cliffs", true);
    let (mut all, mut solid) = (Vec::new(), 0);
    for cx in CLIFFS.step_by(6) {
        let (l, n) = loose(&Patch::new(&mut job, cx, 3, 4));
        all.extend(l);
        solid += n;
    }
    let (sum, largest) = (all.iter().map(|l| l.0).sum::<usize>(), all.iter().map(|l| l.0).max().unwrap_or(0));
    println!("{sum} voxels of {solid} hold to nothing, the largest piece {largest}");
    // (slivers at the corners of turned blocks at most: 1 litre is a thousand)
    assert!(largest < 1000 && sum * 20_000 < solid, "{sum} voxels, the largest piece {largest}");
}

/// A needle of rock narrower than the rules are deep stays in one piece, and has fissures of its own.
#[test]
fn a_needle_stays_whole() {
    let s = load_scene("test-cliffs", &FsAssetSource::new(scenes())).unwrap();
    let mut spec = s.description.terrain.clone().unwrap();
    // (flat ground at 12 m, a needle on it, 4 m across at its foot, 13 m high)
    let params = &mut spec.generator.params;
    params.insert("curves".into(), serde_json::json!([]));
    params.insert("rules".into(), serde_json::json!([]));
    let needle = serde_json::json!({ "at": [500, 500], "width": 400, "height": 1300, "peaks": 2, "seed": 2200 });
    params.insert("heightmap".into(), serde_json::json!({ "origin": [0, 0], "step": 16, "size": [64, 64], "heights": vec![4200.0; 64 * 64], "mode": "replace", "spires": [needle] }));
    let patch = |with: bool| {
        let mut spec = spec.clone();
        if !with {
            spec.generator.params.remove("displacement");
        }
        let mut job = TerrainChunkJob::new(spec, s.description.seed, s.description.prefabs.clone(), s.palette.clone());
        job.warm_probe().unwrap();
        let (cx, cz) = job.chunk_of(5.0, 5.0);
        Patch::new(&mut job, cx - 3, cz - 3, 7)
    };
    let (a, b) = (patch(true), patch(false));
    let (l, solid) = loose(&a);
    let largest = l.iter().map(|l| l.0).max().unwrap_or(0);
    let moved: u64 = a.cols.iter().zip(&b.cols).map(|(a, b)| a.1.solid_count.abs_diff(b.1.solid_count)).sum();
    println!("{largest} voxels in the largest piece held to nothing, of {solid}; {moved} more or less than the map's, {} m up", (a.high() - 4200) as f64 * 0.01);
    assert!(largest < 1000, "a piece of {largest} voxels in the air");
    assert!(moved > 100_000, "the map's needle: {moved}");
}

/// Where a plant stands is the top of its column, but for flakes thinner than 8 voxels.
#[test]
fn plants_stand_on_the_top() {
    let mut job = job_of(&scenes(), "test-cliffs", true);
    let probe = job.tree_relief(0, 0, 0).unwrap();
    let (mut same, mut under, mut n) = (0, 0, 0);
    for k in 0..1200 {
        let (x, z) = ((700 + 37 * (k % 43)) as f64, (50 * (k / 43)) as f64);
        if !probe.displaced_at(x, z) {
            continue;
        }
        let (top, stand) = (probe.top_at(x, z), probe.stand_at(x, z));
        assert!(stand <= top && probe.displaced_solid(x, stand - 1.0, z) && !probe.displaced_solid(x, stand, z), "({x}, {z}): stood at {stand}, the top at {top}");
        n += 1;
        same += (stand == top) as i32;
        under += (top - stand > 30.0) as i32;
    }
    println!("{same} of {n} on the top, {under} more than 30 cm under it");
    assert!(n > 800 && same * 100 > n * 95, "{same} of {n}");
}

/// What hangs in the air around a place of a scene (`--ignored --nocapture`, `SCENES=<dir> SCENE=<id> AT=<x,z> N=<patches a side>`).
#[test]
#[ignore]
fn floating() {
    let dir = std::env::var("SCENES").map_or_else(|_| scenes(), Into::into);
    let id = std::env::var("SCENE").unwrap_or("test-cliffs".into());
    let at: Vec<f64> = std::env::var("AT").unwrap_or("15,2".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let n: i32 = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let mut job = job_of(&dir, &id, std::env::var("WITHOUT").is_err());
    let (cx, cz) = job.chunk_of(at[0], at[1]);
    let (mut all, mut solid) = (Vec::new(), 0);
    // (patches of 5 columns, each over the border of the next)
    for k in 0..n * n {
        let (l, m) = loose(&Patch::new(&mut job, cx + 4 * (k % n - n / 2), cz + 4 * (k / n - n / 2), 5));
        all.extend(l);
        solid += m;
    }
    all.sort_by_key(|l| std::cmp::Reverse(l.0));
    println!("{id}: {} pieces, {} voxels of {solid} hold to nothing", all.len(), all.iter().map(|l| l.0).sum::<usize>());
    for (m, p) in all.iter().take(14) {
        println!("  {m} at {:.2}, {:.2}, {:.2}", p[0] as f64 * 0.01, p[1] as f64 * 0.01 - 30.0, p[2] as f64 * 0.01);
    }
}

/// A node said all empty or all matter is, at every finer scale.
#[test]
fn sure_nodes_are_sure() {
    let mut job = job_of(&scenes(), "test-cliffs", true);
    let p = Patch::new(&mut job, 16, 4, 4);
    let mut sure = 0;
    for k in 0..5u32 {
        let size = 16 << k;
        for bz in p.at[1] / size..(p.at[1] + 4 * SIDE) / size {
            for bx in p.at[0] / size..(p.at[0] + 4 * SIDE) / size {
                for by in (p.low() - 2500) / size..(p.high() + 2500) / size {
                    let st = job.node_structure(k, bx, by, bz, true).unwrap();
                    if st == -1 {
                        continue;
                    }
                    sure += 1;
                    let step = (size / 8).max(1);
                    for c in 0..512 {
                        let at = IVec3::new(bx * size + (c & 7) * step, by * size + ((c >> 3) & 7) * step, bz * size + (c >> 6) * step);
                        let m = p.matter(at.x, at.y, at.z);
                        assert!((m != 0) == (st != 0), "level {k}, node ({bx}, {by}, {bz}) is {st}, its voxel {at:?} {m}");
                    }
                }
            }
        }
    }
    println!("{sure} sure nodes");
    assert!(sure > 500);
}

/// What a wrong rule says.
#[test]
fn wrong_rules_are_refused() {
    let params = |more: &str, rule: &str| -> tp_scene::TerrainParams {
        let zones = r#""zones": [{"id": "rocks", "box": [0, 0, 1000, 1000]}]"#;
        serde_json::from_str(&format!(r#"{{"surface": "stone", {zones}, "displacement": {{"zone": "rocks", "rules": [{rule}]{more}}}}}"#)).unwrap()
    };
    let palette = tp_voxel::Palette::new();
    let none = Default::default();
    let ctx = tp_scene::GeneratorContext::simple(1, &palette, "stone", &none);
    let good = r#"{"shape": "columns", "size": [100, 300], "depth": 20}"#;
    let made = |more: &str, rule: &str| tp_scene::TerrainGenerator::new(&params(more, rule), [16, 16, 16], &ctx);
    assert!(made("", good).is_ok());
    for (more, rule, why) in [
        ("", r#"{"shape": "columns", "size": [4, 300], "depth": 20}"#, "rules[0].size"),
        ("", r#"{"shape": "strata", "size": [100, 100], "depth": 600}"#, "rules[0].depth"),
        ("", r#"{"shape": "ridged", "size": [100, 100], "depth": 30, "wear": 4}"#, "a noise has no blocks"),
        ("", r#"{"shape": "columns", "size": [100, 300], "depth": 20, "crack": [80, 10]}"#, "crack"),
        (r#", "outside": "nowhere""#, good, "unknown zone 'nowhere'"),
        (r#", "bend": {"size": [4, 4], "by": [1, 1]}"#, good, "bend"),
    ] {
        let e = match made(more, rule) {
            Ok(_) => panic!("{rule}{more} accepted"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains(why), "{rule}{more}: {e}");
    }
}

/// Writes slices for the eye, and the time of a column with and without (`--ignored --nocapture`, `OUT=<dir> SCENES=<dir> SCENE=<id>`).
#[test]
#[ignore]
fn dump() {
    let dir = std::env::var("SCENES").map_or_else(|_| scenes(), Into::into);
    let id = std::env::var("SCENE").unwrap_or("test-cliffs".into());
    let out = std::env::var("OUT").expect("OUT");
    let n = |k: &str, d: i32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (cx0, cx1, vz) = (n("CX0", -40), n("CX1", 40), n("VZ", 700));
    let t0 = Instant::now();
    for with in [true, false] {
        let mut job = job_of(&dir, &id, with);
        println!("made in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let (rows, lo, hi) = slice(&mut job, cx0, cx1, vz);
        println!("displaced {with}: {:.2} ms a column, heights {lo}..{hi}", t.elapsed().as_secs_f64() * 1e3 / (cx1 - cx0) as f64);
        let mut pgm = format!("P5 {} {} 255\n", rows[0].len(), rows.len()).into_bytes();
        for r in &rows {
            pgm.extend(r.iter().map(|&m| if m == 0 { 235 } else if m == 255 { 60 } else { 90 + m.wrapping_mul(37) % 80 }));
        }
        std::fs::write(format!("{out}/slice-{with}.pgm"), pgm).unwrap();
    }
}

/// What a column costs by how steep it is, as the game first makes it (shallow), one thread (`--ignored --nocapture`, `SCENES=<dir>
/// SCENE=<id> AT=<x,z> N=<columns a side>`): the columns `N`×`N` around a place (m), as the scene has them.
#[test]
#[ignore]
fn cost() {
    let dir = std::env::var("SCENES").map_or_else(|_| scenes(), Into::into);
    let id = std::env::var("SCENE").unwrap_or("test-cliffs".into());
    let at: Vec<f64> = std::env::var("AT").unwrap_or("15,2".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let n: i32 = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut job = job_of(&dir, &id, true);
    let (cx, cz) = job.chunk_of(at[0], at[1]);
    // (a first one: what the job makes once)
    job.generate_column_with_extent(cx, cz, true).unwrap();
    let mut by: std::collections::BTreeMap<&str, (f64, f64, u32, u64)> = Default::default();
    let mut all: Vec<f64> = Vec::new();
    let mut hash = 0u64;
    for k in 0..n * n {
        let (x, z) = (cx - n / 2 + k % n, cz - n / 2 + k / n);
        let t = Instant::now();
        let (_, v) = job.generate_column_with_extent(x, z, true).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let [lo, hi] = job.column_relief(x, z).unwrap().range();
        let name = match (hi - lo) / SIDE as f64 {
            r if r < 0.5 => "1 gentle (<27 deg)",
            r if r < 1.5 => "2 slope (27-56)",
            r if r < 4.0 => "3 steep (56-76)",
            _ => "4 wall (>76)",
        };
        let e = by.entry(name).or_default();
        (e.0, e.1, e.2, e.3) = (e.0 + ms, e.1.max(ms), e.2 + 1, e.3 + v.solid_count);
        all.push(ms);
        for key in v.bricks.keys().chain(v.uniform.keys()) {
            let cells = v.brick_data(*key);
            let h = cells.iter().fold(key.0 as u64 ^ ((k as u64) << 40), |h, &m| (h ^ m as u64).wrapping_mul(0x100_0000_01b3));
            hash = hash.wrapping_add(h);
        }
    }
    println!("{id}: cells {hash:016x}");
    all.sort_by(f64::total_cmp);
    println!("{id}: {:.2} ms a column of {}, median {:.2}, 95 % under {:.2}", all.iter().sum::<f64>() / all.len() as f64, all.len(), all[all.len() / 2], all[all.len() * 95 / 100]);
    for (name, (sum, most, count, _)) in by {
        println!("  {name}: {:.2} ms, {most:.2} at most, {count} columns", sum / count as f64);
    }
}
