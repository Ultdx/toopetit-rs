//! A relief a game gives tile by tile is the map it was cut from, held whole: the same heights to the bit, the same bounds up to a tile and
//! safe ones above, the same zones, hence the same matter; each tile made once, whoever asks. Larger cells read coarser tiles: what one
//! tells surely there holds for every finer one.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use tp_math::Mulberry32;
use tp_scene::heightmap::{HeightGrid, HeightmapSpec, build_height_grid, grid_at, grid_range, grid_range_here};
use tp_scene::{
    FsAssetSource, GivenRelief, ReliefTile, TILE_BORDER, TILE_NODES, TILE_SIDE, TerrainChunkJob, TerrainSpec, TileAt, ZONE_SIDE, ZONE_STRIDE, load_scene,
};
use tp_voxel::{NodeContent, SparseVolume};

/// A map cut into tiles, and a zone every `ZONE_STRIDE` nodes of it.
struct Cut {
    origin: [i32; 2],
    step: i32,
    size: [i32; 2],
    heights: Arc<[f32]>,
    zone: Vec<u8>,
    names: Vec<String>,
    /// How far over and under each coarse tile its slack is told besides (voxels).
    wide: f32,
    asked: AtomicUsize,
    which: Mutex<Vec<TileAt>>,
}

impl Cut {
    fn new(origin: [i32; 2], step: i32, size: [i32; 2], heights: Arc<[f32]>) -> Self {
        let [nx, nz] = Self::zone_size(size);
        // (patches, and land without any)
        let weight = |i: i32, j: i32| if (i / 23 + j / 19) % 3 == 0 { 0.0 } else { (128.0 + 190.0 * (i as f64 * 0.31).sin() * (j as f64 * 0.23).cos()).clamp(0.0, 255.0) };
        let zone = (0..nx * nz).map(|k| weight(k % nx, k / nx) as u8).collect();
        Self { origin, step, size, heights, zone, names: vec!["wood".into()], wide: 0.0, asked: AtomicUsize::new(0), which: Mutex::default() }
    }

    fn zone_size(size: [i32; 2]) -> [i32; 2] {
        size.map(|n| (n - 1) / ZONE_STRIDE + 1)
    }

    fn height(&self, i: i32, j: i32) -> f32 {
        self.heights[(i.clamp(0, self.size[0] - 1) + self.size[0] * j.clamp(0, self.size[1] - 1)) as usize]
    }
}

impl GivenRelief for Cut {
    fn print(&self) -> u64 {
        1
    }
    fn step(&self) -> i32 {
        self.step
    }
    fn extent(&self) -> [[i32; 2]; 2] {
        [self.origin, [0, 1].map(|a| self.origin[a] + (self.size[a] - 1) * self.step)]
    }
    fn zones(&self) -> &[String] {
        &self.names
    }
    fn tile(&self, at: TileAt, out: &mut ReliefTile) {
        self.asked.fetch_add(1, Ordering::Relaxed);
        self.which.lock().unwrap().push(at);
        let far = 1 << at.level;
        let (x0, z0) = (at.x * TILE_NODES, at.z * TILE_NODES);
        let n = TILE_SIDE as i32;
        out.heights = (0..n * n).map(|k| self.height((x0 + k % n - TILE_BORDER) * far, (z0 + k / n - TILE_BORDER) * far)).collect();
        // (how far the map's own nodes stand from this tile's, read straight between them)
        if at.level > 0 {
            for j in 0..TILE_NODES * far {
                for i in 0..TILE_NODES * far {
                    let (a, b) = (x0 + i / far, z0 + j / far);
                    let (fx, fz) = ((i % far) as f32 / far as f32, (j % far) as f32 / far as f32);
                    let h = |i: i32, j: i32| self.height(i * far, j * far);
                    let here = (h(a, b) * (1.0 - fx) + h(a + 1, b) * fx) * (1.0 - fz) + (h(a, b + 1) * (1.0 - fx) + h(a + 1, b + 1) * fx) * fz;
                    let d = self.height(x0 * far + i, z0 * far + j) - here;
                    out.slack = [out.slack[0].max(0.01 - d), out.slack[1].max(0.01 + d)];
                }
            }
        }
        if at.level > 0 {
            out.slack = out.slack.map(|s| s + self.wide);
        }
        let [nx, nz] = Self::zone_size(self.size);
        let side = ZONE_SIDE as i32;
        let (zx, zz) = (x0 / ZONE_STRIDE, z0 / ZONE_STRIDE);
        let read = |i: i32, j: i32| if i < nx && j < nz { self.zone[(i + nx * j) as usize] } else { 0 };
        let zone: Vec<u8> = (0..side * side).map(|k| read((zx + k % side) * far, (zz + k / side) * far)).collect();
        let reach = (side - 1) * far + 1;
        if (0..reach * reach).any(|k| read(zx * far + k % reach, zz * far + k / reach) > 0) {
            out.zones.push((0, zone));
        }
    }
}

fn grids(size: [i32; 2], shape: &str, outside: bool) -> (HeightGrid, HeightGrid, Arc<Cut>) {
    let (origin, step) = ([-5_003, 811], 12);
    let mut r = Mulberry32::new(7);
    let heights: Arc<[f32]> = (0..size[0] * size[1])
        .map(|k| (900.0 + 700.0 * ((k % size[0]) as f64 * 0.05).sin() * ((k / size[0]) as f64 * 0.07).cos() + 90.0 * r.next_f64()) as f32)
        .collect();
    let mut map = json!({ "origin": origin, "step": step, "size": size, "mode": "replace", "shape": shape, "roughness": 3.0 });
    if outside {
        map["outside"] = json!({ "height": 120.0, "fade": 300.0 });
    }
    let spec: HeightmapSpec = serde_json::from_value(map).unwrap();
    let whole = build_height_grid(Some(&HeightmapSpec { raw_f32: Some(Arc::clone(&heights)), ..spec.clone() })).unwrap().unwrap();
    let cut = Arc::new(Cut::new(origin, step, size, heights));
    let tiles = build_height_grid(Some(&HeightmapSpec { given: Some(tp_scene::Given(Arc::clone(&cut) as _)), ..spec })).unwrap().unwrap();
    (whole, tiles, cut)
}

#[test]
fn heights_and_bounds_are_those_of_the_map_held_whole() {
    let mut r = Mulberry32::new(3);
    let mut within = Mulberry32::new(4);
    for size in [[333, 205], [129, 64], [65, 2]] {
        for shape in ["smooth", "linear", "facets"] {
            for outside in [false, true] {
                let (whole, tiles, _) = grids(size, shape, outside);
                let long = size.map(|n| (n * 12) as f64);
                // (over the map and about it, on its nodes and between them)
                let mut place = |a: usize| [-5_003.0, 811.0][a] - 400.0 + (long[a] + 800.0) * r.next_f64();
                for k in 0..20_000 {
                    let (mut x, mut z) = (place(0), place(1));
                    if k % 3 == 0 {
                        (x, z) = (x.floor(), z.floor());
                    }
                    let (a, b) = (grid_at(&whole, x, z), grid_at(&tiles, x, z));
                    assert!(a.to_bits() == b.to_bits(), "{size:?} {shape}, {x}, {z}: {a}, by tiles {b}");
                }
                for k in 0..3_000 {
                    let (x, z) = (place(0), place(1));
                    let (w, d) = (3.0 * 1.7f64.powi(k % 14), 3.0 * 1.7f64.powi(k / 14 % 14));
                    let (a, b) = (grid_range(&whole, x, x + w, z, z + d), grid_range(&tiles, x, x + w, z, z + d));
                    // (over some tiles its bounds are tighter than the map's, whose blocks are larger: what stands there is within them)
                    for _ in 0..12 {
                        let h = grid_at(&whole, x + w * within.next_f64(), z + d * within.next_f64());
                        assert!(h >= b[0] - 1e-3 && h <= b[1] + 1e-3, "{size:?} {shape}, {x}, {z}, {w} by {d}: {h}, by tiles {b:?}");
                    }
                    // (two blocks of a tile's nodes at most: from its own nodes)
                    if w.max(d) < 60.0 * 12.0 {
                        assert!(a[..2] == b[..2], "{size:?} {shape}, {x}, {z}, {w} by {d}: {a:?}, by tiles {b:?}");
                    }
                }
            }
        }
    }
}

/// The job of a terrain of `test-cliffs`.
fn job(spec: &TerrainSpec) -> TerrainChunkJob {
    let s = load_scene("test-cliffs", &FsAssetSource::new(scenes())).expect("scene");
    TerrainChunkJob::new(spec.clone(), s.description.seed, s.description.prefabs.clone(), s.palette.clone())
}

fn scenes() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes")
}

/// `test-cliffs`, its relief made a map of `size` nodes 12 voxels apart about the place it looks at: held whole, and given.
fn cliffs(size: [i32; 2]) -> Option<[TerrainSpec; 2]> {
    cliffs_told(size, 0.0)
}

/// [`cliffs`], the slack of the given one's tiles `wide` voxels more.
fn cliffs_told(size: [i32; 2], wide: f32) -> Option<[TerrainSpec; 2]> {
    if !scenes().is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut s = load_scene("test-cliffs", &FsAssetSource::new(scenes())).expect("scene");
    let mut spec = s.description.terrain.take().expect("terrain");
    let origin = size.map(|n| -(n / 2) * 12);
    let mut first = job(&spec);
    let o = spec.origin;
    let mut height = |i: i32, j: i32| {
        let at = |v: i32, k: i32| (v + 12 * k) as f64 * 0.01;
        (first.pristine_height(o[0] + at(origin[0], i), o[2] + at(origin[1], j)).unwrap() - o[1]) * 100.0
    };
    let heights: Arc<[f32]> = (0..size[0] * size[1]).map(|k| height(k % size[0], k / size[0]) as f32).collect();
    // (the curves are in these heights already; a zone of the map's own, and the matter it lays)
    let p = &mut spec.generator.params;
    p.remove("curves");
    p["rules"].as_array_mut().unwrap().insert(0, json!({ "zone": "wood", "surface": "c-path", "slopeBelow": 0.8 }));
    let cut = Cut { wide, ..Cut::new(origin, 12, size, Arc::clone(&heights)) };
    let mut given = spec.clone();
    given.generator.params.insert("heightmap".into(), json!({ "outside": { "height": 200.0, "fade": 800.0 } }));
    let mut whole = given.clone();
    whole.generator.params.insert(
        "heightmap".into(),
        json!({ "origin": origin, "step": 12, "size": size, "file": "cut.bin", "mode": "replace", "outside": { "height": 200.0, "fade": 800.0 } }),
    );
    whole.resolved_grids.heightmap = Some(heights);
    whole.resolved_grids.zone_grids.insert("wood".into(), cut.zone.clone().into());
    let zone = json!({ "id": "wood", "cell": 12 * ZONE_STRIDE, "grid": { "origin": origin, "size": Cut::zone_size(size), "file": "wood.bin" } });
    whole.generator.params["zones"].as_array_mut().unwrap().push(zone);
    given.give_relief(Arc::new(cut)).unwrap();
    Some([whole, given])
}

#[test]
fn the_same_map_makes_the_same_matter_by_tiles() {
    let Some(specs) = cliffs([533, 405]) else { return };
    let [mut whole, mut given] = specs.each_ref().map(job);
    let mut seen = std::collections::BTreeSet::new();
    for (cx, cz) in [(-6, -4), (-3, 2), (0, 0), (2, -5), (5, 3), (9, 1), (51, 0), (-52, -39)] {
        let (a, b) = (whole.generate_column_whole(cx, cz).unwrap(), given.generate_column_whole(cx, cz).unwrap());
        assert_eq!((a.0, a.1.dims), (b.0, b.1.dims), "column {cx}, {cz}: where it stands");
        for k in 0..a.1.dims.x * a.1.dims.y * a.1.dims.z {
            let (x, y, z) = (k % 64, k / 4096, k / 64 % 64);
            let (m, n) = (a.1.get(x, y, z), b.1.get(x, y, z));
            assert_eq!(m, n, "column {cx}, {cz} at {x}, {y}, {z}");
            seen.insert(m);
        }
    }
    assert!(seen.len() >= 4, "matters met: {seen:?}");
    // (the tree's nodes that read the finest level)
    for k in 0..=3u32 {
        let size = 16 << k;
        for (x, z) in [(-700, 300), (40, -90), (1_300, 900), (3_190, 2_400)] {
            let h = whole.pristine_height(x as f64 * 0.01, z as f64 * 0.01).unwrap();
            let y = ((h + 30.0) * 100.0) as i32;
            for up in -1..=1 {
                let at = [x, y, z].map(|v: i32| v.div_euclid(size));
                let a = whole.generate_node(k, at[0], at[1] + up, at[2], false).unwrap();
                let b = given.generate_node(k, at[0], at[1] + up, at[2], false).unwrap();
                assert!(a.content == b.content, "node {at:?} + {up} of level {k}");
            }
        }
    }
}

/// What a coarse tile tells surely holds at every finer level: its heights' bounds, a zone nowhere or everywhere.
#[test]
fn what_a_level_tells_holds_for_the_finer_ones() {
    let mut r = Mulberry32::new(11);
    for shape in ["smooth", "linear", "facets"] {
        let (_, tiles, _) = grids([1_200, 900], shape, true);
        let grids: Vec<HeightGrid> = (0..14).map(|k| tiles.at_scale(1 << k).unwrap_or_else(|| tiles.clone())).collect();
        let levels: Vec<u32> = grids.iter().map(|g| g.level).collect();
        assert_eq!(levels, [0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5], "nodes at most two cells apart");
        for n in 0..4_000 {
            let k = 4 + n % 8;
            let side = (16 << k) as f64;
            let at = [0, 1].map(|a| (([-5_003.0, 811.0][a] - 900.0 + r.next_f64() * [16_200.0, 12_600.0][a]) / side).floor() * side);
            let [lo, hi, _] = grid_range(&grids[k], at[0], at[0] + side, at[1], at[1] + side);
            for finer in 0..k {
                for _ in 0..4 {
                    let p = at.map(|v| v + r.next_f64() * side);
                    let h = grid_at(&grids[finer], p[0], p[1]);
                    assert!(h >= lo - 1e-3 && h <= hi + 1e-3, "{shape}, at {p:?} of a box of {side} at {at:?}: {h} at scale {finer}, {lo} to {hi} told at {k}");
                }
            }
        }
    }
}

/// What a level tells of itself alone (`grid_range_here`) holds the surface it reads, box by box, from one voxel column to some tiles: what is searched
/// and filled by it misses none of its matter.
#[test]
fn what_a_level_tells_of_itself_holds_there() {
    let mut r = Mulberry32::new(5);
    for shape in ["smooth", "linear", "facets"] {
        let (_, tiles, _) = grids([1_200, 900], shape, true);
        let (mut least, mut tighter) = (f64::INFINITY, 0);
        for scale in [0, 4, 5, 6, 7, 8] {
            let grid = tiles.at_scale(1 << scale).unwrap_or_else(|| tiles.clone());
            for n in 0..6_000 {
                let side = [0, 1, 7, 64, 900, 9_000][n % 6] as f64;
                let at = [0, 1].map(|a| ([-5_003.0, 811.0][a] - 900.0 + r.next_f64() * [16_200.0, 12_600.0][a]).floor());
                let [lo, hi, _] = grid_range_here(&grid, at[0], at[0] + side, at[1], at[1] + side);
                let wide = grid_range(&grid, at[0], at[0] + side, at[1], at[1] + side);
                assert!(lo >= wide[0] && hi <= wide[1]);
                tighter += (hi - lo < wide[1] - wide[0]) as u32;
                for corner in 0..12 {
                    let p = [0, 1].map(|a| at[a] + if corner < 4 { (corner >> a & 1) as f64 * side } else { r.next_f64() * side });
                    let h = grid_at(&grid, p[0], p[1]);
                    least = least.min(h - lo).min(hi - h);
                    assert!(h >= lo - 1e-3 && h <= hi + 1e-3, "{shape}, at {p:?} of a box of {side} at {at:?}: {h}, {lo} to {hi} told at scale {scale}");
                }
            }
        }
        println!("{shape}: {least:.4} voxels within its bounds at the nearest, {tighter} boxes of 36,000 tighter than for every level");
        assert!(tighter > 10_000);
    }
}

/// `cliffs`, its rock on the zone the map has, the given one's in the second.
fn rock(size: [i32; 2]) -> Option<[TerrainSpec; 2]> {
    let mut specs = cliffs(size)?;
    for s in &mut specs {
        s.generator.params["displacement"]["zone"] = json!("wood");
    }
    Some(specs)
}

/// The rock of a zone that is given is told by tiles: the same whatever is asked first, the one the nodes of the tree have, and that of the map
/// held whole but for what its guides are told by (its own zones, a little finer).
#[test]
fn the_rock_of_a_given_zone() {
    let (Some([whole, given]), Some([bare, _]), Some([_, again])) = (rock([533, 405]), cliffs([533, 405]), rock([533, 405])) else { return };
    let mut bare = bare;
    bare.generator.params.remove("displacement");
    let [mut whole, mut bare, mut given, mut again] = [&whole, &bare, &given, &again].map(job);
    let columns: Vec<(i32, i32)> = (0..24).map(|k| (-20 + 8 * (k % 6), -12 + 7 * (k / 6))).collect();
    let mut kept = Vec::new();
    let (mut moved, mut apart) = (0, 0);
    for &(cx, cz) in &columns {
        let of = [&mut whole, &mut bare, &mut given].map(|j| j.generate_column_whole(cx, cz).unwrap());
        let at = |c: usize, x: i32, y: i32, z: i32| {
            let (base, v) = (of[c].0, &of[c].1);
            let y = y - base;
            if y < 0 { 1 } else if y >= v.dims.y { 0 } else { (v.get(x, y, z) != 0) as i32 }
        };
        let (lo, hi) = (of.iter().map(|c| c.0).min().unwrap(), of.iter().map(|c| c.0 + c.1.dims.y).max().unwrap());
        for y in lo..hi {
            for k in 0..64 * 64 {
                let [w, b, g] = [0, 1, 2].map(|c| at(c, k % 64, y, k / 64));
                (moved, apart) = (moved + (w != b) as usize, apart + (g != w) as usize);
            }
        }
        kept.push(of.into_iter().nth(2).unwrap());
    }
    assert!(moved > 100_000 && apart * 6 < moved, "{moved} voxels moved by the rock of the map held whole, {apart} not the given one's");
    for (&(cx, cz), was) in columns.iter().zip(&kept).rev() {
        let now = again.generate_column_whole(cx, cz).unwrap();
        assert!((now.0, now.1.dims) == (was.0, was.1.dims) && same(&now.1, &was.1), "column {cx}, {cz} asked in another order");
    }
}

fn same(a: &SparseVolume, b: &SparseVolume) -> bool {
    let d = a.dims;
    (0..d.x * d.y * d.z).all(|k| a.get(k % d.x, k / d.x / d.z, k / d.x % d.z) == b.get(k % d.x, k / d.x / d.z, k / d.x % d.z))
}

/// A node told all of one matter, or empty, is so in every finer node of it: a tree stops there.
#[test]
fn what_is_whole_from_afar_is_whole_from_near() {
    let (Some([_, plain]), Some([_, rock])) = (cliffs([533, 405]), rock([533, 405])) else { return };
    whole_from_near(&plain);
    whole_from_near(&rock);
}

fn whole_from_near(spec: &TerrainSpec) {
    let mut job = job(spec);
    let mut r = Mulberry32::new(21);
    let (mut whole, mut matters) = (0, std::collections::BTreeSet::new());
    while whole < 100 {
        let k = 4 + (r.next_f64() * 4.0) as u32;
        let size = 16 << k;
        let [x, z] = [0, 1].map(|a| ((r.next_f64() - 0.5) * [6_000.0, 4_500.0][a]) as i32);
        let h = job.pristine_height(x as f64 * 0.01, z as f64 * 0.01).unwrap();
        let y = ((h + 30.0) * 100.0) as i32 + ((r.next_f64() - 0.5) * 4.0 * size as f64) as i32;
        let at = [x, y, z].map(|v: i32| v.div_euclid(size));
        if at[1] < 0 {
            continue;
        }
        let content = job.generate_node(k, at[0], at[1], at[2], false).unwrap().content;
        if matches!(content, NodeContent::Detailed(_)) {
            continue;
        }
        whole += 1;
        matters.insert(format!("{content:?}"));
        for _ in 0..6 {
            let finer = (r.next_f64() * k as f64) as u32;
            let n = 1 << (k - finer);
            let of = at.map(|v| v * n + (r.next_f64() * n as f64) as i32);
            let there = job.generate_node(finer, of[0], of[1], of[2], false).unwrap().content;
            assert!(there == content, "node {at:?} of level {k} is {content:?}, node {of:?} of level {finer} is not");
        }
    }
    assert!(matters.len() >= 2, "{matters:?}");
}

/// A plant seen from afar, placed by a coarse tile, is the one that stands there seen from near: the same name, at the same place but for its
/// height. A tree felled is felled from everywhere.
#[test]
fn a_plant_is_the_same_from_afar() {
    let Some([_, mut spec]) = cliffs([533, 405]) else { return };
    // (trees in the map's zone, kept off slopes, and bushes around them)
    let tree = json!({ "generator": { "type": "tree", "params": { "depth": 3 } }, "material": "wood", "placeMode": "centre", "physics": { "boxBudget": 2 } });
    let rule = |more: serde_json::Value| {
        let mut r = tree.clone();
        r.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        r
    };
    spec.scatter = serde_json::from_value(json!([
        rule(json!({ "id": "pine", "dims": [360, 450, 360], "density": 0.05, "zone": "wood", "slope": [0, 30] })),
        rule(json!({ "id": "bush", "dims": [90, 90, 90], "density": 1.5, "around": { "rule": "pine", "radius": [1.0, 4.0] } })),
    ]))
    .unwrap();
    let mut near = job(&spec);
    let mut far = job(&spec);
    let (lo, hi) = ([-2_600.0, -10_000.0, -2_000.0], [2_600.0, 20_000.0, 2_000.0]);
    let by_name = |list: Vec<tp_scene::scatter::RegionInstance>| list.into_iter().map(|s| (s.id, s.position)).collect::<std::collections::BTreeMap<_, _>>();
    let fine = by_name(near.instances_in_lod(lo, hi, 0, false));
    // (those at the edge of their zone or of the slopes they grow on may be on one side from near, on the other from afar: this map's zone
    // changes every 2 m, read here every 4)
    for (dim, share) in [(8, 0.95), (16, 0.9), (32, 0.75)] {
        let coarse = by_name(far.instances_in_lod(lo, hi, dim, false));
        let (mut both, mut off) = (0, 0.0f64);
        for (id, at) in &coarse {
            let Some(there) = fine.get(id) else { continue };
            both += 1;
            let d = (at[0] - there[0]).hypot(at[2] - there[2]);
            assert!(d < 0.3, "{id}: {at:?} from afar, {there:?} from near");
            off = off.max((at[1] - there[1]).abs());
        }
        println!("least size {dim}: {both} plants of {} from near, {} from afar, {off:.2} m off in height at most", fine.len(), coarse.len());
        assert!(fine.len() > 50 && both as f64 > share * fine.len().max(coarse.len()) as f64);
        assert!(off > 0.0 && off < 0.5, "placed by a coarser tile, {off} m off");
    }
}

/// The tiles a node is told to read are all it reads: its cells and their border, its bounds, its zones, what its rock may be moved from.
/// A plant on cut rock seen from afar looks for its ground in the surface its level reads, not in all that its finer ones may have: a game's slack is
/// hundreds of metres by a cliff, and each plant searched as much of nothing (a forest's took minutes, the ground under it coarse meanwhile).
#[test]
fn a_wide_slack_costs_a_plant_nothing() {
    let mut told = Vec::new();
    for wide in [0.0, 30_000.0] {
        let Some([_, mut spec]) = cliffs_told([533, 405], wide) else { return };
        spec.generator.params["displacement"]["zone"] = json!("wood");
        spec.scatter = serde_json::from_value(json!([{
            "id": "bush", "generator": { "type": "tree", "params": { "depth": 3 } }, "material": "wood", "dims": [90, 90, 90], "density": 0.5,
            "placeMode": "centre", "physics": { "boxBudget": 2 }, "slope": [0, 80]
        }]))
        .unwrap();
        let mut job = job(&spec);
        let (lo, hi) = ([-2_600.0, -10_000.0, -2_000.0], [2_600.0, 60_000.0, 2_000.0]);
        // (its tiles made first, its slack's finest looked for)
        job.instances_in_lod(lo, hi, 64, false);
        let began = std::time::Instant::now();
        let list = job.instances_in_lod(lo, hi, 32, false);
        told.push((began.elapsed().as_secs_f64(), list.into_iter().map(|s| (s.id, s.position)).collect::<Vec<_>>()));
    }
    let [(near, as_told), (far, as_wide)] = [&told[0], &told[1]];
    println!("{} plants: {:.1} ms, with 300 m of slack {:.1} ms", as_told.len(), near * 1000.0, far * 1000.0);
    assert!(as_told.len() > 500 && as_told == as_wide);
    assert!(*far < 6.0 * near + 0.05, "{near} s, {far} s with a wide slack");
}

#[test]
fn a_node_reads_the_tiles_it_is_told() {
    let heights: Arc<[f32]> = vec![100.0; 2_000 * 1_500].into();
    let mut r = Mulberry32::new(5);
    let (mut most, mut past) = (0, 0);
    for n in 0..600 {
        let k = n % 13;
        let reach = [0, 90, 400][(n / 13 % 3) as usize];
        let cut = Arc::new(Cut::new([-5_003, 811], 12, [2_000, 1_500], Arc::clone(&heights)));
        let spec: HeightmapSpec = serde_json::from_value(json!({ "origin": [-5_003, 811], "step": 12, "size": [2_000, 1_500], "mode": "replace" })).unwrap();
        let finest = build_height_grid(Some(&HeightmapSpec { given: Some(tp_scene::Given(Arc::clone(&cut) as _)), ..spec })).unwrap().unwrap();
        let s = 1i32 << k;
        let side = 16 * s;
        let [x, z] = [0, 1].map(|a| (([-5_003.0, 811.0][a] - 500.0 + r.next_f64() * [25_000.0, 19_000.0][a]) / side as f64).floor() as i32);
        let told = finest.node_tiles(k, x, z, reach).unwrap();
        let grid = finest.at_scale(s).unwrap_or_else(|| finest.clone());
        assert_eq!(told.level, grid.level);
        let mut zones = tp_scene::zones::ZoneMaps::empty();
        zones.give(&finest).unwrap();
        let zones = zones.at_level_of(&grid).unwrap_or(zones);
        let (sf, e) = (s as f64, reach as f64);
        let at = |b: i32, c: i32| ((b * 16 + c) as f64 + 0.5) * sf - 0.5;
        for j in -1..=16 {
            for i in -1..=16 {
                for (dx, dz) in [(0.0, 0.0), (-e, e), (e, -e)] {
                    grid_at(&grid, at(x, i) + dx, at(z, j) + dz);
                }
                tp_scene::zones::zone_weight(&zones, 0, at(x, i), at(z, j));
            }
        }
        let span = |b: i32| (((b * 16) as f64 - 1.5) * sf - 0.5 - e, ((b * 16) as f64 + 17.5) * sf - 0.5 + e);
        let ((x0, x1), (z0, z1)) = (span(x), span(z));
        grid_range(&grid, x0, x1, z0, z1);
        tp_scene::zones::zone_span(&zones, 0, x0, x1, z0, z1);
        let told: Vec<TileAt> = told.iter().collect();
        for read in cut.which.lock().unwrap().iter() {
            // (over a reach of some tiles the processor's bounds come from a coarser one)
            assert!(told.contains(read) || (reach == 400 && read.level as u32 > grid.level), "node {x}, {z} of level {k}, reach {reach}: {read:?} read, told {told:?}");
        }
        most = most.max(told.len());
        past += (x * side < -5_003 || z * side < 811) as usize;
    }
    assert!(past > 20 && most >= 9, "{past} past the edge, {most} tiles at most");
}

#[test]
fn a_tile_is_made_once_whoever_asks() {
    let (whole, tiles, cut) = grids([641, 641], "smooth", false);
    std::thread::scope(|s| {
        for t in 0..8 {
            let (whole, tiles) = (&whole, &tiles);
            s.spawn(move || {
                let mut r = Mulberry32::new(t % 2);
                for _ in 0..40_000 {
                    let (x, z) = (-5_003.0 + 7_680.0 * r.next_f64(), 811.0 + 7_680.0 * r.next_f64());
                    assert_eq!(grid_at(whole, x, z), grid_at(tiles, x, z));
                }
            });
        }
    });
    let made = tiles.tiles.as_ref().unwrap().made();
    assert_eq!((made, cut.asked.load(Ordering::Relaxed)), (made, made));
    assert!(made <= 11 * 11, "{made} tiles of a map of 11 by 11");
}

#[test]
fn what_is_given_wrong_is_told() {
    let heights: Arc<[f32]> = vec![0.0; 25].into();
    let Some([spec, _]) = cliffs([65, 65]) else { return };
    let give = |step: i32, size: i32, name: &str| {
        let mut cut = Cut::new([0, 0], step, [size, size], Arc::clone(&heights));
        cut.names = vec![name.into()];
        let mut s = spec.clone();
        s.give_relief(Arc::new(cut)).and_then(|_| job(&s).column_relief(0, 0).map(|_| ()))
    };
    assert!(give(2, 5, "wood").is_err(), "a step under 4");
    assert!(give(12, 1, "wood").is_err(), "one node");
    let e = give(12, 5, "rocks").unwrap_err().to_string();
    assert!(e.contains("rocks"), "the name of one of the scene's zones: {e}");
}

/// What a column costs by each way, on one thread then on six: `cargo test --release -p tp-scene --test given_relief -- --ignored --nocapture`.
#[test]
#[ignore]
fn what_a_column_costs() {
    let (Some(plain), Some(rock)) = (cliffs([1_601, 1_201]), rock([1_601, 1_201])) else { return };
    column_costs("rock on the scene's zone", plain);
    column_costs("rock on the map's zone", rock);
}

fn column_costs(what: &str, specs: [TerrainSpec; 2]) {
    let columns: Vec<(i32, i32)> = (0..240).map(|k| (k % 20 - 10, k / 20 - 6)).collect();
    let run = |spec: &TerrainSpec, threads: usize| {
        // (each thread its own job, its first column, which makes the map, out of the count)
        let mut jobs: Vec<TerrainChunkJob> = (0..threads).map(|_| job(spec)).collect();
        jobs.iter_mut().for_each(|j| drop(j.generate_column_whole(40, 40).unwrap()));
        let began = std::time::Instant::now();
        std::thread::scope(|s| {
            for (t, j) in jobs.iter_mut().enumerate() {
                let mine = columns.iter().skip(t).step_by(threads);
                s.spawn(move || mine.for_each(|&(cx, cz)| drop(j.generate_column_whole(cx, cz).unwrap())));
            }
        });
        began.elapsed().as_secs_f64() * 1000.0 / columns.len() as f64 * threads as f64
    };
    for threads in [1, 6] {
        for round in 0..4 {
            let ms: Vec<String> = specs.iter().map(|s| format!("{:.3}", run(s, threads))).collect();
            println!("{what}, {threads} thread(s), round {round}: held whole, by tiles: {} ms a column and thread", ms.join(", "));
        }
    }
}
