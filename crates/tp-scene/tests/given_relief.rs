//! A relief a game gives tile by tile is the map it was cut from, held whole: the same heights to the bit, the same bounds up to a tile and
//! safe ones above, the same zones, hence the same matter; each tile made once, whoever asks.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use tp_math::Mulberry32;
use tp_scene::heightmap::{HeightGrid, HeightmapSpec, build_height_grid, grid_at, grid_range};
use tp_scene::{
    FsAssetSource, GivenRelief, ReliefTile, TILE_BORDER, TILE_NODES, TILE_SIDE, TerrainChunkJob, TerrainSpec, TileAt, ZONE_SIDE, ZONE_STRIDE, load_scene,
};

/// A map cut into tiles, and a zone every `ZONE_STRIDE` nodes of it.
struct Cut {
    origin: [i32; 2],
    step: i32,
    size: [i32; 2],
    heights: Arc<[f32]>,
    zone: Vec<u8>,
    names: Vec<String>,
    asked: AtomicUsize,
}

impl Cut {
    fn new(origin: [i32; 2], step: i32, size: [i32; 2], heights: Arc<[f32]>) -> Self {
        let [nx, nz] = Self::zone_size(size);
        // (patches, and land without any)
        let weight = |i: i32, j: i32| if (i / 23 + j / 19) % 3 == 0 { 0.0 } else { (128.0 + 190.0 * (i as f64 * 0.31).sin() * (j as f64 * 0.23).cos()).clamp(0.0, 255.0) };
        let zone = (0..nx * nz).map(|k| weight(k % nx, k / nx) as u8).collect();
        Self { origin, step, size, heights, zone, names: vec!["wood".into()], asked: AtomicUsize::new(0) }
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
                    assert!(b[0] <= a[0] && b[1] >= a[1], "{size:?} {shape}, {x}, {z}, {w} by {d}: {a:?}, by tiles {b:?}");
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
    let cut = Cut::new(origin, 12, size, Arc::clone(&heights));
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
    // (the tree's nodes, up to 41 m a side)
    for k in 0..=8u32 {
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
    let Some(specs) = cliffs([1_601, 1_201]) else { return };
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
            println!("{threads} thread(s), round {round}: held whole, by tiles: {} ms a column and thread", ms.join(", "));
        }
    }
}
