//! A scattered object is the same object for everyone who places it: the renderer's regions (placed in parallel, whole or for the coarse
//! levels alone) hold what the world's columns make, to the bit.

use std::path::Path;

use tp_math::DVec3;
use tp_scene::{FsAssetSource, TerrainChunkJob, build_scene_objects, load_scene, scatter_exclusions};

#[test]
fn the_renderers_regions_hold_the_worlds_scattered_objects() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    for (id, at) in [("test-forest", [137.96, 162.45]), ("test-forest", [-150.0, -140.0]), ("test-forest-core", [250.0, 250.0]), ("test-river", [150.0, -180.0]), ("dunes", [0.0, 0.0])] {
        let loaded = load_scene(id, &FsAssetSource::new(scenes)).unwrap();
        let d = &loaded.description;
        let Some(spec) = d.terrain.clone() else { continue };
        let make = || {
            let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
            job.exclusions = scatter_exclusions(&build_scene_objects(&loaded).unwrap());
            job
        };
        let (x, z) = ((at[0] - spec.origin[0]) * 100.0, (at[1] - spec.origin[2]) * 100.0);
        let (lo, hi) = ([x - 1500.0, -1e9, z - 1500.0], [x + 1500.0, 1e9, z + 1500.0]);
        let mut world = make();
        let mut seen = 0;
        for min_dim in [0, 8, 32, 128] {
            let mut job = make();
            job.warm_regions_lod(&[(lo, hi, min_dim)]);
            for s in job.instances_in_lod(lo, hi, min_dim, false) {
                let o = world.instances(s.col_x, s.col_z, None);
                let Some(o) = o.iter().find(|o| o.rule_index == s.rule_index && o.index == s.index) else {
                    panic!("{id}: {} is drawn, its column does not have it", s.id);
                };
                assert_eq!(s.position, o.position, "{id}: {} at {min_dim}", s.id);
                assert_eq!((s.rotation, s.seed, s.dims), (o.rotation, o.seed, o.dims), "{id}: {} at {min_dim}", s.id);
                seen += 1;
            }
        }
        // (and nothing of the world's is missing of the regions)
        let mut job = make();
        job.warm_regions_lod(&[(lo, hi, 0)]);
        let (a, b) = ((x / 64.0).floor() as i32, (z / 64.0).floor() as i32);
        for cx in a - 20..a + 20 {
            for cz in b - 20..b + 20 {
                for o in world.instances(cx, cz, None) {
                    let name = job.instance_id(o.rule_index, cx, cz, o.index);
                    assert!(job.instance_region(cx.div_euclid(16), cz.div_euclid(16)).iter().any(|s| s.id == name), "{id}: {name} is not drawn");
                }
            }
        }
        eprintln!("{id} at {at:?}: {seen} instances alike");
    }
}

/// The terrain's tree stamps an object cell by cell (each cell reads the variant at its centre, turned back by the yaw); drawn as an object
/// at its first change, its voxels must stand where those cells were.
#[test]
fn a_stamped_objects_voxels_stand_where_the_object_draws_them() {
    let scenes = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let mut objects = 0;
    for (id, at) in [("test-forest", [137.96, 162.45]), ("test-river", [150.0, -180.0])] {
        let loaded = load_scene(id, &FsAssetSource::new(scenes)).unwrap();
        let d = &loaded.description;
        let spec = d.terrain.clone().unwrap();
        let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        job.exclusions = scatter_exclusions(&build_scene_objects(&loaded).unwrap());
        let (x, z) = ((at[0] - spec.origin[0]) * 100.0, (at[1] - spec.origin[2]) * 100.0);
        let o = DVec3::from_array(spec.origin);
        let mut seen = std::collections::BTreeSet::new();
        for s in job.instances_in([x - 800.0, -1e9, z - 800.0], [x + 800.0, 1e9, z + 800.0]) {
            if !seen.insert(s.rule_index) {
                continue;
            }
            let v = job.variant_volume(s.rule_index, s.seed, false).unwrap();
            let (mut cells, mut far, mut sum) = (0u32, 0.0f64, DVec3::ZERO);
            for (key, b) in v.bricks.iter().step_by(7) {
                let [bx, by, bz] = key.coords();
                for (i, &m) in b.cells.iter().enumerate().step_by(37) {
                    if m == 0 {
                        continue;
                    }
                    let voxel = DVec3::new((bx * 16) as f64, (by * 16) as f64, (bz * 16) as f64) + DVec3::new((i & 15) as f64, ((i >> 4) & 15) as f64, (i >> 8) as f64) + 0.5;
                    // (where the object draws it, in the terrain's voxels; the voxel the stamp reads for that cell)
                    let p = (DVec3::from_array(s.position) + s.rotation * (voxel * 0.01) - o) * 100.0;
                    let c = p.floor() + 0.5 - DVec3::from_array(s.p);
                    let read = DVec3::new(s.cos * c.x - s.sin * c.z, c.y, s.sin * c.x + s.cos * c.z);
                    far = far.max((read - voxel).abs().max_element());
                    sum += read - voxel;
                    cells += 1;
                }
            }
            let mean = sum / cells as f64;
            assert!(far < 0.75, "{id}: {}: a cell reads a voxel {far:.2} away from the one drawn there", s.id);
            assert!(mean.abs().max_element() < 0.05 || cells < 400, "{id}: {}: drawn {mean:.3} voxels aside over {cells} cells", s.id);
            objects += 1;
        }
    }
    assert!(objects > 8, "{objects} objects");
}

/// The cost of the same selection and spatial queries as a moving batch, after placement.
#[test]
#[ignore = "CPU placement benchmark"]
fn moving_region_queries() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let loaded = load_scene("test-forest", &FsAssetSource::new(dir)).unwrap();
    let d = &loaded.description;
    let mut spec = d.terrain.clone().unwrap();
    let rules = spec.scatter.as_mut().unwrap();
    // Extra inactive rules stress the filters without changing plant density.
    while rules.len() < 512 {
        let mut rule = rules[0].clone();
        rule.id = Some(format!("unused-{}", rules.len()));
        rule.density = 0.0;
        rules.push(rule);
    }
    let (x, z) = ((137.96 - spec.origin[0]) * 100.0, (162.45 - spec.origin[2]) * 100.0);
    let mut job = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), loaded.palette.clone());
    let queries = |step: usize| (0..768).map(|i| {
        let u = (i % 32 + step) as f64 * 32.0;
        let v = (i / 32) as f64 * 32.0;
        let (a, b) = (x - 1024.0 + u, z - 384.0 + v);
        ([a, -1e9, b], [a + 128.0, 1e9, b + 128.0], [0, 8, 16, 32, 64][i % 5])
    }).collect::<Vec<_>>();
    job.warm_regions_lod(&[([x - 2048.0, -1e9, z - 2048.0], [x + 2048.0, 1e9, z + 2048.0], 0)]);
    let mut times = Vec::new();
    let mut hits = [0usize; 32];
    for step in (0..32).chain((0..32).rev()) {
        let batch = queries(step);
        let start = std::time::Instant::now();
        assert!(job.regions_missing(&batch).is_empty());
        let mut n = 0;
        for (lo, hi, dim) in batch {
            assert!(job.regions_there(lo, hi, dim));
            job.instances_in_lod_each(lo, hi, dim, |s, p| {
                std::hint::black_box((s, p));
                n += 1;
            });
        }
        times.push(start.elapsed().as_secs_f64() * 1e3);
        if times.len() <= 32 {
            hits[step] = n;
        } else {
            assert_eq!(hits[step], n);
        }
    }
    times.sort_by(f64::total_cmp);
    let total: usize = hits.iter().sum();
    assert!(total > 0);
    println!("64 batches of 768, {total} hits each way, median {:.3} ms, p95 {:.3} ms", times[31], times[60]);
}

/// Compare candidate identity, position and order for each of the eight child boxes.
fn family(job: &mut TerrainChunkJob, lo: [f64; 3], side: f64, min_dim: i32, group: bool) -> [Vec<(tp_scene::Plant, [f64; 3])>; 8] {
    let mut rows: [Vec<_>; 8] = Default::default();
    if group {
        job.instances_in_lod_octants(lo, lo.map(|v| v + 2.0 * side), min_dim, |o, s, p| rows[o].push((*s, p)));
    } else {
        for (o, row) in rows.iter_mut().enumerate() {
            let from = [0, 1, 2].map(|i| lo[i] + side * ((o >> i) & 1) as f64);
            job.instances_in_lod_each(from, from.map(|v| v+side), min_dim, |s, p| row.push((*s, p)));
        }
    }
    rows
}

fn forest() -> (TerrainChunkJob, [f64; 3]) {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let loaded = load_scene("test-forest", &FsAssetSource::new(dir)).unwrap();
    let d = &loaded.description;
    let spec = d.terrain.clone().unwrap();
    let mut job = TerrainChunkJob::new(spec.clone(), d.seed, d.prefabs.clone(), loaded.palette.clone());
    let (x, z) = ((137.96 - spec.origin[0]) * 100.0, (162.45 - spec.origin[2]) * 100.0);
    let at = job.instances_in_lod([x-1024., -1e9, z-1024.], [x+1024., 1e9, z+1024.], 0, false)
        .into_iter().max_by_key(|s| s.dims[1]).expect("forest stand");
    (job, [0,1,2].map(|i| (at.lo[i] + at.hi[i]) * 0.5))
}

#[test]
fn sibling_scans_match_separate_boxes_even_after_a_tree_is_removed() {
    let (mut job, center) = forest();
    let mut checked = 0;
    for (side, dim) in [(16.,0), (32.,0), (64.,0), (128.,0), (256.,8), (512.,16), (1024.,32)] {
        for shift in [[0.,0.,0.], [0.5,0.,0.5], [-0.5,1.,1.]] {
            let from = [0,1,2].map(|i| center[i] + (shift[i] - 1.0)*side);
            let old = family(&mut job, from, side, dim, false);
            let new = family(&mut job, from, side, dim, true);
            assert_eq!(old, new);
            checked += old.iter().map(Vec::len).sum::<usize>();
        }
    }
    let from = center.map(|v| v - 128.);
    let before = family(&mut job, from, 128., 0, false);
    let s = before.iter().flatten().next().unwrap().0;
    let id = job.instance_id(s.rule(), s.col.0, s.col.1, s.index);
    assert!(job.unstamped.insert(id.clone()));
    let cut = family(&mut job, from, 128., 0, true);
    assert_ne!(before, cut);
    assert_eq!(cut, family(&mut job, from, 128., 0, false));
    assert!(job.unstamped.remove(&id));
    assert_eq!(before, family(&mut job, from, 128., 0, true));
    assert!(checked > 0);
    println!("compared {checked} child candidates and a cut tree");
}

#[test]
#[ignore = "CPU cost of spatial lookups for 64 complete groups of 8 children"]
fn sibling_scan_cost() {
    let (mut job, center) = forest();
    let batches = (0..32).chain((0..32).rev()).map(|step| (0..64).map(|i| {
        let side = (16 << (i % 4)) as f64;
        let delta = [(step-16)*24 + (i%8-4)*64, i%3*72, (i/8-4)*64];
        let lo = [0,1,2].map(|a| ((center[a]+f64::from(delta[a])) / side).floor()*side);
        (lo, side)
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    for &(lo, side) in batches.iter().flatten() {
        assert_eq!(family(&mut job, lo, side, 0, false), family(&mut job, lo, side, 0, true));
    }
    for grouped in [false, true, false, true] {
        let mut times = Vec::new();
        let mut count = 0;
        for batch in &batches {
            let start = std::time::Instant::now();
            for &(lo, side) in batch {
                let rows = std::hint::black_box(family(&mut job, lo, side, 0, grouped));
                count += rows.iter().map(Vec::len).sum::<usize>();
            }
            times.push(start.elapsed().as_secs_f64()*1e3);
        }
        times.sort_by(f64::total_cmp);
        println!("grouped={grouped} batches=64 nodes=512 candidates={count} p50_ms={:.4} p95_ms={:.4}", times[31],times[60]);
    }
}
