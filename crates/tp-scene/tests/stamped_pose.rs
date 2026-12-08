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
