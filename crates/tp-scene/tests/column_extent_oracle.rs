//! A column's extent and what lies under it, against the oracle's (`ChunkJob.extent`, `ChunkJob.under`): 25 columns of five
//! scenes, the oracle's dumped under Node (`tests/data/column-extents.json`: cx, cz, base, height, under's height and matter).

use std::path::Path;

use tp_scene::{FsAssetSource, TerrainChunkJob, load_scene};

#[test]
fn column_extents_and_unders_match_the_oracle() {
    // The workspace's root: the engine's scenes in `scenes/`, the demo's (`world`) in `games/exploration-demo/scenes/`.
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let golden: serde_json::Value = serde_json::from_str(include_str!("data/column-extents.json")).unwrap();
    let mut compared = 0;
    for (id, rows) in golden.as_object().unwrap() {
        let dir = if id == "world" { root.join("games/exploration-demo/scenes") } else { root.join("scenes") };
        let loaded = load_scene(id, &FsAssetSource::new(&dir)).unwrap();
        let d = &loaded.description;
        let spec = d.terrain.clone().unwrap();
        let mut job = TerrainChunkJob::new(spec, d.seed, d.prefabs.clone(), loaded.palette.clone());
        for row in rows.as_array().unwrap() {
            let r: Vec<Option<i64>> = row.as_array().unwrap().iter().map(|v| v.as_i64()).collect();
            let (cx, cz) = (r[0].unwrap() as i32, r[1].unwrap() as i32);
            let (base, height) = job.column_extent(cx, cz, false).unwrap();
            assert_eq!((base as i64, height as i64), (r[2].unwrap(), r[3].unwrap()), "{id} ({cx}, {cz}): extent");
            let under = job.column_under(cx, cz).unwrap().map(|(y, m)| (y as i64, m as i64));
            let want = r[4].zip(r[5]);
            assert_eq!(under, want, "{id} ({cx}, {cz}): under");
            compared += 1;
        }
    }
    assert_eq!(compared, 125);
}

#[test]
fn a_column_made_from_its_kept_relief_has_the_cells_of_one_made_whole() {
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !root.is_dir() {
        eprintln!("oracle not found: skipped");
        return;
    }
    for id in ["dunes", "caves", "test-river"] {
        let loaded = load_scene(id, &FsAssetSource::new(root)).unwrap();
        let d = &loaded.description;
        let mut job = TerrainChunkJob::new(d.terrain.clone().unwrap(), d.seed, d.prefabs.clone(), loaded.palette.clone());
        for (cx, cz) in [(0, 0), (-5, 3), (7, -2)] {
            let (base, height) = job.column_extent(cx, cz, false).unwrap();
            let kept = job.generate_column_part(cx, cz, base, height).unwrap();
            let whole = job.generate_column(cx, cz, base, height).unwrap();
            assert_eq!(kept.solid_count, whole.solid_count, "{id} ({cx}, {cz}): solid cells");
            for by in 0..(height / 16) as u32 {
                for bz in 0..4u32 {
                    for bx in 0..4u32 {
                        let k = tp_voxel::BrickKey::new(bx, by, bz);
                        assert!(kept.brick_data(k) == whole.brick_data(k), "{id} ({cx}, {cz}): brick {bx} {by} {bz}");
                    }
                }
            }
        }
    }
}
