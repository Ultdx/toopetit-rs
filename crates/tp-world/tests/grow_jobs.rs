//! The jobs a step makes to grow columns under a cut (`TerrainStream::fit`): none where the layers are all of one matter, and those made are kept.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use glam::DVec3;
use tp_scene::{Crater, FsAssetSource, TerrainChunkJob, load_scene};
use tp_voxel::BrickKey;
use tp_world::{Command, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

/// Scene `id`, its ground going 40 m deep, and a box over 12 columns by 2, `down` m under the ground of its middle, whose columns are loaded.
fn world(id: &str, down: f64) -> Option<(VoxelWorld, DVec3, DVec3)> {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !dir.is_dir() {
        eprintln!("scenes not found: skipped");
        return None;
    }
    let mut loaded = load_scene(id, &FsAssetSource::new(dir)).unwrap();
    loaded.description.terrain.as_mut()?.blocks.as_mut()?.below = Some(4000);
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let o = w.terrain.origin;
    let (x, z) = (o.x + 0.64 * 4.0, o.z + 0.64 * 4.0);
    let y = w.terrain.ground_height_m(x, z);
    w.focus = DVec3::new(x, y, z);
    let (lo, hi) = (DVec3::new(x - 0.64 * 6.0 + 0.05, y - down, z + 0.05), DVec3::new(x + 0.64 * 6.0 - 0.05, y - down + 1.0, z + 1.2));
    w.terrain.ensure_columns(&w.terrain.columns_under(lo, hi, 0.0), 0);
    Some((w, lo, hi))
}

/// The box dug: the columns that grew.
fn cut(w: &mut VoxelWorld, lo: DVec3, hi: DVec3) -> usize {
    let bases = |w: &VoxelWorld| w.terrain.columns.iter().map(|(k, c)| (*k, c.y_min_cm)).collect::<BTreeMap<_, _>>();
    let was = bases(w);
    let t = Instant::now();
    let shape = ModifyShape::Box { min: lo.to_array(), max: hi.to_array() };
    w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Remove, material: 0, only_materials: None, undo: UndoMode::None, targets: None });
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let grown = bases(w).iter().filter(|(k, b)| was.get(*k).is_some_and(|c| c > *b)).count();
    println!("{grown} columns grew, {ms:.1} ms; so far {} by a job, {} jobs made", w.terrain.grown_by_job, w.terrain.grow_jobs_made);
    grown
}

/// A job of the world's terrain made anew, its craters and its snow given.
fn alone(w: &VoxelWorld) -> TerrainChunkJob {
    let j = w.terrain.job_ro.clone().unwrap();
    let mut job = TerrainChunkJob::new(j.spec.clone(), j.seed, j.prefabs.clone(), j.palette.clone());
    (job.exclusions, job.carves) = (j.exclusions.clone(), j.carves.clone());
    job.set_snow(f64::from(w.terrain.snow_depth()), w.terrain.snow_floor());
    for c in &w.terrain.crater_field.list {
        job.craters.add(c.clone(), &j.palette);
    }
    job
}

#[test]
fn layers_of_one_matter_take_no_job() {
    let Some((mut w, lo, hi)) = world("dunes", 9.0) else { return };
    let key = w.terrain.col_coords(lo.x, lo.z);
    let (_, m) = w.terrain.columns[&key].under.expect("one matter under it");
    assert!(cut(&mut w, lo, hi) >= 10);
    let lowest = w.terrain.columns[&key].volume.brick_data(BrickKey::new(3, 0, 3));
    assert!(m != 0 && lowest.iter().all(|&c| c == m), "filled");
    assert_eq!((w.terrain.grown_by_job, w.terrain.grow_jobs_made), (0, 0));
}

#[test]
fn the_jobs_of_a_cut_serve_the_next() {
    let Some((mut w, lo, hi)) = world("test-rocks", 6.0) else { return };
    let (keys, was) = (w.terrain.columns_under(lo, hi, 0.0), w.terrain.columns.iter().map(|(k, c)| (*k, c.y_min_cm)).collect::<BTreeMap<_, _>>());
    assert!(cut(&mut w, lo, hi) >= 10);
    let (by_job, made) = (w.terrain.grown_by_job, w.terrain.grow_jobs_made);
    assert!(by_job >= 10 && made > 0, "{by_job} columns by {made} jobs");
    // (a crater between the two, which the jobs kept have to hold)
    let at = (DVec3::new(w.focus.x, lo.y - 3.0, lo.z + 0.5) - w.terrain.origin) * 100.0;
    w.terrain.add_made_crater(Crater::Sphere([at.x, at.y, at.z, 90.0, 5.0]));
    let down = DVec3::Y * 4.0;
    assert!(cut(&mut w, lo - down, hi - down) >= 10);
    assert!(w.terrain.grown_by_job >= by_job + 10, "generated again");

    // Their layers are what a job of its own gives, the columns made whole.
    let mut job = alone(&w);
    let (mut same, mut dug) = (0, 0);
    for k in keys {
        let c = &w.terrain.columns[&k];
        // (made whole: a part alone takes its own top for the ground's)
        let v = job.generate_column_part(k.0, k.1, c.y_min_cm, c.volume.dims.y).unwrap();
        for i in 0..(was[&k] - c.y_min_cm) as u32 {
            let key = BrickKey::new(i % 4, i / 16, i / 4 % 4);
            let made = v.brick_data(key);
            if !c.edited_bricks.contains(&key) {
                assert!(c.volume.brick_data(key) == made, "{k:?}: brick {key:?}");
                (same, dug) = (same + 1, dug + usize::from(made.contains(&0)));
            }
        }
    }
    assert!(same > 1000 && dug > 0, "{same} bricks, {dug} of them in the crater");
    assert_eq!(w.terrain.grow_jobs_made, made, "no job made anew");
}
