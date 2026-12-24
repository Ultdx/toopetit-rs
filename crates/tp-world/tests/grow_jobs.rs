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

/// A hundred columns of scene `id` made under `snow` cm of snow, then grown upwards under `later` cm: how many bricks they gained, all what a job
/// alone generates there, and how many of them hold matter.
fn grown_upwards(id: &str, snow: i32, later: i32) -> Option<(VoxelWorld, usize, usize)> {
    let (mut w, lo, _) = world(id, 3.0)?;
    w.terrain.set_snow_depth(snow);
    let corner = lo + DVec3::new(12.8, 0.0, 12.8);
    let keys = w.terrain.columns_under(corner, corner + DVec3::new(6.0, 0.0, 6.0), 0.0);
    assert!(keys.len() >= 100 && keys.iter().all(|k| !w.terrain.columns.contains_key(k)));
    w.terrain.ensure_columns(&keys, 0);
    let was: BTreeMap<_, _> = keys.iter().map(|k| (*k, w.terrain.columns[k].volume.dims.y)).collect();
    let top = keys.iter().map(|k| w.terrain.columns[k].world_origin().y + f64::from(was[k]) * 0.01).fold(f64::MIN, f64::max);
    w.terrain.set_snow_depth(later);
    let t = Instant::now();
    let grown = w.terrain.fit_up(corner, corner + DVec3::new(6.0, 0.0, 6.0), top + 0.5, 0);
    println!("{id}, {snow} cm of snow then {later}: {} columns grew upwards in {:.1} ms, {} by a job", grown.len(), t.elapsed().as_secs_f64() * 1000.0, w.terrain.grown_by_job);
    assert_eq!(grown.len(), keys.len());
    let mut job = alone(&w);
    let (mut bricks, mut held) = (0, 0);
    for k in keys {
        let c = &w.terrain.columns[&k];
        let v = job.generate_column_part(k.0, k.1, c.y_min_cm + was[&k], c.volume.dims.y - was[&k]).unwrap();
        for i in 0..v.dims.y as u32 {
            let (key, up) = (BrickKey::new(i % 4, i / 16, i / 4 % 4), (was[&k] / 16) as u32);
            let made = v.brick_data(key);
            assert!(c.volume.brick_data(BrickKey::new(i % 4, i / 16 + up, i / 4 % 4)) == made, "{id}, {k:?}: brick {key:?}");
            (bricks, held) = (bricks + 1, held + usize::from(made.iter().any(|&m| m != 0)));
        }
    }
    Some((w, bricks, held))
}

#[test]
fn layers_over_a_columns_top_are_air_without_a_job() {
    for (id, snow) in [("test-rocks", 0), ("test-sea", 0), ("mountains", 40)] {
        let Some((w, bricks, held)) = grown_upwards(id, snow, snow) else { return };
        assert!(bricks >= 100 * 64 && held == 0, "{id}: {bricks} bricks, {held} with matter");
        assert_eq!((w.terrain.grown_by_job, w.terrain.grow_jobs_made), (0, 0), "{id}");
    }
}

/// Snow deeper than when a column was made may stand over its top: generated, as ever.
#[test]
fn deeper_snow_is_generated_over_a_columns_top() {
    let Some((w, _, held)) = grown_upwards("mountains", 0, 200) else { return };
    assert!(held > 0, "no snow over a top");
    assert!(w.terrain.grown_by_job >= 100);
}
