//! Terrain cut off by edits falls (`terrainIslands`, `detachClosed`): a block of ground cut free on its four sides and under it
//! leaves the terrain at the next step (test-crash's sand: as grains), the same block still joined on one side stays.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::commands::{ModifyOp, ModifyShape};
use tp_world::{Command, FIXED_DT, UndoMode, VoxelWorld};

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(r"C:\Development\Projects\test-voxel-engine\scenes");
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes_dir)).unwrap();
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn cut(w: &mut VoxelWorld, min: DVec3, max: DVec3) {
    w.apply_command(Command::ModifyVolume {
        shape: ModifyShape::Box { min: min.to_array(), max: max.to_array() },
        op: ModifyOp::Remove,
        material: 0,
        only_materials: None,
        undo: UndoMode::None,
        targets: None,
    });
}

/// A block of 30 × 20 × 30 cm of the ground at `(x, z)`: cut under it and on `sides` of its four sides (5 cm wide cuts).
fn cut_block(w: &mut VoxelWorld, x: f64, z: f64, sides: usize) -> (DVec3, DVec3) {
    let g = w.terrain.ground_height_m(x, z);
    w.focus = DVec3::new(x, g, z);
    w.step(FIXED_DT);
    let (lo, hi) = (DVec3::new(x, g - 0.2, z), DVec3::new(x + 0.3, g + 0.1, z + 0.3));
    let e = 0.05;
    // (under it)
    cut(w, DVec3::new(lo.x - e, lo.y - e, lo.z - e), DVec3::new(hi.x + e, lo.y, hi.z + e));
    let walls = [
        (DVec3::new(lo.x - e, lo.y - e, lo.z - e), DVec3::new(lo.x, hi.y, hi.z + e)),
        (DVec3::new(hi.x, lo.y - e, lo.z - e), DVec3::new(hi.x + e, hi.y, hi.z + e)),
        (DVec3::new(lo.x - e, lo.y - e, lo.z - e), DVec3::new(hi.x + e, hi.y, lo.z)),
        (DVec3::new(lo.x - e, lo.y - e, hi.z), DVec3::new(hi.x + e, hi.y, hi.z + e)),
    ];
    for &(a, b) in walls.iter().take(sides) {
        cut(w, a, b);
    }
    (lo, hi)
}

fn islands(w: &VoxelWorld) -> usize {
    w.objects.values().filter(|o| o.name.starts_with("terrain_island_")).count()
}

/// A place of `w` whose ground is flat within 2 cm over 50 cm (a block joined on a side is joined to ground there, not to a slope's
/// air).
fn flat(w: &mut VoxelWorld) -> (f64, f64) {
    for i in 0..64 {
        let (x, z) = (-6.0 + (i % 8) as f64 * 1.5, -6.0 + (i / 8) as f64 * 1.5);
        w.focus = DVec3::new(x, w.terrain.ground_height_m(x, z), z);
        w.step(FIXED_DT);
        let hs: Vec<f64> = [(-0.1, -0.1), (0.4, -0.1), (-0.1, 0.4), (0.4, 0.4), (0.15, 0.15)]
            .iter()
            .map(|&(dx, dz)| w.terrain.ground_height_m(x + dx, z + dz))
            .collect();
        let (lo, hi) = hs.iter().fold((f64::MAX, f64::MIN), |(a, b), &h| (a.min(h), b.max(h)));
        if hi - lo < 0.02 && w.water.depth_m_at(x, z) <= 0.0 {
            return (x, z);
        }
    }
    panic!("no flat ground");
}

#[test]
fn a_block_of_ground_cut_free_falls_and_one_still_joined_stays() {
    let Some(mut w) = world("test-crash") else { return };
    let (x, z) = flat(&mut w);
    let grains = w.granular.grains.len();
    let (lo, hi) = cut_block(&mut w, x, z, 4);
    w.step(FIXED_DT);
    let mid = (lo + hi) * 0.5;
    let m = w.raycast(DVec3::new(mid.x, hi.y + 1.0, mid.z), DVec3::NEG_Y, 1.05);
    println!(
        "islands {} (searched in {:.2} ms), grains {} -> {}, the ray down the block meets {:?}",
        islands(&w),
        w.stats.islands_ms,
        grains,
        w.granular.grains.len(),
        m.map(|h| (h.point.y, h.target))
    );
    assert!(islands(&w) == 1 || w.granular.grains.len() > grains, "the block cut free left the terrain");
    // (the block's place in the terrain is empty: a ray down its middle meets what fell, or the floor of the cut, not the block's
    // top where it stood)
    let column = w.terrain.ground_height_m(mid.x, mid.z);
    assert!(column < lo.y - 0.01, "the terrain's top under the block's middle: {column:.3} (the block's bottom {:.3})", lo.y);

    // (the same block still joined on its fourth side: it holds)
    let Some(mut w) = world("test-crash") else { return };
    let grains = w.granular.grains.len();
    cut_block(&mut w, x, z, 3);
    w.step(FIXED_DT);
    assert_eq!(islands(&w), 0, "a block joined on one side holds");
    assert_eq!(w.granular.grains.len(), grains, "nothing of it falls");
}

/// A blast's crater is searched for islands within a few ms (its hundreds of thousands of cells taken: their inner neighbours passed
/// over by bits, their columns' runs read once).
#[test]
fn a_craters_island_search_is_cheap() {
    let Some(mut w) = world("test-crash") else { return };
    let (x, z) = flat(&mut w);
    let y = w.terrain.ground_height_m(x, z);
    let r = w.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.8, force: 70.0, ignite: false, seed: 31 });
    let removed = match r {
        tp_world::CommandOutcome::Explode(r) => r.terrain_cells_removed,
        _ => panic!("no blast report"),
    };
    w.step(FIXED_DT);
    println!("crater of {removed} cells: islands searched in {:.2} ms, {} found", w.stats.islands_ms, w.stats.islands);
    assert!(removed > 100_000);
    assert!(w.stats.islands_ms < 60.0, "{:.1} ms", w.stats.islands_ms);
}

/// An island of soil falls as a body and comes to rest on the floor of its cut, not through its own column (a fragment ignores its
/// parent for its first ticks: a terrain island has none to ignore).
#[test]
fn a_block_of_soil_cut_free_falls_as_a_body_and_rests_on_the_cut() {
    let Some(mut w) = world("test-river") else { return };
    let fallen = w.stats.fallen;
    let (lo, _hi) = cut_block(&mut w, -0.87, 0.55, 4);
    w.step(FIXED_DT);
    let body = w.objects.values().find(|o| o.name.starts_with("terrain_island_")).map(|o| o.id).expect("an island body");
    let start = w.objects[body].world_aabb().0.y;
    for _ in 0..180 {
        w.step(FIXED_DT);
    }
    let o = w.objects.get(body).expect("still there");
    let (blo, _) = o.world_aabb();
    let floor = lo.y - 0.05;
    println!("the island's bottom: {start:.3} -> {:.3} m (the cut's floor {floor:.3}), fallen {} -> {}", blo.y, fallen, w.stats.fallen);
    assert_eq!(w.stats.fallen, fallen, "nothing fell under the world");
    assert!(blo.y > floor - 0.06, "it went through the cut's floor: {:.3} < {:.3}", blo.y, floor);
}
