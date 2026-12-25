//! Terrain cut off by edits falls (`terrainIslands`, `detachClosed`): a block of ground cut free on its four sides and under it
//! leaves the terrain at the next step (test-crash's sand: as grains), the same block still joined on one side stays.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::commands::{ModifyOp, ModifyShape};
use tp_world::{Command, FIXED_DT, UndoMode, VoxelWorld};

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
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
/// over by bits, their columns' runs read once). The best of three craters, 3 m apart: on a PC other builds load, one search in three
/// took 64 to 74 ms of a quiet PC's 24.
#[test]
fn a_craters_island_search_is_cheap() {
    let Some(mut w) = world("test-crash") else { return };
    let (x, z) = flat(&mut w);
    let mut best = f64::INFINITY;
    for k in 0..3 {
        let (x, z) = (x + 3.0 * k as f64, z);
        w.focus = DVec3::new(x, w.terrain.ground_height_m(x, z), z);
        w.step(FIXED_DT);
        let y = w.terrain.ground_height_m(x, z);
        let r = w.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.8, force: 70.0, ignite: false, seed: 31 + k });
        let removed = match r {
            tp_world::CommandOutcome::Explode(r) => r.terrain_cells_removed,
            _ => panic!("no blast report"),
        };
        w.step(FIXED_DT);
        println!("crater of {removed} cells: islands searched in {:.2} ms, {} found", w.stats.islands_ms, w.stats.islands);
        assert!(removed > 100_000);
        best = best.min(w.stats.islands_ms);
    }
    assert!(best < 60.0, "the best of three searches {best:.1} ms");
}

/// An island of soil falls as clods, never as a body (`granular.clods`; the port made it one, which lay on the ground for good), and
/// they are laid in its cut: on its floor, none through it, none lost under the world.
#[test]
fn a_block_of_soil_cut_free_falls_as_clods_laid_in_its_cut() {
    let Some(mut w) = world("test-river") else { return };
    // (the clods alone: with the flow on, the cut's walls of soil crumble on into the hole)
    w.granular_flow = false;
    let (fallen, grains) = (w.stats.fallen, w.granular.grains.len());
    let (lo, hi) = cut_block(&mut w, -0.87, 0.55, 4);
    // (the ground's cells around the cut, the block's included)
    let o = w.terrain.origin;
    let (a, b) = (((lo - DVec3::splat(0.4) - o) * 100.0).floor().as_ivec3(), ((hi + DVec3::splat(0.4) - o) * 100.0).floor().as_ivec3());
    let cells = |w: &VoxelWorld| {
        let mut n = 0u64;
        for z in a.z..b.z {
            for y in a.y..b.y {
                for x in a.x..b.x {
                    n += u64::from(w.terrain.terrain_cell(x, y, z).is_some_and(|m| m != 0));
                }
            }
        }
        n
    };
    let before = cells(&w);
    w.step(FIXED_DT);
    // (no body of ground: what falls as one is the other matter in it, a stone)
    let table = &w.granular.table;
    for o in w.objects.values().filter(|o| o.name.starts_with("terrain_island_")) {
        let d = o.volume.dims;
        let loose = (0..d.z).flat_map(|z| (0..d.y).flat_map(move |y| (0..d.x).map(move |x| (x, y, z))))
            .map(|(x, y, z)| o.volume.get(x, y, z))
            .filter(|&m| m != 0 && (table.soft[m as usize] || table.is_granular(m)))
            .count();
        assert_eq!(loose, 0, "{} falls as a body with {loose} cells of soil, grass or sand", o.name);
    }
    let thrown = w.granular.grains.len() - grains;
    assert!(thrown > 50, "it fell as clods: {thrown} grains");
    for _ in 0..240 {
        w.step(FIXED_DT);
    }
    let (after, body): (u64, u64) = (cells(&w), w.objects.values().filter(|o| o.name.starts_with("terrain_island_")).map(|o| o.volume.solid_count).sum());
    println!("{thrown} clods, {} still flying; the ground's cells around the cut {before} -> {after}, {body} in a body", w.granular.grains.len() - grains);
    assert_eq!(w.stats.fallen, fallen, "nothing fell under the world");
    assert!(w.granular.grains.len() <= grains + thrown / 10, "the clods are laid: {} still flying", w.granular.grains.len() - grains);
    assert!(after + body >= before * 97 / 100, "laid where they fell: {before} cells around the cut, {after} after and {body} in a body");
}

/// Looked for beside the steps (`cuts_beside`), what is cut free falls as it would have at once; dug through meanwhile, both its halves do; joined to the ground again
/// meanwhile, it stays; and a world about to be saved waits for none of it.
#[test]
fn ground_cut_free_is_found_beside_the_steps() {
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Then {
        Nothing,
        Dug,
        Joined,
        Saved,
    }
    let left = |beside: bool, then: Then| -> Option<(u64, usize, u64)> {
        let mut w = world("test-river")?;
        (w.granular_flow, w.ground_beside) = (false, beside);
        let grains = w.granular.grains.len();
        let (lo, hi) = cut_block(&mut w, -0.87, 0.55, 4);
        let o = w.terrain.origin;
        let (a, b) = (((lo - o) * 100.0).round().as_ivec3(), ((hi - o) * 100.0).round().as_ivec3());
        let cells = |w: &VoxelWorld| {
            let all = (a.x..b.x).flat_map(|x| (a.y..b.y).flat_map(move |y| (a.z..b.z).map(move |z| (x, y, z))));
            all.filter(|&(x, y, z)| w.terrain.terrain_cell(x, y, z).is_some_and(|m| m != 0)).count() as u64
        };
        let whole = cells(&w);
        assert!(whole > 2_000, "a block to fall: {whole} cells");
        w.step(FIXED_DT);
        match then {
            Then::Nothing => {}
            // (across its middle, from under it to over it)
            Then::Dug => cut(&mut w, DVec3::new(lo.x + 0.14, lo.y - 0.05, lo.z - 0.05), DVec3::new(lo.x + 0.16, hi.y, hi.z + 0.05)),
            Then::Joined => {
                let m = w.palette.material_index("stone").expect("stone");
                // (across the cut by its first corner, whose ground is the block's highest)
                let min = DVec3::new(lo.x - 0.1, lo.y, lo.z).to_array();
                let shape = ModifyShape::Box { min, max: DVec3::new(lo.x + 0.04, lo.y + 0.1, lo.z + 0.1).to_array() };
                w.apply_command(Command::ModifyVolume { shape, op: ModifyOp::Add, material: m, only_materials: None, undo: UndoMode::None, targets: None });
            }
            Then::Saved => w.finish_cuts(),
        }
        let mut most = w.granular.grains.len();
        for _ in 0..if then == Then::Saved { 0 } else { 60 } {
            if beside {
                std::thread::sleep(std::time::Duration::from_millis(4));
            }
            // (counted while they fly: laid in the cut, they are its cells again)
            if w.stats.islands > 0 && then == Then::Nothing {
                break;
            }
            w.step(FIXED_DT);
            most = most.max(w.granular.grains.len());
        }
        println!("beside {beside}, then {then:?}: {} islands, {} clods, {} cells of the block's {whole}", w.stats.islands, most - grains, cells(&w));
        Some((w.stats.islands, most - grains, cells(&w)))
    };
    let Some(at_once) = left(false, Then::Nothing) else { return };
    assert!(at_once.0 >= 1 && at_once.1 > 50);
    assert_eq!(left(true, Then::Nothing), Some(at_once));
    assert_eq!(left(true, Then::Saved), Some(at_once));
    assert!(left(true, Then::Dug).unwrap().0 > at_once.0, "both halves fell");
    let joined = left(true, Then::Joined).unwrap();
    assert!(joined.1 < 20 && joined.2 > at_once.2 + 1_500, "it is joined to the ground again: {joined:?}");
}
