//! A blast's loose matter (`blastLoose`): with the oracle's grenade's share (0.1), a crater in stone and grass throws grains that
//! land and are laid again as gravel and soil, none left in flight, (almost) none lost; with no share (the oracle's command
//! default), nothing is thrown.

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, FIXED_DT, VoxelWorld};

fn world(id: &str) -> Option<VoxelWorld> {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return None;
    }
    let loaded = load_scene(id, &FsAssetSource::new(scenes_dir)).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    // (the grains' flight and their laying alone, as the oracle's goldens: the flow off, `granular_flow.rs` has it)
    w.granular_flow = false;
    Some(w)
}

fn blast(w: &mut VoxelWorld, x: f64, z: f64) -> tp_world::commands::ExplodeReport {
    let y = w.terrain.ground_height_m(x, z);
    w.focus = DVec3::new(x, y, z);
    // (the oracle's game's middle grenade: 0.8 m, force 70)
    match w.apply_command(Command::Explode { center: DVec3::new(x, y, z), radius_m: 0.8, force: 70.0, ignite: false, seed: 31 }) {
        CommandOutcome::Explode(r) => r,
        _ => panic!("no blast report"),
    }
}

#[test]
fn a_grenades_crater_throws_its_loose_matter_and_lays_it_again() {
    let Some(mut w) = world("test-river") else { return };
    w.blast_loose = 0.1;
    let r = blast(&mut w, -0.87, 0.55);
    assert!(r.terrain_cells_removed > 100_000, "a crater: {} cells", r.terrain_cells_removed);
    let share = r.loose_cells as f64 / r.terrain_cells_removed as f64;
    assert!(share > 0.02 && share <= 0.1 + 1e-9, "the share thrown: {share}");
    assert!(r.grains_released > 0 && r.loose_cells >= 27 * r.grains_released as u64 - 27 * 40, "lumps of 27 cells and more");
    let mut steps = 0;
    let mut ms = Vec::new();
    while !w.granular.grains.is_empty() && steps < 1200 {
        w.step(FIXED_DT);
        ms.push(w.stats.step_ms);
        steps += 1;
    }
    ms.sort_by(f64::total_cmp);
    println!("step while they fly: p50 {:.2} ms, max {:.2} ms", ms[ms.len() / 2], ms[ms.len() - 1]);
    println!(
        "removed {}, thrown {} in {} grains, laid {}, lost {}, all down in {steps} steps",
        r.terrain_cells_removed, r.loose_cells, r.grains_released, w.loose_laid, w.loose_lost
    );
    assert!(w.granular.grains.is_empty(), "grains still in flight after {steps} steps: {}", w.granular.grains.len());
    // (1 000 cells laid a step at most, `DEPOSIT_CELLS`: the oracle's 49 143 cells of a 0.8 m grenade on test-crash were down in 76)
    assert!(steps <= 180, "all down in {steps} steps");
    assert_eq!(w.loose_laid + w.loose_lost, r.loose_cells, "every cell thrown laid or counted lost");
    assert!(w.loose_lost * 100 <= r.loose_cells, "lost: {} of {}", w.loose_lost, r.loose_cells);
}

#[test]
fn a_blast_without_a_loose_share_throws_nothing() {
    let Some(mut w) = world("test-river") else { return };
    let r = blast(&mut w, -0.87, 0.55);
    assert_eq!((r.loose_cells, w.granular.grains.len()), (0, 0));
}
