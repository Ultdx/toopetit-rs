//! A bullet's hit (`Command::Bullet`, the oracle's `shoot`): it carves a small hole where it hits, matter taken as its hardness
//! allows (a bullet with no energy left takes nothing), and throws a few specks of spall.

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
    Some(VoxelWorld::from_loaded_scene(&loaded))
}

fn shoot(w: &mut VoxelWorld, point: DVec3, energy: f64) -> u64 {
    // (the oracle's gun at its default power 4: a 4.1 cm hole, 0.73 N.s)
    match w.apply_command(Command::Bullet { point, direction: DVec3::NEG_Y, radius_m: 0.0408, energy, impulse: 0.73, object: None }) {
        CommandOutcome::Modify(r) => r.cells_changed,
        o => panic!("no report: {o:?}"),
    }
}

#[test]
fn a_bullet_carves_a_small_hole_as_its_energy_allows() {
    let Some(mut w) = world("test-crash") else { return };
    let (x, z) = (1.0, 1.0);
    let y = w.terrain.ground_height_m(x, z);
    w.focus = DVec3::new(x, y, z);
    w.step(FIXED_DT);
    let hit = w.raycast(DVec3::new(x, y + 1.0, z), DVec3::NEG_Y, 2.0).expect("the ground");
    let before = w.debris.particles.len();
    let taken = shoot(&mut w, hit.point, 3.4);
    let specks = w.debris.particles.len() - before;
    println!("a bullet at energy 3.4 took {taken} cells, {specks} specks thrown");
    // (a 4.1 cm sphere holds ~290 cells, about half of it in the ground)
    assert!(taken > 20 && taken < 400, "{taken} cells");
    // (a sixth of them, 48 at most, as spall)
    assert!(specks > 0 && specks <= 48, "{specks} specks");
    // (no energy left: nothing taken)
    let next = w.raycast(DVec3::new(x + 0.3, y + 1.0, z), DVec3::NEG_Y, 2.0).expect("the ground");
    assert_eq!(shoot(&mut w, next.point, 0.0001), 0);
}
