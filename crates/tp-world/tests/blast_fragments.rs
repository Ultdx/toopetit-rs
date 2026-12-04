//! A blast's pieces come to rest (Yohan, 29/11: after an explosion they stayed in mid-air). In the oracle's `lab`, a blast on the
//! table: within 10 s no chunk is still flying (they hung on the walls they grazed, their speed growing for 10 s, then froze there),
//! and every body and piece lies in the room, slow (the whole force of the blast launched 2 kg pieces at 200 m/s through the 4 cm
//! ceiling and floor; those under the floor fell for ever).

use std::path::Path;

use glam::DVec3;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, FIXED_DT, VoxelWorld};

#[test]
fn a_blasts_pieces_come_to_rest_in_the_room() {
    let dir = Path::new("C:/Development/Projects/test-voxel-engine/scenes");
    if !dir.is_dir() {
        eprintln!("the oracle's scenes not found: skipped");
        return;
    }
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("lab", &FsAssetSource::new(dir)).unwrap());
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    let table = w.objects.values().find(|o| o.name == "table").unwrap();
    let (lo, hi) = table.world_aabb();
    let r = w.apply_command(Command::Explode { center: (lo + hi) * 0.5, radius_m: 0.65, force: 1600.0, ignite: false, seed: 7 });
    eprintln!("{r:?}");
    for _ in 0..600 {
        w.step(FIXED_DT);
    }
    assert!(w.flying_chunks.is_empty(), "{} chunks still flying after 10 s", w.flying_chunks.len());
    let (mut pieces, mut worst) = (0, 0.0f64);
    for o in w.objects.values() {
        if !o.fragment && o.body.is_none() {
            continue;
        }
        pieces += 1;
        let (lo, hi) = o.world_aabb();
        let v = o.body.and_then(|h| w.physics.body_pose(h)).map_or(DVec3::ZERO, |p| p.2);
        worst = worst.max(v.length());
        assert!(lo.y > -0.5 && hi.y < 3.1, "{} out of the room: {:.2} .. {:.2} m", o.name, lo.y, hi.y);
        // (a plant's leaves lean a few cm into a wall: they hold nothing, in the oracle too; 3.2 m is past the walls)
        assert!(lo.x > -3.2 && hi.x < 3.2 && lo.z > -3.2 && hi.z < 3.2, "{} through a wall: {:.2?} .. {:.2?}", o.name, lo, hi);
        assert!(v.length() < 0.5, "{} still moving at {:.2} m/s", o.name, v.length());
    }
    eprintln!("{pieces} bodies and pieces at rest in the room (at most {worst:.2} m/s), {} fell out", w.stats.fallen);
    // (after B1 only concrete `floor` fractures into blocks — 20 scene bodies + 4 floor pieces = 24 — and without fake terrain
    // columns fabricated under `lab`, pieces directly over the hole in the 4 cm floor fall through and are culled at `kill_y`)
    assert!(pieces >= 15 && pieces + w.stats.fallen as usize > 20, "too few bodies/pieces accounted for: {pieces} in room, {} fell out", w.stats.fallen);
}
