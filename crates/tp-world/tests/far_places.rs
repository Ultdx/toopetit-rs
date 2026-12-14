//! A scene moved 16 and 64 km away whole, its terrain's origin with it: the same ground (the world's places, in `f64`, lose nothing; the terrain's
//! own have not changed), and what is piled there lies as beside the origin. And two players far from each other: the physics' origin is by one of
//! them, what is piled by the other lies and sleeps too. (Cliffs far from their terrain's origin are another matter: the card
//! has their places in `f32`, and differs from the processor by 0.04 % of the cells at worst, 9 km away.)

use std::path::Path;

use glam::{DQuat, DVec3, IVec3};
use tp_scene::{FsAssetSource, load_scene};
use tp_voxel::SparseVolume;
use tp_world::{FIXED_DT, Mode, VoxelWorld};

fn cliffs(shift: f64) -> VoxelWorld {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let mut scene = load_scene("test-cliffs", &FsAssetSource::new(dir)).unwrap();
    let d = &mut scene.description;
    let t = d.terrain.as_mut().unwrap();
    for a in [0, 2] {
        t.origin[a] += shift;
    }
    for o in &mut d.objects {
        o.position[0] += shift;
        o.position[2] += shift;
    }
    VoxelWorld::from_loaded_scene(&scene)
}

fn block(w: &VoxelWorld, dims: IVec3) -> SparseVolume {
    let m = w.palette.material_index("wood").unwrap();
    let mut v = SparseVolume::new(dims);
    for (x, y, z) in (0..dims.x).flat_map(|x| (0..dims.y).flat_map(move |y| (0..dims.z).map(move |z| (x, y, z)))) {
        v.set(x, y, z, m);
    }
    v
}

/// The heights of the columns about a place of the cliffs, `shift` m away, by column from there.
fn cells(shift: f64) -> Vec<(i32, i32, u64)> {
    use std::hash::{Hash, Hasher};
    let mut w = cliffs(shift);
    let at = DVec3::new(14.0 + shift, 8.0, 15.0 + shift);
    w.terrain.preload_around(at, 0, 150);
    let mut l: Vec<_> = w
        .terrain
        .columns
        .iter()
        .map(|(&(cx, cz), _)| {
            let mut h = rustc_hash::FxHasher::default();
            for k in 0..64 {
                let (x, z) = (shift + (cx * 64 + k) as f64 * 0.01 + 0.005, shift + (cz * 64 + (k * 7) % 64) as f64 * 0.01 + 0.005);
                ((w.terrain.ground_height_m(x, z) * 100.0).round() as i64).hash(&mut h);
            }
            (cx, cz, h.finish())
        })
        .collect();
    l.sort_unstable();
    l
}

#[test]
fn a_far_place_has_the_same_ground() {
    let here = cells(0.0);
    for shift in [16_000.0, 64_000.0] {
        let there = cells(shift);
        let same = here.iter().zip(&there).filter(|(a, b)| a == b).count();
        println!("{:.0} km: {same} columns of {} alike", shift / 1000.0, here.len());
        assert!(here.len() > 100 && same == here.len() && there.len() == here.len());
    }
}

/// Crates dropped on a floor `far` m from the world's origin, the host's focus `apart` m from them: how far from where they should lie, what still moves.
fn dropped(far: f64, apart: f64) -> (f64, f64, usize) {
    let mut w = VoxelWorld::new_empty(tp_voxel::Palette::new());
    w.focus = DVec3::new(far + apart, 1.0, far);
    let floor = block(&w, IVec3::new(600, 16, 600));
    w.add_object("floor", Mode::Static, floor, DVec3::new(far, 0.0, far), DQuat::IDENTITY);
    let mut ids = Vec::new();
    for k in 0..16 {
        let v = block(&w, IVec3::new(24, 20, 30));
        // (four piles of four)
        let at = DVec3::new(far + 1.0 + 1.2 * (k % 4) as f64, 0.3 + 0.3 * (k / 4) as f64, far + 2.0);
        ids.push(w.add_object(&format!("crate-{k}"), Mode::Rigid, v, at, DQuat::IDENTITY));
    }
    for _ in 0..600 {
        w.step(FIXED_DT);
    }
    let was: Vec<DVec3> = ids.iter().map(|&i| w.objects[i].position).collect();
    for _ in 0..120 {
        w.step(FIXED_DT);
    }
    let moved = ids.iter().zip(&was).map(|(&i, p)| w.objects[i].position.distance(*p)).fold(0.0, f64::max);
    let off = ids.iter().enumerate().map(|(k, &i)| (w.objects[i].position.y - (0.16 + 0.2 * (k / 4) as f64)).abs()).fold(0.0, f64::max);
    let asleep = ids.iter().filter(|&&i| w.objects[i].body.and_then(|b| w.physics.body_pose(b)).is_some_and(|p| p.4)).count();
    (off, moved, asleep)
}

#[test]
fn what_lies_far_away_holds() {
    for (far, apart) in [(0.0, 0.0), (16_000.0, 0.0), (64_000.0, 0.0), (0.0, 1_000.0), (0.0, 16_000.0), (0.0, 32_000.0)] {
        let (off, moved, asleep) = dropped(far, apart);
        println!(
            "{:.0} km from the origin, {:.0} from the host: {:.2} mm off, {:.2} mm moved in 2 s, {asleep} of 16 asleep",
            far / 1000.0,
            apart / 1000.0,
            off * 1000.0,
            moved * 1000.0
        );
        assert!(off < 0.008 && moved < 0.001 && asleep == 16);
    }
}
